//! Loopback-only, single-worker inference supervisor.
use crate::{
    config::{BaseLayer, Config, LoadedProfile, resolve::resolve_model_path},
    process::server::{ServerState, shutdown_server, spawn_server, wait_until_ready},
};
use anyhow::{Context, ensure};
use axum::{
    Json, Router,
    body::Body,
    extract::{DefaultBodyLimit, State},
    http::{HeaderMap, StatusCode},
    response::{IntoResponse, Response},
    routing::{get, post},
};
use futures::StreamExt;
use serde::Deserialize;
use serde_json::{Value, json};
use std::{
    collections::BTreeMap,
    net::SocketAddr,
    path::{Path, PathBuf},
    sync::Arc,
    time::{Duration, Instant},
};
use tokio::sync::{Mutex, Semaphore, watch};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Registry {
    listen: SocketAddr,
    queue_limit: usize,
    startup_timeout_seconds: u64,
    shutdown_timeout_seconds: u64,
    profiles: BTreeMap<String, Profile>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Profile {
    config: PathBuf,
    #[serde(skip)]
    vision: bool,
    idle_timeout_seconds: u64,
    #[serde(default)]
    min_free_mib: u64,
}
struct Worker {
    name: String,
    server: ServerState,
    last_used: Instant,
    reserved_until: Instant,
    device: String,
}
struct Manager {
    registry: Registry,
    slot: Arc<Mutex<Option<Worker>>>,
    permits: Semaphore,
    status: watch::Sender<Value>,
    upstream: watch::Sender<Option<String>>,
    client: reqwest::Client,
    start: Instant,
}
type Shared = Arc<Manager>;
type Failure = (StatusCode, Json<Value>);
fn error(code: StatusCode, msg: &str) -> Failure {
    (code, Json(json!({"error":msg.to_string()})))
}
fn unavailable(e: impl std::fmt::Display) -> Failure {
    tracing::warn!("worker unavailable: {e}");
    error(StatusCode::SERVICE_UNAVAILABLE, &e.to_string())
}

async fn headroom(device: &str, minimum: u64) -> anyhow::Result<()> {
    if minimum == 0 {
        return Ok(());
    }
    let index: usize = device
        .strip_prefix("CUDA")
        .context("headroom checks need a single CUDA device")?
        .parse()?;
    let gpu = match std::env::var("CUDA_VISIBLE_DEVICES") {
        Ok(order) => order
            .split(',')
            .nth(index)
            .context("device outside CUDA_VISIBLE_DEVICES")?
            .to_owned(),
        Err(_) => index.to_string(),
    };
    let output = tokio::time::timeout(
        Duration::from_secs(5),
        tokio::process::Command::new("nvidia-smi")
            .args([
                "-i",
                &gpu,
                "--query-gpu=memory.free",
                "--format=csv,noheader,nounits",
            ])
            .kill_on_drop(true)
            .output(),
    )
    .await??;
    ensure!(output.status.success(), "GPU query failed");
    let free: u64 = std::str::from_utf8(&output.stdout)?.trim().parse()?;
    ensure!(
        free >= minimum,
        "{device} has {free} MiB free, requires {minimum}"
    );
    Ok(())
}

// The guard stays with the response body until EOF or client disconnect.
struct Session {
    manager: Shared,
    slot: tokio::sync::OwnedMutexGuard<Option<Worker>>,
}
impl Drop for Session {
    fn drop(&mut self) {
        if let Some(w) = self.slot.as_mut() {
            w.last_used = Instant::now();
        }
        self.manager.publish(self.slot.as_ref(), false);
    }
}
impl Manager {
    fn publish(&self, worker: Option<&Worker>, active: bool) {
        let status = match worker {
            None => json!({"state":"idle","profile":null,"active_requests":0}),
            Some(w) => json!({
                "state": "ready",
                "profile": w.name,
                "device": w.device,
                "pid": w.server.handle.pid,
                "active_requests": u8::from(active),
                "reserved_seconds": w.reserved_until.saturating_duration_since(Instant::now()).as_secs()
            }),
        };
        self.upstream
            .send_replace(worker.map(|w| w.server.internal_url.clone()));
        self.status.send_replace(status);
    }

    async fn stop(&self, slot: &mut Option<Worker>) {
        self.upstream.send_replace(None);
        if let Some(mut worker) = slot.take() {
            self.status.send_replace(
                json!({"state":"unloading","profile":worker.name,"active_requests":0}),
            );
            shutdown_server(
                &mut worker.server,
                Duration::from_secs(self.registry.shutdown_timeout_seconds),
            )
            .await;
        }
        self.publish(None, false);
    }
    async fn acquire(self: &Arc<Self>, name: &str, allow_load: bool) -> Result<Session, Failure> {
        let p = self
            .registry
            .profiles
            .get(name)
            .ok_or_else(|| error(StatusCode::NOT_FOUND, "unknown profile"))?;
        let permit = self
            .permits
            .try_acquire()
            .map_err(|_| error(StatusCode::TOO_MANY_REQUESTS, "queue full"))?;
        let mut session = Session {
            manager: self.clone(),
            slot: self.slot.clone().lock_owned().await,
        };
        drop(permit);
        if let Some(w) = session.slot.as_mut() {
            if w.server
                .handle
                .child
                .try_wait()
                .map_err(unavailable)?
                .is_none()
            {
                if w.name == name {
                    return Ok(session);
                }
                if w.reserved_until > Instant::now() {
                    return Err(error(StatusCode::CONFLICT, "profile reserved"));
                }
            } else {
                *session.slot = None;
            }
        }
        if !allow_load {
            return Err(error(StatusCode::CONFLICT, "profile is not loaded"));
        }
        let mut cfg = Config::from_env();
        let spec = LoadedProfile::load(&p.config, BaseLayer::Auto)
            .and_then(|l| l.profile.apply(&mut cfg))
            .map_err(unavailable)?
            .ok_or_else(|| unavailable("missing paths.model"))?;
        let path = resolve_model_path(&cfg.models_dir, &spec).map_err(unavailable)?;
        self.stop(&mut session.slot).await;
        self.status
            .send_replace(json!({"state":"loading","profile":name,"active_requests":0}));
        let device = cfg.device.to_string();
        headroom(&device, p.min_free_mib)
            .await
            .map_err(unavailable)?;
        let mut server = spawn_server(&cfg, &path).await.map_err(unavailable)?;
        if let Err(e) = wait_until_ready(
            &mut server,
            Duration::from_secs(self.registry.startup_timeout_seconds),
        )
        .await
        {
            shutdown_server(
                &mut server,
                Duration::from_secs(self.registry.shutdown_timeout_seconds),
            )
            .await;
            return Err(unavailable(e));
        }
        *session.slot = Some(Worker {
            name: name.into(),
            server,
            last_used: Instant::now(),
            reserved_until: Instant::now(),
            device,
        });
        Ok(session)
    }
    async fn maintain(&self) {
        let Ok(mut slot) = self.slot.try_lock() else {
            return;
        };
        if let Some(w) = slot.as_mut() {
            if matches!(w.server.handle.child.try_wait(), Ok(Some(_)))
                || (w.reserved_until <= Instant::now()
                    && w.last_used.elapsed().as_secs()
                        >= self.registry.profiles[&w.name].idle_timeout_seconds)
            {
                self.stop(&mut slot).await;
            } else {
                self.publish(Some(w), false);
            }
        }
    }
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Load {
    profile: String,
    #[serde(default)]
    reserve_seconds: u32,
}
async fn load(State(m): State<Shared>, Json(req): Json<Load>) -> Result<Json<Value>, Failure> {
    if req.reserve_seconds > 3600 {
        return Err(error(
            StatusCode::BAD_REQUEST,
            "reservation exceeds one hour",
        ));
    }
    let mut s = m.acquire(&req.profile, true).await?;
    let w = s.slot.as_mut().expect("acquired worker");
    w.reserved_until = w
        .reserved_until
        .max(Instant::now() + Duration::from_secs(req.reserve_seconds.into()));
    m.publish(Some(w), false);
    Ok(Json(m.status.borrow().clone()))
}
async fn unload(State(m): State<Shared>, headers: HeaderMap) -> Result<Json<Value>, Failure> {
    // A simple browser POST can bypass CORS preflight.
    if headers.contains_key("origin") {
        return Err(error(StatusCode::FORBIDDEN, "browser unload disabled"));
    }
    let mut slot = m
        .slot
        .try_lock()
        .map_err(|_| error(StatusCode::CONFLICT, "worker busy"))?;
    m.stop(&mut slot).await;
    Ok(Json(json!({"state":"idle"})))
}
async fn runtime(State(m): State<Shared>) -> Json<Value> {
    let mut v = m.status.borrow().clone();
    v["uptime_seconds"] = json!(m.start.elapsed().as_secs());
    v["queued"] = json!(m.registry.queue_limit - m.permits.available_permits());
    Json(v)
}
async fn profiles(State(m): State<Shared>) -> Json<Value> {
    let data: Vec<_> = m
        .registry
        .profiles
        .iter()
        .map(|(id, p)| {
            let capabilities = if p.vision {
                vec!["text", "vision"]
            } else {
                vec!["text"]
            };
            json!({
                "id": id, "object": "model", "owned_by": "local",
                "capabilities": capabilities,
                "idle_timeout_seconds": p.idle_timeout_seconds,
                "min_free_mib": p.min_free_mib
            })
        })
        .collect();
    Json(json!({"object":"list","data": data}))
}

async fn probe(m: Shared, path: &str) -> Result<Response, Failure> {
    let url = m
        .upstream
        .borrow()
        .clone()
        .ok_or_else(|| error(StatusCode::SERVICE_UNAVAILABLE, "no model loaded"))?;
    let res = m
        .client
        .get(format!("{url}{path}"))
        .timeout(Duration::from_secs(2))
        .send()
        .await
        .map_err(unavailable)?;
    let status = res.status();
    Ok((
        status,
        [("content-type", "application/json")],
        res.bytes().await.map_err(unavailable)?,
    )
        .into_response())
}
async fn chat(State(m): State<Shared>, Json(mut body): Json<Value>) -> Result<Response, Failure> {
    let allow = body
        .as_object_mut()
        .and_then(|o| o.remove("allow_load"))
        .is_none_or(|v| v == true);
    let name = body["model"]
        .as_str()
        .ok_or_else(|| error(StatusCode::BAD_REQUEST, "model required"))?;
    let session = m.acquire(name, allow).await?;
    let w = session.slot.as_ref().expect("acquired worker");
    m.publish(Some(w), true);
    let upstream = m
        .client
        .post(format!("{}/v1/chat/completions", w.server.internal_url))
        .json(&body)
        .send()
        .await
        .map_err(unavailable)?;
    let status = upstream.status();
    let headers = upstream.headers().get("content-type").cloned();
    let stream = async_stream::stream! {
        let _session = session;
        let mut data = upstream.bytes_stream();
        while let Some(chunk) = data.next().await {
            yield chunk;
        }
    };
    let mut response = (status, Body::from_stream(stream)).into_response();
    if let Some(value) = headers {
        response.headers_mut().insert("content-type", value);
    }
    Ok(response)
}

pub async fn exec(path: &Path) -> anyhow::Result<()> {
    let mut registry: Registry = serde_yaml_ng::from_str(&std::fs::read_to_string(path)?)?;
    ensure!(
        registry.listen.ip().is_loopback(),
        "daemon requires loopback"
    );
    ensure!(
        (1..=1024).contains(&registry.queue_limit) && !registry.profiles.is_empty(),
        "invalid queue or empty registry"
    );
    for p in registry.profiles.values_mut() {
        p.config = path.parent().unwrap_or(Path::new(".")).join(&p.config);
        let profile = LoadedProfile::load(&p.config, BaseLayer::Auto)?.profile;
        p.vision = profile.vision.projector.is_some()
            || profile.extra_args.iter().any(|arg| arg == "--mmproj");
    }
    ensure!(
        (1..=3600).contains(&registry.startup_timeout_seconds)
            && (1..=300).contains(&registry.shutdown_timeout_seconds),
        "invalid worker timeouts"
    );
    let listener = tokio::net::TcpListener::bind(registry.listen).await?;
    let m = Arc::new(Manager {
        permits: Semaphore::new(registry.queue_limit),
        registry,
        slot: Arc::new(Mutex::new(None)),
        status: watch::channel(Value::Null).0,
        upstream: watch::channel(None).0,
        client: reqwest::Client::builder()
            .no_proxy()
            .redirect(reqwest::redirect::Policy::none())
            .build()?,
        start: Instant::now(),
    });
    m.publish(None, false);
    let app = Router::new()
        .route("/health", get(|| async { StatusCode::OK }))
        .route("/ready", get(|State(m)| probe(m, "/health")))
        .route("/props", get(|State(m)| probe(m, "/props")))
        .route("/api/runtime", get(runtime))
        .route("/api/profiles", get(profiles))
        .route("/v1/models", get(profiles))
        .route("/api/load", post(load))
        .route("/api/unload", post(unload))
        .route("/v1/chat/completions", post(chat))
        .layer(DefaultBodyLimit::max(32 * 1024 * 1024))
        .with_state(m.clone());
    let manager = m.clone();
    let monitor = tokio::spawn(async move {
        loop {
            tokio::time::sleep(Duration::from_secs(1)).await;
            manager.maintain().await;
        }
    });
    tracing::info!("daemon listening on {}", m.registry.listen);
    let result = axum::serve(listener, app)
        .with_graceful_shutdown(super::shutdown_signal())
        .await;
    monitor.abort();
    m.stop(&mut *m.slot.lock().await).await;
    Ok(result?)
}
