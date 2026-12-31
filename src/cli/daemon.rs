//! Loopback-only, inference supervisor.
use crate::{
    api::{
        ollama,
        types::{
            OllamaChatRequest, OllamaGenerateRequest, OllamaShowRequest, OllamaShowResponse,
            OllamaTagsResponse,
        },
    },
    config::{BaseLayer, ComputeDevice, Config, LoadedProfile, resolve::resolve_model_path},
    process::server::{ServerState, shutdown_server, spawn_server, wait_until_ready},
};
use anyhow::{Context, ensure};
use axum::{
    Json, Router,
    body::Body,
    extract::{DefaultBodyLimit, Query, State},
    http::{HeaderMap, StatusCode},
    response::{
        IntoResponse, Response,
        sse::{Event, KeepAlive, Sse},
    },
    routing::{get, head, post},
};
use futures::StreamExt;
use serde::Deserialize;
use serde_json::{Value, json};
use std::{
    collections::BTreeMap,
    convert::Infallible,
    net::SocketAddr,
    path::{Path, PathBuf},
    sync::Arc,
    time::{Duration, Instant},
};
use tokio::sync::{Mutex, OwnedMutexGuard, Semaphore, broadcast, watch};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Registry {
    listen: SocketAddr,
    queue_limit: usize,
    #[serde(default = "one_worker")]
    max_loaded_models: usize,
    startup_timeout_seconds: u64,
    shutdown_timeout_seconds: u64,
    profiles: BTreeMap<String, Profile>,
}
const fn one_worker() -> usize {
    1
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
    #[serde(default)]
    force_cpu: bool,
}
struct Worker {
    name: String,
    server: ServerState,
    last_used: Instant,
    reserved_until: Instant,
    device: String,
    stopping: bool,
}

struct WorkerStatus {
    details: Value,
    upstream: Option<String>,
}

struct ProfileSlot {
    name: String,
    worker: Arc<Mutex<Option<Worker>>>,
    status: watch::Sender<Option<WorkerStatus>>,
    events: broadcast::Sender<Value>,
}

impl ProfileSlot {
    fn publish(&self, worker: Option<&Worker>, active: bool) {
        let next = worker.map(|w| WorkerStatus {
            details: json!({
                "state": "ready",
                "profile": w.name,
                "device": w.device,
                "pid": w.server.handle.pid,
                "port": w.server.internal_port,
                "active_requests": u8::from(active),
                "reserved_seconds": w.reserved_until.saturating_duration_since(Instant::now()).as_secs()
            }),
            upstream: Some(w.server.internal_url.clone()),
        });
        let details = next.as_ref().map(|s| s.details.clone());
        self.status.send_replace(next);
        let _ = self.events.send(json!({
            "profile": self.name,
            "worker": details,
        }));
    }

    fn transition(&self, name: &str, state: &str) {
        let details = json!({"state":state,"profile":name,"active_requests":0});
        self.status.send_replace(Some(WorkerStatus {
            details: details.clone(),
            upstream: None,
        }));
        let _ = self.events.send(json!({
            "profile": self.name,
            "worker": details,
        }));
    }
}

struct Manager {
    registry: Registry,
    slots: BTreeMap<String, Arc<ProfileSlot>>,
    events: broadcast::Sender<Value>,
    shutdown: watch::Receiver<bool>,
    permits: Semaphore,
    admission: Mutex<()>,
    // Preserve the one-worker mode's queue across different profiles.
    serial: Option<Arc<Mutex<()>>>,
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

async fn headroom(config: &Config, minimum: u64) -> anyhow::Result<()> {
    if minimum == 0 || config.is_cpu_only() {
        return Ok(());
    }
    let device = config.device.to_string();
    let index: usize = device
        .strip_prefix("CUDA")
        .context("headroom checks need a single CUDA device")?
        .parse()?;
    let order = config
        .env
        .get("CUDA_VISIBLE_DEVICES")
        .cloned()
        .or_else(|| std::env::var("CUDA_VISIBLE_DEVICES").ok());
    let gpu = match order {
        Some(order) => order
            .split(',')
            .nth(index)
            .context("device outside CUDA_VISIBLE_DEVICES")?
            .to_owned(),
        None => index.to_string(),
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
    profile: Arc<ProfileSlot>,
    slot: OwnedMutexGuard<Option<Worker>>,
    _serial: Option<OwnedMutexGuard<()>>,
}
impl Session {
    fn active_worker(&self) -> &Worker {
        let worker = self.slot.as_ref().expect("acquired worker");
        self.profile.publish(Some(worker), true);
        worker
    }

    fn hold_response(self, response: Response) -> Response {
        response.map(|body| {
            Body::from_stream(async_stream::stream! {
                let _session = self;
                let mut data = body.into_data_stream();
                while let Some(chunk) = data.next().await {
                    yield chunk;
                }
            })
        })
    }
}

impl Drop for Session {
    fn drop(&mut self) {
        if let Some(w) = self.slot.as_mut() {
            w.last_used = Instant::now();
            if w.stopping {
                return;
            }
        }
        self.profile.publish(self.slot.as_ref(), false);
    }
}

impl Manager {
    fn profile_slot(&self, name: &str) -> Result<&Arc<ProfileSlot>, Failure> {
        self.slots
            .get(name)
            .ok_or_else(|| error(StatusCode::NOT_FOUND, "unknown profile"))
    }

    fn select_slot(&self, name: Option<&str>) -> Result<Option<&Arc<ProfileSlot>>, Failure> {
        if let Some(name) = name {
            return self.profile_slot(name).map(Some);
        }
        let mut loaded = self
            .slots
            .values()
            .filter(|slot| slot.status.borrow().is_some());
        let slot = loaded.next();
        if loaded.next().is_some() {
            return Err(error(
                StatusCode::CONFLICT,
                "multiple workers; specify a profile",
            ));
        }
        Ok(slot)
    }

    fn ollama_profile<'a>(&self, name: &'a str) -> Result<&'a str, Failure> {
        if name.is_empty() {
            return Err(error(StatusCode::BAD_REQUEST, "model required"));
        }
        if self.registry.profiles.contains_key(name) {
            return Ok(name);
        }
        name.strip_suffix(":latest")
            .filter(|id| self.registry.profiles.contains_key(*id))
            .ok_or_else(|| error(StatusCode::NOT_FOUND, "unknown profile"))
    }

    async fn stop(&self, profile: &ProfileSlot, slot: &mut Option<Worker>) {
        if let Some(worker) = slot.as_mut() {
            worker.stopping = true;
            profile.transition(&worker.name, "unloading");
            shutdown_server(
                &mut worker.server,
                Duration::from_secs(self.registry.shutdown_timeout_seconds),
            )
            .await;
            *slot = None;
        }
        profile.publish(None, false);
    }

    async fn make_room(&self) -> Result<(), Failure> {
        let occupied = self
            .slots
            .values()
            .filter(|slot| slot.status.borrow().is_some())
            .count();
        if occupied < self.registry.max_loaded_models {
            return Ok(());
        }

        let mut oldest = None;
        for profile in self.slots.values() {
            let Ok(mut slot) = profile.worker.try_lock() else {
                continue;
            };
            let Some(worker) = slot.as_mut() else {
                continue;
            };
            let dead = matches!(worker.server.handle.child.try_wait(), Ok(Some(_)));
            if dead || worker.stopping {
                drop(oldest);
                self.stop(profile, &mut slot).await;
                return Ok(());
            }
            if worker.reserved_until <= Instant::now()
                && oldest
                    .as_ref()
                    .is_none_or(|(last, _, _)| worker.last_used < *last)
            {
                oldest = Some((worker.last_used, profile, slot));
            }
        }
        let Some((_, profile, mut slot)) = oldest else {
            return Err(error(
                StatusCode::CONFLICT,
                "worker limit reached; loaded profiles are busy or reserved",
            ));
        };
        self.stop(profile, &mut slot).await;
        Ok(())
    }

    async fn acquire(&self, name: &str, allow_load: bool) -> Result<Session, Failure> {
        let profile = self.profile_slot(name)?.clone();
        let p = &self.registry.profiles[name];
        let permit = self
            .permits
            .try_acquire()
            .map_err(|_| error(StatusCode::TOO_MANY_REQUESTS, "queue full"))?;
        let serial = match &self.serial {
            Some(lock) => Some(lock.clone().lock_owned().await),
            None => None,
        };
        let mut session = Session {
            slot: profile.worker.clone().lock_owned().await,
            profile,
            _serial: serial,
        };

        if let Some(w) = session.slot.as_mut() {
            if w.stopping {
                self.stop(&session.profile, &mut session.slot).await;
            } else if w
                .server
                .handle
                .child
                .try_wait()
                .map_err(unavailable)?
                .is_none()
            {
                return Ok(session);
            } else {
                session.slot.take();
                session.profile.publish(None, false);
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
        if p.force_cpu {
            cfg.device = ComputeDevice::Cpu;
        }
        let path = resolve_model_path(&cfg.models_dir, &spec).map_err(unavailable)?;

        // Serialize cold starts through readiness so their memory checks see
        // allocations from the previous start and their port picks cannot race.
        let _admission = self.admission.lock().await;
        drop(permit);
        self.make_room().await?;
        session.profile.transition(name, "loading");
        headroom(&cfg, p.min_free_mib).await.map_err(unavailable)?;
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
            device: cfg.device.to_string(),
            stopping: false,
        });
        session.profile.publish(session.slot.as_ref(), false);
        Ok(session)
    }

    async fn maintain(&self) {
        for (name, profile) in &self.slots {
            let Ok(mut slot) = profile.worker.try_lock() else {
                continue;
            };
            if let Some(w) = slot.as_mut() {
                if w.stopping
                    || matches!(w.server.handle.child.try_wait(), Ok(Some(_)))
                    || (w.reserved_until <= Instant::now()
                        && w.last_used.elapsed().as_secs()
                            >= self.registry.profiles[name].idle_timeout_seconds)
                {
                    self.stop(profile, &mut slot).await;
                } else {
                    profile.publish(Some(w), false);
                }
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
    s.profile.publish(Some(w), false);
    let status = s.profile.status.borrow();
    Ok(Json(
        status.as_ref().expect("published worker").details.clone(),
    ))
}

const MAX_UNLOAD_WAIT_MS: u64 = 300_000;

#[derive(Deserialize, Default)]
#[serde(deny_unknown_fields)]
struct UnloadRequest {
    profile: Option<String>,
    device: Option<String>,
    #[serde(default)]
    all: bool,
    #[serde(default)]
    wait_ms: u64,
}

fn device_matches(worker_device: &str, filter: &str) -> bool {
    let worker = worker_device.trim().to_ascii_lowercase();
    let needle = filter.trim().to_ascii_lowercase();
    if worker == needle {
        return true;
    }
    if let Some(index) = needle.strip_prefix("gpu").or_else(|| {
        needle
            .chars()
            .all(|c| c.is_ascii_digit())
            .then_some(needle.as_str())
    }) && let Ok(num) = index.parse::<u32>()
    {
        return worker == format!("cuda{num}");
    }
    false
}

async fn lock_slot_for_unload(
    profile: &ProfileSlot,
    deadline: Option<Instant>,
) -> Result<tokio::sync::MutexGuard<'_, Option<Worker>>, Failure> {
    let Some(limit) = deadline else {
        return profile
            .worker
            .try_lock()
            .map_err(|_| error(StatusCode::CONFLICT, "worker busy"));
    };
    let remaining = limit.saturating_duration_since(Instant::now());
    if remaining.is_zero() {
        return profile
            .worker
            .try_lock()
            .map_err(|_| error(StatusCode::CONFLICT, "worker busy"));
    }
    tokio::time::timeout(remaining, profile.worker.lock())
        .await
        .map_err(|_| error(StatusCode::CONFLICT, "worker busy"))
}

fn runtime_snapshot(m: &Manager) -> Value {
    let workers: Vec<_> = m
        .slots
        .values()
        .filter_map(|slot| {
            slot.status
                .borrow()
                .as_ref()
                .map(|status| status.details.clone())
        })
        .collect();
    let mut v = match workers.as_slice() {
        [] => json!({"state":"idle","profile":null,"active_requests":0}),
        [worker] => worker.clone(),
        _ => {
            let state = if workers.iter().any(|w| w["state"] == "ready") {
                "ready"
            } else if workers.iter().any(|w| w["state"] == "loading") {
                "loading"
            } else {
                "unloading"
            };
            let active = workers
                .iter()
                .filter_map(|w| w["active_requests"].as_u64())
                .sum::<u64>();
            json!({"state":state,"profile":null,"active_requests":active})
        }
    };
    v["workers"] = json!(workers);
    v["max_loaded_models"] = json!(m.registry.max_loaded_models);
    v["uptime_seconds"] = json!(m.start.elapsed().as_secs());
    v["queued"] = json!(m.registry.queue_limit - m.permits.available_permits());
    v
}

async fn unload(
    State(m): State<Shared>,
    headers: HeaderMap,
    request: Option<Json<UnloadRequest>>,
) -> Result<Json<Value>, Failure> {
    // A simple browser POST can bypass CORS preflight.
    if headers.contains_key("origin") {
        return Err(error(StatusCode::FORBIDDEN, "browser unload disabled"));
    }
    let req = request.map_or_default(|Json(r)| r);
    if req.wait_ms > MAX_UNLOAD_WAIT_MS {
        return Err(error(
            StatusCode::BAD_REQUEST,
            "wait_ms exceeds maximum of 300000",
        ));
    }
    if req.profile.is_some() && (req.all || req.device.is_some()) {
        return Err(error(
            StatusCode::BAD_REQUEST,
            "specify profile alone or use all/device selectors",
        ));
    }
    let deadline = (req.wait_ms > 0).then(|| Instant::now() + Duration::from_millis(req.wait_ms));
    let mut unloaded = Vec::new();
    if req.all || req.device.is_some() {
        let candidates: Vec<_> = m
            .slots
            .values()
            .filter(|slot| {
                let status = slot.status.borrow();
                let Some(s) = status.as_ref() else {
                    return false;
                };
                match (
                    req.device.as_deref(),
                    s.details.get("device").and_then(Value::as_str),
                ) {
                    (Some(filter), Some(device)) => device_matches(device, filter),
                    _ => true,
                }
            })
            .cloned()
            .collect();
        for profile in candidates {
            let mut slot = lock_slot_for_unload(&profile, deadline).await?;
            let matches = slot.as_ref().is_some_and(|w| {
                req.device
                    .as_deref()
                    .is_none_or(|filter| device_matches(&w.device, filter))
            });
            if matches {
                unloaded.push(profile.name.clone());
                m.stop(&profile, &mut slot).await;
            }
        }
    } else if let Some(profile) = m.select_slot(req.profile.as_deref())? {
        let mut slot = lock_slot_for_unload(profile, deadline).await?;
        if slot.is_some() {
            unloaded.push(profile.name.clone());
            m.stop(profile, &mut slot).await;
        }
    }
    let mut snap = runtime_snapshot(&m);
    snap["unloaded"] = json!(unloaded);
    Ok(Json(snap))
}

async fn runtime(State(m): State<Shared>) -> Json<Value> {
    Json(runtime_snapshot(&m))
}

async fn events(
    State(m): State<Shared>,
) -> Sse<impl futures::Stream<Item = Result<Event, Infallible>>> {
    let mut rx = m.events.subscribe();
    let mut shutdown = m.shutdown.clone();
    let initial = runtime_snapshot(&m);
    let stream = async_stream::stream! {
        yield Ok(Event::default().event("runtime").data(initial.to_string()));
        loop {
            tokio::select! {
                _ = shutdown.changed() => {
                    if *shutdown.borrow() {
                        break;
                    }
                }
                msg = rx.recv() => match msg {
                    Ok(payload) => {
                        yield Ok(Event::default().event("worker").data(payload.to_string()));
                    }
                    Err(broadcast::error::RecvError::Lagged(_)) => {
                        yield Ok(Event::default().event("runtime").data(runtime_snapshot(&m).to_string()));
                    }
                    Err(broadcast::error::RecvError::Closed) => break,
                }
            }
        }
    };
    Sse::new(stream).keep_alive(KeepAlive::default())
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
                "min_free_mib": p.min_free_mib,
                "force_cpu": p.force_cpu
            })
        })
        .collect();
    Json(json!({"object":"list","data": data}))
}

async fn ollama_tags(State(m): State<Shared>) -> Json<OllamaTagsResponse> {
    let profiles = &m.registry.profiles;
    let models = profiles
        .keys()
        .map(|id| {
            let name = format!("{id}:latest");
            if id.rsplit('/').next().is_some_and(|part| part.contains(':'))
                || profiles.contains_key(&name)
            {
                ollama::model_info(id.clone())
            } else {
                ollama::model_info(name)
            }
        })
        .collect();
    Json(OllamaTagsResponse { models })
}

async fn ollama_show(
    State(m): State<Shared>,
    Json(request): Json<OllamaShowRequest>,
) -> Result<Json<OllamaShowResponse>, Failure> {
    let name = m.ollama_profile(request.model_name())?;
    Ok(Json(ollama::show_model(name)))
}

async fn ollama_chat(
    State(m): State<Shared>,
    Json(mut request): Json<OllamaChatRequest>,
) -> Result<Response, Failure> {
    let profile = m.ollama_profile(&request.model)?.to_owned();
    let requested_model = std::mem::replace(&mut request.model, profile);
    let session = m.acquire(&request.model, true).await?;
    let worker = session.active_worker();
    let response = ollama::chat_on(
        &m.client,
        &worker.server.internal_url,
        &requested_model,
        &request,
    )
    .await
    .map_err(|status| error(status, "model request failed"))?;
    Ok(session.hold_response(response))
}

async fn ollama_generate(
    State(m): State<Shared>,
    Json(mut request): Json<OllamaGenerateRequest>,
) -> Result<Response, Failure> {
    let profile = m.ollama_profile(&request.model)?.to_owned();
    let requested_model = std::mem::replace(&mut request.model, profile);
    let session = m.acquire(&request.model, true).await?;
    let worker = session.active_worker();
    let response = ollama::generate_on(
        &m.client,
        &worker.server.internal_url,
        &requested_model,
        &request,
    )
    .await
    .map_err(|status| error(status, "model request failed"))?;
    Ok(session.hold_response(response))
}

async fn probe(m: Shared, path: &str, profile: Option<&str>) -> Result<Response, Failure> {
    let url = m
        .select_slot(profile)?
        .and_then(|slot| {
            slot.status
                .borrow()
                .as_ref()
                .and_then(|status| status.upstream.clone())
        })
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
    let w = session.active_worker();
    let upstream = m
        .client
        .post(format!("{}/v1/chat/completions", w.server.internal_url))
        .json(&body)
        .send()
        .await
        .map_err(unavailable)?;
    let status = upstream.status();
    let headers = upstream.headers().get("content-type").cloned();
    let mut response = (status, Body::from_stream(upstream.bytes_stream())).into_response();
    if let Some(value) = headers {
        response.headers_mut().insert("content-type", value);
    }
    Ok(session.hold_response(response))
}

fn build_router(manager: Shared) -> Router {
    Router::new()
        .route("/", head(|| async { StatusCode::OK }))
        .route("/health", get(|| async { StatusCode::OK }))
        .route(
            "/ready",
            get(
                |State(m), Query(q): Query<BTreeMap<String, String>>| async move {
                    probe(m, "/health", q.get("profile").map(String::as_str)).await
                },
            ),
        )
        .route(
            "/props",
            get(
                |State(m), Query(q): Query<BTreeMap<String, String>>| async move {
                    probe(m, "/props", q.get("profile").map(String::as_str)).await
                },
            ),
        )
        .route("/api/runtime", get(runtime))
        .route("/api/events", get(events))
        .route("/api/profiles", get(profiles))
        .route("/v1/models", get(profiles))
        .route("/api/load", post(load))
        .route("/api/unload", post(unload))
        .route("/api/version", get(ollama::version))
        .route("/api/tags", get(ollama_tags))
        .route("/api/show", post(ollama_show))
        .route("/api/chat", post(ollama_chat))
        .route("/api/generate", post(ollama_generate))
        .route("/v1/chat/completions", post(chat))
        .layer(DefaultBodyLimit::max(32 * 1024 * 1024))
        .with_state(manager)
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
    ensure!(
        registry.max_loaded_models > 0,
        "max_loaded_models must be positive"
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
    let (events_tx, _) = broadcast::channel(128);
    let (shutdown_tx, shutdown_rx) = watch::channel(false);
    let slots = registry
        .profiles
        .keys()
        .map(|name| {
            let slot = ProfileSlot {
                name: name.clone(),
                worker: Arc::new(Mutex::new(None)),
                status: watch::channel(None).0,
                events: events_tx.clone(),
            };
            (name.clone(), Arc::new(slot))
        })
        .collect();
    let m = Arc::new(Manager {
        permits: Semaphore::new(registry.queue_limit),
        serial: (registry.max_loaded_models == 1).then(|| Arc::new(Mutex::new(()))),
        registry,
        slots,
        events: events_tx,
        shutdown: shutdown_rx,
        admission: Mutex::new(()),
        client: reqwest::Client::builder()
            .no_proxy()
            .redirect(reqwest::redirect::Policy::none())
            .build()?,
        start: Instant::now(),
    });
    let app = build_router(m.clone());
    let manager = m.clone();
    let monitor = tokio::spawn(async move {
        loop {
            tokio::time::sleep(Duration::from_secs(1)).await;
            manager.maintain().await;
        }
    });
    tracing::info!("daemon listening on {}", m.registry.listen);
    let result = axum::serve(listener, app)
        .with_graceful_shutdown(async move {
            super::shutdown_signal().await;
            let _ = shutdown_tx.send(true);
        })
        .await;
    monitor.abort();
    let _ = monitor.await;
    futures::future::join_all(m.slots.values().map(|profile| async {
        let mut slot = profile.worker.lock().await;
        m.stop(profile, &mut slot).await;
    }))
    .await;
    Ok(result?)
}
