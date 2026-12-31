#![cfg(unix)]
#![allow(clippy::unwrap_used)]
//! Exercise the actual supervisor and a tiny local worker, without a model or GPU.
use reqwest::{Client, StatusCode};
use serde_json::{Value, json};
use std::{fs, os::unix::fs::PermissionsExt, time::Duration};
use tokio::process::Command;

fn launch(dir: &std::path::Path) -> (tokio::process::Child, String) {
    launch_with_limit(dir, 1)
}

fn launch_with_limit(dir: &std::path::Path, limit: usize) -> (tokio::process::Child, String) {
    let binary = dir.join("llama-server");
    fs::write(&binary, include_str!("fixtures/worker.py")).unwrap();
    fs::set_permissions(binary, fs::Permissions::from_mode(0o755)).unwrap();
    fs::write(dir.join("model.gguf"), b"fixture").unwrap();
    fs::write(dir.join("worker.yaml"),format!("paths:\n  bin_dir: {0}\n  models_dir: {0}\n  model: model.gguf\ncompute:\n  device: cpu\n",dir.display())).unwrap();
    fs::write(dir.join("cpu-override.yaml"), format!(
        "paths:\n  bin_dir: {0}\n  models_dir: {0}\n  model: model.gguf\ncompute:\n  device: gpu0\nextra_args: [--device, CUDA1, --gpu-layers, '99']\nenv:\n  LLAMA_ARG_DEVICE: CUDA1\n",
        dir.display()
    )).unwrap();
    let port = llama_rs::process::server::find_free_port().unwrap();
    let idle_b = if limit == 1 { 1 } else { 30 };
    fs::write(
        dir.join("daemon.yaml"),
        format!(
            "listen: 127.0.0.1:{port}
queue_limit: 1
max_loaded_models: {limit}
startup_timeout_seconds: 5
shutdown_timeout_seconds: 1
profiles:
  a: {{config: worker.yaml, idle_timeout_seconds: 30}}
  b: {{config: cpu-override.yaml, idle_timeout_seconds: {idle_b}, force_cpu: true, min_free_mib: 65536}}
  c: {{config: worker.yaml, idle_timeout_seconds: 30}}
"
        ),
    )
    .unwrap();
    let daemon = Command::new(env!("CARGO_BIN_EXE_llama"))
        .current_dir(dir)
        .args(["daemon", "--config", "daemon.yaml"])
        .kill_on_drop(true)
        .spawn()
        .unwrap();
    let base = format!("http://127.0.0.1:{port}");
    (daemon, base)
}

#[tokio::test]
async fn daemon_lifecycle() {
    let temp = tempfile::tempdir().unwrap();
    let (mut daemon, base) = launch(temp.path());
    let client = Client::builder()
        .no_proxy()
        .timeout(Duration::from_secs(8))
        .build()
        .unwrap();
    let get = |path: &str| client.get(format!("{base}/{path}"));
    let post = |path: &str| client.post(format!("{base}/{path}"));
    for _ in 0..100 {
        if get("health").send().await.is_ok() {
            break;
        }
        tokio::time::sleep(Duration::from_millis(30)).await;
    }
    assert_eq!(
        get("ready").send().await.unwrap().status(),
        StatusCode::SERVICE_UNAVAILABLE
    );
    assert_eq!(
        post("api/load")
            .json(&json!({"profile":"../worker.yaml"}))
            .send()
            .await
            .unwrap()
            .status(),
        StatusCode::NOT_FOUND
    );
    let chat =
        |model: &str| post("v1/chat/completions").json(&json!({"model":model,"messages":[]}));
    let first = chat("a")
        .send()
        .await
        .unwrap()
        .json::<Value>()
        .await
        .unwrap();
    assert_eq!(first["model"], "a");
    let loaded = post("api/load")
        .json(&json!({"profile":"a","reserve_seconds":10}))
        .send()
        .await
        .unwrap()
        .json::<Value>()
        .await
        .unwrap();
    assert_eq!(loaded["pid"], first["pid"]);
    assert_eq!(
        chat("b").send().await.unwrap().status(),
        StatusCode::CONFLICT
    );
    assert!(
        post("api/unload")
            .send()
            .await
            .unwrap()
            .status()
            .is_success()
    );
    let mut stream = post("v1/chat/completions")
        .json(&json!({"model":"b","stream":true}))
        .send()
        .await
        .unwrap();
    assert!(stream.chunk().await.unwrap().is_some());
    assert_eq!(
        post("api/unload").send().await.unwrap().status(),
        StatusCode::CONFLICT
    );
    assert!(stream.text().await.unwrap().contains("[DONE]"));
    assert!(get("ready").send().await.unwrap().status().is_success());
    tokio::time::sleep(Duration::from_millis(2300)).await;
    let state = get("api/runtime")
        .send()
        .await
        .unwrap()
        .json::<Value>()
        .await
        .unwrap();
    assert_eq!(state["state"], "idle");
    nix::sys::signal::kill(
        nix::unistd::Pid::from_raw(i32::try_from(daemon.id().unwrap()).unwrap()),
        nix::sys::signal::Signal::SIGTERM,
    )
    .unwrap();
    assert!(
        tokio::time::timeout(Duration::from_secs(3), daemon.wait())
            .await
            .unwrap()
            .unwrap()
            .success()
    );
}

#[tokio::test]
async fn daemon_ollama_routes_share_worker_lifecycle() {
    let temp = tempfile::tempdir().unwrap();
    let (_daemon, base) = launch(temp.path());
    let client = Client::builder()
        .no_proxy()
        .timeout(Duration::from_secs(8))
        .build()
        .unwrap();
    let get = |path: &str| client.get(format!("{base}/{path}"));
    let post = |path: &str| client.post(format!("{base}/{path}"));
    for _ in 0..100 {
        if client
            .head(&base)
            .send()
            .await
            .is_ok_and(|res| res.status().is_success())
        {
            break;
        }
        tokio::time::sleep(Duration::from_millis(30)).await;
    }

    let tags: Value = get("api/tags").send().await.unwrap().json().await.unwrap();
    assert_eq!(tags["models"][0]["name"], "a:latest");
    assert_eq!(tags["models"][1]["name"], "b:latest");
    let shown: Value = post("api/show")
        .json(&json!({"name": "a:latest"}))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(shown["modelfile"], "FROM a");
    assert_eq!(
        get("ready").send().await.unwrap().status(),
        StatusCode::SERVICE_UNAVAILABLE
    );
    assert_eq!(
        post("api/chat")
            .json(&json!({"model":"missing:latest","messages":[]}))
            .send()
            .await
            .unwrap()
            .status(),
        StatusCode::NOT_FOUND
    );

    let chat: Value = post("api/chat")
        .json(&json!({"model":"a:latest","messages":[{"role":"user","content":"Hello"}],"stream":false}))
        .send().await.unwrap().json().await.unwrap();
    assert_eq!(chat["model"], "a:latest");
    assert_eq!(chat["message"]["content"], "fixture reply");
    let active: Value = get("api/runtime")
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let openai: Value = post("v1/chat/completions")
        .json(&json!({"model":"a","messages":[]}))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(active["pid"], openai["pid"]);

    let mut stream = post("api/generate")
        .json(&json!({"model":"b:latest","prompt":"Hello"}))
        .send()
        .await
        .unwrap();
    assert_eq!(stream.headers()["content-type"], "application/x-ndjson");
    let first = stream.chunk().await.unwrap().unwrap();
    let first: Value = serde_json::from_slice(&first).unwrap();
    assert_eq!(first["model"], "b:latest");
    assert_eq!(first["response"], "fixture reply");
    assert_eq!(
        post("api/unload").send().await.unwrap().status(),
        StatusCode::CONFLICT
    );
    let rest = stream.text().await.unwrap();
    let done: Value = serde_json::from_str(rest.trim()).unwrap();
    assert_eq!(done["done"], true);

    let switched: Value = get("api/runtime")
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(switched["profile"], "b");
    assert_ne!(switched["pid"], active["pid"]);
    assert!(
        post("api/unload")
            .send()
            .await
            .unwrap()
            .status()
            .is_success()
    );
}

async fn response_json(request: reqwest::RequestBuilder) -> Value {
    request
        .send()
        .await
        .unwrap()
        .error_for_status()
        .unwrap()
        .json()
        .await
        .unwrap()
}

#[tokio::test]
async fn daemon_routes_concurrent_workers_and_can_force_cpu() {
    let temp = tempfile::tempdir().unwrap();
    let (mut daemon, base) = launch_with_limit(temp.path(), 2);
    let client = Client::builder()
        .no_proxy()
        .timeout(Duration::from_secs(8))
        .build()
        .unwrap();
    let get = |path: &str| client.get(format!("{base}/{path}"));
    let post = |path: &str| client.post(format!("{base}/{path}"));
    for _ in 0..100 {
        if get("health").send().await.is_ok() {
            break;
        }
        tokio::time::sleep(Duration::from_millis(30)).await;
    }
    let chat =
        |model: &str| post("v1/chat/completions").json(&json!({"model":model,"messages":[]}));
    let a =
        response_json(post("api/load").json(&json!({"profile":"a","reserve_seconds":30}))).await;
    let b = response_json(chat("b")).await;
    assert_ne!(a["pid"], b["pid"]);
    let state = response_json(get("api/runtime")).await;
    assert_eq!(state["max_loaded_models"], 2);
    assert_eq!(state["workers"].as_array().unwrap().len(), 2);
    assert_ne!(state["workers"][0]["port"], state["workers"][1]["port"]);
    assert_eq!(state["workers"][1]["device"], "CPU");
    assert_eq!(
        get("props").send().await.unwrap().status(),
        StatusCode::CONFLICT
    );
    let props = response_json(get("props?profile=b")).await;
    assert_eq!(props["pid"], b["pid"]);
    assert!(props["placement_env"].is_null());
    let args = props["argv"].as_array().unwrap();
    assert!(args.windows(2).any(|p| p == ["--device", "none"]));
    assert!(args.windows(2).any(|p| p == ["-ngl", "0"]));
    assert!(!args.iter().any(|arg| arg == "CUDA1" || arg == "99"));

    let stream_for = |model: &str| {
        post("v1/chat/completions").json(&json!({"model":model,"messages":[],"stream":true}))
    };
    let mut stream = stream_for("a").send().await.unwrap();
    assert!(stream.chunk().await.unwrap().is_some());
    let same_b = response_json(chat("b")).await;
    assert_eq!(same_b["pid"], b["pid"]);
    assert_eq!(
        post("api/unload")
            .json(&json!({"profile":"a"}))
            .send()
            .await
            .unwrap()
            .status(),
        StatusCode::CONFLICT
    );
    assert!(stream.text().await.unwrap().contains("[DONE]"));

    let mut busy_b = stream_for("b").send().await.unwrap();
    assert!(busy_b.chunk().await.unwrap().is_some());
    assert_eq!(
        chat("c").send().await.unwrap().status(),
        StatusCode::CONFLICT
    );
    assert!(busy_b.text().await.unwrap().contains("[DONE]"));

    // The third profile reclaims the idle worker, preserving the reservation on a.
    chat("c").send().await.unwrap().error_for_status().unwrap();
    assert_eq!(
        get("ready?profile=b").send().await.unwrap().status(),
        StatusCode::SERVICE_UNAVAILABLE
    );
    let still_a = response_json(chat("a")).await;
    assert_eq!(still_a["pid"], a["pid"]);
    post("api/unload")
        .json(&json!({"profile":"c"}))
        .send()
        .await
        .unwrap()
        .error_for_status()
        .unwrap();
    assert!(
        get("ready?profile=a")
            .send()
            .await
            .unwrap()
            .status()
            .is_success()
    );

    nix::sys::signal::kill(
        nix::unistd::Pid::from_raw(i32::try_from(daemon.id().unwrap()).unwrap()),
        nix::sys::signal::Signal::SIGTERM,
    )
    .unwrap();
    assert!(
        tokio::time::timeout(Duration::from_secs(3), daemon.wait())
            .await
            .unwrap()
            .unwrap()
            .success()
    );
}

#[tokio::test]
#[allow(clippy::too_many_lines)]
async fn daemon_events_and_cooperative_drain_unload() {
    let temp = tempfile::tempdir().unwrap();
    let (mut daemon, base) = launch_with_limit(temp.path(), 2);
    let client = Client::builder()
        .no_proxy()
        .timeout(Duration::from_secs(8))
        .build()
        .unwrap();
    let get = |path: &str| client.get(format!("{base}/{path}"));
    let post = |path: &str| client.post(format!("{base}/{path}"));
    for _ in 0..100 {
        if get("health").send().await.is_ok() {
            break;
        }
        tokio::time::sleep(Duration::from_millis(30)).await;
    }

    let mut sse = get("api/events").send().await.unwrap();
    assert!(sse.status().is_success());
    let first_sse = tokio::time::timeout(Duration::from_secs(3), sse.chunk())
        .await
        .unwrap()
        .unwrap()
        .unwrap();
    let first_text = String::from_utf8_lossy(&first_sse);
    assert!(first_text.contains("event: runtime"), "{first_text}");
    assert!(first_text.contains("\"state\":\"idle\""), "{first_text}");

    let mut stream = post("v1/chat/completions")
        .json(&json!({"model":"a","messages":[],"stream":true}))
        .send()
        .await
        .unwrap();
    assert!(stream.chunk().await.unwrap().is_some());

    assert_eq!(
        post("api/unload")
            .json(&json!({"profile":"a","wait_ms":0}))
            .send()
            .await
            .unwrap()
            .status(),
        StatusCode::CONFLICT
    );
    assert_eq!(
        post("api/unload")
            .json(&json!({"profile":"a","all":true}))
            .send()
            .await
            .unwrap()
            .status(),
        StatusCode::BAD_REQUEST
    );
    assert_eq!(
        post("api/unload")
            .json(&json!({"all":true,"wait_ms":300_001}))
            .send()
            .await
            .unwrap()
            .status(),
        StatusCode::BAD_REQUEST
    );

    let drain_client = client.clone();
    let drain_url = format!("{base}/api/unload");
    let drain_task = tokio::spawn(async move {
        drain_client
            .post(drain_url)
            .json(&json!({"profile":"a","wait_ms":5000}))
            .send()
            .await
            .unwrap()
            .error_for_status()
            .unwrap()
            .json::<Value>()
            .await
            .unwrap()
    });
    tokio::time::sleep(Duration::from_millis(80)).await;
    assert!(!drain_task.is_finished());
    assert!(stream.text().await.unwrap().contains("[DONE]"));
    let drained = drain_task.await.unwrap();
    assert_eq!(drained["state"], "idle");
    assert_eq!(drained["unloaded"], json!(["a"]));

    let mut saw_events = String::new();
    let deadline = tokio::time::Instant::now() + Duration::from_secs(2);
    while tokio::time::Instant::now() < deadline && !saw_events.contains("event: worker") {
        if let Ok(Ok(Some(chunk))) =
            tokio::time::timeout(Duration::from_millis(250), sse.chunk()).await
        {
            saw_events.push_str(&String::from_utf8_lossy(&chunk));
        }
    }
    assert!(saw_events.contains("event: worker"), "{saw_events}");
    assert!(saw_events.contains("\"profile\":\"a\""), "{saw_events}");

    post("api/load")
        .json(&json!({"profile":"a"}))
        .send()
        .await
        .unwrap()
        .error_for_status()
        .unwrap();
    post("api/load")
        .json(&json!({"profile":"b"}))
        .send()
        .await
        .unwrap()
        .error_for_status()
        .unwrap();

    // Regression: unloading a non-matching device must not lock or 409 on a streaming CPU worker.
    let mut busy_stream = post("v1/chat/completions")
        .json(&json!({"model":"a","stream":true,"messages":[{"role":"user","content":"slow"}]}))
        .send()
        .await
        .unwrap()
        .error_for_status()
        .unwrap();
    let first_chunk = busy_stream.chunk().await.unwrap().unwrap();
    assert!(!first_chunk.is_empty());

    let untouched = post("api/unload")
        .json(&json!({"device":"cuda0","wait_ms":0}))
        .send()
        .await
        .unwrap()
        .error_for_status()
        .unwrap()
        .json::<Value>()
        .await
        .unwrap();
    assert_eq!(untouched["unloaded"], json!([]));
    assert_eq!(untouched["workers"].as_array().unwrap().len(), 2);

    assert!(busy_stream.text().await.unwrap().contains("[DONE]"));

    let cleared = post("api/unload")
        .json(&json!({"all":true,"wait_ms":2000}))
        .send()
        .await
        .unwrap()
        .error_for_status()
        .unwrap()
        .json::<Value>()
        .await
        .unwrap();
    assert_eq!(cleared["state"], "idle");
    assert_eq!(cleared["unloaded"].as_array().unwrap().len(), 2);

    nix::sys::signal::kill(
        nix::unistd::Pid::from_raw(i32::try_from(daemon.id().unwrap()).unwrap()),
        nix::sys::signal::Signal::SIGTERM,
    )
    .unwrap();
    assert!(
        tokio::time::timeout(Duration::from_secs(3), daemon.wait())
            .await
            .unwrap()
            .unwrap()
            .success()
    );
}
