#![cfg(unix)]
#![allow(clippy::unwrap_used)]
//! Exercise the actual supervisor and a tiny local worker, without a model or GPU.
use reqwest::{Client, StatusCode};
use serde_json::{Value, json};
use std::{fs, os::unix::fs::PermissionsExt, time::Duration};
use tokio::process::Command;

fn launch(dir: &std::path::Path) -> (tokio::process::Child, String) {
    let binary = dir.join("llama-server");
    fs::write(&binary, include_str!("fixtures/worker.py")).unwrap();
    fs::set_permissions(binary, fs::Permissions::from_mode(0o755)).unwrap();
    fs::write(dir.join("model.gguf"), b"fixture").unwrap();
    fs::write(dir.join("worker.yaml"),format!("paths:\n  bin_dir: {0}\n  models_dir: {0}\n  model: model.gguf\ncompute:\n  device: cpu\n",dir.display())).unwrap();
    let port = llama_rs::process::server::find_free_port().unwrap();
    fs::write(
        dir.join("daemon.yaml"),
        format!(
            "listen: 127.0.0.1:{port}
queue_limit: 1
startup_timeout_seconds: 5
shutdown_timeout_seconds: 1
profiles:
  a: {{config: worker.yaml, idle_timeout_seconds: 30}}
  b: {{config: worker.yaml, idle_timeout_seconds: 1}}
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
