## Multiple models on one daemon endpoint

llama.rs 0.4.0 lets one daemon serve OpenAI and Ollama clients while running
several llama.cpp workers on private loopback ports. Clients use the same
address and select a registered profile by model name. The daemon starts idle
and loads each model on its first request.

- Set `max_loaded_models: 2` in the daemon registry to keep two models loaded
  and serve them concurrently. The default is one. At capacity the daemon
  evicts the least recently used idle worker without a reservation.
- Ollama clients can discover profiles through `/api/tags` and use
  `/api/chat` or `/api/generate` with JSON or NDJSON streaming.
- Set `force_cpu: true` on a daemon profile to run a small utility model on CPU
  alongside a GPU worker. This overrides inherited offload settings for the
  main model, draft model, KV cache, and projector. For standalone commands,
  use `llama serve --device cpu` or `llama run --device cpu`.

### Example registry

```yaml
listen: 127.0.0.1:8090
queue_limit: 32
startup_timeout_seconds: 180
shutdown_timeout_seconds: 10
max_loaded_models: 2
profiles:
  assistant:
    config: assistant.yaml
    idle_timeout_seconds: 300
  utility:
    config: utility.yaml
    idle_timeout_seconds: 120
    force_cpu: true
```

Start it with `llama daemon --config daemon.yaml`. Inspect workers through
`/api/runtime` and target one with `/ready?profile=utility`,
`/props?profile=utility`, or `POST /api/unload` with `{"profile":"utility"}`.

### Install

The release includes an Arch Linux x86-64 package, a source archive, and SHA-256
checksums. The wrapper uses a separately installed `llama-server` or
`llama-cli`. Building from source requires Rust 1.100.1 or newer.

```sh
sudo pacman -U llama.rs-0.4.0-1-x86_64.pkg.tar.zst
```

[Full changelog](https://github.com/delfianto/llama.rs/compare/v0.3.1...v0.4.0)
