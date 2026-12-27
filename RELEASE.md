## On-demand local inference

With llama.rs 0.3.0, a local application can send text and image requests to one
stable endpoint and let the daemon manage GPU memory between jobs. The daemon
starts without loading weights and runs at most one llama.cpp worker at a time.

### What’s new

- Select a registered YAML profile with the OpenAI chat `model` field. The daemon
  loads it on demand, reuses it for subsequent requests and unloads it after the
  configured idle timeout. Streaming and structured JSON requests are supported.
- Discover profiles with `GET /v1/models`, inspect the worker with `GET /api/runtime`,
  and preload or release it with `POST /api/load` and `POST /api/unload`.
- Reserve a profile for up to an hour during a captioning batch. Active streams
  block unloading. Optional NVIDIA memory checks run before worker startup.
- Check supervisor liveness at `/health` and worker readiness at `/ready`.
  Both daemon and foreground serving handle SIGTERM.
- Run the optional Ollama compatibility suite with `just test-ollama`.
  The three CLI tests find `ollama` on `PATH`. The six HTTP checks only need a live server.

### Getting started

Install the Arch Linux x86-64 package from this release or build the source archive
with Rust 1.100.1 or newer.

```sh
sudo pacman -U llama.rs-0.3.0-1-x86_64.pkg.tar.zst
```

The package installs `/usr/bin/llama`. Install llama.cpp and supply your own
weights and projector files separately. Adapt the
[registry](https://github.com/delfianto/llama.rs/blob/v0.3.0/examples/daemon.yaml)
to your existing profiles, then run

```sh
llama daemon --config /path/to/daemon.yaml
```

See the [REST guide](https://github.com/delfianto/llama.rs/blob/v0.3.0/docs/api.md#on-demand-inference)
and [systemd user unit](https://github.com/delfianto/llama.rs/blob/v0.3.0/examples/llama.service).
For the Arch package, set the unit's executable path to `/usr/bin/llama`.

### Upgrade notes

Existing `llama serve` commands and model profiles continue to work. Keep using
`serve` for the web UI, Ollama API and native llama.cpp routes. Daemon mode is
opt-in, loopback-only and unauthenticated. A profile switch stops the old worker
before loading the next one. Release the worker before handing the GPU to a trainer.

[Full changelog](https://github.com/delfianto/llama.rs/compare/v0.2.3...v0.3.0)
