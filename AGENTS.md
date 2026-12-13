# Working on llama.rs

## Project Overview

**llama.rs** is a Rust CLI tool that wraps llama.cpp binaries (`llama-server`, `llama-cli`) in an Ollama-like interface. It spawns llama.cpp as child processes and proxies their APIs, adding an Ollama-compatible layer on top. The goal is seamless integration with frontends like OpenWebUI and LibreChat.

This is **not** a full Ollama replacement. Single-model-per-session, no auth, no clustering.

## Rust builds

Run commands from the repository root. Use `cargo check` for quick feedback.

| Task | Command |
| --- | --- |
| Build for development | `just build --debug` |
| Run `llama` in development | `just run` followed by program arguments |
| Build with moderate optimization and incremental compilation | `just fast` |
| Run the optimized local build | `cargo run --profile fast --bin llama -- <args>` |
| Build for distribution with UPX | `just build` |

The optional `fast` profile skips LTO and UPX. It creates separate artifacts
under `target/fast/`. Keep `just install` on the release build.

Keep CPU and linker flags in Cargo configuration. Switching `RUSTFLAGS`
between commands can force a rebuild. For slow builds, start with
`cargo build --timings` and check `sccache --show-stats` when available.

In the shared checkout, local dev and test builds use incremental compilation.
The 20 GiB limit applies only to `sccache`. Weekly cleanup removes
incremental state after 7 days without writes and other intermediates after
30 days. Avoid routine `cargo clean` calls so the next build can reuse work.

For local work, `just test` runs the library, CLI and API tests serially.
`just test --integration` runs the live server suite.

## Build & Run

```bash
cargo build                          # debug build
cargo build --release                # release build
cargo run -- serve model.gguf        # run server
cargo run -- run model.gguf          # interactive REPL
cargo test                           # all tests
cargo test <name>                    # single test
cargo clippy -- -D warnings          # lint (must pass clean)
cargo fmt --check                    # format check
```

**Quality gate** (must pass before every commit):

```bash
cargo fmt --check && cargo clippy -- -D warnings && cargo test
```

## Architecture

See `docs/architecture.md` for full details. Key layers:

```
┌──────────────────────────────────────────────┐
│  CLI (clap)                                  │
│  llama run | serve | pull | ls | rm          │
├──────────────────────────────────────────────┤
│  Config (env vars + defaults)                │
├──────────────┬───────────────┬───────────────┤
│  Process Mgr │  Download Mgr │  Model Mgr    │
│  (spawn      │  (HuggingFace │  (list/rm     │
│   llama-cpp) │   parallel)   │   GGUFs)      │
├──────────────┴───────────────┴───────────────┤
│  API Proxy Layer (axum)                      │
│  ├─ / + fallback   llama.cpp UI passthrough  │
│  ├─ /v1/*          OpenAI body passthrough   │
│  └─ /api/*         Ollama translation(NDJSON)│
└──────────────────────────────────────────────┘
```

- **Child process model**: llama-server/llama-cli are spawned as subprocesses, not linked via FFI
- **Axum** for the public HTTP server and streaming response bodies
- **Two API surfaces**: OpenAI-compatible (SSE passthrough from llama-server) and Ollama-compatible (NDJSON translation)
- **Generic passthrough** exposes llama.cpp's built-in UI and native routes

## Code Conventions

- Rust 2024 edition, MSRV 1.100.1+
- `anyhow` for application errors, `thiserror` for library-style errors in public APIs
- All async code on tokio runtime
- No `unwrap()` in non-test code — use `?` or `.expect("reason")`
- No `unsafe` — we spawn processes, not FFI
- `tracing` for structured logging (not `println!`)

## Key Design Decisions

- Env-var-driven config mirrors the original shell script — makes Docker deployments trivial
- Model directory uses HuggingFace org/repo structure: `$LLAMA_MODELS_DIR/org/repo/file.gguf`
- OpenAI API is a direct passthrough to llama-server (no translation needed)
- Ollama API requires format translation (SSE ↔ NDJSON, field name mapping)

## Documentation

Detailed documentation lives in `docs/`:

- `architecture.md` — full system design
- `usage.md` — installation, commands, model management, and troubleshooting
- `configuration.md` — environment variables, YAML profiles, and engine arguments
- `api.md` — web UI and OpenAI/Ollama-compatible endpoints
