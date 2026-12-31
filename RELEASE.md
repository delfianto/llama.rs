Add cooperative daemon lifecycle endpoints for event-driven orchestration and graceful VRAM handoff alongside a separate llama.cpp installation (`llama-server` and `llama-cli`).

## Changes

- Added `GET /api/events` (SSE stream emitting an initial `runtime` snapshot followed by real-time `worker` state transitions).
- Added cooperative `POST /api/unload` selectors (`device`, `all`, and `wait_ms` up to `300000` ms) to drain in-flight streams before releasing workers; device filters accept `CUDA0`, `gpu0`, `0`, and `cpu`.
- Updated `POST /api/unload` to return the updated runtime snapshot including `unloaded` profile IDs.
- Closed open `/api/events` SSE streams immediately on `SIGTERM` so graceful daemon shutdown completes without waiting for SSE clients.

## Arch Linux packages

| Package suffix | CPU target |
| --- | --- |
| `-x86_64_v3.pkg.tar.zst` | Generic x86-64-v3. Use this on Zen 4 and other v3-capable CPUs. |
| `-x86_64_v4.pkg.tar.zst` | AMD Zen 5 (`znver5`). |

Installing optimized packages requires a compatible CPU and pacman architecture configuration. For baseline x86-64 or a CPU below v3, build from the tagged checkout using `arch/PKGBUILD`. Verify downloads with `SHA256SUMS`.

[Full changelog](https://github.com/delfianto/llama.rs/compare/v0.4.1...v0.4.2)

Build profile: Rust 1.101.0 at optimization level 3, one codegen unit, fat LTO, and Clang/LLD 23.1.7. Each package was installed and smoke-tested in a disposable Arch environment.
