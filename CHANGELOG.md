# Changelog

All notable changes to `llama.rs` are documented here.

## [0.4.3] - 2027-01-01

### Fixed

- `POST /api/unload` now filters out slots whose published device does not
  match the requested `device` selector before locking the worker mutex. A
  streaming worker on an unrelated device (for example CPU) no longer blocks
  or triggers HTTP `409 Conflict` when unloading another device (such as
  `CUDA0`). Unknown/transitioning slots remain candidates and the locked
  recheck is retained.

## [0.4.2] - 2026-12-31

### Added

- `GET /api/events` Server-Sent Events stream emitting an initial `runtime`
  snapshot followed by real-time `worker` state transition events.
- Cooperative `POST /api/unload` selectors (`device`, `all`, and bounded
  `wait_ms` up to `300000` ms) to drain in-flight streams before releasing
  worker VRAM. Device matching accepts aliases such as `CUDA0`, `gpu0`, `0`,
  and `cpu`.

### Changed

- `POST /api/unload` returns the updated runtime snapshot with an `unloaded`
  list of stopped profile IDs.
- Open `/api/events` SSE streams close immediately on `SIGTERM` during graceful
  daemon shutdown.

## [0.4.0] - 2026-12-29

### Added

- The daemon serves Ollama-compatible model discovery, chat, and generation
  alongside OpenAI requests. Either API can load a registered profile on demand.
- Set `max_loaded_models` to run several model workers on private loopback ports
  behind one daemon endpoint. Streams, reservations, and idle timeouts are
  tracked per profile. At capacity, the daemon evicts the least recently used
  idle worker without a reservation.
- Set `force_cpu: true` on a daemon profile to override inherited GPU placement
  settings. CPU device selection also disables draft, KV cache, and projector
  offload in standalone commands.

### Changed

- The runtime API reports each worker's profile, PID, private port, and device.
  Use `?profile=NAME` on readiness and properties endpoints or send a profile
  name with an unload request to target a worker.
- The daemon still defaults to one loaded model. CUDA memory checks use the
  worker's effective `CUDA_VISIBLE_DEVICES` setting.

## [0.3.1] - 2026-12-29

### Added

- YAML profile `env:` map passes custom environment variables (e.g.
  `QWEN4_LOOP_ADAPTER`, `QWEN4_ANTI_SPIRAL`) to child `llama-server`
  (`serve` and `daemon`) and `llama-cli` (`run`) processes.
- Child profiles merge `env:` keys over inherited base layers; setting a key
  to `null` clears the inherited variable.
- Profile validation rejects empty env keys, keys containing `=` or NUL bytes,
  and values containing NUL bytes.
- `llama config --args` prefixes shell-quoted `KEY=VALUE` assignments before
  the binary command line.

### Changed

- Profile `env.LLAMA_LOG_VERBOSITY` overrides the default `"0"` child verbosity
  suppression.

## [0.3.0] - 2026-12-27

### Added

- `llama daemon --config` serves registered profiles on loopback with one worker,
  lazy loading, serialized requests, idle unloading and optional CUDA memory checks.
- OpenAI chat completions support profile selection, multimodal inputs and streaming.
- REST endpoints expose worker readiness, profile discovery, runtime state,
  reservations and explicit loading and unloading.
- Example daemon registry, systemd user unit and an offline lifecycle test
  using a Python 3 fixture on Unix.

### Changed

- `llama serve` handles SIGTERM for supervised shutdown.
- The live Ollama suite runs through `just test-ollama`. CLI checks use `PATH`,
  and HTTP checks run without the Ollama executable.

## [0.2.3] - 2026-12-13

### Added

- Shared configuration layer: `base.yaml` is discovered beside a profile, or loaded
  with `--base FILE`, from `$LLAMA_CONFIG_DIR`, or through explicit `extends:` chains.
- Deep profile merging, with `extra_args` merged by flag and `extra_args_remove` for
  overriding a single engine flag.
- Typed `engine`, `speculative`, `vision`, and `lora` configuration sections for the
  flags that were previously repeated in every profile.
- `paths.model` resolution for `org/repo/file.gguf`, `org/repo:QUANT`, bare filenames,
  and absolute paths against `models_dir`.
- `llama config [FILE] [--args]` to inspect the merged profile and engine argv.
- `gpu_layers: auto`, explicit `-fa on`, and `--no-jinja`.
- Legacy top-level `model:` / `system_prompt:` and `paths.model_dir` + `model_file`
  remain accepted.

### Changed

- Machine defaults live once in `base.yaml`; per-model profiles only state differences.
- `models_dir/base.yaml` is applied to positional models that pass no `--config`.
- Updated `bytesize` to 2.9.0.

### Packaging

- Arch package builds from the tagged source archive.
- Build staging lives in `arch/src`; final packages are written to `arch/pkg`.
- Package belongs to the `tc` group for `IgnoreGroup` pinning.

## [0.2.2] - 2026-12-12

### Added

- Initial Arch Linux package.
