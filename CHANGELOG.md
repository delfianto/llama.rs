# Changelog

All notable changes to `llama.rs` are documented here.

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
