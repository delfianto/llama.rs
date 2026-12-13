# Changelog

All notable changes to `llama.rs` are documented here.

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
