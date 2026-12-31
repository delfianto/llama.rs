Fixes a device-filtering bug in `POST /api/unload` so streaming workers on unrelated devices no longer block VRAM handoff alongside a separate llama.cpp installation (`llama-server` and `llama-cli`).

## Changes

- Filtered out loaded slots whose published `device` does not match `req.device` before calling `lock_slot_for_unload()` in `POST /api/unload`.
- Preserved unknown/transitioning slots as candidates and retained the locked device recheck.
- Added a streaming regression test verifying `POST /api/unload` targeting `cuda0` returns `200 OK` with `unloaded: []` while a CPU worker is actively streaming.

## Arch Linux packages

| Package suffix | CPU target |
| --- | --- |
| `-x86_64_v3.pkg.tar.zst` | Generic x86-64-v3. Use this on Zen 4 and other v3-capable CPUs. |
| `-x86_64_v4.pkg.tar.zst` | AMD Zen 5 (`znver5`). |

Installing optimized packages requires a compatible CPU and pacman architecture configuration. For baseline x86-64 or a CPU below v3, build from the tagged checkout using `arch/PKGBUILD`. Verify downloads with `SHA256SUMS`.

[Full changelog](https://github.com/delfianto/llama.rs/compare/v0.4.2...v0.4.3)

Build profile: Rust 1.101.0 at optimization level 3, one codegen unit, fat LTO, and Clang/LLD 23.1.7 (`LTOFLAGS=""` for C/C++). Each package's `.PKGINFO` and file list were verified and the extracted `llama --version` binary was smoke-tested.
