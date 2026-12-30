Refresh Cargo dependencies and provide CPU-specific builds of the Ollama-style wrapper. A separate llama.cpp installation supplies llama-server and llama-cli.

## Arch Linux packages

| CPU tier | Asset suffix |
| --- | --- |
| Baseline x86-64 | `-x86_64.pkg.tar.zst` |
| x86-64-v3 | `-x86_64_v3.pkg.tar.zst` |
| x86-64-v4 | `-x86_64_v4.pkg.tar.zst` |
| AMD Zen 4 | `-znver4-x86_64_v4.pkg.tar.zst` |
| AMD Zen 5 | `-znver5-x86_64_v4.pkg.tar.zst` |

Choose the baseline package for stock Arch with its default architecture configuration. Use `pacman -U` with the package for your configured architecture. Verify your download with `SHA256SUMS`.

[Full changelog](https://github.com/delfianto/llama.rs/compare/v0.4.0...v0.4.1)
