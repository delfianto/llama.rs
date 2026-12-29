# llama.rs

`llama.rs` is a lightweight launcher and compatibility proxy for
[ik_llama.cpp](https://github.com/ikawrakow/ik_llama.cpp) and
[llama.cpp](https://github.com/ggml-org/llama.cpp). It provides an Ollama-like CLI,
an OpenAI-compatible API, a practical subset of the Ollama API, and access to
llama.cpp's built-in web UI.

The wrapper runs `llama-server` and `llama-cli` as child processes. It does not
link llama.cpp, manage several loaded models, or hide the underlying engine's
output.

## Features

- Run local GGUF models interactively or as an HTTP service.
- Use [daemon mode](docs/api.md#on-demand-inference) for on-demand inference from OpenAI and Ollama clients, with configurable worker capacity, GPU checks, and idle unloading.
- Keep shared engine settings in `base.yaml` and only model-specific differences
  in each YAML profile.
- Inspect the merged configuration and engine argv with `llama config`.
- Download GGUF files from Hugging Face with parallel connections.
- Use OpenAI clients, Ollama-compatible clients, or the built-in llama.cpp UI.
- See llama.cpp loading progress and errors directly in the terminal.

## Quick start

### Arch Linux (x86_64)

The package installs `llama`. Install `llama-server` and `llama-cli` from llama.cpp separately. Executables are installed under `/usr/bin`.

Download the `llama.rs` package from [GitHub Releases](https://github.com/delfianto/llama.rs/releases/latest)
and install it with `sudo pacman -U ./<package-file>`. If pacman asks to remove the
previous package, answer `y`. You can also build the package from the
checksum-verified release archive with `makepkg -si`:

```sh
git clone https://github.com/delfianto/llama.rs.git
cd llama.rs/arch
makepkg -si
```

Requirements:

- Rust 1.100.1 or newer
- `llama-server` and `llama-cli` from ik_llama.cpp or current upstream llama.cpp

Install the wrapper and ensure the llama.cpp binaries are in `PATH`:

```bash
cargo install --path .

# If the binaries are elsewhere:
export LLAMA_BIN_DIR=/opt/ik_llama.cpp/build/bin
```

Repository contributors can use `just install` for the optimized release build;
that recipe also requires `just` and UPX.

Download and run a model:

```bash
llama pull mradermacher/Qwen3-8B-GGUF:Q4_K_M
llama run mradermacher/Qwen3-8B-GGUF:Q4_K_M
```

Serve the same model:

```bash
llama serve mradermacher/Qwen3-8B-GGUF:Q4_K_M
```

Once loading completes, open <http://127.0.0.1:8080> for llama.cpp's UI or point
an OpenAI/Ollama-compatible client at the same address.

For repeatable experiments, use layered YAML profiles:

```bash
llama serve --config examples/ik-llama.yaml
llama run --config examples/ik-llama.yaml
llama config examples/ik-llama.yaml
```

`examples/base.yaml` holds shared compute, engine, and sampling defaults. A model
profile beside it only states what differs:

```yaml
# examples/ik-llama.yaml
paths:
  model: mradermacher/Qwen3-8B-GGUF/Qwen3-8B-Q4_K_M.gguf

engine:
  ubatch_size: 256

sampling:
  temperature: 0.6
```

The base file is discovered next to the profile; `--base FILE`, `--no-base`, and
an explicit `extends:` control the stack. See the
[configuration reference](docs/configuration.md) for the full schema.

## Run several models

`server.host` and `server.port` can be set in `base.yaml` and overridden per
profile, so each model can run as its own sidecar:

```yaml
# base.yaml
server:
  host: 127.0.0.1
  port: 8080
```

```yaml
# small.yaml
server:
  port: 8081
paths:
  model: unsloth/gemma-4-E2B-it-GGUF/gemma-4-E2B-it-UD-Q4_K_XL.gguf
```

```bash
llama serve --config small.yaml   # binds 127.0.0.1:8081
```

## Documentation

- [Usage](docs/usage.md) — commands, model names, downloads, serving, and troubleshooting
- [Configuration](docs/configuration.md) — precedence, environment variables, profiles, and llama.cpp arguments
- [API](docs/api.md) — web UI, OpenAI endpoints, Ollama compatibility, and examples
- [Architecture](docs/architecture.md) — process model, request flows, and source layout

## Changelog

Version **0.4.0** adds concurrent daemon workers, Ollama-compatible daemon
endpoints, and per-profile CPU overrides.
See [CHANGELOG.md](CHANGELOG.md) for release history.

## Scope

This is a local inference wrapper with single-model standalone serving and a
configurable daemon worker pool. It has no authentication, clustering, rate limiting, model
conversion, or quantization. Keep the default loopback bind unless a trusted
reverse proxy supplies the security controls you need.

## License

MIT
