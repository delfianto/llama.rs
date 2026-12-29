# Configuration

`llama.rs` supports environment variables for machine-wide defaults and layered
YAML profiles for repeatable model experiments. A shared `base.yaml` holds the
common engine, compute, and sampling settings; each model profile only lists what
differs.

## Precedence

Values are applied in this order, from lowest to highest priority:

1. Built-in defaults
2. Environment variables
3. Base profile (`base.yaml`, or `--base FILE`, or explicit `extends`)
4. Model profile passed with `--config` or `-c`
5. Positional `MODEL` and CLI `--device`

Only `run` and `serve` load profiles. A model may be supplied by the profile,
the positional argument, or both. The positional argument wins.

```bash
llama serve --config profiles/model.yaml
llama serve different.gguf --config profiles/model.yaml --device gpu1
llama serve different.gguf --base profiles/machine.yaml
llama serve different.gguf --no-base
```

With no `--config`, `run` and `serve` still apply `$LLAMA_MODELS_DIR/base.yaml`
when that file exists. This makes machine defaults declarative even for
positional models.

## Base profile discovery

The base file is optional. It is selected in this order:

1. `extends:` (or its alias `base:`) in the model profile. The value is one path
   or a list of paths, relative to the profile that declares them. An empty list
   (`extends: []`) disables automatic discovery.
2. `--base FILE` on the command line.
3. Automatic discovery. Both of these are layered when present, lowest priority
   first: `$LLAMA_CONFIG_DIR/base.yaml`, then `base.yaml` beside the model
   profile.

`--no-base` disables automatic discovery (step 3), but an explicit `extends:` in
the profile still applies. `--base` replaces automatic discovery for the
top-level profile; explicit `extends:` still wins.

Layers are merged in order: the base first, then the model profile. A profile can
itself inherit from another profile, and cycles are rejected.

## Environment variables

### Paths

| Variable | Default | Description |
| --- | --- | --- |
| `LLAMA_BIN_DIR` | Search `PATH` | Directory containing `llama-server` and `llama-cli` |
| `LLAMA_MODELS_DIR` | OS data directory | GGUF root; normally `~/.local/share/llama/models` on Linux and `~/Library/Application Support/llama/models` on macOS |
| `LLAMA_CONFIG_DIR` | Unset | Opt-in directory searched for `base.yaml` |

### Compute

| Variable | Default | Description |
| --- | --- | --- |
| `LLAMA_DEVICE` | `auto` | `auto`, `cpu`, `gpuN`, a native backend device such as `CUDA0`/`Vulkan0`, or a comma-separated list |
| `LLAMA_GPU_LAYERS` | `999` | Fixed layer count, or `auto` to let the engine place layers |
| `LLAMA_TENSOR_SPLIT` | Engine default | Comma-separated multi-GPU proportions, for example `14,9` |
| `LLAMA_MAIN_GPU` | Engine default | Primary GPU index |
| `LLAMA_FLASH_ATTN` | `1` | Flash attention: `1`/`true`/`yes` to enable, `0` to disable |
| `LLAMA_MLOCK` | `1` | Lock model memory to avoid swapping |

`gpuN` is normalized to the backend's `CUDAN` device name. CPU mode sets GPU
layers to zero and ignores device placement, main GPU, and tensor split settings.

### Inference

| Variable | Default | Description |
| --- | --- | --- |
| `LLAMA_CTX_SIZE` | `32768` | Context window in tokens |
| `LLAMA_BATCH_SIZE` | `2048` | Prompt-processing batch size |
| `LLAMA_THREADS` | Available CPU count | CPU computation threads |

### Server

| Variable | Default | Description |
| --- | --- | --- |
| `LLAMA_HOST` | `127.0.0.1` | Public proxy bind address |
| `LLAMA_PORT` | `8080` | Public proxy port |

### Prompt and sampling

| Variable | Default | Description |
| --- | --- | --- |
| `LLAMA_SYSTEM_PROMPT` | `You are a helpful assistant.` | Interactive-mode system prompt |
| `LLAMA_SYSTEM_PROMPT_FILE` | Unset | System prompt file; takes priority over the string value when readable |
| `LLAMA_PROMPT_TEMPLATE` | Unset | Chat template string passed to llama.cpp |
| `LLAMA_PROMPT_TEMPLATE_FILE` | Unset | Chat template file; takes priority over the string value when it exists |
| `LLAMA_TEMPERATURE` | Engine default | Sampling temperature |
| `LLAMA_MAX_TOKENS` | Engine default | Maximum generated tokens |
| `LLAMA_CTX_OVERFLOW` | `shift` | `shift` or `stop`; `stop` emits `--no-context-shift` |
| `LLAMA_STOP` | Unset | Comma-separated reverse prompts for `llama run` only |
| `LLAMA_TOP_K` | Engine default | Top-k sampling |
| `LLAMA_TOP_P` | Engine default | Nucleus sampling probability |
| `LLAMA_MIN_P` | Engine default | Minimum probability sampling |
| `LLAMA_REPEAT_PENALTY` | Engine default | Repetition penalty |
| `LLAMA_PRESENCE_PENALTY` | Engine default | Presence penalty |

Unset sampling values are left to the selected llama.cpp build. API clients may
override server sampling values per request.

### Downloads and logging

| Variable | Default | Description |
| --- | --- | --- |
| `LLAMA_DOWNLOAD_CONNECTIONS` | `4` | Parallel model download connections |
| `HF_TOKEN` | Unset | Hugging Face token for gated repositories |
| `LLAMA_LOG` | `info` | Wrapper log level |
| `RUST_LOG` | Unset | Fine-grained tracing filter; takes priority over `LLAMA_LOG` |
| `LLAMA_LOG_VERBOSITY` | `0` | llama.cpp child-process verbosity |

Engine stdout and stderr are always inherited by the terminal. The verbosity
variable changes what llama.cpp emits; it does not control whether the wrapper
shows that output.

## Running multiple models (sidecars)

`server.host` and `server.port` are ordinary profile fields. Keep a default bind
address in `base.yaml` and override it in each model profile, then start one
`llama serve` process per profile. The managed `llama-server` child keeps using
a random loopback port; only the wrapper is bound to the host and port below.

```yaml
# base.yaml
paths:
  models_dir: /models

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

```yaml
# coder.yaml
server:
  port: 8082

paths:
  model: mradermacher/Qwen3-8B-GGUF/Qwen3-8B-Q4_K_M.gguf
```

```sh
llama serve --config small.yaml
llama serve --config coder.yaml
```

Each profile inherits the base host but replaces the port. `llama config FILE`
prints the merged profile so you can confirm the effective bind address before
launching.

## Schema

Every section is optional and unknown keys are rejected. This is the complete
schema:

```yaml
paths:
  bin_dir: /usr/bin
  models_dir: /mnt/models
  # Preferred: model path or Hugging Face spec under models_dir.
  model: unsloth/gemma-4-E2B-it-GGUF/gemma-4-E2B-it-UD-Q4_K_XL.gguf
  # Legacy pair; still supported.
  # model_dir: /mnt/models/unsloth/gemma-4-E2B-it-GGUF
  # model_file: gemma-4-E2B-it-UD-Q4_K_XL.gguf

compute:
  device: gpu0,gpu1
  gpu_layers: auto          # number or auto
  tensor_split: 14,9
  main_gpu: 0
  flash_attention: true
  mlock: false

inference:
  context_size: 16384
  batch_size: 1024
  threads: 16

server:
  host: 127.0.0.1
  port: 8080

prompt:
  system: You are a concise assistant.
  # system_file: prompts/system.txt
  # chat_template: chatml
  # chat_template_file: templates/model.jinja
  stop:
    - "<|end|>"

engine:
  load_mode: mmap+mlock
  split_mode: layer
  ubatch_size: 512
  batch_threads: 16
  cache_type_k: q4_0
  cache_type_v: q4_0
  parallel: 1
  reasoning: "off"
  jinja: true
  fit: true
  fit_target: 768
  cache_ram: 2048
  n_cpu_moe: 28

speculative:
  type: draft-mtp
  model: org/repo/mtp-head.gguf
  draft_max: 1
  draft_p_min: 0.0
  draft_cache_type_k: q4_0
  draft_cache_type_v: q4_0

vision:
  projector: org/repo/mmproj.gguf
  offload: false

lora:
  - path: adapters/style.gguf
    scale: 0.5

sampling:
  temperature: 0.6
  max_tokens: 4096
  context_overflow: shift
  top_k: 20
  top_p: 0.95
  min_p: 0.05
  repeat_penalty: 1.1
  presence_penalty: 0.0

extra_args:
  - --cache-type-k
  - q8_0

# Remove inherited flags by name instead of overriding them.
extra_args_remove:
  - --fit
  - --fit-target

# Environment variables passed to child llama-server / llama-cli processes.
# Quote numbers and booleans; set a key to null in a child profile to clear it.
env:
  QWEN4_LOOP_ADAPTER: /path/to/qwen4_loop_adapter_v2.2.bin
  QWEN4_ANTI_SPIRAL: "1"
```

`engine`, `speculative`, `vision`, and `lora` are typed replacements for flags
that used to be repeated in `extra_args`. They are emitted in a stable order, and
`extra_args` is appended last, so an escape-hatch value still wins.

### Model selection

`paths.model` accepts:

- `org/repo/file.gguf` — resolved under `models_dir`
- `org/repo:QUANT` — resolved to the matching file in `models_dir`
- `file.gguf` — searched recursively under `models_dir`
- `/absolute/path/model.gguf` — used as-is, but must exist

`speculative.model`, `vision.projector`, and `lora[].path` use the same
resolution. `extra_args` values following `--model-draft`, `--draft-model`, or
`--mmproj` are also resolved before launch.

The legacy `paths.model_dir` + `paths.model_file` pair remains supported.
`model_file` must be a filename; `model_dir` may be absolute or relative to the
profile file. A top-level `model:` and `system_prompt:` are accepted for
compatibility with older profiles and map to `paths.model` and `prompt.system`.

Relative `bin_dir`, `models_dir`, `model_dir`, `prompt.system_file`, and
`prompt.chat_template_file` values resolve relative to the file that declares
them, not the current working directory. File values take priority over inline
prompt values.

## Layering rules

Mappings such as `compute:` merge key by key. A value in the model profile wins;
keys it omits are inherited. Scalar and sequence values replace the inherited
value wholesale, with one exception:

`extra_args` merges by flag. A model profile that lists `--cache-type-k q4_0`
replaces only the inherited `--cache-type-k q8_0`; every other inherited flag is
kept. Repeated child flags, such as multiple `--lora` entries, are preserved.
`extra_args_remove` deletes inherited flags by name. An explicit empty
`extra_args: []` clears the inherited list.

To clear an inherited scalar setting instead of overriding it, set it to `null`:

```yaml
engine:
  load_mode: null
  fit: null
```

This lets a base file hold the long engine block once:

```yaml
# base.yaml
paths:
  bin_dir: /usr/bin
  models_dir: /models
engine:
  cache_type_k: q4_0
  cache_type_v: q4_0
  jinja: true
  parallel: 1
```

```yaml
# qwen.yaml
paths:
  model: unsloth/qwen3-30b/Qwen3-30B-Q4_K_M.gguf
compute:
  device: gpu0,gpu1
  gpu_layers: auto
engine:
  fit: true
  fit_target: 768
sampling:
  temperature: 0.6
```

The effective configuration is:

```bash
llama config qwen.yaml
```

## Inspecting the result

```bash
llama config profiles/model.yaml           # merged YAML
llama config profiles/model.yaml --args    # engine argv for copy/paste
llama config                               # merged $LLAMA_MODELS_DIR/base.yaml
llama config profiles/model.yaml --no-base
```

Profile provenance, the resolved model path, and the selected engine binary are
printed to stderr; the merged YAML or argument vector goes to stdout.

## Passing engine-specific arguments

`extra_args` is an ordered list passed directly to both `llama-cli` and
`llama-server`, without shell parsing:

```yaml
extra_args:
  - --model-draft
  - mtp-draft.gguf
  - --draft-max
  - "8"
```

Keep each argument and value as a separate YAML item. Quote values when YAML could
interpret their type. The wrapper appends its private server `--host` and `--port`
after `extra_args`, so those transport settings cannot be replaced through this
list; use the `server` section for the public bind address.

Engine-specific flags vary by llama.cpp fork and build. Confirm them with:

```bash
llama-server --help
llama-cli --help
```

## Common tuning examples

For CPU-only inference, use `llama serve --device cpu` or `llama run --device cpu`
with the usual model or profile arguments. To make CPU the profile default,
set:

```yaml
compute:
  device: cpu
```

In a daemon registry, set `force_cpu: true` on a profile entry to override its
merged compute settings. CPU mode disables main and draft GPU layer offload,
KV and projector offload, and filters conflicting placement arguments and
engine environment settings.

Two CUDA devices with an explicit split:

```yaml
compute:
  device: gpu0,gpu1
  tensor_split: 14,9
  main_gpu: 0
```

Engine-managed placement with a memory margin:

```yaml
compute:
  gpu_layers: auto
engine:
  fit: true
  fit_target: 768
```

Reduce memory usage:

```yaml
compute:
  gpu_layers: 40
inference:
  context_size: 8192
  batch_size: 512
engine:
  cache_type_k: q4_0
  cache_type_v: q4_0
```

Memory estimates printed while loading should include the main model, KV cache,
compute buffers, the projector, and any draft/MTP model.
