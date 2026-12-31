# API and web UI

`llama serve` exposes llama.cpp's built-in web UI, an OpenAI-compatible surface,
and a practical subset of the Ollama API on one address. The default base URL is
`http://127.0.0.1:8080`.

The public proxy starts only after the underlying model is ready.

## Routes

| Method | Path | Behavior |
| --- | --- | --- |
| `GET` | `/` | Proxies llama.cpp's built-in web UI |
| `HEAD` | `/` | Connectivity check used by Ollama clients |
| `POST` | `/v1/chat/completions` | Raw OpenAI-compatible passthrough |
| `GET` | `/v1/models` | Reports the currently loaded model |
| `POST` | `/api/chat` | Ollama chat translation |
| `POST` | `/api/generate` | Ollama generation translation |
| `GET` | `/api/tags` | Ollama-compatible model list |
| `POST` | `/api/show` | Ollama-compatible loaded-model information |
| `GET` | `/api/version` | Ollama-compatible wrapper version |
| `GET` | `/health` | Wrapper health check |

Unmatched paths, including UI assets and llama.cpp-specific APIs, are forwarded to
the internal server unchanged.

## Built-in llama.cpp UI

Start a model, wait for `Model loaded!`, then open the root address:

```bash
llama serve --config profiles/model.yaml
```

```text
http://127.0.0.1:8080/
```

The UI is owned by the installed `llama-server` build, so its features and layout
track that engine version.

## OpenAI-compatible API

The chat request body and upstream response are relayed without schema
translation. Streaming and non-streaming requests are both supported, and
llama.cpp-specific request fields are preserved.

```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "local-model",
    "messages": [{"role": "user", "content": "Say hello."}],
    "temperature": 0.7,
    "stream": false
  }'
```

Most OpenAI SDKs can use the service by changing their base URL. No API key is
validated, although a client library may require a placeholder value:

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="local")
response = client.chat.completions.create(
    model="local-model",
    messages=[{"role": "user", "content": "Say hello."}],
)
print(response.choices[0].message.content)
```

The `model` request value does not switch models; each `llama serve` process owns
one loaded GGUF.

## Ollama-compatible API

The wrapper translates Ollama JSON or NDJSON to and from llama-server's OpenAI
chat endpoint. It is intentionally a subset, aimed at local chat frontends rather
than complete Ollama emulation.

```bash
curl http://127.0.0.1:8080/api/chat \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "local-model",
    "messages": [{"role": "user", "content": "Say hello."}],
    "stream": false
  }'
```

Supported per-request `options` include:

| Ollama option | Upstream field |
| --- | --- |
| `temperature` | `temperature` |
| `top_p` | `top_p` |
| `top_k` | `top_k` |
| `num_predict` | `max_tokens` |
| `repeat_penalty` | `repeat_penalty` |
| `seed` | `seed` |
| `stop` | `stop` |

Streaming responses use newline-delimited JSON, as Ollama clients expect.
Unsupported Ollama lifecycle operations such as loading several models,
Modelfiles, create, copy, push, and embeddings are outside this project's scope.

## Frontend configuration

For a frontend running on the same machine, use:

```text
OpenAI base URL: http://127.0.0.1:8080/v1
Ollama base URL: http://127.0.0.1:8080
```

For a containerized frontend, `127.0.0.1` refers to that container, not the host.
Bind `llama` to an appropriate trusted interface and use the host or service name
reachable from the container network.

## Security

The proxy has permissive CORS and no authentication or rate limiting. Do not bind
it to an untrusted network or publish it directly to the internet. If remote
access is required, place it behind an authenticated reverse proxy and restrict
network access.

## On-demand inference

Run `llama daemon --config /path/to/daemon.yaml` to keep a loopback endpoint
available even when no model is loaded. Set `max_loaded_models: 2` in the registry
to let two profiles serve requests concurrently on that endpoint. The default
is one. The [registry example](../examples/daemon.yaml) expects five existing
ComfyUI profiles. Adjust names and paths before starting.
Relative profile paths resolve beside the registry. Each profile uses normal
`base.yaml` inheritance. The daemon owns the public port and picks a private
loopback port for each worker. Set `force_cpu: true` on a registry profile to
run a small utility model on CPU alongside a GPU model, even if its YAML profile
inherits GPU settings.

| Route | Behavior |
| --- | --- |
| GET /health | Supervisor is running, including when idle |
| GET /ready | Worker health, or 503 without an available worker. Use `?profile=NAME` to select a worker when several are loaded |
| GET /props | Worker llama.cpp properties for path and modality verification. Select with `?profile=NAME` |
| GET /api/runtime | State, uptime, queue depth, active requests, and a `workers` list with profile, private port, PID, logical device and reservation |
| GET /api/events | Server-Sent Events stream emitting an initial `runtime` snapshot followed by `worker` transition events |
| GET /api/profiles or /v1/models | Registered IDs and configured capabilities inferred from projector settings |
| POST /api/load | Load a registered profile, optionally reserving it |
| POST /api/unload | Release inactive workers and return the updated runtime snapshot plus `unloaded`. Accepts optional `profile`, `device` (e.g. `CUDA0`, `gpu0`, `0`, `cpu`), `all` (`bool`), and `wait_ms` (`0..300000` to drain in-flight streams before unloading). Busy or ambiguous requests return 409 |
| POST /v1/chat/completions | Select by registered model ID and forward OpenAI JSON, including images, schemas and streaming |
| GET /api/tags | List registered profiles for Ollama clients while the daemon is idle or serving |
| POST /api/show | Describe a registered profile without starting its worker |
| POST /api/chat or /api/generate | Select and load a profile through the same queue as OpenAI requests, with JSON or NDJSON output |
| GET /api/version and HEAD / | Ollama client version and connectivity checks |

```sh
base=http://127.0.0.1:8090
curl "$base/api/profiles"
curl --json '{"profile":"captioner-e4b","reserve_seconds":600}' "$base/api/load"
curl "$base/props?profile=captioner-e4b"
curl --json '{"model":"captioner-e4b","messages":[{"role":"user","content":"Hello"}],"stream":false}' "$base/v1/chat/completions"
curl --json '{"profile":"captioner-e4b"}' "$base/api/unload"
```

Point an Ollama client at the daemon URL to discover profiles and start inference
on demand. Use the model name returned by `/api/tags` or the registry ID in
`/api/chat` and `/api/generate`. For example, `captioner-e4b:latest` selects
`captioner-e4b` when there is no profile with that exact tagged ID.

Preloading is optional. Set `allow_load` to false in OpenAI chat JSON to
require an existing worker for that profile. Unknown IDs return 404. Requests
for a profile run serially through the end of each response stream. Requests
for different loaded profiles can run concurrently. A full waiting queue
returns 429. JSON request bodies are limited to 32 MiB.

A reservation of up to 3600 seconds prevents idle expiry and capacity eviction.
Explicit unload can release a reservation. Unload before training and suspend
inference callers if the GPU must stay free.

At the configured limit the daemon evicts the least recently used idle,
unreserved worker before starting another. If every slot is busy or reserved,
a new load returns 409. In the default one-worker mode, switching waits for
the active stream first. GPU memory checks run after any required eviction and
use the worker's `CUDA_VISIBLE_DEVICES` ordering. Nonzero `min_free_mib` is an
admission check for single-device CUDA profiles. CPU profiles skip it.

For a user service, install [llama.service](../examples/llama.service) under
`~/.config/systemd/user/`, create `~/.cache/llama-daemon`, and place the registry
at `~/.config/llama/daemon.yaml`. Update the executable path and GPU environment
as needed. Run `systemctl --user daemon-reload` followed by
`systemctl --user enable --now llama.service`. Restart after registry changes.
Only trusted local clients should have access. The daemon has no authentication.
Use `llama serve` for the UI, Ollama translation and native route passthrough.
