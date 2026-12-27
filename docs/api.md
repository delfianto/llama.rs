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
available with zero or one loaded model. The [registry example](../examples/daemon.yaml)
expects five existing ComfyUI profiles. Adjust names and paths before starting.
Relative profile paths resolve beside the registry. Each profile uses normal
`base.yaml` inheritance. The daemon owns the public port and picks a private
worker port independently of the profile's standalone server settings.

| Route | Behavior |
| --- | --- |
| GET /health | Supervisor is running, including when idle |
| GET /ready | Current worker health, or 503 without an available worker |
| GET /props | Active llama.cpp properties for path and modality verification |
| GET /api/runtime | State, profile, uptime, queue depth and active requests, plus PID, logical device and reservation when loaded |
| GET /api/profiles or /v1/models | Registered IDs and configured capabilities inferred from projector settings |
| POST /api/load | Load a registered profile, optionally reserving it |
| POST /api/unload | Release an inactive worker, including any reservation. Busy returns 409 |
| POST /v1/chat/completions | Select by registered model ID and forward OpenAI JSON, including images, schemas and streaming |

```sh
base=http://127.0.0.1:8090
curl "$base/api/profiles"
curl --json '{"profile":"captioner-e4b","reserve_seconds":600}' "$base/api/load"
curl "$base/props"
curl --json '{"model":"captioner-e4b","messages":[{"role":"user","content":"Hello"}],"stream":false}' "$base/v1/chat/completions"
curl -X POST "$base/api/unload"
```

Preloading is optional. Set `allow_load` to false in chat JSON for an already
verified worker. A different active profile then returns 409. Unknown IDs
return 404. Requests wait serially through the end of each response stream.
A full waiting queue returns 429. JSON request bodies are limited to 32 MiB.
A reservation of up to 3600 seconds blocks other profiles and idle expiry.
It does not prevent explicit release. Unload before training and suspend
inference callers if the GPU must stay free.

A profile switch stops the old worker before checking free memory and starting
the next one. A failed start leaves the daemon idle. Nonzero `min_free_mib`
requires a single CUDA device and `nvidia-smi`. The check follows the process's
`CUDA_VISIBLE_DEVICES` ordering. Thresholds are admission checks and cannot
guarantee the model will fit. Omit this field for CPU profiles.

For a user service, install [llama.service](../examples/llama.service) under
`~/.config/systemd/user/`, create `~/.cache/llama-daemon`, and place the registry
at `~/.config/llama/daemon.yaml`. Update the executable path and GPU environment
as needed. Run `systemctl --user daemon-reload` followed by
`systemctl --user enable --now llama.service`. Restart after registry changes.
Only trusted local clients should have access. The daemon has no authentication.
Use `llama serve` for the UI, Ollama translation and native route passthrough.
