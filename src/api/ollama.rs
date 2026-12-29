use axum::Json;
use axum::body::Body;
use axum::extract::State;
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use tracing::debug;

use super::AppState;
use super::stream::ndjson::{sse_to_ndjson_chat_stream, sse_to_ndjson_generate_stream};
use super::types::{
    OllamaChatRequest, OllamaGenerateRequest, OllamaModelInfo, OllamaShowRequest,
    OllamaShowResponse, OllamaTagsResponse, ollama_chat_to_openai, ollama_generate_to_openai,
    openai_to_ollama_chat, openai_to_ollama_generate,
};

/// `POST /api/chat` — Ollama-compatible chat endpoint.
pub async fn chat(
    State(state): State<AppState>,
    Json(request): Json<OllamaChatRequest>,
) -> Result<Response, StatusCode> {
    chat_on(
        &state.http_client,
        &state.llama_server_url,
        &state.model_name,
        &request,
    )
    .await
}

pub(crate) async fn chat_on(
    client: &reqwest::Client,
    base_url: &str,
    model_name: &str,
    request: &OllamaChatRequest,
) -> Result<Response, StatusCode> {
    let body = ollama_chat_to_openai(request, request.stream);
    let upstream = complete(client, base_url, &body).await?;
    if request.stream {
        let stream = sse_to_ndjson_chat_stream(upstream.bytes_stream(), model_name.to_owned());
        return Ok(ndjson(Body::from_stream(stream)));
    }

    let body = read_completion(upstream).await?;
    Ok(Json(openai_to_ollama_chat(&body, model_name)).into_response())
}

/// `POST /api/generate` — Ollama-compatible generate endpoint.
pub async fn generate(
    State(state): State<AppState>,
    Json(request): Json<OllamaGenerateRequest>,
) -> Result<Response, StatusCode> {
    generate_on(
        &state.http_client,
        &state.llama_server_url,
        &state.model_name,
        &request,
    )
    .await
}

pub(crate) async fn generate_on(
    client: &reqwest::Client,
    base_url: &str,
    model_name: &str,
    request: &OllamaGenerateRequest,
) -> Result<Response, StatusCode> {
    let body = ollama_generate_to_openai(request, request.stream);
    let upstream = complete(client, base_url, &body).await?;
    if request.stream {
        let stream = sse_to_ndjson_generate_stream(upstream.bytes_stream(), model_name.to_owned());
        return Ok(ndjson(Body::from_stream(stream)));
    }

    let body = read_completion(upstream).await?;
    Ok(Json(openai_to_ollama_generate(&body, model_name)).into_response())
}

async fn complete(
    client: &reqwest::Client,
    base_url: &str,
    body: &serde_json::Value,
) -> Result<reqwest::Response, StatusCode> {
    let url = format!("{base_url}/v1/chat/completions");
    debug!("Proxying Ollama completion to {url}");
    let response = client.post(url).json(body).send().await.map_err(|error| {
        tracing::error!("Upstream request failed: {error}");
        StatusCode::BAD_GATEWAY
    })?;

    if !response.status().is_success() {
        return Err(response.status());
    }
    Ok(response)
}

async fn read_completion(response: reqwest::Response) -> Result<serde_json::Value, StatusCode> {
    response.json().await.map_err(|error| {
        tracing::error!("Failed to parse upstream response: {error}");
        StatusCode::BAD_GATEWAY
    })
}

fn ndjson(body: Body) -> Response {
    ([("content-type", "application/x-ndjson")], body).into_response()
}

/// `GET /api/tags` — Ollama-compatible model list.
pub async fn tags(State(state): State<AppState>) -> Json<OllamaTagsResponse> {
    Json(OllamaTagsResponse {
        models: vec![model_info(format!("{}:latest", state.model_name))],
    })
}

pub(crate) fn model_info(name: String) -> OllamaModelInfo {
    OllamaModelInfo {
        name: name.clone(),
        model: name,
        modified_at: chrono::Utc::now().to_rfc3339(),
        size: 0,
        digest: "0000000000000000000000000000000000000000000000000000000000000000".to_string(),
        details: serde_json::json!({
            "parent_model": "",
            "format": "gguf",
            "family": "",
            "families": [""],
            "parameter_size": "",
            "quantization_level": ""
        }),
    }
}

/// `POST /api/show` — Ollama-compatible model info.
pub async fn show(
    State(state): State<AppState>,
    Json(_request): Json<OllamaShowRequest>,
) -> Json<OllamaShowResponse> {
    Json(show_model(&state.model_name))
}

pub(crate) fn show_model(model_name: &str) -> OllamaShowResponse {
    OllamaShowResponse {
        modelfile: format!("FROM {model_name}"),
        parameters: String::new(),
        template: String::new(),
        model_info: serde_json::json!({
            "general.architecture": "llama",
            "general.type": "model",
            "general.quantization_version": 2
        }),
        details: serde_json::json!({
            "format": "gguf",
            "quantization_level": ""
        }),
    }
}

/// `GET /api/version` — Ollama version endpoint.
pub async fn version() -> Json<serde_json::Value> {
    Json(serde_json::json!({
        "version": "0.18.0"
    }))
}
