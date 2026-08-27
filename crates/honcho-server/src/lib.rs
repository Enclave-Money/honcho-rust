//! Honcho HTTP server (Axum), matching upstream v3 paths and payloads.

pub mod agent_tools;
pub mod auth;
pub mod files;
pub mod llm;
pub mod metrics;
pub mod models;
pub mod prompts;
pub mod routes;
pub mod webhooks;

pub use auth::{issue_hs256_jwt, JwtParams};

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use axum::extract::{DefaultBodyLimit, FromRequest, OptionalFromRequest, Request};
use axum::http::{HeaderMap, StatusCode};
use axum::middleware::{self, Next};
use axum::response::{IntoResponse, Response};
use axum::Json as AxumJson;
use axum::Router;
use bytes::Bytes;
use honcho_core::deriver::{Deriver, LocalDeriver};
use honcho_core::error::HonchoError;
use honcho_core::open_store;
use honcho_core::storage::Storage;
use honcho_core::types::*;
use serde::de::DeserializeOwned;
use serde::Serialize;
use serde_json::{json, Value};
use tokio::net::TcpListener;
use tokio::task::JoinHandle;
use tower_http::cors::CorsLayer;
use tower_http::trace::TraceLayer;
use tracing::warn;

#[derive(Clone)]
pub struct AppState {
    pub store: Arc<dyn Storage>,
    pub deriver: Arc<dyn Deriver>,
    pub inline_deriver: bool,
    pub use_auth: bool,
    pub jwt_secret: Option<String>,
    pub worker: Arc<std::sync::Mutex<()>>,
    pub auto_deriver: bool,
    pub deriver_enabled: bool,
    /// Python `settings.DREAM.ENABLED` (`DREAM_ENABLED`). Independent of the deriver.
    pub dream_enabled: bool,
    pub local_deriver: bool,
    pub openai_api_key: Option<String>,
    pub anthropic_api_key: Option<String>,
    pub gemini_api_key: Option<String>,
    pub openai_base_url: Option<String>,
    pub anthropic_base_url: Option<String>,
    pub gemini_base_url: Option<String>,
    /// Python `METRICS_ENABLED` (prefix METRICS_ + ENABLED). Off → GET /metrics is 404.
    pub metrics_enabled: bool,
    /// In-process Prometheus registry (Python `prometheus_metrics`).
    pub metrics: crate::metrics::Registry,
    /// Python `EMBED_MESSAGES`. With an OpenAI key, message search uses embeddings.
    pub embed_messages: bool,
    /// Resolved embedding model (`LLM_EMBEDDING_MODEL` or OpenRouter/OpenAI default).
    pub embedding_model: String,
    /// Python `EMBEDDING.MODEL_CONFIG.transport` (`openai` | `gemini`).
    pub embedding_transport: String,
    /// Python `EMBEDDING.VECTOR_DIMENSIONS`.
    pub embedding_dimensions: i64,
    /// Python `WEBHOOK_SECRET` — HMAC-SHA256 of canonical JSON when set.
    pub webhook_secret: Option<String>,
    /// Python `MAX_FILE_SIZE` (bytes). Default 5_242_880.
    pub max_file_size: i64,
    /// Python `WEBHOOK_MAX_WORKSPACE_LIMIT`. Default 10.
    pub webhook_max_workspace_limit: i64,
    /// Python `DREAM_IDLE_TIMEOUT_MINUTES`. Default 60. 0 = immediate auto-dreams.
    pub dream_idle_timeout_minutes: i64,
    /// Python `DREAM_DOCUMENT_THRESHOLD`. Default 50.
    pub dream_document_threshold: i64,
    /// Python `DREAM_MIN_HOURS_BETWEEN_DREAMS`. Default 8. 0 = no gate.
    pub dream_min_hours_between_dreams: i64,
    /// Python `DERIVER.MODEL_CONFIG` / `DIALECTIC.LEVELS` / summary / dream routing.
    pub models: crate::models::ModelRouter,
    /// Python `DERIVER.FLUSH_ENABLED`. Default false. When true, skip token/age gates.
    pub flush_enabled: bool,
    /// Python `DERIVER.REPRESENTATION_BATCH_WORK_UNIT_TARGET_TOKENS`. Default 512. 0 disables.
    pub representation_batch_work_unit_target_tokens: i64,
    /// Python `DERIVER.REPRESENTATION_BATCH_MAX_AGE_SECONDS`. Default 1800. 0 disables age flush.
    pub representation_batch_max_age_seconds: i64,
    /// Python `SUMMARY.MESSAGES_PER_SHORT_SUMMARY`. Default 20.
    pub messages_per_short_summary: i64,
    /// Python `SUMMARY.MESSAGES_PER_LONG_SUMMARY`. Default 60.
    pub messages_per_long_summary: i64,
    /// Test-only query embedding injected into conclusion query (no live provider).
    pub test_query_embedding: Option<Vec<f32>>,
}

pub struct ServerConfig {
    pub db_path: String,
    pub inline_deriver: bool,
    pub use_auth: bool,
    pub jwt_secret: Option<String>,
    /// When false, `kick_deriver` is a no-op so tests can observe a pending queue.
    pub auto_deriver: bool,
    pub deriver_enabled: bool,
    /// Python `DREAM_ENABLED` / `[dream] enabled`. Default true.
    pub dream_enabled: bool,
    /// Extractive local deriver (hermetic tests). Off by default so chat matches Python.
    pub local_deriver: bool,
    pub openai_api_key: Option<String>,
    pub anthropic_api_key: Option<String>,
    pub gemini_api_key: Option<String>,
    pub openai_base_url: Option<String>,
    pub anthropic_base_url: Option<String>,
    pub gemini_base_url: Option<String>,
    /// Python `METRICS_ENABLED`. Default false — `/metrics` is 404 until enabled.
    pub metrics_enabled: bool,
    /// Python `EMBED_MESSAGES`. Default true; embeddings only run when an OpenAI key is set.
    pub embed_messages: bool,
    /// Optional override for `LLM_EMBEDDING_MODEL`. None = auto from base URL.
    pub embedding_model: Option<String>,
    /// Python `EMBEDDING_MODEL_CONFIG_TRANSPORT` / `EMBEDDING_TRANSPORT`.
    pub embedding_transport: Option<String>,
    /// Python `EMBEDDING_VECTOR_DIMENSIONS`. Default 1536.
    pub embedding_dimensions: i64,
    pub webhook_secret: Option<String>,
    /// Python `MAX_FILE_SIZE`. Default 5MiB.
    pub max_file_size: i64,
    /// Python `WEBHOOK_MAX_WORKSPACE_LIMIT`. Default 10.
    pub webhook_max_workspace_limit: i64,
    /// Python `DREAM_IDLE_TIMEOUT_MINUTES`. Default 60.
    pub dream_idle_timeout_minutes: i64,
    /// Python `DREAM_DOCUMENT_THRESHOLD`. Default 50.
    pub dream_document_threshold: i64,
    /// Python `DREAM_MIN_HOURS_BETWEEN_DREAMS`. Default 8. 0 disables the gate.
    pub dream_min_hours_between_dreams: i64,
    /// Python `DERIVER.FLUSH_ENABLED`. Default false.
    pub flush_enabled: bool,
    /// Python `DERIVER.REPRESENTATION_BATCH_WORK_UNIT_TARGET_TOKENS`. Default 512.
    pub representation_batch_work_unit_target_tokens: i64,
    /// Python `DERIVER.REPRESENTATION_BATCH_MAX_AGE_SECONDS`. Default 1800.
    pub representation_batch_max_age_seconds: i64,
    /// Python `SUMMARY.MESSAGES_PER_SHORT_SUMMARY`. Default 20.
    pub messages_per_short_summary: i64,
    /// Python `SUMMARY.MESSAGES_PER_LONG_SUMMARY`. Default 60.
    pub messages_per_long_summary: i64,
    /// Test-only fake query embedding for conclusion cosine tests.
    pub test_query_embedding: Option<Vec<f32>>,
}

impl Default for ServerConfig {
    fn default() -> Self {
        Self {
            db_path: "honcho.db".into(),
            inline_deriver: false,
            use_auth: false,
            jwt_secret: None,
            auto_deriver: true,
            deriver_enabled: true,
            dream_enabled: true,
            local_deriver: false,
            openai_api_key: None,
            anthropic_api_key: None,
            gemini_api_key: None,
            openai_base_url: None,
            anthropic_base_url: None,
            gemini_base_url: None,
            metrics_enabled: false,
            embed_messages: true,
            embedding_model: None,
            embedding_transport: None,
            embedding_dimensions: 1536,
            webhook_secret: None,
            max_file_size: 5_242_880,
            webhook_max_workspace_limit: 10,
            dream_idle_timeout_minutes: 60,
            dream_document_threshold: 50,
            dream_min_hours_between_dreams: 8,
            flush_enabled: false,
            representation_batch_work_unit_target_tokens: 512,
            representation_batch_max_age_seconds: 1800,
            messages_per_short_summary: 20,
            messages_per_long_summary: 60,
            test_query_embedding: None,
        }
    }
}

impl ServerConfig {
    pub fn from_env() -> Self {
        let toml = load_toml_settings();
        let db_path = env_or_toml(&toml, "HONCHO_DB_PATH")
            .or_else(|| env_or_toml(&toml, "DATABASE_URL"))
            .or_else(|| env_or_toml(&toml, "DB_CONNECTION_URI"))
            .unwrap_or_else(|| "honcho.db".into());
        Self {
            db_path,
            inline_deriver: env_or_toml_bool(&toml, "DERIVER_INLINE", false),
            use_auth: env_or_toml_bool(&toml, "AUTH_USE_AUTH", false),
            jwt_secret: env_or_toml(&toml, "AUTH_JWT_SECRET"),
            auto_deriver: true,
            deriver_enabled: env_or_toml_bool(&toml, "DERIVER_ENABLED", true),
            dream_enabled: env_or_toml_bool(&toml, "DREAM_ENABLED", true),
            local_deriver: env_or_toml_bool(&toml, "HONCHO_LOCAL_DERIVER", false),
            openai_api_key: env_or_toml(&toml, "LLM_OPENAI_API_KEY"),
            anthropic_api_key: env_or_toml(&toml, "LLM_ANTHROPIC_API_KEY"),
            gemini_api_key: env_or_toml(&toml, "LLM_GEMINI_API_KEY"),
            openai_base_url: env_or_toml(&toml, "LLM_OPENAI_BASE_URL"),
            anthropic_base_url: env_or_toml(&toml, "LLM_ANTHROPIC_BASE_URL"),
            gemini_base_url: env_or_toml(&toml, "LLM_GEMINI_BASE_URL"),
            metrics_enabled: env_or_toml_bool(&toml, "METRICS_ENABLED", false),
            embed_messages: env_or_toml_bool(&toml, "EMBED_MESSAGES", true),
            embedding_model: env_or_toml(&toml, "LLM_EMBEDDING_MODEL"),
            embedding_transport: env_or_toml(&toml, "EMBEDDING_MODEL_CONFIG_TRANSPORT")
                .or_else(|| env_or_toml(&toml, "EMBEDDING_TRANSPORT")),
            embedding_dimensions: env_or_toml_i64(&toml, "EMBEDDING_VECTOR_DIMENSIONS", 1536),
            webhook_secret: env_or_toml(&toml, "WEBHOOK_SECRET"),
            max_file_size: env_or_toml_i64(&toml, "MAX_FILE_SIZE", 5_242_880),
            webhook_max_workspace_limit: env_or_toml_i64(&toml, "WEBHOOK_MAX_WORKSPACE_LIMIT", 10),
            dream_idle_timeout_minutes: env_or_toml_i64_min0(&toml, "DREAM_IDLE_TIMEOUT_MINUTES", 60),
            dream_document_threshold: env_or_toml_i64(&toml, "DREAM_DOCUMENT_THRESHOLD", 50),
            dream_min_hours_between_dreams: env_or_toml_i64_min0(&toml, "DREAM_MIN_HOURS_BETWEEN_DREAMS", 8),
            flush_enabled: env_or_toml_bool(&toml, "DERIVER_FLUSH_ENABLED", false),
            representation_batch_work_unit_target_tokens: env_or_toml_i64_min0(
                &toml,
                "DERIVER_REPRESENTATION_BATCH_WORK_UNIT_TARGET_TOKENS",
                512,
            ),
            representation_batch_max_age_seconds: env_or_toml_i64_min0(
                &toml,
                "DERIVER_REPRESENTATION_BATCH_MAX_AGE_SECONDS",
                1800,
            ),
            messages_per_short_summary: env_or_toml_i64(&toml, "SUMMARY_MESSAGES_PER_SHORT_SUMMARY", 20),
            messages_per_long_summary: env_or_toml_i64(&toml, "SUMMARY_MESSAGES_PER_LONG_SUMMARY", 60),
            test_query_embedding: None,
        }
    }
}

fn truthy_str(v: &str) -> bool {
    matches!(v.to_lowercase().as_str(), "1" | "true" | "yes" | "on")
}

/// Python nested settings: `DREAM_ENABLED`, `DREAM.ENABLED`, `DREAM__ENABLED`.
fn python_env_aliases(key: &str) -> Vec<String> {
    let mut out = vec![key.to_string()];
    if let Some(i) = key.find('_') {
        let section = &key[..i];
        let rest = &key[i + 1..];
        out.push(format!("{section}.{rest}"));
        out.push(format!("{section}__{rest}"));
    }
    out
}

pub(crate) fn env_or_toml(toml: &HashMap<String, String>, key: &str) -> Option<String> {
    for k in python_env_aliases(key) {
        if let Some(v) = std::env::var(&k).ok().filter(|s| !s.is_empty()) {
            return Some(v);
        }
    }
    for k in python_env_aliases(key) {
        if let Some(v) = toml.get(&k).cloned().filter(|s| !s.is_empty()) {
            return Some(v);
        }
    }
    None
}

fn env_or_toml_bool(toml: &HashMap<String, String>, key: &str, default: bool) -> bool {
    env_or_toml(toml, key).map(|v| truthy_str(&v)).unwrap_or(default)
}

fn env_or_toml_i64(toml: &HashMap<String, String>, key: &str, default: i64) -> i64 {
    env_or_toml(toml, key)
        .and_then(|v| v.parse().ok())
        .filter(|&n| n > 0)
        .unwrap_or(default)
}

fn env_or_toml_i64_min0(toml: &HashMap<String, String>, key: &str, default: i64) -> i64 {
    env_or_toml(toml, key)
        .and_then(|v| v.parse().ok())
        .filter(|&n| n >= 0)
        .unwrap_or(default)
}

/// Flatten Python-style `config.toml` (`[dream] enabled` → `DREAM_ENABLED`).
/// Minimal parser: tables, strings, bools, ints, floats. Nested tables become SECTION_KEY.
pub fn flatten_toml_config(raw: &str) -> HashMap<String, String> {
    let mut out = HashMap::new();
    let mut section = String::new();
    for line in raw.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') || line.starts_with(';') {
            continue;
        }
        if let Some(rest) = line.strip_prefix('[') {
            if let Some(name) = rest.strip_suffix(']') {
                let name = name.trim();
                section = if name.eq_ignore_ascii_case("app") {
                    String::new()
                } else {
                    name.replace('.', "_").to_uppercase()
                };
            }
            continue;
        }
        let Some((k, v)) = line.split_once('=') else {
            continue;
        };
        let key = k.trim().to_uppercase();
        let mut val = v.trim();
        if let Some(hash) = val.find('#') {
            // unquoted trailing comment
            if !val.starts_with('"') {
                val = val[..hash].trim();
            }
        }
        let val = if let Some(s) = val.strip_prefix('"').and_then(|s| s.strip_suffix('"')) {
            s.to_string()
        } else if let Some(s) = val.strip_prefix("'").and_then(|s| s.strip_suffix("'")) {
            s.to_string()
        } else {
            val.trim_end_matches(',').trim().to_string()
        };
        let env_key = if section.is_empty() {
            key
        } else {
            format!("{section}_{key}")
        };
        out.insert(env_key, val);
    }
    out
}

fn load_toml_settings() -> HashMap<String, String> {
    if std::env::var("HONCHO_CONFIG_TOML_DISABLED").is_ok() {
        return HashMap::new();
    }
    let path = std::env::var("HONCHO_CONFIG").unwrap_or_else(|_| "config.toml".into());
    let Ok(raw) = std::fs::read_to_string(&path) else {
        return HashMap::new();
    };
    flatten_toml_config(&raw)
}

impl AppState {
    pub fn new(cfg: ServerConfig) -> honcho_core::Result<Self> {
        let store = open_store(&cfg.db_path)?;
        let embedding_transport = cfg
            .embedding_transport
            .as_deref()
            .map(|s| s.trim().to_lowercase())
            .filter(|s| !s.is_empty())
            .unwrap_or_default();
        let embedding_transport = if embedding_transport == "gemini"
            || (embedding_transport.is_empty()
                && cfg.openai_api_key.as_deref().map(str::trim).filter(|s| !s.is_empty()).is_none()
                && cfg.gemini_api_key.as_deref().map(str::trim).filter(|s| !s.is_empty()).is_some())
        {
            "gemini".to_string()
        } else {
            "openai".to_string()
        };
        let embedding_model = if embedding_transport == "gemini" {
            cfg.embedding_model
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty() && !s.contains("text-embedding"))
                .unwrap_or("gemini-embedding-001")
                .to_string()
        } else {
            crate::llm::resolve_embedding_model(
                cfg.embedding_model.as_deref(),
                cfg.openai_base_url.as_deref(),
            )
        };
        let embedding_dimensions = if cfg.embedding_dimensions > 0 {
            cfg.embedding_dimensions
        } else {
            1536
        };
        let toml = load_toml_settings();
        let default_model = cfg
            .openai_api_key
            .as_ref()
            .and_then(|_| std::env::var("LLM_OPENAI_MODEL").ok())
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| "gpt-5.4-mini".into());
        let models = crate::models::ModelRouter::from_env_toml(&toml, &default_model);
        Ok(Self {
            store,
            deriver: Arc::new(LocalDeriver),
            inline_deriver: cfg.inline_deriver,
            use_auth: cfg.use_auth,
            jwt_secret: cfg.jwt_secret,
            worker: Arc::new(std::sync::Mutex::new(())),
            auto_deriver: cfg.auto_deriver,
            deriver_enabled: cfg.deriver_enabled,
            dream_enabled: cfg.dream_enabled,
            local_deriver: cfg.local_deriver,
            openai_api_key: cfg.openai_api_key,
            anthropic_api_key: cfg.anthropic_api_key,
            gemini_api_key: cfg.gemini_api_key,
            openai_base_url: cfg.openai_base_url,
            anthropic_base_url: cfg.anthropic_base_url,
            gemini_base_url: cfg.gemini_base_url,
            metrics_enabled: cfg.metrics_enabled,
            metrics: crate::metrics::Registry::new(
                env_or_toml(&toml, "METRICS_NAMESPACE")
                    .filter(|v| !v.is_empty())
                    .unwrap_or_else(|| "honcho".into()),
            ),
            embed_messages: cfg.embed_messages,
            embedding_model,
            embedding_transport,
            embedding_dimensions,
            webhook_secret: cfg.webhook_secret,
            max_file_size: cfg.max_file_size,
            webhook_max_workspace_limit: cfg.webhook_max_workspace_limit,
            dream_idle_timeout_minutes: cfg.dream_idle_timeout_minutes,
            dream_document_threshold: cfg.dream_document_threshold,
            dream_min_hours_between_dreams: cfg.dream_min_hours_between_dreams,
            models,
            flush_enabled: cfg.flush_enabled,
            representation_batch_work_unit_target_tokens: cfg.representation_batch_work_unit_target_tokens,
            representation_batch_max_age_seconds: cfg.representation_batch_max_age_seconds,
            messages_per_short_summary: cfg.messages_per_short_summary.max(1),
            messages_per_long_summary: cfg.messages_per_long_summary.max(1),
            test_query_embedding: cfg.test_query_embedding,
        })
    }
}

pub fn app(state: AppState) -> Router {
    let auth_state = state.clone();
    let metrics_state = state.clone();
    Router::new()
        .merge(routes::router())
        .layer(middleware::from_fn(move |req, next| {
            let s = auth_state.clone();
            async move { auth_middleware(s, req, next).await }
        }))
        .layer(middleware::from_fn(move |req, next| {
            let s = metrics_state.clone();
            async move { metrics_middleware(s, req, next).await }
        }))
        .layer(TraceLayer::new_for_http())
        .layer(CorsLayer::permissive())
        .layer(DefaultBodyLimit::max(32 * 1024 * 1024))
        .with_state(state)
}

async fn metrics_middleware(state: AppState, req: Request, next: Next) -> Response {
    if !state.metrics_enabled {
        return next.run(req).await;
    }
    let method = req.method().to_string();
    let endpoint = crate::metrics::normalize_endpoint(req.uri().path());
    let started = std::time::Instant::now();
    let resp = next.run(req).await;
    let duration = started.elapsed().as_secs_f64();
    state
        .metrics
        .record_api_request(&method, &endpoint, resp.status().as_u16(), duration);
    resp
}

async fn auth_middleware(state: AppState, mut req: Request, next: Next) -> Response {
    let target = auth::auth_target(req.method(), req.uri().path());
    if !state.use_auth {
        req.extensions_mut().insert(JwtParams::admin());
        return next.run(req).await;
    }
    if matches!(target, auth::AuthTarget::Open) {
        req.extensions_mut().insert(JwtParams::admin());
        return next.run(req).await;
    }
    let header = req
        .headers()
        .get(axum::http::header::AUTHORIZATION)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("");
    let token = header.strip_prefix("Bearer ").unwrap_or("");
    if token.is_empty() {
        return auth::auth_error("No access token provided").into_response();
    }
    let secret = match &state.jwt_secret {
        Some(s) => s.as_str(),
        None => {
            return auth::auth_error("AUTH_JWT_SECRET is not configured").into_response();
        }
    };
    let jwt = match auth::verify_jwt(token, secret) {
        Ok(j) => j,
        Err(e) => return e.into_response(),
    };
    if let Err(e) = auth::authorize(&jwt, &target, &state) {
        return e.into_response();
    }
    req.extensions_mut().insert(jwt);
    next.run(req).await
}

pub type ApiResult<T> = std::result::Result<T, ApiError>;

#[derive(Debug)]
pub struct ApiError {
    status: StatusCode,
    detail: String,
    detail_json: Option<Value>,
}

impl ApiError {
    pub fn new(status: StatusCode, detail: impl Into<String>) -> Self {
        Self {
            status,
            detail: detail.into(),
            detail_json: None,
        }
    }

    pub fn with_json(status: StatusCode, detail: Value) -> Self {
        Self {
            status,
            detail: String::new(),
            detail_json: Some(detail),
        }
    }

    /// FastAPI/Pydantic-shaped 422: one-item `{type, loc, msg, input}` list.
    pub fn pydantic_value_error(loc: Value, msg: impl Into<String>, input: Value) -> Self {
        Self::with_json(
            StatusCode::UNPROCESSABLE_ENTITY,
            json!([{
                "type": "value_error",
                "loc": loc,
                "msg": msg.into(),
                "input": input,
            }]),
        )
    }

    pub fn detail(&self) -> &str {
        &self.detail
    }

    #[cfg(test)]
    pub fn status_code_for_test(&self) -> StatusCode {
        self.status
    }

    #[cfg(test)]
    pub fn detail_json_for_test(&self) -> Value {
        self.detail_json.clone().unwrap_or_else(|| json!(self.detail))
    }

    /// FastAPI/Pydantic `json_invalid` 422 for malformed JSON / failed deserialize.
    pub fn json_invalid(reason: impl Into<String>) -> Self {
        Self::with_json(
            StatusCode::UNPROCESSABLE_ENTITY,
            json!([{
                "type": "json_invalid",
                "loc": ["body"],
                "msg": "JSON decode error",
                "input": {},
                "ctx": {"error": reason.into()},
            }]),
        )
    }
}

impl From<HonchoError> for ApiError {
    fn from(value: HonchoError) -> Self {
        match value {
            HonchoError::NotFound(m) => Self::new(StatusCode::NOT_FOUND, m),
            HonchoError::Invalid(m) => {
                Self::pydantic_value_error(json!(["body"]), m, json!(null))
            }
            HonchoError::BadRequest(m) => Self::new(StatusCode::BAD_REQUEST, m),
            HonchoError::Conflict(m) => Self::new(StatusCode::CONFLICT, m),
            HonchoError::Unauthorized(m) => Self::new(StatusCode::UNAUTHORIZED, m),
            HonchoError::Storage(m) => Self::new(StatusCode::INTERNAL_SERVER_ERROR, m),
        }
    }
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        let detail = self.detail_json.unwrap_or_else(|| json!(self.detail));
        (self.status, AxumJson(json!({"detail": detail}))).into_response()
    }
}

/// Axum JSON extractor/response that maps parse failures to FastAPI's 422 list.
///
/// Malformed bodies become:
/// `{"detail":[{"type":"json_invalid","loc":["body"],"msg":"JSON decode error","input":{},"ctx":{"error":"<reason>"}}]}`
#[derive(Debug, Clone, Copy, Default)]
pub struct Json<T>(pub T);

impl<T> Json<T> {
    pub fn into_inner(self) -> T {
        self.0
    }
}

impl<T> std::ops::Deref for Json<T> {
    type Target = T;
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl<T: Serialize> IntoResponse for Json<T> {
    fn into_response(self) -> Response {
        AxumJson(self.0).into_response()
    }
}

fn json_from_bytes<T: DeserializeOwned>(bytes: &Bytes) -> Result<Json<T>, ApiError> {
    match serde_json::from_slice::<T>(bytes) {
        Ok(val) => Ok(Json(val)),
        Err(e) => Err(ApiError::json_invalid(e.to_string())),
    }
}

impl<S, T> FromRequest<S> for Json<T>
where
    T: DeserializeOwned,
    S: Send + Sync,
{
    type Rejection = ApiError;

    async fn from_request(req: Request, state: &S) -> Result<Self, Self::Rejection> {
        let bytes = Bytes::from_request(req, state)
            .await
            .map_err(|e| ApiError::json_invalid(e.to_string()))?;
        json_from_bytes(&bytes)
    }
}

impl<S, T> OptionalFromRequest<S> for Json<T>
where
    T: DeserializeOwned,
    S: Send + Sync,
{
    type Rejection = ApiError;

    async fn from_request(req: Request, state: &S) -> Result<Option<Self>, Self::Rejection> {
        let bytes = Bytes::from_request(req, state)
            .await
            .map_err(|e| ApiError::json_invalid(e.to_string()))?;
        if bytes.is_empty() {
            return Ok(None);
        }
        json_from_bytes(&bytes).map(Some)
    }
}

/// Python `get_and_claim_work_units`: representation units wait for token/age unless flush.
/// Webhook / dream / reconciler are never gated by the representation token threshold.
pub fn task_claimable(state: &AppState, task: &QueueTask) -> bool {
    match task.task_type.as_str() {
        "representation" => representation_claimable(state, task),
        "summary" => summary_claimable(state, task),
        _ => true,
    }
}

fn representation_work_unit_tokens(state: &AppState, task: &QueueTask) -> i64 {
    // Python: sum(token_count of *unprocessed* messages for this work unit).
    // Each enqueue stores that batch's token sum in payload.token_count.
    if let Ok(pending) = state.store.pending_tasks(500) {
        let from_payload: i64 = pending
            .iter()
            .filter(|t| {
                t.task_type == "representation"
                    && t.workspace_id == task.workspace_id
                    && t.session_id == task.session_id
                    && t.observer_id == task.observer_id
                    && t.sender_id == task.sender_id
            })
            .filter_map(|t| t.payload.get("token_count").and_then(|v| v.as_i64()))
            .sum();
        if from_payload > 0 {
            return from_payload;
        }
    }
    let session = task.session_id.as_deref();
    let sender = task.sender_id.as_deref();
    match state.store.all_messages(&task.workspace_id, session, sender) {
        Ok(msgs) => msgs.iter().map(|m| m.token_count).sum(),
        Err(_) => 0,
    }
}

fn representation_claimable(state: &AppState, task: &QueueTask) -> bool {
    if state.flush_enabled {
        return true;
    }
    let target = state.representation_batch_work_unit_target_tokens;
    if target <= 0 {
        return true;
    }
    let tokens = representation_work_unit_tokens(state, task);
    if tokens >= target {
        return true;
    }
    let max_age = state.representation_batch_max_age_seconds;
    if max_age > 0 {
        if let Some(created) = parse_iso_z(&task.created_at) {
            let age = (now() - created).num_seconds();
            if age >= max_age {
                return true;
            }
        }
    }
    false
}

fn session_message_count(state: &AppState, task: &QueueTask) -> i64 {
    match state
        .store
        .all_messages(&task.workspace_id, task.session_id.as_deref(), None)
    {
        Ok(msgs) => msgs.len() as i64,
        Err(_) => 0,
    }
}

fn summary_claimable(state: &AppState, task: &QueueTask) -> bool {
    // Python FLUSH_ENABLED only skips representation token/age gates.
    // Summaries wait for SUMMARY_MESSAGES_PER_SHORT/LONG even when flush is on.
    let n = session_message_count(state, task);
    if n <= 0 {
        return false;
    }
    let short = state.messages_per_short_summary.max(1);
    let long = state.messages_per_long_summary.max(1);
    n % short == 0 || n % long == 0
}

pub fn process_queue(state: &AppState) -> honcho_core::Result<()> {
    let _guard = state.worker.lock().unwrap_or_else(|e| e.into_inner());
    let mut drained: Vec<QueueTask> = Vec::new();
    // Python: one representation LLM call per observed/sender this tick.
    // Extra (observer, observed) rows (observe_others fan-out) complete without a second call.
    let mut derived_observed: HashSet<(String, Option<String>, String)> = HashSet::new();
    let tasks = state.store.pending_tasks(200)?;
    for task in tasks {
        if !task_claimable(state, &task) {
            continue;
        }
        if task.task_type == "representation" {
            let observed = task
                .sender_id
                .clone()
                .or_else(|| task.observer_id.clone())
                .unwrap_or_default();
            let key = (
                task.workspace_id.clone(),
                task.session_id.clone(),
                observed,
            );
            if !derived_observed.insert(key) {
                state.store.set_task_status(task.id, "completed")?;
                drained.push(task);
                continue;
            }
        }
        state.store.set_task_status(task.id, "in_progress")?;
        if let Err(e) = run_task(state, &task) {
            warn!(error = %e, task_id = task.id, "deriver task failed");
        }
        state.store.set_task_status(task.id, "completed")?;
        if task.task_type == "representation" || task.task_type == "summary" {
            drained.push(task);
        }
    }
    for task in &drained {
        publish_queue_empty_if_drained(state, task);
    }
    // Newly enqueued webhook tasks (queue.empty) are processed in this same tick
    // so inline deriver delivers them without waiting for another kick.
    let extra = state.store.pending_tasks(200)?;
    for task in extra {
        if task.task_type != "webhook" {
            continue;
        }
        state.store.set_task_status(task.id, "in_progress")?;
        if let Err(e) = run_task(state, &task) {
            warn!(error = %e, task_id = task.id, "deriver task failed");
        }
        state.store.set_task_status(task.id, "completed")?;
    }
    Ok(())
}

fn publish_queue_empty_if_drained(state: &AppState, task: &QueueTask) {
    let remaining = match state.store.pending_tasks(200) {
        Ok(t) => t,
        Err(_) => return,
    };
    let more = remaining.iter().any(|t| {
        t.task_type == task.task_type
            && t.workspace_id == task.workspace_id
            && t.session_id == task.session_id
            && t.observer_id == task.observer_id
            && t.sender_id == task.sender_id
    });
    if more {
        return;
    }
    crate::webhooks::enqueue_event(
        state,
        &task.workspace_id,
        "queue.empty",
        json!({
            "workspace_id": task.workspace_id,
            "queue_type": task.task_type,
            "session_id": task.session_id,
            "observer": task.observer_id,
            "observed": task.sender_id,
        }),
    );
}

/// Session peer config wins; then peer.configuration.observe_me; default true.
fn effective_observe_me(state: &AppState, workspace_id: &str, session_id: Option<&str>, peer_id: &str) -> bool {
    if let Some(sid) = session_id {
        if let Ok(cfg) = state.store.get_session_peer_config(workspace_id, sid, peer_id) {
            if let Some(v) = cfg.observe_me {
                return v;
            }
        }
    }
    if let Ok(peer) = state.store.get_peer(workspace_id, peer_id) {
        if let Some(v) = peer.configuration.get("observe_me").and_then(|x| x.as_bool()) {
            return v;
        }
    }
    true
}

fn effective_observe_others(state: &AppState, workspace_id: &str, session_id: &str, peer_id: &str) -> bool {
    state
        .store
        .get_session_peer_config(workspace_id, session_id, peer_id)
        .ok()
        .and_then(|c| c.observe_others)
        .unwrap_or(false)
}

/// Python deriver enqueue: only messages whose observed peer has observe_me, and
/// only for observers that either are the sender or have observe_others=true.
pub fn messages_for_representation(
    state: &AppState,
    workspace_id: &str,
    observer: &str,
    observed: &str,
    session: Option<&str>,
) -> honcho_core::Result<Vec<Message>> {
    let messages = state.store.all_messages(workspace_id, session, None)?;
    Ok(messages
        .into_iter()
        .filter(|m| {
            let sid = m.session_id.as_str();
            if !effective_observe_me(state, workspace_id, Some(sid), observed) {
                return false;
            }
            if observer != observed && !effective_observe_others(state, workspace_id, sid, observer) {
                return false;
            }
            if observer == observed && m.peer_id != observed {
                return effective_observe_me(state, workspace_id, Some(sid), &m.peer_id);
            }
            true
        })
        .collect())
}


/// Python `get_queue_item_batch` window for one representation work unit.
///
/// `queued_ids` are the unprocessed queue-item message ids for this work unit
/// (this batch only, not the sender's whole history). If omitted, fall back to
/// every message from `observed` (legacy / rebuild).
/// Start at the first queued message, or the immediately preceding other-peer
/// message if one exists. Include every session message through the last
/// queued message (inclusive).
pub fn deriver_batch_window(
    messages: &[Message],
    observed: &str,
    queued_ids: Option<&[String]>,
) -> Vec<Message> {
    let queued: Vec<usize> = messages
        .iter()
        .enumerate()
        .filter(|(_, m)| match queued_ids {
            Some(ids) if !ids.is_empty() => ids.iter().any(|id| id == &m.id),
            _ => m.peer_id == observed,
        })
        .map(|(i, _)| i)
        .collect();
    if queued.is_empty() {
        return Vec::new();
    }
    let first_q = queued[0];
    let last_q = *queued.last().unwrap();
    let start = if first_q > 0 && messages[first_q - 1].peer_id != observed {
        first_q - 1
    } else {
        first_q
    };
    messages[start..=last_q].to_vec()
}

/// Chat context: a peer with `observe_me=false` must not leak into another peer's chat.
pub fn messages_for_chat(
    state: &AppState,
    workspace_id: &str,
    observer: Option<&str>,
    messages: Vec<Message>,
) -> Vec<Message> {
    messages
        .into_iter()
        .filter(|m| {
            if observer == Some(m.peer_id.as_str()) {
                return true;
            }
            effective_observe_me(state, workspace_id, Some(m.session_id.as_str()), &m.peer_id)
        })
        .collect()
}

pub fn scope_peer_id(scope_id: &str) -> String {
    format!("scope.{scope_id}")
}

/// Copy explicit self-collection conclusions into `(scope_peer, P)` like Python scope_backfill.
pub fn backfill_scope_session(
    state: &AppState,
    workspace_id: &str,
    scope_id: &str,
    session_id: &str,
) -> honcho_core::Result<i64> {
    let scope_peer = scope_peer_id(scope_id);
    let sources = state
        .store
        .all_conclusions(workspace_id, None, None, Some(session_id))?;
    let sources: Vec<_> = sources
        .into_iter()
        .filter(|c| c.observer_id == c.observed_id && !c.observer_id.starts_with("scope."))
        .collect();
    let existing = state
        .store
        .all_conclusions(workspace_id, Some(&scope_peer), None, Some(session_id))?;
    let existing_keys: std::collections::HashSet<(String, String)> = existing
        .into_iter()
        .map(|c| (c.observed_id, c.content))
        .collect();
    let mut copies = Vec::new();
    let mut touched: std::collections::BTreeSet<String> = std::collections::BTreeSet::new();
    for src in sources {
        if existing_keys.contains(&(src.observed_id.clone(), src.content.clone())) {
            continue;
        }
        touched.insert(src.observed_id.clone());
        copies.push(ConclusionCreate {
            content: src.content,
            observer_id: scope_peer.clone(),
            observed_id: src.observed_id,
            session_id: Some(session_id.to_string()),
            level: Some(src.level.clone()),
            created_at: Some(src.created_at),
            metadata: Some(src.metadata.clone()),
        });
    }
    let n = copies.len() as i64;
    if !copies.is_empty() {
        let added = state.store.add_conclusions(workspace_id, copies)?;
        maybe_embed_conclusions(state, &added);
    }
    let _ = state.store.set_scope_backfill_status(
        workspace_id,
        scope_id,
        session_id,
        "completed",
        n,
    );
    if state.dream_enabled {
        for observed in touched {
            if state
                .store
                .has_unfinished_task(workspace_id, "dream", Some(&scope_peer), Some(&observed))
                .unwrap_or(false)
            {
                continue;
            }
            let payload = json!({
                "task_type": "dream",
                "dream_type": "omni",
                "observer": scope_peer,
                "observed": observed,
                "session_name": session_id,
                "rebuild": false,
                "trigger_reason": "scope_backfill",
                "delay_reason": "immediate",
            });
            let _ = state.store.enqueue_available(
                workspace_id,
                Some(session_id),
                Some(&scope_peer),
                Some(&observed),
                TaskType::Dream,
                Some(&payload),
                Some(now()),
            );
        }
    }
    Ok(n)
}

pub fn purge_scope_session_documents(
    state: &AppState,
    workspace_id: &str,
    scope_id: &str,
    session_id: &str,
) -> honcho_core::Result<()> {
    let scope_peer = scope_peer_id(scope_id);
    let copies = state
        .store
        .all_conclusions(workspace_id, Some(&scope_peer), None, Some(session_id))?;
    for c in copies {
        let _ = state.store.delete_conclusion(workspace_id, &c.id);
    }
    let _ = state
        .store
        .clear_scope_backfill_status(workspace_id, scope_id, session_id);
    Ok(())
}

fn state_chat_provider(state: &AppState) -> Option<crate::llm::ChatProvider> {
    crate::llm::select_chat_provider(
        state.openai_api_key.as_deref(),
        state.anthropic_api_key.as_deref(),
        state.gemini_api_key.as_deref(),
        state.openai_base_url.as_deref(),
        state.anthropic_base_url.as_deref(),
        state.gemini_base_url.as_deref(),
    )
}

/// Local extractive always available. When `HONCHO_LOCAL_DERIVER=false` and a
/// chat provider is configured, try a cheap LLM pass; on any failure (including
/// 20s timeout) fall back to extractive so message create never 500s.
fn derive_representation(
    state: &AppState,
    observer: &str,
    observed: &str,
    session: Option<&str>,
    messages: &[Message],
    existing: &[Conclusion],
) -> DeriverOutput {
    let local = state
        .deriver
        .represent(observer, observed, session, messages, existing);
    if state.local_deriver {
        return local;
    }
    let Some(provider) = state_chat_provider(state) else {
        return local;
    };
    let provider = provider.with_model(&state.models.deriver_model);
    let observer = observer.to_string();
    let observed = observed.to_string();
    let session_owned = session.map(|s| s.to_string());
    let messages = messages.to_vec();
    let existing = existing.to_vec();
    let result = crate::llm::block_on(async move {
        crate::llm::llm_represent(
            &provider,
            &observer,
            &observed,
            session_owned.as_deref(),
            &messages,
            &existing,
        )
        .await
    });
    match result {
        Ok(out) => out,
        Err(e) => {
            warn!(error = %e, "llm deriver failed; using extractive fallback");
            local
        }
    }
}

fn derive_summary(state: &AppState, messages: &[Message]) -> String {
    let local = state.deriver.summarize(messages);
    if state.local_deriver {
        return local;
    }
    let Some(provider) = state_chat_provider(state) else {
        return local;
    };
    let provider = provider.with_model(&state.models.summary_model);
    let messages = messages.to_vec();
    match crate::llm::block_on(async move { crate::llm::llm_summarize(&provider, &messages).await }) {
        Ok(s) if !s.trim().is_empty() => s,
        Ok(_) => {
            warn!("llm summary empty; using extractive fallback");
            local
        }
        Err(e) => {
            warn!(error = %e, "llm summary failed; using extractive fallback");
            local
        }
    }
}

fn persist_deriver_output(
    state: &AppState,
    workspace_id: &str,
    observer: &str,
    observed: &str,
    session: Option<&str>,
    out: &honcho_core::types::DeriverOutput,
    existing: &[Conclusion],
    created_at: Option<chrono::DateTime<chrono::Utc>>,
) -> honcho_core::Result<()> {
    state
        .store
        .upsert_representation(workspace_id, observer, observed, session, &out.representation)?;
    let known: HashSet<String> = existing.iter().map(|c| c.content.clone()).collect();
    let mut fresh = Vec::new();
    for c in &out.conclusions {
        if !known.contains(c) {
            fresh.push(ConclusionCreate {
                content: c.clone(),
                observer_id: observer.to_string(),
                observed_id: observed.to_string(),
                session_id: session.map(|s| s.to_string()),
                level: Some("explicit".into()),
                created_at,
                metadata: None,
            });
        }
    }
    if !fresh.is_empty() {
        let added = state.store.add_conclusions(workspace_id, fresh)?;
        maybe_embed_conclusions(state, &added);
    }
    if !out.peer_card.is_empty() {
        state
            .store
            .set_peer_card(workspace_id, observer, observed, &out.peer_card)?;
    }
    Ok(())
}

/// Observers for a Python-style representation save: the sender plus session
/// peers with `observe_others=true`.
fn representation_observers(
    state: &AppState,
    workspace_id: &str,
    session: Option<&str>,
    observed: &str,
) -> Vec<String> {
    let mut observers = vec![observed.to_string()];
    let Some(sid) = session else {
        return observers;
    };
    if let Ok(peer_ids) = state.store.session_peer_ids(workspace_id, sid) {
        for other in peer_ids {
            if other != observed && effective_observe_others(state, workspace_id, sid, &other) {
                if !observers.contains(&other) {
                    observers.push(other);
                }
            }
        }
    }
    observers
}

/// One LLM/local derive per observed (sender). Same `explicit[]` is written to
/// `(sender, sender)` and every session peer with `observe_others=true`.
fn apply_representation_for_observed(
    state: &AppState,
    workspace_id: &str,
    observed: &str,
    session: Option<&str>,
    rebuild: bool,
    queued_ids: Option<&[String]>,
) -> honcho_core::Result<()> {
    if observed.is_empty() {
        return Ok(());
    }
    // Python `get_queue_item_batch`: queued sender messages + optional preceding
    // other-peer turn, then every session message through the last queued id.
    // Alice-only on the alice job; both lines on the tutor job for the oat-milk story.
    let all = state.store.all_messages(workspace_id, session, None)?;
    let messages = deriver_batch_window(&all, observed, queued_ids);
    let existing = if rebuild {
        Vec::new()
    } else {
        state
            .store
            .all_conclusions(workspace_id, Some(observed), Some(observed), session)?
    };
    let out = derive_representation(state, observed, observed, session, &messages, &existing);
    let observers = representation_observers(state, workspace_id, session, observed);
    for observer in &observers {
        let obs_existing = if observer == observed {
            existing.clone()
        } else if rebuild {
            Vec::new()
        } else {
            state
                .store
                .all_conclusions(workspace_id, Some(observer), Some(observed), session)?
        };
        let created_at = messages.iter().map(|m| m.created_at).max();
        persist_deriver_output(
            state,
            workspace_id,
            observer,
            observed,
            session,
            &out,
            &obs_existing,
            created_at,
        )?;
        maybe_enqueue_idle_dream(state, workspace_id, observer, observed, session);
        if session.is_some() {
            // Python has one call; reuse the same representation text for the
            // unscope/global slot instead of a second LLM call.
            state.store.upsert_representation(
                workspace_id,
                observer,
                observed,
                None,
                &out.representation,
            )?;
        }
    }
    Ok(())
}

fn apply_representation(
    state: &AppState,
    workspace_id: &str,
    observer: &str,
    observed: &str,
    session: Option<&str>,
    rebuild: bool,
) -> honcho_core::Result<()> {
    if observer.is_empty() || observed.is_empty() {
        return Ok(());
    }
    let messages = messages_for_representation(state, workspace_id, observer, observed, session)?;
    let existing = if rebuild {
        Vec::new()
    } else {
        state
            .store
            .all_conclusions(workspace_id, Some(observer), Some(observed), session)?
    };
    let out = derive_representation(state, observer, observed, session, &messages, &existing);
    let created_at = messages.iter().map(|m| m.created_at).max();
    persist_deriver_output(state, workspace_id, observer, observed, session, &out, &existing, created_at)?;
    if session.is_some() {
        let global_msgs = messages_for_representation(state, workspace_id, observer, observed, None)?;
        let global_existing = if rebuild {
            Vec::new()
        } else {
            state
                .store
                .all_conclusions(workspace_id, Some(observer), Some(observed), None)?
        };
        let global = derive_representation(state, observer, observed, None, &global_msgs, &global_existing);
        state.store.upsert_representation(
            workspace_id,
            observer,
            observed,
            None,
            &global.representation,
        )?;
    }
    Ok(())
}

fn tool_ctx(
    state: &AppState,
    workspace_id: &str,
    observer: &str,
    observed: &str,
    session_id: Option<&str>,
    workspace_mode: bool,
    include_observation_ids: bool,
) -> crate::agent_tools::ToolContext {
    crate::agent_tools::ToolContext {
        store: state.store.clone(),
        workspace_id: workspace_id.to_string(),
        observer: observer.to_string(),
        observed: observed.to_string(),
        session_id: session_id.map(|s| s.to_string()),
        session_allowlist: None,
        workspace_mode,
        include_observation_ids,
        embed: crate::agent_tools::ToolEmbed::from_state(state),
    }
}

fn run_llm_specialist(
    _state: &AppState,
    provider: crate::llm::ChatProvider,
    system: String,
    user: String,
    tools: Vec<serde_json::Value>,
    ctx: crate::agent_tools::ToolContext,
    max_iterations: u32,
    max_tokens: u32,
) {
    let messages = vec![
        json!({"role": "system", "content": system}),
        json!({"role": "user", "content": user}),
    ];
    let result = crate::llm::block_on(async move {
        crate::llm::complete_tool_loop(
            &provider,
            messages,
            &tools,
            Some(max_tokens),
            max_iterations,
            &ctx,
            None,
        )
        .await
    });
    if let Err(e) = result {
        warn!(error = %e, "llm specialist failed");
    }
}

fn run_llm_dream(
    state: &AppState,
    workspace_id: &str,
    observer: &str,
    observed: &str,
    session: Option<&str>,
    dream_type: &str,
    rebuild: bool,
) -> bool {
    let Some(base) = state_chat_provider(state) else {
        return false;
    };
    let peer_card = state
        .store
        .get_peer_card(workspace_id, observer, observed)
        .ok()
        .flatten()
        .unwrap_or_default();
    // Python specialists: deduction 12, induction 10, card_refresh min(6, DREAM.MAX_TOOL_ITERATIONS).
    // Rust used one global 20 and the deduction loop ran far past Python (ident11).
    let env_cap = state.models.dream_max_tool_iterations.max(1);
    let ctx = tool_ctx(state, workspace_id, observer, observed, session, false, true);
    if dream_type == "card_refresh" {
        let provider = base.with_model(&state.models.dream_deduction_model);
        run_llm_specialist(
            state,
            provider,
            crate::prompts::dream::card_refresh_system_prompt(rebuild),
            crate::prompts::dream::card_refresh_user_prompt(observed, &peer_card, rebuild),
            crate::prompts::tools::card_refresh_tools(),
            ctx,
            env_cap.min(6),
            8192,
        );
        return true;
    }
    let deduction = base.clone().with_model(&state.models.dream_deduction_model);
    run_llm_specialist(
        state,
        deduction,
        crate::prompts::dream::deduction_system_prompt(true),
        crate::prompts::dream::deduction_user_prompt(observed, &peer_card),
        crate::prompts::tools::deduction_tools(true),
        tool_ctx(state, workspace_id, observer, observed, session, false, true),
        env_cap.min(12),
        8192,
    );
    let induction = base.with_model(&state.models.dream_induction_model);
    run_llm_specialist(
        state,
        induction,
        crate::prompts::dream::induction_system_prompt().to_string(),
        crate::prompts::dream::induction_user_prompt(observed),
        crate::prompts::tools::induction_tools(),
        tool_ctx(state, workspace_id, observer, observed, session, false, true),
        env_cap.min(10),
        8192,
    );
    true
}

fn run_task(state: &AppState, task: &QueueTask) -> honcho_core::Result<()> {
    match task.task_type.as_str() {
        "representation" => {
            let observed = task
                .sender_id
                .clone()
                .or_else(|| task.observer_id.clone())
                .unwrap_or_default();
            let queued_ids: Vec<String> = task
                .payload
                .get("message_ids")
                .and_then(|v| v.as_array())
                .map(|arr| {
                    arr.iter()
                        .filter_map(|x| x.as_str().map(|s| s.to_string()))
                        .collect()
                })
                .unwrap_or_default();
            apply_representation_for_observed(
                state,
                &task.workspace_id,
                &observed,
                task.session_id.as_deref(),
                false,
                if queued_ids.is_empty() {
                    None
                } else {
                    Some(queued_ids.as_slice())
                },
            )?;
        }
        "dream" => {
            let observer = task
                .payload
                .get("observer")
                .and_then(|v| v.as_str())
                .map(|s| s.to_string())
                .or_else(|| task.observer_id.clone())
                .unwrap_or_default();
            let observed = task
                .payload
                .get("observed")
                .and_then(|v| v.as_str())
                .map(|s| s.to_string())
                .or_else(|| task.sender_id.clone())
                .unwrap_or_else(|| observer.clone());
            let session = task
                .payload
                .get("session_name")
                .and_then(|v| v.as_str())
                .or(task.session_id.as_deref());
            let rebuild = task
                .payload
                .get("rebuild")
                .and_then(|v| v.as_bool())
                .unwrap_or(false);
            let dream_type = task
                .payload
                .get("dream_type")
                .and_then(|v| v.as_str())
                .unwrap_or("omni");
            if state.local_deriver {
                apply_representation(
                    state,
                    &task.workspace_id,
                    &observer,
                    &observed,
                    session,
                    rebuild,
                )?;
            } else if !run_llm_dream(
                state,
                &task.workspace_id,
                &observer,
                &observed,
                session,
                dream_type,
                rebuild,
            ) {
                apply_representation(
                    state,
                    &task.workspace_id,
                    &observer,
                    &observed,
                    session,
                    rebuild,
                )?;
            }
            record_dream_completion(state, &task.workspace_id, &observer, &observed, session);
        }
        "deletion" => {
            let kind = task
                .payload
                .get("deletion_type")
                .and_then(|v| v.as_str())
                .unwrap_or("");
            let resource = task
                .payload
                .get("resource_id")
                .and_then(|v| v.as_str())
                .unwrap_or("");
            match kind {
                "workspace" => {
                    let _ = state.store.delete_workspace(&task.workspace_id);
                }
                "session" => {
                    let sid = if resource.is_empty() {
                        task.session_id.as_deref().unwrap_or("")
                    } else {
                        resource
                    };
                    let _ = state.store.purge_session(&task.workspace_id, sid);
                }
                "scope_removal" => {
                    let session_name = task
                        .payload
                        .get("session_name")
                        .and_then(|v| v.as_str())
                        .filter(|s| !s.is_empty())
                        .unwrap_or(resource);
                    let session_name = if session_name.is_empty() {
                        task.session_id.as_deref().unwrap_or("")
                    } else {
                        session_name
                    };
                    let scope_peer = task
                        .payload
                        .get("scope_peer")
                        .and_then(|v| v.as_str())
                        .unwrap_or("");
                    let scope_id = task
                        .payload
                        .get("scope_id")
                        .and_then(|v| v.as_str())
                        .filter(|s| !s.is_empty())
                        .unwrap_or_else(|| {
                            scope_peer
                                .strip_prefix("scope.")
                                .unwrap_or(scope_peer)
                        });
                    if !scope_id.is_empty() && !session_name.is_empty() {
                        let _ = purge_scope_session_documents(
                            state,
                            &task.workspace_id,
                            scope_id,
                            session_name,
                        );
                    }
                }
                _ => {}
            }
        }
        "webhook" => {
            let event_type = task
                .payload
                .get("event_type")
                .and_then(|v| v.as_str())
                .unwrap_or("unknown");
            let data = task
                .payload
                .get("data")
                .cloned()
                .unwrap_or_else(|| json!({}));
            crate::webhooks::deliver_sync(state, &task.workspace_id, event_type, &data);
        }
        "summary" => {
            if let Some(session_id) = &task.session_id {
                let messages =
                    state.store.all_messages(&task.workspace_id, Some(session_id), None)?;
                let n = messages.len() as i64;
                let content = derive_summary(state, &messages);
                if !content.is_empty() {
                    let last_id = messages
                        .last()
                        .map(|m| m.id.clone())
                        .unwrap_or_else(|| "none".into());
                    let summary = Summary {
                        token_count: estimate_tokens(&content),
                        content: content.clone(),
                        message_id: last_id.clone(),
                        summary_type: "short".into(),
                        created_at: format_timestamp(&now()),
                    };
                    let short_n = state.messages_per_short_summary.max(1);
                    let long_n = state.messages_per_long_summary.max(1);
                    let write_short = n > 0 && n % short_n == 0;
                    let write_long = n > 0 && n % long_n == 0;
                    if write_short {
                        state
                            .store
                            .upsert_summary(&task.workspace_id, session_id, &summary)?;
                    }
                    if write_long {
                        let mut long = summary.clone();
                        long.summary_type = "long".into();
                        state
                            .store
                            .upsert_summary(&task.workspace_id, session_id, &long)?;
                    }
                }
            }
        }
        _ => {}
    }
    record_task_metrics(state, task);
    Ok(())
}

fn record_task_metrics(state: &AppState, task: &QueueTask) {
    if !state.metrics_enabled {
        return;
    }
    // Python DeriverTaskTypes: representation work is labeled `ingestion`.
    let task_type = match task.task_type.as_str() {
        "representation" => "ingestion",
        other => other,
    };
    state
        .metrics
        .record_deriver_queue_item(&task.workspace_id, task_type, 1);
    if let Some(n) = task.payload.get("token_count").and_then(|v| v.as_i64()) {
        if n > 0 {
            state.metrics.record_deriver_tokens(
                task_type,
                "input",
                "messages",
                n as u64,
            );
        }
    }
    if task.task_type == "summary" {
        if let Some(session_id) = &task.session_id {
            if let Ok(Some(s)) = state.store.get_summary(&task.workspace_id, session_id, "short") {
                if s.token_count > 0 {
                    state.metrics.record_deriver_tokens(
                        "summary",
                        "output",
                        "output_total",
                        s.token_count as u64,
                    );
                }
            }
        }
    }
}

fn record_dream_completion(
    state: &AppState,
    workspace_id: &str,
    observer: &str,
    observed: &str,
    session: Option<&str>,
) {
    let count = state
        .store
        .all_conclusions(workspace_id, Some(observer), Some(observed), session)
        .map(|c| c.len() as i64)
        .unwrap_or(0);
    let _ = state.store.set_dream_meta(
        workspace_id,
        observer,
        observed,
        &format_timestamp(&now()),
        count,
    );
}

fn parse_iso_z(s: &str) -> Option<chrono::DateTime<chrono::Utc>> {
    let owned;
    let candidate = if let Some(stripped) = s.strip_suffix('Z') {
        owned = format!("{stripped}+00:00");
        owned.as_str()
    } else {
        s
    };
    chrono::DateTime::parse_from_rfc3339(candidate)
        .ok()
        .map(|d| d.with_timezone(&chrono::Utc))
}

fn maybe_enqueue_idle_dream(
    state: &AppState,
    workspace_id: &str,
    observer: &str,
    observed: &str,
    session: Option<&str>,
) {
    if !state.dream_enabled {
        return;
    }
    let count = state
        .store
        .all_conclusions(workspace_id, Some(observer), Some(observed), session)
        .map(|c| c.len() as i64)
        .unwrap_or(0);
    let (last_at, last_count) = state
        .store
        .get_dream_meta(workspace_id, observer, observed)
        .ok()
        .flatten()
        .map(|(ts, n)| (Some(ts), n))
        .unwrap_or((None, 0));
    let documents_since_last_dream = count - last_count;
    if documents_since_last_dream < state.dream_document_threshold {
        return;
    }
    if let Some(ref ts) = last_at {
        if state.dream_min_hours_between_dreams > 0 {
            if let Some(last) = parse_iso_z(ts) {
                let hours = (now() - last).num_seconds() as f64 / 3600.0;
                if hours < state.dream_min_hours_between_dreams as f64 {
                    return;
                }
            }
        }
    }
    if state
        .store
        .has_unfinished_task(workspace_id, "dream", Some(observer), Some(observed))
        .unwrap_or(false)
    {
        return;
    }
    let delay = state.dream_idle_timeout_minutes;
    let available_at = if delay <= 0 {
        now()
    } else {
        now() + chrono::Duration::minutes(delay)
    };
    let payload = json!({
        "task_type": "dream",
        "dream_type": "omni",
        "observer": observer,
        "observed": observed,
        "session_name": session,
        "rebuild": false,
        "trigger_reason": "document_threshold",
        "delay_reason": if delay > 0 { "idle_timeout" } else { "immediate" },
        "document_threshold": state.dream_document_threshold,
        "documents_since_last_dream_at_schedule": count,
    });
    let _ = state.store.enqueue_available(
        workspace_id,
        session,
        Some(observer),
        Some(observed),
        TaskType::Dream,
        Some(&payload),
        Some(available_at),
    );
}

pub fn enqueue_for_messages(state: &AppState, workspace_id: &str, session_id: &str, messages: &[Message]) {
    if !state.deriver_enabled {
        return;
    }
    // Python enqueue(): new activity cancels pending dreams for observed=sender.
    if state.dream_enabled {
        let mut cancelled: std::collections::HashSet<String> = std::collections::HashSet::new();
        for m in messages {
            if cancelled.insert(m.peer_id.clone()) {
                let _ = state
                    .store
                    .cancel_pending_dreams_for_observed(workspace_id, &m.peer_id);
            }
        }
    }
    let mut seen = HashMap::<String, ()>::new();
    for m in messages {
        if seen.insert(m.peer_id.clone(), ()).is_some() {
            continue;
        }
        // Python get_effective_observe_me: if the sender is not observed, nobody
        // (including themselves) forms a representation of them.
        if !effective_observe_me(state, workspace_id, Some(session_id), &m.peer_id) {
            continue;
        }
        let batch_ids: Vec<String> = messages
            .iter()
            .filter(|x| x.peer_id == m.peer_id)
            .map(|x| x.id.clone())
            .collect();
        let batch_tokens: i64 = messages
            .iter()
            .filter(|x| x.peer_id == m.peer_id)
            .map(|x| x.token_count)
            .sum();
        let payload = json!({ "token_count": batch_tokens, "message_ids": batch_ids });
        let _ = state.store.enqueue_with_payload(
            workspace_id,
            Some(session_id),
            Some(&m.peer_id),
            Some(&m.peer_id),
            TaskType::Representation,
            Some(&payload),
        );
        if let Ok(peer_ids) = state.store.session_peer_ids(workspace_id, session_id) {
            for other in peer_ids {
                if other == m.peer_id {
                    continue;
                }
                if effective_observe_others(state, workspace_id, session_id, &other) {
                    let _ = state.store.enqueue_with_payload(
                        workspace_id,
                        Some(session_id),
                        Some(&other),
                        Some(&m.peer_id),
                        TaskType::Representation,
                        Some(&payload),
                    );
                }
            }
        }
    }
    // Python generate_queue_records: summary only when seq_in_session hits
    // messages_per_short_summary (20) or messages_per_long_summary (60).
    // Flush does not enqueue a summary for 2 messages.
    let total = state
        .store
        .all_messages(workspace_id, Some(session_id), None)
        .map(|m| m.len() as i64)
        .unwrap_or(0);
    let added = messages.len() as i64;
    let first_seq = (total - added + 1).max(1);
    let short = state.messages_per_short_summary.max(1);
    let long = state.messages_per_long_summary.max(1);
    for seq in first_seq..=total {
        if seq % short == 0 || seq % long == 0 {
            let _ = state.store.enqueue(
                workspace_id,
                Some(session_id),
                None,
                None,
                TaskType::Summary,
            );
        }
    }
}

pub fn kick_deriver(state: &AppState) {
    if !state.auto_deriver {
        return;
    }
    if state.inline_deriver {
        if let Err(e) = process_queue(state) {
            warn!(error = %e, "inline deriver failed");
        }
        return;
    }
    let state = state.clone();
    tokio::task::spawn_blocking(move || {
        if let Err(e) = process_queue(&state) {
            warn!(error = %e, "background deriver failed");
        }
    });
}

pub fn page_params(headers: &HeaderMap, query: &HashMap<String, String>) -> ApiResult<(i64, i64, bool)> {
    let _ = headers;
    let page = query
        .get("page")
        .and_then(|s| s.parse().ok())
        .unwrap_or(1);
    let reverse = match query.get("reverse") {
        Some(v) => matches!(v.to_lowercase().as_str(), "1" | "true" | "yes"),
        None => false,
    };
    let size = match query.get("size") {
        None => 50,
        Some(s) if s.is_empty() => 50,
        Some(s) => {
            let n: i64 = s.parse().map_err(|_| pagination_size_error(s, "int_parsing", None))?;
            if n < 1 {
                return Err(pagination_size_error(n, "greater_than_equal", Some(("ge", json!(1)))));
            }
            if n > 100 {
                return Err(pagination_size_error(n, "less_than_equal", Some(("le", json!(100)))));
            }
            n
        }
    };
    Ok((page.max(1), size, reverse))
}

fn pagination_size_error(input: impl serde::Serialize, typ: &str, ctx: Option<(&str, Value)>) -> ApiError {
    let input = serde_json::to_value(input).unwrap_or(json!(null));
    let mut err = json!({
        "type": typ,
        "loc": ["query", "size"],
        "msg": match typ {
            "less_than_equal" => "Input should be less than or equal to 100",
            "greater_than_equal" => "Input should be greater than or equal to 1",
            _ => "Input should be a valid integer",
        },
        "input": input,
    });
    if let Some((k, v)) = ctx {
        err["ctx"] = json!({k: v});
    }
    ApiError::with_json(StatusCode::UNPROCESSABLE_ENTITY, json!([err]))
}

/// Bind an ephemeral port and serve. Used by integration tests.
pub async fn spawn_test_server(db_path: &str) -> anyhow::Result<(String, JoinHandle<()>)> {
    let server = spawn_configured(ServerConfig {
        db_path: db_path.to_string(),
        inline_deriver: true,
        local_deriver: true,
        flush_enabled: true,
        ..ServerConfig::default()
    })
    .await?;
    Ok((server.base.clone(), server.leak()))
}

/// Test server with graceful shutdown and access to `AppState`.
pub struct TestServer {
    pub base: String,
    pub state: AppState,
    shutdown: Option<tokio::sync::oneshot::Sender<()>>,
    handle: Option<JoinHandle<()>>,
}

impl TestServer {
    pub async fn shutdown(mut self) {
        if let Some(tx) = self.shutdown.take() {
            let _ = tx.send(());
        }
        if let Some(handle) = self.handle.take() {
            let _ = handle.await;
        }
    }

    /// Keep the server running until the process exits (existing tests).
    fn leak(mut self) -> JoinHandle<()> {
        // Keep the shutdown sender alive so dropping TestServer does not stop the server.
        std::mem::forget(self.shutdown.take());
        self.handle.take().expect("test server handle")
    }
}

pub async fn spawn_configured(cfg: ServerConfig) -> anyhow::Result<TestServer> {
    let state = AppState::new(cfg)?;
    let listener = TcpListener::bind("127.0.0.1:0").await?;
    let addr = listener.local_addr()?;
    let app = app(state.clone());
    let (tx, rx) = tokio::sync::oneshot::channel::<()>();
    let handle = tokio::spawn(async move {
        if let Err(e) = axum::serve(listener, app)
            .with_graceful_shutdown(async move {
                let _ = rx.await;
            })
            .await
        {
            tracing::error!(error = %e, "test server exited");
        }
    });
    Ok(TestServer {
        base: format!("http://{addr}"),
        state,
        shutdown: Some(tx),
        handle: Some(handle),
    })
}

/// Chunk uploaded text into message-sized pieces.
pub fn chunk_text(text: &str, max_chars: usize) -> Vec<String> {
    let text = text.replace('\r', "");
    if text.trim().is_empty() {
        return Vec::new();
    }
    let mut chunks = Vec::new();
    let mut buf = String::new();
    for para in text.split("\n\n") {
        if buf.len() + para.len() + 2 > max_chars && !buf.is_empty() {
            chunks.push(buf.trim().to_string());
            buf.clear();
        }
        if para.len() > max_chars {
            if !buf.is_empty() {
                chunks.push(buf.trim().to_string());
                buf.clear();
            }
            let chars: Vec<char> = para.chars().collect();
            for piece in chars.chunks(max_chars) {
                chunks.push(piece.iter().collect());
            }
        } else {
            if !buf.is_empty() {
                buf.push_str("\n\n");
            }
            buf.push_str(para);
        }
    }
    if !buf.trim().is_empty() {
        chunks.push(buf.trim().to_string());
    }
    chunks
}

pub fn state_embed_backend(state: &AppState) -> Option<crate::llm::EmbedBackend> {
    crate::llm::select_embed_backend(
        Some(state.embedding_transport.as_str()),
        state.openai_api_key.as_deref(),
        state.gemini_api_key.as_deref(),
        state.openai_base_url.as_deref(),
        state.gemini_base_url.as_deref(),
        &state.embedding_model,
        state.embedding_dimensions,
    )
}

/// Store conclusion embeddings when `EMBED_MESSAGES` and an embedding backend exist.
pub fn maybe_embed_conclusions(state: &AppState, conclusions: &[Conclusion]) {
    if !state.embed_messages || conclusions.is_empty() {
        return;
    }
    let Some(backend) = state_embed_backend(state) else {
        return;
    };
    let store = state.store.clone();
    let pairs: Vec<(String, String)> = conclusions
        .iter()
        .map(|c| (c.id.clone(), c.content.clone()))
        .collect();
    // Python `create_observations` awaits `simple_batch_embed` (one HTTP call).
    crate::llm::block_on(async move {
        let texts: Vec<String> = pairs.iter().map(|(_, c)| c.clone()).collect();
        if let Ok(embs) = crate::llm::embed_many(&backend, &texts).await {
            for ((id, _), emb) in pairs.iter().zip(embs.into_iter()) {
                let _ = store.upsert_conclusion_embedding(id, &emb);
            }
        }
    });
}

#[cfg(test)]
mod toml_config_tests {
    use super::flatten_toml_config;
    #[test]
    fn section_key_flatten_matches_python_env_names() {
        let raw = r#"
[dream]
enabled = false

[deriver]
enabled = true

[auth]
use_auth = true
jwt_secret = "s3cret"

[app]
EMBED_MESSAGES = false

[llm]
OPENAI_API_KEY = "sk-test"
"#;
        let out = flatten_toml_config(raw);
        assert_eq!(out.get("DREAM_ENABLED").map(|s| s.as_str()), Some("false"));
        assert_eq!(out.get("DERIVER_ENABLED").map(|s| s.as_str()), Some("true"));
        assert_eq!(out.get("AUTH_USE_AUTH").map(|s| s.as_str()), Some("true"));
        assert_eq!(out.get("AUTH_JWT_SECRET").map(|s| s.as_str()), Some("s3cret"));
        assert_eq!(out.get("EMBED_MESSAGES").map(|s| s.as_str()), Some("false"));
        assert_eq!(out.get("LLM_OPENAI_API_KEY").map(|s| s.as_str()), Some("sk-test"));
    }

    #[test]
    fn python_nested_env_aliases_include_dot_and_dunder() {
        let aliases = super::python_env_aliases("DREAM_ENABLED");
        assert!(aliases.contains(&"DREAM_ENABLED".into()));
        assert!(aliases.contains(&"DREAM.ENABLED".into()));
        assert!(aliases.contains(&"DREAM__ENABLED".into()));
        let flush = super::python_env_aliases("DERIVER_FLUSH_ENABLED");
        assert!(flush.contains(&"DERIVER_FLUSH_ENABLED".into()));
        assert!(flush.contains(&"DERIVER.FLUSH_ENABLED".into()));
        assert!(flush.contains(&"DERIVER__FLUSH_ENABLED".into()));
        let tokens = super::python_env_aliases("DERIVER_REPRESENTATION_BATCH_WORK_UNIT_TARGET_TOKENS");
        assert!(tokens.contains(&"DERIVER.REPRESENTATION_BATCH_WORK_UNIT_TARGET_TOKENS".into()));
        assert!(tokens.contains(&"DERIVER__REPRESENTATION_BATCH_WORK_UNIT_TARGET_TOKENS".into()));
    }
}

#[cfg(test)]
mod page_params_tests {
    use super::page_params;
    use axum::http::HeaderMap;
    use std::collections::HashMap;

    fn q(pairs: &[(&str, &str)]) -> HashMap<String, String> {
        pairs.iter().map(|(k, v)| (k.to_string(), v.to_string())).collect()
    }

    #[test]
    fn defaults_page_1_size_50() {
        let (page, size, reverse) = page_params(&HeaderMap::new(), &q(&[])).unwrap();
        assert_eq!((page, size, reverse), (1, 50, false));
    }

    #[test]
    fn size_over_100_is_422() {
        let err = page_params(&HeaderMap::new(), &q(&[("size", "101")])).unwrap_err();
        assert_eq!(err.status_code_for_test(), axum::http::StatusCode::UNPROCESSABLE_ENTITY);
    }

    #[test]
    fn size_under_1_is_422() {
        let err = page_params(&HeaderMap::new(), &q(&[("size", "0")])).unwrap_err();
        assert_eq!(err.status_code_for_test(), axum::http::StatusCode::UNPROCESSABLE_ENTITY);
        let err = page_params(&HeaderMap::new(), &q(&[("size", "-3")])).unwrap_err();
        assert_eq!(err.status_code_for_test(), axum::http::StatusCode::UNPROCESSABLE_ENTITY);
    }

    #[test]
    fn nit_pagination_422_is_pydantic_list() {
        let err = page_params(&HeaderMap::new(), &q(&[("size", "101")])).unwrap_err();
        let detail = err.detail_json_for_test();
        let arr = detail.as_array().expect("detail must be a pydantic list");
        assert_eq!(arr[0]["type"], "less_than_equal");
        assert_eq!(arr[0]["loc"], serde_json::json!(["query", "size"]));
        assert_eq!(arr[0]["input"], 101);
        assert!(arr[0].get("msg").is_some());
        assert_eq!(arr[0]["ctx"]["le"], 100);

        let err = page_params(&HeaderMap::new(), &q(&[("size", "nope")])).unwrap_err();
        let detail = err.detail_json_for_test();
        let arr = detail.as_array().expect("int_parsing detail list");
        assert_eq!(arr[0]["type"], "int_parsing");
        assert_eq!(arr[0]["loc"], serde_json::json!(["query", "size"]));
        assert_eq!(arr[0]["input"], "nope");
    }
}


#[cfg(test)]
mod honcho_error_invalid_tests {
    use super::ApiError;
    use axum::http::StatusCode;
    use honcho_core::error::HonchoError;
    use serde_json::json;

    #[test]
    fn invalid_is_pydantic_422_list() {
        let err: ApiError = HonchoError::invalid("search query must not be empty").into();
        assert_eq!(err.status_code_for_test(), StatusCode::UNPROCESSABLE_ENTITY);
        let d = err.detail_json_for_test();
        let arr = d.as_array().expect("detail must be a pydantic list");
        assert_eq!(arr[0]["type"], "value_error");
        assert_eq!(arr[0]["loc"], json!(["body"]));
        assert_eq!(arr[0]["msg"], "search query must not be empty");
        assert_eq!(arr[0]["input"], json!(null));
    }

    #[test]
    fn observer_limit_is_400_string_not_422() {
        let err: ApiError = honcho_core::storage::observer_limit_err("over-limit", 11).into();
        assert_eq!(err.status_code_for_test(), StatusCode::BAD_REQUEST);
        let expected = "Cannot create session over-limit with 11 observers. Maximum allowed is 10 observers per session. Observers are peers with 'observe_others' set to true.";
        assert_eq!(err.detail(), expected);
        let d = err.detail_json_for_test();
        assert_eq!(d, json!(expected));
        assert!(d.as_array().is_none(), "observer limit must not be a pydantic 422 list: {d}");
    }
}

#[cfg(test)]
mod leftover_chunk_tests {
    use super::chunk_text;
    use crate::files::CHUNK_CHARS;

    #[test]
    fn ten_k_string_is_one_chunk_at_25k_not_three_at_4000() {
        let text = "x".repeat(10_000);
        let chunks = chunk_text(&text, CHUNK_CHARS);
        assert_eq!(chunks.len(), 1, "{:?}", chunks.len());
        assert_eq!(chunks[0].len(), 10_000);
        let old = chunk_text(&text, 4000);
        assert_eq!(old.len(), 3, "sanity: 4000-char splitter still splits");
    }
}

#[cfg(test)]
mod deriver_batch_window_tests {
    use super::deriver_batch_window;
    use chrono::Utc;
    use honcho_core::types::Message;
    use serde_json::json;

    fn msg(id: &str, peer: &str, content: &str) -> Message {
        Message {
            id: id.into(),
            content: content.into(),
            peer_id: peer.into(),
            session_id: "s".into(),
            metadata: json!({}),
            created_at: Utc::now(),
            workspace_id: "w".into(),
            token_count: 17,
        }
    }

    #[test]
    fn oat_milk_alice_job_is_alice_only() {
        let alice = msg("1", "alice", "I've been drinking oat milk in my coffee ever since Priya recommended it last month.");
        let tutor = msg("2", "tutor", "Nice — Priya has good taste. How has the oat milk been treating you?");
        let session = vec![alice, tutor];
        let w = deriver_batch_window(&session, "alice", Some(&["1".into()]));
        assert_eq!(w.iter().map(|m| m.peer_id.as_str()).collect::<Vec<_>>(), vec!["alice"]);
        let w = deriver_batch_window(&session, "tutor", Some(&["2".into()]));
        assert_eq!(w.iter().map(|m| m.peer_id.as_str()).collect::<Vec<_>>(), vec!["alice", "tutor"]);
    }

    #[test]
    fn later_alice_turn_is_not_on_tutor_job() {
        let session = vec![
            msg("1", "alice", "a1"),
            msg("2", "tutor", "t1"),
            msg("3", "alice", "a2"),
        ];
        let tutor = deriver_batch_window(&session, "tutor", Some(&["2".into()]));
        assert_eq!(tutor.iter().map(|m| m.id.as_str()).collect::<Vec<_>>(), vec!["1", "2"]);
        let alice = deriver_batch_window(&session, "alice", None);
        assert_eq!(alice.iter().map(|m| m.id.as_str()).collect::<Vec<_>>(), vec!["1", "2", "3"]);
    }

    #[test]
    fn later_alice_unit_starts_at_preceding_other_peer() {
        let session = vec![
            msg("1", "alice", "a1"),
            msg("2", "tutor", "t1"),
            msg("3", "alice", "pdf"),
        ];
        let w = deriver_batch_window(&session, "alice", Some(&["3".into()]));
        assert_eq!(
            w.iter().map(|m| m.id.as_str()).collect::<Vec<_>>(),
            vec!["2", "3"],
            "Python later alice unit is preceding-tutor + new alice, not the original line"
        );
    }
}
