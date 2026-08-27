//! Multi-provider chat matching Python `src/llm` transports.
//!
//! Python `LLMSettings` keys: `LLM_OPENAI_API_KEY`, `LLM_ANTHROPIC_API_KEY`,
//! `LLM_GEMINI_API_KEY` (plus optional `*_BASE_URL`). Default dialectic
//! transport is OpenAI; when that key is unset we fall through to Anthropic
//! then Gemini. No key + local deriver off → 500 like Python.
//!
//! OpenAI-compatible bases (OpenRouter, local proxies) work via
//! `LLM_OPENAI_BASE_URL`. Embeddings POST `{base}/embeddings`.

use futures_util::StreamExt;
use honcho_core::types::{Conclusion, DeriverOutput, Message};
use serde_json::{json, Value};

use crate::agent_tools::{execute_tool, ToolContext};
use crate::prompts;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ChatProvider {
    OpenAi {
        api_key: String,
        model: String,
        base_url: String,
    },
    Anthropic {
        api_key: String,
        model: String,
        base_url: String,
    },
    Gemini {
        api_key: String,
        model: String,
        base_url: String,
    },
}

impl ChatProvider {
    pub fn name(&self) -> &'static str {
        match self {
            Self::OpenAi { .. } => "openai",
            Self::Anthropic { .. } => "anthropic",
            Self::Gemini { .. } => "gemini",
        }
    }

    pub fn model(&self) -> &str {
        match self {
            Self::OpenAi { model, .. } | Self::Anthropic { model, .. } | Self::Gemini { model, .. } => model,
        }
    }

    pub fn with_model(self, model: impl Into<String>) -> Self {
        let model = model.into();
        match self {
            Self::OpenAi { api_key, base_url, .. } => Self::OpenAi { api_key, model, base_url },
            Self::Anthropic { api_key, base_url, .. } => Self::Anthropic { api_key, model, base_url },
            Self::Gemini { api_key, base_url, .. } => Self::Gemini { api_key, model, base_url },
        }
    }
}

fn nonempty(s: Option<&str>) -> Option<&str> {
    s.map(str::trim).filter(|s| !s.is_empty())
}

/// Default OpenAI-compatible base (no trailing slash).
pub fn openai_base_url(base: Option<&str>) -> String {
    nonempty(base)
        .unwrap_or("https://api.openai.com/v1")
        .trim_end_matches('/')
        .to_string()
}

/// `LLM_EMBEDDING_MODEL`, or OpenRouter-prefixed default when the base contains
/// `openrouter`, else `text-embedding-3-small`.
pub fn resolve_embedding_model(explicit: Option<&str>, base_url: Option<&str>) -> String {
    if let Some(m) = nonempty(explicit) {
        return m.to_string();
    }
    let base = base_url.unwrap_or("").to_lowercase();
    if base.contains("openrouter") {
        "openai/text-embedding-3-small".into()
    } else {
        "text-embedding-3-small".into()
    }
}

/// Python default transport is OpenAI. If that key is missing, use whichever
/// other provider key is set (Anthropic, then Gemini).
pub fn select_chat_provider(
    openai_key: Option<&str>,
    anthropic_key: Option<&str>,
    gemini_key: Option<&str>,
    openai_base: Option<&str>,
    anthropic_base: Option<&str>,
    gemini_base: Option<&str>,
) -> Option<ChatProvider> {
    if let Some(api_key) = nonempty(openai_key) {
        let model = std::env::var("LLM_OPENAI_MODEL")
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| "gpt-5.4-mini".into());
        return Some(ChatProvider::OpenAi {
            api_key: api_key.to_string(),
            model,
            base_url: openai_base_url(openai_base),
        });
    }
    if let Some(api_key) = nonempty(anthropic_key) {
        return Some(ChatProvider::Anthropic {
            api_key: api_key.to_string(),
            model: "claude-sonnet-4-20250514".into(),
            base_url: nonempty(anthropic_base)
                .unwrap_or("https://api.anthropic.com")
                .trim_end_matches('/')
                .to_string(),
        });
    }
    if let Some(api_key) = nonempty(gemini_key) {
        return Some(ChatProvider::Gemini {
            api_key: api_key.to_string(),
            model: "gemini-2.0-flash".into(),
            base_url: nonempty(gemini_base)
                .unwrap_or("https://generativelanguage.googleapis.com/v1beta")
                .trim_end_matches('/')
                .to_string(),
        });
    }
    None
}

/// Python `EMBEDDING.MODEL_CONFIG.transport`. Gemini when transport=gemini, or
/// when a Gemini key is set and no OpenAI embedding key is configured.
pub fn select_embed_backend(
    transport: Option<&str>,
    openai_key: Option<&str>,
    gemini_key: Option<&str>,
    openai_base: Option<&str>,
    gemini_base: Option<&str>,
    embedding_model: &str,
    dimensions: i64,
) -> Option<EmbedBackend> {
    let t = nonempty(transport).unwrap_or("").to_lowercase();
    let gemini = t == "gemini"
        || (t.is_empty() && nonempty(openai_key).is_none() && nonempty(gemini_key).is_some());
    if gemini {
        let api_key = nonempty(gemini_key)?;
        let model = if embedding_model.trim().is_empty()
            || embedding_model.contains("text-embedding")
        {
            "gemini-embedding-001".to_string()
        } else {
            embedding_model.to_string()
        };
        return Some(EmbedBackend::Gemini {
            api_key: api_key.to_string(),
            base_url: gemini_embed_base_url(gemini_base),
            model,
            dimensions,
        });
    }
    let api_key = nonempty(openai_key)?;
    Some(EmbedBackend::OpenAi {
        api_key: api_key.to_string(),
        base_url: openai_base_url(openai_base),
        model: embedding_model.to_string(),
    })
}

pub async fn chat(provider: &ChatProvider, query: &str, context: &str) -> Result<String, String> {
    let system = format!("You are Honcho. Answer from this stored context:\n{context}");
    complete(provider, &system, query, None).await
}

/// Cheap chat completion (20s timeout). `max_tokens` caps deriver prompts.
pub async fn complete(
    provider: &ChatProvider,
    system: &str,
    user: &str,
    max_tokens: Option<u32>,
) -> Result<String, String> {
    match provider {
        ChatProvider::OpenAi {
            api_key,
            model,
            base_url,
        } => openai_complete(api_key, model, base_url, system, user, max_tokens).await,
        ChatProvider::Anthropic {
            api_key,
            model,
            base_url,
        } => anthropic_complete(api_key, model, base_url, system, user, max_tokens).await,
        ChatProvider::Gemini {
            api_key,
            model,
            base_url,
        } => gemini_complete(api_key, model, base_url, system, user).await,
    }
}

fn http_client() -> Result<reqwest::Client, String> {
    http_client_timeout(20)
}

fn http_client_timeout(secs: u64) -> Result<reqwest::Client, String> {
    // Python `AsyncOpenAI` user-agent (`openai/_base_client.py`). OpenRouter
    // sees this on the live overlay; reqwest's default UA was a remaining
    // request-field split after windows/title/temp matched.
    let mut headers = reqwest::header::HeaderMap::new();
    headers.insert(
        reqwest::header::USER_AGENT,
        reqwest::header::HeaderValue::from_static("AsyncOpenAI/Python 2.36.0"),
    );
    // Python `openai/_base_client.py` `platform_headers` — OpenRouter sees these
    // on the live Python client. Match them so attribution/routing is identical.
    headers.insert("x-stainless-lang", reqwest::header::HeaderValue::from_static("python"));
    headers.insert(
        "x-stainless-package-version",
        reqwest::header::HeaderValue::from_static("2.36.0"),
    );
    headers.insert("x-stainless-os", reqwest::header::HeaderValue::from_static("Linux"));
    headers.insert("x-stainless-arch", reqwest::header::HeaderValue::from_static("x64"));
    headers.insert(
        "x-stainless-runtime",
        reqwest::header::HeaderValue::from_static("CPython"),
    );
    headers.insert(
        "x-stainless-runtime-version",
        reqwest::header::HeaderValue::from_static("3.11.16"),
    );
    reqwest::Client::builder()
        .timeout(std::time::Duration::from_secs(secs))
        .default_headers(headers)
        .build()
        .map_err(|e| e.to_string())
}

/// Python `config.toml.example` documents `temperature = 0.0`.
/// Providers treat an omitted field as ~1.0, which drifts wording vs Python.
pub const DEFAULT_CHAT_TEMPERATURE: f64 = 0.0;

/// Python `effective_temperature`: keep 0.0 on the first attempt; bump to 0.2
/// on later attempts (`attempt > 1`) so retries have a little variety.
pub fn effective_temperature(configured: f64, attempt: u32) -> f64 {
    if configured == 0.0 && attempt > 1 {
        0.2
    } else {
        configured
    }
}

fn chat_temperature() -> f64 {
    effective_temperature(DEFAULT_CHAT_TEMPERATURE, 1)
}

/// Python `ConfiguredModelSettings.seed`. Sent only when set (Python default None).
pub fn chat_seed() -> Option<i64> {
    for key in [
        "DERIVER_MODEL_CONFIG__SEED",
        "LLM_SEED",
        "DERIVER_MODEL_CONFIG_SEED",
        "SUMMARY_MODEL_CONFIG__SEED",
        "DREAM_DEDUCTION_MODEL_CONFIG__SEED",
        "DREAM_INDUCTION_MODEL_CONFIG__SEED",
        "DIALECTIC_LEVELS__LOW__MODEL_CONFIG__SEED",
        "DIALECTIC_LEVELS__MINIMAL__MODEL_CONFIG__SEED",
        "DIALECTIC_LEVELS__MEDIUM__MODEL_CONFIG__SEED",
        "DIALECTIC_LEVELS__HIGH__MODEL_CONFIG__SEED",
        "DIALECTIC_LEVELS__MAX__MODEL_CONFIG__SEED",
    ] {
        if let Ok(v) = std::env::var(key) {
            let v = v.trim();
            if v.is_empty() {
                continue;
            }
            if let Ok(n) = v.parse::<i64>() {
                return Some(n);
            }
        }
    }
    None
}


#[derive(Debug, Clone)]
pub struct ChatCompletion {
    pub content: String,
    pub tool_calls: Vec<ToolCall>,
}

#[derive(Debug, Clone)]
pub struct ToolCall {
    pub id: String,
    pub name: String,
    pub arguments: Value,
    /// Original provider `function.arguments` JSON string.
    pub arguments_raw: String,
}

impl ToolCall {
    fn new(id: impl Into<String>, name: impl Into<String>, arguments: Value) -> Self {
        let arguments_raw = python_json_dumps(&arguments);
        Self {
            id: id.into(),
            name: name.into(),
            arguments,
            arguments_raw,
        }
    }

    fn with_raw(
        id: impl Into<String>,
        name: impl Into<String>,
        arguments: Value,
        arguments_raw: String,
    ) -> Self {
        Self {
            id: id.into(),
            name: name.into(),
            arguments,
            arguments_raw,
        }
    }
}

/// Python `json.dumps` default separators `(', ', ': ')`.
fn python_json_dumps(v: &Value) -> String {
    match v {
        Value::Null => "null".into(),
        Value::Bool(true) => "true".into(),
        Value::Bool(false) => "false".into(),
        Value::Number(n) => n.to_string(),
        Value::String(s) => serde_json::to_string(s).unwrap_or_else(|_| "\"\"".into()),
        Value::Array(arr) => {
            let inner = arr.iter().map(python_json_dumps).collect::<Vec<_>>().join(", ");
            format!("[{inner}]")
        }
        Value::Object(map) => {
            let inner = map
                .iter()
                .map(|(k, val)| {
                    format!(
                        "{}: {}",
                        serde_json::to_string(k).unwrap_or_else(|_| "\"\"".into()),
                        python_json_dumps(val)
                    )
                })
                .collect::<Vec<_>>()
                .join(", ");
            format!("{{{inner}}}")
        }
    }
}

/// Python `json.dumps(json.loads(raw))` keeping original key order for compact JSON.
fn python_json_dumps_str(raw: &str) -> String {
    let raw = raw.trim();
    if raw.is_empty() {
        return "{}".into();
    }
    if serde_json::from_str::<Value>(raw).is_err() {
        return raw.to_string();
    }
    // ident33 n=8: ", " inside observation text (e.g. "July 2026, indicating")
    // made this return compact provider JSON. Always space structural :/,
    // idempotently (do not double-space already-pretty JSON).
    insert_python_json_spaces(raw)
}

fn insert_python_json_spaces(raw: &str) -> String {
    let chars: Vec<char> = raw.chars().collect();
    let mut out = String::with_capacity(raw.len() + 16);
    let mut in_str = false;
    let mut escape = false;
    let mut i = 0;
    while i < chars.len() {
        let ch = chars[i];
        if in_str {
            out.push(ch);
            if escape {
                escape = false;
            } else if ch == '\\' {
                escape = true;
            } else if ch == '"' {
                in_str = false;
            }
            i += 1;
            continue;
        }
        match ch {
            '"' => {
                in_str = true;
                out.push('"');
            }
            ':' | ',' => {
                out.push(ch);
                if chars.get(i + 1) != Some(&' ') {
                    out.push(' ');
                }
            }
            _ => out.push(ch),
        }
        i += 1;
    }
    out
}

async fn openai_complete(
    api_key: &str,
    model: &str,
    base_url: &str,
    system: &str,
    user: &str,
    max_tokens: Option<u32>,
) -> Result<String, String> {
    let messages = vec![
        json!({"role": "system", "content": system}),
        json!({"role": "user", "content": user}),
    ];
    let turn = openai_chat(api_key, model, base_url, &messages, None, max_tokens, false, 20, None).await?;
    if turn.content.is_empty() && turn.tool_calls.is_empty() {
        return Err("empty provider response".into());
    }
    Ok(turn.content)
}


/// Live OpenAI Python 2.36 `CompletionCreateParams` TypedDict field order
/// (what httpx actually POSTs). ident10: `_build_params` insertion order
/// still hashed differently than the SDK wire.
/// Order of keys we emit: messages, model, max_tokens, response_format,
/// seed, stream_options, temperature, tool_choice, tools, stream.
fn openai_compat_body(
    model: &str,
    messages: &[Value],
    max_tokens: Option<u32>,
    json_mode: bool,
    tools: Option<&[Value]>,
    tool_choice: Option<&str>,
    stream: bool,
) -> Value {
    let mut map = serde_json::Map::new();
    map.insert("messages".into(), json!(messages));
    map.insert("model".into(), json!(model));
    if let Some(n) = max_tokens {
        map.insert("max_tokens".into(), json!(n));
    }
    if json_mode {
        map.insert("response_format".into(), json!({"type": "json_object"}));
    }
    if let Some(seed) = chat_seed() {
        map.insert("seed".into(), json!(seed));
    }
    map.insert("temperature".into(), json!(chat_temperature()));
    if let Some(tools) = tools {
        if !tools.is_empty() {
            if let Some(choice) = tool_choice {
                map.insert("tool_choice".into(), json!(choice));
            }
            map.insert("tools".into(), json!(tools));
        }
    }
    if stream {
        map.insert("stream".into(), json!(true));
    }
    Value::Object(map)
}

/// Python `DERIVER.MODEL_CONFIG.structured_output_mode`. Stock default is unset/None
/// → `chat.completions.parse()` json_schema. Overlay may set `json_object`.
fn structured_output_json_object() -> bool {
    std::env::var("DERIVER_MODEL_CONFIG__STRUCTURED_OUTPUT_MODE")
        .ok()
        .map(|s| s.trim().to_ascii_lowercase())
        .as_deref()
        == Some("json_object")
}

/// OpenAI Python 2.36 `type_to_response_format_param(PromptRepresentation)` —
/// what `chat.completions.parse()` actually POSTs. Compact JSON, key order
/// schema/name/strict, strict schema with additionalProperties:false.
/// ident36 python inbound used this exact object.
const PROMPT_REPRESENTATION_PARSE_RESPONSE_FORMAT_JSON: &str = r###"{"type":"json_schema","json_schema":{"schema":{"$defs":{"ExplicitObservationBase":{"properties":{"content":{"description":"The explicit observation","title":"Content","type":"string"}},"required":["content"],"title":"ExplicitObservationBase","type":"object","additionalProperties":false}},"description":"The representation format that is used when getting structured output from an LLM.","properties":{"explicit":{"description":"Facts LITERALLY stated by the user - direct quotes or clear paraphrases only, no interpretation or inference. Example: ['The user is 25 years old', 'The user has a dog named Rover']","items":{"$ref":"#/$defs/ExplicitObservationBase"},"title":"Explicit","type":"array"}},"title":"PromptRepresentation","type":"object","additionalProperties":false,"required":["explicit"]},"name":"PromptRepresentation","strict":true}}"###;

fn prompt_representation_parse_response_format() -> Value {
    serde_json::from_str(PROMPT_REPRESENTATION_PARSE_RESPONSE_FORMAT_JSON)
        .expect("static PromptRepresentation parse() response_format")
}

/// Stock Python deriver `parse()` wire: messages, model, max_tokens,
/// response_format, seed, stream, temperature. `stream` is explicit false.
fn openai_parse_compat_body(model: &str, messages: &[Value], max_tokens: Option<u32>) -> Value {
    let mut map = serde_json::Map::new();
    map.insert("messages".into(), json!(messages));
    map.insert("model".into(), json!(model));
    if let Some(n) = max_tokens {
        map.insert("max_tokens".into(), json!(n));
    }
    map.insert(
        "response_format".into(),
        prompt_representation_parse_response_format(),
    );
    if let Some(seed) = chat_seed() {
        map.insert("seed".into(), json!(seed));
    }
    map.insert("stream".into(), json!(false));
    map.insert("temperature".into(), json!(chat_temperature()));
    Value::Object(map)
}

async fn openai_chat(
    api_key: &str,
    model: &str,
    base_url: &str,
    messages: &[Value],
    tools: Option<&[Value]>,
    max_tokens: Option<u32>,
    json_mode: bool,
    timeout_secs: u64,
    tool_choice: Option<&str>,
) -> Result<ChatCompletion, String> {
    let body = openai_compat_body(model, messages, max_tokens, json_mode, tools, tool_choice, false);
    openai_chat_send(api_key, base_url, &body, timeout_secs).await
}

async fn openai_chat_send(
    api_key: &str,
    base_url: &str,
    body: &Value,
    timeout_secs: u64,
) -> Result<ChatCompletion, String> {
    let client = http_client_timeout(timeout_secs)?;
    // Python `src/llm/registry.py` `_DEFAULT_HEADERS_BY_BASE_URL` for OpenRouter.
    let resp = client
        .post(format!("{base_url}/chat/completions"))
        .bearer_auth(api_key)
        .header("HTTP-Referer", "https://honcho.dev")
        .header("X-Openrouter-Title", "Honcho")
        .json(body)
        .send()
        .await
        .map_err(|e| e.to_string())?;
    if !resp.status().is_success() {
        let status = resp.status();
        let text = resp.text().await.unwrap_or_default();
        let snippet: String = text.chars().take(240).collect();
        return Err(format!("provider status {status}: {snippet}"));
    }
    let v: Value = resp.json().await.map_err(|e| e.to_string())?;
    let msg = v
        .pointer("/choices/0/message")
        .cloned()
        .ok_or_else(|| "empty provider response".to_string())?;
    let content = msg
        .get("content")
        .and_then(|c| c.as_str())
        .unwrap_or("")
        .to_string();
    let mut tool_calls = Vec::new();
    if let Some(arr) = msg.get("tool_calls").and_then(|c| c.as_array()) {
        for tc in arr {
            let id = tc.get("id").and_then(|x| x.as_str()).unwrap_or("").to_string();
            let name = tc
                .pointer("/function/name")
                .and_then(|x| x.as_str())
                .unwrap_or("")
                .to_string();
            let args_raw = tc
                .pointer("/function/arguments")
                .and_then(|x| x.as_str())
                .unwrap_or("{}")
                .to_string();
            let arguments = serde_json::from_str(&args_raw).unwrap_or_else(|_| json!({}));
            if !name.is_empty() {
                // ident30: use provider tool_call id as-is (Python SDK). Do not invent call_{name}_{n}.
                tool_calls.push(ToolCall::with_raw(id, name, arguments, args_raw));
            }
        }
    }
    Ok(ChatCompletion { content, tool_calls })
}

async fn anthropic_complete(
    api_key: &str,
    model: &str,
    base_url: &str,
    system: &str,
    user: &str,
    max_tokens: Option<u32>,
) -> Result<String, String> {
    let client = http_client()?;
    let resp = client
        .post(format!("{base_url}/v1/messages"))
        .header("x-api-key", api_key)
        .header("anthropic-version", "2023-06-01")
        .json(&json!({
            "model": model,
            "max_tokens": max_tokens.unwrap_or(1024),
            "temperature": chat_temperature(),
            "system": system,
            "messages": [{"role": "user", "content": user}]
        }))
        .send()
        .await
        .map_err(|e| e.to_string())?;
    if !resp.status().is_success() {
        return Err(format!("provider status {}", resp.status()));
    }
    let v: Value = resp.json().await.map_err(|e| e.to_string())?;
    if let Some(arr) = v.get("content").and_then(|c| c.as_array()) {
        let mut out = String::new();
        for block in arr {
            if block.get("type").and_then(|t| t.as_str()) == Some("text") {
                if let Some(t) = block.get("text").and_then(|t| t.as_str()) {
                    out.push_str(t);
                }
            }
        }
        if !out.is_empty() {
            return Ok(out);
        }
    }
    Err("empty provider response".into())
}

async fn gemini_complete(
    api_key: &str,
    model: &str,
    base_url: &str,
    system: &str,
    user: &str,
) -> Result<String, String> {
    let client = http_client()?;
    let url = format!("{base_url}/models/{model}:generateContent?key={api_key}");
    let resp = client
        .post(url)
        .json(&json!({
            "system_instruction": {"parts": [{"text": system}]},
            "contents": [{"role": "user", "parts": [{"text": user}]}],
            "generationConfig": {"temperature": chat_temperature()},
        }))
        .send()
        .await
        .map_err(|e| e.to_string())?;
    if !resp.status().is_success() {
        return Err(format!("provider status {}", resp.status()));
    }
    let v: Value = resp.json().await.map_err(|e| e.to_string())?;
    v.pointer("/candidates/0/content/parts/0/text")
        .and_then(|c| c.as_str())
        .map(|s| s.to_string())
        .ok_or_else(|| "empty provider response".into())
}

/// POST `{base}/embeddings` (OpenAI-compatible, including OpenRouter).
pub async fn embed(
    api_key: &str,
    base_url: &str,
    model: &str,
    text: &str,
) -> Result<Vec<f32>, String> {
    let mut vecs = embed_openai_batch(api_key, base_url, model, &[text.to_string()]).await?;
    vecs.pop().ok_or_else(|| "empty embedding response".into())
}

#[derive(Debug, Clone)]
pub enum EmbedBackend {
    OpenAi {
        api_key: String,
        base_url: String,
        model: String,
    },
    Gemini {
        api_key: String,
        base_url: String,
        model: String,
        dimensions: i64,
    },
}

pub fn gemini_embed_base_url(base: Option<&str>) -> String {
    nonempty(base)
        .unwrap_or("https://generativelanguage.googleapis.com/v1beta")
        .trim_end_matches('/')
        .to_string()
}

/// Python `google.genai` embed_content URL.
pub fn gemini_embed_url(base_url: &str, model: &str, api_key: &str) -> String {
    let base = base_url.trim_end_matches('/');
    let model = model.trim_start_matches("models/");
    format!("{base}/models/{model}:embedContent?key={api_key}")
}

/// Python `embed_content(..., config={output_dimensionality})` body.
pub fn gemini_embed_payload(text: &str, dimensions: i64) -> Value {
    json!({
        "content": {"parts": [{"text": text}]},
        "outputDimensionality": dimensions,
    })
}

pub async fn embed_with(backend: &EmbedBackend, text: &str) -> Result<Vec<f32>, String> {
    let mut vecs = embed_many(backend, &[text.to_string()]).await?;
    vecs.pop().ok_or_else(|| "empty embedding response".into())
}

/// Python `simple_batch_embed` / `embed()` — OpenAI `input` is always a JSON array.
pub async fn embed_many(backend: &EmbedBackend, texts: &[String]) -> Result<Vec<Vec<f32>>, String> {
    if texts.is_empty() {
        return Ok(Vec::new());
    }
    match backend {
        EmbedBackend::OpenAi { api_key, base_url, model } => {
            embed_openai_batch(api_key, base_url, model, texts).await
        }
        EmbedBackend::Gemini { api_key, base_url, model, dimensions } => {
            let mut out = Vec::with_capacity(texts.len());
            for t in texts {
                out.push(embed_gemini(api_key, base_url, model, t, *dimensions).await?);
            }
            Ok(out)
        }
    }
}

/// Python OpenAI SDK embeddings.create wire order: input, model, encoding_format.
/// ident36 leftover: rust `model` first meant identical texts missed the shared cache.
pub fn openai_embed_payload(model: &str, texts: &[String]) -> Value {
    json!({
        "input": texts,
        "model": model,
        "encoding_format": "float",
    })
}

async fn embed_openai_batch(
    api_key: &str,
    base_url: &str,
    model: &str,
    texts: &[String],
) -> Result<Vec<Vec<f32>>, String> {
    let client = http_client()?;
    let base = base_url.trim_end_matches('/');
    let resp = client
        .post(format!("{base}/embeddings"))
        .bearer_auth(api_key)
        .header("HTTP-Referer", "https://honcho.dev")
        .header("X-Openrouter-Title", "Honcho")
        .json(&openai_embed_payload(model, texts))
        .send()
        .await
        .map_err(|e| e.to_string())?;
    if !resp.status().is_success() {
        return Err(format!("provider status {}", resp.status()));
    }
    let v: Value = resp.json().await.map_err(|e| e.to_string())?;
    let data = v
        .get("data")
        .and_then(|c| c.as_array())
        .ok_or_else(|| "empty embedding response".to_string())?;
    let mut out = Vec::with_capacity(texts.len());
    for i in 0..texts.len() {
        let arr = data
            .get(i)
            .and_then(|row| row.get("embedding"))
            .and_then(|c| c.as_array())
            .ok_or_else(|| format!("empty embedding response index {i}"))?;
        out.push(
            arr.iter()
                .filter_map(|x| x.as_f64().map(|f| f as f32))
                .collect(),
        );
    }
    Ok(out)
}

async fn embed_gemini(
    api_key: &str,
    base_url: &str,
    model: &str,
    text: &str,
    dimensions: i64,
) -> Result<Vec<f32>, String> {
    let client = http_client()?;
    let url = gemini_embed_url(base_url, model, api_key);
    let resp = client
        .post(&url)
        .json(&gemini_embed_payload(text, dimensions))
        .send()
        .await
        .map_err(|e| e.to_string())?;
    if !resp.status().is_success() {
        return Err(format!("provider status {}", resp.status()));
    }
    let v: Value = resp.json().await.map_err(|e| e.to_string())?;
    let arr = v
        .pointer("/embedding/values")
        .or_else(|| v.pointer("/embeddings/0/values"))
        .and_then(|c| c.as_array())
        .ok_or_else(|| "empty gemini embedding response".to_string())?;
    Ok(arr
        .iter()
        .filter_map(|x| x.as_f64().map(|f| f as f32))
        .collect())
}

/// Stream OpenAI-compatible chat completions SSE, sending each `delta.content`.
pub async fn openai_chat_stream(
    api_key: &str,
    model: &str,
    base_url: &str,
    messages: &[Value],
    max_tokens: Option<u32>,
    tx: tokio::sync::mpsc::Sender<String>,
) -> Result<(), String> {
    let client = http_client_timeout(60)?;
    let body = openai_compat_body(model, messages, max_tokens, false, None, None, true);
    let resp = client
        .post(format!("{base_url}/chat/completions"))
        .bearer_auth(api_key)
        .header("HTTP-Referer", "https://honcho.dev")
        .header("X-Openrouter-Title", "Honcho")
        .json(&body)
        .send()
        .await
        .map_err(|e| e.to_string())?;
    if !resp.status().is_success() {
        return Err(format!("provider status {}", resp.status()));
    }
    let mut stream = resp.bytes_stream();
    let mut buf = Vec::new();
    while let Some(chunk) = stream.next().await {
        let chunk = chunk.map_err(|e| e.to_string())?;
        buf.extend_from_slice(&chunk);
        while let Some(pos) = buf.iter().position(|b| *b == b'\n') {
            let line = String::from_utf8_lossy(&buf[..pos]).trim().to_string();
            buf.drain(..=pos);
            let Some(data) = line.strip_prefix("data:") else {
                continue;
            };
            let data = data.trim();
            if data.is_empty() || data == "[DONE]" {
                continue;
            }
            if let Ok(v) = serde_json::from_str::<Value>(data) {
                if let Some(piece) = v
                    .pointer("/choices/0/delta/content")
                    .and_then(|c| c.as_str())
                {
                    if !piece.is_empty() && tx.send(piece.to_string()).await.is_err() {
                        return Ok(());
                    }
                }
            }
        }
    }
    Ok(())
}

/// Pull system + last user text from OpenAI-style chat messages.
pub fn system_and_user_from_messages(messages: &[Value]) -> (String, String) {
    let system = messages
        .iter()
        .find(|m| m.get("role").and_then(|r| r.as_str()) == Some("system"))
        .and_then(|m| m.get("content").and_then(|c| c.as_str()))
        .unwrap_or("")
        .to_string();
    let user = messages
        .iter()
        .rev()
        .find(|m| m.get("role").and_then(|r| r.as_str()) == Some("user"))
        .and_then(|m| m.get("content").and_then(|c| c.as_str()))
        .unwrap_or("")
        .to_string();
    (system, user)
}

/// Gemini streaming REST URL (`streamGenerateContent` + `alt=sse`).
pub fn gemini_stream_url(base_url: &str, model: &str, api_key: &str) -> String {
    let base = base_url.trim_end_matches('/');
    let model = model.trim_start_matches("models/");
    format!("{base}/models/{model}:streamGenerateContent?alt=sse&key={api_key}")
}

/// `data:` payloads from an SSE byte buffer (fixture-friendly).
pub fn sse_data_payloads(bytes: &[u8]) -> Vec<String> {
    String::from_utf8_lossy(bytes)
        .split('\n')
        .filter_map(|line| {
            let line = line.trim();
            let data = line.strip_prefix("data:")?;
            let data = data.trim();
            if data.is_empty() || data == "[DONE]" {
                None
            } else {
                Some(data.to_string())
            }
        })
        .collect()
}

/// Anthropic SSE: `content_block_delta` / `text_delta` / `delta.text`.
pub fn anthropic_sse_text_delta(data: &str) -> Option<String> {
    let v: Value = serde_json::from_str(data.trim()).ok()?;
    let ty = v.get("type").and_then(|t| t.as_str()).unwrap_or("");
    let dty = v.pointer("/delta/type").and_then(|t| t.as_str()).unwrap_or("");
    if ty != "content_block_delta" && dty != "text_delta" && ty != "text_delta" {
        return None;
    }
    let text = v.pointer("/delta/text").and_then(|t| t.as_str()).unwrap_or("");
    if text.is_empty() {
        None
    } else {
        Some(text.to_string())
    }
}

/// Gemini SSE: `candidates[0].content.parts[].text`.
pub fn gemini_sse_text_deltas(data: &str) -> Vec<String> {
    let Ok(v) = serde_json::from_str::<Value>(data.trim()) else {
        return Vec::new();
    };
    v.pointer("/candidates/0/content/parts")
        .and_then(|p| p.as_array())
        .map(|parts| {
            parts
                .iter()
                .filter_map(|p| p.get("text").and_then(|t| t.as_str()))
                .filter(|t| !t.is_empty())
                .map(|t| t.to_string())
                .collect()
        })
        .unwrap_or_default()
}

/// Collect Anthropic text deltas from raw SSE fixture bytes.
pub fn parse_anthropic_sse_bytes(bytes: &[u8]) -> Vec<String> {
    sse_data_payloads(bytes)
        .into_iter()
        .filter_map(|d| anthropic_sse_text_delta(&d))
        .collect()
}

/// Collect Gemini text deltas from raw SSE fixture bytes.
pub fn parse_gemini_sse_bytes(bytes: &[u8]) -> Vec<String> {
    sse_data_payloads(bytes)
        .into_iter()
        .flat_map(|d| gemini_sse_text_deltas(&d))
        .collect()
}

async fn stream_sse_data_to_tx<F>(
    resp: reqwest::Response,
    tx: tokio::sync::mpsc::Sender<String>,
    mut extract: F,
) -> Result<(), String>
where
    F: FnMut(&str) -> Vec<String>,
{
    if !resp.status().is_success() {
        return Err(format!("provider status {}", resp.status()));
    }
    let mut stream = resp.bytes_stream();
    let mut buf = Vec::new();
    while let Some(chunk) = stream.next().await {
        let chunk = chunk.map_err(|e| e.to_string())?;
        buf.extend_from_slice(&chunk);
        while let Some(pos) = buf.iter().position(|b| *b == b'\n') {
            let line = String::from_utf8_lossy(&buf[..pos]).trim().to_string();
            buf.drain(..=pos);
            let Some(data) = line.strip_prefix("data:") else {
                continue;
            };
            let data = data.trim();
            if data.is_empty() || data == "[DONE]" {
                continue;
            }
            for piece in extract(data) {
                if !piece.is_empty() && tx.send(piece).await.is_err() {
                    return Ok(());
                }
            }
        }
    }
    if !buf.is_empty() {
        let line = String::from_utf8_lossy(&buf).trim().to_string();
        if let Some(data) = line.strip_prefix("data:") {
            let data = data.trim();
            if !data.is_empty() && data != "[DONE]" {
                for piece in extract(data) {
                    if !piece.is_empty() && tx.send(piece).await.is_err() {
                        return Ok(());
                    }
                }
            }
        }
    }
    Ok(())
}

fn apply_openai_tool_calls(messages: &mut Vec<Value>, turn: &ChatCompletion, ctx: &ToolContext) {
    let mut assistant_tools = Vec::new();
    for tc in &turn.tool_calls {
        assistant_tools.push(json!({
            "id": tc.id,
            "type": "function",
            "function": {
                "name": tc.name,
                "arguments": python_json_dumps_str(&tc.arguments_raw),
            }
        }));
    }
    // Python OpenAI backend: `message.content or ""` then history adapter keeps the str.
    messages.push(json!({
        "role": "assistant",
        "content": turn.content,
        "tool_calls": assistant_tools,
    }));
    for tc in &turn.tool_calls {
        let result = execute_tool(ctx, &tc.name, &tc.arguments);
        messages.push(json!({
            "role": "tool",
            "tool_call_id": tc.id,
            "content": result,
        }));
    }
}

/// Python `stream_final_only`: non-stream tool loop, then stream the synthesis.
///
/// Tool turns use `openai_chat` (`stream=false`, tools on). If the model
/// returns tool_calls, they are executed and appended; the next (last) LLM
/// call is `openai_chat_stream` with tools omitted. If the first turn has no
/// tool_calls, that content is ignored and the same messages are streamed
/// (tools omitted). Empty `tools` streams the first completion immediately.
/// Iterations are capped like `openai_tool_loop`.
pub async fn openai_tool_loop_then_stream(
    api_key: &str,
    model: &str,
    base_url: &str,
    mut messages: Vec<Value>,
    tools: &[Value],
    max_tokens: Option<u32>,
    max_iterations: u32,
    ctx: &ToolContext,
    tx: tokio::sync::mpsc::Sender<String>,
    tool_choice: Option<&str>,
) -> Result<(), String> {
    if tools.is_empty() {
        return openai_chat_stream(api_key, model, base_url, &messages, max_tokens, tx).await;
    }
    let iters = max_iterations.max(1);
    for _ in 0..iters {
        let turn = openai_chat(
            api_key,
            model,
            base_url,
            &messages,
            Some(tools),
            max_tokens,
            false,
            45,
            tool_choice,
        )
        .await?;
        if turn.tool_calls.is_empty() {
            // First turn (or later) produced prose: stream that completion.
            return openai_chat_stream(api_key, model, base_url, &messages, max_tokens, tx).await;
        }
        apply_openai_tool_calls(&mut messages, &turn, ctx);
        // Stop before another tool-enabled completion: the next (last) LLM
        // call is streamed without tools so the model writes the synthesis.
        break;
    }
    openai_chat_stream(api_key, model, base_url, &messages, max_tokens, tx).await
}

/// Anthropic Messages SSE (`stream: true`). Mirrors `anthropic_complete` URL/headers.
pub async fn anthropic_chat_stream(
    api_key: &str,
    model: &str,
    base_url: &str,
    system: &str,
    user: &str,
    max_tokens: Option<u32>,
    tx: tokio::sync::mpsc::Sender<String>,
) -> Result<(), String> {
    let client = http_client_timeout(60)?;
    let resp = client
        .post(format!("{base_url}/v1/messages"))
        .header("x-api-key", api_key)
        .header("anthropic-version", "2023-06-01")
        .json(&json!({
            "model": model,
            "max_tokens": max_tokens.unwrap_or(1024),
            "temperature": chat_temperature(),
            "system": system,
            "messages": [{"role": "user", "content": user}],
            "stream": true,
        }))
        .send()
        .await
        .map_err(|e| e.to_string())?;
    stream_sse_data_to_tx(resp, tx, |data| {
        anthropic_sse_text_delta(data).into_iter().collect()
    })
    .await
}

/// Gemini `streamGenerateContent?alt=sse`. Same body as `gemini_complete`.
pub async fn gemini_chat_stream(
    api_key: &str,
    model: &str,
    base_url: &str,
    system: &str,
    user: &str,
    tx: tokio::sync::mpsc::Sender<String>,
) -> Result<(), String> {
    let client = http_client_timeout(60)?;
    let url = gemini_stream_url(base_url, model, api_key);
    let resp = client
        .post(url)
        .json(&json!({
            "system_instruction": {"parts": [{"text": system}]},
            "contents": [{"role": "user", "parts": [{"text": user}]}],
            "generationConfig": {"temperature": chat_temperature()},
        }))
        .send()
        .await
        .map_err(|e| e.to_string())?;
    stream_sse_data_to_tx(resp, tx, gemini_sse_text_deltas).await
}

/// Convert OpenAI `{type:function, function:{name,description,parameters}}`
/// tools to Anthropic `{name, description, input_schema}`.
pub fn openai_tools_to_anthropic(tools: &[Value]) -> Vec<Value> {
    tools
        .iter()
        .filter_map(|t| {
            if t.get("input_schema").is_some() && t.get("name").is_some() {
                return Some(t.clone());
            }
            let f = t.get("function")?;
            let name = f.get("name")?.clone();
            let description = f.get("description").cloned().unwrap_or(json!(""));
            let input_schema = f
                .get("parameters")
                .cloned()
                .unwrap_or_else(|| json!({"type": "object", "properties": {}}));
            Some(json!({
                "name": name,
                "description": description,
                "input_schema": input_schema,
            }))
        })
        .collect()
}

const GEMINI_ALLOWED_SCHEMA_KEYS: &[&str] = &[
    "type", "format", "description", "nullable", "enum", "properties", "required",
    "items", "minItems", "maxItems", "minimum", "maximum", "title",
];

/// Recursively strip JSON-Schema keywords Gemini rejects (Python `gemini.py`).
pub fn gemini_sanitize_schema(schema: &Value) -> Value {
    let Some(obj) = schema.as_object() else {
        return schema.clone();
    };
    let mut cleaned = serde_json::Map::new();
    for (key, value) in obj {
        if !GEMINI_ALLOWED_SCHEMA_KEYS.contains(&key.as_str()) {
            continue;
        }
        if key == "properties" {
            if let Some(props) = value.as_object() {
                let mut out = serde_json::Map::new();
                for (name, sub) in props {
                    out.insert(name.clone(), gemini_sanitize_schema(sub));
                }
                cleaned.insert(key.clone(), Value::Object(out));
            }
        } else if key == "items" {
            cleaned.insert(key.clone(), gemini_sanitize_schema(value));
        } else if key == "required" || key == "enum" {
            cleaned.insert(key.clone(), value.clone());
        } else {
            cleaned.insert(key.clone(), value.clone());
        }
    }
    Value::Object(cleaned)
}

/// OpenAI function tools → Gemini `{function_declarations: [...]}`.
pub fn openai_tools_to_gemini(tools: &[Value]) -> Vec<Value> {
    if tools.first().and_then(|t| t.get("function_declarations")).is_some() {
        return tools.to_vec();
    }
    let decls: Vec<Value> = tools
        .iter()
        .filter_map(|t| {
            if t.get("input_schema").is_some() && t.get("name").is_some() {
                return Some(json!({
                    "name": t.get("name")?.clone(),
                    "description": t.get("description").cloned().unwrap_or(json!("")),
                    "parameters": gemini_sanitize_schema(
                        t.get("input_schema").unwrap_or(&json!({"type": "object"}))
                    ),
                }));
            }
            let f = t.get("function")?;
            Some(json!({
                "name": f.get("name")?.clone(),
                "description": f.get("description").cloned().unwrap_or(json!("")),
                "parameters": gemini_sanitize_schema(
                    f.get("parameters").unwrap_or(&json!({"type": "object"}))
                ),
            }))
        })
        .collect();
    vec![json!({"function_declarations": decls})]
}

fn openai_to_anthropic_messages(messages: &[Value]) -> (String, Vec<Value>) {
    let (system, _) = system_and_user_from_messages(messages);
    let rest: Vec<Value> = messages
        .iter()
        .filter(|m| m.get("role").and_then(|r| r.as_str()) != Some("system"))
        .cloned()
        .collect();
    (system, rest)
}

fn openai_to_gemini_contents(messages: &[Value]) -> (String, Vec<Value>) {
    let (system, _) = system_and_user_from_messages(messages);
    let mut contents = Vec::new();
    for m in messages {
        let role = m.get("role").and_then(|r| r.as_str()).unwrap_or("user");
        if role == "system" {
            continue;
        }
        if m.get("parts").is_some() {
            let mut copy = m.clone();
            if role == "assistant" {
                copy["role"] = json!("model");
            }
            contents.push(copy);
            continue;
        }
        let gemini_role = if role == "assistant" { "model" } else { "user" };
        if let Some(text) = m.get("content").and_then(|c| c.as_str()) {
            contents.push(json!({"role": gemini_role, "parts": [{"text": text}]}));
        }
    }
    (system, contents)
}

fn parse_anthropic_turn(v: &Value) -> ChatCompletion {
    let mut content = String::new();
    let mut tool_calls = Vec::new();
    if let Some(arr) = v.get("content").and_then(|c| c.as_array()) {
        for block in arr {
            let ty = block.get("type").and_then(|t| t.as_str()).unwrap_or("");
            if ty == "text" {
                if let Some(t) = block.get("text").and_then(|t| t.as_str()) {
                    content.push_str(t);
                }
            } else if ty == "tool_use" {
                let id = block.get("id").and_then(|x| x.as_str()).unwrap_or("").to_string();
                let name = block.get("name").and_then(|x| x.as_str()).unwrap_or("").to_string();
                let arguments = block.get("input").cloned().unwrap_or_else(|| json!({}));
                if !name.is_empty() {
                    tool_calls.push(ToolCall::new(id, name, arguments));
                }
            }
        }
    }
    ChatCompletion { content, tool_calls }
}

fn parse_gemini_turn(v: &Value) -> ChatCompletion {
    let mut content = String::new();
    let mut tool_calls = Vec::new();
    let parts = v
        .pointer("/candidates/0/content/parts")
        .and_then(|p| p.as_array())
        .cloned()
        .unwrap_or_default();
    for part in parts {
        if let Some(t) = part.get("text").and_then(|t| t.as_str()) {
            if !t.is_empty() {
                content.push_str(t);
            }
        }
        let fc = part
            .get("functionCall")
            .or_else(|| part.get("function_call"));
        if let Some(fc) = fc {
            let name = fc.get("name").and_then(|n| n.as_str()).unwrap_or("").to_string();
            let arguments = fc
                .get("args")
                .or_else(|| fc.get("arguments"))
                .cloned()
                .unwrap_or_else(|| json!({}));
            if !name.is_empty() {
                let id = format!("call_{name}_{}", tool_calls.len());
                tool_calls.push(ToolCall::new(id, name, arguments));
            }
        }
    }
    ChatCompletion { content, tool_calls }
}

async fn anthropic_chat(
    api_key: &str,
    model: &str,
    base_url: &str,
    system: &str,
    messages: &[Value],
    tools: Option<&[Value]>,
    max_tokens: Option<u32>,
    timeout_secs: u64,
    tool_choice: Option<&str>,
) -> Result<ChatCompletion, String> {
    let client = http_client_timeout(timeout_secs)?;
    let mut body = json!({
        "model": model,
        "max_tokens": max_tokens.unwrap_or(1024),
        "temperature": chat_temperature(),
        "system": system,
        "messages": messages,
    });
    if let Some(tools) = tools {
        if !tools.is_empty() {
            body["tools"] = json!(tools);
            // Python `_build_params` inserts tool_choice only when the caller
            // passed one (dialectic "auto"). Dream specialists pass None and
            // omit the field even though tools are present.
            if let Some(choice) = tool_choice {
                body["tool_choice"] = json!(choice);
            }
        }
    }
    let resp = client
        .post(format!("{base_url}/v1/messages"))
        .header("x-api-key", api_key)
        .header("anthropic-version", "2023-06-01")
        .json(&body)
        .send()
        .await
        .map_err(|e| e.to_string())?;
    if !resp.status().is_success() {
        let status = resp.status();
        let text = resp.text().await.unwrap_or_default();
        let snippet: String = text.chars().take(240).collect();
        return Err(format!("provider status {status}: {snippet}"));
    }
    let v: Value = resp.json().await.map_err(|e| e.to_string())?;
    let turn = parse_anthropic_turn(&v);
    // Empty content with no tool_calls is returned to the tool loop so Python's
    // empty-response retry can nudge once; the loop errors if still empty.
    Ok(turn)
}

fn gemini_generate_url(base_url: &str, model: &str, api_key: &str) -> String {
    let base = base_url.trim_end_matches('/');
    let model = model.trim_start_matches("models/");
    format!("{base}/models/{model}:generateContent?key={api_key}")
}

async fn gemini_chat(
    api_key: &str,
    model: &str,
    base_url: &str,
    system: &str,
    contents: &[Value],
    tools: Option<&[Value]>,
    timeout_secs: u64,
    tool_choice: Option<&str>,
) -> Result<ChatCompletion, String> {
    let client = http_client_timeout(timeout_secs)?;
    let mut body = json!({
        "system_instruction": {"parts": [{"text": system}]},
        "contents": contents,
        "generationConfig": {"temperature": chat_temperature()},
    });
    if let Some(tools) = tools {
        if !tools.is_empty() {
            body["tools"] = json!(tools);
            // Python `_build_params` inserts tool_choice only when the caller
            // passed one (dialectic "auto"). Dream specialists pass None and
            // omit the field even though tools are present.
            if let Some(choice) = tool_choice {
                body["tool_choice"] = json!(choice);
            }
        }
    }
    let url = gemini_generate_url(base_url, model, api_key);
    let resp = client
        .post(url)
        .json(&body)
        .send()
        .await
        .map_err(|e| e.to_string())?;
    if !resp.status().is_success() {
        let status = resp.status();
        let text = resp.text().await.unwrap_or_default();
        let snippet: String = text.chars().take(240).collect();
        return Err(format!("provider status {status}: {snippet}"));
    }
    let v: Value = resp.json().await.map_err(|e| e.to_string())?;
    let turn = parse_gemini_turn(&v);
    // Empty content with no tool_calls is returned to the tool loop so Python's
    // empty-response retry can nudge once; the loop errors if still empty.
    Ok(turn)
}

fn apply_anthropic_tool_calls(messages: &mut Vec<Value>, turn: &ChatCompletion, ctx: &ToolContext) {
    let mut blocks = Vec::new();
    if !turn.content.is_empty() {
        blocks.push(json!({"type": "text", "text": turn.content}));
    }
    for tc in &turn.tool_calls {
        blocks.push(json!({
            "type": "tool_use",
            "id": tc.id,
            "name": tc.name,
            "input": tc.arguments,
        }));
    }
    messages.push(json!({"role": "assistant", "content": blocks}));
    let mut results = Vec::new();
    for tc in &turn.tool_calls {
        let result = execute_tool(ctx, &tc.name, &tc.arguments);
        results.push(json!({
            "type": "tool_result",
            "tool_use_id": tc.id,
            "content": result,
        }));
    }
    messages.push(json!({"role": "user", "content": results}));
}

fn apply_gemini_tool_calls(contents: &mut Vec<Value>, turn: &ChatCompletion, ctx: &ToolContext) {
    let mut model_parts = Vec::new();
    if !turn.content.is_empty() {
        model_parts.push(json!({"text": turn.content}));
    }
    for tc in &turn.tool_calls {
        model_parts.push(json!({
            "functionCall": {
                "name": tc.name,
                "args": tc.arguments,
            }
        }));
    }
    contents.push(json!({"role": "model", "parts": model_parts}));
    let mut user_parts = Vec::new();
    for tc in &turn.tool_calls {
        let result = execute_tool(ctx, &tc.name, &tc.arguments);
        user_parts.push(json!({
            "functionResponse": {
                "name": tc.name,
                "response": {"result": result},
            }
        }));
    }
    contents.push(json!({"role": "user", "parts": user_parts}));
}

/// Anthropic Messages tool loop (Python dialectic tools on that transport).
/// Matches Python `execute_tool_loop`: empty-response retry + max-iter synthesis.
pub async fn anthropic_tool_loop(
    api_key: &str,
    model: &str,
    base_url: &str,
    messages: Vec<Value>,
    tools: &[Value],
    max_tokens: Option<u32>,
    max_iterations: u32,
    ctx: &ToolContext,
    tool_choice: Option<&str>,
) -> Result<String, String> {
    let (system, mut anth_messages) = openai_to_anthropic_messages(&messages);
    let anth_tools = openai_tools_to_anthropic(tools);
    let mut last = String::new();
    let iters = max_iterations.max(1);
    let mut empty_response_retries = 0u32;
    let mut i = 0u32;
    while i < iters {
        let turn = anthropic_chat(
            api_key,
            model,
            base_url,
            &system,
            &anth_messages,
            if anth_tools.is_empty() { None } else { Some(&anth_tools) },
            max_tokens,
            45,
            tool_choice,
        )
        .await?;
        if turn.tool_calls.is_empty() {
            if !turn.content.trim().is_empty() {
                return Ok(turn.content);
            }
            if empty_response_retries < 1 && i < iters - 1 {
                empty_response_retries += 1;
                anth_messages.push(json!({
                    "role": "user",
                    "content": TOOL_LOOP_EMPTY_RETRY_PROMPT,
                }));
                i += 1;
                continue;
            }
            if !last.is_empty() {
                return Ok(last);
            }
            return Err("empty provider response".into());
        }
        apply_anthropic_tool_calls(&mut anth_messages, &turn, ctx);
        last = turn.content;
        i += 1;
    }
    anth_messages.push(json!({
        "role": "user",
        "content": TOOL_LOOP_SYNTHESIS_PROMPT,
    }));
    let turn = anthropic_chat(
        api_key,
        model,
        base_url,
        &system,
        &anth_messages,
        None,
        max_tokens,
        45,
        None,
    )
    .await?;
    Ok(tool_loop_finish(turn.content, last))
}

/// Gemini generateContent tool loop (Python dialectic tools on that transport).
/// Matches Python `execute_tool_loop`: empty-response retry + max-iter synthesis.
pub async fn gemini_tool_loop(
    api_key: &str,
    model: &str,
    base_url: &str,
    messages: Vec<Value>,
    tools: &[Value],
    _max_tokens: Option<u32>,
    max_iterations: u32,
    ctx: &ToolContext,
    tool_choice: Option<&str>,
) -> Result<String, String> {
    let (system, mut contents) = openai_to_gemini_contents(&messages);
    let gemini_tools = openai_tools_to_gemini(tools);
    let mut last = String::new();
    let iters = max_iterations.max(1);
    let mut empty_response_retries = 0u32;
    let mut i = 0u32;
    while i < iters {
        let turn = gemini_chat(
            api_key,
            model,
            base_url,
            &system,
            &contents,
            if gemini_tools.is_empty() { None } else { Some(&gemini_tools) },
            45,
            tool_choice,
        )
        .await?;
        if turn.tool_calls.is_empty() {
            if !turn.content.trim().is_empty() {
                return Ok(turn.content);
            }
            if empty_response_retries < 1 && i < iters - 1 {
                empty_response_retries += 1;
                contents.push(json!({
                    "role": "user",
                    "parts": [{"text": TOOL_LOOP_EMPTY_RETRY_PROMPT}],
                }));
                i += 1;
                continue;
            }
            if !last.is_empty() {
                return Ok(last);
            }
            return Err("empty provider response".into());
        }
        apply_gemini_tool_calls(&mut contents, &turn, ctx);
        last = turn.content;
        i += 1;
    }
    contents.push(json!({
        "role": "user",
        "parts": [{"text": TOOL_LOOP_SYNTHESIS_PROMPT}],
    }));
    let turn = gemini_chat(
        api_key,
        model,
        base_url,
        &system,
        &contents,
        None,
        45,
        None,
    )
    .await?;
    Ok(tool_loop_finish(turn.content, last))
}

async fn anthropic_messages_stream(
    api_key: &str,
    model: &str,
    base_url: &str,
    system: &str,
    messages: &[Value],
    max_tokens: Option<u32>,
    tx: tokio::sync::mpsc::Sender<String>,
) -> Result<(), String> {
    let client = http_client_timeout(60)?;
    let resp = client
        .post(format!("{base_url}/v1/messages"))
        .header("x-api-key", api_key)
        .header("anthropic-version", "2023-06-01")
        .json(&json!({
            "model": model,
            "max_tokens": max_tokens.unwrap_or(1024),
            "temperature": chat_temperature(),
            "system": system,
            "messages": messages,
            "stream": true,
        }))
        .send()
        .await
        .map_err(|e| e.to_string())?;
    stream_sse_data_to_tx(resp, tx, |data| {
        anthropic_sse_text_delta(data).into_iter().collect()
    })
    .await
}

async fn gemini_contents_stream(
    api_key: &str,
    model: &str,
    base_url: &str,
    system: &str,
    contents: &[Value],
    tx: tokio::sync::mpsc::Sender<String>,
) -> Result<(), String> {
    let client = http_client_timeout(60)?;
    let url = gemini_stream_url(base_url, model, api_key);
    let resp = client
        .post(url)
        .json(&json!({
            "system_instruction": {"parts": [{"text": system}]},
            "contents": contents,
            "generationConfig": {"temperature": chat_temperature()},
        }))
        .send()
        .await
        .map_err(|e| e.to_string())?;
    stream_sse_data_to_tx(resp, tx, gemini_sse_text_deltas).await
}

/// Non-stream Anthropic tool turns, then stream the synthesis (no tools).
pub async fn anthropic_tool_loop_then_stream(
    api_key: &str,
    model: &str,
    base_url: &str,
    messages: Vec<Value>,
    tools: &[Value],
    max_tokens: Option<u32>,
    max_iterations: u32,
    ctx: &ToolContext,
    tx: tokio::sync::mpsc::Sender<String>,
    tool_choice: Option<&str>,
) -> Result<(), String> {
    let (system, user) = system_and_user_from_messages(&messages);
    if tools.is_empty() {
        return anthropic_chat_stream(api_key, model, base_url, &system, &user, max_tokens, tx).await;
    }
    let (system, mut anth_messages) = openai_to_anthropic_messages(&messages);
    let anth_tools = openai_tools_to_anthropic(tools);
    let iters = max_iterations.max(1);
    for _ in 0..iters {
        let turn = anthropic_chat(
            api_key,
            model,
            base_url,
            &system,
            &anth_messages,
            Some(&anth_tools),
            max_tokens,
            45,
            tool_choice,
        )
        .await?;
        if turn.tool_calls.is_empty() {
            return anthropic_messages_stream(
                api_key, model, base_url, &system, &anth_messages, max_tokens, tx,
            )
            .await;
        }
        apply_anthropic_tool_calls(&mut anth_messages, &turn, ctx);
        break;
    }
    anthropic_messages_stream(api_key, model, base_url, &system, &anth_messages, max_tokens, tx).await
}

/// Non-stream Gemini tool turns, then stream the synthesis (no tools).
pub async fn gemini_tool_loop_then_stream(
    api_key: &str,
    model: &str,
    base_url: &str,
    messages: Vec<Value>,
    tools: &[Value],
    _max_tokens: Option<u32>,
    max_iterations: u32,
    ctx: &ToolContext,
    tx: tokio::sync::mpsc::Sender<String>,
    tool_choice: Option<&str>,
) -> Result<(), String> {
    let (system, user) = system_and_user_from_messages(&messages);
    if tools.is_empty() {
        return gemini_chat_stream(api_key, model, base_url, &system, &user, tx).await;
    }
    let (system, mut contents) = openai_to_gemini_contents(&messages);
    let gemini_tools = openai_tools_to_gemini(tools);
    let iters = max_iterations.max(1);
    for _ in 0..iters {
        let turn = gemini_chat(
            api_key,
            model,
            base_url,
            &system,
            &contents,
            Some(&gemini_tools),
            45,
            tool_choice,
        )
        .await?;
        if turn.tool_calls.is_empty() {
            return gemini_contents_stream(api_key, model, base_url, &system, &contents, tx).await;
        }
        apply_gemini_tool_calls(&mut contents, &turn, ctx);
        break;
    }
    gemini_contents_stream(api_key, model, base_url, &system, &contents, tx).await
}


/// Python `honcho_llm_call` tool loop (OpenAI-compatible, including OpenRouter).
pub async fn complete_tool_loop(
    provider: &ChatProvider,
    messages: Vec<Value>,
    tools: &[Value],
    max_tokens: Option<u32>,
    max_iterations: u32,
    ctx: &ToolContext,
    tool_choice: Option<&str>,
) -> Result<String, String> {
    match provider {
        ChatProvider::OpenAi { api_key, model, base_url } => {
            openai_tool_loop(api_key, model, base_url, messages, tools, max_tokens, max_iterations, ctx, tool_choice).await
        }
        ChatProvider::Anthropic { api_key, model, base_url } => {
            anthropic_tool_loop(api_key, model, base_url, messages, tools, max_tokens, max_iterations, ctx, tool_choice).await
        }
        ChatProvider::Gemini { api_key, model, base_url } => {
            gemini_tool_loop(api_key, model, base_url, messages, tools, max_tokens, max_iterations, ctx, tool_choice).await
        }
    }
}


/// Python `src/llm/tool_loop.py` max-iteration `_final_call` user prompt.
const TOOL_LOOP_SYNTHESIS_PROMPT: &str = "You have reached the maximum number of tool calls. Based on all the information you have gathered, provide your final response now. Do not attempt to call any more tools.";

/// Python `src/llm/tool_loop.py` empty-response retry user prompt.
const TOOL_LOOP_EMPTY_RETRY_PROMPT: &str = "Your last response was empty. Provide a concise answer to the original query using the available context.";

fn tool_loop_finish(content: String, last: String) -> String {
    if !content.trim().is_empty() {
        content
    } else if !last.trim().is_empty() {
        last
    } else {
        "I don't have any information about that in my memory.".into()
    }
}

async fn openai_tool_loop(
    api_key: &str,
    model: &str,
    base_url: &str,
    mut messages: Vec<Value>,
    tools: &[Value],
    max_tokens: Option<u32>,
    max_iterations: u32,
    ctx: &ToolContext,
    tool_choice: Option<&str>,
) -> Result<String, String> {
    let mut last = String::new();
    let iters = max_iterations.max(1);
    let mut empty_response_retries = 0u32;
    let mut i = 0u32;
    while i < iters {
        let turn = openai_chat(
            api_key,
            model,
            base_url,
            &messages,
            Some(tools),
            max_tokens,
            false,
            45,
            tool_choice,
        )
        .await?;
        if turn.tool_calls.is_empty() {
            if !turn.content.trim().is_empty() {
                return Ok(turn.content);
            }
            if empty_response_retries < 1 && i < iters - 1 {
                empty_response_retries += 1;
                messages.push(json!({
                    "role": "user",
                    "content": TOOL_LOOP_EMPTY_RETRY_PROMPT,
                }));
                i += 1;
                continue;
            }
            if !last.is_empty() {
                return Ok(last);
            }
            return Err("empty provider response".into());
        }
        apply_openai_tool_calls(&mut messages, &turn, ctx);
        last = turn.content;
        i += 1;
    }
    // Python `_final_call`: one more LLM call with tools=None after the cap.
    messages.push(json!({
        "role": "user",
        "content": TOOL_LOOP_SYNTHESIS_PROMPT,
    }));
    let turn = openai_chat(
        api_key,
        model,
        base_url,
        &messages,
        None,
        max_tokens,
        false,
        45,
        None,
    )
    .await?;
    Ok(tool_loop_finish(turn.content, last))
}

/// Python `process_representation_tasks_batch` user prompt: `minimal_deriver_prompt` only.
/// Schema text is structured-output metadata, never concatenated into the body.
pub fn representation_user_prompt(observed: &str, messages: &[Message]) -> String {
    let formatted = prompts::format_messages(messages);
    prompts::deriver::minimal_deriver_prompt(observed, &formatted, None)
}

pub async fn llm_represent(
    provider: &ChatProvider,
    observer: &str,
    observed: &str,
    session_id: Option<&str>,
    messages: &[Message],
    _existing: &[Conclusion],
) -> Result<DeriverOutput, String> {
    let prompt = representation_user_prompt(observed, messages);
    // Schema lives in SYSTEM (OpenAI json_object) or last-message append (Anthropic).
    // User stays `minimal_deriver_prompt` only — never concatenate the schema onto it.
    let schema_sys = prompts::json_object_instruction();
    let raw = match provider {
        ChatProvider::OpenAi { api_key, model, base_url } => {
            // Stock Python: 1 user message, no system, parse() json_schema + stream:false.
            // Overlay json_object: schema in SYSTEM, 2 messages, response_format json_object.
            let body = if structured_output_json_object() {
                let msgs = vec![
                    json!({"role": "system", "content": schema_sys.as_str()}),
                    json!({"role": "user", "content": prompt}),
                ];
                openai_compat_body(model, &msgs, Some(2500), true, None, None, false)
            } else {
                let msgs = vec![json!({"role": "user", "content": prompt})];
                openai_parse_compat_body(model, &msgs, Some(2500))
            };
            let turn = openai_chat_send(api_key, base_url, &body, 30).await?;
            turn.content
        }
        ChatProvider::Anthropic { .. } => {
            // Python Anthropic `_append_text_to_last_message(schema_instruction(...))`.
            let user = format!("{}{}", prompt, prompts::prompt_representation_schema_instruction());
            complete(provider, "", &user, Some(2500)).await?
        }
        _ => complete(provider, &schema_sys, &prompt, Some(2500)).await?,
    };
    parse_prompt_representation_with_messages(&raw, observer, observed, session_id, messages)
        .ok_or_else(|| "unparseable deriver JSON".into())
}

pub async fn llm_summarize(provider: &ChatProvider, messages: &[Message]) -> Result<String, String> {
    let formatted = prompts::format_messages(messages);
    let prompt = prompts::summary::short_summary_prompt(&formatted, 250, "");
    let s = complete(provider, "Return only the summary without any explanation or meta-commentary.", &prompt, Some(1000)).await?;
    let s = s.trim().to_string();
    if s.is_empty() {
        Err("empty summary".into())
    } else {
        Ok(s)
    }
}

pub async fn llm_summarize_long(provider: &ChatProvider, messages: &[Message]) -> Result<String, String> {
    let formatted = prompts::format_messages(messages);
    let prompt = prompts::summary::long_summary_prompt(&formatted, 800, "");
    let s = complete(provider, "Return only the summary without any explanation or meta-commentary.", &prompt, Some(4000)).await?;
    let s = s.trim().to_string();
    if s.is_empty() {
        Err("empty summary".into())
    } else {
        Ok(s)
    }
}

pub async fn llm_peer_card(
    provider: &ChatProvider,
    observed: &str,
    observations: &str,
    current_card: &[String],
) -> Result<Vec<String>, String> {
    let prompt = prompts::peer_card::peer_card_generation_prompt(observed, observations, current_card);
    let raw = match provider {
        ChatProvider::OpenAi { api_key, model, base_url } => {
            // json_object requires the word "json" in messages.
            let msgs = vec![
                json!({"role": "system", "content": "Reply with JSON only."}),
                json!({"role": "user", "content": prompt}),
            ];
            openai_chat(api_key, model, base_url, &msgs, None, Some(512), true, 30, None)
                .await?
                .content
        }
        _ => complete(provider, "Reply with JSON only.", &prompt, Some(512)).await?,
    };
    if let Some(blob) = extract_json_object(&raw) {
        if let Ok(v) = serde_json::from_str::<Value>(blob) {
            let lines = json_string_list(v.get("peer_card"));
            let parsed = prompts::peer_card::parse_peer_card_lines(&lines.join("\n"));
            return Ok(parsed);
        }
    }
    Ok(prompts::peer_card::parse_peer_card_lines(&raw))
}

fn json_string_list(v: Option<&Value>) -> Vec<String> {
    match v {
        Some(Value::Array(arr)) => arr
            .iter()
            .filter_map(|x| {
                if let Some(s) = x.as_str() {
                    Some(s.trim().to_string())
                } else {
                    x.get("content").and_then(|c| c.as_str()).map(|s| s.trim().to_string())
                }
            })
            .filter(|s| !s.is_empty())
            .collect(),
        Some(Value::String(s)) => s
            .lines()
            .map(|l| l.trim().trim_start_matches('-').trim().to_string())
            .filter(|s| !s.is_empty())
            .collect(),
        _ => Vec::new(),
    }
}

fn extract_json_object(raw: &str) -> Option<&str> {
    let s = raw.trim();
    let start = s.find('{')?;
    let end = s.rfind('}')?;
    if end > start {
        Some(&s[start..=end])
    } else {
        None
    }
}

fn is_example_echo(s: &str) -> bool {
    let l = s.trim().to_lowercase();
    l.contains("the user is 25 years old")
        || l.contains("the user has a dog named rover")
        || l == "the explicit observation"
        || l.contains("fabricated illustrations")
}

/// True when `peer` is the grammatical subject of a deriver conclusion.
/// Matches `"{peer} drinks…"`, `"{peer}'s dog…"`, and `"the {peer} …"`.
fn peer_is_subject(content: &str, peer: &str) -> bool {
    let peer = peer.trim();
    if peer.is_empty() {
        return false;
    }
    let cl = content.trim().to_lowercase();
    let pl = peer.to_lowercase();
    let rest_ok = |rest: &str| {
        rest.is_empty() || rest.starts_with(|ch: char| !ch.is_ascii_alphanumeric())
    };
    if cl.starts_with(&pl) && rest_ok(&cl[pl.len()..]) {
        return true;
    }
    let prefixed = format!("the {pl}");
    cl.starts_with(&prefixed) && rest_ok(&cl[prefixed.len()..])
}

fn is_first_person_claim(content: &str) -> bool {
    let l = content.trim().to_lowercase();
    l.starts_with("i ")
        || l.starts_with("i'")
        || l.starts_with("i’m")
        || l.starts_with("i've")
        || l.starts_with("im ")
}

fn strip_leading_subject(content: &str, peer: &str) -> String {
    let c = content.trim();
    let cl = c.to_lowercase();
    let pl = peer.trim().to_lowercase();
    for prefix in [pl.clone(), format!("the {pl}")] {
        if cl.starts_with(&prefix) {
            let rest = c.get(prefix.len()..).unwrap_or("").trim_start_matches(|ch: char| !ch.is_alphanumeric());
            if !rest.is_empty() {
                return rest.to_string();
            }
        }
    }
    c.to_string()
}

/// True when the observed peer is the subject and the fact is awareness /
/// acknowledgement of others (Python keeps these; they mention other peers
/// as context, not as the grammatical subject).
fn is_awareness_observation(content: &str, observed: &str) -> bool {
    if !peer_is_subject(content, observed) {
        return false;
    }
    let pred = strip_leading_subject(content, observed).to_lowercase();
    const MARKERS: &[&str] = &[
        "is aware",
        "is interested",
        "good taste",
        "are aware",
        "was aware",
        "recognizes",
        "recognises",
        "recognized",
        "recognised",
        "knows ",
        "knew ",
        "acknowledges",
        "acknowledged",
        "noted ",
        "notes ",
        "heard ",
        "learned ",
        "learnt ",
        "understands",
        "understood",
        "remembers",
        "remembered",
        "thinks ",
        "thought ",
        "asked ",
        "asks ",
        "commented",
        "mentioned",
        "noticed",
        "observes that",
        "observed that",
        "believes ",
        "is conscious",
        "realized",
        "realised",
    ];
    MARKERS.iter().any(|m| pred.contains(m))
}

fn is_stolen_action(content: &str, observed: &str) -> bool {
    let pred = strip_leading_subject(content, observed).to_lowercase();
    const ACTIONS: &[&str] = &[
        "drink", "drank", "drinking",
        "eat", "ate", "eating",
        "has been", "have been",
        "is drinking", "was drinking",
    ];
    ACTIONS.iter().any(|a| pred.contains(a))
}

fn looks_stolen(content: &str, observed: &str, messages: &[Message]) -> bool {
    if messages.is_empty() {
        return false;
    }
    let pred = strip_leading_subject(content, observed);
    if pred.len() < 8 {
        return false;
    }
    let mut target_all: f64 = 0.0;
    let mut other_all: f64 = 0.0;
    let mut target_fp: f64 = 0.0;
    let mut other_fp: f64 = 0.0;
    for m in messages {
        let score = honcho_core::deriver::term_overlap_score(&pred, &m.content);
        let fp = is_first_person_claim(&m.content);
        if m.peer_id.eq_ignore_ascii_case(observed) {
            target_all = target_all.max(score);
            if fp {
                target_fp = target_fp.max(score);
            }
        } else {
            other_all = other_all.max(score);
            if fp {
                other_fp = other_fp.max(score);
            }
        }
    }
    // Another speaker's first-person claim is a better source than anything the target said.
    if other_fp >= 1.0 && other_fp > target_fp + 0.35 && other_fp >= target_all {
        return true;
    }
    // Distinctively closer to someone else's turn than the target's.
    if other_all >= 1.0 && other_all > target_all + 0.6 {
        return true;
    }
    false
}

#[allow(dead_code)] // keep_explicit_conclusion no longer calls this; live gpt-4o-mini omits subject prefix
fn grounded_in_target(content: &str, observed: &str, messages: &[Message]) -> bool {
    let mut target: f64 = 0.0;
    let mut other: f64 = 0.0;
    for m in messages {
        let s = honcho_core::deriver::term_overlap_score(content, &m.content);
        if m.peer_id.eq_ignore_ascii_case(observed) {
            target = target.max(s);
        } else {
            other = other.max(s);
        }
    }
    target > 0.0 && target + 0.15 >= other
}

/// Python `minimal_deriver_prompt` jobs are per observed peer.
/// After `explicit[]` comes back, drop conclusions whose subject is another
/// session speaker, and drop facts stolen from another speaker's first-person
/// claims. Attribution to non-peer entities (Priya, …) is kept when it is
/// grounded in the target's own messages ("using others as context").
pub fn filter_explicit_for_target(
    conclusions: Vec<String>,
    observed: &str,
    messages: &[Message],
) -> Vec<String> {
    let mut speakers: std::collections::BTreeSet<String> =
        messages.iter().map(|m| m.peer_id.clone()).collect();
    speakers.insert(observed.to_string());
    let speakers: Vec<String> = speakers.into_iter().collect();
    conclusions
        .into_iter()
        .filter(|c| keep_explicit_conclusion(c, observed, &speakers, messages))
        .collect()
}

fn keep_explicit_conclusion(
    content: &str,
    observed: &str,
    speakers: &[String],
    messages: &[Message],
) -> bool {
    for peer in speakers {
        if !peer.eq_ignore_ascii_case(observed) && peer_is_subject(content, peer) {
            return false;
        }
    }
    if peer_is_subject(content, observed) {
        // Keep tutor-subject awareness even if Priya/alice appear as context.
        if is_awareness_observation(content, observed) {
            return true;
        }
        // Drop only stolen first-person *actions* ("tutor has been drinking oat milk").
        // Do not drop overlap with another speaker's story ("Priya recommended…").
        if looks_stolen(content, observed, messages) && is_stolen_action(content, observed) {
            return false;
        }
        return true;
    }
    // No session speaker is the grammatical subject. Python keeps these on the
    // target job (the prompt says they are about the observee). Live gpt-4o-mini
    // often omits the "tutor …" prefix; grounded_in_target emptied tutor memory.
    true
}

fn representation_from_explicit(
    conclusions: &[String],
    observer: &str,
    observed: &str,
    session_id: Option<&str>,
    created_at: chrono::DateTime<chrono::Utc>,
) -> String {
    let items: Vec<(String, chrono::DateTime<chrono::Utc>)> =
        conclusions.iter().cloned().map(|c| (c, created_at)).collect();
    let mut representation = prompts::format_explicit_observations(&items);
    if representation.trim().is_empty() {
        let scope = session_id.unwrap_or("global");
        representation = format!(
            "EXPLICIT:\nObserver: {observer}\nObserved: {observed}\nScope: {scope}\n"
        );
        for c in conclusions {
            representation.push_str(&format!("- {c}\n"));
        }
    }
    representation
}

/// Parse Python `PromptRepresentation`: `{ "explicit": [ { "content": "..." } ] }`.
pub fn parse_prompt_representation(
    raw: &str,
    observer: &str,
    observed: &str,
    session_id: Option<&str>,
) -> Option<DeriverOutput> {
    parse_prompt_representation_with_messages(raw, observer, observed, session_id, &[])
}

/// Parse Python `PromptRepresentation` JSON. `messages` is unused on the
/// production path (Python stores `explicit[]` as-is).
pub fn parse_prompt_representation_with_messages(
    raw: &str,
    observer: &str,
    observed: &str,
    session_id: Option<&str>,
    messages: &[Message],
) -> Option<DeriverOutput> {
    let blob = extract_json_object(raw)?;
    let v: Value = serde_json::from_str(blob).ok()?;
    let mut conclusions = json_string_list(v.get("explicit"));
    if conclusions.is_empty() {
        // tolerate a bare string list under other keys only if `explicit` is absent
        if v.get("explicit").is_none() {
            conclusions = json_string_list(v.get("conclusions"));
        }
    }
    conclusions.retain(|s| !is_example_echo(s));
    // Python has NO post-filter on PromptRepresentation.explicit[]. Keep the
    // helper for unit tests, but do not run it on the live parse/deriver path.
    let _ = (observed, messages);
    // Empty `explicit` is a valid Python PromptRepresentation (no new facts).
    // Do not treat it as parse failure — that used to dump extractive leftovers.
    let created_at = messages
        .iter()
        .map(|m| m.created_at)
        .max()
        .unwrap_or_else(honcho_core::types::now);
    let representation = representation_from_explicit(&conclusions, observer, observed, session_id, created_at);
    Some(DeriverOutput {
        representation,
        conclusions,
        peer_card: Vec::new(),
        summary: None,
    })
}

/// Back-compat alias used by older tests.
pub fn parse_llm_deriver_output(
    raw: &str,
    observer: &str,
    observed: &str,
    session_id: Option<&str>,
) -> Option<DeriverOutput> {
    parse_prompt_representation(raw, observer, observed, session_id)
}

/// Parse + speaker filter used by the live deriver path.
pub fn parse_llm_deriver_output_with_messages(
    raw: &str,
    observer: &str,
    observed: &str,
    session_id: Option<&str>,
    messages: &[Message],
) -> Option<DeriverOutput> {
    parse_prompt_representation_with_messages(raw, observer, observed, session_id, messages)
}

/// Run an async LLM call from the sync deriver worker without deadlocking a
/// current-thread test runtime. Uses a dedicated OS thread + 20s HTTP timeout.
pub fn block_on<F, T>(fut: F) -> T
where
    F: std::future::Future<Output = T> + Send + 'static,
    T: Send + 'static,
{
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .expect("llm runtime");
        let _ = tx.send(rt.block_on(fut));
    });
    rx.recv().expect("llm thread")
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    static ENV_LOCK: Mutex<()> = Mutex::new(());

    #[test]
    fn effective_temperature_zero_then_retry_bump() {
        assert_eq!(effective_temperature(0.0, 1), 0.0);
        assert_eq!(effective_temperature(0.0, 2), 0.2);
        assert_eq!(effective_temperature(0.0, 3), 0.2);
        assert_eq!(effective_temperature(0.7, 2), 0.7);
        assert_eq!(chat_temperature(), 0.0);
    }

    #[test]
    fn openai_compat_body_matches_python_key_order() {
        std::env::set_var("LLM_SEED", "0");
        let msgs = vec![
            json!({"role": "system", "content": "SYS"}),
            json!({"role": "user", "content": "USER"}),
        ];
        let v = openai_compat_body(
            "openai/gpt-4o-mini",
            &msgs,
            Some(2500),
            true,
            None,
            None,
            false,
        );
        let keys: Vec<&str> = v.as_object().unwrap().keys().map(|s| s.as_str()).collect();
        assert_eq!(
            keys,
            vec!["messages", "model", "max_tokens", "response_format", "seed", "temperature"],
            "OpenAI SDK TypedDict wire order (ident10): {keys:?}"
        );
        let tools = vec![json!({"type": "function", "function": {"name": "x"}})];
        let d = openai_compat_body(
            "openai/gpt-4o-mini",
            &msgs,
            Some(8192),
            false,
            Some(&tools),
            Some("auto"),
            false,
        );
        let dkeys: Vec<&str> = d.as_object().unwrap().keys().map(|s| s.as_str()).collect();
        assert_eq!(
            dkeys,
            vec!["messages", "model", "max_tokens", "seed", "temperature", "tool_choice", "tools"],
            "ident10 dialectic Python wire: {dkeys:?}"
        );
        std::env::remove_var("LLM_SEED");
    }

    #[test]
    fn openai_parse_compat_body_matches_python_parse_key_order() {
        std::env::set_var("LLM_SEED", "0");
        let msgs = vec![json!({"role": "user", "content": "USER"})];
        let v = openai_parse_compat_body("openai/gpt-4o-mini", &msgs, Some(2500));
        let keys: Vec<&str> = v.as_object().unwrap().keys().map(|s| s.as_str()).collect();
        assert_eq!(
            keys,
            vec![
                "messages",
                "model",
                "max_tokens",
                "response_format",
                "seed",
                "stream",
                "temperature"
            ],
            "OpenAI SDK parse() wire order (ident36/38): {keys:?}"
        );
        assert_eq!(v["messages"].as_array().unwrap().len(), 1);
        assert_eq!(v["messages"][0]["role"], "user");
        assert!(
            v["messages"]
                .as_array()
                .unwrap()
                .iter()
                .all(|m| m.get("role").and_then(|r| r.as_str()) != Some("system")),
            "stock parse() has no system message: {}",
            v["messages"]
        );
        let rf = &v["response_format"];
        assert_eq!(rf["type"], "json_schema");
        assert_eq!(rf["json_schema"]["name"], "PromptRepresentation");
        assert_eq!(rf["json_schema"]["strict"], true);
        assert_eq!(rf["json_schema"]["schema"]["title"], "PromptRepresentation");
        assert_eq!(rf["json_schema"]["schema"]["additionalProperties"], false);
        assert_eq!(rf["json_schema"]["schema"]["required"][0], "explicit");
        assert_eq!(v["stream"], false);
        std::env::remove_var("LLM_SEED");
    }

    #[test]
    fn chat_seed_reads_deriver_env() {
        let old = std::env::var("DERIVER_MODEL_CONFIG__SEED").ok();
        std::env::set_var("DERIVER_MODEL_CONFIG__SEED", "0");
        assert_eq!(chat_seed(), Some(0));
        match old {
            Some(v) => std::env::set_var("DERIVER_MODEL_CONFIG__SEED", v),
            None => std::env::remove_var("DERIVER_MODEL_CONFIG__SEED"),
        }
    }

    #[tokio::test]
    async fn openai_chat_posts_temperature_zero() {
        use std::sync::{Arc, Mutex};

        use axum::routing::post;
        use axum::{Json, Router};

        let seen = Arc::new(Mutex::new(Vec::<Value>::new()));
        let seen_h = seen.clone();
        let app = Router::new().route(
            "/chat/completions",
            post(move |Json(body): Json<Value>| {
                let seen = seen_h.clone();
                async move {
                    seen.lock().unwrap().push(body);
                    Json(json!({
                        "choices": [{"message": {"content": "ok"}}]
                    }))
                }
            }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });
        let provider = ChatProvider::OpenAi {
            api_key: "sk-test".into(),
            model: "gpt-4o-mini".into(),
            base_url: format!("http://{addr}"),
        };
        let out = complete(&provider, "sys", "hi", Some(16)).await.expect("complete");
        assert_eq!(out, "ok");
        let reqs = seen.lock().unwrap().clone();
        assert_eq!(reqs.len(), 1, "{reqs:?}");
        assert_eq!(
            reqs[0].get("temperature").and_then(|t| t.as_f64()),
            Some(0.0),
            "openai_chat must send temperature 0.0: {}",
            reqs[0]
        );
    }

    #[test]
    fn prefers_openai_then_anthropic_then_gemini() {
        assert!(select_chat_provider(None, None, None, None, None, None).is_none());
        let p = select_chat_provider(Some("sk-o"), Some("sk-a"), Some("sk-g"), None, None, None).unwrap();
        assert_eq!(p.name(), "openai");
        match &p {
            ChatProvider::OpenAi { model, .. } => {
                if std::env::var("LLM_OPENAI_MODEL")
                    .ok()
                    .map(|s| s.trim().to_string())
                    .filter(|s| !s.is_empty())
                    .is_none()
                {
                    assert_eq!(model, "gpt-5.4-mini", "stock OpenAI fallback must match Python gpt-5.4-mini");
                }
            }
            _ => panic!("expected openai"),
        }
        let p = select_chat_provider(None, Some("sk-a"), Some("sk-g"), None, None, None).unwrap();
        assert_eq!(p.name(), "anthropic");
        match p {
            ChatProvider::Anthropic { model, base_url, .. } => {
                assert_eq!(model, "claude-sonnet-4-20250514");
                assert_eq!(base_url, "https://api.anthropic.com");
            }
            _ => panic!("expected anthropic"),
        }
        let p = select_chat_provider(None, None, Some("sk-g"), None, None, None).unwrap();
        assert_eq!(p.name(), "gemini");
        match p {
            ChatProvider::Gemini { model, .. } => assert_eq!(model, "gemini-2.0-flash"),
            _ => panic!("expected gemini"),
        }
    }

    #[test]
    fn empty_keys_are_ignored() {
        assert!(select_chat_provider(Some("  "), Some(""), Some("\t"), None, None, None).is_none());
        let p = select_chat_provider(Some(""), Some("sk-a"), None, None, Some("http://127.0.0.1:9"), None).unwrap();
        match p {
            ChatProvider::Anthropic { base_url, .. } => assert_eq!(base_url, "http://127.0.0.1:9"),
            _ => panic!("expected anthropic"),
        }
    }

    #[test]
    fn embedding_model_openrouter_vs_openai() {
        assert_eq!(
            resolve_embedding_model(None, None),
            "text-embedding-3-small"
        );
        assert_eq!(
            resolve_embedding_model(None, Some("https://api.openai.com/v1")),
            "text-embedding-3-small"
        );
        assert_eq!(
            resolve_embedding_model(None, Some("https://openrouter.ai/api/v1")),
            "openai/text-embedding-3-small"
        );
        assert_eq!(
            resolve_embedding_model(Some("text-embedding-3-large"), Some("https://openrouter.ai/api/v1")),
            "text-embedding-3-large"
        );
        assert_eq!(
            openai_base_url(Some("https://openrouter.ai/api/v1/")),
            "https://openrouter.ai/api/v1"
        );
    }

    #[test]
    fn parse_deriver_json_strips_fences() {
        let raw = "```json\n{\"explicit\":[{\"content\":\"alice likes oat milk\"}]}\n```";
        let out = parse_llm_deriver_output(raw, "alice", "alice", Some("s")).unwrap();
        assert!(out.representation.contains("EXPLICIT"));
        assert!(out.representation.to_lowercase().contains("oat"));
        assert_eq!(out.conclusions, vec!["alice likes oat milk"]);
        assert!(out.peer_card.is_empty());
    }

    #[test]
    fn parse_deriver_json_rejects_empty() {
        assert!(parse_llm_deriver_output("not json", "a", "a", None).is_none());
        let empty = parse_llm_deriver_output("{\"explicit\":[]}", "a", "a", None).unwrap();
        assert!(empty.conclusions.is_empty());
        assert!(empty.representation.contains("EXPLICIT"));
    }

    #[test]
    fn parse_deriver_json_rejects_schema_echo() {
        let raw = "{\"explicit\":[{\"content\":\"The user is 25 years old\"}]}";
        let echo = parse_llm_deriver_output(raw, "alice", "alice", Some("s")).unwrap();
        assert!(echo.conclusions.is_empty());
        let raw = "{\"explicit\":[{\"content\":\"alice drinks oat milk\"}]}";
        let out = parse_llm_deriver_output(raw, "alice", "alice", Some("s")).unwrap();
        assert!(out.representation.to_lowercase().contains("oat"));
        assert_eq!(out.conclusions, vec!["alice drinks oat milk"]);
    }

    #[test]
    fn parse_deriver_accepts_string_list() {
        let raw = "{\"explicit\":[\"alice drinks oat milk\",\"priya recommended oat milk\"]}";
        let out = parse_llm_deriver_output(raw, "alice", "alice", Some("s")).unwrap();
        assert_eq!(out.conclusions.len(), 2);
        assert!(out.conclusions[1].to_lowercase().contains("priya"));
    }


    #[test]
    fn representation_user_prompt_omits_schema_instruction() {
        let prompt = representation_user_prompt("tutor", &oat_messages());
        assert!(
            prompt.contains("Target peer:\ntutor"),
            "prompt must name the observed id:\n{prompt}"
        );
        assert!(
            !prompt.contains("Facts LITERALLY stated by the user"),
            "schema blob must not be concatenated into the user prompt:\n{prompt}"
        );
        assert!(
            !prompt.contains("\"The user is 25 years old\""),
            "schema example must not be in the user prompt:\n{prompt}"
        );
        let schema = crate::prompts::prompt_representation_schema_instruction();
        assert!(
            !prompt.contains(schema.trim()),
            "prompt_representation_schema_instruction must stay out of the live deriver prompt"
        );
    }

    #[tokio::test]
    async fn llm_represent_prompt_omits_schema_blob() {
        use std::sync::{Arc, Mutex};

        use axum::routing::post;
        use axum::{Json, Router};

        let _guard = ENV_LOCK.lock().unwrap();
        std::env::remove_var("DERIVER_MODEL_CONFIG__STRUCTURED_OUTPUT_MODE");

        let seen = Arc::new(Mutex::new(Vec::<Value>::new()));
        let seen_h = seen.clone();
        let app = Router::new().route(
            "/chat/completions",
            post(move |Json(body): Json<Value>| {
                let seen = seen_h.clone();
                async move {
                    seen.lock().unwrap().push(body);
                    Json(json!({
                        "choices": [{
                            "message": {
                                "content": "{\"explicit\":[{\"content\":\"tutor is aware that Priya recommended oat milk to alice\"}]}"
                            }
                        }]
                    }))
                }
            }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });
        let provider = ChatProvider::OpenAi {
            api_key: "sk-test".into(),
            model: "gpt-4o-mini".into(),
            base_url: format!("http://{addr}"),
        };
        let messages = vec![msg(
            "alice",
            "I've been drinking oat milk in my coffee ever since Priya recommended it last month.",
        )];
        let out = llm_represent(&provider, "unused-observer", "tutor", Some("s"), &messages, &[])
            .await
            .expect("llm_represent");
        assert!(
            out.conclusions.iter().any(|c| c.contains("aware")),
            "{:?}",
            out.conclusions
        );
        let reqs = seen.lock().unwrap().clone();
        assert_eq!(reqs.len(), 1, "{reqs:?}");
        let keys: Vec<&str> = reqs[0]
            .as_object()
            .unwrap()
            .keys()
            .map(|s| s.as_str())
            .collect();
        assert!(
            keys.contains(&"stream"),
            "stock parse() body must include stream: {keys:?}"
        );
        assert_eq!(reqs[0]["stream"], false);
        let messages = reqs[0]["messages"].as_array().cloned().unwrap_or_default();
        assert_eq!(
            messages.len(),
            1,
            "stock parse() is 1 user message, no system: {messages:?}"
        );
        assert_eq!(messages[0]["role"], "user");
        let user_prompt = messages[0]
            .get("content")
            .and_then(|c| c.as_str())
            .unwrap_or("");
        assert!(
            user_prompt.contains("Target peer:\ntutor"),
            "user prompt must name the observed id:\n{user_prompt}"
        );
        assert!(
            !user_prompt.contains("Facts LITERALLY stated by the user"),
            "schema blob must not be concatenated into the user prompt:\n{user_prompt}"
        );
        assert!(
            !user_prompt.contains("\"The user is 25 years old\""),
            "schema example must not be in the user prompt:\n{user_prompt}"
        );
        let rf = &reqs[0]["response_format"];
        assert_eq!(
            rf.get("type").and_then(|v| v.as_str()),
            Some("json_schema"),
            "stock deriver must emit json_schema parse() shape: {}",
            reqs[0]
        );
        assert_eq!(rf["json_schema"]["name"], "PromptRepresentation");
        assert_eq!(rf["json_schema"]["strict"], true);
        assert_eq!(
            reqs[0].get("temperature").and_then(|t| t.as_f64()),
            Some(0.0),
            "deriver openai_chat must send temperature 0.0: {}",
            reqs[0]
        );
    }

    #[tokio::test]
    async fn llm_represent_json_object_mode_injects_system_schema() {
        use std::sync::{Arc, Mutex};

        use axum::routing::post;
        use axum::{Json, Router};

        let _guard = ENV_LOCK.lock().unwrap();
        let old = std::env::var("DERIVER_MODEL_CONFIG__STRUCTURED_OUTPUT_MODE").ok();
        std::env::set_var("DERIVER_MODEL_CONFIG__STRUCTURED_OUTPUT_MODE", "json_object");

        let seen = Arc::new(Mutex::new(Vec::<Value>::new()));
        let seen_h = seen.clone();
        let app = Router::new().route(
            "/chat/completions",
            post(move |Json(body): Json<Value>| {
                let seen = seen_h.clone();
                async move {
                    seen.lock().unwrap().push(body);
                    Json(json!({
                        "choices": [{
                            "message": {
                                "content": "{\"explicit\":[{\"content\":\"tutor is aware that Priya recommended oat milk to alice\"}]}"
                            }
                        }]
                    }))
                }
            }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });
        let provider = ChatProvider::OpenAi {
            api_key: "sk-test".into(),
            model: "gpt-4o-mini".into(),
            base_url: format!("http://{addr}"),
        };
        let messages = vec![msg(
            "alice",
            "I've been drinking oat milk in my coffee ever since Priya recommended it last month.",
        )];
        let _out = llm_represent(&provider, "unused-observer", "tutor", Some("s"), &messages, &[])
            .await
            .expect("llm_represent json_object");
        let reqs = seen.lock().unwrap().clone();
        assert_eq!(reqs.len(), 1, "{reqs:?}");
        let messages = reqs[0]["messages"].as_array().cloned().unwrap_or_default();
        assert_eq!(messages.len(), 2, "json_object path is system+user: {messages:?}");
        assert_eq!(
            reqs[0].get("response_format").and_then(|v| v.get("type")).and_then(|v| v.as_str()),
            Some("json_object"),
        );
        let non_user = messages
            .iter()
            .filter(|m| m.get("role").and_then(|r| r.as_str()) != Some("user"))
            .filter_map(|m| m.get("content").and_then(|c| c.as_str()))
            .collect::<Vec<_>>()
            .join("\n");
        assert!(
            non_user.contains("Facts LITERALLY stated by the user")
                && non_user.contains("explicit"),
            "json_object system must carry PromptRepresentation schema:\n{non_user}"
        );
        match old {
            Some(v) => std::env::set_var("DERIVER_MODEL_CONFIG__STRUCTURED_OUTPUT_MODE", v),
            None => std::env::remove_var("DERIVER_MODEL_CONFIG__STRUCTURED_OUTPUT_MODE"),
        }
    }

    fn msg(peer: &str, content: &str) -> Message {
        Message {
            id: format!("{peer}-1"),
            content: content.into(),
            peer_id: peer.into(),
            session_id: "s".into(),
            metadata: json!({}),
            created_at: honcho_core::types::now(),
            workspace_id: "w".into(),
            token_count: 1,
        }
    }

    fn oat_messages() -> Vec<Message> {
        vec![
            msg(
                "alice",
                "I've been drinking oat milk in my coffee ever since Priya recommended it last month.",
            ),
            msg(
                "tutor",
                "Nice — Priya has good taste. How has the oat milk been treating you?",
            ),
        ]
    }

    const MIXED: &str = r#"{"explicit":[
        {"content":"alice drinks oat milk in her coffee"},
        {"content":"alice started drinking oat milk after Priya recommended it"},
        {"content":"tutor has been drinking oat milk in coffee since July 2026"},
        {"content":"tutor received a recommendation for oat milk from Priya"},
        {"content":"tutor asked alice how the oat milk has been treating her"},
        {"content":"tutor thinks Priya has good taste"},
        {"content":"tutor recognizes Priya's taste in food or beverages."},
        {"content":"tutor is aware that Priya recommended oat milk to alice."},
        {"content":"Priya recommended oat milk"}
    ]}"#;

    #[test]
    fn mixed_subjects_python_keeps_all_explicit() {
        let messages = oat_messages();
        // Python has no post-filter: the live parse path stores every explicit[].
        let alice = parse_prompt_representation_with_messages(MIXED, "alice", "alice", Some("s"), &messages)
            .unwrap();
        assert_eq!(alice.conclusions.len(), 9, "python keeps mixed-speaker explicit[]: {:?}", alice.conclusions);
        let tutor = parse_prompt_representation_with_messages(MIXED, "tutor", "tutor", Some("s"), &messages)
            .unwrap();
        assert_eq!(tutor.conclusions.len(), 9, "python keeps mixed-speaker explicit[]: {:?}", tutor.conclusions);
        assert!(tutor.conclusions.iter().any(|c| c.to_lowercase().contains("alice drinks")));
        assert!(tutor.conclusions.iter().any(|c| c.to_lowercase().contains("aware")));
    }

    #[test]
    fn tutor_awareness_kept_alice_subject_and_first_person_theft_dropped() {
        let messages = oat_messages();
        let kept = filter_explicit_for_target(
            vec![
                "tutor recognizes Priya's taste in food or beverages.".into(),
                "tutor is aware that Priya recommended oat milk to alice.".into(),
                "alice has been drinking oat milk in her coffee since July 2026".into(),
                "tutor has been drinking oat milk".into(),
            ],
            "tutor",
            &messages,
        );
        let lower: Vec<String> = kept.iter().map(|c| c.to_lowercase()).collect();
        assert!(lower.iter().any(|c| c.contains("recognizes") || c.contains("recognises")), "{kept:?}");
        assert!(lower.iter().any(|c| c.contains("aware")), "{kept:?}");
        assert!(
            lower.iter().all(|c| !c.trim().starts_with("alice ")),
            "alice-subject on tutor job dropped: {kept:?}"
        );
        assert!(
            lower.iter().all(|c| !c.contains("tutor has been drinking")),
            "first-person theft dropped: {kept:?}"
        );
    }

    #[test]
    fn no_subject_priya_fact_kept_on_tutor_job() {
        let messages = oat_messages();
        let kept = filter_explicit_for_target(
            vec![
                "Priya has good taste.".into(),
                "Priya recommended oat milk to alice.".into(),
                "alice drinks oat milk in her coffee".into(),
                "tutor has been drinking oat milk".into(),
            ],
            "tutor",
            &messages,
        );
        let lower: Vec<String> = kept.iter().map(|c| c.to_lowercase()).collect();
        assert!(lower.iter().any(|c| c.contains("good taste")), "no-subject taste fact must be kept: {kept:?}");
        assert!(lower.iter().any(|c| c.contains("priya recommended")), "no-subject Priya fact must be kept: {kept:?}");
        assert!(lower.iter().all(|c| !c.starts_with("alice ")), "{kept:?}");
        assert!(lower.iter().all(|c| !c.contains("has been drinking")), "{kept:?}");
    }

    #[test]
    fn filter_explicit_drops_other_peer_subject() {
        let messages = oat_messages();
        let kept = filter_explicit_for_target(
            vec![
                "alice drinks oat milk".into(),
                "tutor has been drinking oat milk".into(),
                "Priya recommended oat milk".into(),
            ],
            "alice",
            &messages,
        );
        let joined = kept.join(" | ").to_lowercase();
        assert!(joined.contains("alice drinks"), "{kept:?}");
        assert!(!joined.contains("tutor has been"), "{kept:?}");
        assert!(joined.contains("priya"), "context about Priya from alice's turn: {kept:?}");
    }
    #[test]
    fn python_json_dumps_str_matches_sdk_spacing() {
        assert_eq!(
            python_json_dumps_str(r#"{"query":"oat milk","limit":10}"#),
            r#"{"query": "oat milk", "limit": 10}"#
        );
        assert_eq!(
            python_json_dumps_str(r#"{"query": "already spaced"}"#),
            r#"{"query": "already spaced"}"#
        );
        assert_eq!(
            python_json_dumps_str(r#"{"observations":[{"content":"July 2026, indicating"}]}"#),
            r#"{"observations": [{"content": "July 2026, indicating"}]}"#
        );
        let v = serde_json::json!({"a": 1});
        assert_eq!(python_json_dumps(&v), r#"{"a": 1}"#);
    }

    #[test]
    fn openai_embed_payload_matches_python_sdk_key_order() {
        let body = openai_embed_payload(
            "openai/text-embedding-3-small",
            &["Priya".to_string()],
        );
        let s = serde_json::to_string(&body).unwrap();
        assert_eq!(
            s,
            r#"{"input":["Priya"],"model":"openai/text-embedding-3-small","encoding_format":"float"}"#
        );
        let keys: Vec<_> = body.as_object().unwrap().keys().cloned().collect();
        assert_eq!(keys, vec!["input", "model", "encoding_format"]);
    }

    #[test]
    fn gemini_embed_url_and_payload_shape() {
        let url = gemini_embed_url(
            "https://generativelanguage.googleapis.com/v1beta",
            "gemini-embedding-001",
            "test-gemini-key",
        );
        assert_eq!(
            url,
            "https://generativelanguage.googleapis.com/v1beta/models/gemini-embedding-001:embedContent?key=test-gemini-key"
        );
        let body = gemini_embed_payload("hello", 1536);
        assert_eq!(body["content"]["parts"][0]["text"], "hello");
        assert_eq!(body["outputDimensionality"], 1536);
        assert!(body.get("temperature").is_none(), "embeddings must not set chat temperature: {body}");
        assert!(body.get("generationConfig").is_none(), "embeddings must not set generationConfig: {body}");
    }

    #[test]
    fn anthropic_sse_parser_extracts_text_deltas() {
        let fixture = concat!(
            "event: message_start\n",
            "data: {\"type\":\"message_start\"}\n\n",
            "event: content_block_delta\n",
            "data: {\"type\":\"content_block_delta\",\"delta\":{\"type\":\"text_delta\",\"text\":\"hello \"}}\n\n",
            "event: content_block_delta\n",
            "data: {\"type\":\"content_block_delta\",\"delta\":{\"type\":\"text_delta\",\"text\":\"world\"}}\n\n",
            "event: content_block_delta\n",
            "data: {\"type\":\"content_block_delta\",\"delta\":{\"type\":\"thinking_delta\",\"thinking\":\"nope\"}}\n\n",
            "data: {\"type\":\"text_delta\",\"delta\":{\"text\":\"!\"}}\n\n",
        );
        let parts = parse_anthropic_sse_bytes(fixture.as_bytes());
        assert_eq!(parts, vec!["hello ", "world", "!"]);
    }

    #[test]
    fn gemini_sse_parser_extracts_part_text() {
        let fixture = concat!(
            "data: {\"candidates\":[{\"content\":{\"parts\":[{\"text\":\"hello \"}]}}]}\n\n",
            "data: {\"candidates\":[{\"content\":{\"parts\":[{\"text\":\"world\"}]}}]}\n\n",
            "data: {\"candidates\":[{\"finishReason\":\"STOP\"}]}\n\n",
        );
        let parts = parse_gemini_sse_bytes(fixture.as_bytes());
        assert_eq!(parts, vec!["hello ", "world"]);
    }

    #[test]
    fn gemini_stream_url_uses_sse_alt() {
        let url = gemini_stream_url(
            "https://generativelanguage.googleapis.com/v1beta/",
            "models/gemini-2.0-flash",
            "test-gemini-key",
        );
        assert_eq!(
            url,
            "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.0-flash:streamGenerateContent?alt=sse&key=test-gemini-key"
        );
    }

    #[test]
    fn system_and_user_from_messages_picks_last_user() {
        let (sys, user) = system_and_user_from_messages(&[
            json!({"role": "system", "content": "sys"}),
            json!({"role": "user", "content": "first"}),
            json!({"role": "assistant", "content": "ok"}),
            json!({"role": "user", "content": "second"}),
        ]);
        assert_eq!(sys, "sys");
        assert_eq!(user, "second");
    }

    #[tokio::test]
    async fn openai_tool_loop_then_stream_nonstream_tool_then_sse() {
        use std::sync::{Arc, Mutex};

        use axum::http::{header, StatusCode};
        use axum::response::{IntoResponse, Response};
        use axum::routing::post;
        use axum::{Json, Router};

        use crate::agent_tools::ToolEmbed;

        let seen = Arc::new(Mutex::new(Vec::<Value>::new()));
        let seen_h = seen.clone();
        let app = Router::new().route(
            "/chat/completions",
            post(move |Json(body): Json<Value>| {
                let seen = seen_h.clone();
                async move {
                    seen.lock().unwrap().push(body.clone());
                    let stream = body.get("stream").and_then(|s| s.as_bool()).unwrap_or(false);
                    if stream {
                        let sse = concat!(
                            "data: {\"choices\":[{\"delta\":{\"content\":\"hello \"}}]}\n\n",
                            "data: {\"choices\":[{\"delta\":{\"content\":\"world\"}}]}\n\n",
                            "data: [DONE]\n\n",
                        );
                        Response::builder()
                            .status(StatusCode::OK)
                            .header(header::CONTENT_TYPE, "text/event-stream")
                            .body(axum::body::Body::from(sse))
                            .unwrap()
                    } else {
                        Json(json!({
                            "choices": [{
                                "message": {
                                    "role": "assistant",
                                    "content": null,
                                    "tool_calls": [{
                                        "id": "call_1",
                                        "type": "function",
                                        "function": {
                                            "name": "search_memory",
                                            "arguments": "{\"query\":\"hello\"}"
                                        }
                                    }]
                                }
                            }]
                        }))
                        .into_response()
                    }
                }
            }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let dir = tempfile::tempdir().unwrap();
        let db = dir.path().join("stream.db");
        let store = honcho_core::open_store(db.to_str().unwrap()).unwrap();
        let ctx = ToolContext {
            store,
            workspace_id: "w".into(),
            observer: "alice".into(),
            observed: "alice".into(),
            session_id: None,
            session_allowlist: None,
            workspace_mode: false,
            include_observation_ids: false,
            embed: ToolEmbed::default(),
        };
        let tools = vec![json!({
            "type": "function",
            "function": {"name": "search_memory", "parameters": {"type": "object"}}
        })];
        let messages = vec![
            json!({"role": "system", "content": "sys"}),
            json!({"role": "user", "content": "what?"}),
        ];
        let (tx, mut rx) = tokio::sync::mpsc::channel::<String>(16);
        openai_tool_loop_then_stream(
            "sk-test",
            "gpt-4o-mini",
            &format!("http://{addr}"),
            messages,
            &tools,
            Some(64),
            4,
            &ctx,
            tx,
            Some("auto"),
        )
        .await
        .expect("loop");
        let mut out = String::new();
        while let Some(c) = rx.recv().await {
            out.push_str(&c);
        }
        assert_eq!(out, "hello world");
        let reqs = seen.lock().unwrap().clone();
        assert_eq!(reqs.len(), 2, "{reqs:?}");
        assert_ne!(
            reqs[0].get("stream").and_then(|s| s.as_bool()).unwrap_or(false),
            true
        );
        assert!(
            reqs[0].get("tools").is_some(),
            "non-stream tool request should include tools: {}",
            reqs[0]
        );
        assert_eq!(
            reqs[0].get("tool_choice").and_then(|t| t.as_str()),
            Some("auto"),
            "dialectic then_stream must send tool_choice=auto: {}",
            reqs[0]
        );
        assert_eq!(reqs[1].get("stream").and_then(|s| s.as_bool()), Some(true));
        assert!(
            reqs[1].get("tools").is_none(),
            "final stream should omit tools: {}",
            reqs[1]
        );
        for (i, req) in reqs.iter().enumerate() {
            assert_eq!(
                req.get("temperature").and_then(|t| t.as_f64()),
                Some(0.0),
                "tool-loop/stream POST {i} must send temperature 0.0: {req}"
            );
        }
    }

    fn mock_tool_ctx(dir: &tempfile::TempDir) -> crate::agent_tools::ToolContext {
        use crate::agent_tools::ToolEmbed;
        let db = dir.path().join("tools.db");
        let store = honcho_core::open_store(db.to_str().unwrap()).unwrap();
        crate::agent_tools::ToolContext {
            store,
            workspace_id: "w".into(),
            observer: "alice".into(),
            observed: "alice".into(),
            session_id: None,
            session_allowlist: None,
            workspace_mode: false,
            include_observation_ids: false,
            embed: ToolEmbed::default(),
        }
    }

    #[tokio::test]
    async fn openai_tool_loop_synthesis_after_max_iterations() {
        use std::sync::{Arc, Mutex};

        use axum::routing::post;
        use axum::{Json, Router};

        let seen = Arc::new(Mutex::new(Vec::<Value>::new()));
        let seen_h = seen.clone();
        let app = Router::new().route(
            "/chat/completions",
            post(move |Json(body): Json<Value>| {
                let seen = seen_h.clone();
                async move {
                    seen.lock().unwrap().push(body.clone());
                    let n = seen.lock().unwrap().len();
                    if n == 1 {
                        Json(json!({
                            "choices": [{
                                "message": {
                                    "role": "assistant",
                                    "content": null,
                                    "tool_calls": [{
                                        "id": "call_1",
                                        "type": "function",
                                        "function": {
                                            "name": "search_memory",
                                            "arguments": "{\"query\":\"hello\"}"
                                        }
                                    }]
                                }
                            }]
                        }))
                    } else {
                        Json(json!({
                            "choices": [{
                                "message": {"role": "assistant", "content": "synthesized"}
                            }]
                        }))
                    }
                }
            }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let dir = tempfile::tempdir().unwrap();
        let ctx = mock_tool_ctx(&dir);
        let tools = vec![json!({
            "type": "function",
            "function": {"name": "search_memory", "parameters": {"type": "object"}}
        })];
        let messages = vec![
            json!({"role": "system", "content": "sys"}),
            json!({"role": "user", "content": "what?"}),
        ];
        let out = openai_tool_loop(
            "sk-test",
            "gpt-4o-mini",
            &format!("http://{addr}"),
            messages,
            &tools,
            Some(64),
            1,
            &ctx,
            Some("auto"),
        )
        .await
        .expect("loop");
        assert_eq!(out, "synthesized");
        let reqs = seen.lock().unwrap().clone();
        assert_eq!(reqs.len(), 2, "{reqs:?}");
        assert!(reqs[0].get("tools").is_some(), "in-loop must send tools: {}", reqs[0]);
        assert_eq!(
            reqs[0].get("tool_choice").and_then(|t| t.as_str()),
            Some("auto"),
            "in-loop keeps tool_choice: {}",
            reqs[0]
        );
        assert!(
            reqs[1].get("tools").is_none(),
            "synthesis must omit tools: {}",
            reqs[1]
        );
        assert!(
            reqs[1].get("tool_choice").is_none(),
            "synthesis must omit tool_choice: {}",
            reqs[1]
        );
        let last_user = reqs[1]["messages"]
            .as_array()
            .unwrap()
            .iter()
            .rev()
            .find(|m| m.get("role").and_then(|r| r.as_str()) == Some("user"))
            .and_then(|m| m.get("content").and_then(|c| c.as_str()))
            .unwrap_or("");
        assert_eq!(last_user, TOOL_LOOP_SYNTHESIS_PROMPT);
    }

    #[tokio::test]
    async fn openai_tool_loop_empty_response_retry() {
        use std::sync::{Arc, Mutex};

        use axum::routing::post;
        use axum::{Json, Router};

        let seen = Arc::new(Mutex::new(Vec::<Value>::new()));
        let seen_h = seen.clone();
        let app = Router::new().route(
            "/chat/completions",
            post(move |Json(body): Json<Value>| {
                let seen = seen_h.clone();
                async move {
                    seen.lock().unwrap().push(body.clone());
                    let n = seen.lock().unwrap().len();
                    if n == 1 {
                        Json(json!({
                            "choices": [{"message": {"role": "assistant", "content": ""}}]
                        }))
                    } else {
                        Json(json!({
                            "choices": [{"message": {"role": "assistant", "content": "retried"}}]
                        }))
                    }
                }
            }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let dir = tempfile::tempdir().unwrap();
        let ctx = mock_tool_ctx(&dir);
        let tools = vec![json!({
            "type": "function",
            "function": {"name": "search_memory", "parameters": {"type": "object"}}
        })];
        let messages = vec![
            json!({"role": "system", "content": "sys"}),
            json!({"role": "user", "content": "what?"}),
        ];
        let out = openai_tool_loop(
            "sk-test",
            "gpt-4o-mini",
            &format!("http://{addr}"),
            messages,
            &tools,
            Some(64),
            4,
            &ctx,
            None,
        )
        .await
        .expect("loop");
        assert_eq!(out, "retried");
        let reqs = seen.lock().unwrap().clone();
        assert_eq!(reqs.len(), 2, "{reqs:?}");
        let last_user = reqs[1]["messages"]
            .as_array()
            .unwrap()
            .iter()
            .rev()
            .find(|m| m.get("role").and_then(|r| r.as_str()) == Some("user"))
            .and_then(|m| m.get("content").and_then(|c| c.as_str()))
            .unwrap_or("");
        assert_eq!(last_user, TOOL_LOOP_EMPTY_RETRY_PROMPT);
        assert!(reqs[1].get("tools").is_some(), "retry still sends tools: {}", reqs[1]);
    }

    #[test]
    fn openai_tools_convert_to_anthropic_and_gemini() {
        let tools = vec![json!({
            "type": "function",
            "function": {
                "name": "search_memory",
                "description": "Search",
                "parameters": {
                    "type": "object",
                    "additionalProperties": false,
                    "properties": {
                        "query": {"type": "string", "description": "q"}
                    },
                    "required": ["query"]
                }
            }
        })];
        let anth = openai_tools_to_anthropic(&tools);
        assert_eq!(anth[0]["name"], "search_memory");
        assert_eq!(anth[0]["input_schema"]["type"], "object");
        let gem = openai_tools_to_gemini(&tools);
        assert!(gem[0].get("function_declarations").is_some(), "{gem:?}");
        assert_eq!(gem[0]["function_declarations"][0]["name"], "search_memory");
        assert!(
            gem[0]["function_declarations"][0]["parameters"]
                .get("additionalProperties")
                .is_none(),
            "Gemini must strip additionalProperties: {}",
            gem[0]
        );
    }

    #[tokio::test]
    async fn anthropic_tool_loop_posts_tool_result() {
        use std::sync::{Arc, Mutex};

        use axum::routing::post;
        use axum::{Json, Router};

        let seen = Arc::new(Mutex::new(Vec::<Value>::new()));
        let seen_h = seen.clone();
        let app = Router::new().route(
            "/v1/messages",
            post(move |Json(body): Json<Value>| {
                let seen = seen_h.clone();
                async move {
                    seen.lock().unwrap().push(body.clone());
                    let n = seen.lock().unwrap().len();
                    if n == 1 {
                        Json(json!({
                            "content": [{
                                "type": "tool_use",
                                "id": "tu_1",
                                "name": "search_memory",
                                "input": {"query": "hello"}
                            }]
                        }))
                    } else {
                        Json(json!({
                            "content": [{"type": "text", "text": "from tools"}]
                        }))
                    }
                }
            }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let dir = tempfile::tempdir().unwrap();
        let ctx = mock_tool_ctx(&dir);
        let tools = vec![json!({
            "type": "function",
            "function": {"name": "search_memory", "parameters": {"type": "object"}}
        })];
        let messages = vec![
            json!({"role": "system", "content": "sys"}),
            json!({"role": "user", "content": "what?"}),
        ];
        let out = complete_tool_loop(
            &ChatProvider::Anthropic {
                api_key: "sk-ant-test".into(),
                model: "claude-sonnet-4-20250514".into(),
                base_url: format!("http://{addr}"),
            },
            messages,
            &tools,
            Some(64),
            4,
            &ctx,
            None,
        )
        .await
        .expect("loop");
        assert_eq!(out, "from tools");
        let reqs = seen.lock().unwrap().clone();
        assert_eq!(reqs.len(), 2, "{reqs:?}");
        assert!(reqs[0].get("tools").is_some(), "first should send tools: {}", reqs[0]);
        assert!(
            reqs[0].get("tool_choice").is_none(),
            "None tool_choice must omit the field even with tools: {}",
            reqs[0]
        );
        let second = serde_json::to_string(&reqs[1]).unwrap();
        assert!(
            second.contains("tool_result"),
            "second POST must include tool_result: {second}"
        );
        assert!(
            second.contains("tu_1"),
            "tool_use_id must be forwarded: {second}"
        );
        for (i, req) in reqs.iter().enumerate() {
            assert_eq!(
                req.get("temperature").and_then(|t| t.as_f64()),
                Some(0.0),
                "anthropic tool-loop POST {i} must send temperature 0.0: {req}"
            );
        }
    }

    #[tokio::test]
    async fn gemini_tool_loop_posts_function_response() {
        use std::sync::{Arc, Mutex};

        use axum::routing::post;
        use axum::{Json, Router};

        let seen = Arc::new(Mutex::new(Vec::<Value>::new()));
        let seen_h = seen.clone();
        let app = Router::new().route(
            "/models/{*rest}",
            post(move |Json(body): Json<Value>| {
                let seen = seen_h.clone();
                async move {
                    seen.lock().unwrap().push(body.clone());
                    let n = seen.lock().unwrap().len();
                    if n == 1 {
                        Json(json!({
                            "candidates": [{
                                "content": {
                                    "parts": [{
                                        "functionCall": {
                                            "name": "search_memory",
                                            "args": {"query": "hello"}
                                        }
                                    }]
                                }
                            }]
                        }))
                    } else {
                        Json(json!({
                            "candidates": [{
                                "content": {"parts": [{"text": "from tools"}]}
                            }]
                        }))
                    }
                }
            }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let dir = tempfile::tempdir().unwrap();
        let ctx = mock_tool_ctx(&dir);
        let tools = vec![json!({
            "type": "function",
            "function": {"name": "search_memory", "parameters": {"type": "object"}}
        })];
        let messages = vec![
            json!({"role": "system", "content": "sys"}),
            json!({"role": "user", "content": "what?"}),
        ];
        let out = complete_tool_loop(
            &ChatProvider::Gemini {
                api_key: "test-gemini-key".into(),
                model: "gemini-2.0-flash".into(),
                base_url: format!("http://{addr}"),
            },
            messages,
            &tools,
            Some(64),
            4,
            &ctx,
            None,
        )
        .await
        .expect("loop");
        assert_eq!(out, "from tools");
        let reqs = seen.lock().unwrap().clone();
        assert_eq!(reqs.len(), 2, "{reqs:?}");
        assert!(
            reqs[0].get("tools").is_some(),
            "first should send function_declarations: {}",
            reqs[0]
        );
        assert!(
            reqs[0].get("tool_choice").is_none(),
            "None tool_choice must omit the field even with tools: {}",
            reqs[0]
        );
        let second = serde_json::to_string(&reqs[1]).unwrap();
        assert!(
            second.contains("functionResponse"),
            "follow-up must include functionResponse: {second}"
        );
        for (i, req) in reqs.iter().enumerate() {
            assert_eq!(
                req.pointer("/generationConfig/temperature").and_then(|t| t.as_f64()),
                Some(0.0),
                "gemini tool-loop POST {i} must send generationConfig.temperature 0.0: {req}"
            );
        }
    }


}
