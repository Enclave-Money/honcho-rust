//! Axum routes matching upstream Honcho v3 paths and payloads.

use std::collections::{HashMap, HashSet};
use std::convert::Infallible;
use std::pin::Pin;
use std::task::{Context, Poll};

use axum::extract::{Multipart, Path, Query, State};
use axum::http::{header, HeaderMap, StatusCode};
use axum::response::sse::{Event, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{delete, get, post};
use axum::{Extension, Router};
use futures_util::Stream;
use honcho_core::types::*;
use honcho_core::{cosine_similarity, rank_documents_hybrid, reciprocal_rank_fusion, RRF_K};
use serde::Deserialize;
use serde_json::{json, Value};

use crate::auth::JwtParams;
use crate::files::{self, extract_upload_text};
use crate::{
    backfill_scope_session, chunk_text, enqueue_for_messages, kick_deriver, messages_for_chat,
    page_params, ApiError, ApiResult, AppState, Json,
};

#[path = "openapi.rs"]
mod openapi;
use crate::webhooks;

pub fn router() -> Router<AppState> {
    Router::new()
        .route("/openapi.json", get(openapi::openapi_json))
        .route("/docs", get(openapi::swagger_ui))
        .route("/redoc", get(openapi::redoc))
        .route("/health", get(health))
        .route("/metrics", get(metrics))
        .route("/v3/keys", post(create_key))
        // workspaces
        .route("/v3/workspaces", post(get_or_create_workspace))
        .route("/v3/workspaces/list", post(list_workspaces))
        .route(
            "/v3/workspaces/{workspace_id}",
            axum::routing::put(update_workspace).delete(delete_workspace),
        )
        .route("/v3/workspaces/{workspace_id}/search", post(search_workspace))
        .route("/v3/workspaces/{workspace_id}/queue/status", get(queue_status))
        .route("/v3/workspaces/{workspace_id}/chat", post(workspace_chat))
        .route("/v3/workspaces/{workspace_id}/schedule_dream", post(schedule_dream))
        // peers
        .route("/v3/workspaces/{workspace_id}/peers", post(get_or_create_peer))
        .route("/v3/workspaces/{workspace_id}/peers/list", post(list_peers))
        .route(
            "/v3/workspaces/{workspace_id}/peers/{peer_id}",
            axum::routing::put(update_peer),
        )
        .route(
            "/v3/workspaces/{workspace_id}/peers/{peer_id}/sessions",
            post(list_peer_sessions),
        )
        .route(
            "/v3/workspaces/{workspace_id}/peers/{peer_id}/chat",
            post(peer_chat),
        )
        .route(
            "/v3/workspaces/{workspace_id}/peers/{peer_id}/representation",
            post(get_representation),
        )
        .route(
            "/v3/workspaces/{workspace_id}/peers/{peer_id}/card",
            get(get_peer_card).put(set_peer_card),
        )
        .route(
            "/v3/workspaces/{workspace_id}/peers/{peer_id}/context",
            get(get_peer_context),
        )
        .route(
            "/v3/workspaces/{workspace_id}/peers/{peer_id}/search",
            post(search_peer),
        )
        // sessions
        .route("/v3/workspaces/{workspace_id}/sessions", post(get_or_create_session))
        .route("/v3/workspaces/{workspace_id}/sessions/list", post(list_sessions))
        .route(
            "/v3/workspaces/{workspace_id}/sessions/{session_id}",
            axum::routing::put(update_session).delete(delete_session),
        )
        .route(
            "/v3/workspaces/{workspace_id}/sessions/{session_id}/clone",
            post(clone_session),
        )
        .route(
            "/v3/workspaces/{workspace_id}/sessions/{session_id}/context",
            get(session_context),
        )
        .route(
            "/v3/workspaces/{workspace_id}/sessions/{session_id}/summaries",
            get(session_summaries),
        )
        .route(
            "/v3/workspaces/{workspace_id}/sessions/{session_id}/search",
            post(search_session),
        )
        .route(
            "/v3/workspaces/{workspace_id}/sessions/{session_id}/peers",
            get(list_session_peers)
                .post(add_session_peers)
                .put(set_session_peers)
                .delete(remove_session_peers),
        )
        .route(
            "/v3/workspaces/{workspace_id}/sessions/{session_id}/peers/{peer_id}/config",
            get(get_session_peer_config).put(set_session_peer_config),
        )
        // messages
        .route(
            "/v3/workspaces/{workspace_id}/sessions/{session_id}/messages",
            post(create_messages),
        )
        // Python messages.py: POST "/" alias (include_in_schema=False), pre-2.6.0 clients.
        .route(
            "/v3/workspaces/{workspace_id}/sessions/{session_id}/messages/",
            post(create_messages),
        )
        .route(
            "/v3/workspaces/{workspace_id}/sessions/{session_id}/messages/list",
            post(list_messages),
        )
        .route(
            "/v3/workspaces/{workspace_id}/sessions/{session_id}/messages/upload",
            post(upload_messages),
        )
        .route(
            "/v3/workspaces/{workspace_id}/sessions/{session_id}/messages/{message_id}",
            get(get_message).put(update_message),
        )
        // conclusions
        .route(
            "/v3/workspaces/{workspace_id}/conclusions",
            post(add_conclusions),
        )
        .route(
            "/v3/workspaces/{workspace_id}/conclusions/list",
            post(list_conclusions),
        )
        .route(
            "/v3/workspaces/{workspace_id}/conclusions/query",
            post(query_conclusions),
        )
        .route(
            "/v3/workspaces/{workspace_id}/conclusions/{conclusion_id}",
            delete(delete_conclusion),
        )
        // scopes
        .route(
            "/v3/workspaces/{workspace_id}/scopes",
            post(get_or_create_scope),
        )
        .route(
            "/v3/workspaces/{workspace_id}/scopes/list",
            post(list_scopes).get(list_scopes_get),
        )
        .route(
            "/v3/workspaces/{workspace_id}/scopes/{scope_id}",
            get(get_scope),
        )
        .route(
            "/v3/workspaces/{workspace_id}/scopes/{scope_id}/sessions",
            post(add_scope_sessions),
        )
        .route(
            "/v3/workspaces/{workspace_id}/scopes/{scope_id}/sessions/list",
            post(list_scope_sessions),
        )
        .route(
            "/v3/workspaces/{workspace_id}/scopes/{scope_id}/sessions/{session_id}",
            delete(remove_scope_session),
        )
        .route(
            "/v3/workspaces/{workspace_id}/scopes/{scope_id}/status",
            get(scope_status),
        )
        // webhooks
        .route(
            "/v3/workspaces/{workspace_id}/webhooks/test",
            get(test_webhook),
        )
        .route(
            "/v3/workspaces/{workspace_id}/webhooks",
            post(get_or_create_webhook).get(list_webhooks),
        )
        .route(
            "/v3/workspaces/{workspace_id}/webhooks/{endpoint_id}",
            delete(delete_webhook),
        )
}

async fn health() -> Json<Value> {
    Json(json!({"status": "ok"}))
}

#[derive(Deserialize, Default)]
struct FilterBody {
    #[serde(default)]
    filters: Option<Value>,
    #[serde(default)]
    kind: Option<String>,
}

#[derive(Deserialize)]
struct WsPath {
    workspace_id: String,
}

#[derive(Deserialize)]
struct PeerPath {
    workspace_id: String,
    peer_id: String,
}

#[derive(Deserialize)]
struct SessionPath {
    workspace_id: String,
    session_id: String,
}

#[derive(Deserialize)]
struct SessionPeerPath {
    workspace_id: String,
    session_id: String,
    peer_id: String,
}

#[derive(Deserialize)]
struct MessagePath {
    workspace_id: String,
    session_id: String,
    message_id: String,
}

#[derive(Deserialize)]
struct ConclusionPath {
    workspace_id: String,
    conclusion_id: String,
}

#[derive(Deserialize)]
struct ScopePath {
    workspace_id: String,
    scope_id: String,
}

#[derive(Deserialize)]
struct ScopeSessionPath {
    workspace_id: String,
    scope_id: String,
    session_id: String,
}

#[derive(Deserialize)]
struct WebhookPath {
    workspace_id: String,
    endpoint_id: String,
}

#[derive(Deserialize, Default)]
struct KeyQuery {
    workspace_id: Option<String>,
    peer_id: Option<String>,
    session_id: Option<String>,
    expires_at: Option<String>,
}

#[derive(Deserialize, Default)]
struct QueueQuery {
    observer_id: Option<String>,
    sender_id: Option<String>,
    session_id: Option<String>,
}

#[derive(Deserialize, Default)]
struct CloneQuery {
    message_id: Option<String>,
}

#[derive(Deserialize, Default)]
struct ContextQuery {
    tokens: Option<i64>,
    #[serde(alias = "include_summary")]
    summary: Option<String>,
    search_query: Option<String>,
    search_top_k: Option<i64>,
    search_max_distance: Option<f64>,
    include_most_frequent: Option<bool>,
    max_conclusions: Option<i64>,
    peer_target: Option<String>,
    peer_perspective: Option<String>,
    limit_to_session: Option<String>,
    /// Python `scope` query: unprefixed scope name (perspective + session allowlist).
    scope: Option<String>,
    /// Python `sessions` query: list of session ids (repeated and/or comma-separated).
    sessions: Option<String>,
}

#[derive(Deserialize, Default)]
struct CardQuery {
    target: Option<String>,
}

#[derive(Deserialize, Default)]
struct PeerContextQuery {
    target: Option<String>,
    search_query: Option<String>,
    search_top_k: Option<i64>,
    search_max_distance: Option<f64>,
    include_most_frequent: Option<bool>,
    max_conclusions: Option<i64>,
}

fn truthy(v: Option<&str>, default: bool) -> bool {
    match v {
        None => default,
        Some(s) => matches!(s.to_lowercase().as_str(), "1" | "true" | "yes" | "on"),
    }
}



fn pydantic_422(typ: &str, loc: Value, msg: impl Into<String>, input: Value) -> ApiError {
    pydantic_422_ctx(typ, loc, msg, input, None)
}

fn pydantic_422_ctx(
    typ: &str,
    loc: Value,
    msg: impl Into<String>,
    input: Value,
    ctx: Option<Value>,
) -> ApiError {
    let mut err = json!({
        "type": typ,
        "loc": loc,
        "msg": msg.into(),
        "input": input,
    });
    if let Some(ctx) = ctx {
        err["ctx"] = ctx;
    }
    ApiError::with_json(StatusCode::UNPROCESSABLE_ENTITY, json!([err]))
}

fn parse_sessions_query(raw_query: Option<&str>, field: Option<&str>) -> Option<Vec<String>> {
    let mut out = Vec::new();
    if let Some(qs) = raw_query {
        for pair in qs.split('&') {
            let (k, v) = match pair.split_once('=') {
                Some((k, v)) => (k, v),
                None => (pair, ""),
            };
            if k != "sessions" {
                continue;
            }
            for part in v.split(',') {
                out.push(part.trim().to_string());
            }
        }
    }
    if out.is_empty() {
        if let Some(s) = field {
            for part in s.split(',') {
                out.push(part.trim().to_string());
            }
        }
    }
    if out.is_empty() {
        None
    } else {
        let mut seen = HashSet::new();
        let mut uniq = Vec::new();
        for id in out {
            if seen.insert(id.clone()) {
                uniq.push(id);
            }
        }
        Some(uniq)
    }
}

fn validate_session_allowlist(entries: &[String], must_include: &str) -> ApiResult<()> {
    for entry in entries {
        if entry.is_empty() {
            return Err(pydantic_422(
                "value_error",
                json!(["query", "sessions"]),
                "sessions entries must be non-empty strings",
                json!(entry),
            ));
        }
        if !entry
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-')
        {
            return Err(pydantic_422_ctx(
                "value_error",
                json!(["query", "sessions"]),
                format!(
                    "Invalid session id in sessions: '{entry}'. Session ids match ^[a-zA-Z0-9_-]+$"
                ),
                json!(entry),
                Some(json!({"pattern": "^[a-zA-Z0-9_-]+$"})),
            ));
        }
    }
    if !entries.iter().any(|s| s == must_include) {
        return Err(pydantic_422(
            "value_error",
            json!(["query", "sessions"]),
            "session_id must be included in sessions",
            json!(entries),
        ));
    }
    Ok(())
}

fn peer_member_of_all(
    state: &AppState,
    workspace_id: &str,
    peer: &str,
    sessions: &[String],
) -> ApiResult<bool> {
    for sid in sessions {
        let ids = state.store.session_peer_ids(workspace_id, sid)?;
        if !ids.iter().any(|id| id == peer) {
            return Ok(false);
        }
    }
    Ok(true)
}


fn ensure_representation(
    state: &AppState,
    workspace_id: &str,
    observer: &str,
    observed: &str,
    session_id: Option<&str>,
) -> ApiResult<String> {
    if !state.local_deriver {
        return Ok(state
            .store
            .get_representation(workspace_id, observer, observed, session_id)?
            .unwrap_or_default());
    }
    if let Some(existing) = state
        .store
        .get_representation(workspace_id, observer, observed, session_id)?
    {
        if !existing.trim().is_empty() {
            return Ok(existing);
        }
    }
    // Python returns stored representation. Do not lazy-derive while the
    // representation work unit is still waiting on the token/age gate.
    if state
        .store
        .has_unfinished_task(workspace_id, "representation", Some(observer), Some(observed))
        .unwrap_or(false)
    {
        return Ok(String::new());
    }
    let messages = crate::messages_for_representation(state, workspace_id, observer, observed, session_id)?;
    let conclusions = state.store.all_conclusions(
        workspace_id,
        Some(observer),
        Some(observed),
        session_id,
    )?;
    let out = state
        .deriver
        .represent(observer, observed, session_id, &messages, &conclusions);
    state.store.upsert_representation(
        workspace_id,
        observer,
        observed,
        session_id,
        &out.representation,
    )?;
    if !out.peer_card.is_empty() {
        let _ = state
            .store
            .set_peer_card(workspace_id, observer, observed, &out.peer_card);
    }
    let known: std::collections::HashSet<String> =
        conclusions.into_iter().map(|c| c.content).collect();
    let fresh: Vec<ConclusionCreate> = out
        .conclusions
        .into_iter()
        .filter(|c| !known.contains(c))
        .map(|c| ConclusionCreate {
            content: c,
            observer_id: observer.to_string(),
            observed_id: observed.to_string(),
            session_id: session_id.map(|s| s.to_string()),
            level: Some("explicit".into()),
                    created_at: None,
            metadata: None,
        })
        .collect();
    if !fresh.is_empty() {
        let _ = state.store.add_conclusions(workspace_id, fresh);
    }
    Ok(out.representation)
}

fn ensure_summary(state: &AppState, workspace_id: &str, session_id: &str) -> ApiResult<Option<Summary>> {
    if !state.local_deriver {
        return Ok(state.store.get_summary(workspace_id, session_id, "short")?);
    }
    if let Some(s) = state.store.get_summary(workspace_id, session_id, "short")? {
        if !s.content.trim().is_empty() {
            return Ok(Some(s));
        }
    }
    let messages = state.store.all_messages(workspace_id, Some(session_id), None)?;
    let content = state.deriver.summarize(&messages);
    if content.trim().is_empty() {
        return Ok(None);
    }
    let last_id = messages
        .last()
        .map(|m| m.id.clone())
        .unwrap_or_else(|| "none".into());
    let summary = Summary {
        token_count: estimate_tokens(&content),
        content: content.clone(),
        message_id: last_id,
        summary_type: "short".into(),
        created_at: format_timestamp(&now()),
    };
    state.store.upsert_summary(workspace_id, session_id, &summary)?;
    let mut long = summary.clone();
    long.summary_type = "long".into();
    let _ = state.store.upsert_summary(workspace_id, session_id, &long);
    Ok(Some(summary))
}

fn take_messages(messages: Vec<Message>, token_limit: Option<i64>, reserved: i64) -> Vec<Message> {
    let limit = token_limit.unwrap_or(GET_CONTEXT_MAX_TOKENS);
    let budget = (limit - reserved).max(0);
    if budget == 0 && token_limit.is_none() {
        return messages;
    }
    let mut acc = 0i64;
    let mut out = Vec::new();
    for m in messages.into_iter().rev() {
        if acc + m.token_count > budget && !out.is_empty() {
            break;
        }
        acc += m.token_count;
        out.push(m);
    }
    out.reverse();
    out
}

// --- workspaces ---

async fn get_or_create_workspace(
    State(state): State<AppState>,
    Extension(jwt): Extension<JwtParams>,
    Json(body): Json<WorkspaceCreate>,
) -> ApiResult<(StatusCode, Json<Workspace>)> {
    crate::auth::check_workspace_create(&jwt, &body.id)?;
    let created = state.store.get_or_create_workspace(body)?;
    Ok((status_created(created.created), Json(created.resource)))
}

async fn list_workspaces(
    State(state): State<AppState>,
    headers: HeaderMap,
    Query(q): Query<HashMap<String, String>>,
    body: Option<Json<FilterBody>>,
) -> ApiResult<Json<Page<Workspace>>> {
    let (page, size, reverse) = page_params(&headers, &q)?;
    let filters = body.and_then(|b| b.0.filters);
    Ok(Json(state.store.list_workspaces(filters.as_ref(), page, size, reverse)?))
}

async fn update_workspace(
    State(state): State<AppState>,
    Path(p): Path<WsPath>,
    Json(body): Json<WorkspaceUpdate>,
) -> ApiResult<Json<Workspace>> {
    Ok(Json(state.store.update_workspace(&p.workspace_id, body)?))
}

async fn delete_workspace(
    State(state): State<AppState>,
    Path(p): Path<WsPath>,
) -> ApiResult<(StatusCode, Json<Value>)> {
    // Python: verify exists, 409 on active sessions, enqueue deletion, 202.
    let _ = state.store.get_workspace(&p.workspace_id)?;
    let active = state
        .store
        .list_sessions(&p.workspace_id, None, None, 1, 1, false)?;
    if active.total > 0 {
        return Err(ApiError::new(
            StatusCode::CONFLICT,
            format!(
                "Cannot delete workspace '{}': active session(s) remain. Delete all sessions first.",
                p.workspace_id
            ),
        ));
    }
    let payload = json!({
        "deletion_type": "workspace",
        "resource_id": p.workspace_id,
    });
    state.store.enqueue_available(
        &p.workspace_id,
        None,
        None,
        None,
        TaskType::Deletion,
        Some(&payload),
        Some(now()),
    )?;
    // Python delete_workspace: enqueue only. Do not kick the worker inline.
    Ok((
        StatusCode::ACCEPTED,
        Json(json!({"message": "Workspace deletion accepted"})),
    ))
}

async fn search_workspace(
    State(state): State<AppState>,
    Path(p): Path<WsPath>,
    Json(body): Json<MessageSearchOptions>,
) -> ApiResult<Json<Vec<Message>>> {
    search_messages_compat(&state, &p.workspace_id, None, None, body).await
}

async fn queue_status(
    State(state): State<AppState>,
    Path(p): Path<WsPath>,
    Query(q): Query<QueueQuery>,
) -> ApiResult<Json<QueueStatus>> {
    let filter = QueueFilter {
        observer_id: q.observer_id,
        sender_id: q.sender_id,
        session_id: q.session_id,
    };
    if !state.deriver_enabled {
        return Ok(Json(QueueStatus {
            total_work_units: 0,
            completed_work_units: 0,
            in_progress_work_units: 0,
            pending_work_units: 0,
            sessions: None,
        }));
    }
    Ok(Json(state.store.queue_status(&p.workspace_id, &filter)?))
}

async fn workspace_chat(
    State(state): State<AppState>,
    Path(p): Path<WsPath>,
    Json(opts): Json<DialecticOptions>,
) -> ApiResult<Response> {
    dialectic_chat(&state, &p.workspace_id, None, opts).await
}

// --- peers ---

async fn get_or_create_peer(
    State(state): State<AppState>,
    Extension(jwt): Extension<JwtParams>,
    Path(p): Path<WsPath>,
    Json(body): Json<PeerCreate>,
) -> ApiResult<(StatusCode, Json<Peer>)> {
    crate::auth::check_peer_create(&jwt, &p.workspace_id, &body.id)?;
    let created = state.store.get_or_create_peer(&p.workspace_id, body)?;
    Ok((status_created(created.created), Json(created.resource)))
}

async fn list_peers(
    State(state): State<AppState>,
    Path(p): Path<WsPath>,
    headers: HeaderMap,
    Query(q): Query<HashMap<String, String>>,
    body: Option<Json<FilterBody>>,
) -> ApiResult<Json<Page<Peer>>> {
    let (page, size, reverse) = page_params(&headers, &q)?;
    let body = body.map(|b| b.0);
    let kind = body.as_ref().and_then(|b| b.kind.clone());
    let filters = body.and_then(|b| b.filters);
    Ok(Json(state.store.list_peers(
        &p.workspace_id,
        filters.as_ref(),
        kind.as_deref(),
        page,
        size,
        reverse,
    )?))
}

async fn update_peer(
    State(state): State<AppState>,
    Path(p): Path<PeerPath>,
    Json(body): Json<PeerUpdate>,
) -> ApiResult<Json<Peer>> {
    Ok(Json(state.store.update_peer(&p.workspace_id, &p.peer_id, body)?))
}

async fn list_peer_sessions(
    State(state): State<AppState>,
    Path(p): Path<PeerPath>,
    headers: HeaderMap,
    Query(q): Query<HashMap<String, String>>,
    body: Option<Json<FilterBody>>,
) -> ApiResult<Json<Page<Session>>> {
    let (page, size, reverse) = page_params(&headers, &q)?;
    let filters = body.and_then(|b| b.0.filters);
    Ok(Json(state.store.list_sessions(
        &p.workspace_id,
        Some(&p.peer_id),
        filters.as_ref(),
        page,
        size,
        reverse,
    )?))
}

async fn peer_chat(
    State(state): State<AppState>,
    Path(p): Path<PeerPath>,
    Json(opts): Json<DialecticOptions>,
) -> ApiResult<Response> {
    dialectic_chat(&state, &p.workspace_id, Some(&p.peer_id), opts).await
}

struct WorkingRepOpts {
    search_query: Option<String>,
    search_top_k: Option<i64>,
    search_max_distance: Option<f64>,
    include_most_frequent: bool,
    max_conclusions: i64,
    session_id: Option<String>,
    session_allowlist: Option<Vec<String>>,
}

async fn representation_http_body(
    state: &AppState,
    workspace_id: &str,
    observer: &str,
    observed: &str,
    opts: &WorkingRepOpts,
) -> ApiResult<String> {
    if let Some(allow) = opts.session_allowlist.as_ref() {
        if allow.is_empty() {
            return Ok(String::new());
        }
    }
    let session_id = opts.session_id.as_deref();
    let _ = ensure_representation(state, workspace_id, observer, observed, session_id)?;
    let mut conclusions =
        state
            .store
            .all_conclusions(workspace_id, Some(observer), Some(observed), session_id)?;
    if let Some(allow) = opts.session_allowlist.as_ref() {
        let set: HashSet<&str> = allow.iter().map(|s| s.as_str()).collect();
        conclusions.retain(|c| {
            c.session_id
                .as_deref()
                .map(|s| set.contains(s))
                .unwrap_or(false)
        });
    }
    let qemb = if let Some(q) = opts.search_query.as_deref() {
        resolve_query_embedding(state, q).await
    } else {
        None
    };
    let selected = select_working_conclusions(
        state,
        conclusions,
        opts.search_query.as_deref(),
        qemb.as_deref(),
        opts.search_top_k,
        opts.search_max_distance,
        opts.include_most_frequent,
        opts.max_conclusions,
    );
    Ok(crate::prompts::format_working_representation_markdown(&selected))
}

fn select_working_conclusions(
    state: &AppState,
    all: Vec<Conclusion>,
    search_query: Option<&str>,
    query_embedding: Option<&[f32]>,
    search_top_k: Option<i64>,
    search_max_distance: Option<f64>,
    include_most_frequent: bool,
    max_conclusions: i64,
) -> Vec<Conclusion> {
    let total = max_conclusions.max(0) as usize;
    if total == 0 || all.is_empty() {
        return Vec::new();
    }
    let semantic_requested = search_query.is_some() && query_embedding.is_some();
    let semantic_n = if semantic_requested {
        let k = search_top_k.unwrap_or((total / 3) as i64);
        k.max(1).min(total as i64) as usize
    } else {
        0
    };
    let top_n = if semantic_requested && include_most_frequent {
        (total / 3).min(total.saturating_sub(semantic_n))
    } else if include_most_frequent {
        (total / 2).min(total.saturating_sub(semantic_n))
    } else {
        0
    };
    let recent_n = total.saturating_sub(semantic_n).saturating_sub(top_n);

    let mut seen: HashSet<String> = HashSet::new();
    let mut out: Vec<Conclusion> = Vec::new();

    if semantic_n > 0 {
        if let (Some(qemb), Some(query)) = (query_embedding, search_query) {
            let semantic = rank_conclusions_semantic(
                state,
                &all,
                query,
                qemb,
                search_max_distance,
                semantic_n,
            );
            for c in semantic {
                if seen.insert(c.id.clone()) {
                    out.push(c);
                }
            }
        }
    }

    if top_n > 0 {
        // Python query_documents_most_derived: times_derived DESC, created_at DESC, id ASC.
        let mut derived = all.clone();
        derived.sort_by(|a, b| {
            b.times_derived
                .cmp(&a.times_derived)
                .then(b.created_at.cmp(&a.created_at))
                .then(a.id.cmp(&b.id))
        });
        let mut added = 0usize;
        for c in derived {
            if added >= top_n {
                break;
            }
            if seen.insert(c.id.clone()) {
                out.push(c);
                added += 1;
            }
        }
    }

    if recent_n > 0 {
        let mut recent = all;
        // Python recent documents: created_at DESC only. id ASC here is nanoid and
        // shuffled ident13 representation vs insert/JSON. Keep rowid via stable sort.
        recent.sort_by(|a, b| b.created_at.cmp(&a.created_at));
        let mut added = 0usize;
        for c in recent {
            if added >= recent_n {
                break;
            }
            if seen.insert(c.id.clone()) {
                out.push(c);
                added += 1;
            }
        }
    }

    out
}

fn rank_conclusions_semantic(
    state: &AppState,
    items: &[Conclusion],
    query: &str,
    query_embedding: &[f32],
    max_distance: Option<f64>,
    top_k: usize,
) -> Vec<Conclusion> {
    let mut scored: Vec<(f32, Conclusion)> = Vec::new();
    for c in items {
        let Some(emb) = state.store.conclusion_embedding(&c.id).ok().flatten() else {
            continue;
        };
        let sim = cosine_similarity(query_embedding, &emb);
        if let Some(max_d) = max_distance {
            let dist = 1.0 - sim as f64;
            if dist > max_d {
                continue;
            }
        }
        scored.push((sim, c.clone()));
    }
    if scored.is_empty() {
        // No stored embeddings: fall back to lexical hybrid (no query vector).
        let ids: Vec<String> = items.iter().map(|c| c.id.clone()).collect();
        let contents: Vec<String> = items.iter().map(|c| c.content.clone()).collect();
        let embeddings: Vec<Option<Vec<f32>>> = items
            .iter()
            .map(|c| state.store.conclusion_embedding(&c.id).ok().flatten())
            .collect();
        let ranked_ids = rank_documents_hybrid(
            query,
            &ids,
            &contents,
            &embeddings,
            Some(query_embedding),
            max_distance,
            top_k,
        );
        let mut by_id: HashMap<String, Conclusion> =
            items.iter().cloned().map(|c| (c.id.clone(), c)).collect();
        return ranked_ids
            .into_iter()
            .filter_map(|id| by_id.remove(&id))
            .collect();
    }
    scored.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
    scored
        .into_iter()
        .take(top_k)
        .map(|(_, c)| c)
        .collect()
}

async fn get_representation(
    State(state): State<AppState>,
    Path(p): Path<PeerPath>,
    body: Option<Json<PeerRepresentationGet>>,
) -> ApiResult<Json<RepresentationResponse>> {
    let opts = body.map(|b| b.0).unwrap_or_default();
    let observed = opts.target.clone().unwrap_or_else(|| p.peer_id.clone());
    let allow = resolve_scope(&state, &p.workspace_id, opts.scope.as_ref())?;
    let allowlist = if let Some(sid) = opts.session_id.clone() {
        Some(vec![sid])
    } else {
        allow
    };
    let representation = representation_http_body(
        &state,
        &p.workspace_id,
        &p.peer_id,
        &observed,
        &WorkingRepOpts {
            search_query: opts.search_query.clone(),
            search_top_k: opts.search_top_k,
            search_max_distance: opts.search_max_distance,
            include_most_frequent: opts.include_most_frequent.unwrap_or(false),
            max_conclusions: opts
                .max_conclusions
                .unwrap_or(WORKING_REPRESENTATION_MAX_OBSERVATIONS),
            session_id: opts.session_id.clone(),
            session_allowlist: allowlist,
        },
    )
    .await?;
    Ok(Json(RepresentationResponse { representation }))
}

async fn get_peer_card(
    State(state): State<AppState>,
    Path(p): Path<PeerPath>,
    Query(q): Query<CardQuery>,
) -> ApiResult<Json<PeerCardResponse>> {
    let observed = q.target.as_deref().unwrap_or(&p.peer_id);
    let card = state
        .store
        .get_peer_card(&p.workspace_id, &p.peer_id, observed)?;
    Ok(Json(PeerCardResponse { peer_card: card }))
}

async fn set_peer_card(
    State(state): State<AppState>,
    Path(p): Path<PeerPath>,
    Query(q): Query<CardQuery>,
    Json(body): Json<PeerCardSet>,
) -> ApiResult<Json<PeerCardResponse>> {
    let observed = q.target.as_deref().unwrap_or(&p.peer_id);
    state
        .store
        .set_peer_card(&p.workspace_id, &p.peer_id, observed, &body.peer_card)?;
    Ok(Json(PeerCardResponse {
        peer_card: Some(body.peer_card),
    }))
}

async fn get_peer_context(
    State(state): State<AppState>,
    Path(p): Path<PeerPath>,
    Query(q): Query<PeerContextQuery>,
) -> ApiResult<Json<PeerContext>> {
    let observed = q.target.clone().unwrap_or_else(|| p.peer_id.clone());
    let representation = representation_http_body(
        &state,
        &p.workspace_id,
        &p.peer_id,
        &observed,
        &WorkingRepOpts {
            search_query: q.search_query.clone(),
            search_top_k: q.search_top_k,
            search_max_distance: q.search_max_distance,
            include_most_frequent: q.include_most_frequent.unwrap_or(true),
            max_conclusions: q
                .max_conclusions
                .unwrap_or(WORKING_REPRESENTATION_MAX_OBSERVATIONS),
            session_id: None,
            session_allowlist: None,
        },
    )
    .await?;
    let peer_card = state
        .store
        .get_peer_card(&p.workspace_id, &p.peer_id, &observed)?;
    Ok(Json(PeerContext {
        peer_id: p.peer_id,
        target_id: observed,
        representation: Some(representation),
        peer_card,
    }))
}

async fn search_peer(
    State(state): State<AppState>,
    Path(p): Path<PeerPath>,
    Json(body): Json<MessageSearchOptions>,
) -> ApiResult<Json<Vec<Message>>> {
    search_messages_compat(&state, &p.workspace_id, None, Some(&p.peer_id), body).await
}

// --- sessions ---

async fn get_or_create_session(
    State(state): State<AppState>,
    Extension(jwt): Extension<JwtParams>,
    Path(p): Path<WsPath>,
    Json(body): Json<SessionCreate>,
) -> ApiResult<(StatusCode, Json<Session>)> {
    crate::auth::check_session_create(&jwt, &p.workspace_id, &body.id)?;
    let created = state.store.get_or_create_session(&p.workspace_id, body)?;
    Ok((status_created(created.created), Json(created.resource)))
}

async fn list_sessions(
    State(state): State<AppState>,
    Path(p): Path<WsPath>,
    headers: HeaderMap,
    Query(q): Query<HashMap<String, String>>,
    body: Option<Json<FilterBody>>,
) -> ApiResult<Json<Page<Session>>> {
    let (page, size, reverse) = page_params(&headers, &q)?;
    let filters = body.and_then(|b| b.0.filters);
    Ok(Json(state.store.list_sessions(
        &p.workspace_id,
        None,
        filters.as_ref(),
        page,
        size,
        reverse,
    )?))
}

async fn update_session(
    State(state): State<AppState>,
    Path(p): Path<SessionPath>,
    Json(body): Json<SessionUpdate>,
) -> ApiResult<Json<Session>> {
    Ok(Json(
        state
            .store
            .update_session(&p.workspace_id, &p.session_id, body)?,
    ))
}

async fn delete_session(
    State(state): State<AppState>,
    Path(p): Path<SessionPath>,
) -> ApiResult<(StatusCode, Json<Value>)> {
    // Python: mark inactive immediately, enqueue deletion, 202. Data purge is async.
    state.store.delete_session(&p.workspace_id, &p.session_id)?;
    let payload = json!({
        "deletion_type": "session",
        "resource_id": p.session_id,
    });
    state.store.enqueue_available(
        &p.workspace_id,
        None,
        None,
        None,
        TaskType::Deletion,
        Some(&payload),
        Some(now()),
    )?;
    // Python delete_session: enqueue after soft-delete; no inline kick.
    Ok((
        StatusCode::ACCEPTED,
        Json(json!({"message": "Session deleted successfully"})),
    ))
}

async fn clone_session(
    State(state): State<AppState>,
    Path(p): Path<SessionPath>,
    Query(q): Query<CloneQuery>,
) -> ApiResult<(StatusCode, Json<Session>)> {
    let cloned = state.store.clone_session(
        &p.workspace_id,
        &p.session_id,
        q.message_id.as_deref(),
    )?;
    Ok((StatusCode::CREATED, Json(cloned)))
}

async fn session_context(
    State(state): State<AppState>,
    Extension(jwt): Extension<JwtParams>,
    Path(p): Path<SessionPath>,
    Query(q): Query<ContextQuery>,
    uri: axum::http::Uri,
) -> ApiResult<Json<SessionContext>> {
    let include_summary = truthy(q.summary.as_deref(), true);
    let limit_to_session = truthy(q.limit_to_session.as_deref(), false);
    let sessions_list = parse_sessions_query(uri.query(), q.sessions.as_deref());

    if q.scope.is_some() {
        if q.peer_perspective.is_some() {
            return Err(pydantic_422(
                "value_error",
                json!(["query"]),
                "`scope` and `peer_perspective` are mutually exclusive",
                json!(null),
            ));
        }
        if q.peer_target.is_none() {
            return Err(pydantic_422(
                "value_error",
                json!(["query", "peer_target"]),
                "peer_target must be provided if scope is provided",
                json!(null),
            ));
        }
        // Python: scoped reads require a workspace- or admin-level key.
        if jwt.p.is_some() || jwt.s.is_some() {
            return Err(ApiError::new(
                StatusCode::UNAUTHORIZED,
                "`scope` requires a workspace- or admin-level key",
            ));
        }
    }

    let mut session_allowlist: Option<Vec<String>> = None;
    if let Some(sessions) = sessions_list {
        if q.scope.is_some() {
            return Err(pydantic_422(
                "value_error",
                json!(["query"]),
                "`sessions` and `scope` are mutually exclusive",
                json!(null),
            ));
        }
        if limit_to_session {
            return Err(pydantic_422(
                "value_error",
                json!(["query"]),
                "`sessions` and `limit_to_session` are mutually exclusive",
                json!(true),
            ));
        }
        if q.peer_target.is_none() {
            return Err(pydantic_422(
                "value_error",
                json!(["query", "peer_target"]),
                "peer_target must be provided if sessions is provided",
                json!(null),
            ));
        }
        validate_session_allowlist(&sessions, &p.session_id)?;
        if let Some(peer) = jwt.p.as_deref() {
            if !peer_member_of_all(&state, &p.workspace_id, peer, &sessions)? {
                return Err(ApiError::new(
                    StatusCode::UNAUTHORIZED,
                    "JWT not permissioned for this resource",
                ));
            }
        }
        session_allowlist = Some(sessions);
    } else if let Some(scope_name) = q.scope.as_deref() {
        session_allowlist = resolve_scope(
            &state,
            &p.workspace_id,
            Some(&ScopeOption::One(scope_name.to_string())),
        )?;
    }

    let messages_all = state
        .store
        .all_messages(&p.workspace_id, Some(&p.session_id), None)?;
    let summary = if include_summary {
        ensure_summary(&state, &p.workspace_id, &p.session_id)?
    } else {
        None
    };
    let reserved = summary.as_ref().map(|s| s.token_count).unwrap_or(0);
    let messages = take_messages(messages_all, q.tokens, reserved);

    let mut peer_representation = None;
    let mut peer_card = None;
    if let Some(target) = q.peer_target.as_deref() {
        let mut observer = q.peer_perspective.as_deref().unwrap_or(target).to_string();
        if jwt.p.as_deref().is_some_and(|peer| peer != observer) {
            return Err(ApiError::new(
                StatusCode::UNAUTHORIZED,
                "JWT not permissioned for this resource",
            ));
        }
        // Python: a single scope swaps the perspective source to the scope peer.
        if let Some(scope_name) = q.scope.as_deref() {
            observer = format!("scope.{scope_name}");
        }
        let session = if limit_to_session {
            Some(p.session_id.as_str())
        } else {
            None
        };
        let use_working = q.search_query.is_some() || session_allowlist.is_some();
        if use_working {
            peer_representation = Some(
                representation_http_body(
                    &state,
                    &p.workspace_id,
                    &observer,
                    target,
                    &WorkingRepOpts {
                        search_query: q.search_query.clone(),
                        search_top_k: q.search_top_k,
                        search_max_distance: q.search_max_distance,
                        include_most_frequent: q.include_most_frequent.unwrap_or(false),
                        max_conclusions: q
                            .max_conclusions
                            .unwrap_or(WORKING_REPRESENTATION_MAX_OBSERVATIONS),
                        session_id: session.map(|s| s.to_string()),
                        session_allowlist: session_allowlist.clone(),
                    },
                )
                .await?,
            );
        } else {
            peer_representation = Some(ensure_representation(
                &state,
                &p.workspace_id,
                &observer,
                target,
                session,
            )?);
        }
        // Python drops the peer card under an allowlist (no per-session provenance).
        peer_card = if session_allowlist.is_some() {
            None
        } else {
            state.store.get_peer_card(&p.workspace_id, &observer, target)?
        };
    }

    Ok(Json(SessionContext {
        id: p.session_id,
        messages,
        summary,
        peer_representation,
        peer_card,
    }))
}

async fn session_summaries(
    State(state): State<AppState>,
    Path(p): Path<SessionPath>,
) -> ApiResult<Json<SessionSummaries>> {
    let _ = ensure_summary(&state, &p.workspace_id, &p.session_id)?;
    Ok(Json(SessionSummaries {
        id: p.session_id.clone(),
        short_summary: state.store.get_summary(&p.workspace_id, &p.session_id, "short")?,
        long_summary: state.store.get_summary(&p.workspace_id, &p.session_id, "long")?,
    }))
}

async fn search_session(
    State(state): State<AppState>,
    Path(p): Path<SessionPath>,
    Json(body): Json<MessageSearchOptions>,
) -> ApiResult<Json<Vec<Message>>> {
    search_messages_compat(&state, &p.workspace_id, Some(&p.session_id), None, body).await
}

async fn list_session_peers(
    State(state): State<AppState>,
    Path(p): Path<SessionPath>,
    headers: HeaderMap,
    Query(q): Query<HashMap<String, String>>,
) -> ApiResult<Json<Page<Peer>>> {
    let (page, size, reverse) = page_params(&headers, &q)?;
    let mut listed = state.store.list_session_peers(
        &p.workspace_id,
        &p.session_id,
        page,
        size,
    )?;
    if reverse {
        listed.items.reverse();
    }
    Ok(Json(listed))
}

async fn add_session_peers(
    State(state): State<AppState>,
    Path(p): Path<SessionPath>,
    Json(peers): Json<HashMap<String, SessionPeerConfig>>,
) -> ApiResult<Json<Session>> {
    Ok(Json(state.store.add_session_peers(
        &p.workspace_id,
        &p.session_id,
        &peers,
    )?))
}

async fn set_session_peers(
    State(state): State<AppState>,
    Path(p): Path<SessionPath>,
    Json(peers): Json<HashMap<String, SessionPeerConfig>>,
) -> ApiResult<Json<Session>> {
    Ok(Json(state.store.set_session_peers(
        &p.workspace_id,
        &p.session_id,
        &peers,
    )?))
}

async fn remove_session_peers(
    State(state): State<AppState>,
    Path(p): Path<SessionPath>,
    Json(peers): Json<Vec<String>>,
) -> ApiResult<Json<Session>> {
    Ok(Json(state.store.remove_session_peers(
        &p.workspace_id,
        &p.session_id,
        &peers,
    )?))
}

async fn get_session_peer_config(
    State(state): State<AppState>,
    Extension(jwt): Extension<JwtParams>,
    Path(p): Path<SessionPeerPath>,
) -> ApiResult<Json<SessionPeerConfig>> {
    // Python get_peer_config: peer-scoped JWT may only read its own config.
    if jwt.p.as_deref().is_some_and(|peer| peer != p.peer_id) {
        return Err(ApiError::new(
            StatusCode::UNAUTHORIZED,
            "JWT not permissioned for this resource",
        ));
    }
    Ok(Json(state.store.get_session_peer_config(
        &p.workspace_id,
        &p.session_id,
        &p.peer_id,
    )?))
}

async fn set_session_peer_config(
    State(state): State<AppState>,
    Path(p): Path<SessionPeerPath>,
    Json(cfg): Json<SessionPeerConfig>,
) -> ApiResult<StatusCode> {
    state.store.set_session_peer_config(
        &p.workspace_id,
        &p.session_id,
        &p.peer_id,
        cfg,
    )?;
    Ok(StatusCode::NO_CONTENT)
}

// --- messages ---

async fn create_messages(
    State(state): State<AppState>,
    Path(p): Path<SessionPath>,
    Json(body): Json<MessageBatchCreate>,
) -> ApiResult<(StatusCode, Json<Vec<Message>>)> {
    let created = state
        .store
        .add_messages(&p.workspace_id, &p.session_id, body.messages)?;
    enqueue_for_messages(&state, &p.workspace_id, &p.session_id, &created);
    kick_deriver(&state);
    maybe_embed_messages(&state, &created);
    if state.metrics_enabled {
        state
            .metrics
            .record_messages_created(&p.workspace_id, created.len() as u64);
    }
    Ok((StatusCode::CREATED, Json(created)))
}

async fn list_messages(
    State(state): State<AppState>,
    Path(p): Path<SessionPath>,
    headers: HeaderMap,
    Query(q): Query<HashMap<String, String>>,
    body: Option<Json<FilterBody>>,
) -> ApiResult<Json<Page<Message>>> {
    let (page, size, reverse) = page_params(&headers, &q)?;
    let filters = body.and_then(|b| b.0.filters);
    Ok(Json(state.store.list_messages(
        &p.workspace_id,
        &p.session_id,
        filters.as_ref(),
        page,
        size,
        reverse,
    )?))
}

async fn get_message(
    State(state): State<AppState>,
    Path(p): Path<MessagePath>,
) -> ApiResult<Json<Message>> {
    Ok(Json(state.store.get_message(
        &p.workspace_id,
        &p.session_id,
        &p.message_id,
    )?))
}

async fn update_message(
    State(state): State<AppState>,
    Path(p): Path<MessagePath>,
    Json(body): Json<MessageUpdate>,
) -> ApiResult<Json<Message>> {
    Ok(Json(state.store.update_message(
        &p.workspace_id,
        &p.session_id,
        &p.message_id,
        body,
    )?))
}

async fn upload_messages(
    State(state): State<AppState>,
    Path(p): Path<SessionPath>,
    mut multipart: Multipart,
) -> ApiResult<(StatusCode, Json<Vec<Message>>)> {
    let mut peer_id = String::new();
    let mut text = String::new();
    let mut metadata: Option<Value> = None;
    let mut created_at: Option<chrono::DateTime<chrono::Utc>> = None;
    while let Some(field) = multipart
        .next_field()
        .await
        .map_err(|e| ApiError::new(StatusCode::BAD_REQUEST, e.to_string()))?
    {
        let name = field.name().unwrap_or("").to_string();
        match name.as_str() {
            "peer_id" => {
                peer_id = field
                    .text()
                    .await
                    .map_err(|e| ApiError::new(StatusCode::BAD_REQUEST, e.to_string()))?;
            }
            "metadata" => {
                let raw = field
                    .text()
                    .await
                    .map_err(|e| ApiError::new(StatusCode::BAD_REQUEST, e.to_string()))?;
                metadata = serde_json::from_str(&raw).ok();
            }
            "created_at" => {
                let raw = field
                    .text()
                    .await
                    .map_err(|e| ApiError::new(StatusCode::BAD_REQUEST, e.to_string()))?;
                let raw = raw.trim();
                if !raw.is_empty() {
                    created_at = chrono::DateTime::parse_from_rfc3339(raw)
                        .ok()
                        .map(|d| d.with_timezone(&chrono::Utc));
                }
            }
            "file" | "content" => {
                let ctype = field.content_type().map(|s| s.to_string());
                let bytes = field
                    .bytes()
                    .await
                    .map_err(|e| ApiError::new(StatusCode::BAD_REQUEST, e.to_string()))?;
                if bytes.len() as i64 > state.max_file_size {
                    return Err(ApiError::new(
                        StatusCode::PAYLOAD_TOO_LARGE,
                        format!(
                            "File size ({} bytes) exceeds maximum allowed size ({} bytes)",
                            bytes.len(),
                            state.max_file_size
                        ),
                    ));
                }
                text = extract_upload_text(ctype.as_deref(), &bytes)?;
            }
            _ => {}
        }
    }
    if peer_id.is_empty() {
        return Err(pydantic_422(
            "value_error",
            json!(["body", "peer_id"]),
            "peer_id is required",
            json!(peer_id),
        ));
    }
    let chunks = chunk_text(&text, files::CHUNK_CHARS);
    if chunks.is_empty() {
        return Err(pydantic_422(
            "value_error",
            json!(["body", "file"]),
            "file produced no text",
            json!(text),
        ));
    }
    let messages: Vec<MessageCreate> = chunks
        .into_iter()
        .map(|content| MessageCreate {
            content,
            peer_id: peer_id.clone(),
            metadata: metadata.clone(),
            configuration: None,
            created_at,
        })
        .collect();
    let created = state
        .store
        .add_messages(&p.workspace_id, &p.session_id, messages)?;
    enqueue_for_messages(&state, &p.workspace_id, &p.session_id, &created);
    kick_deriver(&state);
    maybe_embed_messages(&state, &created);
    if state.metrics_enabled {
        state
            .metrics
            .record_messages_created(&p.workspace_id, created.len() as u64);
    }
    Ok((StatusCode::CREATED, Json(created)))
}

// --- conclusions ---

#[derive(Deserialize, Default)]
struct ConclusionListBody {
    #[serde(default)]
    filters: Option<Value>,
}

async fn add_conclusions(
    State(state): State<AppState>,
    Path(p): Path<WsPath>,
    Json(body): Json<ConclusionBatchCreate>,
) -> ApiResult<(StatusCode, Json<Vec<Conclusion>>)> {
    let created = state.store.add_conclusions(&p.workspace_id, body.conclusions)?;
    crate::maybe_embed_conclusions(&state, &created);
    Ok((StatusCode::CREATED, Json(created)))
}

async fn list_conclusions(
    State(state): State<AppState>,
    Path(p): Path<WsPath>,
    headers: HeaderMap,
    Query(q): Query<HashMap<String, String>>,
    body: Option<Json<ConclusionListBody>>,
) -> ApiResult<Json<Page<Conclusion>>> {
    let (page, size, reverse) = page_params(&headers, &q)?;
    let filters = body.and_then(|b| b.0.filters);
    let mut items = state.store.all_conclusions(&p.workspace_id, None, None, None)?;
    items = honcho_core::apply_conclusions(items, filters.as_ref())?;
    // Python get_documents: created_at DESC, no secondary key. Equal timestamps
    // keep insert/rowid (postgres heap). A full reverse() of rowid is reverse-JSON
    // (ident13 HTTP list).
    if reverse {
        items.sort_by(|a, b| a.created_at.cmp(&b.created_at));
    } else {
        items.sort_by(|a, b| b.created_at.cmp(&a.created_at));
    }
    Ok(Json(Page::from_vec(items, page, size)))
}

async fn query_conclusions(
    State(state): State<AppState>,
    Path(p): Path<WsPath>,
    Json(body): Json<ConclusionQuery>,
) -> ApiResult<Json<Vec<Conclusion>>> {
    let observer = body
        .filters
        .as_ref()
        .and_then(|v| v.get("observer_id").or_else(|| v.get("observer")))
        .and_then(|v| v.as_str());
    let observed = body
        .filters
        .as_ref()
        .and_then(|v| v.get("observed_id").or_else(|| v.get("observed")))
        .and_then(|v| v.as_str());
    if observer.map(|s| s.is_empty()).unwrap_or(true)
        || observed.map(|s| s.is_empty()).unwrap_or(true)
    {
        return Err(pydantic_422(
            "value_error",
            json!(["body", "filters"]),
            "observer and observed must be specified for semantic search. Pass them inside the 'filters' object, e.g. {\"query\": \"...\", \"filters\": {\"observer\": \"alice\", \"observed\": \"bob\"}}. Both 'observer'/'observer_id' and 'observed'/'observed_id' are accepted.",
            body.filters.clone().unwrap_or(json!(null)),
        ));
    }
    let mut items = state
        .store
        .all_conclusions(&p.workspace_id, observer, observed, None)?;
    items = honcho_core::apply_conclusions(items, body.filters.as_ref())?;
    let qemb = resolve_query_embedding(&state, &body.query).await;
    let ids: Vec<String> = items.iter().map(|c| c.id.clone()).collect();
    let contents: Vec<String> = items.iter().map(|c| c.content.clone()).collect();
    let mut embeddings: Vec<Option<Vec<f32>>> = Vec::with_capacity(items.len());
    for c in &items {
        embeddings.push(state.store.conclusion_embedding(&c.id).ok().flatten());
    }
    let ranked_ids = rank_documents_hybrid(
        &body.query,
        &ids,
        &contents,
        &embeddings,
        qemb.as_deref(),
        body.distance,
        body.top_k.max(1) as usize,
    );
    let mut by_id: std::collections::HashMap<String, Conclusion> =
        items.into_iter().map(|c| (c.id.clone(), c)).collect();
    let out: Vec<Conclusion> = ranked_ids
        .into_iter()
        .filter_map(|id| by_id.remove(&id))
        .collect();
    Ok(Json(out))
}

async fn resolve_query_embedding(state: &AppState, query: &str) -> Option<Vec<f32>> {
    if let Some(v) = state.test_query_embedding.clone() {
        return Some(v);
    }
    if !state.embed_messages {
        return None;
    }
    let backend = crate::state_embed_backend(state)?;
    crate::llm::embed_with(&backend, query).await.ok()
}

async fn delete_conclusion(
    State(state): State<AppState>,
    Path(p): Path<ConclusionPath>,
) -> ApiResult<StatusCode> {
    state.store.delete_conclusion(&p.workspace_id, &p.conclusion_id)?;
    Ok(StatusCode::NO_CONTENT)
}

fn status_created(created: bool) -> StatusCode {
    if created {
        StatusCode::CREATED
    } else {
        StatusCode::OK
    }
}

fn resolve_scope(
    state: &AppState,
    workspace_id: &str,
    scope: Option<&ScopeOption>,
) -> ApiResult<Option<Vec<String>>> {
    let Some(scope) = scope else {
        return Ok(None);
    };
    let names = scope.names();
    if names.is_empty() {
        return Ok(Some(Vec::new()));
    }
    let sessions = state.store.resolve_scope_sessions(workspace_id, &names)?;
    Ok(Some(sessions))
}

fn sse_delta_event(chunk: &str) -> Event {
    Event::default().data(
        serde_json::json!({"delta": {"content": chunk}, "done": false}).to_string(),
    )
}

fn sse_done_event() -> Event {
    Event::default().data(serde_json::json!({"done": true}).to_string())
}

/// Word/token-sized pieces so local/complete-then-stream paths emit many SSE frames.
fn token_chunks(content: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut buf = String::new();
    for ch in content.chars() {
        buf.push(ch);
        if ch.is_whitespace() && !buf.trim().is_empty() {
            out.push(std::mem::take(&mut buf));
        }
    }
    if !buf.is_empty() {
        out.push(buf);
    }
    out
}

struct SseDeltaStream {
    rx: tokio::sync::mpsc::Receiver<String>,
    done: bool,
}

impl Stream for SseDeltaStream {
    type Item = Result<Event, Infallible>;

    fn poll_next(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        let this = self.get_mut();
        if this.done {
            return Poll::Ready(None);
        }
        match Pin::new(&mut this.rx).poll_recv(cx) {
            Poll::Ready(Some(chunk)) => Poll::Ready(Some(Ok(sse_delta_event(&chunk)))),
            Poll::Ready(None) => {
                this.done = true;
                Poll::Ready(Some(Ok(sse_done_event())))
            }
            Poll::Pending => Poll::Pending,
        }
    }
}

/// Live axum SSE body: mpsc of content deltas, `done: true` when the sender drops.
fn sse_channel() -> (tokio::sync::mpsc::Sender<String>, Response) {
    let (tx, rx) = tokio::sync::mpsc::channel::<String>(64);
    (
        tx,
        Sse::new(SseDeltaStream { rx, done: false }).into_response(),
    )
}

fn sse_token_stream(content: String) -> Response {
    let (tx, resp) = sse_channel();
    tokio::spawn(async move {
        for piece in token_chunks(&content) {
            if tx.send(piece).await.is_err() {
                break;
            }
        }
    });
    resp
}

fn json_chat(content: String) -> Response {
    Json(DialecticResponse {
        content: if content.trim().is_empty() {
            None
        } else {
            Some(content)
        },
    })
    .into_response()
}

async fn search_messages_compat(
    state: &AppState,
    workspace_id: &str,
    session_id: Option<&str>,
    peer_id: Option<&str>,
    body: MessageSearchOptions,
) -> ApiResult<Json<Vec<Message>>> {
    let allow = resolve_scope(state, workspace_id, body.scope.as_ref())?;
    let max_distance = body.max_distance.or(body.distance);
    let limit = body.limit.max(1);
    let oversample = limit * 2;
    let lexical = state.store.search_messages(
        workspace_id,
        &body.query,
        session_id,
        peer_id,
        oversample,
        allow.as_deref(),
        body.filters.as_ref(),
    )?;

    let mut semantic: Option<Vec<Message>> = None;
    if state.embed_messages {
        if let Some(backend) = crate::state_embed_backend(state) {
            if let Ok(qemb) = crate::llm::embed_with(&backend, &body.query).await {
                semantic = state.store.search_messages_by_embedding(
                    workspace_id,
                    &qemb,
                    session_id,
                    peer_id,
                    oversample,
                    allow.as_deref(),
                    max_distance,
                    body.filters.as_ref(),
                )?;
            }
        }
    }

    if let Some(sem) = semantic {
        if !sem.is_empty() {
            let fused_ids = reciprocal_rank_fusion(
                &[
                    sem.iter().map(|m| m.id.clone()).collect(),
                    lexical.iter().map(|m| m.id.clone()).collect(),
                ],
                RRF_K,
                limit as usize,
            );
            let mut by_id = std::collections::HashMap::new();
            for m in sem.into_iter().chain(lexical) {
                by_id.entry(m.id.clone()).or_insert(m);
            }
            let out: Vec<Message> = fused_ids
                .into_iter()
                .filter_map(|id| by_id.remove(&id))
                .collect();
            return Ok(Json(out));
        }
    }
    Ok(Json(lexical.into_iter().take(limit as usize).collect()))
}

fn maybe_embed_messages(state: &AppState, messages: &[Message]) {
    if !state.embed_messages || messages.is_empty() {
        return;
    }
    let Some(backend) = crate::state_embed_backend(state) else {
        return;
    };
    let store = state.store.clone();
    let pairs: Vec<(String, String)> = messages
        .iter()
        .map(|m| (m.id.clone(), m.content.clone()))
        .collect();
    // Python `embed_now` awaits `simple_batch_embed` before returning.
    crate::llm::block_on(async move {
        let texts: Vec<String> = pairs.iter().map(|(_, c)| c.clone()).collect();
        if let Ok(embs) = crate::llm::embed_many(&backend, &texts).await {
            for ((id, _), emb) in pairs.iter().zip(embs.into_iter()) {
                let _ = store.upsert_message_embedding(id, &emb);
            }
        }
    });
}


struct DialecticPrep {
    provider: crate::llm::ChatProvider,
    messages: Vec<Value>,
    tools: Vec<Value>,
    ctx: crate::agent_tools::ToolContext,
    max_output_tokens: u32,
    max_tool_iterations: u32,
}

fn dialectic_llm_prep(
    state: &AppState,
    provider: crate::llm::ChatProvider,
    workspace_id: &str,
    observer: Option<&str>,
    observed: Option<&str>,
    session: Option<&str>,
    allow: &Option<Vec<String>>,
    messages: &[Message],
    opts: &DialecticOptions,
) -> DialecticPrep {
    let workspace_mode = observer.is_none();
    let level = state.models.dialectic_level(opts.reasoning_level.as_deref());
    let provider = provider.with_model(&level.model);
    let obs = observer.unwrap_or("");
    let obd = observed.unwrap_or(obs);

    let observer_card = if obs.is_empty() {
        None
    } else {
        state.store.get_peer_card(workspace_id, obs, obs).ok().flatten()
    };
    let observed_card = if obd.is_empty() {
        None
    } else {
        state
            .store
            .get_peer_card(workspace_id, if obs.is_empty() { obd } else { obs }, obd)
            .ok()
            .flatten()
    };

    let mut system = if workspace_mode {
        crate::prompts::dialectic::workspace_agent_system_prompt().to_string()
    } else {
        crate::prompts::dialectic::agent_system_prompt(
            obs,
            obd,
            observer_card.as_deref(),
            observed_card.as_deref(),
        )
    };
    if session.is_some() && !messages.is_empty() {
        let formatted = crate::prompts::format_messages(messages);
        if !formatted.is_empty() {
            system.push_str(&crate::prompts::dialectic::session_history_section(&formatted));
        }
    }

    let minimal = opts
        .reasoning_level
        .as_deref()
        .map(|s| s.eq_ignore_ascii_case("minimal"))
        .unwrap_or(false);
    let mut tools = if workspace_mode {
        if minimal {
            crate::prompts::tools::workspace_tools_minimal()
        } else {
            crate::prompts::tools::workspace_dialectic_tools()
        }
    } else if minimal {
        crate::prompts::tools::dialectic_tools_minimal()
    } else {
        crate::prompts::tools::dialectic_tools()
    };
    if allow.is_some() {
        tools.retain(|t| {
            t.pointer("/function/name")
                .and_then(|n| n.as_str())
                != Some("get_reasoning_chain")
        });
    }

    let ctx = crate::agent_tools::ToolContext {
        store: state.store.clone(),
        workspace_id: workspace_id.to_string(),
        observer: obs.to_string(),
        observed: obd.to_string(),
        session_id: session.map(|s| s.to_string()),
        session_allowlist: allow.clone(),
        workspace_mode,
        include_observation_ids: false,
        embed: crate::agent_tools::ToolEmbed::from_state(state),
    };

    let prefetch_k = if minimal { 10 } else { 25 };
    let mut user_content = format!("Query: {}", opts.query);
    if !workspace_mode {
        if let Some(pre) = crate::agent_tools::prefetch_observations(&ctx, &opts.query, prefetch_k) {
            user_content = format!(
                "Query: {}\n\n## Relevant Observations (prefetched)\n{}\n\n{}",
                opts.query,
                crate::prompts::dialectic::prefetch_intro(),
                pre
            );
        }
    } else {
        let stats = crate::agent_tools::execute_tool(
            &ctx,
            "get_workspace_stats",
            &serde_json::json!({}),
        );
        if !stats.starts_with("Unknown tool") && !stats.starts_with("ERROR") {
            user_content = format!(
                "Query: {}\n\n## Workspace overview (prefetched)\n{}",
                opts.query, stats
            );
        }
    }

    let llm_messages = vec![
        serde_json::json!({"role": "system", "content": system}),
        serde_json::json!({"role": "user", "content": user_content}),
    ];
    DialecticPrep {
        provider,
        messages: llm_messages,
        tools,
        ctx,
        max_output_tokens: level.max_output_tokens,
        max_tool_iterations: level.max_tool_iterations,
    }
}

async fn dialectic_llm_chat(
    state: &AppState,
    provider: crate::llm::ChatProvider,
    workspace_id: &str,
    observer: Option<&str>,
    observed: Option<&str>,
    session: Option<&str>,
    allow: &Option<Vec<String>>,
    messages: &[Message],
    opts: &DialecticOptions,
) -> Result<String, String> {
    let prep = dialectic_llm_prep(
        state,
        provider,
        workspace_id,
        observer,
        observed,
        session,
        allow,
        messages,
        opts,
    );
    crate::llm::complete_tool_loop(
        &prep.provider,
        prep.messages,
        &prep.tools,
        Some(prep.max_output_tokens),
        prep.max_tool_iterations,
        &prep.ctx,
        Some("auto"),
    )
    .await
}

async fn dialectic_chat(

    state: &AppState,
    workspace_id: &str,
    observer: Option<&str>,
    opts: DialecticOptions,
) -> ApiResult<Response> {
    if state.metrics_enabled {
        state.metrics.record_dialectic_call(
            workspace_id,
            opts.reasoning_level.as_deref().unwrap_or("low"),
        );
    }
    let allow = resolve_scope(state, workspace_id, opts.scope.as_ref())?;
    let session = opts.session_id.as_deref();
    let mut messages = state.store.all_messages(workspace_id, session, None)?;
    if let Some(ref allow) = allow {
        let set: std::collections::HashSet<&str> = allow.iter().map(|s| s.as_str()).collect();
        messages.retain(|m| set.contains(m.session_id.as_str()));
    }
    messages = messages_for_chat(state, workspace_id, observer, messages);
    let observed = opts
        .target
        .clone()
        .or_else(|| observer.map(|s| s.to_string()));
    let conclusions = state.store.all_conclusions(
        workspace_id,
        observer,
        observed.as_deref(),
        session,
    )?;
    let representation = if let (Some(obs), Some(obd)) = (observer, observed.as_deref()) {
        ensure_representation(state, workspace_id, obs, obd, session)?
    } else {
        let mut r = String::new();
        for c in &conclusions {
            if !r.is_empty() {
                r.push('\n');
            }
            r.push_str(&c.content);
        }
        if r.is_empty() && state.local_deriver {
            r = state.deriver.summarize(&messages);
        }
        r
    };

    if state.local_deriver {
        let content = state
            .deriver
            .chat(&opts.query, &representation, &messages, &conclusions);
        return Ok(if opts.stream {
            sse_token_stream(content)
        } else {
            json_chat(content)
        });
    }

    if let Some(provider) = crate::llm::select_chat_provider(
        state.openai_api_key.as_deref(),
        state.anthropic_api_key.as_deref(),
        state.gemini_api_key.as_deref(),
        state.openai_base_url.as_deref(),
        state.anthropic_base_url.as_deref(),
        state.gemini_base_url.as_deref(),
    ) {
        if opts.stream {
            let prep = dialectic_llm_prep(
                state,
                provider,
                workspace_id,
                observer,
                observed.as_deref(),
                session,
                &allow,
                &messages,
                &opts,
            );
            match prep.provider {
                crate::llm::ChatProvider::OpenAi {
                    api_key,
                    model,
                    base_url,
                } => {
                    let (tx, resp) = sse_channel();
                    let max_tokens = Some(prep.max_output_tokens);
                    let max_iters = prep.max_tool_iterations;
                    let llm_messages = prep.messages;
                    let tools = prep.tools;
                    let ctx = prep.ctx;
                    tokio::spawn(async move {
                        let _ = crate::llm::openai_tool_loop_then_stream(
                            &api_key,
                            &model,
                            &base_url,
                            llm_messages,
                            &tools,
                            max_tokens,
                            max_iters,
                            &ctx,
                            tx,
                            Some("auto"),
                        )
                        .await;
                    });
                    return Ok(resp);
                }
                crate::llm::ChatProvider::Anthropic {
                    api_key,
                    model,
                    base_url,
                } => {
                    let (tx, resp) = sse_channel();
                    let max_tokens = Some(prep.max_output_tokens);
                    let max_iters = prep.max_tool_iterations;
                    let llm_messages = prep.messages;
                    let tools = prep.tools;
                    let ctx = prep.ctx;
                    tokio::spawn(async move {
                        let _ = crate::llm::anthropic_tool_loop_then_stream(
                            &api_key,
                            &model,
                            &base_url,
                            llm_messages,
                            &tools,
                            max_tokens,
                            max_iters,
                            &ctx,
                            tx,
                            Some("auto"),
                        )
                        .await;
                    });
                    return Ok(resp);
                }
                crate::llm::ChatProvider::Gemini {
                    api_key,
                    model,
                    base_url,
                } => {
                    let (tx, resp) = sse_channel();
                    let max_tokens = Some(prep.max_output_tokens);
                    let max_iters = prep.max_tool_iterations;
                    let llm_messages = prep.messages;
                    let tools = prep.tools;
                    let ctx = prep.ctx;
                    tokio::spawn(async move {
                        let _ = crate::llm::gemini_tool_loop_then_stream(
                            &api_key,
                            &model,
                            &base_url,
                            llm_messages,
                            &tools,
                            max_tokens,
                            max_iters,
                            &ctx,
                            tx,
                            Some("auto"),
                        )
                        .await;
                    });
                    return Ok(resp);
                }
            }
        }
        let content = match dialectic_llm_chat(
            state,
            provider,
            workspace_id,
            observer,
            observed.as_deref(),
            session,
            &allow,
            &messages,
            &opts,
        )
        .await
        {
            Ok(c) => c,
            Err(_) => {
                return Err(ApiError::new(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    "An unexpected error occurred",
                ));
            }
        };
        return Ok(json_chat(content));
    }

    Err(ApiError::new(
        StatusCode::INTERNAL_SERVER_ERROR,
        "An unexpected error occurred",
    ))
}

async fn metrics(State(state): State<AppState>) -> Response {
    if !state.metrics_enabled {
        // Python metrics_endpoint: Response("Metrics are disabled", status_code=404)
        return (StatusCode::NOT_FOUND, "Metrics are disabled").into_response();
    }
    (
        [(header::CONTENT_TYPE, "text/plain; version=0.0.4; charset=utf-8")],
        state.metrics.render(),
    )
        .into_response()
}

async fn create_key(
    State(state): State<AppState>,
    Query(q): Query<KeyQuery>,
) -> ApiResult<Json<Value>> {
    if !state.use_auth {
        return Err(ApiError::new(StatusCode::METHOD_NOT_ALLOWED, "Feature is disabled"));
    }
    if q.workspace_id.is_none() && q.peer_id.is_none() && q.session_id.is_none() {
        return Err(pydantic_422(
            "value_error",
            json!(["query"]),
            "At least one of workspace_id, peer_id, or session_id must be provided",
            json!(null),
        ));
    }
    if (q.peer_id.is_some() || q.session_id.is_some()) && q.workspace_id.is_none() {
        return Err(pydantic_422(
            "value_error",
            json!(["query", "workspace_id"]),
            "workspace_id is required when scoping a key to a peer or session",
            json!(null),
        ));
    }
    let secret = state
        .jwt_secret
        .as_deref()
        .ok_or_else(|| ApiError::new(StatusCode::UNAUTHORIZED, "AUTH_JWT_SECRET is not configured"))?;
    let mut payload = json!({"t": chrono::Utc::now().format("%Y-%m-%dT%H:%M:%SZ").to_string()});
    if let Some(w) = q.workspace_id {
        payload["w"] = json!(w);
    }
    if let Some(p) = q.peer_id {
        payload["p"] = json!(p);
    }
    if let Some(s) = q.session_id {
        payload["s"] = json!(s);
    }
    if let Some(exp) = q.expires_at {
        payload["exp"] = json!(exp);
    }
    let key = crate::issue_hs256_jwt(secret, &payload);
    Ok(Json(json!({"key": key})))
}

async fn schedule_dream(
    State(state): State<AppState>,
    Path(p): Path<WsPath>,
    body: Option<Json<ScheduleDreamRequest>>,
) -> Response {
    let body = body.map(|b| b.0).unwrap_or_default();
    let mut errors: Vec<Value> = Vec::new();
    if body.observer.as_deref().unwrap_or("").is_empty() {
        errors.push(json!({
            "type": "missing",
            "loc": ["body", "observer"],
            "msg": "Field required",
        }));
    }
    match body.dream_type.as_deref() {
        None | Some("") => {
            errors.push(json!({
                "type": "missing",
                "loc": ["body", "dream_type"],
                "msg": "Field required",
            }));
        }
        Some("omni") | Some("card_refresh") => {}
        Some(other) => {
            errors.push(json!({
                "type": "enum",
                "loc": ["body", "dream_type"],
                "msg": "Input should be 'omni' or 'card_refresh'",
                "input": other,
                "ctx": {"expected": "'omni' or 'card_refresh'"},
            }));
        }
    }
    if !errors.is_empty() {
        return (StatusCode::UNPROCESSABLE_ENTITY, Json(json!({"detail": errors}))).into_response();
    }
    if !state.dream_enabled {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({"detail": "Dreams are not enabled in the system configuration"})),
        )
            .into_response();
    }
    let observer = body.observer.clone().unwrap_or_default();
    let observed = body
        .observed
        .clone()
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| observer.clone());
    let dream_type = body.dream_type.clone().unwrap_or_default();
    let session = body.session_id.clone().filter(|s| !s.is_empty());
    let payload = json!({
        "task_type": "dream",
        "dream_type": dream_type,
        "observer": observer,
        "observed": observed,
        "session_name": session,
        "rebuild": body.rebuild,
        "trigger_reason": "manual",
        "delay_reason": "immediate",
    });
    let _ = state.store.enqueue_available(
        &p.workspace_id,
        session.as_deref(),
        Some(&observer),
        Some(&observed),
        TaskType::Dream,
        Some(&payload),
        Some(now()),
    );
    kick_deriver(&state);
    StatusCode::NO_CONTENT.into_response()
}

async fn get_or_create_scope(
    State(state): State<AppState>,
    Path(p): Path<WsPath>,
    Json(body): Json<ScopeCreate>,
) -> ApiResult<(StatusCode, Json<Scope>)> {
    let created = state.store.get_or_create_scope(&p.workspace_id, body)?;
    Ok((status_created(created.created), Json(created.resource)))
}

async fn list_scopes(
    State(state): State<AppState>,
    Path(p): Path<WsPath>,
    headers: HeaderMap,
    Query(q): Query<HashMap<String, String>>,
) -> ApiResult<Json<Page<Scope>>> {
    let (page, size, reverse) = page_params(&headers, &q)?;
    Ok(Json(state.store.list_scopes(&p.workspace_id, page, size, reverse)?))
}

async fn list_scopes_get(
    state: State<AppState>,
    path: Path<WsPath>,
    headers: HeaderMap,
    query: Query<HashMap<String, String>>,
) -> ApiResult<Json<Page<Scope>>> {
    list_scopes(state, path, headers, query).await
}

async fn get_scope(
    State(state): State<AppState>,
    Path(p): Path<ScopePath>,
) -> ApiResult<Json<Scope>> {
    Ok(Json(state.store.get_scope(&p.workspace_id, &p.scope_id)?))
}

async fn add_scope_sessions(
    State(state): State<AppState>,
    Path(p): Path<ScopePath>,
    Json(body): Json<ScopeSessionsAdd>,
) -> ApiResult<StatusCode> {
    state
        .store
        .add_sessions_to_scope(&p.workspace_id, &p.scope_id, &body.session_ids)?;
    // Python enqueue_scope_backfill: copy explicit self-collection documents into
    // the scope peer's collection, then status.docs_copied is the real count.
    for sid in &body.session_ids {
        let msgs = state
            .store
            .all_messages(&p.workspace_id, Some(sid), None)
            .unwrap_or_default();
        if msgs.is_empty() {
            continue;
        }
        let _ = backfill_scope_session(&state, &p.workspace_id, &p.scope_id, sid);
    }
    kick_deriver(&state);
    Ok(StatusCode::NO_CONTENT)
}

async fn list_scope_sessions(
    State(state): State<AppState>,
    Path(p): Path<ScopePath>,
    headers: HeaderMap,
    Query(q): Query<HashMap<String, String>>,
) -> ApiResult<Json<Page<Session>>> {
    let (page, size, reverse) = page_params(&headers, &q)?;
    Ok(Json(state.store.list_scope_sessions(
        &p.workspace_id,
        &p.scope_id,
        page,
        size,
        reverse,
    )?))
}

async fn remove_scope_session(
    State(state): State<AppState>,
    Path(p): Path<ScopeSessionPath>,
) -> ApiResult<StatusCode> {
    // Python crud/scope.remove_session_from_scope: end membership immediately,
    // enqueue scope_removal, return 204 without waiting for document purge.
    state
        .store
        .remove_session_from_scope(&p.workspace_id, &p.scope_id, &p.session_id)?;
    let scope_peer = format!("scope.{}", p.scope_id);
    let payload = json!({
        "task_type": "scope_removal",
        "deletion_type": "scope_removal",
        "scope_peer": scope_peer,
        "session_name": p.session_id,
        "resource_id": p.session_id,
        "scope_id": p.scope_id,
    });
    state.store.enqueue_available(
        &p.workspace_id,
        Some(&p.session_id),
        Some(&scope_peer),
        None,
        TaskType::Deletion,
        Some(&payload),
        Some(now()),
    )?;
    Ok(StatusCode::NO_CONTENT)
}

async fn scope_status(
    State(state): State<AppState>,
    Path(p): Path<ScopePath>,
) -> ApiResult<Json<ScopeStatus>> {
    Ok(Json(state.store.scope_status(&p.workspace_id, &p.scope_id)?))
}

async fn get_or_create_webhook(
    State(state): State<AppState>,
    Path(p): Path<WsPath>,
    Json(body): Json<WebhookEndpointCreate>,
) -> ApiResult<(StatusCode, Json<WebhookEndpoint>)> {
    let listed = state.store.list_webhooks(&p.workspace_id, 1, 100)?;
    let exists = listed.items.iter().any(|w| w.url == body.url);
    if !exists && listed.total >= state.webhook_max_workspace_limit {
        return Err(ApiError::new(
            StatusCode::CONFLICT,
            format!(
                "Maximum number of webhook endpoints ({}) reached for this workspace.",
                state.webhook_max_workspace_limit
            ),
        ));
    }
    let created = state.store.get_or_create_webhook(&p.workspace_id, body)?;
    Ok((status_created(created.created), Json(created.resource)))
}

async fn list_webhooks(
    State(state): State<AppState>,
    Path(p): Path<WsPath>,
    headers: HeaderMap,
    Query(q): Query<HashMap<String, String>>,
) -> ApiResult<Json<Page<WebhookEndpoint>>> {
    let (page, size, reverse) = page_params(&headers, &q)?;
    let mut listed = state.store.list_webhooks(&p.workspace_id, page, size)?;
    if reverse {
        listed.items.reverse();
    }
    Ok(Json(listed))
}

async fn delete_webhook(
    State(state): State<AppState>,
    Path(p): Path<WebhookPath>,
) -> ApiResult<StatusCode> {
    state.store.delete_webhook(&p.workspace_id, &p.endpoint_id)?;
    Ok(StatusCode::NO_CONTENT)
}

async fn test_webhook(State(state): State<AppState>, Path(p): Path<WsPath>) -> StatusCode {
    webhooks::enqueue_event(
        &state,
        &p.workspace_id,
        "test.event",
        json!({"workspace_id": p.workspace_id}),
    );
    kick_deriver(&state);
    StatusCode::OK
}
