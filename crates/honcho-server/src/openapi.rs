//! FastAPI-compatible OpenAPI mounts: `/openapi.json`, `/docs`, `/redoc`.
//!
//! Spec is built from the same v3 path table as `routes::router()`.

use axum::http::header;
use axum::response::{Html, IntoResponse, Response};
use axum::Json;
use serde_json::{json, Value};

pub fn honcho_version() -> String {
    std::env::var("HONCHO_VERSION")
        .ok()
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| env!("CARGO_PKG_VERSION").to_string())
}

const ROUTE_TABLE: &[(&str, &str)] = &[
    ("get", "/health"),
    ("get", "/metrics"),
    ("get", "/openapi.json"),
    ("get", "/docs"),
    ("get", "/redoc"),
    ("post", "/v3/keys"),
    ("post", "/v3/workspaces"),
    ("post", "/v3/workspaces/list"),
    ("put", "/v3/workspaces/{workspace_id}"),
    ("delete", "/v3/workspaces/{workspace_id}"),
    ("post", "/v3/workspaces/{workspace_id}/search"),
    ("get", "/v3/workspaces/{workspace_id}/queue/status"),
    ("post", "/v3/workspaces/{workspace_id}/chat"),
    ("post", "/v3/workspaces/{workspace_id}/schedule_dream"),
    ("post", "/v3/workspaces/{workspace_id}/peers"),
    ("post", "/v3/workspaces/{workspace_id}/peers/list"),
    ("put", "/v3/workspaces/{workspace_id}/peers/{peer_id}"),
    ("post", "/v3/workspaces/{workspace_id}/peers/{peer_id}/sessions"),
    ("post", "/v3/workspaces/{workspace_id}/peers/{peer_id}/chat"),
    ("post", "/v3/workspaces/{workspace_id}/peers/{peer_id}/representation"),
    ("get", "/v3/workspaces/{workspace_id}/peers/{peer_id}/card"),
    ("put", "/v3/workspaces/{workspace_id}/peers/{peer_id}/card"),
    ("get", "/v3/workspaces/{workspace_id}/peers/{peer_id}/context"),
    ("post", "/v3/workspaces/{workspace_id}/peers/{peer_id}/search"),
    ("post", "/v3/workspaces/{workspace_id}/sessions"),
    ("post", "/v3/workspaces/{workspace_id}/sessions/list"),
    ("put", "/v3/workspaces/{workspace_id}/sessions/{session_id}"),
    ("delete", "/v3/workspaces/{workspace_id}/sessions/{session_id}"),
    ("post", "/v3/workspaces/{workspace_id}/sessions/{session_id}/clone"),
    ("get", "/v3/workspaces/{workspace_id}/sessions/{session_id}/context"),
    ("get", "/v3/workspaces/{workspace_id}/sessions/{session_id}/summaries"),
    ("post", "/v3/workspaces/{workspace_id}/sessions/{session_id}/search"),
    ("get", "/v3/workspaces/{workspace_id}/sessions/{session_id}/peers"),
    ("post", "/v3/workspaces/{workspace_id}/sessions/{session_id}/peers"),
    ("put", "/v3/workspaces/{workspace_id}/sessions/{session_id}/peers"),
    ("delete", "/v3/workspaces/{workspace_id}/sessions/{session_id}/peers"),
    ("get", "/v3/workspaces/{workspace_id}/sessions/{session_id}/peers/{peer_id}/config"),
    ("put", "/v3/workspaces/{workspace_id}/sessions/{session_id}/peers/{peer_id}/config"),
    ("post", "/v3/workspaces/{workspace_id}/sessions/{session_id}/messages"),
    ("post", "/v3/workspaces/{workspace_id}/sessions/{session_id}/messages/list"),
    ("post", "/v3/workspaces/{workspace_id}/sessions/{session_id}/messages/upload"),
    ("get", "/v3/workspaces/{workspace_id}/sessions/{session_id}/messages/{message_id}"),
    ("put", "/v3/workspaces/{workspace_id}/sessions/{session_id}/messages/{message_id}"),
    ("post", "/v3/workspaces/{workspace_id}/conclusions"),
    ("post", "/v3/workspaces/{workspace_id}/conclusions/list"),
    ("post", "/v3/workspaces/{workspace_id}/conclusions/query"),
    ("delete", "/v3/workspaces/{workspace_id}/conclusions/{conclusion_id}"),
    ("post", "/v3/workspaces/{workspace_id}/scopes"),
    ("post", "/v3/workspaces/{workspace_id}/scopes/list"),
    ("get", "/v3/workspaces/{workspace_id}/scopes/list"),
    ("get", "/v3/workspaces/{workspace_id}/scopes/{scope_id}"),
    ("post", "/v3/workspaces/{workspace_id}/scopes/{scope_id}/sessions"),
    ("post", "/v3/workspaces/{workspace_id}/scopes/{scope_id}/sessions/list"),
    ("delete", "/v3/workspaces/{workspace_id}/scopes/{scope_id}/sessions/{session_id}"),
    ("get", "/v3/workspaces/{workspace_id}/scopes/{scope_id}/status"),
    ("get", "/v3/workspaces/{workspace_id}/webhooks/test"),
    ("post", "/v3/workspaces/{workspace_id}/webhooks"),
    ("get", "/v3/workspaces/{workspace_id}/webhooks"),
    ("delete", "/v3/workspaces/{workspace_id}/webhooks/{endpoint_id}"),
];

pub fn openapi_spec() -> Value {
    let mut paths = serde_json::Map::new();
    for (method, path) in ROUTE_TABLE {
        let entry = paths
            .entry((*path).to_string())
            .or_insert_with(|| json!({}));
        if let Some(obj) = entry.as_object_mut() {
            obj.insert(
                (*method).to_string(),
                json!({
                    "responses": {
                        "200": { "description": "Successful Response" }
                    }
                }),
            );
        }
    }
    json!({
        "openapi": "3.1.0",
        "info": {
            "title": "Honcho API",
            "summary": "The Identity Layer for the Agentic World",
            "description": "Honcho is a platform for giving agents user-centric memory and social cognition.",
            "version": honcho_version(),
            "contact": {
                "name": "Plastic Labs",
                "url": "https://honcho.dev",
                "email": "hello@plasticlabs.ai"
            },
            "license": {
                "name": "GNU Affero General Public License v3.0",
                "identifier": "AGPL-3.0-only"
            }
        },
        "servers": [
            {"url": "https://api.honcho.dev", "description": "Production SaaS Platform"},
            {"url": "http://localhost:8000", "description": "Local Development Server"}
        ],
        "paths": paths
    })
}

pub async fn openapi_json() -> Json<Value> {
    Json(openapi_spec())
}

const SWAGGER_HTML: &str = "<!DOCTYPE html><html><head><title>Honcho API - Swagger UI</title></head><body><div id=\"swagger-ui\" data-url=\"/openapi.json\">swagger-ui</div></body></html>";

const REDOC_HTML: &str = "<!DOCTYPE html><html><head><title>Honcho API - ReDoc</title></head><body><redoc spec-url=\"/openapi.json\"></redoc></body></html>";

pub async fn swagger_ui() -> Response {
    ([(header::CONTENT_TYPE, "text/html; charset=utf-8")], Html(SWAGGER_HTML)).into_response()
}

pub async fn redoc() -> Response {
    ([(header::CONTENT_TYPE, "text/html; charset=utf-8")], Html(REDOC_HTML)).into_response()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spec_is_openapi3_with_v3_workspaces() {
        let spec = openapi_spec();
        let ver = spec["openapi"].as_str().unwrap_or("");
        assert!(ver.starts_with("3."), "openapi version: {ver}");
        assert_eq!(spec["info"]["title"], "Honcho API");
        assert_eq!(spec["info"]["summary"], "The Identity Layer for the Agentic World");
        assert!(spec["paths"].get("/v3/workspaces").is_some());
        assert!(spec["paths"]["/v3/workspaces"].get("post").is_some());
        assert!(spec["paths"]
            .get("/v3/workspaces/{workspace_id}/sessions/{session_id}/messages/")
            .is_none());
    }
}
