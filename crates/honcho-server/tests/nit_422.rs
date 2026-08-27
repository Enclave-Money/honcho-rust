//! Leftover 422 bodies must be FastAPI/Pydantic lists: `{type, loc, msg, ...}`.

use honcho_server::{issue_hs256_jwt, spawn_configured, ServerConfig};
use serde_json::{json, Value};
use std::time::Duration;

fn cfg(db: &str) -> ServerConfig {
    ServerConfig {
        db_path: db.to_string(),
        inline_deriver: true,
        local_deriver: true,
        flush_enabled: true,
        ..ServerConfig::default()
    }
}

fn http() -> reqwest::Client {
    reqwest::Client::builder()
        .timeout(Duration::from_secs(15))
        .build()
        .unwrap()
}

async fn json_req(
    client: &reqwest::Client,
    method: reqwest::Method,
    url: &str,
    body: Option<Value>,
) -> (u16, Value) {
    let mut req = client.request(method, url);
    if let Some(b) = body {
        req = req.json(&b);
    }
    let resp = req.send().await.expect("http");
    let status = resp.status().as_u16();
    let bytes = resp.bytes().await.unwrap_or_default();
    let val = if bytes.is_empty() {
        Value::Null
    } else {
        serde_json::from_slice(&bytes).unwrap_or(Value::String(
            String::from_utf8_lossy(&bytes).into_owned(),
        ))
    };
    (status, val)
}

fn assert_pydantic_422(status: u16, body: &Value) {
    assert_eq!(status, 422, "{body}");
    let detail = body["detail"]
        .as_array()
        .unwrap_or_else(|| panic!("detail must be an array, got {body}"));
    assert!(!detail.is_empty(), "empty detail array: {body}");
    let first = &detail[0];
    assert!(
        first.get("type").and_then(|v| v.as_str()).is_some(),
        "first item missing type: {body}"
    );
    assert!(
        first.get("loc").and_then(|v| v.as_array()).is_some(),
        "first item missing loc: {body}"
    );
    assert!(
        first.get("msg").and_then(|v| v.as_str()).is_some(),
        "first item missing msg: {body}"
    );
}

async fn boot_plain() -> (tempfile::TempDir, honcho_server::TestServer, reqwest::Client) {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("nit422.db");
    let srv = spawn_configured(cfg(db.to_str().unwrap()))
        .await
        .expect("spawn");
    (dir, srv, http())
}

async fn seed_ws_session(client: &reqwest::Client, base: &str, ws: &str, sid: &str) {
    let (st, v) = json_req(
        client,
        reqwest::Method::POST,
        &format!("{base}/v3/workspaces"),
        Some(json!({"id": ws})),
    )
    .await;
    assert!(st == 200 || st == 201, "workspace {st} {v}");
    let (st, v) = json_req(
        client,
        reqwest::Method::POST,
        &format!("{base}/v3/workspaces/{ws}/peers"),
        Some(json!({"id": "alice"})),
    )
    .await;
    assert!(st == 200 || st == 201, "peer {st} {v}");
    let (st, v) = json_req(
        client,
        reqwest::Method::POST,
        &format!("{base}/v3/workspaces/{ws}/sessions"),
        Some(json!({"id": sid, "peers": {"alice": {}}})),
    )
    .await;
    assert!(st == 200 || st == 201, "session {st} {v}");
}

#[tokio::test]
async fn create_key_missing_scope_is_pydantic_422() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("nit422-keys.db");
    let mut c = cfg(db.to_str().unwrap());
    let secret = "nit422-jwt";
    c.use_auth = true;
    c.jwt_secret = Some(secret.into());
    let srv = spawn_configured(c).await.expect("spawn");
    let client = http();
    let admin = issue_hs256_jwt(secret, &json!({"ad": true, "t": "t"}));

    let resp = client
        .post(format!("{}/v3/keys", srv.base))
        .bearer_auth(&admin)
        .send()
        .await
        .unwrap();
    let status = resp.status().as_u16();
    let body: Value = resp.json().await.unwrap();
    assert_pydantic_422(status, &body);
    assert!(
        body["detail"][0]["msg"]
            .as_str()
            .unwrap()
            .contains("workspace_id, peer_id, or session_id"),
        "{body}"
    );
}

#[tokio::test]
async fn create_key_workspace_required_for_peer_scope_is_pydantic_422() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("nit422-keys-ws.db");
    let mut c = cfg(db.to_str().unwrap());
    let secret = "nit422-jwt";
    c.use_auth = true;
    c.jwt_secret = Some(secret.into());
    let srv = spawn_configured(c).await.expect("spawn");
    let client = http();
    let admin = issue_hs256_jwt(secret, &json!({"ad": true, "t": "t"}));

    let resp = client
        .post(format!("{}/v3/keys?peer_id=alice", srv.base))
        .bearer_auth(&admin)
        .send()
        .await
        .unwrap();
    let status = resp.status().as_u16();
    let body: Value = resp.json().await.unwrap();
    assert_pydantic_422(status, &body);
    assert!(
        body["detail"][0]["msg"]
            .as_str()
            .unwrap()
            .contains("workspace_id is required"),
        "{body}"
    );
}

#[tokio::test]
async fn conclusion_query_without_observer_observed_is_pydantic_422() {
    let (_dir, srv, client) = boot_plain().await;
    let base = &srv.base;
    seed_ws_session(&client, base, "nit422-conc", "s1").await;

    let (st, v) = json_req(
        &client,
        reqwest::Method::POST,
        &format!("{base}/v3/workspaces/nit422-conc/conclusions/query"),
        Some(json!({"query": "oat", "top_k": 3})),
    )
    .await;
    assert_pydantic_422(st, &v);
    assert!(
        v["detail"][0]["msg"]
            .as_str()
            .unwrap()
            .contains("observer and observed"),
        "{v}"
    );
}

#[tokio::test]
async fn context_sessions_without_peer_target_is_pydantic_422() {
    let (_dir, srv, client) = boot_plain().await;
    let base = &srv.base;
    seed_ws_session(&client, base, "nit422-ctx", "s1").await;

    let (st, v) = json_req(
        &client,
        reqwest::Method::GET,
        &format!("{base}/v3/workspaces/nit422-ctx/sessions/s1/context?sessions=s1"),
        None,
    )
    .await;
    assert_pydantic_422(st, &v);
    assert!(
        v["detail"][0]["msg"]
            .as_str()
            .unwrap()
            .contains("peer_target must be provided if sessions is provided"),
        "{v}"
    );
}

#[tokio::test]
async fn context_allowlist_missing_current_session_is_pydantic_422() {
    let (_dir, srv, client) = boot_plain().await;
    let base = &srv.base;
    seed_ws_session(&client, base, "nit422-miss", "s1").await;

    let (st, v) = json_req(
        &client,
        reqwest::Method::GET,
        &format!(
            "{base}/v3/workspaces/nit422-miss/sessions/s1/context?sessions=other&peer_target=alice"
        ),
        None,
    )
    .await;
    assert_pydantic_422(st, &v);
    assert!(
        v["detail"][0]["msg"]
            .as_str()
            .unwrap()
            .contains("session_id must be included in sessions"),
        "{v}"
    );
}

#[tokio::test]
async fn context_sessions_and_scope_are_pydantic_422() {
    let (_dir, srv, client) = boot_plain().await;
    let base = &srv.base;
    seed_ws_session(&client, base, "nit422-ss", "s1").await;

    let (st, v) = json_req(
        &client,
        reqwest::Method::GET,
        &format!(
            "{base}/v3/workspaces/nit422-ss/sessions/s1/context?sessions=s1&scope=team&peer_target=alice"
        ),
        None,
    )
    .await;
    assert_pydantic_422(st, &v);
    assert!(
        v["detail"][0]["msg"]
            .as_str()
            .unwrap()
            .contains("`sessions` and `scope`"),
        "{v}"
    );
}

#[tokio::test]
async fn context_scope_without_peer_target_is_pydantic_422() {
    let (_dir, srv, client) = boot_plain().await;
    let base = &srv.base;
    seed_ws_session(&client, base, "nit422-scope", "s1").await;

    let (st, v) = json_req(
        &client,
        reqwest::Method::GET,
        &format!("{base}/v3/workspaces/nit422-scope/sessions/s1/context?scope=team"),
        None,
    )
    .await;
    assert_pydantic_422(st, &v);
    assert!(
        v["detail"][0]["msg"]
            .as_str()
            .unwrap()
            .contains("peer_target must be provided if scope is provided"),
        "{v}"
    );
}

#[tokio::test]
async fn context_scope_and_peer_perspective_are_pydantic_422() {
    let (_dir, srv, client) = boot_plain().await;
    let base = &srv.base;
    seed_ws_session(&client, base, "nit422-persp", "s1").await;

    let (st, v) = json_req(
        &client,
        reqwest::Method::GET,
        &format!(
            "{base}/v3/workspaces/nit422-persp/sessions/s1/context?scope=team&peer_perspective=alice"
        ),
        None,
    )
    .await;
    assert_pydantic_422(st, &v);
    assert!(
        v["detail"][0]["msg"]
            .as_str()
            .unwrap()
            .contains("`scope` and `peer_perspective`"),
        "{v}"
    );
}

#[tokio::test]
async fn context_empty_session_id_is_pydantic_422() {
    let (_dir, srv, client) = boot_plain().await;
    let base = &srv.base;
    seed_ws_session(&client, base, "nit422-empty", "s1").await;

    let (st, v) = json_req(
        &client,
        reqwest::Method::GET,
        &format!(
            "{base}/v3/workspaces/nit422-empty/sessions/s1/context?sessions=&peer_target=alice"
        ),
        None,
    )
    .await;
    assert_pydantic_422(st, &v);
    assert!(
        v["detail"][0]["msg"]
            .as_str()
            .unwrap()
            .contains("sessions entries must be non-empty strings"),
        "{v}"
    );
}

#[tokio::test]
async fn context_invalid_session_id_is_pydantic_422() {
    let (_dir, srv, client) = boot_plain().await;
    let base = &srv.base;
    seed_ws_session(&client, base, "nit422-badid", "s1").await;

    let (st, v) = json_req(
        &client,
        reqwest::Method::GET,
        &format!(
            "{base}/v3/workspaces/nit422-badid/sessions/s1/context?sessions=s1,bad%20id&peer_target=alice"
        ),
        None,
    )
    .await;
    assert_pydantic_422(st, &v);
    assert!(
        v["detail"][0]["msg"]
            .as_str()
            .unwrap()
            .contains("Invalid session id in sessions"),
        "{v}"
    );
}

#[tokio::test]
async fn upload_missing_peer_id_is_pydantic_422() {
    let (_dir, srv, client) = boot_plain().await;
    let base = &srv.base;
    seed_ws_session(&client, base, "nit422-up-peer", "s1").await;

    let form = reqwest::multipart::Form::new().part(
        "file",
        reqwest::multipart::Part::bytes(b"hello".to_vec())
            .file_name("note.txt")
            .mime_str("text/plain")
            .unwrap(),
    );
    let resp = client
        .post(format!(
            "{base}/v3/workspaces/nit422-up-peer/sessions/s1/messages/upload"
        ))
        .multipart(form)
        .send()
        .await
        .unwrap();
    let status = resp.status().as_u16();
    let body: Value = resp.json().await.unwrap();
    assert_pydantic_422(status, &body);
    assert!(
        body["detail"][0]["msg"]
            .as_str()
            .unwrap()
            .contains("peer_id is required"),
        "{body}"
    );
}

#[tokio::test]
async fn upload_empty_file_is_pydantic_422() {
    let (_dir, srv, client) = boot_plain().await;
    let base = &srv.base;
    seed_ws_session(&client, base, "nit422-up-file", "s1").await;

    let form = reqwest::multipart::Form::new()
        .text("peer_id", "alice")
        .part(
            "file",
            reqwest::multipart::Part::bytes(b"".to_vec())
                .file_name("empty.txt")
                .mime_str("text/plain")
                .unwrap(),
        );
    let resp = client
        .post(format!(
            "{base}/v3/workspaces/nit422-up-file/sessions/s1/messages/upload"
        ))
        .multipart(form)
        .send()
        .await
        .unwrap();
    let status = resp.status().as_u16();
    let body: Value = resp.json().await.unwrap();
    assert_pydantic_422(status, &body);
    assert!(
        body["detail"][0]["msg"]
            .as_str()
            .unwrap()
            .contains("file produced no text"),
        "{body}"
    );
}

#[tokio::test]
async fn upload_invalid_utf8_json_is_pydantic_422() {
    let (_dir, srv, client) = boot_plain().await;
    let base = &srv.base;
    seed_ws_session(&client, base, "nit422-json-utf8", "s1").await;

    let form = reqwest::multipart::Form::new()
        .text("peer_id", "alice")
        .part(
            "file",
            reqwest::multipart::Part::bytes(vec![0xFF, 0xFE, 0x00, 0x01])
                .file_name("bad.json")
                .mime_str("application/json")
                .unwrap(),
        );
    let resp = client
        .post(format!(
            "{base}/v3/workspaces/nit422-json-utf8/sessions/s1/messages/upload"
        ))
        .multipart(form)
        .send()
        .await
        .unwrap();
    let status = resp.status().as_u16();
    let body: Value = resp.json().await.unwrap();
    assert_pydantic_422(status, &body);
    assert_eq!(body["detail"][0]["type"], "value_error");
    assert_eq!(body["detail"][0]["loc"], json!(["body", "file"]));
    assert!(
        body["detail"][0]["msg"]
            .as_str()
            .unwrap()
            .contains("JSON uploads must be UTF-8 encoded"),
        "{body}"
    );
}

#[tokio::test]
async fn upload_invalid_json_is_pydantic_422() {
    let (_dir, srv, client) = boot_plain().await;
    let base = &srv.base;
    seed_ws_session(&client, base, "nit422-json-bad", "s1").await;

    let form = reqwest::multipart::Form::new()
        .text("peer_id", "alice")
        .part(
            "file",
            reqwest::multipart::Part::bytes(b"{not-json".to_vec())
                .file_name("bad.json")
                .mime_str("application/json")
                .unwrap(),
        );
    let resp = client
        .post(format!(
            "{base}/v3/workspaces/nit422-json-bad/sessions/s1/messages/upload"
        ))
        .multipart(form)
        .send()
        .await
        .unwrap();
    let status = resp.status().as_u16();
    let body: Value = resp.json().await.unwrap();
    assert_pydantic_422(status, &body);
    assert_eq!(body["detail"][0]["type"], "value_error");
    assert_eq!(body["detail"][0]["loc"], json!(["body", "file"]));
    assert!(
        body["detail"][0]["msg"]
            .as_str()
            .unwrap()
            .contains("Uploaded JSON is invalid"),
        "{body}"
    );
}

#[tokio::test]
async fn empty_search_query_is_pydantic_422() {
    let (_dir, srv, client) = boot_plain().await;
    let base = &srv.base;
    seed_ws_session(&client, base, "nit422-search", "s1").await;

    let (st, v) = json_req(
        &client,
        reqwest::Method::POST,
        &format!("{base}/v3/workspaces/nit422-search/search"),
        Some(json!({"query": "", "limit": 10})),
    )
    .await;
    assert_pydantic_422(st, &v);
    assert_eq!(v["detail"][0]["type"], "value_error");
    assert_eq!(v["detail"][0]["loc"], json!(["body"]));
    assert!(
        v["detail"][0]["msg"]
            .as_str()
            .unwrap()
            .contains("search query must not be empty"),
        "{v}"
    );
}


#[tokio::test]
async fn malformed_json_body_is_pydantic_json_invalid() {
    let (_dir, srv, client) = boot_plain().await;
    let resp = client
        .post(format!("{}/v3/workspaces", srv.base))
        .header("content-type", "application/json")
        .body("{not json")
        .send()
        .await
        .unwrap();
    let status = resp.status().as_u16();
    let body: Value = resp.json().await.unwrap();
    assert_eq!(status, 422, "{body}");
    let detail = body["detail"]
        .as_array()
        .unwrap_or_else(|| panic!("detail must be an array, got {body}"));
    assert!(!detail.is_empty(), "empty detail: {body}");
    assert_eq!(detail[0]["type"], "json_invalid", "{body}");
    assert_eq!(detail[0]["loc"], json!(["body"]));
    assert_eq!(detail[0]["msg"], "JSON decode error");
    assert_eq!(detail[0]["input"], json!({}));
    assert!(
        detail[0]["ctx"]["error"].as_str().is_some(),
        "ctx.error required: {body}"
    );
}
