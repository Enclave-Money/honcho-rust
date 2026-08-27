//! Drop-in contract vs Python Honcho v3 (measured incompatibilities).

use honcho_core::types::{estimate_tokens, is_nanoid};
use honcho_server::files::minimal_pdf;
use honcho_server::{issue_hs256_jwt, process_queue, spawn_configured, ServerConfig};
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
) -> (u16, Value, Option<String>) {
    let mut req = client.request(method, url);
    if let Some(b) = body {
        req = req.json(&b);
    }
    let resp = req.send().await.expect("http");
    let status = resp.status().as_u16();
    let ctype = resp
        .headers()
        .get(reqwest::header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .map(|s| s.to_string());
    let bytes = resp.bytes().await.unwrap_or_default();
    let val = if bytes.is_empty() {
        Value::Null
    } else {
        serde_json::from_slice(&bytes).unwrap_or(Value::String(
            String::from_utf8_lossy(&bytes).into_owned(),
        ))
    };
    (status, val, ctype)
}

#[tokio::test]
async fn dropin_python_contract() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("dropin.db");
    let srv = spawn_configured(cfg(db.to_str().unwrap()))
        .await
        .expect("spawn");
    let c = http();
    let base = &srv.base;
    let oat = "I've been drinking oat milk in my coffee ever since Priya recommended it last month.";
    assert_eq!(estimate_tokens(oat), 17, "tiktoken o200k_base");

    // 201 then 200 on recreate
    let (st, ws, _) = json_req(
        &c,
        reqwest::Method::POST,
        &format!("{base}/v3/workspaces"),
        Some(json!({"id": "dropin-app"})),
    )
    .await;
    assert_eq!(st, 201, "first workspace create: {ws}");
    let created_at = ws["created_at"].as_str().unwrap();
    assert!(
        created_at.ends_with('Z') && !created_at.contains('+'),
        "created_at must be microsecond Z: {created_at}"
    );
    assert!(
        !created_at.contains("000Z") || created_at.contains('.'),
        "created_at should include fractional seconds like Python: {created_at}"
    );
    let (st, _, _) = json_req(
        &c,
        reqwest::Method::POST,
        &format!("{base}/v3/workspaces"),
        Some(json!({"id": "dropin-app"})),
    )
    .await;
    assert_eq!(st, 200, "existing workspace");

    let (st, _, _) = json_req(
        &c,
        reqwest::Method::POST,
        &format!("{base}/v3/workspaces/dropin-app/peers"),
        Some(json!({"id": "alice"})),
    )
    .await;
    assert_eq!(st, 201);
    let (st, _, _) = json_req(
        &c,
        reqwest::Method::POST,
        &format!("{base}/v3/workspaces/dropin-app/peers"),
        Some(json!({"id": "alice"})),
    )
    .await;
    assert_eq!(st, 200);

    let (st, _, _) = json_req(
        &c,
        reqwest::Method::POST,
        &format!("{base}/v3/workspaces/dropin-app/sessions"),
        Some(json!({"id": "oat-milk", "peers": {"alice": {}}})),
    )
    .await;
    assert_eq!(st, 201);
    let (st, _, _) = json_req(
        &c,
        reqwest::Method::POST,
        &format!("{base}/v3/workspaces/dropin-app/sessions"),
        Some(json!({"id": "oat-milk"})),
    )
    .await;
    assert_eq!(st, 200);

    // nanoid + tiktoken
    let (st, msgs, _) = json_req(
        &c,
        reqwest::Method::POST,
        &format!("{base}/v3/workspaces/dropin-app/sessions/oat-milk/messages"),
        Some(json!({"messages": [{"peer_id": "alice", "content": oat}]})),
    )
    .await;
    assert_eq!(st, 201);
    let mid = msgs[0]["id"].as_str().unwrap();
    assert!(is_nanoid(mid), "message id must be nanoid, got {mid}");
    assert!(!mid.starts_with("msg_"), "old uuid prefix leaked: {mid}");
    assert_eq!(msgs[0]["token_count"], 17);

    // GET workspace/peer/session is 405
    for path in [
        format!("{base}/v3/workspaces/dropin-app"),
        format!("{base}/v3/workspaces/dropin-app/peers/alice"),
        format!("{base}/v3/workspaces/dropin-app/sessions/oat-milk"),
    ] {
        let (st, _, _) = json_req(&c, reqwest::Method::GET, &path, None).await;
        assert_eq!(st, 405, "GET {path}");
    }

    // conclusion query without observer/observed is 422
    let (st, v, _) = json_req(
        &c,
        reqwest::Method::POST,
        &format!("{base}/v3/workspaces/dropin-app/conclusions/query"),
        Some(json!({"query": "oat", "top_k": 3})),
    )
    .await;
    assert_eq!(st, 422, "{v}");

    // scopes list empty page
    let (st, v, _) = json_req(
        &c,
        reqwest::Method::POST,
        &format!("{base}/v3/workspaces/dropin-app/scopes/list"),
        Some(json!({})),
    )
    .await;
    assert_eq!(st, 200, "{v}");
    assert_eq!(v["items"].as_array().unwrap().len(), 0);
    assert_eq!(v["total"], 0);

    // schedule_dream: valid types 204; invalid enum 422 like Python/Pydantic
    for dtype in ["omni", "card_refresh"] {
        let (st, _, _) = json_req(
            &c,
            reqwest::Method::POST,
            &format!("{base}/v3/workspaces/dropin-app/schedule_dream"),
            Some(json!({"observer": "alice", "dream_type": dtype})),
        )
        .await;
        assert_eq!(st, 204, "valid dream_type {dtype}");
    }
    let (st, v, _) = json_req(
        &c,
        reqwest::Method::POST,
        &format!("{base}/v3/workspaces/dropin-app/schedule_dream"),
        Some(json!({"observer": "alice", "dream_type": "honcho"})),
    )
    .await;
    assert_eq!(st, 422, "invalid dream_type must be 422: {v}");
    let detail = v["detail"].as_array().expect("FastAPI-shaped detail array");
    assert!(
        detail.iter().any(|e| e["loc"] == json!(["body", "dream_type"])
            && e["msg"].as_str().unwrap_or("").contains("omni")),
        "dream_type error body: {v}"
    );

    // Python embedding/context search keys are accepted (term-overlap without an OpenAI key)
    let (st, hits, _) = json_req(
        &c,
        reqwest::Method::POST,
        &format!("{base}/v3/workspaces/dropin-app/search"),
        Some(json!({
            "search_query": "Priya",
            "top_k": 5,
            "search_max_distance": 0.8,
            "filters": null
        })),
    )
    .await;
    assert_eq!(st, 200, "search alias keys: {hits}");
    assert!(
        hits.as_array()
            .unwrap()
            .iter()
            .any(|m| m["content"].as_str().unwrap_or("").contains("Priya")),
        "alias search missed Priya: {hits}"
    );

    // webhooks list 200
    let (st, v, _) = json_req(
        &c,
        reqwest::Method::GET,
        &format!("{base}/v3/workspaces/dropin-app/webhooks"),
        None,
    )
    .await;
    assert_eq!(st, 200, "{v}");
    assert!(v.get("items").is_some());

    // metrics default off (METRICS_ENABLED=false) → 404 like Python
    let (st, body, _) = json_req(&c, reqwest::Method::GET, &format!("{base}/metrics"), None).await;
    assert_eq!(st, 404, "metrics off: {body}");
    assert!(
        body.as_str().unwrap_or("").contains("Metrics are disabled")
            || body["detail"].as_str().unwrap_or("").contains("Metrics are disabled"),
        "metrics 404 body: {body}"
    );

    // PDF upload: 201 with [Page N] text, searchable
    let pdf = minimal_pdf("Priya oat milk");
    let form = reqwest::multipart::Form::new()
        .text("peer_id", "alice")
        .part(
            "file",
            reqwest::multipart::Part::bytes(pdf)
                .file_name("notes.pdf")
                .mime_str("application/pdf")
                .unwrap(),
        );
    let resp = c
        .post(format!(
            "{base}/v3/workspaces/dropin-app/sessions/oat-milk/messages/upload"
        ))
        .multipart(form)
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status().as_u16(), 201, "PDF upload should be 201");
    let pdf_msgs: Value = resp.json().await.unwrap();
    let pdf_text = pdf_msgs
        .as_array()
        .unwrap()
        .iter()
        .map(|m| m["content"].as_str().unwrap_or(""))
        .collect::<Vec<_>>()
        .join("\n");
    assert!(pdf_text.contains("[Page 1]"), "page prefix: {pdf_text}");
    assert!(
        pdf_text.to_lowercase().contains("priya") && pdf_text.to_lowercase().contains("oat"),
        "extracted PDF text: {pdf_text}"
    );
    let (st, hits, _) = json_req(
        &c,
        reqwest::Method::POST,
        &format!("{base}/v3/workspaces/dropin-app/search"),
        Some(json!({"query": "Priya oat milk", "limit": 10})),
    )
    .await;
    assert_eq!(st, 200, "search after PDF: {hits}");
    assert!(
        hits.as_array().unwrap().iter().any(|m| {
            let c = m["content"].as_str().unwrap_or("").to_lowercase();
            c.contains("priya") && c.contains("oat")
        }),
        "search missed PDF words: {hits}"
    );

    let form = reqwest::multipart::Form::new()
        .text("peer_id", "alice")
        .part(
            "file",
            reqwest::multipart::Part::bytes(b"PK fake office".to_vec())
                .file_name("notes.docx")
                .mime_str("application/vnd.openxmlformats-officedocument.wordprocessingml.document")
                .unwrap(),
        );
    let resp = c
        .post(format!(
            "{base}/v3/workspaces/dropin-app/sessions/oat-milk/messages/upload"
        ))
        .multipart(form)
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status().as_u16(), 415, "Office upload");
    let office: Value = resp.json().await.unwrap();
    let detail = office["detail"].as_str().unwrap_or("");
    assert!(
        detail.contains("Unsupported file type:")
            && detail.contains("PDFProcessor")
            && detail.contains("TextProcessor")
            && detail.contains("JSONProcessor"),
        "Office 415 body must match Python: {office}"
    );

    // stream=true is text/event-stream when local deriver is on
    let (st, _body, ctype) = json_req(
        &c,
        reqwest::Method::POST,
        &format!("{base}/v3/workspaces/dropin-app/chat"),
        Some(json!({"query": "what does alice drink?", "stream": true})),
    )
    .await;
    assert_eq!(st, 200);
    assert!(
        ctype
            .as_deref()
            .unwrap_or("")
            .starts_with("text/event-stream"),
        "stream content-type {ctype:?}"
    );
}

#[tokio::test]
async fn dropin_chat_without_local_deriver_is_500() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("dropin-nollm.db");
    let mut c = cfg(db.to_str().unwrap());
    c.local_deriver = false;
    c.deriver_enabled = false;
    c.openai_api_key = None;
    let srv = spawn_configured(c).await.expect("spawn");
    let client = http();
    let base = &srv.base;
    let _ = json_req(
        &client,
        reqwest::Method::POST,
        &format!("{base}/v3/workspaces"),
        Some(json!({"id": "x"})),
    )
    .await;
    let (st, v, _) = json_req(
        &client,
        reqwest::Method::POST,
        &format!("{base}/v3/workspaces/x/chat"),
        Some(json!({"query": "hello", "stream": true})),
    )
    .await;
    assert_eq!(st, 500, "{v}");
    assert_eq!(v["detail"], "An unexpected error occurred");
}

#[tokio::test]
async fn dropin_metrics_enabled_is_prometheus() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("dropin-metrics.db");
    let mut c = cfg(db.to_str().unwrap());
    c.metrics_enabled = true;
    let srv = spawn_configured(c).await.expect("spawn");
    let client = http();
    let (st, body, ctype) = json_req(
        &client,
        reqwest::Method::GET,
        &format!("{}/metrics", srv.base),
        None,
    )
    .await;
    assert_eq!(st, 200, "{body}");
    assert!(
        ctype.as_deref().unwrap_or("").contains("text/plain"),
        "metrics content-type {ctype:?}"
    );
    let text = body.as_str().unwrap_or("");
    assert!(
        ctype.as_deref().unwrap_or("").contains("version=0.0.4"),
        "metrics content-type should include version=0.0.4: {ctype:?}"
    );
    assert!(!text.contains("honcho_up"), "no honcho_up series: {body}");
    assert!(!text.contains("honcho_api_requests"), "no honcho_ name prefix: {body}");
    for series in [
        "telemetry_events_emitted_total",
        "telemetry_events_sampled_out_total",
        "telemetry_events_dropped_total",
        "telemetry_buffer_size",
        "message_embeddings_pending",
        "db_queries_in_flight",
    ] {
        assert!(
            text.contains(series),
            "zero-init series {series} missing from empty /metrics: {body}"
        );
    }
    assert!(
        text.contains("telemetry_buffer_size{namespace=\"honcho\"} 0")
            || text.contains("telemetry_buffer_size{namespace=\"honcho\"} 0\n")
            || text.contains("namespace=\"honcho\""),
        "telemetry gauges should sample namespace=honcho: {body}"
    );
    assert!(
        text.contains("instance_type=\"api\""),
        "db_queries_in_flight should zero-init instance_type=api: {body}"
    );

    let base = &srv.base;
    let _ = json_req(
        &client,
        reqwest::Method::POST,
        &format!("{base}/v3/workspaces"),
        Some(json!({"id": "metrics-ws"})),
    )
    .await;
    let _ = json_req(
        &client,
        reqwest::Method::POST,
        &format!("{base}/v3/workspaces/metrics-ws/peers"),
        Some(json!({"id": "alice"})),
    )
    .await;
    let _ = json_req(
        &client,
        reqwest::Method::POST,
        &format!("{base}/v3/workspaces/metrics-ws/sessions"),
        Some(json!({"id": "s", "peers": {"alice": {}}})),
    )
    .await;
    let (st, v, _) = json_req(
        &client,
        reqwest::Method::POST,
        &format!("{base}/v3/workspaces/metrics-ws/sessions/s/messages"),
        Some(json!({"messages": [{"peer_id": "alice", "content": "hello metrics"}]})),
    )
    .await;
    assert_eq!(st, 201, "{v}");

    let (st, body, _) = json_req(
        &client,
        reqwest::Method::GET,
        &format!("{base}/metrics"),
        None,
    )
    .await;
    assert_eq!(st, 200, "{body}");
    let text = body.as_str().unwrap_or("");
    assert!(
        text.contains("messages_created_total"),
        "after create_messages, prometheus body: {body}"
    );
    assert!(
        text.contains("api_requests_total"),
        "api_requests_total after traffic: {body}"
    );
    assert!(
        text.contains("api_request_duration_seconds"),
        "duration histogram after traffic: {body}"
    );
    assert!(
        !text.contains("honcho_api_requests") && !text.contains("_created{"),
        "no honcho_ prefix / no _created series: {body}"
    );
    assert!(
        text.contains("deriver_queue_items_processed_total"),
        "run_task should increment deriver_queue_items_processed: {body}"
    );
    for series in [
        "telemetry_events_emitted_total",
        "telemetry_events_sampled_out_total",
        "telemetry_events_dropped_total",
        "telemetry_buffer_size",
        "message_embeddings_pending",
        "db_queries_in_flight",
    ] {
        assert!(
            text.contains(series),
            "telemetry series {series} missing after traffic: {body}"
        );
    }
}

#[tokio::test]
async fn nit_webhook_hmac_matches_python() {
    use axum::body::to_bytes;
    use axum::extract::Request;
    use axum::http::StatusCode;
    use axum::routing::post;
    use axum::Router;
    use std::sync::{Arc, Mutex};

    let captured: Arc<Mutex<Option<(String, String)>>> = Arc::new(Mutex::new(None));
    let cap = captured.clone();
    let (ready_tx, ready_rx) = std::sync::mpsc::channel::<String>();
    std::thread::spawn(move || {
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        rt.block_on(async move {
            let app = Router::new().route(
                "/",
                post(move |req: Request| {
                    let cap = cap.clone();
                    async move {
                        let sig = req
                            .headers()
                            .get("X-Honcho-Signature")
                            .and_then(|v| v.to_str().ok())
                            .unwrap_or("")
                            .to_string();
                        let body = to_bytes(req.into_body(), 1_000_000)
                            .await
                            .unwrap_or_default();
                        let body = String::from_utf8_lossy(&body).into_owned();
                        *cap.lock().unwrap() = Some((sig, body));
                        StatusCode::OK
                    }
                }),
            );
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let addr = listener.local_addr().unwrap();
            let _ = ready_tx.send(format!("http://{addr}/"));
            let _ = axum::serve(listener, app).await;
        });
    });
    let hook_url = ready_rx.recv().expect("capture server ready");

    let dir = tempfile::tempdir().unwrap();
    let mut c = cfg(dir.path().join("hmac.db").to_str().unwrap());
    c.webhook_secret = Some("s3cret".into());
    let srv = spawn_configured(c).await.expect("spawn");
    let client = http();
    let base = &srv.base;
    let ws = "hmac-ws";
    let _ = json_req(
        &client,
        reqwest::Method::POST,
        &format!("{base}/v3/workspaces"),
        Some(json!({"id": ws})),
    )
    .await;
    let (st, v, _) = json_req(
        &client,
        reqwest::Method::POST,
        &format!("{base}/v3/workspaces/{ws}/webhooks"),
        Some(json!({"url": hook_url})),
    )
    .await;
    assert!(st == 200 || st == 201, "register webhook: {v}");

    let (st, v, _) = json_req(
        &client,
        reqwest::Method::GET,
        &format!("{base}/v3/workspaces/{ws}/webhooks/test"),
        None,
    )
    .await;
    assert_eq!(st, 200, "test webhook: {v}");

    let mut got = None;
    for _ in 0..80 {
        if let Some(x) = captured.lock().unwrap().clone() {
            got = Some(x);
            break;
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    let (sig, body) = got.expect("webhook was delivered with a body");
    assert!(!sig.is_empty(), "X-Honcho-Signature missing; body={body}");

    // Python: hmac.new(secret.encode("utf-8"), payload.encode("utf-8"), hashlib.sha256).hexdigest()
    let expected = honcho_server::webhooks::sign_body("s3cret", &body);
    assert_eq!(
        sig, expected,
        "delivered X-Honcho-Signature must be HMAC-SHA256 hex of body bytes (no prefix)\nbody={body}"
    );
    assert_eq!(sig.len(), 64);
    assert!(
        sig.chars()
            .all(|c| c.is_ascii_hexdigit() && !c.is_ascii_uppercase()),
        "lowercase hex: {sig}"
    );
}

#[tokio::test]
async fn dropin_bm25_repeat_ranks_higher() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("dropin-bm25.db");
    let srv = spawn_configured(cfg(db.to_str().unwrap()))
        .await
        .expect("spawn");
    let c = http();
    let base = &srv.base;
    let _ = json_req(
        &c,
        reqwest::Method::POST,
        &format!("{base}/v3/workspaces"),
        Some(json!({"id": "bm25"})),
    )
    .await;
    let _ = json_req(
        &c,
        reqwest::Method::POST,
        &format!("{base}/v3/workspaces/bm25/peers"),
        Some(json!({"id": "alice"})),
    )
    .await;
    let _ = json_req(
        &c,
        reqwest::Method::POST,
        &format!("{base}/v3/workspaces/bm25/sessions"),
        Some(json!({"id": "s", "peers": {"alice": {}}})),
    )
    .await;
    let (st, _, _) = json_req(
        &c,
        reqwest::Method::POST,
        &format!("{base}/v3/workspaces/bm25/sessions/s/messages"),
        Some(json!({"messages": [
            {"peer_id": "alice", "content": "Priya said hello once."},
            {"peer_id": "alice", "content": "Priya Priya Priya oat milk Priya recommended it."}
        ]})),
    )
    .await;
    assert_eq!(st, 201);
    let (st, hits, _) = json_req(
        &c,
        reqwest::Method::POST,
        &format!("{base}/v3/workspaces/bm25/search"),
        Some(json!({"query": "Priya", "limit": 10})),
    )
    .await;
    assert_eq!(st, 200, "{hits}");
    let items = hits.as_array().unwrap();
    assert!(items.len() >= 2, "{hits}");
    let first = items[0]["content"].as_str().unwrap();
    assert!(
        first.matches("Priya").count() >= 3,
        "repeater should rank first: {hits}"
    );
}

#[tokio::test]
async fn dropin_jwt_resource_graph() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("dropin-jwt.db");
    let mut c = cfg(db.to_str().unwrap());
    let secret = "dropin-jwt-secret";
    c.use_auth = true;
    c.jwt_secret = Some(secret.into());
    let srv = spawn_configured(c).await.expect("spawn");
    let client = http();
    let base = &srv.base;

    let admin = issue_hs256_jwt(secret, &json!({"ad": true, "t": "t"}));
    let ws_a = issue_hs256_jwt(secret, &json!({"w": "alpha", "t": "t"}));
    let peer_a = issue_hs256_jwt(secret, &json!({"w": "alpha", "p": "alice", "t": "t"}));
    let peer_missing_w = issue_hs256_jwt(secret, &json!({"p": "alice", "t": "t"}));
    let expired = issue_hs256_jwt(secret, &json!({"ad": true, "exp": "2020-01-01T00:00:00Z"}));
    let forged = "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJhZCI6dHJ1ZX0.notasignature";

    async fn authed(
        client: &reqwest::Client,
        token: &str,
        method: reqwest::Method,
        url: &str,
        body: Option<Value>,
    ) -> (u16, Value) {
        let mut req = client.request(method, url).bearer_auth(token);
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

    // admin can create workspaces
    let (st, v) = authed(
        &client,
        &admin,
        reqwest::Method::POST,
        &format!("{base}/v3/workspaces"),
        Some(json!({"id": "alpha"})),
    )
    .await;
    assert!(st == 200 || st == 201, "admin create alpha: {st} {v}");
    let (st, v) = authed(
        &client,
        &admin,
        reqwest::Method::POST,
        &format!("{base}/v3/workspaces"),
        Some(json!({"id": "beta"})),
    )
    .await;
    assert!(st == 200 || st == 201, "admin create beta: {st} {v}");
    let (st, v) = authed(
        &client,
        &admin,
        reqwest::Method::POST,
        &format!("{base}/v3/workspaces/alpha/peers"),
        Some(json!({"id": "alice"})),
    )
    .await;
    assert!(st == 200 || st == 201, "admin peer: {st} {v}");
    let (st, v) = authed(
        &client,
        &admin,
        reqwest::Method::POST,
        &format!("{base}/v3/workspaces/beta/peers"),
        Some(json!({"id": "bob"})),
    )
    .await;
    assert!(st == 200 || st == 201, "admin peer beta: {st} {v}");

    // peer token rejected on other workspace
    let (st, v) = authed(
        &client,
        &peer_a,
        reqwest::Method::POST,
        &format!("{base}/v3/workspaces/beta/peers/bob/search"),
        Some(json!({"query": "x", "limit": 5})),
    )
    .await;
    assert_eq!(st, 401, "peer token on other workspace: {v}");
    assert_eq!(
        v["detail"].as_str().unwrap_or(""),
        "JWT not permissioned for this resource",
        "{v}"
    );

    // workspace token rejected on another workspace
    let (st, v) = authed(
        &client,
        &ws_a,
        reqwest::Method::POST,
        &format!("{base}/v3/workspaces/beta/search"),
        Some(json!({"query": "x", "limit": 5})),
    )
    .await;
    assert_eq!(st, 401, "workspace token on other workspace: {v}");

    // admin ok on both
    let (st, v) = authed(
        &client,
        &admin,
        reqwest::Method::POST,
        &format!("{base}/v3/workspaces/beta/search"),
        Some(json!({"query": "x", "limit": 5})),
    )
    .await;
    assert_eq!(st, 200, "admin search beta: {v}");

    // missing-w peer token rejected
    let (st, v) = authed(
        &client,
        &peer_missing_w,
        reqwest::Method::POST,
        &format!("{base}/v3/workspaces/alpha/peers/alice/search"),
        Some(json!({"query": "x", "limit": 5})),
    )
    .await;
    assert_eq!(st, 401, "missing-w peer token: {v}");
    assert!(
        v["detail"]
            .as_str()
            .unwrap_or("")
            .contains("missing workspace"),
        "{v}"
    );

    // expired rejected
    let (st, v) = authed(
        &client,
        &expired,
        reqwest::Method::POST,
        &format!("{base}/v3/workspaces"),
        Some(json!({"id": "gamma"})),
    )
    .await;
    assert_eq!(st, 401, "expired: {v}");
    assert_eq!(v["detail"].as_str().unwrap_or(""), "JWT expired", "{v}");

    // forged/wrong-secret
    let (st, v) = authed(
        &client,
        forged,
        reqwest::Method::POST,
        &format!("{base}/v3/workspaces"),
        Some(json!({"id": "gamma"})),
    )
    .await;
    assert_eq!(st, 401, "forged: {v}");
    assert_eq!(v["detail"].as_str().unwrap_or(""), "Invalid JWT", "{v}");

    // raw secret as bearer is 401 Invalid JWT (Python verify_jwt)
    let (st, v) = authed(
        &client,
        secret,
        reqwest::Method::POST,
        &format!("{base}/v3/workspaces"),
        Some(json!({"id": "raw-secret-ws"})),
    )
    .await;
    assert_eq!(st, 401, "raw secret bearer: {v}");
    assert_eq!(v["detail"].as_str().unwrap_or(""), "Invalid JWT", "{v}");

    // peer token can hit its own peer route
    let (st, v) = authed(
        &client,
        &peer_a,
        reqwest::Method::POST,
        &format!("{base}/v3/workspaces/alpha/peers/alice/search"),
        Some(json!({"query": "x", "limit": 5})),
    )
    .await;
    assert_eq!(st, 200, "peer own search: {v}");
}


#[tokio::test]
async fn llm_deriver_falls_back_when_provider_fails() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("dropin-llm-fb.db");
    let mut c = cfg(db.to_str().unwrap());
    c.local_deriver = false;
    c.deriver_enabled = true;
    c.inline_deriver = true;
    c.openai_api_key = Some("sk-test-not-a-real-key".into());
    c.openai_base_url = Some("http://127.0.0.1:1".into());
    c.embed_messages = true;
    let srv = spawn_configured(c).await.expect("spawn");
    let client = http();
    let base = &srv.base;
    let ws = "fb-app";
    let _ = json_req(
        &client,
        reqwest::Method::POST,
        &format!("{base}/v3/workspaces"),
        Some(json!({"id": ws})),
    )
    .await;
    let _ = json_req(
        &client,
        reqwest::Method::POST,
        &format!("{base}/v3/workspaces/{ws}/peers"),
        Some(json!({"id": "alice"})),
    )
    .await;
    let _ = json_req(
        &client,
        reqwest::Method::POST,
        &format!("{base}/v3/workspaces/{ws}/sessions"),
        Some(json!({"id": "oat-milk", "peers": {"alice": {}}})),
    )
    .await;
    let oat = "I've been drinking oat milk in my coffee ever since Priya recommended it last month.";
    let (st, msgs, _) = json_req(
        &client,
        reqwest::Method::POST,
        &format!("{base}/v3/workspaces/{ws}/sessions/oat-milk/messages"),
        Some(json!({"messages": [{"peer_id": "alice", "content": oat}]})),
    )
    .await;
    assert_eq!(st, 201, "message create must not 500 on llm deriver failure: {msgs}");

    let (st, rep, _) = json_req(
        &client,
        reqwest::Method::POST,
        &format!("{base}/v3/workspaces/{ws}/peers/alice/representation"),
        Some(json!({})),
    )
    .await;
    assert_eq!(st, 200, "{rep}");
    let text = if rep.is_string() {
        rep.as_str().unwrap_or("").to_string()
    } else {
        rep.to_string()
    };
    assert!(
        text.to_lowercase().contains("oat") || text.to_lowercase().contains("priya") || text.to_lowercase().contains("said"),
        "extractive fallback should store a representation: {text}"
    );
}

#[tokio::test]
async fn openrouter_base_selects_prefixed_embedding_model() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("dropin-or-emb.db");
    let mut c = cfg(db.to_str().unwrap());
    c.openai_base_url = Some("https://openrouter.ai/api/v1".into());
    c.openai_api_key = Some("sk-test".into());
    let srv = spawn_configured(c).await.expect("spawn");
    assert_eq!(srv.state.embedding_model, "openai/text-embedding-3-small");
}


#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn llm_deriver_saves_explicit_as_is() {
    use axum::extract::Json;
    use axum::http::StatusCode;
    use axum::routing::post;
    use axum::Router;
    use tokio::net::TcpListener;

    // Dedicated OS thread so inline `block_on` (sync recv on the deriver
    // worker) cannot starve the mock the way a current-thread test runtime does.
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .expect("mock llm rt");
        rt.block_on(async move {
            let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind mock llm");
            tx.send(listener.local_addr().expect("addr")).ok();
            let mixed = serde_json::json!({
                "choices": [{
                    "message": {
                        "content": "{\"explicit\":[{\"content\":\"alice drinks oat milk in her coffee\"},{\"content\":\"alice started drinking oat milk after Priya recommended it\"},{\"content\":\"tutor has been drinking oat milk in coffee since July 2026\"},{\"content\":\"tutor received a recommendation for oat milk from Priya\"},{\"content\":\"tutor asked alice how the oat milk has been treating her\"},{\"content\":\"tutor thinks Priya has good taste\"},{\"content\":\"tutor recognizes Priya's taste in food or beverages.\"},{\"content\":\"tutor is aware that Priya recommended oat milk to alice.\"}]}"
                    }
                }]
            });
            let app = Router::new().route(
                "/chat/completions",
                post(move |_: Json<Value>| {
                    let mixed = mixed.clone();
                    async move { (StatusCode::OK, Json(mixed)) }
                }),
            );
            let _ = axum::serve(listener, app).await;
        });
    });
    let addr = rx.recv().expect("mock llm addr");

    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("dropin-mixed-subj.db");
    let mut c = cfg(db.to_str().unwrap());
    c.local_deriver = false;
    c.deriver_enabled = true;
    c.inline_deriver = true;
    c.embed_messages = false;
    c.openai_api_key = Some("sk-test-mock".into());
    c.openai_base_url = Some(format!("http://{addr}"));
    let srv = spawn_configured(c).await.expect("spawn");
    let client = http();
    let base = &srv.base;
    let ws = "mixed-subj";
    let _ = json_req(&client, reqwest::Method::POST, &format!("{base}/v3/workspaces"), Some(json!({"id": ws}))).await;
    let _ = json_req(&client, reqwest::Method::POST, &format!("{base}/v3/workspaces/{ws}/peers"), Some(json!({"id": "alice"}))).await;
    let _ = json_req(&client, reqwest::Method::POST, &format!("{base}/v3/workspaces/{ws}/peers"), Some(json!({"id": "tutor"}))).await;
    let _ = json_req(
        &client,
        reqwest::Method::POST,
        &format!("{base}/v3/workspaces/{ws}/sessions"),
        Some(json!({"id": "oat-milk", "peers": {"alice": {}, "tutor": {}}})),
    )
    .await;
    let oat = "I've been drinking oat milk in my coffee ever since Priya recommended it last month.";
    let tutor_line = "Nice — Priya has good taste. How has the oat milk been treating you?";
    let (st, msgs, _) = json_req(
        &client,
        reqwest::Method::POST,
        &format!("{base}/v3/workspaces/{ws}/sessions/oat-milk/messages"),
        Some(json!({"messages": [
            {"peer_id": "alice", "content": oat},
            {"peer_id": "tutor", "content": tutor_line}
        ]})),
    )
    .await;
    assert_eq!(st, 201, "message create: {msgs}");

    let (st, listed, _) = json_req(
        &client,
        reqwest::Method::POST,
        &format!("{base}/v3/workspaces/{ws}/conclusions/list"),
        Some(json!({})),
    )
    .await;
    assert_eq!(st, 200, "{listed}");
    let items = listed["items"].as_array().cloned().unwrap_or_default();
    let alice: Vec<String> = items
        .iter()
        .filter(|c| c["observed_id"].as_str() == Some("alice"))
        .filter_map(|c| c["content"].as_str().map(|s| s.to_lowercase()))
        .collect();
    let tutor: Vec<String> = items
        .iter()
        .filter(|c| c["observed_id"].as_str() == Some("tutor"))
        .filter_map(|c| c["content"].as_str().map(|s| s.to_lowercase()))
        .collect();
    // Python stores PromptRepresentation.explicit[] as-is (no speaker post-filter).
    // The mock returns mixed alice+tutor facts on every deriver call, so both
    // collections keep the whole explicit list.
    assert!(
        alice.iter().any(|c| c.contains("oat")),
        "alice should keep oat-milk facts: {alice:?}"
    );
    assert!(
        tutor.iter().any(|c| c.contains("aware")),
        "tutor-subject awareness must be kept: {tutor:?}"
    );
    assert!(
        tutor.iter().any(|c| c.contains("recognizes") || c.contains("recognises")),
        "tutor-subject recognition must be kept: {tutor:?}"
    );
    assert!(
        alice.iter().any(|c| c.starts_with("tutor ")),
        "no post-filter: alice collection keeps model-emitted tutor facts: {alice:?}"
    );
    assert!(
        tutor.iter().any(|c| c.starts_with("alice ")),
        "no post-filter: tutor collection keeps model-emitted alice facts: {tutor:?}"
    );
}



#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn representation_one_call_per_observed_fans_out() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Arc;

    use axum::extract::Json;
    use axum::http::StatusCode;
    use axum::routing::post;
    use axum::Router;
    use tokio::net::TcpListener;

    let calls = Arc::new(AtomicUsize::new(0));
    let calls_h = calls.clone();
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .expect("mock llm rt");
        rt.block_on(async move {
            let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind mock llm");
            tx.send(listener.local_addr().expect("addr")).ok();
            let app = Router::new().route(
                "/chat/completions",
                post(move |Json(body): Json<Value>| {
                    let calls = calls_h.clone();
                    async move {
                        calls.fetch_add(1, Ordering::SeqCst);
                        let prompt = body["messages"]
                            .as_array()
                            .into_iter()
                            .flatten()
                            .find(|m| m["role"].as_str() == Some("user"))
                            .and_then(|m| m["content"].as_str())
                            .unwrap_or("");
                        let explicit = if prompt.contains("Target peer:\ntutor") {
                            "[{\"content\":\"tutor is aware that Priya has recommended oat milk to alice\"},{\"content\":\"tutor is engaged in a conversation about oat milk with alice\"},{\"content\":\"tutor knows Priya\"}]"
                        } else {
                            "[{\"content\":\"alice has been drinking oat milk in her coffee\"},{\"content\":\"Priya recommended oat milk to alice\"}]"
                        };
                        let mixed = serde_json::json!({
                            "choices": [{
                                "message": {
                                    "content": format!("{{\"explicit\":{explicit}}}")
                                }
                            }]
                        });
                        (StatusCode::OK, Json(mixed))
                    }
                }),
            );
            let _ = axum::serve(listener, app).await;
        });
    });
    let addr = rx.recv().expect("mock llm addr");

    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("dropin-fanout.db");
    let mut c = cfg(db.to_str().unwrap());
    c.local_deriver = false;
    c.deriver_enabled = true;
    c.inline_deriver = true;
    c.embed_messages = false;
    c.openai_api_key = Some("sk-test-mock".into());
    c.openai_base_url = Some(format!("http://{addr}"));
    let srv = spawn_configured(c).await.expect("spawn");
    let client = http();
    let base = &srv.base;
    let ws = "fanout-obs";
    let _ = json_req(&client, reqwest::Method::POST, &format!("{base}/v3/workspaces"), Some(json!({"id": ws}))).await;
    let _ = json_req(&client, reqwest::Method::POST, &format!("{base}/v3/workspaces/{ws}/peers"), Some(json!({"id": "alice"}))).await;
    let _ = json_req(&client, reqwest::Method::POST, &format!("{base}/v3/workspaces/{ws}/peers"), Some(json!({"id": "tutor"}))).await;
    let _ = json_req(
        &client,
        reqwest::Method::POST,
        &format!("{base}/v3/workspaces/{ws}/sessions"),
        Some(json!({"id": "oat-milk", "peers": {
            "alice": {},
            "tutor": {"observe_others": true}
        }})),
    )
    .await;
    let oat = "I've been drinking oat milk in my coffee ever since Priya recommended it last month.";
    let tutor_line = "Nice — Priya has good taste. How has the oat milk been treating you?";
    let (st, msgs, _) = json_req(
        &client,
        reqwest::Method::POST,
        &format!("{base}/v3/workspaces/{ws}/sessions/oat-milk/messages"),
        Some(json!({"messages": [
            {"peer_id": "alice", "content": oat},
            {"peer_id": "tutor", "content": tutor_line}
        ]})),
    )
    .await;
    assert_eq!(st, 201, "message create: {msgs}");

    let n = calls.load(Ordering::SeqCst);
    assert_eq!(
        n, 2,
        "one LLM call per observed/sender (2 senders), not per (observer,observed) pair: {n}"
    );

    let (st, listed, _) = json_req(
        &client,
        reqwest::Method::POST,
        &format!("{base}/v3/workspaces/{ws}/conclusions/list"),
        Some(json!({})),
    )
    .await;
    assert_eq!(st, 200, "{listed}");
    let items = listed["items"].as_array().cloned().unwrap_or_default();
    let pair = |observer: &str, observed: &str| -> Vec<String> {
        items
            .iter()
            .filter(|c| c["observer_id"].as_str() == Some(observer) && c["observed_id"].as_str() == Some(observed))
            .filter_map(|c| c["content"].as_str().map(|s| s.to_lowercase()))
            .collect()
    };
    let tutor_self = pair("tutor", "tutor");
    let tutor_alice = pair("tutor", "alice");
    let alice_self = pair("alice", "alice");
    assert!(
        tutor_self.iter().any(|c| c.contains("aware") || c.contains("knows") || c.contains("engaged")),
        "tutor self-collection is awareness-only: {tutor_self:?}"
    );
    assert!(
        tutor_self.iter().all(|c| !c.contains("tutor has been drinking") && !c.contains("alice has been drinking")),
        "tutor self-collection must not claim the drink: {tutor_self:?}"
    );
    assert!(
        tutor_alice.iter().any(|c| c.contains("oat") || c.contains("priya recommended")),
        "(tutor, alice) must copy alice-job drink facts: {tutor_alice:?}"
    );
    assert!(
        alice_self.iter().any(|c| c.contains("oat") || c.contains("priya")),
        "alice self-collection keeps drink facts: {alice_self:?}"
    );
}

/// Local extractive deriver: one derive per sender, same explicit[] copied to
/// every observe_others observer as (observer, observed=sender). Alice's
/// first-person drink must not land on tutor self-collection.
#[tokio::test]
async fn local_deriver_copies_sender_facts_to_observers() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("dropin-local-fanout.db");
    let srv = spawn_configured(cfg(db.to_str().unwrap()))
        .await
        .expect("spawn");
    let client = http();
    let base = &srv.base;
    let ws = "local-fanout";
    let _ = json_req(&client, reqwest::Method::POST, &format!("{base}/v3/workspaces"), Some(json!({"id": ws}))).await;
    let _ = json_req(&client, reqwest::Method::POST, &format!("{base}/v3/workspaces/{ws}/peers"), Some(json!({"id": "alice"}))).await;
    let _ = json_req(&client, reqwest::Method::POST, &format!("{base}/v3/workspaces/{ws}/peers"), Some(json!({"id": "tutor"}))).await;
    let _ = json_req(
        &client,
        reqwest::Method::POST,
        &format!("{base}/v3/workspaces/{ws}/sessions"),
        Some(json!({"id": "oat-milk", "peers": {
            "alice": {},
            "tutor": {"observe_others": true}
        }})),
    )
    .await;
    let oat = "I've been drinking oat milk in my coffee ever since Priya recommended it last month.";
    let (st, msgs, _) = json_req(
        &client,
        reqwest::Method::POST,
        &format!("{base}/v3/workspaces/{ws}/sessions/oat-milk/messages"),
        Some(json!({"messages": [{"peer_id": "alice", "content": oat}]})),
    )
    .await;
    assert_eq!(st, 201, "message create: {msgs}");

    let (st, listed, _) = json_req(
        &client,
        reqwest::Method::POST,
        &format!("{base}/v3/workspaces/{ws}/conclusions/list"),
        Some(json!({})),
    )
    .await;
    assert_eq!(st, 200, "{listed}");
    let items = listed["items"].as_array().cloned().unwrap_or_default();
    let pair = |observer: &str, observed: &str| -> Vec<String> {
        items
            .iter()
            .filter(|c| c["observer_id"].as_str() == Some(observer) && c["observed_id"].as_str() == Some(observed))
            .filter_map(|c| c["content"].as_str().map(|s| s.to_lowercase()))
            .collect()
    };
    let alice_self = pair("alice", "alice");
    let tutor_alice = pair("tutor", "alice");
    let tutor_self = pair("tutor", "tutor");
    assert!(
        alice_self.iter().any(|c| c.contains("oat") || c.contains("priya")),
        "alice self-collection keeps extractive drink facts: {alice_self:?}"
    );
    assert!(
        tutor_alice.iter().any(|c| c.contains("oat") || c.contains("priya")),
        "(tutor, alice) must copy the same alice-sender conclusions: {tutor_alice:?}"
    );
    {
        let mut a = alice_self.clone();
        let mut t = tutor_alice.clone();
        a.sort();
        t.sort();
        assert_eq!(
            a, t,
            "python saves the same explicit[] to every observer: alice={alice_self:?} tutor_alice={tutor_alice:?}"
        );
    }
    assert!(
        tutor_self.is_empty()
            || tutor_self.iter().all(|c| !c.contains("oat") && !c.contains("i've been drinking") && !c.contains("alice said")),
        "tutor self-collection must not receive alice-sender first-person facts: {tutor_self:?}"
    );
    assert!(
        items.iter().filter(|c| c["observed_id"].as_str() == Some("alice")).count() >= 2,
        "alice-sender conclusions exist for more than one observer: {listed}"
    );
}

#[tokio::test]
async fn session_get_or_create_404s_after_delete() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("dropin-sess-404.db");
    // Soft-delete stays inactive until process_queue; disable auto-deriver so
    // kick_deriver does not immediately purge (get-or-create 404s on inactive).
    let mut c = cfg(db.to_str().unwrap());
    c.auto_deriver = false;
    c.inline_deriver = false;
    let srv = spawn_configured(c)
        .await
        .expect("spawn");
    let c = http();
    let base = &srv.base;
    let ws = "tomb-ws";
    let sid = "oat-milk";
    let _ = json_req(
        &c,
        reqwest::Method::POST,
        &format!("{base}/v3/workspaces"),
        Some(json!({"id": ws})),
    )
    .await;
    let (st, body, _) = json_req(
        &c,
        reqwest::Method::POST,
        &format!("{base}/v3/workspaces/{ws}/sessions"),
        Some(json!({"id": sid, "peers": {"alice": {}, "tutor": {}}})),
    )
    .await;
    assert!(st == 200 || st == 201, "create session: {st} {body}");

    let (st, body, _) = json_req(
        &c,
        reqwest::Method::DELETE,
        &format!("{base}/v3/workspaces/{ws}/sessions/{sid}"),
        None,
    )
    .await;
    assert_eq!(st, 202, "delete: {body}");

    let (st, listed, _) = json_req(
        &c,
        reqwest::Method::POST,
        &format!("{base}/v3/workspaces/{ws}/sessions/list"),
        Some(json!({})),
    )
    .await;
    assert_eq!(st, 200, "{listed}");
    let empty: Vec<Value> = Vec::new();
    let ids: Vec<&str> = listed["items"]
        .as_array()
        .unwrap_or(&empty)
        .iter()
        .filter_map(|s| s["id"].as_str())
        .collect();
    assert!(!ids.contains(&sid), "list still shows inactive: {listed}");

    let (st, body, _) = json_req(
        &c,
        reqwest::Method::POST,
        &format!("{base}/v3/workspaces/{ws}/sessions"),
        Some(json!({"id": sid})),
    )
    .await;
    assert_eq!(st, 404, "get-or-create after delete must 404, got {st} {body}");
    let detail = body["detail"].as_str().unwrap_or("");
    assert!(
        detail.contains("Session oat-milk not found in workspace tomb-ws"),
        "python-shaped detail: {body}"
    );

    let (st, body, _) = json_req(
        &c,
        reqwest::Method::POST,
        &format!("{base}/v3/workspaces/{ws}/sessions/{sid}/messages"),
        Some(json!({"messages": [{"peer_id": "alice", "content": "hi"}]})),
    )
    .await;
    assert_eq!(st, 404, "add_messages after delete must 404, got {st} {body}");
}

#[tokio::test]
async fn representation_http_uses_python_markdown() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("dropin-repr-md.db");
    let srv = spawn_configured(cfg(db.to_str().unwrap()))
        .await
        .expect("spawn");
    let c = http();
    let base = &srv.base;
    let ws = "md-ws";
    let _ = json_req(
        &c,
        reqwest::Method::POST,
        &format!("{base}/v3/workspaces"),
        Some(json!({"id": ws})),
    )
    .await;
    let _ = json_req(
        &c,
        reqwest::Method::POST,
        &format!("{base}/v3/workspaces/{ws}/peers"),
        Some(json!({"id": "alice"})),
    )
    .await;
    let _ = json_req(
        &c,
        reqwest::Method::POST,
        &format!("{base}/v3/workspaces/{ws}/sessions"),
        Some(json!({"id": "s1", "peers": {"alice": {}}})),
    )
    .await;
    let _ = json_req(
        &c,
        reqwest::Method::POST,
        &format!("{base}/v3/workspaces/{ws}/sessions/s1/messages"),
        Some(json!({"messages": [{"peer_id": "alice", "content": "I've been drinking oat milk in my coffee."}]})),
    )
    .await;
    let (st, rep, _) = json_req(
        &c,
        reqwest::Method::POST,
        &format!("{base}/v3/workspaces/{ws}/peers/alice/representation"),
        Some(json!({})),
    )
    .await;
    assert_eq!(st, 200, "{rep}");
    let text = rep["representation"].as_str().unwrap_or("");
    assert!(
        text.contains("## Explicit Observations"),
        "python markdown header: {text}"
    );
    assert!(
        !text.contains("EXPLICIT:"),
        "HTTP body must not use dialect EXPLICIT: headers: {text}"
    );
    assert!(
        !text.contains("DEDUCTIVE:") && !text.contains("INDUCTIVE:") && !text.contains("CONTRADICTION:"),
        "HTTP body must not include empty dialect level headers: {text}"
    );
    assert!(
        text.lines().any(|l| l.starts_with('[') && !l.chars().next().unwrap().is_ascii_digit()),
        "unnumbered timestamped lines: {text}"
    );
}

#[tokio::test]
async fn two_messages_enqueue_two_representation_units_not_summary() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("dropin-q2.db");
    let mut c = cfg(db.to_str().unwrap());
    c.auto_deriver = false;
    c.inline_deriver = false;
    let srv = spawn_configured(c).await.expect("spawn");
    let client = http();
    let base = &srv.base;
    let ws = "q2-ws";
    let _ = json_req(
        &client,
        reqwest::Method::POST,
        &format!("{base}/v3/workspaces"),
        Some(json!({"id": ws})),
    )
    .await;
    let _ = json_req(
        &client,
        reqwest::Method::POST,
        &format!("{base}/v3/workspaces/{ws}/peers"),
        Some(json!({"id": "alice"})),
    )
    .await;
    let _ = json_req(
        &client,
        reqwest::Method::POST,
        &format!("{base}/v3/workspaces/{ws}/peers"),
        Some(json!({"id": "tutor"})),
    )
    .await;
    let _ = json_req(
        &client,
        reqwest::Method::POST,
        &format!("{base}/v3/workspaces/{ws}/sessions"),
        Some(json!({"id": "oat-milk", "peers": {"alice": {}, "tutor": {}}})),
    )
    .await;
    let (st, _, _) = json_req(
        &client,
        reqwest::Method::POST,
        &format!("{base}/v3/workspaces/{ws}/sessions/oat-milk/messages"),
        Some(json!({"messages": [
            {"peer_id": "alice", "content": "I've been drinking oat milk in my coffee ever since Priya recommended it last month."},
            {"peer_id": "tutor", "content": "Nice — Priya has good taste. How has the oat milk been treating you?"}
        ]})),
    )
    .await;
    assert_eq!(st, 201);
    let (st, q, _) = json_req(
        &client,
        reqwest::Method::GET,
        &format!("{base}/v3/workspaces/{ws}/queue/status"),
        None,
    )
    .await;
    assert_eq!(st, 200, "{q}");
    assert_eq!(
        q["total_work_units"].as_i64().unwrap_or(-1),
        2,
        "python enqueue for two senders with observe_others=false is 2 representation units: {q}"
    );
    process_queue(&srv.state).expect("drain");
    let (st, q, _) = json_req(
        &client,
        reqwest::Method::GET,
        &format!("{base}/v3/workspaces/{ws}/queue/status"),
        None,
    )
    .await;
    assert_eq!(st, 200, "{q}");
    assert_eq!(
        q["total_work_units"].as_i64().unwrap_or(-1),
        2,
        "no extra summary/dream/webhook units after drain: {q}"
    );
    assert_eq!(q["completed_work_units"].as_i64().unwrap_or(-1), 2, "{q}");
    assert_eq!(q["pending_work_units"].as_i64().unwrap_or(-1), 0, "{q}");
}


#[tokio::test]
async fn dropin_chat_sse_streams_tokens() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("dropin-sse.db");
    let srv = spawn_configured(cfg(db.to_str().unwrap()))
        .await
        .expect("spawn");
    let c = http();
    let base = &srv.base;
    let ws = "sse-ws";
    let _ = json_req(
        &c,
        reqwest::Method::POST,
        &format!("{base}/v3/workspaces"),
        Some(json!({"id": ws})),
    )
    .await;
    let _ = json_req(
        &c,
        reqwest::Method::POST,
        &format!("{base}/v3/workspaces/{ws}/peers"),
        Some(json!({"id": "alice"})),
    )
    .await;
    let _ = json_req(
        &c,
        reqwest::Method::POST,
        &format!("{base}/v3/workspaces/{ws}/sessions"),
        Some(json!({"id": "s1", "peers": {"alice": {}}})),
    )
    .await;
    let _ = json_req(
        &c,
        reqwest::Method::POST,
        &format!("{base}/v3/workspaces/{ws}/sessions/s1/messages"),
        Some(json!({"messages": [{"peer_id": "alice", "content": "I've been drinking oat milk in my coffee ever since Priya recommended it last month."}]})),
    )
    .await;

    let resp = c
        .post(format!("{base}/v3/workspaces/{ws}/chat"))
        .json(&json!({"query": "what does alice drink?", "stream": true}))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status().as_u16(), 200);
    let ctype = resp
        .headers()
        .get(reqwest::header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("");
    assert!(
        ctype.starts_with("text/event-stream"),
        "content-type {ctype}"
    );
    let body = resp.text().await.unwrap();
    let data_frames: Vec<&str> = body
        .split("\n\n")
        .filter(|f| f.trim_start().starts_with("data:"))
        .collect();
    let delta_frames: Vec<&str> = data_frames
        .iter()
        .copied()
        .filter(|f| f.contains("delta") && f.contains("content"))
        .collect();
    assert!(
        delta_frames.len() > 1,
        "expected multiple delta.content frames, got {} in {body}",
        delta_frames.len()
    );
    assert!(
        data_frames.iter().any(|f| f.contains("\"done\":true") || f.contains("\"done\": true")),
        "missing done:true frame: {body}"
    );
}

#[tokio::test]
async fn dropin_workspace_delete_is_queued() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("dropin-ws-del.db");
    let mut c = cfg(db.to_str().unwrap());
    c.auto_deriver = false;
    c.inline_deriver = false;
    let srv = spawn_configured(c).await.expect("spawn");
    let client = http();
    let base = &srv.base;
    let ws = "del-ws";
    let _ = json_req(
        &client,
        reqwest::Method::POST,
        &format!("{base}/v3/workspaces"),
        Some(json!({"id": ws})),
    )
    .await;
    let _ = json_req(
        &client,
        reqwest::Method::POST,
        &format!("{base}/v3/workspaces/{ws}/peers"),
        Some(json!({"id": "alice"})),
    )
    .await;
    let _ = json_req(
        &client,
        reqwest::Method::POST,
        &format!("{base}/v3/workspaces/{ws}/sessions"),
        Some(json!({"id": "live", "peers": {"alice": {}}})),
    )
    .await;

    // active session blocks
    let (st, v, _) = json_req(
        &client,
        reqwest::Method::DELETE,
        &format!("{base}/v3/workspaces/{ws}"),
        None,
    )
    .await;
    assert_eq!(st, 409, "{v}");
    assert!(
        v["detail"]
            .as_str()
            .unwrap_or("")
            .contains("active session"),
        "{v}"
    );

    // soft-delete session: inactive must not block
    let (st, _, _) = json_req(
        &client,
        reqwest::Method::DELETE,
        &format!("{base}/v3/workspaces/{ws}/sessions/live"),
        None,
    )
    .await;
    assert_eq!(st, 202);

    let (st, v, _) = json_req(
        &client,
        reqwest::Method::DELETE,
        &format!("{base}/v3/workspaces/{ws}"),
        None,
    )
    .await;
    assert_eq!(st, 202, "{v}");
    assert_eq!(v["message"], "Workspace deletion accepted");

    // still fetchable (PUT, since GET workspace is 405 like Python)
    let (st, v, _) = json_req(
        &client,
        reqwest::Method::PUT,
        &format!("{base}/v3/workspaces/{ws}"),
        Some(json!({"metadata": {"still": "here"}})),
    )
    .await;
    assert_eq!(st, 200, "workspace must remain until deriver deletion: {v}");

    process_queue(&srv.state).expect("drain deletion");

    let (st, v, _) = json_req(
        &client,
        reqwest::Method::PUT,
        &format!("{base}/v3/workspaces/{ws}"),
        Some(json!({"metadata": {}})),
    )
    .await;
    assert_eq!(st, 404, "workspace gone after process_queue: {v}");
}

#[tokio::test]
async fn dropin_representation_search_query_ranks() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("dropin-rep-search.db");
    let mut c = cfg(db.to_str().unwrap());
    c.test_query_embedding = Some(vec![1.0, 0.0, 0.0]);
    let srv = spawn_configured(c).await.expect("spawn");
    let client = http();
    let base = &srv.base;
    let ws = "rep-search";
    let _ = json_req(
        &client,
        reqwest::Method::POST,
        &format!("{base}/v3/workspaces"),
        Some(json!({"id": ws})),
    )
    .await;
    let _ = json_req(
        &client,
        reqwest::Method::POST,
        &format!("{base}/v3/workspaces/{ws}/peers"),
        Some(json!({"id": "alice"})),
    )
    .await;
    let created = client
        .post(format!("{base}/v3/workspaces/{ws}/conclusions"))
        .json(&json!({"conclusions": [
            {"content": "alice drinks oat milk recommended by Priya", "observer_id": "alice", "observed_id": "alice"},
            {"content": "unrelated zebra facts about the savanna", "observer_id": "alice", "observed_id": "alice"}
        ]}))
        .send()
        .await
        .unwrap();
    assert_eq!(created.status().as_u16(), 201, "{}", created.status());
    let items: Value = created.json().await.unwrap();
    let arr = items.as_array().unwrap();
    let near_id = arr[0]["id"].as_str().unwrap();
    let far_id = arr[1]["id"].as_str().unwrap();
    srv.state
        .store
        .upsert_conclusion_embedding(near_id, &[1.0, 0.0, 0.0])
        .unwrap();
    srv.state
        .store
        .upsert_conclusion_embedding(far_id, &[0.0, 1.0, 0.0])
        .unwrap();

    let (st, all, _) = json_req(
        &client,
        reqwest::Method::POST,
        &format!("{base}/v3/workspaces/{ws}/peers/alice/representation"),
        Some(json!({"max_conclusions": 10})),
    )
    .await;
    assert_eq!(st, 200, "{all}");
    let all_text = all["representation"].as_str().unwrap_or("");
    assert!(
        all_text.contains("oat milk") && all_text.contains("zebra"),
        "both facts without search_query: {all_text}"
    );

    let (st, ranked, _) = json_req(
        &client,
        reqwest::Method::POST,
        &format!("{base}/v3/workspaces/{ws}/peers/alice/representation"),
        Some(json!({
            "search_query": "zzzz-no-lexical",
            "search_top_k": 1,
            "search_max_distance": 0.2,
            "include_most_frequent": false,
            "max_conclusions": 1
        })),
    )
    .await;
    assert_eq!(st, 200, "{ranked}");
    let text = ranked["representation"].as_str().unwrap_or("");
    assert!(
        text.contains("oat milk"),
        "semantic slice should keep near fact: {text}"
    );
    assert!(
        !text.contains("zebra"),
        "semantic slice should drop far fact: {text}"
    );
}

#[tokio::test]
async fn dropin_oversized_message_is_422() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("dropin-oversized.db");
    let srv = spawn_configured(cfg(db.to_str().unwrap()))
        .await
        .expect("spawn");
    let c = http();
    let base = &srv.base;
    let ws = "big-ws";
    let _ = json_req(
        &c,
        reqwest::Method::POST,
        &format!("{base}/v3/workspaces"),
        Some(json!({"id": ws})),
    )
    .await;
    let _ = json_req(
        &c,
        reqwest::Method::POST,
        &format!("{base}/v3/workspaces/{ws}/peers"),
        Some(json!({"id": "alice"})),
    )
    .await;
    let _ = json_req(
        &c,
        reqwest::Method::POST,
        &format!("{base}/v3/workspaces/{ws}/sessions"),
        Some(json!({"id": "s1", "peers": {"alice": {}}})),
    )
    .await;
    let big = "x".repeat(25_001);
    let (st, v, _) = json_req(
        &c,
        reqwest::Method::POST,
        &format!("{base}/v3/workspaces/{ws}/sessions/s1/messages"),
        Some(json!({"messages": [{"peer_id": "alice", "content": big}]})),
    )
    .await;
    assert_eq!(st, 422, "{v}");
}


#[tokio::test]
async fn dropin_openai_stream_final_only_uses_tools_then_sse() {
    use std::sync::{Arc, Mutex};

    use axum::http::{header, StatusCode};
    use axum::response::{IntoResponse, Response};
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
    let db = dir.path().join("dropin-stream.db");
    let mut c = cfg(db.to_str().unwrap());
    c.local_deriver = false;
    c.embed_messages = false;
    c.openai_api_key = Some("sk-test".into());
    c.openai_base_url = Some(format!("http://{addr}"));
    let srv = spawn_configured(c).await.expect("spawn");
    let client = http();
    let base = &srv.base;
    let (st, _, _) = json_req(
        &client,
        reqwest::Method::POST,
        &format!("{base}/v3/workspaces"),
        Some(json!({"id": "stream-ws"})),
    )
    .await;
    assert!(st == 200 || st == 201, "workspace {st}");

    let resp = client
        .post(format!("{base}/v3/workspaces/stream-ws/chat"))
        .json(&json!({"query": "what does alice drink?", "stream": true}))
        .send()
        .await
        .expect("chat");
    assert_eq!(resp.status().as_u16(), 200);
    let ctype = resp
        .headers()
        .get(reqwest::header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("")
        .to_string();
    assert!(
        ctype.starts_with("text/event-stream"),
        "stream content-type {ctype}"
    );
    let body = resp.text().await.unwrap_or_default();
    assert!(
        body.contains("hello"),
        "SSE body should contain streamed hello: {body}"
    );

    let reqs = seen.lock().unwrap().clone();
    assert!(
        reqs.len() >= 2,
        "expected non-stream tool request then stream, got {reqs:?}"
    );
    let first_stream = reqs[0].get("stream").and_then(|s| s.as_bool()).unwrap_or(false);
    assert!(!first_stream, "first provider call should be non-stream: {}", reqs[0]);
    assert!(
        reqs[0].get("tools").is_some(),
        "first provider call should include tools: {}",
        reqs[0]
    );
    let stream_req = reqs
        .iter()
        .find(|b| b.get("stream").and_then(|s| s.as_bool()) == Some(true));
    assert!(stream_req.is_some(), "expected a stream=true provider call: {reqs:?}");
}

#[tokio::test]
async fn dropin_session_delete_queues_purge() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("dropin-sess-purge.db");
    let mut c = cfg(db.to_str().unwrap());
    c.auto_deriver = false;
    c.inline_deriver = false;
    let srv = spawn_configured(c).await.expect("spawn");
    let client = http();
    let base = &srv.base;
    let ws = "purge-ws";
    let sid = "oat-milk";
    let _ = json_req(
        &client,
        reqwest::Method::POST,
        &format!("{base}/v3/workspaces"),
        Some(json!({"id": ws})),
    )
    .await;
    let _ = json_req(
        &client,
        reqwest::Method::POST,
        &format!("{base}/v3/workspaces/{ws}/peers"),
        Some(json!({"id": "alice"})),
    )
    .await;
    let (st, _, _) = json_req(
        &client,
        reqwest::Method::POST,
        &format!("{base}/v3/workspaces/{ws}/sessions"),
        Some(json!({"id": sid, "peers": {"alice": {}}})),
    )
    .await;
    assert!(st == 200 || st == 201, "create session {st}");
    let (st, created, _) = json_req(
        &client,
        reqwest::Method::POST,
        &format!("{base}/v3/workspaces/{ws}/sessions/{sid}/messages"),
        Some(json!({"messages": [{"peer_id": "alice", "content": "keep me until purge"}]})),
    )
    .await;
    assert_eq!(st, 201, "{created}");
    let mid = created[0]["id"].as_str().expect("message id").to_string();

    let (st, body, _) = json_req(
        &client,
        reqwest::Method::DELETE,
        &format!("{base}/v3/workspaces/{ws}/sessions/{sid}"),
        None,
    )
    .await;
    assert_eq!(st, 202, "{body}");
    assert_eq!(body["message"], "Session deleted successfully");

    let (st, listed, _) = json_req(
        &client,
        reqwest::Method::POST,
        &format!("{base}/v3/workspaces/{ws}/sessions/{sid}/messages/list"),
        Some(json!({})),
    )
    .await;
    assert_eq!(st, 200, "messages remain until purge: {listed}");
    let empty: Vec<Value> = Vec::new();
    let ids: Vec<&str> = listed["items"]
        .as_array()
        .unwrap_or(&empty)
        .iter()
        .filter_map(|m| m["id"].as_str())
        .collect();
    assert!(ids.contains(&mid.as_str()), "listed after DELETE: {listed}");

    let (st, got, _) = json_req(
        &client,
        reqwest::Method::GET,
        &format!("{base}/v3/workspaces/{ws}/sessions/{sid}/messages/{mid}"),
        None,
    )
    .await;
    assert_eq!(st, 200, "get message still 200 until purge: {got}");

    process_queue(&srv.state).expect("drain deletion");

    let (st, gone, _) = json_req(
        &client,
        reqwest::Method::GET,
        &format!("{base}/v3/workspaces/{ws}/sessions/{sid}/messages/{mid}"),
        None,
    )
    .await;
    assert_eq!(st, 404, "message gone after process_queue: {gone}");
}

#[tokio::test]
async fn dropin_times_derived_ranks_most_frequent() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("dropin-times-derived.db");
    let srv = spawn_configured(cfg(db.to_str().unwrap()))
        .await
        .expect("spawn");
    let client = http();
    let base = &srv.base;
    let ws = "td-ws";
    let _ = json_req(
        &client,
        reqwest::Method::POST,
        &format!("{base}/v3/workspaces"),
        Some(json!({"id": ws})),
    )
    .await;
    let _ = json_req(
        &client,
        reqwest::Method::POST,
        &format!("{base}/v3/workspaces/{ws}/peers"),
        Some(json!({"id": "alice"})),
    )
    .await;

    let fact_a = "alice drinks oat milk recommended by Priya";
    let fact_b = "alice just adopted a unique newer zebra";
    let first = client
        .post(format!("{base}/v3/workspaces/{ws}/conclusions"))
        .json(&json!({"conclusions": [
            {"content": fact_a, "observer_id": "alice", "observed_id": "alice"}
        ]}))
        .send()
        .await
        .unwrap();
    assert_eq!(first.status().as_u16(), 201, "{}", first.status());
    let first_items: Value = first.json().await.unwrap();
    let first_id = first_items[0]["id"].as_str().unwrap().to_string();

    let second = client
        .post(format!("{base}/v3/workspaces/{ws}/conclusions"))
        .json(&json!({"conclusions": [
            {"content": fact_a, "observer_id": "alice", "observed_id": "alice"}
        ]}))
        .send()
        .await
        .unwrap();
    assert_eq!(second.status().as_u16(), 201, "{}", second.status());
    let second_items: Value = second.json().await.unwrap();
    assert_eq!(
        second_items[0]["id"].as_str().unwrap(),
        first_id,
        "duplicate insert must reinforce the existing row, not mint a new one: {second_items}"
    );

    let later = client
        .post(format!("{base}/v3/workspaces/{ws}/conclusions"))
        .json(&json!({"conclusions": [
            {"content": fact_b, "observer_id": "alice", "observed_id": "alice"}
        ]}))
        .send()
        .await
        .unwrap();
    assert_eq!(later.status().as_u16(), 201, "{}", later.status());

    let listed = srv
        .state
        .store
        .all_conclusions(ws, Some("alice"), Some("alice"), None)
        .expect("list");
    assert_eq!(listed.len(), 2, "two facts (reinforced + unique): {listed:?}");
    let a = listed.iter().find(|c| c.content == fact_a).expect("fact a");
    let b = listed.iter().find(|c| c.content == fact_b).expect("fact b");
    assert_eq!(a.times_derived, 2, "duplicate insert increments times_derived");
    assert_eq!(b.times_derived, 1);
    assert_eq!(a.id, first_id);

    let (st, ranked, _) = json_req(
        &client,
        reqwest::Method::POST,
        &format!("{base}/v3/workspaces/{ws}/peers/alice/representation"),
        Some(json!({
            "include_most_frequent": true,
            "max_conclusions": 2
        })),
    )
    .await;
    assert_eq!(st, 200, "{ranked}");
    let text = ranked["representation"].as_str().unwrap_or("");
    let pos_a = text.find("oat milk");
    let pos_b = text.find("zebra");
    assert!(pos_a.is_some(), "most-derived fact must appear: {text}");
    assert!(pos_b.is_some(), "recent unique fact still in blend: {text}");
    assert!(
        pos_a.unwrap() < pos_b.unwrap(),
        "times_derived ranking should place the reinforced fact before the unique newer one: {text}"
    );
}

#[tokio::test]
async fn session_context_scope_and_sessions_match_python() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("ctx-scope.db");
    let srv = spawn_configured(cfg(db.to_str().unwrap()))
        .await
        .expect("spawn");
    let c = http();
    let base = &srv.base;
    let ws = "ctx-scope";
    let _ = json_req(&c, reqwest::Method::POST, &format!("{base}/v3/workspaces"), Some(json!({"id": ws}))).await;
    let _ = json_req(&c, reqwest::Method::POST, &format!("{base}/v3/workspaces/{ws}/peers"), Some(json!({"id": "alice"}))).await;
    let _ = json_req(
        &c,
        reqwest::Method::POST,
        &format!("{base}/v3/workspaces/{ws}/sessions"),
        Some(json!({"id": "s1", "peers": {"alice": {}}})),
    )
    .await;
    let _ = json_req(
        &c,
        reqwest::Method::POST,
        &format!("{base}/v3/workspaces/{ws}/sessions"),
        Some(json!({"id": "s2", "peers": {"alice": {}}})),
    )
    .await;

    let (st, created, _) = json_req(
        &c,
        reqwest::Method::POST,
        &format!("{base}/v3/workspaces/{ws}/conclusions"),
        Some(json!({"conclusions": [
            {"content": "alice drinks oat milk in s1", "observer_id": "alice", "observed_id": "alice", "session_id": "s1"},
            {"content": "alice owns a zebra in s2", "observer_id": "alice", "observed_id": "alice", "session_id": "s2"}
        ]})),
    )
    .await;
    assert_eq!(st, 201, "{created}");

    // sessions without peer_target → 422
    let (st, v, _) = json_req(
        &c,
        reqwest::Method::GET,
        &format!("{base}/v3/workspaces/{ws}/sessions/s1/context?sessions=s1"),
        None,
    )
    .await;
    assert_eq!(st, 422, "sessions without peer_target: {v}");
    assert!(
        v["detail"].as_str().unwrap_or("").contains("peer_target")
            || v["detail"][0]["msg"].as_str().unwrap_or("").contains("peer_target"),
        "{v}"
    );

    // allowlist missing the route session → 422
    let (st, v, _) = json_req(
        &c,
        reqwest::Method::GET,
        &format!("{base}/v3/workspaces/{ws}/sessions/s1/context?peer_target=alice&sessions=s2"),
        None,
    )
    .await;
    assert_eq!(st, 422, "sessions missing current: {v}");
    assert!(
        v["detail"].as_str().unwrap_or("").contains("session_id must be included")
            || v["detail"][0]["msg"].as_str().unwrap_or("").contains("session_id must be included"),
        "{v}"
    );

    // sessions + scope → 422
    let (st, v, _) = json_req(
        &c,
        reqwest::Method::GET,
        &format!("{base}/v3/workspaces/{ws}/sessions/s1/context?peer_target=alice&sessions=s1&scope=crew"),
        None,
    )
    .await;
    assert_eq!(st, 422, "sessions+scope: {v}");

    // scope without peer_target → 422
    let (st, v, _) = json_req(
        &c,
        reqwest::Method::GET,
        &format!("{base}/v3/workspaces/{ws}/sessions/s1/context?scope=crew"),
        None,
    )
    .await;
    assert_eq!(st, 422, "scope without peer_target: {v}");

    // scope + peer_perspective → 422
    let (st, v, _) = json_req(
        &c,
        reqwest::Method::GET,
        &format!("{base}/v3/workspaces/{ws}/sessions/s1/context?scope=crew&peer_target=alice&peer_perspective=alice"),
        None,
    )
    .await;
    assert_eq!(st, 422, "scope+perspective: {v}");

    // unknown scope → 404
    let (st, v, _) = json_req(
        &c,
        reqwest::Method::GET,
        &format!("{base}/v3/workspaces/{ws}/sessions/s1/context?scope=missing&peer_target=alice"),
        None,
    )
    .await;
    assert_eq!(st, 404, "unknown scope: {v}");

    // sessions=s1 confines conclusions (oat in, zebra out)
    let (st, ctx, _) = json_req(
        &c,
        reqwest::Method::GET,
        &format!("{base}/v3/workspaces/{ws}/sessions/s1/context?peer_target=alice&sessions=s1"),
        None,
    )
    .await;
    assert_eq!(st, 200, "{ctx}");
    let rep = ctx["peer_representation"].as_str().unwrap_or("");
    assert!(rep.to_lowercase().contains("oat"), "s1 allowlist should keep oat: {rep}");
    assert!(!rep.to_lowercase().contains("zebra"), "s1 allowlist should drop zebra: {rep}");

    // sessions=s1,s2 includes both
    let (st, ctx, _) = json_req(
        &c,
        reqwest::Method::GET,
        &format!("{base}/v3/workspaces/{ws}/sessions/s1/context?peer_target=alice&sessions=s1,s2"),
        None,
    )
    .await;
    assert_eq!(st, 200, "{ctx}");
    let rep = ctx["peer_representation"].as_str().unwrap_or("");
    assert!(rep.to_lowercase().contains("oat"), "{rep}");
    assert!(rep.to_lowercase().contains("zebra"), "union allowlist should keep zebra: {rep}");

    // named scope resolves to its member sessions
    let (st, sc, _) = json_req(
        &c,
        reqwest::Method::POST,
        &format!("{base}/v3/workspaces/{ws}/scopes"),
        Some(json!({"id": "crew"})),
    )
    .await;
    assert!(st == 200 || st == 201, "{sc}");
    let (st, added, _) = json_req(
        &c,
        reqwest::Method::POST,
        &format!("{base}/v3/workspaces/{ws}/scopes/crew/sessions"),
        Some(json!({"session_ids": ["s1"]})),
    )
    .await;
    assert_eq!(st, 204, "{added}");
    let (st, ctx, _) = json_req(
        &c,
        reqwest::Method::GET,
        &format!("{base}/v3/workspaces/{ws}/sessions/s1/context?peer_target=alice&scope=crew"),
        None,
    )
    .await;
    assert_eq!(st, 200, "scope crew: {ctx}");
}

#[tokio::test]
async fn peer_jwt_cannot_read_other_peer_session_config() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("peer-cfg.db");
    let mut c = cfg(db.to_str().unwrap());
    let secret = "peer-cfg-secret";
    c.use_auth = true;
    c.jwt_secret = Some(secret.into());
    let srv = spawn_configured(c).await.expect("spawn");
    let client = http();
    let base = &srv.base;
    let admin = issue_hs256_jwt(secret, &json!({"ad": true, "t": "t"}));
    let alice = issue_hs256_jwt(secret, &json!({"w": "cfg-ws", "p": "alice", "t": "t"}));

    async fn authed(
        client: &reqwest::Client,
        token: &str,
        method: reqwest::Method,
        url: &str,
        body: Option<Value>,
    ) -> (u16, Value) {
        let mut req = client.request(method, url).bearer_auth(token);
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

    let (st, v) = authed(
        &client,
        &admin,
        reqwest::Method::POST,
        &format!("{base}/v3/workspaces"),
        Some(json!({"id": "cfg-ws"})),
    )
    .await;
    assert!(st == 200 || st == 201, "{v}");
    for peer in ["alice", "bob"] {
        let (st, v) = authed(
            &client,
            &admin,
            reqwest::Method::POST,
            &format!("{base}/v3/workspaces/cfg-ws/peers"),
            Some(json!({"id": peer})),
        )
        .await;
        assert!(st == 200 || st == 201, "{v}");
    }
    let (st, v) = authed(
        &client,
        &admin,
        reqwest::Method::POST,
        &format!("{base}/v3/workspaces/cfg-ws/sessions"),
        Some(json!({"id": "room", "peers": {"alice": {}, "bob": {}}})),
    )
    .await;
    assert!(st == 200 || st == 201, "{v}");

    let (st, v) = authed(
        &client,
        &alice,
        reqwest::Method::GET,
        &format!("{base}/v3/workspaces/cfg-ws/sessions/room/peers/bob/config"),
        None,
    )
    .await;
    assert_eq!(st, 401, "alice reading bob config: {v}");
    assert_eq!(
        v["detail"].as_str().unwrap_or(""),
        "JWT not permissioned for this resource",
        "{v}"
    );

    let (st, v) = authed(
        &client,
        &alice,
        reqwest::Method::GET,
        &format!("{base}/v3/workspaces/cfg-ws/sessions/room/peers/alice/config"),
        None,
    )
    .await;
    assert_eq!(st, 200, "alice reading own config: {v}");
}

#[tokio::test]
async fn upload_10k_text_is_one_message() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("upload-10k.db");
    let srv = spawn_configured(cfg(db.to_str().unwrap()))
        .await
        .expect("spawn");
    let c = http();
    let base = &srv.base;
    let _ = json_req(&c, reqwest::Method::POST, &format!("{base}/v3/workspaces"), Some(json!({"id": "up"}))).await;
    let _ = json_req(&c, reqwest::Method::POST, &format!("{base}/v3/workspaces/up/peers"), Some(json!({"id": "alice"}))).await;
    let _ = json_req(
        &c,
        reqwest::Method::POST,
        &format!("{base}/v3/workspaces/up/sessions"),
        Some(json!({"id": "s", "peers": {"alice": {}}})),
    )
    .await;

    let body = "x".repeat(10_000);
    let form = reqwest::multipart::Form::new().text("peer_id", "alice").part(
        "file",
        reqwest::multipart::Part::bytes(body.into_bytes())
            .file_name("note.txt")
            .mime_str("text/plain")
            .unwrap(),
    );
    let resp = c
        .post(format!("{base}/v3/workspaces/up/sessions/s/messages/upload"))
        .multipart(form)
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status().as_u16(), 201, "upload");
    let msgs: Value = resp.json().await.unwrap();
    let items = msgs.as_array().expect("array");
    assert_eq!(
        items.len(),
        1,
        "10k chars must be one 25k-chunk message, not 3x4000: {msgs}"
    );
    assert_eq!(items[0]["content"].as_str().unwrap().len(), 10_000);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn gemini_transport_create_search_query_skip_openai() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Arc;

    use axum::extract::Request;
    use axum::http::StatusCode;
    use axum::response::IntoResponse;
    use axum::routing::post;
    use axum::Json;
    use axum::Router;
    use tokio::net::TcpListener;

    let gemini = Arc::new(AtomicUsize::new(0));
    let openai = Arc::new(AtomicUsize::new(0));
    let g = gemini.clone();
    let o = openai.clone();
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .expect("mock embed rt");
        rt.block_on(async move {
            let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
            tx.send(listener.local_addr().expect("addr")).ok();
            let app = Router::new()
                .route(
                    "/embeddings",
                    post(move || {
                        let o = o.clone();
                        async move {
                            o.fetch_add(1, Ordering::SeqCst);
                            (
                                StatusCode::OK,
                                Json(json!({"data": [{"embedding": [0.1, 0.2, 0.3]}] })),
                            )
                        }
                    }),
                )
                .fallback(move |req: Request| {
                    let g = g.clone();
                    async move {
                        let path = req.uri().path().to_string();
                        if path.contains("embedContent") {
                            g.fetch_add(1, Ordering::SeqCst);
                            return (
                                StatusCode::OK,
                                Json(json!({"embedding": {"values": [0.4, 0.5, 0.6]}})),
                            )
                                .into_response();
                        }
                        StatusCode::NOT_FOUND.into_response()
                    }
                });
            let _ = axum::serve(listener, app).await;
        });
    });
    let addr = rx.recv().expect("mock addr");

    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("gemini-embed.db");
    let mut c = cfg(db.to_str().unwrap());
    c.local_deriver = false;
    c.embed_messages = true;
    c.embedding_transport = Some("gemini".into());
    c.gemini_api_key = Some("test-gemini-key".into());
    c.gemini_base_url = Some(format!("http://{addr}"));
    c.openai_api_key = Some("sk-openai-must-not-be-used".into());
    c.openai_base_url = Some(format!("http://{addr}"));
    let srv = spawn_configured(c).await.expect("spawn");
    let client = http();
    let base = &srv.base;
    let ws = "gem";
    let _ = json_req(&client, reqwest::Method::POST, &format!("{base}/v3/workspaces"), Some(json!({"id": ws}))).await;
    let _ = json_req(&client, reqwest::Method::POST, &format!("{base}/v3/workspaces/{ws}/peers"), Some(json!({"id": "alice"}))).await;
    let _ = json_req(
        &client,
        reqwest::Method::POST,
        &format!("{base}/v3/workspaces/{ws}/sessions"),
        Some(json!({"id": "s", "peers": {"alice": {}}})),
    )
    .await;

    let (st, msgs, _) = json_req(
        &client,
        reqwest::Method::POST,
        &format!("{base}/v3/workspaces/{ws}/sessions/s/messages"),
        Some(json!({"messages": [{"peer_id": "alice", "content": "Priya recommended oat milk"}]})),
    )
    .await;
    assert_eq!(st, 201, "{msgs}");
    let msg_id = msgs[0]["id"].as_str().unwrap().to_string();

    let mut stored = false;
    for _ in 0..80 {
        if srv
            .state
            .store
            .message_embedding(&msg_id)
            .ok()
            .flatten()
            .is_some()
        {
            stored = true;
            break;
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    assert!(stored, "create should embed via Gemini");

    let (st, conc, _) = json_req(
        &client,
        reqwest::Method::POST,
        &format!("{base}/v3/workspaces/{ws}/conclusions"),
        Some(json!({"conclusions": [
            {"content": "alice drinks oat milk", "observer_id": "alice", "observed_id": "alice"}
        ]})),
    )
    .await;
    assert_eq!(st, 201, "{conc}");
    let cid = conc[0]["id"].as_str().unwrap().to_string();
    let mut cstored = false;
    for _ in 0..80 {
        if srv
            .state
            .store
            .conclusion_embedding(&cid)
            .ok()
            .flatten()
            .is_some()
        {
            cstored = true;
            break;
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    assert!(cstored, "conclusion create should embed via Gemini");

    let (st, hits, _) = json_req(
        &client,
        reqwest::Method::POST,
        &format!("{base}/v3/workspaces/{ws}/search"),
        Some(json!({"query": "oat milk", "limit": 5})),
    )
    .await;
    assert_eq!(st, 200, "{hits}");

    let (st, qhits, _) = json_req(
        &client,
        reqwest::Method::POST,
        &format!("{base}/v3/workspaces/{ws}/conclusions/query"),
        Some(json!({
            "query": "oat milk",
            "top_k": 3,
            "filters": {"observer_id": "alice", "observed_id": "alice"}
        })),
    )
    .await;
    assert_eq!(st, 200, "{qhits}");

    let g = gemini.load(Ordering::SeqCst);
    let o = openai.load(Ordering::SeqCst);
    assert!(g >= 3, "create/search/query should hit Gemini embedContent, got {g}");
    assert_eq!(o, 0, "OpenAI /embeddings must not be used under transport=gemini, got {o}");
}

#[tokio::test]
async fn dropin_trailing_slash_create_messages() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("dropin-slash-msg.db");
    let srv = spawn_configured(cfg(db.to_str().unwrap())).await.expect("spawn");
    let c = http();
    let base = &srv.base;
    let ws = "slash-ws";
    let sid = "slash-s";
    let _ = json_req(&c, reqwest::Method::POST, &format!("{base}/v3/workspaces"), Some(json!({"id": ws}))).await;
    let _ = json_req(&c, reqwest::Method::POST, &format!("{base}/v3/workspaces/{ws}/peers"), Some(json!({"id": "alice"}))).await;
    let _ = json_req(&c, reqwest::Method::POST, &format!("{base}/v3/workspaces/{ws}/sessions"), Some(json!({"id": sid, "peers": {"alice": {}}}))).await;
    let body = json!({"messages": [{"peer_id": "alice", "content": "oat milk via slash alias"}]});
    let (st1, a, _) = json_req(&c, reqwest::Method::POST, &format!("{base}/v3/workspaces/{ws}/sessions/{sid}/messages"), Some(body.clone())).await;
    assert_eq!(st1, 201, "{a}");
    let (st2, b, _) = json_req(&c, reqwest::Method::POST, &format!("{base}/v3/workspaces/{ws}/sessions/{sid}/messages/"), Some(body)).await;
    assert_eq!(st2, 201, "{b}");
    assert!(b.as_array().map(|v| !v.is_empty()).unwrap_or(false), "{b}");
}


#[tokio::test]
async fn dropin_session_peers_and_webhooks_honor_reverse() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("dropin-rev.db");
    let srv = spawn_configured(cfg(db.to_str().unwrap())).await.expect("spawn");
    let c = http();
    let base = &srv.base;
    let ws = "rev-ws";
    let sid = "rev-s";
    let _ = json_req(&c, reqwest::Method::POST, &format!("{base}/v3/workspaces"), Some(json!({"id": ws}))).await;
    for peer in ["alice", "bob", "carol"] {
        let _ = json_req(&c, reqwest::Method::POST, &format!("{base}/v3/workspaces/{ws}/peers"), Some(json!({"id": peer}))).await;
    }
    let _ = json_req(&c, reqwest::Method::POST, &format!("{base}/v3/workspaces/{ws}/sessions"), Some(json!({"id": sid, "peers": {"alice": {}, "bob": {}, "carol": {}}}))).await;
    let (st, fwd, _) = json_req(&c, reqwest::Method::GET, &format!("{base}/v3/workspaces/{ws}/sessions/{sid}/peers"), None).await;
    assert_eq!(st, 200, "{fwd}");
    let (st, rev, _) = json_req(&c, reqwest::Method::GET, &format!("{base}/v3/workspaces/{ws}/sessions/{sid}/peers?reverse=true"), None).await;
    assert_eq!(st, 200, "{rev}");
    let fwd_ids: Vec<&str> = fwd["items"].as_array().unwrap().iter().filter_map(|p| p["id"].as_str()).collect();
    let rev_ids: Vec<&str> = rev["items"].as_array().unwrap().iter().filter_map(|p| p["id"].as_str()).collect();
    assert!(fwd_ids.len() >= 2, "need peers to reverse: {fwd}");
    let mut expected = fwd_ids.clone();
    expected.reverse();
    assert_eq!(rev_ids, expected, "session peers reverse=true must flip order");

    let _ = json_req(&c, reqwest::Method::POST, &format!("{base}/v3/workspaces/{ws}/webhooks"), Some(json!({"url": "https://example.test/a"}))).await;
    let _ = json_req(&c, reqwest::Method::POST, &format!("{base}/v3/workspaces/{ws}/webhooks"), Some(json!({"url": "https://example.test/b"}))).await;
    let (st, wfwd, _) = json_req(&c, reqwest::Method::GET, &format!("{base}/v3/workspaces/{ws}/webhooks"), None).await;
    assert_eq!(st, 200, "{wfwd}");
    let (st, wrev, _) = json_req(&c, reqwest::Method::GET, &format!("{base}/v3/workspaces/{ws}/webhooks?reverse=true"), None).await;
    assert_eq!(st, 200, "{wrev}");
    let fwd_u: Vec<&str> = wfwd["items"].as_array().unwrap().iter().filter_map(|w| w["url"].as_str()).collect();
    let rev_u: Vec<&str> = wrev["items"].as_array().unwrap().iter().filter_map(|w| w["url"].as_str()).collect();
    assert!(fwd_u.len() >= 2, "need webhooks to reverse: {wfwd}");
    let mut expected = fwd_u.clone();
    expected.reverse();
    assert_eq!(rev_u, expected, "webhooks reverse=true must flip order");
}


#[tokio::test]
async fn dropin_workspace_delete_202_no_kick_list_until_queue() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("dropin-ws-del-list.db");
    let mut c = cfg(db.to_str().unwrap());
    c.auto_deriver = false;
    c.inline_deriver = false;
    let srv = spawn_configured(c).await.expect("spawn");
    let client = http();
    let base = &srv.base;
    let ws = "queued-ws";
    let (st, _, _) = json_req(&client, reqwest::Method::POST, &format!("{base}/v3/workspaces"), Some(json!({"id": ws}))).await;
    assert!(st == 200 || st == 201);
    let (st, v, _) = json_req(&client, reqwest::Method::DELETE, &format!("{base}/v3/workspaces/{ws}"), None).await;
    assert_eq!(st, 202, "{v}");
    let (st, listed, _) = json_req(&client, reqwest::Method::POST, &format!("{base}/v3/workspaces/list"), Some(json!({}))).await;
    assert_eq!(st, 200, "{listed}");
    let empty: Vec<Value> = Vec::new();
    let ids: Vec<&str> = listed["items"].as_array().unwrap_or(&empty).iter().filter_map(|w| w["id"].as_str()).collect();
    assert!(ids.contains(&ws), "workspace must remain until process_queue: {listed}");
    process_queue(&srv.state).expect("drain");
    let (st, listed, _) = json_req(&client, reqwest::Method::POST, &format!("{base}/v3/workspaces/list"), Some(json!({}))).await;
    assert_eq!(st, 200, "{listed}");
    let ids: Vec<&str> = listed["items"].as_array().unwrap_or(&empty).iter().filter_map(|w| w["id"].as_str()).collect();
    assert!(!ids.contains(&ws), "workspace gone after process_queue: {listed}");
}


#[tokio::test]
async fn dropin_scope_remove_membership_purge_after_queue() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("dropin-scope-rm.db");
    let mut c = cfg(db.to_str().unwrap());
    c.auto_deriver = false;
    c.inline_deriver = false;
    let srv = spawn_configured(c).await.expect("spawn");
    let client = http();
    let base = &srv.base;
    let ws = "scope-rm";
    let sid = "s1";
    let _ = json_req(&client, reqwest::Method::POST, &format!("{base}/v3/workspaces"), Some(json!({"id": ws}))).await;
    let _ = json_req(&client, reqwest::Method::POST, &format!("{base}/v3/workspaces/{ws}/peers"), Some(json!({"id": "alice"}))).await;
    let _ = json_req(&client, reqwest::Method::POST, &format!("{base}/v3/workspaces/{ws}/sessions"), Some(json!({"id": sid, "peers": {"alice": {}}}))).await;
    let (st, msgs, _) = json_req(&client, reqwest::Method::POST, &format!("{base}/v3/workspaces/{ws}/sessions/{sid}/messages"), Some(json!({"messages": [{"peer_id": "alice", "content": "Priya recommended oat milk"}]}))).await;
    assert_eq!(st, 201, "{msgs}");
    let marker = "unique-scope-oat-copy";
    let (st, conc, _) = json_req(
        &client,
        reqwest::Method::POST,
        &format!("{base}/v3/workspaces/{ws}/conclusions"),
        Some(json!({"conclusions": [{
            "content": marker,
            "observer_id": "alice",
            "observed_id": "alice",
            "session_id": sid
        }]})),
    ).await;
    assert_eq!(st, 201, "{conc}");
    let (st, _, _) = json_req(&client, reqwest::Method::POST, &format!("{base}/v3/workspaces/{ws}/scopes"), Some(json!({"id": "team"}))).await;
    assert!(st == 200 || st == 201);
    let (st, v, _) = json_req(&client, reqwest::Method::POST, &format!("{base}/v3/workspaces/{ws}/scopes/team/sessions"), Some(json!({"session_ids": [sid]}))).await;
    assert_eq!(st, 204, "{v}");
    let (st, listed, _) = json_req(&client, reqwest::Method::POST, &format!("{base}/v3/workspaces/{ws}/conclusions/list"), Some(json!({"filters": {"observer_id": "scope.team"}}))).await;
    assert_eq!(st, 200, "{listed}");
    let hay = listed.to_string();
    assert!(hay.contains(marker), "backfill must copy conclusion: {listed}");
    let (st, v, _) = json_req(&client, reqwest::Method::DELETE, &format!("{base}/v3/workspaces/{ws}/scopes/team/sessions/{sid}"), None).await;
    assert_eq!(st, 204, "{v}");
    let (st, members, _) = json_req(&client, reqwest::Method::POST, &format!("{base}/v3/workspaces/{ws}/scopes/team/sessions/list"), Some(json!({}))).await;
    assert_eq!(st, 200, "{members}");
    let empty: Vec<Value> = Vec::new();
    let mids: Vec<&str> = members["items"].as_array().unwrap_or(&empty).iter().filter_map(|s| s["id"].as_str()).collect();
    assert!(!mids.contains(&sid), "membership gone immediately: {members}");
    let (st, listed, _) = json_req(&client, reqwest::Method::POST, &format!("{base}/v3/workspaces/{ws}/conclusions/list"), Some(json!({"filters": {"observer_id": "scope.team"}}))).await;
    assert_eq!(st, 200, "{listed}");
    assert!(listed.to_string().contains(marker), "copied conclusions stay until lib.rs scope_removal arm: {listed}");
    process_queue(&srv.state).expect("drain");
    let (st, listed, _) = json_req(&client, reqwest::Method::POST, &format!("{base}/v3/workspaces/{ws}/conclusions/list"), Some(json!({"filters": {"observer_id": "scope.team"}}))).await;
    assert_eq!(st, 200, "{listed}");
    assert!(!listed.to_string().contains(marker), "scope_removal must purge copied conclusions after process_queue: {listed}");
}


#[tokio::test]
async fn dropin_openapi_docs_redoc() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("dropin-openapi.db");
    let srv = spawn_configured(cfg(db.to_str().unwrap())).await.expect("spawn");
    let c = http();
    let base = &srv.base;
    let (st, spec, ctype) = json_req(&c, reqwest::Method::GET, &format!("{base}/openapi.json"), None).await;
    assert_eq!(st, 200, "{spec}");
    assert!(ctype.as_deref().unwrap_or("").contains("json"), "{ctype:?}");
    assert!(spec["openapi"].as_str().unwrap_or("").starts_with("3."), "{spec}");
    assert_eq!(spec["info"]["title"], "Honcho API");
    assert_eq!(spec["info"]["summary"], "The Identity Layer for the Agentic World");
    assert!(spec["paths"].get("/v3/workspaces").is_some(), "{spec}");
    let docs = c.get(format!("{base}/docs")).send().await.expect("docs");
    assert_eq!(docs.status().as_u16(), 200);
    let dct = docs.headers().get(reqwest::header::CONTENT_TYPE).and_then(|v| v.to_str().ok()).unwrap_or("").to_string();
    let dbody = docs.text().await.unwrap_or_default();
    assert!(dct.contains("html") || dbody.contains("<html") || dbody.contains("swagger"), "docs: {dct} {dbody}");
    let redoc = c.get(format!("{base}/redoc")).send().await.expect("redoc");
    assert_eq!(redoc.status().as_u16(), 200);
    let rct = redoc.headers().get(reqwest::header::CONTENT_TYPE).and_then(|v| v.to_str().ok()).unwrap_or("").to_string();
    let rbody = redoc.text().await.unwrap_or_default();
    assert!(rct.contains("html") || rbody.contains("<html") || rbody.contains("redoc"), "redoc: {rct} {rbody}");
}

#[tokio::test]
async fn dropin_openapi_docs_redoc_unauthenticated_with_auth() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("dropin-openapi-auth.db");
    let mut c = cfg(db.to_str().unwrap());
    c.use_auth = true;
    c.jwt_secret = Some("openapi-auth-secret".into());
    let srv = spawn_configured(c).await.expect("spawn");
    let client = http();
    let base = &srv.base;

    let (st, spec, _) = json_req(&client, reqwest::Method::GET, &format!("{base}/openapi.json"), None).await;
    assert_eq!(st, 200, "openapi.json without Authorization: {spec}");
    assert!(spec["openapi"].as_str().unwrap_or("").starts_with("3."), "{spec}");

    let docs = client.get(format!("{base}/docs")).send().await.expect("docs");
    assert_eq!(docs.status().as_u16(), 200, "docs without Authorization");

    let redoc = client.get(format!("{base}/redoc")).send().await.expect("redoc");
    assert_eq!(redoc.status().as_u16(), 200, "redoc without Authorization");
}

#[tokio::test]
async fn session_observer_limit_is_400_not_422() {
    // Python ObserverException: 400 with a string detail, not pydantic 422.
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("dropin-observers.db");
    let srv = spawn_configured(cfg(db.to_str().unwrap()))
        .await
        .expect("spawn");
    let c = http();
    let base = &srv.base;
    let ws = "obs-limit";
    let (st, v, _) = json_req(
        &c,
        reqwest::Method::POST,
        &format!("{base}/v3/workspaces"),
        Some(json!({"id": ws})),
    )
    .await;
    assert!(st == 200 || st == 201, "workspace {st} {v}");

    let mut eleven = serde_json::Map::new();
    for i in 0..11 {
        eleven.insert(format!("p{i}"), json!({"observe_others": true}));
    }
    let (st, v, _) = json_req(
        &c,
        reqwest::Method::POST,
        &format!("{base}/v3/workspaces/{ws}/sessions"),
        Some(json!({"id": "too-many", "peers": eleven})),
    )
    .await;
    assert_eq!(st, 400, "11 observers on create must be 400 not 422: {v}");
    let detail = v["detail"].as_str().expect("Python ObserverException is a string detail");
    assert!(detail.contains("11 observers"), "{v}");
    assert!(detail.contains("Maximum allowed is 10 observers"), "{v}");
    assert_eq!(
        detail,
        "Cannot create session too-many with 11 observers. Maximum allowed is 10 observers per session. Observers are peers with 'observe_others' set to true.",
        "{v}"
    );

    let mut ten = serde_json::Map::new();
    for i in 0..10 {
        ten.insert(format!("p{i}"), json!({"observe_others": true}));
    }
    let (st, v, _) = json_req(
        &c,
        reqwest::Method::POST,
        &format!("{base}/v3/workspaces/{ws}/sessions"),
        Some(json!({"id": "at-limit", "peers": ten})),
    )
    .await;
    assert!(st == 200 || st == 201, "10 observers should succeed: {st} {v}");

    let (st, v, _) = json_req(
        &c,
        reqwest::Method::POST,
        &format!("{base}/v3/workspaces/{ws}/sessions/at-limit/peers"),
        Some(json!({"p10": {"observe_others": true}})),
    )
    .await;
    assert_eq!(st, 400, "11th observer add must be 400 not 422: {v}");
    let detail = v["detail"].as_str().expect("string detail on add");
    assert!(detail.contains("11 observers"), "{v}");
    assert!(detail.contains("Maximum allowed is 10 observers"), "{v}");
    assert_eq!(
        detail,
        "Cannot create session at-limit with 11 observers. Maximum allowed is 10 observers per session. Observers are peers with 'observe_others' set to true.",
        "{v}"
    );
}
