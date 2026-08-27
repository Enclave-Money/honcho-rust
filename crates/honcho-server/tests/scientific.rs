//! Independent scientific retest of the Honcho Rust rewrite.
//!
//! Hermetic: no network, no LLM keys. Each test boots its own Axum server
//! on an ephemeral port with a fresh temp SQLite file.
//!
//! Dual-channel: raw HTTP is the source of truth; SDK calls are compared
//! against HTTP so neither layer can hide bugs in the other.

use std::collections::HashSet;
use std::time::Duration;

use honcho::Honcho;
use honcho_server::{issue_hs256_jwt, process_queue, spawn_configured, spawn_test_server, ServerConfig, TestServer};
use serde_json::{json, Value};

fn cfg(db: &str) -> ServerConfig {
    ServerConfig {
        db_path: db.to_string(),
        inline_deriver: true,
        local_deriver: true,
        flush_enabled: true,
        ..ServerConfig::default()
    }
}

async fn boot() -> (tempfile::TempDir, TestServer) {
    let dir = tempfile::tempdir().expect("tempdir");
    let db = dir.path().join("honcho.db");
    let server = spawn_configured(cfg(db.to_str().unwrap()))
        .await
        .expect("spawn");
    (dir, server)
}

async fn boot_with(mut make: impl FnMut(&mut ServerConfig)) -> (tempfile::TempDir, TestServer) {
    let dir = tempfile::tempdir().expect("tempdir");
    let db = dir.path().join("honcho.db");
    let mut c = cfg(db.to_str().unwrap());
    make(&mut c);
    let server = spawn_configured(c).await.expect("spawn");
    (dir, server)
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

async fn get(c: &reqwest::Client, url: &str) -> (u16, Value) {
    json_req(c, reqwest::Method::GET, url, None).await
}
async fn post(c: &reqwest::Client, url: &str, body: Value) -> (u16, Value) {
    json_req(c, reqwest::Method::POST, url, Some(body)).await
}
async fn put(c: &reqwest::Client, url: &str, body: Value) -> (u16, Value) {
    json_req(c, reqwest::Method::PUT, url, Some(body)).await
}
async fn delete(c: &reqwest::Client, url: &str) -> (u16, Value) {
    json_req(c, reqwest::Method::DELETE, url, None).await
}

fn hs256_jwt(secret: &str) -> String {
    issue_hs256_jwt(secret, &json!({"ad": true, "t": "test"}))
}

async fn ensure_ws(c: &reqwest::Client, base: &str, id: &str) -> Value {
    let (st, v) = post(c, &format!("{base}/v3/workspaces"), json!({"id": id})).await;
    assert!(st == 200 || st == 201, "workspace {id} status {st}: {v}");
    v
}

async fn add_msgs(
    c: &reqwest::Client,
    base: &str,
    ws: &str,
    sid: &str,
    msgs: &[(&str, &str)],
) -> Vec<Value> {
    let messages: Vec<Value> = msgs
        .iter()
        .map(|(peer, content)| json!({"peer_id": peer, "content": content}))
        .collect();
    let (st, v) = post(
        c,
        &format!("{base}/v3/workspaces/{ws}/sessions/{sid}/messages"),
        json!({"messages": messages}),
    )
    .await;
    assert_eq!(st, 201, "add messages: {st} {v}");
    v.as_array().cloned().unwrap_or_default()
}

fn contains_ci(hay: &str, needle: &str) -> bool {
    hay.to_lowercase().contains(&needle.to_lowercase())
}

// ---------------------------------------------------------------------------
// A. Contract
// ---------------------------------------------------------------------------

#[tokio::test]
async fn a_contract_implemented_routes() {
    let (_dir, srv) = boot().await;
    let c = http();
    let base = &srv.base;
    let ws = "contract-ws";
    ensure_ws(&c, base, ws).await;

    // H1 health
    let (st, v) = get(&c, &format!("{base}/health")).await;
    assert_eq!(st, 200);
    assert_eq!(v["status"], "ok");

    // workspace list / get / put
    let (st, v) = post(&c, &format!("{base}/v3/workspaces/list"), json!({})).await;
    assert_eq!(st, 200, "{v}");
    assert!(v.get("items").is_some(), "page shape: {v}");
    assert!(v.get("total").is_some());

    let (st, _) = get(&c, &format!("{base}/v3/workspaces/{ws}")).await;
    assert_eq!(st, 405, "Python has no GET workspace-by-id");

    let (st, v) = put(
        &c,
        &format!("{base}/v3/workspaces/{ws}"),
        json!({"metadata": {"k": "v"}}),
    )
    .await;
    assert_eq!(st, 200);
    assert_eq!(v["metadata"]["k"], "v");

    // peers
    let (st, v) = post(
        &c,
        &format!("{base}/v3/workspaces/{ws}/peers"),
        json!({"id": "alice"}),
    )
    .await;
    assert!(st == 200 || st == 201, "{st} {v}");
    assert_eq!(v["id"], "alice");

    let (st, v) = post(&c, &format!("{base}/v3/workspaces/{ws}/peers/list"), json!({})).await;
    assert_eq!(st, 200);
    assert!(v["items"].as_array().unwrap().iter().any(|p| p["id"] == "alice"));

    let (st, _) = get(&c, &format!("{base}/v3/workspaces/{ws}/peers/alice")).await;
    assert_eq!(st, 405, "Python has no GET peer-by-id");

    // sessions
    let (st, v) = post(
        &c,
        &format!("{base}/v3/workspaces/{ws}/sessions"),
        json!({"id": "s1", "peers": {"alice": {}, "tutor": {}}}),
    )
    .await;
    assert!(st == 200 || st == 201, "{st} {v}");
    assert_eq!(v["id"], "s1");

    let (st, _) = get(&c, &format!("{base}/v3/workspaces/{ws}/sessions/s1")).await;
    assert_eq!(st, 405, "Python has no GET session-by-id");

    let (st, v) = post(
        &c,
        &format!("{base}/v3/workspaces/{ws}/sessions/list"),
        json!({}),
    )
    .await;
    assert_eq!(st, 200);
    assert!(v["items"].as_array().unwrap().iter().any(|s| s["id"] == "s1"));

    // peers participate (many-to-many)
    let (st, v) = get(&c, &format!("{base}/v3/workspaces/{ws}/sessions/s1/peers")).await;
    assert_eq!(st, 200);
    let peers: HashSet<String> = v["items"]
        .as_array()
        .unwrap()
        .iter()
        .map(|p| p["id"].as_str().unwrap().to_string())
        .collect();
    assert!(peers.contains("alice") && peers.contains("tutor"), "{peers:?}");

    // messages
    let created = add_msgs(&c, base, ws, "s1", &[("alice", "hello contract")]).await;
    assert_eq!(created.len(), 1);
    assert_eq!(created[0]["content"], "hello contract");
    let mid = created[0]["id"].as_str().unwrap().to_string();

    let (st, v) = post(
        &c,
        &format!("{base}/v3/workspaces/{ws}/sessions/s1/messages/list"),
        json!({}),
    )
    .await;
    assert_eq!(st, 200);
    assert_eq!(v["items"].as_array().unwrap().len(), 1);

    let (st, _) = get(
        &c,
        &format!("{base}/v3/workspaces/{ws}/sessions/s1/messages/{mid}"),
    )
    .await;
    assert_eq!(st, 200);

    let (st, v) = put(
        &c,
        &format!("{base}/v3/workspaces/{ws}/sessions/s1/messages/{mid}"),
        json!({"metadata": {"edited": true}}),
    )
    .await;
    assert_eq!(st, 200);
    assert_eq!(v["metadata"]["edited"], true);

    // context / summaries / search / queue / chat / representation / card
    let (st, v) = get(
        &c,
        &format!("{base}/v3/workspaces/{ws}/sessions/s1/context?summary=true&tokens=10000"),
    )
    .await;
    assert_eq!(st, 200);
    assert!(v["messages"].as_array().is_some());

    let (st, _) = get(&c, &format!("{base}/v3/workspaces/{ws}/sessions/s1/summaries")).await;
    assert_eq!(st, 200);

    let (st, v) = post(
        &c,
        &format!("{base}/v3/workspaces/{ws}/sessions/s1/search"),
        json!({"query": "contract", "limit": 5}),
    )
    .await;
    assert_eq!(st, 200);
    assert!(v.as_array().unwrap().iter().any(|m| contains_ci(
        m["content"].as_str().unwrap_or(""),
        "contract"
    )));

    let (st, v) = get(&c, &format!("{base}/v3/workspaces/{ws}/queue/status")).await;
    assert_eq!(st, 200);
    assert!(v.get("pending_work_units").is_some());
    assert!(v.get("completed_work_units").is_some());

    let (st, v) = post(
        &c,
        &format!("{base}/v3/workspaces/{ws}/peers/alice/chat"),
        json!({"query": "what did alice say?"}),
    )
    .await;
    assert_eq!(st, 200);
    assert!(v.get("content").is_some());

    let (st, v) = post(
        &c,
        &format!("{base}/v3/workspaces/{ws}/peers/alice/representation"),
        json!({}),
    )
    .await;
    assert_eq!(st, 200);
    assert!(v["representation"].as_str().unwrap().contains("alice"));

    let (st, _) = get(&c, &format!("{base}/v3/workspaces/{ws}/peers/alice/card")).await;
    assert_eq!(st, 200);

    let (st, _) = get(&c, &format!("{base}/v3/workspaces/{ws}/peers/alice/context")).await;
    assert_eq!(st, 200);

    let (st, _) = post(
        &c,
        &format!("{base}/v3/workspaces/{ws}/peers/alice/sessions"),
        json!({}),
    )
    .await;
    assert_eq!(st, 200);

    // conclusions
    let (st, v) = post(
        &c,
        &format!("{base}/v3/workspaces/{ws}/conclusions"),
        json!({"conclusions": [{
            "content": "alice mentioned a contract",
            "observer_id": "alice",
            "observed_id": "alice"
        }]}),
    )
    .await;
    assert_eq!(st, 201, "{v}");
    let cid = v[0]["id"].as_str().unwrap();

    let (st, _) = post(&c, &format!("{base}/v3/workspaces/{ws}/conclusions/list"), json!({})).await;
    assert_eq!(st, 200);

    let (st, _) = post(
        &c,
        &format!("{base}/v3/workspaces/{ws}/conclusions/query"),
        json!({"query": "contract", "top_k": 3}),
    )
    .await;
    assert_eq!(st, 422, "Python requires observer+observed");
    let (st, _) = post(
        &c,
        &format!("{base}/v3/workspaces/{ws}/conclusions/query"),
        json!({"query": "contract", "top_k": 3, "filters": {"observer": "alice", "observed": "alice"}}),
    )
    .await;
    assert_eq!(st, 200);

    let (st, _) = delete(&c, &format!("{base}/v3/workspaces/{ws}/conclusions/{cid}")).await;
    assert_eq!(st, 204);

    // clone
    let (st, v) = post(
        &c,
        &format!("{base}/v3/workspaces/{ws}/sessions/s1/clone"),
        json!({}),
    )
    .await;
    assert_eq!(st, 201, "{v}");
    assert_ne!(v["id"], "s1");

    let (st, _) = post(
        &c,
        &format!("{base}/v3/workspaces/{ws}/schedule_dream"),
        json!({"observer": "alice", "dream_type": "omni"}),
    )
    .await;
    assert_eq!(st, 204, "schedule_dream");
    let (st, _) = post(&c, &format!("{base}/v3/keys"), json!({})).await;
    assert_eq!(st, 405, "keys disabled when AUTH is off");
    let (st, v) = post(&c, &format!("{base}/v3/workspaces/{ws}/scopes/list"), json!({})).await;
    assert_eq!(st, 200, "scopes list {v}");
    assert!(v.get("items").is_some());
    let (st, v) = get(&c, &format!("{base}/v3/workspaces/{ws}/webhooks")).await;
    assert_eq!(st, 200, "webhooks list {v}");
    assert!(v.get("items").is_some());
}

// ---------------------------------------------------------------------------
// B. Functional happy path — cooking (NOT homework)
// ---------------------------------------------------------------------------

#[tokio::test]
async fn b_cooking_conversation_flow() {
    let (_dir, srv) = boot().await;
    let c = http();
    let base = &srv.base;
    let ws = "kitchen";
    ensure_ws(&c, base, ws).await;

    add_msgs(
        &c,
        base,
        ws,
        "dinner",
        &[
            (
                "alice",
                "I love making a chocolate souffle on Friday nights.",
            ),
            (
                "chef",
                "A souffle needs gentle heat. Want a recipe for the ramekins?",
            ),
            ("alice", "Yes — I prefer dark chocolate, no orange zest."),
        ],
    )
    .await;

    let (st, chat) = post(
        &c,
        &format!("{base}/v3/workspaces/{ws}/peers/alice/chat"),
        json!({"query": "What dessert does the user like?"}),
    )
    .await;
    assert_eq!(st, 200);
    let answer = chat["content"].as_str().unwrap_or("");
    assert!(!answer.trim().is_empty(), "empty chat");
    assert!(
        contains_ci(answer, "souffle")
            || contains_ci(answer, "chocolate")
            || contains_ci(answer, "dessert"),
        "cooking chat not grounded: {answer}"
    );
    assert!(
        !contains_ci(answer, "homework") && !contains_ci(answer, "math"),
        "cooking chat leaked homework: {answer}"
    );

    let (st, hits) = post(
        &c,
        &format!("{base}/v3/workspaces/{ws}/sessions/dinner/search"),
        json!({"query": "souffle", "limit": 10}),
    )
    .await;
    assert_eq!(st, 200);
    assert!(
        hits.as_array()
            .unwrap()
            .iter()
            .any(|m| contains_ci(m["content"].as_str().unwrap_or(""), "souffle")),
        "search missed souffle: {hits}"
    );

    let (st, rep) = post(
        &c,
        &format!("{base}/v3/workspaces/{ws}/peers/alice/representation"),
        json!({"session_id": "dinner"}),
    )
    .await;
    assert_eq!(st, 200);
    let r = rep["representation"].as_str().unwrap();
    assert!(contains_ci(r, "souffle") || contains_ci(r, "chocolate"), "{r}");
    assert!(!contains_ci(r, "homework"), "rep leaked homework: {r}");

    // SDK must match HTTP
    let honcho = Honcho::new(ws).base_url(base);
    let alice = honcho.peer("alice");
    let sdk_chat = alice.chat("What dessert does the user like?").await.unwrap();
    assert!(
        contains_ci(&sdk_chat, "souffle") || contains_ci(&sdk_chat, "chocolate"),
        "SDK chat not grounded: {sdk_chat}"
    );
    let sdk_hits = honcho.session("dinner").search("souffle", Some(10)).await.unwrap();
    assert!(sdk_hits.iter().any(|m| contains_ci(&m.content, "souffle")));
}

// ---------------------------------------------------------------------------
// C. Negative / fault
// ---------------------------------------------------------------------------

#[tokio::test]
async fn c_negative_and_faults() {
    let (_dir, srv) = boot().await;
    let c = http();
    let base = &srv.base;
    ensure_ws(&c, base, "neg").await;

    // GET-by-id is 405 like Python (even when missing)
    let (st, v) = get(&c, &format!("{base}/v3/workspaces/does-not-exist")).await;
    assert_eq!(st, 405, "{v}");
    let (st, _) = get(&c, &format!("{base}/v3/workspaces/neg/peers/ghost")).await;
    assert_eq!(st, 405);
    let (st, _) = get(&c, &format!("{base}/v3/workspaces/neg/sessions/nope")).await;
    assert_eq!(st, 405);
    // PUT unknown workspace is still 404
    let (st, v) = put(&c, &format!("{base}/v3/workspaces/does-not-exist"), json!({"metadata": {}})).await;
    assert_eq!(st, 404, "{v}");

    // empty message batch
    let (st, v) = post(
        &c,
        &format!("{base}/v3/workspaces/neg/sessions/s/messages"),
        json!({"messages": []}),
    )
    .await;
    assert!(st == 400 || st == 422, "empty batch {st} {v}");

    // empty content
    let (st, v) = post(
        &c,
        &format!("{base}/v3/workspaces/neg/sessions/s/messages"),
        json!({"messages": [{"peer_id": "alice", "content": "   "}]}),
    )
    .await;
    assert!(st == 400 || st == 422, "empty content {st} {v}");

    // invalid JSON
    let resp = c
        .post(format!("{base}/v3/workspaces"))
        .header("content-type", "application/json")
        .body("{not-json")
        .send()
        .await
        .unwrap();
    let st = resp.status().as_u16();
    assert!(st == 400 || st == 422, "invalid json {st}");

    // search empty query
    ensure_ws(&c, base, "neg").await;
    add_msgs(&c, base, "neg", "s2", &[("alice", "something searchable")]).await;
    let (st, v) = post(
        &c,
        &format!("{base}/v3/workspaces/neg/search"),
        json!({"query": "", "limit": 10}),
    )
    .await;
    assert!(st == 400 || st == 422, "empty search {st} {v}");

    // huge batch
    let many: Vec<Value> = (0..101)
        .map(|i| json!({"peer_id": "alice", "content": format!("msg {i}")}))
        .collect();
    let (st, v) = post(
        &c,
        &format!("{base}/v3/workspaces/neg/sessions/s2/messages"),
        json!({"messages": many}),
    )
    .await;
    assert!(st == 400 || st == 422, "101 messages {st} {v}");

    // missing session list
    let (st, v) = post(
        &c,
        &format!("{base}/v3/workspaces/neg/sessions/absent/messages/list"),
        json!({}),
    )
    .await;
    assert_eq!(st, 404, "list missing session {st} {v}");
}

// ---------------------------------------------------------------------------
// D. Isolation
// ---------------------------------------------------------------------------

#[tokio::test]
async fn d_workspace_isolation() {
    let (_dir, srv) = boot().await;
    let c = http();
    let base = &srv.base;
    ensure_ws(&c, base, "alpha").await;
    ensure_ws(&c, base, "beta").await;

    add_msgs(
        &c,
        base,
        "alpha",
        "s",
        &[("alice", "crocus-pomegranate-kaleidoscope never share")],
    )
    .await;
    add_msgs(
        &c,
        base,
        "beta",
        "s",
        &[("alice", "nimbus-xylophone-quetzal stay here")],
    )
    .await;

    let (st, hits) = post(
        &c,
        &format!("{base}/v3/workspaces/alpha/search"),
        json!({"query": "nimbus-xylophone-quetzal", "limit": 10}),
    )
    .await;
    assert_eq!(st, 200);
    assert!(
        hits.as_array().unwrap().is_empty(),
        "alpha search leaked beta: {hits}"
    );

    let (st, hits) = post(
        &c,
        &format!("{base}/v3/workspaces/beta/search"),
        json!({"query": "crocus-pomegranate-kaleidoscope", "limit": 10}),
    )
    .await;
    assert_eq!(st, 200);
    assert!(
        hits.as_array().unwrap().is_empty(),
        "beta search leaked alpha: {hits}"
    );

    let (st, page) = post(
        &c,
        &format!("{base}/v3/workspaces/alpha/sessions/s/messages/list"),
        json!({}),
    )
    .await;
    assert_eq!(st, 200);
    let texts: Vec<String> = page["items"]
        .as_array()
        .unwrap()
        .iter()
        .map(|m| m["content"].as_str().unwrap().to_string())
        .collect();
    assert!(texts.iter().any(|t| t.contains("crocus-pomegranate")));
    assert!(texts.iter().all(|t| !t.contains("nimbus-xylophone")));

    // same peer id, different workspace metadata
    let (st, a) = post(&c, &format!("{base}/v3/workspaces/alpha/peers"), json!({"id": "alice"})).await;
    let (st2, b) = post(&c, &format!("{base}/v3/workspaces/beta/peers"), json!({"id": "alice"})).await;
    assert!(st < 300 && st2 < 300);
    assert_eq!(a["workspace_id"], "alpha");
    assert_eq!(b["workspace_id"], "beta");
}

// ---------------------------------------------------------------------------
// E. Idempotency
// ---------------------------------------------------------------------------

#[tokio::test]
async fn e_idempotent_get_or_create() {
    let (_dir, srv) = boot().await;
    let c = http();
    let base = &srv.base;

    let w1 = {
        let (st, v) = post(&c, &format!("{base}/v3/workspaces"), json!({"id": "same"})).await;
        assert!(st == 200 || st == 201, "{st} {v}");
        v
    };
    let w2 = {
        let (st, v) = post(&c, &format!("{base}/v3/workspaces"), json!({"id": "same"})).await;
        assert!(st == 200 || st == 201, "{st} {v}");
        v
    };
    assert_eq!(w1["id"], w2["id"]);
    assert_eq!(w1["created_at"], w2["created_at"]);

    let (st, page) = post(&c, &format!("{base}/v3/workspaces/list"), json!({})).await;
    assert_eq!(st, 200);
    let n = page["items"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|w| w["id"] == "same")
        .count();
    assert_eq!(n, 1, "duplicate workspace rows: {page}");

    let (st, p1) = post(
        &c,
        &format!("{base}/v3/workspaces/same/peers"),
        json!({"id": "alice"}),
    )
    .await;
    let (st2, p2) = post(
        &c,
        &format!("{base}/v3/workspaces/same/peers"),
        json!({"id": "alice"}),
    )
    .await;
    assert!(st < 300 && st2 < 300);
    assert_eq!(p1["created_at"], p2["created_at"]);

    let (st, page) = post(
        &c,
        &format!("{base}/v3/workspaces/same/peers/list"),
        json!({}),
    )
    .await;
    assert_eq!(st, 200);
    assert_eq!(
        page["items"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|p| p["id"] == "alice")
            .count(),
        1
    );

    let (st, s1) = post(
        &c,
        &format!("{base}/v3/workspaces/same/sessions"),
        json!({"id": "sess"}),
    )
    .await;
    let (st2, s2) = post(
        &c,
        &format!("{base}/v3/workspaces/same/sessions"),
        json!({"id": "sess"}),
    )
    .await;
    assert!(st < 300 && st2 < 300);
    assert_eq!(s1["id"], s2["id"]);
    let (st, page) = post(
        &c,
        &format!("{base}/v3/workspaces/same/sessions/list"),
        json!({}),
    )
    .await;
    assert_eq!(st, 200);
    assert_eq!(
        page["items"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|s| s["id"] == "sess")
            .count(),
        1
    );
}

// ---------------------------------------------------------------------------
// F. Persistence across process restart
// ---------------------------------------------------------------------------

#[tokio::test]
async fn f_persistence_across_restart() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("persist.db");
    let db_s = db.to_str().unwrap().to_string();

    let srv = spawn_configured(cfg(&db_s)).await.unwrap();
    let c = http();
    let base1 = srv.base.clone();
    ensure_ws(&c, &base1, "keep").await;
    add_msgs(
        &c,
        &base1,
        "keep",
        "s",
        &[("alice", "remember the persimmon pudding")],
    )
    .await;
    srv.shutdown().await;

    let srv2 = spawn_configured(cfg(&db_s)).await.unwrap();
    let base2 = &srv2.base;
    let (st, w) = post(&c, &format!("{base2}/v3/workspaces"), json!({"id": "keep"})).await;
    assert_eq!(st, 200, "existing workspace after restart: {w}");
    let (st, page) = post(
        &c,
        &format!("{base2}/v3/workspaces/keep/sessions/s/messages/list"),
        json!({}),
    )
    .await;
    assert_eq!(st, 200);
    assert!(
        page["items"]
            .as_array()
            .unwrap()
            .iter()
            .any(|m| contains_ci(m["content"].as_str().unwrap_or(""), "persimmon")),
        "lost messages after restart: {page}"
    );
}

// ---------------------------------------------------------------------------
// G. Concurrency
// ---------------------------------------------------------------------------

#[tokio::test]
async fn g_concurrent_message_writes() {
    let (_dir, srv) = boot().await;
    let c = http();
    let base = srv.base.clone();
    ensure_ws(&c, &base, "conc").await;
    // create session first
    let _ = post(
        &c,
        &format!("{base}/v3/workspaces/conc/sessions"),
        json!({"id": "race"}),
    )
    .await;

    let n = 12;
    let mut handles = Vec::new();
    for i in 0..n {
        let client = c.clone();
        let url = format!("{base}/v3/workspaces/conc/sessions/race/messages");
        handles.push(tokio::spawn(async move {
            let resp = client
                .post(url)
                .json(&json!({"messages": [{"peer_id": format!("p{i}"), "content": format!("parallel-{i}")}]}))
                .send()
                .await
                .expect("send");
            (resp.status().as_u16(), resp.text().await.unwrap_or_default())
        }));
    }
    let mut ok = 0;
    for h in handles {
        let (st, body) = h.await.expect("join");
        assert_eq!(st, 201, "concurrent write failed {st} {body}");
        ok += 1;
    }
    assert_eq!(ok, n);

    let (st, page) = post(
        &c,
        &format!("{base}/v3/workspaces/conc/sessions/race/messages/list"),
        json!({}),
    )
    .await;
    assert_eq!(st, 200);
    let items = page["items"].as_array().unwrap();
    assert_eq!(items.len(), n as usize, "lost writes: {page}");
    let mut seen = HashSet::new();
    for m in items {
        seen.insert(m["content"].as_str().unwrap().to_string());
    }
    for i in 0..n {
        assert!(seen.contains(&format!("parallel-{i}")), "missing {i}");
    }
}

// ---------------------------------------------------------------------------
// H. Grounding (content-specific, not canned homework)
// ---------------------------------------------------------------------------

#[tokio::test]
async fn h_grounding_session_and_workspace() {
    // two isolated servers so nothing can leak via process state
    let (_d1, cook) = boot().await;
    let (_d2, hw) = boot().await;
    let c = http();

    add_msgs(
        &c,
        &cook.base,
        "w",
        "s",
        &[("alice", "I prefer making a cheese souffle this weekend.")],
    )
    .await;
    add_msgs(
        &c,
        &hw.base,
        "w",
        "s",
        &[("alice", "Hey there — can you help me with my math homework?")],
    )
    .await;

    let (_, cook_chat) = post(
        &c,
        &format!("{}/v3/workspaces/w/peers/alice/chat", cook.base),
        json!({"query": "What is the user working on?"}),
    )
    .await;
    let cook_txt = cook_chat["content"].as_str().unwrap_or("");
    assert!(
        contains_ci(cook_txt, "souffle") || contains_ci(cook_txt, "cheese"),
        "cooking chat missing cooking facts: {cook_txt}"
    );
    assert!(
        !contains_ci(cook_txt, "homework") && !contains_ci(cook_txt, "math"),
        "cooking chat invented homework: {cook_txt}"
    );

    let (_, hw_chat) = post(
        &c,
        &format!("{}/v3/workspaces/w/peers/alice/chat", hw.base),
        json!({"query": "What is the user working on?"}),
    )
    .await;
    let hw_txt = hw_chat["content"].as_str().unwrap_or("");
    assert!(
        contains_ci(hw_txt, "homework") || contains_ci(hw_txt, "math"),
        "homework chat missing homework: {hw_txt}"
    );
    assert!(
        !contains_ci(hw_txt, "souffle") && !contains_ci(hw_txt, "cheese"),
        "homework chat invented cooking: {hw_txt}"
    );

    // same workspace, session-scoped chat must not mix
    let (_d3, mixed) = boot().await;
    let b = &mixed.base;
    ensure_ws(&c, b, "mix").await;
    add_msgs(
        &c,
        b,
        "mix",
        "hw",
        &[("alice", "help me with my math homework please")],
    )
    .await;
    add_msgs(
        &c,
        b,
        "mix",
        "cook",
        &[("alice", "I love making a chocolate souffle")],
    )
    .await;

    let (_, scoped) = post(
        &c,
        &format!("{b}/v3/workspaces/mix/peers/alice/chat"),
        json!({"query": "what does alice like to cook?", "session_id": "cook"}),
    )
    .await;
    let scoped_txt = scoped["content"].as_str().unwrap_or("");
    assert!(
        contains_ci(scoped_txt, "souffle") || contains_ci(scoped_txt, "chocolate"),
        "{scoped_txt}"
    );
    // session-scoped messages should not include the homework utterance
    assert!(
        !contains_ci(scoped_txt, "math homework"),
        "session-scoped chat mixed in homework: {scoped_txt}"
    );
}

// ---------------------------------------------------------------------------
// I. Search precision
// ---------------------------------------------------------------------------

#[tokio::test]
async fn i_search_precision() {
    let (_dir, srv) = boot().await;
    let c = http();
    let base = &srv.base;
    ensure_ws(&c, base, "idx").await;
    add_msgs(
        &c,
        base,
        "idx",
        "s",
        &[
            ("alice", "I need help with my algebra homework tonight."),
            ("chef", "The chocolate souffle recipe uses four eggs."),
            ("alice", "Unrelated note about the weather in Lisbon."),
        ],
    )
    .await;

    let (_, hw) = post(
        &c,
        &format!("{base}/v3/workspaces/idx/search"),
        json!({"query": "homework", "limit": 10}),
    )
    .await;
    let hw_arr = hw.as_array().unwrap();
    assert!(
        !hw_arr.is_empty() && contains_ci(hw_arr[0]["content"].as_str().unwrap(), "homework"),
        "homework not top hit: {hw}"
    );
    assert!(
        hw_arr
            .iter()
            .all(|m| !contains_ci(m["content"].as_str().unwrap_or(""), "souffle")
                || contains_ci(m["content"].as_str().unwrap_or(""), "homework")),
        "homework search returned souffle as a hit: {hw}"
    );

    let (_, sf) = post(
        &c,
        &format!("{base}/v3/workspaces/idx/search"),
        json!({"query": "souffle", "limit": 10}),
    )
    .await;
    let sf_arr = sf.as_array().unwrap();
    assert!(
        !sf_arr.is_empty() && contains_ci(sf_arr[0]["content"].as_str().unwrap(), "souffle"),
        "souffle not top: {sf}"
    );
    assert!(
        sf_arr
            .iter()
            .all(|m| !contains_ci(m["content"].as_str().unwrap_or(""), "homework")),
        "souffle search returned homework: {sf}"
    );

    let (_, miss) = post(
        &c,
        &format!("{base}/v3/workspaces/idx/search"),
        json!({"query": "quantum-chromodynamics-xyz", "limit": 10}),
    )
    .await;
    assert!(miss.as_array().unwrap().is_empty(), "false positive: {miss}");
}

// ---------------------------------------------------------------------------
// J. Context token limit
// ---------------------------------------------------------------------------

#[tokio::test]
async fn j_context_token_limit_truncates() {
    let (_dir, srv) = boot().await;
    let c = http();
    let base = &srv.base;
    ensure_ws(&c, base, "tok").await;
    let long: Vec<(&str, String)> = (0..8)
        .map(|i| {
            (
                "alice",
                format!(
                    "Message number {i}: the quick brown fox jumps over the lazy dog and then some extra filler words for tokens."
                ),
            )
        })
        .collect();
    let refs: Vec<(&str, &str)> = long.iter().map(|(p, s)| (*p, s.as_str())).collect();
    add_msgs(&c, base, "tok", "s", &refs).await;

    let (st, full) = get(
        &c,
        &format!("{base}/v3/workspaces/tok/sessions/s/context?summary=false&tokens=100000"),
    )
    .await;
    assert_eq!(st, 200);
    let full_n = full["messages"].as_array().unwrap().len();
    assert_eq!(full_n, 8, "expected full history, got {full_n}");

    let (st, tiny) = get(
        &c,
        &format!("{base}/v3/workspaces/tok/sessions/s/context?summary=false&tokens=20"),
    )
    .await;
    assert_eq!(st, 200);
    let tiny_n = tiny["messages"].as_array().unwrap().len();
    assert!(
        tiny_n < full_n,
        "tiny token budget did not truncate: tiny={tiny_n} full={full_n} body={tiny}"
    );
    assert!(tiny["summary"].is_null() || tiny.get("summary").is_none() || tiny["summary"].is_null());
}

// ---------------------------------------------------------------------------
// K. Deriver queue
// ---------------------------------------------------------------------------

#[tokio::test]
async fn k_deriver_queue_inline_vs_held() {
    let c = http();

    // inline: after add_messages returns, queue is idle
    let (_d1, inline) = boot().await;
    ensure_ws(&c, &inline.base, "q").await;
    add_msgs(&c, &inline.base, "q", "s", &[("alice", "inline deriver fact")]).await;
    let (st, q) = get(&c, &format!("{}/v3/workspaces/q/queue/status", inline.base)).await;
    assert_eq!(st, 200);
    assert_eq!(q["pending_work_units"], 0, "inline left pending: {q}");
    assert_eq!(q["in_progress_work_units"], 0);
    assert!(q["completed_work_units"].as_i64().unwrap() > 0, "{q}");

    // held (DERIVER_INLINE=false and auto_deriver=false): pending then idle
    let (_d2, held) = boot_with(|cfg| {
        cfg.inline_deriver = false;
        cfg.auto_deriver = false;
    })
    .await;
    ensure_ws(&c, &held.base, "q").await;
    add_msgs(&c, &held.base, "q", "s", &[("alice", "queued deriver fact")]).await;
    let (st, q) = get(&c, &format!("{}/v3/workspaces/q/queue/status", held.base)).await;
    assert_eq!(st, 200);
    assert!(
        q["pending_work_units"].as_i64().unwrap() > 0,
        "expected pending work when deriver held: {q}"
    );

    process_queue(&held.state).expect("process");
    let (st, q) = get(&c, &format!("{}/v3/workspaces/q/queue/status", held.base)).await;
    assert_eq!(st, 200);
    assert_eq!(q["pending_work_units"], 0, "queue not drained: {q}");
    assert_eq!(q["in_progress_work_units"], 0);
}

// ---------------------------------------------------------------------------
// L. Auth
// ---------------------------------------------------------------------------

#[tokio::test]
async fn l_auth_bearer_and_hs256_jwt() {
    let secret = "scientific-jwt-secret";
    let (_dir, srv) = boot_with(|cfg| {
        cfg.use_auth = true;
        cfg.jwt_secret = Some(secret.into());
    })
    .await;
    let c = http();
    let base = &srv.base;

    // health stays open
    let (st, _) = get(&c, &format!("{base}/health")).await;
    assert_eq!(st, 200);

    // missing bearer
    let (st, v) = post(&c, &format!("{base}/v3/workspaces"), json!({"id": "x"})).await;
    assert_eq!(st, 401, "missing bearer should 401, got {st} {v}");

    // garbage token
    let resp = c
        .post(format!("{base}/v3/workspaces"))
        .bearer_auth("not-a-jwt")
        .json(&json!({"id": "x"}))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status().as_u16(), 401);

    // forged 3-part JWT with wrong signature must fail (this was a rewrite bug)
    let forged = "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJhZCI6dHJ1ZX0.notasignature";
    let resp = c
        .post(format!("{base}/v3/workspaces"))
        .bearer_auth(forged)
        .json(&json!({"id": "x"}))
        .send()
        .await
        .unwrap();
    assert_eq!(
        resp.status().as_u16(),
        401,
        "unsigned/forged JWT must not be accepted"
    );

    // raw secret as bearer is not a JWT (Python verify_jwt → 401 Invalid JWT)
    let resp = c
        .post(format!("{base}/v3/workspaces"))
        .bearer_auth(secret)
        .json(&json!({"id": "raw-secret-ws"}))
        .send()
        .await
        .unwrap();
    assert_eq!(
        resp.status().as_u16(),
        401,
        "raw secret bearer must 401, got {}",
        resp.status()
    );
    let body: Value = resp.json().await.unwrap();
    assert_eq!(body["detail"].as_str().unwrap_or(""), "Invalid JWT", "{body}");

    // valid HS256
    let token = hs256_jwt(secret);
    let resp = c
        .post(format!("{base}/v3/workspaces"))
        .bearer_auth(&token)
        .json(&json!({"id": "jwt-ws"}))
        .send()
        .await
        .unwrap();
    assert!(
        resp.status().is_success(),
        "valid HS256 JWT rejected: {} {}",
        resp.status(),
        resp.text().await.unwrap_or_default()
    );
}

// ---------------------------------------------------------------------------
// M. Comparison: Python SDK v3 paths vs rewrite
// ---------------------------------------------------------------------------

#[tokio::test]
async fn m_upstream_v3_path_comparison() {
    let (_dir, srv) = boot().await;
    let c = http();
    let base = &srv.base;
    ensure_ws(&c, base, "cmp").await;
    add_msgs(&c, base, "cmp", "s1", &[("alice", "comparison ping")]).await;

    // Eight paths taken from sdks/python/src/honcho/http/routes.py
    let mut rows: Vec<(&str, &str, u16)> = Vec::new();

    let checks: Vec<(&str, reqwest::Method, String, Option<Value>)> = vec![
        (
            "POST /v3/workspaces",
            reqwest::Method::POST,
            format!("{base}/v3/workspaces"),
            Some(json!({"id": "cmp"})),
        ),
        (
            "POST /v3/workspaces/{{id}}/peers",
            reqwest::Method::POST,
            format!("{base}/v3/workspaces/cmp/peers"),
            Some(json!({"id": "alice"})),
        ),
        (
            "POST /v3/workspaces/{{id}}/sessions",
            reqwest::Method::POST,
            format!("{base}/v3/workspaces/cmp/sessions"),
            Some(json!({"id": "s1"})),
        ),
        (
            "POST .../sessions/{{sid}}/messages",
            reqwest::Method::POST,
            format!("{base}/v3/workspaces/cmp/sessions/s1/messages"),
            Some(json!({"messages": [{"peer_id": "alice", "content": "second ping"}]})),
        ),
        (
            "POST .../messages/list",
            reqwest::Method::POST,
            format!("{base}/v3/workspaces/cmp/sessions/s1/messages/list"),
            Some(json!({})),
        ),
        (
            "GET .../sessions/{{sid}}/context",
            reqwest::Method::GET,
            format!("{base}/v3/workspaces/cmp/sessions/s1/context?tokens=1000"),
            None,
        ),
        (
            "POST .../sessions/{{sid}}/search",
            reqwest::Method::POST,
            format!("{base}/v3/workspaces/cmp/sessions/s1/search"),
            Some(json!({"query": "ping", "limit": 5})),
        ),
        (
            "GET .../queue/status",
            reqwest::Method::GET,
            format!("{base}/v3/workspaces/cmp/queue/status"),
            None,
        ),
    ];

    for (name, method, url, body) in checks {
        let (st, _) = json_req(&c, method, &url, body).await;
        rows.push((name, "implemented", st));
        assert!(
            (200..300).contains(&st),
            "upstream path {name} failed on rewrite: {st}"
        );
    }

    // documented gaps
    let (st, _) = post(
        &c,
        &format!("{base}/v3/workspaces/cmp/schedule_dream"),
        json!({"observer": "alice", "dream_type": "omni"}),
    )
    .await;
    assert_eq!(st, 204, "schedule_dream");
}

// ---------------------------------------------------------------------------
// Extra fixtures the original homework test never used
// ---------------------------------------------------------------------------

#[tokio::test]
async fn extra_unicode_long_text_delete_upload_empty_session() {
    let (_dir, srv) = boot().await;
    let c = http();
    let base = &srv.base;
    ensure_ws(&c, base, "fx").await;

    // empty session context
    let (st, _) = post(
        &c,
        &format!("{base}/v3/workspaces/fx/sessions"),
        json!({"id": "empty"}),
    )
    .await;
    assert!(st < 300);
    let (st, ctx) = get(
        &c,
        &format!("{base}/v3/workspaces/fx/sessions/empty/context?summary=true&tokens=100"),
    )
    .await;
    assert_eq!(st, 200);
    assert!(ctx["messages"].as_array().unwrap().is_empty());

    // unicode
    add_msgs(
        &c,
        base,
        "fx",
        "uni",
        &[("alice", "こんにちは 🍣 soufflé naïve")],
    )
    .await;
    let (st, page) = post(
        &c,
        &format!("{base}/v3/workspaces/fx/sessions/uni/messages/list"),
        json!({}),
    )
    .await;
    assert_eq!(st, 200);
    let content = page["items"][0]["content"].as_str().unwrap();
    assert!(content.contains("こんにちは"), "{content}");
    assert!(content.contains("🍣"), "{content}");
    assert!(content.contains("soufflé"), "{content}");

    let (st, hits) = post(
        &c,
        &format!("{base}/v3/workspaces/fx/search"),
        json!({"query": "こんにちは", "limit": 5}),
    )
    .await;
    assert_eq!(st, 200);
    assert!(
        !hits.as_array().unwrap().is_empty(),
        "unicode search missed: {hits}"
    );

    // long text + file upload chunking
    let long = format!("{}\n\n{}", "A".repeat(4500), "B".repeat(4500));
    assert!(long.len() > 4000);
    let form = reqwest::multipart::Form::new()
        .text("peer_id", "alice")
        .part(
            "file",
            reqwest::multipart::Part::bytes(long.into_bytes())
                .file_name("notes.txt")
                .mime_str("text/plain")
                .unwrap(),
        );
    let resp = c
        .post(format!(
            "{base}/v3/workspaces/fx/sessions/upload-s/messages/upload"
        ))
        .multipart(form)
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status().as_u16(), 201, "upload");
    let created: Value = resp.json().await.unwrap();
    let n = created.as_array().unwrap().len();
    assert!(n >= 2, "expected chunked messages, got {n}: {created}");

    // delete session marks inactive (GET-by-id is 405 like Python)
    let (st, _) = delete(&c, &format!("{base}/v3/workspaces/fx/sessions/uni")).await;
    assert_eq!(st, 202);
    let (st, _) = get(&c, &format!("{base}/v3/workspaces/fx/sessions/uni")).await;
    assert_eq!(st, 405);
    let (st, page) = post(&c, &format!("{base}/v3/workspaces/fx/sessions/list"), json!({})).await;
    assert_eq!(st, 200);
    assert!(
        page["items"].as_array().unwrap().iter().all(|s| s["id"] != "uni"),
        "inactive session still listed: {page}"
    );

    // workspace delete 409 while an active session remains
    add_msgs(&c, base, "fx", "keepme", &[("alice", "cascade-marker-zzz")]).await;
    let (st, _) = delete(&c, &format!("{base}/v3/workspaces/fx")).await;
    assert_eq!(st, 409, "active sessions must block workspace delete");
    let (st, _) = delete(&c, &format!("{base}/v3/workspaces/fx/sessions/keepme")).await;
    assert_eq!(st, 202);
    let (st, _) = delete(&c, &format!("{base}/v3/workspaces/fx/sessions/upload-s")).await;
    assert_eq!(st, 202);
    let (st, _) = delete(&c, &format!("{base}/v3/workspaces/fx/sessions/empty")).await;
    assert_eq!(st, 202);
    let (st, _) = delete(&c, &format!("{base}/v3/workspaces/fx")).await;
    assert_eq!(st, 202);
    let (st, _) = get(&c, &format!("{base}/v3/workspaces/fx")).await;
    assert_eq!(st, 405);
    ensure_ws(&c, base, "fx").await;
    let (st, hits) = post(
        &c,
        &format!("{base}/v3/workspaces/fx/search"),
        json!({"query": "cascade-marker-zzz", "limit": 5}),
    )
    .await;
    assert_eq!(st, 200);
    assert!(
        hits.as_array().unwrap().is_empty(),
        "workspace delete left orphan messages: {hits}"
    );

    // multi-session same peer
    ensure_ws(&c, base, "multi").await;
    add_msgs(&c, base, "multi", "one", &[("alice", "session one note")]).await;
    add_msgs(&c, base, "multi", "two", &[("alice", "session two note")]).await;
    let (st, page) = post(
        &c,
        &format!("{base}/v3/workspaces/multi/peers/alice/sessions"),
        json!({}),
    )
    .await;
    assert_eq!(st, 200);
    let ids: HashSet<String> = page["items"]
        .as_array()
        .unwrap()
        .iter()
        .map(|s| s["id"].as_str().unwrap().to_string())
        .collect();
    assert!(ids.contains("one") && ids.contains("two"), "{ids:?}");
}

#[tokio::test]
async fn extra_sdk_matches_http_queue_and_context() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("h.db");
    let (base, _h) = spawn_test_server(db.to_str().unwrap()).await.unwrap();
    let honcho = Honcho::new("sdk-http").base_url(&base);
    let alice = honcho.peer("alice");
    let session = honcho.session("s");
    session
        .add_messages([alice.message("SDK and HTTP should agree on this persimmon.")])
        .await
        .unwrap();

    let sdk_ctx = session.context(true, 5000).await.unwrap();
    assert!(sdk_ctx
        .messages
        .iter()
        .any(|m| m.content.contains("persimmon")));

    let c = http();
    let (st, http_ctx) = get(
        &c,
        &format!("{base}/v3/workspaces/sdk-http/sessions/s/context?summary=true&tokens=5000"),
    )
    .await;
    assert_eq!(st, 200);
    assert_eq!(
        sdk_ctx.messages.len(),
        http_ctx["messages"].as_array().unwrap().len()
    );

    let q = honcho.queue_status().await.unwrap();
    assert_eq!(q.pending_work_units, 0);
}


const OAT: &str = "I've been drinking oat milk in my coffee ever since Priya recommended it last month.";

async fn seed_alice_session(c: &reqwest::Client, base: &str, ws: &str, sid: &str) {
    ensure_ws(c, base, ws).await;
    let (st, _) = post(c, &format!("{base}/v3/workspaces/{ws}/peers"), json!({"id": "alice"})).await;
    assert!(st == 200 || st == 201, "peer {st}");
    let (st, _) = post(
        c,
        &format!("{base}/v3/workspaces/{ws}/sessions"),
        json!({"id": sid, "peers": {"alice": {}}}),
    )
    .await;
    assert!(st == 200 || st == 201, "session {st}");
}

async fn peer_representation(c: &reqwest::Client, base: &str, ws: &str) -> String {
    let (st, v) = post(
        c,
        &format!("{base}/v3/workspaces/{ws}/peers/alice/representation"),
        json!({}),
    )
    .await;
    assert_eq!(st, 200, "representation {v}");
    v["representation"]
        .as_str()
        .or_else(|| v["content"].as_str())
        .or_else(|| v.as_str())
        .unwrap_or("")
        .to_string()
}

#[tokio::test]
async fn flush_off_17_token_message_leaves_representation_empty_and_queue_pending() {
    let (_dir, srv) = boot_with(|c| {
        c.flush_enabled = false;
        c.local_deriver = true;
        c.inline_deriver = true;
    })
    .await;
    let c = http();
    let base = &srv.base;
    let ws = "batch-off";
    seed_alice_session(&c, base, ws, "oat").await;
    let created = add_msgs(&c, base, ws, "oat", &[("alice", OAT)]).await;
    assert_eq!(created[0]["token_count"], 17);
    let (st, q) = get(&c, &format!("{base}/v3/workspaces/{ws}/queue/status")).await;
    assert_eq!(st, 200);
    assert!(
        q["pending_work_units"].as_i64().unwrap_or(0) > 0,
        "sub-threshold work must stay pending: {q}"
    );
    let rep = peer_representation(&c, base, ws).await;
    assert!(
        rep.trim().is_empty(),
        "flush off must not derive a 17-token message: {rep:?}"
    );
}

#[tokio::test]
async fn flush_on_fills_representation_extractive() {
    let (_dir, srv) = boot().await; // cfg sets flush_enabled=true
    let c = http();
    let base = &srv.base;
    let ws = "batch-on";
    seed_alice_session(&c, base, ws, "oat").await;
    add_msgs(&c, base, ws, "oat", &[("alice", OAT)]).await;
    let rep = peer_representation(&c, base, ws).await;
    assert!(
        contains_ci(&rep, "oat") || contains_ci(&rep, "milk") || contains_ci(&rep, "Priya"),
        "flush on should extract: {rep:?}"
    );
    let (st, q) = get(&c, &format!("{base}/v3/workspaces/{ws}/queue/status")).await;
    assert_eq!(st, 200);
    assert_eq!(q["pending_work_units"], 0, "{q}");
}

#[tokio::test]
async fn flush_off_target_tokens_zero_processes() {
    let (_dir, srv) = boot_with(|c| {
        c.flush_enabled = false;
        c.representation_batch_work_unit_target_tokens = 0;
        c.local_deriver = true;
        c.inline_deriver = true;
    })
    .await;
    let c = http();
    let base = &srv.base;
    let ws = "batch-tok0";
    seed_alice_session(&c, base, ws, "oat").await;
    add_msgs(&c, base, ws, "oat", &[("alice", OAT)]).await;
    let rep = peer_representation(&c, base, ws).await;
    assert!(!rep.trim().is_empty(), "target_tokens=0 must process: {rep:?}");
}

#[tokio::test]
async fn flush_off_max_age_zero_with_tokens_over_threshold_processes() {
    let (_dir, srv) = boot_with(|c| {
        c.flush_enabled = false;
        c.representation_batch_work_unit_target_tokens = 1;
        c.representation_batch_max_age_seconds = 0;
        c.local_deriver = true;
        c.inline_deriver = true;
    })
    .await;
    let c = http();
    let base = &srv.base;
    let ws = "batch-over";
    seed_alice_session(&c, base, ws, "oat").await;
    add_msgs(&c, base, ws, "oat", &[("alice", OAT)]).await;
    let rep = peer_representation(&c, base, ws).await;
    assert!(
        !rep.trim().is_empty(),
        "17 tokens > target 1 even with max_age=0: {rep:?}"
    );
}

#[tokio::test]
async fn age_gate_flushes_subthreshold_representation() {
    let (_dir, srv) = boot_with(|c| {
        c.flush_enabled = false;
        c.representation_batch_work_unit_target_tokens = 512;
        c.representation_batch_max_age_seconds = 60;
        c.local_deriver = true;
        c.inline_deriver = true;
        c.auto_deriver = true;
    })
    .await;
    let c = http();
    let base = &srv.base;
    let ws = "batch-age";
    seed_alice_session(&c, base, ws, "oat").await;
    add_msgs(&c, base, ws, "oat", &[("alice", OAT)]).await;
    let empty = peer_representation(&c, base, ws).await;
    assert!(empty.trim().is_empty(), "should still be gated: {empty:?}");

    let pending = srv.state.store.pending_tasks(200).unwrap();
    assert!(pending.iter().any(|t| t.task_type == "representation"));
    for t in &pending {
        if t.task_type == "representation" {
            srv.state
                .store
                .set_queue_created_at(t.id, "2020-01-01T00:00:00.000000Z")
                .unwrap();
        }
    }
    process_queue(&srv.state).unwrap();
    let rep = peer_representation(&c, base, ws).await;
    assert!(
        !rep.trim().is_empty(),
        "age-flush should fill representation: {rep:?}"
    );
}

#[tokio::test]
async fn conclusion_query_cosine_ranking_with_injected_embeddings() {
    let (_dir, srv) = boot_with(|c| {
        c.flush_enabled = true;
        c.test_query_embedding = Some(vec![1.0, 0.0, 0.0]);
    })
    .await;
    let c = http();
    let base = &srv.base;
    let ws = "emb-conc";
    ensure_ws(&c, base, ws).await;
    let created: Value = c
        .post(format!("{base}/v3/workspaces/{ws}/conclusions"))
        .json(&json!({"conclusions": [
            {"content": "unrelated zebra", "observer_id": "alice", "observed_id": "alice"},
            {"content": "alice mentioned a contract", "observer_id": "alice", "observed_id": "alice"}
        ]}))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let items = created.as_array().unwrap();
    let near_id = items[0]["id"].as_str().unwrap();
    let far_id = items[1]["id"].as_str().unwrap();
    srv.state
        .store
        .upsert_conclusion_embedding(near_id, &[1.0, 0.0, 0.0])
        .unwrap();
    srv.state
        .store
        .upsert_conclusion_embedding(far_id, &[0.0, 1.0, 0.0])
        .unwrap();

    let (st, hits) = post(
        &c,
        &format!("{base}/v3/workspaces/{ws}/conclusions/query"),
        json!({
            "query": "zzzz-no-lexical",
            "top_k": 10,
            "filters": {"observer": "alice", "observed": "alice"}
        }),
    )
    .await;
    assert_eq!(st, 200, "{hits}");
    let arr = hits.as_array().unwrap();
    assert!(!arr.is_empty());
    assert_eq!(arr[0]["id"].as_str().unwrap(), near_id, "cosine-near first: {hits}");

    let (st, tight) = post(
        &c,
        &format!("{base}/v3/workspaces/{ws}/conclusions/query"),
        json!({
            "query": "zzzz-no-lexical",
            "top_k": 10,
            "distance": 0.1,
            "filters": {"observer": "alice", "observed": "alice"}
        }),
    )
    .await;
    assert_eq!(st, 200, "{tight}");
    let tight_ids: Vec<&str> = tight
        .as_array()
        .unwrap()
        .iter()
        .map(|x| x["id"].as_str().unwrap())
        .collect();
    assert!(tight_ids.contains(&near_id), "{tight}");
    assert!(!tight_ids.contains(&far_id), "distance 0.1 must drop far vector: {tight}");
}
