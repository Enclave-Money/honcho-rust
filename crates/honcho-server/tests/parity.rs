//! Production-parity slice: webhook delivery, dreams, SDK methods, optional Postgres.

use std::sync::{Arc, Mutex};
use std::time::Duration;

use axum::extract::Request;
use axum::http::StatusCode;
use axum::routing::post;
use axum::Router;
use honcho::Honcho;
use honcho_server::{process_queue, spawn_configured, spawn_test_server, ServerConfig};
use serde_json::{json, Value};
use tokio::net::TcpListener;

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

struct HookSink {
    url: String,
    bodies: Arc<Mutex<Vec<(String, Option<String>)>>>,
}

fn spawn_hook_listener() -> HookSink {
    let bodies = Arc::new(Mutex::new(Vec::new()));
    let captured = bodies.clone();
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .expect("hook rt");
        rt.block_on(async move {
            let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind hook");
            tx.send(listener.local_addr().expect("addr")).ok();
            let app = Router::new().route(
                "/hook",
                post(move |req: Request| {
                    let captured = captured.clone();
                    async move {
                        let sig = req
                            .headers()
                            .get("X-Honcho-Signature")
                            .and_then(|v| v.to_str().ok())
                            .map(|s| s.to_string());
                        let bytes = axum::body::to_bytes(req.into_body(), 64 * 1024)
                            .await
                            .unwrap_or_default();
                        captured
                            .lock()
                            .unwrap()
                            .push((String::from_utf8_lossy(&bytes).into_owned(), sig));
                        StatusCode::OK
                    }
                }),
            );
            let _ = axum::serve(listener, app).await;
        });
    });
    let addr = rx.recv().expect("hook addr");
    HookSink {
        url: format!("http://{addr}/hook"),
        bodies,
    }
}

async fn boot(mut tweak: impl FnMut(&mut ServerConfig)) -> (tempfile::TempDir, honcho_server::TestServer) {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("honcho.db");
    let mut c = cfg(db.to_str().unwrap());
    tweak(&mut c);
    let server = spawn_configured(c).await.expect("spawn");
    (dir, server)
}

#[tokio::test]
async fn webhook_fires_on_message_create_and_test_endpoint() {
    let hook = spawn_hook_listener();
    let (_dir, server) = boot(|c| {
        c.webhook_secret = Some("hook-secret".into());
    })
    .await;
    let base = &server.base;
    let client = http();
    let ws = "hook-ws";

    let st = client
        .post(format!("{base}/v3/workspaces"))
        .json(&json!({"id": ws}))
        .send()
        .await
        .unwrap()
        .status();
    assert!(st.is_success(), "workspace {st}");

    let created = client
        .post(format!("{base}/v3/workspaces/{ws}/webhooks"))
        .json(&json!({"url": hook.url}))
        .send()
        .await
        .unwrap();
    assert!(
        created.status().is_success(),
        "register webhook {}",
        created.status()
    );

    client
        .post(format!("{base}/v3/workspaces/{ws}/peers"))
        .json(&json!({"id": "alice"}))
        .send()
        .await
        .unwrap();
    client
        .post(format!("{base}/v3/workspaces/{ws}/sessions"))
        .json(&json!({"id": "s1"}))
        .send()
        .await
        .unwrap();

    let msg = client
        .post(format!("{base}/v3/workspaces/{ws}/sessions/s1/messages"))
        .json(&json!({"messages": [{"content": "hello from alice", "peer_id": "alice"}]}))
        .send()
        .await
        .unwrap();
    assert_eq!(msg.status(), 201, "message create must succeed even if webhook is slow");

    let bodies = hook.bodies.lock().unwrap().clone();
    assert!(
        !bodies.is_empty(),
        "message create should POST queue.empty to the registered webhook"
    );
    let parsed_all: Vec<Value> = bodies
        .iter()
        .map(|(b, _)| serde_json::from_str(b).expect("json envelope"))
        .collect();
    assert!(
        parsed_all.iter().all(|v| v["type"] != "message.created"),
        "Python only publishes test.event and queue.empty, not message.created: {parsed_all:?}"
    );
    let empty = parsed_all.iter().find(|v| v["type"] == "queue.empty").expect("queue.empty when deriver drains");
    assert_eq!(empty["data"]["workspace_id"], ws);
    assert!(empty["data"]["queue_type"] == "representation" || empty["data"]["queue_type"] == "summary");
    assert_eq!(empty["data"]["session_id"], "s1");
    let sig = bodies.iter().find(|(b, _)| b.contains("queue.empty")).and_then(|(_, s)| s.clone());
    assert!(sig.as_ref().map(|s| s.len() == 64).unwrap_or(false), "HMAC hex");

    let before = bodies.len();
    let test = client
        .get(format!("{base}/v3/workspaces/{ws}/webhooks/test"))
        .send()
        .await
        .unwrap();
    assert_eq!(test.status(), 200);
    let bodies = hook.bodies.lock().unwrap().clone();
    assert!(bodies.len() > before, "/webhooks/test should POST");
    let last = bodies.last().unwrap();
    let parsed: Value = serde_json::from_str(&last.0).unwrap();
    assert_eq!(parsed["type"], "test.event");
    assert_eq!(parsed["data"]["workspace_id"], ws);
}

#[tokio::test]
async fn webhook_non_2xx_does_not_fail_message_create() {
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        rt.block_on(async move {
            let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
            tx.send(listener.local_addr().unwrap()).ok();
            let app = Router::new().route("/hook", post(|| async { StatusCode::INTERNAL_SERVER_ERROR }));
            let _ = axum::serve(listener, app).await;
        });
    });
    let addr = rx.recv().unwrap();
    let url = format!("http://{addr}/hook");

    let (_dir, server) = boot(|_| {}).await;
    let base = &server.base;
    let client = http();
    let ws = "hook-fail";
    client
        .post(format!("{base}/v3/workspaces"))
        .json(&json!({"id": ws}))
        .send()
        .await
        .unwrap();
    client
        .post(format!("{base}/v3/workspaces/{ws}/webhooks"))
        .json(&json!({"url": url}))
        .send()
        .await
        .unwrap();
    client
        .post(format!("{base}/v3/workspaces/{ws}/peers"))
        .json(&json!({"id": "alice"}))
        .send()
        .await
        .unwrap();
    client
        .post(format!("{base}/v3/workspaces/{ws}/sessions"))
        .json(&json!({"id": "s1"}))
        .send()
        .await
        .unwrap();
    let msg = client
        .post(format!("{base}/v3/workspaces/{ws}/sessions/s1/messages"))
        .json(&json!({"messages": [{"content": "still created", "peer_id": "alice"}]}))
        .send()
        .await
        .unwrap();
    assert_eq!(msg.status(), 201);
}

#[tokio::test]
async fn schedule_dream_card_refresh_regenerates_local() {
    let (_dir, server) = boot(|_| {}).await;
    let base = &server.base;
    let client = http();
    let ws = "dream-ws";
    client
        .post(format!("{base}/v3/workspaces"))
        .json(&json!({"id": ws}))
        .send()
        .await
        .unwrap();
    client
        .post(format!("{base}/v3/workspaces/{ws}/peers"))
        .json(&json!({"id": "alice"}))
        .send()
        .await
        .unwrap();
    client
        .post(format!("{base}/v3/workspaces/{ws}/sessions"))
        .json(&json!({"id": "s1"}))
        .send()
        .await
        .unwrap();
    client
        .post(format!("{base}/v3/workspaces/{ws}/sessions/s1/messages"))
        .json(&json!({
            "messages": [{
                "content": "I like oat milk in my coffee ever since Priya recommended it.",
                "peer_id": "alice"
            }]
        }))
        .send()
        .await
        .unwrap();

    let set = client
        .put(format!("{base}/v3/workspaces/{ws}/peers/alice/card"))
        .json(&json!({"peer_card": ["MANUAL_PLACEHOLDER"]}))
        .send()
        .await
        .unwrap();
    assert!(set.status().is_success());
    let card: Value = set.json().await.unwrap();
    assert_eq!(card["peer_card"][0], "MANUAL_PLACEHOLDER");

    let st = client
        .post(format!("{base}/v3/workspaces/{ws}/schedule_dream"))
        .json(&json!({"observer": "alice", "dream_type": "card_refresh", "rebuild": true}))
        .send()
        .await
        .unwrap()
        .status();
    assert_eq!(st, 204);

    let got: Value = client
        .get(format!("{base}/v3/workspaces/{ws}/peers/alice/card"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let items = got["peer_card"].as_array().cloned().unwrap_or_default();
    let joined = items
        .iter()
        .filter_map(|v| v.as_str())
        .collect::<Vec<_>>()
        .join(" | ");
    assert!(
        !items.is_empty() && !joined.contains("MANUAL_PLACEHOLDER"),
        "card should be regenerated from messages, got {got}"
    );

    let repr: Value = client
        .post(format!("{base}/v3/workspaces/{ws}/peers/alice/representation"))
        .json(&json!({}))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let text = repr["representation"].as_str().unwrap_or("");
    assert!(
        !text.is_empty(),
        "representation should be present after card_refresh"
    );
}

#[tokio::test]
async fn schedule_dream_noop_when_deriver_disabled() {
    let (_dir, server) = boot(|c| {
        c.dream_enabled = false;
        c.auto_deriver = false;
    })
    .await;
    let base = &server.base;
    let client = http();
    let ws = "dream-off";
    client
        .post(format!("{base}/v3/workspaces"))
        .json(&json!({"id": ws}))
        .send()
        .await
        .unwrap();
    client
        .post(format!("{base}/v3/workspaces/{ws}/peers"))
        .json(&json!({"id": "alice"}))
        .send()
        .await
        .unwrap();
    let st = client
        .post(format!("{base}/v3/workspaces/{ws}/schedule_dream"))
        .json(&json!({"observer": "alice", "dream_type": "omni"}))
        .send()
        .await
        .unwrap()
        .status();
    assert_eq!(st, 400, "Python returns 400 when dreams/deriver are disabled");
    let body: Value = client
        .post(format!("{base}/v3/workspaces/{ws}/schedule_dream"))
        .json(&json!({"observer": "alice", "dream_type": "omni"}))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(
        body["detail"],
        "Dreams are not enabled in the system configuration"
    );
}

#[tokio::test]
async fn sdk_methods_hit_existing_routes() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("sdk.db");
    let (base, _h) = spawn_test_server(db.to_str().unwrap()).await.unwrap();
    let honcho = Honcho::new("sdk-ws").base_url(&base);
    honcho.ensure_workspace().await.unwrap();

    let alice = honcho.peer("alice");
    alice.ensure().await.unwrap();
    alice
        .set_card(&["initial card fact".into()])
        .await
        .unwrap();
    let card = alice.get_card().await.unwrap();
    assert_eq!(card.peer_card.as_deref(), Some(&["initial card fact".to_string()][..]));

    let session = honcho.session("talk");
    session.ensure().await.unwrap();
    session
        .add_messages([alice.message("I like oat milk in coffee")])
        .await
        .unwrap();

    let added = alice
        .create_conclusions(&["alice likes oat milk".into()])
        .await
        .unwrap();
    assert!(!added.is_empty());
    let listed = alice.conclusions().await.unwrap();
    assert!(listed.total >= 1);
    let queried = alice.query_conclusions("oat milk").await.unwrap();
    assert!(!queried.is_empty());
    alice.delete_conclusion(&added[0].id).await.unwrap();

    honcho
        .schedule_dream("alice", "card_refresh")
        .await
        .unwrap();

    let scope = honcho.scope("lab");
    let rec = scope.ensure().await.unwrap();
    assert_eq!(rec.id, "lab");
    let scopes = honcho.scopes().await.unwrap();
    assert!(scopes.items.iter().any(|s| s.id == "lab"));

    let stream = honcho.chat_stream("oat milk").await.unwrap();
    assert!(!stream.is_empty(), "workspace chat_stream should yield text");
    let pstream = alice.chat_stream("oat milk").await.unwrap();
    assert!(!pstream.is_empty());

    let uploaded = session
        .upload_file("alice", "note.txt", b"plain text note about Priya".to_vec(), "text/plain")
        .await
        .unwrap();
    assert!(!uploaded.is_empty());

    let cloned = session.clone_session(None).await.unwrap();
    assert_ne!(cloned.id, session.id);

    session.set_peers(&["alice"]).await.unwrap();
    let _ = session.remove_peers(&["alice"]).await;

    session.delete().await.unwrap();
}

#[tokio::test]
async fn postgres_url_helpers_are_public() {
    assert!(honcho_core::is_postgres_url("postgresql+psycopg://u:p@localhost/db"));
    assert!(!honcho_core::is_postgres_url(":memory:"));
}

#[tokio::test]
async fn list_and_search_filters_match_python_dsl() {
    let (_dir, server) = boot(|_| {}).await;
    let base = &server.base;
    let client = http();
    let ws = "filt-ws";
    client.post(format!("{base}/v3/workspaces")).json(&json!({"id": ws})).send().await.unwrap();
    for id in ["alice", "bob"] {
        client
            .post(format!("{base}/v3/workspaces/{ws}/peers"))
            .json(&json!({"id": id}))
            .send()
            .await
            .unwrap();
    }
    client
        .post(format!("{base}/v3/workspaces/{ws}/sessions"))
        .json(&json!({"id": "talk", "peers": {"alice": {}, "bob": {}}}))
        .send()
        .await
        .unwrap();
    let created: Value = client
        .post(format!("{base}/v3/workspaces/{ws}/sessions/talk/messages"))
        .json(&json!({
            "messages": [
                {"content": "alice likes oat milk with Priya", "peer_id": "alice", "metadata": {"tag": "dairy"}},
                {"content": "bob prefers soy milk", "peer_id": "bob", "metadata": {"tag": "soy"}},
                {"content": "alice again mentions Priya", "peer_id": "alice", "metadata": {"tag": "dairy"}}
            ]
        }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(created.as_array().unwrap().len(), 3);

    let page: Value = client
        .post(format!("{base}/v3/workspaces/{ws}/sessions/talk/messages/list"))
        .json(&json!({"filters": {"peer_id": "alice"}}))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(page["total"], 2, "peer_id eq {page}");
    assert!(page["items"].as_array().unwrap().iter().all(|m| m["peer_id"] == "alice"));

    let page: Value = client
        .post(format!("{base}/v3/workspaces/{ws}/sessions/talk/messages/list"))
        .json(&json!({"filters": {"metadata": {"tag": "soy"}}}))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(page["total"], 1, "metadata contains {page}");
    assert_eq!(page["items"][0]["peer_id"], "bob");

    let page: Value = client
        .post(format!("{base}/v3/workspaces/{ws}/sessions/talk/messages/list"))
        .json(&json!({"filters": {"OR": [{"peer_id": "bob"}, {"peer_id": "alice"}]}}))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(page["total"], 3, "OR {page}");

    let hits: Value = client
        .post(format!("{base}/v3/workspaces/{ws}/search"))
        .json(&json!({"query": "Priya", "filters": {"peer_id": "alice"}}))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let hits = hits.as_array().unwrap();
    assert!(!hits.is_empty(), "search with peer_id filter should hit");
    assert!(hits.iter().all(|m| m["peer_id"] == "alice"));

    let bad = client
        .post(format!("{base}/v3/workspaces/{ws}/sessions/talk/messages/list"))
        .json(&json!({"filters": {"not_a_column": "x"}}))
        .send()
        .await
        .unwrap();
    assert_eq!(bad.status(), 422);
}

#[tokio::test]
async fn clone_session_copies_messages_up_to_cutoff_and_peers() {
    let (_dir, server) = boot(|_| {}).await;
    let base = &server.base;
    let client = http();
    let ws = "clone-ws";
    client.post(format!("{base}/v3/workspaces")).json(&json!({"id": ws})).send().await.unwrap();
    for id in ["alice", "bob"] {
        client
            .post(format!("{base}/v3/workspaces/{ws}/peers"))
            .json(&json!({"id": id}))
            .send()
            .await
            .unwrap();
    }
    client
        .post(format!("{base}/v3/workspaces/{ws}/sessions"))
        .json(&json!({"id": "orig", "peers": {"alice": {}, "bob": {}}}))
        .send()
        .await
        .unwrap();
    let created: Value = client
        .post(format!("{base}/v3/workspaces/{ws}/sessions/orig/messages"))
        .json(&json!({
            "messages": [
                {"content": "one", "peer_id": "alice"},
                {"content": "two", "peer_id": "bob"},
                {"content": "three", "peer_id": "alice"}
            ]
        }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let msgs = created.as_array().unwrap();
    assert_eq!(msgs.len(), 3);
    let cutoff = msgs[1]["id"].as_str().unwrap();

    let cloned: Value = client
        .post(format!("{base}/v3/workspaces/{ws}/sessions/orig/clone?message_id={cutoff}"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let clone_id = cloned["id"].as_str().unwrap();
    assert_ne!(clone_id, "orig");

    let page: Value = client
        .post(format!("{base}/v3/workspaces/{ws}/sessions/{clone_id}/messages/list"))
        .json(&json!({}))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(page["total"], 2, "clone at message 2 should have 2 messages, got {page}");
    let contents: Vec<&str> = page["items"]
        .as_array()
        .unwrap()
        .iter()
        .map(|m| m["content"].as_str().unwrap())
        .collect();
    assert_eq!(contents, vec!["one", "two"]);

    let peers: Value = client
        .get(format!("{base}/v3/workspaces/{ws}/sessions/{clone_id}/peers"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let ids: Vec<&str> = peers["items"]
        .as_array()
        .unwrap()
        .iter()
        .map(|p| p["id"].as_str().unwrap())
        .collect();
    assert!(ids.contains(&"alice") && ids.contains(&"bob"), "clone should copy peers {peers}");
}

#[tokio::test]
async fn chat_provider_selection_is_public() {
    use honcho_server::llm::select_chat_provider;
    assert!(select_chat_provider(None, None, None, None, None, None).is_none());
    let p = select_chat_provider(None, Some("sk-ant"), None, None, None, None).unwrap();
    assert_eq!(p.name(), "anthropic");
}



#[tokio::test]
async fn observe_me_false_hides_peer_from_others_representation() {
    let (_dir, server) = boot(|_| {}).await;
    let base = &server.base;
    let client = http();
    let ws = "obs-ws";
    client.post(format!("{base}/v3/workspaces")).json(&json!({"id": ws})).send().await.unwrap();
    client.post(format!("{base}/v3/workspaces/{ws}/peers")).json(&json!({"id": "alice"})).send().await.unwrap();
    client.post(format!("{base}/v3/workspaces/{ws}/peers")).json(&json!({"id": "bob"})).send().await.unwrap();
    let st = client
        .post(format!("{base}/v3/workspaces/{ws}/sessions"))
        .json(&json!({
            "id": "s1",
            "peers": {
                "alice": {"observe_me": false, "observe_others": false},
                "bob": {"observe_me": true, "observe_others": true}
            }
        }))
        .send()
        .await
        .unwrap()
        .status();
    assert!(st.is_success(), "session {st}");
    let st = client
        .post(format!("{base}/v3/workspaces/{ws}/sessions/s1/messages"))
        .json(&json!({"messages": [
            {"peer_id": "alice", "content": "I drink secret-oat-milk every morning"},
            {"peer_id": "bob", "content": "I am the tutor helping with math homework"}
        ]}))
        .send()
        .await
        .unwrap()
        .status();
    assert_eq!(st, 201, "messages");

    // Confirm session peer config survived message create.
    let cfg: Value = client
        .get(format!("{base}/v3/workspaces/{ws}/sessions/s1/peers/alice/config"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(cfg["observe_me"], false, "observe_me must not be clobbered: {cfg}");

    let bob_of_alice: Value = client
        .post(format!("{base}/v3/workspaces/{ws}/peers/bob/representation"))
        .json(&json!({"target": "alice", "session_id": "s1"}))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let text = bob_of_alice["representation"].as_str().unwrap_or("");
    assert!(
        !text.to_lowercase().contains("secret-oat-milk"),
        "alice with observe_me=false must not appear in bob's representation: {text}"
    );

    let alice_self: Value = client
        .post(format!("{base}/v3/workspaces/{ws}/peers/alice/representation"))
        .json(&json!({"session_id": "s1"}))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let text = alice_self["representation"].as_str().unwrap_or("");
    assert!(
        !text.to_lowercase().contains("secret-oat-milk"),
        "observe_me=false also skips self-observation: {text}"
    );

    // bob still appears in his own representation (observe_me true)
    let bob_self: Value = client
        .post(format!("{base}/v3/workspaces/{ws}/peers/bob/representation"))
        .json(&json!({"session_id": "s1"}))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let text = bob_self["representation"].as_str().unwrap_or("");
    assert!(
        text.to_lowercase().contains("homework") || text.to_lowercase().contains("tutor"),
        "bob observe_me=true should still be represented: {text}"
    );
}

#[tokio::test]
async fn pagination_is_one_indexed_with_size_default_50() {
    let (_dir, server) = boot(|_| {}).await;
    let base = &server.base;
    let client = http();
    let ws = "page-ws";
    client.post(format!("{base}/v3/workspaces")).json(&json!({"id": ws})).send().await.unwrap();
    client.post(format!("{base}/v3/workspaces/{ws}/peers")).json(&json!({"id": "alice"})).send().await.unwrap();
    client.post(format!("{base}/v3/workspaces/{ws}/sessions")).json(&json!({"id": "s1"})).send().await.unwrap();
    let mut messages = Vec::new();
    for i in 0..25 {
        messages.push(json!({"peer_id": "alice", "content": format!("message number {i} unique-{i}")}));
    }
    let st = client
        .post(format!("{base}/v3/workspaces/{ws}/sessions/s1/messages"))
        .json(&json!({"messages": messages}))
        .send()
        .await
        .unwrap()
        .status();
    assert_eq!(st, 201);

    let page: Value = client
        .post(format!("{base}/v3/workspaces/{ws}/sessions/s1/messages/list?page=2&size=10"))
        .json(&json!({}))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(page["total"], 25, "{page}");
    assert_eq!(page["page"], 2);
    assert_eq!(page["size"], 10);
    assert_eq!(page["pages"], 3);
    assert_eq!(page["items"].as_array().unwrap().len(), 10);

    let default_page: Value = client
        .post(format!("{base}/v3/workspaces/{ws}/sessions/s1/messages/list"))
        .json(&json!({}))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(default_page["page"], 1);
    assert_eq!(default_page["size"], 50);
    assert_eq!(default_page["pages"], 1);
    assert_eq!(default_page["items"].as_array().unwrap().len(), 25);

    let past: Value = client
        .post(format!("{base}/v3/workspaces/{ws}/sessions/s1/messages/list?page=9&size=10"))
        .json(&json!({}))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(past["total"], 25);
    assert_eq!(past["page"], 9);
    assert_eq!(past["items"].as_array().unwrap().len(), 0);
}

#[tokio::test]
async fn list_and_query_conclusions_use_filter_dsl_and_distance() {
    let (_dir, server) = boot(|_| {}).await;
    let base = &server.base;
    let client = http();
    let ws = "cfl-ws";
    client.post(format!("{base}/v3/workspaces")).json(&json!({"id": ws})).send().await.unwrap();
    let created: Value = client
        .post(format!("{base}/v3/workspaces/{ws}/conclusions"))
        .json(&json!({"conclusions": [
            {"content": "alice likes oat milk", "observer_id": "alice", "observed_id": "alice"},
            {"content": "bob likes espresso", "observer_id": "alice", "observed_id": "bob"},
            {"content": "alice mentioned a contract", "observer_id": "alice", "observed_id": "alice"}
        ]}))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(created.as_array().unwrap().len(), 3);

    let listed: Value = client
        .post(format!("{base}/v3/workspaces/{ws}/conclusions/list"))
        .json(&json!({"filters": {"observer_id": "alice", "observed_id": "alice"}}))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(listed["total"], 2, "{listed}");
    assert_eq!(listed["page"], 1);
    assert_eq!(listed["size"], 50);
    let contents: Vec<&str> = listed["items"].as_array().unwrap().iter().map(|c| c["content"].as_str().unwrap()).collect();
    // newest first
    assert_eq!(contents[0], "alice mentioned a contract");
    assert!(contents.iter().all(|c| c.contains("alice")), "{contents:?}");

    let level: Value = client
        .post(format!("{base}/v3/workspaces/{ws}/conclusions/list"))
        .json(&json!({"filters": {"observer_id": "alice", "level": "explicit"}}))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(level["total"], 3);

    let bad = client
        .post(format!("{base}/v3/workspaces/{ws}/conclusions/list"))
        .json(&json!({"filters": {"nope": "x"}}))
        .send()
        .await
        .unwrap();
    assert_eq!(bad.status(), 422);

    let hits: Value = client
        .post(format!("{base}/v3/workspaces/{ws}/conclusions/query"))
        .json(&json!({
            "query": "contract",
            "top_k": 10,
            "filters": {"observer_id": "alice", "observed_id": "alice"}
        }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert!(hits.as_array().unwrap().iter().any(|c| c["content"].as_str().unwrap().contains("contract")), "{hits}");

    let tight: Value = client
        .post(format!("{base}/v3/workspaces/{ws}/conclusions/query"))
        .json(&json!({
            "query": "contract",
            "top_k": 10,
            "distance": 0.0,
            "filters": {"observer": "alice", "observed": "alice"}
        }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    // distance 0 keeps only scores >= 1 (exact/substring boost)
    assert!(tight.as_array().unwrap().iter().all(|c| c["content"].as_str().unwrap().to_lowercase().contains("contract")), "{tight}");
}

#[tokio::test]
async fn webhooks_test_is_get_like_python() {
    let (_dir, server) = boot(|_| {}).await;
    let base = &server.base;
    let client = http();
    let ws = "wh-get";
    client.post(format!("{base}/v3/workspaces")).json(&json!({"id": ws})).send().await.unwrap();
    let get = client.get(format!("{base}/v3/workspaces/{ws}/webhooks/test")).send().await.unwrap();
    assert_eq!(get.status(), 200);
    let post = client.post(format!("{base}/v3/workspaces/{ws}/webhooks/test")).send().await.unwrap();
    assert_eq!(post.status(), 405, "Python exposes GET not POST");
}

#[tokio::test]
async fn pagination_size_out_of_range_is_422() {
    let (_dir, server) = boot(|_| {}).await;
    let base = &server.base;
    let client = http();
    let ws = "page-422";
    client.post(format!("{base}/v3/workspaces")).json(&json!({"id": ws})).send().await.unwrap();
    client.post(format!("{base}/v3/workspaces/{ws}/peers")).json(&json!({"id": "alice"})).send().await.unwrap();
    client.post(format!("{base}/v3/workspaces/{ws}/sessions")).json(&json!({"id": "s1"})).send().await.unwrap();

    for size in ["101", "0", "-1"] {
        let resp = client
            .post(format!("{base}/v3/workspaces/{ws}/sessions/s1/messages/list?size={size}"))
            .json(&json!({}))
            .send()
            .await
            .unwrap();
        assert_eq!(resp.status(), 422, "size={size} must 422 like fastapi-pagination");
        let v: Value = resp.json().await.unwrap();
        let detail = v["detail"].as_array().expect("FastAPI detail array");
        assert!(
            detail.iter().any(|e| e["loc"] == json!(["query", "size"])),
            "size={size} body: {v}"
        );
    }

    let ok = client
        .post(format!("{base}/v3/workspaces/{ws}/sessions/s1/messages/list?size=100"))
        .json(&json!({}))
        .send()
        .await
        .unwrap();
    assert_eq!(ok.status(), 200);
}

#[tokio::test]
async fn delayed_dream_respects_available_at() {
    use chrono::{Duration as ChronoDuration, Utc};
    use honcho_core::types::TaskType;
    use honcho_server::process_queue;

    let (_dir, server) = boot(|c| {
        c.auto_deriver = false;
    })
    .await;
    let base = &server.base;
    let client = http();
    let ws = "dream-delay";
    client.post(format!("{base}/v3/workspaces")).json(&json!({"id": ws})).send().await.unwrap();
    client.post(format!("{base}/v3/workspaces/{ws}/peers")).json(&json!({"id": "alice"})).send().await.unwrap();
    client.post(format!("{base}/v3/workspaces/{ws}/sessions")).json(&json!({"id": "s1"})).send().await.unwrap();
    client
        .post(format!("{base}/v3/workspaces/{ws}/sessions/s1/messages"))
        .json(&json!({"messages": [{"content": "I like oat milk because Priya said so.", "peer_id": "alice"}]}))
        .send()
        .await
        .unwrap();

    async fn set_card(client: &reqwest::Client, base: &str, ws: &str, item: &str) {
        let set = client
            .put(format!("{base}/v3/workspaces/{ws}/peers/alice/card"))
            .json(&json!({"peer_card": [item]}))
            .send()
            .await
            .unwrap();
        assert!(set.status().is_success());
    }
    async fn card_text(client: &reqwest::Client, base: &str, ws: &str) -> String {
        let got: Value = client
            .get(format!("{base}/v3/workspaces/{ws}/peers/alice/card"))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        got["peer_card"]
            .as_array()
            .cloned()
            .unwrap_or_default()
            .iter()
            .filter_map(|v| v.as_str())
            .collect::<Vec<_>>()
            .join(" | ")
    }

    let payload = json!({
        "task_type": "dream",
        "dream_type": "card_refresh",
        "observer": "alice",
        "observed": "alice",
        "session_name": "s1",
        "rebuild": true,
        "trigger_reason": "manual",
        "delay_reason": "immediate",
    });

    set_card(&client, base, ws, "MANUAL_PAST").await;
    server
        .state
        .store
        .enqueue_available(
            ws,
            Some("s1"),
            Some("alice"),
            Some("alice"),
            TaskType::Dream,
            Some(&payload),
            Some(Utc::now() - ChronoDuration::seconds(30)),
        )
        .unwrap();
    process_queue(&server.state).unwrap();
    let joined = card_text(&client, base, ws).await;
    assert!(
        !joined.contains("MANUAL_PAST"),
        "past available_at must run immediately: {joined}"
    );

    set_card(&client, base, ws, "MANUAL_FUTURE").await;
    server
        .state
        .store
        .enqueue_available(
            ws,
            Some("s1"),
            Some("alice"),
            Some("alice"),
            TaskType::Dream,
            Some(&payload),
            Some(Utc::now() + ChronoDuration::seconds(1)),
        )
        .unwrap();
    process_queue(&server.state).unwrap();
    let joined = card_text(&client, base, ws).await;
    assert!(
        joined.contains("MANUAL_FUTURE"),
        "future available_at must not run yet: {joined}"
    );
    tokio::time::sleep(Duration::from_millis(1100)).await;
    process_queue(&server.state).unwrap();
    let joined = card_text(&client, base, ws).await;
    assert!(
        !joined.contains("MANUAL_FUTURE"),
        "due available_at must run after delay: {joined}"
    );

    // HTTP schedule_dream is still immediate
    set_card(&client, base, ws, "MANUAL_HTTP").await;
    let st = client
        .post(format!("{base}/v3/workspaces/{ws}/schedule_dream"))
        .json(&json!({"observer": "alice", "dream_type": "card_refresh", "rebuild": true}))
        .send()
        .await
        .unwrap()
        .status();
    assert_eq!(st, 204);
    process_queue(&server.state).unwrap();
    let joined = card_text(&client, base, ws).await;
    assert!(
        !joined.contains("MANUAL_HTTP"),
        "immediate schedule_dream must run: {joined}"
    );
}

#[tokio::test]
async fn scope_join_makes_prior_messages_searchable() {
    let (_dir, server) = boot(|_| {}).await;
    let base = &server.base;
    let client = http();
    let ws = "scope-bf";
    client.post(format!("{base}/v3/workspaces")).json(&json!({"id": ws})).send().await.unwrap();
    client.post(format!("{base}/v3/workspaces/{ws}/peers")).json(&json!({"id": "alice"})).send().await.unwrap();
    client.post(format!("{base}/v3/workspaces/{ws}/sessions")).json(&json!({"id": "s1"})).send().await.unwrap();
    client
        .post(format!("{base}/v3/workspaces/{ws}/sessions/s1/messages"))
        .json(&json!({"messages": [{"content": "unique-prior-oat-milk-token", "peer_id": "alice"}]}))
        .send()
        .await
        .unwrap();
    client
        .post(format!("{base}/v3/workspaces/{ws}/scopes"))
        .json(&json!({"id": "team"}))
        .send()
        .await
        .unwrap();

    let before: Value = client
        .post(format!("{base}/v3/workspaces/{ws}/search"))
        .json(&json!({"query": "unique-prior-oat-milk-token", "scope": "team"}))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let before_len = before.as_array().map(|a| a.len()).unwrap_or(usize::MAX);
    assert_eq!(before_len, 0, "empty membership: {before}");

    let add = client
        .post(format!("{base}/v3/workspaces/{ws}/scopes/team/sessions"))
        .json(&json!({"session_ids": ["s1"]}))
        .send()
        .await
        .unwrap();
    assert_eq!(add.status(), 204);

    let after: Value = client
        .post(format!("{base}/v3/workspaces/{ws}/search"))
        .json(&json!({"query": "unique-prior-oat-milk-token", "scope": "team"}))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let hay = after.to_string();
    assert!(
        hay.contains("unique-prior-oat-milk-token"),
        "join table must expose prior messages: {after}"
    );

    let status: Value = client
        .get(format!("{base}/v3/workspaces/{ws}/scopes/team/status"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(status["backfill_status"]["s1"]["state"], "completed", "{status}");
    let copied = status["backfill_status"]["s1"]["docs_copied"].as_i64().unwrap_or(-1);
    assert!(copied > 0, "scope backfill must copy conclusions, not docs_copied:0: {status}");

    let scoped: Value = client
        .post(format!("{base}/v3/workspaces/{ws}/conclusions/query"))
        .json(&json!({
            "query": "unique-prior-oat-milk-token",
            "filters": {"observer_id": "scope.team", "observed_id": "alice"}
        }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let hay = scoped.to_string();
    assert!(
        hay.contains("unique-prior-oat-milk-token"),
        "scope collection must see copied conclusions: {scoped}"
    );

    let rm = client
        .delete(format!("{base}/v3/workspaces/{ws}/scopes/team/sessions/s1"))
        .send()
        .await
        .unwrap();
    assert_eq!(rm.status(), 204);
    let status: Value = client
        .get(format!("{base}/v3/workspaces/{ws}/scopes/team/status"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert!(
        status["backfill_status"].get("s1").is_none(),
        "remove clears backfill status: {status}"
    );

    let after_rm: Value = client
        .post(format!("{base}/v3/workspaces/{ws}/conclusions/query"))
        .json(&json!({
            "query": "unique-prior-oat-milk-token",
            "filters": {"observer_id": "scope.team", "observed_id": "alice"}
        }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert!(
        !after_rm.to_string().contains("unique-prior-oat-milk-token"),
        "remove must drop copied scope conclusions: {after_rm}"
    );
}

#[tokio::test]
async fn observe_me_false_does_not_leak_into_peer_chat() {
    let (_dir, server) = boot(|_| {}).await;
    let base = &server.base;
    let client = http();
    let ws = "obs-chat";
    client.post(format!("{base}/v3/workspaces")).json(&json!({"id": ws})).send().await.unwrap();
    client.post(format!("{base}/v3/workspaces/{ws}/peers")).json(&json!({"id": "alice"})).send().await.unwrap();
    client.post(format!("{base}/v3/workspaces/{ws}/peers")).json(&json!({"id": "bob"})).send().await.unwrap();
    let st = client
        .post(format!("{base}/v3/workspaces/{ws}/sessions"))
        .json(&json!({
            "id": "s1",
            "peers": {
                "alice": {"observe_me": false, "observe_others": false},
                "bob": {"observe_me": true, "observe_others": true}
            }
        }))
        .send()
        .await
        .unwrap()
        .status();
    assert!(st.is_success(), "session {st}");
    let st = client
        .post(format!("{base}/v3/workspaces/{ws}/sessions/s1/messages"))
        .json(&json!({"messages": [
            {"peer_id": "alice", "content": "I drink secret-oat-milk every morning"},
            {"peer_id": "bob", "content": "I am the tutor helping with math homework"}
        ]}))
        .send()
        .await
        .unwrap()
        .status();
    assert_eq!(st, 201, "messages");

    let bob_chat: Value = client
        .post(format!("{base}/v3/workspaces/{ws}/peers/bob/chat"))
        .json(&json!({"query": "What milk does anyone drink?", "session_id": "s1"}))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let text = bob_chat["content"].as_str().unwrap_or("").to_lowercase();
    assert!(
        !text.contains("secret-oat-milk"),
        "alice observe_me=false must not leak into bob's chat: {bob_chat}"
    );
    assert!(
        text.contains("homework") || text.contains("tutor") || text.contains("bob"),
        "bob should still see his own context: {bob_chat}"
    );

    let alice_chat: Value = client
        .post(format!("{base}/v3/workspaces/{ws}/peers/alice/chat"))
        .json(&json!({"query": "What milk do I drink?", "session_id": "s1"}))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let text = alice_chat["content"].as_str().unwrap_or("").to_lowercase();
    assert!(
        text.contains("secret-oat-milk"),
        "alice's own chat may still include her messages: {alice_chat}"
    );
}

#[tokio::test]
async fn min_hours_between_dreams_gate_and_tiny_threshold() {
    use honcho_server::process_queue;

    // Tiny document threshold (1) so a single message is enough; min-hours=8 blocks a second auto-dream.
    let (_dir, server) = boot(|c| {
        c.auto_deriver = false;
        c.dream_document_threshold = 1;
        c.dream_idle_timeout_minutes = 0;
        c.dream_min_hours_between_dreams = 8;
    })
    .await;
    let base = &server.base;
    let client = http();
    let ws = "dream-hours";
    client.post(format!("{base}/v3/workspaces")).json(&json!({"id": ws})).send().await.unwrap();
    client.post(format!("{base}/v3/workspaces/{ws}/peers")).json(&json!({"id": "alice"})).send().await.unwrap();
    client.post(format!("{base}/v3/workspaces/{ws}/sessions")).json(&json!({"id": "s1"})).send().await.unwrap();
    client
        .post(format!("{base}/v3/workspaces/{ws}/sessions/s1/messages"))
        .json(&json!({"messages": [{"content": "I like oat milk because Priya said so.", "peer_id": "alice"}]}))
        .send()
        .await
        .unwrap();

    process_queue(&server.state).unwrap();
    // idle timeout 0 → dream is due; drain it
    process_queue(&server.state).unwrap();
    assert!(
        !server
            .state
            .store
            .has_unfinished_task(ws, "dream", Some("alice"), Some("alice"))
            .unwrap(),
        "first auto-dream should have completed"
    );
    let meta = server
        .state
        .store
        .get_dream_meta(ws, "alice", "alice")
        .unwrap();
    assert!(meta.is_some(), "last_dream_at must be recorded");

    client
        .post(format!("{base}/v3/workspaces/{ws}/sessions/s1/messages"))
        .json(&json!({"messages": [{"content": "I also like extra-secret-latte now.", "peer_id": "alice"}]}))
        .send()
        .await
        .unwrap();
    process_queue(&server.state).unwrap();
    process_queue(&server.state).unwrap();
    assert!(
        !server
            .state
            .store
            .has_unfinished_task(ws, "dream", Some("alice"), Some("alice"))
            .unwrap(),
        "MIN_HOURS_BETWEEN_DREAMS must skip a second auto-dream"
    );

    // Backdate last_dream_at past the gate; a new representation should enqueue.
    server
        .state
        .store
        .set_dream_meta(
            ws,
            "alice",
            "alice",
            "2020-01-01T00:00:00.000000Z",
            0,
        )
        .unwrap();
    client
        .post(format!("{base}/v3/workspaces/{ws}/sessions/s1/messages"))
        .json(&json!({"messages": [{"content": "Another fact about Priya.", "peer_id": "alice"}]}))
        .send()
        .await
        .unwrap();
    process_queue(&server.state).unwrap();
    assert!(
        server
            .state
            .store
            .has_unfinished_task(ws, "dream", Some("alice"), Some("alice"))
            .unwrap()
            || {
                // idle=0 may have already run in the same process_queue extra pass if due;
                // either a pending dream or an updated last_dream_at after 2020 counts as gated-open.
                let ts = server
                    .state
                    .store
                    .get_dream_meta(ws, "alice", "alice")
                    .unwrap()
                    .map(|(t, _)| t)
                    .unwrap_or_default();
                ts.as_str() > "2020-01-01T00:00:00.000000Z"
            },
        "after min-hours elapse a new dream must be allowed"
    );
}

#[tokio::test]
async fn new_message_cancels_pending_idle_dream() {
    use honcho_server::process_queue;

    let (_dir, server) = boot(|c| {
        c.auto_deriver = false;
        c.dream_document_threshold = 1;
        c.dream_idle_timeout_minutes = 60;
        c.dream_min_hours_between_dreams = 0;
    })
    .await;
    let base = &server.base;
    let client = http();
    let ws = "dream-cancel";
    client.post(format!("{base}/v3/workspaces")).json(&json!({"id": ws})).send().await.unwrap();
    client.post(format!("{base}/v3/workspaces/{ws}/peers")).json(&json!({"id": "alice"})).send().await.unwrap();
    client.post(format!("{base}/v3/workspaces/{ws}/sessions")).json(&json!({"id": "s1"})).send().await.unwrap();
    client
        .post(format!("{base}/v3/workspaces/{ws}/sessions/s1/messages"))
        .json(&json!({"messages": [{"content": "I like oat milk because Priya said so.", "peer_id": "alice"}]}))
        .send()
        .await
        .unwrap();
    process_queue(&server.state).unwrap();
    assert!(
        server
            .state
            .store
            .has_unfinished_task(ws, "dream", Some("alice"), Some("alice"))
            .unwrap(),
        "idle dream must be pending after representation"
    );

    client
        .post(format!("{base}/v3/workspaces/{ws}/sessions/s1/messages"))
        .json(&json!({"messages": [{"content": "New activity from alice.", "peer_id": "alice"}]}))
        .send()
        .await
        .unwrap();
    assert!(
        !server
            .state
            .store
            .has_unfinished_task(ws, "dream", Some("alice"), Some("alice"))
            .unwrap(),
        "new message must cancel the pending idle dream before the next representation"
    );

    process_queue(&server.state).unwrap();
    assert!(
        server
            .state
            .store
            .has_unfinished_task(ws, "dream", Some("alice"), Some("alice"))
            .unwrap(),
        "representation after cancel should schedule a fresh idle dream"
    );
}


const OAT: &str = "I've been drinking oat milk in my coffee ever since Priya recommended it last month.";

async fn seed_oat_session(client: &reqwest::Client, base: &str, ws: &str) {
    client
        .post(format!("{base}/v3/workspaces"))
        .json(&json!({"id": ws}))
        .send()
        .await
        .unwrap();
    client
        .post(format!("{base}/v3/workspaces/{ws}/peers"))
        .json(&json!({"id": "alice"}))
        .send()
        .await
        .unwrap();
    client
        .post(format!("{base}/v3/workspaces/{ws}/sessions"))
        .json(&json!({"id": "s1"}))
        .send()
        .await
        .unwrap();
    let resp = client
        .post(format!("{base}/v3/workspaces/{ws}/sessions/s1/messages"))
        .json(&json!({"messages": [{"content": OAT, "peer_id": "alice"}]}))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 201, "add message");
    let msgs: Value = resp.json().await.unwrap();
    assert_eq!(msgs[0]["token_count"], 17, "{msgs}");
}

#[tokio::test]
async fn flush_off_small_message_leaves_representation_empty_and_queue_pending() {
    let (_dir, server) = boot(|c| {
        c.flush_enabled = false;
        c.auto_deriver = false;
    })
    .await;
    let client = http();
    let ws = "flush-off";
    seed_oat_session(&client, &server.base, ws).await;
    process_queue(&server.state).unwrap();

    let rep = server
        .state
        .store
        .get_representation(ws, "alice", "alice", None)
        .unwrap();
    assert!(
        rep.as_deref().unwrap_or("").trim().is_empty(),
        "flush off must not derive a 17-token unit: {rep:?}"
    );
    let q: Value = client
        .get(format!("{}/v3/workspaces/{ws}/queue/status", server.base))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert!(
        q["pending_work_units"].as_i64().unwrap() > 0,
        "ineligible work must stay pending: {q}"
    );
}

#[tokio::test]
async fn flush_on_fills_representation_via_local_deriver() {
    let (_dir, server) = boot(|_| {}).await;
    let client = http();
    let ws = "flush-on";
    seed_oat_session(&client, &server.base, ws).await;

    let rep = server
        .state
        .store
        .get_representation(ws, "alice", "alice", None)
        .unwrap();
    let text = rep.expect("flush on + local deriver should write representation");
    assert!(
        text.to_lowercase().contains("alice") || text.to_lowercase().contains("oat"),
        "expected local deriver representation, got {text}"
    );
}

#[tokio::test]
async fn age_gate_backdated_created_at_makes_representation_claimable() {
    use chrono::{Duration as ChronoDuration, Utc};
    use honcho_core::types::format_timestamp;

    let (_dir, server) = boot(|c| {
        c.flush_enabled = false;
        c.auto_deriver = false;
        c.representation_batch_max_age_seconds = 1800;
    })
    .await;
    let client = http();
    let ws = "age-flush";
    seed_oat_session(&client, &server.base, ws).await;
    process_queue(&server.state).unwrap();
    assert!(
        server
            .state
            .store
            .get_representation(ws, "alice", "alice", None)
            .unwrap()
            .as_deref()
            .unwrap_or("")
            .trim()
            .is_empty(),
        "must still be gated before age flush"
    );

    let pending = server.state.store.pending_tasks(50).unwrap();
    let aged = format_timestamp(&(Utc::now() - ChronoDuration::seconds(2000)));
    let mut n = 0;
    for t in pending {
        if t.task_type == "representation" {
            server.state.store.set_queue_created_at(t.id, &aged).unwrap();
            n += 1;
        }
    }
    assert!(n > 0, "expected a pending representation task to backdate");
    process_queue(&server.state).unwrap();

    let rep = server
        .state
        .store
        .get_representation(ws, "alice", "alice", None)
        .unwrap();
    let text = rep.expect("age gate should claim and fill representation");
    assert!(
        !text.trim().is_empty(),
        "age-flushed representation should be non-empty"
    );
}

#[tokio::test]
async fn query_conclusions_cosine_ranking_and_distance_filter() {
    let (_dir, server) = boot(|c| {
        c.test_query_embedding = Some(vec![1.0, 0.0, 0.0]);
    })
    .await;
    let client = http();
    let base = &server.base;
    let ws = "cos-q";
    client
        .post(format!("{base}/v3/workspaces"))
        .json(&json!({"id": ws}))
        .send()
        .await
        .unwrap();
    let created: Value = client
        .post(format!("{base}/v3/workspaces/{ws}/conclusions"))
        .json(&json!({"conclusions": [
            {"content": "unrelated zebra", "observer_id": "alice", "observed_id": "alice"},
            {"content": "unrelated yak", "observer_id": "alice", "observed_id": "alice"}
        ]}))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let near_id = created[0]["id"].as_str().unwrap().to_string();
    let far_id = created[1]["id"].as_str().unwrap().to_string();
    server
        .state
        .store
        .upsert_conclusion_embedding(&near_id, &[1.0, 0.0, 0.0])
        .unwrap();
    server
        .state
        .store
        .upsert_conclusion_embedding(&far_id, &[0.0, 1.0, 0.0])
        .unwrap();

    let ranked: Value = client
        .post(format!("{base}/v3/workspaces/{ws}/conclusions/query"))
        .json(&json!({
            "query": "zzzz",
            "top_k": 10,
            "filters": {"observer": "alice", "observed": "alice"}
        }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let ids: Vec<&str> = ranked
        .as_array()
        .unwrap()
        .iter()
        .map(|c| c["id"].as_str().unwrap())
        .collect();
    assert_eq!(ids[0], near_id, "cosine-near must rank first: {ranked}");

    let tight: Value = client
        .post(format!("{base}/v3/workspaces/{ws}/conclusions/query"))
        .json(&json!({
            "query": "zzzz",
            "top_k": 10,
            "distance": 0.1,
            "filters": {"observer": "alice", "observed": "alice"}
        }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let tight_ids: Vec<&str> = tight
        .as_array()
        .unwrap()
        .iter()
        .map(|c| c["id"].as_str().unwrap())
        .collect();
    assert_eq!(tight_ids, vec![near_id.as_str()], "distance 0.1 must drop far vector: {tight}");
}
