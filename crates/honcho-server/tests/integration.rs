//! Boots the real HTTP server on an ephemeral port + temp sqlite and
//! exercises the documented homework flow through the Rust SDK.

use honcho::{Honcho, QueueStatus};
use honcho_server::spawn_test_server;

#[tokio::test]
async fn homework_session_flow() {
    let dir = tempfile::tempdir().expect("tempdir");
    let db = dir.path().join("honcho.db");
    let (base, _handle) = spawn_test_server(db.to_str().unwrap())
        .await
        .expect("spawn server");

    let honcho = Honcho::new("my-app-testing").base_url(&base);
    let alice = honcho.peer("alice");
    let tutor = honcho.peer("tutor");
    let session = honcho.session("session-1");

    let created = session
        .add_messages([
            alice.message("Hey there — can you help me with my math homework?"),
            tutor.message("Absolutely. Send me your first problem!"),
        ])
        .await
        .expect("add messages");
    assert_eq!(created.len(), 2);

    wait_for_queue(&honcho).await;

    let answer = alice
        .chat("What is the user working on?")
        .await
        .expect("chat");
    assert!(!answer.trim().is_empty(), "chat returned empty");
    let lower = answer.to_lowercase();
    assert!(
        lower.contains("homework") || lower.contains("math"),
        "chat not grounded in convo: {answer}"
    );

    let ctx = session.context(true, 10_000).await.expect("context");
    assert!(
        ctx.messages.iter().any(|m| m.content.contains("math homework")),
        "context missing alice's message: {:?}",
        ctx.messages.iter().map(|m| &m.content).collect::<Vec<_>>()
    );
    assert!(
        ctx.messages
            .iter()
            .any(|m| m.content.contains("first problem")),
        "context missing tutor's message"
    );
    let summary = ctx.summary.expect("summary=true should include a summary");
    assert!(!summary.content.trim().is_empty(), "empty summary");

    let hits = session.search("homework", Some(10)).await.expect("search");
    assert!(
        hits.iter().any(|m| m.content.to_lowercase().contains("homework")),
        "search missed homework message: {hits:?}"
    );

    let ws_hits = honcho.search("homework", Some(10)).await.expect("ws search");
    assert!(
        ws_hits.iter().any(|m| m.content.to_lowercase().contains("homework")),
        "workspace search missed homework"
    );

    let peer_hits = alice.search("homework", Some(10)).await.expect("peer search");
    assert!(
        peer_hits
            .iter()
            .any(|m| m.content.to_lowercase().contains("homework")),
        "peer search missed homework"
    );

    let rep = alice.representation().await.expect("representation");
    assert!(!rep.trim().is_empty(), "empty representation");
}

async fn wait_for_queue(honcho: &Honcho) {
    for _ in 0..40 {
        let status: QueueStatus = honcho.queue_status().await.expect("queue");
        if status.pending_work_units == 0 && status.in_progress_work_units == 0 {
            return;
        }
        tokio::time::sleep(std::time::Duration::from_millis(50)).await;
    }
    let status = honcho.queue_status().await.expect("queue final");
    panic!(
        "deriver did not drain: pending={} in_progress={}",
        status.pending_work_units, status.in_progress_work_units
    );
}

#[tokio::test]
async fn health_endpoint() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("h.db");
    let (base, _handle) = spawn_test_server(db.to_str().unwrap()).await.unwrap();
    let resp = reqwest::get(format!("{base}/health")).await.unwrap();
    assert_eq!(resp.status(), 200);
    let v: serde_json::Value = resp.json().await.unwrap();
    assert_eq!(v["status"], "ok");
}
