//! User-style smoke of the public SDK against a running honcho-server.
//!
//!   cargo run -p honcho --example sensible -- http://127.0.0.1:18080
//!   cargo run -p honcho --example sensible -- --query-only http://127.0.0.1:18080

use honcho::Honcho;
use std::env;

#[tokio::main]
async fn main() -> honcho::Result<()> {
    let mut query_only = false;
    let mut url = env::var("HONCHO_URL").unwrap_or_else(|_| "http://127.0.0.1:18080".into());
    for arg in env::args().skip(1) {
        if arg == "--query-only" {
            query_only = true;
        } else if !arg.starts_with('-') {
            url = arg;
        }
    }

    let honcho = Honcho::new("sensible-app").base_url(&url);
    let user = honcho.peer("sumer");
    let agent = honcho.peer("honcho");
    let session = honcho.session("monday");

    println!("=== SDK against {url} (workspace=sensible-app, query_only={query_only}) ===");

    if !query_only {
        honcho.ensure_workspace().await?;
        user.ensure().await?;
        agent.ensure().await?;
        session.ensure().await?;

        let created = session
            .add_messages([
                user.message("I only drink oat milk. Don't offer dairy."),
                agent.message("Got it. Oat milk only."),
                user.message("I have a 4pm with Priya about the Honcho Rust port."),
                agent.message("I'll remember Priya at 4."),
            ])
            .await?;
        println!("\n--- add_messages ---");
        for m in &created {
            println!("[{}] {}: {}", m.id, m.peer_id, m.content);
        }
    }

    // Give the background deriver a moment; chat still synthesizes from messages.
    for i in 0..40 {
        let q = honcho.queue_status().await?;
        if q.pending_work_units == 0 && q.in_progress_work_units == 0 {
            if i > 0 {
                println!("\n(queue drained after {} polls)", i);
            }
            break;
        }
        tokio::time::sleep(std::time::Duration::from_millis(100)).await;
    }

    println!("\n--- chat: What milk does the user drink? ---");
    let milk = user.chat("What milk does the user drink?").await?;
    println!("{milk}");

    println!("\n--- chat: What meetings does the user have? ---");
    let meetings = user.chat("What meetings does the user have?").await?;
    println!("{meetings}");

    println!("\n--- search: Priya ---");
    let priya = session.search("Priya", Some(10)).await?;
    for m in &priya {
        println!("id={} peer={} content={}", m.id, m.peer_id, m.content);
    }
    if priya.is_empty() {
        println!("(no hits)");
    }

    println!("\n--- search: dairy ---");
    let dairy = session.search("dairy", Some(10)).await?;
    for m in &dairy {
        println!("id={} peer={} content={}", m.id, m.peer_id, m.content);
    }
    if dairy.is_empty() {
        println!("(no hits)");
    }

    println!("\n--- representation ---");
    let rep = user.representation().await?;
    println!("{rep}");

    println!("\n--- context(summary=true, tokens=2000) ---");
    let ctx = session.context(true, 2000).await?;
    println!("session id: {}", ctx.id);
    println!("messages: {}", ctx.messages.len());
    for m in &ctx.messages {
        println!("  [{}] {}: {}", m.id, m.peer_id, m.content);
    }
    match &ctx.summary {
        Some(s) => println!("summary: {}", s.content),
        None => println!("summary: (none)"),
    }

    println!("\n--- queue_status ---");
    let qs = honcho.queue_status().await?;
    println!(
        "total={} completed={} in_progress={} pending={}",
        qs.total_work_units,
        qs.completed_work_units,
        qs.in_progress_work_units,
        qs.pending_work_units
    );

    Ok(())
}
