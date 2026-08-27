//! Live Postgres smoke. Skipped unless HONCHO_TEST_POSTGRES is set.
//!
//! Default URL: postgresql://postgres:postgres@127.0.0.1:15432/honcho_rust_smoke
//! (pgvector container used by the Python compare). Does not touch the Python `honcho` DB.
//!
//!   HONCHO_TEST_POSTGRES=1 cargo test -p honcho-core postgres_smoke -- --nocapture

use honcho_core::types::*;
use honcho_core::{is_postgres_url, open_store};

fn enabled() -> bool {
    matches!(
        std::env::var("HONCHO_TEST_POSTGRES")
            .unwrap_or_default()
            .to_lowercase()
            .as_str(),
        "1" | "true" | "yes" | "on"
    )
}

fn smoke_url() -> String {
    std::env::var("HONCHO_TEST_POSTGRES_URL").unwrap_or_else(|_| {
        "postgresql://postgres:postgres@127.0.0.1:15432/honcho_rust_smoke".into()
    })
}

fn admin_url() -> String {
    std::env::var("HONCHO_TEST_POSTGRES_ADMIN").unwrap_or_else(|_| {
        "postgresql://postgres:postgres@127.0.0.1:15432/postgres?sslmode=disable".into()
    })
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn postgres_smoke() {
    if !enabled() {
        eprintln!(
            "skip postgres_smoke: set HONCHO_TEST_POSTGRES=1 \
             (optional HONCHO_TEST_POSTGRES_URL, default 127.0.0.1:15432 / honcho_rust_smoke)"
        );
        return;
    }
    let url = smoke_url();
    assert!(is_postgres_url(&url), "expected postgres url, got {url}");

    if let Err(e) = ensure_database("honcho_rust_smoke").await {
        eprintln!("skip postgres_smoke: cannot create database ({e})");
        return;
    }

    let store = match open_store(&url) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("skip postgres_smoke: connect failed ({e})");
            return;
        }
    };

    let ws = format!("pg-{}", chrono::Utc::now().timestamp_millis());
    store
        .get_or_create_workspace(WorkspaceCreate {
            id: ws.clone(),
            metadata: None,
            configuration: None,
        })
        .expect("workspace");
    store
        .get_or_create_peer(
            &ws,
            PeerCreate {
                id: "alice".into(),
                metadata: None,
                configuration: None,
            },
        )
        .expect("peer");
    store
        .get_or_create_session(
            &ws,
            SessionCreate {
                id: "s1".into(),
                metadata: None,
                configuration: None,
                peers: None,
                scopes: None,
            },
        )
        .expect("session");
    let msgs = store
        .add_messages(
            &ws,
            "s1",
            vec![MessageCreate {
                content: "Priya recommended oat milk for the postgres smoke test.".into(),
                peer_id: "alice".into(),
                metadata: None,
                configuration: None,
                created_at: None,
            }],
        )
        .expect("message");
    assert_eq!(msgs.len(), 1);
    let hits = store
        .search_messages(&ws, "Priya", None, None, 10, None, None)
        .expect("search");
    assert!(
        hits.iter().any(|m| m.content.contains("Priya")),
        "postgres search should hit the inserted message"
    );
}

async fn ensure_database(name: &str) -> Result<(), String> {
    use sqlx::postgres::PgPoolOptions;
    let pool = PgPoolOptions::new()
        .max_connections(1)
        .connect(&admin_url())
        .await
        .map_err(|e| e.to_string())?;
    let exists: bool =
        sqlx::query_scalar("SELECT EXISTS(SELECT 1 FROM pg_database WHERE datname = $1)")
            .bind(name)
            .fetch_one(&pool)
            .await
            .map_err(|e| e.to_string())?;
    if !exists {
        sqlx::query(&format!("CREATE DATABASE {name}"))
            .execute(&pool)
            .await
            .map_err(|e| e.to_string())?;
    }
    Ok(())
}
