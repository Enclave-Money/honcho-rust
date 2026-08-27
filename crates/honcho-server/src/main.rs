use honcho_server::{app, process_queue, AppState, ServerConfig};

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info")),
        )
        .init();

    let cfg = ServerConfig::from_env();
    let host = std::env::var("HONCHO_HOST").unwrap_or_else(|_| "0.0.0.0".into());
    let port = std::env::var("HONCHO_PORT").unwrap_or_else(|_| "8000".into());
    let addr = format!("{host}:{port}");

    let state = AppState::new(cfg)?;
    if !state.inline_deriver {
        let worker_state = state.clone();
        tokio::spawn(async move {
            loop {
                tokio::time::sleep(std::time::Duration::from_millis(250)).await;
                let s = worker_state.clone();
                let _ = tokio::task::spawn_blocking(move || {
                    if let Err(e) = process_queue(&s) {
                        tracing::warn!(error = %e, "deriver tick failed");
                    }
                })
                .await;
            }
        });
    }

    let listener = tokio::net::TcpListener::bind(&addr).await?;
    tracing::info!("honcho-server listening on http://{addr}");
    axum::serve(listener, app(state)).await?;
    Ok(())
}
