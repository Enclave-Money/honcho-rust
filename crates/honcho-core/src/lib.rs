//! Shared types, storage, and deriver for the Honcho Rust rewrite.

pub mod deriver;
pub mod error;
pub mod filter;
pub mod postgres;
pub mod search;
pub mod storage;
pub mod types;

pub use deriver::{Deriver, LocalDeriver};
pub use error::{HonchoError, Result};
pub use filter::{apply_conclusions, apply_messages, apply_peers, apply_sessions, apply_workspaces};
pub use postgres::PostgresStore;
pub use search::{
    bm25_rank_indices, bm25_scores, cosine_similarity, escape_ilike_pattern, has_fts_special_chars,
    rank_documents_hybrid, reciprocal_rank_fusion, sanitize_fts5_match, tokenize, BM25_B, BM25_K1,
    ILIKE_ESCAPE_CHAR, RRF_K,
};
pub use storage::{SqliteStore, Storage};
pub use types::*;

use std::sync::Arc;

/// True when `url` should be handled by the Postgres backend.
pub fn is_postgres_url(url: &str) -> bool {
    let u = url.trim().to_lowercase();
    u.starts_with("postgres://")
        || u.starts_with("postgresql://")
        || u.starts_with("postgresql+")
}

/// Convert SQLAlchemy-style URIs (`postgresql+psycopg://`) to a sqlx URL.
pub fn normalize_postgres_url(url: &str) -> String {
    let url = url.trim();
    if let Some(rest) = url.strip_prefix("postgresql+") {
        if let Some((_, rest)) = rest.split_once("://") {
            return format!("postgresql://{rest}");
        }
    }
    if let Some(rest) = url.strip_prefix("postgres+") {
        if let Some((_, rest)) = rest.split_once("://") {
            return format!("postgres://{rest}");
        }
    }
    url.to_string()
}

/// Open SQLite (default) or Postgres based on the connection URI / path.
pub fn open_store(url: &str) -> Result<Arc<dyn Storage>> {
    if is_postgres_url(url) {
        let pg = PostgresStore::connect(&normalize_postgres_url(url))?;
        return Ok(Arc::new(pg));
    }
    let path = url
        .strip_prefix("sqlite://")
        .or_else(|| url.strip_prefix("sqlite:"))
        .unwrap_or(url);
    if path.is_empty() || path == ":memory:" {
        Ok(Arc::new(SqliteStore::memory()?))
    } else {
        Ok(Arc::new(SqliteStore::open_path(path)?))
    }
}

#[cfg(test)]
mod url_tests {
    use super::*;

    #[test]
    fn postgres_url_detect() {
        assert!(is_postgres_url("postgres://x"));
        assert!(is_postgres_url("postgresql://x"));
        assert!(is_postgres_url("postgresql+psycopg://u:p@h/db"));
        assert!(!is_postgres_url("honcho.db"));
        assert!(!is_postgres_url("sqlite://honcho.db"));
        assert_eq!(
            normalize_postgres_url("postgresql+psycopg://u:p@h/db"),
            "postgresql://u:p@h/db"
        );
    }
}
