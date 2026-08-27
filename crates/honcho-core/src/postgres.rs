//! Optional Postgres backend (sqlx). SQLite remains the default for tests.

use std::collections::{HashMap, HashSet};
use std::sync::mpsc;
use std::thread;

use chrono::{DateTime, Utc};
use serde_json::{json, Value};
use sqlx::postgres::{PgPool, PgPoolOptions, PgRow};
use sqlx::{QueryBuilder, Row};
use tokio::runtime::Handle;

use crate::error::{HonchoError, Result};
use crate::storage::{json_default, order_sql, parse_dt, parse_json, Storage};
use crate::types::*;

pub struct PostgresStore {
    pool: PgPool,
    handle: Handle,
    has_pgvector: bool,
}

impl PostgresStore {
    /// Connect and migrate. Safe to call from inside an existing tokio runtime.
    pub fn connect(url: &str) -> Result<Self> {
        let mut url = url.to_string();
        if !url.contains("sslmode=") {
            if url.contains('?') {
                url.push_str("&sslmode=disable");
            } else {
                url.push_str("?sslmode=disable");
            }
        }
        let (tx, rx) = mpsc::channel();
        thread::Builder::new()
            .name("honcho-pg-rt".into())
            .spawn(move || {
                let rt = match tokio::runtime::Builder::new_multi_thread()
                    .worker_threads(2)
                    .enable_all()
                    .thread_name("honcho-pg")
                    .build()
                {
                    Ok(rt) => rt,
                    Err(e) => {
                        let _ = tx.send(Err(HonchoError::Storage(e.to_string())));
                        return;
                    }
                };
                let handle = rt.handle().clone();
                match rt.block_on(connect_pool(&url)) {
                    Ok((pool, has_pgvector)) => {
                        let _ = tx.send(Ok((pool, handle, has_pgvector)));
                        rt.block_on(std::future::pending::<()>());
                    }
                    Err(e) => {
                        let _ = tx.send(Err(e.into()));
                    }
                }
            })
            .map_err(|e| HonchoError::Storage(e.to_string()))?;
        let (pool, handle, has_pgvector) =
            rx.recv().map_err(|e| HonchoError::Storage(e.to_string()))??;
        Ok(Self {
            pool,
            handle,
            has_pgvector,
        })
    }

    pub fn has_pgvector(&self) -> bool {
        self.has_pgvector
    }

    fn block<T, F>(&self, fut: F) -> Result<T>
    where
        F: std::future::Future<Output = Result<T>> + Send,
        T: Send,
    {
        let handle = self.handle.clone();
        match tokio::runtime::Handle::try_current() {
            Ok(current)
                if current.runtime_flavor() == tokio::runtime::RuntimeFlavor::MultiThread =>
            {
                tokio::task::block_in_place(|| handle.block_on(fut))
            }
            _ => std::thread::scope(|s| {
                s.spawn(|| handle.block_on(fut)).join().unwrap_or_else(|_| {
                    Err(HonchoError::Storage("postgres worker panicked".into()))
                })
            }),
        }
    }
}

async fn connect_pool(url: &str) -> Result<(PgPool, bool)> {
    let pool = PgPoolOptions::new()
        .max_connections(8)
        .connect(url)
        .await?;
    migrate(&pool).await?;
    let has = try_pgvector(&pool).await;
    Ok((pool, has))
}

async fn try_pgvector(pool: &PgPool) -> bool {
    if sqlx::query("CREATE EXTENSION IF NOT EXISTS vector")
        .execute(pool)
        .await
        .is_err()
    {
        return false;
    }
    let _ = sqlx::query(
        "ALTER TABLE message_embeddings ADD COLUMN IF NOT EXISTS embedding_vec vector",
    )
    .execute(pool)
    .await;
    let _ = sqlx::query(
        "ALTER TABLE conclusion_embeddings ADD COLUMN IF NOT EXISTS embedding_vec vector",
    )
    .execute(pool)
    .await;
    true
}

async fn migrate(pool: &PgPool) -> Result<()> {
    let stmts = [
        "CREATE TABLE IF NOT EXISTS workspaces (id TEXT PRIMARY KEY, metadata TEXT NOT NULL DEFAULT '{}', configuration TEXT NOT NULL DEFAULT '{}', created_at TEXT NOT NULL)",
        "CREATE TABLE IF NOT EXISTS peers (workspace_id TEXT NOT NULL, id TEXT NOT NULL, metadata TEXT NOT NULL DEFAULT '{}', configuration TEXT NOT NULL DEFAULT '{}', created_at TEXT NOT NULL, is_scope INTEGER NOT NULL DEFAULT 0, PRIMARY KEY (workspace_id, id))",
        "CREATE TABLE IF NOT EXISTS sessions (workspace_id TEXT NOT NULL, id TEXT NOT NULL, is_active INTEGER NOT NULL DEFAULT 1, metadata TEXT NOT NULL DEFAULT '{}', configuration TEXT NOT NULL DEFAULT '{}', created_at TEXT NOT NULL, pk TEXT, PRIMARY KEY (workspace_id, id))",
        "CREATE TABLE IF NOT EXISTS session_peers (workspace_id TEXT NOT NULL, session_id TEXT NOT NULL, peer_id TEXT NOT NULL, observe_me INTEGER, observe_others INTEGER, PRIMARY KEY (workspace_id, session_id, peer_id))",
        "CREATE TABLE IF NOT EXISTS messages (id TEXT PRIMARY KEY, workspace_id TEXT NOT NULL, session_id TEXT NOT NULL, peer_id TEXT NOT NULL, content TEXT NOT NULL, metadata TEXT NOT NULL DEFAULT '{}', created_at TEXT NOT NULL, token_count INTEGER NOT NULL)",
        "CREATE INDEX IF NOT EXISTS idx_messages_session ON messages(workspace_id, session_id, created_at)",
        "ALTER TABLE messages ADD COLUMN IF NOT EXISTS seq BIGSERIAL",
        "CREATE TABLE IF NOT EXISTS conclusions (id TEXT PRIMARY KEY, workspace_id TEXT NOT NULL, observer_id TEXT NOT NULL, observed_id TEXT NOT NULL, session_id TEXT, content TEXT NOT NULL, level TEXT NOT NULL DEFAULT 'explicit', created_at TEXT NOT NULL, times_derived INTEGER NOT NULL DEFAULT 1)",
        "CREATE INDEX IF NOT EXISTS idx_conclusions_obs ON conclusions(workspace_id, observer_id, observed_id)",
        "CREATE TABLE IF NOT EXISTS representations (workspace_id TEXT NOT NULL, observer_id TEXT NOT NULL, observed_id TEXT NOT NULL, session_id TEXT NOT NULL DEFAULT '', content TEXT NOT NULL, updated_at TEXT NOT NULL, PRIMARY KEY (workspace_id, observer_id, observed_id, session_id))",
        "CREATE TABLE IF NOT EXISTS peer_cards (workspace_id TEXT NOT NULL, observer_id TEXT NOT NULL, observed_id TEXT NOT NULL, items TEXT NOT NULL, updated_at TEXT, PRIMARY KEY (workspace_id, observer_id, observed_id))",
        "CREATE TABLE IF NOT EXISTS summaries (workspace_id TEXT NOT NULL, session_id TEXT NOT NULL, summary_type TEXT NOT NULL, content TEXT NOT NULL, message_id TEXT NOT NULL, created_at TEXT NOT NULL, token_count INTEGER NOT NULL, PRIMARY KEY (workspace_id, session_id, summary_type))",
        "CREATE TABLE IF NOT EXISTS queue (id BIGSERIAL PRIMARY KEY, workspace_id TEXT NOT NULL, session_id TEXT, observer_id TEXT, sender_id TEXT, task_type TEXT NOT NULL, status TEXT NOT NULL, created_at TEXT NOT NULL, completed_at TEXT, payload TEXT NOT NULL DEFAULT '{}', available_at TEXT)",
        "CREATE INDEX IF NOT EXISTS idx_queue_status ON queue(status, workspace_id)",
        "CREATE TABLE IF NOT EXISTS scopes (workspace_id TEXT NOT NULL, id TEXT NOT NULL, metadata TEXT NOT NULL DEFAULT '{}', created_at TEXT NOT NULL, PRIMARY KEY (workspace_id, id))",
        "CREATE TABLE IF NOT EXISTS scope_sessions (workspace_id TEXT NOT NULL, scope_id TEXT NOT NULL, session_id TEXT NOT NULL, created_at TEXT NOT NULL, PRIMARY KEY (workspace_id, scope_id, session_id))",
        "CREATE TABLE IF NOT EXISTS scope_backfill (workspace_id TEXT NOT NULL, scope_id TEXT NOT NULL, session_id TEXT NOT NULL, state TEXT NOT NULL, docs_copied INTEGER NOT NULL DEFAULT 0, updated_at TEXT NOT NULL, PRIMARY KEY (workspace_id, scope_id, session_id))",
        "CREATE TABLE IF NOT EXISTS dream_meta (workspace_id TEXT NOT NULL, observer_id TEXT NOT NULL, observed_id TEXT NOT NULL, last_dream_at TEXT NOT NULL, last_dream_document_count INTEGER NOT NULL DEFAULT 0, PRIMARY KEY (workspace_id, observer_id, observed_id))",
        "ALTER TABLE queue ADD COLUMN IF NOT EXISTS available_at TEXT",
        "ALTER TABLE conclusions ADD COLUMN IF NOT EXISTS times_derived INTEGER NOT NULL DEFAULT 1",
        "ALTER TABLE conclusions ADD COLUMN IF NOT EXISTS seq BIGSERIAL",
        "ALTER TABLE sessions ADD COLUMN IF NOT EXISTS pk TEXT",
        "CREATE TABLE IF NOT EXISTS webhooks (id TEXT PRIMARY KEY, workspace_id TEXT NOT NULL, url TEXT NOT NULL, created_at TEXT NOT NULL)",
        "CREATE TABLE IF NOT EXISTS message_embeddings (message_id TEXT PRIMARY KEY, embedding TEXT NOT NULL)",
        "CREATE TABLE IF NOT EXISTS conclusion_embeddings (conclusion_id TEXT PRIMARY KEY, embedding TEXT NOT NULL)",
    ];
    for sql in stmts {
        sqlx::query(sql).execute(pool).await?;
    }
    Ok(())
}

fn workspace_from(row: &PgRow) -> Result<Workspace> {
    Ok(Workspace {
        id: row.try_get(0)?,
        metadata: parse_json(&row.try_get::<String, _>(1)?),
        configuration: parse_json(&row.try_get::<String, _>(2)?),
        created_at: parse_dt(&row.try_get::<String, _>(3)?).unwrap_or_else(|_| Utc::now()),
    })
}

fn peer_from(row: &PgRow) -> Result<Peer> {
    Ok(Peer {
        workspace_id: row.try_get(0)?,
        id: row.try_get(1)?,
        metadata: parse_json(&row.try_get::<String, _>(2)?),
        configuration: parse_json(&row.try_get::<String, _>(3)?),
        created_at: parse_dt(&row.try_get::<String, _>(4)?).unwrap_or_else(|_| Utc::now()),
    })
}

fn session_from(row: &PgRow) -> Result<Session> {
    let is_active: i32 = row.try_get(2)?;
    Ok(Session {
        workspace_id: row.try_get(0)?,
        id: row.try_get(1)?,
        is_active: is_active != 0,
        metadata: parse_json(&row.try_get::<String, _>(3)?),
        configuration: parse_json(&row.try_get::<String, _>(4)?),
        created_at: parse_dt(&row.try_get::<String, _>(5)?).unwrap_or_else(|_| Utc::now()),
    })
}

fn pg_int(row: &PgRow, idx: usize) -> Result<i64> {
    if let Ok(v) = row.try_get::<i64, _>(idx) {
        return Ok(v);
    }
    Ok(i64::from(row.try_get::<i32, _>(idx)?))
}

fn message_from(row: &PgRow) -> Result<Message> {
    Ok(Message {
        id: row.try_get(0)?,
        workspace_id: row.try_get(1)?,
        session_id: row.try_get(2)?,
        peer_id: row.try_get(3)?,
        content: row.try_get(4)?,
        metadata: parse_json(&row.try_get::<String, _>(5)?),
        created_at: parse_dt(&row.try_get::<String, _>(6)?).unwrap_or_else(|_| Utc::now()),
        token_count: pg_int(row, 7)?,
    })
}

fn conclusion_from(row: &PgRow) -> Result<Conclusion> {
    Ok(Conclusion {
        id: row.try_get(0)?,
        workspace_id: row.try_get(1)?,
        observer_id: row.try_get(2)?,
        observed_id: row.try_get(3)?,
        session_id: row.try_get(4)?,
        content: row.try_get(5)?,
        level: row.try_get(6)?,
        created_at: parse_dt(&row.try_get::<String, _>(7)?).unwrap_or_else(|_| Utc::now()),
        times_derived: pg_int(row, 8).unwrap_or(1),
        metadata: json!({}),
    })
}

fn opt_i(b: Option<bool>) -> Option<i32> {
    b.map(|v| if v { 1 } else { 0 })
}

impl Storage for PostgresStore {
    fn get_or_create_workspace(&self, create: WorkspaceCreate) -> Result<Created<Workspace>> {
        self.block(async {
            if let Some(row) = sqlx::query(
                "SELECT id, metadata, configuration, created_at FROM workspaces WHERE id = $1",
            )
            .bind(&create.id)
            .fetch_optional(&self.pool)
            .await?
            {
                return Ok(Created::new(workspace_from(&row)?, false));
            }
            let created = now();
            sqlx::query(
                "INSERT INTO workspaces (id, metadata, configuration, created_at) VALUES ($1, $2, $3, $4)",
            )
            .bind(&create.id)
            .bind(json_default(create.metadata))
            .bind(json_default(create.configuration))
            .bind(format_timestamp(&created))
            .execute(&self.pool)
            .await?;
            let row = sqlx::query(
                "SELECT id, metadata, configuration, created_at FROM workspaces WHERE id = $1",
            )
            .bind(&create.id)
            .fetch_one(&self.pool)
            .await?;
            Ok(Created::new(workspace_from(&row)?, true))
        })
    }

    fn get_workspace(&self, id: &str) -> Result<Workspace> {
        self.block(async {
            let row = sqlx::query(
                "SELECT id, metadata, configuration, created_at FROM workspaces WHERE id = $1",
            )
            .bind(id)
            .fetch_optional(&self.pool)
            .await?
            .ok_or_else(|| HonchoError::not_found(format!("workspace {id}")))?;
            workspace_from(&row)
        })
    }

    fn list_workspaces(&self, filters: Option<&Value>, page: i64, size: i64, reverse: bool) -> Result<Page<Workspace>> {
        let order = order_sql(reverse);
        let filters = filters.cloned();
        self.block(async {
            let sql = format!("SELECT id, metadata, configuration, created_at FROM workspaces ORDER BY {order}");
            let rows = sqlx::query(&sql).fetch_all(&self.pool).await?;
            let items = rows.iter().map(workspace_from).collect::<Result<Vec<_>>>()?;
            let items = crate::filter::apply_workspaces(items, filters.as_ref())?;
            Ok(Page::from_vec(items, page, size))
        })
    }

    fn update_workspace(&self, id: &str, update: WorkspaceUpdate) -> Result<Workspace> {
        let current = self.get_workspace(id)?;
        let metadata = update.metadata.unwrap_or(current.metadata).to_string();
        let configuration = update.configuration.unwrap_or(current.configuration).to_string();
        self.block(async {
            sqlx::query("UPDATE workspaces SET metadata = $1, configuration = $2 WHERE id = $3")
                .bind(&metadata).bind(&configuration).bind(id).execute(&self.pool).await?;
            Ok(())
        })?;
        self.get_workspace(id)
    }

    fn delete_workspace(&self, id: &str) -> Result<()> {
        self.block(async {
            let exists: i64 = sqlx::query_scalar("SELECT COUNT(*) FROM workspaces WHERE id = $1")
                .bind(id).fetch_one(&self.pool).await?;
            if exists == 0 {
                return Err(HonchoError::not_found(format!("workspace {id}")));
            }
            let active: i64 = sqlx::query_scalar(
                "SELECT COUNT(*) FROM sessions WHERE workspace_id = $1 AND is_active = 1",
            ).bind(id).fetch_one(&self.pool).await?;
            if active > 0 {
                return Err(HonchoError::Conflict(format!(
                    "Cannot delete workspace '{id}': active session(s) remain. Delete all sessions first."
                )));
            }
            for sql in [
                "DELETE FROM messages WHERE workspace_id = $1",
                "DELETE FROM session_peers WHERE workspace_id = $1",
                "DELETE FROM conclusions WHERE workspace_id = $1",
                "DELETE FROM representations WHERE workspace_id = $1",
                "DELETE FROM peer_cards WHERE workspace_id = $1",
                "DELETE FROM summaries WHERE workspace_id = $1",
                "DELETE FROM queue WHERE workspace_id = $1",
                "DELETE FROM dream_meta WHERE workspace_id = $1",
                "DELETE FROM scope_sessions WHERE workspace_id = $1",
                "DELETE FROM scopes WHERE workspace_id = $1",
                "DELETE FROM webhooks WHERE workspace_id = $1",
                "DELETE FROM sessions WHERE workspace_id = $1",
                "DELETE FROM peers WHERE workspace_id = $1",
                "DELETE FROM workspaces WHERE id = $1",
            ] {
                sqlx::query(sql).bind(id).execute(&self.pool).await?;
            }
            Ok(())
        })
    }

    fn get_or_create_peer(&self, workspace_id: &str, create: PeerCreate) -> Result<Created<Peer>> {
        self.get_or_create_workspace(WorkspaceCreate { id: workspace_id.to_string(), metadata: None, configuration: None })?;
        self.block(async {
            if let Some(row) = sqlx::query(
                "SELECT workspace_id, id, metadata, configuration, created_at FROM peers WHERE workspace_id = $1 AND id = $2",
            ).bind(workspace_id).bind(&create.id).fetch_optional(&self.pool).await? {
                return Ok(Created::new(peer_from(&row)?, false));
            }
            let created = now();
            sqlx::query(
                "INSERT INTO peers (workspace_id, id, metadata, configuration, created_at, is_scope) VALUES ($1, $2, $3, $4, $5, 0)",
            )
            .bind(workspace_id).bind(&create.id)
            .bind(json_default(create.metadata)).bind(json_default(create.configuration))
            .bind(format_timestamp(&created)).execute(&self.pool).await?;
            let row = sqlx::query(
                "SELECT workspace_id, id, metadata, configuration, created_at FROM peers WHERE workspace_id = $1 AND id = $2",
            ).bind(workspace_id).bind(&create.id).fetch_one(&self.pool).await?;
            Ok(Created::new(peer_from(&row)?, true))
        })
    }

    fn get_peer(&self, workspace_id: &str, id: &str) -> Result<Peer> {
        self.block(async {
            let row = sqlx::query(
                "SELECT workspace_id, id, metadata, configuration, created_at FROM peers WHERE workspace_id = $1 AND id = $2",
            ).bind(workspace_id).bind(id).fetch_optional(&self.pool).await?
            .ok_or_else(|| HonchoError::not_found(format!("peer {id}")))?;
            peer_from(&row)
        })
    }

    fn list_peers(&self, workspace_id: &str, filters: Option<&Value>, kind: Option<&str>, page: i64, size: i64, reverse: bool) -> Result<Page<Peer>> {
        let kind_sql = match kind {
            Some("scope") => " AND COALESCE(is_scope, 0) = 1",
            Some("all") => "",
            _ => " AND COALESCE(is_scope, 0) = 0",
        };
        let order = order_sql(reverse);
        let filters = filters.cloned();
        self.block(async {
            let sql = format!("SELECT workspace_id, id, metadata, configuration, created_at FROM peers WHERE workspace_id = $1{kind_sql} ORDER BY {order}");
            let rows = sqlx::query(&sql).bind(workspace_id).fetch_all(&self.pool).await?;
            let items = rows.iter().map(peer_from).collect::<Result<Vec<_>>>()?;
            let items = crate::filter::apply_peers(items, filters.as_ref())?;
            Ok(Page::from_vec(items, page, size))
        })
    }

    fn update_peer(&self, workspace_id: &str, id: &str, update: PeerUpdate) -> Result<Peer> {
        let current = self.get_peer(workspace_id, id)?;
        let metadata = update.metadata.unwrap_or(current.metadata).to_string();
        let configuration = update.configuration.unwrap_or(current.configuration).to_string();
        self.block(async {
            sqlx::query("UPDATE peers SET metadata = $1, configuration = $2 WHERE workspace_id = $3 AND id = $4")
                .bind(&metadata).bind(&configuration).bind(workspace_id).bind(id).execute(&self.pool).await?;
            Ok(())
        })?;
        self.get_peer(workspace_id, id)
    }

    fn get_or_create_session(&self, workspace_id: &str, create: SessionCreate) -> Result<Created<Session>> {
        self.get_or_create_workspace(WorkspaceCreate { id: workspace_id.to_string(), metadata: None, configuration: None })?;
        let peers = create.peers.clone();
        let scopes = create.scopes.clone();
        if let Some(ref peers) = peers {
            crate::storage::enforce_observer_limit(&create.id, peers)?;
        }
        let was_created = self.block(async {
            let existing = sqlx::query(
                "SELECT workspace_id, id, is_active, metadata, configuration, created_at FROM sessions WHERE workspace_id = $1 AND id = $2",
            ).bind(workspace_id).bind(&create.id).fetch_optional(&self.pool).await?;
            if let Some(row) = existing {
                let s = session_from(&row)?;
                if !s.is_active {
                    return Err(HonchoError::session_not_found(&create.id, workspace_id));
                }
                return Ok(false);
            }
            let created = now();
            let pk = new_id("sess");
            sqlx::query(
                "INSERT INTO sessions (workspace_id, id, is_active, metadata, configuration, created_at, pk) VALUES ($1, $2, 1, $3, $4, $5, $6)",
            )
            .bind(workspace_id).bind(&create.id)
            .bind(json_default(create.metadata)).bind(json_default(create.configuration))
            .bind(format_timestamp(&created)).bind(&pk).execute(&self.pool).await?;
            Ok(true)
        })?;
        if let Some(peers) = peers {
            self.add_session_peers(workspace_id, &create.id, &peers)?;
        }
        if was_created {
            if let Some(scopes) = scopes {
                for scope_name in scopes {
                    self.get_or_create_scope(workspace_id, ScopeCreate { id: scope_name.clone(), metadata: None })?;
                    self.add_sessions_to_scope(workspace_id, &scope_name, &[create.id.clone()])?;
                }
            }
        }
        Ok(Created::new(self.get_session(workspace_id, &create.id)?, was_created))
    }

    fn get_session(&self, workspace_id: &str, id: &str) -> Result<Session> {
        self.block(async {
            let row = sqlx::query(
                "SELECT workspace_id, id, is_active, metadata, configuration, created_at FROM sessions WHERE workspace_id = $1 AND id = $2",
            ).bind(workspace_id).bind(id).fetch_optional(&self.pool).await?
            .ok_or_else(|| HonchoError::not_found(format!("session {id}")))?;
            session_from(&row)
        })
    }

    fn list_sessions(&self, workspace_id: &str, peer_id: Option<&str>, filters: Option<&Value>, page: i64, size: i64, reverse: bool) -> Result<Page<Session>> {
        let order = order_sql(reverse);
        let peer = peer_id.map(|s| s.to_string());
        let filters = filters.cloned();
        self.block(async {
            let mut qb: QueryBuilder<sqlx::Postgres> = QueryBuilder::new(
                "SELECT s.workspace_id, s.id, s.is_active, s.metadata, s.configuration, s.created_at FROM sessions s ",
            );
            if peer.is_some() {
                qb.push("JOIN session_peers sp ON s.workspace_id = sp.workspace_id AND s.id = sp.session_id ");
            }
            qb.push("WHERE s.workspace_id = ");
            qb.push_bind(workspace_id);
            qb.push(" AND s.is_active = 1");
            if let Some(peer) = &peer {
                qb.push(" AND sp.peer_id = ");
                qb.push_bind(peer);
            }
            qb.push(format!(" ORDER BY s.{order}"));
            let rows = qb.build().fetch_all(&self.pool).await?;
            let items = rows.iter().map(session_from).collect::<Result<Vec<_>>>()?;
            let items = crate::filter::apply_sessions(items, filters.as_ref())?;
            Ok(Page::from_vec(items, page, size))
        })
    }

    fn update_session(&self, workspace_id: &str, id: &str, update: SessionUpdate) -> Result<Session> {
        let current = self.require_active_session(workspace_id, id)?;
        let metadata = update.metadata.unwrap_or(current.metadata).to_string();
        let configuration = update.configuration.unwrap_or(current.configuration).to_string();
        self.block(async {
            sqlx::query("UPDATE sessions SET metadata = $1, configuration = $2 WHERE workspace_id = $3 AND id = $4")
                .bind(&metadata).bind(&configuration).bind(workspace_id).bind(id).execute(&self.pool).await?;
            Ok(())
        })?;
        self.get_session(workspace_id, id)
    }

    fn delete_session(&self, workspace_id: &str, id: &str) -> Result<()> {
        self.block(async {
            let exists: i64 = sqlx::query_scalar("SELECT COUNT(*) FROM sessions WHERE workspace_id = $1 AND id = $2")
                .bind(workspace_id).bind(id).fetch_one(&self.pool).await?;
            if exists == 0 {
                return Err(HonchoError::not_found(format!("session {id}")));
            }
            sqlx::query("UPDATE sessions SET is_active = 0 WHERE workspace_id = $1 AND id = $2")
                .bind(workspace_id).bind(id).execute(&self.pool).await?;
            Ok(())
        })
    }

    fn purge_session(&self, workspace_id: &str, id: &str) -> Result<()> {
        self.block(async {
            let exists: i64 = sqlx::query_scalar("SELECT COUNT(*) FROM sessions WHERE workspace_id = $1 AND id = $2")
                .bind(workspace_id).bind(id).fetch_one(&self.pool).await?;
            if exists == 0 {
                return Ok(());
            }
            for sql in [
                "DELETE FROM messages WHERE workspace_id = $1 AND session_id = $2",
                "DELETE FROM session_peers WHERE workspace_id = $1 AND session_id = $2",
                "DELETE FROM conclusions WHERE workspace_id = $1 AND session_id = $2",
                "DELETE FROM representations WHERE workspace_id = $1 AND session_id = $2",
                "DELETE FROM summaries WHERE workspace_id = $1 AND session_id = $2",
                "DELETE FROM queue WHERE workspace_id = $1 AND session_id = $2",
                "DELETE FROM scope_sessions WHERE workspace_id = $1 AND session_id = $2",
                "DELETE FROM sessions WHERE workspace_id = $1 AND id = $2",
            ] {
                sqlx::query(sql).bind(workspace_id).bind(id).execute(&self.pool).await?;
            }
            Ok(())
        })
    }

    fn clone_session(&self, workspace_id: &str, id: &str, up_to_message: Option<&str>) -> Result<Session> {
        let src = self.require_active_session(workspace_id, id)?;
        if let Some(mid) = up_to_message {
            self.get_message(workspace_id, id, mid).map_err(|_| {
                HonchoError::not_found("Session not found")
            })?;
        }
        let new_id = new_id("ses");
        let created = self.get_or_create_session(workspace_id, SessionCreate {
            id: new_id.clone(), metadata: Some(src.metadata), configuration: Some(src.configuration), peers: None, scopes: None,
        })?;
        let peer_ids = self.session_peer_ids(workspace_id, id)?;
        let mut map = HashMap::new();
        for pid in peer_ids {
            if let Ok(cfg) = self.get_session_peer_config(workspace_id, id, &pid) {
                map.insert(pid, cfg);
            }
        }
        if !map.is_empty() {
            self.add_session_peers(workspace_id, &created.resource.id, &map)?;
        }
        let messages = self.all_messages(workspace_id, Some(id), None)?;
        let mut batch = Vec::new();
        for m in messages {
            let hit = up_to_message == Some(m.id.as_str());
            batch.push(MessageCreate { content: m.content, peer_id: m.peer_id, metadata: Some(m.metadata), configuration: None, created_at: Some(m.created_at) });
            if hit { break; }
        }
        if !batch.is_empty() {
            self.add_messages(workspace_id, &created.resource.id, batch)?;
        }
        self.get_session(workspace_id, &created.resource.id)
    }

    fn add_session_peers(&self, workspace_id: &str, session_id: &str, peers: &HashMap<String, SessionPeerConfig>) -> Result<Session> {
        self.require_active_session(workspace_id, session_id)?;
        let mut merged: HashMap<String, SessionPeerConfig> = HashMap::new();
        for pid in self.session_peer_ids(workspace_id, session_id)? {
            if let Ok(cfg) = self.get_session_peer_config(workspace_id, session_id, &pid) {
                merged.insert(pid, cfg);
            }
        }
        for (pid, cfg) in peers {
            merged.insert(pid.clone(), cfg.clone());
        }
        crate::storage::enforce_observer_limit(session_id, &merged)?;
        for (pid, cfg) in peers {
            self.get_or_create_peer(workspace_id, PeerCreate { id: pid.clone(), metadata: None, configuration: None })?;
            let om = opt_i(cfg.observe_me);
            let oo = opt_i(cfg.observe_others);
            self.block(async {
                sqlx::query(
                    "INSERT INTO session_peers (workspace_id, session_id, peer_id, observe_me, observe_others) VALUES ($1, $2, $3, $4, $5)
                     ON CONFLICT (workspace_id, session_id, peer_id) DO UPDATE SET observe_me = EXCLUDED.observe_me, observe_others = EXCLUDED.observe_others",
                ).bind(workspace_id).bind(session_id).bind(pid).bind(om).bind(oo).execute(&self.pool).await?;
                Ok(())
            })?;
        }
        self.get_session(workspace_id, session_id)
    }

    fn set_session_peers(&self, workspace_id: &str, session_id: &str, peers: &HashMap<String, SessionPeerConfig>) -> Result<Session> {
        self.require_active_session(workspace_id, session_id)?;
        crate::storage::enforce_observer_limit(session_id, peers)?;
        self.block(async {
            sqlx::query("DELETE FROM session_peers WHERE workspace_id = $1 AND session_id = $2")
                .bind(workspace_id).bind(session_id).execute(&self.pool).await?;
            Ok(())
        })?;
        self.add_session_peers(workspace_id, session_id, peers)
    }

    fn remove_session_peers(&self, workspace_id: &str, session_id: &str, peer_ids: &[String]) -> Result<Session> {
        self.require_active_session(workspace_id, session_id)?;
        self.block(async {
            for pid in peer_ids {
                sqlx::query("DELETE FROM session_peers WHERE workspace_id = $1 AND session_id = $2 AND peer_id = $3")
                    .bind(workspace_id).bind(session_id).bind(pid).execute(&self.pool).await?;
            }
            Ok(())
        })?;
        self.get_session(workspace_id, session_id)
    }

    fn list_session_peers(&self, workspace_id: &str, session_id: &str, page: i64, size: i64) -> Result<Page<Peer>> {
        let offset = (page.max(1) - 1) * size;
        self.block(async {
            let total: i64 = sqlx::query_scalar("SELECT COUNT(*) FROM session_peers WHERE workspace_id = $1 AND session_id = $2")
                .bind(workspace_id).bind(session_id).fetch_one(&self.pool).await?;
            let rows = sqlx::query(
                "SELECT p.workspace_id, p.id, p.metadata, p.configuration, p.created_at FROM peers p JOIN session_peers sp ON p.workspace_id = sp.workspace_id AND p.id = sp.peer_id WHERE sp.workspace_id = $1 AND sp.session_id = $2 ORDER BY p.id ASC LIMIT $3 OFFSET $4",
            ).bind(workspace_id).bind(session_id).bind(size).bind(offset).fetch_all(&self.pool).await?;
            let items = rows.iter().map(peer_from).collect::<Result<Vec<_>>>()?;
            Ok(Page::new(items, total, page, size))
        })
    }

    fn get_session_peer_config(&self, workspace_id: &str, session_id: &str, peer_id: &str) -> Result<SessionPeerConfig> {
        self.block(async {
            let row = sqlx::query(
                "SELECT observe_me, observe_others FROM session_peers WHERE workspace_id = $1 AND session_id = $2 AND peer_id = $3",
            ).bind(workspace_id).bind(session_id).bind(peer_id).fetch_optional(&self.pool).await?
            .ok_or_else(|| HonchoError::not_found(format!("session peer {peer_id}")))?;
            let om: Option<i32> = row.try_get(0)?;
            let oo: Option<i32> = row.try_get(1)?;
            Ok(SessionPeerConfig { observe_me: om.map(|v| v != 0), observe_others: oo.map(|v| v != 0) })
        })
    }

    fn set_session_peer_config(&self, workspace_id: &str, session_id: &str, peer_id: &str, cfg: SessionPeerConfig) -> Result<SessionPeerConfig> {
        let mut map = HashMap::new();
        map.insert(peer_id.to_string(), cfg.clone());
        self.add_session_peers(workspace_id, session_id, &map)?;
        Ok(cfg)
    }

    fn session_peer_ids(&self, workspace_id: &str, session_id: &str) -> Result<Vec<String>> {
        self.block(async {
            let rows = sqlx::query("SELECT peer_id FROM session_peers WHERE workspace_id = $1 AND session_id = $2")
                .bind(workspace_id).bind(session_id).fetch_all(&self.pool).await?;
            let mut ids = Vec::new();
            for r in rows { ids.push(r.try_get(0)?); }
            Ok(ids)
        })
    }

    fn add_messages(&self, workspace_id: &str, session_id: &str, messages: Vec<MessageCreate>) -> Result<Vec<Message>> {
        crate::storage::validate_message_contents(&messages)?;
        self.get_or_create_session(workspace_id, SessionCreate { id: session_id.to_string(), metadata: None, configuration: None, peers: None, scopes: None })?;
        let mut out = Vec::new();
        for m in messages {
            self.get_or_create_peer(workspace_id, PeerCreate { id: m.peer_id.clone(), metadata: None, configuration: None })?;
            self.block(async {
                sqlx::query(
                    "INSERT INTO session_peers (workspace_id, session_id, peer_id, observe_me, observe_others) VALUES ($1, $2, $3, NULL, NULL)
                     ON CONFLICT (workspace_id, session_id, peer_id) DO NOTHING",
                ).bind(workspace_id).bind(session_id).bind(&m.peer_id).execute(&self.pool).await?;
                Ok(())
            })?;
            let created = m.created_at.unwrap_or_else(now);
            let id = new_id("msg");
            let tokens = estimate_tokens(&m.content);
            let metadata = json_default(m.metadata);
            self.block(async {
                sqlx::query(
                    "INSERT INTO messages (id, workspace_id, session_id, peer_id, content, metadata, created_at, token_count) VALUES ($1, $2, $3, $4, $5, $6, $7, $8)",
                )
                .bind(&id).bind(workspace_id).bind(session_id).bind(&m.peer_id).bind(&m.content)
                .bind(&metadata).bind(format_timestamp(&created)).bind(tokens)
                .execute(&self.pool).await?;
                Ok(())
            })?;
            out.push(self.get_message(workspace_id, session_id, &id)?);
        }
        Ok(out)
    }

    fn list_messages(&self, workspace_id: &str, session_id: &str, filters: Option<&Value>, page: i64, size: i64, reverse: bool) -> Result<Page<Message>> {
        self.get_session(workspace_id, session_id)?;
        let order = order_sql(reverse);
        let filters = filters.cloned();
        self.block(async {
            let sql = format!(
                "SELECT id, workspace_id, session_id, peer_id, content, metadata, created_at, token_count FROM messages WHERE workspace_id = $1 AND session_id = $2 ORDER BY {order}"
            );
            let rows = sqlx::query(&sql).bind(workspace_id).bind(session_id).fetch_all(&self.pool).await?;
            let items = rows.iter().map(message_from).collect::<Result<Vec<_>>>()?;
            let items = crate::filter::apply_messages(items, filters.as_ref())?;
            Ok(Page::from_vec(items, page, size))
        })
    }

    fn get_message(&self, workspace_id: &str, session_id: &str, message_id: &str) -> Result<Message> {
        self.block(async {
            let row = sqlx::query(
                "SELECT id, workspace_id, session_id, peer_id, content, metadata, created_at, token_count FROM messages WHERE workspace_id = $1 AND session_id = $2 AND id = $3",
            ).bind(workspace_id).bind(session_id).bind(message_id).fetch_optional(&self.pool).await?
            .ok_or_else(|| HonchoError::not_found(format!("message {message_id}")))?;
            message_from(&row)
        })
    }

    fn update_message(&self, workspace_id: &str, session_id: &str, message_id: &str, update: MessageUpdate) -> Result<Message> {
        let current = self.get_message(workspace_id, session_id, message_id)?;
        let metadata = update.metadata.unwrap_or(current.metadata).to_string();
        self.block(async {
            sqlx::query("UPDATE messages SET metadata = $1 WHERE id = $2").bind(&metadata).bind(message_id).execute(&self.pool).await?;
            Ok(())
        })?;
        self.get_message(workspace_id, session_id, message_id)
    }

    fn all_messages(&self, workspace_id: &str, session_id: Option<&str>, peer_id: Option<&str>) -> Result<Vec<Message>> {
        let session = session_id.map(|s| s.to_string());
        let peer = peer_id.map(|s| s.to_string());
        self.block(async {
            let mut qb: QueryBuilder<sqlx::Postgres> = QueryBuilder::new(
                "SELECT id, workspace_id, session_id, peer_id, content, metadata, created_at, token_count FROM messages WHERE workspace_id = ",
            );
            qb.push_bind(workspace_id);
            if let Some(s) = &session { qb.push(" AND session_id = "); qb.push_bind(s); }
            if let Some(p) = &peer { qb.push(" AND peer_id = "); qb.push_bind(p); }
            qb.push(" ORDER BY seq ASC, created_at ASC");
            let rows = qb.build().fetch_all(&self.pool).await?;
            rows.iter().map(message_from).collect()
        })
    }

    fn search_messages(&self, workspace_id: &str, query: &str, session_id: Option<&str>, peer_id: Option<&str>, limit: i64, session_allowlist: Option<&[String]>, filters: Option<&Value>) -> Result<Vec<Message>> {
        if query.trim().is_empty() {
            return Err(HonchoError::invalid("search query must not be empty"));
        }
        if let Some(sid) = session_id { self.get_session(workspace_id, sid)?; }
        // Python `_fulltext_search`: FTS + ILIKE (escaped), not in-process BM25.
        // Semantic RRF k=60 still happens in the server search_messages_compat path.
        let session = session_id.map(|s| s.to_string());
        let peer = peer_id.map(|s| s.to_string());
        let q = query.to_string();
        let like = format!("%{}%", crate::search::escape_ilike_pattern(&q));
        let special = crate::search::has_fts_special_chars(&q);
        let mut messages: Vec<Message> = self.block(async {
            let mut qb: QueryBuilder<sqlx::Postgres> = QueryBuilder::new(
                "SELECT id, workspace_id, session_id, peer_id, content, metadata, created_at, token_count FROM messages WHERE workspace_id = ",
            );
            qb.push_bind(workspace_id);
            if let Some(s) = &session {
                qb.push(" AND session_id = ");
                qb.push_bind(s);
            }
            if let Some(p) = &peer {
                qb.push(" AND peer_id = ");
                qb.push_bind(p);
            }
            if special {
                qb.push(" AND content ILIKE ");
                qb.push_bind(&like);
                qb.push(" ESCAPE CHR(92)");
                qb.push(" ORDER BY created_at DESC");
            } else {
                qb.push(" AND (to_tsvector('english', content) @@ plainto_tsquery('english', ");
                qb.push_bind(&q);
                qb.push(") OR content ILIKE ");
                qb.push_bind(&like);
                qb.push(" ESCAPE CHR(92)) ORDER BY COALESCE(ts_rank(to_tsvector('english', content), plainto_tsquery('english', ");
                qb.push_bind(&q);
                qb.push(")), 0) DESC, created_at DESC");
            }
            let rows = qb.build().fetch_all(&self.pool).await?;
            rows.iter().map(message_from).collect()
        })?;
        if let Some(allow) = session_allowlist {
            let set: HashSet<&str> = allow.iter().map(|s| s.as_str()).collect();
            messages.retain(|m| set.contains(m.session_id.as_str()));
        }
        messages = crate::filter::apply_messages(messages, filters)?;
        messages.truncate(limit.max(1) as usize);
        Ok(messages)
    }

    fn upsert_representation(&self, workspace_id: &str, observer_id: &str, observed_id: &str, session_id: Option<&str>, content: &str) -> Result<()> {
        let sid = session_id.unwrap_or("");
        let ts = format_timestamp(&now());
        self.block(async {
            sqlx::query(
                "INSERT INTO representations (workspace_id, observer_id, observed_id, session_id, content, updated_at) VALUES ($1, $2, $3, $4, $5, $6)
                 ON CONFLICT (workspace_id, observer_id, observed_id, session_id) DO UPDATE SET content = EXCLUDED.content, updated_at = EXCLUDED.updated_at",
            ).bind(workspace_id).bind(observer_id).bind(observed_id).bind(sid).bind(content).bind(&ts).execute(&self.pool).await?;
            Ok(())
        })
    }

    fn get_representation(&self, workspace_id: &str, observer_id: &str, observed_id: &str, session_id: Option<&str>) -> Result<Option<String>> {
        let sid = session_id.unwrap_or("").to_string();
        self.block(async {
            let found: Option<String> = sqlx::query_scalar(
                "SELECT content FROM representations WHERE workspace_id = $1 AND observer_id = $2 AND observed_id = $3 AND session_id = $4",
            ).bind(workspace_id).bind(observer_id).bind(observed_id).bind(&sid).fetch_optional(&self.pool).await?;
            if found.is_some() { return Ok(found); }
            if !sid.is_empty() {
                let global: Option<String> = sqlx::query_scalar(
                    "SELECT content FROM representations WHERE workspace_id = $1 AND observer_id = $2 AND observed_id = $3 AND session_id = ''",
                ).bind(workspace_id).bind(observer_id).bind(observed_id).fetch_optional(&self.pool).await?;
                return Ok(global);
            }
            Ok(None)
        })
    }

    fn set_peer_card(&self, workspace_id: &str, observer_id: &str, observed_id: &str, items: &[String]) -> Result<()> {
        let payload = serde_json::to_string(items)?;
        let ts = format_timestamp(&now());
        self.block(async {
            sqlx::query(
                "INSERT INTO peer_cards (workspace_id, observer_id, observed_id, items, updated_at) VALUES ($1, $2, $3, $4, $5)
                 ON CONFLICT (workspace_id, observer_id, observed_id) DO UPDATE SET items = EXCLUDED.items, updated_at = EXCLUDED.updated_at",
            ).bind(workspace_id).bind(observer_id).bind(observed_id).bind(&payload).bind(&ts).execute(&self.pool).await?;
            Ok(())
        })
    }

    fn get_peer_card(&self, workspace_id: &str, observer_id: &str, observed_id: &str) -> Result<Option<Vec<String>>> {
        self.block(async {
            let raw: Option<String> = sqlx::query_scalar(
                "SELECT items FROM peer_cards WHERE workspace_id = $1 AND observer_id = $2 AND observed_id = $3",
            ).bind(workspace_id).bind(observer_id).bind(observed_id).fetch_optional(&self.pool).await?;
            Ok(raw.and_then(|s| serde_json::from_str(&s).ok()))
        })
    }

    fn add_conclusions(&self, workspace_id: &str, items: Vec<ConclusionCreate>) -> Result<Vec<Conclusion>> {
        let mut out = Vec::new();
        let batch_now = now();
        for item in items {
            let level = item
                .level
                .clone()
                .filter(|s| !s.trim().is_empty())
                .unwrap_or_else(|| "explicit".into());
            let existing = self.block(async {
                let row = sqlx::query(
                    "SELECT id, workspace_id, observer_id, observed_id, session_id, content, level, created_at, times_derived
                     FROM conclusions
                     WHERE workspace_id = $1 AND observer_id = $2 AND observed_id = $3 AND content = $4
                     LIMIT 1",
                )
                .bind(workspace_id)
                .bind(&item.observer_id)
                .bind(&item.observed_id)
                .bind(&item.content)
                .fetch_optional(&self.pool)
                .await?;
                if let Some(row) = row {
                    let id: String = row.try_get(0)?;
                    sqlx::query("UPDATE conclusions SET times_derived = times_derived + 1 WHERE id = $1")
                        .bind(&id)
                        .execute(&self.pool)
                        .await?;
                    let mut c = conclusion_from(&row)?;
                    c.times_derived += 1;
                    return Ok(Some(c));
                }
                Ok(None)
            })?;
            if let Some(c) = existing {
                out.push(c);
                continue;
            }
            let id = new_id("con");
            let created = item.created_at.unwrap_or(batch_now);
            let ts = format_timestamp(&created);
            self.block(async {
                sqlx::query(
                    "INSERT INTO conclusions (id, workspace_id, observer_id, observed_id, session_id, content, level, created_at, times_derived) VALUES ($1, $2, $3, $4, $5, $6, $7, $8, 1)",
                ).bind(&id).bind(workspace_id).bind(&item.observer_id).bind(&item.observed_id).bind(&item.session_id).bind(&item.content).bind(&level).bind(&ts).execute(&self.pool).await?;
                Ok(())
            })?;
            out.push(Conclusion {
                id,
                content: item.content,
                observer_id: item.observer_id,
                observed_id: item.observed_id,
                session_id: item.session_id,
                level,
                created_at: created,
                times_derived: 1,
                workspace_id: workspace_id.to_string(),
                metadata: json!({}),
            });
        }
        Ok(out)
    }

    fn list_conclusions(&self, workspace_id: &str, observer_id: Option<&str>, observed_id: Option<&str>, session_id: Option<&str>, page: i64, size: i64, reverse: bool) -> Result<Page<Conclusion>> {
        let mut items = self.all_conclusions(workspace_id, observer_id, observed_id, session_id)?;
        if reverse {
            items.sort_by(|a, b| a.created_at.cmp(&b.created_at));
        } else {
            items.sort_by(|a, b| b.created_at.cmp(&a.created_at));
        }
        let total = items.len() as i64;
        let start = ((page.max(1) - 1) * size) as usize;
        let end = (start + size.max(1) as usize).min(items.len());
        let slice = if start >= items.len() { vec![] } else { items[start..end].to_vec() };
        Ok(Page::new(slice, total, page, size))
    }

    fn all_conclusions(&self, workspace_id: &str, observer_id: Option<&str>, observed_id: Option<&str>, session_id: Option<&str>) -> Result<Vec<Conclusion>> {
        let observer = observer_id.map(|s| s.to_string());
        let observed = observed_id.map(|s| s.to_string());
        let session = session_id.map(|s| s.to_string());
        self.block(async {
            let mut qb: QueryBuilder<sqlx::Postgres> = QueryBuilder::new(
                "SELECT id, workspace_id, observer_id, observed_id, session_id, content, level, created_at, times_derived FROM conclusions WHERE workspace_id = ",
            );
            qb.push_bind(workspace_id);
            if let Some(o) = &observer { qb.push(" AND observer_id = "); qb.push_bind(o); }
            if let Some(o) = &observed { qb.push(" AND observed_id = "); qb.push_bind(o); }
            if let Some(s) = &session { qb.push(" AND session_id = "); qb.push_bind(s); }
            qb.push(" ORDER BY seq ASC, created_at ASC");
            let rows = qb.build().fetch_all(&self.pool).await?;
            rows.iter().map(conclusion_from).collect()
        })
    }

    fn delete_conclusion(&self, workspace_id: &str, id: &str) -> Result<()> {
        self.block(async {
            let _ = sqlx::query("DELETE FROM conclusion_embeddings WHERE conclusion_id = $1")
                .bind(id).execute(&self.pool).await;
            let n = sqlx::query("DELETE FROM conclusions WHERE workspace_id = $1 AND id = $2")
                .bind(workspace_id).bind(id).execute(&self.pool).await?.rows_affected();
            if n == 0 { return Err(HonchoError::not_found(format!("conclusion {id}"))); }
            Ok(())
        })
    }

    fn upsert_summary(&self, workspace_id: &str, session_id: &str, summary: &Summary) -> Result<()> {
        self.block(async {
            sqlx::query(
                "INSERT INTO summaries (workspace_id, session_id, summary_type, content, message_id, created_at, token_count) VALUES ($1, $2, $3, $4, $5, $6, $7)
                 ON CONFLICT (workspace_id, session_id, summary_type) DO UPDATE SET content = EXCLUDED.content, message_id = EXCLUDED.message_id, created_at = EXCLUDED.created_at, token_count = EXCLUDED.token_count",
            )
            .bind(workspace_id).bind(session_id).bind(&summary.summary_type).bind(&summary.content)
            .bind(&summary.message_id).bind(&summary.created_at).bind(summary.token_count)
            .execute(&self.pool).await?;
            Ok(())
        })
    }

    fn get_summary(&self, workspace_id: &str, session_id: &str, kind: &str) -> Result<Option<Summary>> {
        self.block(async {
            let row = sqlx::query(
                "SELECT content, message_id, summary_type, created_at, token_count FROM summaries WHERE workspace_id = $1 AND session_id = $2 AND summary_type = $3",
            ).bind(workspace_id).bind(session_id).bind(kind).fetch_optional(&self.pool).await?;
            Ok(row.map(|r| Summary {
                content: r.get(0),
                message_id: r.get(1),
                summary_type: r.get(2),
                created_at: r.get(3),
                token_count: pg_int(&r, 4).unwrap_or(0),
            }))
        })
    }

    fn enqueue_available(&self, workspace_id: &str, session_id: Option<&str>, observer_id: Option<&str>, sender_id: Option<&str>, task_type: TaskType, payload: Option<&Value>, available_at: Option<DateTime<Utc>>) -> Result<i64> {
        let payload_s = payload.cloned().unwrap_or_else(|| json!({})).to_string();
        let ts = format_timestamp(&now());
        let due = format_timestamp(&available_at.unwrap_or_else(now));
        self.block(async {
            let id: i64 = sqlx::query_scalar(
                "INSERT INTO queue (workspace_id, session_id, observer_id, sender_id, task_type, status, created_at, payload, available_at) VALUES ($1, $2, $3, $4, $5, 'pending', $6, $7, $8) RETURNING id",
            ).bind(workspace_id).bind(session_id).bind(observer_id).bind(sender_id).bind(task_type.as_str()).bind(&ts).bind(&payload_s).bind(&due).fetch_one(&self.pool).await?;
            Ok(id)
        })
    }

    fn pending_tasks(&self, limit: i64) -> Result<Vec<QueueTask>> {
        let now_s = format_timestamp(&now());
        self.block(async {
            let rows = sqlx::query(
                "SELECT id, workspace_id, session_id, observer_id, sender_id, task_type, status, payload, available_at, created_at FROM queue WHERE status = 'pending' AND (available_at IS NULL OR available_at <= $1) ORDER BY id ASC LIMIT $2",
            ).bind(&now_s).bind(limit).fetch_all(&self.pool).await?;
            let mut out = Vec::new();
            for r in rows {
                let payload_s: Option<String> = r.try_get(7)?;
                out.push(QueueTask {
                    id: r.try_get(0)?, workspace_id: r.try_get(1)?, session_id: r.try_get(2)?,
                    observer_id: r.try_get(3)?, sender_id: r.try_get(4)?, task_type: r.try_get(5)?, status: r.try_get(6)?,
                    payload: payload_s.and_then(|s| serde_json::from_str(&s).ok()).unwrap_or_else(|| json!({})),
                    available_at: r.try_get(8).ok(),
                    created_at: r.try_get::<String, _>(9).unwrap_or_default(),
                });
            }
            Ok(out)
        })
    }

    fn has_unfinished_task(&self, workspace_id: &str, task_type: &str, observer_id: Option<&str>, sender_id: Option<&str>) -> Result<bool> {
        let observer = observer_id.map(|s| s.to_string());
        let sender = sender_id.map(|s| s.to_string());
        self.block(async {
            let n: i64 = sqlx::query_scalar(
                "SELECT COUNT(*) FROM queue WHERE workspace_id = $1 AND task_type = $2 AND ($3::text IS NULL OR observer_id = $3) AND ($4::text IS NULL OR sender_id = $4) AND status IN ('pending', 'in_progress')",
            ).bind(workspace_id).bind(task_type).bind(&observer).bind(&sender).fetch_one(&self.pool).await?;
            Ok(n > 0)
        })
    }

    fn cancel_pending_dreams_for_observed(&self, workspace_id: &str, observed: &str) -> Result<i64> {
        let ts = format_timestamp(&now());
        let observed = observed.to_string();
        self.block(async {
            let res = sqlx::query(
                "UPDATE queue SET status = 'cancelled', completed_at = $1
                 WHERE workspace_id = $2 AND task_type = 'dream' AND status = 'pending' AND sender_id = $3",
            ).bind(&ts).bind(workspace_id).bind(&observed).execute(&self.pool).await?;
            Ok(res.rows_affected() as i64)
        })
    }

    fn get_dream_meta(&self, workspace_id: &str, observer_id: &str, observed_id: &str) -> Result<Option<(String, i64)>> {
        self.block(async {
            let row = sqlx::query(
                "SELECT last_dream_at, last_dream_document_count FROM dream_meta
                 WHERE workspace_id = $1 AND observer_id = $2 AND observed_id = $3",
            ).bind(workspace_id).bind(observer_id).bind(observed_id).fetch_optional(&self.pool).await?;
            Ok(row.map(|r| (r.get::<String, _>(0), pg_int(&r, 1).unwrap_or(0))))
        })
    }

    fn set_dream_meta(&self, workspace_id: &str, observer_id: &str, observed_id: &str, last_dream_at: &str, last_dream_document_count: i64) -> Result<()> {
        self.block(async {
            sqlx::query(
                "INSERT INTO dream_meta (workspace_id, observer_id, observed_id, last_dream_at, last_dream_document_count)
                 VALUES ($1, $2, $3, $4, $5)
                 ON CONFLICT (workspace_id, observer_id, observed_id) DO UPDATE SET
                    last_dream_at = EXCLUDED.last_dream_at,
                    last_dream_document_count = EXCLUDED.last_dream_document_count",
            ).bind(workspace_id).bind(observer_id).bind(observed_id).bind(last_dream_at).bind(last_dream_document_count)
            .execute(&self.pool).await?;
            Ok(())
        })
    }

    fn set_task_status(&self, id: i64, status: &str) -> Result<()> {
        let completed = if status == "completed" { Some(format_timestamp(&now())) } else { None };
        self.block(async {
            sqlx::query("UPDATE queue SET status = $1, completed_at = $2 WHERE id = $3")
                .bind(status).bind(completed).bind(id).execute(&self.pool).await?;
            Ok(())
        })
    }

    fn queue_status(&self, workspace_id: &str, filter: &QueueFilter) -> Result<QueueStatus> {
        let observer = filter.observer_id.clone();
        let sender = filter.sender_id.clone();
        let session = filter.session_id.clone();
        self.block(async {
            let mut qb: QueryBuilder<sqlx::Postgres> = QueryBuilder::new("SELECT status, COUNT(*) FROM queue WHERE workspace_id = ");
            qb.push_bind(workspace_id);
            if let Some(o) = &observer { qb.push(" AND observer_id = "); qb.push_bind(o); }
            if let Some(s) = &sender { qb.push(" AND sender_id = "); qb.push_bind(s); }
            if let Some(s) = &session { qb.push(" AND session_id = "); qb.push_bind(s); }
            qb.push(" GROUP BY status");
            let rows = qb.build().fetch_all(&self.pool).await?;
            let mut pending = 0i64; let mut in_progress = 0i64; let mut completed = 0i64;
            for r in rows {
                let st: String = r.try_get(0)?; let n: i64 = r.try_get(1)?;
                match st.as_str() { "pending" => pending = n, "in_progress" => in_progress = n, "completed" => completed = n, _ => {} }
            }
            let mut sessions = HashMap::new();
            if session.is_none() {
                let rows = sqlx::query(
                    "SELECT COALESCE(NULLIF(s.pk, ''), q.session_id), q.status, COUNT(*)
                     FROM queue q
                     LEFT JOIN sessions s ON s.workspace_id = q.workspace_id AND s.id = q.session_id
                     WHERE q.workspace_id = $1 AND q.session_id IS NOT NULL
                     GROUP BY 1, q.status",
                ).bind(workspace_id).fetch_all(&self.pool).await?;
                for r in rows {
                    let sid: Option<String> = r.try_get(0)?; let st: String = r.try_get(1)?; let n: i64 = r.try_get(2)?;
                    if let Some(sid) = sid {
                        let entry = sessions.entry(sid.clone()).or_insert(SessionQueueStatus {
                            session_id: Some(sid), total_work_units: 0, completed_work_units: 0, in_progress_work_units: 0, pending_work_units: 0,
                        });
                        match st.as_str() {
                            "pending" => entry.pending_work_units += n,
                            "in_progress" => entry.in_progress_work_units += n,
                            "completed" => entry.completed_work_units += n,
                            _ => {}
                        }
                        entry.total_work_units = entry.pending_work_units + entry.in_progress_work_units + entry.completed_work_units;
                    }
                }
            }
            Ok(QueueStatus {
                total_work_units: pending + in_progress + completed,
                completed_work_units: completed, in_progress_work_units: in_progress, pending_work_units: pending,
                sessions: if sessions.is_empty() { None } else { Some(sessions) },
            })
        })
    }

    fn get_or_create_scope(&self, workspace_id: &str, create: ScopeCreate) -> Result<Created<Scope>> {
        self.get_or_create_workspace(WorkspaceCreate { id: workspace_id.to_string(), metadata: None, configuration: None })?;
        if let Ok(existing) = self.get_scope(workspace_id, &create.id) {
            return Ok(Created::new(existing, false));
        }
        let created_at = now();
        let peer_id = format!("scope.{}", create.id);
        let meta = json_default(create.metadata.clone());
        self.block(async {
            sqlx::query("INSERT INTO scopes (workspace_id, id, metadata, created_at) VALUES ($1, $2, $3, $4)")
                .bind(workspace_id).bind(&create.id).bind(&meta).bind(format_timestamp(&created_at)).execute(&self.pool).await?;
            sqlx::query(
                "INSERT INTO peers (workspace_id, id, metadata, configuration, created_at, is_scope) VALUES ($1, $2, $3, '{}', $4, 1)
                 ON CONFLICT (workspace_id, id) DO UPDATE SET is_scope = 1",
            ).bind(workspace_id).bind(&peer_id).bind(&meta).bind(format_timestamp(&created_at)).execute(&self.pool).await?;
            Ok(())
        })?;
        Ok(Created::new(self.get_scope(workspace_id, &create.id)?, true))
    }

    fn list_scopes(&self, workspace_id: &str, page: i64, size: i64, reverse: bool) -> Result<Page<Scope>> {
        let order = order_sql(reverse);
        let offset = (page.max(1) - 1) * size;
        self.block(async {
            let total: i64 = sqlx::query_scalar("SELECT COUNT(*) FROM scopes WHERE workspace_id = $1")
                .bind(workspace_id).fetch_one(&self.pool).await?;
            let sql = format!("SELECT id, metadata, created_at FROM scopes WHERE workspace_id = $1 ORDER BY {order} LIMIT $2 OFFSET $3");
            let rows = sqlx::query(&sql).bind(workspace_id).bind(size).bind(offset).fetch_all(&self.pool).await?;
            let mut items = Vec::new();
            for row in rows {
                items.push(Scope {
                    id: row.try_get(0)?,
                    metadata: parse_json(&row.try_get::<String, _>(1)?),
                    created_at: parse_dt(&row.try_get::<String, _>(2)?).unwrap_or_else(|_| Utc::now()),
                });
            }
            Ok(Page::new(items, total, page, size))
        })
    }

    fn get_scope(&self, workspace_id: &str, id: &str) -> Result<Scope> {
        self.block(async {
            let row = sqlx::query("SELECT id, metadata, created_at FROM scopes WHERE workspace_id = $1 AND id = $2")
                .bind(workspace_id).bind(id).fetch_optional(&self.pool).await?
                .ok_or_else(|| HonchoError::not_found(format!("scope {id}")))?;
            Ok(Scope {
                id: row.try_get(0)?,
                metadata: parse_json(&row.try_get::<String, _>(1)?),
                created_at: parse_dt(&row.try_get::<String, _>(2)?).unwrap_or_else(|_| Utc::now()),
            })
        })
    }

    fn add_sessions_to_scope(&self, workspace_id: &str, scope_id: &str, session_ids: &[String]) -> Result<()> {
        self.get_scope(workspace_id, scope_id)?;
        for sid in session_ids {
            self.get_session(workspace_id, sid)?;
            let ts = format_timestamp(&now());
            self.block(async {
                sqlx::query(
                    "INSERT INTO scope_sessions (workspace_id, scope_id, session_id, created_at) VALUES ($1, $2, $3, $4) ON CONFLICT DO NOTHING",
                ).bind(workspace_id).bind(scope_id).bind(sid).bind(&ts).execute(&self.pool).await?;
                Ok(())
            })?;
        }
        Ok(())
    }

    fn remove_session_from_scope(&self, workspace_id: &str, scope_id: &str, session_id: &str) -> Result<()> {
        self.get_scope(workspace_id, scope_id)?;
        self.block(async {
            sqlx::query("DELETE FROM scope_sessions WHERE workspace_id = $1 AND scope_id = $2 AND session_id = $3")
                .bind(workspace_id).bind(scope_id).bind(session_id).execute(&self.pool).await?;
            Ok(())
        })
    }

    fn list_scope_sessions(&self, workspace_id: &str, scope_id: &str, page: i64, size: i64, reverse: bool) -> Result<Page<Session>> {
        self.get_scope(workspace_id, scope_id)?;
        let order = if reverse { "ss.created_at DESC" } else { "ss.created_at ASC" };
        let offset = (page.max(1) - 1) * size;
        self.block(async {
            let total: i64 = sqlx::query_scalar("SELECT COUNT(*) FROM scope_sessions WHERE workspace_id = $1 AND scope_id = $2")
                .bind(workspace_id).bind(scope_id).fetch_one(&self.pool).await?;
            let sql = format!(
                "SELECT s.workspace_id, s.id, s.is_active, s.metadata, s.configuration, s.created_at FROM sessions s JOIN scope_sessions ss ON s.workspace_id = ss.workspace_id AND s.id = ss.session_id WHERE ss.workspace_id = $1 AND ss.scope_id = $2 ORDER BY {order} LIMIT $3 OFFSET $4"
            );
            let rows = sqlx::query(&sql).bind(workspace_id).bind(scope_id).bind(size).bind(offset).fetch_all(&self.pool).await?;
            let items = rows.iter().map(session_from).collect::<Result<Vec<_>>>()?;
            Ok(Page::new(items, total, page, size))
        })
    }

    fn scope_status(&self, workspace_id: &str, scope_id: &str) -> Result<ScopeStatus> {
        self.get_scope(workspace_id, scope_id)?;
        self.block(async {
            let rows = sqlx::query(
                "SELECT session_id, state, docs_copied, updated_at FROM scope_backfill WHERE workspace_id = $1 AND scope_id = $2",
            ).bind(workspace_id).bind(scope_id).fetch_all(&self.pool).await?;
            let mut backfill_status = HashMap::new();
            for r in rows {
                let sid: String = r.try_get(0)?;
                let state: String = r.try_get(1)?;
                let docs: i64 = pg_int(&r, 2).unwrap_or(0);
                let updated: String = r.try_get(3)?;
                backfill_status.insert(sid, json!({"state": state, "docs_copied": docs, "updated_at": updated}));
            }
            Ok(ScopeStatus { backfill_status })
        })
    }

    fn set_scope_backfill_status(&self, workspace_id: &str, scope_id: &str, session_id: &str, state: &str, docs_copied: i64) -> Result<()> {
        self.get_scope(workspace_id, scope_id)?;
        let ts = format_timestamp(&now());
        self.block(async {
            sqlx::query(
                "INSERT INTO scope_backfill (workspace_id, scope_id, session_id, state, docs_copied, updated_at) VALUES ($1, $2, $3, $4, $5, $6)
                 ON CONFLICT (workspace_id, scope_id, session_id) DO UPDATE SET state = EXCLUDED.state, docs_copied = EXCLUDED.docs_copied, updated_at = EXCLUDED.updated_at",
            ).bind(workspace_id).bind(scope_id).bind(session_id).bind(state).bind(docs_copied).bind(&ts).execute(&self.pool).await?;
            Ok(())
        })
    }

    fn clear_scope_backfill_status(&self, workspace_id: &str, scope_id: &str, session_id: &str) -> Result<()> {
        self.block(async {
            sqlx::query("DELETE FROM scope_backfill WHERE workspace_id = $1 AND scope_id = $2 AND session_id = $3")
                .bind(workspace_id).bind(scope_id).bind(session_id).execute(&self.pool).await?;
            Ok(())
        })
    }

    fn resolve_scope_sessions(&self, workspace_id: &str, scope_names: &[String]) -> Result<Vec<String>> {
        let mut out = Vec::new();
        let mut seen = HashSet::new();
        for name in scope_names {
            self.get_scope(workspace_id, name)?;
            let ids: Vec<String> = self.block(async {
                let rows = sqlx::query("SELECT session_id FROM scope_sessions WHERE workspace_id = $1 AND scope_id = $2")
                    .bind(workspace_id).bind(name).fetch_all(&self.pool).await?;
                let mut ids = Vec::new();
                for r in rows { ids.push(r.try_get(0)?); }
                Ok(ids)
            })?;
            for id in ids {
                if seen.insert(id.clone()) { out.push(id); }
            }
        }
        Ok(out)
    }

    fn get_or_create_webhook(&self, workspace_id: &str, create: WebhookEndpointCreate) -> Result<Created<WebhookEndpoint>> {
        self.get_or_create_workspace(WorkspaceCreate { id: workspace_id.to_string(), metadata: None, configuration: None })?;
        self.block(async {
            if let Some(row) = sqlx::query(
                "SELECT id, workspace_id, url, created_at FROM webhooks WHERE workspace_id = $1 AND url = $2",
            ).bind(workspace_id).bind(&create.url).fetch_optional(&self.pool).await? {
                return Ok(Created::new(WebhookEndpoint {
                    id: row.try_get(0)?, workspace_id: Some(row.try_get(1)?), url: row.try_get(2)?,
                    created_at: parse_dt(&row.try_get::<String, _>(3)?).unwrap_or_else(|_| Utc::now()),
                }, false));
            }
            let id = new_id("wh");
            let created_at = now();
            sqlx::query("INSERT INTO webhooks (id, workspace_id, url, created_at) VALUES ($1, $2, $3, $4)")
                .bind(&id).bind(workspace_id).bind(&create.url).bind(format_timestamp(&created_at)).execute(&self.pool).await?;
            Ok(Created::new(WebhookEndpoint { id, workspace_id: Some(workspace_id.to_string()), url: create.url, created_at }, true))
        })
    }

    fn list_webhooks(&self, workspace_id: &str, page: i64, size: i64) -> Result<Page<WebhookEndpoint>> {
        let offset = (page.max(1) - 1) * size;
        self.block(async {
            let total: i64 = sqlx::query_scalar("SELECT COUNT(*) FROM webhooks WHERE workspace_id = $1")
                .bind(workspace_id).fetch_one(&self.pool).await?;
            let rows = sqlx::query(
                "SELECT id, workspace_id, url, created_at FROM webhooks WHERE workspace_id = $1 ORDER BY created_at ASC LIMIT $2 OFFSET $3",
            ).bind(workspace_id).bind(size).bind(offset).fetch_all(&self.pool).await?;
            let mut items = Vec::new();
            for row in rows {
                items.push(WebhookEndpoint {
                    id: row.try_get(0)?, workspace_id: Some(row.try_get(1)?), url: row.try_get(2)?,
                    created_at: parse_dt(&row.try_get::<String, _>(3)?).unwrap_or_else(|_| Utc::now()),
                });
            }
            Ok(Page::new(items, total, page, size))
        })
    }

    fn delete_webhook(&self, workspace_id: &str, id: &str) -> Result<()> {
        self.block(async {
            let n = sqlx::query("DELETE FROM webhooks WHERE workspace_id = $1 AND id = $2")
                .bind(workspace_id).bind(id).execute(&self.pool).await?.rows_affected();
            if n == 0 { return Err(HonchoError::not_found(format!("webhook {id}"))); }
            Ok(())
        })
    }

    fn upsert_message_embedding(&self, message_id: &str, embedding: &[f32]) -> Result<()> {
        let blob = serde_json::to_string(embedding).map_err(|e| HonchoError::Storage(e.to_string()))?;
        let vec_lit = format!("[{}]", embedding.iter().map(|f| format!("{f}")).collect::<Vec<_>>().join(","));
        let has_vec = self.has_pgvector;
        self.block(async {
            sqlx::query(
                "INSERT INTO message_embeddings (message_id, embedding) VALUES ($1, $2) ON CONFLICT (message_id) DO UPDATE SET embedding = EXCLUDED.embedding",
            ).bind(message_id).bind(&blob).execute(&self.pool).await?;
            if has_vec {
                let _ = sqlx::query("UPDATE message_embeddings SET embedding_vec = $1::vector WHERE message_id = $2")
                    .bind(&vec_lit).bind(message_id).execute(&self.pool).await;
            }
            Ok(())
        })
    }

    fn message_embedding(&self, message_id: &str) -> Result<Option<Vec<f32>>> {
        self.block(async {
            let raw: Option<String> = sqlx::query_scalar("SELECT embedding FROM message_embeddings WHERE message_id = $1")
                .bind(message_id).fetch_optional(&self.pool).await?;
            match raw {
                None => Ok(None),
                Some(s) => {
                    let v: Vec<f32> = serde_json::from_str(&s).map_err(|e| HonchoError::Storage(e.to_string()))?;
                    Ok(Some(v))
                }
            }
        })
    }

    fn upsert_conclusion_embedding(&self, conclusion_id: &str, embedding: &[f32]) -> Result<()> {
        let blob = serde_json::to_string(embedding).map_err(|e| HonchoError::Storage(e.to_string()))?;
        let vec_lit = format!("[{}]", embedding.iter().map(|f| format!("{f}")).collect::<Vec<_>>().join(","));
        let has_vec = self.has_pgvector;
        self.block(async {
            sqlx::query(
                "INSERT INTO conclusion_embeddings (conclusion_id, embedding) VALUES ($1, $2) ON CONFLICT (conclusion_id) DO UPDATE SET embedding = EXCLUDED.embedding",
            ).bind(conclusion_id).bind(&blob).execute(&self.pool).await?;
            if has_vec {
                let _ = sqlx::query("UPDATE conclusion_embeddings SET embedding_vec = $1::vector WHERE conclusion_id = $2")
                    .bind(&vec_lit).bind(conclusion_id).execute(&self.pool).await;
            }
            Ok(())
        })
    }

    fn conclusion_embedding(&self, conclusion_id: &str) -> Result<Option<Vec<f32>>> {
        self.block(async {
            let raw: Option<String> = sqlx::query_scalar("SELECT embedding FROM conclusion_embeddings WHERE conclusion_id = $1")
                .bind(conclusion_id).fetch_optional(&self.pool).await?;
            match raw {
                None => Ok(None),
                Some(s) => {
                    let v: Vec<f32> = serde_json::from_str(&s).map_err(|e| HonchoError::Storage(e.to_string()))?;
                    Ok(Some(v))
                }
            }
        })
    }

    fn set_queue_created_at(&self, id: i64, created_at: &str) -> Result<()> {
        self.block(async {
            let n = sqlx::query("UPDATE queue SET created_at = $1 WHERE id = $2")
                .bind(created_at).bind(id).execute(&self.pool).await?.rows_affected();
            if n == 0 { return Err(HonchoError::not_found(format!("queue {id}"))); }
            Ok(())
        })
    }
}
