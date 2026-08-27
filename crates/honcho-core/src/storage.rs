//! Storage trait plus SQLite (default) and optional Postgres backends.

use std::collections::HashMap;
use std::path::Path;
use std::sync::Mutex;

use chrono::{DateTime, Utc};
use rusqlite::{params, Connection, OptionalExtension};
use serde_json::{json, Value};

use crate::error::{HonchoError, Result};
use crate::types::*;

/// Python MessageCreate.content max_length + batch caps.
pub fn validate_message_contents(messages: &[MessageCreate]) -> Result<()> {
    if messages.is_empty() {
        return Err(HonchoError::invalid("messages must not be empty"));
    }
    if messages.len() > 100 {
        return Err(HonchoError::invalid("max 100 messages per batch"));
    }
    for m in messages {
        if m.content.trim().is_empty() {
            return Err(HonchoError::invalid("message content must not be empty"));
        }
        if m.content.chars().count() > MAX_MESSAGE_SIZE {
            return Err(HonchoError::invalid(format!(
                "String should have at most {MAX_MESSAGE_SIZE} characters"
            )));
        }
    }
    Ok(())
}

pub fn count_observers(peers: &HashMap<String, SessionPeerConfig>) -> i64 {
    peers
        .values()
        .filter(|c| c.observe_others == Some(true))
        .count() as i64
}

pub fn observer_limit_err(session_id: &str, extra: i64) -> HonchoError {
    // Python ObserverException: HTTP 400, string detail (not pydantic 422).
    HonchoError::bad_request(format!(
        "Cannot create session {session_id} with {extra} observers. Maximum allowed is {SESSION_OBSERVERS_LIMIT} observers per session. Observers are peers with 'observe_others' set to true."
    ))
}

pub fn enforce_observer_limit(session_id: &str, peers: &HashMap<String, SessionPeerConfig>) -> Result<()> {
    let n = count_observers(peers);
    if n > SESSION_OBSERVERS_LIMIT {
        return Err(observer_limit_err(session_id, n));
    }
    Ok(())
}

pub trait Storage: Send + Sync {
    fn get_or_create_workspace(&self, create: WorkspaceCreate) -> Result<Created<Workspace>>;
    fn get_workspace(&self, id: &str) -> Result<Workspace>;
    fn list_workspaces(&self, filters: Option<&Value>, page: i64, size: i64, reverse: bool) -> Result<Page<Workspace>>;
    fn update_workspace(&self, id: &str, update: WorkspaceUpdate) -> Result<Workspace>;
    fn delete_workspace(&self, id: &str) -> Result<()>;

    fn get_or_create_peer(&self, workspace_id: &str, create: PeerCreate) -> Result<Created<Peer>>;
    fn get_peer(&self, workspace_id: &str, id: &str) -> Result<Peer>;
    fn list_peers(&self, workspace_id: &str, filters: Option<&Value>, kind: Option<&str>, page: i64, size: i64, reverse: bool) -> Result<Page<Peer>>;
    fn update_peer(&self, workspace_id: &str, id: &str, update: PeerUpdate) -> Result<Peer>;

    fn get_or_create_session(&self, workspace_id: &str, create: SessionCreate) -> Result<Created<Session>>;
    fn get_session(&self, workspace_id: &str, id: &str) -> Result<Session>;
    /// Python: inactive (soft-deleted) sessions raise ResourceNotFoundException.
    fn require_active_session(&self, workspace_id: &str, id: &str) -> Result<Session> {
        let s = self.get_session(workspace_id, id)?;
        if !s.is_active {
            return Err(HonchoError::session_not_found(id, workspace_id));
        }
        Ok(s)
    }
    fn list_sessions(&self, workspace_id: &str, peer_id: Option<&str>, filters: Option<&Value>, page: i64, size: i64, reverse: bool) -> Result<Page<Session>>;
    fn update_session(&self, workspace_id: &str, id: &str, update: SessionUpdate) -> Result<Session>;
    fn delete_session(&self, workspace_id: &str, id: &str) -> Result<()>;
    /// Hard-delete a session and its messages / queue / conclusions (Python reconciler).
    fn purge_session(&self, workspace_id: &str, id: &str) -> Result<()>;
    fn clone_session(&self, workspace_id: &str, id: &str, up_to_message: Option<&str>) -> Result<Session>;

    fn add_session_peers(&self, workspace_id: &str, session_id: &str, peers: &HashMap<String, SessionPeerConfig>) -> Result<Session>;
    fn set_session_peers(&self, workspace_id: &str, session_id: &str, peers: &HashMap<String, SessionPeerConfig>) -> Result<Session>;
    fn remove_session_peers(&self, workspace_id: &str, session_id: &str, peer_ids: &[String]) -> Result<Session>;
    fn list_session_peers(&self, workspace_id: &str, session_id: &str, page: i64, size: i64) -> Result<Page<Peer>>;
    fn get_session_peer_config(&self, workspace_id: &str, session_id: &str, peer_id: &str) -> Result<SessionPeerConfig>;
    fn set_session_peer_config(&self, workspace_id: &str, session_id: &str, peer_id: &str, cfg: SessionPeerConfig) -> Result<SessionPeerConfig>;
    fn session_peer_ids(&self, workspace_id: &str, session_id: &str) -> Result<Vec<String>>;

    fn add_messages(&self, workspace_id: &str, session_id: &str, messages: Vec<MessageCreate>) -> Result<Vec<Message>>;
    fn list_messages(&self, workspace_id: &str, session_id: &str, filters: Option<&Value>, page: i64, size: i64, reverse: bool) -> Result<Page<Message>>;
    fn get_message(&self, workspace_id: &str, session_id: &str, message_id: &str) -> Result<Message>;
    fn update_message(&self, workspace_id: &str, session_id: &str, message_id: &str, update: MessageUpdate) -> Result<Message>;
    fn all_messages(&self, workspace_id: &str, session_id: Option<&str>, peer_id: Option<&str>) -> Result<Vec<Message>>;
    fn search_messages(&self, workspace_id: &str, query: &str, session_id: Option<&str>, peer_id: Option<&str>, limit: i64, session_allowlist: Option<&[String]>, filters: Option<&Value>) -> Result<Vec<Message>>;

    fn upsert_representation(&self, workspace_id: &str, observer_id: &str, observed_id: &str, session_id: Option<&str>, content: &str) -> Result<()>;
    fn get_representation(&self, workspace_id: &str, observer_id: &str, observed_id: &str, session_id: Option<&str>) -> Result<Option<String>>;

    fn set_peer_card(&self, workspace_id: &str, observer_id: &str, observed_id: &str, items: &[String]) -> Result<()>;
    fn get_peer_card(&self, workspace_id: &str, observer_id: &str, observed_id: &str) -> Result<Option<Vec<String>>>;

    fn add_conclusions(&self, workspace_id: &str, items: Vec<ConclusionCreate>) -> Result<Vec<Conclusion>>;
    fn list_conclusions(&self, workspace_id: &str, observer_id: Option<&str>, observed_id: Option<&str>, session_id: Option<&str>, page: i64, size: i64, reverse: bool) -> Result<Page<Conclusion>>;
    fn all_conclusions(&self, workspace_id: &str, observer_id: Option<&str>, observed_id: Option<&str>, session_id: Option<&str>) -> Result<Vec<Conclusion>>;
    fn delete_conclusion(&self, workspace_id: &str, id: &str) -> Result<()>;

    fn upsert_summary(&self, workspace_id: &str, session_id: &str, summary: &Summary) -> Result<()>;
    fn get_summary(&self, workspace_id: &str, session_id: &str, kind: &str) -> Result<Option<Summary>>;

    fn enqueue(&self, workspace_id: &str, session_id: Option<&str>, observer_id: Option<&str>, sender_id: Option<&str>, task_type: TaskType) -> Result<i64> {
        self.enqueue_with_payload(workspace_id, session_id, observer_id, sender_id, task_type, None)
    }
    fn enqueue_with_payload(&self, workspace_id: &str, session_id: Option<&str>, observer_id: Option<&str>, sender_id: Option<&str>, task_type: TaskType, payload: Option<&Value>) -> Result<i64> {
        self.enqueue_available(workspace_id, session_id, observer_id, sender_id, task_type, payload, None)
    }
    fn enqueue_available(&self, workspace_id: &str, session_id: Option<&str>, observer_id: Option<&str>, sender_id: Option<&str>, task_type: TaskType, payload: Option<&Value>, available_at: Option<DateTime<Utc>>) -> Result<i64>;
    fn pending_tasks(&self, limit: i64) -> Result<Vec<QueueTask>>;
    fn set_task_status(&self, id: i64, status: &str) -> Result<()>;
    fn queue_status(&self, workspace_id: &str, filter: &QueueFilter) -> Result<QueueStatus>;
    /// True if a matching task is pending or in_progress (including future `available_at`).
    fn has_unfinished_task(&self, workspace_id: &str, task_type: &str, observer_id: Option<&str>, sender_id: Option<&str>) -> Result<bool>;
    /// Python `cancel_dreams_for_observed`: drop pending dream rows for this observed peer.
    fn cancel_pending_dreams_for_observed(&self, workspace_id: &str, observed: &str) -> Result<i64>;
    /// Python `collection.internal_metadata["dream"]` (`last_dream_at`, `last_dream_document_count`).
    fn get_dream_meta(&self, workspace_id: &str, observer_id: &str, observed_id: &str) -> Result<Option<(String, i64)>>;
    fn set_dream_meta(&self, workspace_id: &str, observer_id: &str, observed_id: &str, last_dream_at: &str, last_dream_document_count: i64) -> Result<()>;

    fn upsert_message_embedding(&self, message_id: &str, embedding: &[f32]) -> Result<()>;
    fn message_embedding(&self, message_id: &str) -> Result<Option<Vec<f32>>>;
    fn search_messages_by_embedding(
        &self,
        workspace_id: &str,
        query_embedding: &[f32],
        session_id: Option<&str>,
        peer_id: Option<&str>,
        limit: i64,
        session_allowlist: Option<&[String]>,
        max_distance: Option<f64>,
        filters: Option<&Value>,
    ) -> Result<Option<Vec<Message>>> {
        let mut messages = self.all_messages(workspace_id, session_id, peer_id)?;
        if let Some(allow) = session_allowlist {
            let set: std::collections::HashSet<&str> = allow.iter().map(|s| s.as_str()).collect();
            messages.retain(|m| set.contains(m.session_id.as_str()));
        }
        messages = crate::filter::apply_messages(messages, filters)?;
        let mut scored: Vec<(f32, Message)> = Vec::new();
        for m in messages {
            let Some(emb) = self.message_embedding(&m.id)? else {
                continue;
            };
            let sim = crate::search::cosine_similarity(query_embedding, &emb);
            if let Some(max_d) = max_distance {
                let dist = 1.0 - sim as f64;
                if dist > max_d {
                    continue;
                }
            }
            scored.push((sim, m));
        }
        if scored.is_empty() {
            return Ok(None);
        }
        scored.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
        Ok(Some(
            scored
                .into_iter()
                .take(limit.max(1) as usize)
                .map(|(_, m)| m)
                .collect(),
        ))
    }

    fn upsert_conclusion_embedding(&self, conclusion_id: &str, embedding: &[f32]) -> Result<()>;
    fn conclusion_embedding(&self, conclusion_id: &str) -> Result<Option<Vec<f32>>>;
    fn search_conclusions_by_embedding(
        &self,
        workspace_id: &str,
        query_embedding: &[f32],
        observer_id: Option<&str>,
        observed_id: Option<&str>,
        session_id: Option<&str>,
        limit: i64,
        max_distance: Option<f64>,
        filters: Option<&Value>,
    ) -> Result<Option<Vec<Conclusion>>> {
        let mut items = self.all_conclusions(workspace_id, observer_id, observed_id, session_id)?;
        items = crate::filter::apply_conclusions(items, filters)?;
        let mut scored: Vec<(f32, Conclusion)> = Vec::new();
        for c in items {
            let Some(emb) = self.conclusion_embedding(&c.id)? else {
                continue;
            };
            let sim = crate::search::cosine_similarity(query_embedding, &emb);
            if let Some(max_d) = max_distance {
                let dist = 1.0 - sim as f64;
                if dist > max_d {
                    continue;
                }
            }
            scored.push((sim, c));
        }
        if scored.is_empty() {
            return Ok(None);
        }
        scored.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
        Ok(Some(
            scored
                .into_iter()
                .take(limit.max(1) as usize)
                .map(|(_, c)| c)
                .collect(),
        ))
    }

    /// Test/age-flush helper: rewrite a queue row's created_at.
    fn set_queue_created_at(&self, id: i64, created_at: &str) -> Result<()>;

    fn get_or_create_scope(&self, workspace_id: &str, create: ScopeCreate) -> Result<Created<Scope>>;
    fn list_scopes(&self, workspace_id: &str, page: i64, size: i64, reverse: bool) -> Result<Page<Scope>>;
    fn get_scope(&self, workspace_id: &str, id: &str) -> Result<Scope>;
    fn add_sessions_to_scope(&self, workspace_id: &str, scope_id: &str, session_ids: &[String]) -> Result<()>;
    fn remove_session_from_scope(&self, workspace_id: &str, scope_id: &str, session_id: &str) -> Result<()>;
    fn list_scope_sessions(&self, workspace_id: &str, scope_id: &str, page: i64, size: i64, reverse: bool) -> Result<Page<Session>>;
    fn scope_status(&self, workspace_id: &str, scope_id: &str) -> Result<ScopeStatus>;
    fn set_scope_backfill_status(&self, workspace_id: &str, scope_id: &str, session_id: &str, state: &str, docs_copied: i64) -> Result<()>;
    fn clear_scope_backfill_status(&self, workspace_id: &str, scope_id: &str, session_id: &str) -> Result<()>;
    fn resolve_scope_sessions(&self, workspace_id: &str, scope_names: &[String]) -> Result<Vec<String>>;

    fn get_or_create_webhook(&self, workspace_id: &str, create: WebhookEndpointCreate) -> Result<Created<WebhookEndpoint>>;
    fn list_webhooks(&self, workspace_id: &str, page: i64, size: i64) -> Result<Page<WebhookEndpoint>>;
    fn delete_webhook(&self, workspace_id: &str, id: &str) -> Result<()>;
}

pub struct SqliteStore {
    conn: Mutex<Connection>,
}

impl SqliteStore {
    pub fn open_path(path: impl AsRef<Path>) -> Result<Self> {
        let conn = Connection::open(path.as_ref())?;
        Self::from_connection(conn)
    }

    pub fn memory() -> Result<Self> {
        let conn = Connection::open_in_memory()?;
        Self::from_connection(conn)
    }

    fn from_connection(conn: Connection) -> Result<Self> {
        conn.execute_batch(
            r#"
            PRAGMA foreign_keys = ON;
            PRAGMA journal_mode = WAL;
            PRAGMA busy_timeout = 5000;
            "#,
        )?;
        migrate(&conn)?;
        Ok(Self {
            conn: Mutex::new(conn),
        })
    }

    fn lock(&self) -> Result<std::sync::MutexGuard<'_, Connection>> {
        self.conn
            .lock()
            .map_err(|e| HonchoError::Storage(format!("mutex poisoned: {e}")))
    }
}

pub(crate) fn migrate(conn: &Connection) -> Result<()> {
    conn.execute_batch(
        r#"
        CREATE TABLE IF NOT EXISTS workspaces (
            id TEXT PRIMARY KEY,
            metadata TEXT NOT NULL DEFAULT '{}',
            configuration TEXT NOT NULL DEFAULT '{}',
            created_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS peers (
            workspace_id TEXT NOT NULL,
            id TEXT NOT NULL,
            metadata TEXT NOT NULL DEFAULT '{}',
            configuration TEXT NOT NULL DEFAULT '{}',
            created_at TEXT NOT NULL,
            PRIMARY KEY (workspace_id, id),
            FOREIGN KEY (workspace_id) REFERENCES workspaces(id) ON DELETE CASCADE
        );
        CREATE TABLE IF NOT EXISTS sessions (
            workspace_id TEXT NOT NULL,
            id TEXT NOT NULL,
            is_active INTEGER NOT NULL DEFAULT 1,
            metadata TEXT NOT NULL DEFAULT '{}',
            configuration TEXT NOT NULL DEFAULT '{}',
            created_at TEXT NOT NULL,
            pk TEXT,
            PRIMARY KEY (workspace_id, id),
            FOREIGN KEY (workspace_id) REFERENCES workspaces(id) ON DELETE CASCADE
        );
        CREATE TABLE IF NOT EXISTS session_peers (
            workspace_id TEXT NOT NULL,
            session_id TEXT NOT NULL,
            peer_id TEXT NOT NULL,
            observe_me INTEGER,
            observe_others INTEGER,
            PRIMARY KEY (workspace_id, session_id, peer_id)
        );
        CREATE TABLE IF NOT EXISTS messages (
            id TEXT PRIMARY KEY,
            workspace_id TEXT NOT NULL,
            session_id TEXT NOT NULL,
            peer_id TEXT NOT NULL,
            content TEXT NOT NULL,
            metadata TEXT NOT NULL DEFAULT '{}',
            created_at TEXT NOT NULL,
            token_count INTEGER NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_messages_session ON messages(workspace_id, session_id, created_at);
        CREATE TABLE IF NOT EXISTS conclusions (
            id TEXT PRIMARY KEY,
            workspace_id TEXT NOT NULL,
            observer_id TEXT NOT NULL,
            observed_id TEXT NOT NULL,
            session_id TEXT,
            content TEXT NOT NULL,
            level TEXT NOT NULL DEFAULT 'explicit',
            created_at TEXT NOT NULL,
            times_derived INTEGER NOT NULL DEFAULT 1,
            metadata TEXT NOT NULL DEFAULT '{}'
        );
        CREATE INDEX IF NOT EXISTS idx_conclusions_obs ON conclusions(workspace_id, observer_id, observed_id);
        CREATE TABLE IF NOT EXISTS representations (
            workspace_id TEXT NOT NULL,
            observer_id TEXT NOT NULL,
            observed_id TEXT NOT NULL,
            session_id TEXT NOT NULL DEFAULT '',
            content TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            PRIMARY KEY (workspace_id, observer_id, observed_id, session_id)
        );
        CREATE TABLE IF NOT EXISTS peer_cards (
            workspace_id TEXT NOT NULL,
            observer_id TEXT NOT NULL,
            observed_id TEXT NOT NULL,
            items TEXT NOT NULL,
            PRIMARY KEY (workspace_id, observer_id, observed_id)
        );
        CREATE TABLE IF NOT EXISTS summaries (
            workspace_id TEXT NOT NULL,
            session_id TEXT NOT NULL,
            summary_type TEXT NOT NULL,
            content TEXT NOT NULL,
            message_id TEXT NOT NULL,
            created_at TEXT NOT NULL,
            token_count INTEGER NOT NULL,
            PRIMARY KEY (workspace_id, session_id, summary_type)
        );
        CREATE TABLE IF NOT EXISTS queue (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            workspace_id TEXT NOT NULL,
            session_id TEXT,
            observer_id TEXT,
            sender_id TEXT,
            task_type TEXT NOT NULL,
            status TEXT NOT NULL,
            created_at TEXT NOT NULL,
            completed_at TEXT,
            payload TEXT NOT NULL DEFAULT '{}',
            available_at TEXT
        );
        CREATE INDEX IF NOT EXISTS idx_queue_status ON queue(status, workspace_id);
        CREATE TABLE IF NOT EXISTS scopes (
            workspace_id TEXT NOT NULL,
            id TEXT NOT NULL,
            metadata TEXT NOT NULL DEFAULT '{}',
            created_at TEXT NOT NULL,
            PRIMARY KEY (workspace_id, id)
        );
        CREATE TABLE IF NOT EXISTS scope_sessions (
            workspace_id TEXT NOT NULL,
            scope_id TEXT NOT NULL,
            session_id TEXT NOT NULL,
            created_at TEXT NOT NULL,
            PRIMARY KEY (workspace_id, scope_id, session_id)
        );
        CREATE TABLE IF NOT EXISTS scope_backfill (
            workspace_id TEXT NOT NULL,
            scope_id TEXT NOT NULL,
            session_id TEXT NOT NULL,
            state TEXT NOT NULL,
            docs_copied INTEGER NOT NULL DEFAULT 0,
            updated_at TEXT NOT NULL,
            PRIMARY KEY (workspace_id, scope_id, session_id)
        );
        CREATE TABLE IF NOT EXISTS dream_meta (
            workspace_id TEXT NOT NULL,
            observer_id TEXT NOT NULL,
            observed_id TEXT NOT NULL,
            last_dream_at TEXT NOT NULL,
            last_dream_document_count INTEGER NOT NULL DEFAULT 0,
            PRIMARY KEY (workspace_id, observer_id, observed_id)
        );
        CREATE TABLE IF NOT EXISTS webhooks (
            id TEXT PRIMARY KEY,
            workspace_id TEXT NOT NULL,
            url TEXT NOT NULL,
            created_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS message_embeddings (
            message_id TEXT PRIMARY KEY,
            embedding TEXT NOT NULL,
            FOREIGN KEY (message_id) REFERENCES messages(id) ON DELETE CASCADE
        );
        CREATE TABLE IF NOT EXISTS conclusion_embeddings (
            conclusion_id TEXT PRIMARY KEY,
            embedding TEXT NOT NULL,
            FOREIGN KEY (conclusion_id) REFERENCES conclusions(id) ON DELETE CASCADE
        );
        "#,
    )?;
    let _ = conn.execute("ALTER TABLE peers ADD COLUMN is_scope INTEGER NOT NULL DEFAULT 0", []);
    let _ = conn.execute("ALTER TABLE queue ADD COLUMN payload TEXT NOT NULL DEFAULT '{}'", []);
    let _ = conn.execute("ALTER TABLE queue ADD COLUMN available_at TEXT", []);
    let _ = conn.execute("ALTER TABLE peer_cards ADD COLUMN updated_at TEXT", []);
    let _ = conn.execute("ALTER TABLE conclusions ADD COLUMN times_derived INTEGER NOT NULL DEFAULT 1", []);
    let _ = conn.execute("ALTER TABLE conclusions ADD COLUMN metadata TEXT NOT NULL DEFAULT '{}'", []);
    let _ = conn.execute("ALTER TABLE sessions ADD COLUMN pk TEXT", []);
    let _ = conn.execute_batch(
        r#"
        CREATE VIRTUAL TABLE IF NOT EXISTS messages_fts USING fts5(
            content,
            message_id UNINDEXED,
            workspace_id UNINDEXED,
            session_id UNINDEXED,
            peer_id UNINDEXED,
            tokenize = 'porter'
        );
        "#,
    );
    Ok(())
}

pub(crate) fn parse_dt(s: &str) -> Result<DateTime<Utc>> {
    DateTime::parse_from_rfc3339(s)
        .map(|d| d.with_timezone(&Utc))
        .map_err(|e| HonchoError::Storage(format!("bad datetime {s}: {e}")))
}

pub(crate) fn json_default(v: Option<Value>) -> String {
    v.unwrap_or_else(|| json!({})).to_string()
}

pub(crate) fn parse_json(s: &str) -> Value {
    serde_json::from_str(s).unwrap_or_else(|_| json!({}))
}

pub(crate) fn order_sql(reverse: bool) -> &'static str {
    if reverse {
        "created_at DESC, id DESC"
    } else {
        "created_at ASC, id ASC"
    }
}

#[allow(dead_code)]
pub(crate) fn id_filter(filters: Option<&Value>) -> Option<String> {
    filters
        .and_then(|v| v.get("id"))
        .and_then(|v| v.as_str())
        .map(|s| s.to_string())
}

fn workspace_from_row(row: &rusqlite::Row<'_>) -> rusqlite::Result<Workspace> {
    Ok(Workspace {
        id: row.get(0)?,
        metadata: parse_json(&row.get::<_, String>(1)?),
        configuration: parse_json(&row.get::<_, String>(2)?),
        created_at: parse_dt(&row.get::<_, String>(3)?).unwrap_or_else(|_| Utc::now()),
    })
}

fn peer_from_row(row: &rusqlite::Row<'_>) -> rusqlite::Result<Peer> {
    Ok(Peer {
        workspace_id: row.get(0)?,
        id: row.get(1)?,
        metadata: parse_json(&row.get::<_, String>(2)?),
        configuration: parse_json(&row.get::<_, String>(3)?),
        created_at: parse_dt(&row.get::<_, String>(4)?).unwrap_or_else(|_| Utc::now()),
    })
}

fn session_from_row(row: &rusqlite::Row<'_>) -> rusqlite::Result<Session> {
    let is_active: i64 = row.get(2)?;
    Ok(Session {
        workspace_id: row.get(0)?,
        id: row.get(1)?,
        is_active: is_active != 0,
        metadata: parse_json(&row.get::<_, String>(3)?),
        configuration: parse_json(&row.get::<_, String>(4)?),
        created_at: parse_dt(&row.get::<_, String>(5)?).unwrap_or_else(|_| Utc::now()),
    })
}

fn message_from_row(row: &rusqlite::Row<'_>) -> rusqlite::Result<Message> {
    Ok(Message {
        id: row.get(0)?,
        workspace_id: row.get(1)?,
        session_id: row.get(2)?,
        peer_id: row.get(3)?,
        content: row.get(4)?,
        metadata: parse_json(&row.get::<_, String>(5)?),
        created_at: parse_dt(&row.get::<_, String>(6)?).unwrap_or_else(|_| Utc::now()),
        token_count: row.get(7)?,
    })
}

/// SQLite LIKE is ASCII case-insensitive (Python ILIKE coverage for this path).
const SQLITE_LIKE_ESCAPE_SQL: &str = " ESCAPE '\\'";

fn sqlite_search_messages(
    conn: &Connection,
    workspace_id: &str,
    query: &str,
    session_id: Option<&str>,
    peer_id: Option<&str>,
) -> Result<Vec<Message>> {
    let like = format!("%{}%", crate::search::escape_ilike_pattern(query));
    if crate::search::has_fts_special_chars(query) {
        return sqlite_ilike_messages(conn, workspace_id, &like, session_id, peer_id);
    }
    let match_q = crate::search::sanitize_fts5_match(query);
    let fts = match match_q.as_deref() {
        Some(mq) => match sqlite_fts_messages(conn, workspace_id, mq, session_id, peer_id) {
            Ok(rows) => rows,
            Err(_) => Vec::new(),
        },
        None => Vec::new(),
    };
    let ilike = sqlite_ilike_messages(conn, workspace_id, &like, session_id, peer_id)?;
    let mut seen: std::collections::HashSet<String> = fts.iter().map(|m| m.id.clone()).collect();
    let mut out = fts;
    for m in ilike {
        if seen.insert(m.id.clone()) {
            out.push(m);
        }
    }
    Ok(out)
}

fn sqlite_ilike_messages(
    conn: &Connection,
    workspace_id: &str,
    like: &str,
    session_id: Option<&str>,
    peer_id: Option<&str>,
) -> Result<Vec<Message>> {
    let mut sql = format!(
        "SELECT id, workspace_id, session_id, peer_id, content, metadata, created_at, token_count          FROM messages WHERE workspace_id = ?1 AND content LIKE ?2{SQLITE_LIKE_ESCAPE_SQL}"
    );
    if session_id.is_some() {
        sql.push_str(" AND session_id = ?3");
    }
    if peer_id.is_some() {
        sql.push_str(if session_id.is_some() {
            " AND peer_id = ?4"
        } else {
            " AND peer_id = ?3"
        });
    }
    sql.push_str(" ORDER BY created_at DESC, id DESC");
    let mut stmt = conn.prepare(&sql)?;
    let rows = match (session_id, peer_id) {
        (Some(s), Some(p)) => stmt
            .query_map(params![workspace_id, like, s, p], message_from_row)?
            .collect::<std::result::Result<Vec<_>, _>>()?,
        (Some(s), None) => stmt
            .query_map(params![workspace_id, like, s], message_from_row)?
            .collect::<std::result::Result<Vec<_>, _>>()?,
        (None, Some(p)) => stmt
            .query_map(params![workspace_id, like, p], message_from_row)?
            .collect::<std::result::Result<Vec<_>, _>>()?,
        (None, None) => stmt
            .query_map(params![workspace_id, like], message_from_row)?
            .collect::<std::result::Result<Vec<_>, _>>()?,
    };
    Ok(rows)
}

fn sqlite_fts_messages(
    conn: &Connection,
    workspace_id: &str,
    match_q: &str,
    session_id: Option<&str>,
    peer_id: Option<&str>,
) -> Result<Vec<Message>> {
    let mut sql = String::from(
        "SELECT m.id, m.workspace_id, m.session_id, m.peer_id, m.content, m.metadata, m.created_at, m.token_count          FROM messages_fts          JOIN messages m ON m.id = messages_fts.message_id          WHERE messages_fts MATCH ?1 AND m.workspace_id = ?2",
    );
    if session_id.is_some() {
        sql.push_str(" AND m.session_id = ?3");
    }
    if peer_id.is_some() {
        sql.push_str(if session_id.is_some() {
            " AND m.peer_id = ?4"
        } else {
            " AND m.peer_id = ?3"
        });
    }
    sql.push_str(" ORDER BY bm25(messages_fts) ASC, m.created_at DESC, m.id DESC");
    let mut stmt = conn.prepare(&sql)?;
    let rows = match (session_id, peer_id) {
        (Some(s), Some(p)) => stmt
            .query_map(params![match_q, workspace_id, s, p], message_from_row)?
            .collect::<std::result::Result<Vec<_>, _>>()?,
        (Some(s), None) => stmt
            .query_map(params![match_q, workspace_id, s], message_from_row)?
            .collect::<std::result::Result<Vec<_>, _>>()?,
        (None, Some(p)) => stmt
            .query_map(params![match_q, workspace_id, p], message_from_row)?
            .collect::<std::result::Result<Vec<_>, _>>()?,
        (None, None) => stmt
            .query_map(params![match_q, workspace_id], message_from_row)?
            .collect::<std::result::Result<Vec<_>, _>>()?,
    };
    Ok(rows)
}

fn conclusion_from_row(row: &rusqlite::Row<'_>) -> rusqlite::Result<Conclusion> {
    Ok(Conclusion {
        id: row.get(0)?,
        workspace_id: row.get(1)?,
        observer_id: row.get(2)?,
        observed_id: row.get(3)?,
        session_id: row.get(4)?,
        content: row.get(5)?,
        level: row.get(6)?,
        created_at: parse_dt(&row.get::<_, String>(7)?).unwrap_or_else(|_| Utc::now()),
        times_derived: row.get::<_, i64>(8).unwrap_or(1),
        metadata: parse_json(&row.get::<_, String>(9).unwrap_or_else(|_| "{}".into())),
    })
}

impl Storage for SqliteStore {
    fn get_or_create_workspace(&self, create: WorkspaceCreate) -> Result<Created<Workspace>> {
        let conn = self.lock()?;
        if let Some(existing) = conn
            .query_row(
                "SELECT id, metadata, configuration, created_at FROM workspaces WHERE id = ?1",
                params![create.id],
                workspace_from_row,
            )
            .optional()?
        {
            return Ok(Created::new(existing, false));
        }
        let created = now();
        conn.execute(
            "INSERT INTO workspaces (id, metadata, configuration, created_at) VALUES (?1, ?2, ?3, ?4)",
            params![
                create.id,
                json_default(create.metadata),
                json_default(create.configuration),
                format_timestamp(&created)
            ],
        )?;
        drop(conn);
        Ok(Created::new(self.get_workspace(&create.id)?, true))
    }

    fn get_workspace(&self, id: &str) -> Result<Workspace> {
        let conn = self.lock()?;
        conn.query_row(
            "SELECT id, metadata, configuration, created_at FROM workspaces WHERE id = ?1",
            params![id],
            workspace_from_row,
        )
        .optional()?
        .ok_or_else(|| HonchoError::not_found(format!("workspace {id}")))
    }

    fn list_workspaces(&self, filters: Option<&Value>, page: i64, size: i64, reverse: bool) -> Result<Page<Workspace>> {
        let conn = self.lock()?;
        let mut stmt = conn.prepare(&format!(
            "SELECT id, metadata, configuration, created_at FROM workspaces ORDER BY {}",
            order_sql(reverse)
        ))?;
        let items = stmt
            .query_map([], workspace_from_row)?
            .collect::<std::result::Result<Vec<_>, _>>()?;
        drop(stmt);
        drop(conn);
        let items = crate::filter::apply_workspaces(items, filters)?;
        Ok(Page::from_vec(items, page, size))
    }

    fn update_workspace(&self, id: &str, update: WorkspaceUpdate) -> Result<Workspace> {
        let current = self.get_workspace(id)?;
        let conn = self.lock()?;
        let metadata = update.metadata.unwrap_or(current.metadata);
        let configuration = update.configuration.unwrap_or(current.configuration);
        conn.execute(
            "UPDATE workspaces SET metadata = ?1, configuration = ?2 WHERE id = ?3",
            params![metadata.to_string(), configuration.to_string(), id],
        )?;
        drop(conn);
        self.get_workspace(id)
    }

    fn delete_workspace(&self, id: &str) -> Result<()> {
        let conn = self.lock()?;
        let exists: i64 = conn.query_row(
            "SELECT COUNT(*) FROM workspaces WHERE id = ?1",
            params![id],
            |r| r.get(0),
        )?;
        if exists == 0 {
            return Err(HonchoError::not_found(format!("workspace {id}")));
        }
        let active: i64 = conn.query_row(
            "SELECT COUNT(*) FROM sessions WHERE workspace_id = ?1 AND is_active = 1",
            params![id],
            |r| r.get(0),
        )?;
        if active > 0 {
            return Err(HonchoError::Conflict(format!(
                "Cannot delete workspace '{id}': active session(s) remain. Delete all sessions first."
            )));
        }
        // messages / queue / representations have no FK cascade — wipe them explicitly
        let _ = conn.execute("DELETE FROM messages_fts WHERE workspace_id = ?1", params![id]);
        conn.execute("DELETE FROM messages WHERE workspace_id = ?1", params![id])?;
        conn.execute("DELETE FROM session_peers WHERE workspace_id = ?1", params![id])?;
        conn.execute("DELETE FROM conclusions WHERE workspace_id = ?1", params![id])?;
        conn.execute("DELETE FROM representations WHERE workspace_id = ?1", params![id])?;
        conn.execute("DELETE FROM peer_cards WHERE workspace_id = ?1", params![id])?;
        conn.execute("DELETE FROM summaries WHERE workspace_id = ?1", params![id])?;
        conn.execute("DELETE FROM queue WHERE workspace_id = ?1", params![id])?;
        conn.execute("DELETE FROM dream_meta WHERE workspace_id = ?1", params![id])?;
        conn.execute("DELETE FROM scope_sessions WHERE workspace_id = ?1", params![id])?;
        conn.execute("DELETE FROM scopes WHERE workspace_id = ?1", params![id])?;
        conn.execute("DELETE FROM webhooks WHERE workspace_id = ?1", params![id])?;
        conn.execute("DELETE FROM sessions WHERE workspace_id = ?1", params![id])?;
        conn.execute("DELETE FROM peers WHERE workspace_id = ?1", params![id])?;
        conn.execute("DELETE FROM workspaces WHERE id = ?1", params![id])?;
        Ok(())
    }

    fn get_or_create_peer(&self, workspace_id: &str, create: PeerCreate) -> Result<Created<Peer>> {
        self.get_or_create_workspace(WorkspaceCreate {
            id: workspace_id.to_string(),
            metadata: None,
            configuration: None,
        })?;
        let conn = self.lock()?;
        if let Some(existing) = conn
            .query_row(
                "SELECT workspace_id, id, metadata, configuration, created_at FROM peers WHERE workspace_id = ?1 AND id = ?2",
                params![workspace_id, create.id],
                peer_from_row,
            )
            .optional()?
        {
            return Ok(Created::new(existing, false));
        }
        let created = now();
        conn.execute(
            "INSERT INTO peers (workspace_id, id, metadata, configuration, created_at, is_scope) VALUES (?1, ?2, ?3, ?4, ?5, 0)",
            params![
                workspace_id,
                create.id,
                json_default(create.metadata),
                json_default(create.configuration),
                format_timestamp(&created)
            ],
        )?;
        drop(conn);
        Ok(Created::new(self.get_peer(workspace_id, &create.id)?, true))
    }

    fn get_peer(&self, workspace_id: &str, id: &str) -> Result<Peer> {
        let conn = self.lock()?;
        conn.query_row(
            "SELECT workspace_id, id, metadata, configuration, created_at FROM peers WHERE workspace_id = ?1 AND id = ?2",
            params![workspace_id, id],
            peer_from_row,
        )
        .optional()?
        .ok_or_else(|| HonchoError::not_found(format!("peer {id}")))
    }

    fn list_peers(&self, workspace_id: &str, filters: Option<&Value>, kind: Option<&str>, page: i64, size: i64, reverse: bool) -> Result<Page<Peer>> {
        let conn = self.lock()?;
        let kind_sql = match kind {
            Some("scope") => " AND COALESCE(is_scope, 0) = 1",
            Some("all") => "",
            _ => " AND COALESCE(is_scope, 0) = 0",
        };
        let sql = format!(
            "SELECT workspace_id, id, metadata, configuration, created_at FROM peers WHERE workspace_id = ?1{kind_sql} ORDER BY {}",
            order_sql(reverse)
        );
        let mut stmt = conn.prepare(&sql)?;
        let items = stmt
            .query_map(params![workspace_id], peer_from_row)?
            .collect::<std::result::Result<Vec<_>, _>>()?;
        drop(stmt);
        drop(conn);
        let items = crate::filter::apply_peers(items, filters)?;
        Ok(Page::from_vec(items, page, size))
    }

    fn update_peer(&self, workspace_id: &str, id: &str, update: PeerUpdate) -> Result<Peer> {
        let current = self.get_peer(workspace_id, id)?;
        let conn = self.lock()?;
        let metadata = update.metadata.unwrap_or(current.metadata);
        let configuration = update.configuration.unwrap_or(current.configuration);
        conn.execute(
            "UPDATE peers SET metadata = ?1, configuration = ?2 WHERE workspace_id = ?3 AND id = ?4",
            params![metadata.to_string(), configuration.to_string(), workspace_id, id],
        )?;
        drop(conn);
        self.get_peer(workspace_id, id)
    }

    fn get_or_create_session(&self, workspace_id: &str, create: SessionCreate) -> Result<Created<Session>> {
        self.get_or_create_workspace(WorkspaceCreate {
            id: workspace_id.to_string(),
            metadata: None,
            configuration: None,
        })?;
        let peers = create.peers.clone();
        let scopes = create.scopes.clone();
        if let Some(ref peers) = peers {
            enforce_observer_limit(&create.id, peers)?;
        }
        let conn = self.lock()?;
        let existing = conn
            .query_row(
                "SELECT workspace_id, id, is_active, metadata, configuration, created_at FROM sessions WHERE workspace_id = ?1 AND id = ?2",
                params![workspace_id, create.id],
                session_from_row,
            )
            .optional()?;
        if let Some(ref s) = existing {
            if !s.is_active {
                return Err(HonchoError::session_not_found(&create.id, workspace_id));
            }
        }
        let was_created = existing.is_none();
        if was_created {
            let created = now();
            let pk = new_id("sess");
            conn.execute(
                "INSERT INTO sessions (workspace_id, id, is_active, metadata, configuration, created_at, pk) VALUES (?1, ?2, 1, ?3, ?4, ?5, ?6)",
                params![
                    workspace_id,
                    create.id,
                    json_default(create.metadata),
                    json_default(create.configuration),
                    format_timestamp(&created),
                    pk
                ],
            )?;
        }
        drop(conn);
        if let Some(peers) = peers {
            self.add_session_peers(workspace_id, &create.id, &peers)?;
        }
        if was_created {
            if let Some(scopes) = scopes {
                for scope_name in scopes {
                    self.get_or_create_scope(
                        workspace_id,
                        ScopeCreate {
                            id: scope_name.clone(),
                            metadata: None,
                        },
                    )?;
                    self.add_sessions_to_scope(workspace_id, &scope_name, &[create.id.clone()])?;
                }
            }
        }
        Ok(Created::new(self.get_session(workspace_id, &create.id)?, was_created))
    }

    fn get_session(&self, workspace_id: &str, id: &str) -> Result<Session> {
        let conn = self.lock()?;
        conn.query_row(
            "SELECT workspace_id, id, is_active, metadata, configuration, created_at FROM sessions WHERE workspace_id = ?1 AND id = ?2",
            params![workspace_id, id],
            session_from_row,
        )
        .optional()?
        .ok_or_else(|| HonchoError::not_found(format!("session {id}")))
    }

    fn list_sessions(
        &self,
        workspace_id: &str,
        peer_id: Option<&str>,
        filters: Option<&Value>,
        page: i64,
        size: i64,
        reverse: bool,
    ) -> Result<Page<Session>> {
        let conn = self.lock()?;
        let sql = if peer_id.is_some() {
            format!(
                "SELECT s.workspace_id, s.id, s.is_active, s.metadata, s.configuration, s.created_at FROM sessions s JOIN session_peers sp ON s.workspace_id = sp.workspace_id AND s.id = sp.session_id WHERE s.workspace_id = ?1 AND sp.peer_id = ?2 AND s.is_active = 1 ORDER BY s.{}",
                order_sql(reverse)
            )
        } else {
            format!(
                "SELECT workspace_id, id, is_active, metadata, configuration, created_at FROM sessions WHERE workspace_id = ?1 AND is_active = 1 ORDER BY {}",
                order_sql(reverse)
            )
        };
        let mut stmt = conn.prepare(&sql)?;
        let items = if let Some(peer) = peer_id {
            stmt.query_map(params![workspace_id, peer], session_from_row)?
                .collect::<std::result::Result<Vec<_>, _>>()?
        } else {
            stmt.query_map(params![workspace_id], session_from_row)?
                .collect::<std::result::Result<Vec<_>, _>>()?
        };
        drop(stmt);
        drop(conn);
        let items = crate::filter::apply_sessions(items, filters)?;
        Ok(Page::from_vec(items, page, size))
    }

    fn update_session(&self, workspace_id: &str, id: &str, update: SessionUpdate) -> Result<Session> {
        let current = self.require_active_session(workspace_id, id)?;
        let conn = self.lock()?;
        let metadata = update.metadata.unwrap_or(current.metadata);
        let configuration = update.configuration.unwrap_or(current.configuration);
        conn.execute(
            "UPDATE sessions SET metadata = ?1, configuration = ?2 WHERE workspace_id = ?3 AND id = ?4",
            params![metadata.to_string(), configuration.to_string(), workspace_id, id],
        )?;
        drop(conn);
        self.get_session(workspace_id, id)
    }

    fn delete_session(&self, workspace_id: &str, id: &str) -> Result<()> {
        let conn = self.lock()?;
        let exists: i64 = conn.query_row(
            "SELECT COUNT(*) FROM sessions WHERE workspace_id = ?1 AND id = ?2",
            params![workspace_id, id],
            |r| r.get(0),
        )?;
        if exists == 0 {
            return Err(HonchoError::not_found(format!("session {id}")));
        }
        // Python marks inactive immediately and deletes data asynchronously.
        conn.execute(
            "UPDATE sessions SET is_active = 0 WHERE workspace_id = ?1 AND id = ?2",
            params![workspace_id, id],
        )?;
        Ok(())
    }

    fn purge_session(&self, workspace_id: &str, id: &str) -> Result<()> {
        let conn = self.lock()?;
        let exists: i64 = conn.query_row(
            "SELECT COUNT(*) FROM sessions WHERE workspace_id = ?1 AND id = ?2",
            params![workspace_id, id],
            |r| r.get(0),
        )?;
        if exists == 0 {
            return Ok(());
        }
        let _ = conn.execute(
            "DELETE FROM messages_fts WHERE workspace_id = ?1 AND session_id = ?2",
            params![workspace_id, id],
        );
        conn.execute(
            "DELETE FROM messages WHERE workspace_id = ?1 AND session_id = ?2",
            params![workspace_id, id],
        )?;
        conn.execute(
            "DELETE FROM session_peers WHERE workspace_id = ?1 AND session_id = ?2",
            params![workspace_id, id],
        )?;
        conn.execute(
            "DELETE FROM conclusions WHERE workspace_id = ?1 AND session_id = ?2",
            params![workspace_id, id],
        )?;
        conn.execute(
            "DELETE FROM representations WHERE workspace_id = ?1 AND session_id = ?2",
            params![workspace_id, id],
        )?;
        conn.execute(
            "DELETE FROM summaries WHERE workspace_id = ?1 AND session_id = ?2",
            params![workspace_id, id],
        )?;
        conn.execute(
            "DELETE FROM queue WHERE workspace_id = ?1 AND session_id = ?2",
            params![workspace_id, id],
        )?;
        conn.execute(
            "DELETE FROM scope_sessions WHERE workspace_id = ?1 AND session_id = ?2",
            params![workspace_id, id],
        )?;
        conn.execute(
            "DELETE FROM sessions WHERE workspace_id = ?1 AND id = ?2",
            params![workspace_id, id],
        )?;
        Ok(())
    }

    fn clone_session(&self, workspace_id: &str, id: &str, up_to_message: Option<&str>) -> Result<Session> {
        let src = self.require_active_session(workspace_id, id)?;
        if let Some(mid) = up_to_message {
            self.get_message(workspace_id, id, mid).map_err(|_| {
                HonchoError::not_found("Session not found")
            })?;
        }
        let new_id = new_id("ses");
        let created = self.get_or_create_session(
            workspace_id,
            SessionCreate {
                id: new_id.clone(),
                metadata: Some(src.metadata),
                configuration: Some(src.configuration),
                peers: None,
                scopes: None,
            },
        )?;
        let created = created.resource;
        let peers = {
            let conn = self.lock()?;
            let mut stmt = conn.prepare(
                "SELECT peer_id, observe_me, observe_others FROM session_peers WHERE workspace_id = ?1 AND session_id = ?2",
            )?;
            let rows = stmt
                .query_map(params![workspace_id, id], |r| {
                    Ok((
                        r.get::<_, String>(0)?,
                        r.get::<_, Option<i64>>(1)?,
                        r.get::<_, Option<i64>>(2)?,
                    ))
                })?
                .collect::<std::result::Result<Vec<_>, _>>()?;
            rows
        };
        let mut map = HashMap::new();
        for (pid, om, oo) in peers {
            map.insert(
                pid,
                SessionPeerConfig {
                    observe_me: om.map(|v| v != 0),
                    observe_others: oo.map(|v| v != 0),
                },
            );
        }
        if !map.is_empty() {
            self.add_session_peers(workspace_id, &created.id, &map)?;
        }
        let messages = self.all_messages(workspace_id, Some(id), None)?;
        let mut batch = Vec::new();
        for m in messages {
            batch.push(MessageCreate {
                content: m.content,
                peer_id: m.peer_id,
                metadata: Some(m.metadata),
                configuration: None,
                created_at: Some(m.created_at),
            });
            if up_to_message.is_some() && up_to_message == Some(m.id.as_str()) {
                break;
            }
        }
        if !batch.is_empty() {
            self.add_messages(workspace_id, &created.id, batch)?;
        }
        self.get_session(workspace_id, &created.id)
    }

    fn add_session_peers(
        &self,
        workspace_id: &str,
        session_id: &str,
        peers: &HashMap<String, SessionPeerConfig>,
    ) -> Result<Session> {
        self.require_active_session(workspace_id, session_id)?;
        let mut merged: HashMap<String, SessionPeerConfig> = HashMap::new();
        {
            let conn = self.lock()?;
            let mut stmt = conn.prepare(
                "SELECT peer_id, observe_me, observe_others FROM session_peers WHERE workspace_id = ?1 AND session_id = ?2",
            )?;
            let rows = stmt
                .query_map(params![workspace_id, session_id], |r| {
                    Ok((
                        r.get::<_, String>(0)?,
                        r.get::<_, Option<i64>>(1)?,
                        r.get::<_, Option<i64>>(2)?,
                    ))
                })?
                .collect::<std::result::Result<Vec<_>, _>>()?;
            for (pid, om, oo) in rows {
                merged.insert(
                    pid,
                    SessionPeerConfig {
                        observe_me: om.map(|v| v != 0),
                        observe_others: oo.map(|v| v != 0),
                    },
                );
            }
        }
        for (pid, cfg) in peers {
            merged.insert(pid.clone(), cfg.clone());
        }
        enforce_observer_limit(session_id, &merged)?;
        for (pid, cfg) in peers {
            self.get_or_create_peer(
                workspace_id,
                PeerCreate {
                    id: pid.clone(),
                    metadata: None,
                    configuration: None,
                },
            )?;
            let conn = self.lock()?;
            conn.execute(
                "INSERT INTO session_peers (workspace_id, session_id, peer_id, observe_me, observe_others)
                 VALUES (?1, ?2, ?3, ?4, ?5)
                 ON CONFLICT(workspace_id, session_id, peer_id) DO UPDATE SET
                    observe_me = excluded.observe_me,
                    observe_others = excluded.observe_others",
                params![
                    workspace_id,
                    session_id,
                    pid,
                    cfg.observe_me.map(|b| if b { 1 } else { 0 }),
                    cfg.observe_others.map(|b| if b { 1 } else { 0 }),
                ],
            )?;
        }
        self.get_session(workspace_id, session_id)
    }

    fn set_session_peers(
        &self,
        workspace_id: &str,
        session_id: &str,
        peers: &HashMap<String, SessionPeerConfig>,
    ) -> Result<Session> {
        self.require_active_session(workspace_id, session_id)?;
        enforce_observer_limit(session_id, peers)?;
        {
            let conn = self.lock()?;
            conn.execute(
                "DELETE FROM session_peers WHERE workspace_id = ?1 AND session_id = ?2",
                params![workspace_id, session_id],
            )?;
        }
        self.add_session_peers(workspace_id, session_id, peers)
    }

    fn remove_session_peers(&self, workspace_id: &str, session_id: &str, peer_ids: &[String]) -> Result<Session> {
        self.require_active_session(workspace_id, session_id)?;
        let conn = self.lock()?;
        for pid in peer_ids {
            conn.execute(
                "DELETE FROM session_peers WHERE workspace_id = ?1 AND session_id = ?2 AND peer_id = ?3",
                params![workspace_id, session_id, pid],
            )?;
        }
        drop(conn);
        self.get_session(workspace_id, session_id)
    }

    fn list_session_peers(&self, workspace_id: &str, session_id: &str, page: i64, size: i64) -> Result<Page<Peer>> {
        let conn = self.lock()?;
        let total: i64 = conn.query_row(
            "SELECT COUNT(*) FROM session_peers WHERE workspace_id = ?1 AND session_id = ?2",
            params![workspace_id, session_id],
            |r| r.get(0),
        )?;
        let offset = (page.max(1) - 1) * size;
        let mut stmt = conn.prepare(
            "SELECT p.workspace_id, p.id, p.metadata, p.configuration, p.created_at
             FROM peers p JOIN session_peers sp ON p.workspace_id = sp.workspace_id AND p.id = sp.peer_id
             WHERE sp.workspace_id = ?1 AND sp.session_id = ?2
             ORDER BY p.id ASC LIMIT ?3 OFFSET ?4",
        )?;
        let items = stmt
            .query_map(params![workspace_id, session_id, size, offset], peer_from_row)?
            .collect::<std::result::Result<Vec<_>, _>>()?;
        Ok(Page::new(items, total, page, size))
    }

    fn get_session_peer_config(&self, workspace_id: &str, session_id: &str, peer_id: &str) -> Result<SessionPeerConfig> {
        let conn = self.lock()?;
        conn.query_row(
            "SELECT observe_me, observe_others FROM session_peers WHERE workspace_id = ?1 AND session_id = ?2 AND peer_id = ?3",
            params![workspace_id, session_id, peer_id],
            |r| {
                Ok(SessionPeerConfig {
                    observe_me: r.get::<_, Option<i64>>(0)?.map(|v| v != 0),
                    observe_others: r.get::<_, Option<i64>>(1)?.map(|v| v != 0),
                })
            },
        )
        .optional()?
        .ok_or_else(|| HonchoError::not_found(format!("session peer {peer_id}")))
    }

    fn set_session_peer_config(
        &self,
        workspace_id: &str,
        session_id: &str,
        peer_id: &str,
        cfg: SessionPeerConfig,
    ) -> Result<SessionPeerConfig> {
        let mut map = HashMap::new();
        map.insert(peer_id.to_string(), cfg.clone());
        self.add_session_peers(workspace_id, session_id, &map)?;
        Ok(cfg)
    }

    fn session_peer_ids(&self, workspace_id: &str, session_id: &str) -> Result<Vec<String>> {
        let conn = self.lock()?;
        let mut stmt = conn.prepare(
            "SELECT peer_id FROM session_peers WHERE workspace_id = ?1 AND session_id = ?2",
        )?;
        let ids = stmt
            .query_map(params![workspace_id, session_id], |r| r.get(0))?
            .collect::<std::result::Result<Vec<String>, _>>()?;
        Ok(ids)
    }

    fn add_messages(&self, workspace_id: &str, session_id: &str, messages: Vec<MessageCreate>) -> Result<Vec<Message>> {
        validate_message_contents(&messages)?;
        self.get_or_create_session(
            workspace_id,
            SessionCreate {
                id: session_id.to_string(),
                metadata: None,
                configuration: None,
                peers: None,
                scopes: None,
            },
        )?;
        let mut out = Vec::new();
        for m in messages {
            self.get_or_create_peer(
                workspace_id,
                PeerCreate {
                    id: m.peer_id.clone(),
                    metadata: None,
                    configuration: None,
                },
            )?;
            // Membership only — do not overwrite observe_me / observe_others.
            {
                let conn = self.lock()?;
                conn.execute(
                    "INSERT INTO session_peers (workspace_id, session_id, peer_id, observe_me, observe_others)
                     VALUES (?1, ?2, ?3, NULL, NULL)
                     ON CONFLICT(workspace_id, session_id, peer_id) DO NOTHING",
                    params![workspace_id, session_id, m.peer_id],
                )?;
            }
            let created = m.created_at.unwrap_or_else(now);
            let id = new_id("msg");
            let tokens = estimate_tokens(&m.content);
            let metadata = json_default(m.metadata);
            {
                let conn = self.lock()?;
                conn.execute(
                    "INSERT INTO messages (id, workspace_id, session_id, peer_id, content, metadata, created_at, token_count)
                     VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)",
                    params![
                        id,
                        workspace_id,
                        session_id,
                        m.peer_id,
                        m.content,
                        metadata,
                        format_timestamp(&created),
                        tokens
                    ],
                )?;
                let _ = conn.execute(
                    "INSERT INTO messages_fts (content, message_id, workspace_id, session_id, peer_id) VALUES (?1, ?2, ?3, ?4, ?5)",
                    params![m.content, id, workspace_id, session_id, m.peer_id],
                );
            }
            out.push(self.get_message(workspace_id, session_id, &id)?);
        }
        Ok(out)
    }

    fn list_messages(
        &self,
        workspace_id: &str,
        session_id: &str,
        filters: Option<&Value>,
        page: i64,
        size: i64,
        reverse: bool,
    ) -> Result<Page<Message>> {
        self.get_session(workspace_id, session_id)?;
        let conn = self.lock()?;
        let mut stmt = conn.prepare(&format!(
            "SELECT id, workspace_id, session_id, peer_id, content, metadata, created_at, token_count FROM messages
             WHERE workspace_id = ?1 AND session_id = ?2 ORDER BY {}",
            order_sql(reverse)
        ))?;
        let items = stmt
            .query_map(params![workspace_id, session_id], message_from_row)?
            .collect::<std::result::Result<Vec<_>, _>>()?;
        drop(stmt);
        drop(conn);
        let items = crate::filter::apply_messages(items, filters)?;
        Ok(Page::from_vec(items, page, size))
    }

    fn get_message(&self, workspace_id: &str, session_id: &str, message_id: &str) -> Result<Message> {
        let conn = self.lock()?;
        conn.query_row(
            "SELECT id, workspace_id, session_id, peer_id, content, metadata, created_at, token_count FROM messages
             WHERE workspace_id = ?1 AND session_id = ?2 AND id = ?3",
            params![workspace_id, session_id, message_id],
            message_from_row,
        )
        .optional()?
        .ok_or_else(|| HonchoError::not_found(format!("message {message_id}")))
    }

    fn update_message(
        &self,
        workspace_id: &str,
        session_id: &str,
        message_id: &str,
        update: MessageUpdate,
    ) -> Result<Message> {
        let current = self.get_message(workspace_id, session_id, message_id)?;
        let metadata = update.metadata.unwrap_or(current.metadata);
        let conn = self.lock()?;
        conn.execute(
            "UPDATE messages SET metadata = ?1 WHERE id = ?2",
            params![metadata.to_string(), message_id],
        )?;
        drop(conn);
        self.get_message(workspace_id, session_id, message_id)
    }

    fn all_messages(&self, workspace_id: &str, session_id: Option<&str>, peer_id: Option<&str>) -> Result<Vec<Message>> {
        let conn = self.lock()?;
        let mut sql = "SELECT id, workspace_id, session_id, peer_id, content, metadata, created_at, token_count FROM messages WHERE workspace_id = ?1".to_string();
        if session_id.is_some() {
            sql.push_str(" AND session_id = ?2");
        }
        if peer_id.is_some() {
            if session_id.is_some() {
                sql.push_str(" AND peer_id = ?3");
            } else {
                sql.push_str(" AND peer_id = ?2");
            }
        }
        // Python get_queue_item_batch orders by Message.id (integer serial), not
        // created_at or public nanoid. Same timestamp + nanoid ASC flipped tutor
        // before alice (ident7). rowid is insertion order, matching Python id.
        sql.push_str(" ORDER BY rowid ASC");
        let mut stmt = conn.prepare(&sql)?;
        let rows = match (session_id, peer_id) {
            (Some(s), Some(p)) => stmt
                .query_map(params![workspace_id, s, p], message_from_row)?
                .collect::<std::result::Result<Vec<_>, _>>()?,
            (Some(s), None) => stmt
                .query_map(params![workspace_id, s], message_from_row)?
                .collect::<std::result::Result<Vec<_>, _>>()?,
            (None, Some(p)) => stmt
                .query_map(params![workspace_id, p], message_from_row)?
                .collect::<std::result::Result<Vec<_>, _>>()?,
            (None, None) => stmt
                .query_map(params![workspace_id], message_from_row)?
                .collect::<std::result::Result<Vec<_>, _>>()?,
        };
        Ok(rows)
    }

    fn search_messages(
        &self,
        workspace_id: &str,
        query: &str,
        session_id: Option<&str>,
        peer_id: Option<&str>,
        limit: i64,
        session_allowlist: Option<&[String]>,
        filters: Option<&Value>,
    ) -> Result<Vec<Message>> {
        if query.trim().is_empty() {
            return Err(HonchoError::invalid("search query must not be empty"));
        }
        if let Some(sid) = session_id {
            self.get_session(workspace_id, sid)?;
        }
        // Python `_fulltext_search`: special chars → escaped LIKE only; else FTS5
        // MATCH (builtin bm25/rank) UNION LIKE fallback. No in-process BM25.
        let conn = self.lock()?;
        let mut messages = sqlite_search_messages(&conn, workspace_id, query, session_id, peer_id)?;
        drop(conn);
        if let Some(allow) = session_allowlist {
            let set: std::collections::HashSet<&str> = allow.iter().map(|s| s.as_str()).collect();
            messages.retain(|m| set.contains(m.session_id.as_str()));
        }
        messages = crate::filter::apply_messages(messages, filters)?;
        messages.truncate(limit.max(1) as usize);
        Ok(messages)
    }

    fn upsert_representation(
        &self,
        workspace_id: &str,
        observer_id: &str,
        observed_id: &str,
        session_id: Option<&str>,
        content: &str,
    ) -> Result<()> {
        let sid = session_id.unwrap_or("");
        let conn = self.lock()?;
        conn.execute(
            "INSERT INTO representations (workspace_id, observer_id, observed_id, session_id, content, updated_at)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6)
             ON CONFLICT(workspace_id, observer_id, observed_id, session_id) DO UPDATE SET
                content = excluded.content,
                updated_at = excluded.updated_at",
            params![
                workspace_id,
                observer_id,
                observed_id,
                sid,
                content,
                format_timestamp(&now())
            ],
        )?;
        Ok(())
    }

    fn get_representation(
        &self,
        workspace_id: &str,
        observer_id: &str,
        observed_id: &str,
        session_id: Option<&str>,
    ) -> Result<Option<String>> {
        let sid = session_id.unwrap_or("");
        let conn = self.lock()?;
        let found = conn
            .query_row(
                "SELECT content FROM representations WHERE workspace_id = ?1 AND observer_id = ?2 AND observed_id = ?3 AND session_id = ?4",
                params![workspace_id, observer_id, observed_id, sid],
                |r| r.get::<_, String>(0),
            )
            .optional()?;
        if found.is_some() {
            return Ok(found);
        }
        // fall back to global if session-scoped missing
        if !sid.is_empty() {
            let global = conn
                .query_row(
                    "SELECT content FROM representations WHERE workspace_id = ?1 AND observer_id = ?2 AND observed_id = ?3 AND session_id = ''",
                    params![workspace_id, observer_id, observed_id],
                    |r| r.get::<_, String>(0),
                )
                .optional()?;
            return Ok(global);
        }
        Ok(None)
    }

    fn set_peer_card(&self, workspace_id: &str, observer_id: &str, observed_id: &str, items: &[String]) -> Result<()> {
        let conn = self.lock()?;
        let payload = serde_json::to_string(items)?;
        let ts = format_timestamp(&now());
        conn.execute(
            "INSERT INTO peer_cards (workspace_id, observer_id, observed_id, items, updated_at) VALUES (?1, ?2, ?3, ?4, ?5)
             ON CONFLICT(workspace_id, observer_id, observed_id) DO UPDATE SET items = excluded.items, updated_at = excluded.updated_at",
            params![workspace_id, observer_id, observed_id, payload, ts],
        )?;
        Ok(())
    }

    fn get_peer_card(&self, workspace_id: &str, observer_id: &str, observed_id: &str) -> Result<Option<Vec<String>>> {
        let conn = self.lock()?;
        let raw: Option<String> = conn
            .query_row(
                "SELECT items FROM peer_cards WHERE workspace_id = ?1 AND observer_id = ?2 AND observed_id = ?3",
                params![workspace_id, observer_id, observed_id],
                |r| r.get(0),
            )
            .optional()?;
        Ok(raw.and_then(|s| serde_json::from_str(&s).ok()))
    }

    fn add_conclusions(&self, workspace_id: &str, items: Vec<ConclusionCreate>) -> Result<Vec<Conclusion>> {
        let mut out = Vec::new();
        let conn = self.lock()?;
        // Python/Postgres now() is transaction-stable. Per-item Utc::now()
        // made same-second deductives sort by insert microseconds
        // (ident32 n=6 rust is-influenced before has-switched).
        let batch_now = now();
        for item in items {
            let level = item
                .level
                .clone()
                .filter(|s| !s.trim().is_empty())
                .unwrap_or_else(|| "explicit".into());
            // Python exact-match reinforcement: increment times_derived, do not mint a new row.
            let existing = conn
                .query_row(
                    "SELECT id, workspace_id, observer_id, observed_id, session_id, content, level, created_at, times_derived, metadata
                     FROM conclusions
                     WHERE workspace_id = ?1 AND observer_id = ?2 AND observed_id = ?3 AND content = ?4
                     LIMIT 1",
                    params![workspace_id, item.observer_id, item.observed_id, item.content],
                    conclusion_from_row,
                )
                .optional()?;
            if let Some(mut c) = existing {
                conn.execute(
                    "UPDATE conclusions SET times_derived = times_derived + 1 WHERE id = ?1",
                    params![c.id],
                )?;
                c.times_derived += 1;
                out.push(c);
                continue;
            }
            let id = new_id("con");
            let created = item.created_at.unwrap_or(batch_now);
            conn.execute(
                "INSERT INTO conclusions (id, workspace_id, observer_id, observed_id, session_id, content, level, created_at, times_derived, metadata)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, 1, ?9)",
                params![
                    id,
                    workspace_id,
                    item.observer_id,
                    item.observed_id,
                    item.session_id,
                    item.content,
                    level,
                    format_timestamp(&created),
                    json_default(item.metadata.clone())
                ],
            )?;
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
                metadata: item.metadata.clone().unwrap_or_else(|| json!({})),
            });
        }
        Ok(out)
    }

    fn list_conclusions(
        &self,
        workspace_id: &str,
        observer_id: Option<&str>,
        observed_id: Option<&str>,
        session_id: Option<&str>,
        page: i64,
        size: i64,
        reverse: bool,
    ) -> Result<Page<Conclusion>> {
        let all = self.all_conclusions(workspace_id, observer_id, observed_id, session_id)?;
        let mut items = all;
        // Python get_documents: created_at DESC, no secondary key. Equal
        // timestamps keep insert/rowid order (postgres heap). A full reverse
        // of rowid flipped ident12 conclusions/list vs LLM JSON order.
        if reverse {
            items.sort_by(|a, b| a.created_at.cmp(&b.created_at));
        } else {
            items.sort_by(|a, b| b.created_at.cmp(&a.created_at));
        }
        let total = items.len() as i64;
        let start = ((page.max(1) - 1) * size) as usize;
        let end = (start + size.max(1) as usize).min(items.len());
        let slice = if start >= items.len() {
            vec![]
        } else {
            items[start..end].to_vec()
        };
        Ok(Page::new(slice, total, page, size))
    }

    fn all_conclusions(
        &self,
        workspace_id: &str,
        observer_id: Option<&str>,
        observed_id: Option<&str>,
        session_id: Option<&str>,
    ) -> Result<Vec<Conclusion>> {
        let conn = self.lock()?;
        let mut sql = "SELECT id, workspace_id, observer_id, observed_id, session_id, content, level, created_at, times_derived, metadata FROM conclusions WHERE workspace_id = ?1".to_string();
        let mut args: Vec<String> = vec![workspace_id.to_string()];
        if let Some(o) = observer_id {
            sql.push_str(&format!(" AND observer_id = ?{}", args.len() + 1));
            args.push(o.to_string());
        }
        if let Some(o) = observed_id {
            sql.push_str(&format!(" AND observed_id = ?{}", args.len() + 1));
            args.push(o.to_string());
        }
        if let Some(s) = session_id {
            sql.push_str(&format!(" AND session_id = ?{}", args.len() + 1));
            args.push(s.to_string());
        }
        // Python documents use integer Message/Document.id. Same-timestamp + nanoid
        // ASC flipped alice representation lines (ident11). rowid = insert order.
        sql.push_str(" ORDER BY rowid ASC");
        let mut stmt = conn.prepare(&sql)?;
        let params_ref: Vec<&dyn rusqlite::types::ToSql> = args.iter().map(|s| s as &dyn rusqlite::types::ToSql).collect();
        let rows = stmt
            .query_map(params_ref.as_slice(), conclusion_from_row)?
            .collect::<std::result::Result<Vec<_>, _>>()?;
        Ok(rows)
    }

    fn delete_conclusion(&self, workspace_id: &str, id: &str) -> Result<()> {
        let conn = self.lock()?;
        let _ = conn.execute(
            "DELETE FROM conclusion_embeddings WHERE conclusion_id = ?1",
            params![id],
        );
        let n = conn.execute(
            "DELETE FROM conclusions WHERE workspace_id = ?1 AND id = ?2",
            params![workspace_id, id],
        )?;
        if n == 0 {
            return Err(HonchoError::not_found(format!("conclusion {id}")));
        }
        Ok(())
    }

    fn upsert_summary(&self, workspace_id: &str, session_id: &str, summary: &Summary) -> Result<()> {
        let conn = self.lock()?;
        conn.execute(
            "INSERT INTO summaries (workspace_id, session_id, summary_type, content, message_id, created_at, token_count)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)
             ON CONFLICT(workspace_id, session_id, summary_type) DO UPDATE SET
                content = excluded.content,
                message_id = excluded.message_id,
                created_at = excluded.created_at,
                token_count = excluded.token_count",
            params![
                workspace_id,
                session_id,
                summary.summary_type,
                summary.content,
                summary.message_id,
                summary.created_at,
                summary.token_count
            ],
        )?;
        Ok(())
    }

    fn get_summary(&self, workspace_id: &str, session_id: &str, kind: &str) -> Result<Option<Summary>> {
        let conn = self.lock()?;
        conn.query_row(
            "SELECT content, message_id, summary_type, created_at, token_count FROM summaries
             WHERE workspace_id = ?1 AND session_id = ?2 AND summary_type = ?3",
            params![workspace_id, session_id, kind],
            |r| {
                Ok(Summary {
                    content: r.get(0)?,
                    message_id: r.get(1)?,
                    summary_type: r.get(2)?,
                    created_at: r.get(3)?,
                    token_count: r.get(4)?,
                })
            },
        )
        .optional()
        .map_err(Into::into)
    }

    fn enqueue_available(
        &self,
        workspace_id: &str,
        session_id: Option<&str>,
        observer_id: Option<&str>,
        sender_id: Option<&str>,
        task_type: TaskType,
        payload: Option<&Value>,
        available_at: Option<DateTime<Utc>>,
    ) -> Result<i64> {
        let conn = self.lock()?;
        let payload_s = payload.cloned().unwrap_or_else(|| serde_json::json!({})).to_string();
        let due = format_timestamp(&available_at.unwrap_or_else(now));
        conn.execute(
            "INSERT INTO queue (workspace_id, session_id, observer_id, sender_id, task_type, status, created_at, payload, available_at)
             VALUES (?1, ?2, ?3, ?4, ?5, 'pending', ?6, ?7, ?8)",
            params![
                workspace_id,
                session_id,
                observer_id,
                sender_id,
                task_type.as_str(),
                format_timestamp(&now()),
                payload_s,
                due
            ],
        )?;
        Ok(conn.last_insert_rowid())
    }

    fn pending_tasks(&self, limit: i64) -> Result<Vec<QueueTask>> {
        let conn = self.lock()?;
        let now_s = format_timestamp(&now());
        let mut stmt = conn.prepare(
            "SELECT id, workspace_id, session_id, observer_id, sender_id, task_type, status, payload, available_at, created_at
             FROM queue WHERE status = 'pending'
               AND (available_at IS NULL OR available_at <= ?1)
             ORDER BY id ASC LIMIT ?2",
        )?;
        let rows = stmt
            .query_map(params![now_s, limit], |r| {
                let payload_s: Option<String> = r.get(7)?;
                Ok(QueueTask {
                    id: r.get(0)?,
                    workspace_id: r.get(1)?,
                    session_id: r.get(2)?,
                    observer_id: r.get(3)?,
                    sender_id: r.get(4)?,
                    task_type: r.get(5)?,
                    status: r.get(6)?,
                    payload: payload_s
                        .and_then(|s| serde_json::from_str(&s).ok())
                        .unwrap_or_else(|| serde_json::json!({})),
                    available_at: r.get(8)?,
                    created_at: r.get::<_, Option<String>>(9)?.unwrap_or_default(),
                })
            })?
            .collect::<std::result::Result<Vec<_>, _>>()?;
        Ok(rows)
    }

    fn has_unfinished_task(
        &self,
        workspace_id: &str,
        task_type: &str,
        observer_id: Option<&str>,
        sender_id: Option<&str>,
    ) -> Result<bool> {
        let conn = self.lock()?;
        let n: i64 = conn.query_row(
            "SELECT COUNT(*) FROM queue
             WHERE workspace_id = ?1 AND task_type = ?2
               AND (?3 IS NULL OR observer_id = ?3)
               AND (?4 IS NULL OR sender_id = ?4)
               AND status IN ('pending', 'in_progress')",
            params![workspace_id, task_type, observer_id, sender_id],
            |r| r.get(0),
        )?;
        Ok(n > 0)
    }

    fn cancel_pending_dreams_for_observed(&self, workspace_id: &str, observed: &str) -> Result<i64> {
        let conn = self.lock()?;
        let n = conn.execute(
            "UPDATE queue SET status = 'cancelled', completed_at = ?1
             WHERE workspace_id = ?2 AND task_type = 'dream' AND status = 'pending'
               AND sender_id = ?3",
            params![format_timestamp(&now()), workspace_id, observed],
        )?;
        Ok(n as i64)
    }

    fn get_dream_meta(
        &self,
        workspace_id: &str,
        observer_id: &str,
        observed_id: &str,
    ) -> Result<Option<(String, i64)>> {
        let conn = self.lock()?;
        conn.query_row(
            "SELECT last_dream_at, last_dream_document_count FROM dream_meta
             WHERE workspace_id = ?1 AND observer_id = ?2 AND observed_id = ?3",
            params![workspace_id, observer_id, observed_id],
            |r| Ok((r.get::<_, String>(0)?, r.get::<_, i64>(1)?)),
        )
        .optional()
        .map_err(Into::into)
    }

    fn set_dream_meta(
        &self,
        workspace_id: &str,
        observer_id: &str,
        observed_id: &str,
        last_dream_at: &str,
        last_dream_document_count: i64,
    ) -> Result<()> {
        let conn = self.lock()?;
        conn.execute(
            "INSERT INTO dream_meta (workspace_id, observer_id, observed_id, last_dream_at, last_dream_document_count)
             VALUES (?1, ?2, ?3, ?4, ?5)
             ON CONFLICT(workspace_id, observer_id, observed_id) DO UPDATE SET
                last_dream_at = excluded.last_dream_at,
                last_dream_document_count = excluded.last_dream_document_count",
            params![workspace_id, observer_id, observed_id, last_dream_at, last_dream_document_count],
        )?;
        Ok(())
    }

    fn set_task_status(&self, id: i64, status: &str) -> Result<()> {
        let conn = self.lock()?;
        let completed = if status == "completed" {
            Some(format_timestamp(&now()))
        } else {
            None
        };
        conn.execute(
            "UPDATE queue SET status = ?1, completed_at = ?2 WHERE id = ?3",
            params![status, completed, id],
        )?;
        Ok(())
    }

    fn queue_status(&self, workspace_id: &str, filter: &QueueFilter) -> Result<QueueStatus> {
        let conn = self.lock()?;
        let mut sql = "SELECT status, COUNT(*) FROM queue WHERE workspace_id = ?1".to_string();
        let mut args: Vec<String> = vec![workspace_id.to_string()];
        if let Some(o) = &filter.observer_id {
            sql.push_str(&format!(" AND observer_id = ?{}", args.len() + 1));
            args.push(o.clone());
        }
        if let Some(s) = &filter.sender_id {
            sql.push_str(&format!(" AND sender_id = ?{}", args.len() + 1));
            args.push(s.clone());
        }
        if let Some(s) = &filter.session_id {
            sql.push_str(&format!(" AND session_id = ?{}", args.len() + 1));
            args.push(s.clone());
        }
        sql.push_str(" GROUP BY status");
        let mut stmt = conn.prepare(&sql)?;
        let params_ref: Vec<&dyn rusqlite::types::ToSql> =
            args.iter().map(|s| s as &dyn rusqlite::types::ToSql).collect();
        let counts = stmt
            .query_map(params_ref.as_slice(), |r| {
                Ok((r.get::<_, String>(0)?, r.get::<_, i64>(1)?))
            })?
            .collect::<std::result::Result<Vec<_>, _>>()?;
        let mut pending = 0;
        let mut in_progress = 0;
        let mut completed = 0;
        for (st, n) in counts {
            match st.as_str() {
                "pending" => pending = n,
                "in_progress" => in_progress = n,
                "completed" => completed = n,
                _ => {}
            }
        }
        let mut sessions = HashMap::new();
        if filter.session_id.is_none() {
            // Python QueueItem.session_id is Session.id (nanoid PK), not Session.name.
            // API paths still use name (`oat-milk`). Queue status keys use pk.
            let mut stmt = conn.prepare(
                "SELECT COALESCE(NULLIF(s.pk, ''), q.session_id), q.status, COUNT(*)
                 FROM queue q
                 LEFT JOIN sessions s ON s.workspace_id = q.workspace_id AND s.id = q.session_id
                 WHERE q.workspace_id = ?1 AND q.session_id IS NOT NULL
                 GROUP BY 1, q.status",
            )?;
            let rows = stmt
                .query_map(params![workspace_id], |r| {
                    Ok((
                        r.get::<_, Option<String>>(0)?,
                        r.get::<_, String>(1)?,
                        r.get::<_, i64>(2)?,
                    ))
                })?
                .collect::<std::result::Result<Vec<_>, _>>()?;
            for (sid, st, n) in rows {
                if let Some(sid) = sid {
                    let entry = sessions.entry(sid.clone()).or_insert(SessionQueueStatus {
                        session_id: Some(sid),
                        total_work_units: 0,
                        completed_work_units: 0,
                        in_progress_work_units: 0,
                        pending_work_units: 0,
                    });
                    match st.as_str() {
                        "pending" => entry.pending_work_units += n,
                        "in_progress" => entry.in_progress_work_units += n,
                        "completed" => entry.completed_work_units += n,
                        _ => {}
                    }
                    entry.total_work_units =
                        entry.pending_work_units + entry.in_progress_work_units + entry.completed_work_units;
                }
            }
        }
        Ok(QueueStatus {
            total_work_units: pending + in_progress + completed,
            completed_work_units: completed,
            in_progress_work_units: in_progress,
            pending_work_units: pending,
            sessions: if sessions.is_empty() { None } else { Some(sessions) },
        })
    }

    fn get_or_create_scope(&self, workspace_id: &str, create: ScopeCreate) -> Result<Created<Scope>> {
        self.get_or_create_workspace(WorkspaceCreate {
            id: workspace_id.to_string(),
            metadata: None,
            configuration: None,
        })?;
        if let Ok(existing) = self.get_scope(workspace_id, &create.id) {
            return Ok(Created::new(existing, false));
        }
        let created_at = now();
        let peer_id = format!("scope.{}", create.id);
        {
            let conn = self.lock()?;
            conn.execute(
                "INSERT INTO scopes (workspace_id, id, metadata, created_at) VALUES (?1, ?2, ?3, ?4)",
                params![
                    workspace_id,
                    create.id,
                    json_default(create.metadata.clone()),
                    format_timestamp(&created_at)
                ],
            )?;
            conn.execute(
                "INSERT INTO peers (workspace_id, id, metadata, configuration, created_at, is_scope)
                 VALUES (?1, ?2, ?3, '{}', ?4, 1)
                 ON CONFLICT(workspace_id, id) DO UPDATE SET is_scope = 1",
                params![
                    workspace_id,
                    peer_id,
                    json_default(create.metadata),
                    format_timestamp(&created_at)
                ],
            )?;
        }
        Ok(Created::new(self.get_scope(workspace_id, &create.id)?, true))
    }

    fn list_scopes(&self, workspace_id: &str, page: i64, size: i64, reverse: bool) -> Result<Page<Scope>> {
        let conn = self.lock()?;
        let total: i64 = conn.query_row(
            "SELECT COUNT(*) FROM scopes WHERE workspace_id = ?1",
            params![workspace_id],
            |r| r.get(0),
        )?;
        let offset = (page.max(1) - 1) * size;
        let mut stmt = conn.prepare(&format!(
            "SELECT id, metadata, created_at FROM scopes WHERE workspace_id = ?1 ORDER BY {} LIMIT ?2 OFFSET ?3",
            order_sql(reverse)
        ))?;
        let items = stmt
            .query_map(params![workspace_id, size, offset], |row| {
                Ok(Scope {
                    id: row.get(0)?,
                    metadata: parse_json(&row.get::<_, String>(1)?),
                    created_at: parse_dt(&row.get::<_, String>(2)?).unwrap_or_else(|_| Utc::now()),
                })
            })?
            .collect::<std::result::Result<Vec<_>, _>>()?;
        Ok(Page::new(items, total, page, size))
    }

    fn get_scope(&self, workspace_id: &str, id: &str) -> Result<Scope> {
        let conn = self.lock()?;
        conn.query_row(
            "SELECT id, metadata, created_at FROM scopes WHERE workspace_id = ?1 AND id = ?2",
            params![workspace_id, id],
            |row| {
                Ok(Scope {
                    id: row.get(0)?,
                    metadata: parse_json(&row.get::<_, String>(1)?),
                    created_at: parse_dt(&row.get::<_, String>(2)?).unwrap_or_else(|_| Utc::now()),
                })
            },
        )
        .optional()?
        .ok_or_else(|| HonchoError::not_found(format!("scope {id}")))
    }

    fn add_sessions_to_scope(&self, workspace_id: &str, scope_id: &str, session_ids: &[String]) -> Result<()> {
        self.get_scope(workspace_id, scope_id)?;
        for sid in session_ids {
            self.get_session(workspace_id, sid)?;
            let conn = self.lock()?;
            conn.execute(
                "INSERT OR IGNORE INTO scope_sessions (workspace_id, scope_id, session_id, created_at) VALUES (?1, ?2, ?3, ?4)",
                params![workspace_id, scope_id, sid, format_timestamp(&now())],
            )?;
        }
        Ok(())
    }

    fn remove_session_from_scope(&self, workspace_id: &str, scope_id: &str, session_id: &str) -> Result<()> {
        self.get_scope(workspace_id, scope_id)?;
        let conn = self.lock()?;
        conn.execute(
            "DELETE FROM scope_sessions WHERE workspace_id = ?1 AND scope_id = ?2 AND session_id = ?3",
            params![workspace_id, scope_id, session_id],
        )?;
        Ok(())
    }

    fn list_scope_sessions(
        &self,
        workspace_id: &str,
        scope_id: &str,
        page: i64,
        size: i64,
        reverse: bool,
    ) -> Result<Page<Session>> {
        self.get_scope(workspace_id, scope_id)?;
        let conn = self.lock()?;
        let total: i64 = conn.query_row(
            "SELECT COUNT(*) FROM scope_sessions WHERE workspace_id = ?1 AND scope_id = ?2",
            params![workspace_id, scope_id],
            |r| r.get(0),
        )?;
        let offset = (page.max(1) - 1) * size;
        let order = if reverse { "ss.created_at DESC" } else { "ss.created_at ASC" };
        let mut stmt = conn.prepare(&format!(
            "SELECT s.workspace_id, s.id, s.is_active, s.metadata, s.configuration, s.created_at
             FROM sessions s JOIN scope_sessions ss
               ON s.workspace_id = ss.workspace_id AND s.id = ss.session_id
             WHERE ss.workspace_id = ?1 AND ss.scope_id = ?2
             ORDER BY {order} LIMIT ?3 OFFSET ?4"
        ))?;
        let items = stmt
            .query_map(params![workspace_id, scope_id, size, offset], session_from_row)?
            .collect::<std::result::Result<Vec<_>, _>>()?;
        Ok(Page::new(items, total, page, size))
    }

    fn scope_status(&self, workspace_id: &str, scope_id: &str) -> Result<ScopeStatus> {
        self.get_scope(workspace_id, scope_id)?;
        let conn = self.lock()?;
        let mut stmt = conn.prepare(
            "SELECT session_id, state, docs_copied, updated_at FROM scope_backfill WHERE workspace_id = ?1 AND scope_id = ?2",
        )?;
        let mut backfill_status = std::collections::HashMap::new();
        let rows = stmt.query_map(params![workspace_id, scope_id], |r| {
            Ok((
                r.get::<_, String>(0)?,
                r.get::<_, String>(1)?,
                r.get::<_, i64>(2)?,
                r.get::<_, String>(3)?,
            ))
        })?;
        for row in rows {
            let (sid, state, docs, updated) = row?;
            backfill_status.insert(
                sid,
                serde_json::json!({"state": state, "docs_copied": docs, "updated_at": updated}),
            );
        }
        Ok(ScopeStatus { backfill_status })
    }

    fn set_scope_backfill_status(
        &self,
        workspace_id: &str,
        scope_id: &str,
        session_id: &str,
        state: &str,
        docs_copied: i64,
    ) -> Result<()> {
        self.get_scope(workspace_id, scope_id)?;
        let conn = self.lock()?;
        conn.execute(
            "INSERT INTO scope_backfill (workspace_id, scope_id, session_id, state, docs_copied, updated_at)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6)
             ON CONFLICT(workspace_id, scope_id, session_id) DO UPDATE SET
               state = excluded.state, docs_copied = excluded.docs_copied, updated_at = excluded.updated_at",
            params![workspace_id, scope_id, session_id, state, docs_copied, format_timestamp(&now())],
        )?;
        Ok(())
    }

    fn clear_scope_backfill_status(&self, workspace_id: &str, scope_id: &str, session_id: &str) -> Result<()> {
        let conn = self.lock()?;
        conn.execute(
            "DELETE FROM scope_backfill WHERE workspace_id = ?1 AND scope_id = ?2 AND session_id = ?3",
            params![workspace_id, scope_id, session_id],
        )?;
        Ok(())
    }

    fn resolve_scope_sessions(&self, workspace_id: &str, scope_names: &[String]) -> Result<Vec<String>> {
        let mut out = Vec::new();
        let mut seen = std::collections::HashSet::new();
        for name in scope_names {
            self.get_scope(workspace_id, name)?;
            let conn = self.lock()?;
            let mut stmt = conn.prepare(
                "SELECT session_id FROM scope_sessions WHERE workspace_id = ?1 AND scope_id = ?2",
            )?;
            let ids = stmt
                .query_map(params![workspace_id, name], |r| r.get::<_, String>(0))?
                .collect::<std::result::Result<Vec<_>, _>>()?;
            drop(stmt);
            drop(conn);
            for id in ids {
                if seen.insert(id.clone()) {
                    out.push(id);
                }
            }
        }
        Ok(out)
    }

    fn get_or_create_webhook(
        &self,
        workspace_id: &str,
        create: WebhookEndpointCreate,
    ) -> Result<Created<WebhookEndpoint>> {
        self.get_or_create_workspace(WorkspaceCreate {
            id: workspace_id.to_string(),
            metadata: None,
            configuration: None,
        })?;
        {
            let conn = self.lock()?;
            if let Some(existing) = conn
                .query_row(
                    "SELECT id, workspace_id, url, created_at FROM webhooks WHERE workspace_id = ?1 AND url = ?2",
                    params![workspace_id, create.url],
                    |row| {
                        Ok(WebhookEndpoint {
                            id: row.get(0)?,
                            workspace_id: Some(row.get(1)?),
                            url: row.get(2)?,
                            created_at: parse_dt(&row.get::<_, String>(3)?).unwrap_or_else(|_| Utc::now()),
                        })
                    },
                )
                .optional()?
            {
                return Ok(Created::new(existing, false));
            }
            let id = new_id("wh");
            let created_at = now();
            conn.execute(
                "INSERT INTO webhooks (id, workspace_id, url, created_at) VALUES (?1, ?2, ?3, ?4)",
                params![id, workspace_id, create.url, format_timestamp(&created_at)],
            )?;
        }
        let conn = self.lock()?;
        let resource = conn.query_row(
            "SELECT id, workspace_id, url, created_at FROM webhooks WHERE workspace_id = ?1 AND url = ?2",
            params![workspace_id, create.url],
            |row| {
                Ok(WebhookEndpoint {
                    id: row.get(0)?,
                    workspace_id: Some(row.get(1)?),
                    url: row.get(2)?,
                    created_at: parse_dt(&row.get::<_, String>(3)?).unwrap_or_else(|_| Utc::now()),
                })
            },
        )?;
        Ok(Created::new(resource, true))
    }

    fn list_webhooks(&self, workspace_id: &str, page: i64, size: i64) -> Result<Page<WebhookEndpoint>> {
        let conn = self.lock()?;
        let total: i64 = conn.query_row(
            "SELECT COUNT(*) FROM webhooks WHERE workspace_id = ?1",
            params![workspace_id],
            |r| r.get(0),
        )?;
        let offset = (page.max(1) - 1) * size;
        let mut stmt = conn.prepare(
            "SELECT id, workspace_id, url, created_at FROM webhooks WHERE workspace_id = ?1 ORDER BY created_at ASC LIMIT ?2 OFFSET ?3",
        )?;
        let items = stmt
            .query_map(params![workspace_id, size, offset], |row| {
                Ok(WebhookEndpoint {
                    id: row.get(0)?,
                    workspace_id: Some(row.get(1)?),
                    url: row.get(2)?,
                    created_at: parse_dt(&row.get::<_, String>(3)?).unwrap_or_else(|_| Utc::now()),
                })
            })?
            .collect::<std::result::Result<Vec<_>, _>>()?;
        Ok(Page::new(items, total, page, size))
    }

    fn delete_webhook(&self, workspace_id: &str, id: &str) -> Result<()> {
        let conn = self.lock()?;
        let n = conn.execute(
            "DELETE FROM webhooks WHERE workspace_id = ?1 AND id = ?2",
            params![workspace_id, id],
        )?;
        if n == 0 {
            return Err(HonchoError::not_found(format!("webhook {id}")));
        }
        Ok(())
    }

    fn upsert_message_embedding(&self, message_id: &str, embedding: &[f32]) -> Result<()> {
        let conn = self.lock()?;
        let blob = serde_json::to_string(embedding)
            .map_err(|e| HonchoError::Storage(e.to_string()))?;
        conn.execute(
            "INSERT INTO message_embeddings (message_id, embedding) VALUES (?1, ?2)
             ON CONFLICT(message_id) DO UPDATE SET embedding = excluded.embedding",
            params![message_id, blob],
        )?;
        Ok(())
    }

    fn message_embedding(&self, message_id: &str) -> Result<Option<Vec<f32>>> {
        let conn = self.lock()?;
        let raw: Option<String> = conn
            .query_row(
                "SELECT embedding FROM message_embeddings WHERE message_id = ?1",
                params![message_id],
                |r| r.get(0),
            )
            .optional()?;
        match raw {
            None => Ok(None),
            Some(s) => {
                let v: Vec<f32> = serde_json::from_str(&s)
                    .map_err(|e| HonchoError::Storage(e.to_string()))?;
                Ok(Some(v))
            }
        }
    }

    fn upsert_conclusion_embedding(&self, conclusion_id: &str, embedding: &[f32]) -> Result<()> {
        let conn = self.lock()?;
        let blob = serde_json::to_string(embedding)
            .map_err(|e| HonchoError::Storage(e.to_string()))?;
        conn.execute(
            "INSERT INTO conclusion_embeddings (conclusion_id, embedding) VALUES (?1, ?2)
             ON CONFLICT(conclusion_id) DO UPDATE SET embedding = excluded.embedding",
            params![conclusion_id, blob],
        )?;
        Ok(())
    }

    fn conclusion_embedding(&self, conclusion_id: &str) -> Result<Option<Vec<f32>>> {
        let conn = self.lock()?;
        let raw: Option<String> = conn
            .query_row(
                "SELECT embedding FROM conclusion_embeddings WHERE conclusion_id = ?1",
                params![conclusion_id],
                |r| r.get(0),
            )
            .optional()?;
        match raw {
            None => Ok(None),
            Some(s) => {
                let v: Vec<f32> = serde_json::from_str(&s)
                    .map_err(|e| HonchoError::Storage(e.to_string()))?;
                Ok(Some(v))
            }
        }
    }

    fn set_queue_created_at(&self, id: i64, created_at: &str) -> Result<()> {
        let conn = self.lock()?;
        let n = conn.execute(
            "UPDATE queue SET created_at = ?1 WHERE id = ?2",
            params![created_at, id],
        )?;
        if n == 0 {
            return Err(HonchoError::not_found(format!("queue {id}")));
        }
        Ok(())
    }
}

#[cfg(test)]
mod conclusion_embedding_tests {
    use super::*;
    use crate::search::cosine_similarity;

    #[test]
    fn cosine_ranking_and_distance_filter_on_injected_embeddings() {
        let store = SqliteStore::memory().unwrap();
        store
            .get_or_create_workspace(WorkspaceCreate {
                id: "ws".into(),
                metadata: None,
                configuration: None,
            })
            .unwrap();
        let created = store
            .add_conclusions(
                "ws",
                vec![
                    ConclusionCreate {
                        content: "unrelated zebra".into(),
                        observer_id: "alice".into(),
                        observed_id: "alice".into(),
                        session_id: None,
                        level: None,
                                created_at: None,
                        metadata: None,
        },
                    ConclusionCreate {
                        content: "alice mentioned a contract".into(),
                        observer_id: "alice".into(),
                        observed_id: "alice".into(),
                        session_id: None,
                        level: None,
                                created_at: None,
                        metadata: None,
        },
                ],
            )
            .unwrap();
        assert_eq!(created.len(), 2);
        let near = &created[0];
        let far = &created[1];
        store
            .upsert_conclusion_embedding(&near.id, &[1.0, 0.0, 0.0])
            .unwrap();
        store
            .upsert_conclusion_embedding(&far.id, &[0.0, 1.0, 0.0])
            .unwrap();
        let q = vec![1.0f32, 0.0, 0.0];
        let ranked = store
            .search_conclusions_by_embedding("ws", &q, Some("alice"), Some("alice"), None, 10, None, None)
            .unwrap()
            .expect("hits");
        assert_eq!(ranked[0].id, near.id, "near vector first: {:?}", ranked.iter().map(|c| &c.content).collect::<Vec<_>>());
        assert!(cosine_similarity(&q, &[1.0, 0.0, 0.0]) > 0.99);

        let tight = store
            .search_conclusions_by_embedding(
                "ws",
                &q,
                Some("alice"),
                Some("alice"),
                None,
                10,
                Some(0.1),
                None,
            )
            .unwrap()
            .expect("near hit");
        assert_eq!(tight.len(), 1);
        assert_eq!(tight[0].id, near.id);
    }
}

#[cfg(test)]
mod message_search_fts_tests {
    use super::*;

    fn seed() -> SqliteStore {
        let store = SqliteStore::memory().unwrap();
        store
            .get_or_create_workspace(WorkspaceCreate {
                id: "ws".into(),
                metadata: None,
                configuration: None,
            })
            .unwrap();
        store
            .add_messages(
                "ws",
                "s1",
                vec![
                    MessageCreate {
                        content: "I prefer oat milk in my coffee".into(),
                        peer_id: "alice".into(),
                        metadata: None,
                        configuration: None,
                        created_at: None,
                    },
                    MessageCreate {
                        content: "100% juice is tart".into(),
                        peer_id: "alice".into(),
                        metadata: None,
                        configuration: None,
                        created_at: None,
                    },
                    MessageCreate {
                        content: "100 apples without a percent sign".into(),
                        peer_id: "alice".into(),
                        metadata: None,
                        configuration: None,
                        created_at: None,
                    },
                    MessageCreate {
                        content: "unrelated weather report".into(),
                        peer_id: "alice".into(),
                        metadata: None,
                        configuration: None,
                        created_at: None,
                    },
                ],
            )
            .unwrap();
        store
    }

    #[test]
    fn fts_token_oat_finds_oat_milk_and_percent_is_literal_ilike() {
        let store = seed();
        let oat = store
            .search_messages("ws", "oat", None, None, 10, None, None)
            .unwrap();
        assert!(
            oat.iter().any(|m| m.content.contains("oat milk")),
            "FTS token oat should hit oat milk: {:?}",
            oat.iter().map(|m| &m.content).collect::<Vec<_>>()
        );

        let pct = store
            .search_messages("ws", "100%", None, None, 10, None, None)
            .unwrap();
        assert!(
            pct.iter().any(|m| m.content.contains("100% juice")),
            "escaped LIKE must find 100% juice: {:?}",
            pct.iter().map(|m| &m.content).collect::<Vec<_>>()
        );
        assert!(
            !pct.iter().any(|m| m.content.contains("100 apples")),
            "% must not act as LIKE wildcard: {:?}",
            pct.iter().map(|m| &m.content).collect::<Vec<_>>()
        );
        assert!(!pct.iter().any(|m| m.content.contains("weather")));
    }
}

#[cfg(test)]
mod created_at_persist_tests {
    use super::*;
    use chrono::{TimeZone, Utc};

    #[test]
    fn created_at_persisted_for_format_new_turn() {
        let store = SqliteStore::memory().unwrap();
        store
            .get_or_create_workspace(WorkspaceCreate {
                id: "ws".into(),
                metadata: None,
                configuration: None,
            })
            .unwrap();
        store
            .get_or_create_session(
                "ws",
                SessionCreate {
                    id: "oat-milk".into(),
                    metadata: None,
                    configuration: None,
                    peers: None,
                    scopes: None,
                },
            )
            .unwrap();
        let pinned = Utc.with_ymd_and_hms(2026, 8, 26, 10, 0, 0).unwrap();
        let created = store
            .add_messages(
                "ws",
                "oat-milk",
                vec![MessageCreate {
                    content: "I've been drinking oat milk in my coffee".into(),
                    peer_id: "alice".into(),
                    metadata: None,
                    configuration: None,
                    created_at: Some(pinned),
                }],
            )
            .unwrap();
        assert_eq!(created.len(), 1);
        assert_eq!(created[0].created_at, pinned);
        let ts = created[0].created_at.format("%Y-%m-%d %H:%M:%S");
        let formatted = format!("{ts} {}: {}", created[0].peer_id, created[0].content);
        assert_eq!(
            formatted,
            "2026-08-26 10:00:00 alice: I've been drinking oat milk in my coffee"
        );
    }

    #[test]
    fn conclusion_created_at_uses_pinned_message_time() {
        let store = SqliteStore::memory().unwrap();
        store
            .get_or_create_workspace(WorkspaceCreate {
                id: "ws".into(),
                metadata: None,
                configuration: None,
            })
            .unwrap();
        let pinned = Utc.with_ymd_and_hms(2026, 8, 26, 10, 0, 0).unwrap();
        let created = store
            .add_conclusions(
                "ws",
                vec![ConclusionCreate {
                    content: "alice has been drinking oat milk in her coffee".into(),
                    observer_id: "alice".into(),
                    observed_id: "alice".into(),
                    session_id: Some("oat-milk".into()),
                    level: Some("explicit".into()),
                    created_at: Some(pinned),
                    metadata: None,
                }],
            )
            .unwrap();
        assert_eq!(created.len(), 1);
        assert_eq!(created[0].created_at, pinned);
        let listed = store
            .all_conclusions("ws", Some("alice"), Some("alice"), Some("oat-milk"))
            .unwrap();
        assert_eq!(listed.len(), 1);
        assert_eq!(listed[0].created_at, pinned);
        let formatted = format!(
            "[{}] {}",
            listed[0].created_at.format("%Y-%m-%d %H:%M:%S"),
            listed[0].content
        );
        assert_eq!(
            formatted,
            "[2026-08-26 10:00:00] alice has been drinking oat milk in her coffee"
        );
    }

    #[test]
    fn all_conclusions_keeps_insert_order_when_created_at_ties() {
        let store = SqliteStore::memory().unwrap();
        store
            .get_or_create_workspace(WorkspaceCreate {
                id: "ws".into(),
                metadata: None,
                configuration: None,
            })
            .unwrap();
        let pinned = Utc.with_ymd_and_hms(2026, 8, 26, 10, 0, 0).unwrap();
        store
            .add_conclusions(
                "ws",
                vec![
                    ConclusionCreate {
                        content: "alice has been drinking oat milk in her coffee since July 2026".into(),
                        observer_id: "alice".into(),
                        observed_id: "alice".into(),
                        session_id: Some("s".into()),
                        level: Some("explicit".into()),
                        created_at: Some(pinned),
                        metadata: None,
                    },
                    ConclusionCreate {
                        content: "Priya recommended oat milk to alice".into(),
                        observer_id: "alice".into(),
                        observed_id: "alice".into(),
                        session_id: Some("s".into()),
                        level: Some("explicit".into()),
                        created_at: Some(pinned),
                        metadata: None,
                    },
                ],
            )
            .unwrap();
        {
            let conn = store.lock().unwrap();
            conn.execute(
                "UPDATE conclusions SET id = 'zzzzzzzzzzzzzzzzzzzzz' WHERE content LIKE 'alice has been%'",
                [],
            )
            .unwrap();
            conn.execute(
                "UPDATE conclusions SET id = 'aaaaaaaaaaaaaaaaaaaaa' WHERE content LIKE 'Priya%'",
                [],
            )
            .unwrap();
        }
        let listed = store
            .all_conclusions("ws", Some("alice"), Some("alice"), Some("s"))
            .unwrap();
        let contents: Vec<_> = listed.iter().map(|c| c.content.as_str()).collect();
        assert_eq!(
            contents,
            vec![
                "alice has been drinking oat milk in her coffee since July 2026",
                "Priya recommended oat milk to alice",
            ],
            "must follow insert/rowid, not nanoid: {:?}",
            listed.iter().map(|c| &c.id).collect::<Vec<_>>()
        );
        let page = store
            .list_conclusions("ws", Some("alice"), Some("alice"), Some("s"), 1, 10, false)
            .unwrap();
        let listed_page: Vec<_> = page.items.iter().map(|c| c.content.as_str()).collect();
        assert_eq!(
            listed_page,
            vec![
                "alice has been drinking oat milk in her coffee since July 2026",
                "Priya recommended oat milk to alice",
            ],
            "list (created_at DESC, stable rowid) must keep insert order when timestamps tie"
        );
    }
}


#[cfg(test)]
mod message_order_tests {
    use super::*;
    use chrono::{TimeZone, Utc};

    #[test]
    fn all_messages_keeps_insert_order_when_created_at_ties() {
        // ident7: pinned created_at + ORDER BY created_at, id (nanoid) put tutor first.
        let store = SqliteStore::memory().unwrap();
        store
            .get_or_create_workspace(WorkspaceCreate {
                id: "ws".into(),
                metadata: None,
                configuration: None,
            })
            .unwrap();
        store
            .get_or_create_session(
                "ws",
                SessionCreate {
                    id: "s".into(),
                    metadata: None,
                    configuration: None,
                    peers: None,
                    scopes: None,
                },
            )
            .unwrap();
        let pinned = Utc.with_ymd_and_hms(2026, 8, 26, 10, 0, 0).unwrap();
        {
            let conn = store.lock().unwrap();
            conn.execute(
                "INSERT INTO messages (id, workspace_id, session_id, peer_id, content, metadata, created_at, token_count)
                 VALUES (?1, 'ws', 's', 'alice', 'oat', '{}', ?2, 1)",
                rusqlite::params!["zzzzzzzzzzzzzzzzzzzzz", crate::types::format_timestamp(&pinned)],
            )
            .unwrap();
            conn.execute(
                "INSERT INTO messages (id, workspace_id, session_id, peer_id, content, metadata, created_at, token_count)
                 VALUES (?1, 'ws', 's', 'tutor', 'nice', '{}', ?2, 1)",
                rusqlite::params!["aaaaaaaaaaaaaaaaaaaaa", crate::types::format_timestamp(&pinned)],
            )
            .unwrap();
        }
        let all = store.all_messages("ws", Some("s"), None).unwrap();
        let peers: Vec<_> = all.iter().map(|m| m.peer_id.as_str()).collect();
        assert_eq!(
            peers,
            vec!["alice", "tutor"],
            "must follow insert/rowid, not nanoid: {:?}",
            all.iter().map(|m| &m.id).collect::<Vec<_>>()
        );
    }

    #[test]
    fn queue_status_sessions_keys_are_nanoid_pk_not_name() {
        let store = SqliteStore::memory().unwrap();
        store
            .get_or_create_workspace(WorkspaceCreate {
                id: "ws".into(),
                metadata: None,
                configuration: None,
            })
            .unwrap();
        store
            .get_or_create_session(
                "ws",
                SessionCreate {
                    id: "oat-milk".into(),
                    metadata: None,
                    configuration: None,
                    peers: None,
                    scopes: None,
                },
            )
            .unwrap();
        store
            .enqueue("ws", Some("oat-milk"), Some("alice"), Some("alice"), TaskType::Representation)
            .unwrap();
        let st = store
            .queue_status("ws", &QueueFilter { observer_id: None, sender_id: None, session_id: None })
            .unwrap();
        let sessions = st.sessions.expect("sessions dict");
        assert!(!sessions.contains_key("oat-milk"), "queue status must not key by public name: {sessions:?}");
        assert_eq!(sessions.len(), 1);
        let key = sessions.keys().next().unwrap();
        assert!(is_nanoid(key), "queue sessions key must be nanoid PK, got {key}");
        assert_ne!(key.as_str(), "LykJNMj950ouDLSOPP5JU", "live create must mint random nanoid, not session_pk hash");
        assert_eq!(sessions[key].session_id.as_deref(), Some(key.as_str()));
        // API path still uses the name
        let sess = store.get_session("ws", "oat-milk").unwrap();
        assert_eq!(sess.id, "oat-milk");
    }
}
