use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize, Serializer};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::sync::OnceLock;
use tiktoken_rs::CoreBPE;

/// Python `nanoid.generate()` default: 21 chars, `A-Za-z0-9_-`.
const NANOID_ALPHABET: [char; 64] = [
    'A','B','C','D','E','F','G','H','I','J','K','L','M','N','O','P',
    'Q','R','S','T','U','V','W','X','Y','Z','a','b','c','d','e','f',
    'g','h','i','j','k','l','m','n','o','p','q','r','s','t','u','v',
    'w','x','y','z','0','1','2','3','4','5','6','7','8','9','-','_',
];

pub fn now() -> DateTime<Utc> {
    Utc::now()
}

/// Public ids match Python Honcho nanoids (`gqBkicF-TEuSyAiAIgmUJ`).
pub fn new_id(_prefix: &str) -> String {
    nanoid::nanoid!(21, &NANOID_ALPHABET)
}

pub fn is_nanoid(id: &str) -> bool {
    id.len() == 21 && id.chars().all(|c| NANOID_ALPHABET.contains(&c))
}

/// Python nanoid alphabet order used for deterministic observation ids:
/// `ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_-`
const OBSERVATION_ID_ALPHABET: &[u8; 64] =
    b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_-";

fn sha256_nanoid21(raw: &[u8]) -> String {
    let digest = Sha256::digest(raw);
    let mut id = String::with_capacity(21);
    for i in 0..21 {
        id.push(OBSERVATION_ID_ALPHABET[(digest[i] as usize) % 64] as char);
    }
    id
}

/// Deterministic 21-char observation / conclusion id shared with the Python overlay.
/// Key is `observer \0 observed \0 level \0 content` — no workspace, no wall-clock.
pub fn observation_id(observer: &str, observed: &str, level: &str, content: &str) -> String {
    sha256_nanoid21(format!("{observer}\0{observed}\0{level}\0{content}").as_bytes())
}

/// Deterministic 21-char Session PK shared with the Python overlay.
/// Key is `session \0 {name}` — no workspace (e2e workspaces differ).
/// Public API path stays `/sessions/{name}` (`oat-milk`); queue status keys this PK.
pub fn session_pk(name: &str) -> String {
    sha256_nanoid21(format!("session\0{name}").as_bytes())
}

fn o200k() -> &'static CoreBPE {
    static ENC: OnceLock<CoreBPE> = OnceLock::new();
    ENC.get_or_init(|| tiktoken_rs::o200k_base().expect("o200k_base encoding"))
}

/// tiktoken `o200k_base`, matching Python `src.utils.tokens.estimate_tokens`.
pub fn estimate_tokens(text: &str) -> i64 {
    if text.is_empty() {
        return 0;
    }
    o200k().encode_with_special_tokens(text).len() as i64
}

/// Python/Pydantic UTC JSON: microseconds + `Z` (not nanoseconds / +00:00).
pub fn format_timestamp(dt: &DateTime<Utc>) -> String {
    dt.format("%Y-%m-%dT%H:%M:%S%.6fZ").to_string()
}

pub fn serialize_timestamp<S>(dt: &DateTime<Utc>, serializer: S) -> Result<S::Ok, S::Error>
where
    S: Serializer,
{
    serializer.serialize_str(&format_timestamp(dt))
}

pub fn empty_obj() -> Value {
    json!({})
}

/// Python `settings.MAX_MESSAGE_SIZE`.
pub const MAX_MESSAGE_SIZE: usize = 25_000;
/// Python `settings.SESSION_OBSERVERS_LIMIT`.
pub const SESSION_OBSERVERS_LIMIT: i64 = 10;
/// Python `settings.GET_CONTEXT_MAX_TOKENS`.
pub const GET_CONTEXT_MAX_TOKENS: i64 = 100_000;
/// Python `DERIVER.WORKING_REPRESENTATION_MAX_OBSERVATIONS`.
pub const WORKING_REPRESENTATION_MAX_OBSERVATIONS: i64 = 100;
/// Python `EMBEDDING.VECTOR_DIMENSIONS`.
pub const EMBEDDING_VECTOR_DIMENSIONS: i64 = 1536;

#[derive(Debug, Clone)]
pub struct Created<T> {
    pub resource: T,
    pub created: bool,
}

impl<T> Created<T> {
    pub fn new(resource: T, created: bool) -> Self {
        Self { resource, created }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Page<T> {
    pub items: Vec<T>,
    pub total: i64,
    pub page: i64,
    pub size: i64,
    pub pages: i64,
}

impl<T> Page<T> {
    pub fn new(items: Vec<T>, total: i64, page: i64, size: i64) -> Self {
        let size = size.max(1);
        let pages = if total == 0 {
            0
        } else {
            (total + size - 1) / size
        };
        Self {
            items,
            total,
            page: page.max(1),
            size,
            pages,
        }
    }

    pub fn from_vec(mut items: Vec<T>, page: i64, size: i64) -> Self {
        let total = items.len() as i64;
        let page = page.max(1);
        let size = size.max(1);
        let start = ((page - 1) * size) as usize;
        if start >= items.len() {
            return Self::new(Vec::new(), total, page, size);
        }
        let end = (start + size as usize).min(items.len());
        let items = items.drain(start..end).collect();
        Self::new(items, total, page, size)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Workspace {
    #[serde(alias = "name")]
    pub id: String,
    #[serde(default = "empty_obj")]
    pub metadata: Value,
    #[serde(default = "empty_obj")]
    pub configuration: Value,
    #[serde(serialize_with = "serialize_timestamp")]
    pub created_at: DateTime<Utc>,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct WorkspaceCreate {
    #[serde(alias = "name")]
    pub id: String,
    #[serde(default)]
    pub metadata: Option<Value>,
    #[serde(default)]
    pub configuration: Option<Value>,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct WorkspaceUpdate {
    pub metadata: Option<Value>,
    pub configuration: Option<Value>,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct FilterOptions {
    pub filters: Option<Value>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Peer {
    #[serde(alias = "name")]
    pub id: String,
    #[serde(alias = "workspace_name")]
    pub workspace_id: String,
    #[serde(serialize_with = "serialize_timestamp")]
    pub created_at: DateTime<Utc>,
    #[serde(default = "empty_obj")]
    pub metadata: Value,
    #[serde(default = "empty_obj")]
    pub configuration: Value,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PeerCreate {
    #[serde(alias = "name")]
    pub id: String,
    #[serde(default)]
    pub metadata: Option<Value>,
    #[serde(default)]
    pub configuration: Option<Value>,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct PeerUpdate {
    pub metadata: Option<Value>,
    pub configuration: Option<Value>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Session {
    #[serde(alias = "name")]
    pub id: String,
    pub is_active: bool,
    #[serde(alias = "workspace_name")]
    pub workspace_id: String,
    #[serde(default = "empty_obj")]
    pub metadata: Value,
    #[serde(default = "empty_obj")]
    pub configuration: Value,
    #[serde(serialize_with = "serialize_timestamp")]
    pub created_at: DateTime<Utc>,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct SessionPeerConfig {
    pub observe_me: Option<bool>,
    pub observe_others: Option<bool>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SessionCreate {
    #[serde(alias = "name")]
    pub id: String,
    #[serde(default)]
    pub metadata: Option<Value>,
    #[serde(default)]
    pub peers: Option<std::collections::HashMap<String, SessionPeerConfig>>,
    #[serde(default)]
    pub configuration: Option<Value>,
    #[serde(default)]
    pub scopes: Option<Vec<String>>,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct SessionUpdate {
    pub metadata: Option<Value>,
    pub configuration: Option<Value>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Message {
    #[serde(alias = "public_id")]
    pub id: String,
    pub content: String,
    #[serde(alias = "peer_name")]
    pub peer_id: String,
    #[serde(alias = "session_name")]
    pub session_id: String,
    #[serde(default = "empty_obj")]
    pub metadata: Value,
    #[serde(serialize_with = "serialize_timestamp")]
    pub created_at: DateTime<Utc>,
    #[serde(alias = "workspace_name")]
    pub workspace_id: String,
    pub token_count: i64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MessageCreate {
    pub content: String,
    pub peer_id: String,
    #[serde(default)]
    pub metadata: Option<Value>,
    #[serde(default)]
    pub configuration: Option<Value>,
    #[serde(default)]
    pub created_at: Option<DateTime<Utc>>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MessageBatchCreate {
    pub messages: Vec<MessageCreate>,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct MessageUpdate {
    pub metadata: Option<Value>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MessageSearchOptions {
    /// Python message search uses `query`. Also accept representation/embedding aliases.
    #[serde(alias = "q", alias = "search_query")]
    pub query: String,
    #[serde(default)]
    pub filters: Option<Value>,
    #[serde(default = "default_search_limit", alias = "top_k", alias = "search_top_k")]
    pub limit: i64,
    #[serde(default)]
    pub scope: Option<ScopeOption>,
    /// Python conclusion/context embedding keys — accepted, applied only when embeddings run.
    #[serde(default)]
    pub distance: Option<f64>,
    #[serde(default, alias = "search_max_distance", alias = "max_distance")]
    pub max_distance: Option<f64>,
}

fn default_search_limit() -> i64 {
    10
}

impl Default for MessageSearchOptions {
    fn default() -> Self {
        Self {
            query: String::new(),
            filters: None,
            limit: 10,
            scope: None,
            distance: None,
            max_distance: None,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DialecticOptions {
    pub query: String,
    #[serde(default)]
    pub session_id: Option<String>,
    #[serde(default)]
    pub filters: Option<Value>,
    #[serde(default)]
    pub target: Option<String>,
    #[serde(default)]
    pub stream: bool,
    #[serde(default)]
    pub reasoning_level: Option<String>,
    #[serde(default)]
    pub response_format: Option<Value>,
    #[serde(default)]
    pub scope: Option<ScopeOption>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DialecticResponse {
    pub content: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct PeerRepresentationGet {
    #[serde(default)]
    pub session_id: Option<String>,
    #[serde(default)]
    pub filters: Option<Value>,
    #[serde(default)]
    pub target: Option<String>,
    #[serde(default)]
    pub search_query: Option<String>,
    #[serde(default)]
    pub search_top_k: Option<i64>,
    #[serde(default)]
    pub search_max_distance: Option<f64>,
    #[serde(default)]
    pub include_most_frequent: Option<bool>,
    #[serde(default)]
    pub max_conclusions: Option<i64>,
    #[serde(default)]
    pub scope: Option<ScopeOption>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RepresentationResponse {
    pub representation: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Summary {
    pub content: String,
    pub message_id: String,
    pub summary_type: String,
    pub created_at: String,
    pub token_count: i64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SessionContext {
    #[serde(alias = "name")]
    pub id: String,
    pub messages: Vec<Message>,
    #[serde(default)]
    pub summary: Option<Summary>,
    #[serde(default)]
    pub peer_representation: Option<String>,
    #[serde(default)]
    pub peer_card: Option<Vec<String>>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SessionSummaries {
    #[serde(alias = "name")]
    pub id: String,
    #[serde(default)]
    pub short_summary: Option<Summary>,
    #[serde(default)]
    pub long_summary: Option<Summary>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PeerCardResponse {
    pub peer_card: Option<Vec<String>>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PeerCardSet {
    pub peer_card: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PeerContext {
    pub peer_id: String,
    pub target_id: String,
    #[serde(default)]
    pub representation: Option<String>,
    #[serde(default)]
    pub peer_card: Option<Vec<String>>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Conclusion {
    pub id: String,
    pub content: String,
    pub observer_id: String,
    pub observed_id: String,
    #[serde(default)]
    pub session_id: Option<String>,
    #[serde(default = "default_level")]
    pub level: String,
    #[serde(serialize_with = "serialize_timestamp")]
    pub created_at: DateTime<Utc>,
    /// Python Document.times_derived. Hidden from public conclusion JSON.
    #[serde(default = "default_times_derived", skip_serializing)]
    pub times_derived: i64,
    /// Internal; used by the list/query filter DSL. Not in the Python JSON body.
    #[serde(default, skip_serializing)]
    pub workspace_id: String,
    #[serde(default = "empty_obj", skip_serializing)]
    pub metadata: Value,
}

fn default_level() -> String {
    "explicit".into()
}

fn default_times_derived() -> i64 {
    1
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ConclusionCreate {
    pub content: String,
    pub observer_id: String,
    pub observed_id: String,
    #[serde(default)]
    pub session_id: Option<String>,
    /// Observation level: explicit | deductive | inductive | contradiction.
    /// Omitted on the public create API (defaults to explicit).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub level: Option<String>,
    /// Python Representation.from_prompt_representation uses latest message created_at.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub created_at: Option<DateTime<Utc>>,
    /// Python Document.internal_metadata: premises / sources / source_ids / confidence.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub metadata: Option<Value>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ConclusionBatchCreate {
    pub conclusions: Vec<ConclusionCreate>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ConclusionQuery {
    pub query: String,
    #[serde(default = "default_search_limit")]
    pub top_k: i64,
    #[serde(default)]
    pub distance: Option<f64>,
    #[serde(default)]
    pub filters: Option<Value>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QueueStatus {
    pub total_work_units: i64,
    pub completed_work_units: i64,
    pub in_progress_work_units: i64,
    pub pending_work_units: i64,
    #[serde(default)]
    pub sessions: Option<std::collections::HashMap<String, SessionQueueStatus>>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SessionQueueStatus {
    #[serde(default)]
    pub session_id: Option<String>,
    pub total_work_units: i64,
    pub completed_work_units: i64,
    pub in_progress_work_units: i64,
    pub pending_work_units: i64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QueueTask {
    pub id: i64,
    pub workspace_id: String,
    pub session_id: Option<String>,
    pub observer_id: Option<String>,
    pub sender_id: Option<String>,
    pub task_type: String,
    pub status: String,
    #[serde(default = "empty_obj")]
    pub payload: Value,
    /// When set, the worker must not claim this row until `available_at` (ISO microsecond Z).
    #[serde(default)]
    pub available_at: Option<String>,
    /// Queue row created_at (ISO microsecond Z). Used by representation age-flush.
    #[serde(default)]
    pub created_at: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TaskType {
    Representation,
    Summary,
    Dream,
    Webhook,
    Deletion,
}

impl TaskType {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Representation => "representation",
            Self::Summary => "summary",
            Self::Dream => "dream",
            Self::Webhook => "webhook",
            Self::Deletion => "deletion",
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct QueueFilter {
    pub observer_id: Option<String>,
    pub sender_id: Option<String>,
    pub session_id: Option<String>,
}

#[derive(Debug, Clone)]
pub struct DeriverOutput {
    pub representation: String,
    pub conclusions: Vec<String>,
    pub peer_card: Vec<String>,
    pub summary: Option<String>,
}

/// Workspace/peer/session search and chat accept a single scope or a list.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(untagged)]
pub enum ScopeOption {
    One(String),
    Many(Vec<String>),
}

impl ScopeOption {
    pub fn names(&self) -> Vec<String> {
        match self {
            Self::One(s) => vec![s.clone()],
            Self::Many(v) => v.clone(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Scope {
    pub id: String,
    #[serde(default = "empty_obj")]
    pub metadata: Value,
    #[serde(serialize_with = "serialize_timestamp")]
    pub created_at: DateTime<Utc>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ScopeCreate {
    #[serde(alias = "name")]
    pub id: String,
    #[serde(default)]
    pub metadata: Option<Value>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ScopeSessionsAdd {
    pub session_ids: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct ScopeStatus {
    #[serde(default)]
    pub backfill_status: std::collections::HashMap<String, Value>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WebhookEndpoint {
    pub id: String,
    #[serde(default)]
    pub workspace_id: Option<String>,
    pub url: String,
    #[serde(serialize_with = "serialize_timestamp")]
    pub created_at: DateTime<Utc>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WebhookEndpointCreate {
    pub url: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct ScheduleDreamRequest {
    #[serde(default)]
    pub observer: Option<String>,
    #[serde(default)]
    pub observed: Option<String>,
    #[serde(default)]
    pub dream_type: Option<String>,
    #[serde(default)]
    pub session_id: Option<String>,
    #[serde(default)]
    pub rebuild: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct PeerListBody {
    #[serde(default)]
    pub filters: Option<Value>,
    #[serde(default)]
    pub kind: Option<String>,
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn oat_milk_token_count_matches_python() {
        let s = "I've been drinking oat milk in my coffee ever since Priya recommended it last month.";
        assert_eq!(estimate_tokens(s), 17);
    }

    #[test]
    fn nanoid_shape() {
        let id = new_id("msg");
        assert!(is_nanoid(&id), "{id}");
        assert!(!id.starts_with("msg_"));
    }

    #[test]
    fn observation_id_matches_python_oat_milk() {
        let id = observation_id(
            "alice",
            "alice",
            "explicit",
            "alice has been drinking oat milk in her coffee",
        );
        assert_eq!(id.len(), 21);
        assert!(is_nanoid(&id), "{id}");
        // Hardcoded Python hashlib.sha256 of the same NUL-joined key, mapped
        // through alphabet[digest[i] % 64] for i in range(21).
        assert_eq!(id, "h3419GQDCLbb3HwwWqou9");
        assert_eq!(
            observation_id(
                "alice",
                "alice",
                "explicit",
                "alice has been drinking oat milk in her coffee"
            ),
            id
        );
        let other = observation_id(
            "alice",
            "alice",
            "explicit",
            "Priya recommended oat milk to alice last month",
        );
        assert_ne!(other, id);
        assert_eq!(other.len(), 21);
        assert!(is_nanoid(&other), "{other}");
    }

    #[test]
    fn session_pk_matches_python_oat_milk() {
        let id = session_pk("oat-milk");
        assert_eq!(id.len(), 21);
        assert!(is_nanoid(&id), "{id}");
        // Hardcoded Python hashlib.sha256(b"session\0oat-milk") mapped
        // through alphabet[digest[i] % 64] for i in range(21).
        assert_eq!(id, "LykJNMj950ouDLSOPP5JU");
        assert_eq!(session_pk("oat-milk"), id);
        assert_ne!(session_pk("other"), id);
        // workspace must not be in the hash
        assert_eq!(session_pk("oat-milk"), session_pk("oat-milk"));
    }

    #[test]
    fn timestamp_is_microsecond_z() {
        let dt = DateTime::parse_from_rfc3339("2026-08-25T11:06:35.397092Z")
            .unwrap()
            .with_timezone(&Utc);
        assert_eq!(format_timestamp(&dt), "2026-08-25T11:06:35.397092Z");
    }

    #[test]
    fn search_accepts_python_embedding_keys() {
        let v: MessageSearchOptions = serde_json::from_value(json!({
            "search_query": "Priya",
            "top_k": 5,
            "search_max_distance": 0.8,
            "filters": null
        }))
        .unwrap();
        assert_eq!(v.query, "Priya");
        assert_eq!(v.limit, 5);
        assert_eq!(v.max_distance, Some(0.8));
    }
}
