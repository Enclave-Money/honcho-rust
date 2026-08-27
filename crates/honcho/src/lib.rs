//! Rust client SDK for Honcho (v3 HTTP API).
//!
//! Mirrors the Python SDK surface used in the common quickstart:
//! `Honcho::new`, `peer`, `session`, `add_messages`, `chat`, `context`,
//! `search`, `representation`, `queue_status`.

use reqwest::{Client, Method, StatusCode, Url};
use serde::de::DeserializeOwned;
use serde::Serialize;
use serde_json::{json, Value};
use thiserror::Error;

pub use honcho_core::types::{
    Conclusion, ConclusionCreate, DialecticResponse, Message, MessageCreate, Page,
    Peer as PeerRecord, PeerCardResponse, PeerContext, QueueStatus, RepresentationResponse,
    Scope as ScopeRecord, Session as SessionRecord, SessionContext, SessionPeerConfig,
    SessionSummaries, Summary, WebhookEndpoint, Workspace,
};

fn collect_sse_text(body: &str) -> String {
    let mut out = String::new();
    for line in body.lines() {
        let line = line.trim();
        let Some(payload) = line.strip_prefix("data:") else {
            continue;
        };
        let payload = payload.trim();
        if payload.is_empty() || payload == "[DONE]" {
            continue;
        }
        if let Ok(v) = serde_json::from_str::<Value>(payload) {
            if v.get("done").and_then(|d| d.as_bool()) == Some(true) {
                continue;
            }
            if let Some(s) = v
                .pointer("/delta/content")
                .and_then(|c| c.as_str())
            {
                out.push_str(s);
            }
        }
    }
    out
}

#[derive(Debug, Error)]
pub enum HonchoClientError {
    #[error("http error {status}: {detail}")]
    Api { status: u16, detail: String },
    #[error("request failed: {0}")]
    Transport(#[from] reqwest::Error),
    #[error("invalid url: {0}")]
    Url(String),
    #[error("serde: {0}")]
    Serde(#[from] serde_json::Error),
}

pub type Result<T> = std::result::Result<T, HonchoClientError>;

/// Client for a Honcho workspace.
#[derive(Clone)]
pub struct Honcho {
    http: Client,
    base: Url,
    workspace_id: String,
    api_key: Option<String>,
}

impl Honcho {
    /// Create a client scoped to `workspace_id`. Defaults to `HONCHO_URL` or
    /// `http://localhost:8000`. Does not hit the network until the first call.
    pub fn new(workspace_id: impl Into<String>) -> Self {
        let mut base = std::env::var("HONCHO_URL").unwrap_or_else(|_| "http://localhost:8000".into());
        if !base.ends_with('/') {
            base.push('/');
        }
        let base = Url::parse(&base).unwrap_or_else(|_| Url::parse("http://localhost:8000/").unwrap());
        Self {
            http: Client::new(),
            base,
            workspace_id: workspace_id.into(),
            api_key: std::env::var("HONCHO_API_KEY").ok().filter(|s| !s.is_empty()),
        }
    }

    pub fn base_url(mut self, url: impl AsRef<str>) -> Self {
        let mut base = url.as_ref().to_string();
        if !base.ends_with('/') {
            base.push('/');
        }
        if let Ok(parsed) = Url::parse(&base) {
            self.base = parsed;
        }
        self
    }

    pub fn with_api_key(mut self, key: impl Into<String>) -> Self {
        self.api_key = Some(key.into());
        self
    }

    pub fn api_key(self, key: impl Into<String>) -> Self {
        self.with_api_key(key)
    }

    pub fn workspace_id(&self) -> &str {
        &self.workspace_id
    }

    pub fn url(&self) -> &str {
        self.base.as_str()
    }

    pub async fn ensure_workspace(&self) -> Result<Workspace> {
        self.post(
            "v3/workspaces",
            Some(&json!({"id": self.workspace_id})),
        )
        .await
    }

    /// Lazy peer handle. Get-or-create happens on the first network call.
    pub fn peer(&self, id: impl Into<String>) -> Peer {
        Peer {
            client: self.clone(),
            id: id.into(),
            workspace_id: self.workspace_id.clone(),
        }
    }

    /// Lazy session handle. Get-or-create happens on the first network call.
    pub fn session(&self, id: impl Into<String>) -> Session {
        Session {
            client: self.clone(),
            id: id.into(),
            workspace_id: self.workspace_id.clone(),
        }
    }

    pub async fn peers(&self) -> Result<Page<PeerRecord>> {
        self.ensure_workspace().await?;
        self.post(
            &format!("v3/workspaces/{}/peers/list", self.workspace_id),
            Some(&json!({})),
        )
        .await
    }

    pub async fn sessions(&self) -> Result<Page<SessionRecord>> {
        self.ensure_workspace().await?;
        self.post(
            &format!("v3/workspaces/{}/sessions/list", self.workspace_id),
            Some(&json!({})),
        )
        .await
    }

    pub async fn search(
        &self,
        query: impl AsRef<str>,
        limit: Option<i64>,
    ) -> Result<Vec<Message>> {
        self.ensure_workspace().await?;
        self.post(
            &format!("v3/workspaces/{}/search", self.workspace_id),
            Some(&json!({
                "query": query.as_ref(),
                "limit": limit.unwrap_or(10)
            })),
        )
        .await
    }

    pub async fn queue_status(&self) -> Result<QueueStatus> {
        self.ensure_workspace().await?;
        self.get(
            &format!("v3/workspaces/{}/queue/status", self.workspace_id),
            &[],
        )
        .await
    }

    pub async fn chat(&self, query: impl AsRef<str>) -> Result<String> {
        self.ensure_workspace().await?;
        let resp: DialecticResponse = self
            .post(
                &format!("v3/workspaces/{}/chat", self.workspace_id),
                Some(&json!({"query": query.as_ref(), "stream": false})),
            )
            .await?;
        Ok(resp.content.unwrap_or_default())
    }

    pub async fn chat_stream(&self, query: impl AsRef<str>) -> Result<String> {
        self.ensure_workspace().await?;
        self.stream_chat_path(
            &format!("v3/workspaces/{}/chat", self.workspace_id),
            json!({"query": query.as_ref(), "stream": true}),
        )
        .await
    }

    pub fn scope(&self, id: impl Into<String>) -> Scope {
        Scope {
            client: self.clone(),
            id: id.into(),
            workspace_id: self.workspace_id.clone(),
        }
    }

    pub async fn scopes(&self) -> Result<Page<ScopeRecord>> {
        self.ensure_workspace().await?;
        self.get(
            &format!("v3/workspaces/{}/scopes/list", self.workspace_id),
            &[],
        )
        .await
    }

    pub async fn schedule_dream(
        &self,
        observer: impl AsRef<str>,
        dream_type: impl AsRef<str>,
    ) -> Result<()> {
        self.schedule_dream_opts(observer, dream_type, None, None, false)
            .await
    }

    pub async fn schedule_dream_opts(
        &self,
        observer: impl AsRef<str>,
        dream_type: impl AsRef<str>,
        observed: Option<&str>,
        session_id: Option<&str>,
        rebuild: bool,
    ) -> Result<()> {
        self.ensure_workspace().await?;
        let mut body = json!({
            "observer": observer.as_ref(),
            "dream_type": dream_type.as_ref(),
            "rebuild": rebuild,
        });
        if let Some(o) = observed {
            body["observed"] = json!(o);
        }
        if let Some(s) = session_id {
            body["session_id"] = json!(s);
        }
        self.post_empty(
            &format!("v3/workspaces/{}/schedule_dream", self.workspace_id),
            Some(&body),
        )
        .await
    }

    async fn stream_chat_path(&self, path: &str, body: Value) -> Result<String> {
        let url = self
            .base
            .join(path)
            .map_err(|e| HonchoClientError::Url(e.to_string()))?;
        let mut req = self.http.request(Method::POST, url).json(&body);
        if let Some(key) = &self.api_key {
            req = req.bearer_auth(key);
        }
        let resp = req.send().await?;
        let status = resp.status();
        let text = resp.text().await?;
        if !status.is_success() {
            return Err(HonchoClientError::Api {
                status: status.as_u16(),
                detail: text,
            });
        }
        Ok(collect_sse_text(&text))
    }

    async fn post_empty<B: Serialize>(&self, path: &str, body: Option<&B>) -> Result<()> {
        let value = match body {
            Some(b) => Some(serde_json::to_value(b)?),
            None => None,
        };
        let url = self
            .base
            .join(path)
            .map_err(|e| HonchoClientError::Url(e.to_string()))?;
        let mut req = self.http.request(Method::POST, url);
        if let Some(key) = &self.api_key {
            req = req.bearer_auth(key);
        }
        if let Some(body) = &value {
            req = req.json(body);
        }
        let resp = req.send().await?;
        let status = resp.status();
        if !status.is_success() {
            let bytes = resp.bytes().await.unwrap_or_default();
            let detail = String::from_utf8_lossy(&bytes).into_owned();
            return Err(HonchoClientError::Api {
                status: status.as_u16(),
                detail,
            });
        }
        Ok(())
    }

    async fn request<T: DeserializeOwned>(
        &self,
        method: Method,
        path: &str,
        body: Option<&Value>,
        query: &[(&str, String)],
    ) -> Result<T> {
        let url = self
            .base
            .join(path)
            .map_err(|e| HonchoClientError::Url(e.to_string()))?;
        let mut req = self.http.request(method, url);
        if let Some(key) = &self.api_key {
            req = req.bearer_auth(key);
        }
        for (k, v) in query {
            req = req.query(&[(k, v)]);
        }
        if let Some(body) = body {
            req = req.json(body);
        }
        let resp = req.send().await?;
        let status = resp.status();
        let bytes = resp.bytes().await?;
        if !status.is_success() {
            let detail = serde_json::from_slice::<Value>(&bytes)
                .ok()
                .and_then(|v| {
                    v.get("detail")
                        .and_then(|d| d.as_str().map(|s| s.to_string()))
                        .or_else(|| Some(v.to_string()))
                })
                .unwrap_or_else(|| String::from_utf8_lossy(&bytes).into_owned());
            return Err(HonchoClientError::Api {
                status: status.as_u16(),
                detail,
            });
        }
        if bytes.is_empty() || status == StatusCode::NO_CONTENT {
            return serde_json::from_value(json!(null)).map_err(Into::into);
        }
        Ok(serde_json::from_slice(&bytes)?)
    }

    async fn get<T: DeserializeOwned>(&self, path: &str, query: &[(&str, String)]) -> Result<T> {
        self.request(Method::GET, path, None, query).await
    }

    async fn post<T: DeserializeOwned, B: Serialize>(&self, path: &str, body: Option<&B>) -> Result<T> {
        let value = match body {
            Some(b) => Some(serde_json::to_value(b)?),
            None => None,
        };
        self.request(Method::POST, path, value.as_ref(), &[]).await
    }

    #[allow(dead_code)]
    async fn put<T: DeserializeOwned, B: Serialize>(&self, path: &str, body: &B) -> Result<T> {
        let value = serde_json::to_value(body)?;
        self.request(Method::PUT, path, Some(&value), &[]).await
    }

    #[allow(dead_code)]
    async fn delete<T: DeserializeOwned>(&self, path: &str, body: Option<&Value>) -> Result<T> {
        self.request(Method::DELETE, path, body, &[]).await
    }
}

/// A peer handle (user, assistant, or any participant).
#[derive(Clone)]
pub struct Peer {
    client: Honcho,
    pub id: String,
    pub workspace_id: String,
}

impl Peer {
    pub async fn ensure(&self) -> Result<PeerRecord> {
        self.client.ensure_workspace().await?;
        self.client
            .post(
                &format!("v3/workspaces/{}/peers", self.workspace_id),
                Some(&json!({"id": self.id})),
            )
            .await
    }

    pub fn message(&self, content: impl Into<String>) -> MessageCreate {
        MessageCreate {
            content: content.into(),
            peer_id: self.id.clone(),
            metadata: None,
            configuration: None,
            created_at: None,
        }
    }

    pub async fn chat(&self, query: impl AsRef<str>) -> Result<String> {
        self.ensure().await?;
        self.chat_opts(query, None, None).await
    }

    pub async fn chat_opts(
        &self,
        query: impl AsRef<str>,
        session_id: Option<&str>,
        target: Option<&str>,
    ) -> Result<String> {
        let mut body = json!({"query": query.as_ref(), "stream": false});
        if let Some(s) = session_id {
            body["session_id"] = json!(s);
        }
        if let Some(t) = target {
            body["target"] = json!(t);
        }
        let resp: DialecticResponse = self
            .client
            .post(
                &format!(
                    "v3/workspaces/{}/peers/{}/chat",
                    self.workspace_id, self.id
                ),
                Some(&body),
            )
            .await?;
        Ok(resp.content.unwrap_or_default())
    }

    pub async fn representation(&self) -> Result<String> {
        self.ensure().await?;
        self.representation_opts(None, None).await
    }

    pub async fn representation_opts(
        &self,
        session_id: Option<&str>,
        target: Option<&str>,
    ) -> Result<String> {
        let mut body = json!({});
        if let Some(s) = session_id {
            body["session_id"] = json!(s);
        }
        if let Some(t) = target {
            body["target"] = json!(t);
        }
        let resp: RepresentationResponse = self
            .client
            .post(
                &format!(
                    "v3/workspaces/{}/peers/{}/representation",
                    self.workspace_id, self.id
                ),
                Some(&body),
            )
            .await?;
        Ok(resp.representation)
    }

    pub async fn search(&self, query: impl AsRef<str>, limit: Option<i64>) -> Result<Vec<Message>> {
        self.ensure().await?;
        self.client
            .post(
                &format!(
                    "v3/workspaces/{}/peers/{}/search",
                    self.workspace_id, self.id
                ),
                Some(&json!({"query": query.as_ref(), "limit": limit.unwrap_or(10)})),
            )
            .await
    }

    pub async fn context(&self) -> Result<PeerContext> {
        self.client
            .get(
                &format!(
                    "v3/workspaces/{}/peers/{}/context",
                    self.workspace_id, self.id
                ),
                &[],
            )
            .await
    }

    pub async fn chat_stream(&self, query: impl AsRef<str>) -> Result<String> {
        self.ensure().await?;
        self.client
            .stream_chat_path(
                &format!(
                    "v3/workspaces/{}/peers/{}/chat",
                    self.workspace_id, self.id
                ),
                json!({"query": query.as_ref(), "stream": true}),
            )
            .await
    }

    pub async fn get_card(&self) -> Result<PeerCardResponse> {
        self.get_card_opts(None).await
    }

    pub async fn get_card_opts(&self, target: Option<&str>) -> Result<PeerCardResponse> {
        self.ensure().await?;
        let q = if let Some(t) = target {
            vec![("target".to_string(), t.to_string())]
        } else {
            vec![]
        };
        let q_ref: Vec<(&str, String)> = q.iter().map(|(k, v)| (k.as_str(), v.clone())).collect();
        self.client
            .get(
                &format!(
                    "v3/workspaces/{}/peers/{}/card",
                    self.workspace_id, self.id
                ),
                &q_ref,
            )
            .await
    }

    pub async fn set_card(&self, items: &[String]) -> Result<PeerCardResponse> {
        self.set_card_opts(items, None).await
    }

    pub async fn set_card_opts(
        &self,
        items: &[String],
        target: Option<&str>,
    ) -> Result<PeerCardResponse> {
        self.ensure().await?;
        let path = format!(
            "v3/workspaces/{}/peers/{}/card",
            self.workspace_id, self.id
        );
        let url = self
            .client
            .base
            .join(&path)
            .map_err(|e| HonchoClientError::Url(e.to_string()))?;
        let mut req = self.client.http.request(Method::PUT, url).json(&json!({"peer_card": items}));
        if let Some(key) = &self.client.api_key {
            req = req.bearer_auth(key);
        }
        if let Some(t) = target {
            req = req.query(&[("target", t)]);
        }
        let resp = req.send().await?;
        let status = resp.status();
        let bytes = resp.bytes().await?;
        if !status.is_success() {
            return Err(HonchoClientError::Api {
                status: status.as_u16(),
                detail: String::from_utf8_lossy(&bytes).into_owned(),
            });
        }
        Ok(serde_json::from_slice(&bytes)?)
    }

    pub async fn conclusions(&self) -> Result<Page<Conclusion>> {
        self.ensure().await?;
        self.client
            .post(
                &format!("v3/workspaces/{}/conclusions/list", self.workspace_id),
                Some(&json!({"filters": {"observer_id": self.id, "observed_id": self.id}})),
            )
            .await
    }

    pub async fn query_conclusions(&self, query: impl AsRef<str>) -> Result<Vec<Conclusion>> {
        self.ensure().await?;
        self.client
            .post(
                &format!("v3/workspaces/{}/conclusions/query", self.workspace_id),
                Some(&json!({
                    "query": query.as_ref(),
                    "filters": {"observer_id": self.id, "observed_id": self.id}
                })),
            )
            .await
    }

    pub async fn create_conclusions(&self, contents: &[String]) -> Result<Vec<Conclusion>> {
        self.ensure().await?;
        let conclusions: Vec<Value> = contents
            .iter()
            .map(|c| json!({"content": c, "observer_id": self.id, "observed_id": self.id}))
            .collect();
        self.client
            .post(
                &format!("v3/workspaces/{}/conclusions", self.workspace_id),
                Some(&json!({"conclusions": conclusions})),
            )
            .await
    }

    pub async fn delete_conclusion(&self, conclusion_id: &str) -> Result<()> {
        self.client
            .delete(
                &format!(
                    "v3/workspaces/{}/conclusions/{conclusion_id}",
                    self.workspace_id
                ),
                None,
            )
            .await
    }
}

/// A session handle (conversation between peers).
#[derive(Clone)]
pub struct Session {
    client: Honcho,
    pub id: String,
    pub workspace_id: String,
}

impl Session {
    pub async fn ensure(&self) -> Result<SessionRecord> {
        self.client.ensure_workspace().await?;
        self.client
            .post(
                &format!("v3/workspaces/{}/sessions", self.workspace_id),
                Some(&json!({"id": self.id})),
            )
            .await
    }

    pub async fn add_messages<I>(&self, messages: I) -> Result<Vec<Message>>
    where
        I: IntoIterator<Item = MessageCreate>,
    {
        self.ensure().await?;
        let messages: Vec<MessageCreate> = messages.into_iter().collect();
        self.client
            .post(
                &format!(
                    "v3/workspaces/{}/sessions/{}/messages",
                    self.workspace_id, self.id
                ),
                Some(&json!({"messages": messages})),
            )
            .await
    }

    pub async fn messages(&self) -> Result<Page<Message>> {
        self.client
            .post(
                &format!(
                    "v3/workspaces/{}/sessions/{}/messages/list",
                    self.workspace_id, self.id
                ),
                Some(&json!({})),
            )
            .await
    }

    pub async fn context(&self, summary: bool, tokens: i64) -> Result<SessionContext> {
        self.ensure().await?;
        let q = vec![
            ("summary".to_string(), summary.to_string()),
            ("tokens".to_string(), tokens.to_string()),
        ];
        let q_ref: Vec<(&str, String)> = q.iter().map(|(k, v)| (k.as_str(), v.clone())).collect();
        self.client
            .get(
                &format!(
                    "v3/workspaces/{}/sessions/{}/context",
                    self.workspace_id, self.id
                ),
                &q_ref,
            )
            .await
    }

    pub async fn search(&self, query: impl AsRef<str>, limit: Option<i64>) -> Result<Vec<Message>> {
        self.ensure().await?;
        self.client
            .post(
                &format!(
                    "v3/workspaces/{}/sessions/{}/search",
                    self.workspace_id, self.id
                ),
                Some(&json!({"query": query.as_ref(), "limit": limit.unwrap_or(10)})),
            )
            .await
    }

    pub async fn summaries(&self) -> Result<SessionSummaries> {
        self.client
            .get(
                &format!(
                    "v3/workspaces/{}/sessions/{}/summaries",
                    self.workspace_id, self.id
                ),
                &[],
            )
            .await
    }

    pub async fn add_peers(&self, peer_ids: &[&str]) -> Result<SessionRecord> {
        let mut map = serde_json::Map::new();
        for id in peer_ids {
            map.insert((*id).to_string(), json!({}));
        }
        self.client
            .post(
                &format!(
                    "v3/workspaces/{}/sessions/{}/peers",
                    self.workspace_id, self.id
                ),
                Some(&Value::Object(map)),
            )
            .await
    }

    pub async fn set_peers(&self, peer_ids: &[&str]) -> Result<SessionRecord> {
        self.ensure().await?;
        let mut map = serde_json::Map::new();
        for id in peer_ids {
            map.insert((*id).to_string(), json!({}));
        }
        self.client
            .put(
                &format!(
                    "v3/workspaces/{}/sessions/{}/peers",
                    self.workspace_id, self.id
                ),
                &Value::Object(map),
            )
            .await
    }

    pub async fn remove_peers(&self, peer_ids: &[&str]) -> Result<SessionRecord> {
        let ids: Vec<String> = peer_ids.iter().map(|s| (*s).to_string()).collect();
        self.client
            .delete(
                &format!(
                    "v3/workspaces/{}/sessions/{}/peers",
                    self.workspace_id, self.id
                ),
                Some(&json!(ids)),
            )
            .await
    }

    pub async fn clone_session(&self, message_id: Option<&str>) -> Result<SessionRecord> {
        self.ensure().await?;
        let path = format!(
            "v3/workspaces/{}/sessions/{}/clone",
            self.workspace_id, self.id
        );
        let url = self
            .client
            .base
            .join(&path)
            .map_err(|e| HonchoClientError::Url(e.to_string()))?;
        let mut req = self.client.http.request(Method::POST, url);
        if let Some(key) = &self.client.api_key {
            req = req.bearer_auth(key);
        }
        if let Some(mid) = message_id {
            req = req.query(&[("message_id", mid)]);
        }
        let resp = req.send().await?;
        let status = resp.status();
        let bytes = resp.bytes().await?;
        if !status.is_success() {
            return Err(HonchoClientError::Api {
                status: status.as_u16(),
                detail: String::from_utf8_lossy(&bytes).into_owned(),
            });
        }
        Ok(serde_json::from_slice(&bytes)?)
    }

    pub async fn delete(&self) -> Result<()> {
        let _: Value = self
            .client
            .delete(
                &format!(
                    "v3/workspaces/{}/sessions/{}",
                    self.workspace_id, self.id
                ),
                None,
            )
            .await?;
        Ok(())
    }

    pub async fn upload_file(
        &self,
        peer_id: impl AsRef<str>,
        filename: impl AsRef<str>,
        bytes: Vec<u8>,
        content_type: impl AsRef<str>,
    ) -> Result<Vec<Message>> {
        self.ensure().await?;
        let path = format!(
            "v3/workspaces/{}/sessions/{}/messages/upload",
            self.workspace_id, self.id
        );
        let url = self
            .client
            .base
            .join(&path)
            .map_err(|e| HonchoClientError::Url(e.to_string()))?;
        let part = reqwest::multipart::Part::bytes(bytes)
            .file_name(filename.as_ref().to_string())
            .mime_str(content_type.as_ref())
            .map_err(|e| HonchoClientError::Url(e.to_string()))?;
        let form = reqwest::multipart::Form::new()
            .text("peer_id", peer_id.as_ref().to_string())
            .part("file", part);
        let mut req = self.client.http.request(Method::POST, url).multipart(form);
        if let Some(key) = &self.client.api_key {
            req = req.bearer_auth(key);
        }
        let resp = req.send().await?;
        let status = resp.status();
        let body = resp.bytes().await?;
        if !status.is_success() {
            return Err(HonchoClientError::Api {
                status: status.as_u16(),
                detail: String::from_utf8_lossy(&body).into_owned(),
            });
        }
        Ok(serde_json::from_slice(&body)?)
    }
}

/// A scope handle (named grouping of sessions).
#[derive(Clone)]
pub struct Scope {
    client: Honcho,
    pub id: String,
    pub workspace_id: String,
}

impl Scope {
    pub async fn ensure(&self) -> Result<ScopeRecord> {
        self.client.ensure_workspace().await?;
        self.client
            .post(
                &format!("v3/workspaces/{}/scopes", self.workspace_id),
                Some(&json!({"id": self.id})),
            )
            .await
    }
}
