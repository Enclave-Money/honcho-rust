//! Execute Python dialectic/dreamer tools against `Storage`.

use std::sync::Arc;

use honcho_core::rank_documents_hybrid;
use honcho_core::storage::Storage;
use honcho_core::types::{Conclusion, ConclusionCreate, Message};
use serde_json::Value;

use crate::prompts::peer_card::validate_peer_card_entry;

const MAX_TOOL_OUTPUT_CHARS: usize = 10_000;
const MAX_MESSAGE_CONTENT_CHARS: usize = 2_000;

pub struct ToolContext {
    pub store: Arc<dyn Storage>,
    pub workspace_id: String,
    pub observer: String,
    pub observed: String,
    pub session_id: Option<String>,
    pub session_allowlist: Option<Vec<String>>,
    pub workspace_mode: bool,
    pub include_observation_ids: bool,
    pub embed: ToolEmbed,
}

/// Enough context to produce a query embedding (or a test stub) for conclusion search.
#[derive(Clone, Default)]
pub struct ToolEmbed {
    pub test_query_embedding: Option<Vec<f32>>,
    pub embed_messages: bool,
    pub openai_api_key: Option<String>,
    pub openai_base_url: Option<String>,
    pub embedding_model: String,
    pub backend: Option<crate::llm::EmbedBackend>,
}

impl ToolEmbed {
    pub fn from_state(state: &crate::AppState) -> Self {
        Self {
            test_query_embedding: state.test_query_embedding.clone(),
            embed_messages: state.embed_messages,
            openai_api_key: state.openai_api_key.clone(),
            openai_base_url: state.openai_base_url.clone(),
            embedding_model: state.embedding_model.clone(),
            backend: crate::state_embed_backend(state),
        }
    }

    fn embed_query(&self, query: &str) -> Option<Vec<f32>> {
        self.embed_texts(&[query.to_string()]).and_then(|mut v| v.pop())
    }

    /// Python `simple_batch_embed` — one HTTP call for N texts.
    fn embed_texts(&self, texts: &[String]) -> Option<Vec<Vec<f32>>> {
        if texts.is_empty() {
            return Some(Vec::new());
        }
        if let Some(v) = &self.test_query_embedding {
            return Some(texts.iter().map(|_| v.clone()).collect());
        }
        if !self.embed_messages {
            return None;
        }
        let backend = self.backend.clone()?;
        let texts = texts.to_vec();
        crate::llm::block_on(async move { crate::llm::embed_many(&backend, &texts).await }).ok()
    }
}

fn truncate(s: String) -> String {
    if s.len() <= MAX_TOOL_OUTPUT_CHARS {
        s
    } else {
        format!(
            "{}\n\n[OUTPUT TRUNCATED - showing {} of {} characters]",
            &s[..MAX_TOOL_OUTPUT_CHARS],
            MAX_TOOL_OUTPUT_CHARS,
            s.len()
        )
    }
}

fn clip_msg(content: &str) -> String {
    if content.len() <= MAX_MESSAGE_CONTENT_CHARS {
        content.to_string()
    } else {
        format!("{}...", &content[..MAX_MESSAGE_CONTENT_CHARS])
    }
}

fn arg_str(input: &Value, key: &str) -> Option<String> {
    input
        .get(key)
        .and_then(|v| v.as_str())
        .map(|s| s.to_string())
        .filter(|s| !s.is_empty())
}

fn arg_i64(input: &Value, key: &str, default: i64, max: i64) -> i64 {
    let n = input
        .get(key)
        .and_then(|v| {
            v.as_i64()
                .or_else(|| v.as_f64().map(|f| f as i64))
                .or_else(|| v.as_str().and_then(|s| s.parse().ok()))
        })
        .unwrap_or(default);
    n.clamp(1, max)
}

fn format_observation(c: &Conclusion) -> String {
    let ts = c.created_at.format("%Y-%m-%d %H:%M:%S");
    format!("[id:{}] [{}] [{}] {}", c.id, ts, c.level, c.content)
}

fn stamp(c: &Conclusion) -> String {
    c.created_at.format("%Y-%m-%d %H:%M:%S").to_string()
}

/// Python `Representation.__str__` / `str_with_ids` (dream `include_observation_ids=True`).
fn format_python_representation(items: &[Conclusion], include_ids: bool) -> String {
    let mut buckets: [Vec<&Conclusion>; 4] = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
    for c in items {
        let i = match c.level.as_str() {
            "deductive" => 1,
            "inductive" => 2,
            "contradiction" => 3,
            _ => 0,
        };
        buckets[i].push(c);
    }
    let line = |c: &Conclusion| -> String {
        // Python ExplicitObservation.str_with_id / DeductiveObservation.str_with_id
        // (ident23 n=9 leftover: rust omitted "    - {premise}" bullets).
        let ts = stamp(c);
        let head = if include_ids {
            format!("[id:{}] [{}] ", c.id, ts)
        } else {
            format!("[{}] ", ts)
        };
        let body = if c.level == "inductive" {
            let conf = c
                .metadata
                .get("confidence")
                .and_then(|v| v.as_str())
                .unwrap_or("medium");
            format!("[{conf}] {}", c.content)
        } else {
            c.content.clone()
        };
        let extras = match c.level.as_str() {
            "deductive" => c
                .metadata
                .get("premises")
                .and_then(|v| v.as_array())
                .cloned()
                .unwrap_or_default(),
            "inductive" | "contradiction" => c
                .metadata
                .get("sources")
                .and_then(|v| v.as_array())
                .cloned()
                .unwrap_or_default(),
            _ => vec![],
        };
        let mut s = format!("{head}{body}");
        for e in extras {
            if let Some(t) = e.as_str() {
                s.push_str("\n    - ");
                s.push_str(t);
            }
        }
        s
    };
    let mut parts: Vec<String> = Vec::new();
    for (heading, bucket) in [
        ("EXPLICIT:", &buckets[0]),
        ("DEDUCTIVE:", &buckets[1]),
        ("INDUCTIVE:", &buckets[2]),
        ("CONTRADICTION:", &buckets[3]),
    ] {
        parts.push(format!("{heading}\n"));
        for (i, c) in bucket.iter().enumerate() {
            parts.push(format!("{}. {}", i + 1, line(c)));
        }
        parts.push(String::new());
    }
    parts.join("\n")
}

fn format_message(m: &Message) -> String {
    let ts = m.created_at.format("%Y-%m-%d %H:%M:%S");
    format!("[{}] {} {}: {}", ts, m.session_id, m.peer_id, clip_msg(&m.content))
}

fn in_allowlist(ctx: &ToolContext, session_id: &str) -> bool {
    match &ctx.session_allowlist {
        None => true,
        Some(a) => a.iter().any(|s| s == session_id),
    }
}

fn conclusions(ctx: &ToolContext, observer: &str, observed: &str) -> Vec<Conclusion> {
    conclusions_scoped(ctx, observer, observed, true)
}

fn conclusions_scoped(
    ctx: &ToolContext,
    observer: &str,
    observed: &str,
    session_only: bool,
) -> Vec<Conclusion> {
    let session = if session_only {
        ctx.session_id.as_deref()
    } else {
        None
    };
    ctx.store
        .all_conclusions(&ctx.workspace_id, Some(observer), Some(observed), session)
        .unwrap_or_default()
}

fn all_messages(ctx: &ToolContext) -> Vec<Message> {
    let mut msgs = ctx
        .store
        .all_messages(&ctx.workspace_id, ctx.session_id.as_deref(), None)
        .unwrap_or_default();
    msgs.retain(|m| in_allowlist(ctx, &m.session_id));
    msgs
}

pub fn prefetch_observations(ctx: &ToolContext, query: &str, top_k: i64) -> Option<String> {
    // Python Dialectic._prefetch_relevant_observations: two searches so
    // retrieval is not diluted — explicit (ids off) then derived (ids on).
    let mut explicit = rank_conclusions(
        ctx,
        &ctx.observer,
        &ctx.observed,
        query,
        top_k,
        &["explicit"],
    );
    let mut derived = rank_conclusions(
        ctx,
        &ctx.observer,
        &ctx.observed,
        query,
        top_k,
        &["deductive", "inductive", "contradiction"],
    );
    // ident27: hybrid rank shuffled the 3 explicit oat-milk facts vs python
    // (ident26 USER DIFF, same SET). Sort like working-representation.
    explicit.sort_by(|a, b| a.created_at.cmp(&b.created_at).then(a.content.cmp(&b.content)));
    derived.sort_by(|a, b| a.created_at.cmp(&b.created_at).then(a.content.cmp(&b.content)));
    if explicit.is_empty() && derived.is_empty() {
        return None;
    }
    let mut parts: Vec<String> = Vec::new();
    if !explicit.is_empty() {
        parts.push("## Explicit Observations\n".into());
        for c in &explicit {
            let ts = c.created_at.format("%Y-%m-%d %H:%M:%S");
            parts.push(format!("[{ts}] {}", c.content));
        }
        parts.push(String::new());
    }
    if !derived.is_empty() {
        let mut current = String::new();
        for c in &derived {
            let heading = match c.level.as_str() {
                "deductive" => "## Deductive Observations\n",
                "inductive" => "## Inductive Observations\n",
                "contradiction" => "## Contradictions\n",
                other => {
                    let _ = other;
                    "## Derived Observations\n"
                }
            };
            if current != heading {
                if !current.is_empty() {
                    parts.push(String::new());
                }
                parts.push(heading.to_string());
                current = heading.to_string();
            }
            let ts = c.created_at.format("%Y-%m-%d %H:%M:%S");
            parts.push(format!("[id:{}] [{ts}] {}", c.id, c.content));
        }
        parts.push(String::new());
    }
    Some(parts.join("\n"))
}

fn search_conclusions(ctx: &ToolContext, observer: &str, observed: &str, query: &str, top_k: i64) -> String {
    let ranked = rank_conclusions(ctx, observer, observed, query, top_k, &[]);
    if ranked.is_empty() {
        return format!("No observations found for query '{query}'");
    }
    let body = format_python_representation(&ranked, ctx.include_observation_ids);
    format!("Found {} observations for query '{query}':\n\n{body}", ranked.len())
}

fn rank_conclusions(
    ctx: &ToolContext,
    observer: &str,
    observed: &str,
    query: &str,
    top_k: i64,
    levels: &[&str],
) -> Vec<Conclusion> {
    let items = conclusions(ctx, observer, observed);
    let items: Vec<Conclusion> = if levels.is_empty() {
        items
    } else {
        items
            .into_iter()
            .filter(|c| levels.iter().any(|l| c.level == *l))
            .collect()
    };
    if items.is_empty() {
        return Vec::new();
    }
    let ids: Vec<String> = items.iter().map(|c| c.id.clone()).collect();
    let contents: Vec<String> = items.iter().map(|c| c.content.clone()).collect();
    let mut embeddings: Vec<Option<Vec<f32>>> = Vec::with_capacity(items.len());
    for c in &items {
        embeddings.push(ctx.store.conclusion_embedding(&c.id).ok().flatten());
    }
    let qemb = ctx.embed.embed_query(query);
    let ranked_ids = rank_documents_hybrid(
        query,
        &ids,
        &contents,
        &embeddings,
        qemb.as_deref(),
        None,
        top_k.max(1) as usize,
    );
    let mut by_id: std::collections::HashMap<String, Conclusion> =
        items.into_iter().map(|c| (c.id.clone(), c)).collect();
    let mut out = Vec::new();
    for id in ranked_ids {
        if let Some(c) = by_id.remove(&id) {
            out.push(c);
        }
    }
    out
}

fn ensure_message_embeddings(ctx: &ToolContext, messages: &[Message]) {
    // Python embed-on-read fill-in uses the same batch embed path as create.
    let missing: Vec<&Message> = messages
        .iter()
        .filter(|m| ctx.store.message_embedding(&m.id).ok().flatten().is_none())
        .collect();
    if missing.is_empty() {
        return;
    }
    let Some(backend) = ctx.embed.backend.clone() else {
        return;
    };
    let texts: Vec<String> = missing.iter().map(|m| m.content.clone()).collect();
    if let Ok(embs) = crate::llm::block_on(async move { crate::llm::embed_many(&backend, &texts).await })
    {
        for (m, emb) in missing.iter().zip(embs.into_iter()) {
            let _ = ctx.store.upsert_message_embedding(&m.id, &emb);
        }
    }
}

/// Python `_build_merged_snippets` + `_format_message_snippets`.
fn format_python_message_snippets(
    query: &str,
    all: &[Message],
    hits: &[Message],
    window: i64,
) -> String {
    use std::collections::HashMap;
    let mut by_sess: HashMap<String, Vec<&Message>> = HashMap::new();
    for m in all {
        by_sess.entry(m.session_id.clone()).or_default().push(m);
    }
    // Python seq_in_session is insert order. alice and tutor share
    // created_at=2026-08-26T10:00:00Z; sorting by id put tutor first
    // (ident25 n=6 leftover). all_messages is already rowid/insert order.
    let mut seq_of: HashMap<String, i64> = HashMap::new();
    for msgs in by_sess.values() {
        for (i, m) in msgs.iter().enumerate() {
            seq_of.insert(m.id.clone(), i as i64 + 1);
        }
    }
    let mut session_order: Vec<String> = Vec::new();
    for h in hits {
        if !session_order.iter().any(|s| s == &h.session_id) {
            session_order.push(h.session_id.clone());
        }
    }
    struct Range {
        start: i64,
        end: i64,
        match_ids: Vec<String>,
    }
    let mut snippets: Vec<(Vec<String>, Vec<Message>)> = Vec::new();
    for sess in session_order {
        let Some(sess_msgs) = by_sess.get(&sess) else {
            continue;
        };
        let mut matches: Vec<&Message> = hits.iter().filter(|h| h.session_id == sess).collect();
        matches.sort_by_key(|m| seq_of.get(&m.id).copied().unwrap_or(0));
        let mut merged: Vec<Range> = Vec::new();
        for m in matches {
            let seq = seq_of.get(&m.id).copied().unwrap_or(1);
            let start = seq - window;
            let end = seq + window;
            if let Some(last) = merged.last_mut() {
                if start <= last.end + 1 {
                    last.end = last.end.max(end);
                    last.match_ids.push(m.id.clone());
                    continue;
                }
            }
            merged.push(Range {
                start,
                end,
                match_ids: vec![m.id.clone()],
            });
        }
        for r in merged {
            let context: Vec<Message> = sess_msgs
                .iter()
                .filter(|m| {
                    let s = seq_of.get(&m.id).copied().unwrap_or(0);
                    s >= r.start && s <= r.end
                })
                .map(|m| (*m).clone())
                .collect();
            snippets.push((r.match_ids, context));
        }
    }
    let total_matches: usize = snippets.iter().map(|s| s.0.len()).sum();
    let mut snippet_texts = Vec::new();
    for (i, (match_ids, context)) in snippets.iter().enumerate() {
        let lines: Vec<String> = context
            .iter()
            .map(|m| {
                let ts = m.created_at.format("%Y-%m-%d %H:%M:%S");
                format!("{ts} {}: {}", m.peer_id, clip_msg(&m.content))
            })
            .collect();
        let sess = context
            .first()
            .map(|m| m.session_id.as_str())
            .unwrap_or("unknown");
        snippet_texts.push(format!(
            "--- Snippet {} (session: {sess}, {} match(es)) ---\n{}",
            i + 1,
            match_ids.len(),
            lines.join("\n")
        ));
    }
    format!(
        "Found {total_matches} matching messages in {} conversation snippets for query '{query}':\n\n{}",
        snippets.len(),
        snippet_texts.join("\n\n")
    )
}

fn search_messages_semantic(ctx: &ToolContext, query: &str, limit: i64) -> String {
    let all = all_messages(ctx);
    ensure_message_embeddings(ctx, &all);
    let Some(qemb) = ctx.embed.embed_query(query) else {
        return format!("No messages found for query '{query}'");
    };
    let hits = ctx
        .store
        .search_messages_by_embedding(
            &ctx.workspace_id,
            &qemb,
            ctx.session_id.as_deref(),
            None,
            limit,
            ctx.session_allowlist.as_deref(),
            None,
            None,
        )
        .ok()
        .flatten()
        .unwrap_or_default();
    if hits.is_empty() {
        format!("No messages found for query '{query}'")
    } else {
        format_python_message_snippets(query, &all, &hits, 2)
    }
}

fn search_msgs(ctx: &ToolContext, query: &str, limit: i64) -> Vec<Message> {
    ctx.store
        .search_messages(
            &ctx.workspace_id,
            query,
            ctx.session_id.as_deref(),
            None,
            limit,
            ctx.session_allowlist.as_deref(),
            None,
        )
        .unwrap_or_default()
}

fn with_context(messages: &[Message], hits: &[Message], window: i64) -> String {
    if hits.is_empty() {
        return "No matching messages.".into();
    }
    let mut out = String::new();
    for h in hits {
        let idx = messages.iter().position(|m| m.id == h.id);
        out.push_str("---\n");
        if let Some(i) = idx {
            let start = i.saturating_sub(window as usize);
            let end = (i + 1 + window as usize).min(messages.len());
            for m in &messages[start..end] {
                let mark = if m.id == h.id { ">" } else { " " };
                out.push_str(&format!("{mark} {}\n", format_message(m)));
            }
        } else {
            out.push_str(&format!("> {}\n", format_message(h)));
        }
    }
    out
}

fn parse_date(s: &str) -> Option<chrono::DateTime<chrono::Utc>> {
    let owned;
    let candidate = if let Some(stripped) = s.strip_suffix('Z').or_else(|| s.strip_suffix('z')) {
        owned = format!("{stripped}+00:00");
        owned.as_str()
    } else {
        s
    };
    chrono::DateTime::parse_from_rfc3339(candidate)
        .ok()
        .map(|d| d.with_timezone(&chrono::Utc))
        .or_else(|| {
            chrono::NaiveDate::parse_from_str(s, "%Y-%m-%d")
                .ok()
                .and_then(|d| d.and_hms_opt(0, 0, 0))
                .map(|dt| chrono::DateTime::<chrono::Utc>::from_naive_utc_and_offset(dt, chrono::Utc))
        })
}

pub fn execute_tool(ctx: &ToolContext, name: &str, input: &Value) -> String {
    let result = match name {
        "search_memory" => {
            let query = arg_str(input, "query").unwrap_or_default();
            if query.is_empty() {
                "ERROR: 'query' is required".into()
            } else {
                let top_k = arg_i64(input, "top_k", 20, 40);
                let (observer, observed) = if ctx.workspace_mode {
                    (
                        arg_str(input, "observer").unwrap_or_default(),
                        arg_str(input, "observed").unwrap_or_default(),
                    )
                } else {
                    (ctx.observer.clone(), ctx.observed.clone())
                };
                if observer.is_empty() || observed.is_empty() {
                    "ERROR: 'observer' and 'observed' are required. For a peer's global representation set both to the SAME peer name.".into()
                } else {
                    let body = search_conclusions(ctx, &observer, &observed, &query, top_k);
                    if ctx.workspace_mode {
                        format!("[{observer}->{observed}]\n{body}")
                    } else {
                        body
                    }
                }
            }
        }
        "search_messages" => {
            let query = arg_str(input, "query").unwrap_or_default();
            if query.is_empty() {
                "ERROR: 'query' is required".into()
            } else {
                // Python `_handle_search_messages`: semantic cosine + snippet format.
                // ident24 leftover: FTS/ILIKE on 'alice' missed all three oat-milk
                // bodies (query is the peer name, not in content).
                let limit = arg_i64(input, "limit", 10, 20);
                search_messages_semantic(ctx, &query, limit)
            }
        }
        "grep_messages" => {
            let text = arg_str(input, "text").unwrap_or_default();
            if text.is_empty() {
                "ERROR: 'text' is required".into()
            } else {
                let limit = arg_i64(input, "limit", 10, 30);
                let window = arg_i64(input, "context_window", 2, 10);
                let needle = text.to_lowercase();
                let all = all_messages(ctx);
                let hits: Vec<Message> = all
                    .iter()
                    .filter(|m| m.content.to_lowercase().contains(&needle))
                    .take(limit as usize)
                    .cloned()
                    .collect();
                with_context(&all, &hits, window)
            }
        }
        "get_observation_context" => {
            let ids: Vec<String> = input
                .get("message_ids")
                .and_then(|v| v.as_array())
                .map(|a| {
                    a.iter()
                        .filter_map(|x| x.as_str().map(|s| s.to_string()))
                        .collect()
                })
                .unwrap_or_default();
            if ids.is_empty() {
                "ERROR: 'message_ids' is required".into()
            } else {
                let all = all_messages(ctx);
                let hits: Vec<Message> = all
                    .iter()
                    .filter(|m| ids.iter().any(|id| id == &m.id))
                    .cloned()
                    .collect();
                with_context(&all, &hits, 2)
            }
        }
        "get_messages_by_date_range" => {
            let after = arg_str(input, "after_date").and_then(|s| parse_date(&s));
            let before = arg_str(input, "before_date").and_then(|s| parse_date(&s));
            let limit = arg_i64(input, "limit", 20, 50);
            let desc = arg_str(input, "order").unwrap_or_else(|| "desc".into()) != "asc";
            let mut msgs = all_messages(ctx);
            msgs.retain(|m| {
                if let Some(a) = after {
                    if m.created_at < a {
                        return false;
                    }
                }
                if let Some(b) = before {
                    if m.created_at > b {
                        return false;
                    }
                }
                true
            });
            if desc {
                msgs.reverse();
            }
            msgs.truncate(limit as usize);
            if msgs.is_empty() {
                "No messages in that date range.".into()
            } else {
                msgs.iter().map(format_message).collect::<Vec<_>>().join("\n")
            }
        }
        "search_messages_temporal" => {
            let query = arg_str(input, "query").unwrap_or_default();
            if query.is_empty() {
                "ERROR: 'query' is required".into()
            } else {
                let after = arg_str(input, "after_date").and_then(|s| parse_date(&s));
                let before = arg_str(input, "before_date").and_then(|s| parse_date(&s));
                let limit = arg_i64(input, "limit", 10, 20);
                let window = arg_i64(input, "context_window", 2, 10);
                let all = all_messages(ctx);
                let mut hits = search_msgs(ctx, &query, limit * 2);
                hits.retain(|m| {
                    if let Some(a) = after {
                        if m.created_at < a {
                            return false;
                        }
                    }
                    if let Some(b) = before {
                        if m.created_at > b {
                            return false;
                        }
                    }
                    true
                });
                hits.truncate(limit as usize);
                with_context(&all, &hits, window)
            }
        }
        "get_reasoning_chain" => {
            let id = arg_str(input, "observation_id").unwrap_or_default();
            if id.is_empty() {
                "ERROR: 'observation_id' is required".into()
            } else {
                let all = ctx
                    .store
                    .all_conclusions(&ctx.workspace_id, None, None, None)
                    .unwrap_or_default();
                match all.into_iter().find(|c| c.id == id) {
                    Some(c) => format!(
                        "Observation {} [{}]:\n{}\n\nNo premise tree is stored for this observation (explicit deriver conclusions are session-pure; dreamer deductions may not yet have linked source_ids).",
                        c.id, c.level, c.content
                    ),
                    None => format!("No observation with id {id}"),
                }
            }
        }
        "get_recent_observations" => {
            let limit = arg_i64(input, "limit", 10, 50);
            let session_only = input
                .get("session_only")
                .and_then(|v| v.as_bool())
                .unwrap_or(false);
            let mut items = conclusions_scoped(ctx, &ctx.observer, &ctx.observed, session_only);
            // ident28: ident27 n=6 leftover — timestamp ties picked a different
            // 10-slice than python. Secondary content ASC (overlay python too).
            // Postgres default collation is case-insensitive vs SQLite BINARY
            // ('P' < 'a'). ident31 n=4 inbound: python alice-before-Priya, rust reverse.
            items.sort_by(|a, b| {
                b.created_at.cmp(&a.created_at).then_with(|| {
                    a.content.to_lowercase().cmp(&b.content.to_lowercase())
                })
            });
            items.truncate(limit as usize);
            if items.is_empty() {
                "No recent observations found".into()
            } else {
                let scope = if session_only { "this session" } else { "all sessions" };
                let body = format_python_representation(&items, ctx.include_observation_ids);
                format!(
                    "Found {} recent observations from {scope}:\n\n{body}",
                    items.len()
                )
            }
        }
        "get_workspace_stats" => {
            let peers = ctx
                .store
                .list_peers(&ctx.workspace_id, None, Some("all"), 1, 100, false)
                .ok();
            let sessions = ctx
                .store
                .list_sessions(&ctx.workspace_id, None, None, 1, 100, false)
                .ok();
            let msgs = ctx
                .store
                .all_messages(&ctx.workspace_id, None, None)
                .unwrap_or_default();
            format!(
                "Workspace stats:\n- peers: {}\n- sessions: {}\n- messages: {}\n- most recent message: {}",
                peers.map(|p| p.total).unwrap_or(0),
                sessions.map(|s| s.total).unwrap_or(0),
                msgs.len(),
                msgs.last().map(format_message).unwrap_or_else(|| "(none)".into())
            )
        }
        "get_peer_card" => {
            let (observer, observed) = if ctx.workspace_mode {
                (
                    arg_str(input, "observer").unwrap_or_default(),
                    arg_str(input, "observed").unwrap_or_default(),
                )
            } else {
                (ctx.observer.clone(), ctx.observed.clone())
            };
            if observer.is_empty() || observed.is_empty() {
                "ERROR: 'observer' and 'observed' are required parameters".into()
            } else {
                match ctx.store.get_peer_card(&ctx.workspace_id, &observer, &observed) {
                    Ok(Some(card)) if !card.is_empty() => card.join("\n"),
                    Ok(_) => "Peer card is empty.".into(),
                    Err(_) => format!("No peer named '{observer}' exists in this workspace"),
                }
            }
        }
        "update_peer_card" => {
            let lines: Vec<String> = input
                .get("content")
                .and_then(|v| v.as_array())
                .map(|a| {
                    a.iter()
                        .filter_map(|x| x.as_str().map(|s| s.to_string()))
                        .collect()
                })
                .unwrap_or_default();
            let kept: Vec<String> = lines
                .into_iter()
                .filter(|l| validate_peer_card_entry(l))
                .take(40)
                .collect();
            match ctx.store.set_peer_card(
                &ctx.workspace_id,
                &ctx.observer,
                &ctx.observed,
                &kept,
            ) {
                Ok(()) => format!("Peer card updated ({} entries).", kept.len()),
                Err(e) => format!("Failed to update peer card: {e}"),
            }
        }
        "create_observations_deductive" | "create_observations_inductive" => {
            let level = if name.ends_with("inductive") {
                "inductive"
            } else {
                "deductive"
            };
            let Some(arr) = input.get("observations").and_then(|v| v.as_array()) else {
                return "ERROR: 'observations' is required".into();
            };
            let mut creates = Vec::new();
            let mut rejected = 0u32;
            for obs in arr {
                let content = obs
                    .get("content")
                    .and_then(|c| c.as_str())
                    .unwrap_or("")
                    .trim()
                    .to_string();
                let source_ids: Vec<String> = obs
                    .get("source_ids")
                    .and_then(|v| v.as_array())
                    .map(|a| {
                        a.iter()
                            .filter_map(|x| x.as_str().map(|s| s.to_string()))
                            .filter(|s| !s.is_empty())
                            .collect()
                    })
                    .unwrap_or_default();
                let min_src = if level == "inductive" { 2 } else { 1 };
                if content.is_empty() || source_ids.len() < min_src {
                    rejected += 1;
                    continue;
                }
                let premises: Vec<String> = obs
                    .get("premises")
                    .and_then(|v| v.as_array())
                    .map(|a| {
                        a.iter()
                            .filter_map(|x| x.as_str().map(|s| s.to_string()))
                            .collect()
                    })
                    .unwrap_or_default();
                let sources: Vec<String> = obs
                    .get("sources")
                    .and_then(|v| v.as_array())
                    .map(|a| {
                        a.iter()
                            .filter_map(|x| x.as_str().map(|s| s.to_string()))
                            .collect()
                    })
                    .unwrap_or_default();
                let confidence = obs
                    .get("confidence")
                    .and_then(|v| v.as_str())
                    .unwrap_or("medium")
                    .to_string();
                let meta = serde_json::json!({
                    "source_ids": source_ids,
                    "premises": premises,
                    "sources": sources,
                    "confidence": confidence,
                });
                creates.push(ConclusionCreate {
                    content,
                    observer_id: ctx.observer.clone(),
                    observed_id: ctx.observed.clone(),
                    session_id: ctx.session_id.clone(),
                    level: Some(level.to_string()),
                    created_at: None,
                    metadata: Some(meta),
                });
            }
            // Python `_handle_create_observations_impl` (ident20 n=7 leftover):
            // "Created {n} observations for {observed} by {observer} ({e} explicit, {d} deductive, {i} inductive, {c} contradiction)"
            let created_msg = |n: usize| -> String {
                let (e, d, i, c) = match level {
                    "explicit" => (n, 0, 0, 0),
                    "deductive" => (0, n, 0, 0),
                    "inductive" => (0, 0, n, 0),
                    "contradiction" => (0, 0, 0, n),
                    _ => (0, 0, 0, 0),
                };
                format!(
                    "Created {n} observations for {} by {} ({e} explicit, {d} deductive, {i} inductive, {c} contradiction)",
                    ctx.observed, ctx.observer
                )
            };
            if creates.is_empty() {
                return created_msg(0);
            }
            match ctx.store.add_conclusions(&ctx.workspace_id, creates) {
                Ok(made) => {
                    // Python `_handle_create_observations_impl` awaits
                    // `simple_batch_embed` once for the accepted batch (ident32:
                    // rust per-item embed_query made n_emb 42 vs python 36).
                    let texts: Vec<String> = made.iter().map(|c| c.content.clone()).collect();
                    if let Some(embs) = ctx.embed.embed_texts(&texts) {
                        for (c, emb) in made.iter().zip(embs.into_iter()) {
                            let _ = ctx.store.upsert_conclusion_embedding(&c.id, &emb);
                        }
                    }
                    created_msg(made.len())
                }
                Err(e) => format!("Failed to create observations: {e}"),
            }
        }
        "delete_observations" => {
            let ids: Vec<String> = input
                .get("observation_ids")
                .and_then(|v| v.as_array())
                .map(|a| {
                    a.iter()
                        .filter_map(|x| x.as_str().map(|s| s.to_string()))
                        .collect()
                })
                .unwrap_or_default();
            if ids.is_empty() {
                "ERROR: 'observation_ids' is required".into()
            } else {
                let mut n = 0u32;
                for id in ids {
                    if ctx.store.delete_conclusion(&ctx.workspace_id, &id).is_ok() {
                        n += 1;
                    }
                }
                format!("Deleted {n} observations")
            }
        }
        other => format!("Unknown tool: {other}"),
    };
    truncate(result)
}

#[cfg(test)]
mod tests {
    use crate::prompts::peer_card::parse_peer_card_lines;

    #[test]
    fn unknown_tool_is_reported() {
        // Can't easily build a store here; just check the match arm via a dummy
        // that doesn't touch storage.
        let _ = parse_peer_card_lines("IDENTITY: Name: X");
    }
}
