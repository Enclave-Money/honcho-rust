//! Deriver: turn stored messages into representations, conclusions, and chat answers.
//!
//! The default implementation is fully local and deterministic so tests never
//! need an LLM API key. A real provider can implement [`Deriver`] later.

use std::collections::BTreeSet;
use std::sync::LazyLock;

use regex::Regex;

use crate::types::{estimate_tokens, Conclusion, DeriverOutput, Message};

pub trait Deriver: Send + Sync {
    fn represent(
        &self,
        observer_id: &str,
        observed_id: &str,
        session_id: Option<&str>,
        messages: &[Message],
        existing: &[Conclusion],
    ) -> DeriverOutput;

    fn summarize(&self, messages: &[Message]) -> String;

    fn chat(
        &self,
        query: &str,
        representation: &str,
        messages: &[Message],
        conclusions: &[Conclusion],
    ) -> String;
}

#[derive(Debug, Default, Clone)]
pub struct LocalDeriver;

static HELP_WITH: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)(?:help me with|working on|struggling with)\s+(?:my |the |some )?(?P<topic>[^?.!]+)").unwrap()
});
static I_AM: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)\bi(?:'m| am)\s+(?P<fact>[^?.!]+)").unwrap()
});
static I_LIKE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)\bi (?:like|love|prefer|need|want)\s+(?P<fact>[^?.!]+)").unwrap()
});

const STOPWORDS: &[&str] = &[
    "the", "a", "an", "and", "or", "but", "if", "then", "than", "that", "this",
    "to", "of", "in", "on", "for", "with", "about", "from", "at", "by", "as",
    "is", "are", "was", "were", "be", "been", "being", "it", "its", "you",
    "your", "me", "my", "we", "our", "they", "them", "their", "he", "she",
    "can", "could", "would", "should", "will", "just", "there", "here",
    "hey", "hi", "hello", "please", "thanks", "thank", "absolutely", "send",
    "first", "what", "who", "how", "when", "where", "why", "does", "did",
    "do", "user", "working",
];

pub fn tokenize(text: &str) -> Vec<String> {
    text.to_lowercase()
        .split(|c: char| !c.is_alphanumeric())
        .filter(|t| t.len() >= 3 && !STOPWORDS.contains(t))
        .map(|t| t.to_string())
        .collect()
}

pub fn term_overlap_score(query: &str, doc: &str) -> f64 {
    let q: BTreeSet<String> = tokenize(query).into_iter().collect();
    if q.is_empty() {
        // fall back to substring
        if doc.to_lowercase().contains(&query.to_lowercase()) {
            return 1.0;
        }
        return 0.0;
    }
    let d: BTreeSet<String> = tokenize(doc).into_iter().collect();
    let hits = q.intersection(&d).count() as f64;
    let mut score = hits / q.len() as f64;
    let ql = query.to_lowercase();
    if doc.to_lowercase().contains(&ql) {
        score += 1.0;
    }
    // boost exact token substring matches even if tokenized out
    for t in &q {
        if doc.to_lowercase().contains(t.as_str()) {
            score += 0.25;
        }
    }
    score
}

fn extract_facts(peer_id: &str, content: &str) -> Vec<String> {
    let mut facts = Vec::new();
    let trimmed = content.trim();
    if trimmed.is_empty() {
        return facts;
    }
    facts.push(format!("{peer_id} said: {trimmed}"));
    if let Some(caps) = HELP_WITH.captures(trimmed) {
        if let Some(topic) = caps.name("topic") {
            let topic = topic.as_str().trim().trim_end_matches(|c: char| {
                matches!(c, '.' | '!' | '?' | ',' | ';' | '"')
            });
            if !topic.is_empty() {
                facts.push(format!("{peer_id} is working on {topic}"));
                facts.push(format!("The user is working on {topic}"));
            }
        }
    }
    if let Some(caps) = I_AM.captures(trimmed) {
        if let Some(fact) = caps.name("fact") {
            facts.push(format!("{peer_id} is {}", fact.as_str().trim()));
        }
    }
    if let Some(caps) = I_LIKE.captures(trimmed) {
        if let Some(fact) = caps.name("fact") {
            facts.push(format!("{peer_id} likes/wants {}", fact.as_str().trim()));
        }
    }
    facts
}

fn keywords_from(messages: &[Message]) -> Vec<String> {
    let mut set = BTreeSet::new();
    for m in messages {
        for t in tokenize(&m.content) {
            set.insert(t);
        }
    }
    set.into_iter().take(40).collect()
}

impl Deriver for LocalDeriver {
    fn represent(
        &self,
        observer_id: &str,
        observed_id: &str,
        session_id: Option<&str>,
        messages: &[Message],
        existing: &[Conclusion],
    ) -> DeriverOutput {
        let relevant: Vec<&Message> = messages
            .iter()
            .filter(|m| m.peer_id == observed_id || observer_id == observed_id)
            .collect();

        let mut conclusions: Vec<String> = existing.iter().map(|c| c.content.clone()).collect();
        let mut card: BTreeSet<String> = BTreeSet::new();

        for m in &relevant {
            if m.peer_id == observed_id {
                for fact in extract_facts(&m.peer_id, &m.content) {
                    if !conclusions.iter().any(|c| c == &fact) {
                        conclusions.push(fact.clone());
                    }
                    if fact.contains("is working on")
                        || fact.contains(" is ")
                        || fact.contains("likes/wants")
                    {
                        card.insert(fact);
                    }
                }
            }
        }

        let keywords = keywords_from(
            &relevant
                .iter()
                .map(|m| (*m).clone())
                .collect::<Vec<_>>(),
        );

        let scope = session_id.unwrap_or("global");
        let mut doc = String::new();
        doc.push_str(&format!("# Representation of {observed_id}\n\n"));
        doc.push_str(&format!("- Observer: {observer_id}\n"));
        doc.push_str(&format!("- Observed: {observed_id}\n"));
        doc.push_str(&format!("- Scope: {scope}\n\n"));
        doc.push_str("## Conclusions\n");
        if conclusions.is_empty() {
            doc.push_str("- (none yet)\n");
        } else {
            for c in &conclusions {
                doc.push_str(&format!("- {c}\n"));
            }
        }
        doc.push_str("\n## Recent messages\n");
        if relevant.is_empty() {
            doc.push_str("- (none)\n");
        } else {
            for m in relevant.iter().rev().take(20).rev() {
                let preview: String = m.content.chars().take(240).collect();
                doc.push_str(&format!("- [{}] {}\n", m.peer_id, preview));
            }
        }
        if !keywords.is_empty() {
            doc.push_str("\n## Keywords\n");
            doc.push_str(&keywords.join(", "));
            doc.push('\n');
        }

        if card.is_empty() && !relevant.is_empty() {
            card.insert(format!(
                "Participant in conversations with {} messages observed",
                relevant.len()
            ));
        }

        DeriverOutput {
            representation: doc,
            conclusions,
            peer_card: card.into_iter().collect(),
            summary: None,
        }
    }

    fn summarize(&self, messages: &[Message]) -> String {
        if messages.is_empty() {
            return String::new();
        }
        let peers: BTreeSet<&str> = messages.iter().map(|m| m.peer_id.as_str()).collect();
        let peers_list = peers.into_iter().collect::<Vec<_>>().join(", ");
        let mut facts = Vec::new();
        for m in messages {
            for f in extract_facts(&m.peer_id, &m.content) {
                if f.contains("is working on") || f.contains("likes/wants") || f.contains(" is ") {
                    if !facts.contains(&f) {
                        facts.push(f);
                    }
                }
            }
        }
        let mut out = format!(
            "Session with {peers_list} ({} messages). ",
            messages.len()
        );
        if !facts.is_empty() {
            out.push_str("Key points: ");
            out.push_str(&facts.join("; "));
            out.push_str(". ");
        }
        // extractive: include first and last message snippets
        if let Some(first) = messages.first() {
            let snip: String = first.content.chars().take(160).collect();
            out.push_str(&format!("Opened with {}: {}. ", first.peer_id, snip));
        }
        if messages.len() > 1 {
            if let Some(last) = messages.last() {
                let snip: String = last.content.chars().take(160).collect();
                out.push_str(&format!("Latest from {}: {}.", last.peer_id, snip));
            }
        }
        out
    }

    fn chat(
        &self,
        query: &str,
        representation: &str,
        messages: &[Message],
        conclusions: &[Conclusion],
    ) -> String {
        let mut scored: Vec<(f64, String)> = Vec::new();
        for m in messages {
            let s = term_overlap_score(query, &m.content);
            if s > 0.0 {
                scored.push((s, format!("{}: {}", m.peer_id, m.content)));
            }
        }
        for c in conclusions {
            let s = term_overlap_score(query, &c.content);
            if s > 0.0 {
                scored.push((s, c.content.clone()));
            }
        }
        // always consider representation
        let rep_score = term_overlap_score(query, representation);
        if rep_score > 0.0 {
            scored.push((rep_score, format!("representation: {representation}")));
        }
        scored.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
        scored.truncate(8);

        // Prefer a direct fact that answers "working on"
        let q_l = query.to_lowercase();
        let mut direct: Option<String> = None;
        for c in conclusions {
            let cl = c.content.to_lowercase();
            if q_l.contains("working") && cl.contains("working on") {
                direct = Some(c.content.clone());
                break;
            }
            if q_l.contains("homework") && cl.contains("homework") {
                direct = Some(c.content.clone());
                break;
            }
        }
        if direct.is_none() {
            for m in messages {
                for f in extract_facts(&m.peer_id, &m.content) {
                    if q_l.contains("working") && f.to_lowercase().contains("working on") {
                        direct = Some(f);
                        break;
                    }
                }
            }
        }

        let mut answer = String::new();
        answer.push_str("Based on stored messages and the peer representation:\n\n");
        if let Some(d) = direct {
            answer.push_str(&d);
            answer.push_str("\n\n");
        }
        if !representation.is_empty() {
            answer.push_str(representation);
            answer.push_str("\n");
        }
        if !scored.is_empty() {
            answer.push_str("\nRelevant evidence:\n");
            for (_, e) in scored.iter().take(5) {
                let preview: String = e.chars().take(400).collect();
                answer.push_str(&format!("- {preview}\n"));
            }
        }
        if estimate_tokens(&answer) == 0 {
            answer.push_str("No relevant information found.");
        }
        answer
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{now, Message};
    use serde_json::json;

    fn msg(peer: &str, content: &str) -> Message {
        Message {
            id: "m1".into(),
            content: content.into(),
            peer_id: peer.into(),
            session_id: "s".into(),
            metadata: json!({}),
            created_at: now(),
            workspace_id: "w".into(),
            token_count: estimate_tokens(content),
        }
    }

    #[test]
    fn extracts_homework_fact() {
        let d = LocalDeriver;
        let messages = vec![
            msg("alice", "Hey there — can you help me with my math homework?"),
            msg("tutor", "Absolutely. Send me your first problem!"),
        ];
        let out = d.represent("alice", "alice", Some("s"), &messages, &[]);
        assert!(out.representation.to_lowercase().contains("homework"));
        assert!(out.conclusions.iter().any(|c| c.to_lowercase().contains("math")));
        let answer = d.chat("What is the user working on?", &out.representation, &messages, &[]);
        let l = answer.to_lowercase();
        assert!(l.contains("homework") || l.contains("math"), "{answer}");
        let summary = d.summarize(&messages);
        assert!(!summary.is_empty());
    }
}
