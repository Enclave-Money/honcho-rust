//! Python Honcho prompt templates, copied verbatim.
//!
//! Source: `/workspace/honcho/src/{deriver,dialectic,dreamer,utils}/`.
//! Do not paraphrase these strings.

pub mod deriver;
pub mod dialectic;
pub mod dream;
pub mod peer_card;
pub mod summary;
pub mod tools;

use chrono::{DateTime, Utc};

/// Python `src.utils.formatting.format_new_turn_with_timestamp`.
pub fn format_new_turn_with_timestamp(
    content: &str,
    created_at: DateTime<Utc>,
    speaker: &str,
) -> String {
    let ts = created_at.format("%Y-%m-%d %H:%M:%S");
    format!("{ts} {speaker}: {content}")
}

/// Format a message list the way the Python deriver/summarizer does.
pub fn format_messages(messages: &[honcho_core::types::Message]) -> String {
    messages
        .iter()
        .map(|m| format_new_turn_with_timestamp(&m.content, m.created_at, &m.peer_id))
        .collect::<Vec<_>>()
        .join("\n")
}

/// Python `Representation.format_as_markdown` (HTTP representation body).
/// Dialect / deriver prompts still use [`format_explicit_observations`].
pub fn format_working_representation_markdown(
    conclusions: &[honcho_core::types::Conclusion],
) -> String {
    let mut explicit = Vec::new();
    let mut deductive = Vec::new();
    let mut inductive = Vec::new();
    let mut contradiction = Vec::new();
    for c in conclusions {
        match c.level.as_str() {
            "deductive" => deductive.push(c),
            "inductive" => inductive.push(c),
            "contradiction" => contradiction.push(c),
            _ => explicit.push(c),
        }
    }
    // Python merge_representation: sort by created_at ASC. Equal timestamps go
    // through list(set(...)) (hash order). Secondary content sort is the
    // stable stand-in so rust is deterministic; ident16 python alice/tutor
    // markdown matched lexicographic content among pinned timestamps.
    let by_time_then_content = |a: &&honcho_core::types::Conclusion, b: &&honcho_core::types::Conclusion| {
        a.created_at.cmp(&b.created_at).then(a.content.cmp(&b.content))
    };
    explicit.sort_by(by_time_then_content);
    deductive.sort_by(by_time_then_content);
    inductive.sort_by(by_time_then_content);
    contradiction.sort_by(by_time_then_content);
    let mut parts: Vec<String> = Vec::new();
    let stamp = |ts: chrono::DateTime<chrono::Utc>| ts.format("%Y-%m-%d %H:%M:%S").to_string();
    if !explicit.is_empty() {
        parts.push("## Explicit Observations\n".into());
        for c in &explicit {
            parts.push(format!("[{}] {}", stamp(c.created_at), c.content));
        }
        parts.push(String::new());
    }
    if !deductive.is_empty() {
        parts.push("## Deductive Observations\n".into());
        for c in &deductive {
            parts.push(format!("[{}] {}", stamp(c.created_at), c.content));
            parts.push(String::new());
        }
        parts.push(String::new());
    }
    if !inductive.is_empty() {
        parts.push("## Inductive Observations\n".into());
        for c in &inductive {
            parts.push(format!("[{}] {}", stamp(c.created_at), c.content));
            parts.push(String::new());
        }
        parts.push(String::new());
    }
    if !contradiction.is_empty() {
        parts.push("## Contradictions\n".into());
        for c in &contradiction {
            parts.push(format!(" **CONTRADICTION**: {}", c.content));
            parts.push(String::new());
        }
        parts.push(String::new());
    }
    parts.join("\n")
}

/// Python `Representation.__str__` for explicit-only observations (dialect/prompts).
pub fn format_explicit_observations(items: &[(String, DateTime<Utc>)]) -> String {
    let mut parts = vec!["EXPLICIT:\n".to_string()];
    for (i, (content, ts)) in items.iter().enumerate() {
        let stamp = ts.format("%Y-%m-%d %H:%M:%S");
        parts.push(format!("{}. [{}] {}", i + 1, stamp, content));
    }
    parts.push(String::new());
    parts.push("DEDUCTIVE:\n".into());
    parts.push(String::new());
    parts.push("INDUCTIVE:\n".into());
    parts.push(String::new());
    parts.push("CONTRADICTION:\n".into());
    parts.push(String::new());
    parts.join("\n")
}

/// Exact `PromptRepresentation.model_json_schema()` from Python (`json.dumps`, default separators).
pub fn prompt_representation_json_schema() -> &'static str {
    r##"{"$defs": {"ExplicitObservationBase": {"properties": {"content": {"description": "The explicit observation", "title": "Content", "type": "string"}}, "required": ["content"], "title": "ExplicitObservationBase", "type": "object"}}, "description": "The representation format that is used when getting structured output from an LLM.", "properties": {"explicit": {"description": "Facts LITERALLY stated by the user - direct quotes or clear paraphrases only, no interpretation or inference. Example: ['The user is 25 years old', 'The user has a dog named Rover']", "items": {"$ref": "#/$defs/ExplicitObservationBase"}, "title": "Explicit", "type": "array"}}, "title": "PromptRepresentation", "type": "object"}"##
}

/// Python `_json_object_instruction(PromptRepresentation)` for OpenAI `json_object` mode.
/// Injected as a **system** message. User stays `minimal_deriver_prompt` only.
pub fn json_object_instruction() -> String {
    format!(
        "You must respond with a single JSON object (json) that conforms exactly to the following JSON schema. Do not include any text, markdown, or code fences outside the JSON object.\n\nJSON schema:\n{}",
        prompt_representation_json_schema()
    )
}

/// Python `structured_output.schema_instruction(PromptRepresentation)` (Anthropic last-message append).
/// Real PromptRepresentation schema, not a stub. Do not concatenate onto the OpenAI user prompt.
pub fn prompt_representation_schema_instruction() -> String {
    format!(
        "\n\nRespond with valid JSON matching this schema:\n{}",
        r##"{
  "$defs": {
    "ExplicitObservationBase": {
      "properties": {
        "content": {
          "description": "The explicit observation",
          "title": "Content",
          "type": "string"
        }
      },
      "required": [
        "content"
      ],
      "title": "ExplicitObservationBase",
      "type": "object"
    }
  },
  "description": "The representation format that is used when getting structured output from an LLM.",
  "properties": {
    "explicit": {
      "description": "Facts LITERALLY stated by the user - direct quotes or clear paraphrases only, no interpretation or inference. Example: ['The user is 25 years old', 'The user has a dog named Rover']",
      "items": {
        "$ref": "#/$defs/ExplicitObservationBase"
      },
      "title": "Explicit",
      "type": "array"
    }
  },
  "title": "PromptRepresentation",
  "type": "object"
}"##
    )
}

#[cfg(test)]
mod schema_instruction_tests {
    use super::*;

    #[test]
    fn json_object_instruction_matches_python() {
        let s = json_object_instruction();
        assert!(s.contains("(json)"), "lowercase json required for json_object:\n{s}");
        assert!(s.contains("Facts LITERALLY stated by the user"));
        assert!(s.contains("The explicit observation"));
        assert!(s.contains("ExplicitObservationBase"));
        assert!(s.contains("PromptRepresentation"));
        assert!(s.contains("\"The user is 25 years old\"") || s.contains("The user is 25 years old"));
        assert!(s.starts_with("You must respond with a single JSON object (json)"));
        assert!(s.contains("JSON schema:"));
        assert!(s.contains(prompt_representation_json_schema()));
    }

    #[test]
    fn schema_instruction_is_real_prompt_representation() {
        let s = prompt_representation_schema_instruction();
        assert!(s.contains("Facts LITERALLY stated by the user"));
        assert!(s.contains("ExplicitObservationBase"));
        assert!(s.contains("The explicit observation"));
    }

    #[test]
    fn dump_json_object_instruction() {
        std::fs::write("/tmp/rs-json-object-instruction.txt", json_object_instruction()).unwrap();
    }

    #[test]
    fn format_new_turn_uses_created_at_seconds() {
        let created = chrono::DateTime::parse_from_rfc3339("2026-08-26T10:00:00Z")
            .unwrap()
            .with_timezone(&chrono::Utc);
        let s = format_new_turn_with_timestamp(
            "I've been drinking oat milk in my coffee",
            created,
            "alice",
        );
        assert_eq!(
            s,
            "2026-08-26 10:00:00 alice: I've been drinking oat milk in my coffee"
        );
    }
}
