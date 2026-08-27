//! OpenAI-compatible function schemas matching Python `src/utils/agent_tools.py`.
//!
//! Python stores Anthropic-style `{name, description, input_schema}`. We emit
//! OpenAI `{type: function, function: {name, description, parameters}}` which
//! OpenRouter accepts. Names/descriptions/parameter fields are copied from
//! Python `TOOLS`.

use serde_json::{json, Value};

fn openai_fn(name: &str, description: &str, parameters: Value) -> Value {
    json!({
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": parameters,
        }
    })
}

pub fn search_memory() -> Value {
    openai_fn(
        "search_memory",
        "Search for observations in memory using semantic similarity. Use this to find relevant information about the peer when you need to recall specific details.",
        json!({
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Search query text"},
                "top_k": {"type": "integer", "description": "(Optional) number of results to return (default: 20, max: 40)", "default": 20}
            },
            "required": ["query"]
        }),
    )
}

pub fn search_memory_workspace() -> Value {
    openai_fn(
        "search_memory",
        "Search within a specific peer representation's memory using semantic similarity. You MUST specify observer and observed. To get a peer's global representation, set observer AND observed to the SAME peer name (this is where most information lives). Only use different observer/observed when seeking one peer's specific understanding of another.",
        json!({
            "type": "object",
            "properties": {
                "observer": {"type": "string", "description": "Name of the observer peer"},
                "observed": {"type": "string", "description": "Name of the observed peer"},
                "query": {"type": "string", "description": "Search query text"},
                "top_k": {"type": "integer", "description": "(Optional) number of results to return (default: 20, max: 40)", "default": 20}
            },
            "required": ["observer", "observed", "query"]
        }),
    )
}

pub fn search_messages() -> Value {
    openai_fn(
        "search_messages",
        "Search for messages using semantic similarity and retrieve conversation snippets. Returns matching messages with surrounding context (2 messages before and after). Nearby matches within the same session are merged into a single snippet to avoid repetition.",
        json!({
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Search query text to find relevant messages"},
                "limit": {"type": "integer", "description": "Maximum number of matching messages to return (default: 10, max: 20)", "default": 10}
            },
            "required": ["query"]
        }),
    )
}

pub fn grep_messages() -> Value {
    openai_fn(
        "grep_messages",
        "Search for messages containing specific text (case-insensitive). Unlike semantic search, this finds EXACT text matches. Use for finding specific names, dates, phrases, or keywords mentioned in conversations. Returns messages with surrounding context.",
        json!({
            "type": "object",
            "properties": {
                "text": {"type": "string", "description": "Text to search for (case-insensitive substring match)"},
                "limit": {"type": "integer", "description": "Maximum messages to return (default: 10, max: 30)", "default": 10},
                "context_window": {"type": "integer", "description": "Number of messages before/after each match to include (default: 2)", "default": 2}
            },
            "required": ["text"]
        }),
    )
}

pub fn get_observation_context() -> Value {
    openai_fn(
        "get_observation_context",
        "Retrieve messages for given message IDs along with surrounding context. Takes message IDs (from an observation's message_ids field) and retrieves those messages plus the messages immediately before and after each one to provide conversation context.",
        json!({
            "type": "object",
            "properties": {
                "message_ids": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "List of message IDs to retrieve (get these from observation.message_ids in search results)"
                }
            },
            "required": ["message_ids"]
        }),
    )
}

pub fn get_messages_by_date_range() -> Value {
    openai_fn(
        "get_messages_by_date_range",
        "Get messages from a specific date range. Use this to find what was discussed during a particular time period, or to compare information before vs after a date. Essential for knowledge update questions.",
        json!({
            "type": "object",
            "properties": {
                "after_date": {"type": "string", "description": "Start date (ISO format, e.g., '2024-01-15'). Returns messages after this date."},
                "before_date": {"type": "string", "description": "End date (ISO format). Returns messages before this date."},
                "limit": {"type": "integer", "description": "Maximum messages to return (default: 20, max: 50)", "default": 20},
                "order": {"type": "string", "enum": ["asc", "desc"], "description": "Sort order: 'asc' for oldest first, 'desc' for newest first (default: desc)", "default": "desc"}
            }
        }),
    )
}

pub fn search_messages_temporal() -> Value {
    openai_fn(
        "search_messages_temporal",
        "Semantic search for messages with optional date filtering. Combines the power of semantic search with time constraints. Use after_date to find recent mentions of a topic, or before_date to find what was said about something before a certain point. Best for knowledge update questions where you need to find the MOST RECENT discussion of a topic.",
        json!({
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Semantic search query"},
                "after_date": {"type": "string", "description": "Only return messages after this date (ISO format, e.g., '2024-01-15')"},
                "before_date": {"type": "string", "description": "Only return messages before this date (ISO format)"},
                "limit": {"type": "integer", "description": "Maximum messages to return (default: 10, max: 20)", "default": 10},
                "context_window": {"type": "integer", "description": "Messages before/after each match (default: 2)", "default": 2}
            },
            "required": ["query"]
        }),
    )
}

pub fn get_reasoning_chain() -> Value {
    openai_fn(
        "get_reasoning_chain",
        "Get the reasoning chain for an observation - traverse the tree to find premises (for deductive) or sources (for inductive), and/or find conclusions derived from this observation. Use this to understand how an observation was derived or what conclusions depend on it.",
        json!({
            "type": "object",
            "properties": {
                "observation_id": {"type": "string", "description": "The document ID of the observation to get the reasoning chain for"},
                "direction": {"type": "string", "enum": ["premises", "conclusions", "both"], "description": "'premises' to get what this observation is based on, 'conclusions' to get what depends on it, 'both' for full context", "default": "both"}
            },
            "required": ["observation_id"]
        }),
    )
}

pub fn get_recent_observations() -> Value {
    openai_fn(
        "get_recent_observations",
        "Get the most recent observations about the peer. Useful for understanding what's been learned recently.",
        json!({
            "type": "object",
            "properties": {
                "limit": {"type": "integer", "description": "Maximum number of observations to return (default: 10)", "default": 10},
                "session_only": {"type": "boolean", "description": "If true, only return observations from the current session (default: false)", "default": false}
            }
        }),
    )
}

pub fn get_workspace_stats() -> Value {
    openai_fn(
        "get_workspace_stats",
        "Get workspace-level counts (peers, sessions, messages), date range, and the most active peers.",
        json!({"type": "object", "properties": {}}),
    )
}

pub fn get_peer_card() -> Value {
    openai_fn(
        "get_peer_card",
        "Get the peer card containing known biographical information about the peer (name, age, location, etc.).",
        json!({"type": "object", "properties": {}}),
    )
}

pub fn get_peer_card_by_name() -> Value {
    openai_fn(
        "get_peer_card",
        "Get the peer card for a specific peer relationship. Specify the observer and observed peer names.",
        json!({
            "type": "object",
            "properties": {
                "observer": {"type": "string", "description": "Name of the observer peer"},
                "observed": {"type": "string", "description": "Name of the observed peer"}
            },
            "required": ["observer", "observed"]
        }),
    )
}

pub fn update_peer_card() -> Value {
    openai_fn(
        "update_peer_card",
        "Update the peer card with stable identity markers about the observed peer. An identity marker distinguishes the peer from others of its kind and persists across interactions. The peer may be any entity with identity that changes over time (human, agent, codebase, team, organization) — do not assume the peer is human. Each entry must start with one of four prefixes: `IDENTITY:` (canonical name, kind, aliases, IDs), `ATTRIBUTE:` (stable durable property, including explicitly stated standing preferences), `RELATIONSHIP:` (durable link to another entity), or `INSTRUCTION:` (standing rule of engagement the peer has explicitly stated). Do not write `TRAIT:` or behavioral `PREFERENCE:` entries, one-off observations, transient state, inferred facts not directly supported by evidence, evidence bundles / `e.g.` clauses, or entries about co-occurring peers. Entries without an allowed prefix or that exceed the per-entry length cap are rejected.",
        json!({
            "type": "object",
            "properties": {
                "content": {
                    "type": "array",
                    "description": "Complete deduplicated peer card list (max 40 entries). Each entry must start with one of the allowed prefixes (`IDENTITY: `, `ATTRIBUTE: `, `RELATIONSHIP: `, `INSTRUCTION: `) followed by one concise identity marker. Entries without an allowed prefix are rejected.",
                    "items": {"type": "string"}
                }
            },
            "required": ["content"]
        }),
    )
}

pub fn create_observations_deductive() -> Value {
    openai_fn(
        "create_observations_deductive",
        "Create new deductive observations discovered while answering the query. Every observation must include non-empty source_ids and premise text. Use this only for novel deductions grounded in existing observations.",
        json!({
            "type": "object",
            "properties": {
                "observations": {
                    "type": "array",
                    "description": "List of new deductive observations to create",
                    "items": {
                        "type": "object",
                        "properties": {
                            "content": {"type": "string", "description": "The deductive conclusion as a self-contained statement"},
                            "source_ids": {"type": "array", "items": {"type": "string"}, "minItems": 1, "description": "Required non-empty list of source observation IDs supporting the deduction"},
                            "premises": {"type": "array", "items": {"type": "string"}, "minItems": 1, "description": "Required human-readable premise text matching the source observations"}
                        },
                        "required": ["content", "source_ids", "premises"],
                        "additionalProperties": false
                    }
                }
            },
            "required": ["observations"]
        }),
    )
}

pub fn create_observations_inductive() -> Value {
    openai_fn(
        "create_observations_inductive",
        "Create new inductive observations discovered while answering the query. Every observation must include source_ids, source text, pattern_type, and confidence. Use this only for patterns supported by multiple observations.",
        json!({
            "type": "object",
            "properties": {
                "observations": {
                    "type": "array",
                    "description": "List of new inductive observations to create",
                    "items": {
                        "type": "object",
                        "properties": {
                            "content": {"type": "string", "description": "The inductive pattern or generalization as a self-contained statement"},
                            "source_ids": {"type": "array", "items": {"type": "string"}, "minItems": 2, "description": "Required list of at least two source observation IDs supporting the pattern"},
                            "sources": {"type": "array", "items": {"type": "string"}, "minItems": 2, "description": "Required human-readable evidence text matching the source observations"},
                            "pattern_type": {"type": "string", "enum": ["preference", "behavior", "personality", "tendency", "correlation"], "description": "Required pattern category"},
                            "confidence": {"type": "string", "enum": ["high", "medium", "low"], "description": "Required confidence level based on evidence count"}
                        },
                        "required": ["content", "source_ids", "sources", "pattern_type", "confidence"],
                        "additionalProperties": false
                    }
                }
            },
            "required": ["observations"]
        }),
    )
}

pub fn delete_observations() -> Value {
    openai_fn(
        "delete_observations",
        "Delete observations by their IDs. Use the exact ID shown in [id:xxx] format from search results. Example: if observation shows '[id:abc123XYZ]', pass 'abc123XYZ' to delete it.",
        json!({
            "type": "object",
            "properties": {
                "observation_ids": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "List of observation IDs to delete (use the exact ID from [id:xxx] in search results)"
                }
            },
            "required": ["observation_ids"]
        }),
    )
}

/// Python `DIALECTIC_TOOLS`.
pub fn dialectic_tools() -> Vec<Value> {
    vec![
        search_memory(),
        search_messages(),
        get_observation_context(),
        grep_messages(),
        get_messages_by_date_range(),
        search_messages_temporal(),
        get_reasoning_chain(),
    ]
}

/// Python `DIALECTIC_TOOLS_MINIMAL`.
pub fn dialectic_tools_minimal() -> Vec<Value> {
    vec![search_memory(), search_messages()]
}

/// Python `WORKSPACE_DIALECTIC_TOOLS`.
pub fn workspace_dialectic_tools() -> Vec<Value> {
    vec![
        get_workspace_stats(),
        search_memory_workspace(),
        search_messages(),
        get_observation_context(),
        grep_messages(),
        get_peer_card_by_name(),
        get_messages_by_date_range(),
        search_messages_temporal(),
        get_reasoning_chain(),
    ]
}

/// Python `WORKSPACE_TOOLS_MINIMAL`.
pub fn workspace_tools_minimal() -> Vec<Value> {
    vec![
        get_workspace_stats(),
        search_memory_workspace(),
        search_messages(),
    ]
}

/// Python `DEDUCTION_SPECIALIST_TOOLS`.
pub fn deduction_tools(peer_card_enabled: bool) -> Vec<Value> {
    let mut t = vec![
        get_recent_observations(),
        search_memory(),
        search_messages(),
        create_observations_deductive(),
        delete_observations(),
    ];
    if peer_card_enabled {
        t.push(update_peer_card());
    }
    t
}

/// Python `INDUCTION_SPECIALIST_TOOLS`.
pub fn induction_tools() -> Vec<Value> {
    vec![
        get_recent_observations(),
        search_memory(),
        search_messages(),
        create_observations_inductive(),
    ]
}

/// Python `CARD_REFRESH_SPECIALIST_TOOLS`.
pub fn card_refresh_tools() -> Vec<Value> {
    vec![
        get_recent_observations(),
        search_memory(),
        update_peer_card(),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dialectic_tool_names_match_python() {
        let names: Vec<String> = dialectic_tools()
            .iter()
            .map(|t| t["function"]["name"].as_str().unwrap().to_string())
            .collect();
        assert_eq!(
            names,
            vec![
                "search_memory",
                "search_messages",
                "get_observation_context",
                "grep_messages",
                "get_messages_by_date_range",
                "search_messages_temporal",
                "get_reasoning_chain",
            ]
        );
        let min: Vec<String> = dialectic_tools_minimal()
            .iter()
            .map(|t| t["function"]["name"].as_str().unwrap().to_string())
            .collect();
        assert_eq!(min, vec!["search_memory", "search_messages"]);
    }

    #[test]
    fn get_recent_observations_schema_has_session_only() {
        let t = get_recent_observations();
        let props = &t["function"]["parameters"]["properties"];
        assert!(props.get("session_only").is_some(), "{t}");
        assert_eq!(props["session_only"]["type"], "boolean");
        assert_eq!(props["session_only"]["default"], false);

    }
}
