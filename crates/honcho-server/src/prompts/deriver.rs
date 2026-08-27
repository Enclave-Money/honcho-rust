//! Python `src/deriver/prompts.py` — `minimal_deriver_prompt`, copied verbatim.

/// Python `_custom_instructions_section` after `inspect.cleandoc`.
fn custom_instructions_section(custom_instructions: Option<&str>) -> String {
    let Some(raw) = custom_instructions else {
        return String::new();
    };
    let normalized = raw.trim();
    if normalized.is_empty() {
        return String::new();
    }
    format!(
        "CUSTOM INSTRUCTIONS:\nThese instructions apply to the target peer identified below.\n{normalized}"
    )
}

/// Python `minimal_deriver_prompt` after `inspect.cleandoc`.
///
/// The body (rules, examples, target peer, messages) is copied from
/// `src/deriver/prompts.py` without paraphrase.
pub fn minimal_deriver_prompt(
    peer_id: &str,
    messages: &str,
    custom_instructions: Option<&str>,
) -> String {
    let custom_instructions_section = custom_instructions_section(custom_instructions);
    format!(
        r#"Analyze messages to extract **explicit atomic facts** about the target peer.

[EXPLICIT] DEFINITION: Facts about the target peer that can be derived directly from their messages.
   - Transform statements into one or multiple conclusions
   - Each conclusion must be self-contained with enough context
   - Use absolute dates/times when possible (e.g. "June 26, 2025" not "yesterday")

RULES:
- The target peer is the peer identified below under `Target peer:`.
- A peer can be a human user, AI agent, bot, service, or other actor.
- Use the exact peer id from `Target peer:` in final observations, not the phrase "the target peer".
- Properly attribute observations to the correct subject: if it is about the target peer, use the exact peer id as the subject. If the target peer is referencing someone or something else, make that clear.
- Observations should make sense on their own. Each observation will be used in the future to better understand the target peer.
- Extract ALL observations from the target peer's messages, using others as context.
- Contextualize each observation sufficiently (e.g. "Ann is nervous about the job interview at the pharmacy" not just "Ann is nervous")

<examples>
These examples are fabricated illustrations of the output format. Never emit a conclusion for which content comes from these examples. Every conclusion must be supported by the <messages> block only.

EXAMPLES (using `alice` as the target peer id):
- EXPLICIT: "I just turned 25" → "alice is 25 years old"
- EXPLICIT: "I took my dog for a walk in NYC" → "alice has a dog", "alice walked her dog in NYC"
- EXPLICIT: "I've lived in NYC for six years" → "alice lives in NYC", "alice has lived in NYC for six years"
</examples>

{custom_instructions_section}

Target peer:
{peer_id}

Messages to analyze:
<messages>
{messages}
</messages>"#
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prompt_contains_python_examples_verbatim() {
        let p = minimal_deriver_prompt("alice", "alice: I drink oat milk", None);
        assert!(p.contains(r#"EXPLICIT: "I just turned 25" → "alice is 25 years old""#));
        assert!(p.contains(r#"EXPLICIT: "I took my dog for a walk in NYC""#));
        assert!(p.contains("Target peer:\nalice"));
        assert!(p.contains("<messages>\nalice: I drink oat milk\n</messages>"));
        assert!(!p.contains("CUSTOM INSTRUCTIONS:"));
        assert!(!p.contains("Facts LITERALLY stated by the user"));
    }

    #[test]
    fn custom_instructions_section_matches_python() {
        let p = minimal_deriver_prompt("bob", "hi", Some("  Always note pets.  "));
        assert!(p.contains("CUSTOM INSTRUCTIONS:"));
        assert!(p.contains("These instructions apply to the target peer identified below."));
        assert!(p.contains("Always note pets."));
        let empty = minimal_deriver_prompt("bob", "hi", Some("   "));
        assert!(!empty.contains("CUSTOM INSTRUCTIONS:"));
    }

    #[test]
    fn dump_live_path_prompt_for_python_diff() {
        let p = minimal_deriver_prompt("alice", "alice: I drink oat milk", None);
        std::fs::write("/tmp/rs-deriver.txt", &p).unwrap();
        assert!(p.starts_with("Analyze messages to extract"));
        assert!(p.ends_with("</messages>"));
        assert!(!p.ends_with("</messages>\n"));
    }
}
