//! Python peer-card prompt + structural validation.
//!
//! `PEER_CARD_SYSTEM_SECTION` is copied verbatim from
//! `src/dreamer/specialists.py`. Validation matches
//! `src/utils/agent_tools.py` (`PEER_CARD_ALLOWED_PREFIXES`,
//! `MAX_PEER_CARD_FACTS`, `MAX_PEER_CARD_ENTRY_LENGTH`).

/// Python `PEER_CARD_SYSTEM_SECTION` (leading newline included).
pub const PEER_CARD_SYSTEM_SECTION: &str = r#"

## PEER CARD (REQUIRED)

The peer card is the target observee's identity store: stable identity markers that distinguish this entity from others and persist across interactions. Behavior, tendencies, transient state, and episodic facts belong in observations, not on the peer card.

A peer can be anything with identity that changes over time — a human, an agent, a codebase, a team, an organization. Do not assume the target observee is human. Do not require any field; empty is the correct output when evidence is absent.

### Allowed entry kinds

Each entry must start with one of these four prefixes (exact case, followed by a space):

- `IDENTITY: ...` — canonical name, kind, aliases, IDs
  - `IDENTITY: Name: Alice`
  - `IDENTITY: Kind: Python monorepo`
  - `IDENTITY: Version: 4.2`
  - `IDENTITY: Aliases: alice@example.com`
- `ATTRIBUTE: ...` — stable durable property of the entity (including explicitly stated standing preferences)
  - `ATTRIBUTE: Location: NYC`
  - `ATTRIBUTE: Language: Python`
  - `ATTRIBUTE: Prefers tea`
  - `ATTRIBUTE: Charter: ship Honcho infrastructure`
- `RELATIONSHIP: ...` — durable link to another entity
  - `RELATIONSHIP: Spouse: Bob`
  - `RELATIONSHIP: Maintainer: vineeth`
  - `RELATIONSHIP: Members: vineeth, rajat`
- `INSTRUCTION: ...` — standing rule of engagement that the target observee has explicitly stated (do/don't for the observer). Only when explicit; never inferred from behavior.
  - `INSTRUCTION: Call me Vee`
  - `INSTRUCTION: Never push to main without review`

### Rules

1. **Stable.** If the value plausibly changes within six months absent a deliberate announcement, it does not belong on the card. Prefer leaving the card empty over filling it with volatile content.
2. **Subject is the target observee.** Every entry must be a fact about the target observee, not about another participant in the session. Never write facts about co-occurring peers into the card, no matter how frequently they appear in the messages.
3. **Evidence-grounded.** Only write what the target observee has explicitly stated, or what another participant has explicitly stated about the target observee with the target observee's assent. No "general knowledge" inferences (`"co-founder"` does not imply an age; mentioning a colleague does not imply a family relationship).
4. **Type-agnostic.** The target observee may not be human. Do not require name/age/location/family/occupation fields.
5. **No behavioral content.** TRAITs, behavioral tendencies, patterns, and inferred preferences belong in observations, not on the peer card. Do not write `TRAIT:` entries or behavioral `PREFERENCE:` entries — they will be rejected.
6. **No evidence bundles.** Each entry is one concise fact. No `e.g.` clauses, no parenthetical example lists, no semicolon-separated value dumps.

### Migrating an existing peer card

The CURRENT PEER CARD shown in the user message may contain entries from an older format that do not start with an allowed prefix (e.g. `Name: Alice`, `Lives in NYC`, `TRAIT: Analytical`, `PREFERENCE: Detailed explanations`). When you call `update_peer_card`, you are responsible for re-emitting the entries you want to keep — entries you omit are dropped, and entries without an allowed prefix are silently rejected.

For each legacy entry:

- If it is still a valid identity marker, re-emit it under the correct prefix and keep the original content where reasonable. Examples:
  - `Name: Alice` → `IDENTITY: Name: Alice`
  - `Lives in NYC` → `ATTRIBUTE: Location: NYC`
  - `Works at Google` → `ATTRIBUTE: Employer: Google`
  - `INSTRUCTION: Call me Vee` → keep as is (already correctly prefixed)
- Drop entries that violate the rules above: behavioral `TRAIT:` lines, inferred behavioral `PREFERENCE:` lines, one-off events, transient state, evidence bundles. Do not re-prefix them — they are not identity markers.

When in doubt about a specific legacy entry, prefer migrating it (so valid info isn't lost) over dropping it. Splitting one dense legacy entry into multiple correctly-prefixed entries is fine and encouraged (e.g. a semicolon-separated `Tech Stack:` dump can become several `ATTRIBUTE:` lines, one per durable tool/platform).

Call `update_peer_card` with the complete deduplicated list when there is a durable identity update to record, or when the existing card needs migration. Entries that do not start with one of the four allowed prefixes will be rejected. Keep concise (max 40 entries)."#;

pub const PEER_CARD_ALLOWED_PREFIXES: &[&str] = &[
    "IDENTITY:",
    "ATTRIBUTE:",
    "RELATIONSHIP:",
    "INSTRUCTION:",
];

pub const MAX_PEER_CARD_FACTS: usize = 40;
pub const MAX_PEER_CARD_ENTRY_LENGTH: usize = 200;

/// Python `_validate_peer_card_entry`.
pub fn validate_peer_card_entry(line: &str) -> bool {
    if line.is_empty() || line.len() > MAX_PEER_CARD_ENTRY_LENGTH {
        return false;
    }
    for prefix in PEER_CARD_ALLOWED_PREFIXES {
        let with_space = format!("{prefix} ");
        if let Some(body) = line.strip_prefix(&with_space) {
            return !body.trim().is_empty();
        }
    }
    false
}

/// Keep only structurally valid, de-duplicated entries (max 40).
pub fn parse_peer_card_lines(raw: &str) -> Vec<String> {
    let mut out = Vec::new();
    for line in raw.lines() {
        let line = line.trim().trim_start_matches('-').trim();
        if !validate_peer_card_entry(line) {
            continue;
        }
        if !out.iter().any(|e: &String| e == line) {
            out.push(line.to_string());
        }
        if out.len() >= MAX_PEER_CARD_FACTS {
            break;
        }
    }
    out
}

/// Single-shot peer-card generation (Python card-refresh specialist, no tools).
pub fn peer_card_generation_prompt(
    observed: &str,
    observations: &str,
    current_card: &[String],
) -> String {
    let card = if current_card.is_empty() {
        "(empty)".to_string()
    } else {
        current_card
            .iter()
            .map(|f| format!("- {f}"))
            .collect::<Vec<_>>()
            .join("\n")
    };
    format!(
        r#"You are a peer-card maintenance agent for the target observee.
{PEER_CARD_SYSTEM_SECTION}

Target observee:
{observed}

The target observee is the peer identified above. When created observations need to name this subject, use the exact observee id above, not the phrase "the target observee".

## CURRENT PEER CARD

{card}

## OBSERVATIONS

{observations}

Reply with JSON only: {{"peer_card": ["IDENTITY: ...", "ATTRIBUTE: ..."]}}.
Each array entry MUST start with one of the four allowed prefixes followed by a space.
Empty array is correct when evidence is absent. No markdown fences."#
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn section_is_python_verbatim() {
        assert!(PEER_CARD_SYSTEM_SECTION.contains("## PEER CARD (REQUIRED)"));
        assert!(PEER_CARD_SYSTEM_SECTION.contains("`IDENTITY: Name: Alice`"));
        assert!(PEER_CARD_SYSTEM_SECTION.contains("Keep concise (max 40 entries)."));
    }

    #[test]
    fn validates_prefixes_like_python() {
        assert!(validate_peer_card_entry("IDENTITY: Name: Alice"));
        assert!(validate_peer_card_entry("ATTRIBUTE: Prefers tea"));
        assert!(!validate_peer_card_entry("TRAIT: Analytical"));
        assert!(!validate_peer_card_entry("IDENTITY:"));
        assert!(!validate_peer_card_entry("Name: Alice"));
        let parsed = parse_peer_card_lines(
            "IDENTITY: Name: Alice\nTRAIT: Analytical\nATTRIBUTE: Location: NYC\nIDENTITY: Name: Alice\n",
        );
        assert_eq!(
            parsed,
            vec![
                "IDENTITY: Name: Alice".to_string(),
                "ATTRIBUTE: Location: NYC".to_string()
            ]
        );
    }
}
