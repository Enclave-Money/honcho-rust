//! Python `DERIVER.MODEL_CONFIG` / `DIALECTIC.LEVELS` / `SUMMARY.MODEL_CONFIG`
//! / `DREAM_*_MODEL_CONFIG` routing.
//!
//! Env keys match pydantic-settings nested delimiter `__`:
//! `DERIVER_MODEL_CONFIG__MODEL`, `DIALECTIC_LEVELS__LOW__MODEL_CONFIG__MODEL`.
//! TOML flatten (`[deriver.model_config] model`) produces single-underscore
//! `DERIVER_MODEL_CONFIG_MODEL`. Both are accepted.

use std::collections::HashMap;

#[derive(Debug, Clone)]
pub struct DialecticLevel {
    pub model: String,
    pub max_tool_iterations: u32,
    pub max_output_tokens: u32,
    pub tool_choice: String,
}

#[derive(Debug, Clone)]
pub struct ModelRouter {
    /// Fallback when a module does not set its own model (`LLM_OPENAI_MODEL`).
    pub default_model: String,
    pub deriver_model: String,
    pub deriver_max_tokens: u32,
    pub summary_model: String,
    pub summary_max_tokens_short: u32,
    pub summary_max_tokens_long: u32,
    pub dream_deduction_model: String,
    pub dream_induction_model: String,
    pub dream_max_tool_iterations: u32,
    pub dialectic_max_output_tokens: u32,
    pub dialectic: HashMap<String, DialecticLevel>,
}

fn lookup(toml: &HashMap<String, String>, key: &str) -> Option<String> {
    crate::env_or_toml(toml, key).or_else(|| {
        if key.contains("__") {
            crate::env_or_toml(toml, &key.replace("__", "_"))
        } else {
            None
        }
    })
}

fn lookup_u32(toml: &HashMap<String, String>, key: &str, default: u32) -> u32 {
    lookup(toml, key)
        .and_then(|v| v.parse().ok())
        .filter(|&n: &u32| n > 0)
        .unwrap_or(default)
}

fn default_levels(default_model: &str, global_max: u32) -> HashMap<String, DialecticLevel> {
    // Python `_default_dialectic_levels` + config.toml.example.
    let mk = |iters: u32, max_out: u32, tool_choice: &str| DialecticLevel {
        model: default_model.to_string(),
        max_tool_iterations: iters,
        max_output_tokens: max_out,
        tool_choice: tool_choice.to_string(),
    };
    let mut m = HashMap::new();
    m.insert("minimal".into(), mk(1, 250, "auto"));
    m.insert("low".into(), mk(5, global_max, "auto"));
    m.insert("medium".into(), mk(2, global_max, "auto"));
    m.insert("high".into(), mk(4, global_max, "auto"));
    m.insert("max".into(), mk(10, global_max, "auto"));
    m
}

impl ModelRouter {
    pub fn from_env_toml(toml: &HashMap<String, String>, default_model: &str) -> Self {
        let default_model = lookup(toml, "LLM_OPENAI_MODEL")
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| default_model.to_string());

        let deriver_model = lookup(toml, "DERIVER_MODEL_CONFIG__MODEL")
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| default_model.clone());
        let deriver_max_tokens = lookup_u32(
            toml,
            "DERIVER_MODEL_CONFIG__MAX_OUTPUT_TOKENS",
            lookup_u32(toml, "LLM_DEFAULT_MAX_TOKENS", 2500),
        );

        let summary_model = lookup(toml, "SUMMARY_MODEL_CONFIG__MODEL")
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| default_model.clone());
        let summary_max_tokens_short = lookup_u32(toml, "SUMMARY_MAX_TOKENS_SHORT", 1000);
        let summary_max_tokens_long = lookup_u32(toml, "SUMMARY_MAX_TOKENS_LONG", 4000);

        let dream_deduction_model = lookup(toml, "DREAM_DEDUCTION_MODEL_CONFIG__MODEL")
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| default_model.clone());
        let dream_induction_model = lookup(toml, "DREAM_INDUCTION_MODEL_CONFIG__MODEL")
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| default_model.clone());
        let dream_max_tool_iterations = lookup_u32(toml, "DREAM_MAX_TOOL_ITERATIONS", 20);

        let dialectic_max_output_tokens = lookup_u32(toml, "DIALECTIC_MAX_OUTPUT_TOKENS", 8192);

        let mut dialectic = default_levels(&default_model, dialectic_max_output_tokens);
        for level in ["minimal", "low", "medium", "high", "max"] {
            let prefix = format!("DIALECTIC_LEVELS__{}__", level.to_uppercase());
            let entry = dialectic.get_mut(level).unwrap();
            if let Some(m) = lookup(toml, &format!("{prefix}MODEL_CONFIG__MODEL")) {
                if !m.is_empty() {
                    entry.model = m;
                }
            }
            if let Some(n) = lookup(toml, &format!("{prefix}MAX_TOOL_ITERATIONS"))
                .and_then(|v| v.parse().ok())
            {
                entry.max_tool_iterations = n;
            }
            if let Some(n) = lookup(toml, &format!("{prefix}MAX_OUTPUT_TOKENS"))
                .and_then(|v| v.parse().ok())
            {
                entry.max_output_tokens = n;
            }
            if let Some(t) = lookup(toml, &format!("{prefix}TOOL_CHOICE")) {
                if !t.is_empty() {
                    entry.tool_choice = t;
                }
            }
        }

        Self {
            default_model,
            deriver_model,
            deriver_max_tokens,
            summary_model,
            summary_max_tokens_short,
            summary_max_tokens_long,
            dream_deduction_model,
            dream_induction_model,
            dream_max_tool_iterations,
            dialectic_max_output_tokens,
            dialectic,
        }
    }

    pub fn dialectic_level(&self, level: Option<&str>) -> DialecticLevel {
        let key = level
            .unwrap_or("low")
            .trim()
            .to_lowercase();
        self.dialectic
            .get(&key)
            .cloned()
            .unwrap_or_else(|| DialecticLevel {
                model: self.default_model.clone(),
                max_tool_iterations: 5,
                max_output_tokens: self.dialectic_max_output_tokens,
                tool_choice: "auto".into(),
            })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn python_dunder_keys_and_defaults() {
        let mut toml = HashMap::new();
        toml.insert("DERIVER_MODEL_CONFIG_MODEL".into(), "openai/gpt-4o-mini".into());
        toml.insert("DIALECTIC_LEVELS_MINIMAL_MAX_TOOL_ITERATIONS".into(), "1".into());
        toml.insert("DIALECTIC_LEVELS_MAX_MAX_TOOL_ITERATIONS".into(), "10".into());
        let r = ModelRouter::from_env_toml(&toml, "gpt-5.4-mini");
        assert_eq!(r.deriver_model, "openai/gpt-4o-mini");
        assert_eq!(r.dialectic_level(Some("minimal")).max_tool_iterations, 1);
        assert_eq!(r.dialectic_level(Some("minimal")).max_output_tokens, 250);
        assert_eq!(r.dialectic_level(Some("low")).max_tool_iterations, 5);
        assert_eq!(r.dialectic_level(Some("max")).max_tool_iterations, 10);
        assert_eq!(r.dialectic_level(Some("bogus")).max_tool_iterations, 5);
        assert_eq!(r.summary_max_tokens_short, 1000);
    }

    #[test]
    fn stock_default_is_python_gpt_5_4_mini() {
        let r = ModelRouter::from_env_toml(&HashMap::new(), "gpt-5.4-mini");
        assert_eq!(r.default_model, "gpt-5.4-mini");
        assert_eq!(r.deriver_model, "gpt-5.4-mini");
        assert_eq!(r.summary_model, "gpt-5.4-mini");
        assert_eq!(r.dream_deduction_model, "gpt-5.4-mini");
        assert_eq!(r.dream_induction_model, "gpt-5.4-mini");
        assert_eq!(r.dialectic_level(Some("low")).model, "gpt-5.4-mini");
        assert_eq!(r.dialectic_level(Some("minimal")).model, "gpt-5.4-mini");
        assert_eq!(r.dialectic_level(Some("max")).model, "gpt-5.4-mini");
    }
}
