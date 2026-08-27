//! Python `src/utils/summarizer.py` short/long summary prompts, copied verbatim.

/// Python `short_summary_prompt` after `inspect.cleandoc`.
pub fn short_summary_prompt(
    formatted_messages: &str,
    output_words: i64,
    previous_summary_text: &str,
) -> String {
    format!(
        r#"You are a system that summarizes parts of a conversation to create a concise and accurate summary. Focus on capturing:

1. Key facts and information shared (**Capture as many explicit facts as possible**)
2. User preferences, opinions, and questions
3. Important context and requests
4. Core topics discussed

If there is a previous summary, ALWAYS make your new summary inclusive of both it and the new messages, therefore capturing the ENTIRE conversation. Prioritize key facts across the entire conversation.

Provide a concise, factual summary that captures the essence of the conversation. Your summary should be detailed enough to serve as context for future messages, but brief enough to be helpful. Prefer a thorough chronological narrative over a list of bullet points.

Return only the summary without any explanation or meta-commentary.

<previous_summary>
{previous_summary_text}
</previous_summary>

<conversation>
{formatted_messages}
</conversation>

Hard limit: {output_words} words maximum. If needed, drop lower-priority detail to stay within the limit."#
    )
}

/// Python `long_summary_prompt` after `inspect.cleandoc`.
pub fn long_summary_prompt(
    formatted_messages: &str,
    output_words: i64,
    previous_summary_text: &str,
) -> String {
    format!(
        r#"You are a system that creates thorough, comprehensive summaries of conversations. Focus on capturing:

1. Key facts and information shared (**Capture as many explicit facts as possible**)
2. User preferences, opinions, and questions
3. Important context and requests
4. Core topics discussed in detail
5. User's apparent emotional state and personality traits
6. Important themes and patterns across the conversation

If there is a previous summary, ALWAYS make your new summary inclusive of both it and the new messages, therefore capturing the ENTIRE conversation. Prioritize key facts across the entire conversation.

Provide a thorough and detailed summary that captures the essence of the conversation. Your summary should serve as a comprehensive record of the important information in this conversation. Prefer an exhaustive chronological narrative over a list of bullet points.

Return only the summary without any explanation or meta-commentary.

<previous_summary>
{previous_summary_text}
</previous_summary>

<conversation>
{formatted_messages}
</conversation>

Hard limit: {output_words} words maximum. If needed, drop lower-priority detail to stay within the limit."#
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn short_prompt_has_python_markers() {
        let p = short_summary_prompt("alice: hi", 1000, "");
        assert!(p.contains("<previous_summary>"));
        assert!(p.contains("<conversation>"));
        assert!(p.contains("Hard limit: 1000 words maximum"));
        assert!(p.contains("Return only the summary without any explanation or meta-commentary."));
    }
}
