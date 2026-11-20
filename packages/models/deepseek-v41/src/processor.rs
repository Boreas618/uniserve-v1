//! The chat side of DeepSeek-V4.1: a conversation rendered in the checkpoint's own encoding
//! (`encoding/encoding.py`), and a completion parsed into its content.
//!
//! ```text
//! <｜begin▁of▁sentence｜><｜System｜>{system}<｜User｜>{user}<｜Assistant｜></think>{response}<｜end▁of▁sentence｜>
//! <｜User｜>{user}<｜Assistant｜></think>                    chat: the reasoning closed at once
//! <｜User｜>{user}<｜Assistant｜><think>                     thinking: the model reasons first
//! ```
//!
//! Reuses [`layers::chat`] for OpenAI-compatible conversation decoding, thinking flags, reasoning
//! effort budgets, and completion serialization.

use layers::chat::{Conversation, Message, content_completion};
use uniserve::handler::{Completion, Messages, Processor};

const BOS: &str = "<｜begin▁of▁sentence｜>";
const EOS: &str = "<｜end▁of▁sentence｜>";
const SYSTEM: &str = "<｜System｜>";
const USER: &str = "<｜User｜>";
const ASSISTANT: &str = "<｜Assistant｜>";
const THINK: &str = "<think>";
const THOUGHT: &str = "</think>";

/// Default reasoning effort budget (`high`) for thinking conversations without an explicit effort.
const DEFAULT_REASONING_EFFORT: u64 = 75;

/// DeepSeek-V4.1's processor.
pub struct Encoding;

impl Processor for Encoding {
    fn render(&self, messages: &Messages) -> String {
        let Some(conversation) = Conversation::parse(messages) else {
            return String::new();
        };
        let thinking = conversation.thinking_enabled();
        let turns = &conversation.messages;
        let asks = |turn: &Message| matches!(turn.role.as_str(), "user" | "system");
        let last_user = turns.iter().rposition(|turn| turn.role == "user");

        let mut prompt = String::from(BOS);
        let leading_system = turns.first().is_some_and(|turn| turn.role == "system");
        if thinking {
            prompt.push_str(SYSTEM);
            prompt.push_str(&format!(
                "Reasoning Effort: {} (range 1-100, the higher the value, the more thorough \
                 the reasoning)\n\n",
                conversation.reasoning_effort(DEFAULT_REASONING_EFFORT)
            ));
        }
        for (index, turn) in turns.iter().enumerate() {
            let content = turn.content.text();
            match turn.role.as_str() {
                "system" => {
                    if !(thinking && index == 0) {
                        prompt.push_str(SYSTEM);
                    }
                    prompt.push_str(&content);
                }
                "user" => {
                    prompt.push_str(USER);
                    prompt.push_str(&content);
                }
                "assistant" => {
                    if thinking && last_user.is_none_or(|last| index > last) {
                        prompt.push_str(turn.reasoning_content.as_deref().unwrap_or(""));
                        prompt.push_str(THOUGHT);
                    }
                    prompt.push_str(&content);
                    prompt.push_str(EOS);
                }
                _ => prompt.push_str(&content),
            }

            // A user turn the assistant responds to next opens the assistant's turn, as does a
            // system turn after the conversation's first.
            let responded = turns
                .get(index + 1)
                .is_none_or(|next| next.role == "assistant");
            let opens = turn.role == "user" || (asks(turn) && !(index == 0 && leading_system));
            if opens && responded {
                prompt.push_str(ASSISTANT);
                let reasons = thinking && last_user.is_some_and(|last| index >= last);
                prompt.push_str(if reasons { THINK } else { THOUGHT });
            }
        }
        prompt
    }

    /// The completion is the message's content. A thinking request's reasoning precedes a
    /// `</think>` the model writes, but `parse` is not told whether the request thinks, and
    /// until the delimiter arrives the text streamed so far is reasoning or content alike: so
    /// the content is the text as generated, delimiter included.
    fn parse(&self, completion: &Completion) -> Vec<u8> {
        let text = completion.text().trim_end_matches(EOS);

        content_completion(text)
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    #[test]
    fn renders_chat_and_thinking_prompts_and_trims_eos_on_parse() {
        let chat = Messages::new(
            json!({
                "messages": [{"role": "user", "content": "hi"}]
            })
            .to_string()
            .into_bytes(),
        );
        assert_eq!(
            Encoding.render(&chat),
            format!("{BOS}{USER}hi{ASSISTANT}{THOUGHT}")
        );

        let thinking = Messages::new(
            json!({
                "messages": [{"role": "user", "content": "solve"}],
                "chat_template_kwargs": {"thinking": true},
                "reasoning_effort": "low"
            })
            .to_string()
            .into_bytes(),
        );
        let rendered = Encoding.render(&thinking);
        assert!(rendered.contains("Reasoning Effort: 50"));
        assert!(rendered.ends_with(&format!("{USER}solve{ASSISTANT}{THINK}")));

        let parsed: serde_json::Value =
            serde_json::from_slice(&Encoding.parse(&Completion::new(format!("ok{EOS}"), true)))
                .unwrap();
        assert_eq!(parsed["content"], "ok");
    }
}
