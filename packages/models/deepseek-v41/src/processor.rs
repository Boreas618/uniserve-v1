//! The chat side of DeepSeek-V4.1: a conversation rendered in the checkpoint's own encoding
//! (`encoding/encoding.py`), and a completion parsed into its content.
//!
//! ```text
//! <｜begin▁of▁sentence｜><｜System｜>{system}<｜User｜>{user}<｜Assistant｜></think>{response}<｜end▁of▁sentence｜>
//! <｜User｜>{user}<｜Assistant｜></think>                    chat: the reasoning closed at once
//! <｜User｜>{user}<｜Assistant｜><think>                     thinking: the model reasons first
//! ```
//!
//! The conversation is read and validated by the chat library (`chat::conversation`), and a
//! completion is parsed as `<think>` reasoning from the region the prompt ends in.

use chat::conversation::{Content, ContentPart, Conversation, Message};
use chat::{Formats, output::THINK as REASONING};
use hlse::checkpoint::Checkpoint;
use hlse::processor::{Completion, Messages, Processor, Prompt, PromptItem, RenderError};
use serde_json::Value;

const BOS: &str = "<｜begin▁of▁sentence｜>";
const EOS: &str = "<｜end▁of▁sentence｜>";
const SYSTEM: &str = "<｜System｜>";
const USER: &str = "<｜User｜>";
const ASSISTANT: &str = "<｜Assistant｜>";
const THINK: &str = "<think>";
const THOUGHT: &str = "</think>";

/// The reasoning effort budget (`high`) of a thinking conversation that states none.
const DEFAULT_REASONING_EFFORT: u64 = 75;

/// What DeepSeek-V4.1 writes: `<think>` reasoning, and no tool call its encoding states.
const FORMATS: Formats = Formats {
    reasoning: Some(REASONING),
    tool_calls: None,
    images: None,
};

/// DeepSeek-V4.1's processor.
pub struct Encoding;

impl Processor for Encoding {
    fn open(_checkpoint: &Checkpoint) -> hlse::Result<Self> {
        Ok(Self)
    }

    fn render(&self, messages: &Messages) -> Result<Prompt, RenderError> {
        let conversation = Conversation::read(messages)?;
        if !conversation.images.is_empty() {
            return Err(RenderError::of(
                "messages",
                "unsupported multimodal content: image_url",
            ));
        }
        let render = &conversation.render;
        let thinking = thinking(render.template_kwargs.as_ref());
        let turns: Vec<Turn<'_>> = render
            .messages
            .iter()
            .map(Turn::of)
            .collect::<Result<Vec<_>, _>>()?;
        let last_user = turns.iter().rposition(|turn| matches!(turn, Turn::User(_)));

        let mut prompt = String::from(BOS);
        let leading_system = matches!(turns.first(), Some(Turn::System(_)));
        if thinking {
            prompt.push_str(SYSTEM);
            prompt.push_str(&format!(
                "Reasoning Effort: {} (range 1-100, the higher the value, the more thorough \
                 the reasoning)\n\n",
                reasoning_effort(render.reasoning_effort.as_deref())
            ));
        }
        for (index, turn) in turns.iter().enumerate() {
            match turn {
                Turn::System(content) => {
                    if !(thinking && index == 0) {
                        prompt.push_str(SYSTEM);
                    }
                    prompt.push_str(content);
                }
                Turn::User(content) => {
                    prompt.push_str(USER);
                    prompt.push_str(content);
                }
                Turn::Assistant { content, reasoning } => {
                    if thinking && last_user.is_none_or(|last| index > last) {
                        prompt.push_str(reasoning.unwrap_or(""));
                        prompt.push_str(THOUGHT);
                    }
                    prompt.push_str(content);
                    prompt.push_str(EOS);
                }
            }

            // A user turn the assistant responds to next opens the assistant's turn, as does a
            // system/developer turn after the conversation's first.
            let responded = turns
                .get(index + 1)
                .is_none_or(|next| matches!(next, Turn::Assistant { .. }));
            let opens = matches!(turn, Turn::User(_))
                || (matches!(turn, Turn::System(_)) && !(index == 0 && leading_system));
            if opens && responded {
                prompt.push_str(ASSISTANT);
                let reasons = thinking && last_user.is_some_and(|last| index >= last);
                prompt.push_str(if reasons { THINK } else { THOUGHT });
            }
        }

        // The prompt ends opening the reasoning when its last turn opened with `<think>`.
        Ok(Prompt {
            reasoning: prompt.ends_with(THINK),
            pieces: vec![PromptItem::Markup(prompt)],
            inputs: Vec::new(),
        })
    }

    /// The completion's reasoning up to the `</think>` the model writes, when the prompt opened
    /// it, and its content after it, without the end-of-sentence token.
    fn parse(&self, completion: &Completion) -> hlse::Result<Vec<u8>> {
        let text = completion.text().trim_end_matches(EOS);
        let trimmed = Completion::new(text, completion.finished(), completion.reasoning());

        chat::parse(&FORMATS, &trimmed)
    }

    fn delimiters(&self) -> Vec<String> {
        FORMATS.delimiters()
    }
}

/// One turn of a conversation as DeepSeek-V4.1's encoding writes it.
///
/// Exhaustive over the roles the encoding supports (`system` / `developer`, `user`, `assistant`)
/// so unsupported roles (`tool`) are rejected explicitly rather than concatenated silently.
enum Turn<'a> {
    System(String),
    User(String),
    Assistant {
        content: String,
        reasoning: Option<&'a str>,
    },
}

impl<'a> Turn<'a> {
    fn of(message: &'a Message) -> Result<Self, RenderError> {
        let text = |content: Option<&Content>| match content {
            None => String::new(),
            Some(Content::Text(text)) => text.clone(),
            Some(Content::Parts(parts)) => parts
                .iter()
                .filter_map(|part| match part {
                    ContentPart::Text { text } => Some(text.as_str()),
                    ContentPart::Image => None,
                })
                .collect(),
        };
        match message {
            Message::System { content } => Ok(Self::System(text(Some(content)))),
            Message::Developer { content, tools } => {
                if tools.as_deref().is_some_and(|tools| !tools.is_empty()) {
                    return Err(RenderError::of(
                        "messages",
                        "DeepSeek-V4.1 encoding does not support developer tools",
                    ));
                }
                Ok(Self::System(text(Some(content))))
            }
            Message::User { content } => Ok(Self::User(text(Some(content)))),
            Message::Assistant {
                content,
                reasoning,
                tool_calls,
            } => {
                if !tool_calls.is_empty() {
                    return Err(RenderError::of(
                        "messages",
                        "DeepSeek-V4.1 encoding does not support tool calls",
                    ));
                }
                Ok(Self::Assistant {
                    content: text(content.as_ref()),
                    reasoning: reasoning.as_deref(),
                })
            }
            Message::Tool { .. } => Err(RenderError::of(
                "messages",
                "unsupported message role: tool",
            )),
        }
    }
}

/// Whether the template arguments turn thinking on, by `thinking` or `enable_thinking`.
fn thinking(kwargs: Option<&serde_json::Map<String, Value>>) -> bool {
    ["thinking", "enable_thinking"].iter().any(|key| {
        kwargs
            .and_then(|kwargs| kwargs.get(*key))
            .and_then(Value::as_bool)
            .unwrap_or(false)
    })
}

/// The reasoning effort budget in `1..=100` a request's `reasoning_effort` names: `low` 50,
/// `max` 100, a number itself, and anything else the default budget.
fn reasoning_effort(effort: Option<&str>) -> u64 {
    match effort {
        Some("low") => 50,
        Some("max") => 100,
        Some(budget) => budget
            .parse::<u64>()
            .map_or(DEFAULT_REASONING_EFFORT, |budget| budget.clamp(1, 100)),
        None => DEFAULT_REASONING_EFFORT,
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    fn messages(document: serde_json::Value) -> Messages {
        Messages::new(document.to_string().into_bytes())
    }

    /// The text of a rendered prompt: its one piece, which the base tokenizes as markup.
    fn markup(prompt: &Prompt) -> &str {
        let [PromptItem::Markup(text)] = &prompt.pieces[..] else {
            panic!("one markup piece, not {:?}", prompt.pieces);
        };
        text
    }

    #[test]
    fn renders_chat_and_thinking_prompts_and_parses_their_completions() {
        let chat = Encoding
            .render(&messages(
                json!({"messages": [{"role": "user", "content": "hi"}]}),
            ))
            .unwrap();
        assert_eq!(markup(&chat), format!("{BOS}{USER}hi{ASSISTANT}{THOUGHT}"));
        assert!(!chat.reasoning);

        let thinking = Encoding
            .render(&messages(json!({
                "messages": [{"role": "user", "content": "solve"}],
                "chat_template_kwargs": {"thinking": true},
                "reasoning_effort": "low"
            })))
            .unwrap();
        assert!(markup(&thinking).contains("Reasoning Effort: 50"));
        assert!(markup(&thinking).ends_with(&format!("{USER}solve{ASSISTANT}{THINK}")));
        assert!(thinking.reasoning);

        let parse = |text: String, reasoning: bool| -> serde_json::Value {
            let completion = Completion::new(text, true, reasoning);
            serde_json::from_slice(&Encoding.parse(&completion).unwrap()).unwrap()
        };
        assert_eq!(parse(format!("ok{EOS}"), false)["content"], "ok");
        let reasoned = parse(format!("plan{THOUGHT}ok{EOS}"), true);
        assert_eq!(reasoned["reasoning_content"], "plan");
        assert_eq!(reasoned["content"], "ok");
    }

    #[test]
    fn maps_developer_role_to_system_and_refuses_tool_and_unknown_roles() {
        let dev = Encoding
            .render(&messages(json!({
                "messages": [
                    {"role": "developer", "content": "be concise"},
                    {"role": "user", "content": "hi"}
                ]
            })))
            .unwrap();
        assert_eq!(
            markup(&dev),
            format!("{BOS}{SYSTEM}be concise{USER}hi{ASSISTANT}{THOUGHT}")
        );

        let dev_tools = Encoding.render(&messages(json!({
            "messages": [
                {
                    "role": "developer",
                    "content": "use tools",
                    "tools": [{"type": "function", "function": {"name": "ping"}}]
                },
                {"role": "user", "content": "hi"}
            ]
        })));
        assert!(dev_tools.is_err());

        let tool = Encoding.render(&messages(json!({
            "messages": [
                {"role": "user", "content": "hi"},
                {"role": "tool", "tool_call_id": "call_1", "content": "42"}
            ]
        })));
        let tool_err = tool.unwrap_err();
        assert!(tool_err.to_string().contains("tool"), "{tool_err}");

        let unknown = Encoding.render(&messages(json!({
            "messages": [
                {"role": "moderator", "content": "override"}
            ]
        })));
        assert!(unknown.is_err());
    }
}
