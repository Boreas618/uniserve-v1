//! The chat side of DeepSeek-V4.1: a conversation rendered in the checkpoint's own encoding
//! (`encoding/encoding.py`), and a completion parsed into its content.
//!
//! ```text
//! <｜begin▁of▁sentence｜><｜System｜>{system}<｜User｜>{user}<｜Assistant｜></think>{response}<｜end▁of▁sentence｜>
//! <｜User｜>{user}<｜Assistant｜></think>                    chat: the reasoning closed at once
//! <｜User｜>{user}<｜Assistant｜><think>                     thinking: the model reasons first
//! ```
//!
//! Thinking is the request's `chat_template_kwargs.thinking` (or `enable_thinking`), off unless
//! stated; a thinking conversation opens with its reasoning effort as a system turn, `Reasoning
//! Effort: {budget} (range 1-100, ...)`, the request's `reasoning_effort` (1 to 100, or `low`
//! 50, `high` 75, `max` 100; `high` unless stated) joined with the first system message. A
//! system message is a `<｜System｜>` turn, which the assistant responds to as it responds to a user
//! turn. An earlier turn keeps its reasoning only in thinking mode after the last user turn, as
//! the encoding drops it otherwise.

use serde::Deserialize;
use serde_json::{Map, Value, json};
use uniserve::handler::{Completion, Messages, Processor};

const BOS: &str = "<｜begin▁of▁sentence｜>";
const EOS: &str = "<｜end▁of▁sentence｜>";
const SYSTEM: &str = "<｜System｜>";
const USER: &str = "<｜User｜>";
const ASSISTANT: &str = "<｜Assistant｜>";
const THINK: &str = "<think>";
const THOUGHT: &str = "</think>";

/// The conversation as the base hands it.
#[derive(Deserialize)]
struct Conversation {
    messages: Vec<Message>,
    /// The template arguments, absent or `null` for none.
    #[serde(default)]
    chat_template_kwargs: Option<Map<String, Value>>,
    #[serde(default)]
    reasoning_effort: Option<Value>,
}

#[derive(Deserialize)]
struct Message {
    role: String,
    #[serde(default)]
    content: Content,
    #[serde(default)]
    reasoning_content: Option<String>,
}

/// A message's content: text, or the text parts of a list of blocks.
#[derive(Default, Deserialize)]
#[serde(untagged)]
enum Content {
    #[default]
    None,
    Text(String),
    Parts(Vec<Part>),
}

#[derive(Deserialize)]
struct Part {
    #[serde(default)]
    text: String,
}

impl Content {
    fn text(&self) -> String {
        match self {
            Self::None => String::new(),
            Self::Text(text) => text.clone(),
            Self::Parts(parts) => parts.iter().map(|part| part.text.as_str()).collect(),
        }
    }
}

/// DeepSeek-V4.1's processor.
pub struct Encoding;

impl Encoding {
    /// Whether the conversation asks the model to reason first.
    fn thinking(conversation: &Conversation) -> bool {
        ["thinking", "enable_thinking"].iter().any(|key| {
            conversation
                .chat_template_kwargs
                .as_ref()
                .and_then(|kwargs| kwargs.get(*key))
                .and_then(Value::as_bool)
                .unwrap_or(false)
        })
    }

    /// The reasoning budget a thinking conversation states, 1 to 100.
    fn effort(conversation: &Conversation) -> u64 {
        match &conversation.reasoning_effort {
            Some(Value::Number(budget)) => budget.as_u64().unwrap_or(75).clamp(1, 100),
            Some(Value::String(alias)) => match alias.as_str() {
                "low" => 50,
                "max" => 100,
                _ => 75,
            },
            _ => 75,
        }
    }
}

impl Processor for Encoding {
    fn render(&self, messages: &Messages) -> String {
        let Ok(conversation) = serde_json::from_slice::<Conversation>(messages.json()) else {
            return String::new();
        };
        let thinking = Self::thinking(&conversation);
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
                Self::effort(&conversation)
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

        serde_json::to_vec(&json!({ "content": text })).unwrap_or_default()
    }
}
