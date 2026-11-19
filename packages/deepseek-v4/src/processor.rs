//! The chat side of DeepSeek-V4: a conversation rendered in the checkpoint's own encoding
//! (`encoding/encoding_dsv4.py`), and a completion parsed into its reasoning and its content.
//!
//! ```text
//! <｜begin▁of▁sentence｜>{system}<｜User｜>{user}<｜Assistant｜></think>{answer}<｜end▁of▁sentence｜>
//! <｜User｜>{user}<｜Assistant｜></think>                    chat: the reasoning closed at once
//! <｜User｜>{user}<｜Assistant｜><think>                     thinking: the model reasons first
//! ```
//!
//! Thinking is the request's `chat_template_kwargs.thinking` (or `enable_thinking`), off unless
//! stated. An earlier turn keeps its reasoning only in thinking mode after the last user turn,
//! as the encoding drops it otherwise.

use serde::Deserialize;
use serde_json::{Map, Value, json};
use uniserve::handler::{Completion, Messages, Processor};

const BOS: &str = "<｜begin▁of▁sentence｜>";
const EOS: &str = "<｜end▁of▁sentence｜>";
const USER: &str = "<｜User｜>";
const ASSISTANT: &str = "<｜Assistant｜>";
const THINK: &str = "<think>";
const THOUGHT: &str = "</think>";

/// The conversation as the base hands it.
#[derive(Deserialize)]
struct Conversation {
    messages: Vec<Message>,
    #[serde(default)]
    chat_template_kwargs: Map<String, Value>,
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

/// DeepSeek-V4's processor.
pub struct Encoding;

impl Encoding {
    /// Whether the conversation asks the model to reason first.
    fn thinking(conversation: &Conversation) -> bool {
        ["thinking", "enable_thinking"].iter().any(|key| {
            conversation
                .chat_template_kwargs
                .get(*key)
                .and_then(Value::as_bool)
                .unwrap_or(false)
        })
    }
}

impl Processor for Encoding {
    fn render(&self, messages: &Messages) -> String {
        let Ok(conversation) = serde_json::from_slice::<Conversation>(messages.json()) else {
            return String::new();
        };
        let thinking = Self::thinking(&conversation);
        let turns = &conversation.messages;
        let last_user = turns.iter().rposition(|turn| turn.role == "user");

        let mut prompt = String::from(BOS);
        for (index, turn) in turns.iter().enumerate() {
            let content = turn.content.text();
            match turn.role.as_str() {
                "system" => prompt.push_str(&content),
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

            // A user turn the assistant answers next opens the assistant's turn.
            let answered = turns
                .get(index + 1)
                .is_none_or(|next| next.role == "assistant");
            if turn.role == "user" && answered {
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
