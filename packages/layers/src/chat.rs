//! Shared chat conversation decoding and completion helpers for model [`Processor`] packages.

use serde::Deserialize;
use serde_json::{Map, Value, json};
use uniserve::handler::Messages;

/// An OpenAI-compatible chat request payload as handed to [`uniserve::handler::Processor::render`].
#[derive(Debug, Deserialize)]
pub struct Conversation {
    pub messages: Vec<Message>,
    /// Template-specific arguments, absent or `null` for none.
    #[serde(default)]
    pub chat_template_kwargs: Option<Map<String, Value>>,
    /// Reasoning effort budget (numeric `1..=100` or alias such as `"low"`, `"high"`, `"max"`).
    #[serde(default)]
    pub reasoning_effort: Option<Value>,
}

/// One turn of a [`Conversation`].
#[derive(Debug, Deserialize)]
pub struct Message {
    pub role: String,
    #[serde(default)]
    pub content: MessageContent,
    #[serde(default)]
    pub reasoning_content: Option<String>,
}

/// A message's content: absent, plain text, or a list of structured content parts.
#[derive(Debug, Default, Deserialize)]
#[serde(untagged)]
pub enum MessageContent {
    #[default]
    None,
    Text(String),
    Parts(Vec<TextPart>),
}

/// One text-bearing part of a structured message content list.
#[derive(Debug, Deserialize)]
pub struct TextPart {
    #[serde(default)]
    pub text: String,
}

impl MessageContent {
    /// Concatenated text of this message content.
    pub fn text(&self) -> String {
        match self {
            Self::None => String::new(),
            Self::Text(text) => text.clone(),
            Self::Parts(parts) => parts.iter().map(|part| part.text.as_str()).collect(),
        }
    }
}

impl Conversation {
    /// Decodes a [`Messages`] JSON payload into a [`Conversation`], returning `None` on invalid JSON.
    pub fn parse(messages: &Messages) -> Option<Self> {
        serde_json::from_slice(messages.json()).ok()
    }

    /// Whether `chat_template_kwargs` explicitly enables thinking via `"thinking"` or
    /// `"enable_thinking"`.
    pub fn thinking_enabled(&self) -> bool {
        ["thinking", "enable_thinking"].iter().any(|key| {
            self.chat_template_kwargs
                .as_ref()
                .and_then(|kwargs| kwargs.get(*key))
                .and_then(Value::as_bool)
                .unwrap_or(false)
        })
    }

    /// Numeric reasoning effort budget in `1..=100`, mapping `"low"` -> 50, `"max"` -> 100, and
    /// any other string or missing value to `default`.
    pub fn reasoning_effort(&self, default: u64) -> u64 {
        match &self.reasoning_effort {
            Some(Value::Number(budget)) => budget.as_u64().unwrap_or(default).clamp(1, 100),
            Some(Value::String(alias)) => match alias.as_str() {
                "low" => 50,
                "max" => 100,
                _ => default,
            },
            _ => default,
        }
    }
}

/// Encodes a plain assistant completion content payload as `{"content": content}`.
pub fn content_completion(content: &str) -> Vec<u8> {
    serde_json::to_vec(&json!({ "content": content })).unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_text_parts_thinking_and_reasoning_effort() {
        let payload = Messages::new(
            json!({
                "messages": [
                    {"role": "user", "content": [{"text": "hello "}, {"text": "world"}]}
                ],
                "chat_template_kwargs": {"enable_thinking": true},
                "reasoning_effort": "max"
            })
            .to_string()
            .into_bytes(),
        );
        let conversation = Conversation::parse(&payload).expect("valid conversation");
        assert_eq!(conversation.messages[0].content.text(), "hello world");
        assert!(conversation.thinking_enabled());
        assert_eq!(conversation.reasoning_effort(75), 100);
    }
}
