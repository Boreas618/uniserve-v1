//! The tokenizer metadata a chat template renders with (`tokenizer_config.json`): the special
//! tokens a template sees and the template a checkpoint may keep there.
//!
//! A field the file does not state is `None`, as the format makes every one of these fields
//! optional, and fields rendering does not read are ignored.

use serde::{Deserialize, Serialize};

/// The file every chat checkpoint publishes beside its tokenizer definition.
pub const TOKENIZER_CONFIG: &str = "tokenizer_config.json";

/// Tokenizer metadata consumed by chat rendering and stop handling (`tokenizer_config.json`):
/// the special tokens a template sees and the template a checkpoint may keep here.
#[derive(Debug, Default, Deserialize)]
#[serde(default)]
pub struct TokenizerConfig {
    /// Named tokenizer special tokens.
    #[serde(flatten)]
    pub special_tokens: SpecialTokens,
    /// Embedded default chat template, when configured.
    pub chat_template: Option<String>,
}

/// A named Hugging Face special token represented as text or an object.
#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
pub enum NamedSpecialToken {
    /// Token represented directly as text.
    Text(String),
    /// Token represented by an object containing its text.
    WithContent {
        /// Token text.
        content: String,
    },
}

impl Serialize for NamedSpecialToken {
    /// Serializes either form as its plain token text, which is the value a
    /// chat template sees for `bos_token` and the other special tokens.
    fn serialize<S>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error>
    where
        S: serde::Serializer,
    {
        serializer.serialize_str(self.as_str())
    }
}

impl NamedSpecialToken {
    /// Returns the token text.
    pub fn as_str(&self) -> &str {
        match self {
            Self::Text(value) | Self::WithContent { content: value } => value,
        }
    }
}

/// Special-token strings resolved from tokenizer metadata.
///
/// Serialization omits unset tokens, so a chat template sees them as
/// undefined rather than null.
#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, Default, Deserialize, Serialize)]
#[serde(default)]
pub struct SpecialTokens {
    /// Beginning-of-sequence token.
    pub bos_token: Option<NamedSpecialToken>,
    /// End-of-sequence token.
    pub eos_token: Option<NamedSpecialToken>,
    /// Unknown-token marker.
    pub unk_token: Option<NamedSpecialToken>,
    /// Padding token.
    pub pad_token: Option<NamedSpecialToken>,
}

impl SpecialTokens {
    /// Returns whether no special-token value is configured.
    pub fn is_empty(&self) -> bool {
        self.bos_token.is_none()
            && self.eos_token.is_none()
            && self.unk_token.is_none()
            && self.pad_token.is_none()
    }
}

/// The JSON `text` of the checkpoint's file `name`, deserialized.
///
/// # Errors
///
/// Names the file and why its content does not deserialize, including a missing required
/// field.
pub fn parse<T: for<'de> Deserialize<'de>>(name: &str, text: &str) -> Result<T, String> {
    serde_json::from_str(text).map_err(|error| format!("{name} does not parse: {error}"))
}
