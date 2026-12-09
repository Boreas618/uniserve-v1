//! Dataset rows and canonical JSON identity digests.

use std::collections::BTreeMap;

use serde::Serialize;
use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256};

/// A dataset row, with the overrides a task applies before the point's
/// settings.
///
/// `prompt_len` and `output_len` are dataset-side token counts that stand in
/// for server-reported usage when a response carries none; the text task also
/// takes `output_len` as its output limit. `num_frames` is a video row's exact
/// frame count. `input_references` lists a video row's reference media in
/// request order: each the request's `type` and, where they apply,
/// `frame_index` (`-1` is the last frame) and `start_time_seconds`, and `media`,
/// the file's path relative to the point's `video.reference_root`. `tools` are
/// the functions a chat row offers, sent as the request's `tools`. Rows of one
/// `session_id` are successive decisions: the next is sent only after the
/// preceding response. `cache_salt` is a chat row's prompt-cache salt, sent as
/// the request's `cache_salt`: requests of one salt share cached prefixes with
/// one another alone, and a server may name a tenant by it.
#[derive(Debug, Clone, Default, PartialEq, Serialize, serde::Deserialize)]
#[serde(default)]
pub struct Example {
    pub id: String,
    pub prompt: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub messages: Option<Vec<Value>>,
    /// The functions a chat row offers the model (the chat API's `tools`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tools: Option<Vec<Value>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prompt_len: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub output_len: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_tokens: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub input_image_b64: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub input_image_mime: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub width: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub height: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub steps: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub seed: Option<i64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub aspect_ratio: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub num_frames: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub input_references: Option<Vec<Map<String, Value>>>,
    /// Always written, empty or not, as the row identity's digest covers it.
    pub metadata: Map<String, Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub session_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cache_salt: Option<String>,
}

impl Example {
    /// The row's populated fields as JSON.
    pub fn as_value(&self) -> Value {
        serde_json::to_value(self).unwrap_or(Value::Null)
    }
}

/// The count and digest of the selected rows: each row's populated fields in
/// row order, as canonical JSON (sorted keys, no spaces, ASCII), so the same
/// rows in the same order give the same identity across runs.
pub fn rows_identity(rows: &[Example]) -> Value {
    let values: Vec<Value> = rows.iter().map(|row| sorted(&row.as_value())).collect();
    let encoded = canonical(&Value::Array(values));
    json!({"count": rows.len(), "sha256": hex(&Sha256::digest(encoded.as_bytes()))})
}

/// A value with every object's keys in order, as canonical JSON writes them.
pub fn sorted(value: &Value) -> Value {
    match value {
        Value::Object(entries) => {
            let ordered: BTreeMap<&String, Value> = entries
                .iter()
                .map(|(key, item)| (key, sorted(item)))
                .collect();
            Value::Object(
                ordered
                    .into_iter()
                    .map(|(key, item)| (key.clone(), item))
                    .collect(),
            )
        }
        Value::Array(items) => Value::Array(items.iter().map(sorted).collect()),
        other => other.clone(),
    }
}

/// JSON with no spaces and every non-ASCII character escaped, the canonical
/// form digests are taken over.
pub fn canonical(value: &Value) -> String {
    let text = serde_json::to_string(value).unwrap_or_default();
    let mut ascii = String::with_capacity(text.len());
    for character in text.chars() {
        if character.is_ascii() {
            ascii.push(character);
        } else {
            let mut units = [0u16; 2];
            for unit in character.encode_utf16(&mut units) {
                ascii.push_str(&format!("\\u{unit:04x}"));
            }
        }
    }
    ascii
}

/// Lowercase hexadecimal of bytes.
pub fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|byte| format!("{byte:02x}")).collect()
}

/// Renders a JSON value as text without adding quotes around strings.
pub(crate) fn text_of(value: &Value) -> String {
    match value {
        Value::String(text) => text.clone(),
        other => other.to_string(),
    }
}
