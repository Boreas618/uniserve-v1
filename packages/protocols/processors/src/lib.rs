//! Built-in [`Processor`](uniserve::handler::Processor) implementations registered by
//! architecture.
//!
//! Replaces hardcoded checkpoint family lists in the base: every architecture registers its
//! prompt rendering and streaming output parser via `uniserve::register::processor`.

use serde_json::{Value, json};
use uniserve::handler::{Completion, Messages, Processor};

/// Architectures served by [`QwenProcessor`].
pub const QWEN_ARCHITECTURES: &[&str] = &[
    "Qwen3ForCausalLM",
    "Qwen3MoeForCausalLM",
    "Qwen3_5MoeForConditionalGeneration",
    "Qwen4ExpForConditionalGeneration",
    "Qwen4ExpForCausalLM",
];

/// Architecture served by [`MiniMaxH3Processor`].
pub const MINIMAX_H3_ARCHITECTURE: &str = "MiniMaxH3Pipeline";

/// Modular diffusers pipeline architecture served by [`MiniMaxH3Processor`].
pub const MINIMAX_H3_MODULAR_ARCHITECTURE: &str = "MiniMaxH3ModularPipeline";

/// ChatML prompt renderer and streaming `<think>` / `<tool_call>` output parser for Qwen3 /
/// Qwen3.5 / Qwen4 architectures.
pub struct QwenProcessor;

/// Prompt conditioner processor for MiniMax-H3 video pipelines.
pub struct MiniMaxH3Processor;

impl Processor for QwenProcessor {
    fn render(&self, messages: &Messages) -> String {
        let Ok(doc) = serde_json::from_slice::<Value>(messages.json()) else {
            return String::new();
        };
        let enable_thinking = doc
            .pointer("/chat_template_kwargs/enable_thinking")
            .and_then(Value::as_bool)
            .unwrap_or(true);
        let tools = doc.get("tools").and_then(Value::as_array);
        let mut prompt = String::new();

        if let Some(tools) = tools
            && !tools.is_empty()
        {
            prompt.push_str("<|im_start|>system\n# Tools\n<tools>\n");
            for tool in tools {
                prompt.push_str(&tool.to_string());
                prompt.push('\n');
            }
            prompt.push_str("</tools><|im_end|>\n");
        }

        if let Some(list) = doc.get("messages").and_then(Value::as_array) {
            for msg in list {
                let role = msg
                    .get("role")
                    .and_then(Value::as_str)
                    .unwrap_or("user");
                let content = extract_text_content(msg.get("content"));
                prompt.push_str("<|im_start|>");
                prompt.push_str(role);
                prompt.push('\n');
                prompt.push_str(&content);
                prompt.push_str("<|im_end|>\n");
            }
        }

        prompt.push_str("<|im_start|>assistant\n");
        if !enable_thinking {
            prompt.push_str("<think>\n\n</think>\n\n");
        }
        prompt
    }

    fn parse(&self, completion: &Completion) -> Vec<u8> {
        let parsed = parse_qwen_completion(completion.text(), completion.finished());
        parsed.to_string().into_bytes()
    }
}

impl Processor for MiniMaxH3Processor {
    fn render(&self, messages: &Messages) -> String {
        let Ok(doc) = serde_json::from_slice::<Value>(messages.json()) else {
            return String::new();
        };
        if let Some(prompt) = doc.get("prompt").and_then(Value::as_str) {
            return prompt.trim().to_owned();
        }
        doc.get("messages")
            .and_then(Value::as_array)
            .and_then(|list| list.last())
            .map(|msg| extract_text_content(msg.get("content")))
            .unwrap_or_default()
    }

    fn parse(&self, completion: &Completion) -> Vec<u8> {
        json!({
            "content": completion.text(),
            "reasoning_content": null,
            "tool_calls": [],
        })
        .to_string()
        .into_bytes()
    }
}

fn extract_text_content(value: Option<&Value>) -> String {
    match value {
        Some(Value::String(text)) => text.clone(),
        Some(Value::Array(parts)) => {
            let mut out = String::new();
            for part in parts {
                if let Some(text) = part.get("text").and_then(Value::as_str) {
                    out.push_str(text);
                }
            }
            out
        }
        _ => String::new(),
    }
}

/// Parses `<think>...</think>` reasoning blocks and `<tool_call>...</tool_call>` JSON calls,
/// holding back incomplete trailing opening/closing tag prefixes while `!finished`.
pub fn parse_qwen_completion(text: &str, finished: bool) -> Value {
    let mut reasoning = String::new();
    let mut content = String::new();
    let mut tool_calls: Vec<Value> = Vec::new();
    let mut rest = text;

    // 1. Extract leading `<think>...</think>` block if present.
    if let Some(after_open) = rest.strip_prefix("<think>") {
        if let Some((think_body, tail)) = after_open.split_once("</think>") {
            reasoning.push_str(think_body);
            rest = tail.trim_start_matches('\n');
        } else {
            let body = if finished {
                after_open
            } else {
                strip_partial_suffix(after_open, "</think>")
            };
            reasoning.push_str(body);
            rest = "";
        }
    } else if !finished && "<think>".starts_with(rest) && !rest.is_empty() {
        rest = "";
    }

    // 2. Extract `<tool_call>...</tool_call>` blocks from visible remainder.
    while !rest.is_empty() {
        if let Some(idx) = rest.find("<tool_call>") {
            content.push_str(&rest[..idx]);
            let after_open = &rest[idx + "<tool_call>".len()..];
            if let Some((call_body, tail)) = after_open.split_once("</tool_call>") {
                if let Ok(parsed) = serde_json::from_str::<Value>(call_body.trim()) {
                    let name = parsed
                        .get("name")
                        .and_then(Value::as_str)
                        .unwrap_or_default();
                    let args = match parsed.get("arguments") {
                        Some(Value::String(s)) => s.clone(),
                        Some(other) => other.to_string(),
                        None => "{}".to_owned(),
                    };
                    tool_calls.push(json!({
                        "function": {
                            "name": name,
                            "arguments": args,
                        }
                    }));
                }
                rest = tail.trim_start_matches('\n');
            } else {
                if finished {
                    content.push_str(&rest[idx..]);
                }
                break;
            }
        } else {
            let emitted = if finished {
                rest
            } else {
                strip_partial_suffix(rest, "<tool_call>")
            };
            content.push_str(emitted);
            break;
        }
    }

    json!({
        "content": if content.is_empty() { Value::Null } else { Value::String(content) },
        "reasoning_content": if reasoning.is_empty() { Value::Null } else { Value::String(reasoning) },
        "tool_calls": tool_calls,
    })
}

fn strip_partial_suffix<'a>(text: &'a str, tag: &str) -> &'a str {
    let max_len = text.len().min(tag.len().saturating_sub(1));
    for len in (1..=max_len).rev() {
        if text.is_char_boundary(text.len() - len) && text.ends_with(&tag[..len]) {
            return &text[..text.len() - len];
        }
    }
    text
}

/// Registers every built-in processor by checkpoint architecture.
pub fn register() {
    for &arch in QWEN_ARCHITECTURES {
        uniserve::register::processor(arch, QwenProcessor);
    }
    uniserve::register::processor(MINIMAX_H3_ARCHITECTURE, MiniMaxH3Processor);
    uniserve::register::processor(MINIMAX_H3_MODULAR_ARCHITECTURE, MiniMaxH3Processor);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn qwen_processor_renders_chatml_and_parses_think_and_tool_calls() {
        let messages = Messages::new(
            json!({
                "messages": [{"role": "user", "content": "hi"}],
                "chat_template_kwargs": {"enable_thinking": false}
            })
            .to_string()
            .into_bytes(),
        );
        let rendered = QwenProcessor.render(&messages);
        assert!(rendered.contains("<|im_start|>user\nhi<|im_end|>\n"));
        assert!(rendered.ends_with("<|im_start|>assistant\n<think>\n\n</think>\n\n"));

        // Streaming partial closing tag is held back until complete.
        let partial = parse_qwen_completion("<think>step 1</thi", false);
        assert_eq!(partial["reasoning_content"], "step 1");
        assert!(partial["content"].is_null());

        let full = parse_qwen_completion(
            "<think>plan</think>\nhello<tool_call>{\"name\":\"get_weather\",\"arguments\":{\"city\":\"SF\"}}</tool_call>",
            true,
        );
        assert_eq!(full["reasoning_content"], "plan");
        assert_eq!(full["content"], "hello");
        assert_eq!(full["tool_calls"][0]["function"]["name"], "get_weather");
        assert_eq!(
            full["tool_calls"][0]["function"]["arguments"],
            "{\"city\":\"SF\"}"
        );
    }
}
