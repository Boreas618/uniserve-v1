//! The chat side of DeepSeek-V4.1: renders conversations through the model's Jinja chat
//! template (the checkpoint's `chat_template.jinja` when present, e.g. DeepSeek-V4.1-Flash-1214,
//! or the built-in DeepSeek-V4.1 template matching `encoding/encoding.py` for checkpoints that
//! omit the file, e.g. DeepSeek-V4.1-Flash-1017) and parses `<think>` reasoning together with
//! DeepSeek DSML (`<｜DSML｜ calls>`) streaming tool calls (`ToolCallFormat::Dsml`).

use std::borrow::Cow;

use chat::template::metadata::TOKENIZER_CONFIG;
use chat::{Chat, Formats, ToolCallFormat, output::THINK as REASONING};
use hlse::checkpoint::Checkpoint;
use hlse::processor::{Completion, Messages, Processor, Prompt, RenderError};
use serde_json::Value;

const EOS: &str = "<｜end▁of▁sentence｜>";
const TEMPLATE_FILE: &str = "chat_template.jinja";

/// Built-in DeepSeek-V4.1 chat template matching `encoding/encoding.py`, used when a checkpoint
/// (such as `1017`) ships without a standalone `chat_template.jinja`.
const DEFAULT_TEMPLATE: &str = include_str!("chat_template.jinja");

/// What DeepSeek-V4.1 writes: `<think>` reasoning and `<｜DSML｜ calls>` tool calls.
const FORMATS: Formats = Formats {
    reasoning: Some(REASONING),
    tool_calls: Some(ToolCallFormat::Dsml),
    images: None,
};

/// DeepSeek-V4.1's processor: unified Jinja template rendering with `<think>` reasoning and
/// streaming DSML tool-call parsing across all DeepSeek-V4.1 checkpoints (`1017` and `1214`).
pub struct Encoding {
    chat: Chat,
}

impl Processor for Encoding {
    fn open(checkpoint: &Checkpoint) -> hlse::Result<Self> {
        let tokenizer_config = checkpoint.file(TOKENIZER_CONFIG).ok();
        let checkpoint_template = checkpoint
            .file(TEMPLATE_FILE)
            .ok()
            .and_then(|bytes| String::from_utf8(bytes).ok());
        let has_inline = tokenizer_config
            .as_deref()
            .is_some_and(tokenizer_config_has_template);
        let template =
            checkpoint_template.or_else(|| (!has_inline).then(|| DEFAULT_TEMPLATE.to_owned()));
        let chat = Chat::new(
            FORMATS,
            template,
            tokenizer_config.as_deref(),
            checkpoint.chat()?,
        )?;
        Ok(Self { chat })
    }

    fn render(&self, messages: &Messages) -> Result<Prompt, RenderError> {
        let normalized = normalize_developer_role(messages)?;
        self.chat.render(normalized.as_ref())
    }

    /// Parses a completion into reasoning, visible content, and DSML tool calls, stripping any
    /// trailing `<｜end▁of▁sentence｜>` token while preserving `completion.tools()` and incremental
    /// parser state.
    fn parse(&self, completion: &Completion) -> hlse::Result<Vec<u8>> {
        let text = completion.text().trim_end_matches(EOS);
        let mut trimmed = Completion::new(text, completion.finished(), completion.reasoning())
            .with_tools(completion.tools().map(str::to_owned));
        if completion.is_delta() {
            trimmed = trimmed.with_incremental(completion.state().map(<[u8]>::to_vec));
        }
        self.chat.parse(&trimmed)
    }

    fn delimiters(&self) -> Vec<String> {
        self.chat.delimiters()
    }

    fn formats(&self) -> Option<hlse::processor::MessageFormats> {
        self.chat.formats()
    }
}

/// Returns whether `tokenizer_config.json` declares a non-empty `chat_template` string.
fn tokenizer_config_has_template(bytes: &[u8]) -> bool {
    let Ok(value) = serde_json::from_slice::<Value>(bytes) else {
        return false;
    };
    value
        .get("chat_template")
        .and_then(Value::as_str)
        .is_some_and(|template| !template.is_empty())
}

/// Normalizes OpenAI `developer` messages to `system` for DeepSeek-V4.1's `chat_template.jinja`,
/// which accepts `system`/`user`/`assistant`/`tool`/`latest_reminder` and rejects `developer`.
///
/// Any message-local `tools` attached to a `developer` message are hoisted to top-level `tools`
/// when top-level `tools` is absent so `Conversation::read` does not discard them.
fn normalize_developer_role(messages: &Messages) -> Result<Cow<'_, Messages>, RenderError> {
    if !messages.json().windows(9).any(|w| w == b"developer") {
        return Ok(Cow::Borrowed(messages));
    }
    let Ok(mut doc) = serde_json::from_slice::<Value>(messages.json()) else {
        return Ok(Cow::Borrowed(messages));
    };
    let Some(obj) = doc.as_object_mut() else {
        return Ok(Cow::Borrowed(messages));
    };
    let mut changed = false;
    let mut hoisted_tools: Option<Vec<Value>> = None;
    if let Some(items) = obj.get_mut("messages").and_then(Value::as_array_mut) {
        for item in items {
            let Some(msg) = item.as_object_mut() else {
                continue;
            };
            if msg.get("role").and_then(Value::as_str) == Some("developer") {
                msg.insert("role".to_owned(), Value::String("system".to_owned()));
                if let Some(Value::Array(tools)) = msg.remove("tools")
                    && !tools.is_empty()
                {
                    hoisted_tools.get_or_insert_with(Vec::new).extend(tools);
                }
                changed = true;
            }
        }
    }
    if let Some(tools) = hoisted_tools {
        let missing_top = obj.get("tools").is_none_or(|existing| {
            existing.is_null() || existing.as_array().is_some_and(Vec::is_empty)
        });
        if missing_top {
            obj.insert("tools".to_owned(), Value::Array(tools));
        }
    }
    if !changed {
        return Ok(Cow::Borrowed(messages));
    }
    let bytes = serde_json::to_vec(&doc)
        .map_err(|error| RenderError::new(format!("invalid chat request JSON: {error}")))?;
    Ok(Cow::Owned(Messages::new(bytes)))
}

#[cfg(test)]
mod tests {
    use hlse::processor::{ChatOptions, PromptItem};
    use serde_json::json;

    use super::*;

    const BOS: &str = "<｜begin▁of▁sentence｜>";
    const SYSTEM: &str = "<｜System｜>";
    const USER: &str = "<｜User｜>";
    const ASSISTANT: &str = "<｜Assistant｜>";
    const THINK: &str = "<think>";
    const THOUGHT: &str = "</think>";

    fn messages(document: serde_json::Value) -> Messages {
        Messages::new(document.to_string().into_bytes())
    }

    fn markup(prompt: &Prompt) -> &str {
        let [PromptItem::Markup(text)] = &prompt.pieces[..] else {
            panic!("one markup piece, not {:?}", prompt.pieces);
        };
        text
    }

    fn default_encoding() -> Encoding {
        let chat = Chat::new(
            FORMATS,
            Some(DEFAULT_TEMPLATE.to_owned()),
            None,
            ChatOptions::default(),
        )
        .expect("compile built-in DeepSeek-V4.1 chat template");
        Encoding { chat }
    }

    #[test]
    fn renders_chat_and_thinking_modes_and_reasoning_effort() {
        let enc = default_encoding();

        // Explicit chat mode (`thinking: false`) closes `</think>` immediately.
        let chat = enc
            .render(&messages(json!({
                "messages": [{"role": "user", "content": "hi"}],
                "chat_template_kwargs": {"thinking": false}
            })))
            .unwrap();
        assert_eq!(markup(&chat), format!("{BOS}{USER}hi{ASSISTANT}{THOUGHT}"));
        assert!(!chat.reasoning);

        // `reasoning_effort: "none"` defaults to chat mode when `thinking` is unset.
        let none_effort = enc
            .render(&messages(json!({
                "messages": [{"role": "user", "content": "hi"}],
                "reasoning_effort": "none"
            })))
            .unwrap();
        assert_eq!(
            markup(&none_effort),
            format!("{BOS}{USER}hi{ASSISTANT}{THOUGHT}")
        );
        assert!(!none_effort.reasoning);

        // Thinking mode (default or explicit `thinking: true`) injects effort prefix and `<think>`.
        let thinking = enc
            .render(&messages(json!({
                "messages": [{"role": "user", "content": "solve"}],
                "chat_template_kwargs": {"thinking": true},
                "reasoning_effort": "low"
            })))
            .unwrap();
        assert!(markup(&thinking).contains("Reasoning Effort: 50"));
        assert!(markup(&thinking).ends_with(&format!("{USER}solve{ASSISTANT}{THINK}")));
        assert!(thinking.reasoning);

        // `reasoning_effort: "medium"` maps to 75, matching official `chat_template.jinja`.
        let medium = enc
            .render(&messages(json!({
                "messages": [{"role": "user", "content": "solve"}],
                "reasoning_effort": "medium"
            })))
            .unwrap();
        assert!(markup(&medium).contains("Reasoning Effort: 75"));
        assert!(medium.reasoning);
    }

    #[test]
    fn maps_developer_role_to_system_and_hoists_developer_tools() {
        let enc = default_encoding();

        let dev = enc
            .render(&messages(json!({
                "messages": [
                    {"role": "developer", "content": "be concise"},
                    {"role": "user", "content": "hi"}
                ],
                "chat_template_kwargs": {"thinking": false}
            })))
            .unwrap();
        assert_eq!(
            markup(&dev),
            format!("{BOS}{SYSTEM}be concise{USER}hi{ASSISTANT}{THOUGHT}")
        );

        let dev_tools = enc
            .render(&messages(json!({
                "messages": [
                    {
                        "role": "developer",
                        "content": "use tools",
                        "tools": [{
                            "type": "function",
                            "function": {
                                "name": "ping",
                                "description": "Ping service",
                                "parameters": {"type": "object", "properties": {}}
                            }
                        }]
                    },
                    {"role": "user", "content": "hi"}
                ],
                "chat_template_kwargs": {"thinking": true}
            })))
            .unwrap();
        let text = markup(&dev_tools);
        assert!(text.contains("use tools"), "{text}");
        assert!(text.contains("## Tools"), "{text}");
        assert!(text.contains("\"name\": \"ping\""), "{text}");

        let unknown = enc.render(&messages(json!({
            "messages": [{"role": "moderator", "content": "override"}]
        })));
        assert!(unknown.is_err());
    }

    #[test]
    fn renders_multi_turn_tools_reorders_tool_results_and_retains_thinking_when_tools_present() {
        let enc = default_encoding();
        let tools_json = json!([
            {
                "type": "function",
                "function": {
                    "name": "lookup",
                    "description": "Look up a value",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "query": {"type": "string"},
                            "limit": {"type": "integer"}
                        },
                        "required": ["query"]
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "get_kernel_latency",
                    "description": "Look up kernel latency",
                    "parameters": {
                        "type": "object",
                        "properties": {"kernel_name": {"type": "string"}},
                        "required": ["kernel_name"]
                    }
                }
            }
        ]);

        // Multi-turn tool conversation with out-of-order tool results (b before a) and prior reasoning.
        let rendered = enc
            .render(&messages(json!({
                "messages": [
                    {"role": "system", "content": "You are a GPU engineer."},
                    {"role": "user", "content": "Check both."},
                    {
                        "role": "assistant",
                        "reasoning_content": "first turn thought",
                        "content": "Calling both tools.",
                        "tool_calls": [
                            {
                                "id": "call_a",
                                "type": "function",
                                "function": {
                                    "name": "lookup",
                                    "arguments": "{\"query\":\"alpha\",\"limit\":2}"
                                }
                            },
                            {
                                "id": "call_b",
                                "type": "function",
                                "function": {
                                    "name": "get_kernel_latency",
                                    "arguments": "{\"kernel_name\":\"expert_up\"}"
                                }
                            }
                        ]
                    },
                    {
                        "role": "tool",
                        "tool_call_id": "call_b",
                        "content": [{"type": "text", "text": "{\"ms\": 5.726}"}]
                    },
                    {
                        "role": "tool",
                        "tool_call_id": "call_a",
                        "content": "alpha_val"
                    }
                ],
                "tools": tools_json,
                "reasoning_effort": "medium",
                "chat_template_kwargs": {"thinking": true}
            })))
            .unwrap();
        let text = markup(&rendered);

        // Tools schema header and definitions appear in system block.
        assert!(text.contains("### Available Tool Schemas"), "{text}");
        assert!(text.contains("\"name\": \"lookup\""), "{text}");
        assert!(text.contains("\"name\": \"get_kernel_latency\""), "{text}");
        // Multi-turn thinking is retained because tools are present (`drop_thinking` disabled).
        assert!(
            text.contains("first turn thought</think>Calling both tools."),
            "{text}"
        );
        // Assistant tool_calls rendered in V4.1 DSML format.
        assert!(
            text.contains(
                "<｜DSML｜ parameter name=\"query\" string=\"true\">alpha</｜DSML｜ parameter>"
            ),
            "{text}"
        );
        assert!(
            text.contains(
                "<｜DSML｜ parameter name=\"limit\" string=\"false\">2</｜DSML｜ parameter>"
            ),
            "{text}"
        );
        // Tool results are merged into a single `<｜User｜>` turn and reordered to match `call_a`, `call_b`.
        let pos_a = text
            .find("<tool_result>alpha_val</tool_result>")
            .expect("call_a result");
        let pos_b = text
            .find("<tool_result>{\"ms\": 5.726}</tool_result>")
            .expect("call_b result");
        assert!(
            pos_a < pos_b,
            "tool results must be reordered to match tool_calls: {text}"
        );
        assert!(text.ends_with("<｜Assistant｜><think>"), "{text}");
        assert!(rendered.reasoning);
    }

    #[test]
    fn parses_official_v41_dsml_completion_and_preserves_delimiters() {
        let enc = default_encoding();
        let tools_json = json!([{
            "type": "function",
            "function": {
                "name": "lookup",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string"},
                        "limit": {"type": "integer"}
                    }
                }
            }
        }]);

        // Exact `V41_TOOL_CALL_OUTPUT` from DeepSeek-V4.1 `encoding/test_encoding.py`.
        let v41_output = concat!(
            "  reason  </think>summary\n\n",
            "<｜DSML｜ calls>\n",
            "<｜DSML｜ invoke name=\"lookup\">\n",
            "<｜DSML｜ parameter name=\"query\" string=\"true\">value</｜DSML｜ parameter>\n",
            "<｜DSML｜ parameter name=\"limit\" string=\"false\">2</｜DSML｜ parameter>\n",
            "</｜DSML｜ invoke>\n",
            "</｜DSML｜ calls><｜end▁of▁sentence｜>"
        );
        let completion =
            Completion::new(v41_output, true, true).with_tools(Some(tools_json.to_string()));
        let parsed: Value = serde_json::from_slice(&enc.parse(&completion).unwrap()).unwrap();
        assert_eq!(parsed["reasoning_content"], "  reason  ");
        assert_eq!(parsed["content"], "summary");
        let tool_calls = parsed["tool_calls"].as_array().unwrap();
        assert_eq!(tool_calls.len(), 1);
        assert_eq!(tool_calls[0]["function"]["name"], "lookup");
        let args: Value =
            serde_json::from_str(tool_calls[0]["function"]["arguments"].as_str().unwrap()).unwrap();
        assert_eq!(args, json!({"query": "value", "limit": 2}));

        // Reasoning-only followed directly by `\n\n<｜DSML｜ calls>` produces `content: null`.
        let no_summary = concat!(
            "thinking</think>\n\n",
            "<｜DSML｜ calls>\n",
            "<｜DSML｜ invoke name=\"lookup\">\n",
            "<｜DSML｜ parameter name=\"query\" string=\"true\">q</｜DSML｜ parameter>\n",
            "</｜DSML｜ invoke>\n",
            "</｜DSML｜ calls><｜end▁of▁sentence｜>"
        );
        let completion2 =
            Completion::new(no_summary, true, true).with_tools(Some(tools_json.to_string()));
        let parsed2: Value = serde_json::from_slice(&enc.parse(&completion2).unwrap()).unwrap();
        assert_eq!(parsed2["reasoning_content"], "thinking");
        assert!(parsed2["content"].is_null(), "{parsed2}");
        assert_eq!(parsed2["tool_calls"].as_array().unwrap().len(), 1);

        assert_eq!(
            enc.delimiters(),
            vec![
                "<think>",
                "</think>",
                "<｜DSML｜ calls>",
                "</｜DSML｜ calls>",
            ]
        );

        // Incremental mid-stream (`finished = false`) parsing emits tool name then argument
        // fragments without premature errors across arbitrary UTF-8 boundaries.
        let mut saw_name = false;
        let mut saw_partial_arg = false;
        for (idx, _) in v41_output.char_indices() {
            let prefix = &v41_output[..idx];
            let c = Completion::new(prefix, false, true).with_tools(Some(tools_json.to_string()));
            let out: Value = serde_json::from_slice(&enc.parse(&c).unwrap()).unwrap();
            if let Some(call) = out["tool_calls"].as_array().and_then(|arr| arr.first()) {
                assert_eq!(call["function"]["name"], "lookup");
                saw_name = true;
                if !call["function"]["arguments"].as_str().unwrap().is_empty() {
                    saw_partial_arg = true;
                }
            }
        }
        assert!(saw_name && saw_partial_arg);
    }

    #[test]
    fn open_supports_both_1017_without_template_file_and_1214_with_template_file() {
        use hlse::{Error, Result as SdkResult};

        struct FakeCheckpoint {
            template_file: Option<&'static str>,
        }

        impl hlse::objects::Checkpoint for FakeCheckpoint {
            fn file(&self, name: &str) -> SdkResult<Vec<u8>> {
                match (name, self.template_file) {
                    (TEMPLATE_FILE, Some(tpl)) => Ok(tpl.as_bytes().to_vec()),
                    _ => Err(Error::new(format!("missing {name}"))),
                }
            }

            fn format(&self) -> String {
                "safetensors".to_owned()
            }

            fn chat(&self) -> SdkResult<ChatOptions> {
                Ok(ChatOptions::default())
            }
        }

        struct Dispatch(FakeCheckpoint);

        impl hlse::base::test_objects::Dispatcher for Dispatch {
            fn call(
                &mut self,
                handle: u32,
                interface: &str,
                method: u32,
                input: &[u8],
            ) -> SdkResult<Vec<u8>> {
                use hlse::interface::Interface;
                assert_eq!(handle, 11);
                assert_eq!(interface, "Checkpoint");
                <dyn hlse::objects::Checkpoint as Interface>::dispatch(&mut self.0, method, input)
            }

            fn startup(&mut self, interface: &str) -> SdkResult<u32> {
                Err(Error::new(format!("unexpected startup {interface}")))
            }
        }

        let req = messages(json!({
            "messages": [{"role": "user", "content": "ping"}],
            "tools": [{
                "type": "function",
                "function": {
                    "name": "ping",
                    "description": "Ping",
                    "parameters": {"type": "object", "properties": {}}
                }
            }],
            "chat_template_kwargs": {"thinking": true}
        }));

        // 1017-style checkpoint (no `chat_template.jinja`) uses built-in template with full tools.
        let (_, prompt_1017) = hlse::base::test_objects::scope(
            Box::new(Dispatch(FakeCheckpoint {
                template_file: None,
            })),
            || {
                hlse::checkpoint::lend_checkpoint(11, |cp| -> SdkResult<Prompt> {
                    let enc = Encoding::open(cp)?;
                    Ok(enc.render(&req).unwrap())
                })
            },
        );
        let prompt_1017 = prompt_1017.unwrap();
        assert!(markup(&prompt_1017).contains("\"name\": \"ping\""));
        assert!(prompt_1017.reasoning);

        // 1214-style checkpoint (explicit `chat_template.jinja`) loads checkpoint template directly.
        let (_, prompt_1214) = hlse::base::test_objects::scope(
            Box::new(Dispatch(FakeCheckpoint {
                template_file: Some(DEFAULT_TEMPLATE),
            })),
            || {
                hlse::checkpoint::lend_checkpoint(11, |cp| -> SdkResult<Prompt> {
                    let enc = Encoding::open(cp)?;
                    Ok(enc.render(&req).unwrap())
                })
            },
        );
        let prompt_1214 = prompt_1214.unwrap();
        assert_eq!(markup(&prompt_1017), markup(&prompt_1214));
        assert!(prompt_1214.reasoning);
    }
}
