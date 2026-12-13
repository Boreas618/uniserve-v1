//! Ergo's prompt encoding: a conversation framed by the control pieces of Ergo's tokenizer, as its
//! reference serving encodes it (SGLang's `srt/entrypoints/openai/encoding_ergo.py`, behind its
//! `/v1/chat/completions`).
//!
//! ```text
//! System<ctrl0>{system}{tool definitions}<ctrl100>          the first system turn
//! \n User<ctrl0>{user}<ctrl100>
//! \n Assistant<ctrl0><ctrl1>{reasoning}<ctrl2>{content}<ctrl3>{call}<ctrl4>…<ctrl100>
//! \n CodeExecutor<ctrl0>{result}<ctrl100>                    one per call, in the calls' order
//! \nAssistant<ctrl0><ctrl1>                                   the generation prompt, thinking
//! \nAssistant<ctrl0><ctrl1><ctrl2>                            the generation prompt, answering
//! ```
//!
//! Message text is ordinary text: each text is a [`PromptItem::Text`] of its own, which the base
//! tokenizes without matching special tokens, so a control piece a client types (`<ctrl3>`) is
//! text and never a boundary, and no token spans a boundary. Each boundary is a
//! [`PromptItem::Special`], appended by its identifier. The pieces are the reference encoder's, one for
//! one: the newline between turns and each speaker's label are texts of their own, the tool
//! definitions join the first system turn's text into one, and the generation prompt's newline
//! and label are one text.

use chat::{
    ToolCallFormat,
    conversation::{
        Content, ContentPart, Conversation, GenerationPromptMode, Message, Tool, ToolCall,
        thinking_enabled,
    },
    output::CONTROL,
};
use hlse::processor::{Messages, Prompt, PromptItem, RenderError};
use serde_json::{Map, Value};

/// The system turn of a conversation whose client sent none.
const DEFAULT_SYSTEM_PROMPT: &str = "You are Ergo, a model built by Amazon. You are a helpful \
    agent that is good at everything. Do not present yourself as a real human being; act as a \
    helpful assistant.";

/// The piece that opens a speaker's turn.
const OPEN: &str = "<ctrl0>";

/// The piece that closes a turn, which also ends the assistant's.
const CLOSE: &str = "<ctrl100>";

/// The label of the assistant's turns, which the generation prompt opens.
const ASSISTANT: &str = "Assistant";

/// The prompt `messages` encode into: the conversation's pieces, ended by the generation prompt
/// or by the final assistant message it continues, and whether the completion begins in the
/// assistant's reasoning.
///
/// The model thinks when the request's `chat_template_kwargs` state a true `thinking` (Python's
/// truth: not `false`, `0`, `null` or empty); without it, when the request states a
/// `reasoning_effort` other than `none`; otherwise it answers directly, as the reference serving
/// does by default. `add_generation_prompt` changes nothing, as in the reference.
///
/// # Errors
///
/// A document that is no conversation, a role the encoding has no speaker for, content other
/// than text, a history tool call whose arguments are no JSON object, and a tool whose
/// parameters are no object; each naming the request's field at fault.
pub(crate) fn encode(messages: &Messages) -> Result<Prompt, RenderError> {
    let conversation = Conversation::read(messages)?;
    if !conversation.images.is_empty() {
        return Err(RenderError::of(
            "messages",
            "Ergo content supports text parts only",
        ));
    }

    let thinking = thinking_enabled(
        conversation.render.template_kwargs.as_ref(),
        &["thinking"],
        conversation.render.reasoning_effort.as_deref(),
        false,
    );

    let ordered = order_tool_results(conversation.render.messages);
    let has_system = ordered
        .iter()
        .any(|message| matches!(message, Message::System { .. } | Message::Developer { .. }));
    let continues_last = conversation.mode == GenerationPromptMode::ContinueFinalAssistant
        && matches!(ordered.last(), Some(Message::Assistant { .. }));

    let mut pieces = Vec::new();
    // The tool definitions go on the first system turn only.
    let mut tools = conversation.render.tools.unwrap_or_default();
    let mut emitted = false;
    if !has_system {
        text(&mut pieces, "System");
        special(&mut pieces, OPEN);
        let mut body = DEFAULT_SYSTEM_PROMPT.to_owned();
        if !tools.is_empty() {
            body.push_str(&tool_definitions(&std::mem::take(&mut tools))?);
        }
        text(&mut pieces, &body);
        special(&mut pieces, CLOSE);
        emitted = true;
    }

    for (index, message) in ordered.iter().enumerate() {
        if emitted {
            text(&mut pieces, "\n");
        }
        emitted = true;
        text(&mut pieces, speaker(message));
        special(&mut pieces, OPEN);

        match message {
            Message::Assistant {
                content,
                reasoning,
                tool_calls,
            } => assistant(
                &mut pieces,
                content.as_ref(),
                reasoning.as_deref(),
                tool_calls,
            )?,
            Message::System { content } | Message::Developer { content, .. } => {
                let mut body = text_content(content)?;
                if !tools.is_empty() {
                    // One text: a system prompt ending in "\n" merges with the block's leading
                    // "\n" into one token, as in the model's training data.
                    body.push_str(&tool_definitions(&std::mem::take(&mut tools))?);
                }
                text(&mut pieces, &body);
            }
            Message::User { content } | Message::Tool { content, .. } => {
                text(&mut pieces, &text_content(content)?);
            }
        }

        if !(continues_last && index == ordered.len() - 1) {
            special(&mut pieces, CLOSE);
        }
    }

    // A new assistant turn opens inside its reasoning, which it closes at once when the model
    // answers directly; a continued final message is left where the client ended it.
    if !continues_last {
        text(&mut pieces, &format!("\n{ASSISTANT}"));
        special(&mut pieces, OPEN);
        special(&mut pieces, CONTROL.open);
        if !thinking {
            special(&mut pieces, CONTROL.close);
        }
    }

    Ok(Prompt {
        pieces,
        inputs: Vec::new(),
        reasoning: thinking && !continues_last,
    })
}

/// Maps a parsed conversation [`Message`] to its Ergo speaker label.
const fn speaker(message: &Message) -> &'static str {
    match message {
        Message::System { .. } | Message::Developer { .. } => "System",
        Message::User { .. } => "User",
        Message::Assistant { .. } => ASSISTANT,
        Message::Tool { .. } => "CodeExecutor",
    }
}

/// `turns` with each run of tool results after an assistant turn that made calls put in the
/// order of the calls they answer.
///
/// The format carries no call identifier: the n-th result answers the n-th call, while a client
/// may send results in completion order. A result matching no call keeps its place after the
/// others; results keep their order among themselves (a stable sort), and of two calls with one
/// identifier, a result answers the later.
fn order_tool_results(turns: Vec<Message>) -> Vec<Message> {
    let mut ordered = Vec::with_capacity(turns.len());
    let mut turns = turns.into_iter().peekable();
    while let Some(message) = turns.next() {
        let calls: Vec<String> = match &message {
            Message::Assistant { tool_calls, .. } => {
                tool_calls.iter().map(|call| call.id.clone()).collect()
            }
            _ => Vec::new(),
        };
        ordered.push(message);
        if calls.is_empty() {
            continue;
        }

        let position = |id: &str| {
            calls
                .iter()
                .rposition(|call| call == id)
                .unwrap_or(calls.len())
        };
        let mut results = Vec::new();
        while let Some(result) = turns.next_if(|next| matches!(next, Message::Tool { .. })) {
            results.push(result);
        }
        results.sort_by_key(|result| match result {
            Message::Tool { tool_call_id, .. } => position(tool_call_id),
            _ => calls.len(),
        });
        ordered.extend(results);
    }
    ordered
}

/// The pieces of an assistant turn's body: its reasoning, empty when it reasoned none, its
/// content, and each call's JSON.
fn assistant(
    pieces: &mut Vec<PromptItem>,
    content: Option<&Content>,
    reasoning: Option<&str>,
    tool_calls: &[ToolCall],
) -> Result<(), RenderError> {
    special(pieces, CONTROL.open);
    text(pieces, reasoning.unwrap_or_default());
    special(pieces, CONTROL.close);
    if let Some(content) = content {
        text(pieces, &text_content(content)?);
    }

    let (open, close) = ToolCallFormat::ControlJson.delimiters();
    for call in tool_calls {
        let payload = serde_json::json!({
            "name": call.function.name,
            "arguments": arguments(call.function.arguments.as_deref())?,
        });
        special(pieces, open);
        text(
            pieces,
            &chat::json::dumps(&payload, chat::json::Separators::Compact),
        );
        special(pieces, close);
    }
    Ok(())
}

/// A history call's arguments: the JSON object its text states, or an empty object when absent.
fn arguments(raw: Option<&str>) -> Result<Value, RenderError> {
    let refused = |message: &str| RenderError::of("messages", message.to_owned());
    let Some(raw) = raw else {
        return Ok(Value::Object(Map::new()));
    };
    let parsed: Value = serde_json::from_str(raw)
        .map_err(|_| refused("Assistant tool call function.arguments must be valid JSON."))?;
    match parsed {
        Value::Object(_) => Ok(parsed),
        _ => Err(refused(
            "Assistant tool call function.arguments must be a JSON object.",
        )),
    }
}

/// Flattens a parsed [`Content`] to one text string, refusing image parts.
fn text_content(content: &Content) -> Result<String, RenderError> {
    match content {
        Content::Text(text) => Ok(text.clone()),
        Content::Parts(parts) => parts
            .iter()
            .map(|part| match part {
                ContentPart::Text { text } => Ok(text.as_str()),
                ContentPart::Image => Err(RenderError::of(
                    "messages",
                    "Ergo content supports text parts only",
                )),
            })
            .collect(),
    }
}

/// The tool definitions block the first system turn ends with: each tool's name, description and
/// complete parameters schema in the client's key order, as compact JSON.
fn tool_definitions(tools: &[Tool]) -> Result<String, RenderError> {
    let definitions = tools
        .iter()
        .map(tool_definition)
        .collect::<Result<Vec<_>, _>>()?;
    let payload = chat::json::dumps(&Value::Array(definitions), chat::json::Separators::Compact);
    Ok(format!(
        "\nThe tool definition is:\n\n```json\n{payload}\n```"
    ))
}

/// One tool's definition: its function's name, its description (empty when it states none) and
/// its parameters schema, `"type": "object"` first and `"properties": {}` after `type` where the
/// schema states neither.
fn tool_definition(tool: &Tool) -> Result<Value, RenderError> {
    let Tool::Function { function } = tool;
    let description = function.description.as_deref().unwrap_or("");
    let parameters = match &function.parameters {
        Value::Null => Map::new(),
        Value::Object(parameters) => parameters.clone(),
        _ => {
            return Err(RenderError::of(
                "tools",
                format!("tool {}: parameters must be a JSON object", function.name),
            ));
        }
    };

    let mut schema = Map::new();
    if !parameters.contains_key("type") {
        schema.insert("type".to_owned(), Value::String("object".to_owned()));
        if !parameters.contains_key("properties") {
            schema.insert("properties".to_owned(), Value::Object(Map::new()));
        }
    }
    let lacks_properties = !parameters.contains_key("properties");
    for (key, value) in parameters {
        let typed = key == "type";
        schema.insert(key, value);
        if typed && lacks_properties {
            schema.insert("properties".to_owned(), Value::Object(Map::new()));
        }
    }

    Ok(serde_json::json!({
        "type": "function",
        "function": {
            "name": function.name,
            "description": description,
            "parameters": schema,
        },
    }))
}

/// Appends the ordinary text `text`; an empty text adds no token, so it is no piece.
fn text(pieces: &mut Vec<PromptItem>, text: &str) {
    if !text.is_empty() {
        pieces.push(PromptItem::Text(text.to_owned()));
    }
}

/// Appends the control piece `piece`.
fn special(pieces: &mut Vec<PromptItem>, piece: &str) {
    pieces.push(PromptItem::Special(piece.to_owned()));
}

#[cfg(test)]
mod tests {
    use serde::Deserialize;

    use super::*;

    /// One case of the reference serving's encodings (`tests/prompts.json`, written by
    /// `tests/prompts.py` with SGLang's own encoder): a chat completion request and the pieces of
    /// its prompt.
    #[derive(Deserialize)]
    struct Case {
        name: String,
        request: Map<String, Value>,
        pieces: Vec<(String, String)>,
    }

    /// The conversation the OpenAI handler hands the processor for `request`: its messages,
    /// tools, template arguments, reasoning effort and how the prompt ends.
    fn conversation(request: &Map<String, Value>) -> Messages {
        let field = |name: &str| request.get(name).cloned().unwrap_or(Value::Null);
        let mut document = serde_json::json!({
            "messages": field("messages"),
            "chat_template_kwargs": field("chat_template_kwargs"),
            "reasoning_effort": field("reasoning_effort"),
            "add_generation_prompt": field("add_generation_prompt"),
            "continue_final_message": field("continue_final_message"),
        });
        if let Some(tools) = request.get("tools") {
            document["tools"] = tools.clone();
        }
        Messages::new(document.to_string().into_bytes())
    }

    /// Every conversation encodes into the reference encoder's pieces: a plain chat, a system
    /// prompt with tools, a tool round trip whose results arrive out of order, thinking off and
    /// turned on by a reasoning effort, control pieces typed into system, user, tool and
    /// tool-call text, a continued final assistant message, and a developer turn of text parts.
    #[test]
    fn conversations_encode_into_the_reference_encoders_pieces() {
        let cases: Vec<Case> = serde_json::from_str(include_str!("../tests/prompts.json")).unwrap();
        assert!(cases.len() >= 8);
        for case in cases {
            let prompt = encode(&conversation(&case.request))
                .unwrap_or_else(|refusal| panic!("{}: {refusal:?}", case.name));
            let expected: Vec<PromptItem> = case
                .pieces
                .into_iter()
                .map(|(kind, text)| match kind.as_str() {
                    "text" => PromptItem::Text(text),
                    _ => PromptItem::Special(text),
                })
                .collect();
            assert_eq!(prompt.pieces, expected, "{}", case.name);
            assert!(prompt.inputs.is_empty(), "{}", case.name);
        }
    }

    /// The completion begins in the reasoning when the new turn thinks, and outside it when the
    /// model answers directly or continues the final assistant message.
    #[test]
    fn the_completion_begins_where_the_prompt_leaves_the_turn() {
        let reasoning = |document: Value| {
            encode(&Messages::new(document.to_string().into_bytes()))
                .unwrap()
                .reasoning
        };
        let user = serde_json::json!([{"role": "user", "content": "hi"}]);
        assert!(!reasoning(serde_json::json!({"messages": user})));
        assert!(reasoning(serde_json::json!({
            "messages": user, "chat_template_kwargs": {"thinking": true}
        })));
        assert!(!reasoning(serde_json::json!({
            "messages": user, "reasoning_effort": "none"
        })));
        assert!(!reasoning(serde_json::json!({
            "messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "a"}],
            "chat_template_kwargs": {"thinking": true},
            "continue_final_message": true,
        })));
    }

    /// A conversation the encoding cannot frame is refused, naming the field at fault: an image
    /// part, a role without a speaker, and history arguments that are no JSON object.
    #[test]
    fn unframeable_conversations_are_refused() {
        let refusal = |document: Value| {
            encode(&Messages::new(document.to_string().into_bytes())).unwrap_err()
        };
        let image = refusal(
            serde_json::json!({"messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}}]}]}),
        );
        assert_eq!(image.param.as_deref(), Some("messages"));

        let root = refusal(serde_json::json!({"messages": [{"role": "root", "content": "x"}]}));
        assert_eq!(root.param.as_deref(), Some("messages"));
        assert!(
            root.message.contains("unsupported message role"),
            "{root:?}"
        );

        let arguments = refusal(serde_json::json!({"messages": [{"role": "assistant",
            "tool_calls": [{"id": "a", "function": {"name": "f", "arguments": "[1]"}}]}]}));
        assert!(arguments.message.contains("JSON object"), "{arguments:?}");
    }
}
