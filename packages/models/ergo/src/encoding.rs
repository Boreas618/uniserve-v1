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
//! Message text is ordinary text: each text is a [`Piece::Text`] of its own, which the base
//! tokenizes without matching special tokens, so a control piece a client types (`<ctrl3>`) is
//! text and never a boundary, and no token spans a boundary. Each boundary is a
//! [`Piece::Special`], appended by its identifier. The pieces are the reference encoder's, one for
//! one: the newline between turns and each speaker's label are texts of their own, the tool
//! definitions join the first system turn's text into one, and the generation prompt's newline
//! and label are one text.

use chat::{ToolCallFormat, output::CONTROL};
use evoserve::processor::{Messages, Piece, Prompt, Refusal};
use serde::Deserialize;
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

/// The roles a message may take, as the reference serving's request schema accepts them: `user`
/// exactly, and the others in any letter case (`ChatCompletionMessageGenericParam`).
const ROLES: [&str; 7] = [
    "system",
    "assistant",
    "tool",
    "function",
    "developer",
    "latest_reminder",
    "root",
];

/// A conversation to encode, as the base states it ([`Messages`]).
#[derive(Debug, Deserialize)]
struct Conversation {
    messages: Vec<Message>,
    /// The tools the model may call; absent when it may call none.
    tools: Option<Vec<Value>>,
    chat_template_kwargs: Option<Map<String, Value>>,
    reasoning_effort: Option<String>,
    continue_final_message: Option<bool>,
}

/// One message, with the fields the encoding reads.
#[derive(Debug, Deserialize)]
struct Message {
    role: String,
    content: Option<Value>,
    reasoning_content: Option<String>,
    tool_calls: Option<Vec<Call>>,
    tool_call_id: Option<String>,
}

/// A call an earlier assistant turn made.
#[derive(Debug, Deserialize)]
struct Call {
    id: Option<String>,
    function: Function,
}

/// The function of a call: its name, and its arguments as the JSON text or the object the
/// client sent.
#[derive(Debug, Deserialize)]
struct Function {
    name: String,
    arguments: Option<Value>,
}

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
pub(crate) fn encode(messages: &Messages) -> Result<Prompt, Refusal> {
    let conversation: Conversation = serde_json::from_slice(messages.json())
        .map_err(|error| Refusal::new(format!("invalid conversation: {error}")))?;
    let thinking = thinking(&conversation);

    let messages = conversation
        .messages
        .into_iter()
        .map(|mut message| {
            message.role = role(&message.role)?.to_owned();
            Ok(message)
        })
        .collect::<Result<Vec<_>, Refusal>>()?;
    let mut ordered = order_tool_results(messages);
    if !ordered
        .iter()
        .any(|message| matches!(message.role.as_str(), "system" | "developer"))
    {
        ordered.insert(0, system(DEFAULT_SYSTEM_PROMPT));
    }
    let continues_last = conversation.continue_final_message == Some(true)
        && ordered
            .last()
            .is_some_and(|message| message.role == "assistant");

    let mut pieces = Vec::new();
    // The tool definitions go on the first system turn only.
    let mut tools = conversation.tools.unwrap_or_default();
    for (index, message) in ordered.iter().enumerate() {
        let label = label(&message.role)?;
        if index > 0 {
            text(&mut pieces, "\n");
        }
        text(&mut pieces, label);
        special(&mut pieces, OPEN);

        if message.role == "assistant" {
            assistant(&mut pieces, message)?;
        } else {
            let mut body = content(message.content.as_ref())?;
            if label == "System" && !tools.is_empty() {
                // One text: a system prompt ending in "\n" merges with the block's leading "\n"
                // into one token, as in the model's training data.
                body.push_str(&tool_definitions(&std::mem::take(&mut tools))?);
            }
            text(&mut pieces, &body);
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

/// Whether the model reasons before it answers: the request's `thinking` template argument, else
/// a reasoning effort other than `none` (which the reference's request schema turns into that
/// argument), else not.
fn thinking(conversation: &Conversation) -> bool {
    let stated = conversation
        .chat_template_kwargs
        .as_ref()
        .and_then(|kwargs| kwargs.get("thinking"));
    match (stated, conversation.reasoning_effort.as_deref()) {
        (Some(thinking), _) => truthy(thinking),
        (None, Some(effort)) => effort != "none",
        (None, None) => false,
    }
}

/// Python's truth of a JSON value.
fn truthy(value: &Value) -> bool {
    match value {
        Value::Null => false,
        Value::Bool(value) => *value,
        Value::Number(number) => number.as_f64().is_some_and(|number| number != 0.0),
        Value::String(text) => !text.is_empty(),
        Value::Array(items) => !items.is_empty(),
        Value::Object(fields) => !fields.is_empty(),
    }
}

/// The role `role` names, as the request schema normalizes it: `user`, or another known role in
/// lower case.
fn role(role: &str) -> Result<&'static str, Refusal> {
    if role == "user" {
        return Ok("user");
    }
    let lower = role.to_lowercase();
    ROLES
        .into_iter()
        .find(|known| *known == lower)
        .ok_or_else(|| Refusal::of("messages", format!("unsupported message role {role:?}")))
}

/// The speaker label of `role`'s turns.
fn label(role: &str) -> Result<&'static str, Refusal> {
    match role {
        "system" | "developer" => Ok("System"),
        "user" => Ok("User"),
        "assistant" => Ok(ASSISTANT),
        "tool" | "function" => Ok("CodeExecutor"),
        other => Err(Refusal::of(
            "messages",
            format!("Unsupported Ergo chat role: {other:?}"),
        )),
    }
}

/// A system message of `content`.
fn system(content: &str) -> Message {
    Message {
        role: "system".to_owned(),
        content: Some(Value::String(content.to_owned())),
        reasoning_content: None,
        tool_calls: None,
        tool_call_id: None,
    }
}

/// `messages` with each run of tool results after an assistant turn that made calls put in the
/// order of the calls they answer.
///
/// The format carries no call identifier: the n-th result answers the n-th call, while a client
/// may send results in completion order. A result matching no call keeps its place after the
/// others; results keep their order among themselves (a stable sort), and of two calls with one
/// identifier, a result answers the later.
fn order_tool_results(messages: Vec<Message>) -> Vec<Message> {
    let mut ordered = Vec::with_capacity(messages.len());
    let mut messages = messages.into_iter().peekable();
    while let Some(message) = messages.next() {
        let calls: Vec<Option<String>> = message
            .tool_calls
            .iter()
            .flatten()
            .map(|call| call.id.clone())
            .collect();
        let made_calls = message.role == "assistant" && !calls.is_empty();
        ordered.push(message);
        if !made_calls {
            continue;
        }

        let position = |id: &Option<String>| {
            calls
                .iter()
                .rposition(|call| call == id)
                .unwrap_or(calls.len())
        };
        let mut results = Vec::new();
        while let Some(result) =
            messages.next_if(|next| matches!(next.role.as_str(), "tool" | "function"))
        {
            results.push(result);
        }
        results.sort_by_key(|result| position(&result.tool_call_id));
        ordered.extend(results);
    }
    ordered
}

/// The pieces of an assistant turn's body: its reasoning, empty when it reasoned none, its
/// content, and each call's JSON.
fn assistant(pieces: &mut Vec<Piece>, message: &Message) -> Result<(), Refusal> {
    special(pieces, CONTROL.open);
    text(
        pieces,
        message.reasoning_content.as_deref().unwrap_or_default(),
    );
    special(pieces, CONTROL.close);
    text(pieces, &content(message.content.as_ref())?);

    let (open, close) = ToolCallFormat::ControlJson.delimiters();
    for call in message.tool_calls.iter().flatten() {
        let payload = serde_json::json!({
            "name": call.function.name,
            "arguments": arguments(call.function.arguments.as_ref())?,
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

/// A history call's arguments: the object its JSON text states, or the object itself; an empty
/// object when it states none.
fn arguments(arguments: Option<&Value>) -> Result<Value, Refusal> {
    let refused = |message: &str| Refusal::of("messages", message.to_owned());
    let arguments = match arguments {
        None | Some(Value::Null) => return Ok(Value::Object(Map::new())),
        Some(Value::String(text)) => serde_json::from_str(text)
            .map_err(|_| refused("Assistant tool call function.arguments must be valid JSON."))?,
        Some(other) => other.clone(),
    };
    match arguments {
        Value::Object(_) => Ok(arguments),
        _ => Err(refused(
            "Assistant tool call function.arguments must be a JSON object.",
        )),
    }
}

/// A message's content as one text: a string, or its text parts joined; none is empty.
fn content(content: Option<&Value>) -> Result<String, Refusal> {
    let refused = |message: String| Refusal::of("messages", message);
    match content {
        None | Some(Value::Null) => Ok(String::new()),
        Some(Value::String(text)) => Ok(text.clone()),
        Some(Value::Array(parts)) => parts
            .iter()
            .map(|part| match part.get("type").and_then(Value::as_str) {
                Some("text") => part
                    .get("text")
                    .and_then(Value::as_str)
                    .ok_or_else(|| refused("a text part must state its `text`".to_owned())),
                kind => Err(refused(format!(
                    "Ergo content supports text parts only, got {kind:?}"
                ))),
            })
            .collect(),
        Some(_) => Err(refused(
            "Ergo content must be a string or a list of parts".to_owned(),
        )),
    }
}

/// The tool definitions block the first system turn ends with: each tool's name, description and
/// complete parameters schema in the client's key order, as compact JSON.
fn tool_definitions(tools: &[Value]) -> Result<String, Refusal> {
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
fn tool_definition(tool: &Value) -> Result<Value, Refusal> {
    let function = tool.get("function").filter(|function| truthy(function));
    let field = |name: &str| function.and_then(|function| function.get(name));

    let name = field("name").cloned().unwrap_or(Value::Null);
    let description = field("description")
        .filter(|description| truthy(description))
        .cloned()
        .unwrap_or_else(|| Value::String(String::new()));
    let parameters = match field("parameters") {
        None | Some(Value::Null) => Map::new(),
        Some(Value::Object(parameters)) => parameters.clone(),
        Some(_) => {
            return Err(Refusal::of(
                "tools",
                format!("tool {name}: parameters must be a JSON object"),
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
        "function": {"name": name, "description": description, "parameters": schema},
    }))
}

/// Appends the ordinary text `text`; an empty text adds no token, so it is no piece.
fn text(pieces: &mut Vec<Piece>, text: &str) {
    if !text.is_empty() {
        pieces.push(Piece::Text(text.to_owned()));
    }
}

/// Appends the control piece `piece`.
fn special(pieces: &mut Vec<Piece>, piece: &str) {
    pieces.push(Piece::Special(piece.to_owned()));
}

#[cfg(test)]
mod tests {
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
            let expected: Vec<Piece> = case
                .pieces
                .into_iter()
                .map(|(kind, text)| match kind.as_str() {
                    "text" => Piece::Text(text),
                    _ => Piece::Special(text),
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
        assert!(
            root.message.contains("Unsupported Ergo chat role"),
            "{root:?}"
        );

        let arguments = refusal(serde_json::json!({"messages": [{"role": "assistant",
            "tool_calls": [{"id": "a", "function": {"name": "f", "arguments": "[1]"}}]}]}));
        assert!(arguments.message.contains("JSON object"), "{arguments:?}");
    }
}
