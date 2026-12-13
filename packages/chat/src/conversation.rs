//! A conversation as a chat template renders it: the request's messages in their OpenAI shape,
//! the tools the model may call, the request's template arguments and reasoning effort
//! ([`Render`]), read from the [`Messages`] the base hands a processor ([`Conversation::read`]).
//!
//! Reading validates the conversation against the OpenAI protocol (the roles, the content parts,
//! the tool calls of earlier turns) and takes each image part's bytes out of its `data:` URL: the
//! content inputs of the prompt, which the conversation's [`ContentPart::Image`] parts stand for
//! in order.

use base64::Engine as _;
use hlse::processor::{Messages, RenderError};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

/// One chat request to render into its prompt (`render`).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Render {
    /// The conversation, in order.
    pub messages: Vec<Message>,
    /// The tools the model may call; `None` when it may call none.
    pub tools: Option<Vec<Tool>>,
    /// The request's `chat_template_kwargs`, which replace the deployment's of the same name.
    pub template_kwargs: Option<Map<String, Value>>,
    /// The request's `reasoning_effort`, as the protocol names it (`low`, `high`, ...).
    pub reasoning_effort: Option<String>,
}

/// One message of a conversation, in its OpenAI shape.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "role", rename_all = "snake_case")]
pub enum Message {
    /// A system instruction.
    System {
        /// Its content.
        content: Content,
    },
    /// A developer instruction, which may declare tools of its own.
    Developer {
        /// Its content.
        content: Content,
        /// The tools it declares.
        tools: Option<Vec<Tool>>,
    },
    /// A user's message.
    User {
        /// Its content.
        content: Content,
    },
    /// An earlier assistant turn, as the client sends it back.
    Assistant {
        /// Its visible content.
        content: Option<Content>,
        /// Its reasoning.
        reasoning: Option<String>,
        /// The calls it made.
        tool_calls: Vec<ToolCall>,
    },
    /// A tool's result.
    Tool {
        /// Its content.
        content: Content,
        /// The call it responds.
        tool_call_id: String,
    },
}

/// A message's content: one text, or typed parts.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum Content {
    /// Plain text.
    Text(String),
    /// Text and image parts, in order.
    Parts(Vec<ContentPart>),
}

/// One part of a message's content.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ContentPart {
    /// Text.
    Text {
        /// The text.
        text: String,
    },
    /// An image: the next of [`Conversation::images`].
    Image,
}

/// A tool the model may call, in the OpenAI shape the client states it in.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum Tool {
    /// A function tool.
    Function {
        /// The function's declaration.
        function: Function,
    },
}

/// A function tool's declaration.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Function {
    /// The function's name.
    pub name: String,
    /// What it does.
    pub description: Option<String>,
    /// The JSON Schema of its arguments.
    pub parameters: Value,
    /// Whether the client asks for arguments that follow the schema exactly.
    pub strict: Option<bool>,
}

/// A call an earlier assistant turn made.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ToolCall {
    /// The call's identifier.
    pub id: String,
    /// The function called.
    pub function: FunctionCall,
}

/// The function of a call.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FunctionCall {
    /// The function's name.
    pub name: String,
    /// The arguments, as the JSON text the client sent; `None` when it sent none.
    pub arguments: Option<String>,
}

pub use hlse::processor::ContentFormat;

/// How a prompt ends after the conversation.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum GenerationPromptMode {
    /// Append a generation prompt for a new assistant turn: `add_generation_prompt = true` and
    /// `continue_final_message = false`.
    #[default]
    StartNewAssistant,
    /// Continue the final assistant message without opening a new turn:
    /// `continue_final_message = true`.
    ContinueFinalAssistant,
    /// Render the conversation without a generation prompt: `add_generation_prompt = false`.
    NoGenerationPrompt,
}

/// The largest image a `data:` URL may carry, as OpenAI limits image inputs: 20 MB.
const MAX_INLINE_IMAGE_BYTES: usize = 20_000_000;

/// One image of a conversation: its media type and its bytes, as the client sent them.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Image {
    /// The media type its `data:` URL states (`image/png`).
    pub mime: String,
    /// The image's container.
    pub bytes: Vec<u8>,
}

/// A conversation read from the [`Messages`] a processor renders: what its template renders,
/// how the prompt ends, and the images its image parts stand for, in order.
#[derive(Clone, Debug, PartialEq)]
pub struct Conversation {
    /// What the template renders.
    pub render: Render,
    /// How the prompt ends after it.
    pub mode: GenerationPromptMode,
    /// The images of its image parts, in the order the parts appear.
    pub images: Vec<Image>,
}

impl Conversation {
    /// The conversation `messages` states.
    ///
    /// # Errors
    ///
    /// A document that is no conversation, both `add_generation_prompt` and
    /// `continue_final_message`, an unknown role, a tool call that is no function's, a tool
    /// message without its call, an image part in an assistant message, an image `detail` other
    /// than `auto`, and an image that is not a base64 `data:` URL of at most 20 MB; each naming
    /// the request's field at fault.
    pub fn read(messages: &Messages) -> Result<Self, RenderError> {
        let raw: RawConversation = serde_json::from_slice(messages.json())
            .map_err(|error| RenderError::new(format!("invalid conversation: {error}")))?;
        let mode = mode(raw.add_generation_prompt, raw.continue_final_message)?;

        let mut images = Vec::new();
        let messages = raw
            .messages
            .iter()
            .map(|message| message.read(&mut images))
            .collect::<Result<Vec<_>, _>>()?;
        let tools = raw.tools.as_deref().map(tools).transpose()?;

        Ok(Self {
            render: Render {
                messages,
                tools,
                template_kwargs: raw.chat_template_kwargs,
                reasoning_effort: raw.reasoning_effort,
            },
            mode,
            images,
        })
    }
}

/// The conversation of a [`Messages`] document, as the client wrote its parts.
#[derive(Debug, Deserialize)]
struct RawConversation {
    messages: Vec<RawMessage>,
    tools: Option<Vec<RawTool>>,
    chat_template_kwargs: Option<Map<String, Value>>,
    reasoning_effort: Option<String>,
    add_generation_prompt: Option<bool>,
    continue_final_message: Option<bool>,
}

#[derive(Debug, Deserialize)]
struct RawMessage {
    role: String,
    content: Option<RawContent>,
    tool_calls: Option<Vec<RawToolCall>>,
    tool_call_id: Option<String>,
    reasoning: Option<String>,
    reasoning_content: Option<String>,
    tools: Option<Vec<RawTool>>,
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum RawContent {
    Text(String),
    Parts(Vec<RawContentPart>),
}

#[derive(Debug, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum RawContentPart {
    Text { text: String },
    ImageUrl { image_url: RawImageUrl },
}

#[derive(Debug, Deserialize)]
struct RawImageUrl {
    url: String,
    detail: Option<String>,
}

#[derive(Debug, Deserialize)]
struct RawTool {
    #[serde(rename = "type")]
    kind: String,
    function: RawFunction,
}

#[derive(Debug, Deserialize)]
struct RawFunction {
    name: String,
    description: Option<String>,
    parameters: Option<Value>,
    strict: Option<bool>,
}

#[derive(Debug, Deserialize)]
struct RawToolCall {
    id: String,
    #[serde(rename = "type")]
    kind: Option<String>,
    function: RawFunctionCall,
}

#[derive(Debug, Deserialize)]
struct RawFunctionCall {
    name: String,
    arguments: Option<String>,
}

/// The function tools of the JSON array `json`, as [`Messages`] and a completion state them.
///
/// # Errors
///
/// A document that is no array of tools, or a tool that is no function.
pub fn read_tools(json: &str) -> Result<Vec<Tool>, RenderError> {
    let raw: Vec<RawTool> = serde_json::from_str(json)
        .map_err(|error| RenderError::of("tools", format!("invalid tools: {error}")))?;
    tools(&raw)
}

/// How the prompt ends, as the request's two fields state it.
fn mode(
    add_generation_prompt: Option<bool>,
    continue_final_message: Option<bool>,
) -> Result<GenerationPromptMode, RenderError> {
    match (add_generation_prompt, continue_final_message) {
        (Some(true), Some(true)) => Err(RenderError::of(
            "continue_final_message",
            "cannot set both `add_generation_prompt` and `continue_final_message` to true",
        )),
        (_, Some(true)) => Ok(GenerationPromptMode::ContinueFinalAssistant),
        (Some(false), _) => Ok(GenerationPromptMode::NoGenerationPrompt),
        _ => Ok(GenerationPromptMode::StartNewAssistant),
    }
}

/// The function tools `raw` declares.
fn tools(raw: &[RawTool]) -> Result<Vec<Tool>, RenderError> {
    raw.iter()
        .map(|tool| {
            if tool.kind != "function" {
                return Err(RenderError::of(
                    "tools",
                    format!(
                        "unsupported tool type {:?}; only `function` is supported",
                        tool.kind
                    ),
                ));
            }
            Ok(Tool::Function {
                function: Function {
                    name: tool.function.name.clone(),
                    description: tool.function.description.clone(),
                    parameters: tool
                        .function
                        .parameters
                        .clone()
                        .unwrap_or_else(|| serde_json::json!({})),
                    strict: tool.function.strict,
                },
            })
        })
        .collect()
}

impl RawMessage {
    /// The message, its images appended to `images`.
    fn read(&self, images: &mut Vec<Image>) -> Result<Message, RenderError> {
        let content = |allow_images: bool, images: &mut Vec<Image>| {
            self.content
                .as_ref()
                .map(|content| content.read(allow_images, images))
                .transpose()
        };
        let text = |images: &mut Vec<Image>| -> Result<Content, RenderError> {
            Ok(content(true, images)?.unwrap_or_else(|| Content::Text(String::new())))
        };
        match self.role.as_str() {
            "system" => Ok(Message::System {
                content: text(images)?,
            }),
            "developer" => Ok(Message::Developer {
                content: text(images)?,
                tools: self.tools.as_deref().map(tools).transpose()?,
            }),
            "user" => Ok(Message::User {
                content: text(images)?,
            }),
            "assistant" => {
                let content = content(false, images)?;
                let reasoning = self
                    .reasoning
                    .clone()
                    .or_else(|| self.reasoning_content.clone());
                let mut tool_calls = Vec::new();
                for call in self.tool_calls.as_deref().unwrap_or_default() {
                    if let Some(kind) = &call.kind
                        && kind != "function"
                    {
                        return Err(RenderError::of(
                            "messages",
                            "Only function tool calls are supported.",
                        ));
                    }
                    tool_calls.push(ToolCall {
                        id: call.id.clone(),
                        function: FunctionCall {
                            name: call.function.name.clone(),
                            arguments: call.function.arguments.clone(),
                        },
                    });
                }
                Ok(Message::Assistant {
                    content,
                    reasoning,
                    tool_calls,
                })
            }
            "tool" => {
                let content = text(images)?;
                let tool_call_id = self.tool_call_id.clone().ok_or_else(|| {
                    RenderError::of("messages", "tool message must specify `tool_call_id`")
                })?;
                Ok(Message::Tool {
                    content,
                    tool_call_id,
                })
            }
            other => Err(RenderError::of(
                "messages",
                format!("unsupported message role {other:?}"),
            )),
        }
    }
}

impl RawContent {
    /// The content, its images appended to `images`; an image part is refused where
    /// `allow_images` is false (an assistant's content).
    fn read(&self, allow_images: bool, images: &mut Vec<Image>) -> Result<Content, RenderError> {
        let parts = match self {
            Self::Text(text) => return Ok(Content::Text(text.clone())),
            Self::Parts(parts) => parts,
        };
        let mut read = Vec::with_capacity(parts.len());
        for part in parts {
            match part {
                RawContentPart::Text { text } => {
                    read.push(ContentPart::Text { text: text.clone() })
                }
                RawContentPart::ImageUrl { image_url } => {
                    if !allow_images {
                        return Err(RenderError::of(
                            "messages",
                            "Assistant message content must be text.",
                        ));
                    }
                    if let Some(detail) = &image_url.detail
                        && detail != "auto"
                    {
                        return Err(RenderError::of(
                            "messages",
                            format!(
                                "unsupported image detail {detail:?}; only `auto` is supported"
                            ),
                        ));
                    }
                    images.push(data_url(&image_url.url)?);
                    read.push(ContentPart::Image);
                }
            }
        }
        Ok(Content::Parts(read))
    }
}

/// The image of a `data:<type>;base64,<payload>` URL: its type and its decoded bytes.
fn data_url(url: &str) -> Result<Image, RenderError> {
    let refused = |message: String| RenderError::of("messages", message);
    let rest = url
        .get(..5)
        .filter(|scheme| scheme.eq_ignore_ascii_case("data:"))
        .map(|_| &url[5..])
        .ok_or_else(|| {
            refused(
                "unsupported image_url scheme; expected a `data:<type>;base64,<payload>` URL"
                    .to_owned(),
            )
        })?;
    let (meta, payload) = rest.split_once(',').ok_or_else(|| {
        refused(
            "a data URL must have the form data:[<type>][;<parameter>];base64,<payload>".to_owned(),
        )
    })?;
    let mut parameters = meta.split(';');
    let mime = parameters.next().unwrap_or_default().trim().to_owned();
    if !parameters.any(|parameter| parameter.trim().eq_ignore_ascii_case("base64")) {
        return Err(refused(
            "a data URL image must be base64-encoded (`;base64,`)".to_owned(),
        ));
    }

    let bytes = base64::engine::general_purpose::STANDARD
        .decode(payload.trim())
        .map_err(|error| {
            refused(format!(
                "the data URL payload is not valid standard base64: {error}"
            ))
        })?;
    if bytes.is_empty() {
        return Err(refused(
            "decoded image payload must not be empty".to_owned(),
        ));
    }
    if bytes.len() > MAX_INLINE_IMAGE_BYTES {
        return Err(refused(format!(
            "image exceeds the {MAX_INLINE_IMAGE_BYTES}-byte size limit"
        )));
    }
    Ok(Image { mime, bytes })
}

/// Python truthiness for JSON values in `chat_template_kwargs`: `false`, `null`, numeric `0`,
/// empty strings, empty arrays, and empty objects are false; all other values are true.
pub fn truthy(value: &Value) -> bool {
    match value {
        Value::Null => false,
        Value::Bool(flag) => *flag,
        Value::Number(num) => num
            .as_i64()
            .map(|n| n != 0)
            .or_else(|| num.as_u64().map(|n| n != 0))
            .or_else(|| num.as_f64().map(|n| n != 0.0))
            .unwrap_or(false),
        Value::String(text) => !text.is_empty(),
        Value::Array(items) => !items.is_empty(),
        Value::Object(map) => !map.is_empty(),
    }
}

/// Resolves whether a chat request enables thinking mode from `chat_template_kwargs` (checking
/// `keys` in order with Python [`truthy`] semantics) and optional `reasoning_effort` (any value
/// other than `"none"` enables thinking). Returns `default` when neither is stated.
pub fn thinking_enabled(
    kwargs: Option<&Map<String, Value>>,
    keys: &[&str],
    reasoning_effort: Option<&str>,
    default: bool,
) -> bool {
    if let Some(map) = kwargs {
        for key in keys {
            if let Some(value) = map.get(*key) {
                return truthy(value);
            }
        }
    }
    if let Some(effort) = reasoning_effort {
        return !effort.eq_ignore_ascii_case("none");
    }
    default
}
