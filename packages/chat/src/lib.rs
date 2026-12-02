//! The chat formats model packages' processors are written with.
//!
//! A chat model's [`Processor`](evoserve::processor::Processor) is the model's prompt format and
//! the formats its completions are written in. What its checkpoints share with every Hugging
//! Face chat model is here once, for the model packages to compose:
//!
//! - [`conversation`]: the conversation a chat request states, read from the processor's
//!   [`Messages`] and validated against the OpenAI protocol;
//! - [`template`]: the Hugging Face Jinja chat template a checkpoint publishes, rendered with
//!   Python Jinja's semantics;
//! - [`json`](mod@json): JSON as Python's `json.dumps` writes it, as reference servings write the JSON of
//!   their prompts and messages;
//! - [`output`]: the reasoning and tool-call formats a model writes, each named for what is
//!   written and not for a model ([`ReasoningFormat`], [`ToolCallFormat`]), and the streaming
//!   parser that splits a completion into reasoning, content and tool calls.
//!
//! [`Chat`] composes them into the processor of a model that is prompted through its
//! checkpoint's chat template: a model package states its [`Formats`] and implements
//! `Processor` over a `Chat`.

pub mod conversation;
pub mod json;
pub mod output;
pub mod template;
#[cfg(test)]
mod testing;
#[cfg(test)]
mod tests;

use std::collections::BTreeSet;

use serde::Deserialize;
use serde_json::{Value, json};
use evoserve::checkpoint::Checkpoint;
use evoserve::processor::{Completion, Input, Messages, Piece, Prompt, Refusal};

use conversation::{Conversation, Tool};
use output::{Event, Options, Parser};
pub use output::{ReasoningFormat, ToolCallFormat};
use template::metadata::{self, TokenizerConfig};
use template::{HfChatRenderer, MultimodalRenderInfo};

/// The file a checkpoint keeps its chat template in, as Jinja source, since `transformers` saves
/// templates as files of their own.
const TEMPLATE_FILE: &str = "chat_template.jinja";

/// What a chat model writes and how it takes images: the formats its processor renders and
/// parses in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Formats {
    /// How the model delimits its reasoning, when it reasons.
    pub reasoning: Option<ReasoningFormat>,
    /// How the model writes tool calls, when it calls tools.
    pub tool_calls: Option<ToolCallFormat>,
    /// How the model's prompts take images, when it takes them; a model without it refuses an
    /// image part.
    pub images: Option<ImageMarkup>,
}

impl Formats {
    /// The tokens the formats' delimiters are written with, which the model's parse reads
    /// (`Processor::delimiters`): the reasoning format's opening and closing text, and the
    /// tool-call format's opening and closing tag. A tool-call delimiter's surrounding newlines
    /// belong to the format but are text of their own, so its token is the tag alone.
    pub fn delimiters(&self) -> Vec<String> {
        let reasoning = self
            .reasoning
            .into_iter()
            .flat_map(|format| [format.open, format.close]);
        let tool_calls = self.tool_calls.into_iter().flat_map(|format| {
            let (open, close) = format.delimiters();
            [open.trim(), close.trim()]
        });

        reasoning.chain(tool_calls).map(str::to_owned).collect()
    }

    /// The control pieces the formats delimit with (`output::CONTROL`, `ControlJson`): special
    /// tokens the model never writes as text. A piece the parse does not consume, such as one
    /// inside the reasoning or a closing piece without its opening, is dropped from the message's
    /// text, as the model's reference serving drops every control piece outside its grammar.
    fn control_pieces(&self) -> Vec<&'static str> {
        let mut pieces = Vec::new();
        if self.reasoning == Some(output::CONTROL) {
            pieces.extend([output::CONTROL.open, output::CONTROL.close]);
        }
        if self.tool_calls == Some(ToolCallFormat::ControlJson) {
            let (open, close) = ToolCallFormat::ControlJson.delimiters();
            pieces.extend([open, close]);
        }
        pieces
    }
}

/// How a chat model's prompts take images.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ImageMarkup {
    /// The token text the model's template writes where one image stands, which the image's
    /// rows replace ([`Input::placeholder`]).
    pub placeholder: &'static str,
    /// The text a template that flattens message content to a string is given for one image:
    /// the model's image markup around [`Self::placeholder`].
    pub markup: &'static str,
    /// The model function that encodes an image into its rows ([`Input::function`]).
    pub function: &'static str,
}

/// The processor of a chat model prompted through its checkpoint's Hugging Face chat template.
///
/// It renders a conversation with the template and the tokenizer's special tokens, writes an
/// [`Input`] for each image, states whether the prompt opens the model's reasoning, and parses
/// a completion in the model's [`Formats`].
pub struct Chat {
    formats: Formats,
    /// The renderer of the checkpoint's template, or why the checkpoint has none.
    renderer: Result<HfChatRenderer, String>,
    /// The text of every special token of the tokenizer: what bounds the prompt's last turn.
    specials: BTreeSet<String>,
}

impl Chat {
    /// The processor of a model writing `formats`, over `checkpoint`'s template
    /// (`chat_template.jinja`, else the `chat_template` field of `tokenizer_config.json`, as
    /// `transformers` loads it) and tokenizer metadata.
    ///
    /// A checkpoint whose template is missing or does not compile opens all the same: every
    /// render refuses, naming why.
    ///
    /// # Errors
    ///
    /// A `tokenizer_config.json` that is not one.
    pub fn open(checkpoint: &Checkpoint, formats: Formats) -> evoserve::Result<Self> {
        let template = checkpoint
            .file(TEMPLATE_FILE)
            .ok()
            .and_then(|bytes| String::from_utf8(bytes).ok());
        let tokenizer_config = checkpoint.file(metadata::TOKENIZER_CONFIG).ok();

        Self::new(formats, template, tokenizer_config.as_deref())
    }

    /// The processor of a model writing `formats`, over the checkpoint's template file's source
    /// `template` and its `tokenizer_config.json`, each when the checkpoint publishes it.
    ///
    /// # Errors
    ///
    /// A `tokenizer_config.json` that is not one.
    pub fn new(
        formats: Formats,
        template: Option<String>,
        tokenizer_config: Option<&[u8]>,
    ) -> evoserve::Result<Self> {
        // A checkpoint without the file states no special token.
        let (config, declared): (TokenizerConfig, DeclaredTokens) = match tokenizer_config {
            Some(bytes) => (serde_json::from_slice(bytes)?, serde_json::from_slice(bytes)?),
            None => Default::default(),
        };

        let source = template.or_else(|| config.chat_template.clone());
        let special_tokens = Some(config.special_tokens.clone()).filter(|tokens| !tokens.is_empty());
        let renderer = match source {
            None => Err("chat template is required but none was found in checkpoint".to_owned()),
            Some(source) => HfChatRenderer::new(Some(source), serde_json::Map::new(), None)
                .map(|renderer| {
                    renderer
                        .with_special_tokens(special_tokens)
                        .with_multimodal(formats.images.map(|images| MultimodalRenderInfo {
                            placeholder_token: images.markup.to_owned(),
                        }))
                })
                .map_err(|error| format!("invalid checkpoint chat template: {error}")),
        };

        Ok(Self {
            formats,
            renderer,
            specials: declared.specials(),
        })
    }

    /// Lowers `messages` into the model's prompt: the template's text, one [`Piece::Markup`] with
    /// the model's image placeholder where each image stands, an [`Input`] for each image, and
    /// whether the prompt opens the model's reasoning.
    ///
    /// # Errors
    ///
    /// A conversation [`Conversation::read`] refuses, a checkpoint with no template or one that
    /// fails to render it, and tools whose schemas the model's tool-call parser cannot type
    /// values by.
    pub fn render(&self, messages: &Messages) -> Result<Prompt, Refusal> {
        let conversation = Conversation::read(messages)?;
        let renderer = self.renderer.as_ref().map_err(Refusal::new)?;
        let text = renderer.render(&conversation.render, conversation.mode)?;

        // A tag tool call's values are typed by their tool's schema, so a schema the parser
        // cannot compile is refused before the request computes anything.
        if let (Some(format), Some(tools)) =
            (self.formats.tool_calls, conversation.render.tools.as_deref())
        {
            output::tools::parser(format, tools)
                .map_err(|error| Refusal::of("tools", error.report()))?;
        }

        let inputs = match self.formats.images {
            Some(images) => conversation
                .images
                .into_iter()
                .map(|image| Input {
                    function: images.function.to_owned(),
                    mime: image.mime,
                    bytes: image.bytes,
                    placeholder: images.placeholder.to_owned(),
                    tokens: 0,
                    positions: 0,
                })
                .collect(),
            None => Vec::new(),
        };

        Ok(Prompt {
            reasoning: self.opens_reasoning(&text),
            pieces: vec![Piece::Markup(text)],
            inputs,
        })
    }

    /// Parses `completion` into the message it states, as JSON: its `content`,
    /// `reasoning_content` and `tool_calls`. A completion still generating holds back what a
    /// later token may still turn into a delimiter.
    ///
    /// # Errors
    ///
    /// Tools that are not a JSON array of function tools, and text that breaks the model's
    /// tool-call format.
    pub fn parse(&self, completion: &Completion) -> evoserve::Result<Vec<u8>> {
        parse(&self.formats, completion)
    }

    /// The tokens the model's formats delimit its reasoning and tool calls with
    /// ([`Formats::delimiters`]), which the base keeps in the completion it hands [`Self::parse`]
    /// where they are special tokens of the checkpoint's tokenizer.
    pub fn delimiters(&self) -> Vec<String> {
        self.formats.delimiters()
    }

    /// Whether `prompt` ends opening the model's reasoning: the last of its reasoning
    /// delimiters after its last special token opens a section. A delimiter before the last
    /// special token belongs to an earlier turn.
    fn opens_reasoning(&self, prompt: &str) -> bool {
        let Some(format) = self.formats.reasoning else {
            return false;
        };
        let start = self
            .specials
            .iter()
            .filter_map(|special| prompt.rfind(special.as_str()))
            .max()
            .unwrap_or(0);
        let tail = &prompt[start..];

        match (tail.rfind(format.open), tail.rfind(format.close)) {
            (Some(open), Some(close)) => open > close,
            (Some(_), None) => true,
            (None, _) => false,
        }
    }
}

/// `completion` parsed in `formats` into the message it states, as JSON: its `content`,
/// `reasoning_content` and `tool_calls`, as [`Chat::parse`] parses it; what a processor that
/// renders its prompts otherwise than through a template parses its completions with.
///
/// # Errors
///
/// As [`Chat::parse`].
pub fn parse(formats: &Formats, completion: &Completion) -> evoserve::Result<Vec<u8>> {
    let tools = completion
        .tools()
        .map(conversation::read_tools)
        .transpose()
        .map_err(|refusal| evoserve::Error::new(refusal.message))?
        .filter(|tools: &Vec<Tool>| !tools.is_empty() && formats.tool_calls.is_some());

    let events = if formats.reasoning.is_none() && tools.is_none() {
        vec![Event::Content(completion.text().to_owned())]
    } else {
        let options = Options {
            reasoning: formats.reasoning.is_some(),
            tools,
        };
        let failed = |error: output::Error| evoserve::Error::new(error.report());
        let mut parser = Parser::new(
            options,
            formats.reasoning,
            formats.tool_calls,
            completion.reasoning(),
        )
        .map_err(failed)?;
        let mut events = parser.push(completion.text()).map_err(failed)?;
        if completion.finished() {
            events.extend(parser.finish().map_err(failed)?);
        }
        events
    };

    // Control pieces left in the text are no text of the message.
    let pieces = formats.control_pieces();
    let events = events
        .into_iter()
        .map(|event| match event {
            Event::Content(text) => Event::Content(without(text, &pieces)),
            Event::Reasoning(text) => Event::Reasoning(without(text, &pieces)),
            other => other,
        })
        .collect();

    Ok(message(events).to_string().into_bytes())
}

/// `text` without any of `pieces`.
fn without(text: String, pieces: &[&str]) -> String {
    pieces
        .iter()
        .fold(text, |text, piece| text.replace(piece, ""))
}

/// The message `events` state, as OpenAI's chat completion message: its visible text, its
/// reasoning, and each tool call's function and arguments, `null` for text it has none of.
fn message(events: Vec<Event>) -> Value {
    let (mut reasoning, mut content) = (String::new(), String::new());
    let mut calls: Vec<(String, String)> = Vec::new();
    for event in events {
        match event {
            Event::Reasoning(text) => reasoning.push_str(&text),
            Event::Content(text) => content.push_str(&text),
            Event::ToolCall { name } => calls.push((name, String::new())),
            Event::Arguments(text) => {
                if let Some((_, arguments)) = calls.last_mut() {
                    arguments.push_str(&text);
                }
            }
        }
    }
    let text = |text: String| (!text.is_empty()).then_some(text);

    json!({
        "content": text(content),
        "reasoning_content": text(reasoning),
        "tool_calls": calls
            .into_iter()
            .map(|(name, arguments)| json!({"function": {"name": name, "arguments": arguments}}))
            .collect::<Vec<_>>(),
    })
}

/// The tokens `tokenizer_config.json` declares special: its added tokens marked special and the
/// lists of additional and extra special tokens.
#[derive(Debug, Default, Deserialize)]
#[serde(default)]
struct DeclaredTokens {
    added_tokens_decoder: serde_json::Map<String, Value>,
    additional_special_tokens: Vec<Value>,
    extra_special_tokens: Value,
}

impl DeclaredTokens {
    /// The text of each special token.
    fn specials(self) -> BTreeSet<String> {
        let content = |token: &Value| match token {
            Value::String(text) => Some(text.clone()),
            Value::Object(token) => token.get("content").and_then(Value::as_str).map(str::to_owned),
            _ => None,
        };
        let added = self.added_tokens_decoder.into_values().filter(|token| {
            token.get("special").and_then(Value::as_bool).unwrap_or(false)
        });
        let extra: Vec<Value> = match self.extra_special_tokens {
            Value::Array(tokens) => tokens,
            Value::Object(tokens) => tokens.into_values().collect(),
            _ => Vec::new(),
        };

        added
            .chain(self.additional_special_tokens)
            .chain(extra)
            .filter_map(|token| content(&token))
            .filter(|text| !text.is_empty())
            .collect()
    }
}
