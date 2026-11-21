//! The processor interface: a model's request processing, which lowers a conversation into the
//! model's prompt and parses what the model generates back into the message the API returns.
//!
//! A model package implements [`Processor`] beside its [`Model`](crate::model::Model) and
//! registers it at the architecture its checkpoints declare (`uniserve::register::processor`).
//! The base opens it once per checkpoint, over the checkpoint's files (its chat template, its
//! tokenizer's special tokens), and calls it for every chat request of the architecture:
//!
//! ```text
//! request body ──(protocol)──▶ Messages ──render──▶ Prompt { text, inputs, reasoning }
//!                                                     │ the base tokenizes `text` and decodes
//!                                                     │ each input's container (image, video,
//!                                                     ▼ audio) through its media backend
//!                                              the model's steps
//!                                                     │ the base detokenizes
//!                                                     ▼
//! message JSON ◀──parse── Completion { text, finished, reasoning, tools }
//! ```
//!
//! The base keeps everything common to every model: the protocol, tokenization and
//! detokenization, stop strings, sampling and the assembly of the response. What depends on the
//! model is the processor's: its prompt format, where content inputs stand in it, and the
//! formats its reasoning and tool calls are written in.

use std::any::Any;
use std::marker::PhantomData;

use serde::{Deserialize, Serialize};

use crate::checkpoint::Checkpoint;
use crate::interface::{self, Interface, output, unknown};
use crate::{Error, Result, abi};

/// A model's request processing, registered at the model's architecture.
///
/// `render` lowers each chat request; while the response streams, `parse` is called on the whole
/// text generated so far and the base sends what the message gained since the previous call. A
/// parse holds back what it cannot decide yet (the start of a delimiter) until a later call, or
/// the last one, whose completion is finished.
pub trait Processor: Sized + 'static {
    /// Opens the processor over the checkpoint's files.
    ///
    /// # Errors
    ///
    /// Files the processor cannot read as its model's.
    fn open(checkpoint: &Checkpoint) -> Result<Self>;

    /// Lowers a conversation into the model's prompt: its text, with a placeholder where each
    /// content input stands, the inputs, and the region the completion begins in.
    ///
    /// # Errors
    ///
    /// A conversation the model cannot be prompted with, naming the request's field at fault.
    fn render(&self, messages: &Messages) -> std::result::Result<Prompt, Refusal>;

    /// Parses the completion so far into the message the API returns, as JSON: an object of
    /// `content`, `reasoning_content` and `tool_calls` (each `{"function": {"name",
    /// "arguments"}}`), as OpenAI's chat completion message states them. Each call returns the
    /// previous call's message extended.
    ///
    /// # Errors
    ///
    /// Text that breaks the format the model writes in, such as a malformed tool call.
    fn parse(&self, completion: &Completion) -> Result<Vec<u8>>;
}

/// A conversation to render, as JSON: `messages` as the client sent them; `tools`, the tools
/// the model may call, absent when it may call none; `chat_template_kwargs`, the deployment's
/// template arguments with the request's over them; `reasoning_effort`; and
/// `add_generation_prompt` and `continue_final_message`, how the prompt ends after the
/// conversation, absent when the request states none.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Messages {
    json: Vec<u8>,
}

impl Messages {
    /// The conversation `json`.
    pub fn new(json: Vec<u8>) -> Self {
        Self { json }
    }

    /// The conversation as JSON.
    pub fn json(&self) -> &[u8] {
        &self.json
    }
}

/// A conversation lowered into the model's prompt.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Prompt {
    /// The text the base tokenizes, with each input's placeholder where the input stands.
    pub text: String,
    /// The content inputs, in the order their placeholders stand in [`Self::text`].
    pub inputs: Vec<Input>,
    /// Whether the completion begins inside the message's reasoning: the prompt ends opening
    /// it, as a template that lets the model think writes its reasoning's opening delimiter.
    pub reasoning: bool,
}

/// One content input of a prompt: its bytes as the client sent them, and the model function
/// that encodes it.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Input {
    /// The model function that computes the input's rows (`encode`).
    pub function: String,
    /// The media type of [`Self::bytes`] (`image/png`), as the client stated it.
    pub mime: String,
    /// The model-prepared input payload (raw container bytes or packed patch tensor bytes).
    pub bytes: Vec<u8>,
    /// The text of [`Prompt::text`] that stands where the input's rows stand: the next
    /// occurrence of it after the previous input's.
    pub placeholder: String,
    /// Context rows (positions) this input occupies in the prompt.
    #[serde(default)]
    pub tokens: u32,
    /// Logical rotary positions this input advances past its start.
    #[serde(default)]
    pub positions: u32,
}

/// Why a conversation cannot be rendered: what a client reads, and the request's field at fault
/// when one field is.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Refusal {
    /// The request field at fault, when one field is (`messages`, `tools`).
    pub param: Option<String>,
    /// What is wrong.
    pub message: String,
}

impl Refusal {
    /// A refusal naming no field.
    pub fn new(message: impl Into<String>) -> Self {
        Self {
            param: None,
            message: message.into(),
        }
    }

    /// A refusal of the field `param`.
    pub fn of(param: impl Into<String>, message: impl Into<String>) -> Self {
        Self {
            param: Some(param.into()),
            message: message.into(),
        }
    }
}

impl std::fmt::Display for Refusal {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(&self.message)
    }
}

/// What a model generated for one request so far, with what its prompt stated of it.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Completion {
    text: String,
    finished: bool,
    reasoning: bool,
    tools: Option<String>,
}

impl Completion {
    /// The completion `text`; `finished` once generation ended. `reasoning` is what the prompt's
    /// render stated ([`Prompt::reasoning`]), and `tools` the JSON array of the tools the model
    /// may call, as [`Messages`] stated them, `None` when it may call none.
    pub fn new(text: impl Into<String>, finished: bool, reasoning: bool) -> Self {
        Self {
            text: text.into(),
            finished,
            reasoning,
            tools: None,
        }
    }

    /// The completion of a request whose model may call `tools`, a JSON array.
    #[must_use]
    pub fn with_tools(mut self, tools: Option<String>) -> Self {
        self.tools = tools;
        self
    }

    /// The text generated so far.
    pub fn text(&self) -> &str {
        &self.text
    }

    /// Whether generation ended: nothing follows the text.
    pub fn finished(&self) -> bool {
        self.finished
    }

    /// Whether the completion begins inside the message's reasoning.
    pub fn reasoning(&self) -> bool {
        self.reasoning
    }

    /// The tools the model may call, as a JSON array; `None` when it may call none.
    pub fn tools(&self) -> Option<&str> {
        self.tools.as_deref()
    }
}

/// A processor as the base calls it: its type's functions without its type.
pub trait Processing {
    /// Opens the processor over a checkpoint.
    fn open(&self, checkpoint: &Checkpoint) -> Result<Box<dyn Any>>;

    /// `Processor::render` of the opened processor.
    fn render(
        &self,
        processor: &dyn Any,
        messages: &Messages,
    ) -> Result<std::result::Result<Prompt, Refusal>>;

    /// `Processor::parse` of the opened processor.
    fn parse(&self, processor: &dyn Any, completion: &Completion) -> Result<Vec<u8>>;
}

impl Interface for dyn Processing {
    const NAME: &'static str = "Processor";
    const METHODS: &'static [&'static str] = &["open", "render", "parse"];
    const ACCESS: &'static [interface::Access] = &[
        interface::Access::Read,
        interface::Access::Read,
        interface::Access::Read,
    ];

    fn dispatch(processing: &mut Self, method: u32, input: &[u8]) -> Result<Vec<u8>> {
        match method {
            // open(checkpoint) -> the opened processor, which lives as long as the instance.
            0 => {
                let checkpoint: u32 = abi::decode(input)?;
                let processor = processing.open(&Checkpoint::from_handle(checkpoint))?;

                output(&(Box::into_raw(Box::new(processor)) as usize as u64))
            }

            // render(processor, messages) -> the prompt, or why the conversation is refused.
            1 => {
                let (processor, messages): (u64, Messages) = abi::decode(input)?;

                output(&processing.render(opened(processor), &messages)?)
            }

            // parse(processor, completion) -> the message as JSON.
            2 => {
                let (processor, completion): (u64, Completion) = abi::decode(input)?;

                output(&processing.parse(opened(processor), &completion)?)
            }

            other => Err(unknown(Self::NAME, other)),
        }
    }
}

/// The processor `open` made, by the handle it returned.
fn opened(processor: u64) -> &'static dyn Any {
    // SAFETY: the base passes back a handle `open` returned, a leaked `Box<Box<dyn Any>>` that
    // lives as long as the instance.
    unsafe { &**(processor as usize as *const Box<dyn Any>) }
}

/// The [`Processing`] of the processor type `P`.
#[cfg_attr(uniserve_slice = "device", allow(dead_code))]
pub(crate) struct Typed<P>(PhantomData<P>);

#[cfg_attr(uniserve_slice = "device", allow(dead_code))]
impl<P> Typed<P> {
    pub(crate) const fn new() -> Self {
        Self(PhantomData)
    }
}

#[cfg_attr(uniserve_slice = "device", allow(dead_code))]
impl<P: Processor> Typed<P> {
    fn processor(processor: &dyn Any) -> Result<&P> {
        processor
            .downcast_ref::<P>()
            .ok_or_else(|| Error::new("the processor was opened by another architecture"))
    }
}

impl<P: Processor> Processing for Typed<P> {
    fn open(&self, checkpoint: &Checkpoint) -> Result<Box<dyn Any>> {
        Ok(Box::new(P::open(checkpoint)?))
    }

    fn render(
        &self,
        processor: &dyn Any,
        messages: &Messages,
    ) -> Result<std::result::Result<Prompt, Refusal>> {
        Ok(Self::processor(processor)?.render(messages))
    }

    fn parse(&self, processor: &dyn Any, completion: &Completion) -> Result<Vec<u8>> {
        Self::processor(processor)?.parse(completion)
    }
}
