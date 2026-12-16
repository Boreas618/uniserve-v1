//! The processor interface: a model's request processing, which lowers a conversation into the
//! model's prompt and parses what the model generates back into the message the API returns.
//!
//! A model package implements [`Processor`] beside its [`Model`](crate::model::Model) and
//! registers them together at the architecture its checkpoints declare
//! (`hlse::register::model::with_processor`).
//! The base opens it once per checkpoint, over the checkpoint's files (its chat template, its
//! tokenizer's special tokens), and calls it for every chat request of the architecture:
//!
//! ```text
//! request body ──(protocol)──▶ Messages ──render──▶ Prompt { pieces, inputs, reasoning }
//!                                                     │ the base tokenizes each piece, keys
//!                                                     │ each input by its bytes, and before the
//!                                                     │ input's function runs decodes its
//!                                                     │ container (an image's frame) through
//!                                                     ▼ its media backend
//!                                              the model's steps: `input.function` over the
//!                                                     │ decoded frame, then the prompt
//!                                                     │ the base detokenizes
//!                                                     ▼
//! message JSON ◀──parse── Completion { text, finished, reasoning, tools }
//! ```
//!
//! The completion's text keeps the special tokens the processor parses as delimiters
//! ([`Processor::delimiters`]), such as Ergo's control pieces, whether or not the request skips
//! special tokens; every other special token is decoded as the request asks.
//!
//! A media model's processor lowers a media generation request ([`Processor::process`]): the base
//! parses the client's request into a [`Video`], its references' containers fetched, and the
//! processor probes them, resolves what the request generates and how each reference conditions
//! it, tokenizes the prompt its text encoder reads through the checkpoint's vocabulary
//! (`base::vocabulary_encode`), and returns the request's record ([`Media`]), which the model
//! reads in `next` and in every function (`Request::media`). It also states the container of
//! what its decoders generate ([`Processor::mux`]): once a request's last decode ran, the base
//! hands it the frames and the soundtrack its decoders packed and writes the container it returns
//! as the request's media.
//!
//! The base keeps everything common to every model: the protocol, tokenization and
//! detokenization, stop strings, sampling, the decoding of media containers and the assembly of
//! the response. What depends on the model is the processor's: its prompt format, where content
//! inputs stand in it, how many context rows each takes, and the formats its reasoning and tool
//! calls are written in. What the model computes of an input's pixels (resizing, normalizing,
//! patching) belongs to its `encode` function, on the device.

use serde::{Deserialize, Serialize};

use crate::checkpoint::Checkpoint;
use crate::interface::{self, Interface, output, unknown};
use crate::request::Media;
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

    /// Lowers a conversation into the model's prompt: its pieces, with a placeholder where each
    /// content input stands, the inputs, and the region the completion begins in.
    ///
    /// # Errors
    ///
    /// A conversation the model cannot be prompted with, naming the request's field at fault.
    fn render(&self, messages: &Messages) -> std::result::Result<Prompt, RenderError>;

    /// Parses the completion so far into the message the API returns, as JSON: an object of
    /// `content`, `reasoning_content` and `tool_calls` (each `{"function": {"name",
    /// "arguments"}}`), as OpenAI's chat completion message states them. Each call returns the
    /// previous call's message extended.
    ///
    /// # Errors
    ///
    /// Text that breaks the format the model writes in, such as a malformed tool call.
    fn parse(&self, completion: &Completion) -> Result<Vec<u8>>;

    /// The tokens of the model's vocabulary that delimit what [`Processor::parse`] reads: the
    /// texts its reasoning and tool-call delimiters are written with.
    ///
    /// The base decodes the completion it hands `parse` keeping each of these that is a special
    /// token of the checkpoint's tokenizer, also when the request skips special tokens
    /// (`skip_special_tokens`), and dropping every other special token as the request asks; the
    /// parse consumes the delimiters, so the message never states them. A token that is no
    /// special token of the tokenizer decodes as text whatever the request asks, and a text that
    /// is not one token of the vocabulary is no delimiter the base can keep. The base asks once
    /// per opened processor generation. The default declares none, for a model whose parse reads
    /// no special token.
    fn delimiters(&self) -> Vec<String> {
        Vec::new()
    }

    /// Reasoning and tool-call format metadata for constrained decoding compilation.
    ///
    /// The base asks once per opened processor generation. The default returns `None`, for
    /// processors that declare no structured output formats.
    fn formats(&self) -> Option<MessageFormats> {
        None
    }

    /// How the base writes what a media model's decoders generated for one request into its
    /// container ([`Muxing`]): the container's media type and the rates its frames and soundtrack
    /// ([`Decoded`]) are encoded at. The base encodes and multiplexes them itself, so a
    /// request's frames, which may exceed a package's memory, never pass through the processor.
    ///
    /// # Errors
    ///
    /// A model that generates no media (the default), or media its decoders do not produce.
    fn mux(&self, decoded: &Decoded) -> Result<Muxing> {
        let _ = decoded;
        Err(Error::new("the model generates no media"))
    }

    /// Lowers a media generation request into its record: what it generates, the prompt the
    /// model's text encoder reads, each reference's role and how the base decodes it, and the
    /// capacities the deployment `served` computes it in. The references' containers stay the
    /// client's; the processor reads their facts through the base's media object
    /// (`hlse::media::probe`) and tokenizes through the checkpoint's vocabulary.
    ///
    /// # Errors
    ///
    /// A request the model or the deployment does not serve, naming the request's field at
    /// fault; the default refuses every request, for a model that generates no media.
    fn process(
        &self,
        video: &Video,
        served: &ProcessorLimits,
    ) -> std::result::Result<Media, RenderError> {
        let _ = (video, served);
        Err(RenderError::new("the model generates no media"))
    }

    /// What the model generates for the deployment `served`, as JSON: its tasks, sizes,
    /// lengths and schedule, which the base states to the deployment's handlers as the video
    /// model's capabilities (`hlse::handler`'s capabilities, `video.model`).
    ///
    /// # Errors
    ///
    /// A deployment the model does not serve; the default states none, for a model that
    /// generates no media.
    fn capabilities(&self, served: &ProcessorLimits) -> Result<Vec<u8>> {
        let _ = served;
        Err(Error::new("the model generates no media"))
    }

    /// The dummy requests (vLLM's profiling inputs, `get_dummy_processor_inputs`): the records of
    /// the requests the deployment `served` admits that the base's profile run computes the model's
    /// functions over, on the meta device, to measure the memory a request's calls and buffers take
    /// and the kernels they launch: the largest, one of each kind of conditioning it serves at each
    /// of its sizes, and the same requests at every shorter length the model admits, since a length
    /// sets extents a kernel may be compiled for. A kernel no record launched is not compiled, and
    /// a request that needs it fails, so the records span every extent a request can take. Each
    /// record is as [`Processor::process`] lowers a request, its media's facts the largest the
    /// deployment admits at its length; no medium is read. The profile computes every call of a
    /// record's plan once per size and kind, and each function once in another prompt capacity or
    /// at another length.
    ///
    /// # Errors
    ///
    /// A deployment the model does not serve; the default states none, for a model that
    /// generates no media.
    fn dummy_requests(&self, served: &ProcessorLimits) -> Result<Vec<Media>> {
        let _ = served;
        Err(Error::new("the model generates no media"))
    }
}

/// A media generation request as the base parsed it from the client's body (OpenAI's video
/// request: JSON, or a `multipart/form-data` form), its references' containers fetched.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Video {
    pub prompt: String,
    pub negative_prompt: Option<String>,
    /// The size the client names, `(width, height)` in pixels.
    pub size: Option<(u32, u32)>,
    /// The length the client names, in seconds or in frames; at most one of them.
    pub seconds: Option<f64>,
    pub num_frames: Option<u32>,
    pub fps: Option<u32>,
    /// The seed: the client's, or one the base drew for a request that names none.
    pub seed: u64,
    pub num_inference_steps: Option<u32>,
    pub guidance_scale: Option<f64>,
    /// The reference media, in request order.
    pub references: Vec<Reference>,
    /// `extra_params`, a JSON object; empty when the client sent none.
    pub extra_params: Vec<u8>,
}

/// One reference medium of a [`Video`] request.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Reference {
    pub kind: ReferenceKind,
    /// The container as the client sent it.
    pub bytes: Vec<u8>,
    /// The generated frame the reference anchors (`0` the first, `-1` the last); `None` for a
    /// reference of the whole generation.
    pub frame_index: Option<i64>,
    /// Where a video or audio reference starts, in seconds.
    pub start_time_seconds: Option<f64>,
}

/// The kind of a reference medium, as the client names it (`type`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ReferenceKind {
    Image,
    Video,
    Audio,
}

/// What the deployment serves media requests in, from its options (`video_config`): the sizes
/// it prepared (the first is a request's that names none; empty where it states none, and the
/// model's default sizes apply), its longest output, the prompt capacities it captured, and the
/// most condition rows a request may take; `None` where the deployment states nothing and the
/// model's own bound applies. `blocks` names the blocks its
/// worker groups place: a model serves the requests of the networks these blocks compute, which
/// may be fewer than its checkpoint presents. `options` are the options the deployment states
/// for the processor (`mm_processor_kwargs`), a JSON object, empty when it states none, as a
/// request's `extra_params` are; a processor refuses one it does not take.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct ProcessorLimits {
    pub sizes: Vec<(u32, u32)>,
    pub max_seconds: Option<f64>,
    pub text_capacities: Vec<u32>,
    pub max_condition_rows: Option<u32>,
    pub blocks: Vec<String>,
    pub options: Vec<u8>,
}

/// What a media model's decoders generated for one request, in the formats the base encodes
/// (`hlse::primitives::RgbBytes`, `PcmInterleave`): its frames' extents and its
/// soundtrack's samples. The base holds the frames and samples themselves.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Decoded {
    /// The frames' width and height, in pixels.
    pub width: u32,
    pub height: u32,
    /// The frames, `[frames, height, width, 3]` 8-bit RGB, in timeline order.
    pub frames: u32,
    /// The soundtrack's samples of each of its two channels (interleaved stereo 16-bit PCM);
    /// zero for a model that generates none.
    pub samples: u32,
}

/// How the base writes a request's decoded media into its container ([`Processor::mux`]).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Muxing {
    /// The container's media type: `video/mp4`, H.264 video and AAC audio, the base's one
    /// container.
    pub content_type: String,
    /// The frames per second the frames are encoded at.
    pub frame_rate: u32,
    /// The samples per second of each channel the soundtrack is encoded at.
    pub sample_rate: u32,
}

pub use crate::boundary::{ChatOptions, ContentFormat, Messages, ReasoningParser};

/// How a chat model delimits its reasoning and tool calls, exported by [`Processor::render`] so
/// the base can compile reasoning-aware and tool-choice grammars without model-specific logic.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct MessageFormats {
    /// Opening and closing reasoning delimiters (e.g. `("<think>", "</think>")`).
    pub reasoning: Option<(String, String)>,
    /// Canonical tool-call format name (`"json"`, `"xml"`, `"control_json"`, `"dsml"`).
    pub tool_calls: Option<String>,
}

/// A conversation lowered into the model's prompt.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Prompt {
    /// The prompt in order, as pieces the base tokenizes each on its own and joins: no token
    /// spans two pieces. A processor that renders a template states its text as one
    /// [`PromptItem::Markup`]; one whose protocol frames ordinary text with special tokens states each
    /// text and each token as a piece of its own, so a text a client wrote never becomes a
    /// special token.
    pub pieces: Vec<PromptItem>,
    /// The content inputs, in the order their placeholders stand in [`Self::pieces`].
    pub inputs: Vec<Input>,
    /// Whether the completion begins inside the message's reasoning: the prompt ends opening
    /// it, as a template that lets the model think writes its reasoning's opening delimiter.
    pub reasoning: bool,
}

/// One piece of a [`Prompt`], which the base tokenizes with the checkpoint's tokenizer.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum PromptItem {
    /// Text as a chat template renders it: the text of each special token of the tokenizer in it
    /// is that token, and each input's placeholder in it stands where the input stands.
    Markup(String),
    /// Ordinary text, tokenized without matching special tokens: the text of a special token in
    /// it is text, as any other, and no input's placeholder stands in it.
    Text(String),
    /// One special token of the tokenizer, named by its text, which the base appends by its
    /// identifier. A prompt naming a text that is no special token of the tokenizer is refused.
    Special(String),
}

/// One content input of a prompt: its bytes as the client sent them, and the model function
/// that encodes it.
///
/// The base keys the input's rows by [`Self::bytes`] (with the request's cache partition), so
/// two requests that send the same image share one encoding. Before [`Self::function`] runs, the
/// base decodes the container through its media backend and lends the model the decoded frame,
/// a host tensor `[height, width, 3]` of 8-bit RGB at the size `hlse::media::probe` states;
/// the function writes the input's [`Self::tokens`] rows into the model's context keyed by
/// content.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Input {
    /// The model function that computes the input's rows (`encode`).
    pub function: String,
    /// The media type of [`Self::bytes`] (`image/png`), as the client stated it.
    pub mime: String,
    /// The container as the client sent it (a PNG, JPEG or WebP image).
    pub bytes: Vec<u8>,
    /// The text of a [`PromptItem::Markup`] of the prompt that stands where the input's rows stand:
    /// the next occurrence of it after the previous input's.
    pub placeholder: String,
    /// The context rows the input takes in the prompt, one cache position each: what the
    /// model's function writes of it, sized by the processor from the probed dimensions.
    #[serde(default)]
    pub tokens: u32,
    /// The rotary positions the text after the input skips past the input's start, as the
    /// model places it: a fact of the model the base applies to the prompt's positions (for
    /// Qwen3-VL, the larger merged side of the image's patch grid, not its row count).
    #[serde(default)]
    pub positions: u32,
}

/// Why a conversation cannot be rendered: what a client reads, and the request's field at fault
/// when one field is.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RenderError {
    /// The request field at fault, when one field is (`messages`, `tools`).
    pub param: Option<String>,
    /// What is wrong.
    pub message: String,
}

impl RenderError {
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

impl std::fmt::Display for RenderError {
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
    /// Opaque incremental parser state carried across streaming steps so `Processor::parse`
    /// processes only the newly decoded delta in O(1) instead of re-parsing the full prefix.
    #[serde(default)]
    state: Option<Vec<u8>>,
    /// Whether `text` is an incremental delta (`true`) rather than the complete text from byte 0.
    #[serde(default)]
    delta: bool,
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
            state: None,
            delta: false,
        }
    }

    /// The completion of a request whose model may call `tools`, a JSON array.
    #[must_use]
    pub fn with_tools(mut self, tools: Option<String>) -> Self {
        self.tools = tools;
        self
    }

    /// Marks this completion as an incremental delta carrying opaque parser `state` from the
    /// previous step (`None` on the first streamed step).
    #[must_use]
    pub fn with_incremental(mut self, state: Option<Vec<u8>>) -> Self {
        self.state = state;
        self.delta = true;
        self
    }

    /// The text generated so far, or the incremental delta when [`Self::is_delta`] is true.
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

    /// Opaque incremental parser state from the previous step, if any.
    pub fn state(&self) -> Option<&[u8]> {
        self.state.as_deref()
    }

    /// Whether [`Self::text`] is a single-step incremental delta rather than full accumulated text.
    pub fn is_delta(&self) -> bool {
        self.delta
    }
}

/// A processor as the base calls it: its type's functions without its type.
pub trait Processing {
    /// Opens the processor over a checkpoint and returns its opaque handle.
    fn open(&mut self, checkpoint: &Checkpoint) -> Result<u64>;

    /// `Processor::render` of the opened processor.
    fn render(
        &self,
        processor: u64,
        messages: &Messages,
    ) -> Result<std::result::Result<Prompt, RenderError>>;

    /// `Processor::parse` of the opened processor.
    fn parse(&self, processor: u64, completion: &Completion) -> Result<Vec<u8>>;

    /// `Processor::delimiters` of the opened processor.
    fn delimiters(&self, processor: u64) -> Result<Vec<String>>;

    /// `Processor::formats` of the opened processor.
    fn formats(&self, processor: u64) -> Result<Option<MessageFormats>>;

    /// `Processor::mux` of the opened processor.
    fn mux(&self, processor: u64, decoded: &Decoded) -> Result<Muxing>;

    /// `Processor::process` of the opened processor.
    fn process(
        &self,
        processor: u64,
        video: &Video,
        served: &ProcessorLimits,
    ) -> Result<std::result::Result<Media, RenderError>>;

    /// `Processor::capabilities` of the opened processor.
    fn capabilities(&self, processor: u64, served: &ProcessorLimits) -> Result<Vec<u8>>;

    /// `Processor::dummy_requests` of the opened processor.
    fn dummy_requests(&self, processor: u64, served: &ProcessorLimits) -> Result<Vec<Media>>;
}

crate::interface::define_interface_methods! {
    /// Wire interface name and compile-time method ordinals for [`Processor`] (`dyn Processing`).
    pub mod methods {
        name = "Processor";
        OPEN => "open" (Access::Read),
        RENDER => "render" (Access::Read),
        PARSE => "parse" (Access::Read),
        MUX => "mux" (Access::Read),
        PROCESS => "process" (Access::Read),
        CAPABILITIES => "capabilities" (Access::Read),
        DUMMY_REQUESTS => "dummy_requests" (Access::Read),
        DELIMITERS => "delimiters" (Access::Read),
        FORMATS => "formats" (Access::Read),
    }
}

impl Interface for dyn Processing {
    const NAME: &'static str = methods::NAME;
    const METHODS: &'static [&'static str] = methods::METHODS;
    const ACCESS: &'static [interface::Access] = methods::ACCESS;

    fn dispatch(processing: &mut Self, method: u32, input: &[u8]) -> Result<Vec<u8>> {
        match method {
            // open(checkpoint) -> the opened processor handle, owned by the implementation.
            methods::OPEN => {
                let checkpoint: u32 = abi::decode(input)?;
                let handle = processing.open(&Checkpoint::from_handle(checkpoint))?;

                output(&handle)
            }

            // render(processor, messages) -> the prompt, or why the conversation is refused.
            methods::RENDER => {
                let (processor, messages): (u64, Messages) = abi::decode(input)?;

                output(&processing.render(processor, &messages)?)
            }

            // parse(processor, completion) -> the message as JSON.
            methods::PARSE => {
                let (processor, completion): (u64, Completion) = abi::decode(input)?;

                output(&processing.parse(processor, &completion)?)
            }

            // mux(processor, decoded) -> how the base writes the container.
            methods::MUX => {
                let (processor, decoded): (u64, Decoded) = abi::decode(input)?;

                output(&processing.mux(processor, &decoded)?)
            }

            // process(processor, (video, served)) -> the media record, or why it is refused.
            methods::PROCESS => {
                let (processor, (video, served)): (u64, (Video, ProcessorLimits)) =
                    abi::decode(input)?;

                output(&processing.process(processor, &video, &served)?)
            }

            // capabilities(processor, served) -> what the model generates, as JSON.
            methods::CAPABILITIES => {
                let (processor, served): (u64, ProcessorLimits) = abi::decode(input)?;

                output(&processing.capabilities(processor, &served)?)
            }

            // dummy_requests(processor, served) -> the records of the largest requests.
            methods::DUMMY_REQUESTS => {
                let (processor, served): (u64, ProcessorLimits) = abi::decode(input)?;

                output(&processing.dummy_requests(processor, &served)?)
            }

            // delimiters(processor) -> the delimiter tokens `parse` reads. A module built before
            // the method answers this ordinal with `unknown`, which the base reads as none.
            methods::DELIMITERS => {
                let (processor, ()): (u64, ()) = abi::decode(input)?;

                output(&processing.delimiters(processor)?)
            }

            // formats(processor) -> reasoning and tool-call format metadata for constrained decoding.
            methods::FORMATS => {
                let (processor, ()): (u64, ()) = abi::decode(input)?;

                output(&processing.formats(processor)?)
            }

            other => Err(unknown(Self::NAME, other)),
        }
    }
}

/// The [`Processing`] of the processor type `P`, owning its opened processor instances by opaque
/// handle so handles never expose raw pointers across the guest boundary.
#[cfg_attr(hlse_slice = "device", allow(dead_code))]
pub(crate) struct ErasedProcessor<P> {
    processors: Vec<(u64, P)>,
}

#[cfg_attr(hlse_slice = "device", allow(dead_code))]
impl<P> ErasedProcessor<P> {
    pub(crate) const fn new() -> Self {
        Self {
            processors: Vec::new(),
        }
    }
}

#[cfg_attr(hlse_slice = "device", allow(dead_code))]
impl<P: Processor> ErasedProcessor<P> {
    fn processor(&self, handle: u64) -> Result<&P> {
        self.processors
            .iter()
            .find_map(|(id, processor)| (*id == handle).then_some(processor))
            .ok_or_else(|| Error::new("the processor was opened by another architecture"))
    }
}

impl<P: Processor> Processing for ErasedProcessor<P> {
    fn open(&mut self, checkpoint: &Checkpoint) -> Result<u64> {
        let processor = P::open(checkpoint)?;
        let handle = crate::register::next_guest_handle();
        self.processors.push((handle, processor));
        Ok(handle)
    }

    fn render(
        &self,
        processor: u64,
        messages: &Messages,
    ) -> Result<std::result::Result<Prompt, RenderError>> {
        Ok(self.processor(processor)?.render(messages))
    }

    fn parse(&self, processor: u64, completion: &Completion) -> Result<Vec<u8>> {
        self.processor(processor)?.parse(completion)
    }

    fn delimiters(&self, processor: u64) -> Result<Vec<String>> {
        Ok(self.processor(processor)?.delimiters())
    }

    fn formats(&self, processor: u64) -> Result<Option<MessageFormats>> {
        Ok(self.processor(processor)?.formats())
    }

    fn mux(&self, processor: u64, decoded: &Decoded) -> Result<Muxing> {
        self.processor(processor)?.mux(decoded)
    }

    fn process(
        &self,
        processor: u64,
        video: &Video,
        served: &ProcessorLimits,
    ) -> Result<std::result::Result<Media, RenderError>> {
        Ok(self.processor(processor)?.process(video, served))
    }

    fn capabilities(&self, processor: u64, served: &ProcessorLimits) -> Result<Vec<u8>> {
        self.processor(processor)?.capabilities(served)
    }

    fn dummy_requests(&self, processor: u64, served: &ProcessorLimits) -> Result<Vec<Media>> {
        self.processor(processor)?.dummy_requests(served)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A processor whose prompt stands one image where its placeholder stands: the image is the
    /// bytes of the conversation it was given, as a processor states the bytes a client sent.
    struct Placed;

    impl Processor for Placed {
        fn open(_checkpoint: &Checkpoint) -> Result<Self> {
            Ok(Self)
        }

        fn render(&self, messages: &Messages) -> std::result::Result<Prompt, RenderError> {
            if messages.json().is_empty() {
                return Err(RenderError::of("messages", "no conversation"));
            }
            Ok(Prompt {
                pieces: vec![
                    PromptItem::Markup("<image>What is it?".to_owned()),
                    PromptItem::Text("<image>".to_owned()),
                    PromptItem::Special("<end>".to_owned()),
                ],
                inputs: vec![Input {
                    function: "encode".to_owned(),
                    mime: "image/png".to_owned(),
                    bytes: messages.json().to_vec(),
                    placeholder: "<image>".to_owned(),
                    tokens: 294,
                    positions: 21,
                }],
                reasoning: false,
            })
        }

        fn parse(&self, _completion: &Completion) -> Result<Vec<u8>> {
            Ok(b"{}".to_vec())
        }
    }

    /// What the base reads back of `render` over `messages`, through the interface's dispatch.
    fn rendered(messages: &[u8]) -> std::result::Result<Prompt, RenderError> {
        let mut typed = ErasedProcessor::<Placed>::new();
        let processing: &mut dyn Processing = &mut typed;
        let checkpoint = abi::encode(&0_u32).unwrap();
        let opened =
            <dyn Processing as Interface>::dispatch(processing, methods::OPEN, &checkpoint)
                .unwrap();
        let handle = abi::decode::<std::result::Result<u64, String>>(&opened)
            .unwrap()
            .unwrap();

        let input = abi::encode(&(handle, Messages::new(messages.to_vec()))).unwrap();
        let reply =
            <dyn Processing as Interface>::dispatch(processing, methods::RENDER, &input).unwrap();
        abi::decode::<std::result::Result<std::result::Result<Prompt, RenderError>, String>>(&reply)
            .unwrap()
            .unwrap()
    }

    /// The base receives the prompt's pieces and each content input as the processor stated
    /// them: each piece of its kind, and the container's bytes as the client sent them, the rows
    /// it takes and the positions the text after it skips; and a refusal names the field at
    /// fault.
    #[test]
    fn a_rendered_prompt_reaches_the_base_as_the_processor_states_it() {
        let png = b"\x89PNG\r\n\x1a\n";
        let prompt = rendered(png).expect("a prompt");
        assert_eq!(
            prompt.pieces,
            [
                PromptItem::Markup("<image>What is it?".to_owned()),
                PromptItem::Text("<image>".to_owned()),
                PromptItem::Special("<end>".to_owned()),
            ]
        );
        let [input] = &prompt.inputs[..] else {
            panic!("one input, not {:?}", prompt.inputs);
        };
        let named = (
            input.function.as_str(),
            input.mime.as_str(),
            input.placeholder.as_str(),
        );
        assert_eq!(named, ("encode", "image/png", "<image>"));
        let sized = (input.bytes.as_slice(), input.tokens, input.positions);
        assert_eq!(sized, (&png[..], 294, 21));

        let refusal = rendered(b"").unwrap_err();
        assert_eq!(refusal.param.as_deref(), Some("messages"));
    }

    /// A processor that states the deployment's processor options as its capabilities.
    struct Optioned;

    impl Processor for Optioned {
        fn open(_checkpoint: &Checkpoint) -> Result<Self> {
            Ok(Self)
        }

        fn render(&self, _messages: &Messages) -> std::result::Result<Prompt, RenderError> {
            Err(RenderError::new("no conversation"))
        }

        fn parse(&self, _completion: &Completion) -> Result<Vec<u8>> {
            Ok(b"{}".to_vec())
        }

        fn capabilities(&self, served: &ProcessorLimits) -> Result<Vec<u8>> {
            Ok(served.options.clone())
        }
    }

    /// The deployment's processor options reach the processor through the interface's
    /// dispatch as the deployment states them, nested values included.
    #[test]
    fn a_deployment_s_processor_options_reach_the_processor() {
        let mut typed = ErasedProcessor::<Optioned>::new();
        let processing: &mut dyn Processing = &mut typed;
        let checkpoint = abi::encode(&0_u32).unwrap();
        let opened =
            <dyn Processing as Interface>::dispatch(processing, methods::OPEN, &checkpoint)
                .unwrap();
        let handle = abi::decode::<std::result::Result<u64, String>>(&opened)
            .unwrap()
            .unwrap();

        let options = br#"{"enlarge_references":true,"sizes":{"short_edge":1024}}"#.to_vec();
        let served = ProcessorLimits {
            sizes: vec![(1344, 768)],
            options: options.clone(),
            ..ProcessorLimits::default()
        };
        let input = abi::encode(&(handle, served)).unwrap();
        let reply =
            <dyn Processing as Interface>::dispatch(processing, methods::CAPABILITIES, &input)
                .unwrap();
        let stated = abi::decode::<std::result::Result<Vec<u8>, String>>(&reply)
            .unwrap()
            .unwrap();
        assert_eq!(stated, options);
    }

    /// A handle opened by one processor architecture (or fabricated) is refused cleanly by
    /// another architecture without dereferencing raw addresses.
    #[test]
    fn handle_from_another_architecture_is_refused_safely() {
        let mut placed = ErasedProcessor::<Placed>::new();
        let mut optioned = ErasedProcessor::<Optioned>::new();
        let checkpoint = abi::encode(&0_u32).unwrap();
        let opened = <dyn Processing as Interface>::dispatch(
            &mut placed as &mut dyn Processing,
            methods::OPEN,
            &checkpoint,
        )
        .unwrap();
        let handle = abi::decode::<std::result::Result<u64, String>>(&opened)
            .unwrap()
            .unwrap();
        assert_ne!(handle, 0);

        let wrong_arch = abi::encode(&(handle, ProcessorLimits::default())).unwrap();
        let err = <dyn Processing as Interface>::dispatch(
            &mut optioned as &mut dyn Processing,
            methods::CAPABILITIES,
            &wrong_arch,
        )
        .expect_err("another architecture refuses the handle");
        assert!(
            err.to_string()
                .contains("the processor was opened by another architecture"),
            "unexpected error: {err}"
        );

        let fabricated = abi::encode(&(u64::MAX, ProcessorLimits::default())).unwrap();
        let err = <dyn Processing as Interface>::dispatch(
            &mut optioned as &mut dyn Processing,
            methods::CAPABILITIES,
            &fabricated,
        )
        .expect_err("fabricated handle is refused");
        assert!(
            err.to_string()
                .contains("the processor was opened by another architecture"),
            "unexpected error: {err}"
        );
    }

    /// The deployment's chat options reach a processor as the engine states them, template
    /// arguments of every JSON shape among them.
    #[test]
    fn chat_options_cross_the_boundary_whole() {
        let options = ChatOptions {
            template: Some("{{ pad }}".to_owned()),
            template_kwargs: serde_json::json!({
                "pad": 2,
                "enable_thinking": false,
                "names": ["a", "b"],
                "nested": {"ratio": 0.5, "none": null},
            })
            .as_object()
            .cloned()
            .unwrap(),
            content_format: Some(ContentFormat::OpenAi),
            reasoning_parser: ReasoningParser::None,
        };

        let encoded = abi::encode(&options).unwrap();
        assert_eq!(abi::decode::<ChatOptions>(&encoded).unwrap(), options);
    }
}
