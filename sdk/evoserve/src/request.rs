//! A request, as packages see it: a read-only view of the record the base holds.

use std::borrow::Cow;
use std::sync::OnceLock;

use serde::{Deserialize, Serialize};

use crate::base::{self, RequestField};
use crate::processor::Messages;
use crate::time::Instant;

/// A group: one data-parallel copy of the model's ranks.
pub type GroupId = usize;

/// What a handler asks of the base for an HTTP request: a new request to compute, or an
/// operation on the record of a background request.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum Action {
    /// A generation of text: prompts, and how their choices are sampled ([`Generate`]).
    Generate(Box<Generate>),
    /// A video request, of its media type.
    Video { content_type: String, body: Vec<u8> },
    /// The record of a background request.
    Retrieve(String),
    /// The records of every background request.
    List,
    /// A background request cancelled and its record removed.
    Cancel(String),
    /// A background request's media.
    Content(String),
    /// A direct wire-byte reply computed by the handler without scheduling model execution
    /// (e.g. `/health`, `/v1/models`, `/metrics`, `/admin/query`, or a protocol refusal).
    Reply(Vec<u8>),
    /// A subscription to the events the observation store appends (a publish-subscribe
    /// subscription): the base writes `head`, the response's head, at once, then reads the
    /// events appended after the event `after` (`0` for the oldest the store keeps), of the
    /// kinds `kinds` (every kind when empty), in batches as they are appended, and calls the
    /// handler's `respond` once for each batch, which it reads through
    /// [`base::observation_events`]. The base writes each response's bytes, and the
    /// subscription lasts until the client closes its connection or a response finishes.
    Subscribe {
        head: Vec<u8>,
        after: u64,
        kinds: Vec<String>,
    },
}

/// What a request runs next (`Model::next`): a function of the model and the most positions it
/// may commit. How many of them a step computes is the schedule's decision; the base reserves
/// cache for the bound before it issues the step and gives back what the step did not commit
/// when its results arrive.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Forward {
    function: Cow<'static, str>,
    positions: u32,
    /// The unit of a media request's work the call computes ([`Forward::with_unit`]).
    unit: Option<u32>,
}

impl Forward {
    /// At most `positions` positions of the model's function `function`.
    pub fn new(function: &'static str, positions: u32) -> Self {
        Self {
            function: Cow::Borrowed(function),
            positions,
            unit: None,
        }
    }

    /// At most `positions` positions of the function named `function`, a name the base read.
    pub fn named(function: String, positions: u32) -> Self {
        Self {
            function: Cow::Owned(function),
            positions,
            unit: None,
        }
    }

    /// The same call, stated as a call of `unit`: one of the independent units of a media
    /// request's work that a block of units computes (`crate::model::Partition::Units`, such as
    /// a video's temporal units, numbered from its first clip).
    ///
    /// A block whose deployment states a distribution deals a request's units over its ranks, and
    /// a call of a unit runs on the rank its unit is dealt to; a call of the block that states no
    /// unit (a join of the units, such as a clip's splice onto the timeline) runs on the block's
    /// first rank. A unit's calls read only the request's contexts and what the unit's own calls
    /// write, so the base may compute them as early as the first call of the round of units the
    /// unit is dealt in, beside the other ranks' units of that round; what a join reads of a
    /// unit reaches the join's rank through the buffer's flow (`crate::model::Workspace::flows`).
    #[must_use]
    pub fn with_unit(mut self, unit: u32) -> Self {
        self.unit = Some(unit);
        self
    }

    /// The unit of a media request's work the call computes, `None` for a call of no unit
    /// ([`Forward::with_unit`]).
    pub fn unit(&self) -> Option<u32> {
        self.unit
    }

    /// The function the request runs.
    pub fn function(&self) -> &str {
        &self.function
    }

    /// The most positions it may commit.
    pub fn positions(&self) -> u32 {
        self.positions
    }
}

// NAME-PENDING: `Generate`, `Prompt`, `SamplingParams`, `TokenBound`, `Truncation`,
// `TruncationSide`.
/// A new generation, as a handler's `accept` states it ([`Request::generate`]): what to compute
/// for which prompts, in the base's own terms, whatever protocol the handler speaks.
///
/// The handler translates its protocol's request into this; the base owns everything that needs
/// the model or the deployment: it renders a conversation with the model's processor, tokenizes
/// text, checks every prompt against the model's context and vocabulary, resolves the generation
/// length, validates the sampling parameters against what the workers compute, and admits the
/// request's resources. A request the base refuses is answered through the handler's `respond`
/// with [`Output::Failed`](crate::handler::Output::Failed), whose `param` names the field of this
/// type that the base refused (`prompt`, `messages`, `max_tokens`, `min_tokens`, `logprobs`,
/// `prompt_logprobs`, `truncate_prompt_tokens`, `bad_words`, or none).
///
/// Each prompt is computed [`SamplingParams::n`] times: choice `prompt · n + sample`, each choice
/// a generation request of its own, every sample of a prompt the same prompt tokens and cache
/// policy.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Generate {
    /// The prompts, at least one.
    pub prompts: Vec<Prompt>,
    /// How each choice is sampled, bounded and detokenized.
    pub params: SamplingParams,
    /// Whether each choice's output begins with its prompt's text
    /// ([`Output::Prompt`](crate::handler::Output::Prompt)'s `echo`), as a completion's `echo`
    /// asks.
    pub echo: bool,
    /// Whether the outputs list the prompt's token identifiers (`Output::Prompt::token_ids`);
    /// an echo of a prompt whose tokens are listed carries no text.
    pub return_token_ids: bool,
    /// Whether a listed token is named `token_id:<id>` rather than by its text.
    pub return_tokens_as_token_ids: bool,
    /// The scheduling priority; lower is served first.
    pub priority: i32,
    /// The salt of the request's prefix-cache partition: requests of one salt share cached
    /// prefixes (and image encodings) only with each other. `None` for the shared partition.
    pub cache_salt: Option<String>,
    /// Whether the request reads cached prefixes; `None` for the deployment's policy. A request
    /// that scores its prompt (`prompt_logprobs`) reads none either way.
    pub cache_read: Option<bool>,
    /// Whether the request writes its prefixes to the cache; `None` for the deployment's policy.
    pub cache_write: Option<bool>,
}

impl Generate {
    /// A generation of `prompts` under `params`, of default priority and cache policy, echoing
    /// nothing and naming listed tokens by their text.
    pub fn new(prompts: Vec<Prompt>, params: SamplingParams) -> Self {
        Self {
            prompts,
            params,
            echo: false,
            return_token_ids: false,
            return_tokens_as_token_ids: false,
            priority: 0,
            cache_salt: None,
            cache_read: None,
            cache_write: None,
        }
    }
}

/// One prompt of a generation, in each form the base computes, as vLLM's `PromptType` takes one.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum Prompt {
    /// A conversation, which the processor of the checkpoint's architecture renders into the
    /// prompt (`Processor::render`) and whose completion it parses into a message
    /// (`Processor::parse`): reasoning, content and calls of the conversation's `tools`.
    Chat(Messages),
    /// Text the checkpoint's tokenizer encodes without a template, with the tokenizer's special
    /// tokens when `add_special_tokens` (vLLM's `TextPrompt`).
    Text {
        text: String,
        add_special_tokens: bool,
    },
    /// Token identifiers, computed as they are (vLLM's `TokensPrompt`); each must name a token of
    /// the model's vocabulary.
    Tokens(Vec<u32>),
}

/// How the choices of a generation are sampled, bounded and detokenized, as vLLM's
/// `SamplingParams` states it. [`Default`] is vLLM's defaults: one sample, the room the context
/// leaves, temperature 1 and every filter and penalty off.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SamplingParams {
    /// Samples of each prompt, at least 1.
    pub n: u32,
    /// The most tokens each choice generates.
    pub max_tokens: TokenBound,
    /// Tokens each choice generates before an end-of-sequence token may end it; at most the
    /// resolved `max_tokens`.
    pub min_tokens: u32,
    /// Softmax temperature; zero chooses the most likely token.
    pub temperature: f32,
    /// Nucleus threshold.
    pub top_p: f32,
    /// Candidates kept; 0 keeps every candidate.
    pub top_k: u32,
    /// Minimum probability relative to the most likely token.
    pub min_p: f32,
    /// Typical-sampling mass.
    pub typical_p: f32,
    /// Multiplicative repetition penalty; 1 for none.
    pub repetition_penalty: f32,
    /// Additive frequency penalty; 0 for none.
    pub frequency_penalty: f32,
    /// Additive presence penalty; 0 for none.
    pub presence_penalty: f32,
    /// The seed of the first sample of each prompt; sample `j` of a prompt draws with
    /// `seed + j`. `None` draws a seed for each sample.
    pub seed: Option<u64>,
    /// Whether a sampled end-of-sequence token leaves the choice running.
    pub ignore_eos: bool,
    /// Bias added to each named token's logit, as `(token, bias)` pairs.
    pub logit_bias: Vec<(u32, f32)>,
    /// Words no choice may complete, as text the checkpoint's tokenizer encodes (both as stated
    /// and after a space).
    pub bad_words: Vec<String>,
    /// Words no choice may complete, as token identifiers.
    pub bad_words_ids: Vec<Vec<u32>>,
    /// The only tokens a choice may sample; `None` allows every token.
    pub allowed_token_ids: Option<Vec<u32>>,
    /// Candidates listed beside each generated token (0: the sampled token's alone); `None`
    /// lists none, and `u32::MAX` asks for every candidate of the vocabulary. The base refuses a
    /// count above the candidates its workers compute.
    pub logprobs: Option<u32>,
    /// Candidates listed beside each prompt token, as [`Self::logprobs`] counts them; `None`
    /// scores no prompt token.
    pub prompt_logprobs: Option<u32>,
    /// Whether detokenized text leaves out special tokens.
    pub skip_special_tokens: bool,
    /// How many tokens of each text or token prompt are computed, cut from
    /// [`Self::truncation_side`]; `None` computes every token. A conversation is computed whole.
    pub truncate_prompt_tokens: Option<Truncation>,
    /// The side a prompt is cut from; `None` for the side the checkpoint's tokenizer states
    /// (`tokenizer_config.json`), else the right.
    pub truncation_side: Option<TruncationSide>,
}

impl Default for SamplingParams {
    fn default() -> Self {
        Self {
            n: 1,
            max_tokens: TokenBound::Room { cap: None },
            min_tokens: 0,
            temperature: 1.0,
            top_p: 1.0,
            top_k: 0,
            min_p: 0.0,
            typical_p: 1.0,
            repetition_penalty: 1.0,
            frequency_penalty: 0.0,
            presence_penalty: 0.0,
            seed: None,
            ignore_eos: false,
            logit_bias: Vec::new(),
            bad_words: Vec::new(),
            bad_words_ids: Vec::new(),
            allowed_token_ids: None,
            logprobs: None,
            prompt_logprobs: None,
            skip_special_tokens: true,
            truncate_prompt_tokens: None,
            truncation_side: None,
        }
    }
}

impl SamplingParams {
    /// The `top_k` of a request that states vLLM's `top_k` as `stated`: none, `-1` or `0` keeps
    /// every candidate (`0` here), and a positive count keeps that many.
    ///
    /// # Errors
    ///
    /// A count below `-1`, with vLLM's message, which a protocol answers as its invalid request.
    pub fn top_k_of(stated: Option<i32>) -> std::result::Result<u32, String> {
        match stated {
            None | Some(-1) => Ok(0),
            Some(count) => u32::try_from(count)
                .map_err(|_| format!("top_k must be -1 (disable), or at least 1, got {count}.")),
        }
    }
}

/// The most tokens a choice generates.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum TokenBound {
    /// Exactly this bound, which the prompt and it must fit the model's context: the base
    /// refuses a request whose completion cannot fit, as OpenAI and vLLM refuse it.
    Stated(u32),
    /// The room the context leaves after the prompt, at most `cap` when one is stated (a
    /// default such as a checkpoint's `max_new_tokens`, which the room cuts rather than
    /// refuses).
    Room { cap: Option<u32> },
}

/// How many of a prompt's tokens are computed.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Truncation {
    /// At most this many; the base refuses a count above the model's context.
    Tokens(u32),
    /// The longest prompt that leaves the context one token of room.
    Context,
}

/// The side a prompt is cut from.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum TruncationSide {
    /// Keep the last tokens.
    Left,
    /// Keep the first tokens.
    Right,
}

/// The identifier of a request.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct RequestId(pub u64);

// NAME-PENDING: `Media`, `Condition`, `Role`, `Decode`, `AudioDecode`, `Span`, `Vision`,
// `Capacity`.
/// A media generation request's record, as its model's processor lowered the client's request
/// (`Processor::process`): what the request generates, its prompt and its conditions, and the
/// capacities the deployment computes it in. The base states it to the model in `next` and in
/// every function's batch ([`Request::media`]); nothing of it changes while the request lives.
///
/// The request's progress is not part of it: a media request's calls are its positions, so
/// [`Request::computed`] counts the calls whose results reached the host and
/// [`Request::in_flight`] the calls on the device, and the model's `next` maps that count to the
/// function its next call runs.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Media {
    /// The generated video's width and height, in pixels.
    pub width: u32,
    pub height: u32,
    /// The generated video's frames and its frame rate, in frames per second.
    pub frames: u32,
    pub fps: u32,
    /// The seed every draw of the request's noise starts from.
    pub seed: u64,
    /// The denoising steps of the request's schedule: one call of the network each.
    pub steps: u32,
    /// The temporal units the video decodes in (a VAE's clips): one decode call each, which a
    /// block of [`Partition::Units`](crate::model::Partition::Units) deals over its ranks.
    pub units: u32,
    /// The token ids of the prompt the model's text encoder reads, vision blocks included.
    pub prompt: Vec<u32>,
    /// The rows of [`Self::prompt`] that are vision blocks of the conditions, in prompt order.
    pub vision_spans: Vec<Span>,
    /// The conditions, in the order the processor lowered them. Their containers travel with the
    /// request; the base decodes each as [`Condition::decode`] states before a function of it
    /// runs.
    pub conditions: Vec<Condition>,
    /// The denoiser rows the request's conditions take.
    pub condition_rows: u32,
    /// The capacities the deployment computes the request in.
    pub capacity: Capacity,
}

/// Rows `[first, first + rows)` of a prompt.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Span {
    pub first: u32,
    pub rows: u32,
}

/// One condition of a media request: its role, the extents it is read at, and how the base
/// decodes its container.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Condition {
    pub role: Role,
    /// The frames, height and width, in pixels, the condition is read at: one frame for an image,
    /// none for audio alone.
    pub frames: u32,
    pub height: u32,
    pub width: u32,
    /// The samples of its soundtrack, per channel, at the model's sample rate; zero without one.
    pub audio_samples: u32,
    /// How the base decodes the condition's container into what the model's denoiser reads.
    pub decode: Decode,
    /// What the model's text encoder reads of the condition, when the prompt presents it as a
    /// vision block; `None` for a condition the prompt does not present.
    pub vision: Option<Vision>,
}

/// A condition as a vision encoder reads it: the frames of the container at the generated
/// video's frame rate (one for an image) at `width` by `height`, which the encoder patches into
/// `grid` (`[time, rows, columns]` patches).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Vision {
    pub grid: [u32; 3],
    pub width: u32,
    pub height: u32,
    pub frames: Vec<u32>,
}

/// How a condition relates to the generated video.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Role {
    /// A keyframe anchoring the first generated frame.
    FirstFrame,
    /// A keyframe anchoring the last generated frame.
    LastFrame,
    /// A reference conditioning the generation as a whole.
    Reference,
}

/// How the base decodes a condition's container, as its media object's decoders take it
/// (`evoserve::media`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum Decode {
    /// An image resized with LANCZOS to `resized` (`(width, height)`), of which the window
    /// `crop` (`(left, top, width, height)`) is kept: `[height, width, 3]` RGB.
    Image {
        resized: (u32, u32),
        crop: (u32, u32, u32, u32),
    },
    /// A video's `frames` frames from `start_frame`, at `fps`, scaled to `width` by `height`:
    /// `[frames, height, width, 3]` RGB; and its soundtrack, when the model reads one.
    Video {
        fps: u32,
        width: u32,
        height: u32,
        start_frame: u32,
        frames: u32,
        soundtrack: Option<AudioDecode>,
    },
    /// An audio track.
    Audio(AudioDecode),
}

/// An audio track's samples as the base decodes them: planar F32 stereo, resampled from
/// `native_rate` to `target_rate` Hz, `samples` per channel from `start_sample`, of which
/// `source_samples` are read from the container.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AudioDecode {
    pub native_rate: u32,
    pub target_rate: u32,
    pub start_sample: u64,
    pub source_samples: u64,
    pub samples: u64,
}

/// The capacities a deployment computes a media request in: the shapes its graphs are captured
/// at, which the base chooses from the deployment's options (`video_config`) and states with
/// each request.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Capacity {
    /// The prompt rows of the request's text capacity: the smallest of the deployment's text
    /// capacities that holds its prompt.
    pub text_rows: u32,
    /// The condition rows of the request's rung.
    pub condition_rows: u32,
    /// The most condition rows any request of the deployment takes.
    pub max_condition_rows: u32,
    /// The most frames any request of the deployment generates.
    pub max_frames: u32,
}

/// Lazy guest-side cache for request metadata that is immutable for the life of a request.
///
/// Mutable per-step fields (`generated`, `pending`, `computed`, `in_flight`, `emitted_at`,
/// `admitted_at`) are never cached here so callers always observe live host state.
#[derive(Debug, Default)]
struct ImmutableFields {
    priority: OnceLock<i32>,
    arrived_at: OnceLock<Instant>,
    prompt: OnceLock<u32>,
    media: OnceLock<Option<Media>>,
}

impl Clone for ImmutableFields {
    fn clone(&self) -> Self {
        let cloned = Self::default();
        if let Some(&priority) = self.priority.get() {
            let _ = cloned.priority.set(priority);
        }
        if let Some(&arrived_at) = self.arrived_at.get() {
            let _ = cloned.arrived_at.set(arrived_at);
        }
        if let Some(&prompt) = self.prompt.get() {
            let _ = cloned.prompt.set(prompt);
        }
        if let Some(media) = self.media.get() {
            let _ = cloned.media.set(media.clone());
        }
        cloned
    }
}

/// A request. The record itself (its inputs, the tokens it generated, its seed) stays in the
/// base; these methods read it.
///
/// A request's progress (its length, the token it continues from, the tokens proposed for it)
/// lives on the device, where every step reads and advances it ([`crate::progress`]). The host
/// learns a step's results after the step: [`Self::computed`] counts the positions whose results
/// reached the host and [`Self::in_flight`] the positions the steps still on the device may
/// commit at most, so a decision taken over them waits for no step.
///
/// The base serves the fields from the view of the question it asks. In `Model::next`'s view
/// `computed`, `in_flight`, `prompt`, `generated`, `priority`, `arrived_at` and `extra` are the
/// request's as the question was asked, and `pending` is 0. In a schedule's view (`pick`,
/// `preempt`) every field is served.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Request {
    pub(crate) id: RequestId,
    pub(crate) group: Option<GroupId>,
    /// What a handler asks of the base; `None` for the view of a request the base already
    /// records.
    #[serde(default)]
    pub(crate) action: Option<Action>,
    /// Whether the handler that accepted the request responds to each step's outputs as they
    /// come rather than once at its end.
    #[serde(default)]
    pub(crate) streamed: bool,
    /// Whether the base computes the request apart from its connection and keeps its record.
    #[serde(default)]
    pub(crate) background: bool,
    /// The extra fields the handler that accepted the request stored with it.
    #[serde(default)]
    pub(crate) extras: Vec<(String, String)>,
    /// The protocol state the handler's last response kept ([`Response::state`]).
    ///
    /// [`Response::state`]: crate::handler::Response::state
    #[serde(default)]
    pub(crate) state: Vec<u8>,
    /// Where the base delivers the request's response, when not on the connection it arrived
    /// on ([`Self::reply_to`]).
    #[serde(default)]
    pub(crate) reply_to: Option<ReplyTo>,
    /// Lazily populated immutable metadata (`priority`, `arrived_at`, `prompt`), omitted on the
    /// wire to preserve identical postcard/JSON layout.
    #[serde(skip)]
    cached: ImmutableFields,
}

/// Where a request's response is delivered when not on the connection it arrived on
/// ([`Request::reply_to`]).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReplyTo {
    /// The `host:port` (or `unix:<path>`) the base dials, an entry of `server_config.egress`.
    pub address: String,
    /// The bytes the base writes on the dialed connection before the response: what the
    /// protocol opens a response connection with (a handshake naming the request).
    pub preamble: Vec<u8>,
}

impl PartialEq for Request {
    fn eq(&self, other: &Self) -> bool {
        self.id == other.id
            && self.group == other.group
            && self.action == other.action
            && self.streamed == other.streamed
            && self.background == other.background
            && self.extras == other.extras
            && self.state == other.state
            && self.reply_to == other.reply_to
    }
}

impl Request {
    /// The view of request `id`, which group `group` computes: what the base hands a package.
    pub fn new(id: RequestId, group: Option<GroupId>) -> Self {
        Self {
            id,
            group,
            action: None,
            streamed: false,
            background: false,
            extras: Vec::new(),
            state: Vec::new(),
            reply_to: None,
            cached: ImmutableFields::default(),
        }
    }

    /// A request asking `action` of the base.
    fn asking(action: Action) -> Self {
        Self {
            action: Some(action),
            ..Self::new(RequestId(0), None)
        }
    }

    /// A new generation of text, as a handler's `accept` returns it: the handler states its
    /// protocol's request in the base's typed terms ([`Generate`]), and the base renders,
    /// tokenizes, checks, admits and computes it, each choice a request of its own.
    pub fn generate(generate: Generate) -> Self {
        Self::asking(Action::Generate(Box::new(generate)))
    }

    /// A new video generation: `body` is a video request (`model`, `prompt`, `size`, `seconds`,
    /// `input_references`, ...) of the media type `content_type`, JSON or a
    /// `multipart/form-data` form of text parts, which the base parses and computes.
    pub fn video(content_type: impl Into<String>, body: Vec<u8>) -> Self {
        Self::asking(Action::Video {
            content_type: content_type.into(),
            body,
        })
    }

    /// The record of the background request `id`.
    pub fn retrieve(id: impl Into<String>) -> Self {
        Self::asking(Action::Retrieve(id.into()))
    }

    /// The records of every background request the base keeps.
    pub fn list() -> Self {
        Self::asking(Action::List)
    }

    /// The background request `id` cancelled and its record removed.
    pub fn cancel(id: impl Into<String>) -> Self {
        Self::asking(Action::Cancel(id.into()))
    }

    /// The media the background request `id` generated.
    pub fn content(id: impl Into<String>) -> Self {
        Self::asking(Action::Content(id.into()))
    }

    /// A complete wire-byte reply produced directly by `Handler::accept` (no model compute).
    pub fn reply(bytes: Vec<u8>) -> Self {
        Self::asking(Action::Reply(bytes))
    }

    /// A subscription to the events the observation store appends after the event `after`, of
    /// the kinds `kinds` (every kind when empty), whose response starts with `head`
    /// ([`Action::Subscribe`]).
    pub fn subscribe(head: Vec<u8>, after: u64, kinds: Vec<String>) -> Self {
        Self::asking(Action::Subscribe { head, after, kinds })
    }

    /// The request, computed apart from its connection: the base keeps its record, which
    /// [`Self::retrieve`] reads, and responds once at once with it.
    #[must_use]
    pub fn background(mut self) -> Self {
        self.background = true;
        self
    }

    /// The request, responded to as each step produces outputs rather than once at its end
    /// ([`Handler`](crate::handler::Handler)).
    #[must_use]
    pub fn streamed(mut self) -> Self {
        self.streamed = true;
        self
    }

    /// The request, its response delivered at `reply_to` rather than on the connection it
    /// arrived on, as a messaging protocol's reply-to address names (AMQP's `reply_to`, JMS's
    /// `JMSReplyTo`): the base answers the request's connection with the handler's first
    /// response alone (a streamed request's head: an acknowledgement), which leaves that
    /// connection free for its next request at once; it dials `reply_to.address`, which the
    /// deployment's `server_config.egress` lists, writes `reply_to.preamble`, then every later
    /// response, and closes that connection once the response finished. A request the base
    /// refuses before computing it is answered once, on the connection it arrived on, with no
    /// head before the failure. The dialed connection carries the response one way: whatever
    /// its peer sends on it, or its close, cancels the request as a client's disconnect does
    /// (its engine requests end and release what they hold), and the base closes it.
    #[must_use]
    pub fn reply_to(mut self, reply_to: ReplyTo) -> Self {
        self.reply_to = Some(reply_to);
        self
    }

    /// The request with the extra field `name` set to `value`, which the handler reads back
    /// with [`Self::extra`] when it responds.
    #[must_use]
    pub fn with_extra(mut self, name: impl Into<String>, value: impl Into<String>) -> Self {
        self.extras.push((name.into(), value.into()));
        self
    }

    /// The request as its handler's next call sees it: with `state`, what the handler's last
    /// response kept ([`Response::state`]). The base, which holds the request between the
    /// handler's calls, keeps it so.
    ///
    /// [`Response::state`]: crate::handler::Response::state
    pub fn keep(&mut self, state: Vec<u8>) {
        self.state = state;
    }

    /// The protocol state the handler's last response for this request kept
    /// ([`Response::state`]); empty before its first response.
    ///
    /// [`Response::state`]: crate::handler::Response::state
    pub fn state(&self) -> &[u8] {
        &self.state
    }

    /// What the handler asked of the base; `None` for a request the base already records.
    pub fn action(&self) -> Option<&Action> {
        self.action.as_ref()
    }

    /// Whether the base computes the request apart from its connection.
    pub fn is_background(&self) -> bool {
        self.background
    }

    /// Whether the handler responds to the request's outputs as each step produces them.
    pub fn is_streamed(&self) -> bool {
        self.streamed
    }

    /// Where the base delivers the request's response, when the handler named a place other than
    /// the connection it arrived on ([`Self::reply_to`]).
    pub fn replies_to(&self) -> Option<&ReplyTo> {
        self.reply_to.as_ref()
    }

    /// The request without the body it stated (or, for a subscription, the head the base
    /// already wrote): what the base hands the handler back at each response, its action's kind
    /// and extra fields kept.
    #[must_use]
    pub fn accepted(mut self) -> Self {
        match &mut self.action {
            Some(Action::Video { body, .. } | Action::Subscribe { head: body, .. }) => body.clear(),
            // The prompts are the base's once it lowered them; the response reads the rest.
            Some(Action::Generate(generate)) => generate.prompts.clear(),
            _ => {}
        }
        self
    }

    /// The request's identifier.
    pub fn id(&self) -> RequestId {
        self.id
    }

    /// The priority the client stated; lower is served first.
    pub fn priority(&self) -> i32 {
        *self
            .cached
            .priority
            .get_or_init(|| base::request_field(self.id.0, RequestField::Priority) as i64 as i32)
    }

    /// When the request arrived.
    pub fn arrived_at(&self) -> Instant {
        *self.cached.arrived_at.get_or_init(|| {
            Instant::from_nanos(base::request_field(self.id.0, RequestField::ArrivedAt))
        })
    }

    /// When the request last emitted output, or when it arrived if it has emitted none.
    pub fn emitted_at(&self) -> Instant {
        Instant::from_nanos(base::request_field(self.id.0, RequestField::EmittedAt))
    }

    /// The tokens the request generated, as far as the host knows: those of the steps whose
    /// results reached it.
    pub fn generated(&self) -> u32 {
        base::request_field(self.id.0, RequestField::Generated) as u32
    }

    /// The prompt's positions, the rows of its images included.
    pub fn prompt(&self) -> u32 {
        *self
            .cached
            .prompt
            .get_or_init(|| base::request_field(self.id.0, RequestField::Prompt) as u32)
    }

    /// When the request was admitted, its first step computed; when it arrived if it waits.
    pub fn admitted_at(&self) -> Instant {
        Instant::from_nanos(base::request_field(self.id.0, RequestField::AdmittedAt))
    }

    /// The positions `Model::next` stated for the request's next step
    /// ([`Forward::positions`]), at most `max_model_len − (computed + in_flight)`: what a schedule
    /// may grant the request in one step.
    ///
    /// Served in a schedule's view only: 0 in `Model::next`'s view, and for a request whose
    /// `next` the base has not asked or the model has not answered.
    pub fn pending(&self) -> u32 {
        base::request_field(self.id.0, RequestField::Pending) as u32
    }

    /// The positions whose results reached the host: what the steps that landed committed of the
    /// request. A request's progress lives on the device ([`crate::progress`]), so this lags the
    /// device by the steps still on it. Served in every view.
    pub fn computed(&self) -> u32 {
        base::request_field(self.id.0, RequestField::Computed) as u32
    }

    /// The positions the request's steps still on the device may commit at most: the sum of
    /// their bounds. A step adds its bound when it is issued and gives back what it did not
    /// commit when its results arrive. Served in every view.
    pub fn in_flight(&self) -> u32 {
        base::request_field(self.id.0, RequestField::InFlight) as u32
    }

    /// Whether the base has started the admission of this waiting request: it is placing the
    /// request's memory, a round whose responses arrive in later steps. Such a request is still
    /// one of `Queue::waiting` (naming it in a batch continues its admission), but it is past
    /// rejection: `Schedule::reject` may not name it. `false` for a running request.
    pub fn admitting(&self) -> bool {
        base::request_field(self.id.0, RequestField::Admitting) != 0
    }

    /// The prompt positions no step was issued for: `prompt − (computed + in_flight)`, 0 once
    /// every prompt position is computed or in flight. What a model's `next` reads to choose a
    /// prompt chunk or a generating step: the prompt is the client's and known on the host, so
    /// the choice waits for no step.
    pub fn unissued(&self) -> u32 {
        self.prompt()
            .saturating_sub(self.computed().saturating_add(self.in_flight()))
    }

    /// The group that holds the request's private contexts; `None` for a waiting request.
    pub fn group(&self) -> Option<GroupId> {
        self.group
    }

    /// An extra field the handler stored with the request from what the client sent (a session, a
    /// branch of an agent's context, a field of the response it writes); `None` when the handler
    /// stored none under `name`.
    pub fn extra(&self, name: &str) -> Option<String> {
        match self.extras.iter().find(|(field, _)| field == name) {
            Some((_, value)) => Some(value.clone()),
            None if self.extras.is_empty() => base::request_extra(self.id.0, name),
            None => None,
        }
    }

    /// The output named `name` of the request's last step, as the model's function stated it
    /// with [`Outputs::with`](crate::model::Outputs::with); empty when the step stated none.
    pub fn output(&self, name: &str) -> Vec<f32> {
        base::request_output(self.id.0, name)
    }

    /// The record of a media generation request ([`Media`]); `None` for a token request. Served
    /// in `Model::next`'s view and in every function's batch, read once and kept with the view.
    pub fn media(&self) -> Option<&Media> {
        self.cached
            .media
            .get_or_init(|| base::request_media(self.id.0))
            .as_ref()
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicU32, Ordering};

    use super::*;
    use crate::abi;
    use crate::base::test_objects::{Dispatcher, scope};
    use crate::interface::output;

    /// The base's record of one request, whose `generated` and `pending` the test moves.
    struct RequestStore {
        generated: Arc<AtomicU32>,
        pending: Arc<AtomicU32>,
    }

    impl Dispatcher for RequestStore {
        fn call(
            &mut self,
            _handle: u32,
            interface: &str,
            method: u32,
            input: &[u8],
        ) -> crate::Result<Vec<u8>> {
            assert_eq!(interface, "RequestStore");
            assert_eq!(method, 0);
            let (_request_id, field): (u64, u32) = abi::decode(input)?;
            let value: u64 = match field {
                0 => (-5i64) as u64,                                                // priority
                1 => 1_234_567,                                                     // arrived_at
                2 => 2_000_000 + u64::from(self.generated.load(Ordering::Relaxed)), // emitted_at
                3 => u64::from(self.generated.load(Ordering::Relaxed)),             // generated
                4 => u64::from(self.pending.load(Ordering::Relaxed)),               // pending
                5 => 512,                                                           // prompt
                6 => 1_500_000 + u64::from(self.generated.load(Ordering::Relaxed)), // admitted_at
                _ => 0,
            };
            output(&value)
        }

        fn startup(&mut self, interface: &str) -> crate::Result<u32> {
            assert_eq!(interface, "RequestStore");
            Ok(1)
        }
    }

    #[test]
    fn mutable_fields_read_the_live_record() {
        let generated = Arc::new(AtomicU32::new(1));
        let pending = Arc::new(AtomicU32::new(8));

        scope(
            Box::new(RequestStore {
                generated: Arc::clone(&generated),
                pending: Arc::clone(&pending),
            }),
            || {
                let req = Request::new(RequestId(9), Some(0));
                let unqueried = Request::new(RequestId(9), Some(0));

                // The fields fixed at arrival.
                assert_eq!(req.priority(), -5);
                assert_eq!(req.priority(), -5);
                assert_eq!(req.arrived_at(), Instant::from_nanos(1_234_567));
                assert_eq!(req.arrived_at(), Instant::from_nanos(1_234_567));
                assert_eq!(req.prompt(), 512);
                assert_eq!(req.prompt(), 512);

                // PartialEq ignores guest cache state.
                assert_eq!(req, unqueried);

                // Mutable fields always observe updated host values.
                assert_eq!(req.generated(), 1);
                assert_eq!(req.pending(), 8);
                assert_eq!(req.emitted_at(), Instant::from_nanos(2_000_001));
                assert_eq!(req.admitted_at(), Instant::from_nanos(1_500_001));

                generated.store(2, Ordering::Relaxed);
                pending.store(1, Ordering::Relaxed);

                assert_eq!(req.generated(), 2);
                assert_eq!(req.pending(), 1);
                assert_eq!(req.emitted_at(), Instant::from_nanos(2_000_002));
                assert_eq!(req.admitted_at(), Instant::from_nanos(1_500_002));

                // A clone reads the same request.
                let cloned = req.clone();
                assert_eq!(cloned.priority(), -5);
                assert_eq!(cloned.arrived_at(), Instant::from_nanos(1_234_567));
                assert_eq!(cloned.prompt(), 512);

                // Wire encoding skips the cache and round-trips cleanly.
                let wire = abi::encode(&req).unwrap();
                let decoded: Request = abi::decode(&wire).unwrap();
                assert_eq!(decoded, req);
            },
        );

    }

    /// Serves a request of a fixed prompt whose `computed` and `in_flight` the test moves.
    struct Progress {
        prompt: u32,
        computed: Arc<AtomicU32>,
        in_flight: Arc<AtomicU32>,
    }

    impl Dispatcher for Progress {
        fn call(
            &mut self,
            _handle: u32,
            interface: &str,
            method: u32,
            input: &[u8],
        ) -> crate::Result<Vec<u8>> {
            assert_eq!((interface, method), ("RequestStore", 0));
            let (_request, field): (u64, u32) = abi::decode(input)?;
            let value = match field {
                5 => self.prompt,
                7 => self.computed.load(Ordering::Relaxed),
                8 => self.in_flight.load(Ordering::Relaxed),
                other => panic!("the request's unissued prompt reads no field {other}"),
            };
            output(&u64::from(value))
        }

        fn startup(&mut self, interface: &str) -> crate::Result<u32> {
            assert_eq!(interface, "RequestStore");
            Ok(1)
        }
    }

    #[test]
    fn the_unissued_prompt_is_what_no_step_computed_or_holds_and_never_below_zero() {
        let computed = Arc::new(AtomicU32::new(0));
        let in_flight = Arc::new(AtomicU32::new(0));
        let dispatcher = Progress {
            prompt: 512,
            computed: Arc::clone(&computed),
            in_flight: Arc::clone(&in_flight),
        };

        let _ = scope(Box::new(dispatcher), || {
            let request = Request::new(RequestId(3), Some(0));
            assert_eq!(request.unissued(), 512);

            // A chunk in flight and one landed both count as issued.
            computed.store(128, Ordering::Relaxed);
            in_flight.store(256, Ordering::Relaxed);
            assert_eq!(request.unissued(), 128);

            // A generating step's bound reaches past the prompt: nothing of it is unissued.
            computed.store(512, Ordering::Relaxed);
            in_flight.store(4, Ordering::Relaxed);
            assert_eq!(request.unissued(), 0);

            // The sum saturates rather than wrapping past `u32::MAX`.
            computed.store(u32::MAX, Ordering::Relaxed);
            in_flight.store(1, Ordering::Relaxed);
            assert_eq!(request.unissued(), 0);
        });
    }
}
