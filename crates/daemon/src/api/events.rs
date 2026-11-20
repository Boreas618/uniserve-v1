//! The engine's side of one request, as output processing reads it: the
//! request's engine events ([`Events`]) and the recorder of its statistics
//! ([`Stats`]).
//!
//! The daemon's engine client implements both: its events follow the request
//! across the engines that serve it when it migrates, and its recorder
//! reports the request's metrics once. Output processing consumes them
//! without knowing either.

use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context, Poll};
use std::time::Instant;

use proto::handoff::ToolCall;
use proto::handoff::assistant_block::Block;
use proto::handoff::{DecodedLogprobs, DecodedPromptLogprobs};
use proto::request::{ArtifactEvent, Event, RejectionKind, RequestId};
use serde::{Deserialize, Serialize};

pub use proto::request::{FinishReason, StopReason};

/// Semantic kind of one assistant output block.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum AssistantBlockKind {
    /// Visible final-response text.
    Text,
    /// Extracted reasoning content.
    Reasoning,
}

/// The name a finished request is reported under, in vLLM's vocabulary:
/// `stop` for an end-of-sequence token, a stop token or string, or the end of
/// the model's own output; `length` for the generation-length limit; `abort`
/// for a cancelled or aborted request; `repetition`; `cache_capacity` for a
/// sequence that reached the length the engine's whole KV cache holds; and
/// `error` for a request the engine failed.
pub fn finish_reason_name(reason: &FinishReason) -> &'static str {
    match reason {
        FinishReason::Completed | FinishReason::Eos | FinishReason::Stop => "stop",
        FinishReason::MaxTokens => "length",
        FinishReason::Cancelled | FinishReason::Aborted => "abort",
        FinishReason::Repetition => "repetition",
        FinishReason::CacheCapacity => "cache_capacity",
        FinishReason::Error => "error",
    }
}

/// Phase durations of one request, in microseconds.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct RuntimeTimings {
    /// Request validation and tokenization, including time queued for the
    /// blocking pool.
    pub compile_us: u64,
    /// Time in the engine's waiting queue, from its scheduling timestamps.
    pub queue_us: Option<u64>,
    /// Time from request start to the first visible output.
    pub first_visible_output_us: Option<u64>,
    /// End-to-end request duration.
    pub total_us: u64,
}

/// What one finished request consumed and produced.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct RequestUsage {
    /// Prompt tokens submitted to the engine.
    pub prompt_tokens: u32,
    /// Generated tokens, as the engine counts its completion tokens:
    /// visible text and the tokens of internal sections alike.
    pub output_tokens: u32,
    /// Of `prompt_tokens`, those the request's first admission found cached
    /// in any tier and did not compute; 0 for a diffusion request.
    pub cached_tokens: u32,
    /// Phase durations.
    pub timings: RuntimeTimings,
}

/// Event of a serving stream, consumed by the API layer.
///
/// A request's output stream yields at most one
/// terminal event (`Finished`, `Rejected`, or `Failed`) or one error, and
/// then ends. A generation stream yields, after `Accepted` and `Scheduled`,
/// the output of each decoded update in order: its reasoning, text and
/// tool-call events, then its `TokenDelta`.
#[derive(Debug, Clone)]
pub enum RequestOutput {
    /// The engine admitted the request and began it.
    Accepted {
        /// Prompt token IDs submitted to the engine.
        prompt_token_ids: Arc<[u32]>,
        /// Per-position prompt log-probabilities, when requested.
        prompt_logprobs: Option<DecodedPromptLogprobs>,
    },
    /// The engine scheduled the request for model execution.
    Scheduled {
        /// Engine wall-clock time, in UNIX seconds, at which the request
        /// entered the scheduler's waiting queue.
        queued_at: f64,
        /// Engine wall-clock time, in UNIX seconds, at which the scheduler
        /// admitted the request for execution.
        scheduled_at: f64,
    },
    /// Newly decoded visible text of the open text block.
    TextDelta {
        /// Visible text.
        text: String,
    },
    /// Newly decoded reasoning text of the open reasoning block.
    ReasoningDelta {
        /// Reasoning text.
        text: String,
    },
    /// The tokens of one decoded update, after its text, reasoning and
    /// tool-call events.
    TokenDelta {
        /// Generated token IDs.
        token_ids: Vec<u32>,
        /// Per-position candidate log-probabilities, when requested.
        logprobs: Option<DecodedLogprobs>,
    },
    /// An assistant output block opened.
    OutputBlockStart {
        /// Zero-based content-block index.
        index: usize,
        /// Semantic kind of the block.
        kind: AssistantBlockKind,
    },
    /// An assistant output block closed.
    OutputBlockEnd {
        /// Zero-based content-block index.
        index: usize,
        /// The complete block.
        block: Block,
    },
    /// A function-tool call opened.
    ToolCallStart {
        /// Zero-based tool-call index.
        index: usize,
        /// Request-local tool-call identifier.
        id: String,
        /// Selected function name.
        name: String,
    },
    /// Newly decoded arguments of the open tool call.
    ToolCallArgumentsDelta {
        /// Zero-based tool-call index.
        index: usize,
        /// Argument text.
        delta: String,
    },
    /// A function-tool call closed.
    ToolCallEnd {
        /// Zero-based tool-call index.
        index: usize,
        /// The complete call.
        call: ToolCall,
    },
    /// Latest diffusion progress: the engine-reported phase and the number
    /// of completed denoising steps.
    MediaProgress {
        /// Phase name.
        phase: String,
        /// Completed denoising steps.
        completed_steps: u32,
    },
    /// Immutable generated media retained through response delivery.
    Artifact(ArtifactEvent),
    /// The request finished. The engine's `Error` is never a finish: such a
    /// request ends with `Failed`.
    Finished {
        /// Why it finished.
        reason: FinishReason,
        /// The stop token or string that matched, when one did.
        stop_reason: Option<StopReason>,
        /// What it consumed and produced.
        usage: RequestUsage,
    },
    /// The engine refused the request before executing it.
    Rejected {
        /// Whether the request is unservable or the engine is full.
        kind: RejectionKind,
        /// Caller-visible rejection description.
        message: String,
    },
    /// The engine failed the request.
    Failed {
        /// Caller-visible failure description.
        message: String,
    },
}

/// What one step of a request's events resolved to.
pub enum Next {
    /// The next event.
    Event(Event),
    /// The request's engine is handing the request over: the consumer
    /// migrates ([`Events::migrate_pending`]) before the next step.
    Migrate,
    /// The request ended.
    Ended,
}

/// One submitted request's engine events.
///
/// Dropping the events cancels the request in the engine that serves it,
/// unless they were passed on ([`Events::hand_over`]).
pub trait Events: Send {
    /// Advances the request's events one step, registering `cx`'s waker.
    ///
    /// A response driven from a poll loop (a handoffable body) needs one step
    /// at a time and must not hold a future across a pause.
    fn poll_step(&mut self, cx: &mut Context<'_>) -> Poll<Next>;

    /// Receives the next event, performing any migration on the way; `None`
    /// once the request ended.
    fn recv(&mut self) -> Pin<Box<dyn Future<Output = Option<Event>> + Send + '_>>;

    /// Carries out the migration the last [`Events::poll_step`] reported,
    /// after which the events go on from the engine that serves the request
    /// now.
    ///
    /// Resolves to `Err` with the terminal event the consumer receives
    /// instead when the migration fails.
    fn migrate_pending(&mut self) -> Pin<Box<dyn Future<Output = Result<(), Event>> + Send + '_>>;

    /// Accepts every text token received so far as completing no stop string.
    fn acknowledge_consumed_prefix(&mut self);

    /// Ends generation after the tokens received, because they completed a
    /// stop string.
    fn stop_at_consumed_prefix(&mut self);

    /// Cancels the request.
    fn cancel(&mut self);

    /// Ends this process's consumption of the events without cancelling the
    /// request: the engine's next consumer takes the stream over.
    fn hand_over(&mut self);

    /// The request's identity in the engine that serves it, which a
    /// next takes its event stream over by; `None` once the request
    /// ended or was passed on.
    fn engine_request_id(&self) -> Option<RequestId>;

    /// The engine events consumed in all, and the public tokens they carried:
    /// the position the next image takes the stream over from.
    fn progress(&self) -> (u64, u64);

    /// Where the request's stop-string acknowledgements stand on the stream a
    /// next takes over: `None` for a request whose tokens await no
    /// decoder decision.
    fn acknowledgement(&self) -> Option<proto::handoff::Acknowledgement>;

    /// The request's record (`uniserve.request.Request`): the request with the tokens it
    /// committed, its seed and the position its contexts reached, which crosses an exec with
    /// its response; `None` for a request that keeps none.
    fn record(&self) -> Option<Vec<u8>>;
}

/// The recorder of one request's statistics, folded from its public outputs.
pub trait Stats: Send {
    /// When the request entered the server.
    fn started(&self) -> Instant;

    /// Which engine replica serves the request.
    fn engine(&self) -> u32;

    /// Folds one public output into the request's statistics, recording them
    /// at its terminal output.
    fn observe(&mut self, output: &RequestOutput);

    /// Counts a request the client abandoned.
    fn abandoned(&mut self);

    /// Leaves the request to the next image that took its response over: the daemon that ends a
    /// request counts it, so this process records nothing of it.
    fn adopted(&mut self);
}
