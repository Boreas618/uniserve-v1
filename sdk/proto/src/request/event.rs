//! Requests and their lifecycle events.
//!
//! The daemon submits each request as a [`Request`], a token generation or a
//! video diffusion, and receives that request's [`Event`]s in order.
//! `Finished`, `Rejected`, and `Error` are terminal.

use serde::{Deserialize, Serialize};

use std::sync::Arc;

use super::TokenLogprob;
use crate::media::ArtifactMedia;

/// Terminal cause for one generation request.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FinishReason {
    /// Generation completed normally.
    Completed,
    /// An end-of-sequence token ended text generation.
    Eos,
    /// The request reached its generated-token limit.
    MaxTokens,
    /// A configured stop token or string matched.
    Stop,
    /// The client cancelled the request at a public output boundary.
    Cancelled,
    /// The server aborted the request immediately.
    Aborted,
    /// Repetition policy ended generation.
    Repetition,
    /// Execution or output processing failed.
    Error,
    /// The request's sequence reached the length the whole KV cache holds:
    /// its next call needs more cache units than the cache has, so it ends
    /// there rather than starving.
    CacheCapacity,
}

/// Typed payload identifying the exact stop condition that ended generation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", tag = "kind", content = "value")]
pub enum StopReason {
    /// Vocabulary token that matched a stop condition.
    Token(u32),
    /// Text sequence that matched a stop condition.
    String(String),
}

/// Ranked candidates for one scored token position.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PositionLogprobs {
    /// Ranked token candidates for this position.
    pub entries: Vec<TokenLogprob>,
}

/// Typed event stream the engine emits for each request, of either kind.
#[derive(Debug, Clone)]
pub enum Event {
    /// Reports the request's admission: its timing and its prefix hit. The
    /// engine sends one at each admission, so a request preempted and
    /// admitted again reports a second.
    Scheduled {
        /// Time the request entered the queue, in seconds since the Unix epoch.
        queued_at: f64,
        /// Time the request was admitted, in seconds since the Unix epoch.
        scheduled_at: f64,
        /// Prompt tokens the admission found cached in any tier (device,
        /// host, peer, remote store) and does not compute again: the
        /// scheduler's `num_cached_tokens` once the hit is final. Always
        /// less than the prompt's length, whose last token is computed.
        cached_tokens: usize,
    },
    /// A step committed positions of the request's prompt and published no token: the position
    /// its contexts reached, which the daemon keeps in the request's record. A step that publishes tokens states its position by them: every position of the
    /// request's tokens but the last.
    Commit {
        /// The positions the request's contexts hold after the step.
        num_computed_tokens: u32,
    },
    /// Publishes one generated text token.
    TextToken {
        /// Vocabulary token identity.
        id: u32,
        /// Token log probability when requested.
        logprob: Option<f32>,
    },
    /// Publishes ranked candidates associated with a text token.
    TokenLogprobs {
        /// Generated token identity this payload scores.
        id: u32,
        /// Ranked vocabulary candidates.
        candidates: Vec<TokenLogprob>,
    },
    /// Publishes scores for prompt positions processed during prefill.
    PromptLogprobs {
        /// Scored prompt positions in prompt order.
        positions: Vec<PositionLogprobs>,
    },
    /// Reports a landed call of a media request.
    ///
    /// The engine emits one after each call of the request that lands.
    MediaProgress {
        /// The phase the landed call belongs to: `preparing`, `denoising` or
        /// `decoding`.
        phase: String,
        /// Number of completed denoising steps.
        completed_steps: u32,
        /// The request's time on the engine since its previous report (since
        /// its arrival, for its first), so that a request's reports tile its
        /// time there. `None` in a report of an engine whose build measures
        /// no time.
        elapsed: Option<Elapsed>,
    },
    /// Publishes a transport-backed media artifact.
    Artifact(ArtifactEvent),
    /// Generated media could not be acquired from its published storage.
    ///
    /// Not terminal by itself: the engine also fails the call whose output
    /// could not be acquired.
    ArtifactUnavailable {
        /// Storage error presented to the artifact consumer.
        message: String,
    },
    /// Terminates a successfully accepted request.
    Finished {
        /// Terminal generation cause.
        reason: FinishReason,
        /// Exact matched stop condition, when applicable.
        stop_reason: Option<StopReason>,
        /// Number of prompt tokens charged to the request.
        prompt_tokens: usize,
        /// Number of generated tokens charged to the request.
        completion_tokens: usize,
    },
    /// Rejects a request before execution begins.
    Rejected {
        /// Whether the request itself is unservable or the engine is full.
        kind: RejectionKind,
        /// Human-readable rejection reason.
        message: String,
    },
    /// Terminates a request after an execution failure.
    Error {
        /// Human-readable failure reason.
        message: String,
    },
    /// Ends a request on this engine without finishing it: every token it
    /// generated here was sent before, and the daemon may submit it again
    /// with those tokens (`GenerationRequest::generated_token_ids`) and
    /// with the trajectory steps the engine stored of the video it was
    /// denoising (`Trajectory::denoised_steps`), to the engine that
    /// serves next.
    Migratable {
        /// Why the request leaves its engine.
        cause: MigrationCause,
        /// The denoising steps of the trajectory the engine stored in its
        /// host latent pools at the step boundary it preempted the request
        /// at, a video request's; zero when it stored none.
        denoised_steps: u32,
        /// With stored steps, where the engine put the trajectory's pages
        /// and how each stored rank laid its part out
        /// (`Trajectory::stored_layout`); empty otherwise.
        stored_layout: Vec<u8>,
        /// For a handoff, the KV of the request's prompt the engine lent.
        lend: Option<Lend>,
    },
}

/// The time between two progress reports of a media request, cut at the
/// admission the later report's call ran under when that came between them.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Elapsed {
    /// Seconds the request waited for an admission; zero when none came
    /// between the reports.
    pub queued_s: f64,
    /// Seconds the request then spent in the phase of the later report's
    /// call, until the call landed.
    pub phase_s: f64,
}

/// Why a request leaves the engine that served it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MigrationCause {
    /// The engine parks for an epoch change or a rollback, or it was sent the request after its
    /// drain began and hands it back unadmitted, having stored nothing of it.
    Drain,
    /// The workers that held the request were lost.
    Loss,
    /// A crossing of a product of the request between processes failed. Its groups serve on,
    /// and a video request's trajectory is stored; the migration counts against the request's
    /// limit as a loss does.
    Transfer,
    /// The request's prompt is computed and its first token sampled on a prefill replica, which
    /// lent its KV ([`Lend`]): it continues on the replica its route names for its tokens. It
    /// does not count against the request's limit.
    Handoff,
}

/// The KV of a request's prompt that a prefill replica's engine lent, which the decode
/// replica's engine imports (`storage::runtime::Lender`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Lend {
    /// The TCP endpoint of the Storage Server of the lender's host; `None` for a server that
    /// listens on none.
    pub endpoint: Option<String>,
    /// The lender's session in that server's buffer pool.
    pub session: u32,
    /// The lent owner.
    pub owner: u64,
    /// The prefix of the prompt the lent pages hold, in tokens.
    pub tokens: u32,
    /// The root of the keys the lender published the request's blocks under: its scheduler's
    /// key root for the request's home group (`Scheduler::key_root`); `None` when unknown. An
    /// importer whose own root differs computes with other weights, another layout or other
    /// kernels: KV those computed never serves its other requests, so it publishes nothing the
    /// request commits.
    #[serde(default)]
    pub root: Option<[u8; 32]>,
}

impl Event {
    /// Whether the event ends its request's stream.
    pub fn is_terminal(&self) -> bool {
        matches!(
            self,
            Self::Finished { .. }
                | Self::Rejected { .. }
                | Self::Error { .. }
                | Self::Migratable { .. }
        )
    }
}

/// Why admission refused a request.
///
/// Callers map the kind to their own vocabulary: an invalid request fails the
/// same way on every retry, while an overloaded engine may accept the same
/// request once its waiting queue drains, and a rejected one once the
/// deployment's schedule no longer rejects it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RejectionKind {
    /// The deployment cannot serve the request as specified.
    Invalid,
    /// The waiting queue is at its bound.
    Overloaded,
    /// The deployment's schedule ended the request while it waited
    /// (`hlse::schedule::Schedule::reject`): an overload, a quota or a
    /// deadline the schedule states.
    Rejected,
}

/// Kind of media referenced by an artifact event.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MediaKind {
    /// Still-image artifact.
    Image,
    /// Video artifact.
    Video,
    /// Audio artifact.
    Audio,
}

/// One caller-visible artifact retaining its immutable shared-memory mapping.
#[derive(Debug, Clone)]
pub struct ArtifactEvent {
    /// Semantic media type of the artifact.
    pub media_kind: MediaKind,
    /// MIME content type of the artifact payload.
    pub content_type: String,
    /// Mapped payload retained through delivery, job retention, and active downloads.
    pub media: Arc<dyn ArtifactMedia>,
}
