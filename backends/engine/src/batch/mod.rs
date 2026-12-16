//! The batch the scheduler hands to its executor, and what the batch produced.
//!
//! A [`ScheduleOutput`] is one phase of one step on one worker group: the requests it advances, one call
//! each, the host columns a token phase's runner copies into its input tensors ([`Columns`]), the
//! rows of a media phase ([`MediaRow`]), and the requests the group starts ([`NewSlot`]). It is
//! plain data: no device address, block table, copy list or free list. A row names a request's
//! memory by positions in the request's tables at the buffer pool (a token's cache position, a
//! recurrent-state checkpoint's position in the state table, a media product's position in the
//! product table), and the worker computes every address from its device block tables, which only
//! the buffer pool's completions feed. An image block of a prefill carries its image, which the
//! batch encodes before its forward ([`VisionRows`]).
//!
//! A [`BatchOutput`] responds to a batch with one [`CallOutput`] per request, in the batch's order.
//!
//! Everything here is host data: no device, no kernel, no model. The sampler's columns are the
//! module vocabulary's (`hlse::sampling::parameters`), and a denoising step's latent layout
//! is the video vocabulary's (`proto::video::Layout`).
//!
//! [`Capacity`] is what a worker group's workers serve, stated once they are ready, with the cache
//! groups it names ([`cache`]) and a media group's pipeline, whose products a request's phases
//! write and read (`hlse::video`); [`philox`] holds the counter-based draws a sampled row's
//! random value comes from, and [`Numerics`] names what a kernel generation's forwards compute
//! with, which the keys of the blocks they write are bound to. A media read's row carries its request's condition media and a
//! muxing call's output its generated artifact ([`MediaOutput`]), each a sealed memory file the
//! process shares.

use std::borrow::Cow;
use std::collections::HashSet;
use std::fmt;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use serde::{Deserialize, Serialize};
use storage::runtime::GroupId;

use proto::MappedMedia;
use proto::report::ForwardStats;
use proto::request::{RequestId, TokenLogprob};

use self::philox::DrawAddress;

/// Result type for semantic batch validation.
pub(crate) type ValidationResult<T> = std::result::Result<T, ValidationError>;

/// Describes a batch or a batch's output that violates the rules spanning its parts.
#[derive(Debug, thiserror::Error)]
#[error("invalid worker message: {0}")]
pub struct ValidationError(String);

impl ValidationError {
    /// Constructs a validation error from contextual text.
    pub(super) fn message(message: impl Into<String>) -> Self {
        Self(message.into())
    }

    /// What the message violates, without the protocol's prefix.
    pub fn reason(&self) -> &str {
        &self.0
    }
}

// The validation macros below are textually scoped: they are visible only after their
// definitions, in this file and in the modules declared after them.
macro_rules! invalid_message {
    ($($arg:tt)*) => {
        ValidationError::message(format!($($arg)*))
    };
}

macro_rules! bail_invalid {
    ($($arg:tt)*) => {
        return Err(invalid_message!($($arg)*))
    };
}

macro_rules! ensure_valid {
    ($condition:expr, $($arg:tt)*) => {
        if !$condition {
            bail_invalid!($($arg)*);
        }
    };
}

pub mod cache;
pub mod capacity;
pub(crate) mod columns;
pub mod numerics;
pub mod philox;

pub use capacity::Capacity;
pub use numerics::Numerics;

/// The scheduler's name for one batch, unique within an epoch.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug, Serialize, Deserialize)]
pub struct BatchId(pub u64);

/// The kernel and schedule generations a scheduler stamps on the batches it forms
/// ([`ScheduleOutput::kernels`], [`ScheduleOutput::schedule`]): one value per engine, shared by its schedulers and
/// set by the generation update at a batch boundary of every scheduler.
#[derive(Debug, Default)]
pub struct Generations {
    kernels: AtomicU64,
    schedule: AtomicU64,
}

impl Generations {
    /// Stamps of `kernels` and `schedule`.
    pub fn new(kernels: u64, schedule: u64) -> Self {
        Self {
            kernels: AtomicU64::new(kernels),
            schedule: AtomicU64::new(schedule),
        }
    }

    /// The kernel generation the next batch is stamped with.
    pub fn kernels(&self) -> u64 {
        self.kernels.load(Ordering::Acquire)
    }

    /// The schedule generation the next batch is stamped with.
    pub fn schedule(&self) -> u64 {
        self.schedule.load(Ordering::Acquire)
    }

    /// Stamps the batches formed from here on with kernel generation `kernels`.
    pub fn set_kernels(&self, kernels: u64) {
        self.kernels.store(kernels, Ordering::Release);
    }

    /// Stamps the batches formed from here on with schedule generation `schedule`.
    pub fn set_schedule(&self, schedule: u64) {
        self.schedule.store(schedule, Ordering::Release);
    }
}

/// One phase of one step on one worker group, as the scheduler assembled it.
///
/// `shape` is the scheduler's statement of the batch's size, the rows and tokens it wrote, and
/// the worker selects the smallest declared bucket that holds it: a shape exceeding every
/// declared bucket is an error, while an uncaptured cold bucket runs eagerly while its graph
/// captures asynchronously.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ScheduleOutput {
    /// The batch's number, which its output and a stall report name it by.
    pub id: BatchId,
    /// The worker group whose ranks run the batch.
    pub group: GroupId,
    /// What every call of the batch computes: an opaque model-defined function name
    /// (for example `"prefill"`, `"decode"`, `"verify"`, `"refill"`).
    pub function: Cow<'static, str>,
    /// The newest kernel generation whose graphs the batch may replay. Each bucket serves from
    /// the newest generation its graphs were switched to on the group's ranks, at most this one:
    /// the scheduler stamps the number of a generation whose buckets are being switched from the
    /// boundary its switch begins at, and the kept one again from the boundary a rollback takes
    /// effect at, so no batch formed after a rollback replays a graph of the rolled-back
    /// generation.
    pub kernels: u64,
    /// The generation of the schedule the batch was formed under. It changes at one batch
    /// boundary of every scheduler and involves no graph.
    pub schedule: u64,
    /// The configuration revision of the step values the batch was assembled under: the
    /// snapshot its step began with (`proto::config::Tuning`), the same on every rank.
    pub revision: u64,
    /// The bytes, summed over the group's ranks, the copies started with this batch may move
    /// together (`worker_config.copy_budget` of the batch's revision): every rank of the group
    /// starts the same copies with it.
    pub copy_budget: u64,
    /// The rows, tokens, variant and extent the scheduler wrote: what selects the bucket.
    pub shape: Shape,
    /// The requests the batch advances, one call each, in row order: the order of
    /// `columns.rows.calls` in a token phase and of `media` in a media phase.
    pub requests: Vec<RequestId>,
    /// A token phase's host columns, which its runner copies into its input tensors; for a text
    /// encoding, the prompt columns it encodes; empty for every other media phase.
    pub columns: Columns,
    /// A media phase's rows, one per request; empty for a token phase.
    pub media: Vec<MediaRow>,
    /// The requests this group has not served before this batch, strictly increasing by slot:
    /// the worker starts each one's sampling state on its slot before the batch samples.
    pub new_slots: Vec<NewSlot>,
}

/// What one batch produced.
///
/// The scheduler builds the next step's input ids from the tokens and folds the timing into the
/// statistics of the batch's phase. A batch that advances no request, an expert union member's
/// join, completes with no call and nothing measured.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct BatchOutput {
    /// One per entry of [`ScheduleOutput::requests`], in its order: an output's position names its request.
    pub calls: Vec<CallOutput>,
    /// What the batch measured, in the segments the worker can observe.
    ///
    /// `queued_us` is the wait from the submission to the device thread starting the batch,
    /// `device_us` the replay's launch to the stream's completion, and `host_us` the rest of the
    /// step on the host. `copy_us` is zero in-process: nothing is transferred for the output.
    pub timing: TimingCounters,
    /// What the rank's counters accumulated since its last output,
    /// which the scheduler adds into its statistics. Absent while nothing observes it.
    pub forward_stats: Option<ForwardStats>,
}

/// One call's output: what execution did for one request of a batch.
///
/// A batch advances one call per request and each gets one output, whether or not it sampled a
/// token, so the scheduler applies outputs per request. A batch the worker refuses produces no
/// output at all, so a [`CallStatus::Error`] output is always a failure of execution.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CallOutput {
    /// Whether execution performed the call.
    pub status: CallStatus,
    /// Why it failed, when it did: the class the scheduler acts on (`NumericalFault` ends the
    /// rows that computed non-finite logits as `Migratable(Loss)` and reports the fault,
    /// `InputError` rejects the request with this rank's message, `ResourceError` fails the call).
    pub error_code: Option<ErrorCode>,
    /// What this rank said about a refused input, when it refused one.
    pub error_message: Option<String>,
    /// The tokens the call committed, in order: the token its function chose after each position
    /// that stands. A call whose rows sampled nothing (a prefill chunk that ends no prompt) has
    /// none, which is not the same as a failure.
    pub tokens: Vec<u32>,
    /// The positions the call committed on the device (`hlse::progress::Commit`): a prompt
    /// chunk's tokens, or the positions of a row continued from the device that stand. Zero for
    /// a call on no request slot, and for one that failed.
    pub committed: u32,
    /// The scores of each accepted token, aligned with [`CallOutput::tokens`], on the raw
    /// distribution: `log_softmax` of the model's logits before penalties, temperature and
    /// filtering (vLLM's default `raw_logprobs`).
    ///
    /// A token's entries are the token itself (its log-probability and its one-based competition
    /// rank), then its position's most likely tokens, the largest first, as many as the
    /// deployment's `max_logprobs`; the token may be among them. A causal-LM step reports them for
    /// every token it sampled, whether or not the request asked, because a captured graph cannot
    /// branch on a request parameter; the scheduler keeps the candidates each request asks for and
    /// drops the rest. A call that sampled nothing reports none.
    pub token_logprobs: Vec<Vec<TokenLogprob>>,
    /// The scores of each prompt position the call scored, in input order, in the form of
    /// [`CallOutput::token_logprobs`]: the prompt token itself, then the position's most likely
    /// tokens.
    pub prompt_logprobs: Vec<Vec<TokenLogprob>>,
    /// The finished artifact, when the call produced one.
    pub media_output: Option<MediaOutput>,
}

/// Terminal status of one call's output.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CallStatus {
    /// Execution completed successfully.
    Ok,
    /// Execution failed, with the class [`CallOutput::error_code`] states.
    Error,
}

/// The class of a rank's failure: the one vocabulary of a failed call's
/// completion and of an error response.
///
/// The rank classifies every failure it reports with these classes, and the
/// engine decides by them: an invariant violation is a control-plane defect
/// that stops the engine, an input error is a rejected request.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ErrorCode {
    /// The rank does not serve the call's kind.
    UnsupportedCall,
    /// A message, a call or a launch value breaks the protocol.
    InvalidDescriptor,
    /// The deployment asks for a rank layout, a device or a kernel the rank
    /// cannot provide.
    UnsupportedSetup,
    /// A request's inputs are invalid for its computation.
    InputError,
    /// Device or numerical computation failed.
    ComputeError,
    /// The computation produced non-finite values (NaN or infinity) where
    /// its numerics admit none, as among a forward's logits: a fault of the
    /// computation, never of the request.
    NumericalFault,
    /// A reserved or physical resource could not satisfy the work.
    ResourceError,
    /// An invariant the rank relies on is broken.
    InvariantViolation,
    /// The rank failed in a way that leaves it unable to serve.
    FatalWorkerFailure,
}

impl ErrorCode {
    /// The class's name as the protocol spells it.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::UnsupportedCall => "unsupported_call",
            Self::InvalidDescriptor => "invalid_descriptor",
            Self::UnsupportedSetup => "unsupported_setup",
            Self::InputError => "input_error",
            Self::ComputeError => "compute_error",
            Self::NumericalFault => "numerical_fault",
            Self::ResourceError => "resource_error",
            Self::InvariantViolation => "invariant_violation",
            Self::FatalWorkerFailure => "fatal_worker_failure",
        }
    }

    /// Whether a failure of this class leaves the rank unsafe to serve
    /// further work.
    pub const fn fatal(self) -> bool {
        matches!(self, Self::InvariantViolation | Self::FatalWorkerFailure)
    }
}

impl fmt::Display for ErrorCode {
    /// Formats the class as its protocol name.
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// Per-call timing counters. Accounting only; never state identity.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
pub struct TimingCounters {
    /// Time spent waiting for worker execution, in microseconds.
    pub queued_us: u64,
    /// Host launch-to-landing latency for device work (includes stream queue delay and any
    /// intervening fenced work), in microseconds.
    pub device_us: u64,
    /// Hardware GPU execution time measured between CUDA start/end events around the step's
    /// forward launch, in microseconds. Zero when the runner has no hardware event timing.
    #[serde(default)]
    pub gpu_exec_us: u64,
    /// Time spent transferring completion data, in microseconds.
    pub copy_us: u64,
    /// Time spent processing the completion on the host, in microseconds.
    pub host_us: u64,
}

impl TimingCounters {
    /// Hardware GPU execution duration of the serving step for duty-cycle accounting, falling back
    /// to `device_us` only for runners without hardware CUDA event timing.
    pub fn serving_gpu_exec(&self) -> std::time::Duration {
        let us = if self.gpu_exec_us > 0 {
            self.gpu_exec_us
        } else {
            self.device_us
        };
        std::time::Duration::from_micros(us)
    }
}

/// One materialized media artifact: a sealed anonymous memory file the media host wrote and
/// mapped (`proto::MappedMedia`), which the scheduler hands to the daemon, which maps the same file
/// through its descriptor. Within the process the artifact is shared, never copied; the peer link
/// carries its bytes, which the receiving process writes into a memory file of its own.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MediaOutput {
    /// The artifact's bytes.
    #[serde(with = "medium_bytes")]
    pub media: Arc<MappedMedia>,
    /// Its media type, as the processor that made it states it (`video/mp4`).
    pub content_type: String,
}

/// The serde form of a medium (`proto::MappedMedia`): its bytes as one byte string, which the peer
/// link's MessagePack carries as binary, read back into a sealed memory file of the receiver's.
mod medium_bytes {
    use std::sync::Arc;

    use proto::MappedMedia;
    use proto::request::ArtifactMedia as _;
    use serde::de::Error as _;
    use serde::{Deserialize, Deserializer, Serializer};

    pub(super) fn serialize<S: Serializer>(
        medium: &Arc<MappedMedia>,
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        serializer.serialize_bytes(medium.bytes())
    }

    pub(super) fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<Arc<MappedMedia>, D::Error> {
        let bytes = serde_bytes::ByteBuf::deserialize(deserializer)?;
        MappedMedia::copy(&bytes)
            .map(Arc::new)
            .map_err(D::Error::custom)
    }
}

/// The serde form of a row's condition media ([`MediaRow::media`]): each medium as one byte
/// string, as [`medium_bytes`] states it.
mod media_bytes {
    use std::sync::Arc;

    use proto::MappedMedia;
    use proto::request::ArtifactMedia as _;
    use serde::de::Error as _;
    use serde::ser::SerializeSeq as _;
    use serde::{Deserialize, Deserializer, Serializer};

    pub(super) fn serialize<S: Serializer>(
        media: &[Arc<MappedMedia>],
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        let mut sequence = serializer.serialize_seq(Some(media.len()))?;
        for medium in media {
            sequence.serialize_element(serde_bytes::Bytes::new(medium.bytes()))?;
        }
        sequence.end()
    }

    pub(super) fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<Vec<Arc<MappedMedia>>, D::Error> {
        let media: Vec<serde_bytes::ByteBuf> = Deserialize::deserialize(deserializer)?;
        media
            .iter()
            .map(|bytes| MappedMedia::copy(bytes).map(Arc::new))
            .collect::<std::io::Result<_>>()
            .map_err(D::Error::custom)
    }
}

/// The serde form of an image block's encoded file: one byte string, which the peer link's
/// MessagePack carries as binary rather than as a sequence of integers.
mod image_bytes {
    use std::sync::Arc;

    use serde::{Deserialize, Deserializer, Serializer};

    pub(super) fn serialize<S: Serializer>(
        image: &Arc<[u8]>,
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        serializer.serialize_bytes(image)
    }

    pub(super) fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<Arc<[u8]>, D::Error> {
        let image: serde_bytes::ByteBuf = Deserialize::deserialize(deserializer)?;
        Ok(Arc::from(image.into_vec()))
    }
}

/// The host columns of one token batch, in the layout the phase's kernels read.
///
/// The scheduler writes these from the request state it owns; the runner stages them into its
/// pinned arena, uploads them on the batch's stream and builds the device views the model reads.
/// The runner pads to the bucket it serves and never reorders what the scheduler wrote; a padded
/// row runs on no request slot and carries a cache position of `-1`, so it writes no cache entry
/// and commits nothing.
///
/// # The three counts
///
/// Every column here follows exactly one of three counts, and a column compared with the wrong one
/// is a mis-sized batch:
///
/// - **tokens** ([`Columns::tokens`]): `input_ids` and the `[tokens]` columns of `rows`:
///   positions and cache positions;
/// - **rows** ([`Columns::rows`]): the sequences. `slots`, `parameters`, `draws` and the `[rows]`
///   columns of `rows` (lengths, the sampling rows) are one entry per row, and the call's
///   [`Row::rows`] span names the rows it owns;
/// - **calls** ([`Columns::calls`]): the requests the batch advances, one call each.
///
/// A row continues either from what the host stages (a prompt chunk: its ids, positions and
/// cache positions) or from its request's progress on the device (a row of a progress step,
/// [`StepMode::is_progress`], whose ids, positions and cache slots `prepare_inputs` computes from
/// the slot's progress; the host's values for such a row state where the scheduler expects it to
/// start, which the device does not read).
///
/// Beside them a batch states values of the whole batch, which follow none of the counts: the page
/// size and the bound on a sequence's keys.
///
/// The scheduler that fills these columns and the runner that stages them both read this, so the
/// rule is stated once; [`ScheduleOutput::check`] enforces it before a launch.
#[derive(Clone, Default, Debug, PartialEq, Serialize, Deserialize)]
pub struct Columns {
    /// The rows and their calls, as the model reads them: positions, cache positions, lengths,
    /// query offsets, the sampling rows and the calls.
    pub rows: Rows,
    /// `[tokens]` the ids the embedding op reads; the runner stages them to the descriptor's id
    /// element type.
    pub input_ids: Vec<i32>,
    /// `[rows]` the sampler's slot view: the runner's per-slot sampling state.
    pub slots: Vec<i32>,
    /// `rows x hlse::sampling::parameters::PARAMETER_COLUMNS` f32 request parameters, row-major.
    pub parameters: Vec<f32>,
    /// `[rows]` where each row's draw lies: its request's Philox stream and the logical position
    /// of the token it samples ([`philox`]). The runner turns each into the row's uniform
    /// before the replay, so a sampled token depends on its request's seed and position alone. A
    /// greedy row and a row that samples nothing carry one too; its draw is never read.
    pub draws: Vec<DrawAddress>,
    /// The KV page size in tokens, the same number the policy sees in `Room`.
    pub page_size: u32,
    /// The attention descriptor's static bound on a sequence's KV length.
    pub max_kv_len: u32,
    /// The restores of recurrent state this batch needs before its forward: each copies the
    /// checkpoint of a request's overwritten contexts at a block boundary into the request's live
    /// page, from which its row continues (`CopyPages`, picked by the state column of the
    /// position). Where a step checkpoints its state is the device's (`prepare_inputs` writes
    /// each row's `checkpoints`), and which checkpoints the cache keeps is the core's
    /// (`Contexts`' snapshots).
    pub state_copies: Vec<StateCopy>,
    /// The image blocks the batch's prefill rows write, in token order: each block's token rows
    /// carry no id the embedding reads, and the runner writes the encoder output's rows there.
    pub vision: Vec<VisionRows>,
    /// `[rows]` whether each row adds its slot's bias row ([`NewSlot::bias`] and
    /// [`NewSlot::allowed`]) to its logits before penalties, temperature and filtering; empty when
    /// no row does.
    pub biased: Vec<bool>,
    /// `[rows]` whether the tokens each row commits count toward its slot's penalties (a row
    /// that samples under a repetition, frequency or presence penalty); empty when no row's do.
    #[serde(default)]
    pub penalties: Vec<bool>,
    /// `[rows]` the tokens each row may not sample, strictly increasing, whose logits are `-inf`:
    /// the end-of-sequence tokens under a `min_tokens` floor and the last token of every bad word
    /// whose prefix the generated tokens end with. They move with a row's history, so they are
    /// stated per batch; empty when no row bans any.
    pub banned: Vec<Vec<u32>>,
    /// `[rows]` pre-packed vocabulary ban bitmasks (`[ceil(vocabulary / 32)]` U32, bit `t == 1`
    /// bans token `t`) produced by constrained decoding (`crate::grammar::GrammarMatcher`); empty
    /// when no row carries a grammar constraint.
    #[serde(default)]
    pub ban_masks: Vec<Vec<u32>>,
    /// `[rows]` the token after each staged row's last token where its request already holds it,
    /// `-1` where the token the row chooses comes next: a chunk of a prompt that does not end it
    /// states the prompt token after it (`hlse::progress::PrepareArgs::staged_following`),
    /// which a context whose positions depend on the input after them embeds at the chunk's last
    /// position (`hlse::context::Context::after`). Empty when no row states one.
    #[serde(default)]
    pub following: Vec<i32>,
    /// `[tokens]` the prompt token each token's logits score, `-1` for a token that scores none;
    /// empty for a batch that scores no prompt token. A call that scores its prompt names, for
    /// each of its tokens, the prompt token after it: the next input token, and for its last the
    /// first prompt token after the call, so a prompt is scored at every position but its first
    /// however it is chunked (vLLM's alignment). A batch that names one is served by
    /// [`StepMode::PREFILL_SCORED`].
    pub targets: Vec<i32>,
}

/// The row columns of one token batch: plain host vectors in the layout of the device views a
/// model reads (`ops::ForwardBatch`).
#[derive(Clone, Default, Debug, PartialEq, Serialize, Deserialize)]
pub struct Rows {
    /// The calls of the batch, one per request, in the order of [`ScheduleOutput::requests`].
    pub calls: Vec<Row>,
    /// `[tokens]` rotary positions. An image block's rows share one rotary position, so this is
    /// not a token's place in its request's cache.
    pub positions: Vec<i32>,
    /// `[tokens]` each token's cache position in its request: the logical position its key and
    /// value are written at, `-1` where its row writes nothing. A position, never a unit: the
    /// runner finds the unit through its device block table of the row's cache group.
    pub cache_positions: Vec<i32>,
    /// `[rows]` keys visible to each row's last query.
    pub seq_lens: Vec<i32>,
    /// `[rows + 1]` packed query offsets.
    pub query_offsets: Vec<i32>,
    /// `[rows]` hidden rows whose logits are wanted.
    pub logits_rows: Vec<i32>,
}

impl Rows {
    /// The number of packed query tokens.
    pub fn tokens(&self) -> usize {
        self.positions.len()
    }

    /// The number of rows (sequences) of the batch.
    pub fn rows(&self) -> usize {
        self.seq_lens.len()
    }
}

/// One call of a token batch: which request slot, which phase, which rows it occupies.
#[derive(Clone, PartialEq, Eq, Debug, Serialize, Deserialize)]
pub struct Row {
    /// The request slot the call runs on, in the batch's worker group.
    pub slot: u32,
    /// What the call computes (for example `"prefill"`, `"refill"`, `"decode"`, `"verify"`).
    pub function: Cow<'static, str>,
    /// The attention cache group the call's keys and values belong to.
    pub cache_group: u32,
    /// The half-open row range the call owns in the batch's device columns.
    pub rows: std::ops::Range<u32>,
}

/// Per-step execution mode distinguishing captured graphs of the same function.
///
/// The 10 variants form the complete valid execution-mode algebra (making all 118 invalid flag
/// combinations unconstructible at compile time). Variants are declared in ascending order of the
/// former `(greedy, scores, outputs, host, dealt, progress, join)` tuple to preserve `Ord` order
/// across bucket and shape tables.
#[derive(
    Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Debug, Serialize, Deserialize,
)]
pub enum StepMode {
    /// Default device step with no execution modifiers (e.g., `settle` or generic shapes).
    #[default]
    Default,
    /// Auxiliary expert-parallel union join step.
    ExpertJoin,
    /// Executed on host threads rather than a device graph; captures no bucket bound.
    Host,
    /// Host batch executed in every process holding ranks of its group.
    HostDealt,
    /// Prefill projecting sampling logits for non-greedy selection.
    PrefillOutput,
    /// Continues rows from device progress, drawing tokens from shaped distributions.
    DecodeSampled,
    /// Prefill scoring every prompt token whose target the batch names ([`Columns::targets`]).
    PrefillScored,
    /// Prefill writing KV cache only without projecting logits.
    PrefillWrite,
    /// Prefill selecting each row's token by argmax.
    PrefillGreedy,
    /// Continues rows from device progress, selecting each row's token by argmax.
    DecodeGreedy,
}

impl StepMode {
    pub const DEFAULT: Self = Self::Default;
    pub const EXPERT_JOIN: Self = Self::ExpertJoin;
    pub const DECODE_GREEDY: Self = Self::DecodeGreedy;
    pub const DECODE_SAMPLED: Self = Self::DecodeSampled;
    pub const PREFILL_WRITE: Self = Self::PrefillWrite;
    pub const PREFILL_GREEDY: Self = Self::PrefillGreedy;
    pub const PREFILL_OUTPUT: Self = Self::PrefillOutput;
    pub const PREFILL_SCORED: Self = Self::PrefillScored;
    pub const HOST: Self = Self::Host;
    pub const HOST_DEALT: Self = Self::HostDealt;

    /// Whether this mode picks each row's token by argmax.
    pub const fn is_greedy(&self) -> bool {
        matches!(
            self,
            Self::DecodeGreedy | Self::PrefillWrite | Self::PrefillGreedy
        )
    }

    /// Whether this mode scores prompt targets.
    pub const fn is_scores(&self) -> bool {
        matches!(self, Self::PrefillScored)
    }

    /// Whether this mode projects sampling logits.
    pub const fn has_outputs(&self) -> bool {
        matches!(
            self,
            Self::DecodeGreedy
                | Self::DecodeSampled
                | Self::PrefillGreedy
                | Self::PrefillOutput
                | Self::PrefillScored
        )
    }

    /// Whether this mode executes outside device token graphs.
    pub const fn is_host(&self) -> bool {
        matches!(self, Self::Host | Self::HostDealt)
    }

    /// Whether this host mode executes in every process holding ranks of its group.
    pub const fn is_dealt(&self) -> bool {
        matches!(self, Self::HostDealt)
    }

    /// Whether this mode continues rows from device progress.
    pub const fn is_progress(&self) -> bool {
        matches!(self, Self::DecodeGreedy | Self::DecodeSampled)
    }

    /// Whether this mode is an auxiliary expert-parallel union join step.
    pub const fn is_join(&self) -> bool {
        matches!(self, Self::ExpertJoin)
    }

    /// Human-readable step label combining `function` and this mode for logs and error messages.
    pub fn label<'a>(&self, function: &'a str) -> Cow<'a, str> {
        match self {
            Self::Default | Self::Host | Self::HostDealt | Self::ExpertJoin => {
                Cow::Borrowed(function)
            }
            Self::DecodeGreedy => Cow::Owned(format!("{function}_greedy")),
            Self::DecodeSampled => Cow::Owned(format!("{function}_sampled")),
            Self::PrefillScored => Cow::Owned(format!("{function}_scored")),
            Self::PrefillWrite => Cow::Owned(format!("{function}_write")),
            Self::PrefillGreedy => Cow::Owned(format!("{function}_greedy")),
            Self::PrefillOutput => Cow::Owned(format!("{function}_output")),
        }
    }
}

/// One forward's size: what it asks a captured graph to hold.
///
/// `tokens` is the number of tokens the forward writes to the KV cache and `rows` the number of
/// sequences it evaluates: a decode evaluates one token per row, so its `tokens == rows`, and a
/// prefill a chunk of host tokens, which may be more than its rows. A media computation is
/// captured for one extent as well, so its shape states it; a token forward's is
/// [`BatchExtent::None`].
#[derive(Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Debug, Serialize, Deserialize)]
pub struct Shape {
    pub function: Cow<'static, str>,
    pub mode: StepMode,
    pub rows: u32,
    pub tokens: u32,
    pub extent: BatchExtent,
}

impl Shape {
    /// A token step shape of `function` with `mode` over `rows` rows and `tokens` tokens.
    pub fn step(
        function: impl Into<Cow<'static, str>>,
        mode: StepMode,
        rows: u32,
        tokens: u32,
    ) -> Self {
        Self {
            function: function.into(),
            mode,
            rows,
            tokens,
            extent: BatchExtent::None,
        }
    }

    /// An expert-union join step shape carrying opaque `function`.
    pub fn expert_join_as(function: impl Into<Cow<'static, str>>) -> Self {
        Self {
            function: function.into(),
            mode: StepMode::EXPERT_JOIN,
            rows: 1,
            tokens: 1,
            extent: BatchExtent::None,
        }
    }

    /// A host call shape of `function` over `rows` rows.
    pub fn host(function: impl Into<Cow<'static, str>>, rows: u32, dealt: bool) -> Self {
        Self {
            function: function.into(),
            mode: if dealt {
                StepMode::HOST_DEALT
            } else {
                StepMode::HOST
            },
            rows,
            tokens: 0,
            extent: BatchExtent::None,
        }
    }

    /// A host call shape of `function` over `rows` rows and `tokens` tokens.
    pub fn host_tokens(function: impl Into<Cow<'static, str>>, rows: u32, tokens: u32) -> Self {
        Self {
            function: function.into(),
            mode: StepMode::HOST,
            rows,
            tokens,
            extent: BatchExtent::None,
        }
    }

    /// Whether this shape continues its rows from their progress on the device.
    pub fn is_decode(&self) -> bool {
        self.mode.is_progress()
    }

    /// Whether this shape is an ingest (prefill) forward.
    pub fn is_prefill(&self) -> bool {
        !self.mode.is_host() && !self.mode.is_progress() && !self.mode.is_join()
    }

    /// Whether this shape is an expert-union join.
    pub fn is_expert_join(&self) -> bool {
        self.mode.is_join()
    }

    /// Whether this shape is a host/media computation rather than a device token step.
    pub fn is_media(&self) -> bool {
        self.mode.is_host()
    }

    /// Display label combining function name and mode.
    pub fn label(&self) -> Cow<'_, str> {
        self.mode.label(&self.function)
    }
}

#[cfg(test)]
impl Shape {
    /// A decode forward of `rows` rows.
    pub const fn decode(rows: u32, greedy: bool) -> Self {
        Self {
            function: Cow::Borrowed("decode"),
            mode: if greedy {
                StepMode::DECODE_GREEDY
            } else {
                StepMode::DECODE_SAMPLED
            },
            rows,
            tokens: rows,
            extent: BatchExtent::None,
        }
    }

    /// A prefill forward of `rows` rows holding `tokens` tokens with `mode`.
    pub const fn prefill(rows: u32, tokens: u32, mode: StepMode) -> Self {
        Self {
            function: Cow::Borrowed("prefill"),
            mode,
            rows,
            tokens,
            extent: BatchExtent::None,
        }
    }

    /// A progress forward of the function `verify` over `rows` rows holding `tokens` tokens.
    pub const fn verify(rows: u32, tokens: u32, greedy: bool) -> Self {
        Self {
            function: Cow::Borrowed("verify"),
            mode: if greedy {
                StepMode::DECODE_GREEDY
            } else {
                StepMode::DECODE_SAMPLED
            },
            rows,
            tokens,
            extent: BatchExtent::None,
        }
    }

    /// An expert-union join step.
    pub const fn expert_join() -> Self {
        Self {
            function: Cow::Borrowed("expert_join"),
            mode: StepMode::EXPERT_JOIN,
            rows: 1,
            tokens: 1,
            extent: BatchExtent::None,
        }
    }
}

impl fmt::Display for Shape {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "{}/{} rows/{} tokens",
            self.label(),
            self.rows,
            self.tokens
        )
    }
}

/// Extents attached to a bucket shape; unified token/media steps leave this [`BatchExtent::None`].
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug, Serialize, Deserialize)]
pub enum BatchExtent {
    /// No special extent: sized by rows and tokens.
    None,
    /// The request shape a captured media call's graph serves (`crate::runner::media`): the
    /// generated video's frames and resolution, and the rows of the request's prompt capacity and
    /// condition rung.
    Media {
        frames: u32,
        width: u32,
        height: u32,
        text_rows: u32,
        condition_rows: u32,
    },
}

/// A request this group has not served before the batch: its slot's sampling state starts here.
///
/// A request does not always start on a group with nothing generated: a request given from its
/// prefill group to a decode group generated its first token on the prefill group, and a migrated
/// or preempted request generated its tokens before it was admitted again. Its penalties count
/// those tokens all the same, so the slot's counts start at the request's history rather than at
/// zero. Its logit bias and allowed set are fixed for its lifetime, so the slot's row of the
/// worker's bias table, one `[vocabulary]` f32 row per slot, is written once here and every row
/// of the request flagged in [`Columns::biased`] reads it.
#[derive(Clone, Default, Debug, PartialEq, Serialize, Deserialize)]
pub struct NewSlot {
    /// The request slot whose sampling state starts.
    pub slot: u32,
    /// The tokens the request generated before this batch, which its penalties count, one count
    /// per occurrence: empty for a request that generated none, or whose penalties count nothing.
    pub history: Vec<u32>,
    /// `(token, bias)` pairs added to the logits of the request's biased rows, strictly
    /// increasing in token, each bias finite; a token outside the vocabulary is ignored, as no
    /// logit carries it.
    pub bias: Vec<(u32, f32)>,
    /// The tokens the request may sample, strictly increasing, when it restricts them: every other
    /// token's bias row entry is `-inf`, whatever its bias.
    pub allowed: Option<Vec<u32>>,
    /// The token ids before the request's first token in this batch, the oldest first, which a
    /// model whose layers read token ids reads as the history of that token: the last
    /// [`Capacity::token_history`](crate::batch::Capacity::token_history) of them, fewer when
    /// the request holds fewer, and none for a model that reads no token ids. The runner stands
    /// the model's fill id in for each position before the request's first token
    /// (`ops::family::TokenHistory::fill`).
    pub context: Vec<u32>,
}

/// One restore of a request's recurrent state: the checkpoint at `position` (a block boundary)
/// of its state table copied into its live page before the forward, so a row that resumes from a
/// cached prefix continues from the state its prefix's last token left.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct StateCopy {
    /// The request slot whose tables the runner finds both blocks through.
    pub slot: u32,
    /// The checkpoint's position in the request's state table.
    pub position: u32,
}

/// One image block of a prefill batch: `rows` consecutive token rows from `token`, which rotate
/// from logical position `start`, and the image whose encoder output they hold: its `encoded`
/// rows from row `skip` on. A block is whole (`skip` 0, `rows` its `encoded` rows) unless the
/// row starts past a cached prefix that ends inside it, when it holds the output's rows past
/// that prefix.
///
/// The batch computes the encoder output itself: before the forward, on the batch's stream, the
/// runner decodes `image` and encodes it into its content staging at the block's token rows,
/// which the forward reads there (`runner::step::stage`). An encoder output lives for the
/// batch alone; a later request reuses an image only through the cached blocks of a prefix that
/// holds it, whose keys cover the image's encoding digest.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct VisionRows {
    /// The batch's token index of the block's first row.
    pub token: u32,
    /// The block's rows: rows of the encoder output, one cache position each.
    pub rows: u32,
    /// The rows of the encoder output before the block's first: past a cached prefix that ends
    /// inside the image, 0 otherwise.
    pub skip: u32,
    /// The rows of the image's whole encoder output, which its encode computes.
    pub encoded: u32,
    /// The logical position the block's first row rotates from: the position after the context
    /// before the image.
    pub start: u32,
    /// The image's encoded file, as the request carried it.
    #[serde(with = "image_bytes")]
    pub image: Arc<[u8]>,
}

/// One request's row of a media batch: what the scheduler owns of the request and its call.
///
/// The row holds the request's conditioning exactly as the model family prepared it, the
/// diffusion step and timeline unit the call is, the seed and resolution the request states, and
/// where its products lie as positions in the request's product table. What a model prepares on
/// the device (the encoded conditioning rows, the latent trajectory) is the model's, in blocks the
/// worker finds through its tables by slot and position.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MediaRow {
    /// The request the row advances.
    pub request: RequestId,
    /// The request slot the call runs on, in the batch's worker group.
    pub slot: u32,
    /// The request's conditioning, as the model family prepared it.
    pub conditioning: Vec<u8>,
    /// The fetched media of the request's conditions, in condition order, on a media read's row
    /// alone (empty on every other row): what the reader decodes. The peer link carries their
    /// bytes.
    #[serde(with = "media_bytes")]
    pub media: Vec<Arc<MappedMedia>>,
    /// The zero-based diffusion step this call is.
    pub step: u32,
    /// The steps the request's schedule runs in total.
    pub steps: u32,
    /// The request's noise seed: the draw is addressed by it and the element's index.
    pub seed: u64,
    /// The output raster's width: the request's resolution.
    pub width: u32,
    /// The output raster's height.
    pub height: u32,
    /// The output frames after the model's alignment.
    pub frames: u32,
    /// The encoded rounds this call hands over, which only a muxing call states: the final muxing
    /// call hands none, and that is what makes it the one that finishes the artifact.
    pub rounds: u32,
    /// The first timeline unit a unit-measured call covers: the first clip of the round a video
    /// decode or its encode is. Zero for every other call.
    pub unit: u32,
    /// The rank of the batch's worker group that runs this row when the call is that one rank's
    /// alone. `None` when every rank of the group runs its share: a video decode round, whose
    /// units are dealt to the ranks of the decoder group, in order in an even round and in reverse
    /// in an odd one, each decoding its own, and the encode of a round, which each process runs
    /// over the units its ranks decoded ([`StepMode::is_dealt`]).
    pub rank: Option<u32>,
    /// The declared results the call reads, then those it writes, as positions in the request's
    /// product table, which holds one block per declared result in the order the scheduler asked
    /// for them at admission. A video decode round after the first reads the splice tail its
    /// previous round wrote and writes its own, one declared result per unit.
    pub results: Vec<u32>,
    /// How many leading entries of `results` the call reads; the entries after them it writes.
    pub reads: u32,
    /// A media request's record (`hlse::request::Media`), on the row of each of its calls;
    /// `None` on a token request's image row. The peer link carries its value.
    #[serde(with = "record_value")]
    pub record: Option<Arc<hlse::request::Media>>,
    /// The call's index among the media request's calls, which the model reads as the request's
    /// computed positions (a media request's calls are its positions); zero on an image row.
    pub call: u32,
    /// The media request's calls, so a row whose `call` is the last says so: the rank that runs
    /// it muxes the request's video. Zero on an image row.
    pub calls: u32,
}

/// The serde form of a media row's record ([`MediaRow::record`]): the record's value.
mod record_value {
    use std::sync::Arc;

    use serde::{Deserialize, Deserializer, Serialize, Serializer};

    pub(super) fn serialize<S: Serializer>(
        record: &Option<Arc<hlse::request::Media>>,
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        record.as_deref().serialize(serializer)
    }

    pub(super) fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<Option<Arc<hlse::request::Media>>, D::Error> {
        let record: Option<hlse::request::Media> = Deserialize::deserialize(deserializer)?;
        Ok(record.map(Arc::new))
    }
}

impl ScheduleOutput {
    /// Checks the rules that span the batch's parts, so a batch that crosses a process boundary is
    /// refused before any of it is staged:
    ///
    /// - the batch names each request once;
    /// - a token batch carries no media row, one call row per request on distinct slots, and its
    ///   columns follow the three counts of [`Columns`] and fit its shape;
    /// - its state copies run on slots of its calls, one restore per slot;
    /// - a media batch carries one row per request, no more rows than its shape, a read count
    ///   within each row's results, and one rank for all its rows or none;
    /// - the new slots are strictly increasing, and each bias row is canonical.
    ///
    /// # Errors
    ///
    /// [`ValidationError`] naming the first rule the batch breaks.
    pub fn check(&self) -> ValidationResult<()> {
        let mut requests = HashSet::with_capacity(self.requests.len());
        ensure_valid!(
            self.requests
                .iter()
                .all(|request| requests.insert(*request)),
            "a batch repeats a request"
        );

        if self.shape.is_media() {
            self.check_media()?;
        } else {
            self.check_tokens()?;
        }

        self.check_new_slots()
    }

    /// The rules of a token batch: no media rows, one call row per request on distinct slots,
    /// consistent column lengths, and valid state copies.
    fn check_tokens(&self) -> ValidationResult<()> {
        ensure_valid!(
            self.media.is_empty(),
            "a {} batch carries media rows",
            self.shape.label()
        );
        ensure_valid!(
            self.columns.calls() == self.requests.len(),
            "a token batch states {} call rows for {} requests",
            self.columns.calls(),
            self.requests.len()
        );
        let mut slots = HashSet::with_capacity(self.requests.len());
        ensure_valid!(
            self.columns
                .rows
                .calls
                .iter()
                .all(|call| slots.insert(call.slot)),
            "a batch carries two calls on one slot"
        );
        self.columns.check(&self.shape)?;
        self.columns.check_call_slots()?;
        self.columns.check_state_copies(&slots)
    }

    /// The rules of a media batch: one row per request within the shape, each row's read count
    /// within its results, and one rank or none.
    fn check_media(&self) -> ValidationResult<()> {
        let label = self.shape.label();
        ensure_valid!(
            self.media.len() == self.requests.len(),
            "a {label} batch of {} requests carries {} media rows",
            self.requests.len(),
            self.media.len()
        );
        ensure_valid!(
            self.media.len() <= self.shape.rows as usize,
            "a {label} batch carries {} media rows, more than its shape's {}",
            self.media.len(),
            self.shape.rows
        );
        ensure_valid!(
            self.media
                .iter()
                .all(|row| row.reads as usize <= row.results.len()),
            "a media row reads more results than it names"
        );
        ensure_valid!(
            self.media
                .windows(2)
                .all(|pair| pair[0].rank == pair[1].rank),
            "a {label} batch's rows name different ranks to run on"
        );
        Ok(())
    }

    /// The rule of the new slots: strictly increasing by slot, each bias row canonical.
    fn check_new_slots(&self) -> ValidationResult<()> {
        ensure_valid!(
            self.new_slots
                .windows(2)
                .all(|pair| pair[0].slot < pair[1].slot),
            "the batch's new slots are not strictly increasing"
        );
        for slot in &self.new_slots {
            let biased_increasing = slot.bias.windows(2).all(|pair| pair[0].0 < pair[1].0);
            ensure_valid!(
                biased_increasing
                    && slot.allowed.as_deref().is_none_or(increasing)
                    && slot.bias.iter().all(|(_, bias)| bias.is_finite()),
                "slot {}'s bias row is not canonical: its tokens must be strictly increasing and \
                 its biases finite",
                slot.slot
            );
        }
        Ok(())
    }
}

/// Whether `tokens` are strictly increasing.
fn increasing(tokens: &[u32]) -> bool {
    tokens.windows(2).all(|pair| pair[0] < pair[1])
}

impl Columns {
    /// The number of rows (sequences) the columns describe.
    ///
    /// A row is one sequence's query, which is not the same as a call: a call may own several
    /// rows, and the per-row columns (`slots`, `parameters`) are as long as the rows.
    pub fn rows(&self) -> usize {
        self.rows.rows()
    }

    /// The calls the columns describe.
    pub fn calls(&self) -> usize {
        self.rows.calls.len()
    }

    /// The number of query tokens the columns describe.
    pub fn tokens(&self) -> usize {
        self.rows.tokens()
    }

    /// Whether every column has the length its count promises and the counts fit `shape`, so that
    /// a mis-sized batch fails before a launch rather than after one.
    fn check(&self, shape: &Shape) -> ValidationResult<()> {
        self.check_required_counts(shape)?;
        self.check_optional_counts()?;
        self.check_targets_and_bans(shape)
    }

    /// Checks every mandatory column against the batch's token, row, and call counts and shape.
    fn check_required_counts(&self, shape: &Shape) -> ValidationResult<()> {
        let (tokens, rows, calls) = (self.tokens(), self.rows(), self.calls());
        let parameters = hlse::sampling::parameters::PARAMETER_COLUMNS as usize;

        for (name, actual, expected) in [
            ("positions", self.rows.positions.len(), tokens),
            ("cache_positions", self.rows.cache_positions.len(), tokens),
            ("input_ids", self.input_ids.len(), tokens),
            ("seq_lens", self.rows.seq_lens.len(), rows),
            ("logits_rows", self.rows.logits_rows.len(), rows),
            ("slots", self.slots.len(), rows),
            ("parameters", self.parameters.len(), rows * parameters),
            ("draws", self.draws.len(), rows),
        ] {
            ensure_valid!(
                actual == expected,
                "{name} has {actual} entries, the batch has {rows} rows, {calls} calls and \
                 {tokens} tokens"
            );
        }
        ensure_valid!(
            tokens <= shape.tokens as usize && rows <= shape.rows as usize,
            "the batch holds {rows} rows and {tokens} tokens, more than its shape's {} and {}",
            shape.rows,
            shape.tokens
        );
        ensure_valid!(self.page_size != 0, "the batch's page size is zero");

        // Packed query offsets: empty or `[0]` for an empty batch; otherwise `rows + 1`
        // non-negative monotonic offsets starting at 0 and bounded by `tokens`.
        if rows == 0 {
            ensure_valid!(
                self.rows.query_offsets.is_empty() || self.rows.query_offsets == [0],
                "query_offsets has {} entries for an empty batch",
                self.rows.query_offsets.len()
            );
        } else {
            ensure_valid!(
                self.rows.query_offsets.len() == rows + 1,
                "query_offsets has {} entries for {rows} rows",
                self.rows.query_offsets.len()
            );
            ensure_valid!(
                self.rows.query_offsets[0] == 0,
                "query_offsets starts at {} rather than 0",
                self.rows.query_offsets[0]
            );
            for (row, span) in self.rows.query_offsets.windows(2).enumerate() {
                let (first, end) = (usize::try_from(span[0]), usize::try_from(span[1]));
                ensure_valid!(
                    matches!((first, end), (Ok(first), Ok(end)) if first <= end && end <= tokens),
                    "query_offsets row {row} spans {}..{} outside 0..={tokens}",
                    span[0],
                    span[1]
                );
            }
        }

        // Vision blocks: each image slice must stay within both its encoder output and the
        // batch's token span without overflowing.
        for (index, block) in self.vision.iter().enumerate() {
            ensure_valid!(
                block
                    .skip
                    .checked_add(block.rows)
                    .is_some_and(|end| end <= block.encoded),
                "vision block {index} reads rows {}..+{} of {} encoded rows",
                block.skip,
                block.rows,
                block.encoded
            );
            ensure_valid!(
                (block.token as usize)
                    .checked_add(block.rows as usize)
                    .is_some_and(|end| end <= tokens),
                "vision block {index} writes tokens {}..+{} of {tokens} batch tokens",
                block.token,
                block.rows
            );
        }
        Ok(())
    }

    /// Checks every optional column is either absent or sized to its governing count.
    fn check_optional_counts(&self) -> ValidationResult<()> {
        let (tokens, rows, calls) = (self.tokens(), self.rows(), self.calls());
        for (name, actual, expected) in [
            ("targets", self.targets.len(), tokens),
            ("following", self.following.len(), rows),
            ("penalties", self.penalties.len(), rows),
            ("biased", self.biased.len(), rows),
            ("banned", self.banned.len(), rows),
            ("ban_masks", self.ban_masks.len(), rows),
        ] {
            ensure_valid!(
                actual == 0 || actual == expected,
                "{name} has {actual} entries, the batch has {rows} rows, {calls} calls and \
                 {tokens} tokens"
            );
        }
        Ok(())
    }

    /// Checks that prompt-scoring targets match `shape.mode.is_scores()` and banned token lists are sorted.
    fn check_targets_and_bans(&self, shape: &Shape) -> ValidationResult<()> {
        let scores = self.targets.iter().any(|target| *target >= 0);
        ensure_valid!(
            scores == shape.mode.is_scores(),
            "a {} batch {} prompt targets",
            shape.label(),
            if shape.mode.is_scores() {
                "names no"
            } else {
                "names"
            }
        );
        ensure_valid!(
            self.banned.iter().all(|tokens| increasing(tokens)),
            "a row's banned tokens are not strictly increasing"
        );
        Ok(())
    }

    /// Checks that every call's rows run on the call's slot: each call owns rows of the batch
    /// that no other call owns, each of them on the call's slot ([`Columns::slots`]).
    ///
    /// A runner checks a call's writes against the call's slot (the call's entries of the
    /// device block table), while the device gathers a row's page tables, slot state and
    /// recurrent state, and commits, by the row's slot: a row on another slot than its call's
    /// would write entries the check never saw and advance another request.
    fn check_call_slots(&self) -> ValidationResult<()> {
        let rows = self.rows();
        let mut owner = vec![None; rows];

        for (index, call) in self.rows.calls.iter().enumerate() {
            let owned = call.rows.start as usize..call.rows.end as usize;
            ensure_valid!(
                owned.start <= owned.end && owned.end <= rows,
                "call {index} owns rows {:?} of a batch of {rows} rows",
                call.rows
            );

            for row in owned {
                ensure_valid!(
                    owner[row].replace(index).is_none(),
                    "row {row} belongs to two calls of the batch"
                );
                ensure_valid!(
                    i64::from(self.slots[row]) == i64::from(call.slot),
                    "row {row} of call {index} on slot {} runs on slot {}",
                    call.slot,
                    self.slots[row]
                );
            }
        }
        Ok(())
    }

    /// Checks the recurrent-state restores against the calls of the batch: a restore runs on the
    /// slot of one of the batch's calls, and a slot restores at most once.
    fn check_state_copies(&self, slots: &HashSet<u32>) -> ValidationResult<()> {
        let mut restored = HashSet::with_capacity(self.state_copies.len());
        for copy in &self.state_copies {
            ensure_valid!(
                slots.contains(&copy.slot),
                "a state copy names a slot no call of the batch runs on"
            );
            ensure_valid!(
                restored.insert(copy.slot),
                "a batch restores one slot's state twice"
            );
        }
        Ok(())
    }
}

impl BatchOutput {
    /// Checks that the output responds `batch`, one call output per request, and that every call
    /// output's fields agree with its status.
    ///
    /// # Errors
    ///
    /// [`ValidationError`] naming the first rule the output breaks.
    pub fn check(&self, batch: &ScheduleOutput) -> ValidationResult<()> {
        ensure_valid!(
            self.calls.len() == batch.requests.len(),
            "batch {} advanced {} requests and its output responds {}",
            batch.id.0,
            batch.requests.len(),
            self.calls.len()
        );
        self.calls.iter().try_for_each(CallOutput::check)
    }
}

impl CallOutput {
    /// Checks that the output's fields agree with its status. Rules that relate an output to the
    /// phase of its call belong to the scheduler, which holds the request.
    fn check(&self) -> ValidationResult<()> {
        ensure_valid!(
            self.error_code.is_some() == (self.status == CallStatus::Error),
            "a call output carries an error code exactly when it failed"
        );
        ensure_valid!(
            self.error_message.is_none() || self.error_code == Some(ErrorCode::InputError),
            "only an input-error output states why the rank refused its request"
        );
        ensure_valid!(
            self.token_logprobs.is_empty() || self.token_logprobs.len() == self.tokens.len(),
            "a call output's token log-probabilities do not align with its tokens"
        );
        Ok(())
    }
}

/// How the ranks of the block that computes a function compute its calls.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum Placement {
    /// Every rank of a model-parallel block computes its part of each call: the block's ranks'
    /// positions in the group, ascending.
    Every(Vec<usize>),
    /// A block of units (`hlse::model::Partition::Units`, or a block whose deployment
    /// states a distribution): each rank holds the block whole, a call of a unit
    /// (`hlse::model::Forward::unit`) runs on the rank its unit is dealt to
    /// ([`Placement::dealt`]), and a call of no unit, a join of the units, on the block's first
    /// rank.
    Dealt {
        /// The block's name: the functions of one block deal the same units.
        block: String,
        /// The block's ranks' positions in the group, in the order the block lists them.
        ranks: Vec<usize>,
        /// The consecutive units each rank takes in a round (`units_per_rank`).
        per_rank: usize,
    },
}

impl Placement {
    /// The positions of every rank that computes some call of the function.
    pub(crate) fn ranks(&self) -> &[usize] {
        match self {
            Self::Every(ranks) | Self::Dealt { ranks, .. } => ranks,
        }
    }

    /// The positions of the ranks that compute a call of `unit` (`None` for a call of no unit).
    pub(crate) fn computing(&self, unit: Option<u32>) -> Vec<usize> {
        match (self, unit) {
            (Self::Every(ranks), _) => ranks.clone(),
            (Self::Dealt { ranks, .. }, Some(unit)) => (!ranks.is_empty())
                .then(|| self.dealt(unit))
                .into_iter()
                .collect(),
            (Self::Dealt { ranks, .. }, None) => ranks.first().copied().into_iter().collect(),
        }
    }

    /// The units of one round: `per_rank` consecutive units for each rank of a dealt block, in
    /// the order the block lists its ranks; one for every rank of a model-parallel block.
    fn round(&self) -> usize {
        match self {
            Self::Every(_) => 1,
            Self::Dealt {
                ranks, per_rank, ..
            } => ranks.len().max(1) * (*per_rank).max(1),
        }
    }

    /// The position of the rank `unit` is dealt to: the rounds deal their units to the block's
    /// ranks in order, `per_rank` consecutive units each, so a round's units decode on every
    /// rank at once.
    pub(crate) fn dealt(&self, unit: u32) -> usize {
        match self {
            Self::Every(ranks) => ranks.first().copied().unwrap_or_default(),
            Self::Dealt {
                ranks, per_rank, ..
            } => {
                if ranks.is_empty() {
                    return 0;
                }
                let within = unit as usize % self.round();
                ranks[within / (*per_rank).max(1)]
            }
        }
    }

    /// The unit whose calls the rank at `position` computes ahead when the group reaches the
    /// first call of `unit`: when `unit` begins a round, the rank's first unit of that round,
    /// which it computes beside the round's other ranks' first units instead of waiting for its
    /// calls' turn in the request's order. A rank's later units of a round, and every unit of
    /// a block of one rank, compute in their own turn: a rank's buffers hold one unit's work
    /// until a join reads it.
    pub(crate) fn ahead(&self, unit: u32, position: usize) -> Option<u32> {
        let Self::Dealt {
            ranks, per_rank, ..
        } = self
        else {
            return None;
        };
        if ranks.len() < 2 || !(unit as usize).is_multiple_of(self.round()) {
            return None;
        }
        let place = ranks.iter().position(|rank| *rank == position)?;
        u32::try_from(place * (*per_rank).max(1))
            .ok()
            .and_then(|offset| unit.checked_add(offset))
    }

    /// Whether `other` places the functions of the same dealt block: their units are one
    /// request's units, dealt alike.
    pub(crate) fn same_block(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Dealt { block, .. }, Self::Dealt { block: other, .. }) => block == other,
            _ => false,
        }
    }
}

#[cfg(test)]
mod tests {
    use hlse::sampling::parameters::PARAMETER_COLUMNS;

    use super::*;

    /// A progress step of two requests: the first owns two rows, the second one, so the batch has
    /// 2 calls, 3 rows and 5 tokens. The three counts differ, so a column sized by the wrong one
    /// is caught.
    fn verification() -> ScheduleOutput {
        let tokens = 5;
        let rows = 3;

        ScheduleOutput {
            id: BatchId(4),
            group: GroupId(1),
            function: Cow::Borrowed("verify"),
            kernels: 0,
            schedule: 0,
            revision: 0,
            copy_budget: 0,
            shape: Shape::verify(4, 8, true),
            requests: vec![RequestId(7), RequestId(9)],
            columns: Columns {
                rows: Rows {
                    calls: vec![
                        Row {
                            slot: 1,
                            function: Cow::Borrowed("verify"),
                            cache_group: 0,
                            rows: 0..2,
                        },
                        Row {
                            slot: 2,
                            function: Cow::Borrowed("verify"),
                            cache_group: 0,
                            rows: 2..3,
                        },
                    ],
                    positions: vec![10, 11, 12, 13, 30],
                    cache_positions: vec![10, 11, 12, 13, 30],
                    seq_lens: vec![12, 14, 31],
                    query_offsets: vec![0, 2, 4, 5],
                    logits_rows: vec![1, 3, 4],
                },
                input_ids: vec![5; tokens],
                slots: vec![1, 1, 2],
                parameters: vec![0.0; rows * PARAMETER_COLUMNS as usize],
                draws: vec![DrawAddress::default(); rows],
                page_size: 16,
                max_kv_len: 4096,
                ..Columns::default()
            },
            media: Vec::new(),
            new_slots: Vec::new(),
        }
    }

    fn refusal(batch: &ScheduleOutput) -> String {
        batch.check().unwrap_err().to_string()
    }

    #[test]
    fn a_batch_whose_three_counts_agree_is_accepted() {
        verification().check().unwrap();
    }

    /// Each count is checked against the columns that follow it: a token column, a row column
    /// and an optional row column each refused when one entry is missing.
    #[test]
    fn a_column_that_disagrees_with_its_count_is_refused() {
        let mut short_tokens = verification();
        short_tokens.columns.rows.cache_positions.pop();
        assert!(refusal(&short_tokens).contains("cache_positions"));

        let mut short_rows = verification();
        short_rows.columns.slots.pop();
        assert!(refusal(&short_rows).contains("slots"));

        let mut short_penalties = verification();
        short_penalties.columns.penalties = vec![true; 2];
        assert!(refusal(&short_penalties).contains("penalties"));
    }

    /// A call's rows run on its slot and belong to it alone: the device gathers a row's tables and
    /// state, and commits, by the row's slot, while a call's writes are checked against the
    /// call's.
    #[test]
    fn a_row_or_a_commit_on_another_slot_than_its_call_s_is_refused() {
        let mut moved = verification();
        moved.columns.slots[1] = 2;
        assert!(refusal(&moved).contains("row 1 of call 0 on slot 1 runs on slot 2"));

        let mut shared = verification();
        shared.columns.rows.calls[1].rows = 1..3;
        assert!(refusal(&shared).contains("row 1 belongs to two calls"));

        let mut outside = verification();
        outside.columns.rows.calls[1].rows = 2..4;
        assert!(refusal(&outside).contains("call 1 owns rows 2..4 of a batch of 3 rows"));
    }

    /// The counts must fit the shape the bucket is chosen by, and a token batch names one call
    /// row per request.
    #[test]
    fn a_batch_larger_than_its_shape_or_its_requests_is_refused() {
        let mut few_rows = verification();
        few_rows.shape.rows = 2;
        assert!(refusal(&few_rows).contains("more than its shape"));

        let mut few_tokens = verification();
        few_tokens.shape.tokens = 4;
        assert!(refusal(&few_tokens).contains("more than its shape"));

        let mut one_request = verification();
        one_request.requests.pop();
        assert!(refusal(&one_request).contains("2 call rows for 1 requests"));
    }

    /// A media batch has one row per request.
    #[test]
    fn a_media_batch_has_one_row_per_request() {
        let row = MediaRow {
            request: RequestId(3),
            slot: 1,
            conditioning: Vec::new(),
            media: Vec::new(),
            step: 0,
            steps: 0,
            seed: 1,
            width: 64,
            height: 64,
            frames: 1,
            rounds: 0,
            unit: 0,
            rank: None,
            results: vec![0, 1],
            reads: 1,
            record: None,
            call: 0,
            calls: 0,
        };
        let encode = ScheduleOutput {
            id: BatchId(5),
            group: GroupId(0),
            function: Cow::Borrowed("mux"),
            kernels: 0,
            schedule: 0,
            revision: 0,
            copy_budget: 0,
            shape: Shape::host("mux", 1, false),
            requests: vec![RequestId(3)],
            columns: Columns::default(),
            media: vec![row.clone()],
            new_slots: Vec::new(),
        };
        encode.check().unwrap();

        let mut two_rows = encode;
        two_rows.media.push(MediaRow {
            request: RequestId(4),
            ..row
        });
        assert!(refusal(&two_rows).contains("1 requests carries 2 media rows"));
    }

    /// An output responds to its batch by position: one call output per request.
    #[test]
    fn an_output_responds_to_each_request_once() {
        let batch = verification();
        let call = CallOutput {
            status: CallStatus::Ok,
            error_code: None,
            error_message: None,
            tokens: vec![5],
            committed: 1,
            token_logprobs: Vec::new(),
            prompt_logprobs: Vec::new(),
            media_output: None,
        };
        let mut output = BatchOutput {
            calls: vec![call.clone(), call],
            ..BatchOutput::default()
        };
        output.check(&batch).unwrap();

        output.calls.pop();
        assert!(output.check(&batch).is_err());
    }

    #[test]
    fn query_offsets_and_vision_bounds_are_validated() {
        let mut bad_len = verification();
        bad_len.columns.rows.query_offsets.pop();
        assert!(refusal(&bad_len).contains("query_offsets"));

        let mut decreasing = verification();
        decreasing.columns.rows.query_offsets = vec![0, 4, 2, 5];
        assert!(refusal(&decreasing).contains("query_offsets"));

        let mut past_tokens = verification();
        past_tokens.columns.rows.query_offsets = vec![0, 2, 4, 6];
        assert!(refusal(&past_tokens).contains("query_offsets"));

        let mut bad_vision_encoded = verification();
        bad_vision_encoded.columns.vision.push(VisionRows {
            token: 0,
            rows: 3,
            skip: 2,
            encoded: 4,
            start: 0,
            image: Arc::from([]),
        });
        assert!(refusal(&bad_vision_encoded).contains("vision block"));

        let mut bad_vision_tokens = verification();
        bad_vision_tokens.columns.vision.push(VisionRows {
            token: 4,
            rows: 2,
            skip: 0,
            encoded: 2,
            start: 0,
            image: Arc::from([]),
        });
        assert!(refusal(&bad_vision_tokens).contains("vision block"));

        // Empty dealt placement degrades safely without panicking.
        let empty = Placement::Dealt {
            block: "decode".to_owned(),
            ranks: Vec::new(),
            per_rank: 1,
        };
        assert_eq!(empty.dealt(0), 0);
        assert!(empty.computing(Some(0)).is_empty());
    }

    #[test]
    fn step_mode_enum_preserves_predicate_algebra_labels_and_ordering() {
        let modes = [
            (
                StepMode::Default,
                (false, false, false, false, false, false, false),
                "f",
            ),
            (
                StepMode::ExpertJoin,
                (false, false, false, false, false, false, true),
                "f",
            ),
            (
                StepMode::Host,
                (false, false, false, true, false, false, false),
                "f",
            ),
            (
                StepMode::HostDealt,
                (false, false, false, true, true, false, false),
                "f",
            ),
            (
                StepMode::PrefillOutput,
                (false, false, true, false, false, false, false),
                "f_output",
            ),
            (
                StepMode::DecodeSampled,
                (false, false, true, false, false, true, false),
                "f_sampled",
            ),
            (
                StepMode::PrefillScored,
                (false, true, true, false, false, false, false),
                "f_scored",
            ),
            (
                StepMode::PrefillWrite,
                (true, false, false, false, false, false, false),
                "f_write",
            ),
            (
                StepMode::PrefillGreedy,
                (true, false, true, false, false, false, false),
                "f_greedy",
            ),
            (
                StepMode::DecodeGreedy,
                (true, false, true, false, false, true, false),
                "f_greedy",
            ),
        ];

        for (mode, expected, label) in modes {
            let actual = (
                mode.is_greedy(),
                mode.is_scores(),
                mode.has_outputs(),
                mode.is_host(),
                mode.is_dealt(),
                mode.is_progress(),
                mode.is_join(),
            );
            assert_eq!(actual, expected, "predicates for {mode:?}");
            assert_eq!(mode.label("f"), label, "label for {mode:?}");
            let encoded = service::msgpack::encode(&mode).expect("encode StepMode");
            let decoded: StepMode = service::msgpack::decode(&encoded).expect("decode StepMode");
            assert_eq!(decoded, mode);
        }
        assert!(
            modes
                .windows(2)
                .all(|pair| pair[0].0 < pair[1].0 && pair[0].1 < pair[1].1),
            "enum Ord matches lexicographic (greedy, scores, outputs, host, dealt, progress, join)"
        );
    }
}
