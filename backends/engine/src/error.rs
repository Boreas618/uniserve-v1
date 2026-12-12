//! Shared error, completion, and runner-identifier primitives of the engine.
//!
//! Lower layers (`parallel`, `profiling`, `storage`, `runner`) fail with [`Error`] and coordinate
//! asynchronous host work through [`Completion`] and [`Status`] without depending on the worker
//! thread (`crate::worker`). `crate::worker` re-exports [`Error`], [`Result`] and [`Status`] at
//! their public paths; `crate::runner` re-exports [`RunnerId`].

use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::time::{Duration, Instant};

use service::lock;

use crate::batch::ErrorCode;

/// The worker's name for one runner of its device.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub struct RunnerId(pub u32);

/// A failure a [`Submission`](crate::worker::completion::Submission) reports: the worker's own
/// [`Error`] in every submission this crate completes, which a reader may downcast to; a peer's
/// failure arrives as one too.
pub(crate) type Fault = dyn std::error::Error + Send + Sync;

/// What an operation of the worker failed with.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    /// A socket, thread, shared-memory object or peer exchange failed, or a
    /// peer sent what its protocol does not allow. `source` is the error that
    /// caused it, when one did.
    #[error("{what}")]
    Transport {
        /// What failed.
        what: String,
        /// The failure that caused it.
        #[source]
        source: Option<Box<dyn std::error::Error + Send + Sync>>,
    },
    /// A CUDA driver or NCCL call failed.
    #[error(transparent)]
    Cuda(#[from] platform::Error),
    /// An operator's launch, a kernel's load, or a refusal of the device backend outside a tensor
    /// operation (a context, an allocation, a copy) failed.
    #[error(transparent)]
    Ops(#[from] ops::Error),
    /// Checkpoint reading, adapter fusion, or weight conversion/publication failed.
    #[error(transparent)]
    Weights(#[from] weights::Error),
    /// The media encoders or the muxer refused: a raster or a track the codecs cannot take, or an
    /// assembly that is not complete. The class is the media crate's own, kept whole so a caller
    /// can tell a refused request from a codec failure.
    #[error(transparent)]
    Media(#[from] media::Error),
    #[error("{0}")]
    Invalid(String),
    #[error("{0}")]
    State(&'static str),
    #[error("{0}")]
    Resource(&'static str),
    #[error("{0}")]
    Unsupported(String),
    #[error("{0}")]
    Invariant(String),
    /// An unrecoverable fault (such as a partial VMM unmap divergence on a local or peer rank)
    /// that leaves live mappings and pool metadata diverged; callers must fail the engine rather
    /// than rolling back or continuing.
    #[error("{0}")]
    Fatal(String),
    /// A Storage Server or peer-relayed GPU quota refusal (`storage::protocol::ErrorKind::Quota`).
    #[error("{0}")]
    Quota(String),
    /// A dual-arena subregion cannot give segments back now: its peer subregion still maps
    /// handles the subregion owns (`hlse_core::dual_pool::DualPoolRule::BorrowedByPeer`).
    /// Nothing was unmapped, and the same give-back is possible once the peer returned them.
    #[error("{0}")]
    PeerBorrowed(String),
    /// A library, module or value does not satisfy the interface it is used
    /// under: a missing descriptor, a kernel whose metadata contradicts its
    /// launch, a module path that names no file.
    #[error("{0}")]
    Interface(String),
    /// A failure as it happened, with the work in flight when it was taken.
    ///
    /// A device fault arrives at the control thread with a batch number and nothing else, and the
    /// device thread is the only owner of what it was doing: the bucket, its rows and the operator
    /// whose launch was issued. That work travels here, inside the error, so every report of the
    /// failure - the device's own line, the submission's result, the main process's reason - names
    /// it without any of them having to reach back for state that is gone by then.
    ///
    /// The wrapper is transparent: an illegal address is still a driver failure and its kind is
    /// still the inner error's, so classification does not change by being namable.
    #[error("{error} (in flight: {activity})")]
    InFlight {
        /// The work in flight, as the device thread states it.
        activity: String,
        /// The failure taken while it ran.
        error: Box<Error>,
    },
    /// The failure of a batch that copies had started with or that carried page moves, and what
    /// the worker returns for them: the start of each copy, which runs on and is reported by its
    /// own `Finish` (`crate::worker`, "Copies"), and the `Moved` of each move. It reports and
    /// classifies as the batch's failure.
    #[error("{error}")]
    Copies {
        /// The batch's failure.
        error: Box<Error>,
        /// The start of each copy that started with the batch (its `Finish`, neither applied nor
        /// stamped), and the `Moved` of each move it carried, stamped with the batch's group and
        /// number, returned once the device has passed what the batch issued.
        finished: Vec<storage::runtime::Request>,
    },
    /// A failure every party of one operation observes: the result of a read,
    /// the state of a pool or an export that several owners consult. It
    /// reports and classifies as the failure it shares.
    #[error(transparent)]
    Shared(Arc<Fault>),
    /// A batch aborted cleanly at the cross-host Phase-1 prepare barrier before entering copies or
    /// collectives because another participating rank failed preparation or disconnected.
    ///
    /// This is a secondary abort rather than a primary failure: joining across the group prefers
    /// the triggering rank's primary error (fatal or non-fatal), and fails closed if no rank
    /// reported a recoverable primary cause.
    #[error("{reason}")]
    PrepareAborted { reason: String },
    /// A failure attributed to a specific rank within a worker group while keeping the underlying
    /// error's classification and copy completions intact.
    #[error("rank {rank}: {error}")]
    AtRank { rank: u32, error: Box<Error> },
    /// A structured failure reported by a remote peer engine process, preserving its protocol
    /// classification (`code`, `fatal`) and originating `rank`.
    #[error("rank {rank}'s engine process failed the job: {message}")]
    Peer {
        rank: u32,
        code: ErrorCode,
        fatal: bool,
        quota: bool,
        message: String,
    },
}

impl Error {
    /// A transport failure without an underlying error, such as a malformed
    /// message from a peer.
    pub fn transport(what: impl Into<String>) -> Self {
        Self::Transport {
            what: what.into(),
            source: None,
        }
    }

    /// `error`, stated with the work that was in flight when it was taken.
    pub fn in_flight(activity: impl Into<String>, error: Error) -> Self {
        Self::InFlight {
            activity: activity.into(),
            error: Box::new(error),
        }
    }

    /// The starts of the copies that started with a failed batch and the `Moved` of its moves,
    /// which the batch's failure carries ([`Error::Copies`]), also inside the statement of the
    /// work in flight or a failure a submission shares. Empty for any other failure.
    pub fn finished(&self) -> &[storage::runtime::Request] {
        match self {
            Self::Copies { finished, .. } => finished,
            Self::InFlight { error, .. } | Self::AtRank { error, .. } => error.finished(),
            Self::Shared(shared) => shared.downcast_ref::<Error>().map_or(&[], Error::finished),
            _ => &[],
        }
    }

    /// Whether this error represents a partial VMM unmap/migration divergence (`PartialUnmap`) or
    /// a peer-propagated fatal VMM fault (`Error::Fatal`) after which rolling back pool metadata
    /// would expose unmapped virtual addresses.
    pub(crate) fn is_partial_unmap(&self) -> bool {
        match self {
            Self::Cuda(error) => error.is_partial_unmap(),
            Self::Fatal(_) => true,
            Self::InFlight { error, .. }
            | Self::Copies { error, .. }
            | Self::AtRank { error, .. } => error.is_partial_unmap(),
            Self::Shared(shared) => shared
                .downcast_ref::<Error>()
                .is_some_and(Error::is_partial_unmap),
            _ => false,
        }
    }

    /// Whether this error is a give-back refused because the peer dual-arena subregion still
    /// maps the handles asked back ([`Self::PeerBorrowed`]): the segments are in use now, which
    /// is neither a failure of the give-back nor the absence of anything to give back. A refusal
    /// of another host's rank keeps this class across the peer wire
    /// (`MainProcessResponseError::peer_borrowed`).
    pub(crate) fn is_peer_borrowed(&self) -> bool {
        match self {
            Self::PeerBorrowed(_) => true,
            Self::InFlight { error, .. } | Self::Copies { error, .. } => error.is_peer_borrowed(),
            Self::Shared(shared) => shared
                .downcast_ref::<Error>()
                .is_some_and(Error::is_peer_borrowed),
            _ => false,
        }
    }

    /// Whether this error represents a typed Storage Server (`storage::protocol::ErrorKind::Quota`),
    /// platform (`platform::Error::Quota`), or peer-relayed (`Error::Quota`) GPU quota refusal.
    /// Never matches substrings of human-readable messages.
    pub(crate) fn is_quota(&self) -> bool {
        match self {
            Self::Quota(_) | Self::Peer { quota: true, .. } => true,
            Self::Cuda(error) => error.is_quota(),
            Self::Transport {
                source: Some(source),
                ..
            } => quota_cause(source.as_ref()),
            Self::InFlight { error, .. }
            | Self::Copies { error, .. }
            | Self::AtRank { error, .. } => error.is_quota(),
            Self::Shared(shared) => quota_cause(shared.as_ref()),
            _ => false,
        }
    }

    /// Attaches `rank` to this error unless it already carries a more specific rank attribution.
    pub fn at_rank(self, rank: u32) -> Self {
        if self.source_rank().is_some() {
            return self;
        }
        Self::AtRank {
            rank,
            error: Box::new(self),
        }
    }

    /// The rank that originated this failure, if attributed to a specific rank.
    pub fn source_rank(&self) -> Option<u32> {
        match self {
            Self::AtRank { rank, error } => error.source_rank().or(Some(*rank)),
            Self::Peer { rank, .. } => Some(*rank),
            Self::InFlight { error, .. } | Self::Copies { error, .. } => error.source_rank(),
            Self::Shared(shared) => shared.downcast_ref::<Error>().and_then(Error::source_rank),
            _ => None,
        }
    }

    /// Whether this failure is a secondary Phase-1 prepare-barrier abort rather than a primary
    /// rank failure.
    pub fn is_prepare_aborted(&self) -> bool {
        match self {
            Self::PrepareAborted { .. } => true,
            Self::InFlight { error, .. }
            | Self::Copies { error, .. }
            | Self::AtRank { error, .. } => error.is_prepare_aborted(),
            Self::Shared(shared) => shared
                .downcast_ref::<Error>()
                .is_some_and(Error::is_prepare_aborted),
            _ => false,
        }
    }

    /// Protocol classification (`ErrorCode`) matching `CallOutput::error_code`.
    pub fn code(&self) -> ErrorCode {
        match self {
            Self::Invariant(_) => ErrorCode::InvariantViolation,
            Self::Fatal(_)
            | Self::State(_)
            | Self::Transport { .. }
            | Self::Cuda(_)
            | Self::Weights(_) => ErrorCode::FatalWorkerFailure,
            Self::Interface(_) => ErrorCode::InvalidDescriptor,
            Self::Invalid(_) => ErrorCode::InputError,
            Self::Resource(_) | Self::Quota(_) | Self::PeerBorrowed(_) => ErrorCode::ResourceError,
            Self::Unsupported(_) => ErrorCode::UnsupportedCall,
            Self::Ops(error) => ops_error_code(error),
            Self::Media(error) => match error {
                media::Error::Invalid(_) => ErrorCode::InputError,
                media::Error::Codec(_) | media::Error::Io { .. } => ErrorCode::ComputeError,
                media::Error::MissingCodec(_) | media::Error::Missing(_) => {
                    ErrorCode::UnsupportedSetup
                }
            },
            Self::PrepareAborted { .. } => ErrorCode::ComputeError,
            Self::Peer { code, .. } => *code,
            Self::InFlight { error, .. }
            | Self::Copies { error, .. }
            | Self::AtRank { error, .. } => error.code(),
            Self::Shared(shared) => shared
                .downcast_ref::<Error>()
                .map_or(ErrorCode::FatalWorkerFailure, Error::code),
        }
    }

    /// Whether this failure leaves the worker or group unsafe to serve further batches.
    ///
    /// Returns `false` only for recoverable pre-execution refusals (`Invalid`, `Resource`,
    /// `Unsupported`, recoverable `Media`, non-fatal `Peer`, or secondary `PrepareAborted`);
    /// every invariant violation, fatal VMM fault, device/CUDA/ops/state/transport/interface/
    /// weights failure returns `true`.
    pub fn is_fatal(&self) -> bool {
        match self {
            Self::Invariant(_)
            | Self::Fatal(_)
            | Self::State(_)
            | Self::Transport { .. }
            | Self::Cuda(_)
            | Self::Weights(_)
            | Self::Interface(_)
            | Self::Ops(_) => true,
            Self::Invalid(_)
            | Self::Resource(_)
            | Self::Quota(_)
            | Self::PeerBorrowed(_)
            | Self::Unsupported(_) => false,
            Self::Media(error) => matches!(error, media::Error::Missing(_)),
            Self::PrepareAborted { .. } => false,
            Self::Peer { code, fatal, .. } => *fatal || code.fatal(),
            Self::InFlight { error, .. }
            | Self::Copies { error, .. }
            | Self::AtRank { error, .. } => error.is_fatal(),
            Self::Shared(shared) => shared.downcast_ref::<Error>().is_none_or(Error::is_fatal),
        }
    }
    /// A transport failure `source` caused while the worker was doing
    /// `what`.
    pub fn transport_source(
        what: impl Into<String>,
        source: impl std::error::Error + Send + Sync + 'static,
    ) -> Self {
        Self::Transport {
            what: what.into(),
            source: Some(Box::new(source)),
        }
    }

    /// Whether this failure represents transient GPU/storage memory pressure (CUDA out-of-memory,
    /// storage quota refusal, or temporary resource exhaustion) rather than a deterministic
    /// non-capturable shape or driver incompatibility.
    ///
    /// Cold-bucket capture uses this to distinguish transient OOM—which should reclaim deferred
    /// releases / graph memory pools and remain retryable on future hits—from permanent capture
    /// incompatibilities that write a per-generation tombstone.
    pub fn is_transient_memory_pressure(&self) -> bool {
        match self {
            Self::Quota(_) | Self::Peer { quota: true, .. } => true,
            Self::Cuda(err) => platform_error_is_transient_memory_pressure(err),
            Self::Ops(err) => ops_error_is_transient_memory_pressure(err),
            Self::Weights(err) => weights_error_is_transient_memory_pressure(err),
            Self::Resource(_) => true,
            Self::Transport {
                source: Some(source),
                ..
            } => quota_cause(source.as_ref()),
            Self::InFlight { error, .. }
            | Self::Copies { error, .. }
            | Self::AtRank { error, .. } => error.is_transient_memory_pressure(),
            Self::Shared(shared) => dyn_error_is_transient_memory_pressure(shared.as_ref()),
            _ => false,
        }
    }
}

pub(crate) fn platform_error_is_transient_memory_pressure(error: &platform::Error) -> bool {
    error.is_out_of_memory() || error.is_quota()
}

/// Recursively inspects a typed [`ops::Error`] chain (`Platform`, `Launch`, `Break`, `Tensor`,
/// `Range`, `Probe`) for transient CUDA OOM or storage quota pressure without string matching.
pub(crate) fn ops_error_is_transient_memory_pressure(error: &ops::Error) -> bool {
    match error {
        ops::Error::Platform(err) => platform_error_is_transient_memory_pressure(err),
        ops::Error::Launch { source, .. } => ops_error_is_transient_memory_pressure(source),
        ops::Error::Break(source)
        | ops::Error::Range { source, .. }
        | ops::Error::Probe(source) => dyn_error_is_transient_memory_pressure(source.as_ref()),
        ops::Error::Tensor(err) => tensor_error_is_transient_memory_pressure(err),
        _ => false,
    }
}

pub(crate) fn weights_error_is_transient_memory_pressure(error: &weights::Error) -> bool {
    match error {
        weights::Error::Ops(err) => ops_error_is_transient_memory_pressure(err),
        weights::Error::Tensor(err) => tensor_error_is_transient_memory_pressure(err),
        _ => false,
    }
}

fn tensor_error_is_transient_memory_pressure(error: &tensor::Error) -> bool {
    match error {
        tensor::Error::WithBacktrace { inner, .. } | tensor::Error::Context { inner, .. } => {
            tensor_error_is_transient_memory_pressure(inner)
        }
        tensor::Error::Backend(source)
        | tensor::Error::WrappedContext {
            wrapped: source, ..
        } => dyn_error_is_transient_memory_pressure(source.as_ref()),
        _ => false,
    }
}

fn dyn_error_is_transient_memory_pressure(error: &(dyn std::error::Error + 'static)) -> bool {
    let mut current: Option<&(dyn std::error::Error + 'static)> = Some(error);
    while let Some(err) = current {
        if let Some(engine_err) = err.downcast_ref::<Error>() {
            return engine_err.is_transient_memory_pressure();
        }
        if let Some(ops_err) = err.downcast_ref::<ops::Error>() {
            return ops_error_is_transient_memory_pressure(ops_err);
        }
        if let Some(platform_err) = err.downcast_ref::<platform::Error>() {
            return platform_error_is_transient_memory_pressure(platform_err);
        }
        if let Some(weights_err) = err.downcast_ref::<weights::Error>() {
            return weights_error_is_transient_memory_pressure(weights_err);
        }
        if let Some(tensor_err) = err.downcast_ref::<tensor::Error>() {
            return tensor_error_is_transient_memory_pressure(tensor_err);
        }
        current = err.source();
    }
    false
}

pub type Result<T> = std::result::Result<T, Error>;

/// Maps a device-operator error to the engine's protocol [`ErrorCode`] vocabulary.
fn ops_error_code(error: &ops::Error) -> ErrorCode {
    match error {
        ops::Error::Platform(_) => ErrorCode::FatalWorkerFailure,
        ops::Error::MissingKernel { .. }
        | ops::Error::MissingModule { .. }
        | ops::Error::KernelForm { .. }
        | ops::Error::Metadata(_)
        | ops::Error::Signature { .. }
        | ops::Error::Unsupported { .. } => ErrorCode::UnsupportedSetup,
        ops::Error::OutOfMemory { .. }
        | ops::Error::Shadow { .. }
        | ops::Error::InputBufferExhausted { .. } => ErrorCode::ResourceError,
        ops::Error::NoContext { .. } | ops::Error::NoInputBuffer => ErrorCode::InvariantViolation,
        ops::Error::Launch { source, .. } => ops_error_code(source),
        _ => ErrorCode::ComputeError,
    }
}

/// A tensor operation's failure recovers any typed `ops::Error` the tensor library carried boxed.
impl From<tensor::Error> for Error {
    fn from(error: tensor::Error) -> Self {
        Self::Ops(ops::Error::from(error))
    }
}

/// A batch or a frame the protocol's own checks refuse (`ipc`) is one this worker cannot serve.
impl From<crate::batch::ValidationError> for Error {
    fn from(error: crate::batch::ValidationError) -> Self {
        Self::Invalid(error.reason().to_owned())
    }
}

/// Returns `other` when it represents a fatal partial-unmap fault ([`Error::is_partial_unmap`])
/// and `primary` does not, or when `primary` is only a give-back the peer subregion borrows
/// from ([`Error::is_peer_borrowed`]) and `other` is a failure; otherwise keeps `primary`. A
/// refusal that merely states segments as in use never hides another rank's failure.
pub(crate) fn prefer_fatal(primary: Error, other: Error) -> Error {
    let other_is_fatal = !primary.is_partial_unmap() && other.is_partial_unmap();
    let other_is_the_failure = primary.is_peer_borrowed() && !other.is_peer_borrowed();

    if other_is_fatal || other_is_the_failure {
        other
    } else {
        primary
    }
}

/// Merges `error` into `slot`, ensuring a fatal partial-unmap fault ([`Error::is_partial_unmap`])
/// overrides any earlier non-fatal error so multi-rank or cross-host aggregation never masks an
/// unrecoverable VMM divergence.
pub(crate) fn merge_error(slot: &mut Option<Error>, error: Error) {
    match slot.take() {
        Some(existing) => *slot = Some(prefer_fatal(existing, error)),
        None => *slot = Some(error),
    }
}

/// Builds the combined error returned when rolling back after a failure also fails, preserving
/// [`Error::Fatal`] whenever either the primary failure or any rollback failure represents a
/// partial VMM unmap divergence (`fatal == true`).
pub(crate) fn rollback_error(fatal: bool, message: String) -> Error {
    if fatal {
        Error::Fatal(message)
    } else {
        Error::Invariant(message)
    }
}

/// Whether `error`'s causal chain carries an engine [`Error::is_partial_unmap`] or
/// [`platform::Error::is_partial_unmap`] partial-unmap divergence.
pub(crate) fn has_partial_unmap(error: &anyhow::Error) -> bool {
    error.chain().any(|cause| {
        cause
            .downcast_ref::<Error>()
            .is_some_and(Error::is_partial_unmap)
            || cause
                .downcast_ref::<platform::Error>()
                .is_some_and(platform::Error::is_partial_unmap)
    })
}

/// Whether `error`'s causal chain carries a give-back refused because the peer dual-arena
/// subregion still maps the handles asked back ([`Error::is_peer_borrowed`]).
pub(crate) fn has_peer_borrowed(error: &anyhow::Error) -> bool {
    error.chain().any(|cause| {
        cause
            .downcast_ref::<Error>()
            .is_some_and(Error::is_peer_borrowed)
    })
}

/// Whether `error`'s causal chain carries a typed [`Error::is_quota`],
/// [`platform::Error::is_quota`], or [`storage::protocol::ErrorKind::Quota`] refusal.
pub(crate) fn has_quota(error: &anyhow::Error) -> bool {
    quota_cause(error.as_ref())
}

fn quota_cause(mut cause: &(dyn std::error::Error + 'static)) -> bool {
    loop {
        if let Some(engine) = cause.downcast_ref::<Error>() {
            return engine.is_quota();
        }
        if let Some(platform) = cause.downcast_ref::<platform::Error>() {
            return platform.is_quota();
        }
        if matches!(
            cause.downcast_ref::<storage::Error>(),
            Some(storage::Error::Server {
                kind: storage::protocol::ErrorKind::Quota,
                ..
            })
        ) {
            return true;
        }
        let Some(source) = cause.source() else {
            return false;
        };
        cause = source;
    }
}

/// `error` and each of its sources, joined by `: `: the message of a failure
/// whose cause travels as its source.
pub(crate) fn report(error: &dyn std::error::Error) -> String {
    let mut message = error.to_string();
    let mut source = error.source();
    while let Some(cause) = source {
        message.push_str(": ");
        message.push_str(&cause.to_string());
        source = cause.source();
    }
    message
}

/// How an operation of the worker ended.
///
/// Storage a device addressed is released only on a success: a failure or a cancellation does
/// not establish that the device stopped addressing it. `E` is the failure's type: the worker's
/// own error for a host task, a [`Fault`] for a submission.
#[derive(Debug)]
pub enum Status<T = (), E: ?Sized = Error> {
    /// The operation completed with its value.
    Success(T),
    /// The operation failed.
    Failed(Arc<E>),
    /// The operation was cancelled before it completed.
    Cancelled,
}

impl<T: Clone, E: ?Sized> Clone for Status<T, E> {
    fn clone(&self) -> Self {
        match self {
            Self::Success(value) => Self::Success(value.clone()),
            Self::Failed(error) => Self::Failed(Arc::clone(error)),
            Self::Cancelled => Self::Cancelled,
        }
    }
}

/// One completion shared by an operation and its waiters: its status, recorded once, the
/// waiters it wakes and the callbacks it returns for dispatch.
///
/// `C` is the callback type (such as a [`Waker`]), `T` the operation's value and `E` its failure.
/// Completing an operation returns its callbacks, so its owner dispatches them after it released
/// its own lock.
pub(crate) struct Completion<C, T = (), E: ?Sized = Error> {
    state: Mutex<CompletionState<C, T, E>>,
    /// Signalled when the status lands, so a waiter sleeps instead of polling.
    ready: Condvar,
}

struct CompletionState<C, T, E: ?Sized> {
    status: Option<Status<T, E>>,
    callbacks: Vec<C>,
}

impl<C, T, E: ?Sized> Default for Completion<C, T, E> {
    fn default() -> Self {
        Self {
            state: Mutex::new(CompletionState {
                status: None,
                callbacks: Vec::new(),
            }),
            ready: Condvar::new(),
        }
    }
}

impl<C, T: Clone, E: ?Sized> Completion<C, T, E> {
    fn state(&self) -> MutexGuard<'_, CompletionState<C, T, E>> {
        // No code mutates the state partially under the lock, so a panicking holder cannot leave
        // an operation half completed.
        lock(&self.state)
    }

    /// The status, once the operation ended.
    pub(crate) fn status(&self) -> Option<Status<T, E>> {
        self.state().status.clone()
    }

    /// Waits for the operation's status.
    pub(crate) fn wait(&self) -> Status<T, E> {
        let mut state = self.state();
        loop {
            if let Some(status) = &state.status {
                return status.clone();
            }
            state = service::wait(&self.ready, state);
        }
    }

    /// Waits at most `timeout` for the status; `Duration::ZERO` is a look.
    pub(crate) fn wait_timeout(&self, timeout: Duration) -> Option<Status<T, E>> {
        let deadline = Instant::now() + timeout;
        let mut state = self.state();
        while state.status.is_none() {
            let left = deadline.saturating_duration_since(Instant::now());
            if left.is_zero() {
                return None;
            }
            state = service::wait_timeout(&self.ready, state, left).0;
        }
        state.status.clone()
    }

    /// Registers a callback, or returns it for immediate dispatch when the operation ended.
    pub(crate) fn subscribe(&self, callback: C) -> Option<C> {
        let mut state = self.state();
        if state.status.is_some() {
            return Some(callback);
        }
        state.callbacks.push(callback);
        None
    }

    /// Records `status` when the operation has none yet, wakes every waiter, and returns the
    /// callbacks to run; `None` when a status was already recorded, which this one does not
    /// replace.
    pub(crate) fn settle(&self, status: Status<T, E>) -> Option<Vec<C>> {
        let mut state = self.state();
        if state.status.is_some() {
            return None;
        }
        state.status = Some(status);
        let callbacks = std::mem::take(&mut state.callbacks);
        drop(state);
        self.ready.notify_all();
        Some(callbacks)
    }
}

/// What a completion calls once its status lands.
///
/// It runs on the thread that completed the operation (a device's worker thread, a peer
/// link's thread), so it must only signal: wake a waiter, never do the waiter's work.
pub(crate) type Waker = Arc<dyn Fn() + Send + Sync>;

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::thread;

    use super::*;

    #[test]
    fn a_subscriber_racing_completion_is_notified_exactly_once() -> Result<()> {
        for _ in 0..64 {
            let completion = Completion::<Waker>::default();
            let calls = Arc::new(AtomicUsize::new(0));
            let observer: Waker = {
                let calls = Arc::clone(&calls);
                Arc::new(move || {
                    calls.fetch_add(1, Ordering::Relaxed);
                })
            };

            thread::scope(|scope| -> Result<()> {
                let subscriber = scope.spawn(|| {
                    if let Some(observer) = completion.subscribe(observer) {
                        observer();
                    }
                });
                for observer in completion.settle(Status::Success(())).unwrap_or_default() {
                    observer();
                }
                subscriber
                    .join()
                    .map_err(|_| Error::State("subscriber panicked"))
            })?;

            assert_eq!(calls.load(Ordering::Relaxed), 1);
            assert!(matches!(completion.status(), Some(Status::Success(()))));
            assert!(completion.settle(Status::Cancelled).is_none());
        }
        Ok(())
    }

    #[test]
    fn a_failure_and_a_cancellation_are_done_and_not_succeeded() -> Result<()> {
        let failed = Completion::<Waker>::default();
        assert!(failed.status().is_none());
        let error = Error::transport("device completion unknown");
        assert!(failed.settle(Status::Failed(Arc::new(error))).is_some());
        let Some(Status::Failed(error)) = failed.status() else {
            return Err(Error::State("the producer error was lost"));
        };
        assert!(error.to_string().contains("device completion unknown"));

        let cancelled = Completion::<Waker>::default();
        assert!(cancelled.settle(Status::Cancelled).is_some());
        assert!(matches!(cancelled.status(), Some(Status::Cancelled)));
        assert!(cancelled.settle(Status::Success(())).is_none());
        Ok(())
    }

    #[test]
    fn transient_memory_pressure_distinguishes_oom_and_quota_from_permanent_errors() {
        let cuda_oom = Error::Cuda(platform::Error::Driver {
            call: "cuGraphInstantiateWithFlags",
            code: 2,
            name: "CUDA_ERROR_OUT_OF_MEMORY",
            message: "out of memory",
        });
        assert!(cuda_oom.is_transient_memory_pressure());
        assert!(Error::in_flight("cold capture", cuda_oom).is_transient_memory_pressure());

        let quota = Error::Cuda(platform::Error::Quota("headroom exhausted".into()));
        assert!(quota.is_transient_memory_pressure());
        assert!(Error::Quota("peer quota refusal".into()).is_transient_memory_pressure());

        let ops_oom = Error::Ops(ops::Error::Platform(platform::Error::Quota(
            "workspace quota".into(),
        )));
        assert!(ops_oom.is_transient_memory_pressure());
        assert!(Error::Resource("temporary scratchpool full").is_transient_memory_pressure());

        // Nested `ops::Error::Launch`, `ops::Error::Break`, `ops::Error::Tensor`, and
        // `weights::Error::Ops` chains produced by `ops::dispatch::call` and Wasm model forwards
        // must be unwrapped recursively without string matching.
        let launch_oom = Error::Ops(ops::Error::Launch {
            operator: std::borrow::Cow::Borrowed("attention"),
            key: "flashinfer/prefill".into(),
            source: Box::new(ops::Error::Platform(platform::Error::Driver {
                call: "cuMemCreate",
                code: 2,
                name: "CUDA_ERROR_OUT_OF_MEMORY",
                message: "out of memory",
            })),
        });
        assert!(launch_oom.is_transient_memory_pressure());

        let weights_ops_oom = Error::Weights(weights::Error::Ops(ops::Error::Launch {
            operator: std::borrow::Cow::Borrowed("gemm"),
            key: "cutlass/fp8".into(),
            source: Box::new(ops::Error::Platform(platform::Error::Quota(
                "scratch quota".into(),
            ))),
        }));
        assert!(weights_ops_oom.is_transient_memory_pressure());

        let break_oom = Error::Ops(ops::Error::Break(Box::new(ops::Error::Platform(
            platform::Error::Quota("graph break quota".into()),
        ))));
        assert!(break_oom.is_transient_memory_pressure());

        let tensor_oom = Error::Ops(ops::Error::Tensor(tensor::Error::Backend(Box::new(
            ops::Error::Platform(platform::Error::Quota("tensor backend quota".into())),
        ))));
        assert!(tensor_oom.is_transient_memory_pressure());

        let weights_tensor_oom = Error::Weights(weights::Error::Tensor(tensor::Error::Backend(
            Box::new(platform::Error::Quota("weights tensor quota".into())),
        )));
        assert!(weights_tensor_oom.is_transient_memory_pressure());

        // Nested non-OOM `Launch` / `Weights` errors must NOT be misclassified as transient.
        let launch_unsupported = Error::Ops(ops::Error::Launch {
            operator: std::borrow::Cow::Borrowed("attention"),
            key: "flashinfer/prefill".into(),
            source: Box::new(ops::Error::Unsupported {
                operation: "attention",
                reason: "unsupported head dim".into(),
            }),
        });
        assert!(!launch_unsupported.is_transient_memory_pressure());
        assert!(
            !Error::Weights(weights::Error::Unsupported(
                "out of memory string must not trigger substring matching".into()
            ))
            .is_transient_memory_pressure()
        );
        assert!(
            !Error::Ops(ops::Error::OutOfMemory {
                needed: 1024,
                used: 512,
                capacity: 512,
            })
            .is_transient_memory_pressure()
        );

        let shared_oom = Error::Shared(Arc::new(Error::Resource("shared oom")));
        assert!(shared_oom.is_transient_memory_pressure());

        // Non-capturable and invalid errors must NOT be classified as transient memory pressure.
        assert!(!Error::Invalid("unsupported shape".into()).is_transient_memory_pressure());
        assert!(!Error::Unsupported("dynamic control flow".into()).is_transient_memory_pressure());
        assert!(
            !Error::Cuda(platform::Error::Capturing {
                call: "cuStreamSynchronize"
            })
            .is_transient_memory_pressure()
        );
        assert!(
            !Error::Cuda(platform::Error::Driver {
                call: "cuStreamEndCapture",
                code: 901,
                name: "CUDA_ERROR_STREAM_CAPTURE_INVALIDATED",
                message: "invalidated",
            })
            .is_transient_memory_pressure()
        );
    }

    #[test]
    fn quota_classification_is_strictly_typed_and_never_matches_substrings() {
        let local_storage_quota = Error::transport_source(
            "allocating segment",
            storage::Error::Server {
                kind: storage::protocol::ErrorKind::Quota,
                message: "opaque deferral reason".to_owned(),
            },
        );
        assert!(local_storage_quota.is_quota());
        assert!(has_quota(&anyhow::Error::new(local_storage_quota)));

        let peer_quota = Error::Quota("opaque peer deferral".to_owned());
        assert!(peer_quota.is_quota());
        assert!(has_quota(&anyhow::Error::new(peer_quota)));

        let platform_quota = Error::Cuda(platform::Error::Quota("opaque platform limit".into()));
        assert!(platform_quota.is_quota());
        assert!(has_quota(&anyhow::Error::new(platform_quota)));

        // Untyped transport errors containing "quota"/"Quota"/"deferred while" MUST NOT be
        // misclassified as quota refusals.
        let untyped_text = Error::transport("peer quota Quota deferred while measurement window");
        assert!(!untyped_text.is_quota());
        assert!(!has_quota(&anyhow::Error::new(untyped_text)));

        let non_quota_storage = Error::transport_source(
            "allocating segment",
            storage::Error::Server {
                kind: storage::protocol::ErrorKind::Invalid,
                message: "quota text in invalid error".to_owned(),
            },
        );
        assert!(!non_quota_storage.is_quota());
    }

    #[test]
    fn a_give_back_the_peer_subregion_borrows_from_is_told_apart_from_a_failed_one() {
        let refusal = "DualPool refused Detach(Immutable, keep_owned=25): BorrowedByPeer";

        let borrowed = Error::PeerBorrowed(refusal.to_owned());
        assert!(borrowed.is_peer_borrowed());
        assert!(!borrowed.is_partial_unmap());

        let shared = Error::Shared(std::sync::Arc::new(Error::PeerBorrowed(refusal.to_owned())));
        assert!(shared.is_peer_borrowed());

        // The class is the variant: the same text in another error is a failure.
        assert!(!Error::Invalid(refusal.to_owned()).is_peer_borrowed());
        assert!(!Error::transport(refusal).is_peer_borrowed());

        assert!(has_peer_borrowed(&anyhow::Error::new(Error::PeerBorrowed(
            refusal.to_owned()
        ))));
        assert!(!has_peer_borrowed(&anyhow::Error::new(Error::Invalid(
            refusal.to_owned()
        ))));
    }

    #[test]
    fn another_rank_s_failure_is_not_hidden_by_a_borrowed_give_back() {
        let borrowed = || Error::PeerBorrowed("the peer subregion maps the tail".to_owned());
        let failed = || Error::Invalid("the Storage Server refused the release".to_owned());

        // Whichever rank answers first, the merged outcome is the failure.
        let mut merged = None;
        merge_error(&mut merged, borrowed());
        merge_error(&mut merged, failed());
        assert!(!merged.unwrap().is_peer_borrowed());

        let mut merged = None;
        merge_error(&mut merged, failed());
        merge_error(&mut merged, borrowed());
        assert!(!merged.unwrap().is_peer_borrowed());

        // Ranks that all keep borrowed segments merge into the same class.
        let mut merged = None;
        merge_error(&mut merged, borrowed());
        merge_error(&mut merged, borrowed());
        assert!(merged.unwrap().is_peer_borrowed());
    }
}
