//! How an operation of the worker ended, the completion its waiters share, and the submission of
//! a job to the workers.
//!
//! An operation ends with a [`Status`] and is waited for through a [`Completion`]. A job submitted to a worker, or to every rank of a
//! worker group, is waited for through a [`Submission`], which completes with what the job returns:
//! the batch's output, and the requests the workers hand back for the buffer pool's submission
//! queue (the requests a stamp applied, each with the group's stamp, and the `Finish` of each copy
//! a batch ran).
//!
//! Nothing here waits by polling: a waiter sleeps on a condition variable, and a [`Waker`] is
//! called once a status lands.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use hlse_core::executor::Word;
use platform::{Completed, Event};
use serde::{Deserialize, Serialize};
use service::lock;
use storage::QueuePair;
use storage::runtime::{GroupId, Request};

use crate::batch::{BatchOutput, CallStatus};
pub use crate::error::Status;
pub(crate) use crate::error::{Completion, Fault, Waker};
use crate::error::{Error, Result};

/// A submission's number within the queue or the peer link that made it.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub(crate) struct SubmissionId(pub u64);

/// What the caller of a job holds until the job ended, on one rank or on every rank of a worker
/// group.
///
/// A job's submission completes once its worker has performed the job's work and the device
/// has completed it (the worker waits on its stream's work before it posts a job), with what
/// the job returns: a batch's [`BatchOutput`] and the `Finish` of each copy it ran; a stamp's
/// requests, each stamped; nothing for any other job. A group's submission joins the submissions
/// of its ranks ([`Submission::joined`]): it completes when every rank's did.
pub struct Submission {
    id: SubmissionId,
    state: Arc<SubmissionState>,
    /// The same job on the other ranks of the group: the submission completes when they all did.
    peers: Vec<Submission>,
}

/// The completion state of one submission, which the worker's queue or a peer link completes.
#[derive(Default)]
pub(crate) struct SubmissionState {
    /// The submission's own status, which `Completion` records once and waits on.
    completion: Completion<Waker, (BatchOutput, Vec<Request>), Fault>,
}

impl Submission {
    /// A submission waiting for its job's completion, with the state the worker's queue or a
    /// peer link completes.
    pub(crate) fn pending(id: SubmissionId) -> (Self, Arc<SubmissionState>) {
        let state = Arc::new(SubmissionState::default());
        (
            Self {
                id,
                state: Arc::clone(&state),
                peers: Vec::new(),
            },
            state,
        )
    }

    /// This submission and the same job's on `peers`, the other ranks of its group, as one.
    ///
    /// The ranks of a group run one job together, so it has ended when every one of them ended.
    /// The joined status is this submission's, with three exceptions: a peer's failure replaces
    /// it, because a rank that failed leaves the others' output without its part; a call a peer
    /// that ran the batch responded as failed fails, because the rows a call advances may be
    /// shared among the ranks that run it (a decode round's shares, a video encode's units in
    /// each process); and the requests the ranks return are joined, one per request, each with
    /// its stamps joined (the largest stamp each group states, the group's stamp being the
    /// largest over its ranks) and, for a `Finish`, the copy failed when it failed on any rank.
    /// Ranks that return different requests fail the joined status.
    #[must_use]
    pub(crate) fn joined(mut self, peers: Vec<Submission>) -> Self {
        self.peers = peers;
        self
    }

    /// Waits until the submission completed and returns its status.
    ///
    /// Short-circuits immediately if this submission or any earlier peer fails or is cancelled
    /// without carrying stamped copy/move completions (`Error::Copies`), avoiding blocking
    /// indefinitely on a faulted peer rank. When a failure carries stamped copy/move completions
    /// (`Error::finished`), waits for every remaining peer so the group's watermark covers every
    /// stamp before the caller submits those completions.
    pub(crate) fn wait(&self) -> Status<(BatchOutput, Vec<Request>), Fault> {
        let own = self.state.completion.wait();
        let Status::Success((mut output, mut requests)) = own else {
            if carries_finished(&own) {
                for peer in &self.peers {
                    let _ = peer.wait();
                }
            }
            return own;
        };
        for (index, peer) in self.peers.iter().enumerate() {
            match peer.wait() {
                Status::Success((theirs, returned)) => {
                    if let Err(error) = join_requests(&mut requests, returned)
                        .and_then(|()| join_output(&mut output, theirs))
                    {
                        return Status::Failed(Arc::new(error));
                    }
                }
                failed => {
                    if carries_finished(&failed) {
                        for remaining in &self.peers[index + 1..] {
                            let _ = remaining.wait();
                        }
                    }
                    return failed;
                }
            }
        }
        Status::Success((output, requests))
    }

    /// Waits at most `timeout` for the submission's completion.
    pub fn wait_timeout(
        &self,
        timeout: Duration,
    ) -> Option<Status<(BatchOutput, Vec<Request>), Fault>> {
        let deadline = Instant::now() + timeout;
        let own = self
            .state
            .completion
            .wait_timeout(deadline.saturating_duration_since(Instant::now()))?;
        let Status::Success((mut output, mut requests)) = own else {
            if carries_finished(&own) {
                for peer in &self.peers {
                    peer.wait_timeout(deadline.saturating_duration_since(Instant::now()))?;
                }
            }
            return Some(own);
        };

        for (index, peer) in self.peers.iter().enumerate() {
            let status = peer.wait_timeout(deadline.saturating_duration_since(Instant::now()))?;
            match status {
                Status::Success((theirs, returned)) => {
                    if let Err(error) = join_requests(&mut requests, returned)
                        .and_then(|()| join_output(&mut output, theirs))
                    {
                        return Some(Status::Failed(Arc::new(error)));
                    }
                }
                failed => {
                    if carries_finished(&failed) {
                        for remaining in &self.peers[index + 1..] {
                            remaining
                                .wait_timeout(deadline.saturating_duration_since(Instant::now()))?;
                        }
                    }
                    return Some(failed);
                }
            }
        }
        Some(Status::Success((output, requests)))
    }

    /// The submission's status, once every part completed (or once a part failed/cancelled
    /// without stamped copy/move completions).
    pub(crate) fn status(&self) -> Option<Status<(BatchOutput, Vec<Request>), Fault>> {
        let own = self.state.completion.status()?;
        let Status::Success((mut output, mut requests)) = own else {
            if carries_finished(&own) {
                for peer in &self.peers {
                    peer.status()?;
                }
            }
            return Some(own);
        };
        for (index, peer) in self.peers.iter().enumerate() {
            match peer.status()? {
                Status::Success((theirs, returned)) => {
                    if let Err(error) = join_requests(&mut requests, returned)
                        .and_then(|()| join_output(&mut output, theirs))
                    {
                        return Some(Status::Failed(Arc::new(error)));
                    }
                }
                failed => {
                    if carries_finished(&failed) {
                        for remaining in &self.peers[index + 1..] {
                            remaining.status()?;
                        }
                    }
                    return Some(failed);
                }
            }
        }
        Some(Status::Success((output, requests)))
    }

    /// Flattens every leaf [`SubmissionState`] in this submission tree into `out`.
    fn collect_states(&self, out: &mut Vec<Arc<SubmissionState>>) {
        out.push(Arc::clone(&self.state));
        for peer in &self.peers {
            peer.collect_states(out);
        }
    }

    /// Invokes `callback` exactly once when every part of this submission has settled, or
    /// immediately upon the first non-`Error::Copies` failure/cancellation, driven by an atomic
    /// remaining-part counter without spawning or blocking any waiter thread.
    pub(crate) fn on_complete(
        self,
        callback: impl FnOnce(Status<(BatchOutput, Vec<Request>), Fault>) + Send + 'static,
    ) {
        type Slot = Option<(
            Submission,
            Box<dyn FnOnce(Status<(BatchOutput, Vec<Request>), Fault>) + Send>,
        )>;

        let mut states = Vec::with_capacity(1 + self.peers.len());
        self.collect_states(&mut states);
        let remaining = Arc::new(AtomicUsize::new(states.len()));
        let slot: Arc<Mutex<Slot>> = Arc::new(Mutex::new(Some((self, Box::new(callback)))));

        for state in states {
            if lock(&slot).is_none() {
                break;
            }
            let remaining = Arc::clone(&remaining);
            let slot = Arc::clone(&slot);
            let leaf = Arc::clone(&state);
            let waker: Waker = Arc::new(move || {
                let short_circuit = match leaf.completion.status() {
                    Some(Status::Success(_)) => None,
                    Some(status) if !carries_finished(&status) => Some(status),
                    _ => None,
                };
                if let Some(status) = short_circuit {
                    let taken = lock(&slot).take();
                    if let Some((_, callback)) = taken {
                        callback(status);
                    }
                    return;
                }
                if remaining.fetch_sub(1, Ordering::AcqRel) == 1 {
                    let taken = lock(&slot).take();
                    if let Some((submission, callback)) = taken {
                        let status = submission.status().unwrap_or(Status::Cancelled);
                        callback(status);
                    }
                }
            });
            if let Some(immediate) = state.completion.subscribe(waker) {
                immediate();
            }
        }
    }
}

/// Phase-2 or single-rank cold-graph installation action carried by [`crate::worker::Job::InstallCold`]
/// and [`crate::executor::messages::MainProcessRequest::InstallCold`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum ColdInstallAction {
    /// Single-rank direct path: pop stashed cold graph from `Readiness` and install immediately.
    DirectInstall,
    /// Phase-2 commit of multi-rank consensus: activate the dormant graph staged by `StageCold`.
    Activate,
    /// Phase-2 abort or capture failure/cancellation: drop any dormant staged or stashed cold
    /// graph. When `permanent` is `true`, marks `(generation, key)` failed so sibling ranks stop
    /// retrying a shape that failed deterministically on a peer; when `false` (transient OOM
    /// pressure, update cancellation, or Phase-1 drop), leaves the bucket eligible for retry.
    Discard { permanent: bool },
}

/// Explicit per-rank acknowledgement for Phase-1 staged cold-graph installation.
///
/// Every rank participating in multi-rank cold-graph activation MUST explicitly report either
/// [`Self::Installed`] (graph validated and staged, or already active for the generation) or
/// [`Self::Dropped`] (graph missing, stale, generation-mismatched, or failed validation). The
/// coordinator broadcasts Phase-2 activation only when every rank confirms [`Self::Installed`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum ColdInstallAck {
    /// Graph is staged (or already active) on this rank and ready to activate in lockstep.
    Installed,
    /// Graph could not be installed and was dropped without staging.
    Dropped,
}

/// Completion state backing one rank's or peer's [`ColdAck`].
#[derive(Default)]
pub(crate) struct ColdAckState {
    completion: Completion<Waker, ColdInstallAck, Fault>,
}

impl ColdAckState {
    /// Settles this rank's acknowledgement once, dispatching any subscribed wakers outside the
    /// completion lock.
    pub(crate) fn finish(self: Arc<Self>, ack: ColdInstallAck) {
        for wake in self
            .completion
            .settle(Status::Success(ack))
            .unwrap_or_default()
        {
            wake();
        }
    }

    /// Cancels this rank's acknowledgement (treated identically to [`ColdInstallAck::Dropped`]).
    pub(crate) fn cancel(self: Arc<Self>) {
        for wake in self
            .completion
            .settle(Status::Cancelled)
            .unwrap_or_default()
        {
            wake();
        }
    }
}

/// RAII producer token attached to [`crate::worker::Job::StageCold`]: if the job is cancelled on
/// queue close, skipped on sticky device fault, or unwound before [`Self::finish`], [`Drop`]
/// automatically cancels the [`ColdAckState`] so multi-rank consensus immediately observes
/// [`ColdInstallAck::Dropped`] instead of hanging.
pub(crate) struct ColdAckTicket {
    state: Option<Arc<ColdAckState>>,
}

impl ColdAckTicket {
    pub(crate) fn new(state: Arc<ColdAckState>) -> Self {
        Self { state: Some(state) }
    }

    pub(crate) fn finish(mut self, ack: ColdInstallAck) {
        if let Some(state) = self.state.take() {
            state.finish(ack);
        }
    }
}

impl Drop for ColdAckTicket {
    fn drop(&mut self) {
        if let Some(state) = self.state.take() {
            state.cancel();
        }
    }
}

/// Event-driven, composable handle for per-rank [`ColdInstallAck`] consensus across local workers
/// and remote peers.
pub(crate) struct ColdAck {
    state: Arc<ColdAckState>,
    peers: Vec<ColdAck>,
}

impl ColdAck {
    /// Creates an unsettled per-rank acknowledgement handle and its producer state.
    pub(crate) fn pending() -> (Self, Arc<ColdAckState>) {
        let state = Arc::new(ColdAckState::default());
        (
            Self {
                state: Arc::clone(&state),
                peers: Vec::new(),
            },
            state,
        )
    }

    /// Creates an immediately settled acknowledgement.
    pub(crate) fn resolved(ack: ColdInstallAck) -> Self {
        let (handle, state) = Self::pending();
        state.finish(ack);
        handle
    }

    /// Joins `parts` into a single consensus acknowledgement that reports
    /// [`ColdInstallAck::Installed`] if and only if every part reports
    /// [`ColdInstallAck::Installed`] (an empty set of serving ranks vacuously reports
    /// [`ColdInstallAck::Installed`]).
    pub(crate) fn joined(parts: Vec<ColdAck>) -> Self {
        let mut iter = parts.into_iter();
        let Some(mut first) = iter.next() else {
            return Self::resolved(ColdInstallAck::Installed);
        };
        first.peers.extend(iter);
        first
    }

    fn collect_states(&self, out: &mut Vec<Arc<ColdAckState>>) {
        out.push(Arc::clone(&self.state));
        for peer in &self.peers {
            peer.collect_states(out);
        }
    }

    fn consensus(&self) -> ColdInstallAck {
        let own = match self.state.completion.status() {
            Some(Status::Success(ColdInstallAck::Installed)) => ColdInstallAck::Installed,
            _ => return ColdInstallAck::Dropped,
        };
        for peer in &self.peers {
            if peer.consensus() != ColdInstallAck::Installed {
                return ColdInstallAck::Dropped;
            }
        }
        own
    }

    /// Invokes `callback` exactly once with the all-ranks consensus [`ColdInstallAck`] once every
    /// participating rank confirms [`ColdInstallAck::Installed`], or immediately on the first
    /// [`ColdInstallAck::Dropped`]/cancellation, driven by an atomic counter with zero blocking
    /// threads.
    pub(crate) fn on_complete(self, callback: impl FnOnce(ColdInstallAck) + Send + 'static) {
        type Slot = Option<(ColdAck, Box<dyn FnOnce(ColdInstallAck) + Send>)>;

        let mut states = Vec::with_capacity(1 + self.peers.len());
        self.collect_states(&mut states);
        let remaining = Arc::new(AtomicUsize::new(states.len()));
        let slot: Arc<Mutex<Slot>> = Arc::new(Mutex::new(Some((self, Box::new(callback)))));

        for state in states {
            if lock(&slot).is_none() {
                break;
            }
            let remaining = Arc::clone(&remaining);
            let slot = Arc::clone(&slot);
            let leaf = Arc::clone(&state);
            let waker: Waker = Arc::new(move || {
                let installed = matches!(
                    leaf.completion.status(),
                    Some(Status::Success(ColdInstallAck::Installed))
                );
                if !installed {
                    let taken = lock(&slot).take();
                    if let Some((_, callback)) = taken {
                        callback(ColdInstallAck::Dropped);
                    }
                    return;
                }
                if remaining.fetch_sub(1, Ordering::AcqRel) == 1 {
                    let taken = lock(&slot).take();
                    if let Some((ack, callback)) = taken {
                        callback(ack.consensus());
                    }
                }
            });
            if let Some(immediate) = state.completion.subscribe(waker) {
                immediate();
            }
        }
    }

    /// Blocks until consensus is known (short-circuiting on the first [`ColdInstallAck::Dropped`]).
    #[cfg(test)]
    pub(crate) fn wait(&self) -> ColdInstallAck {
        match self.state.completion.wait() {
            Status::Success(ColdInstallAck::Installed) => {}
            _ => return ColdInstallAck::Dropped,
        }
        for peer in &self.peers {
            if peer.wait() != ColdInstallAck::Installed {
                return ColdInstallAck::Dropped;
            }
        }
        ColdInstallAck::Installed
    }
}

/// Whether `status` is a batch failure carrying stamped copy/move completions (`Error::Copies`)
/// that require every peer rank in the group to have ended the batch and advanced its watermark
/// before being observed by the caller.
fn carries_finished(status: &Status<(BatchOutput, Vec<Request>), Fault>) -> bool {
    matches!(
        status,
        Status::Failed(fault)
            if fault
                .downcast_ref::<Error>()
                .is_some_and(|error| !error.finished().is_empty())
    )
}

impl SubmissionState {
    /// Completes the submission with `status`; the first completion stands, and a later one (a
    /// cancellation racing a completion) is dropped.
    pub(crate) fn finish(self: Arc<Self>, status: Status<(BatchOutput, Vec<Request>), Fault>) {
        for wake in self.completion.settle(status).unwrap_or_default() {
            wake();
        }
    }
}

/// Joins `other`, another rank's output of the same batch, into `output`: each call `other`
/// responded as failed where `output` responded to it as performed takes `other`'s response, and
/// a call `other` responded to with an artifact where `output` holds none takes the artifact. A
/// rank that passed the batch responds to no call, and leaves `output`'s calls as they are.
///
/// The expert tokens `other` states join `output`'s: the ranks of a group count the routes of
/// distinct tokens or layers (pipeline stages, sequence members, a tensor group's first rank),
/// so the group's count of a layer is the sum of its ranks'. The rest of a rank's counters are
/// its own and stay with it.
///
/// # Errors
///
/// [`Error::Invariant`] when both ranks returned non-empty call lists of different lengths.
fn join_output(output: &mut BatchOutput, other: BatchOutput) -> Result<()> {
    if let Some(experts) = other
        .forward_stats
        .as_ref()
        .map(|stats| &stats.expert_tokens)
        .filter(|tokens| !tokens.is_empty())
    {
        output
            .forward_stats
            .get_or_insert_with(Default::default)
            .add_expert_tokens(experts);
    }
    if other.calls.is_empty() {
        return Ok(());
    }
    if output.calls.is_empty() {
        output.calls = other.calls;
        return Ok(());
    }
    if other.calls.len() != output.calls.len() {
        return Err(Error::Invariant(format!(
            "the ranks of a group returned {} and {} call outputs for one batch",
            output.calls.len(),
            other.calls.len()
        )));
    }

    for (call, theirs) in output.calls.iter_mut().zip(other.calls) {
        if call.status == CallStatus::Ok && theirs.status == CallStatus::Error {
            *call = theirs;
        } else if call.status == theirs.status && call.media_output.is_none() {
            // A media call's artifact is the one rank's that ran its request's last call
            // (`crate::runner::media`): the call's output carries it whichever rank that was.
            call.media_output = theirs.media_output;
        }
    }
    Ok(())
}

/// Joins `other`, the requests another rank of the group returned for the same job, into
/// `requests`: the same requests in the same order, of which a stamp is the largest either states
/// for its group, and a copy's `Finish` or move's `Moved` failed when either failed.
fn join_requests(requests: &mut [Request], other: Vec<Request>) -> Result<()> {
    if requests.len() != other.len() {
        return Err(Error::Invariant(format!(
            "the ranks of a group returned {} and {} requests for one job",
            requests.len(),
            other.len()
        )));
    }

    for (request, other) in requests.iter_mut().zip(other) {
        if !same_request_ignoring_stamps(request, &other) {
            return Err(Error::Invariant(format!(
                "the ranks of a group returned {request:?} and {other:?} for one job"
            )));
        }

        match (&mut *request, &other) {
            (Request::Finish { ok, .. }, Request::Finish { ok: theirs, .. })
            | (Request::Moved { ok, .. }, Request::Moved { ok: theirs, .. }) => {
                *ok &= *theirs;
            }
            _ => {}
        }
        for &(group, sequence) in stamps(&other).into_iter().flatten() {
            add_stamp(request, group, sequence);
        }
    }
    Ok(())
}

/// Whether `lhs` and `rhs` name the same buffer-pool request, ignoring their stamps and (for
/// `Finish` and `Moved`) their `ok` flag — avoiding per-request cloning on the hot completion path.
///
/// Exhaustive over all [`Request`] variants so any future stamped variant must be handled here.
fn same_request_ignoring_stamps(lhs: &Request, rhs: &Request) -> bool {
    match lhs {
        Request::Detach { owner: a, .. } => {
            matches!(rhs, Request::Detach { owner: b, .. } if a == b)
        }
        Request::Release {
            owner: a_o,
            class: a_c,
            at: a_at,
            count: a_n,
            ..
        } => matches!(
            rhs,
            Request::Release {
                owner: b_o,
                class: b_c,
                at: b_at,
                count: b_n,
                ..
            } if a_o == b_o && a_c == b_c && a_at == b_at && a_n == b_n
        ),
        Request::Commit {
            owner: a_o,
            class: a_c,
            at: a_at,
            key: a_k,
            tokens: a_t,
            ..
        } => matches!(
            rhs,
            Request::Commit {
                owner: b_o,
                class: b_c,
                at: b_at,
                key: b_k,
                tokens: b_t,
                ..
            } if a_o == b_o && a_c == b_c && a_at == b_at && a_k == b_k && a_t == b_t
        ),
        Request::Lend {
            owner: a_o,
            lease: a_l,
            ..
        } => matches!(
            rhs,
            Request::Lend {
                owner: b_o,
                lease: b_l,
                ..
            } if a_o == b_o && a_l == b_l
        ),
        Request::Replicate {
            owner: a_o,
            class: a_c,
            at: a_at,
            from: a_f,
            group: a_g,
            ..
        } => matches!(
            rhs,
            Request::Replicate {
                owner: b_o,
                class: b_c,
                at: b_at,
                from: b_f,
                group: b_g,
                ..
            } if a_o == b_o && a_c == b_c && a_at == b_at && a_f == b_f && a_g == b_g
        ),
        Request::Moved { id: a_id, .. } => {
            matches!(rhs, Request::Moved { id: b_id, .. } if a_id == b_id)
        }
        Request::Finish { copy: a, .. } => {
            matches!(rhs, Request::Finish { copy: b, .. } if a == b)
        }
        Request::Attach { .. }
        | Request::Pin { .. }
        | Request::Clone { .. }
        | Request::Evict { .. }
        | Request::Load { .. }
        | Request::Store { .. }
        | Request::Save { .. }
        | Request::Restore { .. }
        | Request::Prefetch { .. }
        | Request::List
        | Request::SetTarget { .. }
        | Request::Import { .. }
        | Request::Grow { .. }
        | Request::Reply { .. }
        | Request::Instance
        | Request::Lease { .. }
        | Request::Owners
        | Request::Take { .. } => lhs == rhs,
    }
}

/// The stamps of a request the workers stamp.
fn stamps(request: &Request) -> Option<&storage::runtime::Stamps> {
    match request {
        Request::Detach { after, .. }
        | Request::Release { after, .. }
        | Request::Commit { after, .. }
        | Request::Lend { after, .. }
        | Request::Replicate { after, .. }
        | Request::Moved { after, .. }
        | Request::Finish { after, .. } => Some(after),
        _ => None,
    }
}

/// Adds `sequence` to the stamps of `request`, a request the workers stamp, as the stamp of
/// `group`: the larger of it and the stamp the request states for the group already (the
/// executor's verified [`hlse_core::executor::merge`]), so a release reaches the buffer pool with
/// the largest stamp over the group's ranks. A request the workers do not stamp is left as it is.
pub(crate) fn add_stamp(request: &mut Request, group: GroupId, sequence: u64) {
    let Some(after) = stamps_mut(request) else {
        return;
    };

    match after.iter_mut().find(|(stamped, _)| *stamped == group) {
        Some((_, stamp)) => *stamp = hlse_core::executor::merge(*stamp, sequence),
        None => after.push((group, sequence)),
    }
}

/// The stamps of a request the workers stamp, to add to.
fn stamps_mut(request: &mut Request) -> Option<&mut storage::runtime::Stamps> {
    match request {
        Request::Detach { after, .. }
        | Request::Release { after, .. }
        | Request::Commit { after, .. }
        | Request::Lend { after, .. }
        | Request::Replicate { after, .. }
        | Request::Moved { after, .. }
        | Request::Finish { after, .. } => Some(after),
        _ => None,
    }
}

impl std::fmt::Debug for Submission {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("Submission")
            .field("id", &self.id)
            .field("completed", &self.status().is_some())
            .finish()
    }
}

impl std::fmt::Debug for SubmissionState {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str("SubmissionState")
    }
}

/// The ended sequences of one worker group's ranks, and the group's `completed` watermark in the
/// buffer pool's shared-memory registers.
///
/// The engine numbers a group's jobs that read or write its device block tables when it hands them
/// to the group's ranks, and every rank takes them in that order. A rank has ended number `n` once
/// every numbered job it was passed up to `n` has ended on its device. The group's `completed`
/// watermark is the smallest ended sequence over its ranks — backed by the Verus-verified
/// `hlse_core::executor::Word` — and written with release ordering into every shared-memory
/// register pair watching the group.
pub struct Watermark {
    group: GroupId,
    /// The group's verified [`Word`], kept separate from the register doorbell lock so `completed()`
    /// readers and non-advancing reports never wait behind `notify_registers()` syscalls.
    word: Mutex<Word>,
    /// Shared-memory registers published monotonically (`fetch_max`) once the floor advances.
    registers: Mutex<Vec<(QueuePair, usize)>>,
    /// How many ranks report here (local workers plus peer links).
    ranks: usize,
    /// The memory trace's instance number for this watermark's ranks.
    traced: u32,
}

impl Watermark {
    /// Creates a watermark for `group`, whose `ranks` ranks report here and publish `completed`
    /// into `registers`. Every rank starts at 0.
    ///
    /// # Panics
    ///
    /// When `ranks == 0`: a group has at least one rank.
    pub fn new(group: GroupId, ranks: usize, registers: Vec<(QueuePair, usize)>) -> Arc<Self> {
        assert!(
            ranks >= 1,
            "the watermark of group {} counts no rank",
            group.0
        );
        Arc::new(Self {
            group,
            word: Mutex::new(Word::new(ranks)),
            registers: Mutex::new(registers),
            ranks,
            traced: platform::trace::instance(),
        })
    }

    /// The worker group.
    pub(crate) fn group(&self) -> GroupId {
        self.group
    }

    /// The name of `rank` in the memory trace (`platform::trace::batch`).
    pub(crate) fn trace_rank(&self, rank: usize) -> platform::trace::Rank {
        platform::trace::Rank {
            instance: self.traced,
            group: u32::from(self.group.0),
            rank: u32::try_from(rank).unwrap_or(u32::MAX),
        }
    }

    /// How many ranks report here.
    pub(crate) fn ranks(&self) -> usize {
        self.ranks
    }

    /// The group's `completed` watermark: the smallest ended sequence over its ranks.
    pub fn completed(&self) -> u64 {
        lock(&self.word).word()
    }

    /// Advances `rank`, a rank of this process, to the sequence carried by an observed
    /// `Event<Completed, u64>`, and publishes the group's `completed` watermark into every
    /// register when the floor over all ranks rose.
    ///
    /// Only an observed [`Event<Completed, u64>`] may advance a local rank, so no bare number can
    /// raise `completed` without first awaiting the device work:
    ///
    /// ```compile_fail,E0308
    /// let watermark = engine::worker::Watermark::new(storage::runtime::GroupId(0), 1, Vec::new());
    /// watermark.advance(0, 1_u64);
    /// ```
    pub fn advance(&self, rank: usize, completed: Event<Completed, u64>) {
        self.raise(rank, completed.into_value());
    }

    /// Advances `reporting`, ranks of the group in another engine process, to `sequence`, as
    /// reported over the peer link from that process's observed ends ([`Watermark::advance`]).
    pub(crate) fn reported(&self, reporting: usize, sequence: u64) {
        self.raise(reporting, sequence);
    }

    fn raise(&self, rank: usize, sequence: u64) {
        let word = {
            let mut word = lock(&self.word);
            let (rose, completed) = word.report(rank, sequence);
            if rose {
                // The memory trace states the report before any thread can store the word it
                // raised into shared memory.
                platform::trace::report(self.trace_rank(rank), sequence);
            }
            completed
        };

        let Some(completed) = word else {
            return;
        };
        let registers = lock(&self.registers);
        for (pair, index) in &*registers {
            // `fetch_max` keeps register publication strictly monotonic even if two floor-raising
            // threads enter the notification lock out of order after releasing `self.word`.
            pair.register(*index)
                .fetch_max(completed, Ordering::Release);
            // A buffer pool asleep with requests waiting for this stamp wakes.
            pair.notify_registers();
        }
    }
}

impl std::fmt::Debug for Watermark {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("Watermark")
            .field("group", &self.group)
            .field("completed", &self.completed())
            .finish_non_exhaustive()
    }
}

#[cfg(test)]
mod tests {
    use storage::runtime::{OwnerId, RequestId};

    use super::*;

    /// A submission of one rank that completed with `requests`.
    fn completed(requests: Vec<Request>) -> Submission {
        let (submission, state) = Submission::pending(SubmissionId(0));
        state.finish(Status::Success((BatchOutput::default(), requests)));
        submission
    }

    #[test]
    fn a_group_s_requests_carry_the_largest_stamp_of_its_ranks_and_a_copy_failed_on_any() {
        let release = |stamp| Request::Release {
            owner: OwnerId(1),
            class: 0,
            at: 2,
            count: 1,
            after: vec![(GroupId(0), 9), (GroupId(3), stamp)],
        };
        let finish = |ok, stamp| Request::Finish {
            copy: RequestId(4),
            ok,
            after: vec![(GroupId(3), stamp)],
        };

        let joined = completed(vec![release(5), finish(true, 5)]).joined(vec![
            completed(vec![release(7), finish(false, 7)]),
            completed(vec![release(6), finish(true, 6)]),
        ]);
        let Some(Status::Success((_, requests))) = joined.status() else {
            panic!("the joined submission completed");
        };
        assert_eq!(requests, [release(7), finish(false, 7)]);

        // Ranks that return other requests for one job leave the group's response unknown.
        let diverged = completed(vec![release(5)]).joined(vec![completed(vec![])]);
        assert!(matches!(diverged.status(), Some(Status::Failed(_))));
    }

    #[test]
    fn a_group_s_moved_requests_merge_stamps_and_combine_ok() {
        let moved = |id, ok, stamp| Request::Moved {
            id,
            ok,
            after: vec![(GroupId(3), stamp)],
        };

        let joined = completed(vec![moved(7, true, 5)]).joined(vec![
            completed(vec![moved(7, false, 9)]),
            completed(vec![moved(7, true, 6)]),
        ]);
        let Some(Status::Success((_, requests))) = joined.status() else {
            panic!("joined Moved requests with different stamps must succeed");
        };
        assert_eq!(requests, [moved(7, false, 9)]);

        // Distinct move IDs are a protocol divergence and must fail.
        let diverged =
            completed(vec![moved(7, true, 5)]).joined(vec![completed(vec![moved(8, true, 5)])]);
        assert!(matches!(diverged.status(), Some(Status::Failed(_))));
    }

    #[test]
    fn a_failed_submission_returns_immediately_without_waiting_on_pending_peers() {
        let (own, own_state) = Submission::pending(SubmissionId(1));
        let (peer_never_finishes, _peer_state) = Submission::pending(SubmissionId(2));
        own_state.finish(Status::Failed(Arc::new(Error::State("rank 0 failed"))));

        let joined = own.joined(vec![peer_never_finishes]);
        assert!(matches!(joined.status(), Some(Status::Failed(_))));
        assert!(matches!(
            joined.wait_timeout(Duration::from_millis(50)),
            Some(Status::Failed(_))
        ));
        assert!(matches!(joined.wait(), Status::Failed(_)));

        // When rank 0 succeeds and peer 0 fails, peer 1 (still pending) must not block wait.
        let (peer0, peer0_state) = Submission::pending(SubmissionId(3));
        let (peer1_never_finishes, _peer1_state) = Submission::pending(SubmissionId(4));
        peer0_state.finish(Status::Cancelled);
        let joined_peer_cancel = completed(Vec::new()).joined(vec![peer0, peer1_never_finishes]);
        assert!(matches!(
            joined_peer_cancel.status(),
            Some(Status::Cancelled)
        ));
        assert!(matches!(joined_peer_cancel.wait(), Status::Cancelled));
    }

    #[test]
    fn a_failed_submission_with_copies_waits_for_all_peers_before_completing() {
        let finish = Request::Finish {
            copy: RequestId(10),
            ok: false,
            after: vec![(GroupId(3), 1)],
        };
        let (own, own_state) = Submission::pending(SubmissionId(1));
        let (peer, peer_state) = Submission::pending(SubmissionId(2));
        own_state.finish(Status::Failed(Arc::new(Error::Copies {
            error: Box::new(Error::State("rank 0 refused")),
            finished: vec![finish.clone()],
        })));

        let joined = own.joined(vec![peer]);
        // Peer has not finished yet, so `status` and a short `wait_timeout` must not publish
        // `Error::Copies` ahead of the peer's watermark advance.
        assert!(joined.status().is_none());
        assert!(joined.wait_timeout(Duration::from_millis(10)).is_none());

        peer_state.finish(Status::Failed(Arc::new(Error::Copies {
            error: Box::new(Error::State("rank 1 refused")),
            finished: vec![finish.clone()],
        })));
        let Some(Status::Failed(fault)) = joined.status() else {
            panic!("joined failure must settle once every peer settled");
        };
        assert_eq!(
            fault.downcast_ref::<Error>().map(Error::finished),
            Some(&[finish][..])
        );
    }

    #[test]
    fn join_output_rejects_mismatched_non_empty_call_counts_while_allowing_passing_rank() {
        let call = |status| crate::batch::CallOutput {
            status,
            error_code: None,
            error_message: None,
            tokens: Vec::new(),
            committed: 0,
            token_logprobs: Vec::new(),
            prompt_logprobs: Vec::new(),
            media_output: None,
        };
        let with_calls = |n| {
            let (submission, state) = Submission::pending(SubmissionId(0));
            state.finish(Status::Success((
                BatchOutput {
                    calls: (0..n).map(|_| call(CallStatus::Ok)).collect(),
                    ..BatchOutput::default()
                },
                Vec::new(),
            )));
            submission
        };

        // Mismatched non-empty call counts fail instead of silently dropping peer errors.
        let mismatched = with_calls(2).joined(vec![with_calls(1)]);
        assert!(matches!(mismatched.status(), Some(Status::Failed(_))));

        // Passing ranks (0 calls) still merge cleanly in either direction.
        let adopted = with_calls(0).joined(vec![with_calls(2)]);
        let Some(Status::Success((output, _))) = adopted.status() else {
            panic!("passing rank must adopt computing peer's calls");
        };
        assert_eq!(output.calls.len(), 2);

        let kept = with_calls(2).joined(vec![with_calls(0)]);
        let Some(Status::Success((output, _))) = kept.status() else {
            panic!("computing rank must keep calls when peer passes");
        };
        assert_eq!(output.calls.len(), 2);
    }

    #[test]
    fn submission_on_complete_fires_once_after_all_parts_settle_out_of_order() {
        let (p0, s0) = Submission::pending(SubmissionId(0));
        let (p1, s1) = Submission::pending(SubmissionId(1));
        let (p2, s2) = Submission::pending(SubmissionId(2));
        let joined = p0.joined(vec![p1, p2]);

        let calls = Arc::new(AtomicUsize::new(0));
        let (tx, rx) = std::sync::mpsc::sync_channel(1);
        let calls_cb = Arc::clone(&calls);
        joined.on_complete(move |status| {
            calls_cb.fetch_add(1, Ordering::AcqRel);
            tx.send(matches!(status, Status::Success(_))).unwrap();
        });

        s2.finish(Status::Success((BatchOutput::default(), Vec::new())));
        assert_eq!(calls.load(Ordering::Acquire), 0);
        s0.finish(Status::Success((BatchOutput::default(), Vec::new())));
        assert_eq!(calls.load(Ordering::Acquire), 0);
        s1.finish(Status::Success((BatchOutput::default(), Vec::new())));
        assert!(rx.recv().unwrap());
        assert_eq!(calls.load(Ordering::Acquire), 1);
    }

    #[test]
    fn cold_ack_consensus_requires_every_rank_installed_and_handles_drop_or_cancel() {
        // All installed -> Installed.
        let (a0, sa0) = ColdAck::pending();
        let (a1, sa1) = ColdAck::pending();
        let (tx, rx) = std::sync::mpsc::sync_channel(1);
        ColdAck::joined(vec![a0, a1]).on_complete(move |ack| {
            tx.send(ack).unwrap();
        });
        sa1.finish(ColdInstallAck::Installed);
        assert!(rx.try_recv().is_err());
        sa0.finish(ColdInstallAck::Installed);
        assert_eq!(rx.recv().unwrap(), ColdInstallAck::Installed);

        // One rank dropped -> Dropped even if all other ranks installed.
        let (b0, sb0) = ColdAck::pending();
        let (b1, sb1) = ColdAck::pending();
        sb0.finish(ColdInstallAck::Installed);
        sb1.finish(ColdInstallAck::Dropped);
        assert_eq!(
            ColdAck::joined(vec![b0, b1]).wait(),
            ColdInstallAck::Dropped
        );

        // Cancelled rank -> Dropped.
        let (c0, sc0) = ColdAck::pending();
        let (c1, sc1) = ColdAck::pending();
        sc0.finish(ColdInstallAck::Installed);
        sc1.cancel();
        let (tx2, rx2) = std::sync::mpsc::sync_channel(1);
        ColdAck::joined(vec![c0, c1]).on_complete(move |ack| {
            tx2.send(ack).unwrap();
        });
        assert_eq!(rx2.recv().unwrap(), ColdInstallAck::Dropped);
    }
}
