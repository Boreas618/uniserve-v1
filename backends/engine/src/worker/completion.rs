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
    /// Rank index attributed to this part when part of a worker group (`None` for unattributed
    /// internal completions).
    rank: Option<u32>,
    /// Whether this part only advances its sequence watermark without executing model work
    /// (`worker.pass_guarded` / `link_pass`), so its `Status::Success` does not contradict a
    /// pre-execution refusal on executing ranks.
    passing: bool,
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
                rank: None,
                passing: false,
                state: Arc::clone(&state),
                peers: Vec::new(),
            },
            state,
        )
    }

    /// Attributes this submission part to `rank`.
    #[must_use]
    pub(crate) fn for_rank(mut self, rank: u32) -> Self {
        self.rank = Some(rank);
        self
    }

    /// Marks this submission part as a passing rank that advances its watermark without executing
    /// model work.
    #[must_use]
    pub(crate) fn passing(mut self) -> Self {
        self.passing = true;
        self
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
    /// Short-circuits immediately on any fatal failure or cancellation without stamped copy/move
    /// completions (`Error::Copies`) so a faulted peer rank cannot block exit. On a non-fatal
    /// failure (or secondary prepare-barrier abort) in a multi-rank group, waits for every peer
    /// to verify group-wide consistency: if any executing rank succeeded alongside a failure,
    /// upgrades to fatal [`Error::Invariant`]; if any peer had a fatal failure, preserves that
    /// fatal failure; and prefers a primary rank failure over a secondary [`Error::PrepareAborted`].
    pub(crate) fn wait(&self) -> Status<(BatchOutput, Vec<Request>), Fault> {
        let Ok(status) =
            self.join_with(&|part| Ok::<_, std::convert::Infallible>(part.state.completion.wait()));
        status
    }

    /// Waits at most `timeout` for the submission's completion.
    pub fn wait_timeout(
        &self,
        timeout: Duration,
    ) -> Option<Status<(BatchOutput, Vec<Request>), Fault>> {
        let deadline = Instant::now() + timeout;
        self.join_with(&|part| {
            part.state
                .completion
                .wait_timeout(deadline.saturating_duration_since(Instant::now()))
                .ok_or(())
        })
        .ok()
    }

    /// The submission's status, once every required part has completed.
    pub(crate) fn status(&self) -> Option<Status<(BatchOutput, Vec<Request>), Fault>> {
        self.join_with(&|part| part.state.completion.status().ok_or(()))
            .ok()
    }

    /// Joins `self` and all `self.peers` using `poll` to obtain each part's status, preserving
    /// rank attribution, fatal-over-non-fatal priority, primary-over-abort priority, partial-group
    /// execution detection, and copy-completion watermark barriers uniformly across `wait`,
    /// `wait_timeout`, and `status`.
    fn join_with<E>(
        &self,
        poll: &impl Fn(
            &Submission,
        ) -> std::result::Result<Status<(BatchOutput, Vec<Request>), Fault>, E>,
    ) -> std::result::Result<Status<(BatchOutput, Vec<Request>), Fault>, E> {
        let own = stamp_rank(poll(self)?, self.rank);
        let mut outcome = match own {
            Status::Success((output, requests)) => JoinOutcome::Succeeded {
                output: Box::new(output),
                requests,
                executed_rank: (!self.passing).then_some(self.rank),
            },
            Status::Failed(fault) => {
                if is_fatal_fault(&fault) {
                    if carries_finished_fault(&fault) {
                        for peer in &self.peers {
                            peer.drain_with(poll)?;
                        }
                    }
                    return Ok(Status::Failed(fault));
                }
                JoinOutcome::Failed(fault)
            }
            Status::Cancelled => return Ok(Status::Cancelled),
        };

        for (index, peer) in self.peers.iter().enumerate() {
            let status = stamp_rank(peer.join_with(poll)?, peer.rank);
            match (&mut outcome, status) {
                (
                    JoinOutcome::Succeeded {
                        output,
                        requests,
                        executed_rank,
                    },
                    Status::Success((theirs, returned)),
                ) => {
                    if !peer.passing && executed_rank.is_none() {
                        *executed_rank = Some(peer.rank);
                    }
                    if let Err(error) =
                        join_requests(requests, returned).and_then(|()| join_output(output, theirs))
                    {
                        return Ok(Status::Failed(Arc::new(error)));
                    }
                }
                (JoinOutcome::Succeeded { executed_rank, .. }, Status::Failed(fault)) => {
                    if let Some(ok_rank) = *executed_rank
                        && !is_fatal_fault(&fault)
                    {
                        outcome = JoinOutcome::Failed(partial_group_divergence(
                            ok_rank, peer.rank, &fault,
                        ));
                    } else {
                        // A passing rank did not execute the batch. A later executing peer
                        // can still expose partial execution or a primary failure.
                        outcome = JoinOutcome::Failed(fault);
                    }
                }
                (JoinOutcome::Failed(best), Status::Success(_)) => {
                    if !peer.passing {
                        *best = partial_group_divergence(peer.rank, self.rank, best);
                    }
                }
                (JoinOutcome::Failed(best), Status::Failed(fault)) => {
                    if is_fatal_fault(&fault) || prefer_failure(&fault, best) {
                        *best = merge_finished_into(fault, best);
                    } else if carries_finished_fault(&fault) {
                        *best = merge_finished_into(Arc::clone(best), &fault);
                    }
                }
                (_, Status::Cancelled) => {
                    if let JoinOutcome::Failed(best) = &outcome
                        && carries_finished_fault(best)
                    {
                        for remaining in &self.peers[index + 1..] {
                            remaining.drain_with(poll)?;
                        }
                    }
                    return Ok(Status::Cancelled);
                }
            }

            if let JoinOutcome::Failed(best) = &outcome
                && is_fatal_fault(best)
            {
                if carries_finished_fault(best) {
                    for remaining in &self.peers[index + 1..] {
                        remaining.drain_with(poll)?;
                    }
                }
                return Ok(Status::Failed(Arc::clone(best)));
            }
        }

        Ok(match outcome {
            JoinOutcome::Succeeded {
                output, requests, ..
            } => Status::Success((*output, requests)),
            JoinOutcome::Failed(best) => Status::Failed(best),
        })
    }

    /// Waits for `self` and all `self.peers` to settle when a failure carries stamped copy/move
    /// completions that require every rank's watermark to advance before returning.
    fn drain_with<E>(
        &self,
        poll: &impl Fn(
            &Submission,
        ) -> std::result::Result<Status<(BatchOutput, Vec<Request>), Fault>, E>,
    ) -> std::result::Result<(), E> {
        let _ = poll(self)?;
        for peer in &self.peers {
            peer.drain_with(poll)?;
        }
        Ok(())
    }

    /// A peer may have reported copy completions before this rank failed. Publishing
    /// the failure must then wait for every rank to advance its watermark.
    fn has_finished_copies(&self) -> bool {
        matches!(self.state.completion.status(),
            Some(Status::Failed(error)) if carries_finished_fault(&error))
            || self.peers.iter().any(Self::has_finished_copies)
    }

    /// Flattens every leaf [`SubmissionState`] in this submission tree into `out`.
    fn collect_states(&self, out: &mut Vec<(Arc<SubmissionState>, Option<u32>)>) {
        out.push((Arc::clone(&self.state), self.rank));
        for peer in &self.peers {
            peer.collect_states(out);
        }
    }

    /// Invokes `callback` exactly once when every part of this submission has settled, or
    /// immediately upon a fatal failure without pending copy completions or a cancellation, driven by an atomic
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

        for (state, rank) in states {
            if lock(&slot).is_none() {
                break;
            }
            let remaining = Arc::clone(&remaining);
            let slot = Arc::clone(&slot);
            let leaf = Arc::clone(&state);
            let waker: Waker = Arc::new(move || {
                let short_circuit = match leaf.completion.status() {
                    Some(Status::Cancelled) => Some(Status::Cancelled),
                    Some(Status::Failed(fault))
                        if is_fatal_fault(&fault) && !carries_finished_fault(&fault) =>
                    {
                        Some(stamp_rank(Status::Failed(fault), rank))
                    }
                    _ => None,
                };
                if let Some(status) = short_circuit.filter(|_| {
                    !lock(&slot)
                        .as_ref()
                        .is_some_and(|(group, _)| group.has_finished_copies())
                }) {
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

    /// Invokes `callback` once every leaf [`SubmissionState`] of this submission has settled
    /// (whether succeeded, failed, or cancelled), without consuming `self` or requiring any caller
    /// to poll [`Self::status`].
    pub(crate) fn on_all_settled(&self, callback: impl FnOnce() + Send + 'static) {
        let mut states = Vec::with_capacity(1 + self.peers.len());
        self.collect_states(&mut states);
        if states.is_empty() {
            callback();
            return;
        }
        type SettledCallback = Box<dyn FnOnce() + Send>;
        let remaining = Arc::new(AtomicUsize::new(states.len()));
        let slot: Arc<Mutex<Option<SettledCallback>>> =
            Arc::new(Mutex::new(Some(Box::new(callback))));
        for (state, _) in states {
            let remaining = Arc::clone(&remaining);
            let slot = Arc::clone(&slot);
            let waker: Waker = Arc::new(move || {
                if remaining.fetch_sub(1, Ordering::AcqRel) == 1
                    && let Some(callback) = lock(&slot).take()
                {
                    callback();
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

enum JoinOutcome {
    Succeeded {
        output: Box<BatchOutput>,
        requests: Vec<Request>,
        /// `Some(rank_opt)` once at least one non-passing (executing) rank returned `Success`.
        executed_rank: Option<Option<u32>>,
    },
    Failed(Arc<Fault>),
}

/// Attaches `rank` to a failed `Status` when the underlying error is not already rank-attributed.
fn stamp_rank(
    status: Status<(BatchOutput, Vec<Request>), Fault>,
    rank: Option<u32>,
) -> Status<(BatchOutput, Vec<Request>), Fault> {
    let Some(rank) = rank else {
        return status;
    };
    match status {
        Status::Failed(fault) => {
            let already_attributed = fault
                .downcast_ref::<Error>()
                .and_then(Error::source_rank)
                .is_some();
            if already_attributed {
                Status::Failed(fault)
            } else {
                Status::Failed(Arc::new(Error::AtRank {
                    rank,
                    error: Box::new(Error::Shared(fault)),
                }))
            }
        }
        other => other,
    }
}

/// Whether `fault` classifies as fatal.
fn is_fatal_fault(fault: &Arc<Fault>) -> bool {
    fault.downcast_ref::<Error>().is_none_or(Error::is_fatal)
}

/// Whether `fault` is a secondary Phase-1 prepare-barrier abort.
fn is_prepare_aborted_fault(fault: &Arc<Fault>) -> bool {
    fault
        .downcast_ref::<Error>()
        .is_some_and(Error::is_prepare_aborted)
}

/// Whether `candidate` should replace `current` when merging two non-fatal failures across ranks:
/// primary rank errors beat secondary prepare-barrier aborts.
fn prefer_failure(candidate: &Arc<Fault>, current: &Arc<Fault>) -> bool {
    !is_prepare_aborted_fault(candidate) && is_prepare_aborted_fault(current)
}

/// Preserves stamped copy/move completions (`Error::Copies`) from `other` onto `primary` when
/// `primary` itself carries none.
fn merge_finished_into(primary: Arc<Fault>, other: &Arc<Fault>) -> Arc<Fault> {
    if carries_finished_fault(&primary) {
        return primary;
    }
    let Some(finished) = other
        .downcast_ref::<Error>()
        .map(Error::finished)
        .filter(|list| !list.is_empty())
    else {
        return primary;
    };
    Arc::new(Error::Copies {
        error: Box::new(Error::Shared(primary)),
        finished: finished.to_vec(),
    })
}

/// Constructs a fatal [`Error::Invariant`] when one executing rank succeeded while another rank
/// failed on the same batch, preserving any stamped copy completions carried by `fault`.
fn partial_group_divergence(
    ok_rank: Option<u32>,
    failed_rank: Option<u32>,
    fault: &Arc<Fault>,
) -> Arc<Fault> {
    let ok_label = ok_rank.map_or_else(|| "one rank".to_owned(), |r| format!("rank {r}"));
    let fail_rank = fault
        .downcast_ref::<Error>()
        .and_then(Error::source_rank)
        .or(failed_rank);
    let fail_label = fail_rank.map_or_else(|| "another rank".to_owned(), |r| format!("rank {r}"));
    let invariant = Error::Invariant(format!(
        "ranks of a worker group disagreed on batch execution: {ok_label} succeeded while \
         {fail_label} failed: {fault}"
    ));
    let finished = fault
        .downcast_ref::<Error>()
        .map(Error::finished)
        .filter(|list| !list.is_empty());
    match finished {
        Some(list) => Arc::new(Error::Copies {
            error: Box::new(invariant),
            finished: list.to_vec(),
        }),
        None => Arc::new(invariant),
    }
}

/// Whether `fault` carries stamped copy/move completions (`Error::Copies`) that require every
/// peer rank in the group to have ended the batch and advanced its watermark before returning.
fn carries_finished_fault(fault: &Arc<Fault>) -> bool {
    fault
        .downcast_ref::<Error>()
        .is_some_and(|error| !error.finished().is_empty())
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
    if let Some(other_stats) = other.forward_stats.as_ref() {
        if !other_stats.expert_tokens.is_empty() {
            output
                .forward_stats
                .get_or_insert_with(Default::default)
                .add_expert_tokens(&other_stats.expert_tokens);
        }
        // When the leading part of a joined job carries no `stream_us` entry for a stream (for
        // example a remote rank returning a stamp without forward stats while a local rank reports
        // its completed host-tier copy time), adopt the first non-zero observation without
        // double-summing identical streams across parallel ranks.
        for (stream, &us) in &other_stats.stream_us {
            if us > 0 {
                output
                    .forward_stats
                    .get_or_insert_with(Default::default)
                    .stream_us
                    .entry(stream.clone())
                    .or_insert(us);
            }
        }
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
        Request::Seal {
            owner: a_o,
            class: a_c,
            at: a_at,
            ..
        } => matches!(
            rhs,
            Request::Seal {
                owner: b_o,
                class: b_c,
                at: b_at,
                ..
            } if a_o == b_o && a_c == b_c && a_at == b_at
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
        | Request::EvictHost { .. }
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
        | Request::Take { .. }
        | Request::SwapOut { .. }
        | Request::Admission { .. } => lhs == rhs,
    }
}

/// The stamps of a request the workers stamp.
fn stamps(request: &Request) -> Option<&storage::runtime::Stamps> {
    match request {
        Request::Detach { after, .. }
        | Request::Release { after, .. }
        | Request::Commit { after, .. }
        | Request::Seal { after, .. }
        | Request::Lend { after, .. }
        | Request::Replicate { after, .. }
        | Request::Moved { after, .. }
        | Request::Finish { after, .. } => Some(after),
        Request::Attach { .. }
        | Request::Pin { .. }
        | Request::Take { .. }
        | Request::Clone { .. }
        | Request::Evict { .. }
        | Request::EvictHost { .. }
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
        | Request::SwapOut { .. }
        | Request::Admission { .. } => None,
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
        | Request::Seal { after, .. }
        | Request::Lend { after, .. }
        | Request::Replicate { after, .. }
        | Request::Moved { after, .. }
        | Request::Finish { after, .. } => Some(after),
        Request::Attach { .. }
        | Request::Pin { .. }
        | Request::Take { .. }
        | Request::Clone { .. }
        | Request::Evict { .. }
        | Request::EvictHost { .. }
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
        | Request::SwapOut { .. }
        | Request::Admission { .. } => None,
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
/// `hlse_core::executor::Watermark` — and written with release ordering into every shared-memory
/// register pair watching the group.
pub struct Watermark {
    group: GroupId,
    /// The group's verified [`hlse_core::executor::Watermark`], kept separate from the register doorbell lock so `completed()`
    /// readers and non-advancing reports never wait behind `notify_registers()` syscalls.
    word: Mutex<hlse_core::executor::Watermark>,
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
            word: Mutex::new(hlse_core::executor::Watermark::new(ranks)),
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
    fn a_fatal_callback_reports_the_failing_rank_and_respects_outstanding_copies() {
        let finish = Request::Finish {
            copy: RequestId(42),
            ok: false,
            after: vec![(GroupId(7), 1)],
        };
        for has_copies in [false, true] {
            let (first, rejected) = Submission::pending(SubmissionId(0));
            let (second, failed) = Submission::pending(SubmissionId(1));
            let (third, pending) = Submission::pending(SubmissionId(2));
            let (tx, rx) = std::sync::mpsc::channel();
            first
                .for_rank(0)
                .joined(vec![second.for_rank(1), third.for_rank(2)])
                .on_complete(move |status| tx.send(status).unwrap());
            if has_copies {
                rejected.finish(Status::Failed(Arc::new(Error::Copies {
                    error: Box::new(Error::Invalid("rejected".into())),
                    finished: vec![finish.clone()],
                })));
            }
            failed.finish(Status::Failed(Arc::new(Error::State("lost device"))));
            if has_copies {
                assert!(matches!(
                    rx.try_recv(),
                    Err(std::sync::mpsc::TryRecvError::Empty)
                ));
                pending.finish(Status::Failed(Arc::new(Error::State("lost peer"))));
            }
            let Status::Failed(fault) = rx.try_recv().unwrap() else {
                panic!("the fatal failure must reach the callback");
            };
            let error = fault.downcast_ref::<Error>().unwrap();
            assert_eq!(error.source_rank(), Some(1));
            assert_eq!(
                error.finished(),
                if has_copies {
                    std::slice::from_ref(&finish)
                } else {
                    &[]
                }
            );
        }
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

    #[test]
    fn joined_submission_detects_partial_group_divergence_and_prioritizes_fatal_and_primary_rank_failures()
     {
        use crate::batch::ErrorCode;

        let ok_rank = |rank: u32, passing: bool| {
            let (submission, state) = Submission::pending(SubmissionId(0));
            state.finish(Status::Success((BatchOutput::default(), Vec::new())));
            let sub = submission.for_rank(rank);
            if passing { sub.passing() } else { sub }
        };
        let fail_rank = |rank: u32, error: Error| {
            let (submission, state) = Submission::pending(SubmissionId(0));
            state.finish(Status::Failed(Arc::new(error)));
            submission.for_rank(rank)
        };

        // 1. Executing rank 0 succeeded while executing rank 1 failed non-fatally: partial group
        //    execution must upgrade to fatal `Error::Invariant` (in both rank orders).
        let div_a =
            ok_rank(0, false).joined(vec![fail_rank(1, Error::Invalid("bad input".into()))]);
        let Status::Failed(fault_a) = div_a.wait() else {
            panic!("partial group divergence must fail");
        };
        let err_a = fault_a.downcast_ref::<Error>().expect("engine Error");
        assert!(err_a.is_fatal(), "partial execution must be fatal: {err_a}");
        assert_eq!(err_a.code(), ErrorCode::InvariantViolation);

        let div_b =
            fail_rank(0, Error::Invalid("bad input".into())).joined(vec![ok_rank(1, false)]);
        let Status::Failed(fault_b) = div_b.wait() else {
            panic!("symmetric partial group divergence must fail");
        };
        let err_b = fault_b.downcast_ref::<Error>().expect("engine Error");
        assert!(
            err_b.is_fatal(),
            "symmetric partial execution must be fatal: {err_b}"
        );
        assert_eq!(err_b.code(), ErrorCode::InvariantViolation);

        // 2. Passing rank succeeded while executing rank failed non-fatally: stays non-fatal and
        //    preserves the failing executing rank's attribution and `ErrorCode::InputError`.
        let pass_a =
            ok_rank(0, true).joined(vec![fail_rank(1, Error::Invalid("bad input".into()))]);
        let Status::Failed(fault_pa) = pass_a.wait() else {
            panic!("executing rank failure must propagate");
        };
        let err_pa = fault_pa.downcast_ref::<Error>().expect("engine Error");
        assert!(
            !err_pa.is_fatal(),
            "passing rank must not trigger divergence: {err_pa}"
        );
        assert_eq!(err_pa.source_rank(), Some(1));
        assert_eq!(err_pa.code(), ErrorCode::InputError);

        let pass_then_execution = ok_rank(0, true).joined(vec![
            fail_rank(1, Error::Invalid("bad input".into())),
            ok_rank(2, false),
        ]);
        let Status::Failed(fault) = pass_then_execution.wait() else {
            panic!("executing ranks disagreed on whether the batch ran");
        };
        assert!(fault.downcast_ref::<Error>().unwrap().is_fatal());

        let pass_b =
            fail_rank(0, Error::Invalid("bad input".into())).joined(vec![ok_rank(1, true)]);
        let Status::Failed(fault_pb) = pass_b.wait() else {
            panic!("executing rank 0 failure must propagate");
        };
        let err_pb = fault_pb.downcast_ref::<Error>().expect("engine Error");
        assert!(!err_pb.is_fatal());
        assert_eq!(err_pb.source_rank(), Some(0));
        assert_eq!(err_pb.code(), ErrorCode::InputError);

        // 3. Fatal failure on rank 1 beats non-fatal failure on rank 0 while preserving stamped
        //    copy-failure completions from rank 0.
        let finish = Request::Finish {
            copy: RequestId(99),
            ok: false,
            after: vec![(GroupId(3), 7)],
        };
        let r0_copies = fail_rank(
            0,
            Error::Copies {
                error: Box::new(Error::Invalid("rank 0 input".into())),
                finished: vec![finish.clone()],
            },
        );
        let r1_fatal = fail_rank(1, Error::Invariant("rank 1 invariant".into()));
        let Status::Failed(fault_fatal) = r0_copies.joined(vec![r1_fatal]).wait() else {
            panic!("joined fatal failure must fail");
        };
        let err_fatal = fault_fatal.downcast_ref::<Error>().expect("engine Error");
        assert!(err_fatal.is_fatal());
        assert_eq!(err_fatal.source_rank(), Some(1));
        assert_eq!(err_fatal.code(), ErrorCode::InvariantViolation);
        assert_eq!(err_fatal.finished(), &[finish][..]);

        // 4. Primary non-fatal failure on rank 1 beats secondary `PrepareAborted` on rank 0.
        let aborted_r0 = fail_rank(
            0,
            Error::PrepareAborted {
                reason: "peer aborted prepare".into(),
            },
        );
        let primary_r1 = fail_rank(1, Error::Invalid("shape mismatch".into()));
        let Status::Failed(fault_prim) = aborted_r0.joined(vec![primary_r1]).wait() else {
            panic!("joined primary failure must fail");
        };
        let err_prim = fault_prim.downcast_ref::<Error>().expect("engine Error");
        assert!(!err_prim.is_fatal());
        assert_eq!(err_prim.source_rank(), Some(1));
        assert_eq!(err_prim.code(), ErrorCode::InputError);
    }
}
