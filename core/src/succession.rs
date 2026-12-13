//! Verified predecessor live-switchover protocol state machine for the Storage Server.
//!
//! Owns every protocol phase transition, storage-descriptor deduplication, ledger pre-copy round
//! accounting, client-intake pause gating, convergence deadline enforcement, and boundary-reply
//! validation in pure `hlse-core` (verified in place with Verus, zero `assume`, `admit`,
//! `external_body`, or `unsafe`):
//! - **Strict protocol ordering**:
//!   `Proposed` -> `Copying` -> `Converging` <-> `SyncingLedger` -> `AwaitingBoundary` ->
//!   `Serving` (or `Ended` on refusal, timeout, or link failure).
//! - **Matched ledger version before boundary**: `Output::TryCheckpointBoundary { version }` and
//!   the transition to `Phase::AwaitingBoundary { version }` occur only when the successor has
//!   already acknowledged `ReplyPrepared { version }` for the exact current ledger version.
//! - **Descriptor deduplication**: every storage ID emitted in `Output::SendStorages` is recorded
//!   in `sent`; follow-up convergence rounds emit descriptors only for storage IDs not yet in
//!   `sent`.
//! - **Livelock-free convergence gating**: `pause_client_intake()` holds iff at least two ledger
//!   pre-copy rounds have been sent and the switchover is in `SyncingLedger` or `Converging`.
//! - **Terminal absorption**: once in `Phase::Serving` or `Phase::Ended`, no further state change
//!   or protocol output occurs.

use vstd::prelude::*;

use crate::collections::{DenseMap, FifoQueue};
use crate::machine::Machine;

verus! {

/// Version tuple of the ledger, interned names, placed device-region runs, and Transfer Server
/// allocations captured by a pre-copied ledger snapshot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LedgerVersion {
    pub ledger: u64,
    pub names: usize,
    pub places: u64,
    pub given: u64,
}

impl LedgerVersion {
    /// Creates a [`LedgerVersion`] from its four component versions.
    pub const fn new(ledger: u64, names: usize, places: u64, given: u64) -> Self {
        Self {
            ledger,
            names,
            places,
            given,
        }
    }

    /// Converts to the wire-format 4-tuple `(ledger, names, places, given)`.
    pub const fn to_tuple(self) -> (u64, usize, u64, u64) {
        (self.ledger, self.names, self.places, self.given)
    }
}

fn version_eq(a: LedgerVersion, b: LedgerVersion) -> (res: bool)
    ensures
        res == (a == b),
{
    a.ledger == b.ledger && a.names == b.names && a.places == b.places && a.given == b.given
}

fn opt_version_eq(a: Option<LedgerVersion>, b: LedgerVersion) -> (res: bool)
    ensures
        res == (a == Some(b)),
{
    match a {
        Some(v) => version_eq(v, b),
        None => false,
    }
}

/// Where a Storage Server live switchover under way on the predecessor stands.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Phase {
    /// `Message::Versions` was sent; awaiting `HandoverReply::Accepted`.
    Proposed,
    /// Draining initial storage descriptor batches before starting buffer-pool pre-copy.
    Copying,
    /// A pre-copied `Message::Ledger` snapshot was sent; awaiting `HandoverReply::Prepared` for
    /// `expected`.
    SyncingLedger { expected: LedgerVersion },
    /// Buffer pools are pre-copying / converging; carries the ledger version the successor
    /// already restored and tallied, if any.
    Converging { prepared: Option<LedgerVersion> },
    /// `Message::Boundary` was sent for `version`; awaiting `HandoverReply::Serving` or refusal.
    AwaitingBoundary { version: LedgerVersion },
    /// The successor confirmed it is serving under `pid`.
    Serving { pid: u32 },
    /// The switchover ended without the successor serving.
    Ended,
}

/// Why a switchover aborted or failed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AbortReason {
    /// The successor explicitly refused the handover before the boundary.
    SuccessorRefused,
    /// The successor replied out of turn for the current phase.
    UnexpectedReply,
    /// The successor prepared a ledger version different from the one expected.
    LedgerVersionMismatch {
        expected: LedgerVersion,
        found: LedgerVersion,
    },
    /// The successor did not finish preparing the ledger within the convergence deadline.
    LedgerTimeout,
    /// The server did not converge on a quiet boundary within the convergence deadline.
    ConvergenceTimeout,
    /// The switchover link or writer thread failed.
    LinkFailed,
    /// A local I/O operation (descriptor duplication, pool snapshot, or boundary encoding) failed.
    LocalError,
}

/// Every input reaching [`Succession`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Input {
    /// Successor replied `HandoverReply::Accepted`; `storages` are the live non-allocating
    /// storage IDs to pre-copy.
    ReplyAccepted { storages: Vec<u64> },
    /// Successor replied `HandoverReply::Prepared(version)`.
    ReplyPrepared { version: LedgerVersion },
    /// Successor replied `HandoverReply::Serving { pid }`.
    ReplyServing { pid: u32 },
    /// Successor replied `HandoverReply::Refused`.
    ReplyRefused,
    /// Successor sent a reply variant invalid for the protocol or unrecognized.
    UnexpectedReply,
    /// The handover link or outbox writer thread failed.
    LinkFailed,
    /// Advance one main-loop step when no reply arrived, at `elapsed_ns` since handover began.
    Step { elapsed_ns: u64 },
    /// The server main loop proved quiescent (`prove_quiescent()` succeeded) at `elapsed_ns` with
    /// ledger state version `current` and live storage IDs `storages`.
    Quiescent {
        current: LedgerVersion,
        storages: Vec<u64>,
        elapsed_ns: u64,
    },
    /// The driver successfully checkpointed and queued `Message::Boundary` onto the outbox.
    BoundarySent,
    /// A local I/O operation failed before the boundary left (descriptor clone, pool precopy, or
    /// boundary encoding).
    LocalFailure,
}

/// Every output emitted by [`Succession`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Output {
    /// Send a batch of storage descriptors for the listed storage IDs.
    SendStorages(Vec<u64>),
    /// Begin background buffer-pool pre-copy snapshots.
    BeginPoolPrecopy,
    /// Check whether the main loop is quiescent and report via [`Input::Quiescent`] if so.
    CheckConvergence,
    /// Send a `Message::Ledger` pre-copy snapshot for `version`.
    SendLedger { version: LedgerVersion },
    /// Attempt to checkpoint the buffer pools and send `Message::Boundary` for `version`, then
    /// report [`Input::BoundarySent`] if the boundary left.
    TryCheckpointBoundary { version: LedgerVersion },
    /// The successor took over and is serving under `pid`.
    Complete { pid: u32 },
    /// The successor refused the boundary after it was sent; restore taken clients and resume.
    RefusedBoundary,
    /// The switchover aborted before the boundary was accepted; the predecessor serves on.
    Aborted(AbortReason),
    /// The link failed or returned an unexpected reply after `Message::Boundary` left; the
    /// predecessor cannot safely continue serving.
    BoundaryFailed(AbortReason),
}

/// Pure, Verus-verified predecessor live-switchover protocol machine.
pub struct Succession {
    phase: Phase,
    max_descriptors: usize,
    convergence_ns: u64,
    pending: Vec<u64>,
    sent: DenseMap<u64, ()>,
    ledger_rounds: u8,
    outputs: FifoQueue<Output>,
}

impl Succession {
    /// Creates a new [`Succession`] in `Phase::Proposed` with per-frame descriptor limit
    /// `max_descriptors` (clamped to at least 1) and convergence deadline `convergence_ns`.
    pub fn new(max_descriptors: usize, convergence_ns: u64) -> (res: Self)
        ensures
            res.inv(),
            res.spec_phase() == Phase::Proposed,
            res.spec_ledger_rounds() == 0,
            res.spec_max_descriptors() >= 1,
            res.spec_convergence_ns() == convergence_ns,
    {
        let cap = if max_descriptors == 0 { 1 } else { max_descriptors };
        Self {
            phase: Phase::Proposed,
            max_descriptors: cap,
            convergence_ns,
            pending: Vec::new(),
            sent: DenseMap::new(),
            ledger_rounds: 0,
            outputs: FifoQueue::new(),
        }
    }

    pub closed spec fn spec_phase(&self) -> Phase {
        self.phase
    }

    pub closed spec fn spec_ledger_rounds(&self) -> u8 {
        self.ledger_rounds
    }

    pub closed spec fn spec_max_descriptors(&self) -> usize {
        self.max_descriptors
    }

    pub closed spec fn spec_convergence_ns(&self) -> u64 {
        self.convergence_ns
    }

    pub closed spec fn spec_sent(&self) -> Set<u64> {
        self.sent.dom_spec()
    }

    pub closed spec fn spec_is_terminal(phase: Phase) -> bool {
        match phase {
            Phase::Serving { .. } | Phase::Ended => true,
            _ => false,
        }
    }

    /// Inductive safety invariant preserved across every [`Machine::take`] and [`Machine::next`].
    pub closed spec fn spec_inv(&self) -> bool {
        &&& self.outputs.wf()
        &&& self.sent.wf()
        &&& self.max_descriptors >= 1
        &&& (!matches!(self.phase, Phase::Copying) ==> self.pending@.len() == 0)
        &&& (matches!(self.phase, Phase::Proposed | Phase::Copying) ==> self.ledger_rounds == 0)
        &&& (match self.phase {
            Phase::SyncingLedger { .. }
            | Phase::Converging { prepared: Some(_) }
            | Phase::AwaitingBoundary { .. }
            | Phase::Serving { .. } => self.ledger_rounds >= 1,
            Phase::Proposed | Phase::Copying | Phase::Converging { prepared: None } | Phase::Ended => true,
        })
    }

    /// Current switchover phase.
    pub fn phase(&self) -> (res: Phase)
        ensures
            res == self.spec_phase(),
    {
        self.phase
    }

    /// Number of `Message::Ledger` pre-copy rounds sent so far.
    pub fn ledger_rounds(&self) -> (res: u8)
        ensures
            res == self.spec_ledger_rounds(),
    {
        self.ledger_rounds
    }

    /// Whether storage `id` has already been emitted in a `SendStorages` batch.
    pub fn is_sent(&self, id: u64) -> (res: bool)
        requires
            self.inv(),
        ensures
            res <==> self.spec_sent().contains(id),
    {
        self.sent.contains_key(&id)
    }

    /// Whether the main loop pauses reading new non-child client requests so a follow-up ledger
    /// pre-copy round is guaranteed to converge without livelock.
    pub fn pause_client_intake(&self) -> (res: bool)
        ensures
            res == (self.spec_ledger_rounds() >= 2
                && matches!(
                    self.spec_phase(),
                    Phase::SyncingLedger { .. } | Phase::Converging { .. }
                )),
    {
        self.ledger_rounds >= 2
            && matches!(
                self.phase,
                Phase::SyncingLedger { .. } | Phase::Converging { .. }
            )
    }

    /// How long (in nanoseconds) the main loop may wait in `poll(2)` while this switchover
    /// converges, given `elapsed_ns` since the switchover began:
    /// - `Some(0)` while storage descriptor batches remain to send (`Phase::Copying`);
    /// - `None` while awaiting `Accepted` (`Phase::Proposed`) or after the boundary leaves;
    /// - `Some(remaining)` while converging or awaiting `Prepared`.
    pub fn wait_ns(&self, elapsed_ns: u64) -> (res: Option<u64>)
        ensures
            res == match self.spec_phase() {
                Phase::Copying => Some(0u64),
                Phase::SyncingLedger { .. } | Phase::Converging { .. } => {
                    Some(if elapsed_ns >= self.spec_convergence_ns() {
                        0u64
                    } else {
                        (self.spec_convergence_ns() - elapsed_ns) as u64
                    })
                }
                Phase::Proposed
                | Phase::AwaitingBoundary { .. }
                | Phase::Serving { .. }
                | Phase::Ended => None,
            },
    {
        match self.phase {
            Phase::Copying => Some(0),
            Phase::SyncingLedger { .. } | Phase::Converging { .. } => {
                if elapsed_ns >= self.convergence_ns {
                    Some(0)
                } else {
                    Some(self.convergence_ns - elapsed_ns)
                }
            }
            Phase::Proposed
            | Phase::AwaitingBoundary { .. }
            | Phase::Serving { .. }
            | Phase::Ended => None,
        }
    }

    /// 1-to-1 specification transition relation on `(pre, post, input)`.
    pub closed spec fn spec_transition(pre: Self, post: Self, input: Input) -> bool {
        &&& post.spec_inv()
        &&& post.max_descriptors == pre.max_descriptors
        &&& post.convergence_ns == pre.convergence_ns
        &&& (forall|id: u64| pre.sent.dom_spec().contains(id) ==> post.sent.dom_spec().contains(id))
        &&& post.ledger_rounds >= pre.ledger_rounds
        &&& (Self::spec_is_terminal(pre.phase) ==> {
            &&& post.phase == pre.phase
            &&& post.ledger_rounds == pre.ledger_rounds
            &&& post.pending@ == pre.pending@
            &&& post.sent.dom_spec() == pre.sent.dom_spec()
        })
        &&& (!Self::spec_is_terminal(pre.phase) ==> match input {
            Input::ReplyAccepted { storages } => match pre.phase {
                Phase::Proposed => {
                    &&& post.phase == Phase::Copying
                    &&& post.pending@ == storages@
                    &&& post.ledger_rounds == 0
                }
                _ => post.phase == Phase::Ended,
            },
            Input::ReplyPrepared { version } => match pre.phase {
                Phase::SyncingLedger { expected } => {
                    if version == expected {
                        &&& post.phase == Phase::Converging { prepared: Some(version) }
                        &&& post.ledger_rounds == pre.ledger_rounds
                    } else {
                        post.phase == Phase::Ended
                    }
                }
                _ => post.phase == Phase::Ended,
            },
            Input::ReplyServing { pid } => match pre.phase {
                Phase::AwaitingBoundary { .. } => {
                    &&& post.phase == Phase::Serving { pid }
                    &&& post.ledger_rounds == pre.ledger_rounds
                }
                _ => post.phase == Phase::Ended,
            },
            Input::ReplyRefused | Input::UnexpectedReply | Input::LinkFailed | Input::LocalFailure => {
                post.phase == Phase::Ended
            }
            Input::Step { elapsed_ns } => match pre.phase {
                Phase::Proposed => post.phase == Phase::Proposed,
                Phase::Copying => {
                    if pre.pending@.len() <= pre.max_descriptors {
                        post.phase == Phase::Converging { prepared: None }
                    } else {
                        post.phase == Phase::Copying
                    }
                }
                Phase::SyncingLedger { expected } => {
                    if elapsed_ns > pre.convergence_ns {
                        post.phase == Phase::Ended
                    } else {
                        post.phase == Phase::SyncingLedger { expected }
                    }
                }
                Phase::Converging { prepared } => {
                    if elapsed_ns > pre.convergence_ns {
                        post.phase == Phase::Ended
                    } else {
                        post.phase == Phase::Converging { prepared }
                    }
                }
                Phase::AwaitingBoundary { version } => {
                    post.phase == Phase::AwaitingBoundary { version }
                }
                Phase::Serving { .. } | Phase::Ended => post.phase == pre.phase,
            },
            Input::Quiescent { current, elapsed_ns, .. } => match pre.phase {
                Phase::Converging { prepared } => {
                    if elapsed_ns > pre.convergence_ns {
                        post.phase == Phase::Ended
                    } else if prepared == Some(current) {
                        &&& post.phase == Phase::Converging { prepared: Some(current) }
                        &&& post.ledger_rounds == pre.ledger_rounds
                    } else {
                        &&& post.phase == Phase::SyncingLedger { expected: current }
                        &&& post.ledger_rounds >= 1
                    }
                }
                _ => post.phase == pre.phase,
            },
            Input::BoundarySent => match pre.phase {
                Phase::Converging { prepared: Some(version) } => {
                    &&& post.phase == Phase::AwaitingBoundary { version }
                    &&& post.ledger_rounds == pre.ledger_rounds
                }
                _ => post.phase == pre.phase,
            },
        })
    }

    fn abort_active(&mut self, reason: AbortReason)
        requires
            old(self).spec_inv(),
            !Self::spec_is_terminal(old(self).phase),
        ensures
            final(self).spec_inv(),
            final(self).phase == Phase::Ended,
            final(self).max_descriptors == old(self).max_descriptors,
            final(self).convergence_ns == old(self).convergence_ns,
            final(self).ledger_rounds == old(self).ledger_rounds,
            final(self).sent.dom_spec() == old(self).sent.dom_spec(),
    {
        self.pending = Vec::new();
        let was_awaiting_boundary = matches!(self.phase, Phase::AwaitingBoundary { .. });
        self.phase = Phase::Ended;
        if was_awaiting_boundary {
            self.outputs.push_back(Output::BoundaryFailed(reason));
        } else {
            self.outputs.push_back(Output::Aborted(reason));
        }
    }

    fn step_copying(&mut self)
        requires
            old(self).spec_inv(),
            old(self).phase == Phase::Copying,
        ensures
            final(self).spec_inv(),
            final(self).max_descriptors == old(self).max_descriptors,
            final(self).convergence_ns == old(self).convergence_ns,
            final(self).ledger_rounds == old(self).ledger_rounds,
            forall|id: u64| old(self).sent.dom_spec().contains(id) ==> final(self).sent.dom_spec().contains(id),
            if old(self).pending@.len() <= old(self).max_descriptors {
                final(self).phase == Phase::Converging { prepared: None }
            } else {
                final(self).phase == Phase::Copying
            },
    {
        let total = self.pending.len();
        let count = if total <= self.max_descriptors {
            total
        } else {
            self.max_descriptors
        };
        let keep = total - count;
        let mut batch: Vec<u64> = Vec::new();
        let mut i: usize = keep;
        while i < total
            invariant
                keep <= i <= total,
                total == self.pending@.len(),
                self.sent.wf(),
                forall|id: u64| old(self).sent.dom_spec().contains(id) ==> self.sent.dom_spec().contains(id),
            decreases total - i,
        {
            let id = self.pending[i];
            let _ = self.sent.insert(id, ());
            batch.push(id);
            i = i + 1;
        }
        let mut remaining: Vec<u64> = Vec::new();
        let mut j: usize = 0;
        while j < keep
            invariant
                0 <= j <= keep,
                keep <= self.pending@.len(),
                remaining@.len() == j,
            decreases keep - j,
        {
            remaining.push(self.pending[j]);
            j = j + 1;
        }
        self.pending = remaining;
        self.outputs.push_back(Output::SendStorages(batch));
        if self.pending.len() == 0 {
            self.phase = Phase::Converging { prepared: None };
            self.outputs.push_back(Output::BeginPoolPrecopy);
            self.outputs.push_back(Output::CheckConvergence);
        }
    }

    fn emit_unsent_storages(&mut self, storages: Vec<u64>)
        requires
            old(self).spec_inv(),
        ensures
            final(self).spec_inv(),
            final(self).phase == old(self).phase,
            final(self).max_descriptors == old(self).max_descriptors,
            final(self).convergence_ns == old(self).convergence_ns,
            final(self).pending@ == old(self).pending@,
            final(self).ledger_rounds == old(self).ledger_rounds,
            forall|id: u64| old(self).sent.dom_spec().contains(id) ==> final(self).sent.dom_spec().contains(id),
    {
        let mut chunk: Vec<u64> = Vec::new();
        let mut i: usize = 0;
        while i < storages.len()
            invariant
                0 <= i <= storages@.len(),
                self.spec_inv(),
                self.phase == old(self).phase,
                self.max_descriptors == old(self).max_descriptors,
                self.convergence_ns == old(self).convergence_ns,
                self.pending@ == old(self).pending@,
                self.ledger_rounds == old(self).ledger_rounds,
                forall|id: u64| old(self).sent.dom_spec().contains(id) ==> self.sent.dom_spec().contains(id),
            decreases storages@.len() - i,
        {
            let id = storages[i];
            if !self.sent.contains_key(&id) {
                let _ = self.sent.insert(id, ());
                chunk.push(id);
                if chunk.len() >= self.max_descriptors {
                    let mut flush: Vec<u64> = Vec::new();
                    std::mem::swap(&mut chunk, &mut flush);
                    self.outputs.push_back(Output::SendStorages(flush));
                }
            }
            i = i + 1;
        }
        if chunk.len() > 0 {
            self.outputs.push_back(Output::SendStorages(chunk));
        }
    }
}

impl Machine for Succession {
    type Input = Input;
    type Output = Output;

    closed spec fn inv(&self) -> bool {
        self.spec_inv()
    }

    closed spec fn spec_step(pre: Self, post: Self, input: Self::Input) -> bool {
        Self::spec_transition(pre, post, input)
    }

    fn take(&mut self, input: Self::Input) {
        if matches!(self.phase, Phase::Serving { .. } | Phase::Ended) {
            return;
        }
        match input {
            Input::ReplyAccepted { storages } => {
                if matches!(self.phase, Phase::Proposed) {
                    self.pending = storages;
                    self.phase = Phase::Copying;
                } else {
                    self.abort_active(AbortReason::UnexpectedReply);
                }
            }
            Input::ReplyPrepared { version } => match self.phase {
                Phase::SyncingLedger { expected } => {
                    if version_eq(version, expected) {
                        self.phase = Phase::Converging {
                            prepared: Some(version),
                        };
                        self.outputs.push_back(Output::CheckConvergence);
                    } else {
                        self.abort_active(AbortReason::LedgerVersionMismatch {
                            expected,
                            found: version,
                        });
                    }
                }
                _ => {
                    self.abort_active(AbortReason::UnexpectedReply);
                }
            },
            Input::ReplyServing { pid } => {
                if matches!(self.phase, Phase::AwaitingBoundary { .. }) {
                    self.phase = Phase::Serving { pid };
                    self.outputs.push_back(Output::Complete { pid });
                } else {
                    self.abort_active(AbortReason::UnexpectedReply);
                }
            }
            Input::ReplyRefused => {
                self.pending = Vec::new();
                let was_awaiting_boundary = matches!(self.phase, Phase::AwaitingBoundary { .. });
                self.phase = Phase::Ended;
                if was_awaiting_boundary {
                    self.outputs.push_back(Output::RefusedBoundary);
                } else {
                    self.outputs
                        .push_back(Output::Aborted(AbortReason::SuccessorRefused));
                }
            }
            Input::UnexpectedReply => {
                self.abort_active(AbortReason::UnexpectedReply);
            }
            Input::LinkFailed => {
                self.abort_active(AbortReason::LinkFailed);
            }
            Input::LocalFailure => {
                self.abort_active(AbortReason::LocalError);
            }
            Input::Step { elapsed_ns } => match self.phase {
                Phase::Proposed | Phase::AwaitingBoundary { .. } | Phase::Serving { .. } | Phase::Ended => {}
                Phase::Copying => {
                    self.step_copying();
                }
                Phase::SyncingLedger { .. } => {
                    if elapsed_ns > self.convergence_ns {
                        self.abort_active(AbortReason::LedgerTimeout);
                    }
                }
                Phase::Converging { .. } => {
                    if elapsed_ns > self.convergence_ns {
                        self.abort_active(AbortReason::ConvergenceTimeout);
                    } else {
                        self.outputs.push_back(Output::CheckConvergence);
                    }
                }
            },
            Input::Quiescent {
                current,
                storages,
                elapsed_ns,
            } => {
                if let Phase::Converging { prepared } = self.phase {
                    if elapsed_ns > self.convergence_ns {
                        self.abort_active(AbortReason::ConvergenceTimeout);
                    } else if opt_version_eq(prepared, current) {
                        self.outputs
                            .push_back(Output::TryCheckpointBoundary { version: current });
                    } else {
                        self.emit_unsent_storages(storages);
                        if self.ledger_rounds < u8::MAX {
                            self.ledger_rounds = self.ledger_rounds + 1;
                        }
                        self.phase = Phase::SyncingLedger { expected: current };
                        self.outputs
                            .push_back(Output::SendLedger { version: current });
                    }
                }
            }
            Input::BoundarySent => {
                if let Phase::Converging {
                    prepared: Some(version),
                } = self.phase
                {
                    self.phase = Phase::AwaitingBoundary { version };
                }
            }
        }
    }

    fn next(&mut self) -> Option<Self::Output> {
        self.outputs.pop_front()
    }
}

} // verus!

#[cfg(test)]
mod tests {
    use super::*;
    use crate::machine::drain;

    #[test]
    fn full_handover_happy_path_deduplicates_storages_and_pauses_intake_on_round_two() {
        let mut s = Succession::new(2, 60_000_000_000);
        assert_eq!(s.phase(), Phase::Proposed);
        assert_eq!(s.wait_ns(0), None);
        assert!(!s.pause_client_intake());

        // Accepted with 3 storages -> Copying.
        s.take(Input::ReplyAccepted {
            storages: vec![10, 20, 30],
        });
        assert_eq!(s.phase(), Phase::Copying);
        assert_eq!(s.wait_ns(0), Some(0));

        // First batch drains tail of length 2.
        s.take(Input::Step { elapsed_ns: 1 });
        assert_eq!(drain(&mut s), vec![Output::SendStorages(vec![20, 30])]);
        assert_eq!(s.phase(), Phase::Copying);

        // Second batch drains final storage, starts pool pre-copy, and checks convergence.
        s.take(Input::Step { elapsed_ns: 2 });
        assert_eq!(
            drain(&mut s),
            vec![
                Output::SendStorages(vec![10]),
                Output::BeginPoolPrecopy,
                Output::CheckConvergence,
            ]
        );
        assert_eq!(s.phase(), Phase::Converging { prepared: None });
        assert!(s.is_sent(10));
        assert!(s.is_sent(20));
        assert!(s.is_sent(30));

        // Round 1: new storage 40 arrived; only 40 is emitted, then ledger v1.
        let v1 = LedgerVersion::new(1, 2, 3, 4);
        s.take(Input::Quiescent {
            current: v1,
            storages: vec![10, 20, 30, 40],
            elapsed_ns: 3,
        });
        assert_eq!(
            drain(&mut s),
            vec![
                Output::SendStorages(vec![40]),
                Output::SendLedger { version: v1 },
            ]
        );
        assert_eq!(s.phase(), Phase::SyncingLedger { expected: v1 });
        assert_eq!(s.ledger_rounds(), 1);
        assert!(!s.pause_client_intake());

        // Successor prepares v1.
        s.take(Input::ReplyPrepared { version: v1 });
        assert_eq!(drain(&mut s), vec![Output::CheckConvergence]);
        assert_eq!(s.phase(), Phase::Converging { prepared: Some(v1) });

        // Round 2: ledger advanced to v2 before boundary -> pauses client intake.
        let v2 = LedgerVersion::new(2, 2, 3, 4);
        s.take(Input::Quiescent {
            current: v2,
            storages: vec![10, 20, 30, 40],
            elapsed_ns: 4,
        });
        assert_eq!(drain(&mut s), vec![Output::SendLedger { version: v2 }]);
        assert_eq!(s.ledger_rounds(), 2);
        assert!(s.pause_client_intake());

        s.take(Input::ReplyPrepared { version: v2 });
        assert_eq!(drain(&mut s), vec![Output::CheckConvergence]);

        // Quiescent at matching v2 -> TryCheckpointBoundary, then BoundarySent -> AwaitingBoundary.
        s.take(Input::Quiescent {
            current: v2,
            storages: vec![10, 20, 30, 40],
            elapsed_ns: 5,
        });
        assert_eq!(
            drain(&mut s),
            vec![Output::TryCheckpointBoundary { version: v2 }]
        );
        s.take(Input::BoundarySent);
        assert_eq!(s.phase(), Phase::AwaitingBoundary { version: v2 });
        assert!(!s.pause_client_intake());

        // Successor confirms serving.
        s.take(Input::ReplyServing { pid: 4242 });
        assert_eq!(drain(&mut s), vec![Output::Complete { pid: 4242 }]);
        assert_eq!(s.phase(), Phase::Serving { pid: 4242 });
    }

    #[test]
    fn mismatched_prepared_version_and_boundary_refusal_end_cleanly() {
        let mut s = Succession::new(4, 100);
        s.take(Input::ReplyAccepted {
            storages: Vec::new(),
        });
        s.take(Input::Step { elapsed_ns: 0 });
        let _ = drain(&mut s);

        let v1 = LedgerVersion::new(1, 0, 0, 0);
        let v2 = LedgerVersion::new(2, 0, 0, 0);
        s.take(Input::Quiescent {
            current: v1,
            storages: Vec::new(),
            elapsed_ns: 1,
        });
        let _ = drain(&mut s);

        s.take(Input::ReplyPrepared { version: v2 });
        assert_eq!(
            drain(&mut s),
            vec![Output::Aborted(AbortReason::LedgerVersionMismatch {
                expected: v1,
                found: v2,
            })]
        );
        assert_eq!(s.phase(), Phase::Ended);

        // Refusal after BoundarySent emits RefusedBoundary.
        let mut s2 = Succession::new(4, 100);
        s2.take(Input::ReplyAccepted {
            storages: Vec::new(),
        });
        s2.take(Input::Step { elapsed_ns: 0 });
        let _ = drain(&mut s2);
        s2.take(Input::Quiescent {
            current: v1,
            storages: Vec::new(),
            elapsed_ns: 1,
        });
        let _ = drain(&mut s2);
        s2.take(Input::ReplyPrepared { version: v1 });
        let _ = drain(&mut s2);
        s2.take(Input::BoundarySent);
        s2.take(Input::ReplyRefused);
        assert_eq!(drain(&mut s2), vec![Output::RefusedBoundary]);
        assert_eq!(s2.phase(), Phase::Ended);
    }
}
