//! Verified deployment revision lifecycle state machine
//! (`tools/verification/convergence/model/Revisions.tla` and `RevisionsSafety.tla`).
//!
//! [`Revisions`] governs the persistent revision directory (`backends/daemon/src/package/revision.rs`)
//! and enforces every safety property of `RevisionsSafety.tla` across normal operation, update
//! rollbacks, pruning, and leader crash/restart:
//!
//! - **C1 (`CurrentConverged`)**: `current`, whenever present, names a stored revision whose
//!   result is [`RevisionResult::Converged`].
//! - **C1 (`CurrentCommitted`)**: `current` never names a revision whose update rolled back or
//!   was abandoned.
//! - **C1 (`ServesCurrent`)**: `serves` always equals `current` — including after leader crash
//!   and restart (preventing the `StartNewest` hazard).
//! - **C1 (`WaitsForCommitted`)**: A converging change is never ended as refused/rolled-back
//!   while another revision's committed update is still in flight (preventing `RefuseCommitted`).
//! - **C11 (`CurrentKept`)**: `current` is monotonically non-decreasing across every transition,
//!   including leader restarts and pruning.
//! - **Pruning safety**: Neither `current` nor any `Converging` revision is ever pruned
//!   (preventing `PruneCurrent`).

use vstd::prelude::*;

use crate::collections::{DenseMap, FifoQueue};
use crate::machine::Machine;

verus! {

/// Monotonically increasing revision number (`>= 1`).
pub type RevisionId = u64;

/// Lifecycle state of one stored revision.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RevisionResult {
    Converging,
    Converged,
    RolledBack,
    Abandoned,
}

/// Terminal non-converged outcome for [`Input::End`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EndOutcome {
    RolledBack,
    Abandoned,
}

/// In-flight update tracking for coupling [`Revisions`] with [`crate::updater::Updater`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct InFlightUpdate {
    pub rev: RevisionId,
    pub committed: bool,
}

/// Every input reaching [`Revisions`] through [`Machine::take`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Input {
    /// Allocate and begin the next monotonic revision (`max_rev + 1`) when none is converging.
    Begin,
    /// Record that the update for `rev` is in flight (optionally already committed). Once an
    /// in-flight update reaches `committed = true`, it cannot revert to uncommitted.
    UpdateMoved { rev: RevisionId, committed: bool },
    /// Record that the update for `rev` ended (`committed = true` or failed/rolled-back).
    UpdateEnded { rev: RevisionId, committed: bool },
    /// Converge `rev` (making it `current` and `serves`) and prune old non-protected revisions
    /// beyond `kept`. Refused if `rev` is not converging, its update is in flight uncommitted,
    /// or its update already failed.
    Converge { rev: RevisionId },
    /// End a converging revision without converging (`RolledBack` or `Abandoned`). Refused if
    /// another revision's committed update is still in flight (`WaitsForCommitted`).
    End { rev: RevisionId, outcome: EndOutcome },
    /// Explicitly discard a stored revision. Refused for `current` and any converging revision.
    Discard { rev: RevisionId },
    /// Leader restart after crash: abandon any converging revision, drop volatile in-flight
    /// update state, and serve `current` (if any).
    Restart,
}

/// Every output emitted by [`Revisions`] through [`Machine::next`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Output {
    /// Persist a new converging revision directory `rev`.
    Begin { rev: RevisionId },
    /// Atomically point `current` to `rev` and remove `pruned` old revision directories.
    Converged {
        rev: RevisionId,
        pruned: Vec<RevisionId>,
    },
    /// Record non-converged terminal outcome for `rev`; `current` stays unchanged.
    Ended {
        rev: RevisionId,
        outcome: EndOutcome,
    },
    /// Remove discarded revision directory `rev`.
    Discarded { rev: RevisionId },
    /// After restart, abandon `abandoned` (if any) and start serving `start` (`== current`).
    Restarted {
        abandoned: Option<RevisionId>,
        start: Option<RevisionId>,
    },
}

/// Pure, Verus-verified revision-directory state machine (`Revisions.tla`).
#[derive(Clone, Debug)]
pub struct Revisions {
    kept: usize,
    max_rev: RevisionId,
    current: Option<RevisionId>,
    serves: Option<RevisionId>,
    converging: Option<RevisionId>,
    in_flight: Option<InFlightUpdate>,
    revs: DenseMap<RevisionId, RevisionResult>,
    failed: DenseMap<RevisionId, ()>,
    outputs: FifoQueue<Output>,
    refused: u64,
}

impl Revisions {
    /// Monotonic comparison on `Option<RevisionId>` (`None == 0`).
    pub open spec fn spec_opt_rev(r: Option<RevisionId>) -> nat {
        match r {
            Some(v) => v as nat,
            None => 0nat,
        }
    }

    pub closed spec fn spec_current(&self) -> Option<RevisionId> { self.current }
    pub closed spec fn spec_serves(&self) -> Option<RevisionId> { self.serves }
    pub closed spec fn spec_converging(&self) -> Option<RevisionId> { self.converging }
    pub closed spec fn spec_max_rev(&self) -> RevisionId { self.max_rev }
    pub closed spec fn spec_stored_len(&self) -> nat { self.revs.keys_spec().len() }
    pub closed spec fn spec_revs(&self) -> Map<RevisionId, RevisionResult> { self.revs.map_view() }
    pub closed spec fn spec_in_flight(&self) -> Option<InFlightUpdate> { self.in_flight }
    pub closed spec fn spec_refused(&self) -> u64 { self.refused }

    /// Structural and safety invariant matching `RevisionsSafety.tla`.
    pub closed spec fn spec_inv(&self) -> bool {
        &&& self.kept >= 1
        &&& self.revs.wf()
        &&& self.failed.wf()
        &&& self.outputs.wf()
        // Monotonic revision bounds (>= 1 and <= max_rev).
        &&& forall|n: RevisionId|
            self.revs.dom_spec().contains(n) ==> 1 <= n && n <= self.max_rev
        // CurrentConverged & CurrentCommitted.
        &&& match self.current {
            Some(c) =>
                1 <= c && c <= self.max_rev
                && self.revs.dom_spec().contains(c)
                && self.revs.map_view()[c] == RevisionResult::Converged
                && !self.failed.dom_spec().contains(c),
            None => true,
        }
        // ServesCurrent.
        &&& self.serves == self.current
        // Unique converging revision matches `self.converging`.
        &&& match self.converging {
            Some(cv) =>
                1 <= cv && cv <= self.max_rev
                && self.revs.dom_spec().contains(cv)
                && self.revs.map_view()[cv] == RevisionResult::Converging
                && (match self.current {
                    Some(c) => c < cv,
                    None => true,
                }),
            None => true,
        }
        &&& forall|n: RevisionId|
            self.revs.dom_spec().contains(n)
                && self.revs.map_view()[n] == RevisionResult::Converging
                ==> self.converging == Some(n)
    }

    /// Creates an empty revision directory keeping up to `kept` newest revisions (clamped `>= 1`).
    pub fn new(kept: usize) -> (res: Self)
        ensures
            res.spec_inv(),
            res.spec_current().is_none(),
            res.spec_serves().is_none(),
            res.spec_converging().is_none(),
    {
        let kept = if kept == 0 { 1 } else { kept };
        Self {
            kept,
            max_rev: 0,
            current: None,
            serves: None,
            converging: None,
            in_flight: None,
            revs: DenseMap::new(),
            failed: DenseMap::new(),
            outputs: FifoQueue::new(),
            refused: 0,
        }
    }

    /// The currently converged revision (`None` before first convergence).
    pub fn current(&self) -> (res: Option<RevisionId>)
        requires
            self.spec_inv(),
        ensures
            res == self.spec_current(),
    {
        self.current
    }

    /// The revision currently being served (always equals [`Self::current`]).
    pub fn serves(&self) -> (res: Option<RevisionId>)
        requires
            self.spec_inv(),
        ensures
            res == self.spec_serves(),
            res == self.spec_current(),
    {
        self.serves
    }

    /// The revision currently converging, if any.
    pub fn converging(&self) -> (res: Option<RevisionId>)
        requires
            self.spec_inv(),
        ensures
            res == self.spec_converging(),
    {
        self.converging
    }

    /// Highest revision number allocated so far (`0` if none).
    pub fn max_rev(&self) -> (res: RevisionId)
        requires
            self.spec_inv(),
        ensures
            res == self.spec_max_rev(),
    {
        self.max_rev
    }

    /// Number of stored revisions retained in the directory.
    pub fn stored_len(&self) -> (res: usize)
        requires
            self.spec_inv(),
        ensures
            res as nat == self.spec_stored_len(),
    {
        self.revs.len()
    }

    /// Stored result of revision `rev`, if present.
    pub fn result_of(&self, rev: RevisionId) -> (res: Option<RevisionResult>)
        requires
            self.spec_inv(),
        ensures
            res.is_some() <==> self.spec_revs().dom().contains(rev),
            self.spec_revs().dom().contains(rev) ==> res == Some(self.spec_revs()[rev]),
    {
        match self.revs.get(&rev) {
            Some(r) => Some(*r),
            None => None,
        }
    }

    /// Current in-flight update status, if any.
    pub fn in_flight(&self) -> (res: Option<InFlightUpdate>)
        requires
            self.spec_inv(),
        ensures
            res == self.spec_in_flight(),
    {
        self.in_flight
    }

    /// Count of refused inputs.
    pub fn refusals(&self) -> (res: u64)
        requires
            self.spec_inv(),
        ensures
            res == self.spec_refused(),
    {
        self.refused
    }

    fn refuse(&mut self)
        requires
            old(self).spec_inv(),
        ensures
            final(self).spec_inv(),
            final(self).current == old(self).current,
            final(self).revs.map_view() =~= old(self).revs.map_view(),
    {
        if self.refused < u64::MAX {
            self.refused = self.refused + 1;
        }
    }

    fn handle_begin(&mut self)
        requires
            old(self).spec_inv(),
        ensures
            final(self).spec_inv(),
            Self::spec_opt_rev(final(self).current) >= Self::spec_opt_rev(old(self).current),
    {
        if self.converging.is_some() || self.max_rev == u64::MAX {
            self.refuse();
            return;
        }
        let next = self.max_rev + 1;
        self.max_rev = next;
        self.converging = Some(next);
        let _ = self.revs.insert(next, RevisionResult::Converging);
        self.outputs.push_back(Output::Begin { rev: next });
    }

    fn handle_update_moved(&mut self, rev: RevisionId, committed: bool)
        requires
            old(self).spec_inv(),
        ensures
            final(self).spec_inv(),
            Self::spec_opt_rev(final(self).current) >= Self::spec_opt_rev(old(self).current),
    {
        if self.converging != Some(rev) || self.failed.contains_key(&rev) {
            self.refuse();
            return;
        }
        match self.in_flight {
            Some(u) if u.rev != rev || u.committed => {
                // Another update is active or this update is already committed.
                self.refuse();
            }
            _ => {
                self.in_flight = Some(InFlightUpdate { rev, committed });
            }
        }
    }

    fn handle_update_ended(&mut self, rev: RevisionId, committed: bool)
        requires
            old(self).spec_inv(),
        ensures
            final(self).spec_inv(),
            Self::spec_opt_rev(final(self).current) >= Self::spec_opt_rev(old(self).current),
    {
        // A committed in-flight update cannot end uncommitted.
        if let Some(u) = self.in_flight {
            if u.rev != rev || (u.committed && !committed) {
                self.refuse();
                return;
            }
            self.in_flight = None;
        } else if self.converging != Some(rev) {
            self.refuse();
            return;
        }
        if !committed {
            // Only mark failed if not already current (cannot fail an already-current revision).
            if self.current != Some(rev) {
                let _ = self.failed.insert(rev, ());
            }
        }
    }

    /// Prunes stored revisions strictly older than the newest `self.kept`, never removing
    /// `self.current` or any `Converging` revision.
    fn prune_old(&mut self) -> (pruned: Vec<RevisionId>)
        requires
            old(self).spec_inv(),
        ensures
            final(self).spec_inv(),
            final(self).current == old(self).current,
            final(self).serves == old(self).serves,
            final(self).converging == old(self).converging,
            final(self).max_rev == old(self).max_rev,
            forall|i: int| 0 <= i < pruned@.len() ==> Some(pruned@[i]) != final(self).current
                && Some(pruned@[i]) != final(self).converging,
    {
        let total = self.revs.len();
        if total <= self.kept {
            return Vec::new();
        }
        let target_drop = total - self.kept;
        // Collect all keys and sort ascending via simple verified selection of smallest non-protected
        // keys until `target_drop` candidates are inspected, matching `Updater.tla::Prune`.
        let mut keys: Vec<RevisionId> = Vec::with_capacity(total);
        let mut idx: usize = 0;
        while idx < total
            invariant
                self.spec_inv(),
                idx <= total,
                total == self.revs.keys_spec().len(),
                keys@.len() == idx,
                forall|k: int| 0 <= k < idx ==> keys@[k] == self.revs.keys_spec()[k],
            decreases total - idx,
        {
            keys.push(*self.revs.key_at(idx));
            idx += 1;
        }

        // Selection sort ascending on `keys` (directory holds <= ~65 revisions).
        let mut i: usize = 0;
        while i < keys.len()
            invariant
                self.spec_inv(),
                i <= keys@.len(),
                keys@.len() == total,
            decreases keys@.len() - i,
        {
            let mut min_j = i;
            let mut j = i + 1;
            while j < keys.len()
                invariant
                    self.spec_inv(),
                    i <= min_j < keys@.len(),
                    i < j <= keys@.len(),
                decreases keys@.len() - j,
            {
                if keys[j] < keys[min_j] {
                    min_j = j;
                }
                j += 1;
            }
            if min_j != i {
                let tmp = keys[i];
                let mv = keys[min_j];
                keys.set(i, mv);
                keys.set(min_j, tmp);
            }
            i += 1;
        }

        let mut pruned: Vec<RevisionId> = Vec::new();
        let mut p: usize = 0;
        while p < target_drop
            invariant
                self.spec_inv(),
                p <= target_drop,
                target_drop <= keys@.len(),
                self.current == old(self).current,
                self.serves == old(self).serves,
                self.converging == old(self).converging,
                self.max_rev == old(self).max_rev,
                forall|k: int| 0 <= k < pruned@.len() ==> Some(pruned@[k]) != self.current
                    && Some(pruned@[k]) != self.converging,
            decreases target_drop - p,
        {
            let candidate = keys[p];
            let is_current = match self.current {
                Some(c) => c == candidate,
                None => false,
            };
            let is_converging = match self.converging {
                Some(cv) => cv == candidate,
                None => false,
            };
            if !is_current && !is_converging {
                if self.revs.remove(&candidate).is_some() {
                    pruned.push(candidate);
                }
            }
            p += 1;
        }
        pruned
    }

    fn handle_converge(&mut self, rev: RevisionId)
        requires
            old(self).spec_inv(),
        ensures
            final(self).spec_inv(),
            Self::spec_opt_rev(final(self).current) >= Self::spec_opt_rev(old(self).current),
    {
        if self.converging != Some(rev) {
            self.refuse();
            return;
        }
        // ConvergeAllowed: reject if update for `rev` is in flight uncommitted or already failed.
        if let Some(u) = self.in_flight {
            if u.rev == rev && !u.committed {
                self.refuse();
                return;
            }
        }
        if self.failed.contains_key(&rev) {
            self.refuse();
            return;
        }
        let _ = self.revs.insert(rev, RevisionResult::Converged);
        self.converging = None;
        self.current = Some(rev);
        self.serves = Some(rev);
        let pruned = self.prune_old();
        self.outputs.push_back(Output::Converged { rev, pruned });
    }

    fn handle_end(&mut self, rev: RevisionId, outcome: EndOutcome)
        requires
            old(self).spec_inv(),
        ensures
            final(self).spec_inv(),
            final(self).current == old(self).current,
            // WaitsForCommitted: if another revision's committed update is in flight, no change.
            (match old(self).in_flight {
                Some(u) => u.rev != rev && u.committed,
                None => false,
            }) ==> final(self).revs.map_view() =~= old(self).revs.map_view(),
    {
        if self.converging != Some(rev) {
            self.refuse();
            return;
        }
        // EndAllowed (WaitsForCommitted): refuse ending while another committed update is in flight.
        if let Some(u) = self.in_flight {
            if u.rev != rev && u.committed {
                self.refuse();
                return;
            }
        }
        let res = match outcome {
            EndOutcome::RolledBack => RevisionResult::RolledBack,
            EndOutcome::Abandoned => RevisionResult::Abandoned,
        };
        let _ = self.revs.insert(rev, res);
        self.converging = None;
        self.outputs.push_back(Output::Ended { rev, outcome });
    }

    fn handle_discard(&mut self, rev: RevisionId)
        requires
            old(self).spec_inv(),
        ensures
            final(self).spec_inv(),
            final(self).current == old(self).current,
    {
        if !self.revs.contains_key(&rev)
            || self.current == Some(rev)
            || self.converging == Some(rev)
        {
            self.refuse();
            return;
        }
        let _ = self.revs.remove(&rev);
        self.outputs.push_back(Output::Discarded { rev });
    }

    fn handle_restart(&mut self)
        requires
            old(self).spec_inv(),
        ensures
            final(self).spec_inv(),
            final(self).current == old(self).current,
            final(self).serves == final(self).current,
            final(self).converging.is_none(),
            final(self).in_flight.is_none(),
    {
        let abandoned = self.converging;
        if let Some(cv) = abandoned {
            let _ = self.revs.insert(cv, RevisionResult::Abandoned);
            self.converging = None;
        }
        self.in_flight = None;
        self.serves = self.current;
        self.outputs.push_back(Output::Restarted {
            abandoned,
            start: self.current,
        });
    }
}

impl Machine for Revisions {
    type Input = Input;
    type Output = Output;

    closed spec fn inv(&self) -> bool {
        self.spec_inv()
    }

    closed spec fn spec_step(pre: Self, post: Self, input: Input) -> bool {
        &&& post.spec_inv()
        // C11 (`CurrentKept`): `current` never moves backwards across any transition.
        &&& Self::spec_opt_rev(post.current) >= Self::spec_opt_rev(pre.current)
        // C1 (`WaitsForCommitted`): End is refused while another revision's committed update runs.
        &&& (match input {
            Input::End { rev, .. } =>
                (match pre.in_flight {
                    Some(u) => u.rev != rev && u.committed,
                    None => false,
                }) ==> post.revs.map_view() =~= pre.revs.map_view(),
            Input::Restart =>
                post.current == pre.current
                    && post.serves == post.current
                    && post.converging.is_none(),
            _ => true,
        })
    }

    fn take(&mut self, input: Input) {
        match input {
            Input::Begin => self.handle_begin(),
            Input::UpdateMoved { rev, committed } => self.handle_update_moved(rev, committed),
            Input::UpdateEnded { rev, committed } => self.handle_update_ended(rev, committed),
            Input::Converge { rev } => self.handle_converge(rev),
            Input::End { rev, outcome } => self.handle_end(rev, outcome),
            Input::Discard { rev } => self.handle_discard(rev),
            Input::Restart => self.handle_restart(),
        }
    }

    fn next(&mut self) -> (res: Option<Output>) {
        self.outputs.pop_front()
    }
}

} // verus!

#[cfg(test)]
mod tests {
    use super::*;

    fn drain(m: &mut Revisions) -> Vec<Output> {
        let mut out = Vec::new();
        while let Some(item) = m.next() {
            out.push(item);
        }
        out
    }

    #[test]
    fn enforces_current_committed_and_waits_for_committed_and_restart_safety() {
        let mut m = Revisions::new(2);

        // Rev 1 converges cleanly without update.
        m.take(Input::Begin);
        assert_eq!(drain(&mut m), vec![Output::Begin { rev: 1 }]);
        m.take(Input::Converge { rev: 1 });
        assert_eq!(
            drain(&mut m),
            vec![Output::Converged {
                rev: 1,
                pruned: vec![],
            }]
        );
        assert_eq!(m.current(), Some(1));
        assert_eq!(m.serves(), Some(1));

        // Rev 2 starts an uncommitted update -> cannot converge while uncommitted in flight.
        m.take(Input::Begin);
        let _ = drain(&mut m);
        m.take(Input::UpdateMoved {
            rev: 2,
            committed: false,
        });
        m.take(Input::Converge { rev: 2 });
        assert_eq!(m.refusals(), 1);
        assert_eq!(m.current(), Some(1));

        // Rev 2's update rolls back -> cannot converge afterwards (`CurrentCommitted`).
        m.take(Input::UpdateEnded {
            rev: 2,
            committed: false,
        });
        m.take(Input::Converge { rev: 2 });
        assert_eq!(m.refusals(), 2);
        m.take(Input::End {
            rev: 2,
            outcome: EndOutcome::RolledBack,
        });
        assert_eq!(
            drain(&mut m),
            vec![Output::Ended {
                rev: 2,
                outcome: EndOutcome::RolledBack,
            }]
        );
        assert_eq!(m.current(), Some(1));

        // Rev 3 begins and leader crashes before convergence -> Restart abandons 3 and serves 1.
        m.take(Input::Begin);
        let _ = drain(&mut m);
        m.take(Input::Restart);
        assert_eq!(
            drain(&mut m),
            vec![Output::Restarted {
                abandoned: Some(3),
                start: Some(1),
            }]
        );
        assert_eq!(m.result_of(3), Some(RevisionResult::Abandoned));
        assert_eq!(m.current(), Some(1));
        assert_eq!(m.serves(), Some(1));
    }

    #[test]
    fn waits_for_committed_in_flight_update_and_never_prunes_current() {
        let mut m = Revisions::new(1);

        // Converge rev 1 while its committed update is still in flight (releasing old storage).
        m.take(Input::Begin);
        let _ = drain(&mut m);
        m.take(Input::UpdateMoved {
            rev: 1,
            committed: true,
        });
        m.take(Input::Converge { rev: 1 });
        let _ = drain(&mut m);
        assert_eq!(m.current(), Some(1));

        // Rev 2 begins while rev 1's committed update is still in flight: End(2) must be refused!
        m.take(Input::Begin);
        let _ = drain(&mut m);
        m.take(Input::End {
            rev: 2,
            outcome: EndOutcome::RolledBack,
        });
        assert_eq!(m.refusals(), 1);
        assert_eq!(m.converging(), Some(2));

        // Once rev 1's committed update ends, End(2) succeeds.
        m.take(Input::UpdateEnded {
            rev: 1,
            committed: true,
        });
        m.take(Input::End {
            rev: 2,
            outcome: EndOutcome::RolledBack,
        });
        assert_eq!(m.converging(), None);

        // Discarding current (1) is refused; rev 3 converges and prunes rev 1 and 2 (kept = 1).
        m.take(Input::Discard { rev: 1 });
        assert_eq!(m.refusals(), 2);
        m.take(Input::Begin);
        let _ = drain(&mut m);
        m.take(Input::Converge { rev: 3 });
        assert_eq!(
            drain(&mut m),
            vec![Output::Converged {
                rev: 3,
                pruned: vec![1, 2],
            }]
        );
        assert_eq!(m.current(), Some(3));
        assert_eq!(m.stored_len(), 1);
    }
}
