//! Executable [`Updater`] transitions, [`Machine`] implementation, and concrete-to-abstract
//! refinement proofs (`lemma_take_refines_spec_next`).
//!
//! This module holds the phases' specification view, their invariant, their queries and the
//! helpers every part of the protocol shares; each part's transitions are a child module:
//! [`claims`], [`prepare`], [`answers`], [`reports`], [`rollback`], [`programs`], [`retention`],
//! [`retirement`], [`recovery`] and [`progress`].

use vstd::prelude::*;

use crate::collections::FifoQueue;
use crate::machine::Machine;

use super::helpers::*;
#[cfg(verus_keep_ghost)]
use super::spec::*;
use super::types::*;

mod answers;
mod claims;
mod prepare;
mod programs;
mod progress;
mod recovery;
mod reports;
mod retention;
mod retirement;
mod rollback;

verus! {

// =============================================================================
// Concrete `Updater` specification view, concrete invariant, and implementation
// =============================================================================

impl Updater {
    /// Abstract view of the current continuation.
    pub closed spec fn spec_continuation(&self) -> SpecContinuation {
        match &self.continuation {
            None => SpecContinuation::None,
            Some(Continuation::CopySources { .. }) => SpecContinuation::CopySources,
            Some(Continuation::HoldSanitizers { .. }) => SpecContinuation::HoldSanitizers,
            Some(Continuation::SpawnTargets { .. }) => SpecContinuation::SpawnTargets,
            Some(Continuation::ClaimSeq { finish, .. }) => match finish {
                ClaimFinish::Prepare { .. } => SpecContinuation::ClaimPrepare,
                ClaimFinish::Abandon { .. } => SpecContinuation::ClaimAbandon,
                ClaimFinish::Commit { .. } => SpecContinuation::ClaimCommit,
                ClaimFinish::Rollback { .. } => SpecContinuation::ClaimRollback,
            },
            Some(Continuation::Programs { .. }) => SpecContinuation::Programs,
            Some(Continuation::Restarts { .. }) => SpecContinuation::Restarts,
            Some(Continuation::Publications { .. }) => SpecContinuation::Publications,
        }
    }

    /// Whether the update in flight is a recovery ([`UpdateForm::Recovery`]).
    pub closed spec fn spec_recovering(&self) -> bool {
        match &self.active {
            Some(u) => match &u.form {
                ActiveForm::Recovery(_) => true,
                _ => false,
            },
            None => false,
        }
    }

    /// Exec form of [`Self::spec_recovering`].
    fn recovering(&self) -> (res: bool)
        ensures
            res == self.spec_recovering(),
    {
        match &self.active {
            Some(u) => match &u.form {
                ActiveForm::Recovery(_) => true,
                _ => false,
            },
            None => false,
        }
    }

    /// Abstract view of an active update.
    closed spec fn spec_active_of(u: &ActiveUpdate) -> SpecActiveUpdate {
        match &u.form {
            ActiveForm::Generation => SpecActiveUpdate {
                number: u.number,
                is_epoch: false,
                digest: u.digest@,
                serving_epoch: u.serving_epoch,
                stage: u.stage,
                back: u.back,
                failed: u.failure.is_some(),
                commit_asked: u.commit_asked,
                switch_began: u.switch_began_ns.is_some(),
                trial_began: u.trial_began_ns.is_some(),
                nodes_len: u.nodes@.len(),
                acked: u.acknowledged@.to_set(),
                target_epoch: u.serving_epoch,
                launches_len: 0,
                targets_len: 0,
                parked: Set::empty(),
                serving: Set::empty(),
                draining: false,
                drained: Set::empty(),
                targets_draining: false,
                target_left: Set::empty(),
                previous_exited: Set::empty(),
                relaunch_due: Set::empty(),
                claimed: false,
                recovery: false,
            },
            ActiveForm::Recovery(r) => SpecActiveUpdate {
                number: u.number,
                is_epoch: false,
                digest: u.digest@,
                serving_epoch: u.serving_epoch,
                stage: u.stage,
                back: u.back,
                failed: u.failure.is_some(),
                commit_asked: u.commit_asked,
                switch_began: u.switch_began_ns.is_some(),
                trial_began: u.trial_began_ns.is_some(),
                nodes_len: u.nodes@.len(),
                acked: u.acknowledged@.to_set(),
                target_epoch: r.epoch,
                launches_len: 0,
                targets_len: 0,
                parked: Set::empty(),
                serving: Set::empty(),
                draining: false,
                drained: Set::empty(),
                targets_draining: false,
                target_left: Set::empty(),
                previous_exited: Set::empty(),
                relaunch_due: Set::empty(),
                claimed: false,
                recovery: true,
            },
            ActiveForm::Epoch(t) => SpecActiveUpdate {
                number: u.number,
                is_epoch: true,
                digest: u.digest@,
                serving_epoch: u.serving_epoch,
                stage: u.stage,
                back: u.back,
                failed: u.failure.is_some(),
                commit_asked: u.commit_asked,
                switch_began: u.switch_began_ns.is_some(),
                trial_began: u.trial_began_ns.is_some(),
                nodes_len: u.nodes@.len(),
                acked: u.acknowledged@.to_set(),
                target_epoch: t.plan.epoch,
                launches_len: t.plan.launches@.len(),
                targets_len: t.targets@.len(),
                parked: t.parked@.to_set(),
                serving: t.serving@.to_set(),
                draining: t.draining,
                drained: t.drained@.to_set(),
                targets_draining: t.targets_draining,
                target_left: t.target_left@.to_set(),
                previous_exited: t.previous_exited@.to_set(),
                relaunch_due: t.relaunch_due@.to_set(),
                claimed: t.claimed,
                recovery: false,
            },
        }
    }

    /// Projection of the concrete [`Updater`] onto its TLA+ abstract view [`SpecUpdater`].
    pub closed spec fn spec_view(&self) -> SpecUpdater {
        SpecUpdater {
            active: match &self.active {
                Some(u) => Some(Self::spec_active_of(u)),
                None => None,
            },
            continuation: self.spec_continuation(),
            trial_observing: self.trial_observing,
            records: records_map(self.records@),
            unavailable: unavail_set(self.unavailable@),
            retire: self.retire.queued@.to_set(),
            held: self.retire.held@.to_set(),
            retiring: self.retire.claims.is_some(),
            ended: self.ended@,
        }
    }

    /// The outputs the updater gave that the backend has not taken, oldest first.
    pub closed spec fn spec_outputs(&self) -> Seq<Output> {
        self.outputs.view()
    }

    /// The identities of the effects whose end the updater awaits.
    pub closed spec fn spec_asked(&self) -> Seq<EffectId> {
        self.asked@
    }

    /// The responses taken that answered nothing the updater asked for.
    pub closed spec fn spec_refused(&self) -> u64 {
        self.refused
    }

    /// Core structural invariant independent of whether a terminal update still awaits its
    /// continuation (`wf`, `finish_if_ended`, `claim_ready_wf`, `abandon_ready`, and
    /// `reply_{source_copied,spawned}` all share this).
    pub(super) open spec fn wf_core(&self) -> bool {
        &&& self.queue_wf()
        &&& records_wf(self.records@)
        &&& unavail_wf(self.unavailable@)
        &&& forall|i: int| 0 <= i < self.ended@.len() ==> (#[trigger] self.ended@[i]).1.spec_ended()
        &&& self.trial_observing ==> self.active.is_some()
        &&& self.active.is_none() ==> self.continuation.is_none()
        // A retirement's claims run only while no update is in flight, one step at a time.
        &&& match &self.retire.claims {
            None => true,
            Some(claims) => self.active.is_none() && claims.cursor < claims.steps@.len(),
        }
        &&& match &self.active {
            None => true,
            Some(u) => {
                &&& (u.back ==> (u.stage == Stage::Switching || u.stage == Stage::RolledBack))
                &&& (u.stage == Stage::Trial ==> (!u.back && u.switch_began_ns.is_some() && u.trial_began_ns.is_some()))
                &&& ((u.stage == Stage::Switching && !u.back) ==> u.switch_began_ns.is_some())
                &&& (self.trial_observing ==> (
                    u.stage == Stage::Trial
                    || (u.stage == Stage::Switching && u.back)
                    || u.stage.spec_ended()
                ))
                &&& idx_set_wf(u.acknowledged@, u.nodes@.len())
                &&& (u.stage == Stage::Preparing ==> forall|k: int|
                    0 <= k < u.acknowledged@.len()
                        ==> u.nodes@[u.acknowledged@[k] as int].generation.is_some())
                &&& match &u.form {
                    ActiveForm::Generation => true,
                    ActiveForm::Epoch(t) => {
                        &&& t.targets@.len() <= t.plan.launches@.len()
                        &&& idx_set_wf(t.parked@, t.targets@.len())
                        &&& idx_set_wf(t.serving@, t.targets@.len())
                        &&& idx_set_wf(t.target_left@, t.targets@.len())
                        &&& idx_set_wf(t.drained@, u.nodes@.len())
                        &&& idx_set_wf(t.previous_exited@, u.nodes@.len())
                        &&& idx_set_wf(t.relaunch_due@, u.nodes@.len())
                        &&& idx_set_wf(t.held_sanitizers@, u.nodes@.len())
                        &&& records_dom(self.records@).contains(t.plan.epoch)
                        &&& ((!u.stage.spec_ended() && u.stage != Stage::Preparing) ==> t.targets@.len() > 0)
                    }
                    ActiveForm::Recovery(r) => {
                        // A recovery commits or is abandoned once its replicas' starts ended: it has no
                        // switch, trial or rollback, and its epoch stays recorded.
                        &&& !u.back
                        &&& (u.stage == Stage::Preparing || u.stage == Stage::Committed || u.stage == Stage::Abandoned)
                        &&& !self.trial_observing
                        &&& u.nodes@.len() == 0
                        &&& records_dom(self.records@).contains(r.epoch)
                    }
                }
            }
        }
    }

    /// Continuation shape and compatibility with the active update's form and stage.
    pub(super) open spec fn continuation_wf(&self) -> bool {
        &&& match &self.continuation {
            None => true,
            Some(Continuation::CopySources { hosts, next_index, .. }) => *next_index <= hosts@.len(),
            Some(Continuation::HoldSanitizers { pending, .. }) => pending@.len() > 0,
            Some(Continuation::SpawnTargets { next_index, launches, .. }) => *next_index < launches@.len(),
            Some(Continuation::ClaimSeq { steps, cursor, ticket, awaiting, .. }) => match ticket {
                Some(_) => *cursor < steps@.len(),
                None => awaiting@.len() > 0,
            },
            Some(Continuation::Programs { pending }) => pending@.len() > 0,
            Some(Continuation::Restarts { pending }) => pending@.len() > 0,
            Some(Continuation::Publications { pending }) => pending@.len() > 0,
        }
        &&& match &self.active {
            None => true,
            Some(u) => match &u.form {
                ActiveForm::Generation => match &self.continuation {
                    None => true,
                    Some(Continuation::CopySources { .. }) =>
                        !u.back && (u.stage == Stage::Preparing || u.stage == Stage::Abandoned),
                    Some(Continuation::Programs { .. }) => u.program.is_some() && (
                        u.stage == Stage::Preparing
                        || u.stage == Stage::Switching
                        || u.stage == Stage::Abandoned
                    ),
                    _ => false,
                },
                ActiveForm::Epoch(t) => match &self.continuation {
                    None => true,
                    Some(Continuation::HoldSanitizers { pending, .. }) => {
                        &&& !u.back
                        &&& (u.stage == Stage::Preparing || u.stage == Stage::Abandoned)
                        &&& t.targets@.len() == 0
                        &&& t.plan.launches@.len() > 0
                        &&& forall|k: int| 0 <= k < pending@.len() ==> pending@[k].1 < u.nodes@.len()
                    }
                    Some(Continuation::SpawnTargets { next_index, launches, .. }) => {
                        &&& !u.back
                        &&& (u.stage == Stage::Preparing || u.stage == Stage::Abandoned)
                        &&& *next_index == t.targets@.len()
                        &&& launches@.len() == t.plan.launches@.len()
                    }
                    Some(Continuation::ClaimSeq { finish, .. }) => match finish {
                        ClaimFinish::Prepare { .. } =>
                            !u.back && (u.stage == Stage::Preparing || u.stage == Stage::Abandoned),
                        ClaimFinish::Abandon { .. } => !u.back && u.stage == Stage::Abandoned,
                        ClaimFinish::Commit { .. } => !u.back && u.stage == Stage::Committed,
                        ClaimFinish::Rollback { .. } => u.back && u.stage == Stage::Switching,
                    },
                    Some(Continuation::CopySources { .. }) => false,
                    Some(Continuation::Programs { .. }) => false,
                    Some(Continuation::Restarts { .. }) => false,
                    Some(Continuation::Publications { .. }) => false,
                },
                ActiveForm::Recovery(_) => match &self.continuation {
                    None => true,
                    Some(Continuation::Restarts { .. }) => u.stage == Stage::Preparing,
                    Some(Continuation::Publications { .. }) => u.stage == Stage::Committed,
                    _ => false,
                },
            },
        }
    }

    /// Structural and behavioral invariant of the concrete [`Updater`].
    pub closed spec fn wf(&self) -> bool {
        &&& self.wf_core()
        &&& self.continuation_wf()
        &&& match &self.active {
            None => true,
            Some(u) => !u.stage.spec_ended() || self.continuation.is_some(),
        }
    }

    /// Postcondition frame shared by every internal transition of a single `take` step:
    /// preserves `wf`, keeps the step's output prefix intact, and leaves `refused` unchanged.
    pub(super) open spec fn step_wf(pre: Self, post: Self) -> bool {
        &&& post.wf()
        &&& post.ghost_step_prefix == pre.ghost_step_prefix
        &&& post.refused == pre.refused
    }

    /// A retirement in flight runs while no update is, and its claim in flight is one of its
    /// steps.
    proof fn lemma_wf_retirement(&self)
        requires
            self.wf(),
        ensures
            match &self.retire.claims {
                Some(claims) => self.active.is_none() && claims.cursor < claims.steps@.len(),
                None => true,
            },
    {
    }

    proof fn lemma_wf_implies_spec_inv(&self)
        requires
            self.wf(),
        ensures
            spec_updater_inv(self.spec_view()),
    {
        if let Some(u) = &self.active {
            assert forall|x: usize| #[trigger] u.acknowledged@.to_set().contains(x) implies x < u.nodes@.len() by {
                let i = choose|i: int| 0 <= i < u.acknowledged@.len() && u.acknowledged@[i] == x;
                assert(u.acknowledged@[i] < u.nodes@.len());
            };
            if let ActiveForm::Epoch(t) = &u.form {
                assert forall|x: usize| #[trigger] t.parked@.to_set().contains(x) implies x < t.targets@.len() by {
                    let i = choose|i: int| 0 <= i < t.parked@.len() && t.parked@[i] == x;
                    assert(t.parked@[i] < t.targets@.len());
                };
                assert forall|x: usize| #[trigger] t.serving@.to_set().contains(x) implies x < t.targets@.len() by {
                    let i = choose|i: int| 0 <= i < t.serving@.len() && t.serving@[i] == x;
                    assert(t.serving@[i] < t.targets@.len());
                };
                assert forall|x: usize| #[trigger] t.target_left@.to_set().contains(x) implies x < t.targets@.len() by {
                    let i = choose|i: int| 0 <= i < t.target_left@.len() && t.target_left@[i] == x;
                    assert(t.target_left@[i] < t.targets@.len());
                };
                assert forall|x: usize| #[trigger] t.drained@.to_set().contains(x) implies x < u.nodes@.len() by {
                    let i = choose|i: int| 0 <= i < t.drained@.len() && t.drained@[i] == x;
                    assert(t.drained@[i] < u.nodes@.len());
                };
                assert forall|x: usize| #[trigger] t.previous_exited@.to_set().contains(x) implies x < u.nodes@.len() by {
                    let i = choose|i: int| 0 <= i < t.previous_exited@.len() && t.previous_exited@[i] == x;
                    assert(t.previous_exited@[i] < u.nodes@.len());
                };
                assert forall|x: usize| #[trigger] t.relaunch_due@.to_set().contains(x) implies x < u.nodes@.len() by {
                    let i = choose|i: int| 0 <= i < t.relaunch_due@.len() && t.relaunch_due@[i] == x;
                    assert(t.relaunch_due@[i] < u.nodes@.len());
                };
            }
        }
    }

    /// Output queue invariant: `ghost_step_prefix` is a prefix of `outputs`, and every output
    /// appended after it during the current `take` step satisfies `spec_asked_for(_, self.asked@)`.
    pub closed spec fn queue_wf(&self) -> bool {
        &&& self.outputs.wf()
        &&& self.ghost_step_prefix@.len() <= self.outputs.view().len()
        &&& self.outputs.view().subrange(0, self.ghost_step_prefix@.len() as int)
            == self.ghost_step_prefix@
        &&& forall|i: int|
            self.ghost_step_prefix@.len() <= i < self.outputs.view().len()
                ==> spec_asked_for(#[trigger] self.outputs.view()[i], self.asked@)
    }

    /// Creates an idle updater with no recorded epochs or active update.
    pub fn new() -> (res: Self)
        ensures
            res.wf(),
            res.spec_view() == spec_updater_init(),
            res.spec_outputs().len() == 0,
    {
        let res = Self {
            records: Vec::new(),
            active: None,
            continuation: None,
            trial_observing: false,
            unavailable: Vec::new(),
            retire: Retirement { queued: Vec::new(), held: Vec::new(), claims: None },
            ended: Vec::new(),
            outputs: FifoQueue::new(),
            asked: Vec::new(),
            // Identity 0 is the one a command's undelivery carries, which nothing awaits.
            next_ticket: 1,
            retention: None,
            releasing_commit: None,
            refused: 0,
            ghost_step_prefix: Ghost(Seq::empty()),
        };
        proof {
            assert(records_dom(res.records@) =~= Set::empty());
            assert(records_map(res.records@) =~= Map::empty());
            assert(unavail_set(res.unavailable@) =~= Set::empty());
            assert(res.retire.queued@.to_set() =~= Set::empty());
            assert(res.retire.held@.to_set() =~= Set::empty());
            assert(res.outputs.view().subrange(0, 0) =~= Seq::<Output>::empty());
            assert(res.spec_view() == spec_updater_init());
        }
        res
    }

    /// The responses taken that answered nothing the updater asked for: a recorded trace replayed
    /// out of order, or a response to an effect whose end was taken already.
    pub fn refusals(&self) -> u64 {
        self.refused
    }

    /// Whether any engine of a committed generation update is still releasing what it kept.
    pub closed spec fn spec_releasing_commit(&self) -> bool {
        match &self.releasing_commit {
            Some((_, engines)) => engines@.len() > 0,
            None => false,
        }
    }

    /// Abstract predicate for [`Self::is_quiescent`]: no active update, continuation, retention,
    /// retirement, post-commit generation release, or awaited effect tickets.
    pub closed spec fn spec_quiescent(&self) -> bool {
        self.active.is_none()
            && self.continuation.is_none()
            && self.retention.is_none()
            && self.retire.claims.is_none()
            && !self.spec_releasing_commit()
            && self.asked@.len() == 0
    }

    /// Whether the updater has no active update, no pending continuation, no retention or
    /// retirement in flight, no post-commit generation release in flight, and no awaited effect
    /// tickets (`Handover.tla::Quiescent`). Zero-allocation O(1) check.
    pub fn is_quiescent(&self) -> (res: bool)
        ensures
            res == self.spec_quiescent(),
    {
        let releasing = match &self.releasing_commit {
            Some((_, engines)) => engines.len() > 0,
            None => false,
        };
        self.active.is_none()
            && self.continuation.is_none()
            && self.retention.is_none()
            && self.retire.claims.is_none()
            && !releasing
            && self.asked.is_empty()
    }

    /// A committed generation update whose engines have not yet reported `Committed` or exited,
    /// keeping the update in flight in `Stage::Committed` until all engines finish releasing.
    pub fn releasing_commit(&self) -> Option<(u64, Stage)> {
        match &self.releasing_commit {
            Some((update, engines)) if engines.len() > 0 => Some((*update, Stage::Committed)),
            _ => None,
        }
    }

    /// Takes the epochs `records`, the unavailable marks `marks` and the storage awaiting
    /// retirement (`retire` awaiting it, `held` for engines not proven ended) the deployment
    /// carries over: the epoch its first launch serves, or what a daemon's previous image held. A
    /// record replaces the one of its epoch; nothing else changes. Each record is given back as
    /// [`Output::EpochRecorded`], which the backend's epoch table is written from, and the epochs
    /// awaiting retirement as [`Output::Retirable`], which the backend retires them on.
    fn adopt(
        &mut self,
        records: Vec<(u64, EpochRecord)>,
        marks: Vec<UnavailableMark>,
        retire: Vec<u64>,
        held: Vec<(u64, u64)>,
    )
        requires
            old(self).wf(),
        ensures
            Self::step_wf(*old(self), *final(self)),
            spec_updater_adopt(old(self).spec_view(), final(self).spec_view()),
    {
        let ghost pre = self.spec_view();
        let mut i: usize = 0;
        while i < records.len()
            invariant
                0 <= i <= records@.len(),
                Self::step_wf(*old(self), *self),
                self.active == old(self).active,
                self.continuation == old(self).continuation,
                self.trial_observing == old(self).trial_observing,
                self.retire == old(self).retire,
                self.ended == old(self).ended,
                pre.records.dom().subset_of(records_map(self.records@).dom()),
                pre.unavailable.subset_of(unavail_set(self.unavailable@)),
            decreases records@.len() - i,
        {
            let epoch = records[i].0;
            let record = clone_epoch_record(&records[i].1);
            let emitted = clone_epoch_record(&record);
            let ghost dom = records_dom(self.records@);
            records_insert(&mut self.records, epoch, record);
            proof {
                assert(records_dom(self.records@) =~= dom.insert(epoch));
                assert(records_map(self.records@).dom() =~= records_dom(self.records@));
                assert(records_map(old(self).records@).dom() =~= records_dom(old(self).records@));
            }
            self.emit(Output::EpochRecorded {
                epoch,
                record: emitted,
                build: None,
            });
            i = i + 1;
        }
        let mut m: usize = 0;
        while m < marks.len()
            invariant
                0 <= m <= marks@.len(),
                Self::step_wf(*old(self), *self),
                self.active == old(self).active,
                self.continuation == old(self).continuation,
                self.trial_observing == old(self).trial_observing,
                self.retire == old(self).retire,
                self.ended == old(self).ended,
                pre.records.dom().subset_of(records_map(self.records@).dom()),
                pre.unavailable.subset_of(unavail_set(self.unavailable@)),
            decreases marks@.len() - m,
        {
            let mark = clone_unavailable_mark(&marks[m]);
            unavail_insert(&mut self.unavailable, mark);
            m = m + 1;
        }
        // The storage a previous image left awaiting retirement awaits it here as it did there,
        // and a held one awaits the proof that its engines ended.
        let mut r: usize = 0;
        while r < retire.len()
            invariant
                0 <= r <= retire@.len(),
                Self::step_wf(*old(self), *self),
                self.active == old(self).active,
                self.continuation == old(self).continuation,
                self.trial_observing == old(self).trial_observing,
                self.ended == old(self).ended,
                self.retire.held == old(self).retire.held,
                self.retire.claims == old(self).retire.claims,
                pre.retire.subset_of(self.retire.queued@.to_set()),
                pre.records.dom().subset_of(records_map(self.records@).dom()),
                pre.unavailable.subset_of(unavail_set(self.unavailable@)),
            decreases retire@.len() - r,
        {
            u64_set_add(&mut self.retire.queued, retire[r]);
            r = r + 1;
        }
        let mut h: usize = 0;
        while h < held.len()
            invariant
                0 <= h <= held@.len(),
                Self::step_wf(*old(self), *self),
                self.active == old(self).active,
                self.continuation == old(self).continuation,
                self.trial_observing == old(self).trial_observing,
                self.ended == old(self).ended,
                self.retire.claims == old(self).retire.claims,
                pre.retire.subset_of(self.retire.queued@.to_set()),
                pre.held.subset_of(self.retire.held@.to_set()),
                pre.records.dom().subset_of(records_map(self.records@).dom()),
                pre.unavailable.subset_of(unavail_set(self.unavailable@)),
            decreases held@.len() - h,
        {
            pair_set_add(&mut self.retire.held, held[h]);
            h = h + 1;
        }
        if retire.len() > 0 {
            self.emit(Output::Retirable { epochs: retire });
        }
        proof { self.lemma_wf_implies_spec_inv(); }
    }

    /// Gives the next effect asked for its identity, which the effect's end carries back.
    fn issue(&mut self) -> (ticket: EffectId)
        requires
            old(self).queue_wf(),
        ensures
            final(self).queue_wf(),
            final(self).asked@.contains(ticket),
            final(self).records == old(self).records,
            final(self).active == old(self).active,
            final(self).continuation == old(self).continuation,
            final(self).trial_observing == old(self).trial_observing,
            final(self).unavailable == old(self).unavailable,
            final(self).retire == old(self).retire,
            final(self).ended == old(self).ended,
            final(self).outputs == old(self).outputs,
            final(self).ghost_step_prefix == old(self).ghost_step_prefix,
            final(self).refused == old(self).refused,
    {
        let ticket = self.next_ticket;
        self.next_ticket = sat_add(ticket, 1);
        let ghost before = self.asked@;
        self.asked.push(ticket);
        proof {
            assert(self.asked@[before.len() as int] == ticket);
            assert forall|i: int|
                self.ghost_step_prefix@.len() <= i < self.outputs.view().len()
                implies spec_asked_for(#[trigger] self.outputs.view()[i], self.asked@) by {
                assert(spec_asked_for(self.outputs.view()[i], before));
                if let Some(t) = spec_ticket(self.outputs.view()[i]) {
                    let j = choose|j: int| 0 <= j < before.len() && before[j] == t;
                    assert(self.asked@[j] == t);
                }
            };
        }
        ticket
    }

    /// Whether `done` answers an effect asked for and not yet answered.
    fn awaits(&self, done: &Done) -> (res: bool)
        ensures
            res == spec_answers(*done, self.asked@),
    {
        match &done.effect {
            Effect::Command { .. } => true,
            _ => {
                let mut i: usize = 0;
                while i < self.asked.len()
                    invariant
                        0 <= i <= self.asked@.len(),
                        forall|k: int| 0 <= k < i ==> self.asked@[k] != done.ticket,
                    decreases self.asked@.len() - i,
                {
                    if self.asked[i] == done.ticket {
                        proof { assert(self.asked@[i as int] == done.ticket); }
                        return true;
                    }
                    i = i + 1;
                }
                false
            }
        }
    }

    /// Takes `ticket`'s effect as answered: nothing awaits it anymore. The input being taken has
    /// given no output yet (`outputs.len() == ghost_step_prefix.len()`), so no output of this
    /// step is left unawaited.
    fn forget(&mut self, ticket: EffectId)
        requires
            old(self).wf(),
            old(self).outputs.view().len() == old(self).ghost_step_prefix@.len(),
        ensures
            Self::step_wf(*old(self), *final(self)),
            final(self).outputs.view().len() == final(self).ghost_step_prefix@.len(),
            final(self).spec_view() == old(self).spec_view(),
            final(self).records == old(self).records,
            final(self).active == old(self).active,
            final(self).continuation == old(self).continuation,
            final(self).trial_observing == old(self).trial_observing,
            final(self).unavailable == old(self).unavailable,
            final(self).retire == old(self).retire,
            final(self).ended == old(self).ended,
    {
        let mut found: Option<usize> = None;
        let mut i: usize = 0;
        while i < self.asked.len()
            invariant
                0 <= i <= self.asked@.len(),
                match found {
                    Some(k) => k < self.asked@.len(),
                    None => true,
                },
            decreases self.asked@.len() - i,
        {
            if self.asked[i] == ticket {
                found = Some(i);
                break;
            }
            i = i + 1;
        }
        if let Some(at) = found {
            if at < self.asked.len() {
                let _ = self.asked.remove(at);
            }
        }
        proof {
            assert(self.outputs.view().len() == self.ghost_step_prefix@.len());
        }
    }

    /// The epochs awaiting retirement: an epoch update's first claim retires them, and with no
    /// update in flight a retirement does ([`Input::Retire`]).
    pub fn retiring(&self) -> &[u64] {
        self.retire.queued.as_slice()
    }

    /// Each `(epoch, launch)` whose epoch's storage stays held until the engine of `launch` is
    /// proven ended ([`Retirement`]).
    pub fn held(&self) -> &[(u64, u64)] {
        self.retire.held.as_slice()
    }

    /// Unavailable mark for `digest`, if any.
    pub fn unavailable(&self, digest: &str) -> Option<&UnavailableMark> {
        unavail_get(&self.unavailable, digest)
    }

    /// Whether an update is currently in flight.
    pub fn is_active(&self) -> (res: bool)
        ensures
            res == self.spec_view().active.is_some(),
    {
        self.active.is_some()
    }

    /// Active `(number, stage)` when an update is in flight.
    pub fn in_flight(&self) -> Option<(u64, Stage)> {
        match &self.active {
            Some(u) => Some((u.number, u.stage)),
            None => None,
        }
    }

    /// Whether trial threshold observation is currently armed.
    pub fn trial_observing(&self) -> bool {
        self.trial_observing
    }

    /// Stage of update `number` (in-flight or recently ended).
    pub fn stage_of(&self, number: u64) -> Option<Stage> {
        if let Some(u) = &self.active {
            if u.number == number {
                return Some(u.stage);
            }
        }
        let mut i = self.ended.len();
        while i > 0
            invariant
                0 <= i <= self.ended@.len(),
            decreases i,
        {
            i = i - 1;
            if self.ended[i].0 == number {
                return Some(self.ended[i].1);
            }
        }
        None
    }

    /// Every completed update as `(number, stage)`, oldest first.
    pub fn ended_updates(&self) -> &[(u64, Stage)] {
        self.ended.as_slice()
    }

    /// Monotonic deadline (`now_ns`) at which update `number`'s trial ends and auto-commits.
    pub fn trial_ends_ns(&self, number: u64) -> Option<u64> {
        let u = match &self.active {
            Some(u) => u,
            None => return None,
        };
        if u.number != number || !stage_eq(u.stage, Stage::Trial) {
            return None;
        }
        match u.trial_began_ns {
            Some(began) => Some(sat_add(began, u.trial_ns)),
            None => None,
        }
    }

    /// Whether a commit call would currently be accepted (`Preparing`, forward `Switching`, or `Trial`).
    pub fn can_commit(&self) -> bool {
        match &self.active {
            Some(u) => match (u.stage, u.back) {
                (Stage::Preparing, _) | (Stage::Switching, false) | (Stage::Trial, _) => true,
                _ => false,
            },
            None => false,
        }
    }

    /// Monotonic time (`now_ns`) when the active update entered `Switching`, if it stands on `Trial`.
    pub fn trial_switch_began_ns(&self) -> Option<u64> {
        match &self.active {
            Some(u) if stage_eq(u.stage, Stage::Trial) => u.switch_began_ns,
            _ => None,
        }
    }

    /// Snapshot of the currently active update for reports and diagnostics.
    pub fn snapshot(&self) -> Option<UpdateSnapshot>
        requires
            self.wf(),
    {
        match &self.active {
            Some(u) => Some(Self::snapshot_of(u, self.trial_observing)),
            None => None,
        }
    }

    fn snapshot_of(u: &ActiveUpdate, trial_observed: bool) -> UpdateSnapshot
        requires
            match &u.form {
                ActiveForm::Generation => true,
                ActiveForm::Recovery(_) => true,
                ActiveForm::Epoch(t) => idx_set_wf(t.relaunch_due@, u.nodes@.len()),
            },
    {
        match &u.form {
            ActiveForm::Generation => {
                let mut max_gen: Option<u64> = None;
                let mut i: usize = 0;
                while i < u.nodes.len()
                    invariant
                        0 <= i <= u.nodes@.len(),
                    decreases u.nodes@.len() - i,
                {
                    if let Some(g) = u.nodes[i].generation {
                        max_gen = match max_gen {
                            Some(cur) if cur >= g => Some(cur),
                            _ => Some(g),
                        };
                    }
                    i = i + 1;
                }
                let form = if u.program.is_some() {
                    ChangeForm::Program
                } else {
                    ChangeForm::Generation
                };
                UpdateSnapshot {
                    number: u.number,
                    digest: clone_string(&u.digest),
                    serving_epoch: u.serving_epoch,
                    target_epoch: u.serving_epoch,
                    stage: u.stage,
                    form,
                    back: u.back,
                    failure: clone_opt_failure(&u.failure),
                    commit_asked: u.commit_asked,
                    switch_began_ns: u.switch_began_ns,
                    switched_in_ns: u.switched_in_ns,
                    trial_began_ns: u.trial_began_ns,
                    trial_observed,
                    trial_ns: u.trial_ns,
                    uncompared: clone_string_vec(u.uncompared.as_slice()),
                    claim_failed: clone_opt_string(&u.claim_failed),
                    generation: max_gen,
                    serving_count: u.nodes.len(),
                    target_launch_count: 0,
                    shrink: false,
                    build: None,
                    unserved: clone_unserved(u.unserved.as_slice()),
                    on_target: clone_unserved(u.on_target.as_slice()),
                    storage_kept: clone_string_vec(u.storage_kept.as_slice()),
                    publish_failed: clone_string_vec(u.publish_failed.as_slice()),
                }
            }
            ActiveForm::Epoch(t) => {
                let mut shrink = false;
                let mut i: usize = 0;
                while i < u.nodes.len()
                    invariant
                        0 <= i <= u.nodes@.len(),
                    decreases u.nodes@.len() - i,
                {
                    if drains_across(&u.nodes[i], t.targets.as_slice(), t.plan.target_layouts.as_slice()) {
                        shrink = true;
                        break;
                    }
                    i = i + 1;
                }
                UpdateSnapshot {
                    number: u.number,
                    digest: clone_string(&u.digest),
                    serving_epoch: u.serving_epoch,
                    target_epoch: t.plan.epoch,
                    stage: u.stage,
                    form: ChangeForm::Epoch,
                    back: u.back,
                    failure: clone_opt_failure(&u.failure),
                    commit_asked: u.commit_asked,
                    switch_began_ns: u.switch_began_ns,
                    switched_in_ns: u.switched_in_ns,
                    trial_began_ns: u.trial_began_ns,
                    trial_observed,
                    trial_ns: u.trial_ns,
                    uncompared: clone_string_vec(u.uncompared.as_slice()),
                    claim_failed: clone_opt_string(&u.claim_failed),
                    generation: t.generation,
                    serving_count: u.nodes.len(),
                    target_launch_count: t.plan.launches.len(),
                    shrink,
                    build: clone_opt_string(&t.build),
                    unserved: clone_unserved(u.unserved.as_slice()),
                    on_target: clone_unserved(u.on_target.as_slice()),
                    storage_kept: clone_string_vec(u.storage_kept.as_slice()),
                    publish_failed: clone_string_vec(u.publish_failed.as_slice()),
                }
            }
            ActiveForm::Recovery(r) => UpdateSnapshot {
                number: u.number,
                digest: clone_string(&u.digest),
                serving_epoch: u.serving_epoch,
                target_epoch: r.epoch,
                stage: u.stage,
                form: ChangeForm::Recovery,
                back: u.back,
                failure: clone_opt_failure(&u.failure),
                commit_asked: u.commit_asked,
                switch_began_ns: u.switch_began_ns,
                switched_in_ns: u.switched_in_ns,
                trial_began_ns: u.trial_began_ns,
                trial_observed,
                trial_ns: u.trial_ns,
                uncompared: clone_string_vec(u.uncompared.as_slice()),
                claim_failed: clone_opt_string(&u.claim_failed),
                generation: None,
                serving_count: r.started.len(),
                target_launch_count: r.replicas.len(),
                shrink: false,
                build: None,
                unserved: clone_unserved(u.unserved.as_slice()),
                on_target: clone_unserved(u.on_target.as_slice()),
                storage_kept: clone_string_vec(u.storage_kept.as_slice()),
                publish_failed: clone_string_vec(u.publish_failed.as_slice()),
            },
        }
    }

    /// Structural invariant check verified by the shared [`crate::harness`] and replay tests.
    ///
    /// # Errors
    ///
    /// Describes the first invariant violation found.
    #[cfg(any(test, feature = "verification", verus_keep_ghost))]
    pub fn check(&self) -> (res: Result<(), String>)
        requires
            self.wf(),
        ensures
            res is Ok,
    {
        if self.trial_observing && self.active.is_none() {
            return Err("trial_observing is armed with no active update".to_owned());
        }
        if self.active.is_none() && self.continuation.is_some() {
            return Err("continuation present with no active update".to_owned());
        }
        if self.records.len() > 1 {
            let last = self.records.len() - 1;
            let mut r: usize = 0;
            while r < last
                invariant
                    last == self.records@.len() - 1,
                    r <= last,
                    records_wf(self.records@),
                decreases last - r,
            {
                if self.records[r].0 >= self.records[r + 1].0 {
                    return Err("epoch records are not strictly sorted".to_owned());
                }
                r = r + 1;
            }
        }
        if let Some(cont) = &self.continuation {
            match cont {
                Continuation::CopySources { hosts, next_index, .. } if *next_index > hosts.len() => {
                    return Err("CopySources cursor out of range".to_owned());
                }
                Continuation::HoldSanitizers { pending } if pending.is_empty() => {
                    return Err("HoldSanitizers continuation is empty".to_owned());
                }
                Continuation::SpawnTargets { next_index, launches, .. } if *next_index >= launches.len() => {
                    return Err("SpawnTargets cursor out of range".to_owned());
                }
                Continuation::ClaimSeq { steps, cursor, ticket, awaiting, .. } => match ticket {
                    Some(_) if *cursor >= steps.len() => {
                        return Err("ClaimSeq cursor out of range".to_owned());
                    }
                    None if awaiting.is_empty() => {
                        return Err("ClaimSeq awaiting stops is empty".to_owned());
                    }
                    _ => {}
                },
                Continuation::Programs { pending } if pending.is_empty() => {
                    return Err("Programs continuation is empty".to_owned());
                }
                Continuation::Restarts { pending } if pending.is_empty() => {
                    return Err("Restarts continuation is empty".to_owned());
                }
                Continuation::Publications { pending } if pending.is_empty() => {
                    return Err("Publications continuation is empty".to_owned());
                }
                _ => {}
            }
        }
        if let Some(u) = &self.active {
            if u.stage.ended() && self.continuation.is_none() {
                return Err(fmt_ended_active(u.number));
            }
            let mut i: usize = 0;
            while i < u.acknowledged.len()
                invariant
                    0 <= i <= u.acknowledged@.len(),
                    idx_set_wf(u.acknowledged@, u.nodes@.len()),
                decreases u.acknowledged@.len() - i,
            {
                if u.acknowledged[i] >= u.nodes.len() {
                    return Err("acknowledged index out of range".to_owned());
                }
                i = i + 1;
            }
            if let ActiveForm::Epoch(t) = &u.form {
                let mut k: usize = 0;
                while k < t.parked.len()
                    invariant
                        0 <= k <= t.parked@.len(),
                        idx_set_wf(t.parked@, t.targets@.len()),
                    decreases t.parked@.len() - k,
                {
                    if t.parked[k] >= t.targets.len() {
                        return Err("parked index out of range".to_owned());
                    }
                    k = k + 1;
                }
                k = 0;
                while k < t.serving.len()
                    invariant
                        0 <= k <= t.serving@.len(),
                        idx_set_wf(t.serving@, t.targets@.len()),
                    decreases t.serving@.len() - k,
                {
                    if t.serving[k] >= t.targets.len() {
                        return Err("serving target index out of range".to_owned());
                    }
                    k = k + 1;
                }
                k = 0;
                while k < t.target_left.len()
                    invariant
                        0 <= k <= t.target_left@.len(),
                        idx_set_wf(t.target_left@, t.targets@.len()),
                    decreases t.target_left@.len() - k,
                {
                    if t.target_left[k] >= t.targets.len() {
                        return Err("target_left index out of range".to_owned());
                    }
                    k = k + 1;
                }
                k = 0;
                while k < t.drained.len()
                    invariant
                        0 <= k <= t.drained@.len(),
                        idx_set_wf(t.drained@, u.nodes@.len()),
                    decreases t.drained@.len() - k,
                {
                    if t.drained[k] >= u.nodes.len() {
                        return Err("drained index out of range".to_owned());
                    }
                    k = k + 1;
                }
                k = 0;
                while k < t.previous_exited.len()
                    invariant
                        0 <= k <= t.previous_exited@.len(),
                        idx_set_wf(t.previous_exited@, u.nodes@.len()),
                    decreases t.previous_exited@.len() - k,
                {
                    if t.previous_exited[k] >= u.nodes.len() {
                        return Err("previous_exited index out of range".to_owned());
                    }
                    k = k + 1;
                }
                k = 0;
                while k < t.relaunch_due.len()
                    invariant
                        0 <= k <= t.relaunch_due@.len(),
                        idx_set_wf(t.relaunch_due@, u.nodes@.len()),
                    decreases t.relaunch_due@.len() - k,
                {
                    if t.relaunch_due[k] >= u.nodes.len() {
                        return Err("relaunch_due index out of range".to_owned());
                    }
                    k = k + 1;
                }
                k = 0;
                while k < t.held_sanitizers.len()
                    invariant
                        0 <= k <= t.held_sanitizers@.len(),
                        idx_set_wf(t.held_sanitizers@, u.nodes@.len()),
                    decreases t.held_sanitizers@.len() - k,
                {
                    if t.held_sanitizers[k] >= u.nodes.len() {
                        return Err("held_sanitizers index out of range".to_owned());
                    }
                    k = k + 1;
                }
            }
        }
        Ok(())
    }

    // -------------------------------------------------------------------------
    // Internal state-machine helpers
    // -------------------------------------------------------------------------

    fn emit(&mut self, output: Output)
        requires
            old(self).queue_wf(),
            spec_asked_for(output, old(self).asked@),
        ensures
            final(self).queue_wf(),
            final(self).records == old(self).records,
            final(self).active == old(self).active,
            final(self).continuation == old(self).continuation,
            final(self).trial_observing == old(self).trial_observing,
            final(self).unavailable == old(self).unavailable,
            final(self).retire == old(self).retire,
            final(self).ended == old(self).ended,
            final(self).asked == old(self).asked,
            final(self).next_ticket == old(self).next_ticket,
            final(self).retention == old(self).retention,
            final(self).releasing_commit == old(self).releasing_commit,
            final(self).ghost_step_prefix == old(self).ghost_step_prefix,
            final(self).refused == old(self).refused,
    {
        let ghost before = self.outputs.view();
        let ghost pfx = self.ghost_step_prefix@;
        self.outputs.push_back(output);
        proof {
            assert(self.outputs.view().subrange(0, pfx.len() as int) =~= pfx);
            assert forall|i: int| pfx.len() <= i < self.outputs.view().len()
                implies spec_asked_for(#[trigger] self.outputs.view()[i], self.asked@) by {
                if i < before.len() {
                    assert(self.outputs.view()[i] == before[i]);
                } else {
                    assert(self.outputs.view()[i] == output);
                }
            };
        }
    }

    /// Removes `(host, launch)` from `self.releasing_commit` when an engine reports `Committed`,
    /// exits (`update == None`), or fails delivery of `EngineCommand::Commit`.
    pub(super) fn settle_releasing_commit(&mut self, host: &str, launch: u64, update: Option<u64>)
        requires
            old(self).wf(),
        ensures
            Self::step_wf(*old(self), *final(self)),
            final(self).records == old(self).records,
            final(self).active == old(self).active,
            final(self).continuation == old(self).continuation,
            final(self).trial_observing == old(self).trial_observing,
            final(self).unavailable == old(self).unavailable,
            final(self).retire == old(self).retire,
            final(self).ended == old(self).ended,
            final(self).asked == old(self).asked,
            final(self).retention == old(self).retention,
            final(self).outputs == old(self).outputs,
            final(self).spec_view() == old(self).spec_view(),
    {
        let Some((active_update, engines)) = self.releasing_commit.take() else {
            return;
        };
        let matches_update = match update {
            None => true,
            Some(u) => u == active_update || u == 0,
        };
        if !matches_update {
            self.releasing_commit = Some((active_update, engines));
            return;
        }
        let mut kept: Vec<(String, u64)> = Vec::new();
        let mut i: usize = 0;
        while i < engines.len()
            invariant
                0 <= i <= engines@.len(),
            decreases engines@.len() - i,
        {
            if !(engines[i].1 == launch && str_eq(engines[i].0.as_str(), host)) {
                kept.push((clone_string(&engines[i].0), engines[i].1));
            }
            i = i + 1;
        }
        if kept.len() > 0 {
            self.releasing_commit = Some((active_update, kept));
        }
    }

    /// Emits [`Output::GiveUpEpochs`] once per host hosting any target of an abandoned or
    /// rolled-back epoch update so Storage Server releases the target's booking immediately.
    pub(super) fn emit_give_up_targets(&mut self)
        requires
            old(self).wf_core(),
        ensures
            final(self).wf_core(),
            final(self).continuation == old(self).continuation,
            final(self).records == old(self).records,
            final(self).trial_observing == old(self).trial_observing,
            final(self).unavailable == old(self).unavailable,
            final(self).retire == old(self).retire,
            final(self).ended == old(self).ended,
            final(self).asked == old(self).asked,
            final(self).retention == old(self).retention,
            final(self).releasing_commit == old(self).releasing_commit,
            final(self).ghost_step_prefix == old(self).ghost_step_prefix,
            final(self).refused == old(self).refused,
            final(self).spec_view() == old(self).spec_view(),
            final(self).continuation_wf() == old(self).continuation_wf(),
            final(self).wf() == old(self).wf(),
            match (&old(self).active, &final(self).active) {
                (None, None) => true,
                (Some(a), Some(b)) => {
                    &&& b.number == a.number
                    &&& b.stage == a.stage
                    &&& b.back == a.back
                    &&& b.nodes@ == a.nodes@
                    &&& b.acknowledged@ == a.acknowledged@
                    &&& b.program == a.program
                    &&& match (&a.form, &b.form) {
                        (ActiveForm::Generation, ActiveForm::Generation) => true,
                        (ActiveForm::Recovery(r1), ActiveForm::Recovery(r2)) => r1 == r2,
                        (ActiveForm::Epoch(t1), ActiveForm::Epoch(t2)) => {
                            &&& t2.plan == t1.plan
                            &&& t2.targets@ == t1.targets@
                            &&& t2.parked@ == t1.parked@
                            &&& t2.serving@ == t1.serving@
                            &&& t2.target_left@ == t1.target_left@
                            &&& t2.drained@ == t1.drained@
                            &&& t2.previous_exited@ == t1.previous_exited@
                            &&& t2.relaunch_due@ == t1.relaunch_due@
                            &&& t2.held_sanitizers@ == t1.held_sanitizers@
                        }
                        _ => false,
                    }
                }
                _ => false,
            },
    {
        let mut to_emit: Vec<(String, Vec<u64>)> = Vec::new();
        let mut update_number: u64 = 0;
        if let Some(mut u) = self.active.take() {
            let should_give_up = u.back || stage_eq(u.stage, Stage::Abandoned);
            if should_give_up {
                if let ActiveForm::Epoch(mut t) = u.form {
                    if !t.gave_up_targets {
                        t.gave_up_targets = true;
                        update_number = u.number;
                        // Group distinct target epochs per host in lexicographical host order.
                        let mut i: usize = 0;
                        while i < t.targets.len()
                            invariant
                                0 <= i <= t.targets@.len(),
                            decreases t.targets@.len() - i,
                        {
                            let host = &t.targets[i].host;
                            let epoch = t.targets[i].epoch;
                            let mut pos: usize = 0;
                            let mut found = false;
                            while pos < to_emit.len()
                                invariant_except_break
                                    !found,
                                invariant
                                    0 <= pos <= to_emit@.len(),
                                ensures
                                    found ==> pos < to_emit@.len(),
                                decreases to_emit@.len() - pos,
                            {
                                if str_eq(to_emit[pos].0.as_str(), host.as_str()) {
                                    found = true;
                                    break;
                                }
                                if str_lt(host.as_str(), to_emit[pos].0.as_str()) {
                                    break;
                                }
                                pos = pos + 1;
                            }
                            if found {
                                let mut entry = (String::new(), Vec::new());
                                to_emit.set_and_swap(pos, &mut entry);
                                if !u64_vec_contains(entry.1.as_slice(), epoch) {
                                    entry.1.push(epoch);
                                }
                                to_emit.set_and_swap(pos, &mut entry);
                            } else {
                                let mut epochs: Vec<u64> = Vec::new();
                                epochs.push(epoch);
                                to_emit.insert(pos, (clone_string(host), epochs));
                            }
                            i = i + 1;
                        }
                    }
                    u.form = ActiveForm::Epoch(t);
                }
            }
            self.active = Some(u);
        }
        let mut ei: usize = 0;
        while ei < to_emit.len()
            invariant
                0 <= ei <= to_emit@.len(),
                self.wf_core(),
                self.continuation == old(self).continuation,
                self.records == old(self).records,
                self.trial_observing == old(self).trial_observing,
                self.unavailable == old(self).unavailable,
                self.retire == old(self).retire,
                self.ended == old(self).ended,
                self.asked == old(self).asked,
                self.retention == old(self).retention,
                self.releasing_commit == old(self).releasing_commit,
                self.ghost_step_prefix == old(self).ghost_step_prefix,
                self.refused == old(self).refused,
                self.spec_view() == old(self).spec_view(),
                self.continuation_wf() == old(self).continuation_wf(),
                self.wf() == old(self).wf(),
                match (&old(self).active, &self.active) {
                    (None, None) => true,
                    (Some(a), Some(b)) => {
                        &&& b.number == a.number
                        &&& b.stage == a.stage
                        &&& b.back == a.back
                        &&& b.nodes@ == a.nodes@
                        &&& b.acknowledged@ == a.acknowledged@
                        &&& b.program == a.program
                        &&& match (&a.form, &b.form) {
                            (ActiveForm::Generation, ActiveForm::Generation) => true,
                            (ActiveForm::Recovery(r1), ActiveForm::Recovery(r2)) => r1 == r2,
                            (ActiveForm::Epoch(t1), ActiveForm::Epoch(t2)) => {
                                &&& t2.plan == t1.plan
                                &&& t2.targets@ == t1.targets@
                                &&& t2.parked@ == t1.parked@
                                &&& t2.serving@ == t1.serving@
                                &&& t2.target_left@ == t1.target_left@
                                &&& t2.drained@ == t1.drained@
                                &&& t2.previous_exited@ == t1.previous_exited@
                                &&& t2.relaunch_due@ == t1.relaunch_due@
                                &&& t2.held_sanitizers@ == t1.held_sanitizers@
                            }
                            _ => false,
                        }
                    }
                    _ => false,
                },
            decreases to_emit@.len() - ei,
        {
            let host = clone_string(&to_emit[ei].0);
            let epochs = clone_u64_vec(to_emit[ei].1.as_slice());
            self.emit(Output::GiveUpEpochs {
                update: update_number,
                host,
                epochs,
            });
            ei = ei + 1;
        }
    }

    /// Marks every recorded epoch in `epochs` as switched to `target_modules` (retaining its
    /// previous modules and moving `Serving` to `Trial`) and emits [`Output::EpochRecorded`].
    fn record_epochs_switched(&mut self, epochs: &[u64], target_modules: &String)
        requires
            old(self).wf(),
        ensures
            Self::step_wf(*old(self), *final(self)),
            final(self).active == old(self).active,
            final(self).continuation == old(self).continuation,
            final(self).trial_observing == old(self).trial_observing,
            final(self).unavailable == old(self).unavailable,
            final(self).retire == old(self).retire,
            final(self).ended == old(self).ended,
    {
        let mut i: usize = 0;
        while i < epochs.len()
            invariant
                0 <= i <= epochs@.len(),
                Self::step_wf(*old(self), *self),
                self.active == old(self).active,
                self.continuation == old(self).continuation,
                self.trial_observing == old(self).trial_observing,
                self.unavailable == old(self).unavailable,
                self.retire == old(self).retire,
                self.ended == old(self).ended,
            decreases epochs@.len() - i,
        {
            let epoch = epochs[i];
            if let Some(ridx) = records_find(&self.records, epoch) {
                let mut rec = clone_epoch_record(&self.records[ridx].1);
                let before = rec.modules;
                rec.modules = clone_string(target_modules);
                rec.previous = Some(before);
                if epoch_status_eq(rec.status, EpochRecordState::Serving) {
                    rec.status = EpochRecordState::Trial;
                }
                let emitted = clone_epoch_record(&rec);
                records_insert(&mut self.records, epoch, rec);
                self.emit(Output::EpochRecorded {
                    epoch,
                    record: emitted,
                    build: None,
                });
            }
            i = i + 1;
        }
    }

    /// Commits every recorded epoch in `epochs` (clearing `previous` and restoring `Serving`)
    /// and emits [`Output::EpochRecorded`].
    fn record_epochs_committed(&mut self, epochs: &[u64])
        requires
            old(self).wf(),
        ensures
            Self::step_wf(*old(self), *final(self)),
            final(self).active == old(self).active,
            final(self).continuation == old(self).continuation,
            final(self).trial_observing == old(self).trial_observing,
            final(self).unavailable == old(self).unavailable,
            final(self).retire == old(self).retire,
            final(self).ended == old(self).ended,
    {
        let mut i: usize = 0;
        while i < epochs.len()
            invariant
                0 <= i <= epochs@.len(),
                Self::step_wf(*old(self), *self),
                self.active == old(self).active,
                self.continuation == old(self).continuation,
                self.trial_observing == old(self).trial_observing,
                self.unavailable == old(self).unavailable,
                self.retire == old(self).retire,
                self.ended == old(self).ended,
            decreases epochs@.len() - i,
        {
            let epoch = epochs[i];
            if let Some(ridx) = records_find(&self.records, epoch) {
                let mut rec = clone_epoch_record(&self.records[ridx].1);
                rec.previous = None;
                rec.status = EpochRecordState::Serving;
                let emitted = clone_epoch_record(&rec);
                records_insert(&mut self.records, epoch, rec);
                self.emit(Output::EpochRecorded {
                    epoch,
                    record: emitted,
                    build: None,
                });
            }
            i = i + 1;
        }
    }

    /// Restores every recorded epoch in `epochs` back to its `previous` modules and `Serving`
    /// status, and emits [`Output::EpochRecorded`].
    fn record_epochs_rolled_back(&mut self, epochs: &[u64])
        requires
            old(self).wf(),
        ensures
            Self::step_wf(*old(self), *final(self)),
            final(self).active == old(self).active,
            final(self).continuation == old(self).continuation,
            final(self).trial_observing == old(self).trial_observing,
            final(self).unavailable == old(self).unavailable,
            final(self).retire == old(self).retire,
            final(self).ended == old(self).ended,
    {
        let mut i: usize = 0;
        while i < epochs.len()
            invariant
                0 <= i <= epochs@.len(),
                Self::step_wf(*old(self), *self),
                self.active == old(self).active,
                self.continuation == old(self).continuation,
                self.trial_observing == old(self).trial_observing,
                self.unavailable == old(self).unavailable,
                self.retire == old(self).retire,
                self.ended == old(self).ended,
            decreases epochs@.len() - i,
        {
            let epoch = epochs[i];
            if let Some(ridx) = records_find(&self.records, epoch) {
                let mut rec = clone_epoch_record(&self.records[ridx].1);
                if let Some(prev) = rec.previous.take() {
                    rec.modules = prev;
                }
                rec.status = EpochRecordState::Serving;
                let emitted = clone_epoch_record(&rec);
                records_insert(&mut self.records, epoch, rec);
                self.emit(Output::EpochRecorded {
                    epoch,
                    record: emitted,
                    build: None,
                });
            }
            i = i + 1;
        }
    }

    /// Emits each prepared `EngineCommand::Drain` tuple `(host, launch, epoch, shrink, lend, complete)`.
    fn emit_drain_commands(&mut self, drain_cmds: &[(String, u64, u64, bool, bool, bool)])
        requires
            old(self).queue_wf(),
        ensures
            final(self).queue_wf(),
            final(self).records == old(self).records,
            final(self).active == old(self).active,
            final(self).continuation == old(self).continuation,
            final(self).trial_observing == old(self).trial_observing,
            final(self).unavailable == old(self).unavailable,
            final(self).retire == old(self).retire,
            final(self).ended == old(self).ended,
            final(self).asked == old(self).asked,
            final(self).next_ticket == old(self).next_ticket,
            final(self).releasing_commit == old(self).releasing_commit,
            final(self).ghost_step_prefix == old(self).ghost_step_prefix,
            final(self).refused == old(self).refused,
    {
        let mut di: usize = 0;
        while di < drain_cmds.len()
            invariant
                0 <= di <= drain_cmds@.len(),
                self.queue_wf(),
                self.records == old(self).records,
                self.active == old(self).active,
                self.continuation == old(self).continuation,
                self.trial_observing == old(self).trial_observing,
                self.unavailable == old(self).unavailable,
                self.retire == old(self).retire,
                self.ended == old(self).ended,
                self.asked == old(self).asked,
                self.next_ticket == old(self).next_ticket,
                self.releasing_commit == old(self).releasing_commit,
                self.ghost_step_prefix == old(self).ghost_step_prefix,
                self.refused == old(self).refused,
            decreases drain_cmds@.len() - di,
        {
            let (ref host, launch, epoch, shrink, lend, complete) = drain_cmds[di];
            self.emit(Output::Command(Command {
                host: clone_string(host),
                launch,
                command: EngineCommand::Drain {
                    epoch,
                    shrink,
                    lend,
                    complete,
                },
            }));
            di = di + 1;
        }
    }

    fn active_is_ended(&self) -> (res: bool)
        ensures
            res <==> match &self.active {
                Some(u) => u.stage.spec_ended(),
                None => false,
            },
    {
        match &self.active {
            Some(u) => u.stage.ended(),
            None => false,
        }
    }

    fn finish_if_ended(&mut self, now_ns: u64)
        requires
            old(self).wf_core(),
            old(self).continuation_wf(),
        ensures
            Self::step_wf(*old(self), *final(self)),
            final(self).records == old(self).records,
            match &old(self).active {
                Some(u) if old(self).continuation.is_none() && u.stage.spec_ended() => {
                    &&& final(self).active.is_none()
                    &&& !final(self).trial_observing
                    &&& final(self).continuation.is_none()
                    &&& final(self).ended@ == spec_ended_append(old(self).ended@, (u.number, u.stage))
                }
                _ => {
                    &&& final(self).active == old(self).active
                    &&& final(self).continuation == old(self).continuation
                    &&& final(self).trial_observing == old(self).trial_observing
                    &&& final(self).unavailable == old(self).unavailable
                    &&& final(self).retire == old(self).retire
                    &&& final(self).ended == old(self).ended
                    &&& final(self).spec_view() == old(self).spec_view()
                }
            },
    {
        if self.continuation.is_some() {
            return;
        }
        if !self.active_is_ended() {
            return;
        }
        let u = match self.active.take() {
            Some(u) => u,
            None => return,
        };
        let snapshot = Box::new(Self::snapshot_of(&u, self.trial_observing));
        let target_epoch = match &u.form {
            ActiveForm::Generation => u.serving_epoch,
            ActiveForm::Epoch(t) => t.plan.epoch,
            ActiveForm::Recovery(r) => r.epoch,
        };
        let unavailable = if stage_eq(u.stage, Stage::RolledBack) {
            match &u.failure {
                Some(failure) => Some(UnavailableMark {
                    digest: clone_string(&u.digest),
                    epoch: target_epoch,
                    reason: clone_string(&failure.reason),
                    at_ns: now_ns,
                }),
                None => None,
            }
        } else {
            None
        };
        if let Some(mark) = &unavailable {
            let m = clone_unavailable_mark(mark);
            unavail_insert(&mut self.unavailable, m);
        }
        let retire = match u.form {
            ActiveForm::Generation | ActiveForm::Recovery(_) => Vec::new(),
            ActiveForm::Epoch(t) => t.retire,
        };
        u64_vec_extend(&mut self.retire.queued, retire.as_slice());
        // Every end is kept: a decision about an update never reads an end that is gone.
        let ghost old_ended = self.ended@;
        self.ended.push((u.number, u.stage));
        proof {
            assert(self.ended@ =~= spec_ended_append(old_ended, (u.number, u.stage)));
        }
        self.trial_observing = false;
        self.emit(Output::UpdateEnded {
            number: u.number,
            stage: u.stage,
            unavailable,
            retire,
            snapshot,
        });
    }

    fn previous_epochs(u: &ActiveUpdate) -> Vec<u64> {
        let mut epochs: Vec<u64> = Vec::new();
        let mut i: usize = 0;
        while i < u.nodes.len()
            invariant
                0 <= i <= u.nodes@.len(),
            decreases u.nodes@.len() - i,
        {
            u64_set_insert_sorted(&mut epochs, u.nodes[i].epoch);
            i = i + 1;
        }
        epochs
    }

    fn previous_records(&self, u: &ActiveUpdate) -> Vec<u64>
        requires
            records_wf(self.records@),
    {
        let prev = Self::previous_epochs(u);
        let mut recorded: Vec<u64> = Vec::new();
        let mut i: usize = 0;
        while i < prev.len()
            invariant
                0 <= i <= prev@.len(),
                records_wf(self.records@),
            decreases prev@.len() - i,
        {
            if records_find(&self.records, prev[i]).is_some() {
                recorded.push(prev[i]);
            }
            i = i + 1;
        }
        if recorded.is_empty() {
            let mut single: Vec<u64> = Vec::new();
            single.push(u.serving_epoch);
            single
        } else {
            recorded
        }
    }

    fn hosts(u: &ActiveUpdate) -> Vec<String> {
        let mut hosts: Vec<String> = Vec::new();
        let mut i: usize = 0;
        while i < u.nodes.len()
            invariant
                0 <= i <= u.nodes@.len(),
            decreases u.nodes@.len() - i,
        {
            str_set_insert_sorted(&mut hosts, clone_string(&u.nodes[i].host));
            i = i + 1;
        }
        if let ActiveForm::Epoch(t) = &u.form {
            let mut j: usize = 0;
            while j < t.targets.len()
                invariant
                    0 <= j <= t.targets@.len(),
                decreases t.targets@.len() - j,
            {
                str_set_insert_sorted(&mut hosts, clone_string(&t.targets[j].host));
                j = j + 1;
            }
        }
        hosts
    }

    /// Whether every target of `t` has either left (`target_left`) or keeps serving a replica
    /// whose previous engine a rollback could not start again (`staying`), matching `Updater.tla`
    /// `TargetsGone(u) = DOMAIN u.targets`.
    fn all_targets_gone(t: &EpochUpdate) -> bool {
        let mut gi: usize = 0;
        while gi < t.targets.len()
            invariant
                0 <= gi <= t.targets@.len(),
            decreases t.targets@.len() - gi,
        {
            if !idx_set_contains(&t.target_left, gi)
                && !u64_vec_contains(&t.staying, t.targets[gi].launch)
            {
                return false;
            }
            gi = gi + 1;
        }
        true
    }

    fn node_hosts(nodes: &[Node]) -> Vec<String> {
        let mut hosts: Vec<String> = Vec::new();
        let mut i: usize = 0;
        while i < nodes.len()
            invariant
                0 <= i <= nodes@.len(),
            decreases nodes@.len() - i,
        {
            str_set_insert_sorted(&mut hosts, clone_string(&nodes[i].host));
            i = i + 1;
        }
        hosts
    }

    fn node_of(u: &ActiveUpdate, host: &str, launch: u64) -> (res: Option<(usize, bool)>)
        ensures
            match res {
                Some((idx, true)) => match &u.form {
                    ActiveForm::Epoch(t) => idx < t.targets@.len(),
                    ActiveForm::Generation | ActiveForm::Recovery(_) => false,
                },
                Some((idx, false)) => idx < u.nodes@.len(),
                None => true,
            },
    {
        if let ActiveForm::Epoch(t) = &u.form {
            let mut i: usize = 0;
            while i < t.targets.len()
                invariant
                    0 <= i <= t.targets@.len(),
                    match &u.form {
                        ActiveForm::Epoch(t2) => t2.targets@.len() == t.targets@.len(),
                        ActiveForm::Generation => false,
                        ActiveForm::Recovery(_) => false,
                    },
                decreases t.targets@.len() - i,
            {
                if t.targets[i].launch == launch && str_eq(t.targets[i].host.as_str(), host) {
                    return Some((i, true));
                }
                i = i + 1;
            }
        }
        let mut i: usize = 0;
        while i < u.nodes.len()
            invariant
                0 <= i <= u.nodes@.len(),
            decreases u.nodes@.len() - i,
        {
            if u.nodes[i].launch == launch && str_eq(u.nodes[i].host.as_str(), host) {
                return Some((i, false));
            }
            i = i + 1;
        }
        None
    }

    fn bystanders_of(u: &ActiveUpdate, epoch: u64) -> Vec<Node> {
        let mut out: Vec<Node> = Vec::new();
        if let ActiveForm::Epoch(t) = &u.form {
            let mut i: usize = 0;
            while i < t.plan.bystanders.len()
                invariant
                    0 <= i <= t.plan.bystanders@.len(),
                decreases t.plan.bystanders@.len() - i,
            {
                if t.plan.bystanders[i].epoch == epoch {
                    out.push(clone_node(&t.plan.bystanders[i]));
                }
                i = i + 1;
            }
        }
        out
    }

    fn emit_grow_on(&mut self, hosts: &[String], engines: &[Node])
        requires
            old(self).queue_wf(),
        ensures
            final(self).queue_wf(),
            final(self).records == old(self).records,
            final(self).active == old(self).active,
            final(self).continuation == old(self).continuation,
            final(self).trial_observing == old(self).trial_observing,
            final(self).unavailable == old(self).unavailable,
            final(self).retire == old(self).retire,
            final(self).ended == old(self).ended,
            final(self).ghost_step_prefix == old(self).ghost_step_prefix,
            final(self).refused == old(self).refused,
    {
        let mut heads: Vec<u64> = Vec::new();
        let mut i: usize = 0;
        while i < engines.len()
            invariant
                0 <= i <= engines@.len(),
            decreases engines@.len() - i,
        {
            if str_vec_contains(hosts, engines[i].host.as_str()) {
                let h = engines[i].head;
                if !u64_vec_contains(heads.as_slice(), h) {
                    heads.push(h);
                }
            }
            i = i + 1;
        }
        let update = match &self.active {
            Some(u) => u.number,
            None => 0,
        };
        let mut hi: usize = 0;
        while hi < heads.len()
            invariant
                0 <= hi <= heads@.len(),
                self.queue_wf(),
                self.records == old(self).records,
                self.active == old(self).active,
                self.continuation == old(self).continuation,
                self.trial_observing == old(self).trial_observing,
                self.unavailable == old(self).unavailable,
                self.retire == old(self).retire,
                self.ended == old(self).ended,
                self.ghost_step_prefix == old(self).ghost_step_prefix,
                self.refused == old(self).refused,
            decreases heads@.len() - hi,
        {
            let head = heads[hi];
            let mut ej: usize = 0;
            while ej < engines.len()
                invariant
                    0 <= ej <= engines@.len(),
                    self.queue_wf(),
                    self.records == old(self).records,
                    self.active == old(self).active,
                    self.continuation == old(self).continuation,
                    self.trial_observing == old(self).trial_observing,
                    self.unavailable == old(self).unavailable,
                    self.retire == old(self).retire,
                    self.ended == old(self).ended,
                    self.ghost_step_prefix == old(self).ghost_step_prefix,
                    self.refused == old(self).refused,
                decreases engines@.len() - ej,
            {
                if engines[ej].launch == head {
                    self.emit(Output::Command(Command {
                        host: clone_string(&engines[ej].host),
                        launch: head,
                        command: EngineCommand::Grow { update },
                    }));
                    break;
                }
                ej = ej + 1;
            }
            hi = hi + 1;
        }
    }
}

/// The order in which the steps that end a claim sequence may start one another: the claims of a
/// target epoch's preparation, abandoned meanwhile, start the abandon's claims, and those start
/// nothing more.
spec fn spec_finish_rank(finish: ClaimFinish) -> nat {
    match finish {
        ClaimFinish::Prepare { .. } => 1,
        _ => 0,
    }
}

/// Concrete-to-abstract step relation connecting every [`Updater::take`] input directly to the
/// corresponding TLA+ action (`Updater.tla` / `spec_next`).
pub open spec fn spec_updater_step_for_input(pre: SpecUpdater, post: SpecUpdater, input: Input) -> bool {
    if spec_updater_recovering(pre) {
        // A recovery moves on by the ends of its own effects alone; the exits of engines whose
        // ends prove storage held for them still prove it.
        match input {
            Input::Adopt { .. } => spec_updater_adopt(pre, post),
            Input::Done { .. } => spec_updater_recovery_done(pre, post),
            Input::Events { .. } => spec_held_proven(pre, post),
            _ => post == pre,
        }
    } else {
        spec_updater_step_unless_recovering(pre, post, input)
    }
}

/// [`spec_updater_step_for_input`] while no recovery is in flight.
pub open spec fn spec_updater_step_unless_recovering(pre: SpecUpdater, post: SpecUpdater, input: Input) -> bool {
    match input {
        Input::Adopt { .. } => spec_updater_adopt(pre, post),
        Input::Apply { spec, .. } => {
            if pre.active.is_some() || pre.retiring {
                post == pre
            } else {
                match spec.form {
                    UpdateForm::Generation | UpdateForm::Program { .. } =>
                        spec_updater_start_generation(pre, post, spec.number),
                    UpdateForm::Epoch(plan) => spec_updater_start_epoch(pre, post, spec.number, plan.epoch),
                    UpdateForm::Recovery { epoch, .. } =>
                        spec_updater_start_recovery(pre, post, spec.number, epoch),
                }
            }
        }
        Input::Events { .. } => spec_updater_events(pre, post),
        Input::Commit { .. } => spec_updater_commit(pre, post),
        Input::Rollback { .. } => spec_updater_rollback(pre, post),
        Input::Done { .. } => spec_updater_done(pre, post),
        Input::BeginTrial => spec_updater_begin_trial(pre, post),
        Input::ThresholdFailed { update, .. } => spec_updater_threshold(pre, post, update),
        Input::Tick { .. } => spec_updater_tick(pre, post),
        Input::Steer { .. } => spec_updater_steer(pre, post),
        Input::PromoteStandby { .. } | Input::Retain { .. } => post == pre,
        Input::Retire { .. } => spec_updater_retire(pre, post),
    }
}

/// The identity `output` carries when it is an effect whose end the updater awaits; `None` for a
/// command, whose undelivery is checked against the update's engines instead, and for records
/// and notices.
pub closed spec fn spec_ticket(output: Output) -> Option<EffectId> {
    match output {
        Output::CopySource(e) => Some(e.ticket),
        Output::Spawn(e) => Some(e.ticket),
        Output::Stop(e) => Some(e.ticket),
        Output::Claim(e) => Some(e.ticket),
        Output::Publish(e) => Some(e.ticket),
        Output::KeepWeights(e) => Some(e.ticket),
        Output::Relaunch(e) => Some(e.ticket),
        Output::Revoke(e) => Some(e.ticket),
        Output::Program(e) => Some(e.ticket),
        Output::Restart(e) => Some(e.ticket),
        Output::HoldSanitizer(e) => Some(e.ticket),
        _ => None,
    }
}

/// Whether the updater will take the end of `output`, the identities it awaits being `asked`.
pub closed spec fn spec_asked_for(output: Output, asked: Seq<EffectId>) -> bool {
    match spec_ticket(output) {
        Some(ticket) => asked.contains(ticket),
        None => true,
    }
}

/// Whether `done` answers an effect the updater asked for and has not taken the end of: its
/// identity is among `asked`, or it is a command's undelivery, which carries none.
pub closed spec fn spec_answers(done: Done, asked: Seq<EffectId>) -> bool {
    match done.effect {
        Effect::Command { .. } => true,
        _ => asked.contains(done.ticket),
    }
}

/// Refinement theorem: every concrete `Updater::take` step (with fresh update number w.r.t. `cur`)
/// lifts to a valid transition of `spec_next` on `SpecState` and therefore preserves `spec_inv`
/// and every safety property (C1, C2, C3, E1–E4).
pub proof fn lemma_take_refines_spec_next(
    pre: Updater,
    post: Updater,
    input: Input,
    s: SpecState,
) -> (post_s: SpecState)
    requires
        pre.inv(),
        post.inv(),
        Updater::spec_step(pre, post, input),
        spec_inv(s),
        s.daemon == pre.spec_view(),
        match input {
            Input::Apply { spec, .. } => s.cur != 0 ==> spec.number as nat != s.cur,
            _ => true,
        },
    ensures
        post_s.daemon == post.spec_view(),
        spec_next(s, post_s),
        spec_inv(post_s),
{
    let commit_decided_post = s.commit_decided
        || (match post.spec_view().active { Some(u) => u.stage == Stage::Committed, None => false })
        || (exists|k: int| 0 <= k < post.spec_view().ended.len() && (#[trigger] post.spec_view().ended[k]).1 == Stage::Committed);
    let post_s = SpecState {
        daemon: post.spec_view(),
        commit_decided: commit_decided_post,
        ..s
    };
    if spec_updater_recovering(pre.spec_view()) {
        // A recovery moves on by the ends of its own effects alone.
        match input {
            Input::Adopt { .. } => {
                assert(spec_adopt(s, post_s));
            }
            Input::Done { .. } => {
                if post.spec_view() == pre.spec_view() {
                    assert(post_s == s);
                } else {
                    assert(spec_recovery_step(s, post_s));
                }
            }
            Input::Events { .. } => {
                pre.lemma_wf_implies_spec_inv();
                assert(spec_with_retirement_of(post.spec_view(), pre.spec_view()) == pre.spec_view());
                lemma_same_or_settled_refl(pre.spec_view());
                assert(spec_engine_event(s, post_s));
            }
            _ => {
                assert(post_s == s);
            }
        }
        lemma_spec_next_preserves_inv(s, post_s);
        return post_s;
    }
    match input {
        Input::Adopt { .. } => {
            assert(spec_adopt(s, post_s));
        }
        Input::Apply { spec, .. } => {
            if pre.spec_view().active.is_some() || pre.spec_view().retiring {
                assert(post_s == s);
            } else {
                match spec.form {
                    UpdateForm::Generation | UpdateForm::Program { .. } => {
                        assert(spec_start_generation(s, post_s));
                    }
                    UpdateForm::Epoch(_) => {
                        assert(spec_start_epoch(s, post_s));
                    }
                    UpdateForm::Recovery { epoch, .. } => {
                        assert(spec_updater_start_recovery(s.daemon, post_s.daemon, spec.number, epoch));
                        assert(spec_start_recovery(s, post_s));
                    }
                }
            }
        }
        Input::Events { .. } => {
            assert(spec_engine_event(s, post_s));
        }
        Input::Done { .. } => {
            if spec_updater_effect_reply(pre.spec_view(), post.spec_view()) {
                assert(spec_node_reply(s, post_s));
            } else {
                assert(spec_engine_event(s, post_s));
            }
        }
        Input::Commit { .. } => {
            assert(spec_commit(s, post_s));
        }
        Input::Rollback { .. } => {
            assert(spec_rollback(s, post_s));
        }
        Input::BeginTrial => {
            assert(spec_begin_trial(s, post_s));
        }
        Input::ThresholdFailed { .. } => {
            assert(spec_threshold(s, post_s));
        }
        Input::Tick { .. } => {
            assert(spec_tick(s, post_s));
        }
        Input::Steer { .. } => {
            assert(spec_steer(s, post_s));
        }
        Input::PromoteStandby { .. } | Input::Retain { .. } => {
            assert(post_s == s);
        }
        Input::Retire { .. } => {
            if post.spec_view() == pre.spec_view() {
                assert(post_s == s);
            } else {
                assert(spec_retire(s, post_s));
            }
        }
    }
    lemma_spec_next_preserves_inv(s, post_s);
    post_s
}

impl Machine for Updater {
    type Input = Input;
    type Output = Output;

    open spec fn inv(&self) -> bool {
        self.wf()
    }

    /// One input is one step of the TLA+ transition system on the abstract view, and the only
    /// change to the output sequence is appending what the step gave: outputs leave only through
    /// `next`, and every effect appended is one whose end the updater then awaits. A response that
    /// answers nothing the updater asked for changes nothing but the count of refusals.
    open spec fn spec_step(pre: Self, post: Self, input: Input) -> bool {
        &&& spec_updater_step_for_input(pre.spec_view(), post.spec_view(), input)
        &&& pre.spec_outputs().len() <= post.spec_outputs().len()
        &&& post.spec_outputs().subrange(0, pre.spec_outputs().len() as int) == pre.spec_outputs()
        &&& forall|k: int| pre.spec_outputs().len() <= k < post.spec_outputs().len()
            ==> spec_asked_for(#[trigger] post.spec_outputs()[k], post.spec_asked())
        &&& match input {
            Input::Done { done, .. } => if spec_answers(done, pre.spec_asked()) {
                post.spec_refused() == pre.spec_refused()
            } else {
                &&& post.spec_view() == pre.spec_view()
                &&& post.spec_outputs() == pre.spec_outputs()
                &&& post.spec_asked() == pre.spec_asked()
                &&& post.spec_refused() == (if pre.spec_refused() < u64::MAX {
                    (pre.spec_refused() + 1) as u64
                } else {
                    u64::MAX
                })
            },
            _ => post.spec_refused() == pre.spec_refused(),
        }
    }

    fn take(&mut self, input: Input) {
        let answered = match &input {
            Input::Done { done, .. } => self.awaits(done),
            _ => true,
        };
        if !answered {
            // A response to nothing the updater asked for: counted, and nothing else changes.
            self.refused = sat_add(self.refused, 1);
            proof {
                self.lemma_wf_implies_spec_inv();
                lemma_same_or_settled_refl(self.spec_view());
                let outputs = self.outputs.view();
                assert(outputs.subrange(0, outputs.len() as int) =~= outputs);
            }
            return;
        }
        let ghost before = self.outputs.view();
        self.ghost_step_prefix = Ghost(before);
        proof {
            assert(before.subrange(0, before.len() as int) =~= before);
        }
        self.step(input);
    }

    fn next(&mut self) -> Option<Output> {
        let ghost old_out = self.outputs.view();
        let ghost old_pfx = self.ghost_step_prefix@;
        let popped = self.outputs.pop_front();
        self.ghost_step_prefix = Ghost(
            if popped.is_some() && old_pfx.len() > 0 {
                old_pfx.subrange(1, old_pfx.len() as int)
            } else {
                old_pfx
            }
        );
        proof {
            let new_out = self.outputs.view();
            let new_pfx = self.ghost_step_prefix@;
            if popped.is_some() {
                assert(new_out =~= old_out.subrange(1, old_out.len() as int));
                if old_pfx.len() > 0 {
                    assert(new_pfx =~= old_pfx.subrange(1, old_pfx.len() as int));
                    assert(new_out.subrange(0, new_pfx.len() as int) =~= new_pfx);
                    assert forall|i: int| new_pfx.len() <= i < new_out.len()
                        implies spec_asked_for(#[trigger] new_out[i], self.asked@) by {
                        assert(new_out[i] == old_out[i + 1]);
                    };
                } else {
                    assert(new_pfx =~= Seq::<Output>::empty());
                    assert(new_out.subrange(0, 0) =~= new_pfx);
                    assert forall|i: int| 0 <= i < new_out.len()
                        implies spec_asked_for(#[trigger] new_out[i], self.asked@) by {
                        assert(new_out[i] == old_out[i + 1]);
                    };
                }
            } else {
                assert(old_out.len() == 0);
                assert(old_pfx.len() == 0);
                assert(new_out =~= Seq::<Output>::empty());
                assert(new_pfx =~= Seq::<Output>::empty());
                assert(new_out.subrange(0, 0) =~= new_pfx);
            }
            assert(self.queue_wf());
        }
        popped
    }
}

} // verus!
