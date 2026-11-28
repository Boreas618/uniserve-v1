//! Executable [`Updater`] transitions, [`Machine`] implementation, and concrete-to-abstract
//! refinement proofs (`lemma_take_refines_spec_next`).

use vstd::prelude::*;

use crate::collections::FifoQueue;
use crate::machine::Machine;

#[cfg(verus_keep_ghost)]
use super::spec::*;
use super::types::*;

verus! {

// =============================================================================
// Concrete `Updater` specification view, concrete invariant, and implementation
// =============================================================================

impl Phases {
    /// Abstract view of the current continuation.
    pub closed spec fn spec_continuation(&self) -> SpecContinuation {
        match &self.continuation {
            None => SpecContinuation::None,
            Some(Continuation::CopySources { .. }) => SpecContinuation::CopySources,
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
                rollback_asked: u.rollback_asked.is_some(),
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
                previous_stopped: false,
                previous_exited: Set::empty(),
                weights_kept: Set::empty(),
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
                rollback_asked: u.rollback_asked.is_some(),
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
                previous_stopped: false,
                previous_exited: Set::empty(),
                weights_kept: Set::empty(),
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
                rollback_asked: u.rollback_asked.is_some(),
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
                previous_stopped: t.previous_stopped,
                previous_exited: t.previous_exited@.to_set(),
                weights_kept: t.weights_kept@.to_set(),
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
            retire: self.retire@.to_set(),
            ended: self.ended@,
        }
    }

    /// Structural and behavioral invariant of the concrete [`Updater`].
    pub closed spec fn wf(&self) -> bool {
        &&& self.queue_wf()
        &&& records_wf(self.records@)
        &&& unavail_wf(self.unavailable@)
        &&& forall|i: int| 0 <= i < self.ended@.len() ==> (#[trigger] self.ended@[i]).1.spec_ended()
        &&& self.trial_observing ==> self.active.is_some()
        &&& self.active.is_none() ==> self.continuation.is_none()
        &&& match &self.continuation {
            None => true,
            Some(Continuation::CopySources { hosts, next_index, .. }) => *next_index <= hosts@.len(),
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
            Some(u) => {
                &&& (!u.stage.spec_ended() || self.continuation.is_some())
                &&& (u.back ==> (u.stage == Stage::Switching || u.stage == Stage::RolledBack))
                &&& (u.stage == Stage::Trial ==> (!u.back && u.switch_began_ns.is_some() && u.trial_began_ns.is_some()))
                &&& ((u.stage == Stage::Switching && !u.back) ==> u.switch_began_ns.is_some())
                &&& (self.trial_observing ==> (
                    u.stage == Stage::Trial
                    || (u.stage == Stage::Switching && u.back)
                    || u.stage.spec_ended()
                ))
                &&& idx_set_wf(u.acknowledged@, u.nodes@.len())
                &&& match &u.form {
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
                    ActiveForm::Epoch(t) => {
                        &&& t.targets@.len() <= t.plan.launches@.len()
                        &&& idx_set_wf(t.parked@, t.targets@.len())
                        &&& idx_set_wf(t.serving@, t.targets@.len())
                        &&& idx_set_wf(t.target_left@, t.targets@.len())
                        &&& idx_set_wf(t.drained@, u.nodes@.len())
                        &&& idx_set_wf(t.previous_exited@, u.nodes@.len())
                        &&& idx_set_wf(t.weights_kept@, u.nodes@.len())
                        &&& idx_set_wf(t.relaunch_due@, u.nodes@.len())
                        &&& records_dom(self.records@).contains(t.plan.epoch)
                        &&& ((!u.stage.spec_ended() && u.stage != Stage::Preparing) ==> t.targets@.len() > 0)
                        &&& match &self.continuation {
                            None => true,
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
                        }
                    }
                    ActiveForm::Recovery(r) => {
                        // A recovery commits or is abandoned once its replicas' starts ended: it has no
                        // switch, trial or rollback, and its epoch stays recorded.
                        &&& !u.back
                        &&& (u.stage == Stage::Preparing || u.stage == Stage::Committed || u.stage == Stage::Abandoned)
                        &&& !self.trial_observing
                        &&& u.nodes@.len() == 0
                        &&& records_dom(self.records@).contains(r.epoch)
                        &&& match &self.continuation {
                            None => true,
                            Some(Continuation::Restarts { .. }) => u.stage == Stage::Preparing,
                            Some(Continuation::Publications { .. }) => u.stage == Stage::Committed,
                            _ => false,
                        }
                    }
                }
            }
        }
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
                assert forall|x: usize| #[trigger] t.weights_kept@.to_set().contains(x) implies x < u.nodes@.len() by {
                    let i = choose|i: int| 0 <= i < t.weights_kept@.len() && t.weights_kept@[i] == x;
                    assert(t.weights_kept@[i] < u.nodes@.len());
                };
                assert forall|x: usize| #[trigger] t.relaunch_due@.to_set().contains(x) implies x < u.nodes@.len() by {
                    let i = choose|i: int| 0 <= i < t.relaunch_due@.len() && t.relaunch_due@[i] == x;
                    assert(t.relaunch_due@[i] < u.nodes@.len());
                };
            }
        }
    }

    /// Every output the phase machine gave this input is one whose end it awaits, when it awaits
    /// any: what [`Updater`]'s `spec_step` states of the outputs it appends.
    pub closed spec fn queue_wf(&self) -> bool {
        &&& self.outputs.wf()
        &&& forall|i: int| 0 <= i < self.outputs.view().len()
            ==> spec_asked_for(#[trigger] self.outputs.view()[i], self.asked@)
    }

    /// Creates an idle phase machine with no recorded epochs or active update.
    fn new() -> (res: Self)
        ensures
            res.wf(),
            res.spec_view() == spec_updater_init(),
            res.outputs.view().len() == 0,
    {
        let res = Self {
            records: Vec::new(),
            active: None,
            continuation: None,
            trial_observing: false,
            unavailable: Vec::new(),
            retire: Vec::new(),
            ended: Vec::new(),
            outputs: FifoQueue::new(),
            asked: Vec::new(),
            // Identity 0 is the one a command's undelivery carries, which nothing awaits.
            next_ticket: 1,
            retention: None,
        };
        proof {
            assert(records_dom(res.records@) =~= Set::empty());
            assert(records_map(res.records@) =~= Map::empty());
            assert(unavail_set(res.unavailable@) =~= Set::empty());
            assert(res.retire@.to_set() =~= Set::empty());
            assert(res.spec_view() == spec_updater_init());
        }
        res
    }

    /// Takes the epochs `records` and the unavailable marks `marks` the deployment carries over:
    /// the epoch its first launch serves, or what a daemon's previous image held. A record
    /// replaces the one of its epoch; nothing else changes, and each record is given back as
    /// [`Output::EpochRecorded`], which the backend's epoch table is written from.
    fn adopt(&mut self, records: Vec<(u64, EpochRecord)>, marks: Vec<UnavailableMark>)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            spec_updater_adopt(old(self).spec_view(), final(self).spec_view()),
    {
        let ghost pre = self.spec_view();
        let mut i: usize = 0;
        while i < records.len()
            invariant
                0 <= i <= records@.len(),
                self.wf(),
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
            let status = record.status;
            let generation = record.generation;
            let ghost dom = records_dom(self.records@);
            records_insert(&mut self.records, epoch, record);
            proof {
                assert(records_dom(self.records@) =~= dom.insert(epoch));
                assert(records_map(self.records@).dom() =~= records_dom(self.records@));
                assert(records_map(old(self).records@).dom() =~= records_dom(old(self).records@));
            }
            self.emit(Output::EpochRecorded {
                epoch,
                status,
                generation,
                build: None,
            });
            i = i + 1;
        }
        let mut m: usize = 0;
        while m < marks.len()
            invariant
                0 <= m <= marks@.len(),
                self.wf(),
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
        proof { self.lemma_wf_implies_spec_inv(); }
    }

    /// Gives the next effect asked for its identity, which the effect's end carries back.
    fn issue(&mut self) -> (ticket: Ticket)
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
    {
        let ticket = self.next_ticket;
        self.next_ticket = sat_add(ticket, 1);
        let ghost before = self.asked@;
        self.asked.push(ticket);
        proof {
            assert(self.asked@[before.len() as int] == ticket);
            assert forall|i: int| 0 <= i < self.outputs.view().len()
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
    /// given no output yet, so no output of it is left unawaited.
    fn forget(&mut self, ticket: Ticket)
        requires
            old(self).wf(),
            old(self).outputs.view().len() == 0,
        ensures
            final(self).wf(),
            final(self).outputs.view().len() == 0,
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
            assert(self.outputs.view().len() == 0);
        }
    }

    /// Epochs queued for retirement by the next epoch update.
    pub fn retiring(&self) -> &[u64] {
        self.retire.as_slice()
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
            Some(u) => Some(Self::snapshot_of(u)),
            None => None,
        }
    }

    fn snapshot_of(u: &ActiveUpdate) -> UpdateSnapshot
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
                UpdateSnapshot {
                    number: u.number,
                    digest: clone_string(&u.digest),
                    serving_epoch: u.serving_epoch,
                    target_epoch: u.serving_epoch,
                    stage: u.stage,
                    is_epoch: false,
                    back: u.back,
                    failure: clone_opt_failure(&u.failure),
                    commit_asked: u.commit_asked,
                    rollback_asked: u.rollback_asked.is_some(),
                    switch_began_ns: u.switch_began_ns,
                    switched_in_ns: u.switched_in_ns,
                    trial_began_ns: u.trial_began_ns,
                    trial_ns: u.trial_ns,
                    uncompared: clone_string_vec(u.uncompared.as_slice()),
                    claim_failed: clone_opt_string(&u.claim_failed),
                    generation: max_gen,
                    serving_count: u.nodes.len(),
                    target_launch_count: 0,
                    shrink: false,
                    kept: None,
                    host_refused: Vec::new(),
                    moved_bytes: 0,
                    drain_ms: 0,
                    build: None,
                    unserved: clone_unserved(u.unserved.as_slice()),
                    storage_kept: clone_string_vec(u.storage_kept.as_slice()),
                    publish_failed: clone_string_vec(u.publish_failed.as_slice()),
                    program: u.program.is_some(),
                    recovery: false,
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
                    is_epoch: true,
                    back: u.back,
                    failure: clone_opt_failure(&u.failure),
                    commit_asked: u.commit_asked,
                    rollback_asked: u.rollback_asked.is_some(),
                    switch_began_ns: u.switch_began_ns,
                    switched_in_ns: u.switched_in_ns,
                    trial_began_ns: u.trial_began_ns,
                    trial_ns: u.trial_ns,
                    uncompared: clone_string_vec(u.uncompared.as_slice()),
                    claim_failed: clone_opt_string(&u.claim_failed),
                    generation: t.generation,
                    serving_count: u.nodes.len(),
                    target_launch_count: t.plan.launches.len(),
                    shrink,
                    kept: Some(t.kept),
                    host_refused: clone_string_vec(t.host_refused.as_slice()),
                    moved_bytes: t.moved_bytes,
                    drain_ms: t.plan.drain_ms,
                    build: clone_opt_string(&t.build),
                    unserved: clone_unserved(u.unserved.as_slice()),
                    storage_kept: clone_string_vec(u.storage_kept.as_slice()),
                    publish_failed: clone_string_vec(u.publish_failed.as_slice()),
                    program: false,
                    recovery: false,
                }
            }
            ActiveForm::Recovery(r) => UpdateSnapshot {
                number: u.number,
                digest: clone_string(&u.digest),
                serving_epoch: u.serving_epoch,
                target_epoch: r.epoch,
                stage: u.stage,
                is_epoch: false,
                back: u.back,
                failure: clone_opt_failure(&u.failure),
                commit_asked: u.commit_asked,
                rollback_asked: u.rollback_asked.is_some(),
                switch_began_ns: u.switch_began_ns,
                switched_in_ns: u.switched_in_ns,
                trial_began_ns: u.trial_began_ns,
                trial_ns: u.trial_ns,
                uncompared: clone_string_vec(u.uncompared.as_slice()),
                claim_failed: clone_opt_string(&u.claim_failed),
                generation: None,
                serving_count: r.started.len(),
                target_launch_count: r.replicas.len(),
                shrink: false,
                kept: None,
                host_refused: Vec::new(),
                moved_bytes: 0,
                drain_ms: 0,
                build: None,
                unserved: clone_unserved(u.unserved.as_slice()),
                storage_kept: clone_string_vec(u.storage_kept.as_slice()),
                publish_failed: clone_string_vec(u.publish_failed.as_slice()),
                program: false,
                recovery: true,
            },
        }
    }

    /// Structural invariant check verified by the shared [`crate::harness`] after every step.
    ///
    /// # Errors
    ///
    /// Describes the first invariant violation found.
    pub fn check(&self) -> (res: Result<(), String>)
        requires
            self.wf(),
        ensures
            res is Ok,
    {
        if self.trial_observing && self.active.is_none() {
            return Err("trial_observing is armed with no active update".to_owned());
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
    {
        let ghost before = self.outputs.view();
        self.outputs.push_back(output);
        proof {
            assert forall|i: int| 0 <= i < self.outputs.view().len()
                implies spec_asked_for(#[trigger] self.outputs.view()[i], self.asked@) by {
                if i < before.len() {
                    assert(self.outputs.view()[i] == before[i]);
                } else {
                    assert(self.outputs.view()[i] == output);
                }
            };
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
            old(self).queue_wf(),
            records_wf(old(self).records@),
            unavail_wf(old(self).unavailable@),
            forall|i: int| 0 <= i < old(self).ended@.len() ==> (#[trigger] old(self).ended@[i]).1.spec_ended(),
            old(self).trial_observing ==> old(self).active.is_some(),
            old(self).active.is_none() ==> old(self).continuation.is_none(),
            match &old(self).continuation {
                None => true,
                Some(Continuation::CopySources { hosts, next_index, .. }) => *next_index <= hosts@.len(),
                Some(Continuation::SpawnTargets { next_index, launches, .. }) => *next_index < launches@.len(),
                Some(Continuation::ClaimSeq { steps, cursor, ticket, awaiting, .. }) => match ticket {
                Some(_) => *cursor < steps@.len(),
                None => awaiting@.len() > 0,
            },
                Some(Continuation::Programs { pending }) => pending@.len() > 0,
                Some(Continuation::Restarts { pending }) => pending@.len() > 0,
                Some(Continuation::Publications { pending }) => pending@.len() > 0,
            },
            match &old(self).active {
                None => true,
                Some(u) => {
                    &&& (u.back ==> (u.stage == Stage::Switching || u.stage == Stage::RolledBack))
                    &&& (u.stage == Stage::Trial ==> (!u.back && u.switch_began_ns.is_some() && u.trial_began_ns.is_some()))
                    &&& ((u.stage == Stage::Switching && !u.back) ==> u.switch_began_ns.is_some())
                    &&& (old(self).trial_observing ==> (
                        u.stage == Stage::Trial
                        || (u.stage == Stage::Switching && u.back)
                        || u.stage.spec_ended()
                    ))
                    &&& idx_set_wf(u.acknowledged@, u.nodes@.len())
                    &&& match &u.form {
                        ActiveForm::Generation => match &old(self).continuation {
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
                        ActiveForm::Epoch(t) => {
                            &&& t.targets@.len() <= t.plan.launches@.len()
                            &&& idx_set_wf(t.parked@, t.targets@.len())
                            &&& idx_set_wf(t.serving@, t.targets@.len())
                            &&& idx_set_wf(t.target_left@, t.targets@.len())
                            &&& idx_set_wf(t.drained@, u.nodes@.len())
                            &&& idx_set_wf(t.previous_exited@, u.nodes@.len())
                            &&& idx_set_wf(t.weights_kept@, u.nodes@.len())
                            &&& idx_set_wf(t.relaunch_due@, u.nodes@.len())
                            &&& records_dom(old(self).records@).contains(t.plan.epoch)
                            &&& ((!u.stage.spec_ended() && u.stage != Stage::Preparing) ==> t.targets@.len() > 0)
                            &&& match &old(self).continuation {
                                None => true,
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
                            }
                        }
                        ActiveForm::Recovery(r) => {
                            // A recovery commits or is abandoned once its replicas' starts ended: it has no
                            // switch, trial or rollback, and its epoch stays recorded.
                            &&& !u.back
                            &&& (u.stage == Stage::Preparing || u.stage == Stage::Committed || u.stage == Stage::Abandoned)
                            &&& !old(self).trial_observing
                            &&& u.nodes@.len() == 0
                            &&& records_dom(old(self).records@).contains(r.epoch)
                            &&& match &old(self).continuation {
                                None => true,
                                Some(Continuation::Restarts { .. }) => u.stage == Stage::Preparing,
                                Some(Continuation::Publications { .. }) => u.stage == Stage::Committed,
                                _ => false,
                            }
                        }
                    }
                }
            },
        ensures
            final(self).wf(),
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
        let snapshot = Box::new(Self::snapshot_of(&u));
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
        u64_vec_extend(&mut self.retire, retire.as_slice());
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

    fn build_claim_steps(
        hosts: &[String],
        epoch: u64,
        keeping: &[Node],
        retire: &[u64],
        releasing: &[Node],
        batch: usize,
    ) -> Vec<ClaimStep> {
        let mut out: Vec<ClaimStep> = Vec::new();
        let mut i: usize = 0;
        while i < hosts.len()
            invariant
                0 <= i <= hosts@.len(),
            decreases hosts@.len() - i,
        {
            let host = hosts[i].as_str();
            let scopes = scopes_on(keeping, host);
            let rel_all = scopes_on(releasing, host);
            let mut release: Vec<Scope> = Vec::new();
            let mut j: usize = 0;
            while j < rel_all.len()
                invariant
                    0 <= j <= rel_all@.len(),
                decreases rel_all@.len() - j,
            {
                if !scopes_contains(scopes.as_slice(), &rel_all[j]) {
                    release.push(clone_scope(&rel_all[j]));
                }
                j = j + 1;
            }
            out.push(ClaimStep {
                host: clone_string(&hosts[i]),
                epoch,
                scopes,
                retire: clone_u64_vec(retire),
                release,
                stop_on_error: true,
                batch,
            });
            i = i + 1;
        }
        out
    }

    fn append_claim_steps(dst: &mut Vec<ClaimStep>, mut src: Vec<ClaimStep>) {
        let mut i: usize = 0;
        while i < src.len()
            invariant
                0 <= i <= src@.len(),
            decreases src@.len() - i,
        {
            dst.push(ClaimStep {
                host: clone_string(&src[i].host),
                epoch: src[i].epoch,
                scopes: clone_scopes(src[i].scopes.as_slice()),
                retire: clone_u64_vec(src[i].retire.as_slice()),
                release: clone_scopes(src[i].release.as_slice()),
                stop_on_error: src[i].stop_on_error,
                batch: src[i].batch,
            });
            i = i + 1;
        }
        src.clear();
    }

    fn retire_everywhere_steps(&self, retire: &[u64]) -> Vec<ClaimStep> {
        let u = match &self.active {
            Some(u) => u,
            None => return Vec::new(),
        };
        let hosts = Self::hosts(u);
        let prev_epochs = Self::previous_epochs(u);
        let mut all: Vec<ClaimStep> = Vec::new();
        let mut batch: usize = 0;
        while batch < prev_epochs.len()
            invariant
                0 <= batch <= prev_epochs@.len(),
            decreases prev_epochs@.len() - batch,
        {
            let previous = prev_epochs[batch];
            let mut keeping: Vec<Node> = Vec::new();
            let mut ni: usize = 0;
            while ni < u.nodes.len()
                invariant
                    0 <= ni <= u.nodes@.len(),
                decreases u.nodes@.len() - ni,
            {
                if u.nodes[ni].epoch == previous {
                    keeping.push(clone_node(&u.nodes[ni]));
                }
                ni = ni + 1;
            }
            let bys = Self::bystanders_of(u, previous);
            let mut bi: usize = 0;
            while bi < bys.len()
                invariant
                    0 <= bi <= bys@.len(),
                decreases bys@.len() - bi,
            {
                keeping.push(clone_node(&bys[bi]));
                bi = bi + 1;
            }
            let steps = Self::build_claim_steps(
                hosts.as_slice(),
                previous,
                keeping.as_slice(),
                retire,
                &[],
                batch,
            );
            Self::append_claim_steps(&mut all, steps);
            batch = batch + 1;
        }
        all
    }

    /// Spec precondition for `start_claim_seq` / `complete_claim_seq`: `self` is well-formed
    /// except possibly `u.stage.spec_ended()` while `continuation` is temporarily `None` before
    /// installing the `ClaimSeq` or settling.
    closed spec fn claim_ready_wf(&self, finish: &ClaimFinish) -> bool {
        &&& self.queue_wf()
        &&& records_wf(self.records@)
        &&& unavail_wf(self.unavailable@)
        &&& forall|i: int| 0 <= i < self.ended@.len() ==> (#[trigger] self.ended@[i]).1.spec_ended()
        &&& self.trial_observing ==> self.active.is_some()
        &&& self.continuation.is_none()
        &&& match &self.active {
            None => false,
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
                &&& match &u.form {
                    ActiveForm::Generation => false,
                    ActiveForm::Recovery(_) => false,
                    ActiveForm::Epoch(t) => {
                        &&& t.targets@.len() <= t.plan.launches@.len()
                        &&& idx_set_wf(t.parked@, t.targets@.len())
                        &&& idx_set_wf(t.serving@, t.targets@.len())
                        &&& idx_set_wf(t.target_left@, t.targets@.len())
                        &&& idx_set_wf(t.drained@, u.nodes@.len())
                        &&& idx_set_wf(t.previous_exited@, u.nodes@.len())
                        &&& idx_set_wf(t.weights_kept@, u.nodes@.len())
                        &&& idx_set_wf(t.relaunch_due@, u.nodes@.len())
                        &&& records_dom(self.records@).contains(t.plan.epoch)
                        &&& ((!u.stage.spec_ended() && u.stage != Stage::Preparing) ==> t.targets@.len() > 0)
                        &&& match finish {
                            ClaimFinish::Prepare { .. } =>
                                !u.back && (u.stage == Stage::Preparing || u.stage == Stage::Abandoned),
                            ClaimFinish::Abandon { .. } => !u.back && u.stage == Stage::Abandoned,
                            ClaimFinish::Commit { .. } => !u.back && u.stage == Stage::Committed,
                            ClaimFinish::Rollback { .. } => u.back && u.stage == Stage::Switching,
                        }
                    }
                }
            }
        }
    }

    /// Precondition of [`Self::abandon_claims`]: `claim_ready_wf` of an abandon's claims.
    closed spec fn abandon_ready(&self) -> bool {
        &&& self.queue_wf()
        &&& records_wf(self.records@)
        &&& unavail_wf(self.unavailable@)
        &&& forall|i: int| 0 <= i < self.ended@.len() ==> (#[trigger] self.ended@[i]).1.spec_ended()
        &&& self.trial_observing ==> self.active.is_some()
        &&& self.continuation.is_none()
        &&& match &self.active {
            None => false,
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
                &&& match &u.form {
                    ActiveForm::Generation => false,
                    ActiveForm::Recovery(_) => false,
                    ActiveForm::Epoch(t) => {
                        &&& t.targets@.len() <= t.plan.launches@.len()
                        &&& idx_set_wf(t.parked@, t.targets@.len())
                        &&& idx_set_wf(t.serving@, t.targets@.len())
                        &&& idx_set_wf(t.target_left@, t.targets@.len())
                        &&& idx_set_wf(t.drained@, u.nodes@.len())
                        &&& idx_set_wf(t.previous_exited@, u.nodes@.len())
                        &&& idx_set_wf(t.weights_kept@, u.nodes@.len())
                        &&& idx_set_wf(t.relaunch_due@, u.nodes@.len())
                        &&& records_dom(self.records@).contains(t.plan.epoch)
                        &&& ((!u.stage.spec_ended() && u.stage != Stage::Preparing) ==> t.targets@.len() > 0)
                        &&& !u.back && u.stage == Stage::Abandoned
                    }
                }
            }
        }
    }

    /// Whether the engine of launch `launch`, a serving engine or a target of the epoch update
    /// `u`, was proven ended: its node reaped it.
    fn proven(u: &ActiveUpdate, launch: u64) -> bool {
        if let ActiveForm::Epoch(t) = &u.form {
            let mut i: usize = 0;
            while i < u.nodes.len()
                invariant
                    0 <= i <= u.nodes@.len(),
                decreases u.nodes@.len() - i,
            {
                if u.nodes[i].launch == launch {
                    return idx_set_contains(&t.previous_exited, i);
                }
                i = i + 1;
            }
            let mut j: usize = 0;
            while j < t.targets.len()
                invariant
                    0 <= j <= t.targets@.len(),
                decreases t.targets@.len() - j,
            {
                if t.targets[j].launch == launch {
                    return u64_vec_contains(t.targets_exited.as_slice(), launch);
                }
                j = j + 1;
            }
        }
        false
    }

    /// The launches of `launches` the update `u` has not proven ended.
    fn unproven(u: &ActiveUpdate, launches: &[u64]) -> Vec<u64> {
        let mut out: Vec<u64> = Vec::new();
        let mut i: usize = 0;
        while i < launches.len()
            invariant
                0 <= i <= launches@.len(),
            decreases launches@.len() - i,
        {
            if !Self::proven(u, launches[i]) {
                out.push(launches[i]);
            }
            i = i + 1;
        }
        out
    }

    /// The epochs whose engines among `launches` the update `u` has not proven ended: the
    /// epochs whose storage it does not reclaim.
    fn unproven_epochs(u: &ActiveUpdate, launches: &[u64]) -> Vec<u64> {
        let mut epochs: Vec<u64> = Vec::new();
        let mut i: usize = 0;
        while i < launches.len()
            invariant
                0 <= i <= launches@.len(),
            decreases launches@.len() - i,
        {
            let launch = launches[i];
            if !Self::proven(u, launch) {
                let mut n: usize = 0;
                while n < u.nodes.len()
                    invariant
                        0 <= n <= u.nodes@.len(),
                    decreases u.nodes@.len() - n,
                {
                    if u.nodes[n].launch == launch {
                        u64_set_insert_sorted(&mut epochs, u.nodes[n].epoch);
                    }
                    n = n + 1;
                }
                if let ActiveForm::Epoch(t) = &u.form {
                    let mut j: usize = 0;
                    while j < t.targets.len()
                        invariant
                            0 <= j <= t.targets@.len(),
                        decreases t.targets@.len() - j,
                    {
                        if t.targets[j].launch == launch {
                            u64_set_insert_sorted(&mut epochs, t.plan.epoch);
                        }
                        j = j + 1;
                    }
                }
            }
            i = i + 1;
        }
        epochs
    }

    /// Starts the claim sequence `steps`, which reclaims the storage of the engines of
    /// `stopped`, once each of them was proven ended or its stop ended without proof: until then
    /// it awaits them as the update's continuation.
    fn start_claim_seq(&mut self, steps: Vec<ClaimStep>, finish: ClaimFinish, stopped: Vec<u64>)
        requires
            old(self).claim_ready_wf(&finish),
        ensures
            final(self).wf(),
            final(self).records == old(self).records,
            match (&old(self).active, &finish) {
                (Some(u), ClaimFinish::Prepare { .. }) => {
                    &&& final(self).records == old(self).records
                    &&& {
                        ||| (final(self).active.is_some()
                            && final(self).active.unwrap().number == u.number
                            && match (&u.form, &final(self).active.unwrap().form) {
                                (ActiveForm::Epoch(t1), ActiveForm::Epoch(t2)) =>
                                    t2.plan.epoch == t1.plan.epoch && t2.targets@.len() == t1.targets@.len(),
                                _ => false,
                            }
                            && final(self).active.unwrap().stage == u.stage
                            && !final(self).active.unwrap().back
                            && (final(self).continuation.is_none()
                                || final(self).spec_view().continuation == SpecContinuation::ClaimPrepare)
                            && final(self).trial_observing == old(self).trial_observing
                            && final(self).ended == old(self).ended)
                        ||| (u.stage == Stage::Abandoned
                            && final(self).active.is_some()
                            && final(self).active.unwrap().number == u.number
                            && match (&u.form, &final(self).active.unwrap().form) {
                                (ActiveForm::Epoch(t1), ActiveForm::Epoch(t2)) => t2.plan.epoch == t1.plan.epoch,
                                _ => false,
                            }
                            && final(self).active.unwrap().stage == Stage::Abandoned
                            && !final(self).active.unwrap().back
                            && final(self).spec_view().continuation == SpecContinuation::ClaimAbandon
                            && final(self).ended@ == old(self).ended@)
                        ||| (u.stage == Stage::Abandoned
                            && final(self).active.is_none()
                            && !final(self).trial_observing
                            && final(self).continuation.is_none()
                            && final(self).ended@ == spec_ended_append(old(self).ended@, (u.number, Stage::Abandoned)))
                    }
                }
                (Some(u), ClaimFinish::Abandon { .. }) => {
                    ||| (final(self).active.is_some()
                        && final(self).active.unwrap().number == u.number
                        && match (&u.form, &final(self).active.unwrap().form) {
                            (ActiveForm::Epoch(t1), ActiveForm::Epoch(t2)) => t2.plan.epoch == t1.plan.epoch,
                            _ => false,
                        }
                        && final(self).active.unwrap().stage == Stage::Abandoned
                        && !final(self).active.unwrap().back
                        && final(self).spec_view().continuation == SpecContinuation::ClaimAbandon
                        && final(self).ended@ == old(self).ended@)
                    ||| (final(self).active.is_none()
                        && !final(self).trial_observing
                        && final(self).continuation.is_none()
                        && final(self).ended@ == spec_ended_append(old(self).ended@, (u.number, Stage::Abandoned)))
                }
                (Some(u), ClaimFinish::Commit { .. }) => {
                    ||| (final(self).active.is_some()
                        && final(self).active.unwrap().number == u.number
                        && match (&u.form, &final(self).active.unwrap().form) {
                            (ActiveForm::Epoch(t1), ActiveForm::Epoch(t2)) => t2.plan.epoch == t1.plan.epoch,
                            _ => false,
                        }
                        && final(self).active.unwrap().stage == Stage::Committed
                        && !final(self).active.unwrap().back
                        && final(self).spec_view().continuation == SpecContinuation::ClaimCommit
                        && final(self).ended@ == old(self).ended@)
                    ||| (final(self).active.is_none()
                        && !final(self).trial_observing
                        && final(self).continuation.is_none()
                        && final(self).ended@ == spec_ended_append(old(self).ended@, (u.number, Stage::Committed)))
                }
                (Some(u), ClaimFinish::Rollback { .. }) => {
                    ||| (final(self).active.is_some()
                        && final(self).active.unwrap().number == u.number
                        && match (&u.form, &final(self).active.unwrap().form) {
                            (ActiveForm::Epoch(t1), ActiveForm::Epoch(t2)) => t2.plan.epoch == t1.plan.epoch,
                            _ => false,
                        }
                        && final(self).active.unwrap().stage == Stage::Switching
                        && final(self).active.unwrap().back
                        && final(self).spec_view().continuation == SpecContinuation::ClaimRollback
                        && final(self).ended@ == old(self).ended@)
                    ||| (final(self).active.is_none()
                        && !final(self).trial_observing
                        && final(self).continuation.is_none()
                        && final(self).ended@ == spec_ended_append(old(self).ended@, (u.number, Stage::RolledBack)))
                }
                _ => true,
            },
        decreases spec_finish_rank(finish), 3nat,
    {
        let awaiting = match &self.active {
            Some(u) => Self::unproven(u, stopped.as_slice()),
            None => Vec::new(),
        };
        if awaiting.len() > 0 {
            // The claims wait for the stops ahead of them: none goes out before the engines whose
            // storage they reclaim are proven ended, or their stops ended without proof.
            self.continuation = Some(Continuation::ClaimSeq {
                steps,
                cursor: 0,
                first_error: None,
                finish,
                ticket: None,
                stopped,
                awaiting,
            });
            proof { self.lemma_wf_implies_spec_inv(); }
            return;
        }
        self.begin_claims(steps, finish, stopped);
    }

    /// Sends the first claim of `steps` once nothing of `stopped` is awaited: an epoch whose
    /// engines among `stopped` were not proven ended is retired by none of the claims, and none
    /// releases its scopes; the update reports its storage as kept.
    fn begin_claims(&mut self, steps: Vec<ClaimStep>, finish: ClaimFinish, stopped: Vec<u64>)
        requires
            old(self).claim_ready_wf(&finish),
        ensures
            final(self).wf(),
            final(self).records == old(self).records,
            match (&old(self).active, &finish) {
                (Some(u), ClaimFinish::Prepare { .. }) => {
                    &&& final(self).records == old(self).records
                    &&& {
                        ||| (final(self).active.is_some()
                            && final(self).active.unwrap().number == u.number
                            && match (&u.form, &final(self).active.unwrap().form) {
                                (ActiveForm::Epoch(t1), ActiveForm::Epoch(t2)) =>
                                    t2.plan.epoch == t1.plan.epoch && t2.targets@.len() == t1.targets@.len(),
                                _ => false,
                            }
                            && final(self).active.unwrap().stage == u.stage
                            && !final(self).active.unwrap().back
                            && (final(self).continuation.is_none()
                                || final(self).spec_view().continuation == SpecContinuation::ClaimPrepare)
                            && final(self).trial_observing == old(self).trial_observing
                            && final(self).ended == old(self).ended)
                        ||| (u.stage == Stage::Abandoned
                            && final(self).active.is_some()
                            && final(self).active.unwrap().number == u.number
                            && match (&u.form, &final(self).active.unwrap().form) {
                                (ActiveForm::Epoch(t1), ActiveForm::Epoch(t2)) => t2.plan.epoch == t1.plan.epoch,
                                _ => false,
                            }
                            && final(self).active.unwrap().stage == Stage::Abandoned
                            && !final(self).active.unwrap().back
                            && final(self).spec_view().continuation == SpecContinuation::ClaimAbandon
                            && final(self).ended@ == old(self).ended@)
                        ||| (u.stage == Stage::Abandoned
                            && final(self).active.is_none()
                            && !final(self).trial_observing
                            && final(self).continuation.is_none()
                            && final(self).ended@ == spec_ended_append(old(self).ended@, (u.number, Stage::Abandoned)))
                    }
                }
                (Some(u), ClaimFinish::Abandon { .. }) => {
                    ||| (final(self).active.is_some()
                        && final(self).active.unwrap().number == u.number
                        && match (&u.form, &final(self).active.unwrap().form) {
                            (ActiveForm::Epoch(t1), ActiveForm::Epoch(t2)) => t2.plan.epoch == t1.plan.epoch,
                            _ => false,
                        }
                        && final(self).active.unwrap().stage == Stage::Abandoned
                        && !final(self).active.unwrap().back
                        && final(self).spec_view().continuation == SpecContinuation::ClaimAbandon
                        && final(self).ended@ == old(self).ended@)
                    ||| (final(self).active.is_none()
                        && !final(self).trial_observing
                        && final(self).continuation.is_none()
                        && final(self).ended@ == spec_ended_append(old(self).ended@, (u.number, Stage::Abandoned)))
                }
                (Some(u), ClaimFinish::Commit { .. }) => {
                    ||| (final(self).active.is_some()
                        && final(self).active.unwrap().number == u.number
                        && match (&u.form, &final(self).active.unwrap().form) {
                            (ActiveForm::Epoch(t1), ActiveForm::Epoch(t2)) => t2.plan.epoch == t1.plan.epoch,
                            _ => false,
                        }
                        && final(self).active.unwrap().stage == Stage::Committed
                        && !final(self).active.unwrap().back
                        && final(self).spec_view().continuation == SpecContinuation::ClaimCommit
                        && final(self).ended@ == old(self).ended@)
                    ||| (final(self).active.is_none()
                        && !final(self).trial_observing
                        && final(self).continuation.is_none()
                        && final(self).ended@ == spec_ended_append(old(self).ended@, (u.number, Stage::Committed)))
                }
                (Some(u), ClaimFinish::Rollback { .. }) => {
                    ||| (final(self).active.is_some()
                        && final(self).active.unwrap().number == u.number
                        && match (&u.form, &final(self).active.unwrap().form) {
                            (ActiveForm::Epoch(t1), ActiveForm::Epoch(t2)) => t2.plan.epoch == t1.plan.epoch,
                            _ => false,
                        }
                        && final(self).active.unwrap().stage == Stage::Switching
                        && final(self).active.unwrap().back
                        && final(self).spec_view().continuation == SpecContinuation::ClaimRollback
                        && final(self).ended@ == old(self).ended@)
                    ||| (final(self).active.is_none()
                        && !final(self).trial_observing
                        && final(self).continuation.is_none()
                        && final(self).ended@ == spec_ended_append(old(self).ended@, (u.number, Stage::RolledBack)))
                }
                _ => true,
            },
        decreases spec_finish_rank(finish), 2nat,
    {
        let unproven = match &self.active {
            Some(u) => Self::unproven_epochs(u, stopped.as_slice()),
            None => Vec::new(),
        };
        let mut kept: Vec<ClaimStep> = Vec::new();
        let mut i: usize = 0;
        while i < steps.len()
            invariant
                0 <= i <= steps@.len(),
            decreases steps@.len() - i,
        {
            let step = &steps[i];
            let mut retire: Vec<u64> = Vec::new();
            let mut r: usize = 0;
            while r < step.retire.len()
                invariant
                    0 <= r <= step.retire@.len(),
                decreases step.retire@.len() - r,
            {
                if !u64_vec_contains(unproven.as_slice(), step.retire[r]) {
                    retire.push(step.retire[r]);
                }
                r = r + 1;
            }
            // A claim of an epoch an unproven engine may still use keeps the scopes it would
            // release with the ones it names (`Updater.tla` `BeginWith`): on a host where none of
            // the epoch's other engines runs, the scopes it names are none, and a claim of no
            // scope would end the epoch's storage there.
            let open = u64_vec_contains(unproven.as_slice(), step.epoch);
            let mut scopes = clone_scopes(step.scopes.as_slice());
            let release = if open {
                let mut k: usize = 0;
                while k < step.release.len()
                    invariant
                        0 <= k <= step.release@.len(),
                    decreases step.release@.len() - k,
                {
                    if !scopes_contains(scopes.as_slice(), &step.release[k]) {
                        scopes.push(clone_scope(&step.release[k]));
                    }
                    k = k + 1;
                }
                Vec::new()
            } else {
                clone_scopes(step.release.as_slice())
            };
            kept.push(ClaimStep {
                host: clone_string(&step.host),
                epoch: step.epoch,
                scopes,
                retire,
                release,
                stop_on_error: step.stop_on_error,
                batch: step.batch,
            });
            i = i + 1;
        }
        if unproven.len() > 0 {
            if let Some(mut u) = self.active.take() {
                let mut e: usize = 0;
                while e < unproven.len()
                    invariant
                        0 <= e <= unproven@.len(),
                    decreases unproven@.len() - e,
                {
                    u.storage_kept.push(fmt_storage_kept(unproven[e]));
                    e = e + 1;
                }
                self.active = Some(u);
            }
        }
        if kept.len() > 0 {
            let ticket = self.issue();
            let output = Output::Claim(Claim {
                ticket,
                host: clone_string(&kept[0].host),
                epoch: kept[0].epoch,
                scopes: clone_scopes(kept[0].scopes.as_slice()),
                retire: clone_u64_vec(kept[0].retire.as_slice()),
                release: clone_scopes(kept[0].release.as_slice()),
            });
            self.continuation = Some(Continuation::ClaimSeq {
                steps: kept,
                cursor: 0,
                first_error: None,
                finish,
                ticket: Some(ticket),
                stopped,
                awaiting: Vec::new(),
            });
            self.emit(output);
            proof { self.lemma_wf_implies_spec_inv(); }
        } else {
            self.complete_claim_seq_ok(finish, stopped);
        }
    }

    /// Takes the ends the claim sequence in waiting awaits that are now resolved (`launch`'s
    /// stop ended without proof, when named, and every engine proven ended), and starts its
    /// claims once it awaits none.
    fn resolve_stops(&mut self, dropped: Option<u64>)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            spec_updater_same_or_settled(old(self).spec_view(), final(self).spec_view()),
    {
        let waiting = match &self.continuation {
            Some(Continuation::ClaimSeq { ticket: None, awaiting, .. }) => awaiting.len() > 0,
            _ => false,
        };
        if !waiting || self.active.is_none() {
            proof { self.lemma_wf_implies_spec_inv(); }
            return;
        }
        // A rollback keeps awaiting a target whose stop ended without proof, which may serve on,
        // and asks its revocation (`Updater.tla` `ResolveStops`): the rollback ends only once
        // every target is proven unable to serve, by its exit observed or its revocation
        // completed.
        let revoke = match (dropped, &self.continuation) {
            (Some(launch), Some(Continuation::ClaimSeq { awaiting, finish: ClaimFinish::Rollback { .. }, .. })) =>
                u64_vec_contains(awaiting.as_slice(), launch),
            _ => false,
        };
        let epoch = match &self.active {
            Some(u) => match &u.form {
                ActiveForm::Epoch(t) => t.plan.epoch,
                ActiveForm::Generation | ActiveForm::Recovery(_) => u.serving_epoch,
            },
            None => 0,
        };
        if revoke {
            if let Some(launch) = dropped {
                let ticket = self.issue();
                self.emit(Output::Revoke(Revoke { ticket, launch, epoch }));
            }
        }
        let dropped = if revoke { None } else { dropped };
        let cont = self.continuation.take();
        match cont {
            Some(Continuation::ClaimSeq {
                steps,
                cursor,
                first_error,
                finish,
                ticket,
                stopped,
                awaiting,
            }) => {
                let mut left = match &self.active {
                    Some(u) => Self::unproven(u, awaiting.as_slice()),
                    None => Vec::new(),
                };
                if let Some(launch) = dropped {
                    let mut kept: Vec<u64> = Vec::new();
                    let mut i: usize = 0;
                    while i < left.len()
                        invariant
                            0 <= i <= left@.len(),
                        decreases left@.len() - i,
                    {
                        if left[i] != launch {
                            kept.push(left[i]);
                        }
                        i = i + 1;
                    }
                    left = kept;
                }
                if left.len() > 0 {
                    self.continuation = Some(Continuation::ClaimSeq {
                        steps,
                        cursor,
                        first_error,
                        finish,
                        ticket,
                        stopped,
                        awaiting: left,
                    });
                    proof { self.lemma_wf_implies_spec_inv(); }
                    return;
                }
                self.begin_claims(steps, finish, stopped);
                proof { self.lemma_wf_implies_spec_inv(); }
            }
            other => {
                self.continuation = other;
                proof { self.lemma_wf_implies_spec_inv(); }
            }
        }
    }

    /// Starts the claims of the abandoned epoch update in flight, once its targets are proven
    /// ended: a claimed target epoch is retired everywhere, and an unclaimed one is retired by
    /// the next epoch update's first claim.
    fn abandon_claims(&mut self, now_ns: u64)
        requires
            old(self).abandon_ready(),
        ensures
            final(self).wf(),
            final(self).records == old(self).records,
            ({
                let u = old(self).active.unwrap();
                ||| (final(self).active.is_some()
                    && final(self).active.unwrap().number == u.number
                    && match (&u.form, &final(self).active.unwrap().form) {
                        (ActiveForm::Epoch(t1), ActiveForm::Epoch(t2)) => t2.plan.epoch == t1.plan.epoch,
                        _ => false,
                    }
                    && final(self).active.unwrap().stage == Stage::Abandoned
                    && !final(self).active.unwrap().back
                    && final(self).spec_view().continuation == SpecContinuation::ClaimAbandon
                    && final(self).ended@ == old(self).ended@)
                ||| (final(self).active.is_none()
                    && !final(self).trial_observing
                    && final(self).continuation.is_none()
                    && final(self).ended@ == spec_ended_append(old(self).ended@, (u.number, Stage::Abandoned)))
            }),
        decreases 0nat, 4nat,
    {
        let (epoch, claimed, hosts, launches) = match &self.active {
            Some(u) => match &u.form {
                ActiveForm::Epoch(t) => {
                    let mut launches: Vec<u64> = Vec::new();
                    let mut i: usize = 0;
                    while i < t.targets.len()
                        invariant
                            0 <= i <= t.targets@.len(),
                        decreases t.targets@.len() - i,
                    {
                        launches.push(t.targets[i].launch);
                        i = i + 1;
                    }
                    (t.plan.epoch, t.claimed, Self::node_hosts(t.targets.as_slice()), launches)
                }
                ActiveForm::Generation | ActiveForm::Recovery(_) => {
                    proof { assert(false); }
                    return;
                }
            },
            None => {
                proof { assert(false); }
                return;
            }
        };
        let steps = if claimed {
            let mut ret: Vec<u64> = Vec::new();
            ret.push(epoch);
            self.retire_everywhere_steps(ret.as_slice())
        } else {
            Vec::new()
        };
        self.start_claim_seq(
            steps,
            ClaimFinish::Abandon {
                epoch,
                hosts,
                now_ns,
                claimed,
            },
            launches,
        );
    }

    fn complete_claim_seq_ok(&mut self, finish: ClaimFinish, stopped: Vec<u64>)
        requires
            old(self).claim_ready_wf(&finish),
        ensures
            final(self).wf(),
            final(self).records == old(self).records,
            match (&old(self).active, &finish) {
                (Some(u), ClaimFinish::Prepare { .. }) => {
                    &&& final(self).records == old(self).records
                    &&& {
                        ||| (final(self).active.is_some()
                            && final(self).active.unwrap().number == u.number
                            && match (&u.form, &final(self).active.unwrap().form) {
                                (ActiveForm::Epoch(t1), ActiveForm::Epoch(t2)) =>
                                    t2.plan.epoch == t1.plan.epoch && t2.targets@.len() == t1.targets@.len(),
                                _ => false,
                            }
                            && final(self).active.unwrap().stage == u.stage
                            && !final(self).active.unwrap().back
                            && final(self).continuation.is_none()
                            && final(self).trial_observing == old(self).trial_observing
                            && final(self).ended == old(self).ended)
                        ||| (u.stage == Stage::Abandoned
                            && final(self).active.is_some()
                            && final(self).active.unwrap().number == u.number
                            && match (&u.form, &final(self).active.unwrap().form) {
                                (ActiveForm::Epoch(t1), ActiveForm::Epoch(t2)) => t2.plan.epoch == t1.plan.epoch,
                                _ => false,
                            }
                            && final(self).active.unwrap().stage == Stage::Abandoned
                            && !final(self).active.unwrap().back
                            && final(self).spec_view().continuation == SpecContinuation::ClaimAbandon
                            && final(self).ended@ == old(self).ended@)
                        ||| (u.stage == Stage::Abandoned
                            && final(self).active.is_none()
                            && !final(self).trial_observing
                            && final(self).continuation.is_none()
                            && final(self).ended@ == spec_ended_append(old(self).ended@, (u.number, Stage::Abandoned)))
                    }
                }
                (Some(u), ClaimFinish::Abandon { .. }) => {
                    &&& final(self).active.is_none()
                    &&& !final(self).trial_observing
                    &&& final(self).continuation.is_none()
                    &&& final(self).ended@ == spec_ended_append(old(self).ended@, (u.number, Stage::Abandoned))
                }
                (Some(u), ClaimFinish::Commit { .. }) => {
                    &&& final(self).active.is_none()
                    &&& !final(self).trial_observing
                    &&& final(self).continuation.is_none()
                    &&& final(self).ended@ == spec_ended_append(old(self).ended@, (u.number, Stage::Committed))
                }
                (Some(u), ClaimFinish::Rollback { .. }) => {
                    &&& final(self).active.is_none()
                    &&& !final(self).trial_observing
                    &&& final(self).continuation.is_none()
                    &&& final(self).ended@ == spec_ended_append(old(self).ended@, (u.number, Stage::RolledBack))
                }
                _ => true,
            },
        decreases spec_finish_rank(finish), 1nat,
    {
        match finish {
            ClaimFinish::Prepare {
                retire,
                serving,
                hosts,
                now_ns,
            } => {
                if self.active_is_ended() {
                    // The update was abandoned while its target epoch was being claimed.
                    self.abandon_claims(now_ns);
                    return;
                }
                if let Some(mut u) = self.active.take() {
                    if let ActiveForm::Epoch(mut t) = u.form {
                        t.claimed = true;
                        t.retire.clear();
                        u.form = ActiveForm::Epoch(t);
                    }
                    self.active = Some(u);
                }
                if !retire.is_empty() {
                    self.emit_grow_on(hosts.as_slice(), serving.as_slice());
                }
            }
            ClaimFinish::Abandon {
                epoch,
                hosts,
                now_ns,
                claimed,
            } => {
                if claimed {
                    let nodes = match &self.active {
                        Some(u) => clone_nodes(u.nodes.as_slice()),
                        None => Vec::new(),
                    };
                    self.emit_grow_on(hosts.as_slice(), nodes.as_slice());
                } else {
                    // An unclaimed target epoch is retired by the next epoch update's first
                    // claim, once its targets are proven ended; unproven, its storage stays held.
                    let proven = match &self.active {
                        Some(u) => Self::unproven(u, stopped.as_slice()).len() == 0,
                        None => false,
                    };
                    if let Some(mut u) = self.active.take() {
                        if let ActiveForm::Epoch(mut t) = u.form {
                            if proven {
                                t.retire.push(epoch);
                            } else {
                                u.storage_kept.push(fmt_storage_kept(epoch));
                            }
                            u.form = ActiveForm::Epoch(t);
                        }
                        self.active = Some(u);
                    }
                }
                self.finish_if_ended(now_ns);
            }
            ClaimFinish::Commit {
                released_hosts,
                targets,
                now_ns,
            } => {
                self.emit_grow_on(released_hosts.as_slice(), targets.as_slice());
                self.finish_if_ended(now_ns);
            }
            ClaimFinish::Rollback {
                released_hosts,
                now_ns,
            } => {
                let nodes = match &self.active {
                    Some(u) => clone_nodes(u.nodes.as_slice()),
                    None => Vec::new(),
                };
                self.emit_grow_on(released_hosts.as_slice(), nodes.as_slice());
                self.set_stage_and_emit(Stage::RolledBack);
                self.finish_if_ended(now_ns);
            }
        }
    }

    fn complete_claim_seq(&mut self, first_error: Option<String>, finish: ClaimFinish, stopped: Vec<u64>)
        requires
            old(self).claim_ready_wf(&finish),
        ensures
            final(self).wf(),
            spec_updater_inv(final(self).spec_view()),
            match (&old(self).active, &finish) {
                (Some(u), ClaimFinish::Prepare { .. }) => {
                    ||| (final(self).active.is_some()
                        && final(self).active.unwrap().number == u.number
                        && match (&u.form, &final(self).active.unwrap().form) {
                            (ActiveForm::Epoch(t1), ActiveForm::Epoch(t2)) => t2.plan.epoch == t1.plan.epoch,
                            _ => false,
                        }
                        && !final(self).active.unwrap().back
                        && final(self).ended@ == old(self).ended@
                        && (
                            (final(self).active.unwrap().stage == Stage::Preparing
                                && final(self).continuation.is_none())
                            || (final(self).active.unwrap().stage == Stage::Abandoned
                                && final(self).spec_view().continuation == SpecContinuation::ClaimAbandon)
                        ))
                    ||| (final(self).active.is_none()
                        && !final(self).trial_observing
                        && final(self).continuation.is_none()
                        && final(self).ended@ == spec_ended_append(old(self).ended@, (u.number, Stage::Abandoned)))
                }
                (Some(u), ClaimFinish::Abandon { .. }) => {
                    &&& final(self).active.is_none()
                    &&& !final(self).trial_observing
                    &&& final(self).continuation.is_none()
                    &&& final(self).ended@ == spec_ended_append(old(self).ended@, (u.number, Stage::Abandoned))
                }
                (Some(u), ClaimFinish::Commit { .. }) => {
                    &&& final(self).active.is_none()
                    &&& !final(self).trial_observing
                    &&& final(self).continuation.is_none()
                    &&& final(self).ended@ == spec_ended_append(old(self).ended@, (u.number, Stage::Committed))
                }
                (Some(u), ClaimFinish::Rollback { .. }) => {
                    &&& final(self).active.is_none()
                    &&& !final(self).trial_observing
                    &&& final(self).continuation.is_none()
                    &&& final(self).ended@ == spec_ended_append(old(self).ended@, (u.number, Stage::RolledBack))
                }
                _ => true,
            },
    {
        match finish {
            ClaimFinish::Prepare {
                retire,
                serving,
                hosts,
                now_ns,
            } => {
                if self.active_is_ended() {
                    // The update was abandoned while its target epoch was being claimed.
                    self.abandon_claims(now_ns);
                    proof { self.lemma_wf_implies_spec_inv(); }
                    return;
                }
                if let Some(reason) = first_error {
                    self.abandon(Failure::new(FailureKind::ClaimFailed, reason), now_ns);
                    proof { self.lemma_wf_implies_spec_inv(); }
                    return;
                }
                if let Some(mut u) = self.active.take() {
                    if let ActiveForm::Epoch(mut t) = u.form {
                        t.claimed = true;
                        t.retire.clear();
                        u.form = ActiveForm::Epoch(t);
                    }
                    self.active = Some(u);
                }
                if !retire.is_empty() {
                    self.emit_grow_on(hosts.as_slice(), serving.as_slice());
                }
                proof { self.lemma_wf_implies_spec_inv(); }
            }
            ClaimFinish::Abandon {
                epoch,
                hosts,
                now_ns,
                ..
            } => {
                if first_error.is_none() {
                    let nodes = match &self.active {
                        Some(u) => clone_nodes(u.nodes.as_slice()),
                        None => Vec::new(),
                    };
                    self.emit_grow_on(hosts.as_slice(), nodes.as_slice());
                } else {
                    if let Some(mut u) = self.active.take() {
                        u.claim_failed = first_error;
                        self.active = Some(u);
                    }
                    // The retirement a node refused is the next epoch update's first claim's,
                    // as long as the targets are proven ended.
                    let proven = match &self.active {
                        Some(u) => Self::unproven(u, stopped.as_slice()).len() == 0,
                        None => false,
                    };
                    if let Some(mut u) = self.active.take() {
                        if let ActiveForm::Epoch(mut t) = u.form {
                            if proven {
                                t.retire.push(epoch);
                            } else {
                                u.storage_kept.push(fmt_storage_kept(epoch));
                            }
                            u.form = ActiveForm::Epoch(t);
                        }
                        self.active = Some(u);
                    }
                }
                self.finish_if_ended(now_ns);
                proof { self.lemma_wf_implies_spec_inv(); }
            }
            ClaimFinish::Commit {
                released_hosts,
                targets,
                now_ns,
            } => {
                if let Some(mut u) = self.active.take() {
                    u.claim_failed = first_error;
                    self.active = Some(u);
                }
                self.emit_grow_on(released_hosts.as_slice(), targets.as_slice());
                self.finish_if_ended(now_ns);
                proof { self.lemma_wf_implies_spec_inv(); }
            }
            ClaimFinish::Rollback {
                released_hosts,
                now_ns,
            } => {
                let nodes = match &self.active {
                    Some(u) => clone_nodes(u.nodes.as_slice()),
                    None => Vec::new(),
                };
                if let Some(mut u) = self.active.take() {
                    u.claim_failed = first_error;
                    self.active = Some(u);
                }
                self.emit_grow_on(released_hosts.as_slice(), nodes.as_slice());
                self.set_stage_and_emit(Stage::RolledBack);
                self.finish_if_ended(now_ns);
                proof { self.lemma_wf_implies_spec_inv(); }
            }
        }
    }

    /// Transitions `u.stage` to `stage`, clears `u.acknowledged`, and emits `Output::StageEntered`.
    fn set_stage_and_emit(&mut self, stage: Stage)
        requires
            old(self).queue_wf(),
            old(self).active.is_some(),
        ensures
            final(self).queue_wf(),
            final(self).records == old(self).records,
            final(self).continuation == old(self).continuation,
            final(self).trial_observing == old(self).trial_observing,
            final(self).unavailable == old(self).unavailable,
            final(self).retire == old(self).retire,
            final(self).ended == old(self).ended,
            final(self).active.is_some(),
            final(self).active.unwrap().stage == stage,
            final(self).active.unwrap().acknowledged@.len() == 0,
            final(self).active.unwrap().number == old(self).active.unwrap().number,
            final(self).active.unwrap().digest == old(self).active.unwrap().digest,
            final(self).active.unwrap().serving_epoch == old(self).active.unwrap().serving_epoch,
            final(self).active.unwrap().group == old(self).active.unwrap().group,
            final(self).active.unwrap().target_modules == old(self).active.unwrap().target_modules,
            final(self).active.unwrap().has_package_source == old(self).active.unwrap().has_package_source,
            final(self).active.unwrap().form == old(self).active.unwrap().form,
            final(self).active.unwrap().nodes == old(self).active.unwrap().nodes,
            final(self).active.unwrap().back == old(self).active.unwrap().back,
            final(self).active.unwrap().failure == old(self).active.unwrap().failure,
            final(self).active.unwrap().commit_asked == old(self).active.unwrap().commit_asked,
            final(self).active.unwrap().rollback_asked == old(self).active.unwrap().rollback_asked,
            final(self).active.unwrap().trial_ns == old(self).active.unwrap().trial_ns,
            final(self).active.unwrap().switch_began_ns == old(self).active.unwrap().switch_began_ns,
            final(self).active.unwrap().switched_in_ns == old(self).active.unwrap().switched_in_ns,
            final(self).active.unwrap().trial_began_ns == old(self).active.unwrap().trial_began_ns,
            final(self).active.unwrap().uncompared == old(self).active.unwrap().uncompared,
            final(self).active.unwrap().claim_failed == old(self).active.unwrap().claim_failed,
            final(self).active.unwrap().program == old(self).active.unwrap().program,
    {
        if let Some(mut u) = self.active.take() {
            u.stage = stage;
            u.acknowledged.clear();
            let number = u.number;
            self.active = Some(u);
            self.emit(Output::StageEntered {
                update: number,
                stage,
            });
        }
    }

    fn apply_update(&mut self, spec: UpdateSpec, now_ns: u64)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            old(self).active.is_some() ==> final(self).spec_view() == old(self).spec_view(),
            old(self).active.is_none() ==> match &spec.form {
                UpdateForm::Generation | UpdateForm::Program { .. } => spec_updater_start_generation(
                    old(self).spec_view(),
                    final(self).spec_view(),
                    spec.number,
                ),
                UpdateForm::Epoch(plan) => spec_updater_start_epoch(
                    old(self).spec_view(),
                    final(self).spec_view(),
                    spec.number,
                    plan.epoch,
                ),
                UpdateForm::Recovery { epoch, .. } => spec_updater_start_recovery(
                    old(self).spec_view(),
                    final(self).spec_view(),
                    spec.number,
                    *epoch,
                ),
            },
    {
        if self.active.is_some() {
            self.emit(Output::RefusedInProgress);
            return;
        }
        if let UpdateForm::Recovery { .. } = &spec.form {
            self.start_recovery(spec, now_ns);
            return;
        }
        self.trial_observing = false;
        let is_gen = match &spec.form {
            UpdateForm::Generation | UpdateForm::Program { .. } | UpdateForm::Recovery { .. } => true,
            UpdateForm::Epoch(_) => false,
        };
        let ghost spec_target_epoch: u64 = match &spec.form {
            UpdateForm::Generation | UpdateForm::Program { .. } | UpdateForm::Recovery { .. } => spec.serving_epoch,
            UpdateForm::Epoch(plan) => plan.epoch,
        };
        // A program update swaps the replicas' programs while one replica holds its world's
        // first rank; with none, it is a generation's.
        let program = match &spec.form {
            UpdateForm::Program { standbys } => {
                let replicas = Self::program_replicas(spec.nodes.as_slice());
                if replicas.len() > 0 {
                    Some(ProgramSwap {
                        replicas,
                        swapped: Vec::new(),
                        switched: false,
                        standbys: clone_replicas_of(standbys.as_slice()),
                    })
                } else {
                    None
                }
            }
            _ => None,
        };
        let form = match spec.form {
            UpdateForm::Generation | UpdateForm::Program { .. } | UpdateForm::Recovery { .. } => ActiveForm::Generation,
            UpdateForm::Epoch(plan) => {
                // The epochs earlier updates dropped, whose engines were proven ended: the
                // update's first claim retires them.
                let retire = clone_u64_vec(self.retire.as_slice());
                self.retire.clear();
                let kept = plan.keeps;
                ActiveForm::Epoch(Box::new(EpochTrial {
                    plan: *plan,
                    retire,
                    targets: Vec::new(),
                    build: None,
                    kept,
                    host_refused: Vec::new(),
                    moved_bytes: 0,
                    generation: None,
                    parked: Vec::new(),
                    serving: Vec::new(),
                    draining: false,
                    drained: Vec::new(),
                    targets_draining: false,
                    target_left: Vec::new(),
                    previous_stopped: false,
                    previous_exited: Vec::new(),
                    weights_kept: Vec::new(),
                    relaunch_due: Vec::new(),
                    claimed: false,
                    targets_exited: Vec::new(),
                    relaunching: Vec::new(),
                    lost: Vec::new(),
                }))
            }
        };

        let mut i: usize = 0;
        while i < spec.nodes.len()
            invariant
                0 <= i <= spec.nodes@.len(),
                self.queue_wf(),
                records_wf(self.records@),
                unavail_wf(self.unavailable@),
                self.ended@ == old(self).ended@,
                self.active.is_none(),
                self.continuation.is_none(),
                !self.trial_observing,
            decreases spec.nodes@.len() - i,
        {
            self.emit(Output::Adopt {
                host: clone_string(&spec.nodes[i].host),
                group: clone_string(&spec.group),
                rank: spec.nodes[i].rank,
                launch: spec.nodes[i].launch,
                epoch: None,
            });
            i = i + 1;
        }

        if let ActiveForm::Epoch(t) = &form {
            let epoch = t.plan.epoch;
            let modules = clone_string(&t.plan.modules);
            records_insert(
                &mut self.records,
                epoch,
                EpochRecord {
                    status: EpochStatus::Preparing,
                    modules,
                    previous: None,
                    generation: None,
                },
            );
            self.emit(Output::EpochRecorded {
                epoch,
                status: EpochStatus::Preparing,
                generation: None,
                build: None,
            });
        }

        let number = spec.number;
        let active = ActiveUpdate {
            number,
            digest: spec.digest,
            serving_epoch: spec.serving_epoch,
            group: spec.group,
            target_modules: spec.target_modules,
            has_package_source: spec.has_package_source,
            stage: Stage::Preparing,
            form,
            nodes: spec.nodes,
            acknowledged: Vec::new(),
            back: false,
            failure: None,
            commit_asked: false,
            rollback_asked: None,
            trial_ns: spec.trial_ns,
            switch_began_ns: None,
            switched_in_ns: None,
            trial_began_ns: None,
            uncompared: Vec::new(),
            claim_failed: None,
            unserved: Vec::new(),
            storage_kept: Vec::new(),
            publish_failed: Vec::new(),
            program,
        };
        self.active = Some(active);
        self.emit(Output::StageEntered {
            update: number,
            stage: Stage::Preparing,
        });

        // A generation update and a program update alike first have every node holding an engine
        // of theirs hold the deployment package's source.
        if is_gen {
            self.prepare_generation(now_ns);
        } else {
            self.prepare_epoch(now_ns);
        }
        proof {
            self.lemma_wf_implies_spec_inv();
        }
    }

    /// Starts a generation or program update: with the deployment package's source, it is copied
    /// to every host of the update's engines first, one copy at a time (the continuation
    /// `CopySources`), and the update goes on once the last copy ended ([`Self::sources_copied`]).
    /// An engine on another host than the leader's builds or installs a module of the source's
    /// digest from its node's copy alone, so neither a preparation nor a program is asked of an
    /// engine before its node holds that copy.
    fn prepare_generation(&mut self, now_ns: u64)
        requires
            old(self).wf(),
            old(self).continuation.is_none(),
            old(self).active.is_some(),
            old(self).active.unwrap().stage == Stage::Preparing,
            !old(self).active.unwrap().back,
            match &old(self).active.unwrap().form { ActiveForm::Generation => true, _ => false },
        ensures
            final(self).wf(),
            final(self).active == old(self).active,
            final(self).records == old(self).records,
            final(self).ended == old(self).ended,
            final(self).trial_observing == old(self).trial_observing,
            match &final(self).continuation {
                None | Some(Continuation::CopySources { .. }) | Some(Continuation::Programs { .. }) => true,
                _ => false,
            },
    {
        let copy_hosts = match &self.active {
            Some(u) if u.has_package_source => Self::source_hosts(u),
            _ => Vec::new(),
        };
        if !copy_hosts.is_empty() {
            let first = clone_string(&copy_hosts[0]);
            let ticket = self.issue();
            self.continuation = Some(Continuation::CopySources {
                hosts: copy_hosts,
                next_index: 1,
                now_ns,
                ticket,
            });
            self.emit(Output::CopySource(CopySource { ticket, host: first }));
            return;
        }
        self.sources_copied();
    }

    /// The hosts of `u`'s engines, each once and in order: its nodes' and, for a program update,
    /// its parked standbys', which install the target's program once the update committed.
    fn source_hosts(u: &ActiveUpdate) -> Vec<String> {
        let mut hosts = Self::node_hosts(u.nodes.as_slice());
        if let Some(swap) = &u.program {
            let mut i: usize = 0;
            while i < swap.standbys.len()
                invariant
                    0 <= i <= swap.standbys@.len(),
                decreases swap.standbys@.len() - i,
            {
                str_set_insert_sorted(&mut hosts, clone_string(&swap.standbys[i].0));
                i = i + 1;
            }
        }
        hosts
    }

    /// Every host of the update's engines holds the deployment package's source (or the update
    /// has none to copy): a program update has its first replica's engine build the target's
    /// modules, a generation update has every engine prepare.
    fn sources_copied(&mut self)
        requires
            old(self).wf(),
            old(self).continuation.is_none(),
            old(self).active.is_some(),
            old(self).active.unwrap().stage == Stage::Preparing,
            !old(self).active.unwrap().back,
            match &old(self).active.unwrap().form { ActiveForm::Generation => true, _ => false },
        ensures
            final(self).wf(),
            final(self).active == old(self).active,
            final(self).records == old(self).records,
            final(self).ended == old(self).ended,
            final(self).trial_observing == old(self).trial_observing,
            match &final(self).continuation {
                None | Some(Continuation::Programs { .. }) => true,
                _ => false,
            },
    {
        let swaps = match &self.active {
            Some(u) => u.program.is_some(),
            None => false,
        };
        if swaps {
            self.start_program();
        } else {
            self.send_prepare_commands();
        }
    }

    fn send_prepare_commands(&mut self)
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
    {
        let nodes = match &self.active {
            Some(u) => clone_nodes(u.nodes.as_slice()),
            None => Vec::new(),
        };
        let update = match &self.active {
            Some(u) => u.number,
            None => 0,
        };
        // Every engine is told to prepare the generation numbered one past the update's number.
        // Updates are numbered in increasing order and never twice, so the number is the same for
        // every rank of a world, above every generation any engine prepared for an earlier update
        // (a rolled-back one included) or started at (`FIRST_GENERATION`), and used by no other
        // update: it holds across a restart of the daemon, which keeps no generation of its own.
        // The last update number is given the largest generation number, as the one before it
        // is: an engine that prepared that one refuses it.
        let generation = if update < u64::MAX { update + FIRST_GENERATION } else { update };
        let mut i: usize = 0;
        while i < nodes.len()
            invariant
                0 <= i <= nodes@.len(),
                self.queue_wf(),
                self.records == old(self).records,
                self.active == old(self).active,
                self.continuation == old(self).continuation,
                self.trial_observing == old(self).trial_observing,
                self.unavailable == old(self).unavailable,
                self.retire == old(self).retire,
                self.ended == old(self).ended,
            decreases nodes@.len() - i,
        {
            self.emit(Output::Command(Command {
                host: clone_string(&nodes[i].host),
                launch: nodes[i].launch,
                command: EngineCommand::Prepare { update, generation },
            }));
            i = i + 1;
        }
    }

    fn prepare_epoch(&mut self, now_ns: u64)
        requires
            old(self).wf(),
            old(self).continuation.is_none(),
            old(self).active.is_some(),
            old(self).active.unwrap().stage == Stage::Preparing,
            !old(self).active.unwrap().back,
            match &old(self).active.unwrap().form {
                ActiveForm::Epoch(t) => t.targets@.len() == 0,
                _ => false,
            },
        ensures
            final(self).wf(),
            // A plan with target launches starts spawning them.
            Self::spec_plans_launches(old(self).active.unwrap()) ==> {
                &&& final(self).active.is_some()
                &&& final(self).active.unwrap().number == old(self).active.unwrap().number
                &&& final(self).active.unwrap().stage == Stage::Preparing
                &&& !final(self).active.unwrap().back
                &&& match (&old(self).active.unwrap().form, &final(self).active.unwrap().form) {
                    (ActiveForm::Epoch(t1), ActiveForm::Epoch(t2)) => t2.plan.epoch == t1.plan.epoch,
                    _ => false,
                }
                &&& final(self).records == old(self).records
                &&& final(self).ended == old(self).ended
                &&& final(self).trial_observing == old(self).trial_observing
            },
            // One with none has no engine to serve its epoch: it is abandoned at preparation
            // (`Updater.tla` `PrepareEpoch`), so no route names an epoch nothing started.
            !Self::spec_plans_launches(old(self).active.unwrap())
                ==> spec_updater_abandon(old(self).spec_view(), final(self).spec_view()),
    {
        let (group, launches) = match &self.active {
            Some(u) => match &u.form {
                ActiveForm::Epoch(t) => (
                    clone_string(&u.group),
                    clone_target_launches(t.plan.launches.as_slice()),
                ),
                ActiveForm::Generation | ActiveForm::Recovery(_) => return,
            },
            None => return,
        };
        if !launches.is_empty() {
            let host = clone_string(&launches[0].host);
            let rank = launches[0].rank;
            let launch = launches[0].launch;
            let ticket = self.issue();
            self.continuation = Some(Continuation::SpawnTargets {
                next_index: 0,
                launches,
                now_ns,
                ticket,
            });
            self.emit(Output::Spawn(Spawn {
                ticket,
                index: 0,
                host,
                group,
                rank,
                launch,
            }));
        } else {
            proof { self.lemma_wf_implies_spec_inv(); }
            self.abandon(
                Failure::new(
                    FailureKind::PrepareFailed,
                    "the epoch update has no target launch: no engine would serve its epoch"
                        .to_owned(),
                ),
                now_ns,
            );
        }
    }

    /// Whether `u`, an epoch update, plans a target launch.
    spec fn spec_plans_launches(u: ActiveUpdate) -> bool {
        match u.form {
            ActiveForm::Epoch(t) => t.plan.launches@.len() > 0,
            _ => false,
        }
    }

    fn claim_prepared_epoch(&mut self, now_ns: u64)
        requires
            old(self).wf(),
            old(self).continuation.is_none(),
            old(self).active.is_some(),
            old(self).active.unwrap().stage == Stage::Preparing,
            !old(self).active.unwrap().back,
            match &old(self).active.unwrap().form { ActiveForm::Epoch(_) => true, _ => false },
        ensures
            final(self).wf(),
            final(self).active.is_some(),
            final(self).active.unwrap().number == old(self).active.unwrap().number,
            final(self).active.unwrap().stage == Stage::Preparing,
            !final(self).active.unwrap().back,
            match (&old(self).active.unwrap().form, &final(self).active.unwrap().form) {
                (ActiveForm::Epoch(t1), ActiveForm::Epoch(t2)) =>
                    t2.plan.epoch == t1.plan.epoch && t2.targets@.len() == t1.targets@.len(),
                _ => false,
            },
            final(self).continuation.is_none()
                || final(self).spec_view().continuation == SpecContinuation::ClaimPrepare,
            final(self).records == old(self).records,
            final(self).ended == old(self).ended,
            final(self).trial_observing == old(self).trial_observing,
    {
        let (hosts, epoch, targets, retire, serving) = match &self.active {
            Some(u) => match &u.form {
                ActiveForm::Epoch(t) => {
                    let mut srv = clone_nodes(u.nodes.as_slice());
                    let bys = clone_nodes(t.plan.bystanders.as_slice());
                    let mut bi: usize = 0;
                    while bi < bys.len()
                        invariant
                            0 <= bi <= bys@.len(),
                        decreases bys@.len() - bi,
                    {
                        srv.push(clone_node(&bys[bi]));
                        bi = bi + 1;
                    }
                    (
                        Self::hosts(u),
                        t.plan.epoch,
                        clone_nodes(t.targets.as_slice()),
                        clone_u64_vec(t.retire.as_slice()),
                        srv,
                    )
                }
                ActiveForm::Generation | ActiveForm::Recovery(_) => return,
            },
            None => return,
        };
        let steps = Self::build_claim_steps(
            hosts.as_slice(),
            epoch,
            targets.as_slice(),
            retire.as_slice(),
            &[],
            0,
        );
        self.start_claim_seq(
            steps,
            ClaimFinish::Prepare {
                retire,
                serving,
                hosts,
                now_ns,
            },
            Vec::new(),
        );
    }

    fn reply_source_copied(
        &mut self,
        hosts: Vec<String>,
        next_index: usize,
        now_ns: u64,
        ok: bool,
        reason: String,
    )
        requires
            old(self).queue_wf(),
            records_wf(old(self).records@),
            unavail_wf(old(self).unavailable@),
            forall|i: int| 0 <= i < old(self).ended@.len() ==> (#[trigger] old(self).ended@[i]).1.spec_ended(),
            old(self).continuation.is_none(),
            old(self).active.is_some(),
            next_index <= hosts@.len(),
            !old(self).active.unwrap().back,
            old(self).active.unwrap().stage == Stage::Preparing || old(self).active.unwrap().stage == Stage::Abandoned,
            old(self).trial_observing ==> old(self).active.unwrap().stage.spec_ended(),
            idx_set_wf(old(self).active.unwrap().acknowledged@, old(self).active.unwrap().nodes@.len()),
            match &old(self).active.unwrap().form { ActiveForm::Generation => true, _ => false },
        ensures
            final(self).wf(),
            spec_updater_inv(final(self).spec_view()),
            ({
                let u = old(self).spec_view().active.unwrap();
                ||| (final(self).active.is_some()
                    && final(self).spec_view().active.unwrap().number == u.number
                    && !final(self).spec_view().active.unwrap().is_epoch
                    && final(self).spec_view().active.unwrap().stage == Stage::Preparing
                    && !final(self).spec_view().active.unwrap().back
                    && (final(self).spec_view().continuation == SpecContinuation::CopySources
                        || final(self).spec_view().continuation == SpecContinuation::Programs
                        || final(self).spec_view().continuation == SpecContinuation::None)
                    && final(self).spec_view().ended == old(self).spec_view().ended)
                ||| (final(self).active.is_none()
                    && !final(self).trial_observing
                    && final(self).continuation.is_none()
                    && final(self).ended@ == spec_ended_append(old(self).ended@, (u.number, Stage::Abandoned)))
            }),
    {
        if self.active_is_ended() {
            self.finish_if_ended(now_ns);
            proof { self.lemma_wf_implies_spec_inv(); }
            return;
        }
        if !ok {
            if let Some(mut u) = self.active.take() {
                u.failure = Some(Failure::new(FailureKind::PrepareFailed, reason));
                self.active = Some(u);
            }
            self.set_stage_and_emit(Stage::Abandoned);
            self.finish_if_ended(now_ns);
            proof { self.lemma_wf_implies_spec_inv(); }
            return;
        }
        if next_index < hosts.len() {
            let next_host = clone_string(&hosts[next_index]);
            let ticket = self.issue();
            self.continuation = Some(Continuation::CopySources {
                hosts,
                next_index: next_index + 1,
                now_ns,
                ticket,
            });
            self.emit(Output::CopySource(CopySource { ticket, host: next_host }));
        } else {
            self.sources_copied();
        }
        proof { self.lemma_wf_implies_spec_inv(); }
    }

    fn reply_spawned(
        &mut self,
        next_index: usize,
        launches: Vec<TargetLaunch>,
        now_ns: u64,
        ok: bool,
        lost: bool,
        reason: String,
    )
        requires
            old(self).queue_wf(),
            records_wf(old(self).records@),
            unavail_wf(old(self).unavailable@),
            forall|i: int| 0 <= i < old(self).ended@.len() ==> (#[trigger] old(self).ended@[i]).1.spec_ended(),
            old(self).continuation.is_none(),
            old(self).active.is_some(),
            next_index < launches@.len(),
            !old(self).active.unwrap().back,
            old(self).active.unwrap().stage == Stage::Preparing || old(self).active.unwrap().stage == Stage::Abandoned,
            old(self).trial_observing ==> old(self).active.unwrap().stage.spec_ended(),
            idx_set_wf(old(self).active.unwrap().acknowledged@, old(self).active.unwrap().nodes@.len()),
            match &old(self).active.unwrap().form {
                ActiveForm::Epoch(t) => {
                    &&& t.targets@.len() <= t.plan.launches@.len()
                    &&& next_index == t.targets@.len()
                    &&& launches@.len() == t.plan.launches@.len()
                    &&& idx_set_wf(t.parked@, t.targets@.len())
                    &&& idx_set_wf(t.serving@, t.targets@.len())
                    &&& idx_set_wf(t.target_left@, t.targets@.len())
                    &&& idx_set_wf(t.drained@, old(self).active.unwrap().nodes@.len())
                    &&& idx_set_wf(t.previous_exited@, old(self).active.unwrap().nodes@.len())
                    &&& idx_set_wf(t.weights_kept@, old(self).active.unwrap().nodes@.len())
                    &&& idx_set_wf(t.relaunch_due@, old(self).active.unwrap().nodes@.len())
                    &&& records_dom(old(self).records@).contains(t.plan.epoch)
                }
                ActiveForm::Generation => false,
                ActiveForm::Recovery(_) => false,
            },
        ensures
            final(self).wf(),
            spec_updater_inv(final(self).spec_view()),
            ({
                let u = old(self).spec_view().active.unwrap();
                ||| (final(self).active.is_some()
                    && final(self).spec_view().active.unwrap().number == u.number
                    && final(self).spec_view().active.unwrap().is_epoch
                    && final(self).spec_view().active.unwrap().target_epoch == u.target_epoch
                    && !final(self).spec_view().active.unwrap().back
                    && final(self).spec_view().ended == old(self).spec_view().ended
                    && (
                        (final(self).spec_view().active.unwrap().stage == Stage::Preparing
                            && final(self).spec_view().active.unwrap().targets_len >= u.targets_len
                            && (final(self).spec_view().continuation == SpecContinuation::SpawnTargets
                                || final(self).spec_view().continuation == SpecContinuation::ClaimPrepare
                                || final(self).spec_view().continuation == SpecContinuation::None))
                        || (final(self).spec_view().active.unwrap().stage == Stage::Abandoned
                            && final(self).spec_view().continuation == SpecContinuation::ClaimAbandon)
                    ))
                ||| (final(self).active.is_none()
                    && !final(self).trial_observing
                    && final(self).continuation.is_none()
                    && final(self).ended@ == spec_ended_append(old(self).ended@, (u.number, Stage::Abandoned)))
            }),
    {
        // A spawn that started an engine, or may have, makes the engine a target: an update that
        // ends stops it and reclaims its storage only once it is proven ended.
        if ok || lost {
            let l = &launches[next_index];
            if let Some(mut u) = self.active.take() {
                if let ActiveForm::Epoch(mut t) = u.form {
                    t.targets.push(Node::new(
                        clone_string(&l.host),
                        l.rank,
                        l.launch,
                        l.head,
                        clone_scopes(l.scopes.as_slice()),
                        clone_string(&l.layout),
                        l.epoch,
                    ));
                    u.form = ActiveForm::Epoch(t);
                }
                self.active = Some(u);
            }
        }
        if self.active_is_ended() {
            // The update was abandoned while the spawn was in flight: the engine it started, if
            // any, is stopped like every other target.
            if ok || lost {
                let group = match &self.active {
                    Some(u) => clone_string(&u.group),
                    None => String::new(),
                };
                let ticket = self.issue();
                self.emit(Output::Stop(Stop {
                    ticket,
                    group,
                    launch: launches[next_index].launch,
                }));
            }
            self.abandon_claims(now_ns);
            proof { self.lemma_wf_implies_spec_inv(); }
            return;
        }
        if !ok {
            self.abandon(Failure::new(FailureKind::SpawnFailed, reason), now_ns);
            proof { self.lemma_wf_implies_spec_inv(); }
            return;
        }
        let launch_count = launches.len();
        let next = next_index + 1;
        if next < launch_count {
            let host = clone_string(&launches[next].host);
            let rank = launches[next].rank;
            let launch = launches[next].launch;
            let group = match &self.active {
                Some(u) => clone_string(&u.group),
                None => String::new(),
            };
            let ticket = self.issue();
            self.continuation = Some(Continuation::SpawnTargets {
                next_index: next,
                launches,
                now_ns,
                ticket,
            });
            self.emit(Output::Spawn(Spawn {
                ticket,
                index: next,
                host,
                group,
                rank,
                launch,
            }));
        } else {
            self.claim_prepared_epoch(now_ns);
        }
        proof { self.lemma_wf_implies_spec_inv(); }
    }

    fn reply_claimed(
        &mut self,
        steps: Vec<ClaimStep>,
        mut cursor: usize,
        mut first_error: Option<String>,
        finish: ClaimFinish,
        stopped: Vec<u64>,
        ok: bool,
        reason: String,
    )
        requires
            old(self).claim_ready_wf(&finish),
            cursor < steps@.len(),
        ensures
            final(self).wf(),
            spec_updater_inv(final(self).spec_view()),
            ({
                let u = old(self).spec_view().active.unwrap();
                match &finish {
                    ClaimFinish::Prepare { .. } => {
                        ||| (final(self).spec_view() == (SpecUpdater {
                            continuation: SpecContinuation::ClaimPrepare,
                            ..old(self).spec_view()
                        }))
                        ||| (final(self).active.is_some()
                            && final(self).spec_view().active.unwrap().number == u.number
                            && final(self).spec_view().active.unwrap().is_epoch
                            && final(self).spec_view().active.unwrap().target_epoch == u.target_epoch
                            && !final(self).spec_view().active.unwrap().back
                            && final(self).spec_view().ended == old(self).spec_view().ended
                            && (
                                (final(self).spec_view().active.unwrap().stage == Stage::Preparing
                                    && (final(self).spec_view().continuation == SpecContinuation::ClaimPrepare
                                        || final(self).spec_view().continuation == SpecContinuation::None))
                                || (final(self).spec_view().active.unwrap().stage == Stage::Abandoned
                                    && final(self).spec_view().continuation == SpecContinuation::ClaimAbandon)
                            ))
                        ||| (final(self).active.is_none()
                            && !final(self).trial_observing
                            && final(self).continuation.is_none()
                            && final(self).ended@ == spec_ended_append(old(self).ended@, (u.number, Stage::Abandoned)))
                    }
                    ClaimFinish::Abandon { .. } => {
                        ||| (final(self).active.is_some()
                            && final(self).spec_view().active.unwrap().number == u.number
                            && final(self).spec_view().active.unwrap().is_epoch
                            && final(self).spec_view().active.unwrap().target_epoch == u.target_epoch
                            && final(self).spec_view().active.unwrap().stage == Stage::Abandoned
                            && !final(self).spec_view().active.unwrap().back
                            && final(self).spec_view().continuation == SpecContinuation::ClaimAbandon
                            && final(self).spec_view().ended == old(self).spec_view().ended)
                        ||| (final(self).active.is_none()
                            && !final(self).trial_observing
                            && final(self).continuation.is_none()
                            && final(self).ended@ == spec_ended_append(old(self).ended@, (u.number, Stage::Abandoned)))
                    }
                    ClaimFinish::Commit { .. } => {
                        ||| (final(self).active.is_some()
                            && final(self).spec_view().active.unwrap().number == u.number
                            && final(self).spec_view().active.unwrap().is_epoch
                            && final(self).spec_view().active.unwrap().target_epoch == u.target_epoch
                            && final(self).spec_view().active.unwrap().stage == Stage::Committed
                            && !final(self).spec_view().active.unwrap().back
                            && final(self).spec_view().continuation == SpecContinuation::ClaimCommit
                            && final(self).spec_view().ended == old(self).spec_view().ended)
                        ||| (final(self).active.is_none()
                            && !final(self).trial_observing
                            && final(self).continuation.is_none()
                            && final(self).ended@ == spec_ended_append(old(self).ended@, (u.number, Stage::Committed)))
                    }
                    ClaimFinish::Rollback { .. } => {
                        ||| (final(self).active.is_some()
                            && final(self).spec_view().active.unwrap().number == u.number
                            && final(self).spec_view().active.unwrap().is_epoch
                            && final(self).spec_view().active.unwrap().target_epoch == u.target_epoch
                            && final(self).spec_view().active.unwrap().stage == Stage::Switching
                            && final(self).spec_view().active.unwrap().back
                            && final(self).spec_view().continuation == SpecContinuation::ClaimRollback
                            && final(self).spec_view().ended == old(self).spec_view().ended)
                        ||| (final(self).active.is_none()
                            && !final(self).trial_observing
                            && final(self).continuation.is_none()
                            && final(self).ended@ == spec_ended_append(old(self).ended@, (u.number, Stage::RolledBack)))
                    }
                }
            }),
    {
        let n = steps.len();
        let completed_stop = steps[cursor].stop_on_error;
        let completed_batch = steps[cursor].batch;
        cursor = cursor + 1;
        if !ok {
            if first_error.is_none() {
                first_error = Some(reason);
            }
            if completed_stop {
                while cursor < n && steps[cursor].batch == completed_batch
                    invariant
                        0 <= cursor <= n,
                        n == steps@.len(),
                    decreases n - cursor,
                {
                    cursor = cursor + 1;
                }
            }
        }
        if cursor < n {
            let ticket = self.issue();
            let output = Output::Claim(Claim {
                ticket,
                host: clone_string(&steps[cursor].host),
                epoch: steps[cursor].epoch,
                scopes: clone_scopes(steps[cursor].scopes.as_slice()),
                retire: clone_u64_vec(steps[cursor].retire.as_slice()),
                release: clone_scopes(steps[cursor].release.as_slice()),
            });
            self.continuation = Some(Continuation::ClaimSeq {
                steps,
                cursor,
                first_error,
                finish,
                ticket: Some(ticket),
                stopped,
                awaiting: Vec::new(),
            });
            self.emit(output);
            proof { self.lemma_wf_implies_spec_inv(); }
        } else {
            self.complete_claim_seq(first_error, finish, stopped);
        }
    }

    fn reply_weights_kept(
        &mut self,
        host: String,
        moved_bytes: u64,
        refused: String,
        error: Option<String>,
    )
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            final(self).spec_view() == old(self).spec_view(),
    {
        if let Some(mut u) = self.active.take() {
            if let ActiveForm::Epoch(mut t) = u.form {
                match error {
                    None => {
                        t.moved_bytes = sat_add(t.moved_bytes, moved_bytes);
                        if !refused.is_empty() {
                            t.kept = KeepPrevious::Weights;
                            t.host_refused.push(fmt_host_msg(host.as_str(), refused.as_str()));
                        }
                    }
                    Some(reason) => {
                        if keep_previous_eq(t.plan.keeps, KeepPrevious::Host) {
                            t.kept = KeepPrevious::Weights;
                        }
                        t.host_refused.push(fmt_host_msg(host.as_str(), reason.as_str()));
                    }
                }
                u.form = ActiveForm::Epoch(t);
            }
            self.active = Some(u);
        }
        proof { self.lemma_wf_implies_spec_inv(); }
    }

    /// Applies one input the updater accepted: the old `take`, with every response to an effect
    /// arriving as [`Input::Done`].
    fn step(&mut self, input: Input)
        requires
            old(self).wf(),
            old(self).outputs.view().len() == 0,
            match input {
                Input::Done { done, .. } => spec_answers(done, old(self).asked@),
                _ => true,
            },
        ensures
            final(self).wf(),
            spec_updater_step_for_input(old(self).spec_view(), final(self).spec_view(), input),
    {
        match input {
            Input::Adopt {
                records,
                unavailable,
            } => self.adopt(records, unavailable),
            Input::Apply { spec, now_ns } => self.apply_update(spec, now_ns),
            Input::Events { events, now_ns } => self.handle_events(events, now_ns),
            Input::Commit { now_ns } => self.handle_commit(now_ns),
            Input::Rollback { failure, now_ns } => self.handle_rollback(failure, now_ns),
            Input::Done { done, now_ns } => self.handle_done(done, now_ns),
            Input::BeginTrial => {
                let in_trial = match &self.active {
                    Some(u) => stage_eq(u.stage, Stage::Trial),
                    None => false,
                };
                if in_trial {
                    self.trial_observing = true;
                }
            }
            Input::ThresholdFailed {
                update,
                failure,
                now_ns,
            } => {
                let should_rollback = self.trial_observing && match &self.active {
                    Some(u) => u.number == update && stage_eq(u.stage, Stage::Trial),
                    None => false,
                };
                if should_rollback {
                    self.roll_back(failure, None, now_ns);
                    self.finish_if_ended(now_ns);
                }
                proof { self.lemma_wf_implies_spec_inv(); }
            }
            Input::Tick { now_ns } => {
                let expired = match &self.active {
                    Some(u) => {
                        stage_eq(u.stage, Stage::Trial)
                            && match u.trial_began_ns {
                                Some(began) => sat_add(began, u.trial_ns) <= now_ns,
                                None => false,
                            }
                    }
                    None => false,
                };
                if expired {
                    self.handle_commit(now_ns);
                }
            }
            Input::PromoteStandby {
                host,
                group,
                rank,
                launch,
                program,
            } => {
                let program_host = clone_string(&host);
                self.emit(Output::Adopt {
                    host: clone_string(&host),
                    group,
                    rank,
                    launch,
                    epoch: None,
                });
                self.emit(Output::Command(Command {
                    host,
                    launch,
                    command: EngineCommand::Promote {
                        recompute: false,
                        grow: false,
                    },
                }));
                if program {
                    // The promoted engine executes the serving program from its next step; its
                    // end is an input, which no update awaits.
                    let ticket = self.issue();
                    self.emit(Output::Program(Program {
                        ticket,
                        host: program_host,
                        launch,
                        build: false,
                        restore: true,
                    }));
                }
            }
            Input::Steer {
                keeps,
                recompute,
                drain_ms,
                share,
                now_ns,
            } => self.steer(keeps, recompute, drain_ms, share, now_ns),
            Input::Retain {
                engines,
                ended,
                epochs,
                hosts,
            } => self.retain(engines, ended, epochs, hosts),
        }
    }


    /// The end of an effect the updater asked for: its identity is awaited no more, and the
    /// effect's own handling takes how it went.
    fn handle_done(&mut self, done: Done, now_ns: u64)
        requires
            old(self).wf(),
            old(self).outputs.view().len() == 0,
            spec_answers(done, old(self).asked@),
        ensures
            final(self).wf(),
            spec_updater_done(old(self).spec_view(), final(self).spec_view()),
    {
        let ticket = done.ticket;
        let effect = done.effect;
        let outcome = done.outcome;
        let tracked_effect = match &effect {
            Effect::Command { .. } => false,
            _ => true,
        };
        if tracked_effect {
            self.forget(ticket);
        }
        if self.recovering() {
            // A recovery takes the ends of its own starts, rooms and publications; the retention
            // in flight takes its own; any other end is of an effect of an update that ended, and
            // nothing of the recovery depends on it.
            proof { self.lemma_wf_implies_spec_inv(); }
            match effect {
                Effect::Restart { replica } => self.recovery_restart_done(ticket, replica, outcome, now_ns),
                Effect::Publish { host, .. } => {
                    if self.publishes(ticket) {
                        self.recovery_published(ticket, host, outcome, now_ns);
                    } else {
                        self.publish_done(host, outcome);
                    }
                }
                Effect::KeepWeights { host, .. } if self.retains(ticket) => {
                    self.retention_kept(ticket, host, outcome);
                }
                Effect::Stop { launch } if self.retains(ticket) => {
                    self.retention_stopped(ticket, launch, outcome);
                }
                Effect::Room {
                    update,
                    host,
                    launch,
                    id,
                } => {
                    let made = match outcome {
                        Outcome::Done => Ok(()),
                        other => Err(outcome_reason(other)),
                    };
                    self.recovery_room_made(update, host, launch, id, made);
                }
                _ => {}
            }
            return;
        }
        match effect {
            Effect::CopySource { host } => {
                self.reply(ticket, Effect::CopySource { host }, outcome);
            }
            Effect::Spawn { index, host, launch } => {
                self.reply(ticket, Effect::Spawn { index, host, launch }, outcome);
            }
            Effect::Claim { host, epoch } => {
                self.reply(ticket, Effect::Claim { host, epoch }, outcome);
            }
            Effect::KeepWeights { host, .. } => {
                if self.retains(ticket) {
                    self.retention_kept(ticket, host, outcome);
                    proof {
                        self.lemma_wf_implies_spec_inv();
                        lemma_same_or_settled_refl(self.spec_view());
                    }
                } else {
                    self.weights_done(host, outcome);
                }
            }
            Effect::Command { host, launch, update } => {
                self.command_done(host, launch, update, outcome, now_ns)
            }
            Effect::Stop { launch } => {
                if self.retains(ticket) {
                    self.retention_stopped(ticket, launch, outcome);
                    proof {
                        self.lemma_wf_implies_spec_inv();
                        lemma_same_or_settled_refl(self.spec_view());
                    }
                } else {
                    self.stop_done(launch, outcome, now_ns);
                }
            }
            Effect::Publish { host, .. } => self.publish_done(host, outcome),
            Effect::Revoke { launch } => self.revocation_done(launch, outcome, now_ns),
            Effect::Relaunch { launch } => match outcome {
                Outcome::Started(started) => self.handle_relaunched(launch, Ok(started), now_ns),
                other => self.handle_relaunched(launch, Err(outcome_reason(other)), now_ns),
            },
            Effect::Room {
                update,
                host,
                launch,
                id,
            } => {
                let made = match outcome {
                    Outcome::Done => Ok(()),
                    other => Err(outcome_reason(other)),
                };
                self.handle_room_made(update, host, launch, id, made, now_ns);
            }
            Effect::Program { .. } => self.program_done(ticket, outcome, now_ns),
            Effect::Restart { .. } => {
                // A start every one of which a recovery awaits before it settles: none ends
                // outside one.
                proof {
                    self.lemma_wf_implies_spec_inv();
                    lemma_same_or_settled_refl(self.spec_view());
                }
            }
        }
    }

    /// The end of the revocation of the target of launch `launch` (`Updater.tla`
    /// `RevocationDone`): a target revoked can serve nothing more, so it counts as proven ended
    /// and the claims the rollback awaits go on. A revocation that did not end leaves it awaited.
    fn revocation_done(&mut self, launch: u64, outcome: Outcome, now_ns: u64)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            spec_updater_same_or_settled(old(self).spec_view(), final(self).spec_view()),
    {
        let revoked = match &outcome {
            Outcome::Done => true,
            _ => false,
        };
        let target = match &self.active {
            Some(u) => match Self::launch_of(u, launch) {
                Some((_, true)) => true,
                _ => false,
            },
            None => false,
        };
        // A revoked target is proven unable to serve, as a reaped one is proven ended.
        if revoked && target {
            self.stop_ended(launch, true, String::new());
        } else {
            proof {
                self.lemma_wf_implies_spec_inv();
                lemma_same_or_settled_refl(self.spec_view());
            }
        }
        self.progress(now_ns);
        self.finish_if_ended(now_ns);
        proof { self.lemma_wf_implies_spec_inv(); }
    }

    /// The end of a retention of the previous epoch's weights on `host`.
    fn weights_done(&mut self, host: String, outcome: Outcome)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            final(self).spec_view() == old(self).spec_view(),
    {
        match outcome {
            Outcome::Kept {
                moved_bytes,
                refused,
            } => self.reply_weights_kept(host, moved_bytes, refused, None),
            Outcome::Failed(reason) | Outcome::Unknown(reason) => {
                self.reply_weights_kept(host, 0, String::new(), Some(reason))
            }
            Outcome::Declined => {
                self.reply_weights_kept(host, 0, String::new(), Some(outcome_reason(Outcome::Declined)))
            }
            Outcome::Done | Outcome::Started(_) => {
                self.reply_weights_kept(host, 0, String::new(), None)
            }
        }
    }

    /// A command to the engine of `launch` on `host` did not reach it; `update` names the update
    /// of a generation command.
    fn command_done(
        &mut self,
        host: String,
        launch: u64,
        update: Option<u64>,
        outcome: Outcome,
        now_ns: u64,
    )
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            spec_updater_same_or_settled(old(self).spec_view(), final(self).spec_view()),
    {
        self.undelivered(host.as_str(), launch, update, outcome_reason(outcome), now_ns);
        self.progress(now_ns);
        self.finish_if_ended(now_ns);
        proof { self.lemma_wf_implies_spec_inv(); }
    }

    /// The stop of the engine of `launch` ended as `outcome` states.
    fn stop_done(&mut self, launch: u64, outcome: Outcome, now_ns: u64)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            spec_updater_same_or_settled(old(self).spec_view(), final(self).spec_view()),
    {
        let proven = match &outcome {
            Outcome::Done => true,
            _ => false,
        };
        self.stop_ended(launch, proven, outcome_reason(outcome));
        self.progress(now_ns);
        self.finish_if_ended(now_ns);
        proof { self.lemma_wf_implies_spec_inv(); }
    }

    /// The end of the publication of the committed epoch on `host`: one that failed is reported.
    fn publish_done(&mut self, host: String, outcome: Outcome)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            final(self).spec_view() == old(self).spec_view(),
    {
        let failed = match &outcome {
            Outcome::Done => false,
            _ => true,
        };
        if failed {
            let reason = outcome_reason(outcome);
            if let Some(mut u) = self.active.take() {
                u.publish_failed.push(fmt_host_msg(host.as_str(), reason.as_str()));
                self.active = Some(u);
            }
        }
        proof { self.lemma_wf_implies_spec_inv(); }
    }

    /// The end of the effect in flight of the update's continuation (a copy, a spawn or a
    /// claim): the continuation goes on with it. A response to anything else changes nothing.
    fn reply(&mut self, ticket: Ticket, effect: Effect, outcome: Outcome)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            spec_updater_effect_reply(old(self).spec_view(), final(self).spec_view()),
    {
        let ok = match &outcome {
            Outcome::Done => true,
            _ => false,
        };
        let lost = match &outcome {
            Outcome::Unknown(_) => true,
            _ => false,
        };
        let reason = outcome_reason(outcome);
        let cont = self.continuation.take();
        match (cont, effect) {
            (
                Some(Continuation::CopySources {
                    hosts,
                    next_index,
                    now_ns,
                    ticket: awaited,
                }),
                Effect::CopySource { .. },
            ) if awaited == ticket => {
                self.reply_source_copied(hosts, next_index, now_ns, ok, reason);
            }
            (
                Some(Continuation::SpawnTargets {
                    next_index,
                    launches,
                    now_ns,
                    ticket: awaited,
                }),
                Effect::Spawn { .. },
            ) if awaited == ticket => {
                self.reply_spawned(next_index, launches, now_ns, ok, lost, reason);
            }
            (
                Some(Continuation::ClaimSeq {
                    steps,
                    cursor,
                    first_error,
                    finish,
                    ticket: Some(awaited),
                    stopped,
                    ..
                }),
                Effect::Claim { .. },
            ) if awaited == ticket => {
                self.reply_claimed(steps, cursor, first_error, finish, stopped, ok, reason);
            }
            (other, _) => {
                self.continuation = other;
                proof { self.lemma_wf_implies_spec_inv(); }
            }
        }
    }

    /// A command to the engine of `launch` on `host` did not reach it, for `reason`: the engine
    /// is out of the update's reach. One the update needs to go forward fails the update, as an
    /// engine's fault does; one the update needs to go back by is stopped instead, and its
    /// replica is reported as unserved. A generation command of another update (`update`) is an
    /// earlier update's, which ended: its loss changes nothing.
    fn undelivered(
        &mut self,
        host: &str,
        launch: u64,
        update: Option<u64>,
        reason: String,
        now_ns: u64,
    )
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            spec_updater_same_or_settled(old(self).spec_view(), final(self).spec_view()),
    {
        let lookup = match &self.active {
            Some(u) => match update {
                Some(n) if n != u.number => None,
                _ => Self::node_of(u, host, launch),
            },
            None => None,
        };
        let (index, is_target) = match lookup {
            Some(pair) => pair,
            None => {
                proof {
                    self.lemma_wf_implies_spec_inv();
                    lemma_same_or_settled_refl(self.spec_view());
                }
                return;
            }
        };
        let failure = Failure::new(FailureKind::Fault, fmt_undelivered(launch, host, reason.as_str()));
        let (stage, back, is_gen, group) = match &self.active {
            Some(u) => (
                u.stage,
                u.back,
                match &u.form {
                    ActiveForm::Generation | ActiveForm::Recovery(_) => true,
                    ActiveForm::Epoch(_) => false,
                },
                clone_string(&u.group),
            ),
            None => {
                proof {
                    self.lemma_wf_implies_spec_inv();
                    lemma_same_or_settled_refl(self.spec_view());
                }
                return;
            }
        };
        proof { lemma_same_or_settled_refl(self.spec_view()); }
        if is_target {
            match (stage, back) {
                (Stage::Preparing, _) => self.abandon(failure, now_ns),
                (Stage::Switching, false) | (Stage::Trial, _) => {
                    self.roll_back(failure, Some(index), now_ns);
                }
                (Stage::Switching, true) => {
                    // Its drain did not reach it: it is stopped.
                    let mut stop = false;
                    if let Some(mut u) = self.active.take() {
                        if let ActiveForm::Epoch(mut t) = u.form {
                            let ghost tlen = t.targets@.len();
                            stop = idx_set_insert(&mut t.target_left, index, Ghost(tlen));
                            u.form = ActiveForm::Epoch(t);
                        }
                        self.active = Some(u);
                    }
                    if stop {
                        let ticket = self.issue();
                        self.emit(Output::Stop(Stop { ticket, group, launch }));
                    }
                }
                _ => {}
            }
            proof { self.lemma_wf_implies_spec_inv(); }
            return;
        }
        if is_gen {
            match stage {
                Stage::Preparing => self.abandon(failure, now_ns),
                Stage::Switching if back => {
                    // It cannot be told to go back: it is stopped, and its replica serves nothing.
                    // It runs the generation rolled back until its process ends, so the rollback
                    // counts it back only once its exit is taken (`handle_exit`), not here.
                    let mut stop = false;
                    if let Some(mut u) = self.active.take() {
                        if !idx_set_contains(&u.acknowledged, index) {
                            if !unserved_names(u.unserved.as_slice(), launch) {
                                u.unserved.push((launch, reason));
                            }
                            stop = true;
                        }
                        self.active = Some(u);
                    }
                    if stop {
                        let ticket = self.issue();
                        self.emit(Output::Stop(Stop { ticket, group, launch }));
                    }
                }
                Stage::Switching | Stage::Trial => self.roll_back(failure, Some(index), now_ns),
                _ => {}
            }
            proof { self.lemma_wf_implies_spec_inv(); }
            return;
        }
        // A serving engine of the previous epoch, whose drain or whose return did not reach it:
        // it is stopped, and its replica is reported as unserved.
        let mut stop = false;
        if let Some(mut u) = self.active.take() {
            let ghost nlen = u.nodes@.len();
            match (u.stage, u.back) {
                (Stage::Switching, false) | (Stage::Trial, false) => {
                    if let ActiveForm::Epoch(mut t) = u.form {
                        stop = idx_set_insert(&mut t.drained, index, Ghost(nlen));
                        u.form = ActiveForm::Epoch(t);
                    }
                }
                (Stage::Switching, true) => {
                    stop = idx_set_insert(&mut u.acknowledged, index, Ghost(nlen));
                }
                _ => {}
            }
            if stop {
                u.unserved.push((launch, reason));
            }
            self.active = Some(u);
        }
        if stop {
            let ticket = self.issue();
            self.emit(Output::Stop(Stop { ticket, group, launch }));
        }
        proof { self.lemma_wf_implies_spec_inv(); }
    }

    /// The stop of the engine of `launch` ended, with its node's reaping of it as `proven`, or
    /// for `reason` without it. Only a proven end lets the storage the engine used be
    /// reclaimed; a stop that ended without one leaves that storage held.
    fn stop_ended(&mut self, launch: u64, proven: bool, reason: String)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            spec_updater_same_or_settled(old(self).spec_view(), final(self).spec_view()),
    {
        if proven {
            self.prove_exit(launch);
            self.resolve_stops(None);
        } else {
            if let Some(mut u) = self.active.take() {
                u.storage_kept.push(fmt_stop_unproven(launch, reason.as_str()));
                self.active = Some(u);
            }
            proof { self.lemma_wf_implies_spec_inv(); }
            self.resolve_stops(Some(launch));
        }
    }

    /// The engine of `launch`, a serving engine or a target of the update in flight, was proven
    /// ended: its node reaped it.
    fn prove_exit(&mut self, launch: u64)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            spec_updater_same_or_settled(old(self).spec_view(), final(self).spec_view()),
    {
        proof {
            self.lemma_wf_implies_spec_inv();
            lemma_same_or_settled_refl(self.spec_view());
        }
        let found = match &self.active {
            Some(u) => Self::launch_of(u, launch),
            None => None,
        };
        match found {
            Some((_, true)) => {
                if let Some(mut u) = self.active.take() {
                    if let ActiveForm::Epoch(mut t) = u.form {
                        t.targets_exited.push(launch);
                        u.form = ActiveForm::Epoch(t);
                    }
                    self.active = Some(u);
                }
                proof { self.lemma_wf_implies_spec_inv(); }
            }
            Some((index, false)) => {
                let trial_stop = match &self.active {
                    Some(u) => stage_eq(u.stage, Stage::Trial) && match &u.form {
                        ActiveForm::Epoch(t) => t.previous_stopped,
                        ActiveForm::Generation | ActiveForm::Recovery(_) => false,
                    },
                    None => false,
                };
                if trial_stop {
                    self.keep_weights(index);
                } else {
                    if let Some(mut u) = self.active.take() {
                        if let ActiveForm::Epoch(mut t) = u.form {
                            let ghost nlen = u.nodes@.len();
                            let _ = idx_set_insert(&mut t.previous_exited, index, Ghost(nlen));
                            u.form = ActiveForm::Epoch(t);
                        }
                        self.active = Some(u);
                    }
                    proof { self.lemma_wf_implies_spec_inv(); }
                }
            }
            None => {}
        }
    }

    /// The engine of the update `u` of launch `launch`: a target (`true`) or a serving engine,
    /// by index.
    fn launch_of(u: &ActiveUpdate, launch: u64) -> (res: Option<(usize, bool)>)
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
                if t.targets[i].launch == launch {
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
            if u.nodes[i].launch == launch {
                return Some((i, false));
            }
            i = i + 1;
        }
        None
    }

    fn handle_events(&mut self, events: Vec<EngineEvent>, now_ns: u64)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            spec_updater_events(old(self).spec_view(), final(self).spec_view()),
            old(self).spec_recovering() ==> final(self).spec_view() == old(self).spec_view(),
    {
        // With no update, or a recovery, in flight, no event moves anything: an engine asking for
        // room is refused it, but for one a recovery starts, whose room is asked of the leader
        // ([`Self::recovery_room_wanted`]). A recovery's engines are its replicas' own, which
        // supervise them.
        if self.active.is_none() || self.recovering() {
            let mut i: usize = 0;
            while i < events.len()
                invariant
                    0 <= i <= events@.len(),
                    self.wf(),
                    self.spec_view() == old(self).spec_view(),
                decreases events@.len() - i,
            {
                if let EngineEvent::Report {
                    host,
                    launch,
                    report: EngineReport::RoomWanted { id, devices },
                } = &events[i]
                {
                    self.recovery_room_wanted(host, *launch, *id, devices);
                }
                i = i + 1;
            }
            proof {
                self.lemma_wf_implies_spec_inv();
                lemma_same_or_settled_refl(self.spec_view());
            }
            return;
        }

        let ghost pre_view = self.spec_view();
        proof {
            self.lemma_wf_implies_spec_inv();
            lemma_same_or_settled_refl(pre_view);
        }
        let mut i: usize = 0;
        while i < events.len()
            invariant
                0 <= i <= events@.len(),
                self.wf(),
                spec_updater_same_or_settled(pre_view, self.spec_view()),
            decreases events@.len() - i,
        {
            if self.active.is_none() {
                break;
            }
            if self.active_is_ended() {
                // An update that ended awaits only the proof that the engines it stopped ended.
                if let EngineEvent::Exit { launch, .. } = &events[i] {
                    self.prove_exit(*launch);
                }
            } else {
                match &events[i] {
                    EngineEvent::Hello {
                        host,
                        launch,
                        build,
                    } => self.handle_hello(host.as_str(), *launch, clone_string(build), now_ns),
                    EngineEvent::Report {
                        host,
                        launch,
                        report,
                    } => {
                        let rep = Self::clone_engine_report(report);
                        self.handle_report(host.as_str(), *launch, rep, now_ns);
                    }
                    EngineEvent::Exit {
                        host,
                        launch,
                        status,
                        reason,
                    } => self.handle_exit(host.as_str(), *launch, status.as_str(), reason.as_str(), now_ns),
                }
            }
            i = i + 1;
        }
        self.resolve_stops(None);
        self.progress(now_ns);
        self.finish_if_ended(now_ns);
        proof { self.lemma_wf_implies_spec_inv(); }
    }

    fn clone_engine_report(r: &EngineReport) -> EngineReport {
        match r {
            EngineReport::Prepared { generation, uncompared, update } => EngineReport::Prepared {
                generation: *generation,
                uncompared: clone_string_vec(uncompared.as_slice()),
                update: *update,
            },
            EngineReport::PrepareFailed { reason, update } => EngineReport::PrepareFailed {
                reason: clone_string(reason),
                update: *update,
            },
            EngineReport::Switched { generation, update } => EngineReport::Switched {
                generation: *generation,
                update: *update,
            },
            EngineReport::RolledBack { reason, update } => EngineReport::RolledBack {
                reason: clone_string(reason),
                update: *update,
            },
            EngineReport::Parked { generation, shares_regions } => EngineReport::Parked {
                generation: *generation,
                shares_regions: *shares_regions,
            },
            EngineReport::Serving { generation } => EngineReport::Serving {
                generation: *generation,
            },
            EngineReport::Drained { epoch } => EngineReport::Drained { epoch: *epoch },
            EngineReport::Shrunk { host } => EngineReport::Shrunk {
                host: clone_string(host),
            },
            EngineReport::RoomWanted { id, devices } => {
                let mut devs: Vec<([u8; 16], u64)> = Vec::new();
                let mut i: usize = 0;
                while i < devices.len()
                    invariant
                        0 <= i <= devices@.len(),
                    decreases devices@.len() - i,
                {
                    devs.push(devices[i]);
                    i = i + 1;
                }
                EngineReport::RoomWanted {
                    id: *id,
                    devices: devs,
                }
            }
            EngineReport::Fault(f) => EngineReport::Fault(clone_failure(f)),
        }
    }

    fn handle_hello(&mut self, host: &str, launch: u64, build: String, now_ns: u64)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            spec_updater_same_or_settled(old(self).spec_view(), final(self).spec_view()),
    {
        let valid_target = match &self.active {
            Some(u) => {
                stage_eq(u.stage, Stage::Preparing)
                    && match Self::node_of(u, host, launch) {
                        Some((_, true)) => true,
                        _ => false,
                    }
            }
            None => false,
        };
        if !valid_target {
            proof { self.lemma_wf_implies_spec_inv(); }
            return;
        }
        let mut mismatch_reason: Option<String> = None;
        let mut recorded_out: Option<(u64, Option<u64>, String)> = None;
        if let Some(mut u) = self.active.take() {
            if let ActiveForm::Epoch(mut t) = u.form {
                match &t.build {
                    Some(expected) => {
                        if !str_eq(expected.as_str(), build.as_str()) {
                            mismatch_reason = Some(fmt_build_mismatch(host, build.as_str(), expected.as_str()));
                        }
                    }
                    None => {
                        let epoch = t.plan.epoch;
                        let generation = t.generation;
                        t.build = Some(clone_string(&build));
                        recorded_out = Some((epoch, generation, build));
                    }
                }
                u.form = ActiveForm::Epoch(t);
            }
            self.active = Some(u);
        }
        if let Some(reason) = mismatch_reason {
            self.abandon(Failure::new(FailureKind::BuildMismatch, reason), now_ns);
        } else if let Some((epoch, generation, b)) = recorded_out {
            self.emit(Output::EpochRecorded {
                epoch,
                status: EpochStatus::Preparing,
                generation,
                build: Some(b),
            });
        }
        proof { self.lemma_wf_implies_spec_inv(); }
    }

    fn handle_report(&mut self, host: &str, launch: u64, report: EngineReport, now_ns: u64)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            spec_updater_same_or_settled(old(self).spec_view(), final(self).spec_view()),
    {
        let lookup = match &self.active {
            Some(u) => Self::node_of(u, host, launch),
            None => None,
        };
        let (index, is_target) = match lookup {
            Some(pair) => pair,
            None => {
                if let EngineReport::RoomWanted { id, .. } = report {
                    self.emit(Output::Command(Command {
                        host: host.to_owned(),
                        launch,
                        command: EngineCommand::Room {
                            id,
                            refused: "the engine is no target of the update".to_owned(),
                        },
                    }));
                }
                proof { self.lemma_wf_implies_spec_inv(); }
                return;
            }
        };
        if !is_target {
            if let EngineReport::RoomWanted { id, .. } = report {
                self.emit(Output::Command(Command {
                    host: host.to_owned(),
                    launch,
                    command: EngineCommand::Room {
                        id,
                        refused: "a serving engine is given no room by its own update".to_owned(),
                    },
                }));
                proof { self.lemma_wf_implies_spec_inv(); }
                return;
            }
        }
        let is_gen = match &self.active {
            Some(u) => match &u.form {
                ActiveForm::Generation | ActiveForm::Recovery(_) => true,
                ActiveForm::Epoch(_) => false,
            },
            None => false,
        };
        if is_gen {
            self.generation_report(index, report, now_ns);
        } else if is_target {
            self.target_report(index, report, now_ns);
        } else {
            self.previous_report(index, report);
        }
    }

    fn generation_report(&mut self, node: usize, report: EngineReport, now_ns: u64)
        requires
            old(self).wf(),
            old(self).active.is_some(),
            match &old(self).active.unwrap().form { ActiveForm::Generation => true, _ => false },
            node < old(self).active.unwrap().nodes@.len(),
        ensures
            final(self).wf(),
            spec_updater_same_or_settled(old(self).spec_view(), final(self).spec_view()),
    {
        let (stage, back, swaps, number) = match &self.active {
            Some(u) => (u.stage, u.back, u.program.is_some(), u.number),
            None => {
                proof { self.lemma_wf_implies_spec_inv(); }
                return;
            }
        };
        if swaps {
            // A program update commands its engines nothing: a generation's report answers
            // nothing it awaits.
            proof { self.lemma_wf_implies_spec_inv(); }
            return;
        }
        // A report another update's command caused answers nothing this update awaits
        // (`Updater.tla` `GenerationReport`); an untagged one (0) is taken as this update's.
        let caused_by = match &report {
            EngineReport::Prepared { update, .. }
            | EngineReport::PrepareFailed { update, .. }
            | EngineReport::Switched { update, .. }
            | EngineReport::RolledBack { update, .. } => *update,
            _ => 0,
        };
        if caused_by != 0 && caused_by != number {
            proof { self.lemma_wf_implies_spec_inv(); }
            return;
        }
        match (stage, back, report) {
            (
                Stage::Preparing,
                _,
                EngineReport::Prepared {
                    generation,
                    uncompared,
                    ..
                },
            ) => {
                if let Some(mut u) = self.active.take() {
                    let mut i: usize = 0;
                    while i < uncompared.len()
                        invariant
                            0 <= i <= uncompared@.len(),
                        decreases uncompared@.len() - i,
                    {
                        u.uncompared.push(clone_string(&uncompared[i]));
                        i = i + 1;
                    }
                    let mut n = clone_node(&u.nodes[node]);
                    n.generation = Some(generation);
                    u.nodes.set(node, n);
                    let ghost nlen = u.nodes@.len();
                    let _ = idx_set_insert(&mut u.acknowledged, node, Ghost(nlen));
                    self.active = Some(u);
                }
            }
            (Stage::Preparing, _, EngineReport::PrepareFailed { reason, .. }) => {
                self.abandon(Failure::new(FailureKind::PrepareFailed, reason), now_ns);
            }
            (Stage::Preparing, _, EngineReport::Fault(failure)) => {
                self.abandon(failure, now_ns);
            }
            (Stage::Switching, false, EngineReport::Switched { .. }) => {
                if let Some(mut u) = self.active.take() {
                    let ghost nlen = u.nodes@.len();
                    let _ = idx_set_insert(&mut u.acknowledged, node, Ghost(nlen));
                    self.active = Some(u);
                }
            }
            (Stage::Switching, false, EngineReport::RolledBack { reason, .. })
            | (Stage::Trial, _, EngineReport::RolledBack { reason, .. }) => {
                self.roll_back(
                    Failure::new(FailureKind::RolledBack, reason),
                    Some(node),
                    now_ns,
                );
            }
            (Stage::Switching, true, EngineReport::RolledBack { .. }) => {
                if let Some(mut u) = self.active.take() {
                    let ghost nlen = u.nodes@.len();
                    let _ = idx_set_insert(&mut u.acknowledged, node, Ghost(nlen));
                    self.active = Some(u);
                }
            }
            (Stage::Switching, false, EngineReport::Fault(failure))
            | (Stage::Trial, _, EngineReport::Fault(failure)) => {
                self.roll_back(failure, None, now_ns);
            }
            _ => {}
        }
        proof { self.lemma_wf_implies_spec_inv(); }
    }

    fn target_report(&mut self, target: usize, report: EngineReport, now_ns: u64)
        requires
            old(self).wf(),
            old(self).active.is_some(),
            match &old(self).active.unwrap().form {
                ActiveForm::Epoch(t) => target < t.targets@.len(),
                ActiveForm::Generation => false,
                ActiveForm::Recovery(_) => false,
            },
        ensures
            final(self).wf(),
            spec_updater_same_or_settled(old(self).spec_view(), final(self).spec_view()),
    {
        let (stage, back) = match &self.active {
            Some(u) => (u.stage, u.back),
            None => {
                proof { self.lemma_wf_implies_spec_inv(); }
                return;
            }
        };
        match (stage, back, report) {
            (
                Stage::Preparing,
                _,
                EngineReport::Parked {
                    generation,
                    shares_regions,
                },
            ) => {
                let mut epoch_update: Option<(u64, Option<String>)> = None;
                if let Some(mut u) = self.active.take() {
                    if let ActiveForm::Epoch(mut t) = u.form {
                        let mut tgt = clone_node(&t.targets[target]);
                        tgt.generation = Some(generation);
                        tgt.shares = shares_regions;
                        t.targets.set(target, tgt);
                        t.generation = Some(generation);
                        let ghost tlen = t.targets@.len();
                        let _ = idx_set_insert(&mut t.parked, target, Ghost(tlen));
                        epoch_update = Some((t.plan.epoch, clone_opt_string(&t.build)));
                        u.form = ActiveForm::Epoch(t);
                    }
                    self.active = Some(u);
                }
                if let Some((epoch, build)) = epoch_update {
                    if let Some(ridx) = records_find(&self.records, epoch) {
                        let mut rec = clone_epoch_record(&self.records[ridx].1);
                        rec.generation = Some(generation);
                        records_insert(&mut self.records, epoch, rec);
                    }
                    self.emit(Output::EpochRecorded {
                        epoch,
                        status: EpochStatus::Preparing,
                        generation: Some(generation),
                        build,
                    });
                }
            }
            (s, _, EngineReport::RoomWanted { id, .. }) if !stage_eq(s, Stage::Preparing) => {
                let info = match &self.active {
                    Some(u) => match &u.form {
                        ActiveForm::Epoch(t) => Some((clone_string(&t.targets[target].host), t.targets[target].launch)),
                        ActiveForm::Generation | ActiveForm::Recovery(_) => None,
                    },
                    None => None,
                };
                if let Some((host, launch)) = info {
                    self.emit(Output::Command(Command {
                        host,
                        launch,
                        command: EngineCommand::Room {
                            id,
                            refused: "the update no longer prepares its targets".to_owned(),
                        },
                    }));
                }
            }
            (Stage::Preparing, _, EngineReport::RoomWanted { id, devices }) => {
                let asked = match &self.active {
                    Some(u) => match &u.form {
                        ActiveForm::Epoch(t) => Some((
                            u.number,
                            clone_string(&t.targets[target].host),
                            t.targets[target].launch,
                        )),
                        ActiveForm::Generation | ActiveForm::Recovery(_) => None,
                    },
                    None => None,
                };
                if let Some((update, host, launch)) = asked {
                    let ticket = self.issue();
                    self.emit(Output::AskRoom(Room {
                        ticket,
                        update,
                        host,
                        launch,
                        id,
                        devices,
                    }));
                }
            }
            (Stage::Preparing, _, EngineReport::Fault(failure)) => {
                self.abandon(
                    Failure::new(FailureKind::PrepareFailed, failure.reason),
                    now_ns,
                );
            }
            (Stage::Preparing, _, EngineReport::PrepareFailed { reason, .. }) => {
                self.abandon(Failure::new(FailureKind::PrepareFailed, reason), now_ns);
            }
            (Stage::Switching, false, EngineReport::Serving { generation: held }) => {
                let mismatch = match &self.active {
                    Some(u) => match &u.form {
                        ActiveForm::Epoch(t) => match t.generation {
                            Some(expected) if expected != held => Some(fmt_stale_modules(
                                t.targets[target].host.as_str(),
                                held,
                                expected,
                            )),
                            _ => None,
                        },
                        ActiveForm::Generation | ActiveForm::Recovery(_) => None,
                    },
                    None => None,
                };
                if let Some(reason) = mismatch {
                    self.roll_back(
                        Failure::new(FailureKind::StaleModules, reason),
                        Some(target),
                        now_ns,
                    );
                } else {
                    // The first target serving takes the plan's share of the new requests.
                    let mut route: Option<(u64, u32)> = None;
                    if let Some(mut u) = self.active.take() {
                        if let ActiveForm::Epoch(mut t) = u.form {
                            let first = t.serving.is_empty();
                            let ghost tlen = t.targets@.len();
                            let _ = idx_set_insert(&mut t.serving, target, Ghost(tlen));
                            if first {
                                route = Some((t.plan.epoch, t.plan.share));
                            }
                            u.form = ActiveForm::Epoch(t);
                        }
                        self.active = Some(u);
                    }
                    if let Some((epoch, share)) = route {
                        self.emit(Output::Route { epoch, share });
                    }
                }
            }
            (Stage::Switching, true, EngineReport::Drained { .. }) => {
                if let Some(mut u) = self.active.take() {
                    if let ActiveForm::Epoch(mut t) = u.form {
                        let ghost tlen = t.targets@.len();
                        let _ = idx_set_insert(&mut t.target_left, target, Ghost(tlen));
                        u.form = ActiveForm::Epoch(t);
                    }
                    self.active = Some(u);
                }
            }
            (Stage::Switching, true, EngineReport::Shrunk { host }) => {
                let mut growing: Vec<Node> = Vec::new();
                if let Some(u) = &self.active {
                    if let ActiveForm::Epoch(t) = &u.form {
                        let mut i: usize = 0;
                        while i < u.nodes.len()
                            invariant
                                0 <= i <= u.nodes@.len(),
                            decreases u.nodes@.len() - i,
                        {
                            if drains_across(&u.nodes[i], t.targets.as_slice(), t.plan.target_layouts.as_slice()) {
                                growing.push(clone_node(&u.nodes[i]));
                            }
                            i = i + 1;
                        }
                    }
                }
                let mut hvec: Vec<String> = Vec::new();
                hvec.push(host);
                self.emit_grow_on(hvec.as_slice(), growing.as_slice());
            }
            (Stage::Switching, true, EngineReport::Fault(_)) => {
                let mut stop: Option<(String, u64)> = None;
                if let Some(mut u) = self.active.take() {
                    if let ActiveForm::Epoch(mut t) = u.form {
                        let ghost tlen = t.targets@.len();
                        if idx_set_insert(&mut t.target_left, target, Ghost(tlen)) {
                            stop = Some((clone_string(&u.group), t.targets[target].launch));
                        }
                        u.form = ActiveForm::Epoch(t);
                    }
                    self.active = Some(u);
                }
                if let Some((group, launch)) = stop {
                    let ticket = self.issue();
                    self.emit(Output::Stop(Stop { ticket, group, launch }));
                }
            }
            (Stage::Switching, false, EngineReport::Fault(failure))
            | (Stage::Trial, _, EngineReport::Fault(failure)) => {
                self.roll_back(failure, Some(target), now_ns);
            }
            _ => {}
        }
        proof { self.lemma_wf_implies_spec_inv(); }
    }

    fn previous_report(&mut self, node: usize, report: EngineReport)
        requires
            old(self).wf(),
            old(self).active.is_some(),
            node < old(self).active.unwrap().nodes@.len(),
        ensures
            final(self).wf(),
            spec_updater_same_or_settled(old(self).spec_view(), final(self).spec_view()),
    {
        let (stage, back) = match &self.active {
            Some(u) => (u.stage, u.back),
            None => {
                proof { self.lemma_wf_implies_spec_inv(); }
                return;
            }
        };
        let draining = match &self.active {
            Some(u) => match &u.form {
                ActiveForm::Epoch(t) => t.draining,
                ActiveForm::Generation | ActiveForm::Recovery(_) => false,
            },
            None => false,
        };
        // On trial the previous epoch drains once a part share became whole.
        let drains = stage_eq(stage, Stage::Switching) || (stage_eq(stage, Stage::Trial) && draining);
        match (stage, back, report) {
            (_, back, EngineReport::Drained { epoch }) if drains => {
                let mut should_promote = false;
                if let Some(mut u) = self.active.take() {
                    if u.nodes[node].epoch == epoch {
                        if let ActiveForm::Epoch(mut t) = u.form {
                            let ghost nlen = u.nodes@.len();
                            let _ = idx_set_insert(&mut t.drained, node, Ghost(nlen));
                            should_promote = back && !idx_set_contains(&t.relaunch_due, node);
                            u.form = ActiveForm::Epoch(t);
                        }
                    }
                    self.active = Some(u);
                }
                if should_promote {
                    self.promote_previous(node);
                }
            }
            (Stage::Switching, true, EngineReport::Serving { .. }) => {
                self.previous_serves(node);
            }
            (Stage::Switching | Stage::Trial, false, EngineReport::Shrunk { host }) => {
                let mut growing: Vec<Node> = Vec::new();
                if let Some(u) = &self.active {
                    if let ActiveForm::Epoch(t) = &u.form {
                        let mut i: usize = 0;
                        while i < t.targets.len()
                            invariant
                                0 <= i <= t.targets@.len(),
                            decreases t.targets@.len() - i,
                        {
                            if grows_across(&t.targets[i], t.targets.as_slice(), u.nodes.as_slice()) {
                                growing.push(clone_node(&t.targets[i]));
                            }
                            i = i + 1;
                        }
                    }
                }
                let mut hvec: Vec<String> = Vec::new();
                hvec.push(host);
                self.emit_grow_on(hvec.as_slice(), growing.as_slice());
            }
            _ => {}
        }
        proof { self.lemma_wf_implies_spec_inv(); }
    }

    fn previous_serves(&mut self, node: usize)
        requires
            old(self).wf(),
            old(self).active.is_some(),
            node < old(self).active.unwrap().nodes@.len(),
        ensures
            final(self).wf(),
            final(self).active.is_some(),
            final(self).active.unwrap().number == old(self).active.unwrap().number,
            final(self).active.unwrap().stage == old(self).active.unwrap().stage,
            final(self).active.unwrap().back == old(self).active.unwrap().back,
            final(self).active.unwrap().nodes@.len() == old(self).active.unwrap().nodes@.len(),
            match (&old(self).active.unwrap().form, &final(self).active.unwrap().form) {
                (ActiveForm::Generation, ActiveForm::Generation) => true,
                (ActiveForm::Recovery(r1), ActiveForm::Recovery(r2)) => r2.epoch == r1.epoch,
                (ActiveForm::Epoch(t1), ActiveForm::Epoch(t2)) => t2.plan.epoch == t1.plan.epoch,
                _ => false,
            },
            final(self).continuation == old(self).continuation,
            final(self).ended == old(self).ended,
            final(self).records == old(self).records,
            final(self).trial_observing == old(self).trial_observing,
    {
        let mut serve_epoch: Option<u64> = None;
        if let Some(mut u) = self.active.take() {
            let epoch = u.nodes[node].epoch;
            let mut first = true;
            let mut i: usize = 0;
            while i < u.acknowledged.len()
                invariant
                    0 <= i <= u.acknowledged@.len(),
                    idx_set_wf(u.acknowledged@, u.nodes@.len()),
                decreases u.acknowledged@.len() - i,
            {
                let ack = u.acknowledged[i];
                if u.nodes[ack].epoch == epoch {
                    first = false;
                    break;
                }
                i = i + 1;
            }
            let ghost nlen = u.nodes@.len();
            let _ = idx_set_insert(&mut u.acknowledged, node, Ghost(nlen));
            let is_epoch = match &u.form {
                ActiveForm::Epoch(_) => true,
                ActiveForm::Generation | ActiveForm::Recovery(_) => false,
            };
            if first && is_epoch {
                serve_epoch = Some(epoch);
            }
            self.active = Some(u);
        }
        if let Some(epoch) = serve_epoch {
            // The previous epoch serving again takes every new request of its replicas.
            self.emit(Output::Route { epoch, share: WHOLE });
        }
    }

    fn promote_previous(&mut self, node_idx: usize)
        requires
            old(self).wf(),
            old(self).active.is_some(),
            node_idx < old(self).active.unwrap().nodes@.len(),
        ensures
            final(self).wf(),
            final(self).spec_view() == old(self).spec_view(),
    {
        let cmd = match &self.active {
            Some(u) => match &u.form {
                ActiveForm::Epoch(t) => {
                    let node = &u.nodes[node_idx];
                    Some((
                        clone_string(&node.host),
                        node.launch,
                        EngineCommand::Promote {
                            recompute: t.plan.recompute,
                            grow: drains_across(node, t.targets.as_slice(), t.plan.target_layouts.as_slice()),
                        },
                    ))
                }
                ActiveForm::Generation | ActiveForm::Recovery(_) => None,
            },
            None => None,
        };
        if let Some((host, launch, command)) = cmd {
            self.emit(Output::Command(Command {
                host,
                launch,
                command,
            }));
        }
    }

    fn handle_exit(&mut self, host: &str, launch: u64, status: &str, reason: &str, now_ns: u64)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            spec_updater_same_or_settled(old(self).spec_view(), final(self).spec_view()),
    {
        let lookup = match &self.active {
            Some(u) => Self::node_of(u, host, launch),
            None => None,
        };
        let (index, is_target) = match lookup {
            Some(pair) => pair,
            None => {
                proof { self.lemma_wf_implies_spec_inv(); }
                return;
            }
        };
        let failure = Failure::new(
            FailureKind::ProcessExit,
            fmt_process_exit(launch, host, status, reason),
        );
        let (stage, back, is_gen) = match &self.active {
            Some(u) => (
                u.stage,
                u.back,
                match &u.form {
                    ActiveForm::Generation | ActiveForm::Recovery(_) => true,
                    ActiveForm::Epoch(_) => false,
                },
            ),
            None => {
                proof { self.lemma_wf_implies_spec_inv(); }
                return;
            }
        };
        let swaps = match &self.active {
            Some(u) => u.program.is_some(),
            None => false,
        };
        if is_gen && swaps {
            // The engine's replica restarts with the serving program; the others that took the
            // target's are restored. While the first replica builds, the update is abandoned and
            // that replica restored once it answers.
            let switching = match &self.active {
                Some(u) => u.switch_began_ns.is_some(),
                None => false,
            };
            match (stage, back) {
                (Stage::Preparing, _) => self.abandon(failure, now_ns),
                (Stage::Switching, false) if switching => {
                    let rest = match &self.continuation {
                        Some(Continuation::Programs { pending }) => clone_pending(pending.as_slice()),
                        _ => Vec::new(),
                    };
                    self.program_roll_back(failure, rest, now_ns);
                }
                _ => {}
            }
            proof { self.lemma_wf_implies_spec_inv(); }
            return;
        }
        if is_gen {
            match stage {
                Stage::Preparing => self.abandon(failure, now_ns),
                // A node that exits while a rollback is already underway will never send
                // `RolledBack`; count it as acknowledged so rollback settles once every
                // surviving node rolls back instead of hanging indefinitely.
                Stage::Switching if back => {
                    if let Some(mut u) = self.active.take() {
                        let ghost nlen = u.nodes@.len();
                        let _ = idx_set_insert(&mut u.acknowledged, index, Ghost(nlen));
                        self.active = Some(u);
                    }
                }
                Stage::Switching | Stage::Trial => self.roll_back(failure, Some(index), now_ns),
                _ => {}
            }
            proof { self.lemma_wf_implies_spec_inv(); }
            return;
        }
        if is_target {
            if let Some(mut u) = self.active.take() {
                if let ActiveForm::Epoch(mut t) = u.form {
                    let ghost tlen = t.targets@.len();
                    let _ = idx_set_insert(&mut t.target_left, index, Ghost(tlen));
                    // Its node reaped it: the target is proven ended.
                    t.targets_exited.push(launch);
                    u.form = ActiveForm::Epoch(t);
                }
                self.active = Some(u);
            }
            // Whether the plan starts a target lost once the switch began again in its place.
            let relaunches = match &self.active {
                Some(u) => match &u.form {
                    ActiveForm::Epoch(t) => t.plan.relaunch,
                    ActiveForm::Generation | ActiveForm::Recovery(_) => false,
                },
                None => false,
            };
            match (stage, back) {
                (Stage::Preparing, _) => self.abandon(failure, now_ns),
                // Lost once the switch began, on the way to the trial or on it: a plan that
                // relaunches starts it again in its place and the update goes on, the
                // deployment's controllers reading the loss; any other rolls the update back at
                // once, so the previous epoch serves again without waiting for any start.
                (Stage::Trial, _) | (Stage::Switching, false) => {
                    if relaunches {
                        self.relaunch_target(index, launch);
                    } else {
                        self.roll_back(failure, Some(index), now_ns);
                    }
                }
                _ => {}
            }
            proof { self.lemma_wf_implies_spec_inv(); }
            return;
        }

        let mut prev_stopped = false;
        let mut relaunch: Option<(String, u64)> = None;
        if let Some(mut u) = self.active.take() {
            if let ActiveForm::Epoch(mut t) = u.form {
                let ghost nlen = u.nodes@.len();
                let _ = idx_set_insert(&mut t.previous_exited, index, Ghost(nlen));
                match (u.stage, u.back) {
                    // An engine that exited serves no request: it counts as drained.
                    (Stage::Switching, false) | (Stage::Trial, false) => {
                        let _ = idx_set_insert(&mut t.drained, index, Ghost(nlen));
                    }
                    (Stage::Switching, true) => {
                        let _ = idx_set_remove(&mut t.drained, index, Ghost(nlen));
                        if !idx_set_contains(&u.acknowledged, index)
                            && idx_set_insert(&mut t.relaunch_due, index, Ghost(nlen))
                        {
                            relaunch = Some((clone_string(&u.nodes[index].host), u.nodes[index].head));
                        }
                    }
                    _ => {}
                }
                prev_stopped = t.previous_stopped;
                u.form = ActiveForm::Epoch(t);
            }
            self.active = Some(u);
        }
        if let Some((relaunch_host, head)) = relaunch {
            // The previous epoch's engine exited during the rollback: it starts again.
            let ticket = self.issue();
            self.emit(Output::Relaunch(Relaunch {
                ticket,
                host: relaunch_host,
                launch,
                head,
            }));
        }

        if stage_eq(stage, Stage::Preparing) {
            self.abandon(failure, now_ns);
        } else if stage_eq(stage, Stage::Trial) && prev_stopped {
            self.keep_weights(index);
        }
        proof { self.lemma_wf_implies_spec_inv(); }
    }

    /// The previous epoch's engine `node_idx`, stopped for the trial, was proven ended: once
    /// every engine of its epoch on its host is, the host keeps the epoch's weights and releases
    /// the rest of its exclusive storage there.
    fn keep_weights(&mut self, node_idx: usize)
        requires
            old(self).wf(),
            old(self).active.is_some(),
            node_idx < old(self).active.unwrap().nodes@.len(),
        ensures
            final(self).wf(),
            spec_updater_same_or_settled(old(self).spec_view(), final(self).spec_view()),
    {
        let mut emit_keep: Option<(String, u64, bool)> = None;
        if let Some(mut u) = self.active.take() {
            if stage_eq(u.stage, Stage::Trial) {
                let serving = u.nodes[node_idx].epoch;
                let host = clone_string(&u.nodes[node_idx].host);
                let bystanders = Self::bystanders_of(&u, serving);
                let mut shared = false;
                let mut bi: usize = 0;
                while bi < bystanders.len()
                    invariant
                        0 <= bi <= bystanders@.len(),
                    decreases bystanders@.len() - bi,
                {
                    if str_eq(bystanders[bi].host.as_str(), host.as_str()) {
                        shared = true;
                        break;
                    }
                    bi = bi + 1;
                }
                if let ActiveForm::Epoch(mut t) = u.form {
                    if t.previous_stopped {
                        let ghost nlen = u.nodes@.len();
                        let _ = idx_set_insert(&mut t.previous_exited, node_idx, Ghost(nlen));
                        // The storage of the epoch on the host is released only once none of
                        // its engines there runs.
                        let mut all = true;
                        let mut ni: usize = 0;
                        while ni < u.nodes.len()
                            invariant
                                0 <= ni <= u.nodes@.len(),
                            decreases u.nodes@.len() - ni,
                        {
                            if u.nodes[ni].epoch == serving
                                && str_eq(u.nodes[ni].host.as_str(), host.as_str())
                                && !idx_set_contains(&t.previous_exited, ni)
                            {
                                all = false;
                            }
                            ni = ni + 1;
                        }
                        let mut asked = false;
                        let mut wi: usize = 0;
                        while wi < t.weights_kept.len()
                            invariant
                                0 <= wi <= t.weights_kept@.len(),
                                idx_set_wf(t.weights_kept@, u.nodes@.len()),
                            decreases t.weights_kept@.len() - wi,
                        {
                            let kept_idx = t.weights_kept[wi];
                            if str_eq(u.nodes[kept_idx].host.as_str(), host.as_str()) {
                                asked = true;
                                break;
                            }
                            wi = wi + 1;
                        }
                        if all && !asked {
                            let _ = idx_set_insert(&mut t.weights_kept, node_idx, Ghost(nlen));
                            if shared {
                                t.kept = KeepPrevious::Parked;
                                t.host_refused.push(fmt_shared_host(host.as_str(), serving));
                            } else {
                                let to_host = keep_previous_eq(t.plan.keeps, KeepPrevious::Host);
                                emit_keep = Some((host, serving, to_host));
                            }
                        }
                    }
                    u.form = ActiveForm::Epoch(t);
                }
            }
            self.active = Some(u);
        }
        if let Some((host, epoch, to_host)) = emit_keep {
            let ticket = self.issue();
            self.emit(Output::KeepWeights(KeepWeights {
                ticket,
                host,
                epoch,
                to_host,
            }));
        }
        proof { self.lemma_wf_implies_spec_inv(); }
    }

    fn handle_room_made(
        &mut self,
        update_num: u64,
        host: String,
        launch: u64,
        id: u64,
        made: Result<(), String>,
        now_ns: u64,
    )
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            spec_updater_room_made(old(self).spec_view(), final(self).spec_view()),
    {
        let valid = match &self.active {
            Some(u) => {
                u.number == update_num
                    && stage_eq(u.stage, Stage::Preparing)
                    && match Self::node_of(u, host.as_str(), launch) {
                        Some((_, true)) => true,
                        _ => false,
                    }
            }
            None => false,
        };
        if !valid {
            proof { self.lemma_wf_implies_spec_inv(); }
            return;
        }
        let (is_err, refused) = match made {
            Ok(()) => (false, String::new()),
            Err(r) => (true, r),
        };
        self.emit(Output::Command(Command {
            host: clone_string(&host),
            launch,
            command: EngineCommand::Room {
                id,
                refused: clone_string(&refused),
            },
        }));
        if is_err {
            let reason = fmt_room_refused(host.as_str(), refused.as_str());
            self.abandon(Failure::new(FailureKind::PrepareFailed, reason), now_ns);
        }
        self.finish_if_ended(now_ns);
        proof { self.lemma_wf_implies_spec_inv(); }
    }

    /// Engine `launch` on `host` asks with ask `id` for room in the quotas of `devices`, while no
    /// update other than a recovery is in flight. A recovery still starting its replicas asks
    /// the leader for the room ([`Output::AskRoom`]): its engines start beside no serving epoch,
    /// so the room is the leader's to make from the storage of the closed epochs it retained
    /// (`Updater.tla` `RecoveryRoom`). Every other ask is refused.
    fn recovery_room_wanted(&mut self, host: &String, launch: u64, id: u64, devices: &Vec<([u8; 16], u64)>)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            final(self).spec_view() == old(self).spec_view(),
    {
        let starting = match &self.active {
            Some(u) => match &u.form {
                ActiveForm::Recovery(_) if stage_eq(u.stage, Stage::Preparing) => Some(u.number),
                _ => None,
            },
            None => None,
        };
        match starting {
            Some(update) => {
                let mut asked: Vec<([u8; 16], u64)> = Vec::new();
                let mut i: usize = 0;
                while i < devices.len()
                    invariant
                        0 <= i <= devices@.len(),
                    decreases devices@.len() - i,
                {
                    asked.push(devices[i]);
                    i = i + 1;
                }
                let ticket = self.issue();
                self.emit(Output::AskRoom(Room {
                    ticket,
                    update,
                    host: clone_string(host),
                    launch,
                    id,
                    devices: asked,
                }));
            }
            None => {
                self.emit(Output::Command(Command {
                    host: clone_string(host),
                    launch,
                    command: EngineCommand::Room {
                        id,
                        refused: "no update starts or prepares this engine".to_owned(),
                    },
                }));
            }
        }
        proof { self.lemma_wf_implies_spec_inv(); }
    }

    /// The room a recovery asked for engine `launch` on `host` with ask `id` was made, or not
    /// (`made`): the engine is answered while the recovery still starts its replicas. A room not
    /// made fails that engine's start alone, which its replica's restart reports
    /// (`Updater.tla` `RoomMade`).
    fn recovery_room_made(&mut self, update: u64, host: String, launch: u64, id: u64, made: Result<(), String>)
        requires
            old(self).wf(),
            old(self).spec_recovering(),
        ensures
            final(self).wf(),
            final(self).spec_view() == old(self).spec_view(),
    {
        let starting = match &self.active {
            Some(u) => u.number == update && stage_eq(u.stage, Stage::Preparing),
            None => false,
        };
        if starting {
            let refused = match made {
                Ok(()) => String::new(),
                Err(reason) => reason,
            };
            self.emit(Output::Command(Command {
                host,
                launch,
                command: EngineCommand::Room { id, refused },
            }));
        }
        proof { self.lemma_wf_implies_spec_inv(); }
    }

    /// A target engine of an epoch update whose plan relaunches lost targets
    /// ([`EpochPlan::relaunch`]), lost once the switch began (`Updater.tla` `RelaunchTarget`): it
    /// is started again at the target epoch in its place, a [`Relaunch`] whose end is an input,
    /// and the loss is a notice the deployment's controllers read ([`Output::TargetLost`]). A
    /// target already being started again is left as it is.
    fn relaunch_target(&mut self, index: usize, launch: u64)
        requires
            old(self).wf(),
            old(self).active.is_some(),
        ensures
            final(self).wf(),
            final(self).spec_view() == old(self).spec_view(),
    {
        let mut asked: Option<(u64, u64, String, u64)> = None;
        if let Some(mut u) = self.active.take() {
            if let ActiveForm::Epoch(mut t) = u.form {
                if index < t.targets.len() && !u64_vec_contains(&t.relaunching, launch) {
                    t.relaunching.push(launch);
                    if !u64_vec_contains(&t.lost, launch) {
                        t.lost.push(launch);
                    }
                    asked = Some((u.number, t.plan.epoch, clone_string(&t.targets[index].host), t.targets[index].head));
                }
                u.form = ActiveForm::Epoch(t);
            }
            self.active = Some(u);
        }
        if let Some((update, epoch, host, head)) = asked {
            let ticket = self.issue();
            self.emit(Output::Relaunch(Relaunch {
                ticket,
                host,
                launch,
                head,
            }));
            self.emit(Output::TargetLost { update, launch, epoch });
        }
    }

    /// The end of the start of target `index` lost on trial, whose engine was of launch
    /// `previous` (`Updater.tla` `TargetRelaunched`). One that started serves at its launch in
    /// its place: on the way back it is stopped with the other targets. One that did not start
    /// takes the trial back.
    fn target_relaunched(&mut self, index: usize, previous: u64, started: Result<u64, String>, now_ns: u64)
        requires
            old(self).wf(),
            old(self).active.is_some(),
            old(self).active.unwrap().stage == Stage::Trial
                || old(self).active.unwrap().stage == Stage::Switching,
        ensures
            final(self).wf(),
            spec_updater_relaunched(old(self).spec_view(), final(self).spec_view()),
    {
        let mut adopt: Option<(String, String, u32, u64)> = None;
        let mut unstarted: Option<String> = None;
        let back = match &self.active {
            Some(u) => u.back,
            None => false,
        };
        if let Some(mut u) = self.active.take() {
            if let ActiveForm::Epoch(mut t) = u.form {
                t.relaunching = u64_vec_without(t.relaunching.as_slice(), previous);
                if index < t.targets.len() {
                    match started {
                        Ok(launch) => {
                            // The target takes the launch it started at, and every engine of its
                            // world names it as the world's first rank.
                            let mut replaced: Vec<Node> = Vec::new();
                            let mut j: usize = 0;
                            while j < t.targets.len()
                                invariant
                                    0 <= j <= t.targets@.len(),
                                    replaced@.len() == j,
                                decreases t.targets@.len() - j,
                            {
                                let mut node = clone_node(&t.targets[j]);
                                if j == index {
                                    node.launch = launch;
                                }
                                if node.head == previous {
                                    node.head = launch;
                                }
                                replaced.push(node);
                                j = j + 1;
                            }
                            t.targets = replaced;
                            t.lost = u64_vec_without(t.lost.as_slice(), previous);
                            if !u.back {
                                let ghost tlen = t.targets@.len();
                                let _ = idx_set_remove(&mut t.target_left, index, Ghost(tlen));
                            }
                            adopt = Some((
                                clone_string(&t.targets[index].host),
                                clone_string(&u.group),
                                t.targets[index].rank,
                                launch,
                            ));
                        }
                        Err(reason) => {
                            unstarted = Some(fmt_target_unstarted(previous, reason.as_str()));
                        }
                    }
                }
                u.form = ActiveForm::Epoch(t);
            }
            self.active = Some(u);
        }
        proof { self.lemma_wf_implies_spec_inv(); }
        if let Some((host, group, rank, launch)) = adopt {
            self.emit(Output::Adopt {
                host,
                group,
                rank,
                launch,
                epoch: None,
            });
        }
        match unstarted {
            Some(reason) if !back => {
                self.roll_back(Failure::new(FailureKind::ProcessExit, reason), None, now_ns);
            }
            _ => self.progress(now_ns),
        }
        self.finish_if_ended(now_ns);
        proof { self.lemma_wf_implies_spec_inv(); }
    }

    /// The end of a start the updater asked for of the engine of launch `previous`: a target lost
    /// once the switch began ([`Self::target_relaunched`]), or the previous epoch's engine a
    /// rollback asked to start again, which serves again at launch `launch`, or did not start
    /// again for the reason stated: its replica is then reported as unserved, and the rollback
    /// goes on without it.
    fn handle_relaunched(&mut self, previous: u64, started: Result<u64, String>, now_ns: u64)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            spec_updater_relaunched(old(self).spec_view(), final(self).spec_view()),
    {
        // The start of a target lost on trial, in flight.
        let target = match &self.active {
            Some(u) => match &u.form {
                ActiveForm::Epoch(t) if u64_vec_contains(&t.relaunching, previous)
                    && (stage_eq(u.stage, Stage::Trial) || stage_eq(u.stage, Stage::Switching)) => {
                    let mut found: Option<usize> = None;
                    let mut j: usize = 0;
                    while j < t.targets.len()
                        invariant
                            0 <= j <= t.targets@.len(),
                        decreases t.targets@.len() - j,
                    {
                        if t.targets[j].launch == previous {
                            found = Some(j);
                            break;
                        }
                        j = j + 1;
                    }
                    found
                }
                _ => None,
            },
            None => None,
        };
        if let Some(index) = target {
            self.target_relaunched(index, previous, started, now_ns);
            return;
        }
        let mut adopt: Option<(usize, String, String, u32, u64)> = None;
        let mut failed = false;
        if let Some(mut u) = self.active.take() {
            if stage_eq(u.stage, Stage::Switching) && u.back {
                let mut found: Option<usize> = None;
                let mut i: usize = 0;
                while i < u.nodes.len()
                    invariant
                        0 <= i <= u.nodes@.len(),
                        match found { Some(k) => k < u.nodes@.len(), None => true },
                    decreases u.nodes@.len() - i,
                {
                    if u.nodes[i].launch == previous {
                        found = Some(i);
                        break;
                    }
                    i = i + 1;
                }
                if let Some(idx) = found {
                    match started {
                        Ok(launch) => {
                            let mut n = clone_node(&u.nodes[idx]);
                            n.launch = launch;
                            u.nodes.set(idx, n);
                            let mut j: usize = 0;
                            while j < u.nodes.len()
                                invariant
                                    0 <= j <= u.nodes@.len(),
                                    u.nodes@.len() == old(self).active.unwrap().nodes@.len(),
                                decreases u.nodes@.len() - j,
                            {
                                if u.nodes[j].head == previous {
                                    let mut other = clone_node(&u.nodes[j]);
                                    other.head = launch;
                                    u.nodes.set(j, other);
                                }
                                j = j + 1;
                            }
                            if let ActiveForm::Epoch(mut t) = u.form {
                                let ghost nlen = u.nodes@.len();
                                let _ = idx_set_remove(&mut t.relaunch_due, idx, Ghost(nlen));
                                u.form = ActiveForm::Epoch(t);
                            }
                            adopt = Some((
                                idx,
                                clone_string(&u.nodes[idx].host),
                                clone_string(&u.group),
                                u.nodes[idx].rank,
                                launch,
                            ));
                        }
                        Err(reason) => {
                            // The engine did not start: nothing serves its replica, and the
                            // rollback goes on without it.
                            if let ActiveForm::Epoch(mut t) = u.form {
                                let ghost nlen = u.nodes@.len();
                                let _ = idx_set_remove(&mut t.relaunch_due, idx, Ghost(nlen));
                                u.form = ActiveForm::Epoch(t);
                            }
                            let ghost nlen = u.nodes@.len();
                            let _ = idx_set_insert(&mut u.acknowledged, idx, Ghost(nlen));
                            u.unserved.push((previous, reason));
                            failed = true;
                        }
                    }
                }
            }
            self.active = Some(u);
        }
        if let Some((idx, host, group, rank, launch)) = adopt {
            self.emit(Output::Adopt {
                host,
                group,
                rank,
                launch,
                epoch: None,
            });
            self.previous_serves(idx);
            self.progress(now_ns);
            self.finish_if_ended(now_ns);
        } else if failed {
            self.progress(now_ns);
            self.finish_if_ended(now_ns);
        }
        proof { self.lemma_wf_implies_spec_inv(); }
    }

    /// The step options of the epoch update in flight change (`Updater.tla` `SteerUpdate`) while
    /// it has not ended or turned back: what the previous epoch keeps, how migrated requests
    /// continue, the drain's deadline, and the share of new requests its targets take, which
    /// changes until the previous epoch drains. A share that changes while a target serves is
    /// routed at once; a whole share drains the previous epoch. Any other update is left as it
    /// is.
    fn steer(&mut self, keeps: KeepPrevious, recompute: bool, drain_ms: u64, share: u32, now_ns: u64)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            spec_updater_same_or_settled(old(self).spec_view(), final(self).spec_view()),
            old(self).spec_recovering() ==> final(self).spec_view() == old(self).spec_view(),
    {
        let mut route: Option<(u64, u32)> = None;
        let mut steered = false;
        if let Some(mut u) = self.active.take() {
            if !u.back && !u.stage.ended() {
                if let ActiveForm::Epoch(mut t) = u.form {
                    // Once the previous epoch drains, every new request is the targets'.
                    let share = if t.draining { t.plan.share } else { share };
                    if share != t.plan.share && t.serving.len() > 0 {
                        route = Some((t.plan.epoch, share));
                    }
                    t.plan.keeps = keeps;
                    t.plan.recompute = recompute;
                    t.plan.drain_ms = drain_ms;
                    t.plan.share = share;
                    steered = true;
                    u.form = ActiveForm::Epoch(t);
                }
            }
            self.active = Some(u);
        }
        proof {
            self.lemma_wf_implies_spec_inv();
            lemma_same_or_settled_refl(self.spec_view());
        }
        if let Some((epoch, share)) = route {
            self.emit(Output::Route { epoch, share });
        }
        if steered {
            self.progress(now_ns);
            self.finish_if_ended(now_ns);
        }
        proof { self.lemma_wf_implies_spec_inv(); }
    }

    fn handle_commit(&mut self, now_ns: u64)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            !old(self).spec_recovering() ==> spec_updater_commit(old(self).spec_view(), final(self).spec_view()),
            old(self).spec_recovering() ==> final(self).spec_view() == old(self).spec_view(),
    {
        // A recovery commits once its replicas started, which no operator's decision changes.
        if self.recovering() {
            return;
        }
        let mut do_commit = false;
        if let Some(mut u) = self.active.take() {
            match (u.stage, u.back) {
                (Stage::Preparing, _) | (Stage::Switching, false) => {
                    u.commit_asked = true;
                }
                (Stage::Trial, _) => {
                    do_commit = true;
                }
                _ => {}
            }
            self.active = Some(u);
        }
        if do_commit {
            self.commit_trial(now_ns);
            self.finish_if_ended(now_ns);
        }
        proof { self.lemma_wf_implies_spec_inv(); }
    }

    fn handle_rollback(&mut self, failure: Failure, now_ns: u64)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            !old(self).spec_recovering() ==> spec_updater_rollback(old(self).spec_view(), final(self).spec_view()),
            old(self).spec_recovering() ==> final(self).spec_view() == old(self).spec_view(),
    {
        // A recovery has nothing to go back to: its replicas served nothing before it.
        if self.recovering() {
            return;
        }
        let (stage, back) = match &self.active {
            Some(u) => (u.stage, u.back),
            None => {
                proof { self.lemma_wf_implies_spec_inv(); }
                return;
            }
        };
        match (stage, back) {
            (Stage::Preparing, _) => {
                self.abandon(failure, now_ns);
                self.finish_if_ended(now_ns);
            }
            (Stage::Switching, false) => {
                if let Some(mut u) = self.active.take() {
                    if u.rollback_asked.is_none() {
                        u.rollback_asked = Some(failure);
                    }
                    self.active = Some(u);
                }
                self.finish_if_ended(now_ns);
                proof {
                    assert(self.spec_view().active == Some(SpecActiveUpdate {
                        rollback_asked: true,
                        ..old(self).spec_view().active.unwrap()
                    }));
                }
            }
            (Stage::Trial, _) => {
                self.roll_back(failure, None, now_ns);
                self.finish_if_ended(now_ns);
            }
            _ => {}
        }
        proof { self.lemma_wf_implies_spec_inv(); }
    }

    fn abandon(&mut self, failure: Failure, now_ns: u64)
        requires
            old(self).wf(),
            !old(self).spec_recovering(),
            old(self).active.is_some(),
            !old(self).active.unwrap().back,
            old(self).active.unwrap().stage == Stage::Preparing,
        ensures
            final(self).wf(),
            spec_updater_abandon(old(self).spec_view(), final(self).spec_view()),
    {
        let is_gen = match &self.active {
            Some(u) => match &u.form {
                ActiveForm::Generation | ActiveForm::Recovery(_) => true,
                ActiveForm::Epoch(_) => false,
            },
            None => {
                proof { self.lemma_wf_implies_spec_inv(); }
                return;
            }
        };
        if let Some(mut u) = self.active.take() {
            u.failure = Some(clone_failure(&failure));
            self.active = Some(u);
        }
        if is_gen {
            // A program update sent its engines no command: there is nothing to discard on them.
            let nodes = match &self.active {
                Some(u) => if u.program.is_some() {
                    Vec::new()
                } else {
                    clone_nodes(u.nodes.as_slice())
                },
                None => Vec::new(),
            };
            let update = match &self.active {
                Some(u) => u.number,
                None => 0,
            };
            let mut i: usize = 0;
            while i < nodes.len()
                invariant
                    0 <= i <= nodes@.len(),
                    self.queue_wf(),
                    self.records == old(self).records,
                    self.continuation == old(self).continuation,
                    self.trial_observing == old(self).trial_observing,
                    self.unavailable == old(self).unavailable,
                    self.retire == old(self).retire,
                    self.ended == old(self).ended,
                    self.active.is_some(),
                    self.active.unwrap().number == old(self).active.unwrap().number,
                    self.active.unwrap().stage == Stage::Preparing,
                    !self.active.unwrap().back,
                    self.active.unwrap().nodes == old(self).active.unwrap().nodes,
                    self.active.unwrap().acknowledged == old(self).active.unwrap().acknowledged,
                    self.active.unwrap().form == old(self).active.unwrap().form,
                    self.active.unwrap().program == old(self).active.unwrap().program,
                decreases nodes@.len() - i,
            {
                self.emit(Output::Command(Command {
                    host: clone_string(&nodes[i].host),
                    launch: nodes[i].launch,
                    command: EngineCommand::Rollback {
                        reason: clone_string(&failure.reason),
                        update,
                    },
                }));
                i = i + 1;
            }
            self.set_stage_and_emit(Stage::Abandoned);
            self.finish_if_ended(now_ns);
            proof { self.lemma_wf_implies_spec_inv(); }
            return;
        }

        let (epoch, generation, build, group, target_launches) = match &self.active {
            Some(u) => match &u.form {
                ActiveForm::Epoch(t) => {
                    let mut tls: Vec<u64> = Vec::new();
                    let mut ti: usize = 0;
                    while ti < t.targets.len()
                        invariant
                            0 <= ti <= t.targets@.len(),
                        decreases t.targets@.len() - ti,
                    {
                        tls.push(t.targets[ti].launch);
                        ti = ti + 1;
                    }
                    (
                        t.plan.epoch,
                        t.generation,
                        clone_opt_string(&t.build),
                        clone_string(&u.group),
                        tls,
                    )
                }
                ActiveForm::Generation | ActiveForm::Recovery(_) => {
                    proof { self.lemma_wf_implies_spec_inv(); }
                    return;
                }
            },
            None => {
                proof { self.lemma_wf_implies_spec_inv(); }
                return;
            }
        };
        if let Some(ridx) = records_find(&self.records, epoch) {
            let mut rec = clone_epoch_record(&self.records[ridx].1);
            rec.status = EpochStatus::Released;
            records_insert(&mut self.records, epoch, rec);
        }
        self.emit(Output::EpochRecorded {
            epoch,
            status: EpochStatus::Released,
            generation,
            build,
        });
        let mut li: usize = 0;
        while li < target_launches.len()
            invariant
                0 <= li <= target_launches@.len(),
                self.queue_wf(),
                records_wf(self.records@),
                records_dom(self.records@).contains(epoch),
                unavail_wf(self.unavailable@),
                self.continuation == old(self).continuation,
                self.trial_observing == old(self).trial_observing,
                self.ended == old(self).ended,
                self.active.is_some(),
                self.active.unwrap().number == old(self).active.unwrap().number,
                self.active.unwrap().stage == Stage::Preparing,
                !self.active.unwrap().back,
                self.active.unwrap().nodes == old(self).active.unwrap().nodes,
                self.active.unwrap().acknowledged == old(self).active.unwrap().acknowledged,
                self.active.unwrap().form == old(self).active.unwrap().form,
            decreases target_launches@.len() - li,
        {
            let ticket = self.issue();
            self.emit(Output::Stop(Stop {
                ticket,
                group: clone_string(&group),
                launch: target_launches[li],
            }));
            li = li + 1;
        }
        self.set_stage_and_emit(Stage::Abandoned);
        // The target epoch's storage is reclaimed once its targets are proven ended. With an
        // effect in flight, its end comes first, and the abandon's claims start then.
        if self.continuation.is_none() {
            self.abandon_claims(now_ns);
        }
        proof { self.lemma_wf_implies_spec_inv(); }
    }

    fn roll_back(&mut self, failure: Failure, failed: Option<usize>, now_ns: u64)
        requires
            old(self).wf(),
            match &old(self).active {
                Some(u) => u.stage == Stage::Switching || u.stage == Stage::Trial,
                None => true,
            },
            match (&old(self).active, failed) {
                (Some(u), Some(idx)) => match &u.form {
                    ActiveForm::Generation => idx < u.nodes@.len(),
                    ActiveForm::Recovery(_) => idx < u.nodes@.len(),
                    ActiveForm::Epoch(t) => idx < t.targets@.len(),
                },
                _ => true,
            },
        ensures
            final(self).wf(),
            spec_updater_same_or_settled(old(self).spec_view(), final(self).spec_view()),
            match &old(self).active {
                Some(u) if !(u.stage == Stage::Switching && u.back) => {
                    ||| (final(self).active.is_some()
                        && final(self).active.unwrap().number == u.number
                        && match (&u.form, &final(self).active.unwrap().form) {
                            (ActiveForm::Generation, ActiveForm::Generation) => true,
                            (ActiveForm::Recovery(r1), ActiveForm::Recovery(r2)) => r2.epoch == r1.epoch,
                            (ActiveForm::Epoch(t1), ActiveForm::Epoch(t2)) => t2.plan.epoch == t1.plan.epoch,
                            _ => false,
                        }
                        && final(self).active.unwrap().back
                        && final(self).ended@ == old(self).ended@)
                    ||| (final(self).active.is_none()
                        && !final(self).trial_observing
                        && final(self).continuation.is_none()
                        && final(self).ended@ == spec_ended_append(old(self).ended@, (u.number, Stage::RolledBack)))
                }
                _ => final(self).spec_view() == old(self).spec_view(),
            },
    {
        let already_rolling = match &self.active {
            None => true,
            Some(u) => stage_eq(u.stage, Stage::Switching) && u.back,
        };
        if already_rolling {
            proof { self.lemma_wf_implies_spec_inv(); }
            return;
        }
        // A program update switching its replicas' programs goes back by restoring them.
        let swapping = match &self.active {
            Some(u) => u.program.is_some()
                && stage_eq(u.stage, Stage::Switching)
                && match &u.form {
                    ActiveForm::Generation | ActiveForm::Recovery(_) => true,
                    ActiveForm::Epoch(_) => false,
                },
            None => false,
        };
        if swapping {
            let rest = match &self.continuation {
                Some(Continuation::Programs { pending }) => clone_pending(pending.as_slice()),
                _ => Vec::new(),
            };
            self.program_roll_back(failure, rest, now_ns);
            return;
        }
        let is_gen = match &self.active {
            Some(u) => match &u.form {
                ActiveForm::Generation | ActiveForm::Recovery(_) => true,
                ActiveForm::Epoch(_) => false,
            },
            None => return,
        };
        if let Some(mut u) = self.active.take() {
            if u.failure.is_none() {
                u.failure = Some(clone_failure(&failure));
            }
            u.back = true;
            self.active = Some(u);
        }
        self.set_stage_and_emit(Stage::Switching);

        if is_gen {
            let nodes = match &self.active {
                Some(u) => clone_nodes(u.nodes.as_slice()),
                None => Vec::new(),
            };
            let update = match &self.active {
                Some(u) => u.number,
                None => 0,
            };
            let mut index: usize = 0;
            while index < nodes.len()
                invariant
                    0 <= index <= nodes@.len(),
                    self.wf(),
                    self.continuation.is_none(),
                    self.active.is_some(),
                    self.active.unwrap().number == old(self).active.unwrap().number,
                    self.active.unwrap().stage == Stage::Switching,
                    self.active.unwrap().back,
                    self.active.unwrap().nodes@.len() == nodes@.len(),
                    match &self.active.unwrap().form { ActiveForm::Generation => true, _ => false },
                    self.ended@ == old(self).ended@,
                decreases nodes@.len() - index,
            {
                let is_failed = match failed {
                    Some(fidx) => fidx == index,
                    None => false,
                };
                if is_failed {
                    if let Some(mut u) = self.active.take() {
                        let ghost nlen = u.nodes@.len();
                        let _ = idx_set_insert(&mut u.acknowledged, index, Ghost(nlen));
                        self.active = Some(u);
                    }
                } else {
                    self.emit(Output::Command(Command {
                        host: clone_string(&nodes[index].host),
                        launch: nodes[index].launch,
                        command: EngineCommand::Rollback {
                            reason: clone_string(&failure.reason),
                            update,
                        },
                    }));
                }
                index = index + 1;
            }
        } else {
            let mut still_serving: Vec<usize> = Vec::new();
            let mut promotes: Vec<(String, u64, EngineCommand)> = Vec::new();
            let mut stop_failed: Option<(String, u64)> = None;
            let mut record_released: Option<(u64, Option<u64>, Option<String>)> = None;
            // The previous epoch's engines that exited (or were stopped for the trial) start
            // again, each by an output of its own whose end reports how it went.
            let mut relaunches: Vec<(String, u64, u64)> = Vec::new();

            if let Some(mut u) = self.active.take() {
                if let ActiveForm::Epoch(mut t) = u.form {
                    let epoch = t.plan.epoch;
                    record_released = Some((epoch, t.generation, clone_opt_string(&t.build)));
                    if let Some(idx) = failed {
                        let ghost tlen = t.targets@.len();
                        if idx_set_insert(&mut t.target_left, idx, Ghost(tlen)) {
                            stop_failed = Some((clone_string(&u.group), t.targets[idx].launch));
                        }
                    }
                    let ghost old_targets = t.targets@;
                    let ghost old_plan = t.plan;
                    let ghost old_parked = t.parked@;
                    let ghost old_serving = t.serving@;
                    let ghost old_target_left = t.target_left@;
                    let ghost old_drained = t.drained@;
                    let ghost old_prev_exited = t.previous_exited@;
                    let ghost old_weights_kept = t.weights_kept@;
                    let mut index: usize = 0;
                    while index < u.nodes.len()
                        invariant
                            0 <= index <= u.nodes@.len(),
                            t.targets@ == old_targets,
                            t.plan == old_plan,
                            t.parked@ == old_parked,
                            t.serving@ == old_serving,
                            t.target_left@ == old_target_left,
                            t.drained@ == old_drained,
                            t.previous_exited@ == old_prev_exited,
                            t.weights_kept@ == old_weights_kept,
                            idx_set_wf(t.relaunch_due@, u.nodes@.len()),
                            forall|k: int| 0 <= k < still_serving@.len() ==> still_serving@[k] < u.nodes@.len(),
                        decreases u.nodes@.len() - index,
                    {
                        if t.previous_stopped || idx_set_contains(&t.previous_exited, index) {
                            let ghost nlen = u.nodes@.len();
                            if idx_set_insert(&mut t.relaunch_due, index, Ghost(nlen)) {
                                let node = &u.nodes[index];
                                relaunches.push((clone_string(&node.host), node.launch, node.head));
                            }
                        } else if !t.draining {
                            still_serving.push(index);
                        } else if idx_set_contains(&t.drained, index) {
                            let node = &u.nodes[index];
                            promotes.push((
                                clone_string(&node.host),
                                node.launch,
                                EngineCommand::Promote {
                                    recompute: t.plan.recompute,
                                    grow: drains_across(node, t.targets.as_slice(), t.plan.target_layouts.as_slice()),
                                },
                            ));
                        }
                        index = index + 1;
                    }
                    u.form = ActiveForm::Epoch(t);
                }
                self.active = Some(u);
            }
            if let Some((epoch, generation, build)) = record_released {
                if let Some(ridx) = records_find(&self.records, epoch) {
                    let mut rec = clone_epoch_record(&self.records[ridx].1);
                    rec.status = EpochStatus::Released;
                    records_insert(&mut self.records, epoch, rec);
                }
                self.emit(Output::EpochRecorded {
                    epoch,
                    status: EpochStatus::Released,
                    generation,
                    build,
                });
            }
            if let Some((group, launch)) = stop_failed {
                let ticket = self.issue();
                self.emit(Output::Stop(Stop { ticket, group, launch }));
            }
            let mut ri: usize = 0;
            while ri < relaunches.len()
                invariant
                    0 <= ri <= relaunches@.len(),
                    self.wf(),
                    self.continuation.is_none(),
                    self.active.is_some(),
                    self.active.unwrap().number == old(self).active.unwrap().number,
                    self.active.unwrap().stage == Stage::Switching,
                    self.active.unwrap().back,
                    self.active.unwrap().nodes@.len() == old(self).active.unwrap().nodes@.len(),
                    match (&old(self).active.unwrap().form, &self.active.unwrap().form) {
                        (ActiveForm::Epoch(t1), ActiveForm::Epoch(t2)) => t2.plan.epoch == t1.plan.epoch,
                        _ => false,
                    },
                    self.ended@ == old(self).ended@,
                decreases relaunches@.len() - ri,
            {
                let ticket = self.issue();
                self.emit(Output::Relaunch(Relaunch {
                    ticket,
                    host: clone_string(&relaunches[ri].0),
                    launch: relaunches[ri].1,
                    head: relaunches[ri].2,
                }));
                ri = ri + 1;
            }
            let mut pi: usize = 0;
            while pi < promotes.len()
                invariant
                    0 <= pi <= promotes@.len(),
                    self.wf(),
                    self.continuation.is_none(),
                    self.active.is_some(),
                    self.active.unwrap().number == old(self).active.unwrap().number,
                    self.active.unwrap().stage == Stage::Switching,
                    self.active.unwrap().back,
                    self.active.unwrap().nodes@.len() == old(self).active.unwrap().nodes@.len(),
                    match (&old(self).active.unwrap().form, &self.active.unwrap().form) {
                        (ActiveForm::Epoch(t1), ActiveForm::Epoch(t2)) => t2.plan.epoch == t1.plan.epoch,
                        _ => false,
                    },
                    self.ended@ == old(self).ended@,
                decreases promotes@.len() - pi,
            {
                let (h, l, cmd) = match &promotes[pi] {
                    (host, launch, EngineCommand::Promote { recompute, grow }) => (
                        clone_string(host),
                        *launch,
                        EngineCommand::Promote {
                            recompute: *recompute,
                            grow: *grow,
                        },
                    ),
                    (host, launch, _) => (clone_string(host), *launch, EngineCommand::Grow { update: 0 }),
                };
                self.emit(Output::Command(Command {
                    host: h,
                    launch: l,
                    command: cmd,
                }));
                pi = pi + 1;
            }
            let mut si: usize = 0;
            while si < still_serving.len()
                invariant
                    0 <= si <= still_serving@.len(),
                    self.wf(),
                    self.continuation.is_none(),
                    self.active.is_some(),
                    self.active.unwrap().number == old(self).active.unwrap().number,
                    self.active.unwrap().stage == Stage::Switching,
                    self.active.unwrap().back,
                    self.active.unwrap().nodes@.len() == old(self).active.unwrap().nodes@.len(),
                    match (&old(self).active.unwrap().form, &self.active.unwrap().form) {
                        (ActiveForm::Epoch(t1), ActiveForm::Epoch(t2)) => t2.plan.epoch == t1.plan.epoch,
                        _ => false,
                    },
                    self.ended@ == old(self).ended@,
                    forall|k: int| 0 <= k < still_serving@.len() ==> still_serving@[k] < self.active.unwrap().nodes@.len(),
                decreases still_serving@.len() - si,
            {
                self.previous_serves(still_serving[si]);
                si = si + 1;
            }
        }
        self.progress_rollback(now_ns);
        proof { self.lemma_wf_implies_spec_inv(); }
    }

    /// The replicas of `nodes`: each engine holding its world's first rank, by host and launch,
    /// in the nodes' order.
    fn program_replicas(nodes: &[Node]) -> Vec<(String, u64)> {
        let mut replicas: Vec<(String, u64)> = Vec::new();
        let mut i: usize = 0;
        while i < nodes.len()
            invariant
                0 <= i <= nodes@.len(),
            decreases nodes@.len() - i,
        {
            if nodes[i].launch == nodes[i].head {
                replicas.push((clone_string(&nodes[i].host), nodes[i].launch));
            }
            i = i + 1;
        }
        replicas
    }

    /// Has the first replica's engine build the target's modules and take its program.
    fn start_program(&mut self)
        requires
            old(self).wf(),
            old(self).continuation.is_none(),
            old(self).active.is_some(),
            old(self).active.unwrap().stage == Stage::Preparing,
            !old(self).active.unwrap().back,
            match &old(self).active.unwrap().form { ActiveForm::Generation => true, _ => false },
            old(self).active.unwrap().program.is_some(),
        ensures
            final(self).wf(),
            final(self).active == old(self).active,
            final(self).records == old(self).records,
            final(self).ended == old(self).ended,
            final(self).trial_observing == old(self).trial_observing,
            match &final(self).continuation {
                None | Some(Continuation::Programs { .. }) => true,
                _ => false,
            },
    {
        let first = match &self.active {
            Some(u) => match &u.program {
                Some(swap) => if swap.replicas.len() > 0 {
                    Some((clone_string(&swap.replicas[0].0), swap.replicas[0].1))
                } else {
                    None
                },
                None => None,
            },
            None => None,
        };
        if let Some((host, launch)) = first {
            let ticket = self.issue();
            self.emit(Output::Program(Program {
                ticket,
                host,
                launch,
                build: true,
                restore: false,
            }));
            let mut pending: Vec<(Ticket, usize, bool)> = Vec::new();
            pending.push((ticket, 0, false));
            self.continuation = Some(Continuation::Programs { pending });
        }
    }

    /// The program effects in flight but `ticket`'s, and the replica `ticket`'s was sent to with
    /// whether it restores; `None` when `ticket` is none of them.
    fn take_pending(pending: &[(Ticket, usize, bool)], ticket: Ticket)
        -> (Option<(usize, bool)>, Vec<(Ticket, usize, bool)>)
    {
        let mut found: Option<(usize, bool)> = None;
        let mut rest: Vec<(Ticket, usize, bool)> = Vec::new();
        let mut i: usize = 0;
        while i < pending.len()
            invariant
                0 <= i <= pending@.len(),
            decreases pending@.len() - i,
        {
            if pending[i].0 == ticket && found.is_none() {
                found = Some((pending[i].1, pending[i].2));
            } else {
                rest.push(pending[i]);
            }
            i = i + 1;
        }
        (found, rest)
    }

    /// The replicas of `u`'s program swap but replica `index`, by index.
    fn program_others(u: &ActiveUpdate, index: usize) -> Vec<usize> {
        let mut others: Vec<usize> = Vec::new();
        if let Some(swap) = &u.program {
            let mut j: usize = 0;
            while j < swap.replicas.len()
                invariant
                    0 <= j <= swap.replicas@.len(),
                decreases swap.replicas@.len() - j,
            {
                if j != index {
                    others.push(j);
                }
                j = j + 1;
            }
        }
        others
    }

    /// The host and launch of program replica `index` of `u`.
    fn program_replica(u: &ActiveUpdate, index: usize) -> Option<(String, u64)> {
        match &u.program {
            Some(swap) => if index < swap.replicas.len() {
                Some((clone_string(&swap.replicas[index].0), swap.replicas[index].1))
            } else {
                None
            },
            None => None,
        }
    }

    /// Records replica `index` of the program update as executing the target's program, or, with
    /// `swapped` false, as no longer executing it.
    fn mark_swapped(&mut self, index: usize, swapped: bool)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            final(self).spec_view() == old(self).spec_view(),
            final(self).continuation == old(self).continuation,
            final(self).active.is_some() == old(self).active.is_some(),
            old(self).active.is_some() ==> {
                &&& final(self).active.unwrap().number == old(self).active.unwrap().number
                &&& final(self).active.unwrap().stage == old(self).active.unwrap().stage
                &&& final(self).active.unwrap().back == old(self).active.unwrap().back
                &&& final(self).active.unwrap().form == old(self).active.unwrap().form
                &&& final(self).active.unwrap().switch_began_ns == old(self).active.unwrap().switch_began_ns
                &&& final(self).active.unwrap().failure == old(self).active.unwrap().failure
                &&& final(self).active.unwrap().rollback_asked == old(self).active.unwrap().rollback_asked
                &&& final(self).active.unwrap().program.is_some() == old(self).active.unwrap().program.is_some()
            },
    {
        let kept = match &self.active {
            Some(u) => match &u.program {
                Some(swap) => Self::swapped_but(swap.swapped.as_slice(), index, swapped),
                None => Vec::new(),
            },
            None => Vec::new(),
        };
        if let Some(mut u) = self.active.take() {
            if let Some(mut swap) = u.program.take() {
                swap.swapped = kept;
                u.program = Some(swap);
            }
            self.active = Some(u);
        }
        proof { self.lemma_wf_implies_spec_inv(); }
    }

    /// `swapped` without replica `index`, and with it again when `add`.
    fn swapped_but(swapped: &[usize], index: usize, add: bool) -> Vec<usize> {
        let mut kept: Vec<usize> = Vec::new();
        let mut i: usize = 0;
        while i < swapped.len()
            invariant
                0 <= i <= swapped@.len(),
            decreases swapped@.len() - i,
        {
            if swapped[i] != index {
                kept.push(swapped[i]);
            }
            i = i + 1;
        }
        if add {
            kept.push(index);
        }
        kept
    }

    /// The serving epochs' records state the target's program, keeping the one they stated
    /// before: the program update's first replica executes it.
    fn switch_program_records(&mut self, now_ns: u64)
        requires
            old(self).wf(),
            old(self).active.is_some(),
            old(self).active.unwrap().stage == Stage::Preparing,
            !old(self).active.unwrap().back,
            match &old(self).active.unwrap().form { ActiveForm::Generation => true, _ => false },
        ensures
            final(self).wf(),
            final(self).continuation == old(self).continuation,
            final(self).ended == old(self).ended,
            final(self).trial_observing == old(self).trial_observing,
            final(self).active.is_some(),
            final(self).active.unwrap().number == old(self).active.unwrap().number,
            final(self).active.unwrap().stage == Stage::Preparing,
            !final(self).active.unwrap().back,
            final(self).active.unwrap().form == old(self).active.unwrap().form,
            final(self).active.unwrap().switch_began_ns.is_some(),
            final(self).active.unwrap().program.is_some() == old(self).active.unwrap().program.is_some(),
            final(self).active.unwrap().rollback_asked == old(self).active.unwrap().rollback_asked,
    {
        let (epochs, modules) = match &self.active {
            Some(u) => (self.previous_records(u), clone_string(&u.target_modules)),
            None => return,
        };
        let mut i: usize = 0;
        while i < epochs.len()
            invariant
                0 <= i <= epochs@.len(),
                self.wf(),
                self.continuation == old(self).continuation,
                self.ended == old(self).ended,
                self.trial_observing == old(self).trial_observing,
                self.active == old(self).active,
            decreases epochs@.len() - i,
        {
            let epoch = epochs[i];
            if let Some(ridx) = records_find(&self.records, epoch) {
                let mut rec = clone_epoch_record(&self.records[ridx].1);
                let before = rec.modules;
                rec.modules = clone_string(&modules);
                rec.previous = Some(before);
                if epoch_status_eq(rec.status, EpochStatus::Serving) {
                    rec.status = EpochStatus::Trial;
                }
                records_insert(&mut self.records, epoch, rec);
            }
            self.emit(Output::EpochSwitched { epoch });
            i = i + 1;
        }
        if let Some(mut u) = self.active.take() {
            u.switch_began_ns = Some(now_ns);
            if let Some(mut swap) = u.program.take() {
                swap.switched = true;
                u.program = Some(swap);
            }
            self.active = Some(u);
        }
        proof { self.lemma_wf_implies_spec_inv(); }
    }

    /// Every replica executes the target's program: the serving epochs' records state it alone,
    /// and the update is committed.
    fn commit_program(&mut self, now_ns: u64)
        requires
            old(self).wf(),
            old(self).continuation.is_none(),
            old(self).active.is_some(),
            old(self).active.unwrap().stage == Stage::Preparing
                || old(self).active.unwrap().stage == Stage::Switching,
            !old(self).active.unwrap().back,
            match &old(self).active.unwrap().form { ActiveForm::Generation => true, _ => false },
        ensures
            final(self).wf(),
            final(self).active.is_none(),
            !final(self).trial_observing,
            final(self).continuation.is_none(),
            final(self).ended@ == spec_ended_append(
                old(self).ended@,
                (old(self).active.unwrap().number, Stage::Committed),
            ),
    {
        let epochs = match &self.active {
            Some(u) => self.previous_records(u),
            None => return,
        };
        let mut i: usize = 0;
        while i < epochs.len()
            invariant
                0 <= i <= epochs@.len(),
                self.wf(),
                self.continuation.is_none(),
                self.ended == old(self).ended,
                self.trial_observing == old(self).trial_observing,
                self.active == old(self).active,
            decreases epochs@.len() - i,
        {
            let epoch = epochs[i];
            if let Some(ridx) = records_find(&self.records, epoch) {
                let mut rec = clone_epoch_record(&self.records[ridx].1);
                rec.previous = None;
                rec.status = EpochStatus::Serving;
                records_insert(&mut self.records, epoch, rec);
            }
            self.emit(Output::EpochCommitted { epoch });
            i = i + 1;
        }
        // Every parked standby installs the target's program the replicas execute: each is an
        // effect whose end is an input, which the ended update does not await.
        let standbys = match &self.active {
            Some(u) => match &u.program {
                Some(swap) => clone_replicas_of(swap.standbys.as_slice()),
                None => Vec::new(),
            },
            None => Vec::new(),
        };
        let mut s: usize = 0;
        while s < standbys.len()
            invariant
                0 <= s <= standbys@.len(),
                self.wf(),
                self.continuation.is_none(),
                self.ended == old(self).ended,
                self.trial_observing == old(self).trial_observing,
                self.active == old(self).active,
            decreases standbys@.len() - s,
        {
            let ticket = self.issue();
            self.emit(Output::Program(Program {
                ticket,
                host: clone_string(&standbys[s].0),
                launch: standbys[s].1,
                build: false,
                restore: false,
            }));
            s = s + 1;
        }
        self.set_stage_and_emit(Stage::Committed);
        self.finish_if_ended(now_ns);
    }

    /// No program effect of the rollback is in flight anymore: the serving epochs' records state
    /// the serving program again, and the update is rolled back.
    fn program_rolled_back(&mut self, now_ns: u64)
        requires
            old(self).wf(),
            old(self).continuation.is_none(),
            old(self).active.is_some(),
            old(self).active.unwrap().stage == Stage::Switching,
            old(self).active.unwrap().back,
            match &old(self).active.unwrap().form { ActiveForm::Generation => true, _ => false },
        ensures
            final(self).wf(),
            final(self).active.is_none(),
            !final(self).trial_observing,
            final(self).continuation.is_none(),
            final(self).ended@ == spec_ended_append(
                old(self).ended@,
                (old(self).active.unwrap().number, Stage::RolledBack),
            ),
    {
        let (epochs, switched) = match &self.active {
            Some(u) => (
                self.previous_records(u),
                match &u.program {
                    Some(swap) => swap.switched,
                    None => false,
                },
            ),
            None => return,
        };
        if switched {
            let mut i: usize = 0;
            while i < epochs.len()
                invariant
                    0 <= i <= epochs@.len(),
                    self.wf(),
                    self.continuation.is_none(),
                    self.ended == old(self).ended,
                    self.trial_observing == old(self).trial_observing,
                    self.active == old(self).active,
                decreases epochs@.len() - i,
            {
                let epoch = epochs[i];
                if let Some(ridx) = records_find(&self.records, epoch) {
                    let mut rec = clone_epoch_record(&self.records[ridx].1);
                    if let Some(previous) = rec.previous.take() {
                        rec.modules = previous;
                    }
                    rec.status = EpochStatus::Serving;
                    records_insert(&mut self.records, epoch, rec);
                }
                self.emit(Output::EpochRolledBack { epoch });
                i = i + 1;
            }
        }
        self.set_stage_and_emit(Stage::RolledBack);
        self.finish_if_ended(now_ns);
    }

    /// Takes the program update back for `failure`: every replica executing the target's
    /// program is restored to the serving one, beside the program effects `rest` still in flight.
    fn program_roll_back(&mut self, failure: Failure, rest: Vec<(Ticket, usize, bool)>, now_ns: u64)
        requires
            old(self).wf(),
            old(self).active.is_some(),
            old(self).active.unwrap().stage == Stage::Switching,
            !old(self).active.unwrap().back,
            old(self).active.unwrap().switch_began_ns.is_some(),
            match &old(self).active.unwrap().form { ActiveForm::Generation => true, _ => false },
            old(self).active.unwrap().program.is_some(),
        ensures
            final(self).wf(),
            spec_updater_same_or_settled(old(self).spec_view(), final(self).spec_view()),
            (final(self).active.is_some()
                && final(self).active.unwrap().number == old(self).active.unwrap().number
                && match &final(self).active.unwrap().form { ActiveForm::Generation => true, _ => false }
                && final(self).active.unwrap().back
                && final(self).ended@ == old(self).ended@)
            || (final(self).active.is_none()
                && !final(self).trial_observing
                && final(self).continuation.is_none()
                && final(self).ended@ == spec_ended_append(
                    old(self).ended@,
                    (old(self).active.unwrap().number, Stage::RolledBack),
                )),
    {
        let swapped = match &self.active {
            Some(u) => match &u.program {
                Some(swap) => clone_usize_vec(swap.swapped.as_slice()),
                None => Vec::new(),
            },
            None => Vec::new(),
        };
        self.continuation = None;
        if let Some(mut u) = self.active.take() {
            if u.failure.is_none() {
                u.failure = Some(clone_failure(&failure));
            }
            u.rollback_asked = None;
            u.back = true;
            self.active = Some(u);
        }
        self.set_stage_and_emit(Stage::Switching);
        let mut pending = rest;
        let mut i: usize = 0;
        while i < swapped.len()
            invariant
                0 <= i <= swapped@.len(),
                self.wf(),
                self.continuation.is_none(),
                self.active.is_some(),
                self.active.unwrap().number == old(self).active.unwrap().number,
                self.active.unwrap().stage == Stage::Switching,
                self.active.unwrap().back,
                match &self.active.unwrap().form { ActiveForm::Generation => true, _ => false },
                self.active.unwrap().program.is_some(),
                self.ended == old(self).ended,
                self.trial_observing == old(self).trial_observing,
            decreases swapped@.len() - i,
        {
            let replica = match &self.active {
                Some(u) => Self::program_replica(u, swapped[i]),
                None => None,
            };
            if let Some((host, launch)) = replica {
                let ticket = self.issue();
                self.emit(Output::Program(Program {
                    ticket,
                    host,
                    launch,
                    build: false,
                    restore: true,
                }));
                pending.push((ticket, swapped[i], true));
            }
            i = i + 1;
        }
        if pending.len() == 0 {
            self.program_rolled_back(now_ns);
        } else {
            self.continuation = Some(Continuation::Programs { pending });
        }
        proof { self.lemma_wf_implies_spec_inv(); }
    }

    /// The end of a [`Program`] effect of a program update, `ticket`: the engine executes the
    /// program from its next step (`Outcome::Done`), declined it as a generation's change, or did
    /// not take it. The first replica's end builds the update on; another replica's that did
    /// not take the target's program takes the update back; a restore that did not end in the
    /// serving program is reported in the update's failure.
    fn program_done(&mut self, ticket: Ticket, outcome: Outcome, now_ns: u64)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            spec_updater_same_or_settled(old(self).spec_view(), final(self).spec_view()),
    {
        let (found, rest) = match &self.continuation {
            Some(Continuation::Programs { pending }) => Self::take_pending(pending.as_slice(), ticket),
            _ => (None, Vec::new()),
        };
        let (index, restore) = match found {
            Some(pair) => pair,
            None => {
                proof {
                    self.lemma_wf_implies_spec_inv();
                    lemma_same_or_settled_refl(self.spec_view());
                }
                return;
            }
        };
        let (stage, back, is_program, replica) = match &self.active {
            Some(u) => (u.stage, u.back, u.program.is_some(), Self::program_replica(u, index)),
            None => {
                proof {
                    self.lemma_wf_implies_spec_inv();
                    lemma_same_or_settled_refl(self.spec_view());
                }
                return;
            }
        };
        let launch = match replica {
            Some((_, launch)) => launch,
            None => 0,
        };
        let ok = match &outcome {
            Outcome::Done => true,
            _ => false,
        };
        let declined = match &outcome {
            Outcome::Declined => true,
            _ => false,
        };
        let reason = outcome_reason(outcome);
        if !is_program {
            proof {
                self.lemma_wf_implies_spec_inv();
                lemma_same_or_settled_refl(self.spec_view());
            }
            return;
        }
        if !restore && stage_eq(stage, Stage::Preparing) && !back {
            if ok {
                self.program_built(index, rest, now_ns);
            } else if declined && rest.len() == 0 {
                self.program_declined();
            } else {
                self.program_unbuilt(launch, reason, rest, now_ns);
            }
        } else if !restore && stage_eq(stage, Stage::Switching) && !back {
            self.program_installed(index, rest, ok, launch, reason, now_ns);
        } else {
            self.program_restore_done(index, restore, rest, ok, launch, reason, now_ns);
        }
    }

    /// The first replica executes the target's program: the serving epochs' records state it,
    /// and every other replica installs the modules the first built; with none, the update is
    /// committed.
    fn program_built(&mut self, index: usize, rest: Vec<(Ticket, usize, bool)>, now_ns: u64)
        requires
            old(self).wf(),
            old(self).active.is_some(),
            old(self).active.unwrap().stage == Stage::Preparing,
            !old(self).active.unwrap().back,
            match &old(self).active.unwrap().form { ActiveForm::Generation => true, _ => false },
            old(self).active.unwrap().program.is_some(),
        ensures
            final(self).wf(),
            spec_updater_same_or_settled(old(self).spec_view(), final(self).spec_view()),
    {
        self.continuation = None;
        self.mark_swapped(index, true);
        self.switch_program_records(now_ns);
        let others = match &self.active {
            Some(u) => Self::program_others(u, index),
            None => Vec::new(),
        };
        if others.len() == 0 && rest.len() == 0 {
            self.commit_program(now_ns);
            proof { self.lemma_wf_implies_spec_inv(); }
            return;
        }
        self.set_stage_and_emit(Stage::Switching);
        let mut pending = rest;
        let mut k: usize = 0;
        while k < others.len()
            invariant
                0 <= k <= others@.len(),
                self.wf(),
                self.continuation.is_none(),
                self.active.is_some(),
                self.active.unwrap().number == old(self).active.unwrap().number,
                self.active.unwrap().stage == Stage::Switching,
                !self.active.unwrap().back,
                self.active.unwrap().switch_began_ns.is_some(),
                match &self.active.unwrap().form { ActiveForm::Generation => true, _ => false },
                self.active.unwrap().program.is_some(),
                self.ended@ == old(self).ended@,
                self.trial_observing == old(self).trial_observing,
            decreases others@.len() - k,
        {
            let replica = match &self.active {
                Some(u) => Self::program_replica(u, others[k]),
                None => None,
            };
            if let Some((host, launch)) = replica {
                let ticket = self.issue();
                self.emit(Output::Program(Program {
                    ticket,
                    host,
                    launch,
                    build: false,
                    restore: false,
                }));
                pending.push((ticket, others[k], false));
            }
            k = k + 1;
        }
        if pending.len() == 0 {
            self.commit_program(now_ns);
        } else {
            self.continuation = Some(Continuation::Programs { pending });
        }
        proof { self.lemma_wf_implies_spec_inv(); }
    }

    /// The first replica found the modules computing otherwise on the devices: the update goes
    /// on as a generation's, every engine preparing. The source was copied to every host of the
    /// update's engines before the first replica was asked to build, so none is copied again.
    fn program_declined(&mut self)
        requires
            old(self).wf(),
            old(self).active.is_some(),
            old(self).active.unwrap().stage == Stage::Preparing,
            !old(self).active.unwrap().back,
            match &old(self).active.unwrap().form { ActiveForm::Generation => true, _ => false },
        ensures
            final(self).wf(),
            spec_updater_same_or_settled(old(self).spec_view(), final(self).spec_view()),
    {
        self.continuation = None;
        if let Some(mut u) = self.active.take() {
            u.program = None;
            self.active = Some(u);
        }
        self.send_prepare_commands();
        proof { self.lemma_wf_implies_spec_inv(); }
    }

    /// The first replica did not take the target's program, for `reason`: no replica executes
    /// it, and the update is abandoned.
    fn program_unbuilt(&mut self, launch: u64, reason: String, rest: Vec<(Ticket, usize, bool)>, now_ns: u64)
        requires
            old(self).wf(),
            old(self).active.is_some(),
            old(self).active.unwrap().stage == Stage::Preparing,
            !old(self).active.unwrap().back,
            match &old(self).active.unwrap().form { ActiveForm::Generation => true, _ => false },
            old(self).active.unwrap().program.is_some(),
        ensures
            final(self).wf(),
            spec_updater_same_or_settled(old(self).spec_view(), final(self).spec_view()),
    {
        if rest.len() == 0 {
            self.continuation = None;
        } else {
            self.continuation = Some(Continuation::Programs { pending: rest });
        }
        let failure = Failure::new(
            FailureKind::PrepareFailed,
            fmt_program_failed(launch, reason.as_str()),
        );
        self.abandon(failure, now_ns);
        proof { self.lemma_wf_implies_spec_inv(); }
    }

    /// Another replica's install ended: once every replica executes the target's program the
    /// update is committed; one that did not take it takes the update back.
    #[verifier::rlimit(30)]
    fn program_installed(
        &mut self,
        index: usize,
        rest: Vec<(Ticket, usize, bool)>,
        ok: bool,
        launch: u64,
        reason: String,
        now_ns: u64,
    )
        requires
            old(self).wf(),
            old(self).active.is_some(),
            old(self).active.unwrap().stage == Stage::Switching,
            !old(self).active.unwrap().back,
            match &old(self).active.unwrap().form { ActiveForm::Generation => true, _ => false },
            old(self).active.unwrap().program.is_some(),
        ensures
            final(self).wf(),
            spec_updater_same_or_settled(old(self).spec_view(), final(self).spec_view()),
    {
        if !ok {
            let failure = Failure::new(
                FailureKind::Fault,
                fmt_program_failed(launch, reason.as_str()),
            );
            self.program_roll_back(failure, rest, now_ns);
            return;
        }
        self.mark_swapped(index, true);
        let asked = match &self.active {
            Some(u) => match &u.rollback_asked {
                Some(failure) => Some(clone_failure(failure)),
                None => None,
            },
            None => None,
        };
        if let Some(failure) = asked {
            self.program_roll_back(failure, rest, now_ns);
        } else if rest.len() == 0 {
            self.continuation = None;
            self.commit_program(now_ns);
        } else {
            self.continuation = Some(Continuation::Programs { pending: rest });
        }
        proof { self.lemma_wf_implies_spec_inv(); }
    }

    /// A program effect of a program update going back ended: a replica that took the target's
    /// program is restored, and a restore that did not end in the serving program is reported in
    /// the update's failure. Once none is in flight the update ends: rolled back, or abandoned
    /// when it was abandoned.
    #[verifier::rlimit(30)]
    fn program_restore_done(
        &mut self,
        index: usize,
        restore: bool,
        rest: Vec<(Ticket, usize, bool)>,
        ok: bool,
        launch: u64,
        reason: String,
        now_ns: u64,
    )
        requires
            old(self).wf(),
            old(self).active.is_some(),
            old(self).active.unwrap().program.is_some(),
            match &old(self).active.unwrap().form { ActiveForm::Generation => true, _ => false },
        ensures
            final(self).wf(),
            spec_updater_same_or_settled(old(self).spec_view(), final(self).spec_view()),
    {
        let ghost pre = self.spec_view();
        let (stage, back) = match &self.active {
            Some(u) => (u.stage, u.back),
            None => {
                proof { self.lemma_wf_implies_spec_inv(); lemma_same_or_settled_refl(pre); }
                return;
            }
        };
        let going_back = (stage_eq(stage, Stage::Switching) && back) || stage_eq(stage, Stage::Abandoned);
        if !going_back {
            proof { self.lemma_wf_implies_spec_inv(); lemma_same_or_settled_refl(pre); }
            return;
        }
        let mut pending = rest;
        if !restore {
            if ok {
                // A replica took the target's program after the update went back: restored too.
                let replica = match &self.active {
                    Some(u) => Self::program_replica(u, index),
                    None => None,
                };
                if let Some((host, launch)) = replica {
                    self.mark_swapped(index, true);
                    let ticket = self.issue();
                    self.emit(Output::Program(Program {
                        ticket,
                        host,
                        launch,
                        build: false,
                        restore: true,
                    }));
                    pending.push((ticket, index, true));
                }
            }
        } else {
            self.mark_swapped(index, false);
            if !ok {
                if let Some(mut u) = self.active.take() {
                    if let Some(mut failure) = u.failure.take() {
                        failure.reason.push_str(fmt_program_kept(launch, reason.as_str()).as_str());
                        u.failure = Some(failure);
                    }
                    self.active = Some(u);
                }
            }
        }
        if pending.len() > 0 {
            self.continuation = Some(Continuation::Programs { pending });
            proof { self.lemma_wf_implies_spec_inv(); }
            return;
        }
        self.continuation = None;
        if stage_eq(stage, Stage::Abandoned) {
            self.finish_if_ended(now_ns);
        } else {
            self.program_rolled_back(now_ns);
        }
        proof { self.lemma_wf_implies_spec_inv(); }
    }

    /// Whether `ticket` is a stop or a retention of the retention in flight.
    fn retains(&self, ticket: Ticket) -> bool {
        let mut found = false;
        if let Some(retention) = &self.retention {
            let mut i: usize = 0;
            while i < retention.stopping.len()
                invariant
                    0 <= i <= retention.stopping@.len(),
                decreases retention.stopping@.len() - i,
            {
                if retention.stopping[i].0 == ticket {
                    found = true;
                }
                i = i + 1;
            }
            let mut k: usize = 0;
            while k < retention.keeping.len()
                invariant
                    0 <= k <= retention.keeping@.len(),
                decreases retention.keeping@.len() - k,
            {
                if retention.keeping[k] == ticket {
                    found = true;
                }
                k = k + 1;
            }
        }
        found
    }

    /// The stops `stopping` but `ticket`'s.
    fn stops_but(stopping: &[(Ticket, u64)], ticket: Ticket) -> Vec<(Ticket, u64)> {
        let mut rest: Vec<(Ticket, u64)> = Vec::new();
        let mut i: usize = 0;
        while i < stopping.len()
            invariant
                0 <= i <= stopping@.len(),
            decreases stopping@.len() - i,
        {
            if stopping[i].0 != ticket {
                rest.push(stopping[i]);
            }
            i = i + 1;
        }
        rest
    }

    /// The retentions `keeping` but `ticket`'s.
    fn tickets_but(keeping: &[Ticket], ticket: Ticket) -> Vec<Ticket> {
        let mut rest: Vec<Ticket> = Vec::new();
        let mut i: usize = 0;
        while i < keeping.len()
            invariant
                0 <= i <= keeping@.len(),
            decreases keeping@.len() - i,
        {
            if keeping[i] != ticket {
                rest.push(keeping[i]);
            }
            i = i + 1;
        }
        rest
    }

    /// Every host of `hosts` with every epoch of `epochs`.
    fn host_epochs(hosts: &[String], epochs: &[u64]) -> Vec<(String, u64)> {
        let mut pairs: Vec<(String, u64)> = Vec::new();
        let mut h: usize = 0;
        while h < hosts.len()
            invariant
                0 <= h <= hosts@.len(),
            decreases hosts@.len() - h,
        {
            let mut e: usize = 0;
            while e < epochs.len()
                invariant
                    0 <= e <= epochs@.len(),
                    h < hosts@.len(),
                decreases epochs@.len() - e,
            {
                pairs.push((clone_string(&hosts[h]), epochs[e]));
                e = e + 1;
            }
            h = h + 1;
        }
        pairs
    }

    /// Takes a retention ([`Input::Retain`]): every engine of `engines` that is not among
    /// `ended` is stopped, and the hosts keep the weights once each was proven ended.
    fn retain(&mut self, engines: Vec<(String, u64)>, ended: Vec<u64>, epochs: Vec<u64>, hosts: Vec<String>)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            final(self).spec_view() == old(self).spec_view(),
    {
        if self.retention.is_some() {
            let mut reason = String::new();
            reason.push_str("another retention is in flight");
            self.emit(Output::Retained {
                epochs,
                kept: false,
                reason,
            });
            return;
        }
        let mut stopping: Vec<(Ticket, u64)> = Vec::new();
        let mut i: usize = 0;
        while i < engines.len()
            invariant
                0 <= i <= engines@.len(),
                self.wf(),
                self.spec_view() == old(self).spec_view(),
            decreases engines@.len() - i,
        {
            let launch = engines[i].1;
            if !u64_vec_contains(ended.as_slice(), launch) {
                let ticket = self.issue();
                self.emit(Output::Stop(Stop {
                    ticket,
                    group: clone_string(&engines[i].0),
                    launch,
                }));
                stopping.push((ticket, launch));
            }
            i = i + 1;
        }
        self.retention = Some(Retention {
            epochs,
            hosts,
            stopping,
            unproven: Vec::new(),
            began: false,
            keeping: Vec::new(),
            failed: Vec::new(),
        });
        self.retention_progress();
    }

    /// Moves the retention in flight on: once no stop is in flight, the hosts keep the weights
    /// when every engine was proven ended, and the retention ends otherwise; once no retention
    /// is in flight either, it ends.
    fn retention_progress(&mut self)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            final(self).spec_view() == old(self).spec_view(),
    {
        let mut retention = match self.retention.take() {
            Some(retention) => retention,
            None => return,
        };
        if retention.stopping.len() > 0 || retention.keeping.len() > 0 {
            self.retention = Some(retention);
            return;
        }
        if !retention.began {
            if retention.unproven.len() > 0 {
                self.emit(Output::Retained {
                    epochs: retention.epochs,
                    kept: false,
                    reason: fmt_retention_unproven(retention.unproven.as_slice()),
                });
                return;
            }
            retention.began = true;
            let pairs = Self::host_epochs(retention.hosts.as_slice(), retention.epochs.as_slice());
            let mut i: usize = 0;
            while i < pairs.len()
                invariant
                    0 <= i <= pairs@.len(),
                    self.wf(),
                    self.spec_view() == old(self).spec_view(),
                decreases pairs@.len() - i,
            {
                let ticket = self.issue();
                self.emit(Output::KeepWeights(KeepWeights {
                    ticket,
                    host: clone_string(&pairs[i].0),
                    epoch: pairs[i].1,
                    to_host: false,
                }));
                retention.keeping.push(ticket);
                i = i + 1;
            }
            if retention.keeping.len() > 0 {
                self.retention = Some(retention);
                return;
            }
        }
        let kept = retention.failed.len() == 0;
        let reason = join_strings(retention.failed.as_slice());
        self.emit(Output::Retained {
            epochs: retention.epochs,
            kept,
            reason,
        });
    }

    /// The stop `ticket` of the retention's engine of `launch` ended as `outcome` states: one
    /// whose end is not proven keeps the epochs' weights from being kept.
    fn retention_stopped(&mut self, ticket: Ticket, launch: u64, outcome: Outcome)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            final(self).spec_view() == old(self).spec_view(),
    {
        let proven = match &outcome {
            Outcome::Done => true,
            _ => false,
        };
        let reason = outcome_reason(outcome);
        if let Some(mut retention) = self.retention.take() {
            retention.stopping = Self::stops_but(retention.stopping.as_slice(), ticket);
            if !proven {
                retention.unproven.push(fmt_stop_unproven(launch, reason.as_str()));
            }
            self.retention = Some(retention);
        }
        self.retention_progress();
    }

    /// The retention `ticket` on `host` ended as `outcome` states.
    fn retention_kept(&mut self, ticket: Ticket, host: String, outcome: Outcome)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            final(self).spec_view() == old(self).spec_view(),
    {
        let failed = match &outcome {
            Outcome::Kept { .. } | Outcome::Done => false,
            _ => true,
        };
        let reason = outcome_reason(outcome);
        if let Some(mut retention) = self.retention.take() {
            retention.keeping = Self::tickets_but(retention.keeping.as_slice(), ticket);
            if failed {
                retention.failed.push(fmt_host_msg(host.as_str(), reason.as_str()));
            }
            self.retention = Some(retention);
        }
        self.retention_progress();
    }

    /// Starts a recovery ([`UpdateForm::Recovery`]): its epoch is recorded preparing and every
    /// replica's engine is started at it, each start an effect whose end is an input
    /// ([`Restart::started`], [`Restart::failed`]). With no replica to start, the epoch is released
    /// and the recovery abandoned at once.
    fn start_recovery(&mut self, spec: UpdateSpec, now_ns: u64)
        requires
            old(self).wf(),
            old(self).active.is_none(),
            spec.form is Recovery,
        ensures
            final(self).wf(),
            match spec.form {
                UpdateForm::Recovery { epoch, .. } => spec_updater_start_recovery(
                    old(self).spec_view(),
                    final(self).spec_view(),
                    spec.number,
                    epoch,
                ),
                _ => false,
            },
    {
        let ghost pre = self.spec_view();
        let number = spec.number;
        let (epoch, replicas, hosts) = match spec.form {
            UpdateForm::Recovery { epoch, replicas, hosts } => (epoch, replicas, hosts),
            _ => return,
        };
        self.trial_observing = false;
        let modules = clone_string(&spec.target_modules);
        records_insert(
            &mut self.records,
            epoch,
            EpochRecord {
                status: EpochStatus::Preparing,
                modules,
                previous: None,
                generation: None,
            },
        );
        self.emit(Output::EpochRecorded {
            epoch,
            status: EpochStatus::Preparing,
            generation: None,
            build: None,
        });
        let starts = clone_replicas(replicas.as_slice());
        self.active = Some(ActiveUpdate {
            number,
            digest: spec.digest,
            serving_epoch: spec.serving_epoch,
            group: spec.group,
            target_modules: spec.target_modules,
            has_package_source: spec.has_package_source,
            stage: Stage::Preparing,
            form: ActiveForm::Recovery(Box::new(Recovery {
                epoch,
                replicas,
                hosts,
                started: Vec::new(),
                failed: Vec::new(),
            })),
            nodes: Vec::new(),
            acknowledged: Vec::new(),
            back: false,
            failure: None,
            commit_asked: false,
            rollback_asked: None,
            trial_ns: spec.trial_ns,
            switch_began_ns: None,
            switched_in_ns: None,
            trial_began_ns: None,
            uncompared: Vec::new(),
            claim_failed: None,
            unserved: Vec::new(),
            storage_kept: Vec::new(),
            publish_failed: Vec::new(),
            program: None,
        });
        self.emit(Output::StageEntered {
            update: number,
            stage: Stage::Preparing,
        });
        proof {
            self.lemma_wf_implies_spec_inv();
            assert(self.spec_view().records.contains_key(epoch));
            assert(self.spec_view().records[epoch].status == EpochStatus::Preparing);
        }
        let ghost started_view = self.spec_view();
        // Every replica starts at once: the starts are independent of one another.
        let mut pending: Vec<(Ticket, u64)> = Vec::new();
        let mut i: usize = 0;
        while i < starts.len()
            invariant
                0 <= i <= starts@.len(),
                self.wf(),
                self.continuation.is_none(),
                self.spec_view() == started_view,
                self.spec_recovering(),
                self.active.unwrap().stage == Stage::Preparing,
                match &self.active.unwrap().form {
                    ActiveForm::Recovery(r) => r.started@.len() == 0,
                    _ => false,
                },
                self.ended@ == old(self).ended@,
                pending@.len() == i,
            decreases starts@.len() - i,
        {
            let ticket = self.issue();
            self.emit(Output::Restart(Restart {
                ticket,
                replica: starts[i].0,
                host: clone_string(&starts[i].1),
                epoch,
            }));
            pending.push((ticket, starts[i].0));
            i = i + 1;
        }
        if pending.len() > 0 {
            self.continuation = Some(Continuation::Restarts { pending });
            proof {
                self.lemma_wf_implies_spec_inv();
                assert(self.spec_view().records == started_view.records);
            }
        } else {
            self.recovery_settle(now_ns);
        }
    }

    /// The start `ticket` of replica `replica`'s engine ended as `outcome` states: an engine that
    /// started is adopted into supervision as serving the recovery's epoch, and one that did not
    /// leaves its replica serving nothing. Once every start ended, the recovery settles.
    fn recovery_restart_done(&mut self, ticket: Ticket, replica: u64, outcome: Outcome, now_ns: u64)
        requires
            old(self).wf(),
            old(self).spec_recovering(),
        ensures
            final(self).wf(),
            spec_updater_recovery_done(old(self).spec_view(), final(self).spec_view()),
    {
        let ghost pre = self.spec_view();
        proof { self.lemma_wf_implies_spec_inv(); }
        let rest = match &self.continuation {
            Some(Continuation::Restarts { pending }) => Self::restarts_but(pending.as_slice(), ticket),
            _ => return,
        };
        let (rest, found) = rest;
        if !found {
            return;
        }
        let (epoch, group, host) = match &self.active {
            Some(u) => match &u.form {
                ActiveForm::Recovery(r) => (r.epoch, clone_string(&u.group), Self::replica_host(r.replicas.as_slice(), replica)),
                _ => return,
            },
            None => return,
        };
        let started = match &outcome {
            Outcome::Started(launch) => Some(*launch),
            _ => None,
        };
        let reason = outcome_reason(outcome);
        let ghost stage = self.active.unwrap().stage;
        if let Some(mut u) = self.active.take() {
            u.form = match u.form {
                ActiveForm::Recovery(mut r) => {
                    match started {
                        Some(launch) => r.started.push((replica, launch)),
                        None => r.failed.push(fmt_restart_failed(replica, reason.as_str())),
                    }
                    ActiveForm::Recovery(r)
                }
                other => other,
            };
            if started.is_none() {
                u.unserved.push((replica, reason));
            }
            self.active = Some(u);
        }
        proof {
            assert(self.active.unwrap().stage == stage);
            assert(self.spec_recovering());
        }
        if let Some(launch) = started {
            // The engine the leader started serves the epoch: supervision reports and stops it
            // like the engines the updater starts itself.
            self.emit(Output::Adopt {
                host,
                group,
                rank: 0,
                launch,
                epoch: Some(epoch),
            });
        }
        if rest.len() > 0 {
            self.continuation = Some(Continuation::Restarts { pending: rest });
            proof { self.lemma_wf_implies_spec_inv(); }
            return;
        }
        self.continuation = None;
        proof { self.lemma_wf_implies_spec_inv(); }
        self.recovery_settle(now_ns);
    }

    /// Every start of the recovery ended. When a replica's engine started, the epoch is recorded
    /// serving, requests are routed to it, the recovery commits and every host publishes the
    /// epoch, each publication an effect whose end is an input; when none started, the epoch is
    /// released and the recovery abandoned. A start that failed is the recovery's failure.
    fn recovery_settle(&mut self, now_ns: u64)
        requires
            old(self).wf(),
            old(self).continuation.is_none(),
            old(self).spec_recovering(),
            old(self).active.unwrap().stage == Stage::Preparing,
        ensures
            final(self).wf(),
            ({
                let u = old(self).spec_view().active.unwrap();
                let post = final(self).spec_view();
                ||| {
                    &&& post.active.is_some()
                    &&& post.active.unwrap().number == u.number
                    &&& post.active.unwrap().recovery
                    &&& post.active.unwrap().target_epoch == u.target_epoch
                    &&& post.active.unwrap().stage == Stage::Committed
                    &&& !post.active.unwrap().back
                    &&& post.continuation == SpecContinuation::Publications
                    &&& post.ended == old(self).spec_view().ended
                    &&& post.records.contains_key(u.target_epoch)
                    &&& post.records[u.target_epoch].status == EpochStatus::Serving
                }
                ||| {
                    &&& post.active.is_none()
                    &&& !post.trial_observing
                    &&& post.continuation == SpecContinuation::None
                    &&& post.records.contains_key(u.target_epoch)
                    &&& ((post.ended == spec_ended_append(old(self).spec_view().ended, (u.number, Stage::Committed))
                            && post.records[u.target_epoch].status == EpochStatus::Serving)
                        || (post.ended == spec_ended_append(old(self).spec_view().ended, (u.number, Stage::Abandoned))
                            && post.records[u.target_epoch].status == EpochStatus::Released))
                }
            }),
            // With no replica started, the recovery is abandoned.
            match &old(self).active.unwrap().form {
                ActiveForm::Recovery(r) => r.started@.len() == 0 ==> {
                    &&& final(self).active.is_none()
                    &&& final(self).continuation.is_none()
                    &&& !final(self).trial_observing
                    &&& final(self).spec_view().records.contains_key(r.epoch)
                    &&& final(self).spec_view().records[r.epoch].status == EpochStatus::Released
                    &&& final(self).spec_view().ended == spec_ended_append(
                        old(self).spec_view().ended,
                        (old(self).spec_view().active.unwrap().number, Stage::Abandoned),
                    )
                },
                _ => true,
            },
    {
        let ghost u0 = self.spec_view().active.unwrap();
        let (epoch, started_any, failed, hosts, modules) = match &self.active {
            Some(u) => match &u.form {
                ActiveForm::Recovery(r) => (
                    r.epoch,
                    r.started.len() > 0,
                    clone_string_vec(r.failed.as_slice()),
                    clone_string_vec(r.hosts.as_slice()),
                    clone_string(&u.target_modules),
                ),
                _ => return,
            },
            None => return,
        };
        if let Some(mut u) = self.active.take() {
            if failed.len() > 0 {
                u.failure = Some(Failure::new(FailureKind::SpawnFailed, join_strings(failed.as_slice())));
            } else if !started_any {
                u.failure = Some(Failure::new(
                    FailureKind::SpawnFailed,
                    "the recovery had no replica to start".to_owned(),
                ));
            }
            self.active = Some(u);
        }
        let status = if started_any { EpochStatus::Serving } else { EpochStatus::Released };
        records_insert(
            &mut self.records,
            epoch,
            EpochRecord {
                status,
                modules,
                previous: None,
                generation: None,
            },
        );
        self.emit(Output::EpochRecorded {
            epoch,
            status,
            generation: None,
            build: None,
        });
        proof {
            assert(self.spec_view().records.contains_key(epoch));
            assert(self.spec_view().records[epoch].status == status);
        }
        if !started_any {
            self.set_stage_and_emit(Stage::Abandoned);
            self.finish_if_ended(now_ns);
            return;
        }
        self.emit(Output::Route { epoch, share: WHOLE });
        proof { self.lemma_wf_implies_spec_inv(); }
        let ghost committed_view = self.spec_view();
        // Every host publishes the epoch at once: the publications are independent. The
        // recovery commits as they are asked for, and ends once each ended.
        let mut pending: Vec<Ticket> = Vec::new();
        let mut h: usize = 0;
        while h < hosts.len()
            invariant
                0 <= h <= hosts@.len(),
                self.wf(),
                self.continuation.is_none(),
                self.spec_view() == committed_view,
                self.spec_recovering(),
                self.active.unwrap().stage == Stage::Preparing,
                pending@.len() == h,
            decreases hosts@.len() - h,
        {
            let ticket = self.issue();
            self.emit(Output::Publish(Publish {
                ticket,
                host: clone_string(&hosts[h]),
                epoch,
            }));
            pending.push(ticket);
            h = h + 1;
        }
        if pending.len() > 0 {
            self.continuation = Some(Continuation::Publications { pending });
            self.set_stage_and_emit(Stage::Committed);
            proof { self.lemma_wf_implies_spec_inv(); }
        } else {
            self.set_stage_and_emit(Stage::Committed);
            self.finish_if_ended(now_ns);
        }
    }

    /// The publication `ticket` of the committed recovery's epoch on `host` ended as `outcome`
    /// states: one that failed is reported. Once every publication ended, the recovery ends.
    fn recovery_published(&mut self, ticket: Ticket, host: String, outcome: Outcome, now_ns: u64)
        requires
            old(self).wf(),
            old(self).spec_recovering(),
        ensures
            final(self).wf(),
            spec_updater_recovery_done(old(self).spec_view(), final(self).spec_view()),
    {
        proof { self.lemma_wf_implies_spec_inv(); }
        let (rest, found) = match &self.continuation {
            Some(Continuation::Publications { pending }) => Self::tickets_without(pending.as_slice(), ticket),
            _ => return,
        };
        if !found {
            return;
        }
        let failed = match &outcome {
            Outcome::Done => false,
            _ => true,
        };
        if failed {
            let reason = outcome_reason(outcome);
            if let Some(mut u) = self.active.take() {
                u.publish_failed.push(fmt_host_msg(host.as_str(), reason.as_str()));
                self.active = Some(u);
            }
        }
        if rest.len() > 0 {
            self.continuation = Some(Continuation::Publications { pending: rest });
            proof { self.lemma_wf_implies_spec_inv(); }
            return;
        }
        self.continuation = None;
        self.finish_if_ended(now_ns);
    }

    /// The restarts `pending` but `ticket`'s, and whether `ticket` was among them.
    fn restarts_but(pending: &[(Ticket, u64)], ticket: Ticket) -> (res: (Vec<(Ticket, u64)>, bool))
        ensures
            res.0@.len() <= pending@.len(),
            !res.1 ==> res.0@.len() == pending@.len(),
    {
        let mut rest: Vec<(Ticket, u64)> = Vec::new();
        let mut found = false;
        let mut i: usize = 0;
        while i < pending.len()
            invariant
                0 <= i <= pending@.len(),
                rest@.len() <= i,
                !found ==> rest@.len() == i,
            decreases pending@.len() - i,
        {
            if pending[i].0 == ticket {
                found = true;
            } else {
                rest.push(pending[i]);
            }
            i = i + 1;
        }
        (rest, found)
    }

    /// The tickets `pending` but `ticket`, and whether `ticket` was among them.
    fn tickets_without(pending: &[Ticket], ticket: Ticket) -> (res: (Vec<Ticket>, bool))
        ensures
            res.0@.len() <= pending@.len(),
    {
        let mut rest: Vec<Ticket> = Vec::new();
        let mut found = false;
        let mut i: usize = 0;
        while i < pending.len()
            invariant
                0 <= i <= pending@.len(),
                rest@.len() <= i,
            decreases pending@.len() - i,
        {
            if pending[i] == ticket {
                found = true;
            } else {
                rest.push(pending[i]);
            }
            i = i + 1;
        }
        (rest, found)
    }

    /// Whether `ticket` is a publication of the committed recovery in flight.
    fn publishes(&self, ticket: Ticket) -> bool {
        match &self.continuation {
            Some(Continuation::Publications { pending }) => {
                let mut i: usize = 0;
                while i < pending.len()
                    invariant
                        0 <= i <= pending@.len(),
                    decreases pending@.len() - i,
                {
                    if pending[i] == ticket {
                        return true;
                    }
                    i = i + 1;
                }
                false
            }
            _ => false,
        }
    }

    /// The host of replica `replica`'s engine among the recovery's `replicas`.
    fn replica_host(replicas: &[(u64, String)], replica: u64) -> String {
        let mut i: usize = 0;
        while i < replicas.len()
            invariant
                0 <= i <= replicas@.len(),
            decreases replicas@.len() - i,
        {
            if replicas[i].0 == replica {
                return clone_string(&replicas[i].1);
            }
            i = i + 1;
        }
        String::new()
    }

    fn prepared(u: &ActiveUpdate) -> (res: bool)
        ensures
            res ==> match &u.form {
                ActiveForm::Generation => true,
                ActiveForm::Epoch(t) => t.targets@.len() > 0,
                ActiveForm::Recovery(_) => false,
            },
    {
        match &u.form {
            ActiveForm::Generation => u.acknowledged.len() == u.nodes.len(),
            ActiveForm::Epoch(t) => !t.targets.is_empty() && t.parked.len() == t.targets.len(),
            // A recovery does not prepare: its replicas start directly at its epoch.
            ActiveForm::Recovery(_) => false,
        }
    }

    fn progress(&mut self, now_ns: u64)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            spec_updater_same_or_settled(old(self).spec_view(), final(self).spec_view()),
    {
        if self.continuation.is_some() {
            proof { self.lemma_wf_implies_spec_inv(); }
            return;
        }
        let (stage, back, is_prepared, swaps) = match &self.active {
            Some(u) => (u.stage, u.back, Self::prepared(u), u.program.is_some()),
            None => {
                proof { self.lemma_wf_implies_spec_inv(); }
                return;
            }
        };
        if swaps {
            proof { self.lemma_wf_implies_spec_inv(); }
            return;
        }
        match (stage, back) {
            (Stage::Preparing, _) if is_prepared => self.switch(now_ns),
            (Stage::Switching, false) => self.progress_switch(now_ns),
            (Stage::Switching, true) => self.progress_rollback(now_ns),
            (Stage::Trial, false) => {
                let is_epoch = match &self.active {
                    Some(u) => match &u.form {
                        ActiveForm::Epoch(_) => true,
                        ActiveForm::Generation | ActiveForm::Recovery(_) => false,
                    },
                    None => false,
                };
                if is_epoch {
                    self.progress_trial(now_ns);
                }
            }
            _ => {}
        }
        proof { self.lemma_wf_implies_spec_inv(); }
    }

    fn switch(&mut self, now_ns: u64)
        requires
            old(self).wf(),
            old(self).continuation.is_none(),
            old(self).active.is_some(),
            old(self).active.unwrap().stage == Stage::Preparing,
            !old(self).active.unwrap().back,
            match &old(self).active.unwrap().form {
                ActiveForm::Generation => true,
                ActiveForm::Recovery(_) => false,
                ActiveForm::Epoch(t) => t.targets@.len() > 0,
            },
        ensures
            final(self).wf(),
            spec_updater_switch(old(self).spec_view(), final(self).spec_view()),
            spec_updater_same_or_settled(old(self).spec_view(), final(self).spec_view()),
    {
        if let Some(mut u) = self.active.take() {
            u.switch_began_ns = Some(now_ns);
            self.active = Some(u);
        }
        self.set_stage_and_emit(Stage::Switching);
        let mut cmds: Vec<(String, u64, EngineCommand)> = Vec::new();
        if let Some(u) = &self.active {
            match &u.form {
                ActiveForm::Generation | ActiveForm::Recovery(_) => {
                    let mut i: usize = 0;
                    while i < u.nodes.len()
                        invariant
                            0 <= i <= u.nodes@.len(),
                        decreases u.nodes@.len() - i,
                    {
                        let generation = match u.nodes[i].generation {
                            Some(g) => g,
                            None => 0,
                        };
                        cmds.push((
                            clone_string(&u.nodes[i].host),
                            u.nodes[i].launch,
                            EngineCommand::Switch { generation, update: u.number },
                        ));
                        i = i + 1;
                    }
                }
                ActiveForm::Epoch(t) => {
                    let mut i: usize = 0;
                    while i < t.targets.len()
                        invariant
                            0 <= i <= t.targets@.len(),
                        decreases t.targets@.len() - i,
                    {
                        let grow = grows_across(&t.targets[i], t.targets.as_slice(), u.nodes.as_slice());
                        cmds.push((
                            clone_string(&t.targets[i].host),
                            t.targets[i].launch,
                            EngineCommand::Promote {
                                recompute: t.plan.recompute,
                                grow,
                            },
                        ));
                        i = i + 1;
                    }
                }
            }
        }
        let mut ci: usize = 0;
        while ci < cmds.len()
            invariant
                0 <= ci <= cmds@.len(),
                self.wf(),
                self.active.is_some(),
                self.active.unwrap().number == old(self).active.unwrap().number,
                self.active.unwrap().stage == Stage::Switching,
                self.active.unwrap().switch_began_ns.is_some(),
                match (&old(self).active.unwrap().form, &self.active.unwrap().form) {
                    (ActiveForm::Generation, ActiveForm::Generation) => true,
                    (ActiveForm::Recovery(r1), ActiveForm::Recovery(r2)) => r2.epoch == r1.epoch,
                    (ActiveForm::Epoch(t1), ActiveForm::Epoch(t2)) => t2.plan.epoch == t1.plan.epoch,
                    _ => false,
                },
                !self.active.unwrap().back,
                self.ended@ == old(self).ended@,
            decreases cmds@.len() - ci,
        {
            let (host, launch, command) = match &cmds[ci] {
                (h, l, EngineCommand::Switch { generation, update }) => (
                    clone_string(h),
                    *l,
                    EngineCommand::Switch { generation: *generation, update: *update },
                ),
                (h, l, EngineCommand::Promote { recompute, grow }) => (
                    clone_string(h),
                    *l,
                    EngineCommand::Promote {
                        recompute: *recompute,
                        grow: *grow,
                    },
                ),
                (h, l, _) => (clone_string(h), *l, EngineCommand::Grow { update: 0 }),
            };
            self.emit(Output::Command(Command {
                host,
                launch,
                command,
            }));
            ci = ci + 1;
        }
        proof { self.lemma_wf_implies_spec_inv(); }
    }

    fn progress_switch(&mut self, now_ns: u64)
        requires
            old(self).wf(),
            old(self).continuation.is_none(),
            old(self).active.is_some(),
            old(self).active.unwrap().stage == Stage::Switching,
            !old(self).active.unwrap().back,
        ensures
            final(self).wf(),
            spec_updater_switch(old(self).spec_view(), final(self).spec_view()),
            spec_updater_same_or_settled(old(self).spec_view(), final(self).spec_view()),
    {
        let mut drain_cmds: Vec<(String, u64, u64, u64, bool, bool, bool)> = Vec::new();
        let mut done = false;
        if let Some(mut u) = self.active.take() {
            match u.form {
                ActiveForm::Epoch(mut t) => {
                    // With a part share the previous epoch serves on beside the targets: it
                    // drains once the share is whole (`progress_trial`).
                    let part = t.plan.share != WHOLE;
                    if !t.draining && t.serving.len() == t.targets.len() && !part {
                        t.draining = true;
                        let mut index: usize = 0;
                        while index < u.nodes.len()
                            invariant
                                0 <= index <= u.nodes@.len(),
                            decreases u.nodes@.len() - index,
                        {
                            if !idx_set_contains(&t.drained, index) {
                                let node = &u.nodes[index];
                                let shrink = drains_across(node, t.targets.as_slice(), t.plan.target_layouts.as_slice());
                                // A target that holds its pages in other regions imports a
                                // migrated request's lent pages, unless it recomputes them.
                                let lend = shrink && !t.plan.recompute;
                                drain_cmds.push((
                                    clone_string(&node.host),
                                    node.launch,
                                    node.epoch,
                                    t.plan.drain_ms,
                                    shrink,
                                    lend,
                                    t.plan.complete,
                                ));
                            }
                            index = index + 1;
                        }
                    }
                    // The switch ends once no target lost on the way is being started again.
                    done = t.relaunching.len() == 0 && if part {
                        t.serving.len() == t.targets.len()
                    } else {
                        t.draining && t.drained.len() == u.nodes.len()
                    };
                    u.form = ActiveForm::Epoch(t);
                }
                ActiveForm::Generation | ActiveForm::Recovery(_) => {
                    done = u.acknowledged.len() == u.nodes.len();
                }
            }
            self.active = Some(u);
        }
        let mut di: usize = 0;
        while di < drain_cmds.len()
            invariant
                0 <= di <= drain_cmds@.len(),
                self.wf(),
                self.continuation.is_none(),
                self.active.is_some(),
                self.active.unwrap().number == old(self).active.unwrap().number,
                self.active.unwrap().stage == Stage::Switching,
                !self.active.unwrap().back,
                match (&old(self).active.unwrap().form, &self.active.unwrap().form) {
                    (ActiveForm::Generation, ActiveForm::Generation) => true,
                    (ActiveForm::Recovery(r1), ActiveForm::Recovery(r2)) => r2.epoch == r1.epoch,
                    (ActiveForm::Epoch(t1), ActiveForm::Epoch(t2)) => t2.plan.epoch == t1.plan.epoch,
                    _ => false,
                },
                self.ended@ == old(self).ended@,
            decreases drain_cmds@.len() - di,
        {
            let (ref host, launch, epoch, deadline_ms, shrink, lend, complete) = drain_cmds[di];
            self.emit(Output::Command(Command {
                host: clone_string(host),
                launch,
                command: EngineCommand::Drain {
                    epoch,
                    deadline_ms,
                    shrink,
                    lend,
                    complete,
                },
            }));
            di = di + 1;
        }
        if !done {
            proof { self.lemma_wf_implies_spec_inv(); }
            return;
        }

        let prev_recs = match &self.active {
            Some(u) => self.previous_records(u),
            None => Vec::new(),
        };
        let mut target_trial_record: Option<(u64, Option<u64>, Option<String>)> = None;
        let mut switched_epochs: Vec<(u64, String)> = Vec::new();
        let mut rollback_asked: Option<Failure> = None;
        let mut stop_previous: Vec<(String, u64)> = Vec::new();
        let mut commit_asked = false;

        if let Some(mut u) = self.active.take() {
            u.switched_in_ns = match u.switch_began_ns {
                Some(began) => Some(sat_sub(now_ns, began)),
                None => None,
            };
            u.trial_began_ns = Some(now_ns);
            match u.form {
                ActiveForm::Generation | ActiveForm::Recovery(_) => {
                    let mut ri: usize = 0;
                    while ri < prev_recs.len()
                        invariant
                            0 <= ri <= prev_recs@.len(),
                        decreases prev_recs@.len() - ri,
                    {
                        switched_epochs.push((prev_recs[ri], clone_string(&u.target_modules)));
                        ri = ri + 1;
                    }
                }
                ActiveForm::Epoch(mut t) => {
                    target_trial_record = Some((t.plan.epoch, t.generation, clone_opt_string(&t.build)));
                    // The previous epoch is stopped for the trial unless it stays parked or
                    // serves a part of the new requests.
                    if u.rollback_asked.is_none() && !keep_previous_eq(t.plan.keeps, KeepPrevious::Parked)
                        && t.plan.share == WHOLE
                    {
                        t.previous_stopped = true;
                        let mut ni: usize = 0;
                        while ni < u.nodes.len()
                            invariant
                                0 <= ni <= u.nodes@.len(),
                            decreases u.nodes@.len() - ni,
                        {
                            stop_previous.push((clone_string(&u.group), u.nodes[ni].launch));
                            ni = ni + 1;
                        }
                    }
                    u.form = ActiveForm::Epoch(t);
                }
            }
            rollback_asked = u.rollback_asked.take();
            if rollback_asked.is_none() {
                commit_asked = u.commit_asked;
                u.commit_asked = false;
            }
            self.active = Some(u);
        }

        let mut si: usize = 0;
        while si < switched_epochs.len()
            invariant
                0 <= si <= switched_epochs@.len(),
                self.wf(),
                self.continuation.is_none(),
                self.active.is_some(),
                self.active.unwrap().number == old(self).active.unwrap().number,
                self.active.unwrap().stage == Stage::Switching,
                !self.active.unwrap().back,
                self.active.unwrap().switch_began_ns.is_some(),
                self.active.unwrap().trial_began_ns.is_some(),
                match (&old(self).active.unwrap().form, &self.active.unwrap().form) {
                    (ActiveForm::Generation, ActiveForm::Generation) => true,
                    (ActiveForm::Recovery(r1), ActiveForm::Recovery(r2)) => r2.epoch == r1.epoch,
                    (ActiveForm::Epoch(t1), ActiveForm::Epoch(t2)) => t2.plan.epoch == t1.plan.epoch,
                    _ => false,
                },
                self.ended@ == old(self).ended@,
            decreases switched_epochs@.len() - si,
        {
            let epoch = switched_epochs[si].0;
            let target_mods = clone_string(&switched_epochs[si].1);
            if let Some(ridx) = records_find(&self.records, epoch) {
                let mut rec = clone_epoch_record(&self.records[ridx].1);
                let old_mods = rec.modules;
                rec.modules = target_mods;
                rec.previous = Some(old_mods);
                if epoch_status_eq(rec.status, EpochStatus::Serving) {
                    rec.status = EpochStatus::Trial;
                }
                records_insert(&mut self.records, epoch, rec);
            }
            self.emit(Output::EpochSwitched { epoch });
            si = si + 1;
        }
        if let Some((epoch, generation, build)) = target_trial_record {
            if let Some(ridx) = records_find(&self.records, epoch) {
                let mut rec = clone_epoch_record(&self.records[ridx].1);
                rec.status = EpochStatus::Trial;
                records_insert(&mut self.records, epoch, rec);
            }
            self.emit(Output::EpochRecorded {
                epoch,
                status: EpochStatus::Trial,
                generation,
                build,
            });
        }

        self.set_stage_and_emit(Stage::Trial);

        if let Some(failure) = rollback_asked {
            self.roll_back(failure, None, now_ns);
            proof { self.lemma_wf_implies_spec_inv(); }
            return;
        }
        let mut spi: usize = 0;
        while spi < stop_previous.len()
            invariant
                0 <= spi <= stop_previous@.len(),
                self.wf(),
                self.continuation.is_none(),
                self.active.is_some(),
                self.active.unwrap().number == old(self).active.unwrap().number,
                self.active.unwrap().stage == Stage::Trial,
                !self.active.unwrap().back,
                match (&old(self).active.unwrap().form, &self.active.unwrap().form) {
                    (ActiveForm::Generation, ActiveForm::Generation) => true,
                    (ActiveForm::Recovery(r1), ActiveForm::Recovery(r2)) => r2.epoch == r1.epoch,
                    (ActiveForm::Epoch(t1), ActiveForm::Epoch(t2)) => t2.plan.epoch == t1.plan.epoch,
                    _ => false,
                },
                self.ended@ == old(self).ended@,
            decreases stop_previous@.len() - spi,
        {
            let ticket = self.issue();
            self.emit(Output::Stop(Stop {
                ticket,
                group: clone_string(&stop_previous[spi].0),
                launch: stop_previous[spi].1,
            }));
            spi = spi + 1;
        }
        if commit_asked {
            self.commit_trial(now_ns);
        }
        proof { self.lemma_wf_implies_spec_inv(); }
    }

    /// The commit of an update on trial (`Updater.tla` `CommitTrial`). An epoch update commits
    /// with every new request on its targets: a part share becomes whole and the previous epoch
    /// drains first, and a lost target being started again ends first; until then the commit
    /// stays asked and [`Self::progress_trial`] makes it.
    fn commit_trial(&mut self, now_ns: u64)
        requires
            old(self).wf(),
            old(self).continuation.is_none(),
            old(self).active.is_some(),
            old(self).active.unwrap().stage == Stage::Trial,
            !old(self).active.unwrap().back,
        ensures
            final(self).wf(),
            Self::trial_moved(old(self), final(self)),
    {
        let is_epoch = match &self.active {
            Some(u) => match &u.form {
                ActiveForm::Epoch(_) => true,
                ActiveForm::Generation | ActiveForm::Recovery(_) => false,
            },
            None => false,
        };
        if !is_epoch {
            self.committed(now_ns);
            return;
        }
        let mut route: Option<u64> = None;
        if let Some(mut u) = self.active.take() {
            if let ActiveForm::Epoch(mut t) = u.form {
                if t.plan.share != WHOLE {
                    t.plan.share = WHOLE;
                    route = Some(t.plan.epoch);
                }
                u.commit_asked = true;
                u.form = ActiveForm::Epoch(t);
            }
            self.active = Some(u);
        }
        if let Some(epoch) = route {
            self.emit(Output::Route { epoch, share: WHOLE });
        }
        self.progress_trial(now_ns);
    }

    /// What a step of an update on trial (`pre`) may leave (`post`): the same update on trial,
    /// or committed, active while its claims run or ended.
    closed spec fn trial_moved(pre: &Self, post: &Self) -> bool {
        match &pre.active {
            Some(u) => {
                ||| (post.active.is_some()
                    && post.active.unwrap().number == u.number
                    && match (&u.form, &post.active.unwrap().form) {
                        (ActiveForm::Generation, ActiveForm::Generation) => true,
                        (ActiveForm::Recovery(r1), ActiveForm::Recovery(r2)) => r2.epoch == r1.epoch,
                        (ActiveForm::Epoch(t1), ActiveForm::Epoch(t2)) => t2.plan.epoch == t1.plan.epoch,
                        _ => false,
                    }
                    && (post.active.unwrap().stage == Stage::Committed
                        || (post.active.unwrap().stage == Stage::Trial
                            && match &u.form { ActiveForm::Epoch(_) => true, _ => false }))
                    && !post.active.unwrap().back
                    && post.ended@ == pre.ended@)
                ||| (post.active.is_none()
                    && !post.trial_observing
                    && post.continuation.is_none()
                    && post.ended@ == spec_ended_append(pre.ended@, (u.number, Stage::Committed)))
            }
            None => true,
        }
    }

    /// The trial of an epoch update moves on (`Updater.tla` `ProgressTrial`): the previous epoch
    /// drains once the share is whole, is stopped once drained unless it stays parked, and a
    /// commit asked meanwhile is made once it drained and no lost target is being started again.
    fn progress_trial(&mut self, now_ns: u64)
        requires
            old(self).wf(),
            old(self).continuation.is_none(),
            old(self).active.is_some(),
            old(self).active.unwrap().stage == Stage::Trial,
            !old(self).active.unwrap().back,
            match &old(self).active.unwrap().form { ActiveForm::Epoch(_) => true, _ => false },
        ensures
            final(self).wf(),
            Self::trial_moved(old(self), final(self)),
    {
        let mut drain_cmds: Vec<(String, u64, u64, u64, bool, bool, bool)> = Vec::new();
        let mut stop_previous: Vec<(String, u64)> = Vec::new();
        let mut commit = false;
        if let Some(mut u) = self.active.take() {
            if let ActiveForm::Epoch(mut t) = u.form {
                if !t.draining && t.plan.share == WHOLE {
                    t.draining = true;
                    let mut index: usize = 0;
                    while index < u.nodes.len()
                        invariant
                            0 <= index <= u.nodes@.len(),
                        decreases u.nodes@.len() - index,
                    {
                        if !idx_set_contains(&t.drained, index) {
                            let node = &u.nodes[index];
                            let shrink = drains_across(node, t.targets.as_slice(), t.plan.target_layouts.as_slice());
                            // A target that holds its pages in other regions imports a migrated
                            // request's lent pages, unless it recomputes them.
                            let lend = shrink && !t.plan.recompute;
                            drain_cmds.push((
                                clone_string(&node.host),
                                node.launch,
                                node.epoch,
                                t.plan.drain_ms,
                                shrink,
                                lend,
                                t.plan.complete,
                            ));
                        }
                        index = index + 1;
                    }
                }
                let drained = t.draining && t.drained.len() == u.nodes.len();
                if drained && !t.previous_stopped && !keep_previous_eq(t.plan.keeps, KeepPrevious::Parked) {
                    t.previous_stopped = true;
                    let mut ni: usize = 0;
                    while ni < u.nodes.len()
                        invariant
                            0 <= ni <= u.nodes@.len(),
                        decreases u.nodes@.len() - ni,
                    {
                        stop_previous.push((clone_string(&u.group), u.nodes[ni].launch));
                        ni = ni + 1;
                    }
                }
                commit = drained && u.commit_asked && t.relaunching.len() == 0;
                if commit {
                    u.commit_asked = false;
                }
                u.form = ActiveForm::Epoch(t);
            }
            self.active = Some(u);
        }
        let mut di: usize = 0;
        while di < drain_cmds.len()
            invariant
                0 <= di <= drain_cmds@.len(),
                self.wf(),
                self.continuation.is_none(),
                self.active.is_some(),
                self.active.unwrap().number == old(self).active.unwrap().number,
                self.active.unwrap().stage == Stage::Trial,
                !self.active.unwrap().back,
                match (&old(self).active.unwrap().form, &self.active.unwrap().form) {
                    (ActiveForm::Generation, ActiveForm::Generation) => true,
                    (ActiveForm::Recovery(r1), ActiveForm::Recovery(r2)) => r2.epoch == r1.epoch,
                    (ActiveForm::Epoch(t1), ActiveForm::Epoch(t2)) => t2.plan.epoch == t1.plan.epoch,
                    _ => false,
                },
                self.ended@ == old(self).ended@,
            decreases drain_cmds@.len() - di,
        {
            let (ref host, launch, epoch, deadline_ms, shrink, lend, complete) = drain_cmds[di];
            self.emit(Output::Command(Command {
                host: clone_string(host),
                launch,
                command: EngineCommand::Drain {
                    epoch,
                    deadline_ms,
                    shrink,
                    lend,
                    complete,
                },
            }));
            di = di + 1;
        }
        let mut spi: usize = 0;
        while spi < stop_previous.len()
            invariant
                0 <= spi <= stop_previous@.len(),
                self.wf(),
                self.continuation.is_none(),
                self.active.is_some(),
                self.active.unwrap().number == old(self).active.unwrap().number,
                self.active.unwrap().stage == Stage::Trial,
                !self.active.unwrap().back,
                match (&old(self).active.unwrap().form, &self.active.unwrap().form) {
                    (ActiveForm::Generation, ActiveForm::Generation) => true,
                    (ActiveForm::Recovery(r1), ActiveForm::Recovery(r2)) => r2.epoch == r1.epoch,
                    (ActiveForm::Epoch(t1), ActiveForm::Epoch(t2)) => t2.plan.epoch == t1.plan.epoch,
                    _ => false,
                },
                self.ended@ == old(self).ended@,
            decreases stop_previous@.len() - spi,
        {
            let ticket = self.issue();
            self.emit(Output::Stop(Stop {
                ticket,
                group: clone_string(&stop_previous[spi].0),
                launch: stop_previous[spi].1,
            }));
            spi = spi + 1;
        }
        if commit {
            self.committed(now_ns);
        }
    }

    fn committed(&mut self, now_ns: u64)
        requires
            old(self).wf(),
            old(self).continuation.is_none(),
            old(self).active.is_some(),
            old(self).active.unwrap().stage == Stage::Trial,
            !old(self).active.unwrap().back,
        ensures
            final(self).wf(),
            match &old(self).active {
                Some(u) => {
                    ||| (final(self).active.is_some()
                        && final(self).active.unwrap().number == u.number
                        && match (&u.form, &final(self).active.unwrap().form) {
                            (ActiveForm::Generation, ActiveForm::Generation) => true,
                            (ActiveForm::Recovery(r1), ActiveForm::Recovery(r2)) => r2.epoch == r1.epoch,
                            (ActiveForm::Epoch(t1), ActiveForm::Epoch(t2)) => t2.plan.epoch == t1.plan.epoch,
                            _ => false,
                        }
                        && final(self).active.unwrap().stage == Stage::Committed
                        && !final(self).active.unwrap().back
                        && final(self).ended@ == old(self).ended@)
                    ||| (final(self).active.is_none()
                        && !final(self).trial_observing
                        && final(self).continuation.is_none()
                        && final(self).ended@ == spec_ended_append(old(self).ended@, (u.number, Stage::Committed)))
                }
                None => true,
            },
    {
        let prev_recs = match &self.active {
            Some(u) => self.previous_records(u),
            None => Vec::new(),
        };
        let is_gen = match &self.active {
            Some(u) => match &u.form {
                ActiveForm::Generation | ActiveForm::Recovery(_) => true,
                ActiveForm::Epoch(_) => false,
            },
            None => return,
        };
        if is_gen {
            let mut ri: usize = 0;
            while ri < prev_recs.len()
                invariant
                    0 <= ri <= prev_recs@.len(),
                    self.wf(),
                    self.continuation.is_none(),
                    self.active.is_some(),
                    self.active.unwrap().number == old(self).active.unwrap().number,
                    self.active.unwrap().stage == Stage::Trial,
                    !self.active.unwrap().back,
                    match &self.active.unwrap().form { ActiveForm::Generation => true, _ => false },
                    self.ended@ == old(self).ended@,
                decreases prev_recs@.len() - ri,
            {
                let epoch = prev_recs[ri];
                if let Some(ridx) = records_find(&self.records, epoch) {
                    let mut rec = clone_epoch_record(&self.records[ridx].1);
                    rec.previous = None;
                    rec.status = EpochStatus::Serving;
                    records_insert(&mut self.records, epoch, rec);
                }
                self.emit(Output::EpochCommitted { epoch });
                ri = ri + 1;
            }
            self.set_stage_and_emit(Stage::Committed);
            let nodes = match &self.active {
                Some(u) => clone_nodes(u.nodes.as_slice()),
                None => Vec::new(),
            };
            let update = match &self.active {
                Some(u) => u.number,
                None => 0,
            };
            let mut ni: usize = 0;
            while ni < nodes.len()
                invariant
                    0 <= ni <= nodes@.len(),
                    self.queue_wf(),
                    records_wf(self.records@),
                    unavail_wf(self.unavailable@),
                    self.ended@ == old(self).ended@,
                    forall|i: int| 0 <= i < self.ended@.len() ==> (#[trigger] self.ended@[i]).1.spec_ended(),
                    self.continuation.is_none(),
                    self.active.is_some(),
                    self.active.unwrap().number == old(self).active.unwrap().number,
                    self.active.unwrap().stage == Stage::Committed,
                    !self.active.unwrap().back,
                    idx_set_wf(self.active.unwrap().acknowledged@, self.active.unwrap().nodes@.len()),
                    match &self.active.unwrap().form { ActiveForm::Generation => true, _ => false },
                decreases nodes@.len() - ni,
            {
                self.emit(Output::Command(Command {
                    host: clone_string(&nodes[ni].host),
                    launch: nodes[ni].launch,
                    command: EngineCommand::Commit { update },
                }));
                ni = ni + 1;
            }
            self.finish_if_ended(now_ns);
            return;
        }

        let (epoch, generation, build, targets, hosts, group, stop_nodes, released_hosts, claim_steps) = match &self.active {
            Some(u) => match &u.form {
                ActiveForm::Epoch(t) => {
                    let epoch = t.plan.epoch;
                    let generation = t.generation;
                    let build = clone_opt_string(&t.build);
                    let targets = clone_nodes(t.targets.as_slice());
                    let hosts = Self::hosts(u);
                    let group = clone_string(&u.group);
                    let mut stop_nodes: Vec<u64> = Vec::new();
                    let mut ni: usize = 0;
                    while ni < u.nodes.len()
                        invariant
                            0 <= ni <= u.nodes@.len(),
                        decreases u.nodes@.len() - ni,
                    {
                        stop_nodes.push(u.nodes[ni].launch);
                        ni = ni + 1;
                    }
                    let released_hosts = Self::node_hosts(u.nodes.as_slice());
                    let prev_epochs = Self::previous_epochs(u);
                    let mut retired: Vec<u64> = Vec::new();
                    let mut shared: Vec<u64> = Vec::new();
                    let mut pi: usize = 0;
                    while pi < prev_epochs.len()
                        invariant
                            0 <= pi <= prev_epochs@.len(),
                        decreases prev_epochs@.len() - pi,
                    {
                        let pe = prev_epochs[pi];
                        if Self::bystanders_of(u, pe).is_empty() {
                            retired.push(pe);
                        } else {
                            shared.push(pe);
                        }
                        pi = pi + 1;
                    }
                    let mut steps = Self::build_claim_steps(
                        hosts.as_slice(),
                        epoch,
                        targets.as_slice(),
                        retired.as_slice(),
                        &[],
                        0,
                    );
                    let mut si: usize = 0;
                    while si < shared.len()
                        invariant
                            0 <= si <= shared@.len(),
                        decreases shared@.len() - si,
                    {
                        let prev = shared[si];
                        let mut moved: Vec<Node> = Vec::new();
                        let mut mi: usize = 0;
                        while mi < u.nodes.len()
                            invariant
                                0 <= mi <= u.nodes@.len(),
                            decreases u.nodes@.len() - mi,
                        {
                            if u.nodes[mi].epoch == prev {
                                moved.push(clone_node(&u.nodes[mi]));
                            }
                            mi = mi + 1;
                        }
                        let staying = Self::bystanders_of(u, prev);
                        let rel_steps = Self::build_claim_steps(
                            hosts.as_slice(),
                            prev,
                            staying.as_slice(),
                            &[],
                            moved.as_slice(),
                            si + 1,
                        );
                        Self::append_claim_steps(&mut steps, rel_steps);
                        si = si + 1;
                    }
                    (
                        epoch,
                        generation,
                        build,
                        targets,
                        hosts,
                        group,
                        stop_nodes,
                        released_hosts,
                        steps,
                    )
                }
                ActiveForm::Generation | ActiveForm::Recovery(_) => return,
            },
            None => return,
        };

        if let Some(ridx) = records_find(&self.records, epoch) {
            let mut rec = clone_epoch_record(&self.records[ridx].1);
            rec.status = EpochStatus::Serving;
            records_insert(&mut self.records, epoch, rec);
        }
        self.emit(Output::EpochRecorded {
            epoch,
            status: EpochStatus::Serving,
            generation,
            build,
        });
        self.set_stage_and_emit(Stage::Committed);
        let mut hi: usize = 0;
        while hi < hosts.len()
            invariant
                0 <= hi <= hosts@.len(),
                self.claim_ready_wf(&ClaimFinish::Commit {
                    released_hosts,
                    targets,
                    now_ns,
                }),
                self.active.unwrap().number == old(self).active.unwrap().number,
                match (&old(self).active.unwrap().form, &self.active.unwrap().form) {
                    (ActiveForm::Epoch(t1), ActiveForm::Epoch(t2)) => t2.plan.epoch == t1.plan.epoch,
                    _ => false,
                },
                self.ended@ == old(self).ended@,
            decreases hosts@.len() - hi,
        {
            let ticket = self.issue();
            self.emit(Output::Publish(Publish {
                ticket,
                host: clone_string(&hosts[hi]),
                epoch,
            }));
            hi = hi + 1;
        }
        let mut sni: usize = 0;
        while sni < stop_nodes.len()
            invariant
                0 <= sni <= stop_nodes@.len(),
                self.claim_ready_wf(&ClaimFinish::Commit {
                    released_hosts,
                    targets,
                    now_ns,
                }),
                self.active.unwrap().number == old(self).active.unwrap().number,
                match (&old(self).active.unwrap().form, &self.active.unwrap().form) {
                    (ActiveForm::Epoch(t1), ActiveForm::Epoch(t2)) => t2.plan.epoch == t1.plan.epoch,
                    _ => false,
                },
                self.ended@ == old(self).ended@,
            decreases stop_nodes@.len() - sni,
        {
            let ticket = self.issue();
            self.emit(Output::Stop(Stop {
                ticket,
                group: clone_string(&group),
                launch: stop_nodes[sni],
            }));
            sni = sni + 1;
        }
        // The previous epoch's storage is reclaimed once its engines are proven ended.
        self.start_claim_seq(
            claim_steps,
            ClaimFinish::Commit {
                released_hosts,
                targets,
                now_ns,
            },
            stop_nodes,
        );
    }

    fn progress_rollback(&mut self, now_ns: u64)
        requires
            old(self).wf(),
            old(self).continuation.is_none(),
            old(self).active.is_some(),
            old(self).active.unwrap().stage == Stage::Switching,
            old(self).active.unwrap().back,
        ensures
            final(self).wf(),
            match &old(self).active {
                Some(u) => {
                    ||| (final(self).active.is_some()
                        && final(self).active.unwrap().number == u.number
                        && match (&u.form, &final(self).active.unwrap().form) {
                            (ActiveForm::Generation, ActiveForm::Generation) => true,
                            (ActiveForm::Recovery(r1), ActiveForm::Recovery(r2)) => r2.epoch == r1.epoch,
                            (ActiveForm::Epoch(t1), ActiveForm::Epoch(t2)) => t2.plan.epoch == t1.plan.epoch,
                            _ => false,
                        }
                        && final(self).active.unwrap().back
                        && final(self).ended@ == old(self).ended@)
                    ||| (final(self).active.is_none()
                        && !final(self).trial_observing
                        && final(self).continuation.is_none()
                        && final(self).ended@ == spec_ended_append(old(self).ended@, (u.number, Stage::RolledBack)))
                }
                None => true,
            },
    {
        let all_serve = match &self.active {
            Some(u) => u.acknowledged.len() == u.nodes.len(),
            None => false,
        };
        if !all_serve {
            return;
        }
        let is_gen = match &self.active {
            Some(u) => match &u.form {
                ActiveForm::Generation | ActiveForm::Recovery(_) => true,
                ActiveForm::Epoch(_) => false,
            },
            None => return,
        };
        if is_gen {
            let trial_began = match &self.active {
                Some(u) => u.trial_began_ns.is_some(),
                None => false,
            };
            if trial_began {
                let prev_recs = match &self.active {
                    Some(u) => self.previous_records(u),
                    None => Vec::new(),
                };
                let mut ri: usize = 0;
                while ri < prev_recs.len()
                    invariant
                        0 <= ri <= prev_recs@.len(),
                        self.wf(),
                        self.continuation.is_none(),
                        self.active.is_some(),
                        self.active.unwrap().number == old(self).active.unwrap().number,
                        self.active.unwrap().stage == Stage::Switching,
                        self.active.unwrap().back,
                        match &self.active.unwrap().form { ActiveForm::Generation => true, _ => false },
                        self.ended@ == old(self).ended@,
                    decreases prev_recs@.len() - ri,
                {
                    let epoch = prev_recs[ri];
                    if let Some(ridx) = records_find(&self.records, epoch) {
                        let mut rec = clone_epoch_record(&self.records[ridx].1);
                        if let Some(prev) = rec.previous.take() {
                            rec.modules = prev;
                        }
                        rec.status = EpochStatus::Serving;
                        records_insert(&mut self.records, epoch, rec);
                    }
                    self.emit(Output::EpochRolledBack { epoch });
                    ri = ri + 1;
                }
            }
            self.set_stage_and_emit(Stage::RolledBack);
            self.finish_if_ended(now_ns);
            return;
        }

        let mut drain_targets: Vec<(String, u64, u64, u64, bool, bool, bool)> = Vec::new();
        let mut all_left = false;
        if let Some(mut u) = self.active.take() {
            if let ActiveForm::Epoch(mut t) = u.form {
                if !t.targets_draining {
                    t.targets_draining = true;
                    let mut index: usize = 0;
                    while index < t.targets.len()
                        invariant
                            0 <= index <= t.targets@.len(),
                        decreases t.targets@.len() - index,
                    {
                        if !idx_set_contains(&t.target_left, index) {
                            let target = &t.targets[index];
                            let shrink = grows_across(target, t.targets.as_slice(), u.nodes.as_slice());
                            // The previous epoch, holding its pages in other regions, imports a
                            // migrated request's lent pages, unless it recomputes them.
                            let lend = shrink && !t.plan.recompute;
                            drain_targets.push((
                                clone_string(&target.host),
                                target.launch,
                                t.plan.epoch,
                                t.plan.drain_ms,
                                shrink,
                                lend,
                                t.plan.complete,
                            ));
                        }
                        index = index + 1;
                    }
                }
                // A target being started again ends first: its engine is stopped with the rest.
                all_left = t.target_left.len() == t.targets.len() && t.relaunching.len() == 0;
                u.form = ActiveForm::Epoch(t);
            }
            self.active = Some(u);
        }
        let mut dti: usize = 0;
        while dti < drain_targets.len()
            invariant
                0 <= dti <= drain_targets@.len(),
                self.wf(),
                self.continuation.is_none(),
                self.active.is_some(),
                self.active.unwrap().number == old(self).active.unwrap().number,
                self.active.unwrap().stage == Stage::Switching,
                self.active.unwrap().back,
                match (&old(self).active.unwrap().form, &self.active.unwrap().form) {
                    (ActiveForm::Epoch(t1), ActiveForm::Epoch(t2)) => t2.plan.epoch == t1.plan.epoch,
                    _ => false,
                },
                self.ended@ == old(self).ended@,
            decreases drain_targets@.len() - dti,
        {
            let (ref host, launch, epoch, deadline_ms, shrink, lend, complete) = drain_targets[dti];
            self.emit(Output::Command(Command {
                host: clone_string(host),
                launch,
                command: EngineCommand::Drain {
                    epoch,
                    deadline_ms,
                    shrink,
                    lend,
                    complete,
                },
            }));
            dti = dti + 1;
        }
        if !all_left {
            return;
        }

        let mut extracted: Option<(String, Vec<u64>, Vec<u64>, Vec<String>)> = None;
        if let Some(mut u) = self.active.take() {
            if let ActiveForm::Epoch(mut t) = u.form {
                t.retire.push(t.plan.epoch);
                let retire = clone_u64_vec(t.retire.as_slice());
                t.retire.clear();
                let released = Self::node_hosts(t.targets.as_slice());
                let mut stops: Vec<u64> = Vec::new();
                let mut ti: usize = 0;
                while ti < t.targets.len()
                    invariant
                        0 <= ti <= t.targets@.len(),
                    decreases t.targets@.len() - ti,
                {
                    stops.push(t.targets[ti].launch);
                    ti = ti + 1;
                }
                extracted = Some((clone_string(&u.group), stops, retire, released));
                u.form = ActiveForm::Epoch(t);
            }
            self.active = Some(u);
        }
        let (group, stop_launches, retire, released_hosts) = match extracted {
            Some(v) => v,
            None => return,
        };
        let mut sli: usize = 0;
        while sli < stop_launches.len()
            invariant
                0 <= sli <= stop_launches@.len(),
                self.wf(),
                self.continuation.is_none(),
                self.active.is_some(),
                self.active.unwrap().number == old(self).active.unwrap().number,
                self.active.unwrap().stage == Stage::Switching,
                self.active.unwrap().back,
                match (&old(self).active.unwrap().form, &self.active.unwrap().form) {
                    (ActiveForm::Epoch(t1), ActiveForm::Epoch(t2)) => t2.plan.epoch == t1.plan.epoch,
                    _ => false,
                },
                self.ended@ == old(self).ended@,
            decreases stop_launches@.len() - sli,
        {
            let ticket = self.issue();
            self.emit(Output::Stop(Stop {
                ticket,
                group: clone_string(&group),
                launch: stop_launches[sli],
            }));
            sli = sli + 1;
        }
        // The target epoch's storage is reclaimed once its targets are proven ended.
        let steps = self.retire_everywhere_steps(retire.as_slice());
        self.start_claim_seq(
            steps,
            ClaimFinish::Rollback {
                released_hosts,
                now_ns,
            },
            stop_launches,
        );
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
        // A recovery moves on by the ends of its own effects alone.
        match input {
            Input::Adopt { .. } => spec_updater_adopt(pre, post),
            Input::Done { .. } => spec_updater_recovery_done(pre, post),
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
            if pre.active.is_some() {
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
    }
}

/// The identity `output` carries when it is an effect whose end the updater awaits; `None` for a
/// command, whose undelivery is checked against the update's engines instead, and for records
/// and notices.
pub closed spec fn spec_ticket(output: Output) -> Option<Ticket> {
    match output {
        Output::CopySource(e) => Some(e.ticket),
        Output::Spawn(e) => Some(e.ticket),
        Output::Stop(e) => Some(e.ticket),
        Output::Claim(e) => Some(e.ticket),
        Output::Publish(e) => Some(e.ticket),
        Output::KeepWeights(e) => Some(e.ticket),
        Output::Relaunch(e) => Some(e.ticket),
        Output::Revoke(e) => Some(e.ticket),
        Output::AskRoom(e) => Some(e.ticket),
        Output::Program(e) => Some(e.ticket),
        Output::Restart(e) => Some(e.ticket),
        _ => None,
    }
}

/// Whether the updater will take the end of `output`, the identities it awaits being `asked`.
pub closed spec fn spec_asked_for(output: Output, asked: Seq<Ticket>) -> bool {
    match spec_ticket(output) {
        Some(ticket) => asked.contains(ticket),
        None => true,
    }
}

/// Whether `done` answers an effect the updater asked for and has not taken the end of: its
/// identity is among `asked`, or it is a command's undelivery, which carries none.
pub closed spec fn spec_answers(done: Done, asked: Seq<Ticket>) -> bool {
    match done.effect {
        Effect::Command { .. } => true,
        _ => asked.contains(done.ticket),
    }
}

impl Updater {
    /// Projection of the updater onto its TLA+ abstract view [`SpecUpdater`].
    pub closed spec fn spec_view(&self) -> SpecUpdater {
        self.phases.spec_view()
    }

    /// The outputs the updater gave that the backend has not taken, oldest first.
    pub closed spec fn spec_outputs(&self) -> Seq<Output> {
        self.outputs.view()
    }

    /// The identities of the effects whose end the updater awaits.
    pub closed spec fn spec_asked(&self) -> Seq<Ticket> {
        self.phases.asked@
    }

    /// The responses taken that answered nothing the updater asked for.
    pub closed spec fn spec_refused(&self) -> u64 {
        self.refused
    }

    /// Structural invariant: the phase machine's, and no output held back between two inputs.
    pub closed spec fn wf(&self) -> bool {
        &&& self.phases.wf()
        &&& self.phases.outputs.view().len() == 0
        &&& self.outputs.wf()
    }

    /// Creates an idle updater with no recorded epochs or active update.
    pub fn new() -> (res: Self)
        ensures
            res.wf(),
            res.spec_view() == spec_updater_init(),
            res.spec_outputs().len() == 0,
    {
        Self {
            phases: Phases::new(),
            outputs: FifoQueue::new(),
            refused: 0,
        }
    }

    /// The responses taken that answered nothing the updater asked for: a recorded trace replayed
    /// out of order, or a response to an effect whose end was taken already.
    pub fn refusals(&self) -> u64 {
        self.refused
    }

    /// Whether an update is currently in flight.
    pub fn is_active(&self) -> (res: bool)
        ensures
            res == self.spec_view().active.is_some(),
    {
        self.phases.is_active()
    }

    /// Active `(number, stage)` when an update is in flight.
    pub fn in_flight(&self) -> Option<(u64, Stage)> {
        self.phases.in_flight()
    }

    /// Whether trial threshold observation is currently armed.
    pub fn trial_observing(&self) -> bool {
        self.phases.trial_observing()
    }

    /// Stage of update `number` (in-flight or recently ended).
    pub fn stage_of(&self, number: u64) -> Option<Stage> {
        self.phases.stage_of(number)
    }

    /// Every completed update as `(number, stage)`, oldest first.
    pub fn ended_updates(&self) -> &[(u64, Stage)] {
        self.phases.ended_updates()
    }

    /// Monotonic deadline (`now_ns`) at which update `number`'s trial ends and auto-commits.
    pub fn trial_ends_ns(&self, number: u64) -> Option<u64> {
        self.phases.trial_ends_ns(number)
    }

    /// Whether a commit call would currently be accepted (`Preparing`, forward `Switching`, or `Trial`).
    pub fn can_commit(&self) -> bool {
        self.phases.can_commit()
    }

    /// Monotonic time (`now_ns`) when the active update entered `Switching`, if it stands on `Trial`.
    pub fn trial_switch_began_ns(&self) -> Option<u64> {
        self.phases.trial_switch_began_ns()
    }

    /// Epochs queued for retirement by the next epoch update.
    pub fn retiring(&self) -> &[u64] {
        self.phases.retiring()
    }

    /// Unavailable mark for `digest`, if any.
    pub fn unavailable(&self, digest: &str) -> Option<&UnavailableMark> {
        self.phases.unavailable(digest)
    }

    /// Structural invariant check verified by the shared [`crate::harness`] after every step.
    ///
    /// # Errors
    ///
    /// Describes the first invariant violation found.
    pub fn check(&self) -> (res: Result<(), String>)
        requires
            self.wf(),
        ensures
            res is Ok,
    {
        self.phases.check()
    }

    /// Snapshot of the currently active update for reports and diagnostics.
    pub fn snapshot(&self) -> Option<UpdateSnapshot>
        requires
            self.wf(),
    {
        self.phases.snapshot()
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
            if pre.spec_view().active.is_some() {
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
            Input::Done { done, .. } => self.phases.awaits(done),
            _ => true,
        };
        if !answered {
            // A response to nothing the updater asked for: counted, and nothing else changes.
            self.refused = sat_add(self.refused, 1);
            proof {
                self.phases.lemma_wf_implies_spec_inv();
                lemma_same_or_settled_refl(self.phases.spec_view());
                let outputs = self.outputs.view();
                assert(outputs.subrange(0, outputs.len() as int) =~= outputs);
            }
            return;
        }
        let ghost before = self.outputs.view();
        self.phases.step(input);
        let ghost view = self.phases.spec_view();
        let ghost emitted = self.phases.outputs.view();
        let count = self.phases.outputs.len();
        let mut moved: usize = 0;
        while moved < count
            invariant
                count == emitted.len(),
                self.phases.wf(),
                self.outputs.wf(),
                self.phases.spec_view() == view,
                moved <= emitted.len(),
                self.phases.outputs.view() =~= emitted.subrange(moved as int, emitted.len() as int),
                self.outputs.view() =~= before + emitted.subrange(0, moved as int),
                forall|k: int| 0 <= k < emitted.len()
                    ==> spec_asked_for(#[trigger] emitted[k], self.phases.asked@),
                self.refused == old(self).refused,
            decreases emitted.len() - moved,
        {
            let ghost queue = self.phases.outputs.view();
            proof {
                assert(queue.len() > 0);
                assert(queue[0] == emitted[moved as int]);
            }
            // The queue holds `emitted[moved..]`, so the pop always takes `emitted[moved]`.
            let popped = self.phases.outputs.pop_front();
            proof { assert(popped.is_some()); }
            if let Some(output) = popped {
                self.outputs.push_back(output);
                moved = moved + 1;
                proof {
                    let rest = self.phases.outputs.view();
                    assert(rest =~= emitted.subrange(moved as int, emitted.len() as int));
                    assert forall|i: int| 0 <= i < rest.len()
                        implies spec_asked_for(#[trigger] rest[i], self.phases.asked@) by {
                        assert(rest[i] == emitted[moved + i]);
                    };
                    assert(self.outputs.view() =~= before + emitted.subrange(0, moved as int));
                }
            }
        }
        proof {
            assert(moved == emitted.len());
            assert(self.outputs.view() =~= before + emitted);
            assert(self.outputs.view().subrange(0, before.len() as int) =~= before);
            assert forall|k: int| before.len() <= k < self.outputs.view().len()
                implies spec_asked_for(#[trigger] self.outputs.view()[k], self.phases.asked@) by {
                assert(self.outputs.view()[k] == emitted[k - before.len()]);
            };
        }
    }

    fn next(&mut self) -> Option<Output> {
        self.outputs.pop_front()
    }
}

} // verus!
