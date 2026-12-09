//! Program updates: building, installing and switching a program on every replica, and
//! restoring the previous one when the update rolls back.

// The transitions' imports, the updater's types and its specification.
use super::*;

verus! {

type PendingPrograms = Vec<(Ticket, usize, bool)>;

impl Updater {
    /// The replicas of `nodes`: each engine holding its world's first rank, by host and launch,
    /// in the nodes' order.
    pub(super) fn program_replicas(nodes: &[Node]) -> Vec<(String, u64)> {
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
    pub(super) fn start_program(&mut self)
        requires
            old(self).wf(),
            old(self).continuation.is_none(),
            old(self).active.is_some(),
            old(self).active.unwrap().stage == Stage::Preparing,
            !old(self).active.unwrap().back,
            match &old(self).active.unwrap().form { ActiveForm::Generation => true, _ => false },
            old(self).active.unwrap().program.is_some(),
        ensures
            Self::step_wf(*old(self), *final(self)),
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
    pub(super) fn take_pending(pending: &[(Ticket, usize, bool)], ticket: Ticket)
        -> (Option<(usize, bool)>, PendingPrograms)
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
    pub(super) fn program_others(u: &ActiveUpdate, index: usize) -> Vec<usize> {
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
    pub(super) fn program_replica(u: &ActiveUpdate, index: usize) -> Option<(String, u64)> {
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
    pub(super) fn mark_swapped(&mut self, index: usize, swapped: bool)
        requires
            old(self).wf(),
        ensures
            Self::step_wf(*old(self), *final(self)),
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
    pub(super) fn swapped_but(swapped: &[usize], index: usize, add: bool) -> Vec<usize> {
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
    pub(super) fn switch_program_records(&mut self, now_ns: u64)
        requires
            old(self).wf(),
            old(self).active.is_some(),
            old(self).active.unwrap().stage == Stage::Preparing,
            !old(self).active.unwrap().back,
            match &old(self).active.unwrap().form { ActiveForm::Generation => true, _ => false },
        ensures
            Self::step_wf(*old(self), *final(self)),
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
        self.record_epochs_switched(epochs.as_slice(), &modules);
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
    pub(super) fn commit_program(&mut self, now_ns: u64)
        requires
            old(self).wf(),
            old(self).continuation.is_none(),
            old(self).active.is_some(),
            old(self).active.unwrap().stage == Stage::Preparing
                || old(self).active.unwrap().stage == Stage::Switching,
            !old(self).active.unwrap().back,
            match &old(self).active.unwrap().form { ActiveForm::Generation => true, _ => false },
        ensures
            Self::step_wf(*old(self), *final(self)),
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
        self.record_epochs_committed(epochs.as_slice());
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
                Self::step_wf(*old(self), *self),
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
    pub(super) fn program_rolled_back(&mut self, now_ns: u64)
        requires
            old(self).wf(),
            old(self).continuation.is_none(),
            old(self).active.is_some(),
            old(self).active.unwrap().stage == Stage::Switching,
            old(self).active.unwrap().back,
            match &old(self).active.unwrap().form { ActiveForm::Generation => true, _ => false },
        ensures
            Self::step_wf(*old(self), *final(self)),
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
            self.record_epochs_rolled_back(epochs.as_slice());
        }
        self.set_stage_and_emit(Stage::RolledBack);
        self.finish_if_ended(now_ns);
    }

    /// Takes the program update back for `failure`: every replica executing the target's
    /// program is restored to the serving one, beside the program effects `rest` still in flight.
    pub(super) fn program_roll_back(&mut self, failure: Failure, rest: Vec<(Ticket, usize, bool)>, now_ns: u64)
        requires
            old(self).wf(),
            old(self).active.is_some(),
            old(self).active.unwrap().stage == Stage::Switching,
            !old(self).active.unwrap().back,
            old(self).active.unwrap().switch_began_ns.is_some(),
            match &old(self).active.unwrap().form { ActiveForm::Generation => true, _ => false },
            old(self).active.unwrap().program.is_some(),
        ensures
            Self::step_wf(*old(self), *final(self)),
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
                Self::step_wf(*old(self), *self),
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
    pub(super) fn program_done(&mut self, ticket: Ticket, outcome: Outcome, now_ns: u64)
        requires
            old(self).wf(),
        ensures
            Self::step_wf(*old(self), *final(self)),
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
            self.program_restore_done((index, restore), rest, ok, launch, reason, now_ns);
        }
    }

    /// The first replica executes the target's program: the serving epochs' records state it,
    /// and every other replica installs the modules the first built; with none, the update is
    /// committed.
    pub(super) fn program_built(&mut self, index: usize, rest: Vec<(Ticket, usize, bool)>, now_ns: u64)
        requires
            old(self).wf(),
            old(self).active.is_some(),
            old(self).active.unwrap().stage == Stage::Preparing,
            !old(self).active.unwrap().back,
            match &old(self).active.unwrap().form { ActiveForm::Generation => true, _ => false },
            old(self).active.unwrap().program.is_some(),
        ensures
            Self::step_wf(*old(self), *final(self)),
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
                Self::step_wf(*old(self), *self),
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
    pub(super) fn program_declined(&mut self)
        requires
            old(self).wf(),
            old(self).active.is_some(),
            old(self).active.unwrap().stage == Stage::Preparing,
            !old(self).active.unwrap().back,
            match &old(self).active.unwrap().form { ActiveForm::Generation => true, _ => false },
        ensures
            Self::step_wf(*old(self), *final(self)),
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
    pub(super) fn program_unbuilt(&mut self, launch: u64, reason: String, rest: Vec<(Ticket, usize, bool)>, now_ns: u64)
        requires
            old(self).wf(),
            old(self).active.is_some(),
            old(self).active.unwrap().stage == Stage::Preparing,
            !old(self).active.unwrap().back,
            match &old(self).active.unwrap().form { ActiveForm::Generation => true, _ => false },
            old(self).active.unwrap().program.is_some(),
        ensures
            Self::step_wf(*old(self), *final(self)),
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
    pub(super) fn program_installed(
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
            Self::step_wf(*old(self), *final(self)),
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
            return;
        }
        if rest.len() == 0 {
            self.continuation = None;
            self.commit_program(now_ns);
        } else {
            self.continuation = Some(Continuation::Programs { pending: rest });
        }
        proof { self.lemma_wf_implies_spec_inv(); }
    }

    /// Appends a failed-restore diagnostic to the active update's failure reason without
    /// altering any structural or specification field.
    fn append_program_kept_failure(&mut self, launch: u64, reason: String)
        requires
            old(self).wf(),
        ensures
            Self::step_wf(*old(self), *final(self)),
            final(self).spec_view() == old(self).spec_view(),
            final(self).continuation == old(self).continuation,
            final(self).active.is_some() == old(self).active.is_some(),
            old(self).active.is_some() ==> {
                &&& final(self).active.unwrap().number == old(self).active.unwrap().number
                &&& final(self).active.unwrap().stage == old(self).active.unwrap().stage
                &&& final(self).active.unwrap().back == old(self).active.unwrap().back
                &&& final(self).active.unwrap().form == old(self).active.unwrap().form
                &&& final(self).active.unwrap().program.is_some() == old(self).active.unwrap().program.is_some()
            },
    {
        if let Some(mut u) = self.active.take() {
            if let Some(mut failure) = u.failure.take() {
                failure.reason.push_str(fmt_program_kept(launch, reason.as_str()).as_str());
                u.failure = Some(failure);
            }
            self.active = Some(u);
        }
        proof { self.lemma_wf_implies_spec_inv(); }
    }

    /// Updates `swapped` / failure / pending restores for a single program-restore completion
    /// while preserving `wf` and `spec_view`, isolating the per-branch state edits from
    /// settlement in [`Self::program_restore_done`].
    fn record_program_restore_step(
        &mut self,
        index: usize,
        restore: bool,
        mut pending: Vec<(Ticket, usize, bool)>,
        ok: bool,
        launch: u64,
        reason: String,
    ) -> (res: Vec<(Ticket, usize, bool)>)
        requires
            old(self).wf(),
            old(self).active.is_some(),
            old(self).active.unwrap().program.is_some(),
            match &old(self).active.unwrap().form { ActiveForm::Generation => true, _ => false },
        ensures
            Self::step_wf(*old(self), *final(self)),
            final(self).spec_view() == old(self).spec_view(),
            final(self).continuation == old(self).continuation,
            final(self).active.is_some(),
            final(self).active.unwrap().number == old(self).active.unwrap().number,
            final(self).active.unwrap().stage == old(self).active.unwrap().stage,
            final(self).active.unwrap().back == old(self).active.unwrap().back,
            final(self).active.unwrap().form == old(self).active.unwrap().form,
            final(self).active.unwrap().program.is_some(),
    {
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
                self.append_program_kept_failure(launch, reason);
            }
        }
        pending
    }

    /// A program effect of a program update going back ended: a replica that took the target's
    /// program is restored, and a restore that did not end in the serving program is reported in
    /// the update's failure. Once none is in flight the update ends: rolled back, or abandoned
    /// when it was abandoned.
    pub(super) fn program_restore_done(
        &mut self,
        entry: (usize, bool),
        rest: PendingPrograms,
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
            Self::step_wf(*old(self), *final(self)),
            spec_updater_same_or_settled(old(self).spec_view(), final(self).spec_view()),
    {
        let (index, restore) = entry;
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
        let pending = self.record_program_restore_step(index, restore, rest, ok, launch, reason);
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
}

} // verus!
