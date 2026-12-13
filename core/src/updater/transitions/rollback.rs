//! Commit and rollback requests, and abandoning or rolling back the update in flight.

// The transitions' imports, the updater's types and its specification.
use super::*;

verus! {

impl Updater {
    pub(super) fn handle_commit(&mut self, now_ns: u64)
        requires
            old(self).wf(),
        ensures
            Self::step_wf(*old(self), *final(self)),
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

    pub(super) fn handle_rollback(&mut self, failure: Failure, now_ns: u64)
        requires
            old(self).wf(),
        ensures
            Self::step_wf(*old(self), *final(self)),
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
            (Stage::Switching, false) | (Stage::Trial, _) => {
                self.roll_back(failure, None, now_ns);
                self.finish_if_ended(now_ns);
            }
            _ => {}
        }
        proof { self.lemma_wf_implies_spec_inv(); }
    }

    pub(super) fn abandon(&mut self, failure: Failure, now_ns: u64)
        requires
            old(self).wf(),
            !old(self).spec_recovering(),
            old(self).active.is_some(),
            !old(self).active.unwrap().back,
            old(self).active.unwrap().stage == Stage::Preparing,
        ensures
            Self::step_wf(*old(self), *final(self)),
            spec_updater_abandon(old(self).spec_view(), final(self).spec_view()),
        decreases 0nat, 5nat,
    {
        let is_gen = match &self.active {
            Some(u) => match &u.form {
                ActiveForm::Generation => true,
                ActiveForm::Epoch(_) | ActiveForm::Recovery(_) => false,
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
                    self.ghost_step_prefix == old(self).ghost_step_prefix,
                    self.refused == old(self).refused,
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
                        untrusted: false,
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
        let emitted = match records_find(&self.records, epoch) {
            Some(ridx) => {
                let mut rec = clone_epoch_record(&self.records[ridx].1);
                rec.status = EpochRecordState::Released;
                let out = clone_epoch_record(&rec);
                records_insert(&mut self.records, epoch, rec);
                out
            }
            None => EpochRecord {
                status: EpochRecordState::Released,
                modules: String::new(),
                previous: None,
                generation,
            },
        };
        self.emit(Output::EpochRecorded {
            epoch,
            record: emitted,
            build,
        });
        let mut li: usize = 0;
        while li < target_launches.len()
            invariant
                0 <= li <= target_launches@.len(),
                self.queue_wf(),
                self.ghost_step_prefix == old(self).ghost_step_prefix,
                self.refused == old(self).refused,
                records_wf(self.records@),
                records_dom(self.records@).contains(epoch),
                unavail_wf(self.unavailable@),
                self.continuation == old(self).continuation,
                self.trial_observing == old(self).trial_observing,
                self.retire == old(self).retire,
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
        self.emit_give_up_targets();
        // The target epoch's storage is reclaimed once its targets are proven ended. With an
        // effect in flight, its end comes first, and the abandon's claims start then.
        if self.continuation.is_none() {
            self.abandon_claims(now_ns);
        }
        proof { self.lemma_wf_implies_spec_inv(); }
    }

    pub(super) fn roll_back(&mut self, failure: Failure, failed: Option<usize>, now_ns: u64)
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
            Self::step_wf(*old(self), *final(self)),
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
                    ActiveForm::Generation => true,
                    ActiveForm::Epoch(_) | ActiveForm::Recovery(_) => false,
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
                ActiveForm::Generation => true,
                ActiveForm::Epoch(_) | ActiveForm::Recovery(_) => false,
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
        let untrusted = match &self.active {
            Some(u) => opt_failure_untrusted(&u.failure),
            None => false,
        };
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
                    Self::step_wf(*old(self), *self),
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
                            untrusted,
                        },
                    }));
                }
                index = index + 1;
            }
        } else {
            let mut still_serving: Vec<usize> = Vec::new();
            let mut promotes: Vec<(String, u64, bool, bool)> = Vec::new();
            let mut stop_failed: Option<(String, u64)> = None;
            let mut record_released: Option<(u64, Option<u64>, Option<String>)> = None;
            // The previous epoch's engines that exited start again, each by an output of its own
            // whose end reports how it went; every other one is parked or serving, and is
            // promoted or keeps serving.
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
                            idx_set_wf(t.relaunch_due@, u.nodes@.len()),
                            forall|k: int| 0 <= k < still_serving@.len() ==> still_serving@[k] < u.nodes@.len(),
                        decreases u.nodes@.len() - index,
                    {
                        if idx_set_contains(&t.previous_exited, index) {
                            let ghost nlen = u.nodes@.len();
                            if idx_set_insert(&mut t.relaunch_due, index, Ghost(nlen)) {
                                let node = &u.nodes[index];
                                relaunches.push((clone_string(&node.host), node.launch, node.head));
                            }
                        } else if !t.draining {
                            still_serving.push(index);
                        } else {
                            // Promote every surviving previous engine once draining has started —
                            // both already-drained (parked) and not-yet-drained engines resume
                            // serving immediately rather than waiting on a stuck drain.
                            let node = &u.nodes[index];
                            promotes.push((
                                clone_string(&node.host),
                                node.launch,
                                t.plan.recompute || untrusted,
                                drains_across(node, t.targets.as_slice(), t.plan.target_layouts.as_slice()),
                            ));
                        }
                        index = index + 1;
                    }
                    u.form = ActiveForm::Epoch(t);
                }
                self.active = Some(u);
            }
            if let Some((epoch, generation, build)) = record_released {
                let emitted = match records_find(&self.records, epoch) {
                    Some(ridx) => {
                        let mut rec = clone_epoch_record(&self.records[ridx].1);
                        rec.status = EpochRecordState::Released;
                        let out = clone_epoch_record(&rec);
                        records_insert(&mut self.records, epoch, rec);
                        out
                    }
                    None => EpochRecord {
                        status: EpochRecordState::Released,
                        modules: String::new(),
                        previous: None,
                        generation,
                    },
                };
                self.emit(Output::EpochRecorded {
                    epoch,
                    record: emitted,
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
                    Self::step_wf(*old(self), *self),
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
                    Self::step_wf(*old(self), *self),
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
                let (ref host, launch, recompute, grow) = promotes[pi];
                self.emit(Output::Command(Command {
                    host: clone_string(host),
                    launch,
                    command: EngineCommand::Promote { recompute, grow },
                }));
                pi = pi + 1;
            }
            let mut si: usize = 0;
            while si < still_serving.len()
                invariant
                    0 <= si <= still_serving@.len(),
                    Self::step_wf(*old(self), *self),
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
        self.emit_give_up_targets();
        self.progress_rollback(now_ns);
        proof { self.lemma_wf_implies_spec_inv(); }
    }
}

} // verus!
