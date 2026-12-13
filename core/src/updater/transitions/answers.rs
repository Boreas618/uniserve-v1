//! The answers to the updater's effects ([`Input::Done`]): each is matched to the ticket that
//! asked for it and advances the part of the update that waited for it.

// The transitions' imports, the updater's types and its specification.
use super::*;

verus! {

impl Updater {
    /// Applies one input the updater accepted, every response to an effect arriving as
    /// [`Input::Done`].
    pub(super) fn step(&mut self, input: Input)
        requires
            old(self).wf(),
            old(self).outputs.view().len() == old(self).ghost_step_prefix@.len(),
            match input {
                Input::Done { done, .. } => spec_answers(done, old(self).asked@),
                _ => true,
            },
        ensures
            Self::step_wf(*old(self), *final(self)),
            spec_updater_step_for_input(old(self).spec_view(), final(self).spec_view(), input),
    {
        match input {
            Input::Adopt {
                records,
                unavailable,
                retire,
                held,
            } => self.adopt(records, unavailable, retire, held),
            Input::Apply { spec, now_ns } => self.apply_update(spec, now_ns),
            Input::Events { events, now_ns } => self.handle_events(events, now_ns),
            Input::Commit { now_ns } => self.handle_commit(now_ns),
            Input::Rollback { failure, now_ns } => self.handle_rollback(failure, now_ns),
            Input::Done { done, now_ns } => self.handle_done(done, now_ns),
            Input::BeginTrial => self.handle_begin_trial(),
            Input::ThresholdFailed {
                update,
                failure,
                now_ns,
            } => self.handle_threshold_failed(update, failure, now_ns),
            Input::Tick { now_ns } => self.handle_tick(now_ns),
            Input::PromoteStandby {
                host,
                group,
                rank,
                launch,
                program,
            } => self.handle_promote_standby(host, group, rank, launch, program),
            Input::Steer {
                recompute,
                share,
                now_ns,
            } => self.steer(recompute, share, now_ns),
            Input::Retain {
                engines,
                ended,
                epochs,
                hosts,
            } => self.retain(engines, ended, epochs, hosts),
            Input::Retire { nodes, hosts } => self.retire_queued(nodes, hosts),
        }
    }

    fn handle_begin_trial(&mut self)
        requires
            old(self).wf(),
        ensures
            Self::step_wf(*old(self), *final(self)),
            spec_updater_recovering(old(self).spec_view()) ==> final(self).spec_view() == old(self).spec_view(),
            !spec_updater_recovering(old(self).spec_view()) ==> spec_updater_begin_trial(old(self).spec_view(), final(self).spec_view()),
    {
        let in_trial = match &self.active {
            Some(u) => stage_eq(u.stage, Stage::Trial),
            None => false,
        };
        if in_trial {
            self.trial_observing = true;
        }
    }

    fn handle_threshold_failed(&mut self, update: u64, failure: Failure, now_ns: u64)
        requires
            old(self).wf(),
        ensures
            Self::step_wf(*old(self), *final(self)),
            spec_updater_recovering(old(self).spec_view()) ==> final(self).spec_view() == old(self).spec_view(),
            !spec_updater_recovering(old(self).spec_view()) ==> spec_updater_threshold(old(self).spec_view(), final(self).spec_view(), update),
    {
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

    fn handle_tick(&mut self, now_ns: u64)
        requires
            old(self).wf(),
        ensures
            Self::step_wf(*old(self), *final(self)),
            spec_updater_recovering(old(self).spec_view()) ==> final(self).spec_view() == old(self).spec_view(),
            !spec_updater_recovering(old(self).spec_view()) ==> spec_updater_tick(old(self).spec_view(), final(self).spec_view()),
    {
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

    fn handle_promote_standby(&mut self, host: String, group: String, rank: u32, launch: u64, program: bool)
        requires
            old(self).wf(),
        ensures
            Self::step_wf(*old(self), *final(self)),
            final(self).spec_view() == old(self).spec_view(),
    {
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


    /// The end of an effect the updater asked for: its identity is awaited no more, and the
    /// effect's own handling takes how it went.
    pub(super) fn handle_done(&mut self, done: Done, now_ns: u64)
        requires
            old(self).wf(),
            old(self).outputs.view().len() == old(self).ghost_step_prefix@.len(),
            spec_answers(done, old(self).asked@),
        ensures
            Self::step_wf(*old(self), *final(self)),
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
            // A recovery takes the ends of its own starts and publications; the retention
            // in flight takes its own; any other end is of an effect of an update that ended, and
            // nothing of the recovery depends on it.
            proof { self.lemma_wf_implies_spec_inv(); }
            match effect {
                Effect::Restart { replica } => self.recovery_restart_done(ticket, replica, outcome, now_ns),
                Effect::Publish { host, .. } if self.publishes(ticket) => {
                    self.recovery_published(ticket, host, outcome, now_ns);
                }
                Effect::KeepWeights { host, .. } if self.retains(ticket) => {
                    self.retention_kept(ticket, host, outcome);
                }
                Effect::Stop { launch } if self.retains(ticket) => {
                    self.retention_stopped(ticket, launch, outcome);
                }
                _ => {}
            }
            return;
        }
        match effect {
            Effect::CopySource { host } => {
                self.reply(ticket, Effect::CopySource { host }, outcome, now_ns);
            }
            Effect::Spawn { index, host, launch } => {
                self.reply(ticket, Effect::Spawn { index, host, launch }, outcome, now_ns);
            }
            Effect::Claim { host, epoch } => {
                if self.retirement_claims(ticket) {
                    // The claim of a retirement, which runs only while no update is in flight.
                    self.retirement_claimed(outcome);
                } else {
                    self.reply(ticket, Effect::Claim { host, epoch }, outcome, now_ns);
                }
            }
            Effect::KeepWeights { host, .. } => {
                // Only a retention keeps weights: the end of one that is not the retention in
                // flight changes nothing.
                if self.retains(ticket) {
                    self.retention_kept(ticket, host, outcome);
                }
                proof {
                    self.lemma_wf_implies_spec_inv();
                    lemma_same_or_settled_refl(self.spec_view());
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
            Effect::Publish { host, epoch } => self.publish_done(host, epoch, outcome),
            Effect::Revoke { launch } => self.revocation_done(launch, outcome, now_ns),
            Effect::Relaunch { launch } => match outcome {
                Outcome::Started(started) => {
                    self.handle_relaunched(launch, Ok(started), Vec::new(), now_ns)
                }
                Outcome::FailedBeside { reason, targets } => {
                    self.handle_relaunched(launch, Err(reason), targets, now_ns)
                }
                other => self.handle_relaunched(launch, Err(outcome_reason(other)), Vec::new(), now_ns),
            },
            Effect::Program { .. } => self.program_done(ticket, outcome, now_ns),
            Effect::HoldSanitizer { held: true, .. } => {
                self.sanitizer_held_done(ticket, outcome, now_ns)
            }
            Effect::HoldSanitizer { held: false, .. } => {
                // Releasing a held sanitizer is fire-and-forget cleanup after an abandon or
                // rollback; its end changes no updater state.
                proof {
                    self.lemma_wf_implies_spec_inv();
                    lemma_same_or_settled_refl(self.spec_view());
                }
            }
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
    /// and the claims the rollback awaits go on. If revocation itself failed, the target stays
    /// unproven (so `begin_claims` keeps its target epoch's storage held and never reclaims it)
    /// while dropping it from `awaiting` so the rollback finishes instead of livelocking.
    pub(super) fn revocation_done(&mut self, launch: u64, outcome: Outcome, now_ns: u64)
        requires
            old(self).wf(),
        ensures
            Self::step_wf(*old(self), *final(self)),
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
            self.stop_ended(launch, true, String::new(), now_ns);
        } else if target {
            let reason = outcome_reason(outcome);
            if let Some(mut u) = self.active.take() {
                u.storage_kept.push(fmt_stop_unproven(launch, reason.as_str()));
                self.active = Some(u);
            }
            proof { self.lemma_wf_implies_spec_inv(); }
            self.resolve_stops(Some(launch), false, now_ns);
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

    /// A command to the engine of `launch` on `host` did not reach it; `update` names the update
    /// of a generation command.
    pub(super) fn command_done(
        &mut self,
        host: String,
        launch: u64,
        update: Option<u64>,
        outcome: Outcome,
        now_ns: u64,
    )
        requires
            old(self).wf(),
            !old(self).spec_recovering(),
        ensures
            Self::step_wf(*old(self), *final(self)),
            spec_updater_same_or_settled(old(self).spec_view(), final(self).spec_view()),
    {
        self.undelivered(host.as_str(), launch, update, outcome_reason(outcome), now_ns);
        self.progress(now_ns);
        self.finish_if_ended(now_ns);
        proof { self.lemma_wf_implies_spec_inv(); }
    }

    /// The stop of the engine of `launch` ended as `outcome` states.
    pub(super) fn stop_done(&mut self, launch: u64, outcome: Outcome, now_ns: u64)
        requires
            old(self).wf(),
        ensures
            Self::step_wf(*old(self), *final(self)),
            spec_updater_same_or_settled(old(self).spec_view(), final(self).spec_view()),
    {
        let proven = match &outcome {
            Outcome::Done => true,
            _ => false,
        };
        self.stop_ended(launch, proven, outcome_reason(outcome), now_ns);
        self.progress(now_ns);
        self.finish_if_ended(now_ns);
        proof { self.lemma_wf_implies_spec_inv(); }
    }

    /// The end of the publication of committed `epoch` on `host`: one that failed is reported
    /// only on the active epoch update matching `epoch`, preventing stale replies from polluting
    /// later updates.
    pub(super) fn publish_done(&mut self, host: String, epoch: u64, outcome: Outcome)
        requires
            old(self).wf(),
        ensures
            Self::step_wf(*old(self), *final(self)),
            final(self).spec_view() == old(self).spec_view(),
    {
        let failed = match &outcome {
            Outcome::Done => false,
            _ => true,
        };
        if failed {
            let reason = outcome_reason(outcome);
            if let Some(mut u) = self.active.take() {
                let matches_epoch = match &u.form {
                    ActiveForm::Epoch(t) => t.plan.epoch == epoch,
                    _ => false,
                };
                if matches_epoch {
                    u.publish_failed.push(fmt_host_msg(host.as_str(), reason.as_str()));
                }
                self.active = Some(u);
            }
        }
        proof { self.lemma_wf_implies_spec_inv(); }
    }

    /// The end of the effect in flight of the update's continuation (a copy, a spawn or a
    /// claim): the continuation goes on with it. A response to anything else changes nothing.
    pub(super) fn reply(&mut self, ticket: EffectId, effect: Effect, outcome: Outcome, now_ns: u64)
        requires
            old(self).wf(),
        ensures
            Self::step_wf(*old(self), *final(self)),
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
                self.reply_claimed(
                    steps,
                    (cursor, first_error),
                    finish,
                    stopped,
                    (ok, reason),
                    now_ns,
                );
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
    pub(super) fn undelivered(
        &mut self,
        host: &str,
        launch: u64,
        update: Option<u64>,
        reason: String,
        now_ns: u64,
    )
        requires
            old(self).wf(),
            !old(self).spec_recovering(),
        ensures
            Self::step_wf(*old(self), *final(self)),
            spec_updater_same_or_settled(old(self).spec_view(), final(self).spec_view()),
    {
        self.settle_releasing_commit(host, launch, update);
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
                    ActiveForm::Generation => true,
                    ActiveForm::Epoch(_) | ActiveForm::Recovery(_) => false,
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
    pub(super) fn stop_ended(&mut self, launch: u64, proven: bool, reason: String, now_ns: u64)
        requires
            old(self).wf(),
        ensures
            Self::step_wf(*old(self), *final(self)),
            spec_updater_same_or_settled(old(self).spec_view(), final(self).spec_view()),
    {
        if proven {
            self.prove_exit(launch);
            self.resolve_stops(None, true, now_ns);
        } else {
            if let Some(mut u) = self.active.take() {
                u.storage_kept.push(fmt_stop_unproven(launch, reason.as_str()));
                self.active = Some(u);
            }
            proof { self.lemma_wf_implies_spec_inv(); }
            self.resolve_stops(Some(launch), true, now_ns);
        }
    }

    /// The engine of `launch`, a serving engine or a target of the update in flight, was proven
    /// ended: its node reaped it.
    pub(super) fn prove_exit(&mut self, launch: u64)
        requires
            old(self).wf(),
        ensures
            Self::step_wf(*old(self), *final(self)),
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
            Some((index, true)) => {
                let mut newly_exited_host: Option<String> = None;
                let mut growing: Vec<Node> = Vec::new();
                let no_cont = self.continuation.is_none();
                if let Some(mut u) = self.active.take() {
                    if let ActiveForm::Epoch(mut t) = u.form {
                        let was_exited = u64_vec_contains(&t.targets_exited, launch);
                        u64_set_insert_sorted(&mut t.targets_exited, launch);
                        let siblings_remain = !(Self::all_targets_gone(&t) && t.relaunching.len() == 0);
                        if stage_eq(u.stage, Stage::Switching)
                            && u.back
                            && no_cont
                            && !was_exited
                            && siblings_remain
                        {
                            newly_exited_host = Some(clone_string(&t.targets[index].host));
                            growing = clone_nodes(u.nodes.as_slice());
                        }
                        u.form = ActiveForm::Epoch(t);
                    }
                    self.active = Some(u);
                }
                if let Some(target_host) = newly_exited_host {
                    let mut hvec: Vec<String> = Vec::new();
                    hvec.push(target_host);
                    self.emit_grow_on(hvec.as_slice(), growing.as_slice());
                }
                proof { self.lemma_wf_implies_spec_inv(); }
            }
            Some((index, false)) => {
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
            None => {}
        }
    }

    /// The engine of the update `u` of launch `launch`: a target (`true`) or a serving engine,
    /// by index.
    pub(super) fn launch_of(u: &ActiveUpdate, launch: u64) -> (res: Option<(usize, bool)>)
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
}

} // verus!
