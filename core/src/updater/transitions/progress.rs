//! The update's progress through its stages: the switch, the trial, the commit and the
//! rollback once the hosts answered what each stage waits for.

// The transitions' imports, the updater's types and its specification.
use super::*;

verus! {

impl Phases {
    pub(super) fn progress(&mut self, now_ns: u64)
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

    pub(super) fn switch(&mut self, now_ns: u64)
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

    pub(super) fn progress_switch(&mut self, now_ns: u64)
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
        let mut drain_cmds: Vec<(String, u64, u64, bool, bool, bool)> = Vec::new();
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
                                // A migrated request lends its committed positions unless it
                                // recomputes them: a target of this layout finds them by key, one
                                // of another layout imports them.
                                let lend = !t.plan.recompute;
                                drain_cmds.push((
                                    clone_string(&node.host),
                                    node.launch,
                                    node.epoch,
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
        let mut commit_asked = false;

        if let Some(mut u) = self.active.take() {
            u.switched_in_ns = match u.switch_began_ns {
                Some(began) => Some(sat_sub(now_ns, began)),
                None => None,
            };
            u.trial_began_ns = Some(now_ns);
            match &u.form {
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
                ActiveForm::Epoch(t) => {
                    // The previous epoch stays parked through the trial, drained or serving its
                    // part of the new requests: a rollback promotes it at the targets' next step
                    // boundary, and the commit stops it.
                    target_trial_record = Some((t.plan.epoch, t.generation, clone_opt_string(&t.build)));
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
        if commit_asked {
            self.commit_trial(now_ns);
        }
        proof { self.lemma_wf_implies_spec_inv(); }
    }

    /// The commit of an update on trial (`Updater.tla` `CommitTrial`). An epoch update commits
    /// with every new request on its targets: a part share becomes whole and the previous epoch
    /// drains first, and a lost target being started again ends first; until then the commit
    /// stays asked and [`Self::progress_trial`] makes it.
    pub(super) fn commit_trial(&mut self, now_ns: u64)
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
    pub(super) open spec fn trial_moved(pre: &Self, post: &Self) -> bool {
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
    /// drains once the share is whole and stays parked, and a commit asked meanwhile is made once
    /// it drained and no lost target is being started again.
    pub(super) fn progress_trial(&mut self, now_ns: u64)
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
        let mut drain_cmds: Vec<(String, u64, u64, bool, bool, bool)> = Vec::new();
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
                            // A migrated request lends its committed positions unless it
                            // recomputes them: a target of this layout finds them by key, one of
                            // another layout imports them.
                            let lend = !t.plan.recompute;
                            drain_cmds.push((
                                clone_string(&node.host),
                                node.launch,
                                node.epoch,
                                shrink,
                                lend,
                                t.plan.complete,
                            ));
                        }
                        index = index + 1;
                    }
                }
                // A drained previous epoch stays parked until the commit stops it.
                let drained = t.draining && t.drained.len() == u.nodes.len();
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
        if commit {
            self.committed(now_ns);
        }
    }

    pub(super) fn committed(&mut self, now_ns: u64)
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

        let (epoch, generation, build, targets, hosts, group, stop_nodes, released_hosts, retired, claim_steps) = match &self.active {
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
                        retired,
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
        let mut ri: usize = 0;
        while ri < retired.len()
            invariant
                0 <= ri <= retired@.len(),
                self.wf(),
                self.continuation.is_none(),
                self.active.is_some(),
                self.active.unwrap().number == old(self).active.unwrap().number,
                self.active.unwrap().stage == Stage::Trial,
                !self.active.unwrap().back,
                match (&old(self).active.unwrap().form, &self.active.unwrap().form) {
                    (ActiveForm::Epoch(t1), ActiveForm::Epoch(t2)) => t2.plan.epoch == t1.plan.epoch,
                    _ => false,
                },
                self.ended@ == old(self).ended@,
            decreases retired@.len() - ri,
        {
            let pe = retired[ri];
            if pe != epoch {
                if let Some(ridx) = records_find(&self.records, pe) {
                    let mut rec = clone_epoch_record(&self.records[ridx].1);
                    let prev_gen = rec.generation;
                    rec.status = EpochStatus::Released;
                    records_insert(&mut self.records, pe, rec);
                    self.emit(Output::EpochRecorded {
                        epoch: pe,
                        status: EpochStatus::Released,
                        generation: prev_gen,
                        build: None,
                    });
                }
            }
            ri = ri + 1;
        }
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

    pub(super) fn progress_rollback(&mut self, now_ns: u64)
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

        let mut drain_targets: Vec<(String, u64, u64, bool, bool, bool)> = Vec::new();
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
                        // A target that serves a replica the rollback could not return serves
                        // on: it is not drained.
                        if !idx_set_contains(&t.target_left, index)
                            && !u64_vec_contains(&t.staying, t.targets[index].launch)
                        {
                            let target = &t.targets[index];
                            let shrink = grows_across(target, t.targets.as_slice(), u.nodes.as_slice());
                            // A migrated request lends its committed positions unless it
                            // recomputes them, as on the way forward: the previous epoch finds
                            // them by key where it shares the target's regions and imports them
                            // where it does not.
                            let lend = !t.plan.recompute;
                            drain_targets.push((
                                clone_string(&target.host),
                                target.launch,
                                t.plan.epoch,
                                shrink,
                                lend,
                                t.plan.complete,
                            ));
                        }
                        index = index + 1;
                    }
                }
                // A target being started again ends first: its engine is stopped with the rest.
                // A target that keeps serving a replica never leaves, and the rollback goes on
                // once every other one left.
                let mut gone: usize = 0;
                let mut gi: usize = 0;
                while gi < t.targets.len()
                    invariant
                        0 <= gi <= t.targets@.len(),
                        gone <= gi,
                    decreases t.targets@.len() - gi,
                {
                    if idx_set_contains(&t.target_left, gi)
                        || u64_vec_contains(&t.staying, t.targets[gi].launch)
                    {
                        gone = gone + 1;
                    }
                    gi = gi + 1;
                }
                all_left = gone == t.targets.len() && t.relaunching.len() == 0;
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
            let (ref host, launch, epoch, shrink, lend, complete) = drain_targets[dti];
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
            dti = dti + 1;
        }
        if !all_left {
            return;
        }

        // The targets that left are stopped and their storage released. The target epoch is
        // retired only when no target serves on; otherwise its claims keep the scopes of the
        // targets that serve on and release those of the targets that left, as a commit keeps a
        // shared previous epoch's.
        let mut extracted: Option<(String, Vec<u64>, Vec<u64>, Vec<String>, Vec<ClaimStep>)> = None;
        if let Some(mut u) = self.active.take() {
            let hosts = Self::hosts(&u);
            let batch = Self::previous_epochs(&u).len();
            if let ActiveForm::Epoch(mut t) = u.form {
                let mut staying: Vec<Node> = Vec::new();
                let mut leaving: Vec<Node> = Vec::new();
                let mut stops: Vec<u64> = Vec::new();
                let mut ti: usize = 0;
                while ti < t.targets.len()
                    invariant
                        0 <= ti <= t.targets@.len(),
                    decreases t.targets@.len() - ti,
                {
                    if u64_vec_contains(&t.staying, t.targets[ti].launch) {
                        staying.push(clone_node(&t.targets[ti]));
                    } else {
                        stops.push(t.targets[ti].launch);
                        leaving.push(clone_node(&t.targets[ti]));
                    }
                    ti = ti + 1;
                }
                let mut kept_steps: Vec<ClaimStep> = Vec::new();
                if staying.len() == 0 {
                    t.retire.push(t.plan.epoch);
                } else {
                    kept_steps = Self::build_claim_steps(
                        hosts.as_slice(),
                        t.plan.epoch,
                        staying.as_slice(),
                        &[],
                        leaving.as_slice(),
                        batch,
                    );
                }
                let retire = clone_u64_vec(t.retire.as_slice());
                t.retire.clear();
                let released = Self::node_hosts(leaving.as_slice());
                extracted = Some((clone_string(&u.group), stops, retire, released, kept_steps));
                u.form = ActiveForm::Epoch(t);
            }
            self.active = Some(u);
        }
        let (group, stop_launches, retire, released_hosts, kept_steps) = match extracted {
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
        let mut steps = self.retire_everywhere_steps(retire.as_slice());
        Self::append_claim_steps(&mut steps, kept_steps);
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

} // verus!
