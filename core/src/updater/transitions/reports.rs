//! The engines' and hosts' reports: hellos, generation and target reports, exits, relaunches
//! and the steering of new requests.

// The transitions' imports, the updater's types and its specification.
use super::*;

verus! {

impl Updater {
    pub(super) fn handle_events(&mut self, mut events: Vec<EngineEvent>, now_ns: u64)
        requires
            old(self).wf(),
        ensures
            Self::step_wf(*old(self), *final(self)),
            spec_updater_events(old(self).spec_view(), final(self).spec_view()),
            old(self).spec_recovering() ==> spec_held_proven(old(self).spec_view(), final(self).spec_view()),
    {
        let ghost pre = self.spec_view();
        proof {
            self.lemma_wf_implies_spec_inv();
            lemma_held_proven_refl(pre);
        }
        // Every exit proves its engine ended before anything else moves, whatever update is in
        // flight or none: the storage an ended update left held for that engine is held no
        // more, and an epoch no engine not proven ended holds awaits retirement.
        let mut e: usize = 0;
        while e < events.len()
            invariant
                0 <= e <= events@.len(),
                Self::step_wf(*old(self), *self),
                self.active == old(self).active,
                spec_held_proven(pre, self.spec_view()),
            decreases events@.len() - e,
        {
            match &events[e] {
                EngineEvent::Exit { host, launch, .. } => {
                    let ghost before = self.spec_view();
                    self.settle_releasing_commit(host.as_str(), *launch, None);
                    self.prove_held(*launch);
                    proof { lemma_held_proven_trans(pre, before, self.spec_view()); }
                }
                EngineEvent::Report {
                    host,
                    launch,
                    report: EngineReport::Committed { update },
                } => {
                    self.settle_releasing_commit(host.as_str(), *launch, Some(*update));
                }
                _ => {}
            }
            e = e + 1;
        }
        let ghost mid = self.spec_view();

        // With no update, or a recovery, in flight, no other event moves anything. A recovery's
        // engines are its replicas' own, which supervise them.
        if self.active.is_none() || self.recovering() {
            proof {
                self.lemma_wf_implies_spec_inv();
                assert(spec_with_retirement_of(mid, pre) == pre);
                lemma_same_or_settled_refl(pre);
            }
            return;
        }

        let ghost pre_view = mid;
        proof {
            self.lemma_wf_implies_spec_inv();
            lemma_same_or_settled_refl(pre_view);
        }
        let mut i: usize = 0;
        while i < events.len()
            invariant
                0 <= i <= events@.len(),
                Self::step_wf(*old(self), *self),
                spec_updater_same_or_settled(pre_view, self.spec_view()),
            decreases events@.len() - i,
        {
            if self.active.is_none() {
                break;
            }
            let ev = crate::collections::vec_replace(
                &mut events,
                i,
                EngineEvent::Exit {
                    host: String::new(),
                    launch: 0,
                    status: String::new(),
                    reason: String::new(),
                },
            );
            if self.active_is_ended() {
                // An update that ended awaits only the proof that the engines it stopped ended.
                if let EngineEvent::Exit { launch, .. } = ev {
                    self.prove_exit(launch);
                }
            } else {
                match ev {
                    EngineEvent::Hello {
                        host,
                        launch,
                        build,
                    } => self.handle_hello(host.as_str(), launch, build, now_ns),
                    EngineEvent::Report {
                        host,
                        launch,
                        report,
                    } => self.handle_report(host.as_str(), launch, report, now_ns),
                    EngineEvent::Exit {
                        host,
                        launch,
                        status,
                        reason,
                    } => self.handle_exit(host.as_str(), launch, status.as_str(), reason.as_str(), now_ns),
                }
            }
            i = i + 1;
        }
        self.resolve_stops(None, true, now_ns);
        self.progress(now_ns);
        self.finish_if_ended(now_ns);
        proof {
            self.lemma_wf_implies_spec_inv();
            assert(spec_updater_same_or_settled(mid, self.spec_view()));
            lemma_events_after_held(pre, mid, self.spec_view());
        }
    }

    pub(super) fn handle_hello(&mut self, host: &str, launch: u64, build: String, now_ns: u64)
        requires
            old(self).wf(),
        ensures
            Self::step_wf(*old(self), *final(self)),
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
            let emitted = match records_find(&self.records, epoch) {
                Some(ridx) => clone_epoch_record(&self.records[ridx].1),
                None => EpochRecord {
                    status: EpochRecordState::Preparing,
                    modules: String::new(),
                    previous: None,
                    generation,
                },
            };
            self.emit(Output::EpochRecorded {
                epoch,
                record: emitted,
                build: Some(b),
            });
        }
        proof { self.lemma_wf_implies_spec_inv(); }
    }

    pub(super) fn handle_report(&mut self, host: &str, launch: u64, report: EngineReport, now_ns: u64)
        requires
            old(self).wf(),
        ensures
            Self::step_wf(*old(self), *final(self)),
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
        let is_gen = match &self.active {
            Some(u) => match &u.form {
                ActiveForm::Generation => true,
                ActiveForm::Epoch(_) => false,
                // A recovery has `u.nodes.len() == 0` so `node_of` returned `None` above.
                ActiveForm::Recovery(_) => vstd::pervasive::unreached(),
            },
            None => false,
        };
        if is_gen {
            self.generation_report(index, report, now_ns);
        } else if is_target {
            self.target_report(index, report, now_ns);
        } else {
            self.previous_report(index, report, now_ns);
        }
    }

    pub(super) fn generation_report(&mut self, node: usize, report: EngineReport, now_ns: u64)
        requires
            old(self).wf(),
            old(self).active.is_some(),
            match &old(self).active.unwrap().form { ActiveForm::Generation => true, _ => false },
            node < old(self).active.unwrap().nodes@.len(),
        ensures
            Self::step_wf(*old(self), *final(self)),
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
        // (`Updater.tla` `GenerationReport`).
        let caused_by = match &report {
            EngineReport::Prepared { update, .. }
            | EngineReport::PrepareFailed { update, .. }
            | EngineReport::Switched { update, .. }
            | EngineReport::RolledBack { update, .. } => Some(*update),
            _ => None,
        };
        if let Some(update) = caused_by {
            if update != number {
                proof { self.lemma_wf_implies_spec_inv(); }
                return;
            }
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
                    let ghost old_nodes = u.nodes@;
                    let ghost old_ack = u.acknowledged@;
                    let mut n = clone_node(&u.nodes[node]);
                    n.generation = Some(generation);
                    u.nodes.set(node, n);
                    let ghost nlen = u.nodes@.len();
                    let _ = idx_set_insert(&mut u.acknowledged, node, Ghost(nlen));
                    proof {
                        assert forall|k: int| 0 <= k < u.acknowledged@.len()
                            implies u.nodes@[u.acknowledged@[k] as int].generation.is_some() by {
                            let idx = u.acknowledged@[k];
                            assert(u.acknowledged@.to_set().contains(idx));
                            if idx == node {
                                assert(u.nodes@[idx as int].generation.is_some());
                            } else {
                                assert(old_ack.to_set().contains(idx));
                                let j = choose|j: int| 0 <= j < old_ack.len() && old_ack[j] == idx;
                                assert(old_nodes[old_ack[j] as int].generation.is_some());
                                assert(u.nodes@[idx as int] == old_nodes[idx as int]);
                            }
                        };
                    }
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

    pub(super) fn target_report(&mut self, target: usize, report: EngineReport, now_ns: u64)
        requires
            old(self).wf(),
            old(self).active.is_some(),
            match &old(self).active.unwrap().form {
                ActiveForm::Epoch(t) => target < t.targets@.len(),
                ActiveForm::Generation => false,
                ActiveForm::Recovery(_) => false,
            },
        ensures
            Self::step_wf(*old(self), *final(self)),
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
                    let emitted = match records_find(&self.records, epoch) {
                        Some(ridx) => {
                            let mut rec = clone_epoch_record(&self.records[ridx].1);
                            rec.generation = Some(generation);
                            let out = clone_epoch_record(&rec);
                            records_insert(&mut self.records, epoch, rec);
                            out
                        }
                        None => EpochRecord {
                            status: EpochRecordState::Preparing,
                            modules: String::new(),
                            previous: None,
                            generation: Some(generation),
                        },
                    };
                    self.emit(Output::EpochRecorded {
                        epoch,
                        record: emitted,
                        build,
                    });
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
            (Stage::Preparing, _, EngineReport::DrainFailed { reason, .. }) => {
                self.abandon(drain_failure(reason), now_ns);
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
            // A rollback's target leaves once it drained, or once the daemon accounts that it
            // holds no request any more (`HandedBack`). Stopping a target that leaves while
            // sibling targets still serve or before every previous engine serves again frees its
            // host's memory immediately instead of waiting on sibling lends that depend on that
            // room; when this leave ends the wait, `progress_rollback` stops all unproven leaving
            // targets in the same step.
            (Stage::Switching, true, EngineReport::Drained { .. })
            | (Stage::Switching, true, EngineReport::HandedBack) => {
                let mut stop: Option<(String, u64)> = None;
                if let Some(mut u) = self.active.take() {
                    if let ActiveForm::Epoch(mut t) = u.form {
                        let launch = t.targets[target].launch;
                        if !u64_vec_contains(&t.staying, launch) {
                            let ghost tlen = t.targets@.len();
                            let inserted = idx_set_insert(&mut t.target_left, target, Ghost(tlen));
                            let ends_wait = u.acknowledged.len() == u.nodes.len()
                                && t.relaunching.len() == 0
                                && Self::all_targets_gone(&t);
                            if inserted
                                && !u64_vec_contains(&t.targets_exited, launch)
                                && !ends_wait
                            {
                                stop = Some((clone_string(&u.group), launch));
                            }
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
            // A target that drains for a rollback released memory on `host`: the previous engines
            // there grow into it, their request slots' step pages first, whether or not a target
            // maps their regions.
            (Stage::Switching, true, EngineReport::Shrunk { host }) => {
                let mut growing: Vec<Node> = Vec::new();
                if let Some(u) = &self.active {
                    let mut i: usize = 0;
                    while i < u.nodes.len()
                        invariant
                            0 <= i <= u.nodes@.len(),
                        decreases u.nodes@.len() - i,
                    {
                        growing.push(clone_node(&u.nodes[i]));
                        i = i + 1;
                    }
                }
                let mut hvec: Vec<String> = Vec::new();
                hvec.push(host);
                self.emit_grow_on(hvec.as_slice(), growing.as_slice());
            }
            (Stage::Switching, true, EngineReport::DrainFailed { epoch, .. }) => {
                let mut stop: Option<(String, u64)> = None;
                if let Some(mut u) = self.active.take() {
                    if let ActiveForm::Epoch(mut t) = u.form {
                        let matches_epoch = epoch == 0 || t.targets[target].epoch == epoch;
                        if matches_epoch {
                            let ghost tlen = t.targets@.len();
                            if idx_set_insert(&mut t.target_left, target, Ghost(tlen)) {
                                stop = Some((clone_string(&u.group), t.targets[target].launch));
                            }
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
            (Stage::Switching, false, EngineReport::DrainFailed { reason, .. })
            | (Stage::Trial, _, EngineReport::DrainFailed { reason, .. }) => {
                self.roll_back(drain_failure(reason), Some(target), now_ns);
            }
            (Stage::Switching, false, EngineReport::Fault(failure))
            | (Stage::Trial, _, EngineReport::Fault(failure)) => {
                self.roll_back(failure, Some(target), now_ns);
            }
            _ => {}
        }
        proof { self.lemma_wf_implies_spec_inv(); }
    }

    pub(super) fn previous_report(&mut self, node: usize, report: EngineReport, now_ns: u64)
        requires
            old(self).wf(),
            old(self).active.is_some(),
            match &old(self).active.unwrap().form {
                ActiveForm::Epoch(_) => true,
                ActiveForm::Generation | ActiveForm::Recovery(_) => false,
            },
            node < old(self).active.unwrap().nodes@.len(),
        ensures
            Self::step_wf(*old(self), *final(self)),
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
        // Whether a target maps a device region of this serving engine, as the region ledger
        // states it (`shares_regions`; one of the same layout that stated nothing yet is taken to).
        // A fault of an engine whose regions a target maps cannot be told apart from one the
        // target's writes into those regions caused, so it ends the update on the state before
        // it, as a target's fault does; one of regions no target maps leaves the update going.
        let shared = match &self.active {
            Some(u) => match &u.form {
                ActiveForm::Epoch(t) => !drains_across(
                    &u.nodes[node],
                    t.targets.as_slice(),
                    t.plan.target_layouts.as_slice(),
                ),
                ActiveForm::Generation | ActiveForm::Recovery(_) => false,
            },
            None => false,
        };
        match (stage, back, report) {
            (_, _, EngineReport::Drained { epoch }) if drains => {
                if let Some(mut u) = self.active.take() {
                    if u.nodes[node].epoch == epoch {
                        if let ActiveForm::Epoch(mut t) = u.form {
                            let ghost nlen = u.nodes@.len();
                            let _ = idx_set_insert(&mut t.drained, node, Ghost(nlen));
                            u.form = ActiveForm::Epoch(t);
                        }
                    }
                    self.active = Some(u);
                }
            }
            // Explicit drain failure (e.g., target has no room for migrated cache) rolls the
            // update back immediately regardless of whether regions are shared across layouts.
            (Stage::Switching, false, EngineReport::DrainFailed { epoch, reason })
            | (Stage::Trial, false, EngineReport::DrainFailed { epoch, reason }) => {
                if draining {
                    let matches_epoch = match &self.active {
                        Some(u) => epoch == 0 || u.nodes[node].epoch == epoch,
                        None => false,
                    };
                    if matches_epoch {
                        self.roll_back(drain_failure(reason), None, now_ns);
                    }
                }
            }
            (Stage::Switching, true, EngineReport::Serving { .. }) => {
                self.previous_serves(node);
            }
            // A draining previous engine released memory on `host`, its request slots' step pages
            // or pages it gave back across layouts: the targets there grow into it, whether or
            // not they map its regions.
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
                            growing.push(clone_node(&t.targets[i]));
                            i = i + 1;
                        }
                    }
                }
                let mut hvec: Vec<String> = Vec::new();
                hvec.push(host);
                self.emit_grow_on(hvec.as_slice(), growing.as_slice());
            }
            (Stage::Preparing, _, EngineReport::Fault(failure)) if shared => {
                self.abandon(failure, now_ns);
            }
            (Stage::Switching, false, EngineReport::Fault(failure)) if shared => {
                self.roll_back(failure, None, now_ns);
            }
            (Stage::Trial, _, EngineReport::Fault(failure)) if shared => {
                self.roll_back(failure, None, now_ns);
            }
            _ => {}
        }
        proof { self.lemma_wf_implies_spec_inv(); }
    }

    pub(super) fn previous_serves(&mut self, node: usize)
        requires
            old(self).wf(),
            old(self).active.is_some(),
            old(self).active.unwrap().stage == Stage::Switching,
            old(self).active.unwrap().back,
            node < old(self).active.unwrap().nodes@.len(),
        ensures
            Self::step_wf(*old(self), *final(self)),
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
            let head = u.nodes[node].head;
            // On multi-host replicas (e.g. TP8 across r0 head + r1 peer), a scheduler-less peer
            // can acknowledge `Promote` while the replica's head is still draining. Emit
            // `Output::Route { epoch, share: WHOLE }` only once at least one complete replica of
            // `epoch` (every node sharing `head`) has acknowledged `Serving`, and only once per
            // `epoch`.
            let mut already_routed = false;
            let mut i: usize = 0;
            while i < u.nodes.len()
                invariant
                    0 <= i <= u.nodes@.len(),
                    idx_set_wf(u.acknowledged@, u.nodes@.len()),
                decreases u.nodes@.len() - i,
            {
                if u.nodes[i].epoch == epoch && idx_set_contains(&u.acknowledged, i) {
                    let cand_head = u.nodes[i].head;
                    let mut all_members_ack = true;
                    let mut j: usize = 0;
                    while j < u.nodes.len()
                        invariant
                            0 <= j <= u.nodes@.len(),
                            idx_set_wf(u.acknowledged@, u.nodes@.len()),
                        decreases u.nodes@.len() - j,
                    {
                        if u.nodes[j].epoch == epoch
                            && u.nodes[j].head == cand_head
                            && !idx_set_contains(&u.acknowledged, j)
                        {
                            all_members_ack = false;
                            break;
                        }
                        j = j + 1;
                    }
                    if all_members_ack {
                        already_routed = true;
                        break;
                    }
                }
                i = i + 1;
            }
            let ghost nlen = u.nodes@.len();
            let _ = idx_set_insert(&mut u.acknowledged, node, Ghost(nlen));
            let mut replica_complete = true;
            let mut k: usize = 0;
            while k < u.nodes.len()
                invariant
                    0 <= k <= u.nodes@.len(),
                    idx_set_wf(u.acknowledged@, u.nodes@.len()),
                decreases u.nodes@.len() - k,
            {
                if u.nodes[k].epoch == epoch
                    && u.nodes[k].head == head
                    && !idx_set_contains(&u.acknowledged, k)
                {
                    replica_complete = false;
                    break;
                }
                k = k + 1;
            }
            let is_epoch = match &u.form {
                ActiveForm::Epoch(_) => true,
                ActiveForm::Generation | ActiveForm::Recovery(_) => false,
            };
            if !already_routed && replica_complete && is_epoch {
                serve_epoch = Some(epoch);
            }
            self.active = Some(u);
        }
        if let Some(epoch) = serve_epoch {
            // The previous epoch serving again takes every new request of its replicas.
            self.emit(Output::Route { epoch, share: WHOLE });
        }
    }

    pub(super) fn handle_exit(&mut self, host: &str, launch: u64, status: &str, reason: &str, now_ns: u64)
        requires
            old(self).wf(),
        ensures
            Self::step_wf(*old(self), *final(self)),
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
                    ActiveForm::Generation => true,
                    ActiveForm::Epoch(_) => false,
                    // A recovery has `u.nodes.len() == 0` so `node_of` returned `None` above.
                    ActiveForm::Recovery(_) => vstd::pervasive::unreached(),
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
                // surviving node rolls back, and record it as unserved unless already noted
                // (e.g. by an undelivered rollback command).
                Stage::Switching if back => {
                    if let Some(mut u) = self.active.take() {
                        let ghost nlen = u.nodes@.len();
                        let _ = idx_set_insert(&mut u.acknowledged, index, Ghost(nlen));
                        if !unserved_names(u.unserved.as_slice(), launch) {
                            u.unserved.push((launch, failure.reason));
                        }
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
            let mut newly_exited_host: Option<String> = None;
            let mut growing: Vec<Node> = Vec::new();
            let no_cont = self.continuation.is_none();
            if let Some(mut u) = self.active.take() {
                if let ActiveForm::Epoch(mut t) = u.form {
                    let ghost tlen = t.targets@.len();
                    let _ = idx_set_insert(&mut t.target_left, index, Ghost(tlen));
                    // Its node reaped it: the target is proven ended. During an epoch rollback
                    // before claims begin, its exit freed its host's memory while sibling targets
                    // may still wait on that room: grow the previous engines on its host at once.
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
                (Stage::Switching, true) => {
                    if let Some(target_host) = newly_exited_host {
                        let mut hvec: Vec<String> = Vec::new();
                        hvec.push(target_host);
                        self.emit_grow_on(hvec.as_slice(), growing.as_slice());
                    }
                }
                _ => {}
            }
            proof { self.lemma_wf_implies_spec_inv(); }
            return;
        }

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
        }
        proof { self.lemma_wf_implies_spec_inv(); }
    }

    /// A target engine of an epoch update whose plan relaunches lost targets
    /// ([`EpochPlan::relaunch`]), lost once the switch began (`Updater.tla` `RelaunchTarget`): it
    /// is started again at the target epoch in its place, a [`Relaunch`] whose end is an input,
    /// and the loss is a notice the deployment's controllers read ([`Output::TargetLost`]). A
    /// target already being started again is left as it is.
    pub(super) fn relaunch_target(&mut self, index: usize, launch: u64)
        requires
            old(self).wf(),
            old(self).active.is_some(),
        ensures
            Self::step_wf(*old(self), *final(self)),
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
    pub(super) fn target_relaunched(&mut self, index: usize, previous: u64, started: Result<u64, String>, now_ns: u64)
        requires
            old(self).wf(),
            old(self).active.is_some(),
            old(self).active.unwrap().stage == Stage::Trial
                || old(self).active.unwrap().stage == Stage::Switching,
        ensures
            Self::step_wf(*old(self), *final(self)),
            spec_updater_relaunched(old(self).spec_view(), final(self).spec_view()),
    {
        let mut adopt: Option<(String, String, u32, u64)> = None;
        let mut stop: Option<(String, u64)> = None;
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
                            } else {
                                let ends_wait = u.acknowledged.len() == u.nodes.len()
                                    && t.relaunching.len() == 0
                                    && Self::all_targets_gone(&t);
                                if !u64_vec_contains(&t.staying, launch)
                                    && !u64_vec_contains(&t.targets_exited, launch)
                                    && !ends_wait
                                {
                                    stop = Some((clone_string(&u.group), launch));
                                }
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
        if let Some((group, launch)) = stop {
            let ticket = self.issue();
            self.emit(Output::Stop(Stop { ticket, group, launch }));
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
    /// again for the reason stated (`Updater.tla` `Relaunched`).
    ///
    /// An engine that did not start leaves its replica to the targets of launches `beside`, which
    /// the backend states still serve it, unless the update failed on a wrong value a target
    /// computed ([`FailureKind::Incorrect`]) or one of them is not a live target of the update
    /// ([`Self::serve_on`]): those targets then keep serving the replica on the target epoch,
    /// the rollback neither drains nor stops them, and the target epoch's record is serving
    /// again ([`Output::TargetServes`]). Otherwise the replica is reported unserved, and the
    /// rollback goes on without it.
    pub(super) fn handle_relaunched(&mut self, previous: u64, started: Result<u64, String>, beside: Vec<u64>, now_ns: u64)
        requires
            old(self).wf(),
        ensures
            Self::step_wf(*old(self), *final(self)),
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
        // The update, target epoch, generation and build of the targets that keep serving the
        // replica of an engine that did not start again.
        let mut kept: Option<(u64, u64, Option<u64>, Option<String>)> = None;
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
                            // The engine did not start. A wrong value a target computed leaves
                            // no target serving; otherwise the replica's live targets go on
                            // serving it, and nothing serves it only when it has none.
                            let incorrect = match &u.failure {
                                Some(failure) => match failure.kind {
                                    FailureKind::Incorrect => true,
                                    _ => false,
                                },
                                None => false,
                            };
                            if let ActiveForm::Epoch(mut t) = u.form {
                                let ghost nlen = u.nodes@.len();
                                let _ = idx_set_remove(&mut t.relaunch_due, idx, Ghost(nlen));
                                if !incorrect && Self::serve_on(&t, beside.as_slice()) {
                                    let mut bi: usize = 0;
                                    while bi < beside.len()
                                        invariant
                                            0 <= bi <= beside@.len(),
                                        decreases beside@.len() - bi,
                                    {
                                        if !u64_vec_contains(&t.staying, beside[bi]) {
                                            t.staying.push(beside[bi]);
                                        }
                                        bi = bi + 1;
                                    }
                                    kept = Some((u.number, t.plan.epoch, t.generation, clone_opt_string(&t.build)));
                                }
                                u.form = ActiveForm::Epoch(t);
                            }
                            let ghost nlen = u.nodes@.len();
                            let _ = idx_set_insert(&mut u.acknowledged, idx, Ghost(nlen));
                            if kept.is_some() {
                                u.on_target.push((previous, fmt_kept_on_target(reason.as_str(), beside.as_slice())));
                            } else {
                                u.unserved.push((previous, reason));
                            }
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
            // The target epoch serves the kept replica: its record, which the rollback released,
            // serves again, so no later update retires the storage its targets execute from.
            if let Some((update, epoch, generation, build)) = kept {
                let emitted = match records_find(&self.records, epoch) {
                    Some(ridx) => {
                        let mut rec = clone_epoch_record(&self.records[ridx].1);
                        rec.status = EpochRecordState::Serving;
                        let out = clone_epoch_record(&rec);
                        records_insert(&mut self.records, epoch, rec);
                        out
                    }
                    None => EpochRecord {
                        status: EpochRecordState::Serving,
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
                self.emit(Output::TargetServes {
                    update,
                    previous,
                    targets: beside,
                    epoch,
                });
            }
            self.progress(now_ns);
            self.finish_if_ended(now_ns);
        }
        proof { self.lemma_wf_implies_spec_inv(); }
    }

    /// Whether the targets of launches `targets` may keep serving the replica whose previous
    /// engine did not start again: there is one at least, the targets are not draining yet, and
    /// each is a target of the update that has not left, ended, or been lost.
    fn serve_on(t: &EpochUpdate, targets: &[u64]) -> bool {
        if targets.len() == 0 || t.targets_draining {
            return false;
        }
        let mut bi: usize = 0;
        while bi < targets.len()
            invariant
                0 <= bi <= targets@.len(),
            decreases targets@.len() - bi,
        {
            let launch = targets[bi];
            let mut live = false;
            let mut j: usize = 0;
            while j < t.targets.len()
                invariant
                    0 <= j <= t.targets@.len(),
                decreases t.targets@.len() - j,
            {
                if t.targets[j].launch == launch {
                    live = !idx_set_contains(&t.target_left, j);
                    break;
                }
                j = j + 1;
            }
            if !live
                || u64_vec_contains(&t.targets_exited, launch)
                || u64_vec_contains(&t.relaunching, launch)
                || u64_vec_contains(&t.lost, launch)
            {
                return false;
            }
            bi = bi + 1;
        }
        true
    }

    /// The step options of the epoch update in flight change (`Updater.tla` `SteerUpdate`) while
    /// it has not ended or turned back: how migrated requests continue, and the share of new
    /// requests its targets take, which changes until the previous epoch drains. A share that
    /// changes while a target serves is routed at once; a whole share drains the previous epoch.
    /// Any other update is left as it is.
    pub(super) fn steer(&mut self, recompute: bool, share: u32, now_ns: u64)
        requires
            old(self).wf(),
        ensures
            Self::step_wf(*old(self), *final(self)),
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
                    t.plan.recompute = recompute;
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
}

} // verus!
