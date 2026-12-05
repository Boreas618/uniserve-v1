//! The engines' and hosts' reports: hellos, generation and target reports, exits, room made
//! for a recovery, relaunches and the steering of new requests.

// The transitions' imports, the updater's types and its specification.
use super::*;

verus! {

impl Phases {
    pub(super) fn handle_events(&mut self, events: Vec<EngineEvent>, now_ns: u64)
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

    pub(super) fn clone_engine_report(r: &EngineReport) -> EngineReport {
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

    pub(super) fn handle_hello(&mut self, host: &str, launch: u64, build: String, now_ns: u64)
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

    pub(super) fn handle_report(&mut self, host: &str, launch: u64, report: EngineReport, now_ns: u64)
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
        let is_gen = match &self.active {
            Some(u) => match &u.form {
                ActiveForm::Generation | ActiveForm::Recovery(_) => true,
                ActiveForm::Epoch(_) => false,
            },
            None => false,
        };
        // An epoch update's serving engines ask no room of their own. A generation update's
        // engines are the ones it prepares, whose asks it answers ([`Self::generation_report`]).
        if !is_target && !is_gen {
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
        // An engine that loads the generation it prepares asks for the room its quota lacks
        // where it cannot decide it itself (an engine that holds no session with its host's
        // Storage Server, as a peer host's main process): the leader decides it, as for an epoch
        // update's target, and refuses it, since no serving engine gives back its KV cache for an
        // update. A program update prepares nothing, and an update past its preparation no longer
        // loads: either refuses.
        if let EngineReport::RoomWanted { id, devices } = report {
            let (host, launch) = match &self.active {
                Some(u) => (clone_string(&u.nodes[node].host), u.nodes[node].launch),
                None => {
                    proof { self.lemma_wf_implies_spec_inv(); }
                    return;
                }
            };
            if swaps || !stage_eq(stage, Stage::Preparing) {
                self.emit(Output::Command(Command {
                    host,
                    launch,
                    command: EngineCommand::Room {
                        id,
                        refused: "the update no longer prepares its generation".to_owned(),
                    },
                }));
            } else {
                let ticket = self.issue();
                self.emit(Output::AskRoom(Room {
                    ticket,
                    update: number,
                    host,
                    launch,
                    id,
                    devices,
                }));
            }
            proof { self.lemma_wf_implies_spec_inv(); }
            return;
        }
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

    pub(super) fn promote_previous(&mut self, node_idx: usize)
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

    pub(super) fn handle_exit(&mut self, host: &str, launch: u64, status: &str, reason: &str, now_ns: u64)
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
    pub(super) fn keep_weights(&mut self, node_idx: usize)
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
                                // Replicas this update does not move serve the epoch on the
                                // host and hold its storage whole, so its weights stay on the
                                // GPUs there whatever the plan asked; the host names why.
                                t.kept = KeepPrevious::Weights;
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

    /// The leader made, or could not make, the room `Output::AskRoom` asked for on behalf of
    /// engine `launch` on `host`: an epoch update's target, or an engine a generation update
    /// prepares. While the update still prepares, the engine is answered, and a room not made
    /// abandons the update, as the load that asked for it cannot go on (`Updater.tla`
    /// `RoomMade`).
    pub(super) fn handle_room_made(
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
                        Some((_, false)) => match &u.form {
                            ActiveForm::Generation => u.program.is_none(),
                            ActiveForm::Epoch(_) | ActiveForm::Recovery(_) => false,
                        },
                        None => false,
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
    pub(super) fn recovery_room_wanted(&mut self, host: &String, launch: u64, id: u64, devices: &Vec<([u8; 16], u64)>)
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
    pub(super) fn recovery_room_made(&mut self, update: u64, host: String, launch: u64, id: u64, made: Result<(), String>)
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
    pub(super) fn relaunch_target(&mut self, index: usize, launch: u64)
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
    pub(super) fn target_relaunched(&mut self, index: usize, previous: u64, started: Result<u64, String>, now_ns: u64)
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
    pub(super) fn handle_relaunched(&mut self, previous: u64, started: Result<u64, String>, now_ns: u64)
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
    /// continue, and the share of new requests its targets take, which
    /// changes until the previous epoch drains. A share that changes while a target serves is
    /// routed at once; a whole share drains the previous epoch. Any other update is left as it
    /// is.
    pub(super) fn steer(&mut self, keeps: KeepPrevious, recompute: bool, share: u32, now_ns: u64)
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
