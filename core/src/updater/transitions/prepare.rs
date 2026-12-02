//! Starting an update: its generation is prepared, its sources copied and its targets
//! spawned, and the target epoch claimed once its engines are up.

// The transitions' imports, the updater's types and its specification.
use super::*;

verus! {

impl Phases {
    pub(super) fn apply_update(&mut self, spec: UpdateSpec, now_ns: u64)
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
    pub(super) fn prepare_generation(&mut self, now_ns: u64)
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
    pub(super) fn source_hosts(u: &ActiveUpdate) -> Vec<String> {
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
    pub(super) fn sources_copied(&mut self)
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

    pub(super) fn send_prepare_commands(&mut self)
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

    pub(super) fn prepare_epoch(&mut self, now_ns: u64)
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
    pub(super) open spec fn spec_plans_launches(u: ActiveUpdate) -> bool {
        match u.form {
            ActiveForm::Epoch(t) => t.plan.launches@.len() > 0,
            _ => false,
        }
    }

    pub(super) fn claim_prepared_epoch(&mut self, now_ns: u64)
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

    pub(super) fn reply_source_copied(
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

    pub(super) fn reply_spawned(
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

    pub(super) fn reply_claimed(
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

    pub(super) fn reply_weights_kept(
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
}

} // verus!
