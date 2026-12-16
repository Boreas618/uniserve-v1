//! Per-replica and replica-set update followers (`impl Replica`, `impl Replicas`).

use crate::observation::record::Recorder;

use super::*;

/// Settles the WAL's active trial state when a generation or epoch update ends without committing.
///
/// Untrusted rollbacks (non-finite logits, engine/device faults, stalls, crashes, or engine
/// self-rollbacks) invoke [`crate::leader::wal::Wal::terminate_untrusted_streams`] so streams
/// that already emitted untrusted tokens on `scope.epoch()` terminate cleanly instead of
/// stitching contradictory text, while streams on other epochs or without untrusted emissions
/// continue uninterrupted. Healthy rollbacks (operator `SIGINT`, controller returning to kept
/// options, or deadline expiration) clear trial tracking via
/// [`crate::leader::wal::Wal::cancel_trial`].
fn settle_rolled_back_trial(
    wal: &crate::leader::wal::Wal,
    updater: &crate::updates::Updater,
    number: u64,
    scope: crate::leader::wal::TrialScope,
) {
    let scope_name = match scope {
        crate::leader::wal::TrialScope::Generation { .. } => "generation",
        crate::leader::wal::TrialScope::Epoch { .. } => "epoch",
    };
    let failure = updater.failure_of(number);
    if crate::leader::wal::is_untrusted_rollback(failure.as_ref()) {
        let reason = failure.as_ref().map_or_else(
            || format!("{scope_name} update {number} rolled back after fault"),
            |f| {
                format!(
                    "{scope_name} update {number} rolled back ({}): {}",
                    f.kind, f.reason
                )
            },
        );
        let terminated = wal.terminate_untrusted_streams(number, scope, reason);
        info!(
            update = number,
            scope = scope_name,
            epoch = scope.epoch(),
            terminated_streams = terminated.len(),
            "settled untrusted WAL rollback"
        );
    } else {
        wal.cancel_trial(number);
        info!(
            update = number,
            scope = scope_name,
            epoch = scope.epoch(),
            failure = failure.as_ref().map(|f| f.kind.name()),
            "cleared WAL trial state after healthy rollback without terminating streams"
        );
    }
}

impl Replica {
    /// Applies what of `target` no update moves.
    pub(crate) async fn apply(
        self: &Arc<Self>,
        target: Config,
        stated: ExplicitKeys,
        checkpoints: &Checkpoints,
        revision: u64,
    ) -> Result<ApplyKind, UpdateError> {
        // The target's checkpoints were resolved before the change took the deployment's turn
        // or any lock ([`super::prepare::resolve_checkpoints`]): nothing downloads under this
        // lock.
        let _replacing = self
            .replacing
            .try_lock()
            .map_err(|_| UpdateError::InProgress)?;
        let (current, served) = {
            let serving = service::lock(&self.serving);
            (serving.1.clone(), serving.0.clone())
        };
        let changes = proto::reload::changes(Some(&current), &target);
        if changes.is_empty() {
            self.set_config(target);
            return Ok(ApplyKind::Unchanged);
        }
        if UpdateKinds::of(&changes).daemon {
            let mut next = current;
            next.take(&target, UpdateKind::Daemon);
            return Ok(ApplyKind::Daemon {
                config: Box::new(next),
            });
        }
        let served = served.ok_or(UpdateError::NoEngine)?;
        let engine = prepare_engine(&target, &stated, checkpoints, installed_media)
            .map_err(|error| UpdateError::Refused(format!("{error:#}")))?;
        let replicas =
            replica_configs(&engine).map_err(|error| UpdateError::Refused(format!("{error:#}")))?;
        let mut target_engine = replicas.get(self.ordinal).cloned().ok_or_else(|| {
            UpdateError::Refused("the target changes the replica group".to_owned())
        })?;
        // A change in place moves no rank (every device option reloads as an epoch), so the
        // target's ranks run where the served launch's run, which an epoch update or a recovery
        // may have placed off the numbered order.
        for group in &mut target_engine.parallel.worker_groups {
            if let Some(served) = served
                .engine_config
                .parallel
                .worker_groups
                .iter()
                .find(|served| served.id == group.id)
            {
                group.ranks.clone_from(&served.ranks);
            }
        }
        Box::pin(self.take(
            &current,
            target,
            &changes,
            target_engine,
            Some(served),
            revision,
        ))
        .await
    }

    /// Takes in place the changes `changes` of `current` that `target` makes.
    pub(crate) async fn take(
        self: &Arc<Self>,
        current: &Config,
        target: Config,
        changes: &[proto::reload::Change],
        target_engine: EngineConfig,
        served: Option<proto::config::EngineArgs>,
        revision: u64,
    ) -> Result<ApplyKind, UpdateError> {
        let unmoved: Vec<_> = changes
            .iter()
            .filter(|change| !matches!(change.effect, UpdateKind::Step | UpdateKind::Order))
            .map(|change| change.path.as_str())
            .collect();
        if !unmoved.is_empty() {
            return Err(UpdateError::Refused(format!(
                "no form of update moves the change of {}",
                unmoved.join(", ")
            )));
        }
        let running = self.hold.client().ok_or(UpdateError::NoEngine)?;
        if current.controls.asleep && !target.controls.asleep {
            self.wake(&running).await?;
        }
        if current.controls.paused != target.controls.paused {
            if target.controls.paused {
                self.pause();
            } else {
                self.resume();
            }
        }
        if current.engine.moe.expert_order != target.engine.moe.expert_order {
            experts::reorder(
                self.ordinal,
                &running,
                &current.engine.moe.expert_order,
                &target.engine.moe.expert_order,
                target.engine.moe.redundant_experts,
                || {
                    if let Some(served) = service::lock(&self.serving).0.as_mut() {
                        served.engine_config.moe.expert_order =
                            target.engine.moe.expert_order.clone();
                    }
                },
            )
            .await?;
        }
        if current.controls.flush != target.controls.flush {
            self.flush_cache(&running);
        }
        if current.service.migration.max_migrations != target.service.migration.max_migrations {
            self.set_max_migrations(target.service.migration.max_migrations);
        }
        let shares = |config: &EngineConfig| {
            let groups: BTreeMap<String, f64> = config
                .parallel
                .worker_groups
                .iter()
                .filter_map(|group| Some((group.id.0.clone(), group.mem_fraction_static?)))
                .collect();
            (config.mem_fraction_static, groups)
        };
        let lowered = shares(&target_engine);
        if served
            .as_ref()
            .is_some_and(|served| shares(&served.engine_config) != lowered)
        {
            let (deployment, groups) = lowered;
            running
                .operate(EngineOp::LowerFractions {
                    deployment,
                    groups: groups.clone(),
                })
                .await
                .map_err(|error| {
                    anyhow::anyhow!("the engine did not take the lower shares of the GPUs: {error}")
                })?;
            info!(
                deployment,
                ?groups,
                "the engine took the lower shares of the GPUs"
            );
        }
        if tunes(changes) {
            let tuning = proto::config::Tuning::of(&target_engine, revision);
            running
                .operate(EngineOp::Tune(tuning))
                .await
                .map_err(|error| {
                    anyhow::anyhow!("the engine did not take the step values: {error}")
                })?;
            info!(
                revision,
                "the schedulers take the step values at their next step"
            );
        }
        if !current.controls.asleep && target.controls.asleep {
            self.sleep(&running).await?;
        }
        {
            let mut serving = service::lock(&self.serving);
            if let Some(mut args) = served {
                args.engine_config = target_engine;
                args.revision = revision;
                serving.0 = Some(args);
            }
            serving.1 = target;
        }
        Ok(ApplyKind::Unchanged)
    }

    /// Resolves once update `number` ended, or once the updater states another update or none.
    async fn ended(
        updater: &crate::updates::Updater,
        number: u64,
        phases: &mut watch::Receiver<Option<(u64, Stage)>>,
    ) {
        while !updater.phase_of(number).is_none_or(Stage::ended) {
            if phases.changed().await.is_err() {
                return;
            }
        }
    }

    /// Waits for the next thing an update's follower acts on: the update's next stage, or the
    /// end of its trial, which commits it. The controllers judge the trial apart from its
    /// followers (`updates::controllers`).
    async fn next_phase(
        updater: &crate::updates::Updater,
        number: u64,
        phases: &mut watch::Receiver<Option<(u64, Stage)>>,
    ) -> Option<Stage> {
        let ends = updater.ends(number);
        let expiry = async {
            match ends {
                Some(ends) => tokio::time::sleep_until(ends.into()).await,
                None => std::future::pending().await,
            }
        };
        tokio::select! {
            changed = phases.changed() => {
                if changed.is_err() {
                    return None;
                }
            }
            () = expiry => updater.conclude(number),
        }
        phases.borrow_and_update();
        updater.phase_of(number)
    }
}

/// Pre-applied step/adapter/control state recorded before starting a generation or program update
/// so that if the update is refused, fails to start, rolls back, or is abandoned, all replicas are
/// restored cleanly to the pre-update configuration.
pub(super) struct GenerationPreRollback {
    pub(super) previous: Config,
    pub(super) stated: ExplicitKeys,
    pub(super) checkpoints: Checkpoints,
    pub(super) previous_revision: u64,
}

impl Replicas {
    /// Follows a generation or program update once across the entire deployment's replicas.
    ///
    /// Aggregating trial baselines across every serving replica in a single follower task prevents
    /// `N` per-replica followers from racing on [`crate::updates::Updater::begin_trial`] and
    /// overwriting the deployment's `Observer` with a single replica's readings.
    #[expect(
        clippy::too_many_arguments,
        reason = "coordinates one generation/program update across replicas with WAL and pre-mutation rollback state"
    )]
    pub(super) async fn follow_generation(
        self: &Arc<Self>,
        wal: &Arc<Wal>,
        updater: &Arc<crate::updates::Updater>,
        number: u64,
        options: &crate::config::UpdateConfig,
        target: Box<Epoch>,
        revision: u64,
        built: Built,
        pre_rollback: Option<Box<GenerationPreRollback>>,
    ) {
        // The engine configuration is the leader's resolved target, whose drafter names the
        // directory the engines opened, which a relaunch and a standby open again.
        let Epoch {
            config,
            engine: target,
        } = *target;
        let config = Box::new(config);
        let mut phases = updater.watch();
        let mut phase = updater.phase_of(number);
        let initial_replicas = self.list();
        let kept_config = Box::new(
            pre_rollback
                .as_ref()
                .map(|pre| pre.previous.clone())
                .or_else(|| initial_replicas.first().map(|replica| replica.config()))
                .unwrap_or_default(),
        );
        let recorder = initial_replicas.first().map(|replica| replica.recorder());
        let mut trial_epoch: Option<u64> = None;
        loop {
            match phase {
                Some(Stage::Trial) if !updater.trial_began(number) => {
                    let serving = self.list();
                    let target_opts = controller_options(&config, None);
                    let kept_opts = controller_options(&kept_config, Some("kept"));
                    let first_epoch = serving
                        .iter()
                        .find_map(|replica| replica.client().map(|client| client.epoch()));
                    let trial_recorder = recorder
                        .clone()
                        .or_else(|| serving.first().map(|replica| replica.recorder()));
                    let counts = trial_recorder
                        .as_ref()
                        .map_or((0, 0), |rec| rec.requests().counts());
                    let began_trial = updater.begin_trial(|switch| {
                        let baselines = serving
                            .iter()
                            .filter_map(|replica| {
                                let epoch = replica.client()?.epoch();
                                Some(TrialBaseline::new(
                                    replica.observer(),
                                    epoch,
                                    Some(epoch),
                                    options.baseline,
                                    switch,
                                ))
                            })
                            .collect();
                        let trial = Trial::begin(baselines, counts, target_opts, kept_opts);
                        match trial_recorder {
                            Some(rec) => trial.over(rec),
                            None => trial,
                        }
                    });
                    if began_trial {
                        let serving_epoch = first_epoch.unwrap_or(0);
                        trial_epoch = Some(serving_epoch);
                        wal.enter_trial(
                            number,
                            crate::leader::wal::TrialScope::Generation {
                                epoch: serving_epoch,
                            },
                        );
                    }
                }
                Some(Stage::Committed) => {
                    wal.commit_trial(number);
                    let restart_standbys = service::lock(&built).is_none();
                    for replica in self.list() {
                        {
                            let mut serving = service::lock(&replica.serving);
                            serving.1 = (*config).clone();
                            if let Some(args) = serving.0.as_mut() {
                                args.engine_config.take_generation(&target);
                                args.revision = revision;
                            }
                        }
                        // A program the serving engines took, the updater has the parked standby
                        // install as well; a generation's change starts it again.
                        if restart_standbys {
                            replica.restart_standby();
                        }
                    }
                    return;
                }
                Some(Stage::RolledBack | Stage::Abandoned) => {
                    if updater.trial_began(number) {
                        let serving_epoch = trial_epoch
                            .or_else(|| {
                                self.list()
                                    .iter()
                                    .find_map(|replica| replica.client().map(|c| c.epoch()))
                            })
                            .unwrap_or(0);
                        settle_rolled_back_trial(
                            wal,
                            updater,
                            number,
                            crate::leader::wal::TrialScope::Generation {
                                epoch: serving_epoch,
                            },
                        );
                    }
                    if let Some(pre) = pre_rollback {
                        Box::pin(self.revert_generation_pre_mutations(*pre)).await;
                    }
                    return;
                }
                None => return,
                Some(Stage::Preparing | Stage::Switching | Stage::Trial) => {}
            }
            phase = Replica::next_phase(updater, number, &mut phases).await;
        }
    }

    /// Reverts step options, memory fractions, controls, observer retention span, and LoRA
    /// adapters that were pre-applied in place ahead of a generation or program update that
    /// subsequently rolled back or was abandoned.
    async fn revert_generation_pre_mutations(&self, pre: GenerationPreRollback) {
        let GenerationPreRollback {
            previous,
            stated,
            checkpoints,
            previous_revision,
        } = pre;
        for replica in self.list() {
            if let Err(error) = Box::pin(replica.apply(
                previous.clone(),
                stated.clone(),
                &checkpoints,
                previous_revision,
            ))
            .await
            {
                warn!(
                    replica = replica.ordinal(),
                    %error,
                    "reverting pre-applied step changes after rolled-back generation update failed"
                );
            }
        }
        self.retain_observer_span(observe_span(&previous));
        if let Err(error) = self.hold_adapters(&previous.controls.adapters).await {
            warn!(
                %error,
                "reverting pre-applied LoRA adapters after rolled-back generation update failed"
            );
        }
    }
}

impl Replica {
    /// Starts the previous epoch's world of this replica again for a rollback, from `args`.
    async fn relaunch_previous(
        self: &Arc<Self>,
        control: &Arc<EngineControl>,
        args: Option<proto::config::EngineArgs>,
    ) -> anyhow::Result<Arc<EngineClient>> {
        let args = args.context("the replica has no served arguments")?;
        let client = self.start_world(control, args).await?;
        info!("the previous epoch started again on the weights it kept");
        Ok(client)
    }

    /// Starts the target's world of this replica again in place of one lost on trial, from the
    /// arguments `args` the target serves with: an update's trial goes on with it.
    pub(super) async fn relaunch_target(
        self: &Arc<Self>,
        control: &Arc<EngineControl>,
        args: proto::config::EngineArgs,
    ) -> anyhow::Result<Arc<EngineClient>> {
        let client = self.start_world(control, args).await?;
        info!("the target lost on trial started again in its place");
        Ok(client)
    }

    /// Starts a world of this replica from `args` at the next launch generations, its statistics
    /// recorded as the replica's.
    async fn start_world(
        self: &Arc<Self>,
        control: &Arc<EngineControl>,
        args: proto::config::EngineArgs,
    ) -> anyhow::Result<Arc<EngineClient>> {
        let generation = control.launch_number();
        let sink = stats_sink(
            Arc::clone(&self.observer),
            self.recorder.clone(),
            self.ordinal,
        );
        let starting = Arc::clone(control);
        let client = Arc::new(
            tokio::task::spawn_blocking(move || {
                starting.start(args, LaunchNumbers::StartingAt(generation), sink)
            })
            .await??,
        );
        self.reload_adapters(&client).await;
        info!(generation, "a world of the replica started");
        Ok(client)
    }
}

/// Private follower-owned execution state for one epoch update followed by
/// [`Replicas::follow_epoch`].
///
/// State owned by [`hlse_core::updater::Updater`] (trial start, kept-on-target and unserved
/// replicas) is read directly from [`crate::updates::Updater::snapshot_of`] and
/// [`crate::updates::Updater::trial_began`] instead of being mirrored here.
pub(super) struct EpochFollow {
    replicas: Arc<Replicas>,
    control: Arc<EngineControl>,
    targets: Vec<(proto::config::EngineArgs, Vec<(String, u64)>)>,
    deployment: Vec<Arc<Replica>>,
    previous: Vec<Arc<Replica>>,
    config: Config,
    epoch: u64,
    keep: bool,
    fraction_boosts: super::super::replica::FractionBoosts,
    observers: Vec<Arc<Observer>>,
    recorder: Recorder,
    // Post-switch follower-owned routing handles, populated once `served >= epoch`.
    before: Vec<(Option<Arc<EngineClient>>, Option<proto::config::EngineArgs>)>,
    config_before: Config,
    beside: Vec<Arc<Replica>>,
    routed: Vec<Arc<Replica>>,
    serving_again: Vec<Option<Arc<EngineClient>>>,
    relaunched: Vec<Option<Result<Vec<u64>, String>>>,
    returned: bool,
    wal_settled: bool,
    /// The targets of a rollback whose hand-back this follower awaits, by launch: each watch
    /// tells the updater once its target is of no use to any request
    /// ([`Self::watch_handed_back`]), and ends with the follower.
    handing_back: BTreeMap<u64, tokio_util::task::AbortOnDropHandle<()>>,
}

impl EpochFollow {
    pub(super) fn new(replicas: Arc<Replicas>, first: &Arc<Replica>, target: EpochTarget) -> Self {
        let EpochTarget {
            control,
            targets,
            moved,
            config,
            epoch,
            keep,
            fraction_boosts,
        } = target;
        let deployment: Vec<Arc<Replica>> = replicas.list();
        let previous: Vec<Arc<Replica>> = moved
            .iter()
            .filter_map(|index| deployment.get(*index).cloned())
            .collect();
        let observers: Vec<Arc<Observer>> = (0..targets.len())
            .map(|index| match previous.get(index) {
                Some(replica) => replica.observer(),
                None => Arc::new(Observer::new(observe_span(&config))),
            })
            .collect();
        let previous_len = previous.len();
        Self {
            replicas,
            control,
            targets,
            deployment,
            previous,
            config: *config,
            epoch,
            keep,
            fraction_boosts,
            observers,
            recorder: first.recorder(),
            before: Vec::new(),
            config_before: Config::default(),
            beside: Vec::new(),
            routed: Vec::new(),
            serving_again: Vec::new(),
            relaunched: vec![None; previous_len],
            returned: false,
            wal_settled: false,
            handing_back: BTreeMap::new(),
        }
    }

    /// Once the update rolls back, awaits for each target that no request needs it any more
    /// ([`EngineClient::handed_back`]) and tells the updater ([`crate::updates::Updater::handed_back`]),
    /// which then stops it without waiting for the target's own `Drained`: the deployment routes
    /// no new request to a target the update returned from, so the target's requests can only
    /// end or continue on the engines that serve again. Each target is watched once.
    fn watch_handed_back(
        &mut self,
        updater: &Arc<crate::updates::Updater>,
        clients: &[Arc<EngineClient>],
    ) {
        for client in clients {
            let (Some(host), Some(launch)) = (client.host(), client.engine()) else {
                continue;
            };
            if self.handing_back.contains_key(&launch) {
                continue;
            }
            let host = host.to_owned();
            let client = Arc::clone(client);
            let updater = Arc::clone(updater);
            let watch = tokio::spawn(async move {
                client.handed_back().await;
                info!(
                    host = %host,
                    launch,
                    "a target the update returned from holds no request any more"
                );
                updater.handed_back(&host, launch);
            });
            self.handing_back
                .insert(launch, tokio_util::task::AbortOnDropHandle::new(watch));
        }
    }

    fn is_partial(&self) -> bool {
        self.previous.len() < self.deployment.len()
    }

    fn replica_previous_launches(&self, index: usize) -> Vec<u64> {
        self.before
            .get(index)
            .and_then(|(client, _)| client.as_deref())
            .map(launches)
            .unwrap_or_default()
    }

    fn is_on_target(&self, snap: Option<&core::UpdateSnapshot>, index: usize) -> bool {
        let Some(snap) = snap else {
            return false;
        };
        let previous = self.replica_previous_launches(index);
        snap.on_target
            .iter()
            .any(|(launch, _)| previous.contains(launch))
    }

    /// Expires pending Storage Server requests of an abandoned/rolled-back target epoch and
    /// restores temporarily raised GPU memory fractions on serving replicas that remain on the
    /// previous epoch.
    async fn restore_serving(&self, kept: Vec<Arc<Replica>>) {
        let control = Arc::clone(&self.control);
        let epoch = self.epoch;
        let expired =
            tokio::task::spawn_blocking(move || control.node_op(NodeOp::ExpirePending { epoch }))
                .await;
        match expired {
            Ok(Ok(_)) => {}
            Ok(Err(error)) => warn!(
                epoch,
                error = format!("{error:#}"),
                "expiring pending Storage Server requests for ended target epoch failed"
            ),
            Err(error) => warn!(
                epoch,
                %error,
                "task expiring pending Storage Server requests failed"
            ),
        }
        let failures = self.fraction_boosts.restore_except(&kept).await;
        if !failures.is_empty() {
            tracing::error!(
                epoch,
                failures = ?failures,
                "restoring temporarily raised GPU memory fractions failed on surviving replicas"
            );
        }
    }

    /// Spawns transfer-interference throttling for the preparation phase; dropping the returned
    /// guard stops the throttle task once preparation completes.
    fn spawn_throttle(
        &self,
        options: &crate::config::UpdateConfig,
        updater: &Arc<crate::updates::Updater>,
    ) -> tokio_util::sync::DropGuard {
        let preparing = tokio_util::sync::CancellationToken::new();
        let guard = preparing.clone().drop_guard();
        let throttled: Vec<_> = self
            .previous
            .iter()
            .filter_map(|replica| {
                let slowdown = options.transfer_slowdown?;
                let serving = replica.client()?;
                let observer = replica.observer();
                let baseline = InterferenceBaseline::new(
                    &observer,
                    serving.epoch(),
                    slowdown,
                    options,
                    Instant::now(),
                );
                Some((observer, baseline))
            })
            .collect();
        let steps = Arc::new(std::sync::Mutex::new(proto::admin::StepTime::default()));
        updater.watch_transfers(Arc::clone(&steps));
        let control = Arc::clone(&self.control);
        tokio::spawn(throttle_control(
            move |halve| match control
                .node_op(NodeOp::ThrottleTransfers { halve })
                .map_err(|error| format!("{error:#}"))?
            {
                NodeReply::ThrottledHosts(hosts) => Ok(hosts),
                _ => Err("unexpected reply throttling transfers".to_owned()),
            },
            throttled,
            preparing,
            steps,
        ));
        guard
    }

    /// Concurrently joins every target replica's engine world, failing fast and abandoning
    /// sibling waits on the first replica failure or if the update ends before all targets join.
    pub(super) async fn join_targets(
        &self,
        updater: &Arc<crate::updates::Updater>,
        number: u64,
        phases: &mut watch::Receiver<Option<(u64, Stage)>>,
    ) -> Option<Vec<Arc<EngineClient>>> {
        let (abandon, abandoned) = match service::Cancel::new() {
            Ok(pair) => pair,
            Err(error) => {
                let reason = format!("awaiting the update's targets: {error}");
                warn!(epoch = self.epoch, "{reason}");
                updater.rollback(proto::admin::Failure::new(
                    proto::admin::FailureKind::PrepareFailed,
                    reason,
                ));
                self.restore_serving(Vec::new()).await;
                return None;
            }
        };
        let progress_bound = self.config.engine.worker.join_timeout;
        let mut joining = tokio::task::JoinSet::new();
        for (index, (target, observer)) in self.targets.iter().zip(&self.observers).enumerate() {
            let ordinal = self
                .previous
                .get(index)
                .map_or(index, |replica| replica.ordinal());
            let sink = stats_sink(Arc::clone(observer), self.recorder.clone(), ordinal);
            let (control, processes, epoch) =
                (Arc::clone(&self.control), target.1.clone(), self.epoch);
            let abandoned = abandoned.clone();
            joining.spawn_blocking(move || {
                let joined =
                    control.join_target(&processes, epoch, sink, &abandoned, progress_bound);
                (index, joined)
            });
        }

        let mut clients: Vec<Option<Arc<EngineClient>>> = vec![None; self.targets.len()];
        loop {
            let next = tokio::select! {
                next = joining.join_next() => next,
                () = Replica::ended(updater, number, phases) => {
                    info!(
                        epoch = self.epoch,
                        "the update ended before its targets joined; the waits for their dials \
                         and starts end with it"
                    );
                    abandon.cancel();
                    while joining.join_next().await.is_some() {}
                    self.restore_serving(Vec::new()).await;
                    return None;
                }
            };
            let Some(outcome) = next else {
                break;
            };
            let reason = match outcome {
                Ok((index, Ok(client))) => {
                    if let Some(slot) = clients.get_mut(index) {
                        *slot = Some(Arc::new(client));
                        continue;
                    }
                    format!(
                        "joining the update's target returned out-of-range replica index {index}"
                    )
                }
                Ok((_, Err(error))) => format!("the update's target did not join: {error:#}"),
                Err(error) => format!("joining the update's target ended: {error}"),
            };
            warn!(epoch = self.epoch, "{reason}");
            abandon.cancel();
            while joining.join_next().await.is_some() {}
            updater.rollback(proto::admin::Failure::new(
                proto::admin::FailureKind::PrepareFailed,
                reason,
            ));
            self.restore_serving(Vec::new()).await;
            return None;
        }
        drop(abandon);
        let clients: Option<Vec<Arc<EngineClient>>> = clients.into_iter().collect();
        let Some(clients) = clients else {
            let reason = "joining the update's targets missed a replica client".to_owned();
            warn!(epoch = self.epoch, "{reason}");
            updater.rollback(proto::admin::Failure::new(
                proto::admin::FailureKind::PrepareFailed,
                reason,
            ));
            self.restore_serving(Vec::new()).await;
            return None;
        };
        // Reinstall every currently loaded LoRA adapter onto every joined target engine before
        // traffic switches to the new epoch so loaded adapters never silently vanish across an
        // epoch update.
        if let Some(adapter_owner) = self.previous.first().or_else(|| self.deployment.first()) {
            for client in &clients {
                adapter_owner.reload_adapters(client).await;
            }
        }
        Some(clients)
    }

    /// Waits until the deployment serves `self.epoch`, restarting any target lost before switch
    /// and returning non-target relaunches deferred until after switch.
    async fn wait_for_switch(
        &self,
        first: &Arc<Replica>,
        updater: &Arc<crate::updates::Updater>,
        number: u64,
        clients: &mut [Arc<EngineClient>],
        route: &mut watch::Receiver<crate::epoch::Route>,
        phases: &mut watch::Receiver<Option<(u64, Stage)>>,
    ) -> Option<Vec<core::Relaunch>> {
        let mut requests = updater.watch_requests();
        let mut phase = updater.phase_of(number);
        let mut deferred: Vec<core::Relaunch> = Vec::new();
        loop {
            if route.borrow_and_update().epoch >= self.epoch {
                return Some(deferred);
            }
            if phase.is_none_or(Stage::ended) {
                for relaunch in deferred {
                    updater.done(|now_ns| {
                        relaunch.failed("the update ended before it was started".to_owned(), now_ns)
                    });
                }
                self.revoke_unproven(updater, clients).await;
                self.restore_serving(Vec::new()).await;
                return None;
            }
            requests.borrow_and_update();
            // A target lost on the way to serving starts again in its place before any request
            // reaches it; the world it started is the one the switch routes to.
            for relaunch in updater.relaunches() {
                let lost = clients
                    .iter()
                    .position(|client| launches(client).contains(&relaunch.launch()));
                let Some(index) = lost else {
                    deferred.push(relaunch);
                    continue;
                };
                let holder = self.previous.get(index).unwrap_or(first);
                let (Some(client), Some(target)) = (clients.get(index), self.targets.get(index))
                else {
                    updater.done(|now_ns| {
                        relaunch
                            .failed(format!("target replica index {index} out of range"), now_ns)
                    });
                    continue;
                };
                let started = restart_target(
                    updater,
                    holder,
                    &self.control,
                    client,
                    target.0.clone(),
                    vec![relaunch],
                )
                .await;
                if let (Some(started), Some(slot)) = (started, clients.get_mut(index)) {
                    *slot = started;
                }
            }
            tokio::select! {
                changed = route.changed() => {
                    if changed.is_err() {
                        return None;
                    }
                }
                changed = requests.changed() => {
                    if changed.is_err() {
                        return None;
                    }
                }
                next = Replica::next_phase(updater, number, phases) => {
                    phase = next;
                }
            }
        }
    }

    fn route(
        &self,
        replicas: &[Arc<Replica>],
        serving: &[Arc<Replica>],
        clients: &[Option<Arc<EngineClient>>],
        keeps: bool,
    ) {
        for (index, replica) in replicas.iter().enumerate() {
            replica.enter_update(routed_client(clients, index), keeps);
        }
        if self.is_partial() {
            self.replicas.replace_serving(self.deployment.clone());
        } else {
            self.replicas.replace_serving(serving.to_vec());
        }
    }

    /// Routes every moved replica onto `clients` (spawning new replicas if the target scaled up)
    /// and updates `self.routed`.
    fn make_whole(&mut self, clients: &[Arc<EngineClient>]) {
        let mut routed: Vec<Arc<Replica>> = Vec::with_capacity(clients.len());
        for (index, (client, (args, _))) in clients.iter().zip(&self.targets).enumerate() {
            let replica = match self.previous.get(index) {
                Some(replica) => Arc::clone(replica),
                None => {
                    let replica = self.replicas.create_replica(
                        &self.config,
                        Arc::clone(client),
                        Arc::clone(&self.observers[index]),
                        self.recorder.clone(),
                        index,
                    );
                    replica.set_control(Arc::clone(&self.control));
                    replica
                }
            };
            replica.set_serving_state(Some(args.clone()), self.config.clone());
            routed.push(replica);
        }
        let target_clients: Vec<_> = clients.iter().cloned().map(Some).collect();
        let mut everyone = routed.clone();
        everyone.extend(self.previous.iter().skip(routed.len()).cloned());
        self.route(&everyone, &routed, &target_clients, self.keep);
        for (replica, client) in routed.iter().zip(clients) {
            tokio::spawn(Arc::clone(replica).watch_engine(Arc::downgrade(client)));
        }
        self.routed = routed;
    }

    /// Retires split-share `beside` replicas once one side takes all new requests again.
    fn retire_beside(&self, leading: &[Arc<Replica>]) {
        self.replicas.end_split();
        for (index, replica) in self.beside.iter().enumerate() {
            if let Some(spread) = index.checked_rem(leading.len()) {
                replica.follow_hold(&leading[spread]);
            }
        }
    }

    /// Snapshots pre-switch serving state and activates targets either as split-share `beside`
    /// replicas or as the whole serving set.
    fn activate_targets(
        &mut self,
        first: &Arc<Replica>,
        clients: &[Arc<EngineClient>],
        route: &mut watch::Receiver<crate::epoch::Route>,
    ) {
        self.before = self
            .previous
            .iter()
            .map(|replica| (replica.client(), replica.served()))
            .collect();
        self.config_before = first.config();
        self.serving_again = self
            .before
            .iter()
            .map(|(client, _)| client.clone())
            .collect();

        let current = *route.borrow_and_update();
        if current.share < core::WHOLE {
            for (index, (client, (args, _))) in clients.iter().zip(&self.targets).enumerate() {
                let replica = self.replicas.create_replica(
                    &self.config,
                    Arc::clone(client),
                    Arc::clone(&self.observers[index]),
                    self.recorder.clone(),
                    self.deployment.len() + index,
                );
                replica.set_control(Arc::clone(&self.control));
                replica.set_served(args.clone());
                replica.enter_update(None, false);
                tokio::spawn(Arc::clone(&replica).watch_engine(Arc::downgrade(client)));
                self.beside.push(replica);
            }
            let mut serving = self.deployment.clone();
            serving.extend(self.beside.iter().cloned());
            self.replicas.replace_serving(serving);
            self.replicas
                .begin_split(self.previous.clone(), self.beside.clone());
            info!(
                epoch = self.epoch,
                replicas = self.beside.len(),
                share = current.share,
                "the update's targets serve a part of the new requests beside the replicas they \
                 replace"
            );
        } else {
            self.make_whole(clients);
            info!(
                epoch = self.epoch,
                replicas = self.routed.len(),
                "the update's target serves the deployment"
            );
        }
    }

    /// Returns unkept moved replicas to their previous epoch configuration and routes to
    /// `self.serving_again`.
    fn go_back(&self, snap: Option<&core::UpdateSnapshot>) {
        for (index, (replica, (_, args))) in self.previous.iter().zip(&self.before).enumerate() {
            if self.is_on_target(snap, index) {
                continue;
            }
            replica.set_serving_state(args.clone(), self.config_before.clone());
        }
        let mut everyone = self.previous.clone();
        everyone.extend(self.routed.iter().skip(self.previous.len()).cloned());
        self.route(&everyone, &self.previous, &self.serving_again, false);
        if self.routed.is_empty() {
            self.retire_beside(&self.previous);
        }
    }

    /// Begins trial observation and WAL trial tracking on the first entry into [`Stage::Trial`].
    fn begin_trial_if_needed(
        &mut self,
        first: &Arc<Replica>,
        updater: &Arc<crate::updates::Updater>,
        number: u64,
        options: &crate::config::UpdateConfig,
        previous_epoch: Option<u64>,
    ) {
        if updater.trial_began(number) {
            return;
        }
        let target_opts = controller_options(&self.config, None);
        let kept_opts = controller_options(&self.config_before, Some("kept"));
        let began_trial = updater.begin_trial(|switch| {
            let baselines = self
                .observers
                .iter()
                .take(self.previous.len())
                .map(|observer| {
                    TrialBaseline::new(
                        Arc::clone(observer),
                        self.epoch,
                        previous_epoch,
                        options.baseline,
                        switch,
                    )
                })
                .collect();
            Trial::begin(
                baselines,
                self.recorder.requests().counts(),
                target_opts,
                kept_opts,
            )
            .over(self.recorder.clone())
        });
        if began_trial {
            first.wal.enter_trial(
                number,
                crate::leader::wal::TrialScope::Epoch { epoch: self.epoch },
            );
        }
    }

    /// Handles target-lost-on-trial and previous-epoch rollback relaunches requested by the
    /// updater.
    async fn handle_relaunches(
        &mut self,
        updater: &Arc<crate::updates::Updater>,
        clients: &mut [Arc<EngineClient>],
        asked: Vec<core::Relaunch>,
    ) {
        let mut wanted: BTreeMap<usize, Vec<core::Relaunch>> = BTreeMap::new();
        let mut lost: BTreeMap<usize, Vec<core::Relaunch>> = BTreeMap::new();
        for relaunch in asked {
            if let Some(index) = clients
                .iter()
                .position(|client| launches(client).contains(&relaunch.launch()))
            {
                lost.entry(index).or_default().push(relaunch);
                continue;
            }
            let replica = (0..self.previous.len()).find(|index| {
                self.before
                    .get(*index)
                    .and_then(|before| before.0.as_ref())
                    .is_some_and(|client| launches(client).contains(&relaunch.launch()))
            });
            match replica {
                Some(index) => wanted.entry(index).or_default().push(relaunch),
                None => updater.done(|now_ns| {
                    relaunch.failed(
                        "no replica of the previous epoch ran the engine".to_owned(),
                        now_ns,
                    )
                }),
            }
        }
        for (index, relaunches) in lost {
            let holder = if self.routed.is_empty() {
                self.beside.get(index).cloned()
            } else {
                self.routed.get(index).cloned()
            };
            let (Some(holder), Some(client), Some(target)) =
                (holder, clients.get(index), self.targets.get(index))
            else {
                for relaunch in relaunches {
                    updater.done(|now_ns| {
                        relaunch
                            .failed(format!("target replica index {index} out of range"), now_ns)
                    });
                }
                continue;
            };
            let started = restart_target(
                updater,
                &holder,
                &self.control,
                client,
                target.0.clone(),
                relaunches,
            )
            .await;
            if let (Some(started), Some(slot)) = (started, clients.get_mut(index)) {
                *slot = started;
                if !self.returned && self.routed.is_empty() {
                    holder.enter_update(Some(Arc::clone(slot)), false);
                } else if !self.returned {
                    let target_clients: Vec<_> = clients.iter().cloned().map(Some).collect();
                    let mut everyone = self.routed.clone();
                    everyone.extend(self.previous.iter().skip(self.routed.len()).cloned());
                    self.route(&everyone, &self.routed, &target_clients, self.keep);
                }
            }
        }
        for (index, relaunches) in wanted {
            self.relaunch_previous_replica(updater, clients, index, relaunches)
                .await;
        }
        self.returned = false;
    }

    async fn relaunch_previous_replica(
        &mut self,
        updater: &Arc<crate::updates::Updater>,
        clients: &[Arc<EngineClient>],
        index: usize,
        relaunches: Vec<core::Relaunch>,
    ) {
        // `self.relaunched[index]` records whether this follower has already attempted (and
        // settled) relaunching `index`; reading `snap.unserved` instead would misclassify a
        // previous engine whose `Drain` command failed delivery before rollback as already
        // settled on its first rollback relaunch attempt.
        let Some(first_attempt) = self.relaunched.get(index).map(Option::is_none) else {
            for relaunch in relaunches {
                updater.done(|now_ns| {
                    relaunch.failed(
                        format!("previous replica index {index} out of range"),
                        now_ns,
                    )
                });
            }
            return;
        };
        if first_attempt {
            let (Some(replica), Some(before)) = (self.previous.get(index), self.before.get(index))
            else {
                for relaunch in relaunches {
                    updater.done(|now_ns| {
                        relaunch.failed(
                            format!("previous replica index {index} out of range"),
                            now_ns,
                        )
                    });
                }
                return;
            };
            let started = replica
                .relaunch_previous(&self.control, before.1.clone())
                .await;
            let outcome = match started {
                Ok(started) => {
                    tokio::spawn(Arc::clone(replica).watch_engine(Arc::downgrade(&started)));
                    let launched = launches(&started);
                    if let Some(slot) = self.serving_again.get_mut(index) {
                        *slot = Some(started);
                    }
                    Ok(launched)
                }
                Err(error) => {
                    let reason = format!("the previous epoch did not start again: {error:#}");
                    tracing::error!(%reason, "the replica's previous engine is lost");
                    if let Some(slot) = self.serving_again.get_mut(index) {
                        *slot = None;
                    }
                    Err(reason)
                }
            };
            if let Some(slot) = self.relaunched.get_mut(index) {
                *slot = Some(outcome);
            }
        }
        let serving_targets = clients.get(index).map(|client| launches(client));
        let stopped = self.replica_previous_launches(index);
        let mut kept = false;
        for relaunch in relaunches {
            let place = stopped
                .iter()
                .position(|launch| *launch == relaunch.launch());
            let outcome = match self.relaunched.get(index).and_then(Option::as_ref) {
                Some(Ok(launched)) => place
                    .and_then(|place| launched.get(place).copied())
                    .ok_or_else(|| {
                        (
                            "the started world has no engine in its place".to_owned(),
                            None,
                        )
                    }),
                Some(Err(reason)) => Err((reason.clone(), serving_targets.clone())),
                None => Err(("the world did not start".to_owned(), None)),
            };
            match outcome {
                Ok(launch) => updater.done(|now_ns| relaunch.started(launch, now_ns)),
                Err((reason, Some(targets))) => {
                    kept |= updater.relaunch_failed(relaunch, reason, targets);
                }
                Err((reason, None)) => {
                    updater.done(|now_ns| relaunch.failed(reason, now_ns));
                }
            }
        }
        if !matches!(self.relaunched.get(index), Some(Some(Err(_)))) || !first_attempt {
            return;
        }
        let Some(replica) = self.previous.get(index) else {
            return;
        };
        if kept {
            if let (Some(client), Some(target)) = (clients.get(index), self.targets.get(index)) {
                let client = Arc::clone(client);
                replica.set_serving_state(Some(target.0.clone()), self.config.clone());
                if self.routed.is_empty() {
                    tokio::spawn(Arc::clone(replica).watch_engine(Arc::downgrade(&client)));
                }
                if let Some(slot) = self.serving_again.get_mut(index) {
                    *slot = Some(client);
                }
                warn!(
                    epoch = self.epoch,
                    replica = replica.ordinal(),
                    "the replica's previous engine did not start again; it stays on the target epoch"
                );
            }
        } else if let Some(before) = self.before.get(index) {
            replica.set_serving_state(before.1.clone(), self.config_before.clone());
            replica.relaunch_lost();
        }
    }

    /// Detaches any target engine whose stop ended without proof once no replica routes to it.
    async fn revoke_unproven(
        &self,
        updater: &Arc<crate::updates::Updater>,
        clients: &[Arc<EngineClient>],
    ) {
        for revoke in updater.revocations() {
            let revoked = clients
                .iter()
                .find(|client| launches(client).contains(&revoke.launch()))
                .cloned();
            if let Some(client) = revoked {
                let _ = tokio::task::spawn_blocking(move || client.detach()).await;
            }
            warn!(
                epoch = self.epoch,
                launch = revoke.launch(),
                "a target whose end was not proven is revoked"
            );
            updater.done(|now_ns| revoke.revoked(now_ns));
        }
    }

    /// Finalizes WAL state, serving routes, replica update flags, and retired-client draining.
    async fn finish(
        mut self,
        first: &Arc<Replica>,
        updater: &Arc<crate::updates::Updater>,
        number: u64,
        phase: Option<Stage>,
        clients: Vec<Arc<EngineClient>>,
    ) {
        if phase == Some(Stage::Committed) {
            self.fraction_boosts.commit_all();
            first.wal.commit_trial(number);
            if !self.returned && self.routed.is_empty() {
                self.make_whole(&clients);
                self.retire_beside(&self.routed);
            }
            // On a partial epoch update, bystander replicas that did not relocate still need their
            // resolved deployment configuration synchronized so `replicas[0].config()` and
            // subsequent updates never observe stale pre-update configuration.
            if self.is_partial() {
                for replica in &self.deployment {
                    if !self
                        .previous
                        .iter()
                        .any(|moved| Arc::ptr_eq(moved, replica))
                    {
                        replica.set_config(self.config.clone());
                        replica.set_max_migrations(self.config.service.migration.max_migrations);
                    }
                }
            }
            if self.config.controls.adapters != self.config_before.controls.adapters
                && let Err(error) = self
                    .replicas
                    .hold_adapters(&self.config.controls.adapters)
                    .await
            {
                warn!(
                    epoch = self.epoch,
                    %error,
                    "synchronizing LoRA adapters after epoch commit failed"
                );
            }
        } else {
            if !self.wal_settled {
                settle_rolled_back_trial(
                    &first.wal,
                    updater,
                    number,
                    crate::leader::wal::TrialScope::Epoch { epoch: self.epoch },
                );
            }
            let snap = updater.snapshot_of(number);
            if !self.returned {
                self.go_back(snap.as_ref());
            }
            // Drain any remaining `LeaderRequest::Revoke` produced on or after rollback/abandon
            // once no replica routes to the target epoch so the updater can always quiesce.
            self.revoke_unproven(updater, &clients).await;
            let kept = self
                .previous
                .iter()
                .enumerate()
                .filter(|(index, _)| self.is_on_target(snap.as_ref(), *index))
                .map(|(_, replica)| Arc::clone(replica))
                .collect();
            self.restore_serving(kept).await;
        }
        let active = self.replicas.list();
        for replica in self.previous.iter().chain(&self.routed) {
            if !active.iter().any(|live| Arc::ptr_eq(live, replica)) {
                replica.leave_update(false);
            }
        }
        for replica in &active {
            replica.leave_update(true);
        }

        // Every engine client the update held is released immediately if still routed, or once
        // drained otherwise (`release_drained`).
        let (serving, retired): (Vec<Arc<EngineClient>>, Vec<Arc<EngineClient>>) = self
            .before
            .into_iter()
            .filter_map(|(client, _)| client)
            .chain(self.serving_again.into_iter().flatten())
            .chain(clients)
            .partition(|client| {
                active.iter().any(|replica| {
                    replica
                        .client()
                        .is_some_and(|routed| Arc::ptr_eq(&routed, client))
                })
            });
        drop(serving);
        release_drained(retired);
    }
}

impl Replicas {
    /// Follows an epoch update across the deployment's replicas.
    pub(super) async fn follow_epoch(
        self: &Arc<Self>,
        first: &Arc<Replica>,
        updater: &Arc<crate::updates::Updater>,
        number: u64,
        options: &crate::config::UpdateConfig,
        target: EpochTarget,
    ) {
        let mut follow = EpochFollow::new(Arc::clone(self), first, target);
        let mut phases = updater.watch();
        let mut requests = updater.watch_requests();
        let preparation = follow.spawn_throttle(options, updater);

        let Some(mut clients) = follow.join_targets(updater, number, &mut phases).await else {
            return;
        };

        let mut route = self.epochs().route();
        let Some(mut deferred) = follow
            .wait_for_switch(
                first,
                updater,
                number,
                &mut clients,
                &mut route,
                &mut phases,
            )
            .await
        else {
            return;
        };
        drop(preparation);

        follow.activate_targets(first, &clients, &mut route);

        let previous_epoch = follow
            .before
            .iter()
            .find_map(|(client, _)| client.as_ref())
            .map(|client| client.epoch());
        let mut phase = updater.phase_of(number);
        while phase.is_some_and(|phase| !phase.ended()) {
            if phase == Some(Stage::Trial) {
                follow.begin_trial_if_needed(first, updater, number, options, previous_epoch);
            }
            requests.borrow_and_update();
            let mut asked = std::mem::take(&mut deferred);
            asked.extend(updater.relaunches());
            if !asked.is_empty() {
                follow.handle_relaunches(updater, &mut clients, asked).await;
                phase = updater.phase_of(number);
                continue;
            }
            // Read `(epoch, share)` from one atomic snapshot so a rollback announcing
            // `(previous_epoch, WHOLE)` can never be observed as `(target_epoch, WHOLE)`.
            let current_route = *route.borrow_and_update();
            if !follow.returned && current_route.epoch < follow.epoch {
                follow.returned = true;
                if !follow.wal_settled {
                    settle_rolled_back_trial(
                        &first.wal,
                        updater,
                        number,
                        crate::leader::wal::TrialScope::Epoch {
                            epoch: follow.epoch,
                        },
                    );
                    follow.wal_settled = true;
                }
                let snap = updater.snapshot_of(number);
                follow.go_back(snap.as_ref());
                warn!(
                    epoch = follow.epoch,
                    "the update returns the deployment to the previous epoch"
                );
            }
            if !follow.returned
                && follow.routed.is_empty()
                && current_route.epoch >= follow.epoch
                && current_route.share >= core::WHOLE
            {
                follow.make_whole(&clients);
                follow.retire_beside(&follow.routed);
                info!(
                    epoch = follow.epoch,
                    replicas = follow.routed.len(),
                    "the update's targets take every new request"
                );
            }
            if follow.returned {
                follow.watch_handed_back(updater, &clients);
                follow.revoke_unproven(updater, &clients).await;
            }
            tokio::select! {
                changed = route.changed() => {
                    if changed.is_err() {
                        break;
                    }
                }
                changed = requests.changed() => {
                    if changed.is_err() {
                        break;
                    }
                }
                next = Replica::next_phase(updater, number, &mut phases) => phase = next,
            }
        }

        follow.finish(first, updater, number, phase, clients).await;
    }
}

/// Holds `clients`, the engine clients an epoch update retired (the previous epoch's after a
/// commit, the targets' after a rollback, an engine a relaunch replaced), until no request is in
/// flight on any of them, then releases them.
///
/// An engine reports `Drained` on its process link once each request it ran ended migratable
/// and those ends were written to its request link; the two are separate connections, and over
/// TCP the report can reach this daemon, and the update commit, before the ends do. A retired
/// client's last reference is the update's, and the last reference to the client of an engine
/// whose process another connection supervises (every update's target, and so every previous
/// epoch after the first update) lets go of its link ([`EngineClient::detach`]); the link's end
/// then answers each request still in flight with an error instead of the migration its engine
/// sent. So each client is kept until [`EngineClient::drained`] resolves.
///
/// The wait ends: a request in flight ends by its terminal event, which its engine wrote before
/// it reported `Drained`, or by the end of its engine's link, which drains every request left
/// ([`EngineClient::drained`] resolves on it). A committed update stopped every engine of the
/// previous epoch as its switch ended (the updater's `Stop`), a rollback stops or revokes the
/// targets, and an engine a relaunch replaced was stopped or lost before it; the link of a
/// stopped engine closes with its end proven (the engine's report that it stopped, or the stop's
/// answer), and its close migrates every request still in flight as lost, which leaves the
/// client nothing in flight. A client that serves on is not held here: under steady load it
/// might never be idle, and its hold owns its release.
fn release_drained(clients: Vec<Arc<EngineClient>>) {
    if clients.is_empty() {
        return;
    }
    tokio::spawn(async move {
        for client in &clients {
            client.drained().await;
        }
        // The last reference to a client lets go of its link, which joins the link's reader
        // thread: off the runtime's workers.
        let _ = tokio::task::spawn_blocking(move || drop(clients)).await;
    });
}
