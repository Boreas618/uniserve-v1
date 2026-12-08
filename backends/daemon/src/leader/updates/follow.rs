//! Per-replica and replica-set update followers (`impl Replica`, `impl Replicas`).

use super::*;

/// Settles the WAL's active trial state when a generation or epoch update ends without committing.
///
/// Fault-driven rollbacks (non-finite logits, engine/device faults, stalls, crashes, or engine
/// self-rollbacks) invoke [`crate::leader::wal::Wal::plan_soft_fault_recovery`] so streams that
/// emitted untrusted trial tokens terminate cleanly instead of stitching contradictory text.
/// Healthy rollbacks (operator `SIGINT`, controller returning to kept options, or deadline
/// expiration) clear trial tracking via [`crate::leader::wal::Wal::cancel_trial`] so healthy
/// in-flight streams continue uninterrupted on the kept generation or epoch.
fn settle_rolled_back_trial(
    wal: &crate::leader::wal::Wal,
    updater: &crate::updates::Updater,
    number: u64,
    scope: &str,
) {
    let failure = updater.failure_of(number);
    if crate::leader::wal::requires_soft_fault_recovery(failure.as_ref()) {
        let reason = failure.as_ref().map_or_else(
            || format!("{scope} update {number} rolled back after fault"),
            |f| {
                format!(
                    "{scope} update {number} rolled back ({}): {}",
                    f.kind, f.reason
                )
            },
        );
        let plan = wal.plan_soft_fault_recovery(reason);
        for action in &plan.actions {
            match action {
                crate::leader::wal::RecoveryAction::TerminateStream {
                    request_id,
                    emitted_cursor,
                    trial_start_emitted,
                    reason,
                } => {
                    tracing::debug!(
                        update = number,
                        scope,
                        request = request_id.0,
                        emitted_cursor,
                        trial_start_emitted,
                        reason,
                        "soft-fault rollback terminated and woke tainted stream"
                    );
                }
                crate::leader::wal::RecoveryAction::RestoreAndRecomputeTail {
                    request_id,
                    committed_len,
                    recompute_tail_tokens,
                    ..
                } => {
                    tracing::debug!(
                        update = number,
                        scope,
                        request = request_id.0,
                        committed_len,
                        tail_tokens = recompute_tail_tokens.len(),
                        "soft-fault rollback rewound untainted stream to committed checkpoint tail"
                    );
                }
            }
        }
        info!(
            update = number,
            scope,
            terminated_streams = plan.terminated_count(),
            restored_streams = plan.restored_count(),
            "settled soft-fault WAL recovery after fault rollback"
        );
    } else {
        wal.cancel_trial(number);
        info!(
            update = number,
            scope,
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
        stated: Stated,
        checkpoints: &Checkpoints,
        revision: u64,
    ) -> Result<Convergence, UpdateError> {
        // The target's checkpoints were resolved before the change took the deployment's turn
        // or any lock ([`super::prepare::resolve_checkpoints`]): nothing downloads under this
        // lock.
        let _replacing = self
            .replacing
            .try_lock()
            .map_err(|_| UpdateError::InProgress)?;
        let current = service::lock(&self.config).clone();
        let changes = proto::reload::changes(Some(&current), &target);
        if changes.is_empty() {
            *service::lock(&self.config) = target;
            return Ok(Convergence::Unchanged);
        }
        if Effects::of(&changes).daemon {
            let mut next = current;
            next.take(&target, Effect::Daemon);
            return Ok(Convergence::Daemon {
                config: Box::new(next),
            });
        }
        let served = service::lock(&self.served)
            .clone()
            .ok_or(UpdateError::NoEngine)?;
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
    ) -> Result<Convergence, UpdateError> {
        let unmoved: Vec<_> = changes
            .iter()
            .filter(|change| !matches!(change.effect, Effect::Step | Effect::Order))
            .map(|change| change.path.as_str())
            .collect();
        if !unmoved.is_empty() {
            return Err(UpdateError::Refused(format!(
                "no form of update moves the change of {}",
                unmoved.join(", ")
            )));
        }
        let running = self.hold.client().ok_or(UpdateError::NoEngine)?;
        if current.asleep && !target.asleep {
            self.wake(&running).await?;
        }
        if current.paused != target.paused {
            if target.paused {
                self.pause();
            } else {
                self.resume();
            }
        }
        if current.moe_config.expert_order != target.moe_config.expert_order {
            experts::reorder(
                self.ordinal,
                &running,
                &current.moe_config.expert_order,
                &target.moe_config.expert_order,
                || {
                    if let Some(served) = service::lock(&self.served).as_mut() {
                        served.engine_config.moe.expert_order =
                            target.moe_config.expert_order.clone();
                    }
                },
            )
            .await?;
        }
        if current.flush != target.flush {
            self.flush_cache(&running);
        }
        if current.migration_config.max_migrations != target.migration_config.max_migrations {
            self.set_max_migrations(target.migration_config.max_migrations);
        }
        if current.kv_cache_config.checkpoint_interval != target.kv_cache_config.checkpoint_interval
        {
            self.set_checkpoint_interval(target.kv_cache_config.checkpoint_interval.get());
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
        if !current.asleep && target.asleep {
            self.sleep(&running).await?;
        }
        if let Some(mut args) = served {
            args.engine_config = target_engine;
            args.revision = revision;
            *service::lock(&self.served) = Some(args);
        }
        *service::lock(&self.config) = target;
        Ok(Convergence::InPlace)
    }

    /// Resolves once update `number` ended, or once the updater states another update or none.
    async fn ended(
        updater: &crate::updates::Updater,
        number: u64,
        phases: &mut watch::Receiver<Option<(u64, Phase)>>,
    ) {
        while !updater.phase_of(number).is_none_or(Phase::ended) {
            if phases.changed().await.is_err() {
                return;
            }
        }
    }

    /// Waits for the next thing an update's follower acts on: the update's next phase, or the
    /// end of its trial, which commits it. The controllers judge the trial apart from its
    /// followers (`updates::controllers`).
    async fn next_phase(
        updater: &crate::updates::Updater,
        number: u64,
        phases: &mut watch::Receiver<Option<(u64, Phase)>>,
    ) -> Option<Phase> {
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

    /// Follows a generation update for this replica.
    pub(crate) async fn follow_generation(
        self: &Arc<Self>,
        updater: &Arc<crate::updates::Updater>,
        number: u64,
        options: &crate::config::UpdateConfig,
        target: Epoch,
        revision: u64,
        built: Built,
    ) {
        // The engine configuration is the leader's resolved target, whose drafter names the
        // directory the engines opened, which a relaunch and a standby open again.
        let Epoch {
            config,
            engine: target,
        } = target;
        let mut phases = updater.watch();
        let mut began = false;
        let mut phase = updater.phase_of(number);
        let kept_config = self.config();
        loop {
            match phase {
                Some(Phase::Trial) if !began => {
                    let epoch = self.hold.client().map(|client| client.epoch());
                    let target_opts = controller_options(&config, None);
                    let kept_opts = controller_options(&kept_config, Some("kept"));
                    let began_trial = updater.begin_trial(|switch| {
                        Trial::begin(
                            epoch
                                .map(|epoch| {
                                    TrialBaseline::new(
                                        Arc::clone(&self.observer),
                                        epoch,
                                        Some(epoch),
                                        options.baseline,
                                        switch,
                                    )
                                })
                                .into_iter()
                                .collect(),
                            self.recorder.requests().counts(),
                            target_opts,
                            kept_opts,
                        )
                        .over(self.recorder.clone())
                    });
                    began = began_trial;
                    if began {
                        self.wal.enter_trial(number);
                    }
                }
                Some(Phase::Committed) => {
                    self.wal.commit_trial(number);
                    *service::lock(&self.config) = config;
                    if let Some(args) = service::lock(&self.served).as_mut() {
                        args.engine_config.take_generation(&target);
                        args.revision = revision;
                    }
                    // A program the serving engines took, the updater has the parked standby
                    // install as well; a generation's change starts it again.
                    if service::lock(&built).is_none() {
                        self.restart_standby();
                    }
                    return;
                }
                Some(Phase::RolledBack | Phase::Abandoned) => {
                    if began {
                        settle_rolled_back_trial(&self.wal, updater, number, "generation");
                    }
                    return;
                }
                None => return,
                Some(Phase::Preparing | Phase::Switching | Phase::Trial) => {}
            }
            phase = Self::next_phase(updater, number, &mut phases).await;
        }
    }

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
        let EpochTarget {
            control,
            targets,
            moved,
            config,
            epoch,
            keep,
            raised_fractions,
        } = target;
        let config = *config;
        let recorder = first.recorder();
        let deployment: Vec<Arc<Replica>> = self.list();
        // The update ends without committing: expire any pending Storage Server requests of the
        // abandoned/rolled-back target epoch (lifting reclaim pressure on serving epochs), and
        // restore any temporarily raised GPU fractions on serving replicas that remain on the
        // previous epoch (a replica `kept` on the target epoch keeps its own shares). Held
        // sanitizers are released by the core `Updater` itself
        // (`Output::HoldSanitizer { held: false }`).
        let restore_serving = |kept: Vec<Arc<Replica>>| {
            let control = Arc::clone(&control);
            let deployment = deployment.clone();
            let raised = raised_fractions.clone();
            async move {
                let expired = tokio::task::spawn_blocking(move || {
                    control.node_op(NodeOp::ExpirePending { epoch })
                })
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
                for (index, prev_dep, prev_groups) in raised {
                    let Some(replica) = deployment.get(index) else {
                        continue;
                    };
                    if kept.iter().any(|kept| Arc::ptr_eq(kept, replica)) {
                        continue;
                    }
                    if let Some(client) = replica.client() {
                        let _ = client
                            .operate(EngineOp::LowerFractions {
                                deployment: prev_dep,
                                groups: prev_groups,
                            })
                            .await;
                    }
                }
            }
        };
        let previous: Vec<Arc<Replica>> = moved
            .iter()
            .filter_map(|index| deployment.get(*index).cloned())
            .collect();
        let partial = previous.len() < deployment.len();
        let mut phases = updater.watch();

        let preparing = tokio_util::sync::CancellationToken::new();
        let preparation = preparing.clone().drop_guard();
        let throttled: Vec<_> = previous
            .iter()
            .filter_map(|replica| {
                let slowdown = options.transfer_slowdown?;
                let serving = replica.client()?;
                let observer = replica.observer();
                let limiter = StepRateLimiter::new(
                    &observer,
                    serving.epoch(),
                    slowdown,
                    options,
                    Instant::now(),
                );
                Some((observer, limiter))
            })
            .collect();
        let steps = Arc::new(std::sync::Mutex::new(proto::admin::StepTime::default()));
        updater.watch_transfers(Arc::clone(&steps));
        tokio::spawn(throttle_control(
            Arc::new(ControlThrottle(Arc::clone(&control))) as Arc<dyn Throttle>,
            throttled,
            preparing,
            steps,
        ));

        let (abandon, abandoned) = match service::Cancel::new() {
            Ok(pair) => pair,
            Err(error) => {
                let reason = format!("awaiting the update's targets: {error}");
                warn!(epoch, "{reason}");
                updater.rollback(proto::admin::Failure::new(
                    proto::admin::FailureKind::PrepareFailed,
                    reason,
                ));
                restore_serving(Vec::new()).await;
                return;
            }
        };
        let observers: Vec<Arc<Observer>> = (0..targets.len())
            .map(|index| match previous.get(index) {
                Some(replica) => replica.observer(),
                None => Arc::new(Observer::new(observe_span(options))),
            })
            .collect();
        let joining =
            targets
                .iter()
                .zip(&observers)
                .enumerate()
                .map(|(index, (target, observer))| {
                    let ordinal = previous
                        .get(index)
                        .map_or(index, |replica| replica.ordinal());
                    let sink = stats_sink(Arc::clone(observer), recorder.clone(), ordinal);
                    let (control, processes) = (Arc::clone(&control), target.1.clone());
                    let abandoned = abandoned.clone();
                    tokio::task::spawn_blocking(move || {
                        control.join_target(&processes, epoch, sink, &abandoned)
                    })
                });
        let joined = tokio::select! {
            joined = futures::future::join_all(joining) => joined,
            () = Replica::ended(updater, number, &mut phases) => {
                info!(
                    epoch,
                    "the update ended before its targets joined; the waits for their dials end \
                     with it"
                );
                abandon.cancel();
                restore_serving(Vec::new()).await;
                return;
            }
        };
        drop(abandon);
        let mut clients: Vec<Arc<EngineClient>> = Vec::with_capacity(targets.len());
        for joined in joined {
            let reason = match joined {
                Ok(Ok(client)) => {
                    clients.push(Arc::new(client));
                    continue;
                }
                Ok(Err(error)) => format!("the update's target did not join: {error:#}"),
                Err(error) => format!("joining the update's target ended: {error}"),
            };
            warn!(epoch, "{reason}");
            updater.rollback(proto::admin::Failure::new(
                proto::admin::FailureKind::PrepareFailed,
                reason,
            ));
            restore_serving(Vec::new()).await;
            return;
        }

        let mut served = self.epochs().served();
        let mut phase = updater.phase_of(number);
        // The relaunches asked before any target serves, of engines that are no target: the loop
        // after the switch starts them, as it starts those it is asked for.
        let mut deferred: Vec<core::Relaunch> = Vec::new();
        loop {
            if *served.borrow_and_update() >= epoch {
                break;
            }
            if phase.is_none_or(Phase::ended) {
                for relaunch in deferred {
                    updater.done(|now_ns| {
                        relaunch.failed("the update ended before it was started".to_owned(), now_ns)
                    });
                }
                restore_serving(Vec::new()).await;
                return;
            }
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
                let holder = previous.get(index).unwrap_or(first);
                let started = restart_target(
                    updater,
                    holder,
                    &control,
                    &clients[index],
                    targets[index].0.clone(),
                    vec![relaunch],
                )
                .await;
                if let Some(started) = started {
                    clients[index] = started;
                }
            }
            tokio::select! {
                changed = served.changed() => {
                    if changed.is_err() {
                        return;
                    }
                }
                () = updater.relaunch_wanted() => {}
                next = Replica::next_phase(updater, number, &mut phases) => {
                    phase = next;
                }
            }
        }
        drop(preparation);

        let before: Vec<_> = previous
            .iter()
            .map(|replica| (replica.client(), replica.served()))
            .collect();
        let config_before = first.config();

        let route = |replicas: &[Arc<Replica>],
                     serving: &[Arc<Replica>],
                     clients: &[Option<Arc<EngineClient>>],
                     keeps: bool| {
            for (index, replica) in replicas.iter().enumerate() {
                replica.enter_update(routed_client(clients, index), keeps);
            }
            if partial {
                self.replace_serving(deployment.clone());
            } else {
                self.replace_serving(serving.to_vec());
            }
        };
        // Every new request of the moved replicas goes to the targets: each moved replica's hold
        // follows its target (a target beyond them is a replica of its own), and the requests the
        // previous epoch's drain migrates follow the holds. Returns the replicas that route to the
        // targets and every replica whose hold the update moved.
        let make_whole = |clients: &[Arc<EngineClient>]| {
            let mut routed: Vec<Arc<Replica>> = Vec::with_capacity(clients.len());
            for (index, (client, (args, _))) in clients.iter().zip(&targets).enumerate() {
                let replica = match previous.get(index) {
                    Some(replica) => Arc::clone(replica),
                    None => {
                        let replica = self.create_replica(
                            &config,
                            Arc::clone(client),
                            Arc::clone(&observers[index]),
                            recorder.clone(),
                            index,
                        );
                        replica.set_control(Arc::clone(&control));
                        replica
                    }
                };
                replica.set_served(args.clone());
                replica.set_config(config.clone());
                routed.push(replica);
            }
            let target_clients: Vec<_> = clients.iter().cloned().map(Some).collect();
            let mut everyone = routed.clone();
            everyone.extend(previous.iter().skip(routed.len()).cloned());
            route(&everyone, &routed, &target_clients, keep);
            for (replica, client) in routed.iter().zip(clients) {
                tokio::spawn(Arc::clone(replica).watch_engine(Arc::downgrade(client)));
            }
            (routed, everyone)
        };
        // Once one side takes every new request again, the target replicas that served beside
        // the moved ones take none: the requests they still hold migrate wherever the replica of
        // their index sends its own. They stay under the update, so none recovers an engine.
        let retire_beside = |beside: &[Arc<Replica>], leading: &[Arc<Replica>]| {
            self.end_split();
            for (index, replica) in beside.iter().enumerate() {
                if let Some(spread) = index.checked_rem(leading.len()) {
                    replica.follow_hold(&leading[spread]);
                }
            }
        };

        // With a part share each target serves as a replica of its own beside the replica it
        // replaces, which serves on in the previous epoch: the new requests of the moved replicas
        // are split between the two sides (`Replicas::excluded`) until the share is whole.
        let mut share = self.epochs().share();
        let mut beside: Vec<Arc<Replica>> = Vec::new();
        let mut routed: Vec<Arc<Replica>> = Vec::new();
        if *share.borrow_and_update() < core::WHOLE {
            for (index, (client, (args, _))) in clients.iter().zip(&targets).enumerate() {
                let replica = self.create_replica(
                    &config,
                    Arc::clone(client),
                    Arc::clone(&observers[index]),
                    recorder.clone(),
                    deployment.len() + index,
                );
                replica.set_control(Arc::clone(&control));
                replica.set_served(args.clone());
                replica.enter_update(None, false);
                tokio::spawn(Arc::clone(&replica).watch_engine(Arc::downgrade(client)));
                beside.push(replica);
            }
            let mut serving = deployment.clone();
            serving.extend(beside.iter().cloned());
            self.replace_serving(serving);
            self.begin_split(previous.clone(), beside.clone());
            info!(
                epoch,
                replicas = beside.len(),
                share = *share.borrow(),
                "the update's targets serve a part of the new requests beside the replicas they \
                 replace"
            );
        } else {
            (routed, _) = make_whole(&clients);
            info!(
                epoch,
                replicas = routed.len(),
                "the update's target serves the deployment"
            );
        }

        // The update goes back to the previous epoch: the moved replicas serve their previous
        // configuration again, every replica the update moved routing to the engines
        // `serving_again` names (each moved replica's engine before the update, the world a
        // rollback started in its place, or the target that keeps serving it), and the targets
        // that served beside them retire. A replica `on_target` names stays on the target epoch,
        // with the target's configuration.
        let go_back = |routed: &[Arc<Replica>],
                       serving_again: &[Option<Arc<EngineClient>>],
                       on_target: &[bool]| {
            for ((replica, (_, args)), kept) in previous.iter().zip(&before).zip(on_target) {
                if *kept {
                    continue;
                }
                replica.replace_served(args.clone());
                replica.set_config(config_before.clone());
            }
            let mut everyone = previous.clone();
            everyone.extend(routed.iter().skip(previous.len()).cloned());
            route(&everyone, &previous, serving_again, false);
            if routed.is_empty() {
                retire_beside(&beside, &previous);
            }
        };

        let previous_epoch = before
            .iter()
            .find_map(|(client, _)| client.as_ref())
            .map(|client| client.epoch());
        let mut began = false;
        let mut serving_again: Vec<Option<Arc<EngineClient>>> =
            before.iter().map(|(client, _)| client.clone()).collect();
        let mut relaunched: Vec<Option<Result<Vec<u64>, String>>> = vec![None; previous.len()];
        // The moved replicas whose previous engine did not start again, by index: those the
        // update keeps on the target epoch, served by their targets, and those it left serving
        // nothing, whose engine starts again outside the update.
        let mut on_target = vec![false; previous.len()];
        let mut recovering = vec![false; previous.len()];
        let mut returned = false;
        let mut wal_settled = false;
        let mut phase = updater.phase_of(number);
        while phase.is_some_and(|phase| !phase.ended()) {
            if phase == Some(Phase::Trial) && !began {
                let judged = || observers.iter().take(previous.len());
                let target_opts = controller_options(&config, None);
                let kept_opts = controller_options(&config_before, Some("kept"));
                let began_trial = updater.begin_trial(|switch| {
                    let baselines = judged()
                        .map(|observer| {
                            TrialBaseline::new(
                                Arc::clone(observer),
                                epoch,
                                previous_epoch,
                                options.baseline,
                                switch,
                            )
                        })
                        .collect();
                    Trial::begin(
                        baselines,
                        recorder.requests().counts(),
                        target_opts,
                        kept_opts,
                    )
                    .over(recorder.clone())
                });
                began = began_trial;
                if began {
                    first.wal.enter_trial(number);
                }
            }
            // The engines of the previous epoch the rollback starts again, by replica: a replica's
            // world starts once, and each engine's start is reported by consuming its relaunch.
            let mut asked = std::mem::take(&mut deferred);
            asked.extend(updater.relaunches());
            if !asked.is_empty() {
                let mut wanted: BTreeMap<usize, Vec<core::Relaunch>> = BTreeMap::new();
                let mut lost: BTreeMap<usize, Vec<core::Relaunch>> = BTreeMap::new();
                for relaunch in asked {
                    // A target lost on trial: its world starts again in its place.
                    if let Some(index) = clients
                        .iter()
                        .position(|client| launches(client).contains(&relaunch.launch()))
                    {
                        lost.entry(index).or_default().push(relaunch);
                        continue;
                    }
                    let replica = (0..previous.len()).find(|index| {
                        before[*index]
                            .0
                            .as_ref()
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
                    // The replica that routes to the target: its own while the targets take a
                    // part share, else the moved replica.
                    let holder = if routed.is_empty() {
                        Arc::clone(&beside[index])
                    } else {
                        Arc::clone(&routed[index])
                    };
                    let started = restart_target(
                        updater,
                        &holder,
                        &control,
                        &clients[index],
                        targets[index].0.clone(),
                        relaunches,
                    )
                    .await;
                    if let Some(started) = started {
                        clients[index] = started;
                        // The replica's hold follows the target's new world unless the update
                        // already went back.
                        if !returned && routed.is_empty() {
                            holder.enter_update(Some(Arc::clone(&clients[index])), false);
                        } else if !returned {
                            let target_clients: Vec<_> =
                                clients.iter().cloned().map(Some).collect();
                            let mut everyone = routed.clone();
                            everyone.extend(previous.iter().skip(routed.len()).cloned());
                            route(&everyone, &routed, &target_clients, keep);
                        }
                    }
                }
                for (index, relaunches) in wanted {
                    if relaunched[index].is_none() {
                        let replica = &previous[index];
                        let started = replica
                            .relaunch_previous(&control, before[index].1.clone())
                            .await;
                        relaunched[index] = Some(match started {
                            Ok(started) => {
                                tokio::spawn(
                                    Arc::clone(replica).watch_engine(Arc::downgrade(&started)),
                                );
                                let launched = launches(&started);
                                serving_again[index] = Some(started);
                                Ok(launched)
                            }
                            Err(error) => {
                                let reason =
                                    format!("the previous epoch did not start again: {error:#}");
                                tracing::error!(%reason, "the replica's previous engine is lost");
                                serving_again[index] = None;
                                Err(reason)
                            }
                        });
                    }
                    // The target engines that still serve the replica, which the update may keep
                    // serving it when its previous world did not start again.
                    let serving_targets = clients.get(index).map(|client| launches(client));
                    let stopped = before[index].0.as_deref().map(launches).unwrap_or_default();
                    let mut kept = false;
                    for relaunch in relaunches {
                        // The world starts again rank for rank: the engine of the stopped
                        // world's rank is the new world's of the same place.
                        let place = stopped
                            .iter()
                            .position(|launch| *launch == relaunch.launch());
                        let outcome = match &relaunched[index] {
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
                    if !matches!(relaunched[index], Some(Err(_)))
                        || on_target[index]
                        || recovering[index]
                    {
                        continue;
                    }
                    let replica = &previous[index];
                    if kept {
                        // The replica stays on the target epoch: it serves the target's
                        // arguments and configuration, routes to the target's world (`go_back`)
                        // and watches it as its engine, which with a part share only the
                        // target's own replica did.
                        let client = Arc::clone(&clients[index]);
                        replica.set_served(targets[index].0.clone());
                        replica.set_config(config.clone());
                        if routed.is_empty() {
                            tokio::spawn(Arc::clone(replica).watch_engine(Arc::downgrade(&client)));
                        }
                        serving_again[index] = Some(client);
                        on_target[index] = true;
                        warn!(
                            epoch,
                            replica = replica.ordinal(),
                            "the replica's previous engine did not start again; it stays on the \
                             target epoch"
                        );
                    } else {
                        // Nothing of the update serves the replica: its requests wait in its hold
                        // while its previous epoch's engine starts again, and keep waiting should
                        // that start fail too.
                        replica.replace_served(before[index].1.clone());
                        replica.set_config(config_before.clone());
                        replica.relaunch_lost();
                        recovering[index] = true;
                    }
                }
                returned = false;
                phase = updater.phase_of(number);
                continue;
            }
            if !returned && *served.borrow_and_update() < epoch {
                returned = true;
                if began && !wal_settled {
                    settle_rolled_back_trial(&first.wal, updater, number, "epoch");
                    wal_settled = true;
                }
                go_back(&routed, &serving_again, &on_target);
                warn!(
                    epoch,
                    "the update returns the deployment to the previous epoch"
                );
            }
            // A part share made whole (by a steer, or by the commit) sends every new request of
            // the moved replicas to the targets, and the previous epoch drains.
            if !returned && routed.is_empty() && *share.borrow_and_update() >= core::WHOLE {
                (routed, _) = make_whole(&clients);
                retire_beside(&beside, &routed);
                info!(
                    epoch,
                    replicas = routed.len(),
                    "the update's targets take every new request"
                );
            }
            // A target whose stop ended without proof may serve on: the rollback revokes it once
            // no replica routes to the target's epoch. Its connection closes, so its requests end,
            // and the rollback's claims then retire the epoch's storage.
            if returned {
                let revocations = updater.revocations();
                for revoke in revocations {
                    let revoked = clients
                        .iter()
                        .find(|client| launches(client).contains(&revoke.launch()))
                        .cloned();
                    if let Some(client) = revoked {
                        let _ = tokio::task::spawn_blocking(move || client.detach()).await;
                    }
                    warn!(
                        epoch,
                        launch = revoke.launch(),
                        "a target whose end was not proven is revoked"
                    );
                    updater.done(|now_ns| revoke.revoked(now_ns));
                }
            }
            tokio::select! {
                changed = served.changed() => {
                    if changed.is_err() {
                        break;
                    }
                }
                () = updater.relaunch_wanted() => {}
                () = updater.revocation_wanted() => {}
                changed = share.changed(), if routed.is_empty() && !returned => {
                    if changed.is_err() {
                        break;
                    }
                }
                next = Replica::next_phase(updater, number, &mut phases) => phase = next,
            }
        }

        if phase == Some(Phase::Committed) {
            first.wal.commit_trial(number);
        }
        // A commit makes a part share whole before the update ends; should both reach this loop at
        // once, the targets take every new request now.
        if phase == Some(Phase::Committed) && !returned && routed.is_empty() {
            (routed, _) = make_whole(&clients);
            retire_beside(&beside, &routed);
        }
        if phase != Some(Phase::Committed) {
            if began && !wal_settled {
                settle_rolled_back_trial(&first.wal, updater, number, "epoch");
            }
            if !returned {
                go_back(&routed, &serving_again, &on_target);
            }
        }
        if phase != Some(Phase::Committed) {
            let kept = previous
                .iter()
                .zip(&on_target)
                .filter(|(_, kept)| **kept)
                .map(|(replica, _)| Arc::clone(replica))
                .collect();
            restore_serving(kept).await;
        }
        let active = self.list();
        for replica in previous.iter().chain(&routed) {
            if !active.iter().any(|live| Arc::ptr_eq(live, replica)) {
                replica.leave_update(false);
            }
        }
        for replica in &active {
            replica.leave_update(true);
        }

        // Every engine client the update held, the previous epoch's and the targets', is let go
        // of: at once when a serving replica's hold routes to it, since the hold keeps it and
        // this is not its last reference; once nothing is in flight on it otherwise
        // ([`release_drained`]).
        let (serving, retired): (Vec<Arc<EngineClient>>, Vec<Arc<EngineClient>>) = before
            .into_iter()
            .filter_map(|(client, _)| client)
            .chain(serving_again.into_iter().flatten())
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
