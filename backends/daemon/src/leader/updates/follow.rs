//! Per-replica and replica-set update followers (`impl Replica`, `impl Replicas`).

use super::*;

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
        let explicit_devices = target.worker_groups.is_some()
            || (stated.contains("device_config.device")
                && target.device_config.device != proto::config::DeviceKind::Cuda)
            || !target.device_config.devices.is_empty();
        if !explicit_devices
            && target.tensor_parallel_size == current.tensor_parallel_size
            && target.data_parallel_size == current.data_parallel_size
            && target.device_config.worker_hosts == current.device_config.worker_hosts
            && target_engine.parallel.engine_host == served.engine_config.parallel.engine_host
        {
            retain_devices(&served.engine_config, &mut target_engine);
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
                    lent: 0.0,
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

    /// Waits for the next thing an update's follower acts on: the update's next phase, or
    /// `ends`, when its trial may end, which commits it (`None` while nothing may end it: an
    /// update not on trial, or one whose targets do not all admit yet). The controllers judge
    /// the trial apart from its followers (`updates::controllers`).
    async fn next_phase(
        updater: &crate::updates::Updater,
        number: u64,
        phases: &mut watch::Receiver<Option<(u64, Phase)>>,
        ends: Option<Instant>,
    ) -> Option<Phase> {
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
                                    Baseline::new(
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
                }
                Some(Phase::Committed) => {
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
                Some(Phase::RolledBack | Phase::Abandoned) | None => return,
                Some(Phase::Preparing | Phase::Switching | Phase::Trial) => {}
            }
            phase = Self::next_phase(updater, number, &mut phases, updater.ends(number)).await;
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
        let restore_fractions = || {
            let deployment = deployment.clone();
            let raised = raised_fractions.clone();
            async move {
                for (index, prev_dep, prev_groups) in raised {
                    if let Some(client) = deployment.get(index).and_then(|r| r.client()) {
                        let _ = client
                            .operate(EngineOp::LowerFractions {
                                deployment: prev_dep,
                                groups: prev_groups,
                                lent: 0.0,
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
                let throttling = Throttling::new(
                    &observer,
                    serving.epoch(),
                    slowdown,
                    options,
                    Instant::now(),
                );
                Some((observer, throttling))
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
                restore_fractions().await;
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
            restore_fractions().await;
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
                restore_fractions().await;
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
                next = Replica::next_phase(
                    updater,
                    number,
                    &mut phases,
                    updater.ends(number),
                ) => {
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
        // `serving_again` names (each moved replica's engine before the update, or the world a
        // rollback started in its place), and the targets that served beside them retire.
        let go_back = |routed: &[Arc<Replica>], serving_again: &[Option<Arc<EngineClient>>]| {
            for (replica, (_, args)) in previous.iter().zip(&before) {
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
        let mut returned = false;
        // When every target was first seen admitting: a target serves from its promotion with its
        // schedulers held until it settled its memory once its predecessor exited, and the trial
        // judges, and its end commits, only targets that admit (`trial_end`).
        let mut admitted: Option<Instant> = None;
        let mut phase = updater.phase_of(number);
        while phase.is_some_and(|phase| !phase.ended()) {
            if phase == Some(Phase::Trial) && !began {
                let judged = || observers.iter().take(previous.len());
                let target_opts = controller_options(&config, None);
                let kept_opts = controller_options(&config_before, Some("kept"));
                let began_trial = updater.begin_trial(|switch| {
                    let baselines = judged()
                        .map(|observer| {
                            Baseline::new(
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
                                tracing::error!(%reason, "no engine serves the replica's requests");
                                serving_again[index] = None;
                                replica.close_hold(reason.clone());
                                Err(reason)
                            }
                        });
                    }
                    let stopped = before[index].0.as_deref().map(launches).unwrap_or_default();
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
                                    "the started world has no engine in its place".to_owned()
                                }),
                            Some(Err(reason)) => Err(reason.clone()),
                            None => Err("the world did not start".to_owned()),
                        };
                        updater.done(|now_ns| match outcome {
                            Ok(launch) => relaunch.started(launch, now_ns),
                            Err(reason) => relaunch.failed(reason, now_ns),
                        });
                    }
                }
                returned = false;
                phase = updater.phase_of(number);
                continue;
            }
            if !returned && *served.borrow_and_update() < epoch {
                returned = true;
                go_back(&routed, &serving_again);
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
            // The holds are read after their receivers are made, so a target that admits between
            // the read and the wait below wakes it.
            let mut holds: Vec<watch::Receiver<bool>> =
                clients.iter().map(|client| client.held()).collect();
            let admits = holds.iter_mut().all(|held| !*held.borrow_and_update());
            admitted = match (admits, admitted) {
                (true, Some(at)) => Some(at),
                (true, None) => {
                    info!(epoch, "every target of the update admits");
                    Some(Instant::now())
                }
                (false, _) => None,
            };
            let ends = if returned {
                updater.ends(number)
            } else {
                trial_end(updater.ends(number), admitted, updater.trial_length(number))
            };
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
                () = any_change(&mut holds), if !admits => {}
                next = Replica::next_phase(updater, number, &mut phases, ends) => phase = next,
            }
        }

        // A commit makes a part share whole before the update ends; should both reach this loop at
        // once, the targets take every new request now.
        if phase == Some(Phase::Committed) && !returned && routed.is_empty() {
            (routed, _) = make_whole(&clients);
            retire_beside(&beside, &routed);
        }
        if phase != Some(Phase::Committed) && !returned {
            go_back(&routed, &serving_again);
        }
        if phase != Some(Phase::Committed) {
            restore_fractions().await;
        }
        let active = self.list();
        for replica in previous.iter().chain(&routed) {
            if !active.iter().any(|live| Arc::ptr_eq(live, replica)) {
                replica.leave_update(false);
            }
        }
        for replica in active {
            replica.leave_update(true);
        }
    }
}

/// When an epoch update on trial may commit: at the trial's end (`ends`) once every target
/// admits, and not before a whole trial (`length`) has passed since they all admitted
/// (`admitted`); `None` while a target still serves with its schedulers held, which no time ends.
/// A target admits once it settled its memory after its predecessor's exit, which the trial's
/// start (that predecessor's drain) precedes: an update that committed before then would report
/// convergence for a target that admits nothing yet, and leave a target that fails to settle
/// nothing to roll back to.
fn trial_end(
    ends: Option<Instant>,
    admitted: Option<Instant>,
    length: Option<Duration>,
) -> Option<Instant> {
    let admitted = admitted?;
    let judged = length.map_or(admitted, |length| admitted + length);
    ends.map(|ends| ends.max(judged))
}

/// Resolves once any of `holds` changes; never for none, or for one whose engine's client ended,
/// which the engine's own end reports.
async fn any_change(holds: &mut [watch::Receiver<bool>]) {
    if holds.is_empty() {
        return std::future::pending().await;
    }
    let changes = holds.iter_mut().map(|held| Box::pin(held.changed()));
    let (changed, _, _) = futures::future::select_all(changes).await;
    if changed.is_err() {
        std::future::pending::<()>().await;
    }
}

#[cfg(test)]
mod trial_tests {
    use std::time::{Duration, Instant};

    use super::trial_end;

    /// An update on trial commits only once every target admits, and then no sooner than a
    /// whole trial after they did: a trial whose end passed while a target still held its
    /// schedulers ends a trial's length after the admission instead.
    #[test]
    fn a_trial_ends_only_a_whole_trial_after_every_target_admits() {
        let start = Instant::now();
        let length = Duration::from_secs(5);
        let ends = start + length;

        // A target that still holds its schedulers: no end, however long the trial ran.
        assert_eq!(trial_end(Some(ends), None, Some(length)), None);

        // Every target admitted at the trial's start: the trial's own end.
        assert_eq!(trial_end(Some(ends), Some(start), Some(length)), Some(ends));

        // Every target admitted three seconds after the trial's end: a whole trial after that.
        let late = ends + Duration::from_secs(3);
        assert_eq!(
            trial_end(Some(ends), Some(late), Some(length)),
            Some(late + length)
        );

        // An update not on trial has no end to wait for.
        assert_eq!(trial_end(None, Some(start), Some(length)), None);
    }
}
