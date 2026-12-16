//! Multi-host member upgrades, planned leadership handover, and exec-based convergence.

use super::*;

/// How an update a change started committed ([`Node::follow_update`]).
pub(super) struct Followed {
    /// Whether it committed in its program form: a swap of the modules' host code alone.
    pub(super) program: bool,
    /// When the update was first seen switching, or on trial past its switch; `None` for an
    /// update that committed with no switch seen.
    pub(super) switched: Option<Instant>,
    /// How many times its engines opened a model to prepare its generation
    /// (`proto::admin::UpdateReport::opens`).
    pub(super) opens: u64,
    /// The sample its engines' sanitizers calibrated the bounds they admitted it under on,
    /// `(rows, placements)` (`proto::admin::UpdateReport::calibration_rows`,
    /// `proto::admin::UpdateReport::calibration_placements`), which its revision's record
    /// states.
    pub(super) calibration: Option<(u64, u64)>,
}

impl Node {
    /// Coordinates all connected member daemons to hand over to a successor running this leader's
    /// own executable and sysroot. If any member fails or refuses, rolls back every member that
    /// already upgraded before returning the refusal so leader rollback restores a uniform cluster.
    pub(super) async fn upgrade_members(&self, live: &LiveDeployment) -> Result<(), String> {
        // The members execute the file this leader's image was installed at, which their hosts
        // reach at the same path; this leader runs from a resident copy of it.
        let image = service::image::installed_path()
            .map_err(|error| format!("locating this leader's executable: {error:#}"))?
            .to_string_lossy()
            .into_owned();
        let digest = crate::package::own_image().to_owned();
        let sysroot = match builder::sysroot::Named::of_process()
            .map_err(|error| format!("reading this leader's sysroot: {error:#}"))?
        {
            builder::sysroot::Named::Unset => Some(None),
            builder::sysroot::Named::Path(path) => Some(Some(path.to_string_lossy().into_owned())),
        };
        let daemon_arc = Arc::clone(&live.daemon);
        let mut exec_task = tokio::task::spawn_blocking(move || {
            let daemon = service::lock(&daemon_arc);
            let Some(daemon) = daemon.as_ref() else {
                return Ok((Vec::new(), Vec::new()));
            };
            daemon.member_exec(image, digest, sysroot)
        });
        let (succeeded, errors) = tokio::select! {
            result = &mut exec_task => match result {
                Ok(Ok(report)) => report,
                Ok(Err(error)) => return Err(format!("upgrading member daemons failed: {error:#}")),
                Err(error) => return Err(format!("member daemon upgrade task failed: {error}")),
            },
            () = tokio::time::sleep(MEMBER_EXEC_TIMEOUT) => {
                if let Some(daemon) = service::lock(&live.daemon).as_ref() {
                    daemon.member_exec_cancel();
                }
                return Err(format!(
                    "member daemons did not finish in-place exec within {}s",
                    MEMBER_EXEC_TIMEOUT.as_secs()
                ));
            }
            () = self.shutdown.cancelled() => {
                if let Some(daemon) = service::lock(&live.daemon).as_ref() {
                    daemon.member_exec_cancel();
                }
                return Err("the leader stopped while upgrading member daemons".to_owned());
            }
        };
        if errors.is_empty() {
            if !succeeded.is_empty() {
                info!(
                    members = ?succeeded,
                    "all connected member daemons upgraded in place"
                );
            }
            return Ok(());
        }
        if !succeeded.is_empty() {
            warn!(
                succeeded = ?succeeded,
                errors = ?errors,
                "rolling back already-upgraded member daemons after partial member exec failure"
            );
            roll_back_members(&live.daemon, Some(succeeded), &self.shutdown).await;
        }
        let summary = errors
            .into_iter()
            .map(|(host, reason)| format!("{host}: {reason}"))
            .collect::<Vec<_>>()
            .join("; ");
        Err(format!("upgrading member daemons failed: {summary}"))
    }

    /// Notifies connected member daemons that the upgrade committed so they drop rollback backups.
    pub(super) fn commit_members(&self, live: &LiveDeployment) {
        if let Some(daemon) = service::lock(&live.daemon).as_ref() {
            daemon.member_exec_commit();
        }
    }

    /// Executes `image` with the deployment handed over and the submission of the package at
    /// `address` for it to apply ([`Next::Apply`]), this daemon's own image kept for the next
    /// one to execute again if the change does not converge, and the command's `connection`
    /// handed over with it. Returns only why the exec did not happen.
    pub(super) async fn hand_submission(
        &self,
        address: String,
        image: PathBuf,
        sysroot: builder::sysroot::Named,
        connection: Option<OwnedFd>,
    ) -> String {
        let _turn = self.applying.lock().await;
        let Some(live) = self.live() else {
            return "the deployment does not serve: no change applies until it does".to_owned();
        };
        // Both images an exec may run, the submitted one and this one again, are made resident
        // before the deployment stops for the exec ([`service::image::resident`]). Both are read
        // from the file system on the blocking pool, however long its servers take, while the
        // deployment serves and its leases are renewed on the service's own thread.
        let copied = {
            let image = image.clone();
            tokio::task::spawn_blocking(move || -> anyhow::Result<(OwnedFd, OwnedFd)> {
                let submitted = service::image::resident(&image).with_context(|| {
                    format!("copying the image {} into memory", image.display())
                })?;
                let own = service::image::resident_running()
                    .context("copying this daemon's own image into memory")?;
                Ok((submitted, own))
            })
            .await
        };
        let prepared = copied
            .map_err(anyhow::Error::from)
            .and_then(|copied| copied)
            .and_then(|(image, own)| {
                let ctx = self.exec_context(&live)?;
                Ok((ctx, image, own))
            });
        let executed = match prepared {
            Ok((ctx, image, own)) => {
                let submitted = Submitted {
                    address,
                    force: true,
                };
                let target = checkpoint::Target {
                    image,
                    sysroot: Some(sysroot),
                    members: checkpoint::Members::Stay,
                };
                Box::pin(checkpoint::exec(
                    ctx,
                    None,
                    Next::Apply(submitted),
                    target,
                    Some(crate::supervision::PreviousImage::current(own)),
                    connection,
                ))
                .await
            }
            Err(error) => Err(error),
        };
        match executed {
            Ok(never) => match never {},
            Err(error) => format!("the daemon could not execute the submitted image: {error:#}"),
        }
    }

    /// Executes a planned leader switchover from this leader to joined member `target`
    /// (`Leadership.tla`, `Handover.tla`): applies any non-switchover changes first (e.g., moving
    /// engines off this host in the same package), verifies `Quiescent` and `Moved`, persists
    /// `switching.toml` and freezes acting, sends the switchover payload, and either finishes
    /// (`Attach` -> `OldStop` -> `OldEnd` -> remove state dir) on `Taken`, or clears `switching.toml`
    /// and rolls back on `Refused`.
    pub(super) async fn switchover_leadership(
        &self,
        live: &LiveDeployment,
        (number, began): (u64, Instant),
        (package, checkpoints): (Package, &crate::leader::prepare::Checkpoints),
        target: &str,
        force: bool,
        submission: Option<&Submission>,
    ) -> Result<Record, ChangeError> {
        let leader = &live.leader;
        let serving_config = leader.serving_config();
        let current_leader = crate::config::leader_host(&serving_config);
        let rollback = |reason: String| async move {
            let seconds = began.elapsed().as_secs_f64();
            let revisions = Arc::clone(&self.revisions);
            let msg = reason.clone();
            let _ =
                revised(move || revisions.ended(number, Status::RolledBack, msg, seconds)).await;
            self.observe_revision(number);
            Err(ChangeError::new(reason))
        };

        // 1. If the package also changes engine/step/generation/epoch options (e.g., moving
        //    `worker_groups` from this leader to `target` in one package), apply those first while
        //    keeping the current leader's `hosts` and `admin_config`.
        let mut pre_handover = package.config.clone();
        pre_handover.placement.hosts = serving_config.placement.hosts.clone();
        pre_handover.service.admin = serving_config.service.admin.clone();
        let pre_changes = proto::reload::changes(Some(&serving_config), &pre_handover);
        if !pre_changes.is_empty() || leader.runs_other_build() {
            let mut phases = leader.update_watch();
            let held = submission.map(|s| s.held.clone());
            let applied = Box::pin(leader.apply(
                pre_handover,
                package.stated.clone(),
                checkpoints,
                force,
                number,
                number,
            ))
            .await;
            let step_result = match applied {
                Ok(ApplyKind::Unchanged) => Ok(()),
                Ok(ApplyKind::Update { .. }) => {
                    Self::follow_update(leader, number, &mut phases, held.as_ref())
                        .await
                        .map(drop)
                }
                Ok(ApplyKind::Daemon { .. }) => Err(ChangeError::new(
                    "apply daemon-level changes separately before handing leadership to another host",
                )),
                Err(error) => Err(ChangeError::new(format!(
                    "{:#}",
                    anyhow::Error::from(error)
                ))),
            };
            if let Err(error) = step_result {
                return rollback(error.message).await;
            }
        }

        // 2. Enforce `Handover.tla::Quiescent` and `Handover.tla::Moved` before freezing.
        if let Err(error) = leader.updater().wait_quiescent().await {
            return rollback(format!("{error:#}")).await;
        }
        if leader.has_engines_on(&current_leader) {
            return rollback(format!(
                "engines still run on the current leader {current_leader}: move worker_groups off \
                 {current_leader} before handing leadership to {target}"
            ))
            .await;
        }

        // 3. Verify target member is currently joined (all admitted members and engines speak
        //    `ENGINE_INTERFACE` >= `LEADER_EXEC` > `HANDOVER`).
        let target_info = {
            let daemon_arc = Arc::clone(&live.daemon);
            let target_owned = target.to_owned();
            let checked = tokio::task::spawn_blocking(move || {
                let daemon = service::lock(&daemon_arc);
                match daemon.as_ref() {
                    Some(daemon) => daemon.switchover_check(&target_owned),
                    None => Err(anyhow::anyhow!(
                        "this leader's daemon service is not running"
                    )),
                }
            })
            .await
            .map_err(|error| anyhow::anyhow!("switchover target check did not complete: {error}"))
            .and_then(|checked| checked);
            match checked {
                Ok(info) => info,
                Err(error) => return rollback(format!("{error:#}")).await,
            }
        };

        // The replay ring's batches are saved while the deployment still serves, so the freeze
        // does not wait for their copy; batches recorded after it stay with this leader.
        let replay = match checkpoint::encode_replay(leader).await {
            Ok(replay) => replay,
            Err(error) => return rollback(format!("{error:#}")).await,
        };

        // 4. Freeze (`Leadership.tla::Freeze`, `Handover.tla::Freeze`): stop acting, pause
        //    streams/jobs/admissions, snapshot state, and write `switching.toml` synced BEFORE
        //    sending anything over the wire.
        let _quiesce = leader.quiesce().await;
        leader.end_standbys().await;

        struct FreezeGuards<'a> {
            node: &'a Node,
            restore_live: Option<Arc<LiveDeployment>>,
            leader: Arc<Leader>,
            resume_admissions: bool,
            accept_stop: Option<crate::connections::AcceptStop>,
            paused_streams: Option<crate::node::responses::ActiveStreamsPauseGuard>,
            jobs_paused: Option<checkpoint::JobsPaused>,
        }
        impl FreezeGuards<'_> {
            /// Disarms every rollback guard so this old leader never resumes serving, accepting,
            /// streaming, or running jobs (used on `Taken`, ambiguous post-freeze failure, or
            /// shutdown after `switching.toml` is persisted).
            fn disarm(&mut self) -> Vec<StreamSnapshot> {
                self.restore_live = None;
                if let Some(accept_stop) = self.accept_stop.take() {
                    accept_stop.disarm();
                }
                let paused = self
                    .paused_streams
                    .take()
                    .map(crate::node::responses::ActiveStreamsPauseGuard::disarm)
                    .unwrap_or_default();
                if let Some(mut jobs_paused) = self.jobs_paused.take() {
                    jobs_paused.disarm();
                }
                paused
            }
        }
        impl Drop for FreezeGuards<'_> {
            fn drop(&mut self) {
                drop(self.jobs_paused.take());
                drop(self.paused_streams.take());
                if let Some(live) = self.restore_live.take() {
                    self.node.set(Serving::Deployment(live));
                    if self.resume_admissions {
                        self.leader.resume_all();
                    }
                }
                drop(self.accept_stop.take());
            }
        }
        let restore_live = self.live();
        let pre_freeze_paused: Vec<bool> = leader
            .replicas()
            .iter()
            .map(|replica| replica.is_paused())
            .collect();
        let was_paused = !pre_freeze_paused.is_empty() && pre_freeze_paused.iter().all(|&p| p);
        self.set(Serving::Switching);
        if !was_paused {
            leader.pause_all();
        }
        let mut guards = FreezeGuards {
            node: self,
            restore_live,
            leader: Arc::clone(leader),
            resume_admissions: !was_paused,
            accept_stop: None,
            paused_streams: None,
            jobs_paused: None,
        };
        // Stop listener intake and wait for in-flight `HandleBytes` calls before pausing active
        // streams so no new compute request slips past the pause boundary.
        guards.accept_stop = Some(self.connections.stop_accepting().await);
        guards.paused_streams = Some(self.active_streams.pause_guard().await);
        self.connections.flush_outbound().await;
        let kept_jobs = leader.jobs().save().await;
        guards.jobs_paused = Some(checkpoint::JobsPaused::new(Arc::clone(leader)));
        // The responses and job drivers cancelled what they did not hand over; their
        // cancellations reach the engines before this process hands the deployment on.
        let flushing = Arc::clone(leader);
        let _ = tokio::task::spawn_blocking(move || flushing.flush_engines()).await;

        let engines = match leader.engine_snapshot() {
            Ok(engines) => engines,
            Err(error) => return rollback(format!("{error:#}")).await,
        };
        let target_config_printed = match crate::config::printed(&package.config) {
            Ok(printed) => printed,
            Err(error) => return rollback(format!("{error:#}")).await,
        };
        let exported = {
            let revisions = Arc::clone(&self.revisions);
            match revised(move || revisions.export()).await {
                Ok(exported) => exported,
                Err(error) => return rollback(error.message).await,
            }
        };
        let spoken: Vec<u32> = engines
            .iter()
            .filter_map(|(_, client)| client.as_ref())
            .flat_map(|client| client.interfaces().collect::<Vec<_>>())
            .collect::<std::collections::BTreeSet<_>>()
            .into_iter()
            .collect();
        let (replicas, clients): (Vec<checkpoint::ReplicaSnapshot>, Vec<_>) = engines
            .into_iter()
            .enumerate()
            .map(|(index, (mut snapshot, client))| {
                snapshot.control = None;
                snapshot.peer_controls.clear();
                snapshot.config.clone_from(&target_config_printed);
                snapshot.paused = pre_freeze_paused.get(index).copied().unwrap_or(false);
                snapshot.relaunch = false;
                (snapshot, client)
            })
            .unzip();
        let jobs = match checkpoint::save_jobs(kept_jobs, None) {
            Ok(jobs) => jobs,
            Err(error) => return rollback(format!("{error:#}")).await,
        };
        let policy_states = leader.snapshot_live_policy_states(None).await;
        let crate::updates::Carried {
            launches,
            retire,
            held,
        } = leader.updater().carried();
        let payload = checkpoint::SwitchoverPayload {
            format: checkpoint::FORMATS.newest(),
            deployment: self.deployment.clone(),
            revision: number,
            elapsed_s: began.elapsed().as_secs_f64(),
            config: target_config_printed,
            stated: package.stated.paths(),
            api_key: package.config.service.server.api_key.clone(),
            revisions: exported,
            replicas,
            adapters: leader.adapters_snapshot(),
            admissions_paused: was_paused,
            jobs,
            peer_secret: target_info.peer_secret,
            spoken,
            highest_epoch: leader.epochs().highest_epoch(),
            launches,
            retire,
            held,
            policy_states,
            replay,
        };
        let payload_bytes = match checkpoint::encode_switchover(&payload) {
            Ok(bytes) => bytes,
            Err(error) => return rollback(format!("{error:#}")).await,
        };

        // Persist `switching.toml` synced BEFORE sending state (`Leadership.tla::Freeze`).
        let switching = Switching {
            target: target.to_owned(),
            target_address: target_info.address.clone(),
            revision: number,
            join_port: if package.config.placement.hosts.len() > 1 {
                package.config.service.admin.join
            } else {
                0
            },
        };
        {
            let revisions = Arc::clone(&self.revisions);
            if let Err(error) = revised(move || revisions.write_switching(&switching)).await {
                return rollback(error.message).await;
            }
        }

        // 5. Send switchover payload and await decisive answer (`Taken` or `Refused` / target rejoin).
        let daemon_arc = Arc::clone(&live.daemon);
        let target_owned = target.to_owned();
        let mut send_task = tokio::task::spawn_blocking(move || {
            let daemon = service::lock(&daemon_arc);
            let daemon = daemon
                .as_ref()
                .context("this leader's daemon service is not running")?;
            daemon.switchover_send(&target_owned, number, payload_bytes)
        });
        let outcome = tokio::select! {
            result = &mut send_task => match result {
                Ok(Ok(outcome)) => outcome,
                Ok(Err(error)) => {
                    // Never clear `switching.toml` or resume serving/streams on an ambiguous
                    // post-freeze failure (`Leadership.tla::ResumeUnasked`).
                    let _ = guards.disarm();
                    return Err(ChangeError::new(format!("{error:#}")));
                }
                Err(error) => {
                    let _ = guards.disarm();
                    return Err(ChangeError::new(format!(
                        "leader switchover wait did not complete: {error}"
                    )));
                }
            },
            () = self.shutdown.cancelled() => {
                if let Some(daemon) = service::lock(&live.daemon).as_ref() {
                    daemon.switchover_cancel();
                }
                // Never resurrect paused streams or jobs while the old leader is shutting down.
                let _ = guards.disarm();
                return Err(ChangeError::new(
                    "the leader stopped while switching leadership over; switching state kept on disk",
                ));
            }
        };

        match outcome {
            crate::supervision::SwitchoverDecision::Refused(reason) => {
                // `Leadership.tla::Resume`: target confirmed it did not take `number`.
                let revisions = Arc::clone(&self.revisions);
                let _ = revised(move || revisions.clear_switching()).await;
                drop(guards);
                rollback(reason).await
            }
            crate::supervision::SwitchoverDecision::Taken {
                requests,
                process,
                join,
            } => {
                // `Leadership.tla::Handed`, `Handover.tla::OldStop` -> `OldEnd`.
                // Disarm freeze restoration guards so this node never resumes leading, and cleanly
                // finish local client connections + cancel detached engine requests before handing
                // the live engines over to the new leader.
                let paused_streams = guards.disarm();
                self.set(Serving::Stopping);
                live.status_stop.cancel();
                if !paused_streams.is_empty() {
                    for stream in paused_streams {
                        for choice in stream.choices {
                            if !choice.ended
                                && choice.engine_request != 0
                                && let Some(Some(client)) = clients.get(choice.replica)
                            {
                                drop(client.take_over(
                                    proto::request::RequestId(choice.engine_request),
                                    choice.consumed,
                                ));
                            }
                        }
                        super::super::responses::end_unfinished(
                            &self.connections,
                            stream.conn_id,
                            stream.streamed,
                        );
                        self.recorder.requests().ended(true);
                    }
                    self.connections.flush_outbound().await;
                    let flushing = Arc::clone(leader);
                    let _ = tokio::task::spawn_blocking(move || flushing.flush_engines()).await;
                }

                // Read the revision record before removing our state directory so the CLI receives
                // the converged record.
                let mut record = {
                    let revisions = Arc::clone(&self.revisions);
                    revised(move || revisions.record(number)).await?
                };
                record.result = Status::Converged;
                record.seconds = Some(began.elapsed().as_secs_f64());
                record.hlse = crate::package::hlse_version();

                // Direct every serving engine to attach its process & request links to the new
                // leader while our links are still open (async so Tokio workers never block).
                for client in clients.iter().flatten() {
                    client.attach_to_async(&requests, Some(&process)).await;
                }

                // Redirect any remaining members, await `HandoverDone` from target, reap every
                // local process on this host (`OldStop`), then drop our Storage Server (`OldEnd`).
                let daemon_arc = Arc::clone(&live.daemon);
                let target_owned = target.to_owned();
                let new_hosts = package.config.placement.hosts.clone();
                let finish_res = tokio::task::spawn_blocking(move || {
                    let daemon = service::lock(&daemon_arc);
                    let Some(daemon) = daemon.as_ref() else {
                        return Ok(());
                    };
                    daemon.switchover_finish(&target_owned, number, join, new_hosts)
                })
                .await
                .map_err(|error| {
                    ChangeError::new(format!("leader handover finish failed: {error}"))
                })?;
                if let Err(error) = finish_res {
                    warn!("old leader handover finish reported an error: {error:#}");
                }

                // Detach engine clients without sending `Shutdown` (off Tokio workers) and join
                // the stopped daemon.
                let detaching = Arc::clone(leader);
                let _ = tokio::task::spawn_blocking(move || detaching.detach_all()).await;
                let stopped = service::lock(&live.daemon).take();
                let _ = stop_daemon(stopped).await;

                // Remove our entire state directory (`OldEmpty`).
                let revisions = Arc::clone(&self.revisions);
                revised(move || revisions.remove_all()).await?;

                info!(
                    revision = number,
                    target, "planned leader switchover completed; exiting old leader cleanly"
                );
                self.switched.store(true, Ordering::Release);
                Ok(record)
            }
        }
    }

    /// Waits for the update `id` a change started to end, following its phases (`phases`): `Ok`
    /// with how it committed ([`Followed`]), or why it did not commit. When the command that
    /// submitted the change ends first (`held`), the update rolls back.
    pub(super) async fn follow_update(
        leader: &Leader,
        id: u64,
        phases: &mut tokio::sync::watch::Receiver<Option<(u64, Stage)>>,
        held: Option<&CancellationToken>,
    ) -> Result<Followed, ChangeError> {
        let mut switched = None;
        loop {
            phases.borrow_and_update();
            match leader.update_phase(id) {
                Some(Stage::Committed) => {
                    let status = leader.update_status().filter(|update| update.update == id);
                    let followed = Followed {
                        program: status.as_ref().is_some_and(|update| {
                            update.change == proto::admin::ChangeForm::Program
                        }),
                        switched,
                        opens: status.as_ref().map_or(0, |update| update.opens),
                        calibration: status.and_then(|update| update.calibration()),
                    };
                    // The change converges only once the update ended: its committed phase
                    // still runs the cleanup that retires what it replaced (a generation
                    // update's engines release the generation their trial kept until each
                    // reported `Committed`), and the daemon
                    // refuses an exec until it ended, so the change's reply and the daemon's
                    // next change agree on its end. A committed update is not rolled back, so
                    // the command's end no longer interrupts the wait.
                    return match leader.updater().settled(id).await {
                        Some(Stage::Committed) => Ok(followed),
                        _ => Err(ChangeError::new("the updater ended before the update did")),
                    };
                }
                Some(Stage::RolledBack | Stage::Abandoned) | None => {
                    let reason = leader
                        .update_status()
                        .and_then(|update| update.failure)
                        .map_or_else(
                            || "the update did not commit".to_owned(),
                            |failure| format!("{}: {}", failure.kind, failure.reason),
                        );
                    return Err(ChangeError::new(reason));
                }
                Some(Stage::Preparing) => {}
                // The switch begins the update's serving of its generation: the first phase seen
                // past the preparation marks it.
                Some(Stage::Switching | Stage::Trial) => {
                    switched.get_or_insert_with(Instant::now);
                }
            }
            let interrupted = async {
                match held {
                    Some(held) => held.cancelled().await,
                    None => std::future::pending().await,
                }
            };
            tokio::select! {
                changed = phases.changed() => if changed.is_err() {
                    return Err(ChangeError::new("the updater ended before the update did"));
                },
                () = interrupted => {
                    leader.rollback_update(proto::admin::Failure::new(
                        proto::admin::FailureKind::Decision,
                        INTERRUPTED.to_owned(),
                    ));
                    // The change ends with its update: the daemon refuses an exec, and the
                    // deployment its next change, until the rollback stopped the targets and
                    // released what they held. The rollback's end is the daemon's own to bring
                    // about ([`hlse_core::updater::EngineReport::HandedBack`]), so the wait ends.
                    let _ = leader.updater().settled(id).await;
                    return Err(ChangeError::new(INTERRUPTED));
                }
            }
        }
    }

    /// Executes this daemon's own image with `config` to converge `change` there, handing it the
    /// connection of the command that submitted the change; returns only why it could not.
    pub(super) async fn exec_to_converge(
        &self,
        live: &LiveDeployment,
        config: Config,
        change: Change,
        submission: Option<&Submission>,
    ) -> ChangeError {
        let connection = submission
            .and_then(|submission| submission.connection.as_ref())
            .map(OwnedFd::try_clone)
            .transpose();
        let existing_prev = submission
            .and_then(|s| s.previous.as_ref())
            .map(|prev| {
                prev.try_clone()
                    .map_err(anyhow::Error::from)
                    .context("duplicating the previous image descriptor")
            })
            .transpose();
        let need_own_prev = submission.and_then(|s| s.previous.as_ref()).is_none();
        let resident_images = tokio::task::spawn_blocking(
            move || -> anyhow::Result<(OwnedFd, Option<crate::supervision::PreviousImage>)> {
                let image = service::image::resident_running()
                    .context("copying this daemon's own image into memory")?;
                let own_prev = if need_own_prev {
                    let prev = service::image::resident_running()
                        .context("copying this daemon's own image into memory")?;
                    Some(crate::supervision::PreviousImage::current(prev))
                } else {
                    None
                };
                Ok((image, own_prev))
            },
        )
        .await
        .map_err(anyhow::Error::from)
        .and_then(|res| res);
        let executed = match (connection, existing_prev, resident_images) {
            (Ok(connection), Ok(existing_prev), Ok((image, own_prev))) => {
                let prev = existing_prev.or(own_prev);
                match (self.exec_context(live), prev) {
                    (Ok(ctx), Some(prev)) => {
                        let target = checkpoint::Target {
                            image,
                            sysroot: None,
                            members: checkpoint::Members::Stay,
                        };
                        Box::pin(checkpoint::exec(
                            ctx,
                            Some(config),
                            Next::Converge(change),
                            target,
                            Some(prev),
                            connection,
                        ))
                        .await
                    }
                    (Err(error), _) => Err(error),
                    (_, None) => Err(anyhow::anyhow!("missing previous image descriptor")),
                }
            }
            (Err(error), _, _) => {
                Err(anyhow::Error::new(error).context("duplicating the command's connection"))
            }
            (_, Err(error), _) | (_, _, Err(error)) => Err(error),
        };
        match executed {
            Ok(never) => match never {},
            Err(error) => ChangeError::new(format!(
                "the daemon could not execute its next image: {error:#}"
            )),
        }
    }

    /// Goes on with a submission a predecessor of another image passed on to this daemon for
    /// ([`Next::Apply`]): reads the package at its address with this image's configuration,
    /// validates it and applies it, as [`Node::submit_package`] does for a submission of this
    /// image's own executable, the command's connection resumed from `commanded` hearing how the
    /// change ended. A change that does not converge here passes the deployment back to a
    /// successor of the image `previous`, which serves the current revision.
    pub(super) async fn apply_submitted(
        self: Arc<Self>,
        submitted: Submitted,
        commanded: Option<OwnedFd>,
        previous: Option<(
            crate::supervision::PreviousImage,
            crate::supervision::Within,
        )>,
    ) {
        // Keep a duplicated descriptor so if `apply_address` triggers a second exec (for example,
        // a new binary submission that also changes `hosts` or `storage_config`), the CLI's
        // command socket crosses that chained exec and still receives the final convergence report.
        let chained_connection = commanded
            .as_ref()
            .and_then(|descriptor| descriptor.try_clone().ok());
        let mut command = commanded.and_then(|descriptor| {
            command::Connection::resume(descriptor, self.phases(), self.traffic())
                .inspect_err(|error| warn!("the command's connection does not go on: {error:#}"))
                .ok()
        });
        let ended = {
            // An older daemon image that predates sysroot forwarding hands off a new binary
            // under its own `HLSE_SYSROOT`. If the waiting CLI still declares another
            // sysroot on its command socket, re-exec once into that sysroot before reading
            // the package or built-ins.
            let sysroot_redirect = match chained_connection.as_ref().and_then(command::peer_sysroot)
            {
                Some(sysroot) => match other_sysroot(&sysroot) {
                    Ok(true) => Some(Ok(sysroot)),
                    Ok(false) => None,
                    Err(reason) => Some(Err(reason)),
                },
                None => None,
            };
            match sysroot_redirect {
                Some(Ok(sysroot)) => match service::image::installed_path() {
                    Ok(image) => Err(self
                        .hand_submission(submitted.address, image, sysroot, chained_connection)
                        .await),
                    Err(error) => Err(format!("reading this daemon's executable: {error:#}")),
                },
                Some(Err(reason)) => Err(reason),
                None => match self.read_and_validate_package(submitted.address).await {
                    Ok(package) => {
                        // Upgrade all connected member daemons into this leader's image and
                        // sysroot before starting standbys or new-epoch workers on them.
                        let upgraded = match self.live() {
                            Some(live) => self.upgrade_members(&live).await,
                            None => Ok(()),
                        };
                        match upgraded {
                            Ok(()) => {
                                // The standby the handed-over epoch keeps starts as the change
                                // begins, as after the exec of a change this image's
                                // predecessor began.
                                if let Some(live) = self.live() {
                                    live.leader.replicas()[0].start_standby();
                                }
                                let held = command
                                    .as_ref()
                                    .map_or_else(CancellationToken::new, command::Connection::held);
                                let submission = Submission {
                                    held,
                                    connection: chained_connection,
                                    executed: true,
                                    previous: previous.as_ref().and_then(|(prev, _)| {
                                        checkpoint::clone_previous_image(prev).ok()
                                    }),
                                };
                                Box::pin(self.apply(
                                    package,
                                    OPERATOR,
                                    None,
                                    submitted.force,
                                    Some(&submission),
                                ))
                                .await
                                .map_err(|refused| refused.message)
                            }
                            Err(reason) => Err(reason),
                        }
                    }
                    Err(reason) => Err(reason),
                },
            }
        };
        match &ended {
            Ok(record) => info!(
                revision = record.revision,
                result = ?record.result,
                "the submission this image was executed for ended"
            ),
            Err(reason) => {
                warn!("the submission this image was executed for did not converge: {reason}")
            }
        }
        let rolled_back = ended.is_err();
        self.decide(rolled_back, previous.is_some());
        if let Some(command) = command.take() {
            command.ended(ended).await;
        }
        if let (true, Some(previous)) = (rolled_back, previous) {
            self.execute_previous(previous).await;
        }
    }

    /// Passes the deployment back to a successor of `previous`, the image whose daemon passed it
    /// on to this one, with the current revision's configuration, after a change this image was
    /// passed it for did not converge. The successor goes on only once it accepted the proposal,
    /// and this daemon serves on should it not, so the deployment goes on either way.
    pub(super) async fn execute_previous(
        &self,
        previous: (
            crate::supervision::PreviousImage,
            crate::supervision::Within,
        ),
    ) {
        Box::pin(self.execute_previous_image(previous)).await;
        // The succession returns only when the successor did not serve, and this daemon serves
        // on: the engines lost while its launches were held start here.
        if let Some(live) = self.live() {
            live.leader.release_launches();
        }
    }

    /// Ends the change this image was executed for once its result is known: a change that
    /// converged commits the members to this image, and a change that rolled back to a
    /// `previous` image holds this image's engine launches from that decision on
    /// ([`crate::leader::Leader::hold_launches`]). An engine runs from the image and environment
    /// of the daemon that starts it, so an engine this image started after the decision would
    /// serve on in the rolled-back deployment beside engines of the previous image.
    pub(super) fn decide(&self, rolled_back: bool, previous: bool) {
        let Some(live) = self.live() else {
            return;
        };
        if !rolled_back {
            self.commit_members(&live);
        } else if previous {
            live.leader.hold_launches();
        }
    }

    /// Passes the deployment back to a successor of `previous` ([`Self::execute_previous`]);
    /// returns only when the successor did not serve.
    async fn execute_previous_image(
        &self,
        (previous, _within): (
            crate::supervision::PreviousImage,
            crate::supervision::Within,
        ),
    ) {
        let crate::supervision::PreviousImage {
            image: previous,
            sysroot,
            ..
        } = previous;
        let current = self
            .revisions
            .current()
            .and_then(|current| current.context("the deployment has no current revision"))
            .and_then(|current| self.revisions.load(current));
        let (Some(live), Ok((current, record))) = (self.live(), current) else {
            warn!("the previous image cannot be executed again: the deployment does not serve");
            return;
        };
        // A rolled-back or abandoned update may still be finishing its target-stop cleanup
        // effects (`Stage::Abandoned` / `Stage::RolledBack`) when `converge` returns `Err`.
        // Wait for those terminal effects to settle before capturing the exec handoff.
        if let Err(error) = live.leader.updater().wait_quiescent().await {
            warn!(
                "waiting for the rolled-back update to settle before executing previous image: \
                 {error:#}"
            );
        }
        info!(
            revision = record.revision,
            "the change rolled back: the daemon executes its previous image again"
        );
        let own = tokio::task::spawn_blocking(|| {
            service::image::resident_running()
                .context("copying this daemon's own image into memory")
        })
        .await
        .map_err(anyhow::Error::from)
        .and_then(|res| res);
        let prepared = own.and_then(|own| Ok((self.exec_context(&live)?, own)));
        let executed = match prepared {
            Ok((ctx, own)) => {
                let target = checkpoint::Target {
                    image: previous,
                    sysroot,
                    members: checkpoint::Members::RollBack(self.shutdown.clone()),
                };
                Box::pin(checkpoint::exec(
                    ctx,
                    Some(current.config),
                    Next::Serve,
                    target,
                    Some(crate::supervision::PreviousImage::current(own)),
                    None,
                ))
                .await
            }
            Err(error) => Err(error),
        };
        match executed {
            Ok(never) => match never {},
            Err(error) => warn!("the previous image could not be executed again: {error:#}"),
        }
    }

    pub(super) async fn converge_after_exec(
        &self,
        number: u64,
        force: bool,
        command: Option<&command::Connection>,
    ) -> Result<Record, ChangeError> {
        let live = self
            .live()
            .ok_or_else(|| ChangeError::new("the deployment does not serve"))?;
        live.leader.replicas()[0].start_standby();
        // The revision is served with this image's built-in packages (`Revisions::load_for_image`),
        // and from the checkpoints its begin resolved, through the locks it records.
        let (stored, record) = self
            .revisions
            .load_for_image(number)
            .map_err(ChangeError::state)?;
        let checkpoints =
            crate::leader::prepare::resolve_checkpoints(&stored.config, &record.checkpoints)
                .await
                .map_err(ChangeError::state)?;
        let held = command.map_or_else(CancellationToken::new, command::Connection::held);
        let submission = Submission {
            held,
            connection: None,
            executed: true,
            previous: None,
        };
        Box::pin(self.converge(
            &live,
            (number, Instant::now()),
            (stored, &checkpoints),
            force,
            Some(&submission),
        ))
        .await
    }
}

/// Rolls back the upgraded member daemons of the leader's service `daemon` (all supporting members,
/// or `hosts` when specified) to their held previous images, waiting at most
/// [`MEMBER_EXEC_TIMEOUT`] and no longer than until `shutdown`.
pub(crate) async fn roll_back_members(
    daemon: &Arc<Mutex<Option<Daemon>>>,
    hosts: Option<Vec<String>>,
    shutdown: &CancellationToken,
) {
    let daemon_arc = Arc::clone(daemon);
    let mut rollback_task = tokio::task::spawn_blocking(move || {
        let daemon = service::lock(&daemon_arc);
        let Some(daemon) = daemon.as_ref() else {
            return Ok((Vec::new(), Vec::new()));
        };
        daemon.member_exec_rollback(hosts)
    });
    let result = tokio::select! {
        result = &mut rollback_task => result,
        () = tokio::time::sleep(MEMBER_EXEC_TIMEOUT) => {
            if let Some(daemon) = service::lock(daemon).as_ref() {
                daemon.member_exec_cancel();
            }
            warn!(
                timeout_s = MEMBER_EXEC_TIMEOUT.as_secs(),
                "timed out waiting for member daemons to roll back"
            );
            return;
        }
        () = shutdown.cancelled() => {
            if let Some(daemon) = service::lock(daemon).as_ref() {
                daemon.member_exec_cancel();
            }
            return;
        }
    };
    match result {
        Ok(Ok((succeeded, errors))) => {
            if !succeeded.is_empty() {
                info!(
                    members = ?succeeded,
                    "rolled back member daemons to their previous images"
                );
            }
            if !errors.is_empty() {
                warn!(
                    errors = ?errors,
                    "some member daemons reported errors during rollback"
                );
            }
        }
        Ok(Err(error)) => warn!("rolling back member daemons failed: {error:#}"),
        Err(error) => warn!("member daemon rollback task failed: {error}"),
    }
}
