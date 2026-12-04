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
}

impl Node {
    /// Coordinates all connected member daemons to `fexecve` in place into this leader's own
    /// executable and sysroot. If any member fails or refuses, rolls back every member that
    /// already upgraded before returning the refusal so leader rollback restores a uniform cluster.
    pub(super) async fn upgrade_members(&self, live: &LiveDeployment) -> Result<(), String> {
        // The members execute the file this leader's image was installed at, which their hosts
        // reach at the same path; this leader runs from a resident copy of it.
        let image = service::image::installed_path()
            .map_err(|error| format!("locating this leader's executable: {error:#}"))?
            .to_string_lossy()
            .into_owned();
        let digest = crate::package::own_image().to_owned();
        let sysroot = match compile::sysroot::Named::of_process()
            .map_err(|error| format!("reading this leader's sysroot: {error:#}"))?
        {
            compile::sysroot::Named::Unset => Some(None),
            compile::sysroot::Named::Path(path) => Some(Some(path.to_string_lossy().into_owned())),
        };
        let daemon_arc = Arc::clone(&live.daemon);
        let mut exec_task = tokio::task::spawn_blocking(move || {
            let daemon = service::lock(&daemon_arc);
            let Some(daemon) = daemon.as_ref() else {
                return Ok(crate::supervision::MemberExecOutcome::default());
            };
            daemon.member_exec(image, digest, sysroot)
        });
        let outcome = tokio::select! {
            result = &mut exec_task => match result {
                Ok(Ok(outcome)) => outcome,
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
        if outcome.errors.is_empty() {
            if !outcome.succeeded.is_empty() {
                info!(
                    members = ?outcome.succeeded,
                    "all connected member daemons upgraded in place"
                );
            }
            return Ok(());
        }
        if !outcome.succeeded.is_empty() {
            warn!(
                succeeded = ?outcome.succeeded,
                errors = ?outcome.errors,
                "rolling back already-upgraded member daemons after partial member exec failure"
            );
            roll_back_members(&live.daemon, Some(outcome.succeeded), &self.shutdown).await;
        }
        let summary = outcome
            .errors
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
        sysroot: compile::sysroot::Named,
        connection: Option<OwnedFd>,
    ) -> String {
        let _turn = self.applying.lock().await;
        let Some(live) = self.live() else {
            return "the deployment does not serve: no change applies until it does".to_owned();
        };
        // Both images an exec may run, the submitted one and this one again, are made resident
        // before the deployment stops for the exec ([`service::image::resident`]). The submitted
        // one is read from the file system on the blocking pool, however long its servers take,
        // while the deployment serves and its leases are renewed on the service's own thread.
        let copied = {
            let image = image.clone();
            tokio::task::spawn_blocking(move || service::image::resident(&image)).await
        };
        let prepared = copied
            .map_err(anyhow::Error::from)
            .and_then(|copied| {
                copied.with_context(|| format!("copying the image {} into memory", image.display()))
            })
            .and_then(|image| {
                let own = service::image::resident_running()
                    .context("copying this daemon's own image into memory")?;
                let ctx = self.exec_context(&live)?;
                Ok((ctx, image, own))
            });
        let executed = match prepared {
            Ok((ctx, image, own)) => {
                let submitted = Submitted {
                    address,
                    force: true,
                };
                let target = handoff::Target {
                    image,
                    sysroot: Some(sysroot),
                    reading: handoff::Reading::Refused,
                    members: handoff::Members::Stay,
                };
                Box::pin(handoff::exec(
                    ctx,
                    None,
                    Next::Apply(submitted),
                    target,
                    Some((own, None)),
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


    /// Executes a planned leader handover from this leader to joined member `target`
    /// (`Leadership.tla`, `Handover.tla`): applies any non-handover changes first (e.g., moving
    /// engines off this host in the same package), verifies `Quiescent` and `Moved`, persists
    /// `handing.toml` and freezes acting, sends the handover payload, and either finishes
    /// (`Attach` -> `OldStop` -> `OldEnd` -> remove state dir) on `Taken`, or clears `handing.toml`
    /// and rolls back on `Refused`.
    pub(super) async fn handover_leadership(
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
        pre_handover.hosts = serving_config.hosts.clone();
        pre_handover.admin_config = serving_config.admin_config.clone();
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
                Ok(Convergence::Unchanged | Convergence::InPlace) => Ok(()),
                Ok(Convergence::Update(_)) => {
                    Self::follow_update(leader, number, &mut phases, held.as_ref())
                        .await
                        .map(drop)
                }
                Ok(Convergence::Daemon { .. }) => Err(ChangeError::new(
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
        if let Err(error) = leader
            .updater()
            .wait_quiescent(Duration::from_secs(60))
            .await
        {
            return rollback(format!("{error:#}")).await;
        }
        if leader.has_engines_on(&current_leader) {
            return rollback(format!(
                "engines still run on the current leader {current_leader}: move worker_groups off \
                 {current_leader} before handing leadership to {target}"
            ))
            .await;
        }

        // 3. Verify target member is joined and speaks `proto::HANDOVER`, and every serving engine
        //    speaks `proto::HANDOVER` so it can re-attach its process link cleanly.
        let target_info = {
            let checked = {
                let daemon = service::lock(&live.daemon);
                match daemon.as_ref() {
                    Some(daemon) => daemon.handover_check(target),
                    None => Err(anyhow::anyhow!(
                        "this leader's daemon service is not running"
                    )),
                }
            };
            match checked {
                Ok(info) => info,
                Err(error) => return rollback(format!("{error:#}")).await,
            }
        };
        for replica in leader.replicas() {
            if let Some(client) = replica.client()
                && let Some(ver) = client.interfaces().find(|ver| *ver < proto::HANDOVER)
            {
                return rollback(format!(
                    "serving engine speaks interface v{ver}, which predates planned leader \
                     handover (v{}); update engines to the current build first",
                    proto::HANDOVER
                ))
                .await;
            }
        }

        // 4. Freeze (`Leadership.tla::Freeze`, `Handover.tla::Freeze`): stop acting, pause
        //    streams/jobs/admissions, snapshot state, and write `handing.toml` synced BEFORE
        //    sending anything over the wire.
        let _quiesce = leader.quiesce().await;
        leader.end_standbys().await;

        struct FreezeGuards<'a> {
            node: &'a Node,
            restore_live: Option<Arc<LiveDeployment>>,
            leader: Arc<Leader>,
            resume_admissions: bool,
            _streams_paused: Option<crate::node::responses::ActiveStreamsPauseGuard>,
            _jobs_paused: Option<handoff::JobsPaused>,
        }
        impl Drop for FreezeGuards<'_> {
            fn drop(&mut self) {
                if let Some(live) = self.restore_live.take() {
                    self.node.set(Serving::Deployment(live));
                    if self.resume_admissions {
                        self.leader.resume_all();
                    }
                }
            }
        }
        let restore_live = self.live();
        let pre_freeze_paused: Vec<bool> = leader
            .replicas()
            .iter()
            .map(|replica| replica.is_paused())
            .collect();
        let was_paused = !pre_freeze_paused.is_empty() && pre_freeze_paused.iter().all(|&p| p);
        self.set(Serving::Handing);
        if !was_paused {
            leader.pause_all();
        }
        let (_streams, streams_paused) = self.active_streams.pause_all(&self.connections).await;
        self.connections.flush_outbound().await;
        let kept_jobs = leader.jobs().save().await;
        let mut guards = FreezeGuards {
            node: self,
            restore_live,
            leader: Arc::clone(leader),
            resume_admissions: !was_paused,
            _streams_paused: Some(streams_paused),
            _jobs_paused: Some(handoff::JobsPaused::new(Arc::clone(leader))),
        };

        let engines = match leader.engine_handoff() {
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
            .filter_map(|replica| replica.client.as_ref())
            .flat_map(|client| client.interfaces().collect::<Vec<_>>())
            .collect::<std::collections::BTreeSet<_>>()
            .into_iter()
            .collect();
        let replicas: Vec<handoff::HandoverReplica> = engines
            .iter()
            .enumerate()
            .map(|(index, replica)| handoff::HandoverReplica {
                engine: replica.engine,
                next_engine: replica.next_engine,
                processes: replica.processes.clone(),
                served: replica.served.clone(),
                config: target_config_printed.clone(),
                paused: pre_freeze_paused.get(index).copied().unwrap_or(false),
                asleep: replica.asleep,
                sleep_paused: replica.sleep_paused,
                unavailable: replica.unavailable.clone(),
            })
            .collect();
        let payload = handoff::HandoverPayload {
            format: handoff::FORMATS.newest(),
            deployment: self.deployment.clone(),
            revision: number,
            elapsed_s: began.elapsed().as_secs_f64(),
            config: target_config_printed,
            stated: package.stated.paths(),
            api_key: package.config.server_config.api_key.clone(),
            revisions: exported,
            replicas,
            adapters: leader.adapters_snapshot(),
            admissions_paused: was_paused,
            jobs: handoff::serialize_handover_jobs(kept_jobs),
            peer_secret: target_info.peer_secret,
            spoken,
            highest_epoch: leader.epochs().highest_epoch(),
            launches: leader.updater().launch_records(),
        };
        let payload_bytes = match handoff::encode_handover(&payload) {
            Ok(bytes) => bytes,
            Err(error) => return rollback(format!("{error:#}")).await,
        };

        // Persist `handing.toml` synced BEFORE sending state (`Leadership.tla::Freeze`).
        let handing = Handing {
            target: target.to_owned(),
            target_address: target_info.address.clone(),
            revision: number,
            join_port: if package.config.hosts.len() > 1 {
                package.config.admin_config.join
            } else {
                0
            },
        };
        {
            let revisions = Arc::clone(&self.revisions);
            if let Err(error) = revised(move || revisions.write_handing(&handing)).await {
                return rollback(error.message).await;
            }
        }

        // 5. Send handover payload and await decisive answer (`Taken` or `Refused` / target rejoin).
        let daemon_arc = Arc::clone(&live.daemon);
        let target_owned = target.to_owned();
        let mut send_task = tokio::task::spawn_blocking(move || {
            let daemon = service::lock(&daemon_arc);
            let daemon = daemon
                .as_ref()
                .context("this leader's daemon service is not running")?;
            daemon.handover_send(&target_owned, number, payload_bytes)
        });
        let outcome = tokio::select! {
            result = &mut send_task => match result {
                Ok(Ok(outcome)) => outcome,
                Ok(Err(error)) => {
                    // Never clear `handing.toml` on an ambiguous service failure (`ResumeUnasked`).
                    return Err(ChangeError::new(format!("{error:#}")));
                }
                Err(error) => {
                    return Err(ChangeError::new(format!(
                        "leader handover wait did not complete: {error}"
                    )));
                }
            },
            () = self.shutdown.cancelled() => {
                if let Some(daemon) = service::lock(&live.daemon).as_ref() {
                    daemon.handover_cancel();
                }
                return Err(ChangeError::new(
                    "the leader stopped while handing leadership over; handing state kept on disk",
                ));
            }
        };

        match outcome {
            crate::supervision::HandoverOutcome::Refused(reason) => {
                // `Leadership.tla::Resume`: target confirmed it did not take `number`.
                let revisions = Arc::clone(&self.revisions);
                let _ = revised(move || revisions.clear_handing()).await;
                drop(guards);
                rollback(reason).await
            }
            crate::supervision::HandoverOutcome::Taken {
                requests,
                process,
                join,
            } => {
                // `Leadership.tla::Handed`, `Handover.tla::OldStop` -> `OldEnd`.
                // Disarm freeze restoration guards so this node never resumes leading.
                guards.restore_live = None;
                let _ = guards._streams_paused.take();
                if let Some(mut jobs_paused) = guards._jobs_paused.take() {
                    jobs_paused.disarm();
                }
                self.set(Serving::Stopping);
                live.status_stop.cancel();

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
                // leader while our links are still open.
                for replica in &engines {
                    if let Some(client) = &replica.client {
                        client.attach_to(&requests, Some(&process));
                    }
                }

                // Redirect any remaining members, await `HandoverDone` from target, reap every
                // local process on this host (`OldStop`), then drop our Storage Server (`OldEnd`).
                let daemon_arc = Arc::clone(&live.daemon);
                let target_owned = target.to_owned();
                let new_hosts = package.config.hosts.clone();
                let finish_res = tokio::task::spawn_blocking(move || {
                    let daemon = service::lock(&daemon_arc);
                    let Some(daemon) = daemon.as_ref() else {
                        return Ok(());
                    };
                    daemon.handover_finish(&target_owned, number, join, new_hosts)
                })
                .await
                .map_err(|error| {
                    ChangeError::new(format!("leader handover finish failed: {error}"))
                })?;
                if let Err(error) = finish_res {
                    warn!("old leader handover finish reported an error: {error:#}");
                }

                // Detach engine clients without sending `Shutdown` and join the stopped daemon.
                leader.detach_all();
                let stopped = service::lock(&live.daemon).take();
                let _ = stop_daemon(stopped).await;

                // Remove our entire state directory (`OldEmpty`).
                let revisions = Arc::clone(&self.revisions);
                revised(move || revisions.remove_all()).await?;

                info!(
                    revision = number,
                    target, "planned leader handover completed; exiting old leader cleanly"
                );
                self.handed.store(true, Ordering::Release);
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
        phases: &mut tokio::sync::watch::Receiver<Option<(u64, Phase)>>,
        held: Option<&CancellationToken>,
    ) -> Result<Followed, ChangeError> {
        let mut switched = None;
        loop {
            phases.borrow_and_update();
            match leader.update_phase(id) {
                Some(Phase::Committed) => {
                    let status = leader.update_status().filter(|update| update.update == id);
                    let followed = Followed {
                        program: status.as_ref().is_some_and(|update| {
                            update.change == proto::admin::ChangeForm::Program
                        }),
                        switched,
                        opens: status.map_or(0, |update| update.opens),
                    };
                    // The change converges only once the update ended: its committed phase
                    // still runs the cleanup that retires what it replaced (a generation
                    // update's engines release the generation their trial kept until each
                    // reported `Committed`), and the daemon
                    // refuses an exec until it ended, so the change's reply and the daemon's
                    // next change agree on its end. A committed update is not rolled back, so
                    // the command's end no longer interrupts the wait.
                    return match leader.updater().settled(id).await {
                        Some(Phase::Committed) => Ok(followed),
                        _ => Err(ChangeError::new("the updater ended before the update did")),
                    };
                }
                Some(Phase::RolledBack | Phase::Abandoned) | None => {
                    let reason = leader
                        .update_status()
                        .and_then(|update| update.failure)
                        .map_or_else(
                            || "the update did not commit".to_owned(),
                            |failure| format!("{}: {}", failure.kind, failure.reason),
                        );
                    return Err(ChangeError::new(reason));
                }
                Some(Phase::Preparing) => {}
                // The switch begins the update's serving of its generation: the first phase seen
                // past the preparation marks it.
                Some(Phase::Switching | Phase::Trial) => {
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
        let prepared_previous = match submission.and_then(|s| s.previous.as_ref()) {
            Some((prev_fd, prev_sysroot)) => prev_fd
                .try_clone()
                .map(|fd| (fd, prev_sysroot.clone()))
                .map_err(anyhow::Error::from)
                .context("duplicating the previous image descriptor"),
            None => service::image::resident_running()
                .context("copying this daemon's own image into memory")
                .map(|own| (own, None)),
        };
        let executed = match (connection, prepared_previous) {
            (Ok(connection), Ok((prev_fd, prev_sysroot))) => {
                // This daemon's own image, resident before the deployment stops for the exec
                // ([`service::image::resident`]).
                let prepared = service::image::resident_running()
                    .context("copying this daemon's own image into memory")
                    .and_then(|image| {
                        let ctx = self.exec_context(live)?;
                        Ok((ctx, image))
                    });
                match prepared {
                    Ok((ctx, image)) => {
                        let target = handoff::Target {
                            image,
                            sysroot: None,
                            reading: handoff::Reading::Refused,
                            members: handoff::Members::Stay,
                        };
                        Box::pin(handoff::exec(
                            ctx,
                            Some(config),
                            Next::Converge(change),
                            target,
                            Some((prev_fd, prev_sysroot)),
                            connection,
                        ))
                        .await
                    }
                    Err(error) => Err(error),
                }
            }
            (Err(error), _) => {
                Err(anyhow::Error::new(error).context("duplicating the command's connection"))
            }
            (_, Err(error)) => Err(error),
        };
        match executed {
            Ok(never) => match never {},
            Err(error) => ChangeError::new(format!(
                "the daemon could not execute its next image: {error:#}"
            )),
        }
    }


    /// Goes on with a submission an image executed this one for ([`Next::Apply`]): reads the
    /// package at its address with this image's configuration, validates it and applies it, as
    /// [`Node::submit_package`] does for a submission of this image's own executable, the
    /// command's connection resumed from `commanded` hearing how the change ended. `refused`
    /// states why this image did not take the deployment over, when the exec failed and the image
    /// that executed it goes on instead. A change that does not converge here has the image
    /// `previous` executed again, which serves the current revision.
    pub(super) async fn apply_submitted(
        self: Arc<Self>,
        submitted: Submitted,
        refused: Option<String>,
        commanded: Option<OwnedFd>,
        previous: Option<handoff::Previous>,
    ) {
        // Keep a duplicated descriptor so if `apply_address` triggers a second exec (for example,
        // a new binary submission that also changes `hosts` or `storage_config`), the CLI's
        // command socket crosses that chained exec and still receives the final convergence report.
        let chained_connection = commanded
            .as_ref()
            .and_then(|descriptor| descriptor.try_clone().ok());
        let mut command = commanded.and_then(|descriptor| {
            command::Connection::resume(descriptor, self.phases())
                .inspect_err(|error| warn!("the command's connection does not go on: {error:#}"))
                .ok()
        });
        let ended = match refused {
            Some(reason) => Err(format!(
                "the submitted image refused the deployment: {reason}"
            )),
            None => {
                // An older daemon image that predates sysroot forwarding hands off a new binary
                // under its own `HLSE_SYSROOT`. If the waiting CLI still declares another
                // sysroot on its command socket, re-exec once into that sysroot before reading
                // the package or built-ins.
                let sysroot_redirect =
                    match chained_connection.as_ref().and_then(command::peer_sysroot) {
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
                                    let held = command.as_ref().map_or_else(
                                        CancellationToken::new,
                                        command::Connection::held,
                                    );
                                    let submission = Submission {
                                        held,
                                        connection: chained_connection,
                                        executed: true,
                                        previous: previous
                                            .as_ref()
                                            .and_then(|prev| prev.clone_backup().ok()),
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

    /// Executes `previous`, the image that executed this one, again with the current revision's
    /// configuration, after a change this image was executed for did not converge. `previous`
    /// is executed only once it states that it reads the handoff (`handoff::Reading::Confirmed`),
    /// and this image is the one the handoff goes back to should it not, so the deployment goes
    /// on either way.
    pub(super) async fn execute_previous(&self, previous: handoff::Previous) {
        Box::pin(self.execute_previous_image(previous)).await;
        // The exec returns only when it did not replace this image, which serves on: the
        // engines lost while its launches were held start here.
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

    /// Executes `previous` again ([`Self::execute_previous`]); returns only when the exec did
    /// not replace this image.
    async fn execute_previous_image(&self, previous: handoff::Previous) {
        let (previous, sysroot, _within) = previous.into_parts();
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
        // effects (`Phase::Abandoned` / `Phase::RolledBack`) when `converge` returns `Err`.
        // Wait for those terminal effects to settle before capturing the exec handoff.
        if let Err(error) = live
            .leader
            .updater()
            .wait_quiescent(Duration::from_secs(30))
            .await
        {
            warn!(
                "waiting for the rolled-back update to settle before executing previous image: \
                 {error:#}"
            );
        }
        info!(
            revision = record.revision,
            "the change rolled back: the daemon executes its previous image again"
        );
        let prepared = service::image::resident_running()
            .context("copying this daemon's own image into memory")
            .and_then(|own| Ok((self.exec_context(&live)?, own)));
        let executed = match prepared {
            Ok((ctx, own)) => {
                // The previous image may be older than the fields this image writes and than
                // the refusal of a handoff it cannot read, so it reads the handoff first.
                let target = handoff::Target {
                    image: previous,
                    sysroot,
                    reading: handoff::Reading::Confirmed,
                    members: handoff::Members::RollBack(self.shutdown.clone()),
                };
                Box::pin(handoff::exec(
                    ctx,
                    Some(current.config),
                    Next::Serve,
                    target,
                    Some((own, None)),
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
        let checkpoints = crate::leader::prepare::resolve_checkpoints(
            &stored.config,
            &record.checkpoints,
            crate::leader::prepare::FETCH_DEADLINE,
        )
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
            return Ok(crate::supervision::MemberExecOutcome::default());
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
        Ok(Ok(outcome)) => {
            if !outcome.succeeded.is_empty() {
                info!(
                    members = ?outcome.succeeded,
                    "rolled back member daemons to their previous images"
                );
            }
            if !outcome.errors.is_empty() {
                warn!(
                    errors = ?outcome.errors,
                    "some member daemons reported errors during rollback"
                );
            }
        }
        Ok(Err(error)) => warn!("rolling back member daemons failed: {error:#}"),
        Err(error) => warn!("member daemon rollback task failed: {error}"),
    }
}
