//! Member daemon loop, leader-switchover preparation, promotion, and recovery.

use super::*;

/// Runs a member node whose daemon joins the leader's and supervises this node's processes.
/// When the leader switches leadership to this node (`MemberEnded::Switchover`), promotes cleanly
/// in-process without restarting the Storage Server or engines, then serves as the leader.
pub(super) async fn member(
    config: Config,
    deployment: String,
    identity: crate::config::Identity,
    ready: Option<service::ReadyFd>,
    start_lock: Option<command::StartLock>,
    shutdown: CancellationToken,
) -> Result<()> {
    let instance = create_instance()?;
    let mut ready = Ready::new(ready, instance.path());
    ready.report(service::State::Listening);
    let runtime =
        service::RuntimeDirectory::of_user().context("finding the user's runtime directory")?;
    let options = crate::supervision::daemon_options(
        &config,
        &identity,
        instance.path(),
        runtime,
        &deployment,
    );
    let command = command::Listener::bind(&deployment)?;
    drop(start_lock);
    let member_command_stop = CancellationToken::new();
    let command_task = command::serve_member(
        command,
        crate::config::leader_host(&config),
        &member_command_stop,
    );
    let start = Starting::new(options, None).context("failed to start this node's daemon")?;
    let Some(daemon) = start_daemon(start, &shutdown)
        .await
        .context("failed to start this node's daemon")?
    else {
        member_command_stop.cancel();
        let _ = command_task.await;
        return Ok(());
    };
    ready.report(service::State::Serving);
    info!(
        node_rank = identity.rank,
        host = %identity.host,
        "serving this node's processes for the leader"
    );
    Box::pin(member_loop(
        config,
        deployment,
        identity,
        instance,
        ready,
        command_task,
        member_command_stop,
        daemon,
        None,
        shutdown,
    ))
    .await
}

/// Continues serving a member daemon restored from its predecessor's succession.
pub(crate) async fn run_resumed_member(
    resumed: checkpoint::RestoredMember,
    shutdown: CancellationToken,
) -> Result<()> {
    let checkpoint::RestoredMember {
        config,
        deployment,
        identity,
        instance,
        ready,
        command,
        daemon,
        previous,
    } = resumed;
    let member_command_stop = CancellationToken::new();
    let command_task = command::serve_member(
        command,
        crate::config::leader_host(&config),
        &member_command_stop,
    );
    Box::pin(member_loop(
        config,
        deployment,
        identity,
        instance,
        ready,
        command_task,
        member_command_stop,
        daemon,
        previous,
        shutdown,
    ))
    .await
}

/// Core supervision loop for a member daemon: handles planned leader handover promotion and
/// coordinated member-daemon in-place exec, commit, and rollback without restarting engines.
#[expect(
    clippy::too_many_arguments,
    reason = "shared member loop state handed from both fresh start and exec resume"
)]
async fn member_loop(
    config: Config,
    deployment: String,
    identity: crate::config::Identity,
    instance: service::Instance,
    mut ready: Ready,
    mut command_task: tokio::task::JoinHandle<command::Listener>,
    mut member_command_stop: CancellationToken,
    mut daemon: Daemon,
    mut previous: Option<(
        crate::supervision::PreviousImage,
        crate::supervision::Within,
    )>,
    shutdown: CancellationToken,
) -> Result<()> {
    loop {
        let stopper = daemon.stopper();
        let mut ended = tokio::task::spawn_blocking(move || daemon.wait_member());
        let outcome = tokio::select! {
            ended = &mut ended => ended.context("the daemon's service did not complete")??,
            () = shutdown.cancelled() => {
                stopper.stop();
                ended.await.context("the daemon's service did not complete")??
            }
        };
        match outcome {
            MemberEnded::Stopped => {
                member_command_stop.cancel();
                let _ = command_task.await;
                return Ok(());
            }
            MemberEnded::ExecCommit(mut state) => {
                state.local.supervisor.clear_previous();
                if previous.take().is_some() {
                    info!(
                        host = %identity.host,
                        "leader committed upgrade; released member rollback image"
                    );
                }
                daemon = Daemon::resume_member_state(*state)
                    .context("resuming member daemon after upgrade commit")?;
            }
            MemberEnded::ExecRollback { id, mut state } => {
                let Some((prev, _within)) = previous.take() else {
                    if let Err(error) = state.reply_member_exec(id, true, String::new()) {
                        warn!(id, host = %identity.host, "replying to member rollback failed: {error:#}");
                    }
                    daemon = Daemon::resume_member_state(*state)
                        .context("resuming member daemon after no-op rollback")?;
                    continue;
                };
                let crate::supervision::PreviousImage {
                    image: prev_image,
                    sysroot: prev_sysroot,
                    ..
                } = prev;
                member_command_stop.cancel();
                let command = command_task
                    .await
                    .context("recovering the command socket for member exec rollback")?;
                let ctx = checkpoint::MemberExecContext {
                    config: config.clone(),
                    deployment: deployment.clone(),
                    identity: identity.clone(),
                    instance: instance.path().to_path_buf(),
                    command,
                    state: *state,
                };
                info!(
                    id,
                    host = %identity.host,
                    "executing member daemon back to its previous image on leader rollback"
                );
                let executed = checkpoint::exec_member(ctx, id, prev_image, prev_sysroot, None);
                match executed {
                    Ok(never) => match never {},
                    Err(failure) => {
                        let recovered = recover_member_exec_failure(
                            *failure,
                            id,
                            &identity.host,
                            &config,
                            "member rollback exec",
                        )?;
                        member_command_stop = recovered.0;
                        command_task = recovered.1;
                        daemon = recovered.2;
                    }
                }
            }
            MemberEnded::Exec {
                request: req,
                state,
            } => {
                let mut state = *state;
                let target_sysroot = req.has_sysroot.then(|| {
                    if req.sysroot.is_empty() {
                        builder::sysroot::Named::Unset
                    } else {
                        builder::sysroot::Named::Path(PathBuf::from(&req.sysroot))
                    }
                });
                let same_image =
                    !req.digest.is_empty() && req.digest == crate::package::own_image();
                let same_sysroot = match &target_sysroot {
                    None => true,
                    Some(named) => matches!(other_sysroot(named), Ok(false)),
                };
                if same_image && same_sysroot {
                    info!(
                        id = req.id,
                        host = %identity.host,
                        "member daemon already runs target image and sysroot"
                    );
                    let _ = state.reply_member_exec(req.id, true, String::new());
                    daemon = Daemon::resume_member_state(state)
                        .context("resuming member daemon after idempotent exec")?;
                    continue;
                }
                // The image is read from the file system, however long its servers take, while
                // the member's lease goes on: its service loop has ended for the exec.
                let prepared =
                    state.beating(|| -> Result<(OwnedFd, crate::supervision::PreviousImage)> {
                        // The image is made resident before this member stops for the exec
                        // ([`service::image::resident`]), and the bytes checked are the copy's,
                        // which are the ones executed.
                        let image_path = PathBuf::from(&req.image);
                        let new_image =
                            service::image::resident(&image_path).with_context(|| {
                                format!(
                                    "copying the image {} on host {} into memory",
                                    image_path.display(),
                                    identity.host
                                )
                            })?;
                        if !req.digest.is_empty() {
                            let copied = PathBuf::from(format!(
                                "/proc/self/fd/{}",
                                std::os::fd::AsRawFd::as_raw_fd(&new_image)
                            ));
                            let actual =
                                crate::package::image_digest(&copied).with_context(|| {
                                    format!(
                                        "hashing the image {} on host {}",
                                        image_path.display(),
                                        identity.host
                                    )
                                })?;
                            anyhow::ensure!(
                                actual == req.digest,
                                "image {} on host {} has digest {actual}, expected {}",
                                image_path.display(),
                                identity.host,
                                req.digest
                            );
                        }
                        if let Some(named @ builder::sysroot::Named::Path(_)) = &target_sysroot {
                            named.locate().with_context(|| {
                                format!("locating target sysroot on host {}", identity.host)
                            })?;
                        }
                        // Preserve the original committed rollback image/sysroot across chained execs
                        // rather than overwriting it with an uncommitted intermediate binary.
                        let backup = match previous.as_ref() {
                            Some((held, _)) => checkpoint::clone_previous_image(held)
                                .context("cloning held member rollback image")?,
                            None => {
                                let own = service::image::resident_running().context(
                                    "copying this member daemon's own image into memory",
                                )?;
                                crate::supervision::PreviousImage::current(own)
                            }
                        };
                        Ok((new_image, backup))
                    });
                let (new_image, backup) = match prepared {
                    Ok(pair) => pair,
                    Err(error) => {
                        let reason = format!("{error:#}");
                        warn!(
                            id = req.id,
                            host = %identity.host,
                            "refusing member daemon exec: {reason}"
                        );
                        let _ = state.reply_member_exec(req.id, false, reason);
                        daemon = Daemon::resume_member_state(state)
                            .context("resuming member daemon after refused exec")?;
                        continue;
                    }
                };
                member_command_stop.cancel();
                let command = command_task
                    .await
                    .context("recovering the command socket for member exec")?;
                let ctx = checkpoint::MemberExecContext {
                    config: config.clone(),
                    deployment: deployment.clone(),
                    identity: identity.clone(),
                    instance: instance.path().to_path_buf(),
                    command,
                    state,
                };
                info!(
                    id = req.id,
                    host = %identity.host,
                    image = %req.image,
                    "executing member daemon into target image"
                );
                let executed =
                    checkpoint::exec_member(ctx, req.id, new_image, target_sysroot, Some(backup));
                match executed {
                    Ok(never) => match never {},
                    Err(failure) => {
                        let recovered = recover_member_exec_failure(
                            *failure,
                            req.id,
                            &identity.host,
                            &config,
                            "member daemon exec",
                        )?;
                        member_command_stop = recovered.0;
                        command_task = recovered.1;
                        daemon = recovered.2;
                    }
                }
            }
            MemberEnded::Switchover(incoming) => {
                let crate::supervision::IncomingSwitchover {
                    revision,
                    state,
                    local,
                    leader,
                    version,
                    lease,
                } = *incoming;
                // Keep the member's lease renewed on an independent thread across async switchover
                // preparation so a slow or refused handover never lapses the member's `L / 3`
                // lease and kills local engines.
                let renewer = crate::supervision::LeaseRenewer::start(leader, lease);
                let prepared =
                    prepare_switchover(&deployment, &identity, &state, instance.path()).await;
                let (leader, lease) = renewer.stop();
                let mut incoming = crate::supervision::IncomingSwitchover {
                    revision,
                    state,
                    local,
                    leader,
                    version,
                    lease,
                };
                match prepared {
                    Ok(prepared) => {
                        drop(previous);
                        let promoted = commit_and_promote(
                            &deployment,
                            &identity,
                            prepared,
                            incoming,
                            &mut ready,
                            shutdown.clone(),
                        )
                        .await?;
                        member_command_stop.cancel();
                        let command = command_task
                            .await
                            .context("recovering the command socket during leader promotion")?;
                        let start = Start {
                            options: promoted.config.clone(),
                            deployment,
                            revisions: promoted.revisions,
                            recorder: promoted.recorder,
                            instance,
                            ready,
                            connections: promoted.connections,
                            shutdown,
                        };
                        return run_with_admin(
                            start,
                            promoted.listener,
                            promoted.admin,
                            command,
                            First::Serving(Box::new(promoted.brought)),
                        )
                        .await;
                    }
                    Err(reason) => {
                        let reason_text = format!("{reason:#}");
                        warn!(
                            revision,
                            reason = %reason_text,
                            "refusing planned leader switchover and continuing as member"
                        );
                        if let Ok(dir) = crate::package::revision::directory(&deployment)
                            && let Ok(revs) = Revisions::open(dir)
                        {
                            let _ = revs.write_switchover_answer(&SwitchoverAnswer {
                                revision,
                                outcome: SwitchoverDecision::Refused {
                                    reason: reason_text.clone(),
                                },
                            });
                        }
                        let _ = incoming.leader.deliver(&proto::process::FromMember {
                            kind: Some(proto::process::from_member::Kind::HandoverReply(
                                proto::process::HandoverReply {
                                    revision,
                                    taken: false,
                                    error: reason_text,
                                    requests: String::new(),
                                    process: String::new(),
                                    join: String::new(),
                                },
                            )),
                        });
                        daemon = Daemon::resume_member(incoming)
                            .context("resuming member daemon after refusing leader switchover")?;
                    }
                }
            }
        }
    }
}

/// Replies to a failed member `exec` or rollback `exec`, restarts the member command listener,
/// and resumes the member service loop without disturbing running engines.
fn recover_member_exec_failure(
    failure: checkpoint::MemberExecFailure,
    id: u64,
    host: &str,
    config: &Config,
    label: &str,
) -> Result<(
    CancellationToken,
    tokio::task::JoinHandle<command::Listener>,
    Daemon,
)> {
    let checkpoint::MemberExecFailure {
        state,
        command,
        error,
    } = failure;
    let Some(mut state) = state else {
        return Err(error.context(format!("{label} lost service state")));
    };
    let reason = format!("{label} failed: {error:#}");
    warn!(id, host = %host, "{reason}");
    let _ = state.reply_member_exec(id, false, reason);
    let stop = CancellationToken::new();
    let task = command::serve_member(command, crate::config::leader_host(config), &stop);
    let daemon = Daemon::resume_member_state(state)
        .with_context(|| format!("resuming member daemon after {label} failure"))?;
    Ok((stop, task, daemon))
}

/// Everything bound and staged on the target member before the single decisive commit write.
struct PreparedTake {
    payload: checkpoint::SwitchoverPayload,
    config: Config,
    revisions: Arc<Revisions>,
    listener: Listener,
    admin: Listener,
    admin_path: PathBuf,
    join: Option<(::service::Listener, ::service::Endpoint)>,
    process_address: Option<std::net::IpAddr>,
    process_listener: ::service::Listener,
    control: Arc<crate::engine::control::EngineControl>,
    jobs: Vec<crate::leader::jobs::SavedJob>,
    multi_node: bool,
}

/// Everything prepared by [`commit_and_promote`] on a promoted member, ready for [`run_with_admin`].
struct PromotedLeader {
    config: Config,
    revisions: Arc<Revisions>,
    recorder: Recorder,
    connections: Arc<ConnectionManager>,
    listener: Listener,
    admin: Listener,
    brought: Deployment,
}

/// Pre-commit phase of `Leadership.tla::Take`: validates the payload, stages revisions without
/// mutating `current`, and binds every leader listener and socket. Any error leaves this node an
/// untouched member ready to reply `Refused` and resume `serve_member`.
async fn prepare_switchover(
    deployment: &str,
    identity: &crate::config::Identity,
    state: &[u8],
    instance_path: &std::path::Path,
) -> Result<PreparedTake> {
    let (mut payload, config) =
        checkpoint::decode_and_validate_switchover(state, deployment, &identity.host)?;
    let revisions = Arc::new(Revisions::open(crate::package::revision::directory(
        deployment,
    )?)?);
    let exported = std::mem::replace(
        &mut payload.revisions,
        crate::package::revision::ExportedRevisions {
            current: None,
            revisions: Vec::new(),
        },
    );
    {
        let revs = Arc::clone(&revisions);
        tokio::task::spawn_blocking(move || revs.stage_import(&exported))
            .await
            .context("staging imported revisions did not complete")??;
    }

    let listener = Listener::bind(&config.service.admin)
        .await
        .context("failed to bind the new leader's client listener")?;
    let admin_path = instance_path.join("admin.sock");
    let admin = Listener::bind_over(&admin_path, 0o600).with_context(|| {
        format!(
            "binding the new leader's admin socket {}",
            admin_path.display()
        )
    })?;
    let leader_identity = crate::config::leader_identity(&config)?;
    let multi_node = config.placement.hosts.len() > 1;
    let join = if multi_node {
        leader_identity
            .join
            .as_ref()
            .map(Daemon::bind_join)
            .transpose()?
    } else {
        None
    };
    let process_address = if multi_node {
        leader_identity.address.or(identity.address)
    } else {
        None
    };
    let process_listener =
        Daemon::bind_process_socket(&instance_path.join("process.sock"), process_address)?;
    let process_endpoint = process_listener.endpoint().to_string();
    let control = Arc::new(crate::engine::control::EngineControl::new(
        &crate::supervision::request_socket(instance_path),
        process_endpoint,
        identity.host.clone(),
        deployment.to_owned(),
    )?);
    let jobs = checkpoint::restore_jobs(std::mem::take(&mut payload.jobs), None)?;
    Ok(PreparedTake {
        payload,
        config,
        revisions,
        listener,
        admin,
        admin_path,
        join,
        process_address,
        process_listener,
        control,
        jobs,
        multi_node,
    })
}

/// Decisive commit and promotion phase of `Leadership.tla::Take` and `Handover.tla::Take`:
/// atomically swaps `current -> rev`, promotes `incoming.local` into a leader `Daemon`, replies
/// `Taken`, adopts running engines, and sends `HandoverDone`.
async fn commit_and_promote(
    deployment: &str,
    identity: &crate::config::Identity,
    prepared: PreparedTake,
    mut incoming: IncomingSwitchover,
    ready: &mut Ready,
    shutdown: CancellationToken,
) -> Result<PromotedLeader> {
    let PreparedTake {
        payload,
        config,
        revisions,
        listener,
        admin,
        admin_path,
        join,
        process_address,
        process_listener,
        control,
        jobs,
        multi_node,
    } = prepared;
    let request_endpoint = control.request_address().to_owned();
    let process_endpoint = process_listener.endpoint().to_string();

    // Single decisive write (`Leadership.tla::Take`): atomically marks `rev` converged, records
    // `switchover.toml` as `Taken`, and renames `current -> rev`.
    {
        let revs = Arc::clone(&revisions);
        let rev = payload.revision;
        let elapsed = payload.elapsed_s;
        tokio::task::spawn_blocking(move || revs.take_converged(rev, elapsed))
            .await
            .context("committing taken switchover revision did not complete")??;
    }
    info!(
        deployment,
        revision = payload.revision,
        host = %identity.host,
        "committed planned leader switchover as the new leader of record"
    );

    let adopted_pids: std::collections::BTreeMap<u64, u32> = payload
        .replicas
        .iter()
        .filter_map(|replica| {
            let pid = incoming.local.supervisor.pid_of(
                crate::engine::control::ENGINE_GROUP,
                0,
                replica.engine,
            )?;
            Some((replica.engine, pid))
        })
        .collect();
    incoming.local.promote_storage_to_leader(
        payload.peer_secret,
        crate::supervision::storage_settings(&config),
        multi_node,
        process_address,
    );
    incoming.local.address = process_address;

    let (join_listener, join_endpoint) = match join {
        Some((listener, endpoint)) => (Some(listener), Some(endpoint)),
        None => (None, None),
    };
    let join_wire = join_endpoint
        .as_ref()
        .map(ToString::to_string)
        .unwrap_or_default();
    let daemon = Daemon::promote_from_member(
        identity.host.clone(),
        incoming.local,
        process_listener,
        join_listener,
        config.service.admin.node_lease,
        deployment.to_owned(),
    )?;

    // Reply `Taken` with our bound request, process, and join endpoints so the old leader tells
    // running engines to attach and redirects any remaining members.
    incoming.leader.deliver(&proto::process::FromMember {
        kind: Some(proto::process::from_member::Kind::HandoverReply(
            proto::process::HandoverReply {
                revision: payload.revision,
                taken: true,
                error: String::new(),
                requests: request_endpoint,
                process: process_endpoint,
                join: join_wire,
            },
        )),
    })?;

    let recorder = Recorder::new(
        crate::observation::Store::new(
            Arc::new(crate::observation::System),
            crate::observation::Retention::default(),
        )
        .context("creating the observation store")?,
        payload.revision,
    );
    let (updates, epoch_records, awake) =
        Updater::from_daemon(&daemon, deployment.to_owned(), recorder.clone())
            .context("the promoted leader's daemon commands no engine")?;
    if payload.highest_epoch > 0 {
        epoch_records.observe_epoch(payload.highest_epoch);
    }
    // The old leader's launches and storage awaiting retirement are taken before the updater's
    // thread reads the first event, so the closed epochs whose engines it saw end stay
    // retainable here and the storage it held is freed once its engines' exits reach this image.
    updates.take_over(crate::updates::Carried {
        launches: payload.launches,
        retire: payload.retire,
        held: payload.held,
    });
    spawn_advancer(Arc::clone(&updates), awake).context("starting the updater's thread")?;

    let adopted = checkpoint::adopt_switchover_replicas(
        &control,
        payload.replicas,
        &config,
        &recorder,
        Duration::from_secs(30),
    )
    .await?;
    let leader = checkpoint::build_adopted_leader(
        &config,
        &control,
        adopted,
        &adopted_pids,
        updates,
        &epoch_records,
        &recorder,
        jobs,
        payload.adapters,
        payload.admissions_paused,
        true,
    )?;
    leader.restore_policy_states(payload.policy_states);
    if let Some(replay) = payload.replay {
        checkpoint::place_replay(&leader, replay.batches, move || {
            service::msgpack::decode(&replay.bytes)
                .context("decoding the previous leader's replay batches")
        });
    }

    // Signal the old leader that engines have attached so it may detach and run OldStop -> OldEnd.
    let _ = incoming.leader.deliver(&proto::process::FromMember {
        kind: Some(proto::process::from_member::Kind::HandoverDone(
            proto::process::HandoverDone {
                revision: payload.revision,
            },
        )),
    });

    ready.set_endpoints(
        Some(listener.endpoint()?),
        Some(service::Endpoint::unix(&admin_path)),
        join_endpoint,
    );
    let max_buffer_bytes =
        proto::config::request_buffer_bytes(&config.service.server, &config.checkpoint.media);
    let connections = ConnectionManager::new(max_buffer_bytes);
    let stated = ExplicitKeys::from_paths(payload.stated);
    let brought = Deployment {
        config: config.clone(),
        stated,
        leader,
        daemon: Some(daemon),
        streams: Vec::new(),
        token: shutdown,
        next: Next::Serve,
        commanded: None,
        previous: None,
    };
    Ok(PromotedLeader {
        config,
        revisions,
        recorder,
        connections,
        listener,
        admin,
        brought,
    })
}

pub(super) enum SwitchingRecovery {
    Taken,
    Resume,
    Stopped,
}

/// Blocks inside kernel `poll(2)` on `[cancel, listener, connecting...]` until `target_host`
/// rejoins with a decisive `Hello` or `cancel` fires. Zero polling and zero `unsafe`.
fn wait_join_rejoin(
    listener: service::Listener,
    cancel: &service::Cancellation,
    target_host: &str,
    revision: u64,
) -> Option<SwitchingRecovery> {
    use rustix::event::{PollFd, PollFlags, poll};

    let mut connecting: Vec<service::Connection> = Vec::new();
    loop {
        while let Ok(Some(conn)) = listener.try_accept() {
            connecting.push(conn);
        }
        let mut i = 0;
        while i < connecting.len() {
            match connecting[i].try_recv::<proto::process::Hello>() {
                Ok(Some(hello)) => {
                    let _conn = connecting.swap_remove(i);
                    if let Some(proto::process::hello::Peer::Join(join)) = hello.peer
                        && join.host == target_host
                    {
                        return Some(
                            if join.handover_revision == revision && join.handover_taken {
                                SwitchingRecovery::Taken
                            } else {
                                // Target is running again as a member without taking `revision`.
                                SwitchingRecovery::Resume
                            },
                        );
                    }
                }
                Ok(None) => i += 1,
                Err(_) => {
                    connecting.swap_remove(i);
                }
            }
        }
        let mut fds = Vec::with_capacity(2 + connecting.len());
        fds.push(PollFd::new(cancel, PollFlags::IN));
        fds.push(PollFd::new(&listener, PollFlags::IN));
        for conn in &connecting {
            fds.push(PollFd::new(conn, PollFlags::IN));
        }
        match poll(&mut fds, None) {
            Ok(_) => {
                if !fds[0].revents().is_empty() {
                    return None;
                }
            }
            Err(rustix::io::Errno::INTR) => continue,
            Err(_) => return None,
        }
    }
}

/// Recovers a leader that restarted with a durable `switching.toml` (`Leadership.tla::RestartNode`):
/// waits in kernel `poll(2)` for the target rejoining as a member and queries the target's join
/// listener with exponential backoff; never resumes on silence (`ResumeUnasked` forbidden).
pub(super) async fn recover_switching(
    switching: Switching,
    deployment: &str,
    config: &Config,
    shutdown: CancellationToken,
) -> Result<SwitchingRecovery> {
    info!(
        deployment,
        target = %switching.target,
        revision = switching.revision,
        "node restarted during planned leader switchover; awaiting target confirmation"
    );
    // Listen on our own join port if configured so a target that crashed before `Take` and
    // restarted as a member can connect immediately and report it did not take `switching.revision`.
    let join_listener = crate::config::leader_identity(config)
        .ok()
        .and_then(|id| id.join)
        .and_then(|ep| Daemon::bind_join(&ep).ok())
        .map(|(listener, _)| listener);
    let (cancel_join, mut join_task) = match join_listener {
        Some(listener) => {
            let (cancel, cancellation) = service::Cancel::new()
                .context("creating cancellation for switchover recovery listener")?;
            let target_host = switching.target.clone();
            let revision = switching.revision;
            let task = tokio::task::spawn_blocking(move || {
                wait_join_rejoin(listener, &cancellation, &target_host, revision)
            });
            (Some(cancel), Some(task))
        }
        None => (None, None),
    };
    let target_query_ep =
        (switching.join_port > 0 && !switching.target_address.is_empty()).then(|| {
            service::Endpoint::Tcp {
                host: switching.target_address.clone(),
                port: switching.join_port,
            }
        });

    // Derive query timeout and retry bounds directly from the deployment's lease and optional
    // report cadence (`node_lease / 10` = heartbeat interval, `node_lease / 3` = member lease window).
    let query_timeout = (config.service.admin.node_lease / 10).max(Duration::from_millis(1));
    let backoff_initial = config
        .engine
        .worker
        .report_period
        .map_or(query_timeout, |period| period.min(query_timeout))
        .max(Duration::from_millis(1));
    let backoff_max = (config.service.admin.node_lease / 3).max(backoff_initial);
    let mut query_backoff = backoff_initial;
    let mut next_query = tokio::time::Instant::now();
    let mut in_flight_query: Option<
        tokio::task::JoinHandle<anyhow::Result<proto::process::HandoverStatus>>,
    > = None;

    let decision = loop {
        let join_ready = async {
            match join_task.as_mut() {
                Some(task) => task.await.ok().flatten(),
                None => std::future::pending().await,
            }
        };
        let should_schedule_query = in_flight_query.is_none() && target_query_ep.is_some();
        let query_done = async {
            match in_flight_query.as_mut() {
                Some(task) => task.await,
                None => std::future::pending().await,
            }
        };
        let query_due = async {
            if should_schedule_query {
                tokio::time::sleep_until(next_query).await;
            } else {
                std::future::pending().await
            }
        };

        tokio::select! {
            () = shutdown.cancelled() => break SwitchingRecovery::Stopped,
            rejoined = join_ready => {
                join_task = None;
                if let Some(decision) = rejoined {
                    break decision;
                }
            }
            () = query_due => {
                if let Some(ep) = target_query_ep.clone() {
                    let dep = deployment.to_owned();
                    let rev = switching.revision;
                    in_flight_query = Some(tokio::task::spawn_blocking(move || {
                        crate::supervision::query_switchover(
                            &ep,
                            &dep,
                            rev,
                            query_timeout,
                            proto::ENGINE_INTERFACE,
                        )
                    }));
                }
            }
            result = query_done => {
                in_flight_query = None;
                if let Ok(Ok(status)) = result
                    && status.revision == switching.revision
                    && status.known
                {
                    break if status.taken {
                        SwitchingRecovery::Taken
                    } else {
                        SwitchingRecovery::Resume
                    };
                }
                next_query = tokio::time::Instant::now() + query_backoff;
                query_backoff = query_backoff.saturating_mul(2).min(backoff_max);
            }
        }
    };

    // Cancel and await the blocking join listener task before returning so `join_listener` is
    // deterministically closed before the caller binds the join port again (avoiding EADDRINUSE).
    drop(cancel_join);
    if let Some(task) = join_task {
        let _ = task.await;
    }
    Ok(decision)
}
