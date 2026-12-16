//! Cross-host leader switchover codec, validation, and replica/leader adoption shared by
//! planned leader switchover and in-place daemon exec restoration.

use std::sync::Arc;

use anyhow::Context as _;
use serde::{Deserialize, Serialize};
use tracing::{info, warn};

use crate::config::{Config, ExplicitKeys};
use crate::engine::control::EngineControl;
use crate::leader::prepare::stats_sink;
use crate::leader::{Adapter, Leader};
use crate::observation::record::Recorder;
use crate::updates::Updater;
use crate::updates::observe::{Observer, span as observe_span};

/// The checkpoint/switchover formats this build writes and reads. Format 8 unifies single-choice
/// and multi-choice in-flight compute streams onto [`super::checkpoint::StreamSnapshot::choices`]
/// (`Vec<ChoiceSnapshot>`) and narrows [`crate::leader::wal::RecoveryCursor`] to untrusted
/// trial-epoch tracking, atop format 7's CRIU-style [`service::Checkpointable`] snapshots with
/// explicit [`service::FdTable`] descriptor slot indices, explicit GPU retention records
/// (`GpusSnapshot::retention`), required member node leases, explicit `PreviousSnapshot` rollback
/// build tags, direct `Stopping` and [`PendingStop`] stop serialization, canonical
/// `storage::Claimant` and `hlse_core::updater::WorkerId` types, typed `proto::process::RetireReason`
/// drain state, unified [`service::HandoverReply`]/[`JobSnapshot`]/[`ReplicaSnapshot`] records,
/// direct [`Next`] pending actions, and daemon-owned [`proto::config::PolicyState`] soft states
/// across all `hlse::Checkpointable` policy interfaces under a supervisor shell
/// (`service::shell`). A daemon of format 7 or earlier cannot cross directly into this format: a
/// node enters format 8 by a fresh start.
pub(crate) const FORMATS: service::Versions = service::Versions::new(8, 8);

/// Wire payload sent from the old leader to the target member during a planned leader switchover
/// (`Leadership.tla`, `Handover.tla`).
#[derive(Debug, Serialize, Deserialize)]
pub(crate) struct SwitchoverPayload {
    pub(crate) format: u32,
    pub(crate) deployment: String,
    pub(crate) revision: u64,
    pub(crate) elapsed_s: f64,
    /// Printed target configuration (`hosts[0] == target`).
    pub(crate) config: String,
    pub(crate) stated: Vec<String>,
    pub(crate) api_key: Option<String>,
    /// Exported revisions directory including the converging `revision`.
    pub(crate) revisions: crate::package::revision::ExportedRevisions,
    /// Serving replicas and their worlds (`(host, engine_id)` pairs).
    pub(crate) replicas: Vec<ReplicaSnapshot>,
    pub(crate) adapters: std::collections::BTreeMap<String, Adapter>,
    pub(crate) admissions_paused: bool,
    /// Polled background jobs carried across the host move (`Handover.tla`).
    pub(crate) jobs: Vec<super::checkpoint::JobSnapshot>,
    /// Deployment Storage Server peer secret, if issued.
    pub(crate) peer_secret: Option<[u8; 32]>,
    /// Engine interface versions spoken by the active engines.
    pub(crate) spoken: Vec<u32>,
    /// Monotonic high-water mark of every epoch number issued or observed by this deployment.
    #[serde(default)]
    pub(crate) highest_epoch: u64,
    /// Every launch the old leader's updater knows (`Updater::carried`), so the new leader's
    /// retention of a closed epoch still proves the engines the old leader saw end.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub(crate) launches: Vec<crate::supervision::processes::Launch>,
    /// The epochs awaiting retirement in the old leader's updater (`Updater::carried`); empty
    /// from an old leader that states none.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub(crate) retire: Vec<u64>,
    /// Each `(epoch, launch)` whose epoch's storage the old leader's updater holds until the
    /// engine of `launch` is proven ended (`Updater::carried`); empty from an old leader that
    /// states none.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub(crate) held: Vec<(u64, u64)>,
    /// Daemon-owned [`hlse::Checkpointable`] soft states across all four policy interfaces
    /// (`Schedule`, `Allocator`, `KvConnector`, `Controller`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub(crate) policy_states: Vec<proto::config::PolicyState>,
    /// The replay ring's batches, which the sanitizer verifies updates with, saved while the
    /// deployment served, before the freeze; `None` when the ring held none.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) replay: Option<super::checkpoint::ReplayBytes>,
}

/// Encodes a [`SwitchoverPayload`] as MessagePack bytes.
pub(crate) fn encode_switchover(payload: &SwitchoverPayload) -> anyhow::Result<Vec<u8>> {
    service::msgpack::encode(payload).context("encoding the leader switchover payload")
}

/// Decodes and validates a [`SwitchoverPayload`] before staging or binding anything on the target.
pub(crate) fn decode_and_validate_switchover(
    bytes: &[u8],
    expected_deployment: &str,
    expected_host: &str,
) -> anyhow::Result<(SwitchoverPayload, Config)> {
    let payload: SwitchoverPayload =
        service::msgpack::decode(bytes).context("decoding the leader switchover payload")?;
    anyhow::ensure!(
        FORMATS.speaks(payload.format),
        "the switchover is of format {}; this image reads formats {FORMATS}",
        payload.format
    );
    anyhow::ensure!(
        payload.deployment == expected_deployment,
        "switchover names deployment {}, not {expected_deployment}",
        payload.deployment
    );
    if let Some(unspoken) = payload
        .spoken
        .iter()
        .find(|version| !proto::ENGINE_INTERFACE.speaks(**version))
    {
        anyhow::bail!(
            "the deployment's engines speak interface v{unspoken}, which this image ({}) does not",
            proto::ENGINE_INTERFACE
        );
    }
    let mut config = read_config(&payload.config)?;
    config.service.server.api_key = payload.api_key.clone();
    anyhow::ensure!(
        crate::config::leader_host(&config) == expected_host,
        "switchover package names leader {}, not this node ({expected_host})",
        crate::config::leader_host(&config)
    );
    let stated = ExplicitKeys::from_paths(payload.stated.clone());
    crate::config::validate(&config, &stated).context("invalid target serving configuration")?;
    crate::media::Connector::new(&config.checkpoint.media)
        .context("invalid target media configuration")?;
    for (index, replica) in payload.replicas.iter().enumerate() {
        let options = replica_options(&replica.config, &config)
            .with_context(|| format!("reading the configuration of replica {index}"))?;
        crate::epoch::Epoch::of(options)
            .with_context(|| format!("resolving the configuration of replica {index}"))?;
    }
    Ok((payload, config))
}

/// Adopts every replica of a planned leader switchover on the new leader, waiting for each engine
/// world to attach to `control` (bounded by `timeout` so a crashed old leader never wedges the
/// committed new leader: any engine that did not attach is left `None` for automatic recovery).
pub(crate) async fn adopt_switchover_replicas(
    control: &Arc<EngineControl>,
    replicas: Vec<ReplicaSnapshot>,
    config: &Config,
    recorder: &Recorder,
    timeout: std::time::Duration,
) -> anyhow::Result<Vec<Adopted>> {
    // The old leader's launch numbers continue here for every replica, with an engine to adopt or
    // none, before any of them can launch.
    for replica in &replicas {
        control.continue_numbers(replica.next_engine);
    }
    let adopting = Arc::clone(control);
    let daemon_options = config.clone();
    let reporting = recorder.clone();
    let (cancel, abandoned) = service::Cancel::new()?;
    let timer = tokio::spawn(async move {
        tokio::time::sleep(timeout).await;
        cancel.cancel();
    });
    let result = tokio::task::spawn_blocking(move || {
        std::thread::scope(|scope| {
            let handles: Vec<_> = replicas
                .into_iter()
                .enumerate()
                .map(|(index, replica)| {
                    let adopting = &adopting;
                    let daemon_options = &daemon_options;
                    let reporting = &reporting;
                    let abandoned = &abandoned;
                    scope.spawn(move || -> anyhow::Result<Adopted> {
                        let options = replica_options(&replica.config, daemon_options)?;
                        let served = replica.served.clone();
                        let observer = Arc::new(Observer::new(observe_span(&options)));
                        let sink = stats_sink(Arc::clone(&observer), reporting.clone(), index);
                        let client = if replica.engine == 0 {
                            None
                        } else {
                            let processes = if replica.processes.is_empty() {
                                vec![(served.host.clone(), replica.engine)]
                            } else {
                                replica.processes.clone()
                            };
                            match adopting.adopt_world(
                                &processes,
                                served.epoch,
                                crate::engine::control::WorldControls::default(),
                                sink,
                                Some(abandoned),
                            ) {
                                Ok(client) => Some(client),
                                Err(error) => {
                                    warn!(
                                        replica = index,
                                        engine = replica.engine,
                                        "engine did not attach across leader switchover ({error:#}); \
                                         replica will recover on this leader"
                                    );
                                    None
                                }
                            }
                        };
                        Ok(Adopted {
                            snapshot: ReplicaSnapshot {
                                control: None,
                                peer_controls: Vec::new(),
                                relaunch: false,
                                ..replica
                            },
                            options,
                            served,
                            observer,
                            client,
                        })
                    })
                })
                .collect();
            handles
                .into_iter()
                .map(|handle| {
                    handle
                        .join()
                        .map_err(|_| anyhow::anyhow!("replica switchover adopt thread panicked"))?
                })
                .collect::<anyhow::Result<Vec<_>>>()
        })
    })
    .await
    .context("the switchover engines' adoption did not complete")?;
    timer.abort();
    result
}

/// Builds a serving [`Leader`] from already-adopted replicas (shared by in-place exec restoration
/// and planned cross-host leader switchover).
#[expect(
    clippy::too_many_arguments,
    reason = "shared leader assembly across exec restore and cross-host leader switchover"
)]
pub(crate) fn build_adopted_leader(
    config: &Config,
    control: &Arc<EngineControl>,
    adopted: Vec<Adopted>,
    adopted_pids: &std::collections::BTreeMap<u64, u32>,
    updates: Arc<Updater>,
    epoch_records: &Arc<crate::epoch::Epochs>,
    recorder: &Recorder,
    jobs: Vec<crate::leader::jobs::SavedJob>,
    adapters: std::collections::BTreeMap<String, Adapter>,
    admissions_paused: bool,
    start_monitoring: bool,
) -> anyhow::Result<Arc<Leader>> {
    let mut adopted = adopted.into_iter();
    let Adopted {
        snapshot: first_snapshot,
        options,
        served,
        observer,
        client,
    } = adopted.next().context("the checkpoint names no replicas")?;
    let served_epoch = served.epoch;
    let first_meta = client
        .as_ref()
        .map(|c| (c.interface(), c.build().map(str::to_owned)));
    let first_served = served.engine_config.clone();
    let mut relaunches = vec![first_snapshot.relaunch];
    let leader = Arc::new(
        Leader::finish_optional(
            config,
            Arc::clone(control),
            client,
            served,
            observer,
            updates,
            Arc::clone(epoch_records),
            recorder.clone(),
        )
        .context("finishing the deployment the checkpoint names")?,
    );
    leader.jobs().restore(
        jobs,
        &config.service.server.video_jobs,
        crate::leader::jobs::unix_now(),
    );
    let first_record = if let Some((interface, build)) = first_meta {
        Some((
            served_epoch,
            record_adopted(
                epoch_records,
                recorder,
                served_epoch,
                (first_snapshot.engine, interface, build.as_deref()),
                adopted_pids.get(&first_snapshot.engine).copied(),
                (&options, &first_served),
            )?,
        ))
    } else {
        None
    };
    if admissions_paused {
        leader.pause_all();
        info!("admissions stay closed across the switchover");
    }
    leader.adopt_first(
        options,
        first_snapshot.paused,
        first_snapshot.asleep,
        first_snapshot.sleep_paused,
        first_record,
        first_snapshot.unavailable,
    );
    for (index, adopted) in adopted.enumerate() {
        let Adopted {
            snapshot,
            options,
            served,
            observer,
            client,
        } = adopted;
        relaunches.push(snapshot.relaunch);
        let replica_record = if let Some(client) = &client
            && epoch_records.recorded(served.epoch).is_none()
        {
            Some((
                served.epoch,
                record_adopted(
                    epoch_records,
                    recorder,
                    served.epoch,
                    (snapshot.engine, client.interface(), client.build()),
                    adopted_pids.get(&snapshot.engine).copied(),
                    (&options, &served.engine_config),
                )?,
            ))
        } else {
            None
        };
        leader.adopt_replica(
            index + 1,
            &options,
            client,
            Arc::clone(control),
            served,
            observer,
            snapshot.paused,
            snapshot.asleep,
            snapshot.sleep_paused,
            replica_record,
            snapshot.unavailable,
        );
    }
    leader.restore_adapters(adapters);
    // A replica whose engine was lost after the previous image decided a rollback starts here,
    // from this image and its environment, when this image serves on; an image executed to
    // converge a change recovers it with that change, as any replica checkpointed with no engine.
    if start_monitoring {
        leader.start_standbys();
        for (replica, relaunch) in leader.replicas().iter().zip(relaunches) {
            if relaunch && replica.client().is_none() {
                replica.relaunch_lost();
            }
        }
    }
    Ok(leader)
}

/// One replica's serialized snapshot shared across in-place daemon exec and planned leader
/// switchover (during cross-host switchover, `control` and `peer_controls` are empty).
#[derive(Debug, Serialize, Deserialize)]
pub(crate) struct ReplicaSnapshot {
    /// The scheduler engine's control connection snapshot (`None` on cross-host switchover).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) control: Option<service::ConnectionSnapshot>,
    /// The control connections of the world's other engines, in the order of `processes` after
    /// the scheduler's. A peer's process lives under its own connection (the member that runs it
    /// ends it when that connection closes), so an exec checkpoints each alongside the scheduler's.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub(crate) peer_controls: Vec<Option<service::ConnectionSnapshot>>,
    pub(crate) engine: u64,
    pub(crate) next_engine: u64,
    #[serde(default)]
    pub(crate) processes: Vec<(String, u64)>,
    pub(crate) served: proto::config::EngineArgs,
    pub(crate) config: String,
    pub(crate) paused: bool,
    pub(crate) asleep: bool,
    pub(crate) sleep_paused: bool,
    pub(crate) unavailable: Vec<proto::admin::Unavailable>,
    /// The replica's engine was lost, its end proven, after the previous image decided a
    /// rollback, which left its start to this image.
    #[serde(default)]
    pub(crate) relaunch: bool,
}

pub(super) fn replica_options(printed: &str, daemon: &Config) -> anyhow::Result<Config> {
    let mut options = read_config(printed)?;
    proto::reload::Reload::take(&mut options, daemon, proto::reload::UpdateKind::Daemon);
    Ok(options)
}

/// The configuration another image printed for this one to serve with
/// ([`crate::config::parse_printed`]), naming its model by its directory alone when it states
/// both.
pub(super) fn read_config(printed: &str) -> anyhow::Result<Config> {
    let mut options = crate::config::parse_printed(printed)?;
    let directory = options
        .checkpoint
        .model_dir
        .as_deref()
        .and_then(std::path::Path::to_str);
    if directory.is_some() && options.checkpoint.model.as_deref() == directory {
        options.checkpoint.model = None;
    }
    Ok(options)
}

/// A replica checkpointed across exec and adopted by this image: its snapshot, the options it
/// serves with, the launch it serves, its observer and its engine's client (none for a replica
/// that had no engine).
pub(crate) struct Adopted {
    snapshot: ReplicaSnapshot,
    options: Config,
    served: proto::config::EngineArgs,
    observer: Arc<Observer>,
    client: Option<crate::engine::client::EngineClient>,
}

/// Resolves the `(host, engine)` process list to adopt across a daemon `exec`:
/// - Uses the serialized `replica_processes` when present and consistent with `served`.
/// - When resuming from an older daemon image (which did not serialize `processes`) or when a
///   previous exec left a single-host member replica tagged with `leader_host`, derives the
///   single host from `world_hosts(&served.engine_config)` so member-hosted replicas keep or
///   recover their actual host identity without restarting.
pub(super) fn resolved_adopted_processes(
    replica_processes: &[(String, u64)],
    engine: u64,
    served: &proto::config::EngineArgs,
    leader_host: &str,
) -> Vec<(String, u64)> {
    if let Ok(world) = crate::engine::control::world_hosts(&served.engine_config)
        && world.len() == 1
    {
        let placed = &world[0].host;
        if replica_processes.is_empty()
            || (replica_processes.len() == 1
                && replica_processes[0].1 == engine
                && replica_processes[0].0 != *placed)
        {
            return vec![(placed.clone(), engine)];
        }
    }
    if !replica_processes.is_empty() {
        return replica_processes.to_vec();
    }
    vec![(leader_host.to_owned(), engine)]
}

/// Adopts the engine of every replica the exec handed over (`replicas`, each with its engine's
/// control connection), in handoff order. Each adoption waits for its engine to dial the request
/// socket again and greet, so the replicas are adopted on threads of their own, at once.
pub(super) async fn adopt_replicas(
    control: &Arc<EngineControl>,
    replicas: Vec<(ReplicaSnapshot, crate::engine::control::WorldControls)>,
    config: &Config,
    recorder: &Recorder,
) -> anyhow::Result<Vec<Adopted>> {
    // The previous image's launch numbers continue here for every replica, with an engine to
    // adopt or none (an epoch that failed before the exec leaves none, yet its numbers still name
    // the Storage Server's regions and the updater's launches), before any of them can launch.
    for (replica, _) in &replicas {
        control.continue_numbers(replica.next_engine);
    }
    let adopting = Arc::clone(control);
    let daemon_options = config.clone();
    let leader_host = crate::config::leader_host(config);
    let reporting = recorder.clone();
    tokio::task::spawn_blocking(move || {
        std::thread::scope(|scope| {
            let handles: Vec<_> = replicas
                .into_iter()
                .enumerate()
                .map(|(index, (replica, controls))| {
                    let adopting = &adopting;
                    let daemon_options = &daemon_options;
                    let leader_host = &leader_host;
                    let reporting = &reporting;
                    scope.spawn(move || -> anyhow::Result<_> {
                        let options = replica_options(&replica.config, daemon_options)?;
                        let mut served = replica.served.clone();
                        let observer = Arc::new(Observer::new(observe_span(&options)));
                        let sink = stats_sink(Arc::clone(&observer), reporting.clone(), index);
                        let client = if replica.engine == 0 {
                            None
                        } else {
                            let processes = resolved_adopted_processes(
                                &replica.processes,
                                replica.engine,
                                &served,
                                leader_host,
                            );
                            Some(adopting.adopt_world(
                                &processes,
                                served.epoch,
                                controls,
                                sink,
                                None,
                            )?)
                        };
                        // Keep `served.engine_config.executable` aligned with the adopted engine's
                        // actual build so any crash-recovery relaunch selects its matching image.
                        if let Some(build) = client.as_ref().and_then(|c| c.build())
                            && !build.is_empty()
                        {
                            served.engine_config.executable = build.to_owned();
                        }
                        Ok(Adopted {
                            snapshot: replica,
                            options,
                            served,
                            observer,
                            client,
                        })
                    })
                })
                .collect();
            handles
                .into_iter()
                .map(|handle| {
                    handle
                        .join()
                        .map_err(|_| anyhow::anyhow!("replica adopt thread panicked"))?
                })
                .collect::<anyhow::Result<Vec<_>>>()
        })
    })
    .await
    .context("the engines' adoption did not complete")?
}

/// Builds the adopted epoch record for `epoch`, records its process in the metrics recorder and
/// node process table, and returns the [`proto::admin::EpochStatus`] to be adopted exclusively
/// through [`crate::updates::Updater::adopt_records`].
pub(super) fn record_adopted(
    epochs: &crate::epoch::Epochs,
    recorder: &Recorder,
    epoch: u64,
    engine: (u64, Option<u32>, Option<&str>),
    pid: Option<u32>,
    (options, served): (&Config, &proto::config::EngineConfig),
) -> anyhow::Result<proto::admin::EpochStatus> {
    let (record, process) = adopted_epoch(epoch, engine, pid, (options, served))?;
    recorder.process(&crate::config::leader_host(options), &process);
    epochs.adopt_process(process);
    Ok(record)
}

pub(super) fn adopted_epoch(
    epoch: u64,
    (engine, interface, build): (u64, Option<u32>, Option<&str>),
    pid: Option<u32>,
    (options, served): (&Config, &proto::config::EngineConfig),
) -> anyhow::Result<(proto::admin::EpochStatus, proto::admin::ManagedProcess)> {
    let mut deployment = crate::epoch::Epoch::of(options.clone())?;
    if let Some(build) = build {
        build.clone_into(&mut deployment.engine.executable);
    }
    // The record carries the resolved drafter directory and speculative token count the engine
    // opened (`Checkpoints::resolve_speculative`), so the next change compares against it.
    if let Some(drafter) = served.speculative.drafter() {
        deployment
            .engine
            .speculative
            .resolve_drafter(drafter.to_path_buf());
    }
    if deployment
        .engine
        .speculative
        .num_speculative_tokens
        .is_none()
    {
        deployment.engine.speculative.num_speculative_tokens =
            served.speculative.num_speculative_tokens;
    }
    for (dest, src) in deployment
        .engine
        .parallel
        .replicas
        .iter_mut()
        .zip(served.parallel.replicas.iter())
    {
        if let (Some(dest_spec), Some(src_spec)) = (&mut dest.speculative, &src.speculative)
            && dest_spec.num_speculative_tokens.is_none()
        {
            dest_spec.num_speculative_tokens = src_spec.num_speculative_tokens;
        }
    }
    let record = proto::admin::EpochStatus {
        epoch,
        engine_config: deployment.engine.clone(),
        previous: None,
        status: hlse_core::updater::EpochRecordState::Serving,
        generation: None,
    };
    let process = proto::admin::ManagedProcess {
        group: crate::engine::control::ENGINE_GROUP.to_owned(),
        rank: 0,
        pid,
        epoch: Some(epoch),
        build: deployment.engine.executable.clone(),
        generation: engine,
        state: proto::admin::ProcessState::Serving,
        interface,
    };
    Ok((record, process))
}
