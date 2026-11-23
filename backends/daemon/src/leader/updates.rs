//! Configuration change entry and update followers for [`Leader`] and [`Replica`].
//!
//! One change of the deployment's configuration is compared option by option
//! ([`proto::reload::changes`]) and executed as its declared effects:
//! - the daemon's own startup-only options: an exec of the daemon, whose next image applies the
//!   rest;
//! - an epoch (engines of another build, build configuration, checkpoint) or replaced Storage
//!   Server: an update in its epoch form, target engines started beside the serving ones;
//! - an edit of host code alone in the modules (the root package's or the built-in packages': a
//!   `Schedule`, `Handler`, `Controller`, `Processor`, `KvPolicy` or `Probe`, in whichever crate
//!   it lies), which leaves every module's device slice and the device probes as they were:
//!   swapped in place at the next step boundary (`Effect::Program`);
//! - any other change of the modules (code a `Model`, `Kernel`, `Runner` or `Tier` reaches, a
//!   kernel source, a probe of another device function) or of graph options: an update in its
//!   generation form, inside the serving engines;
//! - step options: in place, at the engines' next step or immediately in the daemon.

use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::Context as _;
use proto::admin::{InFlight, Phase};
use proto::config::EngineConfig;
use proto::reload::{Effect, Effects, Reload as _};
use tokio::sync::watch;
use tracing::{info, warn};

use super::Leader;
use super::experts;
use super::prepare::{
    deployment, epoch_hosts, epoch_launches, prepare_engine, replica_configs, request_counts,
    stats_sink,
};
use super::replica::{ControlThrottle, EpochTarget, Replica, Replicas};
use crate::config::{Config, Stated};
use crate::engine::client::{EngineClient, EngineOp, EngineReply, Program, Room};
use crate::engine::control::{EngineControl, LaunchNumbers, NodeOp};
use crate::epoch::{Change, Epoch};
use crate::updates::UpdateError;
use crate::updates::change::{Convergence, Serving, Sides};
use crate::updates::interference::{Throttle, Throttling, control as throttle_control};
use crate::updates::observe::{
    Baseline, Observer, Trial, controller_options, next_record, span as observe_span,
};
use crate::updates::update::{EpochSwitch, Node, RoomWanted, Update};

/// Whether `path` is a step-effect option the daemon applies itself, rather than one the
/// engines' schedulers read from [`proto::config::Tuning`].
fn is_daemon_step(path: &str) -> bool {
    matches!(
        path,
        "served_model_name"
            | "paused"
            | "asleep"
            | "flush"
            | "adapters"
            | "profiling_config.span_window"
    ) || matches!(
        path.split('.').next(),
        Some("server_config" | "update_config" | "migration_config" | "storage_config")
    )
}

/// Whether `changes` change an option a generation takes.
fn takes_generation(changes: &[proto::reload::Change]) -> bool {
    changes
        .iter()
        .any(|change| change.effect == Effect::Generation)
}

/// Whether `target`'s graphs are captured otherwise than `serving`'s.
fn graphs_move(serving: &EngineConfig, target: &EngineConfig) -> bool {
    serving.graph_options() != target.graph_options()
}

/// The option paths of a generation's modules: the deployment's package and the built-in
/// packages.
const MODULES: [&str; 2] = ["package", "builtins"];

/// Whether moving from `serving` to `target` may be a program ([`Effect::Program`]): the
/// generation-effect options `changes` names are the modules alone ([`MODULES`]), some module
/// differs, the graph options other than the modules (buckets, logprobs, draft count) stay, and
/// so does every kernel source, since another kernel source is another kernel. Whether it is one
/// the engines tell from the modules' device slices (`Leader::try_program_swap`).
fn modules_alone(
    changes: &[proto::reload::Change],
    serving: &EngineConfig,
    target: &EngineConfig,
) -> bool {
    let modules = |config: &EngineConfig| (config.builtins.clone(), config.package.clone());
    let kernels = |config: &EngineConfig| {
        (
            config.builtins.kernels.clone(),
            config
                .package
                .as_ref()
                .map(|package| package.kernels.clone()),
        )
    };
    let graphs = |config: &EngineConfig| {
        let mut options = config.graph_options();
        options.package = None;
        options.builtins = proto::config::Package::default();
        options
    };
    changes
        .iter()
        .filter(|change| change.effect == Effect::Generation)
        .all(|change| MODULES.contains(&change.path.as_str()))
        && modules(serving) != modules(target)
        && kernels(serving) == kernels(target)
        && graphs(serving) == graphs(target)
}

/// Whether `changes` move a step value the schedulers read from their next step's snapshot.
fn tunes(changes: &[proto::reload::Change]) -> bool {
    changes
        .iter()
        .any(|change| change.effect == Effect::Step && !is_daemon_step(&change.path))
}

/// Each of `replicas` as an epoch change sides it ([`Sides::of`]): the launch its engine serves
/// with and the nodes of that engine ([`serving_nodes_of`]).
fn serving_of(replicas: &[Arc<Replica>]) -> Result<Vec<Serving>, UpdateError> {
    replicas
        .iter()
        .map(|replica| {
            let launch = replica.served();
            let nodes = serving_nodes_of(std::slice::from_ref(replica))?;
            Ok(Serving { launch, nodes })
        })
        .collect()
}

/// The serving engines of `replicas`, one node each, each executing the epoch its replica serves.
fn serving_nodes_of(replicas: &[Arc<Replica>]) -> Result<Vec<Node>, UpdateError> {
    let mut nodes: Vec<Node> = Vec::new();
    for replica in replicas {
        let Some(client) = replica.client() else {
            continue;
        };
        let (config, layout, epoch) = replica
            .served()
            .map(|served| {
                let layout = served.engine_config.layout();
                (served.engine_config, layout, served.epoch)
            })
            .ok_or_else(|| {
                UpdateError::Refused("a replica with an engine serves no launch".to_owned())
            })?;
        let ranks = crate::engine::control::world_hosts(&config)
            .map_err(|error| UpdateError::Refused(format!("{error:#}")))?;
        let first_of = |host: &str| {
            ranks
                .iter()
                .find(|ranks| ranks.host == host)
                .map(|ranks| ranks.first)
                .ok_or_else(|| {
                    UpdateError::Refused(format!(
                        "an engine serves on {host}, where its world places no rank"
                    ))
                })
        };
        let processes = client.processes();
        let mut placed = Vec::with_capacity(processes.len());
        for process in processes {
            placed.push((first_of(&process.host)?, process));
        }
        let head = placed
            .iter()
            .find(|(first, _)| *first == 0)
            .map(|(_, process)| process.engine)
            .ok_or_else(|| {
                UpdateError::Refused("no engine holds its world's first rank".to_owned())
            })?;
        for (rank, process) in placed {
            let scopes = crate::engine::control::host_scopes(&config, &process.host);
            nodes.push(Node::new(
                process.host,
                rank,
                process.engine,
                head,
                scopes,
                layout.clone(),
                epoch,
            ));
        }
    }
    Ok(nodes)
}

/// Keeps an existing replica's assigned devices when an update changes its
/// execution options without requesting a different set of ranks.
fn retain_devices(served: &EngineConfig, target: &mut EngineConfig) {
    for group in &mut target.parallel.worker_groups {
        if let Some(before) = served
            .parallel
            .worker_groups
            .iter()
            .find(|before| before.id == group.id)
            && before.ranks.len() == group.ranks.len()
        {
            group.ranks.clone_from(&before.ranks);
        }
    }
}

/// Returns whether a `MakeRoom` refusal came from a healthy serving engine whose releasable KV
/// segments cannot fit two coexisting engines, rather than from a transport or process failure.
fn is_room_shortage(reason: &str) -> bool {
    reason.contains("too little room")
}

/// The engine the hold of an epoch's replica `index` serves while `clients` serve the deployment.
fn routed_client(clients: &[Option<Arc<EngineClient>>], index: usize) -> Option<Arc<EngineClient>> {
    let spread = index.checked_rem(clients.len())?;
    clients
        .get(index)
        .or(clients.get(spread))
        .cloned()
        .flatten()
}

/// The launch generations of `client`'s world, the scheduler node's first.
fn launches(client: &EngineClient) -> Vec<u64> {
    client
        .processes()
        .into_iter()
        .map(|process| process.engine)
        .collect()
}

impl Leader {
    /// Changes the deployment to `target`, whose package states `stated`, as operation `number`.
    pub(crate) async fn apply(
        &self,
        target: Config,
        stated: Stated,
        force: bool,
        number: u64,
        revision: u64,
    ) -> Result<Convergence, UpdateError> {
        let _replacing = self
            .replicas
            .try_lock_replacing()
            .map_err(|_| UpdateError::InProgress)?;
        let replicas = self.replicas();
        if self.updates.in_flight().is_some() {
            return Err(UpdateError::InProgress);
        }
        let current = replicas[0].config();
        let changes = proto::reload::changes(Some(&current), &target);
        if replicas.iter().any(|replica| replica.client().is_none()) {
            if Effects::of(&changes).daemon {
                let mut next = current;
                next.take(&target, Effect::Daemon);
                return Ok(Convergence::Daemon {
                    config: Box::new(next),
                });
            }
            if self
                .recover_closed_replicas(&replicas, &current, &target, &stated, revision)
                .await?
            {
                return Ok(Convergence::InPlace);
            }
        }
        let named = crate::epoch::change(&deployment(&current)?, &deployment(&target)?);
        if named == Change::Host {
            return self.apply_in_place(target, stated, revision).await;
        }
        let next = deployment(&target)?;
        let Some((serving, record)) = self.epochs.serving() else {
            return self.apply_in_place(target, stated, revision).await;
        };
        let form = if named == Change::Epoch || record.config.executable != next.engine.executable {
            Effect::Epoch
        } else if takes_generation(&changes) || graphs_move(&record.config, &next.engine) {
            Effect::Generation
        } else {
            return Box::pin(self.apply_in_place(target, stated, revision)).await;
        };
        if !force && let Some(mark) = self.updates.unavailable(&next) {
            return Err(UpdateError::Refused(format!(
                "the configuration was rolled back from epoch {} ({}); apply it again with force",
                mark.epoch, mark.reason
            )));
        }
        let options = target.update_config.clone();
        if form == Effect::Epoch {
            // Probe each serving replica's operations thread with a 1-byte room check (`<1 ms` and
            // zero KV shrink on a healthy engine, while bypassing the `room == 0` control-thread
            // fast path). If a predecessor engine's operations thread is unresponsive (cannot
            // yield KV segments or complete `MakeRoom`), stop that wedged launch and recover into
            // the target epoch via `recover_closed_replicas`, retaining all shared model weights
            // zero-copy in VRAM via `NodeOp::KeepWeights`.
            let mut wedged = false;
            for replica in &replicas {
                if let Some(client) = replica.client() {
                    let probe = tokio::time::timeout(
                        Duration::from_secs(5),
                        client.operate(EngineOp::ReserveStorage(Room::Each(1))),
                    )
                    .await;
                    if probe.is_err() {
                        warn!(
                            replica = replica.ordinal(),
                            engine = ?client.engine(),
                            "serving engine operations thread unresponsive; stopping wedged \
                             engine and recovering into target epoch with retained weights"
                        );
                        replica.close_hold(
                            "recovering unresponsive serving engine into target epoch".to_owned(),
                        );
                        let mut states = client.states();
                        if let Some(launch) = client.engine() {
                            self.updates
                                .stop_launch(crate::engine::control::ENGINE_GROUP, launch);
                        }
                        let _ = tokio::time::timeout(
                            Duration::from_secs(15),
                            states.wait_for(|state| {
                                matches!(
                                    state,
                                    crate::engine::client::EngineState::Stopped
                                        | crate::engine::client::EngineState::Failed(_)
                                )
                            }),
                        )
                        .await;
                        wedged = true;
                    }
                }
            }
            if wedged {
                tokio::time::sleep(Duration::from_secs(2)).await;
                if self
                    .recover_closed_replicas(&replicas, &current, &target, &stated, revision)
                    .await?
                {
                    return Ok(Convergence::InPlace);
                }
            }
            if current.flush != target.flush {
                for replica in self.replicas() {
                    if let Some(client) = replica.client() {
                        replica.flush_cache(&client);
                    }
                }
            }
            Box::pin(self.epoch_update(number, &target, next, serving, &options, revision)).await
        } else {
            let mut lighter = target.clone();
            lighter.take(&current, Effect::Generation);
            if let applied @ Convergence::Daemon { .. } =
                Box::pin(self.apply_in_place(lighter, stated, revision)).await?
            {
                return Ok(applied);
            }
            if modules_alone(&changes, &record.config, &next.engine)
                && self
                    .try_program_swap(&target, &next, serving, revision)
                    .await?
            {
                return Ok(Convergence::Program);
            }
            self.generation_update(number, next, serving, &options, revision)
                .await
        }
    }

    /// Swaps the modules of `next` in place as [`Effect::Program`] when they differ from the
    /// serving ones in host code alone, as the engines tell from their device slices; `Ok(false)`
    /// when they compute otherwise on the devices, a generation's change.
    ///
    /// Replica 0's engine builds the modules and tells; on a swap the modules it built are
    /// installed on every sibling replica and parked standby at once, so no other engine runs
    /// `cargo`. A sibling that fails restores every replica to the serving packages, so replicas
    /// never serve different programs.
    async fn try_program_swap(
        &self,
        target: &Config,
        next: &Epoch,
        serving: crate::epoch::EpochId,
        revision: u64,
    ) -> Result<bool, UpdateError> {
        let replicas = self.replicas();
        let mut clients = Vec::with_capacity(replicas.len());
        for replica in replicas {
            let client = replica.client().ok_or(UpdateError::NoEngine)?;
            clients.push((replica, client));
        }
        let Some((first, first_client)) = clients.first() else {
            return Err(UpdateError::NoEngine);
        };
        let program = Program::of(&next.engine);
        let previous = first
            .served()
            .map(|served| Program::of(&served.engine_config))
            .ok_or_else(|| UpdateError::Refused("replica 0 serves no launch".to_owned()))?;

        let reply = first_client
            .operate(EngineOp::ApplyProgram(program.clone()))
            .await
            .map_err(|error| {
                UpdateError::Failed(anyhow::anyhow!("applying the program: {error}"))
            })?;
        let built = match reply {
            EngineReply::ProgramApplied {
                swapped: true,
                built,
            } => built,
            EngineReply::ProgramApplied { swapped: false, .. } => return Ok(false),
            _ => {
                return Err(UpdateError::Failed(anyhow::anyhow!(
                    "unexpected reply applying the program"
                )));
            }
        };
        let program = program.built(built);

        let siblings = futures::future::try_join_all(clients[1..].iter().map(|(_, client)| {
            let program = program.clone();
            async move {
                match client.operate(EngineOp::ApplyProgram(program)).await {
                    Ok(EngineReply::ProgramApplied { swapped: true, .. }) => Ok(()),
                    Ok(EngineReply::ProgramApplied { swapped: false, .. }) => {
                        Err(UpdateError::Failed(anyhow::anyhow!(
                            "a replica found the program's modules computing otherwise after \
                             replica 0 swapped them"
                        )))
                    }
                    Ok(_) => Err(UpdateError::Failed(anyhow::anyhow!(
                        "unexpected reply applying the program on a replica"
                    ))),
                    Err(error) => Err(UpdateError::Failed(anyhow::anyhow!(
                        "applying the program on a replica: {error}"
                    ))),
                }
            }
        }))
        .await;
        if let Err(error) = siblings {
            let _ = futures::future::join_all(clients.iter().map(|(_, client)| {
                let previous = previous.clone();
                async move {
                    let _ = client.operate(EngineOp::ApplyProgram(previous)).await;
                }
            }))
            .await;
            return Err(error);
        }

        for (replica, _) in &clients {
            replica.set_config(target.clone());
            if let Some(mut served) = replica.served() {
                served.engine_config.builtins.clone_from(&program.builtins);
                served.engine_config.package.clone_from(&program.package);
                served.revision = revision;
                replica.set_served(served);
            }
            replica.sync_standby_program(program.clone()).await;
        }
        self.epochs
            .set_packages(serving, program.builtins.clone(), program.package.clone());
        info!(
            revision,
            replicas = clients.len(),
            "the deployment swapped its program at the next step"
        );
        Ok(true)
    }

    /// Whether the serving epoch's engines run another build than this daemon's image.
    pub(crate) fn runs_other_build(&self) -> bool {
        self.epochs
            .serving()
            .is_some_and(|(_, record)| record.config.executable != proto::ENGINE_BUILD)
    }

    /// The per-replica path of a change that starts no update.
    async fn apply_in_place(
        &self,
        target: Config,
        stated: Stated,
        revision: u64,
    ) -> Result<Convergence, UpdateError> {
        let current = self.replicas()[0].config();
        let mut changed = false;
        for replica in self.replicas() {
            match Box::pin(replica.apply(target.clone(), stated.clone(), revision)).await? {
                applied @ (Convergence::Daemon { .. } | Convergence::Update(_)) => {
                    return Ok(applied);
                }
                Convergence::InPlace | Convergence::Program => changed = true,
                Convergence::Unchanged => {}
            }
        }
        if target.update_config != current.update_config {
            self.replicas
                .retain_observer_span(observe_span(&target.update_config));
        }
        let target_name = crate::config::served_model_name(&target);
        if target_name != crate::config::served_model_name(&current) {
            self.rename(target_name);
        }
        if target.adapters != current.adapters {
            self.hold_adapters(&target.adapters).await?;
        }
        Ok(if changed {
            Convergence::InPlace
        } else {
            Convergence::Unchanged
        })
    }

    /// Launches fresh engines on any closed/lost replicas using `target` so a live update can
    /// recover a deployment whose engine exited instead of deadlocking on `NoEngine`.
    ///
    /// Returns `Ok(true)` when every replica was closed and has now started directly on `target`.
    async fn recover_closed_replicas(
        &self,
        replicas: &[Arc<Replica>],
        current: &Config,
        target: &Config,
        stated: &Stated,
        revision: u64,
    ) -> Result<bool, UpdateError> {
        let refused = |error: anyhow::Error| UpdateError::Refused(format!("{error:#}"));
        let control = replicas[0].control().ok_or(UpdateError::NoEngine)?;
        let engine_config = prepare_engine(target, stated).map_err(refused)?;
        let hosts = epoch_hosts(&engine_config).map_err(refused)?;

        // Release private KV/state caches of epochs that no live replica serves anymore while
        // retaining their shared weights on the GPUs, so the recovering epoch starts with full
        // device quota without asking an absent epoch update for room or reloading weights.
        // Also inspect Storage Server quotas so epochs retained across a prior daemon exec or
        // failed recovery are included.
        let mut live_epochs = std::collections::BTreeSet::new();
        let mut dead_epochs = std::collections::BTreeSet::new();
        for replica in replicas {
            if let Some(served) = replica.served() {
                if replica.client().is_some() {
                    live_epochs.insert(served.epoch);
                } else {
                    dead_epochs.insert(served.epoch);
                }
            }
        }
        for &epoch in self.epochs.records().keys() {
            if !live_epochs.contains(&epoch) {
                dead_epochs.insert(epoch);
            }
        }
        {
            let querying = Arc::clone(&control);
            if let Ok(Ok(crate::engine::control::NodeReply::StorageReports(reports))) =
                tokio::task::spawn_blocking(move || querying.node_op(NodeOp::StorageReports)).await
            {
                for report in reports {
                    for quota in report.quotas {
                        for reservation in quota.reservations {
                            for epoch in reservation.epochs {
                                if !live_epochs.contains(&epoch) {
                                    dead_epochs.insert(epoch);
                                }
                            }
                        }
                    }
                }
            }
        }
        for epoch in &live_epochs {
            dead_epochs.remove(epoch);
        }
        let max_known_epoch = self
            .epochs
            .records()
            .keys()
            .chain(live_epochs.iter())
            .chain(dead_epochs.iter())
            .copied()
            .max()
            .unwrap_or(0);
        let target_epoch = max_known_epoch + 1;
        let launches = epoch_launches(&engine_config, target_epoch, revision).map_err(refused)?;
        if launches.len() != replicas.len() {
            return Err(UpdateError::Refused(format!(
                "cannot recover {} closed replica(s) into {} target replica(s)",
                replicas.len(),
                launches.len()
            )));
        }
        let explicit_devices = target.worker_groups.is_some()
            || (stated.contains("device_config.device")
                && target.device_config.device != proto::config::DeviceKind::Cuda)
            || !target.device_config.devices.is_empty();
        let dead_list: Vec<u64> = dead_epochs.iter().copied().collect();
        if !dead_list.is_empty() {
            let dead = dead_list.clone();
            let keeping = Arc::clone(&control);
            let keep_hosts = hosts.clone();
            let keep_result = tokio::task::spawn_blocking(move || {
                keeping
                    .node_op(NodeOp::KeepWeights {
                        epochs: &dead,
                        hosts: &keep_hosts,
                    })
                    .map(drop)
            })
            .await
            .map_err(|error| UpdateError::Failed(anyhow::anyhow!("{error}")))?;
            if let Err(error) = keep_result {
                warn!(
                    "retaining weights alone for closed epochs before recovery failed: {error:#}"
                );
            }
        }

        let mut recovered = Vec::new();
        for (replica, mut args) in replicas.iter().zip(launches) {
            let _replacing = replica.lock_replacing().await;
            if replica.client().is_some() {
                continue;
            }
            if !explicit_devices
                && target.tensor_parallel_size == current.tensor_parallel_size
                && target.data_parallel_size == current.data_parallel_size
                && target.device_config.worker_hosts == current.device_config.worker_hosts
                && let Some(served) = replica.served()
                && args.engine_config.parallel.engine_host
                    == served.engine_config.parallel.engine_host
            {
                retain_devices(&served.engine_config, &mut args.engine_config);
            }
            let client = replica
                .recover_with(target.clone(), args)
                .await
                .map_err(UpdateError::Failed)?;
            recovered.push(client);
        }
        if recovered.is_empty() {
            return Ok(false);
        }
        let next = deployment(target)?;
        for dead in &dead_list {
            self.epochs.release(*dead);
        }
        self.epochs.install(target_epoch, &next, &[]);
        self.epochs.announce_serve(target_epoch);
        let mut processes = self.epochs.processes();
        for client in &recovered {
            if let Some(engine) = client.engine() {
                processes.retain(|process| process.generation != engine);
                processes.push(proto::admin::ManagedProcess {
                    group: crate::engine::control::ENGINE_GROUP.to_owned(),
                    rank: 0,
                    pid: None,
                    epoch: Some(target_epoch),
                    build: next.engine.executable.clone(),
                    generation: engine,
                    state: proto::admin::ProcessState::Serving,
                    interface: client.interface(),
                });
            }
        }
        self.epochs.set_processes(processes);
        let mut published = vec![target_epoch];
        for replica in replicas {
            if let Some(served) = replica.served()
                && !published.contains(&served.epoch)
            {
                published.push(served.epoch);
            }
        }
        let publishing = Arc::clone(&control);
        tokio::task::spawn_blocking(move || {
            publishing
                .node_op(NodeOp::PublishEpochs {
                    epochs: &published,
                    hosts: &hosts,
                })
                .map(drop)
        })
        .await
        .map_err(|error| UpdateError::Failed(anyhow::anyhow!("{error}")))?
        .map_err(UpdateError::Failed)?;
        info!(
            epoch = target_epoch,
            recovered = recovered.len(),
            "recovered closed replica(s) via live update"
        );
        if recovered.len() == replicas.len() {
            if target.update_config != current.update_config {
                self.replicas
                    .retain_observer_span(observe_span(&target.update_config));
            }
            let target_name = crate::config::served_model_name(target);
            if target_name != crate::config::served_model_name(current) {
                self.rename(target_name);
            }
            if target.adapters != current.adapters {
                self.hold_adapters(&target.adapters).await?;
            }
            return Ok(true);
        }
        Ok(false)
    }

    /// Replaces serving replica(s) sequentially while keeping shared weights resident in GPU VRAM
    /// via `NodeOp::KeepWeights`. Used when an `Effect::Epoch` coexistence attempt cannot reclaim
    /// enough KV cache room on the serving engine(s) (for example across a KV layout change or a
    /// monolithic-KV predecessor).
    pub(crate) async fn replace_epoch_keeping_weights(
        &self,
        target: &Config,
        stated: &Stated,
        revision: u64,
    ) -> Result<(), UpdateError> {
        let settled_deadline = tokio::time::Instant::now() + Duration::from_secs(15);
        while self.updates.in_flight().is_some() {
            if tokio::time::Instant::now() >= settled_deadline {
                return Err(UpdateError::InProgress);
            }
            tokio::time::sleep(Duration::from_millis(50)).await;
        }

        let _replacing = self
            .replicas
            .try_lock_replacing()
            .map_err(|_| UpdateError::InProgress)?;
        let replicas = self.replicas();
        if replicas.is_empty() {
            return Err(UpdateError::NoEngine);
        }
        let current = replicas[0].config();
        let refused = |error: anyhow::Error| UpdateError::Refused(format!("{error:#}"));
        let engine_config = prepare_engine(target, stated).map_err(refused)?;
        let probe_launches = epoch_launches(&engine_config, 0, revision).map_err(refused)?;
        if probe_launches.len() != replicas.len() {
            return Err(UpdateError::Refused(format!(
                "cannot replace {} serving replica(s) into {} target replica(s) sequentially",
                replicas.len(),
                probe_launches.len()
            )));
        }

        let drain_budget = Duration::from_secs_f64(target.update_config.drain_s.max(5.0));
        let mut paused_by_us = Vec::with_capacity(replicas.len());
        for replica in &replicas {
            let Some(client) = replica.client() else {
                paused_by_us.push(false);
                continue;
            };
            let was_paused = replica.pause();
            paused_by_us.push(!was_paused);
            let _ = tokio::time::timeout(drain_budget, replica.drained()).await;
            replica.close_hold(
                "replacing serving epoch sequentially with retained weights".to_owned(),
            );
            let mut states = client.states();
            let processes = client.processes();
            if processes.is_empty() {
                if let Some(launch) = client.engine() {
                    self.updates
                        .stop_launch(crate::engine::control::ENGINE_GROUP, launch);
                }
            } else {
                for process in processes {
                    self.updates
                        .stop_launch(crate::engine::control::ENGINE_GROUP, process.engine);
                }
            }
            let _ = tokio::time::timeout(
                Duration::from_secs(30),
                states.wait_for(|state| {
                    matches!(
                        state,
                        crate::engine::client::EngineState::Stopped
                            | crate::engine::client::EngineState::Failed(_)
                    )
                }),
            )
            .await;
            drop(client);
        }

        // Allow the Storage Server to finish cleaning up closed engine client streams before
        // `NodeOp::KeepWeights` releases dead private KV caches.
        tokio::time::sleep(Duration::from_secs(1)).await;

        let recovered = self
            .recover_closed_replicas(&replicas, &current, target, stated, revision)
            .await;
        for (replica, should_resume) in replicas.iter().zip(paused_by_us) {
            if should_resume {
                replica.resume();
            }
        }
        if recovered? {
            Ok(())
        } else {
            Err(UpdateError::Failed(anyhow::anyhow!(
                "sequential epoch replacement did not recover all replicas"
            )))
        }
    }

    /// Starts an update in its generation form.
    async fn generation_update(
        &self,
        number: u64,
        next: Epoch,
        serving: crate::epoch::EpochId,
        options: &crate::config::UpdateConfig,
        revision: u64,
    ) -> Result<Convergence, UpdateError> {
        let nodes = self.serving_nodes()?;
        if nodes.is_empty() {
            return Err(UpdateError::NoEngine);
        }
        let update = Update::generation(
            number,
            next.clone(),
            Arc::clone(&self.epochs),
            serving,
            crate::engine::control::ENGINE_GROUP.to_owned(),
            nodes,
            options.trial,
        );
        let report = self.updates.apply(update)?;
        self.replicas.retain_observer_span(observe_span(options));
        for replica in self.replicas() {
            let (follower, updater) = (Arc::clone(&replica), Arc::clone(&self.updates));
            let (config, kept) = (next.config.clone(), options.clone());
            tokio::spawn(async move {
                follower
                    .follow_generation(&updater, number, &kept, config, revision)
                    .await;
            });
        }
        Ok(Convergence::Update(Box::new(report)))
    }

    /// The serving engines, one node each.
    fn serving_nodes(&self) -> Result<Vec<Node>, UpdateError> {
        serving_nodes_of(&self.replicas())
    }

    /// Starts an update in its epoch form.
    #[allow(clippy::too_many_arguments)]
    async fn epoch_update(
        &self,
        number: u64,
        target: &Config,
        next: Epoch,
        serving: crate::epoch::EpochId,
        options: &crate::config::UpdateConfig,
        revision: u64,
    ) -> Result<Convergence, UpdateError> {
        let refused = |error: anyhow::Error| UpdateError::Refused(format!("{error:#}"));
        let replicas = self.replicas();
        let control = replicas[0].control().ok_or(UpdateError::NoEngine)?;
        let nodes = self.serving_nodes()?;
        if nodes.is_empty() {
            return Err(UpdateError::Refused(format!(
                "no engine serving epoch {} has a launch generation: this daemon neither \
                 started nor adopted one",
                serving.number()
            )));
        }
        let target_epoch = self
            .epochs
            .records()
            .keys()
            .copied()
            .max()
            .unwrap_or(serving.number())
            + 1;

        let engine = prepare_engine(target, &Stated::from_paths(Vec::new())).map_err(refused)?;
        let served = replicas[0].served();
        let processes_otherwise = served
            .as_ref()
            .is_some_and(|served| served.engine_config.model.model != engine.model.model);

        let launches = epoch_launches(&engine, target_epoch, revision).map_err(refused)?;
        let found = serving_of(&replicas)?;
        let target_count = launches.len();
        let Sides {
            moved,
            draining: nodes,
            bystanders,
            targets: starting,
        } = Sides::of(found, launches);
        let predecessors: Vec<u64> = starting
            .iter()
            .map(|(index, _)| {
                replicas
                    .get(*index)
                    .and_then(|replica| replica.served().map(|s| s.epoch))
                    .unwrap_or(serving.number())
            })
            .collect();
        let launches: Vec<_> = starting.into_iter().map(|(_, args)| args).collect();
        if moved.len() < replicas.len() {
            info!(
                moved = ?moved,
                replicas = replicas.len(),
                "the epoch change moves the replicas it touches, and the others serve on"
            );
        } else if target_count != replicas.len() {
            info!(
                serving = replicas.len(),
                target = target_count,
                "the target has another number of replicas: the epoch change moves every replica"
            );
        }
        let configs: Vec<_> = launches
            .iter()
            .map(|args| args.engine_config.clone())
            .collect();
        let mut worlds = Vec::with_capacity(launches.len());
        for args in launches {
            let hosts =
                crate::engine::control::world_hosts(&args.engine_config).map_err(refused)?;
            let numbers: Vec<u64> = hosts.iter().map(|_| control.launch_number()).collect();
            worlds.push((args, hosts, numbers));
        }
        let target_layouts: Vec<_> = configs.iter().map(EngineConfig::layout).collect();
        let mut launches = Vec::new();
        let mut targets = Vec::with_capacity(worlds.len());
        for ((args, _, numbers), predecessor) in worlds.into_iter().zip(&predecessors) {
            let mut parked = args.clone();
            parked.predecessor = Some(proto::request::wire::Predecessor {
                epoch: *predecessor,
            });
            let (placing, numbering) = (Arc::clone(&control), numbers.clone());
            let world =
                tokio::task::spawn_blocking(move || placing.target_world(&parked, &numbering))
                    .await
                    .map_err(|error| UpdateError::Failed(anyhow::anyhow!("{error}")))?
                    .map_err(UpdateError::Failed)?;
            let processes = world
                .iter()
                .map(|(launch, _)| (launch.host.clone(), launch.engine))
                .collect();
            launches.extend(world);
            targets.push((args, processes));
        }

        #[expect(
            clippy::expect_used,
            reason = "an `EpochId`'s record exists: no record is ever removed"
        )]
        let serving_record = self
            .epochs
            .get(serving.number())
            .expect("a recorded epoch's record is never removed");
        let mut record = serving_record;
        record.config = next.engine.clone();
        record.previous = None;
        record.generation = None;

        // If the target raises `mem_fraction_static` above a moved serving replica's current limit,
        // raise the serving replica's quota limit first so the Storage Server's S1 min-across-epochs
        // limit does not trap the starting target epoch under the predecessor's lower fraction.
        let mut raised_fractions = Vec::new();
        for &index in &moved {
            let Some(replica) = replicas.get(index) else {
                continue;
            };
            let (Some(client), Some(served)) = (replica.client(), replica.served()) else {
                continue;
            };
            let prev_dep = served.engine_config.mem_fraction_static;
            let prev_groups: BTreeMap<String, f64> = served
                .engine_config
                .parallel
                .worker_groups
                .iter()
                .filter_map(|group| Some((group.id.0.clone(), group.mem_fraction_static?)))
                .collect();
            let raised_dep = prev_dep.max(engine.mem_fraction_static);
            let mut raised_groups = prev_groups.clone();
            let mut any_raised = raised_dep > prev_dep;
            for (group_id, frac) in &mut raised_groups {
                let target_group_frac = engine
                    .parallel
                    .worker_groups
                    .iter()
                    .find(|g| g.id.0 == *group_id)
                    .and_then(|g| g.mem_fraction_static)
                    .unwrap_or(engine.mem_fraction_static);
                if target_group_frac > *frac {
                    *frac = target_group_frac;
                    any_raised = true;
                }
            }
            if any_raised {
                client
                    .operate(EngineOp::LowerFractions {
                        deployment: raised_dep,
                        groups: raised_groups,
                    })
                    .await
                    .map_err(|error| {
                        UpdateError::Failed(anyhow::anyhow!(
                            "raising the serving replica's GPU fraction limit before epoch start: {error}"
                        ))
                    })?;
                info!(
                    replica = replica.ordinal(),
                    previous = prev_dep,
                    raised = raised_dep,
                    "raised serving replica GPU quota fraction ahead of epoch update"
                );
                raised_fractions.push((index, prev_dep, prev_groups));
            }
        }

        let update = Update::epoch(
            number,
            next.clone(),
            Arc::clone(&self.epochs),
            serving,
            crate::engine::control::ENGINE_GROUP.to_owned(),
            nodes,
            EpochSwitch {
                epoch: target_epoch,
                record,
                launches,
                keeps: options.previous_epoch,
                recompute: options.in_flight == InFlight::Recompute,
                drain: Duration::from_secs_f64(options.drain_s),
                complete: processes_otherwise,
                target_layouts,
                retire: Vec::new(),
                bystanders,
            },
            options.trial,
        );
        let report = match self.updates.apply(update) {
            Ok(report) => report,
            Err(error) => {
                for (index, prev_dep, prev_groups) in raised_fractions {
                    if let Some(client) = replicas.get(index).and_then(|r| r.client()) {
                        let _ = client
                            .operate(EngineOp::LowerFractions {
                                deployment: prev_dep,
                                groups: prev_groups,
                            })
                            .await;
                    }
                }
                return Err(error);
            }
        };
        let epoch_target = EpochTarget {
            control: Arc::clone(&control),
            targets,
            moved,
            config: Box::new(target.clone()),
            epoch: target_epoch,
            keep: options.in_flight == InFlight::Keep,
            raised_fractions,
        };
        let (registry, first, updater, kept) = (
            Arc::clone(&self.replicas),
            Arc::clone(&replicas[0]),
            Arc::clone(&self.updates),
            options.clone(),
        );
        self.replicas.retain_observer_span(observe_span(options));
        tokio::spawn(async move {
            Box::pin(registry.follow_epoch(&first, &updater, number, &kept, epoch_target)).await;
        });
        Ok(Convergence::Update(Box::new(report)))
    }

    /// Takes at a start what of `config` the daemon executes itself rather than the engines'
    /// launch.
    pub(crate) async fn take_start(&self, config: &Config) -> Result<(), UpdateError> {
        for replica in self.replicas() {
            if config.paused {
                replica.pause();
            }
        }
        if !config.adapters.is_empty() {
            self.hold_adapters(&config.adapters).await?;
        }
        if config.asleep {
            for replica in self.replicas() {
                let client = replica.client().ok_or(UpdateError::NoEngine)?;
                replica.sleep(&client).await?;
            }
        }
        Ok(())
    }

    /// Spawns the background task that makes room in serving engines' KV caches whenever an
    /// epoch update's target requests GPU quota room, until `stop` is cancelled.
    ///
    /// Asks for disjoint GPUs run concurrently so multi-host and multi-replica reshapes reclaim
    /// KV cache segments in parallel, while asks that touch the same GPU serialize on per-GPU
    /// locks acquired in sorted UUID order to prevent deadlock.
    pub(crate) fn spawn_room_maker(self: &Arc<Self>, stop: &tokio_util::sync::CancellationToken) {
        let Some(mut asks) = self.updates.room_asks() else {
            return;
        };
        let weak = Arc::downgrade(self);
        let stop = stop.clone();
        let gpu_locks: Arc<
            std::sync::Mutex<BTreeMap<storage::manifest::Gpu, Arc<tokio::sync::Mutex<()>>>>,
        > = Arc::new(std::sync::Mutex::new(BTreeMap::new()));
        tokio::spawn(async move {
            loop {
                let wanted = tokio::select! {
                    () = stop.cancelled() => return,
                    wanted = asks.recv() => match wanted {
                        Some(wanted) => wanted,
                        None => return,
                    },
                };
                let Some(leader) = weak.upgrade() else {
                    return;
                };
                let gpu_locks = Arc::clone(&gpu_locks);
                let stop = stop.clone();
                tokio::spawn(async move {
                    // Serialize only asks that overlap on a GPU; acquire per-GPU locks in
                    // sorted UUID order so multi-GPU asks cannot deadlock.
                    let mut gpus: Vec<storage::manifest::Gpu> =
                        wanted.devices.iter().map(|&(gpu, _)| gpu).collect();
                    gpus.sort_unstable();
                    gpus.dedup();
                    let locks: Vec<Arc<tokio::sync::Mutex<()>>> = {
                        let mut table = service::lock(&gpu_locks);
                        gpus.into_iter()
                            .map(|gpu| {
                                Arc::clone(
                                    table
                                        .entry(gpu)
                                        .or_insert_with(|| Arc::new(tokio::sync::Mutex::new(()))),
                                )
                            })
                            .collect()
                    };
                    let mut guards = Vec::with_capacity(locks.len());
                    for lock in locks {
                        let guard = tokio::select! {
                            () = stop.cancelled() => return,
                            guard = lock.lock_owned() => guard,
                        };
                        guards.push(guard);
                    }

                    let made = tokio::select! {
                        () = stop.cancelled() => return,
                        made = leader.make_room(&wanted) => made,
                    };
                    drop(guards);

                    match &made {
                        Ok(()) => info!(
                            update = wanted.update,
                            host = %wanted.host,
                            launch = wanted.launch,
                            "the serving engines made the room the target asked for"
                        ),
                        Err(reason) => {
                            if is_room_shortage(reason) {
                                *service::lock(&leader.room_shortage) = Some(wanted.update);
                            }
                            warn!(
                                update = wanted.update,
                                host = %wanted.host,
                                launch = wanted.launch,
                                %reason,
                                "the serving engines could not make the room the target asked for"
                            );
                        }
                    }
                    leader.updates.room_made(&wanted, made);
                });
            }
        });
    }

    /// Has every serving engine give back the tail of its KV cache until each GPU `wanted` names
    /// holds the stated bytes beside everything its quota reserves.
    async fn make_room(&self, wanted: &RoomWanted) -> Result<(), String> {
        let devices: BTreeMap<storage::manifest::Gpu, u64> =
            wanted.devices.iter().copied().collect();
        let mut clients: Vec<Arc<EngineClient>> = Vec::new();
        for replica in self.replicas() {
            if let Some(client) = replica.client()
                && !clients.iter().any(|held| Arc::ptr_eq(held, &client))
            {
                clients.push(client);
            }
        }
        if clients.is_empty() {
            return Err("no serving engine holds a KV cache to give room from".to_owned());
        }

        // Fan out across all serving engines concurrently so independent replicas on distinct
        // GPUs shrink their KV cache tails in parallel rather than sequentially.
        futures::future::try_join_all(clients.into_iter().map(|client| {
            let devices = devices.clone();
            async move {
                client
                    .operate(EngineOp::ReserveStorage(Room::Devices(devices)))
                    .await
            }
        }))
        .await?;
        Ok(())
    }
}

impl Replica {
    /// Applies what of `target` no update moves.
    pub(crate) async fn apply(
        self: &Arc<Self>,
        target: Config,
        stated: Stated,
        revision: u64,
    ) -> Result<Convergence, UpdateError> {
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
        let engine = prepare_engine(&target, &stated)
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

    /// Waits for the next thing an update's follower acts on.
    async fn next_phase(
        updater: &crate::updates::Updater,
        number: u64,
        phases: &mut watch::Receiver<Option<(u64, Phase)>>,
        trial: &mut [watch::Receiver<u64>],
        controller_client: Option<&Arc<EngineClient>>,
    ) -> Option<Phase> {
        let ends = updater.ends(number);
        let expiry = async {
            match ends {
                Some(ends) => tokio::time::sleep_until(ends.into()).await,
                None => std::future::pending().await,
            }
        };
        let reading = next_record(trial);
        tokio::select! {
            changed = phases.changed() => {
                if changed.is_err() {
                    return None;
                }
            }
            () = expiry => updater.conclude(number),
            () = reading => {
                if let (Some(sample), Some(client)) =
                    (updater.sample_trial(number, request_counts()), controller_client)
                {
                    match client
                        .operate(EngineOp::TuneControllers {
                            options: sample.options,
                            trial: Some(sample.trial),
                            now_ns: sample.now_ns,
                            series: sample.series,
                        })
                        .await
                    {
                        Ok(EngineReply::ControllerDecision {
                            controller,
                            proposed: Some(proposed),
                        }) if proposed == sample.kept => {
                            if let Some(failure) = updater.controller_rollback(
                                number,
                                &controller,
                                "trial threshold breached".to_owned(),
                            ) {
                                warn!(
                                    number,
                                    controller,
                                    kind = %failure.kind,
                                    reason = %failure.reason,
                                    "the trial controller selected the kept options; rolling back"
                                );
                            }
                        }
                        Ok(_) => {}
                        Err(error) => {
                            tracing::debug!(
                                number,
                                %error,
                                "trial controller evaluation skipped"
                            );
                        }
                    }
                }
            }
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
        config: Config,
        revision: u64,
    ) {
        let mut phases = updater.watch();
        let mut trial = Vec::new();
        let mut phase = updater.phase_of(number);
        let kept_config = self.config();
        loop {
            match phase {
                Some(Phase::Trial) if trial.is_empty() => {
                    let epoch = self.hold.client().map(|client| client.epoch());
                    let target_opts = controller_options(&config, &options.rollback, None);
                    let kept_opts =
                        controller_options(&kept_config, &options.rollback, Some("kept"));
                    let began = updater.begin_trial(|switch| {
                        Trial::begin(
                            options.rollback.clone(),
                            epoch
                                .map(|epoch| {
                                    Baseline::new(
                                        Arc::clone(&self.observer),
                                        epoch,
                                        Some(epoch),
                                        options.rollback.window,
                                        switch,
                                    )
                                })
                                .into_iter()
                                .collect(),
                            request_counts(),
                            target_opts,
                            kept_opts,
                        )
                        .over(self.recorder.store().stats())
                    });
                    if began {
                        trial.push(self.observer.records());
                    }
                }
                Some(Phase::Committed) => {
                    let target = crate::config::engine_config(&config);
                    *service::lock(&self.config) = config;
                    if let Some(args) = service::lock(&self.served).as_mut()
                        && let Ok(target) = &target
                    {
                        args.engine_config.take_generation(target);
                        args.revision = revision;
                    }
                    self.restart_standby();
                    return;
                }
                Some(Phase::RolledBack | Phase::Abandoned) | None => return,
                Some(Phase::Preparing | Phase::Switching | Phase::Trial) => {}
            }
            let client = self.hold.client();
            phase =
                Self::next_phase(updater, number, &mut phases, &mut trial, client.as_ref()).await;
        }
    }

    /// Starts the previous epoch's world of this replica again for a rollback.
    async fn relaunch_previous(
        self: &Arc<Self>,
        control: &Arc<EngineControl>,
        updater: &Arc<crate::updates::Updater>,
        args: Option<proto::config::EngineArgs>,
        stopped: &[u64],
    ) -> anyhow::Result<Arc<EngineClient>> {
        let generation = control.launch_number();
        let started = async {
            let args = args.context("the replica has no served arguments")?;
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
            info!(
                generation,
                "the previous epoch started again on the weights it kept"
            );
            anyhow::Ok(client)
        }
        .await;
        let launched = started
            .as_ref()
            .map(|client| launches(client))
            .unwrap_or_default();
        for (index, previous) in stopped.iter().enumerate() {
            let launch = launched.get(index).copied().unwrap_or(*previous);
            updater.relaunched(*previous, launch);
        }
        started
    }
}

impl Replicas {
    /// Follows an epoch update across the deployment's replicas.
    async fn follow_epoch(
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
        let mut clients = Vec::with_capacity(targets.len());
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
        loop {
            if *served.borrow_and_update() >= epoch {
                break;
            }
            if phase.is_none_or(Phase::ended) {
                restore_fractions().await;
                return;
            }
            tokio::select! {
                changed = served.changed() => {
                    if changed.is_err() {
                        return;
                    }
                }
                next = Replica::next_phase(updater, number, &mut phases, &mut [], None) => {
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
        let mut routed = Vec::with_capacity(clients.len());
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
        let target_clients: Vec<_> = clients.iter().cloned().map(Some).collect();
        let mut everyone = routed.clone();
        everyone.extend(previous.iter().skip(routed.len()).cloned());
        route(&everyone, &routed, &target_clients, keep);
        for (replica, client) in routed.iter().zip(&clients) {
            tokio::spawn(Arc::clone(replica).watch_engine(Arc::downgrade(client)));
        }
        info!(
            epoch,
            replicas = routed.len(),
            "the update's target serves the deployment"
        );

        let previous_epoch = before
            .iter()
            .find_map(|(client, _)| client.as_ref())
            .map(|client| client.epoch());
        let mut trial = Vec::new();
        let mut serving_again: Vec<Option<Arc<EngineClient>>> =
            before.iter().map(|(client, _)| client.clone()).collect();
        let mut relaunched = vec![false; previous.len()];
        let mut returned = false;
        let mut phase = updater.phase_of(number);
        while phase.is_some_and(|phase| !phase.ended()) {
            if phase == Some(Phase::Trial) && trial.is_empty() {
                let judged = || routed.iter().take(previous.len());
                let target_opts = controller_options(&config, &options.rollback, None);
                let kept_opts = controller_options(&config_before, &options.rollback, Some("kept"));
                let began = updater.begin_trial(|switch| {
                    let baselines = judged()
                        .map(|replica| {
                            Baseline::new(
                                replica.observer(),
                                epoch,
                                previous_epoch,
                                options.rollback.window,
                                switch,
                            )
                        })
                        .collect();
                    Trial::begin(
                        options.rollback.clone(),
                        baselines,
                        request_counts(),
                        target_opts,
                        kept_opts,
                    )
                    .over(recorder.store().stats())
                });
                if began {
                    trial = judged()
                        .map(|replica| replica.observer().records())
                        .collect();
                }
            }
            let due = updater.relaunch_due();
            let starting: Vec<usize> = (0..previous.len())
                .filter(|index| {
                    !relaunched[*index]
                        && before[*index].0.as_ref().is_some_and(|client| {
                            launches(client).iter().any(|launch| due.contains(launch))
                        })
                })
                .collect();
            if !starting.is_empty() {
                for index in starting {
                    relaunched[index] = true;
                    let replica = &previous[index];
                    let stopped = before[index].0.as_deref().map(launches).unwrap_or_default();
                    let started = replica
                        .relaunch_previous(&control, updater, before[index].1.clone(), &stopped)
                        .await;
                    match started {
                        Ok(started) => {
                            tokio::spawn(
                                Arc::clone(replica).watch_engine(Arc::downgrade(&started)),
                            );
                            serving_again[index] = Some(started);
                        }
                        Err(error) => {
                            let reason =
                                format!("the previous epoch did not start again: {error:#}");
                            tracing::error!(%reason, "no engine serves the replica's requests");
                            serving_again[index] = None;
                            replica.close_hold(reason);
                        }
                    }
                }
                returned = false;
                phase = updater.phase_of(number);
                continue;
            }
            if !returned && *served.borrow_and_update() < epoch {
                returned = true;
                for (replica, (_, args)) in previous.iter().zip(&before) {
                    replica.replace_served(args.clone());
                    replica.set_config(config_before.clone());
                }
                let mut everyone = previous.clone();
                everyone.extend(routed.iter().skip(previous.len()).cloned());
                route(&everyone, &previous, &serving_again, false);
                warn!(
                    epoch,
                    "the update returns the deployment to the previous epoch"
                );
            }
            tokio::select! {
                changed = served.changed() => {
                    if changed.is_err() {
                        break;
                    }
                }
                next = Replica::next_phase(
                    updater,
                    number,
                    &mut phases,
                    &mut trial,
                    clients.first(),
                ) => phase = next,
            }
        }

        if phase != Some(Phase::Committed) && !returned {
            for (replica, (_, args)) in previous.iter().zip(&before) {
                replica.replace_served(args.clone());
                replica.set_config(config_before.clone());
            }
            let mut everyone = previous.clone();
            everyone.extend(routed.iter().skip(previous.len()).cloned());
            route(&everyone, &previous, &serving_again, false);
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

#[cfg(test)]
mod tests {
    use super::*;

    /// A package of source digest `digest` whose path package `kernels` holds one kernel source
    /// of digest `kernel`.
    fn package(digest: &str, kernel: &str) -> proto::config::Package {
        proto::config::Package {
            directory: "/srv/packages/builtins".to_owned(),
            digest: digest.to_owned(),
            kernels: [(
                "builtin-kernels".to_owned(),
                [("gdn.cu".to_owned(), kernel.to_owned())].into(),
            )]
            .into(),
        }
    }

    /// The engine configuration of the default deployment with `builtins` and `package`.
    fn served(
        builtins: proto::config::Package,
        package: Option<proto::config::Package>,
    ) -> EngineConfig {
        let mut config = crate::config::engine_config(&Config::default()).unwrap();
        config.builtins = builtins;
        config.package = package;
        config
    }

    fn generation(paths: &[&str]) -> Vec<proto::reload::Change> {
        paths
            .iter()
            .map(|path| proto::reload::Change::new((*path).to_owned(), Effect::Generation))
            .collect()
    }

    /// A change of either module, or of both, with every kernel source and graph option kept, is
    /// the engines' to tell as a program from the modules' slices.
    #[test]
    fn a_change_of_modules_alone_may_be_a_program() {
        let serving = served(package("a", "k"), Some(package("p", "k")));

        let builtins = served(package("b", "k"), Some(package("p", "k")));
        assert!(modules_alone(
            &generation(&["builtins"]),
            &serving,
            &builtins
        ));

        let root = served(package("a", "k"), Some(package("q", "k")));
        assert!(modules_alone(&generation(&["package"]), &serving, &root));

        let both = served(package("b", "k"), Some(package("q", "k")));
        assert!(modules_alone(
            &generation(&["package", "builtins"]),
            &serving,
            &both
        ));
    }

    /// Another kernel source, another generation option, a graph option or no change of a module
    /// takes a generation without asking the engines.
    #[test]
    fn a_change_beyond_host_code_takes_a_generation() {
        let serving = served(package("a", "k"), None);

        let kernel = served(package("b", "l"), None);
        assert!(!modules_alone(
            &generation(&["builtins"]),
            &serving,
            &kernel
        ));

        let option = served(package("b", "k"), None);
        assert!(!modules_alone(
            &generation(&["builtins", "max_logprobs"]),
            &serving,
            &option
        ));

        let mut graphs = served(package("b", "k"), None);
        graphs.max_logprobs = graphs.max_logprobs.saturating_add(1);
        assert!(!modules_alone(
            &generation(&["builtins"]),
            &serving,
            &graphs
        ));

        assert!(!modules_alone(&[], &serving, &serving));
    }

    #[tokio::test]
    async fn an_epoch_change_sides_a_serving_replica_without_holding_its_lock() {
        let leader = crate::test_support::scripted_leader();
        let replicas = leader.replicas();
        assert!(
            replicas.iter().all(|replica| replica.client().is_some()),
            "every replica has an engine"
        );
        let launch = proto::config::EngineArgs::new(
            crate::config::engine_config(&Config::default()).unwrap(),
        );
        for replica in &replicas {
            replica.set_served(launch.clone());
        }
        let expected: Vec<_> = replicas
            .iter()
            .map(|replica| {
                serving_nodes_of(std::slice::from_ref(replica)).map_err(|error| error.to_string())
            })
            .collect();

        let (sided, received) = std::sync::mpsc::channel();
        let sides = replicas.clone();
        std::thread::spawn(move || {
            let _ = sided.send(serving_of(&sides).map_err(|error| error.to_string()));
        });
        let found = received
            .recv_timeout(Duration::from_secs(10))
            .expect("the change sides the replicas instead of blocking on their `served` lock");

        match found {
            Ok(found) => {
                assert_eq!(found.len(), replicas.len());
                for (serving, nodes) in found.iter().zip(&expected) {
                    assert_eq!(serving.launch.as_ref(), Some(&launch));
                    let nodes = nodes.as_ref().expect("the nodes alone are found");
                    assert_eq!(serving.nodes.len(), nodes.len());
                }
            }
            Err(error) => {
                let alone = expected
                    .iter()
                    .find_map(|nodes| nodes.as_ref().err())
                    .expect("the change fails only as finding the nodes alone fails");
                assert_eq!(&error, alone);
            }
        }
        leader.shutdown().await.unwrap();
    }

    #[test]
    fn the_daemons_own_step_options_send_no_step_values() {
        let served = Config::default();
        let changed = |change: &dyn Fn(&mut Config)| {
            let mut target = served.clone();
            change(&mut target);
            proto::reload::changes(Some(&served), &target)
        };
        for daemon in [
            changed(&|target| target.paused = true),
            changed(&|target| target.asleep = true),
            changed(&|target| target.flush = 1),
            changed(&|target| target.served_model_name = Some("renamed".to_owned())),
            changed(&|target| {
                target
                    .adapters
                    .insert("sql".to_owned(), "/adapters/sql".to_owned());
            }),
            changed(&|target| {
                target.server_config.request_timeout = Some(Duration::from_secs(45));
            }),
            changed(&|target| target.update_config.drain_s = 12.0),
            changed(&|target| target.migration_config.max_migrations = 8),
        ] {
            assert_eq!(
                Effects::of(&daemon).heaviest(),
                Some(Effect::Step),
                "{daemon:?}"
            );
            assert!(!tunes(&daemon), "{daemon:?}");
        }
        for engine_step in [
            changed(&|target| target.max_num_batched_tokens = std::num::NonZeroUsize::new(4096)),
            changed(&|target| {
                target.scheduler_config.starvation_timeout = Duration::from_secs(45);
            }),
            changed(&|target| {
                target.scheduler_config.schedule_fuel =
                    std::num::NonZeroU64::new(25_000_000).unwrap();
            }),
            changed(&|target| target.kv_cache_config.lease = Duration::from_secs(90)),
            changed(&|target| target.worker_config.compare_tolerance = 0.05),
        ] {
            assert_eq!(
                Effects::of(&engine_step).heaviest(),
                Some(Effect::Step),
                "{engine_step:?}"
            );
            assert!(tunes(&engine_step), "{engine_step:?}");
        }
        let order = changed(&|target| {
            target
                .moe_config
                .expert_order
                .insert("model.layers.0.mlp".to_owned(), vec![1, 0]);
        });
        assert_eq!(Effects::of(&order).heaviest(), Some(Effect::Order));
        assert!(!tunes(&order));
    }

    #[test]
    fn a_layout_is_the_parallel_configuration_slots_and_kv_layout() {
        let served =
            crate::config::engine_config(&Config::default()).expect("the configuration resolves");
        let same = |change: &dyn Fn(&mut EngineConfig)| {
            let mut target = served.clone();
            change(&mut target);
            served.layout() == target.layout()
        };
        assert!(same(&|_| {}));
        assert!(same(
            &|target| target.kv_cache.max_tokens = std::num::NonZeroU64::new(4096)
        ));
        assert!(same(
            &|target| target.kv_cache.host_tier = !target.kv_cache.host_tier
        ));
        assert!(!same(&|target| target.parallel.worker_groups[0].ranks[0]
            .device =
            proto::config::RankDevice::cuda(3)));
        assert!(!same(
            &|target| target.max_running_requests = std::num::NonZeroUsize::new(3).unwrap()
        ));
        assert!(!same(
            &|target| target.kv_cache.block_size = std::num::NonZeroU32::new(32)
        ));
        assert!(same(&|target| {
            target.cuda_graph.decode_batch_sizes =
                Some(vec![std::num::NonZeroU32::new(2).unwrap()]);
        }));
    }

    async fn serving(directory: &std::path::Path) -> Leader {
        let leader = crate::test_support::scripted_leader();
        let config = leader.serving_config();
        let control = EngineControl::new(
            &directory.join("requests.sock"),
            service::Endpoint::unix(directory.join("processes.sock")).to_string(),
            crate::config::leader_host(&config),
            "deployment".to_owned(),
        )
        .unwrap();
        leader.replicas()[0].set_control(Arc::new(control));
        leader.epochs().record(
            1,
            crate::epoch::EpochRecord {
                config: crate::config::engine_config(&config).unwrap(),
                previous: None,
                status: proto::admin::EpochState::Serving,
                generation: Some(1),
            },
        );
        leader
    }

    fn changed(leader: &Leader, change: impl FnOnce(&mut Config)) -> Config {
        let mut config = leader.serving_config();
        change(&mut config);
        config
    }

    async fn apply(leader: &Leader, target: Config) -> Result<Convergence, UpdateError> {
        let stated = Stated::from_paths(Vec::new());
        Box::pin(leader.apply(target, stated, false, 2, 2)).await
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn an_unchanged_package_converges_unchanged() {
        let directory = tempfile::tempdir().unwrap();
        let leader = serving(directory.path()).await;
        let current = changed(&leader, |_| {});

        assert!(
            !leader.runs_other_build(),
            "the serving engines run this image's build"
        );
        let applied = apply(&leader, current).await.unwrap();
        assert_eq!(applied, Convergence::Unchanged);
        assert!(!leader.update_in_flight(), "no update started");

        let fewer = changed(&leader, |config| {
            config.max_running_requests = std::num::NonZeroUsize::new(3).unwrap();
        });
        let moved = apply(&leader, fewer).await;
        assert!(
            !matches!(moved, Ok(Convergence::Unchanged | Convergence::InPlace)),
            "a change of the slot count is an epoch: {moved:?}"
        );
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn engines_of_another_build_than_the_daemons_image_are_an_epoch() {
        let directory = tempfile::tempdir().unwrap();
        let leader = serving(directory.path()).await;
        let epochs = leader.epochs();
        let (serving, mut record) = epochs.serving().unwrap();
        record.config.executable = "1.0.0+0123456789abcdef".to_owned();
        epochs.record(serving.number(), record);

        let current = changed(&leader, |_| {});
        assert!(
            leader.runs_other_build(),
            "the package again moves the engines to this daemon's build"
        );
        let applied = apply(&leader, current).await;
        assert!(
            !matches!(applied, Ok(Convergence::Unchanged | Convergence::InPlace)),
            "engines of another build are an epoch: {applied:?}"
        );
    }

    #[test]
    fn room_shortage_distinguishes_kv_capacity_refusal_from_transport_errors() {
        assert!(is_room_shortage(
            "a release of every KV cache segment past the first across all regions leaves a device too little room for 0 bytes"
        ));
        assert!(!is_room_shortage(
            "no serving engine holds a KV cache to give room from"
        ));
        assert!(!is_room_shortage("broken pipe"));
    }

    #[test]
    fn epoch_release_moves_previous_serving_epoch_out_of_serving_state() {
        let epochs = crate::epoch::Epochs::default();
        let deployment = crate::leader::prepare::deployment(&Config::default()).unwrap();
        epochs.install(1, &deployment, &[]);
        epochs.install(2, &deployment, &[]);
        epochs.release(1);

        assert_eq!(
            epochs.get(1).unwrap().status,
            proto::admin::EpochState::Released
        );
        let (serving, record) = epochs.serving().unwrap();
        assert_eq!(serving.number(), 2);
        assert_eq!(record.status, proto::admin::EpochState::Serving);
    }
}
