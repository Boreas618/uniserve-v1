//! The leader's served deployment: its engine processes, replica routing, epochs, and
//! supervision.
//!
//! Protocol handling, tokenization, chat rendering, and media processing live outside the
//! daemon in engine-hosted wasm packages (`packages/*`). [`Leader`] owns only engine process
//! lifecycle, replica routing, request submission/migration, adapters, updates, and
//! observation recording.

pub(crate) mod cache_view;
pub(crate) mod eplb;
pub(crate) mod experts;
pub(crate) mod failover;
pub(crate) mod jobs;
pub(crate) mod prepare;
pub mod replay_buffer;
pub(crate) mod replica;
pub(crate) mod replicas;
pub(crate) mod series;
pub(crate) mod standby;
pub mod wal;
/// Makes `served` name `name`, logging the name it replaces.
fn rename(served: &std::sync::Mutex<Arc<str>>, name: Arc<str>) {
    let former = std::mem::replace(&mut *service::lock(served), Arc::clone(&name));
    info!(%former, name = %name, "the deployment serves under its new name");
}

/// Waits for update `number` of `updates` to commit, roll back or be abandoned, and makes
/// `served` name `name` when it committed: the served name of a change that an update carries.
pub(crate) async fn rename_at_commit(
    updates: &Updater,
    number: u64,
    served: &std::sync::Mutex<Arc<str>>,
    name: Arc<str>,
) {
    if updates.ended(number).await == Some(proto::admin::Stage::Committed) {
        rename(served, name);
    }
}

#[cfg(test)]
mod tests;
pub(crate) mod updates;

use std::collections::BTreeMap;
use std::sync::Arc;

use anyhow::Context as _;
use proto::admin::{NodeUsage, Stage, Unavailable, UpdateReport};
use proto::request::Request;
use tokio::sync::watch;
use tracing::{info, warn};

use self::prepare::{Checkpoints, epoch_hosts, epoch_launches, installed_media, prepare_engine};
use self::replicas::Replicas;
use self::wal::{RequestCheckpoint, RequestEvents, Wal};
use crate::config::{Config, ExplicitKeys, ModelKind};
use crate::engine::client::{EngineClient, EngineOp, EngineReply, SubmitError};
use crate::engine::control::{EngineControl, LaunchNumbers, NodeOp, NodeReply};
use crate::epoch::Epochs;
use crate::observation::log::StatsLogger;
use crate::observation::record::Recorder;
use crate::updates::observe::{Observer, span as observe_span};
use crate::updates::{Transition, Updater};

pub(crate) use self::prepare::stats_sink;
pub use self::replica::AdapterSelection;
pub(crate) use self::replica::{Adapter, Replica};
pub(crate) use self::replicas::{QuiesceGuard, StatusChanges};
pub(crate) use crate::updates::UpdateError;

/// One deployment served over its engine processes.
pub struct Leader {
    /// The name the API serves, which a change renames from the next request on: in place, or
    /// at the commit of the update that carries it ([`rename_at_commit`]).
    served_model_name: Arc<std::sync::Mutex<Arc<str>>>,
    /// Deployment-level fallback configuration initialized from startup/adopted options so
    /// config accessors never panic if the replica list is empty.
    config: std::sync::Mutex<Config>,
    model_kind: ModelKind,
    replicas: Arc<Replicas>,
    updates: Arc<Updater>,
    epochs: Arc<Epochs>,
    recorder: Recorder,
    _stats_logger: Option<StatsLogger>,
    /// The records of the deployment's background requests, which outlive the epochs that
    /// compute them.
    jobs: Arc<jobs::Jobs>,
    /// Pure host-RAM authoritative request WAL surviving soft rollbacks and hard GPU faults.
    wal: Arc<Wal>,
    /// Pure host-RAM real-batch replay ring consumed by `Sanitizer` (strictly real batches, no
    /// synthetic fallback).
    replay_buffer: Arc<replay_buffer::ReplayBuffer>,
    /// Authoritative persisted [`hlse::Checkpointable`] soft state for all four policy interfaces
    /// (`Schedule`, `Allocator`, `KvConnector`, `Controller`), keyed by `(interface, key)`.
    /// Owned by the leader daemon so soft state survives epoch updates, engine faults, in-place
    /// daemon restarts, and cross-host leader switchovers.
    policy_states: std::sync::Mutex<BTreeMap<(String, String), Vec<u8>>>,
}

impl Leader {
    /// All replicas currently in the deployment.
    pub(crate) fn replicas(&self) -> Vec<Arc<Replica>> {
        self.replicas.list()
    }

    /// Enables automatic GPU failover notifications across all current and future replicas and
    /// returns the receiver consumed by [`crate::node::serve::Node`].
    pub(crate) fn enable_failover(
        &self,
    ) -> tokio::sync::mpsc::UnboundedReceiver<failover::FailoverRequest> {
        self.replicas.enable_failover()
    }

    /// Enables post-commit serving-loss notifications across all current and future replicas and
    /// returns the receiver consumed by [`crate::node::serve::Node`].
    pub(crate) fn enable_serving_loss(
        &self,
    ) -> tokio::sync::mpsc::UnboundedReceiver<replica::ServingLoss> {
        self.replicas.enable_serving_loss()
    }

    /// States `revision`, the revision the deployment converged to, to every replica's running
    /// engine, whose reports then carry it ([`Replica::serve_revision`]).
    pub(crate) async fn serve_revision(&self, revision: u64) {
        for replica in self.replicas() {
            replica.serve_revision(revision).await;
        }
    }

    /// Returns an `EngineClient` for any currently serving replica (falling back to any replica).
    pub(crate) fn any_client(&self) -> Option<Arc<EngineClient>> {
        self.replicas.any_client()
    }

    /// Why no engine will serve until the deployment's next package: each closed replica and the
    /// reason its hold closed with (for example that no healthy free GPU can take it off a GPU
    /// that requires a reset), joined by `; `. `None` while no replica is closed, as while a lost
    /// engine is replaced.
    pub(crate) fn closed_reason(&self) -> Option<String> {
        let closed: Vec<String> = self
            .replicas()
            .iter()
            .filter_map(|replica| match replica.hold.state() {
                crate::engine::hold::GateState::Closed(reason) => {
                    Some(format!("replica {} is closed: {reason}", replica.ordinal()))
                }
                _ => None,
            })
            .collect();
        (!closed.is_empty()).then(|| closed.join("; "))
    }

    /// Waits for a currently serving replica and returns its live `EngineClient`.
    pub(crate) async fn wait_client(&self) -> Result<Arc<EngineClient>, SubmitError> {
        self.replicas.wait_client().await
    }

    /// Waits for a currently serving replica's `EngineClient` distinct from `excluded`.
    pub(crate) async fn wait_client_other_than(
        &self,
        excluded: &Arc<EngineClient>,
    ) -> Result<Arc<EngineClient>, SubmitError> {
        self.replicas.wait_client_other_than(excluded).await
    }

    /// Snapshots all serving `(replica, scheduler)` slots for engine-hosted `Schedule::pick`
    /// routing.
    pub(crate) fn routing_slots(&self) -> Vec<proto::request::wire::ReplicaSlot> {
        self.replicas
            .serving_now()
            .into_iter()
            .flat_map(|replica| {
                replica.scheduler_slots().into_iter().map(|(_, slot)| {
                    proto::request::wire::ReplicaSlot {
                        replica: slot.replica,
                        scheduler: slot.scheduler,
                        running: u32::try_from(slot.running).unwrap_or(u32::MAX),
                        free: slot.free,
                    }
                })
            })
            .collect()
    }

    /// Current configuration snapshot of the serving deployment.
    pub(crate) fn serving_config(&self) -> Config {
        self.replicas().first().map_or_else(
            || service::lock(&self.config).clone(),
            |replica| replica.config(),
        )
    }

    /// Lightweight snapshot of the serving deployment's [`crate::config::ServerConfig`].
    pub(crate) fn server_config(&self) -> crate::config::ServerConfig {
        self.replicas().first().map_or_else(
            || service::lock(&self.config).service.server.clone(),
            |replica| replica.server_config(),
        )
    }

    /// The deployment's condition media policy (`media_config`), whose request total sizes the
    /// video submissions' body allowance.
    pub(crate) fn media_config(&self) -> crate::config::MediaConfig {
        self.replicas().first().map_or_else(
            || service::lock(&self.config).checkpoint.media.clone(),
            |replica| replica.media_config(),
        )
    }

    /// The engine control bound to the deployment's first replica, if any.
    pub(crate) fn control(&self) -> Option<Arc<EngineControl>> {
        self.replicas()
            .into_iter()
            .find_map(|replica| replica.control())
    }

    /// Reads Storage Server usage reports from every joined node, if this leader controls engines.
    pub(crate) fn storage_reports(&self) -> Option<anyhow::Result<Vec<NodeUsage>>> {
        let control = self.control()?;
        Some(match control.node_op(NodeOp::StorageReports) {
            Ok(NodeReply::StorageReports(nodes)) => Ok(nodes),
            Ok(_) => Err(anyhow::anyhow!("unexpected reply reading node storage")),
            Err(error) => Err(error),
        })
    }

    /// Watches the active update's `(number, stage)`.
    pub(crate) fn update_watch(&self) -> watch::Receiver<Option<(u64, Stage)>> {
        self.updates.watch()
    }

    /// Returns the stage of update `id` (in flight or recently ended).
    pub(crate) fn update_phase(&self, id: u64) -> Option<Stage> {
        self.updates.phase_of(id)
    }

    /// Returns the current or most recent update report.
    pub(crate) fn update_status(&self) -> Option<UpdateReport> {
        self.updates.status()
    }

    /// The deployment's updater.
    pub(crate) fn updater(&self) -> &Arc<Updater> {
        &self.updates
    }

    /// Requests rollback of the in-flight update with `failure`.
    pub(crate) fn rollback_update(&self, failure: proto::admin::Failure) {
        self.updates.rollback(failure);
    }

    /// Steers the epoch update in flight with the step options of `options`
    /// ([`crate::updates::steer`]): how the requests its drain migrates continue and the share of
    /// new requests its targets take.
    /// Returns the update's number, or `None` while no epoch update that has neither ended nor
    /// turned back is in flight, which nothing then changes.
    pub(crate) fn steer_update(&self, options: &crate::config::UpdateConfig) -> Option<u64> {
        self.updates.steer(
            options.in_flight == proto::admin::InFlight::Recompute,
            self::updates::share_thousandths(options.share),
        )
    }

    /// Attaches a convergence trace to the updater.
    pub(crate) fn trace_updates(&self, trace: Arc<crate::package::trace::Trace>) {
        self.updates.trace_to(trace);
    }

    /// Takes the update transition receiver (called once by status watcher).
    pub(crate) fn update_transitions(
        &self,
    ) -> Option<tokio::sync::mpsc::UnboundedReceiver<Transition>> {
        self.updates.transitions()
    }

    /// Clones the currently loaded adapter map for an exec handoff.
    pub(crate) fn adapters_snapshot(&self) -> BTreeMap<String, Adapter> {
        self.replicas.adapters_snapshot()
    }

    /// Restores the adapter map adopted across an exec handoff.
    pub(crate) fn restore_adapters(&self, adapters: BTreeMap<String, Adapter>) {
        self.replicas.restore_adapters(adapters);
    }

    /// Pauses admissions on every replica.
    pub(crate) fn pause_all(&self) {
        for replica in self.replicas() {
            replica.pause();
        }
    }

    /// Resumes admissions on every replica.
    pub(crate) fn resume_all(&self) {
        for replica in self.replicas() {
            replica.resume();
        }
    }

    /// Applies adopted configuration, pause/sleep state, epoch record, and unavailable marks to
    /// replica 0.
    pub(crate) fn adopt_first(
        &self,
        options: Config,
        paused: bool,
        asleep: bool,
        sleep_paused: bool,
        adopted_record: Option<(u64, proto::admin::EpochStatus)>,
        unavailable: Vec<Unavailable>,
    ) {
        *service::lock(&self.config) = options.clone();
        let records: Vec<_> = adopted_record.into_iter().collect();
        if let Some(first) = self.replicas().first().cloned() {
            first.set_config(options);
            first.adopt_pause(paused, asleep, sleep_paused);
            self.updates.adopt_records(records, unavailable);
        } else {
            self.updates.adopt_records(records, unavailable);
        }
    }

    /// Adds a secondary replica adopted across an exec handoff and starts monitoring it.
    #[expect(
        clippy::too_many_arguments,
        reason = "each adopted replica's options, engine client, control, launch, observer, pause state, epoch record and rollback marks"
    )]
    pub(crate) fn adopt_replica(
        &self,
        ordinal: usize,
        options: &Config,
        client: Option<EngineClient>,
        control: Arc<EngineControl>,
        served: proto::config::EngineArgs,
        observer: Arc<Observer>,
        paused: bool,
        asleep: bool,
        sleep_paused: bool,
        adopted_record: Option<(u64, proto::admin::EpochStatus)>,
        unavailable: Vec<Unavailable>,
    ) {
        let has_client = client.is_some();
        let replica = self.replicas.create_replica_optional(
            options,
            client.map(Arc::new),
            observer,
            self.recorder.clone(),
            ordinal,
        );
        replica.set_control(control);
        replica.set_served(served);
        replica.adopt_pause(paused, asleep, sleep_paused);
        self.updates
            .adopt_records(adopted_record.into_iter().collect(), unavailable);
        if has_client {
            replica.monitor();
        }
        self.replicas.push(replica);
    }

    /// Starts parked standbys for every replica in the deployment.
    pub(crate) fn start_standbys(&self) {
        self.replicas.start_standbys();
    }

    /// Ends every replica's parked standby.
    pub(crate) async fn end_standbys(&self) {
        for replica in self.replicas() {
            replica.end_standby().await;
        }
    }

    /// Marks every replica as shutting down so engine loss never triggers a respawn or standby
    /// start during the drain and teardown window.
    pub fn begin_stopping(&self) {
        for replica in self.replicas() {
            replica.begin_stopping();
        }
    }

    /// Stops every replica and its workers, bounded by each replica's `shutdown_timeout`.
    pub async fn shutdown(&self) -> anyhow::Result<()> {
        self.begin_stopping();
        for replica in self.replicas() {
            replica.close_requests();
        }
        let mut first_error = None;
        for replica in self.replicas() {
            if let Err(error) = replica.shutdown().await
                && first_error.is_none()
            {
                first_error = Some(error);
            }
        }
        match first_error {
            Some(error) => Err(error),
            None => Ok(()),
        }
    }

    /// Whether any serving replica has an engine process running on `host` (`Handover.tla::Moved`).
    pub(crate) fn has_engines_on(&self, host: &str) -> bool {
        self.replicas().iter().any(|replica| {
            replica.client().is_some_and(|client| {
                client
                    .processes()
                    .iter()
                    .any(|process| process.host == host)
            })
        })
    }

    /// Detaches every serving replica's engine links without shutting the engines down and closes
    /// the local request listener (used by the old leader after a planned leader handover).
    pub(crate) fn detach_all(&self) {
        for replica in self.replicas() {
            replica.close_requests();
            if let Some(client) = replica.client() {
                client.detach_world();
            }
        }
        if let Some(control) = self.control() {
            control.close();
        }
    }

    /// Holds every replica's engine launches in this image once a rollback is decided
    /// ([`Replica::hold_launches`]): the previous image the rollback executes again starts any
    /// engine lost from now on, from its own image and environment.
    pub(crate) fn hold_launches(&self) {
        for replica in self.replicas() {
            replica.hold_launches();
        }
    }

    /// Releases the launches [`Self::hold_launches`] held when the rollback's exec did not
    /// replace this image, and starts here the engines lost meanwhile.
    pub(crate) fn release_launches(&self) {
        for replica in self.replicas() {
            replica.release_launches();
        }
    }

    /// Quiesces updates and replica recovery for an exec handoff.
    pub(crate) async fn quiesce(&self) -> QuiesceGuard<'_> {
        self.replicas.quiesce().await
    }

    /// Captures each replica's snapshot and optional live client for a checkpoint or switchover.
    pub(crate) fn engine_snapshot(
        &self,
    ) -> anyhow::Result<
        Vec<(
            crate::node::switchover::ReplicaSnapshot,
            Option<Arc<EngineClient>>,
        )>,
    > {
        if let Some((number, phase)) = self.updates.in_flight() {
            anyhow::bail!(
                "update {number} is {}: the daemon's exec waits until the update ends",
                phase.name()
            );
        }
        self.replicas()
            .iter()
            .map(|replica| replica.engine_snapshot())
            .collect()
    }

    /// The changes of the deployment's serving state from now on.
    pub(crate) fn status_changes(&self) -> StatusChanges {
        self.replicas.status_changes()
    }

    /// Resolves once no replica's engine has a request in flight.
    pub(crate) async fn drained(&self) {
        for replica in self.replicas() {
            replica.drained().await;
        }
    }

    /// The new requests the daemon holds before a replica takes them.
    pub(crate) fn held(&self) -> usize {
        self.replicas.held()
    }

    /// Whether every replica holds new requests.
    pub(crate) fn paused(&self) -> bool {
        self.replicas().iter().all(|replica| replica.is_paused())
    }

    /// The LoRA adapter named `name` the workers hold.
    pub fn adapter(&self, name: &str) -> Option<AdapterSelection> {
        self.replicas.adapter(name)
    }

    /// The names of the LoRA adapters the workers hold.
    pub fn adapter_names(&self) -> Vec<String> {
        self.replicas.adapter_names()
    }

    /// Synchronizes loaded LoRA adapters across all serving replicas.
    pub(crate) async fn hold_adapters(
        &self,
        target: &BTreeMap<String, String>,
    ) -> Result<(), UpdateError> {
        self.replicas.hold_adapters(target).await
    }

    /// The settings of the deployment's Storage Servers as the serving configuration states them.
    pub(crate) fn storage_settings(&self) -> storage::Settings {
        crate::supervision::storage_settings(&self.serving_config())
    }

    /// Updates Storage Server settings across every joined node.
    pub(crate) async fn configure_storage(
        &self,
        settings: storage::Settings,
    ) -> anyhow::Result<()> {
        let Some(control) = self.control() else {
            return Ok(());
        };
        tokio::task::spawn_blocking(move || {
            control
                .node_op(NodeOp::ConfigureStorage(&settings))
                .map(drop)
        })
        .await
        .context("the change of the Storage Servers' settings did not complete")?
    }

    /// Starts the engine processes for the deployment described by `config`.
    #[expect(
        clippy::too_many_arguments,
        reason = "configuration, stated paths, resolved checkpoints, daemon address, instance dir, updater, epochs, recorder and starting revision"
    )]
    pub(crate) async fn start(
        config: &Config,
        stated: &ExplicitKeys,
        checkpoints: &Checkpoints,
        daemon: String,
        instance: &std::path::Path,
        updates: Arc<Updater>,
        epochs: Arc<Epochs>,
        recorder: Recorder,
        revision: u64,
    ) -> anyhow::Result<Self> {
        let deployment = updates.deployment().to_owned();
        let control = Arc::new(EngineControl::new(
            &crate::supervision::request_socket(instance),
            daemon,
            crate::config::leader_host(config),
            deployment,
        )?);

        // The revision's checkpoints were resolved before it began, and its launch carries what
        // they resolved to: nothing is resolved again here.
        let engine_config = prepare_engine(config, stated, checkpoints, installed_media)?;
        let hosts = epoch_hosts(&engine_config)?;
        info!(parallel = ?engine_config.parallel, "starting the engine process");

        let epoch = control.next_engine();
        let launches = epoch_launches(&engine_config, epoch, revision)?;
        let span = observe_span(config);
        let clients =
            futures::future::join_all(launches.into_iter().enumerate().map(|(index, args)| {
                let starting = Arc::clone(&control);
                let recorder = recorder.clone();
                tokio::task::spawn_blocking(move || {
                    let observer = Arc::new(Observer::new(span));
                    let sink = stats_sink(Arc::clone(&observer), recorder, index);
                    let client = starting.start(args.clone(), LaunchNumbers::Auto, sink)?;
                    Ok::<_, anyhow::Error>((client, args, observer))
                })
            }))
            .await
            .into_iter()
            .map(|started| started.context("the engine startup task did not complete")?)
            .collect::<anyhow::Result<Vec<_>>>()
            .context("failed to start the HLSE engine")?;
        let mut clients = clients.into_iter();
        let (client, served, observer) = clients
            .next()
            .context("the engine configuration starts no replicas")?;
        let leader = Self::finish_optional(
            config,
            Arc::clone(&control),
            Some(client),
            served,
            observer,
            updates,
            epochs,
            recorder,
        )?;
        for (index, (client, served, observer)) in clients.enumerate() {
            let replica = leader.replicas.create_replica(
                config,
                Arc::new(client),
                observer,
                leader.recorder.clone(),
                index + 1,
            );
            replica.set_control(Arc::clone(&control));
            replica.set_served(served);
            replica.monitor();
            leader.replicas.push(replica);
        }

        // The epoch's record holds the resolved drafter directory and speculative token count, as
        // its engines opened them.
        let mut deployment = crate::epoch::Epoch::of(config.clone())?;
        checkpoints
            .resolve_speculative(&mut deployment.engine, config.engine.speculative.is_some())?;
        leader.updates.install(epoch, &deployment);
        if let Some((engine, interface)) = leader
            .replicas()
            .first()
            .and_then(|replica| replica.client())
            .and_then(|client| Some((client.engine()?, client.interface())))
        {
            leader.epochs.update_processes(|processes| {
                processes.retain(|process| process.generation != engine);
                processes.push(proto::admin::ManagedProcess {
                    group: crate::engine::control::ENGINE_GROUP.to_owned(),
                    rank: 0,
                    pid: None,
                    epoch: Some(epoch),
                    build: deployment.engine.executable.clone(),
                    generation: engine,
                    state: proto::admin::ProcessState::Serving,
                    interface,
                });
            });
        }
        let publishing = Arc::clone(&control);
        tokio::task::spawn_blocking(move || {
            publishing
                .node_op(NodeOp::PublishEpochs {
                    epochs: &[epoch],
                    hosts: &hosts,
                })
                .map(drop)
        })
        .await
        .context("publishing the first epoch")?
        .context("publishing the first epoch")?;
        info!(epoch, "the engines serve the epoch");
        Ok(leader)
    }

    /// Completes construction of a leader over an optional first engine `client` (`None` when the
    /// replica's engine was lost before a daemon exec, so the incoming update can recover it).
    #[expect(
        clippy::too_many_arguments,
        reason = "options, engine control, client, served arguments, observer, updater, epoch table and recorder"
    )]
    pub(crate) fn finish_optional(
        config: &Config,
        control: Arc<EngineControl>,
        client: Option<EngineClient>,
        served: proto::config::EngineArgs,
        observer: Arc<Observer>,
        updates: Arc<Updater>,
        epochs: Arc<Epochs>,
        recorder: Recorder,
    ) -> anyhow::Result<Self> {
        // The served launch states the format its checkpoint was resolved to, whichever image
        // resolved it.
        let model_kind = ModelKind::of(served.engine_config.model.root);
        let engine = Self::new_optional(
            vec![client.map(Arc::new)],
            config,
            model_kind,
            observer,
            recorder,
            updates,
            epochs,
        )?;
        let replica = engine
            .replicas()
            .first()
            .cloned()
            .context("leader initialized with no first replica")?;
        replica.set_control(control);
        replica.set_served(served);
        Ok(engine)
    }

    /// Serves a model of `model_kind`, the kind its resolved checkpoint's format serves, over
    /// optional independent engine clients (supporting exec recovery of lost engines).
    pub(crate) fn new_optional(
        clients: Vec<Option<Arc<EngineClient>>>,
        options: &Config,
        model_kind: ModelKind,
        observer: Arc<Observer>,
        recorder: Recorder,
        updates: Arc<Updater>,
        epochs: Arc<Epochs>,
    ) -> anyhow::Result<Self> {
        let served_model_name = crate::config::served_model_name(options).to_owned();
        let logging = &options.service.logging;
        let stats_logger = logging
            .log_stats
            .then(|| StatsLogger::start(Arc::clone(recorder.log()), logging.stats_interval));
        let mut replica_options = options.clone();
        replica_options.checkpoint.served_model_name = Some(served_model_name.clone());
        let wal = Arc::new(Wal::new());
        let replay_buffer = Arc::new(replay_buffer::ReplayBuffer::with_recording(
            replay_buffer::DEFAULT_REPLAY_BUFFER_BYTES,
            options.diagnostics.sanitizer.enabled,
        ));
        let replicas = Replicas::new_optional(
            clients,
            &replica_options,
            observer,
            recorder.clone(),
            &updates,
            Arc::clone(&epochs),
            Arc::clone(&wal),
            Arc::clone(&replay_buffer),
        );
        Ok(Self {
            served_model_name: Arc::new(std::sync::Mutex::new(Arc::from(served_model_name))),
            config: std::sync::Mutex::new(replica_options),
            model_kind,
            replicas,
            updates,
            epochs,
            recorder,
            _stats_logger: stats_logger,
            jobs: Arc::default(),
            wal,
            replay_buffer,
            policy_states: std::sync::Mutex::new(BTreeMap::new()),
        })
    }

    /// Returns a sorted snapshot of all daemon-owned `hlse::Checkpointable` policy soft states
    /// across all four policy interfaces (`Schedule`, `Allocator`, `KvConnector`, `Controller`).
    pub(crate) fn policy_states_snapshot(&self) -> Vec<proto::config::PolicyState> {
        service::lock(&self.policy_states)
            .iter()
            .map(|((interface, key), state)| proto::config::PolicyState {
                interface: interface.clone(),
                key: key.clone(),
                state: state.clone(),
            })
            .collect()
    }

    /// Merges updated `hlse::Checkpointable` policy soft states reported by an engine into the
    /// daemon's authoritative store (clearing a key when its policy reports empty state).
    pub(crate) fn record_policy_states(&self, states: Vec<proto::config::PolicyState>) {
        if states.is_empty() {
            return;
        }
        let mut stored = service::lock(&self.policy_states);
        for policy in states {
            let id = (policy.interface, policy.key);
            if policy.state.is_empty() {
                stored.remove(&id);
            } else {
                stored.insert(id, policy.state);
            }
        }
    }

    /// Replaces the daemon's policy state store from a restored daemon checkpoint or cross-host
    /// leader switchover payload.
    pub(crate) fn restore_policy_states(&self, states: Vec<proto::config::PolicyState>) {
        let mut stored = service::lock(&self.policy_states);
        stored.clear();
        for policy in states {
            if !policy.state.is_empty() {
                stored.insert((policy.interface, policy.key), policy.state);
            }
        }
    }

    /// Snapshots live `Checkpointable` policy soft states (`Controller`, `Schedule`, `Allocator`,
    /// `KvConnector`) from `client` (or any serving replica when `None`), merges them into the
    /// daemon's authoritative store, and returns the full persisted snapshot.
    pub(crate) async fn snapshot_live_policy_states(
        &self,
        client: Option<&EngineClient>,
    ) -> Vec<proto::config::PolicyState> {
        let owned;
        let target = match client {
            Some(client) => Some(client),
            None => {
                owned = self.any_client();
                owned.as_deref()
            }
        };
        if let Some(client) = target {
            let op = crate::engine::client::EngineOp::TuneControllers {
                options: Vec::new(),
                trial: None,
                now_ns: crate::clock::now_unix_nanos(),
                events: Vec::new(),
                policy_states: Vec::new(),
                snapshot_only: true,
            };
            match client.operate(op).await {
                Ok(crate::engine::client::EngineReply::ControllerDecision {
                    policy_states,
                    ..
                }) => {
                    self.record_policy_states(policy_states);
                }
                Ok(other) => {
                    tracing::debug!(
                        ?other,
                        "policy snapshot returned unexpected engine reply; using cached states"
                    );
                }
                Err(error) => {
                    tracing::debug!(
                        %error,
                        "policy snapshot failed; using cached policy states"
                    );
                }
            }
        }
        self.policy_states_snapshot()
    }

    /// The deployment's writer of the observation store, which counts its inference requests.
    pub(crate) fn recorder(&self) -> &Recorder {
        &self.recorder
    }

    /// The records of the deployment's background requests.
    pub(crate) fn jobs(&self) -> &Arc<jobs::Jobs> {
        &self.jobs
    }

    /// Pure host-RAM write-ahead log tracking in-flight request records and untrusted trial
    /// token emissions per engine epoch.
    pub fn wal(&self) -> &Arc<Wal> {
        &self.wal
    }

    /// Pure host-RAM replay ring buffer recording recent real prefill/decode batches for
    /// `Sanitizer`.
    pub fn replay_buffer(&self) -> &Arc<replay_buffer::ReplayBuffer> {
        &self.replay_buffer
    }

    /// What the base serves the deployment's handlers as its capabilities, as JSON
    /// (`hlse::handler::capabilities`): for a deployment of a video model, the bounds of its
    /// job records (`video_jobs`: `max_jobs`, `max_retained_bytes`, `retention_seconds`), as
    /// `server_config.video_jobs` states them now; empty for a deployment whose model generates
    /// no video.
    pub(crate) fn capabilities(&self) -> Vec<u8> {
        match self.model_kind {
            ModelKind::Chat => Vec::new(),
            ModelKind::Video => {
                let jobs = self.server_config().video_jobs;
                let capabilities = serde_json::json!({
                    "video_jobs": {
                        "max_jobs": jobs.max_jobs,
                        "max_retained_bytes": jobs.max_retained_bytes,
                        "retention_seconds": jobs.retention.as_secs(),
                    },
                });
                capabilities.to_string().into_bytes()
            }
        }
    }

    /// The single model name the deployment serves.
    pub fn served_model_name(&self) -> Arc<str> {
        Arc::clone(&service::lock(&self.served_model_name))
    }

    /// Serves under `name` from the next request on.
    pub(crate) fn rename(&self, name: &str) {
        rename(&self.served_model_name, name.into());
    }

    /// Serves under `name` from the commit of update `number` on, which runs in the background:
    /// the change that started the update renames the deployment once its target serves for
    /// good, and an update that rolls back or is abandoned leaves the name as it was.
    pub(crate) fn rename_after(&self, number: u64, name: &str) {
        let (updates, served) = (
            Arc::clone(&self.updates),
            Arc::clone(&self.served_model_name),
        );
        let name: Arc<str> = name.into();
        tokio::spawn(async move { rename_at_commit(&updates, number, &served, name).await });
    }

    /// Submits one engine request using optional `(replica, scheduler)` prefill and decode targets
    /// chosen by the deployment's `Schedule::pick`.
    pub(crate) async fn submit_routed(
        &self,
        request: Request,
        prefill_slot: Option<(u32, u32)>,
        decode_slot: Option<(u32, u32)>,
    ) -> Result<(RequestEvents, (u32, Option<u32>)), SubmitError> {
        use service::span::{Stage, enter};

        let epoch_before = self.replicas.program_epoch();
        let trace = request.trace();
        let route = (trace != 0).then(|| enter(Stage::Route, trace));
        let (replica, target, route_reservation) = self
            .replicas
            .route_reserved(&request, prefill_slot, decode_slot, None)
            .await?;
        drop(route);
        let submit = (trace != 0).then(|| enter(Stage::Submit, trace));
        let (events, scheduler) = replica
            .submit(request, Some(target.first.scheduler), target.decode)
            .await?;
        drop(route_reservation);
        drop(submit);
        // If a program swap committed between routing and WAL registration, clear any stale
        // pre-swap decode target and re-evaluate this request under the committed schedule.
        let epoch_after = self.replicas.program_epoch();
        if epoch_after != epoch_before
            && let Some(active) = self.wal.clear_decode_and_snapshot_entry(events.wal_id())
        {
            self.replicas
                .reevaluate_transfers(epoch_after, &self.wal, vec![active])
                .await;
        }
        let served = u32::try_from(replica.ordinal()).unwrap_or(u32::MAX);
        Ok((events, (served, scheduler)))
    }

    /// Submits one engine request routed by the deployment's schedule.
    #[cfg(test)]
    pub(crate) async fn submit(
        &self,
        request: Request,
    ) -> Result<(RequestEvents, (u32, Option<u32>)), SubmitError> {
        self.submit_routed(request, None, None).await
    }

    /// Waits until every serving engine's connection wrote the request commands queued on it
    /// ([`EngineClient::flush`]): an exec calls it once the responses it pauses handed their
    /// streams over or cancelled them, so the cancellations reach the engines before this
    /// process exits. Blocks the calling thread.
    pub(crate) fn flush_engines(&self) {
        for replica in self.replicas() {
            if let Some(client) = replica.client() {
                client.flush();
            }
        }
    }

    /// Takes over an in-flight engine request stream adopted across a daemon `exec` on the
    /// replica at position `replica` of the serving replicas, as the checkpoint placed it
    /// (`RequestEvents::placement`), with what the request's events carried across it
    /// (`continuity`).
    ///
    /// # Errors
    ///
    /// Fails, naming the position, when no replica stands at it: the request's engine identity
    /// names a request on that replica's engine alone, so no other engine may be asked for it.
    pub(crate) fn take_over(
        &self,
        replica: usize,
        engine_request: proto::request::RequestId,
        consumed: u64,
        record: Option<Request>,
        continuity: &RequestCheckpoint,
    ) -> Result<RequestEvents, SubmitError> {
        let replicas = self.replicas();
        let target = replicas.get(replica).ok_or_else(|| {
            SubmitError::Unavailable(format!(
                "the request was handed over on replica {replica}, and the deployment serves {} \
                 replica(s)",
                replicas.len()
            ))
        })?;
        target.take_over(engine_request, consumed, record, continuity)
    }

    /// The spans every process of the deployment keeps in its rings within `span_window`.
    pub(crate) async fn spans(&self) -> Vec<crate::observation::Event> {
        use crate::observation::spans::{SpanOrigin, event, since};

        let replicas = self.replicas();
        let Some(first) = replicas.first() else {
            return Vec::new();
        };
        let window = first.span_window();
        let revision = self.recorder.revision();
        let since = since(std::time::SystemTime::now(), window);

        let mut events = Vec::new();
        for replica in &replicas {
            let Some(client) = replica.client() else {
                continue;
            };
            match client.operate(EngineOp::ReadSpans { since }).await {
                Ok(EngineReply::Spans { epoch, spans }) => {
                    let place = SpanOrigin {
                        replica: Some(replica.ordinal()),
                        epoch: Some(epoch),
                        host: None,
                    };
                    events.extend(spans.iter().map(|span| event(span, place, revision)));
                }
                Ok(_) => warn!(
                    replica = replica.ordinal(),
                    "reading engine spans returned an unexpected reply"
                ),
                Err(error) => warn!(
                    replica = replica.ordinal(),
                    "the spans of the replica's engine were not read: {error}"
                ),
            }
        }

        let Some(control) = first.control() else {
            return events;
        };
        match tokio::task::spawn_blocking(move || control.node_op(NodeOp::NodeSpans { since }))
            .await
        {
            Ok(Ok(NodeReply::NodeSpans(nodes))) => {
                for (host, spans) in &nodes {
                    let place = SpanOrigin {
                        host: Some(host),
                        ..SpanOrigin::default()
                    };
                    events.extend(spans.iter().map(|span| event(span, place, revision)));
                }
            }
            Ok(Ok(_)) => warn!("reading node spans returned an unexpected reply"),
            Ok(Err(error)) => warn!("the nodes' spans were not read: {error:#}"),
            Err(error) => warn!("reading the nodes' spans did not complete: {error}"),
        }
        events
    }

    /// The epochs this node keeps.
    pub(crate) fn epochs(&self) -> Arc<Epochs> {
        Arc::clone(&self.epochs)
    }
}
