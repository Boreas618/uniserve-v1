//! The leader's served deployment: its engine processes, replica routing, epochs, and
//! supervision.
//!
//! Protocol handling, tokenization, chat rendering, and media processing live outside the
//! daemon in engine-hosted wasm packages (`packages/*`). [`Leader`] owns only engine process
//! lifecycle, replica routing, request submission/migration, adapters, updates, and
//! observation recording.

pub mod experts;
pub mod migration;
pub(crate) mod prepare;
pub(crate) mod replica;
pub mod standby;
#[cfg(test)]
mod tests;
pub(crate) mod updates;

use std::collections::BTreeMap;
use std::sync::Arc;

use anyhow::Context as _;
use proto::admin::{NodeUsage, Phase, Unavailable, UpdateReport};
use proto::request::Request;
use tokio::sync::watch;
use tracing::{info, warn};

use self::migration::{RequestEvents, Target};
use self::prepare::{detect_model_kind, epoch_hosts, epoch_launches, prepare_engine};
use self::replica::{Replicas, Slot};
use crate::config::{Config, ModelKind, Stated};
use crate::engine::client::{EngineClient, EngineOp, EngineReply, SubmitError};
use crate::engine::control::{EngineControl, LaunchNumbers, NodeOp, NodeReply};
use crate::epoch::Epochs;
use crate::observation::log::StatsLogger;
use crate::observation::record::Recorder;
use crate::updates::observe::{Observer, span as observe_span};
use crate::updates::{Transition, Updater};

pub(crate) use self::prepare::{replica_id, stats_sink};
pub use self::replica::AdapterSelection;
pub(crate) use self::replica::{Adapter, EngineHandoff, Quiescence, Replica, StatusChanges};
pub(crate) use crate::updates::UpdateError;

/// A task an engine serves.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Task {
    Generate,
    VideoGeneration,
}

/// One deployment served over its engine processes.
pub struct Leader {
    served_model_name: std::sync::Mutex<Arc<str>>,
    model_kind: ModelKind,
    replicas: Arc<Replicas>,
    updates: Arc<Updater>,
    epochs: Arc<Epochs>,
    recorder: Recorder,
    /// Update number whose coexistence `MakeRoom` ask failed because a serving engine's KV cache
    /// could not yield enough room for two engines to coexist.
    room_shortage: std::sync::Mutex<Option<u64>>,
    _stats_logger: Option<StatsLogger>,
}

struct Candidate {
    replica: Arc<Replica>,
    scheduler: u32,
    slot: Slot,
}

fn least_loaded(candidates: &[Candidate]) -> Option<(usize, usize)> {
    let least = (0..candidates.len()).min_by_key(|&index| candidates[index].slot.running)?;
    Some((least, least))
}

fn target(candidates: &[Candidate], (prefill, decode): (usize, usize)) -> (Arc<Replica>, Target) {
    let next = |candidate: &Candidate| candidate.replica.next_target(Some(candidate.scheduler));
    let first = &candidates[prefill];
    let target = Target {
        first: next(first),
        decode: (decode != prefill).then(|| next(&candidates[decode])),
    };
    (Arc::clone(&first.replica), target)
}

impl Leader {
    /// All replicas currently in the deployment.
    pub(crate) fn replicas(&self) -> Vec<Arc<Replica>> {
        self.replicas.list()
    }

    /// Returns an `EngineClient` for any currently serving replica (falling back to any replica).
    pub(crate) fn any_client(&self) -> Option<Arc<EngineClient>> {
        self.replicas
            .serving_now()
            .into_iter()
            .find_map(|replica| replica.client())
            .or_else(|| {
                self.replicas()
                    .into_iter()
                    .find_map(|replica| replica.client())
            })
    }

    /// Waits for a currently serving replica and returns its live `EngineClient`.
    pub(crate) async fn wait_client(&self) -> Result<Arc<EngineClient>, SubmitError> {
        if let Some(client) = self.any_client().filter(|client| client.is_serving()) {
            return Ok(client);
        }
        let replica = self.replicas.wait_ready().await?;
        replica
            .client()
            .filter(|client| client.is_serving())
            .ok_or_else(|| SubmitError::Unavailable("serving replica has no engine client".to_owned()))
    }

    /// Snapshots all serving `(replica, scheduler)` slots for engine-hosted `Schedule::pick`
    /// routing.
    pub(crate) fn routing_slots(&self) -> Vec<proto::request::wire::ReplicaSlot> {
        self.replicas
            .serving_now()
            .into_iter()
            .flat_map(|replica| {
                replica
                    .scheduler_slots()
                    .into_iter()
                    .map(|(_, slot)| proto::request::wire::ReplicaSlot {
                        replica: slot.replica,
                        scheduler: slot.scheduler,
                        running: u32::try_from(slot.running).unwrap_or(u32::MAX),
                        free: slot.free,
                    })
            })
            .collect()
    }

    /// Current configuration snapshot of the serving deployment.
    pub(crate) fn serving_config(&self) -> Config {
        self.replicas()[0].config()
    }

    /// Lightweight snapshot of the serving deployment's [`crate::config::ServerConfig`].
    pub(crate) fn server_config(&self) -> crate::config::ServerConfig {
        self.replicas()[0].server_config()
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

    /// Watches the active update's `(number, phase)`.
    pub(crate) fn update_watch(&self) -> watch::Receiver<Option<(u64, Phase)>> {
        self.updates.watch()
    }

    /// Returns the phase of update `id` (in flight or recently ended).
    pub(crate) fn update_phase(&self, id: u64) -> Option<Phase> {
        self.updates.phase_of(id)
    }

    /// Returns the current or most recent update report.
    pub(crate) fn update_status(&self) -> Option<UpdateReport> {
        self.updates.status()
    }

    /// Whether an update is currently in flight.
    #[cfg(test)]
    pub(crate) fn update_in_flight(&self) -> bool {
        self.updates.in_flight().is_some()
    }

    /// Returns whether update `id` failed coexistence `MakeRoom` due to insufficient releasable
    /// KV room on a serving engine, clearing the marker once observed.
    pub(crate) fn take_room_shortage(&self, id: u64) -> bool {
        let mut held = service::lock(&self.room_shortage);
        if *held == Some(id) {
            *held = None;
            true
        } else {
            false
        }
    }

    /// Requests rollback of the in-flight update with `failure`.
    pub(crate) fn rollback_update(&self, failure: proto::admin::Failure) {
        self.updates.rollback(failure);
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

    /// Applies adopted configuration, pause/sleep state, and unavailable marks to replica 0.
    pub(crate) fn adopt_first(
        &self,
        options: Config,
        paused: bool,
        asleep: bool,
        sleep_paused: bool,
        unavailable: Vec<Unavailable>,
        start_standby: bool,
    ) {
        let first = Arc::clone(&self.replicas()[0]);
        first.set_config(options);
        first.adopt_pause(paused, asleep, sleep_paused);
        self.updates.adopt_unavailable(unavailable);
        if start_standby {
            first.start_standby();
        }
    }

    /// Adds a secondary replica adopted across an exec handoff and starts monitoring it.
    #[expect(
        clippy::too_many_arguments,
        reason = "each adopted replica's options, engine client, control, launch, observer, pause state and rollback marks"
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
        self.updates.adopt_unavailable(unavailable);
        if has_client {
            replica.monitor();
        }
        self.replicas.push(replica);
    }

    /// Routes a new request to the engine-chosen `(prefill, decode)` slot pair, falling back to
    /// the least-loaded serving scheduler when no explicit slot matches.
    async fn route_to(
        &self,
        prefill_slot: Option<(u32, u32)>,
        decode_slot: Option<(u32, u32)>,
    ) -> Result<(Arc<Replica>, Target), SubmitError> {
        let least = self.replicas.wait_ready().await?;
        let serving = self.replicas.serving_now();
        let candidates: Vec<Candidate> = serving
            .iter()
            .flat_map(|replica| {
                replica
                    .scheduler_slots()
                    .into_iter()
                    .map(|(scheduler, slot)| Candidate {
                        replica: Arc::clone(replica),
                        scheduler,
                        slot,
                    })
            })
            .collect();
        let find = |pair: (u32, u32)| {
            candidates
                .iter()
                .position(|c| c.slot.replica == pair.0 && c.slot.scheduler == pair.1)
        };
        let chosen = prefill_slot.and_then(find).map(|prefill| {
            let decode = decode_slot.and_then(find).unwrap_or(prefill);
            (prefill, decode)
        });
        Ok(match chosen.or_else(|| least_loaded(&candidates)) {
            Some(route) => target(&candidates, route),
            None => {
                let target = Target {
                    first: least.next_target(None),
                    decode: None,
                };
                (least, target)
            }
        })
    }

    /// Ends every replica's parked standby.
    pub(crate) async fn end_standbys(&self) {
        for replica in self.replicas() {
            replica.end_standby().await;
        }
    }

    /// Stops every replica and its workers.
    pub async fn shutdown(&self) -> anyhow::Result<()> {
        for replica in self.replicas() {
            replica.close_requests();
        }
        for replica in self.replicas() {
            replica.shutdown().await?;
        }
        Ok(())
    }

    /// Quiesces updates and replica recovery for an exec handoff.
    pub(crate) async fn quiesce(&self) -> Quiescence<'_> {
        self.replicas.quiesce().await
    }

    /// Captures each replica's engine state for an exec handoff.
    pub(crate) fn engine_handoff(&self) -> anyhow::Result<Vec<EngineHandoff>> {
        if let Some((number, phase)) = self.updates.in_flight() {
            anyhow::bail!(
                "update {number} is {}: the daemon's exec waits until the update ends",
                phase.name()
            );
        }
        self.replicas()
            .iter()
            .map(|replica| replica.engine_handoff())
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
        reason = "configuration, stated paths, daemon address, instance dir, updater, epochs, recorder and starting revision"
    )]
    pub(crate) async fn start(
        config: &Config,
        stated: &Stated,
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

        let engine_config = prepare_engine(config, stated)?;
        let hosts = epoch_hosts(&engine_config)?;
        info!(parallel = ?engine_config.parallel, "starting the engine process");

        let epoch = control.next_engine();
        let launches = epoch_launches(&engine_config, epoch, revision)?;
        let span = observe_span(&config.update_config);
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
            .context("failed to start the UniServe engine")?;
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

        let deployment = crate::epoch::Epoch::of(config.clone())?;
        leader.epochs.install(epoch, &deployment, &[]);
        if let Some((engine, interface)) = leader
            .replicas()
            .first()
            .and_then(|replica| replica.client())
            .and_then(|client| Some((client.engine()?, client.interface())))
        {
            let mut processes = leader.epochs.processes();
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
            leader.epochs.set_processes(processes);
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
        let engine = Self::new_optional(
            vec![client.map(Arc::new)],
            config,
            observer,
            recorder,
            updates,
            epochs,
        )?;
        let replica = Arc::clone(&engine.replicas()[0]);
        replica.set_control(control);
        replica.set_served(served);
        Ok(engine)
    }

    /// Serves over the independent engine clients in `clients`.
    pub(crate) fn new(
        clients: Vec<Arc<EngineClient>>,
        options: &Config,
        observer: Arc<Observer>,
        recorder: Recorder,
        updates: Arc<Updater>,
        epochs: Arc<Epochs>,
    ) -> anyhow::Result<Self> {
        Self::new_optional(
            clients.into_iter().map(Some).collect(),
            options,
            observer,
            recorder,
            updates,
            epochs,
        )
    }

    /// Serves over optional independent engine clients (supporting exec recovery of lost engines).
    pub(crate) fn new_optional(
        clients: Vec<Option<Arc<EngineClient>>>,
        options: &Config,
        observer: Arc<Observer>,
        recorder: Recorder,
        updates: Arc<Updater>,
        epochs: Arc<Epochs>,
    ) -> anyhow::Result<Self> {
        let served_model_name = crate::config::served_model_name(options).to_owned();
        let model_kind = detect_model_kind(options);
        let logging = &options.logging_config;
        let stats_logger = logging
            .log_stats
            .then(|| StatsLogger::start(recorder.log().clone(), logging.stats_interval));
        let replica_options = Config {
            served_model_name: Some(served_model_name.clone()),
            ..options.clone()
        };
        let replicas = Replicas::new_optional(
            clients,
            &replica_options,
            observer,
            recorder.clone(),
            &updates,
            Arc::clone(&epochs),
        );
        Ok(Self {
            served_model_name: std::sync::Mutex::new(Arc::from(served_model_name)),
            model_kind,
            replicas,
            updates,
            epochs,
            recorder,
            room_shortage: std::sync::Mutex::new(None),
            _stats_logger: stats_logger,
        })
    }

    /// The deployment's writer of the observation store (tests only).
    #[cfg(test)]
    pub(crate) fn recorder(&self) -> &Recorder {
        &self.recorder
    }

    /// The single model name the deployment serves.
    pub fn served_model_name(&self) -> Arc<str> {
        Arc::clone(&service::lock(&self.served_model_name))
    }

    /// Serves under `name` from the next request on.
    pub(crate) fn rename(&self, name: &str) {
        let former = std::mem::replace(&mut *service::lock(&self.served_model_name), name.into());
        info!(%former, name, "the deployment serves under its new name");
    }

    /// The tasks this deployment serves.
    pub fn supported_tasks(&self) -> Vec<Task> {
        match self.model_kind {
            ModelKind::Chat => vec![Task::Generate],
            ModelKind::Video => vec![Task::VideoGeneration],
        }
    }

    /// Whether any ready engine serves requests.
    pub fn is_healthy(&self) -> bool {
        self.replicas.any_serving()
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

        let trace = request.trace();
        let route = (trace != 0).then(|| enter(Stage::Route, trace));
        let (replica, target) = self.route_to(prefill_slot, decode_slot).await?;
        drop(route);
        let submit = (trace != 0).then(|| enter(Stage::Submit, trace));
        let (events, scheduler) = replica
            .submit(request, target.first.scheduler, target.decode)
            .await?;
        drop(submit);
        let served = scheduler.map_or(replica.ordinal() as u32, |scheduler| {
            replica_id(replica.ordinal(), scheduler)
        });
        Ok((events, (served, scheduler)))
    }

    /// Submits one engine request using default least-loaded routing.
    #[cfg(test)]
    pub(crate) async fn submit(
        &self,
        request: Request,
    ) -> Result<(RequestEvents, (u32, Option<u32>)), SubmitError> {
        self.submit_routed(request, None, None).await
    }

    /// Takes over an in-flight engine request stream adopted across a daemon `exec` on `replica`.
    pub(crate) fn take_over(
        &self,
        replica: usize,
        engine_request: proto::request::RequestId,
        consumed: u64,
        record: Option<Request>,
    ) -> Result<RequestEvents, SubmitError> {
        let replicas = self.replicas();
        let target = replicas
            .get(replica)
            .or_else(|| replicas.first())
            .ok_or_else(|| SubmitError::Unavailable("no replica available for takeover".to_owned()))?;
        target.take_over(engine_request, consumed, record)
    }

    /// The spans every process of the deployment keeps in its rings within `span_window`.
    pub(crate) async fn spans(&self) -> Vec<crate::observation::Event> {
        use crate::observation::spans::{Place, event, since};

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
                    let place = Place {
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
                    let place = Place {
                        host: Some(host),
                        ..Place::default()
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

/// The spans of a serving deployment.
pub(crate) struct DeploymentSpans(pub(crate) std::sync::Weak<Leader>);

impl crate::observation::spans::Source for DeploymentSpans {
    fn read(&self) -> futures::future::BoxFuture<'static, Vec<crate::observation::Event>> {
        let leader = self.0.upgrade();
        Box::pin(async move {
            match leader {
                Some(leader) => leader.spans().await,
                None => Vec::new(),
            }
        })
    }
}
