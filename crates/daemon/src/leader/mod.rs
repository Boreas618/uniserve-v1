//! The leader's served model: one model's input processing, its engine
//! process, and the output processing of every request.
//!
//! A [`Leader`] owns the model's [`Processor`] and the client of the
//! engine process that schedules its requests ([`EngineClient`]), as vLLM's
//! `AsyncLLM` owns its input and output processors over its engine core
//! client and SGLang's tokenizer manager drives its schedulers. Every
//! request takes one path:
//!
//! 1. its images are fetched on the async runtime and its prompt rendered and
//!    tokenized on the blocking pool ([`Processor`]);
//! 2. [`Leader::submit`] hands the tokenized request through the migrator
//!    to the engine process, which routes it to one of its schedulers and
//!    returns its events ([`RequestEvents`]), across the engines that serve
//!    it when it migrates;
//! 3. the events are assembled into public [`RequestOutput`] events: a
//!    token request's by the body that writes its response
//!    (`http::handlers::Handled`, through the `OutputProcessor`
//!    [`Leader::generate`] built), a media request's by
//!    [`output::media_output`] wrapped in `RequestStats`; either records the
//!    request's metrics once.
//!
//! Dropping a request's `RequestEvents` cancels the request in the engine
//! that serves it; that is the only cancellation path.
//!
//! [`RequestOutput`]: crate::api::output::RequestOutput
//! [`output::media_output`]: crate::api::output::media_output

pub mod experts;
pub mod migration;
pub(crate) mod prepare;
pub(crate) mod replica;
pub(crate) mod schedule;
pub mod standby;
#[cfg(test)]
mod tests;
pub(crate) mod updates;

use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::Instant;

use anyhow::Context as _;
use proto::admin::{NodeUsage, Phase, Unavailable, UpdateReport};
use proto::request::{Request, wire};
use tokio::sync::watch;
use tracing::{info, warn};

use self::migration::{RequestEvents, Target};
use self::prepare::{
    epoch_hosts, epoch_launches, prepare as prepare_model, processor_of, processors,
};
use self::replica::Replicas;
use self::schedule::Slot;
use crate::api::input::media::MediaConnector;
use crate::api::input::video::ProcessedVideo;
use crate::api::input::{AdapterSelection, ModelFiles, Processor, ServeError, TokenizeError};
use crate::api::output::RequestOutputStream;
use crate::api::processing::Processors;
use crate::api::protocol::VideoGenerationRequest;
use crate::config::{Config, Stated};
use crate::engine::client::{EngineClient, EngineOp, EngineReply, SubmitError};
use crate::engine::control::{EngineControl, LaunchNumbers, NodeOp, NodeReply};
use crate::epoch::Epochs;
use crate::observation::log::StatsLogger;
use crate::observation::record::{self, Recorder};
use crate::updates::observe::{Observer, span as observe_span};
use crate::updates::{Transition, Updater};

pub(crate) use self::prepare::{replica_id, stats_sink};
pub(crate) use self::replica::{Adapter, EngineHandoff, Quiescence, Replica, StatusChanges};
pub(crate) use crate::updates::UpdateError;

/// A task an engine serves, which selects the API routes the server
/// registers, as vLLM's `supported_tasks` selects its routers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Task {
    /// Chat completions (`/v1/chat/completions`): every model that renders
    /// a chat prompt.
    Generate,
    /// Video generation (`/v1/videos`, `/v1/capabilities`).
    VideoGeneration,
}

/// One model served over its engine process.
///
/// Construction spawns Tokio tasks, so every constructor must be called
/// within a Tokio runtime.
pub struct Leader {
    /// The single model name the API serves, which a change of `served_model_name` renames from
    /// the next request on.
    served_model_name: std::sync::Mutex<Arc<str>>,
    /// Independent replica epochs behind the public request entry point.
    replicas: Arc<Replicas>,
    images: MediaConnector,
    /// The updater: the update in flight and the engine processes it commands.
    updates: Arc<Updater>,
    /// Shared epoch table, read for serving records and status sampling.
    epochs: Arc<Epochs>,
    /// Whether every request logs a summary line when it ends.
    log_requests: bool,
    /// The deployment's writer of the observation store.
    recorder: Recorder,
    /// Periodic throughput logging, stopped with the engine.
    _stats_logger: Option<StatsLogger>,
}

/// One scheduler of a serving replica, as a route chooses among them.
struct Candidate {
    replica: Arc<Replica>,
    scheduler: u32,
    slot: Slot,
}

/// The deployment's own rule where its schedule decides nothing: the scheduler with the fewest
/// requests in flight, the first of the equally loaded.
fn least_loaded(candidates: &[Candidate]) -> Option<(usize, usize)> {
    let least = (0..candidates.len()).min_by_key(|&index| candidates[index].slot.running)?;
    Some((least, least))
}

/// The target `route`, indices into `candidates`, names, with the replica that takes the request
/// first.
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

    /// Current configuration snapshot of the serving deployment.
    pub(crate) fn serving_config(&self) -> Config {
        self.replicas()[0].config()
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
        client: EngineClient,
        control: Arc<EngineControl>,
        served: proto::config::EngineArgs,
        observer: Arc<Observer>,
        paused: bool,
        asleep: bool,
        sleep_paused: bool,
        unavailable: Vec<Unavailable>,
    ) {
        let replica = self.replicas.create_replica(
            options,
            Arc::new(client),
            observer,
            self.recorder.clone(),
            ordinal,
        );
        replica.set_control(control);
        replica.set_served(served);
        replica.adopt_pause(paused, asleep, sleep_paused);
        self.updates.adopt_unavailable(unavailable);
        replica.monitor();
        self.replicas.push(replica);
    }

    /// Where a new request goes ([`Target`]).
    async fn route(&self, request: &Request) -> Result<(Arc<Replica>, Target), SubmitError> {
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

        let route = match request {
            Request::Generation(generation) if !candidates.is_empty() => {
                let first = &candidates[0].replica;
                let config = first.config();
                let package = first.served().map_or_else(
                    || config.package.clone(),
                    |args| args.engine_config.package.clone(),
                );
                let slots: Vec<Slot> = candidates.iter().map(|candidate| candidate.slot).collect();
                self.replicas
                    .route_scheduled(&config, package.as_ref(), &slots, generation)
                    .await
            }
            _ => None,
        };
        Ok(match route.or_else(|| least_loaded(&candidates)) {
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

    /// Whether every replica holds new requests (`paused`, or an engine that sleeps).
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

    /// Loads the configured model and starts the engine process that serves it.
    #[expect(
        clippy::too_many_arguments,
        reason = "the configuration, stated paths, daemon address, instance directory, updater, epoch table, recorder and starting revision"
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

        let hosts = epoch_hosts(&crate::config::engine_config(config)?)?;
        let active_processors = processors(config).await?;
        let (model, engine_config) = prepare_model(&active_processors, config, stated).await?;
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
        let leader = Self::finish(
            config,
            model,
            active_processors,
            Arc::clone(&control),
            client,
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

    /// The leader of `model` over the engine `client` serves.
    #[expect(
        clippy::too_many_arguments,
        reason = "the options, prepared model, processors, engine control, client, served arguments, observer, updater, epoch table and recorder"
    )]
    pub(crate) fn finish(
        config: &Config,
        model: ModelFiles,
        processors: Arc<Processors>,
        control: Arc<EngineControl>,
        client: EngineClient,
        served: proto::config::EngineArgs,
        observer: Arc<Observer>,
        updates: Arc<Updater>,
        epochs: Arc<Epochs>,
        recorder: Recorder,
    ) -> anyhow::Result<Self> {
        let processor = processor_of(config, model, &client.capabilities(), &served)?;
        let engine = Self::new(
            vec![Arc::new(client)],
            processor,
            processors,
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

    /// Serves `processor`'s model over the independent replicas in `clients`.
    #[expect(
        clippy::too_many_arguments,
        reason = "the replica clients, processor, processors registry, configuration, observer, recorder, updater and epoch table"
    )]
    pub(crate) fn new(
        clients: Vec<Arc<EngineClient>>,
        processor: Processor,
        processors: Arc<Processors>,
        options: &Config,
        observer: Arc<Observer>,
        recorder: Recorder,
        updates: Arc<Updater>,
        epochs: Arc<Epochs>,
    ) -> anyhow::Result<Self> {
        let served_model_name = crate::config::served_model_name(options).to_owned();
        let images = MediaConnector::new(&options.image_fetch_config)
            .context("failed to initialize the image URL fetcher")?;
        let logging = &options.logging_config;
        let stats_logger = logging
            .log_stats
            .then(|| StatsLogger::start(recorder.log().clone(), logging.stats_interval));
        let replica_options = Config {
            served_model_name: Some(served_model_name.clone()),
            ..options.clone()
        };
        let replicas = Replicas::new(
            clients,
            processor,
            processors,
            &replica_options,
            observer,
            recorder.clone(),
            &updates,
            Arc::clone(&epochs),
        );
        Ok(Self {
            served_model_name: std::sync::Mutex::new(Arc::from(served_model_name)),
            replicas,
            images,
            updates,
            epochs,
            log_requests: logging.log_requests,
            recorder,
            _stats_logger: stats_logger,
        })
    }

    /// The request processor of the model files the serving epoch runs.
    pub fn processor(&self) -> Arc<Processor> {
        self.replicas.processor()
    }

    /// The processor registry covering the serving epoch's handlers and families.
    pub(crate) fn processors(&self) -> Arc<Processors> {
        self.replicas.processors()
    }

    /// Replaces the active request processor and processors registry (used in tests).
    #[cfg(test)]
    pub(crate) fn process_with(
        &self,
        processor: Arc<Processor>,
        processors: Arc<Processors>,
    ) -> (Arc<Processor>, Arc<Processors>) {
        self.replicas.process_with(processor, processors)
    }

    /// Processes new requests with the processors `config`'s module registers from now on.
    pub(crate) async fn reprocess(&self, config: &Config, stated: &Stated) -> anyhow::Result<()> {
        let next_processors = processors(config).await?;
        if next_processors.identity() == self.processors().identity() {
            return Ok(());
        }
        let (model, _) = prepare_model(&next_processors, config, stated).await?;
        let replica = Arc::clone(
            self.replicas()
                .first()
                .context("the deployment has no replica")?,
        );
        let served = replica
            .served()
            .context("no engine serves the deployment")?;
        let client = replica
            .client()
            .context("no engine serves the deployment")?;
        let processor = processor_of(config, model, &client.capabilities(), &served)?;
        self.replicas
            .process_with(Arc::new(processor), Arc::clone(&next_processors));
        info!(
            processors = next_processors.identity(),
            "new requests are processed with the deployment's processors"
        );
        Ok(())
    }

    /// The deployment's writer of the observation store (tests only).
    #[cfg(test)]
    pub(crate) fn recorder(&self) -> &Recorder {
        &self.recorder
    }

    /// The single model name the API serves.
    pub fn served_model_name(&self) -> Arc<str> {
        Arc::clone(&service::lock(&self.served_model_name))
    }

    /// Serves the API under `name` from the next request on.
    pub(crate) fn rename(&self, name: &str) {
        let former = std::mem::replace(&mut *service::lock(&self.served_model_name), name.into());
        info!(%former, name, "the deployment serves under its new name");
    }

    /// The tasks this engine serves: what the served family declares it serves.
    pub fn supported_tasks(&self) -> Vec<Task> {
        match self.processor().config().family.serving {
            scheduling::processing::Serving::Chat { .. } => vec![Task::Generate],
            scheduling::processing::Serving::Video(_) => vec![Task::VideoGeneration],
        }
    }

    /// Whether the engine can accept requests: whether a ready engine serves them.
    pub fn is_healthy(&self) -> bool {
        self.replicas.any_serving()
    }

    /// Lowers one chat request through the deployment's `Processor`, submits it, and returns
    /// the request's engine events and output processor.
    pub(crate) async fn generate(
        &self,
        request_id: String,
        request: crate::api::protocol::ChatCompletionRequest,
        adapter: Option<AdapterSelection>,
        trace: u64,
        started: Instant,
    ) -> Result<
        (
            Box<dyn crate::api::events::Events>,
            crate::api::output::OutputProcessor,
        ),
        crate::api::openai::ApiError,
    > {
        let session = request.prompt_cache_key.clone();
        let processor = self.processor();
        let image_urls = if processor.supports_image_input() {
            crate::api::protocol::image_urls(&request)
        } else {
            Vec::new()
        };
        let fetching = !image_urls.is_empty();
        let fetch = fetching.then(|| service::span::enter(service::span::Stage::Fetch, trace));
        let images = self
            .images
            .fetch_images(image_urls)
            .await
            .map_err(|error| ServeError::ImageInput {
                request_id: request_id.clone(),
                index: error.index,
                source: error.source,
            })?;
        drop(fetch);
        let (request, lowering, parser) = preprocess(&request_id, {
            let request_id = request_id.clone();
            let processor = Arc::clone(&processor);
            move || processor.process(&request_id, &request, adapter.as_ref(), images, trace)
        })
        .await?;

        let compile_us = elapsed_us(started);
        let (events, served_at) = self
            .submit(request.into())
            .await
            .map_err(ServeError::from)?;
        let log = self.log_requests.then_some(request_id);
        let stats = record::Request::new(self.recorder.clone(), served_at, started, log)
            .session(session)
            .traced(trace);
        let output = crate::api::output::OutputProcessor::new(
            processor.tokenizer(),
            lowering,
            parser,
            compile_us,
            Box::new(stats),
        )?
        .traced(trace);

        Ok((Box::new(events), output))
    }

    /// The statistics recorder of a request this process takes over.
    pub(crate) fn stat_logger(
        &self,
        request_id: &str,
        replica: u32,
        started: Instant,
    ) -> record::Request {
        let log = self.log_requests.then(|| request_id.to_owned());
        record::Request::new(self.recorder.clone(), (replica, None), started, log)
    }

    /// Takes one request's engine event stream over from the process that consumed it.
    pub(crate) fn take_over_request(
        &self,
        engine_replica: u32,
        engine_request_id: &str,
        consumed: u64,
        acknowledgement: Option<&proto::handoff::Acknowledgement>,
        record: &[u8],
    ) -> anyhow::Result<RequestEvents> {
        let replica = self
            .replicas()
            .get(engine_replica as usize)
            .cloned()
            .with_context(|| format!("the response's handoff names replica {engine_replica}"))?;
        let id = proto::request::RequestId(
            engine_request_id
                .parse()
                .context("the engine identity of the response's handoff")?,
        );
        let record = (!record.is_empty())
            .then(|| {
                let message: wire::Request = prost::Message::decode(record)
                    .context("the record of the response's handoff")?;
                Request::from_wire(message).context("the record of the response's handoff")
            })
            .transpose()?;
        replica.take_over(id, consumed, acknowledgement, record)
    }

    /// Fetches, probes and prepares a video request's media, presents its prompt, and streams
    /// its output.
    pub async fn generate_video(
        &self,
        request_id: String,
        request: VideoGenerationRequest,
        trace: u64,
    ) -> Result<(ProcessedVideo, RequestOutputStream), ServeError> {
        let started = Instant::now();
        let processor = self.processor();
        let (request, processed) = processor
            .process_video(&request_id, &request, trace)
            .await?;
        let prompt_tokens = request.prompt_token_ids.len();
        let (events, served_at) = self.submit(Request::Diffusion(Box::new(request))).await?;
        let output = crate::api::output::media_output(
            request_id.clone(),
            started,
            elapsed_us(started),
            prompt_tokens,
            Box::new(events),
        );
        Ok((
            processed,
            self.stats(request_id, started, served_at, output, trace),
        ))
    }

    /// Records `output`'s request metrics under where it is served.
    fn stats(
        &self,
        request_id: String,
        started: Instant,
        served_at: (u32, Option<u32>),
        output: RequestOutputStream,
        trace: u64,
    ) -> RequestOutputStream {
        let log = self.log_requests.then_some(request_id);
        let request =
            record::Request::new(self.recorder.clone(), served_at, started, log).traced(trace);
        record::output(output, request)
    }

    /// Submits one tokenized request to the engine.
    pub(crate) async fn submit(
        &self,
        request: Request,
    ) -> Result<(RequestEvents, (u32, Option<u32>)), SubmitError> {
        use service::span::{Stage, enter};

        let trace = request.trace();
        let route = (trace != 0).then(|| enter(Stage::Route, trace));
        let (replica, target) = self.route(&request).await?;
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

    /// Every scheduler of the replicas that serve, ordered by deployment scheduler id.
    pub(crate) fn schedulers(&self) -> Vec<(Arc<Replica>, u32)> {
        let mut schedulers = Vec::new();
        for replica in self.replicas() {
            let Some(client) = replica.client().filter(|_| replica.is_serving()) else {
                continue;
            };
            for scheduler in 0..client.capabilities().schedulers.max(1) {
                schedulers.push((Arc::clone(&replica), scheduler));
            }
        }
        schedulers.sort_by_key(|(replica, scheduler)| replica_id(replica.ordinal(), *scheduler));
        schedulers
    }

    /// Submits `request` routed directly to `prefill` and `decode` schedulers.
    pub(crate) async fn submit_routed(
        &self,
        request: Request,
        prefill: u32,
        decode: u32,
    ) -> Result<RequestEvents, SubmitError> {
        let serving = self.schedulers();
        let found = |number: u32| {
            serving
                .iter()
                .find(|(replica, scheduler)| replica_id(replica.ordinal(), *scheduler) == number)
        };
        let (Some((at, at_scheduler)), Some((to, to_scheduler))) = (found(prefill), found(decode))
        else {
            return Err(SubmitError::Unavailable(format!(
                "no serving replica is scheduler {prefill} or {decode}"
            )));
        };
        let handoff = (prefill != decode).then(|| to.next_target(Some(*to_scheduler)));
        let (events, _) = at.submit(request, Some(*at_scheduler), handoff).await?;
        Ok(events)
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

/// The spans of a serving deployment, which its leader reads for the observation store's
/// queries (`crate::observation::spans::Source`); none once the leader is gone.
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

/// Runs synchronous preprocessing (chat rendering, tokenization) on the blocking pool.
async fn preprocess<T: Send + 'static>(
    request_id: &str,
    work: impl FnOnce() -> Result<T, ServeError> + Send + 'static,
) -> Result<T, ServeError> {
    tokio::task::spawn_blocking(work)
        .await
        .unwrap_or_else(|error| {
            Err(ServeError::Tokenize {
                request_id: request_id.to_owned(),
                source: TokenizeError::Task(error),
            })
        })
}

/// Microseconds elapsed since `started`.
fn elapsed_us(started: Instant) -> u64 {
    started.elapsed().as_micros() as u64
}
