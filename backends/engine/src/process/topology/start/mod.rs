//! The started epoch of a main process, [`Engine`], and how it is built and ended.
//!
//! An engine has two sides. The schedulers' side is one [`Scheduler`] per data-parallel rank on
//! a thread of its own, each over its end of a queue pair of the epoch's session with the buffer
//! pool and an executor of its worker groups.
//! [`Engine::new`] builds it over a session and one executor per scheduler, which is where the
//! binary and a test of the control thread part: the binary's executors are the ranks', a test's
//! are fakes, and everything above them is the same. The ranks' side is what the rank start
//! adds: the node's workers, the weight binding over the ranks' storages, the head of the session
//! and the links to the epoch's other main processes.
//!
//! [`start`] is the binary's construction (the architecture documentation,
//! the architecture documentation), in this order:
//!
//! 1. the ranks load to the division of their GPUs' quotas, measuring their processes before any
//!    warm-up, and resolve the kernels their profile runs name into the generation they serve;
//! 2. the head opens the session stating each region's units with no segment;
//! 3. every rank maps the segments the response states and creates the segments of its KV region
//!    its GPU's quota holds free now, beside its process measured before the warm-up, and its
//!    generation takes the kernels its cache and recurrent state launch over the region's
//!    numbering;
//! 4. the workers are spawned and warm over the fewest segments of each KV region, their growth
//!    lying in quota the cache has not taken, and the head grants the created segments;
//! 5. what fills each share last is settled from the warm processes, measured, never estimated:
//!    every graph is instantiated first, and no segment is given back after it; each media group
//!    keeps the request slots whose storages fit beside its ranks' warm processes and gives the
//!    rest back, every rank reserves its warm process in its GPU's quota, and each region then
//!    creates what its quota holds, which the head grants; a stated arena
//!    (`kv_cache_config.arena_bytes`) is refused by name when it does not fit beside the warm
//!    processes. An epoch update's target settles so beside the serving epoch, in the memory the
//!    update lent the quota, before it reports `Parked`, so its promotion admits at once
//!    (`crate::process::epoch::settle_warm`);
//! 6. the schedulers are built over the workers, sizing no region: each region keeps the units
//!    the buffer pool holds for it until the engine is promoted
//!    ([`crate::process::epoch::promote`]), when its scheduler grows the KV regions into the
//!    granted segments, resizes the regions of a media group to the slots it kept, and resizes the
//!    regions a target of the same layout shares with the serving epoch to the target's sizes.
//!
//! A standby of the serving engine maps its epoch's regions and reserves its process when it is
//! promoted, as the process it replaces held them until then: it commits nothing at its start. A
//! start is not an update: the generation it serves is
//! [`FIRST_GENERATION`], with nothing kept beside it.
//!
//! An epoch whose worker groups have ranks on several hosts runs one main process per host. The
//! scheduler node's opens the session at its host's Storage Server and relays it to every peer,
//! whose ranks open over it while its own do; once every rank is warm, it grants the segments
//! every rank of a region created, places each peer rank's units at its buffer pool
//! (`PlaceRemote`), and schedules every group within what all of its ranks state. A peer opens the
//! session's host regions at its own host's Storage Server, where its ranks take their parts, and
//! serves the scheduler node's jobs and operations from then on.
//!
//! [`Engine::close`] ends the epoch in the order its parts depend on one another: the schedulers,
//! then the workers, the peer links, the session, and the devices' contexts.

mod peer;
mod planes;
pub(crate) use planes::{
    EpochTransition, ExecutionPlane, Observability, PeerLinks, SchedulerPlane, SchedulerThread,
};

use peer::{
    Links, held_groups, instrument, meet, start_peer, warm_up, warmup_profile, weight_binding,
};
use std::num::NonZeroU64;
use std::path::Path;
use std::sync::atomic::AtomicBool;
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;

use crate::batch::{Capacity, Generations, Numerics};
use crate::executor::messages::MainProcessResponse;
use crate::executor::peers::{Liveness, PendingResponse, Remote};
use crate::profiling::counters::Counters;
use anyhow::{Context as _, Result, bail};
use arc_swap::ArcSwap;
use crossbeam_channel::Sender;
use hlse_core::updater::FIRST_GENERATION;
use platform::DeviceId;
use proto::config::{DeviceKind, EngineArgs, SchedulerConfig, Tuning, WorkerGroupConfig};
use proto::request::{GenerationFeatures, GenerationLimits};
use storage::QueuePair;
use storage::runtime::{GroupId, Open, Opened, Segments};

use super::binding::{Target as LoadTarget, WeightBinding};
use super::ranks::{
    Backing, ModelRunner, Place, Placing, beside, bind, capacities, group_numbers, layout,
    load_ranks_with_hook, open_ranks_with, served, spawn_workers, standby,
};
use super::shapes::{lowered, step_budget};
use crate::executor::{Executor, Route, WorkerExecutor};
use crate::process::updates::epoch;
use crate::scheduler::ceilings;
use crate::scheduler::{Message, Output, Scheduler};
use crate::storage::client::{StorageClient, StorageLaunch};
use platform::Background;

/// The started epoch: its schedulers and the ranks they drive (module documentation).
pub struct Engine {
    /// Scheduler threads, generation bounds, live tuning snapshot, and serving numerics.
    pub(crate) schedulers: SchedulerPlane,
    /// Local GPU workers, worker-group route, weight binding, and Storage Server session.
    pub(crate) execution: ExecutionPlane,
    /// Multi-host cluster peer links, peer module staging, sanitizer member, and liveness.
    pub(crate) peers: PeerLinks,
    /// Epoch-update transition state (region sharing, predecessor relist, transfers, early
    /// sanitizer).
    pub(crate) transition: EpochTransition,
    /// Epoch-owned probes, range markers, CUPTI counters/kernel records, and NVTX range switch.
    pub(crate) observability: Observability,
}

/// Overlapped epoch-update sanitizer thread spawned once all local ranks have published target
/// weights (`store.finish()`) and joined right before `epoch::settle_warm`.
///
/// Dropping before [`Self::join`] closes the sanitizer handle and joins the background thread so
/// an early startup failure never leaks a sanitizer process or GPU context.
struct EarlySanitizer {
    sanitizer: Arc<crate::process::sanitizer::Sanitizer>,
    predecessor: u64,
    began: std::time::Instant,
    handle: Option<JoinHandle<Result<crate::process::sanitizer::Succession>>>,
}

impl EarlySanitizer {
    fn spawn(launch: EngineArgs, storage: StorageLaunch, predecessor: u64) -> Result<Self> {
        let golden = launch.engine_config.graph_options();
        let sanitizer = crate::process::sanitizer::Sanitizer::for_start(
            launch,
            storage,
            golden,
            None,
            hlse_core::sanitizer::StartKind::EpochTarget {
                early_eligible: true,
                comparison_required: true,
            },
        );
        sanitizer.weights_published();
        sanitizer.begin_early()?;
        let worker = Arc::clone(&sanitizer);
        let slot_ctx = crate::process::control::host::EpochContext::current();
        let handle = std::thread::Builder::new()
            .name("sanitizer-early-succeed".to_owned())
            .spawn(move || {
                let _ctx = slot_ctx.enter();
                worker.succeed_early(predecessor)
            })
            .context("spawning overlapped epoch-update sanitizer thread")?;
        Ok(Self {
            sanitizer,
            predecessor,
            began: std::time::Instant::now(),
            handle: Some(handle),
        })
    }

    fn join(
        mut self,
    ) -> Result<(
        Arc<crate::process::sanitizer::Sanitizer>,
        Result<crate::process::sanitizer::Succession>,
    )> {
        let wait_began = std::time::Instant::now();
        let outcome = match self.handle.take() {
            Some(handle) => handle
                .join()
                .map_err(|_| anyhow::anyhow!("overlapped epoch-update sanitizer panicked"))?,
            None => bail!("overlapped epoch-update sanitizer was already joined"),
        };
        tracing::info!(
            predecessor = self.predecessor,
            overlapped_total_ms = self.began.elapsed().as_millis() as u64,
            serial_wait_ms = wait_began.elapsed().as_millis() as u64,
            ok = outcome.is_ok(),
            "overlapped epoch-update sanitizer completed before settle_warm"
        );
        Ok((Arc::clone(&self.sanitizer), outcome))
    }
}

impl Drop for EarlySanitizer {
    fn drop(&mut self) {
        if let Some(handle) = self.handle.take() {
            self.sanitizer.close();
            let _ = handle.join();
        }
    }
}

impl Engine {
    /// What the engine holds its steps and its requests to under the serving generation's
    /// graphs ([`super::shapes::Bounds`]).
    pub(crate) fn bounds(&self) -> super::shapes::Bounds {
        self.schedulers.bounds.clone()
    }

    /// Holds the engine's steps and requests to `bounds` from here on: what its schedulers took
    /// with a generation's switch or rollback.
    pub(crate) fn set_bounds(&mut self, bounds: super::shapes::Bounds) {
        self.schedulers.bounds = bounds;
    }

    /// Each scheduler's inbox, in the order of the session's schedulers: what a job sends its
    /// messages to.
    pub(crate) fn inboxes(&self) -> Vec<Sender<Message>> {
        self.schedulers.inboxes()
    }

    /// The schedulers of the session `open` stated and `opened` responded, one per entry of
    /// `open.schedulers` in that order, each on its thread over its end of its queue pair in
    /// `pairs` and the executor `executor_of(index, groups, inbox)` gives it: the executor of
    /// its worker groups `groups`, which sends to its channel `inbox`. `capacities` is what each worker group of the session serves, by its number;
    /// the first generation is its modules, its built-in packages' module and its deployment's
    /// module, whose schedule every scheduler serves over the built-in one (none for the built-in
    /// schedule alone), with the numerics its kernels compute with, which every scheduler binds
    /// its keys to; and `model` the checkpoint whose model the
    /// executors compute, which a text deployment's schedulers ask what each request computes next
    /// (none for executors that compute no model); `session` what ends the session.
    ///
    /// The generation batches are assembled for is [`FIRST_GENERATION`]. The ranks' side is empty: no worker, a weight binding of no
    /// rank, no head, kernel package or peer link.
    ///
    /// # Errors
    ///
    /// A layout whose schedulers, groups or queue pairs do not match, an executor that cannot be
    /// built, a module whose `main` fails, a scheduler the startup checks refuse, or a thread that
    /// cannot start.
    #[expect(
        clippy::too_many_arguments,
        reason = "the schedulers' side comes from five owners: the launch, the session with its \
                  queue pairs, the groups' capacities, the deployment's module and the executors"
    )]
    pub fn new(
        launch: &EngineArgs,
        open: &Open,
        opened: &Opened,
        pairs: Vec<QueuePair>,
        capacities: Vec<(GroupId, Capacity)>,
        ((builtins, module, numerics), model): (
            (registry::Module, Option<registry::Module>, Numerics),
            Option<Arc<weights::Checkpoint>>,
        ),
        executor_of: impl FnMut(usize, &[GroupId], Sender<Message>) -> Result<Box<dyn Executor>>,
        session: Box<dyn FnOnce() -> Result<()> + Send>,
    ) -> Result<Self> {
        Self::new_with_observability(
            launch,
            open,
            opened,
            pairs,
            capacities,
            ((builtins, module, numerics), model),
            executor_of,
            session,
            (
                Arc::new(crate::stats::Store::new()),
                Arc::new(registry::Unreachable),
                None,
            ),
        )
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "adds epoch-owned observability handles alongside Engine::new's five owners"
    )]
    pub(crate) fn new_with_observability(
        launch: &EngineArgs,
        open: &Open,
        opened: &Opened,
        pairs: Vec<QueuePair>,
        capacities: Vec<(GroupId, Capacity)>,
        ((builtins, module, numerics), model): (
            (registry::Module, Option<registry::Module>, Numerics),
            Option<Arc<weights::Checkpoint>>,
        ),
        mut executor_of: impl FnMut(usize, &[GroupId], Sender<Message>) -> Result<Box<dyn Executor>>,
        session: Box<dyn FnOnce() -> Result<()> + Send>,
        (store, egress, probing): (
            Arc<crate::stats::Store>,
            Arc<dyn registry::Egress>,
            Option<Arc<crate::probes::Probing>>,
        ),
    ) -> Result<Self> {
        let config = &launch.engine_config;
        if pairs.len() != open.schedulers.len() {
            bail!(
                "a session of {} schedulers was responded to with {} queue pairs",
                open.schedulers.len(),
                pairs.len()
            );
        }
        let (numbers, _) = group_numbers(
            &config.parallel.worker_groups,
            config.parallel.data_parallel_size.get(),
        )?;

        // The workers compute `max_logprobs` candidates at every position: what a request may ask
        // for. The model's facts state no feature before its workers do: the engine serves the
        // features its schedulers' groups serve, which each scheduler resolves for its own. Every
        // numeric limit is the lower of the launch's and what the groups were sized for.
        let ceilings = ceilings(capacities.iter().map(|(_, capacity)| capacity));
        let mut limits = lowered(
            GenerationLimits {
                max_logprobs: config.max_logprobs,
                ..config.model.generation_limits.clone()
            },
            &capacities,
            &ceilings,
        );
        let served = Arc::new(Generations::new(FIRST_GENERATION, FIRST_GENERATION));
        // The schedulers' first step values are the launch's, of the revision it states.
        let tuning = Arc::new(ArcSwap::from_pointee(Tuning::of(config, launch.revision)));

        // The schedulers' limits as the deployment states them, which each scheduler lowers to
        // what its groups' workers serve (`Capacity::buckets`).
        let scheduling = SchedulerConfig::of(
            config,
            config.scheduler.max_batch.get(),
            step_budget(config, &ceilings),
        );

        let mut schedulers = Vec::with_capacity(open.schedulers.len());
        let mut live_pages: Vec<Arc<service::AtomicPage>> =
            Vec::with_capacity(open.schedulers.len());
        let mut all_live_pages = true;
        // Each scheduler hashes waiting prompts on the CPUs the process's dedicated threads (its
        // host work pool, its ranks' workers and its schedulers) leave (`chains::threads`).
        let hashing = crate::scheduler::chains::threads(
            std::thread::available_parallelism()
                .context("reading the CPUs the process may run on for its schedulers' hashing")?
                .get(),
            super::ranks::host_threads(config.worker.host_threads)?.get(),
            super::ranks::members(launch)?.len(),
            open.schedulers.len(),
        );
        let mut features = GenerationFeatures::empty();
        let mut max_running_requests = scheduling.max_running_requests;
        let lazy_vocab = model
            .as_ref()
            .filter(|checkpoint| checkpoint.root().join("tokenizer.json").is_file())
            .map(|checkpoint| {
                let mut eos_token_ids: Vec<u32> = capacities
                    .iter()
                    .flat_map(|(_, cap)| cap.eos_token_ids.iter().copied())
                    .collect();
                eos_token_ids.sort_unstable();
                eos_token_ids.dedup();
                (
                    checkpoint.root().to_path_buf(),
                    eos_token_ids,
                    Arc::new(std::sync::OnceLock::new()),
                )
            });
        for (index, (listed, pair)) in open.schedulers.iter().zip(pairs).enumerate() {
            // The scheduler's groups, each with its configuration and what its ranks serve.
            let mut groups: Vec<(WorkerGroupConfig, Capacity)> = Vec::with_capacity(listed.len());
            for id in listed {
                let group = numbers
                    .iter()
                    .position(|number| number == id)
                    .map(|position| config.parallel.worker_groups[position].clone())
                    .with_context(|| format!("the deployment numbers no group {}", id.0))?;
                let capacity = capacities
                    .iter()
                    .find(|(group, _)| group == id)
                    .map(|(_, capacity)| capacity.clone())
                    .with_context(|| format!("worker group {} states no capacity", id.0))?;
                groups.push((group, capacity));
            }

            let (inbox, mailbox) = crossbeam_channel::unbounded();
            let (output, outputs) = crossbeam_channel::unbounded();
            let executor = executor_of(index, listed, inbox.clone())?;

            let mut scheduler = Scheduler::new_with_observability(
                scheduling.clone(),
                limits.clone(),
                open,
                opened,
                index,
                pair,
                groups,
                (builtins.clone(), module.clone(), numerics),
                executor,
                output,
                Arc::clone(&served),
                Arc::clone(&tuning),
                (Arc::clone(&store), Arc::clone(&egress), probing.clone()),
            )
            .with_context(|| format!("starting scheduler {index}"))?;
            // Scheduler `index` of replica `launch.replica` has global scheduler ordinal
            // `launch.scheduler_ordinal(index)` (prefix-sum across heterogeneous pools, or
            // `launch.replica * data_parallel_size + index` for synthetic launches).
            let local = u32::try_from(index).context("local scheduler index exceeds u32::MAX")?;
            let global_ordinal = launch.scheduler_ordinal(local)?;
            scheduler.number(
                global_ordinal,
                launch
                    .predecessor
                    .as_ref()
                    .map_or(&[], |source| source.precopy_targets.as_slice()),
            );
            scheduler.hash_prompts_on(hashing);
            if let Some((dir, eos_ids, cell)) = &lazy_vocab {
                scheduler.set_lazy_vocab(dir.clone(), eos_ids.clone(), Arc::clone(cell));
            }
            // The scheduler asks the model its executors compute what each request computes next:
            // a token request's next call, a video request's functions.
            if let Some(model) = &model {
                scheduler
                    .serve_model(Arc::clone(model))
                    .with_context(|| format!("opening scheduler {index}'s model"))?;
            }
            // The scheduler learns what the pool holds in its groups before the engine serves:
            // the blocks a predecessor of the same layout published in the regions it maps, and
            // those the host tier holds, which the first request that reaches them maps.
            scheduler.learn_catalogue().with_context(|| {
                format!("scheduler {index} learning the buffer pool's catalogue")
            })?;
            features |= scheduler.limits().features;
            max_running_requests = max_running_requests.min(scheduler.max_running_requests());

            match service::AtomicPage::create(proto::report::live::SLOTS) {
                Ok(page) => {
                    let page = Arc::new(page);
                    scheduler.set_live_page(Arc::clone(&page));
                    live_pages.push(page);
                }
                Err(error) => {
                    all_live_pages = false;
                    tracing::warn!(
                        scheduler = index,
                        %error,
                        "creating live atomic counter page failed; falling back to periodic stats"
                    );
                }
            }
            let slot_ctx = crate::process::control::host::EpochContext::current();
            let thread = std::thread::Builder::new()
                .name(format!("scheduler-{index}"))
                .spawn(move || {
                    let _ctx = slot_ctx.enter();
                    scheduler.run(mailbox)
                })
                .with_context(|| format!("starting scheduler {index}'s thread"))?;
            schedulers.push(SchedulerThread {
                inbox,
                outputs,
                thread,
            });
        }

        limits.features = features;
        // The schedulers ask the model of the checkpoint they were opened over until a generation
        // of other graphs names another.
        let model = model.map(crate::scheduler::ModelCheckpoint);
        let bounds = super::shapes::Bounds::of(capacities, ceilings, limits, (scheduling, model));

        let mut observability = Observability::for_config(config, probing);
        if all_live_pages && live_pages.len() == schedulers.len() {
            observability.live_pages = live_pages;
        }
        Ok(Self {
            schedulers: SchedulerPlane {
                threads: schedulers,
                bounds,
                tuning,
                max_running_requests,
                served,
                numerics,
                storage_endpoint: config.scheduler.storage.clone(),
            },
            execution: ExecutionPlane {
                workers: Vec::new(),
                groups: None,
                binding: Arc::new(WeightBinding::new(
                    Vec::new(),
                    LoadTarget::of(config, std::collections::BTreeMap::new()),
                    Vec::new(),
                )),
                head: None,
                session,
            },
            peers: PeerLinks::standalone(),
            transition: EpochTransition::none(),
            observability,
        })
    }

    /// Ends the epoch in the order its parts depend on one another:
    ///
    /// 1. overlapped early sanitizer handles and peer sanitizer members are closed before workers
    ///    stop;
    /// 2. every scheduler is told to shut down, draining its final outputs to `forward`, and its
    ///    thread is joined;
    /// 3. CUPTI counters stop and the engine's recorded stream handles drop before workers destroy
    ///    streams;
    /// 4. Phase 1 of two-phase multi-host shutdown: the scheduler node sends every peer
    ///    `MainProcessRequest::Close` in parallel and awaits every peer's Phase-1 acknowledgement
    ///    (`CloseAck` or prior orderly `Closing`), bounded by `worker_config.join_timeout`, so all
    ///    hosts enter Phase 2 concurrently and collective expert-exchange releases meet cleanly;
    /// 5. Phase 2: local worker queues close and the peer's upstream link thread stops; if any
    ///    peer/upstream link was lost or unresponsive, or an in-flight collective batch was
    ///    asymmetrically stranded (a peer exited early or queue close cancelled a sibling rank's
    ///    batch), this epoch's NCCL communicators are aborted locally (`ncclCommAbort`) BEFORE
    ///    joining upstream responders or worker threads; then upstream responders join (releasing
    ///    every `Arc<Route>` and `Operate` closure while keeping the held connection open until
    ///    Step 9), and `ExecutionPlane` takes unique ownership of every `Worker` via
    ///    `Arc::into_inner` and joins all worker threads (each quiescing only this epoch's
    ///    `StreamScope`);
    /// 6. the scheduler node waits for every peer to close its upstream connection (Step 9) and
    ///    releases peer links;
    /// 7. GPU range markers drop once workers have released their graphs and stream guards;
    /// 8. weight bindings release, deferred CUDA unmaps flush (or discard on standalone engines),
    ///    the Storage Server session ends, and standalone primary contexts reset;
    /// 9. on a peer, dropping `Upstream` closes the held upstream connection, signaling completion
    ///    to the scheduler node's Step 6 wait.
    ///
    /// Every field is named below, so a field added to the engine is placed in this order too.
    ///
    /// The caller makes no use of a device afterwards: this is the main process's last.
    ///
    /// # Errors
    ///
    /// The first failure: a scheduler or a worker thread that panicked, a leaked worker strong
    /// reference, the session's end, or a context's reset. Every step runs whatever an earlier one
    /// Executes the full ordered engine shutdown (Steps 0–9), invoking `quiesce_background` once
    /// schedulers, peer upstream responders, local worker queues, and rank storage transports have
    /// unwound and strictly BEFORE [`planes::ExecutionPlane::join_workers`] asserts unique
    /// `Arc<Worker>` ownership and [`planes::StorageTeardown::finish`] releases `WeightBinding`,
    /// flushes deferred CUDA unmaps, and closes the Storage Server session.
    pub(crate) fn close_with<C>(
        self,
        background: &Background,
        context: &mut C,
        mut forward: impl FnMut(&mut C, usize, Output),
        quiesce_background: impl FnOnce(&mut C),
    ) -> Result<()> {
        let Self {
            schedulers,
            execution,
            mut peers,
            transition,
            observability,
        } = self;
        let mut result: Result<()> = Ok(());

        // 0. Unpublish this epoch's serving route from `ActiveEpochs` (draining any brief
        //    synchronous `SanitizerSlot` dispatch lease and notifying `SanitizerSlotRegistry` so
        //    already-committed colocated sanitizer slots hand off cleanly before workers close).
        crate::process::control::host::clear_serving_route();

        // 1. Close overlapped sanitizer handles and peer sanitizer members before workers stop.
        transition.close();
        peers.close_sanitizer();

        // 2. Shut down schedulers, drain final outputs, and join scheduler threads.
        result = result.and(schedulers.close(&mut |index, output| forward(context, index, output)));

        // 3. Stop CUPTI counters and drop engine stream handles before workers destroy streams.
        let (streams_released, markers) = observability.stop_counters();

        // 4. Phase 1 of two-phase shutdown: notify all peers to stop accepting new batches and
        //    await their acknowledgements before waiting for local workers to retire, so every
        //    host's ranks enter collective expert-exchange release and communicator teardown
        //    concurrently instead of deadlocking leader workers behind unnotified peers.
        let peer_lost = peers.begin_close();

        // 5a. Phase 2: stop the peer upstream link thread first (halting new peer submissions and
        //     sending `Closing` on peer-initiated shutdown), then begin closing local worker
        //     queues (rejecting new jobs, cancelling pending/parked jobs, and atomically
        //     snapshotting in-flight state while keeping idle worker threads parked in
        //     `Queue::next()` so none can race into `Thread::retire()` -> `ncclCommDestroy` ahead
        //     of `abort_communicators`). If any peer or upstream link was lost or unresponsive, or
        //     a batch may be stranded across ranks, abort this epoch's NCCL communicators BEFORE
        //     releasing worker threads into retirement; then finish closing queues, join upstream
        //     responders, and abort rank storage transports so any background job or trial bucket
        //     switcher waiting on worker submissions, scheduler replies, or Storage Server RPCs
        //     unwinds immediately.
        let upstream_lost = peers.stop_upstream_link();
        let queues = execution.begin_close_queues();
        let peer_closed_early = peers.peer_closed_early();
        let unrequested_peer_close = peers.unrequested_peer_close();
        let multi_host_active =
            !peers.is_standalone() && (queues.any_in_flight || queues.cancelled_execute);
        let local_asymmetric = queues.any_in_flight
            && (queues.cancelled_execute || peer_closed_early || unrequested_peer_close);
        if peer_lost || upstream_lost || multi_host_active || local_asymmetric {
            execution.abort_communicators(background);
        }
        execution.finish_close_queues();
        peers.join_upstream_responders();
        execution.abort_rank_storage();

        // 5b. Join control-thread background job pools, detached jobs, and any trial bucket
        //     switcher strictly BEFORE `join_workers()` asserts unique `Arc<Worker>` ownership so
        //     every off-control-thread holder of `Arc<Route>`, `Arc<Worker>`, or
        //     `Arc<WeightBinding>` (drain step-page release, promote/sleep/wake, generation
        //     prepare/switch/commit/rollback, trial switching) has exited and dropped its handles.
        quiesce_background(context);

        // 5c. Drop the executor route and join every worker thread with guaranteed unique
        //     ownership.
        let (workers_closed, storage_teardown) = execution.join_workers();
        result = result.and(workers_closed);

        // 6. Wait for peers to finish their own close and release peer links (keeping `upstream`
        //    held open until Step 9).
        let (peer_hosts, upstream) = peers.finish_close();

        // 7. Release GPU marker buffers/images once workers dropped their graphs and stream guards.
        drop(markers);

        // 8. Release weight bindings, flush/discard deferred unmaps, close Storage Server session,
        //    and reset CUDA primary contexts on standalone engines.
        result = result.and(storage_teardown.finish(background, streams_released, peer_hosts));

        // 9. Peer's last step: closing the upstream connection signals close completion to the
        //    scheduler node.
        drop(upstream);
        result
    }

    pub fn close(
        self,
        background: &Background,
        mut forward: impl FnMut(usize, Output),
    ) -> Result<()> {
        self.close_with(
            background,
            &mut (),
            |(), index, output| forward(index, output),
            |()| {},
        )
    }
}

/// The threads that load the first generation's packages while the ranks start: their modules,
/// every scheduler's schedule being registered from them
/// ([`crate::process::generation::schedule`]), and the device slices of the modules
/// ([`crate::modules::slices`]).
pub(crate) type Loading = (
    JoinHandle<Result<(registry::Module, Option<registry::Module>)>>,
    JoinHandle<Result<(String, Option<String>)>>,
);

/// Startup failed and its failed-start storage cleanup (`platform::reclaim::flush` or
/// `head.close`) also failed, leaving deferred device releases or the Storage Server session
/// unretired. Control-loop callers escalate this error to a sticky host fault so a shared resident
/// engine process never stays alive with leaked device mappings or an unclosed session.
#[derive(Debug)]
pub(crate) struct StartupCleanupError {
    cause: anyhow::Error,
    cleanup: String,
}

impl std::fmt::Display for StartupCleanupError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(formatter, "{}: {:#}", self.cleanup, self.cause)
    }
}

impl std::error::Error for StartupCleanupError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        Some(self.cause.as_ref())
    }
}

/// The connection stays alive until the engine takes the session or all the
/// rank, worker and peer resources of a failed start have been dropped.
struct Startup<'a> {
    storage: &'a StorageLaunch,
    head: Option<StorageClient>,
}

impl Startup<'_> {
    fn connect(&mut self, launch: &EngineArgs) -> Result<StorageClient> {
        let head = StorageClient::connect_head(
            Path::new(&self.storage.socket),
            &launch.deployment,
            launch.epoch,
            launch.engine,
            self.storage.claim,
            crate::process::control::host::EpochContext::current().storage_context(),
        )?;
        self.head = Some(head.clone());
        Ok(head)
    }

    fn run(
        background: &Background,
        storage: &StorageLaunch,
        remotes: &[Arc<Remote>],
        start: impl FnOnce(&mut Startup<'_>) -> Result<Engine>,
    ) -> Result<Engine> {
        let mut startup = Startup {
            storage,
            head: None,
        };
        let error = match start(&mut startup) {
            Ok(engine) => return Ok(engine),
            Err(error) => error,
        };

        let reason = format!("{error:#}");
        for remote in remotes {
            remote.abort_start(reason.clone());
        }
        if let Some(head) = startup.head
            && head.session().is_some()
        {
            // A resident process may serve a sibling epoch indefinitely. Explicitly
            // end this session once every deferred unmap has succeeded. On failure
            // the caller escalates to a sticky fault so the process does not linger
            // with unretired mappings or an unclosed session.
            if let Err(reclaim) = platform::reclaim::flush(background) {
                return Err(anyhow::Error::new(StartupCleanupError {
                    cause: error,
                    cleanup: format!("releasing device mappings after startup failed: {reclaim:#}"),
                }));
            }
            if let Err(close) = head.close() {
                return Err(anyhow::Error::new(StartupCleanupError {
                    cause: error,
                    cleanup: format!("ending the storage session after startup failed: {close:#}"),
                }));
            }
        }
        Err(error)
    }
}

/// Starts the epoch `launch` describes on this node: its ranks, the session with the buffer
/// pool, the workers and the schedulers (module documentation). Its ranks' storage is at the
/// Storage Server the daemon's claim responded with (`storage`), their kernels are compiled
/// through the compile cache, and `schedule` loads the launch's built-in packages' module and
/// deployment's module, every scheduler's schedule being registered from them
/// ([`crate::process::generation::schedule`]), and their device slices
/// ([`crate::modules::slices`]), of which the numerics every scheduler binds its keys to are
/// computed once the start's build is known ([`crate::modules::numerics`]). `liveness` is what a
/// lost peer link marks; an engine of one main process holds it nowhere.
///
/// The ranks load onto the meta device when the launch's `engine_config.device.device` is
/// `meta`: nothing is allocated, no kernel is resolved, and the generation served holds none.
///
/// # Errors
///
/// What the package, a rank's load or opening, the session, a warm-up, a scheduler or the
/// deployment's module refuses; a module a rank's calls reach that does not compile or load; a peer that
/// failed its start or whose link was lost; and segments the ranks of one region created
/// differently, here and on peers.
pub(crate) fn start(
    background: &Background,
    launch: &EngineArgs,
    storage: &crate::storage::client::StorageLaunch,
    (schedule, slices): Loading,
    liveness: Arc<Liveness>,
    (store, egress): (Arc<crate::stats::Store>, Arc<dyn registry::Egress>),
    progress: crate::process::control::StartProgress,
) -> Result<Engine> {
    // Standalone tests calling `start` outside `hlse engine` host enter an isolated `SourceScope`
    // and `StreamScope` here so neither kernel sources nor CUDA streams touch a process-global
    // fallback.
    let _standalone_scope =
        (ops::current_scope().is_none() || platform::current_stream_scope().is_none()).then(|| {
            let mut ctx = crate::process::control::host::EpochContext::current();
            if ctx.source_scope.is_none() {
                ctx.source_scope = Some(ops::SourceScope::new());
            }
            if ctx.stream_scope.is_none() {
                ctx.stream_scope = Some(platform::StreamScope::new());
            }
            ctx.enter()
        });
    // Every generation the start makes, from resolution on, keys its packages' kernels by the
    // kernel sources the launch records.
    crate::modules::kernels::serve(launch)?;

    let meta = launch.engine_config.device.device == DeviceKind::Meta;
    // A process whose counters are switched off never opens CUPTI: kept unloaded before any
    // driver call, module or NVTX range of the start could load it.
    if !launch.engine_config.profiling.counters {
        crate::profiling::counters::disable();
    }
    // Pre-retain each GPU's CUDA primary context in parallel with Wasm module loading so the ~4s
    // driver context initialization overlaps with `engine-schedule-load` instead of running
    // serially after bucket planning.
    let ctx_preload: Vec<_> = if meta {
        Vec::new()
    } else {
        let slot_ctx = crate::process::control::host::EpochContext::current();
        launch
            .devices
            .iter()
            .filter_map(|&ordinal| i32::try_from(ordinal).ok())
            .map(|ordinal| {
                let slot_ctx = slot_ctx.clone();
                std::thread::Builder::new()
                    .name(format!("cuda-ctx-preload-{ordinal}"))
                    .spawn(move || {
                        let _guard = slot_ctx.enter();
                        platform::PrimaryContext::retain(DeviceId(ordinal))
                    })
            })
            .collect::<std::io::Result<Vec<_>>>()
            .context("spawning CUDA primary context preload threads")?
    };

    // The compile environment of the executable's sysroot is brought to its lock while the
    // packages' modules build: a sysroot the host has not served before (an image's first
    // epoch) runs `uv sync` and describes its toolchain, seconds the start would otherwise
    // wait for after the builds. Co-resident subsequent epoch slots in the same `hlse engine` host
    // reuse the already-initialized `Compiler` directly with zero `uv sync`.
    let environment = (!meta && crate::modules::kernels::compiler().is_none())
        .then(|| crate::modules::kernels::Syncing::spawn(launch.engine_config.builder.clone()))
        .transpose()
        .context("spawning the compile environment's sync")?;

    let schedule = schedule
        .join()
        .map_err(|_| anyhow::anyhow!("loading the schedule module panicked"))??;
    let model_runner = ModelRunner::of(launch, Some((&schedule.0, schedule.1.as_ref())))?;

    // Join preloaded contexts and keep them retained through `load_ranks` so each rank's
    // communicator setup finds its device context already warm. On a full GPU (e.g., an epoch
    // switch before `RequestReclaim` can run), defer OOM to `load_ranks` Step 1 where context
    // retain runs inside a `MeasuredWindow` with OOM reclaim retry.
    let mut _preloaded_contexts = Vec::with_capacity(ctx_preload.len());
    for handle in ctx_preload {
        match handle
            .join()
            .map_err(|_| anyhow::anyhow!("CUDA primary context preload panicked"))?
        {
            Ok(ctx) => _preloaded_contexts.push(ctx),
            Err(err) if err.is_out_of_memory() => {
                tracing::info!(
                    %err,
                    "CUDA primary context preload hit OOM before registration; deferring to \
                     measured Step-1 retain with reclaim retry"
                );
            }
            Err(err) => return Err(err).context("preloading CUDA primary context"),
        }
    }

    // The built-in kernels as the base every generation resolves its calls in, keyed for the
    // start's devices, and the compile jobs of what their profile runs name.
    let compiler = crate::modules::kernels::start(launch, meta, || match environment {
        Some(syncing) => syncing.wait(),
        None => crate::modules::kernels::environment(&launch.engine_config.builder),
    })?;

    // CUPTI accepts one subscriber per process, and what it observes begins at the subscription,
    // so a process that serves on devices subscribes before it loads a module; one whose counters
    // are switched off kept CUPTI unloaded as it started.
    if !meta && launch.engine_config.profiling.counters {
        crate::profiling::counters::subscribe();
    }

    // The epoch's other main processes, before any rank loads: the ranks' host group and their
    // communicators span every host, so each process must know the others are there first.
    progress.stage("meeting_peers");
    let config = &launch.engine_config.parallel;
    let (numbers, _) = group_numbers(&config.worker_groups, config.data_parallel_size.get())?;
    let (meeting, links) = meet(launch)?;
    let (remotes, upstream) = match links {
        Links::Alone => (Vec::new(), None),
        Links::Accepted(channels) => {
            let mut remotes = Vec::with_capacity(channels.len());
            for (rank, channel) in channels {
                let held = held_groups(&config.worker_groups, &numbers, rank)?;
                remotes.push((held, Remote::spawn(rank, channel, Arc::clone(&liveness))?));
            }
            (remotes, None)
        }
        Links::Registered(channel) => (Vec::new(), Some(channel)),
    };
    let peer_remotes: Vec<Arc<Remote>> = remotes
        .iter()
        .map(|(_, remote)| Arc::clone(remote))
        .collect();
    Startup::run(background, storage, &peer_remotes, |startup| {
        progress.stage("loading_ranks");

        // Step 9 + 10 of each rank: stage/compile kernels on the host concurrently with weight
        // derivation and load them on each device.
        let backing = if meta {
            // The ranks are placed on this host's CUDA devices whatever they load onto: a member of
            // an expert union shapes its exchange for the multiprocessors the driver counts on its
            // device, as a serving start of the launch does.
            Backing::Meta {
                multiprocessors: DeviceId::multiprocessors,
            }
        } else {
            Backing::Serving {
                storage,
                compiler: compiler.as_deref(),
            }
        };
        // On single-host non-suspended epoch update targets, start on-demand cross-epoch sanitizer
        // verification as soon as all local ranks have published target weights (`store.finish()`),
        // overlapping sanitizer cold launch + verification + orderly teardown with `plan_load +
        // open_ranks + warm_up`. Cold starts (`beside(launch).is_none()`) never spawn a sanitizer.
        let suspends =
            launch.parked() && launch.standby_storage == proto::request::StandbyStorage::Suspended;
        let early_slot: Arc<Mutex<Option<EarlySanitizer>>> = Arc::new(Mutex::new(None));
        let on_weights_loaded: Option<Box<dyn FnOnce() + Send>> = if !meta
            && remotes.is_empty()
            && upstream.is_none()
            && !suspends
            && launch.engine_config.sanitizer.enabled
            && crate::process::sanitizer::Sanitizer::supported(launch)
            && let Some(predecessor) = beside(launch)
        {
            let slot = Arc::clone(&early_slot);
            let launch_clone = launch.clone();
            let storage_clone = storage.clone();
            Some(Box::new(move || {
                match EarlySanitizer::spawn(launch_clone, storage_clone, predecessor) {
                    Ok(early) => {
                        tracing::info!(
                            predecessor,
                            "started overlapped epoch-update sanitizer once target weights published"
                        );
                        *service::lock(&slot) = Some(early);
                    }
                    Err(error) => {
                        tracing::warn!(
                            predecessor,
                            %error,
                            "spawning overlapped epoch-update sanitizer failed; will run after start"
                        );
                    }
                }
            }))
        } else {
            None
        };
        let mut ranks = load_ranks_with_hook(
            background,
            model_runner.ranks()?,
            backing,
            launch,
            meeting,
            on_weights_loaded,
        )?;
        let early_sanitizer = service::lock(&early_slot).take();

        // The device slices were built beside the ranks' load; the build the kernels compile for is
        // the compiler's.
        let slices = slices
            .join()
            .map_err(|_| anyhow::anyhow!("building the packages' device slices panicked"))??;
        let packages: (&proto::config::Package, _) = (
            &launch.engine_config.builtins,
            launch.engine_config.package.as_deref(),
        );
        let drafter = super::ranks::drafter_identity(
            launch.engine_config.speculative.num_speculative_tokens(),
            launch.engine_config.speculative.drafter(),
            &launch.engine_config.load.format,
        )?;
        let numerics = crate::modules::numerics(packages, &slices, drafter.as_ref());
        // What the numerics digest (`Numerics::with_drafter`): the device slices, the build the
        // kernels compile for, and any active separate drafter checkpoint's weights identity. Two
        // epochs key their blocks alike only where these agree.
        tracing::info!(
            numerics = %numerics.0.hex(),
            builtins_slice = %slices.0,
            deployment_slice = ?slices.1,
            drafter = ?drafter.as_ref().map(storage::Key::hex),
            "the numerics the schedulers bind their blocks' keys to"
        );
        let nvtx_ranges = Arc::new(AtomicBool::new(launch.engine_config.profiling.nvtx_ranges));
        let kernel_records = Arc::new(crate::profiling::kernel_records::KernelRecords::new());
        if let Some(channel) = upstream {
            return start_peer(
                background,
                launch,
                startup,
                (&model_runner, ranks, numerics),
                (channel, liveness),
                (store, egress, nvtx_ranges, kernel_records),
                &progress,
            );
        }

        progress.stage("opening_session");

        // The session, opened before the ranks map memory: its device KV regions state no segment.
        // From the response on, the layout states each region numbered as the buffer pool holds it: a
        // region an earlier epoch named keeps that epoch's numbering. The session is this engine's,
        // named by its launch generation: a standby opens its own beside the serving engine's, of the
        // same epoch, and maps the regions both name.
        let head = startup.connect(launch)?;
        // An epoch update's target holds the transfer contexts of its own and its predecessor's GPUs
        // from here, its weights loaded, until its predecessor's storage is retired: they start
        // while it prepares, not at the switch's first import (`epoch::Transfers`).
        let transfers = match beside(launch) {
            Some(predecessor) => epoch::open_transfers(&head, predecessor)?,
            None => None,
        };
        let host_room = head.host_storage().ok().map(|host| {
            let pin_room = platform::host::available_pin_memory()
                .ok()
                .map_or(u64::MAX, |avail| avail.saturating_sub(host.reserve));
            host.room().min(pin_room)
        });
        let pairs = head.open(layout(launch, &ranks, host_room)?)?;
        let (open, opened) = head
            .session()
            .context("the session with the buffer pool is not open")?;

        // Every rank, here and on every peer, maps the segments the response states and creates the
        // first ones the warm-up reads, which the head grants once every rank holds them.
        let responses = remotes
            .iter()
            .map(|(_, remote)| Ok((remote.rank(), remote.session(&open, &opened)?)))
            .collect::<Result<Vec<(u32, PendingResponse)>>>()?;
        // A region another epoch created segments of is that epoch's, which this one maps: the
        // engine shares the serving epoch's regions rather than holding its own.
        let shares_regions = shares_regions(&open, &opened, launch.epoch);
        // Range markers and the tracing mode of a graph's launch attach to what each rank's `Graphs`
        // captures and instantiates, so instrument before opening ranks and spawning workers.
        let (probing, markers) = if !meta {
            let (probing, markers) = instrument(
                background,
                launch,
                &model_runner,
                compiler.as_deref(),
                &store,
                &egress,
            )?;
            (Some(probing), markers)
        } else {
            (None, None)
        };
        let host_parts = crate::process::control::host::EpochContext::current().shared_host_parts();
        let mut created = open_ranks_with(
            background,
            &mut ranks,
            &open,
            &opened,
            markers.as_ref(),
            &store,
        )?;
        bind(
            background,
            &mut ranks,
            &open,
            &opened,
            Placing::Here,
            &host_parts,
        )?;

        let registers = |group: GroupId| head.completed_registers(group, &pairs);
        let queue_depths: Vec<usize> = ranks
            .iter()
            .map(|rank| rank.model_runner.queue_depth().unwrap_or(2))
            .collect();
        let crate::process::topology::ranks::SpawnedWorkers {
            watermarks,
            workers,
            coupled_groups,
            union_leases,
        } = spawn_workers(
            background,
            &mut ranks,
            (&open, &opened),
            &registers,
            &remotes,
            markers.clone(),
            Arc::clone(&nvtx_ranges),
        )?;
        // Until the engine holds the workers, a failure of the start closes all their queues before
        // any worker is joined: an expert union's workers end together (`Closing`).
        let closing = crate::worker::Closing::new(&workers);

        // A peer's ranks warm up at once with these: the captures of a group's ranks reach its
        // collectives together (including cross-host lazy P2P setup during capture, such as
        // 8-rank Ulysses `start_gather_rows`). `Route::new` sends `StageColdInstall` to each peer's
        // `Upstream::serve`, which starts only after the peer's own `warm_up` and `Placed` reply,
        // so constructing `Route` before `warm_up` would serialize or AB-BA deadlock multi-host
        // startup. Both head and peers derive the exact same foreground warmup profile from
        // `launch.predecessor`.
        progress.stage("warming_up");
        warm_up(&workers, warmup_profile(launch))?;
        peer::warm_staging(background, &workers, &queue_depths)?;

        // What every peer's ranks hold, once they are warm: collect responses concurrently so the
        // first peer failure or local cancellation aborts startup immediately instead of waiting on
        // slower peers.
        let mut stated_by_peers = Vec::new();
        for (endpoint, theirs, places, capacities) in placed_all(&responses, progress.cancelled())?
        {
            for (region, segments) in theirs {
                agree(&mut created, region, segments)?;
            }
            for place in places {
                head.place_remote(
                    &place.region,
                    &place.memory,
                    place.part,
                    (&endpoint, place.layout),
                    &place.runs,
                )?;
            }
            stated_by_peers.extend(capacities);
        }

        // Every peer has finished `warm_up`, replied `Placed`, and is entering `Upstream::serve`;
        // now construct `Route` so its `StageColdInstall` handshake completes against live peer
        // upstream loops before any batch or cold capture can be submitted.
        let mut route = Route::new(watermarks, workers.clone(), remotes.clone())?;
        let mut coupled_set: std::collections::BTreeSet<GroupId> =
            std::collections::BTreeSet::new();
        for coupled in coupled_groups {
            coupled_set.extend(coupled.iter().copied());
            route.add_coupled_groups(coupled);
        }
        for holder in union_leases {
            route.add_extra_collective_lease(holder);
        }
        if let Some(client) = crate::process::control::host::current_collective_lease() {
            let parallel = &launch.engine_config.parallel;
            if let Ok((group_ids, _)) = crate::process::topology::ranks::group_numbers(
                &parallel.worker_groups,
                parallel.data_parallel_size.get(),
            ) {
                for (group_id, group_cfg) in group_ids.into_iter().zip(&parallel.worker_groups) {
                    if coupled_set.contains(&group_id) {
                        continue;
                    }
                    let mut gpus: std::collections::BTreeSet<(String, u32)> =
                        std::collections::BTreeSet::new();
                    for rank in &group_cfg.ranks {
                        if let Some(dev) = rank.device.cuda_ordinal() {
                            let host = if rank.host.is_empty() {
                                parallel.engine_host.clone()
                            } else {
                                rank.host.clone()
                            };
                            gpus.insert((host, dev));
                        }
                    }
                    if gpus.len() >= 2 {
                        route.set_collective_lease(
                            group_id,
                            client.holder(gpus.into_iter().collect()),
                        );
                    }
                }
            }
        }
        if let Some(cancel) = crate::process::control::host::current_cancel() {
            route.set_cancel(cancel);
        }
        let route = Arc::new(route);

        for (region, segments) in &created {
            head.grant(region, segments)?;
        }

        progress.stage("settling_storage");

        // What fills each share last, settled from the warm processes: the slots a media group
        // keeps, the segments of each KV region the quotas hold beside the warm processes, each
        // rank's warm process in its GPU's quota, and what a predecessor's drain freed meanwhile or
        // a relaunch's quota holds past the memory its lost predecessor left, here and on every
        // peer. A standby commits nothing until it is promoted. A peer kept its media groups' slots
        // before it responded.
        let binding = weight_binding(launch, &model_runner, &ranks, &workers, remotes.clone())?;
        // Join any overlapped epoch-update sanitizer BEFORE `epoch::settle_warm` so:
        // 1. Orderly userspace teardown (`workers = 0`, `Item::Sanitizer = 0`) finishes before
        //    `settle_warm` instantiates graphs and grows KV segments (zero `MeasuredWindow` or
        //    whole-GPU room contention);
        // 2. A sanitizer error or `NumericGate`/`PoisonPool` refusal fails `start()` before
        //    `settle_warm`, `Parked`, or `Promote`.
        let early_sanitized = match early_sanitizer {
            Some(early) => {
                let predecessor = early.predecessor;
                let (sanitizer, outcome) = early.join()?;
                let succession = outcome.with_context(|| {
                    format!(
                        "the epoch update target's sanitizer did not judge it against epoch \
                     {predecessor}"
                    )
                })?;
                if let crate::process::sanitizer::Succession::Judged {
                    ref metrics,
                    verdict: crate::process::sanitizer::Verdict::Refused(ref reason),
                    ref reordered,
                } = succession
                {
                    metrics.log_refusal_diagnostics(&format!(
                        "overlapped epoch succession against {predecessor}"
                    ));
                    bail!(
                        "{}",
                        crate::process::updates::format_succession_refusal(
                            predecessor,
                            metrics,
                            reason,
                            reordered.as_deref(),
                        )
                    );
                }
                sanitizer.begin_settle_warm()?;
                Some((sanitizer, succession))
            }
            None => None,
        };

        // Every start but a standby settles its memory now, before it reports `Parked`, so its
        // promotion admits at once: its graphs are instantiated before the KV cache takes the quota
        // past its fewest segments, its warm processes are reserved, deferred shared predecessor
        // segments are zero-copy imported, and the rest of the cache is created (`epoch::settle_warm`).
        // A standby keeps what it maps of its predecessor and settles nothing.
        let arena = launch
            .engine_config
            .kv_cache
            .arena_bytes
            .map(NonZeroU64::get);
        // The settle takes no structural lock ([`WeightBinding::restructuring`]): it runs inside
        // the start job, and the control thread installs the engine and starts its reclaim watch
        // only once that job has returned (`EpochLoop::started`), so no other structural operation
        // on this engine's arenas runs beside it.
        if !standby(launch) {
            epoch::settle_warm(background, &head, &binding, arena)?;
        } else {
            epoch::sync_mapped_tables(background, &head, &binding)?;
        }
        let relist_predecessor = beside(launch);

        // The always-on counters, once the ranks are warm: every stream a runner computes on is
        // `device`, and every one the copies of a rank's blocks move on is `copy`. A graph's launch
        // is one record.
        let streams: Vec<(&'static str, platform::Stream)> = ranks
            .iter()
            .flat_map(|rank| rank.streams.iter().cloned())
            .collect();
        let counters = if streams.is_empty() {
            None
        } else {
            Counters::start(&streams)
        };
        // The kernels' records, which the counters' kernel record carries, once the counters run.
        kernel_records.set(launch.engine_config.profiling.kernel_records.as_deref());

        let peers = binding.served_by_peers()?;
        let mut capacities = capacities(&ranks, &open, (&peers, stated_by_peers))?;
        served(&mut capacities, (&ranks, &workers), &open)?;

        let (open, opened) = head
            .session()
            .context("the session with the buffer pool is not open")?;
        drop(ranks);

        let session: Box<dyn FnOnce() -> Result<()> + Send> = {
            let head = head.clone();
            Box::new(move || head.close())
        };

        // The schedulers start over the regions as the buffer pool holds them, and the start resizes
        // none: each takes the units the session states of it once the engine is promoted
        // (`epoch::promote`), the KV regions growing into the granted segments and a media group's
        // regions shrinking to the slots it kept. A target of the serving epoch's layout names the
        // serving engine's regions, which so keep the serving epoch's sizes while the target prepares
        // and after an update abandoned before its switch. The abandoned target closes its own
        // session even when its process continues serving the predecessor.
        // A lend of this host's schedulers names this host's Storage Server, at which an importing
        // replica of another host borrows it.
        progress.stage("starting_schedulers");
        let mut lending = launch.clone();
        lending.engine_config.scheduler.storage = storage.tcp.clone();
        let (builtins, module) = schedule;
        let mut engine = Engine::new_with_observability(
            &lending,
            &open,
            &opened,
            pairs,
            capacities,
            (
                (builtins, module, numerics),
                Some(Arc::new(model_runner.checkpoint_read()?)),
            ),
            |_, groups, inbox| {
                let groups = WorkerExecutor::new(Arc::clone(&route), groups, inbox)?;
                Ok(Box::new(groups) as Box<dyn Executor>)
            },
            session,
            (store, egress, probing),
        )?;

        closing.release();
        let local_devices: std::collections::BTreeMap<DeviceId, GroupId> = workers
            .iter()
            .filter_map(|worker| Some((worker.device()?, worker.group())))
            .collect();
        let remote_groups: std::collections::BTreeSet<GroupId> = remotes
            .iter()
            .flat_map(|(groups, _)| groups.iter().copied())
            .collect();
        // A sanitizer on a peer's host that this node takes no part in asks this route for its
        // slots over the peer's link, from the moment the peer sees the route serve.
        route.serve_peer_slot_asks();
        crate::process::control::host::publish_serving_route(
            &route,
            None,
            local_devices,
            remote_groups,
        );
        engine.execution.workers = workers;
        engine.execution.groups = Some(route);
        engine.execution.binding = binding;
        engine.execution.head = Some(head);
        engine.observability.counters = Arc::new(Mutex::new(counters));
        engine.observability.streams = Arc::new(streams);
        engine.observability.markers = markers;
        engine.observability.kernel_records = kernel_records;
        engine.observability.nvtx_ranges = nvtx_ranges;
        engine.transition.shares_regions = shares_regions;
        engine.transition.relist_predecessor = relist_predecessor;
        engine.transition.transfers = Arc::new(Mutex::new(transfers));
        engine.transition.early_sanitizer = early_sanitized;
        if !remotes.is_empty() {
            engine.peers.liveness = Some(liveness);
        }
        engine.peers.remotes = remotes.into_iter().map(|(_, remote)| remote).collect();
        Ok(engine)
    })
}

/// Whether a device region of the session `open` (as the buffer pool responded to it, `opened`)
/// holds segments an epoch other than `epoch` created: the region is that epoch's, named alike by
/// both, and this one maps its memory. A region new to the pool holds none.
///
/// Returns `None` when the session opens no device KV regions (such as a video deployment whose
/// products and trajectories live outside segmented device KV planes), leaving region sharing to
/// the daemon's layout equality check.
fn shares_regions(open: &Open, opened: &Opened, epoch: u64) -> Option<bool> {
    let regions = epoch::kv_regions(open);
    if regions.is_empty() {
        return None;
    }
    Some(regions.into_iter().any(|index| {
        opened
            .segments
            .get(index)
            .is_some_and(|segments| segments.iter().any(|(segment, ..)| segment.epoch != epoch))
    }))
}

/// Where a peer's ranks placed their units, as its response to the relayed session states it
/// ([`MainProcessResponse::Placed`]).
type Placed = (
    String,
    Vec<(String, Segments)>,
    Vec<Place>,
    Vec<(GroupId, Capacity)>,
);

/// Collects every peer's response to the relayed session concurrently via
/// [`crossbeam_channel::Select`], also watching `cancelled` so any peer failure, peer disconnect,
/// or local epoch cancellation fails startup immediately without waiting on remaining peers.
///
/// # Errors
///
/// When startup is cancelled, when any peer fails its start, or when a peer link is lost.
fn placed_all(
    responses: &[(u32, PendingResponse)],
    cancelled: &crossbeam_channel::Receiver<()>,
) -> Result<Vec<Placed>> {
    if responses.is_empty() {
        return Ok(Vec::new());
    }
    let mut results: Vec<Option<Placed>> = (0..responses.len()).map(|_| None).collect();
    let mut pending: Vec<usize> = (0..responses.len()).collect();

    while !pending.is_empty() {
        let ready = {
            let mut select = crossbeam_channel::Select::new();
            let cancel_idx = select.recv(cancelled);
            for &idx in &pending {
                select.recv(&responses[idx].1);
            }
            let oper = select.select();
            if oper.index() == cancel_idx {
                let _ = oper.recv(cancelled);
                bail!("epoch startup cancelled while waiting for peer engines to place ranks");
            }
            let pos = oper.index() - 1;
            let idx = pending[pos];
            let rank = responses[idx].0;
            let responded = oper
                .recv(&responses[idx].1)
                .map_err(|_| {
                    anyhow::anyhow!("rank {rank}'s main process link ended before it responded")
                })?
                .map_err(|reason| {
                    anyhow::anyhow!("rank {rank}'s main process failed to start: {reason}")
                })?;
            let placed = match responded {
                MainProcessResponse::Placed {
                    endpoint,
                    created,
                    places,
                    capacities,
                } => (endpoint, created, places, capacities),
                other => bail!(
                    "rank {rank}'s main process responded to the session with {:?}",
                    other.kind()
                ),
            };
            (pos, idx, placed)
        };
        let (pos, idx, placed) = ready;
        results[idx] = Some(placed);
        pending.swap_remove(pos);
    }

    Ok(results.into_iter().flatten().collect())
}

/// Adds `segments`, those the ranks of another process created of `region`, to `created`, those
/// of every region by name: every rank that maps a region creates the same segments of it.
///
/// # Errors
///
/// Ranks of the region that created different segments.
fn agree(created: &mut Vec<(String, Segments)>, region: String, segments: Segments) -> Result<()> {
    match created.iter().find(|(name, _)| *name == region) {
        Some((_, ours)) if *ours != segments => bail!(
            "the ranks of region {region} created different segments here and on a peer: \
             {ours:?} and {segments:?}"
        ),
        Some(_) => Ok(()),
        None => {
            created.push((region, segments));
            Ok(())
        }
    }
}

#[cfg(test)]
mod shutdown_tests;
#[cfg(test)]
mod tests;
