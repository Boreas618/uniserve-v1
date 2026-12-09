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

use std::num::NonZeroU64;
use std::path::Path;
use std::sync::atomic::AtomicBool;
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;

use crate::batch::{Capacity, Generations, Numerics};
use crate::executor::Route;
use crate::executor::messages::{FromPeer, MainProcessResponse};
use crate::executor::peers::{Liveness, PendingResponse, Remote};
use crate::executor::upstream::Upstream;
use crate::profiling::counters::Counters;
use crate::worker::Worker;
use crate::worker::completion::Status;
use anyhow::{Context as _, Result, bail};
use arc_swap::ArcSwap;
use crossbeam_channel::{Receiver, Sender};
use platform::DeviceId;
use proto::config::{DeviceKind, EngineArgs, SchedulerConfig, Tuning, WorkerGroupConfig};
use proto::request::{GenerationFeatures, GenerationLimits};
use storage::QueuePair;
use storage::runtime::{GroupId, Open, Opened, Segments};

use super::binding::{Target as LoadTarget, WeightBinding};
use super::ranks::{
    Backing, FIRST_GENERATION, LoadedRank, Meeting, ModelRunner, Place, Placing, beside, bind,
    capacities, group_numbers, layout, load_ranks_with_hook, open_ranks_with, served, spawn_with,
    standby,
};
use super::shapes::{lowered, step_budget};
use crate::executor::{Executor, WorkerExecutor};
use crate::parallel::{Rendezvous, SERVING};
use crate::process::sanitizer::SanitizerMember;
use crate::process::updates::{epoch, operations};
use crate::scheduler::{Ceilings, ceilings};
use crate::scheduler::{Message, Output, Scheduler};
use crate::storage::client::{StorageClient, StorageLaunch};

/// The started epoch: its schedulers and the ranks they drive (module documentation).
pub struct Engine {
    /// One per data-parallel rank, in the order of the session's schedulers.
    pub(crate) schedulers: Vec<SchedulerThread>,
    /// The generation limits requests are checked against, as the schedulers took them.
    pub(crate) limits: GenerationLimits,
    /// What each worker group of the session serves, by its number.
    pub(crate) capacities: Vec<(GroupId, Capacity)>,
    /// What every group's captured buckets bound a step to.
    pub(crate) ceilings: Ceilings,
    /// What the serving generation's graphs bound every scheduler to (`Message::SetGraphs`):
    /// what a rollback of a generation of other graph options restores.
    pub(crate) graphs: Arc<crate::scheduler::GraphLimits>,
    /// The step values every scheduler reads from its next step on, which a `Tune` replaces.
    pub(crate) tuning: Arc<ArcSwap<Tuning>>,
    /// The requests every scheduler runs at once as it started: the deployment's
    /// `max_running_requests`, within the slots the groups' ranks hold.
    pub(crate) max_running_requests: usize,
    /// The generation batches are assembled for, which the schedulers read and a switch moves.
    pub(crate) served: Arc<Generations>,
    /// What the serving generation's kernels compute with, which every scheduler binds its keys
    /// to (`Message::Numerics`): another generation's from its commit on. A peer, which runs no
    /// scheduler, holds its own computation of them.
    pub(crate) numerics: Numerics,
    /// What ends the session with the buffer pool once the workers have stopped: the head's
    /// `Close`, or whatever stands for the buffer pool in its place.
    pub(crate) session: Box<dyn FnOnce() -> Result<()> + Send>,
    /// The node's workers, one per rank, in rank order; empty for an engine of no rank.
    pub(crate) workers: Vec<Arc<Worker>>,
    /// The node's workers and peer links by worker group, which the schedulers' executors
    /// hand their jobs to.
    pub(crate) groups: Option<Arc<Route>>,
    /// The changes the engine makes to what its ranks hold; of no rank by default, so every
    /// operation acts on none.
    pub(crate) binding: Arc<WeightBinding>,
    /// The head of the session with the buffer pool, which grants and withdraws its segments.
    pub(crate) head: Option<StorageClient>,
    /// On a peer, its local Storage Server head connection (`open_hosts`), watched for
    /// unsolicited `Event::Reclaim` / `Event::LiftReclaim` signals on this host's GPUs.
    pub(crate) peer_hosts: Option<StorageClient>,
    /// On the scheduler node, the links to the epoch's other main processes.
    pub(crate) remotes: Vec<Arc<Remote>>,
    /// On a peer, its link to the scheduler node.
    pub(crate) upstream: Option<Upstream>,
    /// On a peer, synchronizes staged module loads with the scheduler node's batch boundary so
    /// `cuLibraryLoadData` / `cuKernelGetFunction` never run concurrently with active collectives.
    pub(crate) peer_modules: Option<Arc<super::super::updates::generation::PeerModules>>,
    /// On a peer, its member of the scheduler node's sanitizer, which ends with the engine
    /// (`crate::process::sanitizer::SanitizerMember`).
    pub(crate) sanitizer_member: Option<Arc<SanitizerMember>>,
    /// Whether every peer link still serves, which ends the process when one is lost.
    pub(crate) liveness: Option<Arc<Liveness>>,
    /// CUPTI's always-on counters of the ranks' streams and of the threads that wait for the
    /// devices, for as long as the engine serves; `None` without devices, or when the process is
    /// not subscribed to CUPTI.
    pub(crate) counters: Arc<Mutex<Option<Counters>>>,
    /// The streams the counters record, by the name they state (`device`, `copy`).
    pub(crate) streams: Arc<Vec<(&'static str, platform::Stream)>>,
    /// On the scheduler node, whether the device regions the start opened map segments another
    /// epoch created: the engine names the serving epoch's regions (one of its layout and page
    /// shapes), which keep their memory through a switch, rather than regions of its own
    /// (`Parked.shares_regions`). `None` on a peer, which opens no session: its world's scheduler
    /// node states it.
    pub(crate) shares_regions: Option<bool>,
    /// On the scheduler node of an epoch update's target, the predecessor epoch whose retirement
    /// triggers a catalogue relist (`Message::Relist`) so shared-region blocks published during
    /// the predecessor's drain become visible. `None` for every other start and on a peer.
    pub(crate) relist_predecessor: Arc<Mutex<Option<u64>>>,
    /// On the scheduler node of an epoch update's target, the transfer session it holds from its
    /// start until its predecessor's storage is retired (`epoch::Transfers`): a grow on the
    /// operations thread closes it then and clears it. `None` for every other start and on a
    /// peer.
    pub(crate) transfers: Arc<Mutex<Option<epoch::Transfers>>>,
    /// On single-host epoch update targets, the on-demand sanitizer handle and its precomputed
    /// cross-epoch [`crate::process::sanitizer::Succession`] overlapped with `plan_load +
    /// open_ranks + warm_up` and joined cleanly before `epoch::settle_warm`. Always `None` on cold
    /// starts (`workers = 0`), multi-host deployments, and peers.
    pub(crate) early_sanitizer: Option<(
        Arc<crate::process::sanitizer::Sanitizer>,
        crate::process::sanitizer::Succession,
    )>,
    /// Epoch-owned probe runtime for host and device probes (`None` on meta starts without
    /// instrumentation).
    pub(crate) probing: Option<Arc<crate::probes::Probing>>,
    /// Epoch-owned GPU range-marker runtime (`None` on meta starts or when markers are disabled).
    pub(crate) markers: Option<Arc<crate::profiling::markers::Markers>>,
    /// Epoch-owned CUPTI kernel-records controller updated on `Tune`.
    pub(crate) kernel_records: Arc<crate::profiling::kernel_records::KernelRecords>,
    /// Epoch-owned NVTX range switch read by workers and updated on `Tune`.
    pub(crate) nvtx_ranges: Arc<AtomicBool>,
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
        let compile_timeout = launch.engine_config.builder.timeout;
        let sanitizer = crate::process::sanitizer::Sanitizer::for_start(
            launch,
            storage,
            golden,
            None,
            hlse_core::updater::sanitizer::StartKind::EpochTarget {
                early_eligible: true,
                comparison_required: true,
            },
        );
        sanitizer.weights_published();
        sanitizer.begin_early()?;
        let worker = Arc::clone(&sanitizer);
        let slot_ctx = crate::process::control::host::SlotContext::current();
        let handle = std::thread::Builder::new()
            .name("sanitizer-early-succeed".to_owned())
            .spawn(move || {
                let _ctx = slot_ctx.enter();
                worker.succeed_early(predecessor, compile_timeout)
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

/// One scheduler of an [`Engine`] and how the control thread reaches it.
pub(crate) struct SchedulerThread {
    /// The scheduler's one channel in.
    pub(crate) inbox: Sender<Message>,
    /// The scheduler's one channel out.
    pub(crate) outputs: Receiver<Output>,
    /// The thread the scheduler runs on until it stops.
    pub(crate) thread: JoinHandle<()>,
    /// Whether the scheduler holds no request, as its last `Output::Idle` stated: a new
    /// scheduler holds none.
    pub(crate) idle: bool,
}

impl Engine {
    /// What the engine holds its steps and its requests to under the serving generation's
    /// graphs ([`super::shapes::Bounds`]).
    pub(crate) fn bounds(&self) -> super::shapes::Bounds {
        super::shapes::Bounds {
            capacities: self.capacities.clone(),
            ceilings: self.ceilings,
            limits: self.limits.clone(),
            scheduling: Arc::clone(&self.graphs),
        }
    }

    /// Holds the engine's steps and requests to `bounds` from here on: what its schedulers took
    /// with a generation's switch or rollback.
    pub(crate) fn set_bounds(&mut self, bounds: super::shapes::Bounds) {
        self.capacities = bounds.capacities;
        self.ceilings = bounds.ceilings;
        self.limits = bounds.limits;
        self.graphs = bounds.scheduling;
    }

    /// Each scheduler's inbox, in the order of the session's schedulers: what a job sends its
    /// messages to.
    pub(crate) fn inboxes(&self) -> Vec<Sender<Message>> {
        self.schedulers
            .iter()
            .map(|scheduler| scheduler.inbox.clone())
            .collect()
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
            // Scheduler `index` of replica `launch.replica` is the deployment's scheduler
            // `replica + index` (`EngineArgs::replica`).
            scheduler.number(launch.replica + u32::try_from(index).unwrap_or(u32::MAX));
            scheduler.hash_prompts_on(hashing);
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

            let slot_ctx = crate::process::control::host::SlotContext::current();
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
                idle: true,
            });
        }

        limits.features = features;
        // The schedulers ask the model of the checkpoint they were opened over until a generation
        // of other graphs names another.
        let model = model.map(crate::scheduler::ModelCheckpoint);
        let graphs = super::shapes::Bounds::of(
            capacities.clone(),
            ceilings,
            limits.clone(),
            (scheduling, model),
        )
        .scheduling;

        Ok(Self {
            schedulers,
            limits,
            capacities,
            ceilings,
            graphs,
            tuning,
            max_running_requests,
            served,
            numerics,
            session,
            workers: Vec::new(),
            groups: None,
            binding: Arc::new(WeightBinding::new(
                Vec::new(),
                LoadTarget::of(config, std::collections::BTreeMap::new()),
                Vec::new(),
            )),
            head: None,
            peer_hosts: None,
            remotes: Vec::new(),
            upstream: None,
            peer_modules: None,
            sanitizer_member: None,
            liveness: None,
            counters: Arc::new(Mutex::new(None)),
            streams: Arc::new(Vec::new()),
            shares_regions: None,
            relist_predecessor: Arc::new(Mutex::new(None)),
            transfers: Arc::new(Mutex::new(None)),
            early_sanitizer: None,
            probing,
            markers: None,
            kernel_records: Arc::new(crate::profiling::kernel_records::KernelRecords::new()),
            nvtx_ranges: Arc::new(AtomicBool::new(config.profiling.nvtx_ranges)),
        })
    }

    /// Ends the epoch in the order its parts depend on one another:
    ///
    /// 1. every scheduler is told to shut down, which ends every request it holds as aborted
    ///    and stops it once the copies its workers hold and its stores to the host have ended,
    ///    the workers running them meanwhile; each output it sends until its channel closes goes
    ///    to `forward` with the scheduler's index, the events of those requests among them, and
    ///    its thread is joined;
    /// 2. the workers' queues close, ending the job in flight and cancelling the rest, and
    ///    their threads are joined;
    /// 3. the peer links close: the scheduler node sends every peer the epoch's end and waits,
    ///    within [`PEER_CLOSE`](crate::executor::peers::PEER_CLOSE), until each closed its
    ///    connection, which a peer does last in its own close (step 6), so no daemon ends a peer
    ///    while its close runs (the scheduler node's exit is what ends the epoch's processes on
    ///    every host); a peer's threads that serve the link, the one that runs the scheduler
    ///    node's operations among them, end here and it keeps the connection;
    /// 4. the session ends ([`Engine::new`]'s `session`), the workers having stopped;
    /// 5. the devices' primary contexts are reset, which releases the driver state the process
    ///    created, when the engine's workers served on devices and nothing else holds the
    ///    owners of their storage or their streams (`docs/architecture.md`, the orderly close);
    /// 6. on a peer, the connection the scheduler node closed is closed, which ends the scheduler
    ///    node's wait of step 3.
    ///
    /// A reset leaves every handle of a context's objects dangling, so every owner of device
    /// state the engine holds ends before it: the counters and the engine's handles of the
    /// streams they record go with step 1, the workers' and the binding's with step 2. Every
    /// field is named below, so a field added to the engine is placed in this order too.
    ///
    /// The caller makes no use of a device afterwards: this is the main process's last.
    ///
    /// # Errors
    ///
    /// The first failure: a scheduler or a worker thread that panicked, the session's end, or
    /// a context's reset. Every step runs whatever an earlier one returned.
    pub fn close(self, mut forward: impl FnMut(usize, Output)) -> Result<()> {
        let Self {
            schedulers,
            workers,
            groups,
            binding,
            head,
            peer_hosts,
            remotes,
            upstream,
            liveness,
            session,
            counters,
            streams,
            markers,
            peer_modules,
            sanitizer_member,
            // What holds no device state: bounds, step values, stamps and descriptions.
            limits: _,
            capacities: _,
            ceilings: _,
            graphs: _,
            tuning: _,
            max_running_requests: _,
            served: _,
            numerics: _,
            shares_regions: _,
            relist_predecessor: _,
            transfers: _,
            early_sanitizer,
            probing: _,
            kernel_records: _,
            nvtx_ranges: _,
        } = self;
        let mut result: Result<()> = Ok(());

        if let Some((sanitizer, _)) = early_sanitizer {
            sanitizer.close();
        }

        // A peer's member of the scheduler node's sanitizer is a process of its own on this
        // host's devices: it ends, reaped and its NCCL files removed, before the workers close.
        if let Some(member) = sanitizer_member {
            member.close();
        }

        // A scheduler holds a sender to its own channel through its executor's waiters, so its
        // loop ends at `Shutdown`, not when this side's sender goes.
        for scheduler in &schedulers {
            let _ = scheduler.inbox.send(Message::Shutdown);
        }
        for (index, scheduler) in schedulers.into_iter().enumerate() {
            for output in &scheduler.outputs {
                forward(index, output);
            }
            if scheduler.thread.join().is_err() {
                result = result.and(Err(anyhow::anyhow!("scheduler {index} panicked")));
            }
        }
        // The counters record the streams the workers issue on, and stop before they close. The
        // engine's handles of those streams go with them: each stream is destroyed with its last
        // handle, the rank's that issues on it, which the worker's close ends below. A handle a
        // job still holds would outlive the reset, which then waits for the process's exit.
        drop(service::lock(&counters).take());
        let streams_released = Arc::into_inner(streams).is_some();

        // A worker's thread holds its runners, and an expert union's runners reach the other
        // members' workers: every queue closes before any worker is joined.
        let devices = workers.iter().any(|worker| worker.device().is_some());
        for worker in &workers {
            worker.close_queue();
        }
        drop(groups);
        for worker in workers {
            match Arc::into_inner(worker) {
                Some(worker) => {
                    if let Err(error) = worker.close() {
                        result = result.and(Err(error.into()));
                    }
                }
                None => tracing::warn!(
                    "a worker is still held after the engine closed; its thread ends when the \
                     last holder drops it"
                ),
            }
        }
        // Every peer is told first, so the peers' closes run together and the wait is for the
        // slowest of them.
        for remote in &remotes {
            remote.end_epoch(crate::executor::peers::PEER_CLOSE);
        }
        for remote in &remotes {
            remote.close();
        }
        if let Some(peer_modules) = &peer_modules {
            peer_modules.close();
        }
        if let Some(upstream) = &upstream {
            upstream.close();
        }
        drop((remotes, liveness, peer_modules));
        // Release GPU marker buffers and loaded marker images once workers have dropped their
        // `Graphs` / `StreamGuard`s and before primary contexts are flushed or reset.
        drop(markers);

        // When running under `EngineHost` (`has_runtime()`), sibling epoch slots may still own
        // active device streams and pooled slabs on the shared `DeviceRuntime`, so only standalone
        // (non-hosted) engines enter `begin_discard` or `PrimaryContext::reset_all` here. Under
        // `EngineHost`, final runtime shutdown and `reset_devices_on_exit` occur strictly when the
        // last active slot exits.
        let hosted = crate::process::control::host::has_runtime();
        if devices && !hosted {
            platform::reclaim::begin_discard();
        }
        // The weight binding holds the owners of every rank's device storage; a peer's
        // operations thread held it until its link closed.
        let binding_refs = Arc::strong_count(&binding);
        let binding_released = Arc::into_inner(binding).is_some();
        let released = binding_released && streams_released;
        // Under `EngineHost`, flush deferred CUDA unmaps (`WeightStore`, `KvStorage`, `GraphPool`)
        // synchronously before returning `Stopped` so retired GPU pages and Storage Server
        // reservations leave the device deterministically before the next epoch starts.
        if devices && hosted {
            let _ = platform::reclaim::flush();
        }

        result = result.and(session().context("ending the session with the buffer pool"));
        drop((head, peer_hosts));

        if devices && released && !hosted {
            // SAFETY: the engine's workers are joined and the owners of their devices' storage
            // released above; the main process makes no use of a device after its engine's close,
            // which is its last step, and no other thread of it issues on one.
            let reset = unsafe { platform::PrimaryContext::reset_all() };
            result = result.and(reset.map(drop).context("resetting the devices' contexts"));
        } else if devices && !released {
            tracing::warn!(
                hosted,
                binding_released,
                binding_refs,
                streams_released,
                "the weight binding or a stream is still held after the engine closed"
            );
        }

        // A peer's last step: the connection's close tells the scheduler node its close ended.
        drop(upstream);
        result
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
    launch: &EngineArgs,
    storage: &crate::storage::client::StorageLaunch,
    (schedule, slices): Loading,
    liveness: Arc<Liveness>,
    (store, egress): (Arc<crate::stats::Store>, Arc<dyn registry::Egress>),
) -> Result<Engine> {
    // Standalone tests calling `start` outside `EngineHost` enter an isolated `SourceScope` here
    // so `modules::kernels::{serve, start}` never touch a process-global fallback.
    let _standalone_scope = ops::current_scope().is_none().then(|| {
        let mut ctx = crate::process::control::host::SlotContext::current();
        ctx.source_scope = Some(ops::SourceScope::new());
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
        launch
            .devices
            .iter()
            .filter_map(|&ordinal| i32::try_from(ordinal).ok())
            .map(|ordinal| {
                std::thread::Builder::new()
                    .name(format!("cuda-ctx-preload-{ordinal}"))
                    .spawn(move || platform::PrimaryContext::retain(DeviceId(ordinal)))
            })
            .collect::<std::io::Result<Vec<_>>>()
            .context("spawning CUDA primary context preload threads")?
    };

    // The compile environment of the executable's sysroot is brought to its lock while the
    // packages' modules build: a sysroot the host has not served before (an image's first
    // epoch) runs `uv sync` and describes its toolchain, seconds the start would otherwise
    // wait for after the builds. Co-resident subsequent epoch slots in the same `EngineHost`
    // reuse the already-initialized `Compiler` directly with zero `uv sync`.
    let environment = (!meta && crate::modules::kernels::compiler().is_none())
        .then(crate::modules::kernels::Syncing::spawn)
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
        None => crate::modules::kernels::environment(),
    })?;

    // CUPTI accepts one subscriber per process, and what it observes begins at the subscription,
    // so a process that serves on devices subscribes before it loads a module; one whose counters
    // are switched off kept CUPTI unloaded as it started.
    if !meta && launch.engine_config.profiling.counters {
        crate::profiling::counters::subscribe();
    }

    // The epoch's other main processes, before any rank loads: the ranks' host group and their
    // communicators span every host, so each process must know the others are there first.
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
    let packages = (
        &launch.engine_config.builtins,
        launch.engine_config.package.as_ref(),
    );
    let drafter = super::ranks::drafter_identity(
        launch.engine_config.speculative.num_draft_tokens,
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
            launch,
            storage,
            (&model_runner, ranks),
            (channel, numerics),
            liveness,
            (store, egress, nvtx_ranges, kernel_records),
        );
    }

    // The session, opened before the ranks map memory: its device KV regions state no segment.
    // From the response on, the layout states each region numbered as the buffer pool holds it: a
    // region an earlier epoch named keeps that epoch's numbering. The session is this engine's,
    // named by its launch generation: a standby opens its own beside the serving engine's, of the
    // same epoch, and maps the regions both name.
    let head = StorageClient::connect_head(
        Path::new(&storage.socket),
        &launch.deployment,
        launch.epoch,
        launch.engine,
        storage.claim,
    )?;
    // An epoch update's target holds the transfer contexts of its own and its predecessor's GPUs
    // from here, its weights loaded, until its predecessor's storage is retired: they start
    // while it prepares, not at the switch's first import (`epoch::Transfers`).
    let transfers = match beside(launch) {
        Some(predecessor) => epoch::open_transfers(&head, predecessor)?,
        None => None,
    };
    let pairs = head.open(layout(launch, &ranks)?)?;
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
        let (probing, markers) =
            instrument(launch, &model_runner, compiler.as_deref(), &store, &egress)?;
        (Some(probing), markers)
    } else {
        (None, None)
    };
    let host_parts = Arc::new(crate::storage::pool::host_pages::HostParts::default());
    let mut created = open_ranks_with(&mut ranks, &open, &opened, markers.as_ref(), &store)?;
    bind(&mut ranks, &open, &opened, Placing::Here, &host_parts)?;

    let registers = |group: GroupId| head.completed_registers(group, &pairs);
    let (route, workers) = spawn_with(
        &mut ranks,
        (&open, &opened),
        &registers,
        remotes.clone(),
        markers.clone(),
        Arc::clone(&nvtx_ranges),
    )?;
    // Until the engine holds the workers, a failure of the start closes all their queues before
    // any worker is joined: an expert union's workers end together (`Closing`).
    let closing = crate::worker::Closing::new(&workers);

    // A peer's ranks warm up at once with these: the captures of a group's ranks reach its
    // collectives together. Both head and peers derive the exact same foreground warmup profile
    // from `launch.predecessor`.
    warm_up(&workers, warmup_profile(launch))?;

    // What every peer's ranks hold, once they are warm: their segments are granted with these
    // ranks', and where their units lie is stated at this host's buffer pool for them.
    let mut stated_by_peers = Vec::new();
    for (rank, response) in responses {
        let (endpoint, theirs, places, capacities) = placed(rank, &response)?;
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
    for (region, segments) in &created {
        head.grant(region, segments)?;
    }

    // What fills each share last, settled from the warm processes: the slots a media group
    // keeps, the segments of each KV region the quotas hold beside the warm processes, each
    // rank's warm process in its GPU's quota, and what a predecessor's drain freed meanwhile or
    // a relaunch's quota holds past the memory its lost predecessor left, here and on every
    // peer. A standby commits nothing until it is promoted. A peer kept its media groups' slots
    // before it responded.
    let binding = weight_binding(
        launch,
        &model_runner,
        &ranks,
        &workers,
        remotes.clone(),
        host_parts,
    )?;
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
    if !standby(launch) {
        epoch::settle_warm(&head, &binding, arena)?;
    } else {
        epoch::sync_mapped_tables(&head, &binding)?;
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
    // and after an update abandoned before its switch: the target's process then ends unpromoted,
    // and the Storage Server closes its session once the process has exited.
    // A lend of this host's schedulers names this host's Storage Server, at which an importing
    // replica of another host borrows it.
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
    engine.workers = workers;
    engine.groups = Some(route);
    engine.binding = binding;
    engine.counters = Arc::new(Mutex::new(counters));
    engine.streams = Arc::new(streams);
    engine.head = Some(head);
    engine.shares_regions = shares_regions;
    engine.relist_predecessor = Arc::new(Mutex::new(relist_predecessor));
    engine.transfers = Arc::new(Mutex::new(transfers));
    engine.early_sanitizer = early_sanitized;
    engine.markers = markers;
    engine.kernel_records = kernel_records;
    engine.nvtx_ranges = nvtx_ranges;
    if !remotes.is_empty() {
        engine.liveness = Some(liveness);
    }
    engine.remotes = remotes.into_iter().map(|(_, remote)| remote).collect();
    Ok(engine)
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

/// The response of the peer whose ranks start at `rank` to the relayed session: its Storage
/// Server's endpoint, the segments its ranks created, where their units lie, and what they serve.
/// The peer responds once its ranks are open, bound, spawned and warm; its link fails the wait if
/// the peer's process exits or its host stops responding meanwhile.
///
/// # Errors
///
/// When the peer fails its start, or its link is lost.
fn placed(rank: u32, response: &PendingResponse) -> Result<Placed> {
    let responded = response
        .recv()
        .map_err(|_| anyhow::anyhow!("rank {rank}'s main process link ended before it responded"))?
        .map_err(|reason| {
            anyhow::anyhow!("rank {rank}'s main process failed to start: {reason}")
        })?;
    match responded {
        MainProcessResponse::Placed {
            endpoint,
            created,
            places,
            capacities,
        } => Ok((endpoint, created, places, capacities)),
        other => bail!(
            "rank {rank}'s main process responded to the session with {:?}",
            other.kind()
        ),
    }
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

/// Starts this process as a peer of its epoch's scheduler node, over `channel`, its registered
/// connection, once its ranks (`ranks`, of `model_runner`) loaded (module documentation): it
/// reads the session the scheduler node relays, opens the session's host regions at its own
/// host's Storage Server (`storage`), opens, binds, spawns and warms its ranks over the relayed
/// session, responds with what they hold, and serves the scheduler node's jobs and operations,
/// among them the reservation of its ranks' warm processes and the segments their quotas then
/// hold, which the scheduler node's start asks for once every rank is warm.
///
/// The engine of a peer holds no scheduler and no session head: the scheduler node's schedulers
/// drive its ranks, and its `session` closes the host regions' session at its host. It holds
/// `numerics`, what its kernels compute with, as the generation its updates keep.
///
/// # Errors
///
/// As [`start`]'s steps, or a session that does not arrive.
fn start_peer(
    launch: &EngineArgs,
    storage: &StorageLaunch,
    (model_runner, mut ranks): (&ModelRunner, Vec<LoadedRank>),
    (mut channel, numerics): (service::Connection, Numerics),
    liveness: Arc<Liveness>,
    (store, egress, nvtx_ranges, kernel_records): (
        Arc<crate::stats::Store>,
        Arc<dyn registry::Egress>,
        Arc<AtomicBool>,
        Arc<crate::profiling::kernel_records::KernelRecords>,
    ),
) -> Result<Engine> {
    let (id, open, opened) = crate::executor::peers::session(&mut channel)?;

    // The parts of the session's host regions lie on this host, created by its Storage Server,
    // which follows the epoch's processes for the session's close as for any session.
    let hosts = StorageClient::connect_head(
        Path::new(&storage.socket),
        &launch.deployment,
        launch.epoch,
        launch.engine,
        storage.claim,
    )?;
    hosts.open_hosts(&open)?;

    // What attaches to the graphs precedes opening ranks and spawning workers, as on the scheduler
    // node.
    let (probing, markers) = if launch.engine_config.device.device != DeviceKind::Meta {
        let (probing, markers) = instrument(
            launch,
            model_runner,
            crate::modules::kernels::compiler(),
            &store,
            &egress,
        )?;
        (Some(probing), markers)
    } else {
        (None, None)
    };
    let host_parts = Arc::new(crate::storage::pool::host_pages::HostParts::default());
    let created = open_ranks_with(&mut ranks, &open, &opened, markers.as_ref(), &store)?;
    // The scheduler node states where the ranks keep their units at its own host's buffer pool,
    // naming this host's Storage Server.
    let endpoint = storage.tcp.clone().unwrap_or_default();
    let places = bind(
        &mut ranks,
        &open,
        &opened,
        Placing::Head(&endpoint),
        &host_parts,
    )?;

    // A peer holds no queue pair: its ended sequences reach the scheduler node over its link.
    let (route, workers) = spawn_with(
        &mut ranks,
        (&open, &opened),
        &|_| Ok(Vec::new()),
        Vec::new(),
        markers.clone(),
        Arc::clone(&nvtx_ranges),
    )?;
    // Until the engine holds the workers, a failure of the start closes all their queues before
    // any worker is joined: an expert union's workers end together (`Closing`).
    let closing = crate::worker::Closing::new(&workers);
    warm_up(&workers, warmup_profile(launch))?;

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

    let mut capacities = capacities(&ranks, &open, (&[], Vec::new()))?;
    served(&mut capacities, (&ranks, &workers), &open)?;
    let binding = weight_binding(
        launch,
        model_runner,
        &ranks,
        &workers,
        Vec::new(),
        host_parts,
    )?;
    // The first rank this peer holds orders its member among the sandbox's others.
    let first_rank = ranks
        .iter()
        .map(|rank| rank.model_runner.rank())
        .min()
        .context("a peer holds no rank")?;
    drop(ranks);

    let placed = MainProcessResponse::Placed {
        endpoint,
        created,
        places,
        capacities: capacities.clone(),
    };
    channel
        .deliver(&FromPeer {
            id,
            response: placed,
        })
        .context("responding to the scheduler node's session")?;

    let peer_modules = Arc::new(super::super::updates::generation::PeerModules::default());
    // A peer runs no scheduler: its step values are the launch's until the scheduler node relays
    // a revision's, which its control thread takes (its watchdog's bound, its report period, its
    // NVTX ranges).
    let tuning = Arc::new(ArcSwap::from_pointee(Tuning::of(
        &launch.engine_config,
        launch.revision,
    )));
    // The scheduler node's sanitizer holds this host's ranks in a member the peer starts
    // and ends as the scheduler node asks.
    let sanitizer_member = Arc::new(SanitizerMember::new(
        launch.clone(),
        storage.clone(),
        first_rank,
    ));
    let operate = operations::operator(
        (Arc::clone(&binding), workers.clone()),
        (
            Arc::clone(&peer_modules),
            Arc::clone(&sanitizer_member),
            hosts.clone(),
        ),
        Arc::clone(&tuning),
        (
            Arc::clone(&nvtx_ranges),
            Arc::clone(&kernel_records),
            probing.clone(),
        ),
        launch.engine_config.builder.timeout,
    );
    let upstream = Upstream::serve(channel, Arc::clone(&route), Arc::clone(&liveness), operate)?;

    let peer_hosts = hosts.clone();
    let session: Box<dyn FnOnce() -> Result<()> + Send> = Box::new(move || hosts.close());
    let ceilings = ceilings(capacities.iter().map(|(_, capacity)| capacity));
    let limits = launch.engine_config.model.generation_limits.clone();
    // A peer runs no scheduler, whose limits a generation would move: its own are the launch's.
    let graphs = super::shapes::Bounds::of(
        capacities.clone(),
        ceilings,
        limits.clone(),
        (
            SchedulerConfig::of(
                &launch.engine_config,
                launch.engine_config.scheduler.max_batch.get(),
                step_budget(&launch.engine_config, &ceilings),
            ),
            None,
        ),
    )
    .scheduling;
    closing.release();
    Ok(Engine {
        schedulers: Vec::new(),
        limits,
        capacities,
        ceilings,
        graphs,
        tuning,
        // A peer runs no scheduler: the scheduler node serves the deployment's requests within
        // its ranks' slots, and the peer states the launch's bound.
        max_running_requests: launch.engine_config.max_running_requests.get(),
        served: Arc::new(Generations::new(FIRST_GENERATION, FIRST_GENERATION)),
        numerics,
        session,
        workers,
        groups: Some(route),
        binding,
        head: None,
        peer_hosts: Some(peer_hosts),
        shares_regions: None,
        relist_predecessor: Arc::new(Mutex::new(None)),
        transfers: Arc::new(Mutex::new(None)),
        early_sanitizer: None,
        remotes: Vec::new(),
        upstream: Some(upstream),
        peer_modules: Some(peer_modules),
        sanitizer_member: Some(sanitizer_member),
        liveness: Some(liveness),
        counters: Arc::new(Mutex::new(counters)),
        streams: Arc::new(streams),
        probing,
        markers,
        kernel_records,
        nvtx_ranges,
    })
}

/// Derives the foreground startup warmup profile from `launch`: cold starts warm greedy tiers
/// with parallel capture threads, while co-resident replacements bound decode/verify tiers to the
/// predecessor's observed concurrency and warm sampled/output graphs only when the predecessor
/// served sampled or logprobs traffic.
fn warmup_profile(launch: &EngineArgs) -> crate::runner::buckets::WarmupProfile {
    match &launch.predecessor {
        None => crate::runner::buckets::WarmupProfile::Cold,
        Some(predecessor) => crate::runner::buckets::WarmupProfile::Replace {
            warm_sampled: predecessor.warm_sampled,
            active_rows: predecessor.active_rows,
        },
    }
}

/// Captures every bucket of every worker's runners, each worker's on its capture thread, and
/// waits for each. Every bucket was planned by its rank's load before any worker started
/// (`crate::process::ranks::load`): a first use of a kernel, and a plan a native module builds
/// for a shape, waits for its device under a lock of the whole process, so each happened while
/// no capture of the process was open, and the warm-up only captures.
///
/// The start creates only the fewest segments of each KV region before the warm-up
/// (`ModelRunner::divide`), so what the warm-up and the graphs' instantiation add to a process
/// (instantiated graphs, the libraries' state) lies in quota the cache has not taken, and the
/// rest of the cache is created once the graphs are instantiated
/// (`WeightBinding::instantiate_graphs`, `epoch::create_fitting`). Where other deployments'
/// storage or other processes hold the device's memory, a warm-up allocation fails, and so does
/// the start: the failure names the bytes the device had free as the warm-up began.
///
/// # Errors
///
/// The first worker whose warm-up failed or was cancelled.
fn warm_up(workers: &[Arc<Worker>], profile: crate::runner::buckets::WarmupProfile) -> Result<()> {
    // What each worker's device has free as the warm-up begins: the room its growth has.
    let free: Vec<Option<(i32, u64)>> = workers
        .iter()
        .map(|worker| {
            let device = worker.device()?;
            let free = device.memory_info().ok()?.free;
            Some((device.0, free))
        })
        .collect();
    let began = std::time::Instant::now();
    let submissions: Vec<_> = workers
        .iter()
        .map(|worker| worker.warm_up(profile))
        .collect();

    for (index, submission) in submissions.into_iter().enumerate() {
        match submission?.wait() {
            Status::Success(_) => {}
            Status::Failed(fault) => match free.get(index).copied().flatten() {
                Some((device, free)) => bail!(
                    "rank {index}'s warm-up failed: {fault}; the warm-up grows the process beside \
                     the storage the deployment's quota holds, into device {device}'s memory \
                     outside the quota, of which {free} bytes were free as it began"
                ),
                None => bail!("rank {index}'s warm-up failed: {fault}"),
            },
            Status::Cancelled => bail!("rank {index}'s warm-up was cancelled"),
        }
    }
    tracing::info!(
        workers = workers.len(),
        elapsed_ms = began.elapsed().as_millis() as u64,
        "every worker captured its buckets"
    );

    Ok(())
}

/// The weight binding over `ranks`, each served by its worker of `workers`, and the ranks of the
/// peers behind `remotes`: what the engine changes of the ranks' storages, and how it loads the
/// model the launch serves again.
fn weight_binding(
    launch: &EngineArgs,
    model_runner: &ModelRunner,
    ranks: &[LoadedRank],
    workers: &[Arc<Worker>],
    remotes: Vec<(Vec<GroupId>, Arc<Remote>)>,
    host_parts: Arc<crate::storage::pool::host_pages::HostParts>,
) -> Result<Arc<WeightBinding>> {
    let mut served = Vec::with_capacity(ranks.len());
    for (rank, worker) in ranks.iter().zip(workers) {
        if let Some(rank) = rank.data_rank(worker)? {
            served.push(rank);
        }
    }

    let target = LoadTarget::of(&launch.engine_config, model_runner.experts());
    Ok(Arc::new(
        WeightBinding::new(served, target, remotes)
            .with_host_parts(host_parts)
            .defer_cold_warmup(launch.predecessor.is_some()),
    ))
}

/// Installs the probe points of the devices `model_runner` serves, after setting the NVTX
/// ranges' switch as `profiling_config.nvtx_ranges` states and starting the engine's probe
/// runtime over the launch's built-in packages and deployment's package: the range markers on every device, with their modules
/// compiled through `compiler`, the compile cache of the devices, placing in the first
/// generation's graphs the device functions the packages' probes attach to
/// (`crate::probes::device`); and the counters' record of each graph launch as a whole, in which
/// the executables are then instantiated ([`crate::profiling::counters::record_whole_graphs`]).
///
/// Called before the ranks' workers start and capture the warm-up's graphs.
///
/// # Errors
///
/// A marker module that does not compile or load, or a device that cannot hold the markers'
/// buffers.
fn instrument(
    launch: &EngineArgs,
    model_runner: &ModelRunner,
    compiler: Option<&crate::modules::kernels::Compiler>,
    store: &Arc<crate::stats::Store>,
    egress: &Arc<dyn registry::Egress>,
) -> Result<(
    Arc<crate::probes::Probing>,
    Option<Arc<crate::profiling::markers::Markers>>,
)> {
    let (builtins, package) = (
        &launch.engine_config.builtins,
        launch.engine_config.package.as_ref(),
    );
    let probing = Arc::new(crate::probes::Probing::start(
        builtins,
        package,
        Arc::clone(store),
        Arc::clone(egress),
    ));

    // A start of no device places no stamp, so its graphs carry none.
    let markers = if let Some(compiler) = compiler
        && let Some(kernels) = model_runner.compile_range_markers(
            compiler,
            &crate::modules::sources(builtins, package, None)
                .context("reading the range markers' kernel sources")?,
        )? {
        let sink_probing = Arc::clone(&probing);
        let markers = crate::profiling::markers::Markers::new(
            kernels,
            Arc::new(move |closed| sink_probing.close(closed)),
        )
        .context("installing the range markers")?;
        markers.place(0, probing.device(builtins, package));
        Some(markers)
    } else {
        None
    };

    crate::profiling::counters::record_whole_graphs();
    Ok((probing, markers))
}

/// The session's numbers of the worker groups `groups` (numbered as `numbers`) that hold a rank on
/// the host of the deployment's rank `rank`: the groups a peer link whose ranks start at `rank`
/// serves ranks of.
///
/// # Errors
///
/// A rank the deployment's groups do not place.
fn held_groups(
    groups: &[WorkerGroupConfig],
    numbers: &[GroupId],
    rank: u32,
) -> Result<Vec<GroupId>> {
    let (group, position) = WorkerGroupConfig::member_rank(groups, rank as usize)
        .with_context(|| format!("the deployment's worker groups place no rank {rank}"))?;
    let host = &groups[group].ranks[position].host;

    Ok(groups
        .iter()
        .zip(numbers)
        .filter(|(group, _)| group.ranks.iter().any(|placed| placed.host == *host))
        .map(|(_, number)| *number)
        .collect())
}

/// The channels to the epoch's other main processes, as [`meet`] opened them.
enum Links {
    /// This process holds every rank of its group.
    Alone,
    /// The scheduler node's: every peer's registered channel, by the first rank it serves.
    Accepted(Vec<(u32, service::Connection)>),
    /// A peer's: its channel to the scheduler node.
    Registered(service::Connection),
}

/// Meets the epoch's other main processes the launch names: the scheduler node accepts every
/// peer's registration on the listener it inherited, and a peer connects to it and registers,
/// each within the epoch's join bound (`worker_config.join_timeout`). Returns where the group's
/// ranks form their host group, and the channels.
///
/// # Errors
///
/// Fails when a peer does not register in time, or registers for another epoch or build.
fn meet(launch: &EngineArgs) -> Result<(Meeting, Links)> {
    let Some(world) = &launch.world else {
        return Ok((Meeting::Local, Links::Alone));
    };
    let join = launch.engine_config.worker.join_timeout;
    let rendezvous = |listener| {
        Meeting::World(Rendezvous {
            listener,
            endpoint: world.store.clone(),
            epoch: world.scheduler,
            formation: SERVING,
            timeout: join,
        })
    };
    match world.inherited {
        Some(inherited) => {
            // SAFETY: the daemon reserved both sockets for this process and its supervisor
            // placed them at these descriptors (`Spawn::inherit`); nothing else in the process
            // owns them.
            let (channel, store) = unsafe {
                (
                    <std::net::TcpListener as std::os::fd::FromRawFd>::from_raw_fd(
                        inherited.channel,
                    ),
                    <std::net::TcpListener as std::os::fd::FromRawFd>::from_raw_fd(inherited.store),
                )
            };
            let listener = service::Listener::from_tcp(channel)
                .context("taking the peer listener this process inherited")?;
            tracing::info!(
                peers = world.peers,
                channel = %world.channel,
                "awaiting the epoch's peer main processes"
            );
            let accepted = crate::executor::peers::accept(
                &listener,
                world.peers as usize,
                launch.engine,
                join,
            )?;
            Ok((rendezvous(Some(store)), Links::Accepted(accepted)))
        }
        None => {
            let channel = crate::executor::peers::register(
                &world.channel,
                launch.rank,
                world.scheduler,
                join,
            )?;
            tracing::info!(
                rank = launch.rank,
                scheduler = %world.channel,
                "registered with the epoch's scheduler node"
            );
            Ok((rendezvous(None), Links::Registered(channel)))
        }
    }
}

#[cfg(test)]
mod tests;
