//! A serving engine's generation update:
//! the jobs that make the next generation of kernel modules and of the deployment's schedule
//! ready beside the serving one, switch to it at one batch boundary, and end its trial in a commit
//! or a rollback.
//!
//! The engine numbers its generations; the workers hold
//! each device's generation of kernels (`ops::Generation`): the one that serves and, during an
//! update, the one prepared beside it or kept through the trial, with the graphs of each. The
//! schedulers hold the schedule (`hlse::schedule::Schedule`, through a registry of the built-in
//! package and the deployment's module), and the one a switch replaced until the commit.
//!
//! - **Prepare**: [`kernels`]
//!   compiles and loads the modules the generation's launch tables name that the serving one
//!   lacks and has every worker hand the buckets whose kernels changed to its capture thread,
//!   which captures them while the worker serves; [`schedule`] builds the deployment's module and
//!   registers it once, so that a module that fails fails the preparation and not the switch.
//!   The generation was verified before any of this in the engine's on-demand sanitizer
//!   (`crate::process::sanitizer`), which judges its outputs against the serving ones. Serving is
//!   untouched, and [`discard`] gives back what a preparation built.
//! - **Switch**: [`switch`]: the schedule and the batches' stamps at one boundary of every
//!   scheduler, then the hottest group of the buckets the generation captures again as soon as
//!   every rank installed it, then the kernels whole: the trial begins there. The other groups
//!   switch during the trial, each as soon as every rank installed it ([`Switching`]); until
//!   then the kept generation serves them.
//! - **Trial**: [`commit`] waits for the last group, then releases the kept generation after its
//!   last batch; [`rollback`] serves the kept generation again from one boundary.
//!
//! A generation of other modules (the deployment's package or the built-in packages at another
//! digest, `proto::config::GraphOptions::package` and `builtins`) of a causal language model
//! keeps every runner's shape: its model loads over the serving weights
//! (`WeightBinding::load_models`), every worker profiles its runners' buckets with it over their
//! regions at once ([`profile`], `Worker::profile`), and only the buckets whose launches it
//! changes (the kernels an entry names, the grid and every argument a launch takes,
//! `ops::fingerprint`) are captured again beside the serving graphs; every other bucket keeps
//! its graph.
//!
//! A generation of other graph options (the buckets, the candidates, the drafts, the acceptance
//! rule its model opens with) shapes the runners otherwise, and so does one of other modules
//! whose forwards outgrow a runner's region or its input slots, or of a video pipeline's modules:
//! [`kernels`] measures every runner's shape under them (`Worker::measure`, every worker at once),
//! compiles and loads the modules their buckets launch beside the serving ones, makes the room
//! their graphs and storage take beside what serves, maps a region for a
//! shape whose peak the runner's region does not hold, and has every worker prepare the shapes,
//! whose every bucket its capture thread captures. Such a generation switches whole, at the
//! boundary its schedule switches at, with every scheduler's limits ([`Message::SetGraphs`]); a
//! request's recurrent state is blocks of the cache's pool, which every shape addresses alike.
//! Its commit releases the regions it replaced, and its rollback the ones it mapped.
//!
//! The ranks of the epoch's peers switch, commit and roll back with this process's, in the order
//! of every group's jobs, through the node's route (`Route::switch`); each peer prepares from its
//! own daemon's command, and the switch waits until every rank, a peer's included, installed the
//! buckets it moves first ([`ready_first`]).

mod switch;
pub(crate) use switch::{
    Failed, Switching, commit, discard, prepare_schedules, ready_first, reclaim_at_boundary,
    reclaim_local, rollback, schedule, swap_schedule, switch,
};

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::{Arc, Condvar, Mutex};
use std::time::Instant;

use crate::worker::completion::{Status, Submission};
use anyhow::{Context as _, Result, anyhow, bail};
use crossbeam_channel::Sender;
use service::lock;

use crate::runner::model::Model;
use crate::runner::{GraphOptions, RunnerId};
use crate::worker::{Change, Measured, Profiled, Replacement, Reshape, Worker};
use ops::LaunchRecord;
use platform::private::{NvmlPresence, PrivateReservation};

use crate::executor::Route;
use crate::process::topology::binding::WeightBinding;
use platform::Background;

/// Runs a job inside one batch boundary of every scheduler, with no batch in flight.
pub(crate) type Boundary<'a> = &'a dyn Fn(BoundaryJob) -> Result<()>;

/// Gives back the epoch's own KV cache tail until each device (by GPU UUID) has room in its
/// quota for the bytes there (`EpochLoop::own_room`), its running requests giving way to the
/// host where they hold it, or refuses with the exact shortfall.
pub(crate) type OwnRoom<'a> = &'a dyn Fn(BTreeMap<[u8; 16], u64>) -> Result<()>;

/// Each worker's runners' shapes under a generation's graph options, in the workers' order
/// ([`Worker::measure`]); empty for a generation of the serving options.
pub(crate) type Shapes = Vec<Vec<Option<Measured>>>;

/// Work a generation's preparation hands to the batch boundary of every scheduler (module loads
/// and peer preparation), run there on a thread that holds the background capability.
pub(crate) type BoundaryJob = Box<dyn FnOnce(&Background) -> Result<()> + Send>;

/// A generation's graph options where they differ from the serving ones: as the daemon states
/// them, which every peer's process is told with what it measures, and as this process's runners
/// take them, of the deployment's buckets bounds (`crate::process::topology::shapes::runner_options`).
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Options {
    pub(crate) stated: proto::config::GraphOptions,
    pub(crate) runners: GraphOptions,
    /// Whether the options shape the runners otherwise than the serving ones: other buckets
    /// (`cuda_graph`), candidates (`max_logprobs`), drafts (`num_speculative_tokens`) or acceptance
    /// rule (`rejection_sample_method`, `synthetic_acceptance_length`), which the model reads
    /// when it opens. Options that differ only in their modules keep every runner's shape while
    /// the generation's model computes in it ([`kernels`]).
    pub(crate) reshapes: bool,
    /// Whether CUPTI samples the graphs' program counters otherwise than for the serving ones,
    /// so every bucket of every runner is captured again.
    pub(crate) recapture: bool,
    /// The graph options the serving generation was prepared with: whether the generation's
    /// modules are the serving ones byte for byte decides whether it computes the serving model
    /// with other kernel sources ([`Plan::Sources`]).
    pub(crate) serving: proto::config::GraphOptions,
}

/// How a generation changes what each worker's runners compute beside their kernels, as its
/// staging found it ([`kernels`]).
enum Plan {
    /// Kernels alone: modules the serving generation lacks, or other probe points.
    Kernels,
    /// Other shapes, measured on every worker ([`Shapes`]).
    Shapes(Shapes),
    /// Another model over the serving shapes: each worker's model, loaded over its rank's
    /// serving weights, and its runners profiled with it.
    Model(Vec<Option<Model>>, Vec<Vec<Option<Profiled>>>),
    /// The serving model with other kernel sources: the generation's modules are the serving
    /// ones byte for byte, and a kernel source is data a module only names by path, so every
    /// bucket's forward makes the launches its serving graph holds, with the keys of the modules
    /// compiled from a changed source replaced (`ops::Generation::replaced`, the serving key
    /// mapped to the generation's). Nothing is loaded, profiled or measured: the replaced keys
    /// are compiled and loaded, and each graph that launches them is copied with its kernel
    /// nodes launching the new modules ([`Change::Sources`]).
    Sources {
        replaced: Arc<BTreeMap<builder::Key, builder::Key>>,
        /// Catalog pins keeping every replaced key's compile request alive from [`sourced`]
        /// through [`stage_modules`] even if sibling slots reclaim unused images concurrently.
        _pins: Vec<ops::compute::KernelHandle>,
    },
}

/// Prepared worker-boundary payload assembled by [`kernels`] and executed inside a single
/// quiescent batch boundary across local and peer ranks so every rank reconciles live
/// `Graphs::held()` and transitions `Steady -> Preparing` with zero batches in flight.
enum ReadyToPrepare {
    InPlace {
        held: Vec<Arc<ops::Generation>>,
        superseded: Vec<BTreeSet<builder::Key>>,
        plan: Plan,
        prepared: PreparedWorkerModules,
        sources: Option<Arc<ops::compute::Sources>>,
        recapture: bool,
    },
    Reshaped {
        nexts: Vec<Arc<ops::Generation>>,
        changes: Vec<Change>,
    },
}

/// Builds each worker's next [`ops::Generation`] from its serving generation, newly installed
/// module images, superseded module keys, and optional updated kernel sources.
fn build_nexts(
    held: &[Arc<ops::Generation>],
    installed: Vec<DeviceModules>,
    superseded: &[BTreeSet<builder::Key>],
    generation: u64,
    sources: Option<&Arc<ops::compute::Sources>>,
) -> Vec<Arc<ops::Generation>> {
    held.iter()
        .zip(installed)
        .zip(superseded)
        .map(|((kernels, modules), superseded)| {
            let next = kernels
                .next(generation)
                .without_modules(superseded)
                .with_modules(modules);
            Arc::new(match sources {
                Some(sources) => next.with_sources(Arc::clone(sources)),
                None => next,
            })
        })
        .collect()
}

/// Builds per-worker [`Change`] values for in-place generation plans (`Kernels`, `Sources`,
/// `Model`) without doing any I/O or device work.
fn build_in_place_changes(worker_count: usize, plan: Plan, recapture: bool) -> Vec<Change> {
    match plan {
        Plan::Sources { replaced, .. } => {
            let sources = Arc::new(crate::worker::Sources {
                replaced: (*replaced).clone(),
            });
            (0..worker_count)
                .map(|_| Change::Sources(Arc::clone(&sources)))
                .collect()
        }
        Plan::Model(models, profiles) => models
            .into_iter()
            .zip(profiles)
            .map(|(model, runners)| match model {
                Some(model) => Change::Model(Box::new(Replacement {
                    model,
                    runners,
                    recapture,
                })),
                None => Change::Kernels,
            })
            .collect(),
        Plan::Kernels | Plan::Shapes(_) => (0..worker_count).map(|_| Change::Kernels).collect(),
    }
}

/// Submits `worker.prepare` to every local worker and waits for every worker to enter
/// `Phase::Preparing` and hand its buckets to its capture thread.
fn submit_prepare(
    workers: &[Arc<Worker>],
    generation: u64,
    nexts: Vec<Arc<ops::Generation>>,
    changes: Vec<Change>,
) -> Result<()> {
    let submitted = nexts
        .into_iter()
        .zip(workers.iter().zip(changes))
        .map(|(next, (worker, change))| worker.prepare(next, change))
        .collect();
    ended(submitted, &format!("preparing generation {generation}"))
}

/// Executes [`ReadyToPrepare`] on the local workers inside a quiescent batch boundary, recording
/// the instant module loading completed in `loaded_at`.
fn run_local_prepare(
    background: &Background,
    workers: &[Arc<Worker>],
    generation: u64,
    compiler: Option<&'static crate::modules::kernels::Compiler>,
    ready: ReadyToPrepare,
    loaded_at: &Arc<Mutex<Option<Instant>>>,
) -> Result<()> {
    let (nexts, changes) = match ready {
        ReadyToPrepare::InPlace {
            held,
            superseded,
            plan,
            prepared,
            sources,
            recapture,
        } => {
            let installed = finish_prepared(background, compiler, prepared)?;
            *lock(loaded_at) = Some(Instant::now());
            let nexts = build_nexts(&held, installed, &superseded, generation, sources.as_ref());
            let changes = build_in_place_changes(workers.len(), plan, recapture);
            (nexts, changes)
        }
        ReadyToPrepare::Reshaped { nexts, changes } => {
            *lock(loaded_at) = Some(Instant::now());
            (nexts, changes)
        }
    };
    submit_prepare(workers, generation, nexts, changes)
}

/// Makes generation `generation` of kernels ready beside the serving one on every worker
/// (`Prepare`, the architecture documentation), and returns:
///
/// - for a generation of other graph options, the kernel sources of its packages, which every
///   generation made once it committed starts from (`crate::modules::kernels::set_slot_sources`);
/// - whether the workers' runners compute the generation in shapes of their own, as its staging
///   found ([`Plan::Shapes`]): its options shape them otherwise, or its model does not compute in
///   the serving shapes. Such a generation holds no bucket for its trial, so its switch moves the
///   schedulers and every rank at one boundary ([`switch`]).
///
/// Every call a launch table of the devices names the modules its kernel reached (`ops::call`):
/// those a device's serving generation lacks are compiled through the compile cache and loaded on
/// the device, in its own context, and every module the serving generation holds stays the same
/// loaded image, with the graphs that launch it; a module only the serving launches reach is not
/// carried into the generation ([`superseded`]), so it is released with the serving generation.
/// Each worker then begins the device's generation beside the serving one and hands its buckets to
/// its capture thread, which captures again those whose launches changed while the worker serves
/// ([`Worker::prepare`]); this returns once every worker began. A worker of no device loads
/// nothing. When the generation lacks no module, places the probes where the serving one does and
/// changes no model or shape, it changes no kernel: no worker prepares anything, and the
/// generation's switch takes no graph.
///
/// With `options`, the generation's graph options where they differ from the serving ones:
///
/// - Options of other modules alone keep every runner's shape. The generation's model is loaded
///   on every rank over the weights it serves (`WeightBinding::load_models`, the ranks at once),
///   and every worker profiles each runner's buckets with it over the runner's region at once
///   ([`profile`]): the modules their launches reach join the ones loaded, and every worker
///   prepares the generation with the model, capturing again only the buckets whose launches
///   changed. A model whose forwards do not fit a runner's region or input slots is given back,
///   and the generation reshapes the runners instead, as below.
/// - Options that reshape the runners measure every runner's shape under them first
///   ([`measure`], the workers at once): the modules its buckets launch join the ones loaded, and
///   every worker prepares its runners' shapes, whose every bucket is captured
///   ([`Worker::prepare`]). A shape whose region's peak the runner's region does not hold
///   computes in a region of its own, which `binding` maps for the generation once the room is
///   made. Before anything of the shapes is mapped on any process of the epoch, the scheduler
///   node's `room` gives back the epoch's own KV cache tail until each device of every process
///   has room for what the generation maps there ([`make_room`]), on the operations thread while
///   the schedulers serve; a peer asks the scheduler node for its room through `peer_modules`.
///
/// On an epoch over several hosts, the scheduler node takes every step of the preparation on
/// every peer in one order, whatever each process's own plan is: each peer's Phase 1 (its module
/// loads), then the room of every process, then Phase 2 (the workers' preparation), each
/// through `binding` ([`PeerModules`]).
///
/// # Errors
///
/// Options a runner cannot serve in place, a model the ranks cannot load or whose forward fails,
/// a module that does not compile or load, a region that could not be made, or a device that did
/// not prepare the generation: what was prepared is given back on every device, and serving is
/// untouched.
pub(crate) fn kernels(
    background: &Background,
    workers: &[Arc<Worker>],
    (generation, options): (u64, Option<&Options>),
    binding: &Arc<WeightBinding>,
    peer_modules: Option<&Arc<PeerModules>>,
    markers: Option<&crate::profiling::markers::Markers>,
    (boundary, room): (Boundary<'_>, OwnRoom<'_>),
) -> Result<(Option<Arc<ops::compute::Sources>>, bool)> {
    let began = Instant::now();
    let staged = stage_kernels(background, workers, (generation, options), binding, markers);
    let staged_at = began.elapsed();
    let staged = match staged {
        Ok(staged) => staged,
        Err(error) => {
            if let Some(peer_modules) = peer_modules {
                peer_modules.finish_early(generation, Err(format!("{error:#}")));
            } else {
                binding.cancel_peer_prepare(generation, &format!("{error:#}"));
            }
            return Err(error);
        }
    };

    let Some(Staged {
        held,
        superseded,
        plan,
        prepared,
        sources,
    }) = staged
    else {
        if let Some(peer_modules) = peer_modules {
            peer_modules.finish_early(generation, Ok(()));
            return Ok((None, false));
        }
        // Even when the scheduler node's own ranks lack no modules or kernel changes, a peer
        // (e.g. another pipeline stage) may need to load new modules, room for shapes of its own
        // or to prepare workers inside the scheduler node's quiescent batch boundaries.
        if binding.has_peers() {
            if binding.await_peer_modules(generation)? {
                let peer_binding = Arc::clone(binding);
                if let Err(error) = boundary(Box::new(move |_| {
                    peer_binding
                        .load_peer_modules(generation)
                        .map_err(anyhow::Error::from)
                })) {
                    binding.cancel_peer_prepare(generation, &format!("{error:#}"));
                    return Err(error);
                }
            }
            if let Err(error) = make_room(binding, None, generation, BTreeMap::new(), room) {
                binding.cancel_peer_prepare(generation, &format!("{error:#}"));
                return Err(error);
            }
            if binding.await_peer_prepare(generation)? {
                let peer_binding = Arc::clone(binding);
                if let Err(error) = boundary(Box::new(move |_| {
                    peer_binding
                        .prepare_peer_workers(generation)
                        .map_err(anyhow::Error::from)
                })) {
                    binding.cancel_peer_prepare(generation, &format!("{error:#}"));
                    return Err(error);
                }
            }
        }
        return Ok((None, false));
    };
    let reshaped = matches!(plan, Plan::Shapes(_));
    // What the staging loaded for the generation is given back with it when anything after
    // fails, so a model held for it never outlives its preparation, and any waiting peers are
    // cancelled out-of-band immediately on leader failure.
    let given_back = |error: anyhow::Error| {
        if peer_modules.is_none() {
            binding.cancel_peer_prepare(generation, &format!("{error:#}"));
        }
        if let Err(released) = binding.release_models(background, generation) {
            tracing::warn!(%released, generation, "a generation's models were not given back");
        }
        error
    };

    // Every uncached module's CUDA driver load (`cuLibraryLoadData` / `cuKernelGetFunction`) and
    // every worker's `worker.prepare` (`evict_unused()` + live `Graphs::held()` reconciliation +
    // `Steady -> Preparing`) run inside quiescent batch boundaries with zero batches or NCCL
    // collectives in flight on any rank (local or peer).
    //
    // For in-place plans (`Kernels`, `Sources`, `Model`) and cached `Shapes`, module loading and
    // worker preparation combine into a single quiescent boundary so serving pauses only once and
    // all ranks observe an identical `Graphs::held()` / `uses` snapshot. Only `Plan::Shapes` with
    // uncached open-time modules runs a separate pre-load boundary before off-boundary
    // `binding.load_models` + `make_room` + `regions`, followed by the synchronized
    // worker-prepare boundary.
    let compiler = crate::modules::kernels::compiler();
    let local_needs_load = prepared
        .iter()
        .flatten()
        .any(|(_, staged)| staged.needs_load());
    let slot_ctx = crate::process::control::host::EpochContext::current();

    let (ready, peer_phase1_pending) = match (plan, options) {
        // The measured shapes chose the modules the generation loads; the shapes are sized again
        // once those modules are loaded (`size`), so the measure's own peaks are not used here.
        (Plan::Shapes(_), Some(options)) if local_needs_load => {
            // Phase 1: load uncached open-time modules inside a boundary so `Model::open` can
            // launch them off-boundary before Phase 2 prepares the workers.
            let installed = if let Some(peer_modules) = peer_modules {
                let (tx, rx) = crossbeam_channel::bounded(1);
                let stage_ctx = slot_ctx.clone();
                let staged_result = peer_modules.stage_and_wait(
                    generation,
                    Box::new(move |background| {
                        let _slot_guard = stage_ctx.enter();
                        let loaded = finish_prepared(background, compiler, prepared)?;
                        let _ = tx.send(loaded);
                        Ok(())
                    }),
                );
                if let Err(error) = staged_result {
                    peer_modules.finish_room_early(generation, Err(format!("{error:#}")));
                    return Err(given_back(error));
                }
                match rx.recv() {
                    Ok(loaded) => loaded,
                    Err(_) => {
                        let err = anyhow!("peer module load returned no images");
                        peer_modules.finish_room_early(generation, Err(format!("{err:#}")));
                        return Err(given_back(err));
                    }
                }
            } else {
                let peers_need_load = binding
                    .await_peer_modules(generation)
                    .map_err(|error| given_back(error.into()))?;
                let (tx, rx) = crossbeam_channel::bounded(1);
                let peer_binding = peers_need_load.then(|| Arc::clone(binding));
                let load_ctx = slot_ctx.clone();
                boundary(Box::new(move |background| {
                    let _slot_guard = load_ctx.enter();
                    let loaded = match peer_binding {
                        Some(peer_binding) => std::thread::scope(|scope| {
                            let peers = load_ctx.spawn_scoped(scope, || {
                                peer_binding
                                    .load_peer_modules(generation)
                                    .map_err(anyhow::Error::from)
                            });
                            let local = finish_prepared(background, compiler, prepared);
                            let peers = peers
                                .join()
                                .map_err(|_| anyhow!("loading peer modules panicked"))?;
                            peers?;
                            local
                        })?,
                        None => finish_prepared(background, compiler, prepared)?,
                    };
                    let _ = tx.send(loaded);
                    Ok(())
                }))
                .map_err(given_back)?;
                rx.recv()
                    .map_err(|_| given_back(anyhow!("boundary module load returned no images")))?
            };
            let nexts = build_nexts(&held, installed, &superseded, generation, sources.as_ref());
            // Off-boundary weight loading, room and regions for the reshaped generation.
            let changes = prepare_shapes(
                background,
                workers,
                binding,
                peer_modules.map(Arc::as_ref),
                (generation, options),
                &nexts,
                room,
            )
            .map_err(given_back)?;
            (ReadyToPrepare::Reshaped { nexts, changes }, false)
        }
        (Plan::Shapes(_), Some(options)) => {
            // All modules for this reshaped generation are already cached in memory. Phase 1 ends
            // on every process first, since the room of every process is made at once and a peer
            // measures its shapes only once its own Phase 1 loaded what they launch: this peer
            // loads nothing there, and the scheduler node loads what any peer staged.
            match peer_modules {
                Some(peer_modules) => peer_modules.skip_load(generation),
                None => {
                    if binding
                        .await_peer_modules(generation)
                        .map_err(|error| given_back(error.into()))?
                    {
                        let peer_binding = Arc::clone(binding);
                        boundary(Box::new(move |_| {
                            peer_binding
                                .load_peer_modules(generation)
                                .map_err(anyhow::Error::from)
                        }))
                        .map_err(given_back)?;
                    }
                }
            }
            let installed = match finish_prepared(background, compiler, prepared) {
                Ok(installed) => installed,
                Err(error) => {
                    if let Some(peer_modules) = peer_modules {
                        peer_modules.finish_room_early(generation, Err(format!("{error:#}")));
                    }
                    return Err(given_back(error));
                }
            };
            let nexts = build_nexts(&held, installed, &superseded, generation, sources.as_ref());
            // Off-boundary weight loading, room and regions before joining Phase 2's quiescent
            // boundary.
            let changes = prepare_shapes(
                background,
                workers,
                binding,
                peer_modules.map(Arc::as_ref),
                (generation, options),
                &nexts,
                room,
            )
            .map_err(given_back)?;
            (ReadyToPrepare::Reshaped { nexts, changes }, false)
        }
        (plan, options) => {
            if peer_modules.is_none() {
                if binding
                    .await_peer_modules(generation)
                    .map_err(|error| given_back(error.into()))?
                {
                    let peer_binding = Arc::clone(binding);
                    boundary(Box::new(move |_| {
                        peer_binding
                            .load_peer_modules(generation)
                            .map_err(anyhow::Error::from)
                    }))
                    .map_err(given_back)?;
                }
                // This process keeps its runners' shapes, but a peer whose model does not
                // compute in its serving shapes reshapes them and asks for their room.
                make_room(binding, None, generation, BTreeMap::new(), room).map_err(given_back)?;
            }
            let recapture = options.is_some_and(|o| o.recapture);
            (
                ReadyToPrepare::InPlace {
                    held,
                    superseded,
                    plan,
                    prepared,
                    sources: sources.clone(),
                    recapture,
                },
                true,
            )
        }
    };

    // Phase 2: synchronize worker preparation (and any combined in-place CUDA module load) across
    // all local and peer ranks inside one quiescent batch boundary.
    let loaded_at_slot = Arc::new(Mutex::new(None));
    let local_workers = workers.to_vec();
    let local_loaded = Arc::clone(&loaded_at_slot);
    let local_ctx = slot_ctx.clone();
    let run_prepare: BoundaryJob = Box::new(move |background| {
        let _slot_guard = local_ctx.enter();
        run_local_prepare(
            background,
            &local_workers,
            generation,
            compiler,
            ready,
            &local_loaded,
        )
    });

    let prepared_result = if let Some(peer_modules) = peer_modules {
        if peer_phase1_pending {
            peer_modules.stage_combined_and_wait(generation, run_prepare)
        } else {
            peer_modules.stage_prepare_and_wait(generation, run_prepare)
        }
    } else {
        match binding.await_peer_prepare(generation) {
            Ok(peers_need_prepare) => {
                let peer_binding = peers_need_prepare.then(|| Arc::clone(binding));
                let boundary_ctx = slot_ctx;
                boundary(Box::new(move |background| {
                    let _slot_guard = boundary_ctx.enter();
                    match peer_binding {
                        Some(peer_binding) => std::thread::scope(|scope| {
                            let peers = boundary_ctx.spawn_scoped(scope, || {
                                peer_binding
                                    .prepare_peer_workers(generation)
                                    .map_err(anyhow::Error::from)
                            });
                            let local = run_prepare(background);
                            let peers = peers
                                .join()
                                .map_err(|_| anyhow!("preparing peer workers panicked"))?;
                            local?;
                            peers
                        }),
                        None => run_prepare(background),
                    }
                }))
            }
            Err(error) => {
                // Drop staged leases and models before `discard` gives back regions and models.
                drop(run_prepare);
                Err(error.into())
            }
        }
    };

    if let Err(failure) = prepared_result {
        if let Err(error) = discard(background, workers, binding, generation) {
            tracing::warn!(%error, generation, "a preparation that failed was not given back");
        }
        return Err(given_back(failure));
    }
    let finished_at = Instant::now();
    let loaded_elapsed =
        lock(&loaded_at_slot).map_or(staged_at, |at| at.saturating_duration_since(began));
    let total_elapsed = finished_at.saturating_duration_since(began);
    tracing::info!(
        generation,
        staged_ms = staged_at.as_millis() as u64,
        loaded_ms = loaded_elapsed.saturating_sub(staged_at).as_millis() as u64,
        prepared_ms = total_elapsed.saturating_sub(loaded_elapsed).as_millis() as u64,
        "a generation's kernels were staged, loaded and prepared on every worker"
    );
    Ok((sources, reshaped))
}

/// What the host-side staging of a generation made ready for [`kernels`]: each device's serving
/// generation and the modules it holds that the generation's launches no longer reach, what the
/// generation changes, the graphs it captures again on each worker, and the modules each device
/// lacks, compiled and read from disk.
struct Staged {
    held: Vec<Arc<ops::Generation>>,
    /// Each device's [`superseded`] modules, in the workers' order.
    superseded: Vec<BTreeSet<builder::Key>>,
    plan: Plan,
    prepared: Vec<Option<(platform::DeviceId, crate::modules::kernels::PreparedModules)>>,
    /// The kernel sources of the generation's packages, for a generation of other graph options.
    sources: Option<Arc<ops::compute::Sources>>,
}

/// Host-side staging for [`kernels`]: releases stale regions/models, measures reshaped options
/// or loads and profiles another model, resolves missing module keys, and compiles/reads uncached
/// module artifacts from disk without calling CUDA. Returns `None` when the generation needs no
/// kernel preparation on this process. A model this loaded is held by `binding` for the
/// generation, which gives it back with the generation.
fn stage_kernels(
    background: &Background,
    workers: &[Arc<Worker>],
    (generation, options): (u64, Option<&Options>),
    binding: &WeightBinding,
    markers: Option<&crate::profiling::markers::Markers>,
) -> Result<Option<Staged>> {
    // A region of a generation before this one that a peer's process could not give back as its
    // rollback was told, since its ranks still addressed it, is given back now.
    binding
        .release_regions_before(background, generation)
        .context("giving back the regions of earlier generations")?;
    binding
        .release_models_before(background, generation)
        .context("giving back the models of earlier generations")?;
    let held = serving_kernels(workers)?;
    let launched = launched(workers)?;
    let serving_keys = by_operator(&launched);

    // A generation that places the probes elsewhere captures every bucket again, whatever
    // kernels it replaces.
    let moved = held.first().is_some_and(|serving| {
        markers.is_some_and(|markers| markers.moved(serving.number(), generation))
    });
    // The kernel sources of the generation's packages, each file read by its digest unless the
    // serving generation holds it at the same digest.
    let sources = match options {
        Some(options) => generation_sources(&options.stated, held.first())?,
        None => None,
    };
    let plan = match options {
        None => Plan::Kernels,
        Some(options) if options.reshapes => Plan::Shapes(measure(
            background,
            workers,
            binding,
            Some(&held),
            &options.runners,
            sources.as_ref(),
        )?),
        Some(options) => match sourced(&held, &serving_keys, (generation, options), &sources)? {
            Some(plan) => plan,
            None => match remodel(
                background,
                workers,
                binding,
                &held,
                (generation, options),
                (moved, &sources),
            )? {
                Some(plan) => plan,
                None => Plan::Shapes(measure(
                    background,
                    workers,
                    binding,
                    Some(&held),
                    &options.runners,
                    sources.as_ref(),
                )?),
            },
        },
    };
    let staged = stage_modules(background, workers, (&held, &serving_keys), &plan, moved);
    // The modules the serving generations hold for launches the generation no longer makes: the
    // generation is made without them.
    let staged = staged.and_then(|staged| {
        staged
            .map(|prepared| {
                Ok(Staged {
                    superseded: superseded(&launched, &plan)?,
                    held,
                    plan,
                    prepared,
                    sources,
                })
            })
            .transpose()
    });
    if staged.is_err()
        && let Err(released) = binding.release_models(background, generation)
    {
        tracing::warn!(%released, generation, "a generation's models were not given back");
    }
    staged
}

/// Whether the modules of `stated`, a generation's graph options, are those of `serving` byte
/// for byte: the deployment's module and the built-in packages' module each. A generation whose
/// modules are the serving ones computes the serving model with other kernel sources at most
/// ([`Plan::Sources`]); any other computes another model.
///
/// The bytes decide, not the digests: a module is a function of what it is built from, so a
/// module of another digest whose build gives the same bytes computes the same forward, and a
/// module never reads a kernel source (`registry::Module::build`).
///
/// # Errors
///
/// A module that does not build.
pub(crate) fn same_modules(
    stated: &proto::config::GraphOptions,
    serving: &proto::config::GraphOptions,
) -> Result<bool> {
    let same = |next: &proto::config::Package, kept: &proto::config::Package| -> Result<bool> {
        if next.module() == kept.module() {
            return Ok(true);
        }
        let next = crate::modules::module(next).context("building the generation's module")?;
        let kept = crate::modules::module(kept).context("building the serving module")?;
        if next.bytes() == kept.bytes() {
            return Ok(true);
        }
        Ok(next
            .sections_digest()
            .context("hashing the generation's module sections")?
            == kept
                .sections_digest()
                .context("hashing the serving module sections")?)
    };
    let package = match (&stated.package, &serving.package) {
        (None, None) => true,
        (Some(next), Some(kept)) => same(next, kept)?,
        _ => false,
    };
    Ok(package && same(&stated.builtins, &serving.builtins)?)
}

/// The plan of a generation whose modules are the serving ones byte for byte
/// ([`Plan::Sources`]): the serving model with `sources`, the kernel sources of the
/// generation's packages, whose replaced keys are those of the serving modules, among the ones the
/// serving launch tables name (`entries`), that the same calls compute under other keys with
/// them. `None` when a module differs from the serving one's bytes: the generation computes
/// another model.
///
/// # Errors
///
/// A module that does not build, or a call of the serving launch tables that names a file the
/// generation's kernel sources do not hold.
fn sourced(
    held: &[Arc<ops::Generation>],
    entries: &BTreeMap<String, BTreeSet<ops::LaunchKey>>,
    (generation, options): (u64, &Options),
    sources: &Option<Arc<ops::compute::Sources>>,
) -> Result<Option<Plan>> {
    let (Some(serving), Some(sources)) = (held.first(), sources) else {
        return Ok(None);
    };
    if !same_modules(&options.stated, &options.serving)? {
        return Ok(None);
    }

    let records: Vec<ops::LaunchRecord> = entries
        .iter()
        .flat_map(|(operator, entries)| {
            entries
                .iter()
                .map(move |entry| ops::LaunchRecord::new(operator.clone(), entry.clone(), ""))
        })
        .collect();
    let keys = crate::modules::kernels::module_keys(&records)?;
    let next = serving.next(generation).with_sources(Arc::clone(sources));
    let replaced = next.replaced(&keys)?;
    // Pin every replaced key before `next` drops so concurrent reclamation on sibling slots
    // cannot drop their compile requests before `stage_modules` stages them.
    let pins = ops::compute::pin_keys(replaced.values());
    tracing::info!(
        generation,
        files = ?serving.sources().changed(sources),
        replaced = replaced.len(),
        "the generation computes the serving modules with other kernel sources"
    );
    Ok(Some(Plan::Sources {
        replaced: Arc::new(replaced),
        _pins: pins,
    }))
}

/// The plan of a generation of other modules that keeps the shapes ([`kernels`]): its model,
/// loaded on every rank of `workers` over the weights the rank serves, and every runner profiled
/// with it ([`profile`]); `None` when a runner's forwards with it do not fit the runner's region
/// or input slots, or the model is a video pipeline's, the model given back, so the generation
/// computes in shapes of its own.
///
/// # Errors
///
/// A model the ranks cannot load, or a forward of it that fails: the model is given back.
fn remodel(
    background: &Background,
    workers: &[Arc<Worker>],
    binding: &WeightBinding,
    held: &[Arc<ops::Generation>],
    (generation, options): (u64, &Options),
    (moved, sources): (bool, &Option<Arc<ops::compute::Sources>>),
) -> Result<Option<Plan>> {
    // Key the serving generations against this update's kernel sources so `Model::open` launches
    // unchanged open-time kernels directly from `held` and detects any new or source-modified
    // open-time kernel that must first be compiled and loaded in `Plan::Shapes`.
    let keyed: Vec<Arc<ops::Generation>> = held
        .iter()
        .map(|serving| match sources {
            Some(sources) => Arc::new(
                serving
                    .next(serving.number())
                    .with_sources(Arc::clone(sources)),
            ),
            None => Arc::clone(serving),
        })
        .collect();
    let models =
        match binding.load_models(background, workers, generation, &options.runners, &keyed) {
            Ok(models) => models,
            Err(error) if crate::modules::kernels::missing_module(&error) => {
                tracing::info!(
                    generation,
                    %error,
                    "the generation's model open requires an unloaded module: staging it in shapes \
                     of its own"
                );
                return Ok(None);
            }
            Err(error) => {
                return Err(error).context("loading the model the generation serves with");
            }
        };
    // A video pipeline's runners reopen their pipelines in shapes of their own: only a causal
    // language model computes another model's forwards in the serving shapes' graphs.
    if models.iter().flatten().any(|model| model.text().is_none()) {
        drop(models);
        binding
            .release_models(background, generation)
            .context("giving back the model the shapes load again")?;
        return Ok(None);
    }
    // A generation whose probes move, or that CUPTI samples otherwise, captures every bucket
    // again.
    let every = moved || options.recapture;
    let profiles = match profile(background, workers, &models, every, sources.as_ref()) {
        Ok(profiles) => profiles,
        Err(error) => {
            if let Err(released) = binding.release_models(background, generation) {
                tracing::warn!(%released, generation, "a generation's models were not given back");
            }
            return Err(error);
        }
    };

    let fits = profiles
        .iter()
        .flatten()
        .flatten()
        .all(|profiled| profiled.fits);
    if fits {
        commit_profiled_symmetric(background, workers, &profiles)?;
        return Ok(Some(Plan::Model(models, profiles)));
    }
    tracing::info!(
        generation,
        "the generation's model outgrows a runner's region, input slots or planning region: its \
         runners compute it in shapes of their own"
    );
    drop(profiles);
    binding
        .release_models(background, generation)
        .context("giving back the model the shapes load again")?;
    Ok(None)
}

/// Per-worker staged module payloads ready to be loaded on GPU inside the batch boundary.
type PreparedWorkerModules =
    Vec<Option<(platform::DeviceId, crate::modules::kernels::PreparedModules)>>;

/// Runs `work` concurrently across `items` inside one [`std::thread::scope`], propagating the
/// calling thread's [`EpochContext`](crate::process::control::host::EpochContext) (including its
/// [`ops::SourceScope`] and `DeviceRuntime`) into every spawned child thread so kernel resolution
/// and model opening never lose their bound slot scope.
fn map_in_slot<I, R, F>(
    background: &Background,
    items: I,
    panic_label: &str,
    work: F,
) -> Result<Vec<R>>
where
    I: IntoIterator,
    I::Item: Send,
    R: Send,
    F: Fn(&Background, usize, I::Item) -> Result<R> + Sync,
{
    let slot_ctx = crate::process::control::host::EpochContext::current();
    std::thread::scope(|scope| {
        let handles: Vec<_> = items
            .into_iter()
            .enumerate()
            .map(|(rank, item)| {
                let work = &work;
                let slot_ctx = slot_ctx.clone();
                // Each item's work runs with a capability of its own, admitted as the caller's.
                background.spawn_in(scope, move |background| {
                    let _ctx = slot_ctx.enter();
                    work(background, rank, item)
                })
            })
            .collect();
        handles
            .into_iter()
            .enumerate()
            .map(|(rank, handle)| {
                handle
                    .join()
                    .map_err(|_| anyhow!("{panic_label} for worker {rank} panicked"))?
            })
            .collect()
    })
}

/// The module half of [`stage_kernels`]: resolves the modules the plan's launch tables name that
/// a device's serving generation lacks and compiles/reads them on the host. `None` when the
/// generation changes no kernel: it lacks no module, places the probes where the serving one does,
/// and changes no shape or model.
fn stage_modules(
    background: &Background,
    workers: &[Arc<Worker>],
    (held, serving_keys): (
        &[Arc<ops::Generation>],
        &BTreeMap<String, BTreeSet<ops::LaunchKey>>,
    ),
    plan: &Plan,
    moved: bool,
) -> Result<Option<PreparedWorkerModules>> {
    let keys = match plan {
        Plan::Kernels | Plan::Sources { .. } => serving_keys.clone(),
        Plan::Shapes(shapes) => shaped_keys(serving_keys, shapes),
        Plan::Model(_, profiles) => {
            let mut keys = serving_keys.clone();
            for profiled in profiles.iter().flatten().flatten() {
                for record in &profiled.keys {
                    keys.entry(record.operator.as_ref().to_owned())
                        .or_default()
                        .insert(record.key.clone());
                }
            }
            keys
        }
    };

    // Every call of a registered kernel names the modules it reached: those of the launch tables
    // a device's serving generation lacks are compiled and loaded on it.
    let mut wanted: BTreeSet<builder::Key> = BTreeSet::new();
    for (operator, entries) in &keys {
        for entry in entries {
            if entry.kernel_id.is_none() {
                bail!(
                    "the generation launches `{operator}` `{entry}`, which no registered kernel \
                     computes"
                );
            }
            wanted.extend(entry.module_keys.iter().cloned());
        }
    }
    // A generation of other kernel sources launches the modules of the replaced keys in place of
    // the serving ones, which it changes whether or not a device holds them already.
    if let Plan::Sources { replaced, .. } = plan {
        if replaced.is_empty() && !moved {
            return Ok(None);
        }
        wanted.extend(replaced.values().cloned());
    }
    let missing = held
        .iter()
        .any(|kernels| wanted.iter().any(|key| kernels.module(key).is_none()));
    if matches!(plan, Plan::Kernels) && !missing && !moved {
        return Ok(None);
    }

    // Compile and read every missing module on the host before pausing any scheduler,
    // staging devices concurrently so single-flight coalescing shares host work across ranks.
    let compiler = crate::modules::kernels::compiler();
    let prepared = map_in_slot(
        background,
        workers.iter().zip(held),
        "staging modules",
        |_, _rank, (worker, kernels)| {
            let lacking: BTreeSet<builder::Key> = wanted
                .iter()
                .filter(|key| kernels.module(key).is_none())
                .cloned()
                .collect();
            match (worker.device(), compiler) {
                (Some(device), Some(compiler)) if !lacking.is_empty() => {
                    let staged =
                        compiler
                            .prepare_load(device, &lacking, None)
                            .with_context(|| {
                                format!("staging the generation's modules for device {}", device.0)
                            })?;
                    Ok(Some((device, staged)))
                }
                _ => Ok(None),
            }
        },
    )?;
    Ok(Some(prepared))
}

/// Every worker's runners profiled with its model ([`Worker::profile`]), in the workers' order,
/// each worker on a thread of its own so the ranks profile at once; none for a worker of no
/// model. `moved` states that the generation places other probe points, which changes every
/// bucket.
///
/// # Errors
///
/// A worker whose profile failed, or that closed.
pub(crate) fn profile(
    background: &Background,
    workers: &[Arc<Worker>],
    models: &[Option<Model>],
    moved: bool,
    sources: Option<&Arc<ops::compute::Sources>>,
) -> Result<Vec<Vec<Option<Profiled>>>> {
    map_in_slot(
        background,
        workers.iter().zip(models),
        "profiling runners",
        |_, rank, (worker, model)| {
            match model {
                Some(model) => worker.profile(model, moved, sources.cloned()),
                None => Ok(Vec::new()),
            }
            .with_context(|| {
                format!("profiling worker {rank}'s runners with the generation's model")
            })
        },
    )
}

/// Commits every newly introduced or resized symmetric buffer recorded during [`profile`] across
/// all ranks concurrently on background threads (off the serving worker threads), in canonical
/// `(name, reservation)` order, before capture or eager execution of the new generation begins.
fn commit_profiled_symmetric(
    background: &Background,
    workers: &[Arc<Worker>],
    profiles: &[Vec<Option<Profiled>>],
) -> Result<()> {
    let per_worker: Vec<Vec<ops::collective::DeferredSymmetric>> = profiles
        .iter()
        .map(|worker_profiles| {
            worker_profiles
                .iter()
                .flatten()
                .flat_map(|profiled| {
                    profiled
                        .instances
                        .0
                        .graphs()
                        .take_deferred_profile_symmetric()
                })
                .collect()
        })
        .collect();
    if per_worker.iter().all(Vec::is_empty) {
        return Ok(());
    }
    map_in_slot(
        background,
        workers.iter().zip(per_worker),
        "committing hot-update symmetric buffers",
        |background, rank, (worker, deferred)| {
            if deferred.is_empty() {
                return Ok(());
            }
            let context = worker
                .device()
                .map(platform::PrimaryContext::retain)
                .transpose()
                .with_context(|| {
                    format!("retaining device context for worker {rank} symmetric commit")
                })?;
            let _current = context
                .as_ref()
                .map(platform::PrimaryContext::enter)
                .transpose()
                .with_context(|| {
                    format!("entering device context for worker {rank} symmetric commit")
                })?;
            ops::collective::commit_symmetric(background, deferred).with_context(|| {
                format!("committing hot-update symmetric buffers for worker {rank}")
            })
        },
    )?;
    Ok(())
}

/// One device's loaded module images, keyed by compile key.
type DeviceModules = Vec<(builder::Key, Arc<ops::Image>)>;

/// Finishes CUDA loading for every device's [`PreparedModules`] in parallel across devices
/// (no-op for entries whose modules were already in the process cache).
fn finish_prepared(
    background: &Background,
    compiler: Option<&'static crate::modules::kernels::Compiler>,
    prepared: Vec<Option<(platform::DeviceId, crate::modules::kernels::PreparedModules)>>,
) -> Result<Vec<DeviceModules>> {
    let Some(compiler) = compiler else {
        return Ok(vec![Vec::new(); prepared.len()]);
    };
    let finish_one = |background: &Background,
                      device: platform::DeviceId,
                      staged: crate::modules::kernels::PreparedModules| {
        if !staged.needs_load() {
            return compiler.finish_load(background, &staged).with_context(|| {
                format!("loading the generation's modules on device {}", device.0)
            });
        }
        let prior = platform::private::process_bytes(device);
        let window = platform::private::MeasuredWindow::enter(
            background,
            device,
            platform::private::StorageTag::Process,
            prior,
        )
        .with_context(|| {
            format!(
                "entering measurement window for module load on device {}",
                device.0
            )
        })?;
        let loaded = compiler
            .finish_load(background, &staged)
            .with_context(|| format!("loading the generation's modules on device {}", device.0))?;
        let _ = window.settle().with_context(|| {
            format!(
                "settling measured module bytes after load on device {}",
                device.0
            )
        })?;
        Ok(loaded)
    };
    if prepared.len() <= 1 {
        return prepared
            .into_iter()
            .map(|entry| match entry {
                Some((device, staged)) => finish_one(background, device, staged),
                None => Ok(Vec::new()),
            })
            .collect();
    }
    // Each device loads on a thread of its own, with a capability of its own admitted as this
    // thread's is, inside this thread's epoch context.
    let slot_ctx = crate::process::control::host::EpochContext::current();
    std::thread::scope(|scope| {
        let handles: Vec<_> = prepared
            .into_iter()
            .enumerate()
            .map(|(rank, entry)| {
                let slot_ctx = slot_ctx.clone();
                let finish_one = &finish_one;
                let handle = background.spawn_scoped(
                    std::thread::Builder::new(),
                    scope,
                    move |background| {
                        let _ctx = slot_ctx.enter();
                        match entry {
                            Some((device, staged)) => finish_one(background, device, staged),
                            None => Ok(Vec::new()),
                        }
                    },
                );
                (rank, handle)
            })
            .collect();
        handles
            .into_iter()
            .map(|(rank, handle)| {
                handle
                    .map_err(|error| anyhow!("starting the module load of worker {rank}: {error}"))?
                    .join()
                    .map_err(|_| anyhow!("loading modules for worker {rank} panicked"))?
            })
            .collect()
    })
}

/// Every worker's runners' shapes under `options`, in the workers' order ([`Worker::measure`]),
/// each worker on a thread of its own so the ranks measure at once. Options of other drafts are
/// measured with the model they load (`WeightBinding::meta_models`), and the device bytes of
/// the weights that load adds count in the extra of the worker's first shape, its causal
/// runner's.
///
/// # Errors
///
/// Options a runner cannot serve in place, a model the drafts cannot load, or a worker that
/// closed.
pub(crate) fn measure(
    background: &Background,
    workers: &[Arc<Worker>],
    binding: &WeightBinding,
    held: Option<&[Arc<ops::Generation>]>,
    options: &GraphOptions,
    sources: Option<&Arc<ops::compute::Sources>>,
) -> Result<Shapes> {
    map_in_slot(
        background,
        workers.iter(),
        "measuring runners",
        |background, rank, worker| {
            let serving = held.and_then(|generations| generations.get(rank));
            measure_one(background, worker, binding, serving, options, sources)
                .with_context(|| format!("measuring the shapes of worker {rank}'s runners"))
        },
    )
}

/// One worker's part of [`measure`].
fn measure_one(
    background: &Background,
    worker: &Arc<Worker>,
    binding: &WeightBinding,
    serving: Option<&Arc<ops::Generation>>,
    options: &GraphOptions,
    sources: Option<&Arc<ops::compute::Sources>>,
) -> Result<Vec<Option<Measured>>> {
    let keyed = serving.map(|serving| match sources {
        Some(sources) => Arc::new(
            serving
                .next(serving.number())
                .with_sources(Arc::clone(sources)),
        ),
        None => Arc::clone(serving),
    });
    let model = binding
        .meta_models(
            background,
            std::slice::from_ref(worker),
            options,
            keyed.as_ref().map(std::slice::from_ref),
        )
        .context("loading the model the generation serves with over meta weights")?
        .pop()
        .flatten();
    let (model, open_keys) = match model {
        Some((model, _weights, open_keys)) => (Some(model), open_keys),
        None => (None, BTreeSet::new()),
    };
    let mut shapes = worker.measure(options, model, sources.cloned())?;
    if let Some(first) = shapes.iter_mut().flatten().next() {
        first.keys.extend(open_keys);
    }
    Ok(shapes)
}

/// Each worker's shapes under `options`, sized once `nexts`, each worker's generation, holds every
/// module the shapes launch loaded on its device (`Worker::size`): the measure that chose the
/// modules ran over meta graphs, which consult no plan entry, so only now are a shape's
/// plan-stated workspaces and its native calls' device state known, and with them the exact
/// region it is given ([`regions`]). `models` is the model each worker loads for its shapes
/// (`None` for the serving one).
///
/// # Errors
///
/// What a worker's sizing refuses.
fn size(
    background: &Background,
    workers: &[Arc<Worker>],
    options: &GraphOptions,
    (models, nexts): (
        &[Option<crate::runner::model::Model>],
        &[Arc<ops::Generation>],
    ),
) -> Result<Shapes> {
    let work: Vec<_> = workers.iter().zip(models).zip(nexts).collect();
    map_in_slot(
        background,
        work,
        "sizing runners",
        |_, rank, ((worker, model), next)| {
            worker
                .size(options, model.clone(), Arc::clone(next))
                .with_context(|| format!("sizing the shapes of worker {rank}'s runners"))
        },
    )
}

/// The keys a generation's devices launch: `serving`'s, and those of every shape of `shapes`.
fn shaped_keys(
    serving: &BTreeMap<String, BTreeSet<ops::LaunchKey>>,
    shapes: &Shapes,
) -> BTreeMap<String, BTreeSet<ops::LaunchKey>> {
    let mut keys = serving.clone();
    for measured in shapes.iter().flatten().flatten() {
        for record in &measured.keys {
            keys.entry(record.operator.as_ref().to_owned())
                .or_default()
                .insert(record.key.clone());
        }
    }
    keys
}

/// The steps of a reshaped generation `generation` of `options` after Phase 1, on `workers`
/// whose kernels are `nexts`: the model the generation serves with is loaded on every rank
/// (`WeightBinding::load_models`), every runner's shape is sized under it ([`size`]), the room
/// each device needs for what the shapes map of their own is made ([`make_room`]), and only
/// then are those regions and step pages mapped ([`regions`]). Returns each worker's change.
///
/// On a peer (`peer_modules`), a failure ends the steps the scheduler node still asks for the
/// generation, so it learns of it there: the room and Phase 2 before the room was asked, Phase 2
/// after it.
///
/// # Errors
///
/// A model the ranks cannot load or whose forward fails, the room's refusal, or a region or step
/// pages the device or its quota cannot hold.
fn prepare_shapes(
    background: &Background,
    workers: &[Arc<Worker>],
    binding: &WeightBinding,
    peer_modules: Option<&PeerModules>,
    (generation, options): (u64, &Options),
    nexts: &[Arc<ops::Generation>],
    room: OwnRoom<'_>,
) -> Result<Vec<Change>> {
    let sized = (|| -> Result<_> {
        let models = binding
            .load_models(background, workers, generation, &options.runners, nexts)
            .context("loading the model the generation serves with")?;
        let shapes = size(background, workers, &options.runners, (&models, nexts))?;
        let needed = own_bytes(background, workers, &shapes)?;
        Ok((models, shapes, needed))
    })();
    let (models, shapes, needed) = match sized {
        Ok(sized) => sized,
        Err(error) => {
            if let Some(peer_modules) = peer_modules {
                peer_modules.finish_room_early(generation, Err(format!("{error:#}")));
            }
            return Err(error);
        }
    };

    let mapped = make_room(binding, peer_modules, generation, needed, room).and_then(|()| {
        regions(
            background,
            workers,
            binding,
            generation,
            options,
            (&shapes, models),
        )
    });
    match mapped {
        Ok(reshapes) => Ok(reshapes
            .into_iter()
            .map(|reshape| reshape.map_or(Change::Kernels, Change::Shapes))
            .collect()),
        Err(error) => {
            if let Some(peer_modules) = peer_modules {
                peer_modules.finish_prepare_early(generation, Err(format!("{error:#}")));
            }
            Err(error)
        }
    }
}

/// Makes room in the deployment's quota for what generation `generation` maps of its own on
/// every device of the epoch, `needed` being this process's devices' bytes ([`own_bytes`]),
/// before any of it is mapped.
///
/// Each region of a shape, and each booking of its step pages and of its other private
/// allocations, is one exact raise of its device's quota, made before the schedulers are held
/// for the workers' preparation. The serving epoch's KV cache
/// fills that quota, and no other epoch of the deployment holds room for what the epoch's own
/// generation takes, so the scheduler node's `room` first gives back the epoch's own KV cache
/// tail until each device has room for the bytes the generation maps there: the cached blocks
/// no request holds go to the host first, and the running requests that hold the tail give way
/// to the host until the update ends. Only when the host cannot keep them, or they do not give
/// way, does it refuse with the exact shortfall, and nothing is raised on any process. The tail
/// given back returns to the KV cache when the update ends (`EpochLoop::grow_after_update`),
/// and the requests that gave way are admitted again from their host copies.
///
/// Only the scheduler node releases segments of the epoch's KV cache, on every host through
/// `binding`, so it makes the room of every process at once: it asks each peer for the bytes its
/// devices need ([`WeightBinding::await_peer_room`]), adds them to its own, makes the room, and
/// then lets every peer that asked raise its quota ([`WeightBinding::peer_room_made`]). A peer
/// (`peer_modules`) asks the scheduler node for its room and waits for it
/// ([`PeerModules::ask_room`]); a refusal reaches it as the generation's cancellation, with the
/// shortfall. The scheduler node takes this step once every peer's Phase 1 ended, since a peer
/// measures its shapes only after its own.
///
/// # Errors
///
/// The room's refusal with the exact bytes a device still lacks, or a peer's failure.
fn make_room(
    binding: &WeightBinding,
    peer_modules: Option<&PeerModules>,
    generation: u64,
    needed: BTreeMap<[u8; 16], u64>,
    room: OwnRoom<'_>,
) -> Result<()> {
    if let Some(peer_modules) = peer_modules {
        return peer_modules.ask_room(generation, needed);
    }

    let peers = binding
        .await_peer_room(generation)
        .context("asking the peers for the room their shapes need")?;
    let peers_asked = !peers.is_empty();
    let mut needed = needed;
    for (gpu, bytes) in peers {
        *needed.entry(gpu).or_insert(0) += bytes;
    }

    if needed.values().any(|&bytes| bytes > 0) {
        tracing::info!(
            generation,
            ?needed,
            "making room in the epoch's own KV cache for what the generation maps"
        );
        room(needed).context("making room in the epoch's KV cache for the generation's shapes")?;
    }
    if peers_asked {
        binding
            .peer_room_made(generation)
            .context("telling the peers their room is made")?;
    }
    Ok(())
}

/// What each worker prepares of a generation of `options` whose shapes `shapes` measured: the
/// options, and for each runner the region its shape computes in with the bytes of a replay's
/// input values, of the planning region its captured buckets plan in and of its native calls'
/// device state. A shape whose peak its runner's region holds, and whose call state the block
/// at that region's start holds, computes there; any other in a region of its own, which
/// `binding` maps on the runner's device for `generation` until the generation commits, which
/// replaces the runner's region with it, or is given back. A shape that steps through more step
/// pages than its runner's arena laid out holds pages of its own, whose storage is booked on
/// the runner's device here ([`book_pages`]) and mapped by the worker's preparation, and so is
/// the storage of the shape's other private allocations ([`Measured::private`]).
///
/// Each region and booking raises its device's quota, whose room [`make_room`] made before.
///
/// # Errors
///
/// A region or step pages the device or its quota cannot hold: the regions mapped and the
/// storage booked before it are given back.
fn regions(
    background: &Background,
    workers: &[Arc<Worker>],
    binding: &WeightBinding,
    generation: u64,
    options: &Options,
    (shapes, models): (&Shapes, Vec<Option<crate::runner::model::Model>>),
) -> Result<Vec<Option<Arc<Reshape>>>> {
    let same_mods = same_modules(&options.stated, &options.serving).unwrap_or(false);
    let speculative_changed = options.stated.num_speculative_tokens
        != options.serving.num_speculative_tokens
        || options.stated.rejection_sample_method != options.serving.rejection_sample_method
        || options.stated.draft_sample_method != options.serving.draft_sample_method
        || options.stated.synthetic_acceptance_length
            != options.serving.synthetic_acceptance_length
        || options.stated.drafter != options.serving.drafter;

    let mut reshapes = Vec::with_capacity(workers.len());
    for ((worker, measured), model) in workers.iter().zip(shapes).zip(models) {
        let mut regions = Vec::with_capacity(measured.len());
        let mut pages = Vec::with_capacity(measured.len());
        let mut private = Vec::with_capacity(measured.len());
        let mut profiles = Vec::with_capacity(measured.len());
        for (index, shape) in measured.iter().enumerate() {
            let Some(shape) = shape else {
                regions.push((None, 0, 0, 0));
                pages.push(Mutex::new(None));
                private.push(Mutex::new(None));
                profiles.push(None);
                continue;
            };
            let state = shape.profiles.state();
            tracing::info!(
                generation,
                runner = index,
                peak = shape.peak,
                state,
                region = shape.region,
                held_state = shape.held_state,
                own_region = shape.needs_region(),
                "a runner's shape is sized for the generation"
            );
            let region = if shape.needs_region() {
                let runner = binding
                    .runner_of(worker, shape.region_base)
                    .unwrap_or_else(|| RunnerId(u32::try_from(index).unwrap_or(u32::MAX)));
                let opened =
                    binding.open_region(background, worker, runner, generation, shape.peak);
                if let Err(error) = &opened
                    && let Err(released) = binding.release_regions(background, generation)
                {
                    tracing::warn!(%error, %released, generation, "a region was not given back");
                }
                Some(opened.with_context(|| {
                    format!(
                        "mapping a region of {} bytes for runner {index}'s shape",
                        shape.peak
                    )
                })?)
            } else {
                None
            };
            let booked = book_pages(worker, shape.pages);
            if let Err(error) = &booked
                && let Err(released) = binding.release_regions(background, generation)
            {
                tracing::warn!(%error, %released, generation, "a region was not given back");
            }
            let booked = booked.with_context(|| {
                format!(
                    "booking {} bytes for the step pages of runner {index}'s shape",
                    shape.pages
                )
            })?;
            let allocations = book_pages(worker, shape.private);
            if let Err(error) = &allocations
                && let Err(released) = binding.release_regions(background, generation)
            {
                tracing::warn!(%error, %released, generation, "a region was not given back");
            }
            let allocations = allocations.with_context(|| {
                format!(
                    "booking {} bytes for the private allocations of runner {index}'s shape",
                    shape.private
                )
            })?;

            regions.push((region, shape.values, shape.planning, state));
            pages.push(Mutex::new(booked));
            private.push(Mutex::new(allocations));
            profiles.push(Some(shape.profiles.clone()));
        }
        let force_replan = model.is_some() || !same_mods || speculative_changed;
        reshapes.push(Some(Arc::new(Reshape {
            options: options.runners.clone(),
            model,
            regions,
            pages,
            private,
            profiles,
            force_replan,
            recapture: options.recapture,
        })));
    }
    Ok(reshapes)
}

/// The bytes each worker's device (by GPU UUID) is asked for by [`regions`] for the shapes of
/// `shapes`: a region of its own for a shape that needs one ([`Measured::needs_region`]) and the
/// step pages a shape holds of its own ([`Measured::pages`]), each rounded up to the device's
/// allocation granularity, which is what the device maps for it, and what the quota books for
/// the shape's other private allocations ([`Measured::private`]). Everything the preparation of
/// the shapes maps on the device is among them. A worker of no device asks for none.
///
/// # Errors
///
/// The driver's refusal to name a device or its granularity.
fn own_bytes(
    background: &Background,
    workers: &[Arc<Worker>],
    shapes: &Shapes,
) -> Result<BTreeMap<[u8; 16], u64>> {
    let mut needed = BTreeMap::new();
    for (worker, measured) in workers.iter().zip(shapes) {
        let Some(device) = worker.device() else {
            continue;
        };
        let granularity = platform::PhysicalAllocation::granularity(background, device)? as u64;
        let bytes: u64 = measured
            .iter()
            .flatten()
            .map(|shape| {
                let region = if shape.needs_region() { shape.peak } else { 0 };
                region.next_multiple_of(granularity)
                    + shape.pages.next_multiple_of(granularity)
                    + shape.private
            })
            .sum();
        *needed.entry(device.uuid()?.0).or_insert(0) += bytes;
    }
    Ok(needed)
}

/// Books `bytes` on `worker`'s device for what a shape of one of its runners maps of its own at
/// the batch boundary: its step pages (`Measured::pages`), or its other private allocations
/// (`Measured::private`). The worker's preparation maps that storage over the booking and states
/// nothing to the Storage Server there. `None` for no bytes, and for a worker of no device,
/// whose shapes map none.
///
/// # Errors
///
/// The quota's refusal of the bytes, once no holder of the device gives more memory back.
fn book_pages(worker: &Worker, bytes: u64) -> Result<Option<PrivateReservation>> {
    let Some(device) = worker.device().filter(|_| bytes > 0) else {
        return Ok(None);
    };
    let booked = platform::private::reserve(device, bytes, NvmlPresence::Counted)?;
    Ok(Some(booked))
}

/// The launch entries each runner of `workers` serves, as `(operator, entry)`, in the workers'
/// then the runners' order: the entries of every profiled bucket of the runner (`Graphs::keys`).
///
/// # Errors
///
/// A worker that closed.
fn launched(workers: &[Arc<Worker>]) -> Result<Vec<Vec<BTreeSet<LaunchRecord>>>> {
    workers
        .iter()
        .map(|worker| {
            let launched = worker.call("reading the kernels the rank launches", |_, runners| {
                Ok(runners
                    .iter()
                    .map(|runner| runner.graphs().keys())
                    .collect::<Vec<_>>())
            })?;
            Ok(launched)
        })
        .collect()
}

/// Every launch entry of `launched` ([`launched`]), by operator: what every device's forwards
/// launch. A generation of other graph options adds its shapes' entries ([`shaped_keys`]), and
/// one of another model its profiles'.
fn by_operator(
    launched: &[Vec<BTreeSet<LaunchRecord>>],
) -> BTreeMap<String, BTreeSet<ops::LaunchKey>> {
    let mut keys: BTreeMap<String, BTreeSet<ops::LaunchKey>> = BTreeMap::new();
    for record in launched.iter().flatten().flatten() {
        keys.entry(record.operator.clone().into_owned())
            .or_default()
            .insert(record.key.clone());
    }
    keys
}

/// The modules each worker's serving generation holds for launches that the generation of
/// `plan` no longer makes, in the workers' order: the modules the serving launches of a worker's
/// runners (`launched`, [`launched`]) reach and none of the same runners' launches under the
/// generation reaches. The generation is made without them ([`kernels`]), so once the serving
/// generation is released at the commit, nothing references them and the boundary that commits
/// may unload them ([`reclaim_local`]); during the trial the kept generation still holds them.
///
/// A module the serving generation holds for anything but a launch of its graphs (a kernel a
/// model's opening launches) is no launch's, and is kept.
///
/// # Errors
///
/// A launch entry whose module key does not read.
fn superseded(
    launched: &[Vec<BTreeSet<LaunchRecord>>],
    plan: &Plan,
) -> Result<Vec<BTreeSet<builder::Key>>> {
    launched
        .iter()
        .enumerate()
        .map(|(worker, runners)| {
            let serving = runners
                .iter()
                .map(crate::modules::kernels::module_keys)
                .collect::<Result<Vec<_>>>()?;
            // What each runner launches under the generation: a runner the generation neither
            // profiles nor measures launches what it serves.
            let next = match plan {
                Plan::Kernels => return Ok(BTreeSet::new()),
                Plan::Sources { replaced, .. } => serving
                    .iter()
                    .map(|keys| sourced_modules(keys, replaced))
                    .collect(),
                Plan::Model(_, profiles) => {
                    relaunched(&serving, profiles.get(worker), |profiled| &profiled.keys)?
                }
                Plan::Shapes(shapes) => {
                    relaunched(&serving, shapes.get(worker), |measured| &measured.keys)?
                }
            };
            Ok(unreached(&serving, &next))
        })
        .collect()
}

/// The modules the launches of `serving`, one runner's serving modules, reach under a generation
/// of other kernel sources: each key `replaced` maps is launched under the key it maps to, and
/// every other as it serves (`Plan::Sources`).
pub(crate) fn sourced_modules(
    serving: &BTreeSet<builder::Key>,
    replaced: &BTreeMap<builder::Key, builder::Key>,
) -> BTreeSet<builder::Key> {
    serving
        .iter()
        .map(|key| replaced.get(key).unwrap_or(key).clone())
        .collect()
}

/// The modules each runner of one worker launches under a generation that profiled or measured
/// its runners (`runners`, one entry a runner, read with `keys`): a runner of an entry launches
/// what the entry states, and one of none (or of a worker the generation states nothing of) what
/// it serves, `serving`.
///
/// # Errors
///
/// A launch entry whose module key does not read.
fn relaunched<T>(
    serving: &[BTreeSet<builder::Key>],
    runners: Option<&Vec<Option<T>>>,
    keys: impl Fn(&T) -> &BTreeSet<LaunchRecord>,
) -> Result<Vec<BTreeSet<builder::Key>>> {
    serving
        .iter()
        .enumerate()
        .map(|(runner, held)| {
            match runners
                .and_then(|runners| runners.get(runner))
                .and_then(Option::as_ref)
            {
                Some(next) => crate::modules::kernels::module_keys(keys(next)),
                None => Ok(held.clone()),
            }
        })
        .collect()
}

/// The modules some runner's launches reach in `serving` and no runner's in `next`.
fn unreached(
    serving: &[BTreeSet<builder::Key>],
    next: &[BTreeSet<builder::Key>],
) -> BTreeSet<builder::Key> {
    let reached: BTreeSet<&builder::Key> = next.iter().flatten().collect();
    serving
        .iter()
        .flatten()
        .filter(|key| !reached.contains(key))
        .cloned()
        .collect()
}

/// Reads the kernel sources of `stated`'s packages, reusing unchanged files already held by
/// `serving` when one is present.
fn generation_sources(
    stated: &proto::config::GraphOptions,
    serving: Option<&Arc<ops::Generation>>,
) -> Result<Option<Arc<ops::compute::Sources>>> {
    let Some(serving) = serving else {
        return Ok(None);
    };
    Ok(Some(Arc::new(
        crate::modules::sources(
            &stated.builtins,
            stated.package.as_deref(),
            Some(serving.sources()),
        )
        .context("reading the kernel sources of the generation's packages")?,
    )))
}

/// The generation of kernels each worker's device serves, in the workers' order: what the
/// next one is built from.
///
/// # Errors
///
/// A worker that closed, or that holds no runner.
fn serving_kernels(workers: &[Arc<Worker>]) -> Result<Vec<Arc<ops::Generation>>> {
    workers
        .iter()
        .map(|worker| {
            let kernels = worker.call("reading the generation the rank serves", |_, runners| {
                runners
                    .first()
                    .map(|runner| runner.graphs().kernels())
                    .ok_or(crate::worker::Error::State("the rank holds no runner"))
            })?;
            Ok(kernels)
        })
        .collect()
}

/// The submission of `job` on every rank of `route`, this node's and its peers' (`Route::switch`);
/// none for an engine of no rank.
pub(super) fn on_ranks(
    route: Option<&Route>,
    job: impl FnOnce(&Route) -> crate::worker::Result<Submission>,
) -> Vec<crate::worker::Result<Submission>> {
    route.map(job).into_iter().collect()
}

/// Waits for every submission, which the caller passed every worker before it waits for any,
/// in the workers' order, and returns the first failure once every one ended, naming `what`
/// and the worker.
pub(super) fn ended(submitted: Vec<crate::worker::Result<Submission>>, what: &str) -> Result<()> {
    let mut failure = None;
    for (rank, submission) in submitted.into_iter().enumerate() {
        let status = submission.map(|submission| submission.wait());
        let failed = match status {
            Ok(Status::Success(_)) => continue,
            Ok(Status::Failed(fault)) => anyhow!("{what} on worker {rank}: {fault}"),
            Ok(Status::Cancelled) => {
                anyhow!("{what} on worker {rank}: the worker closed before it ran")
            }
            Err(refused) => anyhow!("{what} on worker {rank}: {refused}"),
        };
        failure.get_or_insert(failed);
    }
    failure.map_or(Ok(()), Err)
}

/// Maximum age (in generation numbers) kept for terminal unconsumed `PeerModules` entries so
/// repeated cancellations or early finishes never grow the map without bound.
const PEER_MODULES_RETENTION: u64 = 64;

/// The bytes each GPU of this process, by UUID, needs room for in the deployment's quota.
type Needed = BTreeMap<[u8; 16], u64>;

/// One per-generation rendezvous table between a peer's preparation thread, which stages a `T`
/// and waits, and its operations thread, which answers it as the scheduler node asks.
struct StageTable<T> {
    state: Mutex<StageTableState<T>>,
    changed: Condvar,
}

impl<T> Default for StageTable<T> {
    fn default() -> Self {
        Self {
            state: Mutex::new(StageTableState::default()),
            changed: Condvar::new(),
        }
    }
}

struct StageTableState<T> {
    /// Set once the peer link closes or disconnects; stores the close reason so blocked waiters
    /// wake with actionable context instead of waiting on an unrelated build timeout.
    closed: Option<String>,
    entries: HashMap<u64, StagedPeer<T>>,
}

impl<T> Default for StageTableState<T> {
    fn default() -> Self {
        Self {
            closed: None,
            entries: HashMap::new(),
        }
    }
}

impl<T> StageTableState<T> {
    fn prune_stale(&mut self, current: u64) {
        let floor = current.saturating_sub(PEER_MODULES_RETENTION);
        if floor == 0 {
            return;
        }
        self.entries.retain(|&generation, entry| {
            generation >= floor || matches!(entry, StagedPeer::Ready { load: Some(_), .. })
        });
    }
}

enum StagedPeer<T> {
    /// Host staging succeeded; `load` is `Some` when the scheduler node must answer it, and
    /// `done` tells the waiting preparation thread how it was answered.
    Ready {
        load: Option<T>,
        done: Option<Sender<Result<()>>>,
    },
    /// Host staging failed before reaching the boundary.
    Failed(String),
    /// The generation was discarded or cancelled (locally or by the scheduler node) before the
    /// boundary ran.
    Cancelled(String),
}

impl<T> StageTable<T> {
    fn finish_early(&self, generation: u64, result: std::result::Result<(), String>) {
        let mut state = lock(&self.state);
        state.prune_stale(generation);
        if matches!(
            state.entries.get(&generation),
            Some(StagedPeer::Cancelled(_))
        ) {
            return;
        }
        let entry = match result {
            Ok(()) => StagedPeer::Ready {
                load: None,
                done: None,
            },
            Err(reason) => StagedPeer::Failed(reason),
        };
        state.entries.insert(generation, entry);
        self.changed.notify_all();
    }

    fn stage(
        &self,
        generation: u64,
        work: T,
        phase: &str,
    ) -> Result<crossbeam_channel::Receiver<Result<()>>> {
        let (done_tx, done_rx) = crossbeam_channel::bounded(1);
        let mut state = lock(&self.state);
        state.prune_stale(generation);
        if let Some(reason) = &state.closed {
            bail!("the peer link closed before {phase} generation {generation}: {reason}");
        }
        if let Some(StagedPeer::Cancelled(reason)) = state.entries.get(&generation) {
            bail!("generation {generation} was cancelled before {phase}: {reason}");
        }
        state.entries.insert(
            generation,
            StagedPeer::Ready {
                load: Some(work),
                done: Some(done_tx),
            },
        );
        self.changed.notify_all();
        Ok(done_rx)
    }

    fn stage_and_wait(&self, generation: u64, work: T, phase: &str) -> Result<()> {
        let done_rx = self.stage(generation, work, phase)?;
        done_rx
            .recv()
            .map_err(|_| anyhow!("generation {generation} was cancelled before {phase}"))?
    }

    /// Waits on explicit state transitions (staged ready, peer staging failure, explicit
    /// cancellation from the scheduler node or local rollback, or peer link close/disconnect)
    /// without relying on an unrelated build timeout, and returns `view` of what was staged:
    /// `None` when the generation staged nothing for the scheduler node to answer, whose entry
    /// ends here.
    fn await_staged<R>(
        &self,
        generation: u64,
        phase: &str,
        view: impl FnOnce(&T) -> R,
    ) -> Result<Option<R>> {
        let mut state = lock(&self.state);
        loop {
            if let Some(reason) = &state.closed {
                bail!(
                    "the peer link closed while waiting for generation {generation}'s {phase}: \
                     {reason}"
                );
            }
            match state.entries.get(&generation) {
                Some(StagedPeer::Ready { load, .. }) => {
                    let viewed = load.as_ref().map(view);
                    if viewed.is_none() {
                        state.entries.remove(&generation);
                    }
                    return Ok(viewed);
                }
                Some(StagedPeer::Failed(reason)) => {
                    let reason = reason.clone();
                    state.entries.remove(&generation);
                    bail!("staging generation {generation}'s {phase} failed: {reason}");
                }
                Some(StagedPeer::Cancelled(reason)) => {
                    // Retain the terminal `Cancelled` tombstone (reclaimed by `prune_stale`) so a
                    // peer prepare thread that arrives in `stage_and_wait` /
                    // `stage_prepare_and_wait` after `peer-operations` wakes still observes the
                    // cancellation instead of parking indefinitely in `done_rx.recv()`.
                    let reason = reason.clone();
                    bail!(
                        "generation {generation} was cancelled while staging its {phase}: {reason}"
                    );
                }
                None => {}
            }
            state = self
                .changed
                .wait(state)
                .unwrap_or_else(|poisoned| poisoned.into_inner());
        }
    }

    /// Answers what generation `generation` staged with `answer` and tells the waiting
    /// preparation thread the outcome; nothing to answer when it staged nothing.
    fn run(
        &self,
        generation: u64,
        phase: &str,
        answer: impl FnOnce(T) -> Result<()>,
    ) -> Result<()> {
        let entry = {
            let mut state = lock(&self.state);
            if let Some(reason) = &state.closed {
                bail!("the peer link closed before {phase} generation {generation}: {reason}");
            }
            if let Some(StagedPeer::Cancelled(reason)) = state.entries.get(&generation) {
                // Keep the `Cancelled` tombstone intact for any late-arriving prepare thread.
                bail!("generation {generation} was cancelled before {phase}: {reason}");
            }
            state.entries.remove(&generation)
        };
        let (load, done) = match entry {
            Some(StagedPeer::Ready { load, done }) => (load, done),
            Some(StagedPeer::Failed(reason)) => {
                bail!("staging generation {generation}'s {phase} failed: {reason}");
            }
            Some(StagedPeer::Cancelled(_)) => {
                unreachable!("Cancelled handled before removing entry")
            }
            None => return Ok(()),
        };
        let result = match load {
            Some(load) => answer(load),
            None => Ok(()),
        };
        match result {
            Ok(()) => {
                if let Some(done) = done {
                    let _ = done.send(Ok(()));
                }
                Ok(())
            }
            Err(error) => {
                let message = format!("{error:#}");
                if let Some(done) = done {
                    let _ = done.send(Err(anyhow!("{message}")));
                }
                Err(error)
            }
        }
    }

    fn cancel(&self, generation: u64, reason: String) {
        let parked = {
            let mut state = lock(&self.state);
            state.prune_stale(generation);
            let prev = state
                .entries
                .insert(generation, StagedPeer::Cancelled(reason.clone()));
            self.changed.notify_all();
            match prev {
                Some(StagedPeer::Ready {
                    done: Some(done), ..
                }) => Some(done),
                _ => None,
            }
        };
        if let Some(done) = parked {
            let _ = done.send(Err(anyhow!(
                "generation {generation} was cancelled: {reason}"
            )));
        }
    }

    fn close(&self, reason: String) {
        let parked: Vec<(u64, Sender<Result<()>>)> = {
            let mut state = lock(&self.state);
            let close_reason = state.closed.get_or_insert(reason).clone();
            let drained: Vec<_> = state
                .entries
                .drain()
                .filter_map(|(generation, entry)| match entry {
                    StagedPeer::Ready {
                        done: Some(done), ..
                    } => Some((generation, done)),
                    _ => None,
                })
                .collect();
            self.changed.notify_all();
            let _ = close_reason;
            drained
        };
        let reason = lock(&self.state)
            .closed
            .clone()
            .unwrap_or_else(|| "peer link closed".to_owned());
        for (generation, done) in parked {
            let _ = done.send(Err(anyhow!(
                "the peer link closed while waiting for generation {generation}: {reason}"
            )));
        }
    }
}

/// The rendezvous on a peer process between its preparation thread (which compiles, profiles,
/// and stages generation updates in the background on `Prepare`) and its operations thread
/// (which answers the scheduler node), one table per step of a generation's preparation, in the
/// order the scheduler node asks them:
///
/// - **Phase 1 (`load`)**: pre-prepare CUDA module loads needed before off-boundary
///   `Plan::Shapes` model opening (`DataOperation::AwaitModules` / `DataOperation::LoadModules`).
/// - **Room (`room`)**: the bytes each GPU of the peer needs room for before the peer maps what
///   its measured shapes take of their own (`DataOperation::AwaitRoom` /
///   `DataOperation::RoomMade`). A peer holds no Storage Server session over the epoch's KV
///   cache, so the scheduler node gives back the tail that makes the room
///   (`operations::make_own_room`) and only then lets the peer raise its quota.
/// - **Phase 2 (`prepare`)**: synchronized `worker.prepare` (and any combined in-place CUDA module
///   load) executed across all local and peer ranks with zero batches in flight
///   (`DataOperation::AwaitPrepare` / `DataOperation::PrepareWorkers`).
///
/// Every generation passes the three tables in this order on both sides: a peer resolves Phase 1
/// before it asks for room, since the scheduler node asks for room only once every peer's Phase 1
/// ended, and it raises no quota before the room is made.
#[derive(Default)]
pub(crate) struct PeerModules {
    load: StageTable<BoundaryJob>,
    room: StageTable<Needed>,
    prepare: StageTable<BoundaryJob>,
}

impl PeerModules {
    /// Records that generation `generation` finished host staging without needing any step of
    /// the scheduler node (`Ok(())`) or failed before reaching Phase 1 (`Err(reason)`).
    pub(crate) fn finish_early(&self, generation: u64, result: std::result::Result<(), String>) {
        self.load.finish_early(generation, result.clone());
        self.room.finish_early(generation, result.clone());
        self.prepare.finish_early(generation, result);
    }

    /// Records that generation `generation` ended after Phase 1 and before it asked for room
    /// ([`Self::ask_room`]), with no step left for the scheduler node (`Ok`) or failed (`Err`).
    pub(crate) fn finish_room_early(
        &self,
        generation: u64,
        result: std::result::Result<(), String>,
    ) {
        self.room.finish_early(generation, result.clone());
        self.prepare.finish_early(generation, result);
    }

    /// Records that generation `generation` ended after its room was answered without entering
    /// Phase 2 (`Err`) or with no Phase 2 work (`Ok`).
    pub(crate) fn finish_prepare_early(
        &self,
        generation: u64,
        result: std::result::Result<(), String>,
    ) {
        self.prepare.finish_early(generation, result);
    }

    /// Publishes Phase 1 `load` for generation `generation` and waits until the scheduler node
    /// executes it inside a batch boundary (`DataOperation::LoadModules`) or cancels it.
    pub(crate) fn stage_and_wait(&self, generation: u64, load: BoundaryJob) -> Result<()> {
        self.load
            .stage_and_wait(generation, load, "loading modules")
    }

    /// Records that generation `generation` needs no Phase 1 load, before the preparation goes on
    /// to measure its shapes and ask for their room: the scheduler node asks for room only once
    /// Phase 1 ended on every peer.
    pub(crate) fn skip_load(&self, generation: u64) {
        self.load.finish_early(generation, Ok(()));
    }

    /// Asks the scheduler node for `needed`, the bytes each GPU of this peer needs room for
    /// before the preparation maps what generation `generation`'s shapes take of their own,
    /// and waits until it made that room (`DataOperation::RoomMade`). A GPU of no bytes is not
    /// asked for, and a peer that needs none goes on at once.
    ///
    /// # Errors
    ///
    /// The scheduler node's refusal, which cancels the generation with the exact bytes the
    /// epoch's KV cache could not give back, or the peer link's close.
    pub(crate) fn ask_room(&self, generation: u64, needed: Needed) -> Result<()> {
        let needed: Needed = needed.into_iter().filter(|&(_, bytes)| bytes > 0).collect();
        if needed.is_empty() {
            self.room.finish_early(generation, Ok(()));
            return Ok(());
        }
        self.room
            .stage_and_wait(generation, needed, "making room for")
    }

    /// Publishes Phase 2 `prepare` for generation `generation` (after Phase 1 and the room have
    /// been answered) and waits until the scheduler node executes it inside a quiescent batch
    /// boundary (`DataOperation::PrepareWorkers`) or cancels it.
    pub(crate) fn stage_prepare_and_wait(
        &self,
        generation: u64,
        prepare: BoundaryJob,
    ) -> Result<()> {
        self.prepare
            .stage_and_wait(generation, prepare, "preparing workers")
    }

    /// Marks Phase 1 as needing no separate boundary load and the generation as needing no room,
    /// and stages `prepare` (which combines any in-place CUDA module load with `worker.prepare`)
    /// into Phase 2, then waits until the scheduler node runs `DataOperation::PrepareWorkers`
    /// inside one quiescent batch boundary.
    pub(crate) fn stage_combined_and_wait(
        &self,
        generation: u64,
        prepare: BoundaryJob,
    ) -> Result<()> {
        // Stage Phase 2 before waking Phase 1 so the scheduler node's immediate `AwaitRoom` and
        // `AwaitPrepare` find their entries ready without extra waiting.
        let done_rx = self
            .prepare
            .stage(generation, prepare, "preparing workers")?;
        self.room.finish_early(generation, Ok(()));
        self.load.finish_early(generation, Ok(()));
        done_rx.recv().map_err(|_| {
            anyhow!("generation {generation} was cancelled before preparing workers")
        })?
    }

    /// Waits on the peer's operations thread until Phase 1 staging for `generation` completes (or
    /// the generation is cancelled or the peer link closes) and returns whether
    /// `DataOperation::LoadModules` must run inside a boundary.
    pub(crate) fn await_staged(&self, generation: u64) -> Result<bool> {
        self.load
            .await_staged(generation, "modules", |_| ())
            .map(|staged| staged.is_some())
    }

    /// Executes Phase 1 staged CUDA module load for `generation`.
    pub(crate) fn run_load(&self, background: &Background, generation: u64) -> Result<()> {
        self.load
            .run(generation, "loading modules", |load| load(background))
    }

    /// Waits on the peer's operations thread until the preparation of `generation` asked for room
    /// or went past it (or the generation is cancelled or the peer link closes) and returns the
    /// bytes each GPU of this peer needs room for; none when it needs no room.
    pub(crate) fn await_room(&self, generation: u64) -> Result<Needed> {
        self.room
            .await_staged(generation, "room", Needed::clone)
            .map(Option::unwrap_or_default)
    }

    /// Tells the preparation of `generation` that the scheduler node made the room it asked for
    /// ([`Self::ask_room`]), so it raises its quota for its shapes.
    pub(crate) fn room_made(&self, generation: u64) -> Result<()> {
        self.room.run(generation, "making room for", |_| Ok(()))
    }

    /// Waits on the peer's operations thread until Phase 2 staging for `generation` completes (or
    /// the generation is cancelled or the peer link closes) and returns whether
    /// `DataOperation::PrepareWorkers` must run inside a quiescent boundary.
    pub(crate) fn await_prepare(&self, generation: u64) -> Result<bool> {
        self.prepare
            .await_staged(generation, "worker preparation", |_| ())
            .map(|staged| staged.is_some())
    }

    /// Executes Phase 2 staged worker preparation (and any combined CUDA module load) for
    /// `generation`.
    pub(crate) fn run_prepare(&self, background: &Background, generation: u64) -> Result<()> {
        self.prepare
            .run(generation, "preparing workers", |prepare| {
                prepare(background)
            })
    }

    /// Cancels any pending staged work or room request for `generation`, waking both the
    /// preparation thread and the peer operations thread with `reason`.
    pub(crate) fn cancel(&self, generation: u64, reason: impl Into<String>) {
        let reason = reason.into();
        self.load.cancel(generation, reason.clone());
        self.room.cancel(generation, reason.clone());
        self.prepare.cancel(generation, reason);
    }

    /// Marks the peer link closed with `reason`, waking any waiting thread across every table so
    /// disconnect or shutdown never blocks.
    pub(crate) fn close(&self, reason: impl Into<String>) {
        let reason = reason.into();
        self.load.close(reason.clone());
        self.room.close(reason.clone());
        self.prepare.close(reason);
    }
}

#[cfg(test)]
mod tests;
