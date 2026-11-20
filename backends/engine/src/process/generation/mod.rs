//! A serving engine's generation update:
//! the jobs that make the next generation of kernel modules and of the deployment's schedule
//! ready beside the serving one, switch to it at one batch boundary, and end its trial in a commit
//! or a rollback.
//!
//! The engine numbers its generations; the workers hold
//! each device's generation of kernels (`ops::Generation`): the one that serves and, during an
//! update, the one prepared beside it or kept through the trial, with the graphs of each. The
//! schedulers hold the schedule (`uniserve::schedule::Schedule`, through a registry of the built-in
//! package and the deployment's module), and the one a switch replaced until the commit.
//!
//! - **Prepare**: [`kernels`]
//!   compiles and loads the modules the generation's launch tables name that the serving one
//!   lacks and has every worker hand the buckets whose kernels changed to its capture thread,
//!   which captures them while the worker serves; [`schedule`] builds the deployment's module and
//!   registers it once, so that a module that fails fails the preparation and not the switch;
//!   [`compare`] computes every call of a function the
//!   generation changes by both sides on the batches the schedulers serve ([`shadow`]) and
//!   collects what no rank could compare. Serving is untouched, and [`discard`] gives back what
//!   a preparation built.
//! - **Switch**: [`switch`]: the schedule and the batches' stamps at one boundary of every
//!   scheduler, then each bucket of the kernels as soon as every rank installed it, then the
//!   kernels whole; the trial begins once the last bucket switched.
//! - **Trial**: [`commit`] releases the kept generation after its last batch; [`rollback`] serves
//!   the kept generation again from one boundary.
//!
//! A generation of other graph options (`proto::config::GraphOptions`: the buckets, the
//! candidates, the drafts) shapes the runners otherwise: [`kernels`] measures every runner's
//! shape under them (`Worker::measure`), compiles and loads the modules their buckets launch
//! beside the serving ones, makes the room their graphs and storage take beside what serves, maps
//! a region for a shape whose peak the runner's region does not hold, and has every worker
//! prepare the shapes, whose every bucket its capture thread captures. Such a generation switches
//! whole, at the boundary its schedule switches at, with every scheduler's limits
//! ([`Message::SetGraphs`]); a request's recurrent state is blocks of the cache's pool, which
//! every shape addresses alike. Its commit releases the regions it replaced, and its rollback the
//! ones it mapped.
//!
//! The ranks of the epoch's peers switch, commit and roll back with this process's, in the order
//! of every group's jobs, through the node's route (`Route::switch`); each peer prepares from its
//! own daemon's command, and a shadow pass waits for every
//! peer's preparation before its shadow batches reach them (`WeightBinding::prepared`); what a
//! peer's ranks could not compare is asked once the pass ended, so it covers the shadow batches
//! that reached them (`WeightBinding::uncompared_by_peers`).

use std::collections::{BTreeMap, BTreeSet};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use crate::worker::completion::{Status, Submission};
use anyhow::{Context as _, Result, anyhow, bail};
use crossbeam_channel::{RecvTimeoutError, Sender};
use service::lock;

use crate::batch::Generations;
use crate::runner::{GraphOptions, RunnerId};
use crate::scheduler::GraphLimits;
use crate::worker::{Measured, Reshape, Worker};

use super::epoch::{PeerModules, ask, at_boundary, every, stopped};
use crate::executor::{Route, Shadow};
use crate::process::binding::{UpdateRoom, WeightBinding};
use crate::scheduler::Message;

/// Each worker's runners' shapes under a generation's graph options, in the workers' order
/// ([`Worker::measure`]); empty for a generation of the serving options.
pub(crate) type Shapes = Vec<Vec<Option<Measured>>>;

/// A generation's graph options where they differ from the serving ones: as the daemon states
/// them, which every peer's process is told with what it measures, and as this process's runners
/// take them, of the deployment's buckets bounds (`crate::process::shapes::runner_options`).
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Options {
    pub(crate) stated: proto::config::GraphOptions,
    pub(crate) runners: GraphOptions,
    /// Whether CUPTI samples the graphs' program counters otherwise than for the serving ones,
    /// so every bucket of every runner is captured again.
    pub(crate) recapture: bool,
    /// The functions a generation of another deployment module changes, by the paths their
    /// kernels are registered at, and the update's tolerance ([`crate::worker::Reshape`]).
    pub(crate) compared: (Vec<String>, f32),
}

/// Makes generation `generation` of kernels ready beside the serving one on every worker
/// (`Prepare`, the architecture documentation).
///
/// Every call a launch table of the devices names the modules its kernel reached (`ops::call`):
/// those a device's serving generation lacks are compiled through the compile cache and loaded on
/// the device, in its own context, and every module the serving generation holds stays the same
/// loaded image, with the graphs that launch it. Each worker then begins the device's generation
/// beside the serving one and hands its buckets to its capture thread, which captures again those
/// whose kernels changed while the worker serves ([`Worker::prepare`]); this returns once every
/// worker began. A worker of no device loads nothing. When the generation lacks no module, places
/// the probes where the serving one does and shapes no runner otherwise, it changes no kernel: no
/// worker prepares anything, and the generation's switch takes no graph.
///
/// With `options`, the generation's graph options where they differ from the serving ones, every
/// runner they shape is measured under them first ([`Worker::measure`]): the modules its buckets
/// launch join the ones loaded, and every worker prepares its runners' shapes, whose every bucket
/// is captured ([`Worker::prepare`]). A shape whose region's peak the runner's region does not
/// hold computes in a region of its own, which `binding` maps for the generation once the room is
/// made.
///
/// Before any worker begins, `room` is given the operators whose graphs are captured again and
/// the measured shapes, so the device memory the update takes beside the serving graphs is made
/// ([`update_room`]).
///
/// # Errors
///
/// Options a runner cannot serve in place, a module that does not compile or load, the room or
/// a region that could not be made, or a device that did not prepare the generation: what was
/// prepared is given back on every device, and serving is untouched.
pub(crate) fn kernels(
    workers: &[Arc<Worker>],
    (generation, options): (u64, Option<&Options>),
    binding: &Arc<WeightBinding>,
    peer_modules: Option<&Arc<PeerModules>>,
    boundary: &dyn Fn(Box<dyn FnOnce() -> Result<()> + Send>) -> Result<()>,
    room: &dyn Fn(&BTreeSet<String>, &Shapes) -> Result<()>,
) -> Result<()> {
    let staged = stage_kernels(workers, (generation, options), binding);
    let staged = match staged {
        Ok(staged) => staged,
        Err(error) => {
            if let Some(peer_modules) = peer_modules {
                peer_modules.finish_early(generation, Err(format!("{error:#}")));
            }
            return Err(error);
        }
    };

    let Some((held, shapes, reshaping, recaptured, prepared)) = staged else {
        if let Some(peer_modules) = peer_modules {
            peer_modules.finish_early(generation, Ok(()));
            return Ok(());
        }
        // Even when the scheduler node's own ranks lack no modules, a peer (e.g. another pipeline
        // stage) may need to load new modules inside the scheduler node's batch boundary.
        if binding.has_peers() && binding.await_peer_modules(generation)? {
            let peer_binding = Arc::clone(binding);
            boundary(Box::new(move || {
                peer_binding
                    .load_peer_modules(generation)
                    .map_err(anyhow::Error::from)
            }))?;
        }
        return Ok(());
    };

    // Every uncached module's CUDA driver load (`cuLibraryLoadData` / `cuKernelGetFunction`) runs
    // inside one brief batch boundary with zero NCCL collectives in flight on any rank (local or
    // peer), avoiding AB-BA deadlocks on the CUDA driver lock during TP2+/TP4+ serving.
    let compiler = crate::modules::kernels::compiler();
    let local_needs_load = prepared
        .iter()
        .flatten()
        .any(|(_, staged)| staged.needs_load());
    let installed = if let Some(peer_modules) = peer_modules {
        if !local_needs_load {
            peer_modules.finish_early(generation, Ok(()));
            finish_prepared(compiler, prepared)?
        } else {
            let (tx, rx) = crossbeam_channel::bounded(1);
            peer_modules.stage_and_wait(
                generation,
                Box::new(move || {
                    let loaded = finish_prepared(compiler, prepared)?;
                    let _ = tx.send(loaded);
                    Ok(())
                }),
            )?;
            rx.recv()
                .map_err(|_| anyhow!("peer module load returned no images"))?
        }
    } else {
        // Wait for peers to finish compiling/reading off-boundary before pausing any scheduler.
        let peers_need_load = binding.await_peer_modules(generation)?;
        if !local_needs_load && !peers_need_load {
            finish_prepared(compiler, prepared)?
        } else {
            let (tx, rx) = crossbeam_channel::bounded(1);
            let peer_binding = peers_need_load.then(|| Arc::clone(binding));
            boundary(Box::new(move || {
                let loaded = match peer_binding {
                    Some(peer_binding) => std::thread::scope(|scope| {
                        let peers = scope.spawn(|| {
                            peer_binding
                                .load_peer_modules(generation)
                                .map_err(anyhow::Error::from)
                        });
                        let local = finish_prepared(compiler, prepared);
                        let peers = peers
                            .join()
                            .map_err(|_| anyhow!("loading peer modules panicked"))?;
                        peers?;
                        local
                    })?,
                    None => finish_prepared(compiler, prepared)?,
                };
                let _ = tx.send(loaded);
                Ok(())
            }))?;
            rx.recv()
                .map_err(|_| anyhow!("boundary module load returned no images"))?
        }
    };

    room(&recaptured, &shapes).context("making the room the generation's graphs take")?;
    let reshapes = match options {
        Some(options) if reshaping => {
            // The model a generation of other drafts serves its shapes with loads into the room
            // made for it, before any region is mapped.
            let models = binding
                .load_models(workers, generation, &options.runners)
                .context("loading the model the generation serves with")?;
            let reshapes = regions(workers, binding, generation, options, (&shapes, models));
            if reshapes.is_err()
                && let Err(error) = binding.release_models(generation)
            {
                tracing::warn!(%error, generation, "a generation's models were not given back");
            }
            reshapes?
        }
        _ => vec![None; workers.len()],
    };

    // One generation per device: a kernel belongs to the context that loaded it. Beginning a
    // preparation runs no forward, so every worker begins at once.
    let submitted = held
        .iter()
        .zip(installed)
        .zip(workers.iter().zip(reshapes))
        .map(|((kernels, modules), (worker, reshape))| {
            let next = kernels.next(generation).with_modules(modules);
            worker.prepare(Arc::new(next), reshape)
        })
        .collect();
    if let Err(failure) = ended(submitted, &format!("preparing generation {generation}")) {
        if let Err(error) = discard(&[], workers, binding, generation) {
            tracing::warn!(%error, generation, "a preparation that failed was not given back");
        }
        return Err(failure);
    }
    Ok(())
}

/// Host-side staging for [`kernels`]: releases stale regions/models, measures reshaped options,
/// resolves missing module keys, and compiles/reads uncached module artifacts from disk without
/// calling CUDA. Returns `None` when the generation needs no kernel preparation on this process.
#[expect(
    clippy::type_complexity,
    reason = "internal staging tuple unpacked immediately by `kernels`"
)]
fn stage_kernels(
    workers: &[Arc<Worker>],
    (generation, options): (u64, Option<&Options>),
    binding: &WeightBinding,
) -> Result<
    Option<(
        Vec<Arc<ops::Generation>>,
        Shapes,
        bool,
        BTreeSet<String>,
        Vec<Option<(platform::DeviceId, crate::modules::kernels::PreparedModules)>>,
    )>,
> {
    // A region of a generation before this one that a peer's process could not give back as its
    // rollback was told, since its ranks still addressed it, is given back now.
    binding
        .release_regions_before(generation)
        .context("giving back the regions of earlier generations")?;
    binding
        .release_models_before(generation)
        .context("giving back the models of earlier generations")?;
    let held = serving_kernels(workers)?;
    let serving_keys = launched_keys(workers)?;
    let shapes = match options {
        Some(options) => measure(workers, binding, &options.runners)?,
        None => Shapes::new(),
    };
    let keys = shaped_keys(&serving_keys, &shapes);
    let reshaping = shapes.iter().flatten().any(Option::is_some);

    // Every call of a registered kernel names the modules it reached: those of the shapes'
    // launch tables a device's serving generation lacks are compiled and loaded on it.
    let mut wanted: BTreeSet<compile::Key> = BTreeSet::new();
    for (operator, entries) in &keys {
        for entry in entries {
            // A registered kernel's call names the path it resolved to, its identity and the
            // keys of its modules, separated by spaces (`ops::call`).
            if !entry.contains(' ') {
                bail!(
                    "the generation launches `{operator}` `{entry}`, which no registered kernel \
                     computes"
                );
            }
            for word in entry.split(' ').skip(2) {
                wanted.insert(compile::Key::parse(word)?);
            }
        }
    }
    // A generation that places the probes elsewhere captures every bucket again, whatever
    // kernels it replaces.
    let moved = held.first().is_some_and(|serving| {
        crate::profiling::markers::Markers::installed()
            .is_some_and(|markers| markers.moved(serving.number(), generation))
    });
    let missing = held
        .iter()
        .any(|kernels| wanted.iter().any(|key| kernels.module(key).is_none()));
    if !missing && !moved && !reshaping {
        return Ok(None);
    }
    // A generation that places the probes elsewhere or shapes the runners otherwise captures
    // every graph again; one that only adds modules captures the buckets that launch them.
    let recaptured: BTreeSet<String> = keys.keys().cloned().collect();

    // Compile and read every missing module on the host before pausing any scheduler.
    let compiler = crate::modules::kernels::compiler();
    let mut prepared = Vec::with_capacity(workers.len());
    for (worker, kernels) in workers.iter().zip(&held) {
        let lacking: BTreeSet<compile::Key> = wanted
            .iter()
            .filter(|key| kernels.module(key).is_none())
            .cloned()
            .collect();
        prepared.push(match (worker.device(), compiler) {
            (Some(device), Some(compiler)) if !lacking.is_empty() => {
                let staged = compiler.prepare_load(device, &lacking).with_context(|| {
                    format!("staging the generation's modules for device {}", device.0)
                })?;
                Some((device, staged))
            }
            _ => None,
        });
    }
    Ok(Some((held, shapes, reshaping, recaptured, prepared)))
}

/// One device's loaded module images, keyed by compile key.
type DeviceModules = Vec<(compile::Key, Arc<ops::Image>)>;

/// Finishes CUDA loading for every device's [`PreparedModules`] (no-op for entries whose modules
/// were already in the process cache).
fn finish_prepared(
    compiler: Option<&'static crate::modules::kernels::Compiler>,
    prepared: Vec<Option<(platform::DeviceId, crate::modules::kernels::PreparedModules)>>,
) -> Result<Vec<DeviceModules>> {
    let mut installed = Vec::with_capacity(prepared.len());
    for entry in prepared {
        installed.push(match (entry, compiler) {
            (Some((device, staged)), Some(compiler)) => {
                compiler.finish_load(staged).with_context(|| {
                    format!("loading the generation's modules on device {}", device.0)
                })?
            }
            _ => Vec::new(),
        });
    }
    Ok(installed)
}

/// Every worker's runners' shapes under `options`, in the workers' order ([`Worker::measure`]).
/// Options of other drafts are measured with the model they load (`WeightBinding::meta_models`),
/// and the device bytes of the weights that load adds count in the extra of the worker's first
/// shape, its causal runner's.
///
/// # Errors
///
/// Options a runner cannot serve in place, a model the drafts cannot load, or a worker that
/// closed.
pub(crate) fn measure(
    workers: &[Arc<Worker>],
    binding: &WeightBinding,
    options: &GraphOptions,
) -> Result<Shapes> {
    let models = binding
        .meta_models(workers, options)
        .context("loading the model the generation serves with over meta weights")?;
    workers
        .iter()
        .zip(models)
        .enumerate()
        .map(|(rank, (worker, model))| {
            let (model, weights) = match model {
                Some((model, weights)) => (Some(model), weights),
                None => (None, 0),
            };
            let mut shapes = worker
                .measure(options, model)
                .with_context(|| format!("measuring the shapes of worker {rank}'s runners"))?;
            if let Some(first) = shapes.iter_mut().flatten().next() {
                first.extra = first.extra.saturating_add(weights);
            }
            Ok(shapes)
        })
        .collect()
}

/// The keys a generation's devices launch: `serving`'s, and those of every shape of `shapes`.
fn shaped_keys(
    serving: &BTreeMap<String, BTreeSet<String>>,
    shapes: &Shapes,
) -> BTreeMap<String, BTreeSet<String>> {
    let mut keys = serving.clone();
    for measured in shapes.iter().flatten().flatten() {
        for (operator, key) in &measured.keys {
            keys.entry(operator.as_ref().to_owned())
                .or_default()
                .insert(key.clone());
        }
    }
    keys
}

/// What each worker prepares of a generation of `options` whose shapes `shapes` measured: the
/// options, and for each runner the region its shape computes in with the bytes of a replay's
/// input values. A shape whose peak its runner's region holds computes there; any other in a
/// region of its own, which `binding` maps on the runner's device for `generation` until the
/// generation commits, which replaces the runner's region with it, or is given back.
///
/// # Errors
///
/// A region the device or its quota cannot map: the regions mapped before it are given back.
fn regions(
    workers: &[Arc<Worker>],
    binding: &WeightBinding,
    generation: u64,
    options: &Options,
    (shapes, models): (&Shapes, Vec<Option<crate::runner::model::Model>>),
) -> Result<Vec<Option<Arc<Reshape>>>> {
    let mut reshapes = Vec::with_capacity(workers.len());
    for ((worker, measured), model) in workers.iter().zip(shapes).zip(models) {
        let mut regions = Vec::with_capacity(measured.len());
        for (index, shape) in measured.iter().enumerate() {
            let Some(shape) = shape else {
                regions.push((None, 0));
                continue;
            };
            let region = if shape.peak > shape.region {
                let runner = binding
                    .runner_of(worker, shape.region_base)
                    .unwrap_or_else(|| RunnerId(u32::try_from(index).unwrap_or(u32::MAX)));
                let opened = binding.open_region(worker, runner, generation, shape.peak);
                if let Err(error) = &opened
                    && let Err(released) = binding.release_regions(generation)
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
            regions.push((region, shape.values));
        }
        reshapes.push(Some(Arc::new(Reshape {
            options: options.runners.clone(),
            model,
            regions,
            recapture: options.recapture,
            compared: options.compared.clone(),
        })));
    }
    Ok(reshapes)
}

/// Every launch entry the devices' forwards launch, by operator: the entries of every profiled
/// bucket of every runner of `workers` (`Graphs::keys`). A generation of other graph options adds
/// its shapes' entries ([`shaped_keys`]).
///
/// # Errors
///
/// A worker that closed.
fn launched_keys(workers: &[Arc<Worker>]) -> Result<BTreeMap<String, BTreeSet<String>>> {
    let mut keys: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    for worker in workers {
        let launched = worker.call("reading the kernels the rank launches", |runners| {
            Ok(runners
                .iter()
                .flat_map(|runner| runner.graphs().keys())
                .collect::<Vec<_>>())
        })?;
        for (operator, key) in launched {
            keys.entry(operator.into_owned()).or_default().insert(key);
        }
    }
    Ok(keys)
}

/// What a generation update would take on every rank's device, this process's ranks then every
/// peer's ([`update_room`]), measured without loading anything: with `recapture`, a generation that
/// places the probes elsewhere, every graph is captured again; with `options`, the generation's
/// graph options where they differ from the serving ones, so are the graphs of every shape they
/// give the runners, beside the storage and the regions those take ([`kernels`]). None when it
/// captures nothing again. What a validation of a change reports before the change begins
/// (`MeasureRoom`).
///
/// # Errors
///
/// Options a runner cannot serve in place, a worker that closed, or a rank's quota or device that
/// cannot be read, here or on a peer.
pub(crate) fn room(
    workers: &[Arc<Worker>],
    binding: &WeightBinding,
    (recapture, options): (bool, Option<&Options>),
) -> Result<Vec<UpdateRoom>> {
    let shapes = match options {
        Some(options) => measure(workers, binding, &options.runners)?,
        None => Shapes::new(),
    };
    if !recapture && !shapes.iter().flatten().any(Option::is_some) {
        return Ok(Vec::new());
    }
    let stated = options.map(|options| &options.stated);
    let every: BTreeSet<String> = shaped_keys(&launched_keys(workers)?, &shapes)
        .keys()
        .cloned()
        .collect();
    update_room(workers, binding, &every, (&shapes, stated))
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
            let kernels = worker.call("reading the generation the rank serves", |runners| {
                runners
                    .first()
                    .map(|runner| runner.graphs().kernels())
                    .ok_or(crate::worker::Error::State("the rank holds no runner"))
            })?;
            Ok(kernels)
        })
        .collect()
}

/// The deployment's module of `package`, its root package, built and registered once on a
/// registry of the built-in packages, so that a module that does not build or whose `main` fails
/// fails the preparation, with serving untouched, rather than the switch; `None` for a deployment
/// without one, whose schedulers serve the built-in schedule.
///
/// # Errors
///
/// The build's failure, or the module's.
pub(crate) fn schedule(
    package: Option<&proto::config::Package>,
) -> Result<Option<registry::Module>> {
    let Some(package) = package else {
        return Ok(None);
    };
    let module = crate::package::module(package).with_context(|| {
        format!(
            "building the deployment's module from {}",
            package.directory
        )
    })?;
    crate::scheduler::Scheduler::check_schedule(&module)
        .map_err(|fault| anyhow!("the deployment's schedule: {fault}"))?;
    Ok(Some(module))
}

/// Compares the functions generation `generation` changes (`changed`, the paths their kernels are
/// registered at) with the serving ones on every rank, this process's and its peers': waits until
/// every peer's own preparation of the generation ended, runs the shadow pass when a function
/// changed ([`shadow`]), and returns what the ranks could not compare once the pass ended, this
/// process's workers' then every peer's in rank order, without repeats. Nothing is uncompared
/// when no function changed.
///
/// # Errors
///
/// A peer whose preparation failed or did not end within its bound, the shadow pass's failure,
/// or a peer's failure to respond.
pub(crate) fn compare(
    shadows: &[Arc<Mutex<Shadow>>],
    workers: &[Arc<Worker>],
    binding: &WeightBinding,
    generation: u64,
    changed: &[String],
    bound: Duration,
) -> Result<Vec<String>> {
    // No shadow batch of the generation reaches a peer's ranks before they hold it.
    binding.prepared(generation)?;
    if changed.is_empty() {
        return Ok(Vec::new());
    }

    shadow(shadows, workers, generation, changed, bound)?;
    let mut uncompared = self::uncompared(workers);
    for entry in binding.uncompared_by_peers()? {
        if !uncompared.contains(&entry) {
            uncompared.push(entry);
        }
    }
    Ok(uncompared)
}

/// What `workers` have no comparison for in the generation update in flight, each with the
/// reason, in the workers' order and without repeats ([`Worker::uncompared`]).
pub(crate) fn uncompared(workers: &[Arc<Worker>]) -> Vec<String> {
    let mut uncompared: Vec<String> = Vec::new();
    for worker in workers {
        for entry in worker.uncompared() {
            if !uncompared.contains(&entry) {
                uncompared.push(entry);
            }
        }
    }
    uncompared
}

/// Compares each changed function of generation `generation`, which every rank has prepared, with
/// the serving one on the batches the schedulers serve: a pass of every scheduler's [`Shadow`]
/// runs each batch of a group and shape it has not shadowed as a shadow batch of the generation,
/// whose paired forward computes every call of a changed function by both sides and compares
/// them within the update's tolerance. What a rank could not compare its worker states once the
/// pass ended ([`uncompared`]).
///
/// A pass responds once its shadow batches ended. Until this process's `workers` paired a batch
/// (`Worker::paired`: a shape the runner cannot pair, such as a prompt of a model that keeps a
/// recurrent state, is reported uncompared and compares nothing), a further pass is opened over
/// the next batches, so a changed function is compared on the first shape of live traffic that
/// pairs. An engine whose running requests run no paired step within `bound`
/// (`worker_config.compare_timeout`) compares nothing: the update is abandoned, naming the
/// functions that changed (`changed`) and why no batch paired, rather than passed without the
/// comparison.
///
/// # Errors
///
/// A call beyond the tolerance, a shadow batch that failed, or no pass paired within `bound`;
/// every pass is ended then.
pub(crate) fn shadow(
    shadows: &[Arc<Mutex<Shadow>>],
    workers: &[Arc<Worker>],
    generation: u64,
    changed: &[String],
    bound: Duration,
) -> Result<()> {
    let deadline = Instant::now() + bound;
    let paired = || workers.iter().map(|worker| worker.paired()).sum::<u64>();

    loop {
        let mut replies = Vec::with_capacity(shadows.len());
        for shadow in shadows {
            let (reply, replied) = crossbeam_channel::bounded(1);
            lock(shadow).open(generation, reply);
            replies.push(replied);
        }

        let mut failure = None;
        for (index, replied) in replies.iter().enumerate() {
            let failed = match replied.recv_deadline(deadline) {
                Ok(Ok(())) => continue,
                Ok(Err(error)) => anyhow!("scheduler {index}: {error}"),
                Err(RecvTimeoutError::Timeout) => {
                    let unpaired = uncompared(workers);
                    anyhow!(
                        "the shadow pass of the changed functions ({}) waited {}s: no running \
                         request ran a step on scheduler {index} that pairs{}, so nothing was \
                         compared, and the update is abandoned rather than passed without the \
                         comparison",
                        changed.join(", "),
                        bound.as_secs(),
                        match unpaired.is_empty() {
                            true => String::new(),
                            false => format!(" ({})", unpaired.join("; ")),
                        }
                    )
                }
                Err(RecvTimeoutError::Disconnected) => {
                    anyhow!("the shadow pass of scheduler {index} was ended without a response")
                }
            };
            failure = Some(failed);
            break;
        }
        if let Some(failure) = failure {
            for shadow in shadows {
                lock(shadow).end();
            }
            return Err(failure);
        }

        // A process of no worker of its own (its ranks are its peers') pairs nothing here.
        if workers.is_empty() || paired() > 0 {
            return Ok(());
        }
    }
}

/// What a generation update that replaces the kernels of `operators` asks of every rank's
/// device until its commit, this process's ranks then every peer's, in rank order: the device
/// bytes its graphs and rehearsals take beside the serving graphs, the room the device has, and
/// the KV units the rank's cache gives up while the update holds both generations' graphs when
/// the room does not hold them (`binding::UpdateRoom`). A generation of other graph options
/// (`stated`, which every peer measures its own runners under) counts, for each runner its
/// options shape, what `shapes` measured of it in place of its graphs' own figure: every graph
/// of the shape, its rehearsal, its storage and its region. What a validation of the update
/// states before it begins; the KV policy demotes those units' pages to host memory and the
/// ranks give their segments back (`WeightBinding::release_segments`) before the update's
/// captures, and create them again once it committed or rolled back
/// (`WeightBinding::create_segments`).
///
/// # Errors
///
/// A worker that closed, or a rank's quota or device that cannot be read, here or on a peer.
pub(crate) fn update_room(
    workers: &[Arc<Worker>],
    binding: &WeightBinding,
    operators: &BTreeSet<String>,
    (shapes, stated): (&Shapes, Option<&proto::config::GraphOptions>),
) -> Result<Vec<UpdateRoom>> {
    let extra = update_bytes(workers, operators, shapes)?;
    Ok(binding.update_rooms(operators, stated, |device| {
        extra.get(&device.0).copied().unwrap_or(0)
    })?)
}

/// [`update_room`] of this process's ranks alone: what a peer responds.
///
/// # Errors
///
/// As [`update_room`].
pub(crate) fn update_room_here(
    workers: &[Arc<Worker>],
    binding: &WeightBinding,
    operators: &BTreeSet<String>,
    shapes: &Shapes,
) -> Result<Vec<UpdateRoom>> {
    let extra = update_bytes(workers, operators, shapes)?;
    Ok(binding.update_rooms_here(|device| extra.get(&device.0).copied().unwrap_or(0))?)
}

/// The bytes a generation update that replaces `operators` takes on each device beside what
/// serves, by CUDA ordinal, over the workers on it: each runner's graphs' figure
/// (`Graphs::update_bytes`), or, for a runner a generation of other graph options shapes,
/// what `shapes` measured of its shape.
fn update_bytes(
    workers: &[Arc<Worker>],
    operators: &BTreeSet<String>,
    shapes: &Shapes,
) -> Result<BTreeMap<i32, u64>> {
    let mut extra: BTreeMap<i32, u64> = BTreeMap::new();
    for (index, worker) in workers.iter().enumerate() {
        let Some(device) = worker.device() else {
            continue;
        };
        let measured = shapes.get(index).map(Vec::as_slice).unwrap_or_default();
        let shaped: Vec<bool> = measured.iter().map(Option::is_some).collect();
        let graphs = worker.update_bytes(operators.clone(), shaped)?;
        let shaped: u64 = measured.iter().flatten().map(|shape| shape.extra).sum();
        *extra.entry(device.0).or_default() += graphs + shaped;
    }
    Ok(extra)
}

/// The buckets one switch job moves to the generation, at most: a switch waits for the
/// readiness of this many buckets on every rank, then hands them to every rank as one job.
const SWITCHED_TOGETHER: usize = 16;

/// Replaces every scheduler's serving schedule at a single step boundary (`Effect::Program`),
/// rolling back any scheduler that took the new schedule if another refuses it, and committing
/// immediately once every scheduler accepted it.
///
/// # Errors
///
/// Any scheduler that refused the schedule or closed its inbox.
pub(crate) fn swap_schedule(
    schedulers: &[Sender<Message>],
    schedule: &Option<registry::Module>,
) -> Result<()> {
    if schedulers.is_empty() {
        return Ok(());
    }
    at_boundary(schedulers, || {
        let replies = ask(schedulers, |reply| {
            Message::SetSchedule(schedule.clone(), reply)
        })?;
        let took: Vec<Sender<Message>> = schedulers
            .iter()
            .zip(&replies)
            .filter(|(_, reply)| reply.is_ok())
            .map(|(inbox, _)| inbox.clone())
            .collect();
        if let Err(failure) = every(replies, "the program's schedule") {
            let back = ask(&took, Message::RollbackSchedule)
                .and_then(|replies| every(replies, "the previous schedule"));
            if let Err(error) = back {
                tracing::error!(%error, "a scheduler did not restore its previous schedule");
            }
            return Err(failure);
        }
        for inbox in schedulers {
            let _ = inbox.send(Message::CommitSchedule);
        }
        Ok(())
    })
}

/// Switches every scheduler and every worker to generation `generation` (`Switch`).
///
/// At one batch boundary every scheduler serves `schedule`, the generation's module, keeping the
/// one it replaces, and the batches formed from there on carry `generation` as their schedule and
/// kernel stamps (`served`). When the generation changes
/// kernels on this process's workers, each bucket then switches to its new graph as soon as every
/// rank of every group installed it (`Worker::ready`, through `route`, the peers' ranks
/// included), in the order the first worker's capture thread takes them, a few buckets per job
/// that every rank takes between the same two batches (`Route::switch_buckets`); a bucket that
/// keeps its graph switches with them. Once every bucket switched, the workers switch to the
/// generation whole at one boundary: their eager forwards launch its kernels and its trial
/// begins. The control thread's route
/// instance switches after.
///
/// A generation of other graph options switches whole ([`switch_whole`]): `limits` are its
/// schedulers' limits and the serving ones, which a failed switch restores.
///
/// # Errors
///
/// A device that did not switch or whose capture failed, or a scheduler that refused the
/// schedule: the switch is rolled back, so every scheduler serves its previous schedule and every
/// worker the generation that served (the prepared one is given back), and the stamps are the
/// previous generation's.
pub(crate) fn switch(
    schedulers: &[Sender<Message>],
    route: Option<&Route>,
    workers: &[Arc<Worker>],
    served: &Generations,
    generation: u64,
    schedule: &Option<registry::Module>,
    limits: Option<(&Arc<GraphLimits>, &Arc<GraphLimits>)>,
) -> Result<()> {
    if let Some(limits) = limits {
        return switch_whole(schedulers, route, served, (generation, schedule), limits);
    }
    let kept = served.schedule();
    let set = at_boundary(schedulers, || {
        let replies = ask(schedulers, |reply| {
            Message::SetSchedule(schedule.clone(), reply)
        })?;
        let took: Vec<Sender<Message>> = schedulers
            .iter()
            .zip(&replies)
            .filter(|(_, reply)| reply.is_ok())
            .map(|(inbox, _)| inbox.clone())
            .collect();

        // A scheduler that refuses the schedule serves its own, and so do the others.
        if let Err(failure) = every(replies, "the generation's schedule") {
            let back = ask(&took, Message::RollbackSchedule)
                .and_then(|replies| every(replies, "the previous schedule"));
            if let Err(error) = back {
                tracing::error!(%error, generation, "a scheduler did not serve its schedule again");
            }
            return Err(failure);
        }

        served.set_schedule(generation);
        served.set_kernels(generation);
        Ok(())
    });
    if let Err(failure) = set {
        // The prepared generation is given back on every rank, which none switched to.
        let rolled = ended(
            on_ranks(route, |route| route.rollback(generation)),
            &format!("rolling generation {generation} back"),
        );
        if let Err(error) = rolled {
            tracing::error!(%error, generation, "a device did not give the generation back");
        }
        return Err(failure.context(format!("switching to generation {generation}")));
    }

    // The kernels follow bucket by bucket, then whole; a failure there returns every scheduler
    // and every rank to what served before the switch.
    let kernels = switch_kernels(route, workers, generation);
    if let Err(failure) = kernels {
        let back = at_boundary(schedulers, || {
            let devices = ended(
                on_ranks(route, |route| route.rollback(generation)),
                &format!("rolling generation {generation} back"),
            );
            served.set_schedule(kept);
            served.set_kernels(kept);
            let schedules = ask(schedulers, Message::RollbackSchedule)
                .and_then(|replies| every(replies, "the previous schedule"));
            devices.and(schedules)
        });
        if let Err(error) = back {
            tracing::error!(%error, generation, "a switch that failed was not rolled back");
        }
        return Err(failure.context(format!("switching to generation {generation}")));
    }
    Ok(())
}

/// [`switch`] of a generation of other graph options, whose runners' shapes switch whole: once
/// every rank installed every bucket of the generation, every scheduler takes the schedule at one
/// batch boundary, every rank switches to the generation whole, its shapes included, and
/// the batches formed from there on carry `generation` as their stamps and fit `next`, the
/// generation's limits ([`Message::SetGraphs`]). The trial begins with the boundary's end.
///
/// # Errors
///
/// As [`switch`]: a rank that did not prepare or switch, or a scheduler that refused the schedule,
/// rolls the switch back, every scheduler serving its previous schedule within `kept`, the
/// serving limits, and every rank the generation and the shapes that served.
fn switch_whole(
    schedulers: &[Sender<Message>],
    route: Option<&Route>,
    served: &Generations,
    (generation, schedule): (u64, &Option<registry::Module>),
    (next, kept): (&Arc<GraphLimits>, &Arc<GraphLimits>),
) -> Result<()> {
    let kept_generation = served.schedule();
    let give_back = || {
        let rolled = ended(
            on_ranks(route, |route| route.rollback(generation)),
            &format!("rolling generation {generation} back"),
        );
        if let Err(error) = rolled {
            tracing::error!(%error, generation, "a device did not give the generation back");
        }
    };

    // Every rank's buckets are captured before the boundary, which holds the schedulers for the
    // switch alone.
    let ready = match route {
        Some(route) => ended(
            vec![route.ready(generation, None)],
            &format!("capturing the buckets of generation {generation}"),
        ),
        None => Ok(()),
    };
    if let Err(failure) = ready {
        give_back();
        return Err(failure.context(format!("switching to generation {generation}")));
    }

    let switched = at_boundary(schedulers, || {
        let replies = ask(schedulers, |reply| {
            Message::SetSchedule(schedule.clone(), reply)
        })?;
        let took: Vec<Sender<Message>> = schedulers
            .iter()
            .zip(&replies)
            .filter(|(_, reply)| reply.is_ok())
            .map(|(inbox, _)| inbox.clone())
            .collect();
        let back = |failure: anyhow::Error| {
            let previous = ask(&took, Message::RollbackSchedule)
                .and_then(|replies| every(replies, "the previous schedule"));
            if let Err(error) = previous {
                tracing::error!(%error, generation, "a scheduler did not serve its schedule again");
            }
            Err(failure)
        };
        if let Err(failure) = every(replies, "the generation's schedule") {
            return back(failure);
        }

        // Nothing is in flight: every rank's runners switch their shapes between the same two
        // batches, the last of the serving shapes and the first of the generation's.
        let devices = ended(
            on_ranks(route, |route| route.switch(generation)),
            &format!("switching to generation {generation}"),
        );
        if let Err(failure) = devices {
            return back(failure);
        }
        served.set_schedule(generation);
        served.set_kernels(generation);
        ask(schedulers, |reply| {
            Message::SetGraphs(Arc::clone(next), reply)
        })
        .map(drop)
    });
    if let Err(failure) = switched {
        let back = at_boundary(schedulers, || {
            give_back();
            served.set_schedule(kept_generation);
            served.set_kernels(kept_generation);
            let limits = ask(schedulers, |reply| {
                Message::SetGraphs(Arc::clone(kept), reply)
            });
            let schedules = ask(schedulers, Message::RollbackSchedule)
                .and_then(|replies| every(replies, "the previous schedule"));
            limits.map(drop).and(schedules)
        });
        if let Err(error) = back {
            tracing::error!(%error, generation, "a switch that failed was not rolled back");
        }
        return Err(failure.context(format!("switching to generation {generation}")));
    }
    Ok(())
}

/// The kernels' half of [`switch`]: each bucket as every rank installed it, then the generation
/// whole. Nothing when no worker of this process prepared the generation, which then changes no
/// kernel.
fn switch_kernels(route: Option<&Route>, workers: &[Arc<Worker>], generation: u64) -> Result<()> {
    let Some(route) = route else {
        return Ok(());
    };
    let Some(order) = workers.iter().find_map(|worker| worker.order(generation)) else {
        return Ok(());
    };

    let what = format!("switching the buckets of generation {generation}");
    for chunk in order.chunks(SWITCHED_TOGETHER) {
        let keys = chunk.to_vec();
        ended(vec![route.ready(generation, Some(keys.clone()))], &what)?;
        ended(vec![route.switch_buckets(generation, keys)], &what)?;
    }

    // The buckets of ranks this process's first worker does not hold (another group's, a
    // peer's) are installed too before the generation serves whole.
    ended(vec![route.ready(generation, None)], &what)?;
    ended(
        vec![route.switch(generation)],
        &format!("switching to generation {generation}"),
    )?;
    Ok(())
}

/// Ends the trial of generation `generation` in its favour (`Commit`): every worker releases the
/// generation it kept, behind the batches it holds and so after the kept generation's last one,
/// the regions of the shapes the generation replaced are given back (`binding`), and every
/// scheduler drops the schedule it kept.
///
/// # Errors
///
/// A device that did not commit, a region that was not given back, or a scheduler that stopped.
pub(crate) fn commit(
    schedulers: &[Sender<Message>],
    route: Option<&Route>,
    (workers, binding): (&[Arc<Worker>], &WeightBinding),
    generation: u64,
) -> Result<()> {
    // A generation that changed no kernel holds nothing on the ranks to commit.
    if workers
        .iter()
        .any(|worker| worker.order(generation).is_some())
    {
        ended(
            on_ranks(route, |route| route.commit(generation)),
            &format!("committing generation {generation}"),
        )?;
    }
    binding
        .commit_regions(generation)
        .with_context(|| format!("giving back the regions generation {generation} replaced"))?;
    binding
        .commit_models(generation)
        .with_context(|| format!("releasing the weights generation {generation} replaced"))?;

    for (index, inbox) in schedulers.iter().enumerate() {
        inbox
            .send(Message::CommitSchedule)
            .map_err(|_| stopped(index))?;
    }
    if let Err(error) = reclaim_at_boundary(schedulers, workers, binding) {
        tracing::warn!(generation, %error, "boundary reclamation after commit failed");
    }
    Ok(())
}

/// Ends the trial of generation `generation` against it (`Rollback`): at one batch boundary every
/// worker serves `kept`, the generation the trial kept, again and releases `generation`'s
/// graphs, the batches formed from here on carry `kept`, and every scheduler serves the schedule
/// it kept again.
///
/// A generation of other graph options rolls the runners' shapes back with it, and every
/// scheduler forms its batches within `limits`, the kept generation's, from the boundary on; the
/// regions the generation mapped are given back.
///
/// # Errors
///
/// A device that did not roll back, which has no consistent generation, so the epoch must end;
/// a region or a model not given back; a scheduler that stopped or whose previous
/// schedule faults again. Each part is done whatever another did.
pub(crate) fn rollback(
    schedulers: &[Sender<Message>],
    route: Option<&Route>,
    (workers, binding): (&[Arc<Worker>], &WeightBinding),
    served: &Generations,
    (generation, kept): (u64, u64),
    limits: Option<&Arc<GraphLimits>>,
) -> Result<()> {
    at_boundary(schedulers, || {
        let devices = ended(
            on_ranks(route, |route| route.rollback(generation)),
            &format!("rolling generation {generation} back"),
        );
        served.set_kernels(kept);
        served.set_schedule(kept);

        let shaped = match limits {
            Some(limits) => ask(schedulers, |reply| {
                Message::SetGraphs(Arc::clone(limits), reply)
            })
            .map(drop),
            None => Ok(()),
        };
        let schedules = ask(schedulers, Message::RollbackSchedule)
            .and_then(|replies| every(replies, "the previous schedule"));
        let regions = binding
            .release_regions(generation)
            .with_context(|| format!("giving back the regions of generation {generation}"));
        let models = binding
            .release_models(generation)
            .with_context(|| format!("giving back the models of generation {generation}"));
        if devices.is_ok()
            && let Err(error) = reclaim_inside_boundary(workers, binding)
        {
            tracing::warn!(generation, %error, "boundary reclamation after rollback failed");
        }
        devices.and(shaped).and(schedules).and(regions).and(models)
    })
}

/// Reclaims evicted GPU module images (LRU cap), retired page-locked buffers, deferred CUDA
/// graph/buffer releases (`platform::reclaim::flush()`), and unused CUDA graph memory pools
/// (`cuDeviceGraphMemTrim`) on this process's workers.
///
/// Caller invariant: invoked only while every scheduler is paused at a quiescent batch boundary so
/// zero NCCL collectives are in flight on any rank (local or peer).
pub(crate) fn reclaim_local(workers: &[Arc<Worker>]) -> Result<()> {
    let mut drained_buffers = 0_usize;
    for worker in workers {
        drained_buffers += worker.call("reclaiming retired page-locked buffers", |runners| {
            Ok(runners
                .iter_mut()
                .map(|runner| runner.drain_retired())
                .sum::<usize>())
        })?;
    }
    let unloaded_images = crate::modules::kernels::compiler()
        .map_or(0, |compiler| compiler.reclaim_unused_images(true));

    // Always flush deferred `cuGraphExecDestroy` / `cuGraphDestroy` / `cuMemFree` / `cuMemFreeHost`
    // queued during generation commit or rollback, then trim each device's CUDA graph memory pool
    // so superseded generations do not retain device memory across consecutive hot-updates.
    platform::reclaim::flush()
        .context("flushing deferred CUDA releases at quiescent generation boundary")?;

    let mut seen_devices = BTreeSet::new();
    for worker in workers {
        let Some(device) = worker.device() else {
            continue;
        };
        if !seen_devices.insert(device) {
            continue;
        }
        let before_graph = device.graph_memory_bytes().ok();
        if let Err(error) = device.trim_graph_memory() {
            tracing::warn!(%device, %error, "trimming CUDA graph memory pool at generation boundary failed");
        }
        let after_graph = device.graph_memory_bytes().ok();
        let free = device.memory_info().ok().map(|info| info.free);
        tracing::info!(
            %device,
            drained_buffers,
            unloaded_images,
            graph_used_before = before_graph.map(|(u, _)| u),
            graph_reserved_before = before_graph.map(|(_, r)| r),
            graph_used_after = after_graph.map(|(u, _)| u),
            graph_reserved_after = after_graph.map(|(_, r)| r),
            free_bytes = free,
            "reclaimed deferred CUDA resources and trimmed graph memory at batch boundary"
        );
    }
    Ok(())
}

/// Runs [`reclaim_local`] and peer reclamation (`DataOperation::Reclaim`) inside an already-held
/// quiescent batch boundary.
fn reclaim_inside_boundary(workers: &[Arc<Worker>], binding: &WeightBinding) -> Result<()> {
    if !binding.has_peers() {
        return reclaim_local(workers);
    }
    std::thread::scope(|scope| {
        let peers = scope.spawn(|| binding.reclaim_peers().map_err(anyhow::Error::from));
        let local = reclaim_local(workers);
        let peers = peers
            .join()
            .map_err(|_| anyhow!("reclaiming peer buffers and images panicked"))?;
        peers?;
        local
    })
}

/// Pauses schedulers at a quiescent batch boundary to flush deferred CUDA releases (dropped
/// graphs, shapes, and buffers), evict unused GPU module images, trim CUDA graph memory pools,
/// and drain retired page-locked buffers across local and peer ranks.
pub(crate) fn reclaim_at_boundary(
    schedulers: &[Sender<Message>],
    workers: &[Arc<Worker>],
    binding: &WeightBinding,
) -> Result<()> {
    if schedulers.is_empty() {
        return Ok(());
    }
    at_boundary(schedulers, || reclaim_inside_boundary(workers, binding))
}

/// Gives back what was prepared of generation `generation`, which never served (a `Rollback`
/// before the switch, or a preparation that failed or was abandoned): every scheduler's shadow
/// pass ends without a response, every worker releases the generation's graphs, its runners' shapes and
/// the kernels only they held, and `binding` the regions the shapes mapped. The policy was only
/// tried, and nothing of it is held.
///
/// # Errors
///
/// A device that did not release the generation, or a region that was not given back.
pub(crate) fn discard(
    shadows: &[Arc<Mutex<Shadow>>],
    workers: &[Arc<Worker>],
    binding: &WeightBinding,
    generation: u64,
) -> Result<()> {
    for shadow in shadows {
        lock(shadow).end();
    }

    let released = ended(
        workers
            .iter()
            .map(|worker| worker.rollback(generation))
            .collect(),
        &format!("discarding generation {generation}"),
    );
    let regions = binding
        .release_regions(generation)
        .with_context(|| format!("giving back the regions of generation {generation}"));
    let models = binding
        .release_models(generation)
        .with_context(|| format!("giving back the models of generation {generation}"));
    released.and(regions).and(models)
}

/// The submission of `job` on every rank of `route`, this node's and its peers' (`Route::switch`);
/// none for an engine of no rank.
fn on_ranks(
    route: Option<&Route>,
    job: impl FnOnce(&Route) -> crate::worker::Result<Submission>,
) -> Vec<crate::worker::Result<Submission>> {
    route.map(job).into_iter().collect()
}

/// Waits for every submission, which the caller passed every worker before it waits for any,
/// in the workers' order, and returns the first failure once every one ended, naming `what`
/// and the worker.
fn ended(submitted: Vec<crate::worker::Result<Submission>>, what: &str) -> Result<()> {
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

#[cfg(test)]
mod tests;
