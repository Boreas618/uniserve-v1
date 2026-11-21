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
//!   generation changes by both sides on the batches the schedulers serve ([`shadow`]), or on
//!   steps the engine forms of its own when no running request presents one that pairs
//!   ([`drive`]), and collects what no rank could compare. Serving is untouched, and
//!   [`discard`] gives back what a preparation built.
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
//! its graph, and the generation compares only the functions whose launches changed.
//!
//! A generation of other graph options (the buckets, the candidates, the drafts) shapes the
//! runners otherwise, and so does one of other modules whose forwards outgrow a runner's region
//! or its input slots, or of a video pipeline's modules: [`kernels`] measures every runner's shape under them (`Worker::measure`,
//! every worker at once), compiles and loads the modules their buckets launch beside the serving
//! ones, makes the room their graphs and storage take beside what serves, maps a region for a
//! shape whose peak the runner's region does not hold, and has every worker prepare the shapes,
//! whose every bucket its capture thread captures. Such a generation switches whole, at the
//! boundary its schedule switches at, with every scheduler's limits ([`Message::SetGraphs`]); a
//! request's recurrent state is blocks of the cache's pool, which every shape addresses alike.
//! Its commit releases the regions it replaced, and its rollback the ones it mapped.
//!
//! The ranks of the epoch's peers switch, commit and roll back with this process's, in the order
//! of every group's jobs, through the node's route (`Route::switch`); each peer prepares from its
//! own daemon's command, and a shadow pass waits for every
//! peer's preparation before its shadow batches reach them (`WeightBinding::prepared`); what a
//! peer's ranks could not compare is asked once the pass ended, so it covers the shadow batches
//! that reached them (`WeightBinding::uncompared_by_peers`).

use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use crate::worker::completion::{Status, Submission};
use anyhow::{Context as _, Result, anyhow, bail};
use crossbeam_channel::{RecvTimeoutError, Sender};
use service::lock;

use crate::batch::Generations;
use crate::runner::model::Model;
use crate::runner::{GraphOptions, RunnerId};
use crate::scheduler::GraphLimits;
use crate::worker::capture::Key;
use crate::worker::{Change, Measured, Profiled, Recaptured, Replacement, Reshape, Worker};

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
    /// Whether the options shape the runners otherwise than the serving ones: other buckets
    /// (`cuda_graph`), candidates (`max_logprobs`) or drafts (`num_draft_tokens`). Options that
    /// differ only in their modules keep every runner's shape.
    pub(crate) reshapes: bool,
    /// Whether CUPTI samples the graphs' program counters otherwise than for the serving ones,
    /// so every bucket of every runner is captured again.
    pub(crate) recapture: bool,
    /// The functions a generation that reshapes the runners with other modules changes, by the
    /// paths their kernels are registered at (every path a changed module registers: a shape's
    /// launches pair with no serving graph's), and the update's tolerance
    /// ([`crate::worker::Reshape`]). A generation of other modules that keeps the shapes finds
    /// the functions it changes by profiling them ([`Profiled::paths`]) and compares those.
    pub(crate) compared: (Vec<String>, f32),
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
    Sources(Arc<BTreeMap<compile::Key, compile::Key>>),
}

/// Makes generation `generation` of kernels ready beside the serving one on every worker
/// (`Prepare`, the architecture documentation), and returns the functions it changes on this
/// process's ranks, which its shadow pass compares ([`compare`]), and, for a generation of
/// other graph options, the kernel sources of its packages, which every generation made once
/// it committed starts from (`ops::set_sources`).
///
/// Every call a launch table of the devices names the modules its kernel reached (`ops::call`):
/// those a device's serving generation lacks are compiled through the compile cache and loaded on
/// the device, in its own context, and every module the serving generation holds stays the same
/// loaded image, with the graphs that launch it. Each worker then begins the device's generation
/// beside the serving one and hands its buckets to its capture thread, which captures again those
/// whose launches changed while the worker serves ([`Worker::prepare`]); this returns once every
/// worker began. A worker of no device loads nothing. When the generation lacks no module, places
/// the probes where the serving one does and changes no model or shape, it changes no kernel: no
/// worker prepares anything, and the generation's switch takes no graph.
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
///   made.
///
/// Before any worker begins, `room` is given the graphs each worker captures again and the
/// measured shapes, so the device memory the update takes beside the serving graphs is made
/// ([`update_room`]).
///
/// # Errors
///
/// Options a runner cannot serve in place, a model the ranks cannot load or whose forward fails,
/// a module that does not compile or load, the room or a region that could not be made, or a
/// device that did not prepare the generation: what was prepared is given back on every device,
/// and serving is untouched.
pub(crate) fn kernels(
    workers: &[Arc<Worker>],
    (generation, options): (u64, Option<&Options>),
    binding: &Arc<WeightBinding>,
    peer_modules: Option<&Arc<PeerModules>>,
    boundary: &dyn Fn(Box<dyn FnOnce() -> Result<()> + Send>) -> Result<()>,
    room: &dyn Fn(&[Recaptured], &Shapes) -> Result<()>,
) -> Result<(Vec<String>, Option<Arc<ops::compute::Sources>>)> {
    let began = Instant::now();
    let staged = stage_kernels(workers, (generation, options), binding, room);
    let staged_at = began.elapsed();
    let staged = match staged {
        Ok(staged) => staged,
        Err(error) => {
            if let Some(peer_modules) = peer_modules {
                peer_modules.finish_early(generation, Err(format!("{error:#}")));
            }
            return Err(error);
        }
    };

    let Some(Staged {
        held,
        plan,
        recaptured,
        prepared,
        sources,
        serving_entries,
    }) = staged
    else {
        if let Some(peer_modules) = peer_modules {
            peer_modules.finish_early(generation, Ok(()));
            return Ok((Vec::new(), None));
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
        return Ok((Vec::new(), None));
    };
    // What the staging loaded for the generation is given back with it when anything after
    // fails, so a model held for it never outlives its preparation.
    let given_back = |error: anyhow::Error| {
        if let Err(released) = binding.release_models(generation) {
            tracing::warn!(%released, generation, "a generation's models were not given back");
        }
        error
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
            finish_prepared(compiler, prepared).map_err(given_back)?
        } else {
            let (tx, rx) = crossbeam_channel::bounded(1);
            peer_modules
                .stage_and_wait(
                    generation,
                    Box::new(move || {
                        let loaded = finish_prepared(compiler, prepared)?;
                        let _ = tx.send(loaded);
                        Ok(())
                    }),
                )
                .map_err(given_back)?;
            rx.recv()
                .map_err(|_| given_back(anyhow!("peer module load returned no images")))?
        }
    } else {
        // Wait for peers to finish compiling/reading off-boundary before pausing any scheduler.
        let peers_need_load = binding
            .await_peer_modules(generation)
            .map_err(|error| given_back(error.into()))?;
        if !local_needs_load && !peers_need_load {
            finish_prepared(compiler, prepared).map_err(given_back)?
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
            }))
            .map_err(given_back)?;
            rx.recv()
                .map_err(|_| given_back(anyhow!("boundary module load returned no images")))?
        }
    };

    let loaded_at = began.elapsed();

    // Every device's next generation: the serving one's registry, build and modules, with the
    // modules it lacked, and the kernel sources of the generation's packages.
    let nexts: Vec<Arc<ops::Generation>> = held
        .iter()
        .zip(installed)
        .map(|(kernels, modules)| {
            let next = kernels.next(generation).with_modules(modules);
            Arc::new(match &sources {
                Some(sources) => next.with_sources(Arc::clone(sources)),
                None => next,
            })
        })
        .collect();

    let shapes = match &plan {
        Plan::Shapes(shapes) => shapes.clone(),
        Plan::Kernels | Plan::Model(..) | Plan::Sources(_) => Shapes::new(),
    };
    // A generation of other kernel sources made the room of the copies of the graphs that launch
    // its modules while they compiled; a bucket it captures again instead takes a rehearsal's
    // memory beside, which its modules state once they are loaded.
    let recaptured = match &plan {
        Plan::Sources(replaced) => {
            let captures = nexts
                .iter()
                .zip(&held)
                .any(|(next, kept)| captures(kept, next, replaced));
            captures.then(|| {
                nexts
                    .iter()
                    .map(|next| Recaptured::Sources(Arc::clone(next), Arc::clone(replaced)))
                    .collect()
            })
        }
        _ => Some(recaptured),
    };
    if let Some(recaptured) = recaptured {
        room(&recaptured, &shapes)
            .context("making the room the generation's graphs take")
            .map_err(given_back)?;
    }

    let (changes, changed): (Vec<Change>, Vec<String>) = match (plan, options) {
        (Plan::Shapes(shapes), Some(options)) => {
            // The model a generation of other drafts or modules serves its shapes with loads into
            // the room made for it, before any region is mapped.
            let models = binding
                .load_models(workers, generation, &options.runners)
                .context("loading the model the generation serves with")?;
            let reshapes = regions(workers, binding, generation, options, (&shapes, models));
            let reshapes = reshapes.map_err(given_back)?;
            let changes = reshapes
                .into_iter()
                .map(|reshape| reshape.map_or(Change::Kernels, Change::Shapes))
                .collect();
            (changes, options.compared.0.clone())
        }
        (Plan::Sources(replaced), Some(options)) => {
            let changed = replaced_paths(&serving_entries, &replaced);
            let sources = Arc::new(crate::worker::Sources {
                replaced: (*replaced).clone(),
                compared: (changed.clone(), options.compared.1),
            });
            let changes = workers
                .iter()
                .map(|_| Change::Sources(Arc::clone(&sources)))
                .collect();
            (changes, changed)
        }
        (Plan::Model(models, profiles), Some(options)) => {
            // The functions the model changes on any of this process's ranks.
            let changed: BTreeSet<String> = profiles
                .iter()
                .flatten()
                .flatten()
                .flat_map(|profiled| profiled.paths.iter().cloned())
                .collect();
            let changed: Vec<String> = changed.into_iter().collect();
            let changes = models
                .into_iter()
                .zip(profiles)
                .map(|(model, runners)| match model {
                    Some(model) => Change::Model(Box::new(Replacement {
                        model,
                        runners,
                        recapture: options.recapture,
                        compared: (changed.clone(), options.compared.1),
                    })),
                    None => Change::Kernels,
                })
                .collect();
            (changes, changed)
        }
        _ => (
            workers.iter().map(|_| Change::Kernels).collect(),
            Vec::new(),
        ),
    };

    // One generation per device: a kernel belongs to the context that loaded it. Beginning a
    // preparation runs no forward, so every worker begins at once.
    let submitted = nexts
        .into_iter()
        .zip(workers.iter().zip(changes))
        .map(|(next, (worker, change))| worker.prepare(next, change))
        .collect();
    if let Err(failure) = ended(submitted, &format!("preparing generation {generation}")) {
        if let Err(error) = discard(&[], workers, binding, generation) {
            tracing::warn!(%error, generation, "a preparation that failed was not given back");
        }
        return Err(failure);
    }
    tracing::info!(
        generation,
        staged_ms = staged_at.as_millis() as u64,
        loaded_ms = (loaded_at - staged_at).as_millis() as u64,
        prepared_ms = (began.elapsed() - loaded_at).as_millis() as u64,
        "a generation's kernels were staged, loaded and prepared on every worker"
    );
    Ok((changed, sources))
}

/// What the host-side staging of a generation made ready for [`kernels`]: each device's serving
/// generation, what the generation changes, the graphs it captures again on each worker, and the
/// modules each device lacks, compiled and read from disk.
struct Staged {
    held: Vec<Arc<ops::Generation>>,
    plan: Plan,
    recaptured: Vec<Recaptured>,
    prepared: Vec<Option<(platform::DeviceId, crate::modules::kernels::PreparedModules)>>,
    /// The kernel sources of the generation's packages, for a generation of other graph options.
    sources: Option<Arc<ops::compute::Sources>>,
    /// The launch table entries the serving generation's buckets hold, by operator.
    serving_entries: BTreeMap<String, BTreeSet<String>>,
}

/// Host-side staging for [`kernels`]: releases stale regions/models, measures reshaped options
/// or loads and profiles another model, resolves missing module keys, and compiles/reads uncached
/// module artifacts from disk without calling CUDA. Returns `None` when the generation needs no
/// kernel preparation on this process. A model this loaded is held by `binding` for the
/// generation, which gives it back with the generation.
fn stage_kernels(
    workers: &[Arc<Worker>],
    (generation, options): (u64, Option<&Options>),
    binding: &WeightBinding,
    room: &dyn Fn(&[Recaptured], &Shapes) -> Result<()>,
) -> Result<Option<Staged>> {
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

    // A generation that places the probes elsewhere captures every bucket again, whatever
    // kernels it replaces.
    let moved = held.first().is_some_and(|serving| {
        crate::profiling::markers::Markers::installed()
            .is_some_and(|markers| markers.moved(serving.number(), generation))
    });
    // The kernel sources of the generation's packages, each file read by its digest unless the
    // serving generation holds it at the same digest.
    let sources = match (options, held.first()) {
        (Some(options), Some(serving)) => Some(Arc::new(
            crate::modules::sources(
                &options.stated.builtins,
                options.stated.package.as_ref(),
                Some(serving.sources()),
            )
            .context("reading the kernel sources of the generation's packages")?,
        )),
        _ => None,
    };
    let plan = match options {
        None => Plan::Kernels,
        Some(options) if options.reshapes => Plan::Shapes(measure(
            workers,
            binding,
            &options.runners,
            sources.as_ref(),
        )?),
        Some(options) => match sourced(&held, &serving_keys, (generation, options), &sources)? {
            Some(plan) => plan,
            None => match remodel(workers, binding, (generation, options), (moved, &sources))? {
                Some(plan) => plan,
                None => Plan::Shapes(measure(
                    workers,
                    binding,
                    &options.runners,
                    sources.as_ref(),
                )?),
            },
        },
    };
    // The modules compile while the room their graphs' copies take is made: a generation of
    // other kernel sources copies every graph that launches a module of a replaced key, whose
    // instantiations its serving graphs state before anything compiles.
    let staged = match &plan {
        Plan::Sources(replaced) if !replaced.is_empty() => std::thread::scope(|scope| {
            let sources = Plan::Sources(Arc::clone(replaced));
            let (held, serving_keys) = (&held, &serving_keys);
            let staging =
                scope.spawn(move || stage_modules(workers, (held, serving_keys), &sources, moved));
            let named: Vec<Recaptured> = workers
                .iter()
                .map(|_| Recaptured::Named(Arc::clone(replaced)))
                .collect();
            let made = room(&named, &Shapes::new())
                .context("making the room the copies of the generation's graphs take");
            let staged = staging
                .join()
                .map_err(|_| anyhow!("staging the generation's modules panicked"))?;
            made.and(staged)
        }),
        _ => stage_modules(workers, (&held, &serving_keys), &plan, moved),
    };
    match staged {
        Ok(Some((recaptured, prepared))) => Ok(Some(Staged {
            held,
            plan,
            recaptured,
            prepared,
            sources,
            serving_entries: serving_keys,
        })),
        Ok(None) => Ok(None),
        Err(error) => {
            if let Err(released) = binding.release_models(generation) {
                tracing::warn!(%released, generation, "a generation's models were not given back");
            }
            Err(error)
        }
    }
}

/// The plan of a generation whose modules are the serving ones byte for byte
/// ([`Plan::Sources`]): the serving model with `sources`, the kernel sources of the
/// generation's packages, whose replaced keys are those of the serving modules, among the ones the
/// serving launch tables name (`entries`), that the same calls compute under other keys with
/// them. `None` when a module differs from the serving one's bytes: the generation computes
/// another model.
///
/// The bytes decide, not the digests: a module is a function of what it is built from, so a
/// module of another digest whose build gives the same bytes computes the same forward, and a
/// module never reads a kernel source (`registry::Module::build`).
///
/// # Errors
///
/// A module that does not build, or a call of the serving launch tables that names a file the
/// generation's kernel sources do not hold.
fn sourced(
    held: &[Arc<ops::Generation>],
    entries: &BTreeMap<String, BTreeSet<String>>,
    (generation, options): (u64, &Options),
    sources: &Option<Arc<ops::compute::Sources>>,
) -> Result<Option<Plan>> {
    let (Some(serving), Some(sources)) = (held.first(), sources) else {
        return Ok(None);
    };
    let same = |next: &proto::config::Package, kept: &proto::config::Package| -> Result<bool> {
        if next.module() == kept.module() {
            return Ok(true);
        }
        let next = crate::modules::module(next).context("building the generation's module")?;
        let kept = crate::modules::module(kept).context("building the serving module")?;
        Ok(next.bytes() == kept.bytes())
    };
    let (stated, kept) = (&options.stated, &options.serving);
    let package = match (&stated.package, &kept.package) {
        (None, None) => true,
        (Some(next), Some(kept)) => same(next, kept)?,
        _ => false,
    };
    if !package || !same(&stated.builtins, &kept.builtins)? {
        return Ok(None);
    }

    let keys = crate::modules::kernels::module_keys(
        &entries
            .iter()
            .flat_map(|(operator, entries)| {
                entries
                    .iter()
                    .map(move |entry| (std::borrow::Cow::Owned(operator.clone()), entry.clone()))
            })
            .collect(),
    )?;
    let next = serving.next(generation).with_sources(Arc::clone(sources));
    let replaced = next.replaced(&keys)?;
    tracing::info!(
        generation,
        files = ?serving.sources().changed(sources),
        replaced = replaced.len(),
        "the generation computes the serving modules with other kernel sources"
    );
    Ok(Some(Plan::Sources(Arc::new(replaced))))
}

/// Whether a bucket of `kept`, a device's serving generation, whose graph launches a module of a
/// key `replaced` maps is captured again under `next`, the device's generation of other kernel
/// sources, rather than copied: the call may launch the new module otherwise
/// (`ops::Image::replacement`). A module either generation does not hold, or one of other
/// parameters, is what the copy refuses.
fn captures(
    kept: &ops::Generation,
    next: &ops::Generation,
    replaced: &BTreeMap<compile::Key, compile::Key>,
) -> bool {
    replaced.iter().any(
        |(key, next_key)| match (kept.module(key), next.module(next_key)) {
            (Some(kept), Some(image)) => {
                matches!(kept.replacement(&image), Ok(ops::Replacement::Capture))
            }
            _ => false,
        },
    )
}

/// The paths of the calls among `entries`, the serving launch tables' entries by operator, whose
/// modules a generation of other kernel sources replaces (`replaced`): the functions its paired
/// forwards compare.
fn replaced_paths(
    entries: &BTreeMap<String, BTreeSet<String>>,
    replaced: &BTreeMap<compile::Key, compile::Key>,
) -> Vec<String> {
    let paths: BTreeSet<String> = entries
        .values()
        .flatten()
        .filter(|entry| {
            entry
                .split(' ')
                .skip(2)
                .any(|word| compile::Key::parse(word).is_ok_and(|key| replaced.contains_key(&key)))
        })
        .filter_map(|entry| entry.split(' ').next().map(str::to_owned))
        .collect();
    paths.into_iter().collect()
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
    workers: &[Arc<Worker>],
    binding: &WeightBinding,
    (generation, options): (u64, &Options),
    (moved, sources): (bool, &Option<Arc<ops::compute::Sources>>),
) -> Result<Option<Plan>> {
    let models = binding
        .load_models(workers, generation, &options.runners)
        .context("loading the model the generation serves with")?;
    // A video pipeline's runners reopen their pipelines in shapes of their own: only a causal
    // language model computes another model's forwards in the serving shapes' graphs.
    if models.iter().flatten().any(|model| model.text().is_none()) {
        drop(models);
        binding
            .release_models(generation)
            .context("giving back the model the shapes load again")?;
        return Ok(None);
    }
    // A generation whose probes move, or that CUPTI samples otherwise, captures every bucket
    // again.
    let every = moved || options.recapture;
    let profiles = match profile(workers, &models, every, sources.as_ref()) {
        Ok(profiles) => profiles,
        Err(error) => {
            if let Err(released) = binding.release_models(generation) {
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
        return Ok(Some(Plan::Model(models, profiles)));
    }
    tracing::info!(
        generation,
        "the generation's model outgrows a runner's region or input slots: its runners compute \
         it in shapes of their own"
    );
    drop(profiles);
    binding
        .release_models(generation)
        .context("giving back the model the shapes load again")?;
    Ok(None)
}

/// The module half of [`stage_kernels`]: the graphs each worker captures again, and the modules
/// the plan's launch tables name that a device's serving generation lacks, compiled and read on
/// the host. `None` when the generation changes no kernel: it lacks no module, places the probes
/// where the serving one does and changes no shape or model.
#[expect(
    clippy::type_complexity,
    reason = "internal staging pair unpacked immediately by `stage_kernels`"
)]
fn stage_modules(
    workers: &[Arc<Worker>],
    (held, serving_keys): (&[Arc<ops::Generation>], &BTreeMap<String, BTreeSet<String>>),
    plan: &Plan,
    moved: bool,
) -> Result<
    Option<(
        Vec<Recaptured>,
        Vec<Option<(platform::DeviceId, crate::modules::kernels::PreparedModules)>>,
    )>,
> {
    let keys = match plan {
        Plan::Kernels | Plan::Sources(_) => serving_keys.clone(),
        Plan::Shapes(shapes) => shaped_keys(serving_keys, shapes),
        Plan::Model(_, profiles) => {
            let mut keys = serving_keys.clone();
            for profiled in profiles.iter().flatten().flatten() {
                for (operator, key) in &profiled.keys {
                    keys.entry(operator.as_ref().to_owned())
                        .or_default()
                        .insert(key.clone());
                }
            }
            keys
        }
    };

    // Every call of a registered kernel names the modules it reached: those of the launch tables
    // a device's serving generation lacks are compiled and loaded on it.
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
    // A generation of other kernel sources launches the modules of the replaced keys in place of
    // the serving ones, which it changes whether or not a device holds them already.
    if let Plan::Sources(replaced) = plan {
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

    // A generation of another model captures again the buckets whose launches it changes; one
    // that places the probes elsewhere or shapes the runners otherwise captures every graph
    // again, and so is every graph counted for one whose modules alone change the launches.
    let recaptured = match plan {
        Plan::Model(_, profiles) => profiles
            .iter()
            .map(|runners| {
                Recaptured::Buckets(
                    runners
                        .iter()
                        .map(|profiled| {
                            profiled
                                .iter()
                                .flat_map(|profiled| profiled.changed.iter())
                                .map(|(bucket, _)| bucket.clone())
                                .collect()
                        })
                        .collect(),
                )
            })
            .collect(),
        _ => workers.iter().map(|_| Recaptured::Every).collect(),
    };

    // Compile and read every missing module on the host before pausing any scheduler.
    let compiler = crate::modules::kernels::compiler();
    let mut prepared = Vec::with_capacity(workers.len());
    for (worker, kernels) in workers.iter().zip(held) {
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
    Ok(Some((recaptured, prepared)))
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
    workers: &[Arc<Worker>],
    models: &[Option<Model>],
    moved: bool,
    sources: Option<&Arc<ops::compute::Sources>>,
) -> Result<Vec<Vec<Option<Profiled>>>> {
    std::thread::scope(|scope| {
        let profiles: Vec<_> = workers
            .iter()
            .zip(models)
            .map(|(worker, model)| {
                scope.spawn(move || match model {
                    Some(model) => worker.profile(model, moved, sources.cloned()),
                    None => Ok(Vec::new()),
                })
            })
            .collect();
        profiles
            .into_iter()
            .enumerate()
            .map(|(rank, profiled)| {
                profiled
                    .join()
                    .map_err(|_| anyhow!("profiling worker {rank}'s runners panicked"))?
                    .with_context(|| {
                        format!("profiling worker {rank}'s runners with the generation's model")
                    })
            })
            .collect()
    })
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
    workers: &[Arc<Worker>],
    binding: &WeightBinding,
    options: &GraphOptions,
    sources: Option<&Arc<ops::compute::Sources>>,
) -> Result<Shapes> {
    std::thread::scope(|scope| {
        let measured: Vec<_> = workers
            .iter()
            .map(|worker| scope.spawn(move || measure_one(worker, binding, options, sources)))
            .collect();
        measured
            .into_iter()
            .enumerate()
            .map(|(rank, shapes)| {
                shapes
                    .join()
                    .map_err(|_| anyhow!("measuring worker {rank}'s runners panicked"))?
                    .with_context(|| format!("measuring the shapes of worker {rank}'s runners"))
            })
            .collect()
    })
}

/// One worker's part of [`measure`].
fn measure_one(
    worker: &Arc<Worker>,
    binding: &WeightBinding,
    options: &GraphOptions,
    sources: Option<&Arc<ops::compute::Sources>>,
) -> Result<Vec<Option<Measured>>> {
    let model = binding
        .meta_models(std::slice::from_ref(worker), options)
        .context("loading the model the generation serves with over meta weights")?
        .pop()
        .flatten();
    let (model, weights) = match model {
        Some((model, weights)) => (Some(model), weights),
        None => (None, 0),
    };
    let mut shapes = worker.measure(options, model, sources.cloned())?;
    if let Some(first) = shapes.iter_mut().flatten().next() {
        first.extra = first.extra.saturating_add(weights);
    }
    Ok(shapes)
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
/// its shapes' entries ([`shaped_keys`]), and one of another model its profiles'.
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
/// peer's ([`update_room`]), measured without loading anything: with `recapture`, a generation
/// that places the probes elsewhere, every graph is captured again; with `options`, the
/// generation's graph options where they differ from the serving ones, every graph of a runner
/// they keep the shape of is counted (a generation of other modules captures again the buckets
/// whose launches its model changes, which only loading it states, so the figure bounds what it
/// takes), and the graphs of every shape they give the runners, beside the storage and the
/// regions those take ([`kernels`]). None when it captures nothing again. What a validation of a
/// change reports before the change begins (`MeasureRoom`).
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
        // The room a shape takes follows from its forwards' allocations, whatever keys its
        // modules are compiled under.
        Some(options) if options.reshapes => measure(workers, binding, &options.runners, None)?,
        _ => Shapes::new(),
    };
    if !recapture && options.is_none() {
        return Ok(Vec::new());
    }
    let stated = options.map(|options| &options.stated);
    let every: Vec<Recaptured> = workers.iter().map(|_| Recaptured::Every).collect();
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

/// The modules a generation's schedulers serve: the built-in packages' module of `builtins` and
/// the deployment's module of `package`, its root package (`None` for a deployment without one,
/// whose schedulers serve the built-in schedule), both built and registered once on one
/// registry, so that a module that does not build or whose `main` fails fails the preparation,
/// with serving untouched, rather than the switch.
///
/// # Errors
///
/// A build's failure, or a module's.
pub(crate) fn schedule(
    builtins: &proto::config::Package,
    package: Option<&proto::config::Package>,
) -> Result<(registry::Module, Option<registry::Module>)> {
    let built = crate::package::module(builtins).with_context(|| {
        format!(
            "building the built-in packages' module from {}",
            builtins.directory
        )
    })?;
    let module = package
        .map(|package| {
            crate::package::module(package).with_context(|| {
                format!(
                    "building the deployment's module from {}",
                    package.directory
                )
            })
        })
        .transpose()?;
    crate::scheduler::Scheduler::check_schedule(&built, module.as_ref())
        .map_err(|fault| anyhow!("the generation's schedule: {fault}"))?;
    Ok((built, module))
}

/// Compares the functions generation `generation` changes (`changed` on this process's ranks,
/// and what every peer's preparation found changed on its ranks: the paths their kernels are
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
    (route, workers): (Option<&Route>, &[Arc<Worker>]),
    binding: &WeightBinding,
    generation: u64,
    changed: &[String],
    bound: Duration,
) -> Result<Vec<String>> {
    // No shadow batch of the generation reaches a peer's ranks before they hold it.
    let mut changed: BTreeSet<String> = changed.iter().cloned().collect();
    changed.extend(binding.prepared(generation)?);
    if changed.is_empty() {
        return Ok(Vec::new());
    }

    let changed: Vec<String> = changed.into_iter().collect();
    shadow(shadows, (route, workers), generation, &changed, bound)?;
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
/// (`Worker::paired`: a shape the runner cannot pair is reported uncompared and compares
/// nothing), a further pass is opened over the next batches, so a changed function is compared
/// on the first shape of live traffic that pairs.
///
/// A scheduler that hands its pass no batch within [`IDLE`] of the pass opening has no running
/// request to serve, and one whose batches paired nothing presents none that pairs: for each,
/// the engine computes the steps of its own (`runner::step::synthetic`) on every rank of the
/// scheduler's groups through `route` ([`drive`]). Those steps cover every kind of step the
/// generation's paired forwards compare, so the comparison then covers what traffic of every
/// kind would; a call beyond the tolerance or a step that failed refuses the update as a
/// served batch's shadow does. They read and write the ranks' scratch memory alone, so the
/// requests that arrive meanwhile are served as if no update were prepared.
///
/// A comparison of nothing is no comparison: an engine whose own steps pair nothing either
/// (a runner that pairs no step of its own) refuses the update at once, and one that forms no
/// step of its own (a process whose ranks of the scheduler's groups are all its peers') keeps
/// waiting for a running request's step, refusing the update once `bound`
/// (`worker_config.compare_timeout`) passed. Either names the functions that changed
/// (`changed`) and why nothing paired, so the update is abandoned rather than passed without
/// the comparison.
///
/// # Errors
///
/// A call beyond the tolerance, a shadow batch or a step of the engine's own that failed or
/// could not be formed, or nothing paired; every pass is ended then.
pub(crate) fn shadow(
    shadows: &[Arc<Mutex<Shadow>>],
    (route, workers): (Option<&Route>, &[Arc<Worker>]),
    generation: u64,
    changed: &[String],
    bound: Duration,
) -> Result<()> {
    let opened = Instant::now();
    let deadline = opened + bound;
    let idle = opened + IDLE.min(bound);
    let paired = || workers.iter().map(|worker| worker.paired()).sum::<u64>();
    let end = || {
        for shadow in shadows {
            lock(shadow).end();
        }
    };
    let nothing = |why: String| {
        let unpaired = uncompared(workers);
        anyhow!(
            "the shadow pass of the changed functions ({}) {why}, so nothing was compared, and \
             the update is abandoned rather than passed without the comparison{}",
            changed.join(", "),
            match unpaired.is_empty() {
                true => String::new(),
                false => format!(" ({})", unpaired.join("; ")),
            }
        )
    };

    // The schedulers whose groups ran the engine's own steps: their passes are ended, and the
    // comparison of their ranks is those steps'.
    let mut driven = vec![false; shadows.len()];
    loop {
        let mut replies = Vec::with_capacity(shadows.len());
        for (shadow, driven) in shadows.iter().zip(&driven) {
            let (reply, replied) = crossbeam_channel::bounded(1);
            if !driven {
                lock(shadow).open(generation, reply);
            }
            replies.push(replied);
        }

        for (index, replied) in replies.iter().enumerate() {
            if driven[index] {
                continue;
            }
            let shadow = &shadows[index];
            let failed = loop {
                // A pass that shadowed a batch waits for its shadow batches up to the bound; one
                // that shadowed none by `IDLE` is the engine's to drive.
                let until = match lock(shadow).started() {
                    true => deadline,
                    false => idle.min(deadline),
                };
                match replied.recv_deadline(until) {
                    Ok(Ok(())) => break None,
                    Ok(Err(error)) => break Some(anyhow!("scheduler {index}: {error}")),
                    Err(RecvTimeoutError::Disconnected) => {
                        break Some(anyhow!(
                            "the shadow pass of scheduler {index} was ended without a response"
                        ));
                    }
                    Err(RecvTimeoutError::Timeout) if Instant::now() >= deadline => {
                        break Some(nothing(format!(
                            "waited {}s: no running request ran a step on scheduler {index} that \
                             pairs",
                            bound.as_secs()
                        )));
                    }
                    Err(RecvTimeoutError::Timeout) => {
                        // The scheduler serves no running request: its pass gives way to the
                        // engine's own steps, unless this process forms none for its groups.
                        // The pass ends under the same lock that saw it shadow nothing and
                        // respond nothing (a pass responds under it), so no shadow batch's
                        // result is dropped unanswered.
                        let groups = {
                            let mut pass = lock(shadow);
                            if let Ok(response) = replied.try_recv() {
                                break response
                                    .err()
                                    .map(|error| anyhow!("scheduler {index}: {error}"));
                            }
                            if pass.started() {
                                continue;
                            }
                            pass.end();
                            pass.groups().to_vec()
                        };
                        match drive(route, workers, &groups, generation, deadline) {
                            Ok(true) => {
                                driven[index] = true;
                                break None;
                            }
                            Ok(false) => {
                                let (reply, again) = crossbeam_channel::bounded(1);
                                lock(shadow).open(generation, reply);
                                match again.recv_deadline(deadline) {
                                    Ok(Ok(())) => break None,
                                    Ok(Err(error)) => {
                                        break Some(anyhow!("scheduler {index}: {error}"));
                                    }
                                    Err(_) => {
                                        break Some(nothing(format!(
                                            "waited {}s: no running request ran a step on \
                                             scheduler {index} that pairs, and this process \
                                             forms no step of its own on its groups",
                                            bound.as_secs()
                                        )));
                                    }
                                }
                            }
                            Err(error) => break Some(error.context(format!("scheduler {index}"))),
                        }
                    }
                }
            };
            if let Some(failure) = failed {
                end();
                return Err(failure);
            }
        }

        // A process of no worker of its own (its ranks are its peers') pairs nothing here.
        if workers.is_empty() || paired() > 0 {
            return Ok(());
        }

        // The batches every pass shadowed paired nothing: the engine's own steps compare what
        // no running request's step could, on every scheduler not driven yet.
        let mut formed = false;
        for (index, shadow) in shadows.iter().enumerate() {
            if driven[index] {
                continue;
            }
            let groups = lock(shadow).groups().to_vec();
            match drive(route, workers, &groups, generation, deadline) {
                Ok(ran) => {
                    driven[index] = ran;
                    formed |= ran;
                }
                Err(error) => {
                    end();
                    return Err(error.context(format!("scheduler {index}")));
                }
            }
        }
        if paired() > 0 {
            return Ok(());
        }
        if formed || driven.iter().all(|driven| *driven) {
            end();
            return Err(nothing(
                "paired nothing on the steps of running requests nor on the engine's own".into(),
            ));
        }
    }
}

/// How long a shadow pass waits for its scheduler's first batch before the engine computes its
/// own steps ([`shadow`]): a scheduler that serves running requests hands its executor a batch
/// every step, so a pass that has shadowed no batch for a second belongs to a scheduler with no
/// request to serve, or to one whose step in flight outlasts it. The engine's own steps compare
/// the changed functions in either case, at the cost of their paired forwards alone, which run
/// between two of the scheduler's batches as a shadow batch does.
pub(crate) const IDLE: Duration = Duration::from_secs(1);

/// Computes the steps the engine forms of its own for generation `generation`'s paired forwards
/// (`Worker::synthetic`) on every rank of each of `groups` through `route`, each sequence's
/// batches one after the other in the group's order (`Route::shadow_run`), and waits until every
/// rank ran them, at most until `deadline`. The steps are formed by this process's first worker
/// of the group; a group this process holds no worker of forms none. Returns whether any step
/// ran.
///
/// A synthetic batch is a shadow batch whose rows name no request slot: its paired forwards
/// read and write the scratch page set of each rank's runner alone and produce no output, so a
/// request's step served between two of them is served as without them. Every rank of a group,
/// this process's and its peers', takes the same batches between the same two jobs of the
/// group, so their collectives pair.
///
/// # Errors
///
/// A kind of step a runner cannot form, a batch the route or a rank refused, a paired forward
/// that failed or compared a call beyond the tolerance, or a rank that did not run its batches
/// by `deadline`.
fn drive(
    route: Option<&Route>,
    workers: &[Arc<Worker>],
    groups: &[storage::runtime::GroupId],
    generation: u64,
    deadline: Instant,
) -> Result<bool> {
    let Some(route) = route else {
        return Ok(false);
    };

    let mut submitted = Vec::new();
    for group in groups {
        let Some(worker) = workers.iter().find(|worker| worker.group() == *group) else {
            continue;
        };
        for sequence in worker.synthetic(generation)? {
            let labels: Vec<String> = sequence
                .iter()
                .map(|batch| format!("batch {} ({})", batch.id.0, batch.shape))
                .collect();
            let submissions = route
                .shadow_run(sequence)
                .context("handing the engine's own steps to the ranks")?;
            submitted.extend(labels.into_iter().zip(submissions));
        }
    }
    if submitted.is_empty() {
        return Ok(false);
    }
    tracing::info!(
        generation,
        steps = submitted.len(),
        "no running request presents a step that pairs: the engine computes its own"
    );

    let mut failure = None;
    for (label, submission) in submitted {
        let waited = deadline.saturating_duration_since(Instant::now());
        let failed = match submission.wait_timeout(waited) {
            Some(Status::Success(_)) => continue,
            Some(Status::Failed(fault)) => anyhow!("the engine's own step {label} failed: {fault}"),
            Some(Status::Cancelled) => {
                anyhow!("the engine's own step {label}: a rank closed before it ran")
            }
            None => anyhow!("the engine's own step {label} did not end by the comparison's bound"),
        };
        failure.get_or_insert(failed);
    }
    failure.map_or(Ok(true), Err)
}

/// What a generation update that captures `recaptured` again on each of this process's workers
/// asks of every rank's device until its commit, this process's ranks then every peer's, in rank
/// order: the device bytes its graphs and rehearsals take beside the serving graphs, the room the
/// device has, and the KV units the rank's cache gives up while the update holds both
/// generations' graphs when the room does not hold them (`binding::UpdateRoom`). A generation of
/// other graph options (`stated`, which every peer measures its own runners under) counts, for
/// each runner its options shape, what `shapes` measured of it in place of its graphs' own
/// figure: every graph of the shape, its rehearsal, its storage and its region. A peer counts
/// every graph of the runners the options keep the shape of: its own preparation, from its own
/// daemon's command, is what states which of them its ranks capture again. What a validation of
/// the update states before it begins; the KV policy demotes those units' pages to host memory
/// and the ranks give their segments back (`WeightBinding::release_segments`) before the
/// update's captures, and create them again once it committed or rolled back
/// (`WeightBinding::create_segments`).
///
/// # Errors
///
/// A worker that closed, or a rank's quota or device that cannot be read, here or on a peer.
pub(crate) fn update_room(
    workers: &[Arc<Worker>],
    binding: &WeightBinding,
    recaptured: &[Recaptured],
    (shapes, stated): (&Shapes, Option<&proto::config::GraphOptions>),
) -> Result<Vec<UpdateRoom>> {
    let extra = update_bytes(workers, recaptured, shapes)?;
    Ok(binding.update_rooms(stated, |device| extra.get(&device.0).copied().unwrap_or(0))?)
}

/// [`update_room`] of this process's ranks alone, every graph of a runner `shapes` does not
/// shape captured again: what a peer responds.
///
/// # Errors
///
/// As [`update_room`].
pub(crate) fn update_room_here(
    workers: &[Arc<Worker>],
    binding: &WeightBinding,
    shapes: &Shapes,
) -> Result<Vec<UpdateRoom>> {
    let every: Vec<Recaptured> = workers.iter().map(|_| Recaptured::Every).collect();
    let extra = update_bytes(workers, &every, shapes)?;
    Ok(binding.update_rooms_here(|device| extra.get(&device.0).copied().unwrap_or(0))?)
}

/// The bytes a generation update that captures `recaptured` again on each worker takes on each
/// device beside what serves, by CUDA ordinal, over the workers on it: each runner's graphs'
/// figure for the buckets it captures again (`Graphs::update_bytes`), or, for a runner a
/// generation of other graph options shapes, what `shapes` measured of its shape.
fn update_bytes(
    workers: &[Arc<Worker>],
    recaptured: &[Recaptured],
    shapes: &Shapes,
) -> Result<BTreeMap<i32, u64>> {
    let mut extra: BTreeMap<i32, u64> = BTreeMap::new();
    for (index, worker) in workers.iter().enumerate() {
        let Some(device) = worker.device() else {
            continue;
        };
        let measured = shapes.get(index).map(Vec::as_slice).unwrap_or_default();
        let shaped: Vec<bool> = measured.iter().map(Option::is_some).collect();
        let captured = recaptured.get(index).cloned().unwrap_or(Recaptured::Every);
        let graphs = worker.update_bytes(captured, shaped)?;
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
    schedule: &(registry::Module, Option<registry::Module>),
) -> Result<()> {
    if schedulers.is_empty() {
        return Ok(());
    }
    at_boundary(schedulers, || {
        let replies = ask(schedulers, |reply| {
            Message::SetSchedule(schedule.0.clone(), schedule.1.clone(), reply)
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

/// Switches every scheduler and every worker to generation `generation` (`Switch`), and returns
/// the switch of the buckets that goes on during the trial ([`Switching`]).
///
/// At one batch boundary every scheduler serves `schedule`, the generation's modules, keeping the
/// ones it replaces, and the batches formed from there on carry `generation` as their schedule
/// and kernel stamps (`served`). When the generation changes kernels on this process's workers,
/// the hottest group of the buckets it captures again then switches to its new graphs as soon
/// as every rank of every group installed it (`Worker::ready`, through `route`, the peers' ranks
/// included): the first worker's capture thread takes the buckets the most replayed first, and a
/// group is a few buckets that every rank takes between the same two batches
/// (`Route::switch_buckets`). The workers then switch to the generation whole at one boundary:
/// their eager forwards launch its kernels, every bucket it keeps the graph of and every bucket
/// switched serves from it, and its trial begins. The other groups switch during the trial, each
/// as every rank installed it ([`Switching`]); the kept generation serves them until then.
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
    route: Option<&Arc<Route>>,
    workers: &[Arc<Worker>],
    served: &Generations,
    (generation, failed): (u64, Failed),
    schedule: &(registry::Module, Option<registry::Module>),
    limits: Option<(&Arc<GraphLimits>, &Arc<GraphLimits>)>,
) -> Result<Option<Switching>> {
    let ranks = route.map(Arc::as_ref);
    if let Some(limits) = limits {
        return switch_whole(schedulers, ranks, served, (generation, schedule), limits)
            .map(|()| None);
    }
    let kept = served.schedule();
    let set = at_boundary(schedulers, || {
        let replies = ask(schedulers, |reply| {
            Message::SetSchedule(schedule.0.clone(), schedule.1.clone(), reply)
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
            on_ranks(ranks, |route| route.rollback(generation)),
            &format!("rolling generation {generation} back"),
        );
        if let Err(error) = rolled {
            tracing::error!(%error, generation, "a device did not give the generation back");
        }
        return Err(failure.context(format!("switching to generation {generation}")));
    }

    // The kernels follow, the hottest group then whole; a failure there returns every scheduler
    // and every rank to what served before the switch.
    let kernels = switch_kernels(route, workers, (generation, failed));
    match kernels {
        Ok(switching) => Ok(switching),
        Err(failure) => {
            let back = at_boundary(schedulers, || {
                let devices = ended(
                    on_ranks(ranks, |route| route.rollback(generation)),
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
            Err(failure.context(format!("switching to generation {generation}")))
        }
    }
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
    (generation, schedule): (u64, &(registry::Module, Option<registry::Module>)),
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
            Message::SetSchedule(schedule.0.clone(), schedule.1.clone(), reply)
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

/// The kernels' half of [`switch`]: the hottest group of buckets as every rank installed it, then
/// the generation whole, its trial beginning; the other groups switch on a thread of their own
/// ([`Switching`]). Nothing when no worker of this process prepared the generation, which then
/// changes no kernel.
fn switch_kernels(
    route: Option<&Arc<Route>>,
    workers: &[Arc<Worker>],
    (generation, failed): (u64, Failed),
) -> Result<Option<Switching>> {
    let Some(route) = route else {
        return Ok(None);
    };
    let Some((order, fresh)) = workers.iter().find_map(|worker| worker.order(generation)) else {
        return Ok(None);
    };

    let what = format!("switching the buckets of generation {generation}");
    let mut groups: Vec<Vec<Key>> = order
        .chunks(SWITCHED_TOGETHER)
        .map(<[Key]>::to_vec)
        .collect();
    // The hottest group serves the generation before its trial begins, and so does every group
    // of a bucket no kept graph serves, which come first: the generation's runner policy may
    // replay such a bucket from its switch on.
    let before = fresh.div_ceil(SWITCHED_TOGETHER).max(1).min(groups.len());
    for group in groups.drain(..before) {
        ended(vec![route.ready(generation, Some(group.clone()))], &what)?;
        ended(vec![route.switch_buckets(generation, group)], &what)?;
    }
    ended(
        vec![route.switch(generation)],
        &format!("switching to generation {generation}"),
    )?;
    Ok(Some(Switching::start(
        Arc::clone(route),
        (generation, failed),
        groups,
    )?))
}

/// What a switch of a trial's buckets that failed is told, with the failure's reason: the
/// engine rolls the trial back ([`Switching`]).
pub(crate) type Failed = Box<dyn FnOnce(String) + Send>;

/// The switch of a generation's buckets after its hottest group, which goes on during its trial
/// on a thread of its own ([`switch`]): each group switches as soon as every rank installed it,
/// then the thread waits until every rank installed every bucket the generation captures again,
/// a peer's and another group's included. The trial commits once it ended ([`commit`]), whose
/// job switches every bucket still held on any rank; a rollback stops it first ([`rollback`]).
/// Until a bucket switches, the kept generation serves it.
pub(crate) struct Switching {
    thread: Option<JoinHandle<Result<()>>>,
    stopped: Arc<AtomicBool>,
    generation: u64,
}

impl Switching {
    /// Starts switching `groups` of generation `generation` on every rank of `route`, in order;
    /// a failure that ends the switch before it was stopped is told to `failed`.
    ///
    /// # Errors
    ///
    /// When the thread cannot start.
    fn start(
        route: Arc<Route>,
        (generation, failed): (u64, Failed),
        groups: Vec<Vec<Key>>,
    ) -> Result<Self> {
        let stopped = Arc::new(AtomicBool::new(false));
        let stop = Arc::clone(&stopped);
        let thread = std::thread::Builder::new()
            .name(format!("switch-{generation}"))
            .spawn(move || {
                let what = format!("switching the buckets of generation {generation}");
                let switched = (|| {
                    for group in groups {
                        if stop.load(Ordering::Acquire) {
                            return Ok(());
                        }
                        ended(vec![route.ready(generation, Some(group.clone()))], &what)?;
                        if stop.load(Ordering::Acquire) {
                            return Ok(());
                        }
                        ended(vec![route.switch_buckets(generation, group)], &what)?;
                    }
                    if stop.load(Ordering::Acquire) {
                        return Ok(());
                    }
                    ended(vec![route.ready(generation, None)], &what)
                })();
                if let Err(error) = &switched
                    && !stop.load(Ordering::Acquire)
                {
                    tracing::warn!(generation, %error, "the trial's buckets did not switch");
                    failed(format!("{error:#}"));
                }
                switched
            })
            .context("starting the switch of a generation's buckets")?;
        Ok(Self {
            thread: Some(thread),
            stopped,
            generation,
        })
    }

    /// Waits until every group switched and every rank installed every bucket: what the commit
    /// begins with.
    ///
    /// # Errors
    ///
    /// The failure that ended the switch: a capture that failed on a rank, or a rank that did
    /// not switch.
    pub(crate) fn finish(mut self) -> Result<()> {
        match self.thread.take() {
            Some(thread) => thread.join().map_err(|_| {
                anyhow!(
                    "the switch of generation {}'s buckets panicked",
                    self.generation
                )
            })?,
            None => Ok(()),
        }
    }

    /// Switches no further group: what a rollback begins with. The group in flight, if any,
    /// ends once its rank's rollback fails its readiness, so the caller rolls the ranks back and
    /// then waits for the thread ([`Switching::finish`]).
    pub(crate) fn stop(&self) {
        self.stopped.store(true, Ordering::Release);
    }
}

impl Drop for Switching {
    fn drop(&mut self) {
        self.stopped.store(true, Ordering::Release);
        // A switch dropped without a commit or a rollback is the engine's end: its ranks close,
        // which ends every wait of the thread.
        drop(self.thread.take());
    }
}

/// Ends the trial of generation `generation` in its favour (`Commit`), once its buckets switched
/// ([`Switching::finish`]): every worker switches every bucket the generation still holds and
/// releases the generation it kept, behind the batches it holds and so after the kept
/// generation's last one,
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
    // A generation that changed no kernel holds nothing on the ranks to commit. Every bucket it
    // captures again is installed on every rank before the commit (`Switching::finish`), so the
    // commit's job switches those still held and releases the kept generation behind them.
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
