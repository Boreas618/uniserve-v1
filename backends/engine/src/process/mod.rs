//! A node's main process for one epoch: its control thread.
//!
//! The daemon starts one main process per node and epoch from the epoch's launch file, and
//! [`run`] serves it until the daemon commands it down, it loses its daemon, or the epoch fails.
//! The control thread is [`MainProcess`]: it holds where the engine is ([`lifecycle`]), the
//! requests and their streams ([`requests`]), and the started epoch ([`Engine`]), and it blocks
//! in one place: a `Select` over its inbox and every scheduler's outputs, until the earliest of
//! the watchdog's deadline and the next metrics second ([`MainProcess::serve`]). Nothing reaches
//! it but messages, and nothing it does waits:
//!
//! | Thread | One per | Blocks on | Sends |
//! | --- | --- | --- | --- |
//! | Control | process | its `Select` | frames to the fronts, reports to the process interface, `Message`s to the schedulers, jobs |
//! | Request reader | daemon front | a read of its connection | `Input::Frame`, then `FrontClosed` |
//! | Command reader | process | a read of the process interface | `Input::Command` |
//! | Start | process, once | the rank start (`start`) | the `Engine` or the failure, as `Done` |
//! | Operations | process | its job channel, then each job's waits | each job's `Done`, in submission order |
//! | Work | job beside the batches | the job's waits | its `Done` |
//! | Scheduler | DP rank | its inbox | `Output`s; batches to its executor |
//!
//! A job is a closure that runs elsewhere and returns the [`Completed`] the control thread
//! applies when it ends (`MainProcess::apply_completed`). The operations thread runs, one at a time and in order, every
//! job that pauses the schedulers or changes the ranks' device memory (a switch, a commit, a
//! rollback, sleep and wake, a flush, an expert commit, making room, growing, the release after
//! a `Shrunk`, the start and the end of a drain), so two pause sequences never
//! interleave; while the engine drains the control thread starts none that pauses the schedulers,
//! since a `Resume` ends a drain as well as a pause (`Lifecycle::boundary_refusal`). A job beside
//! the batches (a preparation, an adapter, a profiling change, a drain's wait, an attach) runs on
//! a thread of its own. The job functions are `generation`, `epoch` and `operations`, which read
//! the engine's parts and never this thread's state.
//!
//! The control thread and the request interface are library code: [`serve`] runs them over two
//! given connections and a [`Start`], the function that builds the [`Engine`]. The binary's
//! start loads ranks and opens a session with the node's Storage Server; a test's builds fakes,
//! and everything above that seam is the same code.

pub(crate) mod binding;
mod chat;
pub(crate) mod controllers;
mod daemon;
mod describe;
pub(crate) mod egress;
mod epoch;
mod generation;
pub mod handlers;
mod lifecycle;
mod operations;
pub(crate) mod ranks;
mod reports;
mod requests;
mod router;
pub(crate) mod sanitizer;
mod shapes;
pub(crate) mod start;
mod video;

pub(crate) use self::sanitizer::run_sanitizer_worker;

use std::collections::{BTreeMap, HashMap, VecDeque};
use std::num::NonZeroU32;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use crate::batch::Numerics;
use crate::executor::messages::RankOperation;
use crate::executor::peers::Liveness;
use crate::worker::watchdog::Watchdog;
use anyhow::{Context as _, Result, bail};
use crossbeam_channel::{Receiver, Select, Sender};
use proto::config::EngineArgs;
use proto::process::command;
use proto::request::wire::{self, engine_command, from_engine};
use proto::request::{ArtifactMedia, RequestId};

use service::{Connection, lock};

pub use daemon::connect;
use lifecycle::{Lifecycle, Update};
use reports::{starting, weight_reports};
use requests::RequestStream;
pub use start::Engine;

use crate::scheduler::Output;
use proto::config::Tuning;

/// The daemon's answer to an ask a request's handler made while it handles the request.
enum Answer {
    /// The rows of a cursor (`wire::Fetch`).
    Rows(wire::FetchResponse),
    /// The media a video request names by URL (`wire::FetchMedia`), which came beside the
    /// answer's frame.
    Media(wire::MediaFetched, Vec<Arc<proto::MappedMedia>>),
}

/// Builds the started epoch from the launch: the binary's rank start, or a test's fakes. It
/// runs on a thread of its own while the control thread serves.
pub type Start = Box<dyn FnOnce(&EngineArgs) -> Result<Engine> + Send>;

/// Outcome produced by a background job and applied on the control thread.
enum Completed {
    Started(Box<Result<Engine>>),
    /// An epoch update target's sanitizer compared it against its predecessor's published Gen 0
    /// `GoldenRef` ([`sanitizer::Sanitizer::succeed`]).
    Sanitized(Result<Option<sanitizer::Succession>>),
    Suspended(std::result::Result<(), crate::worker::Error>),
    /// The start that parks for its promotion was readied before it reports `Parked`
    /// ([`epoch::ready_promotion`]), or failed to be.
    Readied(Result<epoch::Opening>),
    Opened(Result<epoch::Opening>),
    LoadModules {
        generation: u64,
        job: Box<dyn FnOnce() -> Result<()> + Send>,
        reply: Sender<Result<()>>,
    },
    /// The preparation of `generation` for update `update` ended.
    Prepared {
        generation: u64,
        update: u64,
        result: Box<Result<(Prepared, Vec<String>)>>,
    },
    Switched {
        generation: u64,
        shaped: Option<Box<Shaped>>,
        numerics: Numerics,
        result: Result<Option<generation::Switching>>,
    },
    /// The switch of generation `generation`'s buckets during its trial failed for `reason`.
    SwitchingFailed {
        generation: u64,
        reason: String,
    },
    Committed {
        generation: u64,
        result: Result<()>,
    },
    /// The switch back to `kept` for update `update` ended.
    RolledBack {
        kept: u64,
        update: u64,
        reason: String,
        result: Result<()>,
    },
    Draining {
        epoch: u64,
        replies: Result<Vec<Receiver<()>>>,
    },
    DrainRepliesDone {
        epoch: u64,
    },
    Drained {
        epoch: u64,
    },
    Shrunk {
        region: u8,
        units: u32,
        released: Result<(binding::Released, u64)>,
    },
    Attached {
        address: String,
        result: Result<(Connection, NonZeroU32)>,
        process: Option<Result<Connection>>,
    },
    Operated {
        front: usize,
        id: u64,
        /// Boxed: an operation's reports are several times the size of every other completion.
        result: Box<Result<Option<wire::operated::Reports>>>,
    },
    FractionsLowered {
        front: usize,
        id: u64,
        config: Box<proto::config::EngineConfig>,
        result: Result<()>,
    },
    /// KV tail shrink preceding `StartExperts` finished on the operations thread.
    ExpertsRoomMade {
        front: usize,
        id: u64,
        result: Result<()>,
    },
    InstallProgram {
        front: usize,
        id: u64,
        /// The program prepared beside serving: its packages, modules and instances.
        program: Box<reports::ProgramReady>,
    },
    ProgramInstalled {
        front: usize,
        id: u64,
        target: (proto::config::Package, Option<proto::config::Package>),
        built: (crate::modules::Built, Option<crate::modules::Built>),
        result: Result<()>,
    },
    /// The program a swap replaced, prepared again beside serving, and kept for a swap back
    /// ([`MainProcess::kept_program`]); `None` when it could not be prepared. The number is
    /// [`MainProcess::changes`] as the swap left it: a later change makes the program stale.
    ProgramKept(u64, Option<Box<reports::ProgramReady>>),
    /// The Storage Server requested GPU memory reclaim on `gpu` (`Event::Reclaim`).
    Reclaim {
        gpu: [u8; 16],
        bytes: u64,
    },
    /// The Storage Server lifted reclaim pressure on `gpu` (`Event::LiftReclaim`).
    LiftReclaim {
        gpu: [u8; 16],
    },
    Noop,
}

/// Number of persistent worker threads handling concurrent `HandleBytes` and `FormatEvents` RPCs.
const WORK_POOL_THREADS: usize = 16;

/// Number of threads, and of `HandlerHost` instances, that execute `/admin/query` statements.
///
/// A statement runs as long as its tables take to read, with no bound but the rows it reads, so
/// statements execute apart from the admin thread that serves `/metrics` and every other admin
/// route: a long statement delays none of them. Statements execute concurrently, each in an
/// instance of its own (an instance runs one call at a time, and its memory grows up to the
/// handler's budget, 1 GiB); four bound what concurrent statements hold, in instances and in the
/// daemon's cursors, while a statement waits only behind four that are already running.
const QUERY_POOL_THREADS: usize = 4;

/// Pool of engine-hosted wasm protocol `HandlerHost` instances, split into:
/// - a pooled set for concurrent inference `HandleBytes` / `FormatEvents` calls,
/// - a pooled set of [`QUERY_POOL_THREADS`] for `/admin/query` statements, and
/// - a dedicated `admin` slot for `/metrics` and the other `/admin*` routes, so observability
///   traffic never serializes or stalls token streaming, nor waits behind a statement.
///
/// A deployment handler that faulted in one instance is disabled in every instance of the same
/// deployment module: the pool keeps each disabled key with the module it faulted in
/// (`disabled`), learns them as each instance comes back, and disables them in every instance of
/// that module it hands out, idle or built on demand, until the next program's instances replace
/// the pool. The module, not the pool's epoch alone, decides: an instance of the program an
/// update replaced may still come back (or be built for a request accepted before the update)
/// after the update, and its faults are not the new program's.
struct HandlerPool {
    pool: std::sync::Mutex<Vec<handlers::HandlerHost>>,
    queries: std::sync::Mutex<Vec<handlers::HandlerHost>>,
    admin: std::sync::Mutex<Option<handlers::HandlerHost>>,
    epoch: AtomicU64,
    /// Each key whose deployment handler faulted in an instance of the current epoch, with the
    /// deployment module of that instance.
    disabled: std::sync::Mutex<Vec<(registry::Module, String)>>,
}

impl HandlerPool {
    fn new() -> Self {
        Self {
            pool: std::sync::Mutex::new(Vec::new()),
            queries: std::sync::Mutex::new(Vec::new()),
            admin: std::sync::Mutex::new(None),
            epoch: AtomicU64::new(0),
            disabled: std::sync::Mutex::new(Vec::new()),
        }
    }

    /// Invalidates all cached handler instances after a package or generation change.
    fn reset(&self) {
        self.epoch.fetch_add(1, Ordering::AcqRel);
        service::lock(&self.pool).clear();
        service::lock(&self.queries).clear();
        *service::lock(&self.admin) = None;
        service::lock(&self.disabled).clear();
    }

    /// Serves the next calls with `hosts`, instances of a program's modules prepared beside
    /// serving, in place of every cached instance: a host checked out before is dropped when it
    /// returns ([`PooledHandler`]). The instances replaced are taken out under the pool's lock,
    /// which every response takes, and dropped beside it (`crate::reaper`).
    fn install(&self, hosts: Vec<handlers::HandlerHost>) {
        self.epoch.fetch_add(1, Ordering::AcqRel);
        let replaced = std::mem::replace(&mut *service::lock(&self.pool), hosts);
        let admin = service::lock(&self.admin).take();
        crate::reaper::reap((replaced, admin));
        service::lock(&self.disabled).clear();
    }

    /// Disables in `host` every deployment handler that faulted in another instance of its
    /// deployment module.
    fn disable_faulted(&self, host: &mut handlers::HandlerHost) {
        let Some(module) = host.deployment().cloned() else {
            return;
        };
        let keys: Vec<String> = service::lock(&self.disabled)
            .iter()
            .filter(|(faulted, _)| faulted.same_bytes(&module))
            .map(|(_, key)| key.clone())
            .collect();
        for key in keys {
            host.disable(&key);
        }
    }

    /// Learns the deployment handlers `host`, checked out in `epoch`, disabled: an instance
    /// checked out before the current program's instances replaced the pool teaches nothing.
    fn learn_disabled(&self, epoch: u64, host: &handlers::HandlerHost) {
        let Some(module) = host.deployment() else {
            return;
        };
        let mut disabled = service::lock(&self.disabled);
        if self.epoch.load(Ordering::Acquire) != epoch {
            return;
        }
        for key in host.disabled() {
            let known = disabled
                .iter()
                .any(|(faulted, known)| known == key && faulted.same_bytes(module));
            if !known {
                disabled.push((module.clone(), key.to_owned()));
            }
        }
    }

    /// The instances idle in the pool: how many calls ran at once lately, which a program
    /// update prepares as many instances for.
    fn idle(&self) -> usize {
        service::lock(&self.pool).len()
    }

    fn build(
        builtins: &proto::config::Package,
        package: Option<&proto::config::Package>,
        context: handlers::HandlerContext,
    ) -> Result<handlers::HandlerHost> {
        let built = crate::package::module(builtins).map_err(|err| anyhow::anyhow!("{err}"))?;
        let module = package
            .map(crate::package::module)
            .transpose()
            .map_err(|err| anyhow::anyhow!("{err}"))?;
        handlers::HandlerHost::new(&built, module.as_ref(), "/", context)
            .map_err(|err| anyhow::anyhow!("{err}"))
    }

    /// Checks out a pooled inference `HandlerHost` (creating one on demand if none are idle).
    fn checkout(
        &self,
        builtins: &proto::config::Package,
        package: Option<&proto::config::Package>,
        context: handlers::HandlerContext,
    ) -> Result<PooledHandler<'_>> {
        self.checkout_from(&self.pool, WORK_POOL_THREADS, builtins, package, context)
    }

    /// Checks out a `HandlerHost` of the statements' pool (creating one on demand if none are
    /// idle).
    fn checkout_query(
        &self,
        builtins: &proto::config::Package,
        package: Option<&proto::config::Package>,
        context: handlers::HandlerContext,
    ) -> Result<PooledHandler<'_>> {
        self.checkout_from(
            &self.queries,
            QUERY_POOL_THREADS,
            builtins,
            package,
            context,
        )
    }

    /// Checks out a `HandlerHost` of `hosts`, which keeps `capacity` idle ones at most.
    fn checkout_from<'a>(
        &'a self,
        hosts: &'a std::sync::Mutex<Vec<handlers::HandlerHost>>,
        capacity: usize,
        builtins: &proto::config::Package,
        package: Option<&proto::config::Package>,
        context: handlers::HandlerContext,
    ) -> Result<PooledHandler<'a>> {
        let epoch = self.epoch.load(Ordering::Acquire);
        let existing = service::lock(hosts).pop();
        let mut host = match existing {
            Some(host) => {
                host.set_context(context);
                host
            }
            None => Self::build(builtins, package, context)?,
        };
        self.disable_faulted(&mut host);
        Ok(PooledHandler {
            pool: self,
            hosts,
            capacity,
            epoch,
            host: Some(host),
        })
    }

    /// Runs `f` on the dedicated observability/admin `HandlerHost` without contending on the
    /// inference pool.
    fn with_admin<T>(
        &self,
        builtins: &proto::config::Package,
        package: Option<&proto::config::Package>,
        context: handlers::HandlerContext,
        f: impl FnOnce(&mut handlers::HandlerHost) -> std::result::Result<T, registry::Error>,
    ) -> Result<T> {
        let epoch = self.epoch.load(Ordering::Acquire);
        let mut guard = service::lock(&self.admin);
        if let Some(host) = guard.as_ref() {
            host.set_context(context);
        } else {
            *guard = Some(Self::build(builtins, package, context)?);
        }
        let host = guard
            .as_mut()
            .ok_or_else(|| anyhow::anyhow!("admin handler host missing"))?;
        self.disable_faulted(host);
        let result = f(host);
        self.learn_disabled(epoch, host);
        match result {
            Ok(value) => Ok(value),
            Err(err) => {
                if matches!(err, registry::Error::Fault(_) | registry::Error::Ended(_)) {
                    *guard = None;
                }
                Err(anyhow::anyhow!("{err}"))
            }
        }
    }
}

/// RAII checkout guard returning a healthy `HandlerHost` to [`HandlerPool`] on drop unless
/// discarded after a wasm fault or invalidated by a generation change.
struct PooledHandler<'a> {
    pool: &'a HandlerPool,
    /// The set the host returns to, which keeps `capacity` idle hosts at most.
    hosts: &'a std::sync::Mutex<Vec<handlers::HandlerHost>>,
    capacity: usize,
    epoch: u64,
    host: Option<handlers::HandlerHost>,
}

impl PooledHandler<'_> {
    /// The host checked out. It is present from the checkout until the guard is dropped.
    ///
    /// # Errors
    ///
    /// A guard whose host was already given back.
    fn get_mut(&mut self) -> Result<&mut handlers::HandlerHost> {
        self.host
            .as_mut()
            .ok_or_else(|| anyhow::anyhow!("the pooled handler host was already given back"))
    }

    /// Drops the instance after a fault its fallback did not answer; the handlers it disabled
    /// stay disabled in the others.
    fn discard(&mut self) {
        if let Some(host) = self.host.take() {
            self.pool.learn_disabled(self.epoch, &host);
        }
    }
}

impl Drop for PooledHandler<'_> {
    fn drop(&mut self) {
        let Some(host) = self.host.take() else {
            return;
        };
        self.pool.learn_disabled(self.epoch, &host);
        if self.pool.epoch.load(Ordering::Acquire) != self.epoch {
            return;
        }
        let mut hosts = service::lock(self.hosts);
        if self.pool.epoch.load(Ordering::Acquire) == self.epoch && hosts.len() < self.capacity {
            hosts.push(host);
        }
    }
}

/// A job: work off the control thread, which returns what the control thread applies when it
/// ends.
type Job = Box<dyn FnOnce() -> Completed + Send>;

/// What reaches the control thread's inbox.
pub(crate) enum Input {
    /// A frame of the request interface from front `.0`, with the condition media that came with
    /// it (`Submit`), in the order its requests' conditions state them.
    Frame(usize, Box<wire::ToEngine>, Vec<Arc<proto::MappedMedia>>),
    /// Front `.0` closed.
    FrontClosed(usize),
    /// A command of process link `.0`, boxed as the largest message of the channel;
    /// `None` once the daemon closed that link.
    Command(u64, Option<Box<proto::process::Command>>),
    /// A peer link of the epoch closed: it was lost, or the scheduler node closed this peer's
    /// link in order, which ends the epoch.
    LinkClosed(String),
    /// The worker of rank `.0` of the started epoch found a sticky error on its device's context.
    Faulted(usize),
    /// The supervising daemon sent `SIGTERM` so this process ends its workers and destroys its
    /// communicators in order before exiting.
    Terminate,
}

/// A prepared generation's graph options where they differ from the serving ones, with the
/// bounds they hold the engine to ([`shapes::Bounds`]), and whether they shape the runners
/// otherwise (`generation::Options::reshapes`): only such options switch the schedulers' limits.
struct Shaped {
    options: proto::config::GraphOptions,
    bounds: shapes::Bounds,
    reshapes: bool,
}

/// Builds candidate runner options and scheduling bounds for a generation's `stated` graph options
/// when they differ from `serving`. Runs on the preparation worker thread because
/// [`shapes::runner_options`] queries `Runner::buckets` and may compile the deployment's wasm
/// module, which must never block the engine's control loop.
fn shape_generation(
    config: &proto::config::EngineConfig,
    engine_bounds: &shapes::Bounds,
    serving: &proto::config::GraphOptions,
    stated: proto::config::GraphOptions,
) -> Result<(Option<generation::Options>, Shaped)> {
    // Only the buckets, the candidates, the drafts and the acceptance rule the model opens with
    // shape the runners: options that differ in their modules alone keep every runner's shape and
    // graphs, and capture again only the buckets whose launches the generation's model changes.
    let reshapes = stated.reshapes(serving);
    let runners = shapes::runner_options(config, &stated)
        .map_err(|error| anyhow::anyhow!("the generation's graph options: {error:#}"))?;
    let bounds = engine_bounds.under(config, &runners, stated.max_logprobs);
    Ok((
        Some(generation::Options {
            stated: stated.clone(),
            runners,
            reshapes,
            recapture: false,
            serving: serving.clone(),
        }),
        Shaped {
            options: stated,
            bounds,
            reshapes,
        },
    ))
}

/// What a preparation made ready: the modules the generation's schedulers serve, its built-in
/// packages' module and its deployment's module (none for the built-in schedule alone), and its
/// graph options where they differ from the serving ones.
struct Prepared {
    schedule: (registry::Module, Option<registry::Module>),
    shaped: Option<Shaped>,
    /// The kernel sources of the generation's packages, for a generation of other graph options.
    sources: Option<Arc<ops::compute::Sources>>,
    /// What the generation's kernels compute with ([`crate::modules::numerics`]).
    numerics: Numerics,
    /// How many times a model was opened to prepare the generation: by the shadow sandbox to
    /// verify it and by this process's ranks to stage it.
    opens: u64,
}

/// Has `shaped`, a generation's graph options and bounds, name the checkpoint its schedulers ask
/// what each request computes next ([`crate::scheduler::GraphLimits::model`]) when its options
/// state another drafter than `serving`'s: the checkpoint of a deployment of `config` with the
/// generation's drafter composed, the one its ranks' model reads. A generation of the serving
/// drafter keeps the serving checkpoint, and an engine whose schedulers ask no model asks none.
///
/// # Errors
///
/// The generation's checkpoint does not open or its drafter does not compose.
fn asked_model(
    shaped: &mut Shaped,
    serving: &proto::config::GraphOptions,
    config: &proto::config::EngineConfig,
) -> Result<()> {
    if shaped.options.drafter == serving.drafter || shaped.bounds.scheduling.model.is_none() {
        return Ok(());
    }

    let mut drafting = config.clone();
    drafting.speculative.model_dir = shaped.options.drafter.as_ref().map(PathBuf::from);
    let checkpoint = ranks::read_checkpoint(&drafting)
        .context("opening the checkpoint the generation's schedulers ask")?;
    let mut limits = (*shaped.bounds.scheduling).clone();
    limits.model = Some(crate::scheduler::ModelCheckpoint(Arc::new(checkpoint)));
    shaped.bounds.scheduling = Arc::new(limits);
    Ok(())
}

/// The engine's controller runtime in `slot`, opened over `builtins` and the deployment's
/// `package` when it holds none yet (the first `TuneControllers` or `ReadTargetLost`, and the
/// first after a program swap emptied it).
///
/// # Errors
///
/// When a module does not build or the runtime does not open.
fn open_controllers<'slot>(
    slot: &'slot mut Option<controllers::ControllerHost>,
    builtins: &proto::config::Package,
    package: Option<&proto::config::Package>,
) -> Result<&'slot mut controllers::ControllerHost> {
    if slot.is_none() {
        let built = crate::package::module(builtins)
            .map_err(|error| anyhow::anyhow!("building builtins module: {error}"))?;
        let pkg = package
            .map(crate::package::module)
            .transpose()
            .map_err(|error| anyhow::anyhow!("building deployment module: {error}"))?;
        let host =
            controllers::ControllerHost::open(&built, pkg.as_ref()).map_err(anyhow::Error::msg)?;
        *slot = Some(host);
    }
    slot.as_mut()
        .ok_or_else(|| anyhow::anyhow!("controller host unavailable"))
}

/// What placing each rank an epoch update's target places on this host on each GPU its launch
/// gives them costs, from the target's model opened on the meta device and the weights the host
/// retains (the `engine` command's describe mode, `process::Describe`).
///
/// # Errors
///
/// When the model cannot be opened, the host's Storage Server or a GPU cannot be read, or the
/// costs cannot be computed.
pub fn describe(describing: &proto::config::Describing) -> Result<proto::config::Description> {
    describe::describe(describing)
}

/// Runs the main process `launch` describes, until its daemon commands
/// it down or its epoch fails.
///
/// # Errors
///
/// When the launch is refused, or the daemon refuses the process or its
/// claim. A process whose epoch fails or loses a peer exits with status 1 without its orderly
/// close: a device or a collective may hold every rank.
pub fn run(launch: EngineArgs) -> Result<()> {
    // A deployment that checks its device interface checks every device operation of the
    // process, so the ledger starts before the first one.
    if launch.engine_config.worker.device_check {
        platform::trace::check_device_interface()
            .context("checking the device interface (`worker_config.device_check`)")?;
    }
    // Every media probe of the process holds to the deployment's bound, whichever request asks.
    crate::package::media::configure_probes(&launch.engine_config.media);

    let mut requests = launch
        .requests
        .parse()
        .map_err(std::io::Error::from)
        .and_then(|endpoint| Connection::connect(&endpoint))
        .with_context(|| format!("connecting to the daemon's requests at {}", launch.requests))?;
    let (window, agreed) = connect(&mut requests, &launch)?;
    tracing::info!(
        version = agreed.0,
        "the daemon serves this engine in its version of the engine interface"
    );

    // What fails before the control thread runs is said on the request interface: the daemon
    // waits for the state a start ends in, and a connection that closes says only that it went.
    let claimed = check(&launch).and_then(|()| {
        let mut process = launch
            .processes
            .parse()
            .map_err(std::io::Error::from)
            .and_then(|endpoint| Connection::connect(&endpoint))
            .with_context(|| {
                format!(
                    "connecting to the daemon's processes at {}",
                    launch.processes
                )
            })?;
        let (storage, filed) = daemon::claim(&mut process, &launch, agreed)?;
        Ok((process, storage, filed))
    });
    let (process, storage, filed) = match claimed {
        Ok(claimed) => claimed,
        Err(error) => {
            let failed = wire::State {
                state: wire::EngineState::Failed as i32,
                info: None,
                error: format!("{error:#}"),
            };
            let _ = daemon::send(&mut requests, from_engine::Kind::State(failed), None);
            return Err(error);
        }
    };

    let mut main = MainProcess::new(requests, window, agreed, process, launch)?;
    main.storage = Some(storage.clone());
    let _term_signal = install_term_signal(main.inbox.0.clone());
    let lost = main.link_closed();
    let start: Start = Box::new(move |launch| {
        // Load the schedule wasm module on a background thread while the ranks initialize their
        // communicators, profile models, and warm up graphs so schedule instantiation adds zero
        // wall-clock startup latency.
        let builtins = launch.engine_config.builtins.clone();
        let package = launch.engine_config.package.clone();
        let schedule = std::thread::Builder::new()
            .name("engine-schedule-load".to_owned())
            .spawn(move || generation::schedule(&builtins, package.as_ref()))
            .context("starting schedule module load")?;
        // The packages' device slices, which a module built without them builds on demand, are
        // built beside the ranks' start too: only the schedulers' keys wait for them.
        let builtins = launch.engine_config.builtins.clone();
        let package = launch.engine_config.package.clone();
        let slices = std::thread::Builder::new()
            .name("engine-slices".to_owned())
            .spawn(move || {
                crate::modules::slices(&builtins, package.as_ref())
                    .context("building the packages' device slices")
            })
            .context("starting the device slices' build")?;
        let liveness = Liveness::new(lost);

        start::start(launch, &storage, (schedule, slices), liveness)
    });
    if let Err(failed) = main.serve(start, filed) {
        let error = format!("{:#}", failed.error);
        tracing::error!(%error, "the main process ends: the epoch failed");
        // The process ends without destroying the communicators the failed epoch formed: its
        // last statement names every NCCL file they keep, those of communicators a package
        // formed since the last statement included, for its daemon to remove once it reaped it.
        state_shared_memory();
        // Flush stderr/stdout and terminate immediately via `_exit(1)` without running Rust or
        // C/C++ `atexit` destructors (including CUDA/NCCL library teardown, which can block
        // indefinitely on a wedged device or collective). The OS reclaims all process memory and
        // GPU contexts, and the daemon learns of the failure from the process exit status.
        let _ = std::io::Write::flush(&mut std::io::stdout());
        let _ = std::io::Write::flush(&mut std::io::stderr());
        // SAFETY: `_exit` terminates the current process immediately with status 1 and requires no
        // invariants beyond being called on a live process.
        unsafe { libc::_exit(1) };
    }
    tracing::warn!("the main process ends: a shutdown was commanded");
    // `MainProcess::end` already closed every scheduler and worker, destroyed NCCL communicators,
    // closed the Storage Server session, reset every CUDA primary context, and announced
    // `Stopped`. Exit directly after flushing logs to skip multi-second C++/CUDA `atexit`
    // teardown while the daemon waits to retire the epoch.
    let _ = std::io::Write::flush(&mut std::io::stdout());
    let _ = std::io::Write::flush(&mut std::io::stderr());
    // SAFETY: `_exit(0)` terminates cleanly after all engine resources have already been released.
    unsafe { libc::_exit(0) };
}

/// States the NCCL files this process's communicators keep linked in `/dev/shm` to its daemon,
/// which removes them once it reaped the process if the process ended without destroying the
/// communicators (`service::shm`); a statement that fails leaves them to the host.
///
/// The process states them as each group's communicators form (`ranks::load`), so a process
/// killed or failed at any point of its start leaves none unnamed, again once its start ended
/// and once admission opened (the communicators packages form), and last as a failed epoch ends
/// the process.
pub(crate) fn state_shared_memory() {
    if let Err(error) = service::shm::state() {
        tracing::warn!(%error, "the NCCL shared memory of this process could not be stated");
    }
}

/// How the control thread ended when its epoch failed: why, and the started epoch as the failure
/// left it.
///
/// The epoch is passed to the caller, the owner of the process's lifetime, instead of being
/// dropped: dropping a worker joins its thread, which a device that stopped making progress never
/// lets end, and its storage, given back, could still be addressed by device work or a peer rank.
/// The engine's executable ends the process while it holds the epoch ([`run`]).
pub struct Failed {
    /// Why the epoch failed: the start, a scheduler, a device, a stall or a lost peer.
    pub error: anyhow::Error,
    /// The started epoch, boxed as the error of every return it travels in; `None` when the epoch
    /// failed before its start ended.
    pub engine: Option<Box<Engine>>,
}

/// A failure that holds no epoch: one before the control thread or the start ran, or of the
/// orderly close, which consumed the epoch.
impl From<anyhow::Error> for Failed {
    fn from(error: anyhow::Error) -> Self {
        Self {
            error,
            engine: None,
        }
    }
}

/// Installs an async-signal-safe `SIGTERM` watcher ([`service::SignalWatch`]) that forwards
/// [`Input::Terminate`] into `inbox`, waking `MainProcess::serve` immediately so the engine can
/// close its workers and destroy NCCL communicators cleanly instead of leaking `/dev/shm/nccl-*`.
fn install_term_signal(inbox: Sender<Input>) -> Option<service::SignalWatch> {
    match service::SignalWatch::once(libc::SIGTERM, "sigterm-watch", move || {
        let _ = inbox.send(Input::Terminate);
    }) {
        Ok(watch) => Some(watch),
        Err(error) => {
            tracing::warn!(%error, "failed to install SIGTERM watcher");
            None
        }
    }
}

/// What the daemon is handed for the subscription `request`, which the handler at `key` accepted
/// from the connection's first `consumed` bytes: the subscription's head, which the daemon writes
/// at once, and the subscription it notifies of each batch of events (`Notify`).
fn subscribed(
    consumed: usize,
    key: String,
    request: hlse::request::Request,
    request_id: Option<String>,
) -> Result<wire::HandledBytes> {
    let consumed = u64::try_from(consumed).unwrap_or(u64::MAX);
    let Some(hlse::request::Action::Subscribe { head, after, kinds }) = request.action() else {
        bail!("a subscription's request asks no subscription");
    };
    let (after, kinds) = (*after, kinds.clone());
    let head = handlers::with_request_id(head.clone(), request_id.as_deref());

    // The head is written once, now: the notifications carry the request without it.
    let session = handlers::Subscription {
        key,
        request: request.accepted(),
        request_id,
    };
    let session = service::msgpack::encode(&session)
        .map_err(|err| anyhow::anyhow!("encoding a subscription: {err}"))?;
    Ok(wire::HandledBytes {
        need_more: false,
        need_bytes: 0,
        consumed,
        response: head,
        close_after: false,
        compute: None,
        subscription: Some(wire::Subscription {
            session,
            after,
            kinds,
        }),
        job: None,
    })
}

/// The operation on the leader daemon's job records `request` asks for: the record, the listing,
/// the cancellation or the media of a background request. `None` for a request that computes, a
/// background video request included, whose lowering creates its job.
fn job_operation(request: &hlse::request::Request) -> Option<wire::job_request::Kind> {
    use hlse::request::Action;
    use wire::job_request::Kind;

    match request.action()? {
        Action::Retrieve(id) => Some(Kind::Retrieve(id.clone())),
        Action::List => Some(Kind::List(wire::JobList {})),
        Action::Cancel(id) => Some(Kind::Cancel(id.clone())),
        Action::Content(id) => Some(Kind::Content(id.clone())),
        _ => None,
    }
}

/// The handler's view of the job record `record` (`hlse::handler::Job`).
fn job_of(record: wire::JobRecord) -> hlse::handler::Job {
    use hlse::handler::JobStatus;

    let status = match wire::JobStatus::try_from(record.status) {
        Ok(wire::JobStatus::Queued) | Err(_) => JobStatus::Queued,
        Ok(wire::JobStatus::InProgress) => JobStatus::InProgress,
        Ok(wire::JobStatus::Completed) => JobStatus::Completed,
        Ok(wire::JobStatus::Failed) => JobStatus::Failed,
    };
    hlse::handler::Job {
        id: record.id,
        model: record.model,
        created_at: record.created_at,
        completed_at: record.completed_at,
        expires_at: record.expires_at,
        seconds: record.seconds,
        num_frames: record.num_frames,
        fps: record.fps,
        size: record.size,
        status,
        phase: record.phase,
        completed_steps: record.completed_steps,
        total_steps: record.total_steps,
        inference_time_s: record.inference_time_s,
        stage_durations: (!record.stage_durations.is_empty())
            .then(|| record.stage_durations.into_iter().collect()),
        error: record.error.map(failure_of),
    }
}

/// The handler's view of a job's failure (`hlse::handler::Failure`).
fn failure_of(failure: wire::JobFailure) -> hlse::handler::Failure {
    hlse::handler::Failure {
        status: u16::try_from(failure.status).unwrap_or(500),
        code: failure.code,
        message: failure.message,
        param: failure.param,
    }
}

/// The outputs a handler responds to an operation on the job records with (`FormatJob`): the
/// refusal alone when the daemon refused it; otherwise each record it concerns, then the media
/// whose bytes the daemon writes after the handler's.
fn job_outputs(format: wire::FormatJob) -> Vec<hlse::handler::Output> {
    use hlse::handler::Output;

    if let Some(failure) = format.failure {
        return vec![Output::Failed(failure_of(failure))];
    }
    let mut outputs: Vec<Output> = format
        .jobs
        .into_iter()
        .map(|record| Output::Job(Box::new(job_of(record))))
        .collect();
    if let Some(media) = format.media {
        outputs.push(Output::Media {
            content_type: media.content_type,
            length: media.length,
        });
    }
    outputs
}

/// The response of a synchronous video request to its events (`FormatEvents` of a
/// [`handlers::VideoSession`]): its job's record, advanced by the events (its phase and steps,
/// completed once it finished), then the video its `Artifact` carries, whose bytes the daemon
/// writes after the handler's; or the request's failure.
///
/// # Errors
///
/// An event that does not decode, or a handler that cannot be checked out or that fails.
fn format_video(
    handlers: &HandlerPool,
    (builtins, package): (&proto::config::Package, Option<&proto::config::Package>),
    session: handlers::VideoSession,
    events: Vec<wire::TimedEvent>,
) -> Result<Option<wire::operated::Reports>> {
    use hlse::handler::{Failure, Output};
    use proto::request::{Event, FinishReason, RejectionKind};

    let handlers::VideoSession {
        video,
        model,
        seconds,
        num_frames,
        fps,
        size,
        total_steps,
    } = session;
    let mut job = job_of(wire::JobRecord {
        model,
        seconds,
        num_frames,
        fps,
        size,
        total_steps,
        ..wire::JobRecord::default()
    });
    let mut media = None;
    let mut failure = None;
    for timed in events {
        let Some(event) = timed.event else {
            continue;
        };
        // The artifact's bytes stay the daemon's, which it writes after the response: the event
        // states their media type and length.
        if let Some(wire::event::Kind::Artifact(artifact)) = &event.kind {
            media = Some(Output::Media {
                content_type: artifact.content_type.clone(),
                length: artifact.bytes,
            });
            continue;
        }
        let (_, event) = Event::from_wire(event, None)
            .map_err(|err| anyhow::anyhow!("decoding a video request's event: {err}"))?;
        match event {
            Event::MediaProgress {
                phase,
                completed_steps,
            } => {
                job.phase = Some(phase);
                job.completed_steps = completed_steps;
                job.status = hlse::handler::JobStatus::InProgress;
            }
            Event::Finished {
                reason: FinishReason::Completed,
                ..
            } => {
                job.status = hlse::handler::JobStatus::Completed;
                job.completed_steps = job.total_steps;
            }
            Event::Rejected { kind, message } => {
                let (status, code) = match kind {
                    RejectionKind::Invalid => (400, "invalid_request_error"),
                    _ => (503, "server_error"),
                };
                failure.get_or_insert(Failure {
                    status,
                    code: code.to_owned(),
                    message,
                    param: None,
                });
            }
            Event::Error { message } => {
                failure.get_or_insert(Failure {
                    status: 500,
                    code: "server_error".to_owned(),
                    message,
                    param: None,
                });
            }
            Event::Finished { reason, .. } => {
                failure.get_or_insert(Failure {
                    status: 500,
                    code: "server_error".to_owned(),
                    message: format!("the video request ended with {reason:?} and no video"),
                    param: None,
                });
            }
            _ => {}
        }
    }
    let failed = failure.is_some() || media.is_none();
    let outputs = match (failure, media) {
        (Some(failure), _) => vec![Output::Failed(failure)],
        (None, Some(media)) => vec![Output::Job(Box::new(job)), media],
        (None, None) => vec![Output::Failed(Failure {
            status: 500,
            code: "server_error".to_owned(),
            message: "the video request ended with no video".to_owned(),
            param: None,
        })],
    };

    let mut pooled = handlers.checkout(builtins, package, handlers::HandlerContext::default())?;
    let response = pooled
        .get_mut()?
        .respond(&video.key, &video.request, &outputs)
        .map_err(|err| anyhow::anyhow!("{err}"))?;
    Ok(Some(wire::operated::Reports::FormattedEvents(
        wire::FormattedEvents {
            session: Vec::new(),
            response: handlers::with_request_id(response.bytes, video.request_id.as_deref()),
            finished: true,
            failed,
            samples: Vec::new(),
        },
    )))
}

/// Refuses a launch that states no epoch or host, or a world whose inherited sockets disagree
/// with the role it states, by name rather than at the claim or the first collective.
fn check(launch: &EngineArgs) -> Result<()> {
    if launch.epoch == 0 {
        bail!("the launch file states epoch 0, which names no epoch for this process to serve");
    }
    if launch.host.is_empty() {
        bail!("the launch file states no host identity, which the storage claim is keyed by");
    }
    match &launch.world {
        Some(world) if world.peers == 0 => {
            bail!("the launch file states a world of several hosts with no peer main process")
        }
        Some(world) if launch.scheduler_node != world.inherited.is_some() => bail!(
            "the scheduler node's main process, and only it, inherits the world's reserved \
             sockets: this one is{} the scheduler node",
            if launch.scheduler_node { "" } else { " not" }
        ),
        None if !launch.scheduler_node => {
            bail!("a main process that holds every rank of its group holds its schedulers too")
        }
        _ => Ok(()),
    }
}

/// Opens the processor of `modules`, the modules this start's predecessor serves, in `chat`
/// ([`chat::ChatEngine::open_processor`]), and logs how long it took. A processor that does not
/// open here does not fail the start: a migrated request's response is formatted as it would be
/// without the opening, its processor asked for again then.
fn open_predecessor_processor(
    chat: &chat::ChatEngine,
    modules: &crate::package::processor::Modules,
) {
    let began = Instant::now();
    match chat.open_processor(modules) {
        Ok(()) => tracing::info!(
            ms = began.elapsed().as_secs_f64() * 1e3,
            "the processor of the modules the predecessor serves opened before the start ended"
        ),
        Err(error) => tracing::warn!(
            %error,
            "the processor of the modules the predecessor serves did not open before the start \
             ended"
        ),
    }
}

/// Runs the control thread over `requests`, the daemon's request connection after [`connect`],
/// which agreed on `agreed`, and `process`, its process interface, with the engine `start` builds
/// from `launch`, until the daemon shuts the engine down or closes both interfaces.
///
/// # Errors
///
/// When the control thread cannot start, or the epoch fails: the start, a scheduler, a device, a
/// stall or a lost peer. The started epoch is then given back as the failure left it, without
/// its orderly close ([`Failed`]).
pub fn serve(
    requests: Connection,
    window: NonZeroU32,
    agreed: proto::Version,
    process: Connection,
    launch: EngineArgs,
    start: Start,
) -> std::result::Result<(), Failed> {
    MainProcess::new(requests, window, agreed, process, launch)?.serve(start, Vec::new())
}

/// The control thread's state, touched on that thread only.
pub(crate) struct MainProcess {
    /// The control thread's inbox, and the sender every reader, job and callback is given.
    inbox: (Sender<Input>, Receiver<Input>),
    /// Completed background jobs applied on the control thread.
    completed: (Sender<Completed>, Receiver<Completed>),
    /// The write half of each daemon front's request connection, by front: the launching
    /// daemon's first, then each that attached; `None` once it closed.
    fronts: Vec<Option<Connection>>,
    /// The event window each front stated in its welcome, by front: a request it submits is sent
    /// no more events ahead of its consumption reports.
    windows: Vec<NonZeroU32>,
    /// The version of the engine interface this process speaks on every link: the one its
    /// request link agreed on, which every daemon it attaches to serves it in.
    agreed: proto::Version,
    /// The write half of the process interface, shared with the packages' outbound connection
    /// asks ([`egress::Relay`]); `None` once the daemon closed it.
    process: egress::ProcessLink,
    /// Generation id of the active process interface reader, incremented when a leader handover
    /// attaches a new process link so closing the superseded link does not clear `process`.
    process_link: u64,
    /// Outbound egress relay shared with every process-link command reader.
    egress_relay: Arc<egress::Relay>,
    launch: EngineArgs,
    lifecycle: Lifecycle,
    update: Update,
    /// The number of the daemon's update the generation update in flight (`update`) is for, which
    /// every report of it names (`proto::UPDATE_TAGS`); the last such update once none is in
    /// flight.
    updating: u64,
    /// The generation that executes; the one a trial keeps, once a switch took effect; and what a
    /// preparation made ready.
    generation: u64,
    /// The highest generation number the engine prepared or executes: a `Prepare` of a number not
    /// above it is refused, so no number names two generations on this engine.
    numbered: u64,
    kept: Option<u64>,
    prepared: Option<Prepared>,
    /// The next update's `Prepare`, which arrived while the commit in flight still released the
    /// generation its trial kept (`Update::Committing`): taken once that commit ended
    /// ([`MainProcess::end_commit`]).
    waiting_prepare: Option<proto::process::Prepare>,
    /// The graph options the executing generation's graphs are captured for, and those a trial
    /// of a generation of other options keeps, with the bounds they held the engine to.
    options: proto::config::GraphOptions,
    kept_options: Option<Shaped>,
    /// What the generation a trial keeps computes with, which its rollback keys the schedulers'
    /// blocks by again (`Engine::numerics` holds the executing generation's).
    kept_numerics: Option<Numerics>,
    /// The kernel sources of the generation switched to on trial, which the base takes once it
    /// commits ([`ops::set_sources`]).
    trial_sources: Option<Arc<ops::compute::Sources>>,
    /// The switch of the trial's buckets after its hottest group, which goes on while the
    /// generation is on trial ([`generation::Switching`]): the commit waits for it, and a
    /// rollback stops it.
    switching: Option<generation::Switching>,
    /// The started epoch; `None` while starting.
    engine: Option<Engine>,
    /// The admitted requests' streams, by the engine's identity of each request.
    streams: HashMap<RequestId, RequestStream>,
    /// Recently completed requests' event journals retained across a daemon `execve` handoff
    /// (and any rollback `execve`) so a `Takeover` arriving after the terminal event left the
    /// old front still replays every unconsumed token and the terminal event cleanly.
    finished: HashMap<RequestId, RequestStream>,
    /// Insertion order of `finished`, bounded so completed journals never grow without bound.
    finished_order: VecDeque<RequestId>,
    /// The engine's identity of each admitted request, by its stream's front and the identity
    /// that front gives it: each front numbers its own requests.
    named: HashMap<(usize, RequestId), RequestId>,
    /// The engine identity the next admitted request takes, and the identity the next choice
    /// that `HandleBytes` lowers names its probe spans by: one sequence, so no two collide.
    next_request: Arc<AtomicU64>,
    /// The requests the pause gate holds, in arrival order, each with its front and the media of
    /// its conditions.
    held: VecDeque<(usize, wire::Request, Vec<Arc<proto::MappedMedia>>)>,
    paused: bool,
    /// Whether requests carried from another epoch compute their state again
    /// (`Promote.recompute`).
    recompute: bool,
    /// Whether admission opened once and the serving path's warm-up ran.
    warmed: bool,
    /// A grow that arrived while the engine could not apply it (`lifecycle::grow`): during its
    /// start, while it is parked, or during a drain; applied once a promotion makes the engine
    /// serve.
    grow: bool,
    /// Predecessor epoch whose retirement triggers a `Message::Relist` on every scheduler so
    /// shared-region blocks published during the predecessor's drain become visible.
    relist_predecessor: Arc<std::sync::Mutex<Option<u64>>>,
    /// When the last promotion opened admission (`open_admission`), until the opening ended:
    /// the start of the admission pause `opened` states.
    promoted: Option<Instant>,
    /// What readying the start for its promotion took, while the start that parked is readied
    /// and not yet promoted ([`epoch::ready_promotion`]): its promotion resizes and admits alone.
    readied: Option<epoch::Opening>,
    operations: Sender<Job>,
    /// Persistent worker thread pool for high-frequency `HandleBytes` and `FormatEvents` RPCs,
    /// avoiding per-RPC OS thread creation and stack mmap/munmap overhead.
    work_pool: Sender<Job>,
    /// Dedicated persistent worker for observability `/metrics` and `/admin*` `HandleBytes` RPCs
    /// so scrapes never queue behind high-rate token-streaming `FormatEvents` traffic.
    admin_pool: Sender<Job>,
    /// The [`QUERY_POOL_THREADS`] workers that execute `/admin/query` statements, apart from the
    /// admin worker, so a long statement delays no scrape.
    query_pool: Sender<Job>,
    watchdog: Watchdog,
    /// The metrics' running sums since the start, and each scheduler's lifetime counts as its
    /// last statistics stated them (steps, batches, schedule calls).
    metrics: wire::Metrics,
    lifetime: Vec<[u64; 3]>,
    next_metrics: Instant,
    /// The step values this control thread last took from the engine's snapshot
    /// ([`MainProcess::retune`]).
    tuned: Option<Arc<Tuning>>,
    /// What the engine last announced it serves, which an attaching daemon is told.
    announced: Option<wire::EngineInfo>,
    /// Per-GPU bytes reported by `PrepareExperts`, shrunk from the KV tail before `StartExperts`.
    prepared_experts: BTreeMap<[u8; 16], u64>,
    /// Engine-hosted wasm protocol `Handler` pool (inference pool + isolated `/metrics`/`/admin`
    /// host), lazily instantiated over `hlse-builtins` and the deployment's module.
    handlers: Arc<HandlerPool>,
    /// The handlers waiting for what they asked the daemon (the rows of a `wire::Fetch`, the
    /// media of a `wire::FetchMedia`), by the id of the command whose response was their ask,
    /// each with the front the answer comes from: a `FetchResponse` or `MediaFetched` naming that
    /// id resumes the handler, and the front's close fails it.
    #[expect(
        clippy::type_complexity,
        reason = "each waiting handler's front and the channel its answer arrives on, by command id"
    )]
    fetches: Arc<std::sync::Mutex<HashMap<u64, (usize, Sender<Answer>)>>>,
    /// Engine-hosted wasm `Controller` runtime, lazily opened over
    /// `hlse-builtins` and the deployment's module when `TuneControllers` arrives.
    controller: Arc<std::sync::Mutex<Option<controllers::ControllerHost>>>,
    /// Engine-hosted wasm `Schedule::pick` replica router.
    router: Arc<std::sync::Mutex<router::Router>>,
    /// The program the last program swap replaced, prepared again beside serving and kept so
    /// that a swap back to it (an operator's undo, or the update's own restore) takes it at the
    /// next step with nothing to build, compile or instantiate. Dropped by any other change.
    kept_program: Option<Box<reports::ProgramReady>>,
    /// The changes of what the engine executes so far, program swaps and generations' starts:
    /// a program kept for a swap back is of the change it was kept at, and none after it.
    changes: u64,
    /// The checkpoint's tokenizer, chat template renderer, image processor and output parser for
    /// `HandleBytes` / `FormatEvents` chat requests, loaded as the process is made, before it
    /// serves any request ([`chat::ChatEngine::of`]).
    chat: Arc<chat::ChatEngine>,
    /// The predecessor's processor modules when its SDK ABI identity did not match this engine's
    /// (`PredecessorModules::Incompatible`): skipped during start precompilation, and used by
    /// `FormatEvents` to immediately switch legacy pre-fix continuation sessions onto this
    /// engine's own already-loaded processor.
    incompatible_predecessor: Option<crate::package::processor::Modules>,
    /// The Storage Server the engine's ranks map their storage from, which its shadow sandbox
    /// maps the serving weights from too.
    storage: Option<crate::memory::client::StorageLaunch>,
    /// The engine's colocated sanitizer, which verifies every generation update before the
    /// engine prepares it (`sanitizer`); `None` before the engine serves, and for an engine of
    /// ranks on a peer or media-only deployments. Hold/run/parked invariants are owned by
    /// [`hlse_core::updater::sanitizer::SanitizerMachine`] inside `Sanitizer`.
    sanitizer: Option<Arc<sanitizer::Sanitizer>>,
    /// What an epoch update's target could not compare with the epoch it succeeds, with the
    /// reason, which its `Parked` report states (`shadowed`); empty once its sandbox judged it,
    /// and for any other start.
    succession_uncompared: Vec<String>,
    /// Cached end-sorted span snapshots so multi-page `ReadSpans` queries do not re-read rings or
    /// chase newly appended spans on every page.
    span_pager: Arc<std::sync::Mutex<service::span::Pager>>,
    /// Background watcher polling the head Storage Server connection for unsolicited
    /// `Event::Reclaim` / `Event::LiftReclaim` messages.
    reclaim_watch: Option<operations::reclaim::ReclaimWatch>,
    /// Tracks active GPU reclaim pressure and temporary switch-time host regions attached while
    /// `host_tier = false`.
    switch_host: Arc<std::sync::Mutex<operations::reclaim::SwitchHostState>>,
    /// Why the control thread ends: a shutdown or the daemon gone (`Ok`), or a failure.
    ending: Option<Result<()>>,
    /// Whether the supervising daemon ended this process with `SIGTERM`: its requests then leave
    /// as lost ([`MainProcess::end`]), for the daemon to continue elsewhere.
    terminated: bool,
}

impl MainProcess {
    /// The control thread over `requests` and `process`, its readers and its operations thread
    /// started.
    fn new(
        requests: Connection,
        window: NonZeroU32,
        agreed: proto::Version,
        process: Connection,
        launch: EngineArgs,
    ) -> Result<Self> {
        let inbox = crossbeam_channel::unbounded();
        let completed = crossbeam_channel::unbounded();
        let front = requests
            .writer()
            .context("a write half of the request connection")?;
        let writer = process
            .writer()
            .context("a write half of the process interface")?;
        let writer: egress::ProcessLink = Arc::new(std::sync::Mutex::new(Some(writer)));
        let relay = Arc::new(egress::Relay::new(Arc::clone(&writer), agreed));
        egress::install(Arc::clone(&relay));
        daemon::read_requests(0, requests, inbox.0.clone())?;
        daemon::read_commands(0, process, inbox.0.clone(), Arc::clone(&relay))?;

        let (operations, jobs) = crossbeam_channel::unbounded::<Job>();
        let done = completed.0.clone();
        std::thread::Builder::new()
            .name("operations".to_owned())
            .spawn(move || {
                for job in jobs {
                    if done.send(job()).is_err() {
                        return;
                    }
                }
            })
            .context("starting the operations thread")?;

        let (work_pool, pool_jobs) = crossbeam_channel::unbounded::<Job>();
        for worker_idx in 0..WORK_POOL_THREADS {
            let rx = pool_jobs.clone();
            let done = completed.0.clone();
            std::thread::Builder::new()
                .name(format!("work-pool-{worker_idx}"))
                .spawn(move || {
                    for job in rx {
                        if done.send(job()).is_err() {
                            return;
                        }
                    }
                })
                .context("starting the engine work pool")?;
        }

        let (admin_pool, admin_jobs) = crossbeam_channel::unbounded::<Job>();
        {
            let done = completed.0.clone();
            std::thread::Builder::new()
                .name("admin-pool".to_owned())
                .spawn(move || {
                    for job in admin_jobs {
                        if done.send(job()).is_err() {
                            return;
                        }
                    }
                })
                .context("starting the engine admin pool")?;
        }

        let (query_pool, query_jobs) = crossbeam_channel::unbounded::<Job>();
        for worker_idx in 0..QUERY_POOL_THREADS {
            let rx = query_jobs.clone();
            let done = completed.0.clone();
            std::thread::Builder::new()
                .name(format!("query-pool-{worker_idx}"))
                .spawn(move || {
                    for job in rx {
                        if done.send(job()).is_err() {
                            return;
                        }
                    }
                })
                .context("starting the engine query pool")?;
        }

        let report_period = launch.engine_config.worker.report_period;
        let options = launch.engine_config.graph_options();

        // The chat engine is loaded before the control thread serves anything, so no request's
        // handling reads the tokenizer: the first response an epoch update's target formats is a
        // migrated request's, on the client's stream.
        let chat = Arc::new(chat::ChatEngine::of(&launch.engine_config));
        let incompatible_predecessor = match launch
            .predecessor
            .as_ref()
            .and_then(crate::package::processor::Modules::classify_predecessor)
        {
            Some(crate::package::processor::PredecessorModules::Incompatible(modules)) => {
                Some(modules)
            }
            Some(crate::package::processor::PredecessorModules::Compatible(_)) | None => None,
        };
        Ok(Self {
            inbox,
            completed,
            fronts: vec![Some(front)],
            windows: vec![window],
            agreed,
            process: writer,
            process_link: 0,
            egress_relay: relay,
            watchdog: Watchdog::new(launch.engine_config.worker.watchdog_timeout)?,
            launch,
            lifecycle: Lifecycle::Starting,
            update: Update::Steady,
            updating: 0,
            // A start installs the epoch's module set as its first generation, with nothing kept.
            generation: ranks::FIRST_GENERATION,
            numbered: ranks::FIRST_GENERATION,
            kept: None,
            prepared: None,
            waiting_prepare: None,
            options,
            kept_options: None,
            kept_numerics: None,
            trial_sources: None,
            switching: None,
            engine: None,
            streams: HashMap::new(),
            finished: HashMap::new(),
            finished_order: VecDeque::new(),
            named: HashMap::new(),
            next_request: Arc::new(AtomicU64::new(1)),
            held: VecDeque::new(),
            paused: false,
            recompute: false,
            warmed: false,
            grow: false,
            relist_predecessor: Arc::new(std::sync::Mutex::new(None)),
            promoted: None,
            readied: None,
            operations,
            work_pool,
            admin_pool,
            query_pool,
            metrics: wire::Metrics::default(),
            lifetime: Vec::new(),
            next_metrics: Instant::now() + report_period,
            tuned: None,
            announced: None,
            prepared_experts: BTreeMap::new(),
            handlers: Arc::new(HandlerPool::new()),
            fetches: Arc::default(),
            controller: Arc::new(std::sync::Mutex::new(None)),
            router: Arc::new(std::sync::Mutex::new(router::Router::default())),
            kept_program: None,
            changes: 0,
            chat,
            incompatible_predecessor,
            storage: None,
            sanitizer: None,
            succession_uncompared: Vec::new(),
            span_pager: Arc::new(std::sync::Mutex::new(service::span::Pager::new())),
            reclaim_watch: None,
            switch_host: Arc::new(std::sync::Mutex::new(
                operations::reclaim::SwitchHostState::default(),
            )),
            ending: None,
            terminated: false,
        })
    }

    /// `HandleBytes`: runs raw connection bytes from the daemon's shared-memory buffer through
    /// the engine-hosted wasm `Handler` (`hlse-builtins` + optional deployment module), lowers
    /// compute requests via `ChatEngine`, routes them through the deployment's wasm `Schedule`,
    /// and returns either an immediate wire reply or a [`wire::ComputeTask`] for `Leader::submit`.
    fn handle_bytes(&mut self, front: usize, req: wire::HandleBytes) {
        let handlers = Arc::clone(&self.handlers);
        let router_slot = Arc::clone(&self.router);
        let (builtins, package) = (self.options.builtins.clone(), self.options.package.clone());
        // The generation whose processor renders the request's prompt and parses its
        // completion to its end.
        let modules = crate::package::processor::Modules::of(&builtins, package.as_ref());
        let chat = Arc::clone(&self.chat);
        let limits = self.engine.as_ref().map(|e| e.limits.clone());
        let fallback_max_logprobs = self.options.max_logprobs;
        let engine_config = self.launch.engine_config.clone();
        let probes = Arc::clone(&self.next_request);
        let agreed = self.agreed;
        let arrived_at = registry::clock::now();
        // The trace id the daemon gave the request the bytes may complete: every stage of its
        // handling here names it, and so does every request it lowers to (0: none is recorded).
        let trace = req.trace;

        // An admin request, or a `/metrics` request whose rows a daemon of an interface before
        // `proto::METRICS` handed with it, runs on the admin worker.
        let is_observability = req.is_admin || !req.stats_json.is_empty();
        // A statement executes in the statements' pool, apart from the admin worker.
        let is_query = req.is_admin
            && handlers::request_target(&req.input).is_some_and(|path| path == "/admin/query");
        // The id the command's response names: the `HandleBytes`' own until its handler fetches,
        // then that of the `FetchResponse` that answered the handler's last fetch.
        let reply_to = Arc::new(AtomicU64::new(req.id));
        // A request's handler reads the store's tables from the daemon a message of rows at a
        // time, the ones its listener admits (the daemon refuses the others): each fetch reports
        // a `Fetch` as the response to the command `reply_to` names, waits on the handler's
        // thread for the `FetchResponse` that answers it, and makes that response the command
        // the handler's next response answers.
        #[expect(
            clippy::type_complexity,
            reason = "the callable `HandlerContext::fetch` holds"
        )]
        let fetch: Option<
            Arc<dyn Fn(&str, u32, &[String]) -> std::result::Result<Vec<u8>, String> + Send + Sync>,
        > = {
            let fetches = Arc::clone(&self.fetches);
            let control = self.completed.0.clone();
            let reply_to = Arc::clone(&reply_to);
            Some(Arc::new(
                move |table: &str, cursor: u32, names: &[String]| {
                    let asked = reply_to.load(Ordering::Acquire);
                    let (answer, answered) = crossbeam_channel::bounded(1);
                    // Registered before the fetch is sent, so a response that arrives at once finds
                    // it.
                    service::lock(&fetches).insert(asked, (front, answer));
                    let fetch = wire::Fetch {
                        cursor,
                        names: names.to_vec(),
                        table: table.to_owned(),
                    };
                    let sent = control.send(Completed::Operated {
                        front,
                        id: asked,
                        result: Box::new(Ok(Some(wire::operated::Reports::Fetch(fetch)))),
                    });
                    if sent.is_err() {
                        service::lock(&fetches).remove(&asked);
                        return Err("the engine's control thread ended".to_owned());
                    }
                    let response = match answered.recv() {
                        Ok(Answer::Rows(response)) => response,
                        Ok(Answer::Media(fetched, _)) => {
                            reply_to.store(fetched.id, Ordering::Release);
                            return Err("the daemon answered a fetch with media".to_owned());
                        }
                        Err(_) => {
                            return Err(
                                "the daemon's link closed before it answered the fetch".to_owned()
                            );
                        }
                    };
                    reply_to.store(response.id, Ordering::Release);
                    if response.error.is_empty() {
                        Ok(response.rows)
                    } else {
                        Err(response.error)
                    }
                },
            ))
        };
        // A video request's references named by URL are the leader daemon's to resolve: the
        // handler reports a `FetchMedia` as the response to the command `reply_to` names, waits
        // on its thread for the `MediaFetched` that answers it, with the media beside it, and
        // makes that answer the command its next response answers.
        let resolve_media = {
            let fetches = Arc::clone(&self.fetches);
            let control = self.completed.0.clone();
            let reply_to = Arc::clone(&reply_to);
            move |remote: video::Remote| -> std::result::Result<Vec<Vec<u8>>, video::Unresolved> {
                let failed = |message: String| {
                    video::Unresolved::Failed(hlse::handler::Failure {
                        status: 500,
                        code: "server_error".to_owned(),
                        message,
                        param: None,
                    })
                };
                if agreed.0 < proto::MEDIA_URLS {
                    return Err(video::Unresolved::Failed(hlse::handler::Failure {
                        status: 501,
                        code: "unsupported_action".to_owned(),
                        message: "this deployment's daemon resolves no media URL; send each \
                                  reference as a base64 `data:` URL"
                            .to_owned(),
                        param: None,
                    }));
                }
                let asked = reply_to.load(Ordering::Acquire);
                let (answer, answered) = crossbeam_channel::bounded(1);
                // Registered before the ask is sent, so an answer that arrives at once finds it.
                service::lock(&fetches).insert(asked, (front, answer));
                let fetch = wire::FetchMedia {
                    urls: remote.urls,
                    inline_bytes: remote.inline_bytes,
                };
                let sent = control.send(Completed::Operated {
                    front,
                    id: asked,
                    result: Box::new(Ok(Some(wire::operated::Reports::FetchMedia(fetch)))),
                });
                if sent.is_err() {
                    service::lock(&fetches).remove(&asked);
                    return Err(failed("the engine's control thread ended".to_owned()));
                }
                let (fetched, media) = match answered.recv() {
                    Ok(Answer::Media(fetched, media)) => (fetched, media),
                    Ok(Answer::Rows(response)) => {
                        reply_to.store(response.id, Ordering::Release);
                        return Err(failed("the daemon answered media with rows".to_owned()));
                    }
                    Err(_) => {
                        return Err(failed(
                            "the daemon's link closed before it resolved the media".to_owned(),
                        ));
                    }
                };
                reply_to.store(fetched.id, Ordering::Release);
                if !fetched.error.is_empty() {
                    return Err(video::Unresolved::Refused {
                        position: usize::try_from(fetched.refused).unwrap_or(usize::MAX),
                        message: fetched.error,
                    });
                }
                Ok(media.iter().map(|medium| medium.bytes().to_vec()).collect())
            }
        };
        let job_reply_to = Arc::clone(&reply_to);
        let job: Job = Box::new(move || {
            // The request is the pooled thread's while it handles it: a service its packages call
            // meanwhile (the media a processor reads) records its stages under the request's id.
            let _attached = service::span::attach(trace);
            let result = (|| -> Result<Option<wire::operated::Reports>> {
                let capabilities =
                    video::capabilities(req.capabilities, chat.media(), &modules, &engine_config);
                let context = handlers::HandlerContext {
                    models: req.models,
                    capabilities,
                    stats_json: req.stats_json,
                    events_json: Vec::new(),
                    fetch,
                    generation_config: chat.generation_config().to_vec(),
                };
                // One route policy bounds request bodies: the daemon states the general limit,
                // and a video submission takes the deployment's media allowance above it.
                let max_request_body = usize::try_from(req.max_request_body).unwrap_or(0);
                let policy = handlers::RequestPolicy {
                    is_admin: req.is_admin,
                    api_key: req.api_key,
                    max_request_body,
                    max_video_body: proto::config::video_body_bytes(
                        max_request_body,
                        &engine_config.media,
                    ),
                    max_request_head: usize::try_from(req.max_request_head).unwrap_or(0),
                    max_request_id: usize::try_from(req.max_request_id).unwrap_or(usize::MAX),
                    request_id_headers: req.request_id_headers,
                };
                let mut pooled_host: Option<PooledHandler<'_>> = None;
                let parsing = service::span::now();
                let accepted = if is_observability && !is_query {
                    handlers.with_admin(&builtins, package.as_ref(), context, |host| {
                        host.accept_with(&req.input, &policy)
                    })?
                } else {
                    let mut pooled = if is_query {
                        handlers.checkout_query(&builtins, package.as_ref(), context)?
                    } else {
                        handlers.checkout(&builtins, package.as_ref(), context)?
                    };
                    match pooled.get_mut()?.accept_with(&req.input, &policy) {
                        Ok(frame) => {
                            pooled_host = Some(pooled);
                            frame
                        }
                        Err(err) => {
                            if matches!(err, registry::Error::Fault(_) | registry::Error::Ended(_))
                            {
                                pooled.discard();
                            }
                            return Err(anyhow::anyhow!("{err}"));
                        }
                    }
                };
                // The handler framed and parsed a request: bytes that complete none parse nothing.
                if trace != 0 && !matches!(accepted, handlers::AcceptedFrame::NeedMore) {
                    service::span::interval(
                        service::span::Stage::Parse,
                        trace,
                        parsing,
                        service::span::now(),
                    );
                }
                let handled = match accepted {
                    handlers::AcceptedFrame::NeedMore => wire::HandledBytes {
                        need_more: true,
                        need_bytes: u64::try_from(handlers::low_water_mark(&req.input))
                            .unwrap_or(u64::MAX),
                        consumed: 0,
                        response: Vec::new(),
                        close_after: false,
                        compute: None,
                        subscription: None,
                        job: None,
                    },
                    handlers::AcceptedFrame::Reply { consumed, bytes } => wire::HandledBytes {
                        need_more: false,
                        need_bytes: 0,
                        consumed: u64::try_from(consumed).unwrap_or(u64::MAX),
                        response: bytes,
                        close_after: false,
                        compute: None,
                        subscription: None,
                        job: None,
                    },
                    handlers::AcceptedFrame::Close { consumed, bytes } => wire::HandledBytes {
                        need_more: false,
                        need_bytes: 0,
                        consumed: u64::try_from(consumed).unwrap_or(u64::MAX),
                        response: bytes,
                        close_after: true,
                        compute: None,
                        subscription: None,
                        job: None,
                    },
                    handlers::AcceptedFrame::Compute {
                        consumed,
                        key,
                        request,
                        request_id,
                    } => {
                        let mut pooled = match pooled_host.take() {
                            Some(pooled) => pooled,
                            None => handlers.checkout(
                                &builtins,
                                package.as_ref(),
                                handlers::HandlerContext::default(),
                            )?,
                        };
                        let host = pooled.get_mut()?;
                        let respond_failed =
                            |host: &mut handlers::HandlerHost,
                             key: &str,
                             request: &hlse::request::Request,
                             failure: hlse::handler::Failure|
                             -> Result<wire::HandledBytes> {
                                // A request answered elsewhere (`Request::reply_to`) that is refused
                                // before computing is answered once, on its own connection, with no
                                // head: its head would accept it.
                                let response =
                                    if request.is_streamed() && request.replies_to().is_none() {
                                        let head = host
                                            .respond(key, request, &[])
                                            .map_err(|err| anyhow::anyhow!("{err}"))?;
                                        // The failure continues from what the head's call kept.
                                        let mut request = request.clone();
                                        request.keep(head.state);
                                        let mut wire = head.bytes;
                                        let body = host
                                            .respond(
                                                key,
                                                &request,
                                                &[hlse::handler::Output::Failed(failure)],
                                            )
                                            .map_err(|err| anyhow::anyhow!("{err}"))?
                                            .bytes;
                                        wire.extend_from_slice(&body);
                                        wire
                                    } else {
                                        host.respond(
                                            key,
                                            request,
                                            &[hlse::handler::Output::Failed(failure)],
                                        )
                                        .map_err(|err| anyhow::anyhow!("{err}"))?
                                        .bytes
                                    };
                                Ok(wire::HandledBytes {
                                    need_more: false,
                                    need_bytes: 0,
                                    consumed: u64::try_from(consumed).unwrap_or(u64::MAX),
                                    response: handlers::with_request_id(
                                        response,
                                        request_id.as_deref(),
                                    ),
                                    close_after: false,
                                    compute: None,
                                    subscription: None,
                                    job: None,
                                })
                            };
                        // An operation on a background request's record is the leader
                        // daemon's to serve: it holds the records.
                        if let Some(asked) = job_operation(&request) {
                            if agreed.0 < proto::JOBS {
                                let failure = hlse::handler::Failure {
                                    status: 501,
                                    code: "unsupported_action".to_owned(),
                                    message: "this deployment's daemon keeps no background \
                                              requests"
                                        .to_owned(),
                                    param: None,
                                };
                                return Ok(Some(wire::operated::Reports::HandledBytes(
                                    respond_failed(host, &key, &request, failure)?,
                                )));
                            }
                            let session = handlers::Subscription {
                                key,
                                request: request.accepted(),
                                request_id: request_id.clone(),
                            };
                            let session = service::msgpack::encode(&session)
                                .map_err(|err| anyhow::anyhow!("encoding a job session: {err}"))?;
                            return Ok(Some(wire::operated::Reports::HandledBytes(
                                wire::HandledBytes {
                                    need_more: false,
                                    need_bytes: 0,
                                    consumed: u64::try_from(consumed).unwrap_or(u64::MAX),
                                    response: Vec::new(),
                                    close_after: false,
                                    compute: None,
                                    subscription: None,
                                    job: Some(wire::JobRequest {
                                        session,
                                        kind: Some(asked),
                                    }),
                                },
                            )));
                        }
                        // A video request lowers through its model's processor into one media
                        // request: a background one becomes a job of the leader daemon, which
                        // keeps its record; a synchronous one is computed as any request.
                        if let Some(hlse::request::Action::Video { content_type, body }) =
                            request.action()
                        {
                            if agreed.0 < proto::MEDIA_REQUESTS
                                || (request.is_background() && agreed.0 < proto::JOBS)
                            {
                                let failure = hlse::handler::Failure {
                                    status: 501,
                                    code: "unsupported_action".to_owned(),
                                    message: "this deployment's daemon submits no media request"
                                        .to_owned(),
                                    param: None,
                                };
                                return Ok(Some(wire::operated::Reports::HandledBytes(
                                    respond_failed(host, &key, &request, failure)?,
                                )));
                            }
                            let (processors, max_model_len) = chat.media();
                            let lowered = video::served(&engine_config, max_model_len)
                                .map_err(|message| hlse::handler::Failure {
                                    status: 500,
                                    code: "server_error".to_owned(),
                                    message,
                                    param: None,
                                })
                                .and_then(|served| {
                                    // A request that states no seed draws one: the arrival
                                    // instant, apart from any other request's by its count.
                                    let parse =
                                        service::span::request(service::span::Stage::Parse, trace);
                                    let parsed = video::parse(
                                        content_type,
                                        body,
                                        || {
                                            arrived_at.rotate_left(17)
                                                ^ probes.fetch_add(1, Ordering::Relaxed)
                                        },
                                        &engine_config.media,
                                        resolve_media,
                                    )?;
                                    drop(parse);
                                    // The processor lowers the video's conditions: each medium
                                    // it reads and each image it resizes is a stage of the
                                    // request (`fetch`, `preprocess`; `crate::package::media`).
                                    video::lower(processors, &modules, parsed, &served, None)
                                });
                            let mut lowered = match lowered {
                                Ok(lowered) => lowered,
                                Err(failure) => {
                                    return Ok(Some(wire::operated::Reports::HandledBytes(
                                        respond_failed(host, &key, &request, failure)?,
                                    )));
                                }
                            };
                            lowered.request.trace = trace;
                            // The deployment's routing program places token requests by their
                            // prompts' cached prefixes; a media request names no slot, and the
                            // leader's route of it (`Route`) takes the scheduler of the fewest
                            // running requests.
                            let (prefill_slot, decode_slot) = (None, None);
                            let background = request.is_background();
                            let media = &lowered.request.media;
                            let record = wire::JobRecord {
                                model: lowered.model.clone().unwrap_or_default(),
                                seconds: format!(
                                    "{}",
                                    f64::from(media.frames) / f64::from(media.fps.max(1))
                                ),
                                num_frames: media.frames,
                                fps: media.fps,
                                size: format!("{}x{}", media.width, media.height),
                                total_steps: lowered.request.total_steps(),
                                ..wire::JobRecord::default()
                            };
                            // A video request answers where its handler named, as a token
                            // request does (`Request::reply_to`).
                            let reply_to = request.replies_to().map(|reply_to| wire::ReplyTo {
                                address: reply_to.address.clone(),
                                preamble: reply_to.preamble.clone(),
                            });
                            let subscription = handlers::Subscription {
                                key,
                                request: request.accepted(),
                                request_id: request_id.clone(),
                            };
                            // A job's records are the daemon's; a synchronous request's response
                            // states its record's facts, which its session carries.
                            let session = if background {
                                service::msgpack::encode(&subscription)
                            } else {
                                service::msgpack::encode(&handlers::VideoSession {
                                    video: subscription,
                                    model: record.model.clone(),
                                    seconds: record.seconds.clone(),
                                    num_frames: record.num_frames,
                                    fps: record.fps,
                                    size: record.size.clone(),
                                    total_steps: record.total_steps,
                                })
                            }
                            .map_err(|err| anyhow::anyhow!("encoding a video session: {err}"))?;
                            let task = wire::ComputeTask {
                                request: proto::request::Request::from(lowered.request)
                                    .encode_wire(),
                                session: session.clone(),
                                streamed: false,
                                return_logprobs: false,
                                prefill_slot,
                                decode_slot,
                                choices: Vec::new(),
                                reply_to,
                                conditions: lowered.conditions,
                            };
                            let handled = if background {
                                wire::HandledBytes {
                                    need_more: false,
                                    need_bytes: 0,
                                    consumed: u64::try_from(consumed).unwrap_or(u64::MAX),
                                    response: Vec::new(),
                                    close_after: false,
                                    compute: None,
                                    subscription: None,
                                    job: Some(wire::JobRequest {
                                        session,
                                        kind: Some(wire::job_request::Kind::Create(
                                            wire::JobCreate {
                                                task: Some(task),
                                                record: Some(record),
                                            },
                                        )),
                                    }),
                                }
                            } else {
                                wire::HandledBytes {
                                    need_more: false,
                                    need_bytes: 0,
                                    consumed: u64::try_from(consumed).unwrap_or(u64::MAX),
                                    response: Vec::new(),
                                    close_after: false,
                                    compute: Some(task),
                                    subscription: None,
                                    job: None,
                                }
                            };
                            return Ok(Some(wire::operated::Reports::HandledBytes(handled)));
                        }
                        // A chat request renders its messages into one choice and a
                        // completion tokenizes its prompts into one choice per prompt and
                        // sample; every choice lowers into a generation request of its own,
                        // which the rest of this path routes, submits and formats alike. The
                        // daemon's engine client names each request as it submits it.
                        // A generation renders a conversation or tokenizes a text into each
                        // prompt's tokens, and computes each prompt once per sample; every
                        // choice lowers into a generation request of its own, which the rest of
                        // this path routes, submits and formats alike. The daemon's engine
                        // client names each request as it submits it.
                        let lowered = match request.action() {
                            Some(hlse::request::Action::Generate(generate)) => chat.lower(
                                &modules,
                                generate,
                                RequestId(0),
                                trace,
                                limits.as_ref(),
                                fallback_max_logprobs,
                            ),
                            _ => Err(hlse::handler::Failure {
                                status: 501,
                                code: "unsupported_action".to_owned(),
                                message: "action is not supported on this engine".to_owned(),
                                param: None,
                            }),
                        };
                        let mut choices = match lowered {
                            Ok(choices) => choices.into_iter(),
                            Err(failure) => {
                                return Ok(Some(wire::operated::Reports::HandledBytes(
                                    respond_failed(host, &key, &request, failure)?,
                                )));
                            }
                        };

                        let streamed = request.is_streamed();
                        let reply_to = request.replies_to().map(|reply_to| wire::ReplyTo {
                            address: reply_to.address.clone(),
                            preamble: reply_to.preamble.clone(),
                        });
                        // Strip the prompts immediately after lowering so neither the initial
                        // SSE head nor subsequent `FormatEvents` IPC calls copy or serialize
                        // large prompts through msgpack or wasm linear memory.
                        let mut request = request.accepted();
                        let initial = if streamed {
                            let head = host
                                .respond(&key, &request, &[])
                                .map_err(|err| anyhow::anyhow!("{err}"))?;
                            // Every choice's session holds what the head's call kept for the
                            // request's next call.
                            request.keep(head.state);
                            handlers::with_request_id(head.bytes, request_id.as_deref())
                        } else {
                            Vec::new()
                        };

                        // Each choice is routed across the serving replicas by the deployment's
                        // wasm `Schedule`, and its probe spans name a request of its own.
                        let slots: Vec<router::Slot> =
                            req.slots.iter().map(router::Slot::from).collect();
                        let mut return_logprobs = false;
                        let mut prepare = |lowered: chat::LoweredChatRequest| {
                            // The route the lowering proposes is asked once: a request it leaves
                            // unrouted waits at the leader, which counts its wait under the
                            // waiter number it gives it.
                            let route = service::lock(&router_slot).route(
                                &engine_config,
                                (&builtins, package.as_ref()),
                                &lowered.generation,
                                &slots,
                                None,
                            );
                            let (prefill_slot, decode_slot) = match route {
                                Some((prefill, decode)) => {
                                    (u32::try_from(prefill).ok(), u32::try_from(decode).ok())
                                }
                                None => (None, None),
                            };
                            return_logprobs |= lowered.return_logprobs;
                            let session = chat::ChatFormatSession::new(
                                key.clone(),
                                request.clone(),
                                &lowered,
                                probes.fetch_add(1, Ordering::Relaxed),
                                arrived_at,
                            );
                            let wire_request =
                                proto::request::Request::Generation(Box::new(lowered.generation))
                                    .encode_wire();
                            let task = wire::ComputeChoice {
                                request: wire_request,
                                prefill_slot,
                                decode_slot,
                            };
                            (session, task)
                        };
                        let first = choices
                            .next()
                            .map(&mut prepare)
                            .ok_or_else(|| anyhow::anyhow!("a request lowered into no choice"))?;
                        let (others, tasks): (Vec<_>, Vec<_>) = choices.map(prepare).unzip();

                        let (first, first_task) = first;
                        let mut session = chat::ChatFormatSession::response(first, others);
                        session.request_id = request_id.clone();
                        let encoded_session = service::msgpack::encode(&session)
                            .map_err(|err| anyhow::anyhow!("encoding chat session: {err}"))?;
                        wire::HandledBytes {
                            need_more: false,
                            need_bytes: 0,
                            consumed: u64::try_from(consumed).unwrap_or(u64::MAX),
                            response: initial,
                            close_after: false,
                            compute: Some(wire::ComputeTask {
                                request: first_task.request,
                                session: encoded_session,
                                streamed,
                                return_logprobs,
                                prefill_slot: first_task.prefill_slot,
                                decode_slot: first_task.decode_slot,
                                choices: tasks,
                                reply_to,
                                conditions: Vec::new(),
                            }),
                            subscription: None,
                            job: None,
                        }
                    }
                    handlers::AcceptedFrame::Subscribe {
                        consumed,
                        key,
                        request,
                        request_id,
                    } => subscribed(consumed, key, request, request_id)?,
                };
                Ok(Some(wire::operated::Reports::HandledBytes(handled)))
            })();
            Completed::Operated {
                front,
                id: job_reply_to.load(Ordering::Acquire),
                result: Box::new(result),
            }
        });
        if is_query {
            if self.query_pool.send(job).is_err() {
                let reason = "the engine query pool ended".to_owned();
                self.fail(
                    reason.clone(),
                    lifecycle::fault(proto::process::FaultKind::Work, reason, None),
                );
            }
        } else if is_observability {
            if self.admin_pool.send(job).is_err() {
                let reason = "the engine admin pool ended".to_owned();
                self.fail(
                    reason.clone(),
                    lifecycle::fault(proto::process::FaultKind::Work, reason, None),
                );
            }
        } else {
            self.work_pooled(job);
        }
    }

    /// `FetchResponse`: resumes the handler that waits for the rows it fetched.
    fn fetch_response(&mut self, front: usize, response: wire::FetchResponse) {
        let (id, correlation_id) = (response.id, response.correlation_id);
        self.answer(front, id, correlation_id, Answer::Rows(response));
    }

    /// `MediaFetched`: resumes the handler that waits for the media its request names by URL,
    /// `media` the media that came with the answer, in the order the handler named them.
    fn media_fetched(
        &mut self,
        front: usize,
        fetched: wire::MediaFetched,
        media: Vec<Arc<proto::MappedMedia>>,
    ) {
        let (id, correlation_id) = (fetched.id, fetched.correlation_id);
        self.answer(front, id, correlation_id, Answer::Media(fetched, media));
    }

    /// Hands `answer` (command `id`) to the handler that waits for the answer to the ask it
    /// reported as the response to command `correlation_id`.
    fn answer(&mut self, front: usize, id: u64, correlation_id: u64, answer: Answer) {
        let waiting = service::lock(&self.fetches).remove(&correlation_id);
        match waiting {
            Some((_, waiter)) => {
                let _ = waiter.send(answer);
            }
            None => tracing::warn!(
                front,
                id,
                correlation_id,
                "an answer to an ask that no handler waits for"
            ),
        }
    }

    /// `FormatEvents`: applies timestamped scheduler events to an opaque [`chat::ChatFormatSession`],
    /// runs `Handler::respond` probes synchronously, and formats outbound wire bytes through the
    /// engine-hosted wasm `HandlerHost`.
    fn format_events(&mut self, front: usize, req: wire::FormatEvents) {
        let handlers = Arc::clone(&self.handlers);
        let (builtins, package) = (self.options.builtins.clone(), self.options.package.clone());
        let fallback_modules = crate::package::processor::Modules::of(&builtins, package.as_ref());
        let incompatible_predecessor = self.incompatible_predecessor.clone();
        let chat = Arc::clone(&self.chat);

        self.work_pooled(Box::new(move || {
            let result = (|| -> Result<Option<wire::operated::Reports>> {
                // A synchronous video request's events are its job's: the handler responds to
                // its record and its video once they ended.
                if let Ok(video) = service::msgpack::decode::<handlers::VideoSession>(&req.session)
                {
                    return format_video(
                        &handlers,
                        (&builtins, package.as_ref()),
                        video,
                        req.events.clone(),
                    );
                }
                let mut session: chat::ChatFormatSession =
                    service::msgpack::decode(&req.session)
                        .map_err(|err| anyhow::anyhow!("decoding chat session: {err}"))?;
                session.bind_modules(&fallback_modules, incompatible_predecessor.as_ref());
                let mut decoded = Vec::with_capacity(req.events.len());
                for timed in req.events {
                    if let Some(ev) = timed.event {
                        let (_, event) = proto::request::Event::from_wire(ev, None)
                            .map_err(|err| anyhow::anyhow!("decoding scheduler event: {err}"))?;
                        decoded.push((timed.choice, timed.at_ns, event));
                    }
                }
                let respond_fn =
                    |key: &str,
                     request: &hlse::request::Request,
                     outputs: &[hlse::handler::Output]|
                     -> std::result::Result<hlse::handler::Response, String> {
                        // Check out a pooled `HandlerHost` so concurrent `FormatEvents` RPCs format
                        // tokens in parallel and never contend with `/metrics` scrapes.
                        let mut pooled = handlers
                            .checkout(
                                &builtins,
                                package.as_ref(),
                                handlers::HandlerContext::default(),
                            )
                            .map_err(|err| err.to_string())?;
                        match pooled
                            .get_mut()
                            .map_err(|err| err.to_string())?
                            .respond_without_probe(key, request, outputs)
                        {
                            Ok(resp) => Ok(resp),
                            Err(err) => {
                                if matches!(
                                    err,
                                    registry::Error::Fault(_) | registry::Error::Ended(_)
                                ) {
                                    pooled.discard();
                                }
                                Err(err.to_string())
                            }
                        }
                    };
                let formatted = chat
                    .format_events(&mut session, Some(&fallback_modules), respond_fn, decoded)
                    .map_err(|err| anyhow::anyhow!("{err}"))?;
                let encoded_session = service::msgpack::encode(&session)
                    .map_err(|err| anyhow::anyhow!("encoding chat session: {err}"))?;
                // A response that was not streamed writes its head now.
                let response =
                    handlers::with_request_id(formatted.response, session.request_id.as_deref());
                Ok(Some(wire::operated::Reports::FormattedEvents(
                    wire::FormattedEvents {
                        session: encoded_session,
                        response,
                        finished: formatted.finished,
                        failed: formatted.failed,
                        samples: formatted.samples,
                    },
                )))
            })();
            Completed::Operated {
                front,
                id: req.id,
                result: Box::new(result),
            }
        }));
    }

    /// `Route`: the leader's routing decision of a request whose route named no serving
    /// scheduler, lent to the deployment's `Schedule::pick` over the slots the leader states, as
    /// `HandleBytes` lends it for a request it lowers.
    fn route(&mut self, front: usize, req: wire::Route) {
        let router = Arc::clone(&self.router);
        let (builtins, package) = (self.options.builtins.clone(), self.options.package.clone());
        let engine_config = self.launch.engine_config.clone();

        self.work_pooled(Box::new(move || {
            let result = (|| -> Result<Option<wire::operated::Reports>> {
                let decoded = proto::request::Request::decode_wire(&req.request)
                    .map_err(|err| anyhow::anyhow!("the routed request: {err}"))?;
                let slots: Vec<router::Slot> = req.slots.iter().map(router::Slot::from).collect();
                // The routing program places a token request by its prompt's cached prefix; a
                // media request reads no cached block, so it goes to the scheduler of the
                // fewest running requests, the first of them on a tie.
                let routed = match &decoded {
                    proto::request::Request::Generation(request) => service::lock(&router).route(
                        &engine_config,
                        (&builtins, package.as_ref()),
                        request,
                        &slots,
                        Some(req.waiter),
                    ),
                    proto::request::Request::Media(_) => slots
                        .iter()
                        .enumerate()
                        .min_by_key(|(_, slot)| slot.running)
                        .map(|(index, _)| (index, index)),
                };
                let index = |slot: usize| u32::try_from(slot).ok();
                Ok(Some(wire::operated::Reports::Routed(wire::Routed {
                    prefill_slot: routed.and_then(|(prefill, _)| index(prefill)),
                    decode_slot: routed.and_then(|(_, decode)| index(decode)),
                })))
            })();
            Completed::Operated {
                front,
                id: req.id,
                result: Box::new(result),
            }
        }));
    }

    /// `FormatJob`: responds to an operation on the leader daemon's job records through the
    /// engine-hosted wasm `Handler` that accepted it, called once with the records and the media
    /// the daemon read, or with the daemon's refusal. The response finishes the request; the
    /// daemon writes the media's bytes after it.
    fn format_job(&mut self, front: usize, req: wire::FormatJob) {
        let handlers = Arc::clone(&self.handlers);
        let (builtins, package) = (self.options.builtins.clone(), self.options.package.clone());

        self.work_pooled(Box::new(move || {
            let id = req.id;
            let result = (|| -> Result<Option<wire::operated::Reports>> {
                let handlers::Subscription {
                    key,
                    request,
                    request_id,
                } = service::msgpack::decode(&req.session)
                    .map_err(|err| anyhow::anyhow!("decoding a job session: {err}"))?;
                let failed = req.failure.is_some();
                let outputs = job_outputs(req);
                let mut pooled = handlers.checkout(
                    &builtins,
                    package.as_ref(),
                    handlers::HandlerContext::default(),
                )?;
                let response = pooled
                    .get_mut()?
                    .respond(&key, &request, &outputs)
                    .map_err(|err| anyhow::anyhow!("{err}"))?;
                Ok(Some(wire::operated::Reports::FormattedEvents(
                    wire::FormattedEvents {
                        session: Vec::new(),
                        response: handlers::with_request_id(response.bytes, request_id.as_deref()),
                        finished: true,
                        failed,
                        samples: Vec::new(),
                    },
                )))
            })();
            Completed::Operated {
                front,
                id,
                result: Box::new(result),
            }
        }));
    }

    /// `Notify`: responds to one batch of a subscription's events through the engine-hosted
    /// wasm `Handler` that accepted it, which reads the batch through the `Metrics`
    /// (`hlse::base::observation_events`), on the admin pool as the request's acceptance ran.
    /// The response's bytes are the batch's message (none when its rows are none), and it
    /// finishes the subscription when the handler ends the stream.
    fn notify(&mut self, front: usize, req: wire::Notify) {
        let handlers = Arc::clone(&self.handlers);
        let (builtins, package) = (self.options.builtins.clone(), self.options.package.clone());
        let chat = Arc::clone(&self.chat);

        let job: Job = Box::new(move || {
            let result = (|| -> Result<Option<wire::operated::Reports>> {
                let handlers::Subscription {
                    key,
                    mut request,
                    request_id,
                } = service::msgpack::decode(&req.session)
                    .map_err(|err| anyhow::anyhow!("decoding a subscription: {err}"))?;
                let context = handlers::HandlerContext {
                    events_json: req.events_json,
                    generation_config: chat.generation_config().to_vec(),
                    ..handlers::HandlerContext::default()
                };
                let response =
                    handlers.with_admin(&builtins, package.as_ref(), context, |host| {
                        host.respond(&key, &request, &[])
                    })?;

                // What the response kept is the handler's at the batch after it.
                request.keep(response.state);
                let session = service::msgpack::encode(&handlers::Subscription {
                    key,
                    request,
                    request_id,
                })
                .map_err(|err| anyhow::anyhow!("encoding a subscription: {err}"))?;
                Ok(Some(wire::operated::Reports::FormattedEvents(
                    wire::FormattedEvents {
                        session,
                        response: response.bytes,
                        finished: response.finished,
                        failed: false,
                        samples: Vec::new(),
                    },
                )))
            })();
            Completed::Operated {
                front,
                id: req.id,
                result: Box::new(result),
            }
        });
        if self.admin_pool.send(job).is_err() {
            let reason = "the engine admin pool ended".to_owned();
            self.fail(
                reason.clone(),
                lifecycle::fault(proto::process::FaultKind::Work, reason, None),
            );
        }
    }

    fn link_closed(&self) -> crate::worker::completion::Waker {
        let inbox = self.inbox.0.clone();
        Arc::new(move || {
            let reason = "a peer link of this epoch closed".to_owned();
            let _ = inbox.send(Input::LinkClosed(reason));
        })
    }

    /// Starts `start` on its thread, serves `filed` (commands the claim read first), and then
    /// serves what arrives until the control thread ends.
    ///
    /// A launch whose predecessor names the modules it serves
    /// ([`crate::package::processor::Modules::served_by`]) has their processor opened beside the
    /// start, which ends once it is open: the requests that predecessor drains to this engine
    /// name it, and the first response formatted for each of them, which their migration waits
    /// for, then loads nothing.
    fn serve(
        mut self,
        start: Start,
        filed: Vec<proto::process::Command>,
    ) -> std::result::Result<(), Failed> {
        let inbox = self.completed.0.clone();
        let launch = self.launch.clone();
        let chat = Arc::clone(&self.chat);
        let predecessor = match launch
            .predecessor
            .as_ref()
            .and_then(crate::package::processor::Modules::classify_predecessor)
        {
            Some(crate::package::processor::PredecessorModules::Compatible(modules)) => {
                Some(modules)
            }
            Some(crate::package::processor::PredecessorModules::Incompatible(_)) => {
                let predecessor_abi = launch
                    .predecessor
                    .as_ref()
                    .map_or("", |p| p.abi_identity.as_str());
                tracing::info!(
                    predecessor_abi,
                    target_abi = hlse::abi::IDENTITY,
                    "skipping predecessor processor pre-open across SDK ABI boundary; migrated \
                     continuation sessions will format with this engine's processor"
                );
                None
            }
            None => None,
        };
        std::thread::Builder::new()
            .name("start".to_owned())
            .spawn(move || {
                let started = std::thread::scope(|scope| {
                    if let Some(modules) = &predecessor {
                        scope.spawn(|| open_predecessor_processor(&chat, modules));
                    }
                    start(&launch)
                });
                let _ = inbox.send(Completed::Started(Box::new(started)));
            })
            .context("starting the rank start's thread")?;
        for command in filed {
            self.command(command);
        }

        loop {
            self.retune();
            if let Some(ending) = self.ending.take() {
                return self.end(ending);
            }

            // The wait ends at the watchdog's deadline while a job is in flight, at the periodic
            // Sleep until the earliest stall deadline or the metrics second.
            let deadline = self
                .watchdog
                .deadline(&self.in_flight())
                .unwrap_or(self.next_metrics)
                .min(self.next_metrics);
            let inbox = self.inbox.1.clone();
            let completed = self.completed.1.clone();
            let outputs = self.outputs();
            let mut select = Select::new();
            select.recv(&inbox);
            select.recv(&completed);
            for output in &outputs {
                select.recv(output);
            }
            if let Ok(ready) = select.select_deadline(deadline) {
                match ready.index() {
                    0 => {
                        // The control thread holds a sender of its own inbox: it never closes.
                        if let Ok(input) = ready.recv(&inbox) {
                            self.input(input);
                        }
                    }
                    1 => {
                        if let Ok(completed) = ready.recv(&completed) {
                            self.apply_completed(completed);
                        }
                    }
                    index => {
                        let scheduler = index - 2;
                        match ready.recv(&outputs[scheduler]) {
                            Ok(output) => self.output(scheduler, output),
                            Err(_) => self.fail(
                                format!("scheduler {scheduler} stopped"),
                                lifecycle::fault(
                                    proto::process::FaultKind::Scheduler,
                                    "its thread ended".to_owned(),
                                    None,
                                ),
                            ),
                        }
                    }
                }
            }
            self.watch(Instant::now());
        }
    }

    /// Applies the typed outcome of a finished background job on the control thread.
    fn apply_completed(&mut self, completed: Completed) {
        match completed {
            Completed::Started(started) => self.started(*started),
            Completed::Sanitized(sanitized) => self.sanitized(sanitized),
            Completed::Suspended(Ok(())) => self.park(),
            Completed::Suspended(Err(error)) => {
                let reason = format!("suspending the graph storage: {error}");
                self.fail(
                    reason.clone(),
                    lifecycle::fault(proto::process::FaultKind::Start, reason, None),
                );
            }
            Completed::Readied(readied) => self.readied(readied),
            Completed::Opened(opened) => self.opened(opened),
            Completed::LoadModules {
                generation,
                job,
                reply,
            } => self.load_modules(generation, job, reply),
            Completed::Prepared {
                generation,
                update,
                result,
            } => self.prepared(generation, update, *result),
            Completed::Switched {
                generation,
                shaped,
                numerics,
                result,
            } => self.switched(generation, (shaped.map(|shaped| *shaped), numerics), result),
            Completed::SwitchingFailed { generation, reason } => {
                self.switching_failed(generation, reason);
            }
            Completed::Committed { generation, result } => self.committed(generation, result),
            Completed::RolledBack {
                kept,
                update,
                reason,
                result,
            } => self.rolled_back(kept, update, reason, result),
            Completed::Draining { epoch, replies } => self.draining(epoch, replies),
            Completed::DrainRepliesDone { epoch } => {
                self.outputs_sent();
                self.serial(Box::new(move || Completed::Drained { epoch }));
            }
            Completed::Drained { epoch } => self.drained(epoch),
            Completed::Shrunk {
                region,
                units,
                released,
            } => match released {
                // One report per host whose quotas the release freed memory in: the daemon has
                // the target engines with ranks there grow into it.
                Ok((devices, bytes)) => {
                    let launch = &self.launch;
                    let hosts =
                        epoch::by_host(&launch.engine_config.parallel, &launch.host, devices);
                    for (host, devices) in hosts {
                        let shrunk = proto::process::Shrunk {
                            devices,
                            bytes,
                            host,
                        };
                        self.report(lifecycle::report(proto::process::report::Kind::Shrunk(
                            shrunk,
                        )));
                    }
                }
                Err(error) => {
                    let reason = format!("releasing region {region} past unit {units}: {error:#}");
                    self.fail(
                        reason.clone(),
                        lifecycle::fault(proto::process::FaultKind::Release, reason, None),
                    );
                }
            },
            Completed::Attached {
                address,
                result,
                process,
            } => self.attached(&address, result, process),
            Completed::Operated { front, id, result } => {
                if let Ok(Some(wire::operated::Reports::ExpertAllocations(ref allocs))) = *result {
                    let mut devices: BTreeMap<[u8; 16], u64> = BTreeMap::new();
                    for rank in &allocs.ranks {
                        if let Ok(gpu) = <[u8; 16]>::try_from(rank.gpu.as_slice()) {
                            let entry = devices.entry(gpu).or_default();
                            *entry = entry.saturating_add(rank.bytes);
                        }
                    }
                    self.prepared_experts = devices;
                }
                self.operated(front, id, *result);
            }
            Completed::FractionsLowered {
                front,
                id,
                config,
                result,
            } => {
                // A relaunch of this process's ranks divides the shares it serves with.
                if result.is_ok() {
                    self.launch.engine_config = *config;
                }
                self.operated(front, id, result.map(|()| None));
            }
            Completed::ExpertsRoomMade { front, id, result } => match result {
                Ok(()) => self.on_ranks(front, id, Ok(RankOperation::StartExperts)),
                Err(error) => self.operated(front, id, Err(error)),
            },
            Completed::InstallProgram { front, id, program } => {
                self.install_program(front, id, program);
            }
            // A program kept is the swapped one's alternative only while nothing changed since.
            Completed::ProgramKept(changes, program) => {
                if changes == self.changes {
                    self.kept_program = program;
                }
            }
            Completed::ProgramInstalled {
                front,
                id,
                target,
                built,
                result,
            } => self.program_installed(front, id, target, built, result),
            Completed::Reclaim { gpu, bytes } => self.on_reclaim(gpu, bytes),
            Completed::LiftReclaim { gpu } => self.on_lift_reclaim(gpu),
            Completed::Noop => {}
        }
    }

    /// Applies one input of the inbox.
    fn input(&mut self, input: Input) {
        match input {
            Input::Frame(front, frame, media) => match frame.kind {
                Some(wire::to_engine::Kind::Submit(submit)) => self.submit(front, submit, media),
                Some(wire::to_engine::Kind::Command(command)) => {
                    self.request_command(front, command);
                }
                // The media a handler's `FetchMedia` asked for come with their answer's frame.
                Some(wire::to_engine::Kind::Engine(wire::EngineCommand {
                    kind: Some(engine_command::Kind::MediaFetched(fetched)),
                })) => self.media_fetched(front, fetched, media),
                Some(wire::to_engine::Kind::Engine(command)) => {
                    self.engine_command(front, command);
                }
                // A condition's parts are the front's reader's, which hands the medium on with
                // the `Submit` that follows them.
                Some(wire::to_engine::Kind::ConditionPart(_)) | None => {}
            },
            Input::FrontClosed(front) => {
                // A hot restart's successor may have taken every stream of the front over
                // already: only the streams still written to it wait for a takeover.
                let streamed = self
                    .streams
                    .values()
                    .filter(|stream| stream.front() == front)
                    .count();
                tracing::warn!(
                    front,
                    streamed,
                    "a daemon front closed; the requests it still streams wait for a takeover"
                );
                if let Some(slot) = self.fronts.get_mut(front)
                    && let Some(connection) = slot.take()
                {
                    connection.shutdown();
                }
                // A handler waiting for rows from this front fails its fetch: none will come.
                service::lock(&self.fetches).retain(|_, (from, _)| *from != front);
                self.end_when_unserved();
            }
            Input::Command(link, Some(command)) => {
                if link == self.process_link {
                    self.command(*command);
                }
            }
            Input::Command(link, None) => {
                if link == self.process_link {
                    tracing::warn!("the daemon closed this engine's process interface");
                    *lock(&self.process) = None;
                    self.end_when_unserved();
                } else {
                    tracing::info!(
                        link,
                        active = self.process_link,
                        "a superseded daemon process interface closed"
                    );
                }
            }
            Input::Faulted(rank) => self.faulted(rank),
            Input::Terminate => {
                tracing::info!("received SIGTERM; shutting down the engine in order");
                self.terminated = true;
                self.ending.get_or_insert(Ok(()));
            }
            Input::LinkClosed(reason) => {
                let liveness = self
                    .engine
                    .as_ref()
                    .and_then(|engine| engine.liveness.as_ref());
                // The scheduler node's orderly end: this peer ends in order with it.
                if liveness.is_some_and(|liveness| liveness.closed() && liveness.lost().is_none()) {
                    tracing::warn!("the scheduler node ended the epoch: this peer ends with it");
                    self.ending.get_or_insert(Ok(()));
                    return;
                }
                let reason = liveness
                    .and_then(|liveness| liveness.lost())
                    .unwrap_or(reason);
                let fault =
                    lifecycle::fault(proto::process::FaultKind::ProcessExit, reason.clone(), None);
                self.fail(
                    format!("a main process of this epoch was lost: {reason}"),
                    fault,
                );
            }
        }
    }

    /// Ends the control thread in order once no daemon serves it any more: the process interface
    /// and every front closed. A hot restart closes the launching daemon's interfaces and leaves
    /// the attached front serving.
    fn end_when_unserved(&mut self) {
        if lock(&self.process).is_none() && self.fronts.iter().all(Option::is_none) {
            self.ending.get_or_insert(Ok(()));
        }
    }

    /// Applies one output of scheduler `scheduler`.
    fn output(&mut self, scheduler: usize, output: Output) {
        match output {
            Output::Events(events) => self.events(events),
            Output::Stats(stats) => self.stats(scheduler, stats),
            Output::ScheduleRolledBack(reason) => {
                self.schedule_rolled_back(scheduler, reason);
            }
            Output::NumericalFault(batch, requests) => self.numerical_fault(batch, requests),
            Output::Shrunk(region, units) => self.shrunk(region, units),
            Output::ExpandArena {
                target,
                donor,
                units,
            } => self.expand_arena(scheduler, target, donor, units),
            Output::Idle(idle) => self.scheduler_idle(scheduler, idle),
            Output::Failed(error) => {
                let reason = format!("scheduler {scheduler} failed: {error}");
                self.fail(
                    reason,
                    lifecycle::fault(
                        proto::process::FaultKind::Scheduler,
                        error.to_string(),
                        None,
                    ),
                );
            }
        }
    }

    /// Scheduler `scheduler` holds no request (`idle`) or holds one again: forwards idle state to
    /// the colocated sanitizer (`sanitizer::Sanitizer::serving_idle`).
    fn scheduler_idle(&mut self, scheduler: usize, idle: bool) {
        if let Some(thread) = self
            .engine
            .as_mut()
            .and_then(|engine| engine.schedulers.get_mut(scheduler))
        {
            thread.idle = idle;
        }
        if let Some(sanitizer) = &self.sanitizer {
            sanitizer.serving_idle(self.serving_idle());
        }
    }

    /// Whether every scheduler of the engine holds no request: none waits or runs.
    fn serving_idle(&self) -> bool {
        self.engine
            .as_ref()
            .is_some_and(|engine| engine.schedulers.iter().all(|scheduler| scheduler.idle))
    }

    /// Each scheduler's channel out, in the order of the session's schedulers; none while
    /// starting.
    fn outputs(&self) -> Vec<Receiver<Output>> {
        self.engine
            .iter()
            .flat_map(|engine| &engine.schedulers)
            .map(|scheduler| scheduler.outputs.clone())
            .collect()
    }

    /// Applies every output the schedulers have sent, before what arrived after them.
    fn outputs_sent(&mut self) {
        for (index, outputs) in self.outputs().into_iter().enumerate() {
            for output in outputs.try_iter() {
                self.output(index, output);
            }
        }
    }

    /// States the GPU's ledger beside the driver's use on each device of the engine
    /// (`WeightBinding::state_ledger`) once the update that `ended` names has: on the operations
    /// thread, behind every job of the update and the cache's growth back into its room.
    fn state_ledger(&mut self, ended: String) {
        let Some(engine) = self.engine.as_ref() else {
            return;
        };
        let binding = Arc::clone(&engine.binding);
        self.serial(Box::new(move || {
            binding.state_ledger(&ended);
            Completed::Noop
        }));
    }

    /// Queues `job` on the operations thread, after every job queued before it.
    fn serial(&mut self, job: Job) {
        if self.operations.send(job).is_err() {
            let reason = "the operations thread ended".to_owned();
            self.fail(
                reason.clone(),
                lifecycle::fault(proto::process::FaultKind::Operations, reason, None),
            );
        }
    }

    /// Dispatches a high-frequency RPC (`HandleBytes`, `FormatEvents`) onto the persistent worker
    /// pool so the hot serving path pays zero OS thread creation overhead.
    fn work_pooled(&mut self, job: Job) {
        if self.work_pool.send(job).is_err() {
            let reason = "the engine work pool ended".to_owned();
            self.fail(
                reason.clone(),
                lifecycle::fault(proto::process::FaultKind::Work, reason, None),
            );
        }
    }

    /// Runs `job` beside the batches, on a thread of its own.
    fn work(&mut self, job: Job) {
        let inbox = self.completed.0.clone();
        let spawned = std::thread::Builder::new()
            .name("work".to_owned())
            .spawn(move || {
                let _ = inbox.send(job());
            });
        if let Err(error) = spawned {
            let reason = format!("a job beside the batches could not start: {error}");
            self.fail(
                reason.clone(),
                lifecycle::fault(proto::process::FaultKind::Work, reason, None),
            );
        }
    }

    /// Writes one frame to front `front`, with the artifact bytes it travels with. A front that
    /// closed reads nothing; its streams wait for a takeover.
    fn send(
        &mut self,
        front: usize,
        kind: from_engine::Kind,
        media: Option<&Arc<dyn ArtifactMedia>>,
    ) {
        let Some(Some(connection)) = self.fronts.get_mut(front) else {
            return;
        };
        if let Err(error) = daemon::send(connection, kind, media) {
            tracing::warn!(%error, front, "writing to a daemon front failed");
        }
    }

    /// Queues one frame for front `front`, as [`Self::send`] writes it, writing what its socket
    /// takes now; [`Self::flush_front`] writes the rest once the frames that go together are
    /// queued.
    fn queue(
        &mut self,
        front: usize,
        kind: from_engine::Kind,
        media: Option<&Arc<dyn ArtifactMedia>>,
    ) {
        let Some(Some(connection)) = self.fronts.get_mut(front) else {
            return;
        };
        if let Err(error) = daemon::queue(connection, kind, media) {
            tracing::warn!(%error, front, "writing to a daemon front failed");
        }
    }

    /// Writes every frame queued for front `front`, waiting while its socket is full.
    fn flush_front(&mut self, front: usize) {
        let Some(Some(connection)) = self.fronts.get_mut(front) else {
            return;
        };
        if let Err(error) = connection.flush() {
            tracing::warn!(%error, front, "writing to a daemon front failed");
        }
    }

    /// Ends the control thread: in order after a shutdown or once no daemon serves it; without
    /// its orderly close after a failure, handing the engine to the caller as it is, since a
    /// device or a collective may hold every rank ([`Failed`]).
    fn end(mut self, ending: Result<()>) -> std::result::Result<(), Failed> {
        // Stop the head reclaim watcher before closing the engine so it releases its weak ref
        // and socket fd cleanly before `Engine::close` tears down the session.
        drop(self.reclaim_watch.take());
        if let Some(engine) = self.engine.as_ref()
            && let Some(head) = engine.head.as_ref()
        {
            let _ = operations::reclaim::detach_switch_host(
                &engine.inboxes(),
                head,
                &engine.binding,
                &self.switch_host,
            );
        }
        // The shadow sandbox ends with the engine, whatever way it ends, and before the engine
        // reports `Stopped`, after which its daemon ends the engine's session by signal: closed
        // explicitly, as a starting sandbox's thread still holds the handle, the sandbox is
        // reaped and its NCCL files removed here, starting or serving.
        if let Some(sanitizer) = self.sanitizer.take() {
            sanitizer.close();
        }
        // A peer's member of the scheduler node's sanitizer ends likewise.
        if let Some(member) = self
            .engine
            .as_ref()
            .and_then(|engine| engine.sanitizer_member.as_ref())
        {
            member.close();
        }
        if let Err(error) = ending {
            return Err(Failed {
                error,
                engine: self.engine.take().map(Box::new),
            });
        }

        self.lifecycle = Lifecycle::Stopped;
        self.refuse_held("the engine shut down");
        if self.terminated {
            self.lose_requests();
        }
        self.metrics();
        // Every scheduler ends the requests it holds as aborted and stops, and their events are
        // written before the engine states that it stopped.
        let closed = self.engine.take().map_or(Ok(()), |engine| {
            engine.close(|_, output| {
                if let Output::Events(events) = output {
                    self.events(events);
                }
            })
        });
        self.announce(false);
        closed?;

        for connection in self.fronts.iter().flatten() {
            connection.shutdown();
        }
        if let Some(process) = lock(&self.process).as_ref() {
            process.shutdown();
        }
        Ok(())
    }

    /// Ends every request the schedulers hold as lost (`Migratable { Loss }`), at the next step
    /// boundary of each, and returns once none is left: the supervising daemon ended this
    /// process with `SIGTERM`, so the requests compute nothing more here, and the daemon
    /// continues each from its record on the engine that serves next. The requests' terminals
    /// reach the daemon with the schedulers' other outputs as the engine closes; a request whose
    /// shutdown ended it as aborted would end its response instead.
    ///
    /// Every front is first told that the engine drains (`Draining`: it admits nothing more and
    /// its requests leave as migratable). A front reads its frames in order, so a daemon that
    /// reads a request's loss reads this engine as no longer serving and holds the continuation
    /// until another engine serves; told only after, as `Stopped` once the engine closed, it
    /// would submit the continuation to this engine again, which loses it a second time and
    /// counts a second loss against the request's `max_migrations`. `Stopped` stays the report
    /// that the engine closed, which proves its end to the daemon.
    fn lose_requests(&mut self) {
        if self.engine.is_none() {
            return;
        }
        self.broadcast(&from_engine::Kind::State(wire::State {
            state: wire::EngineState::Draining as i32,
            info: None,
            error: String::new(),
        }));
        let Some(engine) = self.engine.as_ref() else {
            return;
        };
        let inboxes: Vec<Sender<crate::scheduler::Message>> = engine
            .schedulers
            .iter()
            .map(|scheduler| scheduler.inbox.clone())
            .collect();
        match epoch::drain_for(
            proto::request::MigrationCause::Loss,
            &inboxes,
            Some(Instant::now()),
            false,
            false,
        ) {
            // A scheduler that stopped replies to nothing: its requests ended with it.
            Ok(replies) => {
                for replied in replies {
                    let _ = replied.recv();
                }
            }
            Err(error) => {
                tracing::warn!(%error, "a scheduler took no drain; its requests end with it");
            }
        }
    }

    /// Handles an unsolicited Storage Server `Event::Reclaim { gpu, bytes }` on the serial
    /// operations thread without blocking the control thread.
    fn on_reclaim(&mut self, gpu: [u8; 16], bytes: u64) {
        let Some(engine) = self.engine.as_ref() else {
            return;
        };
        let Some(head) = engine.head.clone() else {
            return;
        };
        if !lock(&self.switch_host).enqueue_reclaim(gpu, bytes) {
            return;
        }
        let schedulers = engine.inboxes();
        let binding = Arc::clone(&engine.binding);
        let switch_host = Arc::clone(&self.switch_host);
        let config = self.launch.engine_config.clone();
        self.serial(Box::new(move || {
            if let Err(error) = operations::reclaim::reclaim_queued_gpu(
                &schedulers,
                &head,
                &binding,
                &switch_host,
                &config,
                gpu,
            ) {
                tracing::warn!(
                    gpu = %platform::DeviceUuid(gpu),
                    bytes,
                    %error,
                    "handling Storage Server GPU reclaim failed"
                );
                let _ = operations::reclaim::report_reclaimed(&head, &binding, gpu, true);
            }
            Completed::Noop
        }));
    }

    /// Handles an unsolicited Storage Server `Event::LiftReclaim { gpu }`: cancels any active
    /// scheduler bound immediately on the control thread (`Message::LiftBound`) so a waiting
    /// `reclaim_gpu` unblocks at once, then queues KV regrow and temporary host detach on the
    /// serial operations thread.
    fn on_lift_reclaim(&mut self, gpu: [u8; 16]) {
        let lift_gen = lock(&self.switch_host).clear_pending(gpu);
        let Some(engine) = self.engine.as_ref() else {
            return;
        };
        for scheduler in &engine.schedulers {
            let _ = scheduler
                .inbox
                .send(crate::scheduler::Message::LiftBound(None));
        }
        // While a generation update is in flight (`Prepare`/`Prepared`/`Trial`/`Committing`),
        // old and new generation graphs coexist and `grow_after_update()` will regrow the KV
        // cache and detach temporary host regions once the superseded generation actually drops.
        if self.update != Update::Steady {
            return;
        }
        let Some(head) = engine.head.clone() else {
            return;
        };
        let schedulers = engine.inboxes();
        let binding = Arc::clone(&engine.binding);
        let switch_host = Arc::clone(&self.switch_host);
        self.serial(Box::new(move || {
            if let Err(error) = operations::reclaim::lift_reclaim(
                &schedulers,
                &head,
                &binding,
                &switch_host,
                gpu,
                lift_gen,
            ) {
                tracing::warn!(
                    gpu = %platform::DeviceUuid(gpu),
                    %error,
                    "lifting GPU reclaim failed"
                );
            }
            Completed::Noop
        }));
    }

    /// The start ended: the engine is installed, and parks or opens admission.
    fn started(&mut self, started: Result<Engine>) {
        let mut engine = match started {
            Ok(engine) => engine,
            Err(error) => {
                let reason = format!("{error:#}");
                let fault =
                    lifecycle::fault(proto::process::FaultKind::Start, reason.clone(), None);
                return self.fail(format!("the start failed: {reason}"), fault);
            }
        };
        // Each worker states its device's fault as it finds one, at once for a fault found
        // during the start, and the control thread fails the epoch then.
        for (rank, worker) in engine.workers.iter().enumerate() {
            let inbox = self.inbox.0.clone();
            let faulted: crate::worker::completion::Waker = Arc::new(move || {
                let _ = inbox.send(Input::Faulted(rank));
            });
            worker.on_fault(&faulted);
        }
        *lock(&self.relist_predecessor) = lock(&engine.relist_predecessor).take();
        if let Some(head) = engine.head.as_ref() {
            let completed = self.completed.0.clone();
            match operations::reclaim::ReclaimWatch::start(head, move |signal| {
                let message = match signal {
                    operations::reclaim::ReclaimSignal::Reclaim { gpu, bytes } => {
                        Completed::Reclaim { gpu, bytes }
                    }
                    operations::reclaim::ReclaimSignal::LiftReclaim { gpu } => {
                        Completed::LiftReclaim { gpu }
                    }
                };
                let _ = completed.send(message);
            }) {
                Ok(watch) => self.reclaim_watch = Some(watch),
                Err(error) => {
                    tracing::warn!(%error, "starting head reclaim watcher failed");
                }
            }
            // Subscribe to unsolicited `Event::Reclaim` / `Event::LiftReclaim` signals relayed
            // from each peer host's local Storage Server over its peer link.
            for remote in &engine.remotes {
                let completed = self.completed.0.clone();
                let binding = Arc::clone(&engine.binding);
                let remote_rank = remote.rank();
                remote.on_reclaim(move |signal| {
                    let message = match signal {
                        crate::executor::messages::PeerReclaim::Reclaim { gpu, bytes } => {
                            binding.record_peer_gpu(remote_rank, gpu);
                            Completed::Reclaim { gpu, bytes }
                        }
                        crate::executor::messages::PeerReclaim::LiftReclaim { gpu } => {
                            binding.record_peer_gpu(remote_rank, gpu);
                            Completed::LiftReclaim { gpu }
                        }
                    };
                    let _ = completed.send(message);
                });
            }
        } else if let (Some(peer_hosts), Some(upstream)) =
            (engine.peer_hosts.as_ref(), engine.upstream.as_ref())
        {
            // On a multi-host peer, watch this host's local Storage Server head connection and
            // forward every GPU reclaim/lift signal to the scheduler node over the peer link.
            let notify = upstream.reclaim_notifier();
            match operations::reclaim::ReclaimWatch::start(peer_hosts, move |signal| {
                let peer_signal = match signal {
                    operations::reclaim::ReclaimSignal::Reclaim { gpu, bytes } => {
                        crate::executor::messages::PeerReclaim::Reclaim { gpu, bytes }
                    }
                    operations::reclaim::ReclaimSignal::LiftReclaim { gpu } => {
                        crate::executor::messages::PeerReclaim::LiftReclaim { gpu }
                    }
                };
                notify(peer_signal);
            }) {
                Ok(watch) => self.reclaim_watch = Some(watch),
                Err(error) => {
                    tracing::warn!(%error, "starting peer head reclaim watcher failed");
                }
            }
        }
        let early_sanitized = engine.early_sanitizer.take();
        self.engine = Some(engine);
        // The start formed every communicator of the epoch, those the packages open included.
        state_shared_memory();
        // An engine that failed while it started is left as it is when the control thread ends.
        if self.lifecycle != Lifecycle::Starting {
            if let Some((sanitizer, _)) = early_sanitized {
                sanitizer.close();
            }
            return;
        }

        // If `start()` already ran the single-host epoch-update sanitizer overlapped with
        // `plan_load + open_ranks + warm_up` and joined its orderly teardown before `settle_warm`,
        // reuse its handle (`published = true`) and handle its verdict immediately without a
        // second serial sanitizer pass.
        if let Some((sanitizer, succession)) = early_sanitized {
            self.sanitizer = Some(sanitizer);
            return self.sanitized(Ok(Some(succession)));
        }

        // Create the lightweight on-demand sanitizer handle pinned to Gen 0 `self.options`.
        // Unlike the legacy resident shadow sandbox, no child process or GPU context is spawned at
        // startup (zero idle HBM, zero teardown stall). Cold starts open admission immediately;
        // epoch update targets run on-demand cross-epoch verification against their predecessor's
        // published `GoldenRef` reference.
        let suspends = self.launch.parked()
            && self.launch.standby_storage == proto::request::StandbyStorage::Suspended;
        if !suspends {
            self.spawn_sanitizer();
        }
        let predecessor = ranks::beside(&self.launch);
        let compile_timeout = self.launch.engine_config.builder.timeout;
        if let (Some(predecessor), Some(sanitizer)) = (predecessor, self.sanitizer.clone()) {
            return self.serial(Box::new(move || {
                let succeeded = sanitizer.succeed(predecessor, compile_timeout).map(Some);
                Completed::Sanitized(succeeded)
            }));
        }
        if let Some(predecessor) = predecessor
            && self
                .engine
                .as_ref()
                .is_some_and(|engine| engine.upstream.is_none())
        {
            self.succession_uncompared = vec![format!(
                "epoch {predecessor}: the engine runs no sanitizer to compare with it in"
            )];
        }
        self.start_ended();
    }

    /// Handles the outcome of an epoch update target's sanitizer comparison against its
    /// predecessor (`sanitizer::Sanitizer::succeed`). A target whose sanitizer fails or refuses
    /// fails its start so the predecessor keeps serving; a target whose predecessor reference does
    /// not apply parks with the reason in `uncompared`. Any subsequent generation update runs
    /// [`sanitizer::Sanitizer::verify`] on demand.
    fn sanitized(&mut self, sanitized: Result<Option<sanitizer::Succession>>) {
        let target = ranks::beside(&self.launch).filter(|_| self.lifecycle == Lifecycle::Starting);
        match (sanitized, target) {
            (Err(error), Some(predecessor)) => {
                let reason = format!(
                    "the epoch update target's sanitizer did not judge it against epoch \
                     {predecessor}: {error:#}"
                );
                return self.fail(
                    reason.clone(),
                    lifecycle::fault(proto::process::FaultKind::Start, reason, None),
                );
            }
            (Err(error), None) => tracing::warn!(
                error = %format!("{error:#}"),
                "the sanitizer did not initialize at the engine's start"
            ),
            (Ok(Some(succession)), Some(predecessor)) => {
                if let Err(reason) = self.succeeded(predecessor, succession) {
                    return self.fail(
                        reason.clone(),
                        lifecycle::fault(proto::process::FaultKind::Start, reason, None),
                    );
                }
            }
            (Ok(_), _) => {}
        }
        if self.lifecycle == Lifecycle::Starting {
            if let Some(sanitizer) = &self.sanitizer
                && let Err(error) = sanitizer.mark_parked()
            {
                let reason = format!("{error:#}");
                return self.fail(
                    reason.clone(),
                    lifecycle::fault(proto::process::FaultKind::Start, reason, None),
                );
            }
            self.start_ended();
        }
    }

    /// States how an epoch update's target compared with its predecessor, the epoch
    /// `predecessor` (the verdict line), and keeps what went uncompared for its `Parked` report.
    ///
    /// # Errors
    ///
    /// The reason of a refused comparison, naming the bounds it failed and the probe step that
    /// differed most: the target fails its start.
    fn succeeded(
        &mut self,
        predecessor: u64,
        succession: sanitizer::Succession,
    ) -> std::result::Result<(), String> {
        let (metrics, verdict, reordered) = match succession {
            sanitizer::Succession::Uncompared(reason) => {
                tracing::warn!(
                    predecessor,
                    reason,
                    "the sanitizer did not compare the epoch update's target with its predecessor"
                );
                self.succession_uncompared = vec![format!("epoch {predecessor}: {reason}")];
                return Ok(());
            }
            sanitizer::Succession::Judged {
                metrics,
                verdict,
                reordered,
            } => (metrics, verdict, reordered),
        };
        let (worst_step, step_difference) = metrics
            .worst_step
            .as_ref()
            .map_or(("", 0.0), |(_, label, difference)| {
                (label.as_str(), *difference)
            });
        tracing::info!(
            predecessor,
            verdict = ?verdict,
            d_max = metrics.d_max,
            d_mean = metrics.d_mean,
            eps_nat_max = metrics.eps_nat_max,
            eps_nat_mean = metrics.eps_nat_mean,
            max_bound = metrics.max_bound,
            mean_bound = metrics.mean_bound,
            poison_tampered_bytes = metrics.poison_tampered_bytes,
            non_finite_rows = metrics.non_finite_rows,
            l_inf = metrics.l_inf,
            l1_mean = metrics.l1_mean,
            rows = metrics.rows,
            flips = metrics.flips,
            draft_mismatches = metrics.draft_mismatches,
            worst_step,
            step_difference,
            reordered = reordered.as_deref().unwrap_or(""),
            "the sanitizer judged the epoch update's target against its predecessor"
        );
        // A refusal across parallel layouts names the order of the reductions beside the bounds
        // it failed, the cause its record states.
        match verdict {
            sanitizer::Verdict::Refused(reason) => Err(format_succession_refusal(
                predecessor,
                &metrics,
                &reason,
                reordered.as_deref(),
            )),
            sanitizer::Verdict::Admitted => Ok(()),
        }
    }

    /// The start ended, the shadow sandbox with it: the engine parks, or opens admission.
    fn start_ended(&mut self) {
        if !self.launch.parked() {
            return self.open_admission();
        }
        // A standby gives its graph pools' storage back while it parks, as its failure domain
        // resolved.
        if self.launch.standby_storage == proto::request::StandbyStorage::Suspended
            && let Some(engine) = self.engine.as_ref()
        {
            let binding = Arc::clone(&engine.binding);
            return self.serial(Box::new(move || {
                Completed::Suspended(binding.suspend_graphs())
            }));
        }
        // An epoch update's target is readied before it parks: everything its promotion would
        // do that does not wait for its predecessor's drain, so the promotion only resizes its
        // regions and admits. On the session's head only; a peer's ranks are readied over their
        // links.
        if ranks::beside(&self.launch).is_some()
            && let Some(engine) = self.engine.as_ref()
            && let Some(head) = engine.head.clone()
        {
            let schedulers = engine.inboxes();
            let binding = Arc::clone(&engine.binding);
            let epoch = self.launch.epoch;
            return self.serial(Box::new(move || {
                Completed::Readied(epoch::ready_promotion(&schedulers, &head, &binding, epoch))
            }));
        }
        self.park();
    }

    /// The target was readied for its promotion ([`epoch::ready_promotion`]): it parks. A failure
    /// to ready it fails the start, as a failure of its settle does.
    fn readied(&mut self, readied: Result<epoch::Opening>) {
        match readied {
            Ok(opening) => {
                tracing::info!(
                    reserve_ms = opening.reserve_ms,
                    growth_ms = opening.growth_ms,
                    precopy_ms = opening.precopy_ms,
                    "the target was readied for its promotion before it parks"
                );
                self.readied = Some(opening);
                self.park();
            }
            Err(error) => {
                let reason = format!("readying the start for its promotion: {error:#}");
                self.fail(
                    reason.clone(),
                    lifecycle::fault(proto::process::FaultKind::Start, reason, None),
                );
            }
        }
    }

    /// The start ends parked. A grow kept during the start waits for the promotion.
    fn park(&mut self) {
        self.lifecycle = lifecycle::started(true);
        self.announce(true);
        let shares = self
            .engine
            .as_ref()
            .and_then(|engine| engine.shares_regions);
        let uncompared = std::mem::take(&mut self.succession_uncompared);
        self.report(lifecycle::parked(
            self.launch.engine,
            self.generation,
            shares,
            uncompared,
        ));
    }

    /// Opens admission on the operations thread ([`epoch::promote`]): a target readied before it
    /// parked has its regions resized to what the epoch states of them and every scheduler
    /// resumed; any other engine first has its graph storage restored and what serving holds
    /// reserved. Then the warm-up on the first opening, and `Serving`. Every start settled its
    /// memory before it parked (`epoch::settle_warm`), an epoch update's target beside its
    /// serving predecessor, so nothing here waits for another epoch: the time from the promotion
    /// to the admission is the opening's alone, which `opened` states part by part.
    fn open_admission(&mut self) {
        let Some(engine) = self.engine.as_ref() else {
            return;
        };
        let schedulers = engine.inboxes();
        let head = engine.head.clone();
        let binding = Arc::clone(&engine.binding);
        // A start readied before it parked is promoted once with what readying did; any later
        // promotion (a rollback's, of the engine a drain parked) does all of it again.
        let readied = self.readied.take().is_some();
        let promoted = Instant::now();
        self.promoted = Some(promoted);
        self.serial(Box::new(move || {
            // The operations thread takes the opening after the jobs queued before it.
            let queued_ms = promoted.elapsed().as_secs_f64() * 1e3;
            let opened = epoch::promote(&schedulers, head.as_deref(), &binding, readied);
            if let Ok(opening) = &opened {
                tracing::info!(
                    queued_ms,
                    readied,
                    restore_ms = opening.restore_ms,
                    reserve_ms = opening.reserve_ms,
                    resize_ms = opening.resize_ms,
                    growth_ms = opening.growth_ms,
                    resized_ms = opening.resized_ms,
                    "the promotion's opening, part by part"
                );
            }
            Completed::Opened(opened)
        }));
    }

    fn opened(&mut self, opened: Result<epoch::Opening>) {
        let opening = match opened {
            Ok(opening) => opening,
            Err(error) => {
                let reason = format!("opening admission: {error:#}");
                return self.fail(
                    reason.clone(),
                    lifecycle::fault(proto::process::FaultKind::Promote, reason, None),
                );
            }
        };
        if !matches!(self.lifecycle, Lifecycle::Starting | Lifecycle::Parked) {
            return;
        }

        if !self.warmed {
            self.warm_up();
            self.warmed = true;
        }
        // Admission opened over the epoch's communicators, whose first collectives may have
        // connected more of NCCL's transports since the start ended.
        state_shared_memory();
        self.lifecycle = Lifecycle::Serving;
        self.announce(true);
        // The admission pause: from the promotion to the moment every scheduler was sent
        // `Resume`, after which each admits at its next step; the opening alone, as every start
        // settled its memory before it parked.
        if let Some(promoted) = self.promoted.take() {
            let resumed = opening.resumed.unwrap_or_else(Instant::now);
            tracing::info!(
                engine = self.launch.engine,
                epoch = self.launch.epoch,
                admission_pause_ms =
                    resumed.saturating_duration_since(promoted).as_secs_f64() * 1e3,
                opened_ms = promoted.elapsed().as_secs_f64() * 1e3,
                realtime_ms = crate::profiling::markers::realtime() / 1_000_000,
                "the engine admits from its promotion"
            );
        }
        self.report(lifecycle::serving(self.launch.engine, self.generation));
        // An epoch update ends for this engine once it serves; its predecessor's release follows
        // on the daemon's side, which the next update's line counts.
        self.state_ledger(format!("the start of engine {}", self.launch.engine));
        self.release();
        self.grow_kept();

        // A standby that parked without its device memory starts its sandbox now, beside the
        // requests it serves: its baseline suite waits until no request runs or waits, or
        // until an update needs it.
        self.spawn_sanitizer();
    }

    /// Creates the lightweight on-demand sanitizer handle, where every later generation update is
    /// verified before it reaches the engine (`sanitizer`), when none is held: for an engine that
    /// schedules its own token-step ranks. Media-only deployments have no causal token buckets
    /// for the sanitizer to replay.
    fn spawn_sanitizer(&mut self) {
        if self.sanitizer.is_none()
            && self.engine.as_ref().is_some_and(|engine| {
                engine.upstream.is_none()
                    && engine
                        .capacities
                        .iter()
                        .any(|(_, capacity)| capacity.serves_tokens())
            })
            && sanitizer::Sanitizer::supported(&self.launch)
            && let Some(storage) = self.storage.clone()
        {
            // An engine whose ranks span hosts starts each sanitizer's members through its peers.
            let members = self
                .engine
                .as_ref()
                .filter(|engine| engine.binding.has_peers())
                .map(|engine| Arc::clone(&engine.binding) as Arc<dyn sanitizer::MemberHosts>);
            let sanitizer =
                if self.lifecycle == Lifecycle::Starting && ranks::beside(&self.launch).is_some() {
                    let handle = sanitizer::Sanitizer::for_start(
                        self.launch.clone(),
                        storage,
                        self.options.clone(),
                        self.serving_idle(),
                        members,
                        hlse_core::updater::sanitizer::StartKind::EpochTarget {
                            early_eligible: false,
                            comparison_required: self.launch.engine_config.sanitizer.enabled,
                        },
                    );
                    handle.weights_published();
                    let _ = handle.begin_settle_warm();
                    handle
                } else {
                    sanitizer::Sanitizer::spawn(
                        self.launch.clone(),
                        storage,
                        self.options.clone(),
                        self.serving_idle(),
                        members,
                    )
                };
            self.sanitizer = Some(sanitizer);
        }
    }

    /// One command of the process interface.
    fn command(&mut self, command: proto::process::Command) {
        let Some(kind) = command.kind else {
            return;
        };
        tracing::info!(
            command = ?kind,
            lifecycle = ?self.lifecycle,
            update = ?self.update,
            "a command of the process interface"
        );
        match kind {
            command::Kind::Prepare(prepare) => self.prepare(prepare),
            command::Kind::Switch(switch) => self.switch(switch.generation, switch.update),
            command::Kind::Commit(commit) => self.commit(commit.update),
            command::Kind::Rollback(rollback) => {
                let reason = if rollback.reason.is_empty() {
                    "the daemon rolled the update back".to_owned()
                } else {
                    rollback.reason
                };
                // A prepare waiting for the commit in flight began nothing: the rollback of its
                // update drops it.
                if self
                    .waiting_prepare
                    .as_ref()
                    .is_some_and(|waiting| waiting.update == rollback.update)
                {
                    self.waiting_prepare = None;
                    let report = lifecycle::tagged(lifecycle::rolled_back(reason), rollback.update);
                    return self.report(report);
                }
                match lifecycle::rollback(self.lifecycle, &mut self.update, &reason) {
                    Ok((generation, executed)) => self.roll_back(generation, executed, reason),
                    // A refusal answers the command's own update.
                    Err(report) => self.report(lifecycle::tagged(report, rollback.update)),
                }
            }
            command::Kind::Drain(drain) => self.drain(drain),
            command::Kind::Promote(promote) => {
                self.recompute = promote.recompute;
                let serving = lifecycle::serving(self.launch.engine, self.generation);
                match lifecycle::promote(&mut self.lifecycle, serving) {
                    // The grow is kept until the engine serves: behind the opening when it is
                    // parked, once it serves again when it drains.
                    Ok(admits) => {
                        if admits {
                            self.open_admission();
                        }
                        if promote.grow {
                            self.grow();
                        }
                    }
                    Err(report) => self.report(report),
                }
            }
            command::Kind::Pause(pause) => {
                self.paused = pause.paused;
                self.release();
            }
            command::Kind::Grow(_) => self.grow(),
            // The interface's reader hands each answer to the ask that waits for it
            // (`egress::Relay::answer`): one here answers an ask that stopped waiting.
            command::Kind::Dialed(_)
            | command::Kind::Sent(_)
            | command::Kind::Received(_)
            | command::Kind::HungUp(_)
            | command::Kind::Listened(_)
            | command::Kind::Accepted(_)
            | command::Kind::Unlistened(_) => {
                tracing::debug!("an outbound connection answer no ask waits for");
            }
        }
    }

    /// `Prepare`: the next generation is made ready beside the one that executes, on a thread
    /// of its own: verified in the resident shadow sandbox when its kernels change, its kernels
    /// selected, installed and prepared on every worker, and the deployment's module its
    /// schedulers serve built and registered once. A generation of other graph options prepares every runner's shape
    /// under them, and the bounds they hold the engine to.
    fn prepare(&mut self, prepare: proto::process::Prepare) {
        // What an earlier update left on this engine, its last command never having reached it,
        // gives way to the newer update: a stale preparation is discarded as a rollback discards
        // it, a trial is committed as a commit commits it (`lifecycle::superseded`).
        match lifecycle::superseded(&mut self.update, self.updating, prepare.update) {
            Some(lifecycle::Stale::Discard(stale)) => {
                tracing::warn!(
                    generation = stale,
                    update = self.updating,
                    next = prepare.update,
                    "a newer update's prepare discards the generation an ended update left"
                );
                self.discard(stale);
            }
            Some(lifecycle::Stale::Commit) => {
                tracing::warn!(
                    generation = self.generation,
                    update = self.updating,
                    next = prepare.update,
                    "a newer update's prepare commits the trial an ended update left"
                );
                self.commit(self.updating);
            }
            None => {}
        }
        // The commit in flight still releases the generation its trial kept on every worker: a
        // preparation now would find that generation's model held, and the committed one not yet
        // the sandbox's baseline nor its kernels' source. The prepare is taken once the commit
        // ended ([`Self::end_commit`]); a newer update's prepare takes the place of an older
        // one's, whose update ended without it.
        if let Some(committing) = lifecycle::waits_for_commit(self.update) {
            tracing::info!(
                committing,
                update = prepare.update,
                "a prepare waits for the commit in flight"
            );
            if let Some(older) = self.waiting_prepare.replace(prepare) {
                tracing::warn!(
                    update = older.update,
                    "a newer update's prepare replaces the one that waited for the commit"
                );
            }
            return;
        }
        // A generation changes what the devices compute: a program kept for a swap back may no
        // longer compute alike with what serves.
        self.changes += 1;
        self.kept_program = None;
        let generation = match lifecycle::prepare(
            self.lifecycle,
            &mut self.update,
            self.numbered,
            prepare.generation,
        ) {
            Ok(generation) => generation,
            Err(report) => return self.report(lifecycle::tagged(report, prepare.update)),
        };
        self.numbered = self.numbered.max(generation);
        // The generation update in flight is the prepare's update's from here on.
        self.updating = prepare.update;
        let updating = self.updating;
        let stated_graphs = match prepare
            .graphs
            .clone()
            .map(proto::config::GraphOptions::try_from)
            .transpose()
            .map_err(|error| format!("the generation's graph options: {error}"))
        {
            Ok(Some(stated)) if stated != self.options => Some(stated),
            Ok(_) => None,
            Err(reason) => {
                if let Some(peer_modules) = self
                    .engine
                    .as_ref()
                    .and_then(|engine| engine.peer_modules.as_ref())
                {
                    peer_modules.finish_early(generation, Err(reason.clone()));
                }
                lifecycle::prepare_ended(&mut self.update, generation);
                return self.report(lifecycle::prepare_failed(reason));
            }
        };
        let Some(engine) = self.engine.as_ref() else {
            lifecycle::prepare_ended(&mut self.update, generation);
            let reason = "the engine has not started".to_owned();
            return self.report(lifecycle::prepare_failed(reason));
        };
        // The schedulers serve the modules of the generation's packages: the ones its graph
        // options state, or the serving ones.
        let stated = stated_graphs.as_ref().unwrap_or(&self.options);
        let (builtins, package) = (stated.builtins.clone(), stated.package.clone());
        let (next_drafts, next_drafter) = (stated.num_draft_tokens, stated.drafter.clone());
        let serving_options = self.options.clone();
        let engine_config = self.launch.engine_config.clone();
        let engine_bounds = engine.bounds();

        let workers = engine.workers.clone();
        // The scheduler node's sandbox verifies the generation over every rank, a peer's
        // through the member it holds: a peer verifies nothing itself.
        let sandbox = match engine.upstream {
            None => Verifier::Here(self.sanitizer.clone()),
            Some(_) => Verifier::SchedulerNode,
        };
        // The scheduler node waits, before it states the generation prepared, until every rank
        // installed the buckets the switch moves first; a peer's ranks are waited for through it.
        let route = engine
            .upstream
            .is_none()
            .then(|| engine.groups.clone())
            .flatten();
        let binding = Arc::clone(&engine.binding);
        let peer_modules = engine.peer_modules.clone();
        let control = self.completed.0.clone();
        // A process of one device and no peer computes no collective: nothing it launches waits
        // on another device, so a module loads into its context while it serves, and serving
        // never stops for it.
        let alone = peer_modules.is_none() && workers.len() == 1;
        // Loads staged CUDA modules on the operations thread inside a single batch boundary so no
        // NCCL collective is in flight on any rank during `cuLibraryLoadData` /
        // `cuKernelGetFunction`. Routing through the control thread serializes the boundary with
        // `Drain` and refuses to pause if the engine began draining or discarded the update.
        let boundary = move |job: Box<dyn FnOnce() -> Result<()> + Send>| -> Result<()> {
            if alone {
                return service::logging::timed("load", job);
            }
            let (reply, replied) = crossbeam_channel::bounded(1);
            control
                .send(Completed::LoadModules {
                    generation,
                    job,
                    reply,
                })
                .map_err(|_| anyhow::anyhow!("the control thread ended before loading modules"))?;
            replied
                .recv()
                .map_err(|_| anyhow::anyhow!("the engine ended before loading modules"))?
        };
        // The sanitizer's candidate kernel build uses `builder_config.timeout` while its execution
        // step budget uses `sanitizer_config.timeout` (read from live `Tuning`).
        let bound = self.launch.engine_config.builder.timeout;
        let replay_batches: Vec<proto::replay::ReplayBatch> = if prepare.replay_batches.is_empty() {
            Vec::new()
        } else {
            match service::msgpack::decode(&prepare.replay_batches) {
                Ok(batches) => batches,
                Err(error) => {
                    tracing::warn!(%error, "could not decode Prepare.replay_batches");
                    Vec::new()
                }
            }
        };
        self.work(Box::new(move || {
            // Build candidate runner options (which may compile the deployment's wasm module) and
            // resolve package probes on the preparation worker thread rather than the control loop
            // so building wasm modules never stalls HTTP intake, streaming output, or `/v1/models`.
            let shaped = match stated_graphs
                .map(|stated| {
                    shape_generation(&engine_config, &engine_bounds, &serving_options, stated)
                })
                .transpose()
            {
                Ok(shaped) => shaped,
                Err(error) => {
                    if let Some(peer_modules) = peer_modules.as_ref() {
                        peer_modules.finish_early(generation, Err(format!("{error:#}")));
                    }
                    return Completed::Prepared {
                        generation,
                        update: updating,
                        result: Box::new(Err(error)),
                    };
                }
            };
            let mut options = shaped.as_ref().and_then(|(options, _)| options.clone());
            let mut shaped = shaped.map(|(_, shaped)| shaped);
            let next_probes = crate::probes::device(&builtins, package.as_ref());
            if let Some(markers) = crate::profiling::markers::Markers::installed() {
                markers.place(generation, Arc::clone(&next_probes));
            }
            let mut resolve = || -> Result<Verification> {
                if let Some(options) = options.as_mut() {
                    let serving_probes = crate::probes::device(
                        &serving_options.builtins,
                        serving_options.package.as_ref(),
                    );
                    options.recapture = next_probes != serving_probes;
                }
                // The generation is verified in the sanitizer before anything of it reaches the
                // engine.
                verify(
                    &sandbox,
                    (generation, options.as_ref()),
                    replay_batches.clone(),
                    bound,
                    (&serving_options, &engine_config),
                )
            };
            let Verification {
                uncompared,
                opens: verified_opens,
            } = match resolve() {
                Ok(verification) => verification,
                Err(error) => {
                    if let Some(peer_modules) = peer_modules.as_ref() {
                        peer_modules.finish_early(generation, Err(format!("{error:#}")));
                    }
                    return Completed::Prepared {
                        generation,
                        update: updating,
                        result: Box::new(Err(error)),
                    };
                }
            };

            // The models this process opens for the generation: its binding counts every open
            // of a rank's model, and the preparation is the only one that opens any while it runs.
            let opened_before = binding.opens();
            let prepared = generation::kernels(
                &workers,
                (generation, options.as_ref()),
                &binding,
                peer_modules.as_ref(),
                &boundary,
            )
            .and_then(|sources| {
                // A generation that composes another drafter has the schedulers ask the model of
                // its checkpoint, as its ranks' model reads it; opened here, beside serving, so
                // its switch reads no file.
                if let Some(shaped) = shaped.as_mut() {
                    asked_model(shaped, &serving_options, &engine_config)?;
                }
                let schedule = generation::schedule(&builtins, package.as_ref())?;
                let slices = crate::modules::slices(&builtins, package.as_ref())
                    .context("building the generation's device slices")?;
                let drafter = ranks::drafter_identity(
                    next_drafts,
                    next_drafter.as_deref().map(std::path::Path::new),
                    &engine_config.load.format,
                )?;
                let numerics = crate::modules::numerics(
                    (&builtins, package.as_ref()),
                    &slices,
                    drafter.as_ref(),
                );
                generation::ready_first(route.as_ref(), &workers, generation)?;
                let opens = verified_opens + (binding.opens() - opened_before);
                let prepared = Prepared {
                    schedule,
                    shaped,
                    sources,
                    numerics,
                    opens,
                };
                Ok((prepared, uncompared))
            });
            Completed::Prepared {
                generation,
                update: updating,
                result: Box::new(prepared),
            }
        }));
    }

    /// Runs `job` (CUDA module loading for generation `generation`) on the operations thread at
    /// one batch boundary of every scheduler, provided the engine is still preparing `generation`
    /// and is not draining.
    fn load_modules(
        &mut self,
        generation: u64,
        job: Box<dyn FnOnce() -> Result<()> + Send>,
        reply: Sender<Result<()>>,
    ) {
        if let Some(reason) = self.lifecycle.boundary_refusal() {
            let _ = reply.send(Err(anyhow::anyhow!("{reason}")));
            return;
        }
        if self.update != Update::Preparing(generation) {
            let _ = reply.send(Err(anyhow::anyhow!(
                "generation {generation} is no longer being prepared"
            )));
            return;
        }
        let Some(engine) = self.engine.as_ref() else {
            let _ = reply.send(Err(anyhow::anyhow!("the engine has not started")));
            return;
        };
        let schedulers = engine.inboxes();
        if schedulers.is_empty() {
            let _ = reply.send(job());
            return;
        }
        self.serial(Box::new(move || {
            let result = epoch::at_boundary(&schedulers, job);
            let _ = reply.send(result);
            Completed::Noop
        }));
    }

    /// Runs the step-boundary schedule swap for an [`proto::reload::Effect::Program`] update on
    /// the operations thread so it serializes cleanly with `Drain`, `Switch`, and `Flush`.
    fn install_program(&mut self, front: usize, id: u64, program: Box<reports::ProgramReady>) {
        if let Some(refusal) = self.lifecycle.boundary_refusal() {
            return self.operated(front, id, Err(anyhow::anyhow!("{refusal}")));
        }
        if self.update != Update::Steady {
            return self.operated(
                front,
                id,
                Err(anyhow::anyhow!(
                    "a generation update is already in progress"
                )),
            );
        }
        let Some(engine) = self.engine.as_ref() else {
            return self.operated(front, id, Err(starting()));
        };
        let schedulers = engine.inboxes();
        let chat = Arc::clone(&self.chat);
        let router = Arc::clone(&self.router);
        let handlers = Arc::clone(&self.handlers);
        let queued = std::time::Instant::now();
        self.serial(Box::new(move || {
            service::logging::phase("queued", queued);
            let reports::ProgramReady {
                target,
                schedule,
                built,
                instances,
            } = *program;
            let reports::Instances {
                schedules,
                router: routed,
                handlers: hosts,
            } = instances;
            let result = generation::swap_schedule(&schedulers, schedules);
            if result.is_ok() {
                // The requests that arrive from here on are routed and handled by the program's
                // instances, prepared beside serving.
                service::logging::timed("adopt", || {
                    let replaced = service::lock(&router).install(routed);
                    crate::reaper::reap(replaced);
                    handlers.install(hosts);
                    chat.adopt_processor(
                        &crate::package::processor::Modules::of(&target.0, target.1.as_ref()),
                        schedule,
                    );
                });
            }
            Completed::ProgramInstalled {
                front,
                id,
                target,
                built,
                result,
            }
        }));
    }

    /// Finalizes an [`proto::reload::Effect::Program`] swap once every scheduler switched cleanly:
    /// the generation serves the program's packages `target` from here on, so every host program
    /// opened after this point (the handlers, the router's schedule, the probes, each new
    /// request's processor) is the target's, while the devices keep computing with the modules
    /// they hold, whose device slices are the target's.
    fn program_installed(
        &mut self,
        front: usize,
        id: u64,
        (builtins, package): (proto::config::Package, Option<proto::config::Package>),
        built: (crate::modules::Built, Option<crate::modules::Built>),
        result: Result<()>,
    ) {
        // When the control thread took the swap's end from the operations thread.
        service::logging::phase("installed", std::time::Instant::now());
        if let Err(error) = result {
            return self.operated(front, id, Err(error));
        }
        let replaced = (
            std::mem::replace(&mut self.options.builtins, builtins.clone()),
            std::mem::replace(&mut self.options.package, package.clone()),
        );
        self.launch.engine_config.builtins = builtins;
        self.launch.engine_config.package = package;
        crate::probes::serve(&self.options.builtins, self.options.package.as_ref());
        *service::lock(&self.controller) = None;
        self.operated(front, id, Ok(Some(reports::program_applied(true, built))));
        // When the reply left: the daemon's `program` phase ends once its updater takes it.
        service::logging::phase("replied", std::time::Instant::now());
        self.keep_program(replaced);
    }

    /// `ReadTargetLost`: what the registered wasm `Controller` packages state of a target lost
    /// once an epoch update's switch began (`Controller::target_lost`), responding with
    /// `TargetLostStated`.
    fn read_target_lost(&mut self, front: usize, id: u64) {
        let builtins = self.options.builtins.clone();
        let package = self.options.package.clone();
        let slot = Arc::clone(&self.controller);
        self.work(Box::new(move || {
            let result = (|| -> Result<Option<wire::operated::Reports>> {
                let mut guard = service::lock(&slot);
                let host = open_controllers(&mut guard, &builtins, package.as_ref())?;
                let target_lost = match host.target_lost() {
                    hlse::controller::TargetLost::Rollback => wire::TargetLost::Rollback,
                    hlse::controller::TargetLost::Relaunch => wire::TargetLost::Relaunch,
                };
                Ok(Some(wire::operated::Reports::TargetLostStated(
                    wire::TargetLostStated {
                        target_lost: target_lost as i32,
                    },
                )))
            })();
            Completed::Operated {
                front,
                id,
                result: Box::new(result),
            }
        }));
    }

    /// `TuneControllers`: runs registered wasm `Controller` packages against `req.options`,
    /// optional `req.trial` and `req.events`, responding with `ControllerDecision`.
    fn tune_controllers(&mut self, front: usize, req: wire::TuneControllers) {
        let id = req.id;
        let agreed = self.agreed;
        let builtins = self.options.builtins.clone();
        let package = self.options.package.clone();
        let slot = Arc::clone(&self.controller);
        self.work(Box::new(move || {
            let result = (|| -> Result<Option<wire::operated::Reports>> {
                let options: hlse::options::Options = hlse::abi::decode(&req.options)
                    .map_err(|error| anyhow::anyhow!("decoding controller options: {error}"))?;
                let trial: Option<hlse::controller::Trial> = req
                    .trial
                    .as_deref()
                    .map(hlse::abi::decode)
                    .transpose()
                    .map_err(|error| anyhow::anyhow!("decoding controller trial: {error}"))?;
                let events = req
                    .events
                    .into_iter()
                    .map(|event| hlse::controller::Event {
                        at: hlse::time::Instant::from_nanos(event.at_ns),
                        source: event.source,
                        kind: event.kind,
                        labels: event.labels.into_iter().collect(),
                    })
                    .collect();
                // A trial's readings reach the controllers as the deployment's series, which the
                // leader daemon publishes and hands every engine (`EngineCommand::series`).
                let ctx = controllers::ControllerContext {
                    trial,
                    now_ns: req.now_ns,
                    series: BTreeMap::new(),
                    events,
                };
                let mut guard = service::lock(&slot);
                let host = open_controllers(&mut guard, &builtins, package.as_ref())?;
                // A daemon of a version before `CONTROLLER_ANSWERS` asks every controller every
                // call and reads the first options one returned.
                let answering = agreed.0 >= proto::CONTROLLER_ANSWERS;
                let asked = controllers::Asked::of(&ctx, answering);
                let tuned = host.tune(&options, ctx, asked);
                let mut answers = Vec::with_capacity(tuned.answers.len());
                for answer in tuned.answers {
                    let proposed = answer
                        .proposed
                        .map(|options| hlse::abi::encode(&options))
                        .transpose()
                        .map_err(|error| anyhow::anyhow!("encoding controller options: {error}"))?;
                    answers.push(wire::ControllerAnswer {
                        controller: answer.controller,
                        proposed,
                    });
                }
                let decision = if answering {
                    wire::ControllerDecision {
                        answers,
                        next_ns: tuned.next_ns,
                        ..Default::default()
                    }
                } else {
                    let first = answers.into_iter().find(|answer| answer.proposed.is_some());
                    wire::ControllerDecision {
                        controller: first
                            .as_ref()
                            .map(|answer| answer.controller.clone())
                            .unwrap_or_default(),
                        proposed: first.and_then(|answer| answer.proposed),
                        ..Default::default()
                    }
                };
                Ok(Some(wire::operated::Reports::ControllerDecision(decision)))
            })();
            Completed::Operated {
                front,
                id,
                result: Box::new(result),
            }
        }));
    }

    fn prepared(
        &mut self,
        generation: u64,
        update: u64,
        prepared: Result<(Prepared, Vec<String>)>,
    ) {
        // A preparation of an update the engine no longer prepares for (rolled back, and the
        // same generation number prepared again for another) answers nothing.
        if update != self.updating {
            return self.discard(generation);
        }
        match prepared {
            Ok((prepared, uncompared)) => {
                if !lifecycle::prepared(&mut self.update, generation) {
                    // A rollback or a drain discarded the update while it was prepared.
                    return self.discard(generation);
                }
                let opens = prepared.opens;
                self.prepared = Some(prepared);
                self.report(lifecycle::report(proto::process::report::Kind::Prepared(
                    proto::process::Prepared {
                        generation,
                        uncompared,
                        // The generation's modules are loaded: the daemon adds every key to
                        // the record of the revision that converges.
                        module_keys: crate::modules::kernels::loaded_keys(),
                        update,
                        opens,
                    },
                )));
            }
            Err(error) => {
                lifecycle::prepare_ended(&mut self.update, generation);
                self.discard(generation);
                self.report(lifecycle::prepare_failed(format!("{error:#}")));
            }
        }
    }

    /// Discards `generation`, prepared or being prepared, on the operations thread, and grows the
    /// KV cache back into the room its preparation took and its reclaim gives back.
    fn discard(&mut self, generation: u64) {
        self.prepared = None;
        if let Some(sanitizer) = &self.sanitizer {
            sanitizer.discard(generation);
        }
        let Some(engine) = self.engine.as_ref() else {
            return;
        };
        if let Some(peer_modules) = &engine.peer_modules {
            peer_modules.cancel(generation);
        }
        let schedulers = engine.inboxes();
        let workers = engine.workers.clone();
        let binding = Arc::clone(&engine.binding);
        self.serial(Box::new(move || {
            if let Err(error) = generation::discard(&workers, &binding, generation) {
                tracing::warn!(generation, %error, "a discarded generation was not released");
            }
            if let Err(error) = generation::reclaim_at_boundary(&schedulers, &workers, &binding) {
                tracing::warn!(generation, %error, "boundary reclamation after discard failed");
            }
            Completed::Noop
        }));
        self.grow_after_update();
        self.state_ledger(format!("the discard of generation {generation}"));
    }

    /// `Switch`: the prepared generation's schedule serves from one batch boundary of every
    /// scheduler, its hottest group of buckets as every rank captured them, then its kernels
    /// whole, the previous generation kept; `Switched` is reported then, which begins the trial,
    /// and the other groups switch during the trial ([`generation::Switching`]).
    fn switch(&mut self, generation: u64, update: u64) {
        if let Err(report) = lifecycle::switch(self.lifecycle, &mut self.update, generation) {
            return self.report(lifecycle::tagged(report, update));
        }
        let (Some(engine), Some(prepared)) = (self.engine.as_ref(), self.prepared.take()) else {
            lifecycle::switch_failed(&mut self.update, generation);
            let reason = format!("generation {generation} holds nothing prepared to switch to");
            return self.report(lifecycle::prepare_failed(reason));
        };

        // A peer's ranks switch between the scheduler node's batches, on its frame: its own
        // daemon's command is acknowledged at once.
        let Prepared {
            schedule,
            shaped,
            sources,
            numerics,
            ..
        } = prepared;
        self.trial_sources = sources;
        if engine.upstream.is_some() {
            return self.switched(generation, (shaped, numerics), Ok(None));
        }
        let kept_numerics = engine.numerics;
        let schedulers = engine.inboxes();
        let route = engine.groups.clone();
        let served = Arc::clone(&engine.served);
        let workers = engine.workers.clone();
        // Only options that shape the runners otherwise hold the schedulers to other limits.
        let limits = shaped
            .as_ref()
            .filter(|shaped| shaped.reshapes)
            .map(|shaped| {
                (
                    Arc::clone(&shaped.bounds.scheduling),
                    Arc::clone(&engine.graphs),
                )
            });
        // A switch of the trial's buckets that fails ends the trial in a rollback.
        let control = self.completed.0.clone();
        let failed: generation::Failed = Box::new(move |reason| {
            let _ = control.send(Completed::SwitchingFailed { generation, reason });
        });
        self.serial(Box::new(move || {
            let switched = generation::switch(
                &schedulers,
                route.as_ref(),
                &workers,
                &served,
                (generation, failed),
                &schedule,
                limits.as_ref().map(|(next, kept)| (next, kept)),
                (kept_numerics, numerics),
            );
            Completed::Switched {
                generation,
                shaped: shaped.map(Box::new),
                numerics,
                result: switched,
            }
        }));
    }

    /// The switch to `generation`, of graph options `shaped` where they differ from the serving
    /// ones and of kernels that compute with `numerics`, ended: on trial once it switched.
    fn switched(
        &mut self,
        generation: u64,
        (shaped, numerics): (Option<Shaped>, Numerics),
        switched: Result<Option<generation::Switching>>,
    ) {
        let switching = match switched {
            Ok(switching) => switching,
            Err(error) => {
                if lifecycle::switch_failed(&mut self.update, generation) {
                    let reason = format!("the switch to generation {generation} failed: {error:#}");
                    self.report(lifecycle::rolled_back(reason));
                }
                return self.discard(generation);
            }
        };

        self.switching = switching;
        self.kept = Some(self.generation);
        self.generation = generation;
        // The generation's numerics are the engine's, the kept ones what a rollback serves again.
        if let Some(engine) = self.engine.as_mut() {
            self.kept_numerics = Some(std::mem::replace(&mut engine.numerics, numerics));
        }
        // The engine holds its requests to the generation's graphs from its switch on, and
        // states them to its daemons.
        if let (Some(shaped), Some(engine)) = (shaped, self.engine.as_mut()) {
            let kept = Shaped {
                options: std::mem::replace(&mut self.options, shaped.options),
                bounds: engine.bounds(),
                reshapes: shaped.reshapes,
            };
            engine.set_bounds(shaped.bounds);
            self.kept_options = Some(kept);
            // The probes, handlers, and routing schedule of the packages that serve from now on.
            crate::probes::serve(&self.options.builtins, self.options.package.as_ref());
            self.handlers.reset();
            service::lock(&self.router).clear();
        }
        // What the engine serves from its switch on, to its daemons: the page seeds follow the
        // generation's numerics, whose blocks the schedulers key from now on, and the bounds its
        // graphs.
        self.announce(true);
        self.report(lifecycle::report(proto::process::report::Kind::Switched(
            proto::process::Switched {
                generation,
                update: self.updating,
            },
        )));
    }

    /// `Commit`: the generation on trial stays, and the kept one is released after its last
    /// batch; the engine is committing until that job ended ([`Self::committed`]).
    fn commit(&mut self, update: u64) {
        let generation = match lifecycle::commit(&mut self.update, self.generation) {
            Ok(Some(generation)) => generation,
            // The commit of this trial is in flight already, and its end responds.
            Ok(None) => return,
            Err(report) => return self.report(lifecycle::tagged(report, update)),
        };
        let Some(engine) = self.engine.as_ref() else {
            // An engine that has not started keeps no generation to release.
            return self.end_commit();
        };
        // The engine serves the generation from here on; the sandbox learns it when the job
        // below ends (`committed`, `rolled_back`), and verifies nothing before.
        if let Some(sanitizer) = &self.sanitizer {
            sanitizer.committing(generation);
        }
        // A peer's ranks commit on the scheduler node's frame, which switched them before the
        // trial began: the regions the generation replaced on its devices are given back.
        let binding = Arc::clone(&engine.binding);
        if engine.upstream.is_some() {
            return self.serial(Box::new(move || {
                let committed = binding
                    .commit_regions(generation)
                    .and_then(|()| binding.commit_models(generation))
                    .map_err(anyhow::Error::from);
                Completed::Committed {
                    generation,
                    result: committed,
                }
            }));
        }
        let schedulers = engine.inboxes();
        let route = engine.groups.clone();
        let workers = engine.workers.clone();
        let served = Arc::clone(&engine.served);
        let switching = self.switching.take();
        let limits = self
            .kept_options
            .as_ref()
            .filter(|kept| kept.reshapes)
            .map(|kept| Arc::clone(&kept.bounds.scheduling));
        // The trial keyed its blocks by numerics of its own when the two generations compute
        // otherwise: the generation's own key them from its commit on.
        let numerics = engine.numerics;
        let kept_numerics = self.kept_numerics.unwrap_or(numerics);
        let renumbered = (kept_numerics != numerics).then_some(numerics);
        // The generation the trial kept, which its switch recorded: a switch whose buckets are
        // still switching took effect, so it is recorded whenever the rollback below runs.
        // Generation numbers are the daemon's, so it is not the trial's number less one.
        let kept = self.kept.unwrap_or(self.generation);
        let updating = self.updating;
        self.serial(Box::new(move || {
            // The trial's buckets after its hottest group switch before the commit; a switch
            // that failed ends the trial in a rollback instead.
            if let Some(Err(error)) = switching.map(generation::Switching::finish) {
                let reason = format!(
                    "generation {generation}'s buckets did not switch before its commit: \
                     {error:#}"
                );
                let rolled = generation::rollback(
                    &schedulers,
                    route.as_deref(),
                    (&workers, &binding),
                    &served,
                    ((generation, kept), kept_numerics),
                    limits.as_ref(),
                );
                return Completed::RolledBack {
                    update: updating,
                    kept,
                    reason,
                    result: rolled,
                };
            }
            let committed = generation::commit(
                &schedulers,
                route.as_deref(),
                (&workers, &binding),
                generation,
                renumbered,
            );
            Completed::Committed {
                generation,
                result: committed,
            }
        }));
    }

    /// The switch of generation `generation`'s buckets during its trial failed for `reason`: a
    /// generation still on trial rolls back by itself, as one whose batches fault does.
    fn switching_failed(&mut self, generation: u64, reason: String) {
        if self.update != Update::Trial(generation) {
            return;
        }
        if let Some(generation) = lifecycle::fault_on_trial(self.lifecycle, &mut self.update) {
            let reason = format!("generation {generation}'s buckets did not switch: {reason}");
            self.roll_back(generation, true, reason);
        }
    }

    /// The commit's job ended: the generation the trial kept is released, the committed one is
    /// the sandbox's baseline and the source of the next generation's kernels, and `Committed`
    /// tells the daemon so; a failed commit fails the process. Either way the commit ended, and a
    /// prepare that waited for it is taken.
    fn committed(&mut self, generation: u64, committed: Result<()>) {
        match committed {
            Ok(()) => self.commit_released(generation),
            Err(error) => {
                if let Some(sanitizer) = &self.sanitizer {
                    sanitizer.settled(generation);
                }
                let reason = format!("the commit of generation {generation} failed: {error:#}");
                self.fail(
                    reason.clone(),
                    lifecycle::fault(proto::process::FaultKind::Commit, reason, None),
                );
            }
        }
        self.end_commit();
    }

    /// What a commit whose job released the kept generation leaves ([`Self::committed`]).
    fn commit_released(&mut self, generation: u64) {
        self.kept = None;
        self.kept_options = None;
        self.kept_numerics = None;
        // Every generation made from now on keys its packages' kernels by the committed sources.
        if let Some(sources) = self.trial_sources.take() {
            ops::set_sources(sources);
        }
        // The shadow sandbox's baseline is the generation that serves.
        if let Some(sanitizer) = &self.sanitizer {
            sanitizer.commit(generation, self.options.clone());
        }
        self.grow_after_update();
        self.state_ledger(format!("the commit of generation {generation}"));
        // No prepare began since the commit: the update in flight is still the commit's.
        self.report(lifecycle::tagged(lifecycle::committed(), self.updating));
    }

    /// The commit in flight ended, however it ended: the engine is steady again, and the
    /// prepare that waited for it is taken now, under the engine's state from here on (a failed
    /// commit refuses it).
    fn end_commit(&mut self) {
        if lifecycle::commit_ended(&mut self.update).is_none() {
            return;
        }
        if let Some(prepare) = self.waiting_prepare.take() {
            self.prepare(prepare);
        }
    }

    /// Handles a scheduler's proactive `Output::ExpandArena { target, donor, units }` on the
    /// operations thread (off the scheduler and worker step loops): maps parked free-pool segments
    /// or migrates freed tail segments across the dual-arena frontier in one batched VMM call.
    fn expand_arena(&mut self, scheduler: usize, target: u8, donor: u8, units: u32) {
        let Some((engine, head)) = self
            .engine
            .as_ref()
            .and_then(|engine| Some((engine, engine.head.clone()?)))
        else {
            return;
        };
        let Some(inbox) = engine.schedulers.get(scheduler).map(|s| s.inbox.clone()) else {
            return;
        };
        let binding = Arc::clone(&engine.binding);
        self.serial(Box::new(move || {
            if let Err(error) = epoch::expand_arena(&inbox, &head, &binding, target, donor, units) {
                tracing::warn!(
                    scheduler,
                    target,
                    donor,
                    units,
                    error = %format!("{error:#}"),
                    "dual-arena expansion failed"
                );
            }
            Completed::Noop
        }));
    }

    /// Leaves `generation` for `reason`: switched back at a batch boundary when it `executed`,
    /// discarded otherwise; acknowledged with `RolledBack` either way.
    fn roll_back(&mut self, generation: u64, executed: bool, reason: String) {
        if !executed {
            self.discard(generation);
            return self.report(lifecycle::rolled_back(reason));
        }
        let Some(engine) = self.engine.as_ref() else {
            return;
        };
        // The trial kept the generation that executed before its switch took effect; until then
        // that generation still executes. Generation numbers are the daemon's, so the kept one is
        // not the trial's number less one.
        let kept = self.kept.unwrap_or(self.generation);
        // A peer's ranks roll back between the scheduler node's batches, on its frame; the
        // regions the generation mapped on its devices are given back at its next preparation,
        // once those ranks no longer address them.
        if engine.upstream.is_some() {
            let updating = self.updating;
            return self.rolled_back(kept, updating, reason, Ok(()));
        }
        let schedulers = engine.inboxes();
        let route = engine.groups.clone();
        let workers = engine.workers.clone();
        let binding = Arc::clone(&engine.binding);
        let served = Arc::clone(&engine.served);
        // Only options that shaped the runners otherwise held the schedulers to other limits.
        let limits = self
            .kept_options
            .as_ref()
            .filter(|kept| kept.reshapes)
            .map(|kept| Arc::clone(&kept.bounds.scheduling));
        // The kept generation's numerics key the schedulers' blocks again; a switch that never
        // took effect kept none, and the serving ones stay.
        let kept_numerics = self.kept_numerics.unwrap_or(engine.numerics);
        // The trial's buckets switch no further: the rollback fails the readiness the switch
        // waits on, and the switch's thread ends behind it.
        let switching = self.switching.take();
        if let Some(switching) = &switching {
            switching.stop();
        }
        let updating = self.updating;
        self.serial(Box::new(move || {
            let rolled = generation::rollback(
                &schedulers,
                route.as_deref(),
                (&workers, &binding),
                &served,
                ((generation, kept), kept_numerics),
                limits.as_ref(),
            );
            if let Some(Err(error)) = switching.map(generation::Switching::finish) {
                tracing::info!(generation, %error, "the trial's buckets stopped switching");
            }
            Completed::RolledBack {
                update: updating,
                kept,
                reason,
                result: rolled,
            }
        }));
    }

    /// Grows the KV cache into what the update's reclaim gave back of the processes'
    /// reservations, once the update committed, rolled back or was discarded and one
    /// generation's graphs remain: the reservations fall to what the processes measure with the
    /// growth part of the standing update room once the superseded storages are released
    /// (`WeightBinding::settle_process`). Every update's end grows. The grow waits as any grow
    /// does while the engine cannot apply it ([`Self::grow`]).
    fn grow_after_update(&mut self) {
        self.grow();
    }

    /// A switch back to `kept` ended.
    fn rolled_back(&mut self, kept: u64, update: u64, reason: String, rolled: Result<()>) {
        if let Err(error) = rolled {
            if let Some(sanitizer) = &self.sanitizer {
                sanitizer.settled(self.generation);
            }
            let reason = format!("the rollback to generation {kept} failed: {error:#}");
            self.fail(
                reason.clone(),
                lifecycle::fault(proto::process::FaultKind::Rollback, reason, None),
            );
            return self.end_commit();
        }
        // A switch that never took effect kept nothing, and nothing returns.
        let left = self.generation;
        if self.kept.take().is_some() {
            self.generation = kept;
        }
        // The shadow sandbox keeps the kept generation as its baseline.
        if let Some(sanitizer) = &self.sanitizer {
            sanitizer.discard(left);
        }
        if let (Some(numerics), Some(engine)) = (self.kept_numerics.take(), self.engine.as_mut()) {
            engine.numerics = numerics;
        }
        self.trial_sources = None;
        if let (Some(kept), Some(engine)) = (self.kept_options.take(), self.engine.as_mut()) {
            self.options = kept.options;
            engine.set_bounds(kept.bounds);
            crate::probes::serve(&self.options.builtins, self.options.package.as_ref());
            self.handlers.reset();
            service::lock(&self.router).clear();
        }
        // What the engine serves again, to its daemons: the kept generation's page seeds and
        // bounds.
        self.announce(true);
        self.grow_after_update();
        self.state_ledger(format!("the rollback of generation {left} to {kept}"));
        self.report(lifecycle::tagged(lifecycle::rolled_back(reason), update));
        // A commit whose trial's last buckets did not switch ended in this rollback.
        self.end_commit();
    }

    /// `Drain`: every scheduler admits nothing more and steps its requests in flight until each
    /// ends by itself or the deadline ends it as migratable; an update no switch took is
    /// discarded. The drain begins on the operations thread, behind every job accepted before it
    /// that pauses the schedulers, whose `Resume` would end it; a thread of its own then awaits
    /// every scheduler's reply and queues the drain's end on the operations thread, behind the
    /// releases of the `Shrunk`s that preceded it.
    fn drain(&mut self, drain: proto::process::Drain) {
        match lifecycle::drain(&mut self.lifecycle, drain.epoch) {
            Ok(true) => {}
            Ok(false) => return,
            Err(report) => return self.report(report),
        }
        if let Some(generation) = lifecycle::discarded_by_drain(&mut self.update) {
            self.discard(generation);
            let reason =
                format!("the engine drained before generation {generation} was switched to");
            self.report(lifecycle::rolled_back(reason));
        }
        // The daemon's client reads this before the first request ends migratable, on the same
        // connection, so a request that moves never finds this engine serving.
        self.announce(false);
        self.refuse_held("the engine drains and admits nothing");

        let Some(engine) = self.engine.as_ref() else {
            return;
        };
        // The drain stops the requests at the next step boundary; a complete drain has no
        // deadline, its requests continuing nowhere else.
        let deadline = (!drain.complete).then(Instant::now);
        // A complete drain lends nothing: its requests continue nowhere else.
        let lend = drain.lend && !drain.complete;
        tracing::info!(
            epoch = drain.epoch,
            lend,
            shrink = drain.shrink,
            complete = drain.complete,
            realtime_ms = crate::profiling::markers::realtime() / 1_000_000,
            "the engine drains at its next step boundary"
        );
        let schedulers = engine.inboxes();
        let (epoch, shrink) = (drain.epoch, drain.shrink);
        self.serial(Box::new(move || {
            let replies = epoch::drain(&schedulers, deadline, shrink, lend);
            Completed::Draining { epoch, replies }
        }));
    }

    /// Every scheduler was told to drain, and `replies` arrive once each drained.
    fn draining(&mut self, epoch: u64, replies: Result<Vec<Receiver<()>>>) {
        let replies = match replies {
            Ok(replies) => replies,
            Err(error) => {
                let reason = format!("draining: {error:#}");
                return self.fail(
                    reason.clone(),
                    lifecycle::fault(proto::process::FaultKind::Drain, reason, None),
                );
            }
        };
        self.work(Box::new(move || {
            // A scheduler that stopped drops its reply; its `Failed` output says why.
            for reply in replies {
                let _ = reply.recv();
            }
            Completed::DrainRepliesDone { epoch }
        }));
    }

    fn drained(&mut self, epoch: u64) {
        if !matches!(self.lifecycle, Lifecycle::Draining { .. }) {
            return;
        }
        let serves_again = lifecycle::drained(&mut self.lifecycle, &mut self.grow);
        self.metrics();
        self.report(lifecycle::drained_report(epoch));
        self.announce(false);
        if serves_again {
            self.open_admission();
        }
    }

    /// A scheduler's region `region` shrank to `units`: the segments it no longer covers are
    /// withdrawn and released on the operations thread on every rank that maps it, the peers'
    /// included, and the daemon is told once per host whose devices gave memory back.
    fn shrunk(&mut self, region: u8, units: u32) {
        // An engine with no session head of its own holds no segment to release.
        let Some((engine, head)) = self
            .engine
            .as_ref()
            .and_then(|engine| Some((engine, engine.head.clone()?)))
        else {
            return;
        };
        let binding = Arc::clone(&engine.binding);
        self.serial(Box::new(move || {
            let released = epoch::release(&head, &binding, region, units);
            Completed::Shrunk {
                region,
                units,
                released,
            }
        }));
    }

    /// `Grow`, or a promotion with `grow`: the ranks create the segments their quotas now hold,
    /// the head grants them, and the schedulers grow their regions into them. While the engine
    /// starts, is parked or drains the grow is kept instead ([`lifecycle::grow`]).
    fn grow(&mut self) {
        if !lifecycle::grow(self.lifecycle, &mut self.grow) {
            return;
        }
        let (schedulers, head, binding) = match self.segment_parts() {
            Ok(parts) => parts,
            Err(error) => {
                tracing::warn!(error = %format!("{error:#}"), "a grow changes nothing");
                return;
            }
        };
        let relist = Arc::clone(&self.relist_predecessor);
        let switch_host = Arc::clone(&self.switch_host);
        let transfers = self
            .engine
            .as_ref()
            .map(|engine| Arc::clone(&engine.transfers));
        self.serial(Box::new(move || {
            // Once the predecessor's storage is retired it publishes nothing more into the regions
            // the target shared with it, so each scheduler learns the pool's catalogue again (the
            // blocks committed during the drain, less those evicted).
            let predecessor = *lock(&relist);
            if let Some(predecessor) = predecessor {
                match binding.holds_storage_of(predecessor) {
                    Ok(false) => {
                        *lock(&relist) = None;
                        for scheduler in &schedulers {
                            let _ = scheduler.send(crate::scheduler::Message::Relist);
                        }
                    }
                    Ok(true) => {}
                    Err(error) => tracing::warn!(
                        predecessor,
                        error = %format!("{error:#}"),
                        "checking whether the predecessor's storage retired failed; will retry on \
                         the next grow"
                    ),
                }
            }
            // The transfer session the target held for the switch's imports ends with its
            // predecessor's storage, which no import of a lend reads any more.
            if let Some(transfers) = transfers {
                let held = *lock(&transfers);
                if let Some(held) = held {
                    match epoch::end_transfers(&head, &binding, held) {
                        Ok(true) => *lock(&transfers) = None,
                        Ok(false) => {}
                        Err(error) => tracing::warn!(
                            error = %format!("{error:#}"),
                            "the target keeps its transfer session, and the next grow closes it"
                        ),
                    }
                }
            }
            if let Err(error) = epoch::grow(&schedulers, &head, &binding) {
                tracing::warn!(error = %format!("{error:#}"), "growing the cache failed");
            }
            if lock(&switch_host).ready_to_detach()
                && let Err(error) = operations::reclaim::detach_switch_host(
                    &schedulers,
                    &head,
                    &binding,
                    &switch_host,
                )
            {
                tracing::warn!(
                    error = %format!("{error:#}"),
                    "detaching temporary switch host regions after grow failed"
                );
            }
            Completed::Noop
        }));
    }

    /// Applies the grow kept while the engine could not grow, once it serves.
    fn grow_kept(&mut self) {
        if std::mem::take(&mut self.grow) {
            self.grow();
        }
    }

    /// One command of the request interface for the whole engine.
    fn engine_command(&mut self, front: usize, command: wire::EngineCommand) {
        use engine_command::Kind;

        let Some(kind) = command.kind else {
            return;
        };
        match &kind {
            Kind::HandleBytes(req) => tracing::debug!(
                front,
                id = req.id,
                connection = req.connection,
                input_len = req.input.len(),
                stats_len = req.stats_json.len(),
                slots = req.slots.len(),
                "an engine command (HandleBytes)"
            ),
            Kind::FormatEvents(req) => tracing::debug!(
                front,
                id = req.id,
                session_len = req.session.len(),
                events = req.events.len(),
                "an engine command (FormatEvents)"
            ),
            Kind::Route(req) => tracing::debug!(
                front,
                id = req.id,
                slots = req.slots.len(),
                "an engine command (Route)"
            ),
            Kind::Notify(req) => tracing::debug!(
                front,
                id = req.id,
                events_len = req.events_json.len(),
                "an engine command (Notify)"
            ),
            Kind::FetchResponse(response) => tracing::debug!(
                front,
                id = response.id,
                correlation_id = response.correlation_id,
                rows_len = response.rows.len(),
                "an engine command (FetchResponse)"
            ),
            Kind::MediaFetched(fetched) => tracing::debug!(
                front,
                id = fetched.id,
                correlation_id = fetched.correlation_id,
                "an engine command (MediaFetched)"
            ),
            // The daemon calls the controllers every period while the deployment serves.
            Kind::TuneControllers(req) => tracing::debug!(
                front,
                id = req.id,
                judged = req.trial.is_some(),
                "an engine command (TuneControllers)"
            ),
            // The leader daemon hands the deployment's series every second.
            Kind::Series(series) => tracing::trace!(
                front,
                id = series.id,
                metrics = series.metrics.len(),
                "an engine command (Series)"
            ),
            _ => tracing::info!(front, command = ?kind, "an engine command"),
        }
        match kind {
            Kind::Shutdown(_) => {
                self.ending.get_or_insert(Ok(()));
            }
            Kind::Attach(attach) => {
                // The attach waits on another daemon, which welcomes this engine or closes the
                // connection; it waits on a thread of its own, so that no operation waits behind
                // it. When a cross-host leader handover names a new process socket, connect it
                // before the request socket so the process link is registered before `State` arrives.
                let engine = self.launch.engine;
                let deployment = self.launch.deployment.clone();
                let agreed = self.agreed;
                let inbox = self.completed.0.clone();
                let attaching =
                    std::thread::Builder::new()
                        .name("attach".to_owned())
                        .spawn(move || {
                            let process = (!attach.process.is_empty()).then(|| {
                                daemon::attach_process(&attach.process, &deployment, engine, agreed)
                            });
                            let attached = match &process {
                                Some(Err(error)) => Err(anyhow::anyhow!(
                                    "process socket attach failed before request attach: {error:#}"
                                )),
                                _ => daemon::attach(&attach.requests, engine, agreed),
                            };
                            let _ = inbox.send(Completed::Attached {
                                address: attach.requests,
                                result: attached,
                                process,
                            });
                        });
                if let Err(error) = attaching {
                    tracing::warn!(%error, "an attach did not start");
                }
            }
            Kind::PrepareExperts(prepare) => {
                let orders = prepare
                    .order
                    .into_iter()
                    .map(|(module, order)| (module, order.experts))
                    .collect();
                self.on_ranks(
                    front,
                    prepare.id,
                    Ok(RankOperation::PrepareExperts { orders }),
                );
            }
            Kind::StartExperts(start) => {
                let devices = std::mem::take(&mut self.prepared_experts);
                if devices.values().any(|&bytes| bytes > 0)
                    && let Ok((schedulers, head, binding)) = self.segment_parts()
                {
                    let wait = self.launch.engine_config.sanitizer.timeout;
                    let id = start.id;
                    self.serial(Box::new(move || {
                        let result = operations::shrink_for_limits(
                            &schedulers,
                            &head,
                            &binding,
                            &devices,
                            false,
                            wait,
                        );
                        Completed::ExpertsRoomMade { front, id, result }
                    }));
                } else {
                    self.on_ranks(front, start.id, Ok(RankOperation::StartExperts));
                }
            }
            Kind::AbortExperts(abort) => {
                self.prepared_experts.clear();
                self.on_ranks(front, abort.id, Ok(RankOperation::AbortExperts));
            }
            Kind::LoadAdapter(load) => {
                let operation = RankOperation::LoadAdapter {
                    slot: load.slot,
                    path: PathBuf::from(load.path),
                };
                self.on_ranks(front, load.id, Ok(operation));
            }
            Kind::UnloadAdapter(unload) => {
                let operation = RankOperation::UnloadAdapter { slot: unload.slot };
                self.on_ranks(front, unload.id, Ok(operation));
            }
            Kind::ReadSpans(read) => self.read_spans(front, read.id, read.since),
            Kind::FetchResponse(response) => self.fetch_response(front, response),
            // An answer of media reaches its handler with them (`input`); this one came with none.
            Kind::MediaFetched(fetched) => self.media_fetched(front, fetched, Vec::new()),
            Kind::HandleBytes(handle) => self.handle_bytes(front, handle),
            Kind::FormatEvents(format) => self.format_events(front, format),
            Kind::Route(route) => self.route(front, route),
            Kind::Notify(notify) => self.notify(front, notify),
            Kind::FormatJob(format) => self.format_job(front, format),
            Kind::ApplyProgram(program) => self.apply_program(front, program),
            Kind::TuneControllers(tune) => self.tune_controllers(front, tune),
            Kind::ReadTargetLost(read) => self.read_target_lost(front, read.id),
            Kind::Series(series) => {
                let id = series.id;
                crate::stats::feed(series);
                self.operated(front, id, Ok(None));
            }
            Kind::Tune(tune) => self.tune(front, &tune),
            Kind::HoldSanitizer(hold) => self.hold_sanitizer(front, &hold),
            Kind::ResizeCache(resize) => self.resize_cache(front, &resize),
            Kind::CommitExperts(commit) => {
                self.prepared_experts.clear();
                let order: BTreeMap<String, Vec<u32>> = commit
                    .order
                    .into_iter()
                    .map(|(module, order)| (module, order.experts))
                    .collect();
                if let Some(refusal) = self.lifecycle.boundary_refusal() {
                    return self.operated(front, commit.id, Err(anyhow::anyhow!(refusal)));
                }
                let Some(engine) = self.engine.as_ref() else {
                    return self.operated(front, commit.id, Err(starting()));
                };
                let schedulers = engine.inboxes();
                let binding = Arc::clone(&engine.binding);
                self.serial(Box::new(move || {
                    let reports = operations::commit_experts(&schedulers, &binding, &order)
                        .map(|reports| Some(weight_reports(reports)));
                    Completed::Operated {
                        front,
                        id: commit.id,
                        result: Box::new(reports),
                    }
                }));
            }
            Kind::FlushCache(_) => {
                if let Some(refusal) = self.lifecycle.boundary_refusal() {
                    tracing::warn!(refusal, "a flush is refused");
                    return;
                }
                let Some(engine) = self.engine.as_ref() else {
                    return;
                };
                let schedulers = engine.inboxes();
                self.serial(Box::new(move || {
                    if let Err(error) = operations::flush(&schedulers) {
                        tracing::warn!(error = %format!("{error:#}"), "a flush failed");
                    }
                    Completed::Noop
                }));
            }
        }
    }

    /// Takes every step value of the engine's snapshot that this control thread, the request
    /// router, or the next generation preparation reads: watchdog bound, report period, comparison
    /// timeout/tolerance, NVTX ranges, kernel records, scheduler/KV limits, and per-group queue depths.
    fn retune(&mut self) {
        let Some(tuning) = self.engine.as_ref().map(|engine| engine.tuning.load_full()) else {
            return;
        };
        if self
            .tuned
            .as_ref()
            .is_some_and(|tuned| Arc::ptr_eq(tuned, &tuning))
        {
            return;
        }
        if let Err(error) = self.watchdog.set_bound(tuning.watchdog_timeout) {
            tracing::warn!(%error, "the watchdog keeps its bound");
        }
        let config = &mut self.launch.engine_config;
        config.max_num_batched_tokens = tuning.max_num_batched_tokens;
        config.scheduler.chunked_prefill_size = tuning.chunked_prefill_size;
        config.scheduler.max_batch = tuning.max_batch;
        config.scheduler.max_queued_requests = tuning.max_queued_requests;
        config.scheduler.schedule_fuel = tuning.schedule_fuel;
        config.scheduler.starvation_timeout = tuning.starvation_timeout;
        config.scheduler.prefetch_min_tokens = tuning.prefetch_min_tokens;
        config.scheduler.prefetch_timeout_base = tuning.prefetch_timeout_base;
        config.scheduler.prefetch_timeout_per_ki_token = tuning.prefetch_timeout_per_ki_token;
        config.scheduler.report_period = tuning.report_period;
        config.scheduler.lease = tuning.lease;
        config.kv_cache.prefix_caching = tuning.prefix_caching;
        config.kv_cache.host_tier = tuning.host_tier;
        config.kv_cache.boundary_interval = tuning.boundary_interval;
        config.kv_cache.checkpoint_interval = tuning.checkpoint_interval;
        config.kv_cache.prefetch_timeout_base = tuning.prefetch_timeout_base;
        config.kv_cache.prefetch_timeout_per_ki_token = tuning.prefetch_timeout_per_ki_token;
        config.kv_cache.lease = tuning.lease;
        config.worker.watchdog_timeout = tuning.watchdog_timeout;
        config.worker.report_period = tuning.report_period;
        config.sanitizer = tuning.sanitizer;
        config.worker.copy_budget = tuning.copy_budget;
        if let Some(sanitizer) = &self.sanitizer {
            sanitizer.set_settings(sanitizer::SanitizerSettings::from_config(tuning.sanitizer));
        }
        config.profiling.nvtx_ranges = tuning.nvtx_ranges;
        config
            .profiling
            .kernel_records
            .clone_from(&tuning.kernel_records);
        config.kv_events.clone_from(&tuning.kv_events);
        for group in &mut config.parallel.worker_groups {
            if let Some(depth) = tuning.queue_depths.get(group.id.0.as_str()) {
                group.queue_depth = depth.get();
            }
        }
        self.next_metrics = self.next_metrics.min(Instant::now() + tuning.report_period);
        crate::profiling::ranges::set_enabled(tuning.nvtx_ranges);
        crate::profiling::kernel_records::set(tuning.kernel_records.as_deref());
        self.tuned = Some(tuning);
    }
}

/// Verifies generation `generation` of graph options `options` in the engine's shadow
/// `sandbox` before the engine prepares it: the sandbox runs its probe suite with the generation
/// within `bound` and judges it under `config`'s bounds (`worker_config.shadow`); a generation it
/// passes is then judged by the controllers of the serving generation's packages, which read the
/// sandbox's metrics as series (the kept side judges the candidate), and its `Model::forward`
/// probe compares the tokens each side chose. Nothing to verify for a generation of the serving
/// options (other probes alone), nor on a peer, whose ranks the scheduler node's sandbox
/// verifies through the member the peer holds. Returns what of the generation went unverified,
/// with the reason: the whole generation for an engine that runs no sandbox (its weights are no
/// checkpoint's, or it computes on no device), which the `Prepared` report states, and the opens
/// of a model the sandbox took to verify it.
///
/// # Errors
///
/// A sandbox that does not start, a candidate it refuses (naming the bounds it failed, the step
/// whose logits differed most and the operator that differed most), faults on or does not
/// compute within its bounds, or one a controller answers the kept side's options for.
fn verify(
    verifier: &Verifier,
    (generation, options): (u64, Option<&generation::Options>),
    replay_batches: Vec<proto::replay::ReplayBatch>,
    bound: Duration,
    (serving, config): (&proto::config::GraphOptions, &proto::config::EngineConfig),
) -> Result<Verification> {
    let Some(options) = options else {
        return Ok(Verification::default());
    };
    let sandbox = match verifier {
        Verifier::SchedulerNode => return Ok(Verification::default()),
        Verifier::Here(sandbox) => sandbox.as_ref(),
    };
    let Some(sanitizer) = sandbox else {
        return Ok(Verification {
            uncompared: vec![format!(
                "generation {generation}: the engine runs no sanitizer to verify it in"
            )],
            opens: 0,
        });
    };
    if !config.sanitizer.enabled {
        return Ok(Verification {
            uncompared: vec![format!(
                "generation {generation}: sanitizer disabled (`sanitizer_config.enabled = false`)"
            )],
            opens: 0,
        });
    }
    let outcome = sanitizer.verify(generation, options.stated.clone(), replay_batches, bound)?;
    let metrics = &outcome.metrics;
    let (worst_step, step_difference) = metrics
        .worst_step
        .as_ref()
        .map_or(("", 0.0), |(_, label, difference)| {
            (label.as_str(), *difference)
        });
    let operator = outcome.operator.as_ref();
    tracing::info!(
        generation,
        verdict = ?outcome.verdict,
        d_max = metrics.d_max,
        d_mean = metrics.d_mean,
        eps_nat_max = metrics.eps_nat_max,
        eps_nat_mean = metrics.eps_nat_mean,
        max_bound = metrics.max_bound,
        mean_bound = metrics.mean_bound,
        poison_tampered_bytes = metrics.poison_tampered_bytes,
        non_finite_rows = metrics.non_finite_rows,
        l_inf = metrics.l_inf,
        l1_mean = metrics.l1_mean,
        rows = metrics.rows,
        flips = metrics.flips,
        draft_mismatches = metrics.draft_mismatches,
        worst_step,
        step_difference,
        operator_calls = operator.map(|check| check.calls),
        operator_max_diff = operator.map(|check| check.largest),
        worst_operator = operator.and_then(|check| check.worst.as_deref()),
        operator_refused = operator.and_then(|check| check.refused.as_deref()),
        forward_ms = outcome.forward_ms,
        "the sanitizer evaluated the candidate generation on real ReplayBuffer traffic"
    );
    agreement(&outcome);

    if let sanitizer::Verdict::Refused(reason) = &outcome.verdict {
        sanitizer.discard(generation);
        let operator = match operator {
            Some(check) => match (&check.refused, &check.worst) {
                (Some(refused), _) => format!(
                    "; offline per-operator diagnostic of {:?} on step {} was refused: {refused}",
                    check.changed, check.step
                ),
                (None, Some(worst)) => format!(
                    "; offline diagnostic: operator {worst} differed most on step {}, by {} over \
                     {} calls",
                    check.step, check.largest, check.calls
                ),
                (None, None) => String::new(),
            },
            None => String::new(),
        };
        bail!(
            "the sanitizer refused generation {generation}: {reason}; replay step {worst_step} \
             differed most, by {step_difference} (d_max={}, max_bound={}, d_mean={}, \
             mean_bound={}, eps_nat_max={}, eps_nat_mean={}, poison_tampered_bytes={}, \
             non_finite_rows={}){operator}",
            metrics.d_max,
            metrics.max_bound,
            metrics.d_mean,
            metrics.mean_bound,
            metrics.eps_nat_max,
            metrics.eps_nat_mean,
            metrics.poison_tampered_bytes,
            metrics.non_finite_rows
        );
    }
    if let Err(error) = judge(serving, config, &outcome) {
        sanitizer.discard(generation);
        return Err(error);
    }
    Ok(Verification {
        uncompared: Vec::new(),
        opens: outcome.opens,
    })
}

/// Where an engine's generations are verified ([`verify`]).
enum Verifier {
    /// In the engine's own sanitizer: the scheduler node's, which holds every rank of the engine
    /// through its members on the peers' hosts; `None` for an engine that runs none
    /// ([`sanitizer::Sanitizer::supported`]).
    Here(Option<Arc<sanitizer::Sanitizer>>),
    /// By the scheduler node: this engine is a peer.
    SchedulerNode,
}

/// What [`verify`] found of a generation the shadow sandbox did not refuse.
#[derive(Default)]
struct Verification {
    /// What of the generation went unverified, each with the reason; empty when the sandbox
    /// verified it, or it had nothing to verify.
    uncompared: Vec<String>,
    /// How many times the sanitizer opened a model to verify the generation
    /// ([`sanitizer::VerifyOutcome::opens`]).
    opens: u64,
}

/// Formats a cross-epoch sanitizer refusal identically for both overlapped (`start::start`) and
/// post-start (`MainProcess::succeeded`) epoch update verification paths.
pub(crate) fn format_succession_refusal(
    predecessor: u64,
    metrics: &sanitizer::GateMetrics,
    reason: &str,
    reordered: Option<&str>,
) -> String {
    let (worst_step, step_difference) = metrics
        .worst_step
        .as_ref()
        .map_or(("", 0.0), |(_, label, difference)| {
            (label.as_str(), *difference)
        });
    let layouts = reordered.map_or_else(String::new, |reordered| format!("; {reordered}"));
    format!(
        "the sanitizer refused the epoch update's target against epoch {predecessor}: \
         {reason}; replay step {worst_step} differed most, by {step_difference} \
         (d_max={}, max_bound={}, d_mean={}, mean_bound={}, eps_nat_max={}, \
         eps_nat_mean={}, poison_tampered_bytes={}, non_finite_rows={}){layouts}",
        metrics.d_max,
        metrics.max_bound,
        metrics.d_mean,
        metrics.mean_bound,
        metrics.eps_nat_max,
        metrics.eps_nat_mean,
        metrics.poison_tampered_bytes,
        metrics.non_finite_rows
    )
}

/// Judges a generation the sanitizer passed by the controllers the serving generation's
/// packages of `serving` register, asked as the update prepares with the sanitizer's metrics of
/// `outcome` lent as the series `comparison.*` ([`COMPARISON_SERIES`]): one that answers the
/// kept side's options abandons the generation.
///
/// # Errors
///
/// A module that does not build, a controller runtime that does not open, or a controller that
/// keeps the kept side.
fn judge(
    serving: &proto::config::GraphOptions,
    config: &proto::config::EngineConfig,
    outcome: &sanitizer::VerifyOutcome,
) -> Result<()> {
    let built = crate::package::module(&serving.builtins)
        .map_err(|error| anyhow::anyhow!("building builtins for controller: {error}"))?;
    let package = serving
        .package
        .as_ref()
        .map(crate::package::module)
        .transpose()
        .map_err(|error| anyhow::anyhow!("building package for controller: {error}"))?;
    let mut host =
        controllers::ControllerHost::open(&built, package.as_ref()).map_err(anyhow::Error::msg)?;
    let target = controllers::engine_options(config);
    let mut kept = target.clone();
    kept.extra
        .insert("trial.side".to_owned(), "kept".to_owned());
    let series: BTreeMap<String, controllers::SeriesReadings> = comparison_series(outcome)
        .into_iter()
        .map(|(name, value)| {
            (
                name.to_owned(),
                controllers::SeriesReadings::from_samples(&[value]),
            )
        })
        .collect();
    // The readings are lent as observed now: the phase the controllers judge begins and is
    // read at this instant of the base's clock.
    let now_ns = registry::clock::now();
    let context = controllers::ControllerContext {
        trial: Some(hlse::controller::Trial {
            kept: kept.clone(),
            since: hlse::time::Instant::from_nanos(now_ns),
            phase: hlse::controller::TrialPhase::Preparing,
        }),
        now_ns,
        series,
        events: Vec::new(),
    };
    // Any controller that answers the kept side's options abandons the generation.
    let tuned = host.tune(&target, context, controllers::Asked::Every);
    if let Some(name) = tuned.keeping(&kept) {
        bail!(
            "controller `{name}` abandoned preparation: comparison.max_relative_diff={}",
            outcome.metrics.l_inf
        );
    }
    Ok(())
}

/// The series a preparation's controllers read of the sanitizer's outcome, by name.
const COMPARISON_SERIES: [&str; 8] = [
    "comparison.max_relative_diff",
    "comparison.js_mean",
    "comparison.js_max",
    "comparison.l1_mean",
    "comparison.eps_nat_mean",
    "comparison.eps_nat_max",
    "comparison.max_op_diff",
    "comparison.draft_mismatches",
];

/// The readings of [`COMPARISON_SERIES`] in `outcome`, in order; `comparison.max_op_diff` is
/// zero when no post-rejection offline per-operator diagnostic ran.
fn comparison_series(outcome: &sanitizer::VerifyOutcome) -> [(&'static str, f64); 8] {
    let metrics = &outcome.metrics;
    let values = [
        metrics.l_inf,
        metrics.d_mean,
        metrics.d_max,
        metrics.l1_mean,
        metrics.eps_nat_mean,
        metrics.eps_nat_max,
        outcome.operator.as_ref().map_or(0.0, |check| check.largest),
        metrics.draft_mismatches as f64,
    ];
    std::array::from_fn(|index| (COMPARISON_SERIES[index], values[index]))
}

/// Closes a `Model::forward` probe span of each side of a verified generation, when a probe
/// attaches to it: the tokens the candidate chose at each probe row, with the reference the
/// serving generation chose, which the probe compares (`agreement`).
fn agreement(outcome: &sanitizer::VerifyOutcome) {
    const MODEL_FORWARD: &str = "Model::forward";
    if !crate::probes::attached(MODEL_FORWARD) {
        return;
    }
    let end = registry::clock::now();
    let start = end.saturating_sub(outcome.forward_ms.saturating_mul(1_000_000));
    let function = || hlse::probe::Function::new(MODEL_FORWARD, false);

    let mut reference = registry::Closed::new(function(), start, end, 0);
    reference.tokens = outcome.baseline_chosen.clone();
    reference.candidates = outcome.baseline_candidates.clone();
    let mut candidate = registry::Closed::new(function(), start, end, 0);
    candidate.tokens = outcome.chosen.clone();
    candidate.candidates = outcome.candidates.clone();
    candidate.reference = Some(Box::new(reference));
    crate::probes::close(candidate);
}

#[cfg(test)]
mod tests;
