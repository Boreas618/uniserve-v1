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
//! A job implements [`jobs::Job`]: it runs on its declared [`jobs::Lane`] off the control thread
//! and applies its typed [`jobs::Job::Output`] on [`MainProcess`] when it ends. The operations
//! thread (`Lane::Serial`) runs, one at a time and in order, every job that pauses the schedulers
//! or changes the ranks' device memory (a switch, a commit, a rollback, sleep and wake, a flush,
//! an expert commit, making room, growing, the release after a `Shrunk`, the start and the end of
//! a drain), so two pause sequences never interleave; while the engine drains the control thread
//! starts none that pauses the schedulers, since a `Resume` ends a drain as well as a pause
//! (`Lifecycle::boundary_refusal`). A job beside the batches (a preparation, an adapter, a
//! profiling change, a drain's wait, an attach) runs on a thread of its own (`Lane::Detached`),
//! while high-rate inference, observability, and query RPCs run on persistent pools
//! (`Lane::WorkPool`, `Lane::AdminPool`, `Lane::QueryPool`). The job functions are `generation`,
//! `epoch` and `operations`, which read the engine's parts and never this thread's state.
//!
//! The control thread and the request interface are library code: [`serve`] runs them over two
//! given connections and a [`Start`], the function that builds the [`Engine`]. The binary's
//! start loads ranks and opens a session with the node's Storage Server; a test's builds fakes,
//! and everything above that seam is the same code.
pub(in crate::process) mod daemon;
pub(crate) mod host;
pub(crate) mod jobs;
pub(in crate::process) mod lifecycle;
pub(in crate::process) mod program;
pub(in crate::process) mod reports;

pub use host::run_host;

use std::collections::{BTreeMap, HashMap, VecDeque};
use std::num::NonZeroU32;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64};
use std::time::Instant;

use anyhow::{Context as _, Result, bail};
use crossbeam_channel::{Receiver, Select, Sender};
use proto::config::{EngineArgs, Tuning};
use proto::request::wire::{self, engine_command, from_engine};
use proto::request::{ArtifactMedia, RequestId};
use service::Connection;

use crate::batch::Numerics;
use crate::executor::messages::RankOperation;
use crate::executor::peers::Liveness;
use crate::scheduler::Output;
use crate::worker::watchdog::Watchdog;

use daemon::connect;
use jobs::{Job, JobQueue, Lane, OperatedJob, SilentJob};
use lifecycle::{Lifecycle, Update};
use reports::{starting, weight_reports};

use super::ingress::requests::RequestStream;
use super::ingress::{HandlerPool, IngressAnswer, chat, egress, router};
use super::sanitizer;
use super::topology::ranks;
use super::topology::start::{self, Engine};
use super::updates::{Prepared, Shaped, controllers, epoch, generation, operations};

/// Builds the started epoch from the launch: the binary's rank start, or a test's fakes. It
/// runs on a thread of its own while the control thread serves.
pub type Start = Box<dyn FnOnce(&EngineArgs) -> Result<Engine> + Send>;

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

/// Runs the main process `launch` describes inside an `EngineHost` without a `--host-control`
/// socket, until its daemon commands it down or its epoch fails.
///
/// # Errors
///
/// When the launch is refused, or the daemon refuses the process or its
/// claim. A process whose epoch fails or loses a peer exits with status 1 without its orderly
/// close: a device or a collective may hold every rank.
pub fn run(launch: EngineArgs) -> Result<()> {
    host::run_host(launch, None)
}

/// Runs one logical `EpochSlot` inside a resident `EngineHost`, returning its terminal
/// [`host::SlotDone`] outcome to the host event loop.
///
/// Connects (or reuses pre-connected) daemon request and process interfaces, runs the claim
/// handshake, enters an isolated [`host::SlotContext`] binding `source_scope`, `runtime`, and this
/// slot's [`egress::Relay`], and drives [`MainProcess::serve`] to completion.
pub(super) fn run_slot(
    launch: EngineArgs,
    preconnected: (Option<Connection>, Option<Connection>),
    mut slot_ctx: host::SlotContext,
    inbox: (Sender<Input>, Receiver<Input>),
    shutting_down: Arc<std::sync::atomic::AtomicBool>,
) -> host::SlotDone {
    let engine_id = launch.engine;
    let epoch = launch.epoch;
    slot_ctx.egress = None;
    let _base_ctx = slot_ctx.enter();

    let (req_conn, proc_conn) = preconnected;
    let mut requests = match req_conn {
        Some(conn) => conn,
        None => match launch
            .requests
            .parse()
            .map_err(std::io::Error::from)
            .and_then(|endpoint| Connection::connect(&endpoint))
            .with_context(|| format!("connecting to the daemon's requests at {}", launch.requests))
        {
            Ok(conn) => conn,
            Err(error) => {
                return host::SlotDone {
                    engine: engine_id,
                    epoch,
                    code: 1,
                    reason: format!("{error:#}"),
                    sticky_fault: false,
                    wedged_engine: None,
                };
            }
        },
    };
    let (window, agreed) = match connect(&mut requests, &launch) {
        Ok(pair) => pair,
        Err(error) => {
            return host::SlotDone {
                engine: engine_id,
                epoch,
                code: 1,
                reason: format!("{error:#}"),
                sticky_fault: false,
                wedged_engine: None,
            };
        }
    };
    tracing::info!(
        engine = engine_id,
        epoch,
        version = agreed.0,
        "the daemon serves this engine slot in its version of the engine interface"
    );

    // What fails before the control thread runs is said on the request interface: the daemon
    // waits for the state a start ends in, and a connection that closes says only that it went.
    let claimed = check(&launch).and_then(|()| {
        let mut process = match proc_conn {
            Some(conn) => conn,
            None => launch
                .processes
                .parse()
                .map_err(std::io::Error::from)
                .and_then(|endpoint| Connection::connect(&endpoint))
                .with_context(|| {
                    format!(
                        "connecting to the daemon's processes at {}",
                        launch.processes
                    )
                })?,
        };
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
            return host::SlotDone {
                engine: engine_id,
                epoch,
                code: 1,
                reason: format!("{error:#}"),
                sticky_fault: false,
                wedged_engine: None,
            };
        }
    };

    let mut main =
        match MainProcess::new_with_inbox(requests, window, agreed, process, launch, inbox) {
            Ok(main) => main,
            Err(error) => {
                return host::SlotDone {
                    engine: engine_id,
                    epoch,
                    code: 1,
                    reason: format!("{error:#}"),
                    sticky_fault: false,
                    wedged_engine: None,
                };
            }
        };
    // Bind this slot's outbound egress relay alongside its isolated source scope and host context.
    slot_ctx.egress = Some(Arc::clone(&main.egress_relay));
    let _slot_ctx = slot_ctx.enter();
    main.storage = Some(storage.clone());
    let lost = main.link_closed();
    let start_store = Arc::clone(&main.store);
    let start_egress: Arc<dyn registry::Egress> =
        Arc::clone(&main.egress_relay) as Arc<dyn registry::Egress>;
    let start: Start = Box::new(move |launch| {
        let slot_ctx = host::SlotContext::current();
        // Load the schedule wasm module on a background thread while the ranks initialize their
        // communicators, profile models, and warm up graphs so schedule instantiation adds zero
        // wall-clock startup latency.
        let builtins = launch.engine_config.builtins.clone();
        let package = launch.engine_config.package.clone();
        let schedule_ctx = slot_ctx.clone();
        let schedule = std::thread::Builder::new()
            .name("engine-schedule-load".to_owned())
            .spawn(move || {
                let _ctx = schedule_ctx.enter();
                generation::schedule(&builtins, package.as_ref())
            })
            .context("starting schedule module load")?;
        // The packages' device slices, which a module built without them builds on demand, are
        // built beside the ranks' start too: only the schedulers' keys wait for them.
        let builtins = launch.engine_config.builtins.clone();
        let package = launch.engine_config.package.clone();
        let slices_ctx = slot_ctx;
        let slices = std::thread::Builder::new()
            .name("engine-slices".to_owned())
            .spawn(move || {
                let _ctx = slices_ctx.enter();
                crate::modules::slices(&builtins, package.as_ref())
                    .context("building the packages' device slices")
            })
            .context("starting the device slices' build")?;
        let liveness = Liveness::with_shutdown(lost, Arc::clone(&shutting_down));

        start::start(
            launch,
            &storage,
            (schedule, slices),
            liveness,
            (Arc::clone(&start_store), Arc::clone(&start_egress)),
        )
    });

    match main.serve(start, filed) {
        Ok(()) => {
            tracing::info!(engine = engine_id, epoch, "epoch slot shut down cleanly");
            host::SlotDone {
                engine: engine_id,
                epoch,
                code: 0,
                reason: String::new(),
                sticky_fault: false,
                wedged_engine: None,
            }
        }
        Err(failed) => {
            let reason = format!("{:#}", failed.error);
            let sticky_fault = failed.sticky_fault || failed.engine.is_some();
            tracing::error!(
                engine = engine_id,
                epoch,
                sticky_fault,
                %reason,
                "epoch slot failed"
            );
            host::SlotDone {
                engine: engine_id,
                epoch,
                code: 1,
                reason,
                sticky_fault,
                wedged_engine: failed.engine,
            }
        }
    }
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
    /// Whether this failure observed a sticky device fault requiring immediate host process exit.
    pub sticky_fault: bool,
}

/// A failure that holds no epoch: one before the control thread or the start ran, or of the
/// orderly close, which consumed the epoch.
impl From<anyhow::Error> for Failed {
    fn from(error: anyhow::Error) -> Self {
        Self {
            error,
            engine: None,
            sticky_fault: false,
        }
    }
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
    pub(in crate::process) inbox: (Sender<Input>, Receiver<Input>),
    /// Background job dispatcher owning the serialized operations lane, persistent RPC/admin/query
    /// pools, and completion channel watched by `MainProcess::serve`.
    pub(in crate::process) jobs: JobQueue,
    /// The write half of each daemon front's request connection, by front: the launching
    /// daemon's first, then each that attached; `None` once it closed.
    pub(in crate::process) fronts: Vec<Option<Connection>>,
    /// The event window each front stated in its welcome, by front: a request it submits is sent
    /// no more events ahead of its consumption reports.
    pub(in crate::process) windows: Vec<NonZeroU32>,
    /// The version of the engine interface this process speaks on every link: the one its
    /// request link agreed on, which every daemon it attaches to serves it in.
    pub(in crate::process) agreed: proto::Version,
    /// The write half of the process interface, shared with the packages' outbound connection
    /// asks ([`egress::Relay`]); `None` once the daemon closed it.
    pub(in crate::process) process: egress::ProcessLink,
    /// Generation id of the active process interface reader, incremented when a leader handover
    /// attaches a new process link so closing the superseded link does not clear `process`.
    pub(in crate::process) process_link: u64,
    /// Outbound egress relay shared with every process-link command reader.
    pub(in crate::process) egress_relay: Arc<egress::Relay>,
    pub(in crate::process) store: Arc<crate::stats::Store>,
    /// Keeps this epoch slot's egress relay registered in the process-wide egress multiplexer
    /// until the slot shuts down.
    pub(in crate::process) _egress_registration: egress::EgressRegistration,
    /// Reader threads owned by this process (request fronts and process links), joined on clean
    /// exit after their sockets are shut down.
    pub(in crate::process) readers: Vec<std::thread::JoinHandle<()>>,
    pub(in crate::process) launch: EngineArgs,
    pub(in crate::process) lifecycle: Lifecycle,
    pub(in crate::process) update: Update,
    /// The number of the daemon's update the generation update in flight (`update`) is for, which
    /// every report of it names (`proto::UPDATE_TAGS`); the last such update once none is in
    /// flight.
    pub(in crate::process) updating: u64,
    /// The generation that executes; the one a trial keeps, once a switch took effect; and what a
    /// preparation made ready.
    pub(in crate::process) generation: u64,
    /// The highest generation number the engine prepared or executes: a `Prepare` of a number not
    /// above it is refused, so no number names two generations on this engine.
    pub(in crate::process) numbered: u64,
    pub(in crate::process) kept: Option<u64>,
    pub(in crate::process) prepared: Option<Prepared>,
    /// The next update's `Prepare`, which arrived while the commit in flight still released the
    /// generation its trial kept (`Update::Committing`): taken once that commit ended
    /// ([`MainProcess::end_commit`]).
    pub(in crate::process) waiting_prepare: Option<proto::process::Prepare>,
    /// The graph options the executing generation's graphs are captured for, and those a trial
    /// of a generation of other options keeps, with the bounds they held the engine to.
    pub(in crate::process) options: proto::config::GraphOptions,
    pub(in crate::process) kept_options: Option<Shaped>,
    /// What the generation a trial keeps computes with, which its rollback keys the schedulers'
    /// blocks by again (`Engine::numerics` holds the executing generation's).
    pub(in crate::process) kept_numerics: Option<Numerics>,
    /// The kernel sources of the generation switched to on trial, which the slot scope takes once
    /// it commits (`crate::modules::kernels::set_slot_sources`).
    pub(in crate::process) trial_sources: Option<Arc<ops::compute::Sources>>,
    /// The switch of the trial's buckets after its hottest group, which goes on while the
    /// generation is on trial ([`generation::Switching`]): the commit waits for it, and a
    /// rollback stops it.
    pub(in crate::process) switching: Option<generation::Switching>,
    /// The started epoch; `None` while starting.
    pub(in crate::process) engine: Option<Engine>,
    /// The admitted requests' streams, by the engine's identity of each request.
    pub(in crate::process) streams: HashMap<RequestId, RequestStream>,
    /// Recently completed requests' event journals retained across a daemon `execve` handoff
    /// (and any rollback `execve`) so a `Takeover` arriving after the terminal event left the
    /// old front still replays every unconsumed token and the terminal event cleanly.
    pub(in crate::process) finished: HashMap<RequestId, RequestStream>,
    /// Insertion order of `finished`, bounded so completed journals never grow without bound.
    pub(in crate::process) finished_order: VecDeque<RequestId>,
    /// The engine's identity of each admitted request, by its stream's front and the identity
    /// that front gives it: each front numbers its own requests.
    pub(in crate::process) named: HashMap<(usize, RequestId), RequestId>,
    /// The engine identity the next admitted request takes, and the identity the next choice
    /// that `HandleBytes` lowers names its probe spans by: one sequence, so no two collide.
    pub(in crate::process) next_request: Arc<AtomicU64>,
    /// The requests the pause gate holds, in arrival order, each with its front and the media of
    /// its conditions.
    pub(in crate::process) held: VecDeque<(usize, wire::Request, Vec<Arc<proto::MappedMedia>>)>,
    pub(in crate::process) paused: bool,
    /// Whether requests carried from another epoch compute their state again
    /// (`Promote.recompute`).
    pub(in crate::process) recompute: bool,
    /// Whether admission opened once and the serving path's warm-up ran.
    pub(in crate::process) warmed: bool,
    /// A grow that arrived while the engine could not apply it (`lifecycle::grow`): during its
    /// start, while it is parked, or during a drain; applied once a promotion makes the engine
    /// serve.
    pub(in crate::process) grow: bool,
    /// Whether an incremental self-requeueing `GrowRoundJob` chain is currently running on the
    /// serial operations queue.
    pub(in crate::process) grow_in_flight: bool,
    /// Whether another `Grow` command arrived while `grow_in_flight` was active and should start a
    /// fresh round-1 pass once the current chain yields/ends. Shared with the active
    /// `GrowRoundJob` so a pending retrigger continues directly without transiently clearing
    /// `Message::Growing` on the schedulers.
    pub(in crate::process) grow_retrigger: Arc<AtomicBool>,
    /// Last idle-gate value pushed to workers' background cold-capture threads (`None` before the
    /// first sync once `engine` is installed).
    pub(in crate::process) cold_capture_allowed: Option<bool>,
    /// Predecessor epoch whose retirement triggers a `Message::Relist` on every scheduler so
    /// shared-region blocks published during the predecessor's drain become visible.
    pub(in crate::process) relist_predecessor: Arc<std::sync::Mutex<Option<u64>>>,
    /// When the last promotion opened admission (`open_admission`), until the opening ended:
    /// the start of the admission pause `opened` states.
    pub(in crate::process) promoted: Option<Instant>,
    /// What readying the start for its promotion took, while the start that parked is readied
    /// and not yet promoted ([`epoch::ready_promotion`]): its promotion resizes and admits alone.
    pub(in crate::process) readied: Option<epoch::Opening>,
    pub(in crate::process) watchdog: Watchdog,
    /// The metrics' running sums since the start, and each scheduler's lifetime counts as its
    /// last statistics stated them (steps, batches, schedule calls).
    pub(in crate::process) metrics: wire::Metrics,
    pub(in crate::process) lifetime: Vec<[u64; 3]>,
    pub(in crate::process) next_metrics: Instant,
    /// The step values this control thread last took from the engine's snapshot
    /// ([`MainProcess::retune`]).
    pub(in crate::process) tuned: Option<Arc<Tuning>>,
    /// What the engine last announced it serves, which an attaching daemon is told.
    pub(in crate::process) announced: Option<wire::EngineInfo>,
    /// Per-GPU bytes reported by `PrepareExperts`, shrunk from the KV tail before `StartExperts`.
    pub(in crate::process) prepared_experts: BTreeMap<[u8; 16], u64>,
    /// Engine-hosted wasm protocol `Handler` pool (inference pool + isolated `/metrics`/`/admin`
    /// host), lazily instantiated over `hlse-builtins` and the deployment's module.
    pub(in crate::process) handlers: Arc<HandlerPool>,
    /// The handlers waiting for what they asked the daemon (the rows of a `wire::Fetch`, the
    /// media of a `wire::FetchMedia`), by the id of the command whose response was their ask,
    /// each with the front the answer comes from: a `FetchResponse` or `MediaFetched` naming that
    /// id resumes the handler, and the front's close fails it.
    #[expect(
        clippy::type_complexity,
        reason = "each waiting handler's front and the channel its answer arrives on, by command id"
    )]
    pub(in crate::process) fetches:
        Arc<std::sync::Mutex<HashMap<u64, (usize, Sender<IngressAnswer>)>>>,
    /// Engine-hosted wasm `Controller` runtime, lazily opened over
    /// `hlse-builtins` and the deployment's module when `TuneControllers` arrives.
    pub(in crate::process) controller: Arc<std::sync::Mutex<Option<controllers::ControllerHost>>>,
    /// Engine-hosted wasm `Schedule::pick` replica router.
    pub(in crate::process) router: Arc<std::sync::Mutex<router::Router>>,
    /// The program the last program swap replaced, prepared again beside serving and kept so
    /// that a swap back to it (an operator's undo, or the update's own restore) takes it at the
    /// next step with nothing to build, compile or instantiate. Dropped by any other change.
    pub(in crate::process) kept_program: Option<Box<reports::ProgramReady>>,
    /// The changes of what the engine executes so far, program swaps and generations' starts:
    /// a program kept for a swap back is of the change it was kept at, and none after it.
    pub(in crate::process) changes: u64,
    /// The checkpoint's tokenizer, chat template renderer, image processor and output parser for
    /// `HandleBytes` / `FormatEvents` chat requests, loaded as the process is made, before it
    /// serves any request ([`chat::ChatEngine::of`]).
    pub(in crate::process) chat: Arc<chat::ChatEngine>,
    /// The predecessor's processor modules when its SDK ABI identity did not match this engine's
    /// (`PredecessorModules::Incompatible`): skipped during start precompilation, and used by
    /// `FormatEvents` to immediately switch legacy pre-fix continuation sessions onto this
    /// engine's own already-loaded processor.
    pub(in crate::process) incompatible_predecessor: Option<crate::package::processor::Modules>,
    /// The Storage Server the engine's ranks map their storage from, which its shadow sandbox
    /// maps the serving weights from too.
    pub(in crate::process) storage: Option<crate::storage::client::StorageLaunch>,
    /// The engine's colocated sanitizer, which verifies every generation update before the
    /// engine prepares it (`sanitizer`); `None` before the engine serves, and for an engine of
    /// ranks on a peer or media-only deployments. Hold/run/parked invariants are owned by
    /// [`hlse_core::updater::sanitizer::SanitizerMachine`] inside `Sanitizer`.
    pub(in crate::process) sanitizer: Option<Arc<sanitizer::Sanitizer>>,
    /// What an epoch update's target could not compare with the epoch it succeeds, with the
    /// reason, which its `Parked` report states (`shadowed`); empty once its sandbox judged it,
    /// and for any other start.
    pub(in crate::process) succession_uncompared: Vec<String>,
    /// Cached end-sorted span snapshots so multi-page `ReadSpans` queries do not re-read rings or
    /// chase newly appended spans on every page.
    pub(in crate::process) span_pager: Arc<std::sync::Mutex<service::span::Pager>>,
    /// Background watcher polling the head Storage Server connection for unsolicited
    /// `Event::Reclaim` / `Event::LiftReclaim` messages.
    pub(in crate::process) reclaim_watch: Option<operations::reclaim::ReclaimWatch>,
    /// Tracks active GPU reclaim pressure and temporary switch-time host regions attached while
    /// `host_tier = false`.
    pub(in crate::process) switch_host: Arc<std::sync::Mutex<operations::reclaim::SwitchHostState>>,
    /// Why the control thread ends: a shutdown or the daemon gone (`Ok`), or a failure.
    pub(in crate::process) ending: Option<Result<()>>,
    /// Whether the supervising daemon ended this process with `SIGTERM`: its requests then leave
    /// as lost ([`MainProcess::end`]), for the daemon to continue elsewhere.
    pub(in crate::process) terminated: bool,
    /// Whether this slot observed a sticky device fault (`Input::Faulted` / `FaultKind::Device`).
    pub(in crate::process) sticky_fault: bool,
}

impl MainProcess {
    /// The control thread over `requests` and `process`, its readers and its operations thread
    /// started.
    pub(in crate::process) fn new(
        requests: Connection,
        window: NonZeroU32,
        agreed: proto::Version,
        process: Connection,
        launch: EngineArgs,
    ) -> Result<Self> {
        let inbox = crossbeam_channel::unbounded();
        Self::new_with_inbox(requests, window, agreed, process, launch, inbox)
    }

    /// Constructs the control thread over an externally owned `inbox` channel (allowing
    /// [`host::run_host`] to route `ToHost::StopEpoch` / `SIGTERM` directly to this slot).
    pub(in crate::process) fn new_with_inbox(
        requests: Connection,
        window: NonZeroU32,
        agreed: proto::Version,
        process: Connection,
        launch: EngineArgs,
        inbox: (Sender<Input>, Receiver<Input>),
    ) -> Result<Self> {
        let front = requests
            .writer()
            .context("a write half of the request connection")?;
        let writer = process
            .writer()
            .context("a write half of the process interface")?;
        let writer = egress::ProcessLink::new(writer)
            .context("starting the process interface writer thread")?;
        let relay = Arc::new(egress::Relay::new(writer.clone(), agreed));
        let egress_registration = egress::register(Arc::clone(&relay));
        let readers = vec![
            daemon::read_requests(0, requests, inbox.0.clone())?,
            daemon::read_commands(0, process, inbox.0.clone(), Arc::clone(&relay))?,
        ];

        let mut job_ctx = host::SlotContext::current();
        job_ctx.egress = Some(Arc::clone(&relay));
        let jobs = JobQueue::with_context(job_ctx)?;

        let report_period = launch.engine_config.worker.report_period;
        let options = launch.engine_config.graph_options();

        let store = Arc::new(crate::stats::Store::new());
        let egress: Arc<dyn registry::Egress> = Arc::clone(&relay) as Arc<dyn registry::Egress>;
        // The chat engine is loaded before the control thread serves anything, so no request's
        // handling reads the tokenizer: the first response an epoch update's target formats is a
        // migrated request's, on the client's stream.
        let chat = Arc::new(chat::ChatEngine::of(
            &launch.engine_config,
            Arc::clone(&store),
            Arc::clone(&egress),
        ));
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
            jobs,
            fronts: vec![Some(front)],
            windows: vec![window],
            agreed,
            process: writer,
            process_link: 0,
            egress_relay: relay,
            store: Arc::clone(&store),
            _egress_registration: egress_registration,
            readers,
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
            grow_in_flight: false,
            grow_retrigger: Arc::new(AtomicBool::new(false)),
            cold_capture_allowed: None,
            relist_predecessor: Arc::new(std::sync::Mutex::new(None)),
            promoted: None,
            readied: None,
            metrics: wire::Metrics::default(),
            lifetime: Vec::new(),
            next_metrics: Instant::now() + report_period,
            tuned: None,
            announced: None,
            prepared_experts: BTreeMap::new(),
            handlers: Arc::new(HandlerPool::new(Arc::clone(&store), Arc::clone(&egress))),
            fetches: Arc::default(),
            controller: Arc::new(std::sync::Mutex::new(None)),
            router: Arc::new(std::sync::Mutex::new(router::Router::new(store, egress))),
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
            sticky_fault: false,
        })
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
        self.jobs
            .submit(StartJob {
                start,
                launch,
                chat,
                predecessor,
            })
            .map_err(|(_, reason)| anyhow::anyhow!("starting the rank start's thread: {reason}"))?;
        for command in filed {
            self.command(command);
        }

        // Clone static channel handles and pre-allocate select/watchdog buffers once outside the
        // control loop so steady-state event handling performs zero heap allocations per turn.
        let inbox = self.inbox.1.clone();
        let completed = self.jobs.completions();
        let mut outputs: Vec<Receiver<Output>> = Vec::new();
        let mut in_flight: Vec<Option<(Instant, Option<crate::batch::BatchId>)>> = Vec::new();

        loop {
            self.retune();
            if let Some(ending) = self.ending.take() {
                return self.end(ending);
            }

            // Sleep until the earliest stall deadline or the metrics second.
            self.fill_in_flight(&mut in_flight);
            let deadline = self
                .watchdog
                .deadline(&in_flight)
                .unwrap_or(self.next_metrics)
                .min(self.next_metrics);
            self.fill_outputs(&mut outputs);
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
                        if let Ok(done) = ready.recv(&completed) {
                            done.apply(&mut self);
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
            self.watch(Instant::now(), &mut in_flight);
        }
    }

    /// Applies one input of the inbox.
    pub(in crate::process) fn input(&mut self, input: Input) {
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
                    self.process.close();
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
                if let Some(liveness) = self
                    .engine
                    .as_ref()
                    .and_then(|engine| engine.liveness.as_ref())
                {
                    liveness.begin_shutdown();
                }
                self.terminated = true;
                self.ending.get_or_insert(Ok(()));
            }
            Input::LinkClosed(reason) => {
                let liveness = self
                    .engine
                    .as_ref()
                    .and_then(|engine| engine.liveness.as_ref());
                if self.terminated
                    || self.ending.is_some()
                    || liveness.is_some_and(|liveness| liveness.is_shutting_down())
                {
                    tracing::info!(
                        %reason,
                        "a peer link closed after orderly shutdown began"
                    );
                    return;
                }
                // Cross-host `StopEpoch` skew: the peer received `StopEpoch` first and sent
                // `MainProcessResponse::Closing` while this scheduler epoch was already drained
                // (`Parked`) with every request front closed, awaiting its own `StopEpoch`.
                if liveness.is_some_and(|liveness| liveness.peer_closed_in_order())
                    && self.lifecycle == Lifecycle::Parked
                    && self.fronts.iter().all(Option::is_none)
                {
                    tracing::info!(
                        %reason,
                        "a peer engine closed its link in order while this parked epoch had no \
                         open front"
                    );
                    self.ending.get_or_insert(Ok(()));
                    return;
                }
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
        if !self.process.is_connected() && self.fronts.iter().all(Option::is_none) {
            self.ending.get_or_insert(Ok(()));
        }
    }

    /// Applies one output of scheduler `scheduler`.
    pub(in crate::process) fn output(&mut self, scheduler: usize, output: Output) {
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

    /// Scheduler `scheduler` holds no request (`idle`) or holds one again: syncs background
    /// unplanned cold bucket planning ([`Self::sync_cold_capture_idle`]).
    fn scheduler_idle(&mut self, scheduler: usize, idle: bool) {
        if let Some(thread) = self
            .engine
            .as_mut()
            .and_then(|engine| engine.schedulers.get_mut(scheduler))
        {
            thread.idle = idle;
        }
        self.sync_cold_capture_idle();
    }

    /// Whether every scheduler of the engine holds no request: none waits or runs.
    pub(in crate::process) fn serving_idle(&self) -> bool {
        self.engine
            .as_ref()
            .is_some_and(|engine| engine.schedulers.iter().all(|scheduler| scheduler.idle))
    }

    /// Whether background unplanned cold bucket planning (`ops::plan`) may run on this engine's
    /// capture threads: only while actively [`Lifecycle::Serving`] and idle across all schedulers.
    /// Once the engine enters `Draining`, `Parked`, `Failed`, or `Stopped`, cold capture stays
    /// gated off even after the last draining request leaves so a retiring predecessor never wakes
    /// up to contend for GPUs with its newly promoted successor.
    pub(in crate::process) fn cold_capture_idle(&self) -> bool {
        cold_capture_allowed(self.lifecycle, self.serving_idle())
    }

    /// Pushes [`Self::cold_capture_idle`] to local workers and peers whenever the allowed state
    /// changes after the engine is installed.
    pub(in crate::process) fn sync_cold_capture_idle(&mut self) {
        let Some(engine) = self.engine.as_ref() else {
            return;
        };
        let allowed = self.cold_capture_idle();
        if self.cold_capture_allowed == Some(allowed) {
            return;
        }
        self.cold_capture_allowed = Some(allowed);
        engine.binding.set_serving_idle_local(allowed);
        if !engine.remotes.is_empty() {
            let binding = Arc::clone(&engine.binding);
            self.dispatch(SilentJob::serial(move || {
                binding.set_serving_idle_peers(allowed);
            }));
        }
    }

    /// Populates `buf` with each scheduler's output receiver in order, reusing `buf`'s allocation.
    fn fill_outputs(&self, buf: &mut Vec<Receiver<Output>>) {
        buf.clear();
        if let Some(engine) = self.engine.as_ref() {
            buf.extend(
                engine
                    .schedulers
                    .iter()
                    .map(|scheduler| scheduler.outputs.clone()),
            );
        }
    }

    /// Applies every output the schedulers have sent, before what arrived after them.
    pub(in crate::process) fn outputs_sent(&mut self) {
        let mut outputs = Vec::new();
        self.fill_outputs(&mut outputs);
        for (index, outputs) in outputs.into_iter().enumerate() {
            for output in outputs.try_iter() {
                self.output(index, output);
            }
        }
    }

    /// States the GPU's ledger beside the driver's use on each device of the engine
    /// (`WeightBinding::state_ledger`) once the update that `ended` names has: on the operations
    /// thread, behind every job of the update and the cache's growth back into its room.
    pub(in crate::process) fn state_ledger(&mut self, ended: String) {
        let Some(engine) = self.engine.as_ref() else {
            return;
        };
        let binding = Arc::clone(&engine.binding);
        self.dispatch(SilentJob::serial(move || binding.state_ledger(&ended)));
    }

    /// Dispatches `job` onto its declared [`Lane`], failing the epoch if the lane ended or a
    /// detached worker thread could not start.
    pub(in crate::process) fn dispatch<J: Job>(&mut self, job: J) {
        if let Err((kind, reason)) = self.jobs.submit(job) {
            self.fail(reason.clone(), lifecycle::fault(kind, reason, None));
        }
    }

    /// Writes one frame to front `front`, with the artifact bytes it travels with. A front that
    /// closed reads nothing; its streams wait for a takeover.
    pub(in crate::process) fn send(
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
    pub(in crate::process) fn queue(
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
    pub(in crate::process) fn flush_front(&mut self, front: usize) {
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
    pub(in crate::process) fn end(mut self, ending: Result<()>) -> std::result::Result<(), Failed> {
        // Stop the head reclaim watcher before closing the engine so it releases its weak ref
        // and socket fd cleanly before `Engine::close` tears down the session.
        drop(self.reclaim_watch.take());
        // Only detach temporary switch-time host regions on orderly shutdown: on a failure or
        // sticky device fault, schedulers or workers may be wedged on a GPU/collective, so a
        // blocking pause+detach sequence would deadlock fast exit.
        if ending.is_ok()
            && !self.sticky_fault
            && let Some(engine) = self.engine.as_ref()
            && let Some(head) = engine.head.as_ref()
        {
            let _ = operations::reclaim::detach_switch_host(
                &engine.inboxes(),
                head,
                &engine.binding,
                &self.switch_host,
                true,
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
            // Avoid blocking on a potentially wedged operations thread when unwinding a fault.
            self.jobs.detach();
            self.process.shutdown();
            return Err(Failed {
                error,
                engine: self.engine.take().map(Box::new),
                sticky_fault: self.sticky_fault,
            });
        }

        self.lifecycle = Lifecycle::Stopped;
        self.sync_cold_capture_idle();
        self.refuse_held("the engine shut down");
        if self.terminated {
            self.lose_requests();
        }
        self.metrics();
        // Signal any in-flight trial bucket switcher before closing ranks so it wakes once workers
        // stop, then join its thread cleanly below after `engine.close` finishes.
        if let Some(switching) = self.switching.as_ref() {
            switching.stop();
        }
        // Every scheduler ends the requests it holds as aborted and stops, and their events are
        // written before the engine states that it stopped.
        let closed = self.engine.take().map_or(Ok(()), |engine| {
            engine.close(|_, output| {
                if let Output::Events(events) = output {
                    self.events(events);
                }
            })
        });
        if let Some(switching) = self.switching.take() {
            let _ = switching.finish();
        }
        self.announce(false);
        for connection in self.fronts.iter().flatten() {
            connection.shutdown();
        }
        self.process.shutdown();
        for reader in self.readers.drain(..) {
            let _ = reader.join();
        }
        closed?;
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
                let job = AttachJob {
                    engine: self.launch.engine,
                    deployment: self.launch.deployment.clone(),
                    agreed: self.agreed,
                    requests: attach.requests,
                    process: attach.process,
                };
                if let Err((_, error)) = self.jobs.submit(job) {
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
            Kind::StartExperts(start) => self.start_experts(front, start.id),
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
                self.store.feed(series, registry::clock::now());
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
                self.dispatch(OperatedJob::new(
                    Lane::Serial,
                    front,
                    commit.id,
                    move || {
                        operations::commit_experts(&schedulers, &binding, &order)
                            .map(|reports| Some(weight_reports(reports)))
                    },
                ));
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
                self.dispatch(SilentJob::serial(move || {
                    if let Err(error) = operations::flush(&schedulers) {
                        tracing::warn!(error = %format!("{error:#}"), "a flush failed");
                    }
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
        if let Some(engine) = self.engine.as_ref() {
            engine
                .nvtx_ranges
                .store(tuning.nvtx_ranges, std::sync::atomic::Ordering::Release);
            engine.kernel_records.set(tuning.kernel_records.as_deref());
        }
        self.tuned = Some(tuning);
    }
}

/// Starts the epoch's ranks on a dedicated thread while optionally pre-opening the predecessor
/// processor in parallel.
struct StartJob {
    start: Start,
    launch: EngineArgs,
    chat: Arc<chat::ChatEngine>,
    predecessor: Option<crate::package::processor::Modules>,
}

impl Job for StartJob {
    type Output = Result<Engine>;

    fn lane(&self) -> Lane {
        Lane::Detached("start")
    }

    fn run(self) -> Self::Output {
        let Self {
            start,
            launch,
            chat,
            predecessor,
        } = self;
        std::thread::scope(|scope| {
            if let Some(modules) = &predecessor {
                scope.spawn(|| open_predecessor_processor(&chat, modules));
            }
            start(&launch)
        })
    }

    fn finish(started: Self::Output, proc: &mut MainProcess) {
        proc.started(started);
    }
}

/// Connects to an attaching daemon's optional process socket and request socket on a dedicated
/// thread so slow connects never block operations.
struct AttachJob {
    engine: u64,
    deployment: String,
    agreed: proto::Version,
    requests: String,
    process: String,
}

impl Job for AttachJob {
    type Output = (
        String,
        Result<(Connection, NonZeroU32)>,
        Option<Result<Connection>>,
    );

    fn lane(&self) -> Lane {
        Lane::Detached("attach")
    }

    fn run(self) -> Self::Output {
        let process = (!self.process.is_empty()).then(|| {
            daemon::attach_process(&self.process, &self.deployment, self.engine, self.agreed)
        });
        let attached = match &process {
            Some(Err(error)) => Err(anyhow::anyhow!(
                "process socket attach failed before request attach: {error:#}"
            )),
            _ => daemon::attach(&self.requests, self.engine, self.agreed),
        };
        (self.requests, attached, process)
    }

    fn finish((address, result, process): Self::Output, proc: &mut MainProcess) {
        proc.attached(&address, result, process);
    }
}

/// Pure gate deciding whether background unplanned cold bucket planning (`ops::plan`) may run
/// given the process lifecycle and scheduler idle state.
fn cold_capture_allowed(lifecycle: Lifecycle, serving_idle: bool) -> bool {
    lifecycle == Lifecycle::Serving && serving_idle
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cold_capture_is_only_allowed_while_actively_serving_and_idle() {
        assert!(cold_capture_allowed(Lifecycle::Serving, true));
        assert!(!cold_capture_allowed(Lifecycle::Serving, false));
        assert!(!cold_capture_allowed(Lifecycle::Starting, true));
        assert!(!cold_capture_allowed(Lifecycle::Parked, true));
        assert!(!cold_capture_allowed(
            Lifecycle::Draining {
                serves_again: false,
            },
            true
        ));
        assert!(!cold_capture_allowed(
            Lifecycle::Draining { serves_again: true },
            true
        ));
        assert!(!cold_capture_allowed(Lifecycle::Failed, true));
        assert!(!cold_capture_allowed(Lifecycle::Stopped, true));
    }

    #[test]
    fn end_cleanly_joins_readers_and_shuts_down_links() {
        let (engine_requests, daemon_requests) = std::os::unix::net::UnixStream::pair().unwrap();
        let (engine_process, _daemon_process) = std::os::unix::net::UnixStream::pair().unwrap();
        let main = MainProcess::new(
            Connection::new(engine_requests).unwrap(),
            std::num::NonZeroU32::MIN,
            proto::Version(proto::ENGINE_INTERFACE.newest()),
            Connection::new(engine_process).unwrap(),
            testkit::serving::launch(),
        )
        .unwrap();
        assert_eq!(main.readers.len(), 2);
        assert!(main.end(Ok(())).is_ok(), "clean end succeeds");

        let mut daemon = Connection::new(daemon_requests).unwrap();
        let frame = daemon
            .recv::<wire::FromEngine>(std::time::Duration::from_secs(1))
            .unwrap()
            .expect("Stopped state announced before closing");
        assert!(matches!(
            frame.kind,
            Some(from_engine::Kind::State(state))
                if state.state == wire::EngineState::Stopped as i32
        ));
    }

    #[test]
    fn end_on_sticky_fault_returns_failed_without_blocking() {
        let (engine_requests, _daemon_requests) = std::os::unix::net::UnixStream::pair().unwrap();
        let (engine_process, _daemon_process) = std::os::unix::net::UnixStream::pair().unwrap();
        let mut main = MainProcess::new(
            Connection::new(engine_requests).unwrap(),
            std::num::NonZeroU32::MIN,
            proto::Version(proto::ENGINE_INTERFACE.newest()),
            Connection::new(engine_process).unwrap(),
            testkit::serving::launch(),
        )
        .unwrap();
        main.sticky_fault = true;
        let failed = main
            .end(Err(anyhow::anyhow!("simulated sticky device fault")))
            .expect_err("fault end returns Err(Failed)");
        assert!(failed.sticky_fault);
        assert!(
            failed
                .error
                .to_string()
                .contains("simulated sticky device fault")
        );
    }
}
