//! A node's main process for one epoch: its control thread.
//!
//! The daemon starts one main process per node and epoch from the epoch's launch file, and
//! [`run`] serves it until the daemon commands it down, it loses its daemon, or the epoch fails.
//! The control thread is [`EpochLoop`]: it holds where the engine is ([`lifecycle`]), the
//! requests and their streams ([`requests`]), and the started epoch ([`Engine`]), and it blocks
//! in one place: a `Select` over its inbox and every scheduler's outputs, until the earliest of
//! the watchdog's deadline and the next metrics second ([`EpochLoop::serve`]). Nothing reaches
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
//! and applies its typed [`jobs::Job::Output`] on [`EpochLoop`] when it ends. The operations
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
pub(in crate::process) mod account;
pub(crate) mod collective_lease;
pub(in crate::process) mod daemon;
pub(crate) mod host;
pub(crate) mod jobs;
pub(in crate::process) mod lifecycle;
pub(in crate::process) mod links;
pub(in crate::process) mod program;
pub(in crate::process) mod reports;
pub(crate) mod sanitizer_slot;
pub(in crate::process) mod telemetry;

use std::collections::BTreeMap;
use std::num::NonZeroU32;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use anyhow::{Context as _, Result, bail};
use crossbeam_channel::{Receiver, Select, Sender};
use proto::config::EngineArgs;
use proto::request::ArtifactMedia;
use proto::request::wire::{self, engine_command, from_engine};
use service::Connection;

use crate::executor::messages::RankOperation;
use crate::executor::peers::Liveness;
use crate::scheduler::Output;

use daemon::connect;
use hlse_core::Machine as _;
use hlse_core::epoch::{EpochControl, EpochInput, EpochOutput};
use host::CancelSignal;
use jobs::{FnJob, Job, JobQueue, Lane, OperatedJob, SilentJob, pool_thread_counts};
use lifecycle::Lifecycle;
use reports::{starting, weight_reports};

use super::ingress::chat;
use super::topology::start::{self, Engine};
use super::updates::{epoch, generation, operations};
use platform::Background;

/// Builds the started epoch from the launch: the binary's rank start, or a test's fakes. It
/// runs on a thread of its own while the control thread serves.
/// The start runs on the epoch's start thread, which lends it its capability of background work:
/// a start loads, maps and captures.
pub type Start = Box<dyn FnOnce(&Background, &EngineArgs) -> Result<Engine> + Send>;

/// Reports startup stage transitions from the rank-start thread back to [`EpochLoop`] and carries
/// a non-blocking cancellation receiver that closes immediately when the epoch ends or cancels.
#[derive(Clone)]
pub(crate) struct StartProgress {
    inbox: Option<Sender<Input>>,
    cancelled: Receiver<()>,
}

impl StartProgress {
    pub(crate) fn new(inbox: Sender<Input>, cancelled: Receiver<()>) -> Self {
        Self {
            inbox: Some(inbox),
            cancelled,
        }
    }

    /// Detached progress handle for standalone unit tests that invoke `start::start` without an
    /// [`EpochLoop`] control thread.
    #[cfg(test)]
    pub(crate) fn detached() -> Self {
        let (_tx, rx) = crossbeam_channel::bounded(0);
        Self {
            inbox: None,
            cancelled: rx,
        }
    }

    /// Announces that startup has entered `stage` so [`EpochLoop`] immediately emits an
    /// `EngineState::Starting` progress frame on every request front.
    pub(crate) fn stage(&self, stage: &'static str) {
        if let Some(inbox) = &self.inbox {
            let _ = inbox.send(Input::StartProgress(stage));
        }
    }

    /// Channel that becomes ready (closed) the moment [`EpochLoop`] cancels or ends startup, so
    /// multi-host startup `Select` waits wake immediately without polling.
    pub(crate) fn cancelled(&self) -> &Receiver<()> {
        &self.cancelled
    }
}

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
    /// The rank-start thread entered startup stage `.0` (`EngineState::Starting` progress).
    StartProgress(&'static str),
    /// The supervising daemon sent `SIGTERM` so this process ends its workers and destroys its
    /// communicators in order before exiting.
    Terminate,
}

/// Runs the main process `launch` describes inside a resident [`host::Process`] without a
/// `--host-control` socket, until its daemon commands it down or its epoch fails.
///
/// # Errors
///
/// When the launch is refused, or the daemon refuses the process or its
/// claim. A process whose epoch fails or loses a peer exits with status 1 without its orderly
/// close: a device or a collective may hold every rank.
pub fn run(launch: EngineArgs) -> Result<()> {
    match host::Process::run_session(launch, None) {
        Ok(()) => Ok(()),
        Err((reason, true, wedged_engine)) => {
            tracing::error!(
                error = %reason,
                "engine process encountered a sticky device or epoch fault"
            );
            service::exit_reason::state(&reason);
            state_shared_memory();
            // Do not drop potentially wedged worker handles on sticky device faults.
            let _ = wedged_engine.map(std::mem::ManuallyDrop::new);
            Err(anyhow::anyhow!(reason))
        }
        Err((reason, false, _)) => Err(anyhow::anyhow!(reason)),
    }
}

/// Runs one logical epoch inside a resident [`host::Process`], returning its terminal
/// [`host::EpochExit`] outcome to the process supervisor loop.
///
/// Connects (or reuses pre-connected) daemon request and process interfaces, runs the claim
/// handshake, enters an isolated [`host::EpochContext`] binding `source_scope`, `cancel`, and
/// `runtime`, and drives [`EpochLoop::serve`] to completion.
pub(super) fn run_epoch(
    background: &Background,
    launch: EngineArgs,
    preconnected: (Option<Connection>, Option<Connection>),
    mut ctx: host::EpochContext,
    inbox: (Sender<Input>, Receiver<Input>),
    cancel: Arc<CancelSignal>,
) -> host::EpochExit {
    let deployment = launch.deployment.clone();
    let engine_id = launch.engine;
    let epoch = launch.epoch;
    ctx.cancel.get_or_insert_with(|| Arc::clone(&cancel));
    let _base_ctx = ctx.enter();
    let _retire_accounting = ctx.retire_accounting_on_drop(background);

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
                return host::EpochExit {
                    deployment,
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
            return host::EpochExit {
                deployment,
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
        "the daemon serves this engine epoch in its version of the engine interface"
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
            let reason = format!("{error:#}");
            let failed = wire::State {
                state: wire::EngineState::Failed as i32,
                info: None,
                error: reason.clone(),
                stage: String::new(),
                fault: Some(wire::Fault {
                    kind: wire::FaultKind::Start as i32,
                    reason: reason.clone(),
                    device: None,
                }),
            };
            let _ = daemon::send(&mut requests, from_engine::Kind::State(failed), None);
            return host::EpochExit {
                deployment,
                engine: engine_id,
                epoch,
                code: 1,
                reason,
                sticky_fault: false,
                wedged_engine: None,
            };
        }
    };

    let mut main = match EpochLoop::new_with_inbox(requests, window, agreed, process, launch, inbox)
    {
        Ok(main) => main,
        Err(error) => {
            return host::EpochExit {
                deployment,
                engine: engine_id,
                epoch,
                code: 1,
                reason: format!("{error:#}"),
                sticky_fault: false,
                wedged_engine: None,
            };
        }
    };
    main.storage.launch = Some(storage.clone());
    let liveness = Arc::clone(&main.peer_liveness);
    let start_store = Arc::clone(&main.telemetry.store);
    let start_egress: Arc<dyn registry::Egress> =
        Arc::clone(&main.links.egress_relay) as Arc<dyn registry::Egress>;
    let start_progress = main.start_progress();
    let start: Start = Box::new(move |background, launch| {
        let ctx = host::EpochContext::current();
        start_progress.stage("loading_schedule");
        // Load the schedule wasm module on a background thread while the ranks initialize their
        // communicators, profile models, and warm up graphs so schedule instantiation adds zero
        // wall-clock startup latency.
        let builtins = Arc::clone(&launch.engine_config.builtins);
        let package = launch.engine_config.package.clone();
        let schedule_ctx = ctx.clone();
        let schedule = std::thread::Builder::new()
            .name("engine-schedule-load".to_owned())
            .spawn(move || {
                let _ctx = schedule_ctx.enter();
                generation::schedule(&builtins, package.as_deref())
            })
            .context("starting schedule module load")?;
        // The packages' device slices, which a module built without them builds on demand, are
        // built beside the ranks' start too: only the schedulers' keys wait for them.
        let builtins = Arc::clone(&launch.engine_config.builtins);
        let package = launch.engine_config.package.clone();
        let slices_ctx = ctx;
        let slices = std::thread::Builder::new()
            .name("engine-slices".to_owned())
            .spawn(move || {
                let _ctx = slices_ctx.enter();
                crate::modules::slices(&builtins, package.as_deref())
                    .context("building the packages' device slices")
            })
            .context("starting the device slices' build")?;

        start::start(
            background,
            launch,
            &storage,
            (schedule, slices),
            liveness,
            (Arc::clone(&start_store), Arc::clone(&start_egress)),
            start_progress,
        )
    });

    let served = main.serve(background, start, filed);
    // Every rank of the epoch is released by now: the epoch's accounting guards retire last.
    host::EpochContext::current().retire_accounting(background);
    match served {
        Ok(()) => {
            tracing::info!(engine = engine_id, epoch, "epoch shut down cleanly");
            host::EpochExit {
                deployment,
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
            if sticky_fault {
                tracing::error!(
                    engine = engine_id,
                    epoch,
                    sticky_fault,
                    %reason,
                    "epoch failed"
                );
            } else {
                tracing::warn!(
                    engine = engine_id,
                    epoch,
                    sticky_fault,
                    %reason,
                    "epoch failed"
                );
            }
            host::EpochExit {
                deployment,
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

/// How the control thread ended when its epoch failed: why, whether the failure is sticky for the
/// hosting process, and any unclosed `Engine` left behind on a sticky/wedged fault.
///
/// On a sticky fault (unrecoverable CUDA error, stalled worker/collective, dead operations lane,
/// unexpected peer loss while active, or sanitizer memory tampering), the started epoch is passed
/// back to the caller instead of being dropped: dropping a wedged worker joins its thread, which
/// would hang process termination, and its storage could still be addressed by GPU work or a peer
/// rank. On a non-sticky failure (such as a candidate sanitizer numerical refusal or start/quota
/// error), `EpochLoop::end` closes the epoch cleanly and leaves `engine` as `None` so sibling
/// epochs inside the resident process continue serving uninterrupted.
pub struct Failed {
    /// Why the epoch failed: the start, a sanitizer refusal, a scheduler, a device, a stall, or a
    /// lost peer.
    pub error: anyhow::Error,
    /// The unclosed started epoch on a sticky/wedged fault; `None` when the epoch failed before
    /// its start ended or closed cleanly during non-sticky teardown.
    pub engine: Option<Box<Engine>>,
    /// Whether this failure observed a sticky device/host/teardown fault requiring immediate
    /// process exit.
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
    // This thread is the epoch's control thread, which holds the capability of the epoch's
    // background work on the thread the platform starts for it.
    platform::background::run(platform::Admission::Immediate, |background| {
        let ctx = host::EpochContext::current().with_accounting_scope();
        let _ctx_guard = ctx.enter();
        let _retire_accounting = ctx.retire_accounting_on_drop(background);
        EpochLoop::new(requests, window, agreed, process, launch)?.serve(
            background,
            start,
            Vec::new(),
        )
    })
}

/// The control thread's state, touched on that thread only.
pub(crate) struct EpochLoop {
    /// The control thread's inbox, and the sender every reader, job and callback is given.
    pub(in crate::process) inbox: (Sender<Input>, Receiver<Input>),
    /// Background job dispatcher owning the serialized operations lane, persistent RPC/admin/query
    /// pools, and completion channel watched by `EpochLoop::serve`.
    pub(in crate::process) jobs: JobQueue,
    pub(in crate::process) launch: EngineArgs,
    /// Shared immutable snapshot of `launch.engine_config`, refreshed whenever `launch.engine_config`
    /// mutates (`sync_engine_config`) so high-rate ingress and routing paths clone an `Arc` instead
    /// of deep-copying the full configuration on every request.
    pub(in crate::process) engine_config: Arc<proto::config::EngineConfig>,
    /// Verified control state machine owning lifecycle, generation/program update state,
    /// promotion/drain generation gating, KV growth coordination, predecessor relist tracking,
    /// and prepared-expert byte accounting.
    pub(in crate::process) control: EpochControl,
    /// The started epoch; `None` while starting.
    pub(in crate::process) engine: Option<Engine>,
    /// Shared peer-link liveness tracker installed before startup begins so peer disconnects during
    /// [`Lifecycle::Starting`] preserve their exact reason and orderly-close state even while
    /// `self.engine` is still `None`.
    pub(in crate::process) peer_liveness: Arc<Liveness>,
    /// Daemon request fronts, process interface link, outbound egress relay, reader threads, and
    /// pending handler fetch waiters.
    pub(in crate::process) links: links::ControlLinks,
    /// Admitted request streams, takeover replay journals, front-to-engine request ids, and
    /// admission pause gate.
    pub(in crate::process) requests: crate::process::ingress::requests::ServingStreams,
    /// Executing/prepared/trial generation state and undo-program retention.
    pub(in crate::process) generations: crate::process::updates::state::GenerationState,
    /// Storage growth, epoch promotion readiness, expert allocation room, reclaim watch, and
    /// temporary switch-host DRAM state.
    pub(in crate::process) storage: crate::process::updates::state::EpochStorage,
    /// Colocated sanitizer handle and uncompared cross-epoch succession notes.
    pub(in crate::process) sanitizer: crate::process::updates::state::SanitizerState,
    /// Stats store, stall watchdog, running metrics aggregation, tuning snapshot, and span pager.
    pub(in crate::process) telemetry: telemetry::Telemetry,
    /// Engine-hosted Wasm/processor runtimes (handlers, controller, router, chat engine).
    pub(in crate::process) services: telemetry::HostServices,
    /// Why the control thread ends: orderly shutdown (`Ok(())`) or epoch failure (`Err`).
    pub(in crate::process) ending: Option<Result<()>>,
    /// Whether the supervising daemon ended this epoch with `SIGTERM`: active requests leave as
    /// lost so the daemon continues them elsewhere.
    pub(in crate::process) terminated: bool,
    /// Whether this epoch observed a sticky fault requiring immediate process termination without
    /// in-process teardown.
    pub(in crate::process) sticky_fault: bool,
    /// Shared event-driven cancellation primitive propagated into `EpochContext` and `Liveness` so
    /// in-flight rank startup and `HostGroup` collectives unwind immediately when `StopEpoch`,
    /// `SIGTERM`, or `Shutdown` arrives.
    pub(in crate::process) cancel: Arc<CancelSignal>,
    /// Resident host [`platform::runtime::DeviceRuntime`] captured at epoch creation (if hosted)
    /// so fault health checks do not depend on thread-local state.
    runtime: Option<Arc<dyn platform::runtime::DeviceRuntime>>,
    /// Current startup stage label reported in `EngineState::Starting` progress frames.
    pub(in crate::process) start_stage: &'static str,
    /// Sender dropped when startup ends, fails, or is cancelled so multi-host startup `Select`
    /// waits wake immediately.
    pub(in crate::process) start_cancel_tx: Option<Sender<()>>,
    /// Paired receiver cloned into [`StartProgress`].
    start_cancel_rx: Receiver<()>,
    /// Whether local schedulers should emit per-step `Output::CacheDelta` updates to the leader
    /// daemon (controlled by `ToEngine::CacheSync::reporting` and preserved until engine start).
    pub(in crate::process) cache_reporting: bool,
    /// Join handle for the active rank-start thread while [`Lifecycle::Starting`], joined on
    /// orderly shutdown so a cancelled startup releases communicators and accounting guards before
    /// this epoch reports `EpochExited`.
    start_handle: Option<std::thread::JoinHandle<()>>,
    /// One-shot handoff slot carrying the rank-start `Result<Engine>` back to `EpochLoop`.
    start_result: Arc<Mutex<Option<Result<Engine>>>>,
    /// Completion signal closed by the rank-start thread when it finishes (including on panic) so
    /// [`Self::end`] can bound `start_handle.join()` by `join_timeout` if startup wedges.
    start_done: Option<Receiver<()>>,
    /// Last [`HandlerPool::metadata_version`] announced to connected fronts in `EngineInfo`.
    pub(in crate::process) announced_handler_metadata: u64,
}

impl EpochLoop {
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
    /// [`host::Process`] to route `ToHost::StopEpoch` / `SIGTERM` directly to this epoch).
    pub(in crate::process) fn new_with_inbox(
        requests: Connection,
        window: NonZeroU32,
        agreed: proto::Version,
        process: Connection,
        launch: EngineArgs,
        inbox: (Sender<Input>, Receiver<Input>),
    ) -> Result<Self> {
        let links = links::ControlLinks::new(requests, window, agreed, process, inbox.0.clone())?;
        let mut ctx = host::EpochContext::current();
        if let Some(client) = links.collective_lease_client() {
            ctx.collective_lease = Some(client);
        }
        ctx.host_name = Some(launch.engine_config.parallel.engine_host.clone());
        let runtime = ctx.runtime.clone();
        let cancel = match ctx.cancel.clone() {
            Some(cancel) => cancel,
            None => Arc::new(CancelSignal::new().context("creating epoch cancel signal")?),
        };
        ctx.cancel = Some(Arc::clone(&cancel));
        let link_inbox = inbox.0.clone();
        let peer_liveness = Liveness::with_cancel(
            Arc::new(move || {
                let reason = "a peer link of this epoch closed".to_owned();
                let _ = link_inbox.send(Input::LinkClosed(reason));
            }),
            Arc::clone(&cancel),
            launch.engine_config.worker.join_timeout,
        );
        let (work_threads, query_threads) =
            pool_thread_counts(&launch.engine_config.worker, launch.devices.len());
        let jobs = JobQueue::with_context(ctx, work_threads, query_threads)?;

        let report_period = launch.engine_config.worker.report_period;
        let watchdog_timeout = launch.engine_config.worker.watchdog_timeout;
        let join_timeout = launch.engine_config.worker.join_timeout;
        let options = launch.engine_config.graph_options();

        let store = Arc::new(crate::stats::Store::new());
        let egress = links.egress();
        let services = telemetry::HostServices::load(
            &launch,
            Arc::clone(&store),
            egress,
            work_threads,
            query_threads,
        )?;
        let telemetry =
            telemetry::Telemetry::new(store, watchdog_timeout, report_period, join_timeout)?;
        let (start_cancel_tx, start_cancel_rx) = crossbeam_channel::bounded(0);
        let engine_config = Arc::new(launch.engine_config.clone());

        Ok(Self {
            inbox,
            jobs,
            launch,
            engine_config,
            control: EpochControl::new(),
            engine: None,
            peer_liveness,
            links,
            requests: crate::process::ingress::requests::ServingStreams::new(),
            generations: crate::process::updates::state::GenerationState::initial(options),
            storage: crate::process::updates::state::EpochStorage::new(),
            sanitizer: crate::process::updates::state::SanitizerState::default(),
            telemetry,
            services,
            ending: None,
            terminated: false,
            sticky_fault: false,
            cancel,
            runtime,
            start_stage: "starting",
            start_cancel_tx: Some(start_cancel_tx),
            start_cancel_rx,
            cache_reporting: false,
            start_handle: None,
            start_result: Arc::new(Mutex::new(None)),
            start_done: None,
            announced_handler_metadata: 0,
        })
    }

    /// Refreshes the shared `Arc<EngineConfig>` snapshot after mutating `self.launch.engine_config`.
    pub(in crate::process) fn sync_engine_config(&mut self) {
        self.engine_config = Arc::new(self.launch.engine_config.clone());
    }

    /// Applies `input` to the verified [`EpochControl`] state machine and drains its directives.
    pub(in crate::process) fn step_control(&mut self, input: EpochInput) -> Vec<EpochOutput> {
        self.control.take(input);
        hlse_core::machine::drain(&mut self.control)
    }

    /// Drives `self.control` legitimately into [`Lifecycle::Serving`] for unit tests.
    #[cfg(test)]
    pub(in crate::process) fn enter_serving_for_test(&mut self) {
        let outputs = self.step_control(EpochInput::BeginOpenAdmission);
        let promote_gen = outputs
            .into_iter()
            .find_map(|out| match out {
                EpochOutput::OpenAdmission { promote_gen, .. } => Some(promote_gen),
                _ => None,
            })
            .expect("BeginOpenAdmission emits OpenAdmission");
        let _ = self.step_control(EpochInput::AdmissionOpened {
            promote_gen,
            ok: true,
        });
        assert_eq!(self.control.lifecycle(), Lifecycle::Serving);
    }

    /// Drives `self.control` legitimately into [`Lifecycle::Parked`] for unit tests.
    #[cfg(test)]
    pub(in crate::process) fn enter_parked_for_test(&mut self) {
        let _ = self.step_control(EpochInput::Park);
        assert_eq!(self.control.lifecycle(), Lifecycle::Parked);
    }

    /// Drives `self.control` legitimately into [`Lifecycle::Draining`] for unit tests and returns
    /// the active `drain_gen`.
    #[cfg(test)]
    pub(in crate::process) fn enter_draining_for_test(&mut self, epoch: u64) -> u64 {
        if self.control.lifecycle() == Lifecycle::Starting {
            self.enter_serving_for_test();
        }
        let outputs = self.step_control(EpochInput::Drain { epoch });
        outputs
            .into_iter()
            .find_map(|out| match out {
                EpochOutput::StartDrain { drain_gen, .. } => Some(drain_gen),
                _ => None,
            })
            .expect("Drain from Serving emits StartDrain")
    }

    /// Returns `true` when either no resident host runtime is bound to this epoch or the bound
    /// runtime reports healthy status.
    fn runtime_healthy(&self) -> bool {
        self.runtime
            .as_ref()
            .is_none_or(|runtime| runtime.health().is_healthy())
    }

    /// Returns a [`StartProgress`] handle bound to this control loop's inbox and startup
    /// cancellation channel.
    pub(in crate::process) fn start_progress(&self) -> StartProgress {
        StartProgress::new(self.inbox.0.clone(), self.start_cancel_rx.clone())
    }

    /// Requests an orderly shutdown if no failure is already recorded.
    pub(in crate::process) fn request_orderly(&mut self) {
        self.cancel.trigger();
        service::lock(&self.storage.plans).record_shutdown();
        self.jobs.begin_shutdown();
        self.start_cancel_tx = None;
        self.telemetry.next_start_progress = None;
        self.ending.get_or_insert(Ok(()));
    }

    /// Marks `SIGTERM` termination so active requests leave as lost during orderly close.
    pub(in crate::process) fn request_terminate(&mut self) {
        self.cancel.trigger();
        service::lock(&self.storage.plans).record_shutdown();
        self.jobs.begin_shutdown();
        self.start_cancel_tx = None;
        self.telemetry.next_start_progress = None;
        self.terminated = true;
        self.ending.get_or_insert(Ok(()));
    }

    /// Whether shutdown or termination has already begun.
    pub(in crate::process) fn is_ending(&self) -> bool {
        self.terminated || self.ending.is_some()
    }

    /// Takes the pending exit outcome if shutdown has been triggered.
    pub(in crate::process) fn take_ending(&mut self) -> Option<Result<()>> {
        self.ending.take()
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
        background: &Background,
        start: Start,
        filed: Vec<proto::process::Command>,
    ) -> std::result::Result<(), Failed> {
        let launch = self.launch.clone();
        let chat = Arc::clone(&self.services.chat);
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
        let start_result = Arc::clone(&self.start_result);
        let (start_done_tx, start_done_rx) = crossbeam_channel::bounded::<()>(1);
        let start_handle = self
            .jobs
            .submit_detached(
                "start",
                FnJob::new(
                    Lane::Detached("start"),
                    move |background| {
                        struct NotifyOnExit(Option<Sender<()>>);
                        impl Drop for NotifyOnExit {
                            fn drop(&mut self) {
                                if let Some(tx) = self.0.take() {
                                    let _ = tx.try_send(());
                                }
                            }
                        }
                        let _notify = NotifyOnExit(Some(start_done_tx));
                        let ctx = host::EpochContext::current();
                        let outcome = std::thread::scope(|scope| {
                            if let Some(modules) = &predecessor {
                                ctx.spawn_scoped(scope, || {
                                    open_predecessor_processor(&chat, modules);
                                });
                            }
                            start(background, &launch)
                        });
                        *service::lock(&start_result) = Some(outcome);
                    },
                    |(), proc, _| {
                        proc.start_done = None;
                        if let Some(handle) = proc.start_handle.take() {
                            let _ = handle.join();
                        }
                        let started = service::lock(&proc.start_result).take();
                        if let Some(started) = started {
                            proc.started(started);
                        }
                    },
                ),
            )
            .map_err(|(_, reason)| anyhow::anyhow!("starting the rank start's thread: {reason}"))?;
        self.start_handle = Some(start_handle);
        self.start_done = Some(start_done_rx);
        for command in filed {
            self.command(command);
        }

        // Clone static channel handles and pre-allocate select/watchdog buffers once outside the
        // control loop so steady-state event handling performs zero heap allocations per turn.
        let inbox = self.inbox.1.clone();
        let completed = self
            .jobs
            .take_completions()
            .ok_or_else(|| anyhow::anyhow!("control loop completion receiver already taken"))?;
        let mut outputs: Vec<Receiver<Output>> = Vec::new();
        let mut in_flight: Vec<Option<(Instant, Option<crate::batch::BatchId>)>> = Vec::new();

        loop {
            self.retune();
            if let Some(ending) = self.take_ending() {
                drop(completed);
                return self.end(background, ending);
            }

            // Sleep until the earliest stall deadline or the metrics second.
            self.fill_in_flight(&mut in_flight);
            let deadline = self.telemetry.deadline(&in_flight);
            self.fill_outputs(&mut outputs);
            let mut select = Select::new();
            select.recv(&inbox);
            select.recv(&completed);
            for output in &outputs {
                select.recv(output);
            }
            let waited = account::Turn::start();
            let ready = select.select_deadline(deadline);
            self.telemetry
                .control
                .end(waited, account::Work::WAIT, None);
            if let Ok(ready) = ready {
                // Each turn is accounted by the message it applies (`account`): the thread's
                // time is what every stream's next token waits behind.
                let turn = account::Turn::start();
                let cpu_started = service::thread_cpu_us();
                let work = match ready.index() {
                    0 => {
                        // The control thread holds a sender of its own inbox: it never closes.
                        match ready.recv(&inbox) {
                            Ok(input) => {
                                let work = account::Work::input(&input);
                                self.input(input);
                                work
                            }
                            Err(_) => account::Work::closed("input"),
                        }
                    }
                    1 => match ready.recv(&completed) {
                        Ok(done) => {
                            let work = account::Work::completion(done.kind());
                            done.apply(&mut self, background);
                            work
                        }
                        Err(_) => account::Work::closed("completion"),
                    },
                    index => {
                        let scheduler = index - 2;
                        match ready.recv(&outputs[scheduler]) {
                            Ok(output) => {
                                let work = account::Work::output(&output);
                                self.output(scheduler, output);
                                work
                            }
                            Err(_) => {
                                self.fail(
                                    format!("scheduler {scheduler} stopped"),
                                    lifecycle::fault(
                                        proto::process::FaultKind::Scheduler,
                                        "its thread ended".to_owned(),
                                        None,
                                    ),
                                );
                                account::Work::closed("output")
                            }
                        }
                    }
                };
                self.telemetry.control.end(turn, work, Some(cpu_started));
            }
            let watched = account::Turn::start();
            let cpu_started = service::thread_cpu_us();
            self.watch(Instant::now(), &mut in_flight);
            self.telemetry
                .control
                .end(watched, account::Work::WATCH, Some(cpu_started));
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
                Some(wire::to_engine::Kind::Follow(follow)) => self.follow_request(follow),
                Some(wire::to_engine::Kind::CancelFollow(cancel)) => {
                    self.cancel_follow_request(cancel);
                }
                Some(wire::to_engine::Kind::CacheSync(sync)) => {
                    self.apply_cache_sync(sync);
                }
                // A condition's parts are the front's reader's, which hands the medium on with
                // the `Submit` that follows them.
                Some(wire::to_engine::Kind::ConditionPart(_)) | None => {}
            },
            Input::FrontClosed(front) => {
                // A hot restart's successor may have taken every stream of the front over
                // already: only the streams still written to it wait for a takeover, and only
                // while a successor may still take them over (`front_closed`).
                let streamed = self.requests.front_stream_count(front);
                tracing::info!(
                    front,
                    streamed,
                    awaits_takeover = self.requests.awaits_takeover(front),
                    "a daemon front closed"
                );
                self.front_closed(front);
                self.links.close_front(front);
                self.end_when_unserved();
            }
            Input::Command(link, Some(command)) => {
                if link == self.links.process_link {
                    self.command(*command);
                }
            }
            Input::Command(link, None) => {
                if link == self.links.process_link {
                    tracing::warn!("the daemon closed this engine's process interface");
                    self.links.process.close();
                    self.links.disconnect_collective_lease();
                    self.end_when_unserved();
                } else {
                    tracing::info!(
                        link,
                        active = self.links.process_link,
                        "a superseded daemon process interface closed"
                    );
                }
            }
            Input::Faulted(rank) => self.faulted(rank),
            Input::StartProgress(stage) => {
                if self.control.lifecycle() == Lifecycle::Starting {
                    self.start_stage = stage;
                    self.report_start_progress(Instant::now());
                }
            }
            Input::Terminate => {
                tracing::info!("received SIGTERM; shutting down the engine in order");
                self.request_terminate();
                if let Some(liveness) = self
                    .engine
                    .as_ref()
                    .and_then(|engine| engine.peers.liveness.as_ref())
                {
                    liveness.begin_shutdown();
                }
            }
            Input::LinkClosed(reason) => {
                let liveness = self
                    .engine
                    .as_ref()
                    .and_then(|engine| engine.peers.liveness.as_ref())
                    .unwrap_or(&self.peer_liveness);
                if self.is_ending() || liveness.is_shutting_down() {
                    tracing::info!(
                        %reason,
                        "a peer link closed after orderly shutdown began"
                    );
                    return;
                }
                // Cross-host `StopEpoch` skew: the peer received `StopEpoch` first and sent
                // `MainProcessResponse::Closing` while this scheduler epoch was already drained
                // (`Parked`) with every request front closed, awaiting its own `StopEpoch`.
                if liveness.peer_closed_in_order()
                    && self.control.lifecycle() == Lifecycle::Parked
                    && self.links.all_fronts_closed()
                {
                    tracing::info!(
                        %reason,
                        "a peer engine closed its link in order while this parked epoch had no \
                         open front"
                    );
                    self.request_orderly();
                    return;
                }
                // The scheduler node's orderly end: this peer ends in order with it.
                if liveness.closed() && liveness.lost().is_none() {
                    tracing::warn!("the scheduler node ended the epoch: this peer ends with it");
                    self.request_orderly();
                    return;
                }
                let peer_closed_in_order = liveness.peer_closed_in_order();
                let reason = liveness.lost().unwrap_or(reason);
                let fault =
                    lifecycle::fault(proto::process::FaultKind::ProcessExit, reason.clone(), None);
                let full_reason = format!("a main process of this epoch was lost: {reason}");
                if self.control.lifecycle() != Lifecycle::Serving || peer_closed_in_order {
                    // Peer disconnect outside active serving (for example, during candidate
                    // startup, parked trial, or drain) or an explicit orderly peer close is not a
                    // device hardware fault: fail without marking `sticky_fault` so this epoch
                    // unwinds startup / closes cleanly and keeps co-resident healthy serving
                    // epochs inside the resident process alive. `EpochLoop::end` still escalates
                    // to `sticky_fault` if a worker fault, unhealthy runtime, failed `Engine::close`,
                    // or unwound startup timeout is observed.
                    self.fail(full_reason, fault);
                } else if self.engine.is_some() {
                    // Abrupt peer loss while actively serving: local workers or NVLS/NCCL
                    // collectives may be wedged waiting on the vanished peer.
                    self.fail_sticky(full_reason, fault);
                } else {
                    self.fail(full_reason, fault);
                }
            }
        }
    }

    /// Ends the control thread in order once no daemon serves it any more: the process interface
    /// and every front closed. A hot restart closes the launching daemon's interfaces and leaves
    /// the attached front serving.
    fn end_when_unserved(&mut self) {
        if self.links.is_unserved() {
            self.request_orderly();
        }
    }

    /// Applies one output of scheduler `scheduler`.
    pub(in crate::process) fn output(&mut self, scheduler: usize, output: Output) {
        match output {
            Output::Events(events) => self.events(events),
            Output::FollowReady {
                request,
                session,
                owner,
            } => self.follow_ready(request, session, owner),
            Output::LendEnded(request) => self.requests.end_lent(request),
            Output::Stats(stats) => self.stats(scheduler, stats),
            Output::ScheduleRolledBack(reason) => {
                self.schedule_rolled_back(scheduler, reason);
            }
            Output::NumericalFault(batch, requests) => self.numerical_fault(batch, requests),
            Output::Shrunk(region, units) => self.shrunk(scheduler, region, units),
            Output::MapStepChunks { group, chunks } => {
                self.map_step_chunks(scheduler, group, chunks);
            }
            Output::VacantStepChunks { group, chunks } => {
                self.release_vacant_chunks(scheduler, group, chunks);
            }
            Output::ExpandArena {
                target,
                donor,
                units,
                flight_id,
            } => self.expand_arena(scheduler, target, donor, units, flight_id),
            Output::Demand {
                region,
                bytes,
                baseline,
            } => self.demand(scheduler, region, bytes, baseline),
            Output::CacheDelta(delta) => {
                self.broadcast(&from_engine::Kind::CacheDelta(delta));
            }
            Output::Idle(_) => {}
            Output::DrainFailed(reason) => {
                tracing::warn!(
                    engine = self.launch.engine,
                    epoch = self.launch.epoch,
                    scheduler,
                    %reason,
                    "scheduler reported unrecoverable drain/migration failure; reporting FaultKind::Drain"
                );
                self.report(lifecycle::fault(
                    proto::process::FaultKind::Drain,
                    reason,
                    None,
                ));
            }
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

    /// Handles a scheduler's `Output::MapStepChunks { group, chunks }`: maps the step-page chunks
    /// on every rank of the group, resizes the group's regions (raising `slots` when leading
    /// chunks grew so `mapped_slots` opens for waiting continuations and arrivals), and states the
    /// mapped chunks (`Message::StepChunks`), or reports failure (`Message::StepChunksFailed`) so
    /// the scheduler clears the in-flight ask guard without spinning.
    ///
    /// Each chunk is an exact demand of its bytes, which the Storage Server may hold until the
    /// deployment's leaving epoch gave them back, so the mapping runs on a thread of its own off
    /// the scheduler's and workers' step loops and outside `Restructuring`.
    fn map_step_chunks(
        &mut self,
        scheduler: usize,
        group: storage::runtime::GroupId,
        chunks: Vec<u32>,
    ) {
        let Some(engine) = self.engine.as_ref() else {
            return;
        };
        let Some(inbox) = engine
            .schedulers
            .threads
            .get(scheduler)
            .map(|thread| thread.inbox.clone())
        else {
            return;
        };
        let binding = Arc::clone(&engine.execution.binding);
        let resize_parts = self
            .segment_parts()
            .ok()
            .map(|(schedulers, head, _)| (schedulers, head));
        self.dispatch(SilentJob::on(
            Lane::Detached("map-step-chunks"),
            move |background| {
                let groups = [group];
                let mapped_ok = match binding.map_step_chunks(background, &groups, &chunks) {
                    Ok(()) => true,
                    Err(error) => {
                        tracing::warn!(
                            scheduler,
                            group = group.0,
                            ?chunks,
                            error = %format!("{error:#}"),
                            "mapping the step-page chunks a group needs failed"
                        );
                        let _ = inbox.send(crate::scheduler::Message::StepChunksFailed(
                            group,
                            chunks.clone(),
                        ));
                        false
                    }
                };
                if mapped_ok && let Some((schedulers, head)) = resize_parts {
                    let resizing = {
                        let _held = binding.restructuring_groups(&groups);
                        crate::process::updates::epoch::ask_resizes_for(
                            background,
                            &schedulers,
                            &head,
                            &binding,
                            Some(&groups),
                        )
                    };
                    match resizing
                        .and_then(|(resizing, _)| crate::process::updates::epoch::reached(resizing))
                    {
                        Ok(_) => return,
                        Err(error) => tracing::warn!(
                            scheduler,
                            group = group.0,
                            ?chunks,
                            error = %format!("{error:#}"),
                            "resizing group regions after mapping step-page chunks failed"
                        ),
                    }
                }
                match binding.step_chunks(&groups) {
                    Ok(mapped) => {
                        let _ = inbox.send(crate::scheduler::Message::StepChunks(group, mapped));
                    }
                    Err(error) => tracing::warn!(
                        scheduler,
                        group = group.0,
                        error = %format!("{error:#}"),
                        "reading the step-page chunks of a group failed"
                    ),
                }
            },
        ));
    }

    /// Handles a draining scheduler's `Output::VacantStepChunks { group, chunks }`: releases the
    /// step-page chunks no request holds any more on every rank of the group, off the scheduler's
    /// and the workers' step loops, then reports the freed bytes to the daemon, which has the
    /// update's other side grow into them (`Shrunk`), and states the chunks the group still maps
    /// to the scheduler (`Message::StepChunks`). A release whose unmapping diverged between ranks
    /// fails the epoch: no later step of it is safe.
    pub(in crate::process) fn release_vacant_chunks(
        &mut self,
        scheduler: usize,
        group: storage::runtime::GroupId,
        chunks: Vec<u32>,
    ) {
        // `Output::VacantStepChunks` is emitted exclusively by a draining scheduler. Ignore stale
        // drain chunk releases once `Promote` begins or outside `Lifecycle::Draining`, and run
        // active drain releases on `Lane::Scheduler(scheduler)` so `scheduler_barriers()` in
        // `Promote` and `Drain` waits for them before `grow_step_pages` or `Drained`.
        if self.control.lifecycle() != hlse_core::epoch::Lifecycle::Draining
            || self.control.is_promoting()
        {
            tracing::info!(
                scheduler,
                group = group.0,
                ?chunks,
                lifecycle = ?self.control.lifecycle(),
                promoting = self.control.is_promoting(),
                "ignoring stale vacant step-chunk release outside active drain"
            );
            return;
        }
        let Some(engine) = self.engine.as_ref() else {
            return;
        };
        let Some(inbox) = engine
            .schedulers
            .threads
            .get(scheduler)
            .map(|thread| thread.inbox.clone())
        else {
            return;
        };
        let binding = Arc::clone(&engine.execution.binding);
        let cancel = Arc::clone(&self.cancel);
        self.dispatch(FnJob::new(
            Lane::Scheduler(scheduler),
            move |background| {
                if cancel.is_cancelled() {
                    return None;
                }
                let groups = [group];
                let released = binding.release_step_chunks(background, &groups, &chunks);
                if let Ok(mapped) = binding.step_chunks(&groups) {
                    let _ = inbox.send(crate::scheduler::Message::StepChunks(group, mapped));
                }
                Some((released, chunks))
            },
            move |released, proc: &mut EpochLoop, _| match released {
                Some((Ok((devices, bytes)), chunks)) => {
                    tracing::info!(
                        scheduler,
                        group = group.0,
                        ?chunks,
                        bytes,
                        "released the step-page chunks the last request of their slots left"
                    );
                    proc.report_shrunk(devices, bytes);
                }
                Some((Err(error), _)) if error.is_partial_unmap() => {
                    let reason = format!(
                        "partial VMM unmap divergence releasing vacant step-page chunks: {error:#}"
                    );
                    tracing::error!(scheduler, group = group.0, %reason);
                    proc.fail(
                        reason.clone(),
                        lifecycle::fault(proto::process::FaultKind::Release, reason, None),
                    );
                }
                Some((Err(error), chunks)) => tracing::warn!(
                    scheduler,
                    group = group.0,
                    ?chunks,
                    error = %format!("{error:#}"),
                    "releasing vacant step-page chunks failed"
                ),
                None => {}
            },
        ));
    }

    /// Populates `buf` with each scheduler's output receiver in order, reusing `buf`'s allocation.
    fn fill_outputs(&self, buf: &mut Vec<Receiver<Output>>) {
        buf.clear();
        if let Some(engine) = self.engine.as_ref() {
            engine.schedulers.fill_outputs(buf);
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
        let binding = Arc::clone(&engine.execution.binding);
        self.dispatch(SilentJob::serial(move |_| binding.state_ledger(&ended)));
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
        self.links.send(front, kind, media);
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
        self.links.queue(front, kind, media);
    }

    /// Writes every frame queued for front `front`, waiting while its socket is full.
    pub(in crate::process) fn flush_front(&mut self, front: usize) {
        self.links.flush_front(front);
    }

    /// Ends the control thread: cleanly closing the epoch on orderly shutdown or on a non-sticky
    /// failure (such as a candidate sanitizer numerical refusal or recoverable start/promotion
    /// failure), and bypassing blocking teardown on a sticky/wedged fault so [`host::Process`]
    /// exits immediately without hanging on wedged device or collective threads ([`Failed`]).
    pub(in crate::process) fn end(
        mut self,
        background: &Background,
        ending: Result<()>,
    ) -> std::result::Result<(), Failed> {
        self.cancel.trigger();
        service::lock(&self.storage.plans).record_shutdown();
        self.jobs.begin_shutdown();
        self.start_cancel_tx = None;
        self.telemetry.next_start_progress = None;

        // Catch any sticky worker or host-runtime fault that arrived right behind a non-sticky
        // failure before attempting in-process teardown.
        if self.engine.as_ref().is_some_and(|engine| {
            engine
                .execution
                .workers
                .iter()
                .any(|worker| worker.fault().is_some())
        }) || !self.runtime_healthy()
        {
            self.sticky_fault = true;
        }

        if self.sticky_fault {
            // A sticky fault may leave a device kernel that never completes, and with it every
            // thread that waits for the device. The control thread waits for none of them: it
            // cancels what it can, and whatever would join such a thread when closed or dropped
            // stays undropped for the rest of the process, as the engine does ([`Failed::engine`]).
            //
            // The reclaim watch joins its copy thread, which first drains the device copies in
            // flight, and asks the Storage Server to stop delegating copies.
            if let Some(watch) = self.storage.reclaim_watch.take() {
                let _ = std::mem::ManuallyDrop::new(watch);
            }
            // The sanitizer waits for its run, whose thread synchronizes the sanitizer streams,
            // for up to `sanitizer_config.timeout`.
            if let Some(sanitizer) = self.sanitizer.handle.take() {
                sanitizer.abandon();
                let _ = std::mem::ManuallyDrop::new(sanitizer);
            }
            // A peer's member of the scheduler node's sanitizer joins its thread likewise; it
            // stays held by the engine.
            if let Some(member) = self
                .engine
                .as_ref()
                .and_then(|engine| engine.peers.sanitizer_member.as_ref())
            {
                member.abandon();
            }
            // Avoid blocking on potentially wedged operations, worker, or collective threads when
            // unwinding a sticky fault.
            self.jobs.detach();
            self.links.shutdown_fault();
            let error = ending.err().unwrap_or_else(|| {
                anyhow::anyhow!("the epoch observed a sticky device or host runtime fault")
            });
            return Err(Failed {
                error,
                engine: self.engine.take().map(Box::new),
                sticky_fault: true,
            });
        }

        // Stop the head reclaim watcher before closing the engine so it releases its weak ref
        // and socket fd cleanly before `Engine::close` tears down the session.
        self.storage.stop_reclaim_watch();

        self.peer_liveness.begin_shutdown();
        if let Some(liveness) = self
            .engine
            .as_ref()
            .and_then(|engine| engine.peers.liveness.as_ref())
        {
            liveness.begin_shutdown();
        }
        // The shadow sandbox ends with the engine, whatever way it ends, and before the engine
        // reports `Stopped` or exits: closed explicitly, as a starting sandbox's thread still
        // holds the handle, the sandbox is reaped and its NCCL files removed here.
        self.sanitizer.close();
        // A peer's member of the scheduler node's sanitizer ends likewise.
        if let Some(member) = self
            .engine
            .as_ref()
            .and_then(|engine| engine.peers.sanitizer_member.as_ref())
        {
            member.close();
        }

        let orderly = ending.is_ok();
        if orderly {
            let _ = self.step_control(EpochInput::Stop);
        }
        // If shutdown or a non-sticky failure arrived while rank startup was still running, wait
        // for the cancelled start thread to unwind its communicators, weights, and accounting
        // guards before reporting `Stopped` / `EpochExited` so no orphaned thread retains
        // dead-epoch HBM reservations inside a resident process. If startup produced a started
        // `Engine` right before shutdown began, install it so `engine.close` tears it down cleanly
        // below.
        if let Some(handle) = self.start_handle.take() {
            let join_timeout = self.launch.engine_config.worker.join_timeout;
            let finished = match self.start_done.take() {
                Some(done_rx) => !matches!(
                    done_rx.recv_timeout(join_timeout),
                    Err(crossbeam_channel::RecvTimeoutError::Timeout)
                ),
                None => true,
            };
            if finished {
                let _ = handle.join();
            } else {
                tracing::error!(
                    timeout_ms = join_timeout.as_millis() as u64,
                    "cancelled rank startup did not unwind within join_timeout; escalating to \
                     sticky fault"
                );
                self.jobs.detach();
                self.links.shutdown_fault();
                let error = ending.err().unwrap_or_else(|| {
                    anyhow::anyhow!(
                        "cancelled rank startup did not unwind within {} ms",
                        join_timeout.as_millis()
                    )
                });
                return Err(Failed {
                    error,
                    engine: None,
                    sticky_fault: true,
                });
            }
        }
        let start_outcome = service::lock(&self.start_result).take();
        match start_outcome {
            Some(Ok(engine)) if self.engine.is_none() => {
                self.engine = Some(engine);
            }
            Some(Err(start_error))
                if start_error
                    .downcast_ref::<start::StartupCleanupError>()
                    .is_some() =>
            {
                tracing::error!(
                    error = %format!("{start_error:#}"),
                    "cancelled rank startup failed to release device mappings or close its \
                     storage session; escalating to sticky fault"
                );
                self.jobs.detach();
                self.links.shutdown_fault();
                return Err(Failed {
                    error: start_error,
                    engine: None,
                    sticky_fault: true,
                });
            }
            Some(Err(start_error)) => {
                tracing::info!(
                    error = %format!("{start_error:#}"),
                    "cancelled rank startup unwound cleanly during shutdown"
                );
            }
            _ => {}
        }
        if orderly {
            self.refuse_held("the engine shut down");
            if self.terminated {
                self.lose_requests();
            }
            self.metrics();
        }
        // The control loop has exited and will not pump further job completions. Immediately refuse
        // every in-flight or queued `Operated` RPC before `engine.close()` runs multi-second GPU
        // teardown so daemon `FormatEvents` / `HandleBytes` / `Route` callers retry on a live
        // engine in sub-milliseconds.
        self.fail_pending_operated("the engine shut down");
        // Signal any in-flight trial bucket switcher before closing ranks so it wakes once workers
        // stop, then join all background job threads and the switcher strictly BEFORE
        // `ExecutionPlane::join_workers` asserts unique `Arc<Worker>` ownership and
        // `StorageTeardown::finish` drops `WeightBinding`, flushes deferred CUDA unmaps, closes the
        // Storage Server session, and reports `Stopped`.
        self.generations.stop_switching();
        // Every scheduler ends the requests it holds as aborted and stops; on orderly shutdown
        // their events are written before the engine states that it stopped (on a non-sticky
        // failure `EpochLoop::fail` already broadcast `EngineState::Failed` and `self.lose()`).
        let closed = if let Some(engine) = self.engine.take() {
            engine.close_with(
                background,
                &mut self,
                |proc, _, output| {
                    if orderly && let Output::Events(events) = output {
                        proc.events(events);
                    }
                },
                |proc| {
                    proc.jobs.join_all();
                    proc.generations.finish_switching();
                },
            )
        } else {
            self.jobs.join_all();
            self.generations.finish_switching();
            Ok(())
        };
        if orderly {
            self.announce(false);
        }
        self.links.shutdown_orderly();
        match (ending, closed) {
            (Ok(()), Ok(())) => Ok(()),
            (Ok(()), Err(close_error)) => Err(Failed {
                error: close_error,
                engine: None,
                sticky_fault: true,
            }),
            (Err(error), Ok(())) => {
                // Escalate only if a host runtime fault surfaced while closing the slot.
                let sticky_fault = !self.runtime_healthy();
                Err(Failed {
                    error,
                    engine: None,
                    sticky_fault,
                })
            }
            (Err(error), Err(close_error)) => {
                tracing::error!(
                    error = %format!("{error:#}"),
                    close_error = %format!("{close_error:#}"),
                    "orderly teardown of failed epoch slot failed; escalating to sticky fault"
                );
                Err(Failed {
                    error,
                    engine: None,
                    sticky_fault: true,
                })
            }
        }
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
            stage: String::new(),
            fault: None,
        }));
        let Some(engine) = self.engine.as_ref() else {
            return;
        };
        let inboxes: Vec<Sender<crate::scheduler::Message>> = engine
            .schedulers
            .threads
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

    /// Refuses every in-flight `Operated` RPC and any unread `EngineCommand` still sitting in
    /// `self.inbox` once the control loop has exited.
    fn fail_pending_operated(&mut self, reason: &str) {
        while let Ok(input) = self.inbox.1.try_recv() {
            if let Input::Frame(front, frame, _) = input
                && let Some(wire::to_engine::Kind::Engine(wire::EngineCommand {
                    kind: Some(ref kind),
                })) = frame.kind
                && let Some(id) = operated_command_id(kind)
            {
                self.links.track_operated(front, id);
            }
        }
        self.links.fail_pending_operated(reason);
    }

    /// One command of the request interface for the whole engine.
    fn engine_command(&mut self, front: usize, command: wire::EngineCommand) {
        use engine_command::Kind;

        let Some(kind) = command.kind else {
            return;
        };
        if let Some(id) = operated_command_id(&kind) {
            self.links.track_operated(front, id);
        }
        match kind {
            Kind::Shutdown(ref req) => {
                tracing::info!(front, command = ?req, "an engine command");
                self.request_orderly();
            }
            Kind::Attach(attach) => {
                tracing::info!(front, command = ?attach, "an engine command");
                // The attach waits on another daemon, which welcomes this engine or closes the
                // connection; it waits on a thread of its own, so that no operation waits behind
                // it. When a cross-host leader handover names a new process socket, connect it
                // before the request socket so the process link is registered before `State` arrives.
                let engine = self.launch.engine;
                let deployment = self.launch.deployment.clone();
                let agreed = self.links.agreed;
                let requests = attach.requests;
                let process_addr = attach.process;
                // Until the dial ends, the successor it reaches may take this front's streams
                // over.
                self.attach_requested(front);
                let job = FnJob::new(
                    Lane::Detached("attach"),
                    move |_| {
                        let process = (!process_addr.is_empty()).then(|| {
                            daemon::attach_process(&process_addr, &deployment, engine, agreed)
                        });
                        let attached = match &process {
                            Some(Err(error)) => Err(anyhow::anyhow!(
                                "process socket attach failed before request attach: {error:#}"
                            )),
                            _ => daemon::attach(&requests, engine, agreed),
                        };
                        (requests, attached, process)
                    },
                    move |(address, result, process), proc, _| {
                        proc.attached(front, &address, result, process);
                    },
                );
                if let Err((_, error)) = self.jobs.submit(job) {
                    tracing::warn!(%error, "an attach did not start");
                    self.attach_ended(front, None);
                }
            }
            Kind::PrepareExperts(prepare) => {
                tracing::info!(front, command = ?prepare, "an engine command");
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
                tracing::info!(front, command = ?start, "an engine command");
                self.start_experts(front, start.id);
            }
            Kind::AbortExperts(abort) => {
                tracing::info!(front, command = ?abort, "an engine command");
                let _ = self.step_control(EpochInput::ClearPreparedExperts);
                self.on_ranks(front, abort.id, Ok(RankOperation::AbortExperts));
            }
            Kind::LoadAdapter(load) => {
                tracing::info!(front, command = ?load, "an engine command");
                let operation = RankOperation::LoadAdapter {
                    slot: load.slot,
                    path: PathBuf::from(load.path),
                };
                self.on_ranks(front, load.id, Ok(operation));
            }
            Kind::UnloadAdapter(unload) => {
                tracing::info!(front, command = ?unload, "an engine command");
                let operation = RankOperation::UnloadAdapter { slot: unload.slot };
                self.on_ranks(front, unload.id, Ok(operation));
            }
            Kind::ReadSpans(read) => {
                tracing::info!(front, command = ?read, "an engine command");
                self.read_spans(front, read.id, read.since);
            }
            Kind::FetchResponse(response) => {
                tracing::debug!(
                    front,
                    id = response.id,
                    correlation_id = response.correlation_id,
                    rows_len = response.rows.len(),
                    "an engine command (FetchResponse)"
                );
                self.fetch_response(front, response);
            }
            // An answer of media reaches its handler with them (`input`); this one came with none.
            Kind::MediaFetched(fetched) => {
                tracing::debug!(
                    front,
                    id = fetched.id,
                    correlation_id = fetched.correlation_id,
                    "an engine command (MediaFetched)"
                );
                self.media_fetched(front, fetched, Vec::new());
            }
            Kind::HandleBytes(handle) => {
                tracing::debug!(
                    front,
                    id = handle.id,
                    connection = handle.connection,
                    input_len = handle.input.len(),
                    stats_len = handle.stats_json.len(),
                    slots = handle.slots.len(),
                    "an engine command (HandleBytes)"
                );
                self.handle_bytes(front, handle);
            }
            Kind::FormatEvents(format) => {
                tracing::debug!(
                    front,
                    id = format.id,
                    session_len = format.session.len(),
                    events = format.events.len(),
                    "an engine command (FormatEvents)"
                );
                self.format_events(front, format);
            }
            Kind::Route(route) => {
                tracing::debug!(
                    front,
                    id = route.id,
                    slots = route.slots.len(),
                    held = ?route.held,
                    "an engine command (Route)"
                );
                self.route(front, route);
            }
            Kind::RouteBatch(batch) => {
                tracing::debug!(
                    front,
                    id = batch.id,
                    slots = batch.slots.len(),
                    items = batch.items.len(),
                    "an engine command (RouteBatch)"
                );
                self.route_batch(front, batch);
            }
            Kind::Notify(notify) => {
                tracing::debug!(
                    front,
                    id = notify.id,
                    events_len = notify.events_json.len(),
                    "an engine command (Notify)"
                );
                self.notify(front, notify);
            }
            Kind::FormatJob(format) => {
                tracing::info!(front, command = ?format, "an engine command");
                self.format_job(front, format);
            }
            Kind::ApplyProgram(program) => {
                tracing::info!(front, command = ?program, "an engine command");
                self.apply_program(front, program);
            }
            // The daemon calls the controllers every period while the deployment serves.
            Kind::TuneControllers(tune) => {
                tracing::debug!(
                    front,
                    id = tune.id,
                    judged = tune.trial.is_some(),
                    "an engine command (TuneControllers)"
                );
                self.tune_controllers(front, tune);
            }
            Kind::ReadTargetLost(read) => {
                tracing::info!(front, command = ?read, "an engine command");
                self.read_target_lost(front, read.id);
            }
            Kind::ReadAddedWeights(read) => {
                tracing::info!(front, command = ?read, "an engine command");
                self.read_added_weights(front, read);
            }
            // The leader daemon hands the deployment's series every second.
            Kind::Series(series) => {
                tracing::trace!(
                    front,
                    id = series.id,
                    metrics = series.metrics.len(),
                    "an engine command (Series)"
                );
                let id = series.id;
                self.telemetry.store.feed(series, registry::clock::now());
                self.operated(front, id, Ok(None));
            }
            Kind::Tune(tune) => {
                tracing::info!(front, command = ?tune, "an engine command");
                self.tune(front, &tune);
            }
            Kind::HoldSanitizer(hold) => {
                tracing::info!(front, command = ?hold, "an engine command");
                self.hold_sanitizer(front, &hold);
            }
            Kind::SetTransfer(set_transfer) => {
                tracing::debug!(
                    front,
                    id = set_transfer.id,
                    handoff = set_transfer.handoff.len(),
                    keep = set_transfer.keep.len(),
                    "an engine command (SetTransfer)"
                );
                self.set_transfer(front, set_transfer);
            }
            Kind::ResizeCache(resize) => {
                tracing::info!(front, command = ?resize, "an engine command");
                self.resize_cache(front, &resize);
            }
            Kind::CommitExperts(commit) => {
                tracing::info!(front, command = ?commit, "an engine command");
                let _ = self.step_control(EpochInput::ClearPreparedExperts);
                let order: BTreeMap<String, Vec<u32>> = commit
                    .order
                    .into_iter()
                    .map(|(module, order)| (module, order.experts))
                    .collect();
                if self.control.is_boundary_blocked() {
                    return self.operated(
                        front,
                        commit.id,
                        Err(anyhow::anyhow!(lifecycle::BOUNDARY_REFUSAL)),
                    );
                }
                let Some(engine) = self.engine.as_ref() else {
                    return self.operated(front, commit.id, Err(starting()));
                };
                let schedulers = engine.inboxes();
                let binding = Arc::clone(&engine.execution.binding);
                let commit_id = commit.id;
                let committed_order = order.clone();
                self.dispatch(FnJob::new(
                    Lane::Serial,
                    move |background| {
                        operations::commit_experts(background, &schedulers, &binding, &order)
                            .map(|reports| Some(weight_reports(reports)))
                    },
                    move |result, proc: &mut EpochLoop, _| {
                        if result.is_ok() {
                            proc.apply_committed_expert_order(committed_order);
                        }
                        proc.operated(front, commit_id, result);
                    },
                ));
            }
            Kind::FlushCache(ref flush) => {
                tracing::info!(front, command = ?flush, "an engine command");
                if self.control.is_boundary_blocked() {
                    tracing::warn!(refusal = lifecycle::BOUNDARY_REFUSAL, "a flush is refused");
                    return;
                }
                let Some(engine) = self.engine.as_ref() else {
                    return;
                };
                let schedulers = engine.inboxes();
                self.dispatch(SilentJob::serial(move |_| {
                    if let Err(error) = operations::flush(&schedulers) {
                        tracing::warn!(error = %format!("{error:#}"), "a flush failed");
                    }
                }));
            }
        }
    }

    /// Updates `transfer` on active generation requests owned by this engine after a committed
    /// program swap, grouping by owning scheduler and waiting for each scheduler to apply the
    /// change on `Lane::WorkPool` without blocking the control thread.
    fn set_transfer(&mut self, front: usize, req: wire::SetTransfer) {
        use crate::scheduler::Message;
        use proto::request::RequestId;

        if self.control.is_boundary_blocked() {
            return self.operated(
                front,
                req.id,
                Err(anyhow::anyhow!(lifecycle::BOUNDARY_REFUSAL)),
            );
        }
        let Some(engine) = self.engine.as_ref() else {
            return self.operated(front, req.id, Err(starting()));
        };
        let inboxes = engine.inboxes();
        let mut by_scheduler: BTreeMap<usize, (Vec<RequestId>, Vec<RequestId>)> = BTreeMap::new();
        for raw in req.handoff {
            let id = RequestId(raw);
            if let Some(stream) = self.requests.streams.get(&id) {
                by_scheduler
                    .entry(stream.scheduler())
                    .or_default()
                    .0
                    .push(id);
            }
        }
        for raw in req.keep {
            let id = RequestId(raw);
            if let Some(stream) = self.requests.streams.get(&id) {
                by_scheduler
                    .entry(stream.scheduler())
                    .or_default()
                    .1
                    .push(id);
            }
        }
        let mut targets = Vec::with_capacity(by_scheduler.len());
        for (scheduler, (handoff, keep)) in by_scheduler {
            if let Some(inbox) = inboxes.get(scheduler) {
                targets.push((inbox.clone(), handoff, keep));
            }
        }
        if targets.is_empty() {
            return self.operated(front, req.id, Ok(None));
        }
        self.dispatch(OperatedJob::new(Lane::WorkPool, front, req.id, move |_| {
            let mut replies = Vec::with_capacity(targets.len());
            for (inbox, handoff, keep) in targets {
                let (reply, answered) = crossbeam_channel::bounded(1);
                if inbox
                    .send(Message::SetTransfer {
                        handoff,
                        keep,
                        reply,
                    })
                    .is_ok()
                {
                    replies.push(answered);
                }
            }
            for answered in replies {
                let _ = answered.recv();
            }
            Ok(None)
        }));
    }

    /// Takes every step value of the engine's snapshot that this control thread, the request
    /// router, or the next generation preparation reads: watchdog bound, report period, comparison
    /// timeout/tolerance, NVTX ranges, kernel records, scheduler/KV limits, and per-group queue depths.
    fn retune(&mut self) {
        let Some(tuning) = self
            .engine
            .as_ref()
            .map(|engine| engine.schedulers.tuning.load_full())
        else {
            return;
        };
        if self.telemetry.is_tuned_to(&tuning) {
            return;
        }
        self.launch.engine_config.apply_tuning(&tuning);
        self.sync_engine_config();
        if let Some(sanitizer) = &self.sanitizer.handle {
            sanitizer.apply_engine_config(&self.launch.engine_config);
        }
        if let Some(engine) = self.engine.as_ref() {
            if let Some(member) = engine.peers.sanitizer_member.as_ref() {
                member.apply_engine_config(&self.launch.engine_config);
            }
            engine.observability.apply_tuning(&tuning);
        }
        self.telemetry.record_tuning(tuning);
    }

    /// Synchronizes a committed EPLB `expert_order` into `self.launch.engine_config`, the shared
    /// `self.engine_config` snapshot, and the epoch's sanitizer / peer sanitizer member so later
    /// `effect=generation` hot-updates open golden and candidate models with the live committed
    /// expert placement and reuse 100% of resident expert weights in the Storage Server.
    fn apply_committed_expert_order(&mut self, order: BTreeMap<String, Vec<u32>>) {
        self.launch.engine_config.moe.expert_order = order;
        self.sync_engine_config();
        if let Some(sanitizer) = &self.sanitizer.handle {
            sanitizer.apply_engine_config(&self.launch.engine_config);
        }
        if let Some(member) = self
            .engine
            .as_ref()
            .and_then(|engine| engine.peers.sanitizer_member.as_ref())
        {
            member.apply_engine_config(&self.launch.engine_config);
        }
    }
}

/// Returns the request `id` for every `EngineCommand` variant that answers with `wire::Operated`,
/// or `None` for fire-and-forget / callback commands. Exhaustive over `engine_command::Kind` so
/// new commands cannot bypass shutdown RPC tracking.
fn operated_command_id(kind: &engine_command::Kind) -> Option<u64> {
    use engine_command::Kind;

    match kind {
        Kind::PrepareExperts(cmd) => Some(cmd.id),
        Kind::StartExperts(cmd) => Some(cmd.id),
        Kind::AbortExperts(cmd) => Some(cmd.id),
        Kind::LoadAdapter(cmd) => Some(cmd.id),
        Kind::UnloadAdapter(cmd) => Some(cmd.id),
        Kind::ReadSpans(cmd) => Some(cmd.id),
        Kind::HandleBytes(cmd) => Some(cmd.id),
        Kind::FormatEvents(cmd) => Some(cmd.id),
        Kind::Route(cmd) => Some(cmd.id),
        Kind::RouteBatch(cmd) => Some(cmd.id),
        Kind::Notify(cmd) => Some(cmd.id),
        Kind::FormatJob(cmd) => Some(cmd.id),
        Kind::ApplyProgram(cmd) => Some(cmd.id),
        Kind::TuneControllers(cmd) => Some(cmd.id),
        Kind::ReadTargetLost(cmd) => Some(cmd.id),
        Kind::ReadAddedWeights(cmd) => Some(cmd.id),
        Kind::Series(cmd) => Some(cmd.id),
        Kind::Tune(cmd) => Some(cmd.id),
        Kind::HoldSanitizer(cmd) => Some(cmd.id),
        Kind::SetTransfer(cmd) => Some(cmd.id),
        Kind::ResizeCache(cmd) => Some(cmd.id),
        Kind::CommitExperts(cmd) => Some(cmd.id),
        Kind::Shutdown(_)
        | Kind::Attach(_)
        | Kind::FetchResponse(_)
        | Kind::MediaFetched(_)
        | Kind::FlushCache(_) => None,
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicBool, Ordering};

    use super::*;

    #[test]
    fn end_cleanly_joins_readers_and_shuts_down_links() {
        platform::background::run(platform::Admission::Immediate, |background| {
            let (engine_requests, daemon_requests) =
                std::os::unix::net::UnixStream::pair().unwrap();
            let (engine_process, _daemon_process) = std::os::unix::net::UnixStream::pair().unwrap();
            let main = EpochLoop::new(
                Connection::new(engine_requests).unwrap(),
                std::num::NonZeroU32::MIN,
                proto::Version(proto::ENGINE_INTERFACE.newest()),
                Connection::new(engine_process).unwrap(),
                testkit::serving::launch(),
            )
            .unwrap();
            assert_eq!(main.links.readers.len(), 2);
            assert!(main.end(background, Ok(())).is_ok(), "clean end succeeds");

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
        })
    }

    #[test]
    fn end_on_sticky_fault_returns_failed_without_blocking() {
        platform::background::run(platform::Admission::Immediate, |background| {
            let (engine_requests, _daemon_requests) =
                std::os::unix::net::UnixStream::pair().unwrap();
            let (engine_process, _daemon_process) = std::os::unix::net::UnixStream::pair().unwrap();
            let mut main = EpochLoop::new(
                Connection::new(engine_requests).unwrap(),
                std::num::NonZeroU32::MIN,
                proto::Version(proto::ENGINE_INTERFACE.newest()),
                Connection::new(engine_process).unwrap(),
                testkit::serving::launch(),
            )
            .unwrap();
            main.sticky_fault = true;
            let failed = main
                .end(
                    background,
                    Err(anyhow::anyhow!("simulated sticky device fault")),
                )
                .expect_err("fault end returns Err(Failed)");
            assert!(failed.sticky_fault);
            assert!(
                failed
                    .error
                    .to_string()
                    .contains("simulated sticky device fault")
            );
        })
    }

    /// A sticky fault ends the control thread without waiting for a sanitizer run that does not
    /// unwind, as one whose thread waits for a device kernel that never completes: the run is
    /// cancelled and the end returns at once, where an orderly close waits for the run for up to
    /// `sanitizer_config.timeout`.
    #[test]
    fn end_on_sticky_fault_cancels_a_live_sanitizer_run_without_waiting_for_it() {
        platform::background::run(platform::Admission::Immediate, |background| {
            let (engine_requests, _daemon_requests) =
                std::os::unix::net::UnixStream::pair().unwrap();
            let (engine_process, _daemon_process) = std::os::unix::net::UnixStream::pair().unwrap();
            let mut launch = testkit::serving::launch();
            let sanitizer_timeout = std::time::Duration::from_secs(20);
            launch.engine_config.sanitizer.timeout = sanitizer_timeout;
            let mut main = EpochLoop::new(
                Connection::new(engine_requests).unwrap(),
                std::num::NonZeroU32::MIN,
                proto::Version(proto::ENGINE_INTERFACE.newest()),
                Connection::new(engine_process).unwrap(),
                launch.clone(),
            )
            .unwrap();

            let storage = crate::storage::client::StorageLaunch {
                socket: "/tmp/test-storage.sock".to_owned(),
                deployment: launch.deployment.clone(),
                claim: [0; 16],
                tcp: None,
                peers: Vec::new(),
                epoch: launch.epoch,
                standby: false,
                standby_storage: proto::request::StandbyStorage::Auto,
            };
            let sanitizer = crate::process::sanitizer::Sanitizer::spawn(
                launch.clone(),
                storage,
                launch.engine_config.graph_options(),
                None,
            );
            let run_cancel = sanitizer.begin_unfinished_run_for_test(1);
            main.sanitizer.handle = Some(Arc::clone(&sanitizer));
            main.sticky_fault = true;

            let began = std::time::Instant::now();
            let failed = main
                .end(
                    background,
                    Err(anyhow::anyhow!("simulated sticky device fault")),
                )
                .expect_err("fault end returns Err(Failed)");
            let elapsed = began.elapsed();

            assert!(failed.sticky_fault);
            assert!(
                run_cancel.is_cancelled(),
                "the sticky end cancels the sanitizer's live run"
            );
            assert!(
                elapsed < sanitizer_timeout,
                "the sticky end waited {elapsed:?} for a sanitizer run that never unwinds"
            );
        })
    }

    /// Receiving `Input::Terminate` (`StopEpoch` / `SIGTERM`) while rank startup is still running
    /// and blocked inside a `HostGroup` collective must propagate `epoch_shutting_down()`, abort
    /// the collective promptly, and join the start thread so every RAII resource guard
    /// (communicators, accounting guards) drops strictly before `EpochLoop::serve` returns
    /// `Ok(())` and announces `Stopped`.
    #[test]
    fn terminate_mid_start_cancels_host_collective_and_joins_start_before_returning() {
        let (engine_requests, daemon_requests) = std::os::unix::net::UnixStream::pair().unwrap();
        let (engine_process, _daemon_process) = std::os::unix::net::UnixStream::pair().unwrap();
        let inbox = crossbeam_channel::unbounded();
        let inbox_tx = inbox.0.clone();
        let main = EpochLoop::new_with_inbox(
            Connection::new(engine_requests).unwrap(),
            std::num::NonZeroU32::MIN,
            proto::Version(proto::ENGINE_INTERFACE.newest()),
            Connection::new(engine_process).unwrap(),
            testkit::serving::launch(),
            inbox,
        )
        .unwrap();

        let (entered_tx, entered_rx) = crossbeam_channel::bounded::<()>(1);
        let unwound = Arc::new(AtomicBool::new(false));
        let unwound_start = Arc::clone(&unwound);

        // Two-member local HostGroup where peer 1 never participates, mirroring a remote rank
        // that failed or stalled before `StopEpoch` arrived.
        let mut group = crate::parallel::HostGroup::local(2).unwrap().into_iter();
        let rank0 = group.next().unwrap();
        let _stalled_peer1 = group.next().unwrap();

        struct UnwindFlag(Arc<AtomicBool>);
        impl Drop for UnwindFlag {
            fn drop(&mut self) {
                self.0.store(true, Ordering::Release);
            }
        }

        let start: Start = Box::new(move |_, _| {
            let _guard = UnwindFlag(unwound_start);
            let _ = entered_tx.send(());
            let err = rank0
                .all_reduce_min(&[1])
                .expect_err("HostGroup collective must abort when epoch shuts down");
            assert!(
                err.to_string().contains("shutting down"),
                "unexpected HostGroup error: {err}"
            );
            assert!(
                host::epoch_shutting_down(),
                "epoch_shutting_down() must be true inside cancelled startup"
            );
            Err(anyhow::anyhow!("{err}"))
        });

        let serve_thread = std::thread::spawn(move || {
            platform::background::run(platform::Admission::Immediate, |background| {
                main.serve(background, start, Vec::new())
            })
        });
        entered_rx
            .recv_timeout(std::time::Duration::from_secs(2))
            .expect("start thread entered startup");

        inbox_tx.send(Input::Terminate).unwrap();
        let outcome = serve_thread.join().expect("serve thread panicked");
        assert!(
            outcome.is_ok(),
            "orderly terminate mid-start must succeed cleanly"
        );
        assert!(
            unwound.load(Ordering::Acquire),
            "startup RAII guards must drop strictly before EpochLoop::serve returns"
        );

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

    /// Builds a minimal started `Engine` with no GPU workers or schedulers and a custom `session`
    /// close callback so control-thread teardown tests exercise real `Engine::close` without GPU.
    pub(super) fn started_test_engine(
        config: &proto::config::EngineConfig,
        session: Box<dyn FnOnce() -> Result<()> + Send>,
    ) -> Engine {
        use crate::process::topology::binding::{Target as LoadTarget, WeightBinding};
        use crate::process::topology::shapes::Bounds;
        use crate::process::topology::start::{
            EpochTransition, ExecutionPlane, Observability, PeerLinks, SchedulerPlane,
        };

        let scheduling = proto::config::SchedulerConfig::of(
            config,
            config.scheduler.max_batch.get(),
            config
                .max_num_batched_tokens
                .map_or(1024, std::num::NonZeroUsize::get),
        );
        Engine {
            schedulers: SchedulerPlane {
                threads: Vec::new(),
                bounds: Bounds::of(
                    Vec::new(),
                    crate::scheduler::ceilings(std::iter::empty::<&crate::batch::Capacity>()),
                    config.model.generation_limits.clone(),
                    (scheduling, None),
                ),
                tuning: Arc::new(arc_swap::ArcSwap::from_pointee(proto::config::Tuning::of(
                    config, 0,
                ))),
                max_running_requests: config.scheduler.max_batch.get(),
                served: Arc::new(crate::batch::Generations::new(0, 0)),
                numerics: crate::batch::Numerics(storage::Key([0_u8; 32])),
                storage_endpoint: None,
            },
            execution: ExecutionPlane {
                workers: Vec::new(),
                groups: None,
                binding: Arc::new(WeightBinding::new(
                    Vec::new(),
                    LoadTarget::of(config, BTreeMap::new()),
                    Vec::new(),
                )),
                head: None,
                session,
            },
            peers: PeerLinks::standalone(),
            transition: EpochTransition::none(),
            observability: Observability::for_config(config, None),
        }
    }

    /// Orderly shutdown must quiesce and join both `Lane::Serial` and `Lane::Detached` background
    /// jobs holding `Arc<WeightBinding>` clones strictly BEFORE `StorageTeardown::finish` drops
    /// `WeightBinding`, closes the Storage Server session, and announces `EngineState::Stopped`,
    /// while dropping unstarted queued jobs without running them.
    #[test]
    fn orderly_end_quiesces_serial_and_detached_binding_holders_before_storage_teardown_and_stopped()
     {
        platform::background::run(platform::Admission::Immediate, |background| {
            let (engine_requests, daemon_requests) =
                std::os::unix::net::UnixStream::pair().unwrap();
            let (engine_process, _daemon_process) = std::os::unix::net::UnixStream::pair().unwrap();
            let launch = testkit::serving::launch();
            let mut main = EpochLoop::new(
                Connection::new(engine_requests).unwrap(),
                std::num::NonZeroU32::MIN,
                proto::Version(proto::ENGINE_INTERFACE.newest()),
                Connection::new(engine_process).unwrap(),
                launch.clone(),
            )
            .unwrap();

            let binding_released_before_session = Arc::new(AtomicBool::new(false));
            let binding_weak_slot: Arc<
                Mutex<Option<std::sync::Weak<crate::process::topology::binding::WeightBinding>>>,
            > = Arc::new(Mutex::new(None));
            let session_flag = Arc::clone(&binding_released_before_session);
            let session_weak = Arc::clone(&binding_weak_slot);
            let engine = started_test_engine(
                &launch.engine_config,
                Box::new(move || {
                    let weak = std::sync::Weak::clone(
                        service::lock(&session_weak)
                            .as_ref()
                            .expect("weak binding installed"),
                    );
                    session_flag.store(weak.upgrade().is_none(), Ordering::Release);
                    Ok(())
                }),
            );
            let binding_weak = Arc::downgrade(&engine.execution.binding);
            *service::lock(&binding_weak_slot) = Some(std::sync::Weak::clone(&binding_weak));

            // Mirror `dispatch_grow_round` (2 clones on `Lane::Serial`) + `on_reclaim` (1 clone on
            // `Lane::Detached`) holding `Arc<WeightBinding>` while blocked on `cancel`.
            let serial_binding_a = Arc::clone(&engine.execution.binding);
            let serial_binding_b = Arc::clone(&engine.execution.binding);
            let detached_binding = Arc::clone(&engine.execution.binding);
            main.engine = Some(engine);

            let (serial_entered_tx, serial_entered_rx) = crossbeam_channel::bounded::<()>(1);
            let (detached_entered_tx, detached_entered_rx) = crossbeam_channel::bounded::<()>(1);
            let serial_cancel = Arc::clone(&main.cancel);
            let detached_cancel = Arc::clone(&main.cancel);
            let queued_ran = Arc::new(AtomicBool::new(false));
            let queued_ran_flag = Arc::clone(&queued_ran);

            main.dispatch(jobs::SilentJob::serial(move |_| {
                let _hold_a = serial_binding_a;
                let _hold_b = serial_binding_b;
                let _ = serial_entered_tx.send(());
                serial_cancel.wait();
            }));
            main.dispatch(jobs::SilentJob::serial(move |_| {
                queued_ran_flag.store(true, Ordering::Release);
            }));
            main.dispatch(jobs::FnJob::new(
                jobs::Lane::Detached("reclaim"),
                move |_| {
                    let _hold = detached_binding;
                    let _ = detached_entered_tx.send(());
                    detached_cancel.wait();
                },
                |(), _, _| {},
            ));

            serial_entered_rx
                .recv_timeout(std::time::Duration::from_secs(2))
                .expect("serial job entered");
            detached_entered_rx
                .recv_timeout(std::time::Duration::from_secs(2))
                .expect("detached job entered");
            assert_eq!(binding_weak.strong_count(), 4);

            let began = std::time::Instant::now();
            assert!(
                main.end(background, Ok(())).is_ok(),
                "orderly shutdown must succeed"
            );
            assert!(
                began.elapsed() < std::time::Duration::from_secs(2),
                "orderly end took too long: {:?}",
                began.elapsed()
            );
            assert!(
                binding_released_before_session.load(Ordering::Acquire),
                "WeightBinding must drop strictly before StorageTeardown closes the session"
            );
            assert!(
                !queued_ran.load(Ordering::Acquire),
                "unstarted queued serial job must be dropped after cancel triggers"
            );

            let mut daemon = Connection::new(daemon_requests).unwrap();
            let mut saw_stopped = false;
            while let Ok(Some(frame)) =
                daemon.recv::<wire::FromEngine>(std::time::Duration::from_secs(1))
            {
                if matches!(
                    frame.kind,
                    Some(from_engine::Kind::State(state))
                        if state.state == wire::EngineState::Stopped as i32
                ) {
                    saw_stopped = true;
                    break;
                }
            }
            assert!(
                saw_stopped,
                "EngineState::Stopped must be announced after binding release"
            );
        });
    }

    /// Builds a `Succession::Judged` sanitizer refusal matching `P5` (`d_mean > mean_bound`)
    /// with configurable `poison_tampered_bytes`.
    pub(super) fn sanitizer_refusal(
        poison_tampered_bytes: usize,
    ) -> crate::process::sanitizer::Succession {
        use crate::process::sanitizer::{GateMetrics, Succession, Verdict};

        Succession::Judged {
            metrics: Box::new(GateMetrics {
                d_max: 0.084237,
                d_mean: 0.011508,
                eps_nat_max: 0.063321,
                eps_nat_mean: 0.005484,
                calibration_requests: 2,
                calibration_placements: 4,
                max_bound: 0.126641,
                mean_bound: 0.010968,
                l_inf: 0.551205,
                l1_mean: 0.131677,
                rows: 136,
                expected_rows: 136,
                flips: 8,
                draft_mismatches: 16,
                diverged_rows: 0,
                non_finite_rows: 0,
                poison_tampered_bytes,
                poison_tampering: None,
                worst_step: Some((0, "followup decode 3 of 1 (1@57)".to_owned(), 0.084237)),
                ..GateMetrics::default()
            }),
            verdict: Verdict::Refused(if poison_tampered_bytes > 0 {
                format!("poison_tampered_bytes {poison_tampered_bytes} > 0")
            } else {
                "d_mean 0.011508 nats exceeds calibrated bound 0.010968".to_owned()
            }),
            reordered: Some("cross-layout reduction order: tp4 -> tp8".to_owned()),
        }
    }

    /// Candidate-epoch sanitizer numerical refusal (`poison_tampered_bytes == 0`) must cleanly close
    /// the candidate `Engine` and return `Failed { sticky_fault: false, engine: None }` so sibling
    /// serving epochs inside the same resident `Process` stay alive without interruption.
    #[test]
    fn sanitizer_numerical_refusal_closes_candidate_engine_cleanly_without_sticky_fault() {
        platform::background::run(platform::Admission::Immediate, |background| {
            let (engine_requests, daemon_requests) =
                std::os::unix::net::UnixStream::pair().unwrap();
            let (engine_process, _daemon_process) = std::os::unix::net::UnixStream::pair().unwrap();
            let mut launch = testkit::serving::launch();
            launch.epoch = 4;
            launch.predecessor = Some(wire::Predecessor {
                epoch: 3,
                ..Default::default()
            });
            let mut main = EpochLoop::new(
                Connection::new(engine_requests).unwrap(),
                std::num::NonZeroU32::MIN,
                proto::Version(proto::ENGINE_INTERFACE.newest()),
                Connection::new(engine_process).unwrap(),
                launch.clone(),
            )
            .unwrap();

            let closed = Arc::new(AtomicBool::new(false));
            let closed_session = Arc::clone(&closed);
            main.engine = Some(started_test_engine(
                &launch.engine_config,
                Box::new(move || {
                    closed_session.store(true, Ordering::Release);
                    Ok(())
                }),
            ));

            main.sanitized(Ok(Some(sanitizer_refusal(0))));
            let ending = main.take_ending().expect("refusal sets ending error");
            let failed = main
                .end(background, ending)
                .expect_err("refused candidate returns Err(Failed)");
            assert!(
                !failed.sticky_fault,
                "numerical sanitizer refusal must not set sticky_fault"
            );
            assert!(
                failed.engine.is_none(),
                "non-sticky candidate failure must close and release its Engine"
            );
            assert!(
                closed.load(Ordering::Acquire),
                "Engine::close must run and release session resources on non-sticky refusal"
            );
            assert!(failed.error.to_string().contains("d_mean 0.011508"));
            // The refusal states the real requests its bounds rest on and the rows they were placed
            // in to reach the width the bound is designed for.
            assert!(
                failed
                    .error
                    .to_string()
                    .contains("calibration used 2 real requests placed in 4 batch rows"),
                "{}",
                failed.error
            );

            let mut daemon = Connection::new(daemon_requests).unwrap();
            let mut saw_failed = false;
            loop {
                match daemon.recv::<wire::FromEngine>(std::time::Duration::from_secs(1)) {
                    Ok(Some(frame)) => {
                        if let Some(from_engine::Kind::State(state)) = frame.kind {
                            assert_ne!(
                                state.state,
                                wire::EngineState::Stopped as i32,
                                "non-sticky failure must not overwrite EngineState::Failed with Stopped"
                            );
                            if state.state == wire::EngineState::Failed as i32 {
                                saw_failed = true;
                            }
                        }
                    }
                    Ok(None) => break,
                    Err(error) if error.kind() == std::io::ErrorKind::UnexpectedEof => break,
                    Err(error) => panic!("unexpected daemon recv error: {error}"),
                }
            }
            assert!(saw_failed, "daemon front must receive EngineState::Failed");
        })
    }

    /// Candidate-epoch sanitizer refusal caused by bystander memory tampering
    /// (`poison_tampered_bytes > 0`) must escalate to `sticky_fault = true` and bypass in-process
    /// `Engine::close` so the process exits immediately without risking memory corruption on
    /// sibling epochs.
    #[test]
    fn sanitizer_poison_tampering_refusal_escalates_to_sticky_fault() {
        platform::background::run(platform::Admission::Immediate, |background| {
            let (engine_requests, _daemon_requests) =
                std::os::unix::net::UnixStream::pair().unwrap();
            let (engine_process, _daemon_process) = std::os::unix::net::UnixStream::pair().unwrap();
            let mut launch = testkit::serving::launch();
            launch.epoch = 4;
            launch.predecessor = Some(wire::Predecessor {
                epoch: 3,
                ..Default::default()
            });
            let mut main = EpochLoop::new(
                Connection::new(engine_requests).unwrap(),
                std::num::NonZeroU32::MIN,
                proto::Version(proto::ENGINE_INTERFACE.newest()),
                Connection::new(engine_process).unwrap(),
                launch.clone(),
            )
            .unwrap();

            let closed = Arc::new(AtomicBool::new(false));
            let closed_session = Arc::clone(&closed);
            main.engine = Some(started_test_engine(
                &launch.engine_config,
                Box::new(move || {
                    closed_session.store(true, Ordering::Release);
                    Ok(())
                }),
            ));

            main.sanitized(Ok(Some(sanitizer_refusal(4))));
            let ending = main
                .take_ending()
                .expect("poison refusal sets ending error");
            let failed = main
                .end(background, ending)
                .expect_err("poison refusal returns Err(Failed)");
            assert!(failed.sticky_fault);
            assert!(failed.engine.is_some());
            assert!(!closed.load(Ordering::Acquire));
        })
    }

    /// When orderly `Engine::close` fails while tearing down a non-sticky candidate failure,
    /// `EpochLoop::end` must escalate to `sticky_fault = true` because epoch handles could not
    /// be reclaimed cleanly.
    #[test]
    fn failed_teardown_of_non_sticky_candidate_escalates_to_sticky_fault() {
        platform::background::run(platform::Admission::Immediate, |background| {
            let (engine_requests, _daemon_requests) =
                std::os::unix::net::UnixStream::pair().unwrap();
            let (engine_process, _daemon_process) = std::os::unix::net::UnixStream::pair().unwrap();
            let mut launch = testkit::serving::launch();
            launch.epoch = 4;
            launch.predecessor = Some(wire::Predecessor {
                epoch: 3,
                ..Default::default()
            });
            let mut main = EpochLoop::new(
                Connection::new(engine_requests).unwrap(),
                std::num::NonZeroU32::MIN,
                proto::Version(proto::ENGINE_INTERFACE.newest()),
                Connection::new(engine_process).unwrap(),
                launch.clone(),
            )
            .unwrap();

            main.engine = Some(started_test_engine(
                &launch.engine_config,
                Box::new(|| Err(anyhow::anyhow!("simulated storage session close failure"))),
            ));

            main.sanitized(Ok(Some(sanitizer_refusal(0))));
            let ending = main.take_ending().expect("refusal sets ending error");
            let failed = main
                .end(background, ending)
                .expect_err("teardown failure returns Err(Failed)");
            assert!(
                failed.sticky_fault,
                "failed Engine::close teardown must escalate to sticky_fault"
            );
            assert!(failed.engine.is_none());
        })
    }

    /// Losing a peer link during multi-host candidate startup (`Lifecycle::Starting`) is a
    /// non-device `FaultKind::ProcessExit` failure: `EpochLoop` must preserve the peer's exact
    /// disconnect reason, unwind the startup thread cleanly via `CancelSignal`, and return
    /// `Failed { sticky_fault: false, engine: None }` so co-resident healthy serving epochs inside
    /// the shared resident process keep serving uninterrupted.
    #[test]
    fn peer_link_closed_during_startup_fails_non_sticky_and_unwinds_cleanly() {
        let (engine_requests, _daemon_requests) = std::os::unix::net::UnixStream::pair().unwrap();
        let (engine_process, _daemon_process) = std::os::unix::net::UnixStream::pair().unwrap();
        let mut launch = testkit::serving::launch();
        launch.epoch = 2;
        let inbox = crossbeam_channel::unbounded();
        let main = EpochLoop::new_with_inbox(
            Connection::new(engine_requests).unwrap(),
            std::num::NonZeroU32::MIN,
            proto::Version(proto::ENGINE_INTERFACE.newest()),
            Connection::new(engine_process).unwrap(),
            launch,
            inbox,
        )
        .unwrap();
        let (local_peer_sock, remote_peer_sock) = std::os::unix::net::UnixStream::pair().unwrap();
        let _peer = crate::executor::peers::Remote::spawn(
            4,
            Connection::new(local_peer_sock).unwrap(),
            Arc::clone(&main.peer_liveness),
        )
        .unwrap();

        let (entered_tx, entered_rx) = crossbeam_channel::bounded::<()>(1);
        let unwound = Arc::new(AtomicBool::new(false));
        let unwound_start = Arc::clone(&unwound);

        let mut group = crate::parallel::HostGroup::local(2).unwrap().into_iter();
        let rank0 = group.next().unwrap();
        let _stalled_peer1 = group.next().unwrap();

        struct UnwindFlag(Arc<AtomicBool>);
        impl Drop for UnwindFlag {
            fn drop(&mut self) {
                self.0.store(true, Ordering::Release);
            }
        }

        let start: Start = Box::new(move |_, _| {
            let _guard = UnwindFlag(unwound_start);
            let _ = entered_tx.send(());
            let err = rank0
                .all_gather_bytes(b"start")
                .expect_err("HostGroup collective must abort when peer loss triggers cancel");
            Err(err.into())
        });

        let control = std::thread::spawn(move || {
            platform::background::run(platform::Admission::Immediate, |background| {
                main.serve(background, start, Vec::new())
            })
        });
        entered_rx
            .recv_timeout(std::time::Duration::from_secs(5))
            .expect("startup thread entered collective");

        // Close peer rank 4's real socket during candidate startup; `Peer`'s reader thread
        // records the disconnect on `peer_liveness` and wakes `EpochLoop` with `Input::LinkClosed`.
        drop(remote_peer_sock);

        let failed = control
            .join()
            .expect("control thread did not panic")
            .expect_err("peer loss during startup must fail the candidate epoch");
        assert!(
            !failed.sticky_fault,
            "peer disconnect during candidate startup must remain non-sticky so sibling serving \
             epochs survive"
        );
        assert!(failed.engine.is_none());
        assert!(
            failed.error.to_string().contains("rank 4"),
            "expected preserved peer loss reason naming rank 4, got: {}",
            failed.error
        );
        assert!(
            unwound.load(Ordering::Acquire),
            "startup RAII guards must drop before EpochLoop::serve returns"
        );
    }

    /// If a cancelled startup thread truly wedges past `worker_config.join_timeout` (for example,
    /// inside an uninterruptible native collective), `EpochLoop::end` must escalate to
    /// `sticky_fault = true` rather than hanging indefinitely.
    #[test]
    fn cancelled_startup_exceeding_join_timeout_escalates_to_sticky_fault() {
        let (engine_requests, _daemon_requests) = std::os::unix::net::UnixStream::pair().unwrap();
        let (engine_process, _daemon_process) = std::os::unix::net::UnixStream::pair().unwrap();
        let mut launch = testkit::serving::launch();
        launch.epoch = 2;
        launch.engine_config.worker.join_timeout = std::time::Duration::from_millis(50);
        let inbox = crossbeam_channel::unbounded();
        let main = EpochLoop::new_with_inbox(
            Connection::new(engine_requests).unwrap(),
            std::num::NonZeroU32::MIN,
            proto::Version(proto::ENGINE_INTERFACE.newest()),
            Connection::new(engine_process).unwrap(),
            launch,
            inbox,
        )
        .unwrap();
        let (local_peer_sock, remote_peer_sock) = std::os::unix::net::UnixStream::pair().unwrap();
        let _peer = crate::executor::peers::Remote::spawn(
            4,
            Connection::new(local_peer_sock).unwrap(),
            Arc::clone(&main.peer_liveness),
        )
        .unwrap();

        let (entered_tx, entered_rx) = crossbeam_channel::bounded::<()>(1);
        let (release_tx, release_rx) = crossbeam_channel::bounded::<()>(1);
        let start: Start = Box::new(move |_, _| {
            let _ = entered_tx.send(());
            let _ = release_rx.recv();
            Err(anyhow::anyhow!("wedged start released"))
        });

        let control = std::thread::spawn(move || {
            platform::background::run(platform::Admission::Immediate, |background| {
                main.serve(background, start, Vec::new())
            })
        });
        entered_rx
            .recv_timeout(std::time::Duration::from_secs(5))
            .expect("startup thread entered");
        drop(remote_peer_sock);

        let failed = control
            .join()
            .expect("control thread did not panic")
            .expect_err("wedged startup must fail");
        assert!(
            failed.sticky_fault,
            "startup refusing to unwind within join_timeout must escalate to sticky_fault"
        );
        assert!(failed.engine.is_none());
        let _ = release_tx.send(());
    }

    /// `EpochLoop::retune` must push the full tuned `EngineConfig` (including
    /// `chunked_prefill_size` and sanitizer settings) into both the colocated `Sanitizer` and any
    /// peer `SanitizerMember`, eliminating cold-start config drift across in-place `Tune`.
    #[test]
    fn retune_propagates_tuned_engine_config_to_sanitizer_and_peer_member() {
        use std::num::NonZeroUsize;

        let (engine_requests, _daemon_requests) = std::os::unix::net::UnixStream::pair().unwrap();
        let (engine_process, _daemon_process) = std::os::unix::net::UnixStream::pair().unwrap();
        let mut launch = testkit::serving::launch();
        launch.engine_config.scheduler.chunked_prefill_size = NonZeroUsize::new(1024);

        let mut main = EpochLoop::new(
            Connection::new(engine_requests).unwrap(),
            std::num::NonZeroU32::MIN,
            proto::Version(proto::ENGINE_INTERFACE.newest()),
            Connection::new(engine_process).unwrap(),
            launch.clone(),
        )
        .unwrap();

        let storage = crate::storage::client::StorageLaunch {
            socket: "/tmp/test-storage.sock".to_owned(),
            deployment: launch.deployment.clone(),
            claim: [0; 16],
            tcp: None,
            peers: Vec::new(),
            epoch: launch.epoch,
            standby: false,
            standby_storage: proto::request::StandbyStorage::Auto,
        };
        let sanitizer = crate::process::sanitizer::Sanitizer::spawn(
            launch.clone(),
            storage.clone(),
            launch.engine_config.graph_options(),
            None,
        );
        let peer_member = Arc::new(crate::process::sanitizer::SanitizerMember::new(
            launch.clone(),
            storage,
            4,
        ));

        let mut engine = started_test_engine(&launch.engine_config, Box::new(|| Ok(())));
        engine.peers.sanitizer_member = Some(Arc::clone(&peer_member));
        let tuning_slot = Arc::clone(&engine.schedulers.tuning);
        main.engine = Some(engine);
        main.sanitizer.handle = Some(Arc::clone(&sanitizer));

        let mut next_config = launch.engine_config.clone();
        next_config.scheduler.chunked_prefill_size = NonZeroUsize::new(512);
        next_config.sanitizer.tolerance = 3.5;
        next_config.kv_cache.lease = Some(std::time::Duration::from_secs(19));
        next_config.kv_cache.prefetch_timeout_base = Some(std::time::Duration::from_millis(250));
        let next_tuning = proto::config::Tuning::of(&next_config, launch.revision + 1);
        tuning_slot.store(Arc::new(next_tuning));

        main.retune();

        assert_eq!(
            main.launch.engine_config.scheduler.chunked_prefill_size,
            NonZeroUsize::new(512)
        );
        assert_eq!(
            main.launch.engine_config.scheduler.lease,
            Some(std::time::Duration::from_secs(19))
        );
        assert_eq!(
            main.launch.engine_config.kv_cache.prefetch_timeout_base,
            Some(std::time::Duration::from_millis(250))
        );
        assert_eq!(
            sanitizer.launch_config().scheduler.chunked_prefill_size,
            NonZeroUsize::new(512)
        );
        assert_eq!(sanitizer.settings().tolerance, 3.5);
        assert_eq!(
            peer_member.launch_config().scheduler.chunked_prefill_size,
            NonZeroUsize::new(512)
        );
        assert_eq!(peer_member.launch_config().sanitizer.tolerance, 3.5);
    }

    /// While `Lifecycle::Starting`, `EpochLoop` must emit `EngineState::Starting` frames carrying
    /// stage names on stage transitions (`StartProgress::stage`), periodically at the
    /// `worker_config`-derived `start_progress_period` (without hardcoded constants), and wake
    /// `StartProgress::cancelled()` immediately when orderly shutdown is requested.
    #[test]
    fn starting_epoch_emits_stage_transitions_and_periodic_starting_progress() {
        use std::time::Duration;

        let (engine_requests, daemon_requests) = std::os::unix::net::UnixStream::pair().unwrap();
        let (engine_process, _daemon_process) = std::os::unix::net::UnixStream::pair().unwrap();
        let mut launch = testkit::serving::launch();
        launch.engine_config.worker.join_timeout = Duration::from_millis(200);
        launch.engine_config.worker.report_period = None;

        let inbox = crossbeam_channel::unbounded();
        let inbox_tx = inbox.0.clone();
        let main = EpochLoop::new_with_inbox(
            Connection::new(engine_requests).unwrap(),
            std::num::NonZeroU32::MIN,
            proto::Version(proto::ENGINE_INTERFACE.newest()),
            Connection::new(engine_process).unwrap(),
            launch,
            inbox,
        )
        .unwrap();
        assert_eq!(
            main.telemetry.start_progress_period,
            Duration::from_millis(50)
        );
        let progress = main.start_progress();

        let (advance_tx, advance_rx) = crossbeam_channel::bounded::<()>(1);
        let (cancelled_tx, cancelled_rx) = crossbeam_channel::bounded::<bool>(1);
        let start: Start = Box::new(move |_, _| {
            progress.stage("meeting_peers");
            advance_rx.recv().unwrap();
            progress.stage("loading_ranks");
            let saw_cancel = progress
                .cancelled()
                .recv_timeout(Duration::from_secs(2))
                .is_err();
            let _ = cancelled_tx.send(saw_cancel);
            Err(anyhow::anyhow!("cancelled during test start"))
        });

        let control_thread = std::thread::spawn(move || {
            platform::background::run(platform::Admission::Immediate, |background| {
                main.serve(background, start, Vec::new())
            })
        });
        let mut daemon = Connection::new(daemon_requests).unwrap();

        let recv_starting = |daemon: &mut Connection| -> wire::State {
            let deadline = Instant::now() + Duration::from_secs(2);
            loop {
                let left = deadline.saturating_duration_since(Instant::now());
                let frame = daemon
                    .recv::<wire::FromEngine>(left)
                    .expect("read daemon frame")
                    .expect("expected Starting state frame before deadline");
                if let Some(from_engine::Kind::State(state)) = frame.kind
                    && state.state == wire::EngineState::Starting as i32
                {
                    return state;
                }
            }
        };

        // 1. First stage transition emits `Starting { stage: "meeting_peers" }`. A periodic
        //    heartbeat may reach the daemon before it: the heartbeat's period counts from the
        //    epoch loop's construction, not from the start thread's first report, so a slow start
        //    thread lets one fire while startup is still in the stage it began in, `"starting"`.
        let first = loop {
            let state = recv_starting(&mut daemon);
            if state.stage != "starting" {
                break state;
            }
        };
        assert_eq!(first.stage, "meeting_peers");

        // 2. Advance to `"loading_ranks"` and confirm both the transition frame and a subsequent
        //    periodic heartbeat carrying `"loading_ranks"`.
        advance_tx.send(()).unwrap();
        let mut saw_loading = 0_u32;
        while saw_loading < 2 {
            let state = recv_starting(&mut daemon);
            if state.stage == "loading_ranks" {
                saw_loading += 1;
            }
        }

        // 3. Requesting termination must close `progress.cancelled()` immediately.
        inbox_tx.send(Input::Terminate).unwrap();
        assert!(
            cancelled_rx
                .recv_timeout(Duration::from_secs(2))
                .expect("start thread must observe progress.cancelled() immediately"),
            "progress.cancelled() must disconnect when shutdown starts"
        );
        let _ = control_thread.join().unwrap();
    }

    /// Regression test: when `EpochLoop::end()` runs after the control loop exits, every
    /// in-flight `Operated` RPC and every unread `EngineCommand` queued in `self.inbox` must be
    /// refused immediately with `wire::Operated { error }` before teardown closes the front
    /// socket, so daemon `FormatEvents` / `HandleBytes` / `Route` callers never hang for seconds
    /// waiting on GPU teardown.
    #[test]
    fn end_immediately_refuses_in_flight_and_queued_operated_rpcs_before_teardown() {
        platform::background::run(platform::Admission::Immediate, |background| {
            let (engine_requests, daemon_requests) =
                std::os::unix::net::UnixStream::pair().unwrap();
            let (engine_process, _daemon_process) = std::os::unix::net::UnixStream::pair().unwrap();
            let mut main = EpochLoop::new(
                Connection::new(engine_requests).unwrap(),
                std::num::NonZeroU32::MIN,
                proto::Version(proto::ENGINE_INTERFACE.newest()),
                Connection::new(engine_process).unwrap(),
                testkit::serving::launch(),
            )
            .unwrap();

            // Simulate one already-dispatched in-flight `Operated` RPC (id=101) and one unread
            // `FormatEvents` RPC (id=202) still queued in `self.inbox`.
            main.links.track_operated(0, 101);
            main.inbox
                .0
                .send(Input::Frame(
                    0,
                    Box::new(wire::ToEngine {
                        kind: Some(wire::to_engine::Kind::Engine(wire::EngineCommand {
                            kind: Some(engine_command::Kind::FormatEvents(wire::FormatEvents {
                                id: 202,
                                session: Vec::new(),
                                events: Vec::new(),
                            })),
                        })),
                    }),
                    Vec::new(),
                ))
                .unwrap();

            assert!(main.end(background, Ok(())).is_ok());

            let mut daemon = Connection::new(daemon_requests).unwrap();
            let mut refused_ids = Vec::new();
            let mut saw_stopped = false;
            loop {
                match daemon.recv::<wire::FromEngine>(std::time::Duration::from_secs(2)) {
                    Ok(Some(frame)) => match frame.kind {
                        Some(from_engine::Kind::Operated(op)) => {
                            assert!(
                                !saw_stopped,
                                "Operated refusal must arrive before EngineState::Stopped"
                            );
                            assert!(
                                op.error.contains("shut down"),
                                "expected shutdown refusal error, got {op:?}"
                            );
                            refused_ids.push(op.id);
                        }
                        Some(from_engine::Kind::State(state))
                            if state.state == wire::EngineState::Stopped as i32 =>
                        {
                            saw_stopped = true;
                        }
                        _ => {}
                    },
                    Ok(None) => break,
                    Err(err) if err.kind() == std::io::ErrorKind::UnexpectedEof => break,
                    Err(err) => panic!("unexpected read error: {err}"),
                }
            }
            refused_ids.sort_unstable();
            assert_eq!(refused_ids, vec![101, 202]);
            assert!(saw_stopped, "expected EngineState::Stopped after refusals");
        });
    }

    /// Regression for `#2473` (EPLB post-commit `effect=generation` hot-update Sanitizer OOM):
    /// committing a new `expert_order` via `CommitExperts` must update `launch.engine_config`,
    /// `engine_config`, and the epoch's `Sanitizer` handle so subsequent sanitizer runs open the
    /// golden and candidate models with the live committed expert placement and reuse resident
    /// Storage Server weights instead of allocating duplicate expert tensors.
    #[test]
    fn commit_experts_syncs_expert_order_to_launch_and_sanitizer() {
        let (engine_requests, _daemon_requests) = std::os::unix::net::UnixStream::pair().unwrap();
        let (engine_process, _daemon_process) = std::os::unix::net::UnixStream::pair().unwrap();
        let launch = testkit::serving::launch();
        let mut main = EpochLoop::new(
            Connection::new(engine_requests).unwrap(),
            std::num::NonZeroU32::MIN,
            proto::Version(proto::ENGINE_INTERFACE.newest()),
            Connection::new(engine_process).unwrap(),
            launch.clone(),
        )
        .unwrap();

        let storage = crate::storage::client::StorageLaunch {
            socket: "/tmp/test-commit-experts-storage.sock".to_owned(),
            deployment: launch.deployment.clone(),
            claim: [0; 16],
            tcp: None,
            peers: Vec::new(),
            epoch: launch.epoch,
            standby: false,
            standby_storage: proto::request::StandbyStorage::Auto,
        };
        let sanitizer = crate::process::sanitizer::Sanitizer::spawn(
            launch.clone(),
            storage,
            launch.engine_config.graph_options(),
            None,
        );
        main.sanitizer.handle = Some(Arc::clone(&sanitizer));
        assert!(sanitizer.launch_config().moe.expert_order.is_empty());

        let mut committed = BTreeMap::new();
        committed.insert("layers.0.ffn.experts".to_owned(), vec![3, 2, 1, 0]);
        committed.insert("layers.1.ffn.experts".to_owned(), vec![1, 0, 3, 2]);
        main.apply_committed_expert_order(committed.clone());

        assert_eq!(main.launch.engine_config.moe.expert_order, committed);
        assert_eq!(main.engine_config.moe.expert_order, committed);
        assert_eq!(sanitizer.launch_config().moe.expert_order, committed);
    }
}
