//! Resident multi-epoch `EngineHost` supervisor and per-slot execution context.
//!
//! A single `hlse engine` OS process owns one pluggable hardware [`DeviceRuntime`] (resident
//! primary contexts, coarse physical [`platform::runtime::SlabPool`], and intra-process
//! [`platform::runtime::CopyEngine`]) and hosts one or more concurrent logical `EpochSlot`s
//! multiplexed over the daemon's `--host-control` Unix socketpair (`proto::process::ToHost` /
//! `proto::process::FromHost`).
//!
//! Invariants enforced here:
//! - Every slot runs in an isolated [`SlotContext`] binding its own [`ops::SourceScope`] and
//!   [`DeviceRuntime`] reference across its control thread, job pools, rank startup threads, and
//!   schedulers.
//! - Non-last slot exit drops only that slot's state (returning its `SlabLease`s to `SlabPool`),
//!   and never shuts down or resets the shared [`DeviceRuntime`].
//! - Last active slot exit sets `exiting = true`, refuses any racing `SpawnEpoch` with a non-empty
//!   error so the daemon falls back to spawning a fresh host, shuts down pooled resources, and
//!   calls `DeviceRuntime::reset_devices_on_exit` cleanly.
//! - Only a true sticky fault (`Input::Faulted`, `FaultKind::Device`, `Report::Stalled`,
//!   `FaultKind::Operations`, unexpected peer loss while active, sanitizer memory-tampering
//!   `poison_tampered_bytes > 0`, unhealthy `DeviceRuntime`, or failed slot teardown leaving a
//!   wedged `Engine`) sends `EpochExited { sticky_fault: true }`, states shared memory for
//!   `/dev/shm/nccl-*` cleanup, and terminates the host immediately without waiting on potentially
//!   wedged device threads. Non-sticky failures (such as candidate sanitizer numerical refusal or
//!   start/promotion quota failures) close only that slot cleanly so co-resident serving slots stay
//!   live without interruption.

use std::cell::RefCell;
use std::collections::{BTreeMap, HashMap};
use std::io::{Read as _, Seek as _, SeekFrom};
use std::os::fd::{IntoRawFd as _, OwnedFd};
use std::os::unix::net::UnixStream;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;

use anyhow::{Context as _, Result, bail};
use crossbeam_channel::{Receiver, Sender};
use platform::DeviceId;
use platform::runtime::{DeviceKind, DeviceRuntime, RuntimeConfig};
use proto::config::{ContextKind, EngineArgs, EngineConfig};
use proto::process::{
    EpochExited, EpochSpawned, FromHost, HostHello, SpawnEpoch, ToHost, from_host, to_host,
};
use proto::request::{ModelDtype, PrefixCacheDtype};
use service::{Connection, lock};

use super::{Input, state_shared_memory};
use crate::storage::pool::local_copy::DeviceBufferRegistry;

/// Weights and KV-encoding identity of one active epoch slot hosted in this `EngineHost`.
///
/// Cross-layout shared-prefix seeding (`scheduler::prefix_seed`) requires two coexisting epochs to
/// match identically on weights (`model`, `base`, `lora_path`, `locks`, `dtype`) and KV storage
/// element types (`kv_dtype`, `kv_dtypes`) with `prefix_caching == true` before promoting
/// resharded prefix blocks into the target's prefix cache.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct SlotModelSignature {
    model: String,
    base: Option<String>,
    lora_path: Option<String>,
    locks_model: Option<String>,
    locks_adapter: Option<String>,
    locks_base: Option<String>,
    locks_drafter: Option<String>,
    dtype: ModelDtype,
    kv_dtype: Option<PrefixCacheDtype>,
    kv_dtypes: BTreeMap<ContextKind, PrefixCacheDtype>,
    prefix_caching: bool,
}

impl SlotModelSignature {
    pub(crate) fn of(config: &EngineConfig) -> Self {
        Self {
            model: config.model.model.clone(),
            base: config.model.base.clone(),
            lora_path: config.model.lora_path.clone(),
            locks_model: config.model.locks.model.clone(),
            locks_adapter: config.model.locks.adapter.clone(),
            locks_base: config.model.locks.base.clone(),
            locks_drafter: config.model.locks.drafter.clone(),
            dtype: config.model.dtype,
            kv_dtype: config.kv_cache.dtype,
            kv_dtypes: config.kv_cache.dtypes.clone(),
            prefix_caching: config.kv_cache.prefix_caching,
        }
    }

    fn same_weights_and_kv_encoding(&self, other: &Self) -> bool {
        self.model == other.model
            && self.base == other.base
            && self.lora_path == other.lora_path
            && self.locks_model == other.locks_model
            && self.locks_adapter == other.locks_adapter
            && self.locks_base == other.locks_base
            && self.locks_drafter == other.locks_drafter
            && self.dtype == other.dtype
            && self.kv_dtype == other.kv_dtype
            && self.kv_dtypes == other.kv_dtypes
    }
}

type SlotModelMap = Arc<Mutex<HashMap<(String, u64), SlotModelSignature>>>;

/// Returns `true` iff both `pred_epoch` and `target_epoch` of `deployment` are registered in the
/// active `EngineHost`'s [`SlotContext`] with identical model weights and KV-cache element
/// encodings and `target_epoch` has prefix caching enabled.
pub(crate) fn slots_prefix_compatible(
    deployment: &str,
    pred_epoch: u64,
    target_epoch: u64,
) -> bool {
    let Some(slot_models) = CURRENT_SLOT.with(|cell| cell.borrow().slot_models.clone()) else {
        return false;
    };
    let models = lock(&slot_models);
    let Some(pred) = models.get(&(deployment.to_owned(), pred_epoch)) else {
        return false;
    };
    let Some(target) = models.get(&(deployment.to_owned(), target_epoch)) else {
        return false;
    };
    target.prefix_caching && pred.same_weights_and_kv_encoding(target)
}

thread_local! {
    /// Per-thread logical slot context inherited explicitly across every thread spawned for an
    /// `EpochSlot` (`JobQueue`, rank loaders, schedulers).
    static CURRENT_SLOT: RefCell<SlotContext> = RefCell::new(SlotContext::default());
}

/// Cloneable thread-local slot context propagated from an `EpochSlot`'s control thread into every
/// worker, loader, scheduler, and job-pool thread belonging to that slot.
#[derive(Clone, Default)]
pub(crate) struct SlotContext {
    pub(crate) source_scope: Option<ops::SourceScope>,
    pub(crate) runtime: Option<Arc<dyn DeviceRuntime>>,
    pub(crate) device_buffers: Option<Arc<DeviceBufferRegistry>>,
    pub(crate) shutting_down: Option<Arc<AtomicBool>>,
    slot_models: Option<SlotModelMap>,
}

/// RAII guard restoring the calling thread's previous [`SlotContext`] and [`ops::SourceScope`] on
/// drop.
pub(crate) struct SlotContextGuard {
    previous: SlotContext,
    _source: Option<ops::ScopeGuard>,
}

impl Drop for SlotContextGuard {
    fn drop(&mut self) {
        let previous = std::mem::take(&mut self.previous);
        CURRENT_SLOT.with(|cell| {
            *cell.borrow_mut() = previous;
        });
    }
}

impl SlotContext {
    /// Captures the calling thread's active slot context (inheriting `ops::current_scope()` when
    /// unset on the slot context itself).
    pub(crate) fn current() -> Self {
        let mut ctx = CURRENT_SLOT.with(|cell| cell.borrow().clone());
        if ctx.source_scope.is_none() {
            ctx.source_scope = ops::current_scope();
        }
        ctx
    }

    /// Enters this slot context on the calling thread until the returned guard is dropped.
    pub(crate) fn enter(&self) -> SlotContextGuard {
        let source_guard = self.source_scope.as_ref().map(ops::SourceScope::enter);
        let previous = CURRENT_SLOT.with(|cell| cell.replace(self.clone()));
        SlotContextGuard {
            previous,
            _source: source_guard,
        }
    }

    /// Spawns `work` inside `scope` while inheriting this [`SlotContext`] (including its
    /// [`ops::SourceScope`], [`DeviceRuntime`], and resident [`DeviceBufferRegistry`]).
    pub(crate) fn spawn_scoped<'scope, 'env, F, T>(
        &self,
        scope: &'scope std::thread::Scope<'scope, 'env>,
        work: F,
    ) -> std::thread::ScopedJoinHandle<'scope, T>
    where
        F: FnOnce() -> T + Send + 'scope,
        T: Send + 'scope,
    {
        let ctx = self.clone();
        scope.spawn(move || {
            let _guard = ctx.enter();
            work()
        })
    }

    /// Spawns named `work` inside `scope` while inheriting this [`SlotContext`].
    pub(crate) fn spawn_scoped_named<'scope, 'env, F, T>(
        &self,
        scope: &'scope std::thread::Scope<'scope, 'env>,
        name: String,
        work: F,
    ) -> std::io::Result<std::thread::ScopedJoinHandle<'scope, T>>
    where
        F: FnOnce() -> T + Send + 'scope,
        T: Send + 'scope,
    {
        let ctx = self.clone();
        std::thread::Builder::new()
            .name(name)
            .spawn_scoped(scope, move || {
                let _guard = ctx.enter();
                work()
            })
    }
}

/// Returns the active [`DeviceRuntime`] bound to the calling thread's [`SlotContext`], if any.
pub(crate) fn current_runtime() -> Option<Arc<dyn DeviceRuntime>> {
    CURRENT_SLOT.with(|cell| cell.borrow().runtime.clone())
}

/// Returns the resident `EngineHost`'s shared [`DeviceBufferRegistry`] bound to the calling
/// thread's [`SlotContext`], if any.
pub(crate) fn current_device_buffers() -> Option<Arc<DeviceBufferRegistry>> {
    CURRENT_SLOT.with(|cell| cell.borrow().device_buffers.clone())
}

/// Returns `true` when the calling thread executes under an owning [`DeviceRuntime`] managed by
/// `EngineHost` (in which case individual epoch teardown must leave device context resets and
/// reclaim discard to `EngineHost` on last-slot exit).
pub(crate) fn has_runtime() -> bool {
    current_runtime().is_some()
}

/// Returns `true` when either no resident [`DeviceRuntime`] is bound to this thread or the bound
/// runtime reports healthy status.
pub(crate) fn runtime_healthy() -> bool {
    current_runtime().is_none_or(|runtime| runtime.health().is_healthy())
}

/// Returns `true` when the calling thread belongs to an `EpochSlot` whose orderly shutdown
/// (`StopEpoch`, `SIGTERM`, or `Shutdown`) has begun.
pub(crate) fn slot_shutting_down() -> bool {
    CURRENT_SLOT.with(|cell| {
        cell.borrow()
            .shutting_down
            .as_ref()
            .is_some_and(|flag| flag.load(Ordering::Acquire))
    })
}

/// Returns `true` when the calling thread has a slot shutdown flag attached to its [`SlotContext`].
pub(crate) fn has_slot_shutdown() -> bool {
    CURRENT_SLOT.with(|cell| cell.borrow().shutting_down.is_some())
}

/// Unpacked payload delivered for one logical `EpochSlot` (either the initial `--launch` slot or a
/// subsequent `ToHost::SpawnEpoch` frame).
pub(crate) struct SpawnPayload {
    pub(crate) launch: EngineArgs,
    pub(crate) req_conn: Option<Connection>,
    pub(crate) proc_conn: Option<Connection>,
    /// Reserved world TCP listener fds (`[channel, store]`) kept owned until validation passes.
    inherited_world: Vec<OwnedFd>,
}

impl SpawnPayload {
    /// Creates a payload for the initial `--launch` slot (whose world listeners, if any, were
    /// already inherited via `launch.world.inherited` by the daemon).
    pub(crate) fn initial(launch: EngineArgs) -> Self {
        Self {
            launch,
            req_conn: None,
            proc_conn: None,
            inherited_world: Vec::new(),
        }
    }

    /// Commits any attached `SCM_RIGHTS` world listener fds into `launch.world.inherited` right
    /// before launching the slot thread so validation failures never leak descriptors.
    pub(crate) fn into_parts(mut self) -> (EngineArgs, Option<Connection>, Option<Connection>) {
        if self.inherited_world.len() == 2
            && let Some(world) = self.launch.world.as_mut()
        {
            let mut fds = self.inherited_world.into_iter();
            if let (Some(channel), Some(store)) = (fds.next(), fds.next()) {
                world.inherited = Some(proto::config::Sockets {
                    channel: channel.into_raw_fd(),
                    store: store.into_raw_fd(),
                });
            }
        }
        (self.launch, self.req_conn, self.proc_conn)
    }
}

/// Running handle for one active `EpochSlot` tracked by `EngineHost`.
pub(crate) struct SlotHandle {
    pub(crate) inbox: Sender<Input>,
    /// Flipped synchronously by `EngineHost` before queuing [`Input::Terminate`] so the slot's
    /// [`crate::executor::peers::Liveness`] suppresses spurious peer-loss errors during the
    /// microsecond wakeup window between `StopEpoch` delivery and `Control` polling its inbox.
    pub(crate) shutting_down: Arc<AtomicBool>,
    pub(crate) thread: JoinHandle<()>,
}

/// Terminal notification delivered by an `EpochSlot` thread when its `MainProcess` finishes.
pub(crate) struct SlotDone {
    pub(crate) engine: u64,
    pub(crate) epoch: u64,
    pub(crate) code: i32,
    pub(crate) reason: String,
    pub(crate) sticky_fault: bool,
    /// Started `Engine` kept alive (never dropped on a sticky fault) until the host exits via
    /// `_exit(1)` so wedged worker/device threads are never joined during fault teardown.
    pub(crate) wedged_engine: Option<Box<super::Engine>>,
}

/// Failure outcome returned by [`run_with_runtime`].
pub(crate) struct HostFault {
    pub(crate) reason: String,
    pub(crate) sticky_fault: bool,
    pub(crate) _wedged_engine: Option<Box<super::Engine>>,
}

impl std::fmt::Debug for HostFault {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HostFault")
            .field("reason", &self.reason)
            .field("sticky_fault", &self.sticky_fault)
            .field("has_wedged_engine", &self._wedged_engine.is_some())
            .finish()
    }
}

enum HostEvent {
    Control(ToHost, Vec<OwnedFd>),
    ControlClosed,
    SlotDone(SlotDone),
    Terminate,
}

/// Maps the engine's configured [`proto::config::DeviceKind`] onto Layer 1's pluggable
/// [`platform::runtime::DeviceKind`].
fn runtime_device_kind(launch: &EngineArgs) -> DeviceKind {
    match launch.engine_config.device.device {
        proto::config::DeviceKind::Cuda => DeviceKind::Cuda,
        proto::config::DeviceKind::Cpu => DeviceKind::Cpu,
        proto::config::DeviceKind::Meta => DeviceKind::Meta,
    }
}

/// Opens the hardware [`DeviceRuntime`] for `launch`.
///
/// On CUDA, if eager primary-context retention hits OOM because a predecessor process currently
/// fills the GPU before Storage Server reclaim has run, falls back to a lazily retained
/// `CudaRuntime` (`devices = []`) so `load_ranks` Step 1 can reclaim via `MeasuredWindow` while
/// `SlabPool` and `CopyEngine` remain operational on every device.
pub(crate) fn open_host_runtime(launch: &EngineArgs) -> Result<Arc<dyn DeviceRuntime>> {
    let kind = runtime_device_kind(launch);
    let devices: Vec<DeviceId> = launch
        .devices
        .iter()
        .filter_map(|&ordinal| i32::try_from(ordinal).ok())
        .map(DeviceId)
        .collect();
    let config = RuntimeConfig {
        devices,
        slab_bytes: None,
        preallocate_bytes: Vec::new(),
    };
    match platform::runtime::open_runtime(kind, &config) {
        Ok(runtime) => Ok(runtime),
        Err(error) if kind == DeviceKind::Cuda && error.is_out_of_memory() => {
            tracing::info!(
                %error,
                "resident CudaRuntime context preload hit OOM; opening lazy CudaRuntime so \
                 rank startup reclaim retry can free room"
            );
            platform::runtime::open_runtime(kind, &RuntimeConfig::default())
                .context("opening fallback lazy CudaRuntime")
        }
        Err(error) => Err(error).with_context(|| format!("opening {kind} DeviceRuntime")),
    }
}

/// Parses a `ToHost::SpawnEpoch` frame and its attached `SCM_RIGHTS` file descriptors into a
/// validated [`SpawnPayload`].
fn parse_spawn_epoch(req: SpawnEpoch, fds: Vec<OwnedFd>) -> Result<SpawnPayload> {
    let mut fds = fds.into_iter();
    let launch: EngineArgs = if req.launch.is_empty() {
        let memfd = fds.next().context(
            "SpawnEpoch carried neither inline launch bytes nor an attached SCM_RIGHTS memfd",
        )?;
        let mut file = std::fs::File::from(memfd);
        file.seek(SeekFrom::Start(0))
            .context("rewinding SpawnEpoch launch memfd")?;
        let mut bytes = Vec::new();
        file.read_to_end(&mut bytes)
            .context("reading SpawnEpoch launch memfd")?;
        serde_json::from_slice(&bytes).context("decoding SpawnEpoch launch JSON from memfd")?
    } else {
        serde_json::from_slice(&req.launch)
            .context("decoding SpawnEpoch inline launch JSON payload")?
    };

    if req.engine != 0 && launch.engine != req.engine {
        bail!(
            "SpawnEpoch engine id {} disagrees with launch.engine {}",
            req.engine,
            launch.engine
        );
    }

    let inherited_count = req.inherited_count as usize;
    if inherited_count != 0 && inherited_count != 2 {
        bail!(
            "SpawnEpoch inherited_count must be 0 or 2 reserved world sockets, got {inherited_count}"
        );
    }
    if inherited_count == 2 && launch.world.is_none() {
        bail!("SpawnEpoch attached 2 world listener descriptors for a single-host launch");
    }

    let mut inherited_world = Vec::with_capacity(inherited_count);
    for idx in 0..inherited_count {
        let fd = fds.next().with_context(|| {
            format!(
                "SpawnEpoch declared {inherited_count} inherited world sockets but lacked fd {idx}"
            )
        })?;
        inherited_world.push(fd);
    }

    let req_conn = if req.has_req_fd {
        let fd = fds
            .next()
            .context("SpawnEpoch set has_req_fd=true without attaching a request socket fd")?;
        let conn = Connection::new(UnixStream::from(fd))
            .context("wrapping SpawnEpoch pre-connected request socket")?;
        Some(conn)
    } else {
        None
    };

    let proc_conn = if req.has_proc_fd {
        let fd = fds
            .next()
            .context("SpawnEpoch set has_proc_fd=true without attaching a process socket fd")?;
        let conn = Connection::new(UnixStream::from(fd))
            .context("wrapping SpawnEpoch pre-connected process socket")?;
        Some(conn)
    } else {
        None
    };

    if fds.next().is_some() {
        bail!("SpawnEpoch attached unexpected trailing SCM_RIGHTS descriptors");
    }

    Ok(SpawnPayload {
        launch,
        req_conn,
        proc_conn,
        inherited_world,
    })
}

/// Sends a [`FromHost`] frame over `control_writer` when connected, logging transport failures
/// without panicking.
fn send_from_host(control_writer: &mut Option<Connection>, kind: from_host::Kind) {
    let Some(writer) = control_writer.as_mut() else {
        return;
    };
    let frame = FromHost { kind: Some(kind) };
    if let Err(error) = writer.deliver(&frame) {
        tracing::warn!(%error, "sending FromHost frame over --host-control failed");
    }
}

/// Runs the resident `EngineHost` event loop over an already-opened [`DeviceRuntime`] and a
/// pluggable slot spawner.
///
/// Used directly by [`run_host`] in production and by pure-CPU unit tests with `MockRuntime` +
/// `UnixStream::pair()`.
pub(crate) fn run_with_runtime<F>(
    runtime: Arc<dyn DeviceRuntime>,
    initial_launch: EngineArgs,
    host_control: Option<Connection>,
    install_sigterm: bool,
    mut spawn_slot: F,
) -> std::result::Result<(), HostFault>
where
    F: FnMut(
        SpawnPayload,
        Arc<dyn DeviceRuntime>,
        ops::SourceScope,
        Sender<SlotDone>,
    ) -> Result<SlotHandle>,
{
    let device_buffers = Arc::new(DeviceBufferRegistry::new());
    let slot_models: SlotModelMap = Arc::new(Mutex::new(HashMap::new()));
    let _runtime_scope = {
        let mut ctx = SlotContext::current();
        ctx.runtime = Some(Arc::clone(&runtime));
        ctx.device_buffers = Some(Arc::clone(&device_buffers));
        ctx.slot_models = Some(Arc::clone(&slot_models));
        ctx.enter()
    };
    let (events_tx, events_rx): (Sender<HostEvent>, Receiver<HostEvent>) =
        crossbeam_channel::unbounded();

    let _sigterm_watch = if install_sigterm {
        let tx = events_tx.clone();
        match service::SignalWatch::once(libc::SIGTERM, "host-sigterm-watch", move || {
            let _ = tx.send(HostEvent::Terminate);
        }) {
            Ok(watch) => Some(watch),
            Err(error) => {
                tracing::warn!(%error, "failed to install host SIGTERM watcher");
                None
            }
        }
    } else {
        None
    };

    let (slot_done_tx, slot_done_rx): (Sender<SlotDone>, Receiver<SlotDone>) =
        crossbeam_channel::unbounded();
    let forward_tx = events_tx.clone();
    let slot_done_forwarder = std::thread::Builder::new()
        .name("host-slot-done".to_owned())
        .spawn(move || {
            for done in slot_done_rx {
                if forward_tx.send(HostEvent::SlotDone(done)).is_err() {
                    return;
                }
            }
        })
        .map_err(|error| HostFault {
            reason: format!("spawning host slot-done forwarder thread: {error}"),
            sticky_fault: false,
            _wedged_engine: None,
        })?;

    let mut slots: HashMap<u64, SlotHandle> = HashMap::new();
    let mut slot_deployments: HashMap<u64, String> = HashMap::new();
    let initial_engine = initial_launch.engine;
    let initial_deployment = initial_launch.deployment.clone();
    let initial_epoch = initial_launch.epoch;
    lock(&slot_models).insert(
        (initial_deployment.clone(), initial_epoch),
        SlotModelSignature::of(&initial_launch.engine_config),
    );
    let initial_scope = ops::SourceScope::new();
    let initial_handle = spawn_slot(
        SpawnPayload::initial(initial_launch),
        Arc::clone(&runtime),
        initial_scope,
        slot_done_tx.clone(),
    )
    .map_err(|error| {
        lock(&slot_models).remove(&(initial_deployment.clone(), initial_epoch));
        HostFault {
            reason: format!("spawning initial epoch slot {initial_engine}: {error:#}"),
            sticky_fault: false,
            _wedged_engine: None,
        }
    })?;
    slots.insert(initial_engine, initial_handle);
    slot_deployments.insert(initial_engine, initial_deployment);

    let mut control_writer: Option<Connection> = None;
    let mut control_reader: Option<JoinHandle<()>> = None;
    if let Some(mut control) = host_control {
        let mut writer = control.writer().map_err(|error| HostFault {
            reason: format!("duplicating --host-control socket writer: {error}"),
            sticky_fault: false,
            _wedged_engine: None,
        })?;
        let hello = FromHost {
            kind: Some(from_host::Kind::Hello(HostHello {
                oldest: proto::ENGINE_INTERFACE.oldest(),
                newest: proto::ENGINE_INTERFACE.newest(),
                build: builder::sysroot::engine_build(),
                initial_engine,
            })),
        };
        if let Err(error) = writer.deliver(&hello) {
            tracing::warn!(%error, "sending HostHello over --host-control failed");
        }
        control_writer = Some(writer);

        let reader_tx = events_tx.clone();
        let reader = std::thread::Builder::new()
            .name("host-control-reader".to_owned())
            .spawn(move || {
                loop {
                    match control.recv_next_with::<ToHost>() {
                        Ok((message, fds)) => {
                            if reader_tx.send(HostEvent::Control(message, fds)).is_err() {
                                return;
                            }
                        }
                        Err(error) => {
                            tracing::info!(
                                %error,
                                "host-control reader stopped; active epoch slots continue until \
                                 natural exit"
                            );
                            let _ = reader_tx.send(HostEvent::ControlClosed);
                            return;
                        }
                    }
                }
            })
            .map_err(|error| HostFault {
                reason: format!("spawning host-control reader thread: {error}"),
                sticky_fault: false,
                _wedged_engine: None,
            })?;
        control_reader = Some(reader);
    }

    let mut exiting = false;
    let mut sticky_faulted = false;

    while let Ok(event) = events_rx.recv() {
        match event {
            HostEvent::ControlClosed => {
                // Daemon hot-restart closes the control socket while serving epochs stay live:
                // stop accepting new SpawnEpochs, never kill active slots.
                control_writer = None;
            }
            HostEvent::Terminate => {
                tracing::info!(
                    active_slots = slots.len(),
                    "EngineHost received SIGTERM; broadcasting orderly stop to all active slots"
                );
                exiting = true;
                for slot in slots.values() {
                    slot.shutting_down.store(true, Ordering::Release);
                    let _ = slot.inbox.send(Input::Terminate);
                }
            }
            HostEvent::Control(message, fds) => match message.kind {
                Some(to_host::Kind::SpawnEpoch(req)) => {
                    let request_id = req.request_id;
                    let engine = req.engine;
                    if exiting || sticky_faulted {
                        drop(fds);
                        send_from_host(
                            &mut control_writer,
                            from_host::Kind::EpochSpawned(EpochSpawned {
                                request_id,
                                engine,
                                error: "host is exiting and cannot accept new epoch slots"
                                    .to_owned(),
                            }),
                        );
                        continue;
                    }
                    let health = runtime.health();
                    if !health.is_healthy() {
                        sticky_faulted = true;
                        drop(fds);
                        send_from_host(
                            &mut control_writer,
                            from_host::Kind::EpochSpawned(EpochSpawned {
                                request_id,
                                engine,
                                error: format!("host device runtime has sticky fault: {health:?}"),
                            }),
                        );
                        continue;
                    }
                    let payload = match parse_spawn_epoch(req, fds) {
                        Ok(payload) => payload,
                        Err(error) => {
                            send_from_host(
                                &mut control_writer,
                                from_host::Kind::EpochSpawned(EpochSpawned {
                                    request_id,
                                    engine,
                                    error: format!("{error:#}"),
                                }),
                            );
                            continue;
                        }
                    };
                    let target_engine = payload.launch.engine;
                    if slots.contains_key(&target_engine) {
                        send_from_host(
                            &mut control_writer,
                            from_host::Kind::EpochSpawned(EpochSpawned {
                                request_id,
                                engine: target_engine,
                                error: format!(
                                    "epoch slot {target_engine} is already active in this host"
                                ),
                            }),
                        );
                        continue;
                    }

                    let target_deployment = payload.launch.deployment.clone();
                    let target_epoch = payload.launch.epoch;
                    let target_sig = SlotModelSignature::of(&payload.launch.engine_config);
                    lock(&slot_models)
                        .insert((target_deployment.clone(), target_epoch), target_sig);
                    let scope = ops::SourceScope::new();
                    match spawn_slot(payload, Arc::clone(&runtime), scope, slot_done_tx.clone()) {
                        Ok(handle) => {
                            slots.insert(target_engine, handle);
                            slot_deployments.insert(target_engine, target_deployment);
                            send_from_host(
                                &mut control_writer,
                                from_host::Kind::EpochSpawned(EpochSpawned {
                                    request_id,
                                    engine: target_engine,
                                    error: String::new(),
                                }),
                            );
                        }
                        Err(error) => {
                            lock(&slot_models).remove(&(target_deployment, target_epoch));
                            send_from_host(
                                &mut control_writer,
                                from_host::Kind::EpochSpawned(EpochSpawned {
                                    request_id,
                                    engine: target_engine,
                                    error: format!("{error:#}"),
                                }),
                            );
                        }
                    }
                }
                Some(to_host::Kind::StopEpoch(stop)) => {
                    if let Some(slot) = slots.get(&stop.engine) {
                        tracing::info!(
                            engine = stop.engine,
                            reason = %stop.reason,
                            "stopping epoch slot inside EngineHost"
                        );
                        slot.shutting_down.store(true, Ordering::Release);
                        let _ = slot.inbox.send(Input::Terminate);
                    } else {
                        tracing::debug!(
                            engine = stop.engine,
                            "ignoring StopEpoch for already-exited slot"
                        );
                    }
                }
                None => {}
            },
            HostEvent::SlotDone(done) => {
                let removed = slots.remove(&done.engine);
                if let Some(deployment) = slot_deployments.remove(&done.engine) {
                    lock(&slot_models).remove(&(deployment.clone(), done.epoch));
                    crate::scheduler::prefix_seed::unregister_epoch(&deployment, done.epoch);
                }

                let health = runtime.health();
                let is_sticky = done.sticky_fault || !health.is_healthy();
                if is_sticky {
                    let reason = if !done.reason.is_empty() {
                        done.reason
                    } else {
                        format!("host runtime entered sticky gpu fault: {health:?}")
                    };
                    let code = if done.code != 0 { done.code } else { 1 };
                    send_from_host(
                        &mut control_writer,
                        from_host::Kind::EpochExited(EpochExited {
                            engine: done.engine,
                            code,
                            reason: reason.clone(),
                            sticky_fault: true,
                        }),
                    );
                    if let Some(writer) = control_writer.take() {
                        writer.shutdown();
                    }
                    state_shared_memory();
                    // Do not join potentially wedged slot threads or call `reset_devices_on_exit`
                    // on a sticky device fault; return immediately so the host process exits.
                    return Err(HostFault {
                        reason,
                        sticky_fault: true,
                        _wedged_engine: done.wedged_engine,
                    });
                }

                if let Some(handle) = removed {
                    let _ = handle.thread.join();
                }
                if done.code != 0 && !slots.is_empty() {
                    tracing::warn!(
                        engine = done.engine,
                        epoch = done.epoch,
                        remaining_slots = slots.len(),
                        reason = %done.reason,
                        "failed epoch slot retired cleanly without tainting EngineHost; active \
                         sibling slots continue serving"
                    );
                }
                send_from_host(
                    &mut control_writer,
                    from_host::Kind::EpochExited(EpochExited {
                        engine: done.engine,
                        code: done.code,
                        reason: done.reason.clone(),
                        sticky_fault: false,
                    }),
                );

                if slots.is_empty() {
                    // Reject any SpawnEpoch already queued in `events_rx` before closing the
                    // control channel so the daemon immediately falls back to spawning a fresh
                    // host without racing on EOF.
                    while let Ok(queued) = events_rx.try_recv() {
                        if let HostEvent::Control(
                            ToHost {
                                kind: Some(to_host::Kind::SpawnEpoch(req)),
                            },
                            fds,
                        ) = queued
                        {
                            drop(fds);
                            send_from_host(
                                &mut control_writer,
                                from_host::Kind::EpochSpawned(EpochSpawned {
                                    request_id: req.request_id,
                                    engine: req.engine,
                                    error: "host is exiting after last epoch slot retired"
                                        .to_owned(),
                                }),
                            );
                        }
                    }
                    if let Some(writer) = control_writer.take() {
                        writer.shutdown();
                    }
                    if let Err(error) = runtime.shutdown() {
                        tracing::warn!(%error, "DeviceRuntime::shutdown reported an error");
                    }
                    // SAFETY: every active epoch slot has exited and its control/worker/scheduler
                    // threads have joined; no device work remains in this process.
                    if let Err(error) = unsafe { runtime.reset_devices_on_exit() } {
                        tracing::warn!(
                            %error,
                            "DeviceRuntime::reset_devices_on_exit reported an error"
                        );
                    }
                    drop(slot_done_tx);
                    drop(events_tx);
                    if let Some(reader) = control_reader.take() {
                        let _ = reader.join();
                    }
                    let _ = slot_done_forwarder.join();
                    if done.code != 0 {
                        return Err(HostFault {
                            reason: done.reason,
                            sticky_fault: false,
                            _wedged_engine: done.wedged_engine,
                        });
                    }
                    return Ok(());
                }
            }
        }
    }

    Ok(())
}

/// Runs the production resident `EngineHost` session for `initial_launch` and optional
/// `--host-control` Unix socketpair `host_control`, returning the terminal outcome without
/// terminating the OS process.
///
/// `command::serve` owns the fast `libc::_exit` boundary so library callers and tests receive a
/// normal `Result`. On error, the tuple carries `(reason, sticky_fault, wedged_engine)`.
pub(crate) fn run_host_session(
    initial_launch: EngineArgs,
    host_control: Option<Connection>,
) -> std::result::Result<(), (String, bool, Option<Box<super::Engine>>)> {
    // A deployment that checks its device interface checks every device operation of the
    // process, so the ledger starts before the first one.
    if initial_launch.engine_config.worker.device_check
        && let Err(error) = platform::trace::check_device_interface()
            .context("checking the device interface (`worker_config.device_check`)")
    {
        return Err((format!("{error:#}"), false, None));
    }
    // Every media probe of the process holds to the deployment's bound, whichever request asks.
    crate::package::media::configure_probes(&initial_launch.engine_config.media);

    let runtime =
        open_host_runtime(&initial_launch).map_err(|e| (format!("{e:#}"), false, None))?;

    run_with_runtime(
        runtime,
        initial_launch,
        host_control,
        true,
        |payload, runtime, source_scope, done_tx| {
            let (launch, req_conn, proc_conn) = payload.into_parts();
            let engine = launch.engine;
            let (inbox_tx, inbox_rx) = crossbeam_channel::unbounded();
            let slot_inbox = inbox_tx.clone();
            let shutting_down = Arc::new(AtomicBool::new(false));
            let slot_shutting_down = Arc::clone(&shutting_down);
            let mut slot_ctx = SlotContext::current();
            slot_ctx.source_scope = Some(source_scope);
            slot_ctx.runtime = Some(runtime);
            slot_ctx.shutting_down = Some(Arc::clone(&slot_shutting_down));
            let thread = std::thread::Builder::new()
                .name(format!("epoch-slot-{engine}"))
                .spawn(move || {
                    let done = super::run_slot(
                        launch,
                        (req_conn, proc_conn),
                        slot_ctx,
                        (inbox_tx, inbox_rx),
                        slot_shutting_down,
                    );
                    let _ = done_tx.send(done);
                })
                .with_context(|| format!("spawning epoch slot {engine} thread"))?;
            Ok(SlotHandle {
                inbox: slot_inbox,
                shutting_down,
                thread,
            })
        },
    )
    .map_err(|fault| (fault.reason, fault.sticky_fault, fault._wedged_engine))
}

/// Runs the production resident `EngineHost` for `initial_launch` and optional `--host-control`
/// Unix socketpair `host_control`.
///
/// # Errors
///
/// Returns an error when runtime initialization fails or the host exits on a slot or device fault.
/// Library callers always receive a normal `Result`; the `hlse engine` binary command owns fast
/// `libc::_exit` termination in [`crate::command`].
pub fn run_host(initial_launch: EngineArgs, host_control: Option<Connection>) -> Result<()> {
    match run_host_session(initial_launch, host_control) {
        Ok(()) => Ok(()),
        Err((reason, true, wedged_engine)) => {
            tracing::error!(
                error = %reason,
                "EngineHost encountered a sticky device/slot fault"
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

#[cfg(test)]
mod tests {
    use std::io::Write as _;
    use std::os::fd::AsFd as _;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::time::Duration;

    use std::num::NonZeroUsize;

    use platform::runtime::{EpochId, MockRuntime};
    use proto::config::{EngineConfig, ModelConfig, Package, ParallelConfig, World};

    use super::*;

    fn test_launch(engine: u64, epoch: u64) -> EngineArgs {
        let config = EngineConfig {
            executable: proto::BUILD.to_owned(),
            model: ModelConfig {
                model: "test-model".to_owned(),
                root: None,
                locks: proto::checkpoint::Locks::default(),
                base: None,
                lora_path: None,
                max_model_len: 64,
                dtype: proto::request::ModelDtype::BFloat16,
                generation_limits: Default::default(),
                bos: 1,
                eos: vec![2],
            },
            parallel: ParallelConfig {
                tensor_parallel_size: NonZeroUsize::MIN,
                data_parallel_size: NonZeroUsize::MIN,
                engine_host: "test-host".to_owned(),
                worker_groups: Vec::new(),
            },
            max_running_requests: NonZeroUsize::MIN,
            max_num_batched_tokens: None,
            max_logprobs: 1,
            device: proto::config::DeviceConfig {
                device: proto::config::DeviceKind::Cpu,
                ..Default::default()
            },
            scheduler: Default::default(),
            media: Default::default(),
            mem_fraction_static: 0.9,
            load: Default::default(),
            kv_cache: Default::default(),
            moe: Default::default(),
            cuda_graph: Default::default(),
            builder: Default::default(),
            worker: Default::default(),
            sanitizer: Default::default(),
            speculative: Default::default(),
            video: Default::default(),
            processor_options: Default::default(),
            chat: Default::default(),
            profiling: Default::default(),
            kv_events: Default::default(),
            package: None,
            builtins: Package {
                directory: String::new(),
                digest: String::new(),
                kernels: Default::default(),
            },
        };
        let mut launch = EngineArgs::new(config);
        launch.engine = engine;
        launch.epoch = epoch;
        launch.host = "test-host".to_owned();
        launch.deployment = "test-deployment".to_owned();
        launch
    }

    fn sealed_launch_memfd(launch: &EngineArgs) -> OwnedFd {
        let bytes = serde_json::to_vec(launch).expect("serialize test EngineArgs");
        let name = std::ffi::CString::new("test-spawn-launch").expect("valid CString");
        // SAFETY: valid nul-terminated name and supported memfd flags on Linux.
        let fd = unsafe {
            libc::memfd_create(name.as_ptr(), libc::MFD_CLOEXEC | libc::MFD_ALLOW_SEALING)
        };
        assert!(fd >= 0, "memfd_create failed");
        // SAFETY: `fd` is a newly created valid file descriptor owned here.
        let owned = unsafe { <OwnedFd as std::os::fd::FromRawFd>::from_raw_fd(fd) };
        let mut file = std::fs::File::from(owned);
        file.write_all(&bytes).expect("write launch memfd");
        file.seek(SeekFrom::Start(0)).expect("rewind launch memfd");
        // SAFETY: valid memfd descriptor with `MFD_ALLOW_SEALING`.
        unsafe {
            libc::fcntl(
                std::os::fd::AsRawFd::as_raw_fd(&file),
                libc::F_ADD_SEALS,
                libc::F_SEAL_SEAL | libc::F_SEAL_SHRINK | libc::F_SEAL_GROW | libc::F_SEAL_WRITE,
            );
        }
        OwnedFd::from(file)
    }

    fn mock_runtime() -> Arc<MockRuntime> {
        let config = RuntimeConfig {
            devices: vec![DeviceId(0), DeviceId(1)],
            slab_bytes: None,
            preallocate_bytes: Vec::new(),
        };
        Arc::new(MockRuntime::open(DeviceKind::Cpu, &config).expect("open MockRuntime"))
    }

    #[test]
    fn multi_slot_coexistence_refcounts_runtime_reset_and_recycles_slabs() {
        let rt = mock_runtime();
        let rt_dyn: Arc<dyn DeviceRuntime> = Arc::clone(&rt) as Arc<dyn DeviceRuntime>;
        let (daemon_sock, host_sock) = UnixStream::pair().expect("UnixStream::pair");
        let mut daemon = Connection::new(daemon_sock).expect("daemon Connection");
        let host_conn = Connection::new(host_sock).expect("host Connection");

        let slab_bytes = rt
            .slab_pool()
            .slab_bytes(DeviceId(0))
            .expect("default slab size") as u64;

        let mut launch1 = test_launch(1, 10);
        launch1.deployment = "test-deployment-coexist".to_owned();
        launch1.engine_config.kv_cache.prefix_caching = true;

        let (ctx_tx, ctx_rx) = crossbeam_channel::unbounded::<SlotContext>();
        let rt_host = Arc::clone(&rt_dyn);
        let host_thread = std::thread::spawn(move || {
            run_with_runtime(
                rt_host,
                launch1,
                Some(host_conn),
                false,
                move |payload, runtime, scope, done_tx| {
                    let (launch, _, _) = payload.into_parts();
                    let engine = launch.engine;
                    let epoch = launch.epoch;
                    let (tx, rx) = crossbeam_channel::unbounded();
                    let shutting_down = Arc::new(AtomicBool::new(false));
                    let slot_shutting_down = Arc::clone(&shutting_down);
                    let mut slot_ctx = SlotContext::current();
                    slot_ctx.source_scope = Some(scope);
                    slot_ctx.runtime = Some(Arc::clone(&runtime));
                    let _ = ctx_tx.send(slot_ctx.clone());
                    let thread = std::thread::spawn(move || {
                        let _ctx = slot_ctx.enter();
                        assert!(has_runtime());
                        assert!(current_device_buffers().is_some());
                        assert!(ops::current_scope().is_some());
                        // Lease one physical slab for this epoch slot; dropping the lease on slot
                        // exit returns it to `SlabPool` with zero driver deallocations.
                        let _lease = runtime
                            .slab_pool()
                            .acquire_slabs(EpochId(epoch), DeviceId(0), 1)
                            .expect("acquire slab for epoch slot");
                        // Wait until StopEpoch sends Input::Terminate; `shutting_down` must
                        // already be set synchronously by `EngineHost` before the wakeup arrives.
                        while let Ok(input) = rx.recv() {
                            if matches!(input, Input::Terminate) {
                                assert!(
                                    slot_shutting_down.load(Ordering::Acquire),
                                    "EngineHost must flip shutting_down synchronously before \
                                     queuing Input::Terminate"
                                );
                                break;
                            }
                        }
                        let _ = done_tx.send(SlotDone {
                            engine,
                            epoch,
                            code: 0,
                            reason: String::new(),
                            sticky_fault: false,
                            wedged_engine: None,
                        });
                    });
                    Ok(SlotHandle {
                        inbox: tx,
                        shutting_down,
                        thread,
                    })
                },
            )
        });

        // 1. Expect HostHello for initial_engine = 1.
        let hello: FromHost = daemon
            .recv(Duration::from_secs(5))
            .expect("recv HostHello")
            .expect("HostHello frame");
        match hello.kind {
            Some(from_host::Kind::Hello(h)) => {
                assert_eq!(h.initial_engine, 1);
                assert_eq!(h.newest, proto::EPOCH_SLOTS);
            }
            other => panic!("expected HostHello, got {other:?}"),
        }

        // 2. Spawn EpochSlot 2 via sealed memfd over SCM_RIGHTS.
        let mut launch2 = test_launch(2, 20);
        launch2.deployment = "test-deployment-coexist".to_owned();
        launch2.engine_config.kv_cache.prefix_caching = true;
        let memfd = sealed_launch_memfd(&launch2);
        let spawn_msg = ToHost {
            kind: Some(to_host::Kind::SpawnEpoch(SpawnEpoch {
                request_id: 7,
                engine: 2,
                inherited_count: 0,
                has_req_fd: false,
                has_proc_fd: false,
                launch: Vec::new(),
            })),
        };
        daemon
            .send_with(&spawn_msg, &[memfd.as_fd()])
            .expect("send SpawnEpoch");
        daemon.flush().expect("flush SpawnEpoch");

        let spawned: FromHost = daemon
            .recv(Duration::from_secs(5))
            .expect("recv EpochSpawned")
            .expect("EpochSpawned frame");
        match spawned.kind {
            Some(from_host::Kind::EpochSpawned(ack)) => {
                assert_eq!(ack.request_id, 7);
                assert_eq!(ack.engine, 2);
                assert!(
                    ack.error.is_empty(),
                    "unexpected spawn error: {}",
                    ack.error
                );
            }
            other => panic!("expected EpochSpawned, got {other:?}"),
        }

        // Wait briefly for both slots to hold their leased slabs.
        for _ in 0..100 {
            if rt.slab_pool().stats(DeviceId(0)).leased_slabs == 2 {
                break;
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        assert_eq!(rt.slab_pool().stats(DeviceId(0)).leased_slabs, 2);
        assert_eq!(
            rt.slab_pool().epoch_bytes(EpochId(10), DeviceId(0)),
            slab_bytes
        );
        assert_eq!(
            rt.slab_pool().epoch_bytes(EpochId(20), DeviceId(0)),
            slab_bytes
        );
        // Outside the host's SlotContext, neither runtime nor slot_models leak globally.
        assert!(!has_runtime());
        assert!(!slots_prefix_compatible("test-deployment-coexist", 10, 20));
        let host_ctx = ctx_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("host slot context");
        {
            let _entered = host_ctx.enter();
            assert!(slots_prefix_compatible("test-deployment-coexist", 10, 20));
        }
        assert!(!rt.was_reset());

        // 3. Stop Slot 1 (non-last): runtime MUST NOT reset; Slot 1's slab returns to free list.
        daemon
            .deliver(&ToHost {
                kind: Some(to_host::Kind::StopEpoch(proto::process::StopEpoch {
                    engine: 1,
                    reason: "handoff retired".to_owned(),
                })),
            })
            .expect("send StopEpoch(1)");

        let exited1: FromHost = daemon
            .recv(Duration::from_secs(5))
            .expect("recv EpochExited(1)")
            .expect("EpochExited(1) frame");
        match exited1.kind {
            Some(from_host::Kind::EpochExited(ex)) => {
                assert_eq!(ex.engine, 1);
                assert_eq!(ex.code, 0);
                assert!(!ex.sticky_fault);
            }
            other => panic!("expected EpochExited(1), got {other:?}"),
        }
        assert!(
            !rt.was_reset(),
            "non-last slot exit must NEVER reset DeviceRuntime"
        );
        assert_eq!(rt.slab_pool().epoch_bytes(EpochId(10), DeviceId(0)), 0);
        assert_eq!(
            rt.slab_pool().epoch_bytes(EpochId(20), DeviceId(0)),
            slab_bytes
        );
        assert_eq!(rt.slab_pool().stats(DeviceId(0)).free_slabs, 1);
        {
            let _entered = host_ctx.enter();
            assert!(!slots_prefix_compatible("test-deployment-coexist", 10, 20));
        }

        // 4. Stop Slot 2 (last): runtime MUST reset cleanly and host thread exits Ok(()).
        daemon
            .deliver(&ToHost {
                kind: Some(to_host::Kind::StopEpoch(proto::process::StopEpoch {
                    engine: 2,
                    reason: "planned stop".to_owned(),
                })),
            })
            .expect("send StopEpoch(2)");

        let exited2: FromHost = daemon
            .recv(Duration::from_secs(5))
            .expect("recv EpochExited(2)")
            .expect("EpochExited(2) frame");
        match exited2.kind {
            Some(from_host::Kind::EpochExited(ex)) => {
                assert_eq!(ex.engine, 2);
                assert_eq!(ex.code, 0);
                assert!(!ex.sticky_fault);
            }
            other => panic!("expected EpochExited(2), got {other:?}"),
        }

        host_thread
            .join()
            .expect("join host thread")
            .expect("host exited cleanly");
        assert!(rt.was_reset(), "last slot exit MUST reset DeviceRuntime");
        assert_eq!(rt.slab_pool().stats(DeviceId(0)).total_slabs, 0);
    }

    #[test]
    fn sticky_fault_exits_host_immediately_with_sticky_flag() {
        let rt = mock_runtime();
        let rt_dyn: Arc<dyn DeviceRuntime> = Arc::clone(&rt) as Arc<dyn DeviceRuntime>;
        let (daemon_sock, host_sock) = UnixStream::pair().expect("UnixStream::pair");
        let mut daemon = Connection::new(daemon_sock).expect("daemon Connection");
        let host_conn = Connection::new(host_sock).expect("host Connection");

        let fault_rt = Arc::clone(&rt);
        let rt_host = Arc::clone(&rt_dyn);
        let host_thread = std::thread::spawn(move || {
            run_with_runtime(
                rt_host,
                test_launch(1, 10),
                Some(host_conn),
                false,
                move |payload, _runtime, _scope, done_tx| {
                    let (launch, _, _) = payload.into_parts();
                    let engine = launch.engine;
                    let epoch = launch.epoch;
                    let (tx, rx) = crossbeam_channel::unbounded();
                    let fault_rt = Arc::clone(&fault_rt);
                    let thread = std::thread::spawn(move || {
                        let _ = rx.recv();
                        fault_rt.inject_fault(DeviceId(0), "synthetic CUDA illegal address");
                        let _ = done_tx.send(SlotDone {
                            engine,
                            epoch,
                            code: 1,
                            reason: "device 0 sticky fault".to_owned(),
                            sticky_fault: true,
                            wedged_engine: None,
                        });
                    });
                    Ok(SlotHandle {
                        inbox: tx,
                        shutting_down: Arc::new(AtomicBool::new(false)),
                        thread,
                    })
                },
            )
        });

        let _hello: FromHost = daemon
            .recv(Duration::from_secs(5))
            .expect("recv HostHello")
            .expect("HostHello");

        // Trigger the slot fault via StopEpoch wakeup.
        daemon
            .deliver(&ToHost {
                kind: Some(to_host::Kind::StopEpoch(proto::process::StopEpoch {
                    engine: 1,
                    reason: "trigger fault".to_owned(),
                })),
            })
            .expect("send trigger");

        let exited: FromHost = daemon
            .recv(Duration::from_secs(5))
            .expect("recv sticky EpochExited")
            .expect("EpochExited");
        match exited.kind {
            Some(from_host::Kind::EpochExited(ex)) => {
                assert_eq!(ex.engine, 1);
                assert_eq!(ex.code, 1);
                assert!(ex.sticky_fault);
                assert!(ex.reason.contains("sticky fault"));
            }
            other => panic!("expected sticky EpochExited, got {other:?}"),
        }

        let fault = host_thread
            .join()
            .expect("join host thread")
            .expect_err("sticky fault must return Err(HostFault)");
        assert!(fault.sticky_fault);
        assert!(
            !rt.was_reset(),
            "sticky fault must terminate immediately without blocking on reset_devices_on_exit"
        );
    }

    #[test]
    fn non_last_clean_slot_failure_keeps_sibling_alive_and_control_eof_does_not_kill_slots() {
        let rt = mock_runtime();
        let rt_dyn: Arc<dyn DeviceRuntime> = Arc::clone(&rt) as Arc<dyn DeviceRuntime>;
        let (daemon_sock, host_sock) = UnixStream::pair().expect("UnixStream::pair");
        let mut daemon = Connection::new(daemon_sock).expect("daemon Connection");
        let host_conn = Connection::new(host_sock).expect("host Connection");

        let release_slot1 = Arc::new(AtomicBool::new(false));
        let release_slot1_child = Arc::clone(&release_slot1);

        let rt_host = Arc::clone(&rt_dyn);
        let host_thread = std::thread::spawn(move || {
            run_with_runtime(
                rt_host,
                test_launch(1, 10),
                Some(host_conn),
                false,
                move |payload, _runtime, _scope, done_tx| {
                    let (launch, _, _) = payload.into_parts();
                    let engine = launch.engine;
                    let epoch = launch.epoch;
                    let (tx, _rx) = crossbeam_channel::unbounded();
                    let release = Arc::clone(&release_slot1_child);
                    let thread = std::thread::spawn(move || {
                        if engine == 2 {
                            // Clean start failure before Engine existed (e.g. claim refused).
                            let _ = done_tx.send(SlotDone {
                                engine,
                                epoch,
                                code: 1,
                                reason: "claim refused".to_owned(),
                                sticky_fault: false,
                                wedged_engine: None,
                            });
                            return;
                        }
                        while !release.load(Ordering::Acquire) {
                            std::thread::sleep(Duration::from_millis(5));
                        }
                        let _ = done_tx.send(SlotDone {
                            engine,
                            epoch,
                            code: 0,
                            reason: String::new(),
                            sticky_fault: false,
                            wedged_engine: None,
                        });
                    });
                    Ok(SlotHandle {
                        inbox: tx,
                        shutting_down: Arc::new(AtomicBool::new(false)),
                        thread,
                    })
                },
            )
        });

        let _hello: FromHost = daemon
            .recv(Duration::from_secs(5))
            .expect("recv HostHello")
            .expect("HostHello");

        // Spawn Slot 2 (inline JSON fallback), which fails cleanly without sticky fault.
        let launch2 = test_launch(2, 20);
        daemon
            .deliver(&ToHost {
                kind: Some(to_host::Kind::SpawnEpoch(SpawnEpoch {
                    request_id: 99,
                    engine: 2,
                    inherited_count: 0,
                    has_req_fd: false,
                    has_proc_fd: false,
                    launch: serde_json::to_vec(&launch2).expect("json"),
                })),
            })
            .expect("send SpawnEpoch(2)");

        let ack: FromHost = daemon
            .recv(Duration::from_secs(5))
            .expect("recv ack")
            .expect("ack");
        assert!(matches!(
            ack.kind,
            Some(from_host::Kind::EpochSpawned(EpochSpawned { ref error, .. })) if error.is_empty()
        ));

        let ex2: FromHost = daemon
            .recv(Duration::from_secs(5))
            .expect("recv ex2")
            .expect("ex2");
        match ex2.kind {
            Some(from_host::Kind::EpochExited(ex)) => {
                assert_eq!(ex.engine, 2);
                assert_eq!(ex.code, 1);
                assert!(!ex.sticky_fault);
            }
            other => panic!("expected clean EpochExited(2), got {other:?}"),
        }

        // Simulate daemon hot-restart closing `--host-control` while Slot 1 is still active.
        drop(daemon);
        std::thread::sleep(Duration::from_millis(25));
        assert!(
            !rt.was_reset(),
            "closing --host-control must not kill active Slot 1 or reset DeviceRuntime"
        );

        // Now let Slot 1 retire cleanly.
        release_slot1.store(true, Ordering::Release);
        host_thread
            .join()
            .expect("join host")
            .expect("clean host exit");
        assert!(rt.was_reset());
    }

    #[test]
    fn parse_spawn_epoch_unpacks_inherited_world_and_preconnected_fds() {
        let mut launch = test_launch(5, 50);
        launch.world = Some(World {
            scheduler: 5,
            channel: "127.0.0.1:0".to_owned(),
            store: "127.0.0.1:0".to_owned(),
            peers: 1,
            inherited: None,
        });
        let memfd = sealed_launch_memfd(&launch);
        let (w1, _w1_peer) = UnixStream::pair().expect("pair");
        let (w2, _w2_peer) = UnixStream::pair().expect("pair");
        let (req_sock, _req_peer) = UnixStream::pair().expect("pair");
        let (proc_sock, _proc_peer) = UnixStream::pair().expect("pair");

        let req = SpawnEpoch {
            request_id: 1,
            engine: 5,
            inherited_count: 2,
            has_req_fd: true,
            has_proc_fd: true,
            launch: Vec::new(),
        };
        let payload = parse_spawn_epoch(
            req,
            vec![
                memfd,
                OwnedFd::from(w1),
                OwnedFd::from(w2),
                OwnedFd::from(req_sock),
                OwnedFd::from(proc_sock),
            ],
        )
        .expect("parse_spawn_epoch");

        let (parsed_launch, req_conn, proc_conn) = payload.into_parts();
        assert_eq!(parsed_launch.engine, 5);
        assert!(req_conn.is_some());
        assert!(proc_conn.is_some());
        let sockets = parsed_launch
            .world
            .expect("world")
            .inherited
            .expect("inherited sockets");
        assert!(sockets.channel >= 0);
        assert!(sockets.store >= 0);
        // Clean up the raw fds created in this unit test.
        // SAFETY: both fds were converted from OwnedFd above and are not referenced elsewhere.
        unsafe {
            libc::close(sockets.channel);
            libc::close(sockets.store);
        }
    }

    #[test]
    fn spawn_epoch_rejected_when_host_has_sticky_fault_or_duplicate_engine() {
        let rt = mock_runtime();
        let rt_dyn: Arc<dyn DeviceRuntime> = Arc::clone(&rt) as Arc<dyn DeviceRuntime>;
        let (daemon_sock, host_sock) = UnixStream::pair().expect("UnixStream::pair");
        let mut daemon = Connection::new(daemon_sock).expect("daemon Connection");
        let host_conn = Connection::new(host_sock).expect("host Connection");

        let rt_host = Arc::clone(&rt_dyn);
        let host_thread = std::thread::spawn(move || {
            run_with_runtime(
                rt_host,
                test_launch(1, 10),
                Some(host_conn),
                false,
                |payload, _runtime, _scope, done_tx| {
                    let (launch, _, _) = payload.into_parts();
                    let engine = launch.engine;
                    let epoch = launch.epoch;
                    let (tx, rx) = crossbeam_channel::unbounded();
                    let thread = std::thread::spawn(move || {
                        while let Ok(input) = rx.recv() {
                            if matches!(input, Input::Terminate) {
                                break;
                            }
                        }
                        let _ = done_tx.send(SlotDone {
                            engine,
                            epoch,
                            code: 0,
                            reason: String::new(),
                            sticky_fault: false,
                            wedged_engine: None,
                        });
                    });
                    Ok(SlotHandle {
                        inbox: tx,
                        shutting_down: Arc::new(AtomicBool::new(false)),
                        thread,
                    })
                },
            )
        });

        let _hello: FromHost = daemon
            .recv(Duration::from_secs(5))
            .expect("recv HostHello")
            .expect("HostHello");

        // Duplicate engine id 1 must be refused cleanly.
        daemon
            .deliver(&ToHost {
                kind: Some(to_host::Kind::SpawnEpoch(SpawnEpoch {
                    request_id: 10,
                    engine: 1,
                    inherited_count: 0,
                    has_req_fd: false,
                    has_proc_fd: false,
                    launch: serde_json::to_vec(&test_launch(1, 11)).expect("json"),
                })),
            })
            .expect("send duplicate SpawnEpoch");
        let dup_ack: FromHost = daemon
            .recv(Duration::from_secs(5))
            .expect("recv dup ack")
            .expect("dup ack");
        match dup_ack.kind {
            Some(from_host::Kind::EpochSpawned(ack)) => {
                assert_eq!(ack.request_id, 10);
                assert!(ack.error.contains("already active"), "got: {}", ack.error);
            }
            other => panic!("expected duplicate EpochSpawned refusal, got {other:?}"),
        }

        // Inject sticky fault into runtime -> subsequent SpawnEpoch must be refused immediately.
        rt.inject_fault(DeviceId(0), "synthetic fault before spawn");
        daemon
            .deliver(&ToHost {
                kind: Some(to_host::Kind::SpawnEpoch(SpawnEpoch {
                    request_id: 11,
                    engine: 2,
                    inherited_count: 0,
                    has_req_fd: false,
                    has_proc_fd: false,
                    launch: serde_json::to_vec(&test_launch(2, 20)).expect("json"),
                })),
            })
            .expect("send SpawnEpoch after fault");
        let fault_ack: FromHost = daemon
            .recv(Duration::from_secs(5))
            .expect("recv fault ack")
            .expect("fault ack");
        match fault_ack.kind {
            Some(from_host::Kind::EpochSpawned(ack)) => {
                assert_eq!(ack.request_id, 11);
                assert!(ack.error.contains("sticky fault"), "got: {}", ack.error);
            }
            other => panic!("expected sticky-fault EpochSpawned refusal, got {other:?}"),
        }

        // Stop Slot 1 -> because runtime health is sticky faulted, host exits with sticky_fault=true.
        daemon
            .deliver(&ToHost {
                kind: Some(to_host::Kind::StopEpoch(proto::process::StopEpoch {
                    engine: 1,
                    reason: "drain".to_owned(),
                })),
            })
            .expect("send StopEpoch(1)");
        let ex: FromHost = daemon
            .recv(Duration::from_secs(5))
            .expect("recv sticky EpochExited")
            .expect("sticky EpochExited");
        match ex.kind {
            Some(from_host::Kind::EpochExited(ex)) => {
                assert!(ex.sticky_fault);
                assert_eq!(ex.code, 1);
            }
            other => panic!("expected sticky EpochExited, got {other:?}"),
        }
        let fault = host_thread
            .join()
            .expect("join host")
            .expect_err("sticky host fault");
        assert!(fault.sticky_fault);
    }

    /// End-to-end resident `EngineHost` regression for `#1466`: when a co-resident candidate slot
    /// (`epoch=4`) has already installed its started `Engine` and is refused by the sanitizer with
    /// a numerical bound failure (`poison_tampered_bytes == 0`), `MainProcess::sanitized` +
    /// `MainProcess::end` closes only the candidate `Engine` cleanly, emits
    /// `EpochExited { code: 1, sticky_fault: false }`, keeps the serving predecessor slot
    /// (`epoch=3`) and `EngineHost` alive, and lets `EngineHost` accept a subsequent hot update.
    #[test]
    fn candidate_sanitizer_refusal_keeps_serving_slot_alive_and_accepts_next_update() {
        let rt = mock_runtime();
        let rt_dyn: Arc<dyn DeviceRuntime> = Arc::clone(&rt) as Arc<dyn DeviceRuntime>;
        let (daemon_sock, host_sock) = UnixStream::pair().expect("UnixStream::pair");
        let mut daemon = Connection::new(daemon_sock).expect("daemon Connection");
        let host_conn = Connection::new(host_sock).expect("host Connection");

        let candidate_closed = Arc::new(AtomicBool::new(false));
        let candidate_closed_slot = Arc::clone(&candidate_closed);
        let next_update_served = Arc::new(AtomicBool::new(false));
        let next_update_slot = Arc::clone(&next_update_served);

        let rt_host = Arc::clone(&rt_dyn);
        let host_thread = std::thread::spawn(move || {
            run_with_runtime(
                rt_host,
                test_launch(1, 3),
                Some(host_conn),
                false,
                move |payload, runtime, scope, done_tx| {
                    let (launch, _, _) = payload.into_parts();
                    let engine = launch.engine;
                    let epoch = launch.epoch;
                    let (tx, rx) = crossbeam_channel::unbounded();
                    let shutting_down = Arc::new(AtomicBool::new(false));
                    let slot_ctx = SlotContext {
                        source_scope: Some(scope),
                        runtime: Some(runtime),
                        shutting_down: Some(Arc::clone(&shutting_down)),
                        ..SlotContext::default()
                    };
                    let candidate_closed = Arc::clone(&candidate_closed_slot);
                    let next_update = Arc::clone(&next_update_slot);
                    let thread = std::thread::spawn(move || {
                        let _guard = slot_ctx.enter();
                        if engine == 2 {
                            // Exercise the real `MainProcess::sanitized` -> `MainProcess::end`
                            // path with a started `Engine` installed on the candidate slot.
                            let (eng_req, _dm_req) = UnixStream::pair().unwrap();
                            let (eng_proc, _dm_proc) = UnixStream::pair().unwrap();
                            let mut cand_launch = launch;
                            cand_launch.predecessor = Some(proto::request::wire::Predecessor {
                                epoch: 3,
                                ..Default::default()
                            });
                            let mut main = super::super::MainProcess::new(
                                Connection::new(eng_req).unwrap(),
                                std::num::NonZeroU32::MIN,
                                proto::Version(proto::ENGINE_INTERFACE.newest()),
                                Connection::new(eng_proc).unwrap(),
                                cand_launch.clone(),
                            )
                            .unwrap();
                            main.engine = Some(super::super::tests::started_test_engine(
                                &cand_launch.engine_config,
                                Box::new(move || {
                                    candidate_closed.store(true, Ordering::Release);
                                    Ok(())
                                }),
                            ));
                            main.sanitized(Ok(Some(super::super::tests::sanitizer_refusal(0))));
                            let ending = main.shutdown.take_ending().expect("ending error");
                            let failed = main.end(ending).expect_err("candidate refused");
                            let sticky_fault = failed.sticky_fault || failed.engine.is_some();
                            let _ = done_tx.send(SlotDone {
                                engine,
                                epoch,
                                code: 1,
                                reason: format!("{:#}", failed.error),
                                sticky_fault,
                                wedged_engine: failed.engine,
                            });
                            return;
                        }
                        if engine == 3 {
                            next_update.store(true, Ordering::Release);
                        }
                        let _ = rx.recv();
                        let _ = done_tx.send(SlotDone {
                            engine,
                            epoch,
                            code: 0,
                            reason: String::new(),
                            sticky_fault: false,
                            wedged_engine: None,
                        });
                    });
                    Ok(SlotHandle {
                        inbox: tx,
                        shutting_down,
                        thread,
                    })
                },
            )
        });

        let _hello: FromHost = daemon
            .recv(Duration::from_secs(5))
            .expect("recv HostHello")
            .expect("HostHello");

        // Spawn candidate Slot 2 (`epoch=4`), which hits a numerical sanitizer refusal.
        let launch2 = test_launch(2, 4);
        daemon
            .deliver(&ToHost {
                kind: Some(to_host::Kind::SpawnEpoch(SpawnEpoch {
                    request_id: 201,
                    engine: 2,
                    inherited_count: 0,
                    has_req_fd: false,
                    has_proc_fd: false,
                    launch: serde_json::to_vec(&launch2).expect("json"),
                })),
            })
            .expect("send SpawnEpoch(2)");
        let ack2: FromHost = daemon
            .recv(Duration::from_secs(5))
            .expect("recv ack2")
            .expect("ack2");
        assert!(matches!(
            ack2.kind,
            Some(from_host::Kind::EpochSpawned(EpochSpawned { ref error, .. })) if error.is_empty()
        ));

        let ex2: FromHost = daemon
            .recv(Duration::from_secs(5))
            .expect("recv ex2")
            .expect("ex2");
        match ex2.kind {
            Some(from_host::Kind::EpochExited(ex)) => {
                assert_eq!(ex.engine, 2);
                assert_eq!(ex.code, 1);
                assert!(!ex.sticky_fault, "numerical refusal must be non-sticky");
                assert!(ex.reason.contains("d_mean 0.011508"));
            }
            other => panic!("expected clean EpochExited(2), got {other:?}"),
        }
        assert!(
            candidate_closed.load(Ordering::Acquire),
            "candidate Engine::close must run before EpochExited"
        );
        assert!(
            !rt.was_reset(),
            "serving predecessor Slot 1 must keep EngineHost and DeviceRuntime alive"
        );

        // EngineHost remains healthy and immediately accepts a subsequent hot update (Slot 3).
        let launch3 = test_launch(3, 5);
        daemon
            .deliver(&ToHost {
                kind: Some(to_host::Kind::SpawnEpoch(SpawnEpoch {
                    request_id: 202,
                    engine: 3,
                    inherited_count: 0,
                    has_req_fd: false,
                    has_proc_fd: false,
                    launch: serde_json::to_vec(&launch3).expect("json"),
                })),
            })
            .expect("send SpawnEpoch(3)");
        let ack3: FromHost = daemon
            .recv(Duration::from_secs(5))
            .expect("recv ack3")
            .expect("ack3");
        assert!(matches!(
            ack3.kind,
            Some(from_host::Kind::EpochSpawned(EpochSpawned { ref error, .. })) if error.is_empty()
        ));

        // Stop Slot 3 and Slot 1 cleanly.
        for engine in [3_u64, 1_u64] {
            daemon
                .deliver(&ToHost {
                    kind: Some(to_host::Kind::StopEpoch(proto::process::StopEpoch {
                        engine,
                        reason: "orderly stop".to_owned(),
                    })),
                })
                .expect("send StopEpoch");
            let ex: FromHost = daemon
                .recv(Duration::from_secs(5))
                .expect("recv EpochExited")
                .expect("EpochExited");
            match ex.kind {
                Some(from_host::Kind::EpochExited(ex)) => {
                    assert_eq!(ex.engine, engine);
                    assert_eq!(ex.code, 0);
                    assert!(!ex.sticky_fault);
                }
                other => panic!("expected clean EpochExited({engine}), got {other:?}"),
            }
        }
        assert!(next_update_served.load(Ordering::Acquire));
        host_thread
            .join()
            .expect("join host")
            .expect("clean host exit");
        assert!(rt.was_reset());
    }
}
