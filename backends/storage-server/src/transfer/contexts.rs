//! Each GPU's CUDA context, held only while the Transfer Server has work on
//! the GPU, and reserved in the GPU's quotas only while held.
//!
//! A primary context takes device storage whether or not anything runs in it
//! (the host's calibration states how much on each GPU), and the Transfer
//! Server runs on every host with a Storage Server, so it holds a context only
//! for the work that needs one, as an update's preparation does:
//!
//! - A [`Hold`] is a claim on one GPU, counted per GPU, and taking or
//!   dropping one waits for no CUDA call and no quota. Every piece of a
//!   task holds the GPUs it reads, writes or runs on; a GPU copy thread holds its
//!   GPU while its thread runs; an exposure to another host holds the GPU of
//!   each device allocation it exposes, until that host ends it.
//!   An explicit transfer session also holds its operation's GPUs between
//!   tasks, until its client closes the session or disconnects, and starts
//!   each GPU's session as it opens, on a thread of its own
//!   ([`Contexts::hold_started`]): its client opens it ahead of copies whose
//!   latency counts (an epoch update's switch), so that none of them waits
//!   for a context to start.
//! - The first use of a GPU under its holds starts a [`Session`]
//!   ([`Slot::retain`]): the context is reserved in every quota of the
//!   GPU, at the bytes the Transfer Server measured it at when it started,
//!   and then the GPU's primary context is retained. A quota that has no
//!   room for it refuses the reservation, and the use fails, so a quota never
//!   passes its quota for the context. Everything the Transfer Server
//!   creates in the context lives in the session or under one of its holds:
//!   device mappings of the server's allocations, host allocations
//!   registered for the GPU's copy engines, the RDMA registrations of device
//!   storage this host's own READs and WRITEs with another host take, and the
//!   copy threads' streams and events. Those streams are transient
//!   (`platform::Stream::transient`): a stream the platform kept idle for
//!   reuse would retain the context past its session. An exposure to another host registers
//!   its ranges apart and holds them itself, until the server ends it
//!   ([`super::network::Exposure`]): none of them stays in the session, or
//!   usable by another host, past the exposure.
//! - When the last hold of a GPU ends, its session closes ([`Slot::release`]):
//!   the registrations, then the mappings, then the context are released,
//!   the process waits for the driver calls it deferred (`platform::reclaim`),
//!   so that the driver destroyed the context and NVML lists the process on
//!   the GPU no more, and then the reservation ends. The next hold that uses the
//!   GPU starts a new session. A release waits for the driver, so the main
//!   thread hands the holds it ends to the contexts' release thread
//!   ([`Contexts::release`]), which drops them in turn.
//!
//! - A peer's staging on a GPU ([`super::staging`]) is device storage the Transfer Server
//!   creates for that peer alone, so its bytes count in every quota of the GPU too, as
//!   [`StorageTag::Staging`]: a chunk is reserved before it is created ([`Hold::reserve_staging`]),
//!   and its reservation ends once the chunk's storage is released. The chunk's hold keeps the
//!   GPU's session, and so its context's reservation, while the peer's staging lives.
//!
//! The main thread, which holds the connection to the server, places the
//! reservations ([`Reservations`]); a session starts on the thread that first uses
//! the GPU, never on the main thread, which waits for no reservation.
//!
//! An allocation the server takes back leaves every session once no piece
//! copies it ([`Contexts::forget`]), so that a GPU busy for long does not
//! keep released storage mapped.

use std::collections::HashMap;
use std::os::fd::OwnedFd;
use std::sync::{Arc, Condvar, Mutex, MutexGuard, OnceLock, mpsc};
use std::time::{Duration, Instant};

use ::storage::protocol::StorageTag;
use hlse::kv::Transport;
use platform::{DeviceId, DeviceRange, HostRegistration, PeerMapping, PrimaryContext};

use super::storage::{HostMap, Mapping};
use super::transport::{RegionHandle, RegisteredRange};

/// How long an idle GPU transfer session without cross-host RDMA registrations stays warm after
/// its last hold drops before its CUDA context and mappings are torn down. Kept warm across
/// multi-stage update lulls so consecutive transfers do not repeatedly pay `PrimaryContext::retain`
/// / teardown driver stalls; released immediately on shutdown or OOM/memory pressure.
pub const IDLE_GRACE: Duration = Duration::from_secs(180);

/// How long an idle GPU transfer session that holds cross-host NIXL or Mooncake DMABUF
/// registrations stays warm after its last hold drops. Tearing down and re-registering hundreds of
/// segmented KV regions takes tens of seconds in the RDMA driver, so cross-host sessions stay warm
/// across serving phase lulls and still release when the deployment goes idle or shuts down. The
/// registrations a session keeps are the local ends of this host's own copies with other hosts,
/// which no exposure hands another host.
pub const RDMA_IDLE_GRACE: Duration = Duration::from_secs(180);

/// A value made once, or why it could not be made.
type Once<T> = OnceLock<Result<T, String>>;

/// One GPU as its context is reserved: its device, UUID and total storage, the
/// bytes its context takes, as the host's calibration states them, and whether
/// it registers host storage for reads alone.
pub(super) struct GpuContext {
    pub(super) device: DeviceId,
    pub(super) uuid: [u8; 16],
    pub(super) total: u64,
    pub(super) read_only_registration: bool,
}

/// A ledger or device-window operation the Transfer Server's worker threads ask its main thread
/// to submit to the Storage Server.
pub(super) enum Reservation {
    /// Direct quota reservation (`StorageTag::Staging` exact pre-booked chunks).
    Quota {
        gpu: [u8; 16],
        total: u64,
        item: StorageTag,
        bytes: u64,
        response: Option<mpsc::SyncSender<Result<(), String>>>,
    },
    /// Enter the exclusive per-GPU device measurement window (`Request::WindowBegin`).
    WindowBegin {
        gpu: [u8; 16],
        response: mpsc::SyncSender<Result<(), String>>,
    },
    /// Exit the per-GPU device measurement window and settle `tag` to its measured physical
    /// `bytes` (`Request::WindowEnd`).
    WindowEnd {
        gpu: [u8; 16],
        total: u64,
        tag: StorageTag,
        bytes: u64,
        response: Option<mpsc::SyncSender<Result<(), String>>>,
    },
    /// After a CUDA OOM while retaining a context, request reclaiming at least `bytes` on `gpu`
    /// before retrying (`Request::RequestReclaim`).
    RequestReclaim {
        gpu: [u8; 16],
        bytes: u64,
        response: mpsc::SyncSender<Result<(), String>>,
    },
}

/// The way to the main thread for reservations: their queue and its wake pipe.
pub(super) struct Reservations {
    pub(super) sender: mpsc::Sender<Reservation>,
    pub(super) wake: Arc<OwnedFd>,
}

impl Reservations {
    fn send(&self, reservation: Reservation) -> Result<(), String> {
        self.sender
            .send(reservation)
            .map_err(|_| "the Transfer Server stops".to_owned())?;
        let _ = rustix::io::write(&*self.wake, b"x");
        Ok(())
    }
}

/// Idle sessions waiting out [`IDLE_GRACE`] on the reaper thread before tearing down.
struct Reaper {
    /// `(deadline, slot_index, generation)` so `Reaper` holds no reference back to `Slot`.
    pending: Vec<(Instant, usize, u64)>,
    /// Set under memory/OOM pressure to evict all idle sessions immediately rather than waiting
    /// out their grace timers.
    flush_idle: bool,
    stopping: bool,
}

/// The GPUs' contexts, one slot per GPU the process copies on.
pub(super) struct Contexts {
    slots: Vec<Arc<Slot>>,
    /// The queue of the release thread, which drops the holds the main thread
    /// ends. Closed in [`Drop`] before joining `release_thread`.
    releases: Option<mpsc::Sender<Vec<Hold>>>,
    /// Shared queue of idle GPU sessions awaiting grace-period teardown.
    reaper: Arc<(Mutex<Reaper>, Condvar)>,
    /// Background thread that drops released holds off the main thread.
    release_thread: Option<std::thread::JoinHandle<()>>,
    /// Background thread that reaps idle GPU sessions once their grace period elapses.
    reaper_thread: Option<std::thread::JoinHandle<()>>,
}

impl Drop for Contexts {
    fn drop(&mut self) {
        // Close the release channel and wait for pending holds to drop before stopping the reaper,
        // so any idle sessions scheduled by those drops are drained cleanly.
        self.releases.take();
        if let Some(handle) = self.release_thread.take()
            && handle.thread().id() != std::thread::current().id()
            && handle.join().is_err()
        {
            tracing::warn!("the GPU context release thread panicked");
        }

        let (lock, wake) = &*self.reaper;
        ::service::lock(lock).stopping = true;
        wake.notify_all();
        if let Some(handle) = self.reaper_thread.take()
            && handle.thread().id() != std::thread::current().id()
            && handle.join().is_err()
        {
            tracing::warn!("the GPU context reaper thread panicked");
        }
    }
}

impl Contexts {
    /// A slot for each of `gpus`, with no context held, reservation through
    /// `reservations`, and the release and reaper threads.
    ///
    /// # Errors
    ///
    /// Fails when either background thread cannot start (joining any thread already started).
    pub(super) fn new(gpus: Vec<GpuContext>, reservations: Reservations) -> std::io::Result<Self> {
        Self::with_grace(gpus, reservations, IDLE_GRACE, RDMA_IDLE_GRACE)
    }

    /// Constructs [`Contexts`] with explicit idle grace durations (used by [`Self::new`] with
    /// [`IDLE_GRACE`]/[`RDMA_IDLE_GRACE`] and by unit tests with short deterministic timers).
    fn with_grace(
        gpus: Vec<GpuContext>,
        reservations: Reservations,
        idle_grace: Duration,
        rdma_idle_grace: Duration,
    ) -> std::io::Result<Self> {
        let reservations = Arc::new(reservations);
        let (releases, released) = mpsc::channel::<Vec<Hold>>();
        // The thread ends when the contexts, and with them the queue's sender, drop.
        let release_thread = std::thread::Builder::new()
            .name("hlse-transfer-release".into())
            .spawn(move || {
                for holds in released {
                    drop(holds);
                }
            })?;
        let reaper = Arc::new((
            Mutex::new(Reaper {
                pending: Vec::new(),
                flush_idle: false,
                stopping: false,
            }),
            Condvar::new(),
        ));
        let slots: Vec<Arc<Slot>> = gpus
            .into_iter()
            .enumerate()
            .map(|(index, gpu)| {
                Arc::new(Slot {
                    index,
                    gpu,
                    reservations: Arc::clone(&reservations),
                    reaper: Arc::clone(&reaper),
                    idle_grace,
                    rdma_idle_grace,
                    state: Mutex::new(State {
                        holders: 0,
                        generation: 0,
                        session: None,
                        changing: false,
                    }),
                    changed: Condvar::new(),
                    staging: Mutex::new(0),
                })
            })
            .collect();
        let reap_state = Arc::clone(&reaper);
        let reap_slots = slots.clone();
        let reaper_thread = match std::thread::Builder::new()
            .name("hlse-transfer-reap".into())
            .spawn(move || reap_idle(&reap_state, &reap_slots))
        {
            Ok(handle) => handle,
            Err(error) => {
                drop(releases);
                let _ = release_thread.join();
                return Err(error);
            }
        };
        Ok(Self {
            releases: Some(releases),
            slots,
            reaper,
            release_thread: Some(release_thread),
            reaper_thread: Some(reaper_thread),
        })
    }

    /// Marks the context manager as shutting down so the idle reaper and any dropping `Hold`
    /// release GPU sessions directly without issuing `WindowBegin`/`WindowEnd` RPCs to a dead
    /// Storage Server connection.
    pub(super) fn begin_shutdown(&self) {
        let (lock, wake) = &*self.reaper;
        ::service::lock(lock).stopping = true;
        wake.notify_all();
    }

    /// Hook called when an allocation mapping drops so live GPU sessions release its entries.
    pub(super) fn forget_hook(self: &Arc<Self>) -> Arc<dyn Fn(u64) + Send + Sync> {
        let contexts = Arc::clone(self);
        Arc::new(move |id| contexts.forget(id))
    }

    /// End `holds` on the release thread: the last hold of a GPU releases its
    /// context, which waits for the driver, and the thread that ends them
    /// waits for no release.
    pub(super) fn release(&self, holds: Vec<Hold>) {
        match &self.releases {
            Some(sender) => {
                if let Err(mpsc::SendError(holds)) = sender.send(holds) {
                    // The release thread ends only with the contexts, which `self` still holds.
                    drop(holds);
                }
            }
            None => drop(holds),
        }
    }

    /// A hold on `device`; its context is retained once the hold uses it
    /// ([`Hold::session`]).
    pub(super) fn hold(&self, device: DeviceId) -> Result<Hold, String> {
        let slot = self
            .slots
            .iter()
            .find(|slot| slot.gpu.device == device)
            .ok_or_else(|| format!("{device} is not visible to the Transfer Server"))?;
        let mut state = slot.lock();
        state.holders += 1;
        state.generation = state.generation.wrapping_add(1);
        drop(state);
        Ok(Hold(Arc::new(Guard {
            slot: Arc::clone(slot),
        })))
    }

    /// A hold on `device` that starts the GPU's session at once, on a thread of
    /// its own, as an explicit transfer session's hold does: the thread keeps a
    /// clone of the hold while the session starts ([`Hold::session`]), and a
    /// task's use meanwhile waits for that start rather than starting another.
    /// A start that fails (a quota without room for the context) leaves the GPU
    /// without a session, and the first task that uses it starts one, or fails,
    /// as without the hold.
    pub(super) fn hold_started(&self, device: DeviceId) -> Result<Hold, String> {
        let hold = self.hold(device)?;
        let starter = hold.clone();
        let gpu = starter.0.slot.name();
        let spawned = std::thread::Builder::new()
            .name("hlse-transfer-start".into())
            .spawn(move || {
                if let Err(error) = starter.session() {
                    tracing::warn!(
                        %error,
                        %gpu,
                        "a transfer session did not start the GPU's context: its first task does"
                    );
                }
            });
        if let Err(error) = spawned {
            tracing::warn!(
                %error,
                "a transfer session's GPU context waits for its first task: no thread starts it"
            );
        }
        Ok(hold)
    }

    /// Drop what every live session made for the allocation `id`: the server
    /// took it back and no piece copies it any more.
    pub(super) fn forget(&self, id: u64) {
        for slot in &self.slots {
            let session = slot.lock().session.clone();
            if let Some(session) = session {
                session.forget(id);
            }
        }
    }
}

/// Signals the idle reaper to immediately tear down every idle GPU session waiting out its grace
/// timer (invoked on CUDA OOM / memory pressure so idle contexts return their device memory at
/// once instead of waiting for [`IDLE_GRACE`]).
fn flush_idle_on_pressure(reaper: &(Mutex<Reaper>, Condvar)) {
    let (lock, wake) = reaper;
    ::service::lock(lock).flush_idle = true;
    wake.notify_all();
}

/// Tears down idle GPU sessions once their [`IDLE_GRACE`] expires without a new hold arriving,
/// immediately on memory pressure (`flush_idle`), or immediately when [`Contexts`] is shutting
/// down.
fn reap_idle(reaper: &(Mutex<Reaper>, Condvar), slots: &[Arc<Slot>]) {
    let (lock, wake) = reaper;
    loop {
        let due = {
            let mut state = ::service::lock(lock);
            loop {
                if state.stopping {
                    let drained: Vec<_> = state
                        .pending
                        .drain(..)
                        .map(|(_, index, generation)| (index, generation))
                        .collect();
                    drop(state);
                    for (index, generation) in drained {
                        if let Some(slot) = slots.get(index) {
                            slot.release_if_idle(generation, true);
                        }
                    }
                    return;
                }
                if state.flush_idle {
                    state.flush_idle = false;
                    let drained: Vec<_> = state
                        .pending
                        .drain(..)
                        .map(|(_, index, generation)| (index, generation))
                        .collect();
                    if !drained.is_empty() {
                        break drained;
                    }
                }
                let now = Instant::now();
                if let Some(earliest) = state.pending.iter().map(|(at, _, _)| *at).min() {
                    if earliest <= now {
                        let mut due = Vec::new();
                        let mut later = Vec::new();
                        for entry in state.pending.drain(..) {
                            if entry.0 <= now {
                                due.push((entry.1, entry.2));
                            } else {
                                later.push(entry);
                            }
                        }
                        state.pending = later;
                        break due;
                    }
                    let (next, _) = ::service::wait_timeout(wake, state, earliest - now);
                    state = next;
                } else {
                    state = ::service::wait(wake, state);
                }
            }
        };
        for (pos, (index, generation)) in due.iter().copied().enumerate() {
            if let Some(slot) = slots.get(index) {
                slot.release_if_idle(generation, false);
                if pos + 1 < due.len() {
                    std::thread::yield_now();
                }
            }
        }
    }
}

/// One GPU's holds and, while one of them used the GPU, its session.
///
/// Each GPU retains, measures, and releases its primary context independently (serialized per-GPU
/// by `state.changing` + `changed` and coordinated with other processes via per-GPU Storage Server
/// `WindowBegin`/`WindowEnd` RPCs and `platform::private::lock_device_window(device)`), avoiding
/// cross-GPU mutex contention and cross-GPU `WindowBegin` head-of-line blocking during multi-GPU
/// transfer session startup.
pub(super) struct Slot {
    index: usize,
    gpu: GpuContext,
    reservations: Arc<Reservations>,
    reaper: Arc<(Mutex<Reaper>, Condvar)>,
    /// Grace period before tearing down an idle local GPU session.
    idle_grace: Duration,
    /// Grace period before tearing down an idle GPU session holding RDMA registrations.
    rdma_idle_grace: Duration,
    state: Mutex<State>,
    /// Signalled when a session started or closed.
    changed: Condvar,
    /// The bytes of the peers' stagings on the GPU, as the server's quotas reserve them. The
    /// lock is held across a reservation's wait for the server, so reservations of stagings
    /// on one GPU are placed one at a time and each states the total of the ones before it.
    staging: Mutex<u64>,
}

struct State {
    holders: usize,
    /// Incremented on every new hold so deferred grace-period reaps skip reused sessions.
    generation: u64,
    session: Option<Arc<Session>>,
    /// Whether a session is starting or closing, outside the lock: its
    /// reservation waits for the server, and its release for the driver.
    changing: bool,
}

impl Slot {
    fn lock(&self) -> MutexGuard<'_, State> {
        ::service::lock(&self.state)
    }

    /// The session, started when there is none. One session starts or
    /// closes at a time: a use while the previous session closes waits for
    /// the close, and then starts a new one.
    fn session(&self) -> Result<Arc<Session>, String> {
        self.session_with(|| self.retain())
    }

    /// Per-GPU single-flight wrapper for [`Self::session`]: guarantees at most one retain/release
    /// runs per GPU slot at a time while leaving distinct GPUs completely concurrent.
    fn session_with(
        &self,
        start: impl FnOnce() -> Result<Arc<Session>, String>,
    ) -> Result<Arc<Session>, String> {
        let mut state = self.lock();
        loop {
            if let Some(session) = &state.session {
                return Ok(Arc::clone(session));
            }
            if !state.changing {
                break;
            }
            state = ::service::wait(&self.changed, state);
        }
        state.changing = true;
        drop(state);

        // The caller's hold keeps the slot's holders above 0 meanwhile, so
        // no close runs beside the start.
        let started = start();
        let mut state = self.lock();
        state.changing = false;
        if let Ok(session) = &started {
            state.session = Some(Arc::clone(session));
        }
        drop(state);
        self.changed.notify_all();
        started
    }

    /// The moment the Transfer Server starts to hold the GPU's context: it enters the GPU's
    /// exclusive device measurement window, retains and enters the primary context, flushes
    /// deferred driver calls, measures this process's NVML storage minus its already-accounted
    /// `cuMemCreate` and private VMM handles, and settles `StorageTag::TransferContext` to that exact
    /// driver-context size. On CUDA OOM, it exits the window, requests doubling-segment reclaim on
    /// the GPU, and retries.
    fn retain(&self) -> Result<Arc<Session>, String> {
        let nvml = platform::Nvml::init().map_err(|error| {
            format!(
                "opening NVML to measure transfer context on {}: {error}",
                self.name()
            )
        })?;
        self.retain_with(|device, read_only_registration| {
            let _ = platform::reclaim::flush();
            let context = match PrimaryContext::retain(device) {
                Ok(context) => context,
                Err(error) => {
                    let is_oom = matches!(error, platform::Error::Driver { code: 2, .. });
                    return Err((
                        format!("retaining the CUDA context of {}: {error}", self.name()),
                        is_oom,
                    ));
                }
            };
            // Enter the context once to ensure driver initialization completes before sampling
            // this process's NVML storage.
            if let Err(error) = context.enter() {
                drop(context);
                return Err((
                    format!("entering CUDA context of {}: {error}", self.name()),
                    false,
                ));
            }
            let (nvml_bytes, created_bytes, measured) = {
                // Hold the local device window lock across flush + sampling (matching
                // `MeasuredWindow::enter`/`settle`) so neither deferred `Drop` releases nor
                // concurrent `PhysicalAllocation::create`/`release` calls can skew `created_bytes`
                // relative to NVML.
                let _local = platform::private::lock_device_window(device);
                let _ = platform::reclaim::flush();
                let nvml_bytes = nvml.process_storage(device).unwrap_or(0);
                let created_bytes = platform::created_bytes(device);
                let private_bytes = platform::private::nvml_counted_bytes(device);
                (
                    nvml_bytes,
                    created_bytes,
                    driver_context_bytes(nvml_bytes, created_bytes, private_bytes),
                )
            };
            let session = Arc::new(Session {
                device,
                read_only_registration,
                live: Mutex::new(Some(Live {
                    remote: HashMap::new(),
                    host: HashMap::new(),
                    mappings: HashMap::new(),
                    _context: context,
                })),
            });
            Ok((session, nvml_bytes, created_bytes, measured))
        })
    }

    /// Executes the per-GPU `WindowBegin` -> retain/measure -> `WindowEnd` protocol (with OOM
    /// reclaim retry) using `acquire_context`, completely independent across GPUs.
    fn retain_with(
        &self,
        mut acquire_context: impl FnMut(
            DeviceId,
            bool,
        )
            -> Result<(Arc<Session>, u64, u64, u64), (String, bool)>,
    ) -> Result<Arc<Session>, String> {
        const INITIAL_RECLAIM_BYTES: u64 = 256 << 20;
        const MAX_OOM_ATTEMPTS: usize = 6;

        let started = Instant::now();
        let mut reclaim_step = INITIAL_RECLAIM_BYTES;

        for attempt in 0..=MAX_OOM_ATTEMPTS {
            let (win_tx, win_rx) = mpsc::sync_channel(1);
            self.reservations.send(Reservation::WindowBegin {
                gpu: self.gpu.uuid,
                response: win_tx,
            })?;
            win_rx
                .recv()
                .map_err(|_| "the Transfer Server stops".to_owned())?
                .map_err(|refusal| {
                    format!(
                        "entering device measurement window on {}: {refusal}",
                        self.name()
                    )
                })?;

            match acquire_context(self.gpu.device, self.gpu.read_only_registration) {
                Ok((session, nvml_bytes, created_bytes, measured)) => {
                    let (end_tx, end_rx) = mpsc::sync_channel(1);
                    self.reservations.send(Reservation::WindowEnd {
                        gpu: self.gpu.uuid,
                        total: self.gpu.total,
                        tag: StorageTag::TransferContext,
                        bytes: measured,
                        response: Some(end_tx),
                    })?;
                    let _ = end_rx.recv();
                    tracing::info!(
                        gpu = %self.name(),
                        nvml_bytes,
                        created_bytes,
                        measured_bytes = measured,
                        milliseconds = started.elapsed().as_secs_f64() * 1e3,
                        "retained and measured the GPU's CUDA context for transfers"
                    );
                    return Ok(session);
                }
                Err((message, is_oom)) => {
                    let _ = platform::reclaim::flush();
                    self.end_window_with(0);
                    if is_oom && attempt < MAX_OOM_ATTEMPTS {
                        flush_idle_on_pressure(&self.reaper);
                        tracing::warn!(
                            gpu = %self.name(),
                            attempt,
                            reclaim_bytes = reclaim_step,
                            "retaining Transfer Server CUDA context hit OOM; requesting reclaim"
                        );
                        let (rec_tx, rec_rx) = mpsc::sync_channel(1);
                        self.reservations.send(Reservation::RequestReclaim {
                            gpu: self.gpu.uuid,
                            bytes: reclaim_step,
                            response: rec_tx,
                        })?;
                        let _ = rec_rx.recv();
                        reclaim_step = reclaim_step.saturating_mul(2);
                        continue;
                    }
                    return Err(message);
                }
            }
        }
        Err(format!(
            "retaining the CUDA context of {} exhausted OOM reclaim retries",
            self.name()
        ))
    }

    /// The moment the Transfer Server stops holding the GPU's context: inside the GPU's exclusive
    /// device window, closes registrations, mappings, and the context, flushes deferred driver
    /// calls so physical HBM is free, and exits the window settling `StorageTag::TransferContext`
    /// to 0.
    ///
    /// During shutdown (`stopping == true`, after the Storage Server connection closed), skips the
    /// Storage Server window RPCs completely so teardown never blocks waiting for a dead event loop.
    fn release(&self, session: &Session, stopping: bool) {
        let started = Instant::now();
        let entered = if stopping {
            false
        } else {
            let (win_tx, win_rx) = mpsc::sync_channel(1);
            self.reservations
                .send(Reservation::WindowBegin {
                    gpu: self.gpu.uuid,
                    response: win_tx,
                })
                .is_ok()
                && win_rx.recv().is_ok_and(|res| res.is_ok())
        };

        session.close();
        if let Err(error) = platform::reclaim::flush() {
            tracing::warn!(%error, gpu = %self.name(), "releasing a GPU's mappings failed");
        }
        if !stopping {
            if entered {
                self.end_window_with(0);
            } else {
                self.release_reservation();
            }
        }
        tracing::info!(
            gpu = %self.name(),
            milliseconds = started.elapsed().as_secs_f64() * 1e3,
            "released the GPU's CUDA context: no transfer uses the GPU"
        );
    }

    fn end_window_with(&self, bytes: u64) {
        let _ = self.reservations.send(Reservation::WindowEnd {
            gpu: self.gpu.uuid,
            total: self.gpu.total,
            tag: StorageTag::TransferContext,
            bytes,
            response: None,
        });
    }

    /// End the context's reservation directly when no window could be entered.
    fn release_reservation(&self) {
        let _ = self.reservations.send(Reservation::Quota {
            gpu: self.gpu.uuid,
            total: self.gpu.total,
            item: StorageTag::TransferContext,
            bytes: 0,
            response: None,
        });
    }

    /// Releases the GPU session if no new hold arrived since `generation`.
    fn release_if_idle(&self, generation: u64, stopping: bool) {
        let session = {
            let mut state = self.lock();
            if state.holders > 0 || state.generation != generation || state.changing {
                return;
            }
            let Some(session) = state.session.take() else {
                return;
            };
            state.changing = true;
            session
        };
        self.release(&session, stopping);
        self.lock().changing = false;
        self.changed.notify_all();
    }

    fn name(&self) -> String {
        platform::DeviceUuid(self.gpu.uuid).to_string()
    }
}

/// A hold on one GPU's context. Clones share the hold, which ends with the
/// last.
#[derive(Clone)]
pub(super) struct Hold(Arc<Guard>);

struct Guard {
    slot: Arc<Slot>,
}

impl Drop for Guard {
    fn drop(&mut self) {
        let slot = &self.slot;
        let (generation, grace) = {
            let mut state = slot.lock();
            state.holders -= 1;
            let Some(session) = &state.session else {
                return;
            };
            if state.holders > 0 {
                return;
            }
            let grace = if session.has_remote_registrations() {
                slot.rdma_idle_grace
            } else {
                slot.idle_grace
            };
            (state.generation, grace)
        };
        let (lock, wake) = &*slot.reaper;
        let stopping = {
            let mut reaper = ::service::lock(lock);
            if reaper.stopping {
                true
            } else {
                reaper.pending.retain(|&(_, index, _)| index != slot.index);
                reaper
                    .pending
                    .push((Instant::now() + grace, slot.index, generation));
                false
            }
        };
        if stopping {
            slot.release_if_idle(generation, true);
        } else {
            wake.notify_one();
        }
    }
}

impl Hold {
    /// The GPU's session, started (its context reserved and retained) when the
    /// GPU has none. The caller uses it only while it holds this hold, and
    /// never on the main thread, which places the reservation.
    pub(super) fn session(&self) -> Result<Arc<Session>, String> {
        self.0.slot.session()
    }

    /// Reserves `bytes` more of the peers' stagings on the GPU in every quota of the GPU, before
    /// the caller creates a staging chunk of them; the reservation ends when the returned
    /// reservation drops, which the caller drops once the chunk's storage is released. Waits for
    /// the server, so never on the main thread.
    ///
    /// # Errors
    ///
    /// A quota of the GPU has no room for the bytes, or the Transfer Server stops.
    pub(super) fn reserve_staging(&self, bytes: u64) -> Result<StagingReservation, String> {
        let slot = &self.0.slot;
        let mut reserved = ::service::lock(&slot.staging);
        let total = *reserved + bytes;
        let (response, responded) = mpsc::sync_channel(1);
        slot.reservations.send(Reservation::Quota {
            gpu: slot.gpu.uuid,
            total: slot.gpu.total,
            item: StorageTag::Staging,
            bytes: total,
            response: Some(response),
        })?;
        responded
            .recv()
            .map_err(|_| "the Transfer Server stops".to_owned())?
            .map_err(|refusal| {
                format!(
                    "the quotas of {} have no room for {bytes} bytes of a peer's staging: \
                     {refusal}",
                    slot.name()
                )
            })?;
        *reserved = total;
        Ok(StagingReservation {
            slot: Arc::clone(slot),
            bytes,
        })
    }
}

/// Bytes of a peer's staging chunk reserved in every quota of its GPU ([`Hold::reserve_staging`]).
/// Dropping it, after the chunk's storage is unmapped, waits for the driver calls the process
/// deferred, so the storage is free, and then ends the reservation of its bytes.
pub(super) struct StagingReservation {
    slot: Arc<Slot>,
    bytes: u64,
}

impl Drop for StagingReservation {
    fn drop(&mut self) {
        if let Err(error) = platform::reclaim::flush() {
            tracing::warn!(%error, gpu = %self.slot.name(), "releasing a staging chunk failed");
        }
        let mut reserved = ::service::lock(&self.slot.staging);
        *reserved = reserved.saturating_sub(self.bytes);
        // An ending is never refused: the main thread places it without a response.
        let _ = self.slot.reservations.send(Reservation::Quota {
            gpu: self.slot.gpu.uuid,
            total: self.slot.gpu.total,
            item: StorageTag::Staging,
            bytes: *reserved,
            response: None,
        });
    }
}

/// One GPU's context while the Transfer Server holds it, and what lives in
/// it, by the id of the allocation it was made for.
pub(super) struct Session {
    device: DeviceId,
    /// Whether the GPU registers host storage for reads alone.
    read_only_registration: bool,
    /// `None` once the session closed.
    live: Mutex<Option<Live>>,
}

/// A session's objects. Fields drop in declaration order: RDMA registrations
/// before the mappings they register, and mappings/host registrations before
/// the CUDA context they live in.
struct Live {
    remote: HashMap<(Transport, u64), Arc<Once<RegisteredRange>>>,
    host: HashMap<u64, Arc<Once<HostRange>>>,
    mappings: HashMap<u64, Arc<Once<PeerMapping>>>,
    _context: PrimaryContext,
}

/// A host allocation mapped for one GPU's copy engines: a mapping of its own
/// (a range can be registered once, in one context) and its registration in
/// the GPU's context, undone before the range is unmapped.
struct HostRange {
    registration: HostRegistration,
    _map: HostMap,
}

impl Session {
    /// The entry of `id` in one of the session's tables, made by `make` at
    /// its first use outside the table's lock: making a mapping takes a
    /// while, and other allocations' entries are used meanwhile.
    fn entry<T>(
        &self,
        table: impl FnOnce(&mut Live) -> &mut HashMap<u64, Arc<Once<T>>>,
        id: u64,
        make: impl FnOnce() -> Result<T, String>,
    ) -> Result<Arc<Once<T>>, String> {
        let entry = {
            let mut live = ::service::lock(&self.live);
            let live = live.as_mut().ok_or("the GPU's transfer session closed")?;
            Arc::clone(table(live).entry(id).or_default())
        };
        entry.get_or_init(make);
        Ok(entry)
    }

    /// The range of `mapped`, a device allocation on this GPU, as this GPU's
    /// mapping of it states it, mapped with access for every GPU that can
    /// address it.
    pub(super) fn device_range(&self, mapped: &Mapping) -> Result<DeviceRange, String> {
        let entry = self.entry(
            |live| &mut live.mappings,
            mapped.id(),
            || mapped.import_device(self.device),
        )?;
        let made = entry.get().map(Result::as_ref);
        match made {
            Some(Ok(mapping)) => Ok(DeviceRange::from(mapping)),
            Some(Err(message)) => Err(message.clone()),
            None => Err("a mapping was not made".into()),
        }
    }

    /// The range of `mapped`, host storage, as this GPU's registration of its
    /// own mapping of it states it, registered so that the GPU's copy engines
    /// reach it.
    ///
    /// A read-only allocation registers for reads alone on a GPU that
    /// supports it, and as a plain registration of its read-only mapping on
    /// one that does not, which refuses the read-only flag
    /// ([`super::devices::Gpu::read_only_registration`]). Either way the
    /// Transfer Server only reads a read-only allocation: the server refuses
    /// it as a destination.
    pub(super) fn host_range(&self, mapped: &Mapping) -> Result<DeviceRange, String> {
        let entry = self.entry(
            |live| &mut live.host,
            mapped.id(),
            || {
                let (map, length) = mapped.map_host()?;
                let pointer = map.address() as *mut u8;
                let read_only = !mapped.writable() && self.read_only_registration;
                // SAFETY: `map` maps the whole range and is kept beside the
                // registration, which is undone first.
                let registered = unsafe {
                    if read_only {
                        HostRegistration::read_only(self.device, pointer, length)
                    } else {
                        HostRegistration::new(self.device, pointer, length)
                    }
                };
                let registration =
                    registered.map_err(|error| format!("registering host storage: {error}"))?;
                Ok(HostRange {
                    registration,
                    _map: map,
                })
            },
        )?;
        let made = entry.get().map(Result::as_ref);
        match made {
            Some(Ok(range)) => Ok(DeviceRange::from(&range.registration)),
            Some(Err(message)) => Err(message.clone()),
            None => Err("a host registration was not made".into()),
        }
    }

    /// Registers `mapped` (a device allocation on this GPU) for `transport` on first use via
    /// `register` and returns its [`RegionHandle`], the local end of this host's own READs and
    /// WRITEs with another host. Registrations live in the session and drop before the underlying
    /// device mapping (`Live`'s field order and [`Session::forget`]).
    ///
    /// `register` receives `(address, len)` where `address..address + len` stays mapped in this
    /// GPU's session until after the returned [`RegisteredRange`] drops, and no Rust reference
    /// to those device bytes exists.
    pub(super) fn device_region(
        &self,
        transport: Transport,
        mapped: &Mapping,
        register: impl FnOnce(u64, usize) -> Result<RegisteredRange, String>,
    ) -> Result<RegionHandle, String> {
        // The registration names the bytes by address, a value the NIC's library takes.
        let address = self.device_range(mapped)?.ptr().address();
        let entry = {
            let mut live = ::service::lock(&self.live);
            let live = live.as_mut().ok_or("the GPU's transfer session closed")?;
            Arc::clone(live.remote.entry((transport, mapped.id())).or_default())
        };
        entry.get_or_init(|| {
            let len = mapped.length()?;
            register(address, len)
        });
        let made = entry.get().map(Result::as_ref);
        match made {
            Some(Ok(registration)) => Ok(registration.region()),
            Some(Err(message)) => Err(message.clone()),
            None => Err("an RDMA registration was not made".into()),
        }
    }

    /// Drop what the session made for the allocation `id`, RDMA registrations first.
    fn forget(&self, id: u64) {
        let taken = {
            let mut live = ::service::lock(&self.live);
            live.as_mut().map(|live| {
                let remote_keys: Vec<(Transport, u64)> = live
                    .remote
                    .keys()
                    .copied()
                    .filter(|&(_, alloc_id)| alloc_id == id)
                    .collect();
                let remote: Vec<_> = remote_keys
                    .into_iter()
                    .filter_map(|key| live.remote.remove(&key))
                    .collect();
                (remote, live.host.remove(&id), live.mappings.remove(&id))
            })
        };
        // A tuple drops its fields in order, outside the table's lock.
        drop(taken);
    }

    /// Whether the session currently holds cross-host NIXL or Mooncake device registrations.
    fn has_remote_registrations(&self) -> bool {
        ::service::lock(&self.live)
            .as_ref()
            .is_some_and(|live| !live.remote.is_empty())
    }

    /// Release everything the session made, then the context.
    fn close(&self) {
        let live = ::service::lock(&self.live).take();
        drop(live);
    }
}

/// Exact driver-context bytes on a GPU from this process's NVML total, deducting physical
/// allocations this process created via `cuMemCreate` (`platform::created_bytes`) and any private
/// VMM allocations (`platform::private::nvml_counted_bytes`) that are already accounted for in
/// their own ledger rows.
///
/// Without a primary context NVML omits the Transfer Server from its compute process table (`0`),
/// so subtracting a pre-retain NVML reading would falsely fold all previously created fabric
/// weight and KV-cache handles into `StorageTag::TransferContext` when the context is re-retained.
fn driver_context_bytes(nvml_bytes: u64, created_bytes: u64, private_bytes: u64) -> u64 {
    nvml_bytes.saturating_sub(created_bytes.saturating_add(private_bytes))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn driver_context_bytes_deducts_created_and_private_storage_across_reretains() {
        // Cold retain with no created handles reports the pure CUDA primary context.
        let ctx = 715_128_832_u64;
        assert_eq!(driver_context_bytes(ctx, 0, 0), ctx);

        // Re-retaining after creating fabric-backed weights must not double-count those weights.
        let weights = 20_132_659_200_u64;
        assert_eq!(driver_context_bytes(ctx + weights, weights, 0), ctx);

        // Re-retaining after additional KV segments keeps reporting only the primary context.
        let weights_and_kv = 28_458_352_640_u64;
        assert_eq!(
            driver_context_bytes(ctx + weights_and_kv, weights_and_kv, 0),
            ctx
        );

        // Private VMM allocations and absent NVML rows both saturate cleanly without underflow.
        let private = 4 << 20;
        assert_eq!(
            driver_context_bytes(ctx + weights + private, weights, private),
            ctx
        );
        assert_eq!(driver_context_bytes(0, weights, private), 0);
    }

    #[test]
    fn contexts_joins_release_and_reaper_threads_cleanly_on_drop() {
        let (_reader, writer) = rustix::pipe::pipe_with(
            rustix::pipe::PipeFlags::CLOEXEC | rustix::pipe::PipeFlags::NONBLOCK,
        )
        .unwrap();
        let (sender, _receiver) = mpsc::channel();
        let contexts = Contexts::new(
            Vec::new(),
            Reservations {
                sender,
                wake: Arc::new(writer),
            },
        )
        .unwrap();

        assert!(contexts.release_thread.is_some());
        assert!(contexts.reaper_thread.is_some());

        // Exercise the release thread queue before shutdown.
        contexts.release(Vec::new());
        // Drop must join both threads promptly without hanging or panicking.
        let started = Instant::now();
        drop(contexts);
        assert!(started.elapsed() < Duration::from_secs(2));
    }

    #[test]
    fn contexts_shutdown_skips_window_rpc_and_does_not_hang_on_dead_receiver() {
        let (_reader, writer) = rustix::pipe::pipe_with(
            rustix::pipe::PipeFlags::CLOEXEC | rustix::pipe::PipeFlags::NONBLOCK,
        )
        .unwrap();
        let (sender, receiver) = mpsc::channel();
        let contexts = Contexts::new(
            vec![GpuContext {
                device: DeviceId(0),
                uuid: [9u8; 16],
                total: 1 << 30,
                read_only_registration: false,
            }],
            Reservations {
                sender,
                wake: Arc::new(writer),
            },
        )
        .unwrap();

        // Populate slot 0 with a dummy active session (no CUDA driver context needed) and drop a
        // hold so it sits in `reaper.pending`, then hold a second reference to drop during
        // shutdown. Keep `receiver` alive and unserviced (reproducing TransferServer teardown when
        // the Storage Server event loop is gone).
        let hold_before_shutdown = contexts.hold(DeviceId(0)).unwrap();
        let hold_during_shutdown = contexts.hold(DeviceId(0)).unwrap();
        {
            let mut state = contexts.slots[0].lock();
            state.session = Some(Arc::new(Session {
                device: DeviceId(0),
                read_only_registration: false,
                live: Mutex::new(None),
            }));
        }
        drop(hold_before_shutdown);

        let (done_tx, done_rx) = mpsc::channel();
        let handle = std::thread::spawn(move || {
            contexts.begin_shutdown();
            drop(hold_during_shutdown);
            drop(contexts);
            let _ = done_tx.send(());
        });

        done_rx
            .recv_timeout(Duration::from_secs(2))
            .expect("Contexts shutdown deadlocked waiting for WindowBegin RPC");
        handle.join().unwrap();

        // Shutdown must not have issued any `WindowBegin` RPC to the dead receiver.
        while let Ok(msg) = receiver.try_recv() {
            assert!(
                !matches!(msg, Reservation::WindowBegin { .. }),
                "unexpected WindowBegin during shutdown"
            );
        }
    }

    #[test]
    fn idle_session_is_reused_within_grace_and_released_on_pressure_or_expiry() {
        let (_reader, writer) = rustix::pipe::pipe_with(
            rustix::pipe::PipeFlags::CLOEXEC | rustix::pipe::PipeFlags::NONBLOCK,
        )
        .unwrap();
        let (sender, receiver) = mpsc::channel();
        let gpu0 = [1u8; 16];
        let gpu1 = [2u8; 16];
        let contexts = Contexts::with_grace(
            vec![
                GpuContext {
                    device: DeviceId(0),
                    uuid: gpu0,
                    total: 1 << 30,
                    read_only_registration: false,
                },
                GpuContext {
                    device: DeviceId(1),
                    uuid: gpu1,
                    total: 1 << 30,
                    read_only_registration: false,
                },
            ],
            Reservations {
                sender,
                wake: Arc::new(writer),
            },
            Duration::from_millis(80),
            Duration::from_millis(80),
        )
        .unwrap();

        // Answer `WindowBegin` RPCs from the reaper/pressure path on a helper thread.
        let responder = std::thread::spawn(move || {
            let mut ended = Vec::new();
            while let Ok(msg) = receiver.recv() {
                match msg {
                    Reservation::WindowBegin { response, .. } => {
                        let _ = response.send(Ok(()));
                    }
                    Reservation::WindowEnd { gpu, bytes, .. } => {
                        ended.push((gpu, bytes));
                    }
                    _ => {}
                }
            }
            ended
        });

        let seed_session = |slot: &Slot| {
            let session = Arc::new(Session {
                device: slot.gpu.device,
                read_only_registration: false,
                live: Mutex::new(None),
            });
            slot.lock().session = Some(Arc::clone(&session));
            session
        };

        // 1. Dropping the last hold keeps the session warm within the grace window, and a new
        //    hold reuses the exact same `Arc<Session>` without teardown.
        let hold0 = contexts.hold(DeviceId(0)).unwrap();
        let session0 = seed_session(&contexts.slots[0]);
        drop(hold0);
        std::thread::sleep(Duration::from_millis(20));
        let reused_hold = contexts.hold(DeviceId(0)).unwrap();
        let current = contexts.slots[0]
            .lock()
            .session
            .clone()
            .expect("session must stay warm inside idle grace");
        assert!(Arc::ptr_eq(&session0, &current));
        drop(reused_hold);

        // 2. Memory/OOM pressure immediately tears down idle sessions before their grace timer
        //    elapses, returning their `TransferContext` reservation via `WindowEnd(0)`.
        let hold1 = contexts.hold(DeviceId(1)).unwrap();
        let _session1 = seed_session(&contexts.slots[1]);
        drop(hold1);
        flush_idle_on_pressure(&contexts.reaper);
        let deadline = Instant::now() + Duration::from_secs(2);
        while contexts.slots[0].lock().session.is_some()
            || contexts.slots[1].lock().session.is_some()
        {
            assert!(
                Instant::now() < deadline,
                "idle sessions were not released promptly on memory pressure"
            );
            std::thread::sleep(Duration::from_millis(5));
        }

        // 3. Without pressure, once the grace timer elapses with no new holds, the reaper tears
        //    down the idle session cleanly.
        let hold0_again = contexts.hold(DeviceId(0)).unwrap();
        let _session0_again = seed_session(&contexts.slots[0]);
        drop(hold0_again);
        let deadline = Instant::now() + Duration::from_secs(2);
        while contexts.slots[0].lock().session.is_some() {
            assert!(
                Instant::now() < deadline,
                "idle session on gpu0 was not reaped after grace expired"
            );
            std::thread::sleep(Duration::from_millis(10));
        }

        drop(contexts);
        let ended = responder.join().unwrap();
        assert_eq!(ended.len(), 3);
        assert!(ended.iter().all(|&(_, bytes)| bytes == 0));
        assert_eq!(ended[2], (gpu0, 0));
    }

    #[test]
    fn concurrent_multi_gpu_retain_runs_without_cross_gpu_blocking_and_deduplicates_same_gpu() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        let (_reader, writer) = rustix::pipe::pipe_with(
            rustix::pipe::PipeFlags::CLOEXEC | rustix::pipe::PipeFlags::NONBLOCK,
        )
        .unwrap();
        let (sender, receiver) = mpsc::channel();
        let gpu0 = [10u8; 16];
        let gpu1 = [20u8; 16];
        let contexts = Arc::new(
            Contexts::with_grace(
                vec![
                    GpuContext {
                        device: DeviceId(0),
                        uuid: gpu0,
                        total: 1 << 30,
                        read_only_registration: false,
                    },
                    GpuContext {
                        device: DeviceId(1),
                        uuid: gpu1,
                        total: 1 << 30,
                        read_only_registration: false,
                    },
                ],
                Reservations {
                    sender,
                    wake: Arc::new(writer),
                },
                Duration::from_secs(60),
                Duration::from_secs(60),
            )
            .unwrap(),
        );

        let (gpu0_began_tx, gpu0_began_rx) = mpsc::sync_channel::<()>(1);
        let responder = std::thread::spawn(move || {
            let mut held_gpu0_begin: Option<mpsc::SyncSender<Result<(), String>>> = None;
            let mut ended = Vec::new();
            while let Ok(msg) = receiver.recv() {
                match msg {
                    Reservation::WindowBegin { gpu, response } if gpu == gpu0 => {
                        // Hold GPU 0's `WindowBegin` open until GPU 1 has both entered and exited
                        // its own measurement window: any process-wide mutex across GPUs would
                        // deadlock here.
                        held_gpu0_begin = Some(response);
                        let _ = gpu0_began_tx.send(());
                    }
                    Reservation::WindowBegin { response, .. } => {
                        let _ = response.send(Ok(()));
                    }
                    Reservation::WindowEnd {
                        gpu,
                        bytes,
                        response,
                        ..
                    } => {
                        ended.push((gpu, bytes));
                        if let Some(reply) = response {
                            let _ = reply.send(Ok(()));
                        }
                        if gpu == gpu1
                            && let Some(gpu0_reply) = held_gpu0_begin.take()
                        {
                            let _ = gpu0_reply.send(Ok(()));
                        }
                    }
                    _ => {}
                }
            }
            ended
        });

        let hold0 = contexts.hold(DeviceId(0)).unwrap();
        let hold1 = contexts.hold(DeviceId(1)).unwrap();

        let gpu0_retains = Arc::new(AtomicUsize::new(0));
        let make_dummy_session = |device: DeviceId, read_only_registration: bool| {
            let measured = 715_128_832_u64;
            Ok((
                Arc::new(Session {
                    device,
                    read_only_registration,
                    live: Mutex::new(None),
                }),
                measured,
                0,
                measured,
            ))
        };

        // Start two concurrent callers on GPU 0: first enters `WindowBegin(gpu0)` and suspends;
        // second must wait on GPU 0's per-slot `changing` condvar and reuse the first's session.
        let slot0_a = Arc::clone(&contexts.slots[0]);
        let retains_a = Arc::clone(&gpu0_retains);
        let t0a = std::thread::spawn(move || {
            slot0_a.session_with(|| {
                slot0_a.retain_with(|dev, ro| {
                    retains_a.fetch_add(1, Ordering::AcqRel);
                    make_dummy_session(dev, ro)
                })
            })
        });

        gpu0_began_rx
            .recv_timeout(Duration::from_secs(2))
            .expect("GPU 0 did not reach WindowBegin");

        let slot0_b = Arc::clone(&contexts.slots[0]);
        let retains_b = Arc::clone(&gpu0_retains);
        let t0b = std::thread::spawn(move || {
            slot0_b.session_with(|| {
                slot0_b.retain_with(|dev, ro| {
                    retains_b.fetch_add(1, Ordering::AcqRel);
                    make_dummy_session(dev, ro)
                })
            })
        });

        // While GPU 0 is suspended inside `WindowBegin`, GPU 1 must retain and settle its window
        // immediately without blocking on GPU 0.
        let slot1 = Arc::clone(&contexts.slots[1]);
        let (gpu1_done_tx, gpu1_done_rx) = mpsc::sync_channel(1);
        let t1 = std::thread::spawn(move || {
            let res = slot1.session_with(|| slot1.retain_with(make_dummy_session));
            let _ = gpu1_done_tx.send(res);
        });

        let session1 = gpu1_done_rx
            .recv_timeout(Duration::from_secs(2))
            .expect("GPU 1 retain deadlocked behind GPU 0's held WindowBegin")
            .expect("GPU 1 retain failed");
        assert_eq!(session1.device, DeviceId(1));

        let session0_a = t0a.join().unwrap().expect("GPU 0 caller A failed");
        let session0_b = t0b.join().unwrap().expect("GPU 0 caller B failed");
        t1.join().unwrap();

        assert!(
            Arc::ptr_eq(&session0_a, &session0_b),
            "concurrent callers on the same GPU must share one single-flight session"
        );
        assert_eq!(
            gpu0_retains.load(Ordering::Acquire),
            1,
            "same-GPU concurrent callers must invoke retain exactly once"
        );

        contexts.begin_shutdown();
        drop(hold0);
        drop(hold1);
        drop(contexts);
        let ended = responder.join().unwrap();
        assert_eq!(
            ended,
            vec![(gpu1, 715_128_832), (gpu0, 715_128_832)],
            "GPU 1 must complete WindowEnd before GPU 0 unblocks"
        );
    }
}
