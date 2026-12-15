//! Each GPU's CUDA context, kept resident across work on the GPU and reserved
//! in the GPU's quotas only while retained.
//!
//! A primary context takes device storage whether or not anything runs in it
//! (the host's calibration states how much on each GPU), and the Transfer
//! Server runs on every host with a Storage Server, so its context lifecycle
//! is driven purely by active execution holds and explicit Storage Server
//! release/shutdown events — hardware-agnostic across both Fabric and
//! non-Fabric GPUs, with zero idle timers:
//!
//! - A [`Hold`] is an active execution claim on one GPU (`holders`), counted
//!   per GPU, and taking or dropping one waits for no CUDA call and no quota.
//!   Every piece of a task holds the GPUs it reads, writes or runs on; an
//!   allocator job holds its GPU; a GPU copy thread holds its GPU while its
//!   thread runs; an exposure to another host holds the GPU of each device
//!   allocation it exposes, until that host ends it. An explicit transfer
//!   session also holds its operation's GPUs between tasks, until its client
//!   closes the session or disconnects, and starts each GPU's session as it
//!   opens, on a thread of its own ([`Contexts::hold_started`]). While
//!   `holders > 0`, the GPU's session cannot close.
//! - The first use of a GPU under its holds starts a [`Session`]
//!   ([`Slot::retain`]): the context is reserved in every quota of the
//!   GPU, at the bytes the Transfer Server measured it at when it started,
//!   and then the GPU's primary context is retained. Once retained, the
//!   session stays resident across idle gaps between consecutive RPCs
//!   (`Event::Allocate`, `Event::AllocateBatch`, `Event::Task`,
//!   `Event::Register`) on every GPU (Fabric and non-Fabric alike) with one
//!   retain and zero spurious context/RDMA teardown-rebuilds. Everything the
//!   Transfer Server creates in the context lives in the session or under one
//!   of its holds: device mappings of the server's allocations, host
//!   allocations registered for the GPU's copy engines, the RDMA registrations
//!   of device storage this host's own READs and WRITEs with another host
//!   take, and the copy threads' streams and events. Those streams are
//!   transient (`platform::Stream::transient`): a stream the platform kept
//!   idle for reuse would retain the context past its session. An exposure to
//!   another host registers its ranges apart and holds them itself, until the
//!   server ends it ([`super::network::Exposure`]): none of them stays in the
//!   session, or usable by another host, past the exposure.
//! - A GPU's session closes immediately via `hlse-transfer-release`
//!   ([`Slot::release`]) and settles `StorageTag::TransferContext = 0` only on
//!   explicit release events once `holders == 0`:
//!   1. The Storage Server sends `Event::Reclaim` (`Contexts::request_release`),
//!      either because all non-`TransferContext` storage/reservations/work on
//!      that GPU ended (guaranteeing `0 MiB` on stop across all GPU types) or
//!      because GPU quota/device memory pressure needs the ~715 MiB primary
//!      context headroom;
//!   2. Process shutdown (`Contexts::begin_shutdown` / `Contexts::drop`).
//!
//!   Closing releases the registrations, then the mappings, then the context,
//!   waits for deferred driver calls (`platform::reclaim::flush`), and settles
//!   the reservation to 0.
//!
//! - A peer's staging on a GPU ([`super::staging`]) is device storage the Transfer Server
//!   creates for that peer's live exposures alone, so its bytes count in every quota of the GPU
//!   as [`StorageTag::Staging`]: each chunk is reserved before it is created
//!   ([`Hold::reserve_staging`]), drops immediately once its last place returns, and releases its
//!   reservation once deferred CUDA unmap/release flushes. Each live chunk's hold keeps the GPU's
//!   session open strictly while that chunk exists, and releases immediately once idle.
//!
//! The main thread, which holds the connection to the server, places the
//! reservations ([`Reservations`]); a session starts on the thread that first uses
//! the GPU, never on the main thread, which waits for no reservation.
//!
//! An allocation the server takes back leaves every session once no piece
//! copies it ([`Contexts::forget`]), so that a GPU busy for long does not
//! keep released storage mapped.

use std::collections::{HashMap, VecDeque};
use std::os::fd::OwnedFd;
use std::sync::{Arc, Condvar, Mutex, MutexGuard, mpsc};
use std::time::Instant;

use ::storage::protocol::StorageTag;
use hlse::kv::Transport;
use hlse_core::Machine as _;
use hlse_core::transfer_context::{
    Input as ContextInput, Output as ContextOutput, TransferContext,
};
use platform::{
    Admission, Background, DeviceId, DeviceRange, HostRegistration, PeerMapping, PrimaryContext,
};

use super::TryOnce;
use super::storage::{Mapping, SegmentedHostRange, lcm_usize, os_page_size};
use super::transport::{RegionHandle, RegisteredRange};

/// One GPU as its context is reserved: its device, UUID and total storage, the
/// bytes its context takes, as the host's calibration states them, and whether
/// it registers host storage for reads alone.
pub(super) struct GpuContext {
    pub(super) device: DeviceId,
    pub(super) uuid: [u8; 16],
    pub(super) total: u64,
    /// Calibrated CUDA primary-context footprint on this GPU, used as the exact reclaim demand on
    /// CUDA OOM when retaining the context.
    pub(super) context_bytes: u64,
    pub(super) read_only_registration: bool,
}

/// A ledger or device-window operation the Transfer Server's worker threads ask its main thread
/// to submit to the Storage Server.
pub(super) enum Reservation {
    /// Direct quota update (e.g. `StorageTag::TransferContext = 0` when no window could be
    /// entered).
    Quota {
        gpu: [u8; 16],
        total: u64,
        item: StorageTag,
        bytes: u64,
        response: Option<mpsc::SyncSender<Result<(), String>>>,
    },
    /// Pre-book `bytes` more of `StorageTag::Staging` on `gpu`. Serialized and accumulated
    /// exclusively on the Transfer Server's main thread so helper threads never lock across RPCs.
    ReserveStaging {
        gpu: [u8; 16],
        total: u64,
        bytes: u64,
        response: mpsc::SyncSender<Result<(), String>>,
    },
    /// Fire-and-forget release of `bytes` of `StorageTag::Staging` on `gpu` after the chunk's
    /// device storage has been unmapped and flushed; processed exclusively on the main thread
    /// without awaiting a reply.
    ReleaseStaging {
        gpu: [u8; 16],
        total: u64,
        bytes: u64,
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
    /// Request explicit Storage Server reclaim on `gpu` after a CUDA OOM during context retain,
    /// returning the exact physical bytes freed (`0` once all reclaimable epochs are exhausted).
    RequestReclaim {
        gpu: [u8; 16],
        bytes: u64,
        response: mpsc::SyncSender<Result<u64, String>>,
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

/// Bounded asynchronous release queue processed by `hlse-transfer-release`.
///
/// Each GPU slot enqueues at most once (enforced by [`TransferContext`]), so dropping the last
/// [`Hold`] on ANY thread (including the Transfer Server's main loop thread) never blocks on
/// `WindowBegin` RPCs or CUDA driver teardown. A staging reservation's end waits for the release
/// thread of the platform there too ([`StagingReservation`]).
struct ReleaseQueueState {
    pending: VecDeque<Release>,
    closed: bool,
}

/// One release the `hlse-transfer-release` thread runs, in the order they were queued.
enum Release {
    /// Close the slot's session if it is idle ([`Slot::release_if_idle`]).
    Session(Arc<Slot>),
    /// End a staging reservation of `bytes` on the slot's GPU once the storage of its chunk is
    /// free ([`StagingReservation`]).
    Staging { slot: Arc<Slot>, bytes: u64 },
}

type ReleaseQueue = Arc<(Mutex<ReleaseQueueState>, Condvar)>;

/// The GPUs' contexts, one slot per GPU the process copies on.
pub(super) struct Contexts {
    slots: Vec<Arc<Slot>>,
    /// Queue waking `release_thread` whenever any GPU slot's last [`Hold`] drops.
    release_queue: ReleaseQueue,
    /// Background thread that runs [`Slot::release_if_idle`] off caller/main threads.
    release_thread: Option<std::thread::JoinHandle<()>>,
}

impl Drop for Contexts {
    /// Closes the release queue: the release thread runs what was queued, then closes every
    /// remaining live session under `stopping = true` without issuing RPCs, and ends. Closing a
    /// session releases driver resources, which only a thread with a capability may do, so the
    /// release thread does it rather than the dropping thread.
    fn drop(&mut self) {
        {
            let (lock, cv) = &*self.release_queue;
            ::service::lock(lock).closed = true;
            cv.notify_all();
        }
        if let Some(handle) = self.release_thread.take()
            && handle.thread().id() != std::thread::current().id()
            && handle.join().is_err()
        {
            tracing::warn!("the GPU context release thread panicked");
        }
        // Any remaining live sessions were closed by `hlse-transfer-release` under shutdown before
        // it exited.
    }
}

impl Contexts {
    /// A slot for each of `gpus`, with no context held, reservation through
    /// `reservations`, and the background release thread.
    ///
    /// # Errors
    ///
    /// Fails when the background release thread cannot start.
    #[cfg(test)]
    pub(super) fn new(gpus: Vec<GpuContext>, reservations: Reservations) -> std::io::Result<Self> {
        Self::with_release_hook(gpus, reservations, None)
    }

    /// Like [`Self::new`], additionally invoking `on_release_device` on `hlse-transfer-release`
    /// right before closing a GPU's session and flushing deferred CUDA releases (used to evict
    /// persistent fabric imports on that GPU so cached `PeerMapping`s never keep `PrimaryContext`
    /// alive across `Event::Reclaim` or shutdown).
    ///
    /// # Errors
    ///
    /// Fails when the background release thread cannot start.
    pub(super) fn with_release_hook(
        gpus: Vec<GpuContext>,
        reservations: Reservations,
        on_release_device: Option<Arc<dyn Fn(DeviceId) + Send + Sync>>,
    ) -> std::io::Result<Self> {
        let reservations = Arc::new(reservations);
        let release_queue: ReleaseQueue = Arc::new((
            Mutex::new(ReleaseQueueState {
                pending: VecDeque::new(),
                closed: false,
            }),
            Condvar::new(),
        ));
        let slots: Vec<Arc<Slot>> = gpus
            .into_iter()
            .map(|gpu| {
                Arc::new(Slot {
                    gpu,
                    reservations: Arc::clone(&reservations),
                    release_queue: Arc::clone(&release_queue),
                    on_release_device: on_release_device.clone(),
                    state: Mutex::new(State {
                        core: TransferContext::new(),
                        session: None,
                    }),
                    changed: Condvar::new(),
                })
            })
            .collect();
        let worker_queue = Arc::clone(&release_queue);
        let worker_slots = slots.clone();
        // The Transfer Server serves no online steps: the release thread's driver calls enter the
        // gate at once.
        let release_thread = platform::background::spawn(
            std::thread::Builder::new().name("hlse-transfer-release".into()),
            Admission::Immediate,
            move |background| {
                let (lock, cv) = &*worker_queue;
                loop {
                    let release = {
                        let mut queue = ::service::lock(lock);
                        while queue.pending.is_empty() && !queue.closed {
                            queue = ::service::wait(cv, queue);
                        }
                        queue.pending.pop_front()
                    };
                    match release {
                        Some(Release::Session(slot)) => slot.release_if_idle(background),
                        Some(Release::Staging { slot, bytes }) => {
                            slot.end_staging(background, bytes);
                        }
                        None => break,
                    }
                }
                // The queue closed with the contexts: the sessions still live close under
                // shutdown, without RPCs to a server that is gone.
                for slot in &worker_slots {
                    slot.shutdown();
                    slot.release_if_idle(background);
                }
            },
        )?;
        Ok(Self {
            slots,
            release_queue,
            release_thread: Some(release_thread),
        })
    }

    /// Marks the context manager as shutting down so any queued or subsequent release tears down
    /// its GPU session directly without issuing `WindowBegin`/`WindowEnd` RPCs to a dead server.
    pub(super) fn begin_shutdown(&self) {
        for slot in &self.slots {
            slot.shutdown();
        }
    }

    /// Hook called when an allocation mapping drops so live GPU sessions release its entries.
    pub(super) fn forget_hook(self: &Arc<Self>) -> Arc<dyn Fn(u64) + Send + Sync> {
        let contexts = Arc::clone(self);
        Arc::new(move |id| contexts.forget(id))
    }

    /// Ends `holds`; dropping the last hold of any GPU schedules asynchronous release on
    /// `hlse-transfer-release` without blocking the caller.
    pub(super) fn release(&self, holds: Vec<Hold>) {
        drop(holds);
    }

    /// A hold on `device`; its context is retained once the hold uses it
    /// ([`Hold::session`]).
    pub(super) fn hold(&self, device: DeviceId) -> Result<Hold, String> {
        let slot = self
            .slots
            .iter()
            .find(|slot| slot.gpu.device == device)
            .ok_or_else(|| format!("{device} is not visible to the Transfer Server"))?;
        {
            let mut state = slot.lock();
            state.core.take(ContextInput::AcquireHold);
            while state.core.next().is_some() {}
        }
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
        let spawned = platform::background::spawn(
            std::thread::Builder::new().name("hlse-transfer-start".into()),
            Admission::Immediate,
            move |background| {
                if let Err(error) = starter.session(background) {
                    tracing::warn!(
                        %error,
                        %gpu,
                        "a transfer session did not start the GPU's context: its first task does"
                    );
                }
            },
        );
        if let Err(error) = spawned {
            tracing::warn!(
                %error,
                "a transfer session's GPU context waits for its first task: no thread starts it"
            );
        }
        Ok(hold)
    }

    /// Requests an explicit release of `device`'s CUDA primary context once all active [`Hold`]s
    /// end (`holders == 0`), triggered by Storage Server `Event::Reclaim` either when the GPU has
    /// no remaining non-`TransferContext` usage/work or under quota/device memory pressure.
    ///
    /// If no session is currently retained or retaining (e.g. already released or already closing),
    /// this is a no-op so a stale release signal never poisons a later session.
    pub(super) fn request_release(&self, device: DeviceId) {
        let Some(slot) = self.slots.iter().find(|slot| slot.gpu.device == device) else {
            return;
        };
        let mut enqueue = false;
        {
            let mut state = slot.lock();
            state.core.take(ContextInput::RequestRelease);
            while let Some(output) = state.core.next() {
                if output == ContextOutput::EnqueueRelease {
                    enqueue = true;
                }
            }
        }
        if enqueue {
            slot.enqueue_release();
        }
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

/// One GPU's holds and, while one of them used the GPU, its session.
///
/// Each GPU retains, measures, and releases its primary context independently (serialized per-GPU
/// by [`TransferContext`] + `changed` and coordinated with other processes via per-GPU Storage
/// Server `WindowBegin`/`WindowEnd` RPCs and `platform::private::lock_device_window(device)`).
pub(super) struct Slot {
    gpu: GpuContext,
    reservations: Arc<Reservations>,
    release_queue: ReleaseQueue,
    on_release_device: Option<Arc<dyn Fn(DeviceId) + Send + Sync>>,
    state: Mutex<State>,
    /// Signalled when a session started or closed.
    changed: Condvar,
}

struct State {
    /// Formally verified context retention/release lifecycle machine.
    core: TransferContext,
    /// Data-plane GPU session handle; `Some` iff `core.is_retained()`.
    session: Option<Arc<Session>>,
}

impl Slot {
    fn lock(&self) -> MutexGuard<'_, State> {
        ::service::lock(&self.state)
    }

    fn is_stopping(&self) -> bool {
        self.lock().core.is_stopping()
    }

    fn shutdown(self: &Arc<Self>) {
        let mut enqueue = false;
        {
            let mut state = self.lock();
            state.core.take(ContextInput::Shutdown);
            while let Some(output) = state.core.next() {
                if output == ContextOutput::EnqueueRelease {
                    enqueue = true;
                }
            }
        }
        if enqueue {
            self.enqueue_release();
        }
    }

    fn enqueue_release(self: &Arc<Self>) {
        self.enqueue(Release::Session(Arc::clone(self)));
    }

    /// Queues `release` on `hlse-transfer-release`; a release queued once the contexts closed is
    /// dropped, as the thread closes every session and the server is gone.
    fn enqueue(&self, release: Release) {
        let (lock, cv) = &*self.release_queue;
        let mut queue = ::service::lock(lock);
        if !queue.closed {
            queue.pending.push_back(release);
            cv.notify_one();
        }
    }

    /// Ends a staging reservation of `bytes` on this GPU: waits for the driver calls the process
    /// deferred, among them the unmapping and release of the staging chunk's storage, so the
    /// storage is free, and then tells the main thread, which owns the staging totals, that the
    /// bytes are free. The ending is fire-and-forget: it is never refused.
    fn end_staging(&self, background: &Background, bytes: u64) {
        if let Err(error) = platform::reclaim::flush(background) {
            tracing::warn!(%error, gpu = %self.name(), "releasing a staging chunk failed");
        }
        if !self.is_stopping() {
            let _ = self.reservations.send(Reservation::ReleaseStaging {
                gpu: self.gpu.uuid,
                total: self.gpu.total,
                bytes,
            });
        }
    }

    /// The session, started when there is none. One session starts or
    /// closes at a time: a use while the previous session closes waits for
    /// the close, and then starts a new one.
    fn session(self: &Arc<Self>, background: &Background) -> Result<Arc<Session>, String> {
        self.session_with(|| self.retain(background))
    }

    /// Per-GPU single-flight wrapper for [`Self::session`]: guarantees at most one retain/release
    /// runs per GPU slot at a time while leaving distinct GPUs completely concurrent.
    fn session_with(
        self: &Arc<Self>,
        start: impl FnOnce() -> Result<Arc<Session>, String>,
    ) -> Result<Arc<Session>, String> {
        let mut state = self.lock();
        loop {
            state.core.take(ContextInput::TryBeginRetain);
            match state.core.next() {
                Some(ContextOutput::UseRetained) => {
                    if let Some(session) = state.session.as_ref() {
                        return Ok(Arc::clone(session));
                    }
                    return Err(
                        "retained transfer context is missing its session handle".to_owned()
                    );
                }
                Some(ContextOutput::BeginRetain) => break,
                Some(ContextOutput::WaitPhaseChange) => {
                    state = ::service::wait(&self.changed, state);
                }
                other => unreachable!("unexpected TryBeginRetain output: {other:?}"),
            }
        }
        drop(state);

        // The caller's hold keeps the slot's holders above 0 meanwhile, so
        // no close runs beside the start. Guard the Retaining phase so even an unwind settles
        // `TransferContext` via `FinishRetain { succeeded: false }` instead of wedging waiters.
        struct RetainPhaseGuard<'a> {
            slot: &'a Arc<Slot>,
            settled: bool,
        }
        impl Drop for RetainPhaseGuard<'_> {
            fn drop(&mut self) {
                if !self.settled {
                    self.slot.finish_retain(None);
                }
            }
        }
        let mut phase_guard = RetainPhaseGuard {
            slot: self,
            settled: false,
        };
        let started = start();
        phase_guard.settled = true;
        self.finish_retain(started.as_ref().ok().cloned());
        started
    }

    fn finish_retain(self: &Arc<Self>, session: Option<Arc<Session>>) {
        let (mut enqueue, mut notify) = (false, false);
        {
            let mut state = self.lock();
            state.core.take(ContextInput::FinishRetain {
                succeeded: session.is_some(),
            });
            if let Some(session) = session {
                state.session = Some(session);
            }
            while let Some(output) = state.core.next() {
                match output {
                    ContextOutput::EnqueueRelease => enqueue = true,
                    ContextOutput::NotifyChanged => notify = true,
                    _ => {}
                }
            }
        }
        if notify {
            self.changed.notify_all();
        }
        if enqueue {
            self.enqueue_release();
        }
    }

    /// The moment the Transfer Server starts to hold the GPU's context: it enters the GPU's
    /// exclusive device measurement window, retains and enters the primary context, flushes
    /// deferred driver calls, measures this process's NVML storage minus its already-accounted
    /// `cuMemCreate` and private VMM handles, and settles `StorageTag::TransferContext` to that exact
    /// driver-context size. On CUDA OOM, it exits the window, requests reclaim for this GPU's
    /// calibrated context size via Storage Server, and retries while positive physical bytes are
    /// freed.
    fn retain(&self, background: &Background) -> Result<Arc<Session>, String> {
        let nvml = platform::Nvml::init().map_err(|error| {
            format!(
                "opening NVML to measure transfer context on {}: {error}",
                self.name()
            )
        })?;
        self.retain_with(background, |device, read_only_registration| {
            let _ = platform::reclaim::flush(background);
            let context = PrimaryContext::retain(device).map_err(|error| {
                let is_oom = matches!(error, platform::Error::Driver { code: 2, .. });
                (
                    format!("retaining the CUDA context of {}: {error}", self.name()),
                    is_oom,
                )
            })?;
            // Enter the context once to ensure driver initialization completes before sampling
            // this process's NVML storage.
            if let Err(error) = context.enter() {
                let is_oom = matches!(error, platform::Error::Driver { code: 2, .. });
                drop(context);
                return Err((
                    format!("entering CUDA context of {}: {error}", self.name()),
                    is_oom,
                ));
            }
            let (nvml_bytes, created_bytes, measured) = {
                // Hold the local device window lock across flush + sampling (matching
                // `MeasuredWindow::enter`/`settle`) so neither deferred `Drop` releases nor
                // concurrent `PhysicalAllocation::create`/`release` calls can skew `created_bytes`
                // relative to NVML.
                let _local = platform::private::lock_device_window(background, device);
                let _ = platform::reclaim::flush(background);
                let nvml_bytes = nvml.process_storage(device).map_err(|error| {
                    (
                        format!("measuring NVML process storage on {}: {error}", self.name()),
                        false,
                    )
                })?;
                let created_bytes = platform::created_bytes(device);
                let private_bytes = platform::private::nvml_counted_bytes(device);
                (
                    nvml_bytes,
                    created_bytes,
                    driver_context_bytes(nvml_bytes, created_bytes, private_bytes),
                )
            };
            let host_segment_granularity =
                platform::DeviceAllocation::granularity(background, device)
                    .ok()
                    .filter(|&g| g > 0)
                    .unwrap_or_else(os_page_size);
            let session = Arc::new(Session {
                device,
                read_only_registration,
                host_segment_granularity,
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

    /// Executes the per-GPU `WindowBegin` -> retain/measure -> `WindowEnd` protocol using
    /// `acquire_context`, completely independent across GPUs.
    ///
    /// On CUDA OOM (`is_oom == true`), exits the device window and requests reclaim for this GPU's
    /// calibrated `context_bytes` from Storage Server, retrying strictly while Storage Server
    /// reports `freed > 0` physical bytes reclaimed.
    fn retain_with(
        &self,
        background: &Background,
        mut acquire_context: impl FnMut(
            DeviceId,
            bool,
        )
            -> Result<(Arc<Session>, u64, u64, u64), (String, bool)>,
    ) -> Result<Arc<Session>, String> {
        let started = Instant::now();
        let reclaim_bytes = if self.gpu.context_bytes > 0 {
            self.gpu.context_bytes
        } else {
            platform::DeviceAllocation::granularity(background, self.gpu.device).unwrap_or(0) as u64
        };

        loop {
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
                    let _ = platform::reclaim::flush(background);
                    self.end_window_with(0);
                    if is_oom && reclaim_bytes > 0 {
                        tracing::warn!(
                            gpu = %self.name(),
                            reclaim_bytes,
                            "retaining Transfer Server CUDA context hit OOM; requesting reclaim"
                        );
                        let (rec_tx, rec_rx) = mpsc::sync_channel(1);
                        self.reservations.send(Reservation::RequestReclaim {
                            gpu: self.gpu.uuid,
                            bytes: reclaim_bytes,
                            response: rec_tx,
                        })?;
                        if rec_rx
                            .recv()
                            .ok()
                            .and_then(Result::ok)
                            .is_some_and(|freed| freed > 0)
                        {
                            continue;
                        }
                    }
                    return Err(message);
                }
            }
        }
    }

    /// Runs on `hlse-transfer-release` (or during final `Contexts::drop`) to tear down an idle
    /// GPU session when [`TransferContext`] emits [`ContextOutput::BeginRelease`]. Returns
    /// immediately if a new hold arrived meanwhile or passive ownership still keeps the context
    /// resident without pressure.
    fn release_if_idle(&self, background: &Background) {
        let (session, stopping) = {
            let mut state = self.lock();
            let mut dequeued = true;
            loop {
                state.core.take(ContextInput::TryBeginRelease { dequeued });
                dequeued = false;
                match state.core.next() {
                    Some(ContextOutput::BeginRelease { stopping }) => {
                        let Some(session) = state.session.take() else {
                            drop(state);
                            self.finish_release();
                            return;
                        };
                        break (session, stopping);
                    }
                    Some(ContextOutput::WaitPhaseChange) => {
                        state = ::service::wait(&self.changed, state);
                    }
                    Some(ContextOutput::ReleaseNotNeeded) => return,
                    other => unreachable!("unexpected TryBeginRelease output: {other:?}"),
                }
            }
        };
        struct ReleasePhaseGuard<'a> {
            slot: &'a Slot,
            settled: bool,
        }
        impl Drop for ReleasePhaseGuard<'_> {
            fn drop(&mut self) {
                if !self.settled {
                    self.slot.finish_release();
                }
            }
        }
        let mut phase_guard = ReleasePhaseGuard {
            slot: self,
            settled: false,
        };
        self.release(background, &session, stopping);
        phase_guard.settled = true;
        self.finish_release();
    }

    fn finish_release(&self) {
        let mut notify = false;
        {
            let mut state = self.lock();
            state.core.take(ContextInput::FinishRelease);
            while let Some(output) = state.core.next() {
                match output {
                    ContextOutput::NotifyChanged => notify = true,
                    other => {
                        debug_assert!(
                            false,
                            "unexpected TransferContext output from FinishRelease: {other:?}"
                        );
                    }
                }
            }
        }
        if notify {
            self.changed.notify_all();
        }
    }

    /// The moment the Transfer Server stops holding the GPU's context: inside the GPU's exclusive
    /// device window, closes registrations, mappings, and the context, flushes deferred driver
    /// calls so physical HBM is free, and exits the window settling `StorageTag::TransferContext`
    /// to 0.
    ///
    /// During shutdown (`stopping == true`, after the Storage Server connection closed), skips the
    /// Storage Server window RPCs completely so teardown never blocks waiting for a dead event loop.
    fn release(&self, background: &Background, session: &Session, stopping: bool) {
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

        if let Some(on_release) = &self.on_release_device {
            on_release(self.gpu.device);
        }
        session.close();
        if let Err(error) = platform::reclaim::flush(background) {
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
        let mut enqueue = false;
        {
            let mut state = self.slot.lock();
            state.core.take(ContextInput::ReleaseHold);
            while let Some(output) = state.core.next() {
                if output == ContextOutput::EnqueueRelease {
                    enqueue = true;
                }
            }
        }
        if enqueue {
            self.slot.enqueue_release();
        }
    }
}

impl Hold {
    /// The GPU this hold retains.
    pub(super) fn device(&self) -> DeviceId {
        self.0.slot.gpu.device
    }

    /// The GPU's session, started (its context reserved and retained) when the
    /// GPU has none. The caller uses it only while it holds this hold, and
    /// never on the main thread, which places the reservation.
    pub(super) fn session(&self, background: &Background) -> Result<Arc<Session>, String> {
        self.0.slot.session(background)
    }

    /// Reserves `bytes` more of the peers' stagings on the GPU in every quota of the GPU, before
    /// the caller creates a staging chunk of them; the reservation ends when the returned
    /// reservation drops, which the caller drops once the chunk's storage is released. Waits for
    /// the server, so never on the main thread.
    ///
    /// Accounting for `StorageTag::Staging` is owned exclusively by the Transfer Server's main
    /// thread (`StagingQuotas`), so this method holds no cross-thread lock across the RPC.
    ///
    /// # Errors
    ///
    /// A quota of the GPU has no room for the bytes, or the Transfer Server stops.
    pub(super) fn reserve_staging(&self, bytes: u64) -> Result<StagingReservation, String> {
        let slot = &self.0.slot;
        if bytes == 0 {
            return Ok(StagingReservation {
                slot: Arc::clone(slot),
                bytes: 0,
            });
        }
        let (response, responded) = mpsc::sync_channel(1);
        slot.reservations.send(Reservation::ReserveStaging {
            gpu: slot.gpu.uuid,
            total: slot.gpu.total,
            bytes,
            response,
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
        Ok(StagingReservation {
            slot: Arc::clone(slot),
            bytes,
        })
    }
}

/// Bytes of a peer's staging chunk reserved in every quota of its GPU ([`Hold::reserve_staging`]).
/// Dropping it, after the chunk's storage is unmapped, queues its end on `hlse-transfer-release`,
/// which waits for the driver calls the process deferred, so the storage is free, and then sends a
/// fire-and-forget release to the main thread ([`Slot::end_staging`]). The dropping thread waits
/// for nothing.
pub(super) struct StagingReservation {
    slot: Arc<Slot>,
    bytes: u64,
}

impl Drop for StagingReservation {
    fn drop(&mut self) {
        if self.bytes == 0 {
            return;
        }
        self.slot.enqueue(Release::Staging {
            slot: Arc::clone(&self.slot),
            bytes: self.bytes,
        });
    }
}

/// One GPU's context while the Transfer Server holds it, and what lives in
/// it, by the id of the allocation it was made for.
pub(super) struct Session {
    device: DeviceId,
    /// Whether the GPU registers host storage for reads alone.
    read_only_registration: bool,
    /// Hardware VMM granularity on this GPU (or host OS page size fallback), used as the
    /// fixed-stride floor for incremental host-storage registration.
    host_segment_granularity: usize,
    /// `None` once the session closed.
    live: Mutex<Option<Live>>,
}

/// A session's objects. Fields drop in declaration order: RDMA registrations
/// before the mappings they register, and mappings/host registrations before
/// the CUDA context they live in.
struct Live {
    remote: HashMap<(Transport, u64), Arc<TryOnce<RegisteredRange>>>,
    host: HashMap<u64, Arc<TryOnce<SegmentedHostRange<HostRegistration>>>>,
    mappings: HashMap<u64, Arc<TryOnce<PeerMapping>>>,
    _context: PrimaryContext,
}

impl Session {
    /// Looks up or inserts the lazy entry of `id` in one of the session's tables under
    /// `self.live`, returning its shared [`TryOnce`] handle so callers perform slow CUDA/RDMA
    /// initialization outside the table lock and retry after transient errors.
    fn entry<T>(
        &self,
        table: impl FnOnce(&mut Live) -> &mut HashMap<u64, Arc<TryOnce<T>>>,
        id: u64,
    ) -> Result<Arc<TryOnce<T>>, String> {
        let mut live = ::service::lock(&self.live);
        let live = live.as_mut().ok_or("the GPU's transfer session closed")?;
        Ok(Arc::clone(table(live).entry(id).or_default()))
    }

    /// The range of `mapped`, a device allocation on this GPU, as this GPU's
    /// mapping of it states it, mapped with access for every GPU that can
    /// address it.
    pub(super) fn device_range(
        &self,
        background: &Background,
        mapped: &Mapping,
    ) -> Result<DeviceRange, String> {
        let entry = self.entry(|live| &mut live.mappings, mapped.id())?;
        let mapping = entry.get_or_try_init(|| mapped.import_device(background, self.device))?;
        Ok(DeviceRange::from(mapping))
    }

    /// Non-blocking sibling of [`Self::device_range`]: returns `Ok(None)` immediately when
    /// another copy thread is already importing `mapped` on this GPU so callers can work-steal
    /// other unimported allocations in parallel.
    pub(super) fn try_device_range(
        &self,
        background: &Background,
        mapped: &Mapping,
    ) -> Result<Option<DeviceRange>, String> {
        let entry = self.entry(|live| &mut live.mappings, mapped.id())?;
        let Some(mapping) =
            entry.try_get_or_try_init(|| mapped.import_device(background, self.device))?
        else {
            return Ok(None);
        };
        Ok(Some(DeviceRange::from(mapping)))
    }

    /// Fixed-stride segment size in bytes for registering subranges of host allocation `mapped`
    /// in this GPU's session: the least common multiple of the GPU's VMM allocation granularity
    /// and the backing `memfd` alignment floor (`max(os_page, st_blksize)`).
    pub(super) fn host_segment_bytes(&self, mapped: &Mapping) -> usize {
        lcm_usize(self.host_segment_granularity, mapped.backing_page_size())
    }

    /// Registers segment `seg_idx` of `mapped`, host storage, in this GPU's session so its copy
    /// engines reach `[seg_start, seg_start + seg_len)` without faulting or pinning the unfaulted
    /// tail of a sparse host-region `memfd`. Returns `(segment_range, seg_start)`.
    ///
    /// A read-only allocation registers for reads alone on a GPU that
    /// supports it, and as a plain registration of its read-only mapping on
    /// one that does not, which refuses the read-only flag
    /// ([`super::devices::Gpu::read_only_registration`]). Either way the
    /// Transfer Server only reads a read-only allocation: the server refuses
    /// it as a destination.
    pub(super) fn host_range_segment(
        &self,
        background: &Background,
        mapped: &Mapping,
        seg_idx: usize,
    ) -> Result<(DeviceRange, u64), String> {
        let segment_bytes = self.host_segment_bytes(mapped);
        let entry = self.entry(|live| &mut live.host, mapped.id())?;
        let host_range =
            entry.get_or_try_init(|| -> Result<SegmentedHostRange<HostRegistration>, String> {
                let (map, length) = mapped.map_host()?;
                SegmentedHostRange::new(map, length, segment_bytes)
            })?;
        let device = self.device;
        let read_only = !mapped.writable() && self.read_only_registration;
        host_range.ensure_segment(
            seg_idx,
            |pointer, seg_len| {
                let map = host_range.mapping();
                // SAFETY: `pointer..pointer + seg_len` lies strictly inside `map`, which
                // `HostRegistration` retains via `Arc<HostMap>` until its deferred unregistration
                // completes, and distinct `seg_idx` subranges never overlap.
                let registered = unsafe {
                    if read_only {
                        HostRegistration::read_only(background, device, map, pointer, seg_len)
                    } else {
                        HostRegistration::new(background, device, map, pointer, seg_len)
                    }
                };
                registered.map_err(|error| format!("registering host storage segment: {error}"))
            },
            |reg| DeviceRange::from(reg),
        )
    }

    /// Non-blocking sibling of [`Self::host_range_segment`]: returns `Ok(None)` immediately when
    /// another copy thread is currently mapping `mapped` or registering `seg_idx`.
    pub(super) fn try_host_range_segment(
        &self,
        background: &Background,
        mapped: &Mapping,
        seg_idx: usize,
    ) -> Result<Option<(DeviceRange, u64)>, String> {
        let segment_bytes = self.host_segment_bytes(mapped);
        let entry = self.entry(|live| &mut live.host, mapped.id())?;
        let Some(host_range) = entry.try_get_or_try_init(
            || -> Result<SegmentedHostRange<HostRegistration>, String> {
                let (map, length) = mapped.map_host()?;
                SegmentedHostRange::new(map, length, segment_bytes)
            },
        )?
        else {
            return Ok(None);
        };
        let device = self.device;
        let read_only = !mapped.writable() && self.read_only_registration;
        host_range.try_ensure_segment(
            seg_idx,
            |pointer, seg_len| {
                let map = host_range.mapping();
                // SAFETY: `pointer..pointer + seg_len` lies strictly inside `map`, which
                // `HostRegistration` retains via `Arc<HostMap>` until its deferred unregistration
                // completes, and distinct `seg_idx` subranges never overlap.
                let registered = unsafe {
                    if read_only {
                        HostRegistration::read_only(background, device, map, pointer, seg_len)
                    } else {
                        HostRegistration::new(background, device, map, pointer, seg_len)
                    }
                };
                registered.map_err(|error| format!("registering host storage segment: {error}"))
            },
            |reg| DeviceRange::from(reg),
        )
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
        background: &Background,
        transport: Transport,
        mapped: &Mapping,
        register: impl FnOnce(u64, usize) -> Result<RegisteredRange, String>,
    ) -> Result<RegionHandle, String> {
        // The registration names the bytes by address, a value the NIC's library takes.
        let address = self.device_range(background, mapped)?.ptr().address();
        let entry = {
            let mut live = ::service::lock(&self.live);
            let live = live.as_mut().ok_or("the GPU's transfer session closed")?;
            Arc::clone(live.remote.entry((transport, mapped.id())).or_default())
        };
        let registration = entry.get_or_try_init(|| {
            let len = mapped.length()?;
            register(address, len)
        })?;
        Ok(registration.region())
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
    use std::sync::atomic::Ordering;

    use super::*;

    /// Starts a thread that retains as a copy thread does: with a capability of its own, admitted
    /// at once, since the Transfer Server serves no online steps.
    fn spawn_copy_thread<T: Send + 'static>(
        work: impl FnOnce(&Background) -> T + Send + 'static,
    ) -> std::thread::JoinHandle<T> {
        platform::background::spawn(std::thread::Builder::new(), Admission::Immediate, work)
            .expect("the operating system starts a thread")
    }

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
    fn contexts_joins_release_thread_cleanly_on_drop() {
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

        // Exercise the release thread queue before shutdown.
        contexts.release(Vec::new());
        // Drop must join the release thread promptly without hanging or panicking.
        let started = Instant::now();
        drop(contexts);
        assert!(started.elapsed() < std::time::Duration::from_secs(2));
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
                context_bytes: 512 << 20,
                read_only_registration: false,
            }],
            Reservations {
                sender,
                wake: Arc::new(writer),
            },
        )
        .unwrap();

        let hold_before_shutdown = contexts.hold(DeviceId(0)).unwrap();
        let hold_during_shutdown = contexts.hold(DeviceId(0)).unwrap();
        let _ = contexts.slots[0]
            .session_with(|| {
                Ok(Arc::new(Session {
                    device: DeviceId(0),
                    read_only_registration: false,
                    host_segment_granularity: os_page_size(),
                    live: Mutex::new(None),
                }))
            })
            .unwrap();
        drop(hold_before_shutdown);

        let (done_tx, done_rx) = mpsc::channel();
        let handle = std::thread::spawn(move || {
            contexts.begin_shutdown();
            drop(hold_during_shutdown);
            drop(contexts);
            let _ = done_tx.send(());
        });

        done_rx
            .recv_timeout(std::time::Duration::from_secs(2))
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
    fn last_hold_drop_releases_session_and_settles_transfer_context_to_zero() {
        let (_reader, writer) = rustix::pipe::pipe_with(
            rustix::pipe::PipeFlags::CLOEXEC | rustix::pipe::PipeFlags::NONBLOCK,
        )
        .unwrap();
        let (sender, receiver) = mpsc::channel();
        let gpu0 = [1u8; 16];
        let contexts = Contexts::new(
            vec![GpuContext {
                device: DeviceId(0),
                uuid: gpu0,
                total: 1 << 30,
                context_bytes: 512 << 20,
                read_only_registration: false,
            }],
            Reservations {
                sender,
                wake: Arc::new(writer),
            },
        )
        .unwrap();

        let hold_a = contexts.hold(DeviceId(0)).unwrap();
        let hold_b = contexts.hold(DeviceId(0)).unwrap();
        let _ = contexts.slots[0]
            .session_with(|| {
                Ok(Arc::new(Session {
                    device: DeviceId(0),
                    read_only_registration: false,
                    host_segment_granularity: os_page_size(),
                    live: Mutex::new(None),
                }))
            })
            .unwrap();
        drop(hold_a);
        assert!(contexts.slots[0].lock().session.is_some());

        // Dropping the last hold on the SAME thread that owns `receiver` (simulating the Transfer
        // Server main thread in `Event::PeerEnded` or `transfer()`) keeps the session warm until
        // an explicit release (`Event::Reclaim`), which MUST return immediately without blocking
        // on `WindowBegin`, then let this same thread service `WindowBegin` and `WindowEnd(0)`.
        contexts.request_release(DeviceId(0));
        assert!(contexts.slots[0].lock().session.is_some());
        drop(hold_b);
        let msg = receiver
            .recv_timeout(std::time::Duration::from_secs(2))
            .expect("release thread must issue WindowBegin asynchronously");
        match msg {
            Reservation::WindowBegin { gpu, response } => {
                assert_eq!(gpu, gpu0);
                response.send(Ok(())).unwrap();
            }
            _ => panic!("expected WindowBegin for async GPU release"),
        }
        let end_msg = receiver
            .recv_timeout(std::time::Duration::from_secs(2))
            .expect("release thread must settle TransferContext to 0");
        match end_msg {
            Reservation::WindowEnd { gpu, bytes, .. } => {
                assert_eq!((gpu, bytes), (gpu0, 0));
            }
            _ => panic!("expected WindowEnd(0) for async GPU release"),
        }

        drop(contexts);
    }

    #[test]
    fn retain_with_requests_exact_calibrated_reclaim_on_oom_and_stops_when_exhausted() {
        use std::sync::atomic::AtomicUsize;

        let (_reader, writer) = rustix::pipe::pipe_with(
            rustix::pipe::PipeFlags::CLOEXEC | rustix::pipe::PipeFlags::NONBLOCK,
        )
        .unwrap();
        let (sender, receiver) = mpsc::channel();
        let gpu0 = [7u8; 16];
        let calibrated_bytes = 640_u64 << 20;
        let contexts = Contexts::new(
            vec![GpuContext {
                device: DeviceId(0),
                uuid: gpu0,
                total: 8 << 30,
                context_bytes: calibrated_bytes,
                read_only_registration: false,
            }],
            Reservations {
                sender,
                wake: Arc::new(writer),
            },
        )
        .unwrap();

        let responder = std::thread::spawn(move || {
            let mut reclaim_requests = Vec::new();
            let mut replies = VecDeque::from([Ok(calibrated_bytes), Ok(0)]);
            while let Ok(msg) = receiver.recv() {
                match msg {
                    Reservation::WindowBegin { response, .. } => {
                        let _ = response.send(Ok(()));
                    }
                    Reservation::WindowEnd { response, .. } => {
                        if let Some(reply) = response {
                            let _ = reply.send(Ok(()));
                        }
                    }
                    Reservation::RequestReclaim {
                        gpu,
                        bytes,
                        response,
                    } => {
                        reclaim_requests.push((gpu, bytes));
                        let _ = response.send(replies.pop_front().unwrap_or(Ok(0)));
                    }
                    Reservation::Quota { .. }
                    | Reservation::ReserveStaging { .. }
                    | Reservation::ReleaseStaging { .. } => {}
                }
            }
            reclaim_requests
        });

        let slot = Arc::clone(&contexts.slots[0]);
        // The test thread is no thread `background::spawn` started: the retains run on one that
        // `background::run` starts, as the copy threads' retains run on theirs.
        platform::background::run(Admission::Immediate, |background| {
            let attempts = AtomicUsize::new(0);
            // Attempt 1 hits OOM -> reclaim frees `calibrated_bytes` -> attempt 2 succeeds.
            let session = slot
                .retain_with(background, |device, read_only_registration| {
                    if attempts.fetch_add(1, Ordering::AcqRel) == 0 {
                        return Err(("CUDA_ERROR_OUT_OF_MEMORY".to_owned(), true));
                    }
                    Ok((
                        Arc::new(Session {
                            device,
                            read_only_registration,
                            host_segment_granularity: os_page_size(),
                            live: Mutex::new(None),
                        }),
                        calibrated_bytes,
                        0,
                        calibrated_bytes,
                    ))
                })
                .expect("second attempt after positive reclaim must succeed");
            assert_eq!(session.device, DeviceId(0));
            assert_eq!(attempts.load(Ordering::Acquire), 2);

            // When reclaim returns `freed == 0` (exhausted), `retain_with` stops immediately instead of
            // spinning or repeating arbitrary retries.
            let exhausted_attempts = AtomicUsize::new(0);
            let err = slot
                .retain_with(background, |_, _| {
                    exhausted_attempts.fetch_add(1, Ordering::AcqRel);
                    Err(("CUDA_ERROR_OUT_OF_MEMORY".to_owned(), true))
                })
                .err()
                .expect("OOM after exhausted reclaim must fail");
            assert!(err.contains("CUDA_ERROR_OUT_OF_MEMORY"));
            assert_eq!(exhausted_attempts.load(Ordering::Acquire), 1);
        });

        contexts.begin_shutdown();
        drop(slot);
        drop(contexts);
        let requests = responder.join().unwrap();
        assert_eq!(
            requests,
            vec![(gpu0, calibrated_bytes), (gpu0, calibrated_bytes)]
        );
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
            Contexts::new(
                vec![
                    GpuContext {
                        device: DeviceId(0),
                        uuid: gpu0,
                        total: 1 << 30,
                        context_bytes: 512 << 20,
                        read_only_registration: false,
                    },
                    GpuContext {
                        device: DeviceId(1),
                        uuid: gpu1,
                        total: 1 << 30,
                        context_bytes: 512 << 20,
                        read_only_registration: false,
                    },
                ],
                Reservations {
                    sender,
                    wake: Arc::new(writer),
                },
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
                    host_segment_granularity: os_page_size(),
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
        let t0a = spawn_copy_thread(move |background| {
            slot0_a.session_with(|| {
                slot0_a.retain_with(background, |dev, ro| {
                    retains_a.fetch_add(1, Ordering::AcqRel);
                    make_dummy_session(dev, ro)
                })
            })
        });

        gpu0_began_rx
            .recv_timeout(std::time::Duration::from_secs(2))
            .expect("GPU 0 did not reach WindowBegin");

        let slot0_b = Arc::clone(&contexts.slots[0]);
        let retains_b = Arc::clone(&gpu0_retains);
        let t0b = spawn_copy_thread(move |background| {
            slot0_b.session_with(|| {
                slot0_b.retain_with(background, |dev, ro| {
                    retains_b.fetch_add(1, Ordering::AcqRel);
                    make_dummy_session(dev, ro)
                })
            })
        });

        // While GPU 0 is suspended inside `WindowBegin`, GPU 1 must retain and settle its window
        // immediately without blocking on GPU 0.
        let slot1 = Arc::clone(&contexts.slots[1]);
        let (gpu1_done_tx, gpu1_done_rx) = mpsc::sync_channel(1);
        let t1 = spawn_copy_thread(move |background| {
            let res = slot1.session_with(|| slot1.retain_with(background, make_dummy_session));
            let _ = gpu1_done_tx.send(res);
        });

        let session1 = gpu1_done_rx
            .recv_timeout(std::time::Duration::from_secs(2))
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

    #[test]
    fn sequential_short_holds_keep_context_warm_with_single_retain_until_explicit_release() {
        use std::sync::atomic::AtomicUsize;

        let (_reader, writer) = rustix::pipe::pipe_with(
            rustix::pipe::PipeFlags::CLOEXEC | rustix::pipe::PipeFlags::NONBLOCK,
        )
        .unwrap();
        let (sender, receiver) = mpsc::channel();
        let gpu0 = [31u8; 16];
        let measured = 715_128_832_u64;
        let contexts = Contexts::new(
            vec![GpuContext {
                device: DeviceId(0),
                uuid: gpu0,
                total: 8 << 30,
                context_bytes: measured,
                read_only_registration: false,
            }],
            Reservations {
                sender,
                wake: Arc::new(writer),
            },
        )
        .unwrap();

        let slot = Arc::clone(&contexts.slots[0]);
        let retains = Arc::new(AtomicUsize::new(0));
        let retains_for_retain = Arc::clone(&retains);
        let make_session = move |device: DeviceId, read_only_registration: bool| {
            retains_for_retain.fetch_add(1, Ordering::AcqRel);
            Ok((
                Arc::new(Session {
                    device,
                    read_only_registration,
                    host_segment_granularity: os_page_size(),
                    live: Mutex::new(None),
                }),
                measured,
                0,
                measured,
            ))
        };

        // First hold retains the context (representing either a Fabric or non-Fabric GPU).
        let first_hold = contexts.hold(DeviceId(0)).unwrap();
        let slot_for_retain = Arc::clone(&slot);
        let retain_thread = spawn_copy_thread(move |background| {
            slot_for_retain.session_with(|| slot_for_retain.retain_with(background, make_session))
        });

        match receiver
            .recv_timeout(std::time::Duration::from_secs(2))
            .expect("initial retain must issue WindowBegin")
        {
            Reservation::WindowBegin { gpu, response } => {
                assert_eq!(gpu, gpu0);
                response.send(Ok(())).unwrap();
            }
            _ => panic!("expected WindowBegin for initial retain"),
        }
        match receiver
            .recv_timeout(std::time::Duration::from_secs(2))
            .expect("initial retain must issue WindowEnd")
        {
            Reservation::WindowEnd {
                gpu,
                bytes,
                response,
                ..
            } => {
                assert_eq!((gpu, bytes), (gpu0, measured));
                response.unwrap().send(Ok(())).unwrap();
            }
            _ => panic!("expected WindowEnd for initial retain"),
        }
        let first_session = retain_thread.join().unwrap().unwrap();
        drop(first_hold);

        // Five consecutive short `Hold`s reuse the exact same session with zero releases and
        // zero additional retains (hardware-agnostic across Fabric and non-Fabric GPUs).
        for _ in 0..5 {
            let hold = contexts.hold(DeviceId(0)).unwrap();
            let reused = slot
                .session_with(|| panic!("warm resident context must not re-retain"))
                .unwrap();
            assert!(Arc::ptr_eq(&first_session, &reused));
            drop(hold);
        }
        assert_eq!(retains.load(Ordering::Acquire), 1);
        assert!(slot.lock().session.is_some());
        assert!(
            receiver
                .recv_timeout(std::time::Duration::from_millis(50))
                .is_err(),
            "no release RPC may fire across consecutive short holds before explicit release"
        );

        // Explicit release (empty-GPU or memory-pressure `Event::Reclaim`) while `holders == 0`
        // releases immediately and settles `StorageTag::TransferContext = 0`.
        contexts.request_release(DeviceId(0));
        match receiver
            .recv_timeout(std::time::Duration::from_secs(2))
            .expect("explicit release must trigger WindowBegin")
        {
            Reservation::WindowBegin { gpu, response } => {
                assert_eq!(gpu, gpu0);
                response.send(Ok(())).unwrap();
            }
            _ => panic!("expected WindowBegin for explicit release"),
        }
        match receiver
            .recv_timeout(std::time::Duration::from_secs(2))
            .expect("explicit release must settle TransferContext to 0")
        {
            Reservation::WindowEnd {
                gpu, tag, bytes, ..
            } => {
                assert_eq!((gpu, tag, bytes), (gpu0, StorageTag::TransferContext, 0));
            }
            _ => panic!("expected WindowEnd(TransferContext, 0)"),
        }
        assert!(slot.lock().session.is_none());

        drop(slot);
        drop(contexts);
    }

    #[test]
    fn explicit_release_evicts_idle_context_defers_while_held_and_ignores_stale_requests() {
        let (_reader, writer) = rustix::pipe::pipe_with(
            rustix::pipe::PipeFlags::CLOEXEC | rustix::pipe::PipeFlags::NONBLOCK,
        )
        .unwrap();
        let (sender, receiver) = mpsc::channel();
        let gpu0 = [32u8; 16];
        let contexts = Contexts::new(
            vec![GpuContext {
                device: DeviceId(0),
                uuid: gpu0,
                total: 8 << 30,
                context_bytes: 512 << 20,
                read_only_registration: false,
            }],
            Reservations {
                sender,
                wake: Arc::new(writer),
            },
        )
        .unwrap();

        let slot = Arc::clone(&contexts.slots[0]);

        // Helper: install a fresh session through `TransferContext` and await its async release.
        let install_session = |slot: &Arc<Slot>| {
            let _ = slot
                .session_with(|| {
                    Ok(Arc::new(Session {
                        device: DeviceId(0),
                        read_only_registration: false,
                        host_segment_granularity: os_page_size(),
                        live: Mutex::new(None),
                    }))
                })
                .unwrap();
        };
        let expect_release_to_zero = |rx: &mpsc::Receiver<Reservation>| {
            match rx
                .recv_timeout(std::time::Duration::from_secs(2))
                .expect("expected async WindowBegin")
            {
                Reservation::WindowBegin { gpu, response } => {
                    assert_eq!(gpu, gpu0);
                    response.send(Ok(())).unwrap();
                }
                _ => panic!("expected WindowBegin"),
            }
            match rx
                .recv_timeout(std::time::Duration::from_secs(2))
                .expect("expected async WindowEnd(0)")
            {
                Reservation::WindowEnd {
                    gpu, tag, bytes, ..
                } => {
                    assert_eq!((gpu, tag, bytes), (gpu0, StorageTag::TransferContext, 0));
                }
                _ => panic!("expected WindowEnd(TransferContext, 0)"),
            }
        };

        // 1) Idle (`holders == 0`): explicit release tears down immediately and settles to 0.
        install_session(&slot);
        contexts.request_release(DeviceId(0));
        expect_release_to_zero(&receiver);
        assert!(slot.lock().session.is_none());
        assert!(!slot.lock().core.release_requested());

        // 2) Stale release when no session is held must NOT poison a subsequent session.
        contexts.request_release(DeviceId(0));
        assert!(!slot.lock().core.release_requested());
        let warm_hold = contexts.hold(DeviceId(0)).unwrap();
        install_session(&slot);
        drop(warm_hold);
        assert!(slot.lock().session.is_some());
        assert!(
            receiver
                .recv_timeout(std::time::Duration::from_millis(50))
                .is_err(),
            "subsequent session must stay warm after earlier stale release"
        );

        // 3) Active `Hold` (`holders == 1`): explicit release defers teardown until `Hold` drops,
        //    then releases immediately and settles to 0.
        let active_hold = contexts.hold(DeviceId(0)).unwrap();
        contexts.request_release(DeviceId(0));
        assert!(slot.lock().session.is_some());
        assert!(
            receiver
                .recv_timeout(std::time::Duration::from_millis(50))
                .is_err(),
            "explicit release must never tear down an actively held session"
        );
        drop(active_hold);
        expect_release_to_zero(&receiver);
        assert!(slot.lock().session.is_none());

        drop(slot);
        drop(contexts);
    }

    /// Reproduces the Transfer Server main-thread vs helper-thread staging deadlock
    /// (`HANDOFF.md:292-299`): a helper thread calling `Hold::reserve_staging` waits for the main
    /// thread to submit and answer its quota request while the main thread drops another peer's
    /// `StagingReservation` on `Event::PeerEnded`. Dropping `StagingReservation` must NEVER block
    /// on a lock held by `Hold::reserve_staging`.
    #[test]
    fn staging_drop_on_main_thread_while_helper_reserves_does_not_deadlock() {
        let (_reader, writer) = rustix::pipe::pipe_with(
            rustix::pipe::PipeFlags::CLOEXEC | rustix::pipe::PipeFlags::NONBLOCK,
        )
        .unwrap();
        let (sender, receiver) = mpsc::channel();
        let gpu0 = [7u8; 16];
        let contexts = Contexts::new(
            vec![GpuContext {
                device: DeviceId(0),
                uuid: gpu0,
                total: 1 << 30,
                context_bytes: 512 << 20,
                read_only_registration: false,
            }],
            Reservations {
                sender,
                wake: Arc::new(writer),
            },
        )
        .unwrap();

        let hold_a = contexts.hold(DeviceId(0)).unwrap();
        let hold_b = contexts.hold(DeviceId(0)).unwrap();

        // First establish Peer A's live `StagingReservation` (100 bytes).
        let a_handle = std::thread::spawn(move || hold_a.reserve_staging(100).unwrap());
        match receiver
            .recv_timeout(std::time::Duration::from_secs(2))
            .expect("expected Peer A staging reserve")
        {
            Reservation::ReserveStaging {
                gpu,
                bytes,
                response,
                ..
            } => {
                assert_eq!((gpu, bytes), (gpu0, 100));
                response.send(Ok(())).unwrap();
            }
            _ => panic!("expected Peer A ReserveStaging"),
        }
        let peer_a_reservation = a_handle.join().unwrap();

        // Now Peer B's helper calls `reserve_staging(200)` and waits on the main thread's reply.
        let b_handle = std::thread::spawn(move || hold_b.reserve_staging(200));
        let peer_b_msg = receiver
            .recv_timeout(std::time::Duration::from_secs(2))
            .expect("expected Peer B staging reserve");

        // Before replying to Peer B, simulate dropping Peer A's staging while Peer B's reserve is
        // still awaiting a main-thread reply. Dropping must succeed immediately without blocking
        // and emit a fire-and-forget `ReleaseStaging { bytes: 100 }`.
        let (dropped_tx, dropped_rx) = mpsc::sync_channel(1);
        let drop_thread = std::thread::spawn(move || {
            drop(peer_a_reservation);
            let _ = dropped_tx.send(());
        });
        let drop_result = dropped_rx.recv_timeout(std::time::Duration::from_millis(500));

        // Verify the fire-and-forget release message arrived while Peer B was still waiting.
        let release_msg = receiver.recv_timeout(std::time::Duration::from_millis(500));

        // Always reply to Peer B so worker threads unwind even on test failure.
        match peer_b_msg {
            Reservation::ReserveStaging {
                gpu,
                bytes,
                response,
                ..
            } => {
                assert_eq!((gpu, bytes), (gpu0, 200));
                let _ = response.send(Ok(()));
            }
            _ => panic!("expected Peer B ReserveStaging"),
        }
        let peer_b_reservation = b_handle.join().unwrap().unwrap();
        drop_thread.join().unwrap();
        drop(peer_b_reservation);
        match receiver
            .recv_timeout(std::time::Duration::from_secs(2))
            .expect("expected Peer B ReleaseStaging")
        {
            Reservation::ReleaseStaging { gpu, bytes, .. } => {
                assert_eq!((gpu, bytes), (gpu0, 200));
            }
            _ => panic!("expected Peer B ReleaseStaging"),
        }
        drop(contexts);

        drop_result.expect(
            "dropping Peer A's StagingReservation must never block while Peer B awaits main-thread \
             reserve reply",
        );
        match release_msg.expect("expected fire-and-forget ReleaseStaging from Peer A drop") {
            Reservation::ReleaseStaging { gpu, bytes, .. } => {
                assert_eq!((gpu, bytes), (gpu0, 100));
            }
            _ => panic!("expected Peer A ReleaseStaging"),
        }
    }
}
