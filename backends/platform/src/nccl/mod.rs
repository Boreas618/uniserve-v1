//! Stream-ordered NCCL communicators.

mod fabric;
mod ffi;
mod multicast;
mod rendezvous;

pub(crate) use multicast::clear_probed as clear_multicast_probed;
pub use multicast::{Fill, Reservation, SymmetricHeap, SymmetricWindow};

use std::ffi::c_void;
use std::marker::PhantomData;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use ffi::{Handle, api};

use crate::sys::nccl as sys;
use crate::{Background, Reclaim};
use crate::{DeviceId, Error, Lease, PrimaryContext, Result, Stream, lock};

/// `graphUsageMode` 1: the communicator's collectives are captured into CUDA graphs, at most one
/// such graph is in flight at a time, and its eager collectives are ordered behind that graph by
/// the stream they share.
///
/// NCCL's default, 2, also serves graphs and eager launches in flight on unrelated streams. It
/// pays with one event-record node per captured collective, which serializes the collective
/// against launches NCCL cannot see. The driver holds about 2^18 such nodes in one process; a
/// Qwen3-MoE TP2 process held 261,072 and ran, and TP4 failed instantiating a graph at 286,552
/// with `CUDA_ERROR_OUT_OF_MEMORY` and "Failed to instantiate EVENT_RECORD node". A main process
/// holds a graph per bucket per device with a collective after attention and after the experts of
/// every layer, so the default does not fit a node's worth of devices.
///
/// Mode 1 holds here by construction. Each communicator belongs to one runner, which launches its
/// graphs and its eager forwards on its own stream, and a [`Communicator`]'s collectives started
/// on another stream fork from that stream and join it again. In one graph NCCL still orders a
/// communicator's collectives in capture order. `NCCL_GRAPH_MIXING_SUPPORT`, when it is set,
/// overrides this attribute.
const GRAPH_USAGE_ONE_GRAPH: i32 = 1;

/// The 128-byte rendezvous token every rank of a communicator initializes
/// with. Rank 0 creates it and the caller hands it to the other ranks.
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct UniqueId(pub [u8; 128]);

impl std::fmt::Debug for UniqueId {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str("UniqueId(..)")
    }
}

impl UniqueId {
    pub fn new() -> Result<Self> {
        let api = api()?;
        let mut id = sys::ncclUniqueId::default();
        // SAFETY: NCCL writes the 128-byte id.
        api.check(unsafe { (api.get_unique_id)(&mut id) }, "ncclGetUniqueId")?;
        // `c_char` is signed on some targets; the token's bytes are the same either way.
        Ok(Self(id.internal.map(|byte| byte.to_ne_bytes()[0])))
    }

    /// The token as NCCL's ABI passes it.
    fn raw(&self) -> sys::ncclUniqueId {
        sys::ncclUniqueId {
            internal: self.0.map(|byte| std::ffi::c_char::from_ne_bytes([byte])),
        }
    }
}

/// `ncclRedOp_t` (built-in reductions).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(i32)]
pub enum ReduceOp {
    Sum = sys::ncclSum as i32,
    Prod = sys::ncclProd as i32,
    Max = sys::ncclMax as i32,
    Min = sys::ncclMin as i32,
    Avg = sys::ncclAvg as i32,
}

/// Phase timings captured during [`Communicator::init`] / [`Communicator::init_local`], in ms.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct InitTiming {
    pub primary_ctx_ms: u64,
    pub nccl_init_ms: u64,
    pub multicast_ms: u64,
}

/// RAII guard for a freshly created `ncclComm_t` during [`Communicator::init`]. Dropping it
/// without calling [`Self::into_raw`] aborts the handle via `ncclCommAbort` so early error returns
/// never leak communicators.
struct PendingCommunicator {
    api: &'static ffi::Api,
    raw: Handle,
}

impl PendingCommunicator {
    const fn new(api: &'static ffi::Api, raw: Handle) -> Self {
        Self { api, raw }
    }

    fn into_raw(mut self) -> Handle {
        let raw = self.raw;
        self.raw = std::ptr::null_mut();
        raw
    }
}

impl Drop for PendingCommunicator {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            // SAFETY: this guard holds exclusive ownership of a newly created or partially
            // initialized communicator that was never committed into a `Communicator`.
            let _ = unsafe { (self.api.comm_abort)(self.raw) };
            self.raw = std::ptr::null_mut();
        }
    }
}

/// Lifecycle state of one `ncclComm_t` serialized across `try_destroy` and asynchronous `abort`.
///
/// While live, retains the communicator's `PrimaryContext` so `AbortHandle::abort` can safely enter
/// the context; transitioning to `Aborted` or `Destroyed` moves the `PrimaryContext` out so
/// surviving `AbortHandle`s never retain a CUDA context after teardown.
enum TeardownState {
    Live(Option<PrimaryContext>),
    Aborted,
    Destroyed,
}

/// Shared teardown state for one `ncclComm_t`, allowing an external owner (via [`AbortHandle`])
/// to call `ncclCommAbort` while a worker thread may still be blocked inside a collective, while
/// serializing teardown so `ncclCommAbort` and `ncclCommDestroy` never run concurrently or twice
/// on the same handle.
struct CommLifecycle {
    /// Raw `ncclComm_t` pointer value (`0` once aborted or destroyed).
    raw: AtomicUsize,
    /// Serializes `try_destroy` and `abort` against each other.
    teardown: Mutex<TeardownState>,
    /// Test-only hook executed in place of `ncclCommAbort` during CPU unit tests.
    #[cfg(test)]
    on_abort: Option<Box<dyn Fn() -> Result<()> + Send + Sync>>,
}

// SAFETY: `raw` is accessed atomically and torn down at most once under `teardown`;
// `PrimaryContext` is `Send + Sync`.
unsafe impl Send for CommLifecycle {}
// SAFETY: as above; all mutable teardown transitions are synchronized behind `teardown`.
unsafe impl Sync for CommLifecycle {}

impl CommLifecycle {
    fn new(raw: Handle, context: PrimaryContext) -> Arc<Self> {
        Arc::new(Self {
            raw: AtomicUsize::new(raw as usize),
            teardown: Mutex::new(TeardownState::Live(Some(context))),
            #[cfg(test)]
            on_abort: None,
        })
    }

    fn live_raw(&self, call: &'static str) -> Result<Handle> {
        let raw = self.raw.load(Ordering::Acquire) as Handle;
        if raw.is_null() {
            return Err(Error::invalid(format!(
                "{call} called on a communicator that was already aborted or destroyed"
            )));
        }
        Ok(raw)
    }

    fn is_aborted(&self) -> bool {
        matches!(*lock(&self.teardown), TeardownState::Aborted)
    }

    fn is_closed(&self) -> bool {
        !matches!(*lock(&self.teardown), TeardownState::Live(_))
    }

    /// Checks an NCCL status returned by a collective without dereferencing `raw` after an
    /// asynchronous [`Self::abort`] or [`Communicator::try_destroy`] has freed the handle.
    ///
    /// Fast path (`ncclSuccess`) acquires no lock. On error, holds `self.teardown` across `check`
    /// so `ncclGetLastError(raw)` runs only while `TeardownState::Live(_)` still owns `raw` and
    /// cannot race with `ncclCommAbort(raw)`; once `Aborted` or `Destroyed`, passes a null handle.
    fn check_status_with<F>(&self, status: sys::ncclResult_t, raw: Handle, check: F) -> Result<()>
    where
        F: FnOnce(Handle) -> Result<()>,
    {
        if status == sys::ncclSuccess {
            return Ok(());
        }
        let state = lock(&self.teardown);
        let handle = if matches!(*state, TeardownState::Live(_))
            && self.raw.load(Ordering::Acquire) as Handle == raw
        {
            raw
        } else {
            std::ptr::null_mut()
        };
        check(handle)
    }

    /// Checks an NCCL collective status safely against concurrent asynchronous [`Self::abort`].
    fn check_status(
        &self,
        api: &ffi::Api,
        status: sys::ncclResult_t,
        call: &'static str,
        raw: Handle,
    ) -> Result<()> {
        self.check_status_with(status, raw, |handle| api.check_comm(status, call, handle))
    }

    /// Executes `ncclCommAbort` on a live communicator without calling `reclaim::flush()` or
    /// opening `MeasuredWindow`. Returns `Some((device, before_driver))` when `snapshot` was
    /// requested and a live communicator was aborted so an external caller with `&Background` can
    /// settle `StorageTag::Process` afterward.
    fn abort_raw(
        &self,
        snapshot: bool,
    ) -> Result<Option<(DeviceId, Option<crate::private::DriverSnapshot>)>> {
        let (released_context, device_for_settle, before_driver, res) = {
            let mut state = lock(&self.teardown);
            if !matches!(*state, TeardownState::Live(_)) {
                return Ok(None);
            }
            #[cfg(test)]
            if let Some(hook) = &self.on_abort {
                let prev = std::mem::replace(&mut *state, TeardownState::Aborted);
                self.raw.store(0, Ordering::Release);
                drop(state);
                drop(prev);
                hook()?;
                return Ok(None);
            }
            let api = api()?;
            let context = match std::mem::replace(&mut *state, TeardownState::Aborted) {
                TeardownState::Live(context) => context,
                _ => return Ok(None),
            };
            let Some(context) = context else {
                self.raw.store(0, Ordering::Release);
                return Ok(None);
            };
            let device = context.device();
            let raw = self.raw.swap(0, Ordering::AcqRel) as Handle;
            if raw.is_null() {
                drop(state);
                drop(context);
                return Ok(None);
            }
            let before_driver = snapshot
                .then(|| crate::private::snapshot_driver(device))
                .flatten();
            let res = match context.enter() {
                Ok(_guard) => {
                    // SAFETY: `teardown` guarantees `raw` is torn down once and never concurrently
                    // with `ncclCommDestroy`; `context` stays retained for the full call.
                    let status = unsafe { (api.comm_abort)(raw) };
                    api.check(status, "ncclCommAbort")
                }
                Err(error) => Err(error),
            };
            (context, device, before_driver, res)
        };
        // Drop the retained primary context outside the `teardown` lock before settling memory.
        drop(released_context);
        res.map(|()| Some((device_for_settle, before_driver)))
    }

    fn abort(&self, background: &Background) -> Result<()> {
        let settled = self.abort_raw(true)?;
        // Settle driver-attributed process memory outside the `teardown` lock so entering
        // `MeasuredWindow` never blocks a concurrent worker thread checking `is_aborted`.
        // This method requires `&Background`, so `cuda-reclaim` callbacks (`&Reclaim`) cannot call
        // it at compile time and must use `Communicator::abort_deferred`.
        if let Some((device_for_settle, before_driver)) = settled {
            let prior = crate::private::process_bytes(device_for_settle);
            if let Ok(window) = crate::private::MeasuredWindow::enter(
                background,
                device_for_settle,
                crate::private::StorageTag::Process,
                prior,
            ) {
                let _ = window.settle_observed_since(before_driver);
            }
        }
        Ok(())
    }
}

/// Non-owning, thread-safe handle for aborting one [`Communicator`] (`ncclCommAbort`) before
/// joining a worker thread that may be blocked inside a collective.
///
/// Idempotent and serialized against [`Communicator::try_destroy`]: once aborted, a subsequent
/// `try_destroy` becomes a clean no-op instead of double-destroying the handle.
#[derive(Clone)]
pub struct AbortHandle {
    lifecycle: Arc<CommLifecycle>,
}

impl std::fmt::Debug for AbortHandle {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("AbortHandle")
            .field("closed", &self.is_closed())
            .finish()
    }
}

impl AbortHandle {
    /// Aborts the underlying communicator locally via `ncclCommAbort` without waiting on peers or
    /// acquiring the worker's collective-issue lock.
    pub fn abort(&self, background: &Background) -> Result<()> {
        self.lifecycle.abort(background)
    }

    /// Whether [`Self::abort`] has already aborted this communicator.
    pub fn is_aborted(&self) -> bool {
        self.lifecycle.is_aborted()
    }

    /// Whether this communicator has already been aborted or destroyed.
    pub fn is_closed(&self) -> bool {
        self.lifecycle.is_closed()
    }
}

/// One rank's NCCL communicator.
///
/// Every operation is enqueued on the stream passed to it, which belongs to
/// the communicator's device. Collective calls must be issued in the same
/// order on every rank; group several with [`group`].
///
/// # One communicator per device, driven by that device's thread
///
/// The main process drives every GPU of its node from one thread per device,
/// and each of those threads owns its device's communicator and
/// issues all of its collectives. [`Communicator::init`] blocks until every
/// rank of the communicator has joined, so the ranks' threads must call it
/// concurrently: called one after another in a single thread it never returns.
/// [`group`] covers collective operations, not initialization. A communicator
/// is `Send` but not `Sync`: one thread uses it at a time.
///
/// ```compile_fail,E0277
/// fn require_sync<T: Sync>() {}
/// require_sync::<platform::Communicator>();
/// ```
///
/// # A captured graph outlives no communicator
///
/// A graph that captured a collective must be destroyed before its
/// communicator's [`Communicator::try_destroy`] runs:
/// `ncclCommDestroy` waits for the communicator's work and does not return while
/// such a graph still references it. The owner's order is therefore: destroy
/// or rebind a captured graph, drain its stream, then destroy the
/// communicator.
///
/// Release is explicit because it is collective: [`Communicator::try_destroy`]
/// checks preconditions (symmetric buffer leases idle, context entry) before
/// calling `ncclCommDestroy`, and [`Communicator::abort`] / [`AbortHandle::abort`] tears
/// the communicator down locally after a failure or during forced teardown. Dropping a
/// communicator that was neither destroyed nor aborted leaks its `ncclComm_t` deliberately: an
/// implicit destroy could wait forever for peers that never arrive, and an abort
/// could free resources that captured graphs still use. Any symmetric multicast
/// buffers whose leases remain live stay mapped until their last lease drops.
pub struct Communicator {
    lifecycle: Arc<CommLifecycle>,
    context: PrimaryContext,
    rank: i32,
    size: i32,
    symmetric: Option<SymmetricHeap>,
    init_timing: InitTiming,
    /// Keeps `Communicator` `!Sync` so only one thread issues collectives at a time.
    _not_sync: PhantomData<*const ()>,
}

// SAFETY: a communicator may be used from any one thread at a time; NCCL
// forbids concurrent calls on one communicator. It is therefore Send and not
// Sync: a `&Communicator` cannot cross to another thread, and the collectives
// take `&self` because the ownership rules already keep two threads from
// reaching one communicator at once, allowing a forward context to hold
// `Option<&Communicator>` and issue collectives on its device thread.
unsafe impl Send for Communicator {}

impl Communicator {
    fn init_nccl(
        background: &Background,
        device: DeviceId,
        size: i32,
        rank: i32,
        id: &UniqueId,
    ) -> Result<Self> {
        if size <= 0 || !(0..size).contains(&rank) {
            return Err(Error::invalid(format!(
                "rank {rank} is outside a communicator of {size} ranks"
            )));
        }
        let began = std::time::Instant::now();
        let api = api()?;
        let context = PrimaryContext::retain(device)?;
        let primary_ctx_ms = began.elapsed().as_millis() as u64;
        let _guard = context.enter()?;

        let nccl_began = std::time::Instant::now();
        let before_driver = crate::private::snapshot_driver(device);
        let mut raw = std::ptr::null_mut();
        let mut config = sys::ncclConfig_t::initializer();
        config.graphUsageMode = GRAPH_USAGE_ONE_GRAPH;
        // SAFETY: NCCL reads the config, which outlives the call, and writes one handle.
        let status =
            unsafe { (api.comm_init_rank_config)(&mut raw, size, id.raw(), rank, &mut config) };
        let nccl_init_ms = nccl_began.elapsed().as_millis() as u64;
        let pending = PendingCommunicator::new(api, raw);
        api.check_comm(status, "ncclCommInitRankConfig", pending.raw)?;
        // Settle the exact post-init driver-attributed delta inside a brief single-GPU window
        // after the multi-rank NCCL collective barrier completes. Holding `MeasuredWindow`
        // across `ncclCommInitRankConfig` can deadlock co-resident slots executing an on-demand
        // cold-bucket graph instantiation (`MeasuredWindow`) on one rank while sibling ranks wait
        // in an active TP collective on the same GPUs.
        let prior_process = crate::private::process_bytes(device);
        let window = crate::private::MeasuredWindow::enter(
            background,
            device,
            crate::private::StorageTag::Process,
            prior_process,
        )?;
        let _ = window.settle_observed_since(before_driver)?;
        let lifecycle = CommLifecycle::new(pending.into_raw(), context.clone());
        Ok(Self {
            lifecycle,
            context,
            rank,
            size,
            symmetric: None,
            init_timing: InitTiming {
                primary_ctx_ms,
                nccl_init_ms,
                multicast_ms: 0,
            },
            _not_sync: PhantomData,
        })
    }

    /// Joins communicator `id` as `rank` of `size` on `device`. Every rank
    /// calls this once with the same id; the call blocks until all joined.
    ///
    /// When `size >= 2`, `fabric_arena_bytes` is `Some(bytes)` (`bytes > 0`), and every
    /// participating device supports NVSwitch multicast with MNNVL fabric handles
    /// (`CU_MEM_HANDLE_TYPE_FABRIC`), also establishes a cross-process/multi-host
    /// [`SymmetricHeap`] sized to `bytes` (rounded up to allocation granularity); otherwise falls
    /// back transparently to standard NCCL.
    pub fn init(
        background: &Background,
        device: DeviceId,
        size: i32,
        rank: i32,
        fabric_arena_bytes: Option<usize>,
        id: &UniqueId,
    ) -> Result<Self> {
        let mut comm = Self::init_nccl(background, device, size, rank, id)?;
        if size >= 2
            && let Some(arena_bytes) = fabric_arena_bytes.filter(|&b| b > 0)
        {
            let began = std::time::Instant::now();
            comm.symmetric = fabric::rendezvous_fabric_over_nccl(
                background,
                &comm,
                device,
                size,
                rank,
                arena_bytes,
                id,
            );
            comm.init_timing.multicast_ms = began.elapsed().as_millis() as u64;
        }
        Ok(comm)
    }

    /// Joins communicator `id` as `rank` of `size` on `device`, conducting multi-host MNNVL
    /// fabric multicast setup over `exchange` (CPU-socket all-gather gathering `send` in rank
    /// order `0..size`, returning `size * send.len()` bytes).
    ///
    /// When `fabric_arena_bytes` is `Some(bytes)` (`bytes > 0`), materializes a `bytes`-byte
    /// fabric arena immediately; when `None`, probes fabric capability and granularity only (zero
    /// HBM allocated) so the caller can materialize the arena to exact profiled symmetric buffer
    /// demand via [`SymmetricHeap::materialize_fabric`]; when `Some(0)`, disables fabric multicast.
    pub fn init_with_exchange(
        background: &Background,
        device: DeviceId,
        size: i32,
        rank: i32,
        exchange: &dyn Fn(&[u8]) -> Result<Vec<u8>>,
        fabric_arena_bytes: Option<usize>,
        id: &UniqueId,
    ) -> Result<Self> {
        let mut comm = Self::init_nccl(background, device, size, rank, id)?;
        if size >= 2 && fabric_arena_bytes != Some(0) {
            let began = std::time::Instant::now();
            comm.symmetric = fabric::rendezvous_fabric_with_exchange(
                background,
                device,
                size,
                rank,
                exchange,
                fabric_arena_bytes,
                id,
            );
            comm.init_timing.multicast_ms = began.elapsed().as_millis() as u64;
        }
        Ok(comm)
    }

    /// Joins communicator `id` as `rank` of `size` on `device` when every rank
    /// of the communicator resides in this process.
    ///
    /// Identical to [`Self::init`], and additionally gives the communicator a
    /// heap of symmetric buffers ([`Self::symmetric`]) when every participating
    /// device supports NVSwitch multicast without requiring MNNVL fabric handles.
    /// Callers must only invoke this when all `size` ranks call it concurrently
    /// in the same process.
    pub fn init_local(
        background: &Background,
        device: DeviceId,
        size: i32,
        rank: i32,
        id: &UniqueId,
    ) -> Result<Self> {
        let mut comm = Self::init_nccl(background, device, size, rank, id)?;
        if size >= 2 {
            let began = std::time::Instant::now();
            comm.symmetric = multicast::rendezvous(background, device, size, rank, id);
            comm.init_timing.multicast_ms = began.elapsed().as_millis() as u64;
        }
        Ok(comm)
    }

    /// Initialization phase timings recorded when this communicator was created.
    pub fn init_timing(&self) -> InitTiming {
        self.init_timing
    }

    /// Returns the cached process-local NVSwitch multicast probe result for `devices`, if known.
    pub fn local_multicast_probed(devices: &[DeviceId]) -> Option<bool> {
        multicast::local_multicast_probed(devices)
    }

    /// Seeds the process-local NVSwitch multicast probe cache for `devices` from an already
    /// verified parent process so a colocated child skips repeating the throwaway probe.
    pub fn seed_local_multicast_probe(devices: &[DeviceId], supported: bool) {
        multicast::seed_local_multicast_probe(devices, supported);
    }

    pub fn device(&self) -> DeviceId {
        self.context.device()
    }

    pub fn rank(&self) -> i32 {
        self.rank
    }

    pub fn size(&self) -> i32 {
        self.size
    }

    /// Returns a non-owning, thread-safe [`AbortHandle`] that can abort this communicator
    /// asynchronously (`ncclCommAbort`) before joining a thread blocked in a collective.
    pub fn abort_handle(&self) -> AbortHandle {
        AbortHandle {
            lifecycle: Arc::clone(&self.lifecycle),
        }
    }

    /// Whether this communicator has already been aborted via [`Self::abort`] or
    /// [`AbortHandle::abort`].
    pub fn is_aborted(&self) -> bool {
        self.lifecycle.is_aborted()
    }

    /// Reduces `count` elements from every rank into every rank's `recv` (in
    /// place when both ranges start at the same address).
    ///
    /// `dtype` is the elements' type. Each buffer is the lease of the memory
    /// the collective reads or writes, from its first byte. The call checks,
    /// before any NCCL call, that `stream` belongs to this communicator's
    /// device and that `count` elements of `dtype` fit both leases; the caller
    /// holds the leases until the stream (or every replay of a graph that
    /// captured the call) completed.
    ///
    /// Takes `&self` so that a caller may hold the group as a shared reference
    /// on its device thread; the type is not `Sync`, so a shared reference
    /// never reaches a second thread, enforcing the one-thread-at-a-time rule
    /// NCCL requires of a communicator.
    pub fn all_reduce(
        &self,
        stream: &Stream,
        send: &Lease,
        recv: &Lease,
        count: usize,
        dtype: DataType,
        op: ReduceOp,
    ) -> Result<()> {
        self.ready(stream, "ncclAllReduce")?;
        let needed = elements_bytes(count, dtype)?;
        require_room(byte_len(send)?, needed, "send")?;
        require_room(byte_len(recv)?, needed, "recv")?;
        let (_capture_gate, _guard) = self.enter_nccl_call(stream, "ncclAllReduce")?;

        let raw = self.lifecycle.live_raw("ncclAllReduce")?;
        let api = api()?;
        // SAFETY: the leases hold `count` elements of `dtype`, which the checks above
        // establish, and the caller holds them until the stream completes.
        let status = unsafe {
            (api.all_reduce)(
                pointer(send),
                pointer(recv),
                count,
                dtype.code(),
                op as i32,
                raw,
                stream.handle(),
            )
        };
        self.lifecycle
            .check_status(api, status, "ncclAllReduce", raw)
    }

    /// The heap of symmetric buffers this communicator's ranks share, which the kernels that
    /// meet its ranks through memory reserve their buffers in, or `None` when it has none:
    /// decided once, at [`Self::init_local`], for every rank together (ranks on one host whose
    /// devices are joined by NVSwitch multicast). The heap's buffers live as long as the
    /// communicator of any rank holds it.
    pub fn symmetric(&self) -> Option<SymmetricHeap> {
        self.symmetric.clone()
    }

    /// Gathers `count` elements from every rank into `recv`, rank-major.
    ///
    /// The checks are [`Self::all_reduce`]'s, with `count` elements required in
    /// `send` and `size * count` in `recv`.
    pub fn all_gather(
        &self,
        stream: &Stream,
        send: &Lease,
        recv: &Lease,
        count: usize,
        dtype: DataType,
    ) -> Result<()> {
        self.ready(stream, "ncclAllGather")?;
        require_room(byte_len(send)?, elements_bytes(count, dtype)?, "send")?;
        require_room(
            byte_len(recv)?,
            ranks_bytes(count, dtype, self.size)?,
            "recv",
        )?;
        let (_capture_gate, _guard) = self.enter_nccl_call(stream, "ncclAllGather")?;

        let raw = self.lifecycle.live_raw("ncclAllGather")?;
        let api = api()?;
        // SAFETY: as in `all_reduce`, with `size * count` elements in `recv`.
        let status = unsafe {
            (api.all_gather)(
                pointer(send),
                pointer(recv),
                count,
                dtype.code(),
                raw,
                stream.handle(),
            )
        };
        self.lifecycle
            .check_status(api, status, "ncclAllGather", raw)
    }

    /// Sends block `j` (`count` elements) of `send` to rank `j` and receives
    /// rank `j`'s block into block `j` of `recv`.
    ///
    /// The checks are [`Self::all_reduce`]'s, with `size * count` elements
    /// required in both ranges.
    pub fn all_to_all(
        &self,
        stream: &Stream,
        send: &Lease,
        recv: &Lease,
        count: usize,
        dtype: DataType,
    ) -> Result<()> {
        self.ready(stream, "ncclAlltoAll")?;
        let needed = ranks_bytes(count, dtype, self.size)?;
        require_room(byte_len(send)?, needed, "send")?;
        require_room(byte_len(recv)?, needed, "recv")?;
        let (_capture_gate, _guard) = self.enter_nccl_call(stream, "ncclAlltoAll")?;

        let raw = self.lifecycle.live_raw("ncclAlltoAll")?;
        let api = api()?;
        // SAFETY: as in `all_reduce`, with `size * count` elements in both.
        let status = unsafe {
            (api.all_to_all)(
                pointer(send),
                pointer(recv),
                count,
                dtype.code(),
                raw,
                stream.handle(),
            )
        };
        self.lifecycle
            .check_status(api, status, "ncclAlltoAll", raw)
    }

    /// Copies `count` elements of `root`'s `send` into every rank's `recv`.
    ///
    /// The checks are [`Self::all_reduce`]'s, and `root` must be one of this
    /// communicator's ranks; `send` is read on `root` only but must hold
    /// `count` elements on every rank since the same call is posted there.
    pub fn broadcast(
        &self,
        stream: &Stream,
        send: &Lease,
        recv: &Lease,
        count: usize,
        dtype: DataType,
        root: i32,
    ) -> Result<()> {
        self.ready(stream, "ncclBroadcast")?;
        self.require_rank(root, "root")?;
        let needed = elements_bytes(count, dtype)?;
        require_room(byte_len(send)?, needed, "send")?;
        require_room(byte_len(recv)?, needed, "recv")?;
        let (_capture_gate, _guard) = self.enter_nccl_call(stream, "ncclBroadcast")?;

        let raw = self.lifecycle.live_raw("ncclBroadcast")?;
        let api = api()?;
        // SAFETY: as in `all_reduce`, with `count` elements in both ranges.
        let status = unsafe {
            (api.broadcast)(
                pointer(send),
                pointer(recv),
                count,
                dtype.code(),
                root,
                raw,
                stream.handle(),
            )
        };
        self.lifecycle
            .check_status(api, status, "ncclBroadcast", raw)
    }

    /// Sends `count` elements to `peer`, which posts a matching
    /// [`Self::recv`].
    ///
    /// The checks are [`Self::all_reduce`]'s, and `peer` must be one of this
    /// communicator's ranks.
    pub fn send(
        &self,
        stream: &Stream,
        data: &Lease,
        count: usize,
        dtype: DataType,
        peer: i32,
    ) -> Result<()> {
        self.ready(stream, "ncclSend")?;
        self.require_rank(peer, "peer")?;
        require_room(byte_len(data)?, elements_bytes(count, dtype)?, "data")?;
        let (_capture_gate, _guard) = self.enter_nccl_call(stream, "ncclSend")?;

        let raw = self.lifecycle.live_raw("ncclSend")?;
        let api = api()?;
        // SAFETY: as in `all_reduce`, with `count` elements in `data`.
        let status = unsafe {
            (api.send)(
                pointer(data),
                count,
                dtype.code(),
                peer,
                raw,
                stream.handle(),
            )
        };
        self.lifecycle.check_status(api, status, "ncclSend", raw)
    }

    /// Receives `count` elements from `peer`.
    ///
    /// The checks are [`Self::all_reduce`]'s, and `peer` must be one of this
    /// communicator's ranks.
    pub fn recv(
        &self,
        stream: &Stream,
        data: &Lease,
        count: usize,
        dtype: DataType,
        peer: i32,
    ) -> Result<()> {
        self.ready(stream, "ncclRecv")?;
        self.require_rank(peer, "peer")?;
        require_room(byte_len(data)?, elements_bytes(count, dtype)?, "data")?;
        let (_capture_gate, _guard) = self.enter_nccl_call(stream, "ncclRecv")?;

        let raw = self.lifecycle.live_raw("ncclRecv")?;
        let api = api()?;
        // SAFETY: as in `all_reduce`, with `count` elements in `data`.
        let status = unsafe {
            (api.recv)(
                pointer(data),
                count,
                dtype.code(),
                peer,
                raw,
                stream.handle(),
            )
        };
        self.lifecycle.check_status(api, status, "ncclRecv", raw)
    }

    /// Enters the communicator's device context and, when `stream` is actively capturing, acquires
    /// `GATE Side B` (`driver_gate::try_enter_capture_nccl`) so background graph capture never
    /// touches `ncclComm_t` concurrently with foreground `GroupMode::GraphSubmit` /
    /// `GraphExec::launch` (`GATE Side A`).
    fn enter_nccl_call(
        &self,
        stream: &Stream,
        call: &'static str,
    ) -> Result<(
        Option<crate::driver_gate::DriverOpGuard>,
        crate::DeviceGuard,
    )> {
        let capture_gate = match stream.capture_status()? {
            crate::CaptureStatus::None => None,
            crate::CaptureStatus::Active => Some(
                crate::driver_gate::try_enter_capture_nccl(call).map_err(|err| {
                    Error::invalid(format!(
                        "{call} on a capturing stream requires an active platform::Capture \
                         scope ({err:?})"
                    ))
                })?,
            ),
            crate::CaptureStatus::Invalidated => {
                return Err(Error::invalid(format!(
                    "{call} refused on an invalidated capturing stream"
                )));
            }
        };
        // NCCL launches on `stream`, which the driver accepts only with the stream's context
        // current on the calling thread; entering it here lets any thread issue a collective.
        let guard = self.context.enter()?;
        Ok((capture_gate, guard))
    }

    /// Fails unless `stream` belongs to this communicator's device.
    fn ready(&self, stream: &Stream, call: &'static str) -> Result<()> {
        if stream.device() != self.device() {
            return Err(Error::invalid(format!(
                "{call} on the communicator of {} takes a stream of that device, not of {}",
                self.device(),
                stream.device()
            )));
        }
        Ok(())
    }

    /// Fails unless `rank` is one of this communicator's ranks.
    fn require_rank(&self, rank: i32, what: &'static str) -> Result<()> {
        if !(0..self.size).contains(&rank) {
            return Err(Error::invalid(format!(
                "{what} {rank} is outside a communicator of {} ranks",
                self.size
            )));
        }
        Ok(())
    }

    /// Destroys the communicator in place without consuming ownership on precondition failure.
    ///
    /// Collective: every rank calls it after all work using the communicator, including graphs
    /// that captured it, has retired. Every precondition (symmetric buffer leases idle, NCCL API
    /// loaded, device context current) is checked before `ncclCommDestroy` runs; on failure (for
    /// example [`Error::Leased`]), `self` retains its `ncclComm_t` so the caller can release
    /// leases and retry instead of leaking the communicator.
    ///
    /// After `ncclCommDestroy` completes, settles `StorageTag::Process` via a post-barrier
    /// [`crate::private::MeasuredWindow`] (mirroring [`Self::init_nccl`]).
    pub fn try_destroy(&mut self, background: &Background) -> Result<()> {
        let device = self.device();
        let (released_context, before_driver, res) = {
            let mut state = lock(&self.lifecycle.teardown);
            if !matches!(*state, TeardownState::Live(_)) {
                // Already aborted or destroyed; drop any remaining symmetric heap outside the lock.
                let remaining = self.symmetric.take();
                drop(state);
                drop(remaining);
                return Ok(());
            }
            if let Some(symmetric) = &self.symmetric {
                symmetric.require_idle(background)?;
            }
            let api = api()?;
            let _guard = self.context.enter()?;

            drop(self.symmetric.take());
            let _ = crate::reclaim::flush(background);
            let before_driver = crate::private::snapshot_driver(device);
            let prev = std::mem::replace(&mut *state, TeardownState::Destroyed);
            let raw = self.lifecycle.raw.swap(0, Ordering::AcqRel) as Handle;
            if raw.is_null() {
                drop(state);
                drop(prev);
                return Ok(());
            }
            // SAFETY: all preconditions hold; `teardown` guarantees the communicator is owned and
            // destroyed once and never concurrently with `ncclCommAbort`.
            let res = api.check(unsafe { (api.comm_destroy)(raw) }, "ncclCommDestroy");
            (prev, before_driver, res)
        };
        drop(released_context);

        // Settle driver-attributed process memory after the collective barrier completes so
        // holding `MeasuredWindow` cannot deadlock co-resident slots.
        let prior_process = crate::private::process_bytes(device);
        if let Ok(window) = crate::private::MeasuredWindow::enter(
            background,
            device,
            crate::private::StorageTag::Process,
            prior_process,
        ) {
            let _ = window.settle_observed_since(before_driver);
        }
        res
    }

    /// Aborts the communicator locally without waiting on peers (used when another rank hit OOM
    /// during collective initialization or startup failed/cancelled before workers started).
    ///
    /// Always runs `ncclCommAbort` even when no accounting window can be opened so failed startup
    /// paths never leak ~1.45 GiB NCCL communicator allocations in a resident host process.
    pub fn abort(mut self, background: &Background) -> Result<()> {
        // Release private VMM symmetric buffers and flush their deferred teardown into the
        // baseline before entering the measurement window and aborting the communicator.
        drop(self.symmetric.take());
        let _ = crate::reclaim::flush(background);
        self.lifecycle.abort(background)
    }

    /// Aborts the communicator from a deferred release callback on `cuda-reclaim` (`&Reclaim`).
    ///
    /// Drops any attached symmetric heap inline on `cuda-reclaim` and calls `ncclCommAbort`
    /// without invoking `reclaim::flush()` or opening `MeasuredWindow` (which would violate the
    /// acyclic `lock_device_window -> park lanes -> cuda-reclaim` hierarchy). External callers
    /// that need immediate `StorageTag::Process` settlement call [`Self::abort`] with
    /// `&Background` instead.
    pub fn abort_deferred(mut self, _reclaim: &Reclaim) -> Result<()> {
        drop(self.symmetric.take());
        self.lifecycle.abort_raw(false).map(|_| ())
    }
}

/// An element type NCCL moves, as `nccl.h` declares it (`ncclDataType_t`): what a collective's
/// elements are, which states their width and the code NCCL reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DataType {
    Int8,
    Uint8,
    Int32,
    Uint32,
    Int64,
    Uint64,
    Float16,
    Float32,
    Float64,
    Bfloat16,
    Float8e4m3,
    Float8e5m2,
}

impl DataType {
    /// The type's `ncclDataType_t` code, as the bindings of `nccl.h` state it.
    fn code(self) -> i32 {
        let code = match self {
            Self::Int8 => sys::ncclInt8,
            Self::Uint8 => sys::ncclUint8,
            Self::Int32 => sys::ncclInt32,
            Self::Uint32 => sys::ncclUint32,
            Self::Int64 => sys::ncclInt64,
            Self::Uint64 => sys::ncclUint64,
            Self::Float16 => sys::ncclFloat16,
            Self::Float32 => sys::ncclFloat32,
            Self::Float64 => sys::ncclFloat64,
            Self::Bfloat16 => sys::ncclBfloat16,
            Self::Float8e4m3 => sys::ncclFloat8e4m3,
            Self::Float8e5m2 => sys::ncclFloat8e5m2,
        };
        // Every code of `nccl.h` is below `ncclNumTypes`, which an `int` holds.
        code as i32
    }

    /// The width in bytes of one element of the type.
    pub const fn width(self) -> usize {
        match self {
            Self::Int8 | Self::Uint8 | Self::Float8e4m3 | Self::Float8e5m2 => 1,
            Self::Float16 | Self::Bfloat16 => 2,
            Self::Int32 | Self::Uint32 | Self::Float32 => 4,
            Self::Int64 | Self::Uint64 | Self::Float64 => 8,
        }
    }
}

/// The bytes `count` elements of the NCCL type `dtype` occupy, without overflowing.
fn elements_bytes(count: usize, dtype: DataType) -> Result<usize> {
    count.checked_mul(dtype.width()).ok_or_else(|| {
        Error::invalid(format!(
            "{count} elements of NCCL type {dtype:?} overflow the byte count"
        ))
    })
}

/// The bytes `size * count` elements of the NCCL type `dtype` occupy, without overflowing.
fn ranks_bytes(count: usize, dtype: DataType, size: i32) -> Result<usize> {
    elements_bytes(count, dtype)?
        .checked_mul(size as usize)
        .ok_or_else(|| {
            Error::invalid(format!(
                "{count} elements of NCCL type {dtype:?} on {size} ranks overflow the byte count"
            ))
        })
}

/// Fails unless `bytes` states at least `needed` bytes from `what`'s pointer.
/// The bytes `lease` lends, as the room checks count them.
fn byte_len(lease: &Lease) -> Result<usize> {
    usize::try_from(lease.bytes())
        .map_err(|_| Error::invalid("a lease larger than the address space"))
}

fn require_room(bytes: usize, needed: usize, what: &'static str) -> Result<()> {
    if bytes < needed {
        return Err(Error::invalid(format!(
            "the {what} range states {bytes} bytes, but the collective needs {needed}"
        )));
    }
    Ok(())
}

fn pointer(lease: &Lease) -> Handle {
    lease.address() as usize as *mut c_void
}

/// Runs `submit` inside `ncclGroupStart` / `ncclGroupEnd`, so that its
/// operations (for example matching sends and receives) launch together.
/// The group is ended even if `submit` returns an error or panics; `submit`'s error is reported
/// first.
pub fn group<R>(submit: impl FnOnce() -> Result<R>) -> Result<R> {
    struct GroupGuard {
        api: &'static ffi::Api,
        active: bool,
    }
    impl Drop for GroupGuard {
        fn drop(&mut self) {
            if self.active {
                // SAFETY: balances `ncclGroupStart` on the same thread during an unwind.
                let _ = unsafe { (self.api.group_end)() };
            }
        }
    }

    let _capture_gate = if crate::driver_gate::in_capture() {
        Some(
            crate::driver_gate::try_enter_capture_nccl("ncclGroup").map_err(|err| {
                Error::invalid(format!(
                    "ncclGroup during stream capture violated lock order ({err:?})"
                ))
            })?,
        )
    } else {
        None
    };

    let api = api()?;
    // SAFETY: group calls take no arguments and nest per thread.
    api.check(unsafe { (api.group_start)() }, "ncclGroupStart")?;
    let mut guard = GroupGuard { api, active: true };
    let result = submit();
    guard.active = false;
    // SAFETY: balances the start above on the same thread.
    let ended = api.check(unsafe { (api.group_end)() }, "ncclGroupEnd");
    let value = result?;
    ended?;
    Ok(value)
}

#[cfg(test)]
mod tests {
    use super::{Communicator, DataType, sys};

    /// The main process moves a communicator to the thread that drives its
    /// device; it never shares one between threads at once.
    #[test]
    fn a_communicator_moves_to_its_device_thread() {
        fn movable<T: Send>() {}
        movable::<Communicator>();
    }

    /// A range's room is checked at the width `nccl.h` gives each type, and each type travels
    /// as the code `nccl.h` gives it.
    #[test]
    fn a_type_has_the_width_and_code_nccl_gives_it() {
        for (dtype, code, width) in [
            (DataType::Int8, sys::ncclInt8, 1),
            (DataType::Uint8, sys::ncclUint8, 1),
            (DataType::Float16, sys::ncclFloat16, 2),
            (DataType::Bfloat16, sys::ncclBfloat16, 2),
            (DataType::Float32, sys::ncclFloat32, 4),
            (DataType::Int64, sys::ncclInt64, 8),
            (DataType::Float8e4m3, sys::ncclFloat8e4m3, 1),
        ] {
            assert_eq!(dtype.width(), width, "{dtype:?}");
            assert_eq!(dtype.code(), code as i32, "{dtype:?}");
        }
        assert_eq!(super::ranks_bytes(3, DataType::Float32, 4).unwrap(), 48);
    }

    /// The rendezvous token every rank exchanges is the header's
    /// `ncclUniqueId`, byte for byte: another size would be another token
    /// than the other ranks hold.
    #[test]
    fn the_unique_id_is_the_headers_token() {
        assert_eq!(
            std::mem::size_of::<super::UniqueId>(),
            sys::NCCL_UNIQUE_ID_BYTES as usize
        );
        assert_eq!(
            std::mem::size_of::<super::UniqueId>(),
            std::mem::size_of::<sys::ncclUniqueId>()
        );
    }

    /// Reproduces the communicator-abort-before-worker-join contract (`HANDOFF.md:238-245`):
    /// aborting through [`super::AbortHandle`] from the shutdown thread while a worker thread is
    /// blocked in a collective unblocks the worker immediately, marks the lifecycle aborted so
    /// subsequent `live_raw` fails cleanly, and guarantees abort/destroy execute at most once.
    #[test]
    fn abort_handle_unblocks_blocked_worker_and_is_idempotent() {
        crate::background::run(crate::Admission::Immediate, |background| {
            use std::sync::atomic::{AtomicUsize, Ordering};
            use std::sync::{Arc, Mutex, mpsc};
            use std::time::Duration;

            use super::{AbortHandle, CommLifecycle, TeardownState};

            let abort_calls = Arc::new(AtomicUsize::new(0));
            let (unblock_tx, unblock_rx) = mpsc::sync_channel::<()>(1);
            let unblock_tx = Mutex::new(Some(unblock_tx));
            let abort_calls_hook = Arc::clone(&abort_calls);

            let lifecycle = Arc::new(CommLifecycle {
                raw: std::sync::atomic::AtomicUsize::new(0x1234),
                teardown: Mutex::new(TeardownState::Live(None)),
                on_abort: Some(Box::new(move || {
                    abort_calls_hook.fetch_add(1, Ordering::AcqRel);
                    if let Some(tx) = crate::lock(&unblock_tx).take() {
                        let _ = tx.send(());
                    }
                    Ok(())
                })),
            });
            let handle = AbortHandle {
                lifecycle: Arc::clone(&lifecycle),
            };

            let (entered_tx, entered_rx) = mpsc::sync_channel::<()>(1);
            let worker_lifecycle = Arc::clone(&lifecycle);
            let worker = std::thread::spawn(move || {
                assert!(worker_lifecycle.live_raw("ncclAllReduce").is_ok());
                entered_tx.send(()).unwrap();
                // Simulate a worker thread blocked inside a collective until `AbortHandle::abort`.
                unblock_rx
                    .recv_timeout(Duration::from_secs(2))
                    .expect("AbortHandle::abort must unblock the worker before join");
                assert!(worker_lifecycle.is_aborted());
                assert!(worker_lifecycle.live_raw("ncclAllReduce").is_err());
            });

            entered_rx.recv().unwrap();
            assert!(!handle.is_closed());
            handle.abort(background).unwrap();
            assert!(handle.is_aborted());
            assert!(handle.is_closed());
            // A second abort is a clean no-op.
            handle.abort(background).unwrap();
            assert_eq!(abort_calls.load(Ordering::Acquire), 1);

            worker.join().unwrap();
        })
    }

    /// Once a communicator has already transitioned to `Destroyed`, calling
    /// [`super::AbortHandle::abort`] is a clean no-op and never invokes `ncclCommAbort`.
    #[test]
    fn abort_handle_after_destroy_is_noop() {
        crate::background::run(crate::Admission::Immediate, |background| {
            use std::sync::atomic::{AtomicUsize, Ordering};
            use std::sync::{Arc, Mutex};

            use super::{AbortHandle, CommLifecycle, TeardownState};

            let abort_calls = Arc::new(AtomicUsize::new(0));
            let abort_calls_hook = Arc::clone(&abort_calls);
            let lifecycle = Arc::new(CommLifecycle {
                raw: std::sync::atomic::AtomicUsize::new(0),
                teardown: Mutex::new(TeardownState::Destroyed),
                on_abort: Some(Box::new(move || {
                    abort_calls_hook.fetch_add(1, Ordering::AcqRel);
                    Ok(())
                })),
            });
            let handle = AbortHandle { lifecycle };
            handle.abort(background).unwrap();
            assert!(!handle.is_aborted());
            assert!(handle.is_closed());
            assert_eq!(abort_calls.load(Ordering::Acquire), 0);
        })
    }

    /// `CommLifecycle::check_status_with` must:
    /// 1. take no lock and skip `check` on `ncclSuccess`;
    /// 2. serialize `ncclGetLastError(raw)` under `teardown` while `Live` so concurrent
    ///    `AbortHandle::abort` cannot free `raw` mid-inspection;
    /// 3. pass a null handle (never dereferencing `raw`) once `Aborted` or `Destroyed`.
    #[test]
    fn check_status_skips_raw_handle_after_abort_and_serializes_with_abort() {
        crate::background::run(crate::Admission::Immediate, |background| {
            use std::sync::atomic::{AtomicBool, Ordering};
            use std::sync::{Arc, Mutex};

            use super::{AbortHandle, CommLifecycle, Handle, TeardownState, sys};

            let raw = 0x1234_usize as Handle;
            let aborted = Arc::new(AtomicBool::new(false));
            let aborted_hook = Arc::clone(&aborted);
            let lifecycle = Arc::new(CommLifecycle {
                raw: std::sync::atomic::AtomicUsize::new(raw as usize),
                teardown: Mutex::new(TeardownState::Live(None)),
                on_abort: Some(Box::new(move || {
                    aborted_hook.store(true, Ordering::Release);
                    Ok(())
                })),
            });

            // 1. Fast path (`ncclSuccess`) does not acquire `teardown` and never invokes `check`.
            {
                let _held = crate::lock(&lifecycle.teardown);
                let called = AtomicBool::new(false);
                lifecycle
                    .check_status_with(sys::ncclSuccess, raw, |_| {
                        called.store(true, Ordering::Release);
                        Ok(())
                    })
                    .expect("ncclSuccess succeeds without locking");
                assert!(!called.load(Ordering::Acquire));
            }

            // 2. While `Live`, error inspection receives `raw` while holding `teardown`, preventing a
            //    concurrent `AbortHandle::abort()` from freeing `raw` until inspection returns.
            let mut observed_live_handle: Option<usize> = None;
            lifecycle
            .check_status_with(sys::ncclSystemError, raw, |handle| {
                observed_live_handle = Some(handle as usize);
                assert!(
                    lifecycle.teardown.try_lock().is_err(),
                    "check_status must hold teardown lock across ncclGetLastError(raw) to prevent \
                     concurrent ncclCommAbort(raw)"
                );
                Ok(())
            })
            .unwrap();
            assert_eq!(observed_live_handle, Some(raw as usize));

            let abort_handle = AbortHandle {
                lifecycle: Arc::clone(&lifecycle),
            };
            abort_handle.abort(background).unwrap();
            assert!(aborted.load(Ordering::Acquire));

            // 3. After `Aborted`, error inspection must receive NULL instead of the freed `raw`.
            let mut observed_after_abort: Option<usize> = None;
            lifecycle
                .check_status_with(sys::ncclSystemError, raw, |handle| {
                    observed_after_abort = Some(handle as usize);
                    Ok(())
                })
                .unwrap();
            assert_eq!(
                observed_after_abort,
                Some(0),
                "check_status must pass null handle after abort instead of dereferencing freed raw"
            );

            // 4. After `Destroyed`, error inspection must likewise receive NULL.
            let destroyed = CommLifecycle {
                raw: std::sync::atomic::AtomicUsize::new(0),
                teardown: Mutex::new(TeardownState::Destroyed),
                on_abort: None,
            };
            let mut observed_after_destroy: Option<usize> = None;
            destroyed
                .check_status_with(sys::ncclSystemError, raw, |handle| {
                    observed_after_destroy = Some(handle as usize);
                    Ok(())
                })
                .unwrap();
            assert_eq!(observed_after_destroy, Some(0));
        })
    }

    /// Regression for the AB-BA deadlock between `MeasuredWindow` (holds `lock_device_window`
    /// while flushing `cuda-reclaim`) and `reclaim::defer(abort_groups)` (runs
    /// `Communicator::abort_deferred` on `cuda-reclaim`): deferred abort must complete cleanly
    /// while another thread holds `lock_device_window` and calls `reclaim::flush`.
    #[test]
    fn deferred_abort_completes_under_held_device_window_without_abba_deadlock() {
        crate::background::run(crate::Admission::Immediate, |background| {
            use std::sync::atomic::{AtomicBool, Ordering};
            use std::sync::{Arc, Mutex};

            use super::{CommLifecycle, Handle, TeardownState};

            let scope = crate::context::TestDeviceScope::new();
            let _entered = scope.enter();
            let device = crate::DeviceId(0);
            let aborted = Arc::new(AtomicBool::new(false));
            let aborted_hook = Arc::clone(&aborted);
            let lifecycle = Arc::new(CommLifecycle {
                raw: std::sync::atomic::AtomicUsize::new(0x5678_usize as Handle as usize),
                teardown: Mutex::new(TeardownState::Live(None)),
                on_abort: Some(Box::new(move || {
                    aborted_hook.store(true, Ordering::Release);
                    Ok(())
                })),
            });

            let lifecycle_for_reclaim = Arc::clone(&lifecycle);
            let _window = crate::private::lock_device_window(background, device);
            crate::reclaim::defer(move |_reclaim| {
                lifecycle_for_reclaim.abort_raw(false)?;
                Ok(())
            });
            crate::reclaim::flush(background).unwrap();
            assert!(aborted.load(Ordering::Acquire));
            assert!(lifecycle.is_aborted());
        })
    }
}
