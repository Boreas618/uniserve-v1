//! Stream-ordered NCCL communicators.

mod fabric;
mod ffi;
mod multicast;
mod rendezvous;

pub use multicast::{Fill, Reservation, SymmetricHeap, SymmetricWindow};

use std::ffi::c_void;

use ffi::{Handle, api};

use crate::sys::nccl as sys;
use crate::{DeviceId, Error, Lease, PrimaryContext, Result, Stream};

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
/// calling `ncclCommDestroy`, and [`Communicator::abort`] tears
/// the communicator down locally after a failure. Dropping a communicator that
/// was neither destroyed nor aborted leaks its `ncclComm_t` deliberately: an
/// implicit destroy could wait forever for peers that never arrive, and an abort
/// could free resources that captured graphs still use. Any symmetric multicast
/// buffers whose leases remain live stay mapped until their last lease drops.
pub struct Communicator {
    raw: Handle,
    context: PrimaryContext,
    rank: i32,
    size: i32,
    symmetric: Option<SymmetricHeap>,
    init_timing: InitTiming,
}

// SAFETY: a communicator may be used from any one thread at a time; NCCL
// forbids concurrent calls on one communicator. It is therefore Send and not
// Sync: a `&Communicator` cannot cross to another thread, and the collectives
// take `&self` because the ownership rules already keep two threads from
// reaching one communicator at once, allowing a forward context to hold
// `Option<&Communicator>` and issue collectives on its device thread.
unsafe impl Send for Communicator {}

impl Communicator {
    fn init_nccl(device: DeviceId, size: i32, rank: i32, id: &UniqueId) -> Result<Self> {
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
        let mut raw = std::ptr::null_mut();
        let mut config = sys::ncclConfig_t::initializer();
        config.graphUsageMode = GRAPH_USAGE_ONE_GRAPH;
        // SAFETY: NCCL reads the config, which outlives the call, and writes one handle.
        let status =
            unsafe { (api.comm_init_rank_config)(&mut raw, size, id.raw(), rank, &mut config) };
        let nccl_init_ms = nccl_began.elapsed().as_millis() as u64;
        let pending = PendingCommunicator::new(api, raw);
        api.check_comm(status, "ncclCommInitRankConfig", pending.raw)?;
        // Settle the exact post-init driver-attributed total inside a brief single-GPU window
        // after the multi-rank NCCL collective barrier completes. Holding `MeasuredWindow`
        // across `ncclCommInitRankConfig` can deadlock co-resident slots executing an on-demand
        // cold-bucket graph instantiation (`MeasuredWindow`) on one rank while sibling ranks wait
        // in an active TP collective on the same GPUs.
        let prior_process = crate::private::process_bytes(device);
        let window = crate::private::MeasuredWindow::enter(
            device,
            crate::private::StorageTag::Process,
            prior_process,
        )?;
        let _ = window.settle_observed()?;
        Ok(Self {
            raw: pending.into_raw(),
            context,
            rank,
            size,
            symmetric: None,
            init_timing: InitTiming {
                primary_ctx_ms,
                nccl_init_ms,
                multicast_ms: 0,
            },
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
        device: DeviceId,
        size: i32,
        rank: i32,
        fabric_arena_bytes: Option<usize>,
        id: &UniqueId,
    ) -> Result<Self> {
        let mut comm = Self::init_nccl(device, size, rank, id)?;
        if size >= 2
            && let Some(arena_bytes) = fabric_arena_bytes.filter(|&b| b > 0)
        {
            let began = std::time::Instant::now();
            comm.symmetric =
                fabric::rendezvous_fabric_over_nccl(&comm, device, size, rank, arena_bytes, id);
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
        device: DeviceId,
        size: i32,
        rank: i32,
        exchange: &dyn Fn(&[u8]) -> Result<Vec<u8>>,
        fabric_arena_bytes: Option<usize>,
        id: &UniqueId,
    ) -> Result<Self> {
        let mut comm = Self::init_nccl(device, size, rank, id)?;
        if size >= 2 && fabric_arena_bytes != Some(0) {
            let began = std::time::Instant::now();
            comm.symmetric = fabric::rendezvous_fabric_with_exchange(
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
    pub fn init_local(device: DeviceId, size: i32, rank: i32, id: &UniqueId) -> Result<Self> {
        let mut comm = Self::init_nccl(device, size, rank, id)?;
        if size >= 2 {
            let began = std::time::Instant::now();
            comm.symmetric = multicast::rendezvous(device, size, rank, id);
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
        // NCCL launches on `stream`, which the driver accepts only with the
        // stream's context current on the calling thread; entering it here is
        // what lets any thread issue a collective.
        let _guard = self.context.enter()?;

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
                self.raw,
                stream.handle(),
            )
        };
        api.check_comm(status, "ncclAllReduce", self.raw)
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
        // NCCL launches on `stream`, which the driver accepts only with the
        // stream's context current on the calling thread; entering it here is
        // what lets any thread issue a collective.
        let _guard = self.context.enter()?;

        let api = api()?;
        // SAFETY: as in `all_reduce`, with `size * count` elements in `recv`.
        let status = unsafe {
            (api.all_gather)(
                pointer(send),
                pointer(recv),
                count,
                dtype.code(),
                self.raw,
                stream.handle(),
            )
        };
        api.check_comm(status, "ncclAllGather", self.raw)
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
        // NCCL launches on `stream`, which the driver accepts only with the
        // stream's context current on the calling thread; entering it here is
        // what lets any thread issue a collective.
        let _guard = self.context.enter()?;

        let api = api()?;
        // SAFETY: as in `all_reduce`, with `size * count` elements in both.
        let status = unsafe {
            (api.all_to_all)(
                pointer(send),
                pointer(recv),
                count,
                dtype.code(),
                self.raw,
                stream.handle(),
            )
        };
        api.check_comm(status, "ncclAlltoAll", self.raw)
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
        // NCCL launches on `stream`, which the driver accepts only with the
        // stream's context current on the calling thread; entering it here is
        // what lets any thread issue a collective.
        let _guard = self.context.enter()?;

        let api = api()?;
        // SAFETY: as in `all_reduce`, with `count` elements in both ranges.
        let status = unsafe {
            (api.broadcast)(
                pointer(send),
                pointer(recv),
                count,
                dtype.code(),
                root,
                self.raw,
                stream.handle(),
            )
        };
        api.check_comm(status, "ncclBroadcast", self.raw)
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
        // NCCL launches on `stream`, which the driver accepts only with the
        // stream's context current on the calling thread; entering it here is
        // what lets any thread issue a collective.
        let _guard = self.context.enter()?;

        let api = api()?;
        // SAFETY: as in `all_reduce`, with `count` elements in `data`.
        let status = unsafe {
            (api.send)(
                pointer(data),
                count,
                dtype.code(),
                peer,
                self.raw,
                stream.handle(),
            )
        };
        api.check_comm(status, "ncclSend", self.raw)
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
        // NCCL launches on `stream`, which the driver accepts only with the
        // stream's context current on the calling thread; entering it here is
        // what lets any thread issue a collective.
        let _guard = self.context.enter()?;

        let api = api()?;
        // SAFETY: as in `all_reduce`, with `count` elements in `data`.
        let status = unsafe {
            (api.recv)(
                pointer(data),
                count,
                dtype.code(),
                peer,
                self.raw,
                stream.handle(),
            )
        };
        api.check_comm(status, "ncclRecv", self.raw)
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
    pub fn try_destroy(&mut self) -> Result<()> {
        if self.raw.is_null() {
            return Ok(());
        }
        if let Some(symmetric) = &self.symmetric {
            symmetric.require_idle()?;
        }
        let api = api()?;
        let device = self.device();
        let _guard = self.context.enter()?;

        drop(self.symmetric.take());
        let raw = std::mem::replace(&mut self.raw, std::ptr::null_mut());
        // SAFETY: all preconditions hold; the communicator is owned and destroyed once.
        let res = api.check_comm(unsafe { (api.comm_destroy)(raw) }, "ncclCommDestroy", raw);

        // Settle driver-attributed process memory after the collective barrier completes so
        // holding `MeasuredWindow` cannot deadlock co-resident slots.
        let prior_process = crate::private::process_bytes(device);
        if let Ok(window) = crate::private::MeasuredWindow::enter(
            device,
            crate::private::StorageTag::Process,
            prior_process,
        ) {
            let _ = window.settle_observed();
        }
        res
    }

    /// Aborts the communicator locally without waiting on peers (used when another rank hit OOM
    /// during collective initialization or startup failed/cancelled before workers started).
    ///
    /// Always runs `ncclCommAbort` even when no accounting window can be opened so failed startup
    /// paths never leak ~1.45 GiB NCCL communicator allocations in a resident host process.
    pub fn abort(mut self) -> Result<()> {
        if self.raw.is_null() {
            return Ok(());
        }
        // Release private VMM symmetric buffers and flush their deferred teardown into the
        // baseline before entering the measurement window and aborting the communicator.
        drop(self.symmetric.take());
        let _ = crate::reclaim::flush();
        let api = api()?;
        let device = self.device();
        let prior = crate::private::process_bytes(device);
        let window = crate::private::MeasuredWindow::enter(
            device,
            crate::private::StorageTag::Process,
            prior,
        )
        .ok();
        let _guard = self.context.enter()?;
        let raw = std::mem::replace(&mut self.raw, std::ptr::null_mut());
        // SAFETY: `raw` is consumed and never used again.
        let status = unsafe { (api.comm_abort)(raw) };
        let res = api.check_comm(status, "ncclCommAbort", raw);
        if let Some(window) = window {
            let _ = window.settle_observed();
        }
        res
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
}
