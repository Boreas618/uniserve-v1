//! Stream-ordered NCCL communicators.

mod fabric;
mod ffi;
mod multicast;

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

/// Host-side byte exchange across every rank of one communicator group.
///
/// Multi-host MNNVL fabric setup uses this to exchange capability metadata, 64-byte
/// `CUmemFabricHandle` descriptors, and all-or-nothing consensus over CPU sockets without
/// launching GPU collectives on devices concurrently serving a co-resident epoch.
pub trait HostExchange {
    /// Gathers `send` (identical byte length on every rank of the communicator group) in
    /// communicator-rank order `0..size`, returning `size * send.len()` bytes.
    fn all_gather(&self, send: &[u8]) -> Result<Vec<u8>>;
}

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

/// RAII guard for a freshly created `ncclComm_t` during [`Communicator::init`] or
/// [`Communicator::split`]. Dropping it without calling [`Self::into_raw`] aborts
/// the handle via `ncclCommAbort` so early error returns never leak communicators.
struct PendingCommunicator {
    api: &'static ffi::Api,
    raw: Handle,
}

impl PendingCommunicator {
    const fn new(api: &'static ffi::Api, raw: Handle) -> Self {
        Self { api, raw }
    }

    fn is_null(&self) -> bool {
        self.raw.is_null()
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
/// communicator's [`Communicator::destroy`] runs:
/// `ncclCommDestroy` waits for the communicator's work and does not return while
/// such a graph still references it. The owner's order is therefore: destroy
/// or rebind a captured graph, drain its stream, then destroy the
/// communicator.
///
/// Release is explicit because it is collective: [`Communicator::destroy`]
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
    /// The communicator takes NCCL's default configuration, which `NCCL_*`
    /// environment variables tune, except its graph usage mode
    /// ([`GRAPH_USAGE_ONE_GRAPH`]). When `size >= 2` and every participating
    /// device supports NVSwitch multicast with MNNVL fabric handles
    /// (`CU_MEM_HANDLE_TYPE_FABRIC`), also establishes a cross-process/multi-host
    /// [`SymmetricHeap`]; otherwise falls back transparently to standard NCCL.
    pub fn init(device: DeviceId, size: i32, rank: i32, id: &UniqueId) -> Result<Self> {
        let mut comm = Self::init_nccl(device, size, rank, id)?;
        if size >= 2 {
            let began = std::time::Instant::now();
            comm.symmetric = fabric::rendezvous_fabric_over_nccl(&comm, device, size, rank, id);
            comm.init_timing.multicast_ms = began.elapsed().as_millis() as u64;
        }
        Ok(comm)
    }

    /// Joins communicator `id` as `rank` of `size` on `device`, conducting multi-host MNNVL
    /// fabric multicast setup over `exchange` (CPU sockets) instead of GPU NCCL collectives.
    ///
    /// Avoiding GPU collective launches during fabric setup eliminates cross-node AB-BA deadlocks
    /// when a co-resident epoch is simultaneously running multi-node collectives on the same GPUs.
    pub fn init_with_exchange(
        device: DeviceId,
        size: i32,
        rank: i32,
        exchange: &dyn HostExchange,
        id: &UniqueId,
    ) -> Result<Self> {
        let mut comm = Self::init_nccl(device, size, rank, id)?;
        if size >= 2 {
            let began = std::time::Instant::now();
            comm.symmetric =
                fabric::rendezvous_fabric_with_exchange(device, size, rank, exchange, id);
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

    /// Splits a subgroup out of this communicator (`ncclCommSplit`), which is
    /// how a world communicator becomes the TP, DP and expert groups the
    /// deployment's blocks run on.
    ///
    /// `ranks` are the parent ranks of the subgroup this rank belongs to, in
    /// the order their new ranks take; `rank` is this communicator's rank in
    /// the parent. The colour is derived from the subgroup itself — its
    /// smallest parent rank — so one call serves every subgroup of a world:
    /// every member passes the same list, and disjoint subgroups get distinct
    /// colours. A rank that is not in `ranks` still calls this, because the
    /// split is collective over the parent; it passes `NCCL_SPLIT_NOCOLOR` and
    /// returns `None`, since NCCL hands it no communicator.
    ///
    /// The child is destroyed before its parent: a parent cannot retire while
    /// a child still communicates. `ranks` must be non-empty and must contain
    /// no duplicate.
    pub fn split(&self, ranks: &[i32], rank: i32) -> Result<Option<Self>> {
        let position = ranks.iter().position(|parent| *parent == rank);
        let (color, key) = match position {
            Some(position) => {
                let smallest = ranks
                    .iter()
                    .copied()
                    .min()
                    .ok_or_else(|| Error::invalid("a split needs the ranks of its subgroup"))?;
                (smallest, position as i32)
            }
            None => (sys::NCCL_SPLIT_NOCOLOR, 0),
        };
        let api = api()?;
        let _guard = self.context.enter()?;
        let mut raw = std::ptr::null_mut();
        // SAFETY: the parent is live; NCCL writes the child handle (NULL when
        // this rank does not join) and reads no config because none is given.
        let status =
            unsafe { (api.comm_split)(self.raw, color, key, &mut raw, std::ptr::null_mut()) };
        let pending = PendingCommunicator::new(api, raw);
        api.check_comm(status, "ncclCommSplit", self.raw)?;
        if pending.is_null() {
            return Ok(None);
        }
        let rank = position.ok_or_else(|| {
            Error::invalid("NCCL returned a communicator to a rank that did not join")
        })?;
        let rank =
            i32::try_from(rank).map_err(|_| Error::invalid("split subgroup rank exceeds i32"))?;
        let size = i32::try_from(ranks.len())
            .map_err(|_| Error::invalid("split subgroup size exceeds i32"))?;
        Ok(Some(Self {
            raw: pending.into_raw(),
            context: self.context.clone(),
            rank,
            size,
            symmetric: None,
            init_timing: InitTiming::default(),
        }))
    }

    /// Destroys the communicator. Collective: every rank calls it after all work
    /// using the communicator, including graphs that captured it, has retired.
    ///
    /// Every precondition (symmetric buffer leases idle, NCCL API loaded, device
    /// context current) is checked before `ncclCommDestroy` runs. A refused
    /// precondition returns its error and drops the communicator without
    /// destroying it, which leaks its `ncclComm_t` as any undestroyed
    /// communicator does. If a symmetric buffer lease is still held, the call
    /// returns [`Error::Leased`] and every leased symmetric buffer stays mapped
    /// via its backing-coupled [`crate::Lender`] until the final lease drops.
    pub fn destroy(self) -> Result<()> {
        if let Some(symmetric) = &self.symmetric {
            symmetric.require_idle()?;
        }
        let api = api()?;
        let _guard = self.context.enter()?;

        // SAFETY: all preconditions hold; the communicator is owned and destroyed once.
        api.check_comm(
            unsafe { (api.comm_destroy)(self.raw) },
            "ncclCommDestroy",
            self.raw,
        )
    }

    /// Aborts the communicator locally without waiting on peers (used when another rank hit OOM
    /// during collective initialization and all ranks retry with a fresh [`UniqueId`]).
    pub fn abort(mut self) -> Result<()> {
        // Release private VMM symmetric buffers before entering the measurement window so their
        // deferred teardown is flushed into the baseline before `ncclCommAbort`.
        drop(self.symmetric.take());
        let api = api()?;
        let device = self.device();
        let prior = crate::private::process_bytes(device);
        let window = crate::private::MeasuredWindow::enter(
            device,
            crate::private::StorageTag::Process,
            prior,
        )?;
        let _guard = self.context.enter()?;
        // SAFETY: `self` is consumed and never used again.
        let status = unsafe { (api.comm_abort)(self.raw) };
        let res = api.check_comm(status, "ncclCommAbort", self.raw);
        let _ = window.settle_observed();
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
/// The group is ended even if `submit` fails; its error is reported first.
pub fn group<R>(submit: impl FnOnce() -> Result<R>) -> Result<R> {
    let api = api()?;
    // SAFETY: group calls take no arguments and nest per thread.
    api.check(unsafe { (api.group_start)() }, "ncclGroupStart")?;
    let result = submit();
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
