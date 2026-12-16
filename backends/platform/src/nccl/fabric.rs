//! Cross-process and multi-host NVSwitch multicast symmetric buffers (`CU_MEM_HANDLE_TYPE_FABRIC`).
//!
//! When a communicator spans processes or hosts joined by an MNNVL fabric domain (with IMEX
//! active), [`rendezvous_fabric`] establishes one shared multicast
//! fabric arena during [`super::Communicator::init_with_exchange`] (over a CPU/TCP all-gather
//! callback, launching zero GPU collectives on co-resident serving devices) or standalone
//! [`super::Communicator::init`]:
//!
//! 1. All ranks exchange local capability, granularity, and a per-process identity tag (`all_gather`)
//!    to agree all-or-nothing on fabric multicast and group local GPUs sharing a process.
//! 2. Rank 0 creates one `CU_MEM_HANDLE_TYPE_FABRIC` multicast object (`ARENA_BYTES`, rounded up
//!    to `N` whole granules), exports its 64-byte fabric handle, and broadcasts it. Each process
//!    imports the multicast handle once and adds every local device (`cuMulticastAddDevice`),
//!    followed by a global barrier so all devices join before any rank binds physical memory.
//! 3. Each rank allocates `N` independent granule-sized (`gran`, queried from the device's VMM
//!    allocation granularity) `CU_MEM_HANDLE_TYPE_FABRIC` physical handles, binds granule `g` at
//!    offset `g * gran` onto
//!    the multicast object (`cuMulticastBindMem`), maps its full multicast view, zeroes all `N`
//!    granules, exports their 64-byte fabric handles, and exchanges all ranks' fabric handles via
//!    `all_gather`.
//! 4. Each process builds one shared [`FabricTeam`] holding local ranks' physical handles and
//!    remote ranks' fabric descriptors (imported lazily on first carve), confirms readiness with
//!    a final global barrier, and returns a [`SymmetricHeap`].
//!
//! Later [`SymmetricHeap::reserve`] calls carve `k` contiguous granules deterministically from the
//! pre-backed arena and map each rank's `k` granule handles with `offset = 0, size = gran` into a
//! contiguous `peers` range of stride `k * gran` — zero cross-host IPC during `meta` profiling,
//! warmup, or hot generation updates — while preserving the full [`SymmetricWindow`] contract
//! (`unicast`, `multicast`, contiguous `peers`, and per-rank `local`).

use std::collections::BTreeMap;
use std::collections::hash_map::RandomState;
use std::hash::{BuildHasher, Hasher};
use std::sync::{Arc, LazyLock, Mutex, OnceLock, Weak};

use super::multicast::{
    Fill, NOMINAL_BYTES, Reservation, SymmetricHeap, SymmetricWindow, fill_device_memory, lcm,
    map_and_grant_at,
};
use super::rendezvous::{DEFAULT_RENDEZVOUS_TIMEOUT, LocalRendezvous};
use super::{Communicator, DataType, ReduceOp, UniqueId};
use crate::Background;
use crate::driver::{
    CU_MULTICAST_GRANULARITY_MINIMUM, CuMulticastObjectProp, Driver, driver, in_context,
};
use crate::memory::copy::{copy_from_host, copy_to_host, fill_u8, memset_d8};
use crate::memory::private::{self, NvmlPresence, PrivateAllocation, PrivateReservation};
use crate::memory::vmm::{OwnedAllocationHandle, ReservedAddress};
use crate::regions::RegionAccess;
use crate::sys::cuda as sys;
use crate::{
    DeviceAttribute, DeviceId, DevicePtr, DeviceRange, Error, Lease, Lender, Point, PrimaryContext,
    Result, Stream, lock, reclaim,
};

/// Byte length of a CUDA `CUmemFabricHandle`.
const FABRIC_HANDLE_BYTES: usize = 64;

/// Per-process 64-bit random identity used to group ranks residing in the same OS process across
/// multi-GPU-per-host topologies without assuming a fixed GPU count per host.
fn process_tag() -> u64 {
    static TAG: OnceLock<u64> = OnceLock::new();
    *TAG.get_or_init(|| {
        let mut h = RandomState::new().build_hasher();
        h.write_u32(std::process::id());
        let tag = h.finish();
        if tag == 0 { 1 } else { tag }
    })
}

/// Export a 64-byte `CUmemFabricHandle` for `handle` (either a multicast object or a physical
/// allocation created with `CU_MEM_HANDLE_TYPE_FABRIC`).
fn export_fabric(
    background: &Background,
    driver: &Driver,
    handle: u64,
) -> Result<[u8; FABRIC_HANDLE_BYTES]> {
    let mut bytes = [0_u8; FABRIC_HANDLE_BYTES];
    let _op = crate::driver_gate::enter_driver_op(background, "cuMemExportToShareableHandle");
    driver.check(
        // SAFETY: `CU_MEM_HANDLE_TYPE_FABRIC` writes a 64-byte `CUmemFabricHandle` into `bytes`.
        unsafe {
            driver.mem_export_to_shareable_handle(
                bytes.as_mut_ptr().cast(),
                handle,
                sys::CU_MEM_HANDLE_TYPE_FABRIC,
                0,
            )
        },
        "cuMemExportToShareableHandle",
    )?;
    Ok(bytes)
}

/// Import a 64-byte `CUmemFabricHandle` into an owned allocation handle.
fn import_fabric(
    background: &Background,
    driver: &Driver,
    bytes: &[u8; FABRIC_HANDLE_BYTES],
) -> Result<OwnedAllocationHandle> {
    let mut raw = 0_u64;
    let _gate = crate::driver_gate::enter_driver_op(background, "cuMemImportFromShareableHandle");
    driver.check(
        // SAFETY: `bytes` holds a valid 64-byte `CUmemFabricHandle` live for the call.
        unsafe {
            driver.mem_import_from_shareable_handle(
                &mut raw,
                bytes.as_ptr().cast_mut().cast(),
                sys::CU_MEM_HANDLE_TYPE_FABRIC,
            )
        },
        "cuMemImportFromShareableHandle",
    )?;
    // SAFETY: `cuMemImportFromShareableHandle` returned a fresh handle reference owned here.
    Ok(unsafe { OwnedAllocationHandle::from_raw(raw) })
}

/// Exact per-granule `(mc_offset, size)` sequence matching Phase 3a's per-granule
/// `cuMulticastBindMem(mc_handle, g * gran, phys, 0, gran, 0)` calls.
///
/// CUDA's `cuMulticastUnbind` contract requires `mcOffset` and `size` to match each original bind
/// call 1:1 (combining multiple granules into one unbind is undefined behavior /
/// `CUDA_ERROR_INVALID_VALUE`).
fn multicast_unbind_ranges(bound_granules: usize, gran: usize) -> Vec<(usize, usize)> {
    if bound_granules == 0 || gran == 0 {
        return Vec::new();
    }
    (0..bound_granules).map(|g| (g * gran, gran)).collect()
}

/// Exact per-granule `(addr, gran)` sequence matching per-granule `cuMemMap(addr, gran, ...)`
/// calls (`carved.team` and `init_uc`), so each `cuMemUnmap` acquires and releases `driver_gate`
/// per single hardware granule rather than stalling foreground `collective_submit` behind a
/// multi-hundred-MiB cross-GPU shootdown.
fn unmap_granule_ranges(base: u64, granule_count: usize, gran: usize) -> Vec<(u64, usize)> {
    if granule_count == 0 || gran == 0 {
        return Vec::new();
    }
    (0..granule_count)
        .map(|g| (base + (g * gran) as u64, gran))
        .collect()
}

/// Control-plane transport used by [`rendezvous_fabric`] to exchange small metadata, 64-byte
/// `CUmemFabricHandle` descriptors, and all-or-nothing consensus flags across ranks.
///
/// Engine callers supply [`Self::Host`], which runs purely over CPU/TCP sockets with zero GPU
/// collective launches on co-resident serving devices. Standalone [`Communicator::init`] callers
/// without a host socket mesh fall back to [`Self::Nccl`].
enum FabricTransport<'a> {
    Host {
        exchange: &'a dyn Fn(&[u8]) -> Result<Vec<u8>>,
        size: usize,
    },
    Nccl {
        comm: &'a Communicator,
        stream: Stream,
    },
}

impl FabricTransport<'_> {
    fn all_gather(&self, background: &Background, send: &[u8], recv: &mut [u8]) -> Result<()> {
        match self {
            Self::Host { exchange, size } => {
                let expected = send
                    .len()
                    .checked_mul(*size)
                    .ok_or_else(|| Error::invalid("fabric host all_gather byte length overflow"))?;
                if recv.len() != expected {
                    return Err(Error::invalid(format!(
                        "fabric host all_gather buffer length {} != expected {expected}",
                        recv.len()
                    )));
                }
                let gathered = exchange(send)?;
                if gathered.len() != expected {
                    return Err(Error::invalid(format!(
                        "fabric host all_gather returned {} bytes, expected {expected}",
                        gathered.len()
                    )));
                }
                recv.copy_from_slice(&gathered);
                Ok(())
            }
            Self::Nccl { comm, stream } => {
                let device = comm.device();
                let d_send = private::allocate(background, device, send.len())?;
                let d_recv = private::allocate(background, device, recv.len())?;
                let send_lease = d_send.lease();
                let recv_lease = d_recv.lease();
                let issued = copy_from_host(background, &send_lease, send, stream)?;
                comm.all_gather(
                    stream,
                    &send_lease,
                    &recv_lease,
                    send.len(),
                    DataType::Uint8,
                )?;
                copy_to_host(background, recv, &recv_lease, stream)?;
                drop(issued);
                Ok(())
            }
        }
    }

    fn broadcast(&self, background: &Background, buf: &mut [u8], root: usize) -> Result<()> {
        match self {
            Self::Host { exchange, size } => {
                if root >= *size {
                    return Err(Error::invalid(format!(
                        "fabric host broadcast root {root} outside group of {size}"
                    )));
                }
                let expected = buf
                    .len()
                    .checked_mul(*size)
                    .ok_or_else(|| Error::invalid("fabric host broadcast byte length overflow"))?;
                let gathered = exchange(buf)?;
                if gathered.len() != expected {
                    return Err(Error::invalid(format!(
                        "fabric host broadcast returned {} bytes, expected {expected}",
                        gathered.len()
                    )));
                }
                let offset = root * buf.len();
                buf.copy_from_slice(&gathered[offset..offset + buf.len()]);
                Ok(())
            }
            Self::Nccl { comm, stream } => {
                let root_i32 = i32::try_from(root)
                    .map_err(|_| Error::invalid("fabric broadcast root overflows i32"))?;
                let device = comm.device();
                let d_buf = private::allocate(background, device, buf.len())?;
                let lease = d_buf.lease();
                let issued = copy_from_host(background, &lease, buf, stream)?;
                comm.broadcast(stream, &lease, &lease, buf.len(), DataType::Uint8, root_i32)?;
                copy_to_host(background, buf, &lease, stream)?;
                drop(issued);
                Ok(())
            }
        }
    }

    fn all_reduce_min_u64(&self, background: &Background, value: u64) -> Result<u64> {
        match self {
            Self::Host { exchange, size } => {
                let expected = size_of::<u64>() * *size;
                let gathered = exchange(&value.to_le_bytes())?;
                if gathered.len() != expected {
                    return Err(Error::invalid(format!(
                        "fabric host all_reduce_min returned {} bytes, expected {expected}",
                        gathered.len()
                    )));
                }
                let (chunks, remainder) = gathered.as_chunks::<{ size_of::<u64>() }>();
                if !remainder.is_empty() {
                    return Err(Error::invalid(
                        "unaligned fabric host all_reduce_min buffer",
                    ));
                }
                let mut minimum = u64::MAX;
                for &chunk in chunks {
                    minimum = minimum.min(u64::from_le_bytes(chunk));
                }
                Ok(minimum)
            }
            Self::Nccl { comm, stream } => {
                let device = comm.device();
                let d_buf = private::allocate(background, device, size_of::<u64>())?;
                let lease = d_buf.lease();
                let issued = copy_from_host(background, &lease, &value.to_ne_bytes(), stream)?;
                comm.all_reduce(stream, &lease, &lease, 1, DataType::Uint64, ReduceOp::Min)?;
                let mut out = [0_u8; size_of::<u64>()];
                copy_to_host(background, &mut out, &lease, stream)?;
                drop(issued);
                Ok(u64::from_ne_bytes(out))
            }
        }
    }

    fn all_reduce_max_u64(&self, background: &Background, value: u64) -> Result<u64> {
        match self {
            Self::Host { exchange, size } => {
                let expected = size_of::<u64>() * *size;
                let gathered = exchange(&value.to_le_bytes())?;
                if gathered.len() != expected {
                    return Err(Error::invalid(format!(
                        "fabric host all_reduce_max returned {} bytes, expected {expected}",
                        gathered.len()
                    )));
                }
                let (chunks, remainder) = gathered.as_chunks::<{ size_of::<u64>() }>();
                if !remainder.is_empty() {
                    return Err(Error::invalid(
                        "unaligned fabric host all_reduce_max buffer",
                    ));
                }
                let mut maximum = 0_u64;
                for &chunk in chunks {
                    maximum = maximum.max(u64::from_le_bytes(chunk));
                }
                Ok(maximum)
            }
            Self::Nccl { comm, stream } => {
                let device = comm.device();
                let d_buf = private::allocate(background, device, size_of::<u64>())?;
                let lease = d_buf.lease();
                let issued = copy_from_host(background, &lease, &value.to_ne_bytes(), stream)?;
                comm.all_reduce(stream, &lease, &lease, 1, DataType::Uint64, ReduceOp::Max)?;
                let mut out = [0_u8; size_of::<u64>()];
                copy_to_host(background, &mut out, &lease, stream)?;
                drop(issued);
                Ok(u64::from_ne_bytes(out))
            }
        }
    }
}

/// Exchanges each rank's local setup readiness across `transport` before entering a subsequent
/// collective or local rendezvous so a single-rank local error aborts every rank together instead
/// of stranding sibling ranks inside a broadcast, all-gather, or barrier.
fn agree_local_setup<T>(
    background: &Background,
    transport: &FabricTransport<'_>,
    local: Result<T>,
    what: &str,
) -> Result<T> {
    let all_ok = transport.all_reduce_min_u64(background, u64::from(local.is_ok()))?;
    if all_ok == 0 {
        return match local {
            Err(err) => Err(err),
            Ok(_) => Err(Error::invalid(format!(
                "{what} failed on at least one peer rank"
            ))),
        };
    }
    local
}

/// Resolves Phase 3b's gathered `(ok, [fabric; num_granules])` records against this rank's own
/// Phase 3a result, always preserving this rank's exact local error (such as [`Error::Quota`] or
/// [`Error::Driver`]) instead of masking it behind an opaque peer failure while still aborting
/// every healthy peer when any rank reported `ok == 0`.
fn resolve_phase3_exchange<B>(
    local: Result<(B, Vec<[u8; FABRIC_HANDLE_BYTES]>)>,
    recv: &[u8],
    ranks: usize,
    num_granules: usize,
) -> Result<(B, Vec<Vec<[u8; FABRIC_HANDLE_BYTES]>>)> {
    let per_rank_bytes = 8 + num_granules * FABRIC_HANDLE_BYTES;
    if recv.len() < ranks * per_rank_bytes {
        return match local {
            Err(local_err) => Err(local_err),
            Ok(_) => Err(Error::invalid("truncated fabric handle exchange buffer")),
        };
    }

    let mut first_failed_rank: Option<usize> = None;
    let mut all_phys_fabrics = Vec::with_capacity(ranks);
    for r in 0..ranks {
        let base = r * per_rank_bytes;
        let ok_bytes: [u8; 8] = recv[base..base + 8]
            .try_into()
            .map_err(|_| Error::invalid("truncated fabric handle exchange status"))?;
        if u64::from_le_bytes(ok_bytes) == 0 {
            first_failed_rank.get_or_insert(r);
            continue;
        }
        if first_failed_rank.is_some() {
            continue;
        }
        let mut rank_fabs = Vec::with_capacity(num_granules);
        for g in 0..num_granules {
            let src = base + 8 + g * FABRIC_HANDLE_BYTES;
            let fab: [u8; FABRIC_HANDLE_BYTES] = recv[src..src + FABRIC_HANDLE_BYTES]
                .try_into()
                .map_err(|_| Error::invalid("truncated peer fabric handle"))?;
            rank_fabs.push(fab);
        }
        all_phys_fabrics.push(rank_fabs);
    }

    match (local, first_failed_rank) {
        (Err(local_err), _) => Err(local_err),
        (Ok(_), Some(r)) => Err(Error::invalid(format!(
            "rank {r} failed to bind local fabric granules during materialization"
        ))),
        (Ok((bound, _)), None) => Ok((bound, all_phys_fabrics)),
    }
}

/// One local rank's device state inside a [`FabricTeam`].
struct LocalSlice {
    rank: usize,
    device: DeviceId,
    context: PrimaryContext,
    dev_handle: i32,
    /// Multicast mapping covering the full `arena_bytes` on this rank's device.
    mc_base: u64,
    /// Ledger reservation covering this local rank's `arena_bytes` fabric granules; dropped on
    /// the reclaimer thread after `cuMemRelease` completes.
    _reservation: Option<PrivateReservation>,
}

/// One carved symmetric buffer inside [`FabricTeam`]: contiguous `peers` virtual mapping of
/// granules `[first_granule .. first_granule + granules)` across all `ranks`, plus per-local-rank
/// zeroed private memory.
struct CarvedBuffer {
    reservation: Reservation,
    first_granule: usize,
    granules: usize,
    bytes: usize,
    /// Reserved virtual team range (`ranks * bytes`), mapped one granule per `cuMemMap`.
    team: u64,
    /// Zeroed private memory for each local rank (indexed by `local_idx`), `None` if `local_bytes == 0`.
    locals: Vec<Option<PrivateAllocation>>,
    /// Per local rank, weak lease marker tracking whether any live window references this buffer.
    marks: Vec<Weak<()>>,
    /// Team clock when carved and when last reserved (for superseded retirement).
    made: u64,
    used: u64,
}

impl CarvedBuffer {
    fn idle(&self) -> bool {
        self.marks.iter().all(|mark| mark.strong_count() == 0)
    }
}

/// Inserts `[first, first + count)` into sorted non-overlapping `free_ranges`, coalescing any
/// immediately adjacent spans.
fn free_granule_range(free_ranges: &mut Vec<(usize, usize)>, first: usize, count: usize) {
    if count == 0 {
        return;
    }
    let pos = free_ranges.partition_point(|&(start, _)| start < first);
    free_ranges.insert(pos, (first, count));
    // Merge with next if contiguous.
    if pos + 1 < free_ranges.len()
        && free_ranges[pos].0 + free_ranges[pos].1 == free_ranges[pos + 1].0
    {
        free_ranges[pos].1 += free_ranges[pos + 1].1;
        free_ranges.remove(pos + 1);
    }
    // Merge with previous if contiguous.
    if pos > 0 && free_ranges[pos - 1].0 + free_ranges[pos - 1].1 == free_ranges[pos].0 {
        free_ranges[pos - 1].1 += free_ranges[pos].1;
        free_ranges.remove(pos);
    }
}

/// Deterministic lowest-offset first-fit allocation of `count` contiguous granules from
/// `free_ranges`.
fn alloc_granule_range(free_ranges: &mut Vec<(usize, usize)>, count: usize) -> Option<usize> {
    let idx = free_ranges.iter().position(|&(_, len)| len >= count)?;
    let (start, len) = free_ranges[idx];
    if len == count {
        free_ranges.remove(idx);
    } else {
        free_ranges[idx] = (start + count, len - count);
    }
    Some(start)
}

/// Queues teardown of retired `CarvedBuffer` team VAs (without releasing the arena's persistent
/// physical granule handles), unmapping 1:1 per hardware granule under `driver_gate`.
fn defer_retired_carved(
    first_ctx: Option<PrimaryContext>,
    ranks: usize,
    gran: usize,
    retired: Vec<CarvedBuffer>,
) {
    if retired.is_empty() || reclaim::discarding() {
        return;
    }
    // `retire_superseded` only retires idle buffers (`marks` all drained), so every lease over
    // `carved.team` and its `unicast` sub-slices has already returned before deferred VA unmap.
    for carved in &retired {
        if carved.team != 0 {
            let range = crate::trace::Range::Address(carved.team);
            crate::trace::release(range);
            crate::trace::unmap(range);
        }
    }
    reclaim::defer(move |background| {
        if reclaim::discarding() {
            return Ok(());
        }
        let driver = driver()?;
        let mut result = Ok(());
        for carved in retired {
            if reclaim::discarding() {
                return result;
            }
            let total_bytes = ranks * carved.bytes;
            let total_granules = ranks * carved.granules;
            let step = |driver: &'static Driver| {
                let mut local = Ok(());
                for (addr, bytes) in unmap_granule_ranges(carved.team, total_granules, gran) {
                    if reclaim::discarding() {
                        return local;
                    }
                    let op = crate::driver_gate::enter_driver_op(background, "cuMemUnmap");
                    // SAFETY: each `[addr, addr + bytes)` matches a single `cuMemMap(addr, gran)`
                    // issued by `carve_unlocked`.
                    local = local.and(
                        driver.check(unsafe { driver.mem_unmap(&op, addr, bytes) }, "cuMemUnmap"),
                    );
                }
                if !reclaim::discarding() {
                    let op = crate::driver_gate::enter_driver_op(background, "cuMemAddressFree");
                    // SAFETY: all granule slices of `carved.team` were unmapped above.
                    local = local.and(driver.check(
                        unsafe { driver.mem_address_free(&op, carved.team, total_bytes) },
                        "cuMemAddressFree",
                    ));
                }
                local
            };
            result = result.and(match first_ctx.as_ref() {
                Some(ctx) => in_context(ctx.raw(), step),
                None => step(driver),
            });
            drop(carved.locals);
        }
        result
    });
}

struct FabricState {
    next_granule: usize,
    /// Sorted, coalesced retired granule spans `(first_granule, count)` available for deterministic
    /// lowest-offset reuse when superseded buffers are retired.
    free_ranges: Vec<(usize, usize)>,
    clock: u64,
    /// Per-rank granule handles (`[ranks][num_granules]`): local ranks' handles are populated at
    /// init; remote ranks' handles are lazily imported from `remote_fabrics` on first carve.
    phys_handles: Vec<Vec<u64>>,
    /// Every active buffer carved under each name, one per reservation ([`SymmetricHeap::reserve`]).
    ///
    /// Every process carves the same granules for the same canonical reservation sequence; when
    /// the bump cursor reaches `num_granules`, superseded idle buffers retire into `free_ranges`
    /// for lowest-offset reuse, and [`FabricTeam::layout_digest`] verifies cross-host agreement.
    map: BTreeMap<String, Vec<CarvedBuffer>>,
}

impl FabricState {
    fn find_mut(&mut self, name: &str, reservation: &Reservation) -> Option<&mut CarvedBuffer> {
        self.clock += 1;
        let clock = self.clock;
        let carved = self
            .map
            .get_mut(name)?
            .iter_mut()
            .find(|carved| carved.reservation == *reservation)?;
        carved.used = clock;
        Some(carved)
    }

    /// Retires superseded idle buffers (matching `multicast::Buffers::retire`) and any idle
    /// buffers belonging to `incoming_name` that are being replaced by a new reservation,
    /// returning their `CarvedBuffer`s for deferred VA teardown while inserting their granule
    /// ranges into `free_ranges`.
    fn retire_superseded(&mut self, incoming_name: &str) -> Vec<CarvedBuffer> {
        let mut all_retired = Vec::new();
        for (buf_name, buffers) in &mut self.map {
            let Some(newest) = buffers.iter().map(|c| c.made).max() else {
                continue;
            };
            let replacing_same = buf_name == incoming_name;
            let (retired, kept): (Vec<CarvedBuffer>, Vec<CarvedBuffer>) =
                std::mem::take(buffers).into_iter().partition(|c| {
                    c.idle() && (replacing_same || (c.made < newest && c.used < newest))
                });
            *buffers = kept;
            for buf in retired {
                free_granule_range(&mut self.free_ranges, buf.first_granule, buf.granules);
                all_retired.push(buf);
            }
        }
        all_retired
    }
}

/// Newly imported remote fabric handles `(rank, granule, handle)` returned alongside a carve step
/// so both success and error paths register or drop them deterministically.
type ImportedGranules = Vec<(usize, usize, OwnedAllocationHandle)>;

/// Materialized MNNVL multicast arena state, populated either eagerly at communicator init (when
/// the caller supplies an explicit byte budget) or lazily after profiling declares exact symmetric
/// buffer demand via [`FabricTeam::materialize`].
struct FabricArena {
    num_granules: usize,
    arena_bytes: usize,
    /// Multicast object handle owned by this process (created on rank 0 or imported via fabric);
    /// kept alive in an `Arc<OwnedAllocationHandle>` and dropped last inside `reclaim::defer`.
    mc_handle: Arc<OwnedAllocationHandle>,
    /// Exported 64-byte fabric handles for remote ranks (`[ranks][num_granules]`), imported lazily
    /// when granules are carved into a symmetric buffer.
    remote_fabrics: Vec<Vec<[u8; FABRIC_HANDLE_BYTES]>>,
    /// Local ranks belonging to this OS process, sorted by global rank.
    local_slices: Vec<LocalSlice>,
    /// Read-write access descriptors for every local device in this process.
    local_access: Vec<sys::CUmemAccessDesc>,
}

/// Process-shared MNNVL fabric multicast arena backing all local ranks of a multi-process
/// communicator.
pub(super) struct FabricTeam {
    ranks: usize,
    granularity: usize,
    id: [u8; 128],
    local_count: usize,
    arena: OnceLock<FabricArena>,
    /// Serializes cold buffer carves while keeping [`Self::state`] unlocked across driver VMM
    /// imports, mappings, and fills so concurrent [`Self::reserved`] and [`Self::layout_digest`]
    /// queries never stall.
    carve_lock: Mutex<()>,
    state: Mutex<FabricState>,
}

impl FabricTeam {
    pub(super) fn ranks(&self) -> usize {
        self.ranks
    }

    pub(super) fn granularity(&self) -> usize {
        self.granularity
    }

    pub(super) fn is_pending(&self) -> bool {
        self.arena.get().is_none()
    }

    pub(super) fn extent(&self, bytes: usize) -> Result<usize> {
        if bytes == 0 {
            return Err(Error::invalid("a symmetric buffer of no bytes"));
        }
        bytes
            .checked_next_multiple_of(self.granularity)
            .ok_or_else(|| Error::invalid(format!("a symmetric buffer of {bytes} bytes overflows")))
    }

    /// Materializes the multicast arena for `requested_arena_bytes` (aligned up to
    /// `self.granularity` after taking the global maximum across all ranks over `exchange`).
    ///
    /// Returns `true` when the arena is materialized and ready for carving, or `false` when global
    /// declared demand is zero or any rank fails fabric setup.
    pub(super) fn materialize_with_exchange(
        &self,
        background: &Background,
        device: DeviceId,
        rank: usize,
        local_idx: usize,
        exchange: &dyn Fn(&[u8]) -> Result<Vec<u8>>,
        requested_arena_bytes: usize,
    ) -> Result<bool> {
        let transport = FabricTransport::Host {
            exchange,
            size: self.ranks,
        };
        self.materialize(
            background,
            device,
            rank,
            local_idx,
            &transport,
            requested_arena_bytes,
        )
    }

    fn materialize(
        &self,
        background: &Background,
        device: DeviceId,
        rank_usize: usize,
        local_idx: usize,
        transport: &FabricTransport<'_>,
        requested_arena_bytes: usize,
    ) -> Result<bool> {
        if self.arena.get().is_some() {
            return Ok(true);
        }
        let timeout = DEFAULT_RENDEZVOUS_TIMEOUT;

        let max_requested =
            transport.all_reduce_max_u64(background, requested_arena_bytes as u64)?;
        if max_requested == 0 {
            return Ok(false);
        }
        let global_gran = self.granularity;
        let size_usize = self.ranks;

        // Validate all local prerequisites (arena sizing, CUDA driver multicast support, and
        // device handle) and exchange readiness across the team BEFORE Phase 2a broadcast and
        // Phase 2c local rendezvous so a single-rank local failure never strands peers in a
        // collective wait.
        let local_prep = (|| -> Result<(usize, usize, &'static Driver, i32)> {
            let max_requested_usize = usize::try_from(max_requested).map_err(|_| {
                Error::invalid("fabric multicast requested arena bytes exceed platform usize")
            })?;
            let arena_bytes = max_requested_usize
                .checked_next_multiple_of(global_gran)
                .ok_or_else(|| Error::invalid("fabric multicast arena bytes overflow"))?;
            let num_granules = arena_bytes / global_gran;
            let driver = driver()?;
            if !driver.supports_multicast() {
                return Err(Error::invalid(
                    "CUDA driver does not support fabric multicast materialization",
                ));
            }
            let dev_handle = device.handle()?;
            Ok((arena_bytes, num_granules, driver, dev_handle))
        })();
        let (arena_bytes, num_granules, driver, dev_handle) = agree_local_setup(
            background,
            transport,
            local_prep,
            "fabric multicast local setup",
        )?;

        // Phase 2a-b: Rank 0 creates the fabric multicast object and broadcasts its 64-byte handle.
        let mut mc_bcast = [0_u8; 8 + FABRIC_HANDLE_BYTES];
        let rank0_mc: Option<OwnedAllocationHandle> = if rank_usize == 0 {
            let created = (|| -> Result<(OwnedAllocationHandle, [u8; FABRIC_HANDLE_BYTES])> {
                let prop = CuMulticastObjectProp {
                    num_devices: u32::try_from(size_usize)
                        .map_err(|_| Error::invalid("multicast team exceeds u32 device count"))?,
                    _pad: 0,
                    size: arena_bytes,
                    handle_types: u64::from(sys::CU_MEM_HANDLE_TYPE_FABRIC),
                    flags: 0,
                };
                let mut raw = 0_u64;
                {
                    let _gate =
                        crate::driver_gate::enter_driver_op(background, "cuMulticastCreate");
                    driver.check(
                        // SAFETY: `prop` is valid for CUDA 13 `cuMulticastCreate`.
                        unsafe { driver.multicast_create(&mut raw, &prop) },
                        "cuMulticastCreate",
                    )?;
                }
                // SAFETY: fresh multicast object owned here.
                let owned = unsafe { OwnedAllocationHandle::from_raw(raw) };
                let fabric = export_fabric(background, driver, owned.raw())?;
                Ok((owned, fabric))
            })();
            match created {
                Ok((owned, fabric)) => {
                    mc_bcast[0..8].copy_from_slice(&1_u64.to_le_bytes());
                    mc_bcast[8..].copy_from_slice(&fabric);
                    Some(owned)
                }
                Err(_) => None,
            }
        } else {
            None
        };

        transport.broadcast(background, &mut mc_bcast, 0)?;
        let mc_ok_bytes: [u8; 8] = mc_bcast[0..8]
            .try_into()
            .map_err(|_| Error::invalid("truncated fabric multicast broadcast status"))?;
        if u64::from_le_bytes(mc_ok_bytes) == 0 {
            return Err(Error::invalid(
                "rank 0 failed to create fabric multicast object",
            ));
        }
        let mc_fabric: [u8; FABRIC_HANDLE_BYTES] = mc_bcast[8..]
            .try_into()
            .map_err(|_| Error::invalid("truncated fabric multicast handle"))?;

        // Phase 2c: Within each process, import `mc_handle` once (or take rank 0's) and add every
        // local device (`cuMulticastAddDevice`). `dev_handle` was already resolved before the
        // pre-Phase-2 global consensus, so no rank exits early before `multicast_bind` or Phase 2d.
        let shared_mc = fabric_rendezvous().multicast_bind.gather(
            self.id,
            self.local_count,
            local_idx,
            (device, dev_handle, rank0_mc),
            timeout,
            |entries| {
                for (i, (dev, _, _)) in entries.iter().enumerate() {
                    if entries[i + 1..].iter().any(|(other, _, _)| other == dev) {
                        return None;
                    }
                }
                let mut rank0_owned = None;
                let mut dev_handles = Vec::with_capacity(entries.len());
                for (_, dh, owned) in entries {
                    dev_handles.push(dh);
                    if owned.is_some() {
                        rank0_owned = owned;
                    }
                }
                let mc_handle = match rank0_owned {
                    Some(owned) => owned,
                    None => import_fabric(background, driver, &mc_fabric).ok()?,
                };
                for &dh in &dev_handles {
                    let _gate =
                        crate::driver_gate::enter_driver_op(background, "cuMulticastAddDevice");
                    driver
                        .check(
                            // SAFETY: `mc_handle` is live and `dh` is a distinct local device.
                            unsafe { driver.multicast_add_device(mc_handle.raw(), dh) },
                            "cuMulticastAddDevice",
                        )
                        .ok()?;
                }
                Some(Arc::new(mc_handle))
            },
        );

        // Phase 2d: Global barrier confirming every device across all hosts joined `mc_handle`.
        let add_ok = transport.all_reduce_min_u64(background, u64::from(shared_mc.is_some()))?;
        if add_ok == 0 {
            return Err(Error::invalid(
                "fabric multicast device registration failed on at least one rank",
            ));
        }
        let Some(shared_mc) = shared_mc else {
            return Err(Error::invalid(
                "local fabric multicast handle missing after Phase 2d barrier",
            ));
        };

        // Phase 3a: Allocate, export, bind, map, and zero `num_granules` fabric granules per rank.
        let local_bound: Result<(BoundLocal, Vec<[u8; FABRIC_HANDLE_BYTES]>)> =
            (|| -> Result<_> {
                let reservation =
                    private::reserve(device, arena_bytes as u64, NvmlPresence::Counted)?;
                let context = PrimaryContext::retain(device)?;
                let _guard = context.enter()?;
                let alloc_prop =
                    sys::CUmemAllocationProp::device(dev_handle, sys::CU_MEM_HANDLE_TYPE_FABRIC);
                let mut bound = BoundLocal {
                    mc_handle: Arc::clone(&shared_mc),
                    rank: rank_usize,
                    device,
                    context,
                    dev_handle,
                    gran: global_gran,
                    arena_bytes,
                    phys: Vec::with_capacity(num_granules),
                    bound_granules: 0,
                    mc_base: 0,
                    reservation: Some(reservation),
                };
                let mut my_fabrics = Vec::with_capacity(num_granules);
                for g in 0..num_granules {
                    let phys = {
                        let _window = private::lock_device_window(background, device);
                        let gate = crate::driver_gate::enter_driver_op(background, "cuMemCreate");
                        let mut raw_phys = 0_u64;
                        driver.check(
                            // SAFETY: driver allocates one `global_gran`-sized fabric physical granule.
                            unsafe {
                                driver.mem_create(&gate, &mut raw_phys, global_gran, &alloc_prop, 0)
                            },
                            "cuMemCreate",
                        )?;
                        if let Some(ref res) = bound.reservation {
                            res.add_nvml_live(global_gran as u64);
                        }
                        // SAFETY: fresh physical allocation owned here.
                        unsafe { OwnedAllocationHandle::from_raw(raw_phys) }
                    };
                    let fab = export_fabric(background, driver, phys.raw())?;
                    {
                        let _gate =
                            crate::driver_gate::enter_driver_op(background, "cuMulticastBindMem");
                        driver.check(
                            // SAFETY: all devices joined `mc_handle` before Phase 2d barrier.
                            unsafe {
                                driver.multicast_bind_mem(
                                    shared_mc.raw(),
                                    g * global_gran,
                                    phys.raw(),
                                    0,
                                    global_gran,
                                    0,
                                )
                            },
                            "cuMulticastBindMem",
                        )?;
                    }
                    bound.phys.push(phys);
                    bound.bound_granules = g + 1;
                    my_fabrics.push(fab);
                }

                let self_access = sys::CUmemAccessDesc::device(
                    dev_handle,
                    sys::CU_MEM_ACCESS_FLAGS_PROT_READWRITE,
                );
                let mc_res =
                    ReservedAddress::reserve(background, driver, arena_bytes, global_gran)?;
                map_and_grant_at(
                    background,
                    driver,
                    mc_res.address(),
                    arena_bytes,
                    0,
                    shared_mc.raw(),
                    std::slice::from_ref(&self_access),
                )?;
                bound.mc_base = mc_res.into_raw();

                let init_uc =
                    ReservedAddress::reserve(background, driver, arena_bytes, global_gran)?;
                let mut mapped_init = 0usize;
                let map_init_res = (|| -> Result<()> {
                    for (g, phys) in bound.phys.iter().enumerate() {
                        let addr = init_uc.address() + (g * global_gran) as u64;
                        map_and_grant_at(
                            background,
                            driver,
                            addr,
                            global_gran,
                            0,
                            phys.raw(),
                            std::slice::from_ref(&self_access),
                        )?;
                        mapped_init = g + 1;
                    }
                    let zero_stream = Stream::with_least_priority(device)?;
                    // SAFETY: `init_uc` maps all `arena_bytes` read-write on `device`.
                    unsafe { memset_d8(init_uc.address(), 0, arena_bytes, &zero_stream)? };
                    Point::record_blocking(&zero_stream)?.wait().map(|_| ())
                })();
                for (addr, bytes) in
                    unmap_granule_ranges(init_uc.address(), mapped_init, global_gran)
                {
                    let op = crate::driver_gate::enter_driver_op(background, "cuMemUnmap");
                    // SAFETY: each `[addr, addr + bytes)` matches one `cuMemMap(addr, global_gran)`
                    // call above.
                    let _ = unsafe { driver.mem_unmap(&op, addr, bytes) };
                }
                drop(init_uc);
                map_init_res?;

                Ok((bound, my_fabrics))
            })();

        // Phase 3b: Exchange every rank's `(ok, [fabric; num_granules])` even on local failure so
        // peer ranks never deadlock at the collective, then surface the exact local error.
        let per_rank_bytes = 8 + num_granules * FABRIC_HANDLE_BYTES;
        let mut send_p3 = vec![0_u8; per_rank_bytes];
        if let Ok((_, ref fabs)) = local_bound {
            send_p3[0..8].copy_from_slice(&1_u64.to_le_bytes());
            for (g, fab) in fabs.iter().enumerate() {
                let dst = 8 + g * FABRIC_HANDLE_BYTES;
                send_p3[dst..dst + FABRIC_HANDLE_BYTES].copy_from_slice(fab);
            }
        }
        let mut recv_p3 = vec![0_u8; size_usize * per_rank_bytes];
        transport.all_gather(background, &send_p3, &mut recv_p3)?;

        let (bound_local, all_phys_fabrics) =
            resolve_phase3_exchange(local_bound, &recv_p3, size_usize, num_granules)?;

        // Phase 4a: Stage all local `BoundLocal` handles without writing `self.arena` yet so a
        // cross-host Phase 4b failure cleanly drops every `BoundLocal` (unmapping, unbinding, and
        // freeing all local granules) without leaving a split-brain `OnceLock` on surviving hosts.
        let staged = fabric_rendezvous().local_stage.gather(
            self.id,
            self.local_count,
            local_idx,
            bound_local,
            timeout,
            |mut locals| {
                locals.sort_by_key(|b| b.rank);
                Some(Arc::new(Mutex::new(Some(locals))))
            },
        );

        // Phase 4b: Global cross-host consensus confirming every host staged its local arena
        // before ANY host commits `self.arena` or `self.state.phys_handles`.
        let ready = transport.all_reduce_min_u64(background, u64::from(staged.is_some()))?;
        if ready == 0 {
            return Err(Error::invalid(
                "fabric multicast arena staging failed on at least one host",
            ));
        }
        let Some(staged) = staged else {
            return Err(Error::invalid(
                "local staged fabric arena missing after global Phase 4b consensus",
            ));
        };

        // Phase 4c: All hosts succeeded — atomically install `phys_handles` and `self.arena` under
        // `self.state` so every local rank observes the installed arena before returning `Ok(true)`.
        {
            let mut state = lock(&self.state);
            if self.arena.get().is_none()
                && let Some(locals) = lock(&staged).take()
            {
                let mut local_slices = Vec::with_capacity(locals.len());
                let mut local_access = Vec::with_capacity(locals.len());
                let mut phys_handles = vec![vec![0_u64; num_granules]; size_usize];
                for b in locals {
                    let (slice, phys) = b.into_parts();
                    local_access.push(sys::CUmemAccessDesc::device(
                        slice.dev_handle,
                        sys::CU_MEM_ACCESS_FLAGS_PROT_READWRITE,
                    ));
                    phys_handles[slice.rank] = phys
                        .into_iter()
                        .map(OwnedAllocationHandle::into_raw)
                        .collect();
                    local_slices.push(slice);
                }
                state.phys_handles = phys_handles;
                // Register each local device's whole-arena multicast VA view now that global
                // Phase 4b consensus committed the arena.
                for slice in &local_slices {
                    if slice.mc_base != 0 && arena_bytes > 0 {
                        crate::trace::map_range(
                            crate::trace::Range::Address(slice.mc_base),
                            arena_bytes as u64,
                            RegionAccess::ReadWrite,
                        );
                    }
                }
                let _ = self.arena.set(FabricArena {
                    num_granules,
                    arena_bytes,
                    mc_handle: Arc::clone(&shared_mc),
                    remote_fabrics: all_phys_fabrics,
                    local_slices,
                    local_access,
                });
            }
        }
        if self.arena.get().is_none() {
            return Err(Error::invalid(
                "fabric multicast arena failed to install after global consensus",
            ));
        }
        Ok(true)
    }

    pub(super) fn reserve(
        &self,
        background: &Background,
        name: &str,
        reservation: Reservation,
        rank: usize,
        local_idx: usize,
        lender: &Lender,
    ) -> Result<SymmetricWindow> {
        let arena = self.arena.get().ok_or_else(|| {
            Error::invalid("fabric multicast arena was not materialized before carving")
        })?;
        {
            let mut state = lock(&self.state);
            if let Some(carved) = state.find_mut(name, &reservation) {
                return Ok(self.window(arena, carved, rank, local_idx, lender));
            }
        }

        let _carving = lock(&self.carve_lock);
        {
            let mut state = lock(&self.state);
            if let Some(carved) = state.find_mut(name, &reservation) {
                return Ok(self.window(arena, carved, rank, local_idx, lender));
            }
        }

        let bytes = self.extent(reservation.bytes)?;
        let granules = bytes / self.granularity;

        // Allocate granule span under short `self.state` lock; if the bump cursor would overflow
        // the arena, flush deferred drops outside the lock and retire superseded idle buffers.
        let (first_granule, from_free_list, snapshot_handles) = {
            let try_checkout = |state: &mut FabricState| -> Option<(usize, bool)> {
                if let Some(first) = alloc_granule_range(&mut state.free_ranges, granules) {
                    return Some((first, true));
                }
                let end = state.next_granule.checked_add(granules)?;
                if end <= arena.num_granules {
                    let first = state.next_granule;
                    state.next_granule = end;
                    return Some((first, false));
                }
                None
            };

            let initial = {
                let mut state = lock(&self.state);
                if let Some(carved) = state.find_mut(name, &reservation) {
                    return Ok(self.window(arena, carved, rank, local_idx, lender));
                }
                try_checkout(&mut state).map(|(first, reused)| {
                    let handles: Vec<Vec<u64>> = state
                        .phys_handles
                        .iter()
                        .take(self.ranks)
                        .map(|r| r[first..first + granules].to_vec())
                        .collect();
                    (first, reused, handles)
                })
            };

            match initial {
                Some(checked_out) => checked_out,
                None => {
                    reclaim::flush(background)?;
                    let (retired, checked_out) = {
                        let mut state = lock(&self.state);
                        if let Some(carved) = state.find_mut(name, &reservation) {
                            return Ok(self.window(arena, carved, rank, local_idx, lender));
                        }
                        let retired = state.retire_superseded(name);
                        let checked_out = try_checkout(&mut state).map(|(first, reused)| {
                            let handles: Vec<Vec<u64>> = state
                                .phys_handles
                                .iter()
                                .take(self.ranks)
                                .map(|r| r[first..first + granules].to_vec())
                                .collect();
                            (first, reused, handles)
                        });
                        (retired, checked_out)
                    };
                    let first_ctx = arena.local_slices.first().map(|s| s.context.clone());
                    defer_retired_carved(first_ctx, self.ranks, self.granularity, retired);
                    checked_out.ok_or_else(|| {
                        Error::invalid(format!(
                            "symmetric buffer `{name}` ({reservation}: {bytes} bytes) exceeds the \
                             {}-byte fabric multicast arena",
                            arena.arena_bytes
                        ))
                    })?
                }
            }
        };

        // Run all CUDA VMM imports, mappings, fills, and local allocations OUTSIDE `self.state`.
        let carved_res = self.carve_unlocked(
            background,
            arena,
            snapshot_handles,
            first_granule..first_granule + granules,
            from_free_list,
            reservation,
        );

        let mut state = lock(&self.state);
        match carved_res {
            Ok((mut carved, newly_imported)) => {
                for (r, g, owned) in newly_imported {
                    if state.phys_handles[r][g] == 0 {
                        state.phys_handles[r][g] = owned.into_raw();
                    }
                }
                state.clock += 1;
                carved.made = state.clock;
                carved.used = state.clock;
                let team_bytes = self.ranks * carved.bytes;
                if carved.team != 0 && team_bytes > 0 {
                    crate::trace::map_range(
                        crate::trace::Range::Address(carved.team),
                        team_bytes as u64,
                        RegionAccess::ReadWrite,
                    );
                }
                let window = self.window(arena, &mut carved, rank, local_idx, lender);
                state.map.entry(name.to_owned()).or_default().push(carved);
                Ok(window)
            }
            Err((err, newly_imported)) => {
                for (r, g, owned) in newly_imported {
                    if state.phys_handles[r][g] == 0 {
                        state.phys_handles[r][g] = owned.into_raw();
                    }
                }
                if !from_free_list && first_granule + granules == state.next_granule {
                    state.next_granule = first_granule;
                } else {
                    free_granule_range(&mut state.free_ranges, first_granule, granules);
                }
                Err(err)
            }
        }
    }

    /// Deterministic 64-bit FNV-1a digest of every carved buffer's identity and granule range in
    /// this fabric arena, or `None` when the arena was not materialized.
    pub(super) fn layout_digest(&self) -> Option<u64> {
        self.arena.get()?;
        let state = lock(&self.state);
        Some(carved_layout_digest(
            state.map.iter().flat_map(|(name, carved)| {
                carved.iter().map(move |entry| {
                    (
                        name.as_str(),
                        entry.reservation,
                        entry.first_granule,
                        entry.granules,
                    )
                })
            }),
            state.next_granule,
        ))
    }

    pub(super) fn reserved(
        &self,
        name: &str,
        reservation: Reservation,
        rank: usize,
        local_idx: usize,
        lender: &Lender,
    ) -> Option<SymmetricWindow> {
        let arena = self.arena.get()?;
        let mut state = lock(&self.state);
        let carved = state.find_mut(name, &reservation)?;
        Some(self.window(arena, carved, rank, local_idx, lender))
    }

    /// Carves `[first_granule .. first_granule + granules)` OUTSIDE `self.state`, returning any
    /// newly imported remote fabric handles on both `Ok` and `Err` so they are never leaked.
    fn carve_unlocked(
        &self,
        background: &Background,
        arena: &FabricArena,
        mut handles: Vec<Vec<u64>>,
        granules: std::ops::Range<usize>,
        reused: bool,
        reservation: Reservation,
    ) -> std::result::Result<(CarvedBuffer, ImportedGranules), (Error, ImportedGranules)> {
        let (first_granule, granules) = (granules.start, granules.len());
        let gran = self.granularity;
        let bytes = granules * gran;
        let Some(team_bytes) = bytes.checked_mul(self.ranks) else {
            return Err((
                Error::invalid("fabric symmetric team range size overflow"),
                Vec::new(),
            ));
        };
        let first_ctx = arena.local_slices[0].context.raw();
        let mut newly_imported: Vec<(usize, usize, OwnedAllocationHandle)> = Vec::new();

        // Lazily import any remote rank's fabric handles needed for `[first_granule .. end)`.
        let import_res = in_context(first_ctx, |driver| {
            for (r, (rank_handles, rank_fabrics)) in handles
                .iter_mut()
                .zip(&arena.remote_fabrics)
                .take(self.ranks)
                .enumerate()
            {
                for (j, handle) in rank_handles.iter_mut().enumerate() {
                    if *handle == 0 {
                        let g = first_granule + j;
                        let imported = import_fabric(background, driver, &rank_fabrics[g])?;
                        *handle = imported.raw();
                        newly_imported.push((r, g, imported));
                    }
                }
            }
            Ok(())
        });
        if let Err(err) = import_res {
            return Err((err, newly_imported));
        }

        let reserved = match in_context(first_ctx, |driver| {
            ReservedAddress::reserve(background, driver, team_bytes, gran)
        }) {
            Ok(reserved) => reserved,
            Err(err) => return Err((err, newly_imported)),
        };
        let team = reserved.address();

        // Map each rank's `granules` granule handles contiguously at `team + r * bytes + j * gran`
        // with `offset = 0, size = gran` (matching CUDA VMM's whole-handle `cuMemMap` contract).
        let mut mapped_addrs: Vec<u64> = Vec::with_capacity(self.ranks * granules);
        let map_result = in_context(first_ctx, |driver| {
            for (r, rank_handles) in handles.iter().enumerate() {
                for (j, &handle) in rank_handles.iter().enumerate() {
                    let addr = team + (r * bytes + j * gran) as u64;
                    map_and_grant_at(
                        background,
                        driver,
                        addr,
                        gran,
                        0,
                        handle,
                        &arena.local_access,
                    )?;
                    mapped_addrs.push(addr);
                }
            }
            Ok(())
        });
        let unmap_all = |addrs: &[u64]| {
            let _ = in_context(first_ctx, |driver| {
                for &addr in addrs {
                    let op = crate::driver_gate::enter_driver_op(background, "cuMemUnmap");
                    // SAFETY: every address in `addrs` was mapped for `gran` bytes above.
                    let _ = unsafe { driver.mem_unmap(&op, addr, gran) };
                }
                Ok(())
            });
        };
        if let Err(err) = map_result {
            unmap_all(&mapped_addrs);
            drop(reserved);
            return Err((err, newly_imported));
        }

        // Fresh granules were zeroed and barrier-synchronized across all hosts during
        // materialization. Non-zero fills and recycled granules are filled here per local slice.
        if reused || reservation.fill != Fill::Zero {
            for slice in &arena.local_slices {
                let uc_addr = team + (slice.rank * bytes) as u64;
                let fill_res = in_context(slice.context.raw(), |_| {
                    fill_device_memory(uc_addr, bytes, reservation.fill, slice.device)
                });
                if let Err(err) = fill_res {
                    unmap_all(&mapped_addrs);
                    drop(reserved);
                    return Err((err, newly_imported));
                }
            }
        }

        let mut locals = Vec::with_capacity(arena.local_slices.len());
        for slice in &arena.local_slices {
            if reservation.local_bytes == 0 {
                locals.push(None);
                continue;
            }
            let alloc_res = (|| -> Result<PrivateAllocation> {
                let local = private::allocate(background, slice.device, reservation.local_bytes)?;
                let stream = Stream::with_least_priority(slice.device)?;
                fill_u8(&local.lease(), 0, &stream)?.wait()?;
                Ok(local)
            })();
            match alloc_res {
                Ok(local) => locals.push(Some(local)),
                Err(err) => {
                    unmap_all(&mapped_addrs);
                    drop(reserved);
                    return Err((err, newly_imported));
                }
            }
        }

        Ok((
            CarvedBuffer {
                reservation,
                first_granule,
                granules,
                bytes,
                team: reserved.into_raw(),
                locals,
                marks: arena.local_slices.iter().map(|_| Weak::new()).collect(),
                made: 0,
                used: 0,
            },
            newly_imported,
        ))
    }

    fn window(
        &self,
        arena: &FabricArena,
        carved: &mut CarvedBuffer,
        rank: usize,
        local_idx: usize,
        lender: &Lender,
    ) -> SymmetricWindow {
        let local_slice = &arena.local_slices[local_idx];
        let mc_addr = local_slice.mc_base + (carved.first_granule * self.granularity) as u64;
        let uc_addr = carved.team + (rank * carved.bytes) as u64;
        let local_addr = carved.locals[local_idx]
            .as_ref()
            .map_or(0, PrivateAllocation::address);
        let local_bytes = carved.reservation.local_bytes;

        let mark = carved.marks[local_idx].upgrade().unwrap_or_else(|| {
            let mark = Arc::new(());
            carved.marks[local_idx] = Arc::downgrade(&mark);
            mark
        });
        // SAFETY: `carved.team` lives inside `FabricTeam` until the buffer retires (once all
        // `marks` drop) or the team drops (after `lender` drains).
        let held = unsafe {
            lender.lease_symmetric(DeviceRange::new(
                DevicePtr::from_address(carved.team),
                self.ranks * carved.bytes,
            ))
        };
        let buf_lender = Lender::keeping((held, mark));
        let lease = |address: u64, bytes: usize| {
            // SAFETY: ranges stay mapped while any lease holds `buf_lender` (which keeps both
            // `mark` and `lender` alive).
            unsafe {
                buf_lender
                    .lease_symmetric(DeviceRange::new(DevicePtr::from_address(address), bytes))
            }
        };
        let local_lease = if local_bytes == 0 {
            Lease::empty()
        } else {
            lease(local_addr, local_bytes)
        };
        SymmetricWindow {
            unicast: uc_addr,
            multicast: mc_addr,
            peers: carved.team,
            rank,
            ranks: self.ranks,
            bytes: carved.bytes,
            local: local_addr,
            local_bytes,
            multicast_lease: lease(mc_addr, carved.bytes),
            peers_lease: lease(carved.team, self.ranks * carved.bytes),
            local_lease,
        }
    }
}

impl Drop for FabricTeam {
    fn drop(&mut self) {
        if reclaim::discarding() {
            return;
        }
        let Some(arena) = self.arena.take() else {
            return;
        };
        let ranks = self.ranks;
        let gran = self.granularity;
        let FabricArena {
            num_granules,
            arena_bytes,
            mc_handle,
            local_slices,
            ..
        } = arena;
        let (phys_handles, buffers) = {
            let mut state = lock(&self.state);
            (
                std::mem::take(&mut state.phys_handles),
                std::mem::take(&mut state.map),
            )
        };

        // Every `Lease` over any carved team range or multicast arena view holds `Arc<FabricTeam>`,
        // so all leases have returned before `FabricTeam::drop` runs.
        for carved in buffers.values().flatten() {
            if carved.team != 0 {
                let range = crate::trace::Range::Address(carved.team);
                crate::trace::release(range);
                crate::trace::unmap(range);
            }
        }
        for slice in &local_slices {
            if slice.mc_base != 0 {
                let range = crate::trace::Range::Address(slice.mc_base);
                crate::trace::release(range);
                crate::trace::unmap(range);
            }
        }

        reclaim::defer(move |background| {
            if reclaim::discarding() {
                return Ok(());
            }
            let driver = driver()?;
            let mut result = Ok(());
            let first_ctx = local_slices.first().map(|s| s.context.raw());

            // 1. Unmap every carved buffer's `peers` range 1:1 per hardware granule (matching
            // `carve_unlocked`'s per-granule `cuMemMap`) so live `collective_submit` launches
            // interleave cleanly under `driver_gate`, then free its VA reservation.
            for carved in buffers.into_values().flatten() {
                if reclaim::discarding() {
                    return result;
                }
                let total_bytes = ranks * carved.bytes;
                let total_granules = ranks * carved.granules;
                let step = |driver: &'static Driver| {
                    let mut local = Ok(());
                    for (addr, bytes) in unmap_granule_ranges(carved.team, total_granules, gran) {
                        if reclaim::discarding() {
                            return local;
                        }
                        let op = crate::driver_gate::enter_driver_op(background, "cuMemUnmap");
                        // SAFETY: each `[addr, addr + bytes)` matches a single
                        // `cuMemMap(addr, gran)` issued by `carve_unlocked`.
                        local = local.and(
                            driver
                                .check(unsafe { driver.mem_unmap(&op, addr, bytes) }, "cuMemUnmap"),
                        );
                    }
                    if !reclaim::discarding() {
                        let op =
                            crate::driver_gate::enter_driver_op(background, "cuMemAddressFree");
                        // SAFETY: all granule slices of `carved.team` were unmapped above.
                        local = local.and(driver.check(
                            unsafe { driver.mem_address_free(&op, carved.team, total_bytes) },
                            "cuMemAddressFree",
                        ));
                    }
                    local
                };
                result = result.and(match first_ctx {
                    Some(ctx) => in_context(ctx, step),
                    None => step(driver),
                });
            }

            // 2. Unmap each local device's single-call multicast view whole-range (1:1 with Phase 3a
            // `cuMemMap(mc_base, arena_bytes, 0, shared_mc, 0)`) and unbind each bound granule 1:1
            // (`(g * gran, gran)` matching Phase 3a `cuMulticastBindMem`).
            for slice in &local_slices {
                if reclaim::discarding() {
                    return result;
                }
                let step = in_context(slice.context.raw(), |driver| {
                    let mut local = Ok(());
                    if slice.mc_base != 0 {
                        if !reclaim::discarding() {
                            let op = crate::driver_gate::enter_driver_op(background, "cuMemUnmap");
                            // SAFETY: `mc_base` was mapped whole-range for `arena_bytes` in
                            // Phase 3a (`cuMemUnmap` requires exact whole-mapping match).
                            local = local.and(driver.check(
                                unsafe { driver.mem_unmap(&op, slice.mc_base, arena_bytes) },
                                "cuMemUnmap",
                            ));
                        }
                        if !reclaim::discarding() {
                            let op =
                                crate::driver_gate::enter_driver_op(background, "cuMemAddressFree");
                            // SAFETY: `mc_base` was reserved for `arena_bytes`.
                            local = local.and(driver.check(
                                unsafe { driver.mem_address_free(&op, slice.mc_base, arena_bytes) },
                                "cuMemAddressFree",
                            ));
                        }
                    }
                    for (offset, bytes) in multicast_unbind_ranges(num_granules, gran) {
                        if reclaim::discarding() {
                            return local;
                        }
                        let _op =
                            crate::driver_gate::enter_driver_op(background, "cuMulticastUnbind");
                        // SAFETY: Phase 3a bound each granule at exact `(offset, bytes)` onto
                        // `mc_handle`, matching `cuMulticastUnbind`'s 1:1 contract.
                        local = local.and(driver.check(
                            unsafe {
                                driver.multicast_unbind(
                                    mc_handle.raw(),
                                    slice.dev_handle,
                                    offset,
                                    bytes,
                                )
                            },
                            "cuMulticastUnbind",
                        ));
                    }
                    local
                });
                result = result.and(step);
            }

            // 3. Release all physical handles (local + imported remote references), then drop
            // `mc_handle` so `OwnedAllocationHandle::drop` releases it after every unbind.
            if !reclaim::discarding() {
                let all_handles: Vec<u64> = phys_handles
                    .into_iter()
                    .flatten()
                    .filter(|&handle| handle != 0)
                    .collect();
                let release_all = |driver: &'static Driver| {
                    let mut local = Ok(());
                    for handle in all_handles {
                        if reclaim::discarding() {
                            return local;
                        }
                        let op = crate::driver_gate::enter_driver_op(background, "cuMemRelease");
                        // SAFETY: owned by this process and unbound/unmapped above.
                        local = local.and(
                            driver
                                .check(unsafe { driver.mem_release(&op, handle) }, "cuMemRelease"),
                        );
                    }
                    local
                };
                result = result.and(match first_ctx {
                    Some(ctx) => in_context(ctx, release_all),
                    None => release_all(driver),
                });
            }
            drop(mc_handle);
            // Drop `local_slices` (and their `PrivateReservation` guards) after `cuMemRelease`
            // has executed so `Item::Private` lowers only after physical HBM returns to CUDA.
            drop(local_slices);
            result
        });
    }
}

/// RAII guard for one local rank's bound granule handles + multicast mapping prior to handover
/// into [`FabricTeam`]: if any peer fails during Phase 3/4, `Drop` unmaps `mc_base`, unbinds the
/// device's bound bytes from `mc_handle` in bounded chunks, and drops all granule handles cleanly.
struct BoundLocal {
    mc_handle: Arc<OwnedAllocationHandle>,
    rank: usize,
    device: DeviceId,
    context: PrimaryContext,
    dev_handle: i32,
    gran: usize,
    arena_bytes: usize,
    phys: Vec<OwnedAllocationHandle>,
    bound_granules: usize,
    mc_base: u64,
    // Declared last so `self.phys` releases physical handles before the ledger reservation drops.
    reservation: Option<PrivateReservation>,
}

impl BoundLocal {
    fn into_parts(mut self) -> (LocalSlice, Vec<OwnedAllocationHandle>) {
        self.bound_granules = 0;
        let mc_base = self.mc_base;
        self.mc_base = 0;
        let phys = std::mem::take(&mut self.phys);
        let reservation = self.reservation.take();
        let slice = LocalSlice {
            rank: self.rank,
            device: self.device,
            context: self.context.clone(),
            dev_handle: self.dev_handle,
            mc_base,
            _reservation: reservation,
        };
        (slice, phys)
    }
}

impl Drop for BoundLocal {
    fn drop(&mut self) {
        if reclaim::discarding() || (self.mc_base == 0 && self.bound_granules == 0) {
            return;
        }
        // The unmapping and unbinding hold the driver's resource lock: they run on the release
        // thread without reconstructing `Self`, so the deferred closure can never re-enter `Drop`.
        // The physical handles and the ledger reservation travel with it, released after unbinding.
        let mc_handle = Arc::clone(&self.mc_handle);
        let context = self.context.clone();
        let dev_handle = self.dev_handle;
        let gran = self.gran;
        let arena_bytes = self.arena_bytes;
        let phys = std::mem::take(&mut self.phys);
        let bound_granules = std::mem::take(&mut self.bound_granules);
        let mc_base = std::mem::take(&mut self.mc_base);
        let reservation = self.reservation.take();
        reclaim::defer(move |background| {
            if !reclaim::discarding() {
                let _ = in_context(context.raw(), |driver| {
                    if mc_base != 0 {
                        {
                            let op = crate::driver_gate::enter_driver_op(background, "cuMemUnmap");
                            // SAFETY: `mc_base` was mapped whole-range for `arena_bytes` in Phase 3a.
                            let _ = unsafe { driver.mem_unmap(&op, mc_base, arena_bytes) };
                        }
                        {
                            let op =
                                crate::driver_gate::enter_driver_op(background, "cuMemAddressFree");
                            // SAFETY: `mc_base` was reserved for `arena_bytes`.
                            let _ = unsafe { driver.mem_address_free(&op, mc_base, arena_bytes) };
                        }
                    }
                    if bound_granules > 0 {
                        for (offset, bytes) in multicast_unbind_ranges(bound_granules, gran) {
                            let _op = crate::driver_gate::enter_driver_op(
                                background,
                                "cuMulticastUnbind",
                            );
                            // SAFETY: each granule was bound at exact `(offset, bytes)` onto
                            // `mc_handle` in Phase 3a.
                            let _ = unsafe {
                                driver.multicast_unbind(mc_handle.raw(), dev_handle, offset, bytes)
                            };
                        }
                    }
                    Ok(())
                });
            }
            // Drop physical handles and reservation only after unmapping and unbinding complete.
            drop(phys);
            drop(reservation);
            Ok(())
        });
    }
}

/// Probe local device's fabric multicast support and return `Some(local_gran)` when capable.
fn probe_local_fabric(driver: &'static Driver, device: DeviceId, size: usize) -> Option<usize> {
    if !driver.supports_multicast() {
        return None;
    }
    if device.attribute(DeviceAttribute::MulticastSupported).ok()? == 0 {
        return None;
    }
    if device
        .attribute(DeviceAttribute::HandleTypeFabricSupported)
        .ok()?
        == 0
    {
        return None;
    }
    let dev_handle = device.handle().ok()?;
    let mc_prop = CuMulticastObjectProp {
        num_devices: u32::try_from(size).ok()?,
        _pad: 0,
        size: NOMINAL_BYTES,
        handle_types: u64::from(sys::CU_MEM_HANDLE_TYPE_FABRIC),
        flags: 0,
    };
    let mut mc_gran = 0usize;
    driver
        .check(
            // SAFETY: driver reads `mc_prop` and writes minimum multicast granularity.
            unsafe {
                driver.multicast_get_granularity(
                    &mut mc_gran,
                    &mc_prop,
                    CU_MULTICAST_GRANULARITY_MINIMUM,
                )
            },
            "cuMulticastGetGranularity",
        )
        .ok()?;
    if mc_gran == 0 {
        return None;
    }
    let alloc_prop = sys::CUmemAllocationProp::device(dev_handle, sys::CU_MEM_HANDLE_TYPE_FABRIC);
    let mut phys_gran = 0usize;
    driver
        .check(
            // SAFETY: driver reads `alloc_prop` and writes physical allocation granularity.
            unsafe {
                (driver.mem_get_allocation_granularity)(
                    &mut phys_gran,
                    &alloc_prop,
                    sys::CU_MEM_ALLOC_GRANULARITY_MINIMUM,
                )
            },
            "cuMemGetAllocationGranularity",
        )
        .ok()?;
    if phys_gran == 0 {
        return None;
    }
    Some(lcm(mc_gran, phys_gran))
}

/// Establish a cross-process / multi-host MNNVL fabric [`SymmetricHeap`] using a CPU-side
/// host all-gather callback (zero GPU collective launches during setup).
///
/// When `requested_arena_bytes` is `Some(bytes)` (`bytes > 0`), materializes the multicast arena
/// immediately for `bytes` rounded up to granularity. When `None`, runs capability + granularity
/// consensus only (zero HBM allocated) so the caller can profile exact symmetric buffer demand and
/// materialize the arena via [`SymmetricHeap::materialize_fabric`].
pub(super) fn rendezvous_fabric_with_exchange(
    background: &Background,
    device: DeviceId,
    size: i32,
    rank: i32,
    exchange: &dyn Fn(&[u8]) -> Result<Vec<u8>>,
    requested_arena_bytes: Option<usize>,
    id: &UniqueId,
) -> Option<SymmetricHeap> {
    let size_usize = usize::try_from(size).ok()?;
    let transport = FabricTransport::Host {
        exchange,
        size: size_usize,
    };
    rendezvous_fabric(
        background,
        device,
        size,
        rank,
        &transport,
        id,
        requested_arena_bytes,
    )
}

/// Establish a cross-process / multi-host MNNVL fabric [`SymmetricHeap`] over an already-initialized
/// NCCL [`Communicator`] for `requested_arena_bytes` (`> 0`).
pub(super) fn rendezvous_fabric_over_nccl(
    background: &Background,
    comm: &Communicator,
    device: DeviceId,
    size: i32,
    rank: i32,
    requested_arena_bytes: usize,
    id: &UniqueId,
) -> Option<SymmetricHeap> {
    if requested_arena_bytes == 0 {
        return None;
    }
    let stream = Stream::with_least_priority(device).ok()?;
    let transport = FabricTransport::Nccl { comm, stream };
    rendezvous_fabric(
        background,
        device,
        size,
        rank,
        &transport,
        id,
        Some(requested_arena_bytes),
    )
}

/// Establish a cross-process / multi-host MNNVL fabric [`SymmetricHeap`] over `transport`.
///
/// All-or-nothing across all `size` ranks: if any rank lacks NVSwitch multicast or MNNVL fabric
/// handles, or if any setup step fails, every rank returns `None` cleanly and falls back to NCCL.
/// Unified in-process rendezvous tables for MNNVL fabric team setup, multicast handle binding,
/// and local bound-handle staging.
struct FabricRendezvous {
    team_init: LocalRendezvous<[u8; 128], (), FabricTeam>,
    multicast_bind: LocalRendezvous<
        [u8; 128],
        (DeviceId, i32, Option<OwnedAllocationHandle>),
        OwnedAllocationHandle,
    >,
    local_stage: LocalRendezvous<[u8; 128], BoundLocal, Mutex<Option<Vec<BoundLocal>>>>,
}

fn fabric_rendezvous() -> &'static FabricRendezvous {
    static RENDEZVOUS: LazyLock<FabricRendezvous> = LazyLock::new(|| FabricRendezvous {
        team_init: LocalRendezvous::new(),
        multicast_bind: LocalRendezvous::new(),
        local_stage: LocalRendezvous::new(),
    });
    &RENDEZVOUS
}

fn rendezvous_fabric(
    background: &Background,
    device: DeviceId,
    size: i32,
    rank: i32,
    transport: &FabricTransport<'_>,
    id: &UniqueId,
    requested_arena_bytes: Option<usize>,
) -> Option<SymmetricHeap> {
    let timeout = DEFAULT_RENDEZVOUS_TIMEOUT;
    let size_usize = usize::try_from(size).ok()?;
    let rank_usize = usize::try_from(rank).ok()?;
    if size_usize < 2 || rank_usize >= size_usize || requested_arena_bytes == Some(0) {
        return None;
    }
    let driver_res = driver().ok();

    // Phase 1: Exchange `(ok, local_gran, proc_tag)` across all ranks in explicit little-endian
    // wire order so heterogeneous hosts agree deterministically on fabric capability and granule
    // alignment without guessing any device-capacity-derived arena size.
    let my_tag = process_tag();
    let local_gran = driver_res.and_then(|d| probe_local_fabric(d, device, size_usize));
    let mut send_p1 = [0_u8; 24];
    send_p1[0..8].copy_from_slice(&(u64::from(local_gran.is_some())).to_le_bytes());
    send_p1[8..16].copy_from_slice(&(local_gran.unwrap_or(0) as u64).to_le_bytes());
    send_p1[16..24].copy_from_slice(&my_tag.to_le_bytes());

    let mut recv_p1 = vec![0_u8; size_usize * 24];
    transport
        .all_gather(background, &send_p1, &mut recv_p1)
        .ok()?;

    let mut global_gran = 1usize;
    let mut local_ranks = Vec::new();
    for r in 0..size_usize {
        let base = r * 24;
        let ok = u64::from_le_bytes(recv_p1[base..base + 8].try_into().ok()?);
        let g = u64::from_le_bytes(recv_p1[base + 8..base + 16].try_into().ok()?) as usize;
        let tag = u64::from_le_bytes(recv_p1[base + 16..base + 24].try_into().ok()?);
        if ok == 0 || g == 0 {
            return None;
        }
        global_gran = lcm(global_gran, g);
        if tag == my_tag {
            local_ranks.push(r);
        }
    }
    let local_idx = local_ranks.iter().position(|&r| r == rank_usize)?;
    let local_count = local_ranks.len();
    let driver = driver_res?;
    if !driver.supports_multicast() {
        return None;
    }

    let team =
        fabric_rendezvous()
            .team_init
            .gather(id.0, local_count, local_idx, (), timeout, |_| {
                Some(Arc::new(FabricTeam {
                    ranks: size_usize,
                    granularity: global_gran,
                    id: id.0,
                    local_count,
                    arena: OnceLock::new(),
                    carve_lock: Mutex::new(()),
                    state: Mutex::new(FabricState {
                        next_granule: 0,
                        free_ranges: Vec::new(),
                        clock: 0,
                        phys_handles: Vec::new(),
                        map: BTreeMap::new(),
                    }),
                }))
            });
    // Confirm every host completed its local `team_init` rendezvous before any host returns a
    // `SymmetricHeap` or enters `team.materialize` (whose collectives require all ranks).
    let team = agree_local_setup(
        background,
        transport,
        team.ok_or_else(|| Error::invalid("local fabric team rendezvous failed")),
        "fabric team rendezvous",
    )
    .ok()?;

    if let Some(req) = requested_arena_bytes
        && !matches!(
            team.materialize(background, device, rank_usize, local_idx, transport, req),
            Ok(true)
        )
    {
        return None;
    }

    let lender = Arc::new(Lender::keeping(Arc::clone(&team)));
    Some(SymmetricHeap::from_fabric(
        team, device, rank_usize, local_idx, lender,
    ))
}

/// Deterministic 64-bit FNV-1a digest over `(name, reservation, first_granule, granules)` entries
/// and `next_granule`, independent of process `RandomState`.
fn carved_layout_digest<'a>(
    entries: impl IntoIterator<Item = (&'a str, Reservation, usize, usize)>,
    next_granule: usize,
) -> u64 {
    const OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
    const PRIME: u64 = 0x0100_0000_01b3;

    let mut hash = OFFSET_BASIS;
    let mut mix = |bytes: &[u8]| {
        for &byte in bytes {
            hash ^= u64::from(byte);
            hash = hash.wrapping_mul(PRIME);
        }
    };

    for (name, reservation, first_granule, granules) in entries {
        mix(&(name.len() as u64).to_le_bytes());
        mix(name.as_bytes());
        mix(&(reservation.bytes as u64).to_le_bytes());
        mix(&(reservation.local_bytes as u64).to_le_bytes());
        match reservation.fill {
            Fill::Zero => {
                mix(&[0]);
                mix(&0_u32.to_le_bytes());
            }
            Fill::Bits16(bits) => {
                mix(&[1]);
                mix(&u32::from(bits).to_le_bytes());
            }
            Fill::Bits32(bits) => {
                mix(&[2]);
                mix(&bits.to_le_bytes());
            }
        }
        mix(&(first_granule as u64).to_le_bytes());
        mix(&(granules as u64).to_le_bytes());
    }
    mix(&(next_granule as u64).to_le_bytes());
    hash
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::sync::{Arc, Condvar, Mutex};

    use super::{
        FabricTransport, Fill, Reservation, alloc_granule_range, carved_layout_digest,
        free_granule_range,
    };
    use crate::Result;

    /// In-memory multi-thread all-gather for CPU verification of [`FabricTransport::Host`].
    struct MemoryExchange {
        size: usize,
        state: Mutex<MemoryExchangeState>,
        ready: Condvar,
    }

    struct MemoryExchangeState {
        round: usize,
        arrived: usize,
        slots: Vec<Vec<u8>>,
        last_completed: Vec<u8>,
    }

    impl MemoryExchange {
        fn new(size: usize) -> Arc<Self> {
            Arc::new(Self {
                size,
                state: Mutex::new(MemoryExchangeState {
                    round: 0,
                    arrived: 0,
                    slots: vec![Vec::new(); size],
                    last_completed: Vec::new(),
                }),
                ready: Condvar::new(),
            })
        }

        fn all_gather(&self, rank: usize, send: &[u8]) -> Result<Vec<u8>> {
            let mut state = self.state.lock().unwrap();
            let my_round = state.round;
            state.slots[rank] = send.to_vec();
            state.arrived += 1;
            if state.arrived == self.size {
                let mut gathered = Vec::with_capacity(send.len() * self.size);
                for slot in &state.slots {
                    gathered.extend_from_slice(slot);
                }
                state.last_completed = gathered.clone();
                state.arrived = 0;
                state.round += 1;
                self.ready.notify_all();
                Ok(gathered)
            } else {
                while state.round == my_round {
                    state = self.ready.wait(state).unwrap();
                }
                Ok(state.last_completed.clone())
            }
        }
    }

    #[test]
    fn host_transport_round_trips_all_gather_broadcast_and_min_reduce() {
        let size = 4usize;
        let shared = MemoryExchange::new(size);
        let handles: Vec<_> = (0..size)
            .map(|rank| {
                let shared = Arc::clone(&shared);
                crate::background::spawn_immediate(move |background| {
                    let exchange = |send: &[u8]| shared.all_gather(rank, send);
                    let transport = FabricTransport::Host {
                        exchange: &exchange,
                        size,
                    };

                    // Round 1: all_gather 4-byte rank records.
                    let send = (rank as u32 + 10).to_ne_bytes();
                    let mut recv = vec![0_u8; size * 4];
                    transport.all_gather(background, &send, &mut recv).unwrap();
                    for r in 0..size {
                        let got = u32::from_ne_bytes(recv[r * 4..(r + 1) * 4].try_into().unwrap());
                        assert_eq!(got, r as u32 + 10);
                    }

                    // Round 2: broadcast 8-byte payload from root = 2.
                    let mut bcast = if rank == 2 { *b"FABHNDLE" } else { [0_u8; 8] };
                    transport.broadcast(background, &mut bcast, 2).unwrap();
                    assert_eq!(&bcast, b"FABHNDLE");

                    // Round 3: all_reduce_min_u64 / all_reduce_max_u64 consensus.
                    let flag = if rank == 1 { 0 } else { 1 };
                    let min_flag = transport.all_reduce_min_u64(background, flag).unwrap();
                    assert_eq!(min_flag, 0);
                    let max_demand = transport
                        .all_reduce_max_u64(background, (rank as u64 + 1) * (4 << 20))
                        .unwrap();
                    assert_eq!(max_demand, (size as u64) * (4 << 20));
                })
            })
            .collect();

        for handle in handles {
            handle.join().unwrap();
        }
    }

    fn simulate_carve(requests: &[(&str, Reservation)], gran: usize) -> u64 {
        let mut next = 0usize;
        let mut map: BTreeMap<String, Vec<(Reservation, usize, usize)>> = BTreeMap::new();
        for &(name, reservation) in requests {
            let entries = map.entry(name.to_owned()).or_default();
            if entries.iter().any(|(res, _, _)| *res == reservation) {
                continue;
            }
            let granules = reservation.bytes.div_ceil(gran);
            entries.push((reservation, next, granules));
            next += granules;
        }
        carved_layout_digest(
            map.iter().flat_map(|(name, carved)| {
                carved
                    .iter()
                    .map(move |&(res, first, count)| (name.as_str(), res, first, count))
            }),
            next,
        )
    }

    #[test]
    fn layout_digest_detects_out_of_order_carving_and_matches_under_canonical_order() {
        let gran = 2 * 1024 * 1024;
        let ar = (
            "builtin-kernels/all_reduce",
            Reservation {
                bytes: 26 * 1024 * 1024 + 256,
                local_bytes: 512,
                fill: Fill::Zero,
            },
        );
        let ar_bt = (
            "builtin-kernels/all_reduce_bt",
            Reservation {
                bytes: 36 * 1024 * 1024,
                local_bytes: 512,
                fill: Fill::Bits16(0x8000),
            },
        );
        let argmax = (
            "builtin-kernels/all_reduce_argmax",
            Reservation {
                bytes: 4 * 1024 * 1024,
                local_bytes: 256,
                fill: Fill::Zero,
            },
        );

        let order_host_a = simulate_carve(&[ar, ar_bt, argmax], gran);
        let order_host_b = simulate_carve(&[argmax, ar, ar_bt], gran);
        assert_ne!(
            order_host_a, order_host_b,
            "swapped carving order must yield different arena granule digests"
        );

        // Canonical lexicographical sorting by `(name, reservation)` produces the exact same
        // granule offsets and digest regardless of which permutation each host discovered first.
        let mut sorted_a = vec![ar, ar_bt, argmax, ar];
        sorted_a.sort();
        sorted_a.dedup();
        let mut sorted_b = vec![argmax, ar_bt, ar, argmax];
        sorted_b.sort();
        sorted_b.dedup();
        assert_eq!(
            simulate_carve(&sorted_a, gran),
            simulate_carve(&sorted_b, gran)
        );
    }

    #[test]
    fn multicast_unbind_ranges_match_per_granule_binds() {
        let gran = 2 * 1024 * 1024;
        assert!(super::multicast_unbind_ranges(0, gran).is_empty());
        assert!(super::multicast_unbind_ranges(4, 0).is_empty());
        let unbinds = super::multicast_unbind_ranges(4, gran);
        assert_eq!(
            unbinds,
            vec![(0, gran), (gran, gran), (2 * gran, gran), (3 * gran, gran)]
        );
    }

    #[test]
    fn unmap_granule_ranges_match_per_granule_maps() {
        let gran = 2 * 1024 * 1024;
        let base = 0x7000_0000_u64;
        assert!(super::unmap_granule_ranges(base, 0, gran).is_empty());
        assert!(super::unmap_granule_ranges(base, 4, 0).is_empty());
        let unmaps = super::unmap_granule_ranges(base, 3, gran);
        assert_eq!(
            unmaps,
            vec![
                (base, gran),
                (base + gran as u64, gran),
                (base + (2 * gran) as u64, gran),
            ]
        );
    }

    #[test]
    fn resolve_phase3_exchange_preserves_local_quota_and_driver_errors_while_aborting_peers() {
        use super::{FABRIC_HANDLE_BYTES, resolve_phase3_exchange};
        use crate::Error;

        let ranks = 4usize;
        let num_granules = 2usize;
        let per_rank = 8 + num_granules * FABRIC_HANDLE_BYTES;
        let mut recv = vec![0_u8; ranks * per_rank];

        // Ranks 1, 2, 3 succeeded and populated fabric handles; rank 0 failed with `Error::Quota`.
        for r in 1..ranks {
            let base = r * per_rank;
            recv[base..base + 8].copy_from_slice(&1_u64.to_le_bytes());
            for g in 0..num_granules {
                let dst = base + 8 + g * FABRIC_HANDLE_BYTES;
                recv[dst..dst + FABRIC_HANDLE_BYTES].fill((r * 10 + g) as u8);
            }
        }

        // Failing rank 0 must preserve its exact `Error::Quota` variant verbatim.
        let r0_err = resolve_phase3_exchange::<()>(
            Err(Error::Quota("the sanitizer storage was refused".into())),
            &recv,
            ranks,
            num_granules,
        )
        .unwrap_err();
        assert!(
            matches!(r0_err, Error::Quota(ref msg) if msg.contains("the sanitizer storage was refused")),
            "expected preserved Error::Quota, got {r0_err:?}"
        );

        // Healthy peer rank 1 must abort cleanly naming the failed peer rank.
        let r1_err = resolve_phase3_exchange(
            Ok((1_usize, vec![[0_u8; FABRIC_HANDLE_BYTES]; num_granules])),
            &recv,
            ranks,
            num_granules,
        )
        .unwrap_err();
        assert!(
            r1_err
                .to_string()
                .contains("rank 0 failed to bind local fabric granules"),
            "expected peer abort message, got {r1_err:?}"
        );

        // When all ranks report `ok == 1`, exchange unpacks every rank's fabric handles.
        recv[0..8].copy_from_slice(&1_u64.to_le_bytes());
        recv[8..8 + FABRIC_HANDLE_BYTES].fill(0xAA);
        recv[8 + FABRIC_HANDLE_BYTES..8 + 2 * FABRIC_HANDLE_BYTES].fill(0xBB);
        let (bound, all_fabs) = resolve_phase3_exchange(
            Ok((42_usize, vec![[0_u8; FABRIC_HANDLE_BYTES]; num_granules])),
            &recv,
            ranks,
            num_granules,
        )
        .unwrap();
        assert_eq!(bound, 42);
        assert_eq!(all_fabs.len(), ranks);
        assert_eq!(all_fabs[0][0], [0xAA; FABRIC_HANDLE_BYTES]);
        assert_eq!(all_fabs[0][1], [0xBB; FABRIC_HANDLE_BYTES]);
        assert_eq!(all_fabs[3][1], [31_u8; FABRIC_HANDLE_BYTES]);
    }

    #[test]
    fn retire_superseded_reclaims_idle_incoming_replacement_and_preserves_live_buffers() {
        use std::sync::Weak;

        use super::{CarvedBuffer, FabricState};

        let live_marker = Arc::new(());
        let make_buf = |first: usize, granules: usize, made: u64, live: bool| CarvedBuffer {
            reservation: Reservation {
                bytes: granules * (2 << 20),
                local_bytes: 0,
                fill: Fill::Zero,
            },
            first_granule: first,
            granules,
            bytes: granules * (2 << 20),
            team: 0,
            locals: Vec::new(),
            marks: vec![if live {
                Arc::downgrade(&live_marker)
            } else {
                Weak::new()
            }],
            made,
            used: made,
        };

        let mut state = FabricState {
            next_granule: 12,
            free_ranges: Vec::new(),
            clock: 3,
            phys_handles: Vec::new(),
            map: BTreeMap::from([
                ("all_reduce".to_owned(), vec![make_buf(0, 4, 1, false)]),
                (
                    "other".to_owned(),
                    vec![make_buf(4, 3, 1, false), make_buf(7, 5, 2, false)],
                ),
            ]),
        };

        // Replacing `"all_reduce"` retires its sole idle buffer AND older superseded `"other"`,
        // while keeping `"other"`'s newest buffer intact.
        let retired = state.retire_superseded("all_reduce");
        assert_eq!(retired.len(), 2);
        assert!(state.map["all_reduce"].is_empty());
        assert_eq!(state.map["other"].len(), 1);
        assert_eq!(state.map["other"][0].first_granule, 7);
        assert_eq!(state.free_ranges, vec![(0, 7)]);

        // A live (non-idle) buffer of the incoming name is never retired.
        state
            .map
            .get_mut("all_reduce")
            .unwrap()
            .push(make_buf(0, 4, 3, true));
        let retired2 = state.retire_superseded("all_reduce");
        assert!(retired2.is_empty());
        assert_eq!(state.map["all_reduce"].len(), 1);
        drop(live_marker);
    }

    #[test]
    fn granule_free_list_coalesces_adjacent_retired_spans_and_allocates_lowest_fit() {
        let mut free = Vec::new();
        free_granule_range(&mut free, 10, 4);
        free_granule_range(&mut free, 2, 3);
        free_granule_range(&mut free, 5, 5);
        // [2, 5) + [5, 10) + [10, 14) must coalesce into one contiguous [2, 14) span.
        assert_eq!(free, vec![(2, 12)]);

        // Lowest-offset first-fit splits from the front.
        assert_eq!(alloc_granule_range(&mut free, 4), Some(2));
        assert_eq!(free, vec![(6, 8)]);
        assert_eq!(alloc_granule_range(&mut free, 9), None);
        assert_eq!(alloc_granule_range(&mut free, 8), Some(6));
        assert!(free.is_empty());
    }

    #[test]
    fn agree_local_setup_aborts_all_ranks_when_one_rank_fails_before_collective() {
        let size = 4usize;
        let shared = MemoryExchange::new(size);
        let handles: Vec<_> = (0..size)
            .map(|rank| {
                let shared = Arc::clone(&shared);
                crate::background::spawn_immediate(move |background| {
                    let exchange = |send: &[u8]| shared.all_gather(rank, send);
                    let transport = FabricTransport::Host {
                        exchange: &exchange,
                        size,
                    };
                    let local: Result<usize> = if rank == 2 {
                        Err(crate::Error::invalid("rank 2 lacks multicast support"))
                    } else {
                        Ok(rank + 100)
                    };
                    super::agree_local_setup(
                        background,
                        &transport,
                        local,
                        "fabric multicast local setup",
                    )
                })
            })
            .collect();

        let results: Vec<_> = handles.into_iter().map(|h| h.join().unwrap()).collect();
        for (rank, res) in results.into_iter().enumerate() {
            let err = res.expect_err("all ranks must abort cleanly when one rank fails setup");
            if rank == 2 {
                assert!(
                    err.to_string().contains("rank 2 lacks multicast support"),
                    "failing rank must preserve its exact error: {err}"
                );
            } else {
                assert!(
                    err.to_string().contains("failed on at least one peer rank"),
                    "healthy peer rank must report peer setup failure: {err}"
                );
            }
        }
    }
}
