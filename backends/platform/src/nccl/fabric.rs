//! Cross-process and multi-host NVSwitch multicast symmetric buffers (`CU_MEM_HANDLE_TYPE_FABRIC`).
//!
//! When a communicator spans processes or hosts joined by an MNNVL fabric domain (e.g. multi-tray
//! GB200 NVLink domains with IMEX active), [`rendezvous_fabric`] establishes one shared multicast
//! fabric arena during [`super::Communicator::init_with_exchange`] (over CPU/TCP [`HostExchange`],
//! launching zero GPU collectives on co-resident serving devices) or standalone
//! [`super::Communicator::init`]:
//!
//! 1. All ranks exchange local capability, granularity, and a per-process identity tag (`all_gather`)
//!    to agree all-or-nothing on fabric multicast and group local GPUs sharing a process.
//! 2. Rank 0 creates one `CU_MEM_HANDLE_TYPE_FABRIC` multicast object (`ARENA_BYTES`, rounded up
//!    to `N` whole granules), exports its 64-byte fabric handle, and broadcasts it. Each process
//!    imports the multicast handle once and adds every local device (`cuMulticastAddDevice`),
//!    followed by a global barrier so all devices join before any rank binds physical memory.
//! 3. Each rank allocates `N` independent granule-sized (`gran`, 2 MiB on GB200)
//!    `CU_MEM_HANDLE_TYPE_FABRIC` physical handles, binds granule `g` at offset `g * gran` onto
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
use std::time::Duration;

use super::multicast::{
    Fill, NOMINAL_BYTES, Reservation, SymmetricHeap, SymmetricWindow, fill_device_memory, lcm,
    map_and_grant_at,
};
use super::rendezvous::{DEFAULT_RENDEZVOUS_TIMEOUT, LocalRendezvous};
use super::{Communicator, DataType, HostExchange, ReduceOp, UniqueId};
use crate::driver::{
    CU_MULTICAST_GRANULARITY_MINIMUM, CuMulticastObjectProp, Driver, driver, in_context,
};
use crate::memory::copy::{copy_from_host, copy_to_host, memset_d8};
use crate::memory::private::{self, NvmlPresence, PrivateAllocation, PrivateReservation};
use crate::memory::vmm::{OwnedAllocationHandle, ReservedAddress, VirtualRange};
use crate::sys::cuda as sys;
use crate::{
    DeviceAttribute, DeviceId, DevicePtr, DeviceRange, Error, Lease, Lender, Point, PrimaryContext,
    Result, Stream, lock, reclaim,
};

/// Default per-rank MNNVL fabric multicast arena extent (384 MiB = 192 × 2 MiB granules): covers
/// all built-in and model symmetric collective buffers plus zero-barrier 3-ring peer-unicast
/// Lamport 2-shot rings (`<= 120 MiB`) with spare granules for hot updates while using < 0.2% of HBM.
const DEFAULT_ARENA_BYTES: usize = 384 * 1024 * 1024;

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

/// Number of granules processed per `enter_background()` + `lock_device_window()` chunk during
/// Phase 3a fabric arena allocation and temporary zeroing map so co-resident serving epochs
/// interleave collective launches without stalls.
const FABRIC_SETUP_CHUNK: usize = 4;

/// Maximum individually-mapped granules coalesced into one `cuMemUnmap` call under `driver_gate`
/// (4 × 2 MiB = 8 MiB) for per-granule `cuMemMap` ranges (`carved.team`, `init_uc`), bounding each
/// cross-GPU MNNVL fabric TLB shootdown so live collective launches interleave cleanly without
/// ~90 ms stalls.
///
/// Single-call `cuMemMap` ranges (`mc_base`) are always unmapped whole-range (per CUDA's
/// no-partial-unmap contract), and per-granule `cuMulticastBindMem` bindings are always unbound
/// 1:1 per granule (`(g * gran, gran)`, per `cuMulticastUnbind`'s exact offset/size contract).
const UNMAP_CHUNK_GRANULES: usize = 4;

/// Number of `cuMemRelease` calls batched per `driver_gate` entry during fabric arena teardown.
const RELEASE_BATCH_HANDLES: usize = 2;

/// Export a 64-byte `CUmemFabricHandle` for `handle` (either a multicast object or a physical
/// allocation created with `CU_MEM_HANDLE_TYPE_FABRIC`).
fn export_fabric(driver: &Driver, handle: u64) -> Result<[u8; FABRIC_HANDLE_BYTES]> {
    let mut bytes = [0_u8; FABRIC_HANDLE_BYTES];
    let _op = VirtualRange::enter_vmm_op("cuMemExportToShareableHandle");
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
    driver: &Driver,
    bytes: &[u8; FABRIC_HANDLE_BYTES],
) -> Result<OwnedAllocationHandle> {
    let mut raw = 0_u64;
    let _gate = crate::driver_gate::enter_driver_op("cuMemImportFromShareableHandle");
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
/// Splits `granules` contiguous `gran`-byte mappings starting at `base` into coalesced
/// `(addr, bytes)` chunks of at most `max_chunk_granules` granules each.
fn unmap_chunk_runs(
    base: u64,
    granules: usize,
    gran: usize,
    max_chunk_granules: usize,
) -> Vec<(u64, usize)> {
    if granules == 0 || gran == 0 {
        return Vec::new();
    }
    let step = max_chunk_granules.max(1);
    let mut runs = Vec::with_capacity(granules.div_ceil(step));
    let mut done = 0usize;
    while done < granules {
        let count = (granules - done).min(step);
        runs.push((base + (done * gran) as u64, count * gran));
        done += count;
    }
    runs
}

/// Control-plane transport used by [`rendezvous_fabric`] to exchange small metadata, 64-byte
/// `CUmemFabricHandle` descriptors, and all-or-nothing consensus flags across ranks.
///
/// Engine callers supply [`Self::Host`], which runs purely over CPU/TCP sockets with zero GPU
/// collective launches on co-resident serving devices. Standalone [`Communicator::init`] callers
/// without a host socket mesh fall back to [`Self::Nccl`].
enum FabricTransport<'a> {
    Host {
        exchange: &'a dyn HostExchange,
        size: usize,
    },
    Nccl {
        comm: &'a Communicator,
        stream: Stream,
    },
}

impl FabricTransport<'_> {
    fn all_gather(&self, send: &[u8], recv: &mut [u8]) -> Result<()> {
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
                let gathered = exchange.all_gather(send)?;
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
                let d_send = private::allocate(device, send.len())?;
                let d_recv = private::allocate(device, recv.len())?;
                let send_lease = d_send.lease();
                let recv_lease = d_recv.lease();
                let issued = copy_from_host(&send_lease, send, stream)?;
                comm.all_gather(
                    stream,
                    &send_lease,
                    &recv_lease,
                    send.len(),
                    DataType::Uint8,
                )?;
                copy_to_host(recv, &recv_lease, stream)?;
                drop(issued);
                Ok(())
            }
        }
    }

    fn broadcast(&self, buf: &mut [u8], root: usize) -> Result<()> {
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
                let gathered = exchange.all_gather(buf)?;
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
                let d_buf = private::allocate(device, buf.len())?;
                let lease = d_buf.lease();
                let issued = copy_from_host(&lease, buf, stream)?;
                comm.broadcast(stream, &lease, &lease, buf.len(), DataType::Uint8, root_i32)?;
                copy_to_host(buf, &lease, stream)?;
                drop(issued);
                Ok(())
            }
        }
    }

    fn all_reduce_min_u64(&self, value: u64) -> Result<u64> {
        match self {
            Self::Host { exchange, size } => {
                let expected = size_of::<u64>() * *size;
                let gathered = exchange.all_gather(&value.to_le_bytes())?;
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
                let d_buf = private::allocate(device, size_of::<u64>())?;
                let lease = d_buf.lease();
                let issued = copy_from_host(&lease, &value.to_ne_bytes(), stream)?;
                comm.all_reduce(stream, &lease, &lease, 1, DataType::Uint64, ReduceOp::Min)?;
                let mut out = [0_u8; size_of::<u64>()];
                copy_to_host(&mut out, &lease, stream)?;
                drop(issued);
                Ok(u64::from_ne_bytes(out))
            }
        }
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

/// Queues bounded-chunk teardown of retired `CarvedBuffer` team VAs (without releasing the
/// arena's persistent physical granule handles).
fn defer_retired_carved(
    first_ctx: Option<PrimaryContext>,
    ranks: usize,
    gran: usize,
    retired: Vec<CarvedBuffer>,
) {
    if retired.is_empty() || reclaim::discarding() {
        return;
    }
    reclaim::defer(move || {
        if reclaim::discarding() {
            return Ok(());
        }
        let driver = driver()?;
        let mut result = Ok(());
        for carved in retired {
            if reclaim::discarding() {
                return result;
            }
            let total_granules = ranks * carved.granules;
            let runs = unmap_chunk_runs(carved.team, total_granules, gran, UNMAP_CHUNK_GRANULES);
            let step = |driver: &'static Driver| {
                let mut local = Ok(());
                let run_count = runs.len();
                for (run_idx, (addr, bytes)) in runs.into_iter().enumerate() {
                    if reclaim::discarding() {
                        return local;
                    }
                    {
                        let _op = VirtualRange::enter_vmm_op("cuMemUnmap");
                        // SAFETY: `[addr, addr + bytes)` is a contiguous mapped run inside
                        // `carved.team`.
                        local = local.and(
                            driver.check(unsafe { driver.mem_unmap(addr, bytes) }, "cuMemUnmap"),
                        );
                    }
                    if run_idx + 1 < run_count {
                        std::thread::yield_now();
                    }
                }
                if !reclaim::discarding() {
                    let _op = VirtualRange::enter_vmm_op("cuMemAddressFree");
                    // SAFETY: all slices of `carved.team` were unmapped above.
                    local = local.and(driver.check(
                        unsafe { driver.mem_address_free(carved.team, ranks * carved.bytes) },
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

    /// Retires superseded idle buffers (matching `multicast::Buffers::retire`) and returns their
    /// `CarvedBuffer`s for deferred VA teardown while inserting their granule ranges into
    /// `free_ranges`.
    fn retire_superseded(&mut self) -> Vec<CarvedBuffer> {
        let mut all_retired = Vec::new();
        for buffers in self.map.values_mut() {
            let Some(newest) = buffers.iter().map(|c| c.made).max() else {
                continue;
            };
            let (retired, kept): (Vec<CarvedBuffer>, Vec<CarvedBuffer>) = std::mem::take(buffers)
                .into_iter()
                .partition(|c| c.made < newest && c.used < newest && c.idle());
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

/// Process-shared MNNVL fabric multicast arena backing all local ranks of a multi-process
/// communicator.
pub(super) struct FabricTeam {
    ranks: usize,
    granularity: usize,
    num_granules: usize,
    arena_bytes: usize,
    /// Multicast object handle owned by this process (created on rank 0 or imported via fabric);
    /// kept alive in an `Arc<OwnedAllocationHandle>` and dropped last inside `reclaim::defer`.
    mc_handle: Option<Arc<OwnedAllocationHandle>>,
    /// Exported 64-byte fabric handles for remote ranks (`[ranks][num_granules]`), imported lazily
    /// when granules are carved into a symmetric buffer.
    remote_fabrics: Vec<Vec<[u8; FABRIC_HANDLE_BYTES]>>,
    /// Local ranks belonging to this OS process, sorted by global rank.
    local_slices: Vec<LocalSlice>,
    /// Read-write access descriptors for every local device in this process.
    local_access: Vec<sys::CUmemAccessDesc>,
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

    pub(super) fn extent(&self, bytes: usize) -> Result<usize> {
        if bytes == 0 {
            return Err(Error::invalid("a symmetric buffer of no bytes"));
        }
        bytes
            .checked_next_multiple_of(self.granularity)
            .ok_or_else(|| Error::invalid(format!("a symmetric buffer of {bytes} bytes overflows")))
    }

    pub(super) fn reserve(
        &self,
        name: &str,
        reservation: Reservation,
        rank: usize,
        local_idx: usize,
        lender: &Lender,
    ) -> Result<SymmetricWindow> {
        {
            let mut state = lock(&self.state);
            if let Some(carved) = state.find_mut(name, &reservation) {
                return Ok(self.window(carved, rank, local_idx, lender));
            }
        }

        let _carving = lock(&self.carve_lock);
        {
            let mut state = lock(&self.state);
            if let Some(carved) = state.find_mut(name, &reservation) {
                return Ok(self.window(carved, rank, local_idx, lender));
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
                if end <= self.num_granules {
                    let first = state.next_granule;
                    state.next_granule = end;
                    return Some((first, false));
                }
                None
            };

            let initial = {
                let mut state = lock(&self.state);
                if let Some(carved) = state.find_mut(name, &reservation) {
                    return Ok(self.window(carved, rank, local_idx, lender));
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
                    reclaim::flush()?;
                    let (retired, checked_out) = {
                        let mut state = lock(&self.state);
                        if let Some(carved) = state.find_mut(name, &reservation) {
                            return Ok(self.window(carved, rank, local_idx, lender));
                        }
                        let retired = state.retire_superseded();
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
                    let first_ctx = self.local_slices.first().map(|s| s.context.clone());
                    defer_retired_carved(first_ctx, self.ranks, self.granularity, retired);
                    checked_out.ok_or_else(|| {
                        Error::invalid(format!(
                            "symmetric buffer `{name}` ({reservation}: {bytes} bytes) exceeds the \
                             {}-byte fabric multicast arena",
                            self.arena_bytes
                        ))
                    })?
                }
            }
        };

        // Run all CUDA VMM imports, mappings, fills, and local allocations OUTSIDE `self.state`.
        let carved_res = self.carve_unlocked(
            snapshot_handles,
            first_granule,
            granules,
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
                let window = self.window(&mut carved, rank, local_idx, lender);
                state.map.entry(name.to_owned()).or_default().push(carved);
                Ok(window)
            }
            Err((err, newly_imported)) => {
                // Keep any validly imported remote fabric handles cached for future carves and
                // return the uncommitted granule range back to `state`.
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
    /// this fabric arena. Two hosts sharing one fabric communicator agree on this digest if and
    /// only if every carved buffer maps to the exact same arena granules.
    pub(super) fn layout_digest(&self) -> u64 {
        let state = lock(&self.state);
        carved_layout_digest(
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
        )
    }

    pub(super) fn reserved(
        &self,
        name: &str,
        reservation: Reservation,
        rank: usize,
        local_idx: usize,
        lender: &Lender,
    ) -> Option<SymmetricWindow> {
        let mut state = lock(&self.state);
        let carved = state.find_mut(name, &reservation)?;
        Some(self.window(carved, rank, local_idx, lender))
    }

    /// Carves `[first_granule .. first_granule + granules)` OUTSIDE `self.state`, returning any
    /// newly imported remote fabric handles on both `Ok` and `Err` so they are never leaked.
    fn carve_unlocked(
        &self,
        mut handles: Vec<Vec<u64>>,
        first_granule: usize,
        granules: usize,
        reused: bool,
        reservation: Reservation,
    ) -> std::result::Result<(CarvedBuffer, ImportedGranules), (Error, ImportedGranules)> {
        let gran = self.granularity;
        let bytes = granules * gran;
        let Some(team_bytes) = bytes.checked_mul(self.ranks) else {
            return Err((
                Error::invalid("fabric symmetric team range size overflow"),
                Vec::new(),
            ));
        };
        let first_ctx = self.local_slices[0].context.raw();
        let mut newly_imported: Vec<(usize, usize, OwnedAllocationHandle)> = Vec::new();

        // Lazily import any remote rank's fabric handles needed for `[first_granule .. end)`.
        let import_res = in_context(first_ctx, |driver| {
            let _background = crate::driver_gate::enter_background("fabric_vmm_setup");
            for (r, (rank_handles, rank_fabrics)) in handles
                .iter_mut()
                .zip(&self.remote_fabrics)
                .take(self.ranks)
                .enumerate()
            {
                for (j, handle) in rank_handles.iter_mut().enumerate() {
                    if *handle == 0 {
                        let g = first_granule + j;
                        let imported = import_fabric(driver, &rank_fabrics[g])?;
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
            let _background = crate::driver_gate::enter_background("fabric_vmm_setup");
            ReservedAddress::reserve(driver, team_bytes, gran)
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
                for chunk_start in (0..rank_handles.len()).step_by(FABRIC_SETUP_CHUNK) {
                    let chunk_end = (chunk_start + FABRIC_SETUP_CHUNK).min(rank_handles.len());
                    {
                        let _background = crate::driver_gate::enter_background("fabric_vmm_setup");
                        for (j, &handle) in rank_handles
                            .iter()
                            .enumerate()
                            .take(chunk_end)
                            .skip(chunk_start)
                        {
                            let addr = team + (r * bytes + j * gran) as u64;
                            map_and_grant_at(driver, addr, gran, 0, handle, &self.local_access)?;
                            mapped_addrs.push(addr);
                        }
                    }
                    if chunk_end < rank_handles.len() {
                        std::thread::yield_now();
                    }
                }
            }
            Ok(())
        });
        let unmap_all = |addrs: &[u64]| {
            let _ = in_context(first_ctx, |driver| {
                for (idx, &addr) in addrs.iter().enumerate() {
                    {
                        let _op = VirtualRange::enter_vmm_op("cuMemUnmap");
                        // SAFETY: every address in `addrs` was mapped for `gran` bytes above.
                        let _ = unsafe { driver.mem_unmap(addr, gran) };
                    }
                    if idx + 1 < addrs.len() {
                        std::thread::yield_now();
                    }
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
        // `rendezvous_fabric`. Non-zero fills and any granules recycled from `free_ranges` are
        // filled here on each local rank's own slice.
        if reused || reservation.fill != Fill::Zero {
            for slice in &self.local_slices {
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

        let mut locals = Vec::with_capacity(self.local_slices.len());
        for slice in &self.local_slices {
            if reservation.local_bytes == 0 {
                locals.push(None);
                continue;
            }
            let alloc_res = (|| -> Result<PrivateAllocation> {
                let local = private::allocate(slice.device, reservation.local_bytes)?;
                let stream = Stream::with_least_priority(slice.device)?;
                // SAFETY: fresh allocation exclusively owned by this buffer.
                unsafe { memset_d8(local.address(), 0, reservation.local_bytes, &stream)? };
                Point::record_blocking(&stream)?.wait()?;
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
                marks: self.local_slices.iter().map(|_| Weak::new()).collect(),
                made: 0,
                used: 0,
            },
            newly_imported,
        ))
    }

    fn window(
        &self,
        carved: &mut CarvedBuffer,
        rank: usize,
        local_idx: usize,
        lender: &Lender,
    ) -> SymmetricWindow {
        let local_slice = &self.local_slices[local_idx];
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
        let Some(mc_handle) = self.mc_handle.take() else {
            return;
        };
        let ranks = self.ranks;
        let gran = self.granularity;
        let num_granules = self.num_granules;
        let arena_bytes = self.arena_bytes;
        let local_slices = std::mem::take(&mut self.local_slices);
        let (phys_handles, buffers) = {
            let mut state = lock(&self.state);
            (
                std::mem::take(&mut state.phys_handles),
                std::mem::take(&mut state.map),
            )
        };

        reclaim::defer(move || {
            if reclaim::discarding() {
                return Ok(());
            }
            let driver = driver()?;
            let mut result = Ok(());
            let first_ctx = local_slices.first().map(|s| s.context.raw());

            // 1. Unmap every carved buffer's contiguous `peers` range in bounded 8 MiB chunks
            // serialized through `VMM_DRIVER_LOCK` + `driver_gate` (never `BACKGROUND_LANE`), then
            // free its virtual address reservation.
            for carved in buffers.into_values().flatten() {
                if reclaim::discarding() {
                    return result;
                }
                let total_granules = ranks * carved.granules;
                let runs =
                    unmap_chunk_runs(carved.team, total_granules, gran, UNMAP_CHUNK_GRANULES);
                let step = |driver: &'static Driver| {
                    let mut local = Ok(());
                    let run_count = runs.len();
                    for (run_idx, (addr, bytes)) in runs.into_iter().enumerate() {
                        if reclaim::discarding() {
                            return local;
                        }
                        {
                            let _op = VirtualRange::enter_vmm_op("cuMemUnmap");
                            // SAFETY: `[addr, addr + bytes)` is a contiguous mapped run inside
                            // `carved.team` mapped in `carve_unlocked`.
                            local = local.and(
                                driver
                                    .check(unsafe { driver.mem_unmap(addr, bytes) }, "cuMemUnmap"),
                            );
                        }
                        if run_idx + 1 < run_count {
                            std::thread::yield_now();
                        }
                    }
                    if !reclaim::discarding() {
                        let _op = VirtualRange::enter_vmm_op("cuMemAddressFree");
                        // SAFETY: all slices of `carved.team` were unmapped above.
                        local = local.and(driver.check(
                            unsafe { driver.mem_address_free(carved.team, ranks * carved.bytes) },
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
                            let _op = VirtualRange::enter_vmm_op("cuMemUnmap");
                            // SAFETY: `mc_base` was mapped whole-range for `arena_bytes` in
                            // Phase 3a (`cuMemUnmap` requires exact whole-mapping match).
                            local = local.and(driver.check(
                                unsafe { driver.mem_unmap(slice.mc_base, arena_bytes) },
                                "cuMemUnmap",
                            ));
                        }
                        if !reclaim::discarding() {
                            std::thread::yield_now();
                            let _op = VirtualRange::enter_vmm_op("cuMemAddressFree");
                            // SAFETY: `mc_base` was reserved for `arena_bytes`.
                            local = local.and(driver.check(
                                unsafe { driver.mem_address_free(slice.mc_base, arena_bytes) },
                                "cuMemAddressFree",
                            ));
                        }
                    }
                    let unbind_ranges = multicast_unbind_ranges(num_granules, gran);
                    let unbind_count = unbind_ranges.len();
                    for (idx, (offset, bytes)) in unbind_ranges.into_iter().enumerate() {
                        if reclaim::discarding() {
                            return local;
                        }
                        {
                            let _op = VirtualRange::enter_vmm_op("cuMulticastUnbind");
                            // SAFETY: Phase 3a bound granule `idx` at exact `(offset, bytes)` onto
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
                        if idx + 1 < unbind_count {
                            std::thread::yield_now();
                        }
                    }
                    local
                });
                result = result.and(step);
            }

            // 3. Release all physical handles (local + imported remote references) in bounded
            // batches under `VMM_DRIVER_LOCK` + `driver_gate::enter_driver_op` (never
            // `BACKGROUND_LANE` so teardown cannot deadlock against allocators), then drop
            // `mc_handle` so `OwnedAllocationHandle::drop` releases it after every unbind.
            if !reclaim::discarding() {
                let all_handles: Vec<u64> = phys_handles
                    .into_iter()
                    .flatten()
                    .filter(|&handle| handle != 0)
                    .collect();
                let release_all = |driver: &'static Driver| {
                    let mut local = Ok(());
                    let chunks = all_handles.chunks(RELEASE_BATCH_HANDLES);
                    let chunk_count = chunks.len();
                    for (chunk_idx, chunk) in chunks.enumerate() {
                        if reclaim::discarding() {
                            return local;
                        }
                        {
                            let _op = VirtualRange::enter_vmm_op("cuMemRelease");
                            for &handle in chunk {
                                // SAFETY: owned by this process and unbound/unmapped above.
                                local =
                                    local.and(driver.check(
                                        unsafe { driver.mem_release(handle) },
                                        "cuMemRelease",
                                    ));
                            }
                        }
                        if chunk_idx + 1 < chunk_count {
                            std::thread::yield_now();
                        }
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
        if reclaim::discarding() {
            return;
        }
        let _ = in_context(self.context.raw(), |driver| {
            if self.mc_base != 0 {
                {
                    let _op = VirtualRange::enter_vmm_op("cuMemUnmap");
                    // SAFETY: `mc_base` was mapped whole-range for `arena_bytes` in Phase 3a.
                    let _ = unsafe { driver.mem_unmap(self.mc_base, self.arena_bytes) };
                }
                std::thread::yield_now();
                {
                    let _op = VirtualRange::enter_vmm_op("cuMemAddressFree");
                    // SAFETY: `mc_base` was reserved for `arena_bytes`.
                    let _ = unsafe { driver.mem_address_free(self.mc_base, self.arena_bytes) };
                }
                self.mc_base = 0;
            }
            if self.bound_granules > 0 {
                let unbind_ranges = multicast_unbind_ranges(self.bound_granules, self.gran);
                let unbind_count = unbind_ranges.len();
                for (idx, (offset, bytes)) in unbind_ranges.into_iter().enumerate() {
                    {
                        let _op = VirtualRange::enter_vmm_op("cuMulticastUnbind");
                        // SAFETY: granule `idx` was bound at exact `(offset, bytes)` onto
                        // `mc_handle` in Phase 3a.
                        let _ = unsafe {
                            driver.multicast_unbind(
                                self.mc_handle.raw(),
                                self.dev_handle,
                                offset,
                                bytes,
                            )
                        };
                    }
                    if idx + 1 < unbind_count {
                        std::thread::yield_now();
                    }
                }
                self.bound_granules = 0;
            }
            Ok(())
        });
        // `self.phys` drops here after unbind.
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
/// [`HostExchange`] transport (zero GPU collective launches during setup).
pub(super) fn rendezvous_fabric_with_exchange(
    device: DeviceId,
    size: i32,
    rank: i32,
    exchange: &dyn HostExchange,
    id: &UniqueId,
) -> Option<SymmetricHeap> {
    let size_usize = usize::try_from(size).ok()?;
    let transport = FabricTransport::Host {
        exchange,
        size: size_usize,
    };
    rendezvous_fabric(
        device,
        size,
        rank,
        &transport,
        id,
        DEFAULT_ARENA_BYTES,
        DEFAULT_RENDEZVOUS_TIMEOUT,
    )
}

/// Establish a cross-process / multi-host MNNVL fabric [`SymmetricHeap`] over an already-initialized
/// NCCL [`Communicator`] (used only by standalone [`Communicator::init`] callers without a host
/// socket exchange).
pub(super) fn rendezvous_fabric_over_nccl(
    comm: &Communicator,
    device: DeviceId,
    size: i32,
    rank: i32,
    id: &UniqueId,
) -> Option<SymmetricHeap> {
    let stream = Stream::with_least_priority(device).ok()?;
    let transport = FabricTransport::Nccl { comm, stream };
    rendezvous_fabric(
        device,
        size,
        rank,
        &transport,
        id,
        DEFAULT_ARENA_BYTES,
        DEFAULT_RENDEZVOUS_TIMEOUT,
    )
}

/// Establish a cross-process / multi-host MNNVL fabric [`SymmetricHeap`] over `transport`.
///
/// All-or-nothing across all `size` ranks: if any rank lacks NVSwitch multicast or MNNVL fabric
/// handles, or if any setup step fails, every rank returns `None` cleanly and falls back to NCCL.
///
/// Heavy local CUDA RM/VMM/multicast operations are serialized through
/// [`crate::driver_gate::enter_background`] in small chunks and never held across any cross-host
/// `transport` call, keeping co-resident serving epochs free of both deadlocks and long stalls.
fn rendezvous_fabric(
    device: DeviceId,
    size: i32,
    rank: i32,
    transport: &FabricTransport<'_>,
    id: &UniqueId,
    requested_arena_bytes: usize,
    timeout: Duration,
) -> Option<SymmetricHeap> {
    type McGatherItem = (DeviceId, i32, Option<OwnedAllocationHandle>);
    static PHASE2C_GATHER: LazyLock<
        LocalRendezvous<[u8; 128], McGatherItem, OwnedAllocationHandle>,
    > = LazyLock::new(LocalRendezvous::new);
    static PHASE4A_GATHER: LazyLock<LocalRendezvous<[u8; 128], BoundLocal, FabricTeam>> =
        LazyLock::new(LocalRendezvous::new);

    let size_usize = usize::try_from(size).ok()?;
    let rank_usize = usize::try_from(rank).ok()?;
    if size_usize < 2 || rank_usize >= size_usize || requested_arena_bytes == 0 {
        return None;
    }
    let driver_res = driver().ok();

    // Phase 1: Exchange `(ok, local_gran, proc_tag)` across all ranks in explicit little-endian
    // wire order so heterogeneous hosts never misinterpret metadata.
    let my_tag = process_tag();
    let local_gran = driver_res.and_then(|d| probe_local_fabric(d, device, size_usize));
    let mut send_p1 = [0_u8; 24];
    send_p1[0..8].copy_from_slice(&(u64::from(local_gran.is_some())).to_le_bytes());
    send_p1[8..16].copy_from_slice(&(local_gran.unwrap_or(0) as u64).to_le_bytes());
    send_p1[16..24].copy_from_slice(&my_tag.to_le_bytes());

    let mut recv_p1 = vec![0_u8; size_usize * 24];
    transport.all_gather(&send_p1, &mut recv_p1).ok()?;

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
    let arena_bytes = requested_arena_bytes.checked_next_multiple_of(global_gran)?;
    let num_granules = arena_bytes / global_gran;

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
            let _background = crate::driver_gate::enter_background("multicast_vmm");
            let mut raw = 0_u64;
            {
                let _gate = crate::driver_gate::enter_driver_op("cuMulticastCreate");
                driver.check(
                    // SAFETY: `prop` is valid for CUDA 13 `cuMulticastCreate`.
                    unsafe { driver.multicast_create(&mut raw, &prop) },
                    "cuMulticastCreate",
                )?;
            }
            // SAFETY: fresh multicast object owned here.
            let owned = unsafe { OwnedAllocationHandle::from_raw(raw) };
            let fabric = export_fabric(driver, owned.raw())?;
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

    transport.broadcast(&mut mc_bcast, 0).ok()?;
    let mc_ok = u64::from_le_bytes(mc_bcast[0..8].try_into().ok()?);
    if mc_ok == 0 {
        return None;
    }
    let mc_fabric: [u8; FABRIC_HANDLE_BYTES] = mc_bcast[8..].try_into().ok()?;

    // Phase 2c: Within each process, import `mc_handle` once (or take rank 0's) and add every
    // local device (`cuMulticastAddDevice`).
    let dev_handle = device.handle().ok()?;
    let shared_mc = PHASE2C_GATHER.gather(
        id.0,
        local_count,
        local_idx,
        (device, dev_handle, rank0_mc),
        timeout,
        |entries| {
            // Reject duplicate physical devices within one process.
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
                None => {
                    let _background = crate::driver_gate::enter_background("multicast_vmm");
                    import_fabric(driver, &mc_fabric).ok()?
                }
            };
            for &dh in &dev_handles {
                let _background = crate::driver_gate::enter_background("multicast_vmm");
                let _gate = crate::driver_gate::enter_driver_op("cuMulticastAddDevice");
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

    // Phase 2d: Global barrier confirming every device across all hosts joined `mc_handle` before
    // any rank calls `cuMulticastBindMem`.
    let add_ok = transport
        .all_reduce_min_u64(u64::from(shared_mc.is_some()))
        .ok()?;
    if add_ok == 0 {
        return None;
    }
    let shared_mc = shared_mc?;

    // Phase 3a: Each rank allocates `num_granules` fabric-exportable granules, exports their
    // 64-byte fabric handles BEFORE binding onto `mc_handle` (so an export failure never releases
    // a still-bound granule), binds each granule at `g * global_gran`, maps its multicast view,
    // and zeroes all granules.
    let local_bound: Option<(BoundLocal, Vec<[u8; FABRIC_HANDLE_BYTES]>)> = (|| -> Result<_> {
        let reservation = private::reserve(device, arena_bytes as u64, NvmlPresence::Counted)?;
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
        // Lock order: `background_lane < capture_plan_gate < lock_device_window(device) <
        // driver_gate < CUDA driver locks`. Release both `lock_device_window` and `background_lane`
        // every `FABRIC_SETUP_CHUNK` granules while marking each created granule live immediately
        // inside `lock_device_window` so NVML accounting stays exact and co-resident serving epochs
        // interleave without stalls.
        for chunk_start in (0..num_granules).step_by(FABRIC_SETUP_CHUNK) {
            let chunk_end = (chunk_start + FABRIC_SETUP_CHUNK).min(num_granules);
            let _background = crate::driver_gate::enter_background("fabric_vmm_setup");
            let _window = private::lock_device_window(device);
            for g in chunk_start..chunk_end {
                let phys = {
                    let _gate = crate::driver_gate::enter_driver_op("cuMemCreate");
                    let mut raw_phys = 0_u64;
                    driver.check(
                        // SAFETY: driver allocates one `global_gran`-sized fabric physical granule.
                        unsafe { driver.mem_create(&mut raw_phys, global_gran, &alloc_prop, 0) },
                        "cuMemCreate",
                    )?;
                    // SAFETY: fresh physical allocation owned here.
                    unsafe { OwnedAllocationHandle::from_raw(raw_phys) }
                };
                if let Some(ref res) = bound.reservation {
                    res.add_nvml_live(global_gran as u64);
                }
                // Export BEFORE binding so an export failure drops an unbound `phys` cleanly.
                let fab = export_fabric(driver, phys.raw())?;
                {
                    let _gate = crate::driver_gate::enter_driver_op("cuMulticastBindMem");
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
                // Record ownership and bound count immediately after `cuMulticastBindMem` so
                // `BoundLocal::drop` strictly unbinds every bound granule before `cuMemRelease`.
                bound.phys.push(phys);
                bound.bound_granules = g + 1;
                my_fabrics.push(fab);
            }
        }

        let self_access =
            sys::CUmemAccessDesc::device(dev_handle, sys::CU_MEM_ACCESS_FLAGS_PROT_READWRITE);
        let mc_res = ReservedAddress::reserve(driver, arena_bytes, global_gran)?;
        {
            let _background = crate::driver_gate::enter_background("multicast_vmm");
            map_and_grant_at(
                driver,
                mc_res.address(),
                arena_bytes,
                0,
                shared_mc.raw(),
                std::slice::from_ref(&self_access),
            )?;
        }
        bound.mc_base = mc_res.into_raw();

        // Zero all `num_granules` granules in one contiguous temporary unicast mapping so every
        // `Fill::Zero` reservation carved later is already zeroed across all hosts.
        let init_uc = ReservedAddress::reserve(driver, arena_bytes, global_gran)?;
        let mut mapped_init = 0usize;
        let map_init_res = (|| -> Result<()> {
            for chunk_start in (0..num_granules).step_by(FABRIC_SETUP_CHUNK) {
                let chunk_end = (chunk_start + FABRIC_SETUP_CHUNK).min(num_granules);
                let _background = crate::driver_gate::enter_background("nccl_fabric_bg");
                for (g, phys) in bound
                    .phys
                    .iter()
                    .enumerate()
                    .take(chunk_end)
                    .skip(chunk_start)
                {
                    let addr = init_uc.address() + (g * global_gran) as u64;
                    map_and_grant_at(
                        driver,
                        addr,
                        global_gran,
                        0,
                        phys.raw(),
                        std::slice::from_ref(&self_access),
                    )?;
                    mapped_init = g + 1;
                }
            }
            let zero_stream = Stream::with_least_priority(device)?;
            // SAFETY: `init_uc` maps all `arena_bytes` read-write on `device`.
            unsafe { memset_d8(init_uc.address(), 0, arena_bytes, &zero_stream)? };
            Point::record_blocking(&zero_stream)?.wait().map(|_| ())
        })();
        // Coalesce `cuMemUnmap` into bounded 8 MiB chunks serialized through `VMM_DRIVER_LOCK` +
        // `driver_gate`, releasing both and yielding between chunks so live collective graph
        // launches on co-resident slots interleave cleanly.
        let init_runs = unmap_chunk_runs(
            init_uc.address(),
            mapped_init,
            global_gran,
            UNMAP_CHUNK_GRANULES,
        );
        let init_count = init_runs.len();
        for (run_idx, (addr, bytes)) in init_runs.into_iter().enumerate() {
            {
                let _op = VirtualRange::enter_vmm_op("cuMemUnmap");
                // SAFETY: `[addr, addr + bytes)` is a contiguous prefix mapped immediately above.
                let _ = unsafe { driver.mem_unmap(addr, bytes) };
            }
            if run_idx + 1 < init_count {
                std::thread::yield_now();
            }
        }
        drop(init_uc);
        map_init_res?;

        Ok((bound, my_fabrics))
    })()
    .ok();

    // Phase 3b: Exchange every rank's `(ok, [fabric; num_granules])` in explicit little-endian
    // wire order.
    let per_rank_bytes = 8 + num_granules * FABRIC_HANDLE_BYTES;
    let mut send_p3 = vec![0_u8; per_rank_bytes];
    if let Some((_, ref fabs)) = local_bound {
        send_p3[0..8].copy_from_slice(&1_u64.to_le_bytes());
        for (g, fab) in fabs.iter().enumerate() {
            let dst = 8 + g * FABRIC_HANDLE_BYTES;
            send_p3[dst..dst + FABRIC_HANDLE_BYTES].copy_from_slice(fab);
        }
    }
    let mut recv_p3 = vec![0_u8; size_usize * per_rank_bytes];
    transport.all_gather(&send_p3, &mut recv_p3).ok()?;

    let mut all_phys_fabrics = Vec::with_capacity(size_usize);
    for r in 0..size_usize {
        let base = r * per_rank_bytes;
        let ok = u64::from_le_bytes(recv_p3[base..base + 8].try_into().ok()?);
        if ok == 0 {
            return None;
        }
        let mut rank_fabs = Vec::with_capacity(num_granules);
        for g in 0..num_granules {
            let src = base + 8 + g * FABRIC_HANDLE_BYTES;
            let fab: [u8; FABRIC_HANDLE_BYTES] =
                recv_p3[src..src + FABRIC_HANDLE_BYTES].try_into().ok()?;
            rank_fabs.push(fab);
        }
        all_phys_fabrics.push(rank_fabs);
    }
    let (bound_local, _) = local_bound?;

    // Phase 4a: Assemble process-shared `Arc<FabricTeam>` holding local ranks' physical handles
    // directly and remote ranks' fabric descriptors for lazy per-carve import.
    let team = PHASE4A_GATHER.gather(
        id.0,
        local_count,
        local_idx,
        bound_local,
        timeout,
        |mut locals| {
            locals.sort_by_key(|b| b.rank);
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

            Some(Arc::new(FabricTeam {
                ranks: size_usize,
                granularity: global_gran,
                num_granules,
                arena_bytes,
                mc_handle: Some(Arc::clone(&shared_mc)),
                remote_fabrics: all_phys_fabrics,
                local_slices,
                local_access,
                carve_lock: Mutex::new(()),
                state: Mutex::new(FabricState {
                    next_granule: 0,
                    free_ranges: Vec::new(),
                    clock: 0,
                    phys_handles,
                    map: BTreeMap::new(),
                }),
            }))
        },
    );

    // Phase 4b: Final cross-host barrier confirming every host zeroed and built `FabricTeam`
    // before handing `SymmetricHeap` to any rank.
    let ready = transport
        .all_reduce_min_u64(u64::from(team.is_some()))
        .ok()?;
    if ready == 0 {
        return None;
    }
    let team = team?;
    let lender = Arc::new(Lender::keeping(Arc::clone(&team)));
    Some(SymmetricHeap::from_fabric(
        team, rank_usize, local_idx, lender,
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
        FabricTransport, Fill, HostExchange, Reservation, alloc_granule_range,
        carved_layout_digest, free_granule_range, unmap_chunk_runs,
    };
    use crate::Result;

    /// In-memory multi-thread [`HostExchange`] for CPU verification of [`FabricTransport::Host`].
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
    }

    struct MemoryRankExchange {
        rank: usize,
        shared: Arc<MemoryExchange>,
    }

    impl HostExchange for MemoryRankExchange {
        fn all_gather(&self, send: &[u8]) -> Result<Vec<u8>> {
            let mut state = self.shared.state.lock().unwrap();
            let my_round = state.round;
            state.slots[self.rank] = send.to_vec();
            state.arrived += 1;
            if state.arrived == self.shared.size {
                let mut gathered = Vec::with_capacity(send.len() * self.shared.size);
                for slot in &state.slots {
                    gathered.extend_from_slice(slot);
                }
                state.last_completed = gathered.clone();
                state.arrived = 0;
                state.round += 1;
                self.shared.ready.notify_all();
                Ok(gathered)
            } else {
                while state.round == my_round {
                    state = self.shared.ready.wait(state).unwrap();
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
                let ex = MemoryRankExchange {
                    rank,
                    shared: Arc::clone(&shared),
                };
                std::thread::spawn(move || {
                    let transport = FabricTransport::Host {
                        exchange: &ex,
                        size,
                    };

                    // Round 1: all_gather 4-byte rank records.
                    let send = (rank as u32 + 10).to_ne_bytes();
                    let mut recv = vec![0_u8; size * 4];
                    transport.all_gather(&send, &mut recv).unwrap();
                    for r in 0..size {
                        let got = u32::from_ne_bytes(recv[r * 4..(r + 1) * 4].try_into().unwrap());
                        assert_eq!(got, r as u32 + 10);
                    }

                    // Round 2: broadcast 8-byte payload from root = 2.
                    let mut bcast = if rank == 2 { *b"FABHNDLE" } else { [0_u8; 8] };
                    transport.broadcast(&mut bcast, 2).unwrap();
                    assert_eq!(&bcast, b"FABHNDLE");

                    // Round 3: all_reduce_min_u64 consensus (one rank passes 0 -> all observe 0).
                    let flag = if rank == 1 { 0 } else { 1 };
                    let min_flag = transport.all_reduce_min_u64(flag).unwrap();
                    assert_eq!(min_flag, 0);
                })
            })
            .collect();

        for handle in handles {
            handle.join().unwrap();
        }
    }

    #[test]
    fn unmap_chunk_runs_covers_contiguous_granules_without_gaps() {
        let gran = 2 * 1024 * 1024;
        assert!(unmap_chunk_runs(0x1000_0000, 0, gran, 16).is_empty());

        let exact = unmap_chunk_runs(0x1000_0000, 32, gran, 16);
        assert_eq!(
            exact,
            vec![
                (0x1000_0000, 16 * gran),
                (0x1000_0000 + (16 * gran) as u64, 16 * gran)
            ]
        );

        let uneven = unmap_chunk_runs(0x2000_0000, 192, gran, 16);
        assert_eq!(uneven.len(), 12);
        let mut cursor = 0x2000_0000_u64;
        for (addr, len) in uneven {
            assert_eq!(addr, cursor);
            assert!(len <= 16 * gran);
            cursor += len as u64;
        }
        assert_eq!(cursor, 0x2000_0000 + (192 * gran) as u64);

        let remainder = unmap_chunk_runs(0x3000_0000, 19, gran, 16);
        assert_eq!(
            remainder,
            vec![
                (0x3000_0000, 16 * gran),
                (0x3000_0000 + (16 * gran) as u64, 3 * gran)
            ]
        );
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
    fn fabric_teardown_chunk_and_release_constants_are_tightly_bounded() {
        let gran = 2 * 1024 * 1024;
        assert_eq!(super::UNMAP_CHUNK_GRANULES, 4);
        assert_eq!(super::RELEASE_BATCH_HANDLES, 2);

        // 192 × 2 MiB (384 MiB arena) slices per-granule `carved.team` / `init_uc` unmaps into
        // 48 × 8 MiB chunks rather than 12 × 32 MiB.
        let runs = unmap_chunk_runs(0x4000_0000, 192, gran, super::UNMAP_CHUNK_GRANULES);
        assert_eq!(runs.len(), 48);
        assert!(runs.iter().all(|&(_, bytes)| bytes == 8 * 1024 * 1024));

        // `cuMulticastUnbind` ranges must match Phase 3a per-granule `cuMulticastBindMem` 1:1.
        assert!(super::multicast_unbind_ranges(0, gran).is_empty());
        assert!(super::multicast_unbind_ranges(4, 0).is_empty());
        let unbinds = super::multicast_unbind_ranges(4, gran);
        assert_eq!(
            unbinds,
            vec![(0, gran), (gran, gran), (2 * gran, gran), (3 * gran, gran)]
        );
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
}
