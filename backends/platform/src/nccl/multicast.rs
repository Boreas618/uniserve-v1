//! Symmetric buffers of a single-process communicator over NVSwitch multicast memory.
//!
//! A communicator whose ranks are devices of this process, each capable of NVSwitch multicast
//! and a peer of every other, has a [`SymmetricHeap`]: the named buffers the kernels that meet
//! the ranks through memory reserve (a Lamport all-reduce, a multimem barrier). Each buffer is
//! one `cuMulticastCreate` object backed by memory of every rank's device, every rank's memory
//! also mapped side by side into one team range every device of the team loads from and stores
//! to, and memory of each rank alone beside it ([`SymmetricWindow`]). A buffer is its name and
//! its reservation ([`Reservation`]): the first reservation of the two makes the buffer for every
//! rank at once and fills it once as the reservation states ([`Fill`]); every later reservation
//! of both, by any rank, returns the same buffer. A reservation of a made name that states
//! another buffer (a generation of a kernel whose buffer changed size) makes a buffer of its own
//! beside the first, so the generation that serves keeps its buffer while its successor prepares
//! with the new one. The heap owns the memory and its lifetime; a kernel owns the protocol of the
//! buffers it reserves.

use std::collections::BTreeMap;
use std::fmt;
use std::sync::{Arc, LazyLock, Mutex, Weak};
use std::thread::Builder;

use super::UniqueId;
use super::rendezvous::{DEFAULT_RENDEZVOUS_TIMEOUT, LocalRendezvous, Participant};
use crate::driver::{
    CU_MULTICAST_GRANULARITY_MINIMUM, CuMulticastObjectProp, Driver, driver, in_context,
    reserve_addresses,
};
use crate::memory::copy::{fill_u8, memset_d8, memset_d16, memset_d32};
use crate::memory::private::{self, NvmlPresence, PrivateAllocation, PrivateReservation};
use crate::memory::vmm::{OwnedAllocationHandle, ReservedAddress};
use crate::regions::RegionAccess;
use crate::sys::cuda as sys;
use crate::{Background, Reclaim};
use crate::{
    DeviceAttribute, DeviceId, DevicePtr, DeviceRange, Error, Lease, Lender, Point, PrimaryContext,
    Result, Stream, lock, reclaim,
};

/// The size stated to `cuMulticastGetGranularity` when the team's granularity is read: one
/// granule of current devices. The granularity depends on the team's devices, not on the size.
pub(super) const NOMINAL_BYTES: usize = 2 * 1024 * 1024;

/// Cached per-device-set NVSwitch multicast probe outcomes, keyed by sorted CUDA device ordinals
/// (`DeviceId.0`) and cleared on [`PrimaryContext::reset_all`].
struct MulticastProbeCache {
    entries: Mutex<BTreeMap<Vec<i32>, bool>>,
}

impl MulticastProbeCache {
    fn new() -> Self {
        Self {
            entries: Mutex::new(BTreeMap::new()),
        }
    }

    fn probed(&self, devices: &[DeviceId]) -> Option<bool> {
        let key = probe_key(devices);
        if key.len() < 2 {
            return None;
        }
        let cache = lock(&self.entries);
        if let Some(&supported) = cache.get(&key) {
            return Some(supported);
        }
        for (cached, &supported) in cache.iter() {
            if supported
                && cached.len() >= key.len()
                && key.iter().all(|dev| cached.binary_search(dev).is_ok())
            {
                return Some(true);
            }
        }
        None
    }

    fn seed(&self, devices: &[DeviceId], supported: bool) {
        let key = probe_key(devices);
        if key.len() < 2 {
            return;
        }
        lock(&self.entries).insert(key, supported);
    }

    fn clear(&self) {
        lock(&self.entries).clear();
    }
}

static MULTICAST_PROBED: LazyLock<MulticastProbeCache> = LazyLock::new(MulticastProbeCache::new);

/// Clears the process-wide NVSwitch multicast probe cache during [`PrimaryContext::reset_all`].
pub(crate) fn clear_probed() {
    MULTICAST_PROBED.clear();
}

fn probe_key(devices: &[DeviceId]) -> Vec<i32> {
    let mut key: Vec<i32> = devices.iter().map(|device| device.0).collect();
    key.sort_unstable();
    key.dedup();
    key
}

/// Returns the cached NVSwitch multicast probe result for `devices`, if known.
///
/// A positive probe on any superset of `devices` satisfies a subset of at least two distinct
/// devices; negative probes match only the exact device set.
pub(super) fn local_multicast_probed(devices: &[DeviceId]) -> Option<bool> {
    MULTICAST_PROBED.probed(devices)
}

/// Seeds the process-local NVSwitch multicast probe cache for `devices`, allowing a child process
/// (such as a colocated sanitizer worker) whose parent engine already verified multicast support
/// on the same devices to skip the redundant throwaway `cuMulticastCreate` + `cuMemRelease` probe.
pub(super) fn seed_local_multicast_probe(devices: &[DeviceId], supported: bool) {
    MULTICAST_PROBED.seed(devices, supported);
}

/// Computes `(mc_offsets, total_bytes)` for a non-empty batch of granule-aligned symmetric buffer
/// extents packed contiguously into one shared NVSwitch multicast object.
fn batch_mc_layout(extents: &[usize], gran: usize) -> Result<(Vec<usize>, usize)> {
    if extents.is_empty() || gran == 0 {
        return Err(Error::invalid("empty or zero-granularity multicast batch"));
    }
    let mut offsets = Vec::with_capacity(extents.len());
    let mut total = 0usize;
    for &bytes in extents {
        if bytes == 0 || !bytes.is_multiple_of(gran) {
            return Err(Error::invalid(format!(
                "a multicast object of {bytes} bytes is no whole number of {gran}-byte granules"
            )));
        }
        offsets.push(total);
        total = total
            .checked_add(bytes)
            .ok_or_else(|| Error::invalid("batched multicast object size overflow"))?;
    }
    Ok((offsets, total))
}

/// Exact VMM / multicast teardown ranges matching CUDA 13 `cuda.h:12900,13046,14021` for one
/// batched multicast object:
/// - `mc_view`: single whole-object `(mc_base, total_bytes)` unmap matching `cuMemMap(offset=0)`;
/// - `entries`: per-buffer `(mc_offset, bytes)` bind/unbind and whole-entry unicast unmap extent.
#[cfg(test)]
#[derive(Debug, PartialEq, Eq)]
struct BatchTeardownRanges {
    mc_view: (u64, usize),
    entries: Vec<(usize, usize)>,
}

#[cfg(test)]
fn batch_teardown_ranges(
    mc_base: u64,
    extents: &[usize],
    gran: usize,
) -> Result<BatchTeardownRanges> {
    let (offsets, total) = batch_mc_layout(extents, gran)?;
    let entries = offsets.into_iter().zip(extents.iter().copied()).collect();
    Ok(BatchTeardownRanges {
        mc_view: (mc_base, total),
        entries,
    })
}

/// How a symmetric buffer's memory is filled once, when the buffer is made: the state a kernel's
/// protocol starts from (a Lamport buffer's empty slots, a barrier's zeroed flags).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Fill {
    /// Every byte zero.
    Zero,
    /// Every 16-bit word this pattern (`0x8000`: BF16 `-0.0` in every element).
    Bits16(u16),
    /// Every 32-bit word this pattern (`0x8000_0000`: FP32 `-0.0` in every element).
    Bits32(u32),
}

impl fmt::Display for Fill {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Zero => formatter.write_str("zeros"),
            Self::Bits16(bits) => write!(formatter, "the 16-bit word {bits:#06x}"),
            Self::Bits32(bits) => write!(formatter, "the 32-bit word {bits:#010x}"),
        }
    }
}

/// What a reservation of a symmetric buffer asks: `bytes` of every rank's memory bound to the
/// multicast object, filled with `fill`, and `local_bytes` of each rank's memory alone, zeroed.
///
/// A buffer is its name and its reservation: every rank of one generation of a kernel reserves
/// a name with the same reservation, and a reservation of the name that states another is
/// another buffer ([`SymmetricHeap::reserve`]), which a generation whose kernel changed the
/// buffer's size or fill reserves beside the one its predecessor serves with.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct Reservation {
    pub bytes: usize,
    pub local_bytes: usize,
    pub fill: Fill,
}

impl fmt::Display for Reservation {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "{} bytes filled with {} and {} local bytes",
            self.bytes, self.fill, self.local_bytes
        )
    }
}

/// One symmetric buffer as one rank reaches it: addresses in the rank's device's view of the
/// process's address space.
///
/// A store or a reduction through `multicast` with a `multimem` instruction reaches the same
/// offset of every rank's memory, and a `multimem` load reduction reads them all. An ordinary
/// load or store through `peers` reaches one rank's memory: rank `r`'s lies at
/// `peers + r * bytes`, this rank's own (`unicast`) among them, so a kernel can store a shard
/// straight into the rank that reduces it. `local` is memory of this rank alone (a kernel's
/// sequence counters). The heap filled the memory once when it made the buffer and never touches
/// it again.
/// Each range comes with its lease, which a tensor lent over it and a graph captured over that
/// tensor hold; the communicator is destroyed only once none is held.
#[derive(Clone, Debug)]
pub struct SymmetricWindow {
    /// This rank's own memory bound to the object: `peers + rank * bytes`.
    pub unicast: u64,
    /// The object's multicast address range on this rank.
    pub multicast: u64,
    /// Every rank's memory bound to the object, rank by rank, `ranks * bytes` bytes, which this
    /// rank's device loads from and stores to directly (over NVLink for a peer's).
    pub peers: u64,
    /// This rank's index in the communicator.
    pub rank: usize,
    /// The ranks whose memory `peers` holds: the communicator's size.
    pub ranks: usize,
    /// The bytes of each rank's memory and of `multicast`: the reservation's bytes rounded up to
    /// the multicast granularity ([`SymmetricHeap::extent`]), the stride of `peers`.
    pub bytes: usize,
    /// This rank's own memory, zeroed when the buffer was made; 0 when the reservation asked none.
    pub local: u64,
    /// The bytes of `local`.
    pub local_bytes: usize,
    /// The lease of `multicast`'s `bytes`.
    pub multicast_lease: Lease,
    /// The lease of `peers`' `ranks * bytes`, `unicast`'s among them.
    pub peers_lease: Lease,
    /// The lease of `local`'s `local_bytes` (empty when `local_bytes == 0`).
    pub local_lease: Lease,
}

/// One rank's memory of a [`MulticastBuffer`] and its mappings.
struct DeviceSlice {
    context: PrimaryContext,
    dev_handle: i32,
    phys_handle: u64,
    /// The rank's memory inside the buffer's team range (`team + rank * bytes`),
    /// 0 until it is mapped there.
    uc_addr: u64,
    /// The multicast object's address range on this rank's device, 0 until mapped.
    mc_addr: u64,
    /// Ledger reservation covering `phys_handle`; dropped in `MulticastBuffer::drop` after
    /// `cuMemRelease` completes.
    _reservation: PrivateReservation,
}

/// Shared NVSwitch multicast object backing one or more granule-aligned [`MulticastBuffer`]
/// slices created together by [`MulticastBuffer::create_batched`].
///
/// CUDA 13 `cuMemMap` maps the entire multicast object at `offset = 0` for `total_bytes`, and
/// `cuMemUnmap` forbids partial sub-range unmaps (`cuda.h:12900,13046`). Each referencing
/// [`MulticastBuffer`] therefore unmaps only its own unicast slice and unbinds its exact
/// `[mc_offset, bytes)` range before dropping its `Arc`; once the final buffer finishes,
/// [`Self::teardown`] unmaps each device's whole `[mc_base, mc_base + total_bytes)` view, frees
/// those VA reservations, and releases `mc_handle`.
struct SharedMulticast {
    mc_handle: u64,
    total_bytes: usize,
    mc_views: Vec<(PrimaryContext, u64)>,
}

impl SharedMulticast {
    /// Unmaps every device's whole `[mc_base, mc_base + total_bytes)` multicast mapping, frees
    /// its VA reservation, and releases `mc_handle`. Idempotent once `mc_handle == 0`.
    fn teardown(&mut self, reclaim: &Reclaim) -> Result<()> {
        let mc_handle = std::mem::take(&mut self.mc_handle);
        let mc_views = std::mem::take(&mut self.mc_views);
        if reclaim::discarding() || mc_handle == 0 {
            return Ok(());
        }
        Self::teardown_parts(reclaim, mc_handle, self.total_bytes, mc_views)
    }

    fn teardown_parts(
        reclaim: &Reclaim,
        mc_handle: u64,
        total_bytes: usize,
        mc_views: Vec<(PrimaryContext, u64)>,
    ) -> Result<()> {
        if reclaim::discarding() || mc_handle == 0 {
            return Ok(());
        }
        let driver = driver()?;
        let mut result = Ok(());
        for (context, mc_base) in &mc_views {
            if *mc_base == 0 || reclaim::discarding() {
                continue;
            }
            // All `MulticastBuffer`s and `Lease`s referencing `mc_base` (and its per-entry
            // sub-slices) have already dropped before `SharedMulticast::teardown_parts` executes;
            // retire the mapping in the trace/ledger before `cuMemAddressFree` returns the VA.
            let range = crate::trace::Range::Address(*mc_base);
            crate::trace::release(range);
            crate::trace::unmap(range);
            let step = in_context(context.raw(), |driver| {
                let mut local = Ok(());
                {
                    let gate = crate::driver_gate::enter_driver_op(reclaim, "cuMemUnmap");
                    // SAFETY: `[mc_base, mc_base + total_bytes)` matches the single whole-object
                    // `cuMemMap(mc_base, total_bytes, 0, mc_handle, 0)` in `create_batched`.
                    local = local.and(driver.check(
                        unsafe { driver.mem_unmap(&gate, *mc_base, total_bytes) },
                        "cuMemUnmap",
                    ));
                }
                if !reclaim::discarding() {
                    let gate = crate::driver_gate::enter_driver_op(reclaim, "cuMemAddressFree");
                    // SAFETY: `mc_base` was reserved for `total_bytes` and unmapped above.
                    local = local.and(driver.check(
                        unsafe { driver.mem_address_free(&gate, *mc_base, total_bytes) },
                        "cuMemAddressFree",
                    ));
                }
                local
            });
            result = result.and(step);
        }
        if !reclaim::discarding() {
            let gate = crate::driver_gate::enter_driver_op(reclaim, "cuMemRelease");
            // SAFETY: every referencing `MulticastBuffer` unbound its range before dropping its
            // `Arc<Self>` and every multicast VA view was unmapped above.
            result = result.and(driver.check(
                unsafe { driver.mem_release(&gate, mc_handle) },
                "cuMemRelease",
            ));
        }
        result
    }
}

impl Drop for SharedMulticast {
    fn drop(&mut self) {
        if self.mc_handle == 0 || reclaim::discarding() {
            return;
        }
        // The teardown holds the driver's resource lock: it runs on the release thread over the
        // moved-out fields without reconstructing `Self`, so it can never re-enter `Drop`.
        let mc_handle = std::mem::take(&mut self.mc_handle);
        let total_bytes = self.total_bytes;
        let mc_views = std::mem::take(&mut self.mc_views);
        reclaim::defer(move |background| {
            Self::teardown_parts(background, mc_handle, total_bytes, mc_views)
        });
    }
}

/// One granule-aligned slice of a [`SharedMulticast`] object backed by per-rank physical memory on
/// every participating GPU in this process.
///
/// The ranks' memories are also mapped side by side into one reserved virtual
/// range, the team range: rank `r`'s at `team + r * bytes`, each readable and
/// writable by every device of the team. The process's devices share one
/// virtual address space, so the same address reaches rank `r`'s memory from
/// any of them, over NVLink from a peer: what a kernel stores into another
/// rank's memory (a reduce-scatter's shard, a Lamport slot) goes through it.
struct MulticastBuffer {
    shared: Option<Arc<SharedMulticast>>,
    mc_offset: usize,
    bytes: usize,
    /// The team range's base, `slices.len() * bytes` bytes, 0 until reserved.
    team: u64,
    slices: Vec<DeviceSlice>,
}

struct StagingEntry {
    mc_offset: usize,
    bytes: usize,
    fill: Fill,
    team: u64,
    slices: Vec<DeviceSlice>,
}

/// RAII staging guard for [`MulticastBuffer::create_batched`]: unwinds any partially bound,
/// mapped, or reserved resources in exact reverse CUDA order if any step fails prior to
/// [`Self::into_buffers`].
struct StagingMulticast {
    mc_handle: u64,
    total_bytes: usize,
    num_devices: usize,
    mc_views: Vec<Option<(PrimaryContext, u64)>>,
    entries: Vec<StagingEntry>,
}

impl StagingMulticast {
    fn into_buffers(mut self) -> Vec<MulticastBuffer> {
        let mc_handle = std::mem::take(&mut self.mc_handle);
        let mc_views: Vec<(PrimaryContext, u64)> = std::mem::take(&mut self.mc_views)
            .into_iter()
            .flatten()
            .collect();
        let entries = std::mem::take(&mut self.entries);
        // Register each whole-object multicast VA view and each buffer's contiguous team VA range
        // now that `create_batched` has mapped and filled every rank and cannot unwind. Per-buffer
        // `multicast` (`mc_base + mc_offset`) and `unicast` (`team + rank * bytes`) leases derive
        // cleanly as sub-slices of these explicit spans.
        for &(_, mc_base) in &mc_views {
            if mc_base != 0 && self.total_bytes > 0 {
                crate::trace::map_range(
                    crate::trace::Range::Address(mc_base),
                    self.total_bytes as u64,
                    RegionAccess::ReadWrite,
                );
            }
        }
        for entry in &entries {
            let team_bytes = entry.bytes * entry.slices.len();
            if entry.team != 0 && team_bytes > 0 {
                crate::trace::map_range(
                    crate::trace::Range::Address(entry.team),
                    team_bytes as u64,
                    RegionAccess::ReadWrite,
                );
            }
        }
        let shared = Arc::new(SharedMulticast {
            mc_handle,
            total_bytes: self.total_bytes,
            mc_views: mc_views.clone(),
        });
        entries
            .into_iter()
            .map(|mut entry| {
                for (slice, &(_, mc_base)) in entry.slices.iter_mut().zip(&mc_views) {
                    slice.mc_addr = mc_base + entry.mc_offset as u64;
                }
                MulticastBuffer {
                    shared: Some(Arc::clone(&shared)),
                    mc_offset: entry.mc_offset,
                    bytes: entry.bytes,
                    team: entry.team,
                    slices: entry.slices,
                }
            })
            .collect()
    }
}

impl Drop for StagingMulticast {
    fn drop(&mut self) {
        if self.mc_handle == 0 || reclaim::discarding() {
            return;
        }
        // The unwinding holds the driver's resource lock: it runs on the release thread over the
        // moved-out fields without reconstructing `Self`, so it can never re-enter `Drop`.
        let mc_handle = std::mem::take(&mut self.mc_handle);
        let total_bytes = self.total_bytes;
        let num_devices = self.num_devices;
        let mc_views = std::mem::take(&mut self.mc_views);
        let entries = std::mem::take(&mut self.entries);
        reclaim::defer(move |background| {
            Self::unwind_parts(
                background,
                mc_handle,
                total_bytes,
                num_devices,
                mc_views,
                entries,
            );
            Ok(())
        });
    }
}

impl StagingMulticast {
    /// Releases what a failed [`MulticastBuffer::create_batched`] bound, mapped or reserved, in
    /// exact reverse CUDA order.
    fn unwind_parts(
        reclaim: &Reclaim,
        mc_handle: u64,
        total_bytes: usize,
        num_devices: usize,
        mc_views: Vec<Option<(PrimaryContext, u64)>>,
        entries: Vec<StagingEntry>,
    ) {
        if mc_handle == 0 || reclaim::discarding() {
            return;
        }
        let Ok(driver) = driver() else {
            return;
        };

        // 1. Unmap and free any already-mapped whole-object multicast views (1:1 with `cuMemMap`)
        //    before unbinding physical memory.
        for view in mc_views.iter().flatten() {
            let (context, mc_base) = view;
            if reclaim::discarding() {
                return;
            }
            let _ = in_context(context.raw(), |driver| {
                {
                    let gate = crate::driver_gate::enter_driver_op(reclaim, "cuMemUnmap");
                    // SAFETY: `[mc_base, mc_base + total_bytes)` matches one `cuMemMap` call.
                    let _ = unsafe { driver.mem_unmap(&gate, *mc_base, total_bytes) };
                }
                {
                    let gate = crate::driver_gate::enter_driver_op(reclaim, "cuMemAddressFree");
                    // SAFETY: `mc_base` was reserved for `total_bytes` in this staging batch.
                    let _ = unsafe { driver.mem_address_free(&gate, *mc_base, total_bytes) };
                }
                Ok(())
            });
        }

        // 2. Unmap unicast slices (1:1 with `cuMemMap`), unbind bound physical memory (1:1 with
        //    `cuMulticastBindMem`), release physical handles, and free reserved team VA ranges.
        for entry in &entries {
            for slice in &entry.slices {
                if reclaim::discarding() {
                    return;
                }
                let _ = in_context(slice.context.raw(), |driver| {
                    if slice.uc_addr != 0 {
                        let gate = crate::driver_gate::enter_driver_op(reclaim, "cuMemUnmap");
                        // SAFETY: `[uc_addr, uc_addr + entry.bytes)` matches one `cuMemMap` call.
                        let _ = unsafe { driver.mem_unmap(&gate, slice.uc_addr, entry.bytes) };
                    }
                    if driver.supports_multicast() {
                        let _gate =
                            crate::driver_gate::enter_driver_op(reclaim, "cuMulticastUnbind");
                        // SAFETY: `[entry.mc_offset, entry.bytes)` matches `cuMulticastBindMem`.
                        let _ = unsafe {
                            driver.multicast_unbind(
                                mc_handle,
                                slice.dev_handle,
                                entry.mc_offset,
                                entry.bytes,
                            )
                        };
                    }
                    let gate = crate::driver_gate::enter_driver_op(reclaim, "cuMemRelease");
                    // SAFETY: `slice.phys_handle` is owned exclusively by this staging entry.
                    let _ = unsafe { driver.mem_release(&gate, slice.phys_handle) };
                    Ok(())
                });
            }
            if entry.team != 0 {
                let team_bytes = entry.bytes * num_devices;
                let first = entry.slices.first().map(|slice| &slice.context);
                let free = |driver: &'static Driver| {
                    let gate = crate::driver_gate::enter_driver_op(reclaim, "cuMemAddressFree");
                    // SAFETY: `entry.team` was reserved for `team_bytes` and unmapped above.
                    let _ = unsafe { driver.mem_address_free(&gate, entry.team, team_bytes) };
                    Ok(())
                };
                let _ = match first {
                    Some(context) => in_context(context.raw(), free),
                    None => free(driver),
                };
            }
        }

        // 3. Release the multicast object handle, then drop entries (lowering `PrivateReservation`s
        //    after every `cuMemRelease` completed).
        if !reclaim::discarding() {
            let gate = crate::driver_gate::enter_driver_op(reclaim, "cuMemRelease");
            // SAFETY: all device bindings were unbound above.
            let _ = unsafe { driver.mem_release(&gate, mc_handle) };
        }
        drop(entries);
    }
}

impl MulticastBuffer {
    /// The granularity every extent of a team's buffers is a multiple of: the multicast
    /// object's minimum granularity and every device's physical allocation granularity, so
    /// `cuMulticastCreate`, `cuMemCreate` and `cuMulticastBindMem` all accept the same extent.
    fn granularity(driver: &'static Driver, devices: &[DeviceId]) -> Result<usize> {
        let prop = CuMulticastObjectProp {
            num_devices: u32::try_from(devices.len())
                .map_err(|_| Error::invalid("multicast team exceeds u32 device count"))?,
            _pad: 0,
            size: NOMINAL_BYTES,
            handle_types: 0,
            flags: 0,
        };
        let mut mc_gran = 0usize;
        driver.check(
            // SAFETY: driver reads `prop` and writes minimum multicast granularity.
            unsafe {
                driver.multicast_get_granularity(
                    &mut mc_gran,
                    &prop,
                    CU_MULTICAST_GRANULARITY_MINIMUM,
                )
            },
            "cuMulticastGetGranularity",
        )?;
        if mc_gran == 0 {
            return Err(Error::invalid("zero multicast granularity"));
        }

        let mut gran = mc_gran;
        for &device in devices {
            let alloc_prop =
                sys::CUmemAllocationProp::device(device.handle()?, sys::CU_MEM_HANDLE_TYPE_NONE);
            let mut phys_gran = 0usize;
            driver.check(
                // SAFETY: driver reads `alloc_prop` and writes allocation granularity.
                unsafe {
                    (driver.mem_get_allocation_granularity)(
                        &mut phys_gran,
                        &alloc_prop,
                        sys::CU_MEM_ALLOC_GRANULARITY_MINIMUM,
                    )
                },
                "cuMemGetAllocationGranularity",
            )?;
            if phys_gran > 0 {
                gran = lcm(gran, phys_gran);
            }
        }
        Ok(gran)
    }

    /// Creates one or more [`MulticastBuffer`]s sharing a single `cuMulticastCreate` object over
    /// `devices`, each entry occupying a granule-aligned sub-range of the shared multicast object
    /// with its own per-entry `team` range (`ranks * bytes`) and `fill`.
    ///
    /// Consolidating a batch (such as all symmetric buffers discovered during profiling) into one
    /// multicast object reduces NVSwitch Fabric Manager commit latency from `O(buffers)` to `O(1)`
    /// with zero extra HBM overhead.
    fn create_batched(
        background: &Background,
        driver: &'static Driver,
        devices: &[DeviceId],
        gran: usize,
        specs: &[(usize, Fill)],
    ) -> Result<Vec<MulticastBuffer>> {
        let extents: Vec<usize> = specs.iter().map(|&(bytes, _)| bytes).collect();
        let (mc_offsets, total_bytes) = batch_mc_layout(&extents, gran)?;
        let prop = CuMulticastObjectProp {
            num_devices: u32::try_from(devices.len())
                .map_err(|_| Error::invalid("multicast team exceeds u32 device count"))?,
            _pad: 0,
            size: total_bytes,
            handle_types: 0,
            flags: 0,
        };
        let dev_handles = devices
            .iter()
            .map(|device| device.handle())
            .collect::<Result<Vec<_>>>()?;

        let mut mc_handle = 0u64;
        {
            let _gate = crate::driver_gate::enter_driver_op(background, "cuMulticastCreate");
            driver.check(
                // SAFETY: driver reads `prop` and writes a new multicast object handle.
                unsafe { driver.multicast_create(&mut mc_handle, &prop) },
                "cuMulticastCreate",
            )?;
        }

        // Wrap early so Drop cleans up the multicast handle and any partial per-device
        // allocations/mappings if a later step fails.
        let mut staging = StagingMulticast {
            mc_handle,
            total_bytes,
            num_devices: devices.len(),
            mc_views: vec![None; devices.len()],
            entries: specs
                .iter()
                .zip(mc_offsets)
                .map(|(&(bytes, fill), mc_offset)| StagingEntry {
                    mc_offset,
                    bytes,
                    fill,
                    team: 0,
                    slices: Vec::with_capacity(devices.len()),
                })
                .collect(),
        };

        for &dev_handle in &dev_handles {
            let _gate = crate::driver_gate::enter_driver_op(background, "cuMulticastAddDevice");
            driver.check(
                // SAFETY: `mc_handle` is live and `dev_handle` is a distinct valid device.
                unsafe { driver.multicast_add_device(staging.mc_handle, dev_handle) },
                "cuMulticastAddDevice",
            )?;
        }

        // Create per-device physical allocations for every entry in parallel across devices. Each
        // allocation is wrapped in `OwnedAllocationHandle` at creation so any partial failure
        // releases every unbound allocation automatically on drop. Each device's thread runs in
        // the caller's private scope, so the buffers are booked under the epoch or the sanitizer
        // session that commits them rather than in the process default scope.
        type PhysAlloc = (OwnedAllocationHandle, PrivateReservation);
        type DeviceAllocs = (PrimaryContext, i32, Vec<PhysAlloc>);
        let created: Vec<Result<DeviceAllocs>> = std::thread::scope(|scope| {
            let handles: Vec<_> = devices
                .iter()
                .zip(&dev_handles)
                .map(|(&device, &dev_handle)| {
                    let extents = &extents;
                    private::spawn_in_scope(
                        background,
                        scope,
                        move |background| -> Result<DeviceAllocs> {
                            let mut allocs = Vec::with_capacity(extents.len());
                            let mut retained_ctx: Option<PrimaryContext> = None;
                            for &bytes in extents {
                                let reservation =
                                    private::reserve(device, bytes as u64, NvmlPresence::Counted)?;
                                let _window = private::lock_device_window(background, device);
                                let context = match &retained_ctx {
                                    Some(ctx) => ctx.clone(),
                                    None => {
                                        let ctx = PrimaryContext::retain(device)?;
                                        retained_ctx = Some(ctx.clone());
                                        ctx
                                    }
                                };
                                let _guard = context.enter()?;
                                let alloc_prop = sys::CUmemAllocationProp::device(
                                    dev_handle,
                                    sys::CU_MEM_HANDLE_TYPE_NONE,
                                );
                                let mut phys_handle = 0u64;
                                {
                                    let gate = crate::driver_gate::enter_driver_op(
                                        background,
                                        "cuMemCreate",
                                    );
                                    driver.check(
                                        // SAFETY: driver creates a `bytes`-sized physical allocation on `device`.
                                        unsafe {
                                            driver.mem_create(
                                                &gate,
                                                &mut phys_handle,
                                                bytes,
                                                &alloc_prop,
                                                0,
                                            )
                                        },
                                        "cuMemCreate",
                                    )?;
                                }
                                // SAFETY: `cuMemCreate` returned a fresh handle owned exclusively here.
                                let owned = unsafe { OwnedAllocationHandle::from_raw(phys_handle) };
                                reservation.mark_nvml_live();
                                allocs.push((owned, reservation));
                            }
                            let context = match retained_ctx {
                                Some(ctx) => ctx,
                                None => PrimaryContext::retain(device)?,
                            };
                            Ok((context, dev_handle, allocs))
                        },
                    )
                })
                .collect();
            handles
                .into_iter()
                .map(|handle| {
                    handle
                        .join()
                        .map_err(|_| Error::invalid("multicast allocation thread panicked"))?
                })
                .collect()
        });

        type DeviceAllocIter = (PrimaryContext, i32, std::vec::IntoIter<PhysAlloc>);
        let mut per_device: Vec<DeviceAllocIter> = created
            .into_iter()
            .collect::<Result<Vec<_>>>()?
            .into_iter()
            .map(|(ctx, dh, allocs)| (ctx, dh, allocs.into_iter()))
            .collect();

        // Bind every entry's per-device physical allocation onto its sub-range `[mc_offset, bytes)`
        // of the single shared multicast object (1:1 with `cuMulticastUnbind` per `cuda.h:14021`).
        for entry in &mut staging.entries {
            for (context, dev_handle, alloc_iter) in &mut per_device {
                let (phys_handle, reservation) = alloc_iter
                    .next()
                    .ok_or_else(|| Error::invalid("missing multicast physical allocation"))?;
                in_context(context.raw(), |driver| {
                    let _op = crate::driver_gate::enter_driver_op(background, "cuMulticastBindMem");
                    driver.check(
                        // SAFETY: all devices were added above; `mc_offset` and `bytes` meet granularity.
                        unsafe {
                            driver.multicast_bind_mem(
                                staging.mc_handle,
                                entry.mc_offset,
                                phys_handle.raw(),
                                0,
                                entry.bytes,
                                0,
                            )
                        },
                        "cuMulticastBindMem",
                    )
                })?;
                entry.slices.push(DeviceSlice {
                    context: context.clone(),
                    dev_handle: *dev_handle,
                    phys_handle: phys_handle.into_raw(),
                    uc_addr: 0,
                    mc_addr: 0,
                    _reservation: reservation,
                });
            }
        }

        // Reserve one team VA range per entry (`ranks * bytes`) in the first device's context so
        // every entry preserves exact `unicast == peers + rank * bytes` stride semantics.
        let first_ctx = staging.entries[0].slices[0].context.raw();
        for entry in &mut staging.entries {
            let team_bytes = entry
                .bytes
                .checked_mul(devices.len())
                .ok_or_else(|| Error::invalid("multicast team range size overflow"))?;
            entry.team = in_context(first_ctx, |driver| {
                reserve_addresses(background, driver, team_bytes, gran)
            })?;
        }

        // Every device of the team may load from and store to every rank's memory; the team passed
        // the peer-access check in `Team::try_new`.
        let team_access: Vec<sys::CUmemAccessDesc> = dev_handles
            .iter()
            .map(|&handle| {
                sys::CUmemAccessDesc::device(handle, sys::CU_MEM_ACCESS_FLAGS_PROT_READWRITE)
            })
            .collect();

        // Map each device's single multicast view `[0, total_bytes)` and each entry's unicast
        // slice in parallel across devices, then fill every slice before exposing the buffers.
        struct EntryMapPlan {
            team: u64,
            bytes: usize,
            fill: Fill,
            slices: Vec<(PrimaryContext, i32, u64)>,
        }
        let mc_handle = staging.mc_handle;
        let entry_plan: Vec<EntryMapPlan> = staging
            .entries
            .iter()
            .map(|entry| EntryMapPlan {
                team: entry.team,
                bytes: entry.bytes,
                fill: entry.fill,
                slices: entry
                    .slices
                    .iter()
                    .map(|s| (s.context.clone(), s.dev_handle, s.phys_handle))
                    .collect(),
            })
            .collect();
        let mut per_rank_uc: Vec<Vec<u64>> = vec![vec![0; entry_plan.len()]; devices.len()];

        let mapped: Vec<Result<()>> = std::thread::scope(|scope| {
            let handles: Vec<_> = staging
                .mc_views
                .iter_mut()
                .zip(per_rank_uc.iter_mut())
                .zip(devices.iter().copied())
                .enumerate()
                .map(|(rank, ((mc_view_slot, uc_slots), device))| {
                    let team_access = &team_access;
                    let entry_plan = &entry_plan;
                    background.spawn_scoped(
                        Builder::new(),
                        scope,
                        move |background| -> Result<()> {
                            let (context, dev_handle, _) = &entry_plan[0].slices[rank];
                            let _guard = context.enter()?;

                            // Map the shared multicast object once per device at offset 0 across
                            // `[0, total_bytes)` (matching `SharedMulticast::teardown` and
                            // `StagingMulticast::drop` 1:1 per CUDA 13 `cuda.h:12900,13046`).
                            let access = sys::CUmemAccessDesc::device(
                                *dev_handle,
                                sys::CU_MEM_ACCESS_FLAGS_PROT_READWRITE,
                            );
                            let mc_addr =
                                ReservedAddress::reserve(background, driver, total_bytes, gran)?;
                            map_and_grant(
                                background,
                                driver,
                                mc_addr.address(),
                                total_bytes,
                                mc_handle,
                                std::slice::from_ref(&access),
                            )?;
                            *mc_view_slot = Some((context.clone(), mc_addr.into_raw()));

                            // Map each entry's whole unicast physical allocation at offset 0 into its
                            // team range (matching `MulticastBuffer::drop` 1:1) and fill it.
                            for (entry_idx, plan) in entry_plan.iter().enumerate() {
                                let phys_handle = plan.slices[rank].2;
                                let uc_addr = plan.team + (rank * plan.bytes) as u64;
                                map_and_grant(
                                    background,
                                    driver,
                                    uc_addr,
                                    plan.bytes,
                                    phys_handle,
                                    team_access,
                                )?;
                                uc_slots[entry_idx] = uc_addr;
                                fill_device_memory(uc_addr, plan.bytes, plan.fill, device)?;
                            }
                            Ok(())
                        },
                    )
                })
                .collect();
            handles
                .into_iter()
                .map(|handle| {
                    handle
                        .map_err(|error| Error::invalid(format!("starting a thread: {error}")))?
                        .join()
                        .map_err(|_| Error::invalid("multicast mapping thread panicked"))?
                })
                .collect()
        });

        // Record every already-mapped unicast address before checking outcomes so `StagingMulticast`
        // unwinds every mapped slice cleanly if any rank failed partway through.
        for (rank, uc_slots) in per_rank_uc.into_iter().enumerate() {
            for (entry_idx, uc_addr) in uc_slots.into_iter().enumerate() {
                if uc_addr != 0 {
                    staging.entries[entry_idx].slices[rank].uc_addr = uc_addr;
                }
            }
        }
        for outcome in mapped {
            outcome?;
        }

        Ok(staging.into_buffers())
    }
}

impl Drop for MulticastBuffer {
    fn drop(&mut self) {
        let Some(shared) = self.shared.take() else {
            return;
        };
        if reclaim::discarding() || shared.mc_handle == 0 {
            return;
        }
        // Every `Lease` over `self.team` (and its per-rank `unicast` sub-slices) holds `Arc<Team>`,
        // so all leases have returned before `MulticastBuffer::drop` runs.
        if self.team != 0 {
            let range = crate::trace::Range::Address(self.team);
            crate::trace::release(range);
            crate::trace::unmap(range);
        }
        let mc_handle = shared.mc_handle;
        let mc_offset = self.mc_offset;
        let bytes = self.bytes;
        let team = self.team;
        let slices = std::mem::take(&mut self.slices);
        reclaim::defer(move |background| {
            if reclaim::discarding() {
                return Ok(());
            }
            let driver = driver()?;
            let mut result = Ok(());

            // Unmap each device's whole unicast slice (1:1 with `cuMemMap` per `cuda.h:13046`),
            // unbind this entry's exact `[mc_offset, bytes)` range (1:1 with `cuMulticastBindMem`
            // per `cuda.h:14021`), and release its physical handle. The shared multicast object's
            // whole-range `[mc_base, total_bytes)` mapping is unmapped once by `SharedMulticast`
            // after the final referencing `MulticastBuffer` unbinds.
            for slice in &slices {
                if reclaim::discarding() {
                    return result;
                }
                let step = in_context(slice.context.raw(), |driver| {
                    let mut local = Ok(());
                    if slice.uc_addr != 0 {
                        let gate = crate::driver_gate::enter_driver_op(background, "cuMemUnmap");
                        // SAFETY: `[uc_addr, uc_addr + bytes)` matches the single whole-entry
                        // `cuMemMap(uc_addr, bytes, 0, phys_handle, 0)` from `create_batched`.
                        local = local.and(driver.check(
                            unsafe { driver.mem_unmap(&gate, slice.uc_addr, bytes) },
                            "cuMemUnmap",
                        ));
                    }
                    if driver.supports_multicast() && !reclaim::discarding() {
                        let _gate =
                            crate::driver_gate::enter_driver_op(background, "cuMulticastUnbind");
                        // SAFETY: `[mc_offset, bytes)` matches `cuMulticastBindMem` 1:1.
                        local = local.and(driver.check(
                            unsafe {
                                driver.multicast_unbind(
                                    mc_handle,
                                    slice.dev_handle,
                                    mc_offset,
                                    bytes,
                                )
                            },
                            "cuMulticastUnbind",
                        ));
                    }
                    if !reclaim::discarding() {
                        let gate = crate::driver_gate::enter_driver_op(background, "cuMemRelease");
                        // SAFETY: `slice.phys_handle` is owned exclusively by this buffer.
                        local = local.and(driver.check(
                            unsafe { driver.mem_release(&gate, slice.phys_handle) },
                            "cuMemRelease",
                        ));
                    }
                    local
                });
                result = result.and(step);
            }

            if team != 0 && !reclaim::discarding() {
                let team_bytes = bytes * slices.len();
                let first = slices.first().map(|slice| &slice.context);
                let free = |driver: &'static Driver| {
                    let gate = crate::driver_gate::enter_driver_op(background, "cuMemAddressFree");
                    driver.check(
                        // SAFETY: every rank's place in the team range was unmapped above
                        // and the range was reserved by this buffer.
                        unsafe { driver.mem_address_free(&gate, team, team_bytes) },
                        "cuMemAddressFree",
                    )
                };
                result = result.and(match first {
                    Some(context) => in_context(context.raw(), free),
                    None => free(driver),
                });
            }

            // Drop `slices` (lowering `PrivateReservation`s after `cuMemRelease` completed), then
            // tear down `SharedMulticast` if this was the final buffer referencing it so any
            // multicast `cuMemUnmap`/`cuMemAddressFree`/`cuMemRelease` failure surfaces here.
            drop(slices);
            if let Ok(mut shared) = Arc::try_unwrap(shared) {
                result = result.and(shared.teardown(background));
            }
            result
        });
    }
}

/// Per-rank zeroed local allocations backing one symmetric buffer.
type LocalAllocs = Vec<Option<PrivateAllocation>>;

/// A made symmetric buffer: the reservation that made it, its multicast object and each rank's
/// own memory, by rank.
struct Made {
    reservation: Reservation,
    region: MulticastBuffer,
    /// Each rank's zeroed local memory, `None` where the reservation asked none.
    locals: Vec<Option<PrivateAllocation>>,
    /// Per rank, what every lease of a window of the buffer holds ([`SymmetricHeap::window`]):
    /// the buffer is leased on a rank while the mark lives.
    marks: Vec<Weak<()>>,
    /// When the buffer was made, by the team's clock ([`Buffers::clock`]).
    made: u64,
    /// When the buffer was last reserved, by the team's clock.
    used: u64,
}

impl Made {
    /// Whether no lease of a window of the buffer is held on any rank: no tensor is lent over it
    /// and no graph or unfinished device work names it.
    fn idle(&self) -> bool {
        self.marks.iter().all(|mark| mark.strong_count() == 0)
    }
}

/// The memory of a symmetric buffer no generation reserves any longer, which the team keeps to
/// make a later buffer of the same extent with ([`Team::make`]): the process's device memory for
/// symmetric buffers stands at what two generations take and is never returned to the driver
/// while the communicator lives.
struct Spare {
    region: MulticastBuffer,
    locals: Vec<Option<PrivateAllocation>>,
    local_bytes: usize,
}

/// The symmetric buffers of a team: every buffer made under each name, one per reservation, and
/// the memory of the buffers retired.
#[derive(Default)]
struct Buffers {
    made: BTreeMap<String, Vec<Made>>,
    spares: Vec<Spare>,
    /// Counts the team's reservations: each buffer states when it was made and last reserved.
    clock: u64,
}

impl Buffers {
    /// The buffer of `name` that `reservation` states, reserved now.
    fn find(&mut self, name: &str, reservation: &Reservation) -> Option<&mut Made> {
        self.clock += 1;
        let clock = self.clock;
        let made = self
            .made
            .get_mut(name)?
            .iter_mut()
            .find(|made| made.reservation == *reservation)?;
        made.used = clock;
        Some(made)
    }

    /// Retires every buffer that a later buffer of its name superseded and no generation uses:
    /// one made before the newest of its name, not reserved since that one was made, and idle
    /// on every rank ([`Made::idle`]). The generation that serves holds leases of its buffers
    /// through its graphs and reserves them again in its eager forwards, so its buffers stay,
    /// as do the newest of each name, which a successor that prepares reserves; what a
    /// predecessor that retired, or a successor rolled back, held becomes a spare.
    ///
    /// A buffer is idle on every rank only once every collective that named it completed on
    /// every device, so all ranks are at the same point of its protocol. A retired buffer that is
    /// reserved again (an eager forward of a generation that reserved it last before its
    /// successor's buffer was made) is therefore made anew in the state its first reservation
    /// gave it, the same for every rank, as at the communicator's start.
    ///
    /// The caller flushed the reclaimer first, so the leases of graphs whose last replay passed
    /// were returned.
    fn retire(&mut self) {
        for buffers in self.made.values_mut() {
            let Some(newest) = buffers.iter().map(|made| made.made).max() else {
                continue;
            };
            let (retired, kept): (Vec<Made>, Vec<Made>) = std::mem::take(buffers)
                .into_iter()
                .partition(|made| made.made < newest && made.used < newest && made.idle());
            *buffers = kept;
            self.spares.extend(retired.into_iter().map(|made| Spare {
                region: made.region,
                locals: made.locals,
                local_bytes: made.reservation.local_bytes,
            }));
        }
    }
}

/// The devices of one single-process communicator that NVSwitch multicast joins, and the
/// symmetric buffers made over them, by name. Every rank's [`SymmetricHeap`] holds it; the last
/// one's drop releases every buffer.
struct Team {
    /// The communicator's devices, by rank.
    devices: Vec<DeviceId>,
    /// What every buffer's extent is a multiple of ([`MulticastBuffer::granularity`]).
    granularity: usize,
    /// Serializes cold buffer creation so sibling ranks reserving the same name do not race to
    /// create duplicate multicast objects, while leaving [`Self::buffers`] unlocked across driver
    /// calls so concurrent [`SymmetricHeap::reserved`] lookups never block on VMM/sync work.
    create_lock: Mutex<()>,
    /// Metadata map and retired spares; held only for microsecond lookup/insertion/retirement.
    buffers: Mutex<Buffers>,
}

impl Team {
    /// The team of `devices`, or `None` when they cannot share multicast memory: fewer than two,
    /// a device twice, a device without NVSwitch multicast or peer access to every other, a
    /// driver without the multicast entry points, or a multicast object that the fabric manager
    /// refuses to create over them.
    fn try_new(background: &Background, devices: &[DeviceId]) -> Option<Arc<Self>> {
        if devices.len() < 2 {
            return None;
        }
        // Multicast requires distinct physical devices with NVSwitch multicast
        // support and full P2P connectivity.
        for (i, &dev) in devices.iter().enumerate() {
            if devices[i + 1..].contains(&dev) {
                return None;
            }
            if dev.attribute(DeviceAttribute::MulticastSupported).ok()? == 0 {
                return None;
            }
            for &peer in devices {
                if peer != dev && !dev.can_access_peer(peer).ok()? {
                    return None;
                }
            }
        }

        let driver = driver().ok()?;
        if !driver.supports_multicast() {
            return None;
        }
        let granularity = MulticastBuffer::granularity(driver, devices).ok()?;

        // Probe multicast object creation + device attachment once per device set without
        // allocating physical HBM or launching GPU fills: a host whose fabric manager refuses
        // multicast objects fails here and falls back to NCCL with zero memory churn, while
        // subsequent epochs and seeded child workers reuse the cached outcome without repeating
        // the ~35–40 ms Fabric Manager `cuMemRelease` teardown.
        match local_multicast_probed(devices) {
            Some(true) => {}
            Some(false) => return None,
            None => {
                let dev_handles = devices
                    .iter()
                    .map(|dev| dev.handle())
                    .collect::<Result<Vec<_>>>()
                    .ok()?;
                let prop = CuMulticastObjectProp {
                    num_devices: u32::try_from(devices.len()).ok()?,
                    _pad: 0,
                    size: granularity,
                    handle_types: 0,
                    flags: 0,
                };
                let probe_res = (|| -> Result<()> {
                    let mut raw = 0u64;
                    {
                        let _gate =
                            crate::driver_gate::enter_driver_op(background, "cuMulticastCreate");
                        driver.check(
                            // SAFETY: `prop` is a valid CUDA 13 `CUmulticastObjectProp`.
                            unsafe { driver.multicast_create(&mut raw, &prop) },
                            "cuMulticastCreate",
                        )?;
                    }
                    // SAFETY: fresh unmapped multicast object handle released automatically on drop.
                    let probe_handle = unsafe { OwnedAllocationHandle::from_raw(raw) };
                    for &dh in &dev_handles {
                        let _gate =
                            crate::driver_gate::enter_driver_op(background, "cuMulticastAddDevice");
                        driver.check(
                            // SAFETY: `probe_handle` is live and `dh` is a distinct local device.
                            unsafe { driver.multicast_add_device(probe_handle.raw(), dh) },
                            "cuMulticastAddDevice",
                        )?;
                    }
                    drop(probe_handle);
                    Ok(())
                })();
                match probe_res {
                    Ok(()) => seed_local_multicast_probe(devices, true),
                    Err(error) => {
                        if !error.is_out_of_memory() {
                            seed_local_multicast_probe(devices, false);
                        }
                        return None;
                    }
                }
            }
        }

        Some(Arc::new(Self {
            devices: devices.to_vec(),
            granularity,
            create_lock: Mutex::new(()),
            buffers: Mutex::new(Buffers::default()),
        }))
    }

    /// The extent a buffer of `bytes` takes on every rank: `bytes` rounded up to whole granules.
    fn extent(&self, bytes: usize) -> Result<usize> {
        if bytes == 0 {
            return Err(Error::invalid("a symmetric buffer of no bytes"));
        }
        bytes
            .checked_next_multiple_of(self.granularity)
            .ok_or_else(|| Error::invalid(format!("a symmetric buffer of {bytes} bytes overflows")))
    }

    /// Allocates and zeroes per-rank local memory for `reservation`, optionally reusing
    /// matching-sized allocations from `spare_locals`.
    fn build_locals_unlocked(
        &self,
        background: &Background,
        reservation: Reservation,
        reuse_locals: bool,
        mut spare_locals: Option<&mut LocalAllocs>,
    ) -> std::result::Result<LocalAllocs, (Error, LocalAllocs)> {
        let mut locals = Vec::with_capacity(self.devices.len());
        for (rank, &device) in self.devices.iter().enumerate() {
            if reservation.local_bytes == 0 {
                locals.push(None);
                continue;
            }
            let local = if reuse_locals {
                match spare_locals
                    .as_deref_mut()
                    .and_then(|kept| kept[rank].take())
                {
                    Some(local) => Ok(local),
                    None => private::allocate(background, device, reservation.local_bytes),
                }
            } else {
                private::allocate(background, device, reservation.local_bytes)
            };
            let local = match local {
                Ok(local) => local,
                Err(error) => return Err((error, locals)),
            };
            let zeroed = (|| -> Result<()> {
                let stream = Stream::with_least_priority(device)?;
                fill_u8(&local.lease(), 0, &stream)?.wait()?;
                Ok(())
            })();
            if let Err(error) = zeroed {
                locals.push(Some(local));
                return Err((error, locals));
            }
            locals.push(Some(local));
        }
        Ok(locals)
    }

    /// Refills a retired `spare` and prepares its per-rank local allocations OUTSIDE
    /// `self.buffers`, restoring `spare` back into `self.buffers.spares` on any error so retired
    /// buffers are never lost.
    fn rebuild_spare_unlocked(
        &self,
        background: &Background,
        reservation: Reservation,
        bytes: usize,
        mut spare: Spare,
    ) -> Result<(MulticastBuffer, Vec<Option<PrivateAllocation>>)> {
        let fill_res = (|| -> Result<()> {
            for (slice, &device) in spare.region.slices.iter().zip(&self.devices) {
                let _guard = slice.context.enter()?;
                fill_device_memory(slice.uc_addr, bytes, reservation.fill, device)?;
            }
            Ok(())
        })();
        if let Err(error) = fill_res {
            lock(&self.buffers).spares.push(spare);
            return Err(error);
        }

        let reuse_locals = spare.local_bytes == reservation.local_bytes;
        match self.build_locals_unlocked(
            background,
            reservation,
            reuse_locals,
            Some(&mut spare.locals),
        ) {
            Ok(locals) => Ok((spare.region, locals)),
            Err((error, built)) => {
                if reuse_locals {
                    for (rank, local) in built.into_iter().enumerate() {
                        if let Some(alloc) = local
                            && let Some(slot) = spare.locals.get_mut(rank)
                        {
                            *slot = Some(alloc);
                        }
                    }
                }
                lock(&self.buffers).spares.push(spare);
                Err(error)
            }
        }
    }
}

/// The symmetric buffers of a communicator's ranks, as one rank reaches them: the heap every rank
/// of a single-process NVSwitch multicast communicator shares ([`super::Communicator::symmetric`]).
///
/// A buffer is reserved by name and reservation. The first reservation of the two, by whichever
/// rank comes first, makes it for every rank (one multicast object of the reservation's extent,
/// each rank's memory bound to it and filled, each rank's local memory zeroed) and every later
/// reservation of both returns the same buffer. A reservation of a name that states another
/// buffer makes one beside it: a generation update whose kernel resizes its buffer prepares with
/// the new one while the serving generation keeps its own, and the buffer of a generation that
/// retired is retired in turn once a later one of its name is made. Making a buffer
/// allocates, maps and fills device memory of every rank and waits for the fill: it is host work
/// no CUDA graph can record, so the engine reserves every buffer in its profile run, before any
/// capture, and a capture only finds buffers ([`Self::reserved`]).
#[derive(Clone)]
enum HeapBackend {
    Local(Arc<Team>),
    Fabric {
        team: Arc<super::fabric::FabricTeam>,
        device: DeviceId,
        local_idx: usize,
    },
}

#[derive(Clone)]
pub struct SymmetricHeap {
    backend: HeapBackend,
    rank: usize,
    /// What every window's ranges are leased from: the communicator's destruction waits for and
    /// refuses while a lease of any symmetric buffer is held.
    lender: Arc<Lender>,
}

impl fmt::Debug for SymmetricHeap {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let (ranks, granularity) = match &self.backend {
            HeapBackend::Local(team) => (team.devices.len(), team.granularity),
            HeapBackend::Fabric { team, .. } => (team.ranks(), team.granularity()),
        };
        formatter
            .debug_struct("SymmetricHeap")
            .field("rank", &self.rank)
            .field("ranks", &ranks)
            .field("granularity", &granularity)
            .finish_non_exhaustive()
    }
}

impl SymmetricHeap {
    pub(super) fn from_fabric(
        team: Arc<super::fabric::FabricTeam>,
        device: DeviceId,
        rank: usize,
        local_idx: usize,
        lender: Arc<Lender>,
    ) -> Self {
        Self {
            backend: HeapBackend::Fabric {
                team,
                device,
                local_idx,
            },
            rank,
            lender,
        }
    }

    /// Whether this heap represents a multi-host MNNVL fabric team whose multicast arena has been
    /// probed for capability/granularity but not yet materialized for declared symmetric demand.
    pub fn is_fabric_pending(&self) -> bool {
        match &self.backend {
            HeapBackend::Local(_) => false,
            HeapBackend::Fabric { team, .. } => team.is_pending(),
        }
    }

    /// Materializes a pending multi-host MNNVL fabric multicast arena sized to
    /// `requested_arena_bytes` (aligned to multicast granularity across all participating ranks via
    /// `exchange`).
    ///
    /// Returns `Ok(true)` when materialized (or already materialized), `Ok(false)` when declared
    /// demand across all ranks is zero so no HBM was allocated, and `Err(...)` if non-zero demand
    /// materialization failed on any rank or host.
    ///
    /// # Errors
    ///
    /// Fails if fabric handle exchange, multicast allocation/binding, or cross-host materialization
    /// consensus fails when declared demand is non-zero.
    pub fn materialize_fabric(
        &self,
        background: &Background,
        exchange: &dyn Fn(&[u8]) -> Result<Vec<u8>>,
        requested_arena_bytes: usize,
    ) -> Result<bool> {
        match &self.backend {
            HeapBackend::Local(_) => Ok(true),
            HeapBackend::Fabric {
                team,
                device,
                local_idx,
            } => team.materialize_with_exchange(
                background,
                *device,
                self.rank,
                *local_idx,
                exchange,
                requested_arena_bytes,
            ),
        }
    }

    /// This rank's index in the communicator.
    pub fn rank(&self) -> usize {
        self.rank
    }

    /// The communicator's ranks.
    pub fn ranks(&self) -> usize {
        match &self.backend {
            HeapBackend::Local(team) => team.devices.len(),
            HeapBackend::Fabric { team, .. } => team.ranks(),
        }
    }

    /// Process-local identity of the underlying team backing this heap handle, used to deduplicate
    /// deferred reservations per communicator without hashing pointers across hosts.
    pub fn team_id(&self) -> usize {
        match &self.backend {
            HeapBackend::Local(team) => Arc::as_ptr(team) as usize,
            HeapBackend::Fabric { team, .. } => Arc::as_ptr(team) as usize,
        }
    }

    fn granularity(&self) -> usize {
        match &self.backend {
            HeapBackend::Local(team) => team.granularity,
            HeapBackend::Fabric { team, .. } => team.granularity(),
        }
    }

    /// Placeholder [`SymmetricWindow`] for meta profiling when actual device carving is deferred
    /// until parallel profiling finishes and commits every buffer in canonical order.
    ///
    /// Preserves the real window's rounded extent, rank geometry, granularity alignment, and
    /// `unicast == peers + rank * bytes` without touching device memory or advancing a fabric
    /// arena's granule cursor.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidArgument`] when `reservation` asks no bytes or overflows the address space.
    pub fn meta_window(&self, reservation: Reservation) -> Result<SymmetricWindow> {
        let bytes = self.extent(reservation.bytes)?;
        meta_window_for(
            self.rank,
            self.ranks(),
            self.granularity(),
            bytes,
            reservation.local_bytes,
        )
    }

    /// Deterministic digest of this heap's carved fabric arena layout (buffer names, reservations,
    /// and granule offsets), or `None` for a single-process local heap whose allocations are shared
    /// in one process. Every host sharing a fabric communicator must agree on this digest before
    /// any collective executes.
    pub fn layout_digest(&self) -> Option<u64> {
        match &self.backend {
            HeapBackend::Local(_) => None,
            HeapBackend::Fabric { team, .. } => team.layout_digest(),
        }
    }

    /// The bytes of each rank's memory a reservation of `bytes` takes: `bytes` rounded up to the
    /// multicast granularity of the team's devices (2 MiB on current devices).
    ///
    /// # Errors
    ///
    /// [`Error::InvalidArgument`] for no bytes, or an extent that overflows.
    pub fn extent(&self, bytes: usize) -> Result<usize> {
        match &self.backend {
            HeapBackend::Local(team) => team.extent(bytes),
            HeapBackend::Fabric { team, .. } => team.extent(bytes),
        }
    }

    /// The buffer `name` of `reservation` as this rank reaches it, made by this reservation when
    /// no earlier one of both made it (on every rank, filled and zeroed before this returns).
    ///
    /// On a heap of this process's devices, a reservation that makes a buffer first retires the
    /// buffers a later one of their names superseded and no generation uses, whose memory makes
    /// later buffers of the same extent. A fabric heap carves each buffer from its arena's spare
    /// granules and keeps every buffer it carved (`fabric::FabricState::map`).
    ///
    /// # Errors
    ///
    /// [`Error::InvalidArgument`] when `reservation` asks no bytes; the driver's error when the
    /// buffer cannot be made, in which case no part of it stays.
    pub fn reserve(
        &self,
        background: &Background,
        name: &str,
        reservation: Reservation,
    ) -> Result<SymmetricWindow> {
        match &self.backend {
            HeapBackend::Local(team) => {
                let mut windows =
                    self.reserve_local_batch(background, team, &[(name, reservation)])?;
                windows
                    .pop()
                    .ok_or_else(|| Error::invalid("reserve_local_batch returned no window"))
            }
            HeapBackend::Fabric {
                team, local_idx, ..
            } => team.reserve(
                background,
                name,
                reservation,
                self.rank,
                *local_idx,
                &self.lender,
            ),
        }
    }

    /// Reserves a batch of `(name, reservation)` buffers in caller order, packing all newly
    /// created buffers of a single-process local heap into one shared `cuMulticastCreate` object
    /// so NVSwitch Fabric Manager commit latency is paid once per batch rather than once per
    /// buffer.
    ///
    /// On a multi-host MNNVL fabric heap (which already carves buffers from a single pre-bound
    /// multicast arena), commits each entry sequentially in caller order.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidArgument`] when any reservation asks no bytes; the driver's error when any
    /// buffer cannot be made, in which case no part of the failed batch stays.
    pub fn reserve_batch(
        &self,
        background: &Background,
        requests: &[(&str, Reservation)],
    ) -> Result<Vec<SymmetricWindow>> {
        if requests.is_empty() {
            return Ok(Vec::new());
        }
        match &self.backend {
            HeapBackend::Local(team) => self.reserve_local_batch(background, team, requests),
            HeapBackend::Fabric {
                team, local_idx, ..
            } => requests
                .iter()
                .map(|&(name, reservation)| {
                    team.reserve(
                        background,
                        name,
                        reservation,
                        self.rank,
                        *local_idx,
                        &self.lender,
                    )
                })
                .collect(),
        }
    }

    fn reserve_local_batch(
        &self,
        background: &Background,
        team: &Arc<Team>,
        requests: &[(&str, Reservation)],
    ) -> Result<Vec<SymmetricWindow>> {
        // Fast path: if every requested buffer already exists, return all windows under one lock.
        {
            let mut buffers = lock(&team.buffers);
            let all_present = requests.iter().all(|&(name, res)| {
                buffers
                    .made
                    .get(name)
                    .is_some_and(|list| list.iter().any(|made| made.reservation == res))
            });
            if all_present {
                return requests
                    .iter()
                    .map(|&(name, res)| {
                        let made = buffers
                            .find(name, &res)
                            .ok_or_else(|| Error::invalid("present symmetric buffer vanished"))?;
                        Ok(self.window(made))
                    })
                    .collect();
            }
        }

        // Serialize cold creations via `create_lock` while keeping `team.buffers` free during
        // driver VMM creation and fills so concurrent `reserved()` lookups never stall.
        let _creating = lock(&team.create_lock);
        {
            let mut buffers = lock(&team.buffers);
            let all_present = requests.iter().all(|&(name, res)| {
                buffers
                    .made
                    .get(name)
                    .is_some_and(|list| list.iter().any(|made| made.reservation == res))
            });
            if all_present {
                return requests
                    .iter()
                    .map(|&(name, res)| {
                        let made = buffers
                            .find(name, &res)
                            .ok_or_else(|| Error::invalid("present symmetric buffer vanished"))?;
                        Ok(self.window(made))
                    })
                    .collect();
            }
        }

        // Flush deferred graph drops before retiring superseded buffers.
        reclaim::flush(background)?;

        // Deduplicate missing `(name, reservation)` entries in caller order and pop matching
        // spares under `team.buffers`.
        let mut from_spares: Vec<(String, Reservation, usize, Spare)> = Vec::new();
        let mut fresh: Vec<(String, Reservation, usize)> = Vec::new();
        {
            let mut buffers = lock(&team.buffers);
            buffers.retire();
            let mut planned: Vec<(&str, Reservation)> = Vec::new();
            for &(name, reservation) in requests {
                let already_made = buffers
                    .made
                    .get(name)
                    .is_some_and(|list| list.iter().any(|made| made.reservation == reservation));
                if already_made
                    || planned
                        .iter()
                        .any(|&(seen_name, seen_res)| seen_name == name && seen_res == reservation)
                {
                    continue;
                }
                let bytes = match team.extent(reservation.bytes) {
                    Ok(bytes) => bytes,
                    Err(error) => {
                        for (_, _, _, spare) in from_spares {
                            buffers.spares.push(spare);
                        }
                        return Err(error);
                    }
                };
                planned.push((name, reservation));
                if let Some(at) = buffers
                    .spares
                    .iter()
                    .position(|spare| spare.region.bytes == bytes)
                {
                    let spare = buffers.spares.swap_remove(at);
                    from_spares.push((name.to_owned(), reservation, bytes, spare));
                } else {
                    fresh.push((name.to_owned(), reservation, bytes));
                }
            }
        }

        let mut built: Vec<(
            String,
            Reservation,
            MulticastBuffer,
            Vec<Option<PrivateAllocation>>,
        )> = Vec::with_capacity(from_spares.len() + fresh.len());

        // Create all fresh buffers together in ONE shared `cuMulticastCreate` object first; on
        // failure, restore every popped spare back into `team.buffers.spares`.
        if !fresh.is_empty() {
            let fresh_res = (|| -> Result<()> {
                let driver = driver()?;
                let specs: Vec<(usize, Fill)> = fresh
                    .iter()
                    .map(|(_, reservation, bytes)| (*bytes, reservation.fill))
                    .collect();
                let regions = MulticastBuffer::create_batched(
                    background,
                    driver,
                    &team.devices,
                    team.granularity,
                    &specs,
                )?;
                for ((name, reservation, _), region) in fresh.into_iter().zip(regions) {
                    let locals = team
                        .build_locals_unlocked(background, reservation, false, None)
                        .map_err(|(error, _)| error)?;
                    built.push((name, reservation, region, locals));
                }
                Ok(())
            })();
            if let Err(error) = fresh_res {
                let mut buffers = lock(&team.buffers);
                for (_, _, _, spare) in from_spares {
                    buffers.spares.push(spare);
                }
                return Err(error);
            }
        }

        // Refill popped spares; if any spare refill fails, restore every rebuilt and remaining
        // spare back into `team.buffers.spares` so retired buffers are never lost.
        let mut rebuilt_spares: Vec<(
            String,
            Reservation,
            MulticastBuffer,
            Vec<Option<PrivateAllocation>>,
        )> = Vec::with_capacity(from_spares.len());
        let mut spare_iter = from_spares.into_iter();
        for (name, reservation, bytes, spare) in spare_iter.by_ref() {
            match team.rebuild_spare_unlocked(background, reservation, bytes, spare) {
                Ok((region, locals)) => rebuilt_spares.push((name, reservation, region, locals)),
                Err(error) => {
                    let mut buffers = lock(&team.buffers);
                    for (_, res, region, locals) in rebuilt_spares {
                        buffers.spares.push(Spare {
                            region,
                            locals,
                            local_bytes: res.local_bytes,
                        });
                    }
                    for (_, _, _, remaining) in spare_iter {
                        buffers.spares.push(remaining);
                    }
                    return Err(error);
                }
            }
        }
        built.extend(rebuilt_spares);

        let mut buffers = lock(&team.buffers);
        for (name, reservation, region, locals) in built {
            buffers.clock += 1;
            let clock = buffers.clock;
            let made = Made {
                reservation,
                region,
                locals,
                marks: team.devices.iter().map(|_| Weak::new()).collect(),
                made: clock,
                used: clock,
            };
            buffers.made.entry(name).or_default().push(made);
        }

        requests
            .iter()
            .map(|&(name, res)| {
                let made = buffers
                    .find(name, &res)
                    .ok_or_else(|| Error::invalid("newly committed symmetric buffer missing"))?;
                Ok(self.window(made))
            })
            .collect()
    }

    /// Refuses while any lease lent from this rank's symmetric buffers is still held.
    pub(super) fn require_idle(&self, background: &Background) -> Result<()> {
        self.lender
            .require_idle(background, "a communicator's symmetric buffers")
    }

    /// The buffer `name` of `reservation` as this rank reaches it when a reservation made it,
    /// `None` otherwise: what a reservation finds without making or retiring anything.
    pub fn reserved(&self, name: &str, reservation: Reservation) -> Option<SymmetricWindow> {
        match &self.backend {
            HeapBackend::Local(team) => {
                let mut buffers = lock(&team.buffers);
                let made = buffers.find(name, &reservation)?;
                Some(self.window(made))
            }
            HeapBackend::Fabric {
                team, local_idx, ..
            } => team.reserved(name, reservation, self.rank, *local_idx, &self.lender),
        }
    }

    /// The window of `made` on this rank. Every lease of it holds the rank's mark of the buffer
    /// ([`Made::idle`]) beside a lease of the heap's lender, which the communicator's destruction
    /// waits for.
    fn window(&self, made: &mut Made) -> SymmetricWindow {
        let region = &made.region;
        let slice = &region.slices[self.rank];
        let ranks = region.slices.len();
        let local = made.locals[self.rank].as_ref();
        let local_addr = local.map_or(0, PrivateAllocation::address);
        let local_bytes = made.reservation.local_bytes;

        let mark = made.marks[self.rank].upgrade().unwrap_or_else(|| {
            let mark = Arc::new(());
            made.marks[self.rank] = Arc::downgrade(&mark);
            mark
        });
        // SAFETY: the team range is the buffer's, mapped as long as the team keeps the buffer,
        // which it retires only once no lease holds the mark beside this one.
        let held = unsafe {
            self.lender.lease_symmetric(DeviceRange::new(
                DevicePtr::from_address(region.team),
                ranks * region.bytes,
            ))
        };
        let lender = Lender::keeping((held, mark));
        let lease = |address: u64, bytes: usize| {
            // SAFETY: the ranges are the buffer's mappings and this rank's allocation, which the
            // team keeps while any lease holds the buffer's mark and the communicator lives; its
            // destruction asks the heap's lender first (`Communicator::try_destroy`), which every
            // lease of `lender` holds a lease of.
            unsafe {
                lender.lease_symmetric(DeviceRange::new(DevicePtr::from_address(address), bytes))
            }
        };
        let local_lease = if local_bytes == 0 {
            Lease::empty()
        } else {
            lease(local_addr, local_bytes)
        };
        SymmetricWindow {
            unicast: slice.uc_addr,
            multicast: slice.mc_addr,
            peers: region.team,
            rank: self.rank,
            ranks,
            bytes: region.bytes,
            local: local_addr,
            local_bytes,
            multicast_lease: lease(slice.mc_addr, region.bytes),
            peers_lease: lease(region.team, ranks * region.bytes),
            local_lease,
        }
    }
}

/// Builds a non-owning placeholder [`SymmetricWindow`] for meta profiling without device carving.
fn meta_window_for(
    rank: usize,
    ranks: usize,
    granularity: usize,
    bytes: usize,
    local_bytes: usize,
) -> Result<SymmetricWindow> {
    let gran = u64::try_from(granularity.max(4096))
        .map_err(|_| Error::invalid("symmetric granularity overflows u64"))?;
    let extent = u64::try_from(bytes)
        .map_err(|_| Error::invalid("symmetric buffer extent overflows u64"))?;
    let team_bytes = extent
        .checked_mul(ranks as u64)
        .ok_or_else(|| Error::invalid("symmetric team range size overflows u64"))?;
    let multicast = gran;
    let peers = multicast
        .checked_add(extent)
        .ok_or_else(|| Error::invalid("symmetric meta window overflows u64"))?;
    let unicast = peers
        .checked_add(
            extent
                .checked_mul(rank as u64)
                .ok_or_else(|| Error::invalid("symmetric rank offset overflows u64"))?,
        )
        .ok_or_else(|| Error::invalid("symmetric unicast address overflows u64"))?;
    let local = if local_bytes == 0 {
        0
    } else {
        peers
            .checked_add(team_bytes)
            .ok_or_else(|| Error::invalid("symmetric local address overflows u64"))?
    };
    Ok(SymmetricWindow {
        unicast,
        multicast,
        peers,
        rank,
        ranks,
        bytes,
        local,
        local_bytes,
        multicast_lease: Lease::empty(),
        peers_lease: Lease::empty(),
        local_lease: Lease::empty(),
    })
}

/// This rank's heap of a single-process communicator: a two-phase in-process rendezvous keyed by
/// the communicator's `UniqueId`.
///
/// Guarantees all-or-nothing consensus across all `size` local threads: either every rank
/// receives a heap over the same team, or every rank receives `None` and the communicator goes
/// without one. Waits are bounded by [`DEFAULT_RENDEZVOUS_TIMEOUT`] so a hung or crashed peer
/// never wedges the process.
pub(super) fn rendezvous(
    background: &Background,
    device: DeviceId,
    size: i32,
    rank: i32,
    id: &UniqueId,
) -> Option<SymmetricHeap> {
    static LOCAL_RENDEZVOUS: LazyLock<LocalRendezvous<[u8; 128], DeviceId, Team>> =
        LazyLock::new(LocalRendezvous::new);

    let size = usize::try_from(size).ok()?;
    let rank = usize::try_from(rank).ok()?;
    if size < 2 || rank >= size {
        return None;
    }

    LOCAL_RENDEZVOUS.consensus(
        id.0,
        Participant { rank, size },
        device,
        DEFAULT_RENDEZVOUS_TIMEOUT,
        |devs| Team::try_new(background, &devs),
        |team| {
            // Couple the lender to `Arc<Team>` so every minted `Lease` transitively keeps the
            // multicast buffers mapped until the final lease drops, even if the communicator or
            // heap drops while a lease is still live.
            let lender = Arc::new(Lender::keeping(Arc::clone(&team)));
            Some(SymmetricHeap {
                backend: HeapBackend::Local(team),
                rank,
                lender,
            })
        },
    )
}

/// Fills `bytes` at `addr` on `device` with `fill` and waits for completion via a blocking event.
pub(super) fn fill_device_memory(
    addr: u64,
    bytes: usize,
    fill: Fill,
    device: DeviceId,
) -> Result<()> {
    let stream = Stream::with_least_priority(device)?;
    // SAFETY: `addr` is mapped read-write for `bytes` bytes on `device`, and `bytes` is a whole
    // number of granules (a multiple of both 2 and 4 bytes).
    unsafe {
        match fill {
            Fill::Zero => memset_d8(addr, 0, bytes, &stream)?,
            Fill::Bits16(bits) => memset_d16(addr, bits, bytes / 2, &stream)?,
            Fill::Bits32(bits) => memset_d32(addr, bits, bytes / 4, &stream)?,
        }
    }
    Point::record_blocking(&stream)?.wait().map(|_| ())
}

/// Maps `handle` starting at `offset` onto `addr` for `bytes` and grants the access of every
/// descriptor in `access`; on failure nothing stays mapped and the caller still owns the
/// reservation.
pub(super) fn map_and_grant_at(
    background: &Background,
    driver: &Driver,
    addr: u64,
    bytes: usize,
    offset: usize,
    handle: u64,
    access: &[sys::CUmemAccessDesc],
) -> Result<()> {
    let gate = crate::driver_gate::enter_driver_op(background, "cuMemMap");
    driver.check(
        // SAFETY: `addr` was reserved for `bytes` and is not yet mapped; `offset` and `bytes`
        // are multiples of the allocation granularity.
        unsafe { driver.mem_map(&gate, addr, bytes, offset, handle, 0) },
        "cuMemMap",
    )?;
    if let Err(err) = driver.check(
        // SAFETY: `addr` is mapped for `bytes`; `access` holds `access.len()` descriptors.
        unsafe { driver.mem_set_access(&gate, addr, bytes, access.as_ptr(), access.len()) },
        "cuMemSetAccess",
    ) {
        // SAFETY: unwind the mapping created immediately above.
        let _ = unsafe { driver.mem_unmap(&gate, addr, bytes) };
        return Err(err);
    }
    Ok(())
}

/// Maps `handle` at `addr` for `bytes` (at `offset = 0`, matching CUDA 13 `cuda.h:12900`) and
/// grants the access of every descriptor in `access`; on failure nothing stays mapped and the
/// caller still owns the reservation.
fn map_and_grant(
    background: &Background,
    driver: &Driver,
    addr: u64,
    bytes: usize,
    handle: u64,
    access: &[sys::CUmemAccessDesc],
) -> Result<()> {
    map_and_grant_at(background, driver, addr, bytes, 0, handle, access)
}

fn gcd(mut a: usize, mut b: usize) -> usize {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a
}

pub(super) fn lcm(a: usize, b: usize) -> usize {
    a / gcd(a, b) * b
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn batch_teardown_ranges_match_whole_mapping_and_whole_bind_contract() {
        let g = 2 << 20;
        let mc_base = 0x7000_0000_0000u64;
        // Multi-entry batch including entries > 32 MiB; CUDA 13 requires whole-object `cuMemUnmap`
        // for `SharedMulticast` and whole-entry `cuMemUnmap`/`cuMulticastUnbind` per buffer.
        let extents = [54 << 20, 60 << 20, 4 << 20, 8 << 20];
        let ranges = batch_teardown_ranges(mc_base, &extents, g).unwrap();
        assert_eq!(ranges.mc_view, (mc_base, 126 << 20));
        assert_eq!(
            ranges.entries,
            vec![
                (0, 54 << 20),
                (54 << 20, 60 << 20),
                (114 << 20, 4 << 20),
                (118 << 20, 8 << 20),
            ]
        );
        let total: usize = ranges.entries.iter().map(|&(_, bytes)| bytes).sum();
        assert_eq!(total, ranges.mc_view.1);
    }

    #[test]
    fn meta_window_preserves_alignment_and_rank_stride_without_overlapping() {
        let gran = 2 * 1024 * 1024;
        let bytes = 4 * 1024 * 1024;
        let window = meta_window_for(5, 8, gran, bytes, 512).unwrap();
        assert_eq!(window.rank, 5);
        assert_eq!(window.ranks, 8);
        assert_eq!(window.bytes, bytes);
        assert_eq!(window.local_bytes, 512);
        assert_eq!(window.multicast % gran as u64, 0);
        assert_eq!(window.peers % gran as u64, 0);
        assert_eq!(window.unicast, window.peers + 5 * bytes as u64);
        assert!(window.multicast + bytes as u64 <= window.peers);
        assert!(window.peers + 8 * bytes as u64 <= window.local);

        let no_local = meta_window_for(0, 8, gran, bytes, 0).unwrap();
        assert_eq!(no_local.local, 0);
        assert_eq!(no_local.local_bytes, 0);
    }

    #[test]
    fn batch_mc_layout_packs_granule_aligned_buffers_contiguously() {
        let g = 2 << 20;
        let extents = [54 << 20, 60 << 20, 4 << 20, 8 << 20];
        let (offsets, total) = batch_mc_layout(&extents, g).unwrap();
        assert_eq!(offsets, vec![0, 54 << 20, 114 << 20, 118 << 20]);
        assert_eq!(total, 126 << 20);
        assert!(offsets.iter().all(|&off| off % g == 0));

        assert!(batch_mc_layout(&[], g).is_err());
        assert!(batch_mc_layout(&[0], g).is_err());
        assert!(batch_mc_layout(&[g + 4096], g).is_err());
        assert!(batch_mc_layout(&[usize::MAX - g + 1, g], g).is_err());
    }

    #[test]
    fn multicast_probe_cache_matches_order_independently_and_satisfies_subsets() {
        let cache = MulticastProbeCache::new();
        let quad = [DeviceId(3), DeviceId(1), DeviceId(2), DeviceId(0)];
        let pair = [DeviceId(0), DeviceId(1)];
        let neg_pair = [DeviceId(4), DeviceId(5)];
        let neg_triple = [DeviceId(4), DeviceId(5), DeviceId(6)];

        assert_eq!(cache.probed(&[DeviceId(0)]), None);
        assert_eq!(cache.probed(&quad), None);

        cache.seed(&quad, true);
        assert_eq!(
            cache.probed(&[DeviceId(0), DeviceId(1), DeviceId(2), DeviceId(3)]),
            Some(true)
        );
        // Superset positive probe satisfies any >=2-device subset.
        assert_eq!(cache.probed(&pair), Some(true));

        // Negative probe matches only its exact device set.
        cache.seed(&neg_pair, false);
        assert_eq!(cache.probed(&neg_pair), Some(false));
        assert_eq!(cache.probed(&neg_triple), None);

        cache.clear();
        assert_eq!(cache.probed(&quad), None);
        assert_eq!(cache.probed(&neg_pair), None);
    }

    #[test]
    fn dropping_empty_multicast_guards_does_not_recurse() {
        // Dropping an already-consumed `StagingMulticast` (via `into_buffers`) or an empty
        // `SharedMulticast` must return immediately without reconstructing `Self` in `Drop`.
        let staging = StagingMulticast {
            mc_handle: 0,
            total_bytes: 0,
            num_devices: 0,
            mc_views: Vec::new(),
            entries: Vec::new(),
        };
        let buffers = staging.into_buffers();
        assert!(buffers.is_empty());

        let empty_staging = StagingMulticast {
            mc_handle: 0,
            total_bytes: 0,
            num_devices: 0,
            mc_views: Vec::new(),
            entries: Vec::new(),
        };
        drop(empty_staging);

        let empty_shared = SharedMulticast {
            mc_handle: 0,
            total_bytes: 0,
            mc_views: Vec::new(),
        };
        drop(empty_shared);
    }
}
