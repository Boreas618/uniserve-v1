//! Dual-aliased VMM reservation (`DualMapping`) with inline guard pages and transactional batch
//! mapping, migration, parking, and release.

use std::any::Any;
use std::collections::VecDeque;
use std::os::fd::OwnedFd;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use super::handle::{
    HandleType, OwnedAllocationHandle, Protection, default_import_workers, import_descriptors,
};
use super::physical::PhysicalAllocation;
use super::range::{VirtualRange, create_local_allocation, grant_devices};
use super::release::{PendingRelease, ReleasedItem, ReleasedSegments, StreamFence, defer_backing};
use crate::driver::{Driver, driver};
use crate::regions::{Region, RegionAccess, region_access};
use crate::{
    Background, DeviceId, DevicePtr, DeviceRange, Error, Lease, PrimaryContext, ReadWrite, Reclaim,
    Result, reclaim,
};

/// Process-local (`CU_MEM_HANDLE_TYPE_NONE`) physical VMM allocation paired with its pre-booked
/// [`crate::private::PrivateReservation`], created outside any outer `DualMapping` mutex so
/// `private::lock_device_window` is never acquired while holding a mapping lock.
pub struct LocalAllocation {
    device: DeviceId,
    bytes: usize,
    handle: Option<OwnedAllocationHandle>,
    reservation: Option<crate::private::PrivateReservation>,
}

impl LocalAllocation {
    /// Creates `bytes` of process-local physical storage on `device` backed by `reservation`,
    /// holding `private::lock_device_window(background, device)` strictly around `cuMemCreate`
    /// and `reservation.mark_nvml_live()`.
    ///
    /// Returns the reservation untouched on error so callers can drop it outside any lock.
    pub fn create(
        background: &Background,
        device: DeviceId,
        bytes: usize,
        reservation: crate::private::PrivateReservation,
    ) -> std::result::Result<Self, (Error, crate::private::PrivateReservation)> {
        let granularity = match HandleType::Descriptor.granularity(device) {
            Ok(granularity) => granularity,
            Err(error) => return Err((error, reservation)),
        };
        if bytes == 0 || !bytes.is_multiple_of(granularity) {
            return Err((
                Error::invalid(format!(
                    "local physical allocation of {bytes} bytes must be a positive multiple of \
                     the {granularity}-byte granularity"
                )),
                reservation,
            ));
        }
        let handle = {
            let _window = crate::private::lock_device_window(background, device);
            let context = match PrimaryContext::retain(device) {
                Ok(context) => context,
                Err(error) => return Err((error, reservation)),
            };
            let _guard = match context.enter() {
                Ok(guard) => guard,
                Err(error) => return Err((error, reservation)),
            };
            let handle = match create_local_allocation(background, device, bytes) {
                Ok(handle) => handle,
                Err(error) => return Err((error, reservation)),
            };
            reservation.mark_nvml_live();
            handle
        };
        Ok(Self {
            device,
            bytes,
            handle: Some(handle),
            reservation: Some(reservation),
        })
    }

    /// Device this allocation resides on.
    pub const fn device(&self) -> DeviceId {
        self.device
    }

    /// Physical byte length of this allocation.
    pub const fn bytes(&self) -> usize {
        self.bytes
    }

    fn into_parts(mut self) -> Result<(OwnedAllocationHandle, crate::private::PrivateReservation)> {
        let handle = self
            .handle
            .take()
            .ok_or_else(|| Error::invalid("local physical allocation was already consumed"))?;
        let reservation = self
            .reservation
            .take()
            .ok_or_else(|| Error::invalid("local physical reservation was already consumed"))?;
        Ok((handle, reservation))
    }
}

impl Drop for LocalAllocation {
    fn drop(&mut self) {
        let handle = self.handle.take();
        let reservation = self.reservation.take();
        if let Some(handle) = handle {
            if reclaim::discarding() {
                drop(handle);
                drop(reservation);
                return;
            }
            let raw = handle.into_raw();
            if raw != 0 {
                reclaim::defer(move |reclaim| {
                    let result = match driver() {
                        Ok(driver) => {
                            let op = crate::driver_gate::enter_driver_op(reclaim, "cuMemRelease");
                            // SAFETY: `raw` is this unmapped `LocalAllocation`'s sole handle.
                            driver.check(unsafe { driver.mem_release(&op, raw) }, "cuMemRelease")
                        }
                        Err(error) => Err(error),
                    };
                    // Drop the private reservation strictly after `cuMemRelease` returns HBM.
                    drop(reservation);
                    result
                });
                return;
            }
        }
        drop(reservation);
    }
}

/// Access role of one segment inside a contiguous [`DualMapping`] virtual reservation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SegmentKind {
    /// Permanently unmapped virtual address guard hole: zero physical memory, faults
    /// (`CUDA_ERROR_ILLEGAL_ADDRESS`) on any kernel read or write. Cannot be mapped.
    Guard,
    /// Dual-mapped segment: mapped [`Protection::ReadOnly`] in the kernel-facing VA range and
    /// [`Protection::ReadWrite`] in the base-private write alias, both backed by the exact same
    /// single physical `CUmemGenericAllocationHandle`.
    DualReadOnly,
    /// Single-mapped [`Protection::ReadWrite`] segment in the kernel-facing VA range (no
    /// base-private write alias; e.g. `MutableArena`, step pages, or mutable per-page suffix).
    ReadWrite,
}

/// Physical backing of one mapped segment inside a [`DualMapping`].
#[derive(Clone)]
pub(super) enum SegmentBacking {
    /// Imported (`cuMemImportFromShareableHandle`) or process-local (`cuMemCreate` with
    /// `CU_MEM_HANDLE_TYPE_NONE`) physical allocation handle.
    Owned(Arc<OwnedAllocationHandle>),
    /// Exportable physical allocation created by this mapping (`PhysicalAllocation::create`),
    /// mapped directly through its single creating `CUmemGenericAllocationHandle`.
    Created(Arc<PhysicalAllocation>),
    /// One or more resident [`PhysicalAllocation`] slabs from [`crate::runtime::SlabPool`] mapped
    /// back-to-back at `offset = 0` inside this segment (zero `cuMemCreate` / `cuMemRelease` while
    /// the pool retains its `Arc`s).
    Slabs(Vec<Arc<PhysicalAllocation>>),
}

impl SegmentBacking {
    /// Resolves `(raw_handle, sub_bytes)` pairs to map contiguously back-to-back starting at
    /// `offset = 0` within a segment of length `bytes`.
    fn map_spans(&self, bytes: usize) -> Result<Vec<(u64, usize)>> {
        match self {
            Self::Owned(owned) => Ok(vec![(owned.raw(), bytes)]),
            Self::Created(created) => {
                let raw = created.raw_handle().ok_or_else(|| {
                    Error::invalid("physical allocation handle was already released")
                })?;
                Ok(vec![(raw, bytes)])
            }
            Self::Slabs(slabs) => {
                if slabs.is_empty() {
                    return Err(Error::invalid("slab backing requires at least one slab"));
                }
                let mut spans = Vec::with_capacity(slabs.len());
                let mut total = 0usize;
                for alloc in slabs {
                    let raw = alloc.raw_handle().ok_or_else(|| {
                        Error::invalid("slab physical allocation handle was already released")
                    })?;
                    let len = alloc.len();
                    total = total
                        .checked_add(len)
                        .ok_or_else(|| Error::invalid("slab backing byte length overflows"))?;
                    spans.push((raw, len));
                }
                if total != bytes {
                    return Err(Error::invalid(format!(
                        "slab backing totals {total} bytes, expected {bytes} bytes"
                    )));
                }
                Ok(spans)
            }
        }
    }
}

/// Validates that `slabs` is non-empty, every slab belongs to `device`, every slab is live, and
/// their combined lengths equal `expected_bytes`.
fn validate_slab_spans(
    device: DeviceId,
    expected_bytes: usize,
    slab_meta: &[(DeviceId, usize, bool)],
) -> Result<()> {
    if slab_meta.is_empty() {
        return Err(Error::invalid(
            "map_allocation_segments requires at least one physical slab",
        ));
    }
    let mut total = 0usize;
    for &(slab_device, len, live) in slab_meta {
        if slab_device != device {
            return Err(Error::invalid(format!(
                "slab on {slab_device} cannot map into dual mapping on {device}"
            )));
        }
        if !live {
            return Err(Error::invalid(
                "slab physical allocation handle was already released",
            ));
        }
        if len == 0 {
            return Err(Error::invalid("slab length must be positive"));
        }
        total = total
            .checked_add(len)
            .ok_or_else(|| Error::invalid("slab lengths overflow"))?;
    }
    if total != expected_bytes {
        return Err(Error::invalid(format!(
            "slab lengths total {total} bytes, expected {expected_bytes} bytes for segment"
        )));
    }
    Ok(())
}

/// Maps `spans` (`(raw_handle, len)`) contiguously starting at `base_addr` with `offset = 0`
/// (satisfying CUDA VMM's `offset == 0` contract). Unwinds any already-mapped prefix on failure.
fn map_contiguous_spans(
    background: &Background,
    driver: &Driver,
    base_addr: u64,
    spans: &[(u64, usize)],
) -> Result<()> {
    let mut mapped_bytes = 0usize;
    for &(raw, len) in spans {
        let addr = base_addr + mapped_bytes as u64;
        let map_res = {
            let gate = crate::driver_gate::enter_driver_op(background, "cuMemMap");
            driver.check(
                // SAFETY: `[addr, addr + len)` lies inside the reserved unmapped range; `offset == 0`.
                unsafe { driver.mem_map(&gate, addr, len, 0, raw, 0) },
                "cuMemMap",
            )
        };
        if let Err(error) = map_res {
            if mapped_bytes > 0 {
                let gate = crate::driver_gate::enter_driver_op(background, "cuMemUnmap");
                // SAFETY: unwind the fresh prefix mapped above before returning the error.
                let _ = unsafe { driver.mem_unmap(&gate, base_addr, mapped_bytes) };
            }
            return Err(error);
        }
        mapped_bytes += len;
    }
    Ok(())
}

/// Pure planned layout of one segment inside a [`DualMapping`], separated from driver calls so
/// layout invariants and multi-segment write-span resolution are unit-tested without a GPU.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct DualSegmentPlan {
    kernel_offset: usize,
    rw_offset: Option<usize>,
    reserved: usize,
    kind: SegmentKind,
}

/// Computes the contiguous `kernel_range` layout and guarded `rw_range` layout for `segments`.
///
/// Adjacent [`SegmentKind::DualReadOnly`] segments remain contiguous in `rw_range` so multi-segment
/// blocks (such as KV blocks straddling 2 MiB segments in `ImmutableArena`) resolve to one
/// contiguous `Lease<ReadWrite>`. Runs of `DualReadOnly` segments separated by a `Guard` or
/// `ReadWrite` segment are separated by a `granularity`-byte guard hole in `rw_range`, and
/// `rw_range` is flanked by leading and trailing `granularity`-byte guard holes whenever at least
/// one `DualReadOnly` segment exists.
fn compute_dual_layout(
    segments: &[(usize, SegmentKind)],
    granularity: usize,
) -> Result<(Vec<DualSegmentPlan>, usize, Option<usize>)> {
    if granularity == 0 {
        return Err(Error::invalid("VMM granularity must be positive"));
    }
    if segments.is_empty()
        || segments
            .iter()
            .any(|&(bytes, _)| bytes == 0 || !bytes.is_multiple_of(granularity))
    {
        return Err(Error::invalid(format!(
            "dual-mapping segments must be positive multiples of the {granularity}-byte granularity"
        )));
    }

    let has_dual = segments
        .iter()
        .any(|&(_, kind)| kind == SegmentKind::DualReadOnly);
    let mut plans = Vec::with_capacity(segments.len());
    let mut kernel_total = 0_usize;
    let mut rw_total = if has_dual { granularity } else { 0 };
    let mut seen_dual = false;
    let mut need_rw_gap = false;

    for &(bytes, kind) in segments {
        let rw_offset = match kind {
            SegmentKind::DualReadOnly => {
                if need_rw_gap {
                    rw_total = rw_total
                        .checked_add(granularity)
                        .ok_or_else(|| Error::invalid("dual-mapping write alias size overflows"))?;
                    need_rw_gap = false;
                }
                let at = rw_total;
                rw_total = rw_total
                    .checked_add(bytes)
                    .ok_or_else(|| Error::invalid("dual-mapping write alias size overflows"))?;
                seen_dual = true;
                Some(at)
            }
            SegmentKind::Guard | SegmentKind::ReadWrite => {
                if seen_dual {
                    need_rw_gap = true;
                }
                None
            }
        };
        plans.push(DualSegmentPlan {
            kernel_offset: kernel_total,
            rw_offset,
            reserved: bytes,
            kind,
        });
        kernel_total = kernel_total
            .checked_add(bytes)
            .ok_or_else(|| Error::invalid("dual-mapping kernel range size overflows"))?;
    }

    let rw_total = if has_dual {
        let end = rw_total
            .checked_add(granularity)
            .ok_or_else(|| Error::invalid("dual-mapping write alias size overflows"))?;
        Some(end)
    } else {
        None
    };

    Ok((plans, kernel_total, rw_total))
}

type DualViewTable = (Option<u64>, Box<[(DualSegmentPlan, AtomicUsize)]>);

/// Lock-free read view of a [`DualMapping`]'s immutable VA geometry and atomically updated
/// per-segment residency.
///
/// Allows foreground workers to resolve base-private [`Lease<ReadWrite>`] write aliases and query
/// [`Self::is_mapped`] without acquiring the mutex guarding background VMM driver mutations.
#[derive(Clone)]
pub struct DualView(Arc<DualViewTable>);

impl DualView {
    fn from_plans(rw_address: Option<u64>, plans: &[DualSegmentPlan]) -> Self {
        let entries: Box<[(DualSegmentPlan, AtomicUsize)]> = plans
            .iter()
            .copied()
            .map(|plan| (plan, AtomicUsize::new(0)))
            .collect::<Vec<_>>()
            .into_boxed_slice();
        Self(Arc::new((rw_address, entries)))
    }

    fn set_mapped(&self, index: usize, bytes: usize) {
        if let Some((_, mapped)) = self.0.1.get(index) {
            mapped.store(bytes, Ordering::Release);
        }
    }

    fn clear_all(&self) {
        for (_, mapped) in self.0.1.iter() {
            mapped.store(0, Ordering::Release);
        }
    }

    /// Whether segment `index` currently has physical storage mapped.
    pub fn is_mapped(&self, index: usize) -> bool {
        self.0
            .1
            .get(index)
            .is_some_and(|(_, mapped)| mapped.load(Ordering::Acquire) > 0)
    }

    /// Byte offset of segment `index` within `kernel_range`.
    pub fn segment_offset(&self, index: usize) -> Option<usize> {
        self.0.1.get(index).map(|(plan, _)| plan.kernel_offset)
    }

    /// Reserved byte length of segment `index`.
    pub fn segment_reserved(&self, index: usize) -> Option<usize> {
        self.0.1.get(index).map(|(plan, _)| plan.reserved)
    }

    /// Access role of segment `index`.
    pub fn segment_kind(&self, index: usize) -> Option<SegmentKind> {
        self.0.1.get(index).map(|(plan, _)| plan.kind)
    }

    /// Pure lock-free span resolver translating `[kernel_offset, kernel_offset + bytes)` into an
    /// `rw_range` offset and length, verifying every touched segment is a mapped
    /// [`SegmentKind::DualReadOnly`] segment contiguous in both `kernel_range` and `rw_range`.
    fn resolve_write_span_offsets(&self, kernel_offset: u64, bytes: u64) -> Result<(u64, usize)> {
        let entries = &self.0.1;
        let end = kernel_offset
            .checked_add(bytes)
            .ok_or_else(|| Error::invalid("write span offset overflows"))?;
        let len = usize::try_from(bytes)
            .map_err(|_| Error::invalid("write span larger than address space"))?;

        // `entries` is strictly sorted and contiguous by ascending `kernel_offset` (`reserved > 0`),
        // so binary search locates the unique segment covering `kernel_offset` in O(log N).
        let idx = entries.partition_point(|(seg, _)| {
            (seg.kernel_offset as u64).saturating_add(seg.reserved as u64) <= kernel_offset
        });
        let start_idx = (idx < entries.len()
            && kernel_offset >= entries[idx].0.kernel_offset as u64
            && kernel_offset
                < (entries[idx].0.kernel_offset as u64)
                    .saturating_add(entries[idx].0.reserved as u64))
        .then_some(idx)
        .ok_or_else(|| {
            Error::invalid(format!(
                "kernel offset {kernel_offset:#x} lies outside the dual mapping"
            ))
        })?;

        let (first, first_slot) = &entries[start_idx];
        if first.kind != SegmentKind::DualReadOnly {
            return Err(Error::invalid(format!(
                "segment {start_idx} has role {:?}, not DualReadOnly",
                first.kind
            )));
        }
        let first_mapped = first_slot.load(Ordering::Acquire);
        if first_mapped == 0 {
            return Err(Error::invalid(format!("segment {start_idx} is not mapped")));
        }
        let first_rw = first.rw_offset.ok_or_else(|| {
            Error::invalid(format!("segment {start_idx} has no write alias offset"))
        })?;
        let first_mapped_end = first.kernel_offset as u64 + first_mapped as u64;
        if kernel_offset >= first_mapped_end && !(bytes == 0 && kernel_offset == first_mapped_end) {
            return Err(Error::invalid(format!(
                "kernel offset {kernel_offset:#x} lies in the unmapped tail of segment {start_idx}"
            )));
        }

        let delta = kernel_offset - first.kernel_offset as u64;
        let rw_offset = first_rw as u64 + delta;
        if bytes == 0 || end <= first_mapped_end {
            return Ok((rw_offset, len));
        }

        // Spans past `start_idx`: verify every covered segment is mapped `DualReadOnly` and
        // contiguous in both `kernel_range` and `rw_range`.
        if first_mapped != first.reserved {
            return Err(Error::invalid(format!(
                "write span crosses the unmapped tail of partially mapped segment {start_idx}"
            )));
        }
        let mut prev_kernel_end = first_mapped_end;
        let mut prev_rw_end = first_rw as u64 + first_mapped as u64;
        for (idx, (seg, slot)) in entries.iter().enumerate().skip(start_idx + 1) {
            if seg.kind != SegmentKind::DualReadOnly {
                return Err(Error::invalid(format!(
                    "write span crosses non-DualReadOnly segment {idx} ({:?})",
                    seg.kind
                )));
            }
            let seg_mapped = slot.load(Ordering::Acquire);
            if seg_mapped == 0 {
                return Err(Error::invalid(format!(
                    "write span crosses unmapped segment {idx}"
                )));
            }
            let seg_kernel = seg.kernel_offset as u64;
            let seg_rw = seg
                .rw_offset
                .ok_or_else(|| Error::invalid(format!("segment {idx} has no write alias offset")))?
                as u64;
            if seg_kernel != prev_kernel_end || seg_rw != prev_rw_end {
                return Err(Error::invalid(format!(
                    "write span crosses a discontinuity before segment {idx}"
                )));
            }
            let seg_mapped_end = seg_kernel + seg_mapped as u64;
            if end <= seg_mapped_end {
                return Ok((rw_offset, len));
            }
            if seg_mapped != seg.reserved {
                return Err(Error::invalid(format!(
                    "write span crosses the unmapped tail of partially mapped segment {idx}"
                )));
            }
            prev_kernel_end = seg_mapped_end;
            prev_rw_end = seg_rw + seg_mapped as u64;
        }

        Err(Error::invalid(format!(
            "write span [{kernel_offset:#x}, {end:#x}) reaches past the dual mapping"
        )))
    }

    /// Base-private [`Lease<ReadWrite>`] for `[kernel_offset, kernel_offset + bytes)`, sharing
    /// `owner`, resolved lock-free against the mapping's immutable VA layout and atomic segment
    /// residency table.
    ///
    /// # Safety
    ///
    /// `owner` must keep the parent [`DualMapping`] alive for at least as long as any clone of
    /// `owner` exists (for example, `Arc<Storage>` holding `Mutex<DualMapping<P>>`).
    pub unsafe fn write_lease_at_with<T: Any + Send + Sync>(
        &self,
        owner: Arc<T>,
        kernel_offset: u64,
        bytes: u64,
    ) -> Result<Lease<ReadWrite>> {
        let rw_base = self
            .0
            .0
            .ok_or_else(|| Error::invalid("dual mapping holds no write alias"))?;
        let (rw_offset, len) = self.resolve_write_span_offsets(kernel_offset, bytes)?;
        let range = DeviceRange::new(DevicePtr::from_address(rw_base + rw_offset), len);
        // SAFETY: `range` lies inside mapped contiguous `DualReadOnly` segments of `rw_range`,
        // and `owner` keeps the backing `DualMapping` alive for every clone of this lease.
        Ok(unsafe { Lease::<ReadWrite>::new_read_write(owner, range) })
    }
}

/// Out-of-lock VA unmap lifecycle of a [`DualSegment`] slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SlotUnmapState {
    /// Slot is not executing a detached unmap and may be mapped when unbacked.
    Idle,
    /// A [`DetachedReleaseUnmap`] is executing `cuMemUnmap` on this slot outside the mapping lock.
    Unmapping,
    /// A detached unmap failed partway or was abandoned on unwind; VA reuse is permanently refused.
    Poisoned,
}

/// One segment's runtime state inside a [`DualMapping`].
struct DualSegment<P = ()> {
    kernel_offset: usize,
    rw_offset: Option<usize>,
    reserved: usize,
    /// Currently mapped bytes (`<= reserved`; reset to `reserved` when unmapped).
    mapped: usize,
    kind: SegmentKind,
    kernel_protection: Protection,
    /// True while this segment's kernel-facing VA alias is mapped in CUDA VMM.
    kernel_mapped: bool,
    /// True while this segment's base-private writable VA alias ([`SegmentKind::DualReadOnly`])
    /// is mapped in CUDA VMM.
    rw_mapped: bool,
    /// Out-of-lock detached unmap barrier state for this VA slot.
    unmap_state: SlotUnmapState,
    backing: Option<SegmentBacking>,
    /// Pre-booked private-ledger reservation for locally created segments (`create_segment_local`,
    /// `create_segment_within`), dropped only after `cuMemRelease` completes.
    reservation: Option<crate::private::PrivateReservation>,
    /// Permission-map region for this segment's kernel-facing VA (present for `Guard` segments
    /// from reservation, and for mappable segments while mapped).
    kernel_region: Option<Region>,
    /// Permission-map region for this segment's base-private writable alias (present for mapped
    /// [`SegmentKind::DualReadOnly`] segments).
    rw_region: Option<Region>,
    /// Caller-owned per-segment metadata (such as slab leases and buffer registrations) carried
    /// atomically with the physical backing across move, park, remap, rollback, and release.
    payload: Option<P>,
    /// True while this segment is a temporary old-address alias created by
    /// [`DualMapping::alias_segments`] whose primary ownership (`reservation`, `payload`) has
    /// already moved to its destination slot. Excluded from [`DualMapping::mapped_bytes`].
    is_alias: bool,
}

impl<P> DualSegment<P> {
    /// True when this segment holds physical backing and every expected VA alias (`kernel` plus
    /// `rw` for [`SegmentKind::DualReadOnly`]) is currently mapped.
    fn is_fully_mapped(&self) -> bool {
        self.backing.is_some() && self.kernel_mapped && (self.rw_offset.is_none() || self.rw_mapped)
    }
}

/// Unmapped physical segment parked in [`DualMapping`]'s shared free pool for zero-allocation
/// on-demand mapping (`map_parked_indices`) or migration without HBM churn.
struct ParkedSegment<P = ()> {
    bytes: usize,
    backing: SegmentBacking,
    reservation: Option<crate::private::PrivateReservation>,
    payload: Option<P>,
}

/// Immutable per-slot geometry snapshotted when validating a VMM map or migration batch.
#[derive(Clone, Copy)]
struct DualSlotTarget {
    index: usize,
    kernel_offset: usize,
    rw_target: Option<(usize, u64)>,
    reserved: usize,
    bytes: usize,
    protection: Protection,
}

/// Validated unmapped segment slot(s) prepared for CUDA VMM allocation, import, `cuMemMap`, and
/// `cuMemSetAccess`.
struct DualMapReservation {
    device: DeviceId,
    kernel_address: u64,
    rw_address: Option<u64>,
    access: Arc<[DeviceId]>,
    slots: Vec<DualSlotTarget>,
}

/// Staged segment mappings ready for O(k) metadata commit into [`DualSlotTable`].
struct DualMappedBatch<P = ()> {
    staged: Vec<StagedMap<P>>,
}

/// Pre-authorized unmap work prepared from [`DualSlotTable`].
struct DualUnmapPlan {
    device: DeviceId,
    authorized: Vec<usize>,
    rw_spans: Vec<(u64, usize, usize)>,
    kernel_spans: Vec<(u64, usize, usize)>,
    needs_rw: Vec<bool>,
    needs_kernel: Vec<bool>,
    check_result: Result<()>,
}

/// One slot detached from [`DualMapping`] for out-of-lock `cuMemUnmap` execution.
struct DetachedReleaseSlot<P = ()> {
    index: usize,
    kernel_addr: u64,
    rw_addr: Option<u64>,
    backing: SegmentBacking,
    reservation: Option<crate::private::PrivateReservation>,
    kernel_region: Option<Region>,
    rw_region: Option<Region>,
    payload: Option<P>,
}

/// Detached VMM unmap work produced by [`DualMapping::detach_release_segments`].
///
/// The VA slots are already marked unmapping inside [`DualMapping`] and removed from [`DualView`]
/// so the caller can drop its mapping, VMM-gate, and structural locks before running `cuMemUnmap`.
/// Call [`Self::execute`] outside all locks, then pass `executed.clean_indices` back to
/// [`DualMapping::finish_detached_unmap`].
///
/// If dropped unexecuted (for example on panic unwind), all detached backings, reservations,
/// permission regions, and payloads are quarantined so physical HBM is never released while still
/// mapped into device VA.
#[must_use]
pub struct DetachedReleaseUnmap<P: Send + 'static = ()> {
    plan: Option<DualUnmapPlan>,
    slots: Vec<DetachedReleaseSlot<P>>,
}

/// Output of [`DetachedReleaseUnmap::execute`]: cleanly unmapped and poisoned slot indices for
/// [`DualMapping::finish_detached_unmap`], detached physical handles for `cuda-reclaim`, and
/// caller payloads to retire onto `released` before releasing.
#[must_use]
pub struct ExecutedReleaseUnmap<P = ()> {
    pub clean_indices: Vec<usize>,
    pub poisoned_indices: Vec<usize>,
    pub released: ReleasedSegments,
    pub payloads: Vec<P>,
}

impl<P: Send + 'static> DetachedReleaseUnmap<P> {
    fn empty() -> Self {
        Self {
            plan: None,
            slots: Vec::new(),
        }
    }

    /// Whether there are no slots to unmap.
    pub fn is_empty(&self) -> bool {
        self.slots.is_empty()
    }

    /// Slot indices detached in this unmap batch.
    pub fn indices(&self) -> Vec<usize> {
        self.slots.iter().map(|slot| slot.index).collect()
    }

    /// Executes per-segment `cuMemUnmap` outside all mapping locks and collects detached physical
    /// handles and caller payloads. Slots whose aliases fail to unmap are quarantined and reported
    /// in `poisoned_indices` so their VA slots transition to permanently poisoned without hanging
    /// waiters.
    pub fn execute(mut self, reclaim: &Reclaim) -> ExecutedReleaseUnmap<P> {
        let Some(plan) = self.plan.take() else {
            return ExecutedReleaseUnmap {
                clean_indices: Vec::new(),
                poisoned_indices: Vec::new(),
                released: ReleasedSegments::empty(),
                payloads: Vec::new(),
            };
        };
        let slots = std::mem::take(&mut self.slots);
        let outcome = plan.execute(reclaim);
        Self::finish_outcome(slots, outcome)
    }

    fn finish_outcome(
        slots: Vec<DetachedReleaseSlot<P>>,
        outcome: DualUnmapOutcome,
    ) -> ExecutedReleaseUnmap<P> {
        let mut result = outcome.check_result.and(outcome.unmap_result);
        let mut clean_indices = Vec::with_capacity(slots.len());
        let mut poisoned_indices = Vec::new();
        let mut payloads = Vec::with_capacity(slots.len());
        let mut items = Vec::with_capacity(slots.len());

        for (pos, mut slot) in slots.into_iter().enumerate() {
            if outcome.needs_rw[pos] && outcome.rw_unmapped[pos] {
                if let Some(region) = slot.rw_region.take()
                    && let Err((region, error)) = region.retire_and_unmap()
                {
                    region.leak();
                    result = result.and(Err(error));
                }
                if let Some(addr) = slot.rw_addr {
                    crate::trace::release(crate::trace::Range::Address(addr));
                    crate::trace::unmap(crate::trace::Range::Address(addr));
                }
            }
            if outcome.needs_kernel[pos] && outcome.kernel_unmapped[pos] {
                if let Some(region) = slot.kernel_region.take()
                    && let Err((region, error)) = region.retire_and_unmap()
                {
                    region.leak();
                    result = result.and(Err(error));
                }
                crate::trace::release(crate::trace::Range::Address(slot.kernel_addr));
                crate::trace::unmap(crate::trace::Range::Address(slot.kernel_addr));
            }

            let rw_done = !outcome.needs_rw[pos] || outcome.rw_unmapped[pos];
            let kernel_done = !outcome.needs_kernel[pos] || outcome.kernel_unmapped[pos];
            if rw_done && kernel_done {
                clean_indices.push(slot.index);
                if let Some(payload) = slot.payload.take() {
                    payloads.push(payload);
                }
                items.push(ReleasedItem::Dual {
                    backing: slot.backing,
                    reservation: slot.reservation,
                });
            } else {
                poisoned_indices.push(slot.index);
                if let Some(region) = slot.kernel_region.take() {
                    region.leak();
                }
                if let Some(region) = slot.rw_region.take() {
                    region.leak();
                }
                reclaim::quarantine(slot);
            }
        }

        let unmap_result = match result {
            Ok(()) => Ok(()),
            Err(cause) if !clean_indices.is_empty() || !poisoned_indices.is_empty() => {
                Err(Error::PartialUnmap {
                    detached: clean_indices.len(),
                    partial: poisoned_indices.len(),
                    cause: Box::new(cause),
                })
            }
            Err(cause) => Err(cause),
        };

        ExecutedReleaseUnmap {
            clean_indices,
            poisoned_indices,
            released: ReleasedSegments {
                unmap_result,
                items,
                deferred_payloads: Vec::new(),
            },
            payloads,
        }
    }
}

impl<P: Send + 'static> Drop for DetachedReleaseUnmap<P> {
    fn drop(&mut self) {
        if self.slots.is_empty() {
            return;
        }
        let mut slots = std::mem::take(&mut self.slots);
        for slot in &mut slots {
            if let Some(region) = slot.kernel_region.take() {
                region.leak();
            }
            if let Some(region) = slot.rw_region.take() {
                region.leak();
            }
        }
        reclaim::quarantine(slots);
    }
}

/// Result of executing a [`DualUnmapPlan`], consumed by [`DualSlotTable::commit_unmap_release`]
/// or [`DualSlotTable::commit_unmap_park`].
struct DualUnmapOutcome {
    authorized: Vec<usize>,
    needs_rw: Vec<bool>,
    needs_kernel: Vec<bool>,
    rw_unmapped: Vec<bool>,
    kernel_unmapped: Vec<bool>,
    check_result: Result<()>,
    unmap_result: Result<()>,
}

/// Structured result of [`DualMapping::park_range_commit`] and
/// [`DualMapping::move_segments_range_commit`], reporting exact per-slot disposition and returning
/// detached caller payloads so callers drop payloads and re-register intact slots outside the
/// mapping mutex without maintaining parallel index-aligned containers.
#[must_use]
pub struct DualParkCommit<P = ()> {
    /// `Ok(())` when every segment completed its park or move; `Err(Error::PartialUnmap { .. })`
    /// when any alias was unmapped before failing, or the underlying `Err` when every source
    /// segment remained completely intact.
    pub result: Result<()>,
    /// Detached physical handles whose `cuMemRelease` must run outside the mapping mutex before
    /// dropping `detached_payloads` when `result` is `Err` (empty on `Ok(())`).
    pub orphaned: ReleasedSegments,
    /// Caller payloads detached from slots whose physical backing was cleared on failure: callers
    /// must drop these strictly after `orphaned.release()` and outside any mutex. Empty on `Ok(())`.
    pub detached_payloads: Vec<P>,
    /// Slot indices whose backing was permanently detached/cleared on failure (`result.is_err()`).
    /// Empty on `Ok(())`.
    pub detached_indices: Vec<usize>,
    /// Slot indices that remained fully mapped on their original slots after failure
    /// (`result.is_err()`): callers may re-register matching buffer bindings. Empty on `Ok(())`.
    pub intact_indices: Vec<usize>,
    /// Slot indices left half-unmapped (`kernel_mapped != rw_mapped`) after a partial failure
    /// (`result.is_err()`). Empty on `Ok(())`.
    pub partial_indices: Vec<usize>,
}

impl<P> DualParkCommit<P> {
    /// Whether any segment lost at least one VA alias mapping before failing, meaning device
    /// address space diverged from the caller's pre-operation model.
    pub fn has_unmapped_loss(&self) -> bool {
        !self.detached_indices.is_empty() || !self.partial_indices.is_empty()
    }
}

/// Detached source segment state carried across a [`DualMovePlan`].
struct DualMoveSource<P = ()> {
    target: DualSlotTarget,
    backing: SegmentBacking,
    reservation: Option<crate::private::PrivateReservation>,
    kernel_region: Option<Region>,
    rw_region: Option<Region>,
    payload: Option<P>,
}

/// Pre-authorized range-migration plan executing per-segment `cuMemUnmap`, `cuMemMap`,
/// `cuMemSetAccess`, and any rollback remap.
struct DualMovePlan<P = ()> {
    device: DeviceId,
    kernel_address: u64,
    rw_address: Option<u64>,
    access: Arc<[DeviceId]>,
    sources: Vec<DualMoveSource<P>>,
    destinations: Vec<DualSlotTarget>,
}

/// Result of executing a [`DualMovePlan`], consumed by [`DualSlotTable::commit_move_range`].
struct DualMoveOutcome<P = ()> {
    kind: DualMoveOutcomeKind<P>,
}

enum DualMoveOutcomeKind<P = ()> {
    Noop,
    Moved {
        src_indices: Vec<usize>,
        staged_dst: Vec<StagedMap<P>>,
    },
    RestoreIntact {
        sources: Vec<DualMoveSource<P>>,
        error: Error,
    },
    UnmapFailed {
        cleared_src: Vec<usize>,
        orphaned: ReleasedSegments,
        detached_payloads: Vec<P>,
        /// `(source, kernel_still_mapped, rw_still_mapped)` for source slots not fully unmapped.
        surviving: Vec<(DualMoveSource<P>, bool, bool)>,
        error: Error,
    },
    RolledBack {
        src_indices: Vec<usize>,
        remapped_src: Vec<StagedMap<P>>,
        orphaned: ReleasedSegments,
        detached_payloads: Vec<P>,
        error: Error,
    },
}

/// Pre-validated parked-segment mapping plan carrying selected [`ParkedSegment`] entries and their
/// caller payloads across `cuMemMap` and `cuMemSetAccess`.
struct DualMapParkedPlan<P = ()> {
    reservation: DualMapReservation,
    selected: Vec<(usize, ParkedSegment<P>)>,
}

/// Result of executing a [`DualMapParkedPlan`], consumed by [`DualSlotTable::commit_map_parked`].
struct DualMapParkedOutcome<P = ()> {
    kind: DualMapParkedOutcomeKind<P>,
}

enum DualMapParkedOutcomeKind<P = ()> {
    Mapped(DualMappedBatch<P>),
    Failed {
        restored: Vec<(usize, ParkedSegment<P>)>,
        error: Error,
    },
}

/// Input entry to the unified transactional batch mapping core.
struct PendingMap<P = ()> {
    index: usize,
    bytes: usize,
    backing: SegmentBacking,
    reservation: Option<crate::private::PrivateReservation>,
    payload: Option<P>,
}

/// Validated entry ready for [`map_targets_in_context`] in ascending kernel-offset order, carrying
/// its caller `order` so rollback restores the exact input vector.
struct PlannedMap<P = ()> {
    order: usize,
    entry: PendingMap<P>,
    kernel_offset: usize,
    rw_target: Option<(usize, u64)>,
    protection: Protection,
    spans: Vec<(u64, usize)>,
}

/// Staged entry whose driver mappings and `AddressSpace` regions succeeded, ready to commit into
/// `DualSlotTable::segments`.
struct StagedMap<P = ()> {
    order: usize,
    index: usize,
    kernel_offset: usize,
    kernel_addr: u64,
    rw_target: Option<(usize, u64)>,
    bytes: usize,
    protection: Protection,
    kernel_region: Region,
    rw_region: Option<Region>,
    backing: SegmentBacking,
    reservation: Option<crate::private::PrivateReservation>,
    payload: Option<P>,
}

/// Pure host-side slot table, lock-free [`DualView`], and parked handle pool owned by
/// [`DualMapping`].
///
/// Single authoritative container for per-segment VMM state and caller payload `P` across active
/// slots and parked handles; foreground readers access [`DualView`] lock-free without acquiring
/// the caller's mapping mutex.
struct DualSlotTable<P = ()> {
    device: DeviceId,
    kernel_address: u64,
    rw_address: Option<u64>,
    /// Devices granted access to `kernel_range` (`device` first).
    access: Arc<[DeviceId]>,
    /// Lock-free geometry and per-segment mapped-byte table kept in exact sync with `segments`.
    view: DualView,
    segments: Vec<DualSegment<P>>,
    /// Unmapped physical handles parked in the shared free pool (zero VA mapping cost; `front`
    /// serves low-ordinal `ImmutableArena` slots and `back` serves high-ordinal `MutableArena`).
    parked: VecDeque<ParkedSegment<P>>,
}

impl<P> DualSlotTable<P> {
    fn new(
        device: DeviceId,
        kernel_address: u64,
        rw_address: Option<u64>,
        access: Arc<[DeviceId]>,
        plans: Vec<DualSegmentPlan>,
    ) -> Result<Self> {
        let view = DualView::from_plans(rw_address, &plans);
        let mut segments: Vec<DualSegment<P>> = Vec::with_capacity(plans.len());
        for plan in plans {
            let kernel_region = if plan.kind == SegmentKind::Guard {
                match Region::map(
                    device,
                    kernel_address + plan.kernel_offset as u64,
                    plan.reserved,
                    RegionAccess::Guard,
                ) {
                    Ok(region) => Some(region),
                    Err(error) => {
                        for seg in segments {
                            if let Some(region) = seg.kernel_region {
                                let _ = region.retire_and_unmap();
                            }
                        }
                        return Err(error);
                    }
                }
            } else {
                None
            };
            segments.push(DualSegment {
                kernel_offset: plan.kernel_offset,
                rw_offset: plan.rw_offset,
                reserved: plan.reserved,
                mapped: plan.reserved,
                kind: plan.kind,
                kernel_protection: match plan.kind {
                    SegmentKind::ReadWrite => Protection::ReadWrite,
                    SegmentKind::DualReadOnly | SegmentKind::Guard => Protection::ReadOnly,
                },
                kernel_mapped: false,
                rw_mapped: false,
                unmap_state: SlotUnmapState::Idle,
                backing: None,
                reservation: None,
                kernel_region,
                rw_region: None,
                payload: None,
                is_alias: false,
            });
        }
        Ok(Self {
            device,
            kernel_address,
            rw_address,
            access,
            view,
            segments,
            parked: VecDeque::new(),
        })
    }

    fn prepare_map_slots(
        &mut self,
        slots: &[(usize, Option<usize>)],
    ) -> Result<DualMapReservation> {
        let mut targets = Vec::with_capacity(slots.len());
        let mut seen: Vec<usize> = Vec::with_capacity(slots.len());
        for &(index, opt_bytes) in slots {
            let target = self.validate_map_slot(index, opt_bytes)?;
            seen.push(index);
            targets.push(target);
        }
        seen.sort_unstable();
        if let Some(dup) = seen.windows(2).find(|pair| pair[0] == pair[1]) {
            return Err(Error::invalid(format!(
                "duplicate segment index {} in DualMapping batch map",
                dup[0]
            )));
        }
        Ok(DualMapReservation {
            device: self.device,
            kernel_address: self.kernel_address,
            rw_address: self.rw_address,
            access: Arc::clone(&self.access),
            slots: targets,
        })
    }

    fn commit_mapped(&mut self, batch: DualMappedBatch<P>) {
        for item in batch.staged {
            let seg = &mut self.segments[item.index];
            seg.mapped = item.bytes;
            seg.kernel_mapped = true;
            seg.rw_mapped = item.rw_target.is_some();
            seg.backing = Some(item.backing);
            seg.reservation = item.reservation;
            seg.kernel_region = Some(item.kernel_region);
            seg.rw_region = item.rw_region;
            seg.payload = item.payload;
            self.view.set_mapped(item.index, item.bytes);
            if let Some((_, rw_addr)) = item.rw_target {
                crate::trace::map_range(
                    crate::trace::Range::Address(rw_addr),
                    item.bytes as u64,
                    RegionAccess::ReadWrite,
                );
            }
            crate::trace::map_range(
                crate::trace::Range::Address(item.kernel_addr),
                item.bytes as u64,
                region_access(item.protection),
            );
        }
    }

    fn prepare_unmap_release(&mut self, indices: &[usize]) -> Result<DualUnmapPlan> {
        let mut unique: Vec<usize> = Vec::with_capacity(indices.len());
        for &index in indices {
            let Some(seg) = self.segments.get(index) else {
                return Err(Error::invalid(format!("segment {index} does not exist")));
            };
            if seg.backing.is_some() {
                unique.push(index);
            }
        }
        unique.sort_unstable();
        unique.dedup();
        if unique.is_empty() {
            return Ok(DualUnmapPlan::empty(self.device, Ok(())));
        }

        let mut check_result = Ok(());
        let mut authorized: Vec<usize> = Vec::with_capacity(unique.len());
        for index in unique {
            let seg = &self.segments[index];
            let mut regions: Vec<&Region> = Vec::with_capacity(2);
            if let Some(region) = seg.rw_region.as_ref() {
                regions.push(region);
            }
            if let Some(region) = seg.kernel_region.as_ref() {
                regions.push(region);
            }
            match Region::check_releasable(&regions) {
                Ok(()) => authorized.push(index),
                Err(error) => check_result = check_result.and(Err(error)),
            }
        }
        Ok(self.stage_unmap_plan(authorized, check_result))
    }

    fn prepare_unmap_park_indices(&mut self, indices: &[usize]) -> Result<DualUnmapPlan> {
        if indices.is_empty() {
            return Ok(DualUnmapPlan::empty(self.device, Ok(())));
        }
        let mut seen: Vec<usize> = Vec::with_capacity(indices.len());
        for &idx in indices {
            if idx >= self.segments.len() {
                return Err(Error::invalid(format!(
                    "segment index {idx} out of bounds ({})",
                    self.segments.len()
                )));
            }
            if seen.contains(&idx) {
                return Err(Error::invalid(format!(
                    "duplicate segment index {idx} in park batch"
                )));
            }
            seen.push(idx);
            let seg = &self.segments[idx];
            if seg.backing.is_none() {
                return Err(Error::invalid(format!("segment {idx} is not mapped")));
            }
            if !seg.is_fully_mapped() {
                return Err(Error::invalid(format!(
                    "segment {idx} is partially unmapped and must be released before parking"
                )));
            }
        }

        {
            let mut regions: Vec<&Region> = Vec::with_capacity(indices.len() * 2);
            for &idx in indices {
                let seg = &self.segments[idx];
                if let Some(region) = seg.rw_region.as_ref() {
                    regions.push(region);
                }
                if let Some(region) = seg.kernel_region.as_ref() {
                    regions.push(region);
                }
            }
            Region::check_releasable(&regions)?;
        }

        Ok(self.stage_unmap_plan(seen, Ok(())))
    }

    fn detach_unmap_release(&mut self, indices: &[usize]) -> Result<DetachedReleaseUnmap<P>>
    where
        P: Send + 'static,
    {
        let mut unique: Vec<usize> = Vec::with_capacity(indices.len());
        for &index in indices {
            let Some(seg) = self.segments.get(index) else {
                return Err(Error::invalid(format!("segment {index} does not exist")));
            };
            if seg.backing.is_some() {
                unique.push(index);
            }
        }
        unique.sort_unstable();
        unique.dedup();
        if unique.is_empty() {
            return Ok(DetachedReleaseUnmap::empty());
        }

        // Validate every slot's permission-map releasability BEFORE detaching any slot so a
        // refused release leaves the mapping completely untouched.
        for &index in &unique {
            let seg = &self.segments[index];
            let mut regions: Vec<&Region> = Vec::with_capacity(2);
            if let Some(region) = seg.rw_region.as_ref() {
                regions.push(region);
            }
            if let Some(region) = seg.kernel_region.as_ref() {
                regions.push(region);
            }
            Region::check_releasable(&regions)?;
        }

        let plan = self.stage_unmap_plan(unique, Ok(()));
        let mut slots = Vec::with_capacity(plan.authorized.len());
        for &index in &plan.authorized {
            let seg = &mut self.segments[index];
            let kernel_addr = self.kernel_address + seg.kernel_offset as u64;
            let rw_addr = seg
                .rw_offset
                .and_then(|off| self.rw_address.map(|base| base + off as u64));
            let Some(backing) = seg.backing.take() else {
                continue;
            };
            seg.kernel_mapped = false;
            seg.rw_mapped = false;
            seg.unmap_state = SlotUnmapState::Unmapping;
            seg.mapped = seg.reserved;
            slots.push(DetachedReleaseSlot {
                index,
                kernel_addr,
                rw_addr,
                backing,
                reservation: seg.reservation.take(),
                kernel_region: seg.kernel_region.take(),
                rw_region: seg.rw_region.take(),
                payload: seg.payload.take(),
            });
        }
        Ok(DetachedReleaseUnmap {
            plan: Some(plan),
            slots,
        })
    }

    fn finish_detached_unmap(&mut self, clean_indices: &[usize], poisoned_indices: &[usize]) {
        for &index in clean_indices {
            if let Some(seg) = self.segments.get_mut(index) {
                seg.unmap_state = SlotUnmapState::Idle;
            }
        }
        for &index in poisoned_indices {
            if let Some(seg) = self.segments.get_mut(index) {
                seg.unmap_state = SlotUnmapState::Poisoned;
            }
        }
    }

    fn prepare_unmap_park(&mut self, start: usize, count: usize) -> Result<DualUnmapPlan> {
        if count == 0 {
            return Ok(DualUnmapPlan::empty(self.device, Ok(())));
        }
        let end = start
            .checked_add(count)
            .filter(|&end| end <= self.segments.len())
            .ok_or_else(|| {
                Error::invalid(format!(
                    "segment range [{start}, {start} + {count}) out of bounds ({})",
                    self.segments.len()
                ))
            })?;
        for idx in start..end {
            let seg = &self.segments[idx];
            if seg.backing.is_none() {
                return Err(Error::invalid(format!("segment {idx} is not mapped")));
            }
            if !seg.is_fully_mapped() {
                return Err(Error::invalid(format!(
                    "segment {idx} is partially unmapped and must be released before parking"
                )));
            }
        }

        {
            let mut regions: Vec<&Region> = Vec::with_capacity(count * 2);
            for idx in start..end {
                let seg = &self.segments[idx];
                if let Some(region) = seg.rw_region.as_ref() {
                    regions.push(region);
                }
                if let Some(region) = seg.kernel_region.as_ref() {
                    regions.push(region);
                }
            }
            Region::check_releasable(&regions)?;
        }

        let authorized: Vec<usize> = (start..end).collect();
        Ok(self.stage_unmap_plan(authorized, Ok(())))
    }

    fn commit_unmap_release(&mut self, outcome: DualUnmapOutcome) -> (ReleasedSegments, Vec<P>) {
        let applied = self.apply_unmap_outcome(outcome);
        let unmap_result = match applied.result {
            Ok(()) => Ok(()),
            Err(cause) if !applied.detached.is_empty() || !applied.partial_indices.is_empty() => {
                Err(Error::PartialUnmap {
                    detached: applied.detached.len(),
                    partial: applied.partial_indices.len(),
                    cause: Box::new(cause),
                })
            }
            Err(cause) => Err(cause),
        };
        let mut payloads = Vec::with_capacity(applied.detached.len());
        let mut items = Vec::with_capacity(applied.detached.len());
        for (_, parked) in applied.detached {
            if let Some(payload) = parked.payload {
                payloads.push(payload);
            }
            items.push(ReleasedItem::Dual {
                backing: parked.backing,
                reservation: parked.reservation,
            });
        }
        (
            ReleasedSegments {
                unmap_result,
                items,
                deferred_payloads: Vec::new(),
            },
            payloads,
        )
    }

    fn commit_unmap_park(
        &mut self,
        outcome: DualUnmapOutcome,
        front: bool,
        reverse: bool,
    ) -> DualParkCommit<P> {
        let AppliedUnmap {
            result,
            detached,
            intact_indices,
            partial_indices,
        } = self.apply_unmap_outcome(outcome);
        if let Err(cause) = result {
            let mut detached_indices = Vec::with_capacity(detached.len());
            let mut detached_payloads = Vec::with_capacity(detached.len());
            let mut items = Vec::with_capacity(detached.len());
            for (index, parked) in detached {
                detached_indices.push(index);
                if let Some(payload) = parked.payload {
                    detached_payloads.push(payload);
                }
                items.push(ReleasedItem::Dual {
                    backing: parked.backing,
                    reservation: parked.reservation,
                });
            }
            let error = if !detached_indices.is_empty() || !partial_indices.is_empty() {
                Error::PartialUnmap {
                    detached: detached_indices.len(),
                    partial: partial_indices.len(),
                    cause: Box::new(cause),
                }
            } else {
                cause
            };
            return DualParkCommit {
                result: Err(error),
                orphaned: ReleasedSegments {
                    unmap_result: Ok(()),
                    items,
                    deferred_payloads: Vec::new(),
                },
                detached_payloads,
                detached_indices,
                intact_indices,
                partial_indices,
            };
        }
        let mut items: Vec<ParkedSegment<P>> = detached.into_iter().map(|(_, p)| p).collect();
        if reverse {
            items.reverse();
        }
        for parked in items {
            if front {
                self.parked.push_front(parked);
            } else {
                self.parked.push_back(parked);
            }
        }
        DualParkCommit {
            result: Ok(()),
            orphaned: ReleasedSegments::empty(),
            detached_payloads: Vec::new(),
            detached_indices: Vec::new(),
            intact_indices: Vec::new(),
            partial_indices: Vec::new(),
        }
    }

    fn prepare_move_range(
        &mut self,
        src_start: usize,
        dst_start: usize,
        count: usize,
    ) -> Result<DualMovePlan<P>> {
        if count == 0 {
            return Ok(DualMovePlan {
                device: self.device,
                kernel_address: self.kernel_address,
                rw_address: self.rw_address,
                access: Arc::clone(&self.access),
                sources: Vec::new(),
                destinations: Vec::new(),
            });
        }
        let src_end = src_start
            .checked_add(count)
            .filter(|&end| end <= self.segments.len())
            .ok_or_else(|| {
                Error::invalid(format!(
                    "source range [{src_start}, {src_start} + {count}) out of bounds ({})",
                    self.segments.len()
                ))
            })?;
        let dst_end = dst_start
            .checked_add(count)
            .filter(|&end| end <= self.segments.len())
            .ok_or_else(|| {
                Error::invalid(format!(
                    "destination range [{dst_start}, {dst_start} + {count}) out of bounds ({})",
                    self.segments.len()
                ))
            })?;
        if src_start < dst_end && dst_start < src_end {
            return Err(Error::invalid(format!(
                "source range [{src_start}, {src_end}) overlaps destination [{dst_start}, {dst_end})"
            )));
        }

        let mut destinations = Vec::with_capacity(count);
        for k in 0..count {
            let src_idx = src_start + count - 1 - k;
            let dst_idx = dst_start + k;
            let dst_target = self.validate_map_slot(dst_idx, None)?;
            let src = &self.segments[src_idx];
            if src.backing.is_none() {
                return Err(Error::invalid(format!("segment {src_idx} is not mapped")));
            }
            if !src.is_fully_mapped() {
                return Err(Error::invalid(format!(
                    "segment {src_idx} is partially unmapped and must be released before moving"
                )));
            }
            if src.mapped != dst_target.bytes {
                return Err(Error::invalid(format!(
                    "cannot move segment {src_idx} ({} bytes) into segment {dst_idx} \
                     ({} bytes)",
                    src.mapped, dst_target.bytes
                )));
            }
            destinations.push(dst_target);
        }

        {
            let mut regions: Vec<&Region> = Vec::with_capacity(count * 2);
            for idx in src_start..src_end {
                let seg = &self.segments[idx];
                if let Some(region) = seg.rw_region.as_ref() {
                    regions.push(region);
                }
                if let Some(region) = seg.kernel_region.as_ref() {
                    regions.push(region);
                }
            }
            Region::check_releasable(&regions)?;
        }

        let mut sources = Vec::with_capacity(count);
        for idx in src_start..src_end {
            self.view.set_mapped(idx, 0);
            let seg = &mut self.segments[idx];
            seg.kernel_mapped = false;
            seg.rw_mapped = false;
            let rw_target = seg
                .rw_offset
                .and_then(|off| self.rw_address.map(|base| (off, base + off as u64)));
            let target = DualSlotTarget {
                index: idx,
                kernel_offset: seg.kernel_offset,
                rw_target,
                reserved: seg.reserved,
                bytes: seg.mapped,
                protection: seg.kernel_protection,
            };
            let backing = seg.backing.take().ok_or_else(|| {
                Error::invalid(format!("segment {idx} lost backing during prepare_move"))
            })?;
            let reservation = seg.reservation.take();
            let kernel_region = seg.kernel_region.take();
            let rw_region = seg.rw_region.take();
            let payload = seg.payload.take();
            sources.push(DualMoveSource {
                target,
                backing,
                reservation,
                kernel_region,
                rw_region,
                payload,
            });
        }

        Ok(DualMovePlan {
            device: self.device,
            kernel_address: self.kernel_address,
            rw_address: self.rw_address,
            access: Arc::clone(&self.access),
            sources,
            destinations,
        })
    }

    fn commit_move_range(&mut self, outcome: DualMoveOutcome<P>) -> DualParkCommit<P> {
        match outcome.kind {
            DualMoveOutcomeKind::Noop => DualParkCommit {
                result: Ok(()),
                orphaned: ReleasedSegments::empty(),
                detached_payloads: Vec::new(),
                detached_indices: Vec::new(),
                intact_indices: Vec::new(),
                partial_indices: Vec::new(),
            },
            DualMoveOutcomeKind::Moved {
                src_indices,
                staged_dst,
            } => {
                for src_idx in src_indices {
                    let seg = &mut self.segments[src_idx];
                    seg.kernel_mapped = false;
                    seg.rw_mapped = false;
                    seg.mapped = seg.reserved;
                }
                self.commit_mapped(DualMappedBatch { staged: staged_dst });
                DualParkCommit {
                    result: Ok(()),
                    orphaned: ReleasedSegments::empty(),
                    detached_payloads: Vec::new(),
                    detached_indices: Vec::new(),
                    intact_indices: Vec::new(),
                    partial_indices: Vec::new(),
                }
            }
            DualMoveOutcomeKind::RestoreIntact { sources, error } => {
                let mut intact_indices = Vec::with_capacity(sources.len());
                for src in sources {
                    let idx = src.target.index;
                    let seg = &mut self.segments[idx];
                    seg.mapped = src.target.bytes;
                    seg.kernel_mapped = true;
                    seg.rw_mapped = src.target.rw_target.is_some();
                    seg.backing = Some(src.backing);
                    seg.reservation = src.reservation;
                    seg.kernel_region = src.kernel_region;
                    seg.rw_region = src.rw_region;
                    seg.payload = src.payload;
                    self.view.set_mapped(idx, src.target.bytes);
                    intact_indices.push(idx);
                }
                DualParkCommit {
                    result: Err(error),
                    orphaned: ReleasedSegments::empty(),
                    detached_payloads: Vec::new(),
                    detached_indices: Vec::new(),
                    intact_indices,
                    partial_indices: Vec::new(),
                }
            }
            DualMoveOutcomeKind::UnmapFailed {
                cleared_src,
                orphaned,
                detached_payloads,
                surviving,
                error: cause,
            } => {
                for &src_idx in &cleared_src {
                    let seg = &mut self.segments[src_idx];
                    seg.kernel_mapped = false;
                    seg.rw_mapped = false;
                    seg.mapped = seg.reserved;
                }
                let mut intact_indices = Vec::with_capacity(surviving.len());
                let mut partial_indices = Vec::new();
                for (src, rem_kernel, rem_rw) in surviving {
                    let idx = src.target.index;
                    let seg = &mut self.segments[idx];
                    seg.mapped = src.target.bytes;
                    seg.kernel_mapped = rem_kernel;
                    seg.rw_mapped = rem_rw;
                    seg.backing = Some(src.backing);
                    seg.reservation = src.reservation;
                    seg.kernel_region = src.kernel_region;
                    seg.rw_region = src.rw_region;
                    seg.payload = src.payload;
                    if seg.is_fully_mapped() {
                        self.view.set_mapped(idx, src.target.bytes);
                        intact_indices.push(idx);
                    } else {
                        partial_indices.push(idx);
                    }
                }
                let error = if !cleared_src.is_empty() || !partial_indices.is_empty() {
                    Error::PartialUnmap {
                        detached: cleared_src.len(),
                        partial: partial_indices.len(),
                        cause: Box::new(cause),
                    }
                } else {
                    cause
                };
                DualParkCommit {
                    result: Err(error),
                    orphaned,
                    detached_payloads,
                    detached_indices: cleared_src,
                    intact_indices,
                    partial_indices,
                }
            }
            DualMoveOutcomeKind::RolledBack {
                src_indices,
                remapped_src,
                orphaned,
                detached_payloads,
                error: cause,
            } => {
                for &src_idx in &src_indices {
                    let seg = &mut self.segments[src_idx];
                    seg.kernel_mapped = false;
                    seg.rw_mapped = false;
                    seg.mapped = seg.reserved;
                }
                let intact_indices: Vec<usize> =
                    remapped_src.iter().map(|item| item.index).collect();
                let detached_indices: Vec<usize> = src_indices
                    .into_iter()
                    .filter(|idx| !intact_indices.contains(idx))
                    .collect();
                self.commit_mapped(DualMappedBatch {
                    staged: remapped_src,
                });
                let error = if !detached_indices.is_empty() {
                    Error::PartialUnmap {
                        detached: detached_indices.len(),
                        partial: 0,
                        cause: Box::new(cause),
                    }
                } else {
                    cause
                };
                DualParkCommit {
                    result: Err(error),
                    orphaned,
                    detached_payloads,
                    detached_indices,
                    intact_indices,
                    partial_indices: Vec::new(),
                }
            }
        }
    }

    fn prepare_map_parked(
        &mut self,
        start: usize,
        parked_indices: &[usize],
    ) -> Result<DualMapParkedPlan<P>> {
        let count = parked_indices.len();
        if count == 0 {
            return Ok(DualMapParkedPlan {
                reservation: DualMapReservation {
                    device: self.device,
                    kernel_address: self.kernel_address,
                    rw_address: self.rw_address,
                    access: Arc::clone(&self.access),
                    slots: Vec::new(),
                },
                selected: Vec::new(),
            });
        }
        let mut seen = vec![false; self.parked.len()];
        let mut targets = Vec::with_capacity(count);
        for (k, &parked_idx) in parked_indices.iter().enumerate() {
            let dst_idx = start + k;
            let target = self.validate_map_slot(dst_idx, None)?;
            if parked_idx >= self.parked.len() {
                return Err(Error::invalid(format!(
                    "parked segment index {parked_idx} out of bounds for {} parked segments",
                    self.parked.len()
                )));
            }
            if seen[parked_idx] {
                return Err(Error::invalid(format!(
                    "duplicate parked segment index {parked_idx} in map_parked_indices"
                )));
            }
            seen[parked_idx] = true;
            let got = self.parked[parked_idx].bytes;
            if got != target.bytes {
                return Err(Error::invalid(format!(
                    "parked segment ({got} bytes) does not match target segment {dst_idx} \
                     ({} bytes)",
                    target.bytes
                )));
            }
            targets.push(target);
        }

        let mut slots: Vec<Option<ParkedSegment<P>>> = self.parked.drain(..).map(Some).collect();
        let mut selected = Vec::with_capacity(count);
        for &parked_idx in parked_indices {
            if let Some(parked) = slots[parked_idx].take() {
                selected.push((parked_idx, parked));
            }
        }
        for remaining in slots.into_iter().flatten() {
            self.parked.push_back(remaining);
        }

        Ok(DualMapParkedPlan {
            reservation: DualMapReservation {
                device: self.device,
                kernel_address: self.kernel_address,
                rw_address: self.rw_address,
                access: Arc::clone(&self.access),
                slots: targets,
            },
            selected,
        })
    }

    fn commit_map_parked(&mut self, outcome: DualMapParkedOutcome<P>) -> Result<()> {
        match outcome.kind {
            DualMapParkedOutcomeKind::Mapped(batch) => {
                self.commit_mapped(batch);
                Ok(())
            }
            DualMapParkedOutcomeKind::Failed {
                mut restored,
                error,
            } => {
                restored.sort_unstable_by_key(|&(orig_idx, _)| orig_idx);
                for (orig_idx, parked) in restored {
                    let pos = orig_idx.min(self.parked.len());
                    self.parked.insert(pos, parked);
                }
                Err(error)
            }
        }
    }

    fn take_release_parked(
        &mut self,
        count: usize,
        front: bool,
    ) -> (usize, ReleasedSegments, Vec<P>) {
        let n = count.min(self.parked.len());
        if n == 0 {
            return (0, ReleasedSegments::empty(), Vec::new());
        }
        let mut items = Vec::with_capacity(n);
        let mut payloads = Vec::with_capacity(n);
        for _ in 0..n {
            let Some(parked) = (if front {
                self.parked.pop_front()
            } else {
                self.parked.pop_back()
            }) else {
                break;
            };
            if let Some(payload) = parked.payload {
                payloads.push(payload);
            }
            items.push(ReleasedItem::Dual {
                backing: parked.backing,
                reservation: parked.reservation,
            });
        }
        let count = items.len();
        (
            count,
            ReleasedSegments {
                unmap_result: Ok(()),
                items,
                deferred_payloads: Vec::new(),
            },
            payloads,
        )
    }

    fn take_release_parked_indices(
        &mut self,
        indices: &[usize],
    ) -> (usize, ReleasedSegments, Vec<P>) {
        if indices.is_empty() {
            return (0, ReleasedSegments::empty(), Vec::new());
        }
        let mut sorted: Vec<usize> = indices
            .iter()
            .copied()
            .filter(|&idx| idx < self.parked.len())
            .collect();
        sorted.sort_unstable_by(|a, b| b.cmp(a));
        sorted.dedup();
        if sorted.is_empty() {
            return (0, ReleasedSegments::empty(), Vec::new());
        }
        let mut items = Vec::with_capacity(sorted.len());
        let mut payloads = Vec::with_capacity(sorted.len());
        for idx in sorted {
            if let Some(parked) = self.parked.remove(idx) {
                if let Some(payload) = parked.payload {
                    payloads.push(payload);
                }
                items.push(ReleasedItem::Dual {
                    backing: parked.backing,
                    reservation: parked.reservation,
                });
            }
        }
        let released = items.len();
        (
            released,
            ReleasedSegments {
                unmap_result: Ok(()),
                items,
                deferred_payloads: Vec::new(),
            },
            payloads,
        )
    }

    fn validate_map_slot(&self, index: usize, opt_bytes: Option<usize>) -> Result<DualSlotTarget> {
        let Some(seg) = self.segments.get(index) else {
            return Err(Error::invalid(format!("segment {index} does not exist")));
        };
        if seg.kind == SegmentKind::Guard {
            return Err(Error::invalid(format!(
                "segment {index} is a Guard hole and cannot be mapped"
            )));
        }
        if seg.backing.is_some() {
            return Err(Error::invalid(format!("segment {index} is mapped already")));
        }
        match seg.unmap_state {
            SlotUnmapState::Idle => {}
            SlotUnmapState::Unmapping => {
                return Err(Error::invalid(format!(
                    "segment {index} is still unmapping in the background"
                )));
            }
            SlotUnmapState::Poisoned => {
                return Err(Error::invalid(format!(
                    "segment {index} was partially unmapped and cannot be reused"
                )));
            }
        }
        let bytes = opt_bytes.unwrap_or(seg.reserved);
        if bytes == 0 || bytes > seg.reserved {
            return Err(Error::invalid(format!(
                "segment {index} cannot map {bytes} bytes within {} reserved bytes",
                seg.reserved
            )));
        }
        let rw_target = if seg.kind == SegmentKind::DualReadOnly {
            let rw_base = self.rw_address.ok_or_else(|| {
                Error::invalid("DualReadOnly segment missing base-private rw reservation")
            })?;
            let rw_off = seg
                .rw_offset
                .ok_or_else(|| Error::invalid("DualReadOnly segment missing rw offset"))?;
            Some((rw_off, rw_base + rw_off as u64))
        } else {
            None
        };
        Ok(DualSlotTarget {
            index,
            kernel_offset: seg.kernel_offset,
            rw_target,
            reserved: seg.reserved,
            bytes,
            protection: seg.kernel_protection,
        })
    }

    fn stage_unmap_plan(
        &mut self,
        authorized: Vec<usize>,
        check_result: Result<()>,
    ) -> DualUnmapPlan {
        let mut rw_spans: Vec<(u64, usize, usize)> = Vec::new();
        let mut kernel_spans: Vec<(u64, usize, usize)> = Vec::with_capacity(authorized.len());
        let mut needs_rw: Vec<bool> = Vec::with_capacity(authorized.len());
        let mut needs_kernel: Vec<bool> = Vec::with_capacity(authorized.len());

        for (pos, &index) in authorized.iter().enumerate() {
            self.view.set_mapped(index, 0);
            let seg = &mut self.segments[index];
            let mapped = seg.mapped;
            if seg.kernel_mapped {
                let kernel_addr = self.kernel_address + seg.kernel_offset as u64;
                kernel_spans.push((kernel_addr, mapped, pos));
                needs_kernel.push(true);
            } else {
                needs_kernel.push(false);
            }
            if seg.rw_mapped
                && let Some(rw_addr) = seg
                    .rw_offset
                    .and_then(|off| self.rw_address.map(|base| base + off as u64))
            {
                rw_spans.push((rw_addr, mapped, pos));
                needs_rw.push(true);
            } else {
                needs_rw.push(false);
            }
        }

        DualUnmapPlan {
            device: self.device,
            authorized,
            rw_spans,
            kernel_spans,
            needs_rw,
            needs_kernel,
            check_result,
        }
    }

    fn apply_unmap_outcome(&mut self, outcome: DualUnmapOutcome) -> AppliedUnmap<P> {
        let mut result = outcome.check_result.and(outcome.unmap_result);
        let mut detached = Vec::with_capacity(outcome.authorized.len());
        let mut intact = Vec::new();
        let mut partial = Vec::new();
        for (pos, &index) in outcome.authorized.iter().enumerate() {
            let seg = &mut self.segments[index];
            let kernel_addr = self.kernel_address + seg.kernel_offset as u64;
            let rw_addr = seg
                .rw_offset
                .and_then(|off| self.rw_address.map(|base| base + off as u64));

            if outcome.needs_rw[pos] && outcome.rw_unmapped[pos] {
                seg.rw_mapped = false;
                if let Some(region) = seg.rw_region.take()
                    && let Err((region, error)) = region.retire_and_unmap()
                {
                    region.leak();
                    result = result.and(Err(error));
                }
                if let Some(addr) = rw_addr {
                    crate::trace::release(crate::trace::Range::Address(addr));
                    crate::trace::unmap(crate::trace::Range::Address(addr));
                }
            }

            if outcome.needs_kernel[pos] && outcome.kernel_unmapped[pos] {
                seg.kernel_mapped = false;
                if let Some(region) = seg.kernel_region.take()
                    && let Err((region, error)) = region.retire_and_unmap()
                {
                    region.leak();
                    result = result.and(Err(error));
                }
                crate::trace::release(crate::trace::Range::Address(kernel_addr));
                crate::trace::unmap(crate::trace::Range::Address(kernel_addr));
            }

            if !seg.kernel_mapped && !seg.rw_mapped {
                let mapped = seg.mapped;
                if let Some(backing) = seg.backing.take() {
                    let reservation = seg.reservation.take();
                    let payload = seg.payload.take();
                    seg.mapped = seg.reserved;
                    seg.is_alias = false;
                    detached.push((
                        index,
                        ParkedSegment {
                            bytes: mapped,
                            backing,
                            reservation,
                            payload,
                        },
                    ));
                }
            } else if seg.is_fully_mapped() {
                self.view.set_mapped(index, seg.mapped);
                intact.push(index);
            } else {
                partial.push(index);
            }
        }

        AppliedUnmap {
            result,
            detached,
            intact_indices: intact,
            partial_indices: partial,
        }
    }

    /// Authorizes remaining mapped aliases through `AddressSpace` and drains every segment,
    /// parked handle, and caller payload for [`DualMapping::drop`], emitting unmaps strictly for
    /// aliases whose `kernel_mapped` / `rw_mapped` bit is still true (never double-unmapping a
    /// half-unmapped slot).
    ///
    /// Non-quarantined caller payloads are returned in [`DualDropPlan::payloads`] so
    /// [`DualMapping::drop`] keeps them alive across `defer_backing` (maintaining pooled
    /// `SlabLease` refcounts `>= 2`) and then either quarantines them (if either VA range leaked)
    /// or attaches them to `kernel_range` via [`VirtualRange::defer_payload`] so `cuda-reclaim`
    /// drops them strictly after both `rw_range` and `kernel_range` complete `cuMemUnmap`,
    /// `cuMemAddressFree`, and `cuMemRelease` in FIFO order.
    fn drain_for_drop(&mut self) -> DualDropPlan<P> {
        let mut plan = DualDropPlan::default();

        for seg in &mut self.segments {
            if seg.kind == SegmentKind::Guard {
                if let Some(region) = seg.kernel_region.take()
                    && let Err((region, _)) = region.retire_and_unmap()
                {
                    region.leak();
                    plan.kernel_leaked = true;
                }
                continue;
            }
            let Some(backing) = seg.backing.take() else {
                if seg.unmap_state != SlotUnmapState::Idle {
                    plan.kernel_leaked = true;
                    if seg.rw_offset.is_some() {
                        plan.rw_leaked = true;
                    }
                }
                if let Some(payload) = seg.payload.take() {
                    plan.payloads.push(payload);
                }
                continue;
            };

            let mut seg_rw_refused = false;
            if seg.rw_mapped {
                if let Some(region) = seg.rw_region.take()
                    && let Err((region, _)) = region.retire_and_unmap()
                {
                    region.leak();
                    seg_rw_refused = true;
                    plan.rw_leaked = true;
                } else if let (Some(rw_base), Some(rw_off)) = (self.rw_address, seg.rw_offset) {
                    let rw_addr = rw_base + rw_off as u64;
                    let range = crate::trace::Range::Address(rw_addr);
                    crate::trace::release(range);
                    crate::trace::unmap_dropped(range);
                    plan.rw_unmaps.push((rw_addr, seg.mapped));
                }
                seg.rw_mapped = false;
            }

            let mut seg_kernel_refused = false;
            if seg.kernel_mapped {
                if let Some(region) = seg.kernel_region.take()
                    && let Err((region, _)) = region.retire_and_unmap()
                {
                    region.leak();
                    seg_kernel_refused = true;
                    plan.kernel_leaked = true;
                } else {
                    let kernel_addr = self.kernel_address + seg.kernel_offset as u64;
                    let range = crate::trace::Range::Address(kernel_addr);
                    crate::trace::release(range);
                    crate::trace::unmap_dropped(range);
                    plan.kernel_unmaps.push((kernel_addr, seg.mapped));
                }
                seg.kernel_mapped = false;
            }

            if seg_rw_refused || seg_kernel_refused {
                plan.quarantined
                    .push((backing, seg.reservation.take(), seg.payload.take()));
            } else {
                plan.backings.push((backing, seg.reservation.take()));
                if let Some(payload) = seg.payload.take() {
                    plan.payloads.push(payload);
                }
            }
        }
        for parked in self.parked.drain(..) {
            plan.backings.push((parked.backing, parked.reservation));
            if let Some(payload) = parked.payload {
                plan.payloads.push(payload);
            }
        }
        plan
    }
}

/// Authorized deferred unmap, backing release, and caller payload lists produced by
/// [`DualSlotTable::drain_for_drop`] for [`DualMapping::drop`].
struct DualDropPlan<P = ()> {
    rw_unmaps: Vec<(u64, usize)>,
    kernel_unmaps: Vec<(u64, usize)>,
    backings: Vec<(SegmentBacking, Option<crate::private::PrivateReservation>)>,
    payloads: Vec<P>,
    quarantined: Vec<(
        SegmentBacking,
        Option<crate::private::PrivateReservation>,
        Option<P>,
    )>,
    rw_leaked: bool,
    kernel_leaked: bool,
}

impl<P> Default for DualDropPlan<P> {
    fn default() -> Self {
        Self {
            rw_unmaps: Vec::new(),
            kernel_unmaps: Vec::new(),
            backings: Vec::new(),
            payloads: Vec::new(),
            quarantined: Vec::new(),
            rw_leaked: false,
            kernel_leaked: false,
        }
    }
}

/// Same-process single-handle VMM dual mapping with inline [`SegmentKind::Guard`] pages,
/// compile-time isolation of the base-private writable alias (`Lease<ReadWrite>`), and optional
/// per-segment caller payload `P` carried atomically across every slot transition.
///
/// Built directly on [`VirtualRange`] and [`PhysicalAllocation`]:
///
/// - `kernel_range` holds one contiguous kernel-facing VA range of arbitrary [`SegmentKind`]
///   segments (such as `[Guard, DualReadOnly, Guard, ...]` for `TableRing` or
///   `[DualReadOnly..., Guard, ReadWrite...]` for `[ImmutableArena | GuardPage | MutableArena]`).
/// - `rw_range` holds a separate guarded VA reservation mapping every [`SegmentKind::DualReadOnly`]
///   segment with [`Protection::ReadWrite`] for `device` alone, backed by the **exact same single**
///   `CUmemGenericAllocationHandle` as its [`Protection::ReadOnly`] mapping in `kernel_range`.
/// - The `rw` alias is never exposed as a [`Lease`], [`DevicePtr`], or raw address; callers reach
///   it exclusively through `Lease<ReadWrite>`, which cannot construct `ops` tensors or enter
///   `Handles<ObjectEntry>`.
/// - On drop, `rw_range` enqueues its unmap/free first onto single-threaded FIFO `cuda-reclaim`,
///   and `kernel_range` enqueues its unmap/free/handle-release followed by deferred caller
///   payloads `P` second (or quarantines all backings and payloads whenever either VA range is
///   disarmed due to a refused permission-map release).
pub struct DualMapping<P: Send + 'static = ()> {
    kernel_bytes: usize,
    // Declared in exact drop order: `rw_range` drops first (queuing RW unmap + free onto FIFO
    // `cuda-reclaim`), `kernel_range` drops second (queuing kernel unmap + free + handle release +
    // deferred caller payloads `P`), and `table` (already drained) drops last.
    rw_range: Option<VirtualRange>,
    kernel_range: VirtualRange,
    table: DualSlotTable<P>,
}

impl DualMapping<()> {
    /// The minimum allocation granularity of segments in a [`DualMapping`] on `device`.
    pub fn granularity(background: &Background, device: DeviceId) -> Result<usize> {
        PhysicalAllocation::granularity(background, device)
    }

    /// Reserves a contiguous kernel-facing VA range partitioned according to `segments` and,
    /// whenever any [`SegmentKind::DualReadOnly`] segment is present, a separate guarded
    /// base-private writable alias reservation. No physical memory is mapped yet.
    ///
    /// # Errors
    ///
    /// Fails when `segments` is empty, any segment length is not a positive multiple of the
    /// device's descriptor granularity, sizes overflow, or the driver refuses the reservation.
    pub fn reserve(
        background: &Background,
        device: DeviceId,
        segments: &[(usize, SegmentKind)],
        access: &[DeviceId],
    ) -> Result<Self> {
        Self::reserve_carrying(background, device, segments, access)
    }
}

impl<P: Send + 'static> DualMapping<P> {
    /// Reserves a contiguous kernel-facing VA range partitioned according to `segments` carrying
    /// caller-owned payload `P` on each physical segment across map, move, park, remap, and
    /// release transitions.
    pub fn reserve_carrying(
        background: &Background,
        device: DeviceId,
        segments: &[(usize, SegmentKind)],
        access: &[DeviceId],
    ) -> Result<Self> {
        let granularity = HandleType::Descriptor.granularity(device)?;
        let (plans, kernel_bytes, rw_bytes) = compute_dual_layout(segments, granularity)?;

        let mut devices = vec![device];
        devices.extend(access.iter().filter(|peer| **peer != device));

        let context = PrimaryContext::retain(device)?;
        let _guard = context.enter()?;

        let mut kernel_range = VirtualRange::new(context.clone());
        kernel_range.reserve_untracked(background, kernel_bytes, granularity)?;
        let kernel_address = kernel_range.address();

        let (rw_range, rw_address) = match rw_bytes {
            Some(bytes) => {
                let mut range = VirtualRange::new(context);
                range.reserve_untracked(background, bytes, granularity)?;
                let addr = range.address();
                (Some(range), Some(addr))
            }
            None => (None, None),
        };

        let table = DualSlotTable::new(
            device,
            kernel_address,
            rw_address,
            Arc::from(devices),
            plans,
        )?;

        Ok(Self {
            kernel_bytes,
            rw_range,
            kernel_range,
            table,
        })
    }

    /// Lock-free read view of this mapping's immutable VA geometry and atomic per-segment
    /// residency, allowing foreground callers to resolve [`Lease<ReadWrite>`] and [`Self::is_mapped`]
    /// without blocking behind VMM driver calls.
    pub fn view(&self) -> DualView {
        self.table.view.clone()
    }

    /// The device owning this mapping.
    pub fn device(&self) -> DeviceId {
        self.table.device
    }

    /// Devices granted VMM access to `kernel_range` (`cuMemSetAccess`, owning device first).
    pub fn access(&self) -> &[DeviceId] {
        &self.table.access
    }

    /// Base virtual address of the kernel-facing contiguous reservation.
    pub fn kernel_address(&self) -> u64 {
        self.table.kernel_address
    }

    /// Total reserved length in bytes of the kernel-facing VA range (including guard holes).
    pub fn kernel_len(&self) -> usize {
        self.kernel_bytes
    }

    /// Number of segments in this mapping (including [`SegmentKind::Guard`] segments).
    pub fn segments(&self) -> usize {
        self.table.segments.len()
    }

    /// Byte offset of segment `index` within `kernel_range`.
    pub fn segment_offset(&self, index: usize) -> Option<usize> {
        self.table.segments.get(index).map(|seg| seg.kernel_offset)
    }

    /// Current byte length of segment `index` (mapped length when mapped, reserved length when
    /// unmapped).
    pub fn segment_len(&self, index: usize) -> Option<usize> {
        self.table.segments.get(index).map(|seg| seg.mapped)
    }

    /// Reserved byte length of segment `index`.
    pub fn segment_reserved(&self, index: usize) -> Option<usize> {
        self.table.segments.get(index).map(|seg| seg.reserved)
    }

    /// Access role of segment `index`.
    pub fn segment_kind(&self, index: usize) -> Option<SegmentKind> {
        self.table.segments.get(index).map(|seg| seg.kind)
    }

    /// Kernel-facing virtual address of segment `index`.
    pub fn segment_kernel_address(&self, index: usize) -> Option<u64> {
        self.table
            .segments
            .get(index)
            .map(|seg| self.table.kernel_address + seg.kernel_offset as u64)
    }

    /// Whether segment `index` currently has physical storage fully mapped on all expected aliases.
    pub fn is_mapped(&self, index: usize) -> bool {
        self.table
            .segments
            .get(index)
            .is_some_and(DualSegment::is_fully_mapped)
    }

    /// Exact sum of physical bytes currently mapped across all segments (zero estimation,
    /// counting aliased relocation handles once).
    pub fn mapped_bytes(&self) -> usize {
        self.table
            .segments
            .iter()
            .filter(|seg| seg.backing.is_some() && !seg.is_alias)
            .map(|seg| seg.mapped)
            .sum()
    }

    /// Number of unmapped physical segments currently parked in the shared free pool.
    pub fn parked_count(&self) -> usize {
        self.table.parked.len()
    }

    /// Shared reference to the caller payload attached to mapped segment `index`, if any.
    pub fn payload(&self, index: usize) -> Option<&P> {
        self.table.segments.get(index)?.payload.as_ref()
    }

    /// Mutable reference to the caller payload attached to mapped segment `index`, if any.
    pub fn payload_mut(&mut self, index: usize) -> Option<&mut P> {
        self.table.segments.get_mut(index)?.payload.as_mut()
    }

    /// Mutable reference to the caller payload on backed segment `index`, inserting `P::default()`
    /// if the segment is backed with no payload yet; returns `None` when `index` is out of bounds
    /// or has no physical backing.
    pub fn payload_or_default_mut(&mut self, index: usize) -> Option<&mut P>
    where
        P: Default,
    {
        let seg = self.table.segments.get_mut(index)?;
        seg.backing.as_ref()?;
        Some(seg.payload.get_or_insert_with(P::default))
    }

    /// Iterates `(index, &mut P)` across every segment currently holding a caller payload.
    pub fn payloads_mut(&mut self) -> impl Iterator<Item = (usize, &mut P)> {
        self.table
            .segments
            .iter_mut()
            .enumerate()
            .filter_map(|(idx, seg)| seg.payload.as_mut().map(|payload| (idx, payload)))
    }

    /// The fabric handle exported by segment `index` when created here on a fabric-capable device.
    pub fn fabric_handle(&self, index: usize) -> Option<[u8; 64]> {
        match self.table.segments.get(index)?.backing.as_ref()? {
            SegmentBacking::Created(created) => created.fabric_handle(),
            SegmentBacking::Slabs(slabs) if slabs.len() == 1 => slabs[0].fabric_handle(),
            SegmentBacking::Owned(_) | SegmentBacking::Slabs(_) => None,
        }
    }

    /// Shared ownership of the [`PhysicalAllocation`] created for segment `index`, if any.
    pub fn allocation(&self, index: usize) -> Option<Arc<PhysicalAllocation>> {
        match self.table.segments.get(index)?.backing.as_ref()? {
            SegmentBacking::Created(created) => Some(Arc::clone(created)),
            SegmentBacking::Slabs(slabs) if slabs.len() == 1 => Some(Arc::clone(&slabs[0])),
            SegmentBacking::Owned(_) | SegmentBacking::Slabs(_) => None,
        }
    }

    /// Maps a batch of `(index, slabs)` entries in one context entry, issuing per-segment
    /// `cuMemSetAccess` grants on both `kernel_range` and `rw_range`, with zero `cuMemCreate` /
    /// `cuMemImport` calls and `offset = 0` per slab.
    ///
    /// Transactionally unwinds all partial mappings and permission regions if any map or grant
    /// step fails.
    pub fn map_allocation_segments(
        &mut self,
        background: &Background,
        entries: &[(usize, Vec<Arc<PhysicalAllocation>>)],
    ) -> Result<()> {
        let with_payloads: Vec<(usize, Vec<Arc<PhysicalAllocation>>, Option<P>)> = entries
            .iter()
            .map(|(idx, allocs)| (*idx, allocs.clone(), None))
            .collect();
        self.map_allocation_segments_with(background, with_payloads)
            .map_err(|(error, _)| error)
    }

    /// Maps a batch of `(index, slabs, payload)` entries, attaching each `payload` directly onto
    /// its physical segment on success and returning every caller `Option<P>` untouched on error
    /// so callers can drop payloads outside any mapping mutex.
    pub fn map_allocation_segments_with(
        &mut self,
        background: &Background,
        entries: Vec<(usize, Vec<Arc<PhysicalAllocation>>, Option<P>)>,
    ) -> std::result::Result<(), (Error, Vec<Option<P>>)> {
        if entries.is_empty() {
            return Ok(());
        }
        let slots: Vec<(usize, Option<usize>)> =
            entries.iter().map(|(idx, _, _)| (*idx, None)).collect();
        let mut slabs = Vec::with_capacity(entries.len());
        let mut payloads = Vec::with_capacity(entries.len());
        for (_, allocs, payload) in entries {
            slabs.push(allocs);
            payloads.push(payload);
        }
        let plan = match self.table.prepare_map_slots(&slots) {
            Ok(plan) => plan,
            Err(error) => return Err((error, payloads)),
        };
        match plan.execute_map_allocations(background, slabs, payloads) {
            Ok(batch) => {
                self.table.commit_mapped(batch);
                Ok(())
            }
            Err((error, returned_payloads)) => Err((error, returned_payloads)),
        }
    }

    /// Creates exportable physical storage for segment `index`, maps its single handle into
    /// `kernel_range` (and into `rw_range` if [`SegmentKind::DualReadOnly`]), and returns its
    /// POSIX descriptor for retention by a Storage Server.
    ///
    /// # Errors
    ///
    /// Fails when `index` is out of range, is a [`SegmentKind::Guard`] hole, is already mapped,
    /// or the driver refuses.
    pub fn create_segment(&mut self, background: &Background, index: usize) -> Result<OwnedFd> {
        let plan = self.table.prepare_map_slots(&[(index, None)])?;
        let (batch, descriptor) = plan.execute_create_exportable(background)?;
        self.table.commit_mapped(batch);
        Ok(descriptor)
    }

    /// Maps a pre-created exportable [`PhysicalAllocation`] into segment `index` without acquiring
    /// `private::lock_device_window`. Callers holding an outer `Mutex<DualMapping>` must create
    /// the [`PhysicalAllocation`] outside that mutex and install it here so `mapping` is never
    /// ordered above `lock_device_window`.
    pub fn map_created_segment(
        &mut self,
        background: &Background,
        index: usize,
        created: PhysicalAllocation,
    ) -> Result<()> {
        if created.device() != self.table.device {
            return Err(Error::invalid(format!(
                "segment {index} on {} cannot map physical allocation from {}",
                self.table.device,
                created.device()
            )));
        }
        let plan = self
            .table
            .prepare_map_slots(&[(index, Some(created.len()))])?;
        let batch = plan.execute_map_created(background, created)?;
        self.table.commit_mapped(batch);
        Ok(())
    }

    /// Maps a pre-created [`LocalAllocation`] into segment `index` without acquiring
    /// `private::lock_device_window`. Callers holding an outer `Mutex<DualMapping>` must create
    /// the [`LocalAllocation`] outside that mutex and install it here so `mapping` is never
    /// ordered above `lock_device_window`.
    pub fn map_local_segment(
        &mut self,
        background: &Background,
        index: usize,
        local: LocalAllocation,
    ) -> Result<()> {
        if local.device() != self.table.device {
            return Err(Error::invalid(format!(
                "segment {index} on {} cannot map local allocation from {}",
                self.table.device,
                local.device()
            )));
        }
        let plan = self
            .table
            .prepare_map_slots(&[(index, Some(local.bytes()))])?;
        let batch = plan.execute_map_local(background, local)?;
        self.table.commit_mapped(batch);
        Ok(())
    }

    /// Creates process-local (non-exported) physical storage for segment `index` and maps it.
    /// Consumes no POSIX file descriptor.
    pub fn create_segment_local(&mut self, background: &Background, index: usize) -> Result<()> {
        let plan = self.table.prepare_map_slots(&[(index, None)])?;
        let batch = plan.execute_create_local(background)?;
        self.table.commit_mapped(batch);
        Ok(())
    }

    /// Creates `bytes` of process-local physical storage at the start of segment `index` (leaving
    /// `[bytes, reserved)` unmapped).
    pub fn create_segment_within(
        &mut self,
        background: &Background,
        index: usize,
        bytes: usize,
    ) -> Result<()> {
        let plan = self.table.prepare_map_slots(&[(index, Some(bytes))])?;
        let batch = plan.execute_create_local(background)?;
        self.table.commit_mapped(batch);
        Ok(())
    }

    /// Maps every `(index, descriptor)` in `imports` in one context entry, using parallel
    /// descriptor import for large pools and per-segment `cuMemSetAccess` grants on both
    /// `kernel_range` and `rw_range`.
    ///
    /// Transactionally imports every descriptor before mapping any segment and unwinds all partial
    /// mappings if any map or grant step fails.
    pub fn import_segments(
        &mut self,
        background: &Background,
        imports: &[(usize, &OwnedFd)],
    ) -> Result<()> {
        if imports.is_empty() {
            return Ok(());
        }
        let slots: Vec<(usize, Option<usize>)> =
            imports.iter().map(|&(idx, _)| (idx, None)).collect();
        let descriptors: Vec<&OwnedFd> = imports.iter().map(|&(_, fd)| fd).collect();
        let plan = self.table.prepare_map_slots(&slots)?;
        let batch = plan.execute_import(background, &descriptors)?;
        self.table.commit_mapped(batch);
        Ok(())
    }

    fn check_fence(&self, fence: &StreamFence) -> Result<()> {
        check_fence_device(self.table.device, fence)
    }

    /// Unmaps segment `index` from `kernel_range` (and `rw_range` if [`SegmentKind::DualReadOnly`])
    /// and queues its physical handle for asynchronous release on `cuda-reclaim`, returning a
    /// linear [`PendingRelease`] that resolves once `cuMemRelease` completes.
    ///
    /// Requires a [`StreamFence`] for [`Self::device`] proving all GPU stream accesses to the
    /// retiring segment have completed (or never started).
    pub fn release_segment(
        &mut self,
        reclaim: &Reclaim,
        fence: &StreamFence,
        index: usize,
    ) -> Result<PendingRelease<()>> {
        self.release_segments(reclaim, fence, &[index])
    }

    /// Unmaps every mapped segment in `indices` in one context entry using per-segment
    /// `cuMemUnmap` calls per alias and queues their physical handles for asynchronous release on
    /// `cuda-reclaim`, returning a linear [`PendingRelease`]. Unmapped or [`SegmentKind::Guard`]
    /// segments in `indices` are no-ops once bounds and `fence` are checked.
    pub fn release_segments(
        &mut self,
        reclaim: &Reclaim,
        fence: &StreamFence,
        indices: &[usize],
    ) -> Result<PendingRelease<()>> {
        let (mut released, payloads) =
            self.take_release_segments_with_payloads(reclaim, fence, indices)?;
        if !payloads.is_empty() {
            released.defer_payload(payloads);
        }
        released.release()
    }

    /// Unmaps every mapped segment in `indices` in one context entry using per-segment
    /// `cuMemUnmap` calls per alias and returns their detached physical handles in a
    /// [`ReleasedSegments`] batch so callers can run `cuMemRelease` outside the mapping mutex.
    pub fn take_release_segments(
        &mut self,
        reclaim: &Reclaim,
        fence: &StreamFence,
        indices: &[usize],
    ) -> Result<ReleasedSegments> {
        let (released, _payloads) =
            self.take_release_segments_with_payloads(reclaim, fence, indices)?;
        Ok(released)
    }

    /// Whether any slot in `indices` is currently executing an out-of-lock [`DetachedReleaseUnmap`],
    /// so a caller intending to map into those exact slots should wait before mapping. Permanently
    /// poisoned slots return `false` so waiters wake and receive an immediate error from mapping.
    pub fn has_unmapping_slots(&self, indices: &[usize]) -> bool {
        indices.iter().any(|&index| {
            self.table
                .segments
                .get(index)
                .is_some_and(|s| s.unmap_state == SlotUnmapState::Unmapping)
        })
    }

    /// Detaches mapped segments in `indices` from [`DualMapping`] and [`DualView`] in host memory
    /// without invoking `cuMemUnmap`, returning a [`DetachedReleaseUnmap`] that executes
    /// per-segment `cuMemUnmap` outside all mapping, VMM-gate, and structural locks.
    pub fn detach_release_segments(
        &mut self,
        fence: &StreamFence,
        indices: &[usize],
    ) -> Result<DetachedReleaseUnmap<P>>
    where
        P: Send + 'static,
    {
        self.check_fence(fence)?;
        self.table.detach_unmap_release(indices)
    }

    /// Completes an out-of-lock [`DetachedReleaseUnmap`]: clears `clean_indices` to idle for VA
    /// reuse and marks `poisoned_indices` permanently poisoned so waiters wake with an error.
    pub fn finish_detached_unmap(&mut self, clean_indices: &[usize], poisoned_indices: &[usize]) {
        self.table
            .finish_detached_unmap(clean_indices, poisoned_indices);
    }

    /// Like [`Self::take_release_segments`], also returning detached caller payloads so callers
    /// run `ReleasedSegments::release()` first and drop payloads second outside any mutex.
    pub fn take_release_segments_with_payloads(
        &mut self,
        reclaim: &Reclaim,
        fence: &StreamFence,
        indices: &[usize],
    ) -> Result<(ReleasedSegments, Vec<P>)> {
        self.check_fence(fence)?;
        let plan = self.table.prepare_unmap_release(indices)?;
        let outcome = plan.execute(reclaim);
        Ok(self.table.commit_unmap_release(outcome))
    }

    /// Migrates `count` contiguous mapped segments `[src_start, src_start + count)` directly into
    /// unmapped segments `[dst_start, dst_start + count)` in LIFO tail order using one context
    /// entry and per-segment `cuMemUnmap` and `cuMemSetAccess` calls per alias (zero physical HBM
    /// allocation/deallocation churn).
    ///
    /// Requires a [`StreamFence`] for [`Self::device`] proving all GPU stream accesses to the
    /// source range have completed. On a destination mapping or access-grant failure, restores all
    /// physical handles (and their caller payloads) back to `[src_start, src_start + count)` so
    /// handles are never silently dropped.
    pub fn move_segments_range(
        &mut self,
        background: &Background,
        fence: &StreamFence,
        src_start: usize,
        dst_start: usize,
        count: usize,
    ) -> Result<()> {
        let mut commit =
            self.move_segments_range_commit(background, fence, src_start, dst_start, count);
        if !commit.detached_payloads.is_empty() {
            commit.orphaned.defer_payload(commit.detached_payloads);
        }
        if let Ok(pending) = commit.orphaned.release() {
            pending.into_detached();
        }
        commit.result
    }

    /// Like [`Self::move_segments_range`], returning the full [`DualParkCommit`] so callers can
    /// run `orphaned.release()`, drop `detached_payloads`, and re-register `intact_indices`
    /// outside the mapping mutex.
    pub fn move_segments_range_commit(
        &mut self,
        background: &Background,
        fence: &StreamFence,
        src_start: usize,
        dst_start: usize,
        count: usize,
    ) -> DualParkCommit<P> {
        let plan = match self
            .check_fence(fence)
            .and_then(|()| self.table.prepare_move_range(src_start, dst_start, count))
        {
            Ok(plan) => plan,
            Err(error) => {
                let intact_indices: Vec<usize> = (src_start..src_start.saturating_add(count))
                    .filter(|&idx| self.is_mapped(idx))
                    .collect();
                return DualParkCommit {
                    result: Err(error),
                    orphaned: ReleasedSegments::empty(),
                    detached_payloads: Vec::new(),
                    detached_indices: Vec::new(),
                    intact_indices,
                    partial_indices: Vec::new(),
                };
            }
        };
        let outcome = plan.execute(background);
        self.table.commit_move_range(outcome)
    }

    /// Migrates the physical backing of mapped segment `from` directly into unmapped segment `to`
    /// of identical byte length without freeing or reallocating physical GPU memory.
    ///
    /// Requires a [`StreamFence`] for [`Self::device`] proving all device accesses to `from` have
    /// completed before unmapping.
    pub fn move_segment(
        &mut self,
        background: &Background,
        fence: &StreamFence,
        from: usize,
        to: usize,
    ) -> Result<()> {
        self.move_segments_range(background, fence, from, to, 1)
    }

    /// Unmaps `count` contiguous mapped segments `[start, start + count)` in one context entry
    /// with per-segment `cuMemUnmap` calls and parks their physical handles (with caller payloads)
    /// in the free pool.
    ///
    /// `reverse = true` pushes in LIFO tail-retirement order (`start + count - 1` down to `start`);
    /// `reverse = false` pushes in ascending slot order (`start` up to `start + count - 1`).
    pub fn park_range(
        &mut self,
        background: &Background,
        fence: &StreamFence,
        start: usize,
        count: usize,
        front: bool,
        reverse: bool,
    ) -> Result<()> {
        let mut commit = self.park_range_commit(background, fence, start, count, front, reverse);
        if !commit.detached_payloads.is_empty() {
            commit.orphaned.defer_payload(commit.detached_payloads);
        }
        if let Ok(pending) = commit.orphaned.release() {
            pending.into_detached();
        }
        commit.result
    }

    /// Like [`Self::park_range`], returning the full [`DualParkCommit`] so callers can run
    /// `orphaned.release()`, drop `detached_payloads`, and re-register `intact_indices` outside
    /// the mapping mutex.
    pub fn park_range_commit(
        &mut self,
        background: &Background,
        fence: &StreamFence,
        start: usize,
        count: usize,
        front: bool,
        reverse: bool,
    ) -> DualParkCommit<P> {
        let plan = match self
            .check_fence(fence)
            .and_then(|()| self.table.prepare_unmap_park(start, count))
        {
            Ok(plan) => plan,
            Err(error) => {
                let intact_indices: Vec<usize> = (start..start.saturating_add(count))
                    .filter(|&idx| self.is_mapped(idx))
                    .collect();
                return DualParkCommit {
                    result: Err(error),
                    orphaned: ReleasedSegments::empty(),
                    detached_payloads: Vec::new(),
                    detached_indices: Vec::new(),
                    intact_indices,
                    partial_indices: Vec::new(),
                };
            }
        };
        let outcome = plan.execute(background);
        self.table.commit_unmap_park(outcome, front, reverse)
    }

    /// Like [`Self::park_range_commit`], but unmaps and parks arbitrary non-contiguous mapped
    /// segment indices `indices` in one batched VMM call.
    pub fn park_indices_commit(
        &mut self,
        background: &Background,
        fence: &StreamFence,
        indices: &[usize],
        front: bool,
        reverse: bool,
    ) -> DualParkCommit<P> {
        let plan = match self
            .check_fence(fence)
            .and_then(|()| self.table.prepare_unmap_park_indices(indices))
        {
            Ok(plan) => plan,
            Err(error) => {
                let intact_indices: Vec<usize> = indices
                    .iter()
                    .copied()
                    .filter(|&idx| self.is_mapped(idx))
                    .collect();
                return DualParkCommit {
                    result: Err(error),
                    orphaned: ReleasedSegments::empty(),
                    detached_payloads: Vec::new(),
                    detached_indices: Vec::new(),
                    intact_indices,
                    partial_indices: Vec::new(),
                };
            }
        };
        let outcome = plan.execute(background);
        self.table.commit_unmap_park(outcome, front, reverse)
    }

    /// Maps each mapped segment `src`'s physical backing a second time at unmapped segment `dst`
    /// for every `(src, dst)` in `aliases` in one context entry, moving primary ownership
    /// (`reservation`, `payload`) to `dst` and marking `src` as a temporary alias until
    /// [`Self::take_release_segments_with_payloads`] unmaps `src`.
    ///
    /// On any mapping or access-grant failure, unwinds all newly mapped destinations and restores
    /// every `reservation` and `payload` back to its `src` slot.
    pub fn alias_segments(
        &mut self,
        background: &Background,
        aliases: &[(usize, usize)],
    ) -> Result<()> {
        if aliases.is_empty() {
            return Ok(());
        }
        let mut seen_src: Vec<usize> = Vec::with_capacity(aliases.len());
        let mut seen_dst: Vec<usize> = Vec::with_capacity(aliases.len());
        let mut targets: Vec<DualSlotTarget> = Vec::with_capacity(aliases.len());
        for &(src, dst) in aliases {
            if src >= self.table.segments.len() || dst >= self.table.segments.len() {
                return Err(Error::invalid(format!(
                    "alias pair ({src}, {dst}) out of bounds ({})",
                    self.table.segments.len()
                )));
            }
            if seen_src.contains(&src)
                || seen_dst.contains(&dst)
                || seen_src.contains(&dst)
                || seen_dst.contains(&src)
                || src == dst
            {
                return Err(Error::invalid(format!(
                    "alias pair ({src}, {dst}) collides with another alias slot"
                )));
            }
            seen_src.push(src);
            seen_dst.push(dst);
            let src_seg = &self.table.segments[src];
            if src_seg.kind == SegmentKind::Guard || !src_seg.is_fully_mapped() {
                return Err(Error::invalid(format!(
                    "alias source segment {src} is not fully mapped"
                )));
            }
            let dst_seg = &self.table.segments[dst];
            if dst_seg.kind != src_seg.kind {
                return Err(Error::invalid(format!(
                    "alias ({src}, {dst}) kind mismatch: {:?} vs {:?}",
                    src_seg.kind, dst_seg.kind
                )));
            }
            let target = self.table.validate_map_slot(dst, Some(src_seg.mapped))?;
            targets.push(target);
        }

        let context = PrimaryContext::retain(self.table.device)?;
        let _guard = context.enter()?;

        let mut pending: Vec<PendingMap<P>> = Vec::with_capacity(aliases.len());
        for (&(src, dst), target) in aliases.iter().zip(&targets) {
            let src_seg = &mut self.table.segments[src];
            let Some(backing) = src_seg.backing.as_ref().cloned() else {
                for (&(prev_src, _), item) in aliases.iter().zip(pending) {
                    let prev = &mut self.table.segments[prev_src];
                    prev.reservation = item.reservation;
                    prev.payload = item.payload;
                }
                return Err(Error::invalid(format!(
                    "alias source slot {src} lost backing before mapping"
                )));
            };
            let reservation = src_seg.reservation.take();
            let payload = src_seg.payload.take();
            pending.push(PendingMap {
                index: dst,
                bytes: target.bytes,
                backing,
                reservation,
                payload,
            });
        }

        match map_targets_in_context(
            background,
            self.table.device,
            self.table.kernel_address,
            self.table.rw_address,
            &self.table.access,
            &targets,
            pending,
        ) {
            Ok(staged) => {
                self.table.commit_mapped(DualMappedBatch { staged });
                for &(src, _) in aliases {
                    self.table.segments[src].is_alias = true;
                }
                Ok(())
            }
            Err((error, restored)) => {
                for (&(src, _), entry) in aliases.iter().zip(restored) {
                    let src_seg = &mut self.table.segments[src];
                    src_seg.reservation = entry.reservation;
                    src_seg.payload = entry.payload;
                }
                Err(error)
            }
        }
    }

    /// Extracts the parked physical handles (with caller payloads) at `parked_indices` (distinct
    /// pre-operation indices into `self.parked`, in exact mapping order) and maps them into
    /// contiguous unmapped segments `[start, start + parked_indices.len())` in one context entry
    /// with per-segment `cuMemSetAccess` calls per alias, preserving the relative order of all
    /// remaining parked handles.
    ///
    /// Every handle in `self.parked` was already fenced before entering via [`Self::park_range`].
    /// On any mapping or access-grant failure, every selected handle and its caller payload are
    /// restored to their exact pre-call position in `self.parked`.
    pub fn map_parked_indices(
        &mut self,
        background: &Background,
        start: usize,
        parked_indices: &[usize],
    ) -> Result<()> {
        let plan = self.table.prepare_map_parked(start, parked_indices)?;
        let outcome = plan.execute(background);
        self.table.commit_map_parked(outcome)
    }

    /// Releases up to `count` parked physical handles from the shared free pool (`front = false`
    /// pops from the back first) and returns a [`PendingRelease`] yielding how many handles were
    /// released once `cuMemRelease` finishes on `cuda-reclaim`.
    pub fn release_parked(&mut self, count: usize, front: bool) -> Result<PendingRelease<usize>> {
        let (n, mut batch, payloads) = self.take_release_parked_with_payloads(count, front);
        if !payloads.is_empty() {
            batch.defer_payload(payloads);
        }
        batch.release_with(n)
    }

    /// Detaches up to `count` parked physical handles from the shared free pool (`front = false`
    /// pops from the back first) into a [`ReleasedSegments`] batch so callers can run
    /// `cuMemRelease` outside the mapping mutex.
    pub fn take_release_parked(&mut self, count: usize, front: bool) -> (usize, ReleasedSegments) {
        let (n, batch, _payloads) = self.take_release_parked_with_payloads(count, front);
        (n, batch)
    }

    /// Like [`Self::take_release_parked`], also returning detached caller payloads for out-of-lock
    /// drop strictly after `ReleasedSegments::release()`.
    pub fn take_release_parked_with_payloads(
        &mut self,
        count: usize,
        front: bool,
    ) -> (usize, ReleasedSegments, Vec<P>) {
        self.table.take_release_parked(count, front)
    }

    /// Releases parked physical handles at the given indices in `self.parked` (deduplicated and
    /// removed in descending index order so indices stay stable) and returns a [`PendingRelease`]
    /// yielding how many handles were released once `cuMemRelease` finishes on `cuda-reclaim`.
    pub fn release_parked_indices(&mut self, indices: &[usize]) -> Result<PendingRelease<usize>> {
        let (released, mut batch, payloads) =
            self.take_release_parked_indices_with_payloads(indices);
        if !payloads.is_empty() {
            batch.defer_payload(payloads);
        }
        batch.release_with(released)
    }

    /// Detaches parked physical handles at the given indices in `self.parked` (deduplicated and
    /// removed in descending index order so indices stay stable) into a [`ReleasedSegments`] batch
    /// so callers can run `cuMemRelease` outside the mapping mutex.
    pub fn take_release_parked_indices(&mut self, indices: &[usize]) -> (usize, ReleasedSegments) {
        let (n, batch, _payloads) = self.take_release_parked_indices_with_payloads(indices);
        (n, batch)
    }

    /// Like [`Self::take_release_parked_indices`], also returning detached caller payloads for
    /// out-of-lock drop strictly after `ReleasedSegments::release()`.
    pub fn take_release_parked_indices_with_payloads(
        &mut self,
        indices: &[usize],
    ) -> (usize, ReleasedSegments, Vec<P>) {
        self.table.take_release_parked_indices(indices)
    }

    /// Kernel-facing reservation [`Lease`] covering the entire reserved kernel VA range
    /// `[kernel_address, kernel_address + kernel_len)` and keeping this [`DualMapping`] alive
    /// until every lease drops.
    ///
    /// Mints a reservation lease ([`Lease::reservation`]) rather than a direct-mapping lease on
    /// segment 0, because individual segments (including segment 0) may start unmapped or be
    /// unmapped, parked, and moved while the reservation lives. Narrowing via [`Lease::slice`] or
    /// [`Lease::narrow`] for a direct copy/fill still mints a live `DeviceModel` trace lease at
    /// the narrowed mapped slice.
    pub fn kernel_lease(self: &Arc<Self>) -> Lease
    where
        P: Sync,
    {
        let range = DeviceRange::new(
            DevicePtr::from_address(self.table.kernel_address),
            self.kernel_bytes,
        );
        // SAFETY: `Arc<Self>` keeps `self` and its VA reservations alive until every lease drops;
        // individual segment lifetimes are enforced by `DualMapping` / `AddressSpace` and by the
        // narrowed direct leases minted for copies and fills.
        unsafe { Lease::reservation(Arc::clone(self), range) }
    }

    /// Kernel-facing [`Lease`] narrowed to segment `index` (`ReadOnly` for
    /// [`SegmentKind::DualReadOnly`], `ReadWrite` for [`SegmentKind::ReadWrite`]). Refuses
    /// [`SegmentKind::Guard`] and unmapped segments.
    pub fn segment_ro_lease(self: &Arc<Self>, index: usize) -> Result<Lease>
    where
        P: Sync,
    {
        let Some(seg) = self.table.segments.get(index) else {
            return Err(Error::invalid(format!("segment {index} does not exist")));
        };
        if seg.kind == SegmentKind::Guard {
            return Err(Error::invalid(format!(
                "segment {index} is a Guard hole and cannot be leased"
            )));
        }
        if !seg.is_fully_mapped() {
            return Err(Error::invalid(format!("segment {index} is not mapped")));
        }
        let range = DeviceRange::new(
            DevicePtr::from_address(self.table.kernel_address + seg.kernel_offset as u64),
            seg.mapped,
        );
        // SAFETY: `Arc<Self>` keeps `self` alive until every lease drops.
        Ok(unsafe { Lease::new(Arc::clone(self), range) })
    }

    /// Base-private [`Lease<ReadWrite>`] for [`SegmentKind::DualReadOnly`] segment `index`.
    ///
    /// The returned [`Lease<ReadWrite>`] cannot be converted into a kernel-facing [`Lease`],
    /// [`DevicePtr`], `ops::Tensor`, or `Handles<ObjectEntry>`.
    pub fn segment_write_lease(self: &Arc<Self>, index: usize) -> Result<Lease<ReadWrite>>
    where
        P: Sync,
    {
        let Some(seg) = self.table.segments.get(index) else {
            return Err(Error::invalid(format!("segment {index} does not exist")));
        };
        if seg.kind != SegmentKind::DualReadOnly {
            return Err(Error::invalid(format!(
                "segment {index} has role {:?}, not DualReadOnly",
                seg.kind
            )));
        }
        if !seg.is_fully_mapped() {
            return Err(Error::invalid(format!("segment {index} is not mapped")));
        }
        let rw_base = self
            .table
            .rw_address
            .ok_or_else(|| Error::invalid("dual mapping holds no write alias"))?;
        let rw_offset = seg
            .rw_offset
            .ok_or_else(|| Error::invalid(format!("segment {index} has no write alias offset")))?;
        let range = DeviceRange::new(
            DevicePtr::from_address(rw_base + rw_offset as u64),
            seg.mapped,
        );
        // SAFETY: `range` lies exclusively in `rw_range` (`ReadWrite`), owned by `Arc<Self>`.
        Ok(unsafe { Lease::<ReadWrite>::new_read_write(Arc::clone(self), range) })
    }

    /// Base-private [`Lease<ReadWrite>`] corresponding to kernel-range byte span
    /// `[kernel_offset, kernel_offset + bytes)`, validated to lie entirely within a contiguous
    /// mapped [`SegmentKind::DualReadOnly`] run (supporting multi-segment blocks straddling 2 MiB
    /// boundaries in `ImmutableArena`).
    pub fn write_lease_at(
        self: &Arc<Self>,
        kernel_offset: u64,
        bytes: u64,
    ) -> Result<Lease<ReadWrite>>
    where
        P: Sync,
    {
        // SAFETY: `Arc<Self>` keeps `self` alive until every write lease drops.
        unsafe { self.write_lease_at_with(Arc::clone(self), kernel_offset, bytes) }
    }

    /// Base-private [`Lease<ReadWrite>`] for `[kernel_offset, kernel_offset + bytes)`, sharing
    /// `owner`.
    ///
    /// # Safety
    ///
    /// `owner` must keep this [`DualMapping`] alive for at least as long as any clone of `owner`
    /// exists (for example, `Arc<Storage>` holding `Mutex<DualMapping<P>>`).
    pub unsafe fn write_lease_at_with<T: Any + Send + Sync>(
        &self,
        owner: Arc<T>,
        kernel_offset: u64,
        bytes: u64,
    ) -> Result<Lease<ReadWrite>> {
        // SAFETY: forwarded from caller.
        unsafe {
            self.table
                .view
                .write_lease_at_with(owner, kernel_offset, bytes)
        }
    }
}

/// Verifies that `fence` authorizes VMM unmap/park/move operations on `expected` device.
fn check_fence_device(expected: DeviceId, fence: &StreamFence) -> Result<()> {
    if fence.device() != expected {
        return Err(Error::invalid(format!(
            "StreamFence for {} cannot authorize VMM unmap on {expected}",
            fence.device(),
        )));
    }
    Ok(())
}

/// Standalone transactional batch mapper over pre-validated `(DualSlotTarget, PendingMap<P>)`
/// pairs, executing `AddressSpace` region registration, `cuMemMap`, and per-segment
/// `cuMemSetAccess`.
///
/// Unwinds every mapped alias and region on error and returns every caller [`PendingMap<P>`] (with
/// its caller payload `P`) in exact original input order.
/// Partitioned result of applying a [`DualUnmapOutcome`] to [`DualSlotTable`].
struct AppliedUnmap<P> {
    result: Result<()>,
    detached: Vec<(usize, ParkedSegment<P>)>,
    intact_indices: Vec<usize>,
    partial_indices: Vec<usize>,
}

type MapTargetsResult<P> = std::result::Result<Vec<StagedMap<P>>, (Error, Vec<PendingMap<P>>)>;

fn map_targets_in_context<P>(
    background: &Background,
    device: DeviceId,
    kernel_address: u64,
    rw_address: Option<u64>,
    access: &[DeviceId],
    targets: &[DualSlotTarget],
    entries: Vec<PendingMap<P>>,
) -> MapTargetsResult<P> {
    if entries.is_empty() {
        return Ok(Vec::new());
    }
    let driver = match crate::driver::driver() {
        Ok(driver) => driver,
        Err(error) => return Err((error, entries)),
    };
    let total = entries.len();
    let mut resolved_spans = Vec::with_capacity(total);
    for entry in &entries {
        match entry.backing.map_spans(entry.bytes) {
            Ok(spans) => resolved_spans.push(spans),
            Err(error) => return Err((error, entries)),
        }
    }

    let mut ordered: Vec<PlannedMap<P>> = entries
        .into_iter()
        .zip(targets.iter().copied())
        .zip(resolved_spans)
        .enumerate()
        .map(|(order, ((entry, target), spans))| PlannedMap {
            order,
            entry,
            kernel_offset: target.kernel_offset,
            rw_target: target.rw_target,
            protection: target.protection,
            spans,
        })
        .collect();
    ordered.sort_by_key(|plan| plan.kernel_offset);

    let mut staged: Vec<StagedMap<P>> = Vec::with_capacity(total);
    let mut iter = ordered.into_iter();
    let mut map_error: Option<(Error, usize, PendingMap<P>)> = None;

    for plan in iter.by_ref() {
        let PlannedMap {
            order,
            entry,
            kernel_offset,
            rw_target,
            protection,
            spans,
        } = plan;
        let kernel_addr = kernel_address + kernel_offset as u64;
        let bytes = entry.bytes;

        let kernel_region = match Region::map(device, kernel_addr, bytes, region_access(protection))
        {
            Ok(region) => region,
            Err(error) => {
                map_error = Some((error, order, entry));
                break;
            }
        };
        let rw_region = match rw_target {
            Some((_, rw_addr)) => {
                match Region::map(device, rw_addr, bytes, RegionAccess::ReadWrite) {
                    Ok(region) => Some(region),
                    Err(error) => {
                        let _ = kernel_region.retire_and_unmap();
                        map_error = Some((error, order, entry));
                        break;
                    }
                }
            }
            None => None,
        };

        if let Err(error) = map_contiguous_spans(background, driver, kernel_addr, &spans) {
            if let Some(region) = rw_region {
                let _ = region.retire_and_unmap();
            }
            let _ = kernel_region.retire_and_unmap();
            map_error = Some((error, order, entry));
            break;
        }
        if let Some((_, rw_addr)) = rw_target
            && let Err(error) = map_contiguous_spans(background, driver, rw_addr, &spans)
        {
            {
                let gate = crate::driver_gate::enter_driver_op(background, "cuMemUnmap");
                // SAFETY: unwind kernel mapping made immediately above.
                let _ = unsafe { driver.mem_unmap(&gate, kernel_addr, bytes) };
            }
            if let Some(region) = rw_region {
                let _ = region.retire_and_unmap();
            }
            let _ = kernel_region.retire_and_unmap();
            map_error = Some((error, order, entry));
            break;
        }

        staged.push(StagedMap {
            order,
            index: entry.index,
            kernel_offset,
            kernel_addr,
            rw_target,
            bytes,
            protection,
            kernel_region,
            rw_region,
            backing: entry.backing,
            reservation: entry.reservation,
            payload: entry.payload,
        });
    }

    let unwind = |staged: Vec<StagedMap<P>>,
                  failed: Option<(usize, PendingMap<P>)>,
                  rest: std::vec::IntoIter<PlannedMap<P>>|
     -> Vec<PendingMap<P>> {
        let mut restored: Vec<Option<PendingMap<P>>> = (0..total).map(|_| None).collect();
        for item in staged {
            if let Some((_, rw_addr)) = item.rw_target {
                let gate = crate::driver_gate::enter_driver_op(background, "cuMemUnmap");
                // SAFETY: `rw_addr` was freshly mapped inside this call and never exposed.
                let _ = unsafe { driver.mem_unmap(&gate, rw_addr, item.bytes) };
            }
            {
                let gate = crate::driver_gate::enter_driver_op(background, "cuMemUnmap");
                // SAFETY: `kernel_addr` was freshly mapped inside this call and never exposed.
                let _ = unsafe { driver.mem_unmap(&gate, item.kernel_addr, item.bytes) };
            }
            if let Some(region) = item.rw_region {
                let _ = region.retire_and_unmap();
            }
            let _ = item.kernel_region.retire_and_unmap();
            restored[item.order] = Some(PendingMap {
                index: item.index,
                bytes: item.bytes,
                backing: item.backing,
                reservation: item.reservation,
                payload: item.payload,
            });
        }
        if let Some((order, entry)) = failed {
            restored[order] = Some(entry);
        }
        for plan in rest {
            restored[plan.order] = Some(plan.entry);
        }
        restored.into_iter().flatten().collect()
    };

    if let Some((error, order, entry)) = map_error {
        return Err((error, unwind(staged, Some((order, entry)), iter)));
    }

    // Grant access at natural single-segment physical VMM granularity (matching `cuMemMap` /
    // `cuMemRelease` symmetry) instead of coalescing across segments so every `cuMemSetAccess`
    // releases `driver_gate` after one segment and lets live `collective_submit` preempt.
    let mut rw_mapped: Vec<(usize, usize)> = staged
        .iter()
        .filter_map(|item| {
            (item.bytes > 0)
                .then(|| item.rw_target.map(|(rw_off, _)| (rw_off, item.bytes)))
                .flatten()
        })
        .collect();
    for item in &staged {
        if item.bytes == 0 {
            continue;
        }
        if let Err(error) = grant_devices(
            background,
            kernel_address + item.kernel_offset as u64,
            item.bytes,
            access,
            item.protection,
        ) {
            return Err((error, unwind(staged, None, iter)));
        }
    }
    if let Some(rw_base) = rw_address {
        rw_mapped.sort_unstable_by_key(|&(offset, _)| offset);
        for (offset, bytes) in rw_mapped {
            if let Err(error) = grant_devices(
                background,
                rw_base + offset as u64,
                bytes,
                &[device],
                Protection::ReadWrite,
            ) {
                return Err((error, unwind(staged, None, iter)));
            }
        }
    }

    Ok(staged)
}

/// Executes per-segment `cuMemUnmap` operations per alias outside any [`DualMapping`] mutex,
/// acquiring and releasing `driver_gate` around each individual physical segment so foreground
/// `collective_submit` preempts between segments rather than waiting behind a monolithic
/// multi-GiB unmap.
fn execute_unmap_spans(
    reclaim: &Reclaim,
    driver: &Driver,
    count: usize,
    rw_spans: Vec<(u64, usize, usize)>,
    kernel_spans: Vec<(u64, usize, usize)>,
) -> (Result<()>, Vec<bool>, Vec<bool>) {
    execute_unmap_spans_with(
        reclaim,
        count,
        rw_spans,
        kernel_spans,
        |gate, addr, bytes| {
            // SAFETY: `[addr, addr + bytes)` is one mapped segment owned by this mapping.
            driver.check(unsafe { driver.mem_unmap(gate, addr, bytes) }, "cuMemUnmap")
        },
    )
}

/// Runs `unmap` once per non-empty segment in ascending address order (first `rw_spans`, then
/// `kernel_spans`) with a dedicated `driver_gate::enter_driver_op(reclaim, "cuMemUnmap")` guard around
/// every segment.
fn execute_unmap_spans_with(
    reclaim: &Reclaim,
    count: usize,
    mut rw_spans: Vec<(u64, usize, usize)>,
    mut kernel_spans: Vec<(u64, usize, usize)>,
    mut unmap: impl FnMut(&crate::driver_gate::DriverOpGuard, u64, usize) -> Result<()>,
) -> (Result<()>, Vec<bool>, Vec<bool>) {
    let mut rw_unmapped = vec![false; count];
    let mut kernel_unmapped = vec![false; count];
    let mut unmap_result = Ok(());

    rw_spans.retain(|&(_, bytes, _)| bytes > 0);
    rw_spans.sort_unstable_by_key(|&(addr, _, _)| addr);
    for (rw_addr, bytes, pos) in rw_spans {
        let res = {
            let gate = crate::driver_gate::enter_serialized_driver_op(reclaim, "cuMemUnmap");
            unmap(&gate, rw_addr, bytes)
        };
        if res.is_ok() {
            rw_unmapped[pos] = true;
        }
        unmap_result = unmap_result.and(res);
    }

    kernel_spans.retain(|&(_, bytes, _)| bytes > 0);
    kernel_spans.sort_unstable_by_key(|&(addr, _, _)| addr);
    for (kernel_addr, bytes, pos) in kernel_spans {
        let res = {
            let gate = crate::driver_gate::enter_serialized_driver_op(reclaim, "cuMemUnmap");
            unmap(&gate, kernel_addr, bytes)
        };
        if res.is_ok() {
            kernel_unmapped[pos] = true;
        }
        unmap_result = unmap_result.and(res);
    }

    (unmap_result, rw_unmapped, kernel_unmapped)
}

impl DualMapReservation {
    /// Creates exportable physical storage for the single reserved slot and maps it.
    fn execute_create_exportable<P>(
        self,
        background: &Background,
    ) -> Result<(DualMappedBatch<P>, OwnedFd)> {
        let Some(&slot) = self.slots.first() else {
            return Err(Error::invalid("create_segment requires one reserved slot"));
        };
        let (created, descriptor) =
            PhysicalAllocation::create(background, self.device, slot.bytes)?;
        let batch = self.execute_map_created(background, created)?;
        Ok((batch, descriptor))
    }

    /// Maps a pre-created exportable [`PhysicalAllocation`] into the single reserved slot without
    /// acquiring `private::lock_device_window`.
    fn execute_map_created<P>(
        self,
        background: &Background,
        created: PhysicalAllocation,
    ) -> Result<DualMappedBatch<P>> {
        let Some(&slot) = self.slots.first() else {
            return Err(Error::invalid(
                "map_created_segment requires one reserved slot",
            ));
        };
        if created.len() != slot.bytes {
            return Err(Error::invalid(format!(
                "segment {} expects {} bytes, got {}-byte physical allocation",
                slot.index,
                slot.bytes,
                created.len()
            )));
        }
        let context = PrimaryContext::retain(self.device)?;
        let _guard = context.enter()?;
        match map_targets_in_context::<P>(
            background,
            self.device,
            self.kernel_address,
            self.rw_address,
            &self.access,
            &self.slots,
            vec![PendingMap {
                index: slot.index,
                bytes: slot.bytes,
                backing: SegmentBacking::Created(Arc::new(created)),
                reservation: None,
                payload: None,
            }],
        ) {
            Ok(staged) => Ok(DualMappedBatch { staged }),
            Err((error, _)) => Err(error),
        }
    }

    /// Creates process-local (non-exported) physical storage for the single reserved slot (honoring
    /// its requested partial/full `bytes`), booking `PrivateReservation` internally.
    fn execute_create_local<P>(self, background: &Background) -> Result<DualMappedBatch<P>> {
        let Some(&slot) = self.slots.first() else {
            return Err(Error::invalid(
                "create_segment_local requires one reserved slot",
            ));
        };
        let granularity = HandleType::Descriptor.granularity(self.device)?;
        if slot.bytes == 0 || !slot.bytes.is_multiple_of(granularity) || slot.bytes > slot.reserved
        {
            return Err(Error::invalid(format!(
                "segment {} of {} bytes cannot hold {} bytes in multiples of the \
                 {granularity}-byte granularity",
                slot.index, slot.reserved, slot.bytes
            )));
        }
        let reservation = crate::private::reserve(
            self.device,
            slot.bytes as u64,
            crate::private::NvmlPresence::Counted,
        )?;
        let local = match LocalAllocation::create(background, self.device, slot.bytes, reservation)
        {
            Ok(local) => local,
            Err((error, reservation)) => {
                drop(reservation);
                return Err(error);
            }
        };
        self.execute_map_local(background, local)
    }

    /// Maps a pre-created [`LocalAllocation`] into the single reserved slot without acquiring
    /// `private::lock_device_window`.
    fn execute_map_local<P>(
        self,
        background: &Background,
        local: LocalAllocation,
    ) -> Result<DualMappedBatch<P>> {
        let Some(&slot) = self.slots.first() else {
            return Err(Error::invalid(
                "map_local_segment requires one reserved slot",
            ));
        };
        if local.bytes() != slot.bytes || slot.bytes > slot.reserved {
            return Err(Error::invalid(format!(
                "segment {} of {} bytes cannot map {}-byte local allocation (planned {} bytes)",
                slot.index,
                slot.reserved,
                local.bytes(),
                slot.bytes
            )));
        }
        let context = PrimaryContext::retain(self.device)?;
        let _guard = context.enter()?;
        let (handle, reservation) = local.into_parts()?;
        match map_targets_in_context::<P>(
            background,
            self.device,
            self.kernel_address,
            self.rw_address,
            &self.access,
            &self.slots,
            vec![PendingMap {
                index: slot.index,
                bytes: slot.bytes,
                backing: SegmentBacking::Owned(Arc::new(handle)),
                reservation: None,
                payload: None,
            }],
        ) {
            Ok(mut staged) => {
                if let Some(entry) = staged.first_mut() {
                    entry.reservation = Some(reservation);
                }
                Ok(DualMappedBatch { staged })
            }
            Err((error, returned)) => {
                // Drop `returned` first so `OwnedAllocationHandle::drop` queues `cuMemRelease` on
                // `cuda-reclaim`, then defer dropping `reservation` behind it so `Item::Private`
                // lowers strictly after physical HBM returns to CUDA.
                drop(returned);
                reclaim::defer(move |_reclaim| {
                    drop(reservation);
                    Ok(())
                });
                Err(error)
            }
        }
    }

    /// Maps pre-acquired physical [`PhysicalAllocation`] slab lists and caller payloads onto each
    /// reserved slot, returning every caller `Option<P>` untouched on failure.
    fn execute_map_allocations<P>(
        self,
        background: &Background,
        slabs: Vec<Vec<Arc<PhysicalAllocation>>>,
        payloads: Vec<Option<P>>,
    ) -> std::result::Result<DualMappedBatch<P>, (Error, Vec<Option<P>>)> {
        if self.slots.is_empty() {
            return Ok(DualMappedBatch { staged: Vec::new() });
        }
        if slabs.len() != self.slots.len() || payloads.len() != self.slots.len() {
            return Err((
                Error::invalid(format!(
                    "expected {} slab vectors and payloads for reserved slots, got {} / {}",
                    self.slots.len(),
                    slabs.len(),
                    payloads.len()
                )),
                payloads,
            ));
        }
        for (slot, allocs) in self.slots.iter().zip(&slabs) {
            let meta: Vec<(DeviceId, usize, bool)> = allocs
                .iter()
                .map(|alloc| (alloc.device(), alloc.len(), alloc.raw_handle().is_some()))
                .collect();
            if let Err(error) = validate_slab_spans(self.device, slot.bytes, &meta) {
                return Err((error, payloads));
            }
        }
        let context = match PrimaryContext::retain(self.device) {
            Ok(context) => context,
            Err(error) => return Err((error, payloads)),
        };
        let _guard = match context.enter() {
            Ok(guard) => guard,
            Err(error) => return Err((error, payloads)),
        };
        let pending = self
            .slots
            .iter()
            .zip(slabs)
            .zip(payloads)
            .map(|((slot, allocs), payload)| PendingMap {
                index: slot.index,
                bytes: slot.bytes,
                backing: SegmentBacking::Slabs(allocs),
                reservation: None,
                payload,
            })
            .collect();
        match map_targets_in_context(
            background,
            self.device,
            self.kernel_address,
            self.rw_address,
            &self.access,
            &self.slots,
            pending,
        ) {
            Ok(staged) => Ok(DualMappedBatch { staged }),
            Err((error, returned)) => {
                let returned_payloads = returned.into_iter().map(|entry| entry.payload).collect();
                Err((error, returned_payloads))
            }
        }
    }

    /// Imports POSIX descriptors and maps them onto each reserved slot.
    fn execute_import<P>(
        self,
        background: &Background,
        descriptors: &[&OwnedFd],
    ) -> Result<DualMappedBatch<P>> {
        if self.slots.is_empty() {
            return Ok(DualMappedBatch { staged: Vec::new() });
        }
        if descriptors.len() != self.slots.len() {
            return Err(Error::invalid(format!(
                "expected {} descriptors for reserved slots, got {}",
                self.slots.len(),
                descriptors.len()
            )));
        }
        let context = PrimaryContext::retain(self.device)?;
        let _guard = context.enter()?;
        let workers = default_import_workers(descriptors.len());
        let imported = import_descriptors(background, self.device, descriptors, workers)?;
        let pending = self
            .slots
            .iter()
            .zip(imported)
            .map(|(slot, owned)| PendingMap {
                index: slot.index,
                bytes: slot.bytes,
                backing: SegmentBacking::Owned(Arc::new(owned)),
                reservation: None,
                payload: None,
            })
            .collect();
        match map_targets_in_context(
            background,
            self.device,
            self.kernel_address,
            self.rw_address,
            &self.access,
            &self.slots,
            pending,
        ) {
            Ok(staged) => Ok(DualMappedBatch { staged }),
            Err((error, _)) => Err(error),
        }
    }
}

impl DualUnmapPlan {
    fn empty(device: DeviceId, check_result: Result<()>) -> Self {
        Self {
            device,
            authorized: Vec::new(),
            rw_spans: Vec::new(),
            kernel_spans: Vec::new(),
            needs_rw: Vec::new(),
            needs_kernel: Vec::new(),
            check_result,
        }
    }

    /// Executes per-segment `cuMemUnmap` calls for every alias in this plan.
    fn execute(self, reclaim: &Reclaim) -> DualUnmapOutcome {
        let count = self.authorized.len();
        if count == 0 {
            return DualUnmapOutcome {
                authorized: self.authorized,
                needs_rw: self.needs_rw,
                needs_kernel: self.needs_kernel,
                rw_unmapped: Vec::new(),
                kernel_unmapped: Vec::new(),
                check_result: self.check_result,
                unmap_result: Ok(()),
            };
        }
        let context = match PrimaryContext::retain(self.device) {
            Ok(context) => context,
            Err(error) => {
                return DualUnmapOutcome {
                    authorized: self.authorized,
                    needs_rw: self.needs_rw,
                    needs_kernel: self.needs_kernel,
                    rw_unmapped: vec![false; count],
                    kernel_unmapped: vec![false; count],
                    check_result: self.check_result,
                    unmap_result: Err(error),
                };
            }
        };
        let _guard = match context.enter() {
            Ok(guard) => guard,
            Err(error) => {
                return DualUnmapOutcome {
                    authorized: self.authorized,
                    needs_rw: self.needs_rw,
                    needs_kernel: self.needs_kernel,
                    rw_unmapped: vec![false; count],
                    kernel_unmapped: vec![false; count],
                    check_result: self.check_result,
                    unmap_result: Err(error),
                };
            }
        };
        let driver = match driver() {
            Ok(driver) => driver,
            Err(error) => {
                return DualUnmapOutcome {
                    authorized: self.authorized,
                    needs_rw: self.needs_rw,
                    needs_kernel: self.needs_kernel,
                    rw_unmapped: vec![false; count],
                    kernel_unmapped: vec![false; count],
                    check_result: self.check_result,
                    unmap_result: Err(error),
                };
            }
        };
        let (unmap_result, rw_unmapped, kernel_unmapped) =
            execute_unmap_spans(reclaim, driver, count, self.rw_spans, self.kernel_spans);
        DualUnmapOutcome {
            authorized: self.authorized,
            needs_rw: self.needs_rw,
            needs_kernel: self.needs_kernel,
            rw_unmapped,
            kernel_unmapped,
            check_result: self.check_result,
            unmap_result,
        }
    }
}

impl<P> DualMovePlan<P> {
    /// Executes source `cuMemUnmap`, destination `cuMemMap` + `cuMemSetAccess` in LIFO order, and
    /// rollback remap onto source on destination failure. Detached handles and caller payloads are
    /// returned in `orphaned` / `detached_payloads` rather than released in place so callers drop
    /// payloads strictly after `orphaned.release()` and outside any mutex.
    fn execute(mut self, background: &Background) -> DualMoveOutcome<P> {
        if self.sources.is_empty() {
            return DualMoveOutcome {
                kind: DualMoveOutcomeKind::Noop,
            };
        }
        let context = match PrimaryContext::retain(self.device) {
            Ok(context) => context,
            Err(error) => {
                return DualMoveOutcome {
                    kind: DualMoveOutcomeKind::RestoreIntact {
                        sources: self.sources,
                        error,
                    },
                };
            }
        };
        let _guard = match context.enter() {
            Ok(guard) => guard,
            Err(error) => {
                return DualMoveOutcome {
                    kind: DualMoveOutcomeKind::RestoreIntact {
                        sources: self.sources,
                        error,
                    },
                };
            }
        };
        let driver = match driver() {
            Ok(driver) => driver,
            Err(error) => {
                return DualMoveOutcome {
                    kind: DualMoveOutcomeKind::RestoreIntact {
                        sources: self.sources,
                        error,
                    },
                };
            }
        };

        let count = self.sources.len();
        let mut rw_spans = Vec::new();
        let mut kernel_spans = Vec::with_capacity(count);
        for (pos, src) in self.sources.iter().enumerate() {
            let kernel_addr = self.kernel_address + src.target.kernel_offset as u64;
            kernel_spans.push((kernel_addr, src.target.bytes, pos));
            if let Some((_, rw_addr)) = src.target.rw_target {
                rw_spans.push((rw_addr, src.target.bytes, pos));
            }
        }
        let (mut unmap_result, rw_unmapped, kernel_unmapped) =
            execute_unmap_spans(background, driver, count, rw_spans, kernel_spans);

        // Release `AddressSpace` regions and emit trace events strictly for aliases that unmapped.
        for (pos, src) in self.sources.iter_mut().enumerate() {
            if let Some((_, rw_addr)) = src.target.rw_target
                && rw_unmapped[pos]
            {
                if let Some(region) = src.rw_region.take()
                    && let Err((region, error)) = region.retire_and_unmap()
                {
                    region.leak();
                    unmap_result = unmap_result.and(Err(error));
                }
                crate::trace::release(crate::trace::Range::Address(rw_addr));
                crate::trace::unmap(crate::trace::Range::Address(rw_addr));
            }
            if kernel_unmapped[pos] {
                let kernel_addr = self.kernel_address + src.target.kernel_offset as u64;
                if let Some(region) = src.kernel_region.take()
                    && let Err((region, error)) = region.retire_and_unmap()
                {
                    region.leak();
                    unmap_result = unmap_result.and(Err(error));
                }
                crate::trace::release(crate::trace::Range::Address(kernel_addr));
                crate::trace::unmap(crate::trace::Range::Address(kernel_addr));
            }
        }

        if let Err(error) = unmap_result {
            let mut cleared_src = Vec::new();
            let mut surviving = Vec::new();
            let mut orphaned = Vec::new();
            let mut detached_payloads = Vec::new();
            for (pos, src) in self.sources.into_iter().enumerate() {
                let rem_kernel = !kernel_unmapped[pos];
                let rem_rw = src.target.rw_target.is_some() && !rw_unmapped[pos];
                if !rem_kernel && !rem_rw {
                    cleared_src.push(src.target.index);
                    if let Some(payload) = src.payload {
                        detached_payloads.push(payload);
                    }
                    orphaned.push(ReleasedItem::Dual {
                        backing: src.backing,
                        reservation: src.reservation,
                    });
                } else {
                    surviving.push((src, rem_kernel, rem_rw));
                }
            }
            return DualMoveOutcome {
                kind: DualMoveOutcomeKind::UnmapFailed {
                    cleared_src,
                    orphaned: ReleasedSegments {
                        unmap_result: Ok(()),
                        items: orphaned,
                        deferred_payloads: Vec::new(),
                    },
                    detached_payloads,
                    surviving,
                    error,
                },
            };
        }

        // All source segments unmapped cleanly: map onto destinations in LIFO tail order.
        let src_targets: Vec<DualSlotTarget> = self.sources.iter().map(|s| s.target).collect();
        let src_indices: Vec<usize> = src_targets.iter().map(|t| t.index).collect();
        self.sources.reverse();
        let dst_pending: Vec<PendingMap<P>> = self
            .sources
            .into_iter()
            .zip(self.destinations.iter())
            .map(|(src, dst)| PendingMap {
                index: dst.index,
                bytes: src.target.bytes,
                backing: src.backing,
                reservation: src.reservation,
                payload: src.payload,
            })
            .collect();

        match map_targets_in_context(
            background,
            self.device,
            self.kernel_address,
            self.rw_address,
            &self.access,
            &self.destinations,
            dst_pending,
        ) {
            Ok(staged_dst) => DualMoveOutcome {
                kind: DualMoveOutcomeKind::Moved {
                    src_indices,
                    staged_dst,
                },
            },
            Err((error, mut restored)) => {
                // Roll back by restoring every unconsumed handle (with its payload) onto its
                // original source slot so handles are never silently dropped.
                restored.reverse();
                let src_pending: Vec<PendingMap<P>> = restored
                    .into_iter()
                    .zip(src_targets.iter())
                    .map(|(entry, src)| PendingMap {
                        index: src.index,
                        bytes: entry.bytes,
                        backing: entry.backing,
                        reservation: entry.reservation,
                        payload: entry.payload,
                    })
                    .collect();
                let (remapped_src, orphaned, detached_payloads) = match map_targets_in_context(
                    background,
                    self.device,
                    self.kernel_address,
                    self.rw_address,
                    &self.access,
                    &src_targets,
                    src_pending,
                ) {
                    Ok(remapped) => (remapped, ReleasedSegments::empty(), Vec::new()),
                    Err((_, failed_pending)) => {
                        let mut items = Vec::with_capacity(failed_pending.len());
                        let mut payloads = Vec::with_capacity(failed_pending.len());
                        for entry in failed_pending {
                            if let Some(payload) = entry.payload {
                                payloads.push(payload);
                            }
                            items.push(ReleasedItem::Dual {
                                backing: entry.backing,
                                reservation: entry.reservation,
                            });
                        }
                        (
                            Vec::new(),
                            ReleasedSegments {
                                unmap_result: Ok(()),
                                items,
                                deferred_payloads: Vec::new(),
                            },
                            payloads,
                        )
                    }
                };
                DualMoveOutcome {
                    kind: DualMoveOutcomeKind::RolledBack {
                        src_indices,
                        remapped_src,
                        orphaned,
                        detached_payloads,
                        error,
                    },
                }
            }
        }
    }
}

impl<P> DualMapParkedPlan<P> {
    /// Maps the extracted parked physical handles (with caller payloads) onto their destination
    /// slots, unwinding cleanly on failure.
    fn execute(self, background: &Background) -> DualMapParkedOutcome<P> {
        if self.selected.is_empty() {
            return DualMapParkedOutcome {
                kind: DualMapParkedOutcomeKind::Mapped(DualMappedBatch { staged: Vec::new() }),
            };
        }
        let context = match PrimaryContext::retain(self.reservation.device) {
            Ok(context) => context,
            Err(error) => {
                return DualMapParkedOutcome {
                    kind: DualMapParkedOutcomeKind::Failed {
                        restored: self.selected,
                        error,
                    },
                };
            }
        };
        let _guard = match context.enter() {
            Ok(guard) => guard,
            Err(error) => {
                return DualMapParkedOutcome {
                    kind: DualMapParkedOutcomeKind::Failed {
                        restored: self.selected,
                        error,
                    },
                };
            }
        };

        let mut orig_indices = Vec::with_capacity(self.selected.len());
        let mut pending = Vec::with_capacity(self.selected.len());
        for ((orig_idx, parked), slot) in
            self.selected.into_iter().zip(self.reservation.slots.iter())
        {
            orig_indices.push(orig_idx);
            pending.push(PendingMap {
                index: slot.index,
                bytes: parked.bytes,
                backing: parked.backing,
                reservation: parked.reservation,
                payload: parked.payload,
            });
        }

        match map_targets_in_context(
            background,
            self.reservation.device,
            self.reservation.kernel_address,
            self.reservation.rw_address,
            &self.reservation.access,
            &self.reservation.slots,
            pending,
        ) {
            Ok(staged) => DualMapParkedOutcome {
                kind: DualMapParkedOutcomeKind::Mapped(DualMappedBatch { staged }),
            },
            Err((error, restored)) => {
                let restored = orig_indices
                    .into_iter()
                    .zip(restored)
                    .map(|(orig_idx, entry)| {
                        (
                            orig_idx,
                            ParkedSegment {
                                bytes: entry.bytes,
                                backing: entry.backing,
                                reservation: entry.reservation,
                                payload: entry.payload,
                            },
                        )
                    })
                    .collect();
                DualMapParkedOutcome {
                    kind: DualMapParkedOutcomeKind::Failed { restored, error },
                }
            }
        }
    }
}

/// Target VA range sink for [`dispatch_dual_drop_plan`], implemented by [`VirtualRange`] in
/// production and mocked in pure-CPU unit tests to verify async teardown ordering and quarantine.
trait RangeDropTarget {
    fn defer_unmap(&mut self, addr: u64, len: usize);
    fn defer_backing(
        &mut self,
        backing: SegmentBacking,
        reservation: Option<crate::private::PrivateReservation>,
    );
    fn defer_payload<T: Send + 'static>(&mut self, payload: T);
    fn disarm(&mut self);
}

impl RangeDropTarget for VirtualRange {
    fn defer_unmap(&mut self, addr: u64, len: usize) {
        VirtualRange::defer_unmap(self, addr, len);
    }

    fn defer_backing(
        &mut self,
        backing: SegmentBacking,
        reservation: Option<crate::private::PrivateReservation>,
    ) {
        defer_backing(self, backing, reservation);
    }

    fn defer_payload<T: Send + 'static>(&mut self, payload: T) {
        VirtualRange::defer_payload(self, payload);
    }

    fn disarm(&mut self) {
        VirtualRange::disarm(self);
    }
}

/// Routes a drained [`DualDropPlan`] into `rw_range` and `kernel_range` (or `reclaim::quarantine`
/// whenever either VA range is disarmed after a permission-map refusal).
fn dispatch_dual_drop_plan<P: Send + 'static, R: RangeDropTarget>(
    plan: DualDropPlan<P>,
    rw_range: Option<&mut R>,
    kernel_range: &mut R,
) {
    if let Some(rw_range) = rw_range {
        for (addr, len) in plan.rw_unmaps {
            rw_range.defer_unmap(addr, len);
        }
        if plan.rw_leaked {
            rw_range.disarm();
        }
    }
    for (addr, len) in plan.kernel_unmaps {
        kernel_range.defer_unmap(addr, len);
    }
    for (backing, reservation, payload) in plan.quarantined {
        reclaim::quarantine((backing, reservation, payload));
    }
    if plan.rw_leaked || plan.kernel_leaked {
        // Disarming either VA range cancels `cuMemUnmap` for every segment in that range, so all
        // remaining backings and caller payloads (`SlabLease` / `PrivateReservation`) must be
        // quarantined to prevent releasing or returning still-mapped HBM to `SlabPool`.
        if !plan.backings.is_empty() {
            reclaim::quarantine(plan.backings);
        }
        if !plan.payloads.is_empty() {
            reclaim::quarantine(plan.payloads);
        }
        if plan.kernel_leaked {
            kernel_range.disarm();
        }
        return;
    }
    // Keep `plan.payloads` alive across `defer_backing` so pooled `SlabLease` handles stay
    // refcount >= 2 (never falsely adopted into `kernel_range.handles` for `cuMemRelease`), then
    // attach `plan.payloads` to `kernel_range` so `cuda-reclaim` drops them strictly after both
    // `rw_range` and `kernel_range` finish unmapping and freeing in single-threaded FIFO order.
    for (backing, reservation) in plan.backings {
        kernel_range.defer_backing(backing, reservation);
    }
    if !plan.payloads.is_empty() {
        kernel_range.defer_payload(plan.payloads);
    }
}

impl<P: Send + 'static> Drop for DualMapping<P> {
    fn drop(&mut self) {
        self.table.view.clear_all();
        if reclaim::discarding() {
            return;
        }
        // Authorize every remaining mapped alias through the permission map before deferring it to
        // single-threaded FIFO `cuda-reclaim`: `rw_range` (dropped first) unmaps/frees all RW
        // aliases, then `kernel_range` (dropped second) unmaps/frees all kernel aliases, releases
        // unshared physical handles, and drops caller payloads `P` strictly AFTER every unmap.
        let plan = self.table.drain_for_drop();
        dispatch_dual_drop_plan(plan, self.rw_range.as_mut(), &mut self.kernel_range);
    }
}

impl<P: Send + 'static> From<&DualMapping<P>> for crate::DeviceRange {
    /// The whole reserved kernel-facing range, mapped segments and guard pages alike, never the
    /// base-private writable alias.
    fn from(mapping: &DualMapping<P>) -> Self {
        Self::new(
            crate::DevicePtr::from_address(mapping.kernel_address()),
            mapping.kernel_len(),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Pure layout test for guarded single-payload, TableRing, and `[ImmutableArena | GuardPage |
    /// MutableArena]` dual-mapping partitions: verifies guard holes, contiguous `rw_range` runs,
    /// and rejection of unaligned or empty segment lists without touching a GPU.
    #[test]
    fn dual_mapping_layout_keeps_adjacent_dual_segments_contiguous_and_guards_runs() {
        let g = 2 << 20;

        // Invalid inputs are refused.
        assert!(compute_dual_layout(&[], g).is_err());
        assert!(compute_dual_layout(&[(0, SegmentKind::DualReadOnly)], g).is_err());
        assert!(compute_dual_layout(&[(g + 1, SegmentKind::DualReadOnly)], g).is_err());

        // ReadWrite-only layout needs no rw alias reservation.
        let (plans, k_len, rw_len) =
            compute_dual_layout(&[(g, SegmentKind::ReadWrite), (g, SegmentKind::Guard)], g)
                .unwrap();
        assert_eq!(k_len, 2 * g);
        assert_eq!(rw_len, None);
        assert_eq!(plans[0].rw_offset, None);

        // TableRing<2>: [Guard, Dual(2M), Guard, Dual(2M), Guard].
        let (ring, k_len, rw_len) = compute_dual_layout(
            &[
                (g, SegmentKind::Guard),
                (g, SegmentKind::DualReadOnly),
                (g, SegmentKind::Guard),
                (g, SegmentKind::DualReadOnly),
                (g, SegmentKind::Guard),
            ],
            g,
        )
        .unwrap();
        assert_eq!(k_len, 5 * g);
        assert_eq!(rw_len, Some(5 * g));
        assert_eq!(ring[1].kernel_offset, g);
        assert_eq!(ring[1].rw_offset, Some(g));
        assert_eq!(ring[3].kernel_offset, 3 * g);
        assert_eq!(ring[3].rw_offset, Some(3 * g));

        // Dual arena: [Dual(2M), Dual(4M), Guard(2M), ReadWrite(2M)].
        let (arena, k_len, rw_len) = compute_dual_layout(
            &[
                (g, SegmentKind::DualReadOnly),
                (2 * g, SegmentKind::DualReadOnly),
                (g, SegmentKind::Guard),
                (g, SegmentKind::ReadWrite),
            ],
            g,
        )
        .unwrap();
        assert_eq!(k_len, 5 * g);
        // rw_range = [Guard(2M), Dual(2M), Dual(4M), Guard(2M)] = 10 MiB.
        assert_eq!(rw_len, Some(5 * g));
        assert_eq!(arena[0].kernel_offset, 0);
        assert_eq!(arena[0].rw_offset, Some(g));
        assert_eq!(arena[1].kernel_offset, g);
        // Immediately contiguous in rw_range so a block straddling seg 0 and seg 1 gets one slice.
        assert_eq!(arena[1].rw_offset, Some(2 * g));
        assert_eq!(arena[2].rw_offset, None);
        assert_eq!(arena[3].rw_offset, None);
    }

    /// Verifies `DualView` resolves single-segment and cross-segment `DualReadOnly` spans
    /// lock-free while rejecting guards, `ReadWrite` segments, unmapped segments, and
    /// discontinuities, and progresses concurrently while a background thread holds an outer
    /// mutation mutex (simulating a blocked VMM driver call).
    #[test]
    fn write_span_resolver_allows_contiguous_dual_runs_and_rejects_guards_or_gaps() {
        let g = 2 << 20;
        let (plans, _, _) = compute_dual_layout(
            &[
                (g, SegmentKind::DualReadOnly),
                (g, SegmentKind::DualReadOnly),
                (g, SegmentKind::Guard),
                (g, SegmentKind::DualReadOnly),
                (g, SegmentKind::ReadWrite),
            ],
            g,
        )
        .unwrap();

        let rw_base = 0x1_0000_0000_u64;
        let view = DualView::from_plans(Some(rw_base), &plans);
        for (idx, plan) in plans.iter().enumerate() {
            if plan.kind != SegmentKind::Guard {
                view.set_mapped(idx, plan.reserved);
            }
        }

        // Straddling seg 0 and seg 1 (both DualReadOnly, contiguous in kernel and rw).
        let (rw_off, len) = view
            .resolve_write_span_offsets((g - 4096) as u64, 8192)
            .unwrap();
        assert_eq!(rw_off, (2 * g - 4096) as u64);
        assert_eq!(len, 8192);

        // Segment 3 (DualReadOnly after Guard) resolves to its own guarded rw offset.
        let (rw_off3, len3) = view
            .resolve_write_span_offsets((3 * g + 256) as u64, 1024)
            .unwrap();
        assert_eq!(rw_off3, (4 * g + 256) as u64);
        assert_eq!(len3, 1024);

        // Crossing into Guard (seg 2) fails.
        assert!(
            view.resolve_write_span_offsets((2 * g - 64) as u64, 128)
                .is_err()
        );
        // Starting inside Guard fails.
        assert!(view.resolve_write_span_offsets((2 * g) as u64, 64).is_err());
        // Starting inside ReadWrite (seg 4) fails.
        assert!(view.resolve_write_span_offsets((4 * g) as u64, 64).is_err());

        // Unmapping seg 1 atomically rejects straddling spans while seg 0 stays lock-free.
        assert!(view.is_mapped(1));
        view.set_mapped(1, 0);
        assert!(!view.is_mapped(1));
        assert!(
            view.resolve_write_span_offsets((g - 4096) as u64, 8192)
                .is_err()
        );
        assert_eq!(
            view.resolve_write_span_offsets(0, g as u64).unwrap(),
            (g as u64, g)
        );

        // Verify foreground `DualView::write_lease_at_with` and `is_mapped` progress immediately
        // while another thread holds an outer VMM mutation mutex.
        let vmm_mutex = Arc::new(std::sync::Mutex::new(()));
        let (locked_tx, locked_rx) = std::sync::mpsc::sync_channel(1);
        let (release_tx, release_rx) = std::sync::mpsc::sync_channel(1);
        let vmm_bg = Arc::clone(&vmm_mutex);
        let bg = std::thread::spawn(move || {
            let _guard = vmm_bg.lock().unwrap();
            locked_tx.send(()).unwrap();
            release_rx.recv().unwrap();
        });
        locked_rx.recv().unwrap();

        let view_fg = view.clone();
        let owner = Arc::new(());
        let (done_tx, done_rx) = std::sync::mpsc::sync_channel(1);
        let fg = std::thread::spawn(move || {
            assert!(view_fg.is_mapped(0));
            // SAFETY: synthetic unit-test lease never dereferenced on a device.
            let lease = unsafe { view_fg.write_lease_at_with(owner, 4096, 8192) }.unwrap();
            assert_eq!(lease.raw_address(), rw_base + g as u64 + 4096);
            assert_eq!(lease.bytes(), 8192);
            done_tx.send(()).unwrap();
        });
        done_rx
            .recv_timeout(std::time::Duration::from_secs(2))
            .expect("DualView write_lease_at_with must never block behind VMM mutation mutex");
        fg.join().unwrap();
        release_tx.send(()).unwrap();
        bg.join().unwrap();
    }

    #[test]
    fn validate_slab_spans_accepts_back_to_back_slabs_and_rejects_mismatches() {
        let dev0 = DeviceId(0);
        let dev1 = DeviceId(1);
        let slab = 128usize << 20;

        // Single uniform slab and multi-slab odd-multiple segment (e.g., 5 x 128 MiB).
        assert!(validate_slab_spans(dev0, slab, &[(dev0, slab, true)]).is_ok());
        assert!(
            validate_slab_spans(
                dev0,
                5 * slab,
                &[
                    (dev0, slab, true),
                    (dev0, slab, true),
                    (dev0, slab, true),
                    (dev0, slab, true),
                    (dev0, slab, true),
                ],
            )
            .is_ok()
        );

        // Empty list, wrong total length, wrong device, and released handle are all rejected.
        assert!(validate_slab_spans(dev0, slab, &[]).is_err());
        assert!(validate_slab_spans(dev0, 2 * slab, &[(dev0, slab, true)]).is_err());
        assert!(validate_slab_spans(dev0, slab, &[(dev1, slab, true)]).is_err());
        assert!(validate_slab_spans(dev0, slab, &[(dev0, slab, false)]).is_err());
    }

    fn make_synthetic_dual_table(device: DeviceId, mapped_indices: &[usize]) -> DualSlotTable<u64> {
        let g = 2usize << 20;
        let kernel_base = 0x7200_0000_0000_u64 + (device.0 as u64) * 0x1000_0000;
        let rw_base = 0x7300_0000_0000_u64 + (device.0 as u64) * 0x1000_0000;
        let (plans, _, _) = compute_dual_layout(
            &[
                (g, SegmentKind::DualReadOnly),
                (g, SegmentKind::DualReadOnly),
                (g, SegmentKind::DualReadOnly),
                (g, SegmentKind::Guard),
                (g, SegmentKind::ReadWrite),
                (g, SegmentKind::ReadWrite),
                (g, SegmentKind::ReadWrite),
            ],
            g,
        )
        .unwrap();
        let mut table = DualSlotTable::new(
            device,
            kernel_base,
            Some(rw_base),
            Arc::from([device]),
            plans,
        )
        .unwrap();
        let mut staged = Vec::new();
        for (order, &idx) in mapped_indices.iter().enumerate() {
            let target = table.validate_map_slot(idx, None).unwrap();
            let kernel_addr = kernel_base + target.kernel_offset as u64;
            let kernel_region = Region::map(
                device,
                kernel_addr,
                target.bytes,
                region_access(target.protection),
            )
            .unwrap();
            let rw_region = target.rw_target.map(|(_, rw_addr)| {
                Region::map(device, rw_addr, target.bytes, RegionAccess::ReadWrite).unwrap()
            });
            // SAFETY: raw handle `0` is a drop no-op in `OwnedAllocationHandle`.
            let backing =
                SegmentBacking::Owned(Arc::new(unsafe { OwnedAllocationHandle::from_raw(0) }));
            staged.push(StagedMap {
                order,
                index: idx,
                kernel_offset: target.kernel_offset,
                kernel_addr,
                rw_target: target.rw_target,
                bytes: target.bytes,
                protection: target.protection,
                kernel_region,
                rw_region,
                backing,
                reservation: None,
                payload: Some(100 + idx as u64),
            });
        }
        table.commit_mapped(DualMappedBatch { staged });
        table
    }

    /// Pure-CPU regression verifying caller payload `P` travels atomically with physical handles
    /// across park (including `front`/`reverse`), failed `map_parked` restoration in exact order,
    /// successful `map_parked` commit, `take_release_parked_indices`, `commit_unmap_release`, and
    /// `drain_for_drop` (retaining parked payloads until `DualSlotTable` drops) with zero
    /// per-slot `in_flight` flags.
    #[test]
    fn dual_slot_table_carries_caller_payload_across_park_remap_rollback_and_release() {
        let scope = crate::context::TestDeviceScope::new();
        let _entered = scope.enter();
        let mut table = make_synthetic_dual_table(DeviceId(0), &[0, 1, 2, 4]);
        let view = table.view.clone();
        assert_eq!(table.segments[0].payload, Some(100));
        assert_eq!(table.segments[1].payload, Some(101));
        assert_eq!(table.segments[2].payload, Some(102));
        assert_eq!(table.segments[4].payload, Some(104));

        // Park `[0, 1, 2]` to front in reverse order: deque becomes `[100, 101, 102]`.
        let park_plan = table.prepare_unmap_park(0, 3).unwrap();
        let park_commit = table.commit_unmap_park(
            DualUnmapOutcome {
                authorized: park_plan.authorized,
                needs_rw: park_plan.needs_rw,
                needs_kernel: park_plan.needs_kernel,
                rw_unmapped: vec![true, true, true],
                kernel_unmapped: vec![true, true, true],
                check_result: park_plan.check_result,
                unmap_result: Ok(()),
            },
            true,
            true,
        );
        park_commit.result.unwrap();
        assert!(park_commit.detached_payloads.is_empty());
        assert!(!view.is_mapped(0) && !view.is_mapped(1) && !view.is_mapped(2));
        let parked_ids: Vec<Option<u64>> = table.parked.iter().map(|p| p.payload).collect();
        assert_eq!(parked_ids, vec![Some(100), Some(101), Some(102)]);

        // Failed `map_parked([2, 0])` restores exact pre-call order and payloads `[100, 101, 102]`.
        let map_plan = table.prepare_map_parked(5, &[2, 0]).unwrap();
        assert_eq!(
            table.parked.iter().map(|p| p.payload).collect::<Vec<_>>(),
            vec![Some(101)]
        );
        assert!(
            table
                .commit_map_parked(DualMapParkedOutcome {
                    kind: DualMapParkedOutcomeKind::Failed {
                        restored: map_plan.selected,
                        error: Error::invalid("simulated cuMemMap failure"),
                    },
                })
                .is_err()
        );
        assert_eq!(
            table.parked.iter().map(|p| p.payload).collect::<Vec<_>>(),
            vec![Some(100), Some(101), Some(102)]
        );

        // Successful `map_parked([2, 0])` installs payloads `[102, 100]` onto slots `[5, 6]`.
        let map_plan = table.prepare_map_parked(5, &[2, 0]).unwrap();
        let mut staged = Vec::new();
        for (order, ((_, parked), slot)) in map_plan
            .selected
            .into_iter()
            .zip(map_plan.reservation.slots.iter())
            .enumerate()
        {
            let kernel_addr = table.kernel_address + slot.kernel_offset as u64;
            let kernel_region = Region::map(
                table.device,
                kernel_addr,
                slot.bytes,
                region_access(slot.protection),
            )
            .unwrap();
            staged.push(StagedMap {
                order,
                index: slot.index,
                kernel_offset: slot.kernel_offset,
                kernel_addr,
                rw_target: slot.rw_target,
                bytes: parked.bytes,
                protection: slot.protection,
                kernel_region,
                rw_region: None,
                backing: parked.backing,
                reservation: parked.reservation,
                payload: parked.payload,
            });
        }
        table
            .commit_map_parked(DualMapParkedOutcome {
                kind: DualMapParkedOutcomeKind::Mapped(DualMappedBatch { staged }),
            })
            .unwrap();
        assert_eq!(table.segments[5].payload, Some(102));
        assert_eq!(table.segments[6].payload, Some(100));
        assert_eq!(
            table.parked.iter().map(|p| p.payload).collect::<Vec<_>>(),
            vec![Some(101)]
        );

        // `take_release_parked` returns the detached parked payload `101`.
        let (n, _batch, released_parked) = table.take_release_parked(1, false);
        assert_eq!(n, 1);
        assert_eq!(released_parked, vec![101]);

        // `commit_unmap_release` on `[4, 5]` returns detached payloads `[104, 102]`.
        let rel = table.prepare_unmap_release(&[4, 5]).unwrap();
        let (rel_batch, rel_payloads) = table.commit_unmap_release(DualUnmapOutcome {
            authorized: rel.authorized,
            needs_rw: rel.needs_rw,
            needs_kernel: rel.needs_kernel,
            rw_unmapped: vec![false, false],
            kernel_unmapped: vec![true, true],
            check_result: rel.check_result,
            unmap_result: Ok(()),
        });
        assert!(rel_batch.unmap_result.is_ok());
        assert_eq!(rel_payloads, vec![104, 102]);

        // Remaining slot `6` (payload `100`) is drained into `drop_plan.payloads` for deferred
        // post-unmap teardown (never left on `table` to drop synchronously before `cuda-reclaim`).
        let drop_plan = table.drain_for_drop();
        assert_eq!(drop_plan.backings.len(), 1);
        assert_eq!(drop_plan.payloads, vec![100]);
        assert_eq!(table.segments[6].payload, None);
    }

    /// Regression for Defect 3: a half-unmapped `DualReadOnly` slot (`rw` unmapped + `kernel`
    /// failed, or `kernel` unmapped + `rw` failed) must reject park/move, retain its caller
    /// payload while half-unmapped, emit ONLY the remaining mapped alias on retry
    /// `prepare_unmap_release` (zero duplicate `cuMemUnmap`) and detach its backing + payload
    /// cleanly on retry, and emit ONLY the remaining mapped alias in `drain_for_drop` (zero
    /// duplicate `cuMemUnmap` on `DualMapping::drop`).
    #[test]
    fn half_unmapped_dual_slot_recovers_on_retry_and_drops_without_duplicate_unmap() {
        let scope = crate::context::TestDeviceScope::new();
        let _entered = scope.enter();
        let mut table = make_synthetic_dual_table(DeviceId(0), &[0, 1, 2]);
        let view = table.view.clone();

        // Case A: slot 0 has `rw` unmapped and `kernel` failed; slot 1 has `kernel` unmapped and
        // `rw` failed; slot 2 has `rw` unmapped and `kernel` failed (left for Drop check).
        let plan = table.prepare_unmap_release(&[0, 1, 2]).unwrap();
        assert_eq!(plan.rw_spans.len(), 3);
        assert_eq!(plan.kernel_spans.len(), 3);
        let half = DualUnmapOutcome {
            authorized: plan.authorized,
            needs_rw: plan.needs_rw,
            needs_kernel: plan.needs_kernel,
            rw_unmapped: vec![true, false, true],
            kernel_unmapped: vec![false, true, false],
            check_result: plan.check_result,
            unmap_result: Err(Error::invalid("simulated half-unmap failure")),
        };
        let (batch, detached_payloads) = table.commit_unmap_release(half);
        assert!(batch.unmap_result.is_err());
        assert!(detached_payloads.is_empty());

        // All three half-unmapped slots stay hidden in `DualView`, retain `backing` and `payload`,
        // track exact per-alias flags, and reject park/move.
        assert!(!view.is_mapped(0) && !view.is_mapped(1) && !view.is_mapped(2));
        assert!(table.segments[0].backing.is_some());
        assert_eq!(table.segments[0].payload, Some(100));
        assert_eq!(table.segments[1].payload, Some(101));
        assert_eq!(table.segments[2].payload, Some(102));
        assert!(table.segments[0].kernel_mapped && !table.segments[0].rw_mapped);
        assert!(!table.segments[1].kernel_mapped && table.segments[1].rw_mapped);
        assert!(table.segments[2].kernel_mapped && !table.segments[2].rw_mapped);
        assert!(table.prepare_unmap_park(0, 1).is_err());
        assert!(table.prepare_move_range(0, 4, 1).is_err());
        assert!(table.prepare_unmap_park(1, 1).is_err());

        // Retry `prepare_unmap_release(&[0, 1])` must emit ONLY `kernel` for slot 0 and ONLY `rw`
        // for slot 1 (zero duplicate unmap on already-unmapped aliases).
        let retry = table.prepare_unmap_release(&[0, 1]).unwrap();
        assert_eq!(retry.authorized, vec![0, 1]);
        assert_eq!(retry.needs_kernel, vec![true, false]);
        assert_eq!(retry.needs_rw, vec![false, true]);
        assert_eq!(retry.kernel_spans.len(), 1);
        assert_eq!(retry.kernel_spans[0].2, 0);
        assert_eq!(retry.rw_spans.len(), 1);
        assert_eq!(retry.rw_spans[0].2, 1);

        let retry_ok = DualUnmapOutcome {
            authorized: retry.authorized,
            needs_rw: retry.needs_rw,
            needs_kernel: retry.needs_kernel,
            rw_unmapped: vec![false, true],
            kernel_unmapped: vec![true, false],
            check_result: retry.check_result,
            unmap_result: Ok(()),
        };
        let (retry_batch, retry_payloads) = table.commit_unmap_release(retry_ok);
        assert!(retry_batch.unmap_result.is_ok());
        assert_eq!(retry_payloads, vec![100, 101]);
        assert_eq!(retry_batch.items.len(), 2);
        assert!(table.segments[0].backing.is_none() && table.segments[1].backing.is_none());

        // `drain_for_drop` on remaining half-unmapped slot 2 (`rw_mapped = false`,
        // `kernel_mapped = true`) must emit 0 `rw_unmaps` and exactly 1 `kernel_unmap` (slot 2).
        let expected_kernel_addr = table.kernel_address + table.segments[2].kernel_offset as u64;
        let expected_bytes = table.segments[2].mapped;
        let drop_plan = table.drain_for_drop();
        assert!(
            drop_plan.rw_unmaps.is_empty(),
            "already-unmapped rw alias must not be unmapped again on Drop"
        );
        assert_eq!(
            drop_plan.kernel_unmaps,
            vec![(expected_kernel_addr, expected_bytes)]
        );
        assert_eq!(drop_plan.backings.len(), 1);
        assert!(drop_plan.quarantined.is_empty());
        assert!(!drop_plan.rw_leaked && !drop_plan.kernel_leaked);
    }

    /// Regression for partial-unmap divergence reporting: `commit_unmap_park` returns a plain
    /// intact error when zero aliases unmapped, and returns `Error::PartialUnmap` with exact
    /// `detached_indices`, `detached_payloads`, `intact_indices`, and `partial_indices` whenever
    /// any alias unmapped.
    #[test]
    fn commit_unmap_park_reports_exact_detached_partial_and_intact_slots_and_payloads() {
        let scope = crate::context::TestDeviceScope::new();
        let _entered = scope.enter();
        let mut table = make_synthetic_dual_table(DeviceId(0), &[0, 1, 2]);
        let view = table.view.clone();

        // Full refusal: all 3 slots stay intact, 0 detached, 0 partial, NOT `PartialUnmap`.
        let plan_full = table.prepare_unmap_park(0, 3).unwrap();
        let full_refused = table.commit_unmap_park(
            DualUnmapOutcome {
                authorized: plan_full.authorized,
                needs_rw: plan_full.needs_rw,
                needs_kernel: plan_full.needs_kernel,
                rw_unmapped: vec![false, false, false],
                kernel_unmapped: vec![false, false, false],
                check_result: plan_full.check_result,
                unmap_result: Err(Error::invalid("full unmap refusal")),
            },
            false,
            false,
        );
        assert!(!full_refused.has_unmapped_loss());
        assert!(!full_refused.result.as_ref().unwrap_err().is_partial_unmap());
        assert!(full_refused.detached_indices.is_empty());
        assert!(full_refused.detached_payloads.is_empty());
        assert!(full_refused.partial_indices.is_empty());
        assert!(full_refused.orphaned.items.is_empty());
        assert_eq!(full_refused.intact_indices, vec![0, 1, 2]);
        assert!(view.is_mapped(0) && view.is_mapped(1) && view.is_mapped(2));

        // Partial failure: slot 0 fully unmapped (detached + orphaned + payload 100), slot 1
        // untouched (intact, payload 101 stays), slot 2 half-unmapped (`partial_indices = [2]`,
        // payload 102 stays coupled) -> `Error::PartialUnmap`.
        let plan_part = table.prepare_unmap_park(0, 3).unwrap();
        let partial = table.commit_unmap_park(
            DualUnmapOutcome {
                authorized: plan_part.authorized,
                needs_rw: plan_part.needs_rw,
                needs_kernel: plan_part.needs_kernel,
                rw_unmapped: vec![true, false, true],
                kernel_unmapped: vec![true, false, false],
                check_result: plan_part.check_result,
                unmap_result: Err(Error::invalid("partial unmap failure")),
            },
            false,
            false,
        );
        assert!(partial.has_unmapped_loss());
        assert!(partial.result.as_ref().unwrap_err().is_partial_unmap());
        assert_eq!(partial.detached_indices, vec![0]);
        assert_eq!(partial.detached_payloads, vec![100]);
        assert_eq!(partial.orphaned.items.len(), 1);
        assert_eq!(partial.intact_indices, vec![1]);
        assert_eq!(partial.partial_indices, vec![2]);
        assert!(table.parked.is_empty());
        assert!(!view.is_mapped(0) && view.is_mapped(1) && !view.is_mapped(2));
        assert!(table.segments[0].backing.is_none() && table.segments[0].payload.is_none());
        assert!(table.segments[1].is_fully_mapped() && table.segments[1].payload == Some(101));
        assert!(
            table.segments[2].backing.is_some()
                && !table.segments[2].is_fully_mapped()
                && table.segments[2].payload == Some(102)
        );

        let _ = table.drain_for_drop();
    }

    /// Regression for move-range payload tracking & partial-unmap divergence: `commit_move_range`
    /// distinguishes intact rollbacks (`RestoreIntact`, clean `RolledBack`) from diverged partial
    /// unmaps (`UnmapFailed`, failed `RolledBack` -> `Error::PartialUnmap`) while carrying caller
    /// payloads accurately on every branch.
    #[test]
    fn commit_move_range_tracks_payloads_and_flags_partial_unmap_divergence() {
        let scope = crate::context::TestDeviceScope::new();
        let _entered = scope.enter();
        let mut table = make_synthetic_dual_table(DeviceId(0), &[0, 1, 2]);
        let view = table.view.clone();

        // 1. RestoreIntact: all 3 sources and payloads intact, NOT `PartialUnmap`.
        let plan = table.prepare_move_range(0, 4, 3).unwrap();
        let restore = table.commit_move_range(DualMoveOutcome {
            kind: DualMoveOutcomeKind::RestoreIntact {
                sources: plan.sources,
                error: Error::invalid("context enter failed"),
            },
        });
        assert!(!restore.has_unmapped_loss());
        assert!(!restore.result.as_ref().unwrap_err().is_partial_unmap());
        assert!(restore.detached_indices.is_empty());
        assert_eq!(restore.intact_indices, vec![0, 1, 2]);
        assert_eq!(table.segments[0].payload, Some(100));
        assert_eq!(table.segments[1].payload, Some(101));
        assert_eq!(table.segments[2].payload, Some(102));
        assert!(view.is_mapped(0) && view.is_mapped(1) && view.is_mapped(2));

        // 2. RolledBack (successful remap): all 3 sources & payloads restored, NOT `PartialUnmap`.
        let plan = table.prepare_move_range(0, 4, 3).unwrap();
        let src_indices: Vec<usize> = plan.sources.iter().map(|s| s.target.index).collect();
        let mut remapped = Vec::new();
        for (order, src) in plan.sources.into_iter().enumerate() {
            let kernel_addr = table.kernel_address + src.target.kernel_offset as u64;
            remapped.push(StagedMap {
                order,
                index: src.target.index,
                kernel_offset: src.target.kernel_offset,
                kernel_addr,
                rw_target: src.target.rw_target,
                bytes: src.target.bytes,
                protection: src.target.protection,
                kernel_region: src.kernel_region.unwrap(),
                rw_region: src.rw_region,
                backing: src.backing,
                reservation: src.reservation,
                payload: src.payload,
            });
        }
        let rb_ok = table.commit_move_range(DualMoveOutcome {
            kind: DualMoveOutcomeKind::RolledBack {
                src_indices,
                remapped_src: remapped,
                orphaned: ReleasedSegments::empty(),
                detached_payloads: Vec::new(),
                error: Error::invalid("dst map failed, rollback succeeded"),
            },
        });
        assert!(!rb_ok.has_unmapped_loss());
        assert!(!rb_ok.result.as_ref().unwrap_err().is_partial_unmap());
        assert!(rb_ok.detached_indices.is_empty());
        assert_eq!(rb_ok.intact_indices, vec![0, 1, 2]);
        assert_eq!(table.segments[0].payload, Some(100));
        assert_eq!(table.segments[1].payload, Some(101));
        assert_eq!(table.segments[2].payload, Some(102));
        assert!(view.is_mapped(0) && view.is_mapped(1) && view.is_mapped(2));

        // 3. UnmapFailed: slot 0 detached (payload 100 returned), slot 1 intact (payload 101),
        // slot 2 half-unmapped (`partial_indices = [2]`, payload 102 coupled) -> `PartialUnmap`.
        let plan = table.prepare_move_range(0, 4, 3).unwrap();
        let mut iter = plan.sources.into_iter();
        let mut s0 = iter.next().unwrap();
        let s1 = iter.next().unwrap();
        let mut s2 = iter.next().unwrap();
        s0.rw_region.take().unwrap().retire_and_unmap().unwrap();
        s0.kernel_region.take().unwrap().retire_and_unmap().unwrap();
        s2.rw_region.take().unwrap().retire_and_unmap().unwrap();
        let unmap_fail = table.commit_move_range(DualMoveOutcome {
            kind: DualMoveOutcomeKind::UnmapFailed {
                cleared_src: vec![s0.target.index],
                orphaned: ReleasedSegments {
                    unmap_result: Ok(()),
                    items: vec![ReleasedItem::Dual {
                        backing: s0.backing,
                        reservation: s0.reservation,
                    }],
                    deferred_payloads: Vec::new(),
                },
                detached_payloads: s0.payload.into_iter().collect(),
                surviving: vec![(s1, true, true), (s2, true, false)],
                error: Error::invalid("partial unmap during move"),
            },
        });
        assert!(unmap_fail.has_unmapped_loss());
        assert!(unmap_fail.result.as_ref().unwrap_err().is_partial_unmap());
        assert_eq!(unmap_fail.detached_indices, vec![0]);
        assert_eq!(unmap_fail.detached_payloads, vec![100]);
        assert_eq!(unmap_fail.intact_indices, vec![1]);
        assert_eq!(unmap_fail.partial_indices, vec![2]);
        assert!(!view.is_mapped(0) && view.is_mapped(1) && !view.is_mapped(2));
        assert!(table.segments[0].backing.is_none() && table.segments[0].payload.is_none());
        assert!(table.segments[1].is_fully_mapped() && table.segments[1].payload == Some(101));
        assert!(table.segments[2].kernel_mapped && !table.segments[2].rw_mapped);
        assert_eq!(table.segments[2].payload, Some(102));

        // 4. RolledBack (failed remap): slot 1 becomes detached with `Error::PartialUnmap` and
        // returns payload 101 in `detached_payloads`.
        let plan = table.prepare_move_range(1, 5, 1).unwrap();
        let src_indices: Vec<usize> = plan.sources.iter().map(|s| s.target.index).collect();
        let mut items = Vec::new();
        let mut payloads = Vec::new();
        for mut src in plan.sources {
            src.rw_region.take().unwrap().retire_and_unmap().unwrap();
            src.kernel_region
                .take()
                .unwrap()
                .retire_and_unmap()
                .unwrap();
            if let Some(p) = src.payload {
                payloads.push(p);
            }
            items.push(ReleasedItem::Dual {
                backing: src.backing,
                reservation: src.reservation,
            });
        }
        let rb_fail = table.commit_move_range(DualMoveOutcome {
            kind: DualMoveOutcomeKind::RolledBack {
                src_indices,
                remapped_src: Vec::new(),
                orphaned: ReleasedSegments {
                    unmap_result: Ok(()),
                    items,
                    deferred_payloads: Vec::new(),
                },
                detached_payloads: payloads,
                error: Error::invalid("dst map and rollback remap both failed"),
            },
        });
        assert!(rb_fail.has_unmapped_loss());
        assert!(rb_fail.result.as_ref().unwrap_err().is_partial_unmap());
        assert_eq!(rb_fail.detached_indices, vec![1]);
        assert_eq!(rb_fail.detached_payloads, vec![101]);
        assert!(rb_fail.intact_indices.is_empty());
        assert!(!view.is_mapped(1) && table.segments[1].backing.is_none());

        let _ = table.drain_for_drop();
    }

    #[test]
    fn execute_unmap_spans_runs_per_segment_without_coalescing_and_tracks_partial_errors() {
        crate::background::run(crate::Admission::Immediate, |background| {
            use std::sync::{Arc, Barrier};

            // Contiguous `rw` and `kernel` spans passed out of order plus zero-byte spans must never
            // be coalesced into monolithic multi-segment `cuMemUnmap` calls: each physical segment
            // executes individually in ascending address order under its own `driver_gate` guard.
            let rw_spans = vec![
                (0x3000, 0x1000, 2),
                (0x1000, 0x1000, 0),
                (0x4000, 0, 3),
                (0x2000, 0x1000, 1),
            ];
            let kernel_spans = vec![
                (0x1_3000, 0x1000, 3),
                (0x1_1000, 0x1000, 1),
                (0x1_2000, 0x1000, 2),
                (0x1_0000, 0x1000, 0),
            ];
            let mut observed = Vec::new();
            let (result, rw_unmapped, kernel_unmapped) = execute_unmap_spans_with(
                background,
                4,
                rw_spans,
                kernel_spans,
                |_gate, addr, bytes| {
                    observed.push((addr, bytes));
                    if addr == 0x1_2000 {
                        Err(Error::invalid("injected segment unmap error"))
                    } else {
                        Ok(())
                    }
                },
            );

            assert!(result.is_err());
            assert_eq!(
                observed,
                vec![
                    (0x1000, 0x1000),
                    (0x2000, 0x1000),
                    (0x3000, 0x1000),
                    (0x1_0000, 0x1000),
                    (0x1_1000, 0x1000),
                    (0x1_2000, 0x1000),
                    (0x1_3000, 0x1000),
                ]
            );
            assert_eq!(rw_unmapped, vec![true, true, true, false]);
            assert_eq!(kernel_unmapped, vec![true, true, false, true]);

            // Verify a per-segment unmap holds `driver_gate` Side B while executing (blocking
            // concurrent Side-A `collective_submit` until the segment exits) and releases it on exit.
            // Complete every barrier handshake and thread join BEFORE asserting so a failure can never
            // leave a helper thread holding `driver_gate`.
            use std::sync::atomic::{AtomicBool, Ordering};
            use std::sync::{Condvar, Mutex};

            let enter_seg = Arc::new(Barrier::new(2));
            let leave_seg = Arc::new(Barrier::new(2));
            let enter_bg = Arc::clone(&enter_seg);
            let leave_bg = Arc::clone(&leave_seg);
            let unmapper = crate::background::spawn_immediate(move |background| {
                execute_unmap_spans_with(
                    background,
                    1,
                    vec![(0x1000, 0x1000, 0)],
                    Vec::new(),
                    |_gate, _addr, _bytes| {
                        enter_bg.wait();
                        leave_bg.wait();
                        Ok(())
                    },
                )
            });

            enter_seg.wait();
            let started = Arc::new((Mutex::new(false), Condvar::new()));
            let side_a_entered = Arc::new(AtomicBool::new(false));
            let s_bg = Arc::clone(&started);
            let a_bg = Arc::clone(&side_a_entered);
            let side_a = std::thread::spawn(move || {
                {
                    let mut ready = s_bg.0.lock().unwrap();
                    *ready = true;
                    s_bg.1.notify_all();
                }
                let _hold = crate::driver_gate::GroupHold::enter(
                    crate::driver_gate::GroupMode::GraphSubmit,
                );
                a_bg.store(true, Ordering::Release);
            });
            {
                let mut ready = started.0.lock().unwrap();
                while !*ready {
                    ready = started.1.wait(ready).unwrap();
                }
            }
            let entered_while_unmapping = side_a_entered.load(Ordering::Acquire);
            leave_seg.wait();
            let (res, rw, kern) = unmapper
                .join()
                .expect("per-segment unmap thread must not panic");
            side_a
                .join()
                .expect("Side-A collective_submit thread must not panic");
            assert!(res.is_ok());
            assert_eq!(rw, vec![true]);
            assert_eq!(kern, vec![false]);
            assert!(!entered_while_unmapping);
            assert!(side_a_entered.load(Ordering::Acquire));

            // Concurrent 32-round stress: contiguous multi-segment unmaps and foreground Side-A
            // `collective_submit` interleave cleanly with zero deadlock.
            let start = Arc::new(Barrier::new(2));
            let start_bg = Arc::clone(&start);
            let stress_bg = crate::background::spawn_immediate(move |background| {
                start_bg.wait();
                for _ in 0..32 {
                    let spans: Vec<(u64, usize, usize)> = (0..8)
                        .map(|i| (0x10_0000 + (i as u64) * 0x1000, 0x1000, i))
                        .collect();
                    let (res, _, kern) = execute_unmap_spans_with(
                        background,
                        8,
                        Vec::new(),
                        spans,
                        |_, _, _| Ok(()),
                    );
                    assert!(res.is_ok());
                    assert!(kern.iter().all(|&done| done));
                }
            });
            start.wait();
            for _ in 0..32 {
                let _hold = crate::driver_gate::GroupHold::enter(
                    crate::driver_gate::GroupMode::GraphSubmit,
                );
            }
            stress_bg
                .join()
                .expect("concurrent VMM unmap stress must succeed");
        })
    }

    /// Regression for `#2211` P0-1:
    /// 1. On normal drop, caller payloads (`SlabLease` / `PrivateReservation`) stay alive across
    ///    `defer_backing` (preserving pooled handle refcount `>= 2` so `cuMemRelease` is not
    ///    adopted) and are deferred into `kernel_range` so single-threaded FIFO `cuda-reclaim`
    ///    drops them strictly AFTER both `rw_range` and `kernel_range` finish unmapping.
    /// 2. When either `rw_range` or `kernel_range` is disarmed after a `AddressSpace` refusal on
    ///    any segment, ALL remaining non-refused backings and caller payloads (mapped and parked)
    ///    are quarantined so zero still-mapped physical slabs ever return to `SlabPool`.
    #[test]
    fn dual_drop_defers_payloads_after_async_unmap_and_quarantines_on_leaked_range() {
        crate::background::run(crate::Admission::Immediate, |background| {
            use std::any::Any;
            use std::sync::Mutex;
            use std::sync::atomic::{AtomicUsize, Ordering};

            struct DropProbe {
                label: &'static str,
                events: Arc<Mutex<Vec<&'static str>>>,
                drops: Arc<AtomicUsize>,
                /// Simulates a `SlabLease` holding a second `Arc` reference alongside
                /// `SegmentBacking::Owned` while `defer_backing` runs.
                _shared_handle: Option<Arc<OwnedAllocationHandle>>,
            }

            impl Drop for DropProbe {
                fn drop(&mut self) {
                    self.drops.fetch_add(1, Ordering::AcqRel);
                    self.events.lock().unwrap().push(self.label);
                }
            }

            struct MockRangeTarget {
                label: &'static str,
                events: Arc<Mutex<Vec<&'static str>>>,
                unmaps: Vec<(u64, usize)>,
                adopted_raw_handles: Vec<u64>,
                observed_backing_refcounts: Vec<usize>,
                deferred_backings: usize,
                payloads: Vec<Box<dyn Any + Send>>,
                disarmed: bool,
            }

            impl MockRangeTarget {
                fn new(label: &'static str, events: Arc<Mutex<Vec<&'static str>>>) -> Self {
                    Self {
                        label,
                        events,
                        unmaps: Vec::new(),
                        adopted_raw_handles: Vec::new(),
                        observed_backing_refcounts: Vec::new(),
                        deferred_backings: 0,
                        payloads: Vec::new(),
                        disarmed: false,
                    }
                }
            }

            impl RangeDropTarget for MockRangeTarget {
                fn defer_unmap(&mut self, addr: u64, len: usize) {
                    self.unmaps.push((addr, len));
                }

                fn defer_backing(
                    &mut self,
                    backing: SegmentBacking,
                    _reservation: Option<crate::private::PrivateReservation>,
                ) {
                    self.deferred_backings += 1;
                    if let SegmentBacking::Owned(handle) = backing {
                        self.observed_backing_refcounts
                            .push(Arc::strong_count(&handle));
                        if let Some(unique) = Arc::into_inner(handle) {
                            // Disarm sentinel raw handle so no real `cuMemRelease` runs on CPU.
                            self.adopted_raw_handles.push(unique.into_raw());
                        }
                    }
                }

                fn defer_payload<T: Send + 'static>(&mut self, payload: T) {
                    self.payloads.push(Box::new(payload));
                }

                fn disarm(&mut self) {
                    self.disarmed = true;
                    self.unmaps.clear();
                    let payloads = std::mem::take(&mut self.payloads);
                    if !payloads.is_empty() {
                        reclaim::quarantine(payloads);
                    }
                }
            }

            impl Drop for MockRangeTarget {
                fn drop(&mut self) {
                    if self.disarmed {
                        return;
                    }
                    let label = self.label;
                    let events = Arc::clone(&self.events);
                    let had_unmaps = !self.unmaps.is_empty();
                    let payloads = std::mem::take(&mut self.payloads);
                    reclaim::defer(move |_background| {
                        if had_unmaps {
                            events.lock().unwrap().push(label);
                        }
                        drop(payloads);
                        Ok(())
                    });
                }
            }

            let make_probe_table = |device: DeviceId,
                                    kernel_base: u64,
                                    rw_base: u64,
                                    events: &Arc<Mutex<Vec<&'static str>>>,
                                    drops: &Arc<AtomicUsize>| {
                let g = 2usize << 20;
                let (plans, _, _) = compute_dual_layout(
                    &[
                        (g, SegmentKind::DualReadOnly),
                        (g, SegmentKind::DualReadOnly),
                    ],
                    g,
                )
                .unwrap();
                let mut table = DualSlotTable::<DropProbe>::new(
                    device,
                    kernel_base,
                    Some(rw_base),
                    Arc::from([device]),
                    plans,
                )
                .unwrap();
                let mut shared_handles = Vec::new();
                for i in 0..2 {
                    // SAFETY: sentinel raw handle is disarmed before drop (`into_raw`) or quarantined.
                    let shared =
                        Arc::new(unsafe { OwnedAllocationHandle::from_raw(0x7000 + i as u64) });
                    shared_handles.push(Arc::clone(&shared));
                    let seg = &mut table.segments[i];
                    let k_addr = kernel_base + seg.kernel_offset as u64;
                    let r_addr = rw_base + seg.rw_offset.unwrap() as u64;
                    seg.kernel_mapped = true;
                    seg.rw_mapped = true;
                    seg.backing = Some(SegmentBacking::Owned(Arc::clone(&shared)));
                    seg.kernel_region =
                        Some(Region::map(device, k_addr, g, RegionAccess::ReadOnly).unwrap());
                    seg.rw_region =
                        Some(Region::map(device, r_addr, g, RegionAccess::ReadWrite).unwrap());
                    seg.payload = Some(DropProbe {
                        label: "payload_drop",
                        events: Arc::clone(events),
                        drops: Arc::clone(drops),
                        _shared_handle: Some(shared),
                    });
                }
                // Add one parked segment carrying a payload as well.
                // SAFETY: sentinel raw handle is disarmed via `into_raw` or quarantined before drop.
                let parked_shared = Arc::new(unsafe { OwnedAllocationHandle::from_raw(0x7009) });
                shared_handles.push(Arc::clone(&parked_shared));
                table.parked.push_back(ParkedSegment {
                    bytes: g,
                    backing: SegmentBacking::Owned(Arc::clone(&parked_shared)),
                    reservation: None,
                    payload: Some(DropProbe {
                        label: "payload_drop",
                        events: Arc::clone(events),
                        drops: Arc::clone(drops),
                        _shared_handle: Some(parked_shared),
                    }),
                });
                (table, shared_handles)
            };

            let test_scope = crate::context::TestDeviceScope::new();
            let _entered = test_scope.enter();

            // Case 1 (Mechanism A): normal drop keeps every `DropProbe` alive across `defer_backing`
            // (refcount == 3: `backing` + `DropProbe` + `external_refs`, proving `plan.payloads` did
            // not drop before `defer_backing`) and drops payloads on single-threaded FIFO
            // `cuda-reclaim` strictly after `rw_unmap` and `kernel_unmap`.
            let events = Arc::new(Mutex::new(Vec::new()));
            let drops = Arc::new(AtomicUsize::new(0));
            let (mut table, external_refs) =
                make_probe_table(DeviceId(0), 0x10_0000_0000, 0x20_0000_0000, &events, &drops);
            let mut mock_rw = MockRangeTarget::new("rw_unmap", Arc::clone(&events));
            let mut mock_kernel = MockRangeTarget::new("kernel_unmap", Arc::clone(&events));
            let plan = table.drain_for_drop();
            assert_eq!(plan.payloads.len(), 3);
            dispatch_dual_drop_plan(plan, Some(&mut mock_rw), &mut mock_kernel);
            assert!(
                mock_kernel.adopted_raw_handles.is_empty(),
                "pooled handles must not be adopted for cuMemRelease while payloads are alive"
            );
            assert_eq!(
                mock_kernel.observed_backing_refcounts,
                vec![3, 3, 3],
                "plan.payloads must remain alive throughout defer_backing"
            );
            assert_eq!(mock_kernel.deferred_backings, 3);
            assert_eq!(mock_kernel.payloads.len(), 1);
            assert_eq!(
                drops.load(Ordering::Acquire),
                0,
                "DualMapping::drop must NOT drop caller payloads synchronously before async unmap"
            );
            // Drop `mock_rw` first, then `mock_kernel` (exact field drop order of `DualMapping<P>`).
            drop(mock_rw);
            drop(mock_kernel);
            reclaim::flush(background).expect("reclaimer flush succeeds");
            assert_eq!(drops.load(Ordering::Acquire), 3);
            assert_eq!(
                *events.lock().unwrap(),
                vec![
                    "rw_unmap",
                    "kernel_unmap",
                    "payload_drop",
                    "payload_drop",
                    "payload_drop",
                ]
            );
            for handle in external_refs {
                let _ = Arc::into_inner(handle).unwrap().into_raw();
            }

            // Case 2 (Mechanism B — rw_range leaked): making segment 0's `rw_region` fail
            // `retire_and_unmap` triggers `rw_range.disarm()` -> ALL 3 payloads (including authorized
            // segment 1 and parked segment) MUST be quarantined (0 drops even after `reclaim::flush()`).
            let events_rw = Arc::new(Mutex::new(Vec::new()));
            let drops_rw = Arc::new(AtomicUsize::new(0));
            let (mut table_rw, ext_rw) = make_probe_table(
                DeviceId(1),
                0x30_0000_0000,
                0x40_0000_0000,
                &events_rw,
                &drops_rw,
            );
            table_rw.segments[0]
                .rw_region
                .take()
                .unwrap()
                .retire_and_unmap()
                .unwrap();
            table_rw.segments[0].rw_region = Some(Region::unknown_for_test(DeviceId(1)));
            let mut mock_rw = MockRangeTarget::new("rw_unmap", Arc::clone(&events_rw));
            let mut mock_kernel = MockRangeTarget::new("kernel_unmap", Arc::clone(&events_rw));
            let plan_rw = table_rw.drain_for_drop();
            assert!(plan_rw.rw_leaked && !plan_rw.kernel_leaked);
            dispatch_dual_drop_plan(plan_rw, Some(&mut mock_rw), &mut mock_kernel);
            assert!(mock_rw.disarmed);
            assert!(!mock_kernel.disarmed);
            assert_eq!(mock_kernel.deferred_backings, 0);
            assert!(mock_kernel.payloads.is_empty());
            drop(mock_rw);
            drop(mock_kernel);
            reclaim::flush(background).expect("reclaimer flush succeeds");
            assert_eq!(
                drops_rw.load(Ordering::Acquire),
                0,
                "leaked rw_range must quarantine ALL segment & parked payloads to prevent SlabPool aliasing"
            );
            // External refs stay quarantined alongside the leaked backings (never calling CUDA).
            reclaim::quarantine(ext_rw);

            // Case 3 (Mechanism B — kernel_range leaked): making segment 0's `kernel_region` fail
            // `retire_and_unmap` disarms `kernel_range` and quarantines ALL 3 payloads (0 drops).
            let events_k = Arc::new(Mutex::new(Vec::new()));
            let drops_k = Arc::new(AtomicUsize::new(0));
            let (mut table_k, ext_k) = make_probe_table(
                DeviceId(2),
                0x50_0000_0000,
                0x60_0000_0000,
                &events_k,
                &drops_k,
            );
            table_k.segments[0]
                .kernel_region
                .take()
                .unwrap()
                .retire_and_unmap()
                .unwrap();
            table_k.segments[0].kernel_region = Some(Region::unknown_for_test(DeviceId(2)));
            let mut mock_rw = MockRangeTarget::new("rw_unmap", Arc::clone(&events_k));
            let mut mock_kernel = MockRangeTarget::new("kernel_unmap", Arc::clone(&events_k));
            let plan_k = table_k.drain_for_drop();
            assert!(!plan_k.rw_leaked && plan_k.kernel_leaked);
            dispatch_dual_drop_plan(plan_k, Some(&mut mock_rw), &mut mock_kernel);
            assert!(!mock_rw.disarmed);
            assert!(mock_kernel.disarmed);
            assert_eq!(mock_kernel.deferred_backings, 0);
            assert!(mock_kernel.payloads.is_empty());
            drop(mock_rw);
            drop(mock_kernel);
            reclaim::flush(background).expect("reclaimer flush succeeds");
            assert_eq!(
                drops_k.load(Ordering::Acquire),
                0,
                "leaked kernel_range must quarantine ALL segment & parked payloads"
            );
            reclaim::quarantine(ext_k);
        })
    }

    #[test]
    fn check_fence_device_accepts_matching_device_and_rejects_mismatch() {
        let dev0 = StreamFence::unexposed(DeviceId(0));
        assert!(check_fence_device(DeviceId(0), &dev0).is_ok());
        let err = check_fence_device(DeviceId(1), &dev0)
            .expect_err("wrong-device StreamFence must be refused");
        assert!(matches!(err, Error::InvalidArgument { .. }), "{err:?}");
    }

    #[test]
    fn detached_release_unmap_blocks_only_unmapping_slots_and_clears_or_poisons_on_finish() {
        let scope = crate::context::TestDeviceScope::new();
        let _entered = scope.enter();
        // Slots 0, 1, 2 are mapped DualReadOnly; slot 3 is Guard; slot 4 is unmapped ReadWrite.
        let mut table = make_synthetic_dual_table(DeviceId(0), &[0, 1, 2]);
        let mut detached = table
            .detach_unmap_release(&[1, 2])
            .expect("detach_unmap_release succeeds on releasable slots");
        assert_eq!(detached.indices(), vec![1, 2]);

        // Slots 1 and 2 are immediately unbacked in DualView and marked Unmapping while unrelated
        // unmapped slot 4 remains immediately mappable.
        assert!(table.view.is_mapped(0));
        assert!(!table.view.is_mapped(1));
        assert!(!table.view.is_mapped(2));
        assert!(table.segments[1].backing.is_none());
        assert!(table.segments[2].backing.is_none());
        assert_eq!(table.segments[1].unmap_state, SlotUnmapState::Unmapping);
        assert_eq!(table.segments[2].unmap_state, SlotUnmapState::Unmapping);
        assert!(table.validate_map_slot(4, None).is_ok());
        let err = table
            .validate_map_slot(1, None)
            .err()
            .expect("unmapping slot must reject reuse");
        assert!(err.to_string().contains("still unmapping"), "{err}");

        // Simulate slot 1 unmapping both aliases cleanly while slot 2 fails kernel alias unmap.
        let plan = detached.plan.take().unwrap();
        let slots = std::mem::take(&mut detached.slots);
        let outcome = DualUnmapOutcome {
            authorized: plan.authorized,
            needs_rw: plan.needs_rw,
            needs_kernel: plan.needs_kernel,
            rw_unmapped: vec![true, true],
            kernel_unmapped: vec![true, false],
            check_result: Ok(()),
            unmap_result: Err(Error::invalid("injected kernel cuMemUnmap failure")),
        };
        let executed = DetachedReleaseUnmap::finish_outcome(slots, outcome);
        assert_eq!(executed.clean_indices, vec![1]);
        assert_eq!(executed.poisoned_indices, vec![2]);
        assert_eq!(executed.payloads, vec![101]);
        assert!(
            matches!(
                executed.released.unmap_result,
                Err(Error::PartialUnmap {
                    detached: 1,
                    partial: 1,
                    ..
                })
            ),
            "{:?}",
            executed.released.unmap_result
        );

        table.finish_detached_unmap(&executed.clean_indices, &executed.poisoned_indices);
        assert_eq!(table.segments[1].unmap_state, SlotUnmapState::Idle);
        assert_eq!(table.segments[2].unmap_state, SlotUnmapState::Poisoned);
        assert!(table.validate_map_slot(1, None).is_ok());
        let poisoned_err = table
            .validate_map_slot(2, None)
            .err()
            .expect("poisoned slot must permanently reject reuse");
        assert!(
            poisoned_err.to_string().contains("partially unmapped"),
            "{poisoned_err}"
        );
        // Dropping `table` must leak both ranges because slot 2 is Poisoned.
        let drop_plan = table.drain_for_drop();
        assert!(drop_plan.kernel_leaked && drop_plan.rw_leaked);
        reclaim::quarantine(executed.released);
    }
}
