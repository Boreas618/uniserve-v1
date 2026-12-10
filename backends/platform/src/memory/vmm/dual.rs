//! Dual-aliased VMM reservation (`DualMapping`) with inline guard pages and transactional batch
//! mapping, migration, parking, release, and in-place protection transitions.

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
use super::release::{ReleasedItem, ReleasedSegments, defer_backing};
use crate::driver::{Driver, driver};
use crate::regions::{Region, RegionAccess, region_access};
use crate::{
    DeviceId, DevicePtr, DeviceRange, Error, Lease, PrimaryContext, Quiet, ReadWrite, Result,
    reclaim,
};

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
    /// Supports in-place [`DualMapping::protect_segments`] for `"trial"` mode.
    ReadWrite,
}

/// Physical backing of one mapped segment inside a [`DualMapping`].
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
fn map_contiguous_spans(driver: &Driver, base_addr: u64, spans: &[(u64, usize)]) -> Result<()> {
    let mut mapped_bytes = 0usize;
    for &(raw, len) in spans {
        let addr = base_addr + mapped_bytes as u64;
        let map_res = {
            let _gate = crate::driver_gate::enter_driver_op("cuMemMap");
            driver.check(
                // SAFETY: `[addr, addr + len)` lies inside the reserved unmapped range; `offset == 0`.
                unsafe { driver.mem_map(addr, len, 0, raw, 0) },
                "cuMemMap",
            )
        };
        if let Err(error) = map_res {
            if mapped_bytes > 0 {
                let _gate = crate::driver_gate::enter_driver_op("cuMemUnmap");
                // SAFETY: unwind the fresh prefix mapped above before returning the error.
                let _ = unsafe { driver.mem_unmap(base_addr, mapped_bytes) };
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
    /// `owner` exists (for example, `Arc<Storage>` holding `Mutex<DualMappingState>`).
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

/// One segment's runtime state inside a [`DualMapping`].
struct DualSegment {
    kernel_offset: usize,
    rw_offset: Option<usize>,
    reserved: usize,
    /// Currently mapped bytes (`<= reserved`; reset to `reserved` when unmapped).
    mapped: usize,
    kind: SegmentKind,
    kernel_protection: Protection,
    /// True while a split-phase VMM driver call (`cuMemMap` / `cuMemUnmap` / `cuMemSetAccess`)
    /// is mutating this slot outside the caller's mapping mutex, preventing overlapping mutations
    /// on the same slot while disjoint segments proceed without contention.
    in_flight: bool,
    /// True while this segment's kernel-facing VA alias is mapped in CUDA VMM.
    kernel_mapped: bool,
    /// True while this segment's base-private writable VA alias ([`SegmentKind::DualReadOnly`])
    /// is mapped in CUDA VMM.
    rw_mapped: bool,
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
}

impl DualSegment {
    /// True when this segment holds physical backing and every expected VA alias (`kernel` plus
    /// `rw` for [`SegmentKind::DualReadOnly`]) is currently mapped.
    fn is_fully_mapped(&self) -> bool {
        self.backing.is_some() && self.kernel_mapped && (self.rw_offset.is_none() || self.rw_mapped)
    }
}

/// Unmapped physical segment parked in [`DualMapping`]'s shared free pool for zero-allocation
/// on-demand mapping (`map_parked_indices`) or migration without HBM churn.
struct ParkedSegment {
    bytes: usize,
    backing: SegmentBacking,
    reservation: Option<crate::private::PrivateReservation>,
}

/// Immutable per-slot geometry snapshotted under [`DualMapping`]'s brief prepare lock so VMM map
/// and access-grant driver calls execute outside the mapping mutex.
#[derive(Clone, Copy)]
struct DualSlotTarget {
    index: usize,
    kernel_offset: usize,
    rw_target: Option<(usize, u64)>,
    reserved: usize,
    bytes: usize,
    protection: Protection,
}

/// Reserved unmapped segment slot(s) prepared under a brief [`DualMapping`] lock so slow CUDA VMM
/// allocation, descriptor import, `cuMemMap`, and `cuMemSetAccess` calls execute completely
/// outside the mapping mutex.
///
/// Every reservation must end in either [`DualMapping::commit_mapped`] (on success) or
/// [`DualMapping::abort_mapped`] (on error) to clear per-slot `in_flight` flags.
#[must_use]
pub struct DualMapReservation {
    device: DeviceId,
    kernel_address: u64,
    rw_address: Option<u64>,
    access: Arc<[DeviceId]>,
    slots: Vec<DualSlotTarget>,
}

/// Staged segment mappings produced outside [`DualMapping`]'s mutex, ready for O(k) metadata
/// commit via [`DualMapping::commit_mapped`].
#[must_use]
pub struct DualMappedBatch {
    staged: Vec<StagedMap>,
}

/// Reserved segment indices to release from `in_flight` via [`DualMapping::abort_mapped`] after an
/// out-of-lock mapping step fails.
#[must_use]
pub struct DualMapAbort {
    indices: Vec<usize>,
}

/// Pre-authorized unmap work prepared under a brief [`DualMapping`] lock so per-segment
/// `cuMemUnmap` driver calls execute completely outside the mapping mutex.
#[must_use]
pub struct DualUnmapPlan {
    device: DeviceId,
    authorized: Vec<usize>,
    rw_spans: Vec<(u64, usize, usize)>,
    kernel_spans: Vec<(u64, usize, usize)>,
    needs_rw: Vec<bool>,
    needs_kernel: Vec<bool>,
    check_result: Result<()>,
}

/// Result of executing a [`DualUnmapPlan`] outside [`DualMapping`]'s mutex, consumed by
/// [`DualMapping::commit_unmap_release`] or [`DualMapping::commit_unmap_park`].
#[must_use]
pub struct DualUnmapOutcome {
    authorized: Vec<usize>,
    needs_rw: Vec<bool>,
    needs_kernel: Vec<bool>,
    rw_unmapped: Vec<bool>,
    kernel_unmapped: Vec<bool>,
    check_result: Result<()>,
    unmap_result: Result<()>,
}

/// Structured result of [`DualMapping::commit_unmap_park`], reporting exact per-slot disposition
/// so callers keep per-slot slab leases and buffer registrations in 1:1 lockstep with
/// [`DualMapping`] across both success and partial-unmap failure.
#[must_use]
pub struct DualParkCommit {
    /// `Ok(())` when every segment in `[start, start + count)` unmapped and entered `parked`;
    /// `Err` if any segment failed to unmap.
    pub result: Result<()>,
    /// Partially unmapped physical handles that must be released outside the mapping mutex when
    /// `result` is `Err` (empty on success).
    pub orphaned: ReleasedSegments,
    /// Slot indices whose backing was completely detached during a failed park (`result.is_err()`):
    /// callers must drop matching slab leases (after `orphaned.release()`) and clear matching
    /// buffer bindings. Empty on `Ok(())`.
    pub detached_indices: Vec<usize>,
    /// Slot indices that remained fully mapped after a failed park (`result.is_err()`): callers
    /// must re-register matching buffer bindings. Empty on `Ok(())`.
    pub intact_indices: Vec<usize>,
}

/// Structured result of [`DualMapping::commit_move_range`], reporting exact per-source-slot
/// disposition so callers keep per-slot slab leases and buffer registrations in 1:1 lockstep with
/// [`DualMapping`] across success and every failure/rollback path (`RestoreIntact`, `UnmapFailed`,
/// `RolledBack`).
#[must_use]
pub struct DualMoveCommit {
    /// `Ok(())` when all source segments moved into their destination slots; `Err` otherwise.
    pub result: Result<()>,
    /// Source slot indices whose backing was permanently cleared and dropped outside the lock on
    /// failure: callers must drop matching slab leases outside the lock and clear matching buffer
    /// bindings. Empty on `Ok(())`.
    pub cleared_src: Vec<usize>,
    /// Source slot indices that remain fully mapped on their original slots after failure: callers
    /// must re-register matching buffer bindings. Empty on `Ok(())`.
    pub intact_src: Vec<usize>,
}

/// Detached source segment state carried across an out-of-lock [`DualMovePlan`].
struct DualMoveSource {
    target: DualSlotTarget,
    backing: SegmentBacking,
    reservation: Option<crate::private::PrivateReservation>,
    kernel_region: Option<Region>,
    rw_region: Option<Region>,
}

/// Pre-authorized range-migration plan prepared under a brief [`DualMapping`] lock so per-segment
/// `cuMemUnmap`, `cuMemMap`, `cuMemSetAccess`, and any rollback remap execute completely outside
/// the mapping mutex.
#[must_use]
pub struct DualMovePlan {
    device: DeviceId,
    kernel_address: u64,
    rw_address: Option<u64>,
    access: Arc<[DeviceId]>,
    sources: Vec<DualMoveSource>,
    destinations: Vec<DualSlotTarget>,
}

/// Result of executing a [`DualMovePlan`] outside [`DualMapping`]'s mutex, consumed by
/// [`DualMapping::commit_move_range`].
#[must_use]
pub struct DualMoveOutcome {
    kind: DualMoveOutcomeKind,
}

enum DualMoveOutcomeKind {
    Noop,
    Moved {
        src_indices: Vec<usize>,
        staged_dst: Vec<StagedMap>,
    },
    RestoreIntact {
        sources: Vec<DualMoveSource>,
        dst_indices: Vec<usize>,
        error: Error,
    },
    UnmapFailed {
        cleared_src: Vec<usize>,
        /// `(source, kernel_still_mapped, rw_still_mapped)` for source slots not fully unmapped.
        surviving: Vec<(DualMoveSource, bool, bool)>,
        dst_indices: Vec<usize>,
        error: Error,
    },
    RolledBack {
        src_indices: Vec<usize>,
        dst_indices: Vec<usize>,
        remapped_src: Vec<StagedMap>,
        error: Error,
    },
}

/// Pre-validated parked-segment mapping plan prepared under a brief [`DualMapping`] lock so
/// `cuMemMap` and `cuMemSetAccess` execute completely outside the mapping mutex.
#[must_use]
pub struct DualMapParkedPlan {
    reservation: DualMapReservation,
    selected: Vec<(usize, ParkedSegment)>,
}

/// Result of executing a [`DualMapParkedPlan`] outside [`DualMapping`]'s mutex, consumed by
/// [`DualMapping::commit_map_parked`].
#[must_use]
pub struct DualMapParkedOutcome {
    kind: DualMapParkedOutcomeKind,
}

enum DualMapParkedOutcomeKind {
    Mapped(DualMappedBatch),
    Failed {
        indices: Vec<usize>,
        restored: Vec<(usize, ParkedSegment)>,
        error: Error,
    },
}

/// Input entry to the unified transactional batch mapping core.
struct PendingMap {
    index: usize,
    bytes: usize,
    backing: SegmentBacking,
    reservation: Option<crate::private::PrivateReservation>,
}

/// Validated entry ready for [`DualMapping::map_segments_in_context`] in ascending kernel-offset
/// order, carrying its caller `order` so rollback restores the exact input vector.
struct PlannedMap {
    order: usize,
    entry: PendingMap,
    kernel_offset: usize,
    rw_target: Option<(usize, u64)>,
    protection: Protection,
    spans: Vec<(u64, usize)>,
}

/// Staged entry whose driver mappings and `PermissionMap` regions succeeded, awaiting final
/// per-segment access grants before committing into `DualMapping::segments`.
struct StagedMap {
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
}

/// Pure host-side slot table, lock-free [`DualView`], and parked handle pool owned by
/// [`DualMapping`].
///
/// Separates per-slot metadata (`segments`, `in_flight`, `parked`, `PermissionMap` authorization,
/// and `DualView` publication) from the CUDA `VirtualRange` teardown lifetime so every split-phase
/// `prepare_*` / `commit_*` / `abort_*` transition runs O(k) pure-CPU logic under a brief mutex
/// while slow CUDA VMM driver calls execute outside all locks.
struct DualSlotTable {
    device: DeviceId,
    kernel_address: u64,
    rw_address: Option<u64>,
    /// Devices granted access to `kernel_range` (`device` first).
    access: Arc<[DeviceId]>,
    /// Lock-free geometry and per-segment mapped-byte table kept in exact sync with `segments`.
    view: DualView,
    segments: Vec<DualSegment>,
    /// Unmapped physical handles parked in the shared free pool (zero VA mapping cost; `front`
    /// serves low-ordinal `ImmutableArena` slots and `back` serves high-ordinal `MutableArena`).
    parked: VecDeque<ParkedSegment>,
}

impl DualSlotTable {
    fn new(
        device: DeviceId,
        kernel_address: u64,
        rw_address: Option<u64>,
        access: Arc<[DeviceId]>,
        plans: Vec<DualSegmentPlan>,
    ) -> Result<Self> {
        let view = DualView::from_plans(rw_address, &plans);
        let mut segments: Vec<DualSegment> = Vec::with_capacity(plans.len());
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
                                let _ = region.release_owned();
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
                in_flight: false,
                kernel_mapped: false,
                rw_mapped: false,
                backing: None,
                reservation: None,
                kernel_region,
                rw_region: None,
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
        for target in &targets {
            self.segments[target.index].in_flight = true;
        }
        Ok(DualMapReservation {
            device: self.device,
            kernel_address: self.kernel_address,
            rw_address: self.rw_address,
            access: Arc::clone(&self.access),
            slots: targets,
        })
    }

    fn commit_mapped(&mut self, batch: DualMappedBatch) {
        for item in batch.staged {
            let seg = &mut self.segments[item.index];
            seg.in_flight = false;
            seg.mapped = item.bytes;
            seg.kernel_mapped = true;
            seg.rw_mapped = item.rw_target.is_some();
            seg.backing = Some(item.backing);
            seg.reservation = item.reservation;
            seg.kernel_region = Some(item.kernel_region);
            seg.rw_region = item.rw_region;
            self.view.set_mapped(item.index, item.bytes);
            if let Some((_, rw_addr)) = item.rw_target {
                crate::trace::map(crate::trace::Range::Address(rw_addr));
            }
            crate::trace::map(crate::trace::Range::Address(item.kernel_addr));
        }
    }

    fn abort_mapped(&mut self, abort: DualMapAbort) {
        for index in abort.indices {
            if let Some(seg) = self.segments.get_mut(index) {
                seg.in_flight = false;
            }
        }
    }

    fn prepare_unmap_release(&mut self, indices: &[usize]) -> Result<DualUnmapPlan> {
        let mut unique: Vec<usize> = Vec::with_capacity(indices.len());
        for &index in indices {
            let Some(seg) = self.segments.get(index) else {
                return Err(Error::invalid(format!("segment {index} does not exist")));
            };
            if seg.in_flight {
                return Err(Error::invalid(format!(
                    "segment {index} has a VMM operation in flight"
                )));
            }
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
            if seg.in_flight {
                return Err(Error::invalid(format!(
                    "segment {idx} has a VMM operation in flight"
                )));
            }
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

    fn commit_unmap_release(
        &mut self,
        outcome: DualUnmapOutcome,
    ) -> (ReleasedSegments, Vec<usize>) {
        let (result, detached, _intact) = self.apply_unmap_outcome(outcome);
        let mut detached_indices = Vec::with_capacity(detached.len());
        let mut items = Vec::with_capacity(detached.len());
        for (index, parked) in detached {
            detached_indices.push(index);
            items.push(ReleasedItem::Dual {
                backing: parked.backing,
                reservation: parked.reservation,
            });
        }
        (
            ReleasedSegments {
                device: self.device,
                unmap_result: result,
                items,
            },
            detached_indices,
        )
    }

    fn commit_unmap_park(
        &mut self,
        outcome: DualUnmapOutcome,
        front: bool,
        reverse: bool,
    ) -> DualParkCommit {
        let (result, detached, intact_indices) = self.apply_unmap_outcome(outcome);
        if let Err(error) = result {
            let mut detached_indices = Vec::with_capacity(detached.len());
            let mut items = Vec::with_capacity(detached.len());
            for (index, parked) in detached {
                detached_indices.push(index);
                items.push(ReleasedItem::Dual {
                    backing: parked.backing,
                    reservation: parked.reservation,
                });
            }
            return DualParkCommit {
                result: Err(error),
                orphaned: ReleasedSegments {
                    device: self.device,
                    unmap_result: Ok(()),
                    items,
                },
                detached_indices,
                intact_indices,
            };
        }
        let mut items: Vec<ParkedSegment> = detached.into_iter().map(|(_, p)| p).collect();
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
            orphaned: ReleasedSegments::empty(self.device),
            detached_indices: Vec::new(),
            intact_indices: Vec::new(),
        }
    }

    fn prepare_move_range(
        &mut self,
        src_start: usize,
        dst_start: usize,
        count: usize,
    ) -> Result<DualMovePlan> {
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
            if src.in_flight {
                return Err(Error::invalid(format!(
                    "segment {src_idx} has a VMM operation in flight"
                )));
            }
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

        for idx in dst_start..dst_end {
            self.segments[idx].in_flight = true;
        }
        let mut sources = Vec::with_capacity(count);
        for idx in src_start..src_end {
            self.view.set_mapped(idx, 0);
            let seg = &mut self.segments[idx];
            seg.in_flight = true;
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
            sources.push(DualMoveSource {
                target,
                backing,
                reservation,
                kernel_region,
                rw_region,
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

    fn commit_move_range(&mut self, outcome: DualMoveOutcome) -> DualMoveCommit {
        match outcome.kind {
            DualMoveOutcomeKind::Noop => DualMoveCommit {
                result: Ok(()),
                cleared_src: Vec::new(),
                intact_src: Vec::new(),
            },
            DualMoveOutcomeKind::Moved {
                src_indices,
                staged_dst,
            } => {
                for src_idx in src_indices {
                    let seg = &mut self.segments[src_idx];
                    seg.in_flight = false;
                    seg.kernel_mapped = false;
                    seg.rw_mapped = false;
                    seg.mapped = seg.reserved;
                }
                self.commit_mapped(DualMappedBatch { staged: staged_dst });
                DualMoveCommit {
                    result: Ok(()),
                    cleared_src: Vec::new(),
                    intact_src: Vec::new(),
                }
            }
            DualMoveOutcomeKind::RestoreIntact {
                sources,
                dst_indices,
                error,
            } => {
                for dst_idx in dst_indices {
                    self.segments[dst_idx].in_flight = false;
                }
                let mut intact_src = Vec::with_capacity(sources.len());
                for src in sources {
                    let idx = src.target.index;
                    let seg = &mut self.segments[idx];
                    seg.in_flight = false;
                    seg.mapped = src.target.bytes;
                    seg.kernel_mapped = true;
                    seg.rw_mapped = src.target.rw_target.is_some();
                    seg.backing = Some(src.backing);
                    seg.reservation = src.reservation;
                    seg.kernel_region = src.kernel_region;
                    seg.rw_region = src.rw_region;
                    self.view.set_mapped(idx, src.target.bytes);
                    intact_src.push(idx);
                }
                DualMoveCommit {
                    result: Err(error),
                    cleared_src: Vec::new(),
                    intact_src,
                }
            }
            DualMoveOutcomeKind::UnmapFailed {
                cleared_src,
                surviving,
                dst_indices,
                error,
            } => {
                for dst_idx in dst_indices {
                    self.segments[dst_idx].in_flight = false;
                }
                for &src_idx in &cleared_src {
                    let seg = &mut self.segments[src_idx];
                    seg.in_flight = false;
                    seg.kernel_mapped = false;
                    seg.rw_mapped = false;
                    seg.mapped = seg.reserved;
                }
                let mut intact_src = Vec::with_capacity(surviving.len());
                for (src, rem_kernel, rem_rw) in surviving {
                    let idx = src.target.index;
                    let seg = &mut self.segments[idx];
                    seg.in_flight = false;
                    seg.mapped = src.target.bytes;
                    seg.kernel_mapped = rem_kernel;
                    seg.rw_mapped = rem_rw;
                    seg.backing = Some(src.backing);
                    seg.reservation = src.reservation;
                    seg.kernel_region = src.kernel_region;
                    seg.rw_region = src.rw_region;
                    if seg.is_fully_mapped() {
                        self.view.set_mapped(idx, src.target.bytes);
                        intact_src.push(idx);
                    }
                }
                DualMoveCommit {
                    result: Err(error),
                    cleared_src,
                    intact_src,
                }
            }
            DualMoveOutcomeKind::RolledBack {
                src_indices,
                dst_indices,
                remapped_src,
                error,
            } => {
                for dst_idx in dst_indices {
                    self.segments[dst_idx].in_flight = false;
                }
                for &src_idx in &src_indices {
                    let seg = &mut self.segments[src_idx];
                    seg.in_flight = false;
                    seg.kernel_mapped = false;
                    seg.rw_mapped = false;
                    seg.mapped = seg.reserved;
                }
                let intact_src: Vec<usize> = remapped_src.iter().map(|item| item.index).collect();
                let cleared_src: Vec<usize> = src_indices
                    .into_iter()
                    .filter(|idx| !intact_src.contains(idx))
                    .collect();
                self.commit_mapped(DualMappedBatch {
                    staged: remapped_src,
                });
                DualMoveCommit {
                    result: Err(error),
                    cleared_src,
                    intact_src,
                }
            }
        }
    }

    fn prepare_map_parked(
        &mut self,
        start: usize,
        parked_indices: &[usize],
    ) -> Result<DualMapParkedPlan> {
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

        for target in &targets {
            self.segments[target.index].in_flight = true;
        }
        let mut slots: Vec<Option<ParkedSegment>> = self.parked.drain(..).map(Some).collect();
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

    fn commit_map_parked(&mut self, outcome: DualMapParkedOutcome) -> Result<()> {
        match outcome.kind {
            DualMapParkedOutcomeKind::Mapped(batch) => {
                self.commit_mapped(batch);
                Ok(())
            }
            DualMapParkedOutcomeKind::Failed {
                indices,
                mut restored,
                error,
            } => {
                for index in indices {
                    if let Some(seg) = self.segments.get_mut(index) {
                        seg.in_flight = false;
                    }
                }
                restored.sort_unstable_by_key(|&(orig_idx, _)| orig_idx);
                for (orig_idx, parked) in restored {
                    let pos = orig_idx.min(self.parked.len());
                    self.parked.insert(pos, parked);
                }
                Err(error)
            }
        }
    }

    fn take_release_parked(&mut self, count: usize, front: bool) -> (usize, ReleasedSegments) {
        let n = count.min(self.parked.len());
        if n == 0 {
            return (0, ReleasedSegments::empty(self.device));
        }
        let mut items = Vec::with_capacity(n);
        for _ in 0..n {
            let Some(parked) = (if front {
                self.parked.pop_front()
            } else {
                self.parked.pop_back()
            }) else {
                break;
            };
            items.push(ReleasedItem::Dual {
                backing: parked.backing,
                reservation: parked.reservation,
            });
        }
        let count = items.len();
        (
            count,
            ReleasedSegments {
                device: self.device,
                unmap_result: Ok(()),
                items,
            },
        )
    }

    fn take_release_parked_indices(&mut self, indices: &[usize]) -> (usize, ReleasedSegments) {
        if indices.is_empty() {
            return (0, ReleasedSegments::empty(self.device));
        }
        let mut sorted: Vec<usize> = indices
            .iter()
            .copied()
            .filter(|&idx| idx < self.parked.len())
            .collect();
        sorted.sort_unstable_by(|a, b| b.cmp(a));
        sorted.dedup();
        if sorted.is_empty() {
            return (0, ReleasedSegments::empty(self.device));
        }
        let mut items = Vec::with_capacity(sorted.len());
        for idx in sorted {
            if let Some(parked) = self.parked.remove(idx) {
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
                device: self.device,
                unmap_result: Ok(()),
                items,
            },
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
        if seg.in_flight {
            return Err(Error::invalid(format!(
                "segment {index} has a VMM operation in flight"
            )));
        }
        if seg.backing.is_some() {
            return Err(Error::invalid(format!("segment {index} is mapped already")));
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
            seg.in_flight = true;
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

    fn apply_unmap_outcome(
        &mut self,
        outcome: DualUnmapOutcome,
    ) -> (Result<()>, Vec<(usize, ParkedSegment)>, Vec<usize>) {
        let mut result = outcome.check_result.and(outcome.unmap_result);
        let mut detached = Vec::with_capacity(outcome.authorized.len());
        let mut intact = Vec::new();
        for (pos, &index) in outcome.authorized.iter().enumerate() {
            let seg = &mut self.segments[index];
            seg.in_flight = false;
            let kernel_addr = self.kernel_address + seg.kernel_offset as u64;
            let rw_addr = seg
                .rw_offset
                .and_then(|off| self.rw_address.map(|base| base + off as u64));

            if outcome.needs_rw[pos] && outcome.rw_unmapped[pos] {
                seg.rw_mapped = false;
                if let Some(region) = seg.rw_region.take()
                    && let Err((region, error)) = region.release_owned()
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
                    && let Err((region, error)) = region.release_owned()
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
                    seg.mapped = seg.reserved;
                    detached.push((
                        index,
                        ParkedSegment {
                            bytes: mapped,
                            backing,
                            reservation,
                        },
                    ));
                }
            } else if seg.is_fully_mapped() {
                self.view.set_mapped(index, seg.mapped);
                intact.push(index);
            }
        }

        (result, detached, intact)
    }

    /// Authorizes remaining mapped aliases through `PermissionMap` and drains every segment and
    /// parked handle for [`DualMapping::drop`], emitting unmaps strictly for aliases whose
    /// `kernel_mapped` / `rw_mapped` bit is still true (never double-unmapping a half-unmapped
    /// slot).
    fn drain_for_drop(&mut self) -> DualDropPlan {
        let mut plan = DualDropPlan::default();

        for seg in &mut self.segments {
            if seg.kind == SegmentKind::Guard {
                if let Some(region) = seg.kernel_region.take()
                    && let Err((region, _)) = region.release_owned()
                {
                    region.leak();
                    plan.kernel_leaked = true;
                }
                continue;
            }
            let Some(backing) = seg.backing.take() else {
                continue;
            };

            let mut seg_rw_refused = false;
            if seg.rw_mapped {
                if let Some(region) = seg.rw_region.take()
                    && let Err((region, _)) = region.release_owned()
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
                    && let Err((region, _)) = region.release_owned()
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
                plan.quarantined.push((backing, seg.reservation.take()));
            } else {
                plan.backings.push((backing, seg.reservation.take()));
            }
        }
        for parked in self.parked.drain(..) {
            plan.backings.push((parked.backing, parked.reservation));
        }
        plan
    }
}

/// Authorized deferred unmap and backing release lists produced by [`DualSlotTable::drain_for_drop`]
/// for [`DualMapping::drop`].
#[derive(Default)]
struct DualDropPlan {
    rw_unmaps: Vec<(u64, usize)>,
    kernel_unmaps: Vec<(u64, usize)>,
    backings: Vec<(SegmentBacking, Option<crate::private::PrivateReservation>)>,
    quarantined: Vec<(SegmentBacking, Option<crate::private::PrivateReservation>)>,
    rw_leaked: bool,
    kernel_leaked: bool,
}

/// Same-process single-handle VMM dual mapping with inline [`SegmentKind::Guard`] pages and
/// compile-time isolation of the base-private writable alias (`Lease<ReadWrite>`).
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
/// - On drop, `rw_range` unmaps and frees before `kernel_range` unmaps, frees, and releases the
///   backing physical handles in FIFO reclaimer order.
pub struct DualMapping {
    table: DualSlotTable,
    kernel_bytes: usize,
    // Declared in exact drop order: `DualMapping::drop` populates both ranges, then `rw_range`
    // drops first (queuing RW unmaps + address free) and `kernel_range` drops last (queuing RO/RW
    // unmaps + address free + physical handle releases after both aliases are unmapped).
    rw_range: Option<VirtualRange>,
    kernel_range: VirtualRange,
}

impl DualMapping {
    /// The minimum allocation granularity of segments in a [`DualMapping`] on `device`.
    pub fn granularity(device: DeviceId) -> Result<usize> {
        PhysicalAllocation::granularity(device)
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
        kernel_range.reserve_untracked(kernel_bytes, granularity)?;
        let kernel_address = kernel_range.address();

        let (rw_range, rw_address) = match rw_bytes {
            Some(bytes) => {
                let mut range = VirtualRange::new(context);
                range.reserve_untracked(bytes, granularity)?;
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
            table,
            kernel_bytes,
            rw_range,
            kernel_range,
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

    /// Exact sum of physical bytes currently mapped across all segments (zero estimation).
    pub fn mapped_bytes(&self) -> usize {
        self.table
            .segments
            .iter()
            .filter(|seg| seg.backing.is_some())
            .map(|seg| seg.mapped)
            .sum()
    }

    /// Number of unmapped physical segments currently parked in the shared free pool.
    pub fn parked_count(&self) -> usize {
        self.table.parked.len()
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
        entries: &[(usize, Vec<Arc<PhysicalAllocation>>)],
    ) -> Result<()> {
        if entries.is_empty() {
            return Ok(());
        }
        let slots: Vec<(usize, Option<usize>)> =
            entries.iter().map(|(idx, _)| (*idx, None)).collect();
        let slabs: Vec<Vec<Arc<PhysicalAllocation>>> =
            entries.iter().map(|(_, allocs)| allocs.clone()).collect();
        let plan = self.prepare_map_slots(&slots)?;
        match plan.execute_map_allocations(slabs) {
            Ok(batch) => {
                self.commit_mapped(batch);
                Ok(())
            }
            Err((error, abort)) => {
                self.abort_mapped(abort);
                Err(error)
            }
        }
    }

    /// Creates exportable physical storage for segment `index`, maps its single handle into
    /// `kernel_range` (and into `rw_range` if [`SegmentKind::DualReadOnly`]), and returns its
    /// POSIX descriptor for retention by a Storage Server.
    ///
    /// # Errors
    ///
    /// Fails when `index` is out of range, is a [`SegmentKind::Guard`] hole, is already mapped,
    /// has a VMM operation in flight, or the driver refuses.
    pub fn create_segment(&mut self, index: usize) -> Result<OwnedFd> {
        let plan = self.prepare_map_slots(&[(index, None)])?;
        match plan.execute_create_exportable() {
            Ok((batch, descriptor)) => {
                self.commit_mapped(batch);
                Ok(descriptor)
            }
            Err((error, abort)) => {
                self.abort_mapped(abort);
                Err(error)
            }
        }
    }

    /// Creates process-local (non-exported) physical storage for segment `index` and maps it.
    /// Consumes no POSIX file descriptor.
    pub fn create_segment_local(&mut self, index: usize) -> Result<()> {
        let plan = self.prepare_map_slots(&[(index, None)])?;
        match plan.execute_create_local() {
            Ok(batch) => {
                self.commit_mapped(batch);
                Ok(())
            }
            Err((error, abort)) => {
                self.abort_mapped(abort);
                Err(error)
            }
        }
    }

    /// Creates `bytes` of process-local physical storage at the start of segment `index` (leaving
    /// `[bytes, reserved)` unmapped), mirroring [`super::SegmentedMapping::create_within`].
    pub fn create_segment_within(&mut self, index: usize, bytes: usize) -> Result<()> {
        let plan = self.prepare_map_slots(&[(index, Some(bytes))])?;
        match plan.execute_create_local() {
            Ok(batch) => {
                self.commit_mapped(batch);
                Ok(())
            }
            Err((error, abort)) => {
                self.abort_mapped(abort);
                Err(error)
            }
        }
    }

    /// Maps every `(index, descriptor)` in `imports` in one context entry, using parallel
    /// descriptor import for large pools and per-segment `cuMemSetAccess` grants on both
    /// `kernel_range` and `rw_range`.
    ///
    /// Transactionally imports every descriptor before mapping any segment and unwinds all partial
    /// mappings if any map or grant step fails.
    pub fn import_segments(&mut self, imports: &[(usize, &OwnedFd)]) -> Result<()> {
        if imports.is_empty() {
            return Ok(());
        }
        let slots: Vec<(usize, Option<usize>)> =
            imports.iter().map(|&(idx, _)| (idx, None)).collect();
        let descriptors: Vec<&OwnedFd> = imports.iter().map(|&(_, fd)| fd).collect();
        let plan = self.prepare_map_slots(&slots)?;
        match plan.execute_import(&descriptors) {
            Ok(batch) => {
                self.commit_mapped(batch);
                Ok(())
            }
            Err((error, abort)) => {
                self.abort_mapped(abort);
                Err(error)
            }
        }
    }

    /// Unmaps segment `index` from `kernel_range` (and `rw_range` if [`SegmentKind::DualReadOnly`])
    /// and synchronously releases its physical handle if unshared.
    pub fn release_segment(&mut self, index: usize) -> Result<()> {
        self.release_segments(&[index])
    }

    /// Unmaps every mapped segment in `indices` in one context entry using per-segment
    /// `cuMemUnmap` calls per alias and releases their physical handles synchronously. Unmapped or
    /// [`SegmentKind::Guard`] segments in `indices` are no-ops once bounds are checked.
    pub fn release_segments(&mut self, indices: &[usize]) -> Result<()> {
        self.take_release_segments(indices)?.release()
    }

    /// Unmaps every mapped segment in `indices` in one context entry using per-segment
    /// `cuMemUnmap` calls per alias and returns their detached physical handles in a
    /// [`ReleasedSegments`] batch so callers can run `cuMemRelease` outside the mapping mutex.
    /// Unmapped or [`SegmentKind::Guard`] segments in `indices` are no-ops once bounds are
    /// checked.
    ///
    /// Authorizes every segment against `PermissionMap` before any driver unmap runs, and commits
    /// permission-map removal and backing detachment strictly for segments whose `cuMemUnmap`
    /// actually succeeded.
    pub fn take_release_segments(&mut self, indices: &[usize]) -> Result<ReleasedSegments> {
        let plan = self.prepare_unmap_release(indices)?;
        let outcome = plan.execute();
        let (released, _) = self.commit_unmap_release(outcome);
        Ok(released)
    }

    /// Migrates `count` contiguous mapped segments `[src_start, src_start + count)` directly into
    /// unmapped segments `[dst_start, dst_start + count)` in LIFO tail order using one context
    /// entry and per-segment `cuMemUnmap` and `cuMemSetAccess` calls per alias (zero physical HBM
    /// allocation/deallocation churn).
    ///
    /// On a destination mapping or access-grant failure, restores all physical handles back to
    /// `[src_start, src_start + count)` so handles are never silently dropped.
    ///
    /// The caller has observed every device access to `[src_start, src_start + count)` drained
    /// before calling.
    pub fn move_segments_range(
        &mut self,
        src_start: usize,
        dst_start: usize,
        count: usize,
    ) -> Result<()> {
        let plan = self.prepare_move_range(src_start, dst_start, count)?;
        let outcome = plan.execute();
        self.commit_move_range(outcome).result
    }

    /// Migrates the physical backing of mapped segment `from` directly into unmapped segment `to`
    /// of identical byte length without freeing or reallocating physical GPU memory.
    ///
    /// The caller has drained all device accesses to `from` before calling.
    pub fn move_segment(&mut self, from: usize, to: usize) -> Result<()> {
        self.move_segments_range(from, to, 1)
    }

    /// Unmaps `count` contiguous mapped segments `[start, start + count)` in one context entry
    /// with per-segment `cuMemUnmap` calls and parks their physical handles in the free pool.
    ///
    /// `reverse = true` pushes in LIFO tail-retirement order (`start + count - 1` down to `start`);
    /// `reverse = false` pushes in ascending slot order (`start` up to `start + count - 1`).
    pub fn park_range(
        &mut self,
        start: usize,
        count: usize,
        front: bool,
        reverse: bool,
    ) -> Result<()> {
        let plan = self.prepare_unmap_park(start, count)?;
        let outcome = plan.execute();
        let commit = self.commit_unmap_park(outcome, front, reverse);
        let _ = commit.orphaned.release();
        commit.result
    }

    /// Extracts the parked physical handles at `parked_indices` (distinct pre-operation indices
    /// into `self.parked`, in exact mapping order) and maps them into contiguous unmapped segments
    /// `[start, start + parked_indices.len())` in one context entry with per-segment
    /// `cuMemSetAccess` calls per alias, preserving the relative order of all remaining parked
    /// handles.
    ///
    /// On any mapping or access-grant failure, every selected handle is restored to its exact
    /// pre-call position in `self.parked` (`DriverHostStateSync`, `NoHandleLeak`).
    pub fn map_parked_indices(&mut self, start: usize, parked_indices: &[usize]) -> Result<()> {
        let plan = self.prepare_map_parked(start, parked_indices)?;
        let outcome = plan.execute();
        self.commit_map_parked(outcome)
    }

    /// Phase 1 (under brief mapping mutex): validates every `(index, opt_bytes)` slot, marks them
    /// `in_flight`, and returns a [`DualMapReservation`] so slow CUDA VMM allocation, descriptor
    /// import, `cuMemMap`, and `cuMemSetAccess` calls execute completely outside the mutex.
    pub fn prepare_map_slots(
        &mut self,
        slots: &[(usize, Option<usize>)],
    ) -> Result<DualMapReservation> {
        self.table.prepare_map_slots(slots)
    }

    /// Phase 3 (under brief mapping mutex): commits a [`DualMappedBatch`] produced outside the
    /// mutex into `self.table.segments`, clears `in_flight`, publishes lock-free `DualView`
    /// residency, and records trace mappings.
    pub fn commit_mapped(&mut self, batch: DualMappedBatch) {
        self.table.commit_mapped(batch);
    }

    /// Phase 3 rollback (under brief mapping mutex): clears `in_flight` on reserved segment slots
    /// whose out-of-lock mapping step failed.
    pub fn abort_mapped(&mut self, abort: DualMapAbort) {
        self.table.abort_mapped(abort);
    }

    /// Phase 1 (under brief mapping mutex) for [`Self::take_release_segments`]: validates bounds
    /// and `in_flight`, authorizes each mapped segment against `PermissionMap`, hides authorized
    /// segments from lock-free [`DualView`], marks them `in_flight`, and returns a
    /// [`DualUnmapPlan`] whose [`DualUnmapPlan::execute`] runs `cuMemUnmap` outside the mutex.
    pub fn prepare_unmap_release(&mut self, indices: &[usize]) -> Result<DualUnmapPlan> {
        self.table.prepare_unmap_release(indices)
    }

    /// Phase 1 (under brief mapping mutex) for [`Self::park_range`]: validates `[start, start +
    /// count)` are all mapped and not `in_flight`, verifies all `PermissionMap` regions
    /// atomically, hides them from [`DualView`], marks them `in_flight`, and returns a
    /// [`DualUnmapPlan`] whose [`DualUnmapPlan::execute`] runs `cuMemUnmap` outside the mutex.
    pub fn prepare_unmap_park(&mut self, start: usize, count: usize) -> Result<DualUnmapPlan> {
        self.table.prepare_unmap_park(start, count)
    }

    /// Phase 3 (under brief mapping mutex) for [`Self::prepare_unmap_release`]: clears `in_flight`,
    /// commits `PermissionMap` release and trace unmaps for aliases that actually unmapped,
    /// restores lock-free [`DualView`] for segments untouched by a driver refusal, and returns
    /// `(ReleasedSegments, detached_indices)` so `cuMemRelease` and slab/quota teardown run
    /// outside the mutex.
    pub fn commit_unmap_release(
        &mut self,
        outcome: DualUnmapOutcome,
    ) -> (ReleasedSegments, Vec<usize>) {
        self.table.commit_unmap_release(outcome)
    }

    /// Phase 3 (under brief mapping mutex) for [`Self::prepare_unmap_park`]: clears `in_flight` and
    /// pushes detached handles into `self.table.parked` on full success, or returns exact
    /// `detached_indices`, `intact_indices`, and any partially unmapped handles in `orphaned` for
    /// out-of-lock `cuMemRelease` and slab/registry reconciliation on error.
    pub fn commit_unmap_park(
        &mut self,
        outcome: DualUnmapOutcome,
        front: bool,
        reverse: bool,
    ) -> DualParkCommit {
        self.table.commit_unmap_park(outcome, front, reverse)
    }

    /// Phase 1 (under brief mapping mutex) for [`Self::move_segments_range`]: validates source and
    /// destination ranges, verifies all source `PermissionMap` regions atomically, hides source
    /// slots from [`DualView`], marks both source and destination slots `in_flight`, and extracts
    /// source backings into a [`DualMovePlan`] so `cuMemUnmap`, `cuMemMap`, `cuMemSetAccess`, and
    /// any rollback execute completely outside the mutex.
    pub fn prepare_move_range(
        &mut self,
        src_start: usize,
        dst_start: usize,
        count: usize,
    ) -> Result<DualMovePlan> {
        self.table.prepare_move_range(src_start, dst_start, count)
    }

    /// Phase 3 (under brief mapping mutex) for [`Self::prepare_move_range`]: clears `in_flight` on
    /// all source and destination slots and returns exact `cleared_src` and `intact_src` slot sets
    /// so callers keep slabs and buffer registrations in 1:1 lockstep across every failure and
    /// rollback path.
    pub fn commit_move_range(&mut self, outcome: DualMoveOutcome) -> DualMoveCommit {
        self.table.commit_move_range(outcome)
    }

    /// Phase 1 (under brief mapping mutex) for [`Self::map_parked_indices`]: validates destination
    /// slots and `parked_indices`, marks `[start, start + count)` `in_flight`, and extracts the
    /// selected parked handles so `cuMemMap` and `cuMemSetAccess` execute completely outside the
    /// mutex.
    pub fn prepare_map_parked(
        &mut self,
        start: usize,
        parked_indices: &[usize],
    ) -> Result<DualMapParkedPlan> {
        self.table.prepare_map_parked(start, parked_indices)
    }

    /// Phase 3 (under brief mapping mutex) for [`Self::prepare_map_parked`]: commits mapped
    /// segments on success or restores every selected parked handle back into `self.table.parked`
    /// (and clears `in_flight`) on failure.
    pub fn commit_map_parked(&mut self, outcome: DualMapParkedOutcome) -> Result<()> {
        self.table.commit_map_parked(outcome)
    }

    /// Releases up to `count` parked physical handles from the shared free pool (`front = false`
    /// pops from the back first) and returns how many handles were released.
    pub fn release_parked(&mut self, count: usize, front: bool) -> Result<usize> {
        let (n, batch) = self.take_release_parked(count, front);
        batch.release().map(|()| n)
    }

    /// Detaches up to `count` parked physical handles from the shared free pool (`front = false`
    /// pops from the back first) into a [`ReleasedSegments`] batch so callers can run
    /// `cuMemRelease` outside the mapping mutex.
    pub fn take_release_parked(&mut self, count: usize, front: bool) -> (usize, ReleasedSegments) {
        self.table.take_release_parked(count, front)
    }

    /// Releases parked physical handles at the given indices in `self.parked` (deduplicated and
    /// removed in descending index order so indices stay stable) and returns how many handles were
    /// released.
    pub fn release_parked_indices(&mut self, indices: &[usize]) -> Result<usize> {
        let (released, batch) = self.take_release_parked_indices(indices);
        batch.release().map(|()| released)
    }

    /// Detaches parked physical handles at the given indices in `self.parked` (deduplicated and
    /// removed in descending index order so indices stay stable) into a [`ReleasedSegments`] batch
    /// so callers can run `cuMemRelease` outside the mapping mutex.
    pub fn take_release_parked_indices(&mut self, indices: &[usize]) -> (usize, ReleasedSegments) {
        self.table.take_release_parked_indices(indices)
    }

    /// Changes the kernel-facing access protection of every mapped [`SegmentKind::ReadWrite`]
    /// segment in `indices` in one context entry, authorized through the permission map under
    /// `quiet` and issuing `cuMemSetAccess` at natural single-segment granularity so foreground
    /// serving collectives interleave cleanly across multi-GiB arenas.
    ///
    /// Validates every index before issuing any driver call: refuses out-of-range, unmapped,
    /// [`SegmentKind::Guard`], and [`SegmentKind::DualReadOnly`] segments. If a later segment
    /// fails after earlier segments succeeded, reverts the earlier segments and updates
    /// `kernel_protection` for any segment whose driver protection remains changed.
    pub fn protect_segments(
        &mut self,
        indices: &[usize],
        protection: Protection,
        quiet: &Quiet,
    ) -> Result<()> {
        let mut selected: Vec<(usize, usize, usize, Protection)> =
            Vec::with_capacity(indices.len());
        for &index in indices {
            let Some(seg) = self.table.segments.get(index) else {
                return Err(Error::invalid(format!("segment {index} does not exist")));
            };
            if seg.kind != SegmentKind::ReadWrite {
                return Err(Error::invalid(format!(
                    "segment {index} has role {:?}: only ReadWrite segments support protect_segments",
                    seg.kind
                )));
            }
            if seg.in_flight {
                return Err(Error::invalid(format!(
                    "segment {index} has a VMM operation in flight"
                )));
            }
            if !seg.is_fully_mapped() {
                return Err(Error::invalid(format!("segment {index} is not mapped")));
            }
            selected.push((seg.kernel_offset, seg.mapped, index, seg.kernel_protection));
        }
        if selected.is_empty() {
            return Ok(());
        }
        selected.sort_unstable_by_key(|&(offset, ..)| offset);
        selected.dedup_by_key(|entry| entry.0);

        let regions: Vec<&Region> = selected
            .iter()
            .map(|&(_, _, index, _)| {
                self.table.segments[index]
                    .kernel_region
                    .as_ref()
                    .ok_or_else(|| {
                        Error::invalid(format!("mapped segment {index} lacks a permission region"))
                    })
            })
            .collect::<Result<Vec<_>>>()?;

        let mut stuck_changed: Vec<(usize, usize)> = Vec::new();
        let rebind_result = Region::rebind_many(&regions, quiet, region_access(protection), || {
            let context = PrimaryContext::retain(self.table.device)?;
            let _guard = context.enter()?;
            // Issue `cuMemSetAccess` at natural single-segment granularity (releasing
            // `driver_gate` between segments) so multi-segment protection changes never stall
            // foreground `collective_submit`.
            for (applied_count, &(offset, bytes, _, _)) in selected.iter().enumerate() {
                if bytes == 0 {
                    continue;
                }
                if let Err(error) = grant_devices(
                    self.table.kernel_address + offset as u64,
                    bytes,
                    &self.table.access,
                    protection,
                ) {
                    for &(seg_off, seg_bytes, idx, old_prot) in &selected[..applied_count] {
                        if seg_bytes == 0 {
                            continue;
                        }
                        if grant_devices(
                            self.table.kernel_address + seg_off as u64,
                            seg_bytes,
                            &self.table.access,
                            old_prot,
                        )
                        .is_err()
                        {
                            stuck_changed.push((idx, seg_off));
                        }
                    }
                    return Err(error);
                }
            }
            Ok(())
        });

        match rebind_result {
            Ok(()) => {
                for &(offset, _, index, _) in &selected {
                    crate::trace::remap(crate::trace::Range::Address(
                        self.table.kernel_address + offset as u64,
                    ));
                    self.table.segments[index].kernel_protection = protection;
                }
                Ok(())
            }
            Err(error) => {
                for (index, offset) in stuck_changed {
                    crate::trace::remap(crate::trace::Range::Address(
                        self.table.kernel_address + offset as u64,
                    ));
                    self.table.segments[index].kernel_protection = protection;
                }
                Err(error)
            }
        }
    }

    /// Kernel-facing [`Lease`] covering the entire reserved kernel VA range `[kernel_address,
    /// kernel_address + kernel_len)` and keeping this [`DualMapping`] alive until every lease
    /// drops.
    pub fn kernel_lease(self: &Arc<Self>) -> Lease {
        let range = DeviceRange::new(
            DevicePtr::from_address(self.table.kernel_address),
            self.kernel_bytes,
        );
        // SAFETY: `Arc<Self>` keeps `self` and its VA ranges alive until every lease drops.
        unsafe { Lease::new(Arc::clone(self), range) }
    }

    /// Kernel-facing [`Lease`] narrowed to segment `index` (`ReadOnly` for
    /// [`SegmentKind::DualReadOnly`], `ReadWrite` for [`SegmentKind::ReadWrite`]). Refuses
    /// [`SegmentKind::Guard`] and unmapped segments.
    pub fn segment_ro_lease(self: &Arc<Self>, index: usize) -> Result<Lease> {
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
    pub fn segment_write_lease(self: &Arc<Self>, index: usize) -> Result<Lease<ReadWrite>> {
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
    ) -> Result<Lease<ReadWrite>> {
        // SAFETY: `Arc<Self>` keeps `self` alive until every write lease drops.
        unsafe { self.write_lease_at_with(Arc::clone(self), kernel_offset, bytes) }
    }

    /// Base-private [`Lease<ReadWrite>`] for `[kernel_offset, kernel_offset + bytes)`, sharing
    /// `owner`.
    ///
    /// # Safety
    ///
    /// `owner` must keep this [`DualMapping`] alive for at least as long as any clone of `owner`
    /// exists (for example, `Arc<Storage>` holding `Mutex<DualMapping>`).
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

/// Standalone transactional batch mapper over pre-validated `(DualSlotTarget, PendingMap)` pairs,
/// executing `PermissionMap` region registration, `cuMemMap`, and per-segment `cuMemSetAccess`
/// completely outside any [`DualMapping`] mutex.
///
/// Unwinds every mapped alias and region on error and returns every caller [`PendingMap`] in exact
/// original input order.
fn map_targets_in_context(
    device: DeviceId,
    kernel_address: u64,
    rw_address: Option<u64>,
    access: &[DeviceId],
    driver: &Driver,
    targets: &[DualSlotTarget],
    entries: Vec<PendingMap>,
) -> std::result::Result<Vec<StagedMap>, (Error, Vec<PendingMap>)> {
    if entries.is_empty() {
        return Ok(Vec::new());
    }
    let total = entries.len();
    let mut resolved_spans = Vec::with_capacity(total);
    for entry in &entries {
        match entry.backing.map_spans(entry.bytes) {
            Ok(spans) => resolved_spans.push(spans),
            Err(error) => return Err((error, entries)),
        }
    }

    let mut ordered: Vec<PlannedMap> = entries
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

    let mut staged: Vec<StagedMap> = Vec::with_capacity(total);
    let mut iter = ordered.into_iter();
    let mut map_error: Option<(Error, usize, PendingMap)> = None;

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
                        let _ = kernel_region.release_owned();
                        map_error = Some((error, order, entry));
                        break;
                    }
                }
            }
            None => None,
        };

        if let Err(error) = map_contiguous_spans(driver, kernel_addr, &spans) {
            if let Some(region) = rw_region {
                let _ = region.release_owned();
            }
            let _ = kernel_region.release_owned();
            map_error = Some((error, order, entry));
            break;
        }
        if let Some((_, rw_addr)) = rw_target
            && let Err(error) = map_contiguous_spans(driver, rw_addr, &spans)
        {
            {
                let _gate = crate::driver_gate::enter_driver_op("cuMemUnmap");
                // SAFETY: unwind kernel mapping made immediately above.
                let _ = unsafe { driver.mem_unmap(kernel_addr, bytes) };
            }
            if let Some(region) = rw_region {
                let _ = region.release_owned();
            }
            let _ = kernel_region.release_owned();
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
        });
    }

    let unwind = |staged: Vec<StagedMap>,
                  failed: Option<(usize, PendingMap)>,
                  rest: std::vec::IntoIter<PlannedMap>|
     -> Vec<PendingMap> {
        let mut restored: Vec<Option<PendingMap>> = (0..total).map(|_| None).collect();
        for item in staged {
            if let Some((_, rw_addr)) = item.rw_target {
                let _gate = crate::driver_gate::enter_driver_op("cuMemUnmap");
                // SAFETY: `rw_addr` was freshly mapped inside this call and never exposed.
                let _ = unsafe { driver.mem_unmap(rw_addr, item.bytes) };
            }
            {
                let _gate = crate::driver_gate::enter_driver_op("cuMemUnmap");
                // SAFETY: `kernel_addr` was freshly mapped inside this call and never exposed.
                let _ = unsafe { driver.mem_unmap(item.kernel_addr, item.bytes) };
            }
            if let Some(region) = item.rw_region {
                let _ = region.release_owned();
            }
            let _ = item.kernel_region.release_owned();
            restored[item.order] = Some(PendingMap {
                index: item.index,
                bytes: item.bytes,
                backing: item.backing,
                reservation: item.reservation,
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
    driver: &Driver,
    count: usize,
    rw_spans: Vec<(u64, usize, usize)>,
    kernel_spans: Vec<(u64, usize, usize)>,
) -> (Result<()>, Vec<bool>, Vec<bool>) {
    execute_unmap_spans_with(count, rw_spans, kernel_spans, |addr, bytes| {
        // SAFETY: `[addr, addr + bytes)` is one mapped segment owned by this mapping.
        driver.check(unsafe { driver.mem_unmap(addr, bytes) }, "cuMemUnmap")
    })
}

/// Runs `unmap` once per non-empty segment in ascending address order (first `rw_spans`, then
/// `kernel_spans`) with a dedicated `driver_gate::enter_driver_op("cuMemUnmap")` guard around
/// every segment.
fn execute_unmap_spans_with(
    count: usize,
    mut rw_spans: Vec<(u64, usize, usize)>,
    mut kernel_spans: Vec<(u64, usize, usize)>,
    mut unmap: impl FnMut(u64, usize) -> Result<()>,
) -> (Result<()>, Vec<bool>, Vec<bool>) {
    let mut rw_unmapped = vec![false; count];
    let mut kernel_unmapped = vec![false; count];
    let mut unmap_result = Ok(());

    rw_spans.retain(|&(_, bytes, _)| bytes > 0);
    rw_spans.sort_unstable_by_key(|&(addr, _, _)| addr);
    for (rw_addr, bytes, pos) in rw_spans {
        let res = {
            let _gate = crate::driver_gate::enter_driver_op("cuMemUnmap");
            unmap(rw_addr, bytes)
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
            let _gate = crate::driver_gate::enter_driver_op("cuMemUnmap");
            unmap(kernel_addr, bytes)
        };
        if res.is_ok() {
            kernel_unmapped[pos] = true;
        }
        unmap_result = unmap_result.and(res);
    }

    (unmap_result, rw_unmapped, kernel_unmapped)
}

impl DualMapReservation {
    fn into_abort(self) -> DualMapAbort {
        DualMapAbort {
            indices: self.slots.into_iter().map(|s| s.index).collect(),
        }
    }

    /// Creates exportable physical storage for the single reserved slot and maps it outside the
    /// [`DualMapping`] mutex.
    pub fn execute_create_exportable(
        self,
    ) -> std::result::Result<(DualMappedBatch, OwnedFd), (Error, DualMapAbort)> {
        let Some(&slot) = self.slots.first() else {
            return Err((
                Error::invalid("create_segment requires one reserved slot"),
                self.into_abort(),
            ));
        };
        let (created, descriptor) = match PhysicalAllocation::create(self.device, slot.bytes) {
            Ok(pair) => pair,
            Err(error) => return Err((error, self.into_abort())),
        };
        let context = match PrimaryContext::retain(self.device) {
            Ok(context) => context,
            Err(error) => return Err((error, self.into_abort())),
        };
        let _guard = match context.enter() {
            Ok(guard) => guard,
            Err(error) => return Err((error, self.into_abort())),
        };
        let driver = match driver() {
            Ok(driver) => driver,
            Err(error) => return Err((error, self.into_abort())),
        };
        match map_targets_in_context(
            self.device,
            self.kernel_address,
            self.rw_address,
            &self.access,
            driver,
            &self.slots,
            vec![PendingMap {
                index: slot.index,
                bytes: slot.bytes,
                backing: SegmentBacking::Created(Arc::new(created)),
                reservation: None,
            }],
        ) {
            Ok(staged) => Ok((DualMappedBatch { staged }, descriptor)),
            Err((error, _)) => Err((error, self.into_abort())),
        }
    }

    /// Creates process-local (non-exported) physical storage for the single reserved slot (honoring
    /// its requested partial/full `bytes`) and maps it outside the [`DualMapping`] mutex.
    pub fn execute_create_local(
        self,
    ) -> std::result::Result<DualMappedBatch, (Error, DualMapAbort)> {
        let Some(&slot) = self.slots.first() else {
            return Err((
                Error::invalid("create_segment_local requires one reserved slot"),
                self.into_abort(),
            ));
        };
        let granularity = match HandleType::Descriptor.granularity(self.device) {
            Ok(granularity) => granularity,
            Err(error) => return Err((error, self.into_abort())),
        };
        if slot.bytes == 0 || !slot.bytes.is_multiple_of(granularity) || slot.bytes > slot.reserved
        {
            return Err((
                Error::invalid(format!(
                    "segment {} of {} bytes cannot hold {} bytes in multiples of the \
                     {granularity}-byte granularity",
                    slot.index, slot.reserved, slot.bytes
                )),
                self.into_abort(),
            ));
        }
        let reservation = match crate::private::reserve(
            self.device,
            slot.bytes as u64,
            crate::private::NvmlPresence::Counted,
        ) {
            Ok(res) => res,
            Err(error) => return Err((error, self.into_abort())),
        };
        let _window = crate::private::lock_device_window(self.device);
        let context = match PrimaryContext::retain(self.device) {
            Ok(context) => context,
            Err(error) => return Err((error, self.into_abort())),
        };
        let _guard = match context.enter() {
            Ok(guard) => guard,
            Err(error) => return Err((error, self.into_abort())),
        };
        let driver = match driver() {
            Ok(driver) => driver,
            Err(error) => return Err((error, self.into_abort())),
        };
        let handle = match create_local_allocation(self.device, slot.bytes) {
            Ok(handle) => handle,
            Err(error) => return Err((error, self.into_abort())),
        };
        reservation.mark_nvml_live();
        match map_targets_in_context(
            self.device,
            self.kernel_address,
            self.rw_address,
            &self.access,
            driver,
            &self.slots,
            vec![PendingMap {
                index: slot.index,
                bytes: slot.bytes,
                backing: SegmentBacking::Owned(Arc::new(handle)),
                reservation: Some(reservation),
            }],
        ) {
            Ok(staged) => Ok(DualMappedBatch { staged }),
            Err((error, _)) => Err((error, self.into_abort())),
        }
    }

    /// Maps pre-acquired physical [`PhysicalAllocation`] slab lists onto each reserved slot
    /// outside the [`DualMapping`] mutex.
    pub fn execute_map_allocations(
        self,
        slabs: Vec<Vec<Arc<PhysicalAllocation>>>,
    ) -> std::result::Result<DualMappedBatch, (Error, DualMapAbort)> {
        if self.slots.is_empty() {
            return Ok(DualMappedBatch { staged: Vec::new() });
        }
        if slabs.len() != self.slots.len() {
            return Err((
                Error::invalid(format!(
                    "expected {} slab vectors for reserved slots, got {}",
                    self.slots.len(),
                    slabs.len()
                )),
                self.into_abort(),
            ));
        }
        let mut pending = Vec::with_capacity(self.slots.len());
        for (slot, allocs) in self.slots.iter().zip(slabs) {
            let meta: Vec<(DeviceId, usize, bool)> = allocs
                .iter()
                .map(|alloc| (alloc.device(), alloc.len(), alloc.raw_handle().is_some()))
                .collect();
            if let Err(error) = validate_slab_spans(self.device, slot.bytes, &meta) {
                return Err((error, self.into_abort()));
            }
            pending.push(PendingMap {
                index: slot.index,
                bytes: slot.bytes,
                backing: SegmentBacking::Slabs(allocs),
                reservation: None,
            });
        }
        let context = match PrimaryContext::retain(self.device) {
            Ok(context) => context,
            Err(error) => return Err((error, self.into_abort())),
        };
        let _guard = match context.enter() {
            Ok(guard) => guard,
            Err(error) => return Err((error, self.into_abort())),
        };
        let driver = match driver() {
            Ok(driver) => driver,
            Err(error) => return Err((error, self.into_abort())),
        };
        match map_targets_in_context(
            self.device,
            self.kernel_address,
            self.rw_address,
            &self.access,
            driver,
            &self.slots,
            pending,
        ) {
            Ok(staged) => Ok(DualMappedBatch { staged }),
            Err((error, _)) => Err((error, self.into_abort())),
        }
    }

    /// Imports POSIX descriptors and maps them onto each reserved slot outside the [`DualMapping`]
    /// mutex.
    pub fn execute_import(
        self,
        descriptors: &[&OwnedFd],
    ) -> std::result::Result<DualMappedBatch, (Error, DualMapAbort)> {
        if self.slots.is_empty() {
            return Ok(DualMappedBatch { staged: Vec::new() });
        }
        if descriptors.len() != self.slots.len() {
            return Err((
                Error::invalid(format!(
                    "expected {} descriptors for reserved slots, got {}",
                    self.slots.len(),
                    descriptors.len()
                )),
                self.into_abort(),
            ));
        }
        let context = match PrimaryContext::retain(self.device) {
            Ok(context) => context,
            Err(error) => return Err((error, self.into_abort())),
        };
        let _guard = match context.enter() {
            Ok(guard) => guard,
            Err(error) => return Err((error, self.into_abort())),
        };
        let driver = match driver() {
            Ok(driver) => driver,
            Err(error) => return Err((error, self.into_abort())),
        };
        let workers = default_import_workers(descriptors.len());
        let imported = match import_descriptors(self.device, descriptors, workers) {
            Ok(imported) => imported,
            Err(error) => return Err((error, self.into_abort())),
        };
        let pending = self
            .slots
            .iter()
            .zip(imported)
            .map(|(slot, owned)| PendingMap {
                index: slot.index,
                bytes: slot.bytes,
                backing: SegmentBacking::Owned(Arc::new(owned)),
                reservation: None,
            })
            .collect();
        match map_targets_in_context(
            self.device,
            self.kernel_address,
            self.rw_address,
            &self.access,
            driver,
            &self.slots,
            pending,
        ) {
            Ok(staged) => Ok(DualMappedBatch { staged }),
            Err((error, _)) => Err((error, self.into_abort())),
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

    /// Executes per-segment `cuMemUnmap` calls for every alias in this plan completely outside any
    /// [`DualMapping`] mutex.
    pub fn execute(self) -> DualUnmapOutcome {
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
            execute_unmap_spans(driver, count, self.rw_spans, self.kernel_spans);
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

impl DualMovePlan {
    /// Executes source `cuMemUnmap`, destination `cuMemMap` + `cuMemSetAccess` in LIFO order, and
    /// rollback remap onto source on destination failure — all completely outside any
    /// [`DualMapping`] mutex.
    pub fn execute(mut self) -> DualMoveOutcome {
        if self.sources.is_empty() {
            return DualMoveOutcome {
                kind: DualMoveOutcomeKind::Noop,
            };
        }
        let dst_indices: Vec<usize> = self.destinations.iter().map(|d| d.index).collect();
        let context = match PrimaryContext::retain(self.device) {
            Ok(context) => context,
            Err(error) => {
                return DualMoveOutcome {
                    kind: DualMoveOutcomeKind::RestoreIntact {
                        sources: self.sources,
                        dst_indices,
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
                        dst_indices,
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
                        dst_indices,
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
            execute_unmap_spans(driver, count, rw_spans, kernel_spans);

        // Release `PermissionMap` regions and emit trace events strictly for aliases that unmapped.
        for (pos, src) in self.sources.iter_mut().enumerate() {
            if let Some((_, rw_addr)) = src.target.rw_target
                && rw_unmapped[pos]
            {
                if let Some(region) = src.rw_region.take()
                    && let Err((region, error)) = region.release_owned()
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
                    && let Err((region, error)) = region.release_owned()
                {
                    region.leak();
                    unmap_result = unmap_result.and(Err(error));
                }
                crate::trace::release(crate::trace::Range::Address(kernel_addr));
                crate::trace::unmap(crate::trace::Range::Address(kernel_addr));
            }
        }

        if let Err(error) = unmap_result {
            // Release any fully-unmapped physical handles right here outside the mapping mutex so
            // `commit_move_range` never executes `cuMemRelease` while holding the lock.
            let mut cleared_src = Vec::new();
            let mut surviving = Vec::new();
            let mut orphaned = Vec::new();
            for (pos, src) in self.sources.into_iter().enumerate() {
                let rem_kernel = !kernel_unmapped[pos];
                let rem_rw = src.target.rw_target.is_some() && !rw_unmapped[pos];
                if !rem_kernel && !rem_rw {
                    cleared_src.push(src.target.index);
                    orphaned.push(ReleasedItem::Dual {
                        backing: src.backing,
                        reservation: src.reservation,
                    });
                } else {
                    surviving.push((src, rem_kernel, rem_rw));
                }
            }
            if !orphaned.is_empty() {
                let _ = ReleasedSegments {
                    device: self.device,
                    unmap_result: Ok(()),
                    items: orphaned,
                }
                .release();
            }
            return DualMoveOutcome {
                kind: DualMoveOutcomeKind::UnmapFailed {
                    cleared_src,
                    surviving,
                    dst_indices,
                    error,
                },
            };
        }

        // All source segments unmapped cleanly: map onto destinations in LIFO tail order.
        let src_targets: Vec<DualSlotTarget> = self.sources.iter().map(|s| s.target).collect();
        let src_indices: Vec<usize> = src_targets.iter().map(|t| t.index).collect();
        self.sources.reverse();
        let dst_pending: Vec<PendingMap> = self
            .sources
            .into_iter()
            .zip(self.destinations.iter())
            .map(|(src, dst)| PendingMap {
                index: dst.index,
                bytes: src.target.bytes,
                backing: src.backing,
                reservation: src.reservation,
            })
            .collect();

        match map_targets_in_context(
            self.device,
            self.kernel_address,
            self.rw_address,
            &self.access,
            driver,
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
                // Roll back by restoring every unconsumed handle onto its original source slot
                // outside the mapping mutex so handles are never silently dropped.
                restored.reverse();
                let src_pending: Vec<PendingMap> = restored
                    .into_iter()
                    .zip(src_targets.iter())
                    .map(|(entry, src)| PendingMap {
                        index: src.index,
                        bytes: entry.bytes,
                        backing: entry.backing,
                        reservation: entry.reservation,
                    })
                    .collect();
                let remapped_src = map_targets_in_context(
                    self.device,
                    self.kernel_address,
                    self.rw_address,
                    &self.access,
                    driver,
                    &src_targets,
                    src_pending,
                )
                .unwrap_or_else(|_| Vec::new());
                DualMoveOutcome {
                    kind: DualMoveOutcomeKind::RolledBack {
                        src_indices,
                        dst_indices,
                        remapped_src,
                        error,
                    },
                }
            }
        }
    }
}

impl DualMapParkedPlan {
    /// Maps the extracted parked physical handles onto their reserved destination slots outside
    /// any [`DualMapping`] mutex, unwinding cleanly on failure.
    pub fn execute(self) -> DualMapParkedOutcome {
        if self.selected.is_empty() {
            return DualMapParkedOutcome {
                kind: DualMapParkedOutcomeKind::Mapped(DualMappedBatch { staged: Vec::new() }),
            };
        }
        let indices: Vec<usize> = self.reservation.slots.iter().map(|s| s.index).collect();
        let context = match PrimaryContext::retain(self.reservation.device) {
            Ok(context) => context,
            Err(error) => {
                return DualMapParkedOutcome {
                    kind: DualMapParkedOutcomeKind::Failed {
                        indices,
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
                        indices,
                        restored: self.selected,
                        error,
                    },
                };
            }
        };
        let driver = match driver() {
            Ok(driver) => driver,
            Err(error) => {
                return DualMapParkedOutcome {
                    kind: DualMapParkedOutcomeKind::Failed {
                        indices,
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
            });
        }

        match map_targets_in_context(
            self.reservation.device,
            self.reservation.kernel_address,
            self.reservation.rw_address,
            &self.reservation.access,
            driver,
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
                            },
                        )
                    })
                    .collect();
                DualMapParkedOutcome {
                    kind: DualMapParkedOutcomeKind::Failed {
                        indices,
                        restored,
                        error,
                    },
                }
            }
        }
    }
}

impl Drop for DualMapping {
    fn drop(&mut self) {
        self.table.view.clear_all();
        if reclaim::discarding() {
            return;
        }
        // Authorize every remaining mapped alias through the permission map before deferring it to
        // the reclaimer. Defer all RW unmaps into `rw_range` (dropped first) and all kernel unmaps
        // + unshared physical handles into `kernel_range` (dropped second), preserving strict FIFO
        // unmap before release and never double-unmapping a half-unmapped slot.
        let plan = self.table.drain_for_drop();
        if let Some(rw_range) = self.rw_range.as_mut() {
            for (addr, len) in plan.rw_unmaps {
                rw_range.defer_unmap(addr, len);
            }
            if plan.rw_leaked {
                rw_range.disarm();
            }
        }
        for (addr, len) in plan.kernel_unmaps {
            self.kernel_range.defer_unmap(addr, len);
        }
        for (backing, reservation) in plan.quarantined {
            reclaim::quarantine((backing, reservation));
        }
        for (backing, reservation) in plan.backings {
            defer_backing(&mut self.kernel_range, backing, reservation);
        }
        if plan.kernel_leaked {
            self.kernel_range.disarm();
        }
    }
}

impl From<&DualMapping> for crate::DeviceRange {
    /// The whole reserved kernel-facing range, mapped segments and guard pages alike, never the
    /// base-private writable alias.
    fn from(mapping: &DualMapping) -> Self {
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

    /// Pure-CPU deterministic concurrency & rollback test for split-phase `DualSlotTable`:
    /// proves an out-of-lock `cuMemUnmap` (`DualUnmapPlan`) holds zero mapping mutex while
    /// executing, hides unmapping slots from `DualView` immediately, refuses overlapping mutations
    /// on the same in-flight slot, allows concurrent disjoint slots to prepare/commit/abort with
    /// zero lock contention, and restores `DualView`, `in_flight`, and `parked` order verbatim on
    /// simulated driver failures.
    #[test]
    fn split_phase_dual_slot_table_runs_unmap_outside_mutex_and_guards_in_flight_slots() {
        use std::sync::{Barrier, Mutex};

        let g = 2usize << 20;
        let device = DeviceId(99);
        let kernel_base = 0x7000_0000_0000_u64;
        let rw_base = 0x7100_0000_0000_u64;
        let (plans, _, _) = compute_dual_layout(
            &[
                (g, SegmentKind::DualReadOnly),
                (g, SegmentKind::DualReadOnly),
                (g, SegmentKind::Guard),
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

        // Populate mapped segments 0, 1 (DualReadOnly) and 3 (ReadWrite) using synthetic zero-raw
        // handles (never invoke `cuMemRelease` on drop) with real `PermissionMap` regions.
        let synthetic_backing = || {
            // SAFETY: raw handle `0` is a drop no-op in `OwnedAllocationHandle`.
            SegmentBacking::Owned(Arc::new(unsafe { OwnedAllocationHandle::from_raw(0) }))
        };
        let mut initial_staged = Vec::new();
        for (order, idx) in [0usize, 1, 3].into_iter().enumerate() {
            let target = table.validate_map_slot(idx, None).unwrap();
            table.segments[idx].in_flight = true;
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
            initial_staged.push(StagedMap {
                order,
                index: idx,
                kernel_offset: target.kernel_offset,
                kernel_addr,
                rw_target: target.rw_target,
                bytes: target.bytes,
                protection: target.protection,
                kernel_region,
                rw_region,
                backing: synthetic_backing(),
                reservation: None,
            });
        }
        table.commit_mapped(DualMappedBatch {
            staged: initial_staged,
        });
        let view = table.view.clone();
        assert!(view.is_mapped(0) && view.is_mapped(1) && view.is_mapped(3) && !view.is_mapped(4));

        // Thread A prepares an out-of-lock unmap on slots `[0, 1]`, drops the mutex, and pauses
        // on `in_driver` to simulate a long `cuMemUnmap` syscall outside the mutex.
        let shared = Arc::new(Mutex::new(table));
        let in_driver = Arc::new(Barrier::new(2));
        let finish_driver = Arc::new(Barrier::new(2));

        let shared_a = Arc::clone(&shared);
        let in_driver_a = Arc::clone(&in_driver);
        let finish_driver_a = Arc::clone(&finish_driver);
        let worker_a = std::thread::spawn(move || {
            let plan = shared_a
                .lock()
                .unwrap()
                .prepare_unmap_release(&[0, 1])
                .unwrap();
            assert_eq!(plan.authorized, vec![0, 1]);
            assert_eq!(plan.rw_spans.len(), 2);
            assert_eq!(plan.kernel_spans.len(), 2);
            // Mutex is NOT held here while simulated slow `cuMemUnmap` runs.
            in_driver_a.wait();
            finish_driver_a.wait();
            // Simulate a driver refusal touching neither alias: commit must restore `DualView`
            // and clear `in_flight` without detaching handles.
            let refused = DualUnmapOutcome {
                authorized: plan.authorized,
                needs_rw: plan.needs_rw,
                needs_kernel: plan.needs_kernel,
                rw_unmapped: vec![false, false],
                kernel_unmapped: vec![false, false],
                check_result: plan.check_result,
                unmap_result: Err(Error::invalid("simulated cuMemUnmap refusal")),
            };
            let (batch, detached) = shared_a.lock().unwrap().commit_unmap_release(refused);
            assert!(detached.is_empty());
            assert!(batch.unmap_result.is_err());
        });

        // Wait until Thread A is inside the simulated out-of-lock `cuMemUnmap`.
        in_driver.wait();

        // Unmapping slots `[0, 1]` are immediately hidden from lock-free `DualView`, while
        // disjoint slot `3` stays visible and `shared` mutex is uncontended.
        assert!(!view.is_mapped(0));
        assert!(!view.is_mapped(1));
        assert!(view.is_mapped(3));

        {
            let mut guard = shared
                .try_lock()
                .expect("mapping mutex must not be held during out-of-lock cuMemUnmap");
            // Overlapping mutations on in-flight slots `[0, 1]` are refused cleanly.
            assert!(guard.prepare_unmap_release(&[1]).is_err());
            assert!(guard.prepare_map_slots(&[(0, None)]).is_err());
            assert!(guard.prepare_move_range(0, 4, 1).is_err());

            // Disjoint slot `4` reserves and aborts cleanly while `[0, 1]` remain in-flight.
            let res4 = guard.prepare_map_slots(&[(4, None)]).unwrap();
            assert!(guard.prepare_map_slots(&[(4, None)]).is_err());
            guard.abort_mapped(res4.into_abort());
            assert!(guard.prepare_map_slots(&[(4, None)]).is_ok());
            guard.abort_mapped(DualMapAbort { indices: vec![4] });
        }

        finish_driver.wait();
        worker_a.join().unwrap();

        // After simulated refusal rollback, `[0, 1]` are restored in `DualView` and not in-flight.
        assert!(view.is_mapped(0) && view.is_mapped(1));

        // Now complete a successful split-phase park of `[0, 1]` and verify `prepare_map_parked`
        // rollback restores `parked` order and clears `in_flight` cleanly.
        let park_plan = shared.lock().unwrap().prepare_unmap_park(0, 2).unwrap();
        let park_ok = DualUnmapOutcome {
            authorized: park_plan.authorized,
            needs_rw: park_plan.needs_rw,
            needs_kernel: park_plan.needs_kernel,
            rw_unmapped: vec![true, true],
            kernel_unmapped: vec![true, true],
            check_result: park_plan.check_result,
            unmap_result: Ok(()),
        };
        let park_commit = shared
            .lock()
            .unwrap()
            .commit_unmap_park(park_ok, false, false);
        park_commit.result.unwrap();
        assert!(park_commit.orphaned.items.is_empty());
        assert!(park_commit.detached_indices.is_empty());
        assert!(park_commit.intact_indices.is_empty());
        assert_eq!(shared.lock().unwrap().parked.len(), 2);
        assert!(!view.is_mapped(0) && !view.is_mapped(1));

        let map_parked = shared.lock().unwrap().prepare_map_parked(4, &[1]).unwrap();
        assert_eq!(shared.lock().unwrap().parked.len(), 1);
        let failed_map = DualMapParkedOutcome {
            kind: DualMapParkedOutcomeKind::Failed {
                indices: map_parked
                    .reservation
                    .slots
                    .iter()
                    .map(|s| s.index)
                    .collect(),
                restored: map_parked.selected,
                error: Error::invalid("simulated cuMemMap failure"),
            },
        };
        assert!(
            shared
                .lock()
                .unwrap()
                .commit_map_parked(failed_map)
                .is_err()
        );
        assert_eq!(shared.lock().unwrap().parked.len(), 2);
        assert!(!shared.lock().unwrap().segments[4].in_flight);

        // Clean up remaining `PermissionMap` regions so global `PERMISSIONS` stays spotless.
        let rel3 = shared.lock().unwrap().prepare_unmap_release(&[3]).unwrap();
        let ok3 = DualUnmapOutcome {
            authorized: rel3.authorized,
            needs_rw: rel3.needs_rw,
            needs_kernel: rel3.needs_kernel,
            rw_unmapped: vec![false],
            kernel_unmapped: vec![true],
            check_result: rel3.check_result,
            unmap_result: Ok(()),
        };
        let (_b3, d3) = shared.lock().unwrap().commit_unmap_release(ok3);
        assert_eq!(d3, vec![3]);
        if let Some(guard_region) = shared.lock().unwrap().segments[2].kernel_region.take() {
            guard_region.release_owned().unwrap();
        }
    }

    fn make_synthetic_dual_table(device: DeviceId, mapped_indices: &[usize]) -> DualSlotTable {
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
            table.segments[idx].in_flight = true;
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
            });
        }
        table.commit_mapped(DualMappedBatch { staged });
        table
    }

    /// Regression for Defect 3: a half-unmapped `DualReadOnly` slot (`rw` unmapped + `kernel`
    /// failed, or `kernel` unmapped + `rw` failed) must reject park/move, emit ONLY the remaining
    /// mapped alias on retry `prepare_unmap_release` (zero duplicate `cuMemUnmap`) and detach its
    /// backing cleanly on retry, and emit ONLY the remaining mapped alias in `drain_for_drop`
    /// (zero duplicate `cuMemUnmap` on `DualMapping::drop`).
    #[test]
    fn half_unmapped_dual_slot_recovers_on_retry_and_drops_without_duplicate_unmap() {
        let mut table = make_synthetic_dual_table(DeviceId(101), &[0, 1, 2]);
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
        let (batch, detached) = table.commit_unmap_release(half);
        assert!(batch.unmap_result.is_err());
        assert!(detached.is_empty());

        // All three half-unmapped slots stay hidden in `DualView`, retain `backing`, track exact
        // per-alias flags, and reject park/move.
        assert!(!view.is_mapped(0) && !view.is_mapped(1) && !view.is_mapped(2));
        assert!(table.segments[0].backing.is_some());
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
        let (retry_batch, retry_detached) = table.commit_unmap_release(retry_ok);
        assert!(retry_batch.unmap_result.is_ok());
        assert_eq!(retry_detached, vec![0, 1]);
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

    /// Regression for Defect 1: `commit_unmap_park` reports exact `detached_indices` and
    /// `intact_indices` on both full refusal and partial unmap failure (including a half-unmapped
    /// slot that is neither detached nor intact), keeping `DualView` and `parked` in exact sync.
    #[test]
    fn commit_unmap_park_reports_exact_detached_and_intact_slots_on_partial_and_full_failure() {
        let mut table = make_synthetic_dual_table(DeviceId(102), &[0, 1, 2]);
        let view = table.view.clone();

        // Full refusal: all 3 slots stay intact, 0 detached, `DualView` restored for all 3.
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
        assert!(full_refused.result.is_err());
        assert!(full_refused.detached_indices.is_empty());
        assert!(full_refused.orphaned.items.is_empty());
        assert_eq!(full_refused.intact_indices, vec![0, 1, 2]);
        assert!(view.is_mapped(0) && view.is_mapped(1) && view.is_mapped(2));

        // Partial failure: slot 0 fully unmapped (detached + orphaned), slot 1 untouched (intact),
        // slot 2 half-unmapped (rw unmapped only -> hidden, neither detached nor intact).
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
        assert!(partial.result.is_err());
        assert_eq!(partial.detached_indices, vec![0]);
        assert_eq!(partial.orphaned.items.len(), 1);
        assert_eq!(partial.intact_indices, vec![1]);
        assert!(table.parked.is_empty());
        assert!(!view.is_mapped(0) && view.is_mapped(1) && !view.is_mapped(2));
        assert!(table.segments[0].backing.is_none());
        assert!(table.segments[1].is_fully_mapped());
        assert!(table.segments[2].backing.is_some() && !table.segments[2].is_fully_mapped());

        let _ = table.drain_for_drop();
    }

    /// Regression for Defect 2: `commit_move_range` returns exact `cleared_src` and `intact_src`
    /// across `RestoreIntact`, `UnmapFailed` (detached + intact + half-unmapped), successful
    /// `RolledBack`, and failed `RolledBack` (`remapped_src` empty).
    #[test]
    fn commit_move_range_reports_exact_cleared_and_intact_src_across_restore_unmap_and_rollback() {
        let mut table = make_synthetic_dual_table(DeviceId(103), &[0, 1, 2]);
        let view = table.view.clone();

        // 1. RestoreIntact: all 3 sources intact, 0 cleared, `DualView` restored.
        let plan = table.prepare_move_range(0, 4, 3).unwrap();
        let dst_indices: Vec<usize> = plan.destinations.iter().map(|d| d.index).collect();
        let restore = table.commit_move_range(DualMoveOutcome {
            kind: DualMoveOutcomeKind::RestoreIntact {
                sources: plan.sources,
                dst_indices,
                error: Error::invalid("context enter failed"),
            },
        });
        assert!(restore.result.is_err());
        assert!(restore.cleared_src.is_empty());
        assert_eq!(restore.intact_src, vec![0, 1, 2]);
        assert!(view.is_mapped(0) && view.is_mapped(1) && view.is_mapped(2));

        // 2. RolledBack (successful remap): all 3 sources remapped cleanly -> `intact_src = [0, 1, 2]`,
        // `cleared_src = []`.
        let plan = table.prepare_move_range(0, 4, 3).unwrap();
        let dst_indices: Vec<usize> = plan.destinations.iter().map(|d| d.index).collect();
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
            });
        }
        let rb_ok = table.commit_move_range(DualMoveOutcome {
            kind: DualMoveOutcomeKind::RolledBack {
                src_indices,
                dst_indices,
                remapped_src: remapped,
                error: Error::invalid("dst map failed, rollback succeeded"),
            },
        });
        assert!(rb_ok.result.is_err());
        assert!(rb_ok.cleared_src.is_empty());
        assert_eq!(rb_ok.intact_src, vec![0, 1, 2]);
        assert!(view.is_mapped(0) && view.is_mapped(1) && view.is_mapped(2));

        // 3. UnmapFailed: slot 0 detached (`cleared_src = [0]`), slot 1 intact (`intact_src = [1]`),
        // slot 2 half-unmapped (`rw_mapped = false, kernel_mapped = true`, hidden & retryable).
        let plan = table.prepare_move_range(0, 4, 3).unwrap();
        let dst_indices: Vec<usize> = plan.destinations.iter().map(|d| d.index).collect();
        let mut iter = plan.sources.into_iter();
        let mut s0 = iter.next().unwrap();
        let s1 = iter.next().unwrap();
        let mut s2 = iter.next().unwrap();
        // Release `PermissionMap` regions for aliases simulated as unmapped.
        s0.rw_region.take().unwrap().release_owned().unwrap();
        s0.kernel_region.take().unwrap().release_owned().unwrap();
        s2.rw_region.take().unwrap().release_owned().unwrap();
        let unmap_fail = table.commit_move_range(DualMoveOutcome {
            kind: DualMoveOutcomeKind::UnmapFailed {
                cleared_src: vec![s0.target.index],
                surviving: vec![(s1, true, true), (s2, true, false)],
                dst_indices,
                error: Error::invalid("partial unmap during move"),
            },
        });
        assert!(unmap_fail.result.is_err());
        assert_eq!(unmap_fail.cleared_src, vec![0]);
        assert_eq!(unmap_fail.intact_src, vec![1]);
        assert!(!view.is_mapped(0) && view.is_mapped(1) && !view.is_mapped(2));
        assert!(table.segments[0].backing.is_none());
        assert!(table.segments[1].is_fully_mapped());
        assert!(table.segments[2].kernel_mapped && !table.segments[2].rw_mapped);

        // 4. RolledBack (failed remap, `remapped_src` empty): slot 1 becomes cleared (`cleared_src = [1]`,
        // `intact_src = []`, `in_flight` cleared).
        let plan = table.prepare_move_range(1, 5, 1).unwrap();
        let dst_indices: Vec<usize> = plan.destinations.iter().map(|d| d.index).collect();
        let src_indices: Vec<usize> = plan.sources.iter().map(|s| s.target.index).collect();
        for mut src in plan.sources {
            src.rw_region.take().unwrap().release_owned().unwrap();
            src.kernel_region.take().unwrap().release_owned().unwrap();
        }
        let rb_fail = table.commit_move_range(DualMoveOutcome {
            kind: DualMoveOutcomeKind::RolledBack {
                src_indices,
                dst_indices,
                remapped_src: Vec::new(),
                error: Error::invalid("dst map and rollback remap both failed"),
            },
        });
        assert!(rb_fail.result.is_err());
        assert_eq!(rb_fail.cleared_src, vec![1]);
        assert!(rb_fail.intact_src.is_empty());
        assert!(!view.is_mapped(1) && table.segments[1].backing.is_none());
        assert!(!table.segments[1].in_flight && !table.segments[5].in_flight);

        let _ = table.drain_for_drop();
    }

    #[test]
    fn execute_unmap_spans_runs_per_segment_without_coalescing_and_tracks_partial_errors() {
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
        let (result, rw_unmapped, kernel_unmapped) =
            execute_unmap_spans_with(4, rw_spans, kernel_spans, |addr, bytes| {
                observed.push((addr, bytes));
                if addr == 0x1_2000 {
                    Err(Error::invalid("injected segment unmap error"))
                } else {
                    Ok(())
                }
            });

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
        let unmapper = std::thread::spawn(move || {
            execute_unmap_spans_with(1, vec![(0x1000, 0x1000, 0)], Vec::new(), |_addr, _bytes| {
                enter_bg.wait();
                leave_bg.wait();
                Ok(())
            })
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
            let _hold =
                crate::driver_gate::GroupHold::enter(crate::driver_gate::GroupMode::GraphSubmit);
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
        let stress_bg = std::thread::spawn(move || {
            start_bg.wait();
            for _ in 0..32 {
                let spans: Vec<(u64, usize, usize)> = (0..8)
                    .map(|i| (0x10_0000 + (i as u64) * 0x1000, 0x1000, i))
                    .collect();
                let (res, _, kern) = execute_unmap_spans_with(8, Vec::new(), spans, |_, _| Ok(()));
                assert!(res.is_ok());
                assert!(kern.iter().all(|&done| done));
            }
        });
        start.wait();
        for _ in 0..32 {
            let _hold =
                crate::driver_gate::GroupHold::enter(crate::driver_gate::GroupMode::GraphSubmit);
        }
        stress_bg
            .join()
            .expect("concurrent VMM unmap stress must succeed");
    }
}
