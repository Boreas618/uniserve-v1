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
use super::release::{
    ReleasedItem, ReleasedSegments, SET_ACCESS_CHUNK_BYTES, UNMAP_CHUNK_BYTES,
    coalesce_access_runs, coalesce_unmap_runs_indexed, defer_backing,
};
use crate::driver::{Driver, driver};
use crate::regions::Region;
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

/// One segment's immutable layout and atomically updated mapped byte length inside a [`DualView`].
struct DualViewSegment {
    kernel_offset: usize,
    rw_offset: Option<usize>,
    reserved: usize,
    kind: SegmentKind,
    /// Currently mapped byte count (`0` when unmapped; `1..=reserved` when mapped).
    /// Stored with `Release` after `cuMemMap` + `cuMemSetAccess` commit, and cleared to `0`
    /// before `cuMemUnmap` runs.
    mapped: AtomicUsize,
}

/// Shared lock-free geometry and residency table read by both [`DualMapping`] and [`DualView`].
struct DualViewInner {
    rw_address: Option<u64>,
    segments: Box<[DualViewSegment]>,
}

impl DualViewInner {
    fn from_plans(rw_address: Option<u64>, plans: &[DualSegmentPlan]) -> Self {
        let segments = plans
            .iter()
            .map(|plan| DualViewSegment {
                kernel_offset: plan.kernel_offset,
                rw_offset: plan.rw_offset,
                reserved: plan.reserved,
                kind: plan.kind,
                mapped: AtomicUsize::new(0),
            })
            .collect::<Vec<_>>()
            .into_boxed_slice();
        Self {
            rw_address,
            segments,
        }
    }

    fn set_mapped(&self, index: usize, bytes: usize) {
        if let Some(seg) = self.segments.get(index) {
            seg.mapped.store(bytes, Ordering::Release);
        }
    }

    fn clear_all(&self) {
        for seg in &self.segments {
            seg.mapped.store(0, Ordering::Release);
        }
    }

    fn is_mapped(&self, index: usize) -> bool {
        self.segments
            .get(index)
            .is_some_and(|seg| seg.mapped.load(Ordering::Acquire) > 0)
    }

    /// Pure lock-free span resolver translating `[kernel_offset, kernel_offset + bytes)` into an
    /// `rw_range` offset and length, verifying every touched segment is a mapped
    /// [`SegmentKind::DualReadOnly`] segment contiguous in both `kernel_range` and `rw_range`.
    fn resolve_write_span_offsets(&self, kernel_offset: u64, bytes: u64) -> Result<(u64, usize)> {
        let end = kernel_offset
            .checked_add(bytes)
            .ok_or_else(|| Error::invalid("write span offset overflows"))?;
        let len = usize::try_from(bytes)
            .map_err(|_| Error::invalid("write span larger than address space"))?;

        // `segments` is strictly sorted and contiguous by ascending `kernel_offset` (`reserved > 0`),
        // so binary search locates the unique segment covering `kernel_offset` in O(log N).
        let idx = self.segments.partition_point(|seg| {
            (seg.kernel_offset as u64).saturating_add(seg.reserved as u64) <= kernel_offset
        });
        let start_idx = (idx < self.segments.len()
            && kernel_offset >= self.segments[idx].kernel_offset as u64
            && kernel_offset
                < (self.segments[idx].kernel_offset as u64)
                    .saturating_add(self.segments[idx].reserved as u64))
        .then_some(idx)
        .ok_or_else(|| {
            Error::invalid(format!(
                "kernel offset {kernel_offset:#x} lies outside the dual mapping"
            ))
        })?;

        let first = &self.segments[start_idx];
        if first.kind != SegmentKind::DualReadOnly {
            return Err(Error::invalid(format!(
                "segment {start_idx} has role {:?}, not DualReadOnly",
                first.kind
            )));
        }
        let first_mapped = first.mapped.load(Ordering::Acquire);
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
        for (idx, seg) in self.segments.iter().enumerate().skip(start_idx + 1) {
            if seg.kind != SegmentKind::DualReadOnly {
                return Err(Error::invalid(format!(
                    "write span crosses non-DualReadOnly segment {idx} ({:?})",
                    seg.kind
                )));
            }
            let seg_mapped = seg.mapped.load(Ordering::Acquire);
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
    /// `owner`.
    ///
    /// # Safety
    ///
    /// `owner` must keep the parent [`DualMapping`] alive for at least as long as any clone of
    /// `owner` exists.
    unsafe fn write_lease_at_with<T: Any + Send + Sync>(
        &self,
        owner: Arc<T>,
        kernel_offset: u64,
        bytes: u64,
    ) -> Result<Lease<ReadWrite>> {
        let rw_base = self
            .rw_address
            .ok_or_else(|| Error::invalid("dual mapping holds no write alias"))?;
        let (rw_offset, len) = self.resolve_write_span_offsets(kernel_offset, bytes)?;
        let range = DeviceRange::new(DevicePtr::from_address(rw_base + rw_offset), len);
        // SAFETY: `range` lies inside mapped contiguous `DualReadOnly` segments of `rw_range`,
        // and `owner` keeps the backing `DualMapping` alive for every clone of this lease.
        Ok(unsafe { Lease::<ReadWrite>::new_read_write(owner, range) })
    }
}

/// Lock-free read view of a [`DualMapping`]'s immutable VA geometry and atomically updated
/// per-segment residency.
///
/// Allows foreground workers to resolve base-private [`Lease<ReadWrite>`] write aliases and query
/// [`Self::is_mapped`] without acquiring the mutex guarding background VMM driver mutations.
#[derive(Clone)]
pub struct DualView {
    inner: Arc<DualViewInner>,
}

impl DualView {
    /// Whether segment `index` currently has physical storage mapped.
    pub fn is_mapped(&self, index: usize) -> bool {
        self.inner.is_mapped(index)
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
        // SAFETY: forwarded from caller.
        unsafe { self.inner.write_lease_at_with(owner, kernel_offset, bytes) }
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

/// Unmapped physical segment parked in [`DualMapping`]'s shared free pool for zero-allocation
/// on-demand mapping (`map_parked_indices`) or migration without HBM churn.
struct ParkedSegment {
    bytes: usize,
    backing: SegmentBacking,
    reservation: Option<crate::private::PrivateReservation>,
}

/// Input entry to the unified transactional batch mapping core.
struct PendingMap {
    index: usize,
    bytes: usize,
    backing: SegmentBacking,
    reservation: Option<crate::private::PrivateReservation>,
}

/// One coalesced contiguous run of segments targeted by [`DualMapping::protect_segments`].
struct ProtectRun {
    offset: usize,
    bytes: usize,
    members: Vec<(usize, usize, usize, Protection)>,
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
/// coalesced access grants before committing into `DualMapping::segments`.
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
    device: DeviceId,
    kernel_address: u64,
    kernel_bytes: usize,
    rw_address: Option<u64>,
    /// Devices granted access to `kernel_range` (`device` first).
    access: Vec<DeviceId>,
    /// Lock-free geometry and per-segment mapped-byte table kept in exact sync with `segments`.
    view: Arc<DualViewInner>,
    segments: Vec<DualSegment>,
    /// Unmapped physical handles parked in the shared free pool (zero VA mapping cost; `front`
    /// serves low-ordinal `ImmutableArena` slots and `back` serves high-ordinal `MutableArena`).
    parked: VecDeque<ParkedSegment>,
    // Declared in exact drop order: `DualMapping::drop` populates both ranges, then `rw_range`
    // drops first (queuing RW unmaps + address free) and `kernel_range` drops last (queuing RO/RW
    // unmaps + address free + physical handle releases after both aliases are unmapped).
    rw_range: Option<VirtualRange>,
    kernel_range: VirtualRange,
}

impl DualMapping {
    /// The minimum granularity of segments in a [`DualMapping`] on `device` (2 MiB on GB200).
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

        let view = Arc::new(DualViewInner::from_plans(rw_address, &plans));
        let mut segments: Vec<DualSegment> = Vec::with_capacity(plans.len());
        for plan in plans {
            let kernel_region = if plan.kind == SegmentKind::Guard {
                match Region::map(
                    device,
                    kernel_address + plan.kernel_offset as u64,
                    plan.reserved,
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
                backing: None,
                reservation: None,
                kernel_region,
                rw_region: None,
            });
        }

        Ok(Self {
            device,
            kernel_address,
            kernel_bytes,
            rw_address,
            access: devices,
            view,
            segments,
            parked: VecDeque::new(),
            rw_range,
            kernel_range,
        })
    }

    /// Lock-free read view of this mapping's immutable VA geometry and atomic per-segment
    /// residency, allowing foreground callers to resolve [`Lease<ReadWrite>`] and [`Self::is_mapped`]
    /// without blocking behind VMM driver calls.
    pub fn view(&self) -> DualView {
        DualView {
            inner: Arc::clone(&self.view),
        }
    }

    /// The device owning this mapping.
    pub fn device(&self) -> DeviceId {
        self.device
    }

    /// Base virtual address of the kernel-facing contiguous reservation.
    pub fn kernel_address(&self) -> u64 {
        self.kernel_address
    }

    /// Total reserved length in bytes of the kernel-facing VA range (including guard holes).
    pub fn kernel_len(&self) -> usize {
        self.kernel_bytes
    }

    /// Number of segments in this mapping (including [`SegmentKind::Guard`] segments).
    pub fn segments(&self) -> usize {
        self.segments.len()
    }

    /// Byte offset of segment `index` within `kernel_range`.
    pub fn segment_offset(&self, index: usize) -> Option<usize> {
        self.segments.get(index).map(|seg| seg.kernel_offset)
    }

    /// Current byte length of segment `index` (mapped length when mapped, reserved length when
    /// unmapped).
    pub fn segment_len(&self, index: usize) -> Option<usize> {
        self.segments.get(index).map(|seg| seg.mapped)
    }

    /// Reserved byte length of segment `index`.
    pub fn segment_reserved(&self, index: usize) -> Option<usize> {
        self.segments.get(index).map(|seg| seg.reserved)
    }

    /// Access role of segment `index`.
    pub fn segment_kind(&self, index: usize) -> Option<SegmentKind> {
        self.segments.get(index).map(|seg| seg.kind)
    }

    /// Kernel-facing virtual address of segment `index`.
    pub fn segment_kernel_address(&self, index: usize) -> Option<u64> {
        self.segments
            .get(index)
            .map(|seg| self.kernel_address + seg.kernel_offset as u64)
    }

    /// Whether segment `index` currently has physical storage mapped.
    pub fn is_mapped(&self, index: usize) -> bool {
        self.segments
            .get(index)
            .is_some_and(|seg| seg.backing.is_some())
    }

    /// Exact sum of physical bytes currently mapped across all segments (zero estimation).
    pub fn mapped_bytes(&self) -> usize {
        self.segments
            .iter()
            .filter(|seg| seg.backing.is_some())
            .map(|seg| seg.mapped)
            .sum()
    }

    /// Number of unmapped physical segments currently parked in the shared free pool.
    pub fn parked_count(&self) -> usize {
        self.parked.len()
    }

    /// The fabric handle exported by segment `index` when created here on a fabric-capable device.
    pub fn fabric_handle(&self, index: usize) -> Option<[u8; 64]> {
        match self.segments.get(index)?.backing.as_ref()? {
            SegmentBacking::Created(created) => created.fabric_handle(),
            SegmentBacking::Slabs(slabs) if slabs.len() == 1 => slabs[0].fabric_handle(),
            SegmentBacking::Owned(_) | SegmentBacking::Slabs(_) => None,
        }
    }

    /// Shared ownership of the [`PhysicalAllocation`] created for segment `index`, if any.
    pub fn allocation(&self, index: usize) -> Option<Arc<PhysicalAllocation>> {
        match self.segments.get(index)?.backing.as_ref()? {
            SegmentBacking::Created(created) => Some(Arc::clone(created)),
            SegmentBacking::Slabs(slabs) if slabs.len() == 1 => Some(Arc::clone(&slabs[0])),
            SegmentBacking::Owned(_) | SegmentBacking::Slabs(_) => None,
        }
    }

    /// Maps a batch of `(index, slabs)` entries in one context entry, coalescing contiguous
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
        let mut pending = Vec::with_capacity(entries.len());
        for (index, slabs) in entries {
            let bytes = self.require_unmapped_mappable(*index)?;
            let meta: Vec<(DeviceId, usize, bool)> = slabs
                .iter()
                .map(|alloc| (alloc.device(), alloc.len(), alloc.raw_handle().is_some()))
                .collect();
            validate_slab_spans(self.device, bytes, &meta)?;
            pending.push(PendingMap {
                index: *index,
                bytes,
                backing: SegmentBacking::Slabs(slabs.clone()),
                reservation: None,
            });
        }
        let context = PrimaryContext::retain(self.device)?;
        let _guard = context.enter()?;
        let driver = driver()?;
        self.map_segments_in_context(driver, pending)
            .map_err(|(error, _restored)| error)
    }

    /// Creates exportable physical storage for segment `index`, maps its single handle into
    /// `kernel_range` (and into `rw_range` if [`SegmentKind::DualReadOnly`]), and returns its
    /// POSIX descriptor for retention by a Storage Server.
    ///
    /// # Errors
    ///
    /// Fails when `index` is out of range, is a [`SegmentKind::Guard`] hole, is already mapped,
    /// or the driver refuses.
    pub fn create_segment(&mut self, index: usize) -> Result<OwnedFd> {
        let bytes = self.require_unmapped_mappable(index)?;
        let (created, descriptor) = PhysicalAllocation::create(self.device, bytes)?;
        let context = PrimaryContext::retain(self.device)?;
        let _guard = context.enter()?;
        let driver = driver()?;
        self.map_segments_in_context(
            driver,
            vec![PendingMap {
                index,
                bytes,
                backing: SegmentBacking::Created(Arc::new(created)),
                reservation: None,
            }],
        )
        .map_err(|(error, _)| error)?;
        Ok(descriptor)
    }

    /// Creates process-local (non-exported) physical storage for segment `index` and maps it.
    /// Consumes no POSIX file descriptor.
    pub fn create_segment_local(&mut self, index: usize) -> Result<()> {
        let bytes = self.require_unmapped_mappable(index)?;
        self.create_segment_within(index, bytes)
    }

    /// Creates `bytes` of process-local physical storage at the start of segment `index` (leaving
    /// `[bytes, reserved)` unmapped), mirroring [`super::SegmentedMapping::create_within`].
    pub fn create_segment_within(&mut self, index: usize, bytes: usize) -> Result<()> {
        let reserved = self.require_unmapped_mappable(index)?;
        let granularity = HandleType::Descriptor.granularity(self.device)?;
        if bytes == 0 || !bytes.is_multiple_of(granularity) || bytes > reserved {
            return Err(Error::invalid(format!(
                "segment {index} of {reserved} bytes cannot hold {bytes} bytes in multiples of \
                 the {granularity}-byte granularity"
            )));
        }
        let reservation = crate::private::reserve(
            self.device,
            bytes as u64,
            crate::private::NvmlPresence::Counted,
        )?;
        let _window = crate::private::lock_device_window(self.device);
        let context = PrimaryContext::retain(self.device)?;
        let _guard = context.enter()?;
        let driver = driver()?;
        let handle = create_local_allocation(self.device, bytes)?;
        reservation.mark_nvml_live();
        self.map_segments_in_context(
            driver,
            vec![PendingMap {
                index,
                bytes,
                backing: SegmentBacking::Owned(Arc::new(handle)),
                reservation: Some(reservation),
            }],
        )
        .map_err(|(error, _)| error)
    }

    /// Maps every `(index, descriptor)` in `imports` in one context entry, using parallel
    /// descriptor import for large pools and coalescing contiguous `cuMemSetAccess` grants on both
    /// `kernel_range` and `rw_range`.
    ///
    /// Transactionally imports every descriptor before mapping any segment and unwinds all partial
    /// mappings if any map or grant step fails.
    pub fn import_segments(&mut self, imports: &[(usize, &OwnedFd)]) -> Result<()> {
        if imports.is_empty() {
            return Ok(());
        }
        let mut validated = Vec::with_capacity(imports.len());
        for &(index, descriptor) in imports {
            let bytes = self.require_unmapped_mappable(index)?;
            validated.push((index, bytes, descriptor));
        }
        let mut sorted_indices: Vec<usize> = validated.iter().map(|&(idx, _, _)| idx).collect();
        sorted_indices.sort_unstable();
        if let Some(dup) = sorted_indices.windows(2).find(|pair| pair[0] == pair[1]) {
            return Err(Error::invalid(format!(
                "duplicate segment index {} in import_segments",
                dup[0]
            )));
        }

        let context = PrimaryContext::retain(self.device)?;
        let _guard = context.enter()?;
        let driver = driver()?;

        let descriptors: Vec<&OwnedFd> = validated.iter().map(|&(_, _, d)| d).collect();
        let workers = default_import_workers(descriptors.len());
        let imported = import_descriptors(self.device, &descriptors, workers)?;

        let pending = validated
            .into_iter()
            .zip(imported)
            .map(|((index, bytes, _), owned)| PendingMap {
                index,
                bytes,
                backing: SegmentBacking::Owned(Arc::new(owned)),
                reservation: None,
            })
            .collect();

        self.map_segments_in_context(driver, pending)
            .map_err(|(error, _)| error)
    }

    /// Unmaps segment `index` from `kernel_range` (and `rw_range` if [`SegmentKind::DualReadOnly`])
    /// and synchronously releases its physical handle if unshared.
    pub fn release_segment(&mut self, index: usize) -> Result<()> {
        self.release_segments(&[index])
    }

    /// Unmaps every mapped segment in `indices` in one context entry using coalesced
    /// `cuMemUnmap` calls per alias and releases their physical handles synchronously. Unmapped or
    /// [`SegmentKind::Guard`] segments in `indices` are no-ops once bounds are checked.
    pub fn release_segments(&mut self, indices: &[usize]) -> Result<()> {
        self.take_release_segments(indices)?.release()
    }

    /// Unmaps every mapped segment in `indices` in one context entry using coalesced
    /// `cuMemUnmap` calls per alias and returns their detached physical handles in a
    /// [`ReleasedSegments`] batch so callers can run `cuMemRelease` outside the mapping mutex.
    /// Unmapped or [`SegmentKind::Guard`] segments in `indices` are no-ops once bounds are
    /// checked.
    ///
    /// Authorizes every segment against `PermissionMap` before any driver unmap runs, and commits
    /// permission-map removal and backing detachment strictly for segments whose `cuMemUnmap`
    /// actually succeeded.
    pub fn take_release_segments(&mut self, indices: &[usize]) -> Result<ReleasedSegments> {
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
            return Ok(ReleasedSegments::empty(self.device));
        }

        let context = PrimaryContext::retain(self.device)?;
        let _guard = context.enter()?;
        let driver = driver()?;

        // Check permission-map eligibility per segment before unmapping any alias; a refused
        // segment stays untouched without requiring rollback.
        let mut result = Ok(());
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
                Err(error) => result = result.and(Err(error)),
            }
        }
        if authorized.is_empty() {
            return Ok(ReleasedSegments {
                device: self.device,
                unmap_result: result,
                items: Vec::new(),
            });
        }

        let (unmap_res, detached) = self.unmap_authorized_segments(driver, &authorized);
        result = result.and(unmap_res);
        let items = detached
            .into_iter()
            .map(|parked| ReleasedItem::Dual {
                backing: parked.backing,
                reservation: parked.reservation,
            })
            .collect();

        Ok(ReleasedSegments {
            device: self.device,
            unmap_result: result,
            items,
        })
    }

    /// Migrates `count` contiguous mapped segments `[src_start, src_start + count)` directly into
    /// unmapped segments `[dst_start, dst_start + count)` in LIFO tail order using one context
    /// entry, one coalesced `cuMemUnmap` per alias, and one coalesced `cuMemSetAccess` per alias
    /// (zero physical HBM allocation/deallocation churn).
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
        if count == 0 {
            return Ok(());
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
        for k in 0..count {
            let src_idx = src_start + count - 1 - k;
            let dst_idx = dst_start + k;
            let target_bytes = self.require_unmapped_mappable(dst_idx)?;
            let src = &self.segments[src_idx];
            if src.backing.is_none() {
                return Err(Error::invalid(format!("segment {src_idx} is not mapped")));
            }
            if src.mapped != target_bytes {
                return Err(Error::invalid(format!(
                    "cannot move segment {src_idx} ({} bytes) into segment {dst_idx} \
                     ({target_bytes} bytes)",
                    src.mapped
                )));
            }
        }

        let context = PrimaryContext::retain(self.device)?;
        let _guard = context.enter()?;
        let driver = driver()?;

        let mut items = self.unmap_range_backing_in_context(driver, src_start, count)?;
        // Reverse so tail segments move in LIFO stack order (`src_end - 1` -> `dst_start`).
        items.reverse();
        let dst_pending: Vec<PendingMap> = items
            .into_iter()
            .enumerate()
            .map(|(k, parked)| PendingMap {
                index: dst_start + k,
                bytes: parked.bytes,
                backing: parked.backing,
                reservation: parked.reservation,
            })
            .collect();

        if let Err((error, mut restored)) = self.map_segments_in_context(driver, dst_pending) {
            // Roll back by restoring every unconsumed handle onto its original source slot.
            restored.reverse();
            let src_pending: Vec<PendingMap> = restored
                .into_iter()
                .enumerate()
                .map(|(k, entry)| PendingMap {
                    index: src_start + k,
                    bytes: entry.bytes,
                    backing: entry.backing,
                    reservation: entry.reservation,
                })
                .collect();
            let _ = self.map_segments_in_context(driver, src_pending);
            return Err(error);
        }
        Ok(())
    }

    /// Migrates the physical backing of mapped segment `from` directly into unmapped segment `to`
    /// of identical byte length without freeing or reallocating physical GPU memory.
    ///
    /// The caller has drained all device accesses to `from` before calling.
    pub fn move_segment(&mut self, from: usize, to: usize) -> Result<()> {
        self.move_segments_range(from, to, 1)
    }

    /// Unmaps `count` contiguous mapped segments `[start, start + count)` in one context entry
    /// with coalesced `cuMemUnmap` and parks their physical handles in the free pool.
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
        if count == 0 {
            return Ok(());
        }
        let context = PrimaryContext::retain(self.device)?;
        let _guard = context.enter()?;
        let driver = driver()?;

        let mut items = self.unmap_range_backing_in_context(driver, start, count)?;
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
        Ok(())
    }

    /// Extracts the parked physical handles at `parked_indices` (distinct pre-operation indices
    /// into `self.parked`, in exact mapping order) and maps them into contiguous unmapped segments
    /// `[start, start + parked_indices.len())` in one context entry with one coalesced
    /// `cuMemSetAccess` per alias, preserving the relative order of all remaining parked handles.
    ///
    /// On any mapping or access-grant failure, every selected handle is restored to its exact
    /// pre-call position in `self.parked` (`DriverHostStateSync`, `NoHandleLeak`).
    pub fn map_parked_indices(&mut self, start: usize, parked_indices: &[usize]) -> Result<()> {
        let count = parked_indices.len();
        if count == 0 {
            return Ok(());
        }
        let mut seen = vec![false; self.parked.len()];
        for (k, &parked_idx) in parked_indices.iter().enumerate() {
            let dst_idx = start + k;
            let target_bytes = self.require_unmapped_mappable(dst_idx)?;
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
            if got != target_bytes {
                return Err(Error::invalid(format!(
                    "parked segment ({got} bytes) does not match target segment {dst_idx} \
                     ({target_bytes} bytes)"
                )));
            }
        }

        // Acquire driver context before touching `self.parked`.
        let context = PrimaryContext::retain(self.device)?;
        let _guard = context.enter()?;
        let driver = driver()?;

        // Pull selected entries into `pending` while keeping slots indexed by original position so
        // an error restores `self.parked` verbatim in O(parked.len()).
        let mut slots: Vec<Option<ParkedSegment>> = self.parked.drain(..).map(Some).collect();
        let mut pending = Vec::with_capacity(count);
        for (k, &parked_idx) in parked_indices.iter().enumerate() {
            if let Some(parked) = slots[parked_idx].take() {
                pending.push(PendingMap {
                    index: start + k,
                    bytes: parked.bytes,
                    backing: parked.backing,
                    reservation: parked.reservation,
                });
            }
        }

        match self.map_segments_in_context(driver, pending) {
            Ok(()) => {
                for remaining in slots.into_iter().flatten() {
                    self.parked.push_back(remaining);
                }
                Ok(())
            }
            Err((error, restored)) => {
                for (&parked_idx, entry) in parked_indices.iter().zip(restored) {
                    slots[parked_idx] = Some(ParkedSegment {
                        bytes: entry.bytes,
                        backing: entry.backing,
                        reservation: entry.reservation,
                    });
                }
                for parked in slots.into_iter().flatten() {
                    self.parked.push_back(parked);
                }
                Err(error)
            }
        }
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

    /// Changes the kernel-facing access protection of every mapped [`SegmentKind::ReadWrite`]
    /// segment in `indices` in one context entry, authorized through the permission map under
    /// `quiet` and coalescing contiguous mapped runs into a single `cuMemSetAccess` call per run
    /// so freezing/thawing a multi-GiB arena during `"trial"` mode avoids per-segment driver
    /// overhead.
    ///
    /// Validates every index before issuing any driver call: refuses out-of-range, unmapped,
    /// [`SegmentKind::Guard`], and [`SegmentKind::DualReadOnly`] segments. If a later run fails
    /// after earlier runs succeeded, reverts the earlier runs and updates `kernel_protection` for
    /// any segment whose driver protection remains changed.
    pub fn protect_segments(
        &mut self,
        indices: &[usize],
        protection: Protection,
        quiet: &Quiet,
    ) -> Result<()> {
        let mut selected: Vec<(usize, usize, usize, Protection)> =
            Vec::with_capacity(indices.len());
        for &index in indices {
            let Some(seg) = self.segments.get(index) else {
                return Err(Error::invalid(format!("segment {index} does not exist")));
            };
            if seg.kind != SegmentKind::ReadWrite {
                return Err(Error::invalid(format!(
                    "segment {index} has role {:?}: only ReadWrite segments support protect_segments",
                    seg.kind
                )));
            }
            if seg.backing.is_none() {
                return Err(Error::invalid(format!("segment {index} is not mapped")));
            }
            selected.push((seg.kernel_offset, seg.mapped, index, seg.kernel_protection));
        }
        if selected.is_empty() {
            return Ok(());
        }
        selected.sort_unstable_by_key(|&(offset, ..)| offset);
        selected.dedup_by_key(|entry| entry.0);

        let mut runs: Vec<ProtectRun> = Vec::new();
        for &item in &selected {
            let (offset, bytes, _, _) = item;
            match runs.last_mut() {
                Some(run)
                    if run.offset + run.bytes == offset
                        && run
                            .bytes
                            .checked_add(bytes)
                            .is_some_and(|total| total <= SET_ACCESS_CHUNK_BYTES) =>
                {
                    run.bytes += bytes;
                    run.members.push(item);
                }
                _ => runs.push(ProtectRun {
                    offset,
                    bytes,
                    members: vec![item],
                }),
            }
        }

        let regions: Vec<&Region> = selected
            .iter()
            .map(|&(_, _, index, _)| {
                self.segments[index].kernel_region.as_ref().ok_or_else(|| {
                    Error::invalid(format!("mapped segment {index} lacks a permission region"))
                })
            })
            .collect::<Result<Vec<_>>>()?;

        let mut stuck_changed: Vec<(usize, usize)> = Vec::new();
        let rebind_result = Region::rebind_many(&regions, quiet, || {
            let context = PrimaryContext::retain(self.device)?;
            let _guard = context.enter()?;
            for (applied_runs, run) in runs.iter().enumerate() {
                if let Err(error) = grant_devices(
                    self.kernel_address + run.offset as u64,
                    run.bytes,
                    &self.access,
                    protection,
                ) {
                    for applied in &runs[..applied_runs] {
                        for &(seg_off, seg_bytes, idx, old_prot) in &applied.members {
                            if grant_devices(
                                self.kernel_address + seg_off as u64,
                                seg_bytes,
                                &self.access,
                                old_prot,
                            )
                            .is_err()
                            {
                                stuck_changed.push((idx, seg_off));
                            }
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
                        self.kernel_address + offset as u64,
                    ));
                    self.segments[index].kernel_protection = protection;
                }
                Ok(())
            }
            Err(error) => {
                for (index, offset) in stuck_changed {
                    crate::trace::remap(crate::trace::Range::Address(
                        self.kernel_address + offset as u64,
                    ));
                    self.segments[index].kernel_protection = protection;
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
            DevicePtr::from_address(self.kernel_address),
            self.kernel_bytes,
        );
        // SAFETY: `Arc<Self>` keeps `self` and its VA ranges alive until every lease drops.
        unsafe { Lease::new(Arc::clone(self), range) }
    }

    /// Kernel-facing [`Lease`] narrowed to segment `index` (`ReadOnly` for
    /// [`SegmentKind::DualReadOnly`], `ReadWrite` for [`SegmentKind::ReadWrite`]). Refuses
    /// [`SegmentKind::Guard`] and unmapped segments.
    pub fn segment_ro_lease(self: &Arc<Self>, index: usize) -> Result<Lease> {
        let Some(seg) = self.segments.get(index) else {
            return Err(Error::invalid(format!("segment {index} does not exist")));
        };
        if seg.kind == SegmentKind::Guard {
            return Err(Error::invalid(format!(
                "segment {index} is a Guard hole and cannot be leased"
            )));
        }
        if seg.backing.is_none() {
            return Err(Error::invalid(format!("segment {index} is not mapped")));
        }
        let range = DeviceRange::new(
            DevicePtr::from_address(self.kernel_address + seg.kernel_offset as u64),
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
        let Some(seg) = self.segments.get(index) else {
            return Err(Error::invalid(format!("segment {index} does not exist")));
        };
        if seg.kind != SegmentKind::DualReadOnly {
            return Err(Error::invalid(format!(
                "segment {index} has role {:?}, not DualReadOnly",
                seg.kind
            )));
        }
        if seg.backing.is_none() {
            return Err(Error::invalid(format!("segment {index} is not mapped")));
        }
        let rw_base = self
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
        unsafe { self.view.write_lease_at_with(owner, kernel_offset, bytes) }
    }

    /// Validates that segment `index` exists, is not a [`SegmentKind::Guard`] hole, and is not
    /// currently mapped, returning its reserved byte length.
    fn require_unmapped_mappable(&self, index: usize) -> Result<usize> {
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
        Ok(seg.reserved)
    }

    /// Single transactional batch mapping primitive used by every [`DualMapping`] mapping path
    /// (slab mapping, descriptor import, single-segment creation, parked unpark, and migration).
    ///
    /// Pre-validates every entry and pre-resolves its handle spans, maps all segments and
    /// `PermissionMap` regions into a local staged list, and issues coalesced `cuMemSetAccess`
    /// grants per contiguous run on both aliases BEFORE mutating `self.segments` or emitting trace
    /// events. If any validation, map, or grant fails, unwinds every mapped alias and region and
    /// returns every input [`PendingMap`] in exact original order so callers never lose handles or
    /// leave `PROT_NONE` zombie mappings.
    fn map_segments_in_context(
        &mut self,
        driver: &Driver,
        entries: Vec<PendingMap>,
    ) -> std::result::Result<(), (Error, Vec<PendingMap>)> {
        if entries.is_empty() {
            return Ok(());
        }

        // Phase 1: pre-validate every entry before mutating driver or `PermissionMap`.
        struct ValidatedMeta {
            kernel_offset: usize,
            rw_target: Option<(usize, u64)>,
            protection: Protection,
            spans: Vec<(u64, usize)>,
        }
        let mut plan_meta: Vec<ValidatedMeta> = Vec::with_capacity(entries.len());
        let mut seen_indices: Vec<usize> = Vec::with_capacity(entries.len());
        for entry in &entries {
            let Some(seg) = self.segments.get(entry.index) else {
                return Err((
                    Error::invalid(format!("segment {} does not exist", entry.index)),
                    entries,
                ));
            };
            if seg.kind == SegmentKind::Guard {
                return Err((
                    Error::invalid(format!(
                        "segment {} is a Guard hole and cannot be mapped",
                        entry.index
                    )),
                    entries,
                ));
            }
            if seg.backing.is_some() {
                return Err((
                    Error::invalid(format!("segment {} is mapped already", entry.index)),
                    entries,
                ));
            }
            if entry.bytes == 0 || entry.bytes > seg.reserved {
                return Err((
                    Error::invalid(format!(
                        "segment {} cannot map {} bytes within {} reserved bytes",
                        entry.index, entry.bytes, seg.reserved
                    )),
                    entries,
                ));
            }
            let rw_target = if seg.kind == SegmentKind::DualReadOnly {
                let Some(rw_base) = self.rw_address else {
                    return Err((
                        Error::invalid("DualReadOnly segment missing base-private rw reservation"),
                        entries,
                    ));
                };
                let Some(rw_off) = seg.rw_offset else {
                    return Err((
                        Error::invalid("DualReadOnly segment missing rw offset"),
                        entries,
                    ));
                };
                Some((rw_off, rw_base + rw_off as u64))
            } else {
                None
            };
            let spans = match entry.backing.map_spans(entry.bytes) {
                Ok(spans) => spans,
                Err(error) => return Err((error, entries)),
            };
            seen_indices.push(entry.index);
            plan_meta.push(ValidatedMeta {
                kernel_offset: seg.kernel_offset,
                rw_target,
                protection: seg.kernel_protection,
                spans,
            });
        }
        seen_indices.sort_unstable();
        if let Some(dup) = seen_indices.windows(2).find(|pair| pair[0] == pair[1]) {
            return Err((
                Error::invalid(format!(
                    "duplicate segment index {} in DualMapping batch map",
                    dup[0]
                )),
                entries,
            ));
        }

        // Process in ascending `kernel_offset` order for maximal access-grant coalescing while
        // remembering each item's original caller order for exact rollback restoration.
        let total = entries.len();
        let mut ordered: Vec<PlannedMap> = entries
            .into_iter()
            .zip(plan_meta)
            .enumerate()
            .map(|(order, (entry, meta))| PlannedMap {
                order,
                entry,
                kernel_offset: meta.kernel_offset,
                rw_target: meta.rw_target,
                protection: meta.protection,
                spans: meta.spans,
            })
            .collect();
        ordered.sort_by_key(|plan| plan.kernel_offset);

        let mut staged: Vec<StagedMap> = Vec::with_capacity(total);
        let mut iter = ordered.into_iter();
        let mut map_error: Option<(Error, usize, PendingMap)> = None;

        // Phase 2: map `PermissionMap` regions and VMM aliases without mutating `self.segments`.
        for plan in iter.by_ref() {
            let PlannedMap {
                order,
                entry,
                kernel_offset,
                rw_target,
                protection,
                spans,
            } = plan;
            let kernel_addr = self.kernel_address + kernel_offset as u64;
            let bytes = entry.bytes;

            let kernel_region = match Region::map(self.device, kernel_addr, bytes) {
                Ok(region) => region,
                Err(error) => {
                    map_error = Some((error, order, entry));
                    break;
                }
            };
            let rw_region = match rw_target {
                Some((_, rw_addr)) => match Region::map(self.device, rw_addr, bytes) {
                    Ok(region) => Some(region),
                    Err(error) => {
                        let _ = kernel_region.release_owned();
                        map_error = Some((error, order, entry));
                        break;
                    }
                },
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

        // Helper to unwind every staged mapping and reconstruct the caller's exact input vector.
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

        // Phase 3: coalesce contiguous runs per alias (capped at `SET_ACCESS_CHUNK_BYTES` without
        // splitting any segment so multi-GiB shared-segment imports release `driver_gate` between
        // chunks) and issue `cuMemSetAccess`. Any failure unwinds every staged mapping so no
        // `PROT_NONE` zombie stays mapped.
        let kernel_runs = coalesce_access_runs(
            staged
                .iter()
                .map(|item| (item.kernel_offset, item.bytes, item.protection)),
            SET_ACCESS_CHUNK_BYTES,
        );
        let mut rw_mapped: Vec<(usize, usize)> = staged
            .iter()
            .filter_map(|item| item.rw_target.map(|(rw_off, _)| (rw_off, item.bytes)))
            .collect();
        for (offset, bytes, protection) in kernel_runs {
            if let Err(error) = grant_devices(
                self.kernel_address + offset as u64,
                bytes,
                &self.access,
                protection,
            ) {
                return Err((error, unwind(staged, None, iter)));
            }
        }
        if let Some(rw_base) = self.rw_address {
            rw_mapped.sort_by_key(|&(offset, _)| offset);
            let rw_runs = coalesce_access_runs(
                rw_mapped
                    .into_iter()
                    .map(|(offset, bytes)| (offset, bytes, ())),
                SET_ACCESS_CHUNK_BYTES,
            );
            for (offset, bytes, ()) in rw_runs {
                if let Err(error) = grant_devices(
                    rw_base + offset as u64,
                    bytes,
                    &[self.device],
                    Protection::ReadWrite,
                ) {
                    return Err((error, unwind(staged, None, iter)));
                }
            }
        }

        // Phase 4: commit all staged entries into `self.segments`, publish residency into the
        // lock-free `view` (strictly after `cuMemSetAccess`), and record trace mappings.
        for item in staged {
            let seg = &mut self.segments[item.index];
            seg.mapped = item.bytes;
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

        Ok(())
    }

    /// Executes coalesced `cuMemUnmap` runs FIRST over `authorized` segment indices (already
    /// verified against `PermissionMap`), then commits `PermissionMap` release, trace unmaps, and
    /// backing detachment strictly for segments whose aliases actually unmapped cleanly.
    fn unmap_authorized_segments(
        &mut self,
        driver: &Driver,
        authorized: &[usize],
    ) -> (Result<()>, Vec<ParkedSegment>) {
        let mut rw_spans: Vec<(u64, usize, usize)> = Vec::new();
        let mut kernel_spans: Vec<(u64, usize, usize)> = Vec::with_capacity(authorized.len());
        let mut has_rw: Vec<bool> = Vec::with_capacity(authorized.len());

        for (pos, &index) in authorized.iter().enumerate() {
            let seg = &self.segments[index];
            let mapped = seg.mapped;
            let kernel_addr = self.kernel_address + seg.kernel_offset as u64;
            kernel_spans.push((kernel_addr, mapped, pos));
            if let Some(rw_addr) = seg
                .rw_offset
                .and_then(|off| self.rw_address.map(|base| base + off as u64))
            {
                rw_spans.push((rw_addr, mapped, pos));
                has_rw.push(true);
            } else {
                has_rw.push(false);
            }
        }

        // Hide unmapping segments from lock-free `DualView` readers BEFORE calling `cuMemUnmap`
        // so concurrent callers never mint a write lease for an address range being torn down.
        for &index in authorized {
            self.view.set_mapped(index, 0);
        }

        let mut rw_unmapped = vec![false; authorized.len()];
        let mut kernel_unmapped = vec![false; authorized.len()];
        let mut unmap_result = Ok(());

        for (rw_addr, bytes, tags) in coalesce_unmap_runs_indexed(rw_spans, UNMAP_CHUNK_BYTES) {
            let res = {
                let _gate = crate::driver_gate::enter_driver_op("cuMemUnmap");
                // SAFETY: `[rw_addr, rw_addr + bytes)` is a contiguous mapped run in `rw_range`.
                driver.check(unsafe { driver.mem_unmap(rw_addr, bytes) }, "cuMemUnmap")
            };
            if res.is_ok() {
                for pos in tags {
                    rw_unmapped[pos] = true;
                }
            }
            unmap_result = unmap_result.and(res);
        }

        for (kernel_addr, bytes, tags) in
            coalesce_unmap_runs_indexed(kernel_spans, UNMAP_CHUNK_BYTES)
        {
            let res = {
                let _gate = crate::driver_gate::enter_driver_op("cuMemUnmap");
                // SAFETY: `[kernel_addr, kernel_addr + bytes)` is a contiguous mapped run in `kernel_range`.
                driver.check(
                    unsafe { driver.mem_unmap(kernel_addr, bytes) },
                    "cuMemUnmap",
                )
            };
            if res.is_ok() {
                for pos in tags {
                    kernel_unmapped[pos] = true;
                }
            }
            unmap_result = unmap_result.and(res);
        }

        let mut detached = Vec::with_capacity(authorized.len());
        for (pos, &index) in authorized.iter().enumerate() {
            let seg = &mut self.segments[index];
            let kernel_addr = self.kernel_address + seg.kernel_offset as u64;
            let rw_addr = seg
                .rw_offset
                .and_then(|off| self.rw_address.map(|base| base + off as u64));

            if has_rw[pos] && rw_unmapped[pos] {
                if let Some(region) = seg.rw_region.take()
                    && let Err((region, error)) = region.release_owned()
                {
                    region.leak();
                    unmap_result = unmap_result.and(Err(error));
                }
                if let Some(addr) = rw_addr {
                    crate::trace::release(crate::trace::Range::Address(addr));
                    crate::trace::unmap(crate::trace::Range::Address(addr));
                }
            }

            if kernel_unmapped[pos] {
                if let Some(region) = seg.kernel_region.take()
                    && let Err((region, error)) = region.release_owned()
                {
                    region.leak();
                    unmap_result = unmap_result.and(Err(error));
                }
                crate::trace::release(crate::trace::Range::Address(kernel_addr));
                crate::trace::unmap(crate::trace::Range::Address(kernel_addr));
            }

            // Detach physical backing ONLY when every alias of this segment actually unmapped.
            if kernel_unmapped[pos] && (!has_rw[pos] || rw_unmapped[pos]) {
                let mapped = seg.mapped;
                if let Some(backing) = seg.backing.take() {
                    let reservation = seg.reservation.take();
                    seg.mapped = seg.reserved;
                    detached.push(ParkedSegment {
                        bytes: mapped,
                        backing,
                        reservation,
                    });
                }
            } else if !kernel_unmapped[pos] && (!has_rw[pos] || !rw_unmapped[pos]) {
                // Neither alias unmapped (driver refused `cuMemUnmap`): restore lock-free view.
                self.view.set_mapped(index, seg.mapped);
            }
        }

        (unmap_result, detached)
    }

    /// Unmaps every mapped segment in `[start, start + count)` in one context entry, coalescing
    /// contiguous `cuMemUnmap` spans per alias, and returns their physical handles without
    /// releasing them. Requires an active primary context for `self.device`.
    fn unmap_range_backing_in_context(
        &mut self,
        driver: &Driver,
        start: usize,
        count: usize,
    ) -> Result<Vec<ParkedSegment>> {
        if count == 0 {
            return Ok(Vec::new());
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
            if self.segments[idx].backing.is_none() {
                return Err(Error::invalid(format!("segment {idx} is not mapped")));
            }
        }

        // Verify every region in `[start..end)` is eligible under one `PERMISSIONS` lock before
        // issuing any `cuMemUnmap`, leaving all regions untouched on refusal.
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

        let indices: Vec<usize> = (start..end).collect();
        let (unmap_result, detached) = self.unmap_authorized_segments(driver, &indices);
        unmap_result?;
        Ok(detached)
    }
}

impl Drop for DualMapping {
    fn drop(&mut self) {
        self.view.clear_all();
        if reclaim::discarding() {
            return;
        }
        // Authorize every segment's unmap through the permission map before deferring it to the
        // reclaimer. Defer all RW unmaps into `rw_range` (dropped first) and all kernel unmaps +
        // unshared physical handles into `kernel_range` (dropped second), preserving strict FIFO
        // unmap before release with zero per-segment closure fanout. A refused unmap leaks the
        // segment and its enclosing reservation rather than freeing live addresses early.
        let mut rw_leaked = false;
        let mut kernel_leaked = false;

        for seg in &mut self.segments {
            if seg.kind == SegmentKind::Guard {
                if let Some(region) = seg.kernel_region.take()
                    && let Err((region, _)) = region.release_owned()
                {
                    region.leak();
                    kernel_leaked = true;
                }
                continue;
            }
            let Some(backing) = seg.backing.take() else {
                continue;
            };

            let mut seg_rw_refused = false;
            if let Some(region) = seg.rw_region.take()
                && let Err((region, _)) = region.release_owned()
            {
                region.leak();
                seg_rw_refused = true;
                rw_leaked = true;
            } else if let (Some(rw_range), Some(rw_base), Some(rw_off)) =
                (self.rw_range.as_mut(), self.rw_address, seg.rw_offset)
            {
                let rw_addr = rw_base + rw_off as u64;
                let range = crate::trace::Range::Address(rw_addr);
                crate::trace::release(range);
                crate::trace::unmap_dropped(range);
                rw_range.defer_unmap(rw_addr, seg.mapped);
            }

            let mut seg_kernel_refused = false;
            if let Some(region) = seg.kernel_region.take()
                && let Err((region, _)) = region.release_owned()
            {
                region.leak();
                seg_kernel_refused = true;
                kernel_leaked = true;
            } else {
                let kernel_addr = self.kernel_address + seg.kernel_offset as u64;
                let range = crate::trace::Range::Address(kernel_addr);
                crate::trace::release(range);
                crate::trace::unmap_dropped(range);
                self.kernel_range.defer_unmap(kernel_addr, seg.mapped);
            }

            if seg_rw_refused || seg_kernel_refused {
                // Keep the physical handle and its private reservation alive for the process's
                // life when either alias was refused unmap.
                reclaim::quarantine((backing, seg.reservation.take()));
                continue;
            }

            defer_backing(&mut self.kernel_range, backing, seg.reservation.take());
        }
        for parked in self.parked.drain(..) {
            defer_backing(&mut self.kernel_range, parked.backing, parked.reservation);
        }

        if rw_leaked && let Some(rw_range) = self.rw_range.as_mut() {
            rw_range.disarm();
        }
        if kernel_leaked {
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
        let inner = Arc::new(DualViewInner::from_plans(Some(rw_base), &plans));
        for (idx, plan) in plans.iter().enumerate() {
            if plan.kind != SegmentKind::Guard {
                inner.set_mapped(idx, plan.reserved);
            }
        }
        let view = DualView {
            inner: Arc::clone(&inner),
        };

        // Straddling seg 0 and seg 1 (both DualReadOnly, contiguous in kernel and rw).
        let (rw_off, len) = inner
            .resolve_write_span_offsets((g - 4096) as u64, 8192)
            .unwrap();
        assert_eq!(rw_off, (2 * g - 4096) as u64);
        assert_eq!(len, 8192);

        // Segment 3 (DualReadOnly after Guard) resolves to its own guarded rw offset.
        let (rw_off3, len3) = inner
            .resolve_write_span_offsets((3 * g + 256) as u64, 1024)
            .unwrap();
        assert_eq!(rw_off3, (4 * g + 256) as u64);
        assert_eq!(len3, 1024);

        // Crossing into Guard (seg 2) fails.
        assert!(
            inner
                .resolve_write_span_offsets((2 * g - 64) as u64, 128)
                .is_err()
        );
        // Starting inside Guard fails.
        assert!(
            inner
                .resolve_write_span_offsets((2 * g) as u64, 64)
                .is_err()
        );
        // Starting inside ReadWrite (seg 4) fails.
        assert!(
            inner
                .resolve_write_span_offsets((4 * g) as u64, 64)
                .is_err()
        );

        // Unmapping seg 1 atomically rejects straddling spans while seg 0 stays lock-free.
        assert!(view.is_mapped(1));
        inner.set_mapped(1, 0);
        assert!(!view.is_mapped(1));
        assert!(
            inner
                .resolve_write_span_offsets((g - 4096) as u64, 8192)
                .is_err()
        );
        assert_eq!(
            inner.resolve_write_span_offsets(0, g as u64).unwrap(),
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
}
