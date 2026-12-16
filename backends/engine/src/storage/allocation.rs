//! One allocation the worker owns or maps.
//!
//! A [`Storage`] is one allocation: device storage this process created, or a mapping of storage
//! the host's Storage Server retains (a weight's allocation, a cache plane, a rank's part of a
//! host region). Dropping the last reference releases the allocation
//! or the mapping without waiting for device work, so an owner retires every device access to a
//! storage before it drops it.
//!
//! A forward reads and writes a storage through a tensor: [`Storage::external`] gives the tensor
//! over a window of a device allocation, which execution lends for the duration of a call
//! (`ops::external`). The tensor holds the storage's lease ([`Storage::lease`]), and so does a
//! graph captured over it, so the storage is released only once both are gone.

use std::any::Any;
use std::os::fd::OwnedFd;
use std::sync::{Arc, Condvar, Mutex, MutexGuard, OnceLock};
use std::time::{Duration, Instant};

use platform::private::{self, PrivateAllocation, PrivateReservation};
use platform::runtime::{DeviceRuntime, EpochId, SlabLease};
use platform::{
    Background, DetachedReleaseUnmap, DeviceAllocation, DeviceId, DeviceRange, DualMapping,
    DualView, Event, HostRegistration, Lease, LocalAllocation, PeerMapping, PendingRelease,
    PhysicalAllocation, Protection, Quiet, ReadWrite, Reclaim, SegmentKind, Stream, StreamFence,
};
use storage::Key;
use tensor::{DType, Shape, Tensor};

use crate::error::{Error, Result};
use crate::process::control::host::CancelSignal;
use crate::storage::pool::local_copy::{
    BufferRegistration, DeviceBufferRegistry, LiveDeviceBuffer, PendingBufferDrain,
};

use service::lock;

/// Identity and active [`BufferRegistration`] attached to one physical segment handle inside a
/// segmented [`Storage`].
///
/// Follows the physical handle across every VMM slot transition (`park_range`,
/// `move_segments_range`, `map_parked_indices`, `release_segments`, `release_parked*`) so
/// `DeviceBufferRegistry` never exposes an unmapped or relocated virtual address.
struct SegmentBufferBinding {
    registry: Arc<DeviceBufferRegistry>,
    key: Key,
    gpu: [u8; 16],
    bytes: u64,
    registration: Option<BufferRegistration>,
}

/// Metadata tuple returned after VMM slot relocation so the caller can re-register the handle at
/// its new slot's exact virtual address outside the mapping mutex.
type PendingReregister = (usize, Arc<DeviceBufferRegistry>, Key, [u8; 16], u64);

/// Caller-owned resources coupled 1:1 with one physical segment handle inside a [`DualMapping`].
///
/// Carried directly by `DualMapping<SegmentPayload>` across map, park, move, remap, rollback,
/// release, and drop so slab leases, private reservations, and `DeviceBufferRegistry` bindings
/// can never drift out of sync with the VMM slot table.
#[derive(Default)]
struct SegmentPayload {
    slab: Option<(SlabLease, PrivateReservation)>,
    buffer: Option<SegmentBufferBinding>,
}

impl SegmentPayload {
    fn retire(&mut self, released: &mut platform::ReleasedSegments) {
        if let Some((lease, reservation)) = self.slab.take() {
            released.retire_private(lease, reservation);
        }
    }
}

impl Drop for SegmentPayload {
    fn drop(&mut self) {
        // Failed mappings and full arena teardown have no caller waiting
        // for the release. Dropping the batch still orders the driver
        // release before returning the corresponding private quota.
        if self.slab.is_some() {
            self.retire(&mut platform::ReleasedSegments::empty());
        }
    }
}

/// Collects re-registration entries for every slot in `indices` that currently carries an
/// unregistered `(key, gpu)` binding on its physical segment payload.
fn pending_reregister_for(
    mapping: &DualMapping<SegmentPayload>,
    indices: &[usize],
) -> Vec<PendingReregister> {
    let mut reregister = Vec::new();
    for &idx in indices {
        if let Some(payload) = mapping.payload(idx)
            && let Some(binding) = payload.buffer.as_ref()
            && binding.registration.is_none()
        {
            reregister.push((
                idx,
                Arc::clone(&binding.registry),
                binding.key,
                binding.gpu,
                binding.bytes,
            ));
        }
    }
    reregister
}

/// Installs a freshly created [`BufferRegistration`] onto `index`'s segment payload when the slot
/// still carries the matching unregistered `(key, gpu)` binding; otherwise returns the
/// registration for out-of-lock drop.
fn install_registration(
    mapping: &mut DualMapping<SegmentPayload>,
    index: usize,
    key: Key,
    gpu: [u8; 16],
    reg: BufferRegistration,
) -> Option<BufferRegistration> {
    if let Some(payload) = mapping.payload_mut(index)
        && let Some(binding) = payload.buffer.as_mut()
        && binding.key == key
        && binding.gpu == gpu
        && binding.registration.is_none()
    {
        binding.registration = Some(reg);
        None
    } else {
        Some(reg)
    }
}

/// Detaches every registration in `regs` from `DeviceBufferRegistry` in one batch and blocks
/// OUTSIDE any storage or registry mutex until all active in-process copies referencing them have
/// completed or `cancel` fires.
fn drain_registrations(
    regs: Vec<BufferRegistration>,
    cancel: Option<&CancelSignal>,
) -> Result<Duration> {
    if regs.is_empty() {
        return Ok(Duration::ZERO);
    }
    let mut drain = PendingBufferDrain::empty();
    for reg in &regs {
        drain.extend(reg.detach());
    }
    drop(regs);
    let began = Instant::now();
    drain.wait(cancel).map_err(|active| {
        Error::Invalid(format!(
            "{active} active in-process copies still lease segments being unmapped; refusing \
             cuMemUnmap"
        ))
    })?;
    Ok(began.elapsed())
}

/// Acquires `mapping`, waiting on `unmap_done` only while any target slot in `indices` is still
/// executing an out-of-lock [`DetachedStorageUnmap`] (zero wait for disjoint VA slots).
fn lock_when_slots_ready<'a>(
    mapping: &'a Mutex<DualMapping<SegmentPayload>>,
    unmap_done: &Condvar,
    indices: &[usize],
) -> MutexGuard<'a, DualMapping<SegmentPayload>> {
    let mut guard = lock(mapping);
    while guard.has_unmapping_slots(indices) {
        guard = unmap_done
            .wait(guard)
            .unwrap_or_else(std::sync::PoisonError::into_inner);
    }
    guard
}

/// Detached VMM unmap work minted by [`Storage::detach_release_segments`].
///
/// Holds an `Arc<Storage>` so the owning [`DualMapping`] cannot drop while out-of-lock
/// `cuMemUnmap` is running. Calling [`Self::execute_and_release`] outside all mapping, VMM-gate,
/// and structural locks executes per-segment `cuMemUnmap`, clears the per-slot unmap barrier (or
/// poisons failed slots), wakes any slot waiters, retires detached payloads, and queues
/// `cuMemRelease` on `cuda-reclaim`.
#[must_use]
pub(crate) struct DetachedStorageUnmap {
    storage: Arc<Storage>,
    detached: Option<DetachedReleaseUnmap<SegmentPayload>>,
}

impl DetachedStorageUnmap {
    fn empty(storage: Arc<Storage>) -> Self {
        Self {
            storage,
            detached: None,
        }
    }

    /// Executes per-segment `cuMemUnmap` outside all locks, updates the owning [`DualMapping`]'s
    /// slot barriers, retires payloads, and queues `cuMemRelease` on `cuda-reclaim`.
    pub(crate) fn execute_and_release(mut self, reclaim: &Reclaim) -> Result<PendingRelease<()>> {
        let Some(detached) = self.detached.take() else {
            return Ok(PendingRelease::ready(()));
        };
        let mut executed = detached.execute(reclaim);
        if let Kind::Segmented {
            mapping,
            unmap_done,
            ..
        } = &self.storage.kind
        {
            lock(mapping)
                .finish_detached_unmap(&executed.clean_indices, &executed.poisoned_indices);
            unmap_done.notify_all();
        }
        for mut payload in executed.payloads {
            payload.retire(&mut executed.released);
        }
        Ok(executed.released.release()?)
    }
}

impl Drop for DetachedStorageUnmap {
    fn drop(&mut self) {
        let Some(detached) = self.detached.take() else {
            return;
        };
        let poisoned = detached.indices();
        // Dropping `detached` quarantines its physical handles; permanently poison every
        // unexecuted slot and wake waiters so no thread can hang after an unwind.
        drop(detached);
        if !poisoned.is_empty()
            && let Kind::Segmented {
                mapping,
                unmap_done,
                ..
            } = &self.storage.kind
        {
            lock(mapping).finish_detached_unmap(&[], &poisoned);
            unmap_done.notify_all();
        }
    }
}

/// One allocation owned by the worker: device storage, or a mapping of storage another process
/// created.
pub struct Storage {
    kind: Kind,
    /// Bitmask of local CUDA device ordinals granted VMM access to this storage's kernel-facing
    /// range (`cuMemSetAccess`), cached once at construction so [`Storage::lease`] tags every
    /// lease lock-free.
    peer_mask: u64,
}

/// What a [`Storage`] holds.
enum Kind {
    /// Process-private device storage carved from `platform::private` (pre-booked in
    /// `Item::Private` or `Item::Shadow` before `cuMemCreate`).
    Private(PrivateAllocation),
    /// Exportable device storage this process created and holds (standalone local storage).
    Device(DeviceAllocation),
    /// A device allocation the Storage Server retains, mapped into this process through its
    /// descriptor. Behind a lock because an expert commit replaces the physical allocation
    /// under the mapping's address ([`Storage::rebind`]).
    Mapped(Mutex<PeerMapping>),
    /// Host storage the Storage Server keeps: a memfd mapped into this process and registered
    /// for device copies.
    HostMapped(HostMapping),
    /// Same-process single-handle VMM [`DualMapping`] partitioning one contiguous VA reservation
    /// into [`SegmentKind::DualReadOnly`] (with a base-private `Lease<ReadWrite>` alias),
    /// [`SegmentKind::Guard`], and [`SegmentKind::ReadWrite`] segments.
    Segmented {
        device: DeviceId,
        /// The reserved kernel-facing range (including any guard holes), as the mapping stated it
        /// at its reservation; the reservation never moves, so it is read without the mapping's
        /// lock.
        range: DeviceRange,
        /// Lock-free read view of immutable VA layout and atomic per-segment residency so
        /// foreground `write_lease_at`, `segment_mapped`, and buffer registration never block
        /// behind VMM transitions.
        view: DualView,
        /// VMM slot table carrying per-segment [`SegmentPayload`] (slab leases, private
        /// reservations, and `DeviceBufferRegistry` bindings) directly on each physical handle.
        mapping: Box<Mutex<DualMapping<SegmentPayload>>>,
        /// Wakes callers waiting to map into VA slots currently executing an out-of-lock
        /// [`DetachedStorageUnmap`].
        unmap_done: Condvar,
        /// Explicit host [`DeviceRuntime`] supplying pooled VMM slabs for
        /// [`Storage::create_segment_local_pooled`]; `None` outside a hosted `Process`.
        runtime: Option<Arc<dyn DeviceRuntime>>,
        /// Explicit epoch [`CancelSignal`] checked while draining in-process copy leases before
        /// VMM unmaps and inherited by [`Extent`](crate::storage::pool::arena::Extent).
        cancel: Option<Arc<CancelSignal>>,
    },
}

/// Registers `[pointer, pointer + len)` of `memory` with CUDA (`HostRegistration::register`
/// already pre-faults the range once outside `driver_gate` before calling
/// `cuMemHostRegister_v2`). The registration holds `memory`, so the range stays mapped until its
/// deferred unregistration ran on the release thread, whenever its other owners drop it.
///
/// # Safety
/// `[pointer, pointer + len)` must lie within `memory` and must not overlap any active
/// registration on `device`.
unsafe fn register_host_slice(
    background: &Background,
    device: DeviceId,
    read_only: bool,
    memory: Arc<SharedMap>,
    pointer: *mut u8,
    len: usize,
) -> Result<HostRegistration> {
    // SAFETY: caller guarantees `[pointer, pointer + len)` lies inside `memory`, which the
    // registration keeps mapped, and overlaps no other registration.
    let registration = unsafe {
        if read_only {
            HostRegistration::read_only(background, device, memory, pointer, len)
        } else {
            HostRegistration::new(background, device, memory, pointer, len)
        }
    }?;
    Ok(registration)
}

/// Linear proof token authorizing one VMM unmap, park, or range-migration call on a specific
/// [`Storage`].
///
/// Constructed exclusively by [`Storage::prepare_unmap`] or [`Storage::prepare_unmap_range`]
/// AFTER:
/// 1. verifying that the caller's [`StreamFence`] covers this storage's exact [`DeviceId`], and
/// 2. detaching all matching `DeviceBufferRegistry` registrations and draining every in-flight
///    in-process `LocalCopy` lease outside all mutexes.
///
/// Consumed linearly by [`Storage::release_segments`], [`Storage::park_range`], or
/// [`Storage::move_segments_range`], making un-fenced or un-drained `cuMemUnmap` unrepresentable
/// at compile time.
#[must_use = "consume PreparedUnmap in Storage::release_segments, park_range, or move_segments_range"]
pub(crate) struct PreparedUnmap<'a> {
    storage: &'a Storage,
    fence: &'a StreamFence,
    indices: Vec<usize>,
    contiguous_range: Option<(usize, usize)>,
}

impl<'a> PreparedUnmap<'a> {
    fn verify_owner(&self, storage: &Storage) -> Result<()> {
        if !std::ptr::eq(self.storage, storage) {
            return Err(Error::Invariant(
                "PreparedUnmap permit does not belong to target Storage".into(),
            ));
        }
        Ok(())
    }

    fn into_range(self, storage: &Storage) -> Result<(usize, usize, &'a StreamFence)> {
        self.verify_owner(storage)?;
        let (start, count) = self.contiguous_range.ok_or_else(|| {
            Error::Invariant(
                "range VMM operation requires a contiguous PreparedUnmap from prepare_unmap_range"
                    .into(),
            )
        })?;
        Ok((start, count, self.fence))
    }
}

/// Waits until the storage behind `pending` is back at the driver (`cuMemRelease` completed on
/// `cuda-reclaim`) and the Storage Server's ledger no longer counts any private reservations those
/// releases ended, then returns the guarded payload `T`.
///
/// A give-back is stated to the Storage Server (a retention ended, a storage freed, a reclaim
/// reported) only with the payload returned here: the Storage Server grants the bytes a statement
/// frees to whoever waits for them, and that process's `cuMemCreate` fails while this process
/// still holds a handle of the same storage. The release thread signals each completion, and the
/// private-accounting thread acknowledges the lowered reservations, so nothing here polls.
/// Callers run off the threads that serve inference steps.
///
/// # Errors
///
/// A release's own failure, or that the release thread is gone: the storage is still allocated,
/// and the caller does not receive `T` to state it as given back.
pub(crate) fn await_returned<T>(background: &Background, pending: PendingRelease<T>) -> Result<T> {
    let payload = pending.wait(background)?;
    private::flush_releases(background);
    Ok(payload)
}

pub(crate) fn gcd_u64(mut a: u64, mut b: u64) -> u64 {
    while b != 0 {
        let rem = a % b;
        a = b;
        b = rem;
    }
    a
}

/// Returns the alignment floor in bytes for host-part segment registration over `descriptor`: the
/// maximum of the host OS page size (`sysconf(_SC_PAGESIZE)`) and the backing `memfd` block size
/// (`fstat.st_blksize`, which reflects hugetlb page size when huge pages back the descriptor).
fn backing_page_size(descriptor: &OwnedFd) -> u64 {
    use std::os::fd::AsRawFd;

    let os_page = crate::storage::pool::host_pages::os_page_size();
    let mut stat = std::mem::MaybeUninit::<libc::stat>::zeroed();
    // SAFETY: `descriptor` is an open file descriptor and `stat` is a valid writable `libc::stat`.
    let rc = unsafe { libc::fstat(descriptor.as_raw_fd(), stat.as_mut_ptr()) };
    if rc == 0 {
        // SAFETY: `fstat` succeeded and initialized `stat`.
        let stat = unsafe { stat.assume_init() };
        if let Ok(blk) = u64::try_from(stat.st_blksize)
            && blk > 0
        {
            return os_page.max(blk);
        }
    }
    os_page
}

/// Computes the fixed unit stride of each incrementally registered host segment from declared
/// geometry:
/// - `part_bytes`: bytes of one host unit on this rank,
/// - `limit_units`: total capacity of the host part in units,
/// - `page_size`: alignment floor in bytes (`max(os_page_size, fstat.st_blksize)`),
/// - `target_segment_bytes`: hardware/runtime physical segment target (e.g. `SlabPool::slab_bytes`
///   or `DeviceAllocation::granularity`).
///
/// Every non-zero segment boundary is a multiple of `lcm(part_bytes, page_size)`, so every
/// incremental `cuMemHostRegister_v2` starts on a valid host/hugepage boundary and never splits a
/// unit across two CUDA UVA registrations.
pub(crate) fn host_segment_units(
    part_bytes: u64,
    limit_units: u32,
    page_size: u64,
    target_segment_bytes: u64,
) -> u32 {
    if limit_units <= 1 || part_bytes == 0 {
        return limit_units.max(1);
    }
    let page = page_size.max(1);
    let g = gcd_u64(part_bytes, page).max(1);
    let align_units = u128::from(page / g);
    if align_units >= u128::from(limit_units) {
        return limit_units;
    }
    let align_bytes = align_units.saturating_mul(u128::from(part_bytes)).max(1);
    let quanta = (u128::from(target_segment_bytes) / align_bytes).max(1);
    let units = quanta
        .saturating_mul(align_units)
        .min(u128::from(limit_units));
    u32::try_from(units).unwrap_or(limit_units).max(1)
}

/// One incrementally registered fixed-stride segment slot: lock-free `OnceLock` reads on the hot
/// copy path paired with a per-segment init mutex so concurrent callers never double-register the
/// same subrange and unrelated segments never contend.
struct HostSegmentSlot<R> {
    reg: OnceLock<R>,
    init: Mutex<()>,
}

impl<R> Default for HostSegmentSlot<R> {
    fn default() -> Self {
        Self {
            reg: OnceLock::new(),
            init: Mutex::new(()),
        }
    }
}

/// Fixed-stride table of non-overlapping CUDA host registrations covering `[0, limit_units)` of
/// one `SharedMap` host-tier part.
///
/// Partitioning on fixed multiples of `segment_units` guarantees:
/// 1. Every single-unit host copy page lies strictly within one segment (preserving CUDA UVA's
///    single-allocation `DeviceRange` contract);
/// 2. Growing `active_units` registers only newly covered segments once, never overlapping or
///    re-registering earlier segments;
/// 3. Unused tail capacity `[active_units, limit_units)` is never prefaulted or registered.
struct HostSegmentTable<R> {
    part_bytes: usize,
    limit_units: u32,
    segment_units: u32,
    total_bytes: usize,
    slots: Vec<HostSegmentSlot<R>>,
}

impl<R> HostSegmentTable<R> {
    fn new(limit_units: u32, part_bytes: usize, segment_units: u32) -> Result<Self> {
        if limit_units == 0 || part_bytes == 0 || segment_units == 0 {
            return Err(Error::Invalid(
                "segmented host mapping requires positive limit_units, part_bytes, and segment_units"
                    .into(),
            ));
        }
        let total_bytes = usize::try_from(limit_units)
            .ok()
            .and_then(|units| units.checked_mul(part_bytes))
            .ok_or_else(|| Error::Resource("host part byte length exceeds the address space"))?;
        let segment_units = segment_units.min(limit_units).max(1);
        let slot_count = usize::try_from(limit_units.div_ceil(segment_units))
            .map_err(|_| Error::Resource("host segment count exceeds usize"))?;
        let mut slots = Vec::with_capacity(slot_count);
        slots.resize_with(slot_count, HostSegmentSlot::default);
        Ok(Self {
            part_bytes,
            limit_units,
            segment_units,
            total_bytes,
            slots,
        })
    }

    fn segment_bounds(&self, idx: usize) -> (usize, usize) {
        let start_unit = u64::try_from(idx)
            .unwrap_or(u64::MAX)
            .saturating_mul(u64::from(self.segment_units));
        let end_unit = start_unit
            .saturating_add(u64::from(self.segment_units))
            .min(u64::from(self.limit_units));
        let start = (start_unit as usize).saturating_mul(self.part_bytes);
        let end = (end_unit as usize).saturating_mul(self.part_bytes);
        (start, end)
    }

    /// The registration of segment `idx`, when it was registered.
    fn registered(&self, idx: usize) -> Option<&R> {
        self.slots.get(idx).and_then(|slot| slot.reg.get())
    }

    /// Registers segment `idx` at most once, running `prefault` strictly outside `slot.init` so
    /// kernel page-faulting and zero-fill of sparse `memfd` ranges never hold the per-segment
    /// mutex. When another thread already holds `slot.init`, waits for it without running a
    /// concurrent `madvise` against its in-flight `cuMemHostRegister_v2`, falling back to
    /// prefault-and-register only if the prior holder failed to publish a registration.
    ///
    /// Checks `should_abort()` before prefaulting and again before entering `register`, and
    /// propagates any `prefault` error (`ENOMEM` / host-headroom exhaustion / cancellation)
    /// immediately without calling `register`.
    fn ensure_segment_with_prefault<P, F>(
        &self,
        idx: usize,
        should_abort: &dyn Fn() -> bool,
        mut prefault: P,
        mut register: F,
    ) -> Result<&R>
    where
        P: FnMut(usize, usize) -> Result<()>,
        F: FnMut(usize, usize) -> Result<R>,
    {
        let slot = self.slots.get(idx).ok_or_else(|| {
            Error::Invalid(format!(
                "host segment index {idx} lies outside {} segments",
                self.slots.len()
            ))
        })?;
        if let Some(reg) = slot.reg.get() {
            return Ok(reg);
        }
        let (start, end) = self.segment_bounds(idx);
        let len = end - start;
        loop {
            if let Some(reg) = slot.reg.get() {
                return Ok(reg);
            }
            if should_abort() {
                return Err(platform::Error::Cancelled("host region registration").into());
            }
            // Probe `slot.init` without blocking: if another thread already holds it, that
            // thread already prefaulted the range and is registering it, so wait for its
            // publication instead of issuing a redundant concurrent `madvise`.
            match slot.init.try_lock() {
                Ok(probe) => {
                    drop(probe);
                    prefault(start, len)?;
                }
                Err(std::sync::TryLockError::Poisoned(poison)) => {
                    drop(poison.into_inner());
                    prefault(start, len)?;
                }
                Err(std::sync::TryLockError::WouldBlock) => {
                    let _guard = lock(&slot.init);
                    if let Some(reg) = slot.reg.get() {
                        return Ok(reg);
                    }
                    // The previous holder released `slot.init` without publishing (e.g. a
                    // transient driver error); drop `_guard` and prefault outside the lock.
                    continue;
                }
            }
            if should_abort() {
                return Err(platform::Error::Cancelled("host region registration").into());
            }
            let _guard = lock(&slot.init);
            if let Some(reg) = slot.reg.get() {
                return Ok(reg);
            }
            if should_abort() {
                return Err(platform::Error::Cancelled("host region registration").into());
            }
            let reg = register(start, len)?;
            let _ = slot.reg.set(reg);
            return slot.reg.get().ok_or_else(|| {
                Error::Invariant("host segment registration missing immediately after init".into())
            });
        }
    }

    #[cfg(test)]
    fn ensure_units<F>(&self, active_units: u32, register: F) -> Result<()>
    where
        F: FnMut(usize, usize) -> Result<R>,
    {
        self.ensure_units_with_prefault(active_units, &|| false, |_, _| Ok(()), register)
    }

    /// Ensures every segment covering `0..active_units` is registered.
    ///
    /// Pass 1 skips any unregistered segment whose `slot.init` is currently held by a sibling
    /// thread so concurrent ranks prefault and register distinct segments in parallel rather than
    /// stampeding onto segment 0's mutex in lockstep; Pass 2 awaits any deferred segments.
    /// Both passes check `should_abort()` before every segment so sibling failures or epoch
    /// cancellation halt within one segment instead of pinning hundreds of GiB.
    fn ensure_units_with_prefault<P, F>(
        &self,
        active_units: u32,
        should_abort: &dyn Fn() -> bool,
        mut prefault: P,
        mut register: F,
    ) -> Result<()>
    where
        P: FnMut(usize, usize) -> Result<()>,
        F: FnMut(usize, usize) -> Result<R>,
    {
        let target = active_units.min(self.limit_units);
        let needed = usize::try_from(target.div_ceil(self.segment_units))
            .unwrap_or(self.slots.len())
            .min(self.slots.len());
        let mut deferred = Vec::new();
        for idx in 0..needed {
            let slot = &self.slots[idx];
            if slot.reg.get().is_some() {
                continue;
            }
            if should_abort() {
                return Err(platform::Error::Cancelled("host region registration").into());
            }
            if matches!(
                slot.init.try_lock(),
                Err(std::sync::TryLockError::WouldBlock)
            ) {
                deferred.push(idx);
                continue;
            }
            let _ =
                self.ensure_segment_with_prefault(idx, should_abort, &mut prefault, &mut register)?;
        }
        for idx in deferred {
            if should_abort() {
                return Err(platform::Error::Cancelled("host region registration").into());
            }
            let _ =
                self.ensure_segment_with_prefault(idx, should_abort, &mut prefault, &mut register)?;
        }
        Ok(())
    }

    fn segment_index_for(&self, offset: usize, bytes: usize) -> Result<(usize, usize)> {
        let end = offset
            .checked_add(bytes)
            .ok_or_else(|| Error::Invalid("host lease offset + bytes overflows usize".into()))?;
        if end > self.total_bytes {
            return Err(Error::Invalid(format!(
                "host lease [{offset}..{end}) lies outside {} mapped bytes",
                self.total_bytes
            )));
        }
        let unit = if offset == self.total_bytes && bytes == 0 {
            (self.limit_units - 1) as usize
        } else {
            offset / self.part_bytes
        };
        let idx = unit / (self.segment_units as usize);
        let (seg_start, seg_end) = self.segment_bounds(idx);
        if offset < seg_start || end > seg_end {
            return Err(Error::Invalid(format!(
                "host lease [{offset}..{end}) crosses segment boundary [{seg_start}..{seg_end})"
            )));
        }
        Ok((idx, offset - seg_start))
    }

    fn registered_bytes(&self) -> usize {
        self.slots
            .iter()
            .enumerate()
            .filter_map(|(idx, slot)| {
                slot.reg.get().map(|_| {
                    let (start, end) = self.segment_bounds(idx);
                    end - start
                })
            })
            .sum()
    }
}

enum HostRegistrations {
    Whole(HostRegistration),
    Segmented {
        device: DeviceId,
        read_only: bool,
        table: HostSegmentTable<HostRegistration>,
    },
}

/// A shared mapping of a host memfd, registered with CUDA so device copies read and write it
/// directly. Every registration holds the mapping too, so the memfd stays mapped until the last
/// deferred unregistration ran.
struct HostMapping {
    registrations: HostRegistrations,
    address: u64,
    bytes: usize,
    _memory: Arc<SharedMap>,
}

/// A shared mapping of a memfd into this process, unmapped when dropped.
struct SharedMap {
    address: usize,
    bytes: usize,
}

impl Drop for SharedMap {
    fn drop(&mut self) {
        // SAFETY: the last owner of this live mapping; no registration of it outlives it.
        unsafe { libc::munmap(self.address as *mut libc::c_void, self.bytes) };
    }
}

impl HostMapping {
    fn mmap_shared(
        descriptor: &OwnedFd,
        total_bytes: usize,
        writable: bool,
    ) -> Result<Arc<SharedMap>> {
        use std::os::fd::AsRawFd;

        if total_bytes == 0 {
            return Err(Error::Invalid(
                "host mapping must cover at least one byte".into(),
            ));
        }
        let protection = if writable {
            libc::PROT_READ | libc::PROT_WRITE
        } else {
            libc::PROT_READ
        };

        // SAFETY: a new shared mapping of a descriptor this call borrows; the mapping keeps the
        // storage alive after the descriptor closes.
        let address = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                total_bytes,
                protection,
                libc::MAP_SHARED,
                descriptor.as_raw_fd(),
                0,
            )
        };
        if address == libc::MAP_FAILED {
            return Err(Error::transport_source(
                "mapping host storage of the storage server",
                std::io::Error::last_os_error(),
            ));
        }

        Ok(Arc::new(SharedMap {
            address: address as usize,
            bytes: total_bytes,
        }))
    }

    /// Maps `total_bytes` of `descriptor` from its start, writable or read-only, and pins the full
    /// range in `device`'s context (`cuMemHostRegister_v2`).
    fn map(
        background: &Background,
        descriptor: &OwnedFd,
        total_bytes: usize,
        device: DeviceId,
        writable: bool,
    ) -> Result<Self> {
        let memory = Self::mmap_shared(descriptor, total_bytes, writable)?;
        let pointer = memory.address as *mut u8;

        // A read-only mapping registers for reads alone where the device supports it; elsewhere a
        // plain registration is used while the mmap itself remains `PROT_READ`.
        let read_only = !writable && HostRegistration::read_only_supported(device)?;
        // SAFETY: `[pointer, pointer + total_bytes)` is the whole of `memory`, which the
        // registration keeps mapped.
        let registration = unsafe {
            register_host_slice(
                background,
                device,
                read_only,
                Arc::clone(&memory),
                pointer,
                total_bytes,
            )
        }?;
        let base_address = registration.address();

        Ok(Self {
            registrations: HostRegistrations::Whole(registration),
            address: base_address,
            bytes: total_bytes,
            _memory: memory,
        })
    }

    /// Maps `total_bytes` of `descriptor` read-only (`MAP_SHARED | PROT_READ`) and registers the
    /// full range in `device`'s context for zero-copy read-only GPU kernel access
    /// ([`HostRegistration::device_mapped_read_only`]).
    fn map_device_mapped(
        background: &Background,
        descriptor: &OwnedFd,
        total_bytes: usize,
        device: DeviceId,
    ) -> Result<Self> {
        let memory = Self::mmap_shared(descriptor, total_bytes, false)?;
        let pointer = memory.address as *mut u8;
        // SAFETY: `[pointer, pointer + total_bytes)` is the whole of `memory`, which the
        // registration keeps mapped until after unregistration.
        let registration = unsafe {
            HostRegistration::device_mapped_read_only(
                background,
                device,
                Arc::clone(&memory),
                pointer,
                total_bytes,
            )
        }?;
        let base_address = registration.device_address();

        Ok(Self {
            registrations: HostRegistrations::Whole(registration),
            address: base_address,
            bytes: total_bytes,
            _memory: memory,
        })
    }

    /// Maps a unit-addressed host KV part covering `limit_units × part_bytes` once (`MAP_SHARED`,
    /// touching zero sparse pages) and incrementally registers only the segments covering
    /// `0..active_units`, releasing `driver_gate` between segments so live GPU work is never
    /// blocked across a multi-gigabyte monolithic `cuMemHostRegister_v2`.
    fn map_units(
        background: &Background,
        descriptor: &OwnedFd,
        (limit_units, active_units, part_bytes): (u32, u32, u64),
        target_segment_bytes: u64,
        device: DeviceId,
        writable: bool,
    ) -> Result<Self> {
        let part_len = usize::try_from(part_bytes)
            .map_err(|_| Error::Resource("host unit part_bytes exceeds usize"))?;
        let page_size = backing_page_size(descriptor);
        let segment_units =
            host_segment_units(part_bytes, limit_units, page_size, target_segment_bytes);
        let table = HostSegmentTable::new(limit_units, part_len, segment_units)?;
        let total_bytes = table.total_bytes;
        let memory = Self::mmap_shared(descriptor, total_bytes, writable)?;
        let read_only = !writable && HostRegistration::read_only_supported(device)?;
        let base_address = memory.address as u64;

        let mapping = Self {
            registrations: HostRegistrations::Segmented {
                device,
                read_only,
                table,
            },
            address: base_address,
            bytes: total_bytes,
            _memory: memory,
        };
        mapping.ensure_registered_units(background, active_units)?;
        Ok(mapping)
    }

    /// Ensures every fixed-stride segment covering `0..active_units` is registered with CUDA.
    /// Already-registered segments are skipped in O(1); newly active segments register one by one,
    /// releasing `driver_gate` between segments.
    ///
    /// Before prefaulting each newly active segment of `len` bytes:
    /// - checks `should_abort()` (propagated into every 2 MiB `madvise` chunk as well);
    /// - when `min_available_bytes > 0`, verifies [`platform::host::available_pin_memory`] still
    ///   exceeds `len + min_available_bytes` so a host-tier registration never drives the host
    ///   below the Storage Server's configured `host_reserve` into direct-reclaim stalls or OOM.
    fn ensure_registered_units_guarded(
        &self,
        background: &Background,
        active_units: u32,
        min_available_bytes: u64,
        should_abort: &dyn Fn() -> bool,
    ) -> Result<()> {
        let HostRegistrations::Segmented {
            device,
            read_only,
            table,
        } = &self.registrations
        else {
            return Ok(());
        };
        let base = self._memory.address as *mut u8;
        let prefault_chunk = DeviceAllocation::granularity(background, *device)
            .ok()
            .filter(|&g| g > 0);
        table.ensure_units_with_prefault(
            active_units,
            should_abort,
            |offset, len| {
                if min_available_bytes > 0 {
                    let available = platform::host::available_pin_memory().map_err(|err| {
                        platform::Error::HostMemory(format!(
                            "reading available host memory before registering {len} bytes: {err}"
                        ))
                    })?;
                    let required = (len as u64).saturating_add(min_available_bytes);
                    if available < required {
                        return Err(platform::Error::HostMemory(format!(
                            "pinning {len}-byte host segment requires {required} bytes available \
                             (including {min_available_bytes}-byte host reserve), but only \
                             {available} bytes remain"
                        ))
                        .into());
                    }
                }
                // SAFETY: `[base + offset, base + offset + len)` lies strictly within
                // `self._memory`, which stays mapped for the lifetime of `&self`.
                unsafe {
                    HostRegistration::prefault_range_chunked(
                        base.add(offset),
                        len,
                        *read_only,
                        prefault_chunk.unwrap_or(len),
                        should_abort,
                    )?;
                }
                Ok(())
            },
            |offset, len| {
                // SAFETY: `[base + offset, base + offset + len)` lies strictly within
                // `self._memory`, which the registration keeps mapped, fixed-stride slots never
                // overlap, and `prefault_range_chunked` ran immediately before acquiring `slot.init`.
                unsafe {
                    HostRegistration::register_prefaulted(
                        background,
                        *device,
                        Arc::clone(&self._memory),
                        base.add(offset),
                        len,
                        *read_only,
                    )
                    .map_err(Into::into)
                }
            },
        )
    }

    fn ensure_registered_units(&self, background: &Background, active_units: u32) -> Result<()> {
        self.ensure_registered_units_guarded(background, active_units, 0, &|| false)
    }

    /// Resolves `[offset, offset + bytes)` within a single live CUDA host registration.
    ///
    /// The range resolves against registrations made already and registers nothing: a copy
    /// that addresses host pages runs beside online steps, where no driver call may run, and
    /// the owner registers the segments of the units before the Storage Server makes them active
    /// ([`Storage::ensure_host_units`]).
    ///
    /// # Errors
    ///
    /// When the range crosses a segment boundary; a range in a segment that was not registered
    /// is an [`Error::Invariant`], since every unit a scheduler holds was registered first.
    fn slice_range(&self, offset: usize, bytes: usize) -> Result<DeviceRange> {
        match &self.registrations {
            HostRegistrations::Whole(registration) => {
                Ok(DeviceRange::from(registration).slice(offset, bytes)?)
            }
            HostRegistrations::Segmented { table, .. } => {
                let (idx, rel_offset) = table.segment_index_for(offset, bytes)?;
                let reg = table.registered(idx).ok_or_else(|| {
                    Error::Invariant(format!(
                        "host bytes [{offset}..{}) lie in segment {idx}, which was not registered \
                         before its units became active",
                        offset + bytes
                    ))
                })?;
                Ok(DeviceRange::from(reg).slice(rel_offset, bytes)?)
            }
        }
    }

    fn registered_bytes(&self) -> usize {
        match &self.registrations {
            HostRegistrations::Whole(_) => self.bytes,
            HostRegistrations::Segmented { table, .. } => table.registered_bytes(),
        }
    }

    fn primary_range(&self) -> DeviceRange {
        match &self.registrations {
            HostRegistrations::Whole(registration) => DeviceRange::from(registration),
            // Segmented host-tier mappings hold independent per-segment UVA registrations and are
            // addressed strictly per segment through [`Storage::host_lease`], never as one
            // cross-segment `DeviceRange`.
            HostRegistrations::Segmented { .. } => DeviceRange::EMPTY,
        }
    }
}

impl Storage {
    /// Ledger-backed process-private device storage on `device`, carved from `platform::private`
    /// (`Item::Private` for serving ranks, `Item::Shadow` for the shadow sandbox). Contents are
    /// uninitialized.
    pub(crate) fn linear(
        background: &Background,
        device: DeviceId,
        bytes: usize,
    ) -> Result<Arc<Self>> {
        let allocation = private::allocate(background, device, bytes)?;

        Ok(Arc::new(Self {
            kind: Kind::Private(allocation),
            peer_mask: Lease::peer_mask_from_devices(&[device]),
        }))
    }

    /// Device storage that other processes and devices can map in place, with read-write access
    /// for `device` and every device in `access`. The length is rounded up to the allocation
    /// granularity. Contents are uninitialized.
    pub(crate) fn exportable(
        background: &Background,
        device: DeviceId,
        bytes: usize,
        access: &[DeviceId],
    ) -> Result<Arc<Self>> {
        let allocation = DeviceAllocation::exportable(background, device, bytes, access)?;
        let peer_mask = Lease::peer_mask_from_devices(allocation.access());

        Ok(Arc::new(Self {
            kind: Kind::Device(allocation),
            peer_mask,
        }))
    }

    /// The devices of `served`, the CUDA devices this process serves (`EngineArgs::devices`),
    /// other than `device` that can address `device`'s storage: the devices a rank's storage
    /// grants access to, so readers on those devices in this process copy from it.
    ///
    /// A grant costs the driver state of every mapping on the device it is given to, which a
    /// mapping of a GPU's whole KV cache makes a share of that device's storage that no quota
    /// counts. A device the process does not serve reads nothing of its ranks, and may serve
    /// another deployment, so it is granted nothing whether the process can see it or not.
    pub(crate) fn peers(device: DeviceId, served: &[DeviceId]) -> Result<Vec<DeviceId>> {
        let mut peers = Vec::new();

        for &peer in served {
            if peer != device && !peers.contains(&peer) && peer.can_access_peer(device)? {
                peers.push(peer);
            }
        }
        Ok(peers)
    }

    /// Device storage partitioned into a single contiguous VMM [`DualMapping`] according to
    /// `segments` (`DualReadOnly`, `Guard`, `ReadWrite`), none mapped yet, addressed by `device`
    /// and every device in `access` once mapped.
    pub(crate) fn segmented(
        background: &Background,
        device: DeviceId,
        segments: &[(usize, SegmentKind)],
        access: &[DeviceId],
        runtime: Option<Arc<dyn DeviceRuntime>>,
        cancel: Option<Arc<CancelSignal>>,
    ) -> Result<Arc<Self>> {
        let mapping =
            DualMapping::<SegmentPayload>::reserve_carrying(background, device, segments, access)?;
        let range = DeviceRange::from(&mapping);
        let view = mapping.view();
        let peer_mask = Lease::peer_mask_from_devices(mapping.access());

        Ok(Arc::new(Self {
            kind: Kind::Segmented {
                device,
                range,
                view,
                mapping: Box::new(Mutex::new(mapping)),
                unmap_done: Condvar::new(),
                runtime,
                cancel,
            },
            peer_mask,
        }))
    }

    /// Returns the explicit epoch [`CancelSignal`] bound to this storage, if segmented with one.
    pub(crate) fn cancel(&self) -> Option<&Arc<CancelSignal>> {
        match &self.kind {
            Kind::Segmented { cancel, .. } => cancel.as_ref(),
            _ => None,
        }
    }

    fn segment_slot_info(&self, index: usize) -> Option<(DeviceId, u64, u64, SegmentKind)> {
        match &self.kind {
            Kind::Segmented { device, view, .. } => Some((
                *device,
                view.segment_offset(index)? as u64,
                view.segment_reserved(index)? as u64,
                view.segment_kind(index)?,
            )),
            _ => None,
        }
    }

    fn register_slot_in(
        self: &Arc<Self>,
        registry: &Arc<DeviceBufferRegistry>,
        device: DeviceId,
        (offset, bytes): (u64, u64),
        kind: SegmentKind,
        key: Key,
        gpu: [u8; 16],
    ) -> Option<BufferRegistration> {
        if bytes == 0 || kind == SegmentKind::Guard {
            return None;
        }
        Some(registry.register(
            key,
            LiveDeviceBuffer::from_storage(
                device,
                gpu,
                Arc::downgrade(self),
                offset,
                bytes,
                kind == SegmentKind::DualReadOnly,
                true,
            ),
        ))
    }

    /// Registers mapped segment `index` in `registry` under `(key, gpu)` for same-PID zero-IPC
    /// `LocalCopy` transfers.
    ///
    /// The registration stays attached to segment `index`'s physical handle across `park_range`,
    /// `move_segments_range`, `map_parked_indices`, and `release_segments`, guaranteeing every
    /// VMM unmap detaches the registration and drains all in-flight copies BEFORE `cuMemUnmap`.
    pub(crate) fn register_segment_buffer(
        self: &Arc<Self>,
        registry: &Arc<DeviceBufferRegistry>,
        index: usize,
        key: Key,
        gpu: [u8; 16],
        bytes: u64,
    ) {
        if bytes == 0 {
            return;
        }
        let Some((device, offset, reserved, kind)) = self.segment_slot_info(index) else {
            return;
        };
        let effective_len = bytes.min(reserved);
        let Some(reg) =
            self.register_slot_in(registry, device, (offset, effective_len), kind, key, gpu)
        else {
            return;
        };
        let binding = SegmentBufferBinding {
            registry: Arc::clone(registry),
            key,
            gpu,
            bytes: effective_len,
            registration: Some(reg),
        };
        let dropped = match &self.kind {
            Kind::Segmented { mapping, .. } => {
                let mut guard = lock(mapping);
                if let Some(payload) = guard.payload_or_default_mut(index) {
                    payload.buffer.replace(binding)
                } else {
                    Some(binding)
                }
            }
            _ => Some(binding),
        };
        drop(dropped);
    }

    /// Unregisters every segment buffer from `DeviceBufferRegistry` without blocking (used on
    /// `StorageClient` teardown, where any active copy still pins `Arc<Storage>` until finished).
    pub(crate) fn unregister_all_buffers(&self) {
        let regs: Vec<BufferRegistration> = match &self.kind {
            Kind::Segmented { mapping, .. } => {
                let mut guard = lock(mapping);
                guard
                    .payloads_mut()
                    .filter_map(|(_, payload)| {
                        payload.buffer.as_mut().and_then(|b| b.registration.take())
                    })
                    .collect()
            }
            _ => return,
        };
        drop(regs);
    }

    /// Verifies `fence` matches this storage's device, detaches `DeviceBufferRegistry`
    /// registrations for `indices`, blocks OUTSIDE all storage and registry mutexes until every
    /// in-flight in-process copy referencing them has completed (`CopyTicket::wait()` + lease
    /// drop), and returns a linear [`PreparedUnmap`] permit authorizing VMM unmap/park/move.
    pub(crate) fn prepare_unmap<'a>(
        &'a self,
        indices: Vec<usize>,
        remove_bindings: bool,
        fence: &'a StreamFence,
    ) -> Result<PreparedUnmap<'a>> {
        self.prepare_unmap_inner(indices, None, remove_bindings, fence)
    }

    /// Like [`Self::prepare_unmap`] for a contiguous segment range `[start, start + count)`,
    /// producing a linear [`PreparedUnmap`] permit accepted by [`Self::park_range`] and
    /// [`Self::move_segments_range`].
    pub(crate) fn prepare_unmap_range<'a>(
        &'a self,
        start: usize,
        count: usize,
        remove_bindings: bool,
        fence: &'a StreamFence,
    ) -> Result<PreparedUnmap<'a>> {
        let indices: Vec<usize> = (start..start.saturating_add(count)).collect();
        self.prepare_unmap_inner(indices, Some((start, count)), remove_bindings, fence)
    }

    fn prepare_unmap_inner<'a>(
        &'a self,
        indices: Vec<usize>,
        contiguous_range: Option<(usize, usize)>,
        remove_bindings: bool,
        fence: &'a StreamFence,
    ) -> Result<PreparedUnmap<'a>> {
        let (regs, dropped_bindings, cancel) = match &self.kind {
            Kind::Segmented {
                device,
                mapping,
                cancel,
                ..
            } => {
                if fence.device() != *device {
                    return Err(Error::Invalid(format!(
                        "StreamFence for {} cannot authorize VMM unmap on storage device {device}",
                        fence.device(),
                    )));
                }
                if indices.is_empty() {
                    return Ok(PreparedUnmap {
                        storage: self,
                        fence,
                        indices,
                        contiguous_range,
                    });
                }
                let mut guard = lock(mapping);
                let mut regs = Vec::new();
                let mut dropped = Vec::new();
                for &idx in &indices {
                    if let Some(payload) = guard.payload_mut(idx) {
                        if remove_bindings {
                            if let Some(mut binding) = payload.buffer.take() {
                                if let Some(reg) = binding.registration.take() {
                                    regs.push(reg);
                                }
                                dropped.push(binding);
                            }
                        } else if let Some(reg) =
                            payload.buffer.as_mut().and_then(|b| b.registration.take())
                        {
                            regs.push(reg);
                        }
                    }
                }
                (regs, dropped, cancel.as_deref())
            }
            _ => {
                return Err(Error::Invariant("the storage is not segmented".into()));
            }
        };
        drop(dropped_bindings);
        let count = regs.len();
        let waited = drain_registrations(regs, cancel)?;
        let drain_ms = waited.as_millis() as u64;
        if drain_ms > 0 {
            tracing::info!(
                segments = count,
                drain_ms,
                "drained active in-process LocalCopy leases before VMM unmap"
            );
        }
        Ok(PreparedUnmap {
            storage: self,
            fence,
            indices,
            contiguous_range,
        })
    }

    fn reregister_moved_slots(self: &Arc<Self>, pending: Vec<PendingReregister>) {
        if pending.is_empty() {
            return;
        }
        let mut created = Vec::with_capacity(pending.len());
        for (dst_idx, registry, key, gpu, bytes) in pending {
            if let Some((device, offset, _reserved, kind)) = self.segment_slot_info(dst_idx)
                && let Some(reg) =
                    self.register_slot_in(&registry, device, (offset, bytes), kind, key, gpu)
            {
                created.push((dst_idx, key, gpu, reg));
            }
        }
        if created.is_empty() {
            return;
        }
        let rejected: Vec<BufferRegistration> = match &self.kind {
            Kind::Segmented { mapping, .. } => {
                let mut guard = lock(mapping);
                created
                    .into_iter()
                    .filter_map(|(dst_idx, key, gpu, reg)| {
                        install_registration(&mut guard, dst_idx, key, gpu, reg)
                    })
                    .collect()
            }
            _ => created.into_iter().map(|(_, _, _, reg)| reg).collect(),
        };
        drop(rejected);
    }

    /// Creates the storage of segment `index`, this process's own, and returns its descriptor.
    /// Contents are uninitialized. Retained segments are created by the Storage Server instead
    /// and mapped through [`Storage::import_segments`].
    ///
    /// Allocates the exportable [`PhysicalAllocation`] outside `mapping` so
    /// `private::lock_device_window` is never acquired while holding `mapping` (preserving strict
    /// acyclicity against deferred `Spare::drop` unmaps on `cuda-reclaim`).
    pub(crate) fn create_segment(&self, background: &Background, index: usize) -> Result<OwnedFd> {
        let Kind::Segmented {
            device,
            view,
            mapping,
            unmap_done,
            ..
        } = &self.kind
        else {
            return Err(Error::Invariant("the storage is not segmented".into()));
        };
        let Some(reserved) = view.segment_reserved(index) else {
            return Err(Error::Invalid(format!("segment {index} does not exist")));
        };
        if view.segment_kind(index) == Some(SegmentKind::Guard) {
            return Err(Error::Invalid(format!(
                "segment {index} is a Guard hole and cannot be mapped"
            )));
        }
        if view.is_mapped(index) {
            return Err(Error::Invalid(format!("segment {index} is already mapped")));
        }
        let (created, descriptor) = PhysicalAllocation::create(background, *device, reserved)?;
        lock_when_slots_ready(mapping, unmap_done, &[index])
            .map_created_segment(background, index, created)?;
        Ok(descriptor)
    }

    /// Shared local-segment creation helper that books `Item::Private` bytes and creates physical
    /// pages OUTSIDE `mapping` mutex (so neither quota RPCs nor `private::lock_device_window` ever
    /// execute under `mapping`), then maps the pre-created allocation under `mapping`.
    fn create_segment_local_bytes(
        &self,
        background: &Background,
        index: usize,
        requested: Option<usize>,
    ) -> Result<()> {
        let Kind::Segmented {
            device,
            view,
            mapping,
            unmap_done,
            ..
        } = &self.kind
        else {
            return Err(Error::Invariant(
                "local segment allocation requires segmented storage".into(),
            ));
        };
        let Some(reserved) = view.segment_reserved(index) else {
            return Err(Error::Invalid(format!("segment {index} does not exist")));
        };
        if view.segment_kind(index) == Some(SegmentKind::Guard) {
            return Err(Error::Invalid(format!(
                "segment {index} is a Guard hole and cannot be mapped"
            )));
        }
        let bytes = requested.unwrap_or(reserved);
        if bytes == 0 || bytes > reserved {
            return Err(Error::Invalid(format!(
                "segment {index} cannot map {bytes} bytes within {reserved} reserved bytes"
            )));
        }
        let reservation = private::reserve(*device, bytes as u64, private::NvmlPresence::Counted)
            .map_err(map_private_reserve_error)?;
        Self::create_segment_reserved(
            background,
            *device,
            mapping,
            unmap_done,
            index,
            bytes,
            reservation,
        )
    }

    /// Creates the storage of segment `index` of `mapping` over `reservation`, the bytes its
    /// caller booked: nothing is stated to the Storage Server here. Physical allocation runs
    /// outside `mapping` so `private::lock_device_window` is never acquired under `mapping`; a
    /// refused creation drops the reservation outside the mutex, which gives its bytes back.
    fn create_segment_reserved(
        background: &Background,
        device: DeviceId,
        mapping: &Mutex<DualMapping<SegmentPayload>>,
        unmap_done: &Condvar,
        index: usize,
        bytes: usize,
        reservation: PrivateReservation,
    ) -> Result<()> {
        let local = match LocalAllocation::create(background, device, bytes, reservation) {
            Ok(local) => local,
            Err((error, reservation)) => {
                drop(reservation);
                return Err(map_private_reserve_error(error));
            }
        };
        lock_when_slots_ready(mapping, unmap_done, &[index])
            .map_local_segment(background, index, local)
            .map_err(map_private_reserve_error)
    }

    /// Creates process-local (non-exported) physical storage for segment `index` inside a
    /// segmented mapping (e.g., ephemeral `MutableArena` or step-page segments that are never
    /// retained at StorageServer).
    pub(crate) fn create_segment_local(&self, background: &Background, index: usize) -> Result<()> {
        self.create_segment_local_bytes(background, index, None)
    }

    /// Maps process-local physical slabs from the resident host's [`platform::runtime::SlabPool`]
    /// into segment `index` at `offset = 0` when a `DeviceRuntime` with physical VMM slabs is
    /// active. The private reservation covers the entire physical lease,
    /// including acquisition and teardown.
    ///
    /// Executes slab acquisition and `private::reserve` outside `mapping` mutex and attaches the
    /// `(SlabLease, PrivateReservation)` directly to the physical segment's [`SegmentPayload`].
    pub(crate) fn create_segment_local_pooled(
        &self,
        background: &Background,
        index: usize,
        epoch: u64,
        bytes: usize,
    ) -> Result<()> {
        let Kind::Segmented {
            device,
            mapping,
            unmap_done,
            runtime,
            ..
        } = &self.kind
        else {
            return Err(Error::Invariant(
                "local segment allocation requires segmented storage".into(),
            ));
        };
        if bytes > 0
            && let Some(runtime) = runtime
        {
            let pool = runtime.slab_pool();
            // Slab creation contributes to created_bytes, so subtracting
            // this reservation from an NVML sample would count it twice.
            let reservation =
                private::reserve(*device, bytes as u64, private::NvmlPresence::Excluded)
                    .map_err(map_private_reserve_error)?;
            let lease = match pool.slab_bytes(background, *device) {
                Ok(slab_bytes) if slab_bytes > 0 && bytes.is_multiple_of(slab_bytes) => {
                    pool.acquire_slabs(background, EpochId(epoch), *device, bytes / slab_bytes)?
                }
                _ => pool.acquire_sized(background, EpochId(epoch), *device, bytes, 1)?,
            };
            let allocs: Option<Vec<Arc<platform::PhysicalAllocation>>> = lease
                .slabs()
                .iter()
                .map(|slab| slab.physical_allocation())
                .collect();
            if let Some(allocs) = allocs {
                let payload = SegmentPayload {
                    slab: Some((lease, reservation)),
                    buffer: None,
                };
                return match lock_when_slots_ready(mapping, unmap_done, &[index])
                    .map_allocation_segments_with(background, vec![(index, allocs, Some(payload))])
                {
                    Ok(()) => Ok(()),
                    Err((error, returned_payloads)) => {
                        drop(returned_payloads);
                        Err(error.into())
                    }
                };
            }
        }
        self.create_segment_local(background, index)
    }

    /// Creates storage of this process alone at the start of segment `index`, whose reserved
    /// length holds it: addresses a segmented storage reserves past its retained parts, which
    /// its owner maps only while it needs them. The storage is the bytes of `reservation`,
    /// which its caller booked on the storage's device ([`private::reserve`]) where a raise of
    /// the device's quota may wait for memory, so creating it states nothing to the Storage
    /// Server and never waits. Released by [`Storage::release_segments`], as a retained
    /// segment is, which gives the reservation back.
    ///
    /// # Errors
    ///
    /// A storage that is not segmented, a segment that does not exist, is a guard or reserves
    /// fewer addresses than the reservation's bytes, a reservation of another device, or the
    /// driver's refusal of the storage. The reservation is given back.
    pub(crate) fn create_within(
        &self,
        background: &Background,
        index: usize,
        reservation: PrivateReservation,
    ) -> Result<()> {
        let Kind::Segmented {
            device,
            view,
            mapping,
            unmap_done,
            ..
        } = &self.kind
        else {
            return Err(Error::Invariant(
                "local segment allocation requires segmented storage".into(),
            ));
        };
        let Some(reserved) = view.segment_reserved(index) else {
            return Err(Error::Invalid(format!("segment {index} does not exist")));
        };
        if view.segment_kind(index) == Some(SegmentKind::Guard) {
            return Err(Error::Invalid(format!(
                "segment {index} is a Guard hole and cannot be mapped"
            )));
        }
        if reservation.device() != *device {
            return Err(Error::Invariant(format!(
                "segment {index} of a storage on {device} cannot map storage reserved on {}",
                reservation.device()
            )));
        }
        let bytes = usize::try_from(reservation.bytes())
            .map_err(|_| Error::Invalid("reserved storage larger than memory".into()))?;
        if bytes == 0 || bytes > reserved {
            return Err(Error::Invalid(format!(
                "segment {index} cannot map {bytes} bytes within {reserved} reserved bytes"
            )));
        }
        Self::create_segment_reserved(
            background,
            *device,
            mapping,
            unmap_done,
            index,
            bytes,
            reservation,
        )
    }

    /// Maps each segment of `imports`, an `(index, descriptor)` of storage another process created
    /// and the Storage Server retains, under one entry of the device's context
    /// (`DualMapping::import_segments`).
    pub(crate) fn import_segments(
        &self,
        background: &Background,
        imports: &[(usize, &OwnedFd)],
    ) -> Result<()> {
        if imports.is_empty() {
            return Ok(());
        }
        let indices: Vec<usize> = imports.iter().map(|&(index, _)| index).collect();
        match &self.kind {
            Kind::Segmented {
                mapping,
                unmap_done,
                ..
            } => Ok(lock_when_slots_ready(mapping, unmap_done, &indices)
                .import_segments(background, imports)?),
            _ => Err(Error::Invariant("the storage is not segmented".into())),
        }
    }

    /// Unmaps every segment authorized by `permit` in one context entry, then releases their
    /// physical handles and retires detached [`SegmentPayload`]s onto `cuda-reclaim` outside the
    /// mapping mutex.
    ///
    /// Consumes a [`PreparedUnmap`] minted by [`Self::prepare_unmap`], guaranteeing at compile
    /// time that both GPU stream work (`StreamFence`) and in-process `LocalCopy` leases have
    /// already drained before `cuMemUnmap`.
    ///
    /// The handles are released on the release thread. The returned [`PendingRelease`] resolves
    /// once the driver has them back: a caller that goes on to state the give-back to the Storage
    /// Server passes it to [`await_returned`] first.
    pub(crate) fn release_segments(
        &self,
        reclaim: &Reclaim,
        permit: PreparedUnmap<'_>,
    ) -> Result<PendingRelease<()>> {
        permit.verify_owner(self)?;
        if permit.indices.is_empty() {
            return Ok(PendingRelease::ready(()));
        }
        let (mut released, payloads) =
            match &self.kind {
                Kind::Segmented { mapping, .. } => lock(mapping)
                    .take_release_segments_with_payloads(reclaim, permit.fence, &permit.indices)?,
                _ => return Err(Error::Invariant("the storage is not segmented".into())),
            };
        for mut payload in payloads {
            payload.retire(&mut released);
        }
        Ok(released.release()?)
    }

    /// Detaches every segment authorized by `permit` from [`DualMapping`] and [`DualView`] in
    /// host memory without executing `cuMemUnmap`, returning a [`DetachedStorageUnmap`] that runs
    /// `cuMemUnmap` and queues `cuMemRelease` outside all mapping, VMM-gate, and structural locks.
    pub(crate) fn detach_release_segments(
        self: &Arc<Self>,
        permit: PreparedUnmap<'_>,
    ) -> Result<DetachedStorageUnmap> {
        permit.verify_owner(self)?;
        if permit.indices.is_empty() {
            return Ok(DetachedStorageUnmap::empty(Arc::clone(self)));
        }
        let detached = match &self.kind {
            Kind::Segmented { mapping, .. } => {
                lock(mapping).detach_release_segments(permit.fence, &permit.indices)?
            }
            _ => return Err(Error::Invariant("the storage is not segmented".into())),
        };
        Ok(DetachedStorageUnmap {
            storage: Arc::clone(self),
            detached: Some(detached),
        })
    }

    /// Zeroes contiguous mapped segments `[start, start + count)` on `stream` and awaits
    /// completion before returning, using [`Self::write_lease_at`] for hardware read-only
    /// [`SegmentKind::DualReadOnly`] segments and [`Self::lease`] for [`SegmentKind::ReadWrite`]
    /// segments.
    ///
    /// Guarantees recycled physical HBM handles (from `ParkRange`, `SplitRestore` with
    /// `park_into_free`, or `MoveRange`) never carry stale bit patterns (such as prior FP32
    /// recurrent state forming BF16 NaNs) into newly mapped pages before any kernel or transfer
    /// reads them.
    fn zero_segments(self: &Arc<Self>, start: usize, count: usize, stream: &Stream) -> Result<()> {
        if count == 0 {
            return Ok(());
        }
        let view = match &self.kind {
            Kind::Segmented { view, .. } => view,
            _ => {
                return Err(Error::Invariant(
                    "segment zeroing requires a dual-segmented storage".into(),
                ));
            }
        };
        let mut filled = Event::recording(stream);
        for index in start..start.saturating_add(count) {
            let offset = view.segment_offset(index).ok_or_else(|| {
                Error::Invariant(format!("segment {index} missing offset during zeroing"))
            })? as u64;
            let length = view.segment_reserved(index).ok_or_else(|| {
                Error::Invariant(format!(
                    "segment {index} missing reserved length during zeroing"
                ))
            })? as u64;
            let kind = view.segment_kind(index).ok_or_else(|| {
                Error::Invariant(format!("segment {index} missing kind during zeroing"))
            })?;
            match kind {
                SegmentKind::DualReadOnly => {
                    let write = self.write_lease_at(offset, length)?;
                    filled.join(platform::fill_u8(&write, 0, stream)?)?;
                }
                SegmentKind::ReadWrite => {
                    let range = self.lease().slice(offset, length)?;
                    filled.join(platform::fill_u8(&range, 0, stream)?)?;
                }
                SegmentKind::Guard => {
                    return Err(Error::Invariant(format!(
                        "refusing to zero guard segment {index}"
                    )));
                }
            }
        }
        filled.wait()?;
        Ok(())
    }

    /// Executes a verified [`hlse_core::dual_pool::DualPoolOutput::MapFree`] VMM mapping outside
    /// `Mutex<KvStorage>` and zeroes every newly mapped segment on `stream` before exposing them.
    /// Only parked (already-fenced) handles are mapped here; retiring outputs (`MoveRange`,
    /// `ParkRange`, `Relocated`, `Unaliased`) are refused and must pass through
    /// [`Self::apply_dual_retire_output`] with a [`StreamFence`].
    pub(crate) fn apply_dual_map_free(
        self: &Arc<Self>,
        background: &Background,
        output: &hlse_core::dual_pool::DualPoolOutput,
        stream: &Stream,
    ) -> Result<()> {
        use hlse_core::dual_pool::DualPoolOutput;
        match output {
            DualPoolOutput::MapFree {
                dst_start,
                parked_indices,
                ..
            } => {
                self.map_parked_indices(background, *dst_start, parked_indices)?;
                if let Err(error) = self.zero_segments(*dst_start, parked_indices.len(), stream) {
                    let _ = StreamFence::synchronize_stream(background, stream);
                    return Err(crate::error::rollback_error(
                        true,
                        format!(
                            "zeroing newly mapped free-pool segments [{}..{}) failed ({error})",
                            dst_start,
                            dst_start.saturating_add(parked_indices.len()),
                        ),
                    ));
                }
                Ok(())
            }
            other => Err(Error::Invariant(format!(
                "DualPoolOutput {other:?} is not a MapFree VMM operation"
            ))),
        }
    }

    /// Executes a verified retiring [`hlse_core::dual_pool::DualPoolOutput`] (`MoveRange`,
    /// `ParkRange`, `Relocated`, or `Unaliased`) outside `Mutex<KvStorage>`, draining all
    /// in-process `LocalCopy` leases and verifying `fence` before issuing `cuMemUnmap`. For
    /// `MoveRange`, zeroes every newly mapped destination segment on `stream` before returning.
    pub(crate) fn apply_dual_retire_output(
        self: &Arc<Self>,
        background: &Background,
        output: &hlse_core::dual_pool::DualPoolOutput,
        fence: &StreamFence,
        stream: &Stream,
    ) -> Result<()> {
        use hlse_core::dual_pool::{DualPoolOutput, Subregion};
        match output {
            DualPoolOutput::MoveRange {
                src_start,
                dst_start,
                count,
                ..
            } => {
                let permit = self.prepare_unmap_range(*src_start, *count, false, fence)?;
                self.move_segments_range(background, permit, *dst_start)?;
                if let Err(error) = self.zero_segments(*dst_start, *count, stream) {
                    let _ = StreamFence::synchronize_stream(background, stream);
                    return Err(crate::error::rollback_error(
                        true,
                        format!(
                            "zeroing newly migrated segments [{}..{}) failed ({error})",
                            dst_start,
                            dst_start.saturating_add(*count),
                        ),
                    ));
                }
                Ok(())
            }
            DualPoolOutput::ParkRange {
                src_start,
                count,
                push_front,
                ..
            } => {
                let permit = self.prepare_unmap_range(*src_start, *count, false, fence)?;
                self.park_range(background, permit, *push_front, true)
            }
            DualPoolOutput::Relocated {
                subregion,
                parked,
                aliases,
            } => self.relocate_segments(
                background,
                fence,
                parked,
                aliases,
                matches!(subregion, Subregion::Immutable),
            ),
            DualPoolOutput::Unaliased { slots, .. } => {
                self.unalias_segments(background, fence, slots)
            }
            other => Err(Error::Invariant(format!(
                "DualPoolOutput {other:?} is not a retiring VMM remap operation"
            ))),
        }
    }

    /// Migrates the contiguous mapped segments authorized by `permit` directly into unmapped
    /// segments `[dst_start, dst_start + count)` in LIFO tail order in one batched VMM call.
    ///
    /// Consumes a contiguous [`PreparedUnmap`] minted by [`Self::prepare_unmap_range`], then
    /// retires any orphaned handles and detached payloads together onto `cuda-reclaim` before
    /// re-registering moved handles (or surviving intact handles on failure) at their exact slot
    /// virtual addresses outside the mapping mutex.
    pub(crate) fn move_segments_range(
        self: &Arc<Self>,
        background: &Background,
        permit: PreparedUnmap<'_>,
        dst_start: usize,
    ) -> Result<()> {
        let (src_start, count, fence) = permit.into_range(self)?;
        if count == 0 {
            return Ok(());
        }
        let dst_indices: Vec<usize> = (dst_start..dst_start.saturating_add(count)).collect();
        let (mut commit, pending) = match &self.kind {
            Kind::Segmented {
                mapping,
                unmap_done,
                ..
            } => {
                let mut guard = lock_when_slots_ready(mapping, unmap_done, &dst_indices);
                let commit = guard
                    .move_segments_range_commit(background, fence, src_start, dst_start, count);
                let reregister_indices: Vec<usize> = if commit.result.is_ok() {
                    dst_indices
                } else {
                    commit.intact_indices.clone()
                };
                let pending = pending_reregister_for(&guard, &reregister_indices);
                (commit, pending)
            }
            _ => {
                return Err(Error::Invariant(
                    "segment range migration requires a dual-segmented storage".into(),
                ));
            }
        };
        // Retire every detached payload (`SlabLease` + `PrivateReservation`) into
        // `commit.orphaned` BEFORE queuing release so private reservations lower strictly after
        // `cuMemRelease` returns physical HBM on `cuda-reclaim`.
        for mut payload in commit.detached_payloads {
            payload.retire(&mut commit.orphaned);
        }
        if let Ok(released) = commit.orphaned.release() {
            released.into_detached();
        }
        self.reregister_moved_slots(pending);
        Ok(commit.result?)
    }

    /// Unmaps the contiguous mapped segments authorized by `permit` in one batched VMM call and
    /// parks their physical handles (with their [`SegmentPayload`]s) in the [`DualMapping`]
    /// shared free pool.
    ///
    /// Consumes a contiguous [`PreparedUnmap`] minted by [`Self::prepare_unmap_range`],
    /// preserving each handle's `(key, gpu)` metadata on the parked entry so
    /// [`Self::map_parked_indices`] can re-register it at its next mapped VA slot.
    pub(crate) fn park_range(
        self: &Arc<Self>,
        background: &Background,
        permit: PreparedUnmap<'_>,
        front: bool,
        reverse: bool,
    ) -> Result<()> {
        let (start, count, fence) = permit.into_range(self)?;
        if count == 0 {
            return Ok(());
        }
        let (mut commit, pending) = match &self.kind {
            Kind::Segmented { mapping, .. } => {
                let mut guard = lock(mapping);
                let commit =
                    guard.park_range_commit(background, fence, start, count, front, reverse);
                let pending = if commit.result.is_ok() {
                    Vec::new()
                } else {
                    pending_reregister_for(&guard, &commit.intact_indices)
                };
                (commit, pending)
            }
            _ => {
                return Err(Error::Invariant(
                    "segment parking requires a dual-segmented storage".into(),
                ));
            }
        };
        // Retire every detached payload (`SlabLease` + `PrivateReservation`) into
        // `commit.orphaned` BEFORE queuing release so private reservations lower strictly after
        // `cuMemRelease` returns physical HBM on `cuda-reclaim`.
        for mut payload in commit.detached_payloads {
            payload.retire(&mut commit.orphaned);
        }
        if let Ok(released) = commit.orphaned.release() {
            released.into_detached();
        }
        self.reregister_moved_slots(pending);
        Ok(commit.result?)
    }

    /// Phase 1 of page relocation (`DualPoolOutput::Relocated`): unmaps and parks every borrowed
    /// segment in `parked` (ascending) into the free pool (`front` for `Immutable`, back for
    /// `Mutable`), then maps each moving handle at `src` a second time at hole `dst` for every
    /// `(src, dst)` in `aliases` with access grants, re-registering each `dst` in
    /// `DeviceBufferRegistry`.
    pub(crate) fn relocate_segments(
        self: &Arc<Self>,
        background: &Background,
        fence: &StreamFence,
        parked: &[usize],
        aliases: &[(usize, usize)],
        front: bool,
    ) -> Result<()> {
        if parked.is_empty() && aliases.is_empty() {
            return Ok(());
        }
        let permit = self.prepare_unmap(parked.to_vec(), false, fence)?;
        let (mut park_commit, alias_result, pending) = match &self.kind {
            Kind::Segmented { mapping, .. } => {
                let mut guard = lock(mapping);
                // `DualPool::relocate` prepends `parked` (ascending) to the front of `free_slots`
                // for `Immutable` (`reverse = true` with `push_front` keeps ascending order) and
                // appends `parked` (ascending) to the back for `Mutable` (`reverse = false`).
                let commit = guard.park_indices_commit(
                    background,
                    permit.fence,
                    &permit.indices,
                    front,
                    front,
                );
                if commit.result.is_err() {
                    let pending = pending_reregister_for(&guard, &commit.intact_indices);
                    (commit, Ok(()), pending)
                } else {
                    let alias_res = guard.alias_segments(background, aliases);
                    let pending = if alias_res.is_ok() {
                        let dsts: Vec<usize> = aliases.iter().map(|&(_, dst)| dst).collect();
                        pending_reregister_for(&guard, &dsts)
                    } else {
                        Vec::new()
                    };
                    (commit, alias_res, pending)
                }
            }
            _ => {
                return Err(Error::Invariant(
                    "segment relocation requires a dual-segmented storage".into(),
                ));
            }
        };
        for mut payload in park_commit.detached_payloads {
            payload.retire(&mut park_commit.orphaned);
        }
        if let Ok(released) = park_commit.orphaned.release() {
            released.into_detached();
        }
        self.reregister_moved_slots(pending);
        park_commit.result?;
        if let Err(cause) = alias_result {
            if !parked.is_empty() {
                return Err(platform::Error::PartialUnmap {
                    detached: parked.len(),
                    partial: 0,
                    cause: Box::new(cause),
                }
                .into());
            }
            return Err(cause.into());
        }
        Ok(())
    }

    /// Phase 3 of page relocation (`DualPoolOutput::Unaliased`): unmaps the old alias VA slots
    /// `slots` without releasing the physical handles (still mapped and owned at their new hole
    /// slots).
    pub(crate) fn unalias_segments(
        self: &Arc<Self>,
        background: &Background,
        fence: &StreamFence,
        slots: &[usize],
    ) -> Result<()> {
        if slots.is_empty() {
            return Ok(());
        }
        let permit = self.prepare_unmap(slots.to_vec(), false, fence)?;
        let (mut released, payloads) = match &self.kind {
            Kind::Segmented { mapping, .. } => lock(mapping).take_release_segments_with_payloads(
                background,
                permit.fence,
                &permit.indices,
            )?,
            _ => {
                return Err(Error::Invariant(
                    "segment unaliasing requires a dual-segmented storage".into(),
                ));
            }
        };
        for mut payload in payloads {
            payload.retire(&mut released);
        }
        // Every alias source shares its `Arc` physical backing with its live destination slot and
        // holds no `payload`/`reservation`, so `released.release()` drops the alias `Arc` clones
        // with zero `cuMemRelease` calls.
        released.release()?.into_detached();
        Ok(())
    }

    /// Maps parked physical handles at `parked_indices` (pre-operation indices into the
    /// [`DualMapping`] shared free pool, in exact mapping order) into unmapped contiguous segments
    /// `[start, start + parked_indices.len())` in one batched VMM call, and re-registers any
    /// retained handle in `DeviceBufferRegistry` at its new destination slot virtual address.
    pub(crate) fn map_parked_indices(
        self: &Arc<Self>,
        background: &Background,
        start: usize,
        parked_indices: &[usize],
    ) -> Result<()> {
        if parked_indices.is_empty() {
            return Ok(());
        }
        let dst_indices: Vec<usize> = (start..start.saturating_add(parked_indices.len())).collect();
        let pending = match &self.kind {
            Kind::Segmented {
                mapping,
                unmap_done,
                ..
            } => {
                let mut guard = lock_when_slots_ready(mapping, unmap_done, &dst_indices);
                guard.map_parked_indices(background, start, parked_indices)?;
                pending_reregister_for(&guard, &dst_indices)
            }
            _ => {
                return Err(Error::Invariant(
                    "free-pool mapping requires a dual-segmented storage".into(),
                ));
            }
        };
        self.reregister_moved_slots(pending);
        Ok(())
    }

    /// Number of physical segments currently parked in `DualMapping::parked` (`0` outside
    /// segmented storage).
    pub(crate) fn parked_count(&self) -> usize {
        match &self.kind {
            Kind::Segmented { mapping, .. } => lock(mapping).parked_count(),
            _ => 0,
        }
    }

    /// Releases up to `count` parked physical handles from the [`DualMapping`] shared free pool
    /// (`front = false` pops from the back first) outside the mapping mutex and returns a linear
    /// [`PendingRelease`] yielding how many handles were released once `cuMemRelease` finishes.
    pub(crate) fn release_parked(
        &self,
        count: usize,
        front: bool,
    ) -> Result<PendingRelease<usize>> {
        let (released, mut batch, payloads) = match &self.kind {
            Kind::Segmented { mapping, .. } => {
                lock(mapping).take_release_parked_with_payloads(count, front)
            }
            _ => {
                return Err(Error::Invariant(
                    "free-pool release requires a dual-segmented storage".into(),
                ));
            }
        };
        for mut payload in payloads {
            payload.retire(&mut batch);
        }
        Ok(batch.release_with(released)?)
    }

    /// Releases parked physical handles at the given indices in the [`DualMapping`] shared free
    /// pool outside the mapping mutex and returns a linear [`PendingRelease`] yielding how many
    /// handles were released once `cuMemRelease` finishes.
    pub(crate) fn release_parked_indices(
        &self,
        indices: &[usize],
    ) -> Result<PendingRelease<usize>> {
        let (released, mut batch, payloads) = match &self.kind {
            Kind::Segmented { mapping, .. } => {
                lock(mapping).take_release_parked_indices_with_payloads(indices)
            }
            _ => {
                return Err(Error::Invariant(
                    "free-pool release requires a dual-segmented storage".into(),
                ));
            }
        };
        for mut payload in payloads {
            payload.retire(&mut batch);
        }
        Ok(batch.release_with(released)?)
    }

    /// Base-private `Lease<ReadWrite>` corresponding to kernel-range span
    /// `[kernel_offset, kernel_offset + bytes)` inside mapped contiguous `DualReadOnly` segments.
    ///
    /// Resolves lock-free through [`DualView`] so foreground `worker.execute` publish copies never
    /// contend with background VMM driver calls holding `mapping`.
    pub(crate) fn write_lease_at(
        self: &Arc<Self>,
        kernel_offset: u64,
        bytes: u64,
    ) -> Result<Lease<ReadWrite>> {
        // SAFETY: `Arc<Self>` keeps `DualMapping` and both of its VA reservations alive until
        // every write lease drops.
        unsafe { self.write_lease_at_owned(Arc::clone(self), kernel_offset, bytes) }
    }

    /// Base-private `Lease<ReadWrite>` backed by a caller-supplied owner (such as an `Extent`
    /// launch lease holding `Arc<Storage>`), so `Extent::wait_ro_returned` automatically tracks
    /// every write alias lease targeting `ImmutableArena`.
    ///
    /// # Safety
    ///
    /// `owner` must keep this [`Storage`] alive for at least as long as any clone of `owner`
    /// exists.
    pub(crate) unsafe fn write_lease_at_owned<T: Any + Send + Sync>(
        &self,
        owner: Arc<T>,
        kernel_offset: u64,
        bytes: u64,
    ) -> Result<Lease<ReadWrite>> {
        match &self.kind {
            Kind::Segmented { view, .. } => {
                // SAFETY: caller guarantees `owner` keeps `self` (and its `DualMapping`) alive.
                Ok(unsafe { view.write_lease_at_with(owner, kernel_offset, bytes) }?)
            }
            _ => Err(Error::State(
                "the storage has no base-private dual write alias",
            )),
        }
    }

    /// Whether segment `index` is mapped: one that is not was given back, or was never created.
    pub(crate) fn segment_mapped(&self, index: usize) -> Result<bool> {
        match &self.kind {
            Kind::Segmented { view, .. } => Ok(view.is_mapped(index)),
            _ => Err(Error::Invariant("the storage is not segmented".into())),
        }
    }

    /// Maps a **device** allocation the Storage Server retains, `bytes` long, through its
    /// `descriptor`, with `protection` for `device` and every device in `access`.
    ///
    /// The descriptor is one `cuMemExportToShareableHandle` produced from a `cuMemCreate`
    /// allocation, which is what the record of a device location carries. The storage of a host
    /// location is a memfd, which [`Storage::map_host`] maps and registers; the record's
    /// location decides between the two.
    pub(crate) fn map_device(
        background: &Background,
        descriptor: &OwnedFd,
        bytes: usize,
        device: DeviceId,
        access: &[DeviceId],
        protection: Protection,
    ) -> Result<Arc<Self>> {
        let mapping = PeerMapping::import_retained(
            background, device, descriptor, bytes, access, protection,
        )?;
        let peer_mask = Lease::peer_mask_from_devices(mapping.access());

        Ok(Arc::new(Self {
            kind: Kind::Mapped(Mutex::new(mapping)),
            peer_mask,
        }))
    }

    /// Unmaps a mapping of a retained device allocation ([`Storage::map_device`]) and releases
    /// this process's references to its physical storage on the calling thread, not through the
    /// reclaimer: once this returns, the allocation leaves its GPU as soon as the Storage Server
    /// frees it, which a load relies on before it ends its retention of a record it read once.
    /// The caller holds the storage's only handle and has observed the completion of every
    /// device access to it.
    ///
    /// # Errors
    ///
    /// [`Error::State`] when another handle or lease of the storage is held, or it is not a
    /// mapping of a retained device allocation; the driver's refusal.
    pub(crate) fn release_mapping(self: Arc<Self>, background: &Background) -> Result<()> {
        let storage = Arc::try_unwrap(self).map_err(|_| {
            Error::State("a mapping released at once is held by another handle or lease")
        })?;
        match storage.kind {
            Kind::Mapped(mapping) => Ok(mapping
                .into_inner()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .release(background)?),
            _ => Err(Error::State(
                "only a mapping of a retained device allocation is released at once",
            )),
        }
    }

    /// Maps host storage the Storage Server keeps, `bytes` long, through its `descriptor`,
    /// writable or read-only, registered in `device`'s context: whole-buffer host storage such as
    /// offloaded weights or exclusive retained host buffers.
    pub(crate) fn map_host(
        background: &Background,
        descriptor: OwnedFd,
        bytes: usize,
        device: DeviceId,
        writable: bool,
    ) -> Result<Arc<Self>> {
        let mapping = HostMapping::map(background, &descriptor, bytes, device, writable)?;
        Ok(Arc::new(Self {
            kind: Kind::HostMapped(mapping),
            peer_mask: 0,
        }))
    }

    /// Maps read-only host storage the Storage Server keeps, `bytes` long, through `descriptor`,
    /// registering it in `device`'s context for zero-copy read-only GPU kernel access
    /// ([`HostRegistration::device_mapped_read_only`]).
    ///
    /// The returned storage exposes the driver's device-mapped address (`cuMemHostGetDevicePointer_v2`)
    /// through [`Self::address`], [`Self::range`], and [`Self::lease`], and records the range as
    /// read-only in the live device ledger.
    #[allow(dead_code)]
    pub(crate) fn map_host_device_mapped(
        background: &Background,
        descriptor: &OwnedFd,
        bytes: usize,
        device: DeviceId,
    ) -> Result<Arc<Self>> {
        let mapping = HostMapping::map_device_mapped(background, descriptor, bytes, device)?;
        Ok(Arc::new(Self {
            kind: Kind::HostMapped(mapping),
            peer_mask: 0,
        }))
    }

    /// Maps unit-addressed host KV-tier storage of capacity `limit_units × part_bytes` through
    /// `descriptor`, incrementally registering only fixed-stride segments covering `0..active_units`
    /// sized from `target_segment_bytes` (e.g. `SlabPool::slab_bytes`), leaving unused tail capacity
    /// unfaulted and unregistered until needed.
    pub(crate) fn map_host_units(
        background: &Background,
        descriptor: OwnedFd,
        (limit_units, active_units, part_bytes): (u32, u32, u64),
        target_segment_bytes: u64,
        device: DeviceId,
        writable: bool,
    ) -> Result<Arc<Self>> {
        let mapping = HostMapping::map_units(
            background,
            &descriptor,
            (limit_units, active_units, part_bytes),
            target_segment_bytes,
            device,
            writable,
        )?;
        Ok(Arc::new(Self {
            kind: Kind::HostMapped(mapping),
            peer_mask: 0,
        }))
    }

    /// Incrementally registers host segments covering `0..active_units` while enforcing a
    /// per-segment host memory reserve floor (`min_available_bytes`) and aborting immediately if
    /// `should_abort()` becomes true.
    pub(crate) fn ensure_host_units_guarded(
        &self,
        background: &Background,
        active_units: u32,
        min_available_bytes: u64,
        should_abort: &dyn Fn() -> bool,
    ) -> Result<()> {
        let Kind::HostMapped(mapping) = &self.kind else {
            return Err(Error::State(
                "ensure_host_units requires host-mapped storage",
            ));
        };
        mapping.ensure_registered_units_guarded(
            background,
            active_units,
            min_available_bytes,
            should_abort,
        )
    }

    /// Returns a page-locked [`Lease`] over `[offset, offset + bytes)` of a host-mapped storage,
    /// verifying that the slice lies strictly within one live CUDA host registration.
    pub(crate) fn host_lease(self: &Arc<Self>, offset: u64, bytes: u64) -> Result<Lease> {
        let Kind::HostMapped(mapping) = &self.kind else {
            return Err(Error::State("host_lease requires host-mapped storage"));
        };
        let off = usize::try_from(offset)
            .map_err(|_| Error::Invalid("host lease offset exceeds usize".into()))?;
        let len = usize::try_from(bytes)
            .map_err(|_| Error::Invalid("host lease length exceeds usize".into()))?;
        let range = mapping.slice_range(off, len)?;
        // SAFETY: `range` lies inside a live `HostRegistration` owned by `self`, and `Lease` holds
        // an `Arc<Storage>` keeping both the registration and its underlying `SharedMap` alive.
        Ok(unsafe { Lease::page_locked(Arc::clone(self), range) })
    }

    /// Puts the physical allocation `source` maps at this storage's address, read-only: a
    /// retained weight takes another retained allocation's bytes while every pointer to it, a
    /// captured graph's and a weight tensor's among them, stays what it is. `source` keeps its
    /// own mapping until its owner drops it.
    ///
    /// `quiet` states that the device ran every use it was given, which the region permission
    /// map requires before it grants the replacement. A failure after the driver unmapped the
    /// allocation this storage held leaves the address unusable, and the caller retires the
    /// rank.
    ///
    /// # Errors
    ///
    /// [`Error::State`] unless both storages are mappings of retained device allocations, and
    /// two different ones; the permission map's refusal, before anything changed; the driver's
    /// refusal.
    pub(crate) fn rebind(
        &self,
        background: &Background,
        source: &Self,
        quiet: &Quiet,
    ) -> Result<()> {
        let (Kind::Mapped(target), Kind::Mapped(replacement)) = (&self.kind, &source.kind) else {
            return Err(Error::State(
                "only a retained device mapping takes another retained allocation",
            ));
        };
        if std::ptr::eq(self, source) {
            return Err(Error::State(
                "a retained mapping does not replace its own allocation",
            ));
        }

        // Lock both peer mappings in canonical pointer-address order so concurrent `(A, B)` and
        // `(B, A)` rebinds cannot AB-BA deadlock.
        let target_addr = std::ptr::from_ref(target) as usize;
        let replacement_addr = std::ptr::from_ref(replacement) as usize;
        if target_addr < replacement_addr {
            let mut dst = lock(target);
            let src = lock(replacement);
            dst.remap_from(background, &src, Protection::ReadOnly, quiet)?;
        } else {
            let src = lock(replacement);
            let mut dst = lock(target);
            dst.remap_from(background, &src, Protection::ReadOnly, quiet)?;
        }
        Ok(())
    }

    /// The device the allocation is on; `None` for host storage.
    pub(crate) fn device(&self) -> Option<DeviceId> {
        match &self.kind {
            Kind::Private(allocation) => Some(allocation.device()),
            Kind::Device(allocation) => Some(allocation.device()),
            Kind::Mapped(mapping) => Some(lock(mapping).device()),
            Kind::Segmented { device, .. } => Some(*device),
            Kind::HostMapped(_) => None,
        }
    }

    /// The address of the first byte: a device pointer for device storage, a host pointer
    /// otherwise.
    pub(crate) fn address(&self) -> u64 {
        match &self.kind {
            Kind::Private(allocation) => allocation.address(),
            Kind::Device(allocation) => allocation.address(),
            Kind::Mapped(mapping) => lock(mapping).address(),
            Kind::Segmented { range, .. } => range.ptr().address(),
            Kind::HostMapped(mapping) => mapping.address,
        }
    }

    /// Whether this storage is backed by a segmented [`DualMapping`] whose individual segments
    /// are mapped, unmapped, parked, and moved independently inside one VA reservation.
    pub(crate) fn is_segmented(&self) -> bool {
        matches!(self.kind, Kind::Segmented { .. })
    }

    /// A lease of the whole allocation, which shares the storage: device memory, or page-locked
    /// host memory for host storage. Its memory is unmapped and
    /// freed only once the last handle and the last lease of it are gone, so a tensor over it, or
    /// a graph captured over such a tensor, keeps it (`platform::Lease`).
    ///
    /// For segmented storage, mints a reservation lease ([`Lease::reservation`]) so keeping the
    /// VA reservation alive never claims a direct-mapping `DeviceModel` lease on segment 0 (which
    /// may start unmapped when `ro_held == 0` or be unmapped, parked, and moved while captured
    /// graphs live). Narrowing via [`Lease::slice`] / [`Lease::narrow`] for direct copies or fills
    /// still mints a live `DeviceModel` trace lease at the narrowed mapped slice.
    pub(crate) fn lease(self: &Arc<Self>) -> Lease {
        if let Kind::Private(allocation) = &self.kind {
            return allocation.lease();
        }
        let range = self.range();
        // SAFETY: a storage unmaps and frees its memory or VA reservation in its drop, which the
        // shared handle defers until the lease's last copy is gone. For `Kind::Segmented`,
        // individual segments are mapped/unmapped under buffer-pool and extent rules while the
        // reservation stays valid, matching `Lease::reservation`. Host storage stays page-locked
        // until the same drop.
        unsafe {
            match &self.kind {
                Kind::HostMapped(_) => Lease::page_locked(Arc::clone(self), range),
                Kind::Segmented { .. } => {
                    Lease::reservation(Arc::clone(self), range).with_peer_mask(self.peer_mask)
                }
                _ => Lease::new(Arc::clone(self), range).with_peer_mask(self.peer_mask),
            }
        }
    }

    /// The range of the whole allocation, as its owner states it: the device allocation, the
    /// peer or segmented mapping, or the host registration.
    pub(crate) fn range(&self) -> DeviceRange {
        match &self.kind {
            Kind::Private(allocation) => allocation.range(),
            Kind::Device(allocation) => DeviceRange::from(allocation),
            Kind::Mapped(mapping) => DeviceRange::from(&*lock(mapping)),
            Kind::Segmented { range, .. } => *range,
            Kind::HostMapped(mapping) => mapping.primary_range(),
        }
    }

    /// The length of the allocation in bytes.
    pub(crate) fn bytes(&self) -> usize {
        match &self.kind {
            Kind::Private(allocation) => allocation.bytes(),
            Kind::Device(allocation) => allocation.len(),
            Kind::Mapped(mapping) => lock(mapping).len(),
            Kind::Segmented { range, .. } => range.bytes(),
            Kind::HostMapped(mapping) => mapping.registered_bytes(),
        }
    }

    /// The tensor of `shape` elements of `dtype` whose first element lies `offset` bytes into
    /// this allocation: memory execution owns and lends to a forward (`ops::external`). A
    /// strided window is a view of the tensor this returns.
    ///
    /// # Errors
    ///
    /// [`Error::Invariant`] when the elements reach past the allocation; [`Error::Unsupported`]
    /// for host storage, which no kernel addresses, and for an element narrower than a byte,
    /// whose plane is stated as the bytes that hold it.
    ///
    /// The tensor holds the storage's lease ([`Storage::lease`]).
    ///
    /// # Safety
    ///
    /// The caller keeps the window's bytes unwritten by anything but the kernels launched on the
    /// tensor until the stream work issued on it, including the replays of a graph captured over
    /// it, has completed.
    pub(crate) unsafe fn external(
        self: &Arc<Self>,
        offset: usize,
        shape: impl Into<Shape>,
        dtype: DType,
    ) -> Result<Tensor> {
        let shape = shape.into();
        let element = ops::abi::bytes(dtype).ok_or_else(|| {
            Error::Unsupported(format!(
                "{} has no whole-byte element: its plane is stated as the bytes that hold it",
                ops::abi::name(dtype)
            ))
        })?;

        let end = (shape.elem_count() as u64)
            .checked_mul(element)
            .and_then(|bytes| bytes.checked_add(offset as u64));
        if end.is_none_or(|end| end > self.bytes() as u64) {
            return Err(Error::Invariant(format!(
                "{:?} elements of {} at byte {offset} reach past an allocation of {} bytes",
                shape.dims(),
                ops::abi::name(dtype),
                self.bytes()
            )));
        }

        let Some(device) = self.device() else {
            return Err(Error::Unsupported(
                "host storage is no tensor of a device: a kernel addresses device storage".into(),
            ));
        };

        let bytes = shape.elem_count() as u64 * element;
        let window = self.lease().narrow(self.address() + offset as u64, bytes)?;
        // SAFETY: the window lies inside this allocation, as checked above, the tensor holds
        // its lease, and the caller keeps it unwritten for as long as the tensor's work may read
        // it.
        let tensor =
            unsafe { ops::external(&window, shape, dtype, &ops::cuda(device.0 as usize)) }?;
        Ok(tensor)
    }
}

fn map_private_reserve_error(error: platform::Error) -> Error {
    match error {
        platform::Error::Quota(message) => Error::transport_source(
            "quota refused local segment storage",
            storage::Error::Server {
                kind: storage::protocol::ErrorKind::Quota,
                message,
            },
        ),
        other => Error::from(other),
    }
}

#[cfg(test)]
mod tests {
    use super::drain_registrations;

    #[test]
    fn drain_registrations_detaches_immediately_and_blocks_until_active_copy_finishes() {
        use std::sync::atomic::{AtomicBool, Ordering};
        use std::sync::{Arc, Barrier};

        use platform::DeviceId;
        use storage::protocol::{Region, Span};
        use storage::{Key, Location};

        use crate::process::control::host::CancelSignal;
        use crate::storage::pool::local_copy::{DeviceBufferRegistry, LiveDeviceBuffer};

        let reg = Arc::new(DeviceBufferRegistry::new());
        let gpu0 = [0xA1; 16];
        let gpu1 = [0xA2; 16];
        let k0 = Key([0x01; 32]);
        let k1 = Key([0x02; 32]);
        let k_dst = Key([0xFF; 32]);
        let owner: Arc<dyn std::any::Any + Send + Sync> = Arc::new(42u64);

        let _r_dst = reg.register(
            k_dst,
            LiveDeviceBuffer::new_weak(
                DeviceId(1),
                gpu1,
                0x5000_0000,
                Some(0x6000_0000),
                4096,
                Arc::downgrade(&owner),
            ),
        );
        let r0 = reg.register(
            k0,
            LiveDeviceBuffer::new_weak(
                DeviceId(0),
                gpu0,
                0x1000_0000,
                Some(0x2000_0000),
                4096,
                Arc::downgrade(&owner),
            ),
        );
        let r1 = reg.register(
            k1,
            LiveDeviceBuffer::new_weak(
                DeviceId(0),
                gpu0,
                0x1000_1000,
                Some(0x2000_1000),
                4096,
                Arc::downgrade(&owner),
            ),
        );

        let make_span = |src_key: Key| Span {
            source: Region::Tensor {
                key: src_key,
                at: Some(Location::Device { gpu: gpu0 }),
            },
            source_offset: 0,
            destination: Region::Tensor {
                key: k_dst,
                at: Some(Location::Device { gpu: gpu1 }),
            },
            destination_offset: 0,
            bytes: 64,
            rows: 0,
            source_pitch: 0,
            destination_pitch: 0,
        };

        // Hold an active in-process copy lease referencing `k0`, then drain `[r0, r1]`.
        let active_plan = reg
            .resolve_spans(&[make_span(k0)])
            .expect("k0 resolves before drain");
        assert_eq!(active_plan.ops[0].2.source.address(), 0x1000_0000);

        let barrier = Arc::new(Barrier::new(2));
        let drained = Arc::new(AtomicBool::new(false));
        let barrier_bg = Arc::clone(&barrier);
        let drained_bg = Arc::clone(&drained);

        let drain_thread = std::thread::spawn(move || {
            let mut pending = crate::storage::pool::local_copy::PendingBufferDrain::empty();
            for r in &[r0, r1] {
                pending.extend(r.detach());
            }
            barrier_bg.wait();
            pending.wait(None).expect("drain completes");
            drained_bg.store(true, Ordering::Release);
        });

        barrier.wait();
        // Both registrations are immediately detached before drain finishes.
        assert!(reg.resolve_spans(&[make_span(k0)]).is_none());
        assert!(reg.resolve_spans(&[make_span(k1)]).is_none());
        assert!(!drained.load(Ordering::Acquire));

        drop(active_plan);
        drain_thread.join().expect("drain thread joins");
        assert!(drained.load(Ordering::Acquire));

        // A lease that remains active when the epoch cancels causes `drain_registrations` to
        // refuse `cuMemUnmap`.
        let r_stuck = reg.register(
            k0,
            LiveDeviceBuffer::new_weak(
                DeviceId(0),
                gpu0,
                0x1000_0000,
                None,
                4096,
                Arc::downgrade(&owner),
            ),
        );
        let stuck_plan = reg
            .resolve_spans(&[make_span(k0)])
            .expect("k0 resolves before cancellation check");
        let cancel = Arc::new(CancelSignal::default());
        cancel.trigger();
        let err = drain_registrations(vec![r_stuck], Some(cancel.as_ref()))
            .expect_err("active copy on cancelled epoch must refuse cuMemUnmap");
        assert!(err.to_string().contains("refusing cuMemUnmap"));
        drop(stuck_plan);
        assert_eq!(reg.len(), 1);
    }

    #[test]
    fn host_segment_units_aligns_to_page_and_unit_boundaries_without_overflow() {
        // Class 0 on GB200: 1.25 MiB units, 64 KiB OS page, 256 MiB slab target.
        let c0_part = 1_310_720u64;
        let slab_256m = 256u64 * 1024 * 1024;
        let c0_stride = super::host_segment_units(c0_part, 21_951, 65_536, slab_256m);
        assert_eq!(c0_stride, 204);
        assert_eq!((u64::from(c0_stride) * c0_part) % 65_536, 0);

        // Class 1 on GB200: 64,389,120 B units (multiple of 32 KiB, NOT 64 KiB).
        // On a 64 KiB kernel, `align_units = 2` (122.8 MiB) so stride must be an even unit count.
        let c1_part = 64_389_120u64;
        let c1_stride_64k = super::host_segment_units(c1_part, 506, 65_536, slab_256m);
        assert_eq!(c1_stride_64k, 4);
        assert_eq!((u64::from(c1_stride_64k) * c1_part) % 65_536, 0);

        // On a 4 KiB kernel, `align_units = 1`, stride = 4 units (245.6 MiB).
        let c1_stride_4k = super::host_segment_units(c1_part, 506, 4_096, slab_256m);
        assert_eq!(c1_stride_4k, 4);
        assert_eq!((u64::from(c1_stride_4k) * c1_part) % 4_096, 0);

        // Class 2 on GB200: 128 KiB units -> 2048 units = 256 MiB exact stride.
        let c2_part = 131_072u64;
        let c2_stride = super::host_segment_units(c2_part, 19_332, 65_536, slab_256m);
        assert_eq!(c2_stride, 2_048);

        // When `limit_units` is smaller than one alignment quantum, clamp cleanly to `limit_units`.
        assert_eq!(super::host_segment_units(c1_part, 1, 65_536, slab_256m), 1);
    }

    #[test]
    fn host_segment_table_registers_only_active_prefix_and_grows_incrementally_once() {
        // 506 limit units × 64 KiB each, stride = 4 units per segment -> 127 segments.
        let part_bytes = 65_536usize;
        let table = super::HostSegmentTable::<(usize, usize)>::new(506, part_bytes, 4)
            .expect("valid segment table");

        // Initial active = 5 units -> registers ONLY segments 0 ([0..4)) and 1 ([4..8)), leaving
        // segments 2..127 (498 units = 98.4% of limit) completely unregistered.
        let mut calls = Vec::new();
        table
            .ensure_units(5, |off, len| {
                calls.push((off, len));
                Ok((off, len))
            })
            .expect("initial active registration");
        assert_eq!(
            calls,
            vec![(0, 4 * part_bytes), (4 * part_bytes, 4 * part_bytes)]
        );
        assert_eq!(table.registered_bytes(), 8 * part_bytes);

        // Repeating `ensure_units(5)` or smaller is a strict O(1) no-op (zero driver calls).
        table
            .ensure_units(5, |off, len| {
                calls.push((off, len));
                Ok((off, len))
            })
            .expect("idempotent ensure_units");
        assert_eq!(calls.len(), 2);

        // Growing active to 10 units registers ONLY segment 2 ([8..12)), never re-registering 0..2.
        table
            .ensure_units(10, |off, len| {
                calls.push((off, len));
                Ok((off, len))
            })
            .expect("incremental growth");
        assert_eq!(calls.len(), 3);
        assert_eq!(calls[2], (8 * part_bytes, 4 * part_bytes));
        assert_eq!(table.registered_bytes(), 12 * part_bytes);

        // Single-unit lookup inside an already-registered segment succeeds without re-registering;
        // cross-segment span is rejected; final partial segment clamps to `limit_units = 506`.
        let (idx, rel) = table
            .segment_index_for(9 * part_bytes + 128, 1024)
            .expect("unit 9 inside segment 2");
        assert_eq!((idx, rel), (2, part_bytes + 128));
        assert!(
            table
                .segment_index_for(3 * part_bytes, 2 * part_bytes)
                .is_err(),
            "cross-segment span must be rejected"
        );

        let (last_idx, last_rel) = table
            .segment_index_for(505 * part_bytes, part_bytes)
            .expect("last unit inside final segment");
        assert_eq!((last_idx, last_rel), (126, part_bytes));
        assert_eq!(
            table.segment_bounds(126),
            (504 * part_bytes, 506 * part_bytes)
        );
    }

    #[test]
    fn host_segment_table_retries_cleanly_after_transient_registration_error() {
        let part_bytes = 4_096usize;
        let table = super::HostSegmentTable::<(usize, usize)>::new(8, part_bytes, 4)
            .expect("valid segment table");

        let mut attempts = 0usize;
        let err = table.ensure_units(8, |off, len| {
            attempts += 1;
            if attempts == 2 {
                return Err(super::Error::Resource("simulated transient driver failure"));
            }
            Ok((off, len))
        });
        assert!(err.is_err());
        assert_eq!(table.registered_bytes(), 4 * part_bytes);

        // Retrying succeeds by registering ONLY failed segment 1, without re-registering segment 0.
        let mut retry_calls = Vec::new();
        table
            .ensure_units(8, |off, len| {
                retry_calls.push((off, len));
                Ok((off, len))
            })
            .expect("retry succeeds");
        assert_eq!(retry_calls, vec![(4 * part_bytes, 4 * part_bytes)]);
        assert_eq!(table.registered_bytes(), 8 * part_bytes);
    }

    #[test]
    fn host_segment_table_prefaults_outside_slot_mutex_and_skips_contended_slot_in_first_pass() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::sync::{Arc, mpsc};

        let part_bytes = 4_096usize;
        let table = Arc::new(
            super::HostSegmentTable::<(usize, usize)>::new(8, part_bytes, 4)
                .expect("valid segment table"),
        );

        let (entered_seg0_tx, entered_seg0_rx) = mpsc::channel();
        let (release_seg0_tx, release_seg0_rx) = mpsc::channel();
        let (seg1_done_tx, seg1_done_rx) = mpsc::channel();
        let prefault_counts = Arc::new([AtomicUsize::new(0), AtomicUsize::new(0)]);
        let register_counts = Arc::new([AtomicUsize::new(0), AtomicUsize::new(0)]);

        let t1_table = Arc::clone(&table);
        let t1_prefaults = Arc::clone(&prefault_counts);
        let t1_registers = Arc::clone(&register_counts);
        let t1 = std::thread::spawn(move || {
            t1_table
                .ensure_units_with_prefault(
                    4,
                    &|| false,
                    |off, _len| {
                        let idx = off / (4 * part_bytes);
                        // Prefault must run while `slot.init` is NOT held.
                        assert!(
                            t1_table.slots[idx].init.try_lock().is_ok(),
                            "prefault must run outside slot.init for segment {idx}"
                        );
                        t1_prefaults[idx].fetch_add(1, Ordering::Relaxed);
                        Ok(())
                    },
                    |off, len| {
                        let idx = off / (4 * part_bytes);
                        t1_registers[idx].fetch_add(1, Ordering::Relaxed);
                        entered_seg0_tx.send(()).expect("signal seg0 entered");
                        release_seg0_rx.recv().expect("wait to release seg0");
                        Ok((off, len))
                    },
                )
                .expect("thread 1 registers segment 0");
        });

        // Wait until thread 1 holds `slot[0].init` inside `register`.
        entered_seg0_rx.recv().expect("thread 1 entered seg0");

        let t2_table = Arc::clone(&table);
        let t2_prefaults = Arc::clone(&prefault_counts);
        let t2_registers = Arc::clone(&register_counts);
        let t2 = std::thread::spawn(move || {
            t2_table
                .ensure_units_with_prefault(
                    8,
                    &|| false,
                    |off, _len| {
                        let idx = off / (4 * part_bytes);
                        assert!(
                            t2_table.slots[idx].init.try_lock().is_ok(),
                            "sibling prefault must run outside slot.init for segment {idx}"
                        );
                        t2_prefaults[idx].fetch_add(1, Ordering::Relaxed);
                        Ok(())
                    },
                    |off, len| {
                        let idx = off / (4 * part_bytes);
                        t2_registers[idx].fetch_add(1, Ordering::Relaxed);
                        if idx == 1 {
                            seg1_done_tx.send(()).expect("signal seg1 registered");
                        }
                        Ok((off, len))
                    },
                )
                .expect("thread 2 ensures both segments");
        });

        // Thread 2 must skip contended segment 0 on Pass 1 and complete segment 1 BEFORE thread 1
        // ever releases `slot[0].init`.
        seg1_done_rx
            .recv_timeout(std::time::Duration::from_secs(5))
            .expect("thread 2 must register segment 1 without blocking on segment 0");

        release_seg0_tx.send(()).expect("release seg0");
        t1.join().expect("thread 1 join");
        t2.join().expect("thread 2 join");

        // Segment 0 was prefaulted and registered once (thread 2 saw it in flight and did not run
        // a redundant `madvise`), and segment 1 was prefaulted and registered once by thread 2.
        assert_eq!(prefault_counts[0].load(Ordering::Relaxed), 1);
        assert_eq!(prefault_counts[1].load(Ordering::Relaxed), 1);
        assert_eq!(register_counts[0].load(Ordering::Relaxed), 1);
        assert_eq!(register_counts[1].load(Ordering::Relaxed), 1);
        assert_eq!(table.registered_bytes(), 8 * part_bytes);
    }

    #[test]
    fn host_segment_table_retries_prefault_outside_lock_after_contended_holder_fails() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::sync::{Arc, mpsc};

        let part_bytes = 4_096usize;
        let table = Arc::new(
            super::HostSegmentTable::<(usize, usize)>::new(4, part_bytes, 4)
                .expect("valid segment table"),
        );

        let (entered_tx, entered_rx) = mpsc::channel();
        let (release_tx, release_rx) = mpsc::channel();
        let prefault_calls = Arc::new(AtomicUsize::new(0));

        let t1_table = Arc::clone(&table);
        let t1_prefaults = Arc::clone(&prefault_calls);
        let t1 = std::thread::spawn(move || {
            let err = t1_table.ensure_units_with_prefault(
                4,
                &|| false,
                |_, _| {
                    assert!(t1_table.slots[0].init.try_lock().is_ok());
                    t1_prefaults.fetch_add(1, Ordering::Relaxed);
                    Ok(())
                },
                |_, _| {
                    entered_tx.send(()).expect("signal entered");
                    release_rx.recv().expect("wait release");
                    Err(super::Error::Resource("simulated failure"))
                },
            );
            assert!(err.is_err());
        });

        entered_rx.recv().expect("t1 holds slot 0");

        let t2_table = Arc::clone(&table);
        let t2_prefaults = Arc::clone(&prefault_calls);
        let t2 = std::thread::spawn(move || {
            t2_table
                .ensure_units_with_prefault(
                    4,
                    &|| false,
                    |_, _| {
                        // After waking from thread 1's failed lock hold, thread 2 must drop
                        // `slot.init` before running its own prefault.
                        assert!(
                            t2_table.slots[0].init.try_lock().is_ok(),
                            "retry prefault after failed holder must run outside slot.init"
                        );
                        t2_prefaults.fetch_add(1, Ordering::Relaxed);
                        Ok(())
                    },
                    |off, len| Ok((off, len)),
                )
                .expect("thread 2 recovers and registers segment 0");
        });

        // Give thread 2 time to observe `WouldBlock` and park on `slot[0].init` before failing t1.
        std::thread::sleep(std::time::Duration::from_millis(20));
        release_tx.send(()).expect("fail t1");

        t1.join().expect("t1 join");
        t2.join().expect("t2 join");

        assert_eq!(prefault_calls.load(Ordering::Relaxed), 2);
        assert_eq!(table.registered_bytes(), 4 * part_bytes);
    }

    #[test]
    fn host_segment_table_aborts_immediately_on_cancel_or_prefault_oom() {
        use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

        let part_bytes = 4_096usize;
        let table = super::HostSegmentTable::<(usize, usize)>::new(16, part_bytes, 4)
            .expect("valid segment table");

        // Case 1: abort signal fires after segment 0 -> segments 1..4 are never prefaulted or registered.
        let abort = AtomicBool::new(false);
        let registered = AtomicUsize::new(0);
        let err = table
            .ensure_units_with_prefault(
                16,
                &|| abort.load(Ordering::Acquire),
                |_, _| Ok(()),
                |off, len| {
                    registered.fetch_add(1, Ordering::Relaxed);
                    abort.store(true, Ordering::Release);
                    Ok((off, len))
                },
            )
            .unwrap_err();
        assert!(
            matches!(err, super::Error::Cuda(platform::Error::Cancelled(_))),
            "{err:?}"
        );
        assert_eq!(registered.load(Ordering::Relaxed), 1);
        assert_eq!(table.registered_bytes(), 4 * part_bytes);

        // Case 2: prefault refuses segment 1 (simulated ENOMEM / host reserve floor) -> `register`
        // is never invoked for segment 1 or subsequent segments.
        let err = table
            .ensure_units_with_prefault(
                16,
                &|| false,
                |off, _| {
                    if off == 4 * part_bytes {
                        return Err(platform::Error::HostMemory("simulated ENOMEM".into()).into());
                    }
                    Ok(())
                },
                |off, len| {
                    registered.fetch_add(1, Ordering::Relaxed);
                    Ok((off, len))
                },
            )
            .unwrap_err();
        assert!(
            matches!(err, super::Error::Cuda(platform::Error::HostMemory(_))),
            "{err:?}"
        );
        assert_eq!(registered.load(Ordering::Relaxed), 1);
        assert_eq!(table.registered_bytes(), 4 * part_bytes);
    }
}
