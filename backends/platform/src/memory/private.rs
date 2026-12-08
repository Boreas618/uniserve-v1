//! Per-device private VMM allocator, pre-booked VMM reservations, and exclusive device measurement
//! windows.
//!
//! Every process-private device allocation in the engine and collective runtime that is not
//! retained by the Storage Server as a shared weight or KV segment flows through this module:
//!
//! - [`allocate`] carves 256-byte-aligned blocks out of granularity-aligned `CU_MEM_HANDLE_TYPE_NONE`
//!   VMM segments, pre-booking each segment's exact physical bytes in the registered
//!   [`StorageAccounting`] backend (`StorageTag::Private` for serving ranks,
//!   `StorageTag::Sanitizer` for the sanitizer) **before** calling `cuMemCreate`, and unmapping
//!   empty segments via [`crate::reclaim`] once every [`Lease`] of their blocks has dropped.
//! - [`reserve`] pre-books exact physical bytes in the same cumulative per-device budget for
//!   callers that manage their own local VMM handles directly (`DualMapping` local segments,
//!   `SegmentedMapping` local segments, NCCL multicast/fabric arenas, and `alltoall` exchange
//!   windows).
//! - [`MeasuredWindow`] serializes driver-internal GPU allocations (primary context, eager module
//!   loading, CUDA graph instantiation, NCCL/DeepEP communicator init, and graph trimming) per
//!   device both inside this process and across processes via [`StorageAccounting`], flushing
//!   deferred releases before each NVML reading so every driver delta is measured directly rather
//!   than estimated.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, LazyLock, Mutex};

pub use hlse_core::device_storage::{QuotaClass, StorageTag};

use super::vmm::{Protection, VirtualRange};
use crate::driver::driver;
use crate::sys::cuda as sys;
use crate::{DeviceId, DevicePtr, DeviceRange, Error, Lease, Nvml, PrimaryContext, Result, lock};

/// Sub-allocation alignment within a private VMM segment, matching CUDA's guaranteed alignment for
/// linear allocations (`cuMemAlloc`).
pub const ALIGNMENT: usize = 256;

/// Default maximum retry attempts on CUDA OOM inside [`measure_process_with_oom_retry`].
const MAX_OOM_ATTEMPTS: usize = 6;

/// Per-device accounting backend for private VMM pre-booking, cross-process exclusive measurement
/// windows, and OOM reclaim.
///
/// The engine implements this over `StorageClient`; `platform` never talks to the Storage Server
/// directly.
pub trait StorageAccounting: Send + Sync + 'static {
    /// Updates the cumulative process-private VMM budget on `device` to `total_bytes` (never a
    /// delta). Returning `Err` aborts the allocation before any `cuMemCreate` runs.
    fn charge(&self, device: DeviceId, total_bytes: u64) -> Result<()>;

    /// Enters the cross-process per-GPU exclusive measurement window (`Request::WindowBegin`).
    fn begin_window(&self, device: DeviceId) -> Result<()>;

    /// Settles exact driver-measured `bytes` for `tag` and exits the window (`Request::WindowEnd`).
    fn end_window(&self, device: DeviceId, tag: StorageTag, bytes: u64) -> Result<()>;

    /// Requests reclaim of at least `bytes` on `device` after a CUDA OOM
    /// (`Request::RequestReclaim`), returning `true` if space was freed.
    fn reclaim(&self, device: DeviceId, bytes: u64) -> Result<bool>;
}

/// Whether the physical pages backed by a [`PrivateReservation`] are attributed to this process in
/// `Nvml::process_storage` without already being counted in [`crate::created_bytes`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NvmlPresence {
    /// Physical pages appear in `Nvml::process_storage(device)` and are NOT in
    /// [`crate::created_bytes`]; [`nvml_counted_bytes`] counts them while mapped so
    /// [`StorageTag::Process`] subtracts them once and never double-counts [`StorageTag::Private`].
    Counted,
    /// Physical pages are already counted in [`crate::created_bytes`] (e.g.
    /// `SegmentedMapping::create` via `PhysicalAllocation::create`), so [`nvml_counted_bytes`]
    /// excludes them to avoid double subtraction.
    Excluded,
}

/// Pure-CPU coalescing free list for one VMM segment of `capacity` bytes.
#[derive(Debug)]
struct SegmentFreeList {
    capacity: usize,
    used: usize,
    /// Sorted, non-overlapping, non-adjacent free runs `(offset, length)`.
    free: Vec<(usize, usize)>,
}

impl SegmentFreeList {
    fn new(capacity: usize) -> Self {
        let free = if capacity > 0 {
            vec![(0, capacity)]
        } else {
            Vec::new()
        };
        Self {
            capacity,
            used: 0,
            free,
        }
    }

    /// Allocates an aligned run of `aligned_bytes` bytes (first-fit) and returns its offset.
    fn alloc(&mut self, aligned_bytes: usize) -> Option<usize> {
        let idx = self
            .free
            .iter()
            .position(|&(_, len)| len >= aligned_bytes)?;
        let (offset, len) = self.free[idx];
        if len == aligned_bytes {
            self.free.remove(idx);
        } else {
            self.free[idx] = (offset + aligned_bytes, len - aligned_bytes);
        }
        self.used += aligned_bytes;
        Some(offset)
    }

    /// Returns `[offset, offset + aligned_bytes)` to the free list, coalescing adjacent runs.
    fn free(&mut self, offset: usize, aligned_bytes: usize) {
        debug_assert!(self.used >= aligned_bytes);
        debug_assert!(offset + aligned_bytes <= self.capacity);
        self.used = self.used.saturating_sub(aligned_bytes);

        let pos = self.free.partition_point(|&(start, _)| start < offset);
        let merge_prev = pos > 0 && self.free[pos - 1].0 + self.free[pos - 1].1 == offset;
        let merge_next = pos < self.free.len() && offset + aligned_bytes == self.free[pos].0;

        match (merge_prev, merge_next) {
            (true, true) => {
                let next_len = self.free[pos].1;
                self.free[pos - 1].1 += aligned_bytes + next_len;
                self.free.remove(pos);
            }
            (true, false) => {
                self.free[pos - 1].1 += aligned_bytes;
            }
            (false, true) => {
                self.free[pos].0 = offset;
                self.free[pos].1 += aligned_bytes;
            }
            (false, false) => {
                self.free.insert(pos, (offset, aligned_bytes));
            }
        }
    }

    fn is_empty(&self) -> bool {
        self.used == 0
    }
}

/// One granularity-aligned physical VMM segment owned by a device's private region.
struct PrivateSegment {
    base: u64,
    free_list: SegmentFreeList,
    /// Owns the CUDA virtual reservation, mapping, physical handle, and deferred
    /// [`PrivateReservation`]; dropping queues teardown on the reclaimer thread and lowers the
    /// ledger budget only after `cuMemRelease` completes.
    _range: VirtualRange,
}

struct AccountingState {
    total_bytes: u64,
    token: u64,
    backend: Option<Arc<dyn StorageAccounting>>,
}

struct RegionState {
    granularity: Option<usize>,
    segments: Vec<Option<PrivateSegment>>,
    /// Empty segments dropped while a [`MeasuredWindow`] was active on this device; drained once
    /// the measurement window exits so concurrent drops never disturb an NVML diff.
    pending_unmaps: Vec<PrivateSegment>,
}

/// Process-wide per-device state for private VMM allocations and exclusive measurement windows.
struct DeviceEntry {
    /// Number of active [`MeasuredWindow`]s on this device (0 or 1 under `window_lock`).
    active_windows: AtomicUsize,
    /// Exact physical bytes mapped via `PrivateRegion` and `PrivateReservation(Counted)` that
    /// NVML attributes to this process and `created_bytes` does not count.
    nvml_counted_bytes: AtomicU64,
    /// Last exact settled `StorageTag::Process` total on this device (updated inside
    /// `MeasuredWindow` settlement so worker, capture, and retarget threads share one
    /// authoritative figure).
    process_bytes: AtomicU64,
    /// Short-lived lock protecting cumulative private VMM budget state and registered backend
    /// handle (never held across `StorageAccounting` RPCs).
    accounting: Mutex<AccountingState>,
    /// Owned per-device window lock (eliminates `Box::leak` static mutexes while keeping
    /// [`LocalWindowGuard`] free of self-referential lifetimes).
    window_held: Mutex<bool>,
    window_wake: Condvar,
    /// Leaf lock protecting the segment free lists (never held across CUDA calls or RPCs).
    region: Mutex<RegionState>,
}

impl DeviceEntry {
    fn new() -> Self {
        Self {
            active_windows: AtomicUsize::new(0),
            nvml_counted_bytes: AtomicU64::new(0),
            process_bytes: AtomicU64::new(0),
            accounting: Mutex::new(AccountingState {
                total_bytes: 0,
                token: 0,
                backend: None,
            }),
            window_held: Mutex::new(false),
            window_wake: Condvar::new(),
            region: Mutex::new(RegionState {
                granularity: None,
                segments: Vec::new(),
                pending_unmaps: Vec::new(),
            }),
        }
    }

    fn drain_pending_unmaps(&self) {
        let drained = {
            let mut region = lock(&self.region);
            std::mem::take(&mut region.pending_unmaps)
        };
        // Dropping `PrivateSegment` outside `region` queues VMM teardown + budget lowering on the
        // reclaimer thread without holding any lock.
        drop(drained);
    }
}

static REGISTRY: LazyLock<Mutex<BTreeMap<i32, Arc<DeviceEntry>>>> = LazyLock::new(|| {
    crate::context::on_reset(clear_registry);
    Mutex::new(BTreeMap::new())
});
static SHARED_NVML: LazyLock<Mutex<Option<Arc<Nvml>>>> = LazyLock::new(|| {
    crate::context::on_reset(clear_shared_nvml);
    Mutex::new(None)
});
static NEXT_TOKEN: AtomicU64 = AtomicU64::new(1);

fn clear_registry() {
    let drained = std::mem::take(&mut *lock(&REGISTRY));
    drop(drained);
}

fn clear_shared_nvml() {
    let _ = lock(&SHARED_NVML).take();
}

/// Returns a process-shared [`Nvml`] handle so repeated `MeasuredWindow` samples reuse one NVML
/// session instead of calling `nvmlInit_v2` / `nvmlShutdown` per measurement.
fn shared_nvml() -> Result<Option<Arc<Nvml>>> {
    if let Some(existing) = lock(&SHARED_NVML).as_ref() {
        return Ok(Some(Arc::clone(existing)));
    }
    let created = match Nvml::init() {
        Ok(nvml) => Arc::new(nvml),
        Err(Error::Load { .. } | Error::Disabled { .. }) => return Ok(None),
        Err(err) => return Err(err),
    };
    let mut slot = lock(&SHARED_NVML);
    let shared = slot.get_or_insert_with(|| Arc::clone(&created));
    Ok(Some(Arc::clone(shared)))
}

fn entry_for(device: DeviceId) -> Arc<DeviceEntry> {
    let mut guard = lock(&REGISTRY);
    Arc::clone(
        guard
            .entry(device.0)
            .or_insert_with(|| Arc::new(DeviceEntry::new())),
    )
}

/// RAII guard unregistering a device's [`StorageAccounting`] backend when dropped (unless
/// superseded by a newer [`register`] call on the same device).
pub struct AccountingGuard {
    device: DeviceId,
    token: u64,
}

impl Drop for AccountingGuard {
    fn drop(&mut self) {
        let entry = entry_for(self.device);
        let mut accounting = lock(&entry.accounting);
        if accounting.token == self.token {
            accounting.backend = None;
        }
    }
}

/// Registers the [`StorageAccounting`] backend for `device`.
///
/// If any private allocations or reservations already exist on `device` before registration,
/// [`StorageAccounting::charge`] is invoked outside the accounting lock with the current
/// cumulative total so the ledger starts exact without blocking concurrent readers on RPC.
pub fn register(device: DeviceId, backend: Arc<dyn StorageAccounting>) -> Result<AccountingGuard> {
    let token = NEXT_TOKEN.fetch_add(1, Ordering::Relaxed);
    let entry = entry_for(device);
    let initial_total = {
        let mut state = lock(&entry.accounting);
        state.token = token;
        state.backend = Some(Arc::clone(&backend));
        state.total_bytes
    };
    if initial_total > 0
        && let Err(err) = backend.charge(device, initial_total)
    {
        let mut state = lock(&entry.accounting);
        if state.token == token {
            state.backend = None;
        }
        return Err(err);
    }
    Ok(AccountingGuard { device, token })
}

/// Registers `device`'s [`StorageAccounting`] backend only if no backend is currently active on
/// `device` in this process.
///
/// When multiple ranks of one engine process share a GPU, only the first rank installs accounting
/// and owns [`StorageTag::Private`] / [`StorageTag::Process`] reporting for that GPU; subsequent
/// ranks receive `Ok(None)` without opening redundant Storage Server connections or overwriting
/// active accounting.
pub fn register_if_unregistered<F>(
    device: DeviceId,
    make_backend: F,
) -> Result<Option<AccountingGuard>>
where
    F: FnOnce() -> Result<Arc<dyn StorageAccounting>>,
{
    let entry = entry_for(device);
    if lock(&entry.accounting).backend.is_some() {
        return Ok(None);
    }
    // Construct the backend outside `entry.accounting` so connection setup never blocks readers.
    let backend = make_backend()?;
    let token = NEXT_TOKEN.fetch_add(1, Ordering::Relaxed);
    let initial_total = {
        let mut state = lock(&entry.accounting);
        if state.backend.is_some() {
            return Ok(None);
        }
        state.token = token;
        state.backend = Some(Arc::clone(&backend));
        state.total_bytes
    };
    if initial_total > 0
        && let Err(err) = backend.charge(device, initial_total)
    {
        let mut state = lock(&entry.accounting);
        if state.token == token {
            state.backend = None;
        }
        return Err(err);
    }
    Ok(Some(AccountingGuard { device, token }))
}

/// Returns whether `device` has a registered [`StorageAccounting`] backend in this process.
pub fn is_registered(device: DeviceId) -> bool {
    lock(&entry_for(device).accounting).backend.is_some()
}

/// Requests reclaiming at least `bytes` on `device` via its registered [`StorageAccounting`]
/// backend.
///
/// Returns `Ok(false)` when no backend is registered or all reclaim targets are exhausted.
pub fn request_reclaim(device: DeviceId, bytes: u64) -> Result<bool> {
    let backend = lock(&entry_for(device).accounting).backend.clone();
    match backend {
        Some(backend) => backend.reclaim(device, bytes),
        None => Ok(false),
    }
}

/// Acquires the process-local exclusive device window lock for `device` (without contacting the
/// Storage Server). Used around local `cuMemCreate` calls so they never race an active
/// [`MeasuredWindow`] on the same device.
pub fn lock_device_window(device: DeviceId) -> LocalWindowGuard {
    let entry = entry_for(device);
    let mut held = lock(&entry.window_held);
    while *held {
        held = entry
            .window_wake
            .wait(held)
            .unwrap_or_else(std::sync::PoisonError::into_inner);
    }
    *held = true;
    drop(held);
    LocalWindowGuard { entry }
}

/// Process-local lock guard returned by [`lock_device_window`].
pub struct LocalWindowGuard {
    entry: Arc<DeviceEntry>,
}

impl Drop for LocalWindowGuard {
    fn drop(&mut self) {
        let mut held = lock(&self.entry.window_held);
        *held = false;
        self.entry.window_wake.notify_one();
    }
}

/// Exact physical bytes on `device` currently mapped by `PrivateRegion` segments and live
/// `PrivateReservation(NvmlPresence::Counted)` guards. Subtracted alongside
/// [`crate::created_bytes`] and graph pools when computing [`StorageTag::Process`] from NVML.
pub fn nvml_counted_bytes(device: DeviceId) -> u64 {
    entry_for(device).nvml_counted_bytes.load(Ordering::Acquire)
}

/// Exact cumulative private bytes currently booked in `device`'s budget (sum of all live
/// `PrivateRegion` segments and [`PrivateReservation`] guards).
pub fn reserved_bytes(device: DeviceId) -> u64 {
    lock(&entry_for(device).accounting).total_bytes
}

/// Last settled [`StorageTag::Process`] total tracked for `device`.
pub fn process_bytes(device: DeviceId) -> u64 {
    entry_for(device).process_bytes.load(Ordering::Acquire)
}

/// Updates the tracked [`StorageTag::Process`] total for `device` (called when settling an exact
/// NVML measurement across the process).
pub(crate) fn set_process_bytes(device: DeviceId, bytes: u64) {
    entry_for(device)
        .process_bytes
        .store(bytes, Ordering::Release);
}

/// RAII reservation of `bytes` in `device`'s cumulative private budget ([`StorageTag::Private`] or
/// [`StorageTag::Sanitizer`]).
///
/// Created via [`reserve`] **before** calling `cuMemCreate`, activated via
/// [`Self::mark_nvml_live`] once physical pages are created, and dropped **after** `cuMemRelease`
/// completes so the ledger lowers only once physical HBM has returned to the driver.
pub struct PrivateReservation {
    device: DeviceId,
    bytes: u64,
    nvml: NvmlPresence,
    nvml_live_bytes: AtomicU64,
    released: bool,
}

impl PrivateReservation {
    /// Marks all remaining physical pages backed by this reservation as live in CUDA so
    /// [`nvml_counted_bytes`] includes them (for [`NvmlPresence::Counted`]).
    ///
    /// Call immediately after `cuMemCreate` succeeds while holding the local device window lock.
    pub fn mark_nvml_live(&self) {
        self.add_nvml_live(self.bytes);
    }

    /// Incrementally marks up to `delta` additional bytes of this reservation as live in CUDA
    /// (clamped to [`Self::bytes`]) so multi-granule allocations can account each physical
    /// granule inside a short per-chunk device window lock without NVML drift on partial failure.
    pub fn add_nvml_live(&self, delta: u64) {
        if self.nvml != NvmlPresence::Counted || self.bytes == 0 || delta == 0 {
            return;
        }
        let mut current = self.nvml_live_bytes.load(Ordering::Acquire);
        loop {
            let remaining = self.bytes.saturating_sub(current);
            if remaining == 0 {
                return;
            }
            let added = delta.min(remaining);
            match self.nvml_live_bytes.compare_exchange_weak(
                current,
                current + added,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => {
                    entry_for(self.device)
                        .nvml_counted_bytes
                        .fetch_add(added, Ordering::AcqRel);
                    return;
                }
                Err(observed) => current = observed,
            }
        }
    }

    /// Bytes covered by this reservation.
    pub const fn bytes(&self) -> u64 {
        self.bytes
    }

    /// Device covered by this reservation.
    pub const fn device(&self) -> DeviceId {
        self.device
    }
}

impl Drop for PrivateReservation {
    fn drop(&mut self) {
        if self.released || self.bytes == 0 {
            return;
        }
        self.released = true;
        let entry = entry_for(self.device);
        let live = self.nvml_live_bytes.swap(0, Ordering::AcqRel);
        if live > 0 {
            entry.nvml_counted_bytes.fetch_sub(live, Ordering::AcqRel);
        }
        if crate::reclaim::discarding() {
            return;
        }
        let (total, backend) = {
            let mut state = lock(&entry.accounting);
            state.total_bytes = state.total_bytes.saturating_sub(self.bytes);
            (state.total_bytes, state.backend.clone())
        };
        if let Some(backend) = backend {
            let _ = backend.charge(self.device, total);
        }
    }
}

/// Pre-books `bytes` in `device`'s cumulative private budget **before** `cuMemCreate`.
///
/// The caller must call [`PrivateReservation::mark_nvml_live`] (or [`PrivateReservation::add_nvml_live`])
/// once `cuMemCreate` succeeds and keep the returned guard alive until after `cuMemRelease` has
/// completed.
pub fn reserve(device: DeviceId, bytes: u64, nvml: NvmlPresence) -> Result<PrivateReservation> {
    if bytes == 0 {
        return Ok(PrivateReservation {
            device,
            bytes: 0,
            nvml,
            nvml_live_bytes: AtomicU64::new(0),
            released: true,
        });
    }
    let entry = entry_for(device);
    let (next, backend) = {
        let mut state = lock(&entry.accounting);
        let next = state
            .total_bytes
            .checked_add(bytes)
            .ok_or_else(|| Error::invalid("private device budget overflow"))?;
        state.total_bytes = next;
        (next, state.backend.clone())
    };
    if let Some(backend) = backend
        && let Err(err) = backend.charge(device, next)
    {
        let mut state = lock(&entry.accounting);
        state.total_bytes = state.total_bytes.saturating_sub(bytes);
        return Err(err);
    }
    Ok(PrivateReservation {
        device,
        bytes,
        nvml,
        nvml_live_bytes: AtomicU64::new(0),
        released: false,
    })
}

/// Allocation granularity for `CU_MEM_HANDLE_TYPE_NONE` local VMM segments on `device`.
fn local_granularity(device: DeviceId) -> Result<usize> {
    let driver = driver()?;
    let prop = sys::CUmemAllocationProp::device(device.handle()?, sys::CU_MEM_HANDLE_TYPE_NONE);
    let mut granularity = 0usize;
    driver.check(
        // SAFETY: driver reads `prop` and writes the recommended granularity to `granularity`.
        unsafe {
            (driver.mem_get_allocation_granularity)(
                &mut granularity,
                &prop,
                sys::CU_MEM_ALLOC_GRANULARITY_RECOMMENDED,
            )
        },
        "cuMemGetAllocationGranularity",
    )?;
    if granularity == 0 {
        return Err(Error::invalid("zero VMM allocation granularity"));
    }
    Ok(granularity)
}

/// Inner owner shared by [`PrivateAllocation`] and every [`Lease`] minted from it.
struct PrivateAllocationInner {
    device: DeviceId,
    segment_id: usize,
    offset: usize,
    aligned_bytes: usize,
}

impl Drop for PrivateAllocationInner {
    fn drop(&mut self) {
        let entry = entry_for(self.device);
        let empty_segment = {
            let mut region = lock(&entry.region);
            let mut take_empty = false;
            if let Some(Some(seg)) = region.segments.get_mut(self.segment_id) {
                seg.free_list.free(self.offset, self.aligned_bytes);
                if seg.free_list.is_empty() {
                    take_empty = true;
                }
            }
            if take_empty {
                let seg = region.segments[self.segment_id].take();
                if let Some(seg) = seg {
                    if entry.active_windows.load(Ordering::Acquire) > 0 {
                        // Defer teardown until the active measurement window completes.
                        region.pending_unmaps.push(seg);
                        None
                    } else {
                        Some(seg)
                    }
                } else {
                    None
                }
            } else {
                None
            }
        };
        // Dropping `empty_segment` outside `region` queues `VirtualRange` teardown and subsequent
        // `PrivateReservation` lowering on `cuda-reclaim`.
        drop(empty_segment);
    }
}

/// A 256-byte-aligned sub-allocation carved from `device`'s ledger-backed private VMM region.
///
/// Every [`Lease`] minted via [`Self::lease`] shares ownership of this block's backing range so
/// the block is neither recycled nor unmapped while any tensor, copy, or CUDA graph holds a lease.
pub struct PrivateAllocation {
    inner: Arc<PrivateAllocationInner>,
    address: u64,
    bytes: usize,
}

impl PrivateAllocation {
    /// Device this allocation resides on.
    pub fn device(&self) -> DeviceId {
        self.inner.device
    }

    /// Base device virtual address (256-byte aligned).
    pub const fn address(&self) -> u64 {
        self.address
    }

    /// Base device pointer.
    pub const fn ptr(&self) -> DevicePtr {
        DevicePtr::from_address(self.address)
    }

    /// Requested byte length.
    pub const fn bytes(&self) -> usize {
        self.bytes
    }

    /// Byte range `[address, address + bytes)`.
    pub const fn range(&self) -> DeviceRange {
        DeviceRange::new(self.ptr(), self.bytes)
    }

    /// Mints an owning [`Lease`] over this allocation's byte range.
    pub fn lease(&self) -> Lease {
        // SAFETY: `self.inner` keeps the sub-range allocated and its backing `PrivateSegment`
        // mapped at `self.address` until the last `Arc<PrivateAllocationInner>` drops.
        unsafe { Lease::new(Arc::clone(&self.inner), self.range()) }
    }
}

/// Allocates `bytes` of 256-byte-aligned device memory from `device`'s private VMM region,
/// pre-booking any new granularity-aligned segment in the registered ledger budget before calling
/// `cuMemCreate`.
pub fn allocate(device: DeviceId, bytes: usize) -> Result<PrivateAllocation> {
    if bytes == 0 {
        return Err(Error::invalid(
            "a private allocation needs a positive length",
        ));
    }
    let aligned = bytes
        .checked_next_multiple_of(ALIGNMENT)
        .ok_or_else(|| Error::invalid("private allocation size overflow"))?;
    let entry = entry_for(device);

    // Fast path: carve from an existing mapped segment with no RPC or CUDA calls.
    {
        let mut region = lock(&entry.region);
        for (seg_id, slot) in region.segments.iter_mut().enumerate() {
            if let Some(seg) = slot
                && let Some(offset) = seg.free_list.alloc(aligned)
            {
                let address = seg.base + offset as u64;
                return Ok(PrivateAllocation {
                    inner: Arc::new(PrivateAllocationInner {
                        device,
                        segment_id: seg_id,
                        offset,
                        aligned_bytes: aligned,
                    }),
                    address,
                    bytes,
                });
            }
        }
    }

    // Slow path: pre-book a new granularity-aligned VMM segment, then map it inside the device's
    // local window lock so no concurrent NVML diff observes an uncounted creation.
    let granularity = {
        let cached = lock(&entry.region).granularity;
        match cached {
            Some(g) => g,
            None => {
                let g = local_granularity(device)?;
                lock(&entry.region).granularity = Some(g);
                g
            }
        }
    };
    let seg_bytes = aligned
        .max(granularity)
        .checked_next_multiple_of(granularity)
        .ok_or_else(|| Error::invalid("private segment size overflow"))?;

    let reservation = reserve(device, seg_bytes as u64, NvmlPresence::Counted)?;
    let (base, range) = {
        let _window = lock_device_window(device);
        let context = PrimaryContext::retain(device)?;
        let _guard = context.enter()?;
        let mut range = VirtualRange::new(context);
        let prop = sys::CUmemAllocationProp::device(device.handle()?, sys::CU_MEM_HANDLE_TYPE_NONE);
        let handle = range.create(seg_bytes, &prop)?;
        // Physical pages now exist in the driver; count them against NVML immediately.
        reservation.mark_nvml_live();
        range.reserve(seg_bytes, granularity)?;
        range.map(0, seg_bytes, handle)?;
        range.grant(&[device], Protection::ReadWrite)?;
        let base = range.address();
        range.defer_private_reservation(reservation);
        (base, range)
    };

    let mut free_list = SegmentFreeList::new(seg_bytes);
    let offset = free_list
        .alloc(aligned)
        .ok_or_else(|| Error::invalid("fresh private segment did not hold its first block"))?;
    let seg = PrivateSegment {
        base,
        free_list,
        _range: range,
    };

    let seg_id = {
        let mut region = lock(&entry.region);
        if let Some(empty_idx) = region.segments.iter().position(Option::is_none) {
            region.segments[empty_idx] = Some(seg);
            empty_idx
        } else {
            let idx = region.segments.len();
            region.segments.push(Some(seg));
            idx
        }
    };

    Ok(PrivateAllocation {
        inner: Arc::new(PrivateAllocationInner {
            device,
            segment_id: seg_id,
            offset,
            aligned_bytes: aligned,
        }),
        address: base + offset as u64,
        bytes,
    })
}

/// Samples driver-attributed bytes on `device` excluding `created_bytes` and `nvml_counted_bytes`.
/// Returns `Ok(None)` when NVML is not available (e.g. CPU-only tests) or reports no process row
/// yet (before a CUDA context is initialized on `device`).
fn sample_driver_bytes(device: DeviceId) -> Result<Option<u64>> {
    let Some(nvml) = shared_nvml()? else {
        return Ok(None);
    };
    match nvml.process_storage(device) {
        Ok(total) => {
            let retained = crate::created_bytes(device);
            let private = nvml_counted_bytes(device);
            Ok(Some(total.saturating_sub(retained).saturating_sub(private)))
        }
        Err(Error::ProcessNotFound { .. }) => Ok(Some(0)),
        Err(Error::Driver { code, .. }) if code == sys::CUDA_ERROR_NO_DEVICE as i32 => Ok(None),
        Err(err) => Err(err),
    }
}

/// Exclusive per-GPU measurement window serializing driver-internal allocations inside this process
/// and across processes via [`StorageAccounting`].
///
/// Dropping without calling [`Self::settle`] or [`Self::settle_total`] still flushes deferred
/// releases, re-measures NVML, and invokes [`StorageAccounting::end_window`] so the Storage
/// Server's cross-process window is never leaked on early error returns.
pub struct MeasuredWindow {
    device: DeviceId,
    tag: StorageTag,
    prior_bytes: u64,
    before_driver: Option<u64>,
    backend: Option<Arc<dyn StorageAccounting>>,
    settled: bool,
    // Keep the local device lock held for the full window lifetime.
    _local: LocalWindowGuard,
}

impl MeasuredWindow {
    /// Enters the exclusive measurement window for `device`, flushing deferred releases BEFORE
    /// entering the remote Storage Server window so queued `PrivateReservation::drop` charges
    /// cannot deadlock against `WindowBegin`.
    pub fn enter(device: DeviceId, tag: StorageTag, prior_bytes: u64) -> Result<Self> {
        let local = lock_device_window(device);
        let _ = crate::reclaim::flush();
        let backend = lock(&entry_for(device).accounting).backend.clone();
        if let Some(ref backend) = backend {
            backend.begin_window(device)?;
        }
        let entry = entry_for(device);
        entry.active_windows.fetch_add(1, Ordering::AcqRel);

        let before = sample_driver_bytes(device);

        match before {
            Ok(before_driver) => Ok(Self {
                device,
                tag,
                prior_bytes,
                before_driver,
                backend,
                settled: false,
                _local: local,
            }),
            Err(err) => {
                entry.active_windows.fetch_sub(1, Ordering::AcqRel);
                if let Some(ref backend) = backend {
                    let _ = backend.end_window(device, tag, prior_bytes);
                }
                entry.drain_pending_unmaps();
                Err(err)
            }
        }
    }

    /// Flushes deferred releases, re-measures NVML, settles `prior_bytes + measured_delta` via
    /// [`StorageAccounting::end_window`], exits the window, and returns `(new_bytes, signed_delta)`.
    pub fn settle(mut self) -> Result<(u64, i64)> {
        let _ = crate::reclaim::flush();
        let after_driver = sample_driver_bytes(self.device)?;
        let delta = match (self.before_driver, after_driver) {
            (Some(before), Some(after)) => {
                (after as i128 - before as i128).clamp(i64::MIN as i128, i64::MAX as i128) as i64
            }
            _ => 0,
        };
        let new_bytes = self.prior_bytes.saturating_add_signed(delta);
        if self.tag == StorageTag::Process {
            set_process_bytes(self.device, new_bytes);
        }
        self.settled = true;
        let result = if let Some(ref backend) = self.backend {
            backend.end_window(self.device, self.tag, new_bytes)
        } else {
            Ok(())
        };
        self.finish_local();
        result.map(|()| (new_bytes, delta))
    }

    /// Settles an explicit caller-measured `total_bytes` via [`StorageAccounting::end_window`] and
    /// exits the window cleanly.
    pub fn settle_total(mut self, total_bytes: u64) -> Result<()> {
        let _ = crate::reclaim::flush();
        if self.tag == StorageTag::Process {
            set_process_bytes(self.device, total_bytes);
        }
        self.settled = true;
        let result = if let Some(ref backend) = self.backend {
            backend.end_window(self.device, self.tag, total_bytes)
        } else {
            Ok(())
        };
        self.finish_local();
        result
    }

    /// Flushes deferred releases, samples current live driver-attributed bytes on `self.device`,
    /// settles that exact live total into `self.tag`, and exits the window cleanly, returning
    /// `(settled_bytes, signed_delta)`. When NVML is unavailable (e.g. pure-CPU tests), falls back
    /// to [`Self::settle`].
    pub(crate) fn settle_observed(self) -> Result<(u64, i64)> {
        let _ = crate::reclaim::flush();
        match sample_driver_bytes(self.device)? {
            Some(current) => {
                let delta = match self.before_driver {
                    Some(before) => (current as i128 - before as i128)
                        .clamp(i64::MIN as i128, i64::MAX as i128)
                        as i64,
                    None => 0,
                };
                self.settle_total(current)?;
                Ok((current, delta))
            }
            None => self.settle(),
        }
    }

    /// Flushes deferred releases, samples current driver-attributed bytes on `self.device`,
    /// settles that exact total into `self.tag`, and exits the window cleanly.
    pub fn settle_current(self) -> Result<u64> {
        let _ = crate::reclaim::flush();
        let current = sample_driver_bytes(self.device)?.unwrap_or(0);
        self.settle_total(current)?;
        Ok(current)
    }

    fn finish_local(&self) {
        let entry = entry_for(self.device);
        let prev = entry.active_windows.fetch_sub(1, Ordering::AcqRel);
        if prev == 1 {
            entry.drain_pending_unmaps();
        }
    }
}

impl Drop for MeasuredWindow {
    fn drop(&mut self) {
        if self.settled {
            return;
        }
        self.settled = true;
        let _ = crate::reclaim::flush();
        let adjusted = match (self.before_driver, sample_driver_bytes(self.device)) {
            (Some(before), Ok(Some(after))) => {
                let delta = (after as i128 - before as i128)
                    .clamp(i64::MIN as i128, i64::MAX as i128) as i64;
                self.prior_bytes.saturating_add_signed(delta)
            }
            _ => self.prior_bytes,
        };
        if self.tag == StorageTag::Process {
            set_process_bytes(self.device, adjusted);
        }
        if let Some(ref backend) = self.backend {
            let _ = backend.end_window(self.device, self.tag, adjusted);
        }
        self.finish_local();
    }
}

/// Samples current driver-attributed bytes on `device` inside an exclusive [`MeasuredWindow`] and
/// settles `tag` (and `process_bytes(device)` when `tag == StorageTag::Process`) to that exact
/// baseline.
///
/// Called immediately after registering a device's accounting backend when a primary context may
/// already have been retained before registration (e.g., startup context preload), so subsequent
/// delta measurements (`Communicator::init_nccl`, module loads, graph instantiation) add onto the
/// true live driver baseline rather than zero.
pub fn settle_initial_driver_bytes(device: DeviceId, tag: StorageTag) -> Result<u64> {
    let window = MeasuredWindow::enter(device, tag, 0)?;
    let initial = sample_driver_bytes(device)?.unwrap_or(0);
    window.settle_total(initial)?;
    Ok(initial)
}

/// Runs `op` inside `device`'s exclusive [`MeasuredWindow`] for [`StorageTag::Process`], settling
/// the exact measured NVML delta into the device's shared `process_bytes` total and retrying on
/// CUDA OOM with doubling reclaim requests. Returns `(output, positive_measured_delta_bytes)`.
pub fn measure_process_with_oom_retry<T, F>(
    device: DeviceId,
    initial_reclaim_bytes: u64,
    mut op: F,
) -> Result<(T, u64)>
where
    F: FnMut() -> Result<T>,
{
    let mut reclaim_bytes = initial_reclaim_bytes.max(1);
    for attempt in 0..MAX_OOM_ATTEMPTS {
        let prior = process_bytes(device);
        let window = MeasuredWindow::enter(device, StorageTag::Process, prior)?;
        match op() {
            Ok(value) => {
                let (_settled, delta) = window.settle_observed()?;
                let added = u64::try_from(delta).unwrap_or(0);
                return Ok((value, added));
            }
            Err(err) if err.is_out_of_memory() && attempt + 1 < MAX_OOM_ATTEMPTS => {
                drop(window);
                let backend = lock(&entry_for(device).accounting).backend.clone();
                let Some(backend) = backend else {
                    return Err(err);
                };
                if !backend.reclaim(device, reclaim_bytes)? {
                    return Err(err);
                }
                let _ = crate::reclaim::flush();
                reclaim_bytes = reclaim_bytes.saturating_mul(2);
            }
            Err(err) => {
                drop(window);
                return Err(err);
            }
        }
    }
    unreachable!("MAX_OOM_ATTEMPTS > 0")
}

/// Whether `device` currently has a registered [`StorageAccounting`] backend.
///
/// Alias for [`is_registered`] kept solely for `backends/engine/src/process/topology/binding/ledger.rs`
/// (`:245`, `:303`, `:389`) until the Wave-2 merge switches those callers to [`is_registered`].
pub fn has_accounting(device: DeviceId) -> bool {
    is_registered(device)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;

    #[test]
    fn free_list_allocates_coalesces_and_empties_completely() {
        let mut fl = SegmentFreeList::new(4096);
        assert!(fl.is_empty());

        let a = fl.alloc(512).unwrap();
        let b = fl.alloc(1024).unwrap();
        let c = fl.alloc(2560).unwrap();
        assert_eq!((a, b, c), (0, 512, 1536));
        assert!(fl.alloc(256).is_none());
        assert!(!fl.is_empty());

        // Free middle then ends in out-of-order pattern and verify full coalescing.
        fl.free(b, 1024);
        assert_eq!(fl.free, vec![(512, 1024)]);
        fl.free(c, 2560);
        assert_eq!(fl.free, vec![(512, 3584)]);
        fl.free(a, 512);
        assert_eq!(fl.free, vec![(0, 4096)]);
        assert!(fl.is_empty());

        // Full capacity can be allocated as one contiguous block again.
        assert_eq!(fl.alloc(4096), Some(0));
        fl.free(0, 4096);
        assert!(fl.is_empty());
    }

    struct MockAccounting {
        limit: AtomicU64,
        charges: Mutex<Vec<u64>>,
        events: Mutex<Vec<String>>,
        reclaim_responses: Mutex<Vec<bool>>,
    }

    impl MockAccounting {
        fn new(limit: u64, reclaim_responses: Vec<bool>) -> Self {
            Self {
                limit: AtomicU64::new(limit),
                charges: Mutex::new(Vec::new()),
                events: Mutex::new(Vec::new()),
                reclaim_responses: Mutex::new(reclaim_responses),
            }
        }
    }

    impl StorageAccounting for MockAccounting {
        fn charge(&self, _device: DeviceId, total_bytes: u64) -> Result<()> {
            self.charges.lock().unwrap().push(total_bytes);
            if total_bytes > self.limit.load(Ordering::Acquire) {
                return Err(Error::invalid("quota exceeded"));
            }
            Ok(())
        }

        fn begin_window(&self, _device: DeviceId) -> Result<()> {
            self.events.lock().unwrap().push("begin".to_owned());
            Ok(())
        }

        fn end_window(&self, _device: DeviceId, tag: StorageTag, bytes: u64) -> Result<()> {
            self.events
                .lock()
                .unwrap()
                .push(format!("end:{tag:?}:{bytes}"));
            Ok(())
        }

        fn reclaim(&self, _device: DeviceId, bytes: u64) -> Result<bool> {
            self.events.lock().unwrap().push(format!("reclaim:{bytes}"));
            let mut responses = self.reclaim_responses.lock().unwrap();
            Ok(if responses.is_empty() {
                false
            } else {
                responses.remove(0)
            })
        }
    }

    #[test]
    fn private_reservation_prebooks_rolls_back_on_refusal_and_lowers_on_drop() {
        // Use a synthetic high device ordinal unused by real GPUs so tests stay isolated.
        let dev = DeviceId(9_001);
        let backend = Arc::new(MockAccounting::new(4096, Vec::new()));

        let _reg = register(dev, Arc::clone(&backend) as Arc<dyn StorageAccounting>).unwrap();
        assert!(is_registered(dev));
        assert_eq!(reserved_bytes(dev), 0);
        assert_eq!(nvml_counted_bytes(dev), 0);

        let r1 = reserve(dev, 2048, NvmlPresence::Counted).unwrap();
        assert_eq!(reserved_bytes(dev), 2048);
        assert_eq!(nvml_counted_bytes(dev), 0);
        r1.mark_nvml_live();
        assert_eq!(nvml_counted_bytes(dev), 2048);

        let r2 = reserve(dev, 1024, NvmlPresence::Excluded).unwrap();
        assert_eq!(reserved_bytes(dev), 3072);
        // Excluded does not add to `nvml_counted_bytes`.
        r2.mark_nvml_live();
        assert_eq!(nvml_counted_bytes(dev), 2048);

        // Exceeding limit fails BEFORE advancing `reserved_bytes`.
        assert!(reserve(dev, 2048, NvmlPresence::Counted).is_err());
        assert_eq!(reserved_bytes(dev), 3072);

        drop(r1);
        assert_eq!(reserved_bytes(dev), 1024);
        assert_eq!(nvml_counted_bytes(dev), 0);

        drop(r2);
        assert_eq!(reserved_bytes(dev), 0);
        assert_eq!(
            *backend.charges.lock().unwrap(),
            vec![2048, 3072, 5120, 1024, 0]
        );
    }

    #[test]
    fn private_reservation_add_nvml_live_clamps_and_reverts_exact_partial_bytes_on_drop() {
        let dev = DeviceId(9_003);
        let backend = Arc::new(MockAccounting::new(u64::MAX, Vec::new()));
        let _reg = register(dev, Arc::clone(&backend) as Arc<dyn StorageAccounting>).unwrap();

        let partial = reserve(dev, 4096, NvmlPresence::Counted).unwrap();
        partial.add_nvml_live(1024);
        assert_eq!(nvml_counted_bytes(dev), 1024);
        partial.add_nvml_live(512);
        assert_eq!(nvml_counted_bytes(dev), 1536);
        drop(partial);
        assert_eq!(nvml_counted_bytes(dev), 0);
        assert_eq!(reserved_bytes(dev), 0);

        let full = reserve(dev, 2048, NvmlPresence::Counted).unwrap();
        full.add_nvml_live(1024);
        full.add_nvml_live(4096); // Clamped to remaining 1024.
        assert_eq!(nvml_counted_bytes(dev), 2048);
        full.mark_nvml_live(); // Idempotent once full.
        assert_eq!(nvml_counted_bytes(dev), 2048);
        drop(full);
        assert_eq!(nvml_counted_bytes(dev), 0);
    }

    #[test]
    fn measured_window_exits_on_oom_doubles_reclaim_and_retries() {
        let dev = DeviceId(9_002);
        let backend = Arc::new(MockAccounting::new(u64::MAX, vec![true, true]));
        let _reg = register(dev, Arc::clone(&backend) as Arc<dyn StorageAccounting>).unwrap();
        set_process_bytes(dev, 500);

        let attempts = AtomicUsize::new(0);
        let (out, added) = measure_process_with_oom_retry(dev, 1024, || {
            let n = attempts.fetch_add(1, Ordering::AcqRel);
            if n < 2 {
                Err(Error::Driver {
                    call: "cuGraphInstantiateWithParams",
                    code: sys::CUDA_ERROR_OUT_OF_MEMORY as i32,
                    name: "CUDA_ERROR_OUT_OF_MEMORY",
                    message: "out of memory",
                })
            } else {
                Ok(42_u32)
            }
        })
        .unwrap();

        assert_eq!(out, 42);
        assert_eq!(added, 0);
        assert_eq!(process_bytes(dev), 500);
        assert_eq!(
            *backend.events.lock().unwrap(),
            vec![
                "begin",
                "end:Process:500",
                "reclaim:1024",
                "begin",
                "end:Process:500",
                "reclaim:2048",
                "begin",
                "end:Process:500",
            ]
        );
    }
}
