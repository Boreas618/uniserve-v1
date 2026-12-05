//! Per-device private VMM allocator, pre-booked VMM reservations, and exclusive device measurement
//! windows.
//!
//! Every process-private device allocation in the engine and collective runtime that is not
//! retained by the Storage Server as a shared weight or KV segment flows through this module:
//!
//! - [`allocate`] carves 256-byte-aligned blocks out of granularity-aligned `CU_MEM_HANDLE_TYPE_NONE`
//!   VMM segments, pre-booking each segment's exact physical bytes in the registered budget
//!   (`Item::Private` for serving ranks, `Item::Shadow` for the shadow sandbox) **before** calling
//!   `cuMemCreate`, and unmapping empty segments via [`crate::reclaim`] once every [`Lease`] of
//!   their blocks has dropped.
//! - [`reserve`] pre-books exact physical bytes in the same cumulative per-device budget for
//!   callers that manage their own local VMM handles directly (`DualMapping` local segments,
//!   `SegmentedMapping` local segments, NCCL multicast/fabric arenas, and `alltoall` exchange
//!   windows).
//! - [`MeasuredWindow`] serializes driver-internal GPU allocations (primary context, eager module
//!   loading, CUDA graph instantiation, NCCL/DeepEP communicator init, and graph trimming) per
//!   device both inside this process and across processes via [`WindowHook`], flushing deferred
//!   releases before each NVML reading so every driver delta is measured directly rather than
//!   estimated.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock};

use super::vmm::{Protection, VirtualRange};
use crate::driver::driver;
use crate::sys::cuda as sys;
use crate::{DeviceId, DevicePtr, DeviceRange, Error, Lease, Nvml, PrimaryContext, Result, lock};

/// Sub-allocation alignment within a private VMM segment, matching CUDA's guaranteed alignment for
/// linear allocations (`cuMemAlloc`).
pub const ALIGNMENT: usize = 256;

/// Default maximum retry attempts on CUDA OOM inside [`run_measured_with_oom_retry`].
const MAX_OOM_ATTEMPTS: usize = 6;

/// Which process-owned ledger item a [`MeasuredWindow`] settles into on the Storage Server.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum WindowItem {
    /// Driver-internal process overhead: primary context, eager modules, graph executables, NCCL.
    Process,
    /// Graph and scratch virtual pools.
    GraphPool,
    /// Process-private VMM allocations.
    Private,
    /// Shadow-sandbox device allocations (outside deployment quota, within whole-GPU room).
    Shadow,
    /// Transfer/copy staging buffers.
    Staging,
}

/// Cross-process Storage Server hook for per-GPU exclusive measurement windows and OOM reclaim.
///
/// The engine implements this over `StorageClient::{window_begin, window_end, request_reclaim}`;
/// `platform` never talks to the Storage Server directly.
pub trait WindowHook: Send + Sync {
    /// Enters the cross-process per-GPU exclusive measurement window (`Request::WindowBegin`).
    fn begin(&self, device: DeviceId) -> Result<()>;

    /// Settles exact driver-measured `bytes` for `item` and exits the window (`Request::WindowEnd`).
    fn end(&self, device: DeviceId, item: WindowItem, bytes: u64) -> Result<()>;

    /// Requests reclaim of at least `bytes` on `device` after a CUDA OOM
    /// (`Request::RequestReclaim`), returning `true` if space was freed.
    fn request_reclaim(&self, device: DeviceId, bytes: u64) -> Result<bool>;
}

/// Cumulative per-device private-budget callback (`bytes` is the new exact cumulative total on
/// `device`, never a delta). Returning `Err` aborts the allocation before any `cuMemCreate` runs.
pub type BudgetFn = Arc<dyn Fn(u64) -> Result<()> + Send + Sync>;

/// Whether the physical pages backed by a [`PrivateReservation`] are attributed to this process in
/// `Nvml::process_storage` without already being counted in [`crate::created_bytes`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NvmlPresence {
    /// Physical pages appear in `Nvml::process_storage(device)` and are NOT in
    /// [`crate::created_bytes`]; [`nvml_counted_bytes`] counts them while mapped so
    /// `Item::Process` subtracts them once and never double-counts `Item::Private`.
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

struct BudgetState {
    total_bytes: u64,
    token: u64,
    hook: Option<BudgetFn>,
}

struct WindowHookState {
    token: u64,
    hook: Option<Arc<dyn WindowHook>>,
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
    /// Number of active [`MeasuredWindow`]s on this device (0 or 1 under `static_window_mutex`).
    active_windows: AtomicUsize,
    /// Exact physical bytes mapped via `PrivateRegion` and `PrivateReservation(Counted)` that
    /// NVML attributes to this process and `created_bytes` does not count.
    nvml_counted_bytes: AtomicU64,
    /// Serializes cumulative `Item::Private` / `Item::Shadow` budget updates to the Storage Server.
    budget: Mutex<BudgetState>,
    /// Optional cross-process Storage Server window hook.
    window_hook: Mutex<WindowHookState>,
    /// Leaf lock protecting the segment free lists (never held across CUDA calls or RPCs).
    region: Mutex<RegionState>,
}

impl DeviceEntry {
    fn new() -> Self {
        Self {
            active_windows: AtomicUsize::new(0),
            nvml_counted_bytes: AtomicU64::new(0),
            budget: Mutex::new(BudgetState {
                total_bytes: 0,
                token: 0,
                hook: None,
            }),
            window_hook: Mutex::new(WindowHookState {
                token: 0,
                hook: None,
            }),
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

static REGISTRY: OnceLock<Mutex<BTreeMap<i32, Arc<DeviceEntry>>>> = OnceLock::new();
static NEXT_TOKEN: AtomicU64 = AtomicU64::new(1);

fn entry_for(device: DeviceId) -> Arc<DeviceEntry> {
    let map = REGISTRY.get_or_init(|| Mutex::new(BTreeMap::new()));
    let mut guard = lock(map);
    Arc::clone(
        guard
            .entry(device.0)
            .or_insert_with(|| Arc::new(DeviceEntry::new())),
    )
}

/// RAII guard unregistering a device's budget and window hooks when dropped (unless superseded by a
/// newer [`register`] call on the same device).
pub struct RegistrationGuard {
    device: DeviceId,
    token: u64,
}

impl Drop for RegistrationGuard {
    fn drop(&mut self) {
        let entry = entry_for(self.device);
        {
            let mut budget = lock(&entry.budget);
            if budget.token == self.token {
                budget.hook = None;
            }
        }
        {
            let mut wh = lock(&entry.window_hook);
            if wh.token == self.token {
                wh.hook = None;
            }
        }
    }
}

/// Registers the Storage Server budget callback and window hook for `device`.
///
/// If any private allocations or reservations already exist on `device` before registration,
/// `budget` is invoked immediately with the current cumulative total so the ledger starts exact.
pub fn register(
    device: DeviceId,
    budget: Option<BudgetFn>,
    window_hook: Option<Arc<dyn WindowHook>>,
) -> Result<RegistrationGuard> {
    let token = NEXT_TOKEN.fetch_add(1, Ordering::Relaxed);
    let entry = entry_for(device);
    {
        let mut state = lock(&entry.budget);
        if let Some(ref hook) = budget
            && state.total_bytes > 0
        {
            hook(state.total_bytes)?;
        }
        state.token = token;
        state.hook = budget;
    }
    {
        let mut wh = lock(&entry.window_hook);
        wh.token = token;
        wh.hook = window_hook;
    }
    Ok(RegistrationGuard { device, token })
}

/// Acquires the process-local exclusive device window lock for `device` (without contacting the
/// Storage Server). Used around local `cuMemCreate` calls so they never race an active
/// [`MeasuredWindow`] on the same device.
pub(crate) fn lock_device_window(device: DeviceId) -> LocalWindowGuard {
    let entry = entry_for(device);
    // SAFETY: `entry` is kept alive inside `LocalWindowGuard` for the guard's lifetime.
    // To avoid self-referential lifetimes, lock via a raw leak-free `Arc` + owned guard pattern:
    // keep `entry` in a static per-device registry so the `Mutex` address is `'static`!
    let _ = entry;
    LocalWindowGuard {
        _guard: lock(static_window_mutex(device)),
    }
}

/// Process-local lock guard returned by [`lock_device_window`].
pub(crate) struct LocalWindowGuard {
    _guard: MutexGuard<'static, ()>,
}

/// Returns a `'static` reference to `device`'s process-local window mutex.
fn static_window_mutex(device: DeviceId) -> &'static Mutex<()> {
    static LOCKS: OnceLock<Mutex<BTreeMap<i32, &'static Mutex<()>>>> = OnceLock::new();
    let map = LOCKS.get_or_init(|| Mutex::new(BTreeMap::new()));
    let mut guard = lock(map);
    guard
        .entry(device.0)
        .or_insert_with(|| Box::leak(Box::new(Mutex::new(()))))
}

/// Exact physical bytes on `device` currently mapped by `PrivateRegion` segments and live
/// `PrivateReservation(NvmlPresence::Counted)` guards. Subtracted alongside
/// [`crate::created_bytes`] and graph pools when computing `Item::Process` from NVML.
pub fn nvml_counted_bytes(device: DeviceId) -> u64 {
    entry_for(device).nvml_counted_bytes.load(Ordering::Acquire)
}

/// Exact cumulative private bytes currently booked in `device`'s budget (sum of all live
/// `PrivateRegion` segments and [`PrivateReservation`] guards).
pub fn reserved_bytes(device: DeviceId) -> u64 {
    lock(&entry_for(device).budget).total_bytes
}

/// RAII reservation of `bytes` in `device`'s cumulative private budget (`Item::Private` or
/// `Item::Shadow`).
///
/// Created via [`reserve`] **before** calling `cuMemCreate`, activated via
/// [`Self::mark_nvml_live`] once physical pages are created, and dropped **after** `cuMemRelease`
/// completes so the ledger lowers only once physical HBM has returned to the driver.
pub struct PrivateReservation {
    device: DeviceId,
    bytes: u64,
    nvml: NvmlPresence,
    nvml_live: AtomicBool,
    released: bool,
}

impl PrivateReservation {
    /// Marks the physical pages backed by this reservation as live in CUDA so
    /// [`nvml_counted_bytes`] includes them (for [`NvmlPresence::Counted`]).
    ///
    /// Call immediately after `cuMemCreate` succeeds while holding the local device window lock.
    pub fn mark_nvml_live(&self) {
        if self.nvml == NvmlPresence::Counted
            && self.bytes > 0
            && !self.nvml_live.swap(true, Ordering::AcqRel)
        {
            entry_for(self.device)
                .nvml_counted_bytes
                .fetch_add(self.bytes, Ordering::AcqRel);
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
        if self.nvml_live.swap(false, Ordering::AcqRel) {
            entry
                .nvml_counted_bytes
                .fetch_sub(self.bytes, Ordering::AcqRel);
        }
        if crate::reclaim::discarding() {
            return;
        }
        let mut state = lock(&entry.budget);
        state.total_bytes = state.total_bytes.saturating_sub(self.bytes);
        if let Some(ref hook) = state.hook {
            let _ = hook(state.total_bytes);
        }
    }
}

/// Pre-books `bytes` in `device`'s cumulative private budget **before** `cuMemCreate`.
///
/// The caller must call [`PrivateReservation::mark_nvml_live`] once `cuMemCreate` succeeds and
/// keep the returned guard alive until after `cuMemRelease` has completed.
pub fn reserve(device: DeviceId, bytes: u64, nvml: NvmlPresence) -> Result<PrivateReservation> {
    if bytes == 0 {
        return Ok(PrivateReservation {
            device,
            bytes: 0,
            nvml,
            nvml_live: AtomicBool::new(false),
            released: true,
        });
    }
    let entry = entry_for(device);
    let mut state = lock(&entry.budget);
    let next = state
        .total_bytes
        .checked_add(bytes)
        .ok_or_else(|| Error::invalid("private device budget overflow"))?;
    if let Some(ref hook) = state.hook {
        hook(next)?;
    }
    state.total_bytes = next;
    Ok(PrivateReservation {
        device,
        bytes,
        nvml,
        nvml_live: AtomicBool::new(false),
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
    let nvml = match Nvml::init() {
        Ok(nvml) => nvml,
        Err(Error::Load { .. } | Error::Disabled { .. }) => return Ok(None),
        Err(err) => return Err(err),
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
/// and across processes via [`WindowHook`].
///
/// Dropping without calling [`Self::settle`] or [`Self::settle_total`] still flushes deferred
/// releases, re-measures NVML, and invokes [`WindowHook::end`] so the Storage Server's cross-process
/// window is never leaked on early error returns.
pub struct MeasuredWindow {
    device: DeviceId,
    item: WindowItem,
    prior_bytes: u64,
    before_driver: Option<u64>,
    hook: Option<Arc<dyn WindowHook>>,
    settled: bool,
    // Keep the local device lock held for the full window lifetime.
    _local: LocalWindowGuard,
}

impl MeasuredWindow {
    /// Enters the exclusive measurement window for `device`, flushing deferred releases before
    /// recording the pre-operation NVML baseline.
    pub fn enter(device: DeviceId, item: WindowItem, prior_bytes: u64) -> Result<Self> {
        let local = lock_device_window(device);
        let hook = lock(&entry_for(device).window_hook).hook.clone();
        if let Some(ref hook) = hook {
            hook.begin(device)?;
        }
        let entry = entry_for(device);
        entry.active_windows.fetch_add(1, Ordering::AcqRel);

        let before = {
            let _ = crate::reclaim::flush();
            sample_driver_bytes(device)
        };

        match before {
            Ok(before_driver) => Ok(Self {
                device,
                item,
                prior_bytes,
                before_driver,
                hook,
                settled: false,
                _local: local,
            }),
            Err(err) => {
                entry.active_windows.fetch_sub(1, Ordering::AcqRel);
                if let Some(ref hook) = hook {
                    let _ = hook.end(device, item, prior_bytes);
                }
                entry.drain_pending_unmaps();
                Err(err)
            }
        }
    }

    /// Flushes deferred releases, re-measures NVML, settles `prior_bytes + measured_delta` via
    /// [`WindowHook::end`], exits the window, and returns `(new_bytes, signed_delta)`.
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
        self.settled = true;
        let result = if let Some(ref hook) = self.hook {
            hook.end(self.device, self.item, new_bytes)
        } else {
            Ok(())
        };
        self.finish_local();
        result.map(|()| (new_bytes, delta))
    }

    /// Settles an explicit caller-measured `total_bytes` via [`WindowHook::end`] and exits the
    /// window cleanly.
    pub fn settle_total(mut self, total_bytes: u64) -> Result<()> {
        let _ = crate::reclaim::flush();
        self.settled = true;
        let result = if let Some(ref hook) = self.hook {
            hook.end(self.device, self.item, total_bytes)
        } else {
            Ok(())
        };
        self.finish_local();
        result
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
        if let Some(ref hook) = self.hook {
            let _ = hook.end(self.device, self.item, adjusted);
        }
        self.finish_local();
    }
}

/// Runs `op` inside a per-GPU [`MeasuredWindow`], settling the exact measured delta on success
/// into `*item_bytes`. If `op` fails with CUDA OOM and a [`WindowHook`] is registered, exits the
/// window, calls [`WindowHook::request_reclaim`] with doubling segment sizes starting from
/// `initial_reclaim_bytes`, flushes deferred frees, and retries until space is freed or exhausted.
pub fn run_measured_with_oom_retry<T, F>(
    device: DeviceId,
    item: WindowItem,
    item_bytes: &mut u64,
    initial_reclaim_bytes: u64,
    mut op: F,
) -> Result<T>
where
    F: FnMut() -> Result<T>,
{
    let mut reclaim_bytes = initial_reclaim_bytes.max(1);
    for attempt in 0..MAX_OOM_ATTEMPTS {
        let window = MeasuredWindow::enter(device, item, *item_bytes)?;
        match op() {
            Ok(value) => {
                let (settled, _delta) = window.settle()?;
                *item_bytes = settled;
                return Ok(value);
            }
            Err(err) if err.is_out_of_memory() && attempt + 1 < MAX_OOM_ATTEMPTS => {
                // Drop `window` first so the Storage Server window closes and predecessors can
                // reclaim before we call `request_reclaim`.
                drop(window);
                let hook = lock(&entry_for(device).window_hook).hook.clone();
                let Some(hook) = hook else {
                    return Err(err);
                };
                if !hook.request_reclaim(device, reclaim_bytes)? {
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

/// Whether `device` currently has a registered Storage Server [`WindowHook`].
pub fn has_window_hook(device: DeviceId) -> bool {
    lock(&entry_for(device).window_hook).hook.is_some()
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

    #[test]
    fn private_reservation_prebooks_rolls_back_on_refusal_and_lowers_on_drop() {
        // Use a synthetic high device ordinal unused by real GPUs so tests stay isolated.
        let dev = DeviceId(9_001);
        let calls: Arc<Mutex<Vec<u64>>> = Arc::new(Mutex::new(Vec::new()));
        let limit = Arc::new(AtomicU64::new(4096));

        let calls_hook = Arc::clone(&calls);
        let limit_hook = Arc::clone(&limit);
        let budget: BudgetFn = Arc::new(move |total| {
            calls_hook.lock().unwrap().push(total);
            if total > limit_hook.load(Ordering::Acquire) {
                return Err(Error::invalid("quota exceeded"));
            }
            Ok(())
        });

        let _reg = register(dev, Some(budget), None).unwrap();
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
        assert_eq!(*calls.lock().unwrap(), vec![2048, 3072, 5120, 1024, 0]);
    }

    struct RecordingWindowHook {
        events: Mutex<Vec<String>>,
        reclaim_responses: Mutex<Vec<bool>>,
    }

    impl WindowHook for RecordingWindowHook {
        fn begin(&self, _device: DeviceId) -> Result<()> {
            self.events.lock().unwrap().push("begin".to_owned());
            Ok(())
        }

        fn end(&self, _device: DeviceId, item: WindowItem, bytes: u64) -> Result<()> {
            self.events
                .lock()
                .unwrap()
                .push(format!("end:{item:?}:{bytes}"));
            Ok(())
        }

        fn request_reclaim(&self, _device: DeviceId, bytes: u64) -> Result<bool> {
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
    fn measured_window_exits_on_oom_doubles_reclaim_and_retries() {
        let dev = DeviceId(9_002);
        let hook = Arc::new(RecordingWindowHook {
            events: Mutex::new(Vec::new()),
            reclaim_responses: Mutex::new(vec![true, true]),
        });
        let _reg = register(dev, None, Some(Arc::clone(&hook) as Arc<dyn WindowHook>)).unwrap();

        let attempts = AtomicUsize::new(0);
        let mut item_bytes = 500_u64;
        let out =
            run_measured_with_oom_retry(dev, WindowItem::Process, &mut item_bytes, 1024, || {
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
        assert_eq!(item_bytes, 500);
        assert_eq!(
            *hook.events.lock().unwrap(),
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
