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
//!   NCCL multicast/fabric arenas, and `alltoall` exchange windows).
//! - [`MeasuredWindow`] serializes driver-internal GPU allocations (primary context, eager module
//!   loading, CUDA graph instantiation, NCCL/DeepEP communicator init, and graph trimming) per
//!   device both inside this process and across processes via [`StorageAccounting`], flushing
//!   deferred releases before each NVML reading so every driver delta is measured directly rather
//!   than estimated.

use std::cell::RefCell;
use std::collections::{BTreeMap, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicI64, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, LazyLock, Mutex, PoisonError};

pub use hlse_core::device_storage::{QuotaClass, StorageTag};

use super::vmm::{Protection, VirtualRange};
use crate::Background;
use crate::driver::driver;
use crate::sys::cuda as sys;
use crate::{DeviceId, DevicePtr, DeviceRange, Error, Lease, Nvml, PrimaryContext, Result, lock};

/// Sub-allocation alignment within a private VMM segment, matching CUDA's guaranteed alignment for
/// linear allocations (`cuMemAlloc`).
pub const ALIGNMENT: usize = 256;

/// Per-device accounting backend for private VMM pre-booking, cross-process exclusive measurement
/// windows, and OOM reclaim.
///
/// The engine implements this over `StorageClient`; `platform` never talks to the Storage Server
/// directly.
pub trait StorageAccounting: Send + Sync + 'static {
    /// Applies a sequenced signed byte delta (`seq >= 1`, `delta_bytes != 0`) to `device`'s
    /// private VMM reservation.
    ///
    /// Positive deltas pre-book bytes before `cuMemCreate` and return `Err(Error::Quota(_))` when
    /// the device budget cannot fit the raise; negative deltas release bytes after teardown.
    /// Backends treat each `(device, seq)` idempotently so duplicate deliveries or slot handoffs
    /// never double-apply a delta.
    fn apply_delta(&self, device: DeviceId, seq: u64, delta_bytes: i64) -> Result<()>;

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
    /// `DualMapping::create` via `PhysicalAllocation::create`), so [`nvml_counted_bytes`]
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
    /// Exact cumulative bytes of live reservations on this device (for [`reserved_bytes`] and
    /// initial sync when registering a backend).
    committed_bytes: u64,
    /// Strictly monotonic sequence number shared across all sequenced deltas issued on this
    /// device, so every positive or negative delta (and every compensating delta on handoff)
    /// carries a unique `seq >= 1`.
    next_seq: u64,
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

/// Scope-local budget and private VMM segment pool for one device.
///
/// The process default scope lives in [`DeviceEntry::default_scope`] and books the private
/// storage no serving scope owns. A serving [`PrivateScope`] ([`PrivateScope::serving`]) allocates
/// its own `ScopeEntry` per touched device, so one epoch of a resident engine process books its
/// [`StorageTag::Private`] storage under its own backend while its driver memory is measured with
/// the whole process ([`StorageTag::Process`]). An isolated [`PrivateScope`] ([`PrivateScope::new`])
/// allocates its own `ScopeEntry` per touched device so colocated in-process sanitizer runs book
/// exclusively under [`StorageTag::Sanitizer`] without ever colliding with or charging live
/// serving's quota. Every scope shares the device-wide physical NVML counters
/// (`nvml_counted_bytes`, `isolated_driver_bytes`) and the exclusive device window lock on
/// [`DeviceEntry`].
struct ScopeEntry {
    device: DeviceId,
    isolated: bool,
    /// Owning [`DeviceEntry`] captured when a [`PrivateScope`] creates this entry (`None` for
    /// [`DeviceEntry::default_scope`] to avoid an `Arc` cycle). Keeping the owner directly lets
    /// cross-thread drops update `isolated_driver_bytes` on the exact originating device state.
    device_entry: Option<Arc<DeviceEntry>>,
    /// Delta-measured driver bytes attributed to this isolated scope on `device` (unused for the
    /// default process scope, whose serving total lives in [`DeviceEntry::process_bytes`]).
    driver_bytes: AtomicU64,
    /// Single short-lived leaf lock protecting per-scope reservation bytes, sequence counter,
    /// and registered backend handle (never held across `StorageAccounting` RPCs).
    accounting: Mutex<AccountingState>,
    /// Leaf lock protecting the segment free lists (never held across CUDA calls or RPCs).
    region: Mutex<RegionState>,
}

impl std::fmt::Debug for ScopeEntry {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ScopeEntry")
            .field("device", &self.device)
            .field("isolated", &self.isolated)
            .finish_non_exhaustive()
    }
}

impl ScopeEntry {
    fn new(device: DeviceId, isolated: bool, device_entry: Option<Arc<DeviceEntry>>) -> Self {
        Self {
            device,
            isolated,
            device_entry,
            driver_bytes: AtomicU64::new(0),
            accounting: Mutex::new(AccountingState {
                committed_bytes: 0,
                next_seq: 1,
                token: 0,
                backend: None,
            }),
            region: Mutex::new(RegionState {
                granularity: None,
                segments: Vec::new(),
                pending_unmaps: Vec::new(),
            }),
        }
    }

    fn reset(&self) {
        self.driver_bytes.store(0, Ordering::Release);
        {
            let mut accounting = lock(&self.accounting);
            accounting.committed_bytes = 0;
            accounting.backend = None;
            accounting.token = NEXT_TOKEN.fetch_add(1, Ordering::Relaxed);
        }
        let (segments, pending_unmaps) = {
            let mut region = lock(&self.region);
            region.granularity = None;
            (
                std::mem::take(&mut region.segments),
                std::mem::take(&mut region.pending_unmaps),
            )
        };
        drop(segments);
        drop(pending_unmaps);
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

    /// Updates `self.driver_bytes` to `new_bytes` and reflects the exact signed change into
    /// `DeviceEntry::isolated_driver_bytes` so concurrent live-serving NVML sampling never
    /// double-counts this isolated scope's driver allocations.
    fn set_isolated_driver_bytes(&self, new_bytes: u64) {
        if !self.isolated {
            return;
        }
        let prev = self.driver_bytes.swap(new_bytes, Ordering::AcqRel);
        let Some(device_entry) = self.device_entry.as_ref() else {
            return;
        };
        if new_bytes >= prev {
            device_entry
                .isolated_driver_bytes
                .fetch_add(new_bytes - prev, Ordering::AcqRel);
        } else {
            saturating_sub_atomic(&device_entry.isolated_driver_bytes, prev - new_bytes);
        }
    }
}

fn saturating_sub_atomic(counter: &AtomicU64, delta: u64) {
    if delta == 0 {
        return;
    }
    let mut cur = counter.load(Ordering::Acquire);
    loop {
        let next = cur.saturating_sub(delta);
        match counter.compare_exchange_weak(cur, next, Ordering::AcqRel, Ordering::Acquire) {
            Ok(_) => return,
            Err(observed) => cur = observed,
        }
    }
}

/// Per-device state for physical NVML accounting and exclusive measurement windows, paired with
/// the default serving [`ScopeEntry`] and owned by [`crate::context::DeviceState`].
pub(crate) struct DeviceEntry {
    /// Number of active [`MeasuredWindow`]s on this device (0 or 1 under `window_lock`).
    active_windows: AtomicUsize,
    /// Exact physical bytes mapped via `PrivateRegion` and `PrivateReservation(Counted)` across
    /// all scopes that NVML attributes to this process and `created_bytes` does not count.
    nvml_counted_bytes: AtomicU64,
    /// Exact sum of delta-measured driver bytes currently attributed to active isolated
    /// [`PrivateScope`]s on this device (e.g. an in-process sanitizer's NCCL communicator or CUDA
    /// graph executables), subtracted by live serving's [`sample_driver_bytes`].
    isolated_driver_bytes: AtomicU64,
    /// Last exact settled `StorageTag::Process` total on this device (updated inside
    /// `MeasuredWindow` settlement so worker, capture, and retarget threads share one
    /// authoritative figure).
    process_bytes: AtomicU64,
    /// Cumulative signed raw-driver delta measured across non-isolated (serving) windows and
    /// collectives on this device. Unlike `process_bytes`, this counter only records deltas from
    /// serving operations that themselves moved `raw_driver` (never unsettled catch-up sweeps), so
    /// an isolated scope's conservation delta across an out-of-window collective subtracts
    /// concurrent serving allocations without double-subtracting pre-existing unsettled bytes.
    serving_driver_delta: AtomicI64,
    /// Default process-wide serving scope for this device (`isolated == false`).
    default_scope: Arc<ScopeEntry>,
    /// The serving scope that books, in place of the default scope, the private storage of the
    /// threads that run in no scope ([`set_process_scope`]).
    process_scope: Mutex<Option<std::sync::Weak<PrivateScopeInner>>>,
    /// Every other live scope that touched this device ([`PrivateScope`]), so the end of any
    /// measurement window tears down the empty segments each scope deferred while a window was
    /// open, whichever scope opened the window.
    scopes: Mutex<Vec<std::sync::Weak<ScopeEntry>>>,
    /// Process-local exclusive device window lock held across local `cuMemCreate` and
    /// `MeasuredWindow` calls so concurrent measurements never race on the same device.
    window: (Mutex<bool>, std::sync::Condvar),
}

impl std::fmt::Debug for DeviceEntry {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DeviceEntry")
            .field(
                "active_windows",
                &self.active_windows.load(Ordering::Relaxed),
            )
            .field(
                "nvml_counted_bytes",
                &self.nvml_counted_bytes.load(Ordering::Relaxed),
            )
            .field(
                "isolated_driver_bytes",
                &self.isolated_driver_bytes.load(Ordering::Relaxed),
            )
            .field("process_bytes", &self.process_bytes.load(Ordering::Relaxed))
            .finish_non_exhaustive()
    }
}

impl DeviceEntry {
    pub(crate) fn new(device: DeviceId) -> Self {
        Self {
            active_windows: AtomicUsize::new(0),
            nvml_counted_bytes: AtomicU64::new(0),
            isolated_driver_bytes: AtomicU64::new(0),
            process_bytes: AtomicU64::new(0),
            serving_driver_delta: AtomicI64::new(0),
            default_scope: Arc::new(ScopeEntry::new(device, false, None)),
            process_scope: Mutex::new(None),
            scopes: Mutex::new(Vec::new()),
            window: (Mutex::new(false), std::sync::Condvar::new()),
        }
    }

    pub(crate) fn reset(&self) {
        self.active_windows.store(0, Ordering::Release);
        self.nvml_counted_bytes.store(0, Ordering::Release);
        self.isolated_driver_bytes.store(0, Ordering::Release);
        self.process_bytes.store(0, Ordering::Release);
        self.serving_driver_delta.store(0, Ordering::Release);
        *lock(&self.process_scope) = None;
        self.default_scope.reset();
    }

    #[cfg(test)]
    pub(crate) fn nvml_counted_bytes_for_test(&self) -> u64 {
        self.nvml_counted_bytes.load(Ordering::Acquire)
    }

    fn drain_pending_unmaps(&self) {
        self.default_scope.drain_pending_unmaps();
        let scopes: Vec<Arc<ScopeEntry>> = {
            let mut scopes = lock(&self.scopes);
            scopes.retain(|scope| scope.strong_count() > 0);
            scopes.iter().filter_map(std::sync::Weak::upgrade).collect()
        };
        for scope in scopes {
            scope.drain_pending_unmaps();
        }
    }

    fn track_scope(&self, scope: &Arc<ScopeEntry>) {
        let mut scopes = lock(&self.scopes);
        scopes.retain(|tracked| tracked.strong_count() > 0);
        scopes.push(Arc::downgrade(scope));
    }
}

struct PrivateScopeInner {
    /// Whether the scope's driver memory is measured apart from the serving process
    /// ([`PrivateScope::new`]) or with it ([`PrivateScope::serving`]).
    isolated: bool,
    entries: Mutex<BTreeMap<i32, Arc<ScopeEntry>>>,
}

impl PrivateScopeInner {
    fn entry_for(&self, device: DeviceId) -> Arc<ScopeEntry> {
        let mut entries = lock(&self.entries);
        Arc::clone(entries.entry(device.0).or_insert_with(|| {
            let device_entry = entry_for(device);
            let scope = Arc::new(ScopeEntry::new(
                device,
                self.isolated,
                Some(Arc::clone(&device_entry)),
            ));
            device_entry.track_scope(&scope);
            scope
        }))
    }
}

impl Drop for PrivateScopeInner {
    fn drop(&mut self) {
        let entries: Vec<Arc<ScopeEntry>> = lock(&self.entries).values().cloned().collect();
        for entry in entries {
            entry.set_isolated_driver_bytes(0);
            entry.drain_pending_unmaps();
        }
    }
}

/// Thread-scoped private VMM pool and [`StorageAccounting`] domain.
///
/// Entering a [`PrivateScope`] routes [`register`], [`reserve`], [`allocate`], and
/// [`MeasuredWindow`] on the current thread into an independent per-device budget and VMM segment
/// pool, while still coordinating device-wide NVML counters and measurement windows. A
/// reservation remembers the scope it was booked in, so it is released there from any thread.
///
/// - An isolated scope ([`PrivateScope::new`], for example an in-process sanitizer session, whose
///   storage is booked outside its deployment's quota at its exact size) also measures its driver
///   memory apart from live serving and books it with its private storage under
///   [`StorageTag::Sanitizer`].
/// - A serving scope ([`PrivateScope::serving`], one per epoch of a resident engine process) books
///   only its private storage apart: its measurement windows settle the process's driver memory
///   ([`StorageTag::Process`]) exactly as the default scope's do.
#[derive(Clone)]
pub struct PrivateScope(Arc<PrivateScopeInner>);

impl Default for PrivateScope {
    fn default() -> Self {
        Self::new()
    }
}

impl PrivateScope {
    /// Creates a fresh isolated private-accounting scope.
    pub fn new() -> Self {
        Self(Arc::new(PrivateScopeInner {
            isolated: true,
            entries: Mutex::new(BTreeMap::new()),
        }))
    }

    /// Creates a fresh serving scope: its private storage has a budget and a backend of its own,
    /// and its driver memory belongs to the serving process like the default scope's.
    pub fn serving() -> Self {
        Self(Arc::new(PrivateScopeInner {
            isolated: false,
            entries: Mutex::new(BTreeMap::new()),
        }))
    }

    /// Installs this scope as the active [`PrivateScope`] on the current thread until the returned
    /// guard drops.
    pub fn enter(&self) -> PrivateScopeGuard {
        let previous = ACTIVE_SCOPE.with(|slot| slot.borrow_mut().replace(Arc::clone(&self.0)));
        PrivateScopeGuard { previous }
    }

    /// Exact cumulative VMM bytes currently reserved in this scope on `device`.
    pub fn reserved_bytes(&self, device: DeviceId) -> u64 {
        let entry = lock(&self.0.entries).get(&device.0).cloned();
        entry.map_or(0, |scope| lock(&scope.accounting).committed_bytes)
    }

    /// Exact delta-measured driver bytes currently attributed to this scope on `device`.
    pub fn driver_bytes(&self, device: DeviceId) -> u64 {
        let entry = lock(&self.0.entries).get(&device.0).cloned();
        entry.map_or(0, |scope| scope.driver_bytes.load(Ordering::Acquire))
    }

    /// Total physical GPU bytes (`reserved_bytes + driver_bytes`) currently tracked in this scope
    /// on `device`.
    pub fn total_bytes(&self, device: DeviceId) -> u64 {
        self.reserved_bytes(device)
            .saturating_add(self.driver_bytes(device))
    }

    /// Releases any tracked delta-measured driver bytes for `device` in this scope back to zero
    /// (called during orderly sanitizer teardown after streams, graphs, and communicators drop).
    pub fn reset_driver_bytes(&self, device: DeviceId) {
        let entry = lock(&self.0.entries).get(&device.0).cloned();
        if let Some(scope) = entry {
            scope.set_isolated_driver_bytes(0);
        }
    }
}

/// RAII guard restoring the calling thread's previous [`PrivateScope`] on drop.
pub struct PrivateScopeGuard {
    previous: Option<Arc<PrivateScopeInner>>,
}

impl Drop for PrivateScopeGuard {
    fn drop(&mut self) {
        let previous = self.previous.take();
        ACTIVE_SCOPE.with(|slot| {
            *slot.borrow_mut() = previous;
        });
    }
}

thread_local! {
    static ACTIVE_SCOPE: RefCell<Option<Arc<PrivateScopeInner>>> = const { RefCell::new(None) };
}

/// Returns a clone of the calling thread's active [`PrivateScope`], or `None` when running in the
/// process default scope.
pub fn current_scope() -> Option<PrivateScope> {
    ACTIVE_SCOPE.with(|slot| slot.borrow().as_ref().cloned().map(PrivateScope))
}

/// Spawns `body` on `threads` inside the [`PrivateScope`] active on the calling thread, with a
/// background capability of its own admitted as the caller's ([`Background::spawn_in`]).
///
/// The active scope is thread-local, so a helper thread that the platform starts for its caller
/// would otherwise reserve, allocate and measure in the process default scope: an in-process
/// sanitizer's storage would then be booked as live serving's [`StorageTag::Private`] inside the
/// deployment's quota rather than under [`StorageTag::Sanitizer`]. A helper thread that does
/// private VMM work on its caller's behalf is started here, so the work is booked exactly where
/// the caller's own would be.
///
/// # Panics
///
/// When the operating system refuses the thread, as [`std::thread::Scope::spawn`] does.
pub fn spawn_in_scope<'scope, T: Send + 'scope>(
    background: &Background,
    threads: &'scope std::thread::Scope<'scope, '_>,
    body: impl FnOnce(&Background) -> T + Send + 'scope,
) -> std::thread::ScopedJoinHandle<'scope, T> {
    let scope = current_scope();
    background.spawn_in(threads, move |background| {
        let _entered = scope.as_ref().map(PrivateScope::enter);
        body(background)
    })
}

fn active_scope_entry(device: DeviceId) -> Arc<ScopeEntry> {
    let scoped = ACTIVE_SCOPE.with(|slot| slot.borrow().as_ref().cloned());
    if let Some(scope) = scoped {
        return scope.entry_for(device);
    }
    let device_entry = entry_for(device);
    let process = lock(&device_entry.process_scope)
        .as_ref()
        .and_then(std::sync::Weak::upgrade);
    match process {
        Some(scope) => scope.entry_for(device),
        None => Arc::clone(&device_entry.default_scope),
    }
}

/// Makes `scope` book the private storage of the threads that run in no scope on `device`, in
/// place of the default scope, or ends that with `None`. A serving engine process sets the scope of
/// its newest epoch, so that a helper thread's storage (a collective's buffers, a copy engine's
/// staging) is booked under that epoch with the epoch's own private storage, not apart from it. A
/// reservation stays with the scope it was booked in, whichever scope is set later.
pub fn set_process_scope(device: DeviceId, scope: Option<&PrivateScope>) {
    *lock(&entry_for(device).process_scope) = scope.map(|scope| Arc::downgrade(&scope.0));
}

enum ReleaseCommand {
    Apply {
        device: DeviceId,
        seq: u64,
        delta_bytes: i64,
        backend: Arc<dyn StorageAccounting>,
    },
    Flush(std::sync::mpsc::SyncSender<()>),
}

/// Dedicated background worker dispatching queued negative accounting deltas from
/// [`PrivateReservation::drop`] so `Drop` never blocks on synchronous RPCs.
struct ReleaseDispatcher {
    queue: Mutex<VecDeque<ReleaseCommand>>,
    ready: Condvar,
    started: AtomicBool,
}

impl ReleaseDispatcher {
    fn new() -> Self {
        Self {
            queue: Mutex::new(VecDeque::new()),
            ready: Condvar::new(),
            started: AtomicBool::new(false),
        }
    }

    fn ensure_started(&'static self) {
        if self.started.load(Ordering::Acquire) {
            return;
        }
        if self
            .started
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .is_err()
        {
            return;
        }
        if let Err(error) = std::thread::Builder::new()
            .name("private-accounting".to_owned())
            .spawn(move || self.run())
        {
            self.started.store(false, Ordering::Release);
            eprintln!("failed to spawn private-accounting release thread: {error}");
        }
    }

    fn run(&self) {
        loop {
            let cmd = {
                let mut queue = lock(&self.queue);
                while queue.is_empty() {
                    queue = self
                        .ready
                        .wait(queue)
                        .unwrap_or_else(PoisonError::into_inner);
                }
                queue.pop_front()
            };
            let Some(cmd) = cmd else {
                continue;
            };
            match cmd {
                ReleaseCommand::Apply {
                    device,
                    seq,
                    delta_bytes,
                    backend,
                } => {
                    if !crate::reclaim::discarding() {
                        let _ = backend.apply_delta(device, seq, delta_bytes);
                    }
                }
                ReleaseCommand::Flush(done) => {
                    let _ = done.send(());
                }
            }
        }
    }

    fn enqueue(
        &'static self,
        device: DeviceId,
        seq: u64,
        delta_bytes: i64,
        backend: Arc<dyn StorageAccounting>,
    ) {
        self.ensure_started();
        let mut queue = lock(&self.queue);
        queue.push_back(ReleaseCommand::Apply {
            device,
            seq,
            delta_bytes,
            backend,
        });
        self.ready.notify_one();
    }

    fn flush(&'static self) {
        if !self.started.load(Ordering::Acquire) || crate::reclaim::discarding() {
            return;
        }
        let (tx, rx) = std::sync::mpsc::sync_channel(1);
        {
            let mut queue = lock(&self.queue);
            queue.push_back(ReleaseCommand::Flush(tx));
            self.ready.notify_one();
        }
        let _ = rx.recv();
    }
}

static RELEASE_DISPATCHER: LazyLock<ReleaseDispatcher> = LazyLock::new(ReleaseDispatcher::new);

/// Waits until all negative private-accounting deltas already enqueued by
/// [`PrivateReservation::drop`] have been delivered by the background `private-accounting` thread.
pub fn flush_releases(_background: &Background) {
    RELEASE_DISPATCHER.flush();
}

static SHARED_NVML: LazyLock<Mutex<Option<Arc<Nvml>>>> = LazyLock::new(|| Mutex::new(None));
static NEXT_TOKEN: AtomicU64 = AtomicU64::new(1);

/// Releases the process-shared NVML session during [`crate::PrimaryContext::reset_all`].
pub(crate) fn clear_shared_nvml() {
    let shared = lock(&SHARED_NVML).take();
    drop(shared);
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
    crate::context::device_state(device).private()
}

/// RAII guard unregistering a device's [`StorageAccounting`] backend when dropped (unless
/// superseded by a newer [`register`] call on the same device).
pub struct AccountingGuard {
    scope: Arc<ScopeEntry>,
    token: u64,
}

impl Drop for AccountingGuard {
    fn drop(&mut self) {
        let mut accounting = lock(&self.scope.accounting);
        if accounting.token == self.token {
            accounting.backend = None;
            accounting.token = NEXT_TOKEN.fetch_add(1, Ordering::Relaxed);
        }
    }
}

/// Installs `backend` on `scope`, applying any pre-existing `committed_bytes` as a sequenced
/// positive delta before publishing `backend` to concurrent callers. If `committed_bytes` changes
/// concurrently while the initial delta is in flight, reconciles with a fresh sequenced delta
/// without holding any outer gate lock across RPCs.
fn install_backend(
    scope: &Arc<ScopeEntry>,
    device: DeviceId,
    backend: Arc<dyn StorageAccounting>,
    only_if_unregistered: bool,
) -> Result<Option<AccountingGuard>> {
    let token = NEXT_TOKEN.fetch_add(1, Ordering::Relaxed);
    let mut synced_bytes: u64 = 0;

    loop {
        let next_step = {
            let mut state = lock(&scope.accounting);
            if only_if_unregistered && state.backend.is_some() {
                let comp = if synced_bytes > 0 {
                    let seq = state.next_seq;
                    state.next_seq += 1;
                    Some((seq, synced_bytes))
                } else {
                    None
                };
                drop(state);
                if let Some((seq, bytes)) = comp
                    && let Ok(neg) = i64::try_from(bytes).map(|v| -v)
                {
                    RELEASE_DISPATCHER.enqueue(device, seq, neg, Arc::clone(&backend));
                }
                return Ok(None);
            }
            if state.committed_bytes == synced_bytes {
                state.token = token;
                state.backend = Some(Arc::clone(&backend));
                return Ok(Some(AccountingGuard {
                    scope: Arc::clone(scope),
                    token,
                }));
            }
            if state.committed_bytes < synced_bytes {
                let release = synced_bytes - state.committed_bytes;
                let seq = state.next_seq;
                state.next_seq += 1;
                state.token = token;
                state.backend = Some(Arc::clone(&backend));
                drop(state);
                if let Ok(neg) = i64::try_from(release).map(|v| -v) {
                    RELEASE_DISPATCHER.enqueue(device, seq, neg, Arc::clone(&backend));
                }
                return Ok(Some(AccountingGuard {
                    scope: Arc::clone(scope),
                    token,
                }));
            }
            let delta_u64 = state.committed_bytes - synced_bytes;
            let delta = i64::try_from(delta_u64)
                .map_err(|_| Error::invalid("private device reservation exceeds i64::MAX"))?;
            let seq = state.next_seq;
            state.next_seq += 1;
            (seq, delta, delta_u64)
        };

        let (seq, delta, delta_u64) = next_step;
        if let Err(err) = backend.apply_delta(device, seq, delta) {
            if synced_bytes > 0 {
                let comp_seq = {
                    let mut state = lock(&scope.accounting);
                    let s = state.next_seq;
                    state.next_seq += 1;
                    s
                };
                if let Ok(neg) = i64::try_from(synced_bytes).map(|v| -v) {
                    RELEASE_DISPATCHER.enqueue(device, comp_seq, neg, Arc::clone(&backend));
                }
            }
            return Err(err);
        }
        synced_bytes += delta_u64;
    }
}

/// Registers the [`StorageAccounting`] backend for `device` in the active scope.
///
/// If any private allocations or reservations already exist on `device` in the active scope before
/// registration, [`StorageAccounting::charge`] is invoked outside the accounting lock with the
/// current cumulative total so the ledger starts exact without blocking concurrent readers on RPC.
pub fn register(device: DeviceId, backend: Arc<dyn StorageAccounting>) -> Result<AccountingGuard> {
    let scope = active_scope_entry(device);
    install_backend(&scope, device, backend, false)?
        .ok_or_else(|| Error::invalid("unconditional accounting registration unexpectedly skipped"))
}

/// Registers the [`StorageAccounting`] backend for `device` in the process default scope, whichever
/// scope the calling thread is in.
///
/// The default scope books the private storage that no serving scope owns, and its backend is the
/// one the measurement windows of serving scopes settle the process's driver memory through.
pub fn register_default(
    device: DeviceId,
    backend: Arc<dyn StorageAccounting>,
) -> Result<AccountingGuard> {
    let scope = Arc::clone(&entry_for(device).default_scope);
    install_backend(&scope, device, backend, false)?
        .ok_or_else(|| Error::invalid("unconditional accounting registration unexpectedly skipped"))
}

/// Registers `device`'s [`StorageAccounting`] backend in the active scope only if no backend is
/// currently active there.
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
    let scope = active_scope_entry(device);
    if lock(&scope.accounting).backend.is_some() {
        return Ok(None);
    }
    // Construct the backend outside `scope.accounting` so connection setup never blocks readers.
    let backend = make_backend()?;
    install_backend(&scope, device, backend, true)
}

/// Returns whether `device` has a registered [`StorageAccounting`] backend in the active scope.
pub fn is_registered(device: DeviceId) -> bool {
    lock(&active_scope_entry(device).accounting)
        .backend
        .is_some()
}

/// Requests reclaiming at least `bytes` on `device` via the active scope's registered
/// [`StorageAccounting`] backend.
///
/// Returns `Ok(false)` when no backend is registered or all reclaim targets are exhausted.
pub fn request_reclaim(device: DeviceId, bytes: u64) -> Result<bool> {
    let backend = lock(&active_scope_entry(device).accounting).backend.clone();
    match backend {
        Some(backend) => backend.reclaim(device, bytes),
        None => Ok(false),
    }
}

/// Held process-local exclusive window lock on one [`DeviceEntry`], cleared cleanly on
/// [`crate::PrimaryContext::reset_all`] without `Box::leak`.
///
/// Tracks lock rank 1 (`DeviceWindow`) in [`crate::driver_gate`] while held so any attempt to
/// nest a second device window or acquire a window while holding a higher-ranked gate fails
/// immediately instead of deadlocking.
pub struct DeviceWindow {
    entry: Arc<DeviceEntry>,
    _rank_guard: crate::driver_gate::DeviceWindowGuard,
}

impl Drop for DeviceWindow {
    fn drop(&mut self) {
        let mut held = lock(&self.entry.window.0);
        *held = false;
        self.entry.window.1.notify_one();
    }
}

/// Acquires the process-local exclusive device window lock on an explicit [`DeviceEntry`], keeping
/// cross-thread drops and releases bound to the exact device state that created the resource.
#[track_caller]
pub(crate) fn lock_device_window_entry(
    background: &Background,
    entry: Arc<DeviceEntry>,
) -> DeviceWindow {
    let (entry, rank_guard) = crate::driver_gate::enter_device_window(background, || {
        let mut held = lock(&entry.window.0);
        while *held {
            held = entry
                .window
                .1
                .wait(held)
                .unwrap_or_else(std::sync::PoisonError::into_inner);
        }
        *held = true;
        drop(held);
        entry
    });
    DeviceWindow {
        entry,
        _rank_guard: rank_guard,
    }
}

/// Acquires the process-local exclusive device window lock for `device` (without contacting the
/// Storage Server). Used around local `cuMemCreate` calls so they never race an active
/// [`MeasuredWindow`] on the same device.
#[track_caller]
pub fn lock_device_window(background: &Background, device: DeviceId) -> DeviceWindow {
    lock_device_window_entry(background, entry_for(device))
}

/// Exact physical bytes on `device` currently mapped by `PrivateRegion` segments and live
/// `PrivateReservation(NvmlPresence::Counted)` guards. Subtracted alongside
/// [`crate::created_bytes`] (which covers segments, slabs, device allocations, and graph pools)
/// when computing [`StorageTag::Process`] from NVML.
pub fn nvml_counted_bytes(device: DeviceId) -> u64 {
    entry_for(device).nvml_counted_bytes.load(Ordering::Acquire)
}

/// Exact cumulative private bytes currently booked in the active scope's budget on `device` (sum
/// of all live `PrivateRegion` segments and [`PrivateReservation`] guards in that scope).
pub fn reserved_bytes(device: DeviceId) -> u64 {
    lock(&active_scope_entry(device).accounting).committed_bytes
}

/// Last settled [`StorageTag::Process`] total tracked for `device`.
pub fn process_bytes(device: DeviceId) -> u64 {
    entry_for(device).process_bytes.load(Ordering::Acquire)
}

/// Updates the tracked [`StorageTag::Process`] total for `device` in pure-CPU unit tests.
#[cfg(test)]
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
#[derive(Debug)]
pub struct PrivateReservation {
    device: DeviceId,
    device_entry: Arc<DeviceEntry>,
    scope: Arc<ScopeEntry>,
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
                    self.device_entry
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

    /// Moves `bytes` of this reservation into a reservation of their own, on the same device and
    /// scope: the Storage Server's ledger and the scope's committed bytes are unchanged, and each
    /// part gives its own bytes back when it drops. `None` when this reservation holds fewer.
    /// Only a reservation none of whose pages are live yet is split, so the live bytes the parts
    /// state stay what the driver maps.
    fn split(&mut self, bytes: u64) -> Option<PrivateReservation> {
        if bytes > self.bytes || self.nvml_live_bytes.load(Ordering::Acquire) > 0 {
            return None;
        }
        self.bytes -= bytes;
        Some(PrivateReservation {
            device: self.device,
            device_entry: Arc::clone(&self.device_entry),
            scope: Arc::clone(&self.scope),
            bytes,
            nvml: self.nvml,
            nvml_live_bytes: AtomicU64::new(0),
            released: bytes == 0,
        })
    }
}

thread_local! {
    /// The booking the private segments the calling thread maps take their bytes from
    /// ([`draw_from`]); `None` outside one.
    static BOOKING: RefCell<Option<PrivateReservation>> = const { RefCell::new(None) };
}

/// The bytes the quota books for a private allocation of `bytes` on `device` that no mapped
/// segment holds: the granularity-aligned segment of its own [`allocate`] maps for it. A caller
/// that books this much for each allocation before it makes them ([`draw_from`]) books what
/// they can take at most; an allocation a mapped segment holds takes none of it.
///
/// # Errors
///
/// The driver's refusal to name the device's granularity, or a length past the address space.
pub fn segment_bytes(device: DeviceId, bytes: usize) -> Result<u64> {
    let granularity = local_granularity(device)?;
    let aligned = bytes
        .max(1)
        .checked_next_multiple_of(ALIGNMENT)
        .and_then(|aligned| {
            aligned
                .max(granularity)
                .checked_next_multiple_of(granularity)
        })
        .ok_or_else(|| Error::invalid("private segment size overflow"))?;
    Ok(aligned as u64)
}

/// Has every private segment the calling thread maps on `booked`'s device, while the returned
/// guard lives, take its bytes from `booked`, booked in the quota before, instead of raising the
/// quota when it is mapped. A caller that holds what others wait on (a worker held at a batch
/// boundary, which the device's reclaim waits for) allocates there without a raise the quota
/// could hold. A segment the booking no longer holds is refused ([`allocate`]); the bytes no
/// segment took are given back when the guard drops.
///
/// # Errors
///
/// A booking already drawn from on the calling thread.
pub fn draw_from(booked: PrivateReservation) -> Result<Booking> {
    BOOKING.with(|booking| {
        let mut booking = booking.borrow_mut();
        if booking.is_some() {
            return Err(Error::invalid(
                "the thread draws its private segments from one booking at a time",
            ));
        }
        *booking = Some(booked);
        Ok(Booking {
            _thread: std::marker::PhantomData,
        })
    })
}

/// The calling thread's drawing from a booking ([`draw_from`]); dropping it gives back what no
/// segment took. Bound to the thread that drew.
#[must_use = "the booking is drawn from while the guard lives"]
pub struct Booking {
    _thread: std::marker::PhantomData<*const ()>,
}

impl Drop for Booking {
    fn drop(&mut self) {
        drop(BOOKING.with(|booking| booking.borrow_mut().take()));
    }
}

/// The reservation of a private segment of `bytes` on `device` taken from the calling thread's
/// booking ([`draw_from`]); `None` when the thread draws from no booking of `device`.
///
/// # Errors
///
/// A booking of `device` that holds fewer than `bytes`.
fn booked_segment(device: DeviceId, bytes: u64) -> Result<Option<PrivateReservation>> {
    BOOKING.with(|booking| {
        let mut booking = booking.borrow_mut();
        let Some(booked) = booking.as_mut().filter(|booked| booked.device == device) else {
            return Ok(None);
        };
        let left = booked.bytes;
        booked.split(bytes).map(Some).ok_or_else(|| {
            Error::invalid(format!(
                "a private segment of {bytes} bytes on {device} past the {left} bytes left of the \
                 booking it draws from"
            ))
        })
    })
}

impl Drop for PrivateReservation {
    fn drop(&mut self) {
        if self.released || self.bytes == 0 {
            return;
        }
        self.released = true;
        let live = self.nvml_live_bytes.swap(0, Ordering::AcqRel);
        if live > 0 {
            saturating_sub_atomic(&self.device_entry.nvml_counted_bytes, live);
        }
        if crate::reclaim::discarding() {
            return;
        }
        // Never block on RPC inside `Drop`: decrement local committed bytes under the short leaf
        // lock, mint a unique sequence number, and enqueue the negative delta for the dedicated
        // `private-accounting` thread.
        let queued = {
            let mut state = lock(&self.scope.accounting);
            state.committed_bytes = state.committed_bytes.saturating_sub(self.bytes);
            state.backend.clone().map(|backend| {
                let seq = state.next_seq;
                state.next_seq += 1;
                (seq, backend)
            })
        };
        if let Some((seq, backend)) = queued
            && let Ok(neg) = i64::try_from(self.bytes).map(|v| -v)
        {
            RELEASE_DISPATCHER.enqueue(self.device, seq, neg, backend);
        }
    }
}

/// Pre-books `bytes` in the active scope's cumulative private budget on `device` **before**
/// `cuMemCreate` using a sequenced positive delta.
///
/// The caller must call [`PrivateReservation::mark_nvml_live`] (or [`PrivateReservation::add_nvml_live`])
/// once `cuMemCreate` succeeds and keep the returned guard alive until after `cuMemRelease` has
/// completed.
pub fn reserve(device: DeviceId, bytes: u64, nvml: NvmlPresence) -> Result<PrivateReservation> {
    let device_entry = entry_for(device);
    let scope = active_scope_entry(device);
    if bytes == 0 {
        return Ok(PrivateReservation {
            device,
            device_entry,
            scope,
            bytes: 0,
            nvml,
            nvml_live_bytes: AtomicU64::new(0),
            released: true,
        });
    }
    let delta = i64::try_from(bytes)
        .map_err(|_| Error::invalid("private device reservation exceeds i64::MAX"))?;

    loop {
        let (seq, token, backend) = {
            let mut state = lock(&scope.accounting);
            let _ = state
                .committed_bytes
                .checked_add(bytes)
                .ok_or_else(|| Error::invalid("private device budget overflow"))?;
            let Some(backend) = state.backend.clone() else {
                state.committed_bytes += bytes;
                return Ok(PrivateReservation {
                    device,
                    device_entry,
                    scope: Arc::clone(&scope),
                    bytes,
                    nvml,
                    nvml_live_bytes: AtomicU64::new(0),
                    released: false,
                });
            };
            let seq = state.next_seq;
            state.next_seq += 1;
            (seq, state.token, backend)
        };

        // Pre-book synchronously before `cuMemCreate`; if refused (e.g. `Error::Quota`), the
        // server rejected `seq` and local `committed_bytes` was never modified.
        backend.apply_delta(device, seq, delta)?;

        let mut state = lock(&scope.accounting);
        if state.token == token {
            state.committed_bytes = state
                .committed_bytes
                .checked_add(bytes)
                .ok_or_else(|| Error::invalid("private device budget overflow"))?;
            return Ok(PrivateReservation {
                device,
                device_entry,
                scope: Arc::clone(&scope),
                bytes,
                nvml,
                nvml_live_bytes: AtomicU64::new(0),
                released: false,
            });
        }
        // Registration changed while `apply_delta` was in flight: enqueue a compensating release
        // against the superseded backend and retry against the current registration.
        let comp_seq = state.next_seq;
        state.next_seq += 1;
        drop(state);
        RELEASE_DISPATCHER.enqueue(device, comp_seq, -delta, backend);
    }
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
    device_entry: Arc<DeviceEntry>,
    scope: Arc<ScopeEntry>,
    segment_id: usize,
    address: u64,
    offset: usize,
    aligned_bytes: usize,
}

impl Drop for PrivateAllocationInner {
    fn drop(&mut self) {
        // Unmap the traced block before returning its offset to the free list so no concurrent
        // allocation can reuse the address before teardown is recorded.
        let range = crate::trace::Range::Address(self.address);
        crate::trace::release(range);
        crate::trace::unmap(range);

        let empty_segment = {
            let mut region = lock(&self.scope.region);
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
                    if self.device_entry.active_windows.load(Ordering::Acquire) > 0 {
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
pub fn allocate(
    background: &Background,
    device: DeviceId,
    bytes: usize,
) -> Result<PrivateAllocation> {
    if bytes == 0 {
        return Err(Error::invalid(
            "a private allocation needs a positive length",
        ));
    }
    let aligned = bytes
        .checked_next_multiple_of(ALIGNMENT)
        .ok_or_else(|| Error::invalid("private allocation size overflow"))?;
    let device_entry = entry_for(device);
    let scope = active_scope_entry(device);

    // Fast path: carve from an existing mapped segment in the active scope with no RPC or CUDA calls.
    {
        let mut region = lock(&scope.region);
        for (seg_id, slot) in region.segments.iter_mut().enumerate() {
            if let Some(seg) = slot
                && let Some(offset) = seg.free_list.alloc(aligned)
            {
                let address = seg.base + offset as u64;
                drop(region);
                crate::trace::map_range(
                    crate::trace::Range::Address(address),
                    bytes as u64,
                    crate::regions::RegionAccess::ReadWrite,
                );
                return Ok(PrivateAllocation {
                    inner: Arc::new(PrivateAllocationInner {
                        device,
                        device_entry,
                        scope: Arc::clone(&scope),
                        segment_id: seg_id,
                        address,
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
        let cached = lock(&scope.region).granularity;
        match cached {
            Some(g) => g,
            None => {
                let g = local_granularity(device)?;
                lock(&scope.region).granularity = Some(g);
                g
            }
        }
    };
    let seg_bytes = aligned
        .max(granularity)
        .checked_next_multiple_of(granularity)
        .ok_or_else(|| Error::invalid("private segment size overflow"))?;

    // A thread that draws from a booking takes the segment's bytes from it: they were booked in
    // the quota before, and mapping the segment raises nothing.
    let reservation = match booked_segment(device, seg_bytes as u64)? {
        Some(booked) => booked,
        None => reserve(device, seg_bytes as u64, NvmlPresence::Counted)?,
    };
    let (base, range) = {
        let _window = lock_device_window(background, device);
        let context = PrimaryContext::retain(device)?;
        let _guard = context.enter()?;
        let mut range = VirtualRange::new(context);
        let prop = sys::CUmemAllocationProp::device(device.handle()?, sys::CU_MEM_HANDLE_TYPE_NONE);
        let handle = range.create(background, seg_bytes, &prop)?;
        // Physical pages now exist in the driver; count them against NVML immediately.
        reservation.mark_nvml_live();
        range.reserve_segment(background, seg_bytes, granularity)?;
        range.map(background, 0, seg_bytes, handle)?;
        range.grant(background, &[device], Protection::ReadWrite)?;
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
        let mut region = lock(&scope.region);
        if let Some(empty_idx) = region.segments.iter().position(Option::is_none) {
            region.segments[empty_idx] = Some(seg);
            empty_idx
        } else {
            let idx = region.segments.len();
            region.segments.push(Some(seg));
            idx
        }
    };

    let address = base + offset as u64;
    crate::trace::map_range(
        crate::trace::Range::Address(address),
        bytes as u64,
        crate::regions::RegionAccess::ReadWrite,
    );

    Ok(PrivateAllocation {
        inner: Arc::new(PrivateAllocationInner {
            device,
            device_entry,
            scope,
            segment_id: seg_id,
            address,
            offset,
            aligned_bytes: aligned,
        }),
        address,
        bytes,
    })
}

/// The driver-internal bytes of this whole process on `device` out of `nvml_process`, NVML's
/// usage of the process there: everything but its `cuMemCreate` physical allocations
/// (`created_bytes`) and the private VMM pages every scope maps (`nvml_counted_bytes`). It keeps
/// the driver bytes of isolated scopes, so an isolated scope's NVML deltas measure its own driver
/// allocations exactly.
fn raw_driver_bytes(device: DeviceId, nvml_process: u64) -> u64 {
    nvml_process
        .saturating_sub(crate::created_bytes(device))
        .saturating_sub(nvml_counted_bytes(device))
}

/// The driver-internal bytes live serving holds on `device` out of `nvml_process`, NVML's usage
/// of this process there: its CUDA context, loaded modules, instantiated graphs and communicator
/// state, which [`StorageTag::Process`] books.
///
/// The figure leaves out the `cuMemCreate` physical allocations (`created_bytes`), the private
/// VMM pages every scope maps (`nvml_counted_bytes`), and the driver bytes the active isolated
/// [`PrivateScope`]s settled: a colocated sanitizer books those under
/// [`StorageTag::Sanitizer`] itself, so counting them here too would book them twice, once inside
/// the deployment's quota.
pub fn serving_driver_bytes(device: DeviceId, nvml_process: u64) -> u64 {
    let isolated = entry_for(device)
        .isolated_driver_bytes
        .load(Ordering::Acquire);
    raw_driver_bytes(device, nvml_process).saturating_sub(isolated)
}

/// Samples NVML's usage of this process on `device` and passes it through `figure`; `Ok(None)`
/// when NVML is unavailable or the device is gone, and a figure of 0 when NVML attributes no
/// usage to the process.
fn sample_process(device: DeviceId, figure: fn(DeviceId, u64) -> u64) -> Result<Option<u64>> {
    let Some(nvml) = shared_nvml()? else {
        return Ok(None);
    };
    match nvml.process_storage(device) {
        Ok(total) => Ok(Some(figure(device, total))),
        Err(Error::ProcessNotFound { .. }) => Ok(Some(0)),
        Err(Error::Driver { code, .. }) if code == sys::CUDA_ERROR_NO_DEVICE as i32 => Ok(None),
        Err(err) => Err(err),
    }
}

/// Samples raw driver-attributed bytes on `device` across the whole process
/// ([`raw_driver_bytes`]), serving and isolated scopes together.
fn sample_raw_driver_bytes(device: DeviceId) -> Result<Option<u64>> {
    sample_process(device, raw_driver_bytes)
}

/// Samples serving driver-attributed bytes on `device` ([`serving_driver_bytes`]).
fn sample_driver_bytes(device: DeviceId) -> Result<Option<u64>> {
    sample_process(device, serving_driver_bytes)
}

/// Process-wide driver-memory conservation snapshot captured before an out-of-window collective
/// or reclaim operation so [`MeasuredWindow::settle_observed_since`] attributes only the net NVML
/// driver delta caused by that operation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DriverSnapshot {
    raw_driver: u64,
    serving_driver_delta: i64,
    total_isolated: u64,
}

/// Captures a [`DriverSnapshot`] on `device` before an out-of-window collective or reclaim
/// operation (`ncclCommInitRankConfig`, `ncclCommDestroy`, `ncclCommAbort`, or shadow graph
/// teardown). Returns `None` when NVML is unavailable (e.g. pure-CPU tests).
pub fn snapshot_driver(device: DeviceId) -> Option<DriverSnapshot> {
    let raw_driver = sample_raw_driver_bytes(device).ok().flatten()?;
    let entry = entry_for(device);
    Some(DriverSnapshot {
        raw_driver,
        serving_driver_delta: entry.serving_driver_delta.load(Ordering::Acquire),
        total_isolated: entry.isolated_driver_bytes.load(Ordering::Acquire),
    })
}

#[cfg(test)]
fn snapshot_driver_for_test(device: DeviceId, raw_driver: u64) -> DriverSnapshot {
    let entry = entry_for(device);
    DriverSnapshot {
        raw_driver,
        serving_driver_delta: entry.serving_driver_delta.load(Ordering::Acquire),
        total_isolated: entry.isolated_driver_bytes.load(Ordering::Acquire),
    }
}

/// The backend through which a [`MeasuredWindow`] of `scope` settles on the device of
/// `device_entry`.
///
/// An isolated scope measures its driver memory apart from the serving process and settles it
/// through its own backend ([`StorageTag::Sanitizer`]). The driver memory measured in every other
/// scope belongs to the serving process as a whole ([`StorageTag::Process`]), which no serving
/// scope owns, so those windows settle through the backend of the process default scope. A serving
/// scope's own backend ends with its epoch while the epoch's threads still run: they release the
/// epoch's driver memory and settle the figure of the process for the epochs that survive it, and a
/// window resolved from that scope would settle none of it at the Storage Server.
fn window_backend(
    scope: &ScopeEntry,
    device_entry: &DeviceEntry,
) -> Option<Arc<dyn StorageAccounting>> {
    let owner = if scope.isolated {
        scope
    } else {
        device_entry.default_scope.as_ref()
    };
    lock(&owner.accounting).backend.clone()
}

/// Exclusive per-GPU measurement window serializing driver-internal allocations inside this process
/// and across processes via [`StorageAccounting`].
///
/// Dropping without calling [`Self::settle`] or [`Self::settle_total`] still flushes deferred
/// releases, re-measures NVML, and invokes [`StorageAccounting::end_window`] so the Storage
/// Server's cross-process window is never leaked on early error returns. The window settles
/// through the backend [`window_backend`] names for the calling thread's active scope.
pub struct MeasuredWindow<'a> {
    /// The capability of the thread that measures, with which an unsettled window settles
    /// as it drops.
    background: &'a Background,
    device: DeviceId,
    scope: Arc<ScopeEntry>,
    tag: StorageTag,
    prior_bytes: u64,
    before_driver: Option<u64>,
    backend: Option<Arc<dyn StorageAccounting>>,
    settled: bool,
    // Keep the local device lock held for the full window lifetime.
    _local: DeviceWindow,
}

impl<'a> MeasuredWindow<'a> {
    /// Enters the exclusive measurement window for `device`, flushing deferred releases BEFORE
    /// entering the remote Storage Server window so queued `PrivateReservation::drop` charges
    /// cannot deadlock against `WindowBegin`.
    pub fn enter(
        background: &'a Background,
        device: DeviceId,
        tag: StorageTag,
        prior_bytes: u64,
    ) -> Result<Self> {
        let scope = active_scope_entry(device);
        let effective_tag = if scope.isolated {
            StorageTag::Sanitizer
        } else {
            tag
        };
        let effective_prior = if scope.isolated {
            scope.driver_bytes.load(Ordering::Acquire)
        } else {
            prior_bytes
        };
        let local = lock_device_window(background, device);
        let _ = crate::reclaim::flush(background);
        flush_releases(background);
        let backend = window_backend(&scope, &local.entry);
        if let Some(ref backend) = backend {
            backend.begin_window(device)?;
        }
        local.entry.active_windows.fetch_add(1, Ordering::AcqRel);

        let before = if scope.isolated {
            sample_raw_driver_bytes(device)
        } else {
            sample_driver_bytes(device)
        };

        match before {
            Ok(before_driver) => Ok(Self {
                background,
                device,
                scope,
                tag: effective_tag,
                prior_bytes: effective_prior,
                before_driver,
                backend,
                settled: false,
                _local: local,
            }),
            Err(err) => {
                local.entry.active_windows.fetch_sub(1, Ordering::AcqRel);
                if let Some(ref backend) = backend {
                    let _ = backend.end_window(device, effective_tag, effective_prior);
                }
                scope.drain_pending_unmaps();
                local.entry.drain_pending_unmaps();
                Err(err)
            }
        }
    }

    /// Pure-CPU test helper entering `MeasuredWindow` with an explicit `before_driver` sample so
    /// pure-CPU unit tests never invoke `cuDeviceGet` on hosts with visible GPUs.
    #[cfg(test)]
    fn enter_for_test(
        background: &'a Background,
        device: DeviceId,
        tag: StorageTag,
        prior_bytes: u64,
        before_driver: Option<u64>,
    ) -> Result<Self> {
        let scope = active_scope_entry(device);
        let effective_tag = if scope.isolated {
            StorageTag::Sanitizer
        } else {
            tag
        };
        let effective_prior = if scope.isolated {
            scope.driver_bytes.load(Ordering::Acquire)
        } else {
            prior_bytes
        };
        let local = lock_device_window(background, device);
        let _ = crate::reclaim::flush(background);
        flush_releases(background);
        let backend = window_backend(&scope, &local.entry);
        if let Some(ref backend) = backend {
            backend.begin_window(device)?;
        }
        local.entry.active_windows.fetch_add(1, Ordering::AcqRel);
        Ok(Self {
            background,
            device,
            scope,
            tag: effective_tag,
            prior_bytes: effective_prior,
            before_driver,
            backend,
            settled: false,
            _local: local,
        })
    }

    fn sample_for_scope(&self) -> Result<Option<u64>> {
        if self.scope.isolated {
            sample_raw_driver_bytes(self.device)
        } else {
            sample_driver_bytes(self.device)
        }
    }

    fn record_settled(&self, bytes: u64) {
        if self.scope.isolated {
            self.scope.set_isolated_driver_bytes(bytes);
        } else if self.tag == StorageTag::Process {
            self._local
                .entry
                .process_bytes
                .store(bytes, Ordering::Release);
        }
    }

    fn record_serving_delta(&self, delta: i64) {
        if !self.scope.isolated && delta != 0 {
            self._local
                .entry
                .serving_driver_delta
                .fetch_add(delta, Ordering::AcqRel);
        }
    }

    /// Flushes deferred releases, re-measures NVML, settles `prior_bytes + measured_delta` via
    /// [`StorageAccounting::end_window`], exits the window, and returns `(new_bytes, signed_delta)`.
    pub fn settle(mut self) -> Result<(u64, i64)> {
        let background = self.background;
        let _ = crate::reclaim::flush(background);
        flush_releases(background);
        let after_driver = self.sample_for_scope()?;
        let delta = match (self.before_driver, after_driver) {
            (Some(before), Some(after)) => {
                (after as i128 - before as i128).clamp(i64::MIN as i128, i64::MAX as i128) as i64
            }
            _ => 0,
        };
        self.record_serving_delta(delta);
        let new_bytes = self.prior_bytes.saturating_add_signed(delta);
        self.record_settled(new_bytes);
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
        let background = self.background;
        let _ = crate::reclaim::flush(background);
        flush_releases(background);
        self.record_settled(total_bytes);
        self.settled = true;
        let result = if let Some(ref backend) = self.backend {
            backend.end_window(self.device, self.tag, total_bytes)
        } else {
            Ok(())
        };
        self.finish_local();
        result
    }

    fn settle_observed_with(self, sampled: Option<u64>) -> Result<(u64, i64)> {
        if self.scope.isolated {
            // Inside an isolated `PrivateScope`, `entry.process_bytes` may lag behind unsettled
            // serving or new-epoch driver allocations (`raw_driver - entry.process_bytes`).
            // Always attribute strictly the in-window raw NVML delta measured under `DeviceWindow`,
            // never pre-existing unsettled process memory.
            let delta = match (self.before_driver, sampled) {
                (Some(before), Some(after)) => (after as i128 - before as i128)
                    .clamp(i64::MIN as i128, i64::MAX as i128)
                    as i64,
                _ => 0,
            };
            let new_bytes = self.prior_bytes.saturating_add_signed(delta);
            self.settle_total(new_bytes)?;
            return Ok((new_bytes, delta));
        }
        match sampled {
            Some(current) => {
                let delta = match self.before_driver {
                    Some(before) => (current as i128 - before as i128)
                        .clamp(i64::MIN as i128, i64::MAX as i128)
                        as i64,
                    None => 0,
                };
                self.record_serving_delta(delta);
                self.settle_total(current)?;
                Ok((current, delta))
            }
            None => self.settle(),
        }
    }

    fn settle_observed_since_with(
        self,
        before: Option<DriverSnapshot>,
        after_raw: Option<u64>,
    ) -> Result<(u64, i64)> {
        if self.scope.isolated {
            if let (Some(snap), Some(after)) = (before, after_raw) {
                let entry = &self._local.entry;
                let serving_now = entry.serving_driver_delta.load(Ordering::Acquire);
                let isolated_now = entry.isolated_driver_bytes.load(Ordering::Acquire);
                let net_delta = ((after as i128 - snap.raw_driver as i128)
                    - (serving_now as i128 - snap.serving_driver_delta as i128)
                    - (isolated_now as i128 - snap.total_isolated as i128))
                    .clamp(i64::MIN as i128, i64::MAX as i128)
                    as i64;
                let new_bytes = self.prior_bytes.saturating_add_signed(net_delta);
                self.settle_total(new_bytes)?;
                return Ok((new_bytes, net_delta));
            }
            return self.settle_observed_with(after_raw);
        }
        match after_raw {
            Some(after) => {
                let entry = &self._local.entry;
                let serving_now = entry.serving_driver_delta.load(Ordering::Acquire);
                let isolated_now = entry.isolated_driver_bytes.load(Ordering::Acquire);
                let current = after.saturating_sub(isolated_now);
                // Since `snap`, the raw driver bytes grew by what this operation allocated plus
                // what other serving windows already recorded into `serving_driver_delta` and what
                // isolated scopes settled: only the remainder is this operation's, so
                // `Δserving_driver_delta + Δisolated_driver_bytes == Δraw_driver` holds and a
                // concurrent isolated scope's own conservation never subtracts serving bytes twice.
                let delta = match before {
                    Some(snap) => ((after as i128 - snap.raw_driver as i128)
                        - (serving_now as i128 - snap.serving_driver_delta as i128)
                        - (isolated_now as i128 - snap.total_isolated as i128))
                        .clamp(i64::MIN as i128, i64::MAX as i128)
                        as i64,
                    None => match self.before_driver {
                        Some(window_before) => (current as i128 - window_before as i128)
                            .clamp(i64::MIN as i128, i64::MAX as i128)
                            as i64,
                        None => 0,
                    },
                };
                self.record_serving_delta(delta);
                self.settle_total(current)?;
                Ok((current, delta))
            }
            None => self.settle(),
        }
    }

    fn settle_current_with(self, sampled: Option<u64>) -> Result<u64> {
        if self.scope.isolated {
            let delta = match (self.before_driver, sampled) {
                (Some(before), Some(after)) => (after as i128 - before as i128)
                    .clamp(i64::MIN as i128, i64::MAX as i128)
                    as i64,
                _ => 0,
            };
            let new_bytes = self.prior_bytes.saturating_add_signed(delta);
            self.settle_total(new_bytes)?;
            return Ok(new_bytes);
        }
        let current = sampled.unwrap_or(0);
        if let (Some(before), Some(after)) = (self.before_driver, sampled) {
            let delta =
                (after as i128 - before as i128).clamp(i64::MIN as i128, i64::MAX as i128) as i64;
            self.record_serving_delta(delta);
        }
        self.settle_total(current)?;
        Ok(current)
    }

    /// Flushes deferred releases, samples current live driver-attributed bytes on `self.device`,
    /// settles into `self.tag`, and exits the window cleanly, returning `(settled_bytes, delta)`.
    ///
    /// For live serving (`!scope.isolated`), settles exact live serving driver bytes
    /// (`raw_driver - isolated_driver_bytes`) and records the in-window delta into
    /// `serving_driver_delta`. Inside an isolated [`PrivateScope`], settles strictly
    /// `prior_bytes + (after_raw - before_raw)` so pre-existing unsettled serving/new-epoch driver
    /// memory is never attributed to the isolated scope.
    pub fn settle_observed(self) -> Result<(u64, i64)> {
        let background = self.background;
        let _ = crate::reclaim::flush(background);
        flush_releases(background);
        let sampled = self.sample_for_scope()?;
        self.settle_observed_with(sampled)
    }

    /// Flushes deferred releases, samples current raw driver bytes on `self.device`, and settles
    /// the exact conservation delta since `before` (captured via [`snapshot_driver`] before an
    /// out-of-window collective or reclaim operation).
    ///
    /// Both inside an isolated [`PrivateScope`] and for live serving, the operation's own delta is
    /// `net_delta = (after_raw - before.raw_driver) - (serving_delta_now - before.serving_driver_delta) - (total_isolated_now - before.total_isolated)`
    /// so pre-existing unsettled serving memory, concurrent serving allocations/settles, sibling
    /// isolated scopes, and nested windows all cancel out cleanly with zero double-counting. Live
    /// serving records `net_delta` into `serving_driver_delta` and settles
    /// `raw_driver - isolated_driver_bytes`; an isolated scope settles `prior_bytes + net_delta`.
    pub fn settle_observed_since(self, before: Option<DriverSnapshot>) -> Result<(u64, i64)> {
        let background = self.background;
        let _ = crate::reclaim::flush(background);
        flush_releases(background);
        let after_raw = sample_raw_driver_bytes(self.device)?;
        self.settle_observed_since_with(before, after_raw)
    }

    /// Flushes deferred releases, samples current driver-attributed bytes on `self.device`,
    /// settles into `self.tag`, and exits the window cleanly.
    ///
    /// Propagates any NVML/driver query error directly instead of reporting `0` to the Storage
    /// Server; when NVML is absent on pure-CPU tests (`Ok(None)`), retains `self.prior_bytes`.
    pub fn settle_current(self) -> Result<u64> {
        let background = self.background;
        let _ = crate::reclaim::flush(background);
        flush_releases(background);
        let sampled = self.sample_for_scope()?;
        self.settle_current_with(sampled)
    }

    fn finish_local(&self) {
        let entry = &self._local.entry;
        let prev = entry.active_windows.fetch_sub(1, Ordering::AcqRel);
        if prev == 1 {
            self.scope.drain_pending_unmaps();
            entry.drain_pending_unmaps();
        }
    }
}

impl Drop for MeasuredWindow<'_> {
    fn drop(&mut self) {
        if self.settled {
            return;
        }
        self.settled = true;
        let _ = crate::reclaim::flush(self.background);
        flush_releases(self.background);
        let adjusted = match (self.before_driver, self.sample_for_scope()) {
            (Some(before), Ok(Some(after))) => {
                let delta = (after as i128 - before as i128)
                    .clamp(i64::MIN as i128, i64::MAX as i128) as i64;
                self.record_serving_delta(delta);
                self.prior_bytes.saturating_add_signed(delta)
            }
            _ => self.prior_bytes,
        };
        self.record_settled(adjusted);
        if let Some(ref backend) = self.backend {
            let _ = backend.end_window(self.device, self.tag, adjusted);
        }
        self.finish_local();
    }
}

/// Enters a brief [`StorageTag::Sanitizer`] [`MeasuredWindow`] on `device` and settles the exact
/// conservation delta since `before` via [`MeasuredWindow::settle_observed_since`].
pub fn settle_isolated_since(
    background: &Background,
    device: DeviceId,
    before: Option<DriverSnapshot>,
) -> Result<u64> {
    let window = MeasuredWindow::enter(background, device, StorageTag::Sanitizer, 0)?;
    let (settled, _) = window.settle_observed_since(before)?;
    Ok(settled)
}

/// Samples current driver-attributed bytes on `device` inside an exclusive [`MeasuredWindow`] and
/// settles `tag` (and `process_bytes(device)` when `tag == StorageTag::Process`) to that exact
/// baseline.
///
/// Called immediately after registering a device's accounting backend when a primary context may
/// already have been retained before registration (e.g., startup context preload), so subsequent
/// delta measurements (`Communicator::init_nccl`, module loads, graph instantiation) add onto the
/// true live driver baseline rather than zero.
pub fn settle_initial_driver_bytes(
    background: &Background,
    device: DeviceId,
    tag: StorageTag,
) -> Result<u64> {
    let scope = active_scope_entry(device);
    if scope.isolated {
        let window = MeasuredWindow::enter(background, device, StorageTag::Sanitizer, 0)?;
        let initial = scope.driver_bytes.load(Ordering::Acquire);
        window.settle_total(initial)?;
        return Ok(initial);
    }
    let window = MeasuredWindow::enter(background, device, tag, 0)?;
    let initial = sample_driver_bytes(device)?.unwrap_or(0);
    window.settle_total(initial)?;
    Ok(initial)
}

/// Runs `op` once inside `device`'s exclusive [`MeasuredWindow`] for [`StorageTag::Process`]
/// (or [`StorageTag::Sanitizer`] when inside an isolated [`PrivateScope`]), settling the exact
/// measured NVML delta into the active scope's driver total without reactive OOM retry loops.
/// Returns `(output, positive_measured_delta_bytes)`.
pub fn measure_process<T, F>(background: &Background, device: DeviceId, op: F) -> Result<(T, u64)>
where
    F: FnOnce() -> Result<T>,
{
    let scope = active_scope_entry(device);
    let (tag, prior) = if scope.isolated {
        (
            StorageTag::Sanitizer,
            scope.driver_bytes.load(Ordering::Acquire),
        )
    } else {
        (StorageTag::Process, process_bytes(device))
    };
    let window = MeasuredWindow::enter(background, device, tag, prior)?;
    let value = op()?;
    let (_settled, delta) = window.settle_observed()?;
    let added = u64::try_from(delta).unwrap_or(0);
    Ok((value, added))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::context::TestDeviceScope;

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
        booked: Mutex<u64>,
        applied_seqs: Mutex<std::collections::BTreeSet<u64>>,
        deltas: Mutex<Vec<(u64, i64)>>,
        events: Mutex<Vec<String>>,
        reclaim_responses: Mutex<Vec<bool>>,
    }

    impl MockAccounting {
        fn new(limit: u64, reclaim_responses: Vec<bool>) -> Self {
            Self {
                limit: AtomicU64::new(limit),
                booked: Mutex::new(0),
                applied_seqs: Mutex::new(std::collections::BTreeSet::new()),
                deltas: Mutex::new(Vec::new()),
                events: Mutex::new(Vec::new()),
                reclaim_responses: Mutex::new(reclaim_responses),
            }
        }

        fn booked(&self) -> u64 {
            *self.booked.lock().unwrap()
        }
    }

    impl StorageAccounting for MockAccounting {
        fn apply_delta(&self, _device: DeviceId, seq: u64, delta_bytes: i64) -> Result<()> {
            let mut applied = self.applied_seqs.lock().unwrap();
            if applied.contains(&seq) {
                return Ok(());
            }
            self.deltas.lock().unwrap().push((seq, delta_bytes));
            let mut booked = self.booked.lock().unwrap();
            let next = if delta_bytes >= 0 {
                booked.saturating_add(delta_bytes as u64)
            } else {
                booked.saturating_sub(delta_bytes.unsigned_abs())
            };
            if delta_bytes > 0 && next > self.limit.load(Ordering::Acquire) {
                return Err(Error::Quota("quota exceeded".to_owned()));
            }
            *booked = next;
            applied.insert(seq);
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

    /// A booking made before a thread holds what others wait on is the quota of every private
    /// segment the thread maps while it draws from it: the segments state nothing to the Storage
    /// Server, a segment past what is left of the booking is refused rather than raising the
    /// quota, and what no segment took is given back when the drawing ends. Each segment gives
    /// its own bytes back when it is released.
    #[test]
    fn segments_drawn_from_a_booking_raise_no_quota_and_give_back_what_they_did_not_take() {
        const MIB: u64 = 1 << 20;
        crate::background::run(crate::Admission::Immediate, |background| {
            let test_scope = TestDeviceScope::new();
            let _entered = test_scope.enter();
            let dev = DeviceId(0);
            let backend = Arc::new(MockAccounting::new(16 * MIB, Vec::new()));
            let _reg = register(dev, Arc::clone(&backend) as Arc<dyn StorageAccounting>).unwrap();
            let raises = || {
                flush_releases(background);
                backend
                    .deltas
                    .lock()
                    .unwrap()
                    .iter()
                    .filter(|(_, delta)| *delta > 0)
                    .count()
            };

            // Booked while nothing waits: one raise of 10 MiB.
            let booked = reserve(dev, 10 * MIB, NvmlPresence::Counted).unwrap();
            assert_eq!((raises(), backend.booked()), (1, 10 * MIB));

            let drawn = draw_from(booked).unwrap();
            let first = booked_segment(dev, 4 * MIB).unwrap().unwrap();
            let second = booked_segment(dev, 4 * MIB).unwrap().unwrap();
            assert_eq!((first.bytes(), second.bytes()), (4 * MIB, 4 * MIB));
            // Another device maps its segments as ever.
            assert!(booked_segment(DeviceId(1), 4 * MIB).unwrap().is_none());

            // 2 MiB are left: a segment of 4 MiB is refused and raises nothing.
            let refused = booked_segment(dev, 4 * MIB).unwrap_err();
            assert!(refused.to_string().contains("past the"), "{refused}");
            assert_eq!((raises(), backend.booked()), (1, 10 * MIB));
            assert_eq!(reserved_bytes(dev), 10 * MIB);

            // A thread draws from one booking at a time; the second is given back.
            let again = reserve(dev, MIB, NvmlPresence::Counted).unwrap();
            assert!(draw_from(again).is_err());
            flush_releases(background);
            assert_eq!(backend.booked(), 10 * MIB);

            // The 2 MiB no segment took are given back as the drawing ends; the segments keep theirs.
            drop(drawn);
            flush_releases(background);
            assert_eq!((backend.booked(), reserved_bytes(dev)), (8 * MIB, 8 * MIB));
            assert!(booked_segment(dev, 4 * MIB).unwrap().is_none());

            drop((first, second));
            flush_releases(background);
            assert_eq!((backend.booked(), reserved_bytes(dev)), (0, 0));
        })
    }

    #[test]
    fn private_reservation_prebooks_with_sequenced_deltas_and_releases_on_background_thread() {
        crate::background::run(crate::Admission::Immediate, |background| {
            let test_scope = TestDeviceScope::new();
            let _entered = test_scope.enter();
            let dev = DeviceId(0);
            let backend = Arc::new(MockAccounting::new(4096, Vec::new()));

            let _reg = register(dev, Arc::clone(&backend) as Arc<dyn StorageAccounting>).unwrap();
            assert!(is_registered(dev));
            assert_eq!(reserved_bytes(dev), 0);
            assert_eq!(nvml_counted_bytes(dev), 0);

            let r1 = reserve(dev, 2048, NvmlPresence::Counted).unwrap();
            assert_eq!(reserved_bytes(dev), 2048);
            assert_eq!(backend.booked(), 2048);
            assert_eq!(nvml_counted_bytes(dev), 0);
            r1.mark_nvml_live();
            assert_eq!(nvml_counted_bytes(dev), 2048);

            let r2 = reserve(dev, 1024, NvmlPresence::Excluded).unwrap();
            assert_eq!(reserved_bytes(dev), 3072);
            assert_eq!(backend.booked(), 3072);
            // Excluded does not add to `nvml_counted_bytes`.
            r2.mark_nvml_live();
            assert_eq!(nvml_counted_bytes(dev), 2048);

            // Exceeding limit fails BEFORE advancing `reserved_bytes` and returns typed Error::Quota.
            let err = reserve(dev, 2048, NvmlPresence::Counted).unwrap_err();
            assert!(err.is_quota());
            assert_eq!(reserved_bytes(dev), 3072);
            assert_eq!(backend.booked(), 3072);

            drop(r1);
            assert_eq!(reserved_bytes(dev), 1024);
            assert_eq!(nvml_counted_bytes(dev), 0);

            drop(r2);
            assert_eq!(reserved_bytes(dev), 0);
            flush_releases(background);
            assert_eq!(backend.booked(), 0);

            let deltas = backend.deltas.lock().unwrap().clone();
            assert_eq!(
                deltas.iter().map(|&(_, d)| d).collect::<Vec<_>>(),
                vec![2048, 1024, 2048, -2048, -1024]
            );
            // Sequence numbers must be strictly monotonic and unique.
            assert!(deltas.windows(2).all(|w| w[0].0 < w[1].0));

            // Replaying an already-applied seq is idempotent.
            let first_seq = deltas[0].0;
            backend.apply_delta(dev, first_seq, 2048).unwrap();
            assert_eq!(backend.booked(), 0);
        })
    }

    #[test]
    fn private_reservation_add_nvml_live_clamps_and_reverts_exact_partial_bytes_on_drop() {
        crate::background::run(crate::Admission::Immediate, |background| {
            let test_scope = TestDeviceScope::new();
            let _entered = test_scope.enter();
            let dev = DeviceId(0);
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
            flush_releases(background);
            assert_eq!(backend.booked(), 0);
        })
    }

    #[test]
    fn measure_process_settles_window_on_success_and_exits_cleanly_on_error() {
        crate::background::run(crate::Admission::Immediate, |background| {
            let test_scope = TestDeviceScope::new();
            let _entered = test_scope.enter();
            let dev = DeviceId(0);
            let backend = Arc::new(MockAccounting::new(u64::MAX, Vec::new()));
            let _reg = register(dev, Arc::clone(&backend) as Arc<dyn StorageAccounting>).unwrap();
            set_process_bytes(dev, 500);

            let err = measure_process::<u32, _>(background, dev, || {
                Err(Error::Driver {
                    call: "cuGraphInstantiateWithParams",
                    code: sys::CUDA_ERROR_OUT_OF_MEMORY as i32,
                    name: "CUDA_ERROR_OUT_OF_MEMORY",
                    message: "out of memory",
                })
            })
            .unwrap_err();
            assert!(err.is_out_of_memory());

            let (out, added) = measure_process(background, dev, || Ok(42_u32)).unwrap();
            assert_eq!(out, 42);
            assert_eq!(added, 0);
            assert_eq!(process_bytes(dev), 500);
            assert_eq!(
                *backend.events.lock().unwrap(),
                vec!["begin", "end:Process:500", "begin", "end:Process:500"]
            );
        })
    }

    /// Mock `StorageAccounting` that pauses a targeted delta (positive or negative) on a channel
    /// barrier and records the thread ID that delivered each delta.
    struct BlockingDeltaAccounting {
        server_bytes: Mutex<u64>,
        applied_seqs: Mutex<std::collections::BTreeSet<u64>>,
        history: Mutex<Vec<(u64, i64, std::thread::ThreadId)>>,
        block_delta: i64,
        block_outcome: Mutex<Option<Result<()>>>,
        entered_tx: Mutex<Option<std::sync::mpsc::SyncSender<()>>>,
        unblock_rx: Mutex<Option<std::sync::mpsc::Receiver<()>>>,
    }

    impl BlockingDeltaAccounting {
        fn new(
            block_delta: i64,
            block_outcome: Result<()>,
        ) -> (
            Arc<Self>,
            std::sync::mpsc::Receiver<()>,
            std::sync::mpsc::SyncSender<()>,
        ) {
            let (entered_tx, entered_rx) = std::sync::mpsc::sync_channel(1);
            let (unblock_tx, unblock_rx) = std::sync::mpsc::sync_channel(1);
            let mock = Arc::new(Self {
                server_bytes: Mutex::new(0),
                applied_seqs: Mutex::new(std::collections::BTreeSet::new()),
                history: Mutex::new(Vec::new()),
                block_delta,
                block_outcome: Mutex::new(Some(block_outcome)),
                entered_tx: Mutex::new(Some(entered_tx)),
                unblock_rx: Mutex::new(Some(unblock_rx)),
            });
            (mock, entered_rx, unblock_tx)
        }

        fn server_bytes(&self) -> u64 {
            *self.server_bytes.lock().unwrap()
        }
    }

    impl StorageAccounting for BlockingDeltaAccounting {
        fn apply_delta(&self, _device: DeviceId, seq: u64, delta_bytes: i64) -> Result<()> {
            if self.applied_seqs.lock().unwrap().contains(&seq) {
                return Ok(());
            }
            if delta_bytes == self.block_delta
                && let Some(entered_tx) = self.entered_tx.lock().unwrap().take()
            {
                let _ = entered_tx.send(());
                let unblock_rx = self.unblock_rx.lock().unwrap().take().unwrap();
                unblock_rx.recv().unwrap();
                let outcome = self.block_outcome.lock().unwrap().take().unwrap();
                self.history
                    .lock()
                    .unwrap()
                    .push((seq, delta_bytes, std::thread::current().id()));
                if outcome.is_ok() {
                    let mut server = self.server_bytes.lock().unwrap();
                    if delta_bytes >= 0 {
                        *server = server.saturating_add(delta_bytes as u64);
                    } else {
                        *server = server.saturating_sub(delta_bytes.unsigned_abs());
                    }
                    self.applied_seqs.lock().unwrap().insert(seq);
                }
                return outcome;
            }

            let mut server = self.server_bytes.lock().unwrap();
            if delta_bytes >= 0 {
                *server = server.saturating_add(delta_bytes as u64);
            } else {
                *server = server.saturating_sub(delta_bytes.unsigned_abs());
            }
            self.applied_seqs.lock().unwrap().insert(seq);
            self.history
                .lock()
                .unwrap()
                .push((seq, delta_bytes, std::thread::current().id()));
            Ok(())
        }

        fn begin_window(&self, _device: DeviceId) -> Result<()> {
            Ok(())
        }

        fn end_window(&self, _device: DeviceId, _tag: StorageTag, _bytes: u64) -> Result<()> {
            Ok(())
        }

        fn reclaim(&self, _device: DeviceId, _bytes: u64) -> Result<bool> {
            Ok(false)
        }
    }

    #[test]
    fn drop_never_blocks_when_release_rpc_is_stalled_and_delivers_on_worker_thread() {
        crate::background::run(crate::Admission::Immediate, |background| {
            let test_scope = TestDeviceScope::new();
            let _entered = test_scope.enter();
            let dev = DeviceId(0);
            let (backend, entered_rx, unblock_tx) = BlockingDeltaAccounting::new(-1024, Ok(()));
            let _reg = register(dev, Arc::clone(&backend) as Arc<dyn StorageAccounting>).unwrap();

            let r1 = reserve(dev, 1024, NvmlPresence::Counted).unwrap();
            let dropper_tid = std::thread::current().id();

            // Dropping `r1` MUST return immediately even though the backend blocks on `-1024`.
            drop(r1);
            assert_eq!(reserved_bytes(dev), 0);

            // Background worker thread has now entered the blocked `-1024` RPC.
            entered_rx.recv().unwrap();
            unblock_tx.send(()).unwrap();
            flush_releases(background);

            assert_eq!(backend.server_bytes(), 0);
            let history = backend.history.lock().unwrap();
            let release_entry = history.iter().find(|&&(_, d, _)| d == -1024).unwrap();
            assert_ne!(
                release_entry.2, dropper_tid,
                "negative delta must be sent on the dedicated private-accounting thread, not inside Drop"
            );
        })
    }

    #[test]
    fn concurrent_drop_during_blocked_reserve_settles_exact_on_success_and_quota_refusal() {
        crate::background::run(crate::Admission::Immediate, |background| {
            let test_scope = TestDeviceScope::new();
            let _entered = test_scope.enter();

            // Case 1: concurrent drop while raising reserve succeeds -> net total stays exact.
            let dev_ok = DeviceId(0);
            let (backend_ok, entered_rx, unblock_tx) = BlockingDeltaAccounting::new(4096, Ok(()));
            let _reg_ok = register(
                dev_ok,
                Arc::clone(&backend_ok) as Arc<dyn StorageAccounting>,
            )
            .unwrap();

            let r1 = reserve(dev_ok, 1024, NvmlPresence::Counted).unwrap();
            let r2 = reserve(dev_ok, 1024, NvmlPresence::Counted).unwrap();
            let ok_scope = test_scope.clone();
            let reserver = std::thread::spawn(move || {
                let _entered = ok_scope.enter();
                reserve(dev_ok, 4096, NvmlPresence::Counted)
            });
            entered_rx.recv().unwrap();

            drop(r1);
            assert_eq!(reserved_bytes(dev_ok), 1024);
            flush_releases(background);
            assert_eq!(backend_ok.server_bytes(), 1024);

            unblock_tx.send(()).unwrap();
            let r3 = reserver.join().unwrap().unwrap();
            assert_eq!(reserved_bytes(dev_ok), 5120);
            assert_eq!(backend_ok.server_bytes(), 5120);

            drop(r2);
            drop(r3);
            flush_releases(background);
            assert_eq!(reserved_bytes(dev_ok), 0);
            assert_eq!(backend_ok.server_bytes(), 0);

            // Case 2: concurrent drop while raising reserve hits Error::Quota -> surviving bytes exact.
            let dev_err = DeviceId(1);
            let (backend_err, entered_rx, unblock_tx) = BlockingDeltaAccounting::new(
                4096,
                Err(Error::Quota("device budget full".to_owned())),
            );
            let _reg_err = register(
                dev_err,
                Arc::clone(&backend_err) as Arc<dyn StorageAccounting>,
            )
            .unwrap();

            let a1 = reserve(dev_err, 1024, NvmlPresence::Counted).unwrap();
            let a2 = reserve(dev_err, 1024, NvmlPresence::Counted).unwrap();
            let err_scope = test_scope.clone();
            let reserver = std::thread::spawn(move || {
                let _entered = err_scope.enter();
                reserve(dev_err, 4096, NvmlPresence::Counted)
            });
            entered_rx.recv().unwrap();

            drop(a1);
            flush_releases(background);
            assert_eq!(reserved_bytes(dev_err), 1024);
            assert_eq!(backend_err.server_bytes(), 1024);

            unblock_tx.send(()).unwrap();
            let err = reserver.join().unwrap().unwrap_err();
            assert!(err.is_quota());
            assert_eq!(reserved_bytes(dev_err), 1024);
            assert_eq!(backend_err.server_bytes(), 1024);

            drop(a2);
            flush_releases(background);
            assert_eq!(reserved_bytes(dev_err), 0);
            assert_eq!(backend_err.server_bytes(), 0);
        })
    }

    /// A helper thread started through `spawn_in_scope` books its private storage in the scope of
    /// the thread that started it, and its release lowers that scope, never the default scope.
    #[test]
    fn helper_thread_books_private_storage_in_its_caller_scope() {
        crate::background::run(crate::Admission::Immediate, |background| {
            let test_scope = TestDeviceScope::new();
            let _test_entered = test_scope.enter();
            let dev = DeviceId(0);
            let sanitizer = PrivateScope::new();
            let sanitizer_backend = Arc::new(MockAccounting::new(100_000, vec![]));

            let reservation = {
                let _entered = sanitizer.enter();
                let _registered = register(
                    dev,
                    Arc::clone(&sanitizer_backend) as Arc<dyn StorageAccounting>,
                )
                .unwrap();
                std::thread::scope(|threads| {
                    spawn_in_scope(background, threads, |_| {
                        reserve(dev, 2_048, NvmlPresence::Counted)
                    })
                    .join()
                    .unwrap()
                })
                .unwrap()
            };

            assert_eq!(sanitizer.reserved_bytes(dev), 2_048);
            assert_eq!(reserved_bytes(dev), 0);

            drop(reservation);
            flush_releases(background);
            assert_eq!(sanitizer.reserved_bytes(dev), 0);
            assert_eq!(reserved_bytes(dev), 0);
        })
    }

    /// Live serving's process figure leaves out what a colocated sanitizer's isolated scope settled
    /// as its own driver memory, which that scope books under `StorageTag::Sanitizer`, so the
    /// bytes are booked once and never inside the deployment's quota; they come back to serving's
    /// figure only as the scope gives them up.
    #[test]
    fn serving_driver_bytes_leave_out_an_isolated_scope_driver_memory() {
        crate::background::run(crate::Admission::Immediate, |background| {
            let test_scope = TestDeviceScope::new();
            let _test_entered = test_scope.enter();
            let dev = DeviceId(0);
            crate::context::device_state(dev).add_created_bytes(10_000);
            let pages = reserve(dev, 2_000, NvmlPresence::Counted).unwrap();
            pages.mark_nvml_live();

            // NVML states 50 000 bytes for the process: 10 000 created, 2 000 private pages, and
            // 38 000 of driver memory, all of it serving's while no isolated scope settled any.
            assert_eq!(serving_driver_bytes(dev, 50_000), 38_000);

            let sanitizer = PrivateScope::new();
            let sanitizer_backend = Arc::new(MockAccounting::new(100_000, vec![]));
            {
                let _entered = sanitizer.enter();
                let _registered = register(
                    dev,
                    Arc::clone(&sanitizer_backend) as Arc<dyn StorageAccounting>,
                )
                .unwrap();
                let window =
                    MeasuredWindow::enter_for_test(background, dev, StorageTag::Process, 0, None)
                        .unwrap();
                window.settle_total(15_000).unwrap();
            }

            // The sanitizer's communicator and modules grew NVML's figure by 15 000 bytes.
            assert_eq!(sanitizer.driver_bytes(dev), 15_000);
            assert_eq!(serving_driver_bytes(dev, 65_000), 38_000);

            sanitizer.reset_driver_bytes(dev);
            assert_eq!(serving_driver_bytes(dev, 50_000), 38_000);
            assert_eq!(serving_driver_bytes(dev, 65_000), 53_000);
            drop(pages);
        })
    }

    #[test]
    fn isolated_private_scope_separates_budget_and_routes_cross_thread_drops() {
        crate::background::run(crate::Admission::Immediate, |background| {
            let test_scope = TestDeviceScope::new();
            let _test_entered = test_scope.enter();
            let dev = DeviceId(0);
            let serving_backend = Arc::new(MockAccounting::new(100_000, vec![]));
            let sanitizer_backend = Arc::new(MockAccounting::new(8_192, vec![]));
            let _serving_reg = register(
                dev,
                Arc::clone(&serving_backend) as Arc<dyn StorageAccounting>,
            )
            .unwrap();

            let serving_res = reserve(dev, 4_096, NvmlPresence::Counted).unwrap();
            serving_res.mark_nvml_live();
            assert_eq!(reserved_bytes(dev), 4_096);
            assert_eq!(nvml_counted_bytes(dev), 4_096);

            let scope = PrivateScope::new();
            let sanitizer_res = {
                let _entered = scope.enter();
                assert!(!is_registered(dev));
                let _san_reg = register(
                    dev,
                    Arc::clone(&sanitizer_backend) as Arc<dyn StorageAccounting>,
                )
                .unwrap();
                assert!(is_registered(dev));

                let res = reserve(dev, 6_144, NvmlPresence::Counted).unwrap();
                res.mark_nvml_live();
                assert_eq!(reserved_bytes(dev), 6_144);
                assert_eq!(scope.reserved_bytes(dev), 6_144);
                // Physical NVML counter includes both serving and sanitizer VMM allocations.
                assert_eq!(nvml_counted_bytes(dev), 10_240);

                // Exceeding sanitizer's 8 KiB limit fails fast without touching serving's 100 KiB budget.
                let over = reserve(dev, 4_096, NvmlPresence::Counted);
                assert!(over.is_err());

                // Settling driver bytes inside the isolated scope updates the scope and device
                // `isolated_driver_bytes` without touching serving's `process_bytes`.
                let window =
                    MeasuredWindow::enter_for_test(background, dev, StorageTag::Process, 0, None)
                        .unwrap();
                window.settle_total(2_048).unwrap();
                assert_eq!(scope.driver_bytes(dev), 2_048);
                assert_eq!(scope.total_bytes(dev), 8_192);
                assert_eq!(
                    entry_for(dev).isolated_driver_bytes.load(Ordering::Acquire),
                    2_048
                );
                assert_eq!(process_bytes(dev), 0);

                drop(_san_reg);
                res
            };

            // Serving scope saw zero deltas from the sanitizer scope; sanitizer scope saw the
            // accepted +6 KiB reservation and the rejected +4 KiB attempt, leaving 6 KiB booked.
            assert_eq!(reserved_bytes(dev), 4_096);
            assert_eq!(scope.reserved_bytes(dev), 6_144);
            assert_eq!(
                serving_backend
                    .deltas
                    .lock()
                    .unwrap()
                    .iter()
                    .map(|&(_, delta)| delta)
                    .collect::<Vec<_>>(),
                vec![4_096]
            );
            assert_eq!(
                sanitizer_backend
                    .deltas
                    .lock()
                    .unwrap()
                    .iter()
                    .map(|&(_, delta)| delta)
                    .collect::<Vec<_>>(),
                vec![6_144, 4_096]
            );

            // Dropping the sanitizer reservation on a different thread (simulating `cuda-reclaim`
            // outside the scope) lowers the sanitizer scope's budget and `nvml_counted_bytes`,
            // never touching serving's 4096 bytes.
            std::thread::spawn(move || drop(sanitizer_res))
                .join()
                .unwrap();
            assert_eq!(scope.reserved_bytes(dev), 0);
            assert_eq!(reserved_bytes(dev), 4_096);
            assert_eq!(nvml_counted_bytes(dev), 4_096);

            // Dropping the isolated scope clears any leftover `isolated_driver_bytes`.
            drop(scope);
            assert_eq!(
                entry_for(dev).isolated_driver_bytes.load(Ordering::Acquire),
                0
            );

            drop(serving_res);
            assert_eq!(reserved_bytes(dev), 0);
            assert_eq!(nvml_counted_bytes(dev), 0);
        })
    }

    #[test]
    fn isolated_scope_conservation_delta_ignores_unsettled_serving_driver_memory() {
        crate::background::run(crate::Admission::Immediate, |background| {
            const MIB: u64 = 1024 * 1024;
            let test_scope = TestDeviceScope::new();
            let _test_entered = test_scope.enter();
            let dev = DeviceId(0);
            let serving_backend = Arc::new(MockAccounting::new(u64::MAX, vec![]));
            let sanitizer_a_backend = Arc::new(MockAccounting::new(u64::MAX, vec![]));
            let sanitizer_b_backend = Arc::new(MockAccounting::new(u64::MAX, vec![]));

            let _serving_reg = register(
                dev,
                Arc::clone(&serving_backend) as Arc<dyn StorageAccounting>,
            )
            .unwrap();
            // Live serving settled 948 MiB (`entry.process_bytes`), while a co-resident new epoch
            // accumulated 3,024 MiB of unsettled driver memory (`raw_driver = 3,972 MiB`, reproducing
            // the `pd` overlapped EarlySanitizer failure).
            set_process_bytes(dev, 948 * MIB);
            let mut raw_driver = 3_972 * MIB;

            let scope_a = PrivateScope::new();
            let scope_b = PrivateScope::new();

            // 1. In-window module load (+8 MiB) in isolated `scope_a` via `settle_observed_with`
            //    and empty `settle_current_with`: MUST attribute ONLY +8 MiB (0 bytes of serving's
            //    3,024 MiB unsettled memory!).
            {
                let _entered = scope_a.enter();
                let _reg_a = register(
                    dev,
                    Arc::clone(&sanitizer_a_backend) as Arc<dyn StorageAccounting>,
                )
                .unwrap();

                let window = MeasuredWindow::enter_for_test(
                    background,
                    dev,
                    StorageTag::Sanitizer,
                    0,
                    Some(raw_driver),
                )
                .unwrap();
                raw_driver += 8 * MIB;
                let (settled, delta) = window.settle_observed_with(Some(raw_driver)).unwrap();
                assert_eq!(settled, 8 * MIB);
                assert_eq!(delta, (8 * MIB) as i64);
                assert_eq!(scope_a.driver_bytes(dev), 8 * MIB);
                assert_eq!(
                    entry_for(dev).isolated_driver_bytes.load(Ordering::Acquire),
                    8 * MIB
                );
                assert_eq!(process_bytes(dev), 948 * MIB);

                // Empty `settle_current_with` syncs `scope_a` without pulling in unsettled bytes.
                let window = MeasuredWindow::enter_for_test(
                    background,
                    dev,
                    StorageTag::Sanitizer,
                    0,
                    Some(raw_driver),
                )
                .unwrap();
                let current = window.settle_current_with(Some(raw_driver)).unwrap();
                assert_eq!(current, 8 * MIB);
                assert_eq!(scope_a.driver_bytes(dev), 8 * MIB);
            }

            // 2. Out-of-window collective (`ncclCommInitRankConfig`, +1,450 MiB) in `scope_a`,
            //    overlapping concurrently with:
            //    (a) live serving sweeping its 3,024 MiB unsettled memory via `settle_warm` (no raw
            //        growth, MUST NOT double-subtract from `scope_a`);
            //    (b) live serving instantiating graphs (+200 MiB inside a serving `MeasuredWindow`,
            //        MUST subtract cleanly via `serving_driver_delta`);
            //    (c) sibling isolated `scope_b` allocating +300 MiB (MUST subtract via `total_isolated`);
            //    (d) an inner nested `MeasuredWindow` inside `scope_a` allocating +80 MiB (MUST NOT
            //        double-count!).
            let snap_a = snapshot_driver_for_test(dev, raw_driver);

            // (a) Serving sweeps unsettled memory (`before == after == 3,972 MiB`): `process_bytes`
            //     jumps to 3,972 MiB while `serving_driver_delta` stays 0.
            {
                let before_serving =
                    raw_driver - entry_for(dev).isolated_driver_bytes.load(Ordering::Acquire);
                let window = MeasuredWindow::enter_for_test(
                    background,
                    dev,
                    StorageTag::Process,
                    process_bytes(dev),
                    Some(before_serving),
                )
                .unwrap();
                let (settled, delta) = window.settle_observed_with(Some(before_serving)).unwrap();
                assert_eq!(settled, before_serving);
                assert_eq!(delta, 0);
            }

            // (b) Serving instantiates graphs (+200 MiB inside a serving window).
            {
                let before_serving =
                    raw_driver - entry_for(dev).isolated_driver_bytes.load(Ordering::Acquire);
                let window = MeasuredWindow::enter_for_test(
                    background,
                    dev,
                    StorageTag::Process,
                    process_bytes(dev),
                    Some(before_serving),
                )
                .unwrap();
                raw_driver += 200 * MIB;
                let after_serving =
                    raw_driver - entry_for(dev).isolated_driver_bytes.load(Ordering::Acquire);
                let (_, delta) = window.settle_observed_with(Some(after_serving)).unwrap();
                assert_eq!(delta, (200 * MIB) as i64);
            }

            // (c) Sibling `scope_b` allocates +300 MiB in-window.
            {
                let _entered = scope_b.enter();
                let _reg_b = register(
                    dev,
                    Arc::clone(&sanitizer_b_backend) as Arc<dyn StorageAccounting>,
                )
                .unwrap();
                let window = MeasuredWindow::enter_for_test(
                    background,
                    dev,
                    StorageTag::Sanitizer,
                    0,
                    Some(raw_driver),
                )
                .unwrap();
                raw_driver += 300 * MIB;
                let (settled, delta) = window.settle_observed_with(Some(raw_driver)).unwrap();
                assert_eq!(settled, 300 * MIB);
                assert_eq!(delta, (300 * MIB) as i64);
            }

            // (d) Inner nested window inside `scope_a` adds +80 MiB, plus out-of-window NCCL +1,450 MiB.
            {
                let _entered = scope_a.enter();
                let _reg_a = register(
                    dev,
                    Arc::clone(&sanitizer_a_backend) as Arc<dyn StorageAccounting>,
                )
                .unwrap();

                let nested = MeasuredWindow::enter_for_test(
                    background,
                    dev,
                    StorageTag::Sanitizer,
                    0,
                    Some(raw_driver),
                )
                .unwrap();
                raw_driver += 80 * MIB;
                let (nested_settled, _) = nested.settle_observed_with(Some(raw_driver)).unwrap();
                assert_eq!(nested_settled, 88 * MIB);

                raw_driver += 1_450 * MIB;
                let window = MeasuredWindow::enter_for_test(
                    background,
                    dev,
                    StorageTag::Process,
                    0,
                    Some(raw_driver),
                )
                .unwrap();
                let (settled, net_delta) = window
                    .settle_observed_since_with(Some(snap_a), Some(raw_driver))
                    .unwrap();
                assert_eq!(net_delta, (1_450 * MIB) as i64);
                assert_eq!(settled, (8 + 80 + 1_450) * MIB);
                assert_eq!(scope_a.driver_bytes(dev), 1_538 * MIB);
                assert_eq!(
                    entry_for(dev).isolated_driver_bytes.load(Ordering::Acquire),
                    (1_538 + 300) * MIB
                );

                // 3. Out-of-window `ncclCommDestroy` (-1,450 MiB) while sibling `scope_b` drops
                //    (-300 MiB) concurrently: `scope_a` returns cleanly to 88 MiB!
                let snap_destroy = snapshot_driver_for_test(dev, raw_driver);
                raw_driver -= 300 * MIB;
                drop(scope_b);
                raw_driver -= 1_450 * MIB;
                let window = MeasuredWindow::enter_for_test(
                    background,
                    dev,
                    StorageTag::Process,
                    0,
                    Some(raw_driver),
                )
                .unwrap();
                let (settled, destroy_delta) = window
                    .settle_observed_since_with(Some(snap_destroy), Some(raw_driver))
                    .unwrap();
                assert_eq!(destroy_delta, -((1_450 * MIB) as i64));
                assert_eq!(settled, 88 * MIB);
                assert_eq!(scope_a.driver_bytes(dev), 88 * MIB);
                assert_eq!(
                    entry_for(dev).isolated_driver_bytes.load(Ordering::Acquire),
                    88 * MIB
                );
            }

            drop(scope_a);
            assert_eq!(
                entry_for(dev).isolated_driver_bytes.load(Ordering::Acquire),
                0
            );
        })
    }

    /// A live serving out-of-window operation settled since a snapshot that a concurrent serving
    /// `MeasuredWindow` grew past attributes only its own bytes, so
    /// `Δserving_driver_delta + Δisolated_driver_bytes == Δraw_driver` holds and an isolated
    /// scope settling since an earlier snapshot keeps exactly its own bytes.
    #[test]
    fn serving_settle_since_subtracts_concurrent_serving_windows_and_conserves_driver_bytes() {
        crate::background::run(crate::Admission::Immediate, |background| {
            const MIB: u64 = 1024 * 1024;
            let test_scope = TestDeviceScope::new();
            let _test_entered = test_scope.enter();
            let dev = DeviceId(0);
            let serving_backend = Arc::new(MockAccounting::new(u64::MAX, vec![]));
            let sanitizer_backend = Arc::new(MockAccounting::new(u64::MAX, vec![]));
            let _serving_reg = register(
                dev,
                Arc::clone(&serving_backend) as Arc<dyn StorageAccounting>,
            )
            .unwrap();
            set_process_bytes(dev, 1_000 * MIB);
            let mut raw_driver = 1_000 * MIB;

            // An isolated sanitizer scope holds 80 MiB settled in its own window.
            let scope = PrivateScope::new();
            {
                let _entered = scope.enter();
                let _reg = register(
                    dev,
                    Arc::clone(&sanitizer_backend) as Arc<dyn StorageAccounting>,
                )
                .unwrap();
                let window = MeasuredWindow::enter_for_test(
                    background,
                    dev,
                    StorageTag::Sanitizer,
                    0,
                    Some(raw_driver),
                )
                .unwrap();
                raw_driver += 80 * MIB;
                let (settled, _) = window.settle_observed_with(Some(raw_driver)).unwrap();
                assert_eq!(settled, 80 * MIB);
            }

            // Both an out-of-window serving operation (`Communicator::init_nccl` of a new epoch) and
            // an out-of-window sanitizer operation snapshot the device before anything below.
            let serving_snap = snapshot_driver_for_test(dev, raw_driver);
            let sanitizer_snap = snapshot_driver_for_test(dev, raw_driver);
            let serving_before = entry_for(dev).serving_driver_delta.load(Ordering::Acquire);
            let isolated_before = entry_for(dev).isolated_driver_bytes.load(Ordering::Acquire);
            let raw_before = raw_driver;

            // A concurrent serving window (a cold bucket's graph capture) grows by 100 MiB.
            {
                let before =
                    raw_driver - entry_for(dev).isolated_driver_bytes.load(Ordering::Acquire);
                let window = MeasuredWindow::enter_for_test(
                    background,
                    dev,
                    StorageTag::Process,
                    process_bytes(dev),
                    Some(before),
                )
                .unwrap();
                raw_driver += 100 * MIB;
                let after =
                    raw_driver - entry_for(dev).isolated_driver_bytes.load(Ordering::Acquire);
                let (_, delta) = window.settle_observed_with(Some(after)).unwrap();
                assert_eq!(delta, (100 * MIB) as i64);
            }

            // The out-of-window serving operation allocates 200 MiB and settles since its snapshot:
            // only its own 200 MiB is its delta, not the window's 100 MiB again.
            raw_driver += 200 * MIB;
            {
                let window = MeasuredWindow::enter_for_test(
                    background,
                    dev,
                    StorageTag::Process,
                    0,
                    Some(raw_driver),
                )
                .unwrap();
                let (settled, delta) = window
                    .settle_observed_since_with(Some(serving_snap), Some(raw_driver))
                    .unwrap();
                assert_eq!(delta, (200 * MIB) as i64);
                assert_eq!(settled, raw_driver - 80 * MIB);
            }
            let serving_grown =
                entry_for(dev).serving_driver_delta.load(Ordering::Acquire) - serving_before;
            let isolated_grown =
                entry_for(dev).isolated_driver_bytes.load(Ordering::Acquire) - isolated_before;
            assert_eq!(serving_grown, (300 * MIB) as i64);
            assert_eq!(
                serving_grown + isolated_grown as i64,
                (raw_driver - raw_before) as i64,
                "serving and isolated growth must account for every raw driver byte exactly once"
            );

            // The sanitizer's out-of-window operation allocated nothing of its own: it settles since
            // its snapshot to exactly its 80 MiB, not 80 - 100 MiB saturated to zero.
            {
                let _entered = scope.enter();
                let _reg = register(
                    dev,
                    Arc::clone(&sanitizer_backend) as Arc<dyn StorageAccounting>,
                )
                .unwrap();
                let window = MeasuredWindow::enter_for_test(
                    background,
                    dev,
                    StorageTag::Process,
                    0,
                    Some(raw_driver),
                )
                .unwrap();
                let (settled, net_delta) = window
                    .settle_observed_since_with(Some(sanitizer_snap), Some(raw_driver))
                    .unwrap();
                assert_eq!(net_delta, 0);
                assert_eq!(settled, 80 * MIB);
                assert_eq!(scope.driver_bytes(dev), 80 * MIB);
            }
        })
    }
}
