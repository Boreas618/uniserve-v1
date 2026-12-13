//! Streams, capture status and host functions.

use std::cell::RefCell;
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, Weak};

use crate::Background;
use crate::driver::{ContextScope, Handle, driver, in_context};
use crate::sys::cuda as sys;
use crate::{DeviceId, Error, Event, Lease, Pending, PrimaryContext, Recording, Result, lock};

/// An owned CUDA Green Context (`CUgreenCtx`) carving a small SM partition for pure non-capture
/// background kernels on one device.
///
/// Destroyed via `cuGreenCtxDestroy` when its last `Arc` drops (including during per-device
/// teardown inside [`PrimaryContext::reset_all`]).
pub(crate) struct GreenContext {
    raw: Handle,
    sm_count: u32,
    primary: PrimaryContext,
}

// SAFETY: `CUgreenCtx` is only passed to thread-safe stream creation (`cuGreenCtxStreamCreate`)
// and single-owner destruction on drop; it is never made current on any thread via
// `cuCtxFromGreenCtx` / `cuCtxPushCurrent`.
unsafe impl Send for GreenContext {}
// SAFETY: as above; shared references only pass the immutable handle to `cuGreenCtxStreamCreate`.
unsafe impl Sync for GreenContext {}

impl Drop for GreenContext {
    fn drop(&mut self) {
        if crate::reclaim::discarding() {
            return;
        }
        // `cuGreenCtxDestroy` holds the driver's resource lock: it runs on the release thread,
        // which keeps the primary context alive until then.
        let (raw, primary) = (self.raw as usize, self.primary.clone());
        crate::reclaim::defer(move |background| {
            let driver = driver()?;
            let gate = crate::driver_gate::enter_driver_op(background, "cuGreenCtxDestroy");
            // SAFETY: `raw` was created by `cuGreenCtxCreate` and is destroyed once here after
            // every stream referencing its `Arc<GreenContext>` has been destroyed, while
            // `primary` keeps the device's primary context alive.
            unsafe { driver.green_ctx_destroy(&gate, raw as Handle) };
            drop(primary);
            Ok(())
        });
    }
}

/// Computes the minimum driver-aligned background SM partition request (`minCount`) from a
/// device's `CUdevSmResource` metadata (`smCount`, `minSmPartitionSize`,
/// `smCoscheduledAlignment`).
///
/// Returns `None` when the device lacks enough SMs to carve an isolated background partition
/// while leaving at least half the GPU available for live serving.
const fn background_green_ctx_sm_count(
    total_sms: u32,
    min_partition: u32,
    alignment: u32,
) -> Option<u32> {
    if total_sms == 0 {
        return None;
    }
    let step = if alignment == 0 { 1 } else { alignment };
    let floor = if min_partition == 0 {
        step
    } else {
        min_partition
    };
    let rem = floor % step;
    let aligned = if rem == 0 {
        floor
    } else {
        match floor.checked_add(step - rem) {
            Some(value) => value,
            None => return None,
        }
    };
    if aligned < total_sms && aligned <= total_sms / 2 {
        Some(aligned)
    } else {
        None
    }
}

/// Resolves or creates the cached minimum-partition background Green Context for `device`.
///
/// Never caches negative probe results: if the driver or GPU does not support Green Context SM
/// partitioning or creation fails, returns an explicit error instead of latching `None`.
fn background_green_context(
    background: &Background,
    device: DeviceId,
) -> Result<Arc<GreenContext>> {
    let state = crate::context::device_state(device);
    if let Some(cached) = lock(state.background_green_ctx()).as_ref() {
        return Ok(Arc::clone(cached));
    }

    let driver = driver()?;
    if !driver.supports_green_context() {
        return Err(Error::invalid(
            "CUDA driver does not support Green Context SM partitioning",
        ));
    }

    let primary = PrimaryContext::retain(device)?;
    let dev_handle = device.handle()?;
    let created = {
        let _gate = crate::driver_gate::enter_driver_op(background, "cuGreenCtxCreate");
        driver
            .create_green_context_sm_partition(dev_handle, background_green_ctx_sm_count)
            .map(|(raw, sm_count)| {
                Arc::new(GreenContext {
                    raw,
                    sm_count,
                    primary,
                })
            })
            .ok_or_else(|| {
                Error::invalid(format!(
                    "device {device} cannot partition a background Green Context"
                ))
            })?
    };

    let mut slot = lock(state.background_green_ctx());
    let entry = slot.get_or_insert(created);
    Ok(Arc::clone(entry))
}

/// What keeps a stream's (and its events') CUDA context alive.
#[derive(Clone)]
enum Retention {
    Primary { _context: PrimaryContext },
    Green { green: Arc<GreenContext> },
}

impl Retention {
    fn primary_raw(&self) -> Handle {
        match self {
            Self::Primary { _context } => _context.raw(),
            Self::Green { green } => green.primary.raw(),
        }
    }
}

/// The capture state of a stream (`CUstreamCaptureStatus`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CaptureStatus {
    None,
    Active,
    /// Capture began but was invalidated; `cuStreamEndCapture` must still run.
    Invalidated,
}

/// The condition that releases a stream's wait on a 32-bit flag
/// (`CUstreamWaitValue_flags`).
///
/// The remaining operations the driver offers are left out on purpose:
/// `CU_STREAM_WAIT_VALUE_NOR` needs a device capability query and is
/// deprecated in favour of the memory-operation API, and
/// `CU_STREAM_WAIT_VALUE_FLUSH` is for remote writes over a fabric, which this
/// crate does not carry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WaitValue {
    /// Releases when `(int32_t)(flag - value) >= 0`
    /// (`CU_STREAM_WAIT_VALUE_GEQ`): a cyclic comparison that ignores
    /// wraparound, so a flag that passes the value and wraps still releases the
    /// wait rather than blocking it forever.
    AtLeast,
    /// Releases when the flag equals `value` (`CU_STREAM_WAIT_VALUE_EQ`).
    Equal,
    /// Releases when any bit of `value` is set in the flag
    /// (`CU_STREAM_WAIT_VALUE_AND`).
    AnyBitSet,
}

/// A handle to a CUDA stream this process created, or to one borrowed from
/// another owner.
///
/// Cloning a handle shares the stream: every clone submits to the same
/// driver stream, and a stream this process created is destroyed when its
/// last handle drops. A caller that submits to a stream another owner
/// created therefore holds a clone, which keeps the stream and its
/// context alive for as long as it is used.
///
/// Created streams are non-blocking with respect to the legacy NULL stream
/// and retain the primary context they belong to. Dropping the last handle does not wait: `cuStreamDestroy`
/// returns immediately and the driver releases the stream once its queued
/// work completes.
#[derive(Clone)]
pub struct Stream {
    raw: Handle,
    device: DeviceId,
    context: Handle,
    retention: Retention,
    /// Destroys a created stream with its last handle; `None` for a stream
    /// borrowed from another owner.
    _created: Option<Arc<OwnedStream>>,
}

// SAFETY: the driver accepts stream handles from any host thread. Shared
// references only submit work or query state; destruction happens once, when
// the last handle drops.
unsafe impl Send for Stream {}
// SAFETY: as for Send above; methods of a shared reference pass the immutable
// handles only to thread-safe driver calls.
unsafe impl Sync for Stream {}

/// Monotonic identifier assigned to every registered live stream so unregistration and
/// quiesce pinning operate on plain `Copy` IDs rather than holding or dropping `Arc` handles
/// inside any registry lock.
static NEXT_STREAM_ID: AtomicU64 = AtomicU64::new(1);

/// Plain `Copy` metadata stored inside a per-GPU [`DeviceRegistry`] for one live stream.
///
/// Contains no `Arc`, `Retention`, or `Drop` type so scanning, pinning, or removing entries
/// under the device registry lock can never execute a destructor or re-enter any lock.
#[derive(Clone, Copy)]
struct RegisteredStream {
    raw: Handle,
    context: Handle,
    /// Number of active [`DeviceRegistry::quiesce`] scans currently recording a fence on `raw`.
    /// [`LiveStream::drop`] waits on [`DeviceRegistry::unpinned`] until this drops to zero
    /// before calling `cuStreamDestroy_v2`.
    pin_count: usize,
    /// Set by [`LiveStream::drop`] once destruction begins so new quiesce scans skip this handle.
    closing: bool,
}

/// Per-GPU live-stream registry owned by one [`StreamScope`].
///
/// Each GPU (`DeviceId`) has its own independent lock and condition variable, so stream creation,
/// destruction, and [`quiesce`] on one GPU never touch or contend with another GPU, and no strong
/// reference (`Arc<LiveStream>`) is ever created or dropped while the lock is held.
struct DeviceRegistry {
    device: DeviceId,
    state: Mutex<HashMap<u64, RegisteredStream>>,
    unpinned: Condvar,
}

// SAFETY: CUDA stream and context handles are thread-safe opaque pointers; `DeviceRegistry`
// synchronizes all access to its table behind `state` and guarantees `raw` remains live until
// every pinned observer releases its pin before `cuStreamDestroy_v2`.
unsafe impl Send for DeviceRegistry {}
// SAFETY: as above; all shared state is synchronized behind `Mutex` and `Condvar`.
unsafe impl Sync for DeviceRegistry {}

/// RAII pin guard releasing `pin_count` for every stream snapshotted during
/// [`DeviceRegistry::quiesce_with`] even if an early error or unwind occurs mid-scan.
struct PinGuard<'a> {
    registry: &'a DeviceRegistry,
    ids: Vec<u64>,
}

impl Drop for PinGuard<'_> {
    fn drop(&mut self) {
        if self.ids.is_empty() {
            return;
        }
        let mut entries = lock(&self.registry.state);
        let mut released_any = false;
        for &id in &self.ids {
            if let Some(entry) = entries.get_mut(&id) {
                entry.pin_count = entry.pin_count.saturating_sub(1);
                if entry.pin_count == 0 {
                    released_any = true;
                }
            }
        }
        if released_any {
            self.registry.unpinned.notify_all();
        }
    }
}

impl DeviceRegistry {
    fn new(device: DeviceId) -> Self {
        Self {
            device,
            state: Mutex::new(HashMap::new()),
            unpinned: Condvar::new(),
        }
    }

    /// Registers `(raw, context)` on this device and returns its unique stream id.
    fn register_raw(&self, raw: Handle, context: Handle) -> u64 {
        let id = NEXT_STREAM_ID.fetch_add(1, Ordering::Relaxed);
        lock(&self.state).insert(
            id,
            RegisteredStream {
                raw,
                context,
                pin_count: 0,
                closing: false,
            },
        );
        id
    }

    /// Marks stream `id` closing, waits until every in-flight quiesce scan finishes recording on
    /// it, and removes it from the registry before the caller destroys the raw driver handle.
    fn unregister(&self, id: u64) {
        let mut entries = lock(&self.state);
        if let Some(entry) = entries.get_mut(&id) {
            entry.closing = true;
        } else {
            return;
        }
        while entries.get(&id).is_some_and(|entry| entry.pin_count > 0) {
            entries = self
                .unpinned
                .wait(entries)
                .unwrap_or_else(std::sync::PoisonError::into_inner);
        }
        entries.remove(&id);
    }

    /// Clears all unpinned entries during [`PrimaryContext::reset_all`].
    fn clear(&self) {
        let mut entries = lock(&self.state);
        entries.retain(|_, entry| entry.pin_count > 0);
        self.unpinned.notify_all();
    }

    /// Pins every non-closing stream on this device under a short lock (creating and dropping zero
    /// `Arc`s), runs `record` outside the lock while pins prevent concurrent `cuStreamDestroy`,
    /// and releases the pins immediately before returning.
    fn record_with<T>(
        &self,
        record: impl FnOnce(&[(u64, Handle, Handle)]) -> Result<T>,
        empty: impl FnOnce() -> T,
    ) -> Result<T> {
        let pinned: Vec<(u64, Handle, Handle)> = {
            let mut entries = lock(&self.state);
            let mut snapshot = Vec::with_capacity(entries.len());
            for (&id, entry) in entries.iter_mut() {
                if !entry.closing {
                    entry.pin_count += 1;
                    snapshot.push((id, entry.raw, entry.context));
                }
            }
            snapshot
        };
        if pinned.is_empty() {
            return Ok(empty());
        }
        let ids: Vec<u64> = pinned.iter().map(|&(id, _, _)| id).collect();
        let pin_guard = PinGuard {
            registry: self,
            ids,
        };
        let recorded = record(&pinned)?;
        // Release stream pins immediately after recording so streams dropped during a subsequent
        // GPU wait phase never block waiting on device synchronization.
        drop(pin_guard);
        Ok(recorded)
    }

    /// Pins every non-closing stream on this device under a short lock (creating and dropping zero
    /// `Arc`s), runs `record` outside the lock while pins prevent concurrent `cuStreamDestroy`,
    /// drops the pins immediately, and then runs `wait` outside both the lock and the pins.
    #[cfg(test)]
    fn quiesce_with<T>(
        &self,
        record: impl FnOnce(&[(u64, Handle, Handle)]) -> Result<T>,
        wait: impl FnOnce(T) -> Result<()>,
    ) -> Result<Quiet> {
        let Some(recorded) = self.record_with(|pinned| record(pinned).map(Some), || None)? else {
            return Ok(Quiet {
                device: self.device,
            });
        };
        wait(recorded)?;
        Ok(Quiet {
            device: self.device,
        })
    }

    /// Records one blocking point on every non-capturing stream currently registered for this
    /// device without waiting for any point to pass.
    ///
    /// The points are recorded on the capture gate's side opposite stream capture
    /// ([`crate::driver_gate::enter_plan`]): no [`crate::Capture`] of this process begins or runs
    /// while a stream's capture state is read and its point recorded, so a point is never
    /// recorded into a capture that began after the stream was found not capturing, and the
    /// wait for it is never a wait on an event last recorded in a capturing stream
    /// (`CUDA_ERROR_CAPTURED_EVENT`). The gate and stream pins are released before returning: each
    /// recorded point stays waitable off-thread whatever capture begins on its stream afterwards.
    fn record_points(&self) -> Result<Vec<Point>> {
        let device = self.device;
        self.record_with(
            |pinned| {
                let _no_capture = crate::driver_gate::enter_plan("quiesce");

                // Retain the device primary context once outside the registry lock so event
                // creation keeps the context alive without cloning or dropping any `Arc` while
                // holding the registry mutex.
                let primary = PrimaryContext::retain(device)?;
                let retention = Retention::Primary { _context: primary };
                let mut points = Vec::with_capacity(pinned.len());
                for &(_, raw, context) in pinned {
                    let view = Stream {
                        raw,
                        device,
                        context,
                        retention: retention.clone(),
                        _created: None,
                    };
                    // A stream another library captures outside `Capture` runs nothing on the
                    // device until its graph is replayed elsewhere.
                    if view.capture_status()? != CaptureStatus::None {
                        continue;
                    }
                    points.push(Point::record_blocking(&view)?);
                }
                Ok(points)
            },
            Vec::new,
        )
    }

    /// Records a non-blocking GPU fence covering every non-capturing stream currently registered
    /// for this device, returning pending work to be awaited off the serving thread.
    fn fence(&self) -> Result<Event<Pending>> {
        let points = self.record_points()?;
        Ok(Event::pending((), Vec::new(), points))
    }

    /// Observes that every stream currently registered for this device passed a newly recorded
    /// blocking point.
    fn quiesce(&self) -> Result<Quiet> {
        for point in self.record_points()? {
            point.wait()?;
        }
        Ok(Quiet {
            device: self.device,
        })
    }
}

/// Every stream this process created and has not destroyed, backed by one shared [`LiveStream`].
///
/// Unregisters its numeric id from its owning per-GPU [`DeviceRegistry`] on drop before calling
/// `cuStreamDestroy_v2`, ensuring no strong reference is ever created or dropped under a lock.
struct LiveStream {
    id: u64,
    raw: Handle,
    retention: Retention,
    registry: Arc<DeviceRegistry>,
}

// SAFETY: CUDA stream handles are thread-safe; destruction runs once on the last `Arc<LiveStream>`
// drop after `registry.unregister(self.id)` guarantees no quiesce scan is recording on `self.raw`,
// while `self.retention` keeps the context alive.
unsafe impl Send for LiveStream {}
// SAFETY: shared references only read immutable handles for thread-safe CUDA calls.
unsafe impl Sync for LiveStream {}

impl Drop for LiveStream {
    fn drop(&mut self) {
        self.registry.unregister(self.id);
        if crate::reclaim::discarding() {
            return;
        }
        if let Ok(driver) = driver() {
            // SAFETY: `self.registry.unregister` has waited for every concurrent quiesce pin to
            // release, and `self.retention` keeps the CUDA context alive across destruction.
            let _ = unsafe { (driver.stream_destroy)(self.raw) };
        }
    }
}

/// A driver stream this process created, destroyed on drop, or kept for reuse inside its owning
/// [`StreamScope`] when it was made by [`Stream::with_priority`].
struct OwnedStream {
    live: Option<Arc<LiveStream>>,
    /// The device and the priority the stream was asked for, when its drop keeps it in its
    /// owning scope's idle pool rather than destroying it.
    reuse: Option<(DeviceId, i32)>,
    /// Non-owning link back to the [`StreamScope`] that created this stream (`Weak` so an idle
    /// pool holding `Arc<LiveStream>` can never form a reference cycle with its scope).
    scope: Weak<StreamScopeInner>,
}

/// Default per-(device, priority) ceiling on retained idle streams when [`Stream::reserve`] has
/// not requested a higher floor: one cached stream per concurrent host thread.
fn default_idle_limit() -> usize {
    std::thread::available_parallelism()
        .map(std::num::NonZeroUsize::get)
        .unwrap_or(1)
}

/// Idle streams cached for a single `(DeviceId, priority)` key together with
/// that key's retention ceiling.
struct IdleBucket<T> {
    streams: Vec<T>,
    limit: usize,
}

impl<T> IdleBucket<T> {
    fn with_limit(limit: usize) -> Self {
        Self {
            streams: Vec::new(),
            limit,
        }
    }
}

/// Bounded per-(device, priority) idle pool for reusable driver streams.
struct IdlePool<T> {
    buckets: std::collections::HashMap<(DeviceId, i32), IdleBucket<T>>,
    default_limit: usize,
}

impl<T> Default for IdlePool<T> {
    fn default() -> Self {
        Self::with_default_limit(default_idle_limit())
    }
}

impl<T> IdlePool<T> {
    fn with_default_limit(default_limit: usize) -> Self {
        Self {
            buckets: std::collections::HashMap::new(),
            default_limit: default_limit.max(1),
        }
    }

    fn bucket(&mut self, key: (DeviceId, i32)) -> &mut IdleBucket<T> {
        let limit = self.default_limit;
        self.buckets
            .entry(key)
            .or_insert_with(|| IdleBucket::with_limit(limit))
    }
    fn pop(&mut self, key: (DeviceId, i32)) -> Option<T> {
        self.buckets
            .get_mut(&key)
            .and_then(|bucket| bucket.streams.pop())
    }

    /// Retains `value` when `key`'s bucket has room below its limit; returns `Err(value)` when
    /// full so the caller can drop the excess stream outside the pool lock.
    fn try_push(&mut self, key: (DeviceId, i32), value: T) -> std::result::Result<(), T> {
        let bucket = self.bucket(key);
        if bucket.streams.len() < bucket.limit {
            bucket.streams.push(value);
            Ok(())
        } else {
            Err(value)
        }
    }

    /// Ensures `key`'s bucket can hold at least `floor` idle streams so
    /// streams created by [`Stream::reserve`] are never dropped on return.
    fn raise_limit(&mut self, key: (DeviceId, i32), floor: usize) {
        let bucket = self.bucket(key);
        bucket.limit = bucket.limit.max(floor);
    }

    /// Removes and returns every retained idle stream across all devices and
    /// priorities.
    fn drain_all(&mut self) -> Vec<T> {
        self.buckets
            .drain()
            .flat_map(|(_, bucket)| bucket.streams)
            .collect()
    }
}

/// Backing state for one isolated [`StreamScope`]: per-GPU live stream registries and a
/// scope-local reusable idle stream pool.
struct StreamScopeInner {
    devices: Mutex<HashMap<DeviceId, Arc<DeviceRegistry>>>,
    idle: Mutex<IdlePool<Arc<LiveStream>>>,
}

impl StreamScopeInner {
    fn new() -> Self {
        Self {
            devices: Mutex::new(HashMap::new()),
            idle: Mutex::new(IdlePool::default()),
        }
    }

    fn device_registry(&self, device: DeviceId) -> Arc<DeviceRegistry> {
        let mut devices = lock(&self.devices);
        Arc::clone(
            devices
                .entry(device)
                .or_insert_with(|| Arc::new(DeviceRegistry::new(device))),
        )
    }

    fn find_device_registry(&self, device: DeviceId) -> Option<Arc<DeviceRegistry>> {
        lock(&self.devices).get(&device).cloned()
    }

    fn register(&self, device: DeviceId, raw: Handle, retention: Retention) -> Arc<LiveStream> {
        let registry = self.device_registry(device);
        let id = registry.register_raw(raw, retention.primary_raw());
        Arc::new(LiveStream {
            id,
            raw,
            retention,
            registry,
        })
    }

    /// Drains every idle stream outside the `idle` lock and clears every device registry on
    /// [`PrimaryContext::reset_all`].
    fn clear(&self) {
        let drained = lock(&self.idle).drain_all();
        drop(drained);
        let registries: Vec<Arc<DeviceRegistry>> = lock(&self.devices).values().cloned().collect();
        for registry in registries {
            registry.clear();
        }
    }
}

impl Drop for StreamScopeInner {
    fn drop(&mut self) {
        // Drain idle streams outside the `idle` mutex so each `LiveStream::drop` runs lock-free.
        let drained = lock(&self.idle).drain_all();
        drop(drained);
    }
}

/// Weak list of all live [`StreamScope`]s so [`PrimaryContext::reset_all`] clears idle streams
/// and registries across every scope without retaining scopes past their owners or dropping any
/// `Arc` while holding `SCOPES`.
static SCOPES: std::sync::LazyLock<Mutex<Vec<Weak<StreamScopeInner>>>> =
    std::sync::LazyLock::new(Mutex::default);

/// Fallback scope used when a thread creates or quiesces streams outside an explicit
/// [`StreamScope::enter`] guard (standalone tools, tests, and single-epoch callers).
static DEFAULT_SCOPE: std::sync::LazyLock<StreamScope> = std::sync::LazyLock::new(StreamScope::new);

thread_local! {
    /// Active epoch [`StreamScope`] inherited explicitly by worker, loader, capture, and job
    /// threads via [`StreamScope::enter`].
    static ACTIVE_SCOPE: RefCell<Option<StreamScope>> = const { RefCell::new(None) };
}

/// Clears idle pools and live registries of every active [`StreamScope`] during
/// [`PrimaryContext::reset_all`].
pub(crate) fn clear_all_scopes() {
    // Collect every live scope into a local `Vec` so ZERO `Arc<StreamScopeInner>` is dropped
    // while `SCOPES` is locked.
    let live_scopes: Vec<Arc<StreamScopeInner>> = {
        let mut scopes = lock(&SCOPES);
        let mut live = Vec::with_capacity(scopes.len());
        scopes.retain(|weak| match weak.upgrade() {
            Some(scope) => {
                live.push(scope);
                true
            }
            None => false,
        });
        live
    };
    for scope in &live_scopes {
        scope.clear();
    }
    drop(live_scopes);
}

/// An isolated owner for per-GPU stream registries and reusable idle streams (one per epoch in a
/// resident host process).
///
/// Streams created while a [`StreamScope`] is entered on the calling thread register exclusively
/// with that scope's per-GPU registry and return to that scope's idle pool on drop. Calling
/// [`quiesce`] inside the scope observes ONLY streams belonging to that scope on the target GPU,
/// never touching or waiting on a co-resident sibling epoch's streams.
#[derive(Clone)]
pub struct StreamScope {
    inner: Arc<StreamScopeInner>,
}

impl std::fmt::Debug for StreamScope {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("StreamScope")
            .field("id", &Arc::as_ptr(&self.inner))
            .finish()
    }
}

impl Default for StreamScope {
    fn default() -> Self {
        Self::new()
    }
}

/// RAII guard restoring the calling thread's previous [`StreamScope`] on drop.
pub struct StreamScopeGuard {
    previous: Option<StreamScope>,
}

impl Drop for StreamScopeGuard {
    fn drop(&mut self) {
        let previous = self.previous.take();
        // Drop the displaced scope outside `ACTIVE_SCOPE`'s `RefCell` borrow.
        let old = ACTIVE_SCOPE.with(|cell| cell.replace(previous));
        drop(old);
    }
}

impl StreamScope {
    /// Creates a new isolated stream scope with empty per-GPU registries and idle pools.
    pub fn new() -> Self {
        let inner = Arc::new(StreamScopeInner::new());
        let mut scopes = lock(&SCOPES);
        scopes.retain(|weak| weak.strong_count() > 0);
        scopes.push(Arc::downgrade(&inner));
        Self { inner }
    }

    /// Binds this scope as the calling thread's active stream scope until the guard drops.
    pub fn enter(&self) -> StreamScopeGuard {
        let previous = ACTIVE_SCOPE.with(|cell| cell.replace(Some(self.clone())));
        StreamScopeGuard { previous }
    }

    /// Records a non-blocking GPU fence covering every non-capturing stream of `device` owned by
    /// this scope, returning pending work that a background thread may await without blocking the
    /// serving stream issuer on `cuEventSynchronize`.
    ///
    /// # Errors
    ///
    /// A device fault reported while querying capture state or recording a point.
    pub fn fence_streams(&self, device: DeviceId) -> Result<Event<Pending>> {
        let Some(registry) = self.inner.find_device_registry(device) else {
            return Ok(Event::empty());
        };
        registry.fence()
    }

    /// Observes that `device` ran every use issued so far on streams owned by this scope.
    ///
    /// # Errors
    ///
    /// A device fault reported while recording or waiting on a point.
    pub fn quiesce(&self, _background: &Background, device: DeviceId) -> Result<Quiet> {
        let Some(registry) = self.inner.find_device_registry(device) else {
            return Ok(Quiet { device });
        };
        registry.quiesce()
    }
}

/// Returns the explicit [`StreamScope`] currently entered on this thread, if any.
pub fn current_stream_scope() -> Option<StreamScope> {
    ACTIVE_SCOPE.with(|cell| cell.borrow().clone())
}

/// Returns the active scope's inner state (the thread's entered [`StreamScope`] or
/// [`DEFAULT_SCOPE`]).
fn active_scope() -> Arc<StreamScopeInner> {
    ACTIVE_SCOPE.with(|cell| match cell.borrow().as_ref() {
        Some(scope) => Arc::clone(&scope.inner),
        None => Arc::clone(&DEFAULT_SCOPE.inner),
    })
}

/// The observation that a device ran every use it was given: every stream of the device belonging
/// to the active [`StreamScope`] was passed by the device up to a point recorded on it
/// ([`quiesce`]). Only [`quiesce`] makes one, so code outside this crate cannot state that a
/// device is quiet without observing it:
///
/// ```compile_fail,E0451
/// let quiet = platform::Quiet { device: platform::DeviceId(0) };
/// ```
#[derive(Debug)]
pub struct Quiet {
    device: DeviceId,
}

impl Quiet {
    /// The device that is quiet.
    pub fn device(&self) -> DeviceId {
        self.device
    }
}

/// Records a non-blocking GPU fence across every non-capturing stream of `device` belonging to
/// the calling thread's active [`StreamScope`] (or the process default scope outside an entered
/// epoch), returning an [`Event<Pending>`] whose [`Event::wait`] observes completion off-thread
/// without calling `cuEventSynchronize` on the caller's thread.
///
/// Streams belonging to other GPUs or to sibling epochs sharing `device` are never touched.
///
/// # Errors
///
/// A device fault reported while querying capture state or recording a point.
pub fn fence_streams(device: DeviceId) -> Result<Event<Pending>> {
    StreamScope {
        inner: active_scope(),
    }
    .fence_streams(device)
}

/// Observes that `device` ran every use issued to it so far on streams owned by the calling
/// thread's active [`StreamScope`] (or the process default scope outside an entered epoch): a
/// point is recorded on every non-capturing stream of `device` in that scope, and each is waited
/// for. A stream that is capturing runs nothing on the device (its uses run when the graph is
/// replayed on another stream), so it is left out. No [`crate::Capture`] of this process runs
/// while the points are recorded: a capture that begins meanwhile waits until they are, and the
/// caller waits for a capture in progress to end before it records them.
///
/// Streams belonging to other GPUs or to sibling epochs sharing `device` are never touched or
/// waited on.
///
/// # Errors
///
/// A device fault reported for a point: whether the device ran the work is then unknown, and no
/// observation is made.
pub fn quiesce(background: &Background, device: DeviceId) -> Result<Quiet> {
    StreamScope {
        inner: active_scope(),
    }
    .quiesce(background, device)
}

#[cfg(test)]
mod idle_pool_tests {
    use super::IdlePool;
    use crate::DeviceId;

    #[test]
    fn idle_pool_enforces_default_limit_and_reuses_entries() {
        let limit = 8;
        let mut pool = IdlePool::<usize>::with_default_limit(limit);
        let key = (DeviceId(0), 0);

        for i in 0..(limit + 5) {
            let kept = pool.try_push(key, i).is_ok();
            assert_eq!(kept, i < limit);
        }
        assert_eq!(pool.pop(key), Some(limit - 1));
        assert!(pool.try_push(key, 999).is_ok());
        assert_eq!(pool.try_push(key, 1000), Err(1000));
    }

    #[test]
    fn idle_pool_raise_limit_honors_higher_reservation_monotonically() {
        let limit = 8;
        let mut pool = IdlePool::<usize>::with_default_limit(limit);
        let key = (DeviceId(1), -1);
        let reserved = limit + 16;

        pool.raise_limit(key, reserved);
        pool.raise_limit(key, 4);

        for i in 0..reserved {
            assert!(pool.try_push(key, i).is_ok());
        }
        assert_eq!(pool.try_push(key, reserved), Err(reserved));
    }

    #[test]
    fn idle_pool_drain_all_clears_every_bucket() {
        let mut pool = IdlePool::<usize>::default();
        let k0 = (DeviceId(0), 0);
        let k1 = (DeviceId(1), -1);

        assert!(pool.try_push(k0, 10).is_ok());
        assert!(pool.try_push(k0, 11).is_ok());
        assert!(pool.try_push(k1, 20).is_ok());

        let mut drained = pool.drain_all();
        drained.sort_unstable();
        assert_eq!(drained, vec![10, 11, 20]);
        assert_eq!(pool.pop(k0), None);
        assert_eq!(pool.pop(k1), None);
    }

    #[test]
    fn stream_priority_hierarchy_preserves_four_tiers() {
        use super::{serving_priority_for_range, transfer_priority_for_range};

        // 6-level range `[-5, 0]`: side=-5 < serving=-4 < transfer=-1 < sanitizer=0.
        let six_serving = serving_priority_for_range(0, -5);
        let six_transfer = transfer_priority_for_range(0, -5);
        assert_eq!(six_serving, -4);
        assert_eq!(six_transfer, -1);
        assert!(-5 < six_serving && six_serving < six_transfer && six_transfer < 0);

        // 4-level range `[-3, 0]`: side=-3 < serving=-2 < transfer=-1 < sanitizer=0.
        let four_serving = serving_priority_for_range(0, -3);
        let four_transfer = transfer_priority_for_range(0, -3);
        assert_eq!(four_serving, -2);
        assert_eq!(four_transfer, -1);
        assert!(-3 < four_serving && four_serving < four_transfer && four_transfer < 0);

        // 3-level range `[-2, 0]`: side=-2 < serving=-1 < transfer=0 == sanitizer=0.
        let three_serving = serving_priority_for_range(0, -2);
        let three_transfer = transfer_priority_for_range(0, -2);
        assert_eq!(three_serving, -1);
        assert_eq!(three_transfer, 0);
        assert!(-2 < three_serving && three_serving < three_transfer);

        // 2-level range `[-1, 0]`: side=-1 == serving=-1 < transfer=0 == sanitizer=0.
        let two_serving = serving_priority_for_range(0, -1);
        let two_transfer = transfer_priority_for_range(0, -1);
        assert_eq!(two_serving, -1);
        assert_eq!(two_transfer, 0);
        assert!(two_serving < two_transfer);

        // 1-level range `[0, 0]`: degrades cleanly to 0 across all tiers.
        assert_eq!(serving_priority_for_range(0, 0), 0);
        assert_eq!(transfer_priority_for_range(0, 0), 0);
    }

    #[test]
    fn background_green_ctx_sm_count_aligns_and_guards_serving_capacity() {
        use super::background_green_ctx_sm_count;

        // Representative SM layouts with 8-SM and 4-SM minimum partition alignment.
        assert_eq!(background_green_ctx_sm_count(148, 8, 8), Some(8));
        assert_eq!(background_green_ctx_sm_count(132, 8, 8), Some(8));
        assert_eq!(background_green_ctx_sm_count(108, 4, 2), Some(4));
        // Unaligned minimum rounds up to coscheduling alignment.
        assert_eq!(background_green_ctx_sm_count(148, 6, 8), Some(8));
        assert_eq!(background_green_ctx_sm_count(148, 10, 8), Some(16));
        // Tiny devices where the minimum partition exceeds half the GPU decline partitioning.
        assert_eq!(background_green_ctx_sm_count(12, 8, 8), None);
        assert_eq!(background_green_ctx_sm_count(0, 8, 8), None);
    }
}

// SAFETY: as for `Stream`; the driver accepts `cuStreamDestroy` from any host
// thread.
unsafe impl Send for OwnedStream {}
// SAFETY: as for Send above; nothing reads the handle through a shared
// reference, and only Drop passes it to the driver.
unsafe impl Sync for OwnedStream {}

impl OwnedStream {
    fn new(live: Arc<LiveStream>, scope: Weak<StreamScopeInner>) -> Option<Arc<Self>> {
        Some(Arc::new(Self {
            live: Some(live),
            reuse: None,
            scope,
        }))
    }

    /// A stream whose drop keeps it for reuse as a stream of `device` asked at `priority` inside
    /// `scope`.
    fn reused(
        live: Arc<LiveStream>,
        reuse: (DeviceId, i32),
        scope: Weak<StreamScopeInner>,
    ) -> Option<Arc<Self>> {
        Some(Arc::new(Self {
            live: Some(live),
            reuse: Some(reuse),
            scope,
        }))
    }
}

impl Drop for OwnedStream {
    fn drop(&mut self) {
        let Some(live) = self.live.take() else {
            return;
        };
        if crate::reclaim::discarding() {
            return;
        }
        if let Some(key) = self.reuse
            && let Some(scope) = self.scope.upgrade()
        {
            let overflow = lock(&scope.idle).try_push(key, live).err();
            // Drop any excess stream (and `scope`) outside the `idle` lock so `LiveStream::drop`
            // never runs while `scope.idle` is held.
            drop(overflow);
            drop(scope);
        } else {
            drop(live);
        }
    }
}

/// Chooses the live-serving CUDA stream priority from `cuCtxGetStreamPriorityRange(least, greatest)`
/// bounds (numerically lower means higher scheduling priority).
///
/// Leaves `greatest` (e.g. `-5` on Blackwell/Hopper) for critical collective side streams and
/// places live serving compute at `greatest + 1` (e.g. `-4`), strictly above `least` (`0`) where
/// background capture, weight derivation, KV offload, and sanitizer streams run. On 2-level
/// devices (`least - greatest == 1`) this collapses to `greatest`; on 1-level devices to `least`.
const fn serving_priority_for_range(least: i32, greatest: i32) -> i32 {
    if greatest < least {
        let one_below_greatest = greatest.saturating_add(1);
        let one_above_least = least.saturating_sub(1);
        if one_below_greatest <= one_above_least {
            one_below_greatest
        } else {
            greatest
        }
    } else {
        least
    }
}

/// Chooses the background transfer, weight-load, and KV-offload CUDA stream priority from
/// `cuCtxGetStreamPriorityRange(least, greatest)` bounds (numerically lower means higher
/// scheduling priority).
///
/// Sits strictly below live serving ([`serving_priority_for_range`]) and strictly above colocated
/// sanitizer work (`least`) whenever the GPU exposes at least four priority levels (e.g. `-1` on
/// Blackwell/Hopper's `[-5, 0]` range, yielding `side (-5) < serving (-4) < transfer (-1) <
/// sanitizer (0)`). Collapses cleanly to `least` on narrower ranges.
const fn transfer_priority_for_range(least: i32, greatest: i32) -> i32 {
    let serving = serving_priority_for_range(least, greatest);
    let one_above_least = least.saturating_sub(1);
    if one_above_least > serving && one_above_least < least {
        one_above_least
    } else {
        least
    }
}

impl Stream {
    /// Creates a non-blocking stream with a CUDA priority (lower is higher
    /// priority; the driver clamps values outside the device's range), or takes
    /// one an earlier stream of the same device and priority left idle:
    /// its last handle's drop keeps it for the next.
    ///
    /// Prefer the explicit role constructors ([`Self::with_serving_priority`],
    /// [`Self::with_side_priority`], [`Self::with_transfer_priority`],
    /// [`Self::with_sanitizer_priority`], [`Self::with_least_priority`],
    /// [`Self::with_background_green_context`]) over raw numeric priorities.
    pub fn with_priority(device: DeviceId, priority: i32) -> Result<Self> {
        let scope = active_scope();
        if let Some(live) = lock(&scope.idle).pop((device, priority)) {
            let raw = live.raw;
            let retention = live.retention.clone();
            let context = retention.primary_raw();
            return Ok(Self {
                raw,
                device,
                context,
                _created: OwnedStream::reused(live, (device, priority), Arc::downgrade(&scope)),
                retention,
            });
        }

        let context = PrimaryContext::retain(device)?;
        let mut raw = std::ptr::null_mut();
        in_context(context.raw(), |driver| {
            // SAFETY: the driver writes a stream handle in the current context.
            driver.check(
                unsafe {
                    (driver.stream_create_with_priority)(
                        &mut raw,
                        sys::CU_STREAM_NON_BLOCKING,
                        priority,
                    )
                },
                "cuStreamCreateWithPriority",
            )
        })?;

        let context_handle = context.raw();
        let retention = Retention::Primary { _context: context };
        let live = scope.register(device, raw, retention.clone());
        Ok(Self {
            raw,
            device,
            context: context_handle,
            _created: OwnedStream::reused(live, (device, priority), Arc::downgrade(&scope)),
            retention,
        })
    }

    /// Creates a non-blocking least-priority stream of `device`'s primary context that is
    /// destroyed with its last handle, never kept idle for a later stream: the stream's
    /// retention of the context ends with it. A process that holds a GPU's context only while it
    /// has work there (the Transfer Server, `storage_server::transfer::contexts`) makes its
    /// streams so; a stream kept idle ([`Self::with_priority`]) would keep the context, and its
    /// device storage, for the rest of the process.
    ///
    /// # Errors
    ///
    /// When the context cannot be retained or the stream cannot be created.
    pub fn transient(device: DeviceId) -> Result<Self> {
        let scope = active_scope();
        let (least, _) = Self::priority_range(device)?;
        let context = PrimaryContext::retain(device)?;
        let mut raw = std::ptr::null_mut();
        in_context(context.raw(), |driver| {
            // SAFETY: the driver writes a stream handle in the current context.
            driver.check(
                unsafe {
                    (driver.stream_create_with_priority)(
                        &mut raw,
                        sys::CU_STREAM_NON_BLOCKING,
                        least,
                    )
                },
                "cuStreamCreateWithPriority",
            )
        })?;

        let context_handle = context.raw();
        let retention = Retention::Primary { _context: context };
        let live = scope.register(device, raw, retention.clone());
        Ok(Self {
            raw,
            device,
            context: context_handle,
            _created: OwnedStream::new(live, Arc::downgrade(&scope)),
            retention,
        })
    }

    /// Makes `count` streams of `device` at `priority` and leaves them idle for later
    /// [`Stream::with_priority`] calls in the active [`StreamScope`]: what an epoch makes at its
    /// start, before it serves, so that the streams later work beside serving makes and releases
    /// are reused, never made.
    ///
    /// # Errors
    ///
    /// When a stream cannot be created.
    pub fn reserve(device: DeviceId, priority: i32, count: usize) -> Result<()> {
        let scope = active_scope();
        lock(&scope.idle).raise_limit((device, priority), count);
        let made = (0..count)
            .map(|_| Self::with_priority(device, priority))
            .collect::<Result<Vec<_>>>()?;
        drop(made);
        Ok(())
    }

    /// Queries `(least, greatest)` CUDA stream priority bounds for `device`'s primary context via
    /// `cuCtxGetStreamPriorityRange` (numerically lower values have higher priority).
    ///
    /// # Errors
    ///
    /// When the primary context cannot be retained or the driver refuses the query.
    pub fn priority_range(device: DeviceId) -> Result<(i32, i32)> {
        let context = PrimaryContext::retain(device)?;
        let (mut least, mut greatest) = (0, 0);
        in_context(context.raw(), |driver| {
            // SAFETY: the driver writes the context's two bounds into the locals.
            driver.check(
                unsafe { (driver.ctx_get_stream_priority_range)(&mut least, &mut greatest) },
                "cuCtxGetStreamPriorityRange",
            )
        })?;
        Ok((least, greatest))
    }

    /// Returns the live-serving stream priority for `device`: strictly above `least` (background
    /// work) and one step below `greatest` (collective side streams) when the device supports at
    /// least three priority levels (e.g. `-4` on a 6-level `[-5, 0]` range).
    ///
    /// # Errors
    ///
    /// When [`Self::priority_range`] fails.
    pub fn serving_priority(device: DeviceId) -> Result<i32> {
        let (least, greatest) = Self::priority_range(device)?;
        Ok(serving_priority_for_range(least, greatest))
    }

    /// Creates a non-blocking stream of `device`'s live-serving priority
    /// ([`Self::serving_priority`]): scheduled strictly ahead of background `least`-priority
    /// capture, weight derivation, KV offload, and sanitizer streams while leaving `greatest`
    /// priority for short collective side streams and profiling control markers.
    ///
    /// # Errors
    ///
    /// When the priority range cannot be queried or the stream cannot be created.
    pub fn with_serving_priority(device: DeviceId) -> Result<Self> {
        let priority = Self::serving_priority(device)?;
        Self::with_priority(device, priority)
    }

    /// Returns the highest CUDA stream priority `device`'s primary context offers (the
    /// numerically lowest value of `cuCtxGetStreamPriorityRange`, e.g. `-5` on a `[-5, 0]` range),
    /// reserved for short collective side streams and control markers ([`Self::with_side_priority`]).
    ///
    /// # Errors
    ///
    /// When [`Self::priority_range`] fails.
    pub fn side_priority(device: DeviceId) -> Result<i32> {
        let (_, greatest) = Self::priority_range(device)?;
        Ok(greatest)
    }

    /// Creates a non-blocking stream at [`Self::side_priority`] (the numerically lowest priority
    /// `device`'s primary context offers): work queued on it is scheduled ahead of live serving
    /// and background streams, as short collective side streams and control markers require.
    pub fn with_side_priority(device: DeviceId) -> Result<Self> {
        let priority = Self::side_priority(device)?;
        Self::with_priority(device, priority)
    }

    /// Returns the background transfer / weight-load / KV-offload stream priority for `device`:
    /// strictly below [`Self::serving_priority`] and strictly above [`Self::sanitizer_priority`]
    /// when the device supports at least four priority levels (e.g. `-1` on a `[-5, 0]` range).
    ///
    /// # Errors
    ///
    /// When [`Self::priority_range`] fails.
    pub fn transfer_priority(device: DeviceId) -> Result<i32> {
        let (least, greatest) = Self::priority_range(device)?;
        Ok(transfer_priority_for_range(least, greatest))
    }

    /// Creates a non-blocking stream at [`Self::transfer_priority`] in `device`'s primary context
    /// for KV transfers, host offloading, and weight loading: yields scheduling slots to live
    /// serving while staying ahead of colocated `least`-priority sanitizer work.
    ///
    /// # Errors
    ///
    /// When the priority range cannot be queried or the stream cannot be created.
    pub fn with_transfer_priority(device: DeviceId) -> Result<Self> {
        let priority = Self::transfer_priority(device)?;
        Self::with_priority(device, priority)
    }

    /// Returns the colocated sanitizer stream priority for `device` (strictly the `least` priority
    /// reported by `cuCtxGetStreamPriorityRange`).
    ///
    /// # Errors
    ///
    /// When [`Self::priority_range`] fails.
    pub fn sanitizer_priority(device: DeviceId) -> Result<i32> {
        let (least, _) = Self::priority_range(device)?;
        Ok(least)
    }

    /// Creates a non-blocking stream at [`Self::sanitizer_priority`] (`least` priority,
    /// `CU_STREAM_NON_BLOCKING`) in `device`'s full-SM [`PrimaryContext`] for colocated in-process
    /// sanitizer verification.
    ///
    /// Using the primary context preserves the full physical SM count and cluster capabilities
    /// required by persistent and cooperative kernels while hardware stream priority ensures live
    /// serving CTAs (`serving_priority` / `side_priority`) are strictly scheduled ahead of
    /// sanitizer CTAs.
    ///
    /// # Errors
    ///
    /// When the priority range cannot be queried or the stream cannot be created.
    pub fn with_sanitizer_priority(device: DeviceId) -> Result<Self> {
        let priority = Self::sanitizer_priority(device)?;
        Self::with_priority(device, priority)
    }

    /// Creates a non-blocking stream of the least priority `device`'s primary
    /// context offers (the numerically highest of
    /// `cuCtxGetStreamPriorityRange`): work queued on it yields GPU scheduling
    /// slots to higher-priority serving work, as a colocated sanitizer needs.
    pub fn with_least_priority(device: DeviceId) -> Result<Self> {
        let (least, _) = Self::priority_range(device)?;
        Self::with_priority(device, least)
    }

    /// Creates a non-blocking, least-priority stream inside a dedicated minimum-partition
    /// background CUDA Green Context on `device` for pure non-capture background compute (such as
    /// co-resident weight conversion waves).
    ///
    /// The partition's SM count is computed dynamically from the hardware's minimum SM partition
    /// and coscheduling alignment rules (`background_green_ctx_sm_count`), capped at half of the
    /// device's SMs so serving capacity is preserved.
    ///
    /// Streams returned by this method must never be used for CUDA graph capture
    /// (`Capture::begin` rejects them so serving graphs cannot be bound to a background partition).
    ///
    /// # Errors
    ///
    /// Returns an error if the driver or device does not support Green Context SM partitioning,
    /// if the device's priority range cannot be queried, or if `cuGreenCtxStreamCreate` fails.
    /// Callers that wish to run on an ordinary primary-context background stream when Green
    /// Contexts are unavailable must handle the error explicitly.
    pub fn with_background_green_context(
        background: &Background,
        device: DeviceId,
    ) -> Result<Self> {
        let (least, _) = Self::priority_range(device)?;
        let green = background_green_context(background, device)?;
        let driver = driver()?;
        // SAFETY: `green.raw` is a live `CUgreenCtx` retained by `green` and
        // `CU_STREAM_NON_BLOCKING` is required by `cuGreenCtxStreamCreate`.
        let raw = unsafe {
            driver.green_ctx_stream_create(green.raw, sys::CU_STREAM_NON_BLOCKING, least)
        }?;
        let scope = active_scope();
        let context = green.primary.raw();
        let retention = Retention::Green { green };
        let live = scope.register(device, raw, retention.clone());
        Ok(Self {
            raw,
            device,
            context,
            _created: OwnedStream::new(live, Arc::downgrade(&scope)),
            retention,
        })
    }

    /// Returns whether this stream runs inside a background CUDA Green Context partition.
    pub fn is_green_context(&self) -> bool {
        matches!(self.retention, Retention::Green { .. })
    }

    /// Returns the provisioned SM count when this stream runs inside a background CUDA Green
    /// Context, or `None` for primary-context streams.
    pub fn green_context_sms(&self) -> Option<u32> {
        match &self.retention {
            Retention::Green { green, .. } => Some(green.sm_count),
            Retention::Primary { .. } => None,
        }
    }

    /// Creates an independent owned stream in this stream's context with the
    /// same priority. It retains whatever this stream retains; forking a
    /// borrowed stream inherits the borrow's lifetime rule.
    pub fn fork(&self) -> Result<Self> {
        let priority = self.priority()?;
        let raw = match &self.retention {
            Retention::Green { green, .. } => {
                let driver = driver()?;
                // SAFETY: `green.raw` is live and `CU_STREAM_NON_BLOCKING` is required.
                unsafe {
                    driver.green_ctx_stream_create(green.raw, sys::CU_STREAM_NON_BLOCKING, priority)
                }?
            }
            Retention::Primary { .. } => {
                let mut raw = std::ptr::null_mut();
                in_context(self.context, |driver| {
                    // SAFETY: the driver writes a stream handle in self's context.
                    driver.check(
                        unsafe {
                            (driver.stream_create_with_priority)(
                                &mut raw,
                                sys::CU_STREAM_NON_BLOCKING,
                                priority,
                            )
                        },
                        "cuStreamCreateWithPriority",
                    )
                })?;
                raw
            }
        };

        let scope = self
            ._created
            .as_ref()
            .and_then(|owned| owned.scope.upgrade())
            .unwrap_or_else(active_scope);
        let live = scope.register(self.device, raw, self.retention.clone());
        Ok(Self {
            raw,
            device: self.device,
            context: self.context,
            _created: OwnedStream::new(live, Arc::downgrade(&scope)),
            retention: self.retention.clone(),
        })
    }

    /// The raw `CUstream` handle as an integer for native FFI interop.
    pub fn raw(&self) -> usize {
        self.raw as usize
    }

    pub(crate) fn handle(&self) -> Handle {
        self.raw
    }

    pub(crate) fn context(&self) -> Handle {
        self.context
    }

    /// Makes the stream's context current on the calling thread. Copies and
    /// fills need it to resolve unified addresses (VMM mappings in
    /// particular), and batch copies fail without one.
    pub(crate) fn enter(&self) -> Result<ContextScope> {
        ContextScope::enter(self.context)
    }

    /// Runs `call` with the stream's context current on the calling thread, and restores the
    /// thread's previous context after it: what a library that takes its device from the
    /// calling thread (the CUDA runtime's `cudaGetDevice`) needs to compute on this stream's
    /// device, whichever device the thread's own work is on.
    pub fn with_context<T>(&self, call: impl FnOnce() -> T) -> Result<T> {
        let _scope = self.enter()?;
        Ok(call())
    }

    /// Executes a native host-side planning callback with this stream's CUDA context current,
    /// serialized against concurrent stream captures via Tier-1 `enter_plan` (unless this is a
    /// scratchless read-only query already inside capture, or the calling thread is participating
    /// in an active collective eager scope whose group already holds `CAPTURE_PLAN_GATE (Side B)`
    /// and `GATE (Side A)`) and yielding once to any in-flight collective submission before entry
    /// without holding `driver_gate` across the callback.
    ///
    /// When `should_sync(&output)` returns `true`, synchronizes this stream after dropping the
    /// capture/plan guard so no subsequent kernel library loads behind an in-flight calibration
    /// run and lock ordering is preserved. Returns `(output, elapsed)` spanning the entry call and
    /// any synchronization.
    pub fn run_plan<T>(
        &self,
        has_scratch: bool,
        call: impl FnOnce() -> T,
        should_sync: impl FnOnce(&T) -> bool,
    ) -> Result<(T, std::time::Duration)> {
        let began = std::time::Instant::now();
        let output = crate::driver_gate::run_plan_gated(has_scratch, || self.with_context(call))?;
        if should_sync(&output) {
            self.synchronize()?;
        }
        Ok((output, began.elapsed()))
    }

    fn retention(&self) -> Retention {
        self.retention.clone()
    }

    pub fn device(&self) -> DeviceId {
        self.device
    }

    pub fn priority(&self) -> Result<i32> {
        let driver = driver()?;
        let mut priority = 0;
        driver.check(
            // SAFETY: self is a live stream; the driver writes one int to the local
            // `priority`.
            unsafe { (driver.stream_get_priority)(self.raw, &mut priority) },
            "cuStreamGetPriority",
        )?;
        Ok(priority)
    }

    pub fn capture_status(&self) -> Result<CaptureStatus> {
        let driver = driver()?;
        let mut status = 0;
        driver.check(
            // SAFETY: self is a live stream; the driver writes one enum value to
            // the local `status`.
            unsafe { (driver.stream_is_capturing)(self.raw, &mut status) },
            "cuStreamIsCapturing",
        )?;

        Ok(match status {
            0 => CaptureStatus::None,
            1 => CaptureStatus::Active,
            _ => CaptureStatus::Invalidated,
        })
    }

    /// Fails with [`Error::Capturing`] while the stream is being captured.
    pub(crate) fn require_eager(&self, call: &'static str) -> Result<()> {
        match self.capture_status()? {
            CaptureStatus::None => Ok(()),
            _ => Err(Error::Capturing { call }),
        }
    }

    /// Blocks the calling thread until all work queued on the stream completes. The caller names
    /// the stream, whose work it issued itself, so the wait needs no [`Background`]; a wait for
    /// every stream of a device takes one ([`quiesce`]).
    pub fn synchronize(&self) -> Result<()> {
        let driver = driver()?;
        // The memory trace states the wait as a point behind everything queued, observed.
        let point = match crate::trace::wants("record") {
            true => crate::trace::try_record(self.raw())?,
            false => 0,
        };
        driver.check(
            // SAFETY: self is a live stream.
            unsafe { driver.stream_synchronize(self.raw) },
            "cuStreamSynchronize",
        )?;
        let observed = crate::trace::try_observe(point);
        crate::trace::forget(point);
        observed?;
        Ok(())
    }

    /// Orders later work on this stream after the event's most recent record.
    /// An event that was never recorded imposes no dependency.
    ///
    /// For an event created with [`crate::EventFlags::external`], a wait issued
    /// during capture becomes an explicit graph node.
    pub fn wait_event(&self, event: &CudaEvent) -> Result<()> {
        let Some(handle) = event.current() else {
            return Ok(());
        };
        let flags = if event.flags().external && self.capture_status()? != CaptureStatus::None {
            sys::CU_EVENT_WAIT_EXTERNAL
        } else {
            0
        };

        let driver = driver()?;
        driver.check(
            // SAFETY: both handles are live; the event Arc is held for the call.
            unsafe { (driver.stream_wait_event)(self.raw, handle.raw(), flags) },
            "cuStreamWaitEvent",
        )?;
        // A wait captured into a graph orders the graph's nodes, not this stream.
        if crate::trace::wants("wait") && self.capture_status()? == CaptureStatus::None {
            crate::trace::try_wait(self.raw(), event.point.load(Ordering::Acquire))?;
        }
        Ok(())
    }

    /// Writes `value` into the 32-bit flag `flag` lends, in stream order
    /// (`cuStreamWriteValue32`).
    ///
    /// This is how one stream tells another that the work before this point is
    /// done, without a host round trip. The write fences before it — the
    /// driver's `__threadfence_system` equivalent, scoped to the stream — so a
    /// stream that waits on the flag observes every write this stream issued
    /// before it. There is no weaker mode to ask for: the driver's
    /// `CU_STREAM_WRITE_VALUE_NO_MEMORY_BARRIER` is not supported by the
    /// entry point this crate resolves (`cuda.h`, `CUstreamWriteValue_flags`).
    ///
    /// `flag` is the lease of exactly the four aligned bytes of the flag, in
    /// device memory of this stream's device or page-locked host memory mapped
    /// into it. The returned work holds the lease until the device ran the
    /// write.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidArgument`] for a lease of other than four aligned bytes;
    /// [`Error::Capturing`] on a capturing stream; the driver's refusal.
    pub fn write_value32(&self, flag: &Lease, value: u32) -> Result<Event<Recording>> {
        let address = flag_address(flag)?;
        self.require_eager("cuStreamWriteValue32")?;

        let driver = driver()?;
        // SAFETY: the flag is the lease's four aligned bytes, which the returned work holds
        // until the device ran the write; the stream owns the ordering of its own work.
        let status = unsafe { (driver.stream_write_value32)(self.raw, address, value, 0) };
        driver.check(status, "cuStreamWriteValue32")?;
        Ok(self.holding(flag))
    }

    /// Holds later work on this stream until the 32-bit flag `flag` lends
    /// satisfies `kind` against `value` (`cuStreamWaitValue32`).
    ///
    /// Work ordered after this call does not run, and its reads do not observe
    /// the flag's writer's writes, until the condition holds. A waiting stream
    /// blocks on the device: nothing on the host polls, and the flag may be
    /// written by a kernel or by another stream's [`Stream::write_value32`].
    ///
    /// `flag` is the lease of exactly the four aligned bytes of the flag. The
    /// returned work holds the lease until the device passed the wait; a wait
    /// whose flag is never written blocks the stream, and keeps the lease, for
    /// as long as the stream lives.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidArgument`] for a lease of other than four aligned bytes;
    /// [`Error::Capturing`] on a capturing stream; the driver's refusal.
    pub fn wait_value32(
        &self,
        flag: &Lease,
        value: u32,
        kind: WaitValue,
    ) -> Result<Event<Recording>> {
        let address = flag_address(flag)?;
        self.require_eager("cuStreamWaitValue32")?;
        let flags = match kind {
            WaitValue::AtLeast => sys::CU_STREAM_WAIT_VALUE_GEQ,
            WaitValue::Equal => sys::CU_STREAM_WAIT_VALUE_EQ,
            WaitValue::AnyBitSet => sys::CU_STREAM_WAIT_VALUE_AND,
        };

        let driver = driver()?;
        // SAFETY: the flag is the lease's four aligned bytes, which the returned work holds
        // until the device passed the wait.
        let status = unsafe { (driver.stream_wait_value32)(self.raw, address, value, flags) };
        driver.check(status, "cuStreamWaitValue32")?;
        Ok(self.holding(flag))
    }

    /// Work issued on this stream that holds `lease` until the device passed it.
    fn holding(&self, lease: &Lease) -> Event<Recording> {
        let mut recording = Event::recording(self);
        recording.hold(lease.clone());
        recording
    }

    /// Runs `action` on a driver thread after all preceding work on the stream
    /// completes, and before any later work starts.
    ///
    /// The action must not call CUDA and must not block on anything that waits
    /// for this stream: the driver serializes host
    /// functions, and either can deadlock outstanding device work. A host
    /// function captured into a graph would run once per replay, so this
    /// rejects capturing streams. If submission fails, the action is dropped
    /// without running.
    ///
    /// Non-`Send` closures are rejected at compile time because the driver
    /// invokes `action` on a driver-owned thread:
    ///
    /// ```compile_fail,E0277
    /// use std::rc::Rc;
    /// fn submit(stream: &platform::Stream, local: Rc<u32>) {
    ///     let _ = stream.launch_host_fn(move || drop(local));
    /// }
    /// ```
    pub fn launch_host_fn<F>(&self, action: F) -> Result<()>
    where
        F: FnOnce() + Send + 'static,
    {
        /// RAII guard reclaiming the boxed closure if submission fails or unwinds.
        struct PendingHostFn<F>(Option<*mut F>);

        impl<F> PendingHostFn<F> {
            fn as_ptr(&self) -> Handle {
                self.0.map_or(std::ptr::null_mut(), |raw| raw.cast())
            }

            fn disarm(&mut self) {
                self.0 = None;
            }
        }

        impl<F> Drop for PendingHostFn<F> {
            fn drop(&mut self) {
                if let Some(raw) = self.0.take() {
                    // SAFETY: `raw` was allocated with `Box::into_raw` and ownership was not
                    // transferred to the CUDA driver.
                    drop(unsafe { Box::from_raw(raw) });
                }
            }
        }

        unsafe extern "C" fn invoke<F: FnOnce()>(data: Handle) {
            // SAFETY: launch_host_fn transferred exactly one boxed action to
            // this single invocation.
            let action = unsafe { Box::from_raw(data.cast::<F>()) };
            action();
        }

        self.require_eager("cuLaunchHostFunc")?;
        let driver = driver()?;
        let mut pending = PendingHostFn(Some(Box::into_raw(Box::new(action))));

        // SAFETY: the stream is live. On success `disarm` transfers ownership
        // of the boxed action to the driver so `invoke` consumes it exactly once;
        // on failure `PendingHostFn::drop` reclaims the allocation automatically.
        let status = unsafe { (driver.launch_host_func)(self.raw, invoke::<F>, pending.as_ptr()) };
        if status == sys::CUDA_SUCCESS {
            pending.disarm();
        }
        driver.check(status, "cuLaunchHostFunc")
    }
}

/// Creation flags of a [`CudaEvent`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct EventFlags {
    /// Records timestamps for [`CudaEvent::elapsed_ms`]. Timing events cost more
    /// to record.
    pub timing: bool,
    /// During stream capture, records and waits become explicit graph nodes
    /// (`CU_EVENT_RECORD_EXTERNAL` / `CU_EVENT_WAIT_EXTERNAL`), so the
    /// dependency also holds across separately captured graph segments.
    /// Outside capture the same handle uses ordinary flags, as CUDA rejects the
    /// external flags there.
    pub external: bool,
    /// A thread waiting for the event in [`CudaEvent::synchronize`] blocks until it completes
    /// (`CU_EVENT_BLOCKING_SYNC`) instead of spinning or yielding as the context's scheduling
    /// flags choose, so a thread that waits for each of its copies holds no core meanwhile.
    pub blocking: bool,
}

/// One driver event and the context it was created in.
pub(crate) struct EventHandle {
    raw: Handle,
    context: Handle,
    // Keeps `context` alive through destruction of `raw`.
    _retention: Retention,
}

// SAFETY: CUDA event handles may be used from any host thread. The handle is
// shared through Arc so every driver call holds it alive; only Drop destroys it.
unsafe impl Send for EventHandle {}
// SAFETY: as for Send above; shared references only pass the immutable
// handles to thread-safe driver calls.
unsafe impl Sync for EventHandle {}

impl EventHandle {
    pub(crate) fn raw(&self) -> Handle {
        self.raw
    }
}

impl Drop for EventHandle {
    fn drop(&mut self) {
        if crate::reclaim::discarding() {
            return;
        }
        let raw = self.raw as usize;
        let retention = self._retention.clone();
        // Defer `cuEventDestroy_v2` to the reclaimer thread so dropping an event under a caller
        // lock or on a capturing thread never blocks or interacts with active graph capture.
        crate::reclaim::defer(move |_background| {
            let _keep_context = retention;
            if crate::reclaim::discarding() {
                return Ok(());
            }
            let Ok(driver) = driver() else {
                return Ok(());
            };
            // SAFETY: owned and destroyed once while `_keep_context` retains the context.
            driver.check(
                unsafe { (driver.event_destroy)(raw as Handle) },
                "cuEventDestroy_v2",
            )
        });
    }
}

/// A CUDA event that is created lazily, in the context of the stream it is
/// first recorded on.
///
/// An event belongs to one CUDA context, and the worker records the same
/// logical fence on streams of different contexts (the primary contexts of
/// different devices).
/// Recording on a stream of another context replaces the driver event with a
/// new one in that context; waits and queries always observe the most recent
/// record. The event retains the context it was created in, so a fence may
/// outlive the stream that recorded it.
///
/// Queries, waits and drop do not change the calling thread's context.
pub struct CudaEvent {
    flags: EventFlags,
    current: Mutex<Option<Arc<EventHandle>>>,
    /// The memory trace's number of the most recent record's point (0 for none, and in an
    /// untraced process): what a wait or an observation of this event names.
    point: AtomicU64,
}

impl CudaEvent {
    pub fn new(flags: EventFlags) -> Self {
        Self {
            flags,
            current: Mutex::new(None),
            point: AtomicU64::new(0),
        }
    }

    pub fn flags(&self) -> EventFlags {
        self.flags
    }

    pub(crate) fn current(&self) -> Option<Arc<EventHandle>> {
        lock(&self.current).clone()
    }

    fn driver_flags(&self) -> u32 {
        let mut flags = 0;
        if !self.flags.timing {
            flags |= sys::CU_EVENT_DISABLE_TIMING;
        }
        if self.flags.blocking {
            flags |= sys::CU_EVENT_BLOCKING_SYNC;
        }
        flags
    }

    /// Captures the work queued on `stream` so far.
    pub fn record(&self, stream: &Stream) -> Result<()> {
        let driver = driver()?;
        let record_flags = if self.flags.external && stream.capture_status()? != CaptureStatus::None
        {
            sys::CU_EVENT_RECORD_EXTERNAL
        } else {
            0
        };

        let mut current = lock(&self.current);
        let handle = match &mut *current {
            Some(handle) if handle.context == stream.context() => handle,
            slot => {
                let mut raw = std::ptr::null_mut();
                let flags = self.driver_flags();
                in_context(stream.context(), |driver| {
                    // SAFETY: the driver writes an event in the current context.
                    driver.check(
                        unsafe { (driver.event_create)(&mut raw, flags) },
                        "cuEventCreate",
                    )
                })?;
                slot.insert(Arc::new(EventHandle {
                    raw,
                    context: stream.context(),
                    _retention: stream.retention(),
                }))
            }
        };

        driver.check(
            // SAFETY: both the event and the stream are live and share a context.
            unsafe { (driver.event_record_with_flags)(handle.raw, stream.handle(), record_flags) },
            "cuEventRecordWithFlags",
        )?;
        // A record under capture is a node of the graph, not a point of the stream; the lock
        // on `current` orders this point against any other record of the event.
        if crate::trace::wants("record") && stream.capture_status()? == CaptureStatus::None {
            let next = crate::trace::try_record(stream.raw())?;
            let previous = self.point.swap(next, Ordering::AcqRel);
            crate::trace::retire(previous);
        }
        Ok(())
    }

    /// Whether all work captured by the most recent record has completed.
    /// An event that was never recorded is complete. Device faults are errors.
    pub fn query(&self) -> Result<bool> {
        // The point read before the query: a later record is observed by a later query.
        let point = self.point.load(Ordering::Acquire);
        let Some(handle) = self.current() else {
            return Ok(true);
        };
        let driver = driver()?;
        // SAFETY: the handle is live while the Arc is held.
        let status = unsafe { (driver.event_query)(handle.raw) };
        if status == sys::CUDA_ERROR_NOT_READY {
            return Ok(false);
        }
        driver.check(status, "cuEventQuery")?;
        crate::trace::try_observe(point)?;
        Ok(true)
    }

    /// Blocks the calling thread until the most recent record completes.
    pub fn synchronize(&self) -> Result<()> {
        // The point read before the wait: a later record is observed by a later wait.
        let point = self.point.load(Ordering::Acquire);
        let Some(handle) = self.current() else {
            return Ok(());
        };
        let driver = driver()?;
        driver.check(
            // SAFETY: the handle is live while the Arc is held.
            unsafe { driver.event_synchronize(handle.raw) },
            "cuEventSynchronize",
        )?;
        crate::trace::try_observe(point)?;
        Ok(())
    }

    /// Milliseconds between this event's and `end`'s most recent records.
    /// Both must be timing events recorded in the same context; this does not
    /// wait, so it fails with `CUDA_ERROR_NOT_READY` until both completed.
    pub fn elapsed_ms(&self, end: &CudaEvent) -> Result<f32> {
        let start = self.current().ok_or(Error::NotRecorded)?;
        let end = end.current().ok_or(Error::NotRecorded)?;
        let driver = driver()?;
        let mut milliseconds = 0.0;
        driver.check(
            // SAFETY: both handles are live while the Arcs are held; the driver
            // writes one float to the local `milliseconds`.
            unsafe { (driver.event_elapsed_time)(&mut milliseconds, start.raw, end.raw) },
            "cuEventElapsedTime_v2",
        )?;
        Ok(milliseconds)
    }
}

impl Drop for CudaEvent {
    fn drop(&mut self) {
        crate::trace::forget(self.point.load(Ordering::Acquire));
    }
}

/// The address of the 32-bit flag `flag` lends: exactly four bytes, aligned to four.
fn flag_address(flag: &Lease) -> Result<u64> {
    if flag.bytes() != 4 || !flag.address().is_multiple_of(4) {
        return Err(Error::invalid(format!(
            "a 32-bit flag is four aligned bytes, not {} bytes at {:#x}",
            flag.bytes(),
            flag.address()
        )));
    }
    Ok(flag.address())
}

#[cfg(test)]
mod tests {
    use std::sync::mpsc;
    use std::time::Duration;

    use super::*;

    #[test]
    fn an_event_never_recorded_is_complete() -> Result<()> {
        let event = CudaEvent::new(EventFlags::default());
        assert!(event.query()?);
        Ok(())
    }

    /// Reproduces the `platform::quiesce` self-deadlock defect (`HANDOFF.md:283-290`):
    /// - A stream on another GPU (`DeviceId(1)`) must register and unregister without contending
    ///   with or blocking `quiesce(DeviceId(0))`, and dropping the last reference to an unrelated
    ///   stream during `quiesce` can never re-enter the target device's lock.
    /// - Unregistering a stream on the SAME GPU (`DeviceId(0)`) while `quiesce` is recording a
    ///   fence waits until the pin releases (preventing concurrent `cuStreamDestroy`), then
    ///   completes immediately BEFORE the GPU wait phase finishes — never deadlocking.
    #[test]
    fn quiesce_never_deadlocks_on_reentrant_or_cross_device_stream_drops() {
        let scope = StreamScope::new();
        let dev0 = DeviceId(0);
        let dev1 = DeviceId(1);
        let reg0 = scope.inner.device_registry(dev0);
        let reg1 = scope.inner.device_registry(dev1);

        let id0 = reg0.register_raw(0x1000 as Handle, 0xA000 as Handle);
        let id1 = reg1.register_raw(0x2000 as Handle, 0xB000 as Handle);

        let (rec_entered_tx, rec_entered_rx) = mpsc::sync_channel::<()>(1);
        let (rec_release_tx, rec_release_rx) = mpsc::sync_channel::<()>(1);
        let (wait_entered_tx, wait_entered_rx) = mpsc::sync_channel::<()>(1);
        let (wait_release_tx, wait_release_rx) = mpsc::sync_channel::<()>(1);

        let reg0_quiesce = Arc::clone(&reg0);
        let quiesce_thread = std::thread::spawn(move || {
            reg0_quiesce
                .quiesce_with(
                    |pinned| {
                        assert_eq!(pinned.len(), 1);
                        assert_eq!(pinned[0], (id0, 0x1000 as Handle, 0xA000 as Handle));
                        rec_entered_tx.send(()).unwrap();
                        rec_release_rx.recv().unwrap();
                        Ok(pinned.len())
                    },
                    |count| {
                        assert_eq!(count, 1);
                        wait_entered_tx.send(()).unwrap();
                        wait_release_rx.recv().unwrap();
                        Ok(())
                    },
                )
                .unwrap()
        });

        // Wait until `quiesce` on `dev0` has pinned `id0` and entered the record callback.
        rec_entered_rx
            .recv_timeout(Duration::from_secs(2))
            .expect("dev0 quiesce must enter record phase");

        // Unrelated GPU (`dev1`) unregisters and re-registers immediately with zero lock contention
        // against `dev0`.
        reg1.unregister(id1);
        let id1_next = reg1.register_raw(0x2100 as Handle, 0xB000 as Handle);
        reg1.unregister(id1_next);

        // Concurrent drop of `id0` on `dev0` blocks while `id0` is pinned for event recording,
        // preventing use-after-free on `raw`.
        let reg0_drop = Arc::clone(&reg0);
        let (drop_started_tx, drop_started_rx) = mpsc::sync_channel::<()>(1);
        let (drop_done_tx, drop_done_rx) = mpsc::sync_channel::<()>(1);
        let drop_thread = std::thread::spawn(move || {
            drop_started_tx.send(()).unwrap();
            reg0_drop.unregister(id0);
            drop_done_tx.send(()).unwrap();
        });
        drop_started_rx.recv().unwrap();
        assert_eq!(
            drop_done_rx.recv_timeout(Duration::from_millis(20)),
            Err(mpsc::RecvTimeoutError::Timeout),
            "unregister must wait while a quiesce scan holds a pin on the stream"
        );

        // Once the record phase completes, `PinGuard` drops BEFORE `wait` runs, so `unregister`
        // completes immediately even while `quiesce` is still blocked in the GPU wait phase.
        rec_release_tx.send(()).unwrap();
        wait_entered_rx
            .recv_timeout(Duration::from_secs(2))
            .expect("quiesce must proceed into wait phase");
        drop_done_rx
            .recv_timeout(Duration::from_secs(2))
            .expect("unregister must unblock as soon as event recording finishes, before wait");
        drop_thread.join().unwrap();

        // Finish GPU wait phase and verify `dev0` now has no registered streams left.
        wait_release_tx.send(()).unwrap();
        let quiet = quiesce_thread.join().unwrap();
        assert_eq!(quiet.device(), dev0);
        assert!(lock(&reg0.state).is_empty());
    }

    /// Reproduces the cross-epoch quiesce isolation requirement (`HANDOFF.md:238-245`):
    /// two epochs sharing the same GPU (`DeviceId(0)`) own independent [`StreamScope`]s so
    /// quiescing a retiring epoch observes ONLY its own streams and never waits on a co-resident
    /// serving epoch's streams.
    #[test]
    fn stream_scope_isolates_quiesce_and_thread_binding_per_epoch_on_same_gpu() {
        crate::background::run(crate::Admission::Immediate, |background| {
            let dev0 = DeviceId(0);
            let epoch_a = StreamScope::new();
            let epoch_b = StreamScope::new();

            let reg_a = epoch_a.inner.device_registry(dev0);
            let reg_b = epoch_b.inner.device_registry(dev0);

            let stream_a = reg_a.register_raw(0x1111 as Handle, 0xAAAA as Handle);
            let stream_b = reg_b.register_raw(0x2222 as Handle, 0xBBBB as Handle);

            // Nested `StreamScope::enter` binds and restores thread-local scope cleanly.
            assert!(current_stream_scope().is_none());
            {
                let _guard_a = epoch_a.enter();
                assert!(Arc::ptr_eq(
                    &current_stream_scope().unwrap().inner,
                    &epoch_a.inner
                ));
                {
                    let _guard_b = epoch_b.enter();
                    assert!(Arc::ptr_eq(
                        &current_stream_scope().unwrap().inner,
                        &epoch_b.inner
                    ));
                }
                assert!(Arc::ptr_eq(
                    &current_stream_scope().unwrap().inner,
                    &epoch_a.inner
                ));
            }
            assert!(current_stream_scope().is_none());

            // Quiescing epoch A on `dev0` sees ONLY `stream_a` and never touches `stream_b`, even
            // while `epoch_b` has an active pinned stream on the exact same `DeviceId(0)`.
            let mut seen_a = Vec::new();
            reg_a
                .quiesce_with(
                    |pinned| {
                        seen_a.extend_from_slice(pinned);
                        Ok(())
                    },
                    |()| Ok(()),
                )
                .unwrap();
            assert_eq!(seen_a, vec![(stream_a, 0x1111 as Handle, 0xAAAA as Handle)]);

            let mut seen_b = Vec::new();
            reg_b
                .quiesce_with(
                    |pinned| {
                        seen_b.extend_from_slice(pinned);
                        Ok(())
                    },
                    |()| Ok(()),
                )
                .unwrap();
            assert_eq!(seen_b, vec![(stream_b, 0x2222 as Handle, 0xBBBB as Handle)]);

            // Unregistering epoch A's stream leaves epoch B untouched, and `epoch_a.quiesce(dev0)`
            // returns `Quiet` immediately with zero driver calls.
            reg_a.unregister(stream_a);
            assert_eq!(epoch_a.quiesce(background, dev0).unwrap().device(), dev0);
            assert_eq!(lock(&reg_b.state).len(), 1);
            reg_b.unregister(stream_b);
        })
    }

    /// Verifies that an error inside the `record` callback releases all stream pins via
    /// [`PinGuard`] so subsequent `unregister` never hangs.
    #[test]
    fn quiesce_error_releases_stream_pins_for_unregister() {
        let scope = StreamScope::new();
        let dev0 = DeviceId(0);
        let reg0 = scope.inner.device_registry(dev0);
        let id = reg0.register_raw(0x3000 as Handle, 0xC000 as Handle);

        let err = reg0
            .quiesce_with(
                |_| Err::<(), _>(Error::invalid("simulated record failure")),
                |()| Ok(()),
            )
            .unwrap_err();
        assert!(matches!(err, Error::InvalidArgument(_)));

        // If `PinGuard` leaked `pin_count`, this call would deadlock permanently.
        reg0.unregister(id);
        assert!(lock(&reg0.state).is_empty());
    }

    #[test]
    fn fence_isolates_scopes_and_returns_empty_without_driver_when_no_streams_registered() {
        let dev0 = DeviceId(0);
        let epoch_a = StreamScope::new();
        let epoch_b = StreamScope::new();

        // Register a stream on `epoch_b` only; `epoch_a.fence(dev0)` must not touch `epoch_b` or
        // call into CUDA.
        let reg_b = epoch_b.inner.device_registry(dev0);
        let stream_b = reg_b.register_raw(0x4444 as Handle, 0xDDDD as Handle);

        let fence_a = epoch_a
            .fence_streams(dev0)
            .expect("empty scope fence succeeds");
        assert!(fence_a.holds_nothing());

        {
            let _guard = epoch_a.enter();
            let active = fence_streams(dev0).expect("active empty scope fence succeeds");
            assert!(active.holds_nothing());
        }

        // `record_with` releases pins immediately before returning so concurrent unregistration
        // never blocks behind an off-thread wait.
        let seen = reg_b
            .record_with(|pinned| Ok(pinned.to_vec()), Vec::new)
            .unwrap();
        assert_eq!(seen, vec![(stream_b, 0x4444 as Handle, 0xDDDD as Handle)]);
        reg_b.unregister(stream_b);
        assert!(lock(&reg_b.state).is_empty());
    }
}

/// One position of one stream: an event created for it and recorded once, behind everything
/// queued on the stream when it was made. It covers exactly that work: unlike an [`Event`], which
/// a later record moves, a point never names other work than the work it was recorded behind.
///
/// The host learns that the device passed it only by observing it ([`Point::wait`],
/// [`Point::poll`]), which alone make an [`Observed`].
pub struct Point {
    /// Shared only with [`Watch`]es, which wait for it and never record it again.
    event: std::sync::Arc<CudaEvent>,
    /// Device whose stream recorded this point.
    device: DeviceId,
}

/// A handle that waits for a [`Point`] from another thread or value: it observes the point's
/// record and can never record the event again, so it names exactly the work the point covers.
/// Waiting through it makes no [`Observed`]: only the point's owner states an observation.
#[derive(Clone)]
pub struct Watch(std::sync::Arc<CudaEvent>);

impl std::fmt::Debug for Watch {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.debug_struct("Watch").finish_non_exhaustive()
    }
}

impl Watch {
    /// Blocks until the device passed the point.
    ///
    /// # Errors
    ///
    /// A device fault, which the driver reports for the work the point covers.
    pub fn synchronize(&self) -> Result<()> {
        self.0.synchronize()
    }

    /// Whether the device passed the point.
    ///
    /// # Errors
    ///
    /// A device fault, as [`Watch::synchronize`].
    pub fn query(&self) -> Result<bool> {
        self.0.query()
    }
}

impl std::fmt::Debug for Point {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.debug_struct("Point").finish_non_exhaustive()
    }
}

/// The host's observation that the device passed a [`Point`]: every use queued on its stream
/// before the point ended. Only a point's [`Point::wait`] or [`Point::poll`] makes one.
#[derive(Debug)]
pub struct Observed(Point);

impl Observed {
    /// The point observed.
    pub fn point(&self) -> &Point {
        &self.0
    }
}

impl Point {
    /// A point recorded on `stream` behind the work queued on it so far.
    ///
    /// # Errors
    ///
    /// The driver's refusal to create or record the event, such as on a stream whose context
    /// faulted.
    pub fn record(stream: &Stream) -> Result<Self> {
        let event = CudaEvent::new(EventFlags::default());
        event.record(stream)?;
        Ok(Self {
            event: std::sync::Arc::new(event),
            device: stream.device(),
        })
    }

    /// Device whose stream recorded this point.
    pub(crate) fn device(&self) -> DeviceId {
        self.device
    }

    /// A handle that waits for this point elsewhere ([`Watch`]).
    pub fn watch(&self) -> Watch {
        Watch(std::sync::Arc::clone(&self.event))
    }

    /// A point recorded on `stream` behind the work queued on it so far, whose wait blocks the
    /// waiting thread rather than spinning on it: for a thread that waits for long copies.
    ///
    /// # Errors
    ///
    /// As [`Point::record`].
    pub fn record_blocking(stream: &Stream) -> Result<Self> {
        let event = CudaEvent::new(EventFlags {
            blocking: true,
            ..EventFlags::default()
        });
        event.record(stream)?;
        Ok(Self {
            event: std::sync::Arc::new(event),
            device: stream.device(),
        })
    }

    /// Blocks until the device passed the point, and returns the observation.
    ///
    /// # Errors
    ///
    /// A device fault, which the driver reports for the work the point covers.
    pub fn wait(self) -> Result<Observed> {
        self.event.synchronize()?;
        Ok(Observed(self))
    }

    /// The observation when the device passed the point; the point again when it has not.
    ///
    /// # Errors
    ///
    /// A device fault, which the driver reports for the work the point covers.
    pub fn poll(self) -> Result<std::result::Result<Observed, Self>> {
        match self.event.query()? {
            true => Ok(Ok(Observed(self))),
            false => Ok(Err(self)),
        }
    }
}
