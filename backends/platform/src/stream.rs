//! Streams, capture status and host functions.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use crate::driver::{
    CU_DEV_RESOURCE_TYPE_SM, CU_GREEN_CTX_DEFAULT_STREAM, ContextScope, CuDevResource, Handle,
    driver, in_context,
};
use crate::sys::cuda as sys;
use crate::{
    DeviceGuard, DeviceId, Error, Event, Lease, MemoryInfo, PrimaryContext, Recording, Result, lock,
};

/// Target SM count for the process-local background CUDA Green Context partition used by
/// non-capture background compute (e.g. co-resident weight conversion waves). Aligned upward to
/// the device's `smCoscheduledAlignment` (`8` SMs on Hopper/Blackwell).
const BACKGROUND_GREEN_CTX_TARGET_SMS: u32 = 8;

/// An owned CUDA Green Context (`CUgreenCtx`) carving a small SM partition for pure non-capture
/// background kernels on one device.
///
/// Destroyed via `cuGreenCtxDestroy` when its last `Arc` drops (including during the reset hook
/// run before `PrimaryContext::reset_all`).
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
        if let Ok(driver) = driver()
            && let Some(api) = &driver.green_ctx
        {
            let _gate = crate::driver_gate::enter_driver_op("cuGreenCtxDestroy");
            // SAFETY: `self.raw` was created by `cuGreenCtxCreate` and is destroyed once here
            // after every stream referencing this `Arc<GreenContext>` has been destroyed, while
            // `self.primary` keeps the device's primary context alive.
            let _ = unsafe { (api.green_ctx_destroy)(self.raw) };
        }
    }
}

/// Computes the aligned background SM partition request (`minCount`) from a device's
/// `CUdevSmResource` metadata (`smCount`, `minSmPartitionSize`, `smCoscheduledAlignment`).
///
/// Returns `None` when the device lacks enough SMs to carve an isolated background partition
/// while leaving at least half the GPU available for live serving.
pub(crate) const fn background_green_ctx_sm_count(
    total_sms: u32,
    min_partition: u32,
    alignment: u32,
    target_sms: u32,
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
    let desired = if target_sms > floor {
        target_sms
    } else {
        floor
    };
    let rem = desired % step;
    let aligned = if rem == 0 {
        desired
    } else {
        match desired.checked_add(step - rem) {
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

/// Cached per-device background `8-SM` Green Context (`Some(None)` caches graceful fallback when
/// the driver or GPU does not support Green Context SM partitioning).
static BACKGROUND_GREEN_CTX: std::sync::LazyLock<
    Mutex<std::collections::HashMap<DeviceId, Option<Arc<GreenContext>>>>,
> = std::sync::LazyLock::new(|| {
    crate::context::on_reset(clear_background_green_ctxs);
    Mutex::default()
});

/// Drops every cached background Green Context before `PrimaryContext::reset_all` resets devices.
fn clear_background_green_ctxs() {
    let drained: Vec<_> = lock(&BACKGROUND_GREEN_CTX)
        .drain()
        .filter_map(|(_, ctx)| ctx)
        .collect();
    drop(drained);
}

/// Resolves or creates the cached `8-SM` background Green Context for `device`, returning
/// `Ok(None)` when the driver or GPU does not support Green Context SM partitioning.
fn background_green_context(device: DeviceId) -> Result<Option<Arc<GreenContext>>> {
    if let Some(cached) = lock(&BACKGROUND_GREEN_CTX).get(&device) {
        return Ok(cached.clone());
    }

    let driver = driver()?;
    let Some(api) = &driver.green_ctx else {
        lock(&BACKGROUND_GREEN_CTX).insert(device, None);
        return Ok(None);
    };

    let primary = PrimaryContext::retain(device)?;
    let dev_handle = device.handle()?;
    let created = (|| -> Option<Arc<GreenContext>> {
        let _gate = crate::driver_gate::enter_driver_op("cuGreenCtxCreate");

        let mut sm_res = CuDevResource::default();
        // SAFETY: `dev_handle` is valid and `sm_res` matches CUDA 13.0 `CUdevResource_v1`.
        let status = unsafe {
            (api.device_get_dev_resource)(dev_handle, &mut sm_res, CU_DEV_RESOURCE_TYPE_SM)
        };
        if status != sys::CUDA_SUCCESS {
            return None;
        }

        let requested = background_green_ctx_sm_count(
            sm_res.sm.sm_count,
            sm_res.sm.min_sm_partition_size,
            sm_res.sm.sm_coscheduled_alignment,
            BACKGROUND_GREEN_CTX_TARGET_SMS,
        )?;

        let mut bg_res = CuDevResource::default();
        let mut nb_groups: u32 = 1;
        // SAFETY: `bg_res` holds one output `CUdevResource`, `nb_groups == 1`, `sm_res` is
        // initialized from `cuDeviceGetDevResource`, and `remaining` is null (unused).
        let status = unsafe {
            (api.dev_sm_resource_split_by_count)(
                &mut bg_res,
                &mut nb_groups,
                &sm_res,
                std::ptr::null_mut(),
                0,
                requested,
            )
        };
        if status != sys::CUDA_SUCCESS || nb_groups == 0 || bg_res.sm.sm_count == 0 {
            return None;
        }

        let mut desc: Handle = std::ptr::null_mut();
        // SAFETY: `bg_res` is one valid `CUdevResource` produced by `cuDevSmResourceSplitByCount`.
        let status = unsafe { (api.dev_resource_generate_desc)(&mut desc, &mut bg_res, 1) };
        if status != sys::CUDA_SUCCESS || desc.is_null() {
            return None;
        }

        let mut raw: Handle = std::ptr::null_mut();
        // SAFETY: `desc` was generated above and `CU_GREEN_CTX_DEFAULT_STREAM` is required.
        let status = unsafe {
            (api.green_ctx_create)(&mut raw, desc, dev_handle, CU_GREEN_CTX_DEFAULT_STREAM)
        };
        if status != sys::CUDA_SUCCESS || raw.is_null() {
            return None;
        }

        Some(Arc::new(GreenContext {
            raw,
            sm_count: bg_res.sm.sm_count,
            primary,
        }))
    })();

    let mut table = lock(&BACKGROUND_GREEN_CTX);
    let entry = table.entry(device).or_insert_with(|| created.clone());
    Ok(entry.clone())
}

/// What keeps a stream's (and its events') CUDA context alive.
#[derive(Clone)]
pub(crate) enum Retention {
    Primary { _context: PrimaryContext },
    Green { green: Arc<GreenContext> },
}

impl Retention {
    pub(crate) fn primary_raw(&self) -> Handle {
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

/// A driver stream this process created, destroyed on drop, or kept for reuse when it was made
/// by [`Stream::with_priority`].
struct OwnedStream {
    raw: Handle,
    /// Keeps the stream's context alive until the stream is destroyed.
    _retention: Retention,
    /// The device and the priority the stream was asked for, when its drop keeps it in the
    /// process's idle streams ([`IDLE`]) rather than destroying it.
    reuse: Option<(DeviceId, i32)>,
}

/// A created stream no handle holds, kept for the next [`Stream::with_priority`] of its device
/// and priority: `cuStreamCreateWithPriority` takes the driver's resource-manager lock, which a
/// thread of a serving process must not wait for, so a stream once made beside serving is reused
/// rather than made again ([`Stream::reserve`] makes them ahead).
struct Idle {
    raw: Handle,
    retention: Retention,
}

// SAFETY: as for `OwnedStream`: an idle stream is only handed to the next owner.
unsafe impl Send for Idle {}

/// Default per-(device, priority) ceiling on retained idle streams when
/// [`Stream::reserve`] has not requested a higher floor.
const DEFAULT_IDLE_LIMIT: usize = 64;

/// Idle streams cached for a single `(DeviceId, priority)` key together with
/// that key's retention ceiling.
struct IdleBucket<T> {
    streams: Vec<T>,
    limit: usize,
}

impl<T> Default for IdleBucket<T> {
    fn default() -> Self {
        Self {
            streams: Vec::new(),
            limit: DEFAULT_IDLE_LIMIT,
        }
    }
}

/// Bounded per-(device, priority) idle pool for reusable driver streams.
struct IdlePool<T> {
    buckets: std::collections::HashMap<(DeviceId, i32), IdleBucket<T>>,
}

impl<T> Default for IdlePool<T> {
    fn default() -> Self {
        Self {
            buckets: std::collections::HashMap::new(),
        }
    }
}

impl<T> IdlePool<T> {
    fn pop(&mut self, key: (DeviceId, i32)) -> Option<T> {
        self.buckets
            .get_mut(&key)
            .and_then(|bucket| bucket.streams.pop())
    }

    /// Retains a stream created by `make` when `key`'s bucket has room below
    /// its limit; returns `false` without invoking `make` when the bucket is
    /// full so the caller destroys the excess stream immediately.
    fn try_push(&mut self, key: (DeviceId, i32), make: impl FnOnce() -> T) -> bool {
        let bucket = self.buckets.entry(key).or_default();
        if bucket.streams.len() < bucket.limit {
            bucket.streams.push(make());
            true
        } else {
            false
        }
    }

    /// Ensures `key`'s bucket can hold at least `floor` idle streams so
    /// streams created by [`Stream::reserve`] are never dropped on return.
    fn raise_limit(&mut self, key: (DeviceId, i32), floor: usize) {
        let bucket = self.buckets.entry(key).or_default();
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

/// The process's idle streams by device and asked priority ([`Idle`]). A stream kept here may
/// still have work queued from its last owner: the next owner's work follows it, as work on one
/// stream does.
static IDLE: std::sync::LazyLock<Mutex<IdlePool<Idle>>> = std::sync::LazyLock::new(|| {
    crate::context::on_reset(clear_idle);
    Mutex::default()
});

/// One stream this process created and has not destroyed: its device, its handle and the
/// retention of its context, by which [`quiesce`] records a point on it.
struct Created {
    device: DeviceId,
    raw: Handle,
    retention: Retention,
}

// SAFETY: as for `Stream`: the handle is only passed to thread-safe driver calls (an event
// record) while the registry's lock keeps its stream from being destroyed.
unsafe impl Send for Created {}

/// Every stream this process created and has not destroyed, idle ones included: the streams any
/// device work of the process was issued on, which [`quiesce`] observes. A stream is entered when
/// it is created and leaves when it is destroyed, under this lock, so a point is never recorded
/// on a destroyed stream.
static CREATED: Mutex<Vec<Created>> = Mutex::new(Vec::new());

/// Enters a stream the process just created into [`CREATED`].
fn created(device: DeviceId, raw: Handle, retention: &Retention) {
    lock(&CREATED).push(Created {
        device,
        raw,
        retention: retention.clone(),
    });
}

/// Destroys `raw`, a stream this process created, and takes it out of [`CREATED`].
fn destroy(raw: Handle) {
    let mut created = lock(&CREATED);
    created.retain(|stream| stream.raw != raw);
    if let Ok(driver) = driver() {
        // SAFETY: the stream was created by this process and is destroyed once, here, while
        // its context's retention is alive. The driver defers physical release until its queued
        // work completes.
        let _ = unsafe { (driver.stream_destroy)(raw) };
    }
}

/// The observation that a device ran every use it was given: every stream of the device this
/// process created was passed by the device up to a point recorded on it ([`quiesce`]). Only
/// [`quiesce`] makes one, so code outside this crate cannot state that a device is quiet without
/// observing it:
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

/// Observes that `device` ran every use issued to it so far: a point is recorded on every stream
/// of the device this process created, and each is waited for. A stream that is capturing runs
/// nothing on the device (its uses run when the graph is replayed on another stream), so it is
/// left out. The caller issues nothing new to the device while it relies on the observation:
/// what [`crate::Pending`] work the device holds ended, and a remap of the device's regions
/// (`regions`) may replace their backing.
///
/// Work issued on a stream another library created and that no stream of this process waits for
/// is not observed: the process's device work is issued on its own streams, and a library's
/// stream it joins through a point of one of them.
///
/// # Errors
///
/// A device fault reported for a point: whether the device ran the work is then unknown, and no
/// observation is made.
pub fn quiesce(device: DeviceId) -> Result<Quiet> {
    let points = {
        let created = lock(&CREATED);
        let mut points = Vec::new();
        for stream in created.iter().filter(|stream| stream.device == device) {
            let view = Stream {
                raw: stream.raw,
                device,
                context: stream.retention.primary_raw(),
                retention: stream.retention.clone(),
                _created: None,
            };
            if view.capture_status()? != CaptureStatus::None {
                continue;
            }
            points.push(Point::record_blocking(&view)?);
        }
        points
    };
    for point in points {
        point.wait()?;
    }
    Ok(Quiet { device })
}

/// Removes every idle stream cached in [`IDLE`], releasing their retained
/// primary contexts. When called outside process teardown (when
/// [`crate::reclaim::discarding`] is `false`), each removed stream is also
/// destroyed through the driver while its context retention is still alive.
fn clear_idle() {
    let drained = lock(&IDLE).drain_all();
    if crate::reclaim::discarding() {
        return;
    }
    for idle in drained {
        // `idle.raw` was created by this process and removed from `IDLE`; `idle.retention`
        // keeps its primary context alive while it is destroyed.
        destroy(idle.raw);
    }
}

#[cfg(test)]
mod idle_pool_tests {
    use super::{DEFAULT_IDLE_LIMIT, IdlePool};
    use crate::DeviceId;

    #[test]
    fn idle_pool_enforces_default_limit_and_reuses_entries() {
        let mut pool = IdlePool::<usize>::default();
        let key = (DeviceId(0), 0);
        let mut created = 0usize;

        for i in 0..(DEFAULT_IDLE_LIMIT + 5) {
            let kept = pool.try_push(key, || {
                created += 1;
                i
            });
            assert_eq!(kept, i < DEFAULT_IDLE_LIMIT);
        }
        assert_eq!(created, DEFAULT_IDLE_LIMIT);
        assert_eq!(pool.pop(key), Some(DEFAULT_IDLE_LIMIT - 1));
        assert!(pool.try_push(key, || 999));
        assert!(!pool.try_push(key, || 1000));
    }

    #[test]
    fn idle_pool_raise_limit_honors_higher_reservation_monotonically() {
        let mut pool = IdlePool::<usize>::default();
        let key = (DeviceId(1), -1);
        let reserved = DEFAULT_IDLE_LIMIT + 16;

        pool.raise_limit(key, reserved);
        pool.raise_limit(key, 4);

        for i in 0..reserved {
            assert!(pool.try_push(key, || i));
        }
        assert!(!pool.try_push(key, || reserved));
    }

    #[test]
    fn idle_pool_drain_all_clears_every_bucket() {
        let mut pool = IdlePool::<usize>::default();
        let k0 = (DeviceId(0), 0);
        let k1 = (DeviceId(1), -1);

        assert!(pool.try_push(k0, || 10));
        assert!(pool.try_push(k0, || 11));
        assert!(pool.try_push(k1, || 20));

        let mut drained = pool.drain_all();
        drained.sort_unstable();
        assert_eq!(drained, vec![10, 11, 20]);
        assert_eq!(pool.pop(k0), None);
        assert_eq!(pool.pop(k1), None);
    }

    #[test]
    fn serving_priority_for_range_preserves_three_tier_hierarchy() {
        use super::serving_priority_for_range;

        // GB200 / Hopper 6-level range `[-5, 0]`: side=-5 < serving=-4 < least=0.
        let gb200 = serving_priority_for_range(0, -5);
        assert_eq!(gb200, -4);
        assert!(-5 < gb200 && gb200 < 0);

        // 3-level range `[-2, 0]`: side=-2 < serving=-1 < least=0.
        let three = serving_priority_for_range(0, -2);
        assert_eq!(three, -1);
        assert!(-2 < three && three < 0);

        // 2-level range `[-1, 0]`: serving collapses to greatest (-1), still strictly above least (0).
        let two = serving_priority_for_range(0, -1);
        assert_eq!(two, -1);
        assert!(two < 0);

        // 1-level range `[0, 0]`: degrades cleanly to 0.
        assert_eq!(serving_priority_for_range(0, 0), 0);
    }

    #[test]
    fn background_green_ctx_sm_count_aligns_and_guards_serving_capacity() {
        use super::background_green_ctx_sm_count;

        // GB200 (148 SMs, min=8, align=8) and H100 (132 SMs, min=8, align=8).
        assert_eq!(background_green_ctx_sm_count(148, 8, 8, 8), Some(8));
        assert_eq!(background_green_ctx_sm_count(132, 8, 8, 8), Some(8));
        // A100 (108 SMs, min=4, align=2).
        assert_eq!(background_green_ctx_sm_count(108, 4, 2, 8), Some(8));
        // Unaligned request rounds up to coscheduling alignment.
        assert_eq!(background_green_ctx_sm_count(148, 8, 8, 6), Some(8));
        assert_eq!(background_green_ctx_sm_count(148, 8, 8, 10), Some(16));
        // Tiny devices where 8 SMs exceeds half the GPU decline partitioning cleanly.
        assert_eq!(background_green_ctx_sm_count(12, 8, 8, 8), None);
        assert_eq!(background_green_ctx_sm_count(0, 8, 8, 8), None);
    }

    #[test]
    fn green_ctx_dev_resource_abi_matches_cuda_13() {
        use crate::driver::{CuDevResource, CuDevSmResource};

        assert_eq!(std::mem::size_of::<CuDevSmResource>(), 12);
        assert_eq!(std::mem::align_of::<CuDevSmResource>(), 4);
        assert_eq!(std::mem::size_of::<CuDevResource>(), 144);
        assert_eq!(std::mem::align_of::<CuDevResource>(), 4);
        assert_eq!(std::mem::offset_of!(CuDevResource, kind), 0);
        assert_eq!(std::mem::offset_of!(CuDevResource, sm), 96);
    }
}

// SAFETY: as for `Stream`; the driver accepts `cuStreamDestroy` from any host
// thread.
unsafe impl Send for OwnedStream {}
// SAFETY: as for Send above; nothing reads the handle through a shared
// reference, and only Drop passes it to the driver.
unsafe impl Sync for OwnedStream {}

impl OwnedStream {
    fn new(raw: Handle, retention: &Retention) -> Option<Arc<Self>> {
        Some(Arc::new(Self {
            raw,
            _retention: retention.clone(),
            reuse: None,
        }))
    }

    /// A stream whose drop keeps it for reuse as a stream of `device` asked at `priority`.
    fn reused(raw: Handle, retention: &Retention, reuse: (DeviceId, i32)) -> Option<Arc<Self>> {
        Some(Arc::new(Self {
            raw,
            _retention: retention.clone(),
            reuse: Some(reuse),
        }))
    }
}

impl Drop for OwnedStream {
    fn drop(&mut self) {
        if crate::reclaim::discarding() {
            return;
        }
        if let Some(key) = self.reuse
            && lock(&IDLE).try_push(key, || Idle {
                raw: self.raw,
                retention: self._retention.clone(),
            })
        {
            return;
        }
        destroy(self.raw);
    }
}

/// Chooses the live-serving CUDA stream priority from `cuCtxGetStreamPriorityRange(least, greatest)`
/// bounds (numerically lower means higher scheduling priority).
///
/// Leaves `greatest` (e.g. `-5` on Blackwell/Hopper) for critical collective side streams and
/// places live serving compute at `greatest + 1` (e.g. `-4`), strictly above `least` (`0`) where
/// background capture, weight derivation, KV offload, and sanitizer streams run. On 2-level
/// devices (`least - greatest == 1`) this collapses to `greatest`; on 1-level devices to `least`.
pub(crate) const fn serving_priority_for_range(least: i32, greatest: i32) -> i32 {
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

impl Stream {
    /// Creates a non-blocking stream of default priority in `device`'s
    /// primary context, kept idle for the next when its last handle drops
    /// ([`Self::with_priority`]; [`Self::transient`] for one that is not).
    pub fn new(device: DeviceId) -> Result<Self> {
        Self::with_priority(device, 0)
    }

    /// Creates a non-blocking stream with a CUDA priority (lower is higher
    /// priority; the driver clamps values outside the device's range), or takes
    /// one an earlier stream of the same device and priority left idle ([`Idle`]):
    /// its last handle's drop keeps it for the next.
    pub fn with_priority(device: DeviceId, priority: i32) -> Result<Self> {
        let idle = lock(&IDLE).pop((device, priority));
        if let Some(Idle { raw, retention }) = idle {
            let context = retention.primary_raw();
            return Ok(Self {
                raw,
                device,
                context,
                _created: OwnedStream::reused(raw, &retention, (device, priority)),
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
        created(device, raw, &retention);
        Ok(Self {
            raw,
            device,
            context: context_handle,
            _created: OwnedStream::reused(raw, &retention, (device, priority)),
            retention,
        })
    }

    /// Creates a non-blocking stream of `device`'s primary context at the default priority that
    /// is destroyed with its last handle, never kept idle for a later stream: the stream's
    /// retention of the context ends with it. A process that holds a GPU's context only while it
    /// has work there (the Transfer Server, `storage_server::transfer::contexts`) makes its
    /// streams so; a stream kept idle ([`Self::with_priority`]) would keep the context, and its
    /// device storage, for the rest of the process.
    ///
    /// # Errors
    ///
    /// When the context cannot be retained or the stream cannot be created.
    pub fn transient(device: DeviceId) -> Result<Self> {
        let context = PrimaryContext::retain(device)?;
        let mut raw = std::ptr::null_mut();
        in_context(context.raw(), |driver| {
            // SAFETY: the driver writes a stream handle in the current context.
            driver.check(
                unsafe {
                    (driver.stream_create_with_priority)(&mut raw, sys::CU_STREAM_NON_BLOCKING, 0)
                },
                "cuStreamCreateWithPriority",
            )
        })?;

        let context_handle = context.raw();
        let retention = Retention::Primary { _context: context };
        created(device, raw, &retention);
        Ok(Self {
            raw,
            device,
            context: context_handle,
            _created: OwnedStream::new(raw, &retention),
            retention,
        })
    }

    /// Makes `count` streams of `device` at `priority` and leaves them idle for later
    /// [`Stream::with_priority`] calls: what a process makes at its start, before it serves, so
    /// that the streams later work beside serving makes and releases are reused, never made.
    ///
    /// # Errors
    ///
    /// When a stream cannot be created.
    pub fn reserve(device: DeviceId, priority: i32, count: usize) -> Result<()> {
        lock(&IDLE).raise_limit((device, priority), count);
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
    /// least three priority levels (e.g. `-4` on GB200's `[-5, 0]` range).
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

    /// Creates a non-blocking stream of the greatest priority `device`'s
    /// primary context offers (the numerically lowest of
    /// `cuCtxGetStreamPriorityRange`): work queued on it is scheduled ahead of
    /// every other stream's pending work, as a short control operation beside
    /// long-running computation needs.
    pub fn with_greatest_priority(device: DeviceId) -> Result<Self> {
        let (_, greatest) = Self::priority_range(device)?;
        Self::with_priority(device, greatest)
    }

    /// Creates a non-blocking stream of the least priority `device`'s primary
    /// context offers (the numerically highest of
    /// `cuCtxGetStreamPriorityRange`): work queued on it yields GPU scheduling
    /// slots to higher-priority serving work, as a colocated sanitizer needs.
    pub fn with_least_priority(device: DeviceId) -> Result<Self> {
        let (least, _) = Self::priority_range(device)?;
        Self::with_priority(device, least)
    }

    /// Creates a non-blocking, least-priority stream inside a dedicated `8-SM` background CUDA
    /// Green Context on `device` for pure non-capture background compute (such as co-resident
    /// weight conversion waves). Gracefully falls back to [`Self::with_least_priority`] when the
    /// driver or GPU does not support Green Context SM partitioning.
    ///
    /// Streams returned by this method must never be used for CUDA graph capture
    /// (`Capture::begin` rejects them so serving graphs cannot be bound to an 8-SM partition).
    ///
    /// # Errors
    ///
    /// When the device's priority range cannot be queried or stream creation fails.
    pub fn with_background_green_context(device: DeviceId) -> Result<Self> {
        let (least, _) = Self::priority_range(device)?;
        if let Some(green) = background_green_context(device)?
            && let Ok(driver) = driver()
            && let Some(api) = &driver.green_ctx
        {
            let mut raw = std::ptr::null_mut();
            // SAFETY: `green.raw` is a live `CUgreenCtx` retained by `green` and
            // `CU_STREAM_NON_BLOCKING` is required by `cuGreenCtxStreamCreate`.
            let status = unsafe {
                (api.green_ctx_stream_create)(
                    &mut raw,
                    green.raw,
                    sys::CU_STREAM_NON_BLOCKING,
                    least,
                )
            };
            if status == sys::CUDA_SUCCESS && !raw.is_null() {
                let context = green.primary.raw();
                let retention = Retention::Green { green };
                created(device, raw, &retention);
                return Ok(Self {
                    raw,
                    device,
                    context,
                    _created: OwnedStream::new(raw, &retention),
                    retention,
                });
            }
        }
        Self::with_priority(device, least)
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
        let mut raw = std::ptr::null_mut();
        match &self.retention {
            Retention::Green { green, .. } => {
                let driver = driver()?;
                let api = driver.green_ctx.as_ref().ok_or_else(|| {
                    Error::invalid("Green Context driver symbols unavailable while forking stream")
                })?;
                driver.check(
                    // SAFETY: `green.raw` is live and `CU_STREAM_NON_BLOCKING` is required.
                    unsafe {
                        (api.green_ctx_stream_create)(
                            &mut raw,
                            green.raw,
                            sys::CU_STREAM_NON_BLOCKING,
                            priority,
                        )
                    },
                    "cuGreenCtxStreamCreate",
                )?;
            }
            Retention::Primary { .. } => {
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
            }
        }

        created(self.device, raw, &self.retention);
        Ok(Self {
            raw,
            device: self.device,
            context: self.context,
            _created: OwnedStream::new(raw, &self.retention),
            retention: self.retention.clone(),
        })
    }

    /// The `CUstream` handle, as passed to `torch.cuda.ExternalStream`.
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

    pub(crate) fn retention(&self) -> Retention {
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

    /// Blocks the calling thread until all work queued on the stream completes.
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

/// Creation flags of an [`Event`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct EventFlags {
    /// Records timestamps for [`Event::elapsed_ms`]. Timing events cost more
    /// to record.
    pub timing: bool,
    /// During stream capture, records and waits become explicit graph nodes
    /// (`CU_EVENT_RECORD_EXTERNAL` / `CU_EVENT_WAIT_EXTERNAL`), so the
    /// dependency also holds across separately captured graph segments.
    /// Outside capture the same handle uses ordinary flags, as CUDA rejects the
    /// external flags there.
    pub external: bool,
    /// A thread waiting for the event in [`Event::synchronize`] blocks until it completes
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
        if let Ok(driver) = driver() {
            // SAFETY: owned and destroyed once. The driver defers physical
            // destruction while recorded work is pending.
            let _ = unsafe { (driver.event_destroy)(self.raw) };
        }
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
    use super::*;

    #[test]
    fn an_event_never_recorded_is_complete() -> Result<()> {
        let event = CudaEvent::new(EventFlags::default());
        assert!(event.query()?);
        Ok(())
    }
}

/// A device this process uses: its ordinal, its compute capability and a
/// retained reference to its primary context.
///
/// Cloning shares the retained context; the last handle releases the driver's
/// reference. Everything in this crate that creates a driver object takes a
/// `&Device`, so a caller never passes an ordinal whose context this process
/// did not retain, and the retention outlives every object made through it.
#[derive(Clone)]
pub struct Device {
    id: DeviceId,
    /// (major, minor) of the compute capability, fixed for the device.
    architecture: (i32, i32),
    context: Arc<PrimaryContext>,
}

impl Device {
    /// Retains `id`'s primary context and reads the device's fixed attributes.
    pub fn new(id: DeviceId) -> Result<Self> {
        let context = PrimaryContext::retain(id)?;
        let architecture = id.compute_capability()?;
        // The first call that needs the context finishes its initialization here, on this thread
        // and outside any capture. Without it the expert exchange cells (alltoall, megamoe) never
        // finish capturing their `expert_join` bucket: most likely the initialization then falls
        // inside one device thread's capture while the other device waits on it.
        id.memory_info()?;

        Ok(Self {
            id,
            architecture,
            context: Arc::new(context),
        })
    }

    /// The number of devices visible to this process.
    pub fn count() -> Result<i32> {
        DeviceId::count()
    }

    pub fn id(&self) -> DeviceId {
        self.id
    }

    /// The compute capability as (major, minor), such as (10, 0) for sm_100.
    pub fn architecture(&self) -> (i32, i32) {
        self.architecture
    }

    /// Free and total storage now, queried in this device's primary context.
    pub fn memory_info(&self) -> Result<MemoryInfo> {
        self.id.memory_info()
    }

    /// Makes this device's primary context current on the calling thread until
    /// the guard drops, for driver calls that need a current context on a fresh
    /// host thread.
    pub fn enter(&self) -> Result<DeviceGuard> {
        self.context.enter()
    }

    /// Creates a new non-blocking stream on this device.
    pub fn stream(&self) -> Result<Stream> {
        Stream::new(self.id)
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
        })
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
