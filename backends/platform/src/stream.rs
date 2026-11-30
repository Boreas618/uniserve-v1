//! Streams, capture status and host functions.

use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use crate::device::DevicePtr;
use crate::driver::{ContextScope, Handle, driver, in_context};
use crate::sys::cuda as sys;
use crate::{DeviceGuard, DeviceId, Error, MemoryInfo, PrimaryContext, Result, lock};

/// What keeps a stream's (and its events') CUDA context alive.
#[derive(Clone)]
pub(crate) enum Retention {
    Primary { _context: PrimaryContext },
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

/// Removes every idle stream cached in [`IDLE`], releasing their retained
/// primary contexts. When called outside process teardown (when
/// [`crate::reclaim::discarding`] is `false`), each removed stream is also
/// destroyed through the driver while its context retention is still alive.
fn clear_idle() {
    let drained = lock(&IDLE).drain_all();
    if crate::reclaim::discarding() {
        return;
    }
    if let Ok(driver) = driver() {
        for idle in drained {
            // SAFETY: `idle.raw` was created by this process, removed from
            // `IDLE`, and is destroyed once here while `idle.retention` keeps
            // its primary context alive.
            let _ = unsafe { (driver.stream_destroy)(idle.raw) };
        }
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
        if let Ok(driver) = driver() {
            // SAFETY: the stream was created by this process and is destroyed
            // once. The driver defers physical release until its queued work
            // completes.
            let _ = unsafe { (driver.stream_destroy)(self.raw) };
        }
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
            let Retention::Primary { _context: context } = &retention;
            let context = context.raw();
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

    /// Creates a non-blocking stream of the greatest priority `device`'s
    /// primary context offers (the numerically lowest of
    /// `cuCtxGetStreamPriorityRange`): work queued on it is scheduled ahead of
    /// every other stream's pending work, as a short control operation beside
    /// long-running computation needs.
    pub fn with_greatest_priority(device: DeviceId) -> Result<Self> {
        let context = PrimaryContext::retain(device)?;
        let (mut least, mut greatest) = (0, 0);
        in_context(context.raw(), |driver| {
            // SAFETY: the driver writes the context's two bounds into the locals.
            driver.check(
                unsafe { (driver.ctx_get_stream_priority_range)(&mut least, &mut greatest) },
                "cuCtxGetStreamPriorityRange",
            )
        })?;
        Self::with_priority(device, greatest)
    }

    /// Creates an independent owned stream in this stream's context with the
    /// same priority. It retains whatever this stream retains; forking a
    /// borrowed stream inherits the borrow's lifetime rule.
    pub fn fork(&self) -> Result<Self> {
        let priority = self.priority()?;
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
            unsafe { (driver.stream_synchronize)(self.raw) },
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
    pub fn wait_event(&self, event: &Event) -> Result<()> {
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

    /// Writes `value` into the 32-bit flag at `address` in stream order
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
    /// `address` is device memory of this stream's device or host memory mapped
    /// into it, and it must hold a 32-bit aligned value that stays valid until
    /// the write runs — for a captured graph, until every replay does.
    pub fn write_value32(&self, address: DevicePtr, value: u32) -> Result<()> {
        let driver = driver()?;
        // SAFETY: the caller keeps the flag valid until the write runs, and the
        // stream owns the ordering of its own work.
        driver.check(
            unsafe { (driver.stream_write_value32)(self.raw, address.address(), value, 0) },
            "cuStreamWriteValue32",
        )
    }

    /// Holds later work on this stream until the 32-bit flag at `address`
    /// satisfies `kind` against `value` (`cuStreamWaitValue32`).
    ///
    /// Work ordered after this call does not run, and its reads do not observe
    /// the flag's writer's writes, until the condition holds. A waiting stream
    /// blocks on the device: nothing on the host polls, and the flag may be
    /// written by a kernel or by another stream's [`Stream::write_value32`].
    ///
    /// `address` must hold a 32-bit aligned value that stays valid until the
    /// wait is satisfied; a wait whose flag is never written blocks the stream
    /// for as long as the stream lives.
    ///
    /// A wait captured into a graph must have its flag written by something
    /// outside that graph's own replay: a graph whose only writer is a node of
    /// the same graph blocks on its first replay, and every replay after it.
    pub fn wait_value32(&self, address: DevicePtr, value: u32, kind: WaitValue) -> Result<()> {
        let flags = match kind {
            WaitValue::AtLeast => sys::CU_STREAM_WAIT_VALUE_GEQ,
            WaitValue::Equal => sys::CU_STREAM_WAIT_VALUE_EQ,
            WaitValue::AnyBitSet => sys::CU_STREAM_WAIT_VALUE_AND,
        };

        let driver = driver()?;
        // SAFETY: the caller keeps the flag valid until the wait is satisfied.
        driver.check(
            unsafe { (driver.stream_wait_value32)(self.raw, address.address(), value, flags) },
            "cuStreamWaitValue32",
        )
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
///
/// A thread that hands a record to another thread announces it first
/// ([`Event::queue_record`]): the work the record will capture is not issued
/// yet, so the event is not complete until that record is made.
pub struct Event {
    flags: EventFlags,
    current: Mutex<Option<Arc<EventHandle>>>,
    /// Records announced and not yet made.
    queued: AtomicUsize,
    /// The memory trace's number of the most recent record's point (0 for none, and in an
    /// untraced process): what a wait or an observation of this event names.
    point: AtomicU64,
}

impl Event {
    pub fn new(flags: EventFlags) -> Self {
        Self {
            flags,
            current: Mutex::new(None),
            queued: AtomicUsize::new(0),
            point: AtomicU64::new(0),
        }
    }

    /// Announce one record of this event that another thread will make.
    /// Until [`Self::record`] makes it, [`Self::query`] reports the event
    /// incomplete, whatever its earlier records captured.
    pub fn queue_record(&self) {
        self.queued.fetch_add(1, Ordering::AcqRel);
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

    /// Captures the work queued on `stream` so far. This is the oldest
    /// announced record, if one is.
    pub fn record(&self, stream: &Stream) -> Result<()> {
        // An unannounced record leaves the count at zero.
        let _ = self
            .queued
            .try_update(Ordering::AcqRel, Ordering::Acquire, |queued| {
                queued.checked_sub(1)
            });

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
    /// An event that was never recorded is complete, and an event with an
    /// announced record still to make is not. Device faults are errors.
    pub fn query(&self) -> Result<bool> {
        if self.queued.load(Ordering::Acquire) > 0 {
            return Ok(false);
        }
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
            unsafe { (driver.event_synchronize)(handle.raw) },
            "cuEventSynchronize",
        )?;
        crate::trace::try_observe(point)?;
        Ok(())
    }

    /// Milliseconds between this event's and `end`'s most recent records.
    /// Both must be timing events recorded in the same context; this does not
    /// wait, so it fails with `CUDA_ERROR_NOT_READY` until both completed.
    pub fn elapsed_ms(&self, end: &Event) -> Result<f32> {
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

impl Drop for Event {
    fn drop(&mut self) {
        crate::trace::forget(self.point.load(Ordering::Acquire));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_event_with_an_announced_record_is_not_complete() -> Result<()> {
        let event = Event::new(EventFlags::default());
        // Never recorded: nothing to wait for.
        assert!(event.query()?);

        // A record passed to another thread captures work not issued yet.
        event.queue_record();
        assert!(!event.query()?);
        Ok(())
    }

    #[test]
    fn pending_work_with_no_points_returns_its_leases_when_observed_or_joined() -> Result<()> {
        let lender = crate::Lender::new();
        let range = crate::DeviceRange::new(DevicePtr::from_address(0x1000), 64);
        // SAFETY: no GPU work addresses this synthetic range; the test observes the pending work
        // before dropping the lender.
        let lease_a = unsafe { lender.lease(range) };
        // SAFETY: as above.
        let lease_b = unsafe { lender.lease(range) };

        let mut outer = Pending::new(7u64, vec![lease_a], Vec::new());
        let inner = Pending::new((), vec![lease_b], Vec::new());
        outer.join(inner);
        assert_eq!(lender.leases(), 2);

        let done = match outer.poll()? {
            Ok(done) => done,
            Err(_) => panic!("pending work with no points should complete immediately on poll"),
        };
        assert_eq!(lender.leases(), 0);
        assert_eq!(done.map(|v| v + 1).into_value(), 8);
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
    event: std::sync::Arc<Event>,
}

/// A handle that waits for a [`Point`] from another thread or value: it observes the point's
/// record and can never record the event again, so it names exactly the work the point covers.
/// Waiting through it makes no [`Observed`]: only the point's owner states an observation.
#[derive(Clone)]
pub struct Watch(std::sync::Arc<Event>);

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
        let event = Event::new(EventFlags::default());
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
        let event = Event::new(EventFlags {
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

/// Device work issued and not yet known to have ended: its `value`, the leases of the memory it
/// uses, and the points recorded behind it on each stream it was issued on.
///
/// The host learns that the work ended only by observing every point ([`Pending::wait`],
/// [`Pending::poll`]), which alone make a [`Done`] and return the leases. Dropped unfinished, it
/// parks its leases on the reclaimer behind its points ([`crate::reclaim::park`]): dropping or
/// leaking pending work can delay a release, never make one early.
#[must_use = "work whose end is not observed keeps its leases parked until the device passes it"]
pub struct Pending<T> {
    /// `None` only once [`Pending::wait`] or [`Pending::poll`] took it into a [`Done`].
    value: Option<T>,
    leases: Vec<crate::Lease>,
    points: Vec<Point>,
}

impl<T> std::fmt::Debug for Pending<T> {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("Pending")
            .field("leases", &self.leases.len())
            .field("points", &self.points.len())
            .finish_non_exhaustive()
    }
}

impl<T> Pending<T> {
    /// The work of `value`, which uses the memory of `leases` and ends at `points`: one point
    /// recorded behind its last use on each stream it was issued on. Work issued on no stream has
    /// no point, and ends when it is made.
    pub fn new(value: T, leases: Vec<crate::Lease>, points: Vec<Point>) -> Self {
        Self {
            value: Some(value),
            leases,
            points,
        }
    }

    /// Takes over the leases and points of `other`: this work ends only once the device has
    /// passed every point of both, and returns both sets of leases then.
    pub fn join<U>(&mut self, mut other: Pending<U>) {
        self.leases.append(&mut other.leases);
        self.points.append(&mut other.points);
    }

    /// Blocks until the device passed every point, and returns the work's end; its leases return
    /// then.
    ///
    /// # Errors
    ///
    /// A device fault, which the driver reports for the work a point covers. The work's end is
    /// unknowable then: its leases, and the points not observed, are quarantined for the
    /// process's life ([`crate::reclaim::quarantine`]).
    pub fn wait(mut self) -> Result<Done<T>> {
        let mut points = std::mem::take(&mut self.points).into_iter();
        while let Some(point) = points.next() {
            if let Err(error) = point.wait() {
                let held = (std::mem::take(&mut self.leases), points.collect::<Vec<_>>());
                crate::reclaim::quarantine(held);
                return Err(error);
            }
        }
        Ok(self.end())
    }

    /// The work's end when the device passed every point, the work again when it has not. The
    /// points it passed are not asked again.
    ///
    /// # Errors
    ///
    /// A device fault, as [`Pending::wait`].
    pub fn poll(mut self) -> Result<std::result::Result<Done<T>, Self>> {
        let mut unpassed = Vec::new();
        let mut points = std::mem::take(&mut self.points).into_iter();
        while let Some(point) = points.next() {
            match point.poll() {
                Ok(Ok(_observed)) => {}
                Ok(Err(point)) => unpassed.push(point),
                Err(error) => {
                    unpassed.extend(points);
                    let held = (std::mem::take(&mut self.leases), unpassed);
                    crate::reclaim::quarantine(held);
                    return Err(error);
                }
            }
        }
        if unpassed.is_empty() {
            return Ok(Ok(self.end()));
        }
        self.points = unpassed;
        Ok(Err(self))
    }

    /// The end of work whose every point was observed: its leases return, and its value is the
    /// end's.
    fn end(mut self) -> Done<T> {
        drop(std::mem::take(&mut self.leases));
        let value = self.value.take();
        Done {
            // `value` is taken only here, from a pending value this call consumes.
            value: value.unwrap_or_else(|| unreachable!("a pending value ends once")),
        }
    }
}

impl<T> Drop for Pending<T> {
    fn drop(&mut self) {
        let points = std::mem::take(&mut self.points);
        let leases = std::mem::take(&mut self.leases);
        // Work with no point left either ended or was issued on no stream: its leases return.
        if points.is_empty() {
            return;
        }
        crate::reclaim::park(points, leases);
    }
}

/// The observed end of device work: every point of a [`Pending`] was passed, and its leases
/// returned. Only [`Pending::wait`] and [`Pending::poll`] make one, so code outside this crate
/// cannot state that work ended without observing it:
///
/// ```compile_fail,E0451
/// let claimed = platform::Done { value: 7_u64 };
/// ```
#[derive(Debug)]
pub struct Done<T> {
    value: T,
}

impl<T> Done<T> {
    /// What the work was for.
    pub fn value(&self) -> &T {
        &self.value
    }

    /// What the work was for, taken out of its end.
    pub fn into_value(self) -> T {
        self.value
    }

    /// The same observed end, its value mapped by `f`: what the host derives from work it knows
    /// ended.
    pub fn map<U>(self, f: impl FnOnce(T) -> U) -> Done<U> {
        Done {
            value: f(self.value),
        }
    }
}
