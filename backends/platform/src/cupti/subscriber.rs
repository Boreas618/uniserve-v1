//! The process's one CUPTI subscription, and the dispatch of what CUPTI
//! delivers to every collector.
//!
//! [`subscribe`] subscribes the process to CUPTI's callback API with one
//! callback and registers one pair of activity buffer callbacks. Collectors
//! never subscribe themselves: they ask this module to enable the callbacks
//! and the activity kinds they need, and receive what CUPTI delivers through
//! the dispatch below. Enabling is reference-counted per callback and per
//! activity kind, so collectors that share one start and stop independently.
//!
//! Activity buffers are delivered as CUPTI completes them, and the
//! subscription's flush thread has CUPTI deliver every buffer whose records
//! completed every [`FLUSH_PERIOD`] (`cuptiActivityFlushAll` without the
//! forced flag), full or not, which issues no CUDA synchronization. CUPTI's
//! own periodic flush (`cuptiActivityFlushPeriod`) returns only full buffers,
//! so the records of a light workload would wait for a megabyte of others. A
//! collector that needs the records of operations in flight forces a flush
//! ([`flush`]).

use std::alloc::Layout;
use std::collections::HashMap;
use std::ffi::c_void;
use std::ptr::NonNull;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Condvar, Mutex, OnceLock, PoisonError};
use std::thread::JoinHandle;
use std::time::Duration;

use super::cupti;
use crate::sys::cupti as sys;
use crate::{Error, Result, lock};

/// How often the subscription's flush thread has CUPTI deliver the buffers
/// whose records completed.
pub const FLUSH_PERIOD: Duration = Duration::from_millis(100);

/// `CUPTI_CB_DOMAIN_DRIVER_API`.
pub(crate) const DRIVER_DOMAIN: sys::CUpti_CallbackDomain = sys::CUPTI_CB_DOMAIN_DRIVER_API;

/// `CUPTI_API_ENTER`.
pub(crate) const API_ENTER: sys::CUpti_ApiCallbackSite = sys::CUPTI_API_ENTER;

/// `CUPTI_ACTIVITY_KIND_GRAPH_TRACE`.
pub(crate) const GRAPH_TRACE: sys::CUpti_ActivityKind = sys::CUPTI_ACTIVITY_KIND_GRAPH_TRACE;

/// Each activity buffer CUPTI fills: 1 MiB (about 4,800 kernel records),
/// aligned as CUPTI requires. While a stream runs without pause, the buffer
/// it fills always holds the record of an operation in flight, and a flush
/// delivers it only once it is full; a small buffer bounds how long its
/// operations wait to be delivered.
const BUFFER: Layout = match Layout::from_size_align(1 << 20, 8) {
    Ok(layout) => layout,
    Err(_) => panic!("the activity buffer layout is invalid"),
};

/// The subscriber handle, once subscribed (preserves pointer provenance without `usize` casts).
struct Subscription(NonNull<c_void>);

// SAFETY: CUPTI subscriber handles are opaque process-wide tokens thread-safe across
// `cuptiEnableCallback` calls.
unsafe impl Send for Subscription {}
// SAFETY: as above.
unsafe impl Sync for Subscription {}

static SUBSCRIPTION: OnceLock<Result<Subscription>> = OnceLock::new();

/// What is enabled, by how many collectors.
#[derive(Default)]
struct Enabled {
    /// Activity kinds.
    kinds: HashMap<u32, u32>,
    /// Single callbacks, by domain and callback id.
    callbacks: HashMap<(sys::CUpti_CallbackDomain, u32), u32>,
}

static ENABLED: Mutex<Option<Enabled>> = Mutex::new(None);

/// Unified lifecycle state for the background `cupti-flush` thread so `subscribe()` and
/// `shutdown()` are strictly linearized and a thread handle can never be orphaned.
struct FlushLifecycle {
    stopped: bool,
    thread: Option<JoinHandle<()>>,
}

static FLUSH_LIFECYCLE: Mutex<FlushLifecycle> = Mutex::new(FlushLifecycle {
    stopped: false,
    thread: None,
});
static FLUSH_WAKE: Condvar = Condvar::new();

/// RAII rollback guard that invokes `cleanup` (calling `cuptiUnsubscribe`) if
/// initialization returns early with an error before publishing the
/// subscription.
struct UnsubscribeGuard<F: FnOnce()> {
    cleanup: Option<F>,
}

impl<F: FnOnce()> UnsubscribeGuard<F> {
    fn new(cleanup: F) -> Self {
        Self {
            cleanup: Some(cleanup),
        }
    }

    fn disarm(mut self) {
        self.cleanup = None;
    }
}

impl<F: FnOnce()> Drop for UnsubscribeGuard<F> {
    fn drop(&mut self) {
        if let Some(cleanup) = self.cleanup.take() {
            cleanup();
        }
    }
}

impl Enabled {
    fn enable_kind_with(&mut self, kind: u32, enable: impl FnOnce() -> Result<()>) -> Result<()> {
        if self.kinds.get(&kind).copied().unwrap_or(0) == 0 {
            enable()?;
        }
        *self.kinds.entry(kind).or_default() += 1;
        Ok(())
    }

    fn disable_kind_with(&mut self, kind: u32, disable: impl FnOnce()) {
        let Some(count) = self.kinds.get_mut(&kind) else {
            return;
        };
        *count = count.saturating_sub(1);
        if *count == 0 {
            self.kinds.remove(&kind);
            disable();
        }
    }

    fn enable_callback_with(
        &mut self,
        key: (sys::CUpti_CallbackDomain, u32),
        enable: impl FnOnce() -> Result<()>,
    ) -> Result<()> {
        if self.callbacks.get(&key).copied().unwrap_or(0) == 0 {
            enable()?;
        }
        *self.callbacks.entry(key).or_default() += 1;
        Ok(())
    }

    fn disable_callback_with(
        &mut self,
        key: (sys::CUpti_CallbackDomain, u32),
        disable: impl FnOnce(),
    ) {
        let Some(count) = self.callbacks.get_mut(&key) else {
            return;
        };
        *count = count.saturating_sub(1);
        if *count == 0 {
            self.callbacks.remove(&key);
            disable();
        }
    }
}

/// Records CUPTI dropped for lack of buffer space since the last take.
static DROPPED: AtomicU64 = AtomicU64::new(0);

/// Handler registered by collectors of driver API callbacks (receives callback id and site).
type DriverCallback = fn(u32, sys::CUpti_ApiCallbackSite);

/// Handler registered by collectors of completed CUPTI activity buffers (bounded valid slice).
type ActivityBufferHandler = fn(&mut [u8]);

static DRIVER_HANDLER: OnceLock<DriverCallback> = OnceLock::new();
static ACTIVITY_HANDLER: OnceLock<ActivityBufferHandler> = OnceLock::new();

/// Register the collector callback invoked for enabled driver API callbacks.
pub(super) fn register_driver_handler(handler: DriverCallback) {
    let _ = DRIVER_HANDLER.set(handler);
}

/// Register the collector callback invoked with each completed activity buffer.
pub(super) fn register_activity_handler(handler: ActivityBufferHandler) {
    let _ = ACTIVITY_HANDLER.set(handler);
}

/// Subscribe the process to CUPTI, once: the callback API with the dispatch
/// below, the activity buffer callbacks and CUPTI's delivery period. Later
/// calls return the first one's result.
///
/// # Errors
///
/// Fails when `libcupti.so.13` is missing ([`Error::Load`]), when the loaded
/// CUPTI is older than [`super::MINIMUM_VERSION`] ([`Error::Version`]), or
/// when another CUPTI client (a profiler that injected CUPTI) holds the
/// process's subscription, with [`Error::Cupti`] code
/// `CUPTI_ERROR_MULTIPLE_SUBSCRIBERS_NOT_SUPPORTED`.
pub fn subscribe() -> Result<()> {
    SUBSCRIPTION
        .get_or_init(|| {
            let cupti = cupti()?;
            // SAFETY: `dispatch` matches CUPTI's callback prototype and never unwinds.
            let handle = unsafe { cupti.subscribe(dispatch) }?;
            let guard = UnsubscribeGuard::new(|| {
                // SAFETY: `handle` came from `cupti.subscribe` above and initialization failed
                // before publishing the subscription; unsubscribing releases the subscriber slot.
                unsafe { cupti.unsubscribe(handle) };
            });
            let subscription = Subscription(handle);
            // SAFETY: both callbacks match CUPTI's prototypes and never unwind.
            unsafe { cupti.register_buffer_callbacks(on_buffer_requested, on_buffer_completed) }?;
            // The flush thread lives until process exit (`shutdown`), asking
            // CUPTI to deliver completed buffers every `FLUSH_PERIOD`. Spawn and
            // store its handle under `FLUSH_LIFECYCLE` so concurrent `shutdown()`
            // can never miss joining it.
            {
                let mut lifecycle = FLUSH_LIFECYCLE
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner);
                if !lifecycle.stopped {
                    let flush_thread = std::thread::Builder::new()
                        .name("cupti-flush".to_owned())
                        .spawn(|| {
                            loop {
                                let lifecycle = FLUSH_LIFECYCLE
                                    .lock()
                                    .unwrap_or_else(PoisonError::into_inner);
                                if lifecycle.stopped {
                                    break;
                                }
                                let (lifecycle, _) = FLUSH_WAKE
                                    .wait_timeout(lifecycle, FLUSH_PERIOD)
                                    .unwrap_or_else(PoisonError::into_inner);
                                if lifecycle.stopped {
                                    break;
                                }
                                drop(lifecycle);
                                flush(false);
                            }
                        })
                        .map_err(|error| Error::Thread {
                            name: "cupti-flush",
                            source: std::sync::Arc::new(error),
                        })?;
                    lifecycle.thread = Some(flush_thread);
                }
            }
            *lock(&ENABLED) = Some(Enabled::default());
            guard.disarm();
            Ok(subscription)
        })
        .as_ref()
        .map(drop)
        .map_err(Clone::clone)
}

/// Stops and joins the background `cupti-flush` thread if it was started, so
/// context destruction (`PrimaryContext::reset_all`) never races with periodic
/// `cuptiActivityFlushAll` calls at process exit.
pub(crate) fn shutdown() {
    let handle = {
        let mut lifecycle = FLUSH_LIFECYCLE
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        lifecycle.stopped = true;
        FLUSH_WAKE.notify_all();
        lifecycle.thread.take()
    };
    if let Some(handle) = handle {
        let _ = handle.join();
    }
}

/// Whether [`subscribe`] succeeded in this process.
pub fn subscribed() -> bool {
    matches!(SUBSCRIPTION.get(), Some(Ok(_)))
}

fn handle() -> Result<NonNull<c_void>> {
    match SUBSCRIPTION.get() {
        Some(Ok(subscription)) => Ok(subscription.0),
        Some(Err(error)) => Err(error.clone()),
        None => Err(Error::InvalidArgument(
            "the process has not subscribed to CUPTI".into(),
        )),
    }
}

/// Enable the activity `kind` for one more collector.
pub(crate) fn enable_kind(kind: u32) -> Result<()> {
    let cupti = cupti()?;
    let mut enabled = lock(&ENABLED);
    let enabled = enabled
        .as_mut()
        .ok_or_else(|| Error::InvalidArgument("the process has not subscribed to CUPTI".into()))?;
    enabled.enable_kind_with(kind, || cupti.enable_activity_kind(kind))
}

/// Release one collector's enabling of the activity `kind`; the last
/// disables it.
pub(crate) fn disable_kind(kind: u32) {
    let Ok(cupti) = cupti() else {
        return;
    };
    let mut enabled = lock(&ENABLED);
    let Some(enabled) = enabled.as_mut() else {
        return;
    };
    enabled.disable_kind_with(kind, || cupti.disable_activity_kind(kind));
}

/// Enable the callback `cbid` of `domain` for one more collector.
pub(crate) fn enable_callback(domain: sys::CUpti_CallbackDomain, cbid: u32) -> Result<()> {
    let (cupti, subscriber) = (cupti()?, handle()?);
    let mut enabled = lock(&ENABLED);
    let enabled = enabled
        .as_mut()
        .ok_or_else(|| Error::InvalidArgument("the process has not subscribed to CUPTI".into()))?;
    enabled.enable_callback_with((domain, cbid), || {
        // SAFETY: `subscriber` is the process-wide live handle from `SUBSCRIPTION`.
        unsafe { cupti.set_callback_enabled(subscriber, true, domain, cbid) }
    })
}

/// Release one collector's enabling of the callback `cbid` of `domain`.
pub(crate) fn disable_callback(domain: sys::CUpti_CallbackDomain, cbid: u32) {
    let (Ok(cupti), Ok(subscriber)) = (cupti(), handle()) else {
        return;
    };
    let mut enabled = lock(&ENABLED);
    let Some(enabled) = enabled.as_mut() else {
        return;
    };
    enabled.disable_callback_with((domain, cbid), || {
        // SAFETY: `subscriber` is the process-wide live handle from `SUBSCRIPTION`.
        let _ = unsafe { cupti.set_callback_enabled(subscriber, false, domain, cbid) };
    });
}

/// Have CUPTI deliver every buffer whose records completed; `forced` also
/// delivers the records of operations in flight, whose end is unknown.
pub(crate) fn flush(forced: bool) {
    if let Ok(cupti) = cupti() {
        cupti.flush_all(forced);
    }
}

/// Activity records CUPTI dropped for lack of buffer space since the last
/// take.
pub(crate) fn take_dropped() -> u64 {
    DROPPED.swap(0, Ordering::AcqRel)
}

/// The CUPTI callback: hands each callback to the collectors that use it.
/// Every collector's part only touches atomics, thread locals and its own
/// locks.
unsafe extern "C" fn dispatch(
    _userdata: *mut c_void,
    domain: sys::CUpti_CallbackDomain,
    cbid: u32,
    data: *const c_void,
) {
    if data.is_null() {
        return;
    }
    if domain == DRIVER_DOMAIN
        && let Some(handler) = DRIVER_HANDLER.get()
    {
        // SAFETY: CUPTI supplies a valid `CUpti_CallbackData` for `DRIVER_DOMAIN` during this call.
        let site = unsafe { (*data.cast::<sys::CUpti_CallbackData>()).callbackSite };
        handler(cbid, site);
    }
}

/// CUPTI asks for an empty buffer; a null one makes it drop records.
unsafe extern "C" fn on_buffer_requested(
    buffer: *mut *mut u8,
    size: *mut usize,
    records: *mut usize,
) {
    if buffer.is_null() || size.is_null() || records.is_null() {
        return;
    }
    // SAFETY: `BUFFER` has a non-zero size and valid power-of-two alignment.
    let allocated = unsafe { std::alloc::alloc(BUFFER) };
    // SAFETY: out-pointers were checked non-null and are provided by CUPTI for writing.
    unsafe {
        *buffer = allocated;
        *size = if allocated.is_null() {
            0
        } else {
            BUFFER.size()
        };
        *records = 0;
    }
}

/// CUPTI delivers a buffer from [`on_buffer_requested`]: every record goes
/// to the collectors that take its kind, and the buffer is freed.
unsafe extern "C" fn on_buffer_completed(
    context: *mut c_void,
    stream: u32,
    buffer: *mut u8,
    size: usize,
    valid: usize,
) {
    if buffer.is_null() {
        return;
    }
    if let Ok(cupti) = cupti() {
        if let Some(handler) = ACTIVITY_HANDLER.get() {
            let valid_len = valid.min(size).min(BUFFER.size());
            // SAFETY: `buffer` came from `on_buffer_requested` with `BUFFER` size and is
            // exclusively owned by this callback for `valid_len <= BUFFER.size()` bytes.
            let slice = unsafe { std::slice::from_raw_parts_mut(buffer, valid_len) };
            handler(slice);
        }
        // SAFETY: `context` and `stream` are forwarded directly from CUPTI's callback.
        if let Some(dropped) = unsafe { cupti.dropped_records(context, stream) } {
            DROPPED.fetch_add(dropped, Ordering::AcqRel);
        }
    }
    // SAFETY: `buffer` was allocated by `on_buffer_requested` with `BUFFER` layout.
    unsafe { std::alloc::dealloc(buffer, BUFFER) };
}

#[cfg(test)]
mod tests {
    use std::cell::Cell;

    use super::*;

    #[test]
    fn unsubscribe_guard_runs_on_partial_init_failure_and_skips_when_disarmed() {
        let unsubscribed = Cell::new(0usize);
        {
            let _guard = UnsubscribeGuard::new(|| unsubscribed.set(unsubscribed.get() + 1));
            // Dropped without disarming (partial initialization failure).
        }
        assert_eq!(unsubscribed.get(), 1);

        {
            let guard = UnsubscribeGuard::new(|| unsubscribed.set(unsubscribed.get() + 1));
            guard.disarm();
        }
        assert_eq!(unsubscribed.get(), 1);
    }

    #[test]
    fn failed_enable_leaves_no_dirty_entries_in_enabled_tables() {
        let mut enabled = Enabled::default();
        let err = enabled.enable_kind_with(GRAPH_TRACE, || {
            Err(Error::Cupti {
                call: "cuptiActivityEnable",
                code: 1,
            })
        });
        assert!(err.is_err());
        assert!(enabled.kinds.is_empty());

        let err = enabled.enable_callback_with((DRIVER_DOMAIN, 7), || {
            Err(Error::Cupti {
                call: "cuptiEnableCallback",
                code: 1,
            })
        });
        assert!(err.is_err());
        assert!(enabled.callbacks.is_empty());

        // Successful enable increments refcount once and final disable removes the entry.
        let mut enable_calls = 0usize;
        let mut disable_calls = 0usize;
        enabled
            .enable_kind_with(GRAPH_TRACE, || {
                enable_calls += 1;
                Ok(())
            })
            .unwrap();
        enabled
            .enable_kind_with(GRAPH_TRACE, || {
                enable_calls += 1;
                Ok(())
            })
            .unwrap();
        assert_eq!(enable_calls, 1);
        assert_eq!(enabled.kinds.get(&GRAPH_TRACE), Some(&2));

        enabled.disable_kind_with(GRAPH_TRACE, || disable_calls += 1);
        assert_eq!(disable_calls, 0);
        assert_eq!(enabled.kinds.get(&GRAPH_TRACE), Some(&1));

        enabled.disable_kind_with(GRAPH_TRACE, || disable_calls += 1);
        assert_eq!(disable_calls, 1);
        assert!(!enabled.kinds.contains_key(&GRAPH_TRACE));
    }
}
