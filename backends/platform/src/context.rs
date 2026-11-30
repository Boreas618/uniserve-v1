//! Primary context retention and per-thread selection.

use std::marker::PhantomData;
use std::sync::{Arc, Mutex, OnceLock, PoisonError};

use crate::driver::{Handle, driver, in_context};
use crate::sys::cuda as sys;
use crate::{DeviceId, Error, Result};

/// Whether [`PrimaryContext::reset_all`] already ran: the process's contexts are destroyed at
/// most once, and a later call finds nothing to do.
static RESET_LOCK: Mutex<bool> = Mutex::new(false);

/// Cleanup hooks registered by caches that retain a [`PrimaryContext`] (such as
/// the idle stream pool), drained before [`PrimaryContext::reset_all`] destroys
/// every primary context.
static RESET_HOOKS: Mutex<Vec<fn()>> = Mutex::new(Vec::new());

/// Registers `hook` to run once before [`PrimaryContext::reset_all`] destroys
/// active primary contexts. Keeping registration inverted avoids dependency
/// cycles between `context` and higher-level modules that retain a
/// [`PrimaryContext`].
pub(crate) fn on_reset(hook: fn()) {
    RESET_HOOKS
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .push(hook);
}

/// A retained reference to a device's primary context.
///
/// Cloning shares one driver reference; the last clone releases it with
/// `cuDevicePrimaryCtxRelease`. The driver destroys the primary context when
/// its final reference (including PyTorch's) is released, so the worker keeps
/// one `PrimaryContext` per placed device for its whole lifetime. PyTorch's
/// reference outlives every owner here, so a process destroys its contexts
/// explicitly at its end ([`PrimaryContext::reset_all`]).
#[derive(Clone)]
pub struct PrimaryContext {
    retained: Arc<ContextRetain>,
}

struct ContextRetain {
    device: DeviceId,
    handle: i32,
    raw: Handle,
    /// The stream [`PrimaryContext::sticky_error`] probes, created on first use
    /// and never given work; stored as an address because it is destroyed by
    /// hand in `Drop`.
    probe: OnceLock<usize>,
}

// SAFETY: retaining, pushing and releasing a primary context are thread-safe
// driver operations. The raw handle is only passed to the driver.
unsafe impl Send for ContextRetain {}
// SAFETY: as for Send above; shared references only copy the immutable fields
// out for those driver calls.
unsafe impl Sync for ContextRetain {}

impl PrimaryContext {
    /// Retains the device's primary context, creating it if needed.
    pub fn retain(device: DeviceId) -> Result<Self> {
        let driver = driver()?;
        let handle = device.handle()?;
        let mut raw = std::ptr::null_mut();
        driver.check(
            // SAFETY: the driver writes the context handle to the local `raw` for
            // `handle`, a valid device from `DeviceId::handle`.
            unsafe { (driver.primary_ctx_retain)(&mut raw, handle) },
            "cuDevicePrimaryCtxRetain",
        )?;

        Ok(Self {
            retained: Arc::new(ContextRetain {
                device,
                handle,
                raw,
                probe: OnceLock::new(),
            }),
        })
    }

    pub fn device(&self) -> DeviceId {
        self.retained.device
    }

    pub(crate) fn raw(&self) -> Handle {
        self.retained.raw
    }

    /// The `CUcontext` handle, as the CUPTI profiling APIs take it.
    pub fn handle(&self) -> usize {
        self.retained.raw as usize
    }

    /// The error that left this context unusable, if any (design 2.4's
    /// watchdog): the context's sticky state, read without waiting for any
    /// queued work.
    ///
    /// CUDA has no sticky-error query. Once a context has one, every call that
    /// touches it returns that error, so the probe is a non-blocking
    /// `cuStreamQuery` on a stream this context owns and never issues work to:
    /// while the context is healthy the stream is empty and the call succeeds
    /// at once, and once the context has gone sticky the call returns the error
    /// that poisoned it.
    ///
    /// This is a probe, not a synchronization: a clean result means only that
    /// the context has not gone sticky, never that the job's work finished or
    /// succeeded. A caller waiting for a job synchronizes its stream; this
    /// responds to the watchdog's question while the job still runs.
    pub fn sticky_error(&self) -> Result<Option<Error>> {
        let probe = match self.retained.probe.get() {
            Some(probe) => *probe as Handle,
            // Creating an object in a context that has gone sticky returns the
            // sticky error itself; any other failure here is reported the same
            // way, since a context that cannot create a stream cannot run work.
            None => match self.probe_stream() {
                Ok(probe) => probe,
                Err(error) => return Ok(Some(error)),
            },
        };
        // The probe runs on whichever thread asks, which for the control
        // thread is a thread that has never had this context current, so the
        // context is entered for the query: `cuStreamQuery` on a stream of a
        // context that is not current returns with an invalid-context status,
        // which would read as a poisoned context.
        let result = in_context(self.raw(), |driver| {
            driver.check(
                // SAFETY: `probe` is the stream created above for this
                // context, which is current here and outlives the call; the
                // query waits for nothing.
                unsafe { (driver.stream_query)(probe) },
                "cuStreamQuery",
            )
        });
        // A context that cannot even be made current, or whose query fails,
        // cannot be running the job's work, and the status that says so is the
        // result.
        Ok(result.err())
    }

    /// The probe stream, created on first use. Creating an object in a context
    /// that has gone sticky returns the sticky error, which is the result.
    fn probe_stream(&self) -> Result<Handle> {
        let mut raw = std::ptr::null_mut();
        let created = in_context(self.raw(), |driver| {
            // SAFETY: the driver writes one stream handle in the context this
            // call made current.
            let status = unsafe {
                (driver.stream_create_with_priority)(&mut raw, sys::CU_STREAM_NON_BLOCKING, 0)
            };
            // The name says this call is the probe's own, not an application's stream being
            // created: a sticky context refuses every creation, so a line reading
            // `cuStreamCreateWithPriority failed` would read as "a stream was created here" when
            // what happened is that this question was asked and the result was the fault already
            // in the context.
            driver.check(
                status,
                "cuStreamCreateWithPriority (the sticky-error probe)",
            )
        });
        created?;
        let shared = *self.retained.probe.get_or_init(|| raw as usize);
        if shared == raw as usize {
            return Ok(raw);
        }
        // Another thread stored its stream first; this one is ours to destroy.
        let _ = in_context(self.raw(), |driver| {
            driver.check(
                // SAFETY: the stream was created above for this context and is
                // destroyed once here.
                unsafe { (driver.stream_destroy)(raw) },
                "cuStreamDestroy_v2",
            )
        });
        Ok(shared as Handle)
    }

    /// Makes this context current on the calling thread until the guard drops.
    pub fn enter(&self) -> Result<DeviceGuard> {
        let driver = driver()?;
        driver.check(
            // SAFETY: `self` retains the context, and the guard keeps a clone of it
            // while the context is current.
            unsafe { (driver.ctx_push)(self.raw()) },
            "cuCtxPushCurrent_v2",
        )?;

        Ok(DeviceGuard {
            _context: self.clone(),
            _thread_bound: PhantomData,
        })
    }

    /// Destroys every active primary context of this process with
    /// `cuDevicePrimaryCtxReset`, whatever references to it remain, and
    /// returns the devices whose context was destroyed.
    ///
    /// Some driver state outlives the process unless its context is
    /// destroyed: the driver backs the interprocess events a library of the
    /// process creates (`CU_EVENT_INTERPROCESS`) with a POSIX shared-memory
    /// object named for the process (`/dev/shm/cuda.shm.<uid>.<pid>.<n>`, ids
    /// in hexadecimal) and unlinks it only when the context is destroyed.
    /// Destroying the events does not unlink it, and neither does the
    /// process's exit, by `exit` or `_exit`. A context the CUDA runtime
    /// retains (PyTorch's) is never released before a rank process ends, so
    /// the rank destroys its contexts as the last step of an orderly end.
    ///
    /// Any release already in flight on the reclaimer finishes and queued
    /// releases are discarded before contexts are reset, since the process uses
    /// no device afterwards and exits immediately (freeing VMM handles in the
    /// kernel driver). Destroying a context waits for the work queued in it, so
    /// the call does not return while some of that work cannot complete. A
    /// process that never used the driver through this crate has no context
    /// to destroy here, and the call loads nothing. Every active context is
    /// reset, one thread per device so that a multi-GPU process does not pay
    /// each device's teardown in turn, even when a reset or a prior deferred
    /// release failed; the first failure is returned. The contexts are
    /// destroyed at most once: a later call returns no device.
    ///
    /// # Safety
    ///
    /// Nothing in the process uses any device afterwards: every owner of
    /// device state, in Rust or in a library such as PyTorch, has been
    /// closed or is never used again, and no other thread makes driver
    /// calls meanwhile. The handles of every context's objects, including
    /// this crate's owners still alive, dangle once it is destroyed.
    pub unsafe fn reset_all() -> Result<Vec<DeviceId>> {
        let mut reset_done = RESET_LOCK.lock().unwrap_or_else(PoisonError::into_inner);
        if *reset_done {
            return Ok(Vec::new());
        }
        let Some(driver) = crate::driver::initialized() else {
            return Ok(Vec::new());
        };
        *reset_done = true;

        // Join `platform`'s own background daemon threads (`cupti-flush` and
        // `cuda-reclaim`) and run registered cache-reset hooks before calling
        // `cuDevicePrimaryCtxReset_v2`. Joining `cuda-reclaim` finishes any
        // in-flight deferred release and drops `PrimaryContext` clones held in
        // discarded release closures; reset hooks drain retained caches (such
        // as idle streams) so no stale handle outlives context destruction.
        crate::cupti::subscriber::shutdown();
        let mut result = crate::reclaim::discard();
        let hooks = std::mem::take(
            &mut *RESET_HOOKS.lock().unwrap_or_else(PoisonError::into_inner),
        );
        for hook in hooks {
            hook();
        }

        let mut count = 0;
        // SAFETY: the driver writes the number of visible devices.
        let counted = driver.check(
            unsafe { (driver.device_get_count)(&mut count) },
            "cuDeviceGetCount",
        );
        result = result.and(counted);

        let mut active_devices = Vec::new();
        for ordinal in 0..count {
            let device = DeviceId(ordinal);
            match device.handle().and_then(|handle| {
                let (mut flags, mut active) = (0u32, 0i32);
                driver.check(
                    // SAFETY: the driver writes the state of a valid device's
                    // primary context to the locals `flags` and `active`.
                    unsafe { (driver.primary_ctx_get_state)(handle, &mut flags, &mut active) },
                    "cuDevicePrimaryCtxGetState",
                )?;
                Ok((handle, active != 0))
            }) {
                Ok((handle, true)) => active_devices.push((device, handle)),
                Ok((_, false)) => {}
                Err(error) => result = result.and(Err(error)),
            }
        }

        let outcomes: Vec<(DeviceId, Result<()>)> = std::thread::scope(|scope| {
            let resets: Vec<_> = active_devices
                .into_iter()
                .map(|(device, handle)| {
                    let reset = scope.spawn(move || {
                        driver.check(
                            // SAFETY: the caller guarantees that nothing uses the context
                            // again; each thread resets a distinct device's context.
                            unsafe { (driver.primary_ctx_reset)(handle) },
                            "cuDevicePrimaryCtxReset_v2",
                        )
                    });
                    (device, reset)
                })
                .collect();
            resets
                .into_iter()
                .map(|(device, reset)| {
                    let outcome = reset.join().unwrap_or_else(|_| {
                        Err(Error::invalid("a device context reset thread panicked"))
                    });
                    (device, outcome)
                })
                .collect()
        });

        let mut reset = Vec::with_capacity(outcomes.len());
        for (device, outcome) in outcomes {
            match outcome {
                Ok(()) => reset.push(device),
                Err(error) => result = result.and(Err(error)),
            }
        }
        result.map(|()| reset)
    }
}

impl Drop for ContextRetain {
    fn drop(&mut self) {
        if crate::reclaim::discarding() {
            return;
        }
        if let Some(probe) = self.probe.get() {
            // The probe stream belongs to this context: destroy it while the
            // context is still retained.
            let _ = in_context(self.raw, |driver| {
                driver.check(
                    // SAFETY: the stream was created for this context and is
                    // destroyed once, after its last owner.
                    unsafe { (driver.stream_destroy)(*probe as Handle) },
                    "cuStreamDestroy_v2",
                )
            });
        }
        if let Ok(driver) = driver() {
            // SAFETY: releases exactly the reference retained at construction.
            // A failure cannot be reported from drop and leaves one reference.
            let _ = unsafe { (driver.primary_ctx_release)(self.handle) };
        }
    }
}

/// Selects a device's primary context on the calling thread.
///
/// A fresh host thread (for example one PyTorch never touched) has no current
/// driver context, and driver calls that allocate or create objects need one.
/// The guard pushes the primary context and pops it on drop, restoring the
/// thread's previous context. It does not change any PyTorch stream selection.
///
/// The guard is neither `Send` nor `Sync`: the context stack is per thread
/// and must be popped by the thread that pushed it.
pub struct DeviceGuard {
    _context: PrimaryContext,
    _thread_bound: PhantomData<*const ()>,
}

impl DeviceGuard {
    /// Retains and enters `device`'s primary context.
    pub fn new(device: DeviceId) -> Result<Self> {
        PrimaryContext::retain(device)?.enter()
    }
}

impl Drop for DeviceGuard {
    fn drop(&mut self) {
        if let Ok(driver) = driver() {
            let mut popped = std::ptr::null_mut();
            // SAFETY: pops the context this guard pushed on this thread.
            let _ = unsafe { (driver.ctx_pop)(&mut popped) };
        }
    }
}

/// Start the CUDA profiler's capture range for `device`'s primary context
/// (`cuProfilerStart`), for external profilers launched with capture ranges.
pub fn profiler_start(device: DeviceId) -> Result<()> {
    let _guard = DeviceGuard::new(device)?;
    let driver = driver()?;
    // SAFETY: takes no arguments; applies to the current context.
    driver.check(unsafe { (driver.profiler_start)() }, "cuProfilerStart")
}

/// End the CUDA profiler's capture range (`cuProfilerStop`).
pub fn profiler_stop(device: DeviceId) -> Result<()> {
    let _guard = DeviceGuard::new(device)?;
    let driver = driver()?;
    // SAFETY: takes no arguments; applies to the current context.
    driver.check(unsafe { (driver.profiler_stop)() }, "cuProfilerStop")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reset_all_is_a_noop_when_driver_was_never_initialized() {
        // SAFETY: no CUDA driver has been loaded in unit tests.
        let devices = unsafe { PrimaryContext::reset_all() }.unwrap();
        assert!(devices.is_empty());
    }
}
