//! Primary context retention and per-thread selection.

use std::marker::PhantomData;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock, PoisonError};

use crate::driver::{Handle, driver, in_context};
use crate::sys::cuda as sys;
use crate::{DeviceId, Error, Result};

/// Live `ContextRetain` handles currently owned by Rust values in this process.
///
/// Checked by `reset_at_exit` after `platform`'s own background threads
/// (`cupti-flush`, `cuda-reclaim`) have been joined so an `atexit` handler
/// never tears down CUDA primary contexts underneath live daemon threads that
/// still hold streams, allocations, or contexts.
static LIVE_CONTEXTS: AtomicUsize = AtomicUsize::new(0);

/// Serializes [`PrimaryContext::reset_all`] and `reset_at_exit`, ensuring
/// primary-context teardown runs at most once even if explicit shutdown is
/// followed by `exit()`.
static RESET_LOCK: Mutex<bool> = Mutex::new(false);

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

        LIVE_CONTEXTS.fetch_add(1, Ordering::AcqRel);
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
    /// destroyed: the driver backs the interprocess events of a context with
    /// a POSIX shared-memory object named for the process
    /// (`/dev/shm/cuda.shm.<uid>.<pid>.<n>`, ids in hexadecimal), created by the first
    /// `cuEventCreate` with `CU_EVENT_INTERPROCESS`, and unlinks it only when
    /// the context is destroyed. Destroying the events does not unlink it, and neither does
    /// the process's exit, by `exit` or `_exit`. A context the CUDA runtime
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
    /// reset even when a reset or a prior deferred release failed; the first
    /// failure is returned.
    ///
    /// # Safety
    ///
    /// Nothing in the process uses any device afterwards: every owner of
    /// device state, in Rust or in a library such as PyTorch, has been
    /// closed or is never used again, and no other thread makes driver
    /// calls meanwhile. The handles of every context's objects, including
    /// this crate's owners still alive, dangle once it is destroyed.
    pub unsafe fn reset_all() -> Result<Vec<DeviceId>> {
        // SAFETY: forwarded from the caller.
        unsafe { Self::reset_all_inner(false) }
    }

    /// Shared teardown path for explicit [`Self::reset_all`] (`skip_if_live =
    /// false`) and the `atexit` handler (`skip_if_live = true`).
    ///
    /// # Safety
    ///
    /// As for [`Self::reset_all`] when `skip_if_live` is `false`; when
    /// `skip_if_live` is `true`, primary contexts are reset only after
    /// `platform`'s background threads are joined and no live Rust
    /// [`PrimaryContext`] handles remain.
    unsafe fn reset_all_inner(skip_if_live: bool) -> Result<Vec<DeviceId>> {
        let mut reset_done = RESET_LOCK.lock().unwrap_or_else(PoisonError::into_inner);
        if *reset_done {
            return Ok(Vec::new());
        }
        let Some(driver) = crate::driver::initialized() else {
            return Ok(Vec::new());
        };
        *reset_done = true;

        // Join `platform`'s own background daemon threads (`cupti-flush` and
        // `cuda-reclaim`) before checking live contexts or calling
        // `cuDevicePrimaryCtxReset_v2`. Joining `cuda-reclaim` also finishes
        // any in-flight deferred release and drops any `PrimaryContext` clones
        // held inside discarded release closures.
        crate::cupti::subscriber::shutdown();
        let mut result = crate::reclaim::discard();

        if skip_if_live && should_skip_exit_reset(LIVE_CONTEXTS.load(Ordering::Acquire)) {
            return result.map(|()| Vec::new());
        }

        let mut count = 0;
        // SAFETY: the driver writes the number of visible devices.
        let counted = driver.check(
            unsafe { (driver.device_get_count)(&mut count) },
            "cuDeviceGetCount",
        );
        result = result.and(counted);

        // Reset all active primary contexts concurrently across devices so multi-GPU shutdown does
        // not pay serial per-GPU teardown latency.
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

        let mut reset = Vec::with_capacity(active_devices.len());
        if active_devices.len() <= 1 {
            for (device, handle) in active_devices {
                let res = driver.check(
                    // SAFETY: the caller guarantees that nothing uses the context again; the next
                    // retain would create a new one.
                    unsafe { (driver.primary_ctx_reset)(handle) },
                    "cuDevicePrimaryCtxReset_v2",
                );
                match res {
                    Ok(()) => reset.push(device),
                    Err(error) => result = result.and(Err(error)),
                }
            }
        } else {
            let outcomes: Vec<(DeviceId, Result<()>)> = std::thread::scope(|scope| {
                let handles: Vec<_> = active_devices
                    .into_iter()
                    .map(|(device, handle)| {
                        scope.spawn(move || {
                            let res = driver.check(
                                // SAFETY: the caller guarantees that nothing uses the context
                                // again; each thread resets a distinct device handle.
                                unsafe { (driver.primary_ctx_reset)(handle) },
                                "cuDevicePrimaryCtxReset_v2",
                            );
                            (device, res)
                        })
                    })
                    .collect();
                handles
                    .into_iter()
                    .map(|h| {
                        h.join().unwrap_or_else(|_| {
                            (
                                DeviceId(-1),
                                Err(Error::invalid("a device context reset thread panicked")),
                            )
                        })
                    })
                    .collect()
            });
            for (device, outcome) in outcomes {
                match outcome {
                    Ok(()) => reset.push(device),
                    Err(error) => result = result.and(Err(error)),
                }
            }
        }
        result.map(|()| reset)
    }

    /// Arranges for a race-safe primary-context reset to run when this process
    /// exits by `exit`: returning from `main` or `std::process::exit`, as a
    /// test harness does once every test has completed. The first interprocess
    /// event a process creates calls this ([`crate::EventFlags::interprocess`]):
    /// such a process would otherwise leave the events' shared memory behind,
    /// as the CUDA runtime's convention of calling `cudaDeviceReset` before
    /// exiting avoids. A rank destroys its contexts explicitly before exiting.
    ///
    /// At exit, `reset_at_exit` joins `platform`'s background threads
    /// (`cupti-flush`, `cuda-reclaim`) and skips `cuDevicePrimaryCtxReset_v2`
    /// if explicit [`Self::reset_all`] already ran or if live daemon threads
    /// still hold any [`PrimaryContext`].
    ///
    /// The driver is loaded first, so the exit handlers it registers as it
    /// loads run after this one, while it still serves the reset. Later
    /// calls register nothing more. A failure of the reset at exit is
    /// reported on standard error.
    ///
    /// # Safety
    ///
    /// When the process exits with no live [`PrimaryContext`] handles, queued
    /// device work must be able to complete so context reset can finish.
    pub(crate) unsafe fn reset_all_at_exit() -> Result<()> {
        static REGISTERED: OnceLock<bool> = OnceLock::new();

        driver()?;
        // SAFETY: registers a handler that takes no arguments and does not
        // unwind; `reset_at_exit` stops background threads and checks that no
        // live `PrimaryContext` remains before resetting contexts.
        let registered = *REGISTERED.get_or_init(|| unsafe { libc::atexit(reset_at_exit) } == 0);
        if registered {
            Ok(())
        } else {
            Err(crate::Error::ExitHandler)
        }
    }
}

/// Whether `reset_at_exit` must skip `cuDevicePrimaryCtxReset_v2` because
/// external live threads still own at least one [`PrimaryContext`].
fn should_skip_exit_reset(live_contexts: usize) -> bool {
    live_contexts > 0
}

/// The exit handler [`PrimaryContext::reset_all_at_exit`] registers.
extern "C" fn reset_at_exit() {
    // SAFETY: `reset_all_inner(true)` serializes against explicit `reset_all`,
    // joins `cupti-flush` and `cuda-reclaim`, and skips `cuDevicePrimaryCtxReset_v2`
    // if any live Rust `PrimaryContext` is still held by another thread.
    if let Err(error) = unsafe { PrimaryContext::reset_all_inner(true) } {
        use std::io::Write;
        // A closed standard error must not panic inside an exit handler.
        let _ = writeln!(
            std::io::stderr(),
            "cuda: destroying the device contexts at exit failed: {error}"
        );
    }
}

impl Drop for ContextRetain {
    fn drop(&mut self) {
        LIVE_CONTEXTS.fetch_sub(1, Ordering::AcqRel);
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
    fn exit_reset_skips_when_live_contexts_remain() {
        assert!(!should_skip_exit_reset(0));
        assert!(should_skip_exit_reset(1));
        assert!(should_skip_exit_reset(4));
    }

    #[test]
    fn reset_all_is_a_noop_when_driver_was_never_initialized() {
        // SAFETY: no CUDA driver has been loaded in unit tests.
        let devices = unsafe { PrimaryContext::reset_all() }.unwrap();
        assert!(devices.is_empty());
    }
}
