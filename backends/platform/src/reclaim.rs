//! Deferred release of device and pinned host storage.
//!
//! Dropping a [`crate::DeviceAllocation`], [`crate::PeerMapping`] or
//! [`crate::PinnedBuffer`] makes no CUDA call on the dropping thread. The
//! release (`cuMemFree`, `cuMemUnmap` + `cuMemAddressFree` + `cuMemRelease`,
//! `cuMemFreeHost`) is queued to one process-wide reclaimer thread instead,
//! because:
//!
//! - `cuMemFree`/`cuMemFreeHost` may synchronize the device, which a thread
//!   that drops a last reference must not wait for;
//! - a free issued from a thread that is capturing a CUDA graph in global
//!   mode would invalidate the capture. The reclaimer thread runs in relaxed
//!   capture mode, so its calls never interact with other threads' captures.
//!
//! A plain release ([`defer`]) is not ordered after device work: it frees
//! storage whose owner dropped its last share, and every use of the storage
//! holds a lease, a share of that owner, until the use was observed ended, so
//! no use is left when the release is queued. A parked release ([`park`]) is
//! ordered: the reclaimer observes the points recorded behind the work before it
//! drops what the work held, which is how unfinished [`crate::Event`] work in
//! [`crate::Pending`] state returns its leases. What work whose end can never be observed held is
//! quarantined for the process's life ([`quarantine`]), never released.
//!
//! [`flush`] waits for every release queued so far and reports failures; the
//! worker calls it last during shutdown.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Sender, SyncSender};
use std::sync::{Mutex, OnceLock, PoisonError};
use std::thread::{self, JoinHandle};

use crate::driver::driver;
use crate::sys::cuda as sys;
use crate::{Error, Result, lock};

type Release = Box<dyn FnOnce() -> Result<()> + Send>;

enum Message {
    Release(Release),
    Flush(SyncSender<()>),
    Shutdown,
}

/// Set once the process enters [`crate::PrimaryContext::reset_all`]: no further
/// deferred CUDA calls run before context destruction and process exit.
static DISCARDING: AtomicBool = AtomicBool::new(false);

/// Whether the process is discarding deferred CUDA releases for exit.
pub fn discarding() -> bool {
    DISCARDING.load(Ordering::Acquire)
}

/// Marks the process as exiting so subsequent object drops skip queueing deferred CUDA frees
/// before [`crate::PrimaryContext::reset_all`] destroys every primary context.
pub fn begin_discard() {
    DISCARDING.store(true, Ordering::Release);
}

/// Failures recorded outside the worker (for example when the reclaimer thread
/// could not be started and a release ran inline) or by the worker since the
/// previous flush: their count and the first one.
static FAILURES: Mutex<(usize, Option<Error>)> = Mutex::new((0, None));

fn record_in(failures: &Mutex<(usize, Option<Error>)>, error: Error) {
    let mut guard = lock(failures);
    guard.0 += 1;
    guard.1.get_or_insert(error);
}

fn take_failures(failures: &Mutex<(usize, Option<Error>)>) -> Result<()> {
    let mut guard = failures.lock().unwrap_or_else(PoisonError::into_inner);
    let (failed, first) = std::mem::take(&mut *guard);
    match first {
        Some(first) => Err(Error::Reclaim {
            failed,
            first: Box::new(first),
        }),
        None => Ok(()),
    }
}

fn run_in(failures: &Mutex<(usize, Option<Error>)>, release: Release) {
    if let Err(error) = release() {
        record_in(failures, error);
    }
}

/// Background reclaimer worker state, factored so unit tests can exercise
/// thread-exit and discard behavior on an isolated worker without altering the
/// process-wide singleton.
struct ReclaimerWorker {
    sender: Sender<Message>,
    handle: Mutex<Option<JoinHandle<()>>>,
}

impl ReclaimerWorker {
    fn spawn(
        name: &str,
        discarding_flag: impl Fn() -> bool + Send + 'static,
        record_failure: impl Fn(Error) + Send + 'static,
        init_thread: impl FnOnce() + Send + 'static,
    ) -> Option<Self> {
        let (sender, receiver) = mpsc::channel::<Message>();
        let handle = thread::Builder::new()
            .name(name.into())
            .spawn(move || {
                ON_RECLAIMER.set(true);
                init_thread();
                for message in receiver {
                    match message {
                        Message::Release(release) => {
                            if !discarding_flag()
                                && let Err(error) = release()
                            {
                                record_failure(error);
                            }
                        }
                        // Messages are handled in order, so every release
                        // queued before the flush has completed.
                        Message::Flush(done) => {
                            let _ = done.send(());
                        }
                        Message::Shutdown => break,
                    }
                }
            })
            .ok()?;
        Some(Self {
            sender,
            handle: Mutex::new(Some(handle)),
        })
    }

    fn defer_or_run(&self, release: Release, fallback: impl FnOnce(Release)) {
        if let Err(mpsc::SendError(Message::Release(release))) =
            self.sender.send(Message::Release(release))
        {
            fallback(release);
        }
    }

    /// Waits for all queued releases to finish. Returns
    /// [`Error::ReclaimThreadExited`] if the background worker thread has
    /// exited or panicked before acknowledging the flush.
    fn flush_barrier(&self) -> Result<()> {
        let (done, completed) = mpsc::sync_channel(1);
        self.sender
            .send(Message::Flush(done))
            .map_err(|_| Error::ReclaimThreadExited)?;
        completed.recv().map_err(|_| Error::ReclaimThreadExited)
    }

    /// Signals the background worker to exit after any in-flight release
    /// finishes and joins its thread so no background driver calls can race
    /// with context destruction at process exit.
    fn shutdown_and_join(&self) -> Result<()> {
        let _ = self.sender.send(Message::Shutdown);
        let handle = self
            .handle
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .take();
        if let Some(handle) = handle
            && handle.join().is_err()
        {
            return Err(Error::ReclaimThreadExited);
        }
        Ok(())
    }
}

static RECLAIMER: OnceLock<Option<ReclaimerWorker>> = OnceLock::new();

thread_local! {
    /// Whether this thread is a reclaimer's: a release it runs that defers another (the last
    /// lease of an owner, dropped by a release, drops the owner, whose release defers in turn)
    /// runs that one at once, inside the first, so a flush that waited for the first waited for
    /// both.
    static ON_RECLAIMER: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

fn reclaimer() -> Option<&'static ReclaimerWorker> {
    RECLAIMER
        .get_or_init(|| {
            ReclaimerWorker::spawn(
                "cuda-reclaim",
                discarding,
                |error| record_in(&FAILURES, error),
                || {
                    if let Ok(driver) = driver() {
                        let mut mode = sys::CU_STREAM_CAPTURE_MODE_RELAXED;
                        // SAFETY: sets this thread's capture interaction mode;
                        // the driver writes back the previous mode.
                        let _ = unsafe { (driver.thread_exchange_capture_mode)(&mut mode) };
                    }
                },
            )
        })
        .as_ref()
}

/// Runs `work` on the current thread with `CU_STREAM_CAPTURE_MODE_RELAXED` so
/// CUDA driver calls (such as VMM segment creation or unmapping on a side
/// thread) never interact with another thread's global graph capture.
pub fn relaxed<T>(work: impl FnOnce() -> T) -> T {
    struct Restore(Option<sys::CUstreamCaptureMode>);
    impl Drop for Restore {
        fn drop(&mut self) {
            if let Some(mut previous) = self.0.take()
                && let Some(driver) = crate::driver::initialized()
            {
                // SAFETY: restores the capture interaction mode exchanged above.
                let _ = unsafe { (driver.thread_exchange_capture_mode)(&mut previous) };
            }
        }
    }

    let previous = driver().ok().and_then(|driver| {
        let mut mode = sys::CU_STREAM_CAPTURE_MODE_RELAXED;
        // SAFETY: exchanges this thread's capture mode and returns the prior one.
        let status = unsafe { (driver.thread_exchange_capture_mode)(&mut mode) };
        (status == sys::CUDA_SUCCESS).then_some(mode)
    });
    let _restore = Restore(previous);
    work()
}

/// Queues `release` on the reclaimer thread, behind every release queued
/// before it, and returns without waiting for it. If the thread could not be
/// started, the release runs on the calling thread instead of leaking. A
/// release deferred by a release the reclaimer runs (an owner whose last lease
/// a release returned) runs at once, inside it, so [`flush`] covers it.
///
/// A release frees what no lease is held of any more: the last share of its
/// owner dropped, and each use returned its lease only once observed ended.
pub fn defer(release: impl FnOnce() -> Result<()> + Send + 'static) {
    if discarding() {
        return;
    }
    let release: Release = Box::new(release);
    if ON_RECLAIMER.get() {
        run_in(&FAILURES, release);
        return;
    }
    match reclaimer() {
        Some(worker) => worker.defer_or_run(release, |r| run_in(&FAILURES, r)),
        None => run_in(&FAILURES, release),
    }
}

/// What a faulted device's unfinished work held: kept for the process's life, since no
/// observation will ever state that the work stopped using it ([`park`]).
static QUARANTINE: Mutex<Vec<Box<dyn std::any::Any + Send>>> = Mutex::new(Vec::new());

/// Keeps `held` for the process's life: what device work may still use, when no point can ever
/// be observed behind that work (a point's wait failed, or no point could be recorded on a
/// faulted context), is never released.
pub fn quarantine<H: Send + 'static>(held: H) {
    lock(&QUARANTINE).push(Box::new(held));
}

/// Parks `held`, what unfinished device work uses (its leases, a recording), until the device
/// passed every one of `points`, the points recorded behind that work, and then drops it: the
/// release is queued on the reclaimer thread ([`defer`]), which observes the points in order and
/// only then drops `held`. Nothing `held` keeps is released before the work ended.
///
/// When a point's wait fails (the device faulted), the work's end is unknowable: `held` is
/// quarantined for the process's life instead of dropped, and the failure is recorded as a
/// deferred release's ([`flush`] reports it). At process exit ([`discarding`]) nothing is
/// observed and `held` drops with the release.
///
/// The reclaimer thread waits for the points, so releases queued behind a park run once the
/// device passed them.
pub fn park<H: Send + 'static>(points: Vec<crate::Point>, held: H) {
    defer(move || {
        for point in points {
            if let Err(error) = point.wait() {
                quarantine(held);
                return Err(error);
            }
        }
        drop(held);
        Ok(())
    });
}

/// Stops running queued releases, waits for any in-flight release to finish,
/// and joins the `cuda-reclaim` background thread (without spawning one if it
/// was never started) so [`crate::PrimaryContext::reset_all`] can reset primary
/// contexts without racing with deferred frees at process exit.
pub(crate) fn discard() -> Result<()> {
    DISCARDING.store(true, Ordering::Release);
    let stopped = match RECLAIMER.get() {
        Some(Some(worker)) => worker.shutdown_and_join(),
        Some(None) | None => Ok(()),
    };
    let failures = take_failures(&FAILURES);
    stopped.and(failures)
}

/// Waits until every release queued before this call has run, and every
/// release those deferred in turn.
///
/// # Errors
///
/// Returns [`Error::ReclaimThreadExited`] if the background `cuda-reclaim`
/// thread has exited or panicked, or [`Error::Reclaim`] if any deferred
/// release failed since the previous flush (the failed storage remains
/// allocated until process exit).
pub fn flush() -> Result<()> {
    let barrier = match RECLAIMER.get() {
        Some(Some(worker)) => worker.flush_barrier(),
        Some(None) | None => Ok(()),
    };
    let failures = take_failures(&FAILURES);
    barrier.and(failures)
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::sync::atomic::AtomicUsize;

    use super::*;

    /// A release that defers another (an owner whose last lease a release returned) has the
    /// other run by the time a flush waited for the first.
    #[test]
    fn a_flush_covers_the_releases_a_release_defers() {
        let ran = Arc::new(AtomicUsize::new(0));
        let inner = Arc::clone(&ran);
        defer(move || {
            defer(move || {
                inner.fetch_add(1, Ordering::AcqRel);
                Ok(())
            });
            Ok(())
        });
        flush().unwrap();
        assert_eq!(ran.load(Ordering::Acquire), 1);
    }

    #[test]
    fn flush_succeeds_and_reports_release_failures_on_live_worker() {
        let failures = Arc::new(Mutex::new((0usize, None)));
        let failures_cb = Arc::clone(&failures);
        let ran = Arc::new(AtomicUsize::new(0));
        let worker = ReclaimerWorker::spawn(
            "test-reclaim-ok",
            || false,
            move |err| record_in(&failures_cb, err),
            || {},
        )
        .unwrap();

        let ran_cb = Arc::clone(&ran);
        worker.defer_or_run(
            Box::new(move || {
                ran_cb.fetch_add(1, Ordering::AcqRel);
                Ok(())
            }),
            |_| unreachable!(),
        );
        worker.flush_barrier().unwrap();
        assert_eq!(ran.load(Ordering::Acquire), 1);
        assert!(take_failures(&failures).is_ok());

        worker.defer_or_run(Box::new(|| Err(Error::invalid("boom"))), |_| unreachable!());
        worker.flush_barrier().unwrap();
        assert!(matches!(
            take_failures(&failures),
            Err(Error::Reclaim { failed: 1, .. })
        ));

        worker.shutdown_and_join().unwrap();
    }

    #[test]
    fn flush_returns_explicit_error_when_reclaim_thread_has_exited() {
        // Case 1: worker already exited before `flush_barrier` sends `Message::Flush`.
        let worker = ReclaimerWorker::spawn("test-reclaim-dead", || false, |_| {}, || {}).unwrap();
        worker.shutdown_and_join().unwrap();
        assert!(matches!(
            worker.flush_barrier(),
            Err(Error::ReclaimThreadExited)
        ));

        // Case 2: receiver accepts `Message::Flush` and drops the reply sender
        // without replying (simulating a worker exit/panic mid-flush).
        let (sender, receiver) = mpsc::channel::<Message>();
        let handle = thread::spawn(move || {
            let _msg = receiver.recv();
            // Exit immediately without replying on `done`.
        });
        let worker = ReclaimerWorker {
            sender,
            handle: Mutex::new(Some(handle)),
        };
        assert!(matches!(
            worker.flush_barrier(),
            Err(Error::ReclaimThreadExited)
        ));
        worker.shutdown_and_join().unwrap();
    }

    #[test]
    fn discard_finishes_in_flight_release_skips_queued_and_joins_worker() {
        let flag = Arc::new(AtomicBool::new(false));
        let flag_cb = Arc::clone(&flag);
        let worker = ReclaimerWorker::spawn(
            "test-reclaim-discard",
            move || flag_cb.load(Ordering::Acquire),
            |_| {},
            || {},
        )
        .unwrap();

        let (entered_tx, entered_rx) = mpsc::sync_channel(1);
        let (release_tx, release_rx) = mpsc::sync_channel(1);
        let skipped = Arc::new(AtomicUsize::new(0));
        let skipped_cb = Arc::clone(&skipped);

        worker.defer_or_run(
            Box::new(move || {
                let _ = entered_tx.send(());
                let _ = release_rx.recv();
                Ok(())
            }),
            |_| unreachable!(),
        );
        // Wait until the first release is actively in flight.
        entered_rx.recv().unwrap();

        worker.defer_or_run(
            Box::new(move || {
                skipped_cb.fetch_add(1, Ordering::AcqRel);
                Ok(())
            }),
            |_| unreachable!(),
        );

        flag.store(true, Ordering::Release);
        release_tx.send(()).unwrap();
        worker.shutdown_and_join().unwrap();

        assert_eq!(skipped.load(Ordering::Acquire), 0);
    }
}
