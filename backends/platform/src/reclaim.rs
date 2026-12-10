//! Deferred release of device and pinned host storage.
//!
//! Dropping a [`crate::DeviceAllocation`], [`crate::PeerMapping`] or
//! [`crate::PinnedBuffer`] makes no CUDA call on the dropping thread. Releases
//! (`cuMemFree`, `cuMemUnmap` + `cuMemAddressFree` + `cuMemRelease`,
//! `cuMemFreeHost`, and Storage Server budget lowerings) are queued to the
//! process-wide `cuda-reclaim` release thread instead, because:
//!
//! - `cuMemFree`/`cuMemFreeHost` may synchronize the device, which a thread
//!   that drops a last reference must not wait for;
//! - a free issued from a thread that is capturing a CUDA graph in global
//!   mode would invalidate the capture. Both reclaimer threads run in relaxed
//!   capture mode, so their calls never interact with other threads' captures.
//!
//! A plain release ([`defer`]) is not ordered after device work: it frees
//! storage whose owner dropped its last share, and every use of the storage
//! holds a lease, a share of that owner, until the use was observed ended, so
//! no use is left when the release is queued. A parked release ([`park`]) is
//! ordered and runs on a dedicated `cuda-reclaim-park` thread: it polls the
//! points recorded behind unfinished [`crate::Event`] work in [`crate::Pending`]
//! state and drops their leases as soon as the device passes those points,
//! without ever waiting behind slow or blocking VMM / Storage Server releases
//! on `cuda-reclaim`. Any heavy resource release triggered when dropping a
//! parked item's `held` value defers asynchronously onto `cuda-reclaim`. What
//! work whose end can never be observed held is quarantined for the process's
//! life ([`quarantine`]), never released.
//!
//! [`flush`] drains parked work first and then waits for every release queued
//! so far (including releases deferred by parked drops) and reports failures;
//! the worker calls it last during shutdown.

use std::any::Any;
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Sender, SyncSender};
use std::sync::{Arc, Mutex, PoisonError};
use std::thread::{self, JoinHandle};

use crate::driver::driver;
use crate::sys::cuda as sys;
use crate::{DeviceId, Error, Result, lock};

type Release = Box<dyn FnOnce() -> Result<()> + Send>;

/// Unfinished device work parked until all of its recorded stream points complete.
struct ParkedWork {
    points: Vec<crate::Point>,
    held: Box<dyn Any + Send>,
}

enum ParkMessage {
    Park(ParkedWork),
    Flush(SyncSender<()>),
    Shutdown,
}

enum ReleaseMessage {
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

/// Background reclaimer worker state, factored into two independent threads
/// (`<name>-park` for non-blocking `Point::poll` + lease drops, `<name>` for
/// heavy CUDA/VMM/Storage Server releases) so unit tests can exercise thread-exit,
/// discard, and non-blocking park progress on an isolated worker without altering
/// the process-wide singleton.
struct ReclaimerWorker {
    park_sender: Sender<ParkMessage>,
    park_handle: Mutex<Option<JoinHandle<()>>>,
    release_sender: Sender<ReleaseMessage>,
    release_handle: Mutex<Option<JoinHandle<()>>>,
}

/// Waits for every point in `work` via blocking `cuEventSynchronize` (kernel interrupt wakeup,
/// zero polling) and drops `work.held` once all points pass, quarantining `work.held` on device
/// fault.
fn wait_parked_item(
    work: ParkedWork,
    discarding: &(impl Fn() -> bool + ?Sized),
    record_failure: &(impl Fn(Error) + ?Sized),
) {
    let ParkedWork { points, held } = work;
    if discarding() {
        drop(held);
        return;
    }
    for point in points {
        if let Err(error) = point.wait() {
            quarantine(held);
            record_failure(error);
            return;
        }
    }
    drop(held);
}

/// Immediately drops `work.held` if every point has already passed non-blockingly, returning
/// `Some(remaining_work)` only when at least one GPU point is still in flight.
fn try_complete_parked(
    work: ParkedWork,
    discarding: &(impl Fn() -> bool + ?Sized),
    record_failure: &(impl Fn(Error) + ?Sized),
) -> Option<ParkedWork> {
    let ParkedWork { points, held } = work;
    if discarding() {
        drop(held);
        return None;
    }
    let mut remaining = Vec::with_capacity(points.len());
    for point in points {
        match point.poll() {
            Ok(Ok(_observed)) => {}
            Ok(Err(not_ready)) => remaining.push(not_ready),
            Err(error) => {
                quarantine(held);
                record_failure(error);
                return None;
            }
        }
    }
    if remaining.is_empty() {
        drop(held);
        None
    } else {
        Some(ParkedWork {
            points: remaining,
            held,
        })
    }
}

/// One per-device blocking event waiter thread: sleeps in `cuEventSynchronize` (interrupt-driven,
/// zero polling) so long-running work on one GPU never head-of-line blocks another GPU's parks.
struct DeviceParkLane {
    sender: Sender<ParkMessage>,
    handle: Option<JoinHandle<()>>,
}

impl DeviceParkLane {
    fn spawn(
        base_name: &str,
        device: DeviceId,
        discarding: Arc<dyn Fn() -> bool + Send + Sync>,
        record_failure: Arc<dyn Fn(Error) + Send + Sync>,
        init_thread: Arc<dyn Fn() + Send + Sync>,
    ) -> Option<Self> {
        let (sender, receiver) = mpsc::channel::<ParkMessage>();
        let handle = thread::Builder::new()
            .name(format!("{base_name}-park-d{}", device.0))
            .spawn(move || {
                ON_PARK_RECLAIMER.set(true);
                init_thread();
                while let Ok(message) = receiver.recv() {
                    match message {
                        ParkMessage::Park(work) => {
                            wait_parked_item(work, &*discarding, &*record_failure);
                        }
                        ParkMessage::Flush(done) => {
                            let _ = done.send(());
                        }
                        ParkMessage::Shutdown => break,
                    }
                }
            })
            .ok()?;
        Some(Self {
            sender,
            handle: Some(handle),
        })
    }
}

/// Blocks on any remaining parked entries inline (used only when no background worker exists).
fn drain_parked_blocking(
    pending: &mut Vec<ParkedWork>,
    discarding: &impl Fn() -> bool,
    record_failure: &impl Fn(Error),
) {
    for work in pending.drain(..) {
        wait_parked_item(work, discarding, record_failure);
    }
}

impl ReclaimerWorker {
    fn spawn(
        name: &str,
        discarding_flag: impl Fn() -> bool + Send + Sync + 'static,
        record_failure: impl Fn(Error) + Send + Sync + 'static,
        init_thread: impl Fn() + Send + Sync + 'static,
    ) -> Option<Self> {
        let discarding_flag: Arc<dyn Fn() -> bool + Send + Sync> = Arc::new(discarding_flag);
        let record_failure: Arc<dyn Fn(Error) + Send + Sync> = Arc::new(record_failure);
        let init_thread: Arc<dyn Fn() + Send + Sync> = Arc::new(init_thread);

        let (park_sender, park_receiver) = mpsc::channel::<ParkMessage>();
        let park_name = name.to_owned();
        let park_discarding = Arc::clone(&discarding_flag);
        let park_record = Arc::clone(&record_failure);
        let park_init = Arc::clone(&init_thread);
        let park_handle = thread::Builder::new()
            .name(format!("{name}-park"))
            .spawn(move || {
                // Deliberately keep `ON_RECLAIMER = false` on park threads so heavy resource
                // drops triggered by releasing parked `held` leases enqueue asynchronously onto
                // the release thread instead of stalling event reaping.
                ON_PARK_RECLAIMER.set(true);
                park_init();
                let mut lanes: HashMap<DeviceId, DeviceParkLane> = HashMap::new();
                while let Ok(message) = park_receiver.recv() {
                    match message {
                        ParkMessage::Park(work) => {
                            let Some(pending) =
                                try_complete_parked(work, &*park_discarding, &*park_record)
                            else {
                                continue;
                            };
                            let device = pending.points[0].device();
                            let lane = lanes.entry(device).or_insert_with(|| {
                                DeviceParkLane::spawn(
                                    &park_name,
                                    device,
                                    Arc::clone(&park_discarding),
                                    Arc::clone(&park_record),
                                    Arc::clone(&park_init),
                                )
                                .unwrap_or_else(|| {
                                    DeviceParkLane {
                                        sender: mpsc::channel().0,
                                        handle: None,
                                    }
                                })
                            });
                            if let Err(mpsc::SendError(ParkMessage::Park(work))) =
                                lane.sender.send(ParkMessage::Park(pending))
                            {
                                wait_parked_item(work, &*park_discarding, &*park_record);
                            }
                        }
                        ParkMessage::Flush(done) => {
                            let mut waiters = Vec::with_capacity(lanes.len());
                            for lane in lanes.values() {
                                if lane.handle.is_none() {
                                    continue;
                                }
                                let (tx, rx) = mpsc::sync_channel(1);
                                if lane.sender.send(ParkMessage::Flush(tx)).is_ok() {
                                    waiters.push(rx);
                                }
                            }
                            for rx in waiters {
                                let _ = rx.recv();
                            }
                            let _ = done.send(());
                        }
                        ParkMessage::Shutdown => break,
                    }
                }
                for mut lane in lanes.into_values() {
                    let _ = lane.sender.send(ParkMessage::Shutdown);
                    if let Some(handle) = lane.handle.take() {
                        let _ = handle.join();
                    }
                }
            })
            .ok()?;

        let (release_sender, release_receiver) = mpsc::channel::<ReleaseMessage>();
        let Ok(release_handle) = thread::Builder::new().name(name.into()).spawn(move || {
            ON_RECLAIMER.set(true);
            init_thread();
            while let Ok(message) = release_receiver.recv() {
                match message {
                    ReleaseMessage::Release(release) => {
                        if !discarding_flag()
                            && let Err(error) = release()
                        {
                            record_failure(error);
                        }
                    }
                    ReleaseMessage::Flush(done) => {
                        let _ = done.send(());
                    }
                    ReleaseMessage::Shutdown => break,
                }
            }
        }) else {
            // Avoid leaking the park thread if spawning the release thread fails.
            let _ = park_sender.send(ParkMessage::Shutdown);
            let _ = park_handle.join();
            return None;
        };

        Some(Self {
            park_sender,
            park_handle: Mutex::new(Some(park_handle)),
            release_sender,
            release_handle: Mutex::new(Some(release_handle)),
        })
    }

    fn defer_or_run(&self, release: Release, fallback: impl FnOnce(Release)) {
        if let Err(mpsc::SendError(ReleaseMessage::Release(release))) =
            self.release_sender.send(ReleaseMessage::Release(release))
        {
            fallback(release);
        }
    }

    fn park_or_run(&self, work: ParkedWork, fallback: impl FnOnce(ParkedWork)) {
        if let Err(mpsc::SendError(ParkMessage::Park(work))) =
            self.park_sender.send(ParkMessage::Park(work))
        {
            fallback(work);
        }
    }

    /// Waits for all queued parked work and releases to finish. Returns
    /// [`Error::ReclaimThreadExited`] if either background worker thread has
    /// exited or panicked before acknowledging the flush.
    fn flush_barrier(&self) -> Result<()> {
        // Flush `cuda-reclaim-park` first: dropping parked `held` values synchronously enqueues
        // any resulting deferred releases onto `release_sender`, so placing the release barrier
        // afterward covers both pre-existing and park-triggered releases.
        let (park_done, park_completed) = mpsc::sync_channel(1);
        self.park_sender
            .send(ParkMessage::Flush(park_done))
            .map_err(|_| Error::ReclaimThreadExited)?;
        park_completed
            .recv()
            .map_err(|_| Error::ReclaimThreadExited)?;

        let (release_done, release_completed) = mpsc::sync_channel(1);
        self.release_sender
            .send(ReleaseMessage::Flush(release_done))
            .map_err(|_| Error::ReclaimThreadExited)?;
        release_completed
            .recv()
            .map_err(|_| Error::ReclaimThreadExited)
    }

    /// Signals both background threads to exit after any in-flight work finishes
    /// and joins them so no background driver calls can race with context
    /// destruction at process exit.
    fn shutdown_and_join(&self) -> Result<()> {
        let _ = self.park_sender.send(ParkMessage::Shutdown);
        let _ = self.release_sender.send(ReleaseMessage::Shutdown);
        let park_handle = self
            .park_handle
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .take();
        let release_handle = self
            .release_handle
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .take();

        let mut result = Ok(());
        if let Some(handle) = park_handle
            && handle.join().is_err()
        {
            result = Err(Error::ReclaimThreadExited);
        }
        if let Some(handle) = release_handle
            && handle.join().is_err()
        {
            result = Err(Error::ReclaimThreadExited);
        }
        result
    }
}

/// Process-wide lifecycle of the `cuda-reclaim` worker thread, coordinated under a single mutex
/// so `defer()` can never race with `discard()` to spawn a new thread after teardown begins.
enum ReclaimerLifecycle {
    Idle,
    Running(Arc<ReclaimerWorker>),
    Unavailable,
    Discarding,
}

static LIFECYCLE: Mutex<ReclaimerLifecycle> = Mutex::new(ReclaimerLifecycle::Idle);

thread_local! {
    /// Whether this thread is the `cuda-reclaim` release thread: a release it runs that defers
    /// another (the last lease of an owner, dropped by a release, drops the owner, whose release
    /// defers in turn) runs that one at once, inside the first, so a flush that waited for the
    /// first waited for both.
    static ON_RECLAIMER: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };

    /// Whether this thread is the `cuda-reclaim-park` polling thread: a nested [`park`] triggered
    /// while dropping parked `held` values runs inline so [`flush`] covers it, while
    /// `ON_RECLAIMER` remains `false` so heavy releases defer asynchronously onto `cuda-reclaim`.
    static ON_PARK_RECLAIMER: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

fn worker_for_enqueue() -> Option<Arc<ReclaimerWorker>> {
    let mut state = LIFECYCLE.lock().unwrap_or_else(PoisonError::into_inner);
    match &*state {
        ReclaimerLifecycle::Running(worker) => Some(Arc::clone(worker)),
        ReclaimerLifecycle::Unavailable | ReclaimerLifecycle::Discarding => None,
        ReclaimerLifecycle::Idle => {
            if discarding() {
                *state = ReclaimerLifecycle::Discarding;
                return None;
            }
            match ReclaimerWorker::spawn(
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
            ) {
                Some(worker) => {
                    let worker = Arc::new(worker);
                    *state = ReclaimerLifecycle::Running(Arc::clone(&worker));
                    Some(worker)
                }
                None => {
                    *state = ReclaimerLifecycle::Unavailable;
                    None
                }
            }
        }
    }
}

fn current_worker() -> Option<Arc<ReclaimerWorker>> {
    let state = LIFECYCLE.lock().unwrap_or_else(PoisonError::into_inner);
    match &*state {
        ReclaimerLifecycle::Running(worker) => Some(Arc::clone(worker)),
        ReclaimerLifecycle::Idle
        | ReclaimerLifecycle::Unavailable
        | ReclaimerLifecycle::Discarding => None,
    }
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
    match worker_for_enqueue() {
        Some(worker) => worker.defer_or_run(release, |r| {
            if !discarding() {
                relaxed(|| run_in(&FAILURES, r));
            }
        }),
        None => {
            if !discarding() {
                relaxed(|| run_in(&FAILURES, release));
            }
        }
    }
}

/// What a faulted device's unfinished work held: kept for the process's life, since no
/// observation will ever state that the work stopped using it ([`park`]).
static QUARANTINE: Mutex<Vec<Box<dyn Any + Send>>> = Mutex::new(Vec::new());

/// Keeps `held` for the process's life: what device work may still use, when no point can ever
/// be observed behind that work (a point's wait failed, or no point could be recorded on a
/// faulted context), is never released.
pub fn quarantine<H: Send + 'static>(held: H) {
    if discarding() {
        drop(held);
        return;
    }
    lock(&QUARANTINE).push(Box::new(held));
}

/// Parks `held`, what unfinished device work uses (its leases, a recording), until the device
/// passed every one of `points`, the points recorded behind that work, and then drops it: the
/// reclaimer polls parked points non-blockingly between ordinary releases so long-running work on
/// one GPU never head-of-line blocks releases or parks belonging to other devices.
///
/// When a point's poll/wait fails (the device faulted), the work's end is unknowable: `held` is
/// quarantined for the process's life instead of dropped, and the failure is recorded as a
/// deferred release's ([`flush`] reports it). At process exit ([`discarding`]) nothing is
/// observed and `held` drops with the release.
pub fn park<H: Send + 'static>(points: Vec<crate::Point>, held: H) {
    if discarding() {
        drop(held);
        return;
    }
    let work = ParkedWork {
        points,
        held: Box::new(held),
    };
    let run_inline = |work: ParkedWork| {
        if discarding() {
            drop(work);
            return;
        }
        relaxed(|| {
            let mut single = vec![work];
            drain_parked_blocking(&mut single, &discarding, &|error| {
                record_in(&FAILURES, error)
            });
        });
    };
    if ON_RECLAIMER.get() || ON_PARK_RECLAIMER.get() {
        run_inline(work);
        return;
    }
    match worker_for_enqueue() {
        Some(worker) => worker.park_or_run(work, run_inline),
        None => run_inline(work),
    }
}

/// Stops running queued releases, waits for any in-flight release to finish,
/// joins the `cuda-reclaim` background thread (without spawning one if it was
/// never started), and drains [`QUARANTINE`] while [`discarding`] is `true` so
/// no retained [`crate::PrimaryContext`] or VMM wrapper outlives
/// [`crate::PrimaryContext::reset_all`].
pub(crate) fn discard() -> Result<()> {
    let worker = {
        let mut state = LIFECYCLE.lock().unwrap_or_else(PoisonError::into_inner);
        DISCARDING.store(true, Ordering::Release);
        let previous = std::mem::replace(&mut *state, ReclaimerLifecycle::Discarding);
        match previous {
            ReclaimerLifecycle::Running(worker) => Some(worker),
            ReclaimerLifecycle::Idle
            | ReclaimerLifecycle::Unavailable
            | ReclaimerLifecycle::Discarding => None,
        }
    };
    let stopped = match worker {
        Some(worker) => worker.shutdown_and_join(),
        None => Ok(()),
    };
    let quarantined =
        std::mem::take(&mut *QUARANTINE.lock().unwrap_or_else(PoisonError::into_inner));
    drop(quarantined);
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
    let barrier = match current_worker() {
        Some(worker) => worker.flush_barrier(),
        None => Ok(()),
    };
    let failures = take_failures(&FAILURES);
    barrier.and(failures)
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::sync::atomic::AtomicUsize;
    use std::time::Duration;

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
        // Case 1: worker already exited before `flush_barrier` sends `Flush`.
        let worker = ReclaimerWorker::spawn("test-reclaim-dead", || false, |_| {}, || {}).unwrap();
        worker.shutdown_and_join().unwrap();
        assert!(matches!(
            worker.flush_barrier(),
            Err(Error::ReclaimThreadExited)
        ));

        // Case 2: park receiver accepts `ParkMessage::Flush` and drops the reply sender without
        // replying (simulating a park thread exit/panic mid-flush).
        let (park_sender, park_receiver) = mpsc::channel::<ParkMessage>();
        let park_handle = thread::spawn(move || {
            let _msg = park_receiver.recv();
        });
        let (release_sender, release_receiver) = mpsc::channel::<ReleaseMessage>();
        let release_handle = thread::spawn(move || {
            while let Ok(msg) = release_receiver.recv() {
                if matches!(msg, ReleaseMessage::Shutdown) {
                    break;
                }
            }
        });
        let worker = ReclaimerWorker {
            park_sender,
            park_handle: Mutex::new(Some(park_handle)),
            release_sender,
            release_handle: Mutex::new(Some(release_handle)),
        };
        assert!(matches!(
            worker.flush_barrier(),
            Err(Error::ReclaimThreadExited)
        ));
        worker.shutdown_and_join().unwrap();

        // Case 3: park thread replies cleanly, then release receiver accepts
        // `ReleaseMessage::Flush` and drops the reply sender without replying.
        let (park_sender, park_receiver) = mpsc::channel::<ParkMessage>();
        let park_handle = thread::spawn(move || {
            while let Ok(msg) = park_receiver.recv() {
                match msg {
                    ParkMessage::Flush(done) => {
                        let _ = done.send(());
                    }
                    ParkMessage::Shutdown => break,
                    ParkMessage::Park(_) => {}
                }
            }
        });
        let (release_sender, release_receiver) = mpsc::channel::<ReleaseMessage>();
        let release_handle = thread::spawn(move || {
            let _msg = release_receiver.recv();
        });
        let worker = ReclaimerWorker {
            park_sender,
            park_handle: Mutex::new(Some(park_handle)),
            release_sender,
            release_handle: Mutex::new(Some(release_handle)),
        };
        assert!(matches!(
            worker.flush_barrier(),
            Err(Error::ReclaimThreadExited)
        ));
        worker.shutdown_and_join().unwrap();
    }

    #[test]
    fn park_progresses_immediately_while_release_thread_is_blocked() {
        struct SignalOnDrop(Option<SyncSender<()>>);
        impl Drop for SignalOnDrop {
            fn drop(&mut self) {
                if let Some(tx) = self.0.take() {
                    let _ = tx.send(());
                }
            }
        }

        let worker =
            ReclaimerWorker::spawn("test-reclaim-decoupled", || false, |_| {}, || {}).unwrap();

        let (release_entered_tx, release_entered_rx) = mpsc::sync_channel(1);
        let (unblock_release_tx, unblock_release_rx) = mpsc::sync_channel(1);
        worker.defer_or_run(
            Box::new(move || {
                let _ = release_entered_tx.send(());
                let _ = unblock_release_rx.recv();
                Ok(())
            }),
            |_| unreachable!(),
        );
        // Confirm the release thread is actively blocked inside a heavy release.
        release_entered_rx.recv().unwrap();

        // Submit a ready parked item (empty point list requires no CUDA call) and verify its
        // held lease drops immediately while the release thread remains blocked.
        let (park_dropped_tx, park_dropped_rx) = mpsc::sync_channel(1);
        worker.park_or_run(
            ParkedWork {
                points: Vec::new(),
                held: Box::new(SignalOnDrop(Some(park_dropped_tx))),
            },
            |_| unreachable!(),
        );
        park_dropped_rx
            .recv_timeout(Duration::from_secs(2))
            .expect("ready parked work must drop without waiting for a blocked release");

        unblock_release_tx.send(()).unwrap();
        worker.flush_barrier().unwrap();
        worker.shutdown_and_join().unwrap();
    }

    #[test]
    fn flush_covers_releases_deferred_by_parked_drop() {
        struct DeferOnDrop {
            park_saw_on_reclaimer: Arc<AtomicBool>,
            release_saw_on_reclaimer: Arc<AtomicBool>,
            ran: Arc<AtomicUsize>,
        }
        impl Drop for DeferOnDrop {
            fn drop(&mut self) {
                self.park_saw_on_reclaimer
                    .store(ON_RECLAIMER.get(), Ordering::Release);
                let ran = Arc::clone(&self.ran);
                let release_flag = Arc::clone(&self.release_saw_on_reclaimer);
                defer(move || {
                    release_flag.store(ON_RECLAIMER.get(), Ordering::Release);
                    ran.fetch_add(1, Ordering::AcqRel);
                    Ok(())
                });
            }
        }

        let park_saw_on_reclaimer = Arc::new(AtomicBool::new(true));
        let release_saw_on_reclaimer = Arc::new(AtomicBool::new(false));
        let ran = Arc::new(AtomicUsize::new(0));
        park(
            Vec::new(),
            DeferOnDrop {
                park_saw_on_reclaimer: Arc::clone(&park_saw_on_reclaimer),
                release_saw_on_reclaimer: Arc::clone(&release_saw_on_reclaimer),
                ran: Arc::clone(&ran),
            },
        );

        flush().unwrap();
        assert_eq!(ran.load(Ordering::Acquire), 1);
        assert!(
            !park_saw_on_reclaimer.load(Ordering::Acquire),
            "parked drop must not run with ON_RECLAIMER=true"
        );
        assert!(
            release_saw_on_reclaimer.load(Ordering::Acquire),
            "deferred release triggered by parked drop must execute on cuda-reclaim"
        );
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
