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
//! ordered directly onto per-device interrupt-driven waiter threads
//! (`cuda-reclaim-park-d<N>`): each lane sleeps inside `cuEventSynchronize`
//! (zero polling) until its device's recorded [`crate::Point`]s pass and drops
//! the parked leases as soon as every participating device finishes, without
//! ever waiting behind slow or blocking VMM / Storage Server releases on
//! `cuda-reclaim`. Any heavy resource release triggered when dropping a
//! parked item's `held` value defers asynchronously onto `cuda-reclaim`. What
//! work whose end can never be observed held is quarantined for the process's
//! life ([`quarantine`]), never released.
//!
//! [`flush`] drains parked work first and then waits for every release queued
//! so far (including releases deferred by parked drops) and reports failures;
//! the worker calls it last during shutdown.
//!
//! A caller that states a release to another party (a give-back of storage the
//! Storage Server then grants to someone else) queues it with
//! [`defer_observed`] and waits on the returned [`Completion`]: the release
//! thread signals it once that one release ran, so the statement follows the
//! driver's own free and waits for nothing else the process queued.

use std::any::Any;
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Sender, SyncSender};
use std::sync::{Arc, Mutex, PoisonError};
use std::thread::{self, JoinHandle};

use crate::driver::driver;
use crate::step_slack::StepSlack;
use crate::sys::cuda as sys;
use crate::{Admission, Background, DeviceId, Error, Reclaim, Result, lock};

/// A release: the driver calls it makes run with the release thread's [`Reclaim`] capability,
/// which excludes `reclaim::flush`, `Completion::wait`, `private::flush_releases`,
/// `private::lock_device_window`, and `MeasuredWindow` at compile time.
type Release = Box<dyn FnOnce(&Reclaim) -> Result<()> + Send>;

/// Shared lease container split across one or more per-device waiter lanes: drops the held leases
/// once every device's recorded points complete, or moves them into [`QUARANTINE`] immediately if
/// any device faults.
struct SharedHeld(Mutex<Option<Box<dyn Any + Send>>>);

impl SharedHeld {
    fn new(held: Box<dyn Any + Send>) -> Arc<Self> {
        Arc::new(Self(Mutex::new(Some(held))))
    }

    fn quarantine(&self) {
        if let Some(held) = self.0.lock().unwrap_or_else(PoisonError::into_inner).take() {
            quarantine(held);
        }
    }
}

/// Unfinished device work parked on one device lane until its points complete.
struct ParkedWork {
    points: Vec<crate::Point>,
    held: Arc<SharedHeld>,
}

enum ParkMessage {
    Park(ParkedWork),
    Flush(SyncSender<()>),
    Shutdown,
}

/// One release queued on the release thread and, when its end is observed, the channel on which
/// the release thread delivers its outcome.
struct QueuedRelease {
    release: Release,
    done: Option<SyncSender<Result<()>>>,
}

impl QueuedRelease {
    fn unobserved(release: Release) -> Self {
        Self {
            release,
            done: None,
        }
    }

    /// Runs the release and delivers its outcome to the [`Completion`] that observes it. The
    /// failure of a release nobody observes (none was asked for, or the observer dropped its
    /// completion) goes to `record`, so [`flush`] still reports it.
    fn run(self, reclaim: &Reclaim, record: &(impl Fn(Error) + ?Sized)) {
        let outcome = (self.release)(reclaim);

        let unobserved = match self.done {
            Some(done) => match done.send(outcome) {
                Ok(()) => return,
                Err(mpsc::SendError(outcome)) => outcome,
            },
            None => outcome,
        };

        if let Err(error) = unobserved {
            record(error);
        }
    }
}

enum ReleaseMessage {
    Release(QueuedRelease),
    Flush(SyncSender<()>),
    Shutdown,
}

/// The end of one release queued by [`defer_observed`].
///
/// The release thread signals the completion right after it ran the release, so [`Self::wait`]
/// returns exactly when the storage the release frees is back at the driver. Dropping a
/// completion without waiting leaves the release queued; its failure is then recorded for
/// [`flush`] as that of a plain [`defer`].
#[must_use = "a release's end is observed only by waiting on its completion"]
pub struct Completion(Option<mpsc::Receiver<Result<()>>>);

impl Completion {
    /// The completion of no release: nothing was queued, and [`Self::wait`] returns at once.
    pub fn done() -> Self {
        Self(None)
    }

    /// Blocks until the release thread ran the release and returns the release's own outcome.
    ///
    /// # Errors
    ///
    /// The release's failure (what it was to free stays allocated until the process exits), or
    /// [`Error::ReclaimThreadExited`] when the release will never run: the release thread could
    /// not be reached, or the process is discarding its releases to exit.
    pub fn wait(self, _background: &Background) -> Result<()> {
        match self.0 {
            Some(ended) if ON_RECLAIMER.get() => {
                // On `cuda-reclaim`, an inline nested `defer_observed` already delivered its
                // result before returning; blocking on a completion queued ahead/behind on the
                // same release thread would self-deadlock.
                match ended.try_recv() {
                    Ok(outcome) => outcome,
                    Err(mpsc::TryRecvError::Empty) => Err(Error::invalid(
                        "reclaim::Completion::wait called on cuda-reclaim for an incomplete external release",
                    )),
                    Err(mpsc::TryRecvError::Disconnected) => Err(Error::ReclaimThreadExited),
                }
            }
            Some(ended) => ended.recv().map_err(|_| Error::ReclaimThreadExited)?,
            None => Ok(()),
        }
    }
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

/// Failures recorded by the background reclaimer or when enqueueing onto the
/// reclaimer fails since the previous flush: their count and the first one.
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

/// Background reclaimer worker state, dispatching directly onto lazily spawned
/// per-device interrupt-driven waiter threads (`<name>-park-d<N>`, blocking in
/// `cuEventSynchronize`), one `<name>` thread for GPU VRAM / VMM / Storage Server
/// releases awaited by [`flush`], and one dedicated `<name>-host` thread for
/// host-memory-only unregistrations (`cuMemHostUnregister`, zero GPU VRAM) so slow
/// Linux/CUDA MMU shootdowns never head-of-line block GPU VRAM [`flush`] callers
/// (`Epoch` teardown, `grow_step_pages`, `settle_process`, or `WeightBinding` locks).
struct ReclaimerWorker {
    name: String,
    discarding_flag: Arc<dyn Fn() -> bool + Send + Sync>,
    record_failure: Arc<dyn Fn(Error) + Send + Sync>,
    init_thread: Arc<dyn Fn() + Send + Sync>,
    shutting_down: AtomicBool,
    park_lanes: Mutex<HashMap<DeviceId, DeviceParkLane>>,
    release_sender: Sender<ReleaseMessage>,
    release_handle: Mutex<Option<JoinHandle<()>>>,
    host_sender: Sender<ReleaseMessage>,
    host_handle: Mutex<Option<JoinHandle<()>>>,
}

/// Waits for every point in `work` via blocking `cuEventSynchronize` (kernel interrupt wakeup,
/// zero polling) and releases this lane's share of `work.held` once all points pass, quarantining
/// `work.held` on device fault.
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
            held.quarantine();
            record_failure(error);
            return;
        }
    }
    drop(held);
}

/// Quarantines a [`ParkedWork`] slice whose device waiter lane could not be reached so neither
/// `cuEventSynchronize` nor premature lease release runs on the calling/inference thread, and
/// reports [`Error::ReclaimThreadExited`] explicitly.
fn quarantine_unparked(
    work: ParkedWork,
    discarding: &(impl Fn() -> bool + ?Sized),
    record_failure: &(impl Fn(Error) + ?Sized),
) {
    if discarding() {
        drop(work);
        return;
    }
    let ParkedWork { points, held } = work;
    held.quarantine();
    quarantine(points);
    record_failure(Error::ReclaimThreadExited);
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
                // Keep `ON_RECLAIMER = false` on park lanes so heavy resource drops triggered by
                // releasing parked leases enqueue asynchronously onto the release thread instead
                // of stalling event reaping.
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

/// Groups `points` by distinct [`DeviceId`] while preserving first-seen device order.
fn group_points_by_device(points: Vec<crate::Point>) -> Vec<(DeviceId, Vec<crate::Point>)> {
    let mut grouped: Vec<(DeviceId, Vec<crate::Point>)> = Vec::new();
    for point in points {
        let device = point.device();
        if let Some((_, bucket)) = grouped.iter_mut().find(|(dev, _)| *dev == device) {
            bucket.push(point);
        } else {
            grouped.push((device, vec![point]));
        }
    }
    grouped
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

        let (release_sender, release_receiver) = mpsc::channel::<ReleaseMessage>();
        let rel_discarding = Arc::clone(&discarding_flag);
        let rel_record = Arc::clone(&record_failure);
        let rel_init = Arc::clone(&init_thread);
        // Nothing a release frees is awaited by a step: every driver call of the release thread
        // enters in the slack of the online steps in flight, holding only `&Reclaim` so deferred
        // releases cannot flush the reclaimer or acquire device measurement windows.
        let release_handle = thread::Builder::new()
            .name(name.into())
            .spawn(move || {
                let reclaim = Reclaim::new(Admission::Slack(StepSlack::new()));
                ON_RECLAIMER.set(true);
                rel_init();
                while let Ok(message) = release_receiver.recv() {
                    match message {
                        ReleaseMessage::Release(queued) => {
                            // A release skipped at process exit is dropped unrun, which ends
                            // its completion with `ReclaimThreadExited`.
                            if !rel_discarding() {
                                queued.run(&reclaim, &*rel_record);
                            }
                        }
                        ReleaseMessage::Flush(done) => {
                            let _ = done.send(());
                        }
                        ReleaseMessage::Shutdown => break,
                    }
                }
            })
            .ok()?;

        let (host_sender, host_receiver) = mpsc::channel::<ReleaseMessage>();
        let host_discarding = Arc::clone(&discarding_flag);
        let host_record = Arc::clone(&record_failure);
        let host_init = Arc::clone(&init_thread);
        let host_handle =
            match thread::Builder::new()
                .name(format!("{name}-host"))
                .spawn(move || {
                    let reclaim = Reclaim::new(Admission::Slack(StepSlack::new()));
                    ON_HOST_RECLAIMER.set(true);
                    host_init();
                    while let Ok(message) = host_receiver.recv() {
                        match message {
                            ReleaseMessage::Release(queued) => {
                                if !host_discarding() {
                                    queued.run(&reclaim, &*host_record);
                                }
                            }
                            ReleaseMessage::Flush(done) => {
                                let _ = done.send(());
                            }
                            ReleaseMessage::Shutdown => break,
                        }
                    }
                }) {
                Ok(handle) => handle,
                Err(_) => {
                    let _ = release_sender.send(ReleaseMessage::Shutdown);
                    let _ = release_handle.join();
                    return None;
                }
            };

        Some(Self {
            name: name.to_owned(),
            discarding_flag,
            record_failure,
            init_thread,
            shutting_down: AtomicBool::new(false),
            park_lanes: Mutex::new(HashMap::new()),
            release_sender,
            release_handle: Mutex::new(Some(release_handle)),
            host_sender,
            host_handle: Mutex::new(Some(host_handle)),
        })
    }

    /// Enqueues `queued` onto the background `cuda-reclaim` thread without executing any CUDA
    /// driver call on the calling thread. If the worker has exited, quarantines its release (so
    /// dropping captured handles never runs CUDA synchronously on an inference thread) and
    /// records [`Error::ReclaimThreadExited`] explicitly.
    ///
    /// The completion channel of a quarantined release is dropped, so an observer's wait ends
    /// with [`Error::ReclaimThreadExited`] instead of never ending.
    fn enqueue(&self, queued: QueuedRelease) {
        if let Err(mpsc::SendError(ReleaseMessage::Release(queued))) =
            self.release_sender.send(ReleaseMessage::Release(queued))
            && !(self.discarding_flag)()
        {
            let QueuedRelease { release, done } = queued;
            quarantine(release);
            drop(done);
            (self.record_failure)(Error::ReclaimThreadExited);
        }
    }

    /// Enqueues a host-memory-only unregistration onto the dedicated `<name>-host` lane so slow
    /// `cuMemHostUnregister` MMU shootdowns never block GPU VRAM [`Self::flush_barrier`].
    fn enqueue_host(&self, queued: QueuedRelease) {
        if let Err(mpsc::SendError(ReleaseMessage::Release(queued))) =
            self.host_sender.send(ReleaseMessage::Release(queued))
            && !(self.discarding_flag)()
        {
            let QueuedRelease { release, done } = queued;
            quarantine(release);
            drop(done);
            (self.record_failure)(Error::ReclaimThreadExited);
        }
    }

    /// Returns a sender for `device`'s dedicated interrupt-driven waiter lane, spawning it lazily
    /// outside the lane map lock on first use. Never caches a dead lane if thread creation fails.
    fn lane_sender(&self, device: DeviceId) -> Option<Sender<ParkMessage>> {
        if self.shutting_down.load(Ordering::Acquire) {
            return None;
        }
        {
            let lanes = self
                .park_lanes
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            if let Some(lane) = lanes.get(&device) {
                return Some(lane.sender.clone());
            }
        }
        let spawned = DeviceParkLane::spawn(
            &self.name,
            device,
            Arc::clone(&self.discarding_flag),
            Arc::clone(&self.record_failure),
            Arc::clone(&self.init_thread),
        )?;
        let mut lanes = self
            .park_lanes
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if self.shutting_down.load(Ordering::Acquire) {
            drop(lanes);
            let _ = spawned.sender.send(ParkMessage::Shutdown);
            if let Some(handle) = spawned.handle {
                let _ = handle.join();
            }
            return None;
        }
        if let Some(existing) = lanes.get(&device) {
            let sender = existing.sender.clone();
            drop(lanes);
            let _ = spawned.sender.send(ParkMessage::Shutdown);
            if let Some(handle) = spawned.handle {
                let _ = handle.join();
            }
            return Some(sender);
        }
        let sender = spawned.sender.clone();
        lanes.insert(device, spawned);
        Some(sender)
    }

    /// Dispatches `work` directly to per-device waiter lanes (one lane per distinct device in
    /// `work.points`, sharing `work.held` so leases drop only once every device completes)
    /// without invoking `cuEventQuery` or `cuEventSynchronize` on the calling thread. If any device
    /// lane cannot be spawned or has exited, quarantines `work` and records
    /// [`Error::ReclaimThreadExited`] explicitly instead of blocking the caller.
    fn enqueue_park(&self, work: ParkedWork) {
        if (self.discarding_flag)() {
            drop(work);
            return;
        }
        if work.points.is_empty() {
            drop(work.held);
            return;
        }
        let ParkedWork { points, held } = work;
        for (device, dev_points) in group_points_by_device(points) {
            let slice = ParkedWork {
                points: dev_points,
                held: Arc::clone(&held),
            };
            match self.lane_sender(device) {
                Some(sender) => {
                    if let Err(mpsc::SendError(ParkMessage::Park(slice))) =
                        sender.send(ParkMessage::Park(slice))
                    {
                        quarantine_unparked(slice, &*self.discarding_flag, &*self.record_failure);
                    }
                }
                None => quarantine_unparked(slice, &*self.discarding_flag, &*self.record_failure),
            }
        }
    }

    /// Waits for all queued parked work across every active per-device lane and all queued
    /// releases to finish. Returns [`Error::ReclaimThreadExited`] if any active park lane or the
    /// release worker thread has exited or panicked before acknowledging the flush.
    ///
    /// Preserves the strict acyclic wait order `external caller -> park lanes -> cuda-reclaim`:
    /// - On `cuda-reclaim` (`ON_RECLAIMER`), every release queued before the active callback has
    ///   already completed and every nested `defer()` / `park()` runs synchronously inline, so
    ///   returning immediately avoids self-deadlocking the release queue or AB-BA against park
    ///   lanes.
    /// - On a per-device park lane (`ON_PARK_RECLAIMER`), nested `park()` runs inline, so skip
    ///   the park-lane barrier (which would self-deadlock this lane) and flush only the downstream
    ///   `cuda-reclaim` release queue.
    fn flush_barrier(&self) -> Result<()> {
        if ON_RECLAIMER.get() {
            return Ok(());
        }
        if !ON_PARK_RECLAIMER.get() {
            // Flush per-device park lanes first: dropping parked `held` values synchronously
            // enqueues any resulting deferred releases onto `release_sender`, so placing the
            // release barrier afterward covers both pre-existing and park-triggered releases.
            let lane_senders: Vec<Sender<ParkMessage>> = {
                let lanes = self
                    .park_lanes
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner);
                lanes.values().map(|lane| lane.sender.clone()).collect()
            };
            let mut waiters = Vec::with_capacity(lane_senders.len());
            for sender in lane_senders {
                let (tx, rx) = mpsc::sync_channel(1);
                sender
                    .send(ParkMessage::Flush(tx))
                    .map_err(|_| Error::ReclaimThreadExited)?;
                waiters.push(rx);
            }
            for rx in waiters {
                rx.recv().map_err(|_| Error::ReclaimThreadExited)?;
            }
        }

        let (release_done, release_completed) = mpsc::sync_channel(1);
        self.release_sender
            .send(ReleaseMessage::Flush(release_done))
            .map_err(|_| Error::ReclaimThreadExited)?;
        release_completed
            .recv()
            .map_err(|_| Error::ReclaimThreadExited)
    }

    /// Signals every per-device park lane and the release thread to exit after any in-flight work
    /// finishes and joins them so no background driver calls can race with context destruction at
    /// process exit.
    fn shutdown_and_join(&self) -> Result<()> {
        self.shutting_down.store(true, Ordering::Release);
        let lanes: Vec<DeviceParkLane> = {
            let mut map = self
                .park_lanes
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            map.drain().map(|(_, lane)| lane).collect()
        };
        for lane in &lanes {
            let _ = lane.sender.send(ParkMessage::Shutdown);
        }
        let _ = self.release_sender.send(ReleaseMessage::Shutdown);
        let _ = self.host_sender.send(ReleaseMessage::Shutdown);

        let mut result = Ok(());
        for mut lane in lanes {
            if let Some(handle) = lane.handle.take()
                && handle.join().is_err()
            {
                result = Err(Error::ReclaimThreadExited);
            }
        }
        let release_handle = self
            .release_handle
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .take();
        if let Some(handle) = release_handle
            && handle.join().is_err()
        {
            result = Err(Error::ReclaimThreadExited);
        }
        let host_handle = self
            .host_handle
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .take();
        if let Some(handle) = host_handle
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

    /// Whether this thread is one of the per-device `cuda-reclaim-park-d<N>` waiter lanes: a
    /// nested [`park`] triggered while dropping parked `held` values runs inline so [`flush`]
    /// covers it, while `ON_RECLAIMER` remains `false` so heavy releases defer asynchronously onto
    /// `cuda-reclaim`.
    static ON_PARK_RECLAIMER: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };

    /// Whether this thread is the dedicated `cuda-reclaim-host` host-unregistration lane.
    static ON_HOST_RECLAIMER: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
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
/// before it, and returns without waiting for it or invoking any CUDA driver
/// call on the calling thread. If the reclaimer thread could not be started or
/// has exited, `release` is quarantined (never executed synchronously on an
/// inference thread) and [`Error::ReclaimThreadExited`] is recorded so
/// [`flush`] surfaces it explicitly. A release deferred by a release the
/// reclaimer runs (an owner whose last lease a release returned) runs at once,
/// inside it, so [`flush`] covers it.
///
/// A release frees what no lease is held of any more: the last share of its
/// owner dropped, and each use returned its lease only once observed ended.
pub fn defer(release: impl FnOnce(&Reclaim) -> Result<()> + Send + 'static) {
    queue(QueuedRelease::unobserved(Box::new(release)));
}

/// Queues a host-memory-only unregistration (such as `cuMemHostUnregister`, which holds zero GPU
/// VRAM) on the dedicated `cuda-reclaim-host` lane so its per-call Linux/CUDA MMU shootdown never
/// head-of-line blocks GPU VRAM releases or [`flush`] callers (`Epoch` teardown,
/// `grow_step_pages`, `settle_process`, or `WeightBinding` structural locks).
///
/// Process teardown ([`discard`]) still joins `cuda-reclaim-host` cleanly before
/// [`crate::PrimaryContext::reset_all`].
pub fn defer_host(release: impl FnOnce(&Reclaim) -> Result<()> + Send + 'static) {
    let queued = QueuedRelease::unobserved(Box::new(release));
    if discarding() {
        return;
    }
    if ON_HOST_RECLAIMER.get() {
        let reclaim = Reclaim::new(Admission::Slack(StepSlack::new()));
        queued.run(&reclaim, &|error| record_in(&FAILURES, error));
        return;
    }
    match worker_for_enqueue() {
        Some(worker) => worker.enqueue_host(queued),
        None => {
            if !discarding() {
                let QueuedRelease { release, done } = queued;
                quarantine(release);
                drop(done);
                record_in(&FAILURES, Error::ReclaimThreadExited);
            }
        }
    }
}

/// Queues `release` as [`defer`] does and returns the [`Completion`] the release thread signals
/// once it ran this release, with the release's outcome.
///
/// The caller waits on the completion before it states the release to another party, off any
/// thread that serves inference steps: the wait lasts until the driver took the storage back,
/// behind every release queued earlier. An observed release's failure is the observer's to
/// handle and is not recorded for [`flush`].
pub fn defer_observed(release: impl FnOnce(&Reclaim) -> Result<()> + Send + 'static) -> Completion {
    let (done, ended) = mpsc::sync_channel(1);

    queue(QueuedRelease {
        release: Box::new(release),
        done: Some(done),
    });

    Completion(Some(ended))
}

/// Hands `queued` to the release thread, or runs it at once on the release thread itself.
/// A release that can never run (process exit, no release thread) drops its completion channel.
fn queue(queued: QueuedRelease) {
    if discarding() {
        return;
    }
    if ON_RECLAIMER.get() {
        // The release thread runs a release that a release of its own deferred inside that
        // one, with the release-only capability the thread's releases run with.
        let reclaim = Reclaim::new(Admission::Slack(StepSlack::new()));
        queued.run(&reclaim, &|error| record_in(&FAILURES, error));
        return;
    }
    match worker_for_enqueue() {
        Some(worker) => worker.enqueue(queued),
        None => {
            if !discarding() {
                let QueuedRelease { release, done } = queued;
                quarantine(release);
                drop(done);
                record_in(&FAILURES, Error::ReclaimThreadExited);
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

/// Parks `held`, what unfinished device work uses (its leases, a recording), until every device
/// has passed all of `points`, the points recorded behind that work, and then drops it: each
/// device's points wait directly on that device's interrupt-driven `cuEventSynchronize` lane so
/// long-running work on one GPU never head-of-line blocks releases or parks belonging to other
/// devices, and the calling/inference thread never performs `cuEventQuery` or
/// `cuEventSynchronize`.
///
/// When a point's wait fails (the device faulted), or if the reclaimer worker/lane cannot be
/// reached, `held` is quarantined for the process's life instead of dropped or awaited inline,
/// and the failure is recorded explicitly so [`flush`] reports it. At process exit
/// ([`discarding`]) nothing is observed and `held` drops with the release.
pub fn park<H: Send + 'static>(points: Vec<crate::Point>, held: H) {
    if discarding() {
        drop(held);
        return;
    }
    let work = ParkedWork {
        points,
        held: SharedHeld::new(Box::new(held)),
    };
    if ON_RECLAIMER.get() || ON_PARK_RECLAIMER.get() {
        relaxed(|| {
            wait_parked_item(work, &discarding, &|error| record_in(&FAILURES, error));
        });
        return;
    }
    match worker_for_enqueue() {
        Some(worker) => worker.enqueue_park(work),
        None => quarantine_unparked(work, &discarding, &|error| record_in(&FAILURES, error)),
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

/// Whether the calling thread is the `cuda-reclaim` or `cuda-reclaim-host` release worker thread.
///
/// Deferred release callbacks running on `cuda-reclaim` or `cuda-reclaim-host` receive only
/// `&Reclaim` (excluding `lock_device_window`, `MeasuredWindow`, `reclaim::flush`, and
/// `Completion::wait` at compile time); this query also backs runtime defense-in-depth guards in
/// `driver_gate` and `background`.
pub(crate) fn on_reclaimer() -> bool {
    ON_RECLAIMER.get() || ON_HOST_RECLAIMER.get()
}

/// Whether the calling thread is one of the per-device `cuda-reclaim-park-d<N>` waiter lanes.
pub(crate) fn on_park_reclaimer() -> bool {
    ON_PARK_RECLAIMER.get()
}

/// Waits until every release queued before this call has run, and every
/// release those deferred in turn.
///
/// Re-entrant on `cuda-reclaim` (`ON_RECLAIMER`) and per-device park lanes (`ON_PARK_RECLAIMER`)
/// without self-deadlocking: on `cuda-reclaim`, prior releases have already completed and nested
/// `defer()` / `park()` execute inline, so `flush` immediately drains recorded failures.
///
/// # Errors
///
/// Returns [`Error::ReclaimThreadExited`] if the background `cuda-reclaim`
/// thread has exited or panicked, or [`Error::Reclaim`] if any deferred
/// release failed since the previous flush (the failed storage remains
/// allocated until process exit).
pub fn flush(_background: &Background) -> Result<()> {
    if ON_RECLAIMER.get() {
        return take_failures(&FAILURES);
    }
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
        crate::background::run(crate::Admission::Immediate, |background| {
            let ran = Arc::new(AtomicUsize::new(0));
            let inner = Arc::clone(&ran);
            defer(move |_background| {
                defer(move |_background| {
                    inner.fetch_add(1, Ordering::AcqRel);
                    Ok(())
                });
                Ok(())
            });
            flush(background).unwrap();
            assert_eq!(ran.load(Ordering::Acquire), 1);
        })
    }

    /// Queues `release` on `worker` as a release nobody observes.
    fn enqueue_release(worker: &ReclaimerWorker, release: Release) {
        worker.enqueue(QueuedRelease::unobserved(release));
    }

    /// Queues `release` on `worker` as an observed release and returns its completion.
    fn observe(
        worker: &ReclaimerWorker,
        release: impl FnOnce(&Reclaim) -> Result<()> + Send + 'static,
    ) -> Completion {
        let (done, ended) = mpsc::sync_channel(1);
        worker.enqueue(QueuedRelease {
            release: Box::new(release),
            done: Some(done),
        });
        Completion(Some(ended))
    }

    #[test]
    fn a_completion_ends_once_its_release_ran_and_carries_its_outcome() {
        crate::background::run(crate::Admission::Immediate, |background| {
            let failures = Arc::new(Mutex::new((0usize, None)));
            let failures_cb = Arc::clone(&failures);
            let worker = ReclaimerWorker::spawn(
                "test-reclaim-observed",
                || false,
                move |err| record_in(&failures_cb, err),
                || {},
            )
            .unwrap();

            let ran = Arc::new(AtomicUsize::new(0));
            let ran_cb = Arc::clone(&ran);
            let completion = observe(&worker, move |_background| {
                ran_cb.fetch_add(1, Ordering::AcqRel);
                Ok(())
            });
            completion.wait(background).unwrap();
            assert_eq!(
                ran.load(Ordering::Acquire),
                1,
                "the wait must not return before the release ran"
            );

            // The observer receives its release's failure; a flush does not report it again.
            let failed = observe(&worker, |_background| Err(Error::invalid("boom")));
            assert!(failed.wait(background).is_err());
            worker.flush_barrier().unwrap();
            assert!(take_failures(&failures).is_ok());

            assert!(Completion::done().wait(background).is_ok());
            worker.shutdown_and_join().unwrap();
        })
    }

    #[test]
    fn a_dropped_completion_leaves_its_release_failure_to_the_flush() {
        let failures = Arc::new(Mutex::new((0usize, None)));
        let failures_cb = Arc::clone(&failures);
        let worker = ReclaimerWorker::spawn(
            "test-reclaim-unobserved",
            || false,
            move |err| record_in(&failures_cb, err),
            || {},
        )
        .unwrap();

        // Hold the release thread so the completion is dropped before its release runs.
        let (entered_tx, entered_rx) = mpsc::sync_channel(1);
        let (unblock_tx, unblock_rx) = mpsc::sync_channel::<()>(1);
        enqueue_release(
            &worker,
            Box::new(move |_background: &Reclaim| {
                let _ = entered_tx.send(());
                let _ = unblock_rx.recv();
                Ok(())
            }),
        );
        entered_rx.recv().unwrap();

        drop(observe(&worker, |_background| Err(Error::invalid("boom"))));
        unblock_tx.send(()).unwrap();
        worker.flush_barrier().unwrap();

        assert!(matches!(
            take_failures(&failures),
            Err(Error::Reclaim { failed: 1, .. })
        ));
        worker.shutdown_and_join().unwrap();
    }

    #[test]
    fn a_completion_of_a_release_that_cannot_run_ends_with_an_error() {
        crate::background::run(crate::Admission::Immediate, |background| {
            let worker =
                ReclaimerWorker::spawn("test-reclaim-observed-dead", || false, |_| {}, || {})
                    .unwrap();
            worker.shutdown_and_join().unwrap();

            let ran = Arc::new(AtomicUsize::new(0));
            let ran_cb = Arc::clone(&ran);
            let completion = observe(&worker, move |_background| {
                ran_cb.fetch_add(1, Ordering::AcqRel);
                Ok(())
            });

            assert!(matches!(
                completion.wait(background),
                Err(Error::ReclaimThreadExited)
            ));
            assert_eq!(ran.load(Ordering::Acquire), 0);
        })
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
        enqueue_release(
            &worker,
            Box::new(move |_background: &Reclaim| {
                ran_cb.fetch_add(1, Ordering::AcqRel);
                Ok(())
            }),
        );
        worker.flush_barrier().unwrap();
        assert_eq!(ran.load(Ordering::Acquire), 1);
        assert!(take_failures(&failures).is_ok());

        enqueue_release(
            &worker,
            Box::new(|_background: &Reclaim| Err(Error::invalid("boom"))),
        );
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

        // Case 2: a per-device park lane accepts `ParkMessage::Flush` and drops the reply sender
        // without replying (simulating a lane thread exit/panic mid-flush).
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
        let mut lanes = HashMap::new();
        lanes.insert(
            DeviceId(0),
            DeviceParkLane {
                sender: park_sender,
                handle: Some(park_handle),
            },
        );
        let (host_sender, _host_receiver) = mpsc::channel::<ReleaseMessage>();
        let worker = ReclaimerWorker {
            name: "test-park-dead".to_owned(),
            discarding_flag: Arc::new(|| false),
            record_failure: Arc::new(|_| {}),
            init_thread: Arc::new(|| {}),
            shutting_down: AtomicBool::new(false),
            park_lanes: Mutex::new(lanes),
            release_sender,
            release_handle: Mutex::new(Some(release_handle)),
            host_sender,
            host_handle: Mutex::new(None),
        };
        assert!(matches!(
            worker.flush_barrier(),
            Err(Error::ReclaimThreadExited)
        ));
        worker.shutdown_and_join().unwrap();

        // Case 3: park lane replies cleanly, then release receiver accepts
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
        let mut lanes = HashMap::new();
        lanes.insert(
            DeviceId(0),
            DeviceParkLane {
                sender: park_sender,
                handle: Some(park_handle),
            },
        );
        let (host_sender, _host_receiver) = mpsc::channel::<ReleaseMessage>();
        let worker = ReclaimerWorker {
            name: "test-release-dead".to_owned(),
            discarding_flag: Arc::new(|| false),
            record_failure: Arc::new(|_| {}),
            init_thread: Arc::new(|| {}),
            shutting_down: AtomicBool::new(false),
            park_lanes: Mutex::new(lanes),
            release_sender,
            release_handle: Mutex::new(Some(release_handle)),
            host_sender,
            host_handle: Mutex::new(None),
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
        enqueue_release(
            &worker,
            Box::new(move |_background: &Reclaim| {
                let _ = release_entered_tx.send(());
                let _ = unblock_release_rx.recv();
                Ok(())
            }),
        );
        // Confirm the release thread is actively blocked inside a heavy release.
        release_entered_rx.recv().unwrap();

        // Submit a ready parked item (empty point list requires no CUDA call) and verify its
        // held lease drops immediately while the release thread remains blocked.
        let (park_dropped_tx, park_dropped_rx) = mpsc::sync_channel(1);
        worker.enqueue_park(ParkedWork {
            points: Vec::new(),
            held: SharedHeld::new(Box::new(SignalOnDrop(Some(park_dropped_tx)))),
        });
        park_dropped_rx
            .recv_timeout(Duration::from_secs(2))
            .expect("ready parked work must drop without waiting for a blocked release");

        unblock_release_tx.send(()).unwrap();
        worker.flush_barrier().unwrap();
        worker.shutdown_and_join().unwrap();
    }

    #[test]
    fn release_sentinel_progresses_immediately_while_park_lane_is_blocked() {
        let (park_entered_tx, park_entered_rx) = mpsc::sync_channel(1);
        let (unblock_park_tx, unblock_park_rx) = mpsc::sync_channel(1);
        let (park_sender, park_receiver) = mpsc::channel::<ParkMessage>();
        let park_handle = thread::spawn(move || {
            while let Ok(msg) = park_receiver.recv() {
                match msg {
                    ParkMessage::Park(_) => {
                        let _ = park_entered_tx.send(());
                        let _ = unblock_park_rx.recv();
                    }
                    ParkMessage::Flush(done) => {
                        let _ = done.send(());
                    }
                    ParkMessage::Shutdown => break,
                }
            }
        });

        let (release_sender, release_receiver) = mpsc::channel::<ReleaseMessage>();
        let release_handle = crate::background::spawn_immediate(move |background| {
            ON_RECLAIMER.set(true);
            while let Ok(msg) = release_receiver.recv() {
                match msg {
                    ReleaseMessage::Release(queued) => {
                        queued.run(background, &|_| {});
                    }
                    ReleaseMessage::Flush(done) => {
                        let _ = done.send(());
                    }
                    ReleaseMessage::Shutdown => break,
                }
            }
        });

        let mut lanes = HashMap::new();
        lanes.insert(
            DeviceId(0),
            DeviceParkLane {
                sender: park_sender.clone(),
                handle: Some(park_handle),
            },
        );
        let (host_sender, _host_receiver) = mpsc::channel::<ReleaseMessage>();
        let worker = ReclaimerWorker {
            name: "test-park-blocked-release-free".to_owned(),
            discarding_flag: Arc::new(|| false),
            record_failure: Arc::new(|_| {}),
            init_thread: Arc::new(|| {}),
            shutting_down: AtomicBool::new(false),
            park_lanes: Mutex::new(lanes),
            release_sender,
            release_handle: Mutex::new(Some(release_handle)),
            host_sender,
            host_handle: Mutex::new(None),
        };

        // Block device 0's park lane as if `cuEventSynchronize` is waiting on an unfulfilled
        // stream wait (`Event<Recording>` dropped behind `wait_value32`).
        park_sender
            .send(ParkMessage::Park(ParkedWork {
                points: Vec::new(),
                held: SharedHeld::new(Box::new(())),
            }))
            .unwrap();
        park_entered_rx.recv().unwrap();

        // Deferred releases on `cuda-reclaim` must still complete immediately with zero
        // head-of-line blocking behind the parked device wait.
        for _ in 0..4 {
            let (done_tx, done_rx) = mpsc::sync_channel(1);
            enqueue_release(
                &worker,
                Box::new(move |_background: &Reclaim| {
                    let _ = done_tx.send(());
                    Ok(())
                }),
            );
            done_rx
                .recv_timeout(Duration::from_secs(2))
                .expect("release sentinel must not head-of-line block behind parked device wait");
        }

        unblock_park_tx.send(()).unwrap();
        worker.flush_barrier().unwrap();
        worker.shutdown_and_join().unwrap();
    }

    #[test]
    fn flush_covers_releases_deferred_by_parked_drop() {
        crate::background::run(crate::Admission::Immediate, |background| {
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
                    defer(move |_background| {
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

            flush(background).unwrap();
            assert_eq!(ran.load(Ordering::Acquire), 1);
            assert!(
                !park_saw_on_reclaimer.load(Ordering::Acquire),
                "parked drop must not run with ON_RECLAIMER=true"
            );
            assert!(
                release_saw_on_reclaimer.load(Ordering::Acquire),
                "deferred release triggered by parked drop must execute on cuda-reclaim"
            );
        })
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

        enqueue_release(
            &worker,
            Box::new(move |_background: &Reclaim| {
                let _ = entered_tx.send(());
                let _ = release_rx.recv();
                Ok(())
            }),
        );
        // Wait until the first release is actively in flight.
        entered_rx.recv().unwrap();

        enqueue_release(
            &worker,
            Box::new(move |_background: &Reclaim| {
                skipped_cb.fetch_add(1, Ordering::AcqRel);
                Ok(())
            }),
        );

        flag.store(true, Ordering::Release);
        release_tx.send(()).unwrap();
        worker.shutdown_and_join().unwrap();

        assert_eq!(skipped.load(Ordering::Acquire), 0);
    }

    #[test]
    fn enqueue_release_failure_never_runs_inline_on_caller_and_reports_error() {
        let failures = Arc::new(Mutex::new((0usize, None)));
        let failures_cb = Arc::clone(&failures);
        let worker = ReclaimerWorker::spawn(
            "test-reclaim-no-inline",
            || false,
            move |err| record_in(&failures_cb, err),
            || {},
        )
        .unwrap();
        worker.shutdown_and_join().unwrap();

        let ran = Arc::new(AtomicUsize::new(0));
        let ran_cb = Arc::clone(&ran);
        enqueue_release(
            &worker,
            Box::new(move |_background: &Reclaim| {
                ran_cb.fetch_add(1, Ordering::AcqRel);
                Ok(())
            }),
        );

        assert_eq!(
            ran.load(Ordering::Acquire),
            0,
            "failed enqueue must never execute CUDA release inline on caller thread"
        );
        match take_failures(&failures) {
            Err(Error::Reclaim { failed: 1, first }) => {
                assert!(matches!(*first, Error::ReclaimThreadExited));
            }
            other => panic!("expected explicit ReclaimThreadExited failure, got {other:?}"),
        }
    }

    #[test]
    fn quarantine_unparked_never_drops_held_or_waits_inline_and_reports_error() {
        struct DropFlag(Arc<AtomicBool>);
        impl Drop for DropFlag {
            fn drop(&mut self) {
                self.0.store(true, Ordering::Release);
            }
        }

        let failures = Arc::new(Mutex::new((0usize, None)));
        let dropped = Arc::new(AtomicBool::new(false));
        let work = ParkedWork {
            points: Vec::new(),
            held: SharedHeld::new(Box::new(DropFlag(Arc::clone(&dropped)))),
        };
        quarantine_unparked(work, &|| false, &|err| record_in(&failures, err));

        assert!(
            !dropped.load(Ordering::Acquire),
            "unparked work on exited lane must quarantine held leases instead of dropping inline"
        );
        match take_failures(&failures) {
            Err(Error::Reclaim { failed: 1, first }) => {
                assert!(matches!(*first, Error::ReclaimThreadExited));
            }
            other => panic!("expected explicit ReclaimThreadExited failure, got {other:?}"),
        }
    }

    /// Runtime defense-in-depth: even if an internal caller on `cuda-reclaim` invokes `flush()`,
    /// `Completion::wait()`, or `driver_gate::try_enter_device_window()`, `flush()` returns
    /// immediately after inline nested defers, `Completion::wait()` refuses an incomplete external
    /// completion without blocking, and `try_enter_device_window()` returns
    /// `Err(GateError::LockOrderViolation)` instead of AB-BA deadlocking.
    #[test]
    fn reclaimer_thread_guards_against_reentrant_flush_completion_and_device_window() {
        crate::background::run(crate::Admission::Immediate, |background| {
            assert!(!on_reclaimer());
            let ran = Arc::new(AtomicUsize::new(0));
            let saw_on_reclaimer = Arc::new(AtomicBool::new(false));
            let window_refused = Arc::new(AtomicBool::new(false));
            let ext_completion_refused = Arc::new(AtomicBool::new(false));
            let inner_ran = Arc::clone(&ran);
            let outer_ran = Arc::clone(&ran);
            let saw_flag = Arc::clone(&saw_on_reclaimer);
            let window_flag = Arc::clone(&window_refused);
            let completion_flag = Arc::clone(&ext_completion_refused);

            // Create a pending external completion whose release sits behind our test release.
            let (_tx, rx) = mpsc::sync_channel::<Result<()>>(1);
            let pending_external = Completion(Some(rx));

            defer(move |_reclaim| {
                saw_flag.store(on_reclaimer(), Ordering::Release);
                let inline_completion = defer_observed(move |_reclaim| {
                    inner_ran.fetch_add(1, Ordering::AcqRel);
                    Ok(())
                });
                // Construct an internal `Background` solely to exercise runtime defense-in-depth;
                // external crates cannot obtain `&Background` inside `reclaim::defer`.
                let internal_bg = Background::new(Admission::Immediate);
                inline_completion.wait(&internal_bg)?;
                flush(&internal_bg)?;
                assert_eq!(
                    outer_ran.load(Ordering::Acquire),
                    1,
                    "nested defer must have executed inline before re-entrant flush returns"
                );
                let win_res = crate::driver_gate::try_enter_device_window(&internal_bg, || ());
                window_flag.store(
                    matches!(
                        win_res,
                        Err(crate::driver_gate::GateError::LockOrderViolation)
                    ),
                    Ordering::Release,
                );
                completion_flag.store(
                    pending_external.wait(&internal_bg).is_err(),
                    Ordering::Release,
                );
                let run_panicked = std::panic::catch_unwind(|| {
                    crate::background::run(Admission::Immediate, |_bg| {});
                })
                .is_err();
                assert!(
                    run_panicked,
                    "background::run must refuse to launder &Background on cuda-reclaim"
                );
                Ok(())
            });

            flush(background).unwrap();
            assert!(saw_on_reclaimer.load(Ordering::Acquire));
            assert!(window_refused.load(Ordering::Acquire));
            assert!(ext_completion_refused.load(Ordering::Acquire));
            assert_eq!(ran.load(Ordering::Acquire), 1);
        })
    }

    /// Calling `flush_barrier` on a per-device park lane (`ON_PARK_RECLAIMER`) must not
    /// self-deadlock on the park lane itself, while still flushing queued releases on the
    /// downstream release worker thread; attempting `try_enter_device_window` on a park lane must
    /// also be refused with `GateError::LockOrderViolation`.
    #[test]
    fn flush_barrier_on_park_lane_flushes_release_queue_without_self_deadlock() {
        let worker = Arc::new(
            ReclaimerWorker::spawn("test-reclaim-park-flush", || false, |_| {}, || {}).unwrap(),
        );
        let ran = Arc::new(AtomicUsize::new(0));
        let ran_cb = Arc::clone(&ran);
        enqueue_release(
            &worker,
            Box::new(move |_reclaim: &Reclaim| {
                ran_cb.fetch_add(1, Ordering::AcqRel);
                Ok(())
            }),
        );

        let worker_for_lane = Arc::clone(&worker);
        let ran_for_lane = Arc::clone(&ran);
        let lane_thread = thread::spawn(move || {
            ON_PARK_RECLAIMER.set(true);
            let internal_bg = Background::new(Admission::Immediate);
            assert!(matches!(
                crate::driver_gate::try_enter_device_window(&internal_bg, || ()),
                Err(crate::driver_gate::GateError::LockOrderViolation)
            ));
            worker_for_lane.flush_barrier().unwrap();
            assert_eq!(
                ran_for_lane.load(Ordering::Acquire),
                1,
                "park-lane flush_barrier must still wait for downstream release queue"
            );
        });
        lane_thread.join().unwrap();
        worker.shutdown_and_join().unwrap();
    }

    /// A slow host-only unregistration (`enqueue_host`, modeling `cuMemHostUnregister`) must
    /// never block GPU VRAM `flush_barrier()` callers (`Epoch` teardown, `grow_step_pages`,
    /// `WeightBinding`), while `shutdown_and_join()` still finishes and joins the host lane
    /// cleanly before process exit.
    #[test]
    fn host_reclaim_lane_never_blocks_gpu_reclaim_flush() {
        let worker =
            ReclaimerWorker::spawn("test-reclaim-host-lane", || false, |_| {}, || {}).unwrap();
        let (host_entered_tx, host_entered_rx) = mpsc::sync_channel::<()>(1);
        let (release_host_tx, release_host_rx) = mpsc::sync_channel::<()>(1);
        let host_done = Arc::new(AtomicUsize::new(0));
        let host_done_cb = Arc::clone(&host_done);
        worker.enqueue_host(QueuedRelease::unobserved(Box::new(move |_reclaim| {
            let _ = host_entered_tx.send(());
            let _ = release_host_rx.recv();
            host_done_cb.fetch_add(1, Ordering::AcqRel);
            Ok(())
        })));
        host_entered_rx
            .recv()
            .expect("host lane must start executing host unregistration");

        let gpu_done = Arc::new(AtomicUsize::new(0));
        let gpu_done_cb = Arc::clone(&gpu_done);
        enqueue_release(
            &worker,
            Box::new(move |_reclaim: &Reclaim| {
                gpu_done_cb.fetch_add(1, Ordering::AcqRel);
                Ok(())
            }),
        );

        // GPU VRAM flush must complete immediately while the host lane is still busy.
        worker.flush_barrier().unwrap();
        assert_eq!(gpu_done.load(Ordering::Acquire), 1);
        assert_eq!(
            host_done.load(Ordering::Acquire),
            0,
            "GPU flush_barrier must not wait for host-only unregistrations"
        );

        // Unblock the host lane and verify process shutdown joins it cleanly.
        release_host_tx.send(()).unwrap();
        worker.shutdown_and_join().unwrap();
        assert_eq!(host_done.load(Ordering::Acquire), 1);
    }
}
