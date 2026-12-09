//! A worker's capture thread, and what it has made ready.
//!
//! Every worker of a device starts one capture thread beside its own. The thread holds two
//! instances of each runner's forward (`Runner::capturer`): one over graphs beside the runner's
//! ([`Graphs::beside`]) and one over planning graphs ([`Graphs::planning`]). It is passed a
//! generation's buckets in order ([`Work`]) at warm-up and when a generation update is prepared,
//! and for each bucket in turn:
//!
//! 1. examines it: a meta forward over the runner's region, whose launches state whether it
//!    keeps its graph or is captured under the generation's kernels ([`Graphs::examine`]); a
//!    bucket of a warm-up, whose launches the start's one profile pass states, and one a
//!    generation of another model examined before handing it over ([`Work::buckets`]), is
//!    captured without an examination;
//! 2. plans it, when a later generation needs it ([`Graphs::plan`]): its forward is walked once
//!    over idle inputs under a planning context, which hands each native call to its module's
//!    plan entry, so the host work a launch of the call's shape does on its first use happens
//!    outside any capture;
//! 3. captures it on the capture stream ([`Graphs::capture`]);
//! 4. hands the result to its worker as a job (`Job::Captured`), which installs it in the
//!    runner's graphs between two batches ([`Graphs::install`]) and states the bucket ready
//!    ([`Readiness`]).
//!
//! A generation of other graph options hands, with its buckets, forward instances of the shapes
//! it prepared (`Runner::reshaped_capturer`), and a generation of another model forward
//! instances of the serving shapes computing with it (`Runner::instances`), which capture them
//! in place of the runners' own for that work; once the generation committed, the worker gives
//! the thread instances of what serves, which capture every later generation
//! ([`Capturer::finish_commit`]).
//!
//! A warm-up only captures. Every bucket it captures was planned by the rank's load, before the
//! division of the GPU's quota and before any worker of the process started
//! (`process::ranks::load`), and the thread starts from what that pass planned: the native
//! kernels whose first use it planned and the buckets it walked ([`Capturer::spawn`]). So every
//! kernel's first use, and every plan a native module builds for a shape on its first launch
//! (cuBLASLt's algorithm choice, the loading of the kernels the algorithm runs, a collective
//! module's function attributes), happens while no capture of the process is open. Such work
//! waits for its device under a lock of the whole process (the driver's when it sets a kernel's
//! attributes, cuBLASLt's while it loads a kernel library): taken while another thread of the
//! process held a capture open, that lock held the capturing thread in front of it, and the
//! capture never ended. A warm-up bucket the load did not plan therefore fails its capture
//! rather than being planned beside other workers' captures. A bucket of a later generation is
//! planned before its capture when it launches a native kernel whose first use was not planned
//! on the device ([`Graphs::first_uses`]), when it is captured over the generation's own
//! instances, or when it was never planned on the device.
//!
//! The thread touches nothing of the runners' graphs, which the worker thread alone does: it
//! captures over its own instances, and a graph reaches the runner only through the worker's
//! queue. Its device work is the plan entries' runs, on streams no serving forward uses. A capture
//! records and runs nothing.

use std::any::Any;
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::Instant;

use crossbeam_channel::{Receiver, Sender};
use hlse_core::graph_lease::{
    BucketId, CaptureCoordinator, InstallDecision, OnDemandDecision, StashOutcome, WorkerKey,
};
use ops::Generation;
use platform::DeviceId;
use service::lock;

use crate::batch::BatchOutput;
use crate::runner::Forward;
use crate::runner::buckets::Bucket;
use crate::runner::graphs::{FirstUses, Graph, Launches, Profiles, RetargetPlan};
use crate::worker::completion::{Fault, Status, Submission, SubmissionId, SubmissionState};
use crate::worker::queue::Queue;
use crate::worker::{Error, Job, Result};

/// A bucket of one of a worker's runners: the runner's index among the worker's, and the bucket.
/// The ranks of a group hold the same runners in the same order, each stating the same buckets,
/// so a key names one bucket on every rank.
pub(crate) type Key = (usize, Bucket);

pub(crate) use crate::runner::Pair;

/// Forward instances of runners, by each runner's index among its worker's.
pub(crate) type Instances = BTreeMap<usize, Pair>;

/// One bucket a generation hands the capture thread: its key, the launches of the graph it
/// serves from (`None` at warm-up, for a bucket of a shape the generation prepared, and for one
/// the generation captures first), and whether the generation examined it already, so it is
/// captured without another examination.
pub(crate) type Handed = (Key, Option<Launches>, bool);

/// A generation's buckets passed to the capture thread.
pub(crate) struct Work {
    /// The generation the buckets are captured under.
    pub(crate) kernels: Arc<Generation>,
    /// The generation that serves beside it, `None` at warm-up, when no bucket has a graph.
    pub(crate) serving: Option<Arc<Generation>>,
    /// The buckets in the order they are examined.
    pub(crate) buckets: Vec<Handed>,
    /// Pre-planned graph retargets executed concurrently on the background capture pool in MRU
    /// order so kernel-source updates never block the worker serving thread.
    pub(crate) retargets: Vec<(Key, RetargetPlan)>,
    /// The forward instances of the shapes the generation prepared, which capture their
    /// runners' buckets in place of the thread's own for this work.
    pub(crate) instances: Instances,
    /// Runners whose trial `instances` were already promoted into the capture thread's default
    /// `instances` during an asynchronous `FinishCommit` while this `Work` was still running,
    /// preserving `force_replan` semantics for any remaining cold buckets.
    pub(crate) promoted_runners: BTreeSet<usize>,
    /// Additional independent capture instances per runner used during warm-up to record
    /// CUDA graphs concurrently across threads once every planning walk has completed.
    pub(crate) extra_capturers: BTreeMap<usize, Vec<Box<dyn Forward>>>,
    /// Whether every bucket is captured again, whatever its examination finds: CUPTI samples
    /// the generation's graphs otherwise than the serving ones.
    pub(crate) recapture: bool,
    /// When `true` and `instances` holds a runner's pair, run a planning walk on its buckets
    /// even if previously planned on this device (needed when model architecture or native
    /// kernel shapes changed; `false` when only host/sampling options like `max_logprobs` changed).
    pub(crate) force_replan: bool,
    /// The serving generation's resident set (`Graphs::resident`): every bucket whose serving
    /// graph is instantiated, each with the device bytes its instantiation took. A graph captured
    /// for one of them beside serving is instantiated here, on the capture thread, stating those
    /// bytes, so that the serving thread's first replay of it after the switch only launches it.
    /// Every serving graph is instantiated from the end of the warm-up on, so a generation
    /// prepared beside serving instantiates every graph it captures here.
    pub(crate) resident: BTreeMap<Key, u64>,
    /// Set once the generation was rolled back: the thread examines no further bucket of it.
    pub(crate) cancelled: Arc<AtomicBool>,
    /// When `true` (background cold startup captures), every bucket waits until serving is
    /// actively idle (`Lifecycle::Serving && serving_idle()`) before running so neither `ops::plan`
    /// nor CUDA graph recording contends with live serving batches.
    pub(crate) idle_only: bool,
    /// When `true` (co-resident epoch replacement warm-up or live generation capture), each bucket
    /// capture acquires the process-wide serving-priority background lane (`try_enter_background`)
    /// so concurrent capture threads across local GPUs serialize and yield to live serving
    /// collectives between buckets. `false` for cold starts with exclusive GPU ownership.
    pub(crate) co_resident: bool,
}

/// Lock-free serving-idle notification shared between [`crate::worker::Worker`] and its capture
/// thread. Initialized to `true` (idle) so standalone workers and unit tests run unplanned cold
/// buckets immediately until a process reports active serving traffic.
pub(crate) struct IdleSignal {
    idle: AtomicBool,
    wake: Sender<()>,
}

impl IdleSignal {
    /// Creates a new idle signal (defaulting to idle) and its coalescing wakeup receiver.
    pub(crate) fn new() -> (Arc<Self>, Receiver<()>) {
        let (wake, rx) = crossbeam_channel::bounded(1);
        (
            Arc::new(Self {
                idle: AtomicBool::new(true),
                wake,
            }),
            rx,
        )
    }

    /// Updates whether the serving schedulers currently hold no requests; wakes the capture thread
    /// when transitioning to idle.
    pub(crate) fn set_idle(&self, idle: bool) {
        let prev = self.idle.swap(idle, Ordering::AcqRel);
        if idle && !prev {
            self.notify();
        }
    }

    /// Whether serving is currently idle.
    pub(crate) fn is_idle(&self) -> bool {
        self.idle.load(Ordering::Acquire)
    }

    /// Coalescing wakeup for the capture thread (e.g. on idle transition or cancellation).
    pub(crate) fn notify(&self) {
        let _ = self.wake.try_send(());
    }
}

/// How the capture thread replaces a runner's default capture/planning pair on generation commit.
pub(crate) enum RenewAction {
    /// Promote the already-constructed trial instance pair for `(generation, runner)` into the
    /// default slot and update its serving generation and profiles in place, avoiding worker-side
    /// stream, pinned-buffer, and Wasmtime store reconstruction.
    Promote {
        runner: usize,
        serving: Arc<Generation>,
        profiles: Profiles,
    },
    /// Install a freshly constructed pair when no trial instance was submitted for this runner.
    Install { runner: usize, pair: Pair },
}

impl RenewAction {
    fn runner(&self) -> usize {
        match self {
            Self::Promote { runner, .. } | Self::Install { runner, .. } => *runner,
        }
    }
}

/// Completes a detached `Job::Commit` submission once the capture thread finishes instance
/// promotion and drops superseded models/pairs. Dropping without calling [`Self::complete`]
/// fails the submission so callers never hang if the capture thread exits early.
pub(crate) struct CommitCompletion {
    submission: Option<Arc<SubmissionState>>,
    in_flight: Option<String>,
}

impl CommitCompletion {
    pub(crate) fn new(submission: Arc<SubmissionState>, in_flight: Option<String>) -> Self {
        Self {
            submission: Some(submission),
            in_flight,
        }
    }

    pub(crate) fn complete(mut self, result: Result<()>) {
        if let Some(submission) = self.submission.take() {
            let status = match result {
                Ok(()) => Status::Success((BatchOutput::default(), Vec::new())),
                Err(error) => {
                    let error = match self.in_flight.take() {
                        Some(in_flight) => Error::in_flight(in_flight, error),
                        None => error,
                    };
                    let fault: Arc<Fault> = Arc::new(error);
                    Status::Failed(fault)
                }
            };
            submission.finish(status);
        }
    }
}

impl Drop for CommitCompletion {
    fn drop(&mut self) {
        if let Some(submission) = self.submission.take() {
            let error = Error::State("the worker's capture thread stopped during instance renewal");
            let error = match self.in_flight.take() {
                Some(in_flight) => Error::in_flight(in_flight, error),
                None => error,
            };
            submission.finish(Status::Failed(Arc::new(error)));
        }
    }
}

/// High-priority control and on-demand capture requests handled between background buckets.
enum PriorityJob {
    /// Synchronously plan (if needed) and capture one cold bucket immediately for the waiting
    /// worker thread so all TP ranks enter `LaunchBarrier` in lockstep without eager fallback.
    CaptureNow {
        generation: u64,
        kernels: Arc<Generation>,
        serving: Option<Arc<Generation>>,
        key: Key,
        force_replan: bool,
        reply: std::sync::mpsc::SyncSender<Result<Graph>>,
    },
    /// Promote or install renewed capture/planning pairs for `generation`, drop every superseded
    /// pair and replaced model off the serving worker thread, and settle `completion` once every
    /// old handle is released.
    FinishCommit {
        generation: u64,
        renews: Vec<RenewAction>,
        kept_models: Vec<Box<dyn Any + Send>>,
        prior_error: Option<Error>,
        completion: CommitCompletion,
    },
    /// Wait until any cancelled background `Work` for `generation` has stopped and dropped its
    /// `Work`/`Instances` leases and `CaptureCoordinator` confirms zero capture-thread leases
    /// remain for `generation`.
    DrainGeneration {
        generation: u64,
        done: std::sync::mpsc::SyncSender<()>,
    },
}

/// A worker's capture thread.
pub(crate) struct Capturer {
    work: Option<Sender<Work>>,
    priority: Option<Sender<PriorityJob>>,
    readiness: Arc<Readiness>,
    idle: Arc<IdleSignal>,
    thread: Option<JoinHandle<()>>,
}

/// Monotonic per-`Capturer` slot identifier so multiple coexisting `EpochSlot`s inside one
/// resident `hlse engine` process spawn uniquely named capture and retarget threads with zero
/// cross-slot static interference.
static NEXT_CAPTURER_SLOT: AtomicUsize = AtomicUsize::new(1);

impl Capturer {
    /// Starts the capture thread of `device` (`None` for a worker of no device) over
    /// `instances`, each runner's capture instance and planning instance in the worker's order
    /// of runners, handing what it makes to the worker through `queue` and synchronizing state
    /// transitions with the verified [`CaptureCoordinator`] inside `readiness`. `planned` is what
    /// the rank's load planned on the device: the native kernels whose first use it planned and
    /// the buckets it walked, by key (`Graphs::take_load_plan`).
    ///
    /// # Errors
    ///
    /// When the thread cannot start.
    pub(crate) fn spawn(
        device: Option<DeviceId>,
        instances: Instances,
        first_generation: u64,
        queue: Arc<Queue>,
        readiness: Arc<Readiness>,
        planned: (FirstUses, BTreeSet<Key>),
        idle: (Arc<IdleSignal>, Receiver<()>),
    ) -> Result<Self> {
        for &runner in instances.keys() {
            readiness.register_instance(runner, first_generation);
        }
        let (work_tx, work_rx) = crossbeam_channel::unbounded::<Work>();
        let (priority_tx, priority_rx) = crossbeam_channel::unbounded::<PriorityJob>();
        let (idle_signal, idle_rx) = idle;
        let idle_thread = Arc::clone(&idle_signal);
        let readiness_thread = Arc::clone(&readiness);
        let mut instances = instances;
        let slot_id = NEXT_CAPTURER_SLOT.fetch_add(1, Ordering::Relaxed);
        let name = match device {
            Some(device) => format!("capture-s{slot_id}-d{}", device.0),
            None => format!("capture-s{slot_id}-host"),
        };

        let thread = std::thread::Builder::new()
            .name(name)
            .spawn(move || {
                // The device's context stays current on the thread, as on its worker's: a native
                // module reads the device from the runtime.
                let context = device.map(platform::PrimaryContext::retain);
                if let Some(Err(error)) = &context {
                    tracing::error!(?device, %error, "capture thread could not retain device context");
                }
                let _current = match &context {
                    Some(Ok(context)) => match context.enter() {
                        Ok(guard) => Some(guard),
                        Err(error) => {
                            tracing::error!(?device, %error, "capture thread could not enter device context");
                            None
                        }
                    },
                    _ => None,
                };
                // The driver's host memory of what the thread captures and instantiates lies in
                // the capture arena, apart from the serving threads' (`crate::heap`).
                crate::heap::bind();

                // The native kernels whose first use was planned on the device, over the rank's
                // load and every generation the thread captures, and the buckets planned on the
                // device: the plans native modules build for a bucket's shapes on its first launch
                // are built by its planning walk.
                let (mut used, mut planned) = planned;
                let mut trial_instances: BTreeMap<(u64, usize), Pair> = BTreeMap::new();
                let mut pending_drains: Vec<(u64, std::sync::mpsc::SyncSender<()>)> = Vec::new();
                let mut deferred_work: VecDeque<Work> = VecDeque::new();

                loop {
                    drain_priority(
                        device,
                        (&mut instances, &mut trial_instances),
                        None,
                        (&priority_rx, &work_rx, &mut deferred_work),
                        &readiness_thread,
                        (&mut used, &mut planned),
                        &mut pending_drains,
                    );
                    flush_drains(
                        &work_rx,
                        &mut deferred_work,
                        &mut trial_instances,
                        &readiness_thread,
                        &mut pending_drains,
                    );

                    if let Some(work) = deferred_work.pop_front() {
                        let generation = work.kernels.number();
                        if !work.cancelled.load(Ordering::Acquire)
                            && readiness_thread.start_bg_work_for(generation)
                        {
                            capture(
                                slot_id,
                                device,
                                (&mut instances, &mut trial_instances),
                                &queue,
                                (&priority_rx, &work_rx, &mut deferred_work),
                                &readiness_thread,
                                work,
                                (&mut used, &mut planned),
                                &mut pending_drains,
                                (&idle_thread, &idle_rx),
                            );
                            // `work` has been moved into `capture()` and dropped before clearing
                            // `active_work` so every cancelled `Work::instances` CUDA lease is
                            // already gone.
                            readiness_thread.finish_active_work();
                            crate::heap::release_from_capture();
                        } else if readiness_thread.has_pending_renew()
                            && !work.cancelled.load(Ordering::Acquire)
                            && !readiness_thread.is_bg_cancelled(generation)
                        {
                            // A high-priority `Renew` was registered before its channel message
                            // arrived; block on `priority_rx` instead of spinning.
                            deferred_work.push_front(work);
                            let Ok(pjob) = priority_rx.recv() else {
                                break;
                            };
                            handle_priority(
                                pjob,
                                device,
                                (&mut instances, &mut trial_instances),
                                None,
                                (&work_rx, &mut deferred_work),
                                &readiness_thread,
                                (&mut used, &mut planned),
                                &mut pending_drains,
                            );
                        } else {
                            drop(work);
                        }
                        continue;
                    }

                    crossbeam_channel::select! {
                        recv(priority_rx) -> msg => {
                            let Ok(pjob) = msg else { break; };
                            handle_priority(
                                pjob,
                                device,
                                (&mut instances, &mut trial_instances),
                                None,
                                (&work_rx, &mut deferred_work),
                                &readiness_thread,
                                (&mut used, &mut planned),
                                &mut pending_drains,
                            );
                        }
                        recv(work_rx) -> msg => {
                            let Ok(work) = msg else { break; };
                            deferred_work.push_back(work);
                        }
                    }
                }
            })
            .map_err(|error| Error::transport_source("starting a capture thread", error))?;

        Ok(Self {
            work: Some(work_tx),
            priority: Some(priority_tx),
            readiness,
            idle: idle_signal,
            thread: Some(thread),
        })
    }

    /// Hands `work` to the thread, behind the background work passed before it, after admitting it
    /// through [`CaptureCoordinator::submit_work`].
    ///
    /// # Errors
    ///
    /// When the thread has stopped.
    pub(crate) fn submit(&self, work: Work) -> Result<()> {
        let generation = work.kernels.number();
        let trial_runners: Vec<usize> = if work.serving.is_some() {
            work.instances.keys().copied().collect()
        } else {
            Vec::new()
        };
        if !self
            .readiness
            .submit_work(generation, Arc::clone(&work.cancelled), &trial_runners)
        {
            return Ok(());
        }
        self.work
            .as_ref()
            .and_then(|sender| sender.send(work).ok())
            .ok_or(Error::State("the worker's capture thread has stopped"))
    }

    /// Cancels background work and stashed results for all generations strictly older than `next`
    /// without retiring them (so an older serving generation can still serve on-demand captures).
    pub(crate) fn cancel_background_older_than(&self, next: u64) {
        self.readiness.cancel_background_older_than(next);
        self.idle.notify();
    }

    /// Hands off post-commit capture-instance promotion/renewal and superseded model drops to the
    /// capture thread so the serving worker thread resumes batches immediately while `completion`
    /// still waits until every superseded handle is dropped before boundary reclamation.
    pub(crate) fn finish_commit(
        &self,
        generation: u64,
        renews: Vec<RenewAction>,
        kept_models: Vec<Box<dyn Any + Send>>,
        prior_error: Option<Error>,
        completion: CommitCompletion,
    ) {
        let mut enqueued = Vec::with_capacity(renews.len());
        for action in &renews {
            let runner = action.runner();
            if !self.readiness.enqueue_renew(runner, generation) {
                for done_runner in enqueued {
                    self.readiness.run_renew_for(done_runner, generation);
                }
                drop(kept_models);
                let error = prior_error.unwrap_or(Error::State(
                    "cannot renew capture instances to a retired generation",
                ));
                completion.complete(Err(error));
                return;
            }
            enqueued.push(runner);
        }
        let job = PriorityJob::FinishCommit {
            generation,
            renews,
            kept_models,
            prior_error,
            completion,
        };
        if let Err(error) = self.send_priority(job) {
            // `CommitCompletion::drop` already completed the submission with a state error if
            // sending dropped the job.
            tracing::warn!(generation, %error, "failed to enqueue asynchronous commit tail");
        }
    }

    /// Synchronously obtains a captured graph for `(generation, key)`: returns immediately if the
    /// background capture thread already placed it in the stash, otherwise jumps ahead of queued
    /// background buckets on the capture thread to plan (if needed) and capture this bucket now.
    pub(crate) fn capture_now(
        &self,
        generation: u64,
        kernels: Arc<Generation>,
        serving: Option<Arc<Generation>>,
        key: Key,
        force_replan: bool,
    ) -> Result<Graph> {
        if let Some(graph) = self.readiness.on_demand_lookup(generation, &key)? {
            return Ok(graph);
        }
        let (reply, received) = std::sync::mpsc::sync_channel(1);
        self.send_priority(PriorityJob::CaptureNow {
            generation,
            kernels,
            serving,
            key,
            force_replan,
            reply,
        })?;
        received.recv().map_err(|_| {
            Error::State("the worker's capture thread stopped during on-demand capture")
        })?
    }

    /// Cancels, retires, and waits until all active/queued `Work` and stashed graphs of
    /// `generation` have dropped on the capture thread, guaranteeing zero region leases of
    /// `generation` remain before releasing rolled-back regions.
    pub(crate) fn cancel_and_drain(&self, generation: u64) -> Result<()> {
        self.readiness.cancel_and_drain(generation);
        self.idle.notify();
        let (done, completed) = std::sync::mpsc::sync_channel(1);
        self.send_priority(PriorityJob::DrainGeneration { generation, done })?;
        completed.recv().map_err(|_| {
            Error::State("the worker's capture thread stopped while draining a generation")
        })
    }

    fn send_priority(&self, job: PriorityJob) -> Result<()> {
        self.priority
            .as_ref()
            .and_then(|sender| sender.send(job).ok())
            .ok_or(Error::State("the worker's capture thread has stopped"))
    }
}

impl Drop for Capturer {
    fn drop(&mut self) {
        self.readiness.shutdown();
        self.idle.notify();
        drop(self.priority.take());
        drop(self.work.take());
        if let Some(thread) = self.thread.take()
            && thread.join().is_err()
        {
            tracing::error!("a capture thread panicked");
        }
        // Drain any capture that raced with the initial cancellation before the thread joined.
        self.readiness.shutdown();
    }
}

/// Records a completed background capture in `CaptureCoordinator` and its handle map, dropping it
/// immediately if cancelled and otherwise submitting a lightweight `Job::Captured` notification.
pub(super) fn deliver_captured(
    readiness: &Readiness,
    queue: &Queue,
    generation: u64,
    key: Key,
    result: Result<Option<Graph>>,
) -> bool {
    let failed = result.is_err();
    if !readiness.finish_bg_capture(generation, &key, result) {
        return true;
    }
    let job = Job::Captured { generation, key };
    if queue.submit(job).is_err() {
        // The worker's queue closed permanently: cancel remaining background captures and drop
        // stashed graphs at once so none survive in `Readiness` into communicator teardown.
        readiness.shutdown();
        return true;
    }
    failed
}

/// Services every pending high-priority command currently queued on `priority_rx`.
fn drain_priority(
    device: Option<DeviceId>,
    (instances, trial_instances): (&mut Instances, &mut BTreeMap<(u64, usize), Pair>),
    mut current_work: Option<&mut Work>,
    (priority_rx, work_rx, deferred_work): (
        &Receiver<PriorityJob>,
        &Receiver<Work>,
        &mut VecDeque<Work>,
    ),
    readiness: &Readiness,
    (used, planned): (&mut FirstUses, &mut BTreeSet<Key>),
    pending_drains: &mut Vec<(u64, std::sync::mpsc::SyncSender<()>)>,
) {
    while let Ok(pjob) = priority_rx.try_recv() {
        handle_priority(
            pjob,
            device,
            (instances, trial_instances),
            current_work.as_deref_mut(),
            (work_rx, deferred_work),
            readiness,
            (used, planned),
            pending_drains,
        );
    }
}

/// Handles one priority request on the capture thread. `DrainGeneration` requests whose target
/// generation still holds a lease (such as `active_work`) remain in `pending_drains` until
/// `CaptureCoordinator::flush_drains` confirms zero leases remain.
#[expect(clippy::too_many_arguments)]
fn handle_priority(
    job: PriorityJob,
    device: Option<DeviceId>,
    (instances, trial_instances): (&mut Instances, &mut BTreeMap<(u64, usize), Pair>),
    mut current_work: Option<&mut Work>,
    (work_rx, deferred_work): (&Receiver<Work>, &mut VecDeque<Work>),
    readiness: &Readiness,
    (used, planned): (&mut FirstUses, &mut BTreeSet<Key>),
    pending_drains: &mut Vec<(u64, std::sync::mpsc::SyncSender<()>)>,
) {
    match job {
        PriorityJob::FinishCommit {
            generation,
            renews,
            kept_models,
            prior_error,
            completion,
        } => {
            let mut result = match prior_error {
                Some(error) => Err(error),
                None => Ok(()),
            };
            while let Ok(work) = work_rx.try_recv() {
                deferred_work.push_back(work);
            }
            for action in renews {
                let runner = action.runner();
                let next_pair = match action {
                    RenewAction::Promote {
                        runner,
                        serving,
                        profiles,
                    } => {
                        let pair = trial_instances
                            .remove(&(generation, runner))
                            .or_else(|| {
                                current_work
                                    .as_deref_mut()
                                    .filter(|w| w.kernels.number() == generation)
                                    .and_then(|w| {
                                        let pair = w.instances.remove(&runner)?;
                                        w.promoted_runners.insert(runner);
                                        Some(pair)
                                    })
                            })
                            .or_else(|| {
                                deferred_work
                                    .iter_mut()
                                    .find(|w| w.kernels.number() == generation)
                                    .and_then(|w| {
                                        let pair = w.instances.remove(&runner)?;
                                        w.promoted_runners.insert(runner);
                                        Some(pair)
                                    })
                            });
                        match pair {
                            Some(pair) => {
                                pair.0
                                    .graphs()
                                    .promote_committed(Arc::clone(&serving), profiles.clone());
                                pair.1.graphs().promote_committed(serving, profiles);
                                Ok(pair)
                            }
                            None => Err(Error::Invariant(format!(
                                "generation {generation} had no trial capture instance for runner \
                                 {runner}"
                            ))),
                        }
                    }
                    RenewAction::Install { pair, .. } => Ok(pair),
                };
                trial_instances.retain(|&(g, r), _| !(r == runner && g <= generation));
                readiness.clear_trial_instances_up_to(runner, generation);
                match next_pair {
                    Ok(pair) => {
                        let previous = instances.insert(runner, pair);
                        drop(previous);
                    }
                    Err(error) => {
                        if result.is_ok() {
                            result = Err(error);
                        }
                    }
                }
                readiness.run_renew_for(runner, generation);
            }
            drop(kept_models);
            crate::heap::release_from_capture();
            completion.complete(result);
        }
        PriorityJob::DrainGeneration { generation, done } => {
            trial_instances.retain(|&(g, _), _| g != generation);
            pending_drains.push((generation, done));
            flush_drains(
                work_rx,
                deferred_work,
                trial_instances,
                readiness,
                pending_drains,
            );
        }
        PriorityJob::CaptureNow {
            generation,
            kernels,
            serving,
            key,
            force_replan,
            reply,
        } => {
            match readiness.on_demand_lookup(generation, &key) {
                Ok(Some(graph)) => {
                    let _ = reply.send(Ok(graph));
                    return;
                }
                Err(error) => {
                    let _ = reply.send(Err(error));
                    return;
                }
                Ok(None) => {}
            }
            let own_instances = current_work
                .as_deref()
                .filter(|w| w.kernels.number() == generation)
                .and_then(|w| w.instances.get(&key.0))
                .or_else(|| trial_instances.get(&(generation, key.0)));
            let pair = own_instances.or_else(|| instances.get(&key.0));
            let result = match pair {
                Some((capture, planning)) => capture_on_demand(
                    device,
                    (&**capture, &**planning),
                    &key,
                    (&kernels, serving.as_deref()),
                    own_instances.is_some() && force_replan,
                    (used, planned),
                ),
                None => Err(Error::Invariant(format!(
                    "on-demand capture for generation {generation} names runner {}, and the worker \
                     holds {}",
                    key.0,
                    instances.len()
                ))),
            };
            let _ = reply.send(result);
        }
    }
}

/// Drops any cancelled queued `Work` items from `work_rx` and `deferred_work` (releasing their
/// `Work::instances` CUDA leases) as well as any cancelled `trial_instances`, then asks
/// [`CaptureCoordinator::flush_drains`] which pending drains have reached zero leases and wakes
/// their waiters.
fn flush_drains(
    work_rx: &Receiver<Work>,
    deferred_work: &mut VecDeque<Work>,
    trial_instances: &mut BTreeMap<(u64, usize), Pair>,
    readiness: &Readiness,
    pending_drains: &mut Vec<(u64, std::sync::mpsc::SyncSender<()>)>,
) {
    if pending_drains.is_empty() {
        return;
    }
    trial_instances.retain(|&(generation, _), _| !readiness.is_bg_cancelled(generation));
    while let Ok(work) = work_rx.try_recv() {
        let generation = work.kernels.number();
        if !work.cancelled.load(Ordering::Acquire) && !readiness.is_bg_cancelled(generation) {
            deferred_work.push_back(work);
        }
    }
    deferred_work.retain(|work| {
        !work.cancelled.load(Ordering::Acquire) && !readiness.is_bg_cancelled(work.kernels.number())
    });

    let drained = readiness.flush_drains();
    let waiters = std::mem::take(pending_drains);
    for (generation, done) in waiters {
        if drained.contains(&generation) || readiness.is_drained(generation) {
            let _ = done.send(());
        } else {
            pending_drains.push((generation, done));
        }
    }
}

/// Plans (if not yet planned) and captures one bucket on demand without instantiating it.
fn capture_on_demand(
    device: Option<DeviceId>,
    (capture, planning): (&dyn Forward, &dyn Forward),
    (runner, bucket): &Key,
    (kernels, serving): (&Arc<Generation>, Option<&Generation>),
    force_replan: bool,
    (used, planned): (&mut FirstUses, &mut BTreeSet<Key>),
) -> Result<Graph> {
    let generation = kernels.number();
    let graphs = capture.graphs();
    let began = Instant::now();
    // Re-profile cold or `evict_unused`-evicted buckets if their cached profile was recorded under
    // a replaced model generation whose kernel keys are no longer in `kernels`.
    graphs.refresh_profile_if_stale(capture, bucket, serving, kernels)?;
    let first = graphs.first_uses(bucket, serving, kernels, used)?;
    let key = (*runner, bucket.clone());
    if !first.is_empty() || force_replan || !planned.contains(&key) {
        planning.graphs().plan(planning, bucket, kernels)?;
        for kernel in &first {
            used.insert(Arc::as_ptr(kernel) as usize, Arc::downgrade(kernel));
        }
        planned.insert(key);
    }
    let plan_time = began.elapsed();

    registry::take_crossings();
    let graph = graphs.capture(capture, bucket, kernels)?;
    let crossings = registry::take_crossings();
    let costs = graph.costs();
    tracing::info!(
        device = ?device,
        runner = *runner,
        %bucket,
        generation,
        plan_ms = plan_time.as_secs_f64() * 1e3,
        first_uses = first.len(),
        capture_ms = costs.capture.as_secs_f64() * 1e3,
        segments = costs.segments,
        kernel_nodes = costs.kernel_nodes,
        crossings,
        "a cold bucket was captured on demand"
    );
    Ok(graph)
}

/// Examines, plans and captures each bucket of `work` in order, and hands each result to
/// the worker. The first failure is passed too, and ends the work: no later bucket of the
/// generation is examined.
///
/// During warm-up (`work.serving.is_none()`) when `work.extra_capturers` provides additional
/// independent capture instances, any bucket that launches a native kernel whose first use was
/// not planned is planned and captured sequentially first, and all remaining buckets (which
/// execute nothing on the GPU and only record CUDA graphs under `CaptureMode::Relaxed`) are
/// captured concurrently across the primary and extra capture instances.
#[expect(clippy::too_many_arguments)]
fn capture(
    slot_id: usize,
    device: Option<DeviceId>,
    (instances, trial_instances): (&mut Instances, &mut BTreeMap<(u64, usize), Pair>),
    queue: &Queue,
    (priority_rx, work_rx, deferred_work): (
        &Receiver<PriorityJob>,
        &Receiver<Work>,
        &mut VecDeque<Work>,
    ),
    readiness: &Readiness,
    mut work: Work,
    (used, planned): (&mut FirstUses, &mut BTreeSet<Key>),
    pending_drains: &mut Vec<(u64, std::sync::mpsc::SyncSender<()>)>,
    (idle, idle_rx): (&IdleSignal, &Receiver<()>),
) {
    let generation = work.kernels.number();

    // Process pre-planned kernel-source graph retargets first (hottest MRU buckets first) through
    // the process-wide serving-priority background lane (`try_enter_background`) so `cuGraphClone`
    // and `cuGraphInstantiate` defer immediately to live serving collectives without blind sleeps.
    // Service incoming priority requests (on-demand capture, Renew, DrainGeneration) between
    // graphs so live serving never stalls behind background retargeting.
    if !work.retargets.is_empty() {
        let retargets = std::mem::take(&mut work.retargets);
        let total = retargets.len();
        let began = Instant::now();
        let mut failed = false;
        let mut total_nodes = 0_usize;

        for (key, plan) in retargets {
            drain_priority(
                device,
                (instances, trial_instances),
                Some(&mut work),
                (priority_rx, work_rx, deferred_work),
                readiness,
                (used, planned),
                pending_drains,
            );
            if work.cancelled.load(Ordering::Acquire) || readiness.is_bg_cancelled(generation) {
                break;
            }
            let Some(_bg) =
                platform::driver_gate::try_enter_background("retarget_template", &work.cancelled)
            else {
                break;
            };
            let templated = plan.build_template();
            drop(_bg);
            // Release the background lane and drain priority work between `cuGraphClone`/retarget
            // and `cuGraphInstantiateWithFlags` so live serving collectives can interleave cleanly.
            let built = match templated {
                Ok((mut graph, nodes, Some(inst_device))) => {
                    drain_priority(
                        device,
                        (instances, trial_instances),
                        Some(&mut work),
                        (priority_rx, work_rx, deferred_work),
                        readiness,
                        (used, planned),
                        pending_drains,
                    );
                    if work.cancelled.load(Ordering::Acquire)
                        || readiness.is_bg_cancelled(generation)
                    {
                        break;
                    }
                    let bytes = graph.costs().bytes;
                    // Only hold `BACKGROUND_LANE` when `bytes.is_some()` (pure
                    // `cuGraphInstantiateWithFlags` with no `MeasuredWindow` or Storage Server
                    // reclaim RPC). When `bytes.is_none()`, `refresh_costs` enters
                    // `MeasuredWindow` / OOM `request_reclaim` RPC and defers to serving through
                    // `Graph::instantiate`'s inner `enter_driver_op`.
                    let inst = if bytes.is_some() {
                        let Some(_bg) = platform::driver_gate::try_enter_background(
                            "retarget_instantiate",
                            &work.cancelled,
                        ) else {
                            break;
                        };
                        graph.instantiate(inst_device, bytes)
                    } else {
                        graph.instantiate(inst_device, None)
                    };
                    inst.map(|()| (graph, nodes))
                }
                Ok((graph, nodes, None)) => Ok((graph, nodes)),
                Err(error) => Err(error),
            };
            let result = match built {
                Ok((graph, nodes)) => {
                    total_nodes = total_nodes.saturating_add(nodes);
                    Ok(Some(graph))
                }
                Err(error) => Err(error),
            };
            if deliver_captured(readiness, queue, generation, key, result) {
                failed = true;
                break;
            }
        }

        tracing::info!(
            device = ?device,
            generation,
            retargeted = total,
            nodes = total_nodes,
            elapsed_ms = began.elapsed().as_millis() as u64,
            "background graph retargeting finished"
        );
        if failed || work.cancelled.load(Ordering::Acquire) || readiness.is_bg_cancelled(generation)
        {
            return;
        }
    }

    let parallel_warmup = work.serving.is_none() && !work.extra_capturers.is_empty();

    if !parallel_warmup {
        // For background cold captures (`idle_only`), run already-planned buckets ahead of
        // unplanned ones once idle, and strictly gate EVERY cold bucket on `idle.is_idle()` so
        // neither `ops::plan` nor CUDA graph recording contends with live serving traffic.
        let order: Vec<usize> = if work.idle_only {
            let mut planned_first = Vec::with_capacity(work.buckets.len());
            let mut unplanned_after = Vec::new();
            for (idx, (key, _, _)) in work.buckets.iter().enumerate() {
                if planned.contains(key) {
                    planned_first.push(idx);
                } else {
                    unplanned_after.push(idx);
                }
            }
            planned_first.extend(unplanned_after);
            planned_first
        } else {
            (0..work.buckets.len()).collect()
        };

        for index in order {
            drain_priority(
                device,
                (instances, trial_instances),
                Some(&mut work),
                (priority_rx, work_rx, deferred_work),
                readiness,
                (used, planned),
                pending_drains,
            );
            if work.cancelled.load(Ordering::Acquire) || readiness.is_bg_cancelled(generation) {
                break;
            }

            let key = work.buckets[index].0.clone();
            if readiness.is_completed(generation, &key) {
                continue;
            }

            if work.idle_only {
                let mut stop = false;
                while !idle.is_idle() {
                    if work.cancelled.load(Ordering::Acquire)
                        || readiness.is_bg_cancelled(generation)
                    {
                        stop = true;
                        break;
                    }
                    crossbeam_channel::select! {
                        recv(priority_rx) -> msg => {
                            let Ok(pjob) = msg else {
                                return;
                            };
                            handle_priority(
                                pjob,
                                device,
                                (instances, trial_instances),
                                Some(&mut work),
                                (work_rx, deferred_work),
                                readiness,
                                (used, planned),
                                pending_drains,
                            );
                        }
                        recv(idle_rx) -> msg => {
                            if msg.is_err() {
                                stop = true;
                                break;
                            }
                        }
                        recv(work_rx) -> msg => {
                            let Ok(next_work) = msg else {
                                stop = true;
                                break;
                            };
                            deferred_work.push_back(next_work);
                        }
                    }
                }
                if stop
                    || work.cancelled.load(Ordering::Acquire)
                    || readiness.is_bg_cancelled(generation)
                {
                    break;
                }
                // Priority `CaptureNow` may have already completed this bucket while waiting.
                if readiness.is_completed(generation, &key) {
                    continue;
                }
            }

            let ((runner, bucket), held, examined) = &work.buckets[index];
            let outcome = match work.instances.get(runner).or_else(|| instances.get(runner)) {
                Some((capture, planning)) => capture_bucket(
                    device,
                    (&**capture, &**planning),
                    (*runner, bucket),
                    (held.as_ref(), *examined),
                    (&work, used, planned),
                ),
                None => Err(Error::Invariant(format!(
                    "generation {generation} names runner {runner}, and the worker holds {}",
                    instances.len()
                ))),
            };
            let result = match outcome {
                Ok(CaptureOutcome::Captured(graph)) => Ok(Some(*graph)),
                Ok(CaptureOutcome::Kept) => Ok(None),
                Ok(CaptureOutcome::Cancelled) => break,
                Err(error) => Err(error),
            };
            if deliver_captured(readiness, queue, generation, key, result) {
                break;
            }
        }
    } else {
        // Phase 1: plan and capture every bucket that launches a native kernel whose first use was
        // not planned, sequentially on this thread, so every native kernel's one-time host work
        // is done before parallel recording starts.
        let mut deferred: BTreeMap<usize, Vec<Bucket>> = BTreeMap::new();
        let mut stopped = false;
        for index in 0..work.buckets.len() {
            drain_priority(
                device,
                (instances, trial_instances),
                Some(&mut work),
                (priority_rx, work_rx, deferred_work),
                readiness,
                (used, planned),
                pending_drains,
            );
            if work.cancelled.load(Ordering::Acquire) || readiness.is_bg_cancelled(generation) {
                stopped = true;
                break;
            }
            let ((runner, bucket), held, examined) = &work.buckets[index];
            let key = (*runner, bucket.clone());
            if readiness.is_completed(generation, &key) {
                continue;
            }
            let Some((primary, planning)) =
                work.instances.get(runner).or_else(|| instances.get(runner))
            else {
                let err = Err(Error::Invariant(format!(
                    "generation {generation} names runner {runner}, and the worker holds {}",
                    instances.len()
                )));
                let _ = deliver_captured(readiness, queue, generation, key, err);
                stopped = true;
                break;
            };
            let needs_planning =
                match primary
                    .graphs()
                    .first_uses(bucket, None, &work.kernels, used)
                {
                    Ok(first) => !first.is_empty() || !planned.contains(&key),
                    Err(error) => {
                        let _ = deliver_captured(readiness, queue, generation, key, Err(error));
                        stopped = true;
                        break;
                    }
                };
            if !*examined || held.is_some() || needs_planning {
                let outcome = capture_bucket(
                    device,
                    (&**primary, &**planning),
                    (*runner, bucket),
                    (held.as_ref(), *examined),
                    (&work, used, planned),
                );
                let result = match outcome {
                    Ok(CaptureOutcome::Captured(graph)) => Ok(Some(*graph)),
                    Ok(CaptureOutcome::Kept) => Ok(None),
                    Ok(CaptureOutcome::Cancelled) => {
                        stopped = true;
                        break;
                    }
                    Err(error) => Err(error),
                };
                if deliver_captured(readiness, queue, generation, key, result) {
                    stopped = true;
                    break;
                }
            } else {
                deferred.entry(*runner).or_default().push(bucket.clone());
            }
        }

        // Phase 2: record all remaining buckets concurrently across independent capture instances.
        if !stopped {
            for (runner, buckets) in deferred {
                if work.cancelled.load(Ordering::Acquire)
                    || readiness.is_bg_cancelled(generation)
                    || buckets.is_empty()
                {
                    break;
                }
                let Some((primary, _)) = work
                    .instances
                    .get(&runner)
                    .or_else(|| instances.get(&runner))
                else {
                    break;
                };
                let extras = work.extra_capturers.remove(&runner).unwrap_or_default();
                let next = AtomicUsize::new(0);
                let failed = AtomicBool::new(false);
                let kernels = &work.kernels;
                let cancelled = &work.cancelled;

                let run_worker = |capturer: &dyn Forward| {
                    while !cancelled.load(Ordering::Acquire) && !failed.load(Ordering::Acquire) {
                        let idx = next.fetch_add(1, Ordering::Relaxed);
                        let Some(bucket) = buckets.get(idx) else {
                            break;
                        };
                        let result =
                            capture_bucket_recorded(device, capturer, (runner, bucket), kernels);
                        if deliver_captured(
                            readiness,
                            queue,
                            generation,
                            (runner, bucket.clone()),
                            result,
                        ) {
                            failed.store(true, Ordering::Release);
                            break;
                        }
                    }
                };

                std::thread::scope(|scope| {
                    for (slot, extra) in extras.into_iter().enumerate() {
                        let run_worker = &run_worker;
                        let name = match device {
                            Some(d) => format!("capture-s{slot_id}-d{}-w{}", d.0, slot + 1),
                            None => format!("capture-s{slot_id}-host-w{}", slot + 1),
                        };
                        if let Err(error) = std::thread::Builder::new()
                            .name(name)
                            .spawn_scoped(scope, move || {
                                let ctx = device.map(platform::PrimaryContext::retain);
                                if let Some(Err(error)) = &ctx {
                                    tracing::error!(
                                        ?device,
                                        %error,
                                        "parallel capture worker could not retain device context"
                                    );
                                }
                                let _entered = match &ctx {
                                    Some(Ok(c)) => match c.enter() {
                                        Ok(guard) => Some(guard),
                                        Err(error) => {
                                            tracing::error!(
                                                ?device,
                                                %error,
                                                "parallel capture worker could not enter device context"
                                            );
                                            None
                                        }
                                    },
                                    _ => None,
                                };
                                crate::heap::bind();
                                run_worker(&*extra);
                            })
                        {
                            tracing::warn!(
                                ?device,
                                slot,
                                %error,
                                "failed to spawn parallel capture worker; primary thread will drain remaining buckets"
                            );
                        }
                    }
                    run_worker(&**primary);
                });

                if failed.load(Ordering::Acquire) {
                    break;
                }
            }
        }
    }

    // Retain model/shape instances for an uncancelled trial generation so an on-demand
    // `CaptureNow` hitting an uncaptured cold bucket during the trial captures over the trial
    // model's own instances. Released on `Renew` (commit) or `DrainGeneration` (rollback).
    if work.serving.is_some()
        && !work.instances.is_empty()
        && !work.cancelled.load(Ordering::Acquire)
        && !readiness.is_bg_cancelled(generation)
    {
        for (runner, pair) in std::mem::take(&mut work.instances) {
            trial_instances.insert((generation, runner), pair);
        }
    }
}

/// Records `bucket`'s CUDA graph on `capture` when the bucket is already examined and planned.
fn capture_bucket_recorded(
    device: Option<DeviceId>,
    capture: &dyn Forward,
    (runner, bucket): (usize, &Bucket),
    kernels: &Arc<Generation>,
) -> Result<Option<Graph>> {
    let generation = kernels.number();
    registry::take_crossings();
    let graph = capture.graphs().capture(capture, bucket, kernels)?;
    let crossings = registry::take_crossings();
    let costs = graph.costs();
    tracing::info!(
        device = ?device,
        runner,
        %bucket,
        generation,
        examine_ms = 0.0_f64,
        plan_ms = 0.0_f64,
        first_uses = 0_usize,
        capture_ms = costs.capture.as_secs_f64() * 1e3,
        segments = costs.segments,
        kernel_nodes = costs.kernel_nodes,
        crossings,
        "a bucket was captured beside the serving graphs"
    );
    Ok(Some(graph))
}

/// Outcome of examining and capturing one background bucket, distinguishing an unchanged kept
/// graph from a background cancellation so cancelled work is never installed as "kept".
enum CaptureOutcome {
    Captured(Box<Graph>),
    Kept,
    Cancelled,
}

/// The result of one bucket: its graph under `work`'s generation, [`CaptureOutcome::Kept`] when
/// it keeps the graph it serves from, or [`CaptureOutcome::Cancelled`] when background work was
/// cancelled before completing. A bucket the generation `examined` already (every bucket of a
/// warm-up, whose launches the start's profile pass states, and one a generation of another model
/// profiled) is captured without another examination. A bucket is planned first when it
/// launches a native kernel whose first use was not planned on the device (`used`), when it is
/// captured over the generation's own instances, or when it was never planned on the device
/// (`planned`): its planning builds the plans native modules make for its shapes, which a
/// capture does not build. The kernels and the bucket it planned are recorded there.
fn capture_bucket(
    device: Option<DeviceId>,
    (capture, planning): (&dyn Forward, &dyn Forward),
    (runner, bucket): (usize, &Bucket),
    (held, examined): (Option<&Launches>, bool),
    (work, used, planned): (&Work, &mut FirstUses, &mut BTreeSet<Key>),
) -> Result<CaptureOutcome> {
    let generation = work.kernels.number();
    let began = Instant::now();

    let graphs = capture.graphs();
    let serving = work.serving.as_deref();
    let captured = examined || graphs.examine(capture, bucket, held, serving, &work.kernels)?;
    let examined = began.elapsed();
    if !captured && !work.recapture {
        return Ok(CaptureOutcome::Kept);
    }

    let began = Instant::now();
    graphs.refresh_profile_if_stale(capture, bucket, serving, &work.kernels)?;
    let first = graphs.first_uses(bucket, serving, &work.kernels, used)?;
    let key = (runner, bucket.clone());
    let own_instances =
        work.instances.contains_key(&runner) || work.promoted_runners.contains(&runner);
    if !first.is_empty() || (own_instances && work.force_replan) || !planned.contains(&key) {
        if work.cancelled.load(Ordering::Acquire) {
            return Ok(CaptureOutcome::Cancelled);
        }
        // Do NOT hold `BACKGROUND_LANE` across `graphs.plan`: planning workspace growth can call
        // `StorageClient::reserve_tag` (blocking Storage Server RPC waiting on in-process
        // reclaim). Native plan calls inside `ops::plan` acquire Tier-1 `enter_plan` (capture
        // exclusion) and yield once to active serving collectives without holding `driver_gate`
        // across the C++ invocation.
        planning.graphs().plan(planning, bucket, &work.kernels)?;
        for kernel in &first {
            used.insert(Arc::as_ptr(kernel) as usize, Arc::downgrade(kernel));
        }
        planned.insert(key);
    }
    let plan_time = began.elapsed();

    // The capture runs the forward once, on this thread: the crossings of the module boundary it
    // makes are its forward's (none for a model of the base's built-in packages). When running
    // beside a live serving epoch or generation, gate recording behind the serving-priority
    // background lane (`try_enter_background`) so concurrent local-GPU capture threads serialize
    // and yield to active serving collectives between buckets without blind sleeps.
    let mut graph = if work.co_resident || work.serving.is_some() {
        let Some(_bg) =
            platform::driver_gate::try_enter_background("capture_record", &work.cancelled)
        else {
            return Ok(CaptureOutcome::Cancelled);
        };
        registry::take_crossings();
        let captured = capture.graphs().capture(capture, bucket, &work.kernels)?;
        drop(_bg);
        captured
    } else {
        registry::take_crossings();
        capture.graphs().capture(capture, bucket, &work.kernels)?
    };
    let crossings = registry::take_crossings();
    // A graph of a bucket whose serving graph is instantiated is instantiated here, beside
    // serving, so the switch replays it with its launch alone: neither `cuGraphInstantiate` nor
    // a driver call that waits for the driver's resource lock runs on the serving thread at the
    // switch. The device bytes it takes are those its serving graph's instantiation took, stated
    // with no NVML query; they lie in the rank's standing update room. A warm-up's graphs are
    // instantiated by the worker once every one is installed (`Worker::instantiate`).
    let began = Instant::now();
    let resident = work.resident.get(&(runner, bucket.clone())).copied();
    let instantiated = match (work.serving.is_some(), device, resident) {
        (true, Some(device), Some(bytes)) => {
            let Some(_bg) =
                platform::driver_gate::try_enter_background("capture_instantiate", &work.cancelled)
            else {
                return Ok(CaptureOutcome::Cancelled);
            };
            graph.instantiate(device, Some(bytes))?;
            drop(_bg);
            true
        }
        _ => false,
    };
    let instantiate_ms = began.elapsed().as_secs_f64() * 1e3;
    let costs = graph.costs();
    tracing::info!(
        device = ?device,
        runner,
        %bucket,
        generation,
        examine_ms = examined.as_secs_f64() * 1e3,
        plan_ms = plan_time.as_secs_f64() * 1e3,
        first_uses = first.len(),
        capture_ms = costs.capture.as_secs_f64() * 1e3,
        segments = costs.segments,
        kernel_nodes = costs.kernel_nodes,
        crossings,
        instantiated,
        instantiate_ms,
        "a bucket was captured beside the serving graphs"
    );
    Ok(CaptureOutcome::Captured(Box::new(graph)))
}

/// Shared coordinator shell over the verified [`CaptureCoordinator`] state machine: tracks
/// readiness, background cancellation, lease draining, high-priority `Renew` preemption, and
/// stashed CUDA `Graph` handles behind one mutex.
#[derive(Default)]
pub(crate) struct Readiness {
    inner: Mutex<CoordinatorInner>,
}

/// One waiting submission registered against a generation's readiness, with its optional bucket
/// subset (`None` means every ordered bucket of the generation).
type Waiter = (Option<Vec<WorkerKey>>, Arc<SubmissionState>);

/// Concrete resource maps and OS waiter lists accompanying [`CaptureCoordinator`].
/// Every state transition decision is delegated to `coord`.
#[derive(Default)]
struct CoordinatorInner {
    coord: CaptureCoordinator,
    bucket_to_id: BTreeMap<Bucket, BucketId>,
    id_to_bucket: Vec<Bucket>,
    handles: BTreeMap<(u64, WorkerKey), Result<Option<Graph>>>,
    cancel_flags: BTreeMap<u64, Vec<Arc<AtomicBool>>>,
    trial_instance_keys: BTreeSet<(u64, usize)>,
    failed_reasons: BTreeMap<u64, String>,
    waiters: BTreeMap<u64, Vec<Waiter>>,
}

impl CoordinatorInner {
    fn intern_bucket(&mut self, bucket: &Bucket) -> BucketId {
        if let Some(&id) = self.bucket_to_id.get(bucket) {
            return id;
        }
        let id = self.id_to_bucket.len() as BucketId;
        self.id_to_bucket.push(bucket.clone());
        self.bucket_to_id.insert(bucket.clone(), id);
        id
    }

    fn intern_key(&mut self, key: &Key) -> WorkerKey {
        (key.0, self.intern_bucket(&key.1))
    }

    fn resolve_keys(&self, keys: &[WorkerKey]) -> Vec<Key> {
        keys.iter()
            .filter_map(|&(runner, bid)| {
                self.id_to_bucket
                    .get(bid as usize)
                    .map(|bucket| (runner, bucket.clone()))
            })
            .collect()
    }

    fn settle_generation(
        &mut self,
        generation: u64,
    ) -> Vec<(Arc<SubmissionState>, std::result::Result<(), String>)> {
        let Some(waiters) = self.waiters.remove(&generation) else {
            return Vec::new();
        };
        let mut settled = Vec::new();
        let mut waiting = Vec::new();
        for (keys, state) in waiters {
            match self.coord.readiness_settled(generation, keys.as_deref()) {
                Some(Ok(())) => settled.push((state, Ok(()))),
                Some(Err(())) => {
                    let reason = self
                        .failed_reasons
                        .get(&generation)
                        .cloned()
                        .unwrap_or_else(|| format!("generation {generation} failed"));
                    settled.push((state, Err(reason)));
                }
                None => waiting.push((keys, state)),
            }
        }
        if !waiting.is_empty() {
            self.waiters.insert(generation, waiting);
        }
        settled
    }
}

impl Readiness {
    /// Registers an initial default capture/planning instance for `runner` under `generation`.
    pub(crate) fn register_instance(&self, runner: usize, generation: u64) {
        let _ = lock(&self.inner)
            .coord
            .register_instance(runner, generation);
    }

    /// Submits background `Work` for `generation`, registering its lock-free interrupt flag and
    /// any trial instance keys eligible for zero-allocation promotion at commit.
    pub(crate) fn submit_work(
        &self,
        generation: u64,
        cancelled: Arc<AtomicBool>,
        trial_runners: &[usize],
    ) -> bool {
        let mut inner = lock(&self.inner);
        if !inner.coord.submit_work(generation) {
            return false;
        }
        inner
            .cancel_flags
            .entry(generation)
            .or_default()
            .push(cancelled);
        for &runner in trial_runners {
            inner.trial_instance_keys.insert((generation, runner));
        }
        true
    }

    /// Whether the capture thread owns a trial instance pair for `(generation, runner)` that can
    /// be promoted in place on commit.
    pub(crate) fn has_trial_instance(&self, generation: u64, runner: usize) -> bool {
        lock(&self.inner)
            .trial_instance_keys
            .contains(&(generation, runner))
    }

    /// Clears recorded trial instance keys for `runner` up to `generation` after promotion or
    /// replacement completes.
    pub(crate) fn clear_trial_instances_up_to(&self, runner: usize, generation: u64) {
        lock(&self.inner)
            .trial_instance_keys
            .retain(|&(g, r)| !(r == runner && g <= generation));
    }

    /// Cancels every active or queued background capture, drops every stashed graph outside the
    /// lock, and settles any pending readiness waiters as cancelled.
    ///
    /// Called during orderly worker retirement (before joining the capture thread and flushing
    /// deferred CUDA releases) and if background capture observes a closed worker queue, so no
    /// stashed `CUgraph` survives in `Worker`'s shared `Arc<Readiness>` into `ncclCommDestroy`.
    pub(crate) fn shutdown(&self) {
        let (dropped_handles, cancelled_waiters) = {
            let mut inner = lock(&self.inner);
            inner.coord.cancel_background_older_than(u64::MAX);
            for flags in std::mem::take(&mut inner.cancel_flags).into_values() {
                for flag in flags {
                    flag.store(true, Ordering::Release);
                }
            }
            let dropped_handles = std::mem::take(&mut inner.handles);
            inner.trial_instance_keys.clear();
            let cancelled_waiters: Vec<Arc<SubmissionState>> = std::mem::take(&mut inner.waiters)
                .into_values()
                .flatten()
                .map(|(_, state)| state)
                .collect();
            (dropped_handles, cancelled_waiters)
        };
        drop(dropped_handles);
        platform::driver_gate::notify_background_waiters();
        for state in cancelled_waiters {
            state.finish(Status::Cancelled);
        }
    }

    /// Cancels background work and stashed captures for all generations strictly older than `next`.
    pub(crate) fn cancel_background_older_than(&self, next: u64) {
        let dropped_handles: Vec<Result<Option<Graph>>> = {
            let mut inner = lock(&self.inner);
            inner.coord.cancel_background_older_than(next);
            let old_gens: Vec<u64> = inner
                .cancel_flags
                .keys()
                .copied()
                .filter(|&g| g < next)
                .collect();
            for g in old_gens {
                if let Some(flags) = inner.cancel_flags.remove(&g) {
                    for flag in flags {
                        flag.store(true, Ordering::Release);
                    }
                }
            }
            let old_keys: Vec<(u64, WorkerKey)> = inner
                .handles
                .keys()
                .copied()
                .filter(|(g, _)| *g < next)
                .collect();
            inner.trial_instance_keys.retain(|&(g, _)| g >= next);
            old_keys
                .into_iter()
                .filter_map(|k| inner.handles.remove(&k))
                .collect()
        };
        drop(dropped_handles);
        platform::driver_gate::notify_background_waiters();
    }

    /// Cancels, retires, and registers a drain waiter for `generation`, dropping stashed handles
    /// outside the coordinator lock.
    pub(crate) fn cancel_and_drain(&self, generation: u64) {
        let dropped_handles: Vec<Result<Option<Graph>>> = {
            let mut inner = lock(&self.inner);
            inner.coord.cancel_and_drain(generation);
            if let Some(flags) = inner.cancel_flags.remove(&generation) {
                for flag in flags {
                    flag.store(true, Ordering::Release);
                }
            }
            let old_keys: Vec<(u64, WorkerKey)> = inner
                .handles
                .keys()
                .copied()
                .filter(|(g, _)| *g == generation)
                .collect();
            inner.trial_instance_keys.retain(|&(g, _)| g != generation);
            old_keys
                .into_iter()
                .filter_map(|k| inner.handles.remove(&k))
                .collect()
        };
        drop(dropped_handles);
        platform::driver_gate::notify_background_waiters();
    }

    /// Enqueues a high-priority `Renew` replacing `runner`'s default instance with `generation`.
    pub(crate) fn enqueue_renew(&self, runner: usize, generation: u64) -> bool {
        lock(&self.inner).coord.enqueue_renew(runner, generation)
    }

    /// Records completion of a high-priority `Renew` on the capture thread.
    pub(crate) fn run_renew_for(&self, runner: usize, generation: u64) {
        let _ = lock(&self.inner).coord.run_renew_for(runner, generation);
    }

    /// Whether any high-priority `Renew` is currently pending.
    pub(crate) fn has_pending_renew(&self) -> bool {
        !lock(&self.inner).coord.renew_pending.is_empty()
    }

    /// Admits queued background `Work` for `generation` onto the capture thread when no `Renew`
    /// is pending and no other `active_work` is running.
    pub(crate) fn start_bg_work_for(&self, generation: u64) -> bool {
        lock(&self.inner).coord.start_bg_work_for(generation)
    }

    /// Clears `active_work` after `Work` and its `Work::instances` leases have been dropped.
    pub(crate) fn finish_active_work(&self) {
        lock(&self.inner).coord.finish_active_work();
    }

    /// Whether background work for `generation` was cancelled.
    pub(crate) fn is_bg_cancelled(&self, generation: u64) -> bool {
        lock(&self.inner).coord.is_bg_cancelled(generation)
    }

    /// Whether `key` has already been captured (background or on demand) for `generation`.
    pub(crate) fn is_completed(&self, generation: u64, key: &Key) -> bool {
        let inner = lock(&self.inner);
        inner
            .bucket_to_id
            .get(&key.1)
            .is_some_and(|&bid| inner.coord.is_completed(generation, (key.0, bid)))
    }

    /// Whether `generation` has been confirmed completely drained of capture-thread leases.
    pub(crate) fn is_drained(&self, generation: u64) -> bool {
        lock(&self.inner).coord.is_drained(generation)
    }

    /// Completes any pending drains whose capture-thread leases are zero.
    pub(crate) fn flush_drains(&self) -> Vec<u64> {
        lock(&self.inner).coord.flush_drains()
    }

    /// Records one completed background bucket through [`CaptureCoordinator::finish_bg_capture`].
    /// Returns `true` when stashed, `false` when dropped because `generation` was cancelled.
    pub(crate) fn finish_bg_capture(
        &self,
        generation: u64,
        key: &Key,
        result: Result<Option<Graph>>,
    ) -> bool {
        let dropped = {
            let mut inner = lock(&self.inner);
            let wk = inner.intern_key(key);
            let has_graph = matches!(&result, Ok(Some(_)));
            match inner.coord.finish_bg_capture(generation, wk, has_graph) {
                StashOutcome::Stashed => {
                    let prev = inner.handles.insert((generation, wk), result);
                    (true, prev)
                }
                StashOutcome::DroppedCancelled => (false, Some(result)),
            }
        };
        drop(dropped.1);
        dropped.0
    }

    /// Worker thread pops a stashed background capture for installation through
    /// [`CaptureCoordinator::take_for_install`]. Returns `Ok(None)` when cancelled or already
    /// consumed on demand; returns `Err` (and fails readiness atomically) when capture failed.
    pub(crate) fn take_for_install(
        &self,
        generation: u64,
        key: &Key,
    ) -> Result<Option<Option<Graph>>> {
        enum Action {
            Install(Option<Graph>),
            Skip(Option<Result<Option<Graph>>>),
            Failed(
                Error,
                Vec<(Arc<SubmissionState>, std::result::Result<(), String>)>,
            ),
        }

        let action = {
            let mut inner = lock(&self.inner);
            let wk = inner.intern_key(key);
            if inner.coord.is_bg_cancelled(generation) {
                let _ = inner.coord.take_for_install(generation, wk);
                Action::Skip(inner.handles.remove(&(generation, wk)))
            } else if matches!(inner.handles.get(&(generation, wk)), Some(Err(_))) {
                let _ = inner.coord.take_for_install(generation, wk);
                let Some(Err(error)) = inner.handles.remove(&(generation, wk)) else {
                    unreachable!("checked Err above")
                };
                inner
                    .failed_reasons
                    .entry(generation)
                    .or_insert_with(|| error.to_string());
                inner.coord.fail_readiness(generation);
                let settled = inner.settle_generation(generation);
                Action::Failed(error, settled)
            } else {
                match inner.coord.take_for_install(generation, wk) {
                    InstallDecision::Install { .. } => {
                        match inner.handles.remove(&(generation, wk)) {
                            Some(Ok(graph)) => Action::Install(graph),
                            Some(Err(error)) => {
                                inner
                                    .failed_reasons
                                    .entry(generation)
                                    .or_insert_with(|| error.to_string());
                                inner.coord.fail_readiness(generation);
                                let settled = inner.settle_generation(generation);
                                Action::Failed(error, settled)
                            }
                            None => Action::Skip(None),
                        }
                    }
                    InstallDecision::AlreadyConsumed | InstallDecision::DropCancelled => {
                        Action::Skip(inner.handles.remove(&(generation, wk)))
                    }
                }
            }
        };

        match action {
            Action::Install(graph) => Ok(Some(graph)),
            Action::Skip(dropped) => {
                drop(dropped);
                Ok(None)
            }
            Action::Failed(error, settled) => {
                finish(settled);
                Err(error)
            }
        }
    }

    /// Queries [`CaptureCoordinator::on_demand_capture`] for a cold bucket miss: returns
    /// `Ok(Some(graph))` when background capture already stashed it, `Ok(None)` when the caller
    /// should execute high-priority `CaptureNow`, and `Err` when `generation` was retired or the
    /// stashed capture failed.
    pub(crate) fn on_demand_lookup(&self, generation: u64, key: &Key) -> Result<Option<Graph>> {
        let mut inner = lock(&self.inner);
        let wk = inner.intern_key(key);
        match inner.coord.on_demand_capture(generation, wk) {
            OnDemandDecision::Retired => Err(Error::State(
                "generation was retired before on-demand capture",
            )),
            OnDemandDecision::FromStash { .. } => match inner.handles.remove(&(generation, wk)) {
                Some(Ok(Some(graph))) => Ok(Some(graph)),
                Some(Ok(None)) | None => Ok(None),
                Some(Err(error)) => Err(error),
            },
            OnDemandDecision::CaptureNow => Ok(None),
        }
    }

    /// The preparation of generation `generation` began: it examines the buckets of `order`, in
    /// that order, the first `fresh` of which have no graph that serves them, and the first
    /// `foreground` of which form the compact hot set gating `Prepared` and initial switch.
    pub(crate) fn begin(&self, generation: u64, order: Vec<Key>, fresh: usize, foreground: usize) {
        let settled = {
            let mut inner = lock(&self.inner);
            let order_ids: Vec<WorkerKey> = order.iter().map(|k| inner.intern_key(k)).collect();
            inner
                .coord
                .begin_readiness(generation, order_ids, fresh, foreground);
            inner.failed_reasons.remove(&generation);
            inner.settle_generation(generation)
        };
        finish(settled);
    }

    /// The worker installed the result of `key` for generation `generation`.
    pub(crate) fn ready(&self, generation: u64, key: Key) {
        let settled = {
            let mut inner = lock(&self.inner);
            let wk = inner.intern_key(&key);
            inner.coord.mark_ready(generation, wk);
            inner.settle_generation(generation)
        };
        finish(settled);
    }

    /// Generation `generation` will not be ready, for `reason`: every wait for it fails.
    pub(crate) fn fail(&self, generation: u64, reason: String) {
        let settled = {
            let mut inner = lock(&self.inner);
            inner.failed_reasons.entry(generation).or_insert(reason);
            inner.coord.fail_readiness(generation);
            inner.settle_generation(generation)
        };
        finish(settled);
    }

    /// Forgets every readiness entry up to `generation`, once its update ended: a later wait for
    /// one of them waits for a preparation that does not come.
    pub(crate) fn forget(&self, generation: u64) {
        let mut inner = lock(&self.inner);
        let mut to_forget: BTreeSet<u64> = BTreeSet::new();
        for i in 0..inner.coord.readiness_order.len() {
            let g = *inner.coord.readiness_order.key_at(i);
            if g <= generation {
                to_forget.insert(g);
            }
        }
        for i in 0..inner.coord.readiness_failed.len() {
            let g = *inner.coord.readiness_failed.key_at(i);
            if g <= generation {
                to_forget.insert(g);
            }
        }
        for &g in inner.failed_reasons.keys() {
            if g <= generation {
                to_forget.insert(g);
            }
        }
        for &g in inner.waiters.keys() {
            if g <= generation {
                to_forget.insert(g);
            }
        }
        for g in to_forget {
            inner.coord.forget_readiness(g);
            inner.failed_reasons.remove(&g);
            inner.waiters.remove(&g);
        }
        // Retain `generation`'s cancellation flags so background cold captures of a newly
        // committed reshaped generation keep running until a subsequent generation prepares.
        inner.cancel_flags.retain(|&g, _| g >= generation);
    }

    /// The buckets generation `generation` examines, in order, and how many of the first of
    /// them no serving graph serves; `None` before its preparation began.
    pub(crate) fn order(&self, generation: u64) -> Option<(Vec<Key>, usize)> {
        let inner = lock(&self.inner);
        let order = inner.coord.readiness_order.get(&generation)?;
        let fresh = inner
            .coord
            .readiness_fresh
            .get(&generation)
            .copied()
            .unwrap_or(0);
        Some((inner.resolve_keys(order), fresh))
    }

    /// The buckets generation `generation` examines, in order, and how many leading hot buckets
    /// gate `Prepared` and initial switch (`groups[0]`); `None` before its preparation began.
    pub(crate) fn foreground(&self, generation: u64) -> Option<(Vec<Key>, usize)> {
        let inner = lock(&self.inner);
        let order = inner.coord.readiness_order.get(&generation)?;
        let foreground = inner
            .coord
            .readiness_foreground
            .get(&generation)
            .copied()
            .unwrap_or(0);
        Some((inner.resolve_keys(order), foreground))
    }

    /// A submission that completes once the worker installed the result of every bucket of
    /// `keys` for generation `generation` (every bucket it examines when `keys` is `None`), and
    /// fails once the generation will not be ready. A bucket the generation does not examine is
    /// ready. A wait for a generation whose preparation has not begun waits for it to begin.
    pub(crate) fn wait(&self, generation: u64, keys: Option<Vec<Key>>) -> Submission {
        let (submission, state) = Submission::pending(SubmissionId(generation));

        let settled = {
            let mut inner = lock(&self.inner);
            let key_ids = keys.map(|ks| ks.iter().map(|k| inner.intern_key(k)).collect());
            inner
                .waiters
                .entry(generation)
                .or_default()
                .push((key_ids, state));
            inner.settle_generation(generation)
        };
        finish(settled);
        submission
    }
}

/// Completes `settled` waits, outside the readiness's lock: completing one calls its wakers.
fn finish(settled: Vec<(Arc<SubmissionState>, std::result::Result<(), String>)>) {
    for (state, result) in settled {
        let status = match result {
            Ok(()) => Status::Success((BatchOutput::default(), Vec::new())),
            Err(reason) => {
                let fault: Arc<Fault> = Arc::new(Error::Invalid(reason));
                Status::Failed(fault)
            }
        };
        state.finish(status);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn multi_slot_capturers_isolate_readiness_idle_signals_and_cancellation() {
        let (idle_a, idle_rx_a) = IdleSignal::new();
        let (idle_b, idle_rx_b) = IdleSignal::new();
        let readiness_a = Arc::new(Readiness::default());
        let readiness_b = Arc::new(Readiness::default());
        let queue_a = Queue::new(Vec::new());
        let queue_b = Queue::new(Vec::new());

        let cap_a = Capturer::spawn(
            None,
            Instances::new(),
            1,
            queue_a,
            Arc::clone(&readiness_a),
            (FirstUses::new(), BTreeSet::new()),
            (Arc::clone(&idle_a), idle_rx_a),
        )
        .expect("slot A capturer starts");
        let cap_b = Capturer::spawn(
            None,
            Instances::new(),
            1,
            queue_b,
            Arc::clone(&readiness_b),
            (FirstUses::new(), BTreeSet::new()),
            (Arc::clone(&idle_b), idle_rx_b),
        )
        .expect("slot B capturer starts");

        let bucket = Bucket::decode(4, true);
        let key = (0_usize, bucket);
        readiness_a.begin(2, vec![key.clone()], 1, 1);
        readiness_b.begin(2, vec![key.clone()], 1, 1);

        // Busy state and cancellation on slot A never leak into slot B.
        idle_a.set_idle(false);
        assert!(!idle_a.is_idle());
        assert!(idle_b.is_idle());

        cap_a
            .cancel_and_drain(2)
            .expect("slot A cancels and drains independently");
        assert!(readiness_a.is_bg_cancelled(2));
        assert!(!readiness_b.is_bg_cancelled(2));

        let wait_b = readiness_b.wait(2, None);
        readiness_b.ready(2, key);
        assert!(matches!(wait_b.wait(), Status::Success(_)));

        drop(cap_a);
        drop(cap_b);
    }

    #[test]
    fn stopped_capturer_surfaces_state_error_on_cancel_and_drain() {
        let (work_tx, work_rx) = crossbeam_channel::unbounded();
        let (priority_tx, priority_rx) = crossbeam_channel::unbounded();
        drop(work_rx);
        drop(priority_rx);
        let (idle, _idle_rx) = IdleSignal::new();
        let readiness = Arc::new(Readiness::default());
        readiness.begin(7, vec![(0, Bucket::decode(4, true))], 1, 1);

        let capturer = Capturer {
            work: Some(work_tx),
            priority: Some(priority_tx),
            readiness,
            idle,
            thread: None,
        };
        assert!(matches!(capturer.cancel_and_drain(7), Err(Error::State(_))));
    }
}
