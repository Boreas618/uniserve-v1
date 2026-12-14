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

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::Instant;

use crossbeam_channel::{Receiver, Sender};
use hlse_core::graph_lease::{
    CaptureCoordinator, CaptureInput, CaptureOutput, ColdFinishDecision, ColdFinishKind,
    ColdInstallDecision, ColdQuery, InstallDecision, StashOutcome, WorkerKey,
};
use hlse_core::machine::Machine;

#[inline]
fn cc_step(cc: &mut CaptureCoordinator, input: CaptureInput) -> CaptureOutput {
    cc.take(input);
    let Some(out) = cc.next() else {
        unreachable!("CaptureCoordinator::take must emit exactly one CaptureOutput")
    };
    out
}

#[inline]
fn cc_ack(cc: &mut CaptureCoordinator, input: CaptureInput) -> bool {
    match cc_step(cc, input) {
        CaptureOutput::Ack => true,
        CaptureOutput::Refused => false,
        other => unreachable!("unexpected CaptureCoordinator output {other:?}"),
    }
}
use ops::Generation;
use platform::DeviceId;
use service::lock;

use crate::batch::BatchOutput;
use crate::runner::buckets::{Bucket, PlanLogitsTier, PlanModeClass, PlanTokenTier};
use crate::runner::graphs::{BucketIds, FirstUses, Graph, Launches, Profiles, RetargetPlan};
use crate::runner::{Forward, Retired};
use crate::worker::completion::{
    ColdInstallAction, Fault, Status, Submission, SubmissionId, SubmissionState,
};
use crate::worker::queue::Queue;
use crate::worker::{Error, Job, Result};
use platform::Background;

/// A bucket of one of a worker's runners: the runner's index among the worker's, and the bucket.
/// The ranks of a group hold the same runners in the same order, each stating the same buckets,
/// so a key names one bucket on every rank.
pub(crate) type Key = (usize, Bucket);

type ColdStatus = Status<(BatchOutput, Vec<storage::runtime::Request>), Fault>;

pub(crate) use crate::runner::Pair;

/// Forward instances of runners, by each runner's index among its worker's.
pub(crate) type Instances = BTreeMap<usize, Pair>;

/// One bucket a generation hands the capture thread: its key, the launches of the graph it
/// serves from (`None` at warm-up, for a bucket of a shape the generation prepared, and for one
/// the generation captures first), and whether the generation examined it already, so it is
/// captured without another examination.
pub(crate) type Handed = (Key, Option<Launches>, bool);

/// Native-plan coverage for one runner (mode classes, token-dimension tiers, logits-dimension
/// tiers, and `PREFILL_SCORED` token tiers). A bucket is covered once its mode class, token tier,
/// output logits tier (when `has_outputs()`), and scored token tier (when `is_scores()`) have all
/// been planned on the device.
#[derive(Default)]
struct TierSet {
    modes: BTreeSet<PlanModeClass>,
    tokens: BTreeSet<PlanTokenTier>,
    logits: BTreeSet<PlanLogitsTier>,
    scored_tokens: BTreeSet<PlanTokenTier>,
}

impl TierSet {
    fn record(&mut self, bucket: &Bucket) {
        self.modes.insert(bucket.mode_class());
        self.tokens.insert(bucket.token_tier());
        if bucket.mode.has_outputs() {
            self.logits.insert(bucket.logits_tier());
        }
        if bucket.mode.is_scores() {
            self.scored_tokens.insert(bucket.token_tier());
        }
    }

    fn covers(&self, bucket: &Bucket) -> bool {
        self.modes.contains(&bucket.mode_class())
            && self.tokens.contains(&bucket.token_tier())
            && (!bucket.mode.has_outputs() || self.logits.contains(&bucket.logits_tier()))
            && (!bucket.mode.is_scores() || self.scored_tokens.contains(&bucket.token_tier()))
    }
}

/// Per-runner native-plan tier coverage owned by the capture thread across the serving default
/// instances and any active trial instances (`Change::Model` / `Change::Shapes` with
/// `force_replan`).
#[derive(Default)]
struct PlannedTiers {
    default: BTreeMap<usize, TierSet>,
    trial: BTreeMap<(u64, usize), TierSet>,
}

impl PlannedTiers {
    fn from_startup(buckets: BTreeSet<Key>) -> Self {
        let mut tiers = Self::default();
        for (runner, bucket) in buckets {
            tiers.record_default(runner, &bucket);
        }
        tiers
    }

    fn begin_trial(&mut self, generation: u64, runner: usize) {
        self.trial.entry((generation, runner)).or_default();
    }

    fn has_trial(&self, generation: u64, runner: usize) -> bool {
        self.trial.contains_key(&(generation, runner))
    }

    fn record_default(&mut self, runner: usize, bucket: &Bucket) {
        self.default.entry(runner).or_default().record(bucket);
    }

    fn covers_default(&self, runner: usize, bucket: &Bucket) -> bool {
        self.default
            .get(&runner)
            .is_some_and(|set| set.covers(bucket))
    }

    fn record_trial(&mut self, generation: u64, runner: usize, bucket: &Bucket) {
        self.trial
            .entry((generation, runner))
            .or_default()
            .record(bucket);
    }

    fn covers_trial(&self, generation: u64, runner: usize, bucket: &Bucket) -> bool {
        self.trial
            .get(&(generation, runner))
            .is_some_and(|set| set.covers(bucket))
    }

    /// Promotes a committed trial generation's planned tiers for `runner` into `default` (when
    /// that trial planned under `force_replan`) and clears trial tiers at or below `generation`.
    fn promote_trial(&mut self, generation: u64, runner: usize) {
        if let Some(set) = self.trial.remove(&(generation, runner)) {
            self.default.insert(runner, set);
        }
        self.trial
            .retain(|&(g, r), _| !(r == runner && g <= generation));
    }

    /// Clears default and prior trial tiers for `runner` when a freshly constructed capture pair
    /// replaces the runner's instance without a promoted trial pair.
    fn reset_runner(&mut self, generation: u64, runner: usize) {
        self.default.remove(&runner);
        self.trial
            .retain(|&(g, r), _| !(r == runner && g <= generation));
    }

    /// Discards trial tiers for a rolled-back or drained generation without disturbing serving
    /// `default` tiers.
    fn clear_trial(&mut self, generation: u64) {
        self.trial.retain(|&(g, _), _| g != generation);
    }

    fn retain_uncancelled(&mut self, readiness: &Readiness) {
        self.trial
            .retain(|&(generation, _), _| !readiness.is_bg_cancelled(generation));
    }
}

/// Ensures any waiter blocked on `Readiness` (including `wait_preplans` during `Thread::switch`)
/// wakes immediately if the capture thread ever unwinds unexpectedly.
struct ShutdownOnExit(Arc<Readiness>);

impl Drop for ShutdownOnExit {
    fn drop(&mut self) {
        self.0.shutdown();
    }
}

/// A generation's buckets passed to the capture thread.
pub(crate) struct Work {
    /// The generation the buckets are captured under.
    pub(crate) kernels: Arc<Generation>,
    /// The generation that serves beside it, `None` at warm-up, when no bucket has a graph.
    pub(crate) serving: Option<Arc<Generation>>,
    /// Independent native-plan representative tiers (`plan_tier_buckets`) walked on the isolated
    /// planning stream before `Readiness::wait` / `Thread::switch` can settle, ensuring no live
    /// collective eager forward ever encounters an un-planned shape.
    pub(crate) preplans: Vec<Key>,
    /// The buckets in the order they are examined.
    pub(crate) buckets: Vec<Handed>,
    /// Pre-planned graph retargets executed concurrently on the background capture pool in MRU
    /// order so kernel-source updates never block the worker serving thread.
    pub(crate) retargets: Vec<(Key, RetargetPlan)>,
    /// The forward instances of the shapes the generation prepared, which capture their
    /// runners' buckets in place of the thread's own for this work.
    pub(crate) instances: Instances,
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

/// High-priority control and asynchronous cold-bucket capture requests handled between background
/// warmup/update buckets.
enum PriorityJob {
    /// Asynchronously plan (if needed), capture, and pre-instantiate one cold bucket off the
    /// serving worker thread so live serving never blocks on `cuStreamBeginCapture` or
    /// `cuGraphInstantiateWithFlags`.
    CaptureCold(ColdCapture),
    /// Promote or install renewed capture/planning pairs for `generation`, drop every superseded
    /// pair and replaced model off the serving worker thread, and settle `completion` once every
    /// old handle is released.
    FinishCommit {
        generation: u64,
        renews: Vec<RenewAction>,
        retired: Vec<Retired>,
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

/// One cold bucket's asynchronous capture as the worker admitted it
/// ([`Readiness::try_start_cold_capture`]): the bucket by runner, the generation it is captured
/// under with the epoch of its admission, and the generation that serves beside it (`None` at
/// warm-up).
struct ColdCapture {
    generation: u64,
    epoch: u64,
    kernels: Arc<Generation>,
    serving: Option<Arc<Generation>>,
    key: Key,
}

/// A worker's capture thread.
pub(crate) struct Capturer {
    work: Option<Sender<Work>>,
    priority: Option<Sender<PriorityJob>>,
    readiness: Arc<Readiness>,
    thread: Option<JoinHandle<()>>,
}

impl Capturer {
    /// Starts the capture thread of `device` (`None` for a worker of no device) for `(group, rank)`
    /// over `instances`, each runner's capture instance and planning instance in the worker's order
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
        (group, rank): (storage::runtime::GroupId, usize),
        instances: Instances,
        first_generation: u64,
        queue: Arc<Queue>,
        readiness: Arc<Readiness>,
        planned: (FirstUses, BTreeSet<Key>),
    ) -> Result<Self> {
        for &runner in instances.keys() {
            readiness.register_instance(runner, first_generation);
        }
        let (work_tx, work_rx) = crossbeam_channel::unbounded::<Work>();
        let (priority_tx, priority_rx) = crossbeam_channel::unbounded::<PriorityJob>();
        let readiness_thread = Arc::clone(&readiness);
        let name = match device {
            Some(device) => format!("capture-g{}-r{rank}-d{}", group.0, device.0),
            None => format!("capture-g{}-r{rank}-host", group.0),
        };

        let slot_ctx = crate::process::control::host::EpochContext::current();
        // A capture thread is permanently background work beside its serving worker: it never
        // launches online steps itself and must keep yielding to live serving steps (both during
        // co-resident epoch warm-up and during post-promotion generation updates), rather than
        // sharing the epoch's `StepSlack` which stops yielding once the epoch promotes.
        let admission =
            platform::Admission::Slack(platform::step_slack::StepSlack::with_duty_fraction(
                proto::config::DEFAULT_SANITIZER_GPU_BUDGET_FRACTION,
            ));
        let thread = platform::background::spawn(
            std::thread::Builder::new().name(name),
            admission,
            move |background| {
                builder::child::lower_thread_priority();
                let _ctx = slot_ctx.enter();
                let _shutdown_on_exit = ShutdownOnExit(Arc::clone(&readiness_thread));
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
                // load and every generation the thread captures, and the independent shape tiers
                // planned on the device: the plans native modules build for a bucket's shapes on
                // its first launch are built by its planning walk.
                let (used, startup_planned) = planned;
                let mut thread = CaptureThread {
                    device,
                    instances,
                    trial_instances: BTreeMap::new(),
                    queue: &queue,
                    priority_rx,
                    work_rx,
                    deferred_work: VecDeque::new(),
                    readiness: &readiness_thread,
                    used,
                    planned: PlannedTiers::from_startup(startup_planned),
                    pending_drains: Vec::new(),
                };

                loop {
                    thread.drain_priority(background, None);
                    thread.flush_drains();

                    if let Some(work) = thread.deferred_work.pop_front() {
                        let generation = work.kernels.number();
                        if !work.cancelled.load(Ordering::Acquire)
                            && readiness_thread.start_bg_work_for(generation)
                        {
                            thread.capture(background, work);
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
                            thread.deferred_work.push_front(work);
                            let Ok(pjob) = thread.priority_rx.recv() else {
                                break;
                            };
                            thread.handle_priority(background, pjob, None);
                        } else {
                            drop(work);
                        }
                        continue;
                    }

                    crossbeam_channel::select! {
                        recv(thread.priority_rx) -> msg => {
                            let Ok(pjob) = msg else { break; };
                            thread.handle_priority(background, pjob, None);
                        }
                        recv(thread.work_rx) -> msg => {
                            let Ok(work) = msg else { break; };
                            thread.deferred_work.push_back(work);
                        }
                    }
                }
            },
        )
        .map_err(|error| Error::transport_source("starting a capture thread", error))?;

        Ok(Self {
            work: Some(work_tx),
            priority: Some(priority_tx),
            readiness,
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
    }

    /// Hands off post-commit capture-instance promotion/renewal and superseded resource drops to
    /// the capture thread so the serving worker thread resumes batches immediately while
    /// `completion` still waits until every superseded handle is dropped before boundary
    /// reclamation.
    pub(crate) fn finish_commit(
        &self,
        generation: u64,
        renews: Vec<RenewAction>,
        retired: Vec<Retired>,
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
                drop(retired);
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
            retired,
            prior_error,
            completion,
        };
        if let Err(error) = self.send_priority(job) {
            // `CommitCompletion::drop` already completed the submission with a state error if
            // sending dropped the job.
            tracing::warn!(generation, %error, "failed to enqueue asynchronous commit tail");
        }
    }

    /// Non-blockingly schedules asynchronous planning, capture, and off-thread instantiation for
    /// cold bucket `(generation, key)` on the capture thread. Deduplicates repeated hits in O(1):
    /// returns `Ok(true)` when a new background capture was enqueued, or `Ok(false)` when already
    /// in flight, stashed, failed for `generation`, cancelled, or retired.
    pub(crate) fn enqueue_cold_capture(
        &self,
        generation: u64,
        kernels: Arc<Generation>,
        serving: Option<Arc<Generation>>,
        key: Key,
    ) -> Result<bool> {
        let (admitted, notify) = self.readiness.try_start_cold_capture(generation, &key);
        let Some(epoch) = admitted else {
            return Ok(false);
        };
        // Notify multi-rank coordination BEFORE queueing `CaptureCold` on the capture thread so
        // any peer's unsolicited `ColdAdmitted` frame always precedes its `ColdReady` reply on the
        // FIFO peer link and deduplicates cleanly inside `LazyCaptureCoordinator::in_flight`.
        if let Some(notify) = notify {
            notify(generation, key.clone());
        }
        if let Err(error) = self.send_priority(PriorityJob::CaptureCold(ColdCapture {
            generation,
            epoch,
            kernels,
            serving,
            key: key.clone(),
        })) {
            self.readiness
                .fail_cold_capture(generation, &key, error.to_string());
            return Err(error);
        }
        Ok(true)
    }

    /// Cancels, retires, and waits until all active/queued `Work` and stashed graphs of
    /// `generation` have dropped on the capture thread, guaranteeing zero region leases of
    /// `generation` remain before releasing rolled-back regions.
    pub(crate) fn cancel_and_drain(&self, generation: u64) -> Result<()> {
        self.readiness.cancel_and_drain(generation);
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

/// What the capture thread owns and works over between its jobs: the device it captures on
/// (`None` for a worker of no device), each runner's capture and planning instances, serving and
/// of trial generations by `(generation, runner)`, the worker queue it hands what it makes to, its
/// two channels with the background work it took off them and deferred, the readiness it settles,
/// the native kernels whose first use was planned on the device and the shape tiers planned there,
/// and the drain requests that wait until their generation holds no lease.
///
/// Its functions run on the capture thread alone, between the jobs it takes, and each one that
/// can block on the driver borrows the thread's capability.
struct CaptureThread<'a> {
    device: Option<DeviceId>,
    instances: Instances,
    trial_instances: BTreeMap<(u64, usize), Pair>,
    queue: &'a Queue,
    priority_rx: Receiver<PriorityJob>,
    work_rx: Receiver<Work>,
    deferred_work: VecDeque<Work>,
    readiness: &'a Readiness,
    used: FirstUses,
    planned: PlannedTiers,
    pending_drains: Vec<(u64, std::sync::mpsc::SyncSender<()>)>,
}

impl CaptureThread<'_> {
    /// Services every pending high-priority command currently queued on `priority_rx`.
    fn drain_priority(&mut self, background: &Background, mut current_work: Option<&mut Work>) {
        while let Ok(pjob) = self.priority_rx.try_recv() {
            self.handle_priority(background, pjob, current_work.as_deref_mut());
        }
    }

    /// Handles one priority request on the capture thread. `DrainGeneration` requests whose target
    /// generation still holds a lease (such as `active_work`) remain in `pending_drains` until
    /// `CaptureCoordinator::flush_drains` confirms zero leases remain.
    fn handle_priority(
        &mut self,
        background: &Background,
        job: PriorityJob,
        mut current_work: Option<&mut Work>,
    ) {
        match job {
            PriorityJob::FinishCommit {
                generation,
                renews,
                retired,
                prior_error,
                completion,
            } => {
                let mut result = match prior_error {
                    Some(error) => Err(error),
                    None => Ok(()),
                };
                while let Ok(work) = self.work_rx.try_recv() {
                    self.deferred_work.push_back(work);
                }
                for action in renews {
                    let runner = action.runner();
                    let is_promote = matches!(action, RenewAction::Promote { .. });
                    let next_pair = match action {
                        RenewAction::Promote {
                            runner,
                            serving,
                            profiles,
                        } => {
                            let pair = self
                                .trial_instances
                                .remove(&(generation, runner))
                                .or_else(|| {
                                    current_work
                                        .as_deref_mut()
                                        .filter(|w| w.kernels.number() == generation)
                                        .and_then(|w| w.instances.remove(&runner))
                                })
                                .or_else(|| {
                                    self.deferred_work
                                        .iter_mut()
                                        .find(|w| w.kernels.number() == generation)
                                        .and_then(|w| w.instances.remove(&runner))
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
                    self.trial_instances
                        .retain(|&(g, r), _| !(r == runner && g <= generation));
                    self.readiness
                        .clear_trial_instances_up_to(runner, generation);
                    match next_pair {
                        Ok(pair) => {
                            if is_promote {
                                self.planned.promote_trial(generation, runner);
                            } else {
                                self.planned.reset_runner(generation, runner);
                            }
                            let previous = self.instances.insert(runner, pair);
                            drop(previous);
                        }
                        Err(error) => {
                            if result.is_ok() {
                                result = Err(error);
                            }
                        }
                    }
                    self.readiness.run_renew_for(runner, generation);
                }
                drop(retired);
                crate::heap::release_from_capture();
                completion.complete(result);
            }
            PriorityJob::DrainGeneration { generation, done } => {
                self.trial_instances.retain(|&(g, _), _| g != generation);
                self.planned.clear_trial(generation);
                self.pending_drains.push((generation, done));
                self.flush_drains();
            }
            PriorityJob::CaptureCold(cold) => {
                let (generation, epoch) = (cold.generation, cold.epoch);
                if self
                    .readiness
                    .is_cold_cancelled(generation, epoch, &cold.key)
                    || !self.readiness.begin_active_cold(generation)
                {
                    self.readiness
                        .finish_cold_cancelled(generation, epoch, &cold.key);
                    return;
                }
                let _active_cold = ActiveColdGuard(self.readiness);
                {
                    // Move `cold` (its generation and serving generation) into this inner scope so
                    // every generation/graph handle drops BEFORE `_active_cold` clears
                    // `CaptureCoordinator::active_cold`.
                    let cold = cold;
                    let key = &cold.key;
                    // Drain pending `Work` items before resolving trial instances so a `CaptureCold` for
                    // a `foreground == 0` `Change::Model` / `Change::Shapes` trial never misses its
                    // queued trial capture pair and never falls back to a superseded serving instance.
                    while let Ok(work) = self.work_rx.try_recv() {
                        self.deferred_work.push_back(work);
                    }
                    let (own_instances, work_force_replan) = current_work
                        .as_deref()
                        .filter(|w| w.kernels.number() == generation)
                        .and_then(|w| w.instances.get(&key.0).map(|pair| (pair, w.force_replan)))
                        .or_else(|| {
                            self.deferred_work
                                .iter()
                                .find(|w| w.kernels.number() == generation)
                                .and_then(|w| {
                                    w.instances.get(&key.0).map(|pair| (pair, w.force_replan))
                                })
                        })
                        .or_else(|| {
                            self.trial_instances
                                .get(&(generation, key.0))
                                .map(|pair| (pair, false))
                        })
                        .map_or((None, false), |(pair, force)| (Some(pair), force));
                    let is_trial_replan = own_instances.is_some()
                        && (self.planned.has_trial(generation, key.0) || work_force_replan);
                    let pair = match own_instances {
                        Some(pair) => Ok(pair),
                        None if self.readiness.has_trial_instance(generation, key.0) => {
                            Err(Error::Invariant(format!(
                                "background cold capture for trial generation {generation} runner {} \
                                 found no trial capture instance",
                                key.0
                            )))
                        }
                        None => self.instances.get(&key.0).ok_or_else(|| {
                            Error::Invariant(format!(
                                "background cold capture for generation {generation} names runner {}, \
                                 and the worker holds {}",
                                key.0,
                                self.instances.len()
                            ))
                        }),
                    };
                    let outcome = match pair {
                        Ok((capture, planning)) => capture_cold_bucket(
                            background,
                            self.device,
                            (&**capture, &**planning),
                            &cold,
                            is_trial_replan,
                            (&mut self.used, &mut self.planned),
                            self.readiness,
                        ),
                        Err(error) => Err(error),
                    };
                    match outcome {
                        Ok(ColdCaptureOutcome::Captured(graph)) => {
                            let install_key = key.clone();
                            self.readiness.finish_cold_capture(
                                generation,
                                epoch,
                                key,
                                Ok(*graph),
                                || {
                                    let job = Job::InstallCold {
                                        generation,
                                        key: install_key,
                                        action: ColdInstallAction::DirectInstall,
                                    };
                                    self.queue.submit(job).is_ok()
                                },
                            );
                        }
                        Ok(ColdCaptureOutcome::Cancelled) => {
                            self.readiness.finish_cold_cancelled(generation, epoch, key);
                        }
                        Ok(ColdCaptureOutcome::TransientRetry) => {
                            self.readiness.finish_cold_retryable(generation, epoch, key);
                        }
                        Err(error) => {
                            tracing::warn!(
                                device = ?self.device,
                                runner = key.0,
                                bucket = %key.1,
                                generation,
                                %error,
                                "background cold bucket capture failed deterministically; bucket will \
                                 continue running eagerly"
                            );
                            self.readiness.finish_cold_capture(
                                generation,
                                epoch,
                                key,
                                Err(error),
                                || true,
                            );
                        }
                    }
                    crate::heap::release_from_capture();
                }
            }
        }
    }

    /// Drops any cancelled queued `Work` items from `work_rx` and `deferred_work` (releasing their
    /// `Work::instances` CUDA leases) as well as any cancelled `trial_instances`, then asks
    /// [`CaptureCoordinator::flush_drains`] which pending drains have reached zero leases and wakes
    /// their waiters.
    fn flush_drains(&mut self) {
        if self.pending_drains.is_empty() {
            return;
        }
        self.trial_instances
            .retain(|&(generation, _), _| !self.readiness.is_bg_cancelled(generation));
        self.planned.retain_uncancelled(self.readiness);
        while let Ok(work) = self.work_rx.try_recv() {
            let generation = work.kernels.number();
            if !work.cancelled.load(Ordering::Acquire)
                && !self.readiness.is_bg_cancelled(generation)
            {
                self.deferred_work.push_back(work);
            }
        }
        self.deferred_work.retain(|work| {
            !work.cancelled.load(Ordering::Acquire)
                && !self.readiness.is_bg_cancelled(work.kernels.number())
        });

        let drained = self.readiness.flush_drains();
        let waiters = std::mem::take(&mut self.pending_drains);
        for (generation, done) in waiters {
            if drained.contains(&generation) || self.readiness.is_drained(generation) {
                let _ = done.send(());
            } else {
                self.pending_drains.push((generation, done));
            }
        }
    }

    /// Walks `preplans` on the isolated planning stream before `work.retargets`, `work.buckets`,
    /// `Readiness::wait`, or `Thread::switch` can settle, ensuring every independent `(mode, stride,
    /// tokens, logits, is_greedy, scored_tokens)` tier of every runner is planned before any live
    /// collective eager forward can run under `work.kernels`. Returns `Some(planned_count)` when
    /// pre-planning completed cleanly and `None` when cancelled or failed (after recording the failure
    /// on `readiness`).
    fn run_preplans(
        &mut self,
        background: &Background,
        work: &mut Work,
        preplans: Vec<Key>,
    ) -> Option<usize> {
        let generation = work.kernels.number();
        let began = Instant::now();

        // Phase 1: Inspect every tier before mutating `used`. If ANY tier of a runner introduces a
        // newly loaded native `.so` `Image`, that `.so`'s tactic cache starts empty for ALL tiers of
        // that runner, so we must plan every tier of that runner (not just the first bucket that
        // encountered the `Image`).
        let mut runner_new_native: BTreeSet<usize> = BTreeSet::new();
        let mut scanned = Vec::with_capacity(preplans.len());
        for (runner, bucket) in preplans {
            self.drain_priority(background, Some(work));
            if work.cancelled.load(Ordering::Acquire) || self.readiness.is_bg_cancelled(generation)
            {
                return None;
            }
            let inspected = match work
                .instances
                .get(&runner)
                .or_else(|| self.instances.get(&runner))
            {
                Some((capture, _)) => {
                    let graphs = capture.graphs();
                    let serving = work.serving.as_deref();
                    graphs
                        .refresh_profile_if_stale(&**capture, &bucket, serving, &work.kernels)
                        .and_then(|()| {
                            graphs.first_uses(&bucket, serving, &work.kernels, &self.used)
                        })
                }
                None => Err(Error::Invariant(format!(
                    "generation {generation} pre-plan names runner {runner}, and the worker holds {}",
                    self.instances.len()
                ))),
            };
            match inspected {
                Ok(first) => {
                    if !first.is_empty() {
                        runner_new_native.insert(runner);
                    }
                    scanned.push((runner, bucket, first));
                }
                Err(error) => {
                    tracing::warn!(
                        device = ?self.device,
                        runner,
                        %bucket,
                        generation,
                        %error,
                        "a pre-plan tier inspection failed; the generation is not ready"
                    );
                    self.readiness.fail_preplans(generation, error.to_string());
                    return None;
                }
            }
        }

        // Phase 2: Execute `Graphs::plan` on the isolated planning stream for every tier needing
        // planning. New native `Image` pointers are only committed into `used` once ALL tiers finish
        // cleanly so a mid-pass failure or cancellation never poisons a later retry with the same `.so`.
        let mut pending_used: Vec<Arc<ops::Image>> = Vec::new();
        let mut new_native_done: BTreeMap<usize, TierSet> = BTreeMap::new();
        let mut planned_count = 0_usize;
        let mut total_runs = 0_u64;

        for (runner, bucket, first) in &scanned {
            self.drain_priority(background, Some(work));
            if work.cancelled.load(Ordering::Acquire) || self.readiness.is_bg_cancelled(generation)
            {
                return None;
            }

            let is_trial = work.instances.contains_key(runner) && work.force_replan;
            let new_native = runner_new_native.contains(runner);
            let needs_plan = if is_trial {
                !self.planned.covers_trial(generation, *runner, bucket)
            } else if new_native {
                !new_native_done
                    .get(runner)
                    .is_some_and(|set| set.covers(bucket))
            } else {
                !first.is_empty() || !self.planned.covers_default(*runner, bucket)
            };
            if !needs_plan {
                continue;
            }

            let outcome = match work
                .instances
                .get(runner)
                .or_else(|| self.instances.get(runner))
            {
                Some((_, planning)) => {
                    planning
                        .graphs()
                        .plan(background, &**planning, bucket, &work.kernels)
                }
                None => Err(Error::Invariant(format!(
                    "generation {generation} pre-plan names runner {runner}, and the worker holds {}",
                    self.instances.len()
                ))),
            };
            match outcome {
                Ok(cost) => {
                    planned_count += 1;
                    total_runs += cost.planned.runs;
                    if is_trial {
                        self.planned.record_trial(generation, *runner, bucket);
                    } else {
                        self.planned.record_default(*runner, bucket);
                    }
                    if new_native {
                        new_native_done.entry(*runner).or_default().record(bucket);
                    }
                    pending_used.extend(first.iter().cloned());
                }
                Err(error) => {
                    tracing::warn!(
                        device = ?self.device,
                        runner = *runner,
                        %bucket,
                        generation,
                        %error,
                        "a pre-plan tier walk failed; the generation is not ready"
                    );
                    self.readiness.fail_preplans(generation, error.to_string());
                    return None;
                }
            }
        }

        for kernel in &pending_used {
            self.used
                .insert(Arc::as_ptr(kernel) as usize, Arc::downgrade(kernel));
        }
        tracing::info!(
            device = ?self.device,
            generation,
            tiers = scanned.len(),
            planned = planned_count,
            runs = total_runs,
            elapsed_ms = began.elapsed().as_secs_f64() * 1e3,
            "generation pre-plan tiers completed"
        );
        self.readiness.finish_preplans(generation);
        Some(planned_count)
    }

    /// Examines, plans and captures each bucket of `work` in order, and hands each result to
    /// the worker. The first failure is passed too, and ends the work: no later bucket of the
    /// generation is examined.
    fn capture(&mut self, background: &Background, mut work: Work) {
        let generation = work.kernels.number();

        if work.force_replan {
            for &runner in work.instances.keys() {
                self.planned.begin_trial(generation, runner);
            }
        }

        // Pre-plan every independent `(mode, stride, tokens, logits, is_greedy, scored_tokens)` tier
        // before any retarget, capture, readiness settlement, or switch can complete for `generation`.
        if !work.preplans.is_empty() {
            let preplans = std::mem::take(&mut work.preplans);
            if self.run_preplans(background, &mut work, preplans).is_none() {
                return;
            }
        }

        // Process pre-planned kernel-source graph retargets first (hottest MRU buckets first).
        // Service incoming priority requests (on-demand capture, Renew, DrainGeneration) between
        // graphs so live serving never stalls behind background retargeting.
        if !work.retargets.is_empty() {
            let retargets = std::mem::take(&mut work.retargets);
            let total = retargets.len();
            let began = Instant::now();
            let mut failed = false;
            let mut total_nodes = 0_usize;

            for (key, plan) in retargets {
                self.drain_priority(background, Some(&mut work));
                if work.cancelled.load(Ordering::Acquire)
                    || self.readiness.is_bg_cancelled(generation)
                {
                    break;
                }
                let templated = plan.build_template(background);
                let built = match templated {
                    Ok((mut graph, nodes, Some(inst_device))) => {
                        self.drain_priority(background, Some(&mut work));
                        if work.cancelled.load(Ordering::Acquire)
                            || self.readiness.is_bg_cancelled(generation)
                        {
                            break;
                        }
                        let bytes = graph.costs().bytes;
                        graph
                            .instantiate(background, inst_device, bytes)
                            .map(|()| (graph, nodes))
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
                if deliver_captured(self.readiness, self.queue, generation, key, result) {
                    failed = true;
                    break;
                }
            }

            tracing::info!(
                device = ?self.device,
                generation,
                retargeted = total,
                nodes = total_nodes,
                elapsed_ms = began.elapsed().as_millis() as u64,
                "background graph retargeting finished"
            );
            if failed
                || work.cancelled.load(Ordering::Acquire)
                || self.readiness.is_bg_cancelled(generation)
            {
                return;
            }
        }

        for index in 0..work.buckets.len() {
            self.drain_priority(background, Some(&mut work));
            if work.cancelled.load(Ordering::Acquire) || self.readiness.is_bg_cancelled(generation)
            {
                break;
            }

            let key = work.buckets[index].0.clone();
            if self.readiness.is_completed(generation, &key)
                || self.readiness.is_ready(generation, &key)
            {
                continue;
            }

            let ((runner, bucket), held, examined) = &work.buckets[index];
            let outcome = match work
                .instances
                .get(runner)
                .or_else(|| self.instances.get(runner))
            {
                Some((capture, planning)) => capture_bucket(
                    background,
                    self.device,
                    (&**capture, &**planning),
                    (*runner, bucket),
                    (held.as_ref(), *examined),
                    (&work, &mut self.used, &mut self.planned),
                ),
                None => Err(Error::Invariant(format!(
                    "generation {generation} names runner {runner}, and the worker holds {}",
                    self.instances.len()
                ))),
            };
            let result = match outcome {
                Ok(CaptureOutcome::Captured(graph)) => Ok(Some(*graph)),
                Ok(CaptureOutcome::Kept) => Ok(None),
                Ok(CaptureOutcome::Cancelled) => break,
                Err(error) => Err(error),
            };
            if deliver_captured(self.readiness, self.queue, generation, key, result) {
                break;
            }
        }

        // Retain model/shape instances for an uncancelled trial generation so an asynchronous
        // `CaptureCold` hitting an uncaptured cold bucket during the trial captures over the trial
        // model's own instances. Released on `Renew` (commit) or `DrainGeneration` (rollback).
        if work.serving.is_some()
            && !work.instances.is_empty()
            && !work.cancelled.load(Ordering::Acquire)
            && !self.readiness.is_bg_cancelled(generation)
        {
            for (runner, pair) in std::mem::take(&mut work.instances) {
                self.trial_instances.insert((generation, runner), pair);
            }
        }
    }
}

/// Clears [`CaptureCoordinator::active_cold`] when a `PriorityJob::CaptureCold` finishes or
/// unwinds, guaranteeing lease drains wait until every capture-thread handle of that generation
/// has dropped.
struct ActiveColdGuard<'a>(&'a Readiness);

impl Drop for ActiveColdGuard<'_> {
    fn drop(&mut self) {
        self.0.finish_active_cold();
    }
}

/// Outcome of one asynchronous cold-bucket capture on the capture thread.
enum ColdCaptureOutcome {
    Captured(Box<Graph>),
    Cancelled,
    /// Transient host/device memory pressure persisted after one reclaim + retry pass; caller
    /// clears `InFlight` without writing a permanent failure tombstone so subsequent hits retry.
    TransientRetry,
}

/// Reclaims capture-arena host blocks, deferred CUDA releases, and unused CUDA graph pool pages
/// before retrying a cold capture that hit transient memory pressure.
fn reclaim_for_cold_retry(background: &Background, device: Option<DeviceId>) {
    crate::heap::release_from_capture();
    let _ = platform::reclaim::flush(background);
    if let Some(device) = device {
        let _ = device.trim_graph_memory(background);
    }
}

/// Plans (if not yet planned), captures, and pre-instantiates one cold bucket off the serving
/// worker thread so its first replay never blocks on `cuStreamBeginCapture` or
/// `cuGraphInstantiateWithFlags`.
fn capture_cold_bucket(
    background: &Background,
    device: Option<DeviceId>,
    (capture, planning): (&dyn Forward, &dyn Forward),
    cold: &ColdCapture,
    is_trial_replan: bool,
    (used, planned): (&mut FirstUses, &mut PlannedTiers),
    readiness: &Readiness,
) -> Result<ColdCaptureOutcome> {
    let ColdCapture {
        epoch,
        kernels,
        serving,
        key: (runner, bucket),
        ..
    } = cold;
    let (epoch, serving) = (*epoch, serving.as_deref());
    let generation = kernels.number();
    let key = (*runner, bucket.clone());
    let is_cancelled = || readiness.is_cold_cancelled(generation, epoch, &key);
    if is_cancelled() {
        return Ok(ColdCaptureOutcome::Cancelled);
    }

    let graphs = capture.graphs();
    let began = Instant::now();
    // Re-profile cold or `evict_unused`-evicted buckets if their cached profile was recorded under
    // a replaced model generation whose kernel keys are no longer in `kernels`.
    graphs.refresh_profile_if_stale(capture, bucket, serving, kernels)?;
    let first = graphs.first_uses(bucket, serving, kernels, used)?;
    let covered = if is_trial_replan {
        planned.covers_trial(generation, *runner, bucket)
    } else {
        planned.covers_default(*runner, bucket)
    };
    if !first.is_empty() || !covered {
        if is_cancelled() {
            return Ok(ColdCaptureOutcome::Cancelled);
        }
        if let Err(error) = planning
            .graphs()
            .plan(background, planning, bucket, kernels)
        {
            if !error.is_transient_memory_pressure() {
                return Err(error);
            }
            tracing::info!(
                device = ?device,
                runner = *runner,
                %bucket,
                generation,
                %error,
                "cold bucket planning hit transient memory pressure; reclaiming and retrying once"
            );
            reclaim_for_cold_retry(background, device);
            if is_cancelled() {
                return Ok(ColdCaptureOutcome::Cancelled);
            }
            if let Err(retry_error) = planning
                .graphs()
                .plan(background, planning, bucket, kernels)
            {
                if retry_error.is_transient_memory_pressure() {
                    tracing::info!(
                        device = ?device,
                        runner = *runner,
                        %bucket,
                        generation,
                        %retry_error,
                        "cold bucket planning still under transient memory pressure after reclaim; \
                         leaving bucket retryable without tombstone"
                    );
                    return Ok(ColdCaptureOutcome::TransientRetry);
                }
                return Err(retry_error);
            }
        }
        for kernel in &first {
            used.insert(Arc::as_ptr(kernel) as usize, Arc::downgrade(kernel));
        }
        if is_trial_replan {
            planned.record_trial(generation, *runner, bucket);
        } else {
            planned.record_default(*runner, bucket);
        }
    }
    let plan_time = began.elapsed();

    if is_cancelled() {
        return Ok(ColdCaptureOutcome::Cancelled);
    }

    registry::take_crossings();
    let mut graph = match graphs.capture(background, capture, bucket, kernels) {
        Ok(graph) => graph,
        Err(error) if error.is_transient_memory_pressure() => {
            let _ = registry::take_crossings();
            tracing::info!(
                device = ?device,
                runner = *runner,
                %bucket,
                generation,
                %error,
                "cold bucket capture hit transient memory pressure; reclaiming and retrying once"
            );
            reclaim_for_cold_retry(background, device);
            if is_cancelled() {
                return Ok(ColdCaptureOutcome::Cancelled);
            }
            registry::take_crossings();
            match graphs.capture(background, capture, bucket, kernels) {
                Ok(graph) => graph,
                Err(retry_error) if retry_error.is_transient_memory_pressure() => {
                    let _ = registry::take_crossings();
                    tracing::info!(
                        device = ?device,
                        runner = *runner,
                        %bucket,
                        generation,
                        %retry_error,
                        "cold bucket capture still under transient memory pressure after reclaim; \
                         leaving bucket retryable without tombstone"
                    );
                    return Ok(ColdCaptureOutcome::TransientRetry);
                }
                Err(retry_error) => return Err(retry_error),
            }
        }
        Err(error) => return Err(error),
    };
    let crossings = registry::take_crossings();

    if is_cancelled() {
        return Ok(ColdCaptureOutcome::Cancelled);
    }

    // Pre-instantiate on the background capture thread (after `graphs.capture` released
    // `CAPTURE_PLAN_GATE`, under `MeasuredWindow -> driver_gate::enter_driver_op`) so the first
    // live replay never triggers synchronous `cuGraphInstantiateWithFlags` on the worker thread.
    let inst_began = Instant::now();
    let instantiated = match device {
        Some(device) => {
            if let Err(error) = graph.instantiate(background, device, None) {
                if !error.is_transient_memory_pressure() {
                    return Err(error);
                }
                tracing::info!(
                    device = ?device,
                    runner = *runner,
                    %bucket,
                    generation,
                    %error,
                    "cold bucket instantiation hit transient memory pressure; reclaiming and \
                     retrying once"
                );
                reclaim_for_cold_retry(background, Some(device));
                if is_cancelled() {
                    return Ok(ColdCaptureOutcome::Cancelled);
                }
                if let Err(retry_error) = graph.instantiate(background, device, None) {
                    if retry_error.is_transient_memory_pressure() {
                        tracing::info!(
                            device = ?device,
                            runner = *runner,
                            %bucket,
                            generation,
                            %retry_error,
                            "cold bucket instantiation still under transient memory pressure after \
                             reclaim; leaving bucket retryable without tombstone"
                        );
                        return Ok(ColdCaptureOutcome::TransientRetry);
                    }
                    return Err(retry_error);
                }
            }
            true
        }
        None => false,
    };
    let instantiate_ms = inst_began.elapsed().as_secs_f64() * 1e3;
    let costs = graph.costs();
    tracing::info!(
        device = ?device,
        runner = *runner,
        %bucket,
        generation,
        plan_ms = plan_time.as_secs_f64() * 1e3,
        first_uses = first.len(),
        capture_ms = costs.capture.as_secs_f64() * 1e3,
        instantiated,
        instantiate_ms,
        segments = costs.segments,
        kernel_nodes = costs.kernel_nodes,
        crossings,
        "a cold bucket was captured and instantiated in the background"
    );
    Ok(ColdCaptureOutcome::Captured(Box::new(graph)))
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
    background: &Background,
    device: Option<DeviceId>,
    (capture, planning): (&dyn Forward, &dyn Forward),
    (runner, bucket): (usize, &Bucket),
    (held, examined): (Option<&Launches>, bool),
    (work, used, planned): (&Work, &mut FirstUses, &mut PlannedTiers),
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
    let is_trial = work.instances.contains_key(&runner) && work.force_replan;
    let covered = if is_trial {
        planned.covers_trial(generation, runner, bucket)
    } else {
        planned.covers_default(runner, bucket)
    };
    if !first.is_empty() || !covered {
        if work.cancelled.load(Ordering::Acquire) {
            return Ok(CaptureOutcome::Cancelled);
        }
        // Native plan calls inside `ops::plan` acquire `driver_gate::enter_plan` for capture
        // exclusion without blocking workspace growth RPCs.
        planning
            .graphs()
            .plan(background, planning, bucket, &work.kernels)?;
        for kernel in &first {
            used.insert(Arc::as_ptr(kernel) as usize, Arc::downgrade(kernel));
        }
        if is_trial {
            planned.record_trial(generation, runner, bucket);
        } else {
            planned.record_default(runner, bucket);
        }
    }
    let plan_time = began.elapsed();

    // The capture runs the forward once, on this thread: the crossings of the module boundary it
    // makes are its forward's (none for a model of the base's built-in packages).
    registry::take_crossings();
    let mut graph = capture
        .graphs()
        .capture(background, capture, bucket, &work.kernels)?;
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
            graph.instantiate(background, device, Some(bytes))?;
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

/// Callback registered by a multi-node [`crate::executor::Route`] on local workers so first-hit
/// cold captures initiate cross-node `ColdReady -> InstallCold` synchronization.
pub(crate) type ColdNotify = Arc<dyn Fn(u64, Key) + Send + Sync>;

/// Concrete resource maps and OS waiter lists accompanying [`CaptureCoordinator`].
/// Every state transition decision is delegated to `coord`.
#[derive(Default)]
struct CoordinatorInner {
    coord: CaptureCoordinator,
    buckets: BucketIds,
    handles: BTreeMap<(u64, WorkerKey), Result<Option<Graph>>>,
    cancel_flags: BTreeMap<u64, Vec<Arc<AtomicBool>>>,
    trial_instance_keys: BTreeSet<(u64, usize)>,
    failed_reasons: BTreeMap<u64, String>,
    waiters: BTreeMap<u64, Vec<Waiter>>,
    /// Generations whose background `Work::preplans` pass has not yet completed. While a
    /// generation is present here, `settle_generation` withholds `Ok(())` readiness settlements
    /// (still delivering `Err` immediately on failure) and `Thread::switch` awaits
    /// `preplan_waiters` even when `order` is empty.
    preplans_pending: BTreeSet<u64>,
    /// Failure reasons recorded specifically when `Work::preplans` fails, so a late
    /// `Thread::switch(generation)` still refuses to switch even after `preplans_pending` was
    /// cleared.
    preplans_failed: BTreeMap<u64, String>,
    /// Waiters explicitly awaiting completion of `Work::preplans` for a generation (used by
    /// `Thread::switch` when switching without a prior `ready()` wait, e.g. `order.is_empty()`).
    preplan_waiters: BTreeMap<u64, Vec<Arc<SubmissionState>>>,
    /// Pre-instantiated cold graphs accompanying `coord.cold_state[Stashed]`. Dropped outside
    /// the coordinator lock on cancel, drain, or shutdown so no `CUgraphExec` leaks into teardown.
    cold_handles: BTreeMap<(u64, WorkerKey), Graph>,
    /// Diagnostic failure messages accompanying `coord.cold_state[Failed]` tombstones.
    cold_failed_reasons: BTreeMap<(u64, WorkerKey), String>,
    /// Multi-rank readiness waiters awaiting a stashed cold graph for `(generation, key)`.
    cold_waiters: BTreeMap<(u64, WorkerKey), Vec<Arc<SubmissionState>>>,
    /// Multi-rank cold-capture trigger registered by `Route` on workers.
    cold_notify: Option<ColdNotify>,
}

impl CoordinatorInner {
    fn key_cold_status(&self, generation: u64, wk: WorkerKey) -> Option<ColdStatus> {
        match self.coord.query_cold_status(generation, wk) {
            ColdQuery::Blocked => Some(Status::Cancelled),
            ColdQuery::Failed => {
                let reason = self
                    .cold_failed_reasons
                    .get(&(generation, wk))
                    .cloned()
                    .unwrap_or_else(|| "cold capture failed".to_owned());
                let fault: Arc<Fault> = Arc::new(Error::Invalid(reason));
                Some(Status::Failed(fault))
            }
            ColdQuery::Ready => {
                if let Some(Err(error)) = self.handles.get(&(generation, wk)) {
                    let fault: Arc<Fault> = Arc::new(Error::Invalid(error.to_string()));
                    Some(Status::Failed(fault))
                } else {
                    Some(Status::Success((BatchOutput::default(), Vec::new())))
                }
            }
            ColdQuery::Pending => None,
        }
    }

    fn intern_key(&mut self, key: &Key) -> WorkerKey {
        (key.0, self.buckets.intern(&key.1))
    }

    fn resolve_keys(&self, keys: &[WorkerKey]) -> Vec<Key> {
        keys.iter()
            .filter_map(|&(runner, bid)| {
                self.buckets.get(bid).map(|bucket| (runner, bucket.clone()))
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
        let preplans_pending = self.preplans_pending.contains(&generation);
        let mut settled = Vec::new();
        let mut waiting = Vec::new();
        for (keys, state) in waiters {
            match self.coord.readiness_settled(generation, keys.as_deref()) {
                Some(Ok(())) if !preplans_pending => settled.push((state, Ok(()))),
                Some(Ok(())) => waiting.push((keys, state)),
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
        let _ = cc_ack(
            &mut lock(&self.inner).coord,
            CaptureInput::RegisterInstance { runner, generation },
        );
    }

    /// Submits background `Work` for `generation`, registering its lock-free interrupt flag and
    /// any trial instance keys eligible for zero-allocation promotion at commit.
    pub(crate) fn submit_work(
        &self,
        generation: u64,
        cancelled: Arc<AtomicBool>,
        trial_runners: &[usize],
    ) -> bool {
        let (admitted, cancelled_preplan_waiters) = {
            let mut inner = lock(&self.inner);
            if !cc_ack(&mut inner.coord, CaptureInput::SubmitWork { generation }) {
                inner.preplans_pending.remove(&generation);
                let waiters = inner
                    .preplan_waiters
                    .remove(&generation)
                    .unwrap_or_default();
                (false, waiters)
            } else {
                inner
                    .cancel_flags
                    .entry(generation)
                    .or_default()
                    .push(cancelled);
                for &runner in trial_runners {
                    inner.trial_instance_keys.insert((generation, runner));
                }
                (true, Vec::new())
            }
        };
        for state in cancelled_preplan_waiters {
            state.finish(Status::Cancelled);
        }
        admitted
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
        let (dropped_handles, dropped_cold, cancelled_waiters, cancelled_cold_waiters) = {
            let mut inner = lock(&self.inner);
            let _ = cc_step(&mut inner.coord, CaptureInput::Shutdown);
            for flags in std::mem::take(&mut inner.cancel_flags).into_values() {
                for flag in flags {
                    flag.store(true, Ordering::Release);
                }
            }
            let dropped_handles = std::mem::take(&mut inner.handles);
            let dropped_cold = std::mem::take(&mut inner.cold_handles);
            inner.cold_failed_reasons.clear();
            inner.cold_notify = None;
            inner.trial_instance_keys.clear();
            inner.preplans_pending.clear();
            inner.preplans_failed.clear();
            let mut cancelled_waiters: Vec<Arc<SubmissionState>> =
                std::mem::take(&mut inner.waiters)
                    .into_values()
                    .flatten()
                    .map(|(_, state)| state)
                    .collect();
            cancelled_waiters.extend(
                std::mem::take(&mut inner.preplan_waiters)
                    .into_values()
                    .flatten(),
            );
            let cancelled_cold_waiters: Vec<Arc<SubmissionState>> =
                std::mem::take(&mut inner.cold_waiters)
                    .into_values()
                    .flatten()
                    .collect();
            (
                dropped_handles,
                dropped_cold,
                cancelled_waiters,
                cancelled_cold_waiters,
            )
        };
        drop(dropped_handles);
        drop(dropped_cold);
        for state in cancelled_waiters {
            state.finish(Status::Cancelled);
        }
        for state in cancelled_cold_waiters {
            state.finish(Status::Cancelled);
        }
    }

    /// Cancels background work, stashed background captures, and currently in-flight/stashed cold
    /// captures strictly older than `next` (on `Prepare(next)`) WITHOUT pausing new cold captures
    /// on the live serving generation.
    pub(crate) fn cancel_background_older_than(&self, next: u64) {
        let (dropped_handles, dropped_cold, cancelled_cold_waiters) = {
            let mut inner = lock(&self.inner);
            let _ = cc_step(
                &mut inner.coord,
                CaptureInput::CancelBackgroundOlderThan { next },
            );
            let _ = cc_step(
                &mut inner.coord,
                CaptureInput::CancelInFlightCold { below: next },
            );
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
            let old_cold_keys: Vec<(u64, WorkerKey)> = inner
                .cold_handles
                .keys()
                .copied()
                .filter(|(g, _)| *g < next)
                .collect();
            let old_cold_waiter_keys: Vec<(u64, WorkerKey)> = inner
                .cold_waiters
                .keys()
                .copied()
                .filter(|(g, _)| *g < next)
                .collect();
            inner.trial_instance_keys.retain(|&(g, _)| g >= next);
            inner.preplans_pending.retain(|&g| g >= next);
            inner.preplans_failed.retain(|&g, _| g >= next);
            let old_preplan_gens: Vec<u64> = inner
                .preplan_waiters
                .keys()
                .copied()
                .filter(|&g| g < next)
                .collect();
            let dropped_handles: Vec<Result<Option<Graph>>> = old_keys
                .into_iter()
                .filter_map(|k| inner.handles.remove(&k))
                .collect();
            let dropped_cold: Vec<Graph> = old_cold_keys
                .into_iter()
                .filter_map(|k| inner.cold_handles.remove(&k))
                .collect();
            let mut cancelled_cold_waiters: Vec<Arc<SubmissionState>> = old_cold_waiter_keys
                .into_iter()
                .filter_map(|k| inner.cold_waiters.remove(&k))
                .flatten()
                .collect();
            for g in old_preplan_gens {
                if let Some(waiters) = inner.preplan_waiters.remove(&g) {
                    cancelled_cold_waiters.extend(waiters);
                }
            }
            (dropped_handles, dropped_cold, cancelled_cold_waiters)
        };
        drop(dropped_handles);
        drop(dropped_cold);
        for state in cancelled_cold_waiters {
            state.finish(Status::Cancelled);
        }
    }

    /// Cancels, retires, and registers a drain waiter for `generation`, dropping stashed handles
    /// outside the coordinator lock.
    pub(crate) fn cancel_and_drain(&self, generation: u64) {
        let (dropped_handles, dropped_cold, cancelled_cold_waiters) = {
            let mut inner = lock(&self.inner);
            let _ = cc_step(
                &mut inner.coord,
                CaptureInput::CancelAndDrain { generation },
            );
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
            let old_cold_keys: Vec<(u64, WorkerKey)> = inner
                .cold_handles
                .keys()
                .copied()
                .filter(|(g, _)| *g == generation)
                .collect();
            let old_cold_waiter_keys: Vec<(u64, WorkerKey)> = inner
                .cold_waiters
                .keys()
                .copied()
                .filter(|(g, _)| *g == generation)
                .collect();
            inner
                .cold_failed_reasons
                .retain(|&(g, _), _| g != generation);
            inner.trial_instance_keys.retain(|&(g, _)| g != generation);
            inner.preplans_pending.remove(&generation);
            inner.preplans_failed.remove(&generation);
            let dropped_handles: Vec<Result<Option<Graph>>> = old_keys
                .into_iter()
                .filter_map(|k| inner.handles.remove(&k))
                .collect();
            let dropped_cold: Vec<Graph> = old_cold_keys
                .into_iter()
                .filter_map(|k| inner.cold_handles.remove(&k))
                .collect();
            let mut cancelled_cold_waiters: Vec<Arc<SubmissionState>> = old_cold_waiter_keys
                .into_iter()
                .filter_map(|k| inner.cold_waiters.remove(&k))
                .flatten()
                .collect();
            if let Some(waiters) = inner.preplan_waiters.remove(&generation) {
                cancelled_cold_waiters.extend(waiters);
            }
            (dropped_handles, dropped_cold, cancelled_cold_waiters)
        };
        drop(dropped_handles);
        drop(dropped_cold);
        for state in cancelled_cold_waiters {
            state.finish(Status::Cancelled);
        }
    }

    /// Enqueues a high-priority `Renew` replacing `runner`'s default instance with `generation`.
    pub(crate) fn enqueue_renew(&self, runner: usize, generation: u64) -> bool {
        cc_ack(
            &mut lock(&self.inner).coord,
            CaptureInput::EnqueueRenew { runner, generation },
        )
    }

    /// Records completion of a high-priority `Renew` on the capture thread.
    pub(crate) fn run_renew_for(&self, runner: usize, generation: u64) {
        let _ = cc_ack(
            &mut lock(&self.inner).coord,
            CaptureInput::RunRenewFor { runner, generation },
        );
    }

    /// Whether any high-priority `Renew` is currently pending.
    pub(crate) fn has_pending_renew(&self) -> bool {
        !lock(&self.inner).coord.renew_pending().is_empty()
    }

    /// Admits queued background `Work` for `generation` onto the capture thread when no `Renew`
    /// is pending and no other `active_work` is running.
    pub(crate) fn start_bg_work_for(&self, generation: u64) -> bool {
        cc_ack(
            &mut lock(&self.inner).coord,
            CaptureInput::StartBgWorkFor { generation },
        )
    }

    /// Clears `active_work` after `Work` and its `Work::instances` leases have been dropped.
    pub(crate) fn finish_active_work(&self) {
        let _ = cc_step(&mut lock(&self.inner).coord, CaptureInput::FinishActiveWork);
    }

    /// Whether background work for `generation` was cancelled.
    pub(crate) fn is_bg_cancelled(&self, generation: u64) -> bool {
        lock(&self.inner).coord.is_bg_cancelled(generation)
    }

    /// Whether `key` has already been captured (background or on demand) for `generation`.
    pub(crate) fn is_completed(&self, generation: u64, key: &Key) -> bool {
        let inner = lock(&self.inner);
        inner
            .buckets
            .lookup(&key.1)
            .is_some_and(|bid| inner.coord.is_completed(generation, (key.0, bid)))
    }

    /// Whether `key` has already been installed and marked ready for `generation`.
    pub(crate) fn is_ready(&self, generation: u64, key: &Key) -> bool {
        let inner = lock(&self.inner);
        inner.buckets.lookup(&key.1).is_some_and(|bid| {
            inner
                .coord
                .readiness_ready()
                .contains_key(&(generation, (key.0, bid)))
        })
    }

    /// Enables staged cold-capture installation so completed cold-bucket captures stay stashed in
    /// `Readiness` for cross-node `StageCold -> Activate` synchronization.
    pub(crate) fn enable_staged_cold_install(&self) {
        let _ = cc_step(
            &mut lock(&self.inner).coord,
            CaptureInput::SetStagedColdInstall { staged: true },
        );
    }

    /// Marks `generation` actively executing a cold capture on the capture thread (blocking
    /// `flush_drains` until [`Self::finish_active_cold`] runs).
    fn begin_active_cold(&self, generation: u64) -> bool {
        cc_ack(
            &mut lock(&self.inner).coord,
            CaptureInput::BeginActiveCold { generation },
        )
    }

    /// Clears `CaptureCoordinator::active_cold` after the capture thread drops its handles.
    fn finish_active_cold(&self) {
        let _ = cc_step(&mut lock(&self.inner).coord, CaptureInput::FinishActiveCold);
    }

    /// Permanently retires cold captures for generations strictly older than committed
    /// `generation`.
    pub(crate) fn commit_generation(&self, generation: u64) {
        let (dropped_cold, cancelled_waiters) = {
            let mut inner = lock(&self.inner);
            let _ = cc_step(&mut inner.coord, CaptureInput::CommitCold { generation });
            let old_cold_keys: Vec<(u64, WorkerKey)> = inner
                .cold_handles
                .keys()
                .copied()
                .filter(|(g, _)| *g < generation)
                .collect();
            let old_waiter_keys: Vec<(u64, WorkerKey)> = inner
                .cold_waiters
                .keys()
                .copied()
                .filter(|(g, _)| *g < generation)
                .collect();
            inner
                .cold_failed_reasons
                .retain(|&(g, _), _| g >= generation);
            let dropped_cold: Vec<Graph> = old_cold_keys
                .into_iter()
                .filter_map(|k| inner.cold_handles.remove(&k))
                .collect();
            let cancelled_waiters: Vec<Arc<SubmissionState>> = old_waiter_keys
                .into_iter()
                .filter_map(|k| inner.cold_waiters.remove(&k))
                .flatten()
                .collect();
            (dropped_cold, cancelled_waiters)
        };
        drop(dropped_cold);
        for state in cancelled_waiters {
            state.finish(Status::Cancelled);
        }
    }

    /// Records that `(generation, key)` was evicted from serving `Graphs` (via LRU or
    /// `evict_unused_matching`) by removing it from [`CaptureCoordinator::readiness_ready`].
    pub(crate) fn mark_evicted(&self, generation: u64, key: &Key) {
        let mut inner = lock(&self.inner);
        let (runner, bucket) = inner.intern_key(key);
        let _ = cc_step(
            &mut inner.coord,
            CaptureInput::EvictReady {
                generation,
                runner,
                bucket,
            },
        );
    }

    /// Records a cold-capture admission/enqueue failure tombstone for `(generation, key)` and
    /// immediately fails all pending `cold_waiters` (and any future `wait_cold_ready` calls) so
    /// multi-rank `ColdReady` never hangs when a rank fails to enqueue.
    pub(crate) fn fail_cold_capture(&self, generation: u64, key: &Key, reason: String) {
        let (dropped, waiters, notify) = {
            let mut inner = lock(&self.inner);
            let wk = inner.intern_key(key);
            // If `enqueue_cold_capture` already admitted `(generation, wk)` into `cold_state`,
            // it already invoked `cold_notify` prior to `send_priority`. Only invoke `cold_notify`
            // here when failure happened before admission (e.g. missing capturer or kernels).
            let CaptureOutput::ColdFailed(was_in_flight) = cc_step(
                &mut inner.coord,
                CaptureInput::FailCold {
                    generation,
                    runner: wk.0,
                    bucket: wk.1,
                },
            ) else {
                unreachable!("FailCold must emit ColdFailed");
            };
            let dropped = inner.cold_handles.remove(&(generation, wk));
            inner
                .cold_failed_reasons
                .entry((generation, wk))
                .or_insert_with(|| reason.clone());
            let waiters = inner
                .cold_waiters
                .remove(&(generation, wk))
                .unwrap_or_default();
            let notify = (!was_in_flight)
                .then(|| inner.cold_notify.clone())
                .flatten();
            (dropped, waiters, notify)
        };
        drop(dropped);
        for state in waiters {
            let fault: Arc<Fault> = Arc::new(Error::Invalid(reason.clone()));
            state.finish(Status::Failed(fault));
        }
        if let Some(notify) = notify {
            notify(generation, key.clone());
        }
    }

    /// Registers or clears the multi-rank [`crate::executor::Route`] callback invoked (outside the
    /// lock) when a new cold capture is admitted on this worker.
    pub(crate) fn set_cold_notifier(&self, notify: Option<ColdNotify>) {
        lock(&self.inner).cold_notify = notify;
    }

    /// Whether `generation` has been confirmed completely drained of capture-thread leases.
    pub(crate) fn is_drained(&self, generation: u64) -> bool {
        lock(&self.inner).coord.is_drained(generation)
    }

    /// Completes any pending drains whose capture-thread leases are zero.
    pub(crate) fn flush_drains(&self) -> Vec<u64> {
        let mut inner = lock(&self.inner);
        let mut drained = Vec::new();
        while let CaptureOutput::Drained(Some(g)) =
            cc_step(&mut inner.coord, CaptureInput::CompleteNextDrain)
        {
            drained.push(g);
        }
        drained
    }

    /// Records one completed background bucket through [`CaptureCoordinator`].
    /// Returns `true` when stashed, `false` when dropped because `generation` was cancelled.
    pub(crate) fn finish_bg_capture(
        &self,
        generation: u64,
        key: &Key,
        result: Result<Option<Graph>>,
    ) -> bool {
        let (stashed, dropped, cold_waiters, cold_error) = {
            let mut inner = lock(&self.inner);
            let wk = inner.intern_key(key);
            let has_graph = matches!(&result, Ok(Some(_)));
            match cc_step(
                &mut inner.coord,
                CaptureInput::FinishBgCapture {
                    generation,
                    runner: wk.0,
                    bucket: wk.1,
                    has_graph,
                },
            ) {
                CaptureOutput::Stashed(StashOutcome::Stashed) => {
                    let cold_error = result.as_ref().err().map(ToString::to_string);
                    let prev = inner.handles.insert((generation, wk), result);
                    // Background `stash` satisfies `query_cold_status` while stashed; `readiness_ready`
                    // stays clear until `Readiness::ready()` confirms installation into `Graphs`.
                    let cold_waiters = inner
                        .cold_waiters
                        .remove(&(generation, wk))
                        .unwrap_or_default();
                    (true, prev, cold_waiters, cold_error)
                }
                CaptureOutput::Stashed(StashOutcome::DroppedCancelled) => {
                    (false, Some(result), Vec::new(), None)
                }
                other => unreachable!("FinishBgCapture emitted unexpected {other:?}"),
            }
        };
        drop(dropped);
        for state in cold_waiters {
            match &cold_error {
                None => state.finish(Status::Success((BatchOutput::default(), Vec::new()))),
                Some(reason) => {
                    let fault: Arc<Fault> = Arc::new(Error::Invalid(reason.clone()));
                    state.finish(Status::Failed(fault));
                }
            }
        }
        stashed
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
            let take_input = CaptureInput::TakeForInstall {
                generation,
                runner: wk.0,
                bucket: wk.1,
            };
            if inner.coord.is_bg_cancelled(generation) {
                let _ = cc_step(&mut inner.coord, take_input);
                Action::Skip(inner.handles.remove(&(generation, wk)))
            } else if matches!(inner.handles.get(&(generation, wk)), Some(Err(_))) {
                let _ = cc_step(&mut inner.coord, take_input);
                let Some(Err(error)) = inner.handles.remove(&(generation, wk)) else {
                    unreachable!("checked Err above")
                };
                inner
                    .failed_reasons
                    .entry(generation)
                    .or_insert_with(|| error.to_string());
                let _ = cc_step(&mut inner.coord, CaptureInput::FailReadiness { generation });
                let settled = inner.settle_generation(generation);
                Action::Failed(error, settled)
            } else {
                match cc_step(&mut inner.coord, take_input) {
                    CaptureOutput::Install(InstallDecision::Install { .. }) => {
                        match inner.handles.remove(&(generation, wk)) {
                            Some(Ok(graph)) => Action::Install(graph),
                            Some(Err(error)) => {
                                inner
                                    .failed_reasons
                                    .entry(generation)
                                    .or_insert_with(|| error.to_string());
                                let _ = cc_step(
                                    &mut inner.coord,
                                    CaptureInput::FailReadiness { generation },
                                );
                                let settled = inner.settle_generation(generation);
                                Action::Failed(error, settled)
                            }
                            None => Action::Skip(None),
                        }
                    }
                    CaptureOutput::Install(
                        InstallDecision::AlreadyConsumed | InstallDecision::DropCancelled,
                    ) => Action::Skip(inner.handles.remove(&(generation, wk))),
                    other => unreachable!("TakeForInstall emitted unexpected {other:?}"),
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

    /// Whether a cold capture admitted under `epoch` for `(generation, key)` has been cancelled,
    /// superseded, retired, or shut down.
    fn is_cold_cancelled(&self, generation: u64, epoch: u64, key: &Key) -> bool {
        let inner = lock(&self.inner);
        match inner.buckets.lookup(&key.1) {
            Some(bid) => inner
                .coord
                .is_cold_job_cancelled(generation, epoch, (key.0, bid)),
            None => true,
        }
    }

    /// Atomically admits `(generation, key)` for asynchronous background cold capture through
    /// [`CaptureCoordinator::try_start_cold`]. Returns `(Some(epoch), optional_route_notifier)`.
    fn try_start_cold_capture(
        &self,
        generation: u64,
        key: &Key,
    ) -> (Option<u64>, Option<ColdNotify>) {
        let mut inner = lock(&self.inner);
        let wk = inner.intern_key(key);
        let CaptureOutput::ColdAdmitted(epoch) = cc_step(
            &mut inner.coord,
            CaptureInput::TryStartCold {
                generation,
                runner: wk.0,
                bucket: wk.1,
            },
        ) else {
            unreachable!("TryStartCold must emit ColdAdmitted");
        };
        let notify = epoch.and_then(|_| inner.cold_notify.clone());
        (epoch, notify)
    }

    /// Marks an in-flight cold capture cancelled through [`CaptureCoordinator`],
    /// cancelling multi-rank cold-readiness waiters outside the coordinator lock only when this
    /// admission `epoch` still owned the `InFlight` entry.
    fn finish_cold_cancelled(&self, generation: u64, epoch: u64, key: &Key) {
        let waiters = {
            let mut inner = lock(&self.inner);
            let wk = inner.intern_key(key);
            match cc_step(
                &mut inner.coord,
                CaptureInput::FinishCold {
                    generation,
                    epoch,
                    runner: wk.0,
                    bucket: wk.1,
                    kind: ColdFinishKind::Cancelled,
                },
            ) {
                CaptureOutput::ColdFinished(ColdFinishDecision::DroppedCancelled {
                    settle_waiters: true,
                }) => inner
                    .cold_waiters
                    .remove(&(generation, wk))
                    .unwrap_or_default(),
                _ => Vec::new(),
            }
        };
        for state in waiters {
            state.finish(Status::Cancelled);
        }
    }

    /// Settles a cold capture that remained under transient memory pressure after reclaim + retry:
    /// clears `InFlight` with NO permanent tombstone (`ColdFinishKind::TransientRetry`) and
    /// cancels waiters with `Status::Cancelled` so sibling ranks discard stashes without
    /// tombstoning and the next batch retries cleanly.
    fn finish_cold_retryable(&self, generation: u64, epoch: u64, key: &Key) {
        let waiters = {
            let mut inner = lock(&self.inner);
            let wk = inner.intern_key(key);
            match cc_step(
                &mut inner.coord,
                CaptureInput::FinishCold {
                    generation,
                    epoch,
                    runner: wk.0,
                    bucket: wk.1,
                    kind: ColdFinishKind::TransientRetry,
                },
            ) {
                CaptureOutput::ColdFinished(
                    ColdFinishDecision::Retryable
                    | ColdFinishDecision::DroppedCancelled {
                        settle_waiters: true,
                    },
                ) => inner
                    .cold_waiters
                    .remove(&(generation, wk))
                    .unwrap_or_default(),
                _ => Vec::new(),
            }
        };
        for state in waiters {
            state.finish(Status::Cancelled);
        }
    }

    /// Records completion (success or deterministic error) of an asynchronous cold capture through
    /// [`CaptureCoordinator::finish_cold`], dropping any superseded graph outside the lock.
    fn finish_cold_capture(
        &self,
        generation: u64,
        epoch: u64,
        key: &Key,
        result: Result<Graph>,
        enqueue_direct: impl FnOnce() -> bool,
    ) {
        enum Action {
            Deliver {
                direct: bool,
                replaced: Option<Graph>,
                waiters: Vec<Arc<SubmissionState>>,
            },
            Cancelled {
                dropped: Option<Graph>,
                waiters: Vec<Arc<SubmissionState>>,
            },
            Failed {
                reason: String,
                waiters: Vec<Arc<SubmissionState>>,
            },
        }

        let action = {
            let mut inner = lock(&self.inner);
            let wk = inner.intern_key(key);
            let kind = if result.is_ok() {
                ColdFinishKind::Captured
            } else {
                ColdFinishKind::PermanentFailure
            };
            let CaptureOutput::ColdFinished(decision) = cc_step(
                &mut inner.coord,
                CaptureInput::FinishCold {
                    generation,
                    epoch,
                    runner: wk.0,
                    bucket: wk.1,
                    kind,
                },
            ) else {
                unreachable!("FinishCold must emit ColdFinished");
            };
            match decision {
                ColdFinishDecision::Stashed { direct } => {
                    let Ok(graph) = result else {
                        unreachable!("Captured implies Ok(graph)")
                    };
                    let replaced = inner.cold_handles.insert((generation, wk), graph);
                    let waiters = inner
                        .cold_waiters
                        .remove(&(generation, wk))
                        .unwrap_or_default();
                    Action::Deliver {
                        direct,
                        replaced,
                        waiters,
                    }
                }
                ColdFinishDecision::Failed => {
                    let reason = match result {
                        Err(error) => error.to_string(),
                        Ok(_) => "cold capture failed".to_owned(),
                    };
                    inner
                        .cold_failed_reasons
                        .insert((generation, wk), reason.clone());
                    let waiters = inner
                        .cold_waiters
                        .remove(&(generation, wk))
                        .unwrap_or_default();
                    Action::Failed { reason, waiters }
                }
                ColdFinishDecision::Retryable => {
                    let waiters = inner
                        .cold_waiters
                        .remove(&(generation, wk))
                        .unwrap_or_default();
                    Action::Cancelled {
                        dropped: result.ok(),
                        waiters,
                    }
                }
                ColdFinishDecision::DroppedCancelled { settle_waiters } => {
                    let waiters = if settle_waiters {
                        inner
                            .cold_waiters
                            .remove(&(generation, wk))
                            .unwrap_or_default()
                    } else {
                        Vec::new()
                    };
                    Action::Cancelled {
                        dropped: result.ok(),
                        waiters,
                    }
                }
            }
        };

        match action {
            Action::Deliver {
                direct,
                replaced,
                waiters,
            } => {
                drop(replaced);
                let direct_ok = !direct || enqueue_direct();
                if !direct_ok {
                    self.shutdown();
                }
                for state in waiters {
                    if direct_ok {
                        state.finish(Status::Success((BatchOutput::default(), Vec::new())));
                    } else {
                        state.finish(Status::Cancelled);
                    }
                }
            }
            Action::Cancelled { dropped, waiters } => {
                drop(dropped);
                for state in waiters {
                    state.finish(Status::Cancelled);
                }
            }
            Action::Failed { reason, waiters } => {
                for state in waiters {
                    let fault: Arc<Fault> = Arc::new(Error::Invalid(reason.clone()));
                    state.finish(Status::Failed(fault));
                }
            }
        }
    }

    /// Pops a pre-instantiated cold graph stashed for `(generation, key)` through
    /// [`CaptureCoordinator::take_cold_for_install`], returning `None` if already installed,
    /// discarded, missing, or rejected.
    pub(crate) fn take_cold_for_install(&self, generation: u64, key: &Key) -> Option<Graph> {
        let (taken, dropped) = {
            let mut inner = lock(&self.inner);
            let wk = inner.intern_key(key);
            let CaptureOutput::ColdInstall(decision) = cc_step(
                &mut inner.coord,
                CaptureInput::TakeColdForInstall {
                    generation,
                    runner: wk.0,
                    bucket: wk.1,
                },
            ) else {
                unreachable!("TakeColdForInstall must emit ColdInstall");
            };
            match decision {
                ColdInstallDecision::Install => {
                    (inner.cold_handles.remove(&(generation, wk)), None)
                }
                ColdInstallDecision::Rejected => {
                    (None, inner.cold_handles.remove(&(generation, wk)))
                }
                ColdInstallDecision::Missing => (None, None),
            }
        };
        drop(dropped);
        taken
    }

    /// Discards any stashed cold graph for `(generation, key)` outside the lock through
    /// [`CaptureCoordinator::discard_cold`]. Only records a permanent failure tombstone when
    /// `permanent == true` (a peer hit a deterministic failure); transient aborts (`permanent ==
    /// false`) leave the bucket retryable on subsequent hits.
    pub(crate) fn discard_cold(&self, generation: u64, key: &Key, permanent: bool) {
        let (dropped, waiters, reason) = {
            let mut inner = lock(&self.inner);
            let wk = inner.intern_key(key);
            let _ = cc_step(
                &mut inner.coord,
                CaptureInput::DiscardCold {
                    generation,
                    runner: wk.0,
                    bucket: wk.1,
                    permanent,
                },
            );
            let dropped = inner.cold_handles.remove(&(generation, wk));
            let reason = if permanent {
                let stored = inner
                    .cold_failed_reasons
                    .entry((generation, wk))
                    .or_insert_with(|| "peer rank cold capture failed".to_owned())
                    .clone();
                Some(stored)
            } else {
                None
            };
            let waiters = inner
                .cold_waiters
                .remove(&(generation, wk))
                .unwrap_or_default();
            (dropped, waiters, reason)
        };
        drop(dropped);
        for state in waiters {
            match &reason {
                Some(reason) => {
                    let fault: Arc<Fault> = Arc::new(Error::Invalid(reason.clone()));
                    state.finish(Status::Failed(fault));
                }
                None => state.finish(Status::Cancelled),
            }
        }
    }

    /// Returns a [`Submission`] settling once `(generation, key)` has been captured, instantiated,
    /// and stashed in `cold_handles` (or already captured/installed via background `Work` or
    /// warm-up and not subsequently evicted), or failing/cancelling if background capture failed,
    /// was paused/retired, or the worker shut down.
    pub(crate) fn wait_cold_ready(&self, generation: u64, key: &Key) -> Submission {
        let (submission, state) = Submission::pending(SubmissionId(generation));
        let immediate = {
            let mut inner = lock(&self.inner);
            let wk = inner.intern_key(key);
            match inner.key_cold_status(generation, wk) {
                Some(status) => Some(status),
                None => {
                    inner
                        .cold_waiters
                        .entry((generation, wk))
                        .or_default()
                        .push(Arc::clone(&state));
                    None
                }
            }
        };
        if let Some(status) = immediate {
            state.finish(status);
        }
        submission
    }

    /// The preparation of generation `generation` began: it examines the buckets of `order`, in
    /// that order, the first `fresh` of which have no graph that serves them, and the first
    /// `foreground` of which form the compact hot set gating `Prepared` and initial switch. When
    /// `has_preplans` is `true`, `Ok(())` readiness settlements and [`Self::wait_preplans_ready`]
    /// are gated on completion of `Work::preplans`.
    pub(crate) fn begin_with_preplans(
        &self,
        generation: u64,
        order: Vec<Key>,
        fresh: usize,
        foreground: usize,
        has_preplans: bool,
    ) {
        let settled = {
            let mut inner = lock(&self.inner);
            let order_ids: Vec<WorkerKey> = order.iter().map(|k| inner.intern_key(k)).collect();
            inner.preplans_failed.remove(&generation);
            if has_preplans {
                inner.preplans_pending.insert(generation);
            } else {
                inner.preplans_pending.remove(&generation);
            }
            let _ = cc_step(
                &mut inner.coord,
                CaptureInput::BeginReadiness {
                    generation,
                    order: order_ids,
                    fresh,
                    foreground,
                },
            );
            inner.failed_reasons.remove(&generation);
            inner.settle_generation(generation)
        };
        finish(settled);
    }

    /// Marks `Work::preplans` completed for `generation`, waking any [`Self::wait_preplans_ready`]
    /// callers and settling any readiness waiters that were waiting only on pre-planning.
    pub(crate) fn finish_preplans(&self, generation: u64) {
        let (settled, preplan_waiters, failed_reason) = {
            let mut inner = lock(&self.inner);
            inner.preplans_pending.remove(&generation);
            let preplan_waiters = inner
                .preplan_waiters
                .remove(&generation)
                .unwrap_or_default();
            let failed_reason = inner
                .preplans_failed
                .get(&generation)
                .or_else(|| inner.failed_reasons.get(&generation))
                .cloned();
            let settled = inner.settle_generation(generation);
            (settled, preplan_waiters, failed_reason)
        };
        finish(settled);
        for state in preplan_waiters {
            match &failed_reason {
                None => state.finish(Status::Success((BatchOutput::default(), Vec::new()))),
                Some(reason) => {
                    let fault: Arc<Fault> = Arc::new(Error::Invalid(reason.clone()));
                    state.finish(Status::Failed(fault));
                }
            }
        }
    }

    /// Records a `Work::preplans` failure for `generation`, failing both `preplan_waiters` (even
    /// for late `Thread::switch` arrivals) and generation readiness `waiters`.
    pub(crate) fn fail_preplans(&self, generation: u64, reason: String) {
        let (settled, preplan_waiters, reason) = {
            let mut inner = lock(&self.inner);
            let stored = inner
                .preplans_failed
                .entry(generation)
                .or_insert_with(|| reason.clone())
                .clone();
            inner.failed_reasons.entry(generation).or_insert(reason);
            inner.preplans_pending.remove(&generation);
            let preplan_waiters = inner
                .preplan_waiters
                .remove(&generation)
                .unwrap_or_default();
            let _ = cc_step(&mut inner.coord, CaptureInput::FailReadiness { generation });
            (inner.settle_generation(generation), preplan_waiters, stored)
        };
        finish(settled);
        for state in preplan_waiters {
            let fault: Arc<Fault> = Arc::new(Error::Invalid(reason.clone()));
            state.finish(Status::Failed(fault));
        }
    }

    /// Ensures `Work::preplans` for `generation` completed cleanly before switching runners:
    /// returns immediately when no pre-planning is pending and none failed, blocks on a
    /// `preplan_waiter` while pre-planning is still running, and surfaces any pre-plan failure or
    /// cancellation even if it occurred before this call.
    pub(crate) fn wait_preplans_ready(&self, generation: u64) -> Result<()> {
        let submission = {
            let mut inner = lock(&self.inner);
            if let Some(reason) = inner.preplans_failed.get(&generation) {
                return Err(Error::Invalid(reason.clone()));
            }
            if !inner.preplans_pending.contains(&generation) {
                return Ok(());
            }
            if inner.coord.is_shut_down()
                || inner.coord.is_retired(generation)
                || inner.coord.is_bg_cancelled(generation)
            {
                return Err(Error::State(
                    "generation pre-planning was cancelled before switch",
                ));
            }
            let (submission, state) = Submission::pending(SubmissionId(generation));
            inner
                .preplan_waiters
                .entry(generation)
                .or_default()
                .push(state);
            submission
        };
        match submission.wait() {
            Status::Success(_) => Ok(()),
            Status::Failed(fault) => Err(Error::Invalid(fault.to_string())),
            Status::Cancelled => Err(Error::State(
                "generation pre-planning was cancelled before switch",
            )),
        }
    }

    /// The worker installed the result of `key` for generation `generation`.
    pub(crate) fn ready(&self, generation: u64, key: Key) {
        let (settled, cold_waiters) = {
            let mut inner = lock(&self.inner);
            let wk = inner.intern_key(&key);
            let _ = cc_step(
                &mut inner.coord,
                CaptureInput::MarkReady {
                    generation,
                    runner: wk.0,
                    bucket: wk.1,
                },
            );
            let cold_waiters = inner
                .cold_waiters
                .remove(&(generation, wk))
                .unwrap_or_default();
            (inner.settle_generation(generation), cold_waiters)
        };
        finish(settled);
        for state in cold_waiters {
            state.finish(Status::Success((BatchOutput::default(), Vec::new())));
        }
    }

    /// Generation `generation` will not be ready, for `reason`: every wait for it fails.
    pub(crate) fn fail(&self, generation: u64, reason: String) {
        let (settled, preplan_waiters, reason) = {
            let mut inner = lock(&self.inner);
            let stored = inner
                .failed_reasons
                .entry(generation)
                .or_insert(reason)
                .clone();
            inner.preplans_pending.remove(&generation);
            let preplan_waiters = inner
                .preplan_waiters
                .remove(&generation)
                .unwrap_or_default();
            let _ = cc_step(&mut inner.coord, CaptureInput::FailReadiness { generation });
            (inner.settle_generation(generation), preplan_waiters, stored)
        };
        finish(settled);
        for state in preplan_waiters {
            let fault: Arc<Fault> = Arc::new(Error::Invalid(reason.clone()));
            state.finish(Status::Failed(fault));
        }
    }

    /// Forgets every readiness entry up to `generation`, once its update ended: a later wait for
    /// one of them waits for a preparation that does not come.
    pub(crate) fn forget(&self, generation: u64) {
        let cancelled_preplan_waiters = {
            let mut inner = lock(&self.inner);
            let mut to_forget: BTreeSet<u64> = BTreeSet::new();
            for i in 0..inner.coord.readiness_order().len() {
                let g = *inner.coord.readiness_order().key_at(i);
                if g <= generation {
                    to_forget.insert(g);
                }
            }
            for i in 0..inner.coord.readiness_failed().len() {
                let g = *inner.coord.readiness_failed().key_at(i);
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
            for &g in &inner.preplans_pending {
                if g <= generation {
                    to_forget.insert(g);
                }
            }
            for &g in inner.preplans_failed.keys() {
                if g <= generation {
                    to_forget.insert(g);
                }
            }
            for &g in inner.preplan_waiters.keys() {
                if g <= generation {
                    to_forget.insert(g);
                }
            }
            let mut cancelled_preplan_waiters = Vec::new();
            for g in to_forget {
                let _ = cc_step(
                    &mut inner.coord,
                    CaptureInput::ForgetReadiness { generation: g },
                );
                inner.failed_reasons.remove(&g);
                inner.waiters.remove(&g);
                inner.preplans_pending.remove(&g);
                inner.preplans_failed.remove(&g);
                if let Some(waiters) = inner.preplan_waiters.remove(&g) {
                    cancelled_preplan_waiters.extend(waiters);
                }
            }
            // Retain `generation`'s cancellation flags and cold-failure tombstones so background
            // cold captures of a newly committed reshaped generation keep running until a
            // subsequent generation prepares.
            inner.cancel_flags.retain(|&g, _| g >= generation);
            inner
                .cold_failed_reasons
                .retain(|&(g, _), _| g >= generation);
            cancelled_preplan_waiters
        };
        for state in cancelled_preplan_waiters {
            state.finish(Status::Cancelled);
        }
    }

    /// The buckets generation `generation` examines, in order, and how many of the first of
    /// them no serving graph serves; `None` before its preparation began.
    pub(crate) fn order(&self, generation: u64) -> Option<(Vec<Key>, usize)> {
        let inner = lock(&self.inner);
        let order = inner.coord.readiness_order().get(&generation)?;
        let fresh = inner
            .coord
            .readiness_fresh()
            .get(&generation)
            .copied()
            .unwrap_or(0);
        Some((inner.resolve_keys(order), fresh))
    }

    /// The buckets generation `generation` examines, in order, and how many leading hot buckets
    /// gate `Prepared` and initial switch (`groups[0]`); `None` before its preparation began.
    pub(crate) fn foreground(&self, generation: u64) -> Option<(Vec<Key>, usize)> {
        let inner = lock(&self.inner);
        let order = inner.coord.readiness_order().get(&generation)?;
        let foreground = inner
            .coord
            .readiness_foreground()
            .get(&generation)
            .copied()
            .unwrap_or(0);
        Some((inner.resolve_keys(order), foreground))
    }

    /// A submission that completes once the worker installed the result of every bucket of
    /// `keys` for generation `generation` (every bucket it examines when `keys` is `None`), fails
    /// once the generation will not be ready, or cancels immediately if the worker has shut down.
    /// A bucket the generation does not examine is ready. A wait for a generation whose
    /// preparation has not begun waits for it to begin.
    pub(crate) fn wait(&self, generation: u64, keys: Option<Vec<Key>>) -> Submission {
        let (submission, state) = Submission::pending(SubmissionId(generation));

        let (cancelled, settled) = {
            let mut inner = lock(&self.inner);
            if inner.coord.is_shut_down() {
                (true, Vec::new())
            } else {
                let key_ids = keys.map(|ks| ks.iter().map(|k| inner.intern_key(k)).collect());
                inner
                    .waiters
                    .entry(generation)
                    .or_default()
                    .push((key_ids, Arc::clone(&state)));
                (false, inner.settle_generation(generation))
            }
        };
        if cancelled {
            state.finish(Status::Cancelled);
        } else {
            finish(settled);
        }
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
    fn multi_slot_capturers_isolate_readiness_and_cancellation() {
        let readiness_a = Arc::new(Readiness::default());
        let readiness_b = Arc::new(Readiness::default());
        let queue_a = Queue::new(Vec::new());
        let queue_b = Queue::new(Vec::new());

        let cap_a = Capturer::spawn(
            None,
            (storage::runtime::GroupId(0), 0),
            Instances::new(),
            1,
            queue_a,
            Arc::clone(&readiness_a),
            (FirstUses::new(), BTreeSet::new()),
        )
        .expect("slot A capturer starts");
        let cap_b = Capturer::spawn(
            None,
            (storage::runtime::GroupId(0), 1),
            Instances::new(),
            1,
            queue_b,
            Arc::clone(&readiness_b),
            (FirstUses::new(), BTreeSet::new()),
        )
        .expect("slot B capturer starts");

        let bucket = Bucket::decode(4, true);
        let key = (0_usize, bucket);
        readiness_a.begin_with_preplans(2, vec![key.clone()], 1, 1, false);
        readiness_b.begin_with_preplans(2, vec![key.clone()], 1, 1, false);

        // Cancellation on slot A never leaks into slot B.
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
        let readiness = Arc::new(Readiness::default());
        readiness.begin_with_preplans(7, vec![(0, Bucket::decode(4, true))], 1, 1, false);

        let capturer = Capturer {
            work: Some(work_tx),
            priority: Some(priority_tx),
            readiness,
            thread: None,
        };
        assert!(matches!(capturer.cancel_and_drain(7), Err(Error::State(_))));
    }

    #[test]
    fn cold_readiness_settles_on_bg_handles_ready_eviction_and_failure_tombstone() {
        let readiness = Arc::new(Readiness::default());
        let b_bg = (0_usize, Bucket::decode(8, true));
        let b_ready = (0_usize, Bucket::decode(4, true));
        let b_fail = (0_usize, Bucket::decode(2, true));

        // 1. Background `Work` finishing into `handles` must wake pending `cold_waiters` and
        //    settle subsequent `wait_cold_ready` calls immediately.
        let pending_bg = readiness.wait_cold_ready(1, &b_bg);
        assert!(pending_bg.status().is_none());
        assert!(readiness.finish_bg_capture(1, &b_bg, Ok(None)));
        assert!(matches!(pending_bg.wait(), Status::Success(_)));
        assert!(matches!(
            readiness.wait_cold_ready(1, &b_bg).wait(),
            Status::Success(_)
        ));

        // 2. Worker `ready()` settles pending `cold_waiters`, and `mark_evicted()` clears the
        //    fast-path so a later re-capture waits for the fresh graph instead of short-circuiting.
        let pending_ready = readiness.wait_cold_ready(1, &b_ready);
        assert!(pending_ready.status().is_none());
        readiness.ready(1, b_ready.clone());
        assert!(matches!(pending_ready.wait(), Status::Success(_)));
        assert!(matches!(
            readiness.wait_cold_ready(1, &b_ready).wait(),
            Status::Success(_)
        ));
        readiness.mark_evicted(1, &b_ready);
        let after_evict = readiness.wait_cold_ready(1, &b_ready);
        assert!(
            after_evict.status().is_none(),
            "evicted bucket must wait for fresh re-capture instead of short-circuiting on stale \
             is_ready"
        );
        readiness.ready(1, b_ready);
        assert!(matches!(after_evict.wait(), Status::Success(_)));

        // 3. `fail_cold_capture()` tombstones both pending and late `wait_cold_ready` callers.
        let pending_fail = readiness.wait_cold_ready(1, &b_fail);
        readiness.fail_cold_capture(1, &b_fail, "missing kernels for generation 1".into());
        assert!(matches!(pending_fail.wait(), Status::Failed(_)));
        let late_fail = readiness.wait_cold_ready(1, &b_fail);
        assert!(matches!(late_fail.wait(), Status::Failed(_)));
    }

    #[test]
    fn capture_cold_refuses_fallback_to_serving_instance_when_trial_instance_missing() {
        let readiness = Arc::new(Readiness::default());
        readiness.enable_staged_cold_install();
        let queue = Queue::new(Vec::new());
        let cap = Capturer::spawn(
            None,
            (storage::runtime::GroupId(0), 0),
            Instances::new(),
            1,
            queue,
            Arc::clone(&readiness),
            (FirstUses::new(), BTreeSet::new()),
        )
        .expect("capturer starts");

        // Mark runner 0 as owning a trial instance for generation 2 without queuing its `Work`,
        // then enqueue `CaptureCold` for generation 2: `CaptureCold` must fail with an invariant
        // error instead of falling back to any generation-1 serving instance.
        lock(&readiness.inner).trial_instance_keys.insert((2, 0));
        let key = (0_usize, Bucket::decode(8, true));
        let waiter = readiness.wait_cold_ready(2, &key);
        let gen2 = Arc::new(crate::modules::kernels::meta_generation(2));
        assert!(
            cap.enqueue_cold_capture(2, gen2, None, key)
                .expect("enqueue succeeded")
        );
        let Status::Failed(fault) = waiter.wait() else {
            panic!("expected invariant failure when trial capture instance is missing");
        };
        assert!(
            fault.to_string().contains("no trial capture instance"),
            "unexpected fault: {fault}"
        );
        drop(cap);
    }

    #[test]
    fn capture_cold_drains_work_rx_and_uses_queued_trial_instance_for_generation() {
        struct TaggedForward {
            tag: &'static str,
            called: Arc<Mutex<Vec<&'static str>>>,
            graphs: crate::runner::graphs::Graphs,
        }
        impl Forward for TaggedForward {
            fn buckets(&self) -> Vec<Bucket> {
                vec![Bucket::decode(8, true)]
            }
            fn forward(&self, _bucket: &Bucket) -> Result<Vec<tensor::Tensor>> {
                Ok(Vec::new())
            }
            fn idle_inputs(&self, _bucket: &Bucket, columns: &mut [u8]) -> Result<()> {
                lock(&self.called).push(self.tag);
                columns.fill(0);
                Ok(())
            }
            fn graphs(&self) -> &crate::runner::graphs::Graphs {
                &self.graphs
            }
            fn packages(&self) -> Arc<dyn ops::Packages> {
                crate::runner::graphs::tests::packages()
            }
        }

        platform::background::run(platform::Admission::Immediate, |background| {
            let called = Arc::new(Mutex::new(Vec::new()));
            let gen1 = Arc::new(crate::modules::kernels::meta_generation(1));
            let gen2 = Arc::new(crate::modules::kernels::meta_generation(2));
            let make_pair = |tag: &'static str, kernels: &Arc<Generation>| -> Pair {
                let cap = TaggedForward {
                    tag,
                    called: Arc::clone(&called),
                    graphs: crate::runner::graphs::Graphs::meta(Arc::clone(kernels), 64),
                };
                cap.graphs.profile_run(&cap).unwrap();
                let plan = TaggedForward {
                    tag,
                    called: Arc::clone(&called),
                    graphs: crate::runner::graphs::Graphs::meta(Arc::clone(kernels), 64),
                };
                (Box::new(cap), Box::new(plan))
            };

            let readiness = Arc::new(Readiness::default());
            readiness.enable_staged_cold_install();
            readiness.register_instance(0, 1);
            lock(&readiness.inner).trial_instance_keys.insert((2, 0));

            let mut instances = Instances::new();
            instances.insert(0, make_pair("serving-gen1", &gen1));
            let mut trial_map = Instances::new();
            trial_map.insert(0, make_pair("trial-gen2", &gen2));

            let (work_tx, work_rx) = crossbeam_channel::unbounded::<Work>();
            let (priority_tx, priority_rx) = crossbeam_channel::unbounded::<PriorityJob>();
            let deferred_work = VecDeque::new();
            let trial_instances = BTreeMap::new();
            let mut current_work: Option<Work> = None;
            let used = FirstUses::new();
            let planned = PlannedTiers::default();
            let pending_drains = Vec::new();
            let queue = Queue::new(Vec::new());

            // Queue `Work(gen 2)` (with `foreground == 0` / empty buckets) in `work_rx`, then invoke
            // `CaptureCold(gen 2)` via `priority_rx` BEFORE `work_rx` has been consumed by the main
            // loop: `CaptureCold` must drain `work_rx` into `deferred_work` and capture with
            // `"trial-gen2"`, never `"serving-gen1"`.
            work_tx
                .send(Work {
                    kernels: Arc::clone(&gen2),
                    serving: Some(Arc::clone(&gen1)),
                    preplans: Vec::new(),
                    buckets: Vec::new(),
                    retargets: Vec::new(),
                    resident: BTreeMap::new(),
                    instances: trial_map,
                    recapture: false,
                    force_replan: false,
                    cancelled: Arc::new(AtomicBool::new(false)),
                })
                .unwrap();
            let key = (0_usize, Bucket::decode(8, true));
            let (epoch, _) = readiness.try_start_cold_capture(2, &key);
            let epoch = epoch.expect("cold capture admitted");
            priority_tx
                .send(PriorityJob::CaptureCold(ColdCapture {
                    generation: 2,
                    epoch,
                    kernels: Arc::clone(&gen2),
                    serving: Some(Arc::clone(&gen1)),
                    key: key.clone(),
                }))
                .unwrap();

            let mut thread = CaptureThread {
                device: None,
                instances,
                trial_instances,
                queue: &queue,
                priority_rx,
                work_rx,
                deferred_work,
                readiness: &readiness,
                used,
                planned,
                pending_drains,
            };
            thread.drain_priority(background, current_work.as_mut());

            assert_eq!(*lock(&called), vec!["trial-gen2"]);
            assert!(matches!(
                readiness.wait_cold_ready(2, &key).wait(),
                Status::Success(_)
            ));
        });
    }

    #[test]
    fn evict_ready_clears_readiness_and_permanent_discard_overrides_ready_status() {
        struct MetaForward {
            graphs: crate::runner::graphs::Graphs,
        }
        impl Forward for MetaForward {
            fn buckets(&self) -> Vec<Bucket> {
                vec![Bucket::decode(4, true), Bucket::decode(8, true)]
            }
            fn forward(&self, _bucket: &Bucket) -> Result<Vec<tensor::Tensor>> {
                Ok(Vec::new())
            }
            fn idle_inputs(&self, _bucket: &Bucket, columns: &mut [u8]) -> Result<()> {
                columns.fill(0);
                Ok(())
            }
            fn graphs(&self) -> &crate::runner::graphs::Graphs {
                &self.graphs
            }
            fn packages(&self) -> Arc<dyn ops::Packages> {
                crate::runner::graphs::tests::packages()
            }
        }

        platform::background::run(platform::Admission::Immediate, |background| {
            let gen1 = Arc::new(crate::modules::kernels::meta_generation(1));
            let fwd = MetaForward {
                graphs: crate::runner::graphs::Graphs::meta(Arc::clone(&gen1), 64),
            };
            fwd.graphs.profile_run(&fwd).unwrap();
            let make_graph =
                |bucket: &Bucket| fwd.graphs.capture(background, &fwd, bucket, &gen1).unwrap();

            let readiness = Readiness::default();
            readiness.enable_staged_cold_install();

            // Part A: `mark_evicted` removes `(1, k8)` directly from `CaptureCoordinator::readiness_ready`,
            // so both `is_ready` and `wait_cold_ready` immediately treat it as uncaptured.
            let b8 = Bucket::decode(8, true);
            let k8 = (0_usize, b8.clone());
            readiness.ready(1, k8.clone());
            assert!(readiness.is_ready(1, &k8));
            readiness.mark_evicted(1, &k8);
            assert!(!readiness.is_ready(1, &k8));
            assert!(readiness.wait_cold_ready(1, &k8).status().is_none());

            let (epoch, _) = readiness.try_start_cold_capture(1, &k8);
            let epoch = epoch.expect("cold recapture admitted");
            readiness.finish_cold_capture(1, epoch, &k8, Ok(make_graph(&b8)), || true);
            assert!(matches!(
                readiness.wait_cold_ready(1, &k8).wait(),
                Status::Success(_)
            ));

            // Prepare(2) cancels in-flight/stashed gen-1 captures WITHOUT pausing live gen-1 admissions.
            readiness.cancel_background_older_than(2);
            let after_prepare = readiness.wait_cold_ready(1, &k8);
            assert!(
                after_prepare.status().is_none(),
                "dropping stashed cold_handles on Prepare(2) must leave evicted bucket pending"
            );

            // Part B: Re-stash during Prepare(2), verify transient discard leaves no tombstone, then
            // verify permanent `discard_cold` tombstones and overrides any ready state.
            let (epoch2, _) = readiness.try_start_cold_capture(1, &k8);
            let epoch2 = epoch2
                .expect("live serving gen 1 cold recapture stays unblocked during Prepare(2)");
            readiness.finish_cold_capture(1, epoch2, &k8, Ok(make_graph(&b8)), || true);
            assert!(matches!(after_prepare.wait(), Status::Success(_)));

            readiness.discard_cold(1, &k8, false);
            assert!(readiness.wait_cold_ready(1, &k8).status().is_none());
            let (epoch3, _) = readiness.try_start_cold_capture(1, &k8);
            let epoch3 = epoch3.expect("non-permanent discard must leave bucket retryable");
            readiness.finish_cold_capture(1, epoch3, &k8, Ok(make_graph(&b8)), || true);

            readiness.discard_cold(1, &k8, true);
            assert!(
                matches!(readiness.wait_cold_ready(1, &k8).wait(), Status::Failed(_)),
                "permanent discard_cold must record a ColdState::Failed tombstone"
            );

            // Part C: `finish_bg_capture` likewise leaves `readiness_ready` cleared until `ready()`
            // installs the graph into serving `Graphs`.
            let readiness_bg = Readiness::default();
            readiness_bg.enable_staged_cold_install();
            let b4 = Bucket::decode(4, true);
            let k4 = (0_usize, b4.clone());
            readiness_bg.ready(1, k4.clone());
            readiness_bg.mark_evicted(1, &k4);
            assert!(!readiness_bg.is_ready(1, &k4));
            assert!(readiness_bg.submit_work(1, Arc::new(AtomicBool::new(false)), &[]));
            assert!(readiness_bg.finish_bg_capture(1, &k4, Ok(Some(make_graph(&b4)))));
            readiness_bg.cancel_background_older_than(2);
            let pending_b4 = readiness_bg.wait_cold_ready(1, &k4);
            assert!(
                pending_b4.status().is_none(),
                "dropping stashed bg handles must keep evicted bucket pending until ready()"
            );
            readiness_bg.ready(1, k4);
            assert!(matches!(pending_b4.wait(), Status::Success(_)));
        });
    }

    #[test]
    fn planned_tiers_covers_sibling_modes_isolates_trials_and_promotes_or_clears_cleanly() {
        use crate::batch::StepMode;
        use crate::runner::buckets::{Buckets, WarmupProfile, load_plan_buckets};

        let mut all = Vec::new();
        for rows in [1, 8, 16, 64] {
            all.push(Bucket::decode(rows, true));
            all.push(Bucket::decode(rows, false));
        }
        for rows in [8, 16, 64] {
            for tokens in [16, 64, 512, 8192] {
                if tokens >= rows {
                    for mode in [
                        StepMode::PREFILL_WRITE,
                        StepMode::PREFILL_OUTPUT,
                        StepMode::PREFILL_GREEDY,
                        StepMode::PREFILL_SCORED,
                    ] {
                        all.push(Bucket::prefill(rows, tokens, mode));
                    }
                }
            }
        }
        let ordered: Vec<Bucket> = Buckets::new(all).capture_order().cloned().collect();
        let startup: BTreeSet<Key> = load_plan_buckets(&ordered, WarmupProfile::Cold)
            .into_iter()
            .map(|b| (0usize, b))
            .collect();
        assert!(startup.len() < ordered.len());

        // Startup `load_plan_buckets` seeding must cover every non-scored sibling bucket
        // (including sampled decode tiers and intermediate prefill modes like
        // `prefill(16, 512, PREFILL_OUTPUT)`) as well as scored buckets whose token tier was
        // walked.
        let mut tiers = PlannedTiers::from_startup(startup.clone());
        let walked_scored_tokens: BTreeSet<_> = startup
            .iter()
            .filter(|(_, b)| b.mode.is_scores())
            .map(|(_, b)| b.token_tier())
            .collect();
        for bucket in &ordered {
            let expected =
                !bucket.mode.is_scores() || walked_scored_tokens.contains(&bucket.token_tier());
            assert_eq!(
                tiers.covers_default(0, bucket),
                expected,
                "unexpected startup PlannedTiers coverage for {bucket}"
            );
        }

        // Trial planning stays strictly isolated from serving default tiers.
        let trial_bucket = Bucket::prefill(8, 1024, StepMode::PREFILL_GREEDY);
        assert!(!tiers.covers_default(0, &trial_bucket));
        tiers.begin_trial(2, 0);
        tiers.record_trial(2, 0, &trial_bucket);
        assert!(tiers.covers_trial(2, 0, &trial_bucket));
        assert!(!tiers.covers_default(0, &trial_bucket));

        // Rollback (`clear_trial`) discards trial tiers without touching serving default tiers.
        tiers.clear_trial(2);
        assert!(!tiers.covers_trial(2, 0, &trial_bucket));
        assert!(tiers.covers_default(0, &Bucket::prefill(16, 512, StepMode::PREFILL_OUTPUT)));

        // Commit (`promote_trial`) atomically replaces serving default tiers with gen 3's trial.
        tiers.begin_trial(3, 0);
        tiers.record_trial(3, 0, &trial_bucket);
        tiers.promote_trial(3, 0);
        assert!(tiers.covers_default(0, &trial_bucket));
        assert!(!tiers.covers_default(0, &Bucket::prefill(16, 512, StepMode::PREFILL_OUTPUT)));

        // `reset_runner` (fresh `RenewAction::Install`) clears default coverage for that runner.
        tiers.reset_runner(4, 0);
        assert!(!tiers.covers_default(0, &trial_bucket));
    }

    #[test]
    fn preplans_gate_readiness_and_switch_until_cold_tier_finishes_even_when_order_is_empty() {
        use std::sync::mpsc;

        use crate::batch::StepMode;

        struct GatedPreplanForward {
            bucket: Bucket,
            graphs: crate::runner::graphs::Graphs,
            entered: mpsc::SyncSender<Bucket>,
            release: Mutex<mpsc::Receiver<Result<()>>>,
        }
        impl Forward for GatedPreplanForward {
            fn buckets(&self) -> Vec<Bucket> {
                vec![self.bucket.clone()]
            }
            fn forward(&self, bucket: &Bucket) -> Result<Vec<tensor::Tensor>> {
                let _ = self.entered.send(bucket.clone());
                lock(&self.release)
                    .recv()
                    .unwrap_or_else(|_| Err(Error::State("gate closed")))?;
                Ok(Vec::new())
            }
            fn idle_inputs(&self, _bucket: &Bucket, columns: &mut [u8]) -> Result<()> {
                columns.fill(0);
                Ok(())
            }
            fn graphs(&self) -> &crate::runner::graphs::Graphs {
                &self.graphs
            }
            fn packages(&self) -> Arc<dyn ops::Packages> {
                crate::runner::graphs::tests::packages()
            }
        }

        let cold_tier = Bucket::prefill(8, 512, StepMode::PREFILL_GREEDY);
        let gen1 = Arc::new(crate::modules::kernels::meta_generation(1));
        let gen2 = Arc::new(crate::modules::kernels::meta_generation(2));
        let (entered_tx, entered_rx) = mpsc::sync_channel(1);
        let (release_tx, release_rx) = mpsc::sync_channel(1);
        let (plan_entered_tx, _plan_entered_rx) = mpsc::sync_channel(1);
        let (_plan_release_tx, plan_release_rx) = mpsc::sync_channel(1);

        let mut instances = Instances::new();
        instances.insert(
            0,
            (
                Box::new(GatedPreplanForward {
                    bucket: cold_tier.clone(),
                    graphs: crate::runner::graphs::Graphs::meta(Arc::clone(&gen1), 64),
                    entered: entered_tx,
                    release: Mutex::new(release_rx),
                }),
                Box::new(GatedPreplanForward {
                    bucket: cold_tier.clone(),
                    graphs: crate::runner::graphs::Graphs::meta(Arc::clone(&gen1), 64),
                    entered: plan_entered_tx,
                    release: Mutex::new(plan_release_rx),
                }),
            ),
        );

        let readiness = Arc::new(Readiness::default());
        let queue = Queue::new(Vec::new());
        let cap = Capturer::spawn(
            None,
            (storage::runtime::GroupId(0), 0),
            instances,
            1,
            queue,
            Arc::clone(&readiness),
            (FirstUses::new(), BTreeSet::new()),
        )
        .expect("capturer starts");

        // `order` is EMPTY (cold-only update), yet `has_preplans = true` MUST keep both
        // `Readiness::wait` and `Readiness::wait_preplans_ready` gated until `Work::preplans`
        // finishes inspecting/planning the cold tier.
        readiness.begin_with_preplans(2, Vec::new(), 0, 0, true);
        let wait_ready = readiness.wait(2, None);
        assert!(wait_ready.status().is_none());

        cap.submit(Work {
            kernels: Arc::clone(&gen2),
            serving: Some(Arc::clone(&gen1)),
            preplans: vec![(0, cold_tier.clone())],
            buckets: Vec::new(),
            retargets: Vec::new(),
            instances: Instances::new(),
            recapture: false,
            force_replan: false,
            resident: BTreeMap::new(),
            cancelled: Arc::new(AtomicBool::new(false)),
        })
        .expect("submit work");

        // Deterministic proof: capture thread has entered `run_preplans` for `cold_tier`.
        assert_eq!(entered_rx.recv().unwrap(), cold_tier);
        assert!(
            wait_ready.status().is_none(),
            "readiness must stay pending while Work::preplans is still executing"
        );

        // A concurrent `Thread::switch` calling `wait_preplans_ready(2)` must block until release.
        let (wait_started_tx, wait_started_rx) = mpsc::sync_channel(1);
        let (wait_done_tx, wait_done_rx) = mpsc::sync_channel(1);
        let readiness_switch = Arc::clone(&readiness);
        let switch_thread = std::thread::spawn(move || {
            wait_started_tx.send(()).unwrap();
            let res = readiness_switch.wait_preplans_ready(2);
            let _ = wait_done_tx.send(res);
        });
        wait_started_rx.recv().unwrap();
        assert!(
            wait_done_rx.try_recv().is_err(),
            "wait_preplans_ready must not return while cold preplan tier is blocked"
        );

        // Release the cold preplan tier: both `wait_ready` and `wait_preplans_ready` settle Ok.
        release_tx.send(Ok(())).unwrap();
        assert!(matches!(wait_ready.wait(), Status::Success(_)));
        wait_done_rx
            .recv()
            .unwrap()
            .expect("switch unblocks cleanly");
        switch_thread.join().unwrap();
        drop(cap);
    }

    #[test]
    fn preplans_failure_refuses_late_switch_and_fails_readiness_waiters() {
        use crate::batch::StepMode;

        struct FailingPreplanForward {
            bucket: Bucket,
            graphs: crate::runner::graphs::Graphs,
        }
        impl Forward for FailingPreplanForward {
            fn buckets(&self) -> Vec<Bucket> {
                vec![self.bucket.clone()]
            }
            fn forward(&self, _bucket: &Bucket) -> Result<Vec<tensor::Tensor>> {
                Err(Error::Invalid("simulated preplan tier failure".into()))
            }
            fn idle_inputs(&self, _bucket: &Bucket, columns: &mut [u8]) -> Result<()> {
                columns.fill(0);
                Ok(())
            }
            fn graphs(&self) -> &crate::runner::graphs::Graphs {
                &self.graphs
            }
            fn packages(&self) -> Arc<dyn ops::Packages> {
                crate::runner::graphs::tests::packages()
            }
        }

        let cold_tier = Bucket::prefill(8, 512, StepMode::PREFILL_GREEDY);
        let gen1 = Arc::new(crate::modules::kernels::meta_generation(1));
        let gen2 = Arc::new(crate::modules::kernels::meta_generation(2));

        let mut instances = Instances::new();
        instances.insert(
            0,
            (
                Box::new(FailingPreplanForward {
                    bucket: cold_tier.clone(),
                    graphs: crate::runner::graphs::Graphs::meta(Arc::clone(&gen1), 64),
                }),
                Box::new(FailingPreplanForward {
                    bucket: cold_tier.clone(),
                    graphs: crate::runner::graphs::Graphs::meta(Arc::clone(&gen1), 64),
                }),
            ),
        );

        let readiness = Arc::new(Readiness::default());
        let queue = Queue::new(Vec::new());
        let cap = Capturer::spawn(
            None,
            (storage::runtime::GroupId(0), 0),
            instances,
            1,
            queue,
            Arc::clone(&readiness),
            (FirstUses::new(), BTreeSet::new()),
        )
        .expect("capturer starts");

        readiness.begin_with_preplans(2, Vec::new(), 0, 0, true);
        let wait_ready = readiness.wait(2, None);
        cap.submit(Work {
            kernels: Arc::clone(&gen2),
            serving: Some(Arc::clone(&gen1)),
            preplans: vec![(0, cold_tier)],
            buckets: Vec::new(),
            retargets: Vec::new(),
            instances: Instances::new(),
            recapture: false,
            force_replan: false,
            resident: BTreeMap::new(),
            cancelled: Arc::new(AtomicBool::new(false)),
        })
        .expect("submit work");

        let Status::Failed(fault) = wait_ready.wait() else {
            panic!("expected preplan failure to fail readiness waiter");
        };
        assert!(
            fault.to_string().contains("simulated preplan tier failure"),
            "unexpected fault: {fault}"
        );

        // Even AFTER `preplans_pending` was cleared by failure, a late `wait_preplans_ready(2)`
        // (simulating `Thread::switch(2)` on an `order.is_empty()` update) MUST still fail.
        let late_err = readiness
            .wait_preplans_ready(2)
            .expect_err("late switch must refuse a generation whose preplans failed");
        assert!(
            late_err
                .to_string()
                .contains("simulated preplan tier failure"),
            "unexpected late switch error: {late_err}"
        );
        drop(cap);
    }

    #[test]
    fn run_preplans_does_not_skip_scored_tail_bucket_after_preceding_tiers_are_planned() {
        use crate::batch::StepMode;

        struct SimpleForward {
            buckets: Vec<Bucket>,
            graphs: crate::runner::graphs::Graphs,
        }
        impl Forward for SimpleForward {
            fn buckets(&self) -> Vec<Bucket> {
                self.buckets.clone()
            }
            fn forward(&self, _bucket: &Bucket) -> Result<Vec<tensor::Tensor>> {
                Ok(Vec::new())
            }
            fn idle_inputs(&self, _bucket: &Bucket, columns: &mut [u8]) -> Result<()> {
                columns.fill(0);
                Ok(())
            }
            fn graphs(&self) -> &crate::runner::graphs::Graphs {
                &self.graphs
            }
            fn packages(&self) -> Arc<dyn ops::Packages> {
                crate::runner::graphs::tests::packages()
            }
        }

        platform::background::run(platform::Admission::Immediate, |background| {
            let b_scored_wide = Bucket::prefill(64, 8192, StepMode::PREFILL_SCORED);
            let b_greedy_128 = Bucket::prefill(64, 128, StepMode::PREFILL_GREEDY);
            let b_output_8 = Bucket::prefill(8, 8, StepMode::PREFILL_OUTPUT);
            let b_scored_tail = Bucket::prefill(8, 128, StepMode::PREFILL_SCORED);
            let all_four = vec![
                b_scored_wide.clone(),
                b_greedy_128.clone(),
                b_output_8.clone(),
                b_scored_tail.clone(),
            ];

            let gen1 = Arc::new(crate::modules::kernels::meta_generation(1));
            let gen2 = Arc::new(crate::modules::kernels::meta_generation(2));
            let make_pair = |kernels: &Arc<Generation>| -> Pair {
                let cap = SimpleForward {
                    buckets: all_four.clone(),
                    graphs: crate::runner::graphs::Graphs::meta(Arc::clone(kernels), 64),
                };
                cap.graphs.profile_run(&cap).unwrap();
                let plan = SimpleForward {
                    buckets: all_four.clone(),
                    graphs: crate::runner::graphs::Graphs::meta(Arc::clone(kernels), 64),
                };
                (Box::new(cap), Box::new(plan))
            };

            let mut instances = Instances::new();
            instances.insert(0, make_pair(&gen1));
            let (_work_tx, work_rx) = crossbeam_channel::unbounded::<Work>();
            let (_priority_tx, priority_rx) = crossbeam_channel::unbounded::<PriorityJob>();
            let queue = Queue::new(Vec::new());
            let readiness = Readiness::default();

            // Phase A: Running the 3 preceding buckets (`PREFILL_SCORED(64, 8192)`,
            // `PREFILL_GREEDY(64, 128)`, `PREFILL_OUTPUT(8, 8)`) must NOT falsely cover Step 4's
            // `PREFILL_SCORED(8, 128)` tail bucket.
            let mut work = Work {
                kernels: Arc::clone(&gen2),
                serving: Some(Arc::clone(&gen1)),
                preplans: Vec::new(),
                buckets: Vec::new(),
                retargets: Vec::new(),
                instances: BTreeMap::from([(0usize, make_pair(&gen2))]),
                recapture: false,
                force_replan: true,
                resident: BTreeMap::new(),
                cancelled: Arc::new(AtomicBool::new(false)),
            };
            let mut planned = PlannedTiers::default();
            planned.begin_trial(2, 0);
            let mut thread = CaptureThread {
                device: None,
                instances,
                trial_instances: BTreeMap::new(),
                queue: &queue,
                priority_rx,
                work_rx,
                deferred_work: VecDeque::new(),
                readiness: &readiness,
                used: FirstUses::new(),
                planned,
                pending_drains: Vec::new(),
            };
            let first_three = thread.run_preplans(
                background,
                &mut work,
                vec![
                    (0, b_scored_wide.clone()),
                    (0, b_greedy_128.clone()),
                    (0, b_output_8.clone()),
                ],
            );
            assert_eq!(first_three, Some(3));
            assert!(
                !thread.planned.covers_trial(2, 0, &b_scored_tail),
                "preceding non-scored/wider tiers must not mask Step 4 PREFILL_SCORED(8, 128)"
            );

            // Phase B: Running all 4 buckets in one `run_preplans` pass must genuinely plan all 4
            // (including Step 4's `PREFILL_SCORED(8, 128)`) and record its scored token tier.
            thread.planned = PlannedTiers::default();
            thread.planned.begin_trial(2, 0);
            let count_all = thread.run_preplans(
                background,
                &mut work,
                vec![
                    (0, b_scored_wide),
                    (0, b_greedy_128),
                    (0, b_output_8),
                    (0, b_scored_tail.clone()),
                ],
            );
            assert_eq!(count_all, Some(4));
            assert!(thread.planned.covers_trial(2, 0, &b_scored_tail));
        });
    }

    #[test]
    fn capture_cold_during_trial_uses_trial_tiers_and_leaves_default_unpolluted_on_rollback() {
        struct MetaBucketsForward {
            buckets: Vec<Bucket>,
            graphs: crate::runner::graphs::Graphs,
        }
        impl Forward for MetaBucketsForward {
            fn buckets(&self) -> Vec<Bucket> {
                self.buckets.clone()
            }
            fn forward(&self, _bucket: &Bucket) -> Result<Vec<tensor::Tensor>> {
                Ok(Vec::new())
            }
            fn idle_inputs(&self, _bucket: &Bucket, columns: &mut [u8]) -> Result<()> {
                columns.fill(0);
                Ok(())
            }
            fn graphs(&self) -> &crate::runner::graphs::Graphs {
                &self.graphs
            }
            fn packages(&self) -> Arc<dyn ops::Packages> {
                crate::runner::graphs::tests::packages()
            }
        }

        platform::background::run(platform::Admission::Immediate, |background| {
            let b8 = Bucket::decode(8, true);
            let b16 = Bucket::decode(16, true);
            let gen1 = Arc::new(crate::modules::kernels::meta_generation(1));
            let gen2 = Arc::new(crate::modules::kernels::meta_generation(2));
            let make_pair = |kernels: &Arc<Generation>| -> Pair {
                let cap = MetaBucketsForward {
                    buckets: vec![b8.clone(), b16.clone()],
                    graphs: crate::runner::graphs::Graphs::meta(Arc::clone(kernels), 64),
                };
                cap.graphs.profile_run(&cap).unwrap();
                let plan = MetaBucketsForward {
                    buckets: vec![b8.clone(), b16.clone()],
                    graphs: crate::runner::graphs::Graphs::meta(Arc::clone(kernels), 64),
                };
                (Box::new(cap), Box::new(plan))
            };

            let readiness = Arc::new(Readiness::default());
            readiness.enable_staged_cold_install();
            readiness.register_instance(0, 1);
            lock(&readiness.inner).trial_instance_keys.insert((2, 0));

            let mut instances = Instances::new();
            instances.insert(0, make_pair(&gen1));
            let trial_instances = BTreeMap::from([((2u64, 0usize), make_pair(&gen2))]);

            let (_work_tx, work_rx) = crossbeam_channel::unbounded::<Work>();
            let (priority_tx, priority_rx) = crossbeam_channel::unbounded::<PriorityJob>();
            let deferred_work = VecDeque::new();
            let used = FirstUses::new();
            let pending_drains = Vec::new();
            let queue = Queue::new(Vec::new());

            // Gen 1 default has `decode(8, true)` ONLY; trial gen 2 started `force_replan` (`begin_trial`)
            // with neither `decode(8, true)` nor `decode(16, true)` recorded yet.
            let mut planned = PlannedTiers::default();
            planned.record_default(0, &b8);
            planned.begin_trial(2, 0);

            // Two cold hits during trial gen 2:
            // - `b16`: new shape tier absent from gen 1 default -> must record into `trial`, NOT `default`.
            // - `b8`: present in gen 1 default, absent from gen 2 trial -> must plan & record into `trial`.
            for bucket in [&b16, &b8] {
                let key = (0usize, bucket.clone());
                let (epoch, _) = readiness.try_start_cold_capture(2, &key);
                let epoch = epoch.expect("cold capture admitted");
                priority_tx
                    .send(PriorityJob::CaptureCold(ColdCapture {
                        generation: 2,
                        epoch,
                        kernels: Arc::clone(&gen2),
                        serving: Some(Arc::clone(&gen1)),
                        key,
                    }))
                    .unwrap();
            }

            let mut thread = CaptureThread {
                device: None,
                instances,
                trial_instances,
                queue: &queue,
                priority_rx,
                work_rx,
                deferred_work,
                readiness: &readiness,
                used,
                planned,
                pending_drains,
            };
            thread.drain_priority(background, None);

            assert!(thread.planned.covers_trial(2, 0, &b16));
            assert!(thread.planned.covers_trial(2, 0, &b8));
            assert!(
                !thread.planned.covers_default(0, &b16),
                "trial CaptureCold must never pollute serving default PlannedTiers"
            );
            assert!(thread.planned.covers_default(0, &b8));

            // Rollback gen 2 (`DrainGeneration`): trial tiers vanish while serving default stays pure.
            readiness.cancel_and_drain(2);
            let (done_tx, done_rx) = std::sync::mpsc::sync_channel(1);
            priority_tx
                .send(PriorityJob::DrainGeneration {
                    generation: 2,
                    done: done_tx,
                })
                .unwrap();
            thread.drain_priority(background, None);
            done_rx.recv().unwrap();

            assert!(!thread.planned.has_trial(2, 0));
            assert!(!thread.planned.covers_default(0, &b16));
            assert!(thread.planned.covers_default(0, &b8));
        });
    }

    #[test]
    fn readiness_delegates_cold_cancel_commit_and_transient_oom_retry_to_capture_coordinator() {
        use std::sync::atomic::AtomicUsize;

        platform::background::run(platform::Admission::Immediate, |background| {
            let readiness = Readiness::default();
            let key = (0usize, Bucket::decode(8, true));

            // 1. Gen 1 cold capture is initially eligible; Prepare(2) cancels ONLY the in-flight job
            //    without pausing new gen-1 admissions!
            let (ep1, _) = readiness.try_start_cold_capture(1, &key);
            let ep1 = ep1.expect("gen 1 cold capture admitted initially");
            assert!(!readiness.is_cold_cancelled(1, ep1, &key));

            readiness.cancel_background_older_than(2);
            assert!(readiness.is_cold_cancelled(1, ep1, &key));
            let (ep2, _) = readiness.try_start_cold_capture(1, &key);
            let ep2 =
                ep2.expect("live gen 1 must stay eligible for new cold captures during Prepare(2)");
            assert_ne!(ep1, ep2);
            readiness.finish_cold_cancelled(1, ep2, &key);

            // 2. Commit(2) permanently blocks gen 1 while leaving gen 2 in-flight captures undisturbed.
            let (ep_g2, _) = readiness.try_start_cold_capture(2, &key);
            let ep_g2 = ep_g2.expect("gen 2 admitted before commit");
            readiness.commit_generation(2);
            assert!(readiness.try_start_cold_capture(1, &key).0.is_none());
            assert!(
                !readiness.is_cold_cancelled(2, ep_g2, &key),
                "committing gen 2 must not cancel gen 2's own in-flight cold capture"
            );
            readiness.finish_cold_cancelled(2, ep_g2, &key);

            // 3. Transient memory pressure (`Error::Resource`) reclaims and retries once:
            //    - Failure on attempt 1 + success on retry -> Captured!
            //    - Persistent transient pressure -> TransientRetry (NO tombstone -> next batch retries
            //      and succeeds!).
            //    - Deterministic `Error::Invalid` -> permanent tombstone!
            struct OomForward {
                bucket: Bucket,
                graphs: crate::runner::graphs::Graphs,
                fail_oom_remaining: Arc<AtomicUsize>,
                fail_invalid: Arc<AtomicBool>,
            }
            impl Forward for OomForward {
                fn buckets(&self) -> Vec<Bucket> {
                    vec![self.bucket.clone()]
                }
                fn forward(&self, _bucket: &Bucket) -> Result<Vec<tensor::Tensor>> {
                    if self.fail_invalid.load(Ordering::Acquire) {
                        return Err(Error::Invalid("deterministic non-capturable op".into()));
                    }
                    let prev = self.fail_oom_remaining.load(Ordering::Acquire);
                    if prev > 0
                        && self
                            .fail_oom_remaining
                            .compare_exchange(prev, prev - 1, Ordering::AcqRel, Ordering::Acquire)
                            .is_ok()
                    {
                        return Err(Error::Resource("CUDA_ERROR_OUT_OF_MEMORY during capture"));
                    }
                    Ok(Vec::new())
                }
                fn idle_inputs(&self, _bucket: &Bucket, columns: &mut [u8]) -> Result<()> {
                    columns.fill(0);
                    Ok(())
                }
                fn graphs(&self) -> &crate::runner::graphs::Graphs {
                    &self.graphs
                }
                fn packages(&self) -> Arc<dyn ops::Packages> {
                    crate::runner::graphs::tests::packages()
                }
            }

            let b_oom = Bucket::decode(16, true);
            let k_oom = (0usize, b_oom.clone());
            let gen2 = Arc::new(crate::modules::kernels::meta_generation(2));
            let fail_oom_remaining = Arc::new(AtomicUsize::new(0));
            let fail_invalid = Arc::new(AtomicBool::new(false));
            let cap_fwd = OomForward {
                bucket: b_oom.clone(),
                graphs: crate::runner::graphs::Graphs::meta(Arc::clone(&gen2), 64),
                fail_oom_remaining: Arc::clone(&fail_oom_remaining),
                fail_invalid: Arc::clone(&fail_invalid),
            };
            cap_fwd.graphs.profile_run(&cap_fwd).unwrap();
            let plan_fwd = OomForward {
                bucket: b_oom.clone(),
                graphs: crate::runner::graphs::Graphs::meta(Arc::clone(&gen2), 64),
                fail_oom_remaining: Arc::clone(&fail_oom_remaining),
                fail_invalid: Arc::clone(&fail_invalid),
            };
            let instances: Instances = BTreeMap::from([(
                0usize,
                (
                    Box::new(cap_fwd) as Box<dyn Forward>,
                    Box::new(plan_fwd) as Box<dyn Forward>,
                ),
            )]);
            let trial_instances = BTreeMap::new();
            let (_w_tx, work_rx) = crossbeam_channel::unbounded::<Work>();
            let (p_tx, priority_rx) = crossbeam_channel::unbounded::<PriorityJob>();
            let deferred_work = VecDeque::new();
            let used = FirstUses::new();
            let mut planned = PlannedTiers::default();
            planned.record_default(0, &b_oom);
            let pending_drains = Vec::new();
            let queue = Queue::new(Vec::new());
            let r_oom = Readiness::default();
            r_oom.enable_staged_cold_install();
            r_oom.register_instance(0, 2);

            // Case 3a: 2 consecutive transient OOMs exhaust the single local retry -> `TransientRetry`,
            // waiter cancels (not fails), and NO permanent tombstone is written!
            fail_oom_remaining.store(2, Ordering::Release);
            let waiter_retry = r_oom.wait_cold_ready(2, &k_oom);
            let (ep_a, _) = r_oom.try_start_cold_capture(2, &k_oom);
            p_tx.send(PriorityJob::CaptureCold(ColdCapture {
                generation: 2,
                epoch: ep_a.unwrap(),
                kernels: Arc::clone(&gen2),
                serving: None,
                key: k_oom.clone(),
            }))
            .unwrap();
            let mut thread = CaptureThread {
                device: None,
                instances,
                trial_instances,
                queue: &queue,
                priority_rx,
                work_rx,
                deferred_work,
                readiness: &r_oom,
                used,
                planned,
                pending_drains,
            };
            thread.drain_priority(background, None);
            assert!(matches!(waiter_retry.wait(), Status::Cancelled));
            assert_eq!(fail_oom_remaining.load(Ordering::Acquire), 0);

            // Case 3b: Immediately re-admit with 1 transient OOM -> reclaim + retry succeeds!
            fail_oom_remaining.store(1, Ordering::Release);
            let waiter_ok = r_oom.wait_cold_ready(2, &k_oom);
            let (ep_b, _) = r_oom.try_start_cold_capture(2, &k_oom);
            let ep_b = ep_b.expect("bucket must remain retryable after TransientRetry");
            p_tx.send(PriorityJob::CaptureCold(ColdCapture {
                generation: 2,
                epoch: ep_b,
                kernels: Arc::clone(&gen2),
                serving: None,
                key: k_oom.clone(),
            }))
            .unwrap();
            thread.drain_priority(background, None);
            assert!(matches!(waiter_ok.wait(), Status::Success(_)));
            assert!(r_oom.take_cold_for_install(2, &k_oom).is_some());

            // Case 3c: Deterministic `Error::Invalid` writes a permanent tombstone.
            fail_invalid.store(true, Ordering::Release);
            let waiter_fail = r_oom.wait_cold_ready(2, &k_oom);
            let (ep_c, _) = r_oom.try_start_cold_capture(2, &k_oom);
            p_tx.send(PriorityJob::CaptureCold(ColdCapture {
                generation: 2,
                epoch: ep_c.unwrap(),
                kernels: Arc::clone(&gen2),
                serving: None,
                key: k_oom.clone(),
            }))
            .unwrap();
            thread.drain_priority(background, None);
            assert!(matches!(waiter_fail.wait(), Status::Failed(_)));
            assert!(
                r_oom.try_start_cold_capture(2, &k_oom).0.is_none(),
                "deterministic failure must tombstone further retries"
            );
        });
    }
}
