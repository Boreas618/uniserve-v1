//! The worker thread loop and job execution state.

use std::collections::{BTreeMap, BTreeSet};
use std::ops::ControlFlow;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use hlse_core::executor::Rank;
use ops::Generation;
use platform::cupti::blocking::{Calls, Watched};
use platform::{Completed, DeviceId, Event, Pending};
use storage::runtime::{Request, RequestId};

use super::capture::{self, Capturer, Key, Readiness, Work};
use super::completion::{Status, SubmissionState, Waker, add_stamp};
use super::queue::{Entry, ParkKey, Queue};
use super::{
    COUNT_PERIOD, Change, Counters, Error, Fault, Job, PassGate, PassGuard, Profiled, Reshape,
    Result, Started, Watermark, admitted, alone, empty, forwards,
};
use crate::batch::{BatchOutput, ScheduleOutput};
use crate::profiling;
use crate::runner::Runner;
use crate::runner::buckets::Bucket;
use crate::runner::graphs::Retargeted;
use crate::storage::pool::{BlockCopy, PageTable};

/// The retarget plans of a generation's modules, each by the key of the module it replaces.
type Retargets = Vec<(Key, crate::runner::graphs::RetargetPlan)>;

/// What a hand-off captures beside its buckets: the capture instances, the further capturers of
/// each runner by its index, and whether the buckets are captured again.
type CaptureExtras = (
    capture::Instances,
    BTreeMap<usize, Vec<Box<dyn crate::runner::Forward>>>,
    bool,
);

/// Result of preparing one runner for a generation: buckets to capture, retarget plans, optional
/// capture/planning instances, and `(hot_captures, hot_retargets)` foreground counts.
type PreparedRunner = (
    Vec<capture::Handed>,
    Retargets,
    Option<capture::Pair>,
    (usize, usize),
);

/// Minimum token count for a prefill forward to count as a heavy GPU step across which background
/// implicit-sync CUDA driver calls (`cuMemHostUnregister`, `cuMemFreeHost`, `cuLibraryLoadData`,
/// `cuLibraryUnload`, background `cuGraphInstantiateWithFlags`, `cuGraphExecDestroy`,
/// `cuGraphDestroy`) defer outside `driver_gate`.
///
/// Small tail prefill chunks (`< 512` tokens) execute in roughly the same ~5 ms window as decode
/// steps, whereas larger prefills (`>= 512` tokens, e.g. 4K–8K chunks taking 38–85 ms) and device
/// media forwards occupy the GPU long enough to turn an implicit driver sync into an ~80–97 ms
/// foreground serving stall.
const HEAVY_STEP_MIN_TOKENS: u32 = 512;

/// Whether `batch` runs a heavy device forward (large prefill or device media step) that should
/// hold a [`platform::driver_gate::HeavyStepGuard`] while executing on the GPU.
fn is_heavy_gpu_step(batch: &ScheduleOutput) -> bool {
    if !forwards(batch) {
        return false;
    }
    if !batch.media.is_empty() {
        return true;
    }
    matches!(
        batch.shape.mode,
        crate::batch::StepMode::PrefillWrite
            | crate::batch::StepMode::PrefillGreedy
            | crate::batch::StepMode::PrefillOutput
            | crate::batch::StepMode::PrefillScored
    ) && batch.shape.tokens >= HEAVY_STEP_MIN_TOKENS
}

/// Lifecycle state of an overlapped heavy GPU step's [`platform::driver_gate::HeavyStepGuard`],
/// coordinating post-`Runner::start` arming on the worker thread with asynchronous release on the
/// runner's completion lander thread.
enum HeavyStepState {
    Pending,
    Armed(platform::driver_gate::HeavyStepGuard),
    Released,
}

/// Thread-safe handoff slot ensuring an overlapped heavy GPU step arms its
/// [`platform::driver_gate::HeavyStepGuard`] strictly AFTER `Runner::start` returns (once any
/// lazy `refresh_for_replay` / `lock_device_window` and `cuGraphLaunch` have already completed)
/// and drops it the instant the completion waker fires or drops, even if the GPU finishes before
/// `arm` runs or the runner tears down without firing the waker.
struct HeavyStepSlot {
    state: Mutex<HeavyStepState>,
}

impl HeavyStepSlot {
    fn new() -> Self {
        Self {
            state: Mutex::new(HeavyStepState::Pending),
        }
    }

    fn arm(&self, device: DeviceId) {
        let mut state = service::lock(&self.state);
        if matches!(*state, HeavyStepState::Pending) {
            *state = HeavyStepState::Armed(platform::driver_gate::enter_heavy_step(device));
        }
    }

    fn release(&self) {
        let guard = {
            let mut state = service::lock(&self.state);
            match std::mem::replace(&mut *state, HeavyStepState::Released) {
                HeavyStepState::Armed(guard) => Some(guard),
                HeavyStepState::Pending | HeavyStepState::Released => None,
            }
        };
        drop(guard);
    }
}

/// RAII release wrapper captured by the async completion [`Waker`] so dropping the waker without
/// invoking it (for example on runner error, panic, or `Thread::retire` before `reclaim::flush`)
/// still releases the [`HeavyStepSlot`] deterministically.
struct HeavyStepRelease(Arc<HeavyStepSlot>);

impl Drop for HeavyStepRelease {
    fn drop(&mut self) {
        self.0.release();
    }
}

/// Off-worker completion task for a [`Job::Stamp`] whose state-ring settle event is still in
/// flight on the device stream.
struct StampLanding {
    id: u64,
    settled: Event<Pending>,
    outcome: Arc<Mutex<Option<Result<()>>>>,
    queue: Arc<Queue>,
}

/// The worker thread's state: the runners and the tables nothing else touches, and what the
/// thread keeps between two jobs.
pub(super) struct Thread {
    device: Option<DeviceId>,
    /// The device's runners; `RunnerId(index)` names `runners[index]`.
    runners: Vec<Box<dyn Runner>>,
    /// The collective groups the runners communicate over ([`Runner::groups`]), whose
    /// communicators the thread destroys when it ends ([`Thread::retire`]).
    groups: Vec<Arc<ops::Group>>,
    queue: Arc<Queue>,
    /// The generations the runners' graphs hold, by number: the serving one, and the one being
    /// prepared or kept during a trial. Which of them serves is the graphs' to say
    /// ([`Graphs::generation`](crate::runner::graphs::Graphs::generation)).
    kernels: BTreeMap<u64, Arc<Generation>>,
    /// The capture thread, which the worker hands warm-up's and each generation's buckets.
    /// `None` only after [`Thread::retire`] has taken ownership for orderly teardown.
    capturer: Option<Capturer>,
    /// What the capture thread made ready, as the worker installs it (wrapping the verified
    /// `CaptureCoordinator`).
    readiness: Arc<Readiness>,
    counters: Arc<Counters>,
    /// The context's sticky error, once one was seen: every launch after it fails, so the
    /// worker issues nothing more and fails each job with this error.
    sticky: Option<platform::Error>,
    /// The device's fault, settled with the sticky error once it was seen.
    fault: Arc<Fault>,
    /// This thread's driver calls that waited for the device, when its last batch output left.
    blocking: Calls,
    /// The runners' serving forwards, graphs replayed and forwards run eagerly, summed over the
    /// runners, when its last batch output left ([`Thread::forwards`]).
    forwards: (u64, u64),
    /// When the rank last stated its operator launches and expert tokens ([`COUNT_PERIOD`]).
    counts_stated: std::time::Instant,
    /// The rank's device block tables.
    tables: PageTable,
    /// Where the rank advances its ended sequence, as rank `rank`.
    watermark: Arc<Watermark>,
    rank: usize,
    /// The rank's numbered jobs (the executor's verified [`Rank`]): the last it launched, the stamp
    /// of a request it applies; those still open, since a job of several turns ends with its last,
    /// after later jobs, and a failed job once the device has passed it; and the number up to
    /// which every one it launched ended.
    numbered: Rank,
    /// Gates for earlier subset-dispatched local jobs (such as `encode_image` on a sibling TP
    /// rank) that this worker passed; drained before entering any subsequent collective batch.
    pending_passes: Vec<PassGate>,
    /// By the number of the batch they launched with, the moves the rank carried out: their
    /// `Moved`, stamped with that batch, and the pending work over their copies' leases and
    /// completion points. They return with the batch's end once the pending work was observed,
    /// and the batch ends no earlier.
    moved: BTreeMap<u64, Carried>,
    /// Slot-owned range markers read after each batch result.
    markers: Option<Arc<profiling::markers::Markers>>,
    /// Slot-owned NVTX range switch updated on retune.
    nvtx_ranges: Arc<AtomicBool>,
    /// Dedicated background thread waiting on blocking-sync state-ring settle events for
    /// [`Job::Stamp`] so lends never spin or stall the worker thread behind an in-flight forward.
    /// Spawned lazily on the first pending settle event.
    stamp_lander: Option<crate::runner::Lander<StampLanding>>,
    /// Monotonic key assigned to parked [`Job::FinishStamp`] jobs.
    next_stamp: u64,
    /// Last observed process-wide graph renewal generation (`profiling::graph_renewals`), used so
    /// synchronous non-overlapped steps (e.g. `TEP` expert unions) skip arming `HeavyStepGuard`
    /// on the single post-renewal step that may enter `refresh_for_replay` / `lock_device_window`.
    last_renewals: u64,
}

/// The moves carried out with one batch: their `Moved`, and the pending work over their copies'
/// leases and completion points. The batch's stamp on a `Moved` lets the buffer pool give the
/// move's source out again once the group's `completed` passes the batch, so the batch's end,
/// and with it `completed`, is made from observing this pending work: the batch itself may run no
/// device work behind the copies (a batch with no rows), or end failed.
#[derive(Default)]
struct Carried {
    moved: Vec<Request>,
    copies: Vec<Event<Pending>>,
}

/// Outcome of one worker turn: continue with a parked/requeued remainder, complete the submission
/// immediately, or leave completion to an asynchronous tail handed off to the capture thread.
enum Turn {
    Continue(Job),
    Complete((BatchOutput, Vec<Request>)),
    Detached,
}

/// What a turn returns when its job ended: the job's value, and for a numbered job that
/// succeeded, the observed end of its device work carrying the sequence number ([`Thread::end`]).
struct Ended {
    value: (BatchOutput, Vec<Request>),
    end: Option<Event<Completed, u64>>,
    detached: bool,
}

impl Ended {
    /// The value of a job that is no numbered job, or of one whose end the rank states otherwise.
    fn value(value: (BatchOutput, Vec<Request>)) -> Self {
        Self {
            value,
            end: None,
            detached: false,
        }
    }

    /// A control job whose tail renewal/teardown was handed off to the capture thread so the
    /// worker thread resumes serving batches immediately while the submission awaits that tail.
    fn detached() -> Self {
        Self {
            value: (BatchOutput::default(), Vec::new()),
            end: None,
            detached: true,
        }
    }
}

impl Thread {
    /// Builds the worker thread's state from the components `Worker::spawn` prepared.
    #[expect(clippy::too_many_arguments)]
    pub(super) fn new(
        device: Option<DeviceId>,
        runners: Vec<Box<dyn Runner>>,
        groups: Vec<Arc<ops::Group>>,
        queue: Arc<Queue>,
        kernels: BTreeMap<u64, Arc<Generation>>,
        capturer: Capturer,
        readiness: Arc<Readiness>,
        counters: Arc<Counters>,
        fault: Arc<Fault>,
        tables: PageTable,
        watermark: Arc<Watermark>,
        rank: usize,
        markers: Option<Arc<profiling::markers::Markers>>,
        nvtx_ranges: Arc<AtomicBool>,
    ) -> Self {
        Self {
            device,
            runners,
            groups,
            queue,
            kernels,
            capturer: Some(capturer),
            readiness,
            counters,
            sticky: None,
            fault,
            blocking: Calls::default(),
            forwards: (0, 0),
            counts_stated: Instant::now(),
            tables,
            watermark,
            rank,
            numbered: Rank::new(),
            pending_passes: Vec::new(),
            moved: BTreeMap::new(),
            markers,
            nvtx_ranges,
            stamp_lander: None,
            next_stamp: 0,
            last_renewals: profiling::graph_renewals(),
        }
    }

    /// The kernels the runners' serving forwards launched so far, summed over the runners.
    fn launches(&self) -> u64 {
        self.runners
            .iter()
            .map(|runner| runner.graphs().launches())
            .sum()
    }

    /// The runners' serving forwards so far, summed over the runners: the graphs they replayed
    /// and the forwards they ran eagerly ([`Graphs::forwards`]).
    ///
    /// [`Graphs::forwards`]: crate::runner::graphs::Graphs::forwards
    fn forwards(&self) -> (u64, u64) {
        self.runners
            .iter()
            .map(|runner| runner.graphs().forwards())
            .fold((0, 0), |(replays, eager), (more, run)| {
                (replays.saturating_add(more), eager.saturating_add(run))
            })
    }

    /// Performs the queue's jobs until it closes.
    pub(super) fn run(mut self) {
        // The device's context stays current on this thread: a native module reads the device
        // from the runtime to find its per-device handles, and a thread with no current context
        // reads device zero.
        let context = self.device.map(platform::PrimaryContext::retain);
        let current = match &context {
            Some(Ok(context)) => Some(context.enter()),
            _ => None,
        };
        if let Some(Err(error)) = &context {
            tracing::error!(device = ?self.device, %error, "the device's context is not current");
        }
        if let Some(Err(error)) = &current {
            tracing::error!(device = ?self.device, %error, "the device's context is not current");
        }

        // The driver calls this thread waits in are counted while it serves: waiting for its own
        // device's work is its design, so the figure is a record and not a fault.
        let _watched = self.device.map(|_| Watched::enter());

        // The spans of this thread and of its device's kernels name the worker.
        let label = service::span::Label::Worker {
            group: self.tables.group().0,
            rank: u32::try_from(self.rank).unwrap_or(u32::MAX),
        };
        service::span::label(label);

        while let Some(Entry {
            job,
            submission,
            submitted,
            number,
        }) = self.queue.next()
        {
            if let Some(sticky) = &self.sticky {
                // Nothing is issued to an unusable context, and the job fails with the sticky
                // error instead of a launch error that would hide it.
                self.queue
                    .complete(submission, Err(Error::Cuda(sticky.clone())));
                continue;
            }

            let counted = job.runs_forwards();
            let launched = if counted { self.launches() } else { 0 };
            let started = Instant::now();
            let cpu_start = service::thread_cpu_us();
            // A batch's first turn ends its wait in the queue (`wait` stage).
            if let Job::Execute { batch, .. } = &job {
                let waited = started.saturating_duration_since(submitted);
                let waited_us = u64::try_from(waited.as_micros()).unwrap_or(u64::MAX);
                if waited_us >= service::loop_stall_threshold_us() {
                    service::warn_slow_loop(
                        "worker",
                        "queue_wait",
                        waited_us,
                        0,
                        format_args!("rank={} batch={}", self.rank, batch.id.0),
                    );
                }
                let now = service::span::now();
                let since =
                    now.saturating_sub(u64::try_from(waited.as_nanos()).unwrap_or(u64::MAX));
                service::span::interval(service::span::Stage::Wait, batch.id.0, since, now);
            }

            // A timeline shows each turn's host work beside the kernels it issues, under the
            // batch it belongs to; the range closes with the turn.
            let job_range = job.range();
            let range = profiling::ranges::range_if(
                self.nvtx_ranges.load(Ordering::Relaxed),
                job_range,
                job.batch().map(|batch| batch.id.0),
            );
            let turn = self.turn(
                job,
                &submission,
                started.saturating_duration_since(submitted),
            );
            drop(range);
            let turn_wall_us = u64::try_from(started.elapsed().as_micros()).unwrap_or(u64::MAX);
            if turn_wall_us >= service::loop_stall_threshold_us() {
                let turn_cpu_us = service::thread_cpu_us().saturating_sub(cpu_start);
                service::warn_slow_loop(
                    "worker",
                    job_range.to_str().unwrap_or("turn"),
                    turn_wall_us,
                    turn_cpu_us,
                    format_args!("rank={}", self.rank),
                );
            }
            if counted {
                let elapsed = u64::try_from(started.elapsed().as_nanos()).unwrap_or(u64::MAX);
                self.counters
                    .forward_ns
                    .fetch_add(elapsed, Ordering::Relaxed);
                self.counters
                    .launches
                    .fetch_add(self.launches().saturating_sub(launched), Ordering::Relaxed);
            }

            match turn {
                Ok(Turn::Continue(job)) => {
                    let waits = job.waits();
                    let entry = Entry {
                        job,
                        submission,
                        submitted,
                        number,
                    };

                    match waits {
                        Some(sequence) => self.queue.park(sequence, entry),
                        None => self.queue.requeue(entry),
                    }
                }
                Ok(Turn::Complete(returned)) => self.queue.complete(submission, Ok(returned)),
                Ok(Turn::Detached) => {}
                Err(error) => {
                    tracing::warn!(
                        device = ?self.device,
                        %error,
                        in_flight = self.queue.turn().as_deref().unwrap_or_default(),
                        "a worker's job failed"
                    );
                    self.queue.complete(submission, Err(error));
                }
            }
        }

        self.retire();
    }

    /// Ends the thread's state once its queue closed: the capture thread and the runners, with
    /// every graph they hold, then the transport of each runner's member of an expert union
    /// (`Member::release`), and then the communicators of the runners' groups
    /// (`ops::Group::destroy`), each once no group beside it remains. A communicator that is not
    /// destroyed, the runners' or one an exchange package opened for its transport, keeps its
    /// device buffers, its proxy threads and its host shared memory until the process exits,
    /// and the shared memory beyond it.
    ///
    /// NCCL's destroy waits for the communicator's work and for every graph that captured it,
    /// so it follows the graphs' release. A transport's release meets the union's other members,
    /// whose workers retire alike when the engine closes their queues.
    ///
    /// The runners and the capture thread are released only once the device was observed to
    /// have passed everything the rank issued ([`platform::quiesce`]). A device with a sticky
    /// error, or whose observation fails, never states that its work ended: the runners, the
    /// capture thread, the transports and the communicators are quarantined for the process's
    /// life instead, so nothing a use may still address is released.
    fn retire(&mut self) {
        // Close every current collective launch barrier (including any attached dynamically via
        // shape/model updates) before tearing down runners and communicators.
        self.close_launch_barriers();
        let device = self.device;
        let mut runners = std::mem::take(&mut self.runners);
        let groups = std::mem::take(&mut self.groups);
        let capturer = self.capturer.take();
        let stamp_lander = self.stamp_lander.take();
        let readiness = Arc::clone(&self.readiness);
        let mut sticky = self.sticky.take();

        // The members outlive their runners: a transport's group and the package's link to it
        // are the member's, and the release follows the graphs that captured exchanges over it.
        let members: Vec<_> = runners
            .iter_mut()
            .filter_map(|runner| runner.leave_union())
            .collect();

        if sticky.is_none()
            && let Some(device) = device
            && let Err(error) = platform::quiesce(device)
        {
            sticky = Some(error);
        }
        if let Some(error) = sticky {
            tracing::warn!(
                ?device,
                %error,
                "the device's work cannot be observed ended: the runners, transports and \
                 communicators are kept for the process's life"
            );
            platform::reclaim::quarantine((
                runners,
                capturer,
                stamp_lander,
                members,
                groups,
                readiness,
            ));
            return;
        }

        // Cancel and join the capture thread and clear every stashed graph from `readiness`
        // before dropping the runners' serving graphs: `Worker` on the main thread also holds
        // `Arc<Readiness>`, so any stashed `CUgraph` left in it would outlive `retire()` and
        // block `ncclCommDestroy` waiting for its NCCL graph user-object callback.
        readiness.shutdown();
        drop(stamp_lander);
        drop(capturer);
        drop(runners);

        // Dropping `Graph` and `GraphExec` queues `cuGraphExecDestroy` / `cuGraphDestroy` and
        // lease returns onto `cuda-reclaim` asynchronously; flush the reclaimer before releasing
        // expert transports or destroying NCCL communicators so every graph callback has executed.
        if device.is_some()
            && let Err(error) = platform::reclaim::flush()
        {
            tracing::warn!(
                ?device,
                %error,
                "deferred CUDA releases reported an error before communicator teardown"
            );
        }

        for member in members {
            if let Err(error) = member.release() {
                tracing::warn!(
                    ?device,
                    %error,
                    "an expert transport was not released: it is left to the process's exit"
                );
            }
        }
        for group in groups {
            let destroyed = match Arc::into_inner(group) {
                Some(group) => group.destroy(),
                None => Err(ops::Error::Unsupported {
                    operation: "destroying a group's communicator",
                    reason: "another holder outlived the worker's runners".to_owned(),
                }),
            };
            if let Err(error) = destroyed {
                tracing::warn!(
                    ?device,
                    %error,
                    "a communicator was not destroyed: it is left to the process's exit"
                );
            }
        }
    }

    /// Performs one turn of `job`, which waited `queued` in the queue, and keeps the rank's
    /// sequences: a numbered job is launched with its first turn and ends with its last, or with
    /// its failure once the device has passed what the runners issued. Returns the job's value
    /// when it ended, or the job's remainder, which goes back to the tail of the queue.
    ///
    /// The ended sequence is stated before the job's submission completes, so the group's
    /// `completed` covers a batch before its output is read.
    fn turn(
        &mut self,
        job: Job,
        submission: &Arc<SubmissionState>,
        queued: Duration,
    ) -> Result<Turn> {
        // The number of a numbered job, whether this turn is its first, and the step id of any
        // forward batch so an error before `Graphs::replay` wakes peer ranks immediately.
        let (sequence, first, forward_step) = match &job {
            Job::Execute {
                batch, sequence, ..
            } => (
                *sequence,
                true,
                (forwards(batch) || !batch.media.is_empty()).then_some(batch.id.0),
            ),
            Job::Resume { sequence, .. } => (Some(*sequence), false, None),
            Job::Pass { sequence, .. } => (Some(*sequence), true, None),
            _ => (None, false, None),
        };
        if let Some(sequence) = sequence
            && first
        {
            self.launch(sequence);
        }

        let is_batch = matches!(job, Job::Execute { .. } | Job::Resume { .. });
        let turn = {
            // The device work this turn issues belongs to the job's number, in the memory trace.
            // Drop the scope as soon as `perform` finishes so `end`, `end_failed`, and
            // between-batches counter reads run outside any batch scope.
            let _traced = sequence.map(|sequence| {
                platform::trace::batch(self.watermark.trace_rank(self.rank), sequence)
            });
            self.perform(job, submission, queued)
        };
        if turn.is_err() {
            // Wake peer TP or expert-union ranks waiting at the collective launch barrier for this
            // step before quiescing or inspecting sticky state, so a failed rank never strands its
            // peers.
            self.abort_launch_step(forward_step);
            // A failure may be the first symptom of a sticky error.
            self.check_sticky();
        }

        match (turn, sequence) {
            (Ok(ControlFlow::Continue(job)), _) => Ok(Turn::Continue(job)),
            (Ok(ControlFlow::Break(ended)), None) if ended.detached => Ok(Turn::Detached),
            (Ok(ControlFlow::Break(mut ended)), None) => {
                if is_batch {
                    self.collect_counts(&mut ended.value.0);
                }
                Ok(Turn::Complete(ended.value))
            }
            (Ok(ControlFlow::Break(Ended { mut value, end, .. })), Some(sequence)) => match end {
                Some(end) => {
                    self.end(end);
                    if is_batch {
                        self.collect_counts(&mut value.0);
                    }
                    Ok(Turn::Complete(value))
                }
                None => {
                    // Every numbered job that succeeds states its observed end; one that does
                    // not is ended as a failure is, once the device passed what it issued.
                    self.end_failed(sequence);
                    Err(Error::Invariant(format!(
                        "job {sequence} ended without the observed end of its device work"
                    )))
                }
            },
            (Err(error), sequence) => {
                if let Some(sequence) = sequence {
                    self.end_failed(sequence);
                }
                Err(error)
            }
        }
    }

    /// The rank launched the group's job number `sequence`. The group hands its ranks its numbers
    /// in rising order; a number at or below the last is refused, and so is its end, so what the
    /// rank states ended never covers a job it did not count.
    fn launch(&mut self, sequence: u64) {
        if !self.numbered.launch(sequence) {
            tracing::error!(
                device = ?self.device,
                sequence,
                launched = self.numbered.launched(),
                "a job's number is not above the last the rank launched: its end is not counted"
            );
        }
    }

    /// The job whose observed end is `completed` ended: the rank advances the watermark to the
    /// last number it has ended with every earlier one ended, from that observation.
    fn end(&mut self, completed: Event<Completed, u64>) {
        let sequence = *completed.value();
        match self.numbered.end(sequence) {
            Some(through) => self
                .watermark
                .advance(self.rank, completed.map(|_| through)),
            None => tracing::error!(
                device = ?self.device,
                sequence,
                "a job ended that the rank did not launch: nothing more counts as ended"
            ),
        }
    }

    /// The group's job number `sequence` failed. It ends only once the device has passed
    /// everything the rank issued ([`Thread::quiesce`]), which is the observation of its end;
    /// while that is unknown it stays open, and nothing after it counts as ended.
    fn end_failed(&mut self, sequence: u64) {
        match self.quiesce() {
            Ok(quiet) => self.end(quiet.map(|()| sequence)),
            Err(error) => tracing::error!(
                device = ?self.device,
                sequence,
                %error,
                "a failed job's device work cannot be awaited; the group's completed word stays \
                 below it"
            ),
        }
    }

    /// Performs one turn of `job`, which waited `queued` in the queue: the job's value when it
    /// ended, with the observed end of a numbered job's device work, or the job's remainder,
    /// which goes back to the tail of the queue.
    fn perform(
        &mut self,
        job: Job,
        submission: &Arc<SubmissionState>,
        queued: Duration,
    ) -> Result<ControlFlow<Ended, Job>> {
        let done = ControlFlow::Break(Ended::value((BatchOutput::default(), Vec::new())));

        match job {
            Job::Execute {
                batch,
                sequence,
                guard,
            } => self.execute(batch, sequence, queued, guard),
            Job::Resume {
                batch,
                sequence,
                copies,
                queued,
                guard: _guard,
            } => {
                let index = self.runner_of(&batch.function)?;
                let output = self.runners[index].execute(&batch, &self.tables);
                Ok(ControlFlow::Break(
                    self.ended(&batch, sequence, output, copies, queued)?,
                ))
            }
            Job::Pass { wait, sequence } => {
                if let Some(gate) = wait {
                    self.pending_passes.push(gate);
                }
                // A passed job issues nothing on this rank's device: it ends as it is passed.
                let end = Event::pending(sequence, Vec::new(), Vec::new()).wait()?;
                Ok(ControlFlow::Break(Ended {
                    value: (BatchOutput::default(), Vec::new()),
                    end: Some(end),
                    detached: false,
                }))
            }
            Job::Map {
                slot,
                id,
                request,
                completion,
            } => {
                self.tables.map(slot, id, request.as_ref(), &completion)?;
                Ok(done)
            }
            Job::Stamp(requests) => self.stamp(requests),
            Job::FinishStamp {
                id: _,
                requests,
                outcome,
            } => {
                let result = service::lock(&outcome).take().ok_or_else(|| {
                    Error::Invariant("stamp resumed before its settle event completed".into())
                })?;
                result?;
                Ok(ControlFlow::Break(Ended::value((
                    BatchOutput::default(),
                    requests,
                ))))
            }
            Job::AttachHostRegions { regions, parts } => {
                self.tables.attach_host_regions(&regions, &parts);
                Ok(done)
            }
            Job::DetachHostRegions(regions) => {
                self.tables.detach_host_regions(&regions);
                Ok(done)
            }
            Job::Capture { profile } => {
                self.capture(profile)?;
                Ok(done)
            }
            Job::CaptureCold => {
                self.capture_cold().inspect_err(|error| {
                    tracing::warn!(
                        device = ?self.device,
                        %error,
                        "background cold bucket capture failed to start"
                    );
                })?;
                Ok(done)
            }
            Job::Prepare(next, change) => {
                self.prepare(&next, change)?;
                Ok(done)
            }
            Job::Captured { generation, key } => {
                self.captured(generation, key)?;
                Ok(done)
            }
            Job::SwitchBuckets(number, keys) => {
                self.switch_buckets(number, &keys)?;
                Ok(done)
            }
            Job::Switch(number) => {
                self.switch(number)?;
                Ok(done)
            }
            Job::Commit(number) => {
                if self.commit(number, submission)? {
                    Ok(ControlFlow::Break(Ended::detached()))
                } else {
                    Ok(done)
                }
            }
            Job::Rollback(number) => {
                self.rollback(number)?;
                Ok(done)
            }
            Job::Control {
                operation, quiesce, ..
            } => {
                if quiesce {
                    // Flush pending host table changes (such as clearing writes queued by
                    // Release/Detach before Sleep, MakeRoom, or Shrink) ahead of the observation,
                    // so no GPU table entry keeps naming an arena unit that is about to be
                    // unmapped; the observation of the device covers the writes.
                    let written = self.write_tables()?;
                    self.quiesce()?;
                    written.wait()?;
                }
                operation(&mut self.runners)?;
                Ok(done)
            }
        }
    }

    /// Applies `requests` to the tables and stamps each with the number of the last job the rank
    /// launched, as this group's stamp. Any lends in `requests` have their rotated request slots
    /// settled on the stream ahead of table updates ([`Runner::settle_slot`]); if the settle event
    /// is still pending on the device, its wait runs off the worker thread on
    /// [`Self::stamp_lander`] so subsequent batches execute without queueing behind it.
    fn stamp(&mut self, mut requests: Vec<Request>) -> Result<ControlFlow<Ended, Job>> {
        let group = self.tables.group();

        // Batch state-ring settling across all `Request::Lend`s in this stamp call: a single
        // lend settles its one slot (`Some(slot)`), while a multi-request cutover lend wave
        // settles all rotated slots in one pre-compiled launch (`None`). Unrotated slots (such as
        // prefill-only PD cards) return an empty event immediately.
        let mut single_slot: Option<u32> = None;
        let mut lend_slots = 0usize;
        for request in &requests {
            if let Request::Lend { owner, .. } = request
                && let Some(slot) = self.tables.slot(*owner)
                && single_slot != Some(slot)
            {
                single_slot = Some(slot);
                lend_slots += 1;
            }
        }
        let mut settled = Event::empty();
        if lend_slots > 0 {
            let target = (lend_slots == 1).then_some(single_slot).flatten();
            for runner in &mut self.runners {
                settled.join(runner.settle_slot(target)?);
            }
        }

        // Apply table updates and stamps immediately in queue submission order: `settle_slot` is
        // already enqueued on the runner's stream ahead of any subsequent batch's `sync_tables` or
        // slot reuse, and `Request::Lend` is only returned to the pool once `settled` completes.
        for request in &mut requests {
            self.tables.apply_request(request)?;
            add_stamp(request, group, self.numbered.launched());
        }

        if settled.is_complete()? {
            return Ok(ControlFlow::Break(Ended::value((
                BatchOutput::default(),
                requests,
            ))));
        }

        let id = self.next_stamp;
        self.next_stamp += 1;
        let outcome: Arc<Mutex<Option<Result<()>>>> = Arc::new(Mutex::new(None));
        let lander = match self.stamp_lander.as_ref() {
            Some(lander) => lander,
            None => {
                let name = format!("worker-{}-stamp", self.rank);
                let spawned = crate::runner::Lander::spawn(
                    &name,
                    "starting the worker's stamp settle thread",
                    |landing: StampLanding| {
                        let result = landing.settled.wait().map(|_| ()).map_err(Error::from);
                        *service::lock(&landing.outcome) = Some(result);
                        landing.queue.resume(ParkKey::Stamp(landing.id));
                    },
                )?;
                self.stamp_lander.insert(spawned)
            }
        };
        lander
            .submit(StampLanding {
                id,
                settled,
                outcome: Arc::clone(&outcome),
                queue: Arc::clone(&self.queue),
            })
            .map_err(|_| Error::State("the worker's stamp settle thread has stopped"))?;
        Ok(ControlFlow::Continue(Job::FinishStamp {
            id,
            requests,
            outcome,
        }))
    }

    /// Executes `batch`, numbered `sequence` unless it is an expert join, through the runner that
    /// serves its phase: the tables' changes go to every runner first, and the queued copies the
    /// copy budget admits start with a numbered batch every rank of the group runs. Returns the
    /// output and the stamped `Finish` of each copy that ran, or, when the runner started the
    /// batch's host work ([`Runner::start`]), the batch's remainder, which waits for that work.
    /// A batch with no rows and a host batch mark no step: their runner runs no forward.
    ///
    /// # Errors
    ///
    /// What fails the batch. A runner's failure after copies started with the batch carries
    /// their `Finish { ok: false }` ([`Thread::failed`]).
    fn execute(
        &mut self,
        batch: Arc<ScheduleOutput>,
        sequence: Option<u64>,
        queued: Duration,
        guard: Option<PassGuard>,
    ) -> Result<ControlFlow<Ended, Job>> {
        // Foreground serving turns must never wait in `wait_heavy_step_idle` (for example if a
        // cold bucket hits `refresh_for_replay` while a co-resident epoch runs a prefill on the
        // same device).
        let _foreground = platform::driver_gate::enter_foreground_serving();
        let index = self.runner_of(&batch.function)?;
        let step = batch.id.0;
        let queued = (queued, Instant::now());
        let is_alone = alone(&batch)?.is_some();

        // Wait for any earlier subset-dispatched local jobs (such as `encode_image` on a sibling
        // TP rank) to finish before entering a collective step, preventing cross-GPU collective
        // kernels from spinning while a sibling rank holds CUDA driver alloc/load/copy locks.
        if !is_alone && !empty(&batch) && !self.pending_passes.is_empty() {
            for gate in self.pending_passes.drain(..) {
                gate.wait();
            }
        }

        let preparing = service::span::now();
        if let Some(sequence) = sequence
            && !is_alone
        {
            self.carry_moves((sequence, batch.copy_budget));
        }
        let writing = service::span::now();
        // The table writes and resets every runner issued on its stream end with the batch,
        // whichever runner serves it.
        let written = self.write_tables()?;
        service::span::interval(
            service::span::Stage::Tables,
            step,
            writing,
            service::span::now(),
        );
        let mut copies = if sequence.is_some() && !is_alone {
            self.start_copies(index, batch.copy_budget, written)
        } else {
            Started::written(written)
        };
        service::span::interval(
            service::span::Stage::Prepare,
            step,
            preparing,
            service::span::now(),
        );

        // The step's range markers are launched by the graphs, around the forward itself, which
        // `start` may issue.
        if forwards(&batch) {
            self.runners[index].graphs().mark_step(step);
        }
        // Every forward of the batch replays graphs of at most the generation its scheduler
        // stamped it with.
        self.runners[index].graphs().stamp(batch.kernels);

        // If a batch hits a cold bucket whose background capture has not yet finished, capture it
        // on demand on this rank's capture thread before entering `start()` / `execute()` so all
        // TP ranks enter `Graphs::replay` and `LaunchBarrier` in lockstep without eager fallback.
        let captured_any = if forwards(&batch) && !empty(&batch) {
            match self.ensure_captured(index, &batch) {
                Ok(captured) => captured,
                Err(error) => return Err(self.failed(error, sequence, copies.copies)),
            }
        } else {
            false
        };

        let heavy_device = self.device.filter(|_| is_heavy_gpu_step(&batch));

        // A numbered batch whose work runs on beyond its runner's call (host work on a thread
        // pool, or a step the device computes while the worker issues the next) leaves the worker
        // while it runs, its number open; the work's end puts its remainder back in the queue.
        if let Some(sequence) = sequence
            && !empty(&batch)
        {
            let queue = Arc::clone(&self.queue);
            let heavy_slot = heavy_device.map(|_| Arc::new(HeavyStepSlot::new()));
            let resume_release = heavy_slot
                .as_ref()
                .map(|slot| HeavyStepRelease(Arc::clone(slot)));
            let resume: Waker = Arc::new(move || {
                if let Some(release) = &resume_release {
                    release.0.release();
                }
                queue.resume(ParkKey::Batch(sequence));
            });

            match self.runners[index].start(&batch, &self.tables, &mut copies.copied, resume) {
                Ok(false) => {}
                Ok(true) => {
                    // Arm `HeavyStepGuard` strictly AFTER `start()` returned `Ok(true)`: any
                    // lazy `refresh_for_replay` / `lock_device_window` and `cuGraphLaunch` have
                    // already completed, and the completion lander thread owns `resume_release`
                    // and drops the guard the instant the GPU finishes without acquiring any
                    // driver/window lock.
                    if let (Some(device), Some(slot)) = (heavy_device, heavy_slot) {
                        slot.arm(device);
                    }
                    self.last_renewals = profiling::graph_renewals();
                    return Ok(ControlFlow::Continue(Job::Resume {
                        batch,
                        sequence,
                        copies,
                        queued,
                        guard,
                    }));
                }
                Err(error) => return Err(self.failed(error, Some(sequence), copies.copies)),
            }
        }

        // Synchronous non-overlapped path (e.g. `TEP`/`DEP` expert unions). Skip arming
        // `HeavyStepGuard` on the single step after an on-demand cold capture or global graph
        // renewal when `execute()` may enter `refresh_for_replay` / `lock_device_window`; every
        // warm steady-state prefill is already instantiated and never touches `lock_device_window`.
        let renewals = profiling::graph_renewals();
        let sync_heavy_device =
            heavy_device.filter(|_| !captured_any && renewals == self.last_renewals);
        let output = {
            let _heavy = sync_heavy_device.map(platform::driver_gate::enter_heavy_step);
            self.runners[index].execute(&batch, &self.tables)
        };
        self.last_renewals = profiling::graph_renewals();
        let result = self.ended(
            &batch,
            sequence.unwrap_or(self.numbered.launched()),
            output,
            copies,
            queued,
        )?;
        drop(guard);
        Ok(ControlFlow::Break(result))
    }

    /// Ends `batch`, numbered `sequence`, whose runner returned `output`, the observed end of
    /// its own work, with `started`, the copies that started with it and the table writes before
    /// it; the batch waited `queued.0` in the queue, and its first turn began at `queued.1`.
    /// Returns the output and the stamped `Finish` of each copy, with the batch's observed end.
    ///
    /// # Errors
    ///
    /// The runner's failure, or a wait for the copies, the writes or the moves that failed,
    /// carrying the copies' `Finish { ok: false }` ([`Thread::failed`]).
    fn ended(
        &mut self,
        batch: &ScheduleOutput,
        sequence: u64,
        output: Result<Event<Completed, BatchOutput>>,
        started: Started,
        (queued, turned): (Duration, Instant),
    ) -> Result<Ended> {
        let Started {
            copies,
            copied,
            written,
        } = started;

        // The batch's end is the runner's observed end of its work joined with every other work
        // the batch carried, observed in one wait: the table writes and resets on each runner's
        // stream, the copies that started with it (unless its runner's lander observed them), and
        // the copies of its page moves. The buffer pool gives out what any of them addressed only
        // once the batch ended.
        let output = output.and_then(|output| {
            let mut pending = written;
            pending.join(copied.unwrap_or_else(Event::empty));
            if let Some(carried) = self.moved.get_mut(&sequence) {
                for move_copy in std::mem::take(&mut carried.copies) {
                    pending.join(move_copy);
                }
            }
            let carried = pending.wait()?;
            let (end, output) = carried
                .join(output)
                .map(|((), output)| (sequence, output))
                .split();
            Ok((output, end))
        });
        let (mut output, end) = match output {
            Ok(ended) => ended,
            Err(error) => return Err(self.failed(error, Some(sequence), copies)),
        };

        // The batch ended, and the copies and moves with it.
        let mut finished = self.finish(copies, sequence)?;
        let carried = self.moved.remove(&sequence).unwrap_or_default();
        finished.extend(carried.moved);

        // The runner states the step's device and host time; the wait in the queue is the
        // worker's to state.
        output.timing.queued_us = u64::try_from(queued.as_micros()).unwrap_or(u64::MAX);

        // The forwards the runners ran since the last output are this batch's, with the step's
        // device and host time.
        let (replays, eager) = self.forwards();
        let ran = (
            replays.saturating_sub(self.forwards.0),
            eager.saturating_sub(self.forwards.1),
        );
        self.forwards = (replays, eager);
        if let Some(device) = self.device {
            let step_us = output
                .timing
                .device_us
                .saturating_add(output.timing.host_us);
            output.forward_stats = profiling::forward_stats(
                device,
                &mut self.blocking,
                ran,
                step_us,
                self.markers.as_deref(),
            );
        }
        self.counters.steps.fetch_add(1, Ordering::Relaxed);

        // A media call is seconds of work a few times per request, so one line each is the
        // request's timeline; a token batch's would be the log.
        if !batch.media.is_empty() {
            tracing::info!(
                device = ?self.device,
                function = %batch.function,
                batch = batch.id.0,
                queued_ms = queued.as_millis() as u64,
                total_ms = turned.elapsed().as_millis() as u64,
                "a media batch was executed"
            );
        }
        Ok(Ended {
            value: (output, finished),
            end: Some(end),
            detached: false,
        })
    }

    /// Collects the runners' operator launch counts and expert-load counter reads every
    /// [`COUNT_PERIOD`], merging them into `output`.
    ///
    /// Called between batches (after the batch's trace scope has dropped and its end has been
    /// reported): [`Graphs::take_expert_tokens`] issues an asynchronous cross-batch device-to-host
    /// read that is polled on a later period rather than awaited by the finished batch.
    fn collect_counts(&mut self, output: &mut BatchOutput) {
        if self.device.is_none() || self.counts_stated.elapsed() < COUNT_PERIOD {
            return;
        }
        self.counts_stated = Instant::now();
        let mut counted = proto::report::ForwardStats::default();
        for runner in &self.runners {
            for (launch, count) in runner.graphs().take_kernels() {
                *counted.kernel_launches.entry(launch).or_default() += count;
            }
            // A read the driver refused leaves the counters on the device, whose next read states
            // them; the batch's own work is not the read's.
            match runner.graphs().take_expert_tokens() {
                Ok(tokens) => counted.add_expert_tokens(&tokens),
                Err(error) => tracing::warn!(
                    device = ?self.device,
                    %error,
                    "the expert load could not be read"
                ),
            }
        }
        if !counted.is_empty() {
            output
                .forward_stats
                .get_or_insert_with(Default::default)
                .merge(&counted);
        }
    }

    /// The `Finish` of each of `copies`, which started with the batch numbered `sequence` that
    /// just ended, each `ok` as stated: it was issued, and the batch was served. Each is applied
    /// to the tables, as every `Finish` is, and stamped with that batch, whose end covers the
    /// copy: a later batch may already be in flight on the rank ([`Runner::start`]), and the
    /// copy's end does not wait for it.
    fn finish(&mut self, copies: Vec<(RequestId, bool)>, sequence: u64) -> Result<Vec<Request>> {
        let group = self.tables.group();
        let mut finished = Vec::with_capacity(copies.len());

        for (copy, ok) in copies {
            let mut finish = Request::Finish {
                copy,
                ok,
                after: Vec::new(),
            };
            self.tables.apply_request(&finish)?;
            add_stamp(&mut finish, group, sequence);
            finished.push(finish);
        }
        Ok(finished)
    }

    /// The failure of a batch, numbered `sequence` when it is a numbered one, whose runner failed
    /// with `error` after `copies` started with it.
    ///
    /// Once the device has passed everything the rank issued, their copies and the copies of
    /// the moves carried with the batch included ([`Thread::quiesce`]), each copy is reported
    /// failed: its result is unknown, and the scheduler learns it with the batch instead of at
    /// its bound. The failure then carries their `Finish { ok: false }`, stamped with this batch,
    /// and the moves' `Moved` ([`Error::Copies`]). While the device's progress is unknown it
    /// carries none: the batch stays open, the group's `completed` stays below it, and whatever
    /// later gives the copies up is covered by a stamp no lower than the batch's.
    fn failed(
        &mut self,
        error: Error,
        sequence: Option<u64>,
        copies: Vec<(RequestId, bool)>,
    ) -> Error {
        let carries = sequence.is_some_and(|sequence| self.moved.contains_key(&sequence));
        if copies.is_empty() && !carries {
            return error;
        }
        // The moves stay the batch's until the device passed their copies: a batch whose device
        // work cannot be observed keeps them, and their pending work is quarantined.
        if let Err(unsettled) = self.quiesce() {
            tracing::error!(
                device = ?self.device,
                %unsettled,
                copies = copies.len(),
                "a failed batch's device work cannot be awaited; the copies that started with it \
                 are not reported"
            );
            return error;
        }

        // Applying a `Finish` that gives a copy up cannot be refused.
        let given_up = copies.into_iter().map(|(copy, _)| (copy, false)).collect();
        match self.finish(given_up, sequence.unwrap_or(self.numbered.launched())) {
            Ok(mut finished) => {
                // The device ran each move's copy (`quiesce`): its entries name the new place, and
                // it is reported as carried out.
                let carried = sequence
                    .and_then(|sequence| self.moved.remove(&sequence))
                    .unwrap_or_default();
                finished.extend(carried.moved);
                Error::Copies {
                    error: Box::new(error),
                    finished,
                }
            }
            Err(_) => error,
        }
    }

    /// Hands every runner the tables' changes since they were last written, and returns the
    /// pending work of the writes and resets they issued on their streams, which the end of the
    /// job that follows covers.
    ///
    /// The pending entries leave the tables only once every runner wrote them
    /// ([`PageTable::mark_written`]).
    /// A write that fails fails the job that called it, and the pending entries stay stated whole:
    /// the next batch writes them again before it runs, or fails with the same refusal, which the
    /// scheduler, whose completions the tables hold, stops on. No batch reads a device table
    /// that misses a change, whichever job's write failed first.
    ///
    /// # Errors
    ///
    /// What a runner's table write fails with; the failed job observes the device before it
    /// gives anything up.
    fn write_tables(&mut self) -> Result<Event<Pending>> {
        let mut written = Event::empty();
        if !self.tables.has_pending() {
            return Ok(written);
        }

        for runner in &mut self.runners {
            written.join(runner.write_tables(&self.tables)?);
        }
        self.tables.mark_written();
        Ok(written)
    }

    /// Carries out, with the batch numbered `sequence` that runner `index` runs next, the oldest
    /// moves of pages the buffer pool asked for that the batch's copy budget `budget` admits
    /// ([`PageTable::start_moves`]): the one runner whose memory holds both places
    /// ([`Thread::mover`]) copies each page on its stream, behind every batch launched before and
    /// ahead of this one, and the tables repoint every entry that names the page, which the table
    /// write before this batch states. Each move's `Moved` returns with the batch's end, stamped with
    /// it, and the batch ends only once the device ran the copies ([`Carried`]), whatever device
    /// work the batch itself runs. A move whose copy no runner issues, or whose places the rank
    /// holds one of alone, is reported not carried out, and its entries keep the page they name.
    fn carry_moves(&mut self, (sequence, budget): (u64, u64)) {
        if !self.tables.has_moves() {
            return;
        }
        let group = self.tables.group();
        let moves = self.tables.start_moves(budget);

        // The copies of the moves whose places the rank's memory holds, on the runner that maps
        // the arena they lie in.
        let copied: Vec<(storage::runtime::Page, storage::runtime::Page)> = moves
            .iter()
            .filter(|moved| moved.copies)
            .map(|moved| (moved.page, moved.to))
            .collect();
        let mut completion = None;
        let issued = match copied.first() {
            None => true,
            Some((page, to)) => {
                let regions: BTreeSet<u8> = [page.arena, to.arena]
                    .into_iter()
                    .filter_map(|arena| u8::try_from(arena).ok())
                    .collect();
                let result = match self.mover(&regions) {
                    Some(runner) => self.runners[runner].move_pages(&copied),
                    None => Err(Error::Invalid(format!(
                        "no one runner of the rank alone maps arena {}, which a move names",
                        page.arena
                    ))),
                };
                match result {
                    Ok(copies) => {
                        completion = copies;
                        true
                    }
                    Err(error) => {
                        tracing::error!(
                            device = ?self.device,
                            %error,
                            moves = copied.len(),
                            "the moves of a batch were not issued and are reported not carried out"
                        );
                        false
                    }
                }
            }
        };

        let mut moved = Vec::with_capacity(moves.len());
        for page_move in &moves {
            let ok = page_move.possible && (!page_move.copies || issued);
            self.tables.moved(page_move, ok);
            let mut request = PageTable::moved_request(page_move, ok, Vec::new());
            add_stamp(&mut request, group, sequence);
            moved.push(request);
        }
        let carried = self.moved.entry(sequence).or_default();
        carried.moved.extend(moved);
        carried.copies.extend(completion);
    }

    /// Starts, for the batch runner `index` runs next, the oldest copies no batch has started
    /// that the batch's copy budget `budget` admits, each on the runner whose memory holds it
    /// ([`Thread::copier`]). Returns the copies with whether each was issued and the pending work
    /// of those issued, with `written`, the table writes before the batch: a copy its runner
    /// cannot issue, or that no runner maps, is reported failed, and the batch still runs.
    fn start_copies(&mut self, index: usize, budget: u64, written: Event<Pending>) -> Started {
        // The queue's order and each copy's bytes over the group are the same on every rank, so
        // every rank starts the same copies with this batch.
        let admitted = admitted(self.tables.queued_copies().map(|(_, bytes)| bytes), budget);
        let copies: Vec<BlockCopy> = std::iter::from_fn(|| self.tables.start_copy())
            .take(admitted)
            .collect();

        // Each copy's request, its runner, and whether a runner can run it. A copy without runs
        // lies in other ranks' memory and asks nothing of this rank.
        let mut routes = Vec::with_capacity(copies.len());
        let mut given: BTreeMap<usize, Vec<BlockCopy>> = BTreeMap::new();
        for copy in copies {
            let request = copy.request;
            if copy.pages.is_empty() {
                routes.push((request, None, true));
                continue;
            }

            let regions: BTreeSet<u8> = copy
                .pages
                .iter()
                .flat_map(|(from, to)| [from.arena, to.arena])
                .filter_map(|arena| u8::try_from(arena).ok())
                .collect();
            match self.copier(index, &regions) {
                Some(runner) => {
                    routes.push((request, Some(runner), true));
                    given.entry(runner).or_default().push(copy);
                }
                None => {
                    tracing::error!(
                        device = ?self.device,
                        request = request.0,
                        ?regions,
                        "no runner of the rank maps both runs of a copy's pairs; the copy is \
                         reported failed"
                    );
                    routes.push((request, None, false));
                }
            }
        }

        // Each runner issues its copies in one call, in the order they were queued, and returns
        // the pending work of what it issued, also when it refused part of them.
        let mut issued = BTreeMap::new();
        let mut copied = Event::empty();
        for (&runner, copies) in &given {
            let mut pending = self.runners[runner].copy(copies);
            let result = std::mem::replace(pending.value_mut(), Ok(()));
            copied.join(pending);
            if let Err(error) = &result {
                tracing::warn!(
                    device = ?self.device,
                    runner,
                    %error,
                    copies = copies.len(),
                    "the copies a runner was passed were not issued and are reported failed"
                );
            }
            issued.insert(runner, result.is_ok());
        }

        let started = routes
            .into_iter()
            .map(|(request, runner, runs)| {
                let ok = runs && runner.is_none_or(|runner| issued.get(&runner) == Some(&true));
                (request, ok)
            })
            .collect();
        Started {
            copies: started,
            copied: Some(copied),
            written,
        }
    }

    /// The runner that runs a copy whose runs lie in `regions`, those of both runs of each of its
    /// pairs: runner `index`, which serves the batch, when it maps every one ([`Runner::maps`]),
    /// otherwise the first runner of the rank that does; `None` when no runner does.
    fn copier(&mut self, index: usize, regions: &BTreeSet<u8>) -> Option<usize> {
        let maps = |runner: &mut Box<dyn Runner>| regions.iter().all(|region| runner.maps(*region));

        if maps(&mut self.runners[index]) {
            return Some(index);
        }
        self.runners.iter_mut().position(maps)
    }

    /// The runner that carries out a move whose places lie in `regions`: the one runner of the
    /// rank that maps every one of them ([`Runner::maps`]) while no other runner maps any;
    /// `None` otherwise.
    ///
    /// A region's pages are read and written only by the batches of a runner that maps it, on
    /// that runner's stream, and the worker issues jobs in their order. So a copy issued on the
    /// stream of a region's one runner, ahead of a batch, runs after every batch launched before
    /// it that wrote its source (the batches the pool stamps a move after are launched ones) and
    /// before every later batch reads its destination, and the source is freed only once the
    /// batch that carried the move ended, behind every batch that read the old place. The order
    /// holds by the single stream, without a wait between streams; a region two runners map
    /// would leave the copy unordered against the other runner's batches, so no runner runs it
    /// and it is reported not carried out, which leaves the page where it was.
    fn mover(&mut self, regions: &BTreeSet<u8>) -> Option<usize> {
        let mut mover = None;
        for (index, runner) in self.runners.iter_mut().enumerate() {
            let mapped = regions
                .iter()
                .filter(|region| runner.maps(**region))
                .count();
            if mapped == 0 {
                continue;
            }
            if mapped < regions.len() || mover.is_some() {
                return None;
            }
            mover = Some(index);
        }

        mover
    }

    /// Warms up: hands every bucket a runner states and has no graph of to the capture thread,
    /// under the serving generation, the runners in their order and each runner's buckets in
    /// its own, largest first. Each is installed as the capture thread hands it back
    /// ([`Thread::captured`]). The start's profile pass stated every bucket's launches, which the
    /// runners' graphs hold, so the buckets are handed as examined: each is captured by its one
    /// forward.
    ///
    /// A runner whose forwards issue no collective also gets capture instances of its own
    /// ([`Runner::parallel_capturers`]), which capture its buckets on threads beside the capture
    /// thread. A runner with collective groups ([`Runner::groups`]) gets none: every capture
    /// instance of a rank issues its collectives through the rank's one communicator, and NCCL
    /// lets only one thread operate a communicator at a time. Its state for a capture lasts from
    /// the capture's first collective to the capture's end, beyond each call the communicator's
    /// lock covers: a collective captured into one graph inspects, and frees once ended, the
    /// captures of the communicator's other graphs, which another thread ends meanwhile. So the
    /// capture thread captures such a runner's buckets alone, one after the other.
    ///
    /// Every bucket was planned by the rank's load, before any worker of the process started, so
    /// the capture thread captures them without a planning walk.
    /// Synchronously captures any uncaptured cold bucket(s) required to replay `batch` on
    /// Returns the active capture thread handle, or [`Error::State`] after retirement.
    fn capturer(&self) -> Result<&Capturer> {
        self.capturer
            .as_ref()
            .ok_or(Error::State("the worker's capture thread has stopped"))
    }

    /// Ensures every bucket needed to replay `batch` on runner `index` is installed before `start`/
    /// `execute`. If a cold bucket has not yet been captured by background warm-up, captures it on
    /// demand via `Capturer::capture_now`.
    fn ensure_captured(&mut self, index: usize, batch: &ScheduleOutput) -> Result<bool> {
        let missing = self.runners[index].missing_buckets(batch);
        if missing.is_empty() {
            return Ok(false);
        }
        let serving_gen = self.serving().ok();
        for (bucket, target_gen) in missing {
            let kernels = self.kernels.get(&target_gen).cloned().ok_or_else(|| {
                Error::Invariant(format!(
                    "on-demand capture for bucket {bucket} names generation {target_gen}, which \
                     the worker does not hold"
                ))
            })?;
            let serving = serving_gen
                .as_ref()
                .filter(|s| s.number() != target_gen)
                .cloned();
            let key = (index, bucket.clone());
            let graph =
                self.capturer()?
                    .capture_now(target_gen, kernels, serving, key.clone(), false)?;
            self.runners[index]
                .graphs()
                .install_on_demand(&bucket, target_gen, graph)?;
            self.readiness.ready(target_gen, key);
        }
        Ok(true)
    }

    /// Warms up: hands the minimal foreground hot startup buckets of each runner to the capture
    /// thread under the serving generation. Remaining cold buckets are queued asynchronously by
    /// [`Thread::capture_cold`] once warm instantiation and quota reservation complete (or, for a
    /// co-resident replacement, once the predecessor's device storage retires).
    fn capture(&mut self, profile: crate::runner::buckets::WarmupProfile) -> Result<()> {
        let kernels = self.serving()?;
        let number = kernels.number();

        // What a runner captures itself is captured first, on this thread, before any request.
        for runner in &mut self.runners {
            runner
                .warm()
                .inspect_err(|error| self.readiness.fail(number, error.to_string()))?;
        }

        let mut buckets = Vec::new();
        for (index, runner) in self.runners.iter().enumerate() {
            let captured = runner.graphs().buckets();
            let all = runner.buckets();
            let hot = crate::runner::buckets::hot_startup_buckets(&all, profile);
            buckets.extend(
                hot.into_iter()
                    .filter(|bucket| !captured.contains(bucket))
                    .map(|bucket| ((index, bucket), None)),
            );
        }

        // Only cold starts with exclusive GPU ownership fan out across extra parallel capture
        // threads; co-resident replacements stay single-stream per GPU so they do not multiply
        // CUDA driver lock contention against the live predecessor.
        const WARMUP_EXTRA_CAPTURERS: usize = 3;
        let mut extra_capturers = BTreeMap::new();
        if matches!(profile, crate::runner::buckets::WarmupProfile::Cold)
            && self.device.is_some()
            && buckets.len() >= 8
        {
            for (index, runner) in self.runners.iter().enumerate() {
                if !runner.groups().is_empty() {
                    continue;
                }
                let extras = runner.parallel_capturers(WARMUP_EXTRA_CAPTURERS)?;
                if !extras.is_empty() {
                    extra_capturers.insert(index, extras);
                }
            }
        }

        let hot_len = buckets.len();
        self.queue.note(format!(
            "warming up: {hot_len} hot buckets passed to the capture thread"
        ));
        let buckets = buckets
            .into_iter()
            .map(|(key, held)| (key, held, true))
            .collect();
        let co_resident = !matches!(profile, crate::runner::buckets::WarmupProfile::Cold);
        self.hand_with_retargets(
            kernels,
            None,
            buckets,
            Vec::new(),
            (capture::Instances::new(), extra_capturers, false),
            (hot_len, false, co_resident),
        )
        .inspect_err(|error| self.readiness.fail(number, error.to_string()))
    }

    /// Queues all remaining uncaptured cold buckets of the serving generation asynchronously onto
    /// the capture thread (without pre-instantiating them and without touching readiness waiters).
    /// Cold buckets are ordered in rank-sharded stripes so peer ranks share GEMM selection tuning.
    fn capture_cold(&mut self) -> Result<()> {
        let kernels = self.serving()?;
        let number = kernels.number();
        let ranks = self.watermark.ranks();

        let mut buckets = Vec::new();
        for (index, runner) in self.runners.iter().enumerate() {
            let captured = runner.graphs().buckets();
            let remaining: Vec<Bucket> = runner
                .buckets()
                .into_iter()
                .filter(|bucket| !captured.contains(bucket))
                .collect();
            let ordered = crate::runner::buckets::rank_sharded_order(&remaining, self.rank, ranks);
            buckets.extend(
                ordered
                    .into_iter()
                    .map(|bucket| ((index, bucket), None, true)),
            );
        }
        if buckets.is_empty() {
            return Ok(());
        }

        tracing::info!(
            device = ?self.device,
            generation = number,
            cold_buckets = buckets.len(),
            "queuing remaining cold buckets for non-blocking background capture"
        );
        let cancelled = Arc::new(std::sync::atomic::AtomicBool::new(false));
        self.capturer()?.submit(Work {
            kernels,
            serving: None,
            buckets,
            retargets: Vec::new(),
            instances: capture::Instances::new(),
            promoted_runners: BTreeSet::new(),
            extra_capturers: BTreeMap::new(),
            recapture: false,
            force_replan: false,
            resident: BTreeMap::new(),
            cancelled,
            idle_only: true,
            co_resident: true,
        })
    }

    /// Begins the preparation of `next` on every runner and hands its buckets to the capture
    /// thread, as `change` states them:
    ///
    /// - [`Change::Kernels`]: each runner's captured buckets, the most replayed first, with the
    ///   launches of the graph each serves from, which the capture thread examines.
    /// - [`Change::Shapes`]: a runner whose computation the options shape prepares its shape
    ///   under them instead and hands every bucket of the shape, which has no graph yet, with
    ///   forward instances of the shape for the capture thread; its serving graphs hold the
    ///   generation beside them without examining a bucket (`Graphs::prepare_shape`).
    /// - [`Change::Model`]: a runner the generation's model concerns computes the generation with
    ///   it beside the serving model (`Runner::prepare_model`) and hands the buckets whose
    ///   launches the model changes, which the generation examined already, with the instances
    ///   that profiled them; every other bucket keeps its graph.
    fn prepare(&mut self, next: &Arc<Generation>, change: Change) -> Result<()> {
        let number = next.number();
        // Cancel any still-running background cold capture of an older serving generation through
        // `CaptureCoordinator` so it stops before this generation's preparation starts and cannot
        // install stale graphs later.
        self.capturer()?.cancel_background_older_than(number);
        let serving = self.serving()?;

        let (reshape, mut replacement) = match change {
            Change::Kernels => (None, None),
            Change::Shapes(reshape) => (Some(reshape), None),
            Change::Model(replacement) => (None, Some(replacement)),
            Change::Sources(sources) => return self.prepare_sources(next, &sources, serving),
        };
        let recapture = reshape.as_ref().is_some_and(|reshape| reshape.recapture)
            || replacement
                .as_ref()
                .is_some_and(|replacement| replacement.recapture);
        let force_replan = reshape.as_deref().is_none_or(|r| r.force_replan);

        // The device prepares a generation on all of its runners or on none: a runner that
        // refuses it ends the preparation of the runners before it.
        let mut hot_buckets = Vec::new();
        let mut cold_buckets = Vec::new();
        let mut retargets = Vec::new();
        let mut instances = capture::Instances::new();
        let mut foreground_retargets = 0_usize;
        for index in 0..self.runners.len() {
            let remodel = replacement.as_mut().map(|replacement| {
                let profiled = replacement.runners.get_mut(index).and_then(Option::take);
                (&replacement.model, profiled)
            });
            let prepared = self.prepare_runner(index, next, reshape.as_deref(), remodel, recapture);
            let (mut sent, runner_retargets, shaped, (runner_hot_sent, runner_hot_retargets)) =
                match prepared {
                    Ok(prepared) => prepared,
                    Err(error) => {
                        self.rollback_prepared_runners(index + 1, number);
                        return Err(error);
                    }
                };
            let split = runner_hot_sent.min(sent.len());
            let rest = sent.split_off(split);
            hot_buckets.extend(sent);
            cold_buckets.extend(rest);
            retargets.extend(runner_retargets);
            foreground_retargets += runner_hot_retargets;
            if let Some(shaped) = shaped {
                instances.insert(index, shaped);
            }
        }

        // Keep all foreground hot buckets ahead of background cold buckets; within each tier,
        // buckets with no serving graph come first.
        hot_buckets.sort_by_key(|(_, held, _)| held.is_some());
        cold_buckets.sort_by_key(|(_, held, _)| held.is_some());
        let foreground = if retargets.is_empty() {
            hot_buckets.len()
        } else if hot_buckets.is_empty() {
            foreground_retargets.max(1).min(retargets.len())
        } else {
            // Retargets run before captures in `order` (at ~1 ms each across the background pool),
            // so covering them plus `hot_buckets` guarantees every hot captured bucket is ready
            // before `Prepared` and `Switch`.
            retargets.len() + hot_buckets.len()
        };
        let mut buckets = hot_buckets;
        buckets.extend(cold_buckets);

        tracing::info!(
            device = ?self.device,
            generation = number,
            buckets = buckets.len(),
            retargets = retargets.len(),
            foreground,
            force_replan,
            instances = instances.len(),
            "a generation's buckets were passed to the capture thread"
        );
        if let Err(error) = self.hand_with_retargets(
            Arc::clone(next),
            Some(serving),
            buckets,
            retargets,
            (instances, BTreeMap::new(), recapture),
            (foreground, force_replan, true),
        ) {
            self.readiness.forget(number);
            self.rollback_prepared_runners(self.runners.len(), number);
            return Err(error);
        }

        // Publish the expanded function list and generation record only after capture hand-off
        // succeeds, so a failed preparation leaves zero stale worker metadata.
        let mut functions = self.queue.functions();
        for runner in &self.runners {
            for function in runner.reshaped_functions() {
                if !functions.contains(function) {
                    functions.push(function.clone());
                }
            }
        }
        self.queue.set_functions(functions);
        self.kernels.insert(number, Arc::clone(next));
        Ok(())
    }

    /// Rolls back preparation state on runners `0..count` after a preparation error.
    fn rollback_prepared_runners(&mut self, count: usize, number: u64) {
        for earlier in &mut self.runners[..count] {
            earlier.rollback_model(number);
            let given_back = earlier
                .rollback_shape(number)
                .and_then(|_| earlier.graphs().rollback(number));
            if let Err(error) = given_back {
                tracing::debug!(
                    %error,
                    generation = number,
                    "a refused preparation left nothing to end"
                );
            }
        }
    }

    /// Begins `next`, the serving model with other kernel sources ([`Change::Sources`]), on
    /// every runner: each graph a runner serves from that launches a module compiled from a
    /// changed source as its calls launch the new module is copied with its kernel nodes
    /// launching the new modules (`Graphs::retarget`), installed at once; a bucket whose graph
    /// launches such a module otherwise is handed to the capture thread, which captures it again
    /// beside the graphs that serve; every other bucket keeps its graph.
    fn prepare_sources(
        &mut self,
        next: &Arc<Generation>,
        sources: &super::Sources,
        serving: Arc<Generation>,
    ) -> Result<()> {
        let number = next.number();

        // What each graph's modules state decides, before anything begins, which buckets are
        // copied and which captured again: a module of other parameters refuses the preparation
        // with every runner untouched.
        let mut planned = Vec::with_capacity(self.runners.len());
        for runner in &self.runners {
            let graphs = runner.graphs();
            let held: BTreeMap<Bucket, crate::runner::graphs::Launches> = graphs
                .held()
                .into_iter()
                .map(|(bucket, launches, _)| (bucket, launches))
                .collect();
            let (mut captured, mut copied) = (BTreeSet::new(), BTreeSet::new());
            for bucket in held.keys() {
                match graphs.retargets(bucket, next, &sources.replaced)? {
                    Retargeted::Kept => {}
                    Retargeted::Capture => {
                        captured.insert(bucket.clone());
                    }
                    Retargeted::Nodes(_) => {
                        copied.insert(bucket.clone());
                    }
                }
            }
            planned.push((held, captured, copied));
        }

        let mut buckets = Vec::new();
        let mut retargets = Vec::new();
        let mut copies = Vec::with_capacity(self.runners.len());
        let mut foreground = 0_usize;
        for (index, (mut held, mut captured, copied)) in planned.into_iter().enumerate() {
            // Only evict unused (`uses == 0`) buckets that genuinely require full recapture,
            // preserving unchanged (`Kept`) and zero-recapture (`Nodes`) graphs hot.
            if !captured.is_empty() {
                let evicted = self.runners[index]
                    .graphs()
                    .evict_unused_matching(|bucket| captured.contains(bucket));
                for bucket in &evicted {
                    captured.remove(bucket);
                    held.remove(bucket);
                }
            }
            let uses = self.runners[index].graphs().uses_snapshot();
            let begun = (|| -> Result<(Vec<Bucket>, Retargets)> {
                let graphs = self.runners[index].graphs();
                let all: Vec<Bucket> = copied.iter().chain(captured.iter()).cloned().collect();
                let order = graphs.prepare(all, Arc::clone(next))?;
                let mut runner_retargets = Vec::with_capacity(copied.len());
                let mut runner_captured = Vec::with_capacity(captured.len());
                for bucket in order {
                    if copied.contains(&bucket) {
                        let plan = graphs.plan_retarget(number, &bucket, &sources.replaced)?;
                        runner_retargets.push(((index, bucket), plan));
                    } else {
                        runner_captured.push(bucket);
                    }
                }
                Ok((runner_captured, runner_retargets))
            })();
            let (order, runner_retargets) = match begun {
                Ok(built) => built,
                Err(error) => {
                    for earlier in &self.runners[..=index] {
                        if let Err(error) = earlier.graphs().rollback(number) {
                            tracing::debug!(
                                %error,
                                generation = number,
                                "a refused preparation left nothing to end"
                            );
                        }
                    }
                    return Err(error);
                }
            };
            let runner_total = runner_retargets.len() + order.len();
            if runner_total > 0 {
                let active = runner_retargets
                    .iter()
                    .filter(|((_, b), _)| uses.get(b).copied().unwrap_or(0) > 0)
                    .count()
                    + order
                        .iter()
                        .filter(|b| uses.get(*b).copied().unwrap_or(0) > 0)
                        .count();
                foreground += active
                    .clamp(1, crate::runner::buckets::HOT_UPDATE_CAP)
                    .min(runner_total);
            }
            copies.push(runner_retargets.len());
            retargets.extend(runner_retargets);
            buckets.extend(order.into_iter().map(|bucket| {
                let launches = held.remove(&bucket);
                ((index, bucket), launches, false)
            }));
        }

        tracing::info!(
            device = ?self.device,
            generation = number,
            copied = ?copies,
            captured = buckets.len(),
            foreground,
            "a generation of other kernel sources queued background graph retargets"
        );
        if let Err(error) = self.hand_with_retargets(
            Arc::clone(next),
            Some(serving),
            buckets,
            retargets,
            (capture::Instances::new(), BTreeMap::new(), false),
            (foreground, false, true),
        ) {
            self.readiness.forget(number);
            for runner in &self.runners {
                if let Err(rollback_err) = runner.graphs().rollback(number) {
                    tracing::debug!(
                        %rollback_err,
                        generation = number,
                        "a refused source preparation left nothing to end"
                    );
                }
            }
            return Err(error);
        }
        self.kernels.insert(number, Arc::clone(next));
        Ok(())
    }

    /// Begins `next` on runner `index` ([`Thread::prepare`]): returns the buckets to capture,
    /// any ABI-compatible `Graph::with_functions` retarget plans, optional shaped/model forward
    /// instances for the capture thread, and `(hot_captures, hot_retargets)` foreground counts.
    fn prepare_runner(
        &mut self,
        index: usize,
        next: &Arc<Generation>,
        reshape: Option<&Reshape>,
        remodel: Option<(&crate::runner::model::Model, Option<Profiled>)>,
        recapture: bool,
    ) -> Result<PreparedRunner> {
        let number = next.number();
        let rank = self.rank;
        let ranks = self.watermark.ranks();
        let runner = self
            .runners
            .get_mut(index)
            .ok_or_else(|| Error::Invariant(format!("the worker holds no runner {index}")))?;

        // A runner the generation's model concerns computes the generation with it, in its own
        // graphs: changed buckets with identical fingerprints/copies and ABI-compatible cubin
        // replacements use zero-recapture `Graph::with_functions` retargeting; remaining changed
        // buckets are captured again over the instances that profiled them.
        if let Some((model, Some(profiled))) = remodel {
            if !runner.prepare_model(number, model)? {
                return Err(Error::Invariant(format!(
                    "runner {index} was profiled with the generation's model and does not \
                     compute with it"
                )));
            }
            let graphs = runner.graphs();
            // Reconcile the candidate profile against the runner's live serving graphs right at
            // the `Steady -> Preparing` transition rather than a snapshot taken during
            // `Worker::profile`, so any cold bucket captured on demand between profiling and
            // preparing is recaptured or retargeted instead of silently keeping its old graph.
            let live_held: BTreeMap<Bucket, crate::runner::graphs::Launches> = graphs
                .held()
                .into_iter()
                .map(|(bucket, launches, _)| (bucket, launches))
                .collect();
            let (mut changed, mut retarget_maps) = profiled.diff_held(&live_held);

            // Evict unused (`uses == 0`) graphs only when they genuinely require full recapture:
            // unchanged buckets and ABI-compatible `Graph::with_functions` retargets stay warm and
            // instantiated across generation switches (e.g., PD <-> unified transitions).
            let needs_recapture: BTreeSet<Bucket> = changed
                .keys()
                .filter(|bucket| {
                    recapture
                        || !retarget_maps.get(*bucket).is_some_and(|replaced| {
                            matches!(
                                graphs.retargets(bucket, next, replaced),
                                Ok(Retargeted::Nodes(_))
                            )
                        })
                })
                .cloned()
                .collect();
            if !needs_recapture.is_empty() {
                let evicted =
                    graphs.evict_unused_matching(|bucket| needs_recapture.contains(bucket));
                for bucket in &evicted {
                    changed.remove(bucket);
                    retarget_maps.remove(bucket);
                }
            }
            let uses = graphs.uses_snapshot();
            let order = graphs.prepare(changed.keys().cloned().collect(), Arc::clone(next))?;
            let mut sent = Vec::new();
            let mut retargets = Vec::new();
            for bucket in order {
                if !recapture
                    && let Some(replaced) = retarget_maps.get(&bucket)
                    && matches!(
                        graphs.retargets(&bucket, next, replaced),
                        Ok(Retargeted::Nodes(_))
                    )
                    && let Ok(plan) = graphs.plan_retarget(number, &bucket, replaced)
                {
                    changed.remove(&bucket);
                    retargets.push(((index, bucket), plan));
                    continue;
                }
                let held = changed.remove(&bucket);
                sent.push(((index, bucket), held, true));
            }
            let unserved_sent = sent.iter().filter(|(_, held, _)| held.is_none()).count();
            let active_sent = sent
                .iter()
                .filter(|((_, b), _, _)| uses.get(b).copied().unwrap_or(0) > 0)
                .count();
            let hot_sent = if sent.is_empty() {
                0
            } else {
                unserved_sent
                    .max(active_sent.clamp(1, crate::runner::buckets::HOT_UPDATE_CAP))
                    .min(sent.len())
            };
            let active_retargets = retargets
                .iter()
                .filter(|((_, b), _)| uses.get(b).copied().unwrap_or(0) > 0)
                .count();
            let hot_retargets = if retargets.is_empty() {
                0
            } else {
                active_retargets
                    .clamp(1, crate::runner::buckets::HOT_UPDATE_CAP)
                    .min(retargets.len())
            };
            return Ok((
                sent,
                retargets,
                Some(profiled.instances),
                (hot_sent, hot_retargets),
            ));
        }

        let region = reshape.map(|reshape| reshape.regions.get(index).cloned().unwrap_or_default());
        let shaped = match (reshape, region) {
            (Some(reshape), Some(region)) => runner.reshape(
                number,
                (&reshape.options, reshape.model.as_ref()),
                Arc::clone(next),
                region,
            )?,
            _ => false,
        };
        if !shaped {
            // Drop un-launched startup buckets while actively serving so live generation updates
            // only recapture active buckets; evicted buckets capture on demand if ever needed.
            let graphs = runner.graphs();
            let _ = graphs.evict_unused();
            let uses = graphs.uses_snapshot();
            let mut held: BTreeMap<Bucket, crate::runner::graphs::Launches> = graphs
                .held()
                .into_iter()
                .map(|(bucket, launches, _)| (bucket, launches))
                .collect();
            let captured: Vec<Bucket> = runner
                .buckets()
                .into_iter()
                .filter(|bucket| held.contains_key(bucket))
                .collect();
            let order = graphs.prepare(captured, Arc::clone(next))?;
            let active = order
                .iter()
                .filter(|bucket| uses.get(*bucket).copied().unwrap_or(0) > 0)
                .count();
            let hot_sent = if order.is_empty() {
                0
            } else {
                active
                    .clamp(1, crate::runner::buckets::HOT_UPDATE_CAP)
                    .min(order.len())
            };
            let sent = order
                .into_iter()
                .map(|bucket| {
                    let launches = held.remove(&bucket);
                    ((index, bucket), launches, false)
                })
                .collect();
            return Ok((sent, Vec::new(), None, (hot_sent, 0)));
        }

        // The serving graphs hold the generation beside their own until the switch to the shape;
        // the shape's graphs adopt the profiles already measured by `Worker::measure` so capture
        // skips redundant meta-forward examinations, and only the compact hot set blocks `Prepared`
        // and `Switch` while cold buckets continue in the background.
        let uses = runner.graphs().uses_snapshot();
        runner.graphs().prepare_shape(Arc::clone(next))?;
        let (_, graphs) = runner
            .reshaped()
            .ok_or(Error::State("a runner that reshaped holds no shape"))?;
        let adopted_profiles = reshape
            .and_then(|reshape| reshape.profiles.get(index))
            .and_then(Option::as_ref);
        if let Some(profiles) = adopted_profiles {
            graphs.adopt_profiles(profiles);
        }
        let capture = runner.reshaped_capturer(graphs.beside()?)?;
        // The shape's graphs hold the planning region its measure sized (`Graphs::over`).
        let all_buckets = capture.buckets();
        let planning = runner.reshaped_capturer(graphs.planning(&all_buckets)?)?;
        let (ordered, hot_count) =
            crate::runner::buckets::order_for_update(&all_buckets, &uses, rank, ranks, true);
        let examined = adopted_profiles.is_some();
        let sent = ordered
            .into_iter()
            .map(|bucket| ((index, bucket), None, examined))
            .collect();
        Ok((sent, Vec::new(), Some((capture, planning)), (hot_count, 0)))
    }

    fn hand_with_retargets(
        &mut self,
        kernels: Arc<Generation>,
        serving: Option<Arc<Generation>>,
        buckets: Vec<capture::Handed>,
        retargets: Vec<(Key, crate::runner::graphs::RetargetPlan)>,
        (instances, extra_capturers, recapture): CaptureExtras,
        (foreground, force_replan, co_resident): (usize, bool, bool),
    ) -> Result<()> {
        let number = kernels.number();
        let cancelled = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let order: Vec<Key> = retargets
            .iter()
            .map(|(key, _)| key.clone())
            .chain(buckets.iter().map(|(key, _, _)| key.clone()))
            .collect();
        let fresh = if retargets.is_empty() {
            buckets
                .iter()
                .take_while(|(_, held, _)| held.is_none())
                .count()
        } else {
            0
        };
        let foreground = foreground.min(order.len());
        self.readiness.begin(number, order, fresh, foreground);

        // The serving generation's resident set: every bucket whose serving graph is
        // instantiated. Only these buckets are pre-instantiated beside serving; cold uninstantiated
        // buckets stay uninstantiated until first replay.
        let resident: BTreeMap<Key, u64> = self
            .runners
            .iter()
            .enumerate()
            .flat_map(|(index, runner)| {
                runner
                    .graphs()
                    .resident()
                    .into_iter()
                    .map(move |(bucket, bytes)| ((index, bucket), bytes))
            })
            .collect();

        self.capturer()?.submit(Work {
            kernels,
            serving,
            buckets,
            retargets,
            instances,
            promoted_runners: BTreeSet::new(),
            extra_capturers,
            recapture,
            force_replan,
            resident,
            cancelled,
            idle_only: false,
            co_resident,
        })
    }

    /// Installs what the capture thread stashed for `key` of generation `number` after
    /// `CaptureCoordinator::take_for_install` approves it, and states the bucket ready. A failed
    /// capture fails the generation's readiness; a result of a cancelled generation or one already
    /// installed on demand is skipped.
    fn captured(&mut self, number: u64, key: Key) -> Result<()> {
        let (index, bucket) = key.clone();
        let graph = match self.readiness.take_for_install(number, &key) {
            Ok(Some(graph)) => graph,
            Ok(None) => return Ok(()),
            Err(error) => {
                tracing::warn!(
                    device = ?self.device,
                    runner = index,
                    %bucket,
                    generation = number,
                    %error,
                    "a bucket's capture failed; the generation is not ready"
                );
                return Err(error);
            }
        };

        let installed = self
            .runners
            .get(index)
            .ok_or_else(|| Error::Invariant(format!("the capture thread names runner {index}")))
            .and_then(|runner| match runner.reshaped() {
                Some((shaped, graphs)) if shaped == number => {
                    graphs.install(&bucket, number, graph)
                }
                _ => runner.graphs().install(&bucket, number, graph),
            });
        match installed {
            Ok(()) => {
                self.readiness.ready(number, key);
                Ok(())
            }
            Err(error) => {
                tracing::warn!(
                    device = ?self.device,
                    runner = index,
                    %bucket,
                    generation = number,
                    %error,
                    "a bucket's capture failed; the generation is not ready"
                );
                self.readiness.fail(number, error.to_string());
                Err(error)
            }
        }
    }

    /// Switches the buckets of `keys` to the prepared generation `number` ahead of the others,
    /// each on its runner, validating every runner before mutating any so a failure never leaves
    /// a partial cross-runner switch.
    fn switch_buckets(&mut self, number: u64, keys: &[Key]) -> Result<()> {
        let mut per_runner: Vec<(usize, Vec<Bucket>)> = Vec::new();
        for (index, runner) in self.runners.iter().enumerate() {
            let buckets: Vec<Bucket> = keys
                .iter()
                .filter(|(of, _)| *of == index)
                .map(|(_, bucket)| bucket.clone())
                .collect();
            if buckets.is_empty() {
                continue;
            }
            let graphs = runner.graphs();
            if !graphs.is_rollbackable(number) {
                return Err(Error::Invariant(format!(
                    "generation {number} is neither being prepared nor on trial on runner \
                     {index}: generation {} serves",
                    graphs.generation()
                )));
            }
            let pending = graphs.pending();
            if let Some(bucket) = buckets.iter().find(|bucket| pending.contains(bucket)) {
                return Err(Error::Invariant(format!(
                    "bucket {bucket} of runner {index} switches to generation {number} before its \
                     capture was installed"
                )));
            }
            per_runner.push((index, buckets));
        }

        for (index, buckets) in per_runner {
            self.runners[index]
                .graphs()
                .switch_buckets(number, &buckets)?;
        }
        Ok(())
    }

    /// Switches every runner to the prepared generation `number` whole. A runner's buckets whose
    /// captures are still to be installed, or that every rank has not switched ahead, are held:
    /// the kept generation serves them until they switch ([`Thread::switch_buckets`]), their
    /// captures going on. A runner that computes the generation with another model serves it from
    /// here on.
    ///
    /// If any runner fails mid-switch, trial write-protection and runner switches already applied
    /// are compensated in reverse order so the worker never remains in a split generation state.
    fn switch(&mut self, number: u64) -> Result<()> {
        // A shape switches whole: every bucket of it is captured before the switch, which the
        // engine waits for, so the shape's graphs serve every batch from here on.
        for (index, runner) in self.runners.iter().enumerate() {
            let pending = match runner.reshaped() {
                Some((shaped, graphs)) if shaped == number => graphs.pending(),
                _ => Vec::new(),
            };
            if let Some(bucket) = pending.first() {
                return Err(Error::Invariant(format!(
                    "generation {number} is not prepared: bucket {bucket} of runner {index}'s \
                     shape is still to be captured"
                )));
            }
        }

        // Arm KV-cache trial write-protection BEFORE switching runners so the first trial batch
        // cannot overwrite committed KV/state (`"always"` blocks trial publication). Track every
        // side effect per runner so any mid-loop failure cleanly compensates prior runners.
        let mut applied: Vec<(usize, bool, bool, bool)> = Vec::with_capacity(self.runners.len());
        for index in 0..self.runners.len() {
            let runner = &mut self.runners[index];
            let step = (|| -> Result<(bool, bool, bool)> {
                runner.begin_trial_protection(number)?;
                let reshaped = runner
                    .reshaped()
                    .is_some_and(|(shaped, _)| shaped == number);
                if reshaped {
                    if let Err(error) = runner.switch_shape(number) {
                        let _ = runner.rollback_trial_protection(number);
                        return Err(error);
                    }
                    Ok((true, false, false))
                } else {
                    if let Err(error) = runner.graphs().switch(number) {
                        let _ = runner.rollback_trial_protection(number);
                        return Err(error);
                    }
                    if let Err(error) = runner.switch_model(number) {
                        let _ = runner.graphs().rollback(number);
                        let _ = runner.rollback_trial_protection(number);
                        return Err(error);
                    }
                    Ok((false, true, true))
                }
            })();
            match step {
                Ok((reshaped, switched_graphs, switched_model)) => {
                    applied.push((index, reshaped, switched_graphs, switched_model));
                }
                Err(error) => {
                    for (prev, reshaped, switched_graphs, switched_model) in
                        applied.into_iter().rev()
                    {
                        let earlier = &mut self.runners[prev];
                        if switched_model {
                            earlier.rollback_model(number);
                        }
                        if reshaped {
                            let _ = earlier.rollback_shape(number);
                        } else if switched_graphs {
                            let _ = earlier.graphs().rollback(number);
                        }
                        let _ = earlier.rollback_trial_protection(number);
                    }
                    return Err(error);
                }
            }
        }
        Ok(())
    }

    /// Commits the trial of generation `number` on every runner, converges worker metadata, and
    /// hands capture-instance promotion/renewal and superseded model/shape teardown off to the
    /// capture thread so the serving worker thread immediately resumes batches.
    ///
    /// Returns `Ok(true)` when `submission` was detached for asynchronous completion on the
    /// capture thread, or `Ok(false)` when no renewal or teardown was required.
    fn commit(&mut self, number: u64, submission: &Arc<SubmissionState>) -> Result<bool> {
        let mut committed = Ok(());
        let mut renew = Vec::new();
        let mut kept_models = Vec::new();
        for index in 0..self.runners.len() {
            match self.commit_runner(index, number) {
                Ok((needs_renew, kept)) => {
                    if needs_renew {
                        renew.push(index);
                    }
                    if let Some(model) = kept {
                        kept_models.push(model);
                    }
                }
                Err(error) => {
                    if committed.is_ok() {
                        committed = Err(error);
                    }
                }
            }
        }

        // Converge worker metadata as soon as runners committed their graphs/shapes so a later
        // capture-thread renewal failure can never leak superseded generations or readiness entries.
        if committed.is_ok() {
            self.kernels.retain(|held, _| *held >= number);
            self.readiness.forget(number);
        }
        self.queue.set_functions(self.served_functions());

        let mut actions = Vec::with_capacity(renew.len());
        for index in renew {
            let built = (|| -> Result<capture::RenewAction> {
                let runner = self.runners.get(index).ok_or_else(|| {
                    Error::Invariant(format!("the worker holds no runner {index}"))
                })?;
                let graphs = runner.graphs();
                if self.readiness.has_trial_instance(number, index) {
                    Ok(capture::RenewAction::Promote {
                        runner: index,
                        serving: graphs.kernels(),
                        profiles: graphs.profiles(),
                    })
                } else {
                    let pair = (
                        runner.capturer(graphs.beside()?)?,
                        runner.capturer(super::planning(runner.as_ref())?)?,
                    );
                    Ok(capture::RenewAction::Install {
                        runner: index,
                        pair,
                    })
                }
            })();
            match built {
                Ok(action) => actions.push(action),
                Err(error) => {
                    if committed.is_ok() {
                        committed = Err(error);
                    }
                }
            }
        }

        if actions.is_empty() && kept_models.is_empty() {
            return committed.map(|()| false);
        }

        let capturer = match self.capturer() {
            Ok(capturer) => capturer,
            Err(error) => {
                crate::reaper::reap(kept_models);
                return match committed {
                    Err(prior) => Err(prior),
                    Ok(()) => Err(error),
                };
            }
        };
        let in_flight = self.queue.take_in_flight();
        let completion = capture::CommitCompletion::new(Arc::clone(submission), in_flight);
        capturer.finish_commit(number, actions, kept_models, committed.err(), completion);
        Ok(true)
    }

    /// The function names the runners' serving shapes serve, in the runners' order.
    fn served_functions(&self) -> Vec<String> {
        self.runners
            .iter()
            .flat_map(|runner| runner.functions().iter().cloned())
            .collect()
    }

    /// Commits generation `number` on runner `index` ([`Thread::commit`]), returning whether the
    /// capture thread must renew its forward instances for this runner and any superseded model
    /// or shape handle to drop off the serving worker thread.
    fn commit_runner(
        &mut self,
        index: usize,
        number: u64,
    ) -> Result<(bool, Option<Box<dyn std::any::Any + Send>>)> {
        let runner = self
            .runners
            .get_mut(index)
            .ok_or_else(|| Error::Invariant(format!("the worker holds no runner {index}")))?;
        // Complete fallible trial write-protection commit before irreversibly dropping the kept
        // shape/generation so a refusal leaves the kept generation intact for rollback.
        runner.commit_trial_protection(number)?;
        let (reshaped, kept_shape) = runner.take_committed_shape(number)?;
        if reshaped {
            return Ok((true, kept_shape));
        }
        runner.graphs().commit(number)?;
        Ok(runner.take_committed_model(number))
    }

    /// Rolls generation `number` back on every runner: the capture thread examines no further
    /// bucket of it, and its readiness fails.
    fn rollback(&mut self, number: u64) -> Result<()> {
        // A preparation that a runner refused left nothing of the generation here, and the
        // engine rolls a failed update back on every device alike.
        if !self.kernels.contains_key(&number) {
            return Ok(());
        }
        // Only retire and drain `number` on the capture thread when at least one runner has an
        // uncommitted update (preparing or trial) for `number`. A rollback targeting an already
        // committed steady generation is refused by the runners below without retiring it.
        let rollbackable = self.runners.iter().any(|runner| {
            runner
                .reshaped()
                .is_some_and(|(shaped, _)| shaped == number)
                || runner.graphs().is_rollbackable(number)
        });
        let mut rolled_back = Ok(());
        if rollbackable {
            // Cancel, retire, and drain any background work and stashed graphs of `number` on the
            // capture thread through `CaptureCoordinator` so all region leases held by rolled-back
            // `Work::instances` drop before `WeightBinding::release_regions(number)`. Never ignore
            // a drain failure: surface it so callers do not release regions prematurely.
            if let Err(error) = self
                .capturer()
                .and_then(|capturer| capturer.cancel_and_drain(number))
            {
                tracing::error!(
                    device = ?self.device,
                    generation = number,
                    %error,
                    "failed to drain capture thread during generation rollback"
                );
                rolled_back = Err(error);
            }
            self.readiness
                .fail(number, format!("generation {number} was rolled back"));
        }

        // A runner that switched to the generation's shape serves the kept one again; one that
        // prepared a shape gives it back, and its serving graphs end the generation beside them.
        // Always release trial write-protection even if shape/graph rollback failed.
        for runner in &mut self.runners {
            runner.rollback_model(number);
            let graphs_rolled = runner
                .rollback_shape(number)
                .and_then(|served| match served {
                    true => Ok(()),
                    false => runner.graphs().rollback(number),
                });
            let protection_rolled = runner.rollback_trial_protection(number);
            if rolled_back.is_ok() {
                rolled_back = graphs_rolled.and(protection_rolled);
            }
        }

        // The generation's kernels go with its graphs, unless it is the one that still serves:
        // a rollback the graphs refused.
        let serves = self
            .runners
            .iter()
            .any(|runner| runner.graphs().generation() == number);
        if !serves {
            self.kernels.remove(&number);
            self.readiness.forget(number);
        }
        self.queue.set_functions(self.served_functions());
        rolled_back
    }

    /// The generation the runners serve whole; a worker of no runner serves the one it started
    /// with. Refuses with [`Error::Invariant`] if runners disagree on their serving generation.
    fn serving(&self) -> Result<Arc<Generation>> {
        let number = match self.runners.first() {
            Some(first) => {
                let expected = first.graphs().generation();
                for (index, runner) in self.runners.iter().enumerate().skip(1) {
                    let actual = runner.graphs().generation();
                    if actual != expected {
                        return Err(Error::Invariant(format!(
                            "worker runners are split across generations: runner 0 serves \
                             {expected}, runner {index} serves {actual}"
                        )));
                    }
                }
                expected
            }
            None => self
                .kernels
                .keys()
                .next()
                .copied()
                .ok_or(Error::State("the worker holds no generation"))?,
        };
        self.kernels.get(&number).cloned().ok_or(Error::State(
            "the worker holds no generation of what its runners serve",
        ))
    }

    /// Observes that the device passed everything the rank issued: a point on every stream of
    /// the device the process created ([`platform::quiesce`]), which covers every forward, table
    /// write and copy of the runners; then the pending copies of every move carried with a batch
    /// that has not ended, whose leases return. What a job that needs nothing in flight on the
    /// device starts with, and what a failed job's end is observed by.
    ///
    /// # Errors
    ///
    /// A device fault: whether the work ended is unknown then, and nothing is stated ended; the
    /// moves' pending work stays with its batches, and what it holds is never released before
    /// its points are observed.
    fn quiesce(&mut self) -> Result<Event<Completed>> {
        if let Some(device) = self.device {
            platform::quiesce(device)?;
        }
        let mut pending = Event::empty();
        for carried in self.moved.values_mut() {
            for move_copy in std::mem::take(&mut carried.copies) {
                pending.join(move_copy);
            }
        }
        Ok(pending.wait()?)
    }

    /// Reads the device's context for a sticky error, keeps the first one found and settles the
    /// device's fault with it, telling the fault's subscribers.
    fn check_sticky(&mut self) {
        let Some(device) = self.device else {
            return;
        };

        match platform::PrimaryContext::retain(device).and_then(|context| context.sticky_error()) {
            Ok(Some(sticky)) => {
                tracing::error!(
                    device = device.0,
                    %sticky,
                    "the device's context has a sticky error; no further job is issued"
                );
                let subscribers = self
                    .fault
                    .settle(Status::Failed(Arc::new(sticky.clone())))
                    .unwrap_or_default();
                self.sticky = Some(sticky);
                self.close_launch_barriers();
                for wake in subscribers {
                    wake();
                }
            }
            Ok(None) => {}
            Err(error) => {
                tracing::warn!(
                    device = device.0,
                    %error,
                    "failed to query device context for sticky error"
                );
            }
        }
    }

    /// Aborts any pending collective launch barrier entry on every runner after a failed turn.
    fn abort_launch_step(&self, batch_step: Option<u64>) {
        for runner in &self.runners {
            runner.graphs().abort_pending_launch(batch_step);
        }
    }

    /// Permanently closes every runner's collective launch barriers so peer ranks cannot hang
    /// after a sticky error or worker shutdown.
    fn close_launch_barriers(&self) {
        for runner in &self.runners {
            for barrier in runner.graphs().all_launch_barriers() {
                barrier.close();
            }
        }
    }

    /// The runner that serves `function`.
    fn runner_of(&self, function: &str) -> Result<usize> {
        self.runners
            .iter()
            .position(|runner| runner.functions().iter().any(|served| served == function))
            .ok_or_else(|| {
                Error::Invariant(format!(
                    "no runner of this worker serves function {function:?}"
                ))
            })
    }
}

impl Drop for Thread {
    fn drop(&mut self) {
        // Dynamically closes every current runner's collective launch barriers on panic/unwind so
        // peer ranks waiting on barriers added after startup (e.g. reshape/remodel) wake promptly.
        self.close_launch_barriers();
    }
}

#[cfg(test)]
mod tests {
    use std::borrow::Cow;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::time::{Duration, Instant};

    use platform::DeviceId;
    use proto::request::RequestId;
    use storage::runtime::GroupId;

    use super::{HEAVY_STEP_MIN_TOKENS, HeavyStepRelease, HeavyStepSlot, is_heavy_gpu_step};
    use crate::batch::{BatchId, Columns, ScheduleOutput, Shape, StepMode};

    fn batch_with(mode: StepMode, tokens: u32, with_request: bool) -> ScheduleOutput {
        ScheduleOutput {
            id: BatchId(1),
            group: GroupId(0),
            function: Cow::Borrowed("step"),
            kernels: 0,
            schedule: 0,
            revision: 0,
            copy_budget: 0,
            shape: Shape::step("step", mode, 1, tokens),
            requests: if with_request {
                vec![RequestId(1)]
            } else {
                Vec::new()
            },
            columns: Columns::default(),
            media: Vec::new(),
            new_slots: Vec::new(),
        }
    }

    #[test]
    fn heavy_gpu_step_classifies_prefill_decode_and_host_batches() {
        assert!(!is_heavy_gpu_step(&batch_with(
            StepMode::PrefillGreedy,
            8192,
            false
        )));
        assert!(!is_heavy_gpu_step(&batch_with(StepMode::Host, 8192, true)));
        assert!(!is_heavy_gpu_step(&batch_with(
            StepMode::HostDealt,
            8192,
            true
        )));
        assert!(!is_heavy_gpu_step(&batch_with(
            StepMode::DecodeGreedy,
            64,
            true
        )));
        assert!(!is_heavy_gpu_step(&batch_with(
            StepMode::DecodeSampled,
            1024,
            true
        )));
        assert!(!is_heavy_gpu_step(&batch_with(
            StepMode::PrefillGreedy,
            HEAVY_STEP_MIN_TOKENS - 1,
            true
        )));
        assert!(is_heavy_gpu_step(&batch_with(
            StepMode::PrefillGreedy,
            HEAVY_STEP_MIN_TOKENS,
            true
        )));
        assert!(is_heavy_gpu_step(&batch_with(
            StepMode::PrefillWrite,
            4096,
            true
        )));
        assert!(is_heavy_gpu_step(&batch_with(
            StepMode::PrefillOutput,
            8192,
            true
        )));
        assert!(is_heavy_gpu_step(&batch_with(
            StepMode::PrefillScored,
            1024,
            true
        )));
    }

    #[test]
    fn heavy_step_slot_handles_normal_early_and_uninvoked_raii_release() {
        // 1. Normal flow: arm after start, background thread defers, lander invokes release.
        let dev1 = DeviceId(56);
        let slot1 = Arc::new(HeavyStepSlot::new());
        let rel1 = HeavyStepRelease(Arc::clone(&slot1));
        slot1.arm(dev1);

        let (entered_tx, entered_rx) = std::sync::mpsc::channel::<()>();
        let woke = Arc::new(AtomicBool::new(false));
        let woke_bg = Arc::clone(&woke);
        let bg = std::thread::spawn(move || {
            entered_tx.send(()).unwrap();
            platform::driver_gate::wait_heavy_step_idle(dev1);
            woke_bg.store(true, Ordering::Release);
        });
        entered_rx.recv().unwrap();
        for _ in 0..64 {
            std::thread::yield_now();
        }
        assert!(!woke.load(Ordering::Acquire));

        let release_at = Instant::now();
        let lander = std::thread::spawn(move || {
            rel1.0.release();
            // Idempotent second release (and subsequent Drop) must not underflow.
            rel1.0.release();
        });
        lander.join().unwrap();
        bg.join().unwrap();
        assert!(woke.load(Ordering::Acquire));
        assert!(release_at.elapsed() < Duration::from_millis(200));

        // 2. Fast-completion race: lander calls release BEFORE worker calls arm().
        let dev2 = DeviceId(57);
        let slot2 = Arc::new(HeavyStepSlot::new());
        slot2.release();
        slot2.arm(dev2);
        let t2 = Instant::now();
        let check2 = std::thread::spawn(move || {
            platform::driver_gate::wait_heavy_step_idle(dev2);
        });
        check2.join().unwrap();
        assert!(
            t2.elapsed() < Duration::from_millis(50),
            "early-released HeavyStepSlot must not arm a leaked HeavyStepGuard"
        );

        // 3. Uninvoked waker drop: dropping HeavyStepRelease without calling release() wakes waiter.
        let dev3 = DeviceId(58);
        let slot3 = Arc::new(HeavyStepSlot::new());
        let rel3 = HeavyStepRelease(Arc::clone(&slot3));
        slot3.arm(dev3);
        let (entered3_tx, entered3_rx) = std::sync::mpsc::channel::<()>();
        let woke3 = Arc::new(AtomicBool::new(false));
        let woke3_bg = Arc::clone(&woke3);
        let bg3 = std::thread::spawn(move || {
            entered3_tx.send(()).unwrap();
            platform::driver_gate::wait_heavy_step_idle(dev3);
            woke3_bg.store(true, Ordering::Release);
        });
        entered3_rx.recv().unwrap();
        for _ in 0..64 {
            std::thread::yield_now();
        }
        assert!(!woke3.load(Ordering::Acquire));
        let drop_at = Instant::now();
        drop(rel3);
        bg3.join().unwrap();
        assert!(woke3.load(Ordering::Acquire));
        assert!(drop_at.elapsed() < Duration::from_millis(200));
    }
}
