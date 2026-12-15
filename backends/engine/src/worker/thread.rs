//! The worker thread loop and job execution state.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::ops::ControlFlow;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use hlse_core::executor::Rank;
use ops::Generation;
use platform::cupti::blocking::{Calls, Watched};
use platform::{Completed, DeviceId, Event, Pending, Quiet};
use storage::runtime::{Request, RequestId};

use super::capture::{self, Capturer, Key, Readiness, Work};
use super::completion::{Status, SubmissionState, Waker, add_stamp};
use super::queue::{Entry, ParkKey, Progress, Queue};
use super::{
    COUNT_PERIOD, Change, ControlOperation, Counters, Error, Fault, Job, PassGate, PassGuard,
    Profiled, Reshape, Result, Started, Watermark, alone, empty, forwards,
};
use crate::batch::{BatchOutput, ErrorCode, ScheduleOutput};
use crate::profiling;
use crate::runner::Runner;
use crate::runner::buckets::Bucket;
use crate::runner::graphs::{InstantiatedGraph, Retargeted};
use crate::storage::pool::{BlockCopy, NumericalFaultContext, PageTable};
use platform::Background;

/// Step-sequence window retained for cold-path `NumericalFault` correlation: covers the faulted
/// batch and the overlapping in-flight pipeline predecessor (2-step pipelining depth).
const FAULT_WINDOW_STEPS: u64 = 2;

/// Pending single-shot forensic snapshot captured when a completed batch observes
/// [`ErrorCode::NumericalFault`], executed on the cold path right after `Thread::turn` returns
/// where `&Background` is in scope and before `Queue::complete` releases the faulted slots.
struct PendingNumericalFault {
    batch: u64,
    sequence: u64,
    runner: usize,
    function: String,
    slots: Vec<u32>,
}

/// The retarget plans of a generation's modules, each by the key of the module it replaces.
type Retargets = Vec<(Key, crate::runner::graphs::RetargetPlan)>;

/// Result of preparing one runner for a generation: pre-plan tiers, buckets to capture, retarget
/// plans, optional capture/planning instances, and foreground counts.
struct PreparedRunner {
    preplans: Vec<Key>,
    sent: Vec<capture::Handed>,
    retargets: Retargets,
    instances: Option<capture::Pair>,
    hot_sent: usize,
    hot_retargets: usize,
}

/// What a batch's time on the device depends on, as far as the rank sees it: the runner that
/// serves it, and the tokens and requests it holds.
fn step_shape(runner: usize, batch: &ScheduleOutput) -> (usize, usize, usize) {
    (runner, batch.columns.tokens(), batch.requests.len())
}

/// Computes the rank-sharded representative native-plan tiers (`plan_tier_buckets`) for runner
/// `index` so peer ranks tune disjoint stripes concurrently before switching.
fn sharded_preplans(index: usize, buckets: &[Bucket], rank: usize, ranks: usize) -> Vec<Key> {
    let tiers = crate::runner::buckets::plan_tier_buckets(buckets);
    crate::runner::buckets::rank_sharded_order(&tiers, rank, ranks)
        .into_iter()
        .map(|bucket| (index, bucket))
        .collect()
}

/// Off-worker completion task for a [`Job::Stamp`] whose state-ring settle event is still in
/// flight on the device stream.
struct StampLanding {
    id: u64,
    settled: Event<Pending>,
    outcome: Arc<Mutex<Option<Result<()>>>>,
    queue: Arc<Queue>,
}

/// The block copies a batch started, for the rank's copy lander to observe ([`Thread::copy_lander`]):
/// the number of the batch they started with, which names the set, any immediate pending device
/// work, and any off-thread host-tier submission tasks to run before observing completion.
struct CopyLanding {
    set: u64,
    copied: Event<Pending>,
    deferred: Vec<crate::runner::DeferredCopy>,
    timing: Arc<profiling::copies::CopyTiming>,
    ends: Arc<CopyEnds>,
    queue: Arc<Queue>,
}

impl CopyLanding {
    /// Submits any deferred host-tier copies off `hlse.worker.execute`, waits until the device
    /// ran the set's copies, folds the completed copy timing into the rank's [`CopyTiming`],
    /// publishes its end, and resumes every job parked for it.
    fn land(mut self) {
        let mut ok = true;
        let mut timed = Vec::new();
        for submit in self.deferred {
            match submit(&self.timing, &mut timed) {
                Ok(pending) => self.copied.join(pending),
                Err(error) => {
                    tracing::warn!(
                        set = self.set,
                        %error,
                        "deferred host-tier block copies could not be issued; the set is reported \
                         failed"
                    );
                    ok = false;
                }
            }
        }
        // Fold elapsed device time strictly before publishing completion so any `Job::Copied`
        // stamp awakened by `ends.publish` observes the completed copy time immediately.
        match (ok, self.copied.wait()) {
            (true, Ok(completed)) => self.timing.complete_after(timed, &completed),
            (false, Ok(_)) => self.timing.complete_on_error(timed),
            (_, Err(error)) => {
                tracing::error!(
                    set = self.set,
                    %error,
                    "the block copies that started with a batch did not end on the device; they \
                     are reported failed"
                );
                ok = false;
                self.timing.complete_on_error(timed);
            }
        }
        for id in self.ends.publish(self.set, ok) {
            self.queue.resume(ParkKey::Copies(id));
        }
    }
}

/// The end of the rank's block copies, published under the number of the batch each set started
/// with ("Copies" in the module documentation of [`crate::worker`]): by the copy lander once it
/// observed the set's pending work, or by the worker as it starts a set that issued nothing on a
/// device.
#[derive(Default)]
struct CopyEnds(Mutex<Ends>);

#[derive(Default)]
struct Ends {
    /// The sets that ended, each with whether the device ran its copies, until their last
    /// `Finish` was applied.
    ended: BTreeMap<u64, bool>,
    /// The jobs parked until sets ended: the sets each still waits for, and its
    /// [`ParkKey::Copies`].
    waiting: Vec<(Vec<u64>, u64)>,
}

impl CopyEnds {
    /// The set started with batch `set` ended, `ok` when the device ran its copies. Returns the
    /// keys of the parked jobs that waited for it and for no other set.
    fn publish(&self, set: u64, ok: bool) -> Vec<u64> {
        let mut ends = service::lock(&self.0);
        ends.ended.insert(set, ok);

        let mut resumed = Vec::new();
        ends.waiting.retain_mut(|(sets, id)| {
            sets.retain(|needed| *needed != set);
            let ready = sets.is_empty();
            if ready {
                resumed.push(*id);
            }
            !ready
        });
        resumed
    }

    /// Whether every set of `sets` ended; when one has not, the job parked under `id` is resumed
    /// once all have. Checked and registered under one lock with [`CopyEnds::publish`], so no end
    /// falls between the two.
    fn ended_or_wait(&self, sets: &BTreeSet<u64>, id: u64) -> bool {
        let mut ends = service::lock(&self.0);
        let missing: Vec<u64> = sets
            .iter()
            .copied()
            .filter(|set| !ends.ended.contains_key(set))
            .collect();
        if missing.is_empty() {
            return true;
        }
        ends.waiting.push((missing, id));
        false
    }

    /// Whether the device failed to run the copies of the ended set `set`.
    fn failed(&self, set: u64) -> bool {
        service::lock(&self.0).ended.get(&set) == Some(&false)
    }

    /// Forgets the end of `set`, whose last copy was reported.
    fn forget(&self, set: u64) {
        service::lock(&self.0).ended.remove(&set);
    }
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
    /// Monotonic key assigned to parked [`Job::FinishStamp`] and [`Job::Copied`] jobs.
    next_stamp: u64,
    /// The thread that observes the end of the block copies the rank started beside its batches
    /// and publishes it in [`Thread::ends`]. Spawned lazily with the first copy.
    copy_lander: Option<crate::runner::Lander<CopyLanding>>,
    /// Per-rank host-tier copy timing shared between this worker thread and its copy lander.
    copy_timing: Arc<profiling::copies::CopyTiming>,
    /// The end of the rank's block copies, as the copy lander publishes it.
    ends: Arc<CopyEnds>,
    /// Every block copy the rank started whose `Finish` it has not applied, by the number of the
    /// request its `Copy` responds to: the number of the batch it started with, which names its
    /// set, and whether its runner issued it.
    copying: HashMap<u64, (u64, bool)>,
    /// Number of un-finished block copies remaining per started copy set, so `CopyEnds::forget`
    /// runs in O(1) per `Request::Finish` rather than scanning `self.copying`.
    copy_set_remaining: HashMap<u64, usize>,
    /// The rank's statement of the steps it has in flight, by which background driver calls of
    /// the process enter in the slack between its launches ([`platform::step_slack`]).
    launcher: platform::step_slack::Launcher,
    /// Cached mapping from served function name to runner index, rebuilt whenever runners or their
    /// served function tables change so per-batch dispatch is O(1).
    runner_by_function: HashMap<String, usize>,
    /// By runner, tokens and requests of a batch: the time from the launch of the last such
    /// batch to the landing of its outputs, which predicts when the next such batch ends.
    /// The page-locked staging reserved for each job in flight, by its submission's number:
    /// what a batch step carves ([`Runner::host_staging`] and [`Runner::staging`]) or what a
    /// stamp/switch/rollback settle carves (`Graphs::eager_staging`), held until the job ended
    /// ([`Thread::reserve_staging`], [`Thread::reserve_settle_staging`]) and entered on this
    /// worker thread for the duration of each turn.
    staging: HashMap<u64, Arc<platform::PinnedReservation>>,
    /// For each runner, by its index, off-worker graph instantiation state shared with the
    /// spawned `renew-graphs` thread ([`Thread::catch_up`], [`Thread::install_ready_renewals`]).
    renewals: HashMap<usize, Arc<RenewalSlot>>,
    /// Lock-free hint set whenever any runner's [`RenewalSlot`] holds freshly instantiated
    /// executables waiting to be installed on the worker thread before the next turn.
    renewals_ready: Arc<AtomicBool>,
    step_times: HashMap<(usize, usize, usize), Duration>,
    /// Moves `(sequence, from, to)` carried within the active 2-step pipeline window; populated
    /// only when `carry_moves` executes non-empty moves and read only on a cold `NumericalFault`.
    recent_moves: Vec<(u64, storage::runtime::Page, storage::runtime::Page)>,
    /// Checkpoint state restores `(sequence, slot, position)` issued within the active 2-step
    /// pipeline window; populated only when a batch carries `state_copies` and read only on a
    /// cold `NumericalFault`.
    recent_state_copies: Vec<(u64, u32, u32)>,
    /// Single-shot forensic snapshot queued by `Thread::ended` strictly when a step observes
    /// `ErrorCode::NumericalFault`, drained in `Thread::run` before completing the submission.
    pending_numerical_fault: Option<PendingNumericalFault>,
    /// Ensures at most one full arena readback snapshot runs per worker epoch (avoiding duplicate
    /// dumps on the immediately pipelined follow-up batch).
    numerical_fault_diagnosed: bool,
}

/// Per-runner off-worker graph instantiation state shared between the worker thread and its
/// spawned `renew-graphs` thread.
///
/// Completed executables are deposited here rather than queued through `Queue::submit` as a
/// `Job::Control`, so installation never waits behind `queue_depth` already-queued batches or
/// couples into the table-lane control counter. The worker drains ready executables in
/// microseconds before every turn (behind a single `AtomicBool` hint on the hot path) and can
/// await an in-flight renewal before a first-replay batch or during retirement.
#[derive(Default)]
struct RenewalState {
    in_flight: bool,
    ready: Vec<InstantiatedGraph>,
}

#[derive(Default)]
struct RenewalSlot {
    state: Mutex<RenewalState>,
    done: Condvar,
}

impl RenewalSlot {
    fn is_in_flight(&self) -> bool {
        service::lock(&self.state).in_flight
    }

    fn begin(&self) -> bool {
        let mut state = service::lock(&self.state);
        if state.in_flight {
            return false;
        }
        state.in_flight = true;
        true
    }

    fn finish(&self, ready: Vec<InstantiatedGraph>, any_ready: &AtomicBool) {
        let mut state = service::lock(&self.state);
        if !ready.is_empty() {
            state.ready.extend(ready);
            any_ready.store(true, Ordering::Release);
        }
        state.in_flight = false;
        self.done.notify_all();
    }

    fn drain_ready(&self) -> Vec<InstantiatedGraph> {
        let mut state = service::lock(&self.state);
        std::mem::take(&mut state.ready)
    }

    fn wait_and_drain(&self) -> Vec<InstantiatedGraph> {
        let mut state = service::lock(&self.state);
        while state.in_flight {
            state = service::wait(&self.done, state);
        }
        std::mem::take(&mut state.ready)
    }
}

/// Drop guard ensuring a spawned `renew-graphs` thread always clears `in_flight` and wakes any
/// waiter even on an unexpected unwind.
struct FinishRenewal {
    slot: Arc<RenewalSlot>,
    any_ready: Arc<AtomicBool>,
    ready: Vec<InstantiatedGraph>,
}

impl Drop for FinishRenewal {
    fn drop(&mut self) {
        let ready = std::mem::take(&mut self.ready);
        self.slot.finish(ready, &self.any_ready);
    }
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
#[expect(
    clippy::large_enum_variant,
    reason = "a batch's output is returned by value once per batch, straight into its submission"
)]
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

/// What a failed turn leaves to settle: the error, and the copies that started with the job,
/// whose result is unknown until the device passed what the rank issued ([`Job::Settle`]).
struct Failure {
    error: Error,
    copies: Vec<(RequestId, bool)>,
}

impl From<Error> for Failure {
    /// A failure with no copies started.
    fn from(error: Error) -> Self {
        Self {
            error,
            copies: Vec::new(),
        }
    }
}

impl From<platform::Error> for Failure {
    /// A device failure with no copies started.
    fn from(error: platform::Error) -> Self {
        Self::from(Error::from(error))
    }
}

/// The capability the queue handed with a job that is not a batch's turn ([`Background`]),
/// which a wait for the device requires.
///
/// # Errors
///
/// None handed: the job was taken as a batch's turn, which waits for no device work beyond its
/// own.
fn handed(background: Option<&Background>) -> Result<&Background> {
    background.ok_or_else(|| {
        Error::Invariant("a job that waits for the device was taken as a batch's turn".to_owned())
    })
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
        let runner_by_function = Self::build_runner_index(&runners);
        Self {
            device,
            runners,
            groups,
            queue,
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
            copy_lander: None,
            copy_timing: Arc::new(profiling::copies::CopyTiming::new()),
            ends: Arc::new(CopyEnds::default()),
            copying: HashMap::new(),
            copy_set_remaining: HashMap::new(),
            launcher: platform::step_slack::Launcher::new(),
            runner_by_function,
            step_times: HashMap::new(),
            staging: HashMap::new(),
            renewals: HashMap::new(),
            renewals_ready: Arc::new(AtomicBool::new(false)),
            recent_moves: Vec::new(),
            recent_state_copies: Vec::new(),
            pending_numerical_fault: None,
            numerical_fault_diagnosed: false,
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

    /// Performs the queue's jobs until it closes. `background` is the thread's capability, which
    /// the queue lends to every job that is not a batch's turn ([`Queue::next`]) and which the
    /// thread's retirement uses once the queue closed.
    pub(super) fn run(mut self, background: &Background) {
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

        // The worker states how far it came in each lane with every job it takes: a batch waits
        // for the table job it reads the tables behind, and requests to stamp for the batch they
        // are stamped behind ([`Queue`], "Two lanes").
        while let Some((
            Entry {
                job,
                submission,
                submitted,
                number,
                behind,
            },
            lent,
        )) = self.queue.next(
            background,
            Progress {
                applied: self.tables.position(),
                launched: self.numbered.launched(),
            },
        ) {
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
            // Install any executables finished off-worker before starting the next turn so
            // newly instantiated graphs take effect immediately instead of waiting behind
            // `queue_depth` already-queued batches. Steady-state cost is one Acquire load.
            self.install_ready_renewals();
            // A job that carves page-locked staging (a batch step, a lend stamp that may settle
            // rotated state rings via `Graphs::run_eager`, or a shape switch/rollback) reserves
            // its own exclusive staging slab here before its turn and binds it to this worker
            // thread for the turn so no job can steal from or fragment another's reservation.
            // Non-lend stamps (`Release`, `Detach`, `Commit`, `Finish`) never settle rotated state
            // rings and carve no pinned staging.
            let reserve_result = match &job {
                Job::Execute { batch, .. } => self.reserve_staging(background, number, batch),
                Job::Stamp { requests, .. } | Job::Copied { requests, .. }
                    if !self.staging.contains_key(&number)
                        && requests
                            .iter()
                            .any(|request| matches!(request, Request::Lend { .. })) =>
                {
                    self.reserve_settle_staging(background, number)
                }
                Job::Switch(_) | Job::Rollback(_) if !self.staging.contains_key(&number) => {
                    self.reserve_settle_staging(background, number)
                }
                _ => Ok(()),
            };
            if let Err(error) = reserve_result {
                if let Job::Execute { batch, .. } = &job {
                    let forward_step =
                        (forwards(batch) || !batch.media.is_empty()).then_some(batch.id.0);
                    self.abort_launch_step(forward_step);
                }
                drop(range);
                tracing::warn!(device = ?self.device, %error, "a job's staging was not reserved");
                self.queue.complete(submission, Err(error));
                continue;
            }
            if let Job::Execute { batch, .. } = &job {
                self.prepare_first_replay(background, batch);
            }
            let staging = self.staging.get(&number).cloned();
            let _staging = staging.as_deref().map(platform::PinnedReservation::enter);
            let turn = self.turn(
                job,
                &submission,
                started.saturating_duration_since(submitted),
                lent,
            );
            drop(_staging);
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

            // What a step found it lacked and could not make itself, a current executable or a
            // capture, the worker makes now, between two jobs, with its capability.
            self.catch_up(background);

            match turn {
                Ok(Turn::Continue(job)) => {
                    // A stamp parked waiting for off-thread block copies (`Job::Copied`) has not
                    // invoked `settle_slot` yet; release its staging reservation back to the pool
                    // until its copies complete and it resumes.
                    if matches!(job, Job::Copied { .. }) {
                        self.staging.remove(&number);
                    }
                    let waits = job.waits();
                    let entry = Entry {
                        job,
                        submission,
                        submitted,
                        number,
                        behind,
                    };

                    match waits {
                        Some(sequence) => self.queue.park(sequence, entry),
                        None => self.queue.requeue(entry),
                    }
                }
                Ok(Turn::Complete(returned)) => {
                    self.staging.remove(&number);
                    if let Some(fault) = self.pending_numerical_fault.take() {
                        self.diagnose_numerical_fault(background, &fault);
                    }
                    self.queue.complete(submission, Ok(returned));
                }
                Ok(Turn::Detached) => {
                    self.staging.remove(&number);
                }
                Err(error) => {
                    self.staging.remove(&number);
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

        self.retire(background);
    }

    /// Reserves the page-locked staging the step of `batch`, submission `number`, carves: what one
    /// step of its runner carves ([`Runner::host_staging`]) and what this batch's requests add
    /// ([`Runner::staging`]). The reservation is held until the batch ended, beside those of
    /// the other batches in flight, so the steps in flight never carve into each other's room;
    /// it calls the driver only when the reservations of the device's NUMA domain need more than
    /// its pool holds ([`platform::reserve_pinned`]).
    ///
    /// # Errors
    ///
    /// No runner serves the batch's function, the runner cannot measure the batch's staging, or
    /// the driver refuses page-locked storage.
    fn reserve_staging(
        &mut self,
        background: &Background,
        number: u64,
        batch: &ScheduleOutput,
    ) -> Result<()> {
        let Some(device) = self.device else {
            return Ok(());
        };
        let runner = &self.runners[self.runner_of(&batch.function)?];
        let bytes = runner.host_staging().saturating_add(runner.staging(batch));
        if bytes == 0 {
            return Ok(());
        }
        let bytes = usize::try_from(bytes)
            .map_err(|_| Error::Invariant(format!("a step's staging of {bytes} bytes")))?;
        let reserved = platform::reserve_pinned(background, device, bytes)?;
        self.staging.insert(number, Arc::new(reserved));
        Ok(())
    }

    /// Reserves the page-locked staging a stamp, shape switch, or shape rollback may carve when
    /// settling rotated state rings via [`Graphs::run_eager`]: the sum of each runner's base eager
    /// staging (`Graphs::eager_staging(0)`).
    fn reserve_settle_staging(&mut self, background: &Background, number: u64) -> Result<()> {
        let Some(device) = self.device else {
            return Ok(());
        };
        let bytes = self.runners.iter().fold(0_u64, |acc, runner| {
            acc.saturating_add(runner.graphs().eager_staging(0))
        });
        if bytes == 0 {
            return Ok(());
        }
        let bytes = usize::try_from(bytes)
            .map_err(|_| Error::Invariant(format!("a settle's staging of {bytes} bytes")))?;
        let reserved = platform::reserve_pinned(background, device, bytes)?;
        self.staging.insert(number, Arc::new(reserved));
        Ok(())
    }

    /// Drains any executables finished by off-worker `renew-graphs` threads and installs them
    /// into their owning runners in microseconds (zero CUDA calls).
    fn install_ready_renewals(&mut self) {
        if !self.renewals_ready.swap(false, Ordering::AcqRel) {
            return;
        }
        for (&index, slot) in &self.renewals {
            let ready = slot.drain_ready();
            if !ready.is_empty()
                && let Some(runner) = self.runners.get(index)
            {
                runner.graphs().install_instantiated(ready);
            }
        }
    }

    /// Ensures an `install_at_first_replay` bucket that `batch` is about to replay for the very
    /// first time has its executable installed before `self.turn` enters `LaunchBarrier` or
    /// `GroupHold`.
    ///
    /// First awaits and installs any in-flight `renew-graphs` work for the owning runner (such as
    /// background instantiation triggered early during `encode`); if the bucket is still
    /// uninstantiated, instantiates just that single bucket with `background`. Already-instantiated
    /// buckets (including post-update `graph_renewals` refreshes) and non-`at_first_replay`
    /// runners return immediately without touching the driver.
    fn prepare_first_replay(&mut self, background: &Background, batch: &ScheduleOutput) {
        let Ok(index) = self.runner_of(&batch.function) else {
            return;
        };
        let Some(bucket) = self.runners[index].first_replay_bucket(batch) else {
            return;
        };
        if let Some(slot) = self.renewals.get(&index) {
            let ready = slot.wait_and_drain();
            if !ready.is_empty() {
                self.runners[index].graphs().install_instantiated(ready);
            }
        }
        if !self.runners[index]
            .graphs()
            .needs_first_replay(&bucket, batch.kernels)
        {
            return;
        }
        match self.runners[index]
            .graphs()
            .plan_instantiate_bucket(&bucket, batch.kernels)
        {
            Ok(Some(plan)) => match plan.execute(background) {
                Ok(ready) => self.runners[index]
                    .graphs()
                    .install_instantiated(vec![ready]),
                Err(error) => tracing::warn!(
                    device = ?self.device,
                    %bucket,
                    %error,
                    "a first-replay executable was not instantiated: its bucket stays eager"
                ),
            },
            Ok(None) => {}
            Err(error) => tracing::warn!(
                device = ?self.device,
                %bucket,
                %error,
                "a first-replay executable was not planned: its bucket stays eager"
            ),
        }
    }

    /// The background work the runners' steps asked for, which a batch's turn cannot do.
    ///
    /// - Executables a step found stale or pre-demanded ahead of first replay: their
    ///   instantiation is planned here, calling no driver; a thread of its own instantiates them
    ///   with a capability of its own, so no batch waits behind an instantiation (each takes 0.1
    ///   to 0.6 s on GB200 while unmaps hold the driver's lock), and deposits them in the
    ///   runner's [`RenewalSlot`] for immediate installation before the next turn. A runner's
    ///   renewal runs once at a time; its buckets stay eager until installed.
    /// - A capture a step wanted ([`Runner::wants_warm`]): the runner captures it here with
    ///   `background`, as the runner is this thread's alone.
    ///
    /// The checks compare versions and call no driver. A failure leaves the step's eager path in
    /// place and is reported; the next step that wants the work asks for it again.
    fn catch_up(&mut self, background: &Background) {
        self.install_ready_renewals();
        for index in 0..self.runners.len() {
            let slot = Arc::clone(self.renewals.entry(index).or_default());
            let runner = &mut self.runners[index];
            if runner.graphs().wants_instantiation() && !slot.is_in_flight() {
                match runner.graphs().plan_instantiate() {
                    Ok(plans) if !plans.is_empty() && slot.begin() => {
                        let renew_slot = Arc::clone(&slot);
                        let any_ready = Arc::clone(&self.renewals_ready);
                        let device = self.device;
                        let admission =
                            crate::process::control::host::EpochContext::current().admission();
                        let started = platform::background::spawn(
                            std::thread::Builder::new().name("renew-graphs".into()),
                            admission,
                            move |background| {
                                let mut finish = FinishRenewal {
                                    slot: renew_slot,
                                    any_ready,
                                    ready: Vec::with_capacity(plans.len()),
                                };
                                for plan in plans {
                                    match plan.execute(background) {
                                        Ok(instantiated) => finish.ready.push(instantiated),
                                        Err(error) => tracing::warn!(
                                            ?device,
                                            %error,
                                            "a stale executable was not instantiated: \
                                             its bucket stays eager"
                                        ),
                                    }
                                }
                            },
                        );
                        if let Err(error) = started {
                            slot.finish(Vec::new(), &self.renewals_ready);
                            tracing::warn!(
                                device = ?self.device,
                                %error,
                                "no thread instantiates the stale executables: their buckets stay eager"
                            );
                        }
                    }
                    Ok(_) => {}
                    Err(error) => tracing::warn!(
                        device = ?self.device,
                        %error,
                        "the stale executables were not planned: their buckets stay eager"
                    ),
                }
            }
            let runner = &mut self.runners[index];
            if runner.wants_warm()
                && let Err(error) = runner.warm(background)
            {
                tracing::warn!(
                    device = ?self.device,
                    %error,
                    "the capture a step wanted was not made: its calls stay eager"
                );
            }
        }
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
    fn retire(&mut self, background: &Background) {
        // Close every current collective launch barrier (including any attached dynamically via
        // shape/model updates) and end the runners' meetings before tearing down runners and
        // communicators.
        self.release_waiting_peers();
        let device = self.device;
        let mut runners = std::mem::take(&mut self.runners);
        let groups = std::mem::take(&mut self.groups);
        let capturer = self.capturer.take();
        let stamp_lander = self.stamp_lander.take();
        let copy_lander = self.copy_lander.take();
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
            && let Err(error) = platform::quiesce(background, device)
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
                copy_lander,
                members,
                groups,
                readiness,
            ));
            return;
        }

        // Cancel and join the capture thread, wait for any in-flight `renew-graphs` thread to
        // release its cloned template handles, and clear every stashed graph from `readiness`
        // before dropping the runners' serving graphs: `Worker` on the main thread also holds
        // `Arc<Readiness>`, so any stashed `CUgraph` left in it would outlive `retire()` and
        // block `ncclCommDestroy` waiting for its NCCL graph user-object callback.
        let renewals = std::mem::take(&mut self.renewals);
        for slot in renewals.values() {
            drop(slot.wait_and_drain());
        }
        readiness.shutdown();
        drop(stamp_lander);
        drop(copy_lander);
        drop(capturer);
        drop(runners);

        // Dropping `Graph` and `GraphExec` queues `cuGraphExecDestroy` / `cuGraphDestroy` and
        // lease returns onto `cuda-reclaim` asynchronously; flush the reclaimer before releasing
        // expert transports or destroying NCCL communicators so every graph callback has executed.
        if device.is_some()
            && let Err(error) = platform::reclaim::flush(background)
        {
            tracing::warn!(
                ?device,
                %error,
                "deferred CUDA releases reported an error before communicator teardown"
            );
        }

        for member in members {
            if let Err(error) = member.release(background) {
                tracing::warn!(
                    ?device,
                    %error,
                    "an expert transport was not released: it is left to the process's exit"
                );
            }
        }
        for group in groups {
            let destroyed = match Arc::into_inner(group) {
                Some(group) => group.destroy(background),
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
    /// `completed` covers a batch before its output is read. A job that failed is settled by its
    /// remainder in the lane of table jobs ([`Job::Settle`]): the turn that failed waits for no
    /// device work beyond its own, and `background` is what the queue handed with the job, none
    /// with a batch's turn.
    fn turn(
        &mut self,
        job: Job,
        submission: &Arc<SubmissionState>,
        queued: Duration,
        background: Option<&Background>,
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
            // Drop the scope as soon as `perform` finishes so `end` and between-batches counter
            // reads run outside any batch scope.
            let _traced = sequence.map(|sequence| {
                platform::trace::batch(self.watermark.trace_rank(self.rank), sequence)
            });
            self.perform(job, submission, queued, background)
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
                    let error = Error::Invariant(format!(
                        "job {sequence} ended without the observed end of its device work"
                    ));
                    self.settlement(Failure::from(error), Some(sequence))
                }
            },
            (Err(failure), sequence) => self.settlement(failure, sequence),
        }
    }

    /// What follows `failure` of a job, the group's job numbered `sequence` when it is a numbered
    /// one: its settlement in the lane of table jobs ([`Job::Settle`]) when the job's number, the
    /// copies that started with it or the moves it carried wait for the device's progress;
    /// otherwise, or when the device's context holds a sticky error and its progress can never
    /// be observed, the failure itself. A job left unsettled stays open: the group's completed
    /// word stays below it, and its copies and moves stay unreported.
    fn settlement(&mut self, failure: Failure, sequence: Option<u64>) -> Result<Turn> {
        let carries = sequence.is_some_and(|sequence| self.moved.contains_key(&sequence));
        if sequence.is_none() && failure.copies.is_empty() && !carries {
            return Err(failure.error);
        }
        if let Some(sticky) = &self.sticky {
            tracing::error!(
                device = ?self.device,
                ?sequence,
                %sticky,
                copies = failure.copies.len(),
                "a failed job's device work cannot be awaited; it stays open and the copies that \
                 started with it are not reported"
            );
            return Err(failure.error);
        }

        // The failure states the work it failed in, which its settlement no longer is.
        let error = match self.queue.turn() {
            Some(activity) => Error::in_flight(activity, failure.error),
            None => failure.error,
        };
        Ok(Turn::Continue(Job::Settle {
            sequence,
            error: Box::new(error),
            copies: failure.copies,
        }))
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

    /// Performs one turn of `job`, which waited `queued` in the queue: the job's value when it
    /// ended, with the observed end of a numbered job's device work, or the job's remainder,
    /// which goes back to the tail of the queue. `background` is what the queue handed with the
    /// job ([`Background`]); a batch's turn gets none and passes none on.
    fn perform(
        &mut self,
        job: Job,
        submission: &Arc<SubmissionState>,
        queued: Duration,
        background: Option<&Background>,
    ) -> std::result::Result<ControlFlow<Ended, Job>, Failure> {
        let done = ControlFlow::Break(Ended::value((BatchOutput::default(), Vec::new())));

        match job {
            Job::Execute {
                batch,
                sequence,
                tables,
                guard,
                prepare,
            } => self.execute(batch, (sequence, tables), queued, guard, prepare),
            Job::Resume {
                batch,
                sequence,
                copies,
                queued,
                guard: _guard,
                step,
            } => {
                // The runner's lander observed the step's end before it resumed this job: the
                // rank launches its next step now.
                let step_issued = step.issued_at();
                drop(step);

                let index = self.runner_of(&batch.function)?;
                let output = self.runners[index].execute(&batch, &self.tables);
                let ended = self.ended(index, &batch, sequence, output, copies, queued)?;

                let launch_to_landing = Duration::from_micros(ended.value.0.timing.device_us);
                if !launch_to_landing.is_zero() {
                    self.step_times
                        .insert(step_shape(index, &batch), launch_to_landing);
                }
                let serving_gpu_exec = ended.value.0.timing.serving_gpu_exec();
                if !serving_gpu_exec.is_zero()
                    && let Some(device) = self.device
                    && let Some(slots) = crate::process::control::host::current_sanitizer_slots()
                {
                    let completed_at = (step_issued + launch_to_landing).min(Instant::now());
                    slots.record_serving_step_at(device, serving_gpu_exec, completed_at);
                }
                Ok(ControlFlow::Break(ended))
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
            Job::Map { first, mappings } => {
                // Each mapping is the group's next table job: its position marks the copies and
                // moves it queues, which a batch carries only up to the position it reads behind.
                for (position, mapping) in (first..).zip(mappings.iter()) {
                    self.tables.advance(position);
                    self.tables.map(
                        mapping.slot,
                        mapping.id,
                        mapping.request.as_ref(),
                        &mapping.completion,
                    )?;
                }
                Ok(done)
            }
            Job::Stamp {
                position, requests, ..
            } => {
                self.tables.advance(position);
                Ok(self.stamp(requests)?)
            }
            // The copies the stamp's `Finish`es name ended: it is applied now.
            Job::Copied { id: _, requests } => Ok(self.stamp(requests)?),
            Job::FinishStamp {
                id: _,
                requests,
                outcome,
            } => {
                let result = service::lock(&outcome).take().ok_or_else(|| {
                    Error::Invariant("stamp resumed before its settle event completed".into())
                })?;
                result?;
                let output = BatchOutput {
                    forward_stats: self.copy_timing.forward_stats(),
                    ..BatchOutput::default()
                };
                Ok(ControlFlow::Break(Ended::value((output, requests))))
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
                self.capture(handed(background)?, profile)?;
                Ok(done)
            }
            Job::Prepare(next, change) => {
                self.prepare(handed(background)?, &next, change)?;
                Ok(done)
            }
            Job::Captured { generation, key } => {
                self.captured(generation, key)?;
                Ok(done)
            }
            Job::StageCold {
                generation,
                key,
                ack,
            } => {
                let outcome = self.stage_cold(generation, key);
                ack.finish(outcome);
                Ok(done)
            }
            Job::InstallCold {
                generation,
                key,
                action,
            } => {
                self.install_cold(generation, key, action)?;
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
                if self.commit(handed(background)?, number, submission)? {
                    Ok(ControlFlow::Break(Ended::detached()))
                } else {
                    Ok(done)
                }
            }
            Job::Rollback(number) => {
                self.rollback(number)?;
                Ok(done)
            }
            Job::SanitizerSlot(mut ticket) => {
                self.sanitizer_slot(&mut ticket)?;
                Ok(done)
            }
            Job::Control { operation, .. } => {
                match operation {
                    ControlOperation::Host(operation) => {
                        operation(&mut self.runners)?;
                    }
                    ControlOperation::Fence(operation) => {
                        // Flush pending host table changes (such as clears queued by Release or
                        // Detach before MakeRoom or Shrink) ahead of the non-blocking stream fence
                        // so no later batch reads a GPU table entry naming an unmapped segment,
                        // while keeping `cuEventSynchronize` strictly off the serving worker thread.
                        let mut fence = self.write_tables()?;
                        if let Some(device) = self.device {
                            fence.join(platform::fence_streams(device)?);
                        }
                        operation(fence, &mut self.runners)?;
                    }
                    ControlOperation::Call(operation) => {
                        operation(handed(background)?, &mut self.runners)?;
                    }
                    ControlOperation::Quiesce(operation) => {
                        let background = handed(background)?;
                        // Flush pending host table changes ahead of the observation, so no GPU
                        // table entry keeps naming an arena unit that is about to be unmapped;
                        // the observation of the device covers the writes.
                        let written = self.write_tables()?;
                        let (quiet, _moved) = self.quiesce(background)?;
                        written.wait()?;
                        operation(background, quiet.as_ref(), &mut self.runners)?;
                    }
                }
                Ok(done)
            }
            Job::Settle {
                sequence,
                error,
                copies,
            } => {
                let background = handed(background)?;
                Err(Failure::from(
                    self.settle(background, sequence, *error, copies),
                ))
            }
        }
    }

    /// Executes a hardware-ordered [`Job::SanitizerSlot`] between adjacent serving batches.
    ///
    /// Phase 1 classifies this worker in `SanitizerSlotRegistry` with a `< 1us` non-blocking
    /// lookup (never waiting on any sanitizer CPU/IO thread) and awaits the cluster-wide prepare
    /// gate. A worker whose device the sanitizer does not run on ([`SlotRole::Bystander`]: a
    /// non-overlapping rank of a group wider than the sanitizer, or a process with no sanitizer)
    /// only parks there so its group stays in lockstep, and takes no action. On
    /// [`super::PrepareOutcome::Proceed`], a target worker's Phase 2 fences every serving stream on
    /// this worker into the sanitizer stream, runs the pre-staged GPU launch (`cuGraphLaunch` or
    /// eager fallback), records `E_post` strictly before enqueueing `H_r.wait_event(E_post)`, and
    /// immediately resumes serving subsequent batches with zero `stream.synchronize()`.
    ///
    /// [`SlotRole::Bystander`]: crate::process::control::sanitizer_slot::SlotRole::Bystander
    fn sanitizer_slot(&mut self, ticket: &mut super::SanitizerSlotTicket) -> Result<()> {
        use crate::process::control::sanitizer_slot::SlotRole;

        let Some(prepare) = ticket.prepare.take() else {
            return Ok(());
        };
        // In an expert union (e.g., DEP4/DEP8/PD+EP), independent DP worker queues can hold
        // asymmetric serving batches ahead of `Job::SanitizerSlot`. Drain every pre-slot union
        // round through `Runner::quiesce_union` BEFORE entering Phase-1 `report_prepared` /
        // `wait_prepare` so no member parks while sibling members wait in `Member::enter` for an
        // `expert_join` queued behind this slot, and no active join races with `StepHold`.
        for runner in &mut self.runners {
            if let Err(error) = runner.quiesce_union() {
                prepare.fail(format!(
                    "expert-union quiesce failed for sanitizer slot {}: {error}",
                    ticket.token
                ));
                return Err(error);
            }
        }
        let slots = ticket
            .registry()
            .cloned()
            .or_else(crate::process::control::host::current_sanitizer_slots);
        let classified = slots.map(|slots| {
            let role = slots.role(ticket.device, ticket.token, ticket.route_id);
            (role, slots)
        });
        let slots = match classified {
            Some((SlotRole::Target, slots)) => slots,
            Some((SlotRole::Unready, _)) => {
                prepare.fail(format!(
                    "sanitizer slot {} not ready on {} for route {}",
                    ticket.token, ticket.device, ticket.route_id
                ));
                return Ok(());
            }
            // A process with no registry runs no sanitizer, so none of its devices is a target.
            Some((SlotRole::Bystander, _)) | None => {
                // Nothing of the slot is this worker's to decline: it holds its place until the
                // cluster decides, then serves on.
                ticket.mark_executed();
                let gate = prepare.report_prepared();
                let _ = self.queue.wait_prepare(&gate);
                return Ok(());
            }
        };
        let gate = prepare.report_prepared();
        if let super::PrepareOutcome::Abort(_) = self.queue.wait_prepare(&gate) {
            // Leaving `ticket.executed == false` triggers `note_serving_declined` on drop so any
            // already-committed cross-host step hands off directly to the sanitizer rank thread.
            return Ok(());
        }
        let serving_streams: Vec<platform::Stream> = self
            .runners
            .iter()
            .filter_map(|runner| runner.graphs().serving_stream())
            .collect();
        ticket.mark_executed();
        slots.execute_on_serving_worker(
            ticket.device,
            ticket.token,
            ticket.route_id,
            &serving_streams,
        )
    }

    /// Applies `requests` to the tables and stamps each with the number of the last job the rank
    /// launched, as this group's stamp. Any lends in `requests` have their rotated request slots
    /// settled on the stream ahead of table updates ([`Runner::settle_slot`]); if the settle event
    /// is still pending on the device, its wait runs off the worker thread on
    /// [`Self::stamp_lander`] so subsequent batches execute without queueing behind it.
    ///
    /// A `Finish` that names a block copy the rank started is applied only once the copy ended on
    /// the device: the stamp waits whole, parked as [`Job::Copied`] off the worker's way, until
    /// the copy lander published the end of every set its `Finish`es name. Such a `Finish` is
    /// stamped with the batch its copy started with (the buffer pool's copy ends with that batch's
    /// stamp, R3), and states the copy failed when its runner did not issue it or the device did
    /// not run it.
    fn stamp(&mut self, mut requests: Vec<Request>) -> Result<ControlFlow<Ended, Job>> {
        let group = self.tables.group();

        // The sets whose copies a `Finish` of the stamp waits for.
        let needed: BTreeSet<u64> = requests
            .iter()
            .filter_map(|request| match request {
                Request::Finish { copy, .. } => self.copying.get(&copy.0).map(|(set, _)| *set),
                _ => None,
            })
            .collect();
        let id = self.next_stamp;
        if !needed.is_empty() && !self.ends.ended_or_wait(&needed, id) {
            self.next_stamp += 1;
            return Ok(ControlFlow::Continue(Job::Copied { id, requests }));
        }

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
            // The first `Finish` the rank applies for a copy it started states the copy's end to
            // the tables first, as the copy ran or did not: a scheduler's give-up that crosses a
            // copy that ran keeps the copy's destinations for the pool's answer to whichever
            // `Finish` it takes first, and a `Finish` applied again changes nothing.
            let started = match request {
                Request::Finish { copy, ok, .. } => match self.copying.remove(&copy.0) {
                    Some((set, issued)) => {
                        let ran = issued && !self.ends.failed(set);
                        self.tables.apply_request(&Request::Finish {
                            copy: *copy,
                            ok: ran,
                            after: Vec::new(),
                        })?;
                        *ok &= ran;
                        Some(set)
                    }
                    None => None,
                },
                _ => None,
            };
            self.tables.apply_request(request)?;
            match started {
                Some(set) => {
                    add_stamp(request, group, set);
                    let drop_set = match self.copy_set_remaining.get_mut(&set) {
                        Some(remaining) if *remaining > 1 => {
                            *remaining -= 1;
                            false
                        }
                        _ => {
                            self.copy_set_remaining.remove(&set);
                            true
                        }
                    };
                    if drop_set {
                        self.ends.forget(set);
                    }
                }
                None => add_stamp(request, group, self.numbered.launched()),
            }
        }

        if settled.is_complete()? {
            let output = BatchOutput {
                forward_stats: self.copy_timing.forward_stats(),
                ..BatchOutput::default()
            };
            return Ok(ControlFlow::Break(Ended::value((output, requests))));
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
    /// serves its phase: the tables' changes go to every runner first, and every queued copy
    /// starts with a numbered batch every rank of the group runs. The batch reads the tables
    /// behind the group's table job numbered `tables`, which the rank applied: it carries the
    /// moves and starts the copies queued up to that job, the same on every rank whatever later
    /// table job a rank applied already. Returns the output and the start of each copy that
    /// started with it ([`Thread::started`]), or, when the runner started the batch's host work
    /// ([`Runner::start`]), the batch's remainder, which waits for that work. A batch with no rows
    /// and a host batch mark no step: their runner runs no forward.
    ///
    /// # Errors
    ///
    /// What fails the batch, with the copies that started with it, whose starts its settlement
    /// carries ([`Thread::settle`]).
    fn execute(
        &mut self,
        batch: Arc<ScheduleOutput>,
        (sequence, tables): (Option<u64>, u64),
        queued: Duration,
        guard: Option<PassGuard>,
        mut prepare: Option<super::PrepareTicket>,
    ) -> std::result::Result<ControlFlow<Ended, Job>, Failure> {
        let index = match self.runner_of(&batch.function) {
            Ok(index) => index,
            Err(error) => {
                if let Some(ticket) = prepare.take() {
                    ticket.fail(error.to_string());
                }
                return Err(error.into());
            }
        };
        let step = batch.id.0;
        let queued = (queued, Instant::now());
        let is_alone = match alone(&batch) {
            Ok(rank) => rank.is_some(),
            Err(error) => {
                if let Some(ticket) = prepare.take() {
                    ticket.fail(error.to_string());
                }
                return Err(error.into());
            }
        };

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
            self.carry_moves((sequence, batch.copy_budget), tables);
        }
        if !batch.columns.state_copies.is_empty() {
            let seq = sequence.unwrap_or(self.numbered.launched());
            self.recent_state_copies
                .retain(|(prev, _, _)| seq.saturating_sub(*prev) <= FAULT_WINDOW_STEPS);
            for copy in &batch.columns.state_copies {
                self.recent_state_copies
                    .push((seq, copy.slot, copy.position));
            }
        }
        let writing = service::span::now();
        // When a single runner executes a non-empty token forward on its serving stream, that
        // stream's D2H output observation strictly follows the table writes enqueued ahead of it,
        // so we skip recording and synchronously waiting on a redundant same-stream CUDA event.
        // Multi-runner, empty, media, and join batches still record an explicit event behind every
        // runner's table writes.
        let same_stream_tables = self.runners.len() == 1
            && forwards(&batch)
            && !empty(&batch)
            && batch.media.is_empty()
            && !batch.shape.is_expert_join();
        let written = match self.write_tables_for(!same_stream_tables) {
            Ok(written) => written,
            Err(error) => {
                if let Some(ticket) = prepare.take() {
                    ticket.fail(error.to_string());
                }
                return Err(Failure::from(error));
            }
        };
        service::span::interval(
            service::span::Stage::Tables,
            step,
            writing,
            service::span::now(),
        );

        // The step's range markers are launched by the graphs, around the forward itself, which
        // `start` may issue. Stamp the kernel generation before runner preparation so staged
        // inputs match the exact generation that executes.
        if forwards(&batch) {
            self.runners[index].graphs().mark_step(step);
        }
        // Every forward of the batch replays graphs of at most the generation its scheduler
        // stamped it with.
        self.runners[index].graphs().stamp(batch.kernels);

        // Cross-host two-phase batch release barrier: complete all fallible runner preparation
        // (bucket/page-table/input/quota checks) before signalling readiness to the group
        // coordinator, and enter copies/collectives only after every participating host releases
        // the batch. Any rank failure aborts the batch on every host before NCCL is entered.
        if let Some(ticket) = prepare.take() {
            if let Err(error) = self.runners[index].prepare_batch(&batch, &self.tables) {
                ticket.fail(error.to_string());
                drop(written);
                return Err(Failure::from(error));
            }
            let gate = ticket.report_prepared();
            if let super::PrepareOutcome::Abort(reason) = self.queue.wait_prepare(&gate) {
                self.runners[index].abort_prepared(batch.id);
                let abort = Error::PrepareAborted {
                    reason: format!(
                        "batch {} aborted at cross-host prepare barrier: {reason}",
                        batch.id.0
                    ),
                };
                drop(written);
                return Err(Failure::from(abort));
            }
        }

        let copies = match sequence {
            Some(sequence) if !is_alone => {
                Started::new(self.start_copies(index, (sequence, tables)), written)
            }
            _ => Started::written(written),
        };
        service::span::interval(
            service::span::Stage::Prepare,
            step,
            preparing,
            service::span::now(),
        );

        // If a batch hits an uncaptured cold bucket, schedule deduplicated asynchronous background
        // capture + off-thread instantiation and execute this step immediately via non-blocking
        // eager (`LaunchBarrier::enter_consensus` / `Graphs::eager`).
        if forwards(&batch) && !empty(&batch) {
            self.enqueue_cold_captures(index, &batch);
        }

        // A numbered batch whose work runs on beyond its runner's call (host work on a thread
        // pool, or a step the device computes while the worker issues the next) leaves the worker
        // while it runs, its number open; the work's end puts its remainder back in the queue.
        if let Some(sequence) = sequence
            && !empty(&batch)
        {
            let queue = Arc::clone(&self.queue);
            let resume: Waker = Arc::new(move || {
                queue.resume(ParkKey::Batch(sequence));
            });

            let launching = Instant::now();
            match self.runners[index].start(&batch, &self.tables, resume) {
                Ok(false) => {}
                Ok(true) => {
                    // The step is in flight: the device is predicted to end it as long after its
                    // launch as it ended the last batch of this shape, and the rank launches
                    // nothing more of this pipeline slot until then.
                    let end = self
                        .step_times
                        .get(&step_shape(index, &batch))
                        .map(|&launch_to_landing| launching + launch_to_landing);
                    let step = self.launcher.issue(end);

                    return Ok(ControlFlow::Continue(Job::Resume {
                        batch,
                        sequence,
                        copies,
                        queued,
                        guard,
                        step,
                    }));
                }
                Err(error) => {
                    return Err(Failure {
                        error,
                        copies: copies.copies,
                    });
                }
            }
        }

        let launching = Instant::now();
        let sync_step = (forwards(&batch) && !empty(&batch)).then(|| {
            let end = self
                .step_times
                .get(&step_shape(index, &batch))
                .map(|&launch_to_landing| launching + launch_to_landing);
            self.launcher.issue(end)
        });
        let output = self.runners[index].execute(&batch, &self.tables);
        let step_issued = sync_step
            .as_ref()
            .map(platform::step_slack::Step::issued_at);
        drop(sync_step);
        let result = self.ended(
            index,
            &batch,
            sequence.unwrap_or(self.numbered.launched()),
            output,
            copies,
            queued,
        )?;
        if let Some(step_issued) = step_issued {
            let launch_to_landing = Duration::from_micros(result.value.0.timing.device_us);
            if !launch_to_landing.is_zero() {
                self.step_times
                    .insert(step_shape(index, &batch), launch_to_landing);
            }
            let serving_gpu_exec = result.value.0.timing.serving_gpu_exec();
            if !serving_gpu_exec.is_zero()
                && let Some(device) = self.device
                && let Some(slots) = crate::process::control::host::current_sanitizer_slots()
            {
                let completed_at = (step_issued + launch_to_landing).min(Instant::now());
                slots.record_serving_step_at(device, serving_gpu_exec, completed_at);
            }
        }
        drop(guard);
        Ok(ControlFlow::Break(result))
    }

    /// Ends `batch`, numbered `sequence`, whose runner returned `output`, the observed end of
    /// its own work, with `started`, the copies that started with it and the table writes before
    /// it; the batch waited `queued.0` in the queue, and its first turn began at `queued.1`.
    /// Returns the output, the start of each copy ([`Thread::started`]) and the stamped `Moved`
    /// of each move it carried, with the batch's observed end. The copies' end is not waited for.
    ///
    /// # Errors
    ///
    /// The runner's failure, or a wait for the writes or the moves that failed, with the copies,
    /// whose starts the batch's settlement carries ([`Thread::settle`]).
    fn ended(
        &mut self,
        runner: usize,
        batch: &ScheduleOutput,
        sequence: u64,
        output: Result<Event<Completed, BatchOutput>>,
        started: Started,
        (queued, turned): (Duration, Instant),
    ) -> std::result::Result<Ended, Failure> {
        let Started { copies, written } = started;

        // The batch's end is the runner's observed end of its work joined with the work the batch
        // depends on, observed in one wait: the table writes and resets on each runner's stream,
        // and the copies of its page moves, which it reads the pages at. The block copies that
        // started with it are no part of it: nothing the batch reads is their destination, and
        // their end is observed by the copy lander and reported by the copy's `Finish`.
        let output = output.and_then(|output| {
            let mut pending = written;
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
            Err(error) => return Err(Failure { error, copies }),
        };

        // The batch ended, and the moves with it; the copies run on.
        let mut finished = Self::started(copies);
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
                Some(self.copy_timing.as_ref()),
            );
        }
        self.counters.steps.fetch_add(1, Ordering::Relaxed);

        if !self.numerical_fault_diagnosed
            && output
                .calls
                .iter()
                .any(|call| call.error_code == Some(ErrorCode::NumericalFault))
        {
            let mut slots: Vec<u32> = output
                .calls
                .iter()
                .zip(&batch.columns.rows.calls)
                .filter(|(out, _)| out.error_code == Some(ErrorCode::NumericalFault))
                .map(|(_, call)| call.slot)
                .collect();
            slots.sort_unstable();
            slots.dedup();
            self.pending_numerical_fault = Some(PendingNumericalFault {
                batch: batch.id.0,
                sequence,
                runner,
                function: batch.function.to_string(),
                slots,
            });
        }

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

    /// The start of each of `copies`, which started with a batch, `ok` as stated (its runner
    /// issued it): its `Finish`, neither applied nor stamped. A batch returns these with its
    /// output; the executor hands them back to the group as a stamp, which every rank applies once
    /// the copy ended on its device ([`Thread::stamp`]), and that stamp returns the copy's
    /// `Finish` to the buffer pool.
    fn started(copies: Vec<(RequestId, bool)>) -> Vec<Request> {
        copies
            .into_iter()
            .map(|(copy, ok)| Request::Finish {
                copy,
                ok,
                after: Vec::new(),
            })
            .collect()
    }

    /// Settles `error`, the failure of a job of the rank, the group's job numbered `sequence` when
    /// it is a numbered one, after `copies` started with it ([`Job::Settle`]).
    ///
    /// Once the device has passed everything the rank issued, the copies of the moves carried
    /// with the job included ([`Thread::quiesce`]), the failure carries the start of each copy
    /// ([`Thread::started`]), which runs on and is reported by its own `Finish` once it ended,
    /// and the moves' `Moved` ([`Error::Copies`]), and the job's number ends. While the device's
    /// progress is unknown it carries none: the job stays open, and the group's `completed`
    /// stays below it.
    fn settle(
        &mut self,
        background: &Background,
        sequence: Option<u64>,
        error: Error,
        copies: Vec<(RequestId, bool)>,
    ) -> Error {
        // The moves stay the job's until the device passed their copies: a job whose device work
        // cannot be observed keeps them, and their pending work is quarantined.
        let (_device_quiet, quiet) = match self.quiesce(background) {
            Ok(quiet) => quiet,
            Err(unsettled) => {
                tracing::error!(
                    device = ?self.device,
                    ?sequence,
                    %unsettled,
                    copies = copies.len(),
                    "a failed job's device work cannot be awaited; it stays open and the copies \
                     that started with it are not reported"
                );
                return error;
            }
        };

        let carries = sequence.is_some_and(|sequence| self.moved.contains_key(&sequence));
        let error = if copies.is_empty() && !carries {
            error
        } else {
            let mut finished = Self::started(copies);
            // The device ran each move's copy (`quiesce`): its entries name the new place, and it
            // is reported as carried out.
            let carried = sequence
                .and_then(|sequence| self.moved.remove(&sequence))
                .unwrap_or_default();
            finished.extend(carried.moved);
            Error::Copies {
                error: Box::new(error),
                finished,
            }
        };

        if let Some(sequence) = sequence {
            self.end(quiet.map(|()| sequence));
        }
        error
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
        self.write_tables_for(true)
    }

    fn write_tables_for(&mut self, record_event: bool) -> Result<Event<Pending>> {
        let mut written = Event::empty();
        if !self.tables.has_pending() {
            return Ok(written);
        }

        for runner in &mut self.runners {
            if record_event {
                written.join(runner.write_tables(&self.tables)?);
            } else {
                runner.write_tables_unrecorded(&self.tables)?;
            }
        }
        self.tables.mark_written();
        Ok(written)
    }

    /// Carries out, with the batch numbered `sequence` that runner `index` runs next, the oldest
    /// moves of pages the buffer pool asked for that the group's table jobs up to `through`
    /// queued and the batch's copy budget `budget` admits
    /// ([`PageTable::start_moves`]): the one runner whose memory holds both places
    /// ([`Thread::mover`]) copies each page on its stream, behind every batch launched before and
    /// ahead of this one, and the tables repoint every entry that names the page, which the table
    /// write before this batch states. Each move's `Moved` returns with the batch's end, stamped with
    /// it, and the batch ends only once the device ran the copies ([`Carried`]), whatever device
    /// work the batch itself runs. A move whose copy no runner issues, or whose places the rank
    /// holds one of alone, is reported not carried out, and its entries keep the page they name.
    fn carry_moves(&mut self, (sequence, budget): (u64, u64), through: u64) {
        if !self.tables.has_moves(through) {
            return;
        }
        let group = self.tables.group();
        let runners = &mut self.runners;
        let moves = self.tables.start_moves_budgeted(budget, through, |next| {
            let Some(from_reg) = u8::try_from(next.page.arena).ok() else {
                return (false, false);
            };
            let Some(to_reg) = u8::try_from(next.to.arena).ok() else {
                return (false, false);
            };
            if from_reg != to_reg {
                return (false, false);
            }
            for runner in runners.iter_mut() {
                if runner.maps(from_reg) {
                    return runner.is_alias_move(next.page, next.to);
                }
            }
            (false, false)
        });

        // The copies of the moves whose places the rank's memory holds and that are not zero-copy
        // VMM aliases, on the runner that maps the arena they lie in.
        let copied: Vec<(storage::runtime::Page, storage::runtime::Page)> = moves
            .iter()
            .filter(|(moved, zero_copy)| moved.copies && !*zero_copy)
            .map(|(moved, _)| (moved.page, moved.to))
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
        self.recent_moves
            .retain(|(prev, _, _)| sequence.saturating_sub(*prev) <= FAULT_WINDOW_STEPS);
        for (page_move, zero_copy) in &moves {
            let ok = page_move.possible && (!page_move.copies || *zero_copy || issued);
            self.tables.moved(page_move, ok);
            if ok {
                self.recent_moves
                    .push((sequence, page_move.page, page_move.to));
            }
            let mut request = PageTable::moved_request(page_move, ok, Vec::new());
            add_stamp(&mut request, group, sequence);
            moved.push(request);
        }
        let carried = self.moved.entry(sequence).or_default();
        carried.moved.extend(moved);
        carried.copies.extend(completion);
    }

    /// Runs the single-shot cold-path forensic snapshot for a step that observed
    /// [`ErrorCode::NumericalFault`] before completing the worker submission.
    fn diagnose_numerical_fault(&mut self, background: &Background, fault: &PendingNumericalFault) {
        if self.numerical_fault_diagnosed {
            return;
        }
        self.numerical_fault_diagnosed = true;

        let recent_moves: Vec<(u64, storage::runtime::Page, storage::runtime::Page)> = self
            .recent_moves
            .iter()
            .copied()
            .filter(|(seq, _, _)| {
                *seq <= fault.sequence && fault.sequence.saturating_sub(*seq) <= FAULT_WINDOW_STEPS
            })
            .collect();
        let recent_state_copies: Vec<(u64, u32, u32)> = self
            .recent_state_copies
            .iter()
            .copied()
            .filter(|(seq, _, _)| {
                *seq <= fault.sequence && fault.sequence.saturating_sub(*seq) <= FAULT_WINDOW_STEPS
            })
            .collect();
        let ctx = NumericalFaultContext {
            batch: fault.batch,
            sequence: fault.sequence,
            function: &fault.function,
            slots: &fault.slots,
            recent_moves: &recent_moves,
            recent_state_copies: &recent_state_copies,
        };
        tracing::error!(
            rank = self.rank,
            device = ?self.device,
            batch = fault.batch,
            sequence = fault.sequence,
            function = %fault.function,
            slots = ?fault.slots,
            recent_moves = recent_moves.len(),
            recent_state_copies = recent_state_copies.len(),
            "NumericalFault forensic snapshot: starting single-shot per-rank dump"
        );
        self.runners[fault.runner].diagnose_numerical_fault(background, &self.tables, &ctx);
    }

    /// Starts, beside the batch numbered `sequence` that runner `index` runs next, every copy no
    /// batch has started that the group's table jobs up to `through` queued, each on the runner
    /// whose memory holds it ([`Thread::copier`]), and hands their pending work to the copy
    /// lander, which publishes their end as the set `sequence` ([`CopyEnds`]). Returns the copies
    /// with whether each was issued: a copy its runner cannot issue, or that no runner maps, is
    /// reported failed once the set ended, and the batch still runs.
    fn start_copies(
        &mut self,
        index: usize,
        (sequence, through): (u64, u64),
    ) -> Vec<(RequestId, bool)> {
        // The queue's order and the table job the batch reads the tables behind are the same on
        // every rank, so every rank starts the same copies with this batch.
        let copies: Vec<BlockCopy> =
            std::iter::from_fn(|| self.tables.start_copy(through)).collect();
        if copies.is_empty() {
            return Vec::new();
        }

        // Cache runner-to-region membership once per `start_copies` call so bulk host offloads
        // never lock `Mutex<KvStorage>` or allocate a `BTreeSet` per block copy.
        let mut runner_maps: Vec<HashMap<u8, bool>> = vec![HashMap::new(); self.runners.len()];
        let mut routes = Vec::with_capacity(copies.len());
        let mut given: BTreeMap<usize, Vec<BlockCopy>> = BTreeMap::new();
        for copy in copies {
            let request = copy.request;
            if copy.pages.is_empty() {
                routes.push((request, None, true));
                continue;
            }

            let mut preferred_maps = true;
            for (from, to) in &copy.pages {
                for arena in [from.arena, to.arena] {
                    if let Ok(region) = u8::try_from(arena) {
                        let mapped = *runner_maps[index]
                            .entry(region)
                            .or_insert_with(|| self.runners[index].maps(region));
                        if !mapped {
                            preferred_maps = false;
                            break;
                        }
                    }
                }
                if !preferred_maps {
                    break;
                }
            }

            let matched_runner = if preferred_maps {
                Some(index)
            } else {
                (0..self.runners.len()).find(|&candidate| {
                    if candidate == index {
                        return false;
                    }
                    copy.pages.iter().all(|(from, to)| {
                        [from.arena, to.arena].into_iter().all(|arena| {
                            u8::try_from(arena).is_err_and(|_| true)
                                || *runner_maps[candidate]
                                    .entry(u8::try_from(arena).unwrap_or(0))
                                    .or_insert_with(|| {
                                        self.runners[candidate]
                                            .maps(u8::try_from(arena).unwrap_or(0))
                                    })
                        })
                    })
                })
            };

            match matched_runner {
                Some(runner) => {
                    routes.push((request, Some(runner), true));
                    given.entry(runner).or_default().push(copy);
                }
                None => {
                    let regions: BTreeSet<u8> = copy
                        .pages
                        .iter()
                        .flat_map(|(from, to)| [from.arena, to.arena])
                        .filter_map(|arena| u8::try_from(arena).ok())
                        .collect();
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

        // Each runner issues its immediate device copies in one call, in the order they were
        // queued, and may defer host-tier submission closures onto the rank's copy lander.
        let mut issued = BTreeMap::new();
        let mut copied = Event::empty();
        let mut deferred = Vec::new();
        for (&runner, copies) in &given {
            let mut work = self.runners[runner].copy(copies);
            let result = std::mem::replace(work.pending.value_mut(), Ok(()));
            copied.join(work.pending);
            deferred.extend(work.deferred);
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

        let started: Vec<(RequestId, bool)> = routes
            .into_iter()
            .map(|(request, runner, runs)| {
                let ok = runs && runner.is_none_or(|runner| issued.get(&runner) == Some(&true));
                (request, ok)
            })
            .collect();
        for &(request, ok) in &started {
            if let Some((previous_set, _)) = self.copying.insert(request.0, (sequence, ok))
                && let Some(remaining) = self.copy_set_remaining.get_mut(&previous_set)
            {
                if *remaining > 1 {
                    *remaining -= 1;
                } else {
                    self.copy_set_remaining.remove(&previous_set);
                }
            }
            *self.copy_set_remaining.entry(sequence).or_insert(0) += 1;
        }
        self.land_copies(sequence, copied, deferred);
        started
    }

    /// Hands `copied` and any `deferred` host-tier copy submissions started with the batch
    /// numbered `set` to the copy lander, which submits deferred host copies off
    /// `hlse.worker.execute`, observes completion apart from every batch, and publishes its end.
    /// Work that holds nothing and defers nothing ended as it was issued, and its end is
    /// published here. A lander that cannot start or has stopped leaves submission and
    /// observation to this thread.
    fn land_copies(
        &mut self,
        set: u64,
        copied: Event<Pending>,
        deferred: Vec<crate::runner::DeferredCopy>,
    ) {
        let landing = CopyLanding {
            set,
            copied,
            deferred,
            timing: Arc::clone(&self.copy_timing),
            ends: Arc::clone(&self.ends),
            queue: Arc::clone(&self.queue),
        };
        if landing.copied.holds_nothing() && landing.deferred.is_empty() {
            landing.land();
            return;
        }
        if self.copy_lander.is_none() {
            match crate::runner::Lander::spawn(
                &format!("worker-{}-copies", self.rank),
                "starting the worker's copy lander",
                CopyLanding::land,
            ) {
                Ok(lander) => self.copy_lander = Some(lander),
                Err(error) => tracing::error!(
                    device = ?self.device,
                    %error,
                    "the copy lander did not start; the worker observes the copies' end itself"
                ),
            }
        }

        let refused = match &self.copy_lander {
            Some(lander) => lander.submit(landing).err().map(|landing| *landing),
            None => Some(landing),
        };
        if let Some(landing) = refused {
            landing.land();
        }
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

    /// Flushes any LRU or `evict_unused*` graph evictions from `graphs` into `readiness` so
    /// cross-rank `ColdReady` never mistakes an evicted bucket for still-ready. Zero-lock when no
    /// eviction occurred since the previous drain.
    fn sync_evicted(
        readiness: &capture::Readiness,
        index: usize,
        graphs: &crate::runner::graphs::Graphs,
    ) {
        for (generation, evicted) in graphs.take_evicted() {
            readiness.mark_evicted(generation, &(index, evicted));
        }
    }

    /// Schedules deduplicated asynchronous background capture + off-thread instantiation for any
    /// uncaptured cold bucket(s) required by `batch` without blocking the serving worker thread.
    fn enqueue_cold_captures(&mut self, index: usize, batch: &ScheduleOutput) {
        Self::sync_evicted(&self.readiness, index, self.runners[index].graphs());
        if let Some((_, reshaped)) = self.runners[index].reshaped() {
            Self::sync_evicted(&self.readiness, index, reshaped);
        }
        let missing = self.runners[index].missing_buckets(batch);
        if missing.is_empty() {
            return;
        }
        let capturer = match self.capturer() {
            Ok(capturer) => capturer,
            Err(error) => {
                let reason = error.to_string();
                for (bucket, target_gen) in missing {
                    self.readiness
                        .fail_cold_capture(target_gen, &(index, bucket), reason.clone());
                }
                return;
            }
        };
        let serving_gen = self.serving().ok();
        for (bucket, target_gen) in missing {
            let graphs = match self.runners[index].reshaped() {
                Some((shaped, graphs)) if shaped == target_gen => graphs,
                _ => self.runners[index].graphs(),
            };
            if graphs.is_staged_on_demand(&bucket, target_gen) {
                continue;
            }
            let key = (index, bucket);
            let Some(kernels) = self.runner_kernels(index, target_gen) else {
                let reason = format!(
                    "cold bucket {} names generation {target_gen}, which the worker does not hold",
                    key.1
                );
                tracing::warn!(
                    device = ?self.device,
                    runner = index,
                    bucket = %key.1,
                    generation = target_gen,
                    "cold bucket names generation not held by worker; running eagerly"
                );
                self.readiness.fail_cold_capture(target_gen, &key, reason);
                continue;
            };
            let serving = serving_gen
                .as_ref()
                .filter(|s| s.number() != target_gen)
                .cloned();
            if let Err(error) = capturer.enqueue_cold_capture(target_gen, kernels, serving, key) {
                tracing::warn!(
                    device = ?self.device,
                    runner = index,
                    generation = target_gen,
                    %error,
                    "failed to schedule background cold capture; step will run eagerly"
                );
            }
        }
    }

    /// Phase-1 cross-rank cold-graph staging: validates that `(number, key)` matches the runner's
    /// active lifecycle phase and moves the stashed graph into `Graphs::staged_cold` without
    /// activating replay yet. Explicitly returns [`super::completion::ColdInstallAck::Installed`]
    /// only when the graph is already active or successfully staged, and
    /// [`super::completion::ColdInstallAck::Dropped`] whenever the graph is missing, stale, or
    /// rejected so sibling ranks never activate asymmetrically.
    fn stage_cold(&mut self, number: u64, key: Key) -> super::completion::ColdInstallAck {
        use super::completion::ColdInstallAck;

        let (index, bucket) = key.clone();
        let Some(runner) = self.runners.get(index) else {
            tracing::warn!(
                device = ?self.device,
                runner = index,
                %bucket,
                generation = number,
                "dropping staged cold capture: runner index out of range"
            );
            return ColdInstallAck::Dropped;
        };
        let graphs = match runner.reshaped() {
            Some((shaped, graphs)) if shaped == number => graphs,
            _ => runner.graphs(),
        };
        Self::sync_evicted(&self.readiness, index, graphs);

        if graphs.is_installed(&bucket, number) || graphs.is_staged_on_demand(&bucket, number) {
            // Already active or Phase-1 staged on this rank: discard any duplicate stashed copy
            // and confirm ready.
            let _ = self.readiness.take_cold_for_install(number, &key);
            return ColdInstallAck::Installed;
        }
        let Some(graph) = self.readiness.take_cold_for_install(number, &key) else {
            tracing::warn!(
                device = ?self.device,
                runner = index,
                %bucket,
                generation = number,
                "reporting Dropped for cold stage: stashed cold graph is missing or superseded"
            );
            return ColdInstallAck::Dropped;
        };
        match graphs.stage_on_demand(&bucket, number, graph) {
            Ok(()) => ColdInstallAck::Installed,
            Err(error) => {
                tracing::warn!(
                    device = ?self.device,
                    runner = index,
                    %bucket,
                    generation = number,
                    %error,
                    "reporting Dropped for stale cold-captured graph that no longer matches \
                     serving generation"
                );
                ColdInstallAck::Dropped
            }
        }
    }

    /// Executes `action` (`DirectInstall`, `Activate`, or `Discard`) for cold bucket
    /// `(number, key)` between adjacent batches.
    fn install_cold(
        &mut self,
        number: u64,
        key: Key,
        action: super::completion::ColdInstallAction,
    ) -> Result<()> {
        use super::completion::ColdInstallAction;

        match action {
            ColdInstallAction::Discard { permanent } => {
                let (index, bucket) = &key;
                if let Some(runner) = self.runners.get(*index) {
                    runner.graphs().discard_staged_on_demand(bucket, number);
                    if let Some((_, reshaped)) = runner.reshaped() {
                        reshaped.discard_staged_on_demand(bucket, number);
                    }
                }
                self.readiness.discard_cold(number, &key, permanent);
                return Ok(());
            }
            ColdInstallAction::Activate => {
                let (index, bucket) = key.clone();
                let runner = self.runners.get(index).ok_or_else(|| {
                    Error::Invariant(format!(
                        "cold capture names runner {index}, and the worker holds {}",
                        self.runners.len()
                    ))
                })?;
                let graphs = match runner.reshaped() {
                    Some((shaped, graphs)) if shaped == number => graphs,
                    _ => runner.graphs(),
                };
                let activated = graphs.activate_staged_on_demand(&bucket, number);
                Self::sync_evicted(&self.readiness, index, graphs);
                match activated {
                    Ok(true) => {
                        self.readiness.ready(number, key);
                    }
                    Ok(false) => {
                        tracing::debug!(
                            device = ?self.device,
                            runner = index,
                            %bucket,
                            generation = number,
                            "staged cold graph already cleared by lockstep generation transition"
                        );
                    }
                    Err(error) => {
                        tracing::warn!(
                            device = ?self.device,
                            runner = index,
                            %bucket,
                            generation = number,
                            %error,
                            "dropping stale staged cold graph during activation"
                        );
                    }
                }
                return Ok(());
            }
            ColdInstallAction::DirectInstall => {}
        }

        let Some(graph) = self.readiness.take_cold_for_install(number, &key) else {
            return Ok(());
        };
        let (index, bucket) = key.clone();
        let runner = self.runners.get(index).ok_or_else(|| {
            Error::Invariant(format!(
                "cold capture names runner {index}, and the worker holds {}",
                self.runners.len()
            ))
        })?;
        let graphs = match runner.reshaped() {
            Some((shaped, graphs)) if shaped == number => graphs,
            _ => runner.graphs(),
        };
        let installed = graphs.install_on_demand(&bucket, number, graph);
        Self::sync_evicted(&self.readiness, index, graphs);
        match installed {
            Ok(()) => {
                self.readiness.ready(number, key);
            }
            Err(error) => {
                tracing::warn!(
                    device = ?self.device,
                    runner = index,
                    %bucket,
                    generation = number,
                    %error,
                    "dropping stale cold-captured graph that no longer matches serving \
                     generation"
                );
            }
        }
        Ok(())
    }

    /// Warms up: hands the active startup buckets of each runner to the capture thread under the
    /// serving generation. Any uncaptured bucket is captured lazily on first demand.
    fn capture(
        &mut self,
        background: &Background,
        profile: crate::runner::buckets::WarmupProfile,
    ) -> Result<()> {
        let kernels = self.serving()?;
        let number = kernels.number();

        // What a runner captures itself is captured first, on this thread, before any request.
        for runner in &mut self.runners {
            runner
                .warm(background)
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

        let hot_len = buckets.len();
        self.queue.note(format!(
            "warming up: {hot_len} active buckets passed to the capture thread"
        ));
        let buckets = buckets
            .into_iter()
            .map(|(key, held)| (key, held, true))
            .collect();
        self.hand_with_retargets(
            kernels,
            None,
            (Vec::new(), buckets, Vec::new()),
            (capture::Instances::new(), false),
            (hot_len, false),
        )
        .inspect_err(|error| self.readiness.fail(number, error.to_string()))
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
    fn prepare(
        &mut self,
        background: &Background,
        next: &Arc<Generation>,
        change: Change,
    ) -> Result<()> {
        let number = next.number();
        // Cancel only currently in-flight background cold captures of older serving generations so
        // the capture thread transitions promptly to `next` without pausing new cold captures on the
        // live serving epoch between `Prepare` and `Commit`.
        self.capturer()?.cancel_background_older_than(number);
        self.prepare_inner(background, next, change)
    }

    fn prepare_inner(
        &mut self,
        background: &Background,
        next: &Arc<Generation>,
        change: Change,
    ) -> Result<()> {
        let number = next.number();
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
        let mut preplans = Vec::new();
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
            let mut prepared = match self.prepare_runner(
                background,
                index,
                next,
                reshape.as_deref(),
                remodel,
                recapture,
            ) {
                Ok(prepared) => prepared,
                Err(error) => {
                    self.rollback_prepared_runners(index + 1, number);
                    return Err(error);
                }
            };
            preplans.extend(prepared.preplans);
            let split = prepared.hot_sent.min(prepared.sent.len());
            let rest = prepared.sent.split_off(split);
            hot_buckets.extend(prepared.sent);
            cold_buckets.extend(rest);
            retargets.extend(prepared.retargets);
            foreground_retargets += prepared.hot_retargets;
            if let Some(shaped) = prepared.instances {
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
            preplans = preplans.len(),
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
            (preplans, buckets, retargets),
            (instances, recapture),
            (foreground, force_replan),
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
        self.refresh_runner_index();
        Ok(())
    }

    /// Rolls back preparation state on runners `0..count` after a preparation error.
    fn rollback_prepared_runners(&mut self, count: usize, number: u64) {
        for earlier in &mut self.runners[..count] {
            let _ = earlier.rollback_resource(crate::runner::Resource::Model, number);
            let given_back = earlier
                .rollback_resource(crate::runner::Resource::Shape, number)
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
                let graphs = self.runners[index].graphs();
                let evicted = graphs.evict_unused_matching(|bucket| captured.contains(bucket));
                Self::sync_evicted(&self.readiness, index, graphs);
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
                graphs.stage_retarget_profiles(number, sources.replaced.clone());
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
                foreground += active.max(1).min(runner_total);
            }
            copies.push(runner_retargets.len());
            retargets.extend(runner_retargets);
            buckets.extend(order.into_iter().map(|bucket| {
                let launches = held.remove(&bucket);
                ((index, bucket), launches, false)
            }));
        }

        let rank = self.rank;
        let ranks = self.watermark.ranks();
        let preplans: Vec<Key> = self
            .runners
            .iter()
            .enumerate()
            .flat_map(|(index, runner)| sharded_preplans(index, &runner.buckets(), rank, ranks))
            .collect();

        tracing::info!(
            device = ?self.device,
            generation = number,
            preplans = preplans.len(),
            copied = ?copies,
            captured = buckets.len(),
            foreground,
            "a generation of other kernel sources queued background graph retargets"
        );
        if let Err(error) = self.hand_with_retargets(
            Arc::clone(next),
            Some(serving),
            (preplans, buckets, retargets),
            (capture::Instances::new(), false),
            (foreground, false),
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
        Ok(())
    }

    /// Begins `next` on runner `index` ([`Thread::prepare`]): returns the buckets to capture,
    /// any ABI-compatible `Graph::with_functions` retarget plans, optional shaped/model forward
    /// instances for the capture thread, and `(hot_captures, hot_retargets)` foreground counts.
    fn prepare_runner(
        &mut self,
        background: &Background,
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
            if !runner.prepare_resource(
                background,
                number,
                crate::runner::PrepareConfig::Model(model),
            )? {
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
                Self::sync_evicted(&self.readiness, index, graphs);
                for bucket in &evicted {
                    changed.remove(bucket);
                    retarget_maps.remove(bucket);
                }
            }
            let uses = graphs.uses_snapshot();
            let order = graphs.prepare(changed.keys().cloned().collect(), Arc::clone(next))?;
            // Candidate capture instances profiled every bucket of the new model under
            // `keyed(serving, sources)`; stamp their tables with `number` so trial preplans and
            // cold captures see them as current, and stage them on the serving graphs for atomic
            // adoption at `Graphs::commit(number)` (discarded on rollback).
            profiled
                .instances
                .0
                .graphs()
                .stamp_profile_generation(number);
            graphs.stage_profiles(number, profiled.instances.0.graphs().profiles());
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
                unserved_sent.max(active_sent.max(1)).min(sent.len())
            };
            let active_retargets = retargets
                .iter()
                .filter(|((_, b), _)| uses.get(b).copied().unwrap_or(0) > 0)
                .count();
            let hot_retargets = if retargets.is_empty() {
                0
            } else {
                active_retargets.max(1).min(retargets.len())
            };
            let preplans = sharded_preplans(index, &profiled.instances.0.buckets(), rank, ranks);
            return Ok(PreparedRunner {
                preplans,
                sent,
                retargets,
                instances: Some(profiled.instances),
                hot_sent,
                hot_retargets,
            });
        }

        let region = reshape.map(|reshape| reshape.regions.get(index).cloned().unwrap_or_default());
        let shaped = match (reshape, region) {
            (Some(reshape), Some(region)) => {
                // The storage booked for the shape's own step pages and for its other private
                // allocations passes to the runner, which maps it or gives it back.
                let pages = reshape
                    .pages
                    .get(index)
                    .and_then(|booked| service::lock(booked).take());
                let private = reshape
                    .private
                    .get(index)
                    .and_then(|booked| service::lock(booked).take());
                runner.prepare_resource(
                    background,
                    number,
                    crate::runner::PrepareConfig::Shape {
                        options: &reshape.options,
                        model: reshape.model.as_ref(),
                        kernels: Arc::clone(next),
                        region,
                        pages,
                        private,
                    },
                )?
            }
            _ => false,
        };
        if !shaped {
            // Drop un-launched startup buckets while actively serving so live generation updates
            // only recapture active buckets; evicted buckets capture on demand if ever needed.
            let graphs = runner.graphs();
            let _ = graphs.evict_unused();
            Self::sync_evicted(&self.readiness, index, graphs);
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
                active.max(1).min(order.len())
            };
            let sent = order
                .into_iter()
                .map(|bucket| {
                    let launches = held.remove(&bucket);
                    ((index, bucket), launches, false)
                })
                .collect();
            let preplans = sharded_preplans(index, &runner.buckets(), rank, ranks);
            return Ok(PreparedRunner {
                preplans,
                sent,
                retargets: Vec::new(),
                instances: None,
                hot_sent,
                hot_retargets: 0,
            });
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
        // The shape's graphs hold the planning region its measure sized (`Graphs::over`).
        let ((capture, planning), all_buckets) = runner.reshaped_capture_pair(background)?;
        let (ordered, hot_count) =
            crate::runner::buckets::order_for_update(&all_buckets, &uses, rank, ranks, true);
        let examined = adopted_profiles.is_some();
        let sent = ordered
            .into_iter()
            .map(|bucket| ((index, bucket), None, examined))
            .collect();
        let preplans = sharded_preplans(index, &all_buckets, rank, ranks);
        Ok(PreparedRunner {
            preplans,
            sent,
            retargets: Vec::new(),
            instances: Some((capture, planning)),
            hot_sent: hot_count,
            hot_retargets: 0,
        })
    }

    fn hand_with_retargets(
        &mut self,
        kernels: Arc<Generation>,
        serving: Option<Arc<Generation>>,
        (preplans, buckets, retargets): (
            Vec<Key>,
            Vec<capture::Handed>,
            Vec<(Key, crate::runner::graphs::RetargetPlan)>,
        ),
        (instances, recapture): (capture::Instances, bool),
        (foreground, force_replan): (usize, bool),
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
        self.readiness
            .begin_with_preplans(number, order, fresh, foreground, !preplans.is_empty());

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
            preplans,
            buckets,
            retargets,
            instances,
            recapture,
            force_replan,
            resident,
            cancelled,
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
        // Symmetric pre-plan guard with `Thread::switch`: partial bucket switches must never
        // bypass unfinished or failed `Work::preplans` for `number`.
        self.readiness.wait_preplans_ready(number)?;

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
        // Ensure every independent native-plan tier (`Work::preplans`) has finished cleanly on the
        // isolated planning stream before switching any runner to `number`. Normally `ready_first`
        // already waited through `Readiness::wait`, making this a fast check; when `order` is
        // empty (e.g. cold-only `Change::Model` or a direct `switch`), this guarantees no live
        // collective eager forward can ever enter with an un-planned shape or a failed pre-plan.
        self.readiness.wait_preplans_ready(number)?;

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

        // Track every side effect per runner so any mid-loop failure cleanly compensates prior
        // runners in reverse order without leaving a split generation state.
        let mut applied: Vec<(usize, bool, bool, bool)> = Vec::with_capacity(self.runners.len());
        for index in 0..self.runners.len() {
            let runner = &mut self.runners[index];
            let step = (|| -> Result<(bool, bool, bool)> {
                let reshaped = runner
                    .reshaped()
                    .is_some_and(|(shaped, _)| shaped == number);
                if reshaped {
                    runner.switch_resource(crate::runner::Resource::Shape, number)?;
                    Ok((true, false, false))
                } else {
                    runner.graphs().switch(number)?;
                    if let Err(error) =
                        runner.switch_resource(crate::runner::Resource::Model, number)
                    {
                        let _ = runner.graphs().rollback(number);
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
                            let _ =
                                earlier.rollback_resource(crate::runner::Resource::Model, number);
                        }
                        if reshaped {
                            let _ =
                                earlier.rollback_resource(crate::runner::Resource::Shape, number);
                        } else if switched_graphs {
                            let _ = earlier.graphs().rollback(number);
                        }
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
    fn commit(
        &mut self,
        background: &Background,
        number: u64,
        submission: &Arc<SubmissionState>,
    ) -> Result<bool> {
        let mut committed = Ok(());
        let mut renew = Vec::new();
        let mut retired = Vec::new();
        for index in 0..self.runners.len() {
            match self.commit_runner(index, number) {
                Ok(outcome) => {
                    if outcome.committed {
                        renew.push(index);
                    }
                    if let Some(state) = outcome.retired {
                        retired.push(state);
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
            self.readiness.commit_generation(number);
            self.readiness.forget(number);
        }
        self.queue.set_functions(self.served_functions());
        self.refresh_runner_index();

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
                    let pair = runner.capture_pair(
                        graphs.beside()?,
                        super::planning(background, runner.as_ref())?,
                    )?;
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

        if actions.is_empty() && retired.is_empty() {
            return committed.map(|()| false);
        }

        let capturer = match self.capturer() {
            Ok(capturer) => capturer,
            Err(error) => {
                crate::reaper::reap(retired);
                return match committed {
                    Err(prior) => Err(prior),
                    Ok(()) => Err(error),
                };
            }
        };
        let in_flight = self.queue.take_in_flight();
        let completion = capture::CommitCompletion::new(Arc::clone(submission), in_flight);
        capturer.finish_commit(number, actions, retired, committed.err(), completion);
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
    fn commit_runner(&mut self, index: usize, number: u64) -> Result<crate::runner::Committed> {
        let runner = self
            .runners
            .get_mut(index)
            .ok_or_else(|| Error::Invariant(format!("the worker holds no runner {index}")))?;
        let shape = runner.commit_resource(crate::runner::Resource::Shape, number)?;
        if shape.committed {
            return Ok(shape);
        }
        runner.graphs().commit(number)?;
        runner.commit_resource(crate::runner::Resource::Model, number)
    }

    /// Rolls generation `number` back on every runner: the capture thread examines no further
    /// bucket of it, and its readiness fails.
    fn rollback(&mut self, number: u64) -> Result<()> {
        // A preparation that a runner refused left nothing of the generation here, and the
        // engine rolls a failed update back on every device alike.
        if !self.holds_generation(number) {
            return Ok(());
        }
        // Only retire and drain `number` on the capture thread when at least one runner has an
        // uncommitted update (preparing or trial) for `number`. A rollback targeting an already
        // committed steady generation is refused by the runners below without retiring it.
        // A runner that switched to the generation's shape holds the trial itself: the shape's
        // graphs are the runner's own by then and serve the generation steadily.
        let rollbackable = self.runners.iter().any(|runner| {
            runner
                .reshaped()
                .is_some_and(|(shaped, _)| shaped == number)
                || runner.trial_shape() == Some(number)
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
        for runner in &mut self.runners {
            let model_rolled = runner.rollback_resource(crate::runner::Resource::Model, number);
            let graphs_rolled = runner
                .rollback_resource(crate::runner::Resource::Shape, number)
                .and_then(|served| match served {
                    true => Ok(()),
                    false => runner.graphs().rollback(number),
                });
            if rolled_back.is_ok() {
                rolled_back = model_rolled.and(graphs_rolled).map(|_| ());
            }
        }

        // The generation's kernels go with its graphs, unless it is the one that still serves:
        // a rollback the graphs refused.
        let serves = self
            .runners
            .iter()
            .any(|runner| runner.graphs().generation() == number);
        if !serves {
            self.readiness.forget(number);
        }
        self.queue.set_functions(self.served_functions());
        self.refresh_runner_index();
        rolled_back
    }

    /// Looks up generation `number` on runner `index` (from its serving graphs or its prepared
    /// reshaped graphs).
    fn runner_kernels(&self, index: usize, number: u64) -> Option<Arc<Generation>> {
        let runner = self.runners.get(index)?;
        runner.graphs().generation_kernels(number).or_else(|| {
            runner
                .reshaped()
                .filter(|(shaped, _)| *shaped == number)
                .and_then(|(_, graphs)| graphs.generation_kernels(number))
        })
    }

    /// Whether any runner currently holds generation `number` (serving, prepared, or reshaped).
    fn holds_generation(&self, number: u64) -> bool {
        (0..self.runners.len()).any(|index| self.runner_kernels(index, number).is_some())
    }

    /// The generation the runners serve whole. Refuses with [`Error::Invariant`] if runners
    /// disagree on their serving generation.
    fn serving(&self) -> Result<Arc<Generation>> {
        let first = self
            .runners
            .first()
            .ok_or(Error::State("the worker holds no runner"))?;
        let expected = first.graphs().generation();
        for (index, runner) in self.runners.iter().enumerate().skip(1) {
            let actual = runner.graphs().generation();
            if actual != expected {
                return Err(Error::Invariant(format!(
                    "worker runners are split across generations: runner 0 serves {expected}, \
                     runner {index} serves {actual}"
                )));
            }
        }
        Ok(first.graphs().kernels())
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
    fn quiesce(&mut self, background: &Background) -> Result<(Option<Quiet>, Event<Completed>)> {
        let quiet = match self.device {
            Some(device) => Some(platform::quiesce(background, device)?),
            None => None,
        };
        let mut pending = Event::empty();
        for carried in self.moved.values_mut() {
            for move_copy in std::mem::take(&mut carried.copies) {
                pending.join(move_copy);
            }
        }
        Ok((quiet, pending.wait()?))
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
                self.release_waiting_peers();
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

    /// Permanently closes every runner's collective launch barriers and ends the meetings its
    /// eager forwards wait in (`ops::collective::Meeting`), so peer ranks cannot hang waiting
    /// for this rank after a sticky error or worker shutdown.
    fn release_waiting_peers(&self) {
        for runner in &self.runners {
            let graphs = runner.graphs();
            for barrier in graphs.all_launch_barriers() {
                barrier.close();
            }
            for meeting in graphs.meetings() {
                meeting.end("a rank of the group stopped serving");
            }
        }
    }

    fn build_runner_index(runners: &[Box<dyn Runner>]) -> HashMap<String, usize> {
        let mut index = HashMap::new();
        for (idx, runner) in runners.iter().enumerate() {
            for function in runner.functions() {
                index.entry(function.clone()).or_insert(idx);
            }
            for function in runner.reshaped_functions() {
                index.entry(function.clone()).or_insert(idx);
            }
        }
        index
    }

    fn refresh_runner_index(&mut self) {
        self.runner_by_function = Self::build_runner_index(&self.runners);
    }

    /// The runner that serves `function`.
    fn runner_of(&self, function: &str) -> Result<usize> {
        self.runner_by_function
            .get(function)
            .copied()
            .ok_or_else(|| {
                Error::Invariant(format!(
                    "no runner of this worker serves function {function:?}"
                ))
            })
    }
}

impl Drop for Thread {
    fn drop(&mut self) {
        // Dynamically closes every current runner's collective launch barriers and ends its
        // meetings on panic/unwind so peer ranks waiting on barriers added after startup (e.g.
        // reshape/remodel) or in a meeting wake promptly.
        self.release_waiting_peers();
    }
}

#[cfg(test)]
mod renewal_tests {
    use super::*;

    #[test]
    fn renewal_slot_deduplicates_wakes_waiters_and_recovers_from_unwind() {
        let slot = Arc::new(RenewalSlot::default());
        let any_ready = Arc::new(AtomicBool::new(false));

        assert!(!slot.is_in_flight());
        assert!(slot.begin());
        assert!(slot.is_in_flight());
        assert!(
            !slot.begin(),
            "concurrent renewal on the same runner must be deduplicated"
        );

        let waiter_slot = Arc::clone(&slot);
        let waiter = std::thread::spawn(move || waiter_slot.wait_and_drain());

        // Simulate a `renew-graphs` thread unwinding unexpectedly: `FinishRenewal::drop` must
        // clear `in_flight` and wake the waiting worker thread.
        let unwind_slot = Arc::clone(&slot);
        let unwind_ready = Arc::clone(&any_ready);
        let panicker = std::thread::spawn(move || {
            let _guard = FinishRenewal {
                slot: unwind_slot,
                any_ready: unwind_ready,
                ready: Vec::new(),
            };
            panic!("simulated renew-graphs unwind");
        });
        assert!(panicker.join().is_err());

        let drained = waiter.join().expect("waiter must wake after unwind");
        assert!(drained.is_empty());
        assert!(!slot.is_in_flight());
        assert!(!any_ready.load(Ordering::Acquire));
        assert!(
            slot.begin(),
            "slot must accept a new renewal once cleared after unwind"
        );
        slot.finish(Vec::new(), &any_ready);
        assert!(!slot.is_in_flight());
    }
}
