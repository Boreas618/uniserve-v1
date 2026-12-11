//! The worker's queue: its jobs in submission order, the job in flight, and the close.
//!
//! Every thread that has work for a device submits a [`Job`] here and holds the
//! [`Submission`] it gets back; the device's worker thread takes the jobs one at a time, in the
//! order they were submitted, and blocks on the queue while it holds none. The queue keeps three
//! things true:
//!
//! - **Order.** A job is taken after every job submitted before it. A job of several turns (a
//!   warm-up, a generation being prepared) goes back to the tail after each
//!   turn, so whatever was submitted meanwhile runs between two of its turns, and its
//!   submission completes with its last turn. A batch whose work runs on another thread (host
//!   work on a thread pool, or a step a runner's lander lands) is held aside after its first
//!   turn and, once that work ended ([`Queue::resume`]), takes its place again among the jobs by
//!   its submission: before every job submitted after it, so its settling turn waits for none of
//!   them, and after those submitted before it.
//! - **The job in flight.** From the moment the worker takes a job until it posts the job's
//!   completion, the queue states what the worker is performing and since when. The control
//!   thread reads it without waiting for the worker: the watchdog for a job that stopped making
//!   progress, a stall report for the bucket or operator it stopped in. A failed job's error
//!   carries the same statement ([`crate::worker::Error::InFlight`]). A batch held aside for its
//!   work stays in flight until that work ended: the device computes it while the worker
//!   performs other jobs, or none, and a step whose completion never arrives is a job that
//!   stopped making progress like one the worker stopped inside ([`Queue::in_flight`]).
//! - **The close.** A closed queue takes no job, and the jobs it still held end as cancelled, so
//!   a thread waiting on one of them is woken.
//!
//! A batch is refused where it is submitted when no runner of the worker serves its phase: a
//! job in the queue is one the worker can perform.

use std::collections::VecDeque;
use std::sync::{Arc, Condvar, Mutex};
use std::time::Instant;

use crate::batch::{BatchId, BatchOutput, ScheduleOutput};
use crate::runner::buckets::Bucket;
use arc_swap::{ArcSwap, ArcSwapOption};
use storage::runtime::{Request, RequestId};

use super::Job;
use crate::worker::completion::{Fault, Status, Submission, SubmissionId, SubmissionState};
use crate::worker::{Error, Result};
use service::lock;

/// Disjoint key identifying a parked job waiting for off-thread completion.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ParkKey {
    /// A numbered batch waiting for overlapped device or host-pool landing.
    Batch(u64),
    /// A [`Job::Stamp`] waiting for its state-ring settle event to pass on the device.
    Stamp(u64),
}

/// The jobs of one worker, in submission order.
pub(crate) struct Queue {
    /// The function names the worker's runners serve: what a submitted batch is checked against. A
    /// kernel generation whose shapes serve other functions adds theirs from its preparation until
    /// its commit or rollback leaves the functions of the shapes that serve
    /// ([`Queue::set_functions`]): the batches of either shape reach the worker in order around
    /// the switch. Stored in an [`ArcSwap`] for lock-free reads on `submit`.
    functions: ArcSwap<Vec<String>>,
    /// Lock-free mirror of `longest(&state).map(|w| (w.since, w.batch))`, updated under `state`
    /// only when the oldest in-flight job changes so the control watchdog reads [`Queue::in_flight`]
    /// without contending on `state`.
    oldest: ArcSwapOption<(Instant, Option<BatchId>)>,
    state: Mutex<State>,
    /// Signalled when a job is queued or the queue closes: what an idle worker blocks on.
    ready: Condvar,
}

struct State {
    /// The number of the next submission.
    next: u64,
    pending: VecDeque<Entry>,
    in_flight: Option<InFlight>,
    /// Set by [`Queue::begin_close`] to reject new submissions and drain queued/parked jobs while
    /// keeping idle workers parked inside [`Queue::next`] until [`Queue::finish_close`] sets
    /// `closed = true`.
    closing: bool,
    closed: bool,
    /// The remainders of jobs whose work runs on another thread, each under its [`ParkKey`],
    /// with the job's first turn as it was in flight: the job stays in flight until its work ended.
    parked: Vec<(ParkKey, Entry, InFlight)>,
    /// Keys whose off-thread work ended before their remainder was held aside.
    resumed: Vec<ParkKey>,
    /// Active cross-host prepare gate currently awaited by the worker thread, aborted immediately
    /// on [`Queue::begin_close`] so shutdown can never hang behind a remote prepare barrier.
    waiting_prepare: Option<Arc<super::PrepareGate>>,
}

/// Atomic snapshot returned by [`Queue::begin_close`] under the queue mutex so multi-rank shutdown
/// observes in-flight execution and cancelled batches with zero TOCTOU window.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct CloseReport {
    /// Whether the worker held an active in-flight turn (running turn or parked off-thread work)
    /// when closure began.
    pub(crate) in_flight: bool,
    /// Whether beginning closure cancelled at least one pending or parked batch execution turn
    /// (`Job::Execute` or `Job::Resume`).
    pub(crate) cancelled_execute: bool,
}

/// One job in the queue, with the completion its submitter waits on.
pub(super) struct Entry {
    pub(super) job: Job,
    pub(super) submission: Arc<SubmissionState>,
    /// When the job was submitted: where a batch's queued time starts.
    pub(super) submitted: Instant,
    /// The job's place among the queue's submissions.
    pub(super) number: u64,
}

/// What the worker is performing, captured without hot-path string formatting and formatted lazily
/// only on stall inspection or error reporting.
struct InFlight {
    /// When the worker took the job's current turn.
    since: Instant,
    /// The batch the job belongs to, when it executes or shadows one.
    batch: Option<BatchId>,
    /// Lightweight structured description of the job (or an explicit note from [`Queue::note`]).
    activity: Activity,
    /// Whether this batch was parked waiting for off-thread work to end.
    waiting: bool,
}

enum Activity {
    Execute(Arc<ScheduleOutput>),
    Resume(Arc<ScheduleOutput>),
    Pass(u64),
    Map(RequestId),
    Stamp(usize),
    FinishStamp(usize),
    AttachHostRegions(usize),
    DetachHostRegions(usize),
    Capture,
    Prepare(u64),
    Captured(u64, usize, Bucket),
    StageCold(u64, usize, Bucket),
    InstallCold(u64, usize, Bucket),
    SwitchBuckets(u64, usize),
    Switch(u64),
    Commit(u64),
    Rollback(u64),
    SanitizerSlot(u64),
    Control(String),
    Note(String),
}

impl Activity {
    fn from_job(job: &Job) -> Self {
        match job {
            Job::Execute { batch, .. } => Self::Execute(Arc::clone(batch)),
            Job::Resume { batch, .. } => Self::Resume(Arc::clone(batch)),
            Job::Pass { sequence, .. } => Self::Pass(*sequence),
            Job::Map { id, .. } => Self::Map(*id),
            Job::Stamp(requests) => Self::Stamp(requests.len()),
            Job::FinishStamp { requests, .. } => Self::FinishStamp(requests.len()),
            Job::AttachHostRegions { regions, .. } => Self::AttachHostRegions(regions.len()),
            Job::DetachHostRegions(regions) => Self::DetachHostRegions(regions.len()),
            Job::Capture { .. } => Self::Capture,
            Job::Prepare(next, _) => Self::Prepare(next.number()),
            Job::Captured { generation, key } => Self::Captured(*generation, key.0, key.1.clone()),
            Job::StageCold {
                generation, key, ..
            } => Self::StageCold(*generation, key.0, key.1.clone()),
            Job::InstallCold {
                generation, key, ..
            } => Self::InstallCold(*generation, key.0, key.1.clone()),
            Job::SwitchBuckets(number, keys) => Self::SwitchBuckets(*number, keys.len()),
            Job::Switch(number) => Self::Switch(*number),
            Job::Commit(number) => Self::Commit(*number),
            Job::Rollback(number) => Self::Rollback(*number),
            Job::SanitizerSlot(ticket) => Self::SanitizerSlot(ticket.token),
            Job::Control { label, .. } => Self::Control(label.clone()),
        }
    }

    fn describe(&self, waiting: bool) -> String {
        let base = match self {
            Self::Execute(batch) => format!(
                "executing batch {} of function {:?} ({})",
                batch.id.0, batch.function, batch.shape
            ),
            Self::Resume(batch) => format!(
                "ending batch {} of function {:?} ({}) after its host work",
                batch.id.0, batch.function, batch.shape
            ),
            Self::Pass(sequence) => {
                format!("passing job {sequence}, which another rank runs alone")
            }
            Self::Map(id) => format!(
                "mapping the completion of request {} into the block tables",
                id.0
            ),
            Self::Stamp(count) => format!("applying and stamping {count} requests"),
            Self::FinishStamp(count) => {
                format!("finishing settle for {count} stamped requests")
            }
            Self::AttachHostRegions(count) => {
                format!("registering {count} temporary host regions on the block tables")
            }
            Self::DetachHostRegions(count) => {
                format!("removing {count} temporary host regions from the block tables")
            }
            Self::Capture => "warming up: capturing the runners' active buckets".to_owned(),
            Self::Prepare(number) => format!("preparing generation {number}"),
            Self::Captured(generation, runner, bucket) => {
                format!("installing bucket {bucket} of runner {runner} for generation {generation}")
            }
            Self::StageCold(generation, runner, bucket) => {
                format!(
                    "staging cold bucket {bucket} of runner {runner} for generation {generation}"
                )
            }
            Self::InstallCold(generation, runner, bucket) => {
                format!(
                    "installing cold bucket {bucket} of runner {runner} for generation {generation}"
                )
            }
            Self::SwitchBuckets(number, count) => {
                format!("switching {count} buckets to generation {number}")
            }
            Self::Switch(number) => format!("switching to generation {number}"),
            Self::Commit(number) => format!("committing generation {number}"),
            Self::Rollback(number) => format!("rolling back generation {number}"),
            Self::SanitizerSlot(token) => format!("executing sanitizer slot {token}"),
            Self::Control(label) | Self::Note(label) => label.clone(),
        };
        if waiting {
            format!("{base}, waiting for the work it started to end")
        } else {
            base
        }
    }
}

impl InFlight {
    fn from_job(job: &Job) -> Self {
        Self {
            since: Instant::now(),
            batch: job.batch().map(|batch| batch.id),
            activity: Activity::from_job(job),
            waiting: false,
        }
    }

    fn describe(&self) -> String {
        self.activity.describe(self.waiting)
    }
}

impl State {
    /// Puts `entry`, the remainder of a batch whose work on another thread ended, before the
    /// first queued job submitted after it.
    fn take_back(&mut self, entry: Entry) {
        let at = self
            .pending
            .iter()
            .position(|queued| queued.number > entry.number)
            .unwrap_or(self.pending.len());
        self.pending.insert(at, entry);
    }
}

impl Queue {
    /// An open queue for a worker whose runners serve `functions`.
    pub(super) fn new(functions: Vec<String>) -> Arc<Self> {
        Arc::new(Self {
            functions: ArcSwap::from_pointee(functions),
            oldest: ArcSwapOption::empty(),
            state: Mutex::new(State {
                next: 0,
                pending: VecDeque::new(),
                in_flight: None,
                closing: false,
                closed: false,
                parked: Vec::new(),
                resumed: Vec::new(),
                waiting_prepare: None,
            }),
            ready: Condvar::new(),
        })
    }

    /// Publishes the oldest in-flight job's `(since, batch)` to the lock-free [`Self::oldest`]
    /// mirror while holding `state`. Avoids allocating when the oldest entry is unchanged.
    fn sync_oldest(&self, state: &State) {
        let next = longest(state).map(|in_flight| (in_flight.since, in_flight.batch));
        let current = self.oldest.load().as_deref().copied();
        if current != next {
            self.oldest.store(next.map(Arc::new));
        }
    }

    /// The function names the worker's runners serve, in the runners' order.
    pub(crate) fn functions(&self) -> Vec<String> {
        self.functions.load().as_ref().clone()
    }

    /// States the function names the worker's runners serve from here on: what a batch submitted
    /// after this returns is checked against.
    pub(super) fn set_functions(&self, functions: Vec<String>) {
        self.functions.store(Arc::new(functions));
    }

    /// Queues `job` behind every job submitted before it and returns the submission that
    /// completes when the worker has performed the job: with what the job returns
    /// ([`Submission`]).
    ///
    /// # Errors
    ///
    /// [`Error::Invalid`] for a batch whose function no runner of the worker serves, and
    /// [`Error::State`] once the queue is closed.
    pub(super) fn submit(&self, job: Job) -> Result<Submission> {
        if let Some(batch) = job.batch() {
            let functions = self.functions.load();
            if !functions
                .iter()
                .any(|served| served == batch.function.as_ref())
            {
                return Err(Error::Invalid(format!(
                    "no runner of this worker serves function {:?} of batch {}; its runners serve \
                     {:?}",
                    batch.function, batch.id.0, **functions
                )));
            }
        }

        let mut state = lock(&self.state);
        if state.closing || state.closed {
            return Err(Error::State("the worker's queue is closed"));
        }

        let number = state.next;
        let (submission, completion) = Submission::pending(SubmissionId(number));
        state.next += 1;
        state.pending.push_back(Entry {
            job,
            submission: completion,
            submitted: Instant::now(),
            number,
        });
        drop(state);

        self.ready.notify_one();
        Ok(submission)
    }

    /// Takes the next job, which is in flight from here on; blocks while the queue holds none.
    /// `None` once the queue is closed.
    pub(super) fn next(&self) -> Option<Entry> {
        let mut state = lock(&self.state);

        loop {
            if !state.closing
                && let Some(entry) = state.pending.pop_front()
            {
                state.in_flight = Some(InFlight::from_job(&entry.job));
                self.sync_oldest(&state);
                return Some(entry);
            }
            if state.closed {
                return None;
            }

            state = service::wait(&self.ready, state);
        }
    }

    /// States what the job in flight is at: the bucket it captures, the operator it compares.
    pub(super) fn note(&self, activity: String) {
        let replaced = {
            let mut state = lock(&self.state);
            state.in_flight.as_mut().map(|in_flight| {
                in_flight.waiting = false;
                std::mem::replace(&mut in_flight.activity, Activity::Note(activity))
            })
        };
        drop(replaced);
    }

    /// Ends the turn of the job in flight and puts `entry`, the job's remainder, at the tail: its
    /// submission completes with a later turn. In a queue closed meanwhile the job ends as
    /// cancelled.
    pub(super) fn requeue(&self, entry: Entry) {
        let prev = {
            let mut state = lock(&self.state);
            let prev = state.in_flight.take();

            if state.closing || state.closed {
                self.sync_oldest(&state);
                drop(state);
                drop(prev);
                entry.submission.finish(Status::Cancelled);
                return;
            }

            state.pending.push_back(entry);
            self.sync_oldest(&state);
            prev
        };
        drop(prev);
        self.ready.notify_one();
    }

    /// Ends the turn of the job in flight, which started off-thread work keyed by `key`, and holds
    /// `entry`, the job's remainder, aside until that work ended ([`Queue::resume`]): it then
    /// takes its place by its submission. Until then the job stays in flight, since its first turn
    /// was taken. In a queue closed meanwhile the job ends as cancelled.
    pub(super) fn park(&self, key: ParkKey, entry: Entry) {
        let mut notify = false;
        let dropped_turn = {
            let mut state = lock(&self.state);
            let turn = state.in_flight.take();

            if state.closing || state.closed {
                self.sync_oldest(&state);
                drop(state);
                drop(turn);
                entry.submission.finish(Status::Cancelled);
                return;
            }

            // The work may have ended before its first turn did.
            match state.resumed.iter().position(|resumed| *resumed == key) {
                Some(at) => {
                    state.resumed.swap_remove(at);
                    state.take_back(entry);
                    self.sync_oldest(&state);
                    notify = true;
                    turn
                }
                None => {
                    // The worker took the job's first turn, so its statement exists; the instant
                    // stands in only for a park no turn preceded.
                    let mut work = turn.unwrap_or_else(|| InFlight::from_job(&entry.job));
                    work.waiting = true;
                    state.parked.push((key, entry, work));
                    self.sync_oldest(&state);
                    None
                }
            }
        };
        drop(dropped_turn);
        if notify {
            self.ready.notify_one();
        }
    }

    /// The off-thread work keyed by `key` ended: the job's remainder takes its place among the
    /// jobs by its submission (module documentation), now or when its turn holds it aside. The
    /// thread the work ended on calls it.
    pub(super) fn resume(&self, key: ParkKey) {
        let mut notify = false;
        let dropped_work = {
            let mut state = lock(&self.state);
            if state.closing || state.closed {
                return;
            }

            match state
                .parked
                .iter()
                .position(|(parked, _, _)| *parked == key)
            {
                Some(at) => {
                    let (_, entry, work) = state.parked.swap_remove(at);
                    state.take_back(entry);
                    self.sync_oldest(&state);
                    notify = true;
                    Some(work)
                }
                None => {
                    state.resumed.push(key);
                    None
                }
            }
        };
        drop(dropped_work);
        if notify {
            self.ready.notify_one();
        }
    }

    /// Clears the worker thread's current `in_flight` slot when a control job (such as
    /// `Job::Commit`) hands its tail renewal and teardown work off to the capture thread so the
    /// worker immediately resumes serving batches. Returns the in-flight description for error
    /// context on asynchronous completion.
    pub(super) fn take_in_flight(&self) -> Option<String> {
        let in_flight = {
            let mut state = lock(&self.state);
            let prev = state.in_flight.take();
            self.sync_oldest(&state);
            prev
        };
        in_flight.map(|in_flight| in_flight.describe())
    }

    /// Posts the completion of the job in flight, whose submission is `submission`. A failure is
    /// posted with the work that was in flight when it was taken, in the error.
    pub(super) fn complete(
        &self,
        submission: Arc<SubmissionState>,
        result: Result<(BatchOutput, Vec<Request>)>,
    ) {
        let in_flight = {
            let mut state = lock(&self.state);
            let prev = state.in_flight.take();
            self.sync_oldest(&state);
            prev
        };

        let status = match result {
            Ok(returned) => Status::Success(returned),
            Err(error) => {
                let error = match in_flight {
                    Some(in_flight) => Error::in_flight(in_flight.describe(), error),
                    None => error,
                };
                let fault: Arc<Fault> = Arc::new(error);
                Status::Failed(fault)
            }
        };
        submission.finish(status);
    }

    /// When the job in flight longest was taken and the batch it belongs to; `None` while
    /// nothing is in flight. A job is in flight while the worker performs it and, for a job held
    /// aside for its work on another thread, until that work ended: a step or settle whose device
    /// work never completes stays in flight although the worker went on to other jobs or to none.
    /// This is what the watchdog reads, wait-free via [`Self::oldest`].
    pub(crate) fn in_flight(&self) -> Option<(Instant, Option<BatchId>)> {
        self.oldest.load().as_deref().copied()
    }

    /// What the job in flight longest ([`Queue::in_flight`]) is, in words; `None` while nothing
    /// is in flight. The worker cannot say what it stopped in, so whoever reports a stall reads
    /// it here.
    pub(crate) fn performing(&self) -> Option<String> {
        longest(&lock(&self.state)).map(InFlight::describe)
    }

    /// What the worker's current turn is performing, in words; `None` between two turns.
    pub(super) fn turn(&self) -> Option<String> {
        lock(&self.state).in_flight.as_ref().map(InFlight::describe)
    }

    /// Waits on `gate` for the cross-host batch prepare barrier decision while registering `gate`
    /// with the queue so [`Self::begin_close`] immediately aborts it instead of deadlocking
    /// shutdown.
    pub(super) fn wait_prepare(&self, gate: &Arc<super::PrepareGate>) -> super::PrepareOutcome {
        {
            let mut state = lock(&self.state);
            if state.closing || state.closed {
                drop(state);
                gate.abort("the worker's queue is closed");
                return gate.wait();
            }
            state.waiting_prepare = Some(Arc::clone(gate));
            #[cfg(test)]
            self.ready.notify_all();
        }
        struct ClearOnDrop<'a> {
            state: &'a Mutex<State>,
        }
        impl Drop for ClearOnDrop<'_> {
            fn drop(&mut self) {
                lock(self.state).waiting_prepare = None;
            }
        }
        let _clear = ClearOnDrop { state: &self.state };
        gate.wait()
    }

    /// Blocks until the worker thread has registered a prepare gate inside [`Self::wait_prepare`]
    /// or the queue begins closing.
    #[cfg(test)]
    pub(crate) fn wait_until_waiting_prepare(&self) {
        let mut state = lock(&self.state);
        while state.waiting_prepare.is_none() && !state.closing && !state.closed {
            state = service::wait(&self.ready, state);
        }
    }

    /// Phase 1 of queue shutdown: marks the queue closing (refusing further submissions),
    /// atomically records whether work is currently in flight, and drains/cancels all pending and
    /// parked jobs while keeping `closed == false` so idle workers remain parked inside
    /// [`Queue::next`] and cannot race into `Thread::retire()` / `Communicator::try_destroy()`
    /// before the caller runs [`super::Worker::abort_communicators`].
    pub(crate) fn begin_close(&self) -> CloseReport {
        let (in_flight, cancelled, dropped_work, waiting_prepare): (
            bool,
            Vec<Entry>,
            Vec<InFlight>,
            Option<Arc<super::PrepareGate>>,
        ) = {
            let mut state = lock(&self.state);
            state.closing = true;
            let in_flight = state.in_flight.is_some() || !state.parked.is_empty();
            let waiting_prepare = state.waiting_prepare.take();
            state.resumed.clear();

            let mut parked = Vec::with_capacity(state.parked.len());
            let mut dropped_work = Vec::with_capacity(state.parked.len());
            for (_, entry, work) in state.parked.drain(..) {
                parked.push(entry);
                dropped_work.push(work);
            }
            self.sync_oldest(&state);
            (
                in_flight,
                state.pending.drain(..).chain(parked).collect(),
                dropped_work,
                waiting_prepare,
            )
        };
        drop(dropped_work);
        if let Some(gate) = waiting_prepare {
            gate.abort("the worker's queue is closed");
        }

        let mut cancelled_execute = false;
        for entry in cancelled {
            if matches!(entry.job, Job::Execute { .. } | Job::Resume { .. }) {
                cancelled_execute = true;
            }
            entry.submission.finish(Status::Cancelled);
        }
        CloseReport {
            in_flight,
            cancelled_execute,
        }
    }

    /// Phase 2 of queue shutdown: marks the queue closed and wakes the worker thread so it exits
    /// [`Queue::next`] and enters `Thread::retire()`.
    pub(crate) fn finish_close(&self) {
        {
            let mut state = lock(&self.state);
            state.closing = true;
            state.closed = true;
        }
        self.ready.notify_all();
    }

    /// Closes the queue in one step: no further job is taken, the queued jobs and the batches held
    /// aside for their host work end as cancelled, and the worker returns once the job in flight
    /// ended.
    ///
    /// Returns `true` if at least one cancelled pending or parked job was a batch execution turn
    /// (`Job::Execute` or `Job::Resume`).
    pub(crate) fn close(&self) -> bool {
        let report = self.begin_close();
        self.finish_close();
        report.cancelled_execute
    }
}

/// The job in flight longest of `state`: the worker's current turn, or a batch held aside for
/// its work, whichever was taken first.
fn longest(state: &State) -> Option<&InFlight> {
    state
        .in_flight
        .iter()
        .chain(state.parked.iter().map(|(_, _, work)| work))
        .min_by_key(|in_flight| in_flight.since)
}

impl std::fmt::Debug for Queue {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let state = lock(&self.state);

        formatter
            .debug_struct("Queue")
            .field("pending", &state.pending.len())
            .field("parked", &state.parked.len())
            .field("in_flight", &state.in_flight.is_some())
            .field("closing", &state.closing)
            .field("closed", &state.closed)
            .finish()
    }
}

#[cfg(test)]
mod tests {
    use std::borrow::Cow;

    use super::*;
    use crate::batch::{Columns, ScheduleOutput, Shape};

    fn decode_job() -> Job {
        Job::Execute {
            sequence: Some(1),
            batch: Arc::new(ScheduleOutput {
                id: BatchId(1),
                group: storage::runtime::GroupId(0),
                function: Cow::Borrowed("decode"),
                kernels: 0,
                schedule: 0,
                revision: 0,
                copy_budget: 0,
                shape: Shape::decode(1, true),
                requests: Vec::new(),
                columns: Columns::default(),
                media: Vec::new(),
                new_slots: Vec::new(),
            }),
            guard: None,
            prepare: None,
        }
    }

    #[test]
    fn begin_close_cancels_pending_and_holds_idle_worker_until_finish_close() {
        let queue = Arc::new(Queue::new(vec!["decode".to_owned()]));
        let pending = queue.submit(decode_job()).expect("submit before close");

        // Phase 1: `begin_close` atomically reports `in_flight = false, cancelled_execute = true`,
        // cancels pending submissions, rejects new submissions, and keeps `next()` parked.
        let report = queue.begin_close();
        assert_eq!(
            report,
            CloseReport {
                in_flight: false,
                cancelled_execute: true,
            }
        );
        assert!(matches!(pending.wait(), Status::Cancelled));
        assert!(queue.submit(decode_job()).is_err());

        let (exited_tx, exited_rx) = crossbeam_channel::bounded::<bool>(1);
        let q = Arc::clone(&queue);
        let worker = std::thread::spawn(move || {
            let next = q.next();
            let _ = exited_tx.send(next.is_none());
        });

        // While only `begin_close` has run (`closed == false`), `next()` must not return `None`.
        assert!(exited_rx.try_recv().is_err());

        // Phase 2: `finish_close` releases the idle worker out of `next()`.
        queue.finish_close();
        assert!(
            exited_rx
                .recv_timeout(std::time::Duration::from_secs(2))
                .expect("worker exits after finish_close")
        );
        worker.join().expect("worker joins");
    }

    #[test]
    fn begin_close_atomically_reports_in_flight_job() {
        let queue = Queue::new(vec!["decode".to_owned()]);
        let submission = queue.submit(decode_job()).expect("submit");
        let entry = queue.next().expect("worker takes job");

        let report = queue.begin_close();
        assert_eq!(
            report,
            CloseReport {
                in_flight: true,
                cancelled_execute: false,
            }
        );
        queue.complete(entry.submission, Ok((BatchOutput::default(), Vec::new())));
        assert!(matches!(submission.wait(), Status::Success(_)));

        queue.finish_close();
        assert!(queue.next().is_none());
    }
}
