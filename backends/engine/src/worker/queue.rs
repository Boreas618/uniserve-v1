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
use arc_swap::ArcSwap;
use storage::runtime::{Request, RequestId};

use super::Job;
use crate::worker::completion::{Fault, Status, Submission, SubmissionId, SubmissionState};
use crate::worker::{Error, Result};
use service::lock;

/// The jobs of one worker, in submission order.
pub(crate) struct Queue {
    /// The function names the worker's runners serve: what a submitted batch is checked against. A
    /// kernel generation whose shapes serve other functions adds theirs from its preparation until
    /// its commit or rollback leaves the functions of the shapes that serve
    /// ([`Queue::set_functions`]): the batches of either shape reach the worker in order around
    /// the switch. Stored in an [`ArcSwap`] for lock-free reads on `submit`.
    functions: ArcSwap<Vec<String>>,
    state: Mutex<State>,
    /// Signalled when a job is queued or the queue closes: what an idle worker blocks on.
    ready: Condvar,
}

struct State {
    /// The number of the next submission.
    next: u64,
    pending: VecDeque<Entry>,
    in_flight: Option<InFlight>,
    closed: bool,
    /// The remainders of batches whose work runs on another thread, each under the batch's
    /// number, which stays open until the remainder ran, with the batch's first turn as it was
    /// in flight: the batch stays in flight until its work ended.
    parked: Vec<(u64, Entry, InFlight)>,
    /// The numbers of batches whose host work ended before their remainder was held aside.
    resumed: Vec<u64>,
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
    AttachHostRegions(usize),
    DetachHostRegions(usize),
    Capture,
    CaptureCold,
    Prepare(u64),
    Captured(u64, usize, Bucket),
    SwitchBuckets(u64, usize),
    Switch(u64),
    Commit(u64),
    Rollback(u64),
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
            Job::AttachHostRegions { regions, .. } => Self::AttachHostRegions(regions.len()),
            Job::DetachHostRegions(regions) => Self::DetachHostRegions(regions.len()),
            Job::Capture { .. } => Self::Capture,
            Job::CaptureCold => Self::CaptureCold,
            Job::Prepare(next, _) => Self::Prepare(next.number()),
            Job::Captured { generation, key } => Self::Captured(*generation, key.0, key.1.clone()),
            Job::SwitchBuckets(number, keys) => Self::SwitchBuckets(*number, keys.len()),
            Job::Switch(number) => Self::Switch(*number),
            Job::Commit(number) => Self::Commit(*number),
            Job::Rollback(number) => Self::Rollback(*number),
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
            Self::AttachHostRegions(count) => {
                format!("registering {count} temporary host regions on the block tables")
            }
            Self::DetachHostRegions(count) => {
                format!("removing {count} temporary host regions from the block tables")
            }
            Self::Capture => "warming up: capturing the runners' hot buckets".to_owned(),
            Self::CaptureCold => "warming up: queuing background cold bucket captures".to_owned(),
            Self::Prepare(number) => format!("preparing generation {number}"),
            Self::Captured(generation, runner, bucket) => {
                format!("installing bucket {bucket} of runner {runner} for generation {generation}")
            }
            Self::SwitchBuckets(number, count) => {
                format!("switching {count} buckets to generation {number}")
            }
            Self::Switch(number) => format!("switching to generation {number}"),
            Self::Commit(number) => format!("committing generation {number}"),
            Self::Rollback(number) => format!("rolling back generation {number}"),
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
            state: Mutex::new(State {
                next: 0,
                pending: VecDeque::new(),
                in_flight: None,
                closed: false,
                parked: Vec::new(),
                resumed: Vec::new(),
            }),
            ready: Condvar::new(),
        })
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
        if state.closed {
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
            if let Some(entry) = state.pending.pop_front() {
                state.in_flight = Some(InFlight::from_job(&entry.job));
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
        if let Some(in_flight) = lock(&self.state).in_flight.as_mut() {
            in_flight.activity = Activity::Note(activity);
            in_flight.waiting = false;
        }
    }

    /// Ends the turn of the job in flight and puts `entry`, the job's remainder, at the tail: its
    /// submission completes with a later turn. In a queue closed meanwhile the job ends as
    /// cancelled.
    pub(super) fn requeue(&self, entry: Entry) {
        let mut state = lock(&self.state);
        state.in_flight = None;

        if state.closed {
            drop(state);
            entry.submission.finish(Status::Cancelled);
            return;
        }

        state.pending.push_back(entry);
        drop(state);
        self.ready.notify_one();
    }

    /// Ends the turn of the job in flight, which started the work of the batch numbered
    /// `sequence` on another thread, and holds `entry`, the batch's remainder, aside until that
    /// work ended ([`Queue::resume`]): it then takes its place by its submission. Until then the
    /// batch stays in flight, since its first turn was taken. In a queue closed meanwhile the job
    /// ends as cancelled.
    pub(super) fn park(&self, sequence: u64, entry: Entry) {
        let mut state = lock(&self.state);
        let turn = state.in_flight.take();

        if state.closed {
            drop(state);
            entry.submission.finish(Status::Cancelled);
            return;
        }

        // The work may have ended before its batch's turn did.
        match state
            .resumed
            .iter()
            .position(|resumed| *resumed == sequence)
        {
            Some(at) => {
                state.resumed.swap_remove(at);
                state.take_back(entry);
                drop(state);
                self.ready.notify_one();
            }
            None => {
                // The worker took the batch's first turn, so its statement exists; the instant
                // stands in only for a park no turn preceded.
                let mut work = turn.unwrap_or_else(|| InFlight::from_job(&entry.job));
                work.waiting = true;
                state.parked.push((sequence, entry, work));
            }
        }
    }

    /// The work of the batch numbered `sequence` ended: the batch's remainder takes its place
    /// among the jobs by its submission (module documentation), now or when its turn holds it
    /// aside. The thread the work ended on calls it.
    pub(super) fn resume(&self, sequence: u64) {
        let mut state = lock(&self.state);
        if state.closed {
            return;
        }

        match state
            .parked
            .iter()
            .position(|(parked, _, _)| *parked == sequence)
        {
            Some(at) => {
                let (_, entry, _) = state.parked.swap_remove(at);
                state.take_back(entry);
                drop(state);
                self.ready.notify_one();
            }
            None => state.resumed.push(sequence),
        }
    }

    /// Clears the worker thread's current `in_flight` slot when a control job (such as
    /// `Job::Commit`) hands its tail renewal and teardown work off to the capture thread so the
    /// worker immediately resumes serving batches. Returns the in-flight description for error
    /// context on asynchronous completion.
    pub(super) fn take_in_flight(&self) -> Option<String> {
        lock(&self.state)
            .in_flight
            .take()
            .map(|in_flight| in_flight.describe())
    }

    /// Posts the completion of the job in flight, whose submission is `submission`. A failure is
    /// posted with the work that was in flight when it was taken, in the error.
    pub(super) fn complete(
        &self,
        submission: Arc<SubmissionState>,
        result: Result<(BatchOutput, Vec<Request>)>,
    ) {
        let in_flight = lock(&self.state).in_flight.take();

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
    /// nothing is in flight. A job is in flight while the worker performs it and, for a batch
    /// held aside for its work on another thread, until that work ended: a step whose device
    /// work never completes stays in flight although the worker went on to other jobs or to none.
    /// This is what the watchdog reads.
    pub(crate) fn in_flight(&self) -> Option<(Instant, Option<BatchId>)> {
        longest(&lock(&self.state)).map(|in_flight| (in_flight.since, in_flight.batch))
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

    /// Closes the queue: no further job is taken, the queued jobs and the batches held aside for
    /// their host work end as cancelled, and the worker returns once the job in flight ended.
    pub(crate) fn close(&self) {
        let cancelled: Vec<Entry> = {
            let mut state = lock(&self.state);
            state.closed = true;
            state.resumed.clear();

            let parked: Vec<Entry> = state.parked.drain(..).map(|(_, entry, _)| entry).collect();
            state.pending.drain(..).chain(parked).collect()
        };
        self.ready.notify_all();

        for entry in cancelled {
            entry.submission.finish(Status::Cancelled);
        }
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
            .field("closed", &state.closed)
            .finish()
    }
}
