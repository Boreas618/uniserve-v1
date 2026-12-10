//! Background job dispatch for the engine's control thread ([`super::MainProcess`]).
//!
//! Off-control-thread work implements [`Job`]: each job declares the [`Lane`] it runs on, produces
//! a typed [`Job::Output`] off the control thread, and applies that output back onto
//! [`super::MainProcess`] in [`Job::finish`] without a central `Completed` enum dispatch table.
//!
//! Persistent worker pools keep the hot serving path (`HandleBytes`, `FormatEvents`, `Route`,
//! `FormatJob`, `Notify`, `/metrics`, `/admin/query`) free of per-RPC OS thread creation while
//! isolating observability scrapes and query statements from token streaming.

use std::marker::PhantomData;
use std::num::NonZeroUsize;

use anyhow::{Context as _, Result};
use crossbeam_channel::{Receiver, Sender};

use super::MainProcess;
use super::host::SlotContext;

/// Derives `(work_threads, query_threads)` for the persistent inference RPC and `/admin/query`
/// worker pools from `worker_config.host_threads` (or half of `available_parallelism()`, at least
/// one, matching `ranks::host_threads`).
///
/// `/admin/query` statements run in independent Wasm instances up to the full handler memory
/// budget each, so query concurrency scales sublinearly (`isqrt`) with available worker threads.
pub(in crate::process) fn pool_thread_counts(
    stated_host_threads: Option<NonZeroUsize>,
) -> (usize, usize) {
    let work = stated_host_threads.map_or_else(
        || std::thread::available_parallelism().map_or(1, |cpus| (cpus.get() / 2).max(1)),
        NonZeroUsize::get,
    );
    let query = work.isqrt().max(1);
    (work, query)
}

/// Execution lane on which a background [`Job`] runs off the control thread.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Lane {
    /// Serialized FIFO operations thread: jobs that pause schedulers or change device storage, so
    /// two pause sequences never interleave.
    Serial,
    /// Persistent pool for high-frequency inference RPCs (`HandleBytes`, `FormatEvents`, `Route`,
    /// `FormatJob`).
    WorkPool,
    /// Dedicated observability/admin worker (`/metrics`, `/admin*`, `Notify`) isolated from
    /// streaming traffic.
    AdminPool,
    /// Dedicated `/admin/query` statement pool isolated from `/metrics` scrapes.
    QueryPool,
    /// Dedicated OS thread spawned beside the batches (`start`, `work`, `attach`, etc.).
    Detached(&'static str),
}

/// Background work executed off the control thread whose typed [`Output`](Self::Output) is
/// applied back on [`MainProcess`] when it completes.
pub(crate) trait Job: Send + 'static {
    /// Typed outcome produced off the control thread.
    type Output: Send + 'static;

    /// Whether finishing this job sends a completion back to the control thread.
    ///
    /// Fire-and-forget maintenance jobs (`Output = ()`) override this to `false` so they neither
    /// allocate a completion nor spuriously wake the control thread's `Select` loop.
    const NOTIFY: bool = true;

    /// Execution lane on which this job runs.
    fn lane(&self) -> Lane;

    /// Runs off the control thread and returns the typed outcome.
    fn run(self) -> Self::Output;

    /// Applies the job's outcome on the control thread.
    fn finish(output: Self::Output, proc: &mut MainProcess);
}

/// Type-erased completion applied on the control thread (`MainProcess::serve`).
pub(crate) trait Finished: Send {
    fn apply(self: Box<Self>, proc: &mut MainProcess);
}

/// Boxed completion sent from a worker lane back to the control thread.
pub(crate) type Done = Box<dyn Finished>;

struct FinishedJob<J: Job>(J::Output);

impl<J: Job> Finished for FinishedJob<J> {
    fn apply(self: Box<Self>, proc: &mut MainProcess) {
        J::finish(self.0, proc);
    }
}

struct Callback<F>(F);

impl<F: FnOnce(&mut MainProcess) + Send + 'static> Finished for Callback<F> {
    fn apply(self: Box<Self>, proc: &mut MainProcess) {
        (self.0)(proc);
    }
}

/// Type-erased queued job sent to a persistent worker lane.
trait Queued: Send {
    fn execute(self: Box<Self>) -> Option<Done>;
}

type Task = Box<dyn Queued>;

struct QueuedJob<J: Job>(J);

impl<J: Job> Queued for QueuedJob<J> {
    fn execute(self: Box<Self>) -> Option<Done> {
        let output = self.0.run();
        J::NOTIFY.then(|| Box::new(FinishedJob::<J>(output)) as Done)
    }
}

/// Cloneable handle allowing background work or listener threads to schedule an immediate
/// callback on the control thread (mid-job handler fetches, module-load batch boundaries, trial
/// switch failures, and storage-server notifications).
#[derive(Clone)]
pub(crate) struct ControlHandle {
    tx: Sender<Done>,
}

impl ControlHandle {
    /// Enqueues `apply` to run on the control thread. Returns `false` if the control thread has
    /// already exited.
    pub(crate) fn post(&self, apply: impl FnOnce(&mut MainProcess) + Send + 'static) -> bool {
        self.tx.send(Box::new(Callback(apply))).is_ok()
    }
}

/// Persistent worker lanes and completion channel owned by [`MainProcess`].
///
/// Dropping the queue closes every pool channel and joins all persistent worker threads so
/// retiring one epoch inside a multi-epoch [`super::host::Process`] leaves zero leaked OS threads.
pub(crate) struct JobQueue {
    completed: (Sender<Done>, Receiver<Done>),
    operations: Option<Sender<Task>>,
    work_pool: Option<Sender<Task>>,
    admin_pool: Option<Sender<Task>>,
    query_pool: Option<Sender<Task>>,
    handles: Vec<std::thread::JoinHandle<()>>,
    detach_on_drop: bool,
    context: SlotContext,
}

impl Drop for JobQueue {
    fn drop(&mut self) {
        // Close every pool channel first so idle workers wake and exit immediately.
        drop(self.operations.take());
        drop(self.work_pool.take());
        drop(self.admin_pool.take());
        drop(self.query_pool.take());

        if self.detach_on_drop {
            self.handles.clear();
            return;
        }
        let current = std::thread::current().id();
        for handle in self.handles.drain(..) {
            if handle.thread().id() != current {
                let _ = handle.join();
            }
        }
    }
}

impl JobQueue {
    /// Starts the serialized operations thread and persistent worker pools bound to `context`.
    pub(crate) fn with_context(
        context: SlotContext,
        work_threads: usize,
        query_threads: usize,
    ) -> Result<Self> {
        let work_threads = work_threads.max(1);
        let query_threads = query_threads.max(1);
        let completed = crossbeam_channel::unbounded::<Done>();
        let mut handles = Vec::with_capacity(2 + work_threads + query_threads);
        let (operations, op_handles) = spawn_pool("operations", 1, &completed.0, &context)
            .context("starting the operations thread")?;
        handles.extend(op_handles);
        let (work_pool, work_handles) =
            spawn_pool("work-pool", work_threads, &completed.0, &context)
                .context("starting the engine work pool")?;
        handles.extend(work_handles);
        let (admin_pool, admin_handles) = spawn_pool("admin-pool", 1, &completed.0, &context)
            .context("starting the engine admin pool")?;
        handles.extend(admin_handles);
        let (query_pool, query_handles) =
            spawn_pool("query-pool", query_threads, &completed.0, &context)
                .context("starting the engine query pool")?;
        handles.extend(query_handles);
        Ok(Self {
            completed,
            operations: Some(operations),
            work_pool: Some(work_pool),
            admin_pool: Some(admin_pool),
            query_pool: Some(query_pool),
            handles,
            detach_on_drop: false,
            context,
        })
    }

    /// Marks the pool threads as detached on drop so an abnormal/sticky-fault exit never deadlocks
    /// waiting on a wedged GPU operation thread before immediate process termination.
    pub(in crate::process) fn detach(&mut self) {
        self.detach_on_drop = true;
    }

    /// Receiver of finished job completions watched by the control thread's `Select` loop.
    pub(crate) fn completions(&self) -> Receiver<Done> {
        self.completed.1.clone()
    }

    /// Cloneable handle for asynchronous mid-job callbacks to the control thread.
    pub(crate) fn control(&self) -> ControlHandle {
        ControlHandle {
            tx: self.completed.0.clone(),
        }
    }

    /// Dispatches `job` onto its declared [`Lane`].
    ///
    /// # Errors
    ///
    /// Returns the fault kind and reason if the target persistent pool has terminated or a
    /// detached thread could not be spawned.
    pub(crate) fn submit<J: Job>(
        &self,
        job: J,
    ) -> std::result::Result<(), (proto::process::FaultKind, String)> {
        match job.lane() {
            Lane::Serial => self
                .operations
                .as_ref()
                .ok_or_else(|| {
                    (
                        proto::process::FaultKind::Operations,
                        "the operations thread ended".to_owned(),
                    )
                })?
                .send(Box::new(QueuedJob(job)))
                .map_err(|_| {
                    (
                        proto::process::FaultKind::Operations,
                        "the operations thread ended".to_owned(),
                    )
                }),
            Lane::WorkPool => self
                .work_pool
                .as_ref()
                .ok_or_else(|| {
                    (
                        proto::process::FaultKind::Work,
                        "the engine work pool ended".to_owned(),
                    )
                })?
                .send(Box::new(QueuedJob(job)))
                .map_err(|_| {
                    (
                        proto::process::FaultKind::Work,
                        "the engine work pool ended".to_owned(),
                    )
                }),
            Lane::AdminPool => self
                .admin_pool
                .as_ref()
                .ok_or_else(|| {
                    (
                        proto::process::FaultKind::Work,
                        "the engine admin pool ended".to_owned(),
                    )
                })?
                .send(Box::new(QueuedJob(job)))
                .map_err(|_| {
                    (
                        proto::process::FaultKind::Work,
                        "the engine admin pool ended".to_owned(),
                    )
                }),
            Lane::QueryPool => self
                .query_pool
                .as_ref()
                .ok_or_else(|| {
                    (
                        proto::process::FaultKind::Work,
                        "the engine query pool ended".to_owned(),
                    )
                })?
                .send(Box::new(QueuedJob(job)))
                .map_err(|_| {
                    (
                        proto::process::FaultKind::Work,
                        "the engine query pool ended".to_owned(),
                    )
                }),
            Lane::Detached(name) => self.spawn_detached(name, job).map(drop),
        }
    }

    /// Spawns `job` on a named detached thread bound to this queue's [`SlotContext`] and returns
    /// its [`JoinHandle`](std::thread::JoinHandle) so callers such as rank startup can join
    /// orderly unwind before retiring an epoch.
    ///
    /// # Errors
    ///
    /// Returns a [`proto::process::FaultKind::Work`] fault if the thread cannot be spawned.
    pub(crate) fn submit_detached<J: Job>(
        &self,
        name: &'static str,
        job: J,
    ) -> std::result::Result<std::thread::JoinHandle<()>, (proto::process::FaultKind, String)> {
        self.spawn_detached(name, job)
    }

    fn spawn_detached<J: Job>(
        &self,
        name: &'static str,
        job: J,
    ) -> std::result::Result<std::thread::JoinHandle<()>, (proto::process::FaultKind, String)> {
        let done = self.completed.0.clone();
        let context = self.context.clone();
        std::thread::Builder::new()
            .name(name.to_owned())
            .spawn(move || {
                let _slot_ctx = context.enter();
                let output = job.run();
                if J::NOTIFY {
                    let _ = done.send(Box::new(FinishedJob::<J>(output)));
                }
            })
            .map_err(|error| {
                (
                    proto::process::FaultKind::Work,
                    format!("a job beside the batches could not start: {error}"),
                )
            })
    }
}

/// Spawns `count` worker threads reading from one shared queue and sending completions to `done`,
/// each entering `context` for its lifetime.
fn spawn_pool(
    name: &str,
    count: usize,
    done: &Sender<Done>,
    context: &SlotContext,
) -> Result<(Sender<Task>, Vec<std::thread::JoinHandle<()>>)> {
    let (tx, rx) = crossbeam_channel::unbounded::<Task>();
    let mut handles = Vec::with_capacity(count);
    for idx in 0..count {
        let rx = rx.clone();
        let done = done.clone();
        let context = context.clone();
        let thread_name = if count == 1 {
            name.to_owned()
        } else {
            format!("{name}-{idx}")
        };
        let handle = std::thread::Builder::new()
            .name(thread_name)
            .spawn(move || {
                let _slot_ctx = context.enter();
                for job in rx {
                    if let Some(finished) = job.execute()
                        && done.send(finished).is_err()
                    {
                        return;
                    }
                }
            })?;
        handles.push(handle);
    }
    Ok((tx, handles))
}

/// Job that computes an `Operated` reply off the control thread and answers `(front, id)` via
/// [`MainProcess::operated`].
pub(crate) struct OperatedJob<F> {
    lane: Lane,
    front: usize,
    id: u64,
    work: F,
}

impl<F> OperatedJob<F>
where
    F: FnOnce() -> Result<Option<proto::request::wire::operated::Reports>> + Send + 'static,
{
    pub(crate) fn new(lane: Lane, front: usize, id: u64, work: F) -> Self {
        Self {
            lane,
            front,
            id,
            work,
        }
    }
}

impl<F> Job for OperatedJob<F>
where
    F: FnOnce() -> Result<Option<proto::request::wire::operated::Reports>> + Send + 'static,
{
    type Output = (
        usize,
        u64,
        Result<Option<proto::request::wire::operated::Reports>>,
    );

    fn lane(&self) -> Lane {
        self.lane
    }

    fn run(self) -> Self::Output {
        (self.front, self.id, (self.work)())
    }

    fn finish((front, id, result): Self::Output, proc: &mut MainProcess) {
        proc.operated(front, id, result);
    }
}

/// Closure-backed [`Job`] for one-off control dispatches without defining single-use wrapper
/// structs.
pub(crate) struct FnJob<W, F, O> {
    lane: Lane,
    work: W,
    finish: F,
    _output: PhantomData<fn() -> O>,
}

impl<W, F, O> FnJob<W, F, O>
where
    W: FnOnce() -> O + Send + 'static,
    F: FnOnce(O, &mut MainProcess) + Send + 'static,
    O: Send + 'static,
{
    pub(crate) fn new(lane: Lane, work: W, finish: F) -> Self {
        Self {
            lane,
            work,
            finish,
            _output: PhantomData,
        }
    }
}

impl<W, F, O> Job for FnJob<W, F, O>
where
    W: FnOnce() -> O + Send + 'static,
    F: FnOnce(O, &mut MainProcess) + Send + 'static,
    O: Send + 'static,
{
    type Output = (O, F);

    fn lane(&self) -> Lane {
        self.lane
    }

    fn run(self) -> Self::Output {
        ((self.work)(), self.finish)
    }

    fn finish((output, finish): Self::Output, proc: &mut MainProcess) {
        finish(output, proc);
    }
}

/// Fire-and-forget maintenance job (`NOTIFY = false`) executed off the control thread without
/// waking the control loop on completion.
pub(crate) struct SilentJob<F> {
    lane: Lane,
    work: F,
}

impl<F: FnOnce() + Send + 'static> SilentJob<F> {
    pub(crate) fn serial(work: F) -> Self {
        Self::on(Lane::Serial, work)
    }

    pub(crate) fn on(lane: Lane, work: F) -> Self {
        Self { lane, work }
    }
}

impl<F: FnOnce() + Send + 'static> Job for SilentJob<F> {
    type Output = ();
    const NOTIFY: bool = false;

    fn lane(&self) -> Lane {
        self.lane
    }

    fn run(self) {
        (self.work)();
    }

    fn finish((): (), _proc: &mut MainProcess) {}
}

#[cfg(test)]
mod tests {
    use std::sync::{Arc, Mutex};
    use std::time::Duration;

    use super::*;

    struct RecordOrder {
        lane: Lane,
        value: usize,
        log: Arc<Mutex<Vec<usize>>>,
    }

    impl Job for RecordOrder {
        type Output = usize;

        fn lane(&self) -> Lane {
            self.lane
        }

        fn run(self) -> usize {
            self.log.lock().unwrap().push(self.value);
            self.value
        }

        fn finish(_output: usize, _proc: &mut MainProcess) {}
    }

    #[test]
    fn serial_lane_preserves_fifo_order_and_silent_jobs_skip_notifications() {
        let queue = JobQueue::with_context(SlotContext::default(), 1, 1).expect("job queue starts");
        let log = Arc::new(Mutex::new(Vec::new()));

        // Silent job runs first on the serial lane without emitting a completion.
        let silent_log = Arc::clone(&log);
        queue
            .submit(SilentJob::serial(move || {
                silent_log.lock().unwrap().push(0);
            }))
            .expect("silent job submits");

        for value in 1..=4 {
            queue
                .submit(RecordOrder {
                    lane: Lane::Serial,
                    value,
                    log: Arc::clone(&log),
                })
                .expect("serial job submits");
        }

        let completions = queue.completions();
        for _ in 0..4 {
            completions
                .recv_timeout(Duration::from_secs(5))
                .expect("notifying job completes");
        }
        // No 5th completion from the silent job.
        assert!(completions.try_recv().is_err());
        assert_eq!(*log.lock().unwrap(), vec![0, 1, 2, 3, 4]);
    }

    #[test]
    fn detached_lane_and_control_handle_deliver_completions() {
        let queue = JobQueue::with_context(SlotContext::default(), 1, 1).expect("job queue starts");
        let ran = Arc::new(Mutex::new(Vec::new()));

        let ran_detached = Arc::clone(&ran);
        queue
            .submit(RecordOrder {
                lane: Lane::Detached("test-detached"),
                value: 42,
                log: ran_detached,
            })
            .expect("detached job submits");

        assert!(queue.control().post(|_proc| {}));

        let completions = queue.completions();
        for _ in 0..2 {
            completions
                .recv_timeout(Duration::from_secs(5))
                .expect("completion arrives");
        }
        assert_eq!(*ran.lock().unwrap(), vec![42]);
    }

    #[test]
    fn dropping_job_queue_joins_all_pool_threads() {
        let queue = JobQueue::with_context(SlotContext::default(), 1, 1).expect("job queue starts");
        let sentinel = Arc::new(());
        let carried = Arc::clone(&sentinel);
        queue
            .submit(SilentJob::serial(move || {
                let _hold = carried;
            }))
            .expect("serial job submits");
        drop(queue);
        // Once `JobQueue::drop` returns, every pool thread has finished its queued work and exited.
        assert_eq!(Arc::strong_count(&sentinel), 1);
    }
}
