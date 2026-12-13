//! Background job dispatch for the engine's control thread ([`super::EpochLoop`]).
//!
//! Off-control-thread work implements [`Job`]: each job declares the [`Lane`] it runs on, produces
//! a typed [`Job::Output`] off the control thread, and applies that output back onto
//! [`super::EpochLoop`] in [`Job::finish`] without a central `Completed` enum dispatch table.
//!
//! Persistent worker pools keep the hot serving path (`HandleBytes`, `FormatEvents`, `Route`,
//! `FormatJob`, `Notify`, `/metrics`, `/admin/query`) free of per-RPC OS thread creation while
//! isolating observability scrapes and query statements from token streaming.

use std::collections::BTreeMap;
use std::marker::PhantomData;
use std::num::NonZeroUsize;
use std::sync::Mutex;

use anyhow::{Context as _, Result};
use crossbeam_channel::{Receiver, Sender};
use platform::Background;

use super::EpochLoop;
use super::host::EpochContext;

/// Derives `(work_threads, query_threads)` for an epoch's persistent inference RPC (`WorkPool`)
/// and `/admin/query` (`QueryPool`) worker pools from typed [`proto::config::WorkerConfig`], the
/// epoch's local rank count, cgroup-aware host CPU budget, and host available memory relative to
/// [`registry::Budget::MODEL`]'s linear memory ceiling.
///
/// When `worker.host_threads` is explicitly configured, `work` honors that value directly; when
/// unset, `work` scales with `local_ranks * worker.host_queue_depth` bounded by cgroup CPUs and
/// available host memory so high-core hosts (144–256 CPUs) do not spawn dozens of redundant Wasm
/// stores per epoch. `query` is bounded by `worker.host_queue_depth`, `work`, and available memory
/// slots for `Budget::MODEL.memory`.
pub(in crate::process) fn pool_thread_counts(
    worker: &proto::config::WorkerConfig,
    local_ranks: usize,
) -> (usize, usize) {
    let cpu_budget = crate::process::topology::ranks::host_threads(worker.host_threads)
        .map_or_else(
            |_| std::thread::available_parallelism().map_or(1, |cpus| (cpus.get() / 2).max(1)),
            NonZeroUsize::get,
        );
    let memory_slots = platform::host::available_memory().ok().map(|avail| {
        let per_instance = registry::Budget::MODEL.memory.max(1) as u64;
        usize::try_from((avail / per_instance).max(1)).unwrap_or(usize::MAX)
    });
    pool_thread_counts_for(worker, local_ranks, cpu_budget, memory_slots)
}

fn pool_thread_counts_for(
    worker: &proto::config::WorkerConfig,
    local_ranks: usize,
    cpu_budget: usize,
    memory_slots: Option<usize>,
) -> (usize, usize) {
    let queue_depth = worker.host_queue_depth.get();
    let work = match worker.host_threads {
        Some(stated) => stated.get(),
        None => {
            let rank_target = local_ranks.max(1).saturating_mul(queue_depth);
            let cpu_bounded = rank_target.min(cpu_budget.max(1));
            memory_slots
                .map_or(cpu_bounded, |slots| cpu_bounded.min(slots.max(1)))
                .max(1)
        }
    };
    let query_base = queue_depth.min(work);
    let query = memory_slots
        .map_or(query_base, |slots| query_base.min(slots.max(1)))
        .max(1);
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
    /// Per-GPU serialized FIFO lane for Storage Server handover commands (`DescribeRelease`,
    /// `Release`, `Hand`, and `LiftReclaim` plan teardown) so wire-ordered commands for one GPU
    /// never race or reorder while distinct GPUs execute concurrently without blocking `Serial`.
    Handover([u8; 16]),
    /// Per-scheduler serialized FIFO lane for scheduler-originated arena operations (`ExpandArena`,
    /// `Demand`, and `Shrunk` segment release) so disjoint DP/EP schedulers run concurrently
    /// without serializing behind `Serial` or each other while preserving per-scheduler FIFO order.
    Scheduler(usize),
    /// Dedicated OS thread spawned beside the batches (`start`, `work`, `attach`, etc.).
    Detached(&'static str),
}

/// Background work executed off the control thread whose typed [`Output`](Self::Output) is
/// applied back on [`EpochLoop`] when it completes.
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

    /// Runs off the control thread, on a lane thread whose capability of background work is
    /// `background`, and returns the typed outcome. No lane serves an online step.
    fn run(self, background: &Background) -> Self::Output;

    /// Applies the job's outcome on the control thread, whose capability of background work is
    /// `background`.
    fn finish(output: Self::Output, proc: &mut EpochLoop, background: &Background);
}

/// Type-erased completion applied on the control thread (`EpochLoop::serve`).
pub(crate) trait Finished: Send {
    fn apply(self: Box<Self>, proc: &mut EpochLoop, background: &Background);

    /// The type of the job or callback the completion comes from, which names the function that
    /// dispatched it: the kind the control thread's account states the completion under
    /// (`account::Work::completion`).
    fn kind(&self) -> &'static str;
}

/// Boxed completion sent from a worker lane back to the control thread.
pub(crate) type Done = Box<dyn Finished>;

struct FinishedJob<J: Job>(J::Output);

impl<J: Job> Finished for FinishedJob<J> {
    fn apply(self: Box<Self>, proc: &mut EpochLoop, background: &Background) {
        J::finish(self.0, proc, background);
    }

    fn kind(&self) -> &'static str {
        std::any::type_name::<J>()
    }
}

struct Callback<F>(F);

impl<F: FnOnce(&mut EpochLoop, &Background) + Send + 'static> Finished for Callback<F> {
    fn apply(self: Box<Self>, proc: &mut EpochLoop, background: &Background) {
        (self.0)(proc, background);
    }

    fn kind(&self) -> &'static str {
        std::any::type_name::<F>()
    }
}

/// Type-erased queued job sent to a persistent worker lane.
trait Queued: Send {
    fn execute(self: Box<Self>, background: &Background) -> Option<Done>;
}

type Task = Box<dyn Queued>;

struct QueuedJob<J: Job>(J);

impl<J: Job> Queued for QueuedJob<J> {
    fn execute(self: Box<Self>, background: &Background) -> Option<Done> {
        let output = self.0.run(background);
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
    /// Enqueues `apply` to run on the control thread, with the control thread's capability.
    /// Returns `false` if the control thread has already exited.
    pub(crate) fn post(
        &self,
        apply: impl FnOnce(&mut EpochLoop, &Background) + Send + 'static,
    ) -> bool {
        self.tx.send(Box::new(Callback(apply))).is_ok()
    }
}

/// Lazily spawned per-GPU FIFO handover worker threads.
#[derive(Default)]
struct HandoverLanes {
    senders: BTreeMap<[u8; 16], Sender<Task>>,
    handles: Vec<std::thread::JoinHandle<()>>,
}

/// Lazily spawned per-scheduler FIFO worker threads for arena expansion, demand, and shrunk release.
#[derive(Default)]
struct SchedulerLanes {
    senders: BTreeMap<usize, Sender<Task>>,
    handles: Vec<std::thread::JoinHandle<()>>,
}

/// Persistent worker lanes and completion channel owned by [`EpochLoop`].
///
/// Dropping the queue closes every pool channel and joins all persistent worker threads so
/// retiring one epoch inside a multi-epoch [`super::host::Process`] leaves zero leaked OS threads.
pub(crate) struct JobQueue {
    completed_tx: Sender<Done>,
    completed_rx: Option<Receiver<Done>>,
    operations: Option<Sender<Task>>,
    work_pool: Option<Sender<Task>>,
    admin_pool: Option<Sender<Task>>,
    query_pool: Option<Sender<Task>>,
    handover: Mutex<Option<HandoverLanes>>,
    scheduler_lanes: Mutex<Option<SchedulerLanes>>,
    handles: Vec<std::thread::JoinHandle<()>>,
    /// Handles for `Lane::Detached` jobs submitted through [`Self::submit`], pruned lazily on
    /// submission and joined in [`Self::join_all`] so detached `reclaim`/`work` jobs cannot retain
    /// `Arc<WeightBinding>` past storage teardown.
    detached: std::sync::Mutex<Vec<std::thread::JoinHandle<()>>>,
    detach_on_drop: bool,
    context: EpochContext,
}

impl Drop for JobQueue {
    fn drop(&mut self) {
        self.begin_shutdown();
        if self.detach_on_drop {
            self.handles.clear();
            service::lock(&self.detached).clear();
            return;
        }
        self.join_all();
    }
}

impl JobQueue {
    /// Starts the serialized operations thread and persistent worker pools bound to `context`.
    pub(crate) fn with_context(
        context: EpochContext,
        work_threads: usize,
        query_threads: usize,
    ) -> Result<Self> {
        let work_threads = work_threads.max(1);
        let query_threads = query_threads.max(1);
        let (completed_tx, completed_rx) = crossbeam_channel::unbounded::<Done>();
        let mut handles = Vec::with_capacity(2 + work_threads + query_threads);
        let (operations, op_handles) = spawn_pool("operations", 1, &completed_tx, &context)
            .context("starting the operations thread")?;
        handles.extend(op_handles);
        let (work_pool, work_handles) =
            spawn_pool("work-pool", work_threads, &completed_tx, &context)
                .context("starting the engine work pool")?;
        handles.extend(work_handles);
        let (admin_pool, admin_handles) = spawn_pool("admin-pool", 1, &completed_tx, &context)
            .context("starting the engine admin pool")?;
        handles.extend(admin_handles);
        let (query_pool, query_handles) =
            spawn_pool("query-pool", query_threads, &completed_tx, &context)
                .context("starting the engine query pool")?;
        handles.extend(query_handles);
        Ok(Self {
            completed_tx,
            completed_rx: Some(completed_rx),
            operations: Some(operations),
            work_pool: Some(work_pool),
            admin_pool: Some(admin_pool),
            query_pool: Some(query_pool),
            handover: Mutex::new(Some(HandoverLanes::default())),
            scheduler_lanes: Mutex::new(Some(SchedulerLanes::default())),
            handles,
            detached: std::sync::Mutex::new(Vec::new()),
            detach_on_drop: false,
            context,
        })
    }

    /// Marks the pool threads as detached on drop so an abnormal/sticky-fault exit never deadlocks
    /// waiting on a wedged GPU operation thread before immediate process termination.
    pub(in crate::process) fn detach(&mut self) {
        self.detach_on_drop = true;
    }

    /// Closes all persistent lane senders and drops the completion receiver so no new jobs start,
    /// idle pool threads exit immediately, and any background job waiting on a
    /// [`ControlHandle::post`] reply wakes with a disconnected channel.
    pub(in crate::process) fn begin_shutdown(&mut self) {
        drop(self.operations.take());
        drop(self.work_pool.take());
        drop(self.admin_pool.take());
        drop(self.query_pool.take());
        if let Some(lanes) = service::lock(&self.handover).take() {
            drop(lanes.senders);
            self.handles.extend(lanes.handles);
        }
        if let Some(lanes) = service::lock(&self.scheduler_lanes).take() {
            drop(lanes.senders);
            self.handles.extend(lanes.handles);
        }
        drop(self.completed_rx.take());
    }

    /// Closes all lane senders and joins every persistent pool thread and tracked detached job
    /// thread so every background `Arc<WeightBinding>` reference drops before storage teardown.
    pub(in crate::process) fn join_all(&mut self) {
        self.begin_shutdown();
        let current = std::thread::current().id();
        for handle in self.handles.drain(..) {
            if handle.thread().id() != current {
                let _ = handle.join();
            }
        }
        let detached: Vec<_> = service::lock(&self.detached).drain(..).collect();
        for handle in detached {
            if handle.thread().id() != current {
                let _ = handle.join();
            }
        }
    }

    /// Receiver of finished job completions watched by unit tests.
    #[cfg(test)]
    pub(crate) fn completions(&self) -> Receiver<Done> {
        self.completed_rx
            .as_ref()
            .expect("job queue completion receiver already taken")
            .clone()
    }

    /// Takes sole ownership of the completion receiver for the control loop so dropping it on loop
    /// exit disconnects every [`ControlHandle::post`] sender before background threads join.
    pub(in crate::process) fn take_completions(&mut self) -> Option<Receiver<Done>> {
        self.completed_rx.take()
    }

    /// Cloneable handle for asynchronous mid-job callbacks to the control thread.
    pub(crate) fn control(&self) -> ControlHandle {
        ControlHandle {
            tx: self.completed_tx.clone(),
        }
    }

    /// Sends `job` onto one persistent lane sender, mapping missing/closed lanes to `(fault, reason)`.
    fn send_to<J: Job>(
        lane: Option<&Sender<Task>>,
        fault: proto::process::FaultKind,
        reason: &'static str,
        job: J,
    ) -> std::result::Result<(), (proto::process::FaultKind, String)> {
        lane.ok_or_else(|| (fault, reason.to_owned()))?
            .send(Box::new(QueuedJob(job)))
            .map_err(|_| (fault, reason.to_owned()))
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
            Lane::Serial => Self::send_to(
                self.operations.as_ref(),
                proto::process::FaultKind::Operations,
                "the operations thread ended",
                job,
            ),
            Lane::WorkPool => Self::send_to(
                self.work_pool.as_ref(),
                proto::process::FaultKind::Work,
                "the engine work pool ended",
                job,
            ),
            Lane::AdminPool => Self::send_to(
                self.admin_pool.as_ref(),
                proto::process::FaultKind::Work,
                "the engine admin pool ended",
                job,
            ),
            Lane::QueryPool => Self::send_to(
                self.query_pool.as_ref(),
                proto::process::FaultKind::Work,
                "the engine query pool ended",
                job,
            ),
            Lane::Handover(gpu) => self.submit_handover(gpu, job),
            Lane::Scheduler(scheduler) => self.submit_scheduler(scheduler, job),
            Lane::Detached(name) => {
                let handle = self.spawn_detached(name, job)?;
                let mut detached = service::lock(&self.detached);
                detached.retain(|existing| !existing.is_finished());
                detached.push(handle);
                Ok(())
            }
        }
    }

    /// Dispatches `job` onto the per-GPU FIFO handover worker for `gpu`, spawning the worker on
    /// first use so steady-state serving keeps zero handover threads.
    fn submit_handover<J: Job>(
        &self,
        gpu: [u8; 16],
        job: J,
    ) -> std::result::Result<(), (proto::process::FaultKind, String)> {
        let sender = {
            let mut guard = service::lock(&self.handover);
            let lanes = guard.as_mut().ok_or_else(|| {
                (
                    proto::process::FaultKind::Operations,
                    "the handover lane ended".to_owned(),
                )
            })?;
            if let Some(tx) = lanes.senders.get(&gpu) {
                tx.clone()
            } else {
                let name = format!("handover-{:02x}{:02x}", gpu[0], gpu[1]);
                let (tx, handles) = spawn_pool(&name, 1, &self.completed_tx, &self.context)
                    .map_err(|error| {
                        (
                            proto::process::FaultKind::Operations,
                            format!("starting the handover lane for {name}: {error}"),
                        )
                    })?;
                lanes.handles.extend(handles);
                lanes.senders.insert(gpu, tx.clone());
                tx
            }
        };
        sender.send(Box::new(QueuedJob(job))).map_err(|_| {
            (
                proto::process::FaultKind::Operations,
                "the handover lane ended".to_owned(),
            )
        })
    }

    /// Dispatches `job` onto the per-scheduler FIFO worker for `scheduler`, spawning the worker on
    /// first use.
    fn submit_scheduler<J: Job>(
        &self,
        scheduler: usize,
        job: J,
    ) -> std::result::Result<(), (proto::process::FaultKind, String)> {
        let sender = {
            let mut guard = service::lock(&self.scheduler_lanes);
            let lanes = guard.as_mut().ok_or_else(|| {
                (
                    proto::process::FaultKind::Operations,
                    "the scheduler lane ended".to_owned(),
                )
            })?;
            if let Some(tx) = lanes.senders.get(&scheduler) {
                tx.clone()
            } else {
                let name = format!("sched-ops-{scheduler}");
                let (tx, handles) = spawn_pool(&name, 1, &self.completed_tx, &self.context)
                    .map_err(|error| {
                        (
                            proto::process::FaultKind::Operations,
                            format!("starting the scheduler lane for {name}: {error}"),
                        )
                    })?;
                lanes.handles.extend(handles);
                lanes.senders.insert(scheduler, tx.clone());
                tx
            }
        };
        sender.send(Box::new(QueuedJob(job))).map_err(|_| {
            (
                proto::process::FaultKind::Operations,
                "the scheduler lane ended".to_owned(),
            )
        })
    }

    /// Enqueues a FIFO synchronization barrier on every currently active `Lane::Scheduler` worker
    /// and returns the receivers that fire once every job previously queued on those lanes has
    /// finished and posted its completion to `completed_tx`.
    pub(crate) fn scheduler_barriers(&self) -> Vec<Receiver<()>> {
        let senders: Vec<Sender<Task>> = {
            let guard = service::lock(&self.scheduler_lanes);
            guard
                .as_ref()
                .map(|lanes| lanes.senders.values().cloned().collect())
                .unwrap_or_default()
        };
        let mut barriers = Vec::with_capacity(senders.len());
        for sender in senders {
            let (tx, rx) = crossbeam_channel::bounded(1);
            let job = SilentJob::on(Lane::Serial, move |_| {
                let _ = tx.send(());
            });
            if sender.send(Box::new(QueuedJob(job))).is_ok() {
                barriers.push(rx);
            }
        }
        barriers
    }

    /// Spawns `job` on a named detached thread bound to this queue's [`EpochContext`] and returns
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
        let done = self.completed_tx.clone();
        let context = self.context.clone();
        let admission = context.admission();
        platform::background::spawn(
            std::thread::Builder::new().name(name.to_owned()),
            admission,
            move |background| {
                let _slot_ctx = context.enter();
                let output = job.run(background);
                if J::NOTIFY {
                    let _ = done.send(Box::new(FinishedJob::<J>(output)));
                }
            },
        )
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
    context: &EpochContext,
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
        // A lane thread holds a capability of background work, admitted as its epoch's background
        // threads are, and lends it to each job it runs.
        let admission = context.admission();
        let handle = platform::background::spawn(
            std::thread::Builder::new().name(thread_name),
            admission,
            move |background| {
                let _slot_ctx = context.enter();
                for job in rx {
                    // Once epoch cancellation triggers, drop queued unstarted jobs immediately
                    // without launching new storage or scheduler work during shutdown.
                    if context
                        .cancel
                        .as_ref()
                        .is_some_and(|cancel| cancel.is_cancelled())
                    {
                        drop(job);
                        continue;
                    }
                    if let Some(finished) = job.execute(background)
                        && done.send(finished).is_err()
                    {
                        return;
                    }
                }
            },
        )?;
        handles.push(handle);
    }
    Ok((tx, handles))
}

/// Job that computes an `Operated` reply off the control thread and answers `(front, id)` via
/// [`EpochLoop::operated`].
pub(crate) struct OperatedJob<F> {
    lane: Lane,
    front: usize,
    id: u64,
    work: F,
}

impl<F> OperatedJob<F>
where
    F: FnOnce(&Background) -> Result<Option<proto::request::wire::operated::Reports>>
        + Send
        + 'static,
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
    F: FnOnce(&Background) -> Result<Option<proto::request::wire::operated::Reports>>
        + Send
        + 'static,
{
    type Output = (
        usize,
        u64,
        Result<Option<proto::request::wire::operated::Reports>>,
    );

    fn lane(&self) -> Lane {
        self.lane
    }

    fn run(self, background: &Background) -> Self::Output {
        (self.front, self.id, (self.work)(background))
    }

    fn finish((front, id, result): Self::Output, proc: &mut EpochLoop, _: &Background) {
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
    W: FnOnce(&Background) -> O + Send + 'static,
    F: FnOnce(O, &mut EpochLoop, &Background) + Send + 'static,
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
    W: FnOnce(&Background) -> O + Send + 'static,
    F: FnOnce(O, &mut EpochLoop, &Background) + Send + 'static,
    O: Send + 'static,
{
    type Output = (O, F);

    fn lane(&self) -> Lane {
        self.lane
    }

    fn run(self, background: &Background) -> Self::Output {
        ((self.work)(background), self.finish)
    }

    fn finish((output, finish): Self::Output, proc: &mut EpochLoop, background: &Background) {
        finish(output, proc, background);
    }
}

/// Fire-and-forget maintenance job (`NOTIFY = false`) executed off the control thread without
/// waking the control loop on completion.
pub(crate) struct SilentJob<F> {
    lane: Lane,
    work: F,
}

impl<F: FnOnce(&Background) + Send + 'static> SilentJob<F> {
    pub(crate) fn serial(work: F) -> Self {
        Self::on(Lane::Serial, work)
    }

    pub(crate) fn on(lane: Lane, work: F) -> Self {
        Self { lane, work }
    }
}

impl<F: FnOnce(&Background) + Send + 'static> Job for SilentJob<F> {
    type Output = ();
    const NOTIFY: bool = false;

    fn lane(&self) -> Lane {
        self.lane
    }

    fn run(self, background: &Background) {
        (self.work)(background);
    }

    fn finish((): (), _proc: &mut EpochLoop, _: &Background) {}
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

        fn run(self, _background: &Background) -> usize {
            self.log.lock().unwrap().push(self.value);
            self.value
        }

        fn finish(_output: usize, _proc: &mut EpochLoop, _: &Background) {}
    }

    #[test]
    fn serial_lane_preserves_fifo_order_and_silent_jobs_skip_notifications() {
        let queue =
            JobQueue::with_context(EpochContext::default(), 1, 1).expect("job queue starts");
        let log = Arc::new(Mutex::new(Vec::new()));

        // Silent job runs first on the serial lane without emitting a completion.
        let silent_log = Arc::clone(&log);
        queue
            .submit(SilentJob::serial(move |_| {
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
        let queue =
            JobQueue::with_context(EpochContext::default(), 1, 1).expect("job queue starts");
        let ran = Arc::new(Mutex::new(Vec::new()));

        let ran_detached = Arc::clone(&ran);
        queue
            .submit(RecordOrder {
                lane: Lane::Detached("test-detached"),
                value: 42,
                log: ran_detached,
            })
            .expect("detached job submits");

        assert!(queue.control().post(|_proc, _| {}));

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
        let queue =
            JobQueue::with_context(EpochContext::default(), 1, 1).expect("job queue starts");
        let sentinel = Arc::new(());
        let carried = Arc::clone(&sentinel);
        queue
            .submit(SilentJob::serial(move |_| {
                let _hold = carried;
            }))
            .expect("serial job submits");
        drop(queue);
        // Once `JobQueue::drop` returns, every pool thread has finished its queued work and exited.
        assert_eq!(Arc::strong_count(&sentinel), 1);
    }

    #[test]
    fn handover_lane_preserves_fifo_order_per_gpu_and_joins_on_drop() {
        let queue =
            JobQueue::with_context(EpochContext::default(), 1, 1).expect("job queue starts");
        let gpu_a = [0xaa; 16];
        let gpu_b = [0xbb; 16];
        let log_a = Arc::new(Mutex::new(Vec::new()));
        let log_b = Arc::new(Mutex::new(Vec::new()));

        for value in 1..=4 {
            queue
                .submit(RecordOrder {
                    lane: Lane::Handover(gpu_a),
                    value,
                    log: Arc::clone(&log_a),
                })
                .expect("handover job submits on gpu_a");
        }
        queue
            .submit(RecordOrder {
                lane: Lane::Handover(gpu_b),
                value: 99,
                log: Arc::clone(&log_b),
            })
            .expect("handover job submits on gpu_b");

        let completions = queue.completions();
        for _ in 0..5 {
            completions
                .recv_timeout(Duration::from_secs(5))
                .expect("handover job completes");
        }
        assert_eq!(*log_a.lock().unwrap(), vec![1, 2, 3, 4]);
        assert_eq!(*log_b.lock().unwrap(), vec![99]);

        let sentinel = Arc::new(());
        let carried = Arc::clone(&sentinel);
        queue
            .submit(SilentJob::on(Lane::Handover(gpu_a), move |_| {
                let _hold = carried;
            }))
            .expect("silent handover job submits");
        drop(queue);
        assert_eq!(Arc::strong_count(&sentinel), 1);
    }

    #[test]
    fn scheduler_lanes_run_disjoint_schedulers_concurrently_and_barriers_wait_for_fifo_tail() {
        let queue =
            JobQueue::with_context(EpochContext::default(), 1, 1).expect("job queue starts");
        let rendezvous = Arc::new(std::sync::Barrier::new(2));
        let log_0 = Arc::new(Mutex::new(Vec::new()));
        let log_1 = Arc::new(Mutex::new(Vec::new()));

        // Two distinct scheduler lanes must execute simultaneously: if they serialized, this
        // 2-party barrier would deadlock.
        let r0 = Arc::clone(&rendezvous);
        let l0 = Arc::clone(&log_0);
        queue
            .submit(SilentJob::on(Lane::Scheduler(0), move |_| {
                r0.wait();
                l0.lock().unwrap().push(1);
            }))
            .expect("scheduler 0 job submits");

        let r1 = Arc::clone(&rendezvous);
        let l1 = Arc::clone(&log_1);
        queue
            .submit(SilentJob::on(Lane::Scheduler(1), move |_| {
                r1.wait();
                l1.lock().unwrap().push(10);
            }))
            .expect("scheduler 1 job submits");

        // Follow-up jobs on the same scheduler lane preserve FIFO order behind the barrier job.
        let l0_second = Arc::clone(&log_0);
        queue
            .submit(SilentJob::on(Lane::Scheduler(0), move |_| {
                l0_second.lock().unwrap().push(2);
            }))
            .expect("scheduler 0 second job submits");

        // Barriers enqueued now must fire only after all previously submitted scheduler-lane work.
        let barriers = queue.scheduler_barriers();
        assert_eq!(barriers.len(), 2);
        for barrier in barriers {
            barrier
                .recv_timeout(Duration::from_secs(5))
                .expect("scheduler lane barrier completes");
        }
        assert_eq!(*log_0.lock().unwrap(), vec![1, 2]);
        assert_eq!(*log_1.lock().unwrap(), vec![10]);

        drop(queue);
    }

    #[test]
    fn pool_thread_counts_bound_high_core_hosts_and_honor_explicit_config() {
        let mut worker = proto::config::WorkerConfig::default();
        // Default host_queue_depth = 4, host_threads = None.
        // 144-core host (cgroup budget = 72) with 1 local GPU stays compact instead of spawning 72.
        assert_eq!(pool_thread_counts_for(&worker, 1, 72, Some(256)), (4, 4));
        // 4 local GPUs scales linearly with local ranks * queue depth, bounded by cgroup CPUs.
        assert_eq!(pool_thread_counts_for(&worker, 4, 72, Some(256)), (16, 4));
        // Tight host memory budget relative to `Budget::MODEL.memory` clamps both pools.
        assert_eq!(pool_thread_counts_for(&worker, 4, 72, Some(2)), (2, 2));
        // Tight cgroup CPU budget clamps both pools.
        assert_eq!(pool_thread_counts_for(&worker, 4, 3, Some(256)), (3, 3));
        // Explicit `worker.host_threads` is honored directly for `work`, while `query` stays
        // bounded by `host_queue_depth`, `work`, and memory slots.
        worker.host_threads = Some(NonZeroUsize::new(6).unwrap());
        assert_eq!(pool_thread_counts_for(&worker, 1, 6, Some(256)), (6, 4));
        worker.host_threads = Some(NonZeroUsize::new(2).unwrap());
        assert_eq!(pool_thread_counts_for(&worker, 4, 2, Some(256)), (2, 2));
    }
}
