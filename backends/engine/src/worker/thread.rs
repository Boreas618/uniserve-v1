//! The worker thread loop and job execution state.

use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::ops::ControlFlow;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use ops::Generation;
use platform::DeviceId;
use platform::cupti::blocking::{Calls, Watched};
use service::lock;
use storage::runtime::{Request, RequestId};

use super::capture::{self, Capturer, Key, Readiness, Work};
use super::completion::{Status, Waker, add_stamp};
use super::queue::{Entry, Queue};
use super::shadow::{Pairing, Shadows};
use super::{
    COUNT_PERIOD, Change, Counters, Error, Fault, Job, MODEL_FORWARD, PassGate, PassGuard,
    Profiled, Reshape, Result, Sequences, Started, admitted, alone, empty, forwards,
};
use crate::batch::{Batch, BatchOutput, Shape};
use crate::memory::tables::{BlockCopy, BlockTables};
use crate::profiling;
use crate::runner::buckets::Bucket;
use crate::runner::graphs::{Graph, Retargeted};
use crate::runner::{Forward, Runner};

/// The retarget plans of a generation's modules, each by the key of the module it replaces.
type Retargets = Vec<(Key, crate::runner::graphs::RetargetPlan)>;

/// What a hand-off captures beside its buckets: the capture instances, the further capturers of
/// each runner by its index, and whether the buckets are captured again.
type CaptureExtras = (
    capture::Instances,
    BTreeMap<usize, Vec<Box<dyn crate::runner::Forward>>>,
    bool,
);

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
    /// ([`Graphs::generation`](crate::runner::graphs::Graphs::generation)); a shadow batch reads
    /// the two it compares here.
    kernels: BTreeMap<u64, Arc<Generation>>,
    /// The capture thread, which the worker hands warm-up's and each generation's buckets.
    capturer: Capturer,
    /// What the capture thread made ready, as the worker installs it.
    readiness: Arc<Readiness>,
    /// The flag of each generation passed to the capture thread, which a rollback sets so the
    /// thread examines no further bucket of it.
    cancelled: BTreeMap<u64, Arc<std::sync::atomic::AtomicBool>>,
    counters: Arc<Counters>,
    uncompared: Arc<Mutex<Vec<String>>>,
    comparison_diffs: Arc<Mutex<Vec<f64>>>,
    paired: Arc<AtomicU64>,
    /// The shapes whose paired forward of the generation being prepared compared no call of a
    /// function it changes ([`Worker::barren`]): their forwards launch the same calls whatever the
    /// batch, so the shadow pass shadows them no more.
    barren: Arc<Mutex<HashSet<Shape>>>,
    /// Each runner's free list of graphs beside its own for the instances of its paired forwards
    /// (`Runner::reference`), made when the worker starts and refilled as each forward ends
    /// (`Forward::into_graphs`), so a pair makes and destroys no stream or event on this thread.
    free_lists: Vec<Vec<crate::runner::graphs::Graphs>>,
    /// The thread that computes the paired forwards of shadow batches beside the serving steps.
    shadows: Shadows,
    /// Each runner's detached graphs (`Runner::detach`), `None` for a runner that computes no
    /// paired forward and while one of its paired forwards is in flight on the shadow thread,
    /// which holds them until the forward's outcome returns them.
    detached: Vec<Option<crate::runner::graphs::Graphs>>,
    /// The functions the generation being prepared changes ([`Reshape`]): what its paired
    /// forwards compare, when it changes the model.
    compared: Vec<String>,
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
    tables: BlockTables,
    /// Where the rank states its ended sequence, as rank `rank`.
    sequences: Arc<Sequences>,
    rank: usize,
    /// The number of the last numbered job the rank launched: the stamp of a request it applies.
    launched: u64,
    /// The numbered jobs the rank launched that have not ended: a job of several turns ends with
    /// its last, after later jobs; a failed job ends once the device has passed it.
    open: BTreeSet<u64>,
    /// Gates for earlier subset-dispatched local jobs (such as `encode_image` on a sibling TP
    /// rank) that this worker passed; drained before entering any subsequent collective batch.
    pending_passes: Vec<PassGate>,
    /// By the number of the batch they launched with, the `Moved` of the moves the rank carried
    /// out, which return with that batch's end, stamped with it: the move's copy ran on the
    /// batch's stream ahead of it.
    moved: BTreeMap<u64, Vec<Request>>,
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
        uncompared: Arc<Mutex<Vec<String>>>,
        comparison_diffs: Arc<Mutex<Vec<f64>>>,
        (paired, barren): (Arc<AtomicU64>, Arc<Mutex<HashSet<Shape>>>),
        free_lists: Vec<Vec<crate::runner::graphs::Graphs>>,
        (shadows, detached): (Shadows, Vec<Option<crate::runner::graphs::Graphs>>),
        fault: Arc<Fault>,
        tables: BlockTables,
        sequences: Arc<Sequences>,
        rank: usize,
    ) -> Self {
        Self {
            device,
            runners,
            groups,
            queue,
            kernels,
            capturer,
            readiness,
            cancelled: BTreeMap::new(),
            counters,
            uncompared,
            comparison_diffs,
            paired,
            barren,
            free_lists,
            shadows,
            detached,
            compared: Vec::new(),
            sticky: None,
            fault,
            blocking: Calls::default(),
            forwards: (0, 0),
            counts_stated: Instant::now(),
            tables,
            sequences,
            rank,
            launched: 0,
            open: BTreeSet::new(),
            pending_passes: Vec::new(),
            moved: BTreeMap::new(),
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

            // A timeline shows each turn's host work beside the kernels it issues, under the
            // batch it belongs to (`docs/profiling.md`); the range closes with the turn.
            let range = profiling::ranges::range(job.range(), job.batch().map(|batch| batch.id.0));
            let turn = self.turn(job, started.saturating_duration_since(submitted));
            drop(range);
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
                Ok(ControlFlow::Continue(job)) => {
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
                Ok(ControlFlow::Break(returned)) => self.queue.complete(submission, Ok(returned)),
                Err(error) => {
                    tracing::warn!(
                        device = ?self.device,
                        %error,
                        in_flight = self.queue.performing().as_deref().unwrap_or_default(),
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
    /// whose workers retire alike when the engine closes their queues. A device with a sticky
    /// error, whose work never retires, leaves its transports and its communicators to the
    /// process's exit.
    fn retire(self) {
        let Self {
            device,
            mut runners,
            groups,
            capturer,
            shadows,
            detached,
            free_lists,
            sticky,
            ..
        } = self;

        // The members outlive their runners: a transport's group and the package's link to it
        // are the member's, and the release follows the graphs that captured exchanges over it.
        let members: Vec<_> = runners
            .iter_mut()
            .filter_map(|runner| runner.leave_union())
            .collect();

        // The capture thread's instances hold groups beside the runners' and the graphs they
        // captured; the shadow thread and the detached graphs hold the groups apart from them;
        // the runners hold the graphs that serve.
        drop(shadows);
        drop(detached);
        drop(free_lists);
        drop(capturer);
        drop(runners);

        if let Some(error) = sticky {
            tracing::warn!(
                ?device,
                %error,
                "the device's context failed: its transports and communicators are left to the \
                 process's exit"
            );
            return;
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
        queued: Duration,
    ) -> Result<ControlFlow<(BatchOutput, Vec<Request>), Job>> {
        // The number of a numbered job, and whether this turn is its first.
        let (sequence, first) = match &job {
            Job::Execute { sequence, .. } => (*sequence, true),
            Job::Resume { sequence, .. } => (Some(*sequence), false),
            Job::Pass { sequence, .. } => (Some(*sequence), true),
            Job::Shadow { sequence, .. } => (Some(*sequence), true),
            _ => (None, false),
        };
        if let Some(sequence) = sequence
            && first
        {
            self.launch(sequence);
        }

        let turn = self.perform(job, queued);
        if turn.is_err() {
            // A failure may be the first symptom of a sticky error.
            self.check_sticky();
        }

        if let Some(sequence) = sequence
            && !matches!(turn, Ok(ControlFlow::Continue(_)))
        {
            self.end(sequence, turn.is_ok());
        }
        turn
    }

    /// The rank launched the group's job number `sequence`.
    fn launch(&mut self, sequence: u64) {
        self.launched = self.launched.max(sequence);
        self.open.insert(sequence);
    }

    /// The group's job number `sequence` ended, `ran` when it succeeded: the rank states the
    /// last number it has ended with every earlier one ended. A failed job ends only once the
    /// device has passed everything the runners issued; while that is unknown it stays open, and
    /// nothing after it counts as ended.
    fn end(&mut self, sequence: u64, ran: bool) {
        if !ran && let Err(error) = self.settle() {
            tracing::error!(
                device = ?self.device,
                sequence,
                %error,
                "a failed job's device work cannot be awaited; the group's completed word stays \
                 below it"
            );
            return;
        }

        self.open.remove(&sequence);
        // Numbers start at 1: the one before the first open job is at least 0, which names none.
        let ended = match self.open.first() {
            Some(first) => first.saturating_sub(1),
            None => self.launched,
        };
        self.sequences.ended(self.rank, ended);
    }

    /// Performs one turn of `job`, which waited `queued` in the queue: the job's value when it
    /// ended, or the job's remainder, which goes back to the tail of the queue.
    fn perform(
        &mut self,
        job: Job,
        queued: Duration,
    ) -> Result<ControlFlow<(BatchOutput, Vec<Request>), Job>> {
        let done = ControlFlow::Break((BatchOutput::default(), Vec::new()));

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
            Job::Pass { wait, .. } => {
                if let Some(gate) = wait {
                    self.pending_passes.push(gate);
                }
                Ok(done)
            }
            Job::Shadow { batch, sequence } => {
                for gate in self.pending_passes.drain(..) {
                    gate.wait();
                }
                // A paired forward the shadow thread computes leaves the batch's remainder to
                // wait for it.
                match self.shadow(&batch, sequence)? {
                    Some(runner) => Ok(ControlFlow::Continue(Job::Paired {
                        batch,
                        sequence,
                        runner,
                        compared: false,
                    })),
                    None => Ok(done),
                }
            }
            Job::Paired {
                batch,
                sequence,
                runner,
                compared: false,
            } => {
                // The snapshot's copies passed: nothing of the batch's requests is read any more.
                self.end(sequence, true);
                Ok(ControlFlow::Continue(Job::Paired {
                    batch,
                    sequence,
                    runner,
                    compared: true,
                }))
            }
            Job::Paired {
                batch,
                sequence,
                runner,
                compared: true,
            } => {
                self.paired(&batch, sequence, runner)?;
                Ok(done)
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
            Job::Stamp(requests) => Ok(ControlFlow::Break((
                BatchOutput::default(),
                self.stamp(requests)?,
            ))),
            Job::Capture => {
                self.capture()?;
                Ok(done)
            }
            Job::Prepare(next, change) => {
                self.prepare(&next, change)?;
                Ok(done)
            }
            Job::Captured {
                generation,
                key,
                result,
            } => {
                self.captured(generation, key, result)?;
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
                self.commit(number)?;
                Ok(done)
            }
            Job::Rollback(number) => {
                self.rollback(number)?;
                Ok(done)
            }
            Job::Control {
                operation, quiesce, ..
            } => {
                if quiesce {
                    self.settle()?;
                }
                operation(&mut self.runners)?;
                Ok(done)
            }
        }
    }

    /// Applies `requests` to the tables and stamps each with the number of the last job the rank
    /// launched, as this group's stamp.
    fn stamp(&mut self, mut requests: Vec<Request>) -> Result<Vec<Request>> {
        let group = self.tables.group();

        for request in &mut requests {
            self.tables.apply(request)?;
            add_stamp(request, group, self.launched);
        }
        Ok(requests)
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
        batch: Arc<Batch>,
        sequence: Option<u64>,
        queued: Duration,
        guard: Option<PassGuard>,
    ) -> Result<ControlFlow<(BatchOutput, Vec<Request>), Job>> {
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

        if let Some(sequence) = sequence
            && !is_alone
        {
            self.carry_moves(index, (sequence, batch.copy_budget));
        }
        self.write_tables()?;
        let mut copies = if sequence.is_some() && !is_alone {
            self.start_copies(index, batch.copy_budget)
        } else {
            (Vec::new(), Vec::new(), Vec::new())
        };

        // The step's range markers are launched by the graphs, around the forward itself, which
        // `start` may issue.
        if forwards(&batch) {
            self.runners[index].graphs().mark_step(step);
        }
        // Every forward of the batch replays graphs of at most the generation its scheduler
        // stamped it with.
        self.runners[index].graphs().stamp(batch.kernels);

        // A numbered batch whose work runs on beyond its runner's call (host work on a thread
        // pool, or a step the device computes while the worker issues the next) leaves the worker
        // while it runs, its number open; the work's end puts its remainder back in the queue.
        if let Some(sequence) = sequence
            && !empty(&batch)
        {
            let queue = Arc::clone(&self.queue);
            let resume: Waker = Arc::new(move || queue.resume(sequence));

            match self.runners[index].start(&batch, &self.tables, &mut copies.2, resume) {
                Ok(false) => {}
                Ok(true) => {
                    return Ok(ControlFlow::Continue(Job::Resume {
                        batch,
                        sequence,
                        copies,
                        queued,
                        guard,
                    }));
                }
                Err(error) => return Err(self.failed(error, Some(sequence), copies.0)),
            }
        }

        let output = self.runners[index].execute(&batch, &self.tables);
        let result = self.ended(
            &batch,
            sequence.unwrap_or(self.launched),
            output,
            copies,
            queued,
        )?;
        drop(guard);
        Ok(ControlFlow::Break(result))
    }

    /// Ends `batch`, numbered `sequence`, whose runner returned `output`, with `copies`, the
    /// copies that started with it and the runners that issued them; the batch waited `queued.0`
    /// in the queue, and its first turn began at `queued.1`. Returns the output and the stamped
    /// `Finish` of each copy.
    ///
    /// # Errors
    ///
    /// The runner's failure, or a wait for the copies that failed, carrying the copies'
    /// `Finish { ok: false }` ([`Thread::failed`]).
    fn ended(
        &mut self,
        batch: &Batch,
        sequence: u64,
        output: Result<BatchOutput>,
        (copies, sync_issuers, copy_waits): Started,
        (queued, started): (Duration, Instant),
    ) -> Result<(BatchOutput, Vec<Request>)> {
        // Wait for any per-batch copy events that were not handed off to a lander thread, and
        // for runners that still require a synchronous `wait_copies` barrier.
        let output = output.and_then(|output| {
            for wait in &copy_waits {
                wait.wait()?;
            }
            for &index in &sync_issuers {
                self.runners[index].wait_copies()?;
            }
            Ok(output)
        });
        let mut output = match output {
            Ok(output) => output,
            Err(error) => return Err(self.failed(error, Some(sequence), copies)),
        };

        // The batch ended, and the copies and moves with it.
        let mut finished = self.finish(copies, sequence)?;
        finished.extend(self.moved.remove(&sequence).unwrap_or_default());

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
            output.forward_stats =
                profiling::forward_stats(device, &mut self.blocking, ran, step_us);
            // The operator launches and the expert tokens go with a result about once a second:
            // expanding the steps' forwards through their launch tables costs a map entry per
            // launch of a table, and the experts' counters are read from the device behind the
            // stream.
            if self.counts_stated.elapsed() >= COUNT_PERIOD {
                self.counts_stated = std::time::Instant::now();
                let mut counted = proto::report::ForwardStats::default();
                for runner in &self.runners {
                    for (launch, count) in runner.graphs().take_kernels() {
                        *counted.kernel_launches.entry(launch).or_default() += count;
                    }
                    // A read the driver refused leaves the counters on the device, whose next
                    // read states them; the batch's own work is not the read's.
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
                total_ms = started.elapsed().as_millis() as u64,
                "a media batch was executed"
            );
        }
        Ok((output, finished))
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
            self.tables.apply(&finish)?;
            add_stamp(&mut finish, group, sequence);
            finished.push(finish);
        }
        Ok(finished)
    }

    /// The failure of a batch, numbered `sequence` when it is a numbered one, whose runner failed
    /// with `error` after `copies` started with it.
    ///
    /// Once the device has passed everything the runners issued, their copies included
    /// ([`Thread::settle`]), each copy is reported failed: its result is unknown, and the
    /// scheduler learns it with the batch instead of at its bound. The failure then carries their `Finish { ok: false }`, stamped
    /// with this batch ([`Error::Copies`]). While the device's progress is unknown it carries
    /// none: the batch stays open, the group's `completed` stays below it, and whatever later
    /// gives the copies up is covered by a stamp no lower than the batch's.
    fn failed(
        &mut self,
        error: Error,
        sequence: Option<u64>,
        copies: Vec<(RequestId, bool)>,
    ) -> Error {
        let moved = sequence
            .and_then(|sequence| self.moved.remove(&sequence))
            .unwrap_or_default();
        if copies.is_empty() && moved.is_empty() {
            return error;
        }
        if let Err(unsettled) = self.settle() {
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
        match self.finish(given_up, sequence.unwrap_or(self.launched)) {
            Ok(mut finished) => {
                // A move's copy ran on the batch's stream, which the device passed: its entries
                // name the new place, and it is reported as carried out.
                finished.extend(moved);
                Error::Copies {
                    error: Box::new(error),
                    finished,
                }
            }
            Err(_) => error,
        }
    }

    /// Hands every runner the tables' changes since they were last written.
    ///
    /// The changes leave the tables only once every runner wrote them ([`BlockTables::written`]).
    /// A write that fails fails the job that called it, and the changes stay stated whole: the
    /// next batch writes them again before it runs, or fails with the same refusal, which the
    /// scheduler, whose completions the tables hold, stops on. No batch reads a device table
    /// that misses a change, whichever job's write failed first.
    ///
    /// # Errors
    ///
    /// What a runner's table write fails with.
    fn write_tables(&mut self) -> Result<()> {
        let changes = self.tables.changes();
        if changes.is_empty() {
            return Ok(());
        }

        for runner in &mut self.runners {
            runner.write_tables(&changes)?;
        }
        self.tables.written();
        Ok(())
    }

    /// Carries out, with the batch numbered `sequence` that runner `index` runs next, the oldest
    /// moves of pages the buffer pool asked for that the batch's copy budget `budget` admits
    /// ([`BlockTables::start_moves`]): the runner whose memory holds
    /// both places copies each page on its stream, behind every batch launched before and ahead
    /// of this one, and the tables repoint every entry that names the page, which the table write
    /// before this batch states. Each move's `Moved` returns with the batch's end, stamped with
    /// it. A move whose copy no runner issues, or whose places the rank holds one of alone, is
    /// reported not carried out, and its entries keep the page they name.
    fn carry_moves(&mut self, index: usize, (sequence, budget): (u64, u64)) {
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
        let issued = match copied.first() {
            None => true,
            Some((page, to)) => {
                let regions: BTreeSet<u8> = [page.arena, to.arena]
                    .into_iter()
                    .filter_map(|arena| u8::try_from(arena).ok())
                    .collect();
                let result = match self.copier(index, &regions) {
                    Some(runner) => self.runners[runner].move_pages(&copied),
                    None => Err(Error::Invalid(format!(
                        "no runner of the rank maps arena {}, which a move names",
                        page.arena
                    ))),
                };
                if let Err(error) = &result {
                    tracing::error!(
                        device = ?self.device,
                        %error,
                        moves = copied.len(),
                        "the moves of a batch were not issued and are reported not carried out"
                    );
                }
                result.is_ok()
            }
        };

        let mut moved = Vec::with_capacity(moves.len());
        for page_move in &moves {
            let ok = page_move.possible && (!page_move.copies || issued);
            self.tables.moved(page_move, ok);
            let mut request = BlockTables::moved_request(page_move, ok, Vec::new());
            add_stamp(&mut request, group, sequence);
            moved.push(request);
        }
        self.moved.entry(sequence).or_default().extend(moved);
    }

    /// Starts, for the batch runner `index` runs next, the oldest copies no batch has started
    /// that the batch's copy budget `budget` admits, each on the runner whose memory holds it
    /// ([`Thread::copier`]). Returns the copies with whether each was issued, and the runners
    /// that were passed some: a copy its runner cannot issue, or that no runner maps, is
    /// reported failed, and the batch still runs.
    fn start_copies(&mut self, index: usize, budget: u64) -> Started {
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

        // Each runner issues its copies in one call, in the order they were queued. Runners that
        // return async `CopyWait` handles cover their copies without blocking `thread="device"`.
        let mut issued = BTreeMap::new();
        let mut sync_issuers = Vec::new();
        let mut copy_waits = Vec::new();
        for (&runner, copies) in &given {
            let result = self.runners[runner].copy(copies);
            match &result {
                Ok(()) => match self.runners[runner].take_copy_waits() {
                    Some(waits) => copy_waits.extend(waits),
                    None => sync_issuers.push(runner),
                },
                Err(error) => {
                    tracing::warn!(
                        device = ?self.device,
                        runner,
                        %error,
                        copies = copies.len(),
                        "the copies a runner was passed were not issued and are reported failed"
                    );
                    sync_issuers.push(runner);
                }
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
        (started, sync_issuers, copy_waits)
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

    /// The paired forward of the shadow batch `batch`: while a generation is prepared, every
    /// call of a function it changed computed by both sides on the same inputs, which the shadow
    /// thread computes from the batch's snapshot (`Runner::snapshot_shadow`,
    /// `Graphs::compare_detached`); and the step computed whole by each side when a probe judges
    /// `Model::forward`, on this thread; while one is on trial, the step computed whole by the
    /// kept side and the serving one for that probe (`Graphs::agreement`). Returns the runner
    /// whose detached paired forward the shadow thread computes, whose outcome ends the batch
    /// ([`Job::Paired`]); `None` when the batch ended here.
    ///
    /// A batch that ends here returns only once the device has passed everything its turn
    /// issued on the runner's stream, whichever paired forwards ran or failed: its inputs and
    /// the history copies into its scratch pages read the blocks of the batch's requests, which
    /// the buffer pool may hand to another owner once `completed` covers the batch. A detached
    /// one's number ends once the snapshot's copies passed, which the shadow thread waits for.
    fn shadow(&mut self, batch: &Batch, sequence: u64) -> Result<Option<usize>> {
        let index = self.runner_of(&batch.function)?;
        if !self.kernels.contains_key(&batch.kernels) {
            return Err(Error::Invariant(format!(
                "shadow batch {} names generation {}, which this worker does not hold",
                batch.id.0, batch.kernels
            )));
        }
        self.write_tables()?;

        let paired = self.pair(batch, index, sequence);
        if matches!(paired, Ok(true)) {
            return Ok(Some(index));
        }
        // The runner's graphs issue on the stream the runner's page work does: what the stream
        // passed covers the inputs, the history copies and the paired forwards alike.
        let passed = match self.runners[index].graphs().stream() {
            Some(stream) => stream.synchronize().map_err(Error::from),
            None => Ok(()),
        };
        paired?;
        passed.map(|()| None)
    }

    /// The paired forwards of the shadow batch `batch`, whose function runner `index` serves
    /// ([`Thread::shadow`]), over tables the turn wrote: the probe's whole-step forwards, issued
    /// and read here, and the comparison of the changed functions, whose snapshot is taken here
    /// and handed to the shadow thread under the batch's number `sequence`. Returns whether it
    /// was handed.
    fn pair(&mut self, batch: &Batch, index: usize, sequence: u64) -> Result<bool> {
        // A shadow batch of the generation that serves is a trial's, judged against the
        // generation kept before it; any other is of the generation being prepared.
        let serving = self.serving()?;
        let trial = serving.number() == batch.kernels;
        let kernels = match trial {
            true => self
                .kernels
                .range(..batch.kernels)
                .next_back()
                .map(|(_, kept)| (Arc::clone(kept), Arc::clone(&serving))),
            false => self
                .kernels
                .get(&batch.kernels)
                .map(|next| (Arc::clone(&serving), Arc::clone(next))),
        };
        let Some(kernels) = kernels else {
            return Ok(false);
        };

        // A probe of `Model::forward` judges the update by the tokens each side chooses over
        // the batch's inputs, the step computed whole by each: while the generation prepares,
        // the reference with the serving model and the candidate with the prepared one (the
        // serving one when the generation changes no model); on trial, the reference with the
        // kept model (the serving one when it changed none) and the candidate with the serving.
        //
        // It judges the steps of running requests. A batch the engine formed of its own, whose
        // rows name no request slot (`runner::step::synthetic`), has no live state to copy in
        // before each forward: its step advances the state its history left in the scratch set
        // in place, so it is computed by the one paired forward that compares its calls, which
        // reads that state as the history left it.
        if crate::probes::attached(MODEL_FORWARD) {
            let runner = &mut self.runners[index];
            // The inputs are prepared again for the paired forward, which issues them; a paired
            // forward writes nothing a serving request reads, which the runner's shadow inputs
            // state.
            let bucket = runner.prepare_shadow_inputs(batch, &self.tables)?;
            let free = &mut self.free_lists[index];
            let serving = runner.reference(free)?;
            let sides = match trial {
                true => runner.kept(free)?.map(Some),
                false => runner.compared(free)?.map(Some),
            };
            if let Some(serving) = &serving {
                let graphs = runner.graphs();
                let other = sides.as_ref().and_then(Option::as_ref);
                let (reference, candidate): (&dyn Forward, &dyn Forward) = match (trial, other) {
                    (true, Some(kept)) => (&**kept, &**serving),
                    (false, Some(prepared)) => (&**serving, &**prepared),
                    (_, None) => (&**serving, &**serving),
                };
                let read = |outputs: &[tensor::Tensor]| {
                    runner
                        .chosen(outputs)
                        .map(|tokens| (tokens, runner.candidates(outputs)))
                };
                let start = registry::clock::now();
                let paired =
                    graphs.agreement((reference, candidate), kernels.clone(), &bucket, &read)?;
                if let Some((candidate, reference)) = paired {
                    // The agreement of the two sides' whole steps is the update's comparison
                    // only for a generation that changes no function: one that changes some is
                    // compared call by call below.
                    if self.compared.is_empty() {
                        self.paired.fetch_add(1, Ordering::Relaxed);
                    }
                    close_pair(batch, start, candidate, reference);
                }
            }
            for forward in [serving, sides.flatten()].into_iter().flatten() {
                self.free_lists[index].extend(forward.into_graphs());
            }
        }

        // A trial compares no function, and a generation that changes none has nothing to.
        if trial || self.compared.is_empty() {
            return Ok(false);
        }

        // A generation of another model compares the functions it changes through its prepared
        // model; one that keeps the serving model (such as a kernel-source-only update) compares
        // them through the serving model itself, launching each changed call under the prepared
        // generation and then again under the kept generation (`ops::comparison::keep`). The
        // snapshot is taken on the runner's stream ahead of the batch's step, and the shadow
        // thread computes the forward over the runner's detached graphs.
        let runner = &mut self.runners[index];
        let snapshot = runner.snapshot_shadow(batch, &self.tables)?;
        let (bucket, inputs, taken) = match snapshot {
            crate::runner::Snapshot::Taken {
                bucket,
                inputs,
                taken,
            } => (bucket, inputs, taken),
            crate::runner::Snapshot::Unpaired { bucket, reason } => {
                runner.graphs().record_unpaired(&bucket, &reason);
                tracing::info!(
                    device = ?self.device,
                    runner = index,
                    calls = 0,
                    %bucket,
                    generation = batch.kernels,
                    %reason,
                    "a shadow batch's paired forward computes none of its calls"
                );
                self.publish_uncompared();
                return Ok(false);
            }
        };
        let comparison = runner.graphs().comparison().ok_or(Error::State(
            "the runner's graphs were given no shadow region",
        ))?;
        let graphs = self
            .detached
            .get_mut(index)
            .and_then(Option::take)
            .ok_or_else(|| {
                Error::Invariant(format!(
                    "runner {index} computes no detached paired forward, or one is in flight"
                ))
            })?;
        let detached = self.runners[index].detached(graphs)?;
        self.shadows.submit(Pairing {
            sequence,
            detached,
            comparison,
            kernels,
            bucket,
            changed: self.compared.clone(),
            inputs,
            taken,
        })?;
        Ok(true)
    }

    /// Ends shadow batch `batch`, numbered `sequence`, whose paired forward runner `runner`'s
    /// detached graphs computed on the shadow thread ([`Thread::shadow`]): the graphs return to
    /// the runner, and the comparison is stated. Only a paired forward that compared a call of a
    /// changed function is a comparison of the update ([`Worker::paired`]): one that reached
    /// none compared nothing, and the shape it shadowed, whose forward launches the same calls
    /// whatever the batch, is shadowed no more while the generation is prepared
    /// ([`Worker::barren`]).
    ///
    /// # Errors
    ///
    /// The comparison's refusal or the forward's failure, which fails the shadow batch and so
    /// its pass; an outcome that never came.
    fn paired(&mut self, batch: &Batch, sequence: u64, runner: usize) -> Result<()> {
        let outcome = self.shadows.take(sequence).ok_or_else(|| {
            Error::Invariant(format!(
                "shadow batch {} was resumed with no outcome of its paired forward",
                batch.id.0
            ))
        })?;
        // A commit that replaced the runner's shape meanwhile detached it anew: the graphs of
        // the shape it replaced are released.
        if let Some(slot) = self.detached.get_mut(runner)
            && slot.is_none()
        {
            *slot = outcome.graphs;
        }
        let (calls, largest) = outcome.compared?;

        if calls > 0 {
            self.paired.fetch_add(1, Ordering::Relaxed);
            lock(&self.comparison_diffs).push(f64::from(largest));
        } else {
            lock(&self.barren).insert(batch.shape.clone());
        }
        tracing::info!(
            device = ?self.device,
            runner,
            calls,
            largest,
            bucket = %outcome.bucket,
            generation = batch.kernels,
            "a paired forward compared the changed functions with the ones they replace"
        );
        self.publish_uncompared();
        Ok(())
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
    fn capture(&mut self) -> Result<()> {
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
            buckets.extend(
                runner
                    .buckets()
                    .into_iter()
                    .filter(|bucket| !captured.contains(bucket))
                    .map(|bucket| ((index, bucket), None)),
            );
        }

        const WARMUP_EXTRA_CAPTURERS: usize = 3;
        let mut extra_capturers = BTreeMap::new();
        if self.device.is_some() && buckets.len() >= 8 {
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

        self.queue.note(format!(
            "warming up: {} buckets passed to the capture thread",
            buckets.len()
        ));
        let buckets = buckets
            .into_iter()
            .map(|(key, held)| (key, held, true))
            .collect();
        self.hand_with_extra(
            kernels,
            None,
            buckets,
            (capture::Instances::new(), extra_capturers, false),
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
    ///   forward instances of the shape for the capture thread; its serving graphs prepare the
    ///   generation for paired forwards alone (`Graphs::pair`).
    /// - [`Change::Model`]: a runner the generation's model concerns computes the generation with
    ///   it beside the serving model (`Runner::prepare_model`) and hands the buckets whose
    ///   launches the model changes, which the generation examined already, with the instances
    ///   that profiled them; every other bucket keeps its graph.
    fn prepare(&mut self, next: &Arc<Generation>, change: Change) -> Result<()> {
        let number = next.number();
        let serving = self.serving()?;

        let (reshape, mut replacement) = match change {
            Change::Kernels => (None, None),
            Change::Shapes(reshape) => (Some(reshape), None),
            Change::Model(replacement) => (None, Some(replacement)),
            Change::Sources(sources) => return self.prepare_sources(next, &sources, serving),
        };
        let compared = match (&reshape, &replacement) {
            (Some(reshape), _) => reshape.compared.clone(),
            (None, Some(replacement)) => replacement.compared.clone(),
            (None, None) => Vec::new(),
        };
        let recapture = reshape.as_ref().is_some_and(|reshape| reshape.recapture)
            || replacement
                .as_ref()
                .is_some_and(|replacement| replacement.recapture);

        // The device prepares a generation on all of its runners or on none: a runner that
        // refuses it ends the preparation of the runners before it.
        let mut buckets = Vec::new();
        let mut instances = capture::Instances::new();
        for index in 0..self.runners.len() {
            let remodel = replacement.as_mut().map(|replacement| {
                let profiled = replacement.runners.get_mut(index).and_then(Option::take);
                (&replacement.model, profiled)
            });
            let prepared = self.prepare_runner(index, next, reshape.as_deref(), remodel);
            let (sent, shaped) = match prepared {
                Ok(prepared) => prepared,
                Err(error) => {
                    for earlier in &mut self.runners[..=index] {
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
                    return Err(error);
                }
            };
            buckets.extend(sent);
            if let Some(shaped) = shaped {
                instances.insert(index, shaped);
            }
        }

        // The batches of the functions the shapes serve reach the worker from the switch on, beside
        // those of the shapes that serve until then.
        let mut functions = self.queue.functions();
        for runner in &self.runners {
            for function in runner.reshaped_functions() {
                if !functions.contains(function) {
                    functions.push(function.clone());
                }
            }
        }
        self.queue.set_functions(functions);

        // The update's evidence starts empty.
        self.compared = compared;
        self.paired.store(0, Ordering::Relaxed);
        lock(&self.barren).clear();
        lock(&self.comparison_diffs).clear();
        self.kernels.insert(number, Arc::clone(next));
        self.publish_uncompared();

        // The buckets no serving graph serves come first, every runner's, the most replayed
        // after them in each runner's order: they switch before the generation serves whole.
        buckets.sort_by_key(|(_, held, _)| held.is_some());

        tracing::info!(
            device = ?self.device,
            generation = number,
            buckets = buckets.len(),
            instances = instances.len(),
            "a generation's buckets were passed to the capture thread"
        );
        self.hand(
            Arc::clone(next),
            Some(serving),
            buckets,
            (instances, recapture),
        )
    }

    /// Begins `next`, the serving model with other kernel sources ([`Change::Sources`]), on
    /// every runner: each graph a runner serves from that launches a module compiled from a
    /// changed source as its calls launch the new module is copied with its kernel nodes
    /// launching the new modules (`Graphs::retarget`), installed at once; a bucket whose graph
    /// launches such a module otherwise is handed to the capture thread, which captures it again
    /// beside the graphs that serve; every other bucket keeps its graph. The generation's paired
    /// forwards compare the functions whose calls launch the replaced modules.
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
        for (index, (mut held, captured, copied)) in planned.into_iter().enumerate() {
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
            copies.push(runner_retargets.len());
            retargets.extend(runner_retargets);
            buckets.extend(order.into_iter().map(|bucket| {
                let launches = held.remove(&bucket);
                ((index, bucket), launches, false)
            }));
        }

        self.compared = sources.compared.clone();
        self.paired.store(0, Ordering::Relaxed);
        lock(&self.barren).clear();
        lock(&self.comparison_diffs).clear();
        self.kernels.insert(number, Arc::clone(next));
        self.publish_uncompared();

        tracing::info!(
            device = ?self.device,
            generation = number,
            copied = ?copies,
            captured = buckets.len(),
            "a generation of other kernel sources queued background graph retargets"
        );
        self.hand_with_retargets(
            Arc::clone(next),
            Some(serving),
            buckets,
            retargets,
            (capture::Instances::new(), BTreeMap::new(), false),
        )
    }

    /// Begins `next` on runner `index` ([`Thread::prepare`]): the buckets it hands the capture
    /// thread, and when it prepared a shape under `reshape` or computes with the model of
    /// `remodel` (with what profiling the runner with it found), the forward instances the
    /// capture thread captures its buckets over.
    fn prepare_runner(
        &mut self,
        index: usize,
        next: &Arc<Generation>,
        reshape: Option<&Reshape>,
        remodel: Option<(&crate::runner::model::Model, Option<Profiled>)>,
    ) -> Result<(Vec<capture::Handed>, Option<capture::Pair>)> {
        let number = next.number();
        let runner = self
            .runners
            .get_mut(index)
            .ok_or_else(|| Error::Invariant(format!("the worker holds no runner {index}")))?;

        // A runner the generation's model concerns computes the generation with it, in its own
        // graphs: the buckets the model changes are captured again beside them over the instances
        // that profiled them, and the others keep their graphs.
        if let Some((model, Some(profiled))) = remodel {
            if !runner.prepare_model(number, model)? {
                return Err(Error::Invariant(format!(
                    "runner {index} was profiled with the generation's model and does not \
                     compute with it"
                )));
            }
            let changed: BTreeMap<Bucket, Option<crate::runner::graphs::Launches>> =
                profiled.changed.into_iter().collect();
            let order = runner
                .graphs()
                .prepare(changed.keys().cloned().collect(), Arc::clone(next))?;
            let mut changed = changed;
            let sent = order
                .into_iter()
                .map(|bucket| {
                    let held = changed.remove(&bucket).flatten();
                    ((index, bucket), held, true)
                })
                .collect();
            return Ok((sent, Some(profiled.instances)));
        }

        let region = reshape.map(|reshape| reshape.regions.get(index).copied().unwrap_or_default());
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
            // Every bucket the runner serves from a graph is examined under the generation.
            let graphs = runner.graphs();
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
            let sent = order
                .into_iter()
                .map(|bucket| {
                    let launches = held.remove(&bucket);
                    ((index, bucket), launches, false)
                })
                .collect();
            return Ok((sent, None));
        }

        // The serving graphs compare the generation's kernels with their own in paired
        // forwards; the shape's graphs take its captures, none of which they hold yet.
        runner.graphs().pair(Arc::clone(next))?;
        let (_, graphs) = runner
            .reshaped()
            .ok_or(Error::State("a runner that reshaped holds no shape"))?;
        let capture = runner.reshaped_capturer(graphs.beside()?)?;
        let rehearsal = runner.reshaped_capturer(graphs.rehearsal()?)?;
        let sent = capture
            .buckets()
            .into_iter()
            .map(|bucket| ((index, bucket), None, false))
            .collect();
        Ok((sent, Some((capture, rehearsal))))
    }

    /// Hands `buckets` of generation `kernels` to the capture thread, beside `serving`, and
    /// states the order the generation's readiness counts them in.
    fn hand(
        &mut self,
        kernels: Arc<Generation>,
        serving: Option<Arc<Generation>>,
        buckets: Vec<capture::Handed>,
        (instances, recapture): (capture::Instances, bool),
    ) -> Result<()> {
        self.hand_with_extra(
            kernels,
            serving,
            buckets,
            (instances, BTreeMap::new(), recapture),
        )
    }

    fn hand_with_extra(
        &mut self,
        kernels: Arc<Generation>,
        serving: Option<Arc<Generation>>,
        buckets: Vec<capture::Handed>,
        extra: CaptureExtras,
    ) -> Result<()> {
        self.hand_with_retargets(kernels, serving, buckets, Vec::new(), extra)
    }

    fn hand_with_retargets(
        &mut self,
        kernels: Arc<Generation>,
        serving: Option<Arc<Generation>>,
        buckets: Vec<capture::Handed>,
        retargets: Vec<(Key, crate::runner::graphs::RetargetPlan)>,
        (instances, extra_capturers, recapture): CaptureExtras,
    ) -> Result<()> {
        let number = kernels.number();
        let cancelled = Arc::new(std::sync::atomic::AtomicBool::new(false));
        self.cancelled.insert(number, Arc::clone(&cancelled));
        // A bucket handed with no launches of a serving graph has none: it comes first.
        let fresh = if retargets.is_empty() {
            buckets
                .iter()
                .take_while(|(_, held, _)| held.is_none())
                .count()
        } else {
            0
        };
        let order: Vec<Key> = retargets
            .iter()
            .map(|(key, _)| key.clone())
            .chain(buckets.iter().map(|(key, _, _)| key.clone()))
            .collect();
        self.readiness.begin(number, order, fresh);

        // The serving generation's resident set: every bucket whose serving graph is
        // instantiated. Their graphs of the generation are instantiated on the capture thread,
        // before they serve.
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

        self.capturer.submit(Work {
            kernels,
            serving,
            buckets,
            retargets,
            instances,
            extra_capturers,
            recapture,
            resident,
            cancelled,
        })
    }

    /// Installs what the capture thread made of `key` for generation `number`, and states the
    /// bucket ready. A failed capture fails the generation's readiness; a result of a
    /// generation rolled back meanwhile is dropped.
    fn captured(&mut self, number: u64, key: Key, result: Result<Option<Graph>>) -> Result<()> {
        let (index, bucket) = key.clone();
        let rolled_back = self
            .cancelled
            .get(&number)
            .is_none_or(|cancelled| cancelled.load(std::sync::atomic::Ordering::Acquire));
        if rolled_back {
            return Ok(());
        }

        let installed = result.and_then(|graph| {
            let runner = self.runners.get(index).ok_or_else(|| {
                Error::Invariant(format!("the capture thread names runner {index}"))
            })?;
            // A bucket of a shape the generation prepared is installed in the shape's graphs.
            match runner.reshaped() {
                Some((shaped, graphs)) if shaped == number => {
                    graphs.install(&bucket, number, graph)
                }
                _ => runner.graphs().install(&bucket, number, graph),
            }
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
    /// each on its runner.
    fn switch_buckets(&mut self, number: u64, keys: &[Key]) -> Result<()> {
        for (index, runner) in self.runners.iter().enumerate() {
            let buckets: Vec<Bucket> = keys
                .iter()
                .filter(|(of, _)| *of == index)
                .map(|(_, bucket)| bucket.clone())
                .collect();
            if !buckets.is_empty() {
                runner.graphs().switch_buckets(number, &buckets)?;
            }
        }
        Ok(())
    }

    /// Switches every runner to the prepared generation `number` whole. A runner's buckets whose
    /// captures are still to be installed, or that every rank has not switched ahead, are held:
    /// the kept generation serves them until they switch ([`Thread::switch_buckets`]), their
    /// captures going on. A runner that computes the generation with another model serves it from
    /// here on.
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

        // A runner that prepared a shape switches to it whole: its serving graphs end the
        // pairing, which switched nothing, and the shape's graphs serve.
        for runner in &mut self.runners {
            if runner
                .reshaped()
                .is_some_and(|(shaped, _)| shaped == number)
            {
                runner.graphs().rollback(number)?;
                runner.switch_shape(number)?;
            } else {
                runner.graphs().switch(number)?;
                runner.switch_model(number)?;
            }
        }
        Ok(())
    }

    /// Commits the trial of generation `number` on every runner, and drops the generations it
    /// replaced.
    fn commit(&mut self, number: u64) -> Result<()> {
        // A runner that switched to a shape releases the one it kept, and the capture thread
        // captures over instances of the shape that serves from here on.
        let mut committed = Ok(());
        for index in 0..self.runners.len() {
            let result = self.commit_runner(index, number);
            if committed.is_ok() {
                committed = result;
            }
        }

        if committed.is_ok() {
            self.kernels.retain(|held, _| *held >= number);
            self.cancelled.retain(|held, _| *held > number);
            self.readiness.forget(number);
        }
        self.queue.set_functions(self.served_functions());
        committed
    }

    /// The function names the runners' serving shapes serve, in the runners' order.
    fn served_functions(&self) -> Vec<String> {
        self.runners
            .iter()
            .flat_map(|runner| runner.functions().iter().cloned())
            .collect()
    }

    /// Commits generation `number` on runner `index` ([`Thread::commit`]).
    fn commit_runner(&mut self, index: usize, number: u64) -> Result<()> {
        let runner = self
            .runners
            .get_mut(index)
            .ok_or_else(|| Error::Invariant(format!("the worker holds no runner {index}")))?;
        // A runner whose graphs committed and kept a model releases it, and the capture thread
        // captures later generations over instances of the model that serves.
        let reshaped = runner.commit_shape(number)?;
        if !reshaped {
            runner.graphs().commit(number)?;
            if !runner.commit_model(number) {
                return Ok(());
            }
        }

        let graphs = runner.graphs();
        let instances = (
            runner.capturer(graphs.beside()?)?,
            runner.capturer(super::rehearsal(runner.as_ref())?)?,
        );
        // Graphs beside a shape the commit replaced lie over that shape's region: the paired
        // forwards of later generations take graphs beside the committed shape's.
        if reshaped {
            self.free_lists[index] = free_list(graphs)?;
        }
        self.capturer.renew(index, instances)?;
        // The detached paired forwards of a shape the commit replaced lie over that shape's
        // layout and region: later generations' compute over the committed shape's.
        if reshaped {
            let detached = self.runners[index].detach()?;
            if let Some(slot) = self.detached.get_mut(index) {
                *slot = detached;
            }
        }
        Ok(())
    }

    /// Rolls generation `number` back on every runner: the capture thread examines no further
    /// bucket of it, and its readiness fails.
    fn rollback(&mut self, number: u64) -> Result<()> {
        // A preparation that a runner refused left nothing of the generation here, and the
        // engine rolls a failed update back on every device alike.
        if !self.kernels.contains_key(&number) {
            return Ok(());
        }
        if let Some(cancelled) = self.cancelled.remove(&number) {
            cancelled.store(true, std::sync::atomic::Ordering::Release);
        }
        self.readiness
            .fail(number, format!("generation {number} was rolled back"));

        // A runner that switched to the generation's shape serves the kept one again; one that
        // prepared a shape gives it back, and its serving graphs end the pairing.
        let mut rolled_back = Ok(());
        for runner in &mut self.runners {
            // The model that served before the generation serves again with its graphs.
            runner.rollback_model(number);
            let result = runner
                .rollback_shape(number)
                .and_then(|served| match served {
                    true => Ok(()),
                    false => runner.graphs().rollback(number),
                });
            if rolled_back.is_ok() {
                rolled_back = result;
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
            self.publish_uncompared();
            self.readiness.forget(number);
        }
        self.queue.set_functions(self.served_functions());
        rolled_back
    }

    /// The generation the runners serve whole; a worker of no runner serves the one it started
    /// with.
    fn serving(&self) -> Result<Arc<Generation>> {
        let number = match self.runners.first() {
            Some(runner) => runner.graphs().generation(),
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

    /// States what the update in flight has no comparison for, for [`Worker::uncompared`].
    fn publish_uncompared(&self) {
        let mut uncompared = Vec::new();
        for runner in &self.runners {
            uncompared.extend(runner.graphs().uncompared());
        }

        *lock(&self.uncompared) = uncompared;
    }

    /// Waits for the device to pass everything the runners issued: the last forward of every
    /// runner's graphs and every copy a runner issued ([`Runner::wait_copies`]). What a job that
    /// needs nothing in flight on the device starts with.
    fn settle(&mut self) -> Result<()> {
        for runner in &mut self.runners {
            runner.graphs().wait()?;
            runner.wait_copies()?;
        }
        Ok(())
    }

    /// Reads the device's context for a sticky error, keeps the first one found and settles the
    /// device's fault with it, telling the fault's subscribers.
    fn check_sticky(&mut self) {
        let Some(device) = self.device else {
            return;
        };

        let sticky =
            platform::PrimaryContext::retain(device).and_then(|context| context.sticky_error());
        if let Ok(Some(sticky)) = sticky {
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
            for wake in subscribers {
                wake();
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

/// Closes the span of `Model::forward` over `batch`, a shadow batch an update pairs, which the
/// step began computing at `start`: what the candidate chose, with a reference span of the same
/// call computed by the other side — the code that serves while the update
/// prepares, the kept code while it is on trial.
fn close_pair(
    batch: &Batch,
    start: u64,
    candidate: crate::runner::graphs::Chosen,
    reference: crate::runner::graphs::Chosen,
) {
    let end = registry::clock::now();
    let function = || evoserve::probe::Function::new(MODEL_FORWARD, false);
    let mut served = registry::Closed::new(function(), start, end, batch.id.0);
    served.tokens = reference.tokens;
    served.candidates = reference.candidates;
    let mut closed = registry::Closed::new(function(), start, end, batch.id.0);
    closed.tokens = candidate.tokens;
    closed.candidates = candidate.candidates;
    closed.reference = Some(Box::new(served));
    crate::probes::close(closed);
}

/// The free list a worker starts a runner with whose graphs are `graphs`: graphs beside them for
/// the two instances a paired forward computes with at most at once (the reference and the
/// candidate of an agreement), made before the runner serves.
///
/// # Errors
///
/// When a stream or a group's side stream cannot be created.
pub(super) fn free_list(
    graphs: &crate::runner::graphs::Graphs,
) -> Result<Vec<crate::runner::graphs::Graphs>> {
    Ok(vec![graphs.beside()?, graphs.beside()?])
}
