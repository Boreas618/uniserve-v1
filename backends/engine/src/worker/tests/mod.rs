//! Workers without a device: runners over [`Graphs::meta`], which run the profile run, the
//! capture and the whole generation state machine with every device step left out, driven
//! through the worker's queue, and worker groups of such workers driven through
//! [`Route`] with the buffer pool's requests and completions.

use std::borrow::Cow;
use std::collections::BTreeSet;
use std::sync::atomic::Ordering;
use std::sync::{Arc, Barrier, Mutex};
use std::time::{Duration, Instant};

use crate::batch::{
    BatchId, BatchOutput, CallOutput, CallStatus, Columns, MediaRow, ScheduleOutput,
    Shape as BatchShape,
};
use crossbeam_channel::{Receiver, Sender};
use ops::Generation;
use proto::request::RequestId;
use storage::QueuePair;
use storage::runtime::{self, Completion, GroupId, Medium, OwnerId, Page, Request};
use tensor::{DType, Tensor};

use super::watchdog::Watchdog;
use super::{Change, Closing, Key, Replacement, Watermark, Worker};
use crate::executor::Route;
use crate::executor::peers::{Liveness, Remote, accept, register};
use crate::executor::upstream::Upstream;
use crate::runner::buckets::Bucket;
use crate::runner::graphs::Graphs;
use crate::runner::step::{PageWork, PageWorkHook};
use crate::runner::{Forward, Runner};
use crate::storage::pool::{BlockCopy, PageTable};
use crate::worker::completion::{Status, Submission, Waker};
use crate::worker::{Error, Result};
use service::lock;
use testkit::LONG;
use testkit::serving::unlaunched_kernel;

const VOCABULARY: usize = 32;
const HIDDEN: usize = 16;

/// The bytes of a runner's input tensors: one column of token ids.
const INPUTS: u64 = 256;

/// The batch a runner refuses.
const REFUSED: u64 = 13;

/// The worker group of the tests' workers, and the regions its ranks map: the KV units on the
/// device and the host pool of their copies, and each of two ranks' product buffer.
const GROUP: GroupId = GroupId(3);
const DEVICE: u8 = 0;
const HOST: u8 = 1;
const PRODUCTS: [u8; 2] = [2, 3];

/// The bytes of a unit of every region on a rank, and the copy budget of the tests' workers:
/// three units.
const UNIT: u64 = 1024;
const BUDGET: u64 = 3 * UNIT;

/// A block's place in a region of units: the region, the first unit and the units it spans.
type Run = (u8, u32, u32);

/// The page of `run`, units of [`UNIT`] bytes each.
fn page((region, first, count): Run) -> Page {
    Page {
        arena: u32::from(region),
        offset: u64::from(first) * UNIT,
        bytes: u64::from(count) * UNIT,
    }
}

/// The run of units `page` is, as the runners state it.
fn run_of(page: &Page) -> Run {
    (
        page.arena as u8,
        (page.offset / UNIT) as u32,
        (page.bytes / UNIT) as u32,
    )
}

/// The `Grow` of owner 1 and the `Place` of a block of class 0 at each of `runs`, from `at` on.
fn placed(at: u32, runs: &[Run]) -> (Request, Completion) {
    let grow = Request::Grow {
        group: GROUP,
        stamp: 1,
        items: vec![(OwnerId(1), vec![(0, at + runs.len() as u32)])],
    };
    let place = Completion::Place {
        owner: OwnerId(1),
        through: at + runs.len() as u32,
        blocks: (at..)
            .zip(runs)
            .map(|(position, run)| (0, position, vec![page(*run)]))
            .collect(),
    };
    (grow, place)
}

/// The function the `index`-th runner of a test worker serves, and one no runner serves.
const FUNCTIONS: [&str; 2] = ["decode", "prefill"];
const UNSERVED: &str = "denoise";

/// What the runners of one test did, in the order they did it.
type Log = Arc<Mutex<Vec<String>>>;

/// A runner of a model of two operators over meta weights. It states what it is asked to do in
/// the test's log, with the device block table entries of class 0 each slot its batch reads
/// holds, and returns one output per request of a batch.
struct LoggingRunner {
    name: &'static str,
    functions: Vec<String>,
    buckets: Vec<Bucket>,
    graphs: Graphs,
    table: Tensor,
    gain: Tensor,
    log: Log,
    /// The batches whose execution the test holds, with the channels it holds them by: the
    /// runner sends the batch's id once it executes it and waits for the other to close.
    held: Option<(Vec<u64>, Sender<u64>, Receiver<()>)>,
    /// The regions whose memory the runner maps: every region of the tests' ranks, unless a
    /// test states fewer.
    regions: Vec<u8>,
    /// Whether the runner issued copies that no wait has covered yet.
    /// Where a runner that serves its batches as steps in flight hands the test each batch it
    /// launched with what wakes the worker for its landing, which the test calls when the
    /// batch's device work ends; `None` for a runner that serves a batch in one turn.
    in_flight: Option<Sender<(u64, Waker)>>,
    /// The batches launched and not landed.
    launched: Vec<u64>,
    /// For a runner that states the tables' changes it is passed, the writes it still refuses
    /// before it accepts them; `None` for a runner that accepts every write and states none.
    writes: Option<usize>,
    /// Where the runner's end meets the ends of other workers' runners, as the members of an
    /// expert union meet as their workers retire; `None` for a runner that ends alone.
    meets: Option<Arc<Barrier>>,
    /// The page-work hook over a device arena that a step runner issues its moves through
    /// (`runner::step::plan::page_work`), when the test gives the runner one; `None` for a
    /// runner that maps no arena and refuses every move.
    page_work: Option<PageWorkHook>,
    /// Optional hook run when the runner drops inside `Thread::retire`, to verify teardown order.
    on_drop: Option<Box<dyn FnOnce() + Send>>,
    /// When `true`, `forward` appends a second `scaled` launch so candidate model updates produce
    /// a distinct launch table from the serving runner (mirroring a kernel-replacing package).
    extra_scale: bool,
    /// When `true`, `prepare_model`/`switch_model`/`commit_model` accept a `Change::Model` update
    /// so tests can exercise the live `Thread::prepare_runner` remodel path end-to-end.
    accept_model: bool,
    /// Optional kept-model handle returned by `take_committed_model` to test off-worker drop.
    kept_model: Option<Box<dyn std::any::Any + Send>>,
}

impl Drop for LoggingRunner {
    fn drop(&mut self) {
        if let Some(on_drop) = self.on_drop.take() {
            on_drop();
        }
        if let Some(meets) = &self.meets {
            meets.wait();
        }
    }
}

impl LoggingRunner {
    fn new(name: &'static str, function: &str, kernels: Arc<Generation>, log: &Log) -> Self {
        let weight =
            |address: u64, dims: &[usize]| ops::meta_at(address, dims, DType::BF16).unwrap();

        let runner = Self {
            name,
            functions: vec![function.to_owned()],
            buckets: vec![
                Bucket::decode(8, true),
                Bucket::decode(4, true),
                Bucket::decode(2, true),
            ],
            graphs: Graphs::meta(kernels, INPUTS),
            table: weight(0x1_0000, &[VOCABULARY, HIDDEN]),
            gain: weight(0x2_0000, &[HIDDEN]),
            log: Arc::clone(log),
            held: None,
            regions: vec![DEVICE, HOST, PRODUCTS[0], PRODUCTS[1]],
            in_flight: None,
            launched: Vec::new(),
            writes: None,
            meets: None,
            page_work: None,
            on_drop: None,
            extra_scale: false,
            accept_model: false,
            kept_model: None,
        };
        // A start profiles every runner of a rank before its worker captures the runner's
        // buckets (`process::ranks`), so the workers here are handed profiled runners too.
        runner.graphs.profile_run(&runner).unwrap();
        runner
    }

    fn state(&self, what: String) {
        lock(&self.log).push(format!("{}: {what}", self.name));
    }
}

impl Forward for LoggingRunner {
    fn buckets(&self) -> Vec<Bucket> {
        self.buckets.clone()
    }

    fn forward(&self, bucket: &Bucket) -> Result<Vec<Tensor>> {
        let ids = self.graphs.input(0, bucket.rows as usize, DType::U32)?;
        let hidden = crate::runner::graphs::tests::embedded(&ids, &self.table)?;
        let scaled = crate::runner::graphs::tests::scaled(&hidden, &self.gain)?;
        if self.extra_scale {
            Ok(vec![crate::runner::graphs::tests::scaled(
                &scaled, &self.gain,
            )?])
        } else {
            Ok(vec![scaled])
        }
    }

    fn idle_inputs(&self, bucket: &Bucket, columns: &mut [u8]) -> Result<()> {
        // A capture fills the idle inputs of its bucket once, on the capture thread.
        self.state(format!("capture {bucket}"));
        columns.fill(0);
        Ok(())
    }

    fn graphs(&self) -> &Graphs {
        &self.graphs
    }

    fn packages(&self) -> std::sync::Arc<dyn ops::Packages> {
        crate::runner::graphs::tests::packages()
    }
}

impl Runner for LoggingRunner {
    fn functions(&self) -> &[String] {
        &self.functions
    }

    /// The same runner over `graphs`, logging as this one does.
    fn capturer(&self, graphs: Graphs) -> Result<Box<dyn Forward>> {
        Ok(Box::new(Self {
            name: self.name,
            functions: self.functions.clone(),
            buckets: self.buckets.clone(),
            graphs,
            table: self.table.clone(),
            gain: self.gain.clone(),
            log: Arc::clone(&self.log),
            held: None,
            regions: self.regions.clone(),
            in_flight: None,
            launched: Vec::new(),
            writes: None,
            meets: None,
            page_work: None,
            on_drop: None,
            extra_scale: self.extra_scale,
            accept_model: self.accept_model,
            kept_model: None,
        }))
    }

    fn prepare_inputs(&mut self, batch: &ScheduleOutput, tables: &PageTable) -> Result<Bucket> {
        let _ = tables;
        let bucket = self
            .graphs
            .select(|bucket| bucket.holds(&batch.shape))
            .ok_or_else(|| Error::Invalid(format!("no bucket holds {}", batch.shape)))?;

        self.graphs
            .prepare_inputs(&*self, &bucket, |_columns| Ok(()))?;
        Ok(bucket)
    }

    /// A runner with steps in flight launches every batch with rows and returns: the test ends
    /// its device work.
    fn start(
        &mut self,
        batch: &Arc<ScheduleOutput>,
        tables: &PageTable,
        _copies: &mut Option<platform::Event<platform::Pending>>,
        resume: Waker,
    ) -> Result<bool> {
        let _ = tables;
        let Some(in_flight) = &self.in_flight else {
            return Ok(false);
        };

        self.state(format!("launch {}", batch.id.0));
        self.launched.push(batch.id.0);
        in_flight.send((batch.id.0, resume)).unwrap();
        Ok(true)
    }

    fn execute(
        &mut self,
        batch: &ScheduleOutput,
        tables: &PageTable,
    ) -> Result<platform::Event<platform::Completed, BatchOutput>> {
        // The landing of a batch `start` launched, once its device work ended.
        if let Some(at) = self.launched.iter().position(|id| *id == batch.id.0) {
            self.launched.remove(at);
            self.state(format!("land {}", batch.id.0));
            if batch.id.0 == REFUSED {
                return Err(Error::Invalid("the runner refuses this batch".into()));
            }
            return issued_nothing(BatchOutput {
                calls: batch
                    .requests
                    .iter()
                    .map(|_| completed(batch.id.0))
                    .collect(),
                ..BatchOutput::default()
            });
        }

        if let Some((held, entered, released)) = &self.held
            && held.contains(&batch.id.0)
        {
            entered.send(batch.id.0).unwrap();
            let _ = released.recv();
        }
        if batch.id.0 == REFUSED {
            return Err(Error::Invalid("the runner refuses this batch".into()));
        }

        let read: String = batch
            .columns
            .slots
            .iter()
            .map(|&slot| {
                let entries: Vec<(u32, Run)> = tables
                    .entries(slot as u32, 0)
                    .map(|(position, pages)| (position, run_of(&pages[0])))
                    .collect();
                format!(" reading slot {slot} at {entries:?}")
            })
            .collect();
        self.state(format!(
            "execute {} at generation {}{read}",
            batch.id.0,
            self.graphs.generation()
        ));

        issued_nothing(BatchOutput {
            calls: batch
                .requests
                .iter()
                .map(|_| completed(batch.id.0))
                .collect(),
            ..BatchOutput::default()
        })
    }

    fn weights_changed(&mut self) -> Result<()> {
        self.state("weights changed".to_owned());
        Ok(())
    }

    /// States each position a write is passed, refusing the writes the test asked it to.
    fn write_tables(&mut self, tables: &PageTable) -> Result<platform::Event<platform::Pending>> {
        let Some(refusing) = self.writes.as_mut() else {
            return Ok(platform::Event::empty());
        };
        let positions: Vec<(u32, u32, Option<Run>)> = tables
            .pending()
            .map(|entry| {
                let run = entry.pages.first().map(run_of);
                (entry.slot, entry.position, run)
            })
            .collect();

        if *refusing > 0 {
            *refusing -= 1;
            self.state(format!("refuse writing {positions:?}"));
            return Err(Error::Invalid("the runner refuses the write".into()));
        }
        self.state(format!("write {positions:?}"));
        Ok(platform::Event::empty())
    }

    fn maps(&mut self, region: u8) -> bool {
        self.regions.contains(&region)
    }

    /// Issues the moves through the page-work hook a step runner issues them through, when the
    /// test gave the runner one; refuses them otherwise, as a runner that maps no arena does.
    fn move_pages(
        &mut self,
        moves: &[(Page, Page)],
    ) -> Result<Option<platform::Event<platform::Pending>>> {
        match self.page_work.as_mut() {
            Some(hook) => {
                let mut completion = None;
                hook(PageWork::Moves(moves, &mut completion))?;
                Ok(completion)
            }
            None => Err(Error::Unsupported(
                "this runner holds no arena to move pages in".into(),
            )),
        }
    }

    fn copy(&mut self, copies: &[BlockCopy]) -> platform::Event<platform::Pending, Result<()>> {
        let copies: Vec<(u64, Vec<(Run, Run)>)> = copies
            .iter()
            .map(|copy| {
                let runs = copy
                    .pages
                    .iter()
                    .map(|(from, to)| (run_of(from), run_of(to)));
                (copy.request.0, runs.collect())
            })
            .collect();
        self.state(format!("copy {copies:?}"));
        // The runner holds no device: its copies are issued on no stream.
        platform::Event::pending(Ok(()), Vec::new(), Vec::new())
    }

    fn settle_slot(&mut self, slot: Option<u32>) -> Result<platform::Event<platform::Pending>> {
        self.state(format!("settle {slot:?}"));
        Ok(platform::Event::empty())
    }

    fn prepare_model(
        &mut self,
        _number: u64,
        _model: &crate::runner::model::Model,
    ) -> Result<bool> {
        Ok(self.accept_model)
    }

    fn switch_model(&mut self, _number: u64) -> Result<bool> {
        Ok(self.accept_model)
    }

    fn commit_model(&mut self, _number: u64) -> bool {
        self.accept_model
    }

    fn take_committed_model(
        &mut self,
        _number: u64,
    ) -> (bool, Option<Box<dyn std::any::Any + Send>>) {
        (self.accept_model, self.kept_model.take())
    }
}

/// The output of a batch whose runner holds no device and issues nothing: its work ends as it is
/// made.
fn issued_nothing(
    output: BatchOutput,
) -> Result<platform::Event<platform::Completed, BatchOutput>> {
    Ok(platform::Event::pending(output, Vec::new(), Vec::new()).wait()?)
}

/// A call's output that sampled `token`.
fn completed(token: u64) -> CallOutput {
    CallOutput {
        status: CallStatus::Ok,
        error_code: None,
        error_message: None,
        tokens: vec![token as u32],
        committed: 1,
        token_logprobs: Vec::new(),
        prompt_logprobs: Vec::new(),
        media_output: None,
    }
}

/// The launch entries a profile run of the test runner states.
fn profiled_keys() -> std::collections::BTreeSet<(std::borrow::Cow<'static, str>, String)> {
    let profiled = LoggingRunner::new(
        "profiled",
        "decode",
        Arc::new(crate::modules::kernels::generation(0)),
        &Log::default(),
    );
    profiled.graphs.keys()
}

/// Generation 1, holding a kernel for every module a profile run of the test runner names.
fn serving() -> Arc<Generation> {
    let kernel = unlaunched_kernel();
    let modules = crate::runner::graphs::tests::modules(&profiled_keys(), None, &kernel);

    Arc::new(crate::modules::kernels::generation(1).with_modules(modules))
}

/// The generation `number` after `serving` in which every module a call of `operator` reaches
/// is another one.
fn replacing(serving: &Generation, number: u64, operator: &str) -> Arc<Generation> {
    let kernel = unlaunched_kernel();
    let modules = crate::runner::graphs::tests::modules(&profiled_keys(), Some(operator), &kernel);

    Arc::new(serving.next(number).with_modules(modules))
}

/// The worker with no device of rank `rank` of `sequences`' group over `runners`, mapping
/// `regions`, with the tests' copy budget.
fn spawn(
    runners: Vec<Box<dyn Runner>>,
    kernels: &Arc<Generation>,
    watermark: &Arc<Watermark>,
    rank: usize,
    regions: &[u8],
) -> Worker {
    let mapped: Vec<(u8, u64)> = regions.iter().map(|&region| (region, UNIT)).collect();
    let tables = PageTable::new(watermark.group(), &mapped, &[0; 4]);
    Worker::spawn(
        None,
        runners,
        Arc::clone(kernels),
        tables,
        Arc::clone(watermark),
        rank,
    )
    .unwrap()
}

/// A worker with no device, the one rank of group `GROUP`, over one runner per name, the
/// `index`-th serving `FUNCTIONS[index]`, with the generation they serve.
fn worker(names: &[&'static str], log: &Log) -> (Worker, Arc<Generation>) {
    let kernels = serving();
    let runners = names
        .iter()
        .zip(FUNCTIONS)
        .map(|(name, function)| {
            Box::new(LoggingRunner::new(
                name,
                function,
                Arc::clone(&kernels),
                log,
            )) as Box<dyn Runner>
        })
        .collect();

    let watermark = Watermark::new(GROUP, 1, Vec::new());
    let worker = spawn(runners, &kernels, &watermark, 0, &[DEVICE, HOST]);
    (worker, kernels)
}

/// A decode batch `id` of group `GROUP` and `function`, of `rows` rows and one request.
fn batch(id: u64, function: &'static str, rows: u32) -> ScheduleOutput {
    ScheduleOutput {
        id: BatchId(id),
        group: GROUP,
        function: Cow::Borrowed(function),
        kernels: 1,
        schedule: 1,
        revision: 0,
        copy_budget: BUDGET,
        shape: BatchShape::decode(rows, true),
        requests: vec![RequestId(id)],
        columns: Columns::default(),
        media: Vec::new(),
        new_slots: Vec::new(),
    }
}

/// As [`batch`], of function `"decode"`, with a row reading `slot`.
fn reading(id: u64, slot: i32) -> ScheduleOutput {
    let mut batch = batch(id, "decode", 1);
    batch.columns.slots = vec![slot];
    batch
}

/// Holds `worker` inside a control operation until the returned sender is dropped, and
/// returns once the operation is in flight, with its submission.
fn hold(worker: &Worker) -> (Sender<()>, Submission) {
    let (entered, in_flight) = crossbeam_channel::bounded(1);
    let (release, released) = crossbeam_channel::bounded::<()>(1);

    let submission = worker
        .control(
            "holding the worker for a test",
            Box::new(move |_| {
                entered.send(()).unwrap();
                let _ = released.recv();
                Ok(())
            }),
        )
        .unwrap();
    in_flight
        .recv_timeout(LONG)
        .expect("the worker takes the operation");
    (release, submission)
}

/// What `submission`, which succeeds, returned.
fn returned_by(submission: &Submission) -> (BatchOutput, Vec<Request>) {
    match submission.wait_timeout(LONG) {
        Some(Status::Success(returned)) => returned,
        Some(Status::Failed(error)) => panic!("the job failed: {error}"),
        Some(Status::Cancelled) => panic!("the job was cancelled"),
        None => panic!("the job did not complete"),
    }
}

/// The output of `submission`, which succeeds.
fn output_of(submission: &Submission) -> BatchOutput {
    returned_by(submission).0
}

/// The error of `submission`, which fails.
fn failure_of(submission: &Submission) -> String {
    match submission.wait_timeout(LONG) {
        Some(Status::Failed(error)) => error.to_string(),
        other => panic!("the job did not fail: {other:?}"),
    }
}

/// The generation each runner of `worker` serves, read between two jobs.
fn generations(worker: &Worker) -> Vec<u64> {
    worker
        .call("reading the generations the runners serve", |runners| {
            Ok(runners
                .iter()
                .map(|runner| runner.graphs().generation())
                .collect())
        })
        .unwrap()
}

fn entries(log: &Log) -> Vec<String> {
    lock(log).clone()
}

#[test]
fn jobs_run_in_submission_order_and_a_control_operation_runs_between_two_batches() {
    let log = Log::default();
    let (worker, _) = worker(&["a"], &log);

    let (release, held) = hold(&worker);
    let before = Instant::now();
    let first = worker.submit(1, batch(1, "decode", 2)).unwrap();
    let submitted = Instant::now();
    let control = worker
        .control(
            "recomputing what the runners derive from their weights",
            Box::new(|runners| {
                runners
                    .iter_mut()
                    .try_for_each(|runner| runner.weights_changed())
            }),
        )
        .unwrap();
    let second = worker.submit(2, batch(2, "decode", 2)).unwrap();

    // Nothing behind the job in flight has run.
    assert!(first.status().is_none());
    assert!(entries(&log).is_empty());

    let released = Instant::now();
    drop(release);
    output_of(&held);
    let output = output_of(&first);
    let completed = Instant::now();
    output_of(&control);
    output_of(&second);

    assert_eq!(
        entries(&log),
        [
            "a: execute 1 at generation 1",
            "a: weights changed",
            "a: execute 2 at generation 1",
        ]
    );

    // The batch's output is the runner's, with the time the batch waited in the queue: at
    // least the time it was held behind the operation, and no more than the time from before
    // its submission to its completion.
    assert_eq!(output.calls.len(), 1);
    assert_eq!(output.calls[0].tokens, [1]);
    let queued = u128::from(output.timing.queued_us);
    assert!(queued >= (released - submitted).as_micros(), "{queued}");
    assert!(queued <= (completed - before).as_micros(), "{queued}");

    assert_eq!(worker.counters().0, 2);
    worker.close().unwrap();
}

/// A worker of one rank over one runner `a` whose steps are in flight across two turns, the
/// group's sequences, and the runner's launches with what lands each.
fn in_flight(log: &Log) -> (Worker, Arc<Watermark>, Receiver<(u64, Waker)>) {
    let kernels = serving();
    let (launches, launched) = crossbeam_channel::unbounded();
    let mut runner = LoggingRunner::new("a", "decode", Arc::clone(&kernels), log);
    runner.in_flight = Some(launches);

    let watermark = Watermark::new(GROUP, 1, Vec::new());
    let worker = spawn(
        vec![Box::new(runner)],
        &kernels,
        &watermark,
        0,
        &[DEVICE, HOST],
    );
    (worker, watermark, launched)
}

#[test]
fn a_batch_submitted_while_the_one_before_is_in_flight_runs_and_both_end_in_order() {
    let log = Log::default();
    let (worker, sequences, launched) = in_flight(&log);

    let first = worker.submit(1, batch(1, "decode", 2)).unwrap();
    let second = worker.submit(2, batch(2, "decode", 2)).unwrap();

    // The second batch is launched while the first is in flight, and neither has ended.
    let (one, land_first) = launched.recv_timeout(LONG).unwrap();
    let (two, land_second) = launched.recv_timeout(LONG).unwrap();
    assert_eq!((one, two), (1, 2));
    assert!(first.status().is_none());
    assert!(second.status().is_none());
    assert_eq!(sequences.completed(), 0);

    // The first step's end completes its batch with its output, and the group's `completed`
    // reaches it and not the batch still in flight.
    land_first();
    assert_eq!(output_of(&first).calls[0].tokens, [1]);
    assert_eq!(sequences.completed(), 1);
    assert!(second.status().is_none());

    land_second();
    assert_eq!(output_of(&second).calls[0].tokens, [2]);
    assert_eq!(sequences.completed(), 2);

    assert_eq!(
        entries(&log),
        ["a: launch 1", "a: launch 2", "a: land 1", "a: land 2"]
    );
    worker.close().unwrap();
}

#[test]
fn a_step_that_fails_as_it_lands_fails_its_batch_and_the_one_behind_it_ends() {
    let log = Log::default();
    let (worker, sequences, launched) = in_flight(&log);

    let refused = worker.submit(1, batch(REFUSED, "decode", 2)).unwrap();
    let behind = worker.submit(2, batch(REFUSED + 1, "decode", 2)).unwrap();
    let (_, land_refused) = launched.recv_timeout(LONG).unwrap();
    let (_, land_behind) = launched.recv_timeout(LONG).unwrap();

    // The failed batch ends: the device has passed it, so `completed` reaches it.
    land_refused();
    assert!(failure_of(&refused).contains("refuses"));
    assert_eq!(sequences.completed(), 1);

    land_behind();
    assert_eq!(output_of(&behind).calls[0].tokens, [REFUSED as u32 + 1]);
    assert_eq!(sequences.completed(), 2);
    worker.close().unwrap();
}

/// A step whose device work never completes stays in flight once the worker went on from it, to
/// other jobs or to none: the watchdog reports it with its batch when it reaches the stall bound,
/// as it reports a job the worker stopped inside.
#[test]
fn a_step_whose_completion_never_arrives_is_reported_past_the_stall_bound() {
    let log = Log::default();
    let (worker, sequences, launched) = in_flight(&log);
    assert_eq!(worker.in_flight(), None);

    let stuck = worker.submit(1, batch(7, "decode", 2)).unwrap();
    let (id, land) = launched.recv_timeout(LONG).unwrap();
    assert_eq!(id, 7);

    // The worker takes a later job while the step is on the device: the step was taken first, so
    // it is the job in flight longest.
    let (release, held) = hold(&worker);
    let Some((since, batch)) = worker.in_flight() else {
        panic!("the launched step is in flight");
    };
    assert_eq!(batch, Some(BatchId(7)));

    // With the later job ended, the worker performs nothing, and the step is still in flight.
    drop(release);
    output_of(&held);
    assert_eq!(worker.in_flight(), Some((since, Some(BatchId(7)))));
    let performing = worker.performing().unwrap_or_default();
    assert!(
        performing.contains("batch 7") && performing.contains("waiting for the work it started"),
        "{performing}"
    );
    assert!(stuck.status().is_none());
    assert_eq!(sequences.completed(), 0);

    // The control thread looks when the step reaches the stall bound and reports it then, once.
    let timeout = Duration::from_secs(30);
    let mut watchdog = Watchdog::new(timeout).unwrap();
    let jobs = [worker.in_flight()];
    assert_eq!(watchdog.deadline(&jobs), Some(since + timeout));
    assert!(watchdog.stalls(since + timeout / 2, &jobs).is_empty());

    let stalls = watchdog.stalls(since + timeout, &jobs);
    assert_eq!(stalls.len(), 1);
    assert_eq!((stalls[0].0, stalls[0].1.batch_id), (0, Some(7)));
    assert!(watchdog.stalls(since + timeout, &jobs).is_empty());

    // A step that lands ends its batch, and nothing is in flight.
    land();
    assert_eq!(output_of(&stuck).calls[0].tokens, [7]);
    assert_eq!(worker.in_flight(), None);
    assert_eq!(watchdog.deadline(&[worker.in_flight()]), None);
    worker.close().unwrap();
}

#[test]
fn a_waiter_on_a_submission_is_woken_by_its_completion() {
    let log = Log::default();
    let (worker, _) = worker(&["a"], &log);

    let (release, held) = hold(&worker);
    let submission = worker.submit(1, batch(1, "decode", 2)).unwrap();

    let (woken, woke) = crossbeam_channel::bounded(1);
    let waiter = std::thread::spawn(move || {
        woken.send(submission.wait()).unwrap();
    });

    // The job in flight has not ended, so the batch behind it has not run and its waiter
    // sleeps.
    assert!(held.status().is_none());
    assert!(woke.try_recv().is_err());
    assert!(entries(&log).is_empty());

    drop(release);
    let status = woke
        .recv_timeout(LONG)
        .expect("the completion wakes the waiter");
    assert!(matches!(status, Status::Success(_)));
    waiter.join().unwrap();
}

#[test]
fn a_batch_goes_to_the_runner_of_its_phase_and_one_no_runner_serves_is_refused() {
    let log = Log::default();
    let (worker, _) = worker(&["a", "b"], &log);
    assert_eq!(worker.functions(), FUNCTIONS);

    output_of(&worker.submit(1, batch(1, "prefill", 2)).unwrap());
    output_of(&worker.submit(2, batch(2, "decode", 2)).unwrap());
    assert_eq!(
        entries(&log),
        [
            "b: execute 1 at generation 1",
            "a: execute 2 at generation 1",
        ]
    );

    // The refusal is made where the batch is submitted and names both sides.
    let refused = worker.submit(3, batch(3, UNSERVED, 2)).unwrap_err();
    assert!(matches!(refused, Error::Invalid(_)), "{refused}");
    let refused = refused.to_string();
    assert!(
        refused.contains("denoise") && refused.contains("[\"decode\", \"prefill\"]"),
        "{refused}"
    );

    // An expert join takes no number and is refused for a function nothing here serves, and a
    // batch of any other shape is never taken as one.
    let mut join = batch(4, UNSERVED, 1);
    join.shape = BatchShape::expert_join();
    assert!(worker.join(join).is_err());
    assert!(worker.join(batch(5, "decode", 1)).is_err());
}

/// The log's entries of captures, which the capture thread makes beside the worker's batches.
fn captures(log: &Log) -> Vec<String> {
    entries(log)
        .into_iter()
        .filter(|entry| entry.contains("capture"))
        .collect()
}

/// The log's entries of batches, which the worker thread executes.
fn executions(log: &Log) -> Vec<String> {
    entries(log)
        .into_iter()
        .filter(|entry| entry.contains("execute"))
        .collect()
}

#[test]
fn warm_up_captures_every_bucket_largest_first_on_the_capture_thread() {
    let log = Log::default();
    let (worker, _) = worker(&["a", "b"], &log);

    // The warm-up hands the buckets to the capture thread; a batch submitted meanwhile is the
    // worker's alone.
    let warm_up = worker
        .warm_up(crate::runner::buckets::WarmupProfile::Cold)
        .unwrap();
    output_of(&warm_up);
    assert_eq!(
        captures(&log),
        [
            "a: capture decode_greedy/8 rows/8 tokens",
            "a: capture decode_greedy/4 rows/4 tokens",
            "a: capture decode_greedy/2 rows/2 tokens",
            "b: capture decode_greedy/8 rows/8 tokens",
            "b: capture decode_greedy/4 rows/4 tokens",
            "b: capture decode_greedy/2 rows/2 tokens",
        ]
    );

    // Every bucket of every runner has its graph, and a second warm-up captures nothing.
    let captured = worker
        .call("reading the captured buckets", |runners| {
            Ok(runners
                .iter()
                .map(|runner| runner.graphs().buckets().len())
                .collect::<Vec<_>>())
        })
        .unwrap();
    assert_eq!(captured, [3, 3]);

    output_of(
        &worker
            .warm_up(crate::runner::buckets::WarmupProfile::Cold)
            .unwrap(),
    );
    assert_eq!(captures(&log).len(), 6);

    output_of(&worker.submit(1, batch(1, "decode", 2)).unwrap());
    assert_eq!(executions(&log), ["a: execute 1 at generation 1"]);
}

#[test]
fn a_generation_is_prepared_switched_to_and_committed_on_every_runner_between_batches() {
    let log = Log::default();
    let (worker, kernels) = worker(&["a", "b"], &log);
    output_of(
        &worker
            .warm_up(crate::runner::buckets::WarmupProfile::Cold)
            .unwrap(),
    );
    lock(&log).clear();

    // The preparation captures every bucket beside the serving graphs, which serve meanwhile.
    let next = replacing(&kernels, 2, "elementwise_binary");
    output_of(&worker.prepare(next, Change::Kernels).unwrap());
    output_of(&worker.ready(2, None));
    assert_eq!(captures(&log).len(), 6);
    assert_eq!(generations(&worker), [1, 1]);
    lock(&log).clear();

    // The switch takes effect between the batch submitted before it and the one after it.
    let (release, held) = hold(&worker);
    let before = worker.submit(1, batch(1, "decode", 2)).unwrap();
    let switch = worker.switch(2).unwrap();
    let after = worker.submit(2, batch(2, "prefill", 2)).unwrap();
    drop(release);
    for submission in [&held, &before, &switch, &after] {
        output_of(submission);
    }

    assert_eq!(
        entries(&log),
        [
            "a: execute 1 at generation 1",
            "b: execute 2 at generation 2",
        ]
    );
    assert_eq!(generations(&worker), [2, 2]);

    // The committed generation serves, and nothing of it is left to roll back.
    output_of(&worker.commit(2).unwrap());
    assert_eq!(generations(&worker), [2, 2]);
    let refused = failure_of(&worker.rollback(2).unwrap());
    assert!(refused.contains("rolling back generation 2"), "{refused}");
    assert_eq!(generations(&worker), [2, 2]);
}

/// A generation's buckets become ready in the order the capture thread takes them, each once
/// the worker installed its capture, and a bucket switches ahead of the others only once it is
/// ready.
#[test]
fn buckets_become_ready_in_order_and_switch_ahead_of_the_others() {
    let log = Log::default();
    let (worker, kernels) = worker(&["a"], &log);
    output_of(
        &worker
            .warm_up(crate::runner::buckets::WarmupProfile::Cold)
            .unwrap(),
    );

    // The switch of a bucket submitted with the preparation, before any capture could be
    // installed, is refused.
    let (release, held) = hold(&worker);
    let prepare = worker
        .prepare(
            replacing(&kernels, 2, "elementwise_binary"),
            Change::Kernels,
        )
        .unwrap();
    let early = worker
        .switch_buckets(2, vec![(0, Bucket::decode(2, true))])
        .unwrap();
    drop(release);
    output_of(&held);
    output_of(&prepare);
    let refused = failure_of(&early);
    assert!(
        refused.contains("before its capture was installed"),
        "{refused}"
    );

    // Graphs with no device replay nothing, so every bucket was replayed as often: the order is
    // the runner's capture order, largest first, and every bucket has a graph that serves it.
    let (order, fresh) = worker.order(2).unwrap();
    assert_eq!(
        order,
        [
            (0, Bucket::decode(8, true)),
            (0, Bucket::decode(4, true)),
            (0, Bucket::decode(2, true)),
        ]
    );
    assert_eq!(fresh, 0);

    // Once ready, a bucket switches ahead of the others; a key of a bucket the worker holds no
    // graph of is ready at once.
    output_of(&worker.ready(2, Some(order[..1].to_vec())));
    output_of(&worker.ready(2, Some(vec![(5, Bucket::decode(2, true))])));
    output_of(&worker.switch_buckets(2, order[..1].to_vec()).unwrap());
    assert_eq!(generations(&worker), [1]);

    output_of(&worker.ready(2, None));
    output_of(&worker.switch(2).unwrap());
    assert_eq!(generations(&worker), [2]);
}

#[test]
fn a_generation_is_rolled_back_prepared_or_on_trial() {
    let log = Log::default();
    let (worker, kernels) = worker(&["a", "b"], &log);
    output_of(
        &worker
            .warm_up(crate::runner::buckets::WarmupProfile::Cold)
            .unwrap(),
    );

    // Prepared and never switched to: its graphs go, a wait for it fails, and the next update
    // starts from the serving generation.
    output_of(
        &worker
            .prepare(
                replacing(&kernels, 2, "elementwise_binary"),
                Change::Kernels,
            )
            .unwrap(),
    );
    output_of(&worker.rollback(2).unwrap());
    assert_eq!(generations(&worker), [1, 1]);
    let refused = failure_of(&worker.switch(2).unwrap());
    assert!(refused.contains("was not prepared"), "{refused}");
    assert_eq!(generations(&worker), [1, 1]);

    // On trial: the generation it replaced serves again.
    output_of(
        &worker
            .prepare(
                replacing(&kernels, 3, "elementwise_binary"),
                Change::Kernels,
            )
            .unwrap(),
    );
    output_of(&worker.ready(3, None));
    output_of(&worker.switch(3).unwrap());
    assert_eq!(generations(&worker), [3, 3]);
    output_of(&worker.rollback(3).unwrap());
    assert_eq!(generations(&worker), [1, 1]);

    // A generation the worker holds nothing of is rolled back by doing nothing.
    output_of(&worker.rollback(9).unwrap());
    assert_eq!(generations(&worker), [1, 1]);
}

/// A switch taken before the capture thread gave back any bucket serves the generation on every
/// runner, the buckets still captured held on the kept one; their captures are installed during
/// the trial, which then commits, or rolls every runner back.
#[test]
fn a_switch_before_every_capture_was_installed_holds_the_buckets_still_captured() {
    let log = Log::default();
    let (worker, kernels) = worker(&["a", "b"], &log);
    output_of(
        &worker
            .warm_up(crate::runner::buckets::WarmupProfile::Cold)
            .unwrap(),
    );

    // The preparation begins, and the switch is taken before the capture thread gave back any
    // bucket.
    let (release, held) = hold(&worker);
    let prepare = worker
        .prepare(
            replacing(&kernels, 2, "elementwise_binary"),
            Change::Kernels,
        )
        .unwrap();
    let switch = worker.switch(2).unwrap();
    drop(release);
    output_of(&held);
    output_of(&prepare);
    output_of(&switch);
    assert_eq!(generations(&worker), [2, 2]);

    // Every capture is installed on trial, and the rollback serves the kept generation again.
    output_of(&worker.ready(2, None));
    output_of(&worker.rollback(2).unwrap());
    assert_eq!(generations(&worker), [1, 1]);

    // A generation that lacks a kernel the runners launch fails its capture: it is never
    // ready, and is not being prepared once rolled back.
    output_of(
        &worker
            .prepare(
                Arc::new(crate::modules::kernels::generation(4)),
                Change::Kernels,
            )
            .unwrap(),
    );
    let refused = failure_of(&worker.ready(4, None));
    assert!(refused.contains("holds no kernel"), "{refused}");
    output_of(&worker.rollback(4).unwrap());
    output_of(
        &worker
            .prepare(
                replacing(&kernels, 5, "elementwise_binary"),
                Change::Kernels,
            )
            .unwrap(),
    );
    output_of(&worker.ready(5, None));
}

/// A generation that keeps every graph (a policy's, which replaces no kernel) captures nothing:
/// the capture thread examines each bucket beside the batches the worker serves.
#[test]
fn a_preparation_that_keeps_every_graph_captures_nothing() {
    let log = Log::default();
    let (worker, kernels) = worker(&["a", "b"], &log);
    output_of(
        &worker
            .warm_up(crate::runner::buckets::WarmupProfile::Cold)
            .unwrap(),
    );
    lock(&log).clear();

    output_of(
        &worker
            .prepare(Arc::new(kernels.next(2)), Change::Kernels)
            .unwrap(),
    );
    output_of(&worker.submit(1, batch(1, "decode", 2)).unwrap());
    output_of(&worker.ready(2, None));
    assert!(captures(&log).is_empty());

    output_of(&worker.switch(2).unwrap());
    assert_eq!(generations(&worker), [2, 2]);
    assert_eq!(entries(&log), ["a: execute 1 at generation 1"]);
}

#[test]
fn a_failed_job_states_the_work_in_flight_and_the_jobs_behind_it_run() {
    let log = Log::default();
    let (worker, _) = worker(&["a"], &log);

    let (release, held) = hold(&worker);
    let refused = worker.submit(1, batch(REFUSED, "decode", 2)).unwrap();
    let broken = worker
        .control(
            "giving the cache's segments back",
            Box::new(|_| Err(Error::Resource("the storage refused"))),
        )
        .unwrap();
    let served = worker.submit(2, batch(2, "decode", 2)).unwrap();
    drop(release);
    output_of(&held);

    // The error carries the job it was taken in.
    let error = failure_of(&refused);
    assert!(error.contains("the runner refuses this batch"), "{error}");
    assert!(
        error.contains(
            "in flight: executing batch 13 of function \"decode\" (decode_greedy/2 rows/2 tokens)"
        ),
        "{error}"
    );

    let error = failure_of(&broken);
    assert!(
        error.contains("the storage refused (in flight: giving the cache's segments back)"),
        "{error}"
    );

    output_of(&served);
    assert_eq!(worker.counters().0, 1);
}

#[test]
fn the_watchdog_reads_the_job_in_flight_longest_with_its_batch() {
    let log = Log::default();
    let kernels = serving();

    // The first worker's runner is held inside batch 5; the second worker is held inside a
    // control operation it took later.
    let (entered, in_flight) = crossbeam_channel::bounded(1);
    let (release_batch, released) = crossbeam_channel::bounded::<()>(1);
    let mut runner = LoggingRunner::new("a", "decode", Arc::clone(&kernels), &log);
    runner.held = Some((vec![5], entered, released));
    let watermark = Watermark::new(GROUP, 1, Vec::new());
    let first = spawn(
        vec![Box::new(runner)],
        &kernels,
        &watermark,
        0,
        &[DEVICE, HOST],
    );
    let (second, _) = worker(&["b"], &log);

    assert_eq!(first.in_flight(), None);
    let stuck = first.submit(1, batch(5, "decode", 2)).unwrap();
    assert_eq!(in_flight.recv_timeout(LONG), Ok(5));
    let (release, held) = hold(&second);

    let jobs = [first.in_flight(), second.in_flight()];
    let (Some((since, batch)), Some((later, None))) = (jobs[0], jobs[1]) else {
        panic!("both workers are inside a job: {jobs:?}");
    };
    assert_eq!(batch, Some(BatchId(5)));
    assert!(since <= later);
    assert_eq!(
        first.performing().as_deref(),
        Some("executing batch 5 of function \"decode\" (decode_greedy/2 rows/2 tokens)")
    );
    assert_eq!(
        second.performing().as_deref(),
        Some("holding the worker for a test")
    );

    // The control thread looks again when the job in flight longest reaches the stall bound, and
    // reports each job once it reached it, with its rank and batch.
    let timeout = Duration::from_secs(30);
    let mut watchdog = Watchdog::new(timeout).unwrap();
    assert_eq!(watchdog.deadline(&jobs), Some(since + timeout));
    assert!(watchdog.stalls(later, &jobs).is_empty());

    let stalls = watchdog.stalls(later + timeout, &jobs);
    assert_eq!(stalls.len(), 2);
    assert_eq!((stalls[0].0, stalls[0].1.batch_id), (0, Some(5)));
    assert_eq!((stalls[1].0, stalls[1].1.batch_id), (1, None));

    // Once a job ended nothing is in flight.
    drop(release_batch);
    drop(release);
    output_of(&stuck);
    output_of(&held);
    assert_eq!(first.in_flight(), None);
    assert_eq!(first.performing(), None);
    assert_eq!(
        watchdog.deadline(&[first.in_flight(), second.in_flight()]),
        None
    );
}

/// A batch whose work runs on another thread (a step its runner's lander lands) takes its place
/// again by its submission once that work ended: its settling turn comes before every job
/// submitted after it, and after those submitted before it.
#[test]
fn a_resumed_batch_settles_before_the_jobs_submitted_after_it() {
    let queue = super::queue::Queue::new(vec!["decode".to_owned()]);
    let execute = |id: u64| super::Job::Execute {
        batch: Arc::new(batch(id, "decode", 2)),
        sequence: Some(id),
        guard: None,
    };
    let taken = |queue: &super::queue::Queue| match queue.next().map(|entry| entry.job) {
        Some(super::Job::Execute { batch, .. }) => batch.id.0,
        _ => panic!("the queue held no batch"),
    };

    let _first = queue.submit(execute(1)).unwrap();
    let _before = queue.submit(execute(2)).unwrap();
    let entry = queue.next().unwrap();
    queue.park(super::queue::ParkKey::Batch(1), entry);
    // ScheduleOutput 2 was submitted after batch 1 and is taken while batch 1's work runs.
    assert_eq!(taken(&queue), 2);

    let _after = queue.submit(execute(3)).unwrap();
    queue.resume(super::queue::ParkKey::Batch(1));
    assert_eq!(taken(&queue), 1, "the settling turn waits for no later job");
    assert_eq!(taken(&queue), 3);
}

#[test]
fn a_closed_queue_cancels_its_queued_jobs_and_takes_no_other() {
    let log = Log::default();
    let (worker, _) = worker(&["a"], &log);

    let (release, held) = hold(&worker);
    let queued = worker.submit(1, batch(1, "decode", 2)).unwrap();
    worker.close_queue();

    // The queued job's waiter is woken with the cancellation; the job in flight ends.
    assert!(matches!(queued.wait_timeout(LONG), Some(Status::Cancelled)));
    assert!(matches!(
        worker.submit(2, batch(2, "decode", 2)),
        Err(Error::State(_))
    ));

    drop(release);
    output_of(&held);
    assert!(entries(&log).is_empty());
    worker.close().unwrap();
}

#[test]
fn retarget_map_accepts_consistent_module_swap_and_rejects_partial_or_fingerprint_mismatch() {
    let old_key = builder::Key::parse(&"1".repeat(64)).unwrap();
    let new_key = builder::Key::parse(&"2".repeat(64)).unwrap();
    let other_key = builder::Key::parse(&"3".repeat(64)).unwrap();
    let entry = |key: &builder::Key| format!("builtin/rms id {key}");

    let kept = super::Launches {
        table: vec![
            (
                std::borrow::Cow::Borrowed("rms_norm"),
                entry(&old_key),
                String::new(),
            ),
            (
                std::borrow::Cow::Borrowed("gemm"),
                entry(&other_key),
                String::new(),
            ),
            (
                std::borrow::Cow::Borrowed("rms_norm"),
                entry(&old_key),
                String::new(),
            ),
        ],
        prints: vec![11, 22, 33],
        copies: Vec::new(),
    };
    let swapped = super::Launches {
        table: vec![
            (
                std::borrow::Cow::Borrowed("rms_norm"),
                entry(&new_key),
                String::new(),
            ),
            (
                std::borrow::Cow::Borrowed("gemm"),
                entry(&other_key),
                String::new(),
            ),
            (
                std::borrow::Cow::Borrowed("rms_norm"),
                entry(&new_key),
                String::new(),
            ),
        ],
        prints: vec![11, 22, 33],
        copies: Vec::new(),
    };
    let map = super::extract_retarget_map(&kept, &swapped)
        .expect("consistent module-only swap is retargetable");
    assert_eq!(map.len(), 1);
    assert_eq!(map.get(&old_key), Some(&new_key));

    // Partial swap (same old_key kept on one layer, swapped on another) must be rejected so
    // `Graph::with_functions` never replaces nodes meant to stay on the old kernel.
    let partial = super::Launches {
        table: vec![
            (
                std::borrow::Cow::Borrowed("rms_norm"),
                entry(&new_key),
                String::new(),
            ),
            (
                std::borrow::Cow::Borrowed("gemm"),
                entry(&other_key),
                String::new(),
            ),
            (
                std::borrow::Cow::Borrowed("rms_norm"),
                entry(&old_key),
                String::new(),
            ),
        ],
        prints: vec![11, 22, 33],
        copies: Vec::new(),
    };
    assert!(super::extract_retarget_map(&kept, &partial).is_none());

    // Different launch fingerprint (grid/args changed) must be rejected.
    let diff_prints = super::Launches {
        prints: vec![11, 22, 99],
        ..swapped
    };
    assert!(super::extract_retarget_map(&kept, &diff_prints).is_none());
}

#[test]
fn closing_a_worker_drains_stashed_graphs_before_teardown_and_cancels_waiters() {
    use std::sync::atomic::AtomicUsize;

    let log = Log::default();
    let base_kernels = serving();
    let stashed_kernels = replacing(&base_kernels, 2, "elementwise_binary");
    let stashed_during_drop = Arc::new(AtomicUsize::new(usize::MAX));
    let observed = Arc::clone(&stashed_during_drop);
    let watched = Arc::clone(&stashed_kernels);

    // Capture both test graphs on a temporary runner so the serving runner's `preparing` context
    // does not retain extra `Arc<Generation>` references to `stashed_kernels` or `closed_kernels`.
    let capture_runner = LoggingRunner::new("capture", "decode", Arc::clone(&base_kernels), &log);
    let stashed_graph = capture_runner
        .graphs
        .capture(&capture_runner, &Bucket::decode(2, true), &stashed_kernels)
        .unwrap();
    let closed_kernels = replacing(&base_kernels, 3, "elementwise_binary");
    let closed_graph = capture_runner
        .graphs
        .capture(&capture_runner, &Bucket::decode(4, true), &closed_kernels)
        .unwrap();
    drop(capture_runner);

    // Build a runner whose drop observes how many strong references to `stashed_kernels` remain
    // when `Thread::retire` drops the serving runners (ahead of transport/communicator teardown).
    let mut runner = LoggingRunner::new("retire", "decode", Arc::clone(&base_kernels), &log);
    runner.on_drop = Some(Box::new(move || {
        observed.store(Arc::strong_count(&watched), Ordering::Release);
    }));

    let watermark = Watermark::new(GROUP, 1, Vec::new());
    let worker = spawn(
        vec![Box::new(runner)],
        &base_kernels,
        &watermark,
        0,
        &[DEVICE],
    );

    // Keep an external `Arc<Readiness>` clone, matching `Engine::close` where main-thread `Worker`
    // retains `Arc<Readiness>` until `worker.close()` finishes joining the worker thread.
    let shared_readiness = Arc::clone(&worker.readiness);
    let bucket = Bucket::decode(2, true);
    shared_readiness.begin(2, vec![(0, bucket.clone())], 1, 1);
    let waiter = shared_readiness.wait(2, None);
    assert!(shared_readiness.finish_bg_capture(2, &(0, bucket), Ok(Some(stashed_graph))));
    assert_eq!(
        Arc::strong_count(&stashed_kernels),
        3,
        "test handle + on_drop observer + stashed graph in Readiness"
    );

    // Simulate a background capture finishing right after `Queue::close()` (the sequence-parallel
    // shutdown race): `deliver_captured` must immediately drop the stashed graph rather than
    // stranding it inside `Readiness`.
    assert_eq!(Arc::strong_count(&closed_kernels), 2);
    let closed_queue = super::queue::Queue::new(vec!["decode".to_owned()]);
    closed_queue.close();
    let race_readiness = super::capture::Readiness::default();
    assert!(super::capture::deliver_captured(
        &race_readiness,
        &closed_queue,
        3,
        (0, Bucket::decode(4, true)),
        Ok(Some(closed_graph)),
    ));
    assert_eq!(
        Arc::strong_count(&closed_kernels),
        1,
        "a graph delivered after Queue::close must not remain stashed in Readiness"
    );

    worker.close_queue();
    worker.close().unwrap();

    // Pending readiness waiters wake as Cancelled rather than hanging on shutdown.
    assert!(matches!(waiter.wait_timeout(LONG), Some(Status::Cancelled)));
    // Every stashed graph dropped BEFORE `runners` dropped in `Thread::retire()`, even while
    // `shared_readiness` is still alive on the caller's thread.
    assert_eq!(
        stashed_during_drop.load(Ordering::Acquire),
        2,
        "stashed graph must drop before runners/communicators tear down (leaving only test + observer)"
    );
    assert_eq!(
        Arc::strong_count(&stashed_kernels),
        1,
        "stashed graph must remain gone while main thread still holds Arc<Readiness>"
    );
    drop(shared_readiness);
}

#[test]
fn unplanned_cold_capture_waits_for_idle_and_yields_to_prepare() {
    use crate::runner::buckets::WarmupProfile;

    let log = Log::default();
    let kernels = serving();
    let mut runner = LoggingRunner::new("cold", "decode", Arc::clone(&kernels), &log);
    // 10 buckets (> HOT_STARTUP_PASSTHROUGH = 8): 5 greedy decode (warmed synchronously under
    // Cold) + 5 sampled decode (left uncaptured and unplanned for background cold capture).
    runner.buckets = vec![
        Bucket::decode(16, true),
        Bucket::decode(8, true),
        Bucket::decode(4, true),
        Bucket::decode(2, true),
        Bucket::decode(1, true),
        Bucket::decode(16, false),
        Bucket::decode(8, false),
        Bucket::decode(4, false),
        Bucket::decode(2, false),
        Bucket::decode(1, false),
    ];
    runner.graphs.profile_run(&runner).unwrap();
    let watermark = Watermark::new(GROUP, 1, Vec::new());
    let worker = spawn(vec![Box::new(runner)], &kernels, &watermark, 0, &[DEVICE]);

    // Foreground warm-up captures only the 5 greedy decode buckets.
    output_of(
        &worker
            .warm_up(crate::runner::buckets::WarmupProfile::Cold)
            .unwrap(),
    );
    assert_eq!(captures(&log).len(), 5);
    lock(&log).clear();

    // Mark serving busy BEFORE queuing cold capture: unplanned cold buckets must pause without
    // running `ops::plan` / capture while serving is active.
    worker.set_serving_idle(false);
    worker.warm_up_cold().unwrap();
    // Flush the worker queue (`Job::CaptureCold` has been submitted to the capture thread).
    output_of(&worker.control("fence", Box::new(|_| Ok(()))).unwrap());
    assert!(
        captures(&log).is_empty(),
        "unplanned cold buckets must not capture while serving is busy: {:?}",
        captures(&log)
    );

    // Flipping back to idle wakes the parked cold capture and captures all 5 remaining buckets.
    worker.set_serving_idle(true);
    let deadline = std::time::Instant::now() + LONG;
    while captures(&log).len() < 5 && std::time::Instant::now() < deadline {
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
    assert_eq!(
        captures(&log).len(),
        5,
        "unplanned cold buckets should complete once serving becomes idle"
    );

    // Also verify a parked cold capture yields immediately to a new generation's `prepare()`
    // without blocking when serving remains busy.
    let log2 = Log::default();
    let mut runner2 = LoggingRunner::new("cold2", "decode", Arc::clone(&kernels), &log2);
    runner2.buckets = vec![
        Bucket::decode(16, true),
        Bucket::decode(8, true),
        Bucket::decode(4, true),
        Bucket::decode(2, true),
        Bucket::decode(1, true),
        Bucket::decode(16, false),
        Bucket::decode(8, false),
        Bucket::decode(4, false),
        Bucket::decode(2, false),
        Bucket::decode(1, false),
    ];
    runner2.graphs.profile_run(&runner2).unwrap();
    let watermark2 = Watermark::new(GROUP, 1, Vec::new());
    let worker2 = spawn(vec![Box::new(runner2)], &kernels, &watermark2, 0, &[DEVICE]);
    output_of(&worker2.warm_up(WarmupProfile::Cold).unwrap());
    worker2.set_serving_idle(false);
    worker2.warm_up_cold().unwrap();
    output_of(&worker2.control("fence", Box::new(|_| Ok(()))).unwrap());

    // Generation 2 cancels the parked generation-1 cold capture and finishes promptly while busy.
    output_of(
        &worker2
            .prepare(
                replacing(&kernels, 2, "elementwise_binary"),
                Change::Kernels,
            )
            .unwrap(),
    );
    output_of(&worker2.ready(2, None));
}

#[test]
fn profiled_skips_uncaptured_cold_buckets_for_model_updates() {
    let log = Log::default();
    let kernels = serving();
    let mut runner = LoggingRunner::new("model_prof", "decode", Arc::clone(&kernels), &log);
    runner.buckets = vec![
        Bucket::decode(16, true),
        Bucket::decode(8, true),
        Bucket::decode(4, true),
        Bucket::decode(2, true),
        Bucket::decode(1, true),
    ];
    runner.graphs.profile_run(&runner).unwrap();

    // `profiled()` must profile and record all 5 captured buckets so live reconciliation at
    // `Steady -> Preparing` has every bucket's launches, while `diff_held()` against a live
    // `held` set containing only 2 serving graphs emits ONLY those 2 held buckets and leaves
    // uncaptured cold buckets (`decode/{4,2,1}`) untouched.
    let mut held = std::collections::BTreeMap::new();
    let capture_inst = runner
        .capturer(Graphs::meta(Arc::clone(&kernels), INPUTS))
        .unwrap();
    let plan_inst = runner
        .capturer(Graphs::meta(Arc::clone(&kernels), INPUTS))
        .unwrap();
    let (l16, _) = capture_inst
        .graphs()
        .forward_launches(&*capture_inst, &Bucket::decode(16, true), &kernels)
        .unwrap();
    let (l8, _) = capture_inst
        .graphs()
        .forward_launches(&*capture_inst, &Bucket::decode(8, true), &kernels)
        .unwrap();
    held.insert(Bucket::decode(16, true), l16);
    held.insert(Bucket::decode(8, true), l8);

    // `moved = true` forces every live held bucket to appear changed, while uncaptured cold
    // buckets (`decode/{4,2,1}`) must still be skipped by `diff_held`.
    let result = super::profiled(
        (capture_inst, plan_inst),
        (u64::MAX, u64::MAX),
        (&kernels, true),
    )
    .unwrap();
    assert!(result.fits);
    assert_eq!(result.launches.len(), 5);
    let (changed, _) = result.diff_held(&held);
    let changed_buckets: BTreeSet<Bucket> = changed.into_keys().collect();
    assert_eq!(
        changed_buckets,
        BTreeSet::from([Bucket::decode(8, true), Bucket::decode(16, true)])
    );
}

/// Regression for the cross-node generation update split-graph deadlock: when a peer runs
/// `Worker::profile` before a cold bucket (`decode/16`) is captured on demand under generation 1,
/// and the cold bucket is captured on demand on all ranks between `T_profile` and `T_prepare`,
/// `Thread::prepare_runner` must reconcile `Profiled` against the live `Graphs::held()` at
/// `Steady -> Preparing` so BOTH leader and peer recapture `decode/16` for generation 2 while
/// leaving still-uncaptured cold buckets (`decode/4`) cold.
#[test]
fn model_prepare_reconciles_cold_bucket_captured_between_profile_and_prepare() {
    // Open `TestkitPlannedMedia` as a block-placed package model over `MetaWeights` so the test
    // exercises `Change::Model` on pure CPU without requiring CUDA (`CUDA_VISIBLE_DEVICES=`).
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(
        dir.path().join("config.json"),
        r#"{"architectures":["TestkitPlannedMedia"]}"#,
    )
    .unwrap();
    let deployment_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/crates/testkit/tests/deployment");
    let deployment = crate::package::module(&proto::config::Package {
        directory: deployment_dir.to_string_lossy().into_owned(),
        digest: String::new(),
        kernels: proto::config::Kernels::new(),
    })
    .unwrap();
    let builtins = registry::tree_builtins().unwrap();
    let checkpoint = Arc::new(crate::package::config_checkpoint(dir.path(), None).unwrap());
    let store = weights::MetaWeights::new();
    let loader = crate::package::loader(&checkpoint, &store).unwrap();
    let blocks =
        std::collections::BTreeMap::from([("block".to_owned(), hlse::mesh::DeviceMesh::WHOLE)]);
    let package_model = crate::package::load_with_format(
        (builtins, Some(&deployment)),
        "TestkitPlannedMedia",
        (
            &checkpoint,
            hlse::mesh::DeviceMesh::WHOLE,
            (&blocks, &[]),
            &ops::family::ExpertOrder::new(),
        ),
        &loader,
        &[],
        "safetensors",
        (0, &hlse::progress::Acceptance::default()),
    )
    .unwrap();
    let model = crate::runner::model::Model::from_text(package_model);

    let make_worker = |name: &'static str, log: &Log, kernels: &Arc<Generation>| {
        let mut runner = LoggingRunner::new(name, "decode", Arc::clone(kernels), log);
        runner.buckets = vec![
            Bucket::decode(16, true),
            Bucket::decode(8, true),
            Bucket::decode(4, true),
        ];
        runner.accept_model = true;
        runner.graphs.profile_run(&runner).unwrap();
        // Start with only `decode/8` captured under gen 1 (`decode/16` and `decode/4` are cold).
        let g8 = runner
            .graphs
            .capture(&runner, &Bucket::decode(8, true), kernels)
            .unwrap();
        runner
            .graphs
            .install_on_demand(&Bucket::decode(8, true), 1, g8)
            .unwrap();

        Worker::spawn(
            None,
            vec![Box::new(runner)],
            Arc::clone(kernels),
            PageTable::new(GROUP, &[(DEVICE, UNIT)], &[0; 4]),
            Watermark::new(GROUP, 1, Vec::new()),
            0,
        )
        .unwrap()
    };

    let make_candidate_profile = |name: &'static str, log: &Log, kernels: &Arc<Generation>| {
        let mut candidate = LoggingRunner::new(name, "decode", Arc::clone(kernels), log);
        candidate.buckets = vec![
            Bucket::decode(16, true),
            Bucket::decode(8, true),
            Bucket::decode(4, true),
        ];
        candidate.extra_scale = true;
        candidate.accept_model = true;
        candidate.graphs.profile_run(&candidate).unwrap();
        let capture_inst = candidate
            .capturer(Graphs::meta(Arc::clone(kernels), INPUTS))
            .unwrap();
        let plan_inst = candidate
            .capturer(Graphs::meta(Arc::clone(kernels), INPUTS))
            .unwrap();
        super::profiled(
            (capture_inst, plan_inst),
            (u64::MAX, u64::MAX),
            (kernels, false),
        )
        .unwrap()
    };

    let log = Log::default();
    let gen1 = serving();
    let gen2 = replacing(&gen1, 2, "elementwise_binary");
    let leader = make_worker("leader", &log, &gen1);
    let peer = make_worker("peer", &log, &gen1);

    // 1. Peer profiles BEFORE `decode/16` is captured on demand (mirroring a peer skipping
    //    sanitizer verification and staging ahead of the leader).
    let peer_profile = make_candidate_profile("peer_cand", &log, &gen1);
    assert!(peer_profile.fits);

    // 2. Live traffic captures cold bucket `decode/16` on demand under gen 1 on BOTH ranks during
    //    the `[T_profile, T_prepare]` window.
    let cold_hit = Bucket::decode(16, true);
    for worker in [&leader, &peer] {
        let bucket = cold_hit.clone();
        let k1 = Arc::clone(&gen1);
        worker
            .call("on-demand capture under gen 1", move |runners| {
                let runner = &runners[0];
                let graph = runner.graphs().capture(&**runner, &bucket, &k1)?;
                runner.graphs().install_on_demand(&bucket, 1, graph)?;
                Ok(())
            })
            .unwrap();
    }

    // 3. Leader profiles AFTER `decode/16` is captured on demand.
    let leader_profile = make_candidate_profile("leader_cand", &log, &gen1);
    assert!(leader_profile.fits);

    // 4. Both ranks run `worker.prepare(gen 2, Change::Model(...))`. Both must reconcile live
    //    `Graphs::held()` and recapture `decode/8` AND `decode/16`, leaving `decode/4` cold.
    for (worker, profiled) in [(&leader, leader_profile), (&peer, peer_profile)] {
        output_of(
            &worker
                .prepare(
                    Arc::clone(&gen2),
                    Change::Model(Box::new(Replacement {
                        model: model.clone(),
                        runners: vec![Some(profiled)],
                        recapture: false,
                    })),
                )
                .unwrap(),
        );
    }

    let expected_keys = BTreeSet::from([
        (0usize, Bucket::decode(8, true)),
        (0usize, Bucket::decode(16, true)),
    ]);
    let leader_order: BTreeSet<Key> = leader.order(2).unwrap().0.into_iter().collect();
    let peer_order: BTreeSet<Key> = peer.order(2).unwrap().0.into_iter().collect();
    assert_eq!(leader_order, expected_keys);
    assert_eq!(peer_order, expected_keys);

    // 5. Wait for both ranks' captures, switch foreground buckets driven by leader's order, and
    //    enter gen-2 Trial: BOTH ranks must serve the new 3-launch gen-2 graph for `decode/16`.
    let fg_keys: Vec<Key> = leader.order(2).unwrap().0;
    for worker in [&leader, &peer] {
        output_of(&worker.ready(2, None));
        output_of(&worker.switch_buckets(2, fg_keys.clone()).unwrap());
        output_of(&worker.switch(2).unwrap());
    }

    let served_table_len = |worker: &Worker, bucket: &Bucket| -> usize {
        let bucket = bucket.clone();
        worker
            .call("read served launches", move |runners| {
                let graphs = runners[0].graphs();
                graphs.stamp(2);
                Ok(graphs
                    .served_launches(&bucket)
                    .expect("bucket must have a serving graph")
                    .table
                    .len())
            })
            .unwrap()
    };
    // Gen 1's graph has 2 launches (`embedding` + `scaled`); gen 2's candidate has 3 launches
    // (`embedding` + `scaled` + `scaled`). Both leader and peer must serve the 3-launch gen-2
    // graph — never a stale 2-launch gen-1 graph.
    assert_eq!(served_table_len(&leader, &cold_hit), 3);
    assert_eq!(served_table_len(&peer, &cold_hit), 3);

    // Cold bucket `decode/4` remained uncaptured throughout preparation and switch.
    for worker in [&leader, &peer] {
        let has_cold = worker
            .call("check decode/4 remains cold", |runners| {
                Ok(runners[0]
                    .graphs()
                    .served_launches(&Bucket::decode(4, true))
                    .is_some())
            })
            .unwrap();
        assert!(!has_cold);
        output_of(&worker.commit(2).unwrap());
    }

    leader.close_queue();
    peer.close_queue();
}

#[test]
fn failed_switch_rolls_back_earlier_runners_without_splitting_generation() {
    let log = Log::default();
    let (worker, kernels) = worker(&["a", "b"], &log);
    let gen2 = replacing(&kernels, 2, "elementwise_binary");

    output_of(&worker.prepare(Arc::clone(&gen2), Change::Kernels).unwrap());
    output_of(&worker.ready(2, None));

    // Roll back generation 2 on runner 1 alone so runner 0 is ready while runner 1 cannot switch.
    output_of(
        &worker
            .control(
                "rollback-runner-1",
                Box::new(|runners| runners[1].graphs().rollback(2)),
            )
            .unwrap(),
    );

    // Pre-validation in `switch_buckets`: runner 1's missing generation fails before mutating
    // runner 0's valid bucket.
    let bad_switch = worker
        .switch_buckets(
            2,
            vec![(0, Bucket::decode(8, true)), (1, Bucket::decode(8, true))],
        )
        .unwrap();
    assert!(matches!(bad_switch.wait(), Status::Failed(_)));

    // Compensating rollback in `switch`: runner 0 switches to gen 2, runner 1 fails, and runner 0
    // is rolled back to gen 1 so no split generation remains across runners.
    let failed_switch = worker.switch(2).unwrap();
    assert!(matches!(failed_switch.wait(), Status::Failed(_)));

    // Both runners must unanimously serve gen 1 again, accepting batches and a fresh generation 3.
    output_of(&worker.submit(1, batch(1, "decode", 2)).unwrap());
    let gen3 = replacing(&kernels, 3, "elementwise_binary");
    output_of(&worker.prepare(Arc::clone(&gen3), Change::Kernels).unwrap());
    output_of(&worker.ready(3, None));
    output_of(&worker.switch(3).unwrap());
    output_of(&worker.commit(3).unwrap());
}

#[test]
fn commit_drops_replaced_model_off_worker_without_stalling_batches() {
    struct HeldModelDrop {
        entered: Sender<()>,
        release: Receiver<()>,
    }

    impl Drop for HeldModelDrop {
        fn drop(&mut self) {
            let _ = self.entered.send(());
            let _ = self.release.recv();
        }
    }

    let log = Log::default();
    let kernels = serving();
    let (drop_entered_tx, drop_entered_rx) = crossbeam_channel::bounded(1);
    let (drop_release_tx, drop_release_rx) = crossbeam_channel::bounded(1);

    let mut runner = LoggingRunner::new("a", "decode", Arc::clone(&kernels), &log);
    runner.accept_model = true;
    runner.kept_model = Some(Box::new(HeldModelDrop {
        entered: drop_entered_tx,
        release: drop_release_rx,
    }));

    let worker = Worker::spawn(
        None,
        vec![Box::new(runner)],
        Arc::clone(&kernels),
        PageTable::new(GROUP, &[(DEVICE, UNIT)], &[0; 4]),
        Watermark::new(GROUP, 1, Vec::new()),
        0,
    )
    .unwrap();
    output_of(
        &worker
            .warm_up(crate::runner::buckets::WarmupProfile::Cold)
            .unwrap(),
    );

    let gen2 = replacing(&kernels, 2, "elementwise_binary");
    output_of(&worker.prepare(Arc::clone(&gen2), Change::Kernels).unwrap());
    output_of(&worker.ready(2, None));
    output_of(&worker.switch(2).unwrap());

    // Submit `Commit(2)`. Its replaced model drop runs on the capture thread and pauses at
    // `drop_entered_rx` / `drop_release_tx`.
    let commit = worker.commit(2).unwrap();
    drop_entered_rx
        .recv()
        .expect("capture thread must begin dropping the replaced model");

    // While the replaced model is still dropping on the capture thread, the worker thread must
    // keep serving new batches with zero stall, and `commit` must stay pending until drop ends.
    assert!(commit.status().is_none());
    let served = output_of(&worker.submit(1, batch(42, "decode", 2)).unwrap());
    assert_eq!(served.calls.len(), 1);
    assert!(commit.status().is_none());

    // Release the kept-model drop; `commit` must then settle cleanly.
    drop_release_tx.send(()).unwrap();
    output_of(&commit);
    worker.close_queue();
}

#[test]
fn unchanged_model_switch_preserves_unused_serving_graphs() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(
        dir.path().join("config.json"),
        r#"{"architectures":["TestkitPlannedMedia"]}"#,
    )
    .unwrap();
    let deployment_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/crates/testkit/tests/deployment");
    let deployment = crate::package::module(&proto::config::Package {
        directory: deployment_dir.to_string_lossy().into_owned(),
        digest: String::new(),
        kernels: proto::config::Kernels::new(),
    })
    .unwrap();
    let builtins = registry::tree_builtins().unwrap();
    let checkpoint = Arc::new(crate::package::config_checkpoint(dir.path(), None).unwrap());
    let store = weights::MetaWeights::new();
    let loader = crate::package::loader(&checkpoint, &store).unwrap();
    let blocks =
        std::collections::BTreeMap::from([("block".to_owned(), hlse::mesh::DeviceMesh::WHOLE)]);
    let package_model = crate::package::load_with_format(
        (builtins, Some(&deployment)),
        "TestkitPlannedMedia",
        (
            &checkpoint,
            hlse::mesh::DeviceMesh::WHOLE,
            (&blocks, &[]),
            &ops::family::ExpertOrder::new(),
        ),
        &loader,
        &[],
        "safetensors",
        (0, &hlse::progress::Acceptance::default()),
    )
    .unwrap();
    let model = crate::runner::model::Model::from_text(package_model);

    let log = Log::default();
    let gen1 = serving();
    let gen2 = Arc::new(gen1.next(2));

    let mut runner = LoggingRunner::new("serving", "decode", Arc::clone(&gen1), &log);
    runner.buckets = vec![
        Bucket::decode(16, true),
        Bucket::decode(8, true),
        Bucket::decode(4, true),
    ];
    runner.accept_model = true;
    runner.graphs.profile_run(&runner).unwrap();
    for bucket in runner.buckets.clone() {
        let graph = runner.graphs.capture(&runner, &bucket, &gen1).unwrap();
        runner.graphs.install_on_demand(&bucket, 1, graph).unwrap();
    }
    let worker = Worker::spawn(
        None,
        vec![Box::new(runner)],
        Arc::clone(&gen1),
        PageTable::new(GROUP, &[(DEVICE, UNIT)], &[0; 4]),
        Watermark::new(GROUP, 1, Vec::new()),
        0,
    )
    .unwrap();

    // Replay only `decode/4` so `decode/8` and `decode/16` remain at `uses == 0` (mirroring a
    // P-card whose decode graphs or a D-card whose prefill graphs have never been replayed yet).
    output_of(&worker.submit(1, batch(1, "decode", 4)).unwrap());

    // Profile an unchanged candidate model (same launches for every bucket) and switch to gen 2.
    let mut candidate = LoggingRunner::new("cand", "decode", Arc::clone(&gen1), &log);
    candidate.buckets = vec![
        Bucket::decode(16, true),
        Bucket::decode(8, true),
        Bucket::decode(4, true),
    ];
    candidate.accept_model = true;
    candidate.graphs.profile_run(&candidate).unwrap();
    let capture_inst = candidate
        .capturer(Graphs::meta(Arc::clone(&gen1), INPUTS))
        .unwrap();
    let plan_inst = candidate
        .capturer(Graphs::meta(Arc::clone(&gen1), INPUTS))
        .unwrap();
    let profiled = super::profiled(
        (capture_inst, plan_inst),
        (u64::MAX, u64::MAX),
        (&gen1, false),
    )
    .unwrap();
    assert!(profiled.fits);

    output_of(
        &worker
            .prepare(
                Arc::clone(&gen2),
                Change::Model(Box::new(Replacement {
                    model,
                    runners: vec![Some(profiled)],
                    recapture: false,
                })),
            )
            .unwrap(),
    );
    assert!(
        worker.order(2).unwrap().0.is_empty(),
        "unchanged model must queue zero recaptures"
    );
    output_of(&worker.ready(2, None));
    output_of(&worker.switch(2).unwrap());
    output_of(&worker.commit(2).unwrap());

    // Every unused bucket must remain held and hot (`needs_capture == None`) so a later role
    // switch never triggers foreground on-demand captures.
    for bucket in [
        Bucket::decode(16, true),
        Bucket::decode(8, true),
        Bucket::decode(4, true),
    ] {
        let b = bucket.clone();
        let (has_graph, needs) = worker
            .call("check unchanged bucket stays hot", move |runners| {
                let graphs = runners[0].graphs();
                graphs.stamp(2);
                Ok((
                    graphs.served_launches(&b).is_some(),
                    graphs.needs_capture(&b),
                ))
            })
            .unwrap();
        assert!(
            has_graph,
            "bucket {bucket} must stay held after no-op switch"
        );
        assert_eq!(
            needs, None,
            "bucket {bucket} must not require on-demand capture"
        );
    }
    worker.close_queue();
}

#[test]
fn queue_in_flight_tracks_oldest_wait_free_and_disjoint_park_keys() {
    use super::queue::{ParkKey, Queue};

    let queue = Queue::new(vec!["decode".to_owned()]);
    assert_eq!(queue.in_flight(), None);

    let _sub1 = queue
        .submit(super::Job::Execute {
            batch: Arc::new(batch(10, "decode", 2)),
            sequence: Some(1),
            guard: None,
        })
        .unwrap();
    let _sub2 = queue.submit(super::Job::Stamp(Vec::new())).unwrap();

    // Take batch 10 and park it under `ParkKey::Batch(1)`.
    let entry1 = queue.next().unwrap();
    let (since1, batch1) = queue.in_flight().expect("batch 10 in flight");
    assert_eq!(batch1, Some(crate::batch::BatchId(10)));
    queue.park(ParkKey::Batch(1), entry1);
    assert_eq!(
        queue.in_flight(),
        Some((since1, Some(crate::batch::BatchId(10)))),
        "parked batch stays oldest in-flight"
    );

    // Take the stamp and park it under `ParkKey::Stamp(1)` (same numeric id as `Batch(1)`).
    let entry2 = queue.next().unwrap();
    assert_eq!(
        queue.in_flight(),
        Some((since1, Some(crate::batch::BatchId(10)))),
        "older parked batch remains oldest while newer stamp runs"
    );
    queue.park(ParkKey::Stamp(1), entry2);

    // Resuming `Stamp(1)` must NOT resume `Batch(1)`.
    queue.resume(ParkKey::Stamp(1));
    let resumed_stamp = queue.next().unwrap();
    assert!(matches!(resumed_stamp.job, super::Job::Stamp(_)));
    queue.complete(
        resumed_stamp.submission,
        Ok((BatchOutput::default(), Vec::new())),
    );

    // `Batch(1)` is still parked and reported as oldest in-flight.
    assert_eq!(
        queue.in_flight(),
        Some((since1, Some(crate::batch::BatchId(10))))
    );

    // Resuming and completing `Batch(1)` clears `in_flight()`.
    queue.resume(ParkKey::Batch(1));
    let resumed_batch = queue.next().unwrap();
    assert!(matches!(
        resumed_batch.job,
        super::Job::Execute {
            sequence: Some(1),
            ..
        }
    ));
    queue.complete(
        resumed_batch.submission,
        Ok((BatchOutput::default(), Vec::new())),
    );
    assert_eq!(queue.in_flight(), None);
}
mod group;
