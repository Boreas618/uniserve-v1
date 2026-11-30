//! Workers without a device: runners over [`Graphs::meta`], which run the profile run, the
//! capture and the whole generation state machine with every device step left out, driven
//! through the worker's queue, and worker groups of such workers driven through
//! [`Route`] with the buffer pool's requests and completions.

use std::borrow::Cow;
use std::sync::atomic::Ordering;
use std::sync::{Arc, Barrier, Mutex};
use std::time::{Duration, Instant};

use crate::batch::{
    Batch, BatchId, BatchOutput, CallOutput, CallStatus, Columns, MediaRow, Shape as BatchShape,
};
use crossbeam_channel::{Receiver, Sender};
use ops::Generation;
use proto::request::RequestId;
use storage::QueuePair;
use storage::runtime::{self, Completion, GroupId, Medium, OwnerId, Page, Request};
use tensor::{DType, Tensor};

use super::watchdog::Watchdog;
use super::{Change, Closing, Sequences, Worker};
use crate::executor::Route;
use crate::executor::peers::{Liveness, Remote, accept, register};
use crate::executor::upstream::Upstream;
use crate::memory::tables::{BlockCopy, BlockTables, Run};
use crate::runner::buckets::Bucket;
use crate::runner::graphs::Graphs;
use crate::runner::step::{PageWork, PageWorkHook};
use crate::runner::{Forward, Runner};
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
    copying: bool,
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
    /// (`runner::step::wiring::page_work`), when the test gives the runner one; `None` for a
    /// runner that maps no arena and refuses every move.
    page_work: Option<PageWorkHook>,
}

impl Drop for LoggingRunner {
    fn drop(&mut self) {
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
            copying: false,
            in_flight: None,
            launched: Vec::new(),
            writes: None,
            meets: None,
            page_work: None,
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
        let _packages = ops::packages::enter(crate::runner::graphs::tests::packages());
        let ids = self.graphs.input(0, bucket.rows as usize, DType::U32)?;
        let hidden = crate::runner::graphs::tests::embedded(&ids, &self.table)?;
        Ok(vec![crate::runner::graphs::tests::scaled(
            &hidden, &self.gain,
        )?])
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
            copying: false,
            in_flight: None,
            launched: Vec::new(),
            writes: None,
            meets: None,
            page_work: None,
        }))
    }

    fn prepare_inputs(&mut self, batch: &Batch, tables: &BlockTables) -> Result<Bucket> {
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
        batch: &Arc<Batch>,
        tables: &BlockTables,
        _copy_waits: &mut Vec<Arc<crate::runner::CopyWait>>,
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

    fn execute(&mut self, batch: &Batch, tables: &BlockTables) -> Result<BatchOutput> {
        // The landing of a batch `start` launched, once its device work ended.
        if let Some(at) = self.launched.iter().position(|id| *id == batch.id.0) {
            self.launched.remove(at);
            self.state(format!("land {}", batch.id.0));
            if batch.id.0 == REFUSED {
                return Err(Error::Invalid("the runner refuses this batch".into()));
            }
            return Ok(BatchOutput {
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

        Ok(BatchOutput {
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
    fn write_tables(&mut self, changes: &[crate::memory::tables::Change]) -> Result<()> {
        let Some(refusing) = self.writes.as_mut() else {
            return Ok(());
        };
        let positions: Vec<(u32, u32, Option<Run>)> = changes
            .iter()
            .map(|change| {
                let run = change.pages.as_ref().map(|pages| run_of(&pages[0]));
                (change.slot, change.position, run)
            })
            .collect();

        if *refusing > 0 {
            *refusing -= 1;
            self.state(format!("refuse writing {positions:?}"));
            return Err(Error::Invalid("the runner refuses the write".into()));
        }
        self.state(format!("write {positions:?}"));
        Ok(())
    }

    fn maps(&mut self, region: u8) -> bool {
        self.regions.contains(&region)
    }

    /// Issues the moves through the page-work hook a step runner issues them through, when the
    /// test gave the runner one; refuses them otherwise, as a runner that maps no arena does.
    fn move_pages(&mut self, moves: &[(Page, Page)]) -> Result<Option<platform::Pending<()>>> {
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

    fn copy(&mut self, copies: &[BlockCopy]) -> Result<()> {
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
        self.copying = true;
        Ok(())
    }

    /// States the wait that covers the copies issued since the last one.
    fn wait_copies(&mut self) -> Result<()> {
        if std::mem::take(&mut self.copying) {
            self.state("wait for copies".to_owned());
        }
        Ok(())
    }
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
    sequences: &Arc<Sequences>,
    rank: usize,
    regions: &[u8],
) -> Worker {
    let mapped: Vec<(u8, u64)> = regions.iter().map(|&region| (region, UNIT)).collect();
    let tables = BlockTables::new(sequences.group(), &mapped, &[0; 4]);
    Worker::spawn(
        None,
        runners,
        Arc::clone(kernels),
        tables,
        Arc::clone(sequences),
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

    let sequences = Sequences::new(GROUP, 1, Vec::new());
    let worker = spawn(runners, &kernels, &sequences, 0, &[DEVICE, HOST]);
    (worker, kernels)
}

/// A decode batch `id` of group `GROUP` and `function`, of `rows` rows and one request.
fn batch(id: u64, function: &'static str, rows: u32) -> Batch {
    Batch {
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
fn reading(id: u64, slot: i32) -> Batch {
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
fn in_flight(log: &Log) -> (Worker, Arc<Sequences>, Receiver<(u64, Waker)>) {
    let kernels = serving();
    let (launches, launched) = crossbeam_channel::unbounded();
    let mut runner = LoggingRunner::new("a", "decode", Arc::clone(&kernels), log);
    runner.in_flight = Some(launches);

    let sequences = Sequences::new(GROUP, 1, Vec::new());
    let worker = spawn(
        vec![Box::new(runner)],
        &kernels,
        &sequences,
        0,
        &[DEVICE, HOST],
    );
    (worker, sequences, launched)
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
    let warm_up = worker.warm_up().unwrap();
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

    output_of(&worker.warm_up().unwrap());
    assert_eq!(captures(&log).len(), 6);

    output_of(&worker.submit(1, batch(1, "decode", 2)).unwrap());
    assert_eq!(executions(&log), ["a: execute 1 at generation 1"]);
}

#[test]
fn a_generation_is_prepared_switched_to_and_committed_on_every_runner_between_batches() {
    let log = Log::default();
    let (worker, kernels) = worker(&["a", "b"], &log);
    output_of(&worker.warm_up().unwrap());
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
    output_of(&worker.warm_up().unwrap());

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
    output_of(&worker.warm_up().unwrap());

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
    output_of(&worker.warm_up().unwrap());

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
    output_of(&worker.warm_up().unwrap());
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
    let sequences = Sequences::new(GROUP, 1, Vec::new());
    let first = spawn(
        vec![Box::new(runner)],
        &kernels,
        &sequences,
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
    queue.park(1, entry);
    // Batch 2 was submitted after batch 1 and is taken while batch 1's work runs.
    assert_eq!(taken(&queue), 2);

    let _after = queue.submit(execute(3)).unwrap();
    queue.resume(1);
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

/// The buffer pool's end of a queue pair of `registers` registers, and the engine's mapping of
/// it that a group's sequences write the `completed` word into.
fn queue_pair(registers: usize) -> (QueuePair, QueuePair) {
    let pool = QueuePair::create(64, registers).unwrap();
    let engine = QueuePair::open(pool.duplicate().unwrap(), true).unwrap();
    (pool, engine)
}

/// The runners of `ranks` ranks of a group, one each, serving `Decode` and named after their
/// rank, with the generation they serve.
fn ranks(ranks: usize, log: &Log) -> (Vec<LoggingRunner>, Arc<Generation>) {
    const NAMES: [&str; 3] = ["rank-0", "rank-1", "rank-2"];
    let kernels = serving();

    let runners = NAMES[..ranks]
        .iter()
        .map(|name| LoggingRunner::new(name, "decode", Arc::clone(&kernels), log))
        .collect();
    (runners, kernels)
}

/// A group of this node's workers of `GROUP`, one per runner given, each mapping the device
/// and host regions, whose `completed` word is held by `registers`. Returns the route, the
/// workers and the group's sequences.
fn group(
    ranks: (Vec<LoggingRunner>, Arc<Generation>),
    registers: Vec<(QueuePair, usize)>,
) -> (Route, Vec<Arc<Worker>>, Arc<Sequences>) {
    let regions = vec![vec![DEVICE, HOST]; ranks.0.len()];
    mapping(ranks, registers, &regions)
}

/// As [`group`], with rank `i` mapping `regions[i]`.
fn mapping(
    (runners, kernels): (Vec<LoggingRunner>, Arc<Generation>),
    registers: Vec<(QueuePair, usize)>,
    regions: &[Vec<u8>],
) -> (Route, Vec<Arc<Worker>>, Arc<Sequences>) {
    let sequences = Sequences::new(GROUP, runners.len(), registers);
    let workers: Vec<Arc<Worker>> = runners
        .into_iter()
        .zip(regions)
        .enumerate()
        .map(|(rank, (runner, regions))| {
            Arc::new(spawn(
                vec![Box::new(runner)],
                &kernels,
                &sequences,
                rank,
                regions,
            ))
        })
        .collect();

    let route = Route::new(vec![Arc::clone(&sequences)], workers.clone(), Vec::new()).unwrap();
    (route, workers, sequences)
}

/// Maps `completion`, the response to `request` numbered `id`, into every rank of `GROUP` under
/// `slot`, and waits for it.
fn map(route: &Route, slot: u32, id: u64, request: Request, completion: Completion) {
    returned_by(
        &route
            .map(
                GROUP,
                slot,
                runtime::RequestId(id),
                Some(request),
                completion,
            )
            .unwrap(),
    );
}

/// Attaches owner 1 in slot 2 and gives it blocks at positions 0 and 1 of class 0, on every
/// rank of `route`'s group.
fn attach_and_allocate(route: &Route) {
    let attach = Request::Attach {
        owner: OwnerId(1),
        group: GROUP,
    };
    map(route, 2, 1, attach, Completion::Attached { slot: 2 });

    let (grow, place) = placed(0, &[(DEVICE, 7, 1), (DEVICE, 9, 1)]);
    map(route, 2, 2, grow, place);
}

#[test]
fn a_completion_mapped_before_a_batch_is_seen_by_the_batch_on_every_rank() {
    let log = Log::default();
    let (route, _, _) = group(ranks(2, &log), Vec::new());

    // The map is a job: a batch submitted after it sees its entries, on each rank.
    attach_and_allocate(&route);
    output_of(&route.submit(reading(1, 2)).unwrap());

    let mut executed = entries(&log);
    executed.sort();
    let seen = "execute 1 at generation 1 reading slot 2 at [(0, (0, 7, 1)), (1, (0, 9, 1))]";
    assert_eq!(
        executed,
        [format!("rank-0: {seen}"), format!("rank-1: {seen}")]
    );

    // A pair the tables refuse fails the map, and gives no rank anything: an owner given a
    // block at a position it holds.
    let (again, place) = placed(1, &[(DEVICE, 11, 1)]);
    let refused = route
        .map(GROUP, 2, runtime::RequestId(3), Some(again), place)
        .unwrap();
    assert!(failure_of(&refused).contains("holds an entry"));

    output_of(&route.submit(reading(2, 2)).unwrap());
    assert!(
        entries(&log)
            .last()
            .unwrap()
            .ends_with("reading slot 2 at [(0, (0, 7, 1)), (1, (0, 9, 1))]")
    );

    // A group nothing here serves is refused by name.
    let stray = route.map(
        GroupId(9),
        2,
        runtime::RequestId(4),
        Some(Request::List),
        Completion::Done,
    );
    assert!(stray.unwrap_err().to_string().contains("worker group 9"));
}

/// A write of the tables that fails fails its batch and takes no change from the tables: the
/// next batch writes every change the failed one did not, before it reads the tables.
#[test]
fn changes_a_failed_write_did_not_write_are_written_by_the_next_batch() {
    let log = Log::default();
    let (mut runners, kernels) = ranks(1, &log);
    runners[0].writes = Some(1);
    let (route, _, _) = group((runners, kernels), Vec::new());
    attach_and_allocate(&route);

    assert!(failure_of(&route.submit(reading(1, 2)).unwrap()).contains("refuses the write"));
    output_of(&route.submit(reading(2, 2)).unwrap());

    let positions = "[(2, 0, Some((0, 7, 1))), (2, 1, Some((0, 9, 1)))]";
    assert_eq!(
        entries(&log),
        [
            format!("rank-0: refuse writing {positions}"),
            format!("rank-0: write {positions}"),
            "rank-0: execute 2 at generation 1 reading slot 2 at [(0, (0, 7, 1)), (1, (0, 9, \
             1))]"
                .to_owned(),
        ]
    );
}

/// A quiescing control operation (such as releasing KV cache segments on sleep or shrink) must
/// flush pending table-clearing changes to the device tables before settling and running, so no
/// GPU table entry keeps naming a unit that is about to be unmapped.
#[test]
fn a_quiescing_control_operation_flushes_pending_table_clears_before_running() {
    let log = Log::default();
    let (mut runners, kernels) = ranks(1, &log);
    runners[0].writes = Some(0);
    let (route, workers, _) = group((runners, kernels), Vec::new());
    attach_and_allocate(&route);

    output_of(&route.submit(reading(1, 2)).unwrap());
    let detach = Request::Detach {
        owner: OwnerId(1),
        after: Vec::new(),
    };
    returned_by(&route.stamp(GROUP, vec![detach]).unwrap());

    let control_log = Arc::clone(&log);
    output_of(
        &workers[0]
            .control(
                "detaching the cache's segments",
                Box::new(move |_| {
                    control_log
                        .lock()
                        .unwrap()
                        .push("control: detach_release".to_owned());
                    Ok(())
                }),
            )
            .unwrap(),
    );

    let cleared = "rank-0: write [(2, 0, None), (2, 1, None)]";
    let recorded = entries(&log);
    let clear_pos = recorded.iter().position(|entry| entry == cleared);
    let control_pos = recorded
        .iter()
        .position(|entry| entry == "control: detach_release");
    assert!(
        clear_pos.is_some() && clear_pos < control_pos,
        "expected pending clearing table writes before quiescing control op; got {recorded:?}"
    );
}

#[test]
fn a_stamped_release_removes_its_entries_and_carries_the_last_batch_launched_before_it() {
    let log = Log::default();
    let (route, workers, _) = group(ranks(2, &log), Vec::new());
    attach_and_allocate(&route);

    let release = |at| Request::Release {
        owner: OwnerId(1),
        class: 0,
        at,
        count: 1,
        after: Vec::new(),
    };
    let stamped = |at, sequence| Request::Release {
        owner: OwnerId(1),
        class: 0,
        at,
        count: 1,
        after: vec![(GROUP, sequence)],
    };

    // Before any batch, nothing a batch addresses can hold the entry: the stamp is 0.
    let (_, requests) = returned_by(&route.stamp(GROUP, vec![release(0)]).unwrap());
    assert_eq!(requests, [stamped(0, 0)]);

    // A stamp is the number of the last batch each rank launched when it applied the request:
    // the batch queued ahead of it on every rank, which has not run yet when it is submitted.
    let (first, held) = hold(&workers[0]);
    let (second, also_held) = hold(&workers[1]);
    let ahead = route.submit(reading(1, 2)).unwrap();
    let stamping = route.stamp(GROUP, vec![release(1)]).unwrap();
    assert!(stamping.status().is_none());
    drop((first, second));
    output_of(&held);
    output_of(&also_held);

    output_of(&ahead);
    let (_, requests) = returned_by(&stamping);
    assert_eq!(requests, [stamped(1, 1)]);

    // The entries left every rank's tables before the stamp was returned: the next batch reads
    // none, and the batch before the stamp read both.
    output_of(&route.submit(reading(2, 2)).unwrap());
    let read: Vec<String> = entries(&log)
        .into_iter()
        .filter(|line| line.starts_with("rank-0"))
        .collect();
    assert_eq!(
        read,
        [
            "rank-0: execute 1 at generation 1 reading slot 2 at [(1, (0, 9, 1))]",
            "rank-0: execute 2 at generation 1 reading slot 2 at []",
        ]
    );

    // Only a request the workers stamp is taken, and none is applied when one is refused.
    let attach = Request::Attach {
        owner: OwnerId(2),
        group: GROUP,
    };
    assert!(route.stamp(GROUP, vec![release(5), attach]).is_err());
}

#[test]
fn completed_is_the_smallest_ended_sequence_over_the_ranks_and_passes_no_batch_running() {
    let log = Log::default();
    let (pool, engine) = queue_pair(4);
    let (entered, in_flight) = crossbeam_channel::bounded(1);
    let (release, released) = crossbeam_channel::bounded::<()>(1);
    let (mut runners, kernels) = ranks(2, &log);
    runners[1].held = Some((vec![2], entered, released));
    let (route, _, sequences) = group((runners, kernels), vec![(engine, 2)]);
    let word = || pool.register(2).load(Ordering::Acquire);
    assert_eq!(word(), 0);

    output_of(&route.submit(reading(1, 2)).unwrap());
    assert_eq!(word(), 1);

    // Rank 1 is inside batch 2, which rank 0 has ended: the group's word stays at 1.
    let second = route.submit(reading(2, 2)).unwrap();
    assert_eq!(in_flight.recv_timeout(LONG), Ok(2));
    let third = route.submit(reading(3, 2)).unwrap();
    let deadline = Instant::now() + Duration::from_millis(200);
    while Instant::now() < deadline {
        assert_eq!(word(), 1, "completed passed a batch that has not ended");
        assert_eq!(sequences.completed(), 1);
    }

    // Once every rank ended the batches, the word covers them, before their outputs are read.
    drop(release);
    let (second, third) = (second.wait(), third.wait());
    assert!(matches!(second, Status::Success(_)) && matches!(third, Status::Success(_)));
    assert_eq!(word(), 3);
    assert_eq!(sequences.completed(), 3);
}

#[test]
fn a_copy_runs_once_with_the_next_batch_and_its_finish_carries_that_batch_s_stamp() {
    let log = Log::default();
    let (route, _, _) = group(ranks(2, &log), Vec::new());
    attach_and_allocate(&route);
    output_of(&route.submit(reading(1, 2)).unwrap());

    // A store of the block at position 0 to the host, which every rank runs.
    let store = Request::Store {
        group: GROUP,
        keys: vec![storage::Key([4; 32])],
        tier: Medium::Host,
    };
    let copy = Completion::Copy {
        group: GROUP,
        keys: vec![storage::Key([4; 32])],
        from: vec![page((DEVICE, 7, 1))],
        to: vec![page((HOST, 3, 1))],
        encodings: None,
        parts: Vec::new(),
    };
    map(&route, 0, 10, store, copy);

    // The next batch, number 2, runs it on each rank and returns its `Finish` with its stamp.
    let (_, requests) = returned_by(&route.submit(reading(2, 2)).unwrap());
    let finish = Request::Finish {
        copy: runtime::RequestId(10),
        ok: true,
        after: vec![(GROUP, 2)],
    };
    assert_eq!(requests, [finish]);

    // The batch after it runs no copy and returns no `Finish`.
    let (_, requests) = returned_by(&route.submit(reading(3, 2)).unwrap());
    assert!(requests.is_empty());

    let copies: Vec<String> = entries(&log)
        .into_iter()
        .filter(|line| line.contains("copy"))
        .collect();
    assert_eq!(copies.len(), 2, "{copies:?}");
    for rank in ["rank-0", "rank-1"] {
        assert!(
            copies.contains(&format!("{rank}: copy [(10, [((0, 7, 1), (1, 3, 1))])]")),
            "{copies:?}"
        );
    }
}

#[test]
fn a_copy_given_up_before_a_batch_started_it_never_runs_and_returns_no_finish() {
    let log = Log::default();
    let (route, _, _) = group(ranks(2, &log), Vec::new());
    attach_and_allocate(&route);

    // A load into position 2, given up before any batch took it.
    let load = Request::Load {
        owner: OwnerId(1),
        class: 0,
        at: 2,
        keys: vec![storage::Key([5; 32])],
    };
    let copy = Completion::Copy {
        group: GROUP,
        keys: vec![storage::Key([5; 32])],
        from: vec![page((HOST, 0, 1))],
        to: vec![page((DEVICE, 12, 1))],
        encodings: None,
        parts: Vec::new(),
    };
    map(&route, 2, 20, load, copy);

    let give_up = Request::Finish {
        copy: runtime::RequestId(20),
        ok: false,
        after: Vec::new(),
    };
    let (_, requests) = returned_by(&route.stamp(GROUP, vec![give_up]).unwrap());
    let stamped = Request::Finish {
        copy: runtime::RequestId(20),
        ok: false,
        after: vec![(GROUP, 0)],
    };
    assert_eq!(requests, [stamped]);

    // No batch runs it, none returns a `Finish` for it, and its position stays empty.
    for id in 1..=2 {
        let (_, requests) = returned_by(&route.submit(reading(id, 2)).unwrap());
        assert!(requests.is_empty());
    }
    let log = entries(&log);
    assert!(log.iter().all(|line| !line.contains("copy")), "{log:?}");
    assert!(
        log.last()
            .unwrap()
            .ends_with("reading slot 2 at [(0, (0, 7, 1)), (1, (0, 9, 1))]")
    );
}

/// Maps, on every rank of `route`'s group, the `Copy` that responds to request `id`: a store to the
/// host of one block of `units` units in region `from`.
fn store(route: &Route, id: u64, from: u8, units: u32) {
    let key = storage::Key([id as u8; 32]);
    let first = 16 * id as u32;

    let store = Request::Store {
        group: GROUP,
        keys: vec![key],
        tier: Medium::Host,
    };
    let copy = Completion::Copy {
        group: GROUP,
        keys: vec![key],
        from: vec![page((from, first, units))],
        to: vec![page((HOST, first, units))],
        encodings: None,
        parts: Vec::new(),
    };
    map(route, 0, id, store, copy);
}

/// The `Finish` that reports each of `copies` run, stamped with the batch numbered `sequence`.
fn finished(copies: &[u64], sequence: u64) -> Vec<Request> {
    copies
        .iter()
        .map(|&copy| Request::Finish {
            copy: runtime::RequestId(copy),
            ok: true,
            after: vec![(GROUP, sequence)],
        })
        .collect()
}

/// The copies `rank` was passed, call by call, with the runs it ran of each.
fn copied(log: &Log, rank: &str) -> Vec<String> {
    entries(log)
        .into_iter()
        .filter_map(|line| {
            line.strip_prefix(&format!("{rank}: copy "))
                .map(str::to_owned)
        })
        .collect()
}

#[test]
fn a_batch_starts_queued_copies_in_their_order_within_the_copy_budget() {
    let log = Log::default();
    let (route, _, _) = group(ranks(1, &log), Vec::new());

    // Copies of 2, 2, 1, 5 and 1 units under a budget of 3 units.
    for (id, units) in [(10, 2), (11, 2), (12, 1), (13, 5), (14, 1)] {
        store(&route, id, DEVICE, units);
    }

    // The second copy would pass the budget, and the third, which would fit, does not pass it
    // in the queue; the copy larger than the budget runs, as the only copy of its batch.
    let started: [&[u64]; 5] = [&[10], &[11, 12], &[13], &[14], &[]];
    for (sequence, copies) in (1..).zip(started) {
        let (_, requests) = returned_by(&route.submit(reading(sequence, 2)).unwrap());
        assert_eq!(requests, finished(copies, sequence), "batch {sequence}");
    }

    assert_eq!(
        copied(&log, "rank-0"),
        [
            "[(10, [((0, 160, 2), (1, 160, 2))])]",
            "[(11, [((0, 176, 2), (1, 176, 2))]), (12, [((0, 192, 1), (1, 192, 1))])]",
            "[(13, [((0, 208, 5), (1, 208, 5))])]",
            "[(14, [((0, 224, 1), (1, 224, 1))])]",
        ]
    );
}

#[test]
fn every_rank_starts_the_same_copies_with_a_batch_whatever_runs_it_maps() {
    let log = Log::default();
    let regions = [
        vec![DEVICE, HOST, PRODUCTS[0]],
        vec![DEVICE, HOST, PRODUCTS[1]],
    ];
    let (route, _, _) = mapping(ranks(2, &log), Vec::new(), &regions);

    // A store of two units from rank 0's product buffer, which rank 1 has no part in, then a
    // store of two units every rank runs: together they pass the budget of three units on the
    // group, whatever each rank's own part of them.
    store(&route, 10, PRODUCTS[0], 2);
    store(&route, 11, DEVICE, 2);

    // Each batch's `Finish`es are joined over the ranks, which fails unless both started the
    // same copies with it.
    for (sequence, copies) in [(1, [10]), (2, [11])] {
        let (_, requests) = returned_by(&route.submit(reading(sequence, 2)).unwrap());
        assert_eq!(requests, finished(&copies, sequence), "batch {sequence}");
    }

    assert_eq!(
        copied(&log, "rank-0"),
        [
            "[(10, [((2, 160, 2), (1, 160, 2))])]",
            "[(11, [((0, 176, 2), (1, 176, 2))])]",
        ]
    );
    // Rank 1 holds no run of the first copy, which asks nothing of it.
    assert_eq!(
        copied(&log, "rank-1"),
        ["[(11, [((0, 176, 2), (1, 176, 2))])]"]
    );
}

/// The one rank of `GROUP` as a text rank holds it: a causal runner serving `Decode` over the KV
/// units and their host pool, and a vision runner serving `VisionEncode` over the product buffer
/// alone, in that order, with tables that map all three regions.
fn text_rank(log: &Log) -> Route {
    let kernels = serving();
    let mut causal = LoggingRunner::new("causal", "decode", Arc::clone(&kernels), log);
    causal.regions = vec![DEVICE, HOST];
    let mut vision = LoggingRunner::new("vision", "encode_image", Arc::clone(&kernels), log);
    vision.regions = vec![PRODUCTS[0]];

    let sequences = Sequences::new(GROUP, 1, Vec::new());
    let worker = spawn(
        vec![Box::new(causal), Box::new(vision)],
        &kernels,
        &sequences,
        0,
        &[DEVICE, HOST, PRODUCTS[0]],
    );
    Route::new(vec![sequences], vec![Arc::new(worker)], Vec::new()).unwrap()
}

/// The `Finish` of `copy`, `ok` as stated, stamped with the batch numbered `sequence`.
fn finish(copy: u64, ok: bool, sequence: u64) -> Request {
    Request::Finish {
        copy: runtime::RequestId(copy),
        ok,
        after: vec![(GROUP, sequence)],
    }
}

#[test]
fn a_kv_copy_that_starts_with_a_vision_encode_is_run_by_the_causal_runner() {
    let log = Log::default();
    let route = text_rank(&log);

    // A store of a KV block to the host, and the vision encode it starts with.
    store(&route, 10, DEVICE, 1);
    let (_, requests) = returned_by(&route.submit(batch(1, "encode_image", 1)).unwrap());
    assert_eq!(requests, [finish(10, true, 1)]);

    // The causal runner issued the copy, and the batch ended once its copies were waited for.
    assert_eq!(
        entries(&log),
        [
            "causal: copy [(10, [((0, 160, 1), (1, 160, 1))])]",
            "vision: execute 1 at generation 1",
            "causal: wait for copies",
        ]
    );
}

#[test]
fn a_copy_no_runner_maps_fails_and_the_copies_beside_it_run() {
    let log = Log::default();
    let route = text_rank(&log);

    // A store from the product buffer to the KV host pool, whose two regions no runner maps
    // together, queued ahead of a store of a KV block.
    store(&route, 10, PRODUCTS[0], 1);
    store(&route, 11, DEVICE, 1);
    let (_, requests) = returned_by(&route.submit(batch(1, "decode", 1)).unwrap());
    assert_eq!(requests, [finish(10, false, 1), finish(11, true, 1)]);

    // No runner was passed the first, and the batch's own runner ran the second.
    assert_eq!(
        entries(&log),
        [
            "causal: copy [(11, [((0, 176, 1), (1, 176, 1))])]",
            "causal: execute 1 at generation 1",
            "causal: wait for copies",
        ]
    );

    // The failed copy ended with its batch: no later batch starts it.
    let (_, requests) = returned_by(&route.submit(batch(2, "encode_image", 1)).unwrap());
    assert!(requests.is_empty());
}

#[test]
fn a_batch_a_rank_runs_alone_is_passed_by_the_others_and_ends_on_every_rank() {
    let log = Log::default();
    let (pool, engine) = queue_pair(1);
    let (route, _, sequences) = group(ranks(3, &log), vec![(engine, 0)]);

    // A video decode round named for rank 1 of three.
    let mut alone = batch(1, "decode", 1);
    alone.media = vec![MediaRow {
        request: RequestId(1),
        slot: 1,
        conditioning: Vec::new(),
        media: Vec::new(),
        step: 0,
        steps: 1,
        seed: 0,
        width: 832,
        height: 480,
        frames: 25,
        rounds: 1,
        unit: 0,
        rank: Some(1),
        results: Vec::new(),
        reads: 0,
        record: None,
        call: 0,
        calls: 0,
    }];
    let output = output_of(&route.submit(alone.clone()).unwrap());
    assert_eq!(output.calls[0].tokens, [1]);
    assert_eq!(entries(&log), ["rank-1: execute 1 at generation 1"]);

    // Every rank took its number, so the group's word covers it.
    assert_eq!(sequences.completed(), 1);
    assert_eq!(pool.register(0).load(Ordering::Acquire), 1);

    // A rank that is not this node's is refused before any rank takes a number.
    alone.media[0].rank = Some(3);
    assert!(route.submit(alone).is_err());
    output_of(&route.submit(batch(2, "decode", 1)).unwrap());
    assert_eq!(sequences.completed(), 2);
}

#[test]
fn a_joined_submission_fails_with_the_rank_that_failed() {
    let log = Log::default();
    let (route, _, _) = group(ranks(2, &log), Vec::new());

    // Both ranks refuse the batch; the group's submission is the failure.
    let submission = route.submit(batch(REFUSED, "decode", 2)).unwrap();
    let refused = failure_of(&submission);
    assert!(
        refused.contains("the runner refuses this batch"),
        "{refused}"
    );

    // A function no rank of the group serves is refused by name, and takes no number.
    let refused = route.submit(batch(4, UNSERVED, 2)).unwrap_err().to_string();
    assert!(
        refused.contains("denoise") && refused.contains("[\"decode\", \"decode\"]"),
        "{refused}"
    );
}

#[test]
fn a_batch_that_fails_reports_the_copies_that_started_with_it_failed() {
    let log = Log::default();
    let (pool, engine) = queue_pair(1);
    let (route, _, sequences) = group(ranks(2, &log), vec![(engine, 0)]);

    // A store every rank starts with the batch the runners refuse, the group's number 1.
    store(&route, 10, DEVICE, 1);
    let submission = route.submit(batch(REFUSED, "decode", 2)).unwrap();
    let Some(Status::Failed(fault)) = submission.wait_timeout(LONG) else {
        panic!("the refused batch fails");
    };
    assert!(
        fault.to_string().contains("the runner refuses this batch"),
        "{fault}"
    );

    // The failure carries the copy's `Finish`, failed and stamped with the batch, and it was
    // posted once every rank had ended the batch: the group's word covers it.
    let finished = fault.downcast_ref::<Error>().map(Error::finished);
    let failed = Request::Finish {
        copy: runtime::RequestId(10),
        ok: false,
        after: vec![(GROUP, 1)],
    };
    assert_eq!(finished, Some(&[failed][..]));
    assert_eq!(sequences.completed(), 1);
    assert_eq!(pool.register(0).load(Ordering::Acquire), 1);

    // The copy ended with the batch: no later batch starts it or reports it again.
    let (_, requests) = returned_by(&route.submit(reading(2, 2)).unwrap());
    assert!(requests.is_empty());
    assert_eq!(
        copied(&log, "rank-0"),
        ["[(10, [((0, 160, 1), (1, 160, 1))])]"]
    );

    // A failed batch that started no copy carries none.
    let submission = route.submit(batch(REFUSED, "decode", 2)).unwrap();
    let Some(Status::Failed(fault)) = submission.wait_timeout(LONG) else {
        panic!("the refused batch fails");
    };
    assert_eq!(
        fault.downcast_ref::<Error>().map(Error::finished),
        Some(&[][..])
    );
}

/// A batch numbered `id` of group `GROUP` with no rows: what a step sends a group whose worker
/// holds copies not yet finished when it formed no other batch for the group.
fn rowless(id: u64) -> Batch {
    Batch {
        requests: Vec::new(),
        ..batch(id, "decode", 0)
    }
}

#[test]
fn a_batch_with_no_rows_takes_its_number_runs_the_copies_and_no_forward() {
    let log = Log::default();
    let (pool, engine) = queue_pair(1);
    let (route, workers, sequences) = group(ranks(2, &log), vec![(engine, 0)]);

    // Two copies of two units under a budget of three: each batch with no rows starts one.
    store(&route, 10, DEVICE, 2);
    store(&route, 11, DEVICE, 2);

    for (sequence, copy) in [(1, 10), (2, 11)] {
        let (output, requests) = returned_by(&route.submit(rowless(sequence)).unwrap());
        assert!(output.calls.is_empty(), "batch {sequence}");
        assert_eq!(requests, finished(&[copy], sequence), "batch {sequence}");
        assert_eq!(sequences.completed(), sequence);
    }
    assert_eq!(pool.register(0).load(Ordering::Acquire), 2);
    assert_eq!(
        copied(&log, "rank-1"),
        [
            "[(10, [((0, 160, 2), (1, 160, 2))])]",
            "[(11, [((0, 176, 2), (1, 176, 2))])]",
        ]
    );

    // No forward ran: the workers spent no time in one.
    for worker in &workers {
        assert_eq!(worker.counters().1, 0);
    }

    // With nothing queued, a batch with no rows still takes its number and returns no `Finish`.
    let (output, requests) = returned_by(&route.submit(rowless(3)).unwrap());
    assert!(output.calls.is_empty() && requests.is_empty());
    assert_eq!(sequences.completed(), 3);
}

#[test]
fn a_group_s_ranks_on_another_host_take_its_jobs_and_state_what_they_ended() {
    let log = Log::default();
    let listener = service::Listener::bind(&"127.0.0.1:0".parse().unwrap()).unwrap();
    let address = listener.endpoint().to_string();

    // The peer: an engine process holding the group's one rank, serving the scheduler node's
    // jobs until the test closes the link. Its rank's kernels are made here, before any bounded
    // wait: making them builds the tree's built-in packages on a process's first use
    // (`registry::tree_builtins`), a cargo build that may take longer than a wait's bound when
    // the build is cold or another process holds the build's lock.
    let (release, released) = crossbeam_channel::bounded::<()>(1);
    let peer = {
        let peer_ranks = ranks(1, &log);

        std::thread::spawn(move || {
            let channel = register(&address, 0, 7, LONG).unwrap();
            let (ranks, _, _) = group(peer_ranks, Vec::new());
            let liveness = Liveness::new(Arc::new(|| {}));
            // This test's scheduler node runs no operation of the data plane.
            let operate: crate::executor::upstream::Operate =
                Box::new(|_| Err("this peer runs no operation".to_owned()));
            let upstream = Upstream::serve(channel, Arc::new(ranks), liveness, operate).unwrap();

            let _ = released.recv();
            upstream.close();
        })
    };

    // The scheduler node: it holds no rank of the group, only the link to the peer, whose
    // ended sequence its register holds.
    let (rank, channel) = accept(&listener, 1, 7, LONG).unwrap().pop().unwrap();
    let liveness = Liveness::new(Arc::new(|| {}));
    let remote = Remote::spawn(rank, channel, Arc::clone(&liveness)).unwrap();
    let (pool, engine) = queue_pair(1);
    let sequences = Sequences::new(GROUP, 1, vec![(engine, 0)]);
    let node = Route::new(
        vec![Arc::clone(&sequences)],
        Vec::new(),
        vec![(vec![GROUP], Arc::clone(&remote))],
    )
    .unwrap();

    // The completions and the batch reach the peer's rank in order, and the batch's output and
    // the peer's ended sequence come back.
    attach_and_allocate(&node);
    let output = output_of(&node.submit(reading(1, 2)).unwrap());
    assert_eq!(output.calls[0].tokens, [1]);
    assert_eq!(
        entries(&log),
        ["rank-0: execute 1 at generation 1 reading slot 2 at [(0, (0, 7, 1)), (1, (0, 9, 1))]"]
    );
    assert_eq!(pool.register(0).load(Ordering::Acquire), 1);

    // A stamp is the peer's.
    let release_entry = Request::Release {
        owner: OwnerId(1),
        class: 0,
        at: 0,
        count: 1,
        after: Vec::new(),
    };
    let (_, requests) = returned_by(&node.stamp(GROUP, vec![release_entry]).unwrap());
    assert_eq!(
        requests,
        [Request::Release {
            owner: OwnerId(1),
            class: 0,
            at: 0,
            count: 1,
            after: vec![(GROUP, 1)],
        }]
    );

    // A batch the peer's ranks refuse fails the scheduler's submission with the peer's reason.
    let refused = failure_of(&node.submit(batch(REFUSED, "decode", 2)).unwrap());
    assert!(
        refused.contains("the runner refuses this batch"),
        "{refused}"
    );

    // A batch of a phase the peer's ranks do not serve, which the group's ranks of another
    // process would, takes its number there and responds to no call.
    let passed = output_of(&node.submit(batch(3, UNSERVED, 2)).unwrap());
    assert!(passed.calls.is_empty());

    // A close the scheduler node asked for is not the loss of its peer.
    remote.close();
    drop(release);
    peer.join().unwrap();
    assert_eq!(liveness.lost(), None);
}

#[test]
fn passing_rank_waits_for_single_rank_batch_before_collective_but_not_for_another_alone_batch() {
    let log = Log::default();
    let kernels = serving();

    let (entered_tx, entered_rx) = crossbeam_channel::unbounded();
    let (release_tx, release_rx) = crossbeam_channel::unbounded();

    let mut rank0 = LoggingRunner::new("rank-0", "decode", Arc::clone(&kernels), &log);
    rank0.held = Some((vec![1, 3], entered_tx, release_rx));
    let rank1 = LoggingRunner::new("rank-1", "decode", Arc::clone(&kernels), &log);

    let (route, _, sequences) = group((vec![rank0, rank1], kernels), Vec::new());

    let alone_on = |id: u64, rank: u32| {
        let mut b = batch(id, "decode", 1);
        b.media = vec![MediaRow {
            request: RequestId(id),
            slot: 1,
            conditioning: Vec::new(),
            media: Vec::new(),
            step: 0,
            steps: 1,
            seed: 0,
            width: 64,
            height: 64,
            frames: 1,
            rounds: 1,
            unit: 0,
            rank: Some(rank),
            results: Vec::new(),
            reads: 0,
            record: None,
            call: 0,
            calls: 0,
        }];
        b
    };

    // 1. Batch 1 runs alone on rank 0 (held); batch 2 is collective. Rank 1 must pass batch 1
    //    without launching collective batch 2 until rank 0 completes batch 1.
    let sub1 = route.submit(alone_on(1, 0)).unwrap();
    let sub2 = route.submit(batch(2, "decode", 1)).unwrap();

    assert_eq!(entered_rx.recv_timeout(LONG).unwrap(), 1);
    std::thread::sleep(Duration::from_millis(40));
    assert!(
        !entries(&log)
            .iter()
            .any(|line| line.starts_with("rank-1: execute 2")),
        "rank 1 entered collective batch 2 while rank 0 was still running single-rank batch 1: {:?}",
        entries(&log)
    );

    // 2. Release batch 1; both batch 1 and collective batch 2 now complete cleanly.
    release_tx.send(()).unwrap();
    let _ = output_of(&sub1);
    let _ = output_of(&sub2);
    assert_eq!(sequences.completed(), 2);

    // 3. Two consecutive single-rank batches on DIFFERENT ranks (`3` on rank 0, `4` on rank 1)
    //    do NOT serialize: rank 1 executes batch 4 while rank 0 is still holding batch 3.
    let sub3 = route.submit(alone_on(3, 0)).unwrap();
    let sub4 = route.submit(alone_on(4, 1)).unwrap();
    assert_eq!(entered_rx.recv_timeout(LONG).unwrap(), 3);
    let deadline = Instant::now() + LONG;
    while !entries(&log)
        .iter()
        .any(|line| line.starts_with("rank-1: execute 4"))
    {
        assert!(
            Instant::now() < deadline,
            "rank 1 should run its own single-rank batch 4 concurrently with rank 0's batch 3: {:?}",
            entries(&log)
        );
        std::thread::sleep(Duration::from_millis(5));
    }
    drop(release_tx);
    let _ = output_of(&sub3);
    let _ = output_of(&sub4);
    assert_eq!(sequences.completed(), 4);
}

/// The workers a failed start spawned all end, whatever order they are dropped in: dropped
/// through [`Closing`], every queue closes before any worker is joined, so workers whose ends
/// meet one another (the members of an expert union, whose transports' releases meet) end
/// together rather than the first waiting in its join for a member whose queue stays open.
#[test]
fn a_failed_starts_workers_end_together() {
    let log = Log::default();
    let (mut runners, kernels) = ranks(2, &log);
    let meeting = Arc::new(Barrier::new(2));
    for runner in &mut runners {
        runner.meets = Some(Arc::clone(&meeting));
    }
    let (route, workers, _sequences) = group((runners, kernels), Vec::new());
    let closing = Closing::new(&workers);

    // The start's error path drops what it holds in reverse order of its making.
    let (ended, ending) = crossbeam_channel::bounded(1);
    std::thread::spawn(move || {
        drop(closing);
        drop(route);
        drop(workers);
        let _ = ended.send(());
    });
    ending
        .recv_timeout(LONG)
        .expect("a worker's end waited for a worker whose queue stayed open");
}

/// The bytes of a device test's page and the pages a held move copies: the source, which a
/// block's bytes fill, and its new place.
const PAGE_BYTES: u64 = 128 << 10;
const SOURCE: u64 = 1;
const TARGET: u64 = 5;

/// A rank's arena on GPU 0 whose stream the test holds: a runner over it issues its page work
/// through the page-work hook every step runner issues it through, on `stream`, which runs
/// nothing queued after [`HeldArena::hold`] until [`HeldArena::release`].
struct HeldArena {
    stream: platform::Stream,
    /// What the stream waits for: it runs on once the flag holds 1.
    flag: Arc<platform::DeviceAllocation>,
    /// The arena's memory, which the hooks it hands out share.
    cache: Arc<Mutex<crate::memory::pool::KvCacheMemory>>,
    /// The lease of the arena's view, from its first byte.
    base: platform::Lease,
}

impl HeldArena {
    /// An arena of eight units of the device's allocation granularity on GPU 0, laid out for
    /// one appended context of one layer, in storage the process allocates for itself.
    fn open() -> Self {
        use crate::memory::context::{ContextLayout, StateField};
        use crate::memory::pool::{CacheLayout, KvCacheConfig, KvCacheMemory};

        let device = platform::DeviceId(0);
        let stream = platform::Stream::new(device).unwrap();
        let field = |name: &str| StateField {
            name: name.to_owned(),
            dtype: DType::BF16,
            dims: vec![2, 256],
        };
        let keys =
            ContextLayout::appended_planes("kv", (0, 0), 1, vec![field("keys"), field("values")]);
        let layout = Arc::new(CacheLayout::new(&[keys], 64, DType::BF16).unwrap());
        assert_eq!(layout.appended().next().unwrap().1.align, PAGE_BYTES);
        let granularity = platform::DeviceAllocation::granularity(device).unwrap() as u64;
        let config = KvCacheConfig {
            layout,
            units: 8,
            unit_bytes: granularity,
            slots: 2,
            width: 4,
            segments: None,
            workspace_bytes: 1 << 20,
            step: Default::default(),
        };
        let cache = KvCacheMemory::open(
            config,
            (device, &[], 1),
            &crate::memory::exclusive::LocalStorage,
            &stream,
        )
        .unwrap();
        let arena = cache.view().typed(DType::U8).unwrap();
        let operand = ops::operand(&arena).unwrap();
        let base = operand
            .lease()
            .unwrap()
            .narrow(operand.ptr().address(), operand.byte_len().unwrap())
            .unwrap();

        Self {
            stream,
            flag: Arc::new(platform::DeviceAllocation::linear(device, 4).unwrap()),
            cache: Arc::new(Mutex::new(cache)),
            base,
        }
    }

    /// The page of the arena at page index `index`, as a completion names it.
    fn page(index: u64) -> Page {
        Page {
            arena: u32::from(DEVICE),
            offset: index * PAGE_BYTES,
            bytes: PAGE_BYTES,
        }
    }

    /// Fills page `index` with `byte` on a stream of its own, and waits for it.
    fn fill(&self, index: u64, byte: u8) {
        let side = platform::Stream::new(platform::DeviceId(0)).unwrap();
        let page = self.base.slice(index * PAGE_BYTES, PAGE_BYTES).unwrap();
        platform::fill_u8(&page, byte, &side)
            .unwrap()
            .wait()
            .unwrap();
    }

    /// The bytes of page `index`, once the arena's stream has run everything queued on it.
    fn read(&self, index: u64) -> Vec<u8> {
        let mut bytes = vec![0_u8; PAGE_BYTES as usize];
        self.stream.synchronize().unwrap();
        let page = self.base.slice(index * PAGE_BYTES, PAGE_BYTES).unwrap();
        platform::copy_to_host(&mut bytes, &page, &self.stream).unwrap();
        bytes
    }

    /// Holds the arena's stream: nothing queued on it from now on runs before the release.
    fn hold(&self) {
        // The fill ends before the wait is queued.
        platform::fill_u32(&self.flag.lease(), 0, &self.stream)
            .unwrap()
            .wait()
            .unwrap();
        let flag = self.flag.lease().ptr();
        self.stream
            .wait_value32(flag, 1, platform::WaitValue::Equal)
            .unwrap();
    }

    /// Releases the arena's stream from another stream, and waits until it ran what it held.
    fn release(&self) {
        let side = platform::Stream::new(platform::DeviceId(0)).unwrap();
        let flag = self.flag.lease().ptr();
        side.write_value32(flag, 1).unwrap();
        side.synchronize().unwrap();
        self.stream.synchronize().unwrap();
    }
}

/// Carries a move of page [`SOURCE`] to page [`TARGET`] with `batch`, the first batch of a
/// worker on GPU 0 over a held arena, while the device runs nothing of the arena's stream.
/// Whenever the group's `completed` word reaches the batch before the release, the source is
/// refilled on a stream of its own, as the buffer pool may then return it and a host tier's load
/// write it. Returns the batch's submission, which has ended, whether `completed` reached the
/// batch while its move was held, and the moved page's bytes.
fn carry_a_held_move(batch: Batch) -> (Submission, bool, Vec<u8>) {
    let arena = HeldArena::open();
    arena.fill(SOURCE, 0x11);
    arena.fill(TARGET, 0);

    let log = Log::default();
    let kernels = serving();
    let mut runner = LoggingRunner::new("a", "decode", Arc::clone(&kernels), &log);
    runner.page_work = Some(crate::runner::step::wiring::page_work(
        Arc::clone(&arena.cache),
        Some(arena.stream.clone()),
    ));
    let sequences = Sequences::new(GROUP, 1, Vec::new());
    let tables = BlockTables::new(GROUP, &[(DEVICE, PAGE_BYTES)], &[0; 4]);
    let worker = Worker::spawn(
        Some(platform::DeviceId(0)),
        vec![Box::new(runner)],
        Arc::clone(&kernels),
        tables,
        Arc::clone(&sequences),
        0,
    )
    .unwrap();

    // The buffer pool asks for the move; the batch carries it out on the held stream.
    let moved = Completion::Move {
        id: 7,
        page: HeldArena::page(SOURCE),
        to: runtime::Location::Page(HeldArena::page(TARGET)),
        after: Vec::new(),
    };
    returned_by(
        &worker
            .map(u32::MAX, runtime::RequestId(0), None, moved)
            .unwrap(),
    );
    arena.hold();
    let submission = worker.submit(1, batch).unwrap();

    // The device runs nothing of the move until the release: `completed` may not reach its batch
    // meanwhile. Once it does, the source is the buffer pool's to give out again.
    let deadline = Instant::now() + Duration::from_millis(500);
    let mut passed = false;
    while Instant::now() < deadline && !passed {
        passed = sequences.completed() >= 1;
        std::thread::sleep(Duration::from_millis(5));
    }
    if passed {
        arena.fill(SOURCE, 0x22);
    }

    arena.release();
    assert!(
        submission.wait_timeout(LONG).is_some(),
        "the batch did not end once its move ran"
    );
    let bytes = arena.read(TARGET);
    worker.close().unwrap();
    (submission, passed, bytes)
}

/// A batch with no rows that carries a move computes nothing on the device, and its end waits
/// for the move's copy all the same: its `Moved`, stamped with the batch, and the group's
/// `completed` word pass the batch only once the device has copied the page, so the moved page
/// holds the source's bytes whatever is written into the source after that.
#[test]
#[ignore = "requires a GPU"]
fn a_batch_with_no_rows_ends_only_once_the_move_it_carries_was_copied() {
    let mut empty = batch(1, "decode", 0);
    empty.requests.clear();

    let (submission, passed, bytes) = carry_a_held_move(empty);
    assert!(
        bytes.iter().all(|byte| *byte == 0x11),
        "the moved page holds bytes written into its source after `completed` passed the \
         move's batch"
    );
    assert!(
        !passed,
        "`completed` passed the batch before the device ran its move"
    );

    let (_, requests) = returned_by(&submission);
    let moved = Request::Moved {
        id: 7,
        ok: true,
        after: vec![(GROUP, 1)],
    };
    assert_eq!(requests, [moved]);
}

/// A batch that fails after it carried a move reports the move carried out, and its failure ends
/// the batch, only once the device has copied the page.
#[test]
#[ignore = "requires a GPU"]
fn a_failed_batch_ends_only_once_the_move_it_carries_was_copied() {
    let (submission, passed, bytes) = carry_a_held_move(batch(REFUSED, "decode", 1));
    assert!(
        bytes.iter().all(|byte| *byte == 0x11),
        "the moved page holds bytes written into its source after `completed` passed the \
         move's batch"
    );
    assert!(
        !passed,
        "`completed` passed the batch before the device ran its move"
    );
    assert!(failure_of(&submission).contains("refuses"));
}
