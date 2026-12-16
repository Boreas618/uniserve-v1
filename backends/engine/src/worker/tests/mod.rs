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
use super::{Change, Closing, Key, Replacement, Watermark, Worker, WorkerTelemetry};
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
use platform::Background;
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

/// Channel gate shared with a runner's capture instance to pause, release, or fail background
/// cold-bucket captures deterministically without sleeping.
struct ColdCaptureGate {
    entered: Sender<Bucket>,
    release: Mutex<Receiver<Result<()>>>,
}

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
    /// The time from launch to landing the runner states for each step it lands.
    step_time: Duration,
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
    /// When `true`, `prepare_resource`/`switch_resource`/`commit_resource` accept a `Change::Model`
    /// update so tests can exercise the live `Thread::prepare_runner` remodel path end-to-end.
    accept_model: bool,
    /// Optional retired handle returned by `commit_resource(Resource::Model, _)` to test
    /// off-worker drop.
    kept_model: Option<crate::runner::Retired>,
    /// Channel gate invoked in `idle_inputs` during background capture to pause, release, or fail
    /// cold-bucket captures deterministically without sleeping.
    cold_gate: Option<Arc<ColdCaptureGate>>,
    /// When `true`, `missing_buckets` reports uncaptured cold buckets and `execute` appends
    /// `(graph)` or `(eager)` to its log line based on whether the chosen bucket is installed.
    report_cold: bool,
    /// The shape a `Change::Shapes` update prepares, when the test set one: graphs of the
    /// generation's own, which the runner serves from once it switched to the shape, the graphs
    /// it replaced kept for the trial.
    shapes: Option<crate::runner::Staged<Graphs>>,
    /// The device's progress on the copies the runner issues, when the test holds it: their
    /// pending work ends only once the test opens the gate; `None` for copies that end as issued.
    copy_gate: Option<CopyGate>,
}

/// The device's progress on the copies a runner issued, which the test holds and then opens.
///
/// A copy's pending work ends once its leases returned, as a device copy's do once the device
/// ran it: the pending work of a held copy holds a lease of memory whose backing returns only once
/// the gate is open, so whoever observes the copies' end waits until then.
#[derive(Clone, Default)]
pub(super) struct CopyGate(Arc<(Mutex<bool>, std::sync::Condvar)>);

impl CopyGate {
    /// The device ran the copies.
    pub(super) fn open(&self) {
        let (opened, changed) = &*self.0;
        *lock(opened) = true;
        changed.notify_all();
    }

    /// A guard that opens the gate when it drops: a test that fails before it opened the gate
    /// still lets its workers' copy landers end.
    pub(super) fn opens_on_drop(&self) -> impl Drop {
        struct Opens(CopyGate);
        impl Drop for Opens {
            fn drop(&mut self) {
                self.0.open();
            }
        }
        Opens(self.clone())
    }

    /// Pending work over a lease whose return waits until the gate is open.
    fn pending(&self) -> platform::Event<platform::Pending, Result<()>> {
        /// The backing of the lease, released once the gate is open.
        struct Held(CopyGate);
        impl Drop for Held {
            fn drop(&mut self) {
                let (opened, changed) = &*(self.0).0;
                let mut open = lock(opened);
                while !*open {
                    open = changed.wait(open).unwrap();
                }
            }
        }

        static BYTE: u8 = 0;
        let lender = platform::Lender::keeping(Held(self.clone()));
        // SAFETY: the lease names one byte of a static, which nothing releases, and nothing
        // reads or writes it through the lease: it only holds the backing until the gate opens.
        let lease = unsafe { lender.lease_foreign(std::ptr::from_ref(&BYTE).cast_mut().cast(), 1) };
        platform::Event::pending(Ok(()), vec![lease], Vec::new())
    }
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
            step_time: Duration::ZERO,
            writes: None,
            meets: None,
            page_work: None,
            on_drop: None,
            extra_scale: false,
            accept_model: false,
            kept_model: None,
            cold_gate: None,
            report_cold: false,
            shapes: None,
            copy_gate: None,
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
        if let Some(gate) = &self.cold_gate {
            let _ = gate.entered.send(bucket.clone());
            match lock(&gate.release).recv() {
                Ok(outcome) => outcome?,
                Err(_) => return Err(Error::State("cold capture gate closed")),
            }
        }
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
            step_time: Duration::ZERO,
            writes: None,
            meets: None,
            page_work: None,
            on_drop: None,
            extra_scale: self.extra_scale,
            accept_model: self.accept_model,
            kept_model: None,
            cold_gate: self.cold_gate.clone(),
            report_cold: self.report_cold,
            shapes: None,
            copy_gate: None,
        }))
    }

    fn reshaped(&self) -> Option<(u64, &Graphs)> {
        self.shapes.as_ref()?.prepared()
    }

    fn trial_shape(&self) -> Option<u64> {
        self.shapes.as_ref()?.kept().map(|(number, _)| number)
    }

    /// The same runner over `graphs`, as [`Runner::capturer`] makes it.
    fn reshaped_capturer(&self, graphs: Graphs) -> Result<Box<dyn Forward>> {
        self.capturer(graphs)
    }

    fn missing_buckets(&self, batch: &ScheduleOutput) -> Vec<(Bucket, u64)> {
        if !self.report_cold {
            return Vec::new();
        }
        let Some(bucket) = self
            .buckets
            .iter()
            .filter(|bucket| bucket.holds(&batch.shape))
            .min()
        else {
            return Vec::new();
        };
        self.graphs
            .needs_capture(bucket)
            .map(|generation| vec![(bucket.clone(), generation)])
            .unwrap_or_default()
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
                timing: crate::batch::TimingCounters {
                    device_us: self.step_time.as_micros() as u64,
                    ..Default::default()
                },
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
        let mode = if self.report_cold {
            let chosen = self
                .buckets
                .iter()
                .filter(|bucket| bucket.holds(&batch.shape))
                .min();
            let has_graph = chosen.is_some_and(|bucket| {
                if self.graphs.served_launches(bucket).is_some() {
                    self.graphs.record_replay(bucket);
                    true
                } else {
                    false
                }
            });
            if has_graph { " (graph)" } else { " (eager)" }
        } else {
            ""
        };
        self.state(format!(
            "execute {} at generation {}{mode}{read}",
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

    fn copy(&mut self, copies: &[BlockCopy]) -> crate::runner::CopyWork {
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
        // The runner holds no device: its copies are issued on no stream, and end as issued
        // unless the test holds the device's progress on them.
        let pending = match &self.copy_gate {
            Some(gate) => gate.pending(),
            None => platform::Event::pending(Ok(()), Vec::new(), Vec::new()),
        };
        crate::runner::CopyWork::immediate(pending)
    }

    fn settle_slot(&mut self, slot: Option<u32>) -> Result<platform::Event<platform::Pending>> {
        self.state(format!("settle {slot:?}"));
        Ok(platform::Event::empty())
    }

    fn prepare_resource(
        &mut self,
        _: &platform::Background,
        number: u64,
        spec: crate::runner::PrepareConfig<'_>,
    ) -> Result<bool> {
        match spec {
            crate::runner::PrepareConfig::Model(_) => Ok(self.accept_model),
            crate::runner::PrepareConfig::Shape { kernels, .. } => match self.shapes.as_mut() {
                Some(shapes) => {
                    shapes.prepare(number, Graphs::meta(kernels, INPUTS))?;
                    Ok(true)
                }
                None => Ok(false),
            },
        }
    }

    fn switch_resource(&mut self, resource: crate::runner::Resource, number: u64) -> Result<bool> {
        match resource {
            crate::runner::Resource::Model => Ok(self.accept_model),
            crate::runner::Resource::Shape => {
                let Some(shapes) = self.shapes.as_mut() else {
                    return Ok(false);
                };
                if shapes.prepared().is_none() {
                    return Ok(false);
                }

                // The serving graphs give the generation back, and the shape's take their place.
                self.graphs.rollback(number)?;
                let graphs = &mut self.graphs;
                shapes.switch(number, |kept| {
                    std::mem::swap(graphs, kept);
                    Ok(())
                })
            }
        }
    }

    fn commit_resource(
        &mut self,
        resource: crate::runner::Resource,
        number: u64,
    ) -> Result<crate::runner::Committed> {
        match resource {
            crate::runner::Resource::Model => Ok(crate::runner::Committed::new(
                self.accept_model,
                self.kept_model.take(),
            )),
            crate::runner::Resource::Shape => {
                let committed = self
                    .shapes
                    .as_mut()
                    .and_then(|shapes| shapes.commit(number))
                    .is_some();
                Ok(crate::runner::Committed::new(committed, None))
            }
        }
    }

    fn rollback_resource(
        &mut self,
        resource: crate::runner::Resource,
        number: u64,
    ) -> Result<bool> {
        match (resource, self.shapes.as_mut()) {
            (crate::runner::Resource::Shape, Some(shapes)) => {
                let graphs = &mut self.graphs;
                shapes.rollback(
                    number,
                    |_| Ok(()),
                    || Ok(()),
                    |mut kept| {
                        std::mem::swap(graphs, &mut kept);
                        Ok(())
                    },
                )
            }
            _ => Ok(false),
        }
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
fn profiled_keys() -> std::collections::BTreeSet<ops::LaunchRecord> {
    let profiled = LoggingRunner::new(
        "profiled",
        "decode",
        Arc::new(crate::modules::kernels::meta_generation(0)),
        &Log::default(),
    );
    profiled.graphs.keys()
}

/// Generation 1, holding a kernel for every module a profile run of the test runner names.
fn serving() -> Arc<Generation> {
    let kernel = unlaunched_kernel();
    let modules = crate::runner::graphs::tests::modules(&profiled_keys(), None, &kernel);

    Arc::new(crate::modules::kernels::meta_generation(1).with_modules(modules))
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
    background: &Background,
    runners: Vec<Box<dyn Runner>>,
    kernels: &Arc<Generation>,
    watermark: &Arc<Watermark>,
    rank: usize,
    regions: &[u8],
) -> Worker {
    let mapped: Vec<(u8, u64)> = regions.iter().map(|&region| (region, UNIT)).collect();
    let tables = PageTable::new(watermark.group(), &mapped, &[0; 4]);
    Worker::spawn(
        background,
        None,
        runners,
        Arc::clone(kernels),
        tables,
        Arc::clone(watermark),
        rank,
        WorkerTelemetry::default(),
    )
    .unwrap()
}

/// A worker with no device, the one rank of group `GROUP`, over one runner per name, the
/// `index`-th serving `FUNCTIONS[index]`, with the generation they serve.
fn worker(background: &Background, names: &[&'static str], log: &Log) -> (Worker, Arc<Generation>) {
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
    let worker = spawn(
        background,
        runners,
        &kernels,
        &watermark,
        0,
        &[DEVICE, HOST],
    );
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
            Box::new(move |_, _, _| {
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
        .call("reading the generations the runners serve", |_, runners| {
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
    platform::background::run(platform::Admission::Immediate, |background| {
        let log = Log::default();
        let (worker, _) = worker(background, &["a"], &log);

        let (release, held) = hold(&worker);
        let before = Instant::now();
        let first = worker.submit(1, batch(1, "decode", 2)).unwrap();
        let submitted = Instant::now();
        let control = worker
            .control(
                "recomputing what the runners derive from their weights",
                Box::new(|_, _, runners| {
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
    })
}

/// A worker of one rank over one runner `a` whose steps are in flight across two turns, the
/// group's sequences, and the runner's launches with what lands each.
fn in_flight(
    background: &Background,
    log: &Log,
) -> (Worker, Arc<Watermark>, Receiver<(u64, Waker)>) {
    let kernels = serving();
    let (launches, launched) = crossbeam_channel::unbounded();
    let mut runner = LoggingRunner::new("a", "decode", Arc::clone(&kernels), log);
    runner.in_flight = Some(launches);

    let watermark = Watermark::new(GROUP, 1, Vec::new());
    let worker = spawn(
        background,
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
    platform::background::run(platform::Admission::Immediate, |background| {
        let log = Log::default();
        let (worker, sequences, launched) = in_flight(background, &log);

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
    })
}

/// The worker states its steps in flight to the driver gate ([`platform::step_slack`]): a
/// background driver call of another thread stays out while the device computes a step whose
/// shape the worker has measured, and enters once the step ended.
#[test]
fn a_background_driver_call_stays_out_while_a_measured_step_is_in_flight() {
    platform::background::run(platform::Admission::Immediate, |background| {
        let log = Log::default();
        let kernels = serving();
        let (launches, launched) = crossbeam_channel::unbounded();
        let mut runner = LoggingRunner::new("a", "decode", Arc::clone(&kernels), &log);
        runner.in_flight = Some(launches);
        runner.step_time = Duration::from_secs(2);
        let watermark = Watermark::new(GROUP, 1, Vec::new());
        let worker = spawn(
            background,
            vec![Box::new(runner)],
            &kernels,
            &watermark,
            0,
            &[DEVICE, HOST],
        );

        // The first batch's landing measures its shape's time from launch to landing.
        let first = worker.submit(1, batch(1, "decode", 2)).unwrap();
        let (_, land_first) = launched.recv_timeout(LONG).unwrap();
        land_first();
        output_of(&first);

        // The second batch, of the same shape, is in flight, and the worker has stated it.
        let second = worker.submit(2, batch(2, "decode", 2)).unwrap();
        let (_, land_second) = launched.recv_timeout(LONG).unwrap();
        std::thread::sleep(Duration::from_millis(100));

        let (entered_tx, entered) = crossbeam_channel::bounded(1);
        // A background thread whose driver calls yield to the steps in flight.
        let admission = platform::Admission::Slack(platform::step_slack::StepSlack::new());
        platform::background::spawn(std::thread::Builder::new(), admission, move |background| {
            let _gate = platform::driver_gate::enter_driver_op(background, "test_background_call");
            let _ = entered_tx.send(());
        })
        .unwrap();
        assert!(entered.recv_timeout(Duration::from_millis(300)).is_err());

        // The step ends with nothing behind it: the call enters.
        land_second();
        output_of(&second);
        entered.recv_timeout(LONG).unwrap();

        worker.close().unwrap();
    })
}

#[test]
fn a_step_that_fails_as_it_lands_fails_its_batch_and_the_one_behind_it_ends() {
    platform::background::run(platform::Admission::Immediate, |background| {
        let log = Log::default();
        let (worker, sequences, launched) = in_flight(background, &log);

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
    })
}

/// A step whose device work never completes stays in flight once the worker went on from it, to
/// other jobs or to none: the watchdog reports it with its batch when it reaches the stall bound,
/// as it reports a job the worker stopped inside.
#[test]
fn a_step_whose_completion_never_arrives_is_reported_past_the_stall_bound() {
    platform::background::run(platform::Admission::Immediate, |background| {
        let log = Log::default();
        let (worker, sequences, launched) = in_flight(background, &log);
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
            performing.contains("batch 7")
                && performing.contains("waiting for the work it started"),
            "{performing}"
        );
        assert!(stuck.status().is_none());
        assert_eq!(sequences.completed(), 0);

        // The control thread looks when the step reaches the stall bound and reports it then, once.
        let timeout = Duration::from_secs(30);
        let mut watchdog = Watchdog::new(Some(timeout)).unwrap();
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
    })
}

#[test]
fn a_waiter_on_a_submission_is_woken_by_its_completion() {
    platform::background::run(platform::Admission::Immediate, |background| {
        let log = Log::default();
        let (worker, _) = worker(background, &["a"], &log);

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
    })
}

#[test]
fn a_batch_goes_to_the_runner_of_its_phase_and_one_no_runner_serves_is_refused() {
    platform::background::run(platform::Admission::Immediate, |background| {
        let log = Log::default();
        let (worker, _) = worker(background, &["a", "b"], &log);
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
    })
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
    platform::background::run(platform::Admission::Immediate, |background| {
        let log = Log::default();
        let (worker, _) = worker(background, &["a", "b"], &log);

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
            .call("reading the captured buckets", |_, runners| {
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
    })
}

#[test]
fn a_generation_is_prepared_switched_to_and_committed_on_every_runner_between_batches() {
    platform::background::run(platform::Admission::Immediate, |background| {
        let log = Log::default();
        let (worker, kernels) = worker(background, &["a", "b"], &log);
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
    })
}

/// A generation's buckets become ready in the order the capture thread takes them, each once
/// the worker installed its capture, and a bucket switches ahead of the others only once it is
/// ready.
#[test]
fn buckets_become_ready_in_order_and_switch_ahead_of_the_others() {
    platform::background::run(platform::Admission::Immediate, |background| {
        let log = Log::default();
        let (worker, kernels) = worker(background, &["a"], &log);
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
    })
}

#[test]
fn a_generation_is_rolled_back_prepared_or_on_trial() {
    platform::background::run(platform::Admission::Immediate, |background| {
        let log = Log::default();
        let (worker, kernels) = worker(background, &["a", "b"], &log);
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
    })
}

/// A generation a runner computes in a shape of its own that is rolled back on trial ends on the
/// capture thread with it: the runner serves the generation it kept again, and no bucket of the
/// shape is captured after the rollback.
#[test]
fn a_shape_rolled_back_on_trial_captures_no_further_bucket() {
    platform::background::run(platform::Admission::Immediate, |background| {
        let log = Log::default();
        let kernels = serving();
        let mut runner = LoggingRunner::new("a", "decode", Arc::clone(&kernels), &log);
        runner.buckets = [16, 8, 4, 2, 1]
            .into_iter()
            .map(|rows| Bucket::decode(rows, true))
            .collect();
        runner.shapes = Some(crate::runner::Staged::new("shape"));

        // One bucket was replayed: it is the shape's first group, and the others follow it.
        let replayed = Bucket::decode(2, true);
        let graph = runner
            .graphs
            .capture(background, &runner, &replayed, &kernels)
            .unwrap();
        runner
            .graphs
            .install_on_demand(&replayed, 1, graph)
            .unwrap();
        runner.graphs.record_replay(&replayed);

        // Every capture of the runner waits for the test's release from here on.
        let (entered, captures) = crossbeam_channel::unbounded::<Bucket>();
        let (release, released) = crossbeam_channel::unbounded::<Result<()>>();
        runner.cold_gate = Some(Arc::new(ColdCaptureGate {
            entered,
            release: Mutex::new(released),
        }));
        let watermark = Watermark::new(GROUP, 1, Vec::new());
        let worker = spawn(
            background,
            vec![Box::new(runner)],
            &kernels,
            &watermark,
            0,
            &[DEVICE, HOST],
        );
        // The gate's ends go before the worker does, so a capture that waits for its release ends
        // with the test however it ends.
        let (captures, release) = (captures, release);

        // The generation's options shape the runner otherwise: it prepares a shape of its own, whose
        // every bucket is handed to the capture thread.
        let stated = testkit::serving::launch().engine_config.graph_options();
        let options = crate::runner::GraphOptions {
            buckets: crate::runner::buckets::Buckets::new(Vec::new()),
            candidates: stated.max_logprobs,
            drafts: stated.num_speculative_tokens,
            rejection_sampling: (
                stated.rejection_sample_method,
                stated.draft_sample_method,
                stated.synthetic_acceptance_length,
            ),
            drafter: None,
            package: stated.package.clone(),
            builtins: Arc::clone(&stated.builtins),
        };
        let reshape = Arc::new(super::Reshape {
            options,
            model: None,
            regions: vec![(None, 0, 0, 0)],
            pages: vec![Mutex::new(None)],
            private: vec![Mutex::new(None)],
            profiles: vec![None],
            force_replan: false,
            recapture: false,
        });
        output_of(
            &worker
                .prepare(
                    replacing(&kernels, 2, "elementwise_binary"),
                    Change::Shapes(reshape),
                )
                .unwrap(),
        );
        let (order, foreground) = worker.foreground(2).unwrap();
        assert!(
            order.len() >= foreground + 2,
            "the shape captures buckets beyond its first group: {order:?}, {foreground} first"
        );

        // The first group is captured, and the worker switches to the shape: the trial begins while
        // the capture thread holds the next bucket.
        for _ in 0..foreground {
            captures.recv_timeout(LONG).unwrap();
            release.send(Ok(())).unwrap();
        }
        output_of(&worker.ready(2, Some(order[..foreground].to_vec())));
        output_of(&worker.switch(2).unwrap());
        assert_eq!(generations(&worker), [2]);
        captures.recv_timeout(LONG).unwrap();

        // The rollback ends the generation's captures: the one in flight ends, and none follows.
        let rolled = worker.rollback(2).unwrap();
        release.send(Ok(())).unwrap();
        output_of(&rolled);
        assert_eq!(generations(&worker), [1]);
        assert!(captures.recv_timeout(Duration::from_millis(200)).is_err());
    })
}

/// A switch taken before the capture thread gave back any bucket serves the generation on every
/// runner, the buckets still captured held on the kept one; their captures are installed during
/// the trial, which then commits, or rolls every runner back.
#[test]
fn a_switch_before_every_capture_was_installed_holds_the_buckets_still_captured() {
    platform::background::run(platform::Admission::Immediate, |background| {
        let log = Log::default();
        let (worker, kernels) = worker(background, &["a", "b"], &log);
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
                    Arc::new(crate::modules::kernels::meta_generation(4)),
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
    })
}

/// A generation that keeps every graph (a policy's, which replaces no kernel) captures nothing:
/// the capture thread examines each bucket beside the batches the worker serves.
#[test]
fn a_preparation_that_keeps_every_graph_captures_nothing() {
    platform::background::run(platform::Admission::Immediate, |background| {
        let log = Log::default();
        let (worker, kernels) = worker(background, &["a", "b"], &log);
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
    })
}

#[test]
fn a_failed_job_states_the_work_in_flight_and_the_jobs_behind_it_run() {
    platform::background::run(platform::Admission::Immediate, |background| {
        let log = Log::default();
        let (worker, _) = worker(background, &["a"], &log);

        let (release, held) = hold(&worker);
        let refused = worker.submit(1, batch(REFUSED, "decode", 2)).unwrap();
        let broken = worker
            .fence(
                "giving the cache's segments back",
                Box::new(|_, _| Err(Error::Resource("the storage refused"))),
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
    })
}

#[test]
fn the_watchdog_reads_the_job_in_flight_longest_with_its_batch() {
    platform::background::run(platform::Admission::Immediate, |background| {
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
            background,
            vec![Box::new(runner)],
            &kernels,
            &watermark,
            0,
            &[DEVICE, HOST],
        );
        let (second, _) = worker(background, &["b"], &log);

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
        let mut watchdog = Watchdog::new(Some(timeout)).unwrap();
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
    })
}

/// A batch whose work runs on another thread (a step its runner's lander lands) takes its place
/// again by its submission once that work ended: its settling turn comes before every job
/// submitted after it, and after those submitted before it.
#[test]
fn a_resumed_batch_settles_before_the_jobs_submitted_after_it() {
    platform::background::run(platform::Admission::Immediate, |background| {
        let queue = super::queue::Queue::new(vec!["decode".to_owned()]);
        let execute = |id: u64| super::Job::Execute {
            batch: Arc::new(batch(id, "decode", 2)),
            sequence: Some(id),
            tables: 0,
            guard: None,
            prepare: None,
        };
        let taken = |queue: &super::queue::Queue| match queue
            .next(background, super::queue::Progress::default())
            .map(|(entry, _)| entry.job)
        {
            Some(super::Job::Execute { batch, .. }) => batch.id.0,
            _ => panic!("the queue held no batch"),
        };

        let _first = queue.submit(execute(1)).unwrap();
        let _before = queue.submit(execute(2)).unwrap();
        let entry = queue
            .next(background, super::queue::Progress::default())
            .unwrap()
            .0;
        queue.park(super::queue::ParkKey::Batch(1), entry);
        // ScheduleOutput 2 was submitted after batch 1 and is taken while batch 1's work runs.
        assert_eq!(taken(&queue), 2);

        let _after = queue.submit(execute(3)).unwrap();
        queue.resume(super::queue::ParkKey::Batch(1));
        assert_eq!(taken(&queue), 1, "the settling turn waits for no later job");
        assert_eq!(taken(&queue), 3);
    })
}

#[test]
fn a_closed_queue_cancels_its_queued_jobs_and_takes_no_other() {
    platform::background::run(platform::Admission::Immediate, |background| {
        let log = Log::default();
        let (worker, _) = worker(background, &["a"], &log);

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
    })
}

#[test]
fn retarget_map_accepts_consistent_module_swap_and_rejects_partial_or_fingerprint_mismatch() {
    let old_key = builder::Key::parse(&"1".repeat(64)).unwrap();
    let new_key = builder::Key::parse(&"2".repeat(64)).unwrap();
    let other_key = builder::Key::parse(&"3".repeat(64)).unwrap();
    let entry =
        |key: &builder::Key| ops::LaunchKey::registered("builtin/rms", "id", vec![key.clone()]);

    let kept = super::Launches {
        table: vec![
            ops::LaunchRecord::new("rms_norm", entry(&old_key), ""),
            ops::LaunchRecord::new("gemm", entry(&other_key), ""),
            ops::LaunchRecord::new("rms_norm", entry(&old_key), ""),
        ],
        prints: vec![11, 22, 33],
        copies: Vec::new(),
    };
    let swapped = super::Launches {
        table: vec![
            ops::LaunchRecord::new("rms_norm", entry(&new_key), ""),
            ops::LaunchRecord::new("gemm", entry(&other_key), ""),
            ops::LaunchRecord::new("rms_norm", entry(&new_key), ""),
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
            ops::LaunchRecord::new("rms_norm", entry(&new_key), ""),
            ops::LaunchRecord::new("gemm", entry(&other_key), ""),
            ops::LaunchRecord::new("rms_norm", entry(&old_key), ""),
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
    platform::background::run(platform::Admission::Immediate, |background| {
        use std::sync::atomic::AtomicUsize;

        let log = Log::default();
        let base_kernels = serving();
        let stashed_kernels = replacing(&base_kernels, 2, "elementwise_binary");
        let stashed_during_drop = Arc::new(AtomicUsize::new(usize::MAX));
        let observed = Arc::clone(&stashed_during_drop);
        let watched = Arc::clone(&stashed_kernels);

        // Capture both test graphs on a temporary runner so the serving runner's `preparing` context
        // does not retain extra `Arc<Generation>` references to `stashed_kernels` or `closed_kernels`.
        let capture_runner =
            LoggingRunner::new("capture", "decode", Arc::clone(&base_kernels), &log);
        let stashed_graph = capture_runner
            .graphs
            .capture(
                background,
                &capture_runner,
                &Bucket::decode(2, true),
                &stashed_kernels,
            )
            .unwrap();
        let closed_kernels = replacing(&base_kernels, 3, "elementwise_binary");
        let closed_graph = capture_runner
            .graphs
            .capture(
                background,
                &capture_runner,
                &Bucket::decode(4, true),
                &closed_kernels,
            )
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
            background,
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
        shared_readiness.begin_with_preplans(2, vec![(0, bucket.clone())], 1, 1, false);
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
    })
}

#[test]
fn cold_warmup_captures_active_decode_tiers_and_prepares_without_cold_storm() {
    platform::background::run(platform::Admission::Immediate, |background| {
        use crate::runner::buckets::WarmupProfile;

        let log = Log::default();
        let kernels = serving();
        let mut runner = LoggingRunner::new("cold", "decode", Arc::clone(&kernels), &log);
        // 5 greedy decode buckets (warmed synchronously under Cold) + 5 sampled decode buckets
        // (left uncaptured until demanded by traffic).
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
        let worker = spawn(
            background,
            vec![Box::new(runner)],
            &kernels,
            &watermark,
            0,
            &[DEVICE],
        );

        // Foreground warm-up captures only the 5 greedy decode buckets.
        output_of(&worker.warm_up(WarmupProfile::Cold).unwrap());
        let warmed = captures(&log);
        assert_eq!(warmed.len(), 5, "{warmed:?}");
        assert!(
            warmed.iter().all(|entry| entry.contains("decode_greedy")),
            "cold startup must not capture sampled buckets: {warmed:?}"
        );
        lock(&log).clear();

        // Generation 2 prepares only the captured active working set without pulling in uncaptured
        // sampled buckets.
        output_of(
            &worker
                .prepare(
                    replacing(&kernels, 2, "elementwise_binary"),
                    Change::Kernels,
                )
                .unwrap(),
        );
        let (order, _) = worker
            .order(2)
            .expect("prepared generation records its bucket order");
        assert_eq!(order.len(), 5);
        assert!(
            order.iter().all(|(_, bucket)| bucket.mode.is_greedy()),
            "prepare must examine only captured greedy buckets: {order:?}"
        );
        output_of(&worker.ready(2, None));
        let prepared = captures(&log);
        assert!(!prepared.is_empty());
        assert!(
            prepared.iter().all(|entry| entry.contains("decode_greedy")),
            "prepare must never capture uncaptured sampled buckets: {prepared:?}"
        );
    })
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
    platform::background::run(platform::Admission::Immediate, |background| {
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
        let scope = ops::SourceScope::new();
        let _scope = scope.enter();
        let package_model = crate::package::load_with_format(
            background,
            (builtins, Some(&deployment)),
            "TestkitPlannedMedia",
            (
                (&checkpoint, &proto::config::LoadConfig::default()),
                hlse::mesh::DeviceMesh::WHOLE,
                (&blocks, &[]),
                (&ops::family::ExpertOrder::new(), 0),
            ),
            &loader,
            &[],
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
                .capture(background, &runner, &Bucket::decode(8, true), kernels)
                .unwrap();
            runner
                .graphs
                .install_on_demand(&Bucket::decode(8, true), 1, g8)
                .unwrap();

            Worker::spawn(
                background,
                None,
                vec![Box::new(runner)],
                Arc::clone(kernels),
                PageTable::new(GROUP, &[(DEVICE, UNIT)], &[0; 4]),
                Watermark::new(GROUP, 1, Vec::new()),
                0,
                WorkerTelemetry::default(),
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
                .call(
                    "on-demand capture under gen 1",
                    move |background, runners| {
                        let runner = &runners[0];
                        let graph = runner
                            .graphs()
                            .capture(background, &**runner, &bucket, &k1)?;
                        runner.graphs().install_on_demand(&bucket, 1, graph)?;
                        Ok(())
                    },
                )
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
                .call("read served launches", move |_, runners| {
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
                .call("check decode/4 remains cold", |_, runners| {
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
    })
}

#[test]
fn failed_switch_rolls_back_earlier_runners_without_splitting_generation() {
    platform::background::run(platform::Admission::Immediate, |background| {
        let log = Log::default();
        let (worker, kernels) = worker(background, &["a", "b"], &log);
        let gen2 = replacing(&kernels, 2, "elementwise_binary");

        output_of(&worker.prepare(Arc::clone(&gen2), Change::Kernels).unwrap());
        output_of(&worker.ready(2, None));

        // Roll back generation 2 on runner 1 alone so runner 0 is ready while runner 1 cannot switch.
        output_of(
            &worker
                .control(
                    "rollback-runner-1",
                    Box::new(|_, _, runners| runners[1].graphs().rollback(2)),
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
    })
}

#[test]
fn commit_drops_replaced_model_off_worker_without_stalling_batches() {
    platform::background::run(platform::Admission::Immediate, |background| {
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
        runner.kept_model = Some(crate::runner::Retired::on_drop(move || {
            let _ = HeldModelDrop {
                entered: drop_entered_tx,
                release: drop_release_rx,
            };
        }));

        let worker = Worker::spawn(
            background,
            None,
            vec![Box::new(runner)],
            Arc::clone(&kernels),
            PageTable::new(GROUP, &[(DEVICE, UNIT)], &[0; 4]),
            Watermark::new(GROUP, 1, Vec::new()),
            0,
            WorkerTelemetry::default(),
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
    })
}

#[test]
fn unchanged_model_switch_preserves_unused_serving_graphs() {
    platform::background::run(platform::Admission::Immediate, |background| {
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
        let scope = ops::SourceScope::new();
        let _scope = scope.enter();
        let package_model = crate::package::load_with_format(
            background,
            (builtins, Some(&deployment)),
            "TestkitPlannedMedia",
            (
                (&checkpoint, &proto::config::LoadConfig::default()),
                hlse::mesh::DeviceMesh::WHOLE,
                (&blocks, &[]),
                (&ops::family::ExpertOrder::new(), 0),
            ),
            &loader,
            &[],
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
            let graph = runner
                .graphs
                .capture(background, &runner, &bucket, &gen1)
                .unwrap();
            runner.graphs.install_on_demand(&bucket, 1, graph).unwrap();
        }
        let worker = Worker::spawn(
            background,
            None,
            vec![Box::new(runner)],
            Arc::clone(&gen1),
            PageTable::new(GROUP, &[(DEVICE, UNIT)], &[0; 4]),
            Watermark::new(GROUP, 1, Vec::new()),
            0,
            WorkerTelemetry::default(),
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
                .call("check unchanged bucket stays hot", move |_, runners| {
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
    })
}

#[test]
fn queue_in_flight_tracks_oldest_wait_free_and_disjoint_park_keys() {
    platform::background::run(platform::Admission::Immediate, |background| {
        use super::queue::{ParkKey, Queue};

        let queue = Queue::new(vec!["decode".to_owned()]);
        assert_eq!(queue.in_flight(), None);

        let _sub1 = queue
            .submit(super::Job::Execute {
                batch: Arc::new(batch(10, "decode", 2)),
                sequence: Some(1),
                tables: 0,
                guard: None,
                prepare: None,
            })
            .unwrap();
        let _sub2 = queue
            .submit(super::Job::Stamp {
                position: 1,
                after: 0,
                requests: Vec::new(),
            })
            .unwrap();

        // Take batch 10 and park it under `ParkKey::Batch(1)`.
        let entry1 = queue
            .next(background, super::queue::Progress::default())
            .unwrap()
            .0;
        let (since1, batch1) = queue.in_flight().expect("batch 10 in flight");
        assert_eq!(batch1, Some(crate::batch::BatchId(10)));
        queue.park(ParkKey::Batch(1), entry1);
        assert_eq!(
            queue.in_flight(),
            Some((since1, Some(crate::batch::BatchId(10)))),
            "parked batch stays oldest in-flight"
        );

        // Take the stamp and park it under `ParkKey::Stamp(1)` (same numeric id as `Batch(1)`).
        let entry2 = queue
            .next(background, super::queue::Progress::default())
            .unwrap()
            .0;
        assert_eq!(
            queue.in_flight(),
            Some((since1, Some(crate::batch::BatchId(10)))),
            "older parked batch remains oldest while newer stamp runs"
        );
        queue.park(ParkKey::Stamp(1), entry2);

        // Resuming `Stamp(1)` must NOT resume `Batch(1)`.
        queue.resume(ParkKey::Stamp(1));
        let resumed_stamp = queue
            .next(background, super::queue::Progress::default())
            .unwrap()
            .0;
        assert!(matches!(resumed_stamp.job, super::Job::Stamp { .. }));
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
        let resumed_batch = queue
            .next(background, super::queue::Progress::default())
            .unwrap()
            .0;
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
    })
}

type ColdGate = (Receiver<Bucket>, Sender<Result<()>>);

/// Builds a `LoggingRunner` whose `decode/2` bucket is warm and whose wider buckets (`decode/4`,
/// `decode/8`) start cold, wired to a channel-controlled capture gate.
fn cold_runner(
    background: &Background,
    name: &'static str,
    kernels: &Arc<Generation>,
    log: &Log,
) -> (LoggingRunner, ColdGate) {
    let mut runner = LoggingRunner::new(name, "decode", Arc::clone(kernels), log);
    let warm = Bucket::decode(2, true);
    let graph = runner
        .graphs
        .capture(background, &runner, &warm, kernels)
        .unwrap();
    runner.graphs.install_on_demand(&warm, 1, graph).unwrap();
    lock(log).clear();

    let (entered_tx, entered_rx) = crossbeam_channel::unbounded::<Bucket>();
    let (release_tx, release_rx) = crossbeam_channel::unbounded::<Result<()>>();
    runner.cold_gate = Some(Arc::new(ColdCaptureGate {
        entered: entered_tx,
        release: Mutex::new(release_rx),
    }));
    runner.report_cold = true;
    (runner, (entered_rx, release_tx))
}

#[test]
fn cold_bucket_runs_nonblocking_eager_while_capture_paused_deduplicates_and_switches_to_graph() {
    platform::background::run(platform::Admission::Immediate, |background| {
        let log = Log::default();
        let kernels = serving();
        let (runner, (entered_rx, release_tx)) = cold_runner(background, "rank-0", &kernels, &log);
        let watermark = Watermark::new(GROUP, 1, Vec::new());
        let worker = spawn(
            background,
            vec![Box::new(runner)],
            &kernels,
            &watermark,
            0,
            &[DEVICE, HOST],
        );
        let cold = Bucket::decode(8, true);

        // Register readiness waiter before releasing capture so direct `Job::InstallCold` enqueueing
        // happens strictly before this waiter settles.
        let cold_ready = worker.wait_cold_ready(1, (0, cold.clone()));

        // Four live batches hitting the cold `decode/8` bucket while background capture is paused on
        // `cold_gate` must all complete immediately via eager without blocking the worker thread.
        for id in 1..=4_u64 {
            output_of(&worker.submit(id, batch(id, "decode", 6)).unwrap());
        }
        assert_eq!(
            entered_rx.recv_timeout(LONG).expect("cold capture started"),
            cold
        );
        assert!(
            entered_rx.try_recv().is_err(),
            "repeated cold hits must deduplicate to a single background capture"
        );

        // Release the single paused background capture, wait for readiness + FIFO worker fence so
        // `Job::InstallCold` has installed the graph, and verify batch 5 switches to graph replay.
        release_tx.send(Ok(())).unwrap();
        output_of(&cold_ready);
        output_of(
            &worker
                .control("fence install", Box::new(|_, _, _| Ok(())))
                .unwrap(),
        );
        output_of(&worker.submit(5, batch(5, "decode", 6)).unwrap());

        let recorded = entries(&log);
        let captures: Vec<&String> = recorded
            .iter()
            .filter(|entry| entry.contains("capture "))
            .collect();
        assert_eq!(
            captures.len(),
            1,
            "cold bucket must be captured exactly once, got {recorded:?}"
        );
        for id in 1..=4_u64 {
            assert!(
                recorded
                    .iter()
                    .any(|entry| entry == &format!("rank-0: execute {id} at generation 1 (eager)")),
                "batch {id} must run eager while cold capture is paused: {recorded:?}"
            );
        }
        assert!(
            recorded
                .iter()
                .any(|entry| entry == "rank-0: execute 5 at generation 1 (graph)"),
            "batch 5 must replay the installed cold graph: {recorded:?}"
        );
        worker.close().unwrap();
    })
}

#[test]
fn cold_capture_failure_degrades_cleanly_to_eager_without_poisoning_or_retry_storm() {
    platform::background::run(platform::Admission::Immediate, |background| {
        let log = Log::default();
        let kernels = serving();
        let (runner, (entered_rx, release_tx)) = cold_runner(background, "rank-0", &kernels, &log);
        let watermark = Watermark::new(GROUP, 1, Vec::new());
        let worker = spawn(
            background,
            vec![Box::new(runner)],
            &kernels,
            &watermark,
            0,
            &[DEVICE, HOST],
        );
        let cold = Bucket::decode(8, true);
        let cold_ready = worker.wait_cold_ready(1, (0, cold.clone()));

        // Trigger cold capture and fail it deterministically on the background thread.
        output_of(&worker.submit(1, batch(1, "decode", 6)).unwrap());
        assert_eq!(
            entered_rx.recv_timeout(LONG).expect("cold capture started"),
            cold
        );
        release_tx
            .send(Err(Error::Invalid("synthetic cold capture OOM".into())))
            .unwrap();
        assert!(
            failure_of(&cold_ready).contains("synthetic cold capture OOM"),
            "cold readiness must surface the background capture failure"
        );

        // Subsequent hits on the failed cold bucket continue serving eagerly with zero retry storm,
        // while already-warm buckets continue replaying graphs unpoisoned.
        for id in 2..=4_u64 {
            output_of(&worker.submit(id, batch(id, "decode", 6)).unwrap());
        }
        assert!(
            entered_rx.try_recv().is_err(),
            "failed cold bucket must not retry-thrash within the same generation"
        );
        output_of(&worker.submit(5, batch(5, "decode", 2)).unwrap());

        let recorded = entries(&log);
        for id in 1..=4_u64 {
            assert!(
                recorded
                    .iter()
                    .any(|entry| entry == &format!("rank-0: execute {id} at generation 1 (eager)")),
                "batch {id} must run eager cleanly after cold failure: {recorded:?}"
            );
        }
        assert!(
            recorded
                .iter()
                .any(|entry| entry == "rank-0: execute 5 at generation 1 (graph)"),
            "warm decode/2 must stay hot and unpoisoned: {recorded:?}"
        );

        // A subsequent generation update must still succeed cleanly without poisoning.
        let gen2 = replacing(&kernels, 2, "scaled");
        output_of(&worker.prepare(Arc::clone(&gen2), Change::Kernels).unwrap());
        // Release any gen-2 background capture (only warm `decode/2` is held for gen 1).
        let gate_done = std::thread::spawn(move || {
            while entered_rx.recv().is_ok() {
                if release_tx.send(Ok(())).is_err() {
                    break;
                }
            }
        });
        output_of(&worker.ready(2, None));
        output_of(&worker.switch(2).unwrap());
        output_of(&worker.commit(2).unwrap());
        worker.close().unwrap();
        gate_done.join().unwrap();
    })
}

#[test]
fn cold_capture_cancelled_by_prepare_and_shutdown_drops_stashed_graphs_cleanly() {
    platform::background::run(platform::Admission::Immediate, |background| {
        // Part A: `prepare(gen 2)` cancels an in-flight gen-1 cold capture so it never installs stale.
        {
            let log = Log::default();
            let kernels = serving();
            let (runner, (entered_rx, release_tx)) =
                cold_runner(background, "rank-0", &kernels, &log);
            let watermark = Watermark::new(GROUP, 1, Vec::new());
            let worker = spawn(
                background,
                vec![Box::new(runner)],
                &kernels,
                &watermark,
                0,
                &[DEVICE, HOST],
            );
            let cold = Bucket::decode(8, true);
            let cold_ready = worker.wait_cold_ready(1, (0, cold.clone()));

            output_of(&worker.submit(1, batch(1, "decode", 6)).unwrap());
            assert_eq!(
                entered_rx.recv_timeout(LONG).expect("cold capture started"),
                cold
            );

            let gen2 = replacing(&kernels, 2, "scaled");
            output_of(&worker.prepare(Arc::clone(&gen2), Change::Kernels).unwrap());
            assert!(
                matches!(cold_ready.wait_timeout(LONG), Some(Status::Cancelled)),
                "prepare(gen 2) must cancel pending gen-1 cold capture readiness"
            );

            // Unblock the in-flight gen-1 capture and verify it is discarded rather than installed.
            release_tx.send(Ok(())).unwrap();
            output_of(
                &worker
                    .control("fence after cancel", Box::new(|_, _, _| Ok(())))
                    .unwrap(),
            );
            let cold_check = cold.clone();
            let has_stale = worker
                .call(
                    "check stale cold graph was not installed",
                    move |_, runners| {
                        let graphs = runners[0].graphs();
                        graphs.stamp(1);
                        Ok(graphs.served_launches(&cold_check).is_some())
                    },
                )
                .unwrap();
            assert!(
                !has_stale,
                "cancelled gen-1 cold capture must never install into serving graphs"
            );
            drop(release_tx);
            worker.close().unwrap();
        }

        // Part B: Stashed cold graphs waiting for staged cross-node install drop cleanly on shutdown.
        {
            let log = Log::default();
            let kernels = serving();
            let (runner, (entered_rx, release_tx)) =
                cold_runner(background, "staged", &kernels, &log);
            let watermark = Watermark::new(GROUP, 1, Vec::new());
            let worker = spawn(
                background,
                vec![Box::new(runner)],
                &kernels,
                &watermark,
                0,
                &[DEVICE, HOST],
            );
            worker.enable_staged_cold_install();
            let cold = Bucket::decode(8, true);
            let cold_ready = worker.wait_cold_ready(1, (0, cold.clone()));

            output_of(&worker.submit(1, batch(1, "decode", 6)).unwrap());
            assert_eq!(
                entered_rx
                    .recv_timeout(LONG)
                    .expect("staged capture started"),
                cold
            );
            release_tx.send(Ok(())).unwrap();
            output_of(&cold_ready);

            // Because staged install is enabled, the graph must remain stashed (not yet installed).
            let cold_check = cold.clone();
            let installed = worker
                .call("verify cold graph remains stashed", move |_, runners| {
                    let graphs = runners[0].graphs();
                    graphs.stamp(1);
                    Ok(graphs.served_launches(&cold_check).is_some())
                })
                .unwrap();
            assert!(
                !installed,
                "staged cold graph must remain stashed until ordered InstallCold"
            );
            // Closing must drop stashed cold handles cleanly without hanging or leaking.
            worker.close().unwrap();
        }
    })
}

#[test]
fn multi_node_route_stages_cold_graph_and_installs_atomically_across_leader_and_peer() {
    platform::background::run(platform::Admission::Immediate, |background| {
        let log = Log::default();
        let kernels = serving();
        let listener = service::Listener::bind(&"127.0.0.1:0".parse().unwrap()).unwrap();
        let address = listener.endpoint().to_string();

        let (peer_runner, (peer_entered, peer_release)) =
            cold_runner(background, "peer", &kernels, &log);
        let (close_peer, peer_closed) = crossbeam_channel::bounded::<()>(1);
        let peer_kernels = Arc::clone(&kernels);
        let peer_thread = platform::background::spawn(
            std::thread::Builder::new(),
            platform::Admission::Immediate,
            move |background| {
                let channel = register(&address, 0, 17, LONG).unwrap();
                let peer_wm = Watermark::new(GROUP, 1, Vec::new());
                let peer_worker = Arc::new(spawn(
                    background,
                    vec![Box::new(peer_runner)],
                    &peer_kernels,
                    &peer_wm,
                    0,
                    &[DEVICE, HOST],
                ));
                let peer_route =
                    Route::new(vec![peer_wm], vec![Arc::clone(&peer_worker)], Vec::new()).unwrap();
                let liveness = Liveness::new(Arc::new(|| {}));
                let upstream =
                    Upstream::serve_jobs(channel, Arc::new(peer_route), liveness).unwrap();
                let _ = peer_closed.recv();
                upstream.close();
                peer_worker.close_queue();
                drop(peer_worker);
            },
        )
        .unwrap();

        let (rank, channel) = accept(&listener, 1, 17, LONG).unwrap().pop().unwrap();
        let liveness = Liveness::new(Arc::new(|| {}));
        let remote = Remote::spawn(rank, channel, liveness).unwrap();

        let (leader_runner, (leader_entered, leader_release)) =
            cold_runner(background, "leader", &kernels, &log);
        let group_wm = Watermark::new(GROUP, 2, Vec::new());
        let leader_worker = Arc::new(spawn(
            background,
            vec![Box::new(leader_runner)],
            &kernels,
            &group_wm,
            0,
            &[DEVICE, HOST],
        ));
        let route = Route::new(
            vec![group_wm],
            vec![Arc::clone(&leader_worker)],
            vec![(vec![GROUP], Arc::clone(&remote))],
        )
        .unwrap();
        let cold = Bucket::decode(8, true);
        let leader_ready = leader_worker.wait_cold_ready(1, (0, cold.clone()));

        // Batch 1 hits cold `decode/8`: both hosts execute eagerly and enqueue background captures.
        output_of(&route.submit(batch(1, "decode", 6)).unwrap());
        assert_eq!(leader_entered.recv_timeout(LONG).unwrap(), cold);
        assert_eq!(peer_entered.recv_timeout(LONG).unwrap(), cold);

        // Leader finishes capturing and stashes its cold graph while Peer is still capturing.
        leader_release.send(Ok(())).unwrap();
        output_of(&leader_ready);

        // Batch 2 MUST still execute eagerly on BOTH Leader and Peer (zero cross-node split).
        output_of(&route.submit(batch(2, "decode", 6)).unwrap());
        let mid = entries(&log);
        assert!(
            mid.iter()
                .any(|e| e == "leader: execute 2 at generation 1 (eager)"),
            "leader must NOT install ahead of peer: {mid:?}"
        );
        assert!(
            mid.iter()
                .any(|e| e == "peer: execute 2 at generation 1 (eager)"),
            "peer must run batch 2 eagerly while capturing: {mid:?}"
        );

        // Release Peer's capture and wait deterministically for `LazyCaptureCoordinator` to complete
        // `ColdReady` + ordered `InstallCold` across both hosts.
        peer_release.send(Ok(())).unwrap();
        route.wait_cold_settled();

        // Batch 3 executes via the atomically installed graph on BOTH Leader and Peer.
        output_of(&route.submit(batch(3, "decode", 6)).unwrap());
        let final_log = entries(&log);
        assert!(
            final_log
                .iter()
                .any(|e| e == "leader: execute 3 at generation 1 (graph)"),
            "leader must run batch 3 via installed graph: {final_log:?}"
        );
        assert!(
            final_log
                .iter()
                .any(|e| e == "peer: execute 3 at generation 1 (graph)"),
            "peer must run batch 3 via installed graph: {final_log:?}"
        );

        drop(route);
        remote.close();
        let _ = close_peer.send(());
        leader_worker.close_queue();
        drop(leader_worker);
        peer_thread.join().unwrap();
    })
}

#[test]
fn multi_node_route_partial_cold_failure_discards_leader_stash_and_degrades_to_eager() {
    platform::background::run(platform::Admission::Immediate, |background| {
        let log = Log::default();
        let kernels = serving();
        let listener = service::Listener::bind(&"127.0.0.1:0".parse().unwrap()).unwrap();
        let address = listener.endpoint().to_string();

        let (peer_runner, (peer_entered, peer_release)) =
            cold_runner(background, "peer", &kernels, &log);
        let (close_peer, peer_closed) = crossbeam_channel::bounded::<()>(1);
        let peer_kernels = Arc::clone(&kernels);
        let peer_thread = platform::background::spawn(
            std::thread::Builder::new(),
            platform::Admission::Immediate,
            move |background| {
                let channel = register(&address, 0, 19, LONG).unwrap();
                let peer_wm = Watermark::new(GROUP, 1, Vec::new());
                let peer_worker = Arc::new(spawn(
                    background,
                    vec![Box::new(peer_runner)],
                    &peer_kernels,
                    &peer_wm,
                    0,
                    &[DEVICE, HOST],
                ));
                let peer_route =
                    Route::new(vec![peer_wm], vec![Arc::clone(&peer_worker)], Vec::new()).unwrap();
                let liveness = Liveness::new(Arc::new(|| {}));
                let upstream =
                    Upstream::serve_jobs(channel, Arc::new(peer_route), liveness).unwrap();
                let _ = peer_closed.recv();
                upstream.close();
                peer_worker.close_queue();
                drop(peer_worker);
            },
        )
        .unwrap();

        let (rank, channel) = accept(&listener, 1, 19, LONG).unwrap().pop().unwrap();
        let liveness = Liveness::new(Arc::new(|| {}));
        let remote = Remote::spawn(rank, channel, liveness).unwrap();

        let (leader_runner, (leader_entered, leader_release)) =
            cold_runner(background, "leader", &kernels, &log);
        let group_wm = Watermark::new(GROUP, 2, Vec::new());
        let leader_worker = Arc::new(spawn(
            background,
            vec![Box::new(leader_runner)],
            &kernels,
            &group_wm,
            0,
            &[DEVICE, HOST],
        ));
        let route = Route::new(
            vec![group_wm],
            vec![Arc::clone(&leader_worker)],
            vec![(vec![GROUP], Arc::clone(&remote))],
        )
        .unwrap();
        let cold = Bucket::decode(8, true);

        // Batch 1 triggers cold capture on both hosts.
        output_of(&route.submit(batch(1, "decode", 6)).unwrap());
        assert_eq!(leader_entered.recv_timeout(LONG).unwrap(), cold);
        assert_eq!(peer_entered.recv_timeout(LONG).unwrap(), cold);

        // Leader succeeds and stashes; Peer fails. `LazyCaptureCoordinator` must broadcast
        // `InstallCold { install: false }` so Leader discards its stash and neither host retries.
        leader_release.send(Ok(())).unwrap();
        peer_release
            .send(Err(Error::Invalid("peer cold capture OOM".into())))
            .unwrap();
        route.wait_cold_settled();

        for id in 2..=3_u64 {
            output_of(&route.submit(batch(id, "decode", 6)).unwrap());
        }
        output_of(&route.submit(batch(4, "decode", 2)).unwrap());

        assert!(
            leader_entered.try_recv().is_err(),
            "leader must not retry-thrash after peer failure discarded cold bucket"
        );
        assert!(
            peer_entered.try_recv().is_err(),
            "peer must not retry-thrash after cold failure"
        );

        let recorded = entries(&log);
        for id in 2..=3_u64 {
            assert!(
                recorded
                    .iter()
                    .any(|e| e == &format!("leader: execute {id} at generation 1 (eager)")),
                "leader must discard stashed cold graph and run batch {id} eagerly: {recorded:?}"
            );
            assert!(
                recorded
                    .iter()
                    .any(|e| e == &format!("peer: execute {id} at generation 1 (eager)")),
                "peer must run batch {id} eagerly after cold failure: {recorded:?}"
            );
        }
        assert!(
            recorded
                .iter()
                .any(|e| e == "leader: execute 4 at generation 1 (graph)")
                && recorded
                    .iter()
                    .any(|e| e == "peer: execute 4 at generation 1 (graph)"),
            "warm decode/2 must remain hot on both hosts: {recorded:?}"
        );

        drop(route);
        remote.close();
        let _ = close_peer.send(());
        leader_worker.close_queue();
        drop(leader_worker);
        peer_thread.join().unwrap();
    })
}

#[test]
fn cold_capture_resumes_after_prepare_and_rollback_without_bricking() {
    platform::background::run(platform::Admission::Immediate, |background| {
        let log = Log::default();
        let kernels = serving();
        let (runner, (entered_rx, release_tx)) = cold_runner(background, "rank-0", &kernels, &log);
        let watermark = Watermark::new(GROUP, 1, Vec::new());
        let worker = spawn(
            background,
            vec![Box::new(runner)],
            &kernels,
            &watermark,
            0,
            &[DEVICE, HOST],
        );

        // Prepare generation 2 (which cancels/pauses gen-1 background work) and immediately roll it
        // back to generation 1 Steady.
        let gen2 = replacing(&kernels, 2, "scaled");
        output_of(&worker.prepare(Arc::clone(&gen2), Change::Kernels).unwrap());
        // Unblock any gen-2 background capture of warm `decode/2` if it entered `cold_gate` before
        // rollback drains it, then roll back generation 2.
        let (stop_drain, draining) = crossbeam_channel::bounded::<()>(1);
        let drain_enter = entered_rx.clone();
        let drain_release = release_tx.clone();
        let drainer = std::thread::spawn(move || {
            loop {
                crossbeam_channel::select! {
                    recv(draining) -> _ => break,
                    recv(drain_enter) -> msg => {
                        let Ok(bucket) = msg else { break };
                        if bucket == Bucket::decode(2, true) {
                            let _ = drain_release.send(Ok(()));
                        }
                    }
                }
            }
        });
        output_of(&worker.rollback(2).unwrap());
        let _ = stop_drain.send(());
        drainer.join().unwrap();

        // After rolling back generation 2, cold bucket `decode/8` on generation 1 must NOT be bricked
        // by monotonic `is_bg_cancelled(1)`: first hit runs eagerly and starts background capture,
        // and after installation batch 2 switches to `(graph)`.
        let cold = Bucket::decode(8, true);
        let cold_ready = worker.wait_cold_ready(1, (0, cold.clone()));
        output_of(&worker.submit(1, batch(1, "decode", 6)).unwrap());
        assert_eq!(
            entered_rx
                .recv_timeout(LONG)
                .expect("gen-1 cold capture must admit after rollback(2)"),
            cold
        );
        release_tx.send(Ok(())).unwrap();
        output_of(&cold_ready);
        output_of(
            &worker
                .control("fence post-rollback install", Box::new(|_, _, _| Ok(())))
                .unwrap(),
        );
        output_of(&worker.submit(2, batch(2, "decode", 6)).unwrap());

        let recorded = entries(&log);
        assert!(
            recorded
                .iter()
                .any(|e| e == "rank-0: execute 1 at generation 1 (eager)"),
            "batch 1 must run eagerly while capturing: {recorded:?}"
        );
        assert!(
            recorded
                .iter()
                .any(|e| e == "rank-0: execute 2 at generation 1 (graph)"),
            "batch 2 must replay installed graph after rollback: {recorded:?}"
        );
        worker.close().unwrap();
    })
}

#[test]
fn single_node_multi_rank_tp_stages_cold_install_prevents_held_split_and_discards_on_oom() {
    platform::background::run(platform::Admission::Immediate, |background| {
        // Part A: Single-node 2-rank TP stages cold capture across both ranks so rank-0 never
        // installs ahead of rank-1 (preventing `Prepare(2)` `held()` divergence).
        {
            let log = Log::default();
            let kernels = serving();
            let (r0_runner, (r0_entered, r0_release)) =
                cold_runner(background, "rank-0", &kernels, &log);
            let (r1_runner, (r1_entered, r1_release)) =
                cold_runner(background, "rank-1", &kernels, &log);
            let wm = Watermark::new(GROUP, 2, Vec::new());
            let w0 = Arc::new(spawn(
                background,
                vec![Box::new(r0_runner)],
                &kernels,
                &wm,
                0,
                &[DEVICE, HOST],
            ));
            let w1 = Arc::new(spawn(
                background,
                vec![Box::new(r1_runner)],
                &kernels,
                &wm,
                1,
                &[DEVICE, HOST],
            ));
            let route =
                Route::new(vec![wm], vec![Arc::clone(&w0), Arc::clone(&w1)], Vec::new()).unwrap();
            let cold = Bucket::decode(8, true);
            let r0_ready = w0.wait_cold_ready(1, (0, cold.clone()));

            output_of(&route.submit(batch(1, "decode", 6)).unwrap());
            assert_eq!(r0_entered.recv_timeout(LONG).unwrap(), cold);
            assert_eq!(r1_entered.recv_timeout(LONG).unwrap(), cold);

            // Rank 0 finishes while Rank 1 is still capturing: Rank 0 must remain stashed (not
            // installed), keeping `held()` identical across both local ranks.
            r0_release.send(Ok(())).unwrap();
            output_of(&r0_ready);
            output_of(&route.submit(batch(2, "decode", 6)).unwrap());
            let mid = entries(&log);
            assert!(
                mid.iter()
                    .any(|e| e == "rank-0: execute 2 at generation 1 (eager)")
                    && mid
                        .iter()
                        .any(|e| e == "rank-1: execute 2 at generation 1 (eager)"),
                "single-node TP must not install rank-0 ahead of rank-1: {mid:?}"
            );

            // Once Rank 1 finishes, `LazyCaptureCoordinator` installs atomically on both ranks.
            r1_release.send(Ok(())).unwrap();
            route.wait_cold_settled();
            output_of(&route.submit(batch(3, "decode", 6)).unwrap());
            let final_log = entries(&log);
            assert!(
                final_log
                    .iter()
                    .any(|e| e == "rank-0: execute 3 at generation 1 (graph)")
                    && final_log
                        .iter()
                        .any(|e| e == "rank-1: execute 3 at generation 1 (graph)"),
                "both local TP ranks must activate the cold graph together: {final_log:?}"
            );
            drop(route);
            w0.close_queue();
            w1.close_queue();
        }

        // Part B: Single-node 2-rank TP partial OOM discards rank-0's stashed graph instead of
        // leaking an unused `CUgraphExec` in VRAM.
        {
            let log = Log::default();
            let kernels = serving();
            let (r0_runner, (r0_entered, r0_release)) =
                cold_runner(background, "rank-0", &kernels, &log);
            let (r1_runner, (r1_entered, r1_release)) =
                cold_runner(background, "rank-1", &kernels, &log);
            let wm = Watermark::new(GROUP, 2, Vec::new());
            let w0 = Arc::new(spawn(
                background,
                vec![Box::new(r0_runner)],
                &kernels,
                &wm,
                0,
                &[DEVICE, HOST],
            ));
            let w1 = Arc::new(spawn(
                background,
                vec![Box::new(r1_runner)],
                &kernels,
                &wm,
                1,
                &[DEVICE, HOST],
            ));
            let route =
                Route::new(vec![wm], vec![Arc::clone(&w0), Arc::clone(&w1)], Vec::new()).unwrap();
            let cold = Bucket::decode(8, true);

            output_of(&route.submit(batch(1, "decode", 6)).unwrap());
            assert_eq!(r0_entered.recv_timeout(LONG).unwrap(), cold);
            assert_eq!(r1_entered.recv_timeout(LONG).unwrap(), cold);

            r0_release.send(Ok(())).unwrap();
            r1_release
                .send(Err(Error::Invalid("rank-1 cold OOM".into())))
                .unwrap();
            route.wait_cold_settled();

            output_of(&route.submit(batch(2, "decode", 6)).unwrap());
            assert!(r0_entered.try_recv().is_err());
            assert!(r1_entered.try_recv().is_err());
            let cold_check = cold.clone();
            let r0_installed = w0
                .call(
                    "verify rank-0 discarded stashed cold graph",
                    move |_, runners| {
                        let graphs = runners[0].graphs();
                        graphs.stamp(1);
                        Ok(graphs.served_launches(&cold_check).is_some())
                    },
                )
                .unwrap();
            assert!(
                !r0_installed,
                "rank-0 must discard stashed cold graph when rank-1 fails OOM"
            );
            drop(route);
            w0.close_queue();
            w1.close_queue();
        }
    })
}

#[test]
fn multi_node_cold_ready_succeeds_when_peer_already_installed_bucket() {
    platform::background::run(platform::Admission::Immediate, |background| {
        let log = Log::default();
        let kernels = serving();
        let listener = service::Listener::bind(&"127.0.0.1:0".parse().unwrap()).unwrap();
        let address = listener.endpoint().to_string();

        // Peer starts with ALL buckets warmed (so `decode/8` is already marked `ready` on Peer),
        // while Leader only has `decode/2` warmed and `decode/8` cold.
        let (close_peer, peer_closed) = crossbeam_channel::bounded::<()>(1);
        let peer_kernels = Arc::clone(&kernels);
        let peer_log = Arc::clone(&log);
        let peer_thread = platform::background::spawn(
            std::thread::Builder::new(),
            platform::Admission::Immediate,
            move |background| {
                let channel = register(&address, 0, 23, LONG).unwrap();
                let mut peer_runner =
                    LoggingRunner::new("peer", "decode", Arc::clone(&peer_kernels), &peer_log);
                peer_runner.report_cold = true;
                let peer_wm = Watermark::new(GROUP, 1, Vec::new());
                let peer_worker = Arc::new(spawn(
                    background,
                    vec![Box::new(peer_runner)],
                    &peer_kernels,
                    &peer_wm,
                    0,
                    &[DEVICE, HOST],
                ));
                output_of(
                    &peer_worker
                        .warm_up(crate::runner::buckets::WarmupProfile::Cold)
                        .unwrap(),
                );
                let peer_route =
                    Route::new(vec![peer_wm], vec![Arc::clone(&peer_worker)], Vec::new()).unwrap();
                let liveness = Liveness::new(Arc::new(|| {}));
                let upstream =
                    Upstream::serve_jobs(channel, Arc::new(peer_route), liveness).unwrap();
                let _ = peer_closed.recv();
                upstream.close();
                peer_worker.close_queue();
                drop(peer_worker);
            },
        )
        .unwrap();

        let (rank, channel) = accept(&listener, 1, 23, LONG).unwrap().pop().unwrap();
        let liveness = Liveness::new(Arc::new(|| {}));
        let remote = Remote::spawn(rank, channel, liveness).unwrap();

        let (leader_runner, (leader_entered, leader_release)) =
            cold_runner(background, "leader", &kernels, &log);
        let group_wm = Watermark::new(GROUP, 2, Vec::new());
        let leader_worker = Arc::new(spawn(
            background,
            vec![Box::new(leader_runner)],
            &kernels,
            &group_wm,
            0,
            &[DEVICE, HOST],
        ));
        let route = Route::new(
            vec![group_wm],
            vec![Arc::clone(&leader_worker)],
            vec![(vec![GROUP], Arc::clone(&remote))],
        )
        .unwrap();
        let cold = Bucket::decode(8, true);

        // Batch 1 triggers cold capture ONLY on Leader (Peer already installed `decode/8`).
        // `LazyCaptureCoordinator` sends `ColdReady` to Peer, which must resolve immediately via `is_ready`
        // without hanging, then install on Leader cleanly.
        output_of(&route.submit(batch(1, "decode", 6)).unwrap());
        assert_eq!(leader_entered.recv_timeout(LONG).unwrap(), cold);
        leader_release.send(Ok(())).unwrap();
        route.wait_cold_settled();

        output_of(&route.submit(batch(2, "decode", 6)).unwrap());
        let recorded = entries(&log);
        assert!(
            recorded
                .iter()
                .any(|e| e == "leader: execute 2 at generation 1 (graph)")
                && recorded
                    .iter()
                    .any(|e| e == "peer: execute 2 at generation 1 (graph)"),
            "both hosts must run batch 2 via graph after already-ready peer settled ColdReady: \
             {recorded:?}"
        );

        drop(route);
        remote.close();
        let _ = close_peer.send(());
        leader_worker.close_queue();
        drop(leader_worker);
        peer_thread.join().unwrap();
    })
}

#[test]
fn remote_only_multi_node_route_stages_and_installs_cold_graphs_atomically() {
    platform::background::run(platform::Admission::Immediate, |background| {
        let log = Log::default();
        let kernels = serving();
        let listener = service::Listener::bind(&"127.0.0.1:0".parse().unwrap()).unwrap();
        let address = listener.endpoint().to_string();

        let spawn_peer = |name: &'static str, peer_rank: u32| {
            let (runner, gate) = cold_runner(background, name, &kernels, &log);
            let (close_tx, close_rx) = crossbeam_channel::bounded::<()>(1);
            let addr = address.clone();
            let peer_kernels = Arc::clone(&kernels);
            let handle = platform::background::spawn(
                std::thread::Builder::new(),
                platform::Admission::Immediate,
                move |background| {
                    let channel = register(&addr, peer_rank, 29, LONG).unwrap();
                    let wm = Watermark::new(GROUP, 1, Vec::new());
                    let worker = Arc::new(spawn(
                        background,
                        vec![Box::new(runner)],
                        &peer_kernels,
                        &wm,
                        0,
                        &[DEVICE, HOST],
                    ));
                    let route =
                        Route::new(vec![wm], vec![Arc::clone(&worker)], Vec::new()).unwrap();
                    let liveness = Liveness::new(Arc::new(|| {}));
                    let upstream =
                        Upstream::serve_jobs(channel, Arc::new(route), liveness).unwrap();
                    let _ = close_rx.recv();
                    upstream.close();
                    worker.close_queue();
                    drop(worker);
                },
            )
            .unwrap();
            (gate, close_tx, handle)
        };

        let ((a_entered, a_release), close_a, peer_a) = spawn_peer("peer-a", 0);
        let ((b_entered, b_release), close_b, peer_b) = spawn_peer("peer-b", 1);

        let accepted = accept(&listener, 2, 29, LONG).unwrap();
        let liveness = Liveness::new(Arc::new(|| {}));
        let mut remotes = Vec::new();
        for (rank, channel) in accepted {
            remotes.push((
                vec![GROUP],
                Remote::spawn(rank, channel, Arc::clone(&liveness)).unwrap(),
            ));
        }

        // Head holds ZERO local workers for `GROUP` and drives two remote peer hosts (`remotes.len() == 2`).
        let group_wm = Watermark::new(GROUP, 2, Vec::new());
        let route = Route::new(vec![group_wm], Vec::new(), remotes.clone()).unwrap();
        let cold = Bucket::decode(8, true);

        // Batch 1 triggers cold capture on both remote peers while running eagerly.
        output_of(&route.submit(batch(1, "decode", 6)).unwrap());
        assert_eq!(a_entered.recv_timeout(LONG).unwrap(), cold);
        assert_eq!(b_entered.recv_timeout(LONG).unwrap(), cold);

        // Release ONLY peer-a while peer-b remains paused: Batch 2 MUST stay eager on BOTH peers.
        a_release.send(Ok(())).unwrap();
        output_of(&route.submit(batch(2, "decode", 6)).unwrap());
        let mid = entries(&log);
        assert!(
            mid.iter()
                .any(|e| e == "peer-a: execute 2 at generation 1 (eager)")
                && mid
                    .iter()
                    .any(|e| e == "peer-b: execute 2 at generation 1 (eager)"),
            "remote-only multi-node group must not split Graph vs Eager across peer-a and peer-b: \
             {mid:?}"
        );

        // Release peer-b and wait for `LazyCaptureCoordinator` to install atomically on both peers.
        b_release.send(Ok(())).unwrap();
        route.wait_cold_settled();
        output_of(&route.submit(batch(3, "decode", 6)).unwrap());
        let final_log = entries(&log);
        assert!(
            final_log
                .iter()
                .any(|e| e == "peer-a: execute 3 at generation 1 (graph)")
                && final_log
                    .iter()
                    .any(|e| e == "peer-b: execute 3 at generation 1 (graph)"),
            "remote-only multi-node peers must activate cold graph atomically: {final_log:?}"
        );

        drop(route);
        for (_, remote) in remotes {
            remote.close();
        }
        let _ = close_a.send(());
        let _ = close_b.send(());
        peer_a.join().unwrap();
        peer_b.join().unwrap();
    })
}

#[test]
fn evict_unused_on_prepare_rollback_forces_peer_cold_ready_to_wait_for_recapture() {
    platform::background::run(platform::Admission::Immediate, |background| {
        let log = Log::default();
        let kernels = serving();
        let (runner, (entered_rx, release_tx)) = cold_runner(background, "peer", &kernels, &log);
        let watermark = Watermark::new(GROUP, 1, Vec::new());
        let worker = spawn(
            background,
            vec![Box::new(runner)],
            &kernels,
            &watermark,
            0,
            &[DEVICE, HOST],
        );
        let cold = Bucket::decode(8, true);

        // 1. Capture and install `decode/8` via on-demand cold capture (batch 1 runs eagerly, so
        // `uses[decode/8] == 0`, while `InstallCold` calls `Readiness::ready(1, (0, decode/8))`
        // without inserting gen 1 into `readiness_order`, so a later `Rollback(2)`'s `forget(2)` does
        // NOT purge `readiness_ready[(1, decode/8)]`).
        let first_ready = worker.wait_cold_ready(1, (0, cold.clone()));
        output_of(&worker.submit(1, batch(1, "decode", 6)).unwrap());
        assert_eq!(entered_rx.recv_timeout(LONG).unwrap(), cold);
        release_tx.send(Ok(())).unwrap();
        output_of(&first_ready);
        output_of(
            &worker
                .control("fence first decode/8 install", Box::new(|_, _, _| Ok(())))
                .unwrap(),
        );
        assert!(matches!(
            worker.wait_cold_ready(1, (0, cold.clone())).wait(),
            Status::Success(_)
        ));

        // 2. Replay `decode/2` (`uses[decode/2] = 1`, `uses[decode/8] = 0`).
        output_of(&worker.submit(2, batch(2, "decode", 1)).unwrap());

        // 3. `Prepare(2)` runs `evict_unused()`, evicting unused `decode/8` from `Graphs` and
        // immediately clearing it from `CaptureCoordinator::readiness_ready` via `evict_ready`;
        // `Rollback(2)` restores gen 1 Steady.
        let gen2 = replacing(&kernels, 2, "scaled");
        output_of(&worker.prepare(Arc::clone(&gen2), Change::Kernels).unwrap());
        let (stop_drain, draining) = crossbeam_channel::bounded::<()>(1);
        let drain_enter = entered_rx.clone();
        let drain_release = release_tx.clone();
        let drainer = std::thread::spawn(move || {
            loop {
                crossbeam_channel::select! {
                    recv(draining) -> _ => break,
                    recv(drain_enter) -> msg => {
                        let Ok(bucket) = msg else { break };
                        if bucket == Bucket::decode(2, true) {
                            let _ = drain_release.send(Ok(()));
                        }
                    }
                }
            }
        });
        output_of(&worker.rollback(2).unwrap());
        let _ = stop_drain.send(());
        drainer.join().unwrap();

        // 4. BEFORE submitting any gen-1 batch for `decode/8` on this worker (exact race where a peer
        // receives `ColdReady` from another host ahead of its own worker loop): `wait_cold_ready` MUST
        // stay pending instead of returning a false `Success` from stale `readiness_ready`.
        let cold_ready = worker.wait_cold_ready(1, (0, cold.clone()));
        assert!(
            cold_ready.status().is_none(),
            "evict_unused during Prepare->Rollback must clear readiness_ready via evict_ready so \
             ColdReady waits for fresh recapture"
        );

        // 5. Submit batch 3 hitting `decode/8` -> runs eagerly, recaptures on background thread, then
        // settles `cold_ready` and switches batch 4 to `(graph)`.
        output_of(&worker.submit(3, batch(3, "decode", 6)).unwrap());
        assert_eq!(
            entered_rx
                .recv_timeout(LONG)
                .expect("evicted decode/8 recaptures"),
            cold
        );
        release_tx.send(Ok(())).unwrap();
        output_of(&cold_ready);
        output_of(
            &worker
                .control(
                    "fence post-eviction cold install",
                    Box::new(|_, _, _| Ok(())),
                )
                .unwrap(),
        );
        output_of(&worker.submit(4, batch(4, "decode", 6)).unwrap());

        let recorded = entries(&log);
        assert!(
            recorded
                .iter()
                .any(|e| e == "peer: execute 3 at generation 1 (eager)"),
            "batch 3 must run eagerly while recapturing evicted bucket: {recorded:?}"
        );
        assert!(
            recorded
                .iter()
                .any(|e| e == "peer: execute 4 at generation 1 (graph)"),
            "batch 4 must replay recaptured graph: {recorded:?}"
        );
        worker.close().unwrap();
    })
}

#[test]
fn remote_only_multi_node_handles_partial_oom_lru_reentry_and_asymmetric_warmup() {
    platform::background::run(platform::Admission::Immediate, |background| {
        // Part A: Partial OOM on remote-only multi-node discards stashed graphs on all peers and keeps
        // both peers eager with zero retry thrashing.
        {
            let log = Log::default();
            let kernels = serving();
            let listener = service::Listener::bind(&"127.0.0.1:0".parse().unwrap()).unwrap();
            let address = listener.endpoint().to_string();

            let spawn_peer = |name: &'static str, peer_rank: u32| {
                let (runner, gate) = cold_runner(background, name, &kernels, &log);
                let (close_tx, close_rx) = crossbeam_channel::bounded::<()>(1);
                let addr = address.clone();
                let peer_kernels = Arc::clone(&kernels);
                let handle = platform::background::spawn(
                    std::thread::Builder::new(),
                    platform::Admission::Immediate,
                    move |background| {
                        let channel = register(&addr, peer_rank, 31, LONG).unwrap();
                        let wm = Watermark::new(GROUP, 1, Vec::new());
                        let worker = Arc::new(spawn(
                            background,
                            vec![Box::new(runner)],
                            &peer_kernels,
                            &wm,
                            0,
                            &[DEVICE, HOST],
                        ));
                        let route =
                            Route::new(vec![wm], vec![Arc::clone(&worker)], Vec::new()).unwrap();
                        let liveness = Liveness::new(Arc::new(|| {}));
                        let upstream =
                            Upstream::serve_jobs(channel, Arc::new(route), liveness).unwrap();
                        let _ = close_rx.recv();
                        upstream.close();
                        worker.close_queue();
                        drop(worker);
                    },
                )
                .unwrap();
                (gate, close_tx, handle)
            };

            let ((a_entered, a_release), close_a, peer_a) = spawn_peer("peer-a", 0);
            let ((b_entered, b_release), close_b, peer_b) = spawn_peer("peer-b", 1);

            let accepted = accept(&listener, 2, 31, LONG).unwrap();
            let liveness = Liveness::new(Arc::new(|| {}));
            let mut remotes = Vec::new();
            for (rank, channel) in accepted {
                remotes.push((
                    vec![GROUP],
                    Remote::spawn(rank, channel, Arc::clone(&liveness)).unwrap(),
                ));
            }

            let group_wm = Watermark::new(GROUP, 2, Vec::new());
            let route = Route::new(vec![group_wm], Vec::new(), remotes.clone()).unwrap();
            let cold = Bucket::decode(8, true);

            output_of(&route.submit(batch(1, "decode", 6)).unwrap());
            assert_eq!(a_entered.recv_timeout(LONG).unwrap(), cold);
            assert_eq!(b_entered.recv_timeout(LONG).unwrap(), cold);

            a_release.send(Ok(())).unwrap();
            b_release
                .send(Err(Error::Invalid("peer-b OOM on cold capture".into())))
                .unwrap();
            route.wait_cold_settled();

            output_of(&route.submit(batch(2, "decode", 6)).unwrap());
            assert!(a_entered.try_recv().is_err());
            assert!(b_entered.try_recv().is_err());
            let recorded = entries(&log);
            assert!(
                recorded
                    .iter()
                    .any(|e| e == "peer-a: execute 2 at generation 1 (eager)")
                    && recorded
                        .iter()
                        .any(|e| e == "peer-b: execute 2 at generation 1 (eager)"),
                "both remote peers must discard stash and remain eager on partial OOM: {recorded:?}"
            );

            drop(route);
            for (_, remote) in remotes {
                remote.close();
            }
            let _ = close_a.send(());
            let _ = close_b.send(());
            peer_a.join().unwrap();
            peer_b.join().unwrap();
        }

        // Part B: LRU eviction under `max_resident_graphs = 2` on remote-only multi-node re-triggers
        // `ColdAdmitted` on subsequent hits of the evicted bucket (no orphaned shape dedup cache).
        {
            let log = Log::default();
            let kernels = serving();
            let listener = service::Listener::bind(&"127.0.0.1:0".parse().unwrap()).unwrap();
            let address = listener.endpoint().to_string();

            let spawn_capped_peer = |name: &'static str, peer_rank: u32| {
                let (runner, gate) = cold_runner(background, name, &kernels, &log);
                runner.graphs.set_max_resident_graphs(Some(2));
                let (close_tx, close_rx) = crossbeam_channel::bounded::<()>(1);
                let addr = address.clone();
                let peer_kernels = Arc::clone(&kernels);
                let handle = platform::background::spawn(
                    std::thread::Builder::new(),
                    platform::Admission::Immediate,
                    move |background| {
                        let channel = register(&addr, peer_rank, 32, LONG).unwrap();
                        let wm = Watermark::new(GROUP, 1, Vec::new());
                        let worker = Arc::new(spawn(
                            background,
                            vec![Box::new(runner)],
                            &peer_kernels,
                            &wm,
                            0,
                            &[DEVICE, HOST],
                        ));
                        let route =
                            Route::new(vec![wm], vec![Arc::clone(&worker)], Vec::new()).unwrap();
                        let liveness = Liveness::new(Arc::new(|| {}));
                        let upstream =
                            Upstream::serve_jobs(channel, Arc::new(route), liveness).unwrap();
                        let _ = close_rx.recv();
                        upstream.close();
                        worker.close_queue();
                        drop(worker);
                    },
                )
                .unwrap();
                (gate, close_tx, handle)
            };

            let ((a_entered, a_release), close_a, peer_a) = spawn_capped_peer("peer-a", 0);
            let ((b_entered, b_release), close_b, peer_b) = spawn_capped_peer("peer-b", 1);

            let accepted = accept(&listener, 2, 32, LONG).unwrap();
            let liveness = Liveness::new(Arc::new(|| {}));
            let mut remotes = Vec::new();
            for (rank, channel) in accepted {
                remotes.push((
                    vec![GROUP],
                    Remote::spawn(rank, channel, Arc::clone(&liveness)).unwrap(),
                ));
            }

            let group_wm = Watermark::new(GROUP, 2, Vec::new());
            let route = Route::new(vec![group_wm], Vec::new(), remotes.clone()).unwrap();
            let b4 = Bucket::decode(4, true);
            let b8 = Bucket::decode(8, true);

            // 1. Install `decode/4` -> resident = {decode/2, decode/4}.
            output_of(&route.submit(batch(1, "decode", 4)).unwrap());
            assert_eq!(a_entered.recv_timeout(LONG).unwrap(), b4);
            assert_eq!(b_entered.recv_timeout(LONG).unwrap(), b4);
            a_release.send(Ok(())).unwrap();
            b_release.send(Ok(())).unwrap();
            route.wait_cold_settled();

            // Touch `decode/2` so `decode/4` is LRU, then install `decode/8` (evicts `decode/4`).
            output_of(&route.submit(batch(2, "decode", 1)).unwrap());
            output_of(&route.submit(batch(3, "decode", 6)).unwrap());
            assert_eq!(a_entered.recv_timeout(LONG).unwrap(), b8);
            assert_eq!(b_entered.recv_timeout(LONG).unwrap(), b8);
            a_release.send(Ok(())).unwrap();
            b_release.send(Ok(())).unwrap();
            route.wait_cold_settled();

            // 2. Hit evicted `decode/4` again under the SAME generation 1 -> peers emit fresh
            // `ColdAdmitted`, coordinate, reinstall `decode/4`, and batch 5 runs `(graph)` on both!
            output_of(&route.submit(batch(4, "decode", 4)).unwrap());
            assert_eq!(a_entered.recv_timeout(LONG).unwrap(), b4);
            assert_eq!(b_entered.recv_timeout(LONG).unwrap(), b4);
            a_release.send(Ok(())).unwrap();
            b_release.send(Ok(())).unwrap();
            route.wait_cold_settled();

            output_of(&route.submit(batch(5, "decode", 4)).unwrap());
            let recorded = entries(&log);
            assert!(
                recorded
                    .iter()
                    .any(|e| e == "peer-a: execute 5 at generation 1 (graph)")
                    && recorded
                        .iter()
                        .any(|e| e == "peer-b: execute 5 at generation 1 (graph)"),
                "LRU-evicted bucket on remote-only multi-node must recapture and reactivate via \
                 ColdAdmitted: {recorded:?}"
            );

            drop(route);
            for (_, remote) in remotes {
                remote.close();
            }
            let _ = close_a.send(());
            let _ = close_b.send(());
            peer_a.join().unwrap();
            peer_b.join().unwrap();
        }

        // Part C: Asymmetric warmup on remote-only multi-node (`peer-a` already warmed `decode/8`,
        // only `peer-b` starts cold): `peer-b`'s `ColdAdmitted` triggers coordination so `peer-a`
        // settles immediately via `is_ready` and `peer-b` activates `(graph)` instead of staying
        // permanently stashed.
        {
            let log = Log::default();
            let kernels = serving();
            let listener = service::Listener::bind(&"127.0.0.1:0".parse().unwrap()).unwrap();
            let address = listener.endpoint().to_string();

            let (close_a, closed_a) = crossbeam_channel::bounded::<()>(1);
            let addr_a = address.clone();
            let kernels_a = Arc::clone(&kernels);
            let log_a = Arc::clone(&log);
            let peer_a = platform::background::spawn(
                std::thread::Builder::new(),
                platform::Admission::Immediate,
                move |background| {
                    let channel = register(&addr_a, 0, 33, LONG).unwrap();
                    let mut runner =
                        LoggingRunner::new("peer-a", "decode", Arc::clone(&kernels_a), &log_a);
                    runner.report_cold = true;
                    let wm = Watermark::new(GROUP, 1, Vec::new());
                    let worker = Arc::new(spawn(
                        background,
                        vec![Box::new(runner)],
                        &kernels_a,
                        &wm,
                        0,
                        &[DEVICE, HOST],
                    ));
                    output_of(
                        &worker
                            .warm_up(crate::runner::buckets::WarmupProfile::Cold)
                            .unwrap(),
                    );
                    let route =
                        Route::new(vec![wm], vec![Arc::clone(&worker)], Vec::new()).unwrap();
                    let liveness = Liveness::new(Arc::new(|| {}));
                    let upstream =
                        Upstream::serve_jobs(channel, Arc::new(route), liveness).unwrap();
                    let _ = closed_a.recv();
                    upstream.close();
                    worker.close_queue();
                    drop(worker);
                },
            )
            .unwrap();

            let (runner_b, (b_entered, b_release)) =
                cold_runner(background, "peer-b", &kernels, &log);
            let (close_b, closed_b) = crossbeam_channel::bounded::<()>(1);
            let addr_b = address.clone();
            let kernels_b = Arc::clone(&kernels);
            let peer_b = platform::background::spawn(
                std::thread::Builder::new(),
                platform::Admission::Immediate,
                move |background| {
                    let channel = register(&addr_b, 1, 33, LONG).unwrap();
                    let wm = Watermark::new(GROUP, 1, Vec::new());
                    let worker = Arc::new(spawn(
                        background,
                        vec![Box::new(runner_b)],
                        &kernels_b,
                        &wm,
                        0,
                        &[DEVICE, HOST],
                    ));
                    let route =
                        Route::new(vec![wm], vec![Arc::clone(&worker)], Vec::new()).unwrap();
                    let liveness = Liveness::new(Arc::new(|| {}));
                    let upstream =
                        Upstream::serve_jobs(channel, Arc::new(route), liveness).unwrap();
                    let _ = closed_b.recv();
                    upstream.close();
                    worker.close_queue();
                    drop(worker);
                },
            )
            .unwrap();

            let accepted = accept(&listener, 2, 33, LONG).unwrap();
            let liveness = Liveness::new(Arc::new(|| {}));
            let mut remotes = Vec::new();
            for (rank, channel) in accepted {
                remotes.push((
                    vec![GROUP],
                    Remote::spawn(rank, channel, Arc::clone(&liveness)).unwrap(),
                ));
            }

            let group_wm = Watermark::new(GROUP, 2, Vec::new());
            let route = Route::new(vec![group_wm], Vec::new(), remotes.clone()).unwrap();
            let cold = Bucket::decode(8, true);

            output_of(&route.submit(batch(1, "decode", 6)).unwrap());
            assert_eq!(b_entered.recv_timeout(LONG).unwrap(), cold);
            b_release.send(Ok(())).unwrap();
            route.wait_cold_settled();

            output_of(&route.submit(batch(2, "decode", 6)).unwrap());
            let recorded = entries(&log);
            assert!(
                recorded
                    .iter()
                    .any(|e| e == "peer-a: execute 2 at generation 1 (graph)")
                    && recorded
                        .iter()
                        .any(|e| e == "peer-b: execute 2 at generation 1 (graph)"),
                "asymmetric cold peer must trigger coordination via ColdAdmitted and activate graph: \
                 {recorded:?}"
            );

            drop(route);
            for (_, remote) in remotes {
                remote.close();
            }
            let _ = close_a.send(());
            let _ = close_b.send(());
            peer_a.join().unwrap();
            peer_b.join().unwrap();
        }
    })
}

/// A `Change::Model` update whose held serving bucket is unchanged (`order.is_empty()`) must
/// still run `Work::preplans` for uncaptured cold tiers and block both `Worker::ready` and
/// `Worker::switch` until all pre-plan tiers complete.
#[test]
fn change_model_with_empty_order_gates_switch_and_ready_on_preplan_tiers() {
    platform::background::run(platform::Admission::Immediate, |background| {
        use std::sync::mpsc;

        use crate::batch::StepMode;

        struct GatedModelCandidate {
            inner: LoggingRunner,
            gated_bucket: Bucket,
            entered: mpsc::SyncSender<Bucket>,
            release: Mutex<mpsc::Receiver<Result<()>>>,
        }
        impl Forward for GatedModelCandidate {
            fn buckets(&self) -> Vec<Bucket> {
                self.inner.buckets()
            }
            fn forward(&self, bucket: &Bucket) -> Result<Vec<Tensor>> {
                if *bucket == self.gated_bucket {
                    let _ = self.entered.send(bucket.clone());
                    lock(&self.release)
                        .recv()
                        .unwrap_or_else(|_| Err(Error::State("preplan gate closed")))?;
                }
                self.inner.forward(bucket)
            }
            fn idle_inputs(&self, bucket: &Bucket, columns: &mut [u8]) -> Result<()> {
                self.inner.idle_inputs(bucket, columns)
            }
            fn graphs(&self) -> &Graphs {
                self.inner.graphs()
            }
            fn packages(&self) -> Arc<dyn ops::Packages> {
                self.inner.packages()
            }
        }

        // Open `TestkitPlannedMedia` over `MetaWeights` on pure CPU so `Replacement` carries a
        // real `PackageModel`.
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
        let scope = ops::SourceScope::new();
        let _scope = scope.enter();
        let package_model = crate::package::load_with_format(
            background,
            (builtins, Some(&deployment)),
            "TestkitPlannedMedia",
            (
                (&checkpoint, &proto::config::LoadConfig::default()),
                hlse::mesh::DeviceMesh::WHOLE,
                (&blocks, &[]),
                (&ops::family::ExpertOrder::new(), 0),
            ),
            &loader,
            &[],
            (0, &hlse::progress::Acceptance::default()),
        )
        .unwrap();
        let model = crate::runner::model::Model::from_text(package_model);

        let log = Log::default();
        let gen1 = serving();
        let gen2 = Arc::new(gen1.next(2));
        let hot = Bucket::decode(8, true);
        let cold_prefill = Bucket::prefill(8, 512, StepMode::PREFILL_GREEDY);

        let mut runner = LoggingRunner::new("srv", "decode", Arc::clone(&gen1), &log);
        runner.buckets = vec![hot.clone(), cold_prefill.clone()];
        runner.accept_model = true;
        runner.graphs.profile_run(&runner).unwrap();
        // Capture ONLY `hot` (`decode/8`) under gen 1; `cold_prefill` remains uncaptured.
        let g_hot = runner
            .graphs
            .capture(background, &runner, &hot, &gen1)
            .unwrap();
        runner.graphs.install_on_demand(&hot, 1, g_hot).unwrap();
        let (hot_launches, _) = runner
            .graphs
            .forward_launches(&runner, &hot, &gen1)
            .unwrap();

        let worker = Worker::spawn(
            background,
            None,
            vec![Box::new(runner)],
            Arc::clone(&gen1),
            PageTable::new(GROUP, &[(DEVICE, UNIT)], &[0; 4]),
            Watermark::new(GROUP, 1, Vec::new()),
            0,
            WorkerTelemetry::default(),
        )
        .unwrap();

        // Build candidate instances with identical `hot` launches (`order.is_empty()`) and an
        // unprofiled `cold_prefill` tier gated on a deterministic channel barrier.
        let (entered_tx, entered_rx) = mpsc::sync_channel(1);
        let (release_tx, release_rx) = mpsc::sync_channel(1);
        let mut cap_inner = LoggingRunner::new("cand-cap", "decode", Arc::clone(&gen2), &log);
        cap_inner.buckets = vec![hot.clone(), cold_prefill.clone()];
        cap_inner.graphs = Graphs::meta(Arc::clone(&gen2), INPUTS);
        // Profile ONLY `hot` so `run_preplans` must call `forward(&cold_prefill)` via
        // `refresh_profile_if_stale`.
        cap_inner
            .graphs
            .forward_launches(&cap_inner, &hot, &gen2)
            .unwrap();

        let mut plan_inner = LoggingRunner::new("cand-plan", "decode", Arc::clone(&gen2), &log);
        plan_inner.buckets = vec![hot.clone(), cold_prefill.clone()];
        plan_inner.graphs = Graphs::meta(Arc::clone(&gen2), INPUTS);

        let profiled = super::Profiled {
            instances: (
                Box::new(GatedModelCandidate {
                    inner: cap_inner,
                    gated_bucket: cold_prefill.clone(),
                    entered: entered_tx,
                    release: Mutex::new(release_rx),
                }),
                Box::new(plan_inner),
            ),
            launches: std::collections::BTreeMap::from([(hot.clone(), hot_launches)]),
            moved: false,
            keys: BTreeSet::new(),
            fits: true,
        };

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
        // Confirm `order` is empty (the exact corner case where `ready_first` skips `ready()`).
        assert!(worker.order(2).unwrap().0.is_empty());

        // Capture thread has entered `run_preplans` on `cold_prefill` and is paused on our gate.
        assert_eq!(entered_rx.recv().unwrap(), cold_prefill);

        // `worker.ready(2, None)`, `worker.switch_buckets(2, ...)`, and `worker.switch(2)` must all
        // stay pending until the cold preplan tier finishes.
        let ready = worker.ready(2, None);
        assert!(ready.status().is_none());
        let switch_bucket = worker.switch_buckets(2, vec![(0, hot.clone())]).unwrap();
        assert!(switch_bucket.status().is_none());
        let switch = worker.switch(2).unwrap();
        assert!(switch.status().is_none());

        // Release the cold preplan tier: all three settle cleanly and gen 2 begins serving.
        release_tx.send(Ok(())).unwrap();
        output_of(&ready);
        output_of(&switch_bucket);
        output_of(&switch);
        assert_eq!(generations(&worker), [2]);
    })
}

#[test]
fn cross_host_stage_cold_drop_aborts_activation_preventing_graph_eager_split() {
    platform::background::run(platform::Admission::Immediate, |background| {
        let log = Log::default();
        let kernels = serving();
        let listener = service::Listener::bind(&"127.0.0.1:0".parse().unwrap()).unwrap();
        let address = listener.endpoint().to_string();

        let (peer_runner, (peer_entered, peer_release)) =
            cold_runner(background, "peer", &kernels, &log);
        let (close_peer, peer_closed) = crossbeam_channel::bounded::<()>(1);
        let (park_peer_tx, park_peer_rx) = crossbeam_channel::bounded::<()>(1);
        let (peer_parked_tx, peer_parked_rx) = crossbeam_channel::bounded::<()>(1);
        let (unpark_peer_tx, unpark_peer_rx) = crossbeam_channel::bounded::<()>(1);
        let peer_kernels = Arc::clone(&kernels);
        let peer_thread = platform::background::spawn(
            std::thread::Builder::new(),
            platform::Admission::Immediate,
            move |background| {
                let channel = register(&address, 0, 41, LONG).unwrap();
                let peer_wm = Watermark::new(GROUP, 1, Vec::new());
                let peer_worker = Arc::new(spawn(
                    background,
                    vec![Box::new(peer_runner)],
                    &peer_kernels,
                    &peer_wm,
                    0,
                    &[DEVICE, HOST],
                ));
                let peer_route =
                    Route::new(vec![peer_wm], vec![Arc::clone(&peer_worker)], Vec::new()).unwrap();
                let liveness = Liveness::new(Arc::new(|| {}));
                let upstream =
                    Upstream::serve_jobs(channel, Arc::new(peer_route), liveness).unwrap();
                if park_peer_rx.recv().is_ok() {
                    let parked = peer_parked_tx;
                    let unpark = unpark_peer_rx;
                    let gen2 = replacing(&peer_kernels, 2, "scaled");
                    let ctrl = peer_worker
                        .control(
                            "hold peer ahead of StageCold then advance serving gen",
                            Box::new(move |_, _, runners| {
                                let _ = parked.send(());
                                let _ = unpark.recv();
                                // Advance peer's Graphs to gen 2 so the pending `StageCold(gen 1)` is
                                // rejected with `ColdInstallAck::Dropped` instead of silently ignored.
                                let graphs = runners[0].graphs();
                                let _ = graphs.prepare(Vec::new(), Arc::clone(&gen2))?;
                                graphs.switch(2)?;
                                graphs.commit(2)?;
                                Ok(())
                            }),
                        )
                        .unwrap();
                    let _ = ctrl.wait_timeout(LONG);
                }
                let _ = peer_closed.recv();
                upstream.close();
                peer_worker.close_queue();
                drop(peer_worker);
            },
        )
        .unwrap();

        let (rank, channel) = accept(&listener, 1, 41, LONG).unwrap().pop().unwrap();
        let liveness = Liveness::new(Arc::new(|| {}));
        let remote = Remote::spawn(rank, channel, liveness).unwrap();

        let (leader_runner, (leader_entered, leader_release)) =
            cold_runner(background, "leader", &kernels, &log);
        let group_wm = Watermark::new(GROUP, 2, Vec::new());
        let leader_worker = Arc::new(spawn(
            background,
            vec![Box::new(leader_runner)],
            &kernels,
            &group_wm,
            0,
            &[DEVICE, HOST],
        ));
        let route = Route::new(
            vec![group_wm],
            vec![Arc::clone(&leader_worker)],
            vec![(vec![GROUP], Arc::clone(&remote))],
        )
        .unwrap();
        let cold = Bucket::decode(8, true);

        // 1. Batch 1 starts cold capture on both hosts.
        output_of(&route.submit(batch(1, "decode", 6)).unwrap());
        assert_eq!(leader_entered.recv_timeout(LONG).unwrap(), cold);
        assert_eq!(peer_entered.recv_timeout(LONG).unwrap(), cold);

        // 2. Park Peer's worker thread so Phase-1 `StageCold(gen 1)` lands behind the lifecycle jump.
        park_peer_tx.send(()).unwrap();
        peer_parked_rx.recv_timeout(LONG).unwrap();

        // 3. Release BOTH capture threads: `ColdReady` settles Ok on both hosts, Leader stages
        //    `decode/8` in Phase 1 (still inactive), while Peer's queued `StageCold` awaits unpark.
        leader_release.send(Ok(())).unwrap();
        peer_release.send(Ok(())).unwrap();

        // 4. Unpark Peer: Peer advances its Graphs to gen 2, rejects `StageCold(gen 1)` with
        //    `ColdInstallAck::Dropped`, and `LazyCaptureCoordinator` MUST broadcast `Discard` to Leader
        //    rather than activating Leader asymmetrically!
        unpark_peer_tx.send(()).unwrap();
        route.wait_cold_settled();

        let cold_check = cold.clone();
        let (leader_installed, leader_staged) = leader_worker
            .call(
                "verify leader aborted activation after peer StageCold drop",
                move |_, runners| {
                    let graphs = runners[0].graphs();
                    Ok((
                        graphs.is_installed(&cold_check, 1),
                        graphs.is_staged_on_demand(&cold_check, 1),
                    ))
                },
            )
            .unwrap();
        assert!(
            !leader_installed,
            "leader MUST NOT activate cold graph when peer returned ColdInstallAck::Dropped"
        );
        assert!(
            !leader_staged,
            "leader MUST discard Phase-1 staged cold graph on Phase-2 Discard"
        );

        drop(route);
        remote.close();
        let _ = close_peer.send(());
        leader_worker.close_queue();
        drop(leader_worker);
        peer_thread.join().unwrap();
    })
}

#[test]
fn threadless_cold_coordinator_does_not_block_sibling_groups_and_releases_group_arcs_on_drop() {
    platform::background::run(platform::Admission::Immediate, |background| {
        let log = Log::default();
        let kernels = serving();
        let group_a = GroupId(31);
        let group_b = GroupId(32);

        let (a0_runner, (a0_entered, a0_release)) = cold_runner(background, "a0", &kernels, &log);
        let (a1_runner, (a1_entered, a1_release)) = cold_runner(background, "a1", &kernels, &log);
        let (b0_runner, (b0_entered, b0_release)) = cold_runner(background, "b0", &kernels, &log);
        let (b1_runner, (b1_entered, b1_release)) = cold_runner(background, "b1", &kernels, &log);

        let wm_a = Watermark::new(group_a, 2, Vec::new());
        let wm_b = Watermark::new(group_b, 2, Vec::new());
        let w_a0 = Arc::new(spawn(
            background,
            vec![Box::new(a0_runner)],
            &kernels,
            &wm_a,
            0,
            &[DEVICE, HOST],
        ));
        let w_a1 = Arc::new(spawn(
            background,
            vec![Box::new(a1_runner)],
            &kernels,
            &wm_a,
            1,
            &[DEVICE, HOST],
        ));
        let w_b0 = Arc::new(spawn(
            background,
            vec![Box::new(b0_runner)],
            &kernels,
            &wm_b,
            0,
            &[DEVICE, HOST],
        ));
        let w_b1 = Arc::new(spawn(
            background,
            vec![Box::new(b1_runner)],
            &kernels,
            &wm_b,
            1,
            &[DEVICE, HOST],
        ));

        let route = Route::new(
            vec![wm_a, wm_b],
            vec![
                Arc::clone(&w_a0),
                Arc::clone(&w_a1),
                Arc::clone(&w_b0),
                Arc::clone(&w_b1),
            ],
            Vec::new(),
        )
        .unwrap();
        let cold = Bucket::decode(8, true);

        let mut ba1 = batch(1, "decode", 6);
        ba1.group = group_a;
        let mut bb1 = batch(2, "decode", 6);
        bb1.group = group_b;
        output_of(&route.submit(ba1).unwrap());
        output_of(&route.submit(bb1).unwrap());

        assert_eq!(a0_entered.recv_timeout(LONG).unwrap(), cold);
        assert_eq!(a1_entered.recv_timeout(LONG).unwrap(), cold);
        assert_eq!(b0_entered.recv_timeout(LONG).unwrap(), cold);
        assert_eq!(b1_entered.recv_timeout(LONG).unwrap(), cold);

        // Keep Group A Rank 1 parked indefinitely while releasing Group B: Group B MUST complete
        // ColdReady -> StageCold -> Activate without head-of-line blocking behind Group A.
        a0_release.send(Ok(())).unwrap();
        b0_release.send(Ok(())).unwrap();
        b1_release.send(Ok(())).unwrap();

        // Wait deterministically on `LazyCaptureCoordinator`'s condvar for Group B alone while Group A
        // Rank 1 stays parked indefinitely.
        route.wait_cold_settled_for(group_b);
        let cold_b = cold.clone();
        assert!(
            w_b0.call("check group B rank 0 activated", move |_, r| {
                Ok(r[0].graphs().is_installed(&cold_b, 1))
            })
            .unwrap()
        );
        let cold_b1 = cold.clone();
        assert!(
            w_b1.call("check group B rank 1 activated", move |_, r| {
                Ok(r[0].graphs().is_installed(&cold_b1, 1))
            })
            .unwrap()
        );

        let mut bb2 = batch(3, "decode", 6);
        bb2.group = group_b;
        output_of(&route.submit(bb2).unwrap());
        let recorded = entries(&log);
        assert!(
            recorded
                .iter()
                .any(|e| e == "b0: execute 3 at generation 1 (graph)")
                && recorded
                    .iter()
                    .any(|e| e == "b1: execute 3 at generation 1 (graph)"),
            "Group B must replay activated cold graph while Group A is still parked: {recorded:?}"
        );

        // Drop `Route` WHILE Group A Rank 1 is STILL parked: `LazyCaptureCoordinator` holds only `Weak<Group>`
        // so every worker `Arc` refcount must drop back to 1 immediately with zero teardown retention.
        drop(route);
        assert_eq!(
            Arc::strong_count(&w_a0),
            1,
            "dropped Route must release all strong Arc<Worker> refs even while cold capture is parked"
        );
        assert_eq!(Arc::strong_count(&w_a1), 1);
        assert_eq!(Arc::strong_count(&w_b0), 1);
        assert_eq!(Arc::strong_count(&w_b1), 1);

        a1_release.send(Ok(())).unwrap();
        w_a0.close_queue();
        w_a1.close_queue();
        w_b0.close_queue();
        w_b1.close_queue();
    })
}

#[test]
fn cold_capture_during_live_prepare_admits_new_serving_bucket_without_pause() {
    platform::background::run(platform::Admission::Immediate, |background| {
        let log = Log::default();
        let kernels = serving();
        let (runner, (entered_rx, release_tx)) = cold_runner(background, "rank-0", &kernels, &log);
        let watermark = Watermark::new(GROUP, 1, Vec::new());
        let worker = spawn(
            background,
            vec![Box::new(runner)],
            &kernels,
            &watermark,
            0,
            &[DEVICE, HOST],
        );

        // Start `Prepare(gen 2)` and keep gen 2 actively in `Preparing` (NO rollback, NO commit).
        let gen2 = replacing(&kernels, 2, "scaled");
        output_of(&worker.prepare(Arc::clone(&gen2), Change::Kernels).unwrap());
        // Unblock gen-2's warm `decode/2` background capture if it hits the gate.
        let cold = Bucket::decode(8, true);
        let cold_ready = worker.wait_cold_ready(1, (0, cold.clone()));

        // WHILE gen 2 is still preparing, a live serving batch on gen 1 hits cold `decode/8`:
        // `Prepare` must NOT pause cold capture on the live serving epoch!
        output_of(&worker.submit(1, batch(1, "decode", 6)).unwrap());
        let mut saw_cold = false;
        for _ in 0..4 {
            let bucket = entered_rx
                .recv_timeout(LONG)
                .expect("cold capture must admit during live Prepare(2)");
            release_tx.send(Ok(())).unwrap();
            if bucket == cold {
                saw_cold = true;
                break;
            }
        }
        assert!(
            saw_cold,
            "gen-1 cold bucket decode/8 must be admitted while Prepare(2) is in flight"
        );
        output_of(&cold_ready);
        output_of(
            &worker
                .control(
                    "fence live cold install during Prepare",
                    Box::new(|_, _, _| Ok(())),
                )
                .unwrap(),
        );

        // Next gen-1 batch replays `decode/8` via `(graph)` even while gen 2 is STILL preparing!
        output_of(&worker.submit(2, batch(2, "decode", 6)).unwrap());
        let recorded = entries(&log);
        assert!(
            recorded
                .iter()
                .any(|e| e == "rank-0: execute 2 at generation 1 (graph)"),
            "live serving gen 1 must replay newly captured cold graph while Prepare(2) is active: \
             {recorded:?}"
        );

        // Clean rollback + shutdown.
        let (stop_drain, draining) = crossbeam_channel::bounded::<()>(1);
        let drain_enter = entered_rx.clone();
        let drain_release = release_tx.clone();
        let drainer = std::thread::spawn(move || {
            loop {
                crossbeam_channel::select! {
                    recv(draining) -> _ => break,
                    recv(drain_enter) -> msg => {
                        if msg.is_ok() {
                            let _ = drain_release.send(Ok(()));
                        } else {
                            break;
                        }
                    }
                }
            }
        });
        output_of(&worker.rollback(2).unwrap());
        let _ = stop_drain.send(());
        drainer.join().unwrap();
        worker.close().unwrap();
    })
}

#[test]
fn multi_node_transient_oom_discards_without_tombstone_and_recovers_on_next_batch() {
    platform::background::run(platform::Admission::Immediate, |background| {
        let log = Log::default();
        let kernels = serving();
        let listener = service::Listener::bind(&"127.0.0.1:0".parse().unwrap()).unwrap();
        let address = listener.endpoint().to_string();

        let (peer_runner, (peer_entered, peer_release)) =
            cold_runner(background, "peer", &kernels, &log);
        let (close_peer, peer_closed) = crossbeam_channel::bounded::<()>(1);
        let peer_kernels = Arc::clone(&kernels);
        let peer_thread = platform::background::spawn(
            std::thread::Builder::new(),
            platform::Admission::Immediate,
            move |background| {
                let channel = register(&address, 0, 43, LONG).unwrap();
                let peer_wm = Watermark::new(GROUP, 1, Vec::new());
                let peer_worker = Arc::new(spawn(
                    background,
                    vec![Box::new(peer_runner)],
                    &peer_kernels,
                    &peer_wm,
                    0,
                    &[DEVICE, HOST],
                ));
                let peer_route =
                    Route::new(vec![peer_wm], vec![Arc::clone(&peer_worker)], Vec::new()).unwrap();
                let liveness = Liveness::new(Arc::new(|| {}));
                let upstream =
                    Upstream::serve_jobs(channel, Arc::new(peer_route), liveness).unwrap();
                let _ = peer_closed.recv();
                upstream.close();
                peer_worker.close_queue();
                drop(peer_worker);
            },
        )
        .unwrap();

        let (rank, channel) = accept(&listener, 1, 43, LONG).unwrap().pop().unwrap();
        let liveness = Liveness::new(Arc::new(|| {}));
        let remote = Remote::spawn(rank, channel, liveness).unwrap();

        let (leader_runner, (leader_entered, leader_release)) =
            cold_runner(background, "leader", &kernels, &log);
        let group_wm = Watermark::new(GROUP, 2, Vec::new());
        let leader_worker = Arc::new(spawn(
            background,
            vec![Box::new(leader_runner)],
            &kernels,
            &group_wm,
            0,
            &[DEVICE, HOST],
        ));
        let route = Route::new(
            vec![group_wm],
            vec![Arc::clone(&leader_worker)],
            vec![(vec![GROUP], Arc::clone(&remote))],
        )
        .unwrap();
        let cold = Bucket::decode(8, true);

        // 1. Batch 1 hits cold `decode/8`: Leader succeeds, Peer hits transient OOM on both its first
        //    attempt and its local reclaim-and-retry pass -> `TransientRetry` (`Status::Cancelled`),
        //    so Leader discards its stash with `permanent: false` (NO tombstone on either host).
        output_of(&route.submit(batch(1, "decode", 6)).unwrap());
        assert_eq!(leader_entered.recv_timeout(LONG).unwrap(), cold);
        assert_eq!(peer_entered.recv_timeout(LONG).unwrap(), cold);

        leader_release.send(Ok(())).unwrap();
        peer_release
            .send(Err(Error::Resource("CUDA_ERROR_OUT_OF_MEMORY attempt 1")))
            .unwrap();
        // Peer automatically reclaims and retries once locally before yielding `TransientRetry`.
        assert_eq!(peer_entered.recv_timeout(LONG).unwrap(), cold);
        peer_release
            .send(Err(Error::Resource("CUDA_ERROR_OUT_OF_MEMORY attempt 2")))
            .unwrap();
        route.wait_cold_settled();

        // 2. Batch 2 hits `decode/8` again: runs eagerly AND cleanly re-admits cold capture on BOTH
        //    hosts (proving neither host wrote a permanent tombstone)!
        output_of(&route.submit(batch(2, "decode", 6)).unwrap());
        assert_eq!(
            leader_entered
                .recv_timeout(LONG)
                .expect("leader must re-admit after non-permanent discard"),
            cold
        );
        assert_eq!(
            peer_entered
                .recv_timeout(LONG)
                .expect("peer must re-admit after TransientRetry"),
            cold
        );
        leader_release.send(Ok(())).unwrap();
        peer_release.send(Ok(())).unwrap();
        route.wait_cold_settled();

        // 3. Batch 3 replays the atomically activated cold graph on BOTH hosts!
        output_of(&route.submit(batch(3, "decode", 6)).unwrap());
        let recorded = entries(&log);
        assert!(
            recorded
                .iter()
                .any(|e| e == "leader: execute 3 at generation 1 (graph)")
                && recorded
                    .iter()
                    .any(|e| e == "peer: execute 3 at generation 1 (graph)"),
            "both hosts must recover and activate cold graph after transient OOM: {recorded:?}"
        );

        drop(route);
        remote.close();
        let _ = close_peer.send(());
        leader_worker.close_queue();
        drop(leader_worker);
        peer_thread.join().unwrap();
    })
}

/// Regression for local multi-rank `ColdRoundPhase::Discarding` Race A (`route.rs`):
/// submitting a new cold-bucket batch immediately behind `InstallCold(Discard { permanent: false })`
/// across two local workers must never lose round-2 `ColdAdmitted` notifications or leave an
/// orphaned `CUgraphExec` in `cold_handles`.
#[test]
fn local_two_rank_discard_and_immediate_batch_requeue_activates_both_ranks() {
    platform::background::run(platform::Admission::Immediate, |background| {
        use crate::executor::route::Route;

        for round in 0..8_u64 {
            let log = Log::default();
            let kernels = serving();
            let (runner_a, (a_entered, a_release)) =
                cold_runner(background, "rank-a", &kernels, &log);
            let (runner_b, (b_entered, b_release)) =
                cold_runner(background, "rank-b", &kernels, &log);

            let wm = Watermark::new(GROUP, 2, Vec::new());
            let worker_a = Arc::new(spawn(
                background,
                vec![Box::new(runner_a)],
                &kernels,
                &wm,
                0,
                &[DEVICE, HOST],
            ));
            let worker_b = Arc::new(spawn(
                background,
                vec![Box::new(runner_b)],
                &kernels,
                &wm,
                1,
                &[DEVICE, HOST],
            ));
            let route = Route::new(
                vec![wm],
                vec![Arc::clone(&worker_a), Arc::clone(&worker_b)],
                Vec::new(),
            )
            .unwrap();
            let cold = Bucket::decode(8, true);

            // Batch 1 triggers round-1 capture on both local ranks (avoid `REFUSED == 13`).
            let base_id = 100 + round * 100;
            output_of(&route.submit(batch(base_id, "decode", 6)).unwrap());
            assert_eq!(a_entered.recv_timeout(LONG).unwrap(), cold);
            assert_eq!(b_entered.recv_timeout(LONG).unwrap(), cold);

            // `rank-a` succeeds (`Stashed`), `rank-b` hits transient OOM twice (`TransientRetry`),
            // triggering `dispatch_install(Discard { permanent: false })`. Immediately flood Batch 2
            // without calling `wait_cold_settled()` to hit the `group.next` unlock boundary directly.
            a_release.send(Ok(())).unwrap();
            b_release
                .send(Err(Error::Resource("CUDA_ERROR_OUT_OF_MEMORY attempt 1")))
                .unwrap();
            assert_eq!(b_entered.recv_timeout(LONG).unwrap(), cold);
            b_release
                .send(Err(Error::Resource("CUDA_ERROR_OUT_OF_MEMORY attempt 2")))
                .unwrap();

            // Keep submitting cold-bucket batches until `rank-a` (which was `Stashed` and can only
            // re-admit strictly after executing `Discard`) enters round-2 capture. Release any `rank-b`
            // capture entering `cold_gate` along the way so a pre-`Discard` batch that raced ahead of
            // `dispatch_install(Discard)` never stalls `rank-b`'s capture thread on the gate.
            let mut next_id = base_id + 1;
            loop {
                output_of(&route.submit(batch(next_id, "decode", 6)).unwrap());
                next_id += 1;
                while b_entered.try_recv().is_ok() {
                    b_release.send(Ok(())).unwrap();
                }
                if let Ok(bucket) = a_entered.try_recv() {
                    assert_eq!(bucket, cold);
                    break;
                }
                if let Ok(bucket) = a_entered.recv_timeout(Duration::from_millis(5)) {
                    assert_eq!(bucket, cold);
                    break;
                }
                assert!(
                    next_id < base_id + 64,
                    "round {round}: rank-a never re-admitted round-2 capture after Discard"
                );
            }

            a_release.send(Ok(())).unwrap();
            let settled = Arc::new(std::sync::atomic::AtomicBool::new(false));
            let settled_bg = Arc::clone(&settled);
            let b_drainer = std::thread::spawn(move || {
                while !settled_bg.load(Ordering::Acquire) {
                    if b_entered.recv_timeout(Duration::from_millis(5)).is_ok() {
                        let _ = b_release.send(Ok(()));
                    }
                }
            });
            route.wait_cold_settled();
            settled.store(true, Ordering::Release);
            b_drainer.join().unwrap();

            // Verification batch must replay the activated graph on BOTH ranks (no orphaned stash).
            let verify_id = next_id;
            output_of(&route.submit(batch(verify_id, "decode", 6)).unwrap());
            let recorded = entries(&log);
            assert!(
                recorded
                    .iter()
                    .any(|e| e == &format!("rank-a: execute {verify_id} at generation 1 (graph)"))
                    && recorded
                        .iter()
                        .any(|e| e
                            == &format!("rank-b: execute {verify_id} at generation 1 (graph)")),
                "round {round}: both local ranks must activate graph after concurrent Discard + \
                 re-admit (no orphaned cold_handles): {recorded:?}"
            );

            drop(route);
            worker_a.close_queue();
            worker_b.close_queue();
            drop(worker_a);
            drop(worker_b);
        }
    })
}

/// Regression for remote multi-rank peer `ColdRoundPhase::Discarding` Race B (`upstream.rs` +
/// `route.rs`): on a remote peer host owning multiple local workers with asymmetric warmup, when a
/// fast cold worker completes `InstallCold(Discard { permanent: false })`, runs the next batch, and
/// emits a round-2 `ColdAdmitted` while a slower warm sibling worker on the same host has not yet
/// completed `Discard`, the peer MUST defer that round-2 `ColdAdmitted` strictly AFTER its merged
/// `InstallCold(Discard)` reply on the wire so the scheduler never drops it or orphans the stash.
#[test]
fn remote_multi_rank_peer_asymmetric_warmup_defers_round_two_admit_after_discard_reply() {
    platform::background::run(platform::Admission::Immediate, |background| {
        use crate::executor::messages::{
            FromPeer, MainProcessRequest, MainProcessResponse, ToPeer,
        };
        use crate::executor::peers::{Liveness, accept, register};
        use crate::executor::route::Route;
        use crate::executor::upstream::Upstream;

        let log = Log::default();
        let kernels = serving();
        let listener = service::Listener::bind(&"127.0.0.1:0".parse().unwrap()).unwrap();
        let address = listener.endpoint().to_string();

        let (fast_runner, (fast_entered, fast_release)) =
            cold_runner(background, "peer-fast", &kernels, &log);
        let (warm_held_tx, warm_held_rx) = crossbeam_channel::unbounded::<u64>();
        let (warm_release_tx, warm_release_rx) = crossbeam_channel::bounded::<()>(0);
        let (close_peer, peer_closed) = crossbeam_channel::bounded::<()>(1);

        let peer_addr = address.clone();
        let peer_kernels = Arc::clone(&kernels);
        let peer_log = Arc::clone(&log);
        let peer_thread = platform::background::spawn(
            std::thread::Builder::new(),
            platform::Admission::Immediate,
            move |background| {
                let channel = register(&peer_addr, 1, 44, LONG).unwrap();
                let mut warm_runner =
                    LoggingRunner::new("peer-warm", "decode", Arc::clone(&peer_kernels), &peer_log);
                warm_runner.report_cold = true;
                warm_runner.held = Some((vec![2], warm_held_tx, warm_release_rx));

                let peer_wm = Watermark::new(GROUP, 2, Vec::new());
                let fast_worker = Arc::new(spawn(
                    background,
                    vec![Box::new(fast_runner)],
                    &peer_kernels,
                    &peer_wm,
                    0,
                    &[DEVICE, HOST],
                ));
                let warm_worker = Arc::new(spawn(
                    background,
                    vec![Box::new(warm_runner)],
                    &peer_kernels,
                    &peer_wm,
                    1,
                    &[DEVICE, HOST],
                ));
                // Asymmetric warmup: `peer-warm` already has `decode/8` active while `peer-fast` is cold.
                output_of(
                    &warm_worker
                        .warm_up(crate::runner::buckets::WarmupProfile::Cold)
                        .unwrap(),
                );
                let peer_route = Route::new(
                    vec![peer_wm],
                    vec![Arc::clone(&fast_worker), Arc::clone(&warm_worker)],
                    Vec::new(),
                )
                .unwrap();
                let liveness = Liveness::new(Arc::new(|| {}));
                let upstream =
                    Upstream::serve_jobs(channel, Arc::new(peer_route), liveness).unwrap();
                let _ = peer_closed.recv();
                upstream.close();
                fast_worker.close_queue();
                warm_worker.close_queue();
                drop(fast_worker);
                drop(warm_worker);
            },
        )
        .unwrap();

        let (_, mut channel) = accept(&listener, 1, 44, LONG).unwrap().pop().unwrap();
        let cold = Bucket::decode(8, true);

        // 1. Enable staged cold install on the multi-rank peer host.
        channel
            .deliver(&ToPeer {
                id: 1,
                request: MainProcessRequest::StageColdInstall { group: GROUP },
            })
            .unwrap();
        let stage_reply = channel.recv::<FromPeer>(LONG).unwrap().unwrap();
        assert_eq!(stage_reply.id, 1);

        // 2. Batch 1 hits cold `decode/8`: `peer-fast` admits round 1 and stashes its graph.
        channel
            .deliver(&ToPeer {
                id: 2,
                request: MainProcessRequest::Submit {
                    sequence: 1,
                    pass: false,
                    coordinated: false,
                    batch: Box::new(batch(1, "decode", 6)),
                },
            })
            .unwrap();
        assert_eq!(fast_entered.recv_timeout(LONG).unwrap(), cold);
        let mut saw_round1_admit = false;
        let mut saw_batch1_reply = false;
        while !(saw_round1_admit && saw_batch1_reply) {
            let frame = channel.recv::<FromPeer>(LONG).unwrap().unwrap();
            match frame {
                FromPeer {
                    id: 0,
                    response:
                        MainProcessResponse::ColdAdmitted {
                            group,
                            generation,
                            key,
                        },
                } => {
                    assert_eq!(group, GROUP);
                    assert_eq!(generation, 1);
                    assert_eq!(key, (0, cold.clone()));
                    saw_round1_admit = true;
                }
                FromPeer { id: 2, .. } => saw_batch1_reply = true,
                other => panic!("unexpected frame during batch 1: {other:?}"),
            }
        }
        // Finish round-1 capture on `peer-fast` so `peer-fast` transitions to `ColdState::Stashed`.
        fast_release.send(Ok(())).unwrap();
        channel
            .deliver(&ToPeer {
                id: 3,
                request: MainProcessRequest::ColdReady {
                    group: GROUP,
                    generation: 1,
                    key: (0, cold.clone()),
                },
            })
            .unwrap();
        assert_eq!(channel.recv::<FromPeer>(LONG).unwrap().unwrap().id, 3);

        // 3. Submit Batch 2 (`decode/2`) which pauses ONLY `peer-warm` via `held`, while `peer-fast`
        //    finishes Batch 2 immediately.
        channel
            .deliver(&ToPeer {
                id: 4,
                request: MainProcessRequest::Submit {
                    sequence: 2,
                    pass: false,
                    coordinated: false,
                    batch: Box::new(batch(2, "decode", 2)),
                },
            })
            .unwrap();
        assert_eq!(warm_held_rx.recv_timeout(LONG).unwrap(), 2);

        // 4. Send `InstallCold(Discard { permanent: false })` (id = 99) immediately followed by
        //    Batch 3 (`decode/6`). `peer-fast` executes `Discard` (clearing its `Stashed` state),
        //    runs Batch 3, and enters round-2 capture (`fast_entered.recv_timeout(LONG)` proves
        //    `peer-fast` already fired its round-2 `ColdAdmitted` while `peer-warm` is STILL blocked
        //    in Batch 2 BEFORE its own `Discard`).
        channel
            .deliver(&ToPeer {
                id: 99,
                request: MainProcessRequest::InstallCold {
                    group: GROUP,
                    generation: 1,
                    key: (0, cold.clone()),
                    action: crate::worker::completion::ColdInstallAction::Discard {
                        permanent: false,
                    },
                },
            })
            .unwrap();
        channel
            .deliver(&ToPeer {
                id: 5,
                request: MainProcessRequest::Submit {
                    sequence: 3,
                    pass: false,
                    coordinated: false,
                    batch: Box::new(batch(3, "decode", 6)),
                },
            })
            .unwrap();
        assert_eq!(
            fast_entered.recv_timeout(LONG).unwrap(),
            cold,
            "peer-fast must clear its stash on Discard and immediately admit round-2 capture on Batch 3"
        );

        // 5. Release `peer-warm` from Batch 2 so `peer-warm` runs `Discard` and Batch 3, and verify
        //    the exact wire ordering: the merged `InstallCold(Discard)` reply (id = 99) MUST arrive
        //    STRICTLY BEFORE the deferred round-2 `ColdAdmitted` (id = 0)!
        drop(warm_release_tx);
        let mut discard_reply_pos = None;
        let mut round2_admit_pos = None;
        let mut seq = 0usize;
        while discard_reply_pos.is_none() || round2_admit_pos.is_none() {
            let frame = channel.recv::<FromPeer>(LONG).unwrap().unwrap();
            match frame {
                FromPeer { id: 99, .. } => discard_reply_pos = Some(seq),
                FromPeer {
                    id: 0,
                    response:
                        MainProcessResponse::ColdAdmitted {
                            group,
                            generation,
                            key,
                        },
                } => {
                    assert_eq!(group, GROUP);
                    assert_eq!(generation, 1);
                    assert_eq!(key, (0, cold.clone()));
                    round2_admit_pos = Some(seq);
                }
                FromPeer { id: 4 | 5, .. } => {}
                other => panic!("unexpected frame after releasing peer-warm: {other:?}"),
            }
            seq += 1;
        }
        assert!(
            discard_reply_pos.unwrap() < round2_admit_pos.unwrap(),
            "peer MUST defer round-2 ColdAdmitted strictly AFTER merged InstallCold(Discard) reply \
             (discard_reply_pos={discard_reply_pos:?}, round2_admit_pos={round2_admit_pos:?})"
        );

        // Cleanly release round-2 capture and shut down peer.
        fast_release.send(Ok(())).unwrap();
        let _ = close_peer.send(());
        drop(channel);
        peer_thread.join().unwrap();
    })
}

mod group;

/// A measured shape computes in its runner's region when its forwards fit there after the block
/// of call state the region holds, and takes a region of its own when its calls keep more state
/// than that block or when its forwards do not fit after it.
#[test]
fn a_shape_takes_its_own_region_when_its_call_state_or_its_forwards_outgrow_the_runners() {
    use ops::allocator::ALIGNMENT;

    let shape = |state: u64, rest: u64, (region, held_state): (u64, u64)| {
        let mut profiles = crate::runner::graphs::Profiles::default();
        profiles.plan_peaks(&std::collections::HashMap::new(), state);
        super::Measured {
            keys: BTreeSet::new(),
            profiles,
            // The shape's own region: its call state, then its input tensors and allocations.
            peak: state.next_multiple_of(ALIGNMENT) + rest,
            values: 0,
            planning: 0,
            region,
            region_base: 0,
            held_state,
            pages: 0,
            private: 0,
        }
    };
    let held = 4 * ALIGNMENT;

    // Its state fits the held block and its forwards fit after it.
    assert!(!shape(held, 10 * ALIGNMENT, (14 * ALIGNMENT, held)).needs_region());
    // Less state than the block holds: its forwards still follow the whole block.
    assert!(shape(ALIGNMENT, 10 * ALIGNMENT, (12 * ALIGNMENT, held)).needs_region());
    assert!(!shape(ALIGNMENT, 10 * ALIGNMENT, (14 * ALIGNMENT, held)).needs_region());
    // More state than the block holds, though its peak fits the region.
    assert!(shape(held + 1, 2 * ALIGNMENT, (14 * ALIGNMENT, held)).needs_region());
    // Forwards that do not fit.
    assert!(shape(held, 11 * ALIGNMENT, (14 * ALIGNMENT, held)).needs_region());
}

#[test]
fn worker_join_gate_defers_while_active_and_flushes_highest_round_when_idle() {
    let join_batch = |id: u64| ScheduleOutput {
        id: BatchId(id),
        group: GROUP,
        function: Cow::Borrowed(FUNCTIONS[0]),
        kernels: 1,
        schedule: 1,
        revision: 0,
        copy_budget: BUDGET,
        shape: BatchShape::expert_join_as(FUNCTIONS[0]),
        requests: Vec::new(),
        columns: Columns::default(),
        media: Vec::new(),
        new_slots: Vec::new(),
    };

    platform::background::run(platform::Admission::Immediate, |background| {
        let log: Log = Arc::new(Mutex::new(Vec::new()));
        let (worker, _) = worker(background, &["r0"], &log);

        // While the scheduler reports active in-flight real batches, fallback joins are deferred
        // and coalesced to the highest round instead of stealing worker turns.
        worker.set_scheduler_active(true);
        for round in [10, 12, 11] {
            let sub = worker.join(join_batch(round)).unwrap();
            let _ = returned_by(&sub);
        }

        // Submitting and awaiting a real batch proves none of the deferred joins ran while active.
        let sub1 = worker.submit(1, batch(1, FUNCTIONS[0], 1)).unwrap();
        let _ = returned_by(&sub1);

        let during_active = lock(&log).clone();
        assert!(
            during_active.iter().all(|entry| !entry.contains("10")
                && !entry.contains("11")
                && !entry.contains("12")),
            "no deferred join may run while scheduler is active, got {during_active:?}"
        );

        // Transitioning to inactive flushes only the highest deferred round (12).
        // Submitting a follow-up join (14; 13 is `REFUSED` in `LoggingRunner`) while inactive runs
        // strictly behind the flushed join (12) in FIFO order, synchronizing completion
        // deterministically.
        worker.set_scheduler_active(false);
        let sub2 = worker.join(join_batch(14)).unwrap();
        let _ = returned_by(&sub2);

        let after_idle = lock(&log).clone();
        assert!(
            after_idle.iter().any(|entry| entry.contains("12")),
            "highest deferred join (12) must flush when scheduler goes inactive, got {after_idle:?}"
        );
        assert!(
            after_idle
                .iter()
                .all(|entry| !entry.contains("10") && !entry.contains("11")),
            "superseded deferred joins (10, 11) must not execute, got {after_idle:?}"
        );
    });
}
