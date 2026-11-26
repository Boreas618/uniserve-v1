//! `Worker`: one thread per device, the only issuer of work on the device's streams.
//!
//! Every other thread of the engine reaches a device through its worker's [`Queue`]: the
//! scheduler submits a batch, maps a completion of the buffer pool or has a request stamped, the
//! control thread a generation to prepare or switch to, a memory owner a copy it decided on. The
//! worker thread takes the jobs one at a time in the order they were submitted and calls the
//! device's runners, which nothing else calls. A stream's order is therefore the order of the
//! jobs, and a job that must run with nothing in flight on the device only has to be a job.
//!
//! ## Jobs
//!
//! A [`Job`] is one of:
//!
//! - a **batch to execute**, through the runner that serves the batch's phase
//!   ([`Runner::execute`]), under the number the engine gave it among the group's jobs. An
//!   expert-union member with no tokens of its own serves its part of a peer's step as a batch of
//!   variant `ExpertJoin`, which the stepping peer submits through [`Worker::join`] and which
//!   takes no number: it addresses no device block table. A batch another rank of the group runs
//!   alone is **passed**: the rank takes its number and runs nothing. A batch whose work runs on
//!   beyond its runner's call takes two turns: the first starts the work ([`Runner::start`]) and
//!   the job is held aside until the work ended, the second ends the batch
//!   ([`Runner::execute`]); the jobs behind it run in between, and its number stays open across
//!   them. Such work is a media request's reading, encoding and muxing on its runner's thread
//!   pool, which the second turn writes out, and a token step the device computes while the
//!   worker issues the next batch behind it, which the second turn reads;
//! - a **shadow batch** of the generation being prepared: one paired forward
//!   ([`Graphs::compare_detached`](crate::runner::graphs::Graphs::compare_detached)) in which every call of a
//!   function the generation changes is computed by both sides on the same inputs. It reads the
//!   device block tables, so it takes a number;
//! - a completion of the buffer pool to **map** into the rank's device block tables, and
//!   requests to **stamp** ([`BlockTables`]);
//! - the **capture** of the runners' buckets (warm-up), which hands them to the capture thread;
//! - a generation to **prepare**, which hands its buckets to the capture thread; a bucket the
//!   capture thread **captured**, which is installed in its runner's graphs; buckets to
//!   **switch** to a prepared generation ahead of the others, or the generation to switch to
//!   whole; a generation to **commit** and to **roll back**, each on every runner of the device;
//! - a **wait** for stream events, which deferred storage release hangs on;
//! - a **control operation**: a closure the worker calls with its runners. This is how a
//!   memory owner or the engine runs what must happen at a batch boundary, with nothing in
//!   flight on the device: suspending and restoring graph storage, an expert commit. Work a
//!   storage owner decides on another thread is issued this way too, so nothing but the worker
//!   issues on the device's streams.
//!
//! ## The capture thread
//!
//! Every worker starts a capture thread beside its own ([`capture`]), over a second instance of
//! each runner's forward (`Runner::capturer`). Warm-up and a generation's preparation hand it
//! their buckets, the most replayed first: it examines, rehearses and captures each on streams
//! of its own while the worker serves, and hands each graph back as a job, which the worker
//! installs between two batches. What is installed is ready ([`Worker::ready`]): a bucket
//! switches to a prepared generation once every rank of the groups that hold it is ready for
//! it, by a job each rank takes between the same two batches ([`Worker::switch_buckets`]), and
//! a batch replays the newest graph of its bucket at or below what its bucket switched to and
//! its kernel stamp (`Batch::kernels`), so every rank replays it with graphs of one
//! generation.
//!
//! A generation of other graph options (other buckets, candidates or drafts) prepares each
//! runner's shape under them beside the serving one ([`Runner::reshape`]) and hands the capture
//! thread every bucket of the shape, with forward instances of the shape for the work; every
//! runner then switches to its shape whole, at one job ([`Worker::switch`]), keeps the shape it
//! replaced until the commit and serves it again after a rollback. Once a shape committed, the
//! capture thread captures over instances of it.
//!
//! A generation of other modules keeps every runner's shape and graphs ([`Change::Model`]): the
//! worker profiles each runner's buckets with the generation's model over the runner's region
//! ([`Worker::profile`]), each runner computes the generation with the model beside the serving
//! one ([`Runner::prepare_model`]), and the capture thread captures again, over instances that
//! compute with the model, only the buckets whose launches it changes. A switch to the
//! generation whole holds the buckets whose captures are not installed, or that every rank has
//! not switched yet, on the kept generation until each switches ([`Worker::switch_buckets`]); the
//! commit switches the last of them. Once the generation committed, the capture thread captures
//! over instances of the model that serves.
//!
//! ## The device block tables and the sequences
//!
//! The worker thread owns the rank's [`BlockTables`]. A completion the scheduler maps and a
//! request it has stamped are jobs, so a batch sees exactly the entries of the jobs before it:
//! "before the group's next batch launches" is the queue's order. Before each batch the worker
//! hands every runner the table's changes and starts the queued copies the copy budget admits;
//! when the batch has ended it applies the `Finish` of each copy it ran and returns it, stamped
//! with the batch's number, with the batch's output.
//!
//! ## Copies
//!
//! A copy the buffer pool's `Copy` queues starts with a later numbered batch that every rank of
//! the group runs, on the device's copy stream, and the batch's end covers it. The copy budget
//! bounds the bytes the copies started with one batch move together (`worker_config.copy_budget`,
//! [`proto::config::DEFAULT_COPY_BUDGET`] unless the deployment states its own): a batch
//! starts the oldest queued copies, in the order they were queued, while their bytes stay within
//! the budget, and the first copy that would pass it waits, with every copy behind it, for a
//! later batch. A copy larger than the budget starts alone, as the only copy of its batch. The
//! bytes are those [`BlockTables::queued_copies`] counts over the group's ranks, and the budget is
//! the one the batch carries ([`Batch::copy_budget`], of the step values it was assembled under),
//! so every rank of a group starts the same copies with the same batch and returns the same
//! `Finish`es, and a change of the budget takes effect with the next step's batches.
//!
//! Each copy a batch starts is run by a runner whose memory holds both runs of each of its pairs
//! ([`Runner::maps`]), whichever runner serves the batch: the batch's own when it does, otherwise
//! the first that does (`crate::runner`, "Which runner runs a copy"). The batch ends with the
//! copies: once its runner returned, the worker waits for the copies of every runner it passed
//! some to ([`Runner::wait_copies`]) before it applies their `Finish`. A copy is reported run
//! when its runner issued it, and failed when the runner refused it or no runner maps it.
//!
//! No copy runs outside a batch. A group whose worker holds copies not yet finished, and for
//! which a step formed no other batch, is sent a batch with no rows (the architecture documentation
//! §2.1): it takes its number, hands the runners the tables' changes and starts the copies the
//! budget admits like any batch, and runs no forward; its runner ends the copies and returns an
//! output with no calls. A batch whose runner fails after copies started with it reports each of
//! them failed: once the device has passed what the batch issued, the batch's failure carries
//! their `Finish { ok: false }`, stamped with the batch ([`Error::Copies`]).
//!
//! The rank counts the numbered jobs it has *launched* (the stamp a request gets when the rank
//! applies it) and the ones it has *ended*: the last number whose job, and every earlier one,
//! completed on the device. It states its ended sequence to the group's [`Sequences`] before the
//! job's submission completes, so the group's `completed` word has passed a batch by the time its
//! output is read. A numbered job that failed counts as ended only once the device has passed
//! everything the runners issued; while that is unknown, nothing after it counts as ended either.
//!
//! ## Completion and waiting
//!
//! A job's [`Submission`] completes when the worker has performed the job: for a batch, when
//! the runner returned its output, which it does once the device completed the batch. The
//! worker never polls: an idle worker blocks on its queue, and what must wait for the device
//! waits on a stream event ([`Graphs::wait`](crate::runner::graphs::Graphs::wait),
//! `platform::Event::synchronize`).
//!
//! ## Failure
//!
//! A failed job posts its error with the work that was in flight
//! ([`crate::worker::Error::InFlight`]), and the jobs behind it still run. The exception is a
//! device whose context reports a sticky error, which no later launch survives: the worker checks
//! the context after a failure and from then on fails every job with that error without issuing it.
//! A sticky error surfaces at the worker's own wait on its stream's event, which returns it as soon
//! as the context faults, so that wait is where the device states it: the worker records the error
//! as its device's fault and tells whoever subscribed ([`Worker::on_fault`]), and the control
//! thread fails the epoch then, whatever job of another device waits behind the failure.
//!
//! ## What execution owns
//!
//! A model computes on tensors and holds no runtime object. Everything else a forward needs is
//! the worker's and its runners':
//!
//! - the execution context a forward computes under, installed on the worker's thread around
//!   each model call (`ops::Context::enter`);
//! - the tensors a forward starts from: a runner's input tensors at fixed addresses, the weights
//!   as retained storage, and the cache planes and recurrent state as external tensors;
//! - the captured graphs, their buckets and the generations of kernels they launch;
//! - the token selection that ends a causal forward.
//!
//! ## Rules every module keeps
//!
//! - One worker thread issues all work of a device, and nothing but that thread touches the
//!   device's streams.
//! - No host callback is placed on a stream or in a graph: a replay's host values reach the
//!   device as input copies issued before the graph's launch.
//! - Whatever must wait for the device waits on a stream event, never by polling.
//! - Addresses a captured graph reads stay fixed for as long as the graph exists.
//! - The ranks of a group capture the same buckets in the same order.
//!
//! ## The parts
//!
//! | Module | Holds |
//! | --- | --- |
//! | [`queue`] | [`Queue`]: the jobs in submission order, the job in flight, the close |
//! | [`sequences`] | [`Sequences`]: the ended sequences of a group's ranks and its `completed` word |
//! | [`watchdog`] | [`Watchdog`](watchdog::Watchdog): when the control thread looks at the jobs in flight, and which it reports |
//! | [`capture`] | The capture thread, and the readiness of what it captured |
//! | [`completion`] | How an operation ended, the completion its waiters share, and the submission of a job to a worker or to every rank of a group |
//! | [`error`] | The one error of device work |

pub(crate) mod capture;
pub mod completion;
pub use crate::error::{Error, Result};
pub(crate) mod queue;
pub(crate) mod sequences;
pub(crate) mod shadow;
mod thread;
pub(crate) mod watchdog;

use self::thread::Thread;

use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::ffi::CStr;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use crossbeam_channel::Receiver;
use ops::Generation;
use platform::DeviceId;
use service::lock;
use storage::runtime::{Completion, GroupId, Request, RequestId};

use crate::batch::{Batch, BatchId, Shape};

use self::completion::{Status, Submission, Waker};

/// The fault of a worker's device: settled once, failed with the sticky error the worker found on
/// its context, and never otherwise. Its subscribers are told when it settles.
pub(super) type Fault = self::completion::Completion<Waker, (), platform::Error>;
pub(crate) use self::queue::Queue;
pub use self::sequences::Sequences;
use crate::memory::tables::BlockTables;
use crate::runner::buckets::Bucket;
use crate::runner::graphs::{Graph, Launches};
use crate::runner::step::Scratch;
use crate::runner::{GraphOptions, Runner};

use self::capture::{Capturer, Key, Readiness};

/// The copies one batch started: the request of each, in the order they were queued, with
/// whether it was issued; and the runners, by index, that were passed copies, whose copies the
/// batch's end waits for.
/// What starting the copies of a batch returned: each copy's request and whether its runner
/// issued it, the runners that still require synchronous [`Runner::wait_copies`] at batch end,
/// and the asynchronous per-batch [`CopyWait`] handles that an overlapping batch hands to its
/// lander thread.
pub(super) type Started = (
    Vec<(RequestId, bool)>,
    Vec<usize>,
    Vec<Arc<crate::runner::CopyWait>>,
);

/// How often a rank states with a batch result what its serving forwards accumulated beside the
/// batches: their operator launches (`ForwardStats::kernel_launches`) and the tokens their routed
/// layers' experts took (`ForwardStats::expert_tokens`). The daemon's statistics period.
pub(super) const COUNT_PERIOD: std::time::Duration = std::time::Duration::from_secs(1);

/// What a kernel generation of other graph options prepares of a worker's runners
/// ([`Worker::prepare`], [`Runner::reshape`]): the options, and for each runner, by its index
/// among the worker's, the region its shape's graphs take (`None` for the runner's own) and the
/// bytes of the input values of one replay of the shape ([`Measured`]). A runner whose
/// computation no option shapes takes the generation in its graphs.
pub(crate) struct Reshape {
    pub(crate) options: GraphOptions,
    /// The model the generation loaded for its shapes: the serving checkpoint with its drafter
    /// loaded or released, or opened in another deployment module; `None` for shapes of the
    /// serving model.
    pub(crate) model: Option<crate::runner::model::Model>,
    pub(crate) regions: Vec<(Option<platform::DeviceRange>, u64)>,
    /// Whether every bucket of the runners the options shape nothing of is captured again as
    /// well: CUPTI samples the graphs' program counters otherwise than for the serving ones.
    pub(crate) recapture: bool,
    /// The functions the generation's model changes, by the paths their kernels are registered
    /// at: what the generation's paired forwards compute with both sides.
    pub(crate) compared: Vec<String>,
}

/// What a kernel generation changes of a worker's runners beside their kernels
/// ([`Worker::prepare`]).
pub(crate) enum Change {
    /// Nothing else: every bucket a runner serves from a graph is examined under the
    /// generation's kernels, and captured again where they launch other images.
    Kernels,
    /// Other graph options, which prepare each runner's shape under them ([`Reshape`]).
    Shapes(Arc<Reshape>),
    /// Another model over the serving shapes: the model a generation of other modules loaded
    /// over the serving weights, with what profiling each runner's buckets with it found
    /// ([`Replacement`]).
    Model(Box<Replacement>),
    /// The serving model, its modules byte for byte, with other kernel sources ([`Sources`]):
    /// every graph keeps its launches, and those that launch a module compiled from a changed
    /// source are copied with their kernel nodes launching the new modules.
    Sources(Arc<Sources>),
}

/// What a generation of other kernel sources changes of a worker's runners ([`Change::Sources`]):
/// the key of each serving module compiled from a changed source, mapped to the key the
/// generation compiles it under (`ops::Generation::replaced`), and the functions whose calls
/// launch those modules with the update's tolerance, which its paired forwards compare.
pub(crate) struct Sources {
    pub(crate) replaced: BTreeMap<compile::Key, compile::Key>,
    pub(crate) compared: Vec<String>,
}

/// What a kernel generation of other modules prepares of a worker's runners ([`Change::Model`]):
/// the model it loaded, and for each runner, by its index among the worker's, its serving shape
/// profiled with the model over the runner's region ([`Worker::profile`]). Each runner keeps its
/// graphs: the buckets whose launches the model changes are captured again beside them, and
/// every other one keeps its graph.
pub(crate) struct Replacement {
    pub(crate) model: crate::runner::model::Model,
    /// `None` for a runner whose computation no model of the rank concerns.
    pub(crate) runners: Vec<Option<Profiled>>,
    /// Whether every bucket is captured again, whatever its launches: CUPTI samples the graphs'
    /// program counters otherwise than for the serving ones.
    pub(crate) recapture: bool,
    /// The functions the model changes, as [`Reshape::compared`].
    pub(crate) compared: Vec<String>,
}

/// The generation a profile run of a generation keys its modules under: `serving`, the
/// generation a runner serves, with `sources`, the kernel sources of the generation's packages,
/// when they are stated.
fn keyed(
    serving: Arc<Generation>,
    sources: Option<&Arc<ops::compute::Sources>>,
) -> Arc<Generation> {
    match sources {
        Some(sources) => Arc::new(
            serving
                .next(serving.number())
                .with_sources(Arc::clone(sources)),
        ),
        None => serving,
    }
}

/// One runner's serving shape computing with a generation's model, profiled over the runner's
/// region ([`Worker::profile`]): what decides which of its buckets are captured again.
pub(crate) struct Profiled {
    /// The capture and rehearsal instances computing with the model, whose meta forwards stated
    /// the launches: the capture thread captures the changed buckets over them.
    pub(crate) instances: capture::Pair,
    /// The buckets whose launches differ from those of the graph each serves from (or that have
    /// none), with the graph's launches, in the order the runner states them: what the capture
    /// thread captures again.
    pub(crate) changed: Vec<(Bucket, Option<Launches>)>,
    /// Every launch-table entry the model's forwards of every bucket, eager ones and paired ones
    /// included, launch, as `(operator, entry)`: the modules a generation loads before its
    /// captures and its shadow pass.
    pub(crate) keys: BTreeSet<(Cow<'static, str>, String)>,
    /// The kernel paths of the calls whose launches differ, in a bucket the runner serves from a
    /// graph: the functions the model changes, which its paired forwards compare.
    pub(crate) paths: BTreeSet<String>,
    /// Whether every forward of the model fits the runner's region and the host values of a
    /// replay fit a slot of its input buffer: a model that does not computes in a shape of its
    /// own ([`Change::Shapes`]).
    pub(crate) fits: bool,
}

/// The graphs a generation update captures again on one worker, for what it takes beside the
/// serving graphs ([`Worker::update_bytes`]).
#[derive(Clone, Debug)]
pub(crate) enum Recaptured {
    /// Every bucket of every runner.
    Every,
    /// These buckets, by the runner's index among the worker's.
    Buckets(Vec<BTreeSet<Bucket>>),
    /// The buckets the worker's generation of other kernel sources copies or captures again
    /// (`Graphs::retarget_bytes`): its generation, and the keys of the serving modules compiled
    /// from a changed source mapped to the keys it compiles them under.
    Sources(Arc<Generation>, Arc<BTreeMap<compile::Key, compile::Key>>),
    /// The buckets whose graphs launch a module of a key `replaced` maps, each copied
    /// (`Graphs::named_bytes`): what a generation of other kernel sources takes before its
    /// modules are compiled.
    Named(Arc<BTreeMap<compile::Key, compile::Key>>),
}

/// One runner's shape under a generation's graph options, measured by a profile run of its
/// forward over graphs that hold no device ([`Worker::measure`]).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct Measured {
    /// The kernels the shape launches, as `(operator, key)`.
    pub(crate) keys: BTreeSet<(Cow<'static, str>, String)>,
    /// The bytes of the region the shape's forwards allocate in, its input tensors included
    /// (`Graphs::peak`).
    pub(crate) peak: u64,
    /// The bytes of host values one replay of the shape copies (`Graphs::input_peak`).
    pub(crate) values: u64,
    /// The bytes of the runner's region now: a shape whose peak it holds computes in it.
    pub(crate) region: u64,
    /// The base device address of the runner's region now, identifying its entry in the rank's
    /// graph pool (`GraphPool::runner_of`); zero on the meta backend.
    pub(crate) region_base: u64,
    /// The device bytes the shape takes beside what serves until its generation commits: its
    /// graphs' instantiations at the serving graphs' mean, a rehearsal's memory, the storage it
    /// does not share, and its region when the runner's does not hold it.
    pub(crate) extra: u64,
}

/// A control operation: what the worker calls with its runners at a batch boundary, with
/// nothing in flight on the device. The runners are in the order the worker was given them,
/// so `RunnerId(index)` names `runners[index]`.
pub(crate) type Operation = Box<dyn FnOnce(&mut [Box<dyn Runner>]) -> Result<()> + Send>;

/// Completion gate shared between local workers of a multi-rank group when a job runs on a
/// subset of local ranks while sibling ranks pass it (for example `encode_image` running on rank
/// 0 of a TP group). Passing ranks wait on the gate before entering the next collective batch so
/// their GPUs do not spin inside a cross-GPU collective while a sibling rank is executing eager
/// CUDA allocations, synchronous HtoD copies, or cubin loads on the same process's driver lock.
#[derive(Clone)]
pub(crate) struct PassGate {
    remaining: Arc<(Mutex<usize>, Condvar)>,
}

impl PassGate {
    /// Creates a gate expecting `running` local workers to complete before it opens.
    pub(crate) fn new(running: usize) -> (Self, Vec<PassGuard>) {
        let remaining = Arc::new((Mutex::new(running), Condvar::new()));
        let gate = Self {
            remaining: Arc::clone(&remaining),
        };
        let guards = (0..running)
            .map(|_| PassGuard {
                remaining: Arc::clone(&remaining),
            })
            .collect();
        (gate, guards)
    }

    /// Blocks until every guarded local worker has completed or dropped its job.
    pub(crate) fn wait(&self) {
        let (lock, condvar) = &*self.remaining;
        let mut count = service::lock(lock);
        while *count > 0 {
            count = condvar
                .wait(count)
                .unwrap_or_else(|poisoned| poisoned.into_inner());
        }
    }
}

/// RAII release token held by a local worker running a subset-dispatched job; decrements the
/// associated [`PassGate`] on normal completion, failure, or shutdown drop.
pub(crate) struct PassGuard {
    remaining: Arc<(Mutex<usize>, Condvar)>,
}

impl Drop for PassGuard {
    fn drop(&mut self) {
        let (lock, condvar) = &*self.remaining;
        let mut count = service::lock(lock);
        *count = count.saturating_sub(1);
        if *count == 0 {
            condvar.notify_all();
        }
    }
}

/// The streams of each kind a worker makes for each runner (and each group's side streams) at
/// its start for the generation updates beside serving to take ([`Worker::spawn`]): an update's
/// profile instances, its model's instance and the capture instances its commit renews take a
/// stream each beside the ones the worker's start made.
const STREAMS_RESERVED: usize = 4;

/// One job of a worker's queue.
pub(crate) enum Job {
    /// Execute one batch through the runner that serves its phase. `sequence` is the batch's
    /// number among the group's jobs that address its device block tables; an expert join has
    /// none.
    Execute {
        batch: Arc<Batch>,
        sequence: Option<u64>,
        guard: Option<PassGuard>,
    },
    /// End `batch`, numbered `sequence`, whose host work its runner started and which ended:
    /// the runner writes what the work produced, and the batch ends with the copies that started
    /// with it.
    Resume {
        batch: Arc<Batch>,
        sequence: u64,
        /// The copies that started with the batch, and the runners that issued them.
        copies: Started,
        /// The batch's wait in the queue, and when its first turn began.
        queued: (Duration, Instant),
        guard: Option<PassGuard>,
    },
    /// Take the number of a batch another rank of the group runs alone, and run nothing.
    /// When `wait` is present, this worker waits for that gate before entering a subsequent
    /// collective batch.
    Pass {
        sequence: u64,
        wait: Option<PassGate>,
    },
    /// Run the paired forward of one shadow batch: the generation `batch.kernels` names, which
    /// is being prepared, computes the batch with every call of a changed function computed by
    /// both sides on the same inputs. While a generation is prepared, the worker takes the
    /// batch's snapshot and the shadow thread computes the forward ([`shadow`]); the batch's
    /// remainder then waits as [`Job::Paired`].
    Shadow {
        batch: Arc<Batch>,
        /// The shadow batch's number, as a batch's.
        sequence: u64,
    },
    /// The remainder of shadow batch `batch`, numbered `sequence`, whose paired forward runner
    /// `runner`'s detached graphs compute on the shadow thread: it waits until the snapshot's
    /// copies passed on the device, when the batch's number ends, and then, `compared` set,
    /// until the forward ended, when the batch ends with the comparison's outcome.
    Paired {
        batch: Arc<Batch>,
        sequence: u64,
        runner: usize,
        compared: bool,
    },
    /// Map `completion`, the buffer pool's response to `request` numbered `id`, into the rank's
    /// device block tables under `slot` ([`BlockTables::map`]).
    Map {
        slot: u32,
        id: RequestId,
        request: Option<Request>,
        completion: Completion,
    },
    /// Apply requests to the rank's device block tables ([`BlockTables::apply`]) and return them
    /// stamped with the number of the last job the rank launched.
    Stamp(Vec<Request>),
    /// Hand every bucket the runners state and have no graph of to the capture thread, under
    /// the serving generation: the warm-up.
    Capture,
    /// Begin preparing a generation beside the serving one on every runner and hand its buckets
    /// to the capture thread, the most replayed first; with a reshape, a generation of other
    /// graph options, whose runners capture every bucket of their shapes under them; with a
    /// replacement, a generation of another model, whose runners capture the buckets whose
    /// launches it changes.
    Prepare(Arc<Generation>, Change),
    /// Install what the capture thread made of one bucket for the generation of this number:
    /// its graph, `None` for a bucket that keeps the graph it serves from, or the failure that
    /// ended the generation's captures.
    Captured {
        generation: u64,
        key: Key,
        result: Result<Option<Graph>>,
    },
    /// Switch these buckets to the prepared generation of this number ahead of the others.
    SwitchBuckets(u64, Vec<Key>),
    /// Switch every runner to the prepared generation of this number whole, which then serves
    /// on trial.
    Switch(u64),
    /// Commit the trial of the generation of this number: the generation it replaced is
    /// released.
    Commit(u64),
    /// Roll the generation of this number back, on trial or prepared and never switched to: its
    /// graphs are released, and after a trial the generation it replaced serves again.
    Rollback(u64),
    /// Call `operation` with the runners between two jobs; when `quiesce` is set, only once the
    /// device has passed everything they issued.
    Control {
        /// What the operation does, for a stall report and a failure.
        label: String,
        operation: Operation,
        /// Whether the device quiesces first: an operation that changes what the device reads
        /// (the cache's segments, the weights) waits for the runners' work in flight; one that
        /// only reads or builds host state does not, so the steps in flight keep the device busy.
        quiesce: bool,
    },
}

impl Job {
    /// The batch the job executes, ends or shadows.
    fn batch(&self) -> Option<&Batch> {
        match self {
            Self::Execute { batch, .. }
            | Self::Resume { batch, .. }
            | Self::Shadow { batch, .. }
            | Self::Paired { batch, .. } => Some(batch),
            _ => None,
        }
    }

    /// Whether the job runs a runner's forwards, whose time the worker counts: a batch with
    /// no rows runs none, and a host batch's work is the host's.
    fn runs_forwards(&self) -> bool {
        match self {
            Self::Execute { batch, .. } => forwards(batch),
            Self::Shadow { .. } => true,
            _ => false,
        }
    }

    /// The number of the batch whose remainder the job is, which waits for its host work.
    fn waits(&self) -> Option<u64> {
        match self {
            Self::Resume { sequence, .. } | Self::Paired { sequence, .. } => Some(*sequence),
            _ => None,
        }
    }

    /// The name of the NVTX range a turn of the job is marked with on a timeline
    /// ([`profiling::ranges`]): one per kind of job.
    fn range(&self) -> &'static CStr {
        match self {
            Self::Execute { .. } => c"evoserve.worker.execute",
            Self::Resume { .. } => c"evoserve.worker.resume",
            Self::Pass { .. } => c"evoserve.worker.pass",
            Self::Shadow { .. } => c"evoserve.worker.shadow",
            Self::Paired { .. } => c"evoserve.worker.paired",
            Self::Map { .. } => c"evoserve.worker.map",
            Self::Stamp(_) => c"evoserve.worker.stamp",
            Self::Capture => c"evoserve.worker.capture",
            Self::Prepare(..) => c"evoserve.worker.prepare",
            Self::Captured { .. } => c"evoserve.worker.captured",
            Self::SwitchBuckets(..) => c"evoserve.worker.switch_buckets",
            Self::Switch(_) => c"evoserve.worker.switch",
            Self::Commit(_) => c"evoserve.worker.commit",
            Self::Rollback(_) => c"evoserve.worker.rollback",
            Self::Control { .. } => c"evoserve.worker.control",
        }
    }
}

/// The function whose two sides an update's paired forward computes whole when a probe attaches
/// to it.
pub(super) const MODEL_FORWARD: &str = "Model::forward";

/// What the job is, as a stall report and a failure name the work in flight.
impl std::fmt::Display for Job {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Execute { batch, .. } => write!(
                formatter,
                "executing batch {} of function {:?} ({})",
                batch.id.0, batch.function, batch.shape
            ),
            Self::Resume { batch, .. } => write!(
                formatter,
                "ending batch {} of function {:?} ({}) after its host work",
                batch.id.0, batch.function, batch.shape
            ),
            Self::Pass { sequence, .. } => write!(
                formatter,
                "passing job {sequence}, which another rank runs alone"
            ),
            Self::Shadow { batch, .. } => write!(
                formatter,
                "shadowing generation {} on batch {} of function {:?} ({})",
                batch.kernels, batch.id.0, batch.function, batch.shape
            ),
            Self::Paired {
                batch, compared, ..
            } => write!(
                formatter,
                "ending shadow batch {} of generation {} once its paired forward {}",
                batch.id.0,
                batch.kernels,
                if *compared {
                    "ended"
                } else {
                    "took its snapshot"
                }
            ),
            Self::Map { id, .. } => write!(
                formatter,
                "mapping the completion of request {} into the block tables",
                id.0
            ),
            Self::Stamp(requests) => write!(
                formatter,
                "applying and stamping {} requests",
                requests.len()
            ),
            Self::Capture => formatter.write_str("warming up: capturing the runners' buckets"),
            Self::Prepare(next, _) => write!(formatter, "preparing generation {}", next.number()),
            Self::Captured {
                generation, key, ..
            } => write!(
                formatter,
                "installing bucket {} of runner {} for generation {generation}",
                key.1, key.0
            ),
            Self::SwitchBuckets(number, keys) => write!(
                formatter,
                "switching {} buckets to generation {number}",
                keys.len()
            ),
            Self::Switch(number) => write!(formatter, "switching to generation {number}"),
            Self::Commit(number) => write!(formatter, "committing generation {number}"),
            Self::Rollback(number) => write!(formatter, "rolling back generation {number}"),
            Self::Control { label, .. } => formatter.write_str(label),
        }
    }
}

/// The graphs `runner`'s rehearsal instance runs over: a rehearsal's, whose region of its own its
/// captures' first uses run in (`Graphs::rehearsal`), for a runner that captures buckets; graphs
/// beside the runner's, which hold no memory of their own, for one that captures none (a media
/// runner, whose calls run eagerly), which rehearses nothing.
///
/// # Errors
///
/// As [`Graphs::rehearsal`](crate::runner::graphs::Graphs::rehearsal) and
/// [`Graphs::beside`](crate::runner::graphs::Graphs::beside).
pub(crate) fn rehearsal(runner: &dyn Runner) -> crate::error::Result<crate::runner::graphs::Graphs> {
    match runner.buckets().is_empty() {
        true => runner.graphs().beside(),
        false => runner.graphs().rehearsal(),
    }
}

/// The rank a batch runs on alone, when its media rows name one. `None` for a batch every rank of
/// the group runs, a video decode round and its encode among them.
///
/// # Errors
///
/// Rows that name different ranks, or some a rank and some none.
pub(crate) fn alone(batch: &Batch) -> Result<Option<u32>> {
    let Some(first) = batch.media.first() else {
        return Ok(None);
    };

    match batch.media.iter().find(|row| row.rank != first.rank) {
        Some(other) => Err(Error::Invalid(format!(
            "batch {} names rank {:?} in one row and rank {:?} in another",
            batch.id.0, first.rank, other.rank
        ))),
        None => Ok(first.rank),
    }
}

/// Whether `batch` has no rows: it advances no request, and it is no expert join, whose forward
/// serves a peer's step. A scheduler sends one to a group whose worker holds copies not yet
/// finished when a step formed no other batch for the group:
/// it takes its number, hands the runners the tables' changes and starts the copies the copy
/// budget admits as any batch does, and runs no forward.
pub(super) fn empty(batch: &Batch) -> bool {
    batch.requests.is_empty() && !batch.shape.is_expert_join()
}

/// Whether `batch` runs a forward on the device: it has rows, and its work is not the host's. Only
/// such a batch is a step its graphs' probe points name.
pub(super) fn forwards(batch: &Batch) -> bool {
    !empty(batch) && !batch.shape.mode.host
}

/// How many of the oldest queued copies, which move `sizes` bytes each in the order they were
/// queued, one batch starts under `budget`: as many as fit in it together, and at least one, so
/// a copy larger than the budget starts alone. The first copy that does not fit waits with every
/// copy behind it, smaller ones included, so copies start in the order they were queued.
pub(super) fn admitted(sizes: impl IntoIterator<Item = u64>, budget: u64) -> usize {
    let mut moved: u64 = 0;
    let mut count = 0;

    for bytes in sizes {
        let total = moved.saturating_add(bytes);
        if count > 0 && total > budget {
            break;
        }

        moved = total;
        count += 1;
    }
    count
}

/// What a worker has done since it started; monotonic sums the control thread reads while
/// the worker adds to them.
#[derive(Default)]
pub(super) struct Counters {
    /// Batches executed.
    steps: AtomicU64,
    /// Nanoseconds the worker spent in jobs that run a runner's forwards.
    forward_ns: AtomicU64,
    /// Kernels the runners' serving forwards launched ([`Graphs::forward_launches`]), summed over them.
    ///
    /// [`Graphs::launches`]: crate::runner::graphs::Graphs::launches
    launches: AtomicU64,
}

/// The worker of one device, as every other thread holds it.
pub struct Worker {
    device: Option<DeviceId>,
    /// The worker group the device is a rank of, and the rank's place among those that report to
    /// the group's [`Sequences`].
    group: GroupId,
    rank: usize,
    /// The number of the generation the worker started serving: what warm-up captures.
    first: u64,
    /// What the capture thread made ready, which the worker thread states as it installs it.
    readiness: Arc<Readiness>,
    queue: Arc<Queue>,
    counters: Arc<Counters>,
    /// What the generation update in flight has no comparison for; see [`Worker::uncompared`].
    uncompared: Arc<Mutex<Vec<String>>>,
    /// Largest relative output differences recorded by paired forwards of the current preparation.
    comparison_diffs: Arc<Mutex<Vec<f64>>>,
    /// What the update in flight's paired forwards computed by both sides; see
    /// [`Worker::paired`].
    paired: Arc<AtomicU64>,
    /// The shapes whose paired forward of the generation update in flight compared no call of a
    /// function it changes; see [`Worker::barren`].
    barren: Arc<Mutex<HashSet<Shape>>>,
    /// The device's fault, which the worker thread settles; see [`Worker::on_fault`].
    fault: Arc<Fault>,
    /// What a paired forward's rows may take of the scratch page set of the first runner that
    /// was lent one; see [`Worker::scratch`].
    scratch: Option<Scratch>,
    thread: Option<JoinHandle<()>>,
}

impl Worker {
    /// Starts the worker of `device` over `runners`, whose graphs serve `kernels`, as rank
    /// `rank` of the worker group whose device block tables `tables` holds for this rank, and
    /// which states its ended sequence to `sequences`.
    ///
    /// The copies a batch starts are those its copy budget admits ([`Batch::copy_budget`]); they
    /// run on the device's copy stream beside the batch's forward, and the batch ends with them.
    /// Every worker of a group is given tables of the same unit sizes, or the ranks would start
    /// different copies with one batch and the group's submission would fail.
    ///
    /// `device` is the CUDA device the runners issue on: the worker keeps its context current on
    /// the thread and checks it for a sticky error. `None` is a worker of runners that hold no
    /// device (host work, or graphs made by [`Graphs::meta`](crate::runner::graphs::Graphs::meta)).
    ///
    /// From this call on the runners and the tables are the worker thread's alone.
    ///
    /// # Errors
    ///
    /// Tables and sequences of different groups, a rank that does not report to the sequences,
    /// or a thread that cannot start.
    pub fn spawn(
        device: Option<DeviceId>,
        runners: Vec<Box<dyn Runner>>,
        kernels: Arc<Generation>,
        tables: BlockTables,
        sequences: Arc<Sequences>,
        rank: usize,
    ) -> Result<Self> {
        let group = tables.group();
        if sequences.group() != group || rank >= sequences.ranks() {
            return Err(Error::Invalid(format!(
                "a worker of group {} as rank {rank} reports to the sequences of group {}, \
                 which has {} ranks",
                group.0,
                sequences.group().0,
                sequences.ranks()
            )));
        }

        let functions: Vec<String> = runners
            .iter()
            .flat_map(|runner| runner.functions().iter().cloned())
            .collect();
        let queue = Queue::new(functions);

        // Each runner's forward is instanced twice for the capture thread: over graphs beside
        // the runner's, which capture, and over a rehearsal's, which run kernels' first uses.
        let scratch = runners.iter().find_map(|runner| runner.scratch());
        let mut instances = capture::Instances::new();
        for (index, runner) in runners.iter().enumerate() {
            let graphs = runner.graphs();
            instances.insert(
                index,
                (
                    runner.capturer(graphs.beside()?)?,
                    runner.capturer(rehearsal(runner.as_ref())?)?,
                ),
            );
        }
        let capturer = Capturer::spawn(device, instances, Arc::clone(&queue))?;

        // Each runner's detached paired forwards compute over graphs of their own and a snapshot
        // of slot state, made here once, before the warm-up, as part of the rank's standing
        // update room; the shadow thread computes them.
        let mut runners = runners;
        let detached = runners
            .iter_mut()
            .map(|runner| runner.detach())
            .collect::<Result<Vec<_>>>()?;
        let shadows = shadow::Shadows::spawn(device, Arc::clone(&queue))?;

        // The communicators the runners issue on, each once: several runners of a rank may share
        // a group.
        let mut groups: Vec<Arc<ops::Group>> = Vec::new();
        for group in runners.iter().flat_map(|runner| runner.groups()) {
            if !groups.iter().any(|held| Arc::ptr_eq(held, &group)) {
                groups.push(group);
            }
        }

        // The streams an update makes beside serving (the graphs of its instances, their groups'
        // side streams and the branches their started launches run on) are taken from streams
        // made here, before serving, and each is kept for reuse when its graphs are released
        // (`platform::Stream::reserve`), so no thread of the worker waits for the driver to make
        // one beside serving.
        if let Some(device) = device {
            platform::Stream::reserve(device, 0, STREAMS_RESERVED * runners.len()).map_err(
                |error| Error::transport_source("reserving the update's streams", error),
            )?;
            ops::Group::reserve_side_streams(device, STREAMS_RESERVED * groups.len()).map_err(
                |error| Error::transport_source("reserving the update's streams", error),
            )?;
            ops::Context::reserve_branch_streams(device, STREAMS_RESERVED * runners.len())
                .map_err(|error| {
                    Error::transport_source("reserving the update's streams", error)
                })?;
        }

        let readiness = Arc::new(Readiness::default());
        let first = kernels.number();
        let counters = Arc::new(Counters::default());
        let uncompared = Arc::new(Mutex::new(Vec::new()));
        let comparison_diffs = Arc::new(Mutex::new(Vec::new()));
        let paired = Arc::new(AtomicU64::new(0));
        let barren = Arc::new(Mutex::new(HashSet::new()));
        let fault = Arc::new(Fault::default());
        let free_lists = runners
            .iter()
            .map(|runner| thread::free_list(runner.graphs()))
            .collect::<Result<Vec<_>>>()?;

        let state = Thread::new(
            device,
            runners,
            groups,
            Arc::clone(&queue),
            BTreeMap::from([(kernels.number(), kernels)]),
            capturer,
            Arc::clone(&readiness),
            Arc::clone(&counters),
            Arc::clone(&uncompared),
            Arc::clone(&comparison_diffs),
            (Arc::clone(&paired), Arc::clone(&barren)),
            free_lists,
            (shadows, detached),
            Arc::clone(&fault),
            tables,
            sequences,
            rank,
        );
        let name = match device {
            Some(device) => format!("worker-{}", device.0),
            None => "worker-host".to_owned(),
        };
        let thread = std::thread::Builder::new()
            .name(name)
            .spawn(move || state.run())
            .map_err(|error| Error::transport_source("starting a worker thread", error))?;

        Ok(Self {
            device,
            group,
            rank,
            first,
            readiness,
            queue,
            counters,
            uncompared,
            comparison_diffs,
            paired,
            barren,
            fault,
            scratch,
            thread: Some(thread),
        })
    }

    /// The CUDA device this worker issues on, if it has one.
    pub(crate) fn device(&self) -> Option<DeviceId> {
        self.device
    }

    /// The worker group the device is a rank of.
    pub(crate) fn group(&self) -> GroupId {
        self.group
    }

    /// What a paired forward's rows may take of the scratch page set the rank's runner was lent
    /// ([`Scratch`]), which decides the calls of a shadow batch it computes; `None` for a rank
    /// whose runners were lent none.
    pub(crate) fn scratch(&self) -> Option<Scratch> {
        self.scratch
    }

    /// The rank's place among those that report to the group's [`Sequences`].
    pub(crate) fn rank(&self) -> usize {
        self.rank
    }

    /// Closes the worker's queue so its thread exits after draining queued work, without joining.
    pub(crate) fn close_queue(&self) {
        self.queue.close();
    }

    /// The function names the runners serve, in the runners' order: during a kernel generation
    /// whose shapes serve other functions, those of both shapes.
    pub(crate) fn functions(&self) -> Vec<String> {
        self.queue.functions()
    }

    /// Whether a runner of this worker serves `function`.
    pub(crate) fn serves(&self, function: &str) -> bool {
        self.queue
            .functions()
            .iter()
            .any(|served| served == function)
    }

    /// Submits `batch`, the group's job number `sequence`, for execution; the submission completes
    /// with the step's output and the stamped `Finish` of each copy that ran with it. When the
    /// batch fails after copies started with it, the failure carries their `Finish { ok: false }`
    /// ([`Error::finished`]). The group's jobs reach every rank in the order of their numbers
    /// ([`Route`]).
    ///
    /// # Errors
    ///
    /// As [`Queue::submit`]: a batch no runner serves is refused here.
    #[cfg(test)]
    pub(crate) fn submit(&self, sequence: u64, batch: impl Into<Arc<Batch>>) -> Result<Submission> {
        self.submit_guarded(sequence, batch, None)
    }

    /// Submits `batch` with an optional [`PassGuard`] released once the batch completes or drops.
    pub(crate) fn submit_guarded(
        &self,
        sequence: u64,
        batch: impl Into<Arc<Batch>>,
        guard: Option<PassGuard>,
    ) -> Result<Submission> {
        self.queue.submit(Job::Execute {
            batch: batch.into(),
            sequence: Some(sequence),
            guard,
        })
    }

    /// Submits `Pass` with an optional [`PassGate`] awaited before this worker launches any
    /// subsequent collective batch.
    pub(crate) fn pass_guarded(&self, sequence: u64, wait: Option<PassGate>) -> Result<Submission> {
        self.queue.submit(Job::Pass { sequence, wait })
    }

    /// Submits `batch`, a member's part in an expert union's step it has no tokens for (variant
    /// `ExpertJoin`), which another member asks for: it addresses no device block table, so it
    /// takes no number and starts no copy.
    ///
    /// # Errors
    ///
    /// A batch of another variant, or as [`Queue::submit`].
    pub(crate) fn join(&self, batch: Batch) -> Result<Submission> {
        if !batch.shape.is_expert_join() {
            return Err(Error::Invalid(format!(
                "batch {} of {} is no expert join: a batch that addresses the device \
                 block tables is numbered by its group",
                batch.id.0,
                batch.shape.label()
            )));
        }

        self.queue.submit(Job::Execute {
            batch: Arc::new(batch),
            sequence: None,
            guard: None,
        })
    }

    /// Submits the paired forwards of the shadow batch `batch`, the group's job number `sequence`
    /// ([`Job::Shadow`]).
    ///
    /// # Errors
    ///
    /// As [`Queue::submit`].
    pub(crate) fn shadow(&self, sequence: u64, batch: impl Into<Arc<Batch>>) -> Result<Submission> {
        self.queue.submit(Job::Shadow {
            batch: batch.into(),
            sequence,
        })
    }

    /// Submits the map of `completion`, the buffer pool's response to `request` numbered `id`, into
    /// the rank's device block tables under `slot` ([`BlockTables::map`]): every job submitted
    /// after it sees what it gives. The submission fails when the tables refuse the pair.
    ///
    /// # Errors
    ///
    /// Once the queue is closed.
    pub(crate) fn map(
        &self,
        slot: u32,
        id: RequestId,
        request: Option<Request>,
        completion: Completion,
    ) -> Result<Submission> {
        self.queue.submit(Job::Map {
            slot,
            id,
            request,
            completion,
        })
    }

    /// Submits the application of `requests` to the rank's device block tables
    /// ([`BlockTables::apply`]); the submission completes with them, each with the group's
    /// stamp as this rank states it: the number of the last job it launched before it applied
    /// them.
    ///
    /// # Errors
    ///
    /// Once the queue is closed.
    pub(crate) fn stamp(&self, requests: Vec<Request>) -> Result<Submission> {
        self.queue.submit(Job::Stamp(requests))
    }

    /// Warms the runners up: hands every bucket they state to the capture thread under the
    /// serving generation ([`Job::Capture`]). The submission completes once every bucket's
    /// graph is installed, and fails with the first capture that failed.
    ///
    /// # Errors
    ///
    /// Once the queue is closed.
    pub(crate) fn warm_up(&self) -> Result<Submission> {
        let capture = self.queue.submit(Job::Capture)?;
        Ok(self.readiness.wait(self.first, None).joined(vec![capture]))
    }

    /// Instantiates every graph of the worker's runners that is not instantiated, each
    /// measuring the device bytes its instantiation takes (`Graphs::instantiate`): what a start
    /// does once the warm-up installed every graph, before the rank serves. Returns once the
    /// worker thread instantiated them.
    ///
    /// # Errors
    ///
    /// The driver's refusal of an instantiation, or the close of the queue.
    pub(crate) fn instantiate(&self) -> Result<()> {
        self.call("instantiating the warm-up's graphs", |runners| {
            runners
                .iter()
                .try_for_each(|runner| runner.graphs().instantiate())
        })
    }

    /// Submits the preparation of generation `next` ([`Job::Prepare`]): it begins on every
    /// runner between two batches and hands the buckets to the capture thread, which captures
    /// them while the worker serves; [`Worker::ready`] states when they are installed. A
    /// preparation that fails leaves nothing of the generation on this worker's runners; the
    /// engine still rolls it back on every worker ([`Worker::rollback`]), which those that
    /// prepared it give back.
    ///
    /// # Errors
    ///
    /// Once the queue is closed.
    pub(crate) fn prepare(&self, next: Arc<Generation>, change: Change) -> Result<Submission> {
        self.queue.submit(Job::Prepare(next, change))
    }

    /// Each runner's serving shape computing with `model`, the model a generation of other
    /// modules loaded, profiled over the runner's region, in the worker's order ([`Profiled`]):
    /// the worker thread makes the instances that compute with it (`Runner::instances`) and
    /// states the launches of every graph its runners serve from (`Graphs::held`); the calling
    /// thread runs a meta forward of every bucket over each capture instance
    /// (`Graphs::forward_launches`), so the device serves meanwhile. A bucket is changed when it has no
    /// graph, its launches differ from its graph's, or `moved` (the generation places other
    /// probe points). A work thread's call, never the control thread's.
    ///
    /// # Errors
    ///
    /// A forward the model refuses, instances that cannot be made, or the close of the queue.
    pub(crate) fn profile(
        &self,
        model: &crate::runner::model::Model,
        moved: bool,
        sources: Option<Arc<ops::compute::Sources>>,
    ) -> Result<Vec<Option<Profiled>>> {
        let asked = model.clone();
        let made = self.call("making the instances of another model", move |runners| {
            runners
                .iter()
                .map(|runner| {
                    let Some(instances) = runner.instances(&asked)? else {
                        return Ok(None);
                    };
                    let graphs = runner.graphs();
                    let held: BTreeMap<Bucket, Launches> = graphs
                        .held()
                        .into_iter()
                        .map(|(bucket, launches, _)| (bucket, launches))
                        .collect();
                    let room = (graphs.region_bytes(), graphs.values_bytes());
                    Ok(Some((
                        instances,
                        held,
                        room,
                        keyed(graphs.kernels(), sources.as_ref()),
                    )))
                })
                .collect::<Result<Vec<_>>>()
        })?;

        // The device's context is current on the calling thread while it profiles, as on the
        // capture thread whose instances these are: a native module reads the device from the
        // runtime.
        let context = self
            .device
            .map(platform::PrimaryContext::retain)
            .transpose()
            .map_err(|error| Error::transport_source("retaining the device's context", error))?;
        let _current = context
            .as_ref()
            .map(platform::PrimaryContext::enter)
            .transpose()
            .map_err(|error| Error::transport_source("entering the device's context", error))?;

        made.into_iter()
            .map(|made| {
                let Some((instances, held, (region, values), kernels)) = made else {
                    return Ok(None);
                };
                profiled(instances, &held, (region, values), (&kernels, moved)).map(Some)
            })
            .collect()
    }

    /// Each runner's shape under `options`, in the worker's order, measured by a profile run of
    /// its forward over graphs that hold no device on the calling thread, so the worker thread
    /// only builds the forwards (`Runner::measure`); `None` for a runner whose computation no
    /// option shapes. Nothing is allocated. A work thread's call, never the control thread's.
    /// `model` is the model the generation loads for the shapes, loaded over meta weights
    /// ([`Runner::measure`]).
    ///
    /// # Errors
    ///
    /// Options a runner cannot serve in place, a profile run that fails, or the close of the
    /// queue.
    pub(crate) fn measure(
        &self,
        options: &GraphOptions,
        model: Option<crate::runner::model::Model>,
        sources: Option<Arc<ops::compute::Sources>>,
    ) -> Result<Vec<Option<Measured>>> {
        let asked = options.clone();
        let measures = self.call("measuring the runners' shapes", move |runners| {
            runners
                .iter()
                .map(|runner| {
                    let graphs = runner.graphs();
                    let kernels = keyed(graphs.kernels(), sources.as_ref());
                    Ok(runner
                        .measure(&asked, model.as_ref(), &kernels)?
                        .map(|measure| {
                            (
                                measure,
                                graphs.region_bytes(),
                                graphs.region_base(),
                                graphs.graph_bytes(),
                            )
                        }))
                })
                .collect::<Result<Vec<_>>>()
        })?;

        measures
            .into_iter()
            .map(|measured| {
                let Some((measure, region, region_base, graph)) = measured else {
                    return Ok(None);
                };
                let instance = &*measure.instance;
                let graphs = instance.graphs();
                graphs.profile_run(instance)?;

                let peak = graphs.peak();
                let buckets = instance.buckets().len() as u64;
                // The shape's graphs and its rehearsal's memory, as large as its region, sit
                // beside what serves; so does its region, when the runner's cannot hold it.
                let own = if peak > region { peak } else { 0 };
                let extra = graph
                    .saturating_mul(buckets)
                    .saturating_add(peak.max(region))
                    .saturating_add(own)
                    .saturating_add(measure.storage);
                Ok(Some(Measured {
                    keys: graphs.keys(),
                    peak,
                    values: graphs.input_peak(),
                    region,
                    region_base,
                    extra,
                }))
            })
            .collect()
    }

    /// A submission that completes once the result of every bucket of `keys` (every bucket the
    /// generation examines, when `keys` is `None`) is installed for generation `number`, and
    /// fails once a capture of the generation failed or the generation was rolled back. A key
    /// of a bucket this worker holds no graph of is ready.
    pub(crate) fn ready(&self, number: u64, keys: Option<Vec<Key>>) -> Submission {
        self.readiness.wait(number, keys)
    }

    /// The device bytes a generation update that captures `recaptured` again takes on this
    /// worker's device beside what serves, summed over its runners (`Graphs::update_bytes`) but
    /// those `shaped` names by their index, which the generation's graph options shape and whose
    /// measure counts them instead (`Measured::extra`). A work thread's call, never the control
    /// thread's.
    ///
    /// # Errors
    ///
    /// The close of the queue.
    pub(crate) fn update_bytes(&self, recaptured: Recaptured, shaped: Vec<bool>) -> Result<u64> {
        self.call("reading what a generation update takes", move |runners| {
            runners
                .iter()
                .enumerate()
                .filter(|(index, _)| !shaped.get(*index).copied().unwrap_or(false))
                .map(|(index, runner)| {
                    let buckets = match &recaptured {
                        Recaptured::Every => None,
                        Recaptured::Buckets(buckets) => {
                            Some(buckets.get(index).cloned().unwrap_or_default())
                        }
                        Recaptured::Sources(next, replaced) => {
                            return runner.graphs().retarget_bytes(next, replaced);
                        }
                        Recaptured::Named(replaced) => {
                            return Ok(runner.graphs().named_bytes(replaced));
                        }
                    };
                    Ok(runner.graphs().update_bytes(buckets.as_ref()))
                })
                .sum::<crate::error::Result<u64>>()
        })
    }

    /// The buckets generation `number` examines on this worker, in the order the capture thread
    /// takes them, and how many of the first of them no serving graph serves, which switch
    /// before the generation serves whole; `None` before its preparation began here.
    pub(crate) fn order(&self, number: u64) -> Option<(Vec<Key>, usize)> {
        self.readiness.order(number)
    }

    /// Submits the switch of `keys`, buckets whose result is installed for the prepared
    /// generation `number`, to that generation ahead of the others: it takes effect between the
    /// batches submitted before and after it.
    ///
    /// # Errors
    ///
    /// Once the queue is closed.
    pub(crate) fn switch_buckets(&self, number: u64, keys: Vec<Key>) -> Result<Submission> {
        self.queue.submit(Job::SwitchBuckets(number, keys))
    }

    /// Submits the switch to the prepared generation `number` whole, which takes effect between
    /// the batches submitted before and after it.
    ///
    /// # Errors
    ///
    /// Once the queue is closed.
    pub(crate) fn switch(&self, number: u64) -> Result<Submission> {
        self.queue.submit(Job::Switch(number))
    }

    /// Submits the commit of generation `number`, which serves on trial.
    ///
    /// # Errors
    ///
    /// Once the queue is closed.
    pub(crate) fn commit(&self, number: u64) -> Result<Submission> {
        self.queue.submit(Job::Commit(number))
    }

    /// Submits the rollback of generation `number`, on trial or prepared. Rolling back a
    /// generation this worker holds nothing of succeeds and changes nothing.
    ///
    /// # Errors
    ///
    /// Once the queue is closed.
    pub(crate) fn rollback(&self, number: u64) -> Result<Submission> {
        self.queue.submit(Job::Rollback(number))
    }

    /// Submits the control operation `operation`, named `label` in a stall report and a failure:
    /// the worker calls it between the jobs submitted before and after it, once the device
    /// has passed everything the runners issued.
    ///
    /// # Errors
    ///
    /// Once the queue is closed.
    pub(crate) fn control(
        &self,
        label: impl Into<String>,
        operation: Operation,
    ) -> Result<Submission> {
        self.queue.submit(Job::Control {
            label: label.into(),
            operation,
            quiesce: true,
        })
    }

    /// Those of `shapes` a batch may be formed against on this worker: the shapes every runner of
    /// it serves ([`Runner::serves`]), each the deployment's runner returned from its warm-up. A
    /// work thread's call, never the control thread's.
    ///
    /// # Errors
    ///
    /// The close of the queue.
    pub(crate) fn served(
        &self,
        shapes: Vec<crate::batch::Shape>,
    ) -> Result<Vec<crate::batch::Shape>> {
        self.call("reading the shapes the runners serve", move |runners| {
            Ok(shapes
                .into_iter()
                .filter(|shape| {
                    let mut owners = runners
                        .iter()
                        .filter(|runner| {
                            runner
                                .functions()
                                .iter()
                                .any(|function| function == shape.function.as_ref())
                        })
                        .peekable();
                    if owners.peek().is_some() {
                        owners.all(|runner| runner.serves(shape))
                    } else {
                        runners.iter().all(|runner| runner.serves(shape))
                    }
                })
                .collect())
        })
    }

    /// Runs `operation` between two jobs of the worker, without quiescing the device, waits for
    /// it and returns its value: what reads the runners' host state, or builds instances, graphs
    /// and measures beside them, and so changes nothing the steps in flight read. A work
    /// thread's call, never the control thread's.
    ///
    /// # Errors
    ///
    /// What the operation fails with, stated with its label, or the close of the queue.
    pub(crate) fn call<T: Send + 'static>(
        &self,
        label: impl Into<String>,
        operation: impl FnOnce(&mut [Box<dyn Runner>]) -> Result<T> + Send + 'static,
    ) -> Result<T> {
        let (value, produced) = crossbeam_channel::bounded(1);
        let submission = self.queue.submit(Job::Control {
            label: label.into(),
            operation: Box::new(move |runners| {
                // A caller that stopped waiting has nothing to be told.
                let _ = value.send(operation(runners)?);
                Ok(())
            }),
            quiesce: false,
        })?;

        returned(&submission, &produced)
    }

    /// When the worker took the job in flight and the batch the job belongs to; `None` between
    /// two jobs. The control thread's watchdog reads it ([`watchdog::Watchdog`]).
    pub(crate) fn in_flight(&self) -> Option<(Instant, Option<BatchId>)> {
        self.queue.in_flight()
    }

    /// What the worker is performing, in words: the job, and the bucket, generation or operator
    /// it is at. `None` between two jobs.
    pub(crate) fn performing(&self) -> Option<String> {
        self.queue.performing()
    }

    /// Calls `wake` once the worker found a sticky error on its device's context (an illegal
    /// memory access or a device-side assert left the context unusable, and the engine must be
    /// replaced), at once when it already did. The worker finds it at its wait for the job the
    /// fault ended, which returns as the context faults; [`Worker::fault`] then states it.
    ///
    /// `wake` runs on the worker thread, so it only signals.
    pub(crate) fn on_fault(&self, wake: &Waker) {
        if let Some(wake) = self.fault.subscribe(Arc::clone(wake)) {
            wake();
        }
    }

    /// The sticky error the worker found on its device's context, once it found one.
    pub(crate) fn fault(&self) -> Option<platform::Error> {
        match self.fault.status()? {
            Status::Failed(error) => Some(error.as_ref().clone()),
            Status::Success(()) | Status::Cancelled => None,
        }
    }

    /// The batches executed since the worker started; the nanoseconds it spent in jobs that run a
    /// runner's forwards: batches, captures, preparations and paired forwards; and the kernels its
    /// runners' serving forwards launched, each replay's captured kernel nodes and each eager
    /// forward's launches ([`Graphs::launches`](crate::runner::graphs::Graphs::launches)). A
    /// runner's `execute` returns once the device completed the step, so the time is the device's
    /// as well as the host's.
    pub(crate) fn counters(&self) -> (u64, u64, u64) {
        (
            self.counters.steps.load(Ordering::Relaxed),
            self.counters.forward_ns.load(Ordering::Relaxed),
            self.counters.launches.load(Ordering::Relaxed),
        )
    }

    /// What the generation update in flight has no comparison for, each with the reason: the
    /// kernels the generation adds, which nothing serving computes, and the pairs its paired
    /// forwards could not compare. Empty states that every kernel the update replaced and a
    /// shadow batch reached was compared. It is cleared when the next preparation begins.
    pub(crate) fn uncompared(&self) -> Vec<String> {
        lock(&self.uncompared).clone()
    }

    /// Whether the paired forward of a batch of `shape` compared no call of a function the
    /// generation update in flight changes: a forward launches the same calls whatever the batch,
    /// so no later batch of the shape compares one, and the shadow pass shadows it no more
    /// (`crate::executor::Shadow`). Cleared when the next preparation begins.
    pub(crate) fn barren(&self, shape: &Shape) -> bool {
        lock(&self.barren).contains(shape)
    }

    /// The paired forwards of the generation update in flight that compared it since its
    /// preparation began: those that compared at least one call of a function it changes, and,
    /// for a generation that changes none, those a probe of `Model::forward` judged. A shadow
    /// batch the runner cannot pair, and a paired forward that reached no changed call, count
    /// none; it starts at zero with each preparation.
    pub(crate) fn paired(&self) -> u64 {
        self.paired.load(Ordering::Relaxed)
    }

    /// Largest relative output differences observed by paired forwards of the generation update
    /// in flight, cleared when the next preparation begins.
    pub(crate) fn comparison_diffs(&self) -> Vec<f64> {
        lock(&self.comparison_diffs).clone()
    }

    /// Closes the queue and joins the thread: the job in flight ends, and the jobs still queued
    /// end as cancelled.
    ///
    /// # Errors
    ///
    /// When the worker thread panicked.
    pub(crate) fn close(mut self) -> Result<()> {
        self.join_thread()
    }

    fn join_thread(&mut self) -> Result<()> {
        self.queue.close();

        match self.thread.take() {
            Some(thread) => thread
                .join()
                .map_err(|_| Error::State("the worker thread panicked")),
            None => Ok(()),
        }
    }
}

impl Drop for Worker {
    fn drop(&mut self) {
        if self.join_thread().is_err() {
            tracing::error!(device = ?self.device, "a worker thread panicked");
        }
    }
}

impl std::fmt::Debug for Worker {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("Worker")
            .field("device", &self.device)
            .field("group", &self.group)
            .field("rank", &self.rank)
            .field("queue", &self.queue)
            .finish_non_exhaustive()
    }
}

/// The value a job sent through `receiver`, once `submission` completed.
fn returned<T>(submission: &Submission, receiver: &Receiver<T>) -> Result<T> {
    match submission.wait() {
        Status::Success(_) => receiver
            .recv()
            .map_err(|_| Error::State("the worker's job completed without its value")),
        Status::Failed(fault) => Err(Error::Shared(fault)),
        Status::Cancelled => Err(Error::State("the worker closed before it ran the job")),
    }
}

/// One runner's [`Profiled`] (`Worker::profile`): every bucket the capture instance of `instances`
/// states, then every bucket it runs eagerly, profiled over the runner's region under `kernels`,
/// the serving generation, whose build keys the modules the launches reach; a captured bucket is
/// changed when `held` holds no launches of its graph, they differ from the profile's, or
/// `moved`. The model fits when every forward's allocations lie in the runner's region and the
/// host values of each captured bucket's replay fit `values`, the bytes of a slot of the runner's
/// input buffer (`region` being its region's, for the record).
///
/// # Errors
///
/// A forward the model refuses.
fn profiled(
    instances: capture::Pair,
    held: &BTreeMap<Bucket, Launches>,
    (region, values): (u64, u64),
    (kernels, moved): (&Arc<Generation>, bool),
) -> Result<Profiled> {
    let (capture, _) = &instances;
    let graphs = capture.graphs();
    let captured = capture.buckets();
    let eager = capture.eager_buckets();

    let mut changed = Vec::new();
    let mut paths = BTreeSet::new();
    let mut fits = true;
    for (bucket, replays) in captured
        .iter()
        .map(|bucket| (bucket, true))
        .chain(eager.iter().map(|bucket| (bucket, false)))
    {
        let (launches, peak) = graphs.forward_launches(&**capture, bucket, kernels)?;
        fits &= graphs.holds(peak)?;
        if !replays {
            continue;
        }

        fits &= crate::runner::graphs::input_bound(&launches.copies) <= values;
        let kept = held.get(bucket);
        if let Some(kept) = kept {
            paths.extend(changed_paths(kept, &launches));
        }
        if moved || kept != Some(&launches) {
            changed.push((bucket.clone(), kept.cloned()));
        }
    }

    tracing::debug!(
        region,
        values,
        buckets = captured.len(),
        changed = changed.len(),
        fits,
        "a runner's buckets were profiled with another model"
    );
    // Every bucket's launch tables, its paired forwards' among them, are the model's now that
    // each was profiled with it (`Graphs::forward_launches`).
    let keys = graphs.keys();
    Ok(Profiled {
        instances,
        changed,
        keys,
        paths,
        fits,
    })
}

/// The kernel paths of the calls whose launches differ between `held`, a graph's, and `next`,
/// the same bucket's forward of another model: where the tables are the same calls, each call
/// whose fingerprint differs; otherwise each call either side launches that the other does not,
/// with its fingerprint. A call's path is the first word of its entry (`ops::call`); graph breaks
/// and modules launched outside an operator name no function.
fn changed_paths(held: &Launches, next: &Launches) -> BTreeSet<String> {
    let function = |operator: &str, entry: &str| -> Option<String> {
        let (path, _) = entry.split_once(' ')?;
        (operator != "launch" && operator != ops::breaks::BREAK).then(|| path.to_owned())
    };

    let same_calls =
        held.table.len() == next.table.len()
            && held.table.iter().zip(&next.table).all(
                |((operator, key, _), (other, other_key, _))| operator == other && key == other_key,
            );
    if same_calls {
        return held
            .table
            .iter()
            .zip(held.prints.iter().zip(&next.prints))
            .filter(|(_, (one, other))| one != other)
            .filter_map(|((operator, key, _), _)| function(operator, key))
            .collect();
    }

    let calls = |launches: &Launches| -> BTreeMap<(String, String, u64), usize> {
        let mut calls = BTreeMap::new();
        for ((operator, key, _), print) in launches.table.iter().zip(&launches.prints) {
            *calls
                .entry((operator.to_string(), key.clone(), *print))
                .or_insert(0) += 1;
        }
        calls
    };
    let (one, other) = (calls(held), calls(next));
    one.iter()
        .filter(|(call, count)| other.get(*call) != Some(count))
        .chain(
            other
                .iter()
                .filter(|(call, count)| one.get(*call) != Some(count)),
        )
        .filter_map(|((operator, key, _), _)| function(operator, key))
        .collect()
}

#[cfg(test)]
mod tests;
