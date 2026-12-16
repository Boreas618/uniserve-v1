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
//! - a completion of the buffer pool to **map** into the rank's device block tables, and
//!   requests to **stamp** ([`PageTable`]);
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
//! their buckets, the most replayed first: it examines, plans and captures each on streams
//! of its own while the worker serves, and hands each graph back as a job, which the worker
//! installs between two batches. What is installed is ready ([`Worker::ready`]): a bucket
//! switches to a prepared generation once every rank of the groups that hold it is ready for
//! it, by a job each rank takes between the same two batches ([`Worker::switch_buckets`]), and
//! a batch replays the newest graph of its bucket at or below what its bucket switched to and
//! its kernel stamp (`ScheduleOutput::kernels`), so every rank replays it with graphs of one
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
//! The worker thread owns the rank's [`PageTable`]. A completion the scheduler maps and a
//! request it has stamped are jobs, so a batch sees exactly the entries of the jobs before it:
//! "before the group's next batch launches" is the queue's order. Before each batch the worker
//! hands every runner the table's changes and starts the queued copies beside it ("Copies").
//!
//! ## Copies
//!
//! A copy the buffer pool's `Copy` queues starts with the next numbered batch that every rank of
//! the group runs, on the device's copy stream (or, for a copy inside the arena, on the stream of
//! the runner that issues it), together with every other copy queued up to the table job the batch
//! reads the tables behind: every rank of a group starts the same copies with the same batch.
//! Nothing the batch reads is a copy's destination, which no table entry names until the copy's
//! `Finish` was answered, and a copy's source stays the pool's until then; so a batch depends on
//! none of the copies it carries, and its end does not wait for them. A batch that carries the
//! copies of a long request's cache to the host ends when its own work ends, as one that carries
//! none.
//!
//! Each copy a batch starts is run by a runner whose memory holds both runs of each of its pairs
//! ([`Runner::maps`]), whichever runner serves the batch: the batch's own when it does, otherwise
//! the first that does (`crate::runner`, "Which runner runs a copy"). The runners return the
//! pending work of the copies they issued ([`Runner::copy`]), which the worker hands, as the set
//! named by the batch's number, to its copy lander: a thread beside the worker's that observes
//! each set's end and publishes it under the set's number (`CopyEnds`); a set that issued
//! nothing on a device stream ended as it started, and the worker publishes it then. A copy is
//! reported run when its
//! runner issued it and the device ran its set, and failed when the runner refused it, no runner
//! maps it, or the device did not run its set.
//!
//! The end of a copy reaches the buffer pool as its `Finish`, which only the party that needs the
//! copy's result waits for. A batch returns with its output the start of each copy that started
//! with it: the copy's `Finish`, neither applied nor stamped. The executor hands these back to the
//! group as a stamp ([`Job::Stamp`]), and each rank applies a `Finish` that names a copy it started
//! only once the copy lander published the end of the copy's set: until then the stamp is parked
//! off the worker's way ([`Job::Copied`]) while later batches run. The `Finish` is stamped with the
//! batch the copy started with, and the group's stamp returns it to the buffer pool once every rank
//! applied it, so the pool's completion of a store, a swap to host memory or a load follows the
//! copy's end on every rank, and a step's output follows only its own work.
//!
//! No copy starts outside a batch. A group whose worker holds copies no batch started, and for
//! which a step formed no other batch, is sent a batch with no rows: it takes its number, hands the
//! runners the tables' changes and starts the copies like any batch, and runs no forward; its
//! runner returns an output with no calls. A batch whose runner fails after copies started with it
//! returns their starts with its failure ([`Error::Copies`]): the copies run on, and their
//! `Finish` is reported as any copy's.
//!
//! The moves of pages a batch carries are not such copies: the batch reads the moved pages at
//! their new place, so their copies run on its runner's stream ahead of it, its end covers them,
//! and the copy budget bounds the bytes one batch moves (`worker_config.copy_budget`, carried by the
//! batch as [`ScheduleOutput::copy_budget`] so every rank of a group carries the same moves).
//!
//! The rank counts the numbered jobs it has *launched* (the stamp a request gets when the rank
//! applies it) and the ones it has *ended*: the last number whose job, and every earlier one,
//! completed on the device. The count is the executor's verified `hlse_core::executor::Rank`,
//! which the group's [`Watermark`] word and the route's sequencer complete. The rank states its
//! ended sequence to the group's [`Watermark`] before the job's submission completes, so the
//! group's `completed` word has passed a batch by the time its output is read. A numbered job that
//! failed counts as ended only once the device has passed everything the runners issued; while
//! that is unknown, nothing after it counts as ended either.
//!
//! ## Completion and waiting
//!
//! A job's [`Submission`] completes when the worker has performed the job: for a batch, when
//! the runner returned its output, which it does once the device completed the batch. The
//! worker never polls: an idle worker blocks on its queue, and what must wait for the device
//! waits on a stream event ([`Graphs::wait`](crate::runner::graphs::Graphs::wait),
//! `platform::CudaEvent::synchronize`).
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
//! | [`watchdog`] | [`Watchdog`](watchdog::Watchdog): when the control thread looks at the jobs in flight, and which it reports |
//! | [`capture`] | The capture thread, and the readiness of what it captured |
//! | [`completion`] | [`Submission`], [`Watermark`], and how operations settle |
//! | [`error`] | The one error of device work |

pub(crate) mod capture;
pub mod completion;
pub use crate::error::{Error, Result};
pub(crate) mod queue;
mod thread;
pub(crate) mod watchdog;

use self::thread::Thread;

use std::collections::{BTreeMap, BTreeSet};
use std::ffi::CStr;
use std::sync::atomic::{AtomicI32, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use crossbeam_channel::Receiver;
use ops::Generation;
use platform::DeviceId;
use storage::runtime::{GroupId, Request, RequestId};

use crate::scheduler::Mapping;

use crate::batch::{BatchId, ScheduleOutput};

use self::completion::{Status, Submission, Waker};

/// The fault of a worker's device: settled once, failed with the sticky error the worker found on
/// its context, and never otherwise. Its subscribers are told when it settles.
pub(super) type Fault = self::completion::Completion<Waker, (), platform::Error>;
pub use self::completion::Watermark;
pub(crate) use self::queue::Queue;
use crate::runner::buckets::Bucket;
use crate::runner::graphs::Launches;
use crate::runner::{GraphOptions, Runner};
use crate::storage::pool::PageTable;

use self::capture::{Capturer, Key, Readiness};
use platform::Background;

/// What starting a batch's copies and writing the tables before it issued: the copies, which the
/// batch returns the start of and whose end the copy lander observes, and the table writes, which
/// the batch's end covers.
pub(super) struct Started {
    /// Each copy's request, in the order they were queued, with whether its runner issued it.
    pub(super) copies: Vec<(RequestId, bool)>,
    /// The pending work of the table writes and resets issued on each runner's stream before the
    /// batch.
    pub(super) written: platform::Event<platform::Pending>,
}

impl Started {
    /// What a batch that started `copies` and follows `written` holds.
    pub(super) fn new(
        copies: Vec<(RequestId, bool)>,
        written: platform::Event<platform::Pending>,
    ) -> Self {
        Self { copies, written }
    }

    /// What a batch that starts no copy and follows `written` holds.
    pub(super) fn written(written: platform::Event<platform::Pending>) -> Self {
        Self::new(Vec::new(), written)
    }
}

/// How often a rank states with a batch result what its serving forwards accumulated beside the
/// batches: their operator launches (`ForwardStats::kernel_launches`) and the tokens their routed
/// layers' experts took (`ForwardStats::expert_tokens`). The daemon's statistics period.
pub(super) const COUNT_PERIOD: std::time::Duration = std::time::Duration::from_secs(1);

/// What a kernel generation of other graph options prepares of a worker's runners
/// ([`Worker::prepare`], [`Runner::reshape`]): the options, and for each runner, by its index
/// among the worker's, the region its shape's graphs take (`None` for the runner's own), the
/// bytes of the input values of one replay of the shape, and the bytes of the planning region
/// its captured buckets plan in ([`Measured`]). A runner whose
/// computation no option shapes takes the generation in its graphs.
///
/// A worker prepares its shapes at a batch boundary of its scheduler, where it serves nothing
/// and gives no memory back. Whatever a shape maps there that counts in the device's quota is
/// therefore booked before, while the worker serves, and handed over here: the regions as
/// leases, the step pages and the other private allocations as reservations.
pub(crate) struct Reshape {
    pub(crate) options: GraphOptions,
    /// The model the generation loaded for its shapes: the serving checkpoint with its drafter
    /// loaded or released, or opened in another deployment module; `None` for shapes of the
    /// serving model.
    pub(crate) model: Option<crate::runner::model::Model>,
    /// Per runner: the region its shape computes in (`None` for the runner's own), and the bytes
    /// of a replay's host values, of its planning region and of its native calls' device state
    /// (`crate::runner::PrepareConfig::Shape`).
    pub(crate) regions: Vec<(Option<platform::Lease>, u64, u64, u64)>,
    /// For each runner, the storage booked on the worker's device for the step pages its shape
    /// holds of its own (`Measured::pages`), which the runner's preparation takes and maps;
    /// `None` for a shape that holds none, and once taken. A reservation no preparation took
    /// is given back when the reshape drops.
    pub(crate) pages: Vec<Mutex<Option<platform::private::PrivateReservation>>>,
    /// For each runner, the storage booked on the worker's device for the other private
    /// allocations of its shape (`Measured::private`), which its preparation draws the segments
    /// it maps from; `None` for a shape that books none, and once taken. What no preparation
    /// took is given back when the reshape drops.
    pub(crate) private: Vec<Mutex<Option<platform::private::PrivateReservation>>>,
    /// Precomputed bucket profiles from [`Worker::measure`] per runner, adopted onto each
    /// reshaped runner's graphs so capture avoids redundant meta-forward examinations.
    pub(crate) profiles: Vec<Option<crate::runner::graphs::Profiles>>,
    /// Whether reshaped buckets must run fresh native planning walks even when previously planned
    /// on this device (`true` for model/drafter/speculative changes; `false` for non-native
    /// option changes like `max_logprobs` or bucket lists).
    pub(crate) force_replan: bool,
    /// Whether every bucket of the runners the options shape nothing of is captured again as
    /// well: CUPTI samples the graphs' program counters otherwise than for the serving ones.
    pub(crate) recapture: bool,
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
/// generation compiles it under (`ops::Generation::replaced`).
pub(crate) struct Sources {
    pub(crate) replaced: BTreeMap<builder::Key, builder::Key>,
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
}

/// The generation a profile run of a generation keys its modules under: `serving`, the
/// generation a runner serves, with `sources`, the kernel sources of the generation's packages,
/// when they are stated.
/// What a runner's region holds now, which a shape measured for it is set against
/// ([`Measured`]): the region's bytes, its base address, the bytes of its call state, and the
/// bytes of the planning region its walks plan in, on the GPU the runner's graphs issue on.
#[derive(Clone, Copy)]
struct Held {
    region: u64,
    region_base: u64,
    state: u64,
    planning: u64,
    gpu: Option<platform::DeviceId>,
}

/// What `graphs`, a runner's serving graphs, hold now ([`Held`]).
fn held(graphs: &crate::runner::graphs::Graphs) -> Held {
    Held {
        region: graphs.region_bytes(),
        region_base: graphs.region_base(),
        planning: graphs.planning_bytes(),
        gpu: graphs.gpu(),
        state: graphs.state_bytes(),
    }
}

/// The shape a runner's `measure` states, by the profile run of its forward on the calling thread
/// ([`Worker::measure`], [`Worker::size`]), set against what the runner's region holds now;
/// `None` for a runner whose computation no option shapes.
///
/// # Errors
///
/// What the profile run refuses.
fn measured(measure: Option<(crate::runner::Measure, Held)>) -> Result<Option<Measured>> {
    let Some((measure, held)) = measure else {
        return Ok(None);
    };
    let instance = &*measure.instance;
    let graphs = instance.graphs();
    graphs.profile_run(instance)?;

    let peak = graphs.peak();
    let captured = instance.buckets();
    let planning = graphs.planning_peak(&captured);
    // A shape whose captured buckets plan past the runner's planning region takes a planning
    // region of its own at its preparation (`Graphs::over`), a private allocation beside the
    // runner's measure's.
    let own_planning = match held.gpu {
        Some(gpu) if planning > held.planning => {
            let bytes = usize::try_from(planning)
                .map_err(|_| Error::Invalid("a planning region past the address space".into()))?;
            platform::private::segment_bytes(gpu, bytes)?
        }
        _ => 0,
    };

    Ok(Some(Measured {
        keys: graphs.keys(),
        profiles: graphs.profiles(),
        peak,
        values: graphs.input_peak(),
        planning,
        region: held.region,
        region_base: held.region_base,
        held_state: held.state,
        pages: measure.pages,
        private: measure.private + own_planning,
    }))
}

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
/// region ([`Worker::profile`]): holds each captured bucket's candidate launches so
/// `Thread::prepare_runner` can reconcile them against the runner's live `Graphs::held()` right
/// at the `Steady -> Preparing` transition.
pub(crate) struct Profiled {
    /// The capture and planning instances computing with the model, whose meta forwards stated
    /// the launches: the capture thread captures the changed buckets over them.
    pub(crate) instances: capture::Pair,
    /// Per-bucket launch profiles computed for every captured bucket of the candidate model
    /// (`Graphs::forward_launches`). Compared against the live serving graphs in
    /// `Thread::prepare_runner` so any cold bucket captured on demand between `Worker::profile`
    /// and `Worker::prepare` is reconciled instead of silently keeping its superseded graph.
    pub(crate) launches: BTreeMap<Bucket, Launches>,
    /// Whether probe points moved (or CUPTI recapture was requested), forcing every live serving
    /// bucket to recapture even when its launches are unchanged.
    pub(crate) moved: bool,
    /// Every launch-table entry the model's forwards of every bucket, eager ones included,
    /// launch: the modules a generation loads before its captures.
    pub(crate) keys: BTreeSet<ops::LaunchRecord>,
    /// Whether every forward of the model fits the runner's region, the host values of a
    /// replay fit a slot of its input buffer, and the planning walk of every captured bucket fits the
    /// runner's standing planning region: a model that does not computes in a shape of its own
    /// ([`Change::Shapes`]).
    pub(crate) fits: bool,
}

/// Module compile-key replacements (`old_key -> new_key`) eligible for `Graph::with_functions`
/// retargeting of a single bucket.
pub(crate) type ReplacedKeys = BTreeMap<builder::Key, builder::Key>;

impl Profiled {
    /// Reconciles this candidate model's profiled launches against `live_held`, the runner's live
    /// serving graphs after `evict_unused()` at `Steady -> Preparing`.
    ///
    /// Uncaptured cold buckets absent from `live_held` remain uncaptured until hit on demand;
    /// every live held bucket whose launches differ from the candidate (or all live held buckets
    /// when `self.moved` or when absent from `self.launches`) is returned in `changed`, together
    /// with any eligible zero-recapture `Graph::with_functions` module-replacement maps.
    pub(crate) fn diff_held(
        &self,
        live_held: &BTreeMap<Bucket, Launches>,
    ) -> (BTreeMap<Bucket, Launches>, BTreeMap<Bucket, ReplacedKeys>) {
        let mut changed = BTreeMap::new();
        let mut retarget_maps = BTreeMap::new();
        for (bucket, kept) in live_held {
            let Some(next) = self.launches.get(bucket) else {
                changed.insert(bucket.clone(), kept.clone());
                continue;
            };
            if self.moved || kept != next {
                if !self.moved
                    && let Some(map) = extract_retarget_map(kept, next)
                {
                    retarget_maps.insert(bucket.clone(), map);
                }
                changed.insert(bucket.clone(), kept.clone());
            }
        }
        (changed, retarget_maps)
    }
}

/// One runner's shape under a generation's graph options, measured by a profile run of its
/// forward over graphs that hold no device ([`Worker::measure`]).
#[derive(Clone, Debug, Default)]
pub(crate) struct Measured {
    /// The kernels the shape launches.
    pub(crate) keys: BTreeSet<ops::LaunchRecord>,
    /// Bucket launch tables and peaks from the measure profile run, reused on the reshaped graphs.
    pub(crate) profiles: crate::runner::graphs::Profiles,
    /// The bytes of the region the shape's forwards allocate in, its input tensors included
    /// (`Graphs::peak`).
    pub(crate) peak: u64,
    /// The bytes of host values one replay of the shape copies (`Graphs::input_peak`).
    pub(crate) values: u64,
    /// The bytes of planning region the planning walks of the shape's captured buckets compute in
    /// (`Graphs::planning_peak`).
    pub(crate) planning: u64,
    /// The bytes of the runner's region now: a shape whose peak it holds computes in it.
    pub(crate) region: u64,
    /// The bytes of device state the runner's region holds now (`Graphs::state_bytes`): a shape
    /// whose calls keep more computes in a region of its own, whatever its peak.
    pub(crate) held_state: u64,
    /// The base device address of the runner's region now, identifying its entry in the rank's
    /// graph pool (`GraphPool::runner_of`); zero on the meta backend.
    pub(crate) region_base: u64,
    /// The bytes of the step pages the shape holds of its own (`Measure::pages`), which its
    /// preparation maps on the worker's device; zero for a shape that steps through the pages
    /// the runner's arena laid out.
    pub(crate) pages: u64,
    /// The bytes the device's quota books for the shape's other private allocations, which its
    /// preparation makes on the worker's device: the runner's (`Measure::private`), and a
    /// planning region of its own when its captured buckets plan past the runner's.
    pub(crate) private: u64,
}

impl Measured {
    /// Whether the shape needs a region of its own rather than its runner's region now. A shape
    /// that computes in its runner's region takes the block of call state at the region's start
    /// as it stands (`Graphs::over`): its input tensors and allocations follow that block rather
    /// than one of its own size. A shape whose calls keep more state than the block holds, or
    /// whose forwards do not fit after it, needs a region of its own.
    pub(crate) fn needs_region(&self) -> bool {
        let align = ops::allocator::ALIGNMENT;
        let state = self.profiles.state();
        let in_place =
            self.peak - state.next_multiple_of(align) + self.held_state.next_multiple_of(align);
        state > self.held_state || in_place > self.region
    }
}

/// A pure host-state control operation run on the worker thread between two jobs with NO
/// `&Background` capability and zero GPU synchronization.
pub(crate) type HostOperation = Box<dyn FnOnce(&mut [Box<dyn Runner>]) -> Result<()> + Send>;

/// A non-blocking fenced control operation run on the worker thread between two jobs with NO
/// `&Background` capability: receives the combined `Event<Pending>` (covering pending page-table
/// writes and a non-blocking [`platform::fence_streams`] across this epoch's `StreamScope`) so the caller
/// can await device completion off-worker while the serving worker immediately resumes batches.
pub(crate) type FenceOperation = Box<
    dyn FnOnce(platform::Event<platform::Pending>, &mut [Box<dyn Runner>]) -> Result<()> + Send,
>;

/// A background-capable control call without GPU quiesce (reads or builds host state beside
/// in-flight steps).
pub(crate) type Operation =
    Box<dyn FnOnce(&Background, &mut [Box<dyn Runner>]) -> Result<()> + Send>;

/// An exclusive quiesced control operation run at a batch boundary after the device has passed
/// everything the runners issued: receives `&Background` and the observed `Option<&platform::Quiet>`
/// (`Some` on a GPU worker, `None` on a CPU/meta worker) so callers never call `platform::quiesce`
/// twice.
pub(crate) type QuiescedOperation = Box<
    dyn FnOnce(&Background, Option<&platform::Quiet>, &mut [Box<dyn Runner>]) -> Result<()> + Send,
>;

/// Mode-typed payload of [`Job::Control`].
///
/// Separating pure host updates and non-blocking GPU fence handoffs from exclusive quiesced
/// barriers enforces at compile time that non-blocking worker callbacks receive no `&Background`
/// capability and never trigger `cuEventSynchronize` on the serving worker thread.
pub(crate) enum ControlOperation {
    /// Pure host-state read or install: zero GPU sync, zero table flush, no `&Background`.
    Host(HostOperation),
    /// Non-blocking GPU fence handoff: flushes device tables and records [`platform::fence_streams`],
    /// handing the pending fence to the callback with no `&Background` so GPU waits run off-worker.
    Fence(FenceOperation),
    /// Background-capable host call without GPU quiesce ([`Worker::call`]).
    Call(Operation),
    /// Exclusive quiesced barrier for in-place VA mutations (weight rebind, graph-pool sleep/wake).
    Quiesce(QuiescedOperation),
}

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

/// Decision broadcast by the cross-host batch prepare barrier once every participating rank has
/// either completed Phase-1 preparation or at least one rank failed / disconnected.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum PrepareOutcome {
    /// Every participating rank across all hosts completed pre-collective preparation; proceed
    /// into collective execution.
    Proceed,
    /// At least one rank failed preparation, closed, or disconnected; abort before entering any
    /// collective kernel.
    Abort(String),
}

/// Callback invoked at most once (outside [`PrepareGate`]'s mutex) when a gate transitions from
/// undecided to [`PrepareOutcome::Abort`].
type PrepareAbortHook = Box<dyn FnOnce(String) + Send>;

#[derive(Default)]
struct PrepareGateState {
    decision: Option<PrepareOutcome>,
    on_abort: Option<PrepareAbortHook>,
}

/// One-shot decision gate awaited by workers of a cross-host coordinated batch after completing
/// Phase-1 preparation (`write_tables` + [`Runner::prepare_batch`]) and before launching any
/// cross-rank collective.
#[derive(Default)]
pub(crate) struct PrepareGate {
    state: Mutex<PrepareGateState>,
    ready: Condvar,
}

impl PrepareGate {
    /// Creates an undecided prepare gate.
    #[cfg(test)]
    pub(crate) fn new() -> Arc<Self> {
        Arc::new(Self::default())
    }

    /// Creates an undecided prepare gate that invokes `on_abort` outside its lock if the gate
    /// settles on [`PrepareOutcome::Abort`].
    ///
    /// Coordinators (`BatchBarrier`, `HostPrepare`) install a `Weak`-backed abort hook so a local
    /// `Queue::{wait_prepare, begin_close}` aborting the gate immediately propagates the abort to
    /// remote peers or the scheduler node instead of leaving the barrier undecided.
    pub(crate) fn with_on_abort(on_abort: impl FnOnce(String) + Send + 'static) -> Arc<Self> {
        Arc::new(Self {
            state: Mutex::new(PrepareGateState {
                decision: None,
                on_abort: Some(Box::new(on_abort)),
            }),
            ready: Condvar::new(),
        })
    }

    /// Atomically settles the gate with `outcome` if undecided, returning the winning terminal
    /// [`PrepareOutcome`] and whether this call was the one that settled it.
    ///
    /// Any installed `on_abort` hook is dropped on `Proceed` and invoked outside the lock on
    /// `Abort`, preventing lock nesting or reference cycles.
    pub(crate) fn settle(&self, outcome: PrepareOutcome) -> (PrepareOutcome, bool) {
        let (winning, settled, abort_hook) = {
            let mut state = service::lock(&self.state);
            if let Some(existing) = state.decision.as_ref() {
                return (existing.clone(), false);
            }
            let hook = state.on_abort.take();
            state.decision = Some(outcome.clone());
            self.ready.notify_all();
            let abort_hook = match &outcome {
                PrepareOutcome::Proceed => {
                    drop(hook);
                    None
                }
                PrepareOutcome::Abort(reason) => hook.map(|cb| (cb, reason.clone())),
            };
            (outcome, true, abort_hook)
        };
        if let Some((cb, reason)) = abort_hook {
            cb(reason);
        }
        (winning, settled)
    }

    /// Records the first terminal decision and wakes every waiting worker. Returns `true` if this
    /// call settled the gate, or `false` if a decision was already recorded.
    pub(crate) fn decide(&self, outcome: PrepareOutcome) -> bool {
        self.settle(outcome).1
    }

    /// Releases all waiting workers to proceed into collective execution.
    pub(crate) fn proceed(&self) -> bool {
        self.decide(PrepareOutcome::Proceed)
    }

    /// Aborts the coordinated batch for all waiting workers with `reason`.
    pub(crate) fn abort(&self, reason: impl Into<String>) -> bool {
        self.decide(PrepareOutcome::Abort(reason.into()))
    }

    /// Returns the recorded abort reason if this gate has already settled on
    /// [`PrepareOutcome::Abort`].
    pub(crate) fn abort_reason(&self) -> Option<String> {
        match service::lock(&self.state).decision.as_ref() {
            Some(PrepareOutcome::Abort(reason)) => Some(reason.clone()),
            _ => None,
        }
    }

    /// Blocks until the gate is decided and returns the terminal [`PrepareOutcome`].
    pub(crate) fn wait(&self) -> PrepareOutcome {
        let mut state = service::lock(&self.state);
        loop {
            if let Some(outcome) = state.decision.as_ref() {
                return outcome.clone();
            }
            state = self
                .ready
                .wait(state)
                .unwrap_or_else(std::sync::PoisonError::into_inner);
        }
    }
}

/// Callback invoked at most once when a local worker finishes or aborts Phase-1 batch preparation.
type PrepareReport = Box<dyn FnOnce(std::result::Result<(), String>) + Send>;

/// RAII Phase-1 preparation ticket attached to a coordinated cross-host [`Job::Execute`].
///
/// If the job is dropped before [`Self::report_prepared`] is called (for example, cancelled by
/// `Queue::begin_close`, skipped on a sticky device error, failed in preparation, or unwound on
/// panic), [`Drop`] automatically reports a preparation failure so no peer host can ever hang
/// waiting for this rank.
pub(crate) struct PrepareTicket {
    gate: Arc<PrepareGate>,
    on_prepared: Option<PrepareReport>,
}

impl PrepareTicket {
    /// Creates a preparation ticket linked to `gate` and reporting via `on_prepared`.
    pub(crate) fn new(
        gate: Arc<PrepareGate>,
        on_prepared: impl FnOnce(std::result::Result<(), String>) + Send + 'static,
    ) -> Self {
        Self {
            gate,
            on_prepared: Some(Box::new(on_prepared)),
        }
    }

    /// Reports Phase-1 preparation success and returns the [`PrepareGate`] to await for the
    /// group's release/abort decision.
    pub(crate) fn report_prepared(mut self) -> Arc<PrepareGate> {
        if let Some(callback) = self.on_prepared.take() {
            callback(Ok(()));
        }
        Arc::clone(&self.gate)
    }

    /// Explicitly reports a Phase-1 preparation error with its exact diagnostic message.
    pub(crate) fn fail(mut self, reason: String) {
        if let Some(callback) = self.on_prepared.take() {
            callback(Err(reason));
        }
    }
}

impl Drop for PrepareTicket {
    fn drop(&mut self) {
        if let Some(callback) = self.on_prepared.take() {
            callback(Err(
                "worker aborted or closed before completing batch preparation".to_owned(),
            ));
        }
    }
}

/// RAII ticket attached to [`Job::SanitizerSlot`] ensuring that if the job is cancelled by
/// `Queue::begin_close`, skipped on a sticky device error, rejected on submit, or aborted at
/// Phase-1 consensus, any uncommitted Phase-1 [`PrepareTicket`] aborts first and the owning
/// [`SanitizerSlotRegistry`] is idempotently notified via `note_serving_declined` so committed
/// multi-GPU sanitizer steps hand off immediately to direct execution.
pub(crate) struct SanitizerSlotTicket {
    pub(super) route_id: u64,
    pub(super) token: u64,
    pub(super) device: DeviceId,
    pub(super) prepare: Option<PrepareTicket>,
    slots: Option<Arc<crate::process::control::sanitizer_slot::SanitizerSlotRegistry>>,
    executed: bool,
}

impl SanitizerSlotTicket {
    pub(crate) fn new(
        route_id: u64,
        token: u64,
        device: DeviceId,
        prepare: PrepareTicket,
        slots: Option<Arc<crate::process::control::sanitizer_slot::SanitizerSlotRegistry>>,
    ) -> Self {
        Self {
            route_id,
            token,
            device,
            prepare: Some(prepare),
            slots,
            executed: false,
        }
    }

    pub(super) fn registry(
        &self,
    ) -> Option<&Arc<crate::process::control::sanitizer_slot::SanitizerSlotRegistry>> {
        self.slots.as_ref()
    }

    pub(super) fn mark_executed(&mut self) {
        self.executed = true;
    }
}

impl Drop for SanitizerSlotTicket {
    fn drop(&mut self) {
        // Abort any uncommitted Phase-1 barrier before recording serving decline.
        drop(self.prepare.take());
        if !self.executed
            && let Some(slots) = &self.slots
        {
            slots.note_serving_declined(self.device, self.token, self.route_id);
        }
    }
}

/// Roles of streams a worker reserves per runner at startup so generation updates beside serving
/// never block on driver stream creation: serving, capture, planning, and trial/profile update.
const STREAM_ROLES: [&str; 4] = ["serving", "capture", "planning", "update"];
const STREAMS_RESERVED: usize = STREAM_ROLES.len();

/// One job of a worker's queue.
pub(crate) enum Job {
    /// Execute one batch through the runner that serves its phase. `sequence` is the batch's
    /// number among the group's jobs that address its device block tables; an expert join has
    /// none.
    Execute {
        batch: Arc<ScheduleOutput>,
        sequence: Option<u64>,
        /// The position of the last of the group's table jobs the batch reads the tables behind
        /// ([`queue`], "Two lanes"): the worker takes the batch once it applied that job, and the
        /// batch starts the copies and carries the moves queued up to it.
        tables: u64,
        guard: Option<PassGuard>,
        prepare: Option<PrepareTicket>,
    },
    /// End `batch`, numbered `sequence`, whose host work its runner started and which ended:
    /// the runner writes what the work produced, and the batch returns the starts of the copies
    /// that started with it, which run on.
    Resume {
        batch: Arc<ScheduleOutput>,
        sequence: u64,
        /// The copies that started with the batch, and the runners that issued them.
        copies: Started,
        /// The batch's wait in the queue, and when its first turn began.
        queued: (Duration, Instant),
        guard: Option<PassGuard>,
        /// The batch's step in flight on the device, as the rank stated it to the driver gate
        /// when it launched it; its end is stated when this job's turn takes it.
        step: platform::step_slack::Step,
    },
    /// Take the number of a batch another rank of the group runs alone, and run nothing.
    /// When `wait` is present, this worker waits for that gate before entering a subsequent
    /// collective batch.
    Pass {
        sequence: u64,
        wait: Option<PassGate>,
    },
    /// Map `mappings`, in order, into the rank's device block tables ([`PageTable::map`]):
    /// mapping `i` is the group's table job number `first + i`.
    Map {
        first: u64,
        mappings: Arc<[Mapping]>,
    },
    /// Apply requests to the rank's device block tables ([`PageTable::apply_request`]) and return them
    /// stamped with the number of the last job the rank launched, as the group's table job number
    /// `position`. The worker applies them once it launched the batch numbered `after`, the last
    /// the group handed before them: every batch that may read the entries they take away
    /// launched, so the stamp covers it.
    Stamp {
        position: u64,
        after: u64,
        requests: Vec<Request>,
    },
    /// Complete a [`Job::Stamp`] after its state-ring settle event finished on the device off the
    /// worker thread (`Thread::stamp_lander`).
    FinishStamp {
        id: u64,
        requests: Vec<Request>,
        outcome: Arc<Mutex<Option<Result<()>>>>,
    },
    /// Apply and stamp a [`Job::Stamp`] whose `Finish`es name block copies the rank started,
    /// once the copy lander published the end of every one of them (`Thread::stamp`): parked
    /// until then under its number `id`.
    Copied { id: u64, requests: Vec<Request> },
    /// Register dynamically attached temporary switch-time host regions and per-rank copy part
    /// bits on the rank's [`PageTable`].
    AttachHostRegions {
        regions: Vec<(u8, u64)>,
        parts: Vec<(u8, Option<u32>)>,
    },
    /// Remove detached temporary switch-time host regions from the rank's [`PageTable`].
    DetachHostRegions(Vec<u8>),
    /// Hand the foreground active startup buckets the runners state and have no graph of to the
    /// capture thread, under the serving generation: the blocking warm-up phase.
    Capture {
        profile: crate::runner::buckets::WarmupProfile,
    },
    /// Begin preparing a generation beside the serving one on every runner and hand its buckets
    /// to the capture thread, the most replayed first; with a reshape, a generation of other
    /// graph options, whose runners capture every bucket of their shapes under them; with a
    /// replacement, a generation of another model, whose runners capture the buckets whose
    /// launches it changes.
    Prepare(Arc<Generation>, Change),
    /// Install what the capture thread stashed for one bucket of the generation of this number
    /// (a no-op when already popped and installed on demand or when the generation was cancelled).
    Captured { generation: u64, key: Key },
    /// Phase-1 cross-rank cold-graph staging: validates and moves a pre-instantiated cold graph
    /// for `(generation, key)` into `Graphs::staged_cold` without activating replay yet, reporting
    /// [`completion::ColdInstallAck::Installed`] or [`completion::ColdInstallAck::Dropped`] via
    /// `ack`.
    StageCold {
        generation: u64,
        key: Key,
        ack: completion::ColdAckTicket,
    },
    /// Phase-2 or single-rank cold-graph activation or discard for `(generation, key)`. Ordered
    /// across all ranks of a multi-rank group through `Route` so every rank activates (or
    /// discards) the graph at the same batch boundary.
    InstallCold {
        generation: u64,
        key: Key,
        action: completion::ColdInstallAction,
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
    /// Hardware-ordered sanitizer replay slot inserted between serving batches when a colocated
    /// in-process sanitizer shares a GPU with live serving epochs.
    SanitizerSlot(SanitizerSlotTicket),
    /// Call `operation` with the runners between two jobs under the synchronization and capability
    /// boundary encoded by [`ControlOperation`].
    Control {
        /// What the operation does, for a stall report and a failure.
        label: String,
        operation: ControlOperation,
    },
    /// Settle the failure `error` of a job of the rank, the group's job numbered `sequence` when
    /// it is a numbered one: once the device has passed everything the rank issued, report the
    /// start of each of `copies`, which started with the job and run on, and the moves the job
    /// carried as carried out, and end the job's number. A failed job's turn leaves its
    /// settlement to this remainder, taken in the lane of table jobs, whose jobs hold the
    /// capability a wait for the device requires ([`queue::Background`]); the job's submission
    /// completes with it.
    Settle {
        sequence: Option<u64>,
        error: Box<Error>,
        copies: Vec<(RequestId, bool)>,
    },
}

impl Job {
    /// The batch the job executes or ends.
    fn batch(&self) -> Option<&ScheduleOutput> {
        match self {
            Self::Execute { batch, .. } | Self::Resume { batch, .. } => Some(batch),
            _ => None,
        }
    }

    /// Whether the job keeps the rank's device block tables: it is taken in the queue's lane of
    /// table jobs ([`queue`], "Two lanes").
    fn keeps_tables(&self) -> bool {
        matches!(
            self,
            Self::Map { .. }
                | Self::Stamp { .. }
                | Self::FinishStamp { .. }
                | Self::Copied { .. }
                | Self::AttachHostRegions { .. }
                | Self::DetachHostRegions(_)
                | Self::Settle { .. }
        )
    }

    /// Whether the job runs a runner's forwards, whose time the worker counts: a batch with
    /// no rows runs none, and a host batch's work is the host's.
    fn runs_forwards(&self) -> bool {
        match self {
            Self::Execute { batch, .. } => forwards(batch),
            _ => false,
        }
    }

    /// The key of the job whose remainder this is, waiting for off-thread work to end.
    fn waits(&self) -> Option<queue::ParkKey> {
        match self {
            Self::Resume { sequence, .. } => Some(queue::ParkKey::Batch(*sequence)),
            Self::FinishStamp { id, .. } => Some(queue::ParkKey::Stamp(*id)),
            Self::Copied { id, .. } => Some(queue::ParkKey::Copies(*id)),
            _ => None,
        }
    }

    /// The name of the NVTX range a turn of the job is marked with on a timeline
    /// ([`profiling::ranges`]): one per kind of job.
    fn range(&self) -> &'static CStr {
        match self {
            Self::Execute { .. } => c"hlse.worker.execute",
            Self::Resume { .. } => c"hlse.worker.resume",
            Self::Pass { .. } => c"hlse.worker.pass",
            Self::Map { .. } => c"hlse.worker.map",
            Self::Stamp { .. } => c"hlse.worker.stamp",
            Self::FinishStamp { .. } => c"hlse.worker.finish_stamp",
            Self::Copied { .. } => c"hlse.worker.copied",
            Self::AttachHostRegions { .. } => c"hlse.worker.attach_host_regions",
            Self::DetachHostRegions(_) => c"hlse.worker.detach_host_regions",
            Self::Capture { .. } => c"hlse.worker.capture",
            Self::Prepare(..) => c"hlse.worker.prepare",
            Self::Captured { .. } => c"hlse.worker.captured",
            Self::StageCold { .. } => c"hlse.worker.stage_cold",
            Self::InstallCold { .. } => c"hlse.worker.install_cold",
            Self::SwitchBuckets(..) => c"hlse.worker.switch_buckets",
            Self::Switch(_) => c"hlse.worker.switch",
            Self::Commit(_) => c"hlse.worker.commit",
            Self::Rollback(_) => c"hlse.worker.rollback",
            Self::SanitizerSlot(_) => c"hlse.worker.sanitizer_slot",
            Self::Control { .. } => c"hlse.worker.control",
            Self::Settle { .. } => c"hlse.worker.settle",
        }
    }
}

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
            Self::Map { first, mappings } => write!(
                formatter,
                "mapping {} completions into the block tables as table jobs {first} on",
                mappings.len()
            ),
            Self::Stamp { requests, .. } => write!(
                formatter,
                "applying and stamping {} requests",
                requests.len()
            ),
            Self::FinishStamp { requests, .. } => write!(
                formatter,
                "finishing settle for {} stamped requests",
                requests.len()
            ),
            Self::Copied { requests, .. } => write!(
                formatter,
                "applying and stamping {} requests once the copies they finish ended",
                requests.len()
            ),
            Self::AttachHostRegions { regions, .. } => write!(
                formatter,
                "registering {} temporary host regions on the block tables",
                regions.len()
            ),
            Self::DetachHostRegions(regions) => write!(
                formatter,
                "removing {} temporary host regions from the block tables",
                regions.len()
            ),
            Self::Capture { .. } => {
                formatter.write_str("warming up: capturing the runners' active buckets")
            }
            Self::Prepare(next, _) => write!(formatter, "preparing generation {}", next.number()),
            Self::Captured {
                generation, key, ..
            } => write!(
                formatter,
                "installing bucket {} of runner {} for generation {generation}",
                key.1, key.0
            ),
            Self::StageCold {
                generation, key, ..
            } => write!(
                formatter,
                "staging cold bucket {} of runner {} for generation {generation}",
                key.1, key.0,
            ),
            Self::InstallCold {
                generation,
                key,
                action,
            } => write!(
                formatter,
                "{} cold bucket {} of runner {} for generation {generation}",
                match action {
                    completion::ColdInstallAction::DirectInstall => "installing",
                    completion::ColdInstallAction::Activate => "activating",
                    completion::ColdInstallAction::Discard { .. } => "discarding",
                },
                key.1,
                key.0,
            ),
            Self::SwitchBuckets(number, keys) => write!(
                formatter,
                "switching {} buckets to generation {number}",
                keys.len()
            ),
            Self::Switch(number) => write!(formatter, "switching to generation {number}"),
            Self::Commit(number) => write!(formatter, "committing generation {number}"),
            Self::Rollback(number) => write!(formatter, "rolling back generation {number}"),
            Self::SanitizerSlot(ticket) => {
                write!(formatter, "executing sanitizer slot {}", ticket.token)
            }
            Self::Control { label, .. } => formatter.write_str(label),
            Self::Settle {
                sequence, copies, ..
            } => match sequence {
                Some(sequence) => write!(
                    formatter,
                    "settling the failure of job {sequence} and its {} copies",
                    copies.len()
                ),
                None => write!(
                    formatter,
                    "settling the failure of an unnumbered job and its {} copies",
                    copies.len()
                ),
            },
        }
    }
}

/// The graphs `runner`'s planning instance walks over: planning graphs, whose region of its own,
/// sized for the buckets the runner captures, its planning walks take their addresses and write
/// their runs in (`Graphs::planning`), for a runner that captures buckets; graphs
/// beside the runner's, which hold no memory of their own, for one that captures none (a media
/// runner, whose calls run eagerly), which plans nothing.
///
/// # Errors
///
/// As [`Graphs::planning`](crate::runner::graphs::Graphs::planning) and
/// [`Graphs::beside`](crate::runner::graphs::Graphs::beside).
pub(crate) fn planning(
    background: &Background,
    runner: &dyn Runner,
) -> crate::error::Result<crate::runner::graphs::Graphs> {
    let captured = runner.buckets();
    match captured.is_empty() {
        true => runner.graphs().beside(),
        false => runner.graphs().planning(background, &captured),
    }
}

/// The rank a batch runs on alone, when its media rows name one. `None` for a batch every rank of
/// the group runs, a video decode round and its encode among them.
///
/// # Errors
///
/// Rows that name different ranks, or some a rank and some none.
pub(crate) fn alone(batch: &ScheduleOutput) -> Result<Option<u32>> {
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
/// serves a peer's step. A scheduler sends one to a group whose worker holds copies no batch
/// started, or moves no batch carried, when a step formed no other batch for the group: it takes
/// its number, hands the runners the tables' changes, carries the moves and starts the queued
/// copies as any batch does, and runs no forward.
pub(super) fn empty(batch: &ScheduleOutput) -> bool {
    batch.requests.is_empty() && !batch.shape.is_expert_join()
}

/// Whether `batch` runs a forward on the device: it has rows, and its work is not the host's. Only
/// such a batch is a step its graphs' probe points name.
pub(super) fn forwards(batch: &ScheduleOutput) -> bool {
    !empty(batch) && !batch.shape.mode.is_host()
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
    /// Logical GPU ordinal used by [`SanitizerSlotRegistry`] (`device.0` on CUDA workers, or
    /// `rank` by default on pure-CPU test workers).
    slot_device: AtomicI32,
    /// The worker group the device is a rank of, and the rank's place among those that report to
    /// the group's [`Watermark`].
    group: GroupId,
    rank: usize,
    /// Deployment-wide global rank ordinal attributed to failures from this worker (may differ
    /// from local watermark index `rank` on multi-host peer processes).
    global_rank: u32,
    /// The number of the generation the worker started serving: what warm-up captures.
    first: u64,
    /// What the capture thread made ready, which the worker thread states as it installs it.
    readiness: Arc<Readiness>,
    queue: Arc<Queue>,
    counters: Arc<Counters>,
    /// The device's fault, which the worker thread settles; see [`Worker::on_fault`].
    fault: Arc<Fault>,
    /// Non-owning abort handles for every NCCL communicator used by this worker's runners, so
    /// epoch shutdown can abort stuck collectives before joining the worker thread without
    /// holding an extra strong reference to [`ops::Group`].
    communicators: Vec<platform::nccl::AbortHandle>,
    /// Activity gate for expert-union fallback joins: defers a peer's `expert_join` while this
    /// worker's scheduler holds in-flight real batches and flushes it immediately if the
    /// scheduler transitions to `in_flight == 0`.
    join_gate: Mutex<JoinGate>,
    #[cfg(test)]
    on_abort: Mutex<Vec<Box<dyn FnOnce() + Send>>>,
    thread: Option<JoinHandle<()>>,
}

/// Coordinates expert-union fallback joins with scheduler activity on one worker.
#[derive(Default)]
struct JoinGate {
    /// True while the worker's scheduler holds at least one in-flight real batch (`in_flight > 0`).
    active: bool,
    /// Latest deferred `expert_join` withheld while `active` was true; flushed immediately when
    /// `active` transitions to `false`.
    deferred: Option<ScheduleOutput>,
}

/// Per-slot profiling telemetry wired into a [`Worker`] thread (range markers and live NVTX
/// range toggle).
#[derive(Default)]
pub struct WorkerTelemetry {
    markers: Option<Arc<crate::profiling::markers::Markers>>,
    nvtx_ranges: Arc<std::sync::atomic::AtomicBool>,
}

impl WorkerTelemetry {
    /// Creates telemetry bound to the slot's range `markers` and live `nvtx_ranges` switch.
    pub(crate) fn new(
        markers: Option<Arc<crate::profiling::markers::Markers>>,
        nvtx_ranges: Arc<std::sync::atomic::AtomicBool>,
    ) -> Self {
        Self {
            markers,
            nvtx_ranges,
        }
    }
}

impl Worker {
    /// Starts the worker of `device` over `runners`, whose graphs serve `kernels`, as rank
    /// `rank` of the worker group whose device block tables `tables` holds for this rank, and
    /// which advances `watermark`.
    ///
    /// A batch starts every copy queued up to the table job it reads the tables behind; the
    /// copies run on the device's copy stream beside the batch's forward, and their end is
    /// observed apart from the batch's ("Copies" in the module documentation).
    ///
    /// `device` is the CUDA device the runners issue on: the worker keeps its context current on
    /// the thread and checks it for a sticky error. `None` is a worker of runners that hold no
    /// CUDA state (host work or meta graphs), wired to `telemetry`.
    ///
    /// From this call on the runners and the tables are the worker thread's alone.
    ///
    /// # Errors
    ///
    /// Tables and watermark of different groups, a rank that does not report to the watermark,
    /// or a thread that cannot start.
    #[allow(clippy::too_many_arguments)]
    pub fn spawn(
        background: &Background,
        device: Option<DeviceId>,
        runners: Vec<Box<dyn Runner>>,
        kernels: Arc<Generation>,
        tables: PageTable,
        watermark: Arc<Watermark>,
        rank: usize,
        telemetry: WorkerTelemetry,
    ) -> Result<Self> {
        let WorkerTelemetry {
            markers,
            nvtx_ranges,
        } = telemetry;
        let group = tables.group();
        if watermark.group() != group || rank >= watermark.ranks() {
            return Err(Error::Invalid(format!(
                "a worker of group {} as rank {rank} reports to the watermark of group {}, \
                 which has {} ranks",
                group.0,
                watermark.group().0,
                watermark.ranks()
            )));
        }

        let functions: Vec<String> = runners
            .iter()
            .flat_map(|runner| runner.functions().iter().cloned())
            .collect();
        let queue = Queue::new(functions);

        // Each runner's forward is instanced twice for the capture thread: over graphs beside
        // the runner's, which capture, and over planning graphs, which plan the first uses of
        // the native calls a capture records. The thread starts from what the rank's load
        // planned on the device, which the serving graphs hold until here.
        let mut instances = capture::Instances::new();
        let mut used = crate::runner::graphs::FirstUses::new();
        let mut planned = std::collections::BTreeSet::new();
        for (index, runner) in runners.iter().enumerate() {
            let graphs = runner.graphs();
            if let Some((first, buckets)) = graphs.take_load_plan() {
                used.extend(first);
                planned.extend(buckets.into_iter().map(|bucket| (index, bucket)));
            }
            instances.insert(
                index,
                runner.capture_pair(graphs.beside()?, planning(background, runner.as_ref())?)?,
            );
        }
        let readiness = Arc::new(Readiness::default());
        let first = kernels.number();
        let capturer = Capturer::spawn(
            device,
            (group, rank),
            instances,
            first,
            Arc::clone(&queue),
            Arc::clone(&readiness),
            (used, planned),
        )?;

        // The communicators the runners issue on, each once: several runners of a rank may share
        // a group. Extract non-owning abort handles before moving `groups` onto the worker thread
        // so `Arc::into_inner(group)` still succeeds during orderly `Thread::retire`, while forced
        // teardown can abort stuck collectives before joining the thread.
        let mut groups: Vec<Arc<ops::Group>> = Vec::new();
        for group in runners.iter().flat_map(|runner| runner.groups()) {
            if !groups.iter().any(|held| Arc::ptr_eq(held, &group)) {
                groups.push(group);
            }
        }
        let communicators: Vec<platform::nccl::AbortHandle> =
            groups.iter().map(|group| group.abort_handle()).collect();

        // The streams an update makes beside serving (the graphs of its instances, their groups'
        // side streams and the branches their started launches run on) are taken from streams
        // made here, before serving, and each is kept for reuse when its graphs are released
        // (`platform::Stream::reserve`), so no thread of the worker waits for the driver to make
        // one beside serving.
        if let Some(device) = device {
            let (least, _) = platform::Stream::priority_range(device).map_err(|error| {
                Error::transport_source("querying the device's stream priority range", error)
            })?;
            let serving = platform::Stream::serving_priority(device).map_err(|error| {
                Error::transport_source("querying the device's serving stream priority", error)
            })?;
            platform::Stream::reserve(device, least, STREAMS_RESERVED * runners.len()).map_err(
                |error| Error::transport_source("reserving the update's streams", error),
            )?;
            if serving != least {
                platform::Stream::reserve(device, serving, STREAMS_RESERVED * runners.len())
                    .map_err(|error| {
                        Error::transport_source("reserving the serving streams", error)
                    })?;
            }
            ops::Group::reserve_side_streams(device, STREAMS_RESERVED * groups.len()).map_err(
                |error| Error::transport_source("reserving the update's streams", error),
            )?;
            ops::Context::reserve_branch_streams(
                device,
                STREAMS_RESERVED * runners.len() * ops::context::BRANCH_STREAMS,
            )
            .map_err(|error| Error::transport_source("reserving the update's streams", error))?;
        }

        let counters = Arc::new(Counters::default());
        let fault = Arc::new(Fault::default());

        let state = Thread::new(
            device,
            runners,
            groups,
            Arc::clone(&queue),
            capturer,
            Arc::clone(&readiness),
            Arc::clone(&counters),
            Arc::clone(&fault),
            tables,
            watermark,
            rank,
            markers,
            nvtx_ranges,
        );
        let name = match device {
            Some(device) => format!("worker-{}", device.0),
            None => "worker-host".to_owned(),
        };
        let slot_ctx = crate::process::control::host::EpochContext::current();
        // The worker thread holds a capability and lends it only to the jobs between its batches
        // ([`queue::Queue::next`]); its driver calls are admitted as its epoch's background
        // threads' are.
        let admission = slot_ctx.admission();
        let thread = platform::background::spawn(
            std::thread::Builder::new().name(name),
            admission,
            move |background| {
                let _ctx = slot_ctx.enter();
                state.run(background)
            },
        )
        .map_err(|error| Error::transport_source("starting a worker thread", error))?;

        Ok(Self {
            device,
            slot_device: AtomicI32::new(device.map_or(rank as i32, |d| d.0)),
            group,
            rank,
            global_rank: u32::try_from(rank).unwrap_or(u32::MAX),
            first,
            readiness,
            queue,
            counters,
            fault,
            communicators,
            join_gate: Mutex::new(JoinGate::default()),
            #[cfg(test)]
            on_abort: Mutex::new(Vec::new()),
            thread: Some(thread),
        })
    }

    /// Sets this worker's deployment-wide global rank ordinal (distinct from its local
    /// [`Watermark`] slot on multi-host peer processes).
    #[must_use]
    pub(crate) fn with_global_rank(mut self, global_rank: u32) -> Self {
        self.global_rank = global_rank;
        self
    }

    /// The CUDA device this worker issues on, if it has one.
    pub(crate) fn device(&self) -> Option<DeviceId> {
        self.device
    }

    /// Logical GPU ordinal used to look up [`Job::SanitizerSlot`] actions in
    /// [`crate::process::control::sanitizer_slot::SanitizerSlotRegistry`].
    pub(crate) fn slot_device(&self) -> DeviceId {
        DeviceId(self.slot_device.load(Ordering::Relaxed))
    }

    /// Overrides the logical GPU ordinal for pure-CPU tests where `self.device` is `None`.
    #[cfg(test)]
    pub(crate) fn set_slot_device(&self, device: DeviceId) {
        self.slot_device.store(device.0, Ordering::Relaxed);
    }

    /// Submits a hardware-ordered [`Job::SanitizerSlot`] between adjacent serving batches on this
    /// worker's queue.
    pub(crate) fn sanitizer_slot(
        &self,
        route_id: u64,
        token: u64,
        prepare: PrepareTicket,
    ) -> Result<Submission> {
        let slots = crate::process::control::host::current_sanitizer_slots();
        let ticket = SanitizerSlotTicket::new(route_id, token, self.slot_device(), prepare, slots);
        self.queue.submit(Job::SanitizerSlot(ticket))
    }

    /// The worker group the device is a rank of.
    pub(crate) fn group(&self) -> GroupId {
        self.group
    }

    /// The rank's place among those that report to the group's [`Watermark`].
    pub(crate) fn rank(&self) -> usize {
        self.rank
    }

    /// This worker's deployment-wide global rank ordinal for cross-host failure attribution.
    pub(crate) fn global_rank(&self) -> u32 {
        self.global_rank
    }

    /// Phase 1 of queue shutdown: rejects new submissions, cancels pending/parked jobs, and
    /// atomically reports in-flight and cancelled-execute state while holding an idle worker
    /// inside `Queue::next()` so it cannot enter `Thread::retire()` / `Communicator::try_destroy`
    /// before [`Self::abort_communicators`] runs.
    pub(crate) fn begin_close_queue(&self) -> queue::CloseReport {
        {
            let mut gate = service::lock(&self.join_gate);
            gate.active = false;
            gate.deferred = None;
        }
        self.queue.begin_close()
    }

    /// Phase 2 of queue shutdown: wakes the worker thread out of `Queue::next()` so it enters
    /// `Thread::retire()`, and cancels all readiness/capture waiters immediately so background
    /// jobs and trial bucket switchers unwind before worker join.
    pub(crate) fn finish_close_queue(&self) {
        self.readiness.shutdown();
        self.queue.finish_close();
    }

    /// Blocks until the worker thread has registered its active cross-host prepare gate inside
    /// `Queue::wait_prepare` (or the queue closes).
    #[cfg(test)]
    pub(crate) fn wait_until_waiting_prepare(&self) {
        self.queue.wait_until_waiting_prepare();
    }

    /// Closes the worker's queue in one step so its thread exits after draining queued work,
    /// without joining.
    ///
    /// Returns `true` if closing the queue cancelled a pending or parked batch execution turn.
    pub(crate) fn close_queue(&self) -> bool {
        {
            let mut gate = service::lock(&self.join_gate);
            gate.active = false;
            gate.deferred = None;
        }
        self.readiness.shutdown();
        self.queue.close()
    }

    /// Aborts every NCCL communicator owned by this worker's thread locally (`ncclCommAbort`)
    /// without waiting for the worker thread to exit first.
    ///
    /// Safe and idempotent to call before joining a worker thread that may be blocked inside a
    /// collective with a lost or wedged peer: once aborted, `Thread::retire`'s `Group::destroy`
    /// becomes a clean no-op instead of double-destroying the communicator.
    pub(crate) fn abort_communicators(&self, background: &Background) {
        for handle in &self.communicators {
            if let Err(error) = handle.abort(background) {
                tracing::warn!(
                    device = ?self.device,
                    %error,
                    "aborting a worker communicator before join failed"
                );
            }
        }
        #[cfg(test)]
        {
            let hooks = std::mem::take(&mut *service::lock(&self.on_abort));
            for hook in hooks {
                hook();
            }
        }
    }

    /// Registers a test callback invoked by [`Self::abort_communicators`] (modeling `ncclCommAbort`
    /// unblocking a collective on CPU-only test runs).
    #[cfg(test)]
    pub(crate) fn on_communicator_abort(&self, hook: impl FnOnce() + Send + 'static) {
        service::lock(&self.on_abort).push(Box::new(hook));
    }

    /// The function names the runners serve, in the runners' order: during a kernel generation
    /// whose shapes serve other functions, those of both shapes.
    pub(crate) fn functions(&self) -> Vec<String> {
        self.queue.functions()
    }

    /// Whether a runner of this worker serves `function`.
    pub(crate) fn serves(&self, function: &str) -> bool {
        self.queue.serves(function)
    }

    /// Submits `batch`, the group's job number `sequence`, for execution; the submission completes
    /// with the step's output and the start of each copy that started with it ("Copies"). When
    /// the batch fails after copies started with it, the failure carries their starts
    /// ([`Error::finished`]). The group's jobs reach every rank in the order of their numbers
    /// ([`Route`]).
    ///
    /// # Errors
    ///
    /// As [`Queue::submit`]: a batch no runner serves is refused here.
    #[cfg(test)]
    pub(crate) fn submit(
        &self,
        sequence: u64,
        batch: impl Into<Arc<ScheduleOutput>>,
    ) -> Result<Submission> {
        self.submit_prepared((sequence, 0), batch, None, None)
    }

    /// Submits `batch`, the group's job number `sequence`, which reads the tables behind the
    /// group's table job numbered `tables` ([`Job::Execute`]), with an optional [`PassGuard`]
    /// and cross-host [`PrepareTicket`].
    pub(crate) fn submit_prepared(
        &self,
        (sequence, tables): (u64, u64),
        batch: impl Into<Arc<ScheduleOutput>>,
        guard: Option<PassGuard>,
        prepare: Option<PrepareTicket>,
    ) -> Result<Submission> {
        self.queue.submit(Job::Execute {
            batch: batch.into(),
            sequence: Some(sequence),
            tables,
            guard,
            prepare,
        })
    }

    /// Submits `Pass` with an optional [`PassGate`] awaited before this worker launches any
    /// subsequent collective batch.
    pub(crate) fn pass_guarded(&self, sequence: u64, wait: Option<PassGate>) -> Result<Submission> {
        self.queue.submit(Job::Pass { sequence, wait })
    }

    /// Updates whether this worker's scheduler currently holds in-flight real batches
    /// (`in_flight > 0`). When transitioning to `false`, immediately flushes any deferred
    /// `expert_join` so waiting union peers never stall when a rank goes idle.
    pub(crate) fn set_scheduler_active(&self, active: bool) {
        let deferred = {
            let mut gate = service::lock(&self.join_gate);
            gate.active = active;
            if active { None } else { gate.deferred.take() }
        };
        if let Some(batch) = deferred {
            let _ = self.enqueue_join(batch);
        }
    }

    /// Submits `batch`, a member's part in an expert union's step it has no tokens for (variant
    /// `ExpertJoin`), which another member asks for: it addresses no device block table, so it
    /// takes no number and starts no copy.
    ///
    /// When this worker's scheduler currently has active in-flight real batches, the fallback join
    /// is deferred in `join_gate` so a slightly faster union peer never forces an active rank to
    /// waste a step on a dummy join; if the scheduler goes inactive (`in_flight == 0`) before
    /// entering that round with a real batch, `set_scheduler_active(false)` flushes it
    /// immediately.
    ///
    /// # Errors
    ///
    /// A batch of another variant, or as [`Queue::submit`].
    pub(crate) fn join(&self, batch: ScheduleOutput) -> Result<Submission> {
        if !batch.shape.is_expert_join() {
            return Err(Error::Invalid(format!(
                "batch {} of {} is no expert join: a batch that addresses the device \
                 block tables is numbered by its group",
                batch.id.0,
                batch.shape.label()
            )));
        }

        {
            let mut gate = service::lock(&self.join_gate);
            if gate.active {
                if gate
                    .deferred
                    .as_ref()
                    .is_none_or(|prev| prev.id.0 < batch.id.0)
                {
                    gate.deferred = Some(batch);
                }
                let (submission, state) = Submission::pending(completion::SubmissionId(0));
                state.finish(Status::Success((
                    crate::batch::BatchOutput::default(),
                    Vec::new(),
                )));
                return Ok(submission);
            }
        }

        self.enqueue_join(batch)
    }

    fn enqueue_join(&self, batch: ScheduleOutput) -> Result<Submission> {
        self.queue.submit(Job::Execute {
            batch: Arc::new(batch),
            sequence: None,
            tables: 0,
            guard: None,
            prepare: None,
        })
    }

    /// Submits the map of `mappings`, in order, into the rank's device block tables
    /// ([`PageTable::map`]) as one job: mapping `i` is the group's table job numbered
    /// `first + i`, a completion of the buffer pool with the request it responds, entered under
    /// its slot. Every table job submitted after it, and every batch that reads the tables at or
    /// behind a mapping's position, sees what that mapping gives. The submission fails when the
    /// tables refuse a pair.
    ///
    /// # Errors
    ///
    /// Once the queue is closed.
    pub(crate) fn map(&self, first: u64, mappings: Arc<[Mapping]>) -> Result<Submission> {
        self.queue.submit(Job::Map { first, mappings })
    }

    /// Submits the application of `requests` to the rank's device block tables
    /// ([`PageTable::apply_request`]), as the group's table job numbered `position`; the
    /// submission completes with them, each with the group's stamp as this rank states it: the
    /// number of the last job it launched before it applied them, which is at least `after`, the
    /// last batch the group handed before them ([`Job::Stamp`]).
    ///
    /// # Errors
    ///
    /// Once the queue is closed.
    pub(crate) fn stamp(
        &self,
        (position, after): (u64, u64),
        requests: Vec<Request>,
    ) -> Result<Submission> {
        self.queue.submit(Job::Stamp {
            position,
            after,
            requests,
        })
    }

    /// Registers temporary switch-time host regions on the rank's [`PageTable`].
    pub(crate) fn attach_host_regions(
        &self,
        regions: Vec<(u8, u64)>,
        parts: Vec<(u8, Option<u32>)>,
    ) -> Result<Submission> {
        self.queue.submit(Job::AttachHostRegions { regions, parts })
    }

    /// Removes detached temporary switch-time host regions from the rank's [`PageTable`].
    pub(crate) fn detach_host_regions(&self, regions: Vec<u8>) -> Result<Submission> {
        self.queue.submit(Job::DetachHostRegions(regions))
    }

    /// Warms the runners up according to `profile`: hands the hot-set buckets selected by
    /// `profile` (all buckets when full warmup, or the foreground tier while remaining cold
    /// buckets capture lazily on demand) to the capture thread under the serving generation
    /// ([`Job::Capture`]). The submission completes once the requested warmup buckets are
    /// installed, and fails with the first capture that failed.
    ///
    /// # Errors
    ///
    /// Once the queue is closed.
    pub(crate) fn warm_up(
        &self,
        profile: crate::runner::buckets::WarmupProfile,
    ) -> Result<Submission> {
        let capture = self.queue.submit(Job::Capture { profile })?;
        Ok(self.readiness.wait(self.first, None).joined(vec![capture]))
    }

    /// Queries `(device, bytes)` needed for this worker's exclusive page-locked staging slabs once
    /// warmup captures have finalized each runner's [`Runner::host_staging`]. Runs only a pure-CPU
    /// read on the worker thread (zero CUDA driver calls on `hlse.worker.control`).
    ///
    /// # Errors
    ///
    /// When the worker queue is closed or the staging size overflows `usize`.
    pub(crate) fn staging_requirement(&self) -> Result<Option<(platform::DeviceId, usize)>> {
        let Some(device) = self.device else {
            return Ok(None);
        };
        let bytes = self.call("querying page-locked staging size", move |_, runners| {
            let max_exec = runners
                .iter()
                .map(|runner| runner.host_staging())
                .max()
                .unwrap_or(0);
            let settle = runners.iter().fold(0_u64, |acc, runner| {
                acc.saturating_add(runner.graphs().eager_staging(0))
            });
            let bytes = max_exec.max(settle);
            if bytes == 0 {
                return Ok(0);
            }
            usize::try_from(bytes)
                .map_err(|_| Error::Invariant(format!("a worker's staging of {bytes} bytes")))
        })?;
        Ok((bytes > 0).then_some((device, bytes)))
    }

    /// Computes the number of process-lifetime page-locked staging slabs to keep warm per device
    /// for `queue_depth`: covers an epoch cutover overlap where a draining predecessor holds
    /// `queue_depth` in-flight step slabs on the device while the opening successor launches its
    /// first `queue_depth` steps, plus one slab for concurrent sanitizer or lend-settle work.
    pub(crate) fn staging_warm_slots(queue_depth: usize) -> usize {
        queue_depth.max(1).saturating_mul(2).saturating_add(1)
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
    /// the worker thread makes the instances that compute with it (`Runner::instances`) and the
    /// calling thread runs a meta forward of every bucket over each capture instance
    /// (`Graphs::forward_launches`), so the device serves meanwhile. Reconciling the candidate's
    /// profiled launches against each runner's live `Graphs::held()` is deferred to
    /// `Thread::prepare_runner` at the synchronized `Steady -> Preparing` transition. A work
    /// thread's call, never the control thread's.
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
        let made = self.call(
            "making the instances of another model",
            move |background, runners| {
                runners
                    .iter()
                    .map(|runner| {
                        let Some(instances) = runner.instances(background, &asked)? else {
                            return Ok(None);
                        };
                        let graphs = runner.graphs();
                        let room = (graphs.region_bytes(), graphs.values_bytes());
                        Ok(Some((
                            instances,
                            room,
                            keyed(graphs.kernels(), sources.as_ref()),
                        )))
                    })
                    .collect::<Result<Vec<_>>>()
            },
        )?;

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
                let Some((instances, (region, values), kernels)) = made else {
                    return Ok(None);
                };
                profiled(instances, (region, values), (&kernels, moved)).map(Some)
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
        let measures = self.call(
            "measuring the runners' shapes",
            move |background, runners| {
                runners
                    .iter()
                    .map(|runner| {
                        let graphs = runner.graphs();
                        let kernels = keyed(graphs.kernels(), sources.as_ref());
                        Ok(runner
                            .measure(background, &asked, model.as_ref(), &kernels)?
                            .map(|measure| (measure, held(graphs))))
                    })
                    .collect::<Result<Vec<_>>>()
            },
        )?;

        measures.into_iter().map(measured).collect()
    }

    /// Each runner's shape under `options` as [`Worker::measure`] states it, sized once
    /// `kernels`, the generation the shapes launch, holds every module they name loaded on the
    /// device (`Runner::size`): its profile run asks each native call's plan entry for the
    /// workspace and the device state it takes, so the shape's peak, the region it is given and
    /// the call state that region holds are exact. The worker thread builds the forwards; the
    /// profile runs on the calling thread, with the device's context current, as a plan entry
    /// reads its device from the runtime. Nothing is allocated and nothing is launched. A work
    /// thread's call, never the control thread's. `model` is the model the generation loads for
    /// the shapes (`None` for the serving one).
    ///
    /// # Errors
    ///
    /// Options a runner cannot serve in place, a profile run or a plan entry that fails, the
    /// device's context, or the close of the queue.
    pub(crate) fn size(
        &self,
        options: &GraphOptions,
        model: Option<crate::runner::model::Model>,
        kernels: Arc<Generation>,
    ) -> Result<Vec<Option<Measured>>> {
        let asked = options.clone();
        let measures = self.call("sizing the runners' shapes", move |background, runners| {
            runners
                .iter()
                .map(|runner| {
                    Ok(runner
                        .size(background, &asked, model.as_ref(), &kernels)?
                        .map(|measure| (measure, held(runner.graphs()))))
                })
                .collect::<Result<Vec<_>>>()
        })?;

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

        measures.into_iter().map(measured).collect()
    }

    /// A submission that completes once the result of every bucket of `keys` (every bucket the
    /// generation examines, when `keys` is `None`) is installed for generation `number`, and
    /// fails once a capture of the generation failed or the generation was rolled back. A key
    /// of a bucket this worker holds no graph of is ready.
    pub(crate) fn ready(&self, number: u64, keys: Option<Vec<Key>>) -> Submission {
        self.readiness.wait(number, keys)
    }

    /// The buckets generation `number` examines on this worker, in the order the capture thread
    /// takes them, and how many of the first of them no serving graph serves, which switch
    /// before the generation serves whole; `None` before its preparation began here.
    pub(crate) fn order(&self, number: u64) -> Option<(Vec<Key>, usize)> {
        self.readiness.order(number)
    }

    /// The buckets generation `number` examines on this worker, in order, and the leading
    /// foreground hot-set count that gates `Prepared` and initial switch.
    pub(crate) fn foreground(&self, number: u64) -> Option<(Vec<Key>, usize)> {
        self.readiness.foreground(number)
    }

    /// Enables staged cold-capture installation so asynchronously captured cold graphs stay
    /// stashed in `Readiness` for cross-node `Route::install_cold` coordination.
    pub(crate) fn enable_staged_cold_install(&self) {
        self.readiness.enable_staged_cold_install();
    }

    /// Registers or clears the multi-rank `Route` trigger invoked whenever a fresh cold capture is
    /// admitted on this worker.
    pub(crate) fn set_cold_notifier(&self, notify: Option<capture::ColdNotify>) {
        self.readiness.set_cold_notifier(notify);
    }

    /// Returns a submission settling once cold bucket `key` for `generation` is captured,
    /// instantiated, and stashed/ready in `Readiness` (or failing/cancelling if background capture
    /// failed or was cancelled).
    pub(crate) fn wait_cold_ready(&self, generation: u64, key: Key) -> Submission {
        self.readiness.wait_cold_ready(generation, &key)
    }

    /// Submits Phase-1 cross-rank cold-graph staging for `(generation, key)` and returns a
    /// [`completion::ColdAck`] settled once this worker confirms whether the graph was staged (or
    /// already active) or dropped.
    pub(crate) fn stage_cold(&self, generation: u64, key: Key) -> Result<completion::ColdAck> {
        let (ack, state) = completion::ColdAck::pending();
        let _ = self.queue.submit(Job::StageCold {
            generation,
            key,
            ack: completion::ColdAckTicket::new(state),
        })?;
        Ok(ack)
    }

    /// Submits an ordered job executing `action` (`DirectInstall`, `Activate`, or `Discard`) for
    /// cold bucket `(generation, key)` between adjacent batches.
    pub(crate) fn install_cold(
        &self,
        generation: u64,
        key: Key,
        action: completion::ColdInstallAction,
    ) -> Result<Submission> {
        self.queue.submit(Job::InstallCold {
            generation,
            key,
            action,
        })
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

    /// Submits a pure host-state control operation `operation`, named `label`: runs on the worker
    /// thread between two jobs with no `&Background` capability and zero GPU synchronization.
    ///
    /// # Errors
    ///
    /// Once the queue is closed.
    pub(crate) fn host(
        &self,
        label: impl Into<String>,
        operation: HostOperation,
    ) -> Result<Submission> {
        self.queue.submit(Job::Control {
            label: label.into(),
            operation: ControlOperation::Host(operation),
        })
    }

    /// Submits a non-blocking fenced control operation `operation`, named `label`: flushes pending
    /// device page-table writes, records a non-blocking [`platform::fence_streams`] across this epoch's
    /// `StreamScope` on the worker's device, and hands the combined `Event<Pending>` to
    /// `operation` with no `&Background` capability so the worker immediately resumes online
    /// batches while the caller awaits GPU completion off-worker.
    ///
    /// # Errors
    ///
    /// Once the queue is closed.
    pub(crate) fn fence(
        &self,
        label: impl Into<String>,
        operation: FenceOperation,
    ) -> Result<Submission> {
        self.queue.submit(Job::Control {
            label: label.into(),
            operation: ControlOperation::Fence(operation),
        })
    }

    /// Submits an exclusive quiesced control operation `operation`, named `label` in a stall
    /// report and a failure: the worker calls it between the jobs submitted before and after it,
    /// once the device has passed everything the runners issued, passing the observed
    /// `Option<&platform::Quiet>` so the callback never calls `platform::quiesce` again.
    ///
    /// Reserve this strictly for in-place VA mutations (such as weight rebind or graph-pool
    /// suspend/restore) where no online batch may launch until the mutation completes; use
    /// [`Worker::fence`] for two-phase off-worker drains and [`Worker::host`] / [`Worker::call`]
    /// for host-only operations.
    ///
    /// # Errors
    ///
    /// Once the queue is closed.
    pub(crate) fn control(
        &self,
        label: impl Into<String>,
        operation: QuiescedOperation,
    ) -> Result<Submission> {
        self.queue.submit(Job::Control {
            label: label.into(),
            operation: ControlOperation::Quiesce(operation),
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
        self.call("reading the shapes the runners serve", move |_, runners| {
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
        operation: impl FnOnce(&Background, &mut [Box<dyn Runner>]) -> Result<T> + Send + 'static,
    ) -> Result<T> {
        let (value, produced) = crossbeam_channel::bounded(1);
        let submission = self.queue.submit(Job::Control {
            label: label.into(),
            operation: ControlOperation::Call(Box::new(move |background, runners| {
                // A caller that stopped waiting has nothing to be told.
                let _ = value.send(operation(background, runners)?);
                Ok(())
            })),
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
    /// runner's forwards: batches, captures and preparations; and the kernels its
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

/// The queues of a set of workers, all closed when this is dropped unless it was released: what a
/// start holds beside the workers it spawned until the engine takes them.
///
/// A worker's drop closes its own queue and joins its thread, and the thread's end releases the
/// transports of its runners' members of an expert union, a release that meets the union's other
/// members (`thread::retire`). A union's workers dropped one at a time would wait in the first
/// worker's join for members whose queues are still open, so a start that fails after its
/// workers spawned would never return its error. Closing every queue first lets every worker's
/// thread end on its own, whatever order the workers are then dropped in, as the engine's
/// orderly close does (`Engine::close`).
pub(crate) struct Closing(Vec<Arc<Worker>>);

impl Closing {
    /// Closes the queues of `workers` when it is dropped.
    pub(crate) fn new(workers: &[Arc<Worker>]) -> Self {
        Self(workers.to_vec())
    }

    /// Lets go of the workers without closing their queues: their holder ends them in order.
    pub(crate) fn release(mut self) {
        self.0.clear();
    }
}

impl Drop for Closing {
    fn drop(&mut self) {
        for worker in &self.0 {
            worker.close_queue();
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
/// the serving generation, whose build keys the modules the launches reach. Records every captured
/// bucket's candidate [`Launches`] so `Thread::prepare_runner` reconciles against the live serving
/// graphs at `Steady -> Preparing` rather than a stale profiling-time snapshot. The model fits
/// when every forward's allocations lie in the runner's region and the host values of each
/// captured bucket's replay fit `values`, the bytes of a slot of the runner's input buffer
/// (`region` being its region's, for the record).
///
/// # Errors
///
/// A forward the model refuses.
fn profiled(
    instances: capture::Pair,
    (region, values): (u64, u64),
    (kernels, moved): (&Arc<Generation>, bool),
) -> Result<Profiled> {
    let (capture, planning) = &instances;
    let graphs = capture.graphs();
    let captured = capture.buckets();
    let eager = capture.eager_buckets();

    let mut launches = BTreeMap::new();
    let mut fits = true;
    for (bucket, replays) in captured
        .iter()
        .map(|bucket| (bucket, true))
        .chain(eager.iter().map(|bucket| (bucket, false)))
    {
        let (bucket_launches, peak) = graphs.forward_launches(&**capture, bucket, kernels)?;
        fits &= graphs.holds(peak)?;
        if !replays {
            continue;
        }

        fits &= crate::runner::graphs::input_bound(&bucket_launches.copies) <= values;
        // A captured bucket is planned in the runner's standing planning region, which was
        // sized for the serving buckets: a model whose bucket outgrows it computes in a shape of
        // its own, whose measure states the larger planning region (`Worker::measure`).
        fits &= planning.graphs().plans(peak);
        launches.insert(bucket.clone(), bucket_launches);
    }

    tracing::debug!(
        region,
        values,
        buckets = captured.len(),
        profiled = launches.len(),
        moved,
        fits,
        "a runner's buckets were profiled with another model"
    );
    // Every bucket's launch tables are the model's now that each was profiled with it
    // (`Graphs::forward_launches`).
    let keys = graphs.keys();
    Ok(Profiled {
        instances,
        launches,
        moved,
        keys,
        fits,
    })
}

/// Checks whether two launch profiles (`kept` and `next`) are identical in fingerprints (`prints`),
/// host-to-device input copies (`copies`), and launch structure, differing solely in one or more
/// consistently replaced module compile keys (with no key simultaneously replaced in one call and
/// left unchanged in another). Returns the `old_key -> new_key` map when eligible for
/// `Graph::with_functions` retargeting.
fn extract_retarget_map(kept: &Launches, next: &Launches) -> Option<ReplacedKeys> {
    if kept.prints != next.prints
        || kept.copies != next.copies
        || kept.table.len() != next.table.len()
    {
        return None;
    }
    let mut replaced: BTreeMap<builder::Key, builder::Key> = BTreeMap::new();
    let mut unchanged: BTreeSet<builder::Key> = BTreeSet::new();
    for (left, right) in kept.table.iter().zip(&next.table) {
        if left.operator != right.operator
            || left.key.kernel_path != right.key.kernel_path
            || left.key.kernel_id != right.key.kernel_id
            || left.key.module_keys.len() != right.key.module_keys.len()
        {
            return None;
        }
        for (ka, kb) in left.key.module_keys.iter().zip(&right.key.module_keys) {
            if ka == kb {
                unchanged.insert(ka.clone());
            } else if let Some(prev) = replaced.insert(ka.clone(), kb.clone())
                && &prev != kb
            {
                return None;
            }
        }
    }
    if replaced.is_empty() || replaced.keys().any(|k| unchanged.contains(k)) {
        return None;
    }
    Some(replaced)
}

#[cfg(test)]
mod tests;
