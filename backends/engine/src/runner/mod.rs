//! The runners: what serves one stage a rank holds, with what they share: [`graphs`],
//! [`buckets`] and the views a step lends the sampler ([`Sampling`](model::Sampling)).
//!
//! A runner calls its model's functions by name, with its input tensors and its [`Graphs`], which
//! hold the execution context its forwards compute under. It is called only on its device's worker
//! thread, one job at a time.
//!
//! There is one implementation per capability. Everything the implementations share (the
//! profile run, capture, replay, the input buffer and generations) is [`Graphs`]'s, which
//! reaches a runner through [`Forward`] alone: [`Forward::buckets`] states what warm-up captures
//! and [`Forward::forward`] is the one function that is run on the meta device, planned,
//! captured, and run again before each replay. A runner's worker captures on a thread of its own,
//! over a second instance of the runner's forward ([`Runner::capturer`]).
//!
//! ## What the worker hands a runner
//!
//! The worker thread owns the rank's device block tables ([`PageTable`]): the buffer pool's
//! completions the scheduler maps and the requests it has the worker stamp change them, as jobs
//! of the worker's queue, so the tables a batch sees are those of every job before it. The
//! runners read them and keep none of their own. For every batch, the worker calls in this
//! order:
//!
//! 1. [`Runner::write_tables`] on every runner of the rank, with the rank's [`PageTable`] holding
//!    the positions whose entries changed since the tables were last written
//!    ([`PageTable::pending`]), each pending position until every runner wrote it
//!    ([`PageTable::mark_written`]): a write that failed is stated again to the next batch. A
//!    runner that keeps a device block table writes them into it before its next forward reads it,
//!    and resets the per-unit state of the units an entry marks `reset`.
//! 2. [`Runner::copy`] on the runners whose memory holds the copies that start with the batch
//!    ([`PageTable::start_copy`]), when there are any, each runner once with its copies in the
//!    order they were queued. Copies start only with a batch the engine numbered and that every
//!    rank of the group runs; never with an expert join, or a batch one rank runs alone.
//! 3. [`Runner::execute`] with the batch and the tables.
//!
//! Each of these returns the device work it issued as [`platform::Event<platform::Pending>`] work:
//! the leases it holds and a point behind it on each stream it was issued on, and
//! [`Runner::execute`] the observed end of the batch's own work
//! ([`platform::Event<platform::Completed, _>`]). The worker joins them, with the
//! copies of the page moves the batch carries, and observes them once: that observation is the
//! batch's end ([`crate::worker`]), and nothing ends a batch but it.
//!
//! ## Which runner runs a copy
//!
//! A runner states the memory it holds by region, the number the buffer pool's response to `Open`
//! gave it ([`Runner::maps`]): the regions of the memory its owners lent it, such as the KV
//! cache's units and host pages. A copy is run by a runner that maps
//! the regions of both runs of each of its pairs, whichever phase the batch it starts with is:
//! the batch's runner when it does, so the copy shares the batch's stream, and otherwise the
//! first runner of the rank that does, in the worker's order. A copy without runs lies
//! in other ranks' memory and asks nothing of this rank. A copy with runs that no runner maps is
//! a defect of the rank's wiring: no runner is passed it, and the worker reports it failed
//! (`Finish { ok: false }`) and logs the regions no runner maps.
//!
//! A move of a page the buffer pool asked for is run by the one runner that maps both its places
//! while no other runner maps either. A region's pages are read and written only by batches of a
//! runner that maps it, on that runner's stream, so the move's copy runs behind every batch
//! launched before that wrote the page and ahead of every later batch that reads its new place,
//! and its source is freed only after the batch that carried it ended, behind every batch that
//! read the old place: the order is the stream's, with no wait between streams. A move whose
//! places two runners map is reported not carried out, and the page stays where it is.
//!
//! A batch whose work is the host's, a host phase of a media request, runs off the worker
//! thread: the worker first calls [`Runner::start`], and when the runner started host work it
//! calls [`Runner::execute`] with the same batch once that work ended, other jobs of the queue
//! running in between. The batch keeps its number open meanwhile, so nothing it reads or writes
//! is given up before it ends.
//!
//! What a runner must keep, for the buffer pool's guarantees to hold (the obligations of the
//! control plane in the buffer pool's design):
//!
//! - Every address a forward reads or writes in a request's memory comes from the tables: a
//!   token's cache position, a recurrent-state checkpoint's position or a media product's
//!   position, each turned into pages by [`PageTable::pages`] under the
//!   row's slot. A position without an entry is refused before anything is launched.
//! - A batch writes only entries [`PageTable::writable`] states writable; a row that would write
//!   a read-only entry, or a position without an entry, is refused before anything is launched.
//! - [`Runner::copy`] issues each copy from its first run to its second on the rank's copy stream,
//!   and writes nothing but the second run. It returns the pending work of every copy it issued,
//!   also when it failed after issuing part of them, so the end of the batch the copies start
//!   with covers them.
//! - [`Runner::execute`] returns the observed end of the batch's work on the runner's streams:
//!   the worker counts the batch as ended, and lets the buffer pool reuse what it addressed, only
//!   once it observed that end joined with the batch's other pending work.

//!
//! ## The runners
//!
//! A runner holds its model through the loaded package (`crate::package::PackageModel`) and
//! dispatches on nothing else. A rank holds one:
//!
//! | Runner | Model | Phases |
//! | --- | --- | --- |
//! | [`ModelRunner`] | a model that declares an appended context of attention planes | every token step: prompt chunks, steps continued from the device, a token request's image encodings |
//! | [`MediaRunner`](media::MediaRunner) | a model that declares none (a diffusion pipeline) | every call of a media request, eagerly, over the request's latents in the arena and its buffers in the media region |

pub mod buckets;
pub mod graphs;
pub(crate) mod media;
pub mod model;
pub(crate) mod policy;
pub mod step;

use platform::{Completed, Event, Lease, Pending, Recording, Stream};
use tensor::Tensor;

pub use step::ModelRunner;

use self::buckets::Bucket;
use self::graphs::Graphs;
use crate::batch::{BatchOutput, CallOutput, CallStatus, ErrorCode, ScheduleOutput};
use crate::error::Result;
use crate::error::Waker;
use crate::storage::pool::{BlockCopy, PageTable};

pub use crate::error::RunnerId;

pub use self::graphs::Forward;

/// A runner's two forward instances on its worker's capture thread: the capture instance over
/// graphs beside the runner's and the planning instance over a planning walk's graphs
/// ([`Runner::capturer`], [`Runner::instances`]).
pub type Pair = (Box<dyn Forward>, Box<dyn Forward>);

/// The options a kernel generation captures a causal runner's graphs for: the deployment's
/// buckets (`cuda_graph_config`, with the bounds of the deployment's batches, and the stride the
/// runner package lays a step continued from the device out at) and the candidates a scored row
/// reports (`max_logprobs`). A runner's shape follows from them ([`Runner::reshape`]).
#[derive(Clone, Debug, PartialEq)]
pub struct GraphOptions {
    /// The buckets of a rank outside an expert union (`Buckets::from_planned`).
    pub buckets: buckets::Buckets,
    /// The most likely tokens a scored row reports beside its own.
    pub candidates: u32,
    /// The tokens the deployment's model proposes after a row's next one
    /// (`speculative_config.num_draft_tokens`), for which the process loads the model's proposer
    /// (`crate::process::binding`); the runner reads its buckets' strides alone.
    pub drafts: u32,
    /// The rule by which the deployment's model accepts its drafts
    /// (`speculative_config.rejection_sample_method`, `draft_sample_method` and
    /// `synthetic_acceptance_length`), which
    /// the model reads when the process opens it; the runner reads none of it.
    pub rejection_sampling: (
        hlse::progress::Rule,
        proto::config::DraftSampleMethod,
        Option<f32>,
    ),
    /// The directory of the drafter released as a checkpoint of its own
    /// (`speculative_config.model_dir`), which the process opens the model's checkpoint with as
    /// its `drafter` component; the runner reads none of it.
    pub drafter: Option<std::path::PathBuf>,
    /// The deployment's root package whose module's model the runner computes with; `None`
    /// for the engine's own family.
    pub package: Option<proto::config::Package>,
    /// The built-in packages whose module the runner's registries layer `package`'s over.
    pub builtins: proto::config::Package,
}

/// A runner's shape under a generation's options, measured before anything of it is made
/// ([`Runner::measure`]).
pub struct Measure {
    /// The shape's forward over graphs that hold no device, whose profile run states the
    /// shape's kernels, its region's peak and its input values ([`Graphs::profile_run`]).
    pub instance: Box<dyn Forward>,
    /// The device bytes the shape allocates beside its region and its graphs: what it does not
    /// share of the serving shape's storage.
    pub storage: u64,
}

/// A runner's member of an expert union as it leaves its runner ([`Runner::leave_union`]): what
/// the runner's worker releases once the runner is gone.
pub struct UnionMember(step::plan::Member);

impl UnionMember {
    /// The member `member` leaving its runner.
    pub(crate) const fn new(member: step::plan::Member) -> Self {
        Self(member)
    }

    /// Releases the member's transport, collectively over the union (`Member::release`).
    ///
    /// # Errors
    ///
    /// As `Member::release`.
    pub(crate) fn release(self) -> Result<()> {
        self.0.release()
    }
}

/// One stage a rank holds, as the worker and [`Graphs`] drive it.
pub trait Runner: Forward {
    /// The opaque function names this runner serves, as the scheduler names them in a batch.
    fn functions(&self) -> &[String];

    /// Whether a batch may be formed against `shape`, one of the shapes the runner states: a
    /// shape the deployment's runner serves, which its `warm_up` returned
    /// (`hlse::runner::Runner::warm_up`). Every shape, by default, for a runner whose shapes
    /// are the base's alone.
    fn serves(&self, shape: &crate::batch::Shape) -> bool {
        let _ = shape;
        true
    }

    /// Returns any `(bucket, target_generation)` pairs required to replay `batch` that are not
    /// yet installed in this runner's graphs (for example, cold buckets still queued for
    /// background warm-up or a reshaped generation's uncaptured cold buckets). Empty once all
    /// buckets are installed or for runners that handle lazy capture internally.
    fn missing_buckets(&self, _batch: &ScheduleOutput) -> Vec<(Bucket, u64)> {
        Vec::new()
    }

    /// The collective groups this runner communicates over, whose communicators its worker
    /// destroys once the runner, its capture instances and the graphs they captured are gone
    /// ([`Worker`](crate::worker::Worker)): its graphs' groups ([`Graphs::groups`]) by default.
    fn groups(&self) -> Vec<std::sync::Arc<ops::Group>> {
        self.graphs().groups()
    }

    /// The runner's member of an expert union, which the runner leaves: its worker takes it when
    /// its queue closes, and releases the member's transport once the runner, its capture
    /// instances and the graphs they captured are gone (`Member::release`). The runner issues
    /// nothing afterwards. `None` for a runner of no union, by default.
    fn leave_union(&mut self) -> Option<UnionMember> {
        None
    }

    /// A second instance of the runner's forward over `graphs`, for the worker's capture
    /// thread: it shares the model's weights and every tensor the runner's forward reads at a
    /// fixed address beside its input tensors (slot state, cache planes, kept outputs), and takes
    /// its input tensors and allocator region from `graphs`. The worker makes two when it starts:
    /// one over graphs beside the runner's ([`Graphs::beside`]), whose captures address what the
    /// runner's graphs address and replay on the runner's stream, and one over a planning walk's
    /// graphs ([`Graphs::planning`]), whose forwards are walked over idle inputs, their plan
    /// entries' runs writing memory of their own.
    ///
    /// Over idle inputs ([`Forward::idle_inputs`]) the instance's forward writes, outside its
    /// graphs' region, only what idle inputs address: padding rows and pages no request holds.
    /// What the runner's forward writes at a fixed address that a later forward of a served step
    /// reads (a speculating runner's kept outputs) is the instance's own unless `graphs` lie
    /// beside the runner's.
    ///
    /// # Errors
    ///
    /// What allocating the instance's own tensors fails with.
    fn capturer(&self, graphs: Graphs) -> Result<Box<dyn Forward>>;

    /// Builds the capture-thread `(capture, planning)` pair over `capture` and `planning` graphs.
    ///
    /// Implementations backed by a Wasm `PackageModel` / `Kernels` store override this to clone
    /// one isolated Wasm instance shared solely by the strictly serial `(capture, planning)` pair
    /// on the capture thread while remaining completely disjoint from the serving worker thread.
    fn capture_pair(&self, capture: Graphs, planning: Graphs) -> Result<Pair> {
        Ok((self.capturer(capture)?, self.capturer(planning)?))
    }

    /// Captures what the runner captures itself, on the worker's thread at its warm-up, before
    /// the capture thread is handed the buckets the runner states ([`Forward::buckets`]): every
    /// rank of a group calls it at the same point of its start, so an eager forward it runs
    /// meets its group's collectives. The default captures nothing.
    ///
    /// # Errors
    ///
    /// What fails the warm-up; a runner that computes a bucket it could not capture eagerly
    /// returns none.
    fn warm(&mut self) -> Result<()> {
        Ok(())
    }

    /// The forward of the runner's shape under `options` over graphs that hold no device, and
    /// the device bytes the shape allocates beside its region: what a kernel generation of those
    /// options measures by a profile run of the forward ([`Graphs::profile_run`]) before anything
    /// of it is made (`Runner::reshape`). `None` for a runner whose computation no option of a
    /// generation shapes: it takes a generation's kernels in its graphs as they are.
    ///
    /// `model` is the model a generation of other options or another deployment module loads for
    /// the shape, loaded over meta weights (`None` for the serving one), and `kernels` the
    /// generation the profile run keys its modules under: the serving one with the generation's
    /// kernel sources.
    ///
    /// # Errors
    ///
    /// Options the runner cannot serve in place. The default measures nothing.
    fn measure(
        &self,
        options: &GraphOptions,
        model: Option<&model::Model>,
        kernels: &std::sync::Arc<ops::Generation>,
    ) -> Result<Option<Measure>> {
        let _ = (options, model, kernels);
        Ok(None)
    }

    /// Prepares the runner's shape under `options` for kernel generation `number`, whose
    /// kernels are `kernels`, beside the serving shape: its graphs over the given region (the
    /// runner's own for `None`) with input slots of the given value bytes, planning in a
    /// planning region of the given bytes ([`Graphs::over`]), and what else of it differs,
    /// allocated. Every bucket of the shape is
    /// then captured for its graphs ([`Runner::reshaped`], [`Runner::reshaped_capturer`]).
    /// Returns whether the runner prepared a shape: `false` for one whose computation no option
    /// shapes, which takes the generation in its graphs ([`Graphs::prepare`]). The options come
    /// with the model the generation loaded for the shape, as [`Runner::measure`] takes it.
    ///
    /// # Errors
    ///
    /// Options the runner cannot serve in place, another shape held, or an allocation refused.
    /// The default prepares nothing.
    fn reshape(
        &mut self,
        number: u64,
        options: (&GraphOptions, Option<&model::Model>),
        kernels: std::sync::Arc<ops::Generation>,
        region: (Option<platform::Lease>, u64, u64),
    ) -> Result<bool> {
        let _ = (number, options, kernels, region);
        Ok(false)
    }

    /// The number of the generation whose shape [`Runner::reshape`] prepared, and the shape's
    /// graphs, which its captures are installed in; `None` while none is prepared.
    fn reshaped(&self) -> Option<(u64, &Graphs)> {
        None
    }

    /// The function names the prepared shape serves, which batches name from its switch on;
    /// none while no shape is prepared.
    fn reshaped_functions(&self) -> &[String] {
        &[]
    }

    /// A forward instance of the prepared shape over `graphs`, as [`Runner::capturer`] makes the
    /// serving shape's: over graphs beside the shape's ([`Graphs::beside`]) or a planning walk's.
    ///
    /// # Errors
    ///
    /// No shape prepared, or what allocating the instance's own tensors fails with.
    fn reshaped_capturer(&self, graphs: Graphs) -> Result<Box<dyn Forward>> {
        let _ = graphs;
        Err(crate::error::Error::State("the runner prepares no shape"))
    }

    /// Builds the capture-thread `(capture, planning)` pair for the prepared shape together with
    /// the shape's captured bucket list, using one isolated Wasm instance shared solely within
    /// the serial capture/planning pair and disjoint from the serving worker thread.
    fn reshaped_capture_pair(&self) -> Result<(Pair, Vec<buckets::Bucket>)> {
        let (_, graphs) = self
            .reshaped()
            .ok_or(crate::error::Error::State("the runner prepares no shape"))?;
        let capture = self.reshaped_capturer(graphs.beside()?)?;
        let all_buckets = capture.buckets();
        let planning = self.reshaped_capturer(graphs.planning(&all_buckets)?)?;
        Ok(((capture, planning), all_buckets))
    }

    /// Two forward instances of the serving shape computing with `model`, the model a kernel
    /// generation of other modules loaded over the serving weights, as [`Runner::capturer`] makes
    /// the serving model's: one over graphs beside the runner's, whose meta forwards state what
    /// each bucket launches over the runner's region (`Graphs::forward_launches`) and whose captures the
    /// runner's graphs replay, and one over a planning walk's graphs. `None` for a runner whose
    /// computation no model of a text rank concerns: it takes the generation's kernels in its
    /// graphs as they are.
    ///
    /// # Errors
    ///
    /// What allocating the instances' own tensors, or instantiating the model's runner policy,
    /// fails with.
    fn instances(&self, model: &model::Model) -> Result<Option<Pair>> {
        let _ = model;
        Ok(None)
    }

    /// Begins computing generation `number` with `model` beside the serving model, in the
    /// serving shape's graphs: a step of a bucket that computes at the generation writes its host
    /// values with it (`Graphs::computes_at`), and its switch makes it the model that serves
    /// ([`Runner::switch_model`]). Returns whether the runner computes with it: `false` for one
    /// [`Runner::instances`] gives none.
    ///
    /// # Errors
    ///
    /// Another model held, or what making the model's forward fails with.
    fn prepare_model(&mut self, number: u64, model: &model::Model) -> Result<bool> {
        let _ = (number, model);
        Ok(false)
    }

    /// Serves the model generation `number` prepared from the runner's next step on, with its
    /// runner policy, and keeps the model that served for the steps that still compute at the
    /// kept generation until the generation commits or rolls back. Returns whether the runner
    /// prepared one.
    ///
    /// # Errors
    ///
    /// A model prepared for another generation.
    fn switch_model(&mut self, number: u64) -> Result<bool> {
        let _ = number;
        Ok(false)
    }

    /// Releases the model the switch to generation `number` kept, once no step computes at the
    /// kept generation. Returns whether the runner kept one.
    fn commit_model(&mut self, number: u64) -> bool {
        let _ = number;
        false
    }

    /// Releases the model the switch to generation `number` kept and returns it as an opaque
    /// `Send` teardown handle so the serving worker thread can drop its Wasmtime store and
    /// auxiliary streams off the batch hot path.
    fn take_committed_model(
        &mut self,
        number: u64,
    ) -> (bool, Option<Box<dyn std::any::Any + Send>>) {
        (self.commit_model(number), None)
    }

    /// Gives back the model of generation `number`: one prepared and never switched to is
    /// released, and after a switch to it the kept model serves again from the next step on.
    fn rollback_model(&mut self, number: u64) {
        let _ = number;
    }

    /// Switches to the shape generation `number` prepared, whole: the serving graphs end their
    /// pairing with the generation, which switched nothing of theirs ([`Graphs::rollback`]), the
    /// runner serves the shape from its next step on, its graphs counting what the serving graphs
    /// counted ([`Graphs::take_over`]), and it keeps the shape that served until the generation
    /// commits or rolls back. Returns whether it switched: `false` for a runner that prepared no
    /// shape.
    ///
    /// A switch that fails before the shape serves leaves the runner as it was: the shape stays
    /// prepared and the serving graphs paired with the generation, so a rollback of the
    /// generation ([`Runner::rollback_shape`], then [`Graphs::rollback`]) gives it back.
    ///
    /// # Errors
    ///
    /// A shape prepared for another generation, what the serving shape's work before the switch
    /// fails with, or a device that cannot be waited for.
    fn switch_shape(&mut self, number: u64) -> Result<bool> {
        let _ = number;
        Ok(false)
    }

    /// Releases the shape the switch to generation `number` kept, once the device passed its
    /// last replay. Returns whether the runner kept one.
    ///
    /// # Errors
    ///
    /// A device that cannot be waited for.
    fn commit_shape(&mut self, number: u64) -> Result<bool> {
        let _ = number;
        Ok(false)
    }

    /// Commits generation `number`'s reshaped state, returning `(reshaped, dropped_off_worker)` so
    /// the caller can drop the replaced shape's host/CUDA handles off the serving worker thread.
    ///
    /// # Errors
    ///
    /// A device that cannot be waited for.
    fn take_committed_shape(
        &mut self,
        number: u64,
    ) -> Result<(bool, Option<Box<dyn std::any::Any + Send>>)> {
        self.commit_shape(number).map(|reshaped| (reshaped, None))
    }

    /// Gives back the shape of generation `number`: one prepared and never switched to is
    /// released, and after a switch to it the kept shape serves again from the next step on and
    /// the generation's is released. Returns whether the kept shape serves again.
    ///
    /// # Errors
    ///
    /// A device that cannot be waited for.
    fn rollback_shape(&mut self, number: u64) -> Result<bool> {
        let _ = number;
        Ok(false)
    }

    /// Arms KV-cache hardware write-protection when kernel generation `number` enters trial
    /// (`"always"` blocks trial publication; `"trial"` evacuates active tail/live state to spare
    /// and freezes main arena read-only; `"off"` is a no-op).
    fn begin_trial_protection(&mut self, number: u64) -> Result<()> {
        let _ = number;
        Ok(())
    }

    /// Commits KV-cache hardware write-protection once kernel generation `number` commits.
    fn commit_trial_protection(&mut self, number: u64) -> Result<()> {
        let _ = number;
        Ok(())
    }

    /// Rolls back KV-cache hardware write-protection once kernel generation `number` rolls back.
    fn rollback_trial_protection(&mut self, number: u64) -> Result<()> {
        let _ = number;
        Ok(())
    }

    /// Chooses the smallest bucket that holds `batch`, fills the input tensors from the batch's
    /// columns, with every address of a request's memory taken from `tables`, and writes the
    /// host values the bucket's forward computes into the input buffer
    /// ([`Graphs::prepare_inputs`]).
    ///
    /// # Errors
    ///
    /// A batch no bucket holds, columns the runner refuses, or a position the tables hold no
    /// entry for, or a writable one for, where the batch writes.
    fn prepare_inputs(&mut self, batch: &ScheduleOutput, tables: &PageTable) -> Result<Bucket>;

    /// Completes all fallible pre-collective preparation for `batch` over `tables` (input, bucket,
    /// page-table, quota, and buffer checks/staging) without launching any cross-rank collective.
    ///
    /// Invoked on every rank of a cross-host coordinated batch before the group's prepare/release
    /// barrier so any preparation failure aborts the entire group before any host enters NCCL.
    /// Runners that stage state here consume it in the subsequent [`Runner::start`] /
    /// [`Runner::execute`] call and discard it if [`Runner::abort_prepared`] is called.
    fn prepare_batch(&mut self, batch: &ScheduleOutput, tables: &PageTable) -> Result<()> {
        let _ = (batch, tables);
        Ok(())
    }

    /// Discards any pre-staged batch state created by [`Runner::prepare_batch`] when the group
    /// aborts `batch` at the cross-host prepare barrier before entering collective execution.
    fn abort_prepared(&mut self, batch: crate::batch::BatchId) {
        let _ = batch;
    }

    /// One step: prepare the inputs from `batch` and `tables`, run the bucket's graph, read the
    /// outputs. Returns the outputs with the observed end of the step's work on every stream of
    /// the runner it was issued on: the outputs are read on the host only once the device
    /// completed the step.
    ///
    /// For a batch whose work [`Runner::start`] started, it is called once that work ended: it
    /// writes what host work produced into the memory `start` found the batch's blocks at, or
    /// reads the outputs of the step `start` launched, and reads nothing of `tables`, whose
    /// entries may have been taken away meanwhile.
    ///
    /// # Errors
    ///
    /// As [`Runner::prepare_inputs`], or the device's failure.
    fn execute(
        &mut self,
        batch: &ScheduleOutput,
        tables: &PageTable,
    ) -> Result<Event<Completed, BatchOutput>>;

    /// Starts the work of `batch`, a batch with rows, that runs on beyond this call, and returns
    /// whether it started any: host work on a thread that is not the worker's, whose reads of
    /// the rank's memory are found through `tables` and copied to the host before this returns,
    /// or a step issued on the device that this call does not wait for, which a thread of the
    /// runner's lands and reads the outputs of; that thread holds the batch. `resume` is called once,
    /// from the thread that saw the work end, and the worker then calls [`Runner::execute`]
    /// with the same batch; it performs other jobs in between, the next batch's start
    /// included, so a device runner issues the next step behind this one on its stream.
    ///
    /// `copies` is the pending work of the copies that started with the batch: a runner that
    /// starts work takes it, observes it on the thread that lands the batch, and joins its end
    /// into the end [`Runner::execute`] returns; one that starts none leaves it to the worker.
    ///
    /// # Errors
    ///
    /// What refuses the batch; no work of it is left running then. The default starts none: the
    /// runner's [`Runner::execute`] does all of a batch's work.
    fn start(
        &mut self,
        batch: &std::sync::Arc<ScheduleOutput>,
        tables: &PageTable,
        copies: &mut Option<Event<Pending>>,
        resume: Waker,
    ) -> Result<bool> {
        let _ = (batch, tables, copies, resume);
        Ok(false)
    }

    /// The runner's weights changed at their addresses: recompute what the runner or its model
    /// derived from them. It runs on the worker thread with nothing in flight.
    ///
    /// # Errors
    ///
    /// What recomputing a derived constant fails with.
    fn weights_changed(&mut self) -> Result<()> {
        Ok(())
    }

    /// Synchronizes all pending entries of `tables` ([`PageTable::pending`], in slot, class and
    /// position order) into this runner's device page tables: each entry states the pages a
    /// position holds now (or empty when cleared) and whether newly placed pages must be reset
    /// before a forward reads them. Called on every runner of the rank before the forward of every
    /// batch, with the same pending entries until every runner succeeds
    /// ([`PageTable::mark_written`]): after a failed write the same entries, and those made since,
    /// are passed again, so writing an entry twice must leave what writing it once does. Returns
    /// the pending work of the writes and resets it issued, which the end of the batch they
    /// precede covers.
    ///
    /// # Errors
    ///
    /// What writing the device's table fails with; the batch then fails, and its failure observes
    /// the device before anything is given up. The default keeps no device table, accepts every
    /// entry and issues nothing.
    fn write_tables(&mut self, tables: &PageTable) -> Result<Event<Pending>> {
        let _ = tables;
        Ok(Event::empty())
    }

    /// Copies each page of `moves` to its new place, `(from, to)`, both in memory the runner holds
    /// ([`Runner::maps`]), on the runner's stream: behind every batch launched before and ahead of
    /// the batch the worker runs next, which reads the tables repointed to the new places.
    /// Returns pending work holding the copies' leases and the point recorded behind them, the
    /// moves' end: the worker reports the moves, and ends the batch that carried them, only once
    /// it observed that pending work. `None` when no copy was issued on a device.
    ///
    /// # Errors
    ///
    /// When a copy cannot be issued; the worker then reports every move not carried out. The
    /// default refuses every move: a runner that maps no arena is passed none.
    fn move_pages(
        &mut self,
        moves: &[(storage::runtime::Page, storage::runtime::Page)],
    ) -> Result<Option<Event<Pending>>> {
        match moves.first() {
            Some(_) => Err(crate::error::Error::Unsupported(
                "this runner holds no arena to move pages in".into(),
            )),
            None => Ok(None),
        }
    }

    /// Whether the runner's memory holds `region`, by the number the buffer pool's response to
    /// `Open` gave it (module documentation). It is asked when copies start, once the rank's
    /// memory owners were told the numbers; a runner reaches some owners only through what
    /// issues its work, so it is asked mutably.
    ///
    /// The default maps none: a runner that holds no request memory is passed no copy.
    fn maps(&mut self, region: u8) -> bool {
        let _ = region;
        false
    }

    /// Issues `copies`, whose runs all lie in regions the runner maps ([`Runner::maps`]), on the
    /// rank's copy stream, each from its first run to its second, ahead of the batch the
    /// worker runs next, whose end covers them. Returns the pending work of every copy issued,
    /// whose value states whether all of `copies` were: when one could not be issued, the worker
    /// reports every one of `copies` failed (`Finish { ok: false }`) and still runs the batch,
    /// whose end covers whatever was issued.
    ///
    /// The default refuses every copy: a runner that maps no region is passed none.
    fn copy(&mut self, copies: &[BlockCopy]) -> Event<Pending, Result<()>> {
        let issued = match copies.first() {
            Some(copy) => Err(crate::error::Error::Unsupported(format!(
                "this runner holds no request memory to run the copies of request {}",
                copy.request.0
            ))),
            None => Ok(()),
        };
        Event::pending(issued, Vec::new(), Vec::new())
    }

    /// Makes the live blocks of `slot` (or every active slot when `slot` is `None`) hold the
    /// state each request continues from, before they leave the runner (a lend of one or more
    /// requests to another engine): a runner that keeps a request's recurrent state in other
    /// pages of its own returns it to the live blocks behind every step launched before, and
    /// returns the pending work of that return, which the worker observes before a copy of the
    /// live blocks reads them. The default keeps the state in the live blocks always, and issues
    /// nothing.
    ///
    /// # Errors
    ///
    /// A slot outside the runner's; the driver's refusal.
    fn settle_slot(&mut self, slot: Option<u32>) -> Result<Event<Pending>> {
        let _ = slot;
        Ok(Event::empty())
    }
}

/// The forward instance of a runner whose work is the host's (`Runner::capturer`): it states no
/// bucket, so its capture thread is passed none.
pub struct HostForward {
    graphs: Graphs,
    /// The packages of the runner's model ([`Forward::packages`]).
    packages: std::sync::Arc<dyn ops::Packages>,
}

impl HostForward {
    /// The instance over `graphs`, of the runner whose model's packages are `packages`.
    pub fn new(graphs: Graphs, packages: std::sync::Arc<dyn ops::Packages>) -> Self {
        Self { graphs, packages }
    }
}

impl Forward for HostForward {
    fn buckets(&self) -> Vec<Bucket> {
        Vec::new()
    }

    fn forward(&self, bucket: &Bucket) -> Result<Vec<Tensor>> {
        Err(crate::error::Error::Unsupported(format!(
            "bucket {bucket} is a host call's, which has no forward"
        )))
    }

    fn idle_inputs(&self, bucket: &Bucket, _columns: &mut [u8]) -> Result<()> {
        Err(crate::error::Error::Unsupported(format!(
            "bucket {bucket} is a host call's, which has no input tensors"
        )))
    }

    fn graphs(&self) -> &Graphs {
        &self.graphs
    }

    fn packages(&self) -> std::sync::Arc<dyn ops::Packages> {
        std::sync::Arc::clone(&self.packages)
    }
}

/// A copy of device bytes: the lease of its source, then of its destination, each of exactly
/// the bytes copied.
pub(crate) type DeviceCopy = (Lease, Lease);

/// A call's output before anything is known of it: performed, with no token and the default
/// state.
pub(crate) fn performed() -> CallOutput {
    CallOutput {
        status: CallStatus::Ok,
        error_code: None,
        error_message: None,
        tokens: Vec::new(),
        committed: 0,
        token_logprobs: Vec::new(),
        prompt_logprobs: Vec::new(),
        media_output: None,
    }
}

/// The output of a call whose request's inputs this rank refused, saying why.
pub(crate) fn refused(message: String) -> CallOutput {
    CallOutput {
        status: CallStatus::Error,
        error_code: Some(ErrorCode::InputError),
        error_message: Some(message),
        ..performed()
    }
}

/// The lease of the first `bytes` bytes of `tensor`'s memory, which a copy of them names.
///
/// # Errors
///
/// A meta tensor or one over memory no owner lent, or bytes past its lease.
pub(crate) fn span(tensor: &Tensor, bytes: u64) -> Result<Lease> {
    let operand = ops::operand(tensor)?;
    let address = operand.address();
    let lease = operand.lease().ok_or_else(|| {
        crate::error::Error::Invariant(format!(
            "a copy names the tensor at {address:#x}, over memory no owner lent"
        ))
    })?;
    Ok(lease.narrow(address, bytes)?)
}

/// Issues `copies` on `stream`, behind the work issued on it before, and returns them holding
/// their leases until the device passed them; with no stream, for a runner whose memory holds
/// no device, nothing is issued. Nothing but these copies writes the destinations meanwhile.
pub(crate) fn issue(
    copies: &[DeviceCopy],
    stream: Option<&Stream>,
) -> Result<Option<Event<Recording>>> {
    let Some(stream) = stream else {
        return Ok(None);
    };

    let mut issued = Event::recording(stream);
    for (from, to) in copies {
        issued.join(platform::copy(to, from, stream)?)?;
    }
    Ok(Some(issued))
}

/// A dedicated FIFO background thread that lands overlapped device work off the worker thread
/// ([`Runner::start`]).
///
/// Dropping `Lander` closes the queue and joins the background thread after every previously
/// queued item has finished landing, so no in-flight completion or waker is abandoned.
pub(crate) struct Lander<T> {
    items: Option<crossbeam_channel::Sender<T>>,
    thread: Option<std::thread::JoinHandle<()>>,
}

impl<T: Send + 'static> Lander<T> {
    /// Starts the named background thread running `land` on each queued item in FIFO order.
    ///
    /// # Errors
    ///
    /// Fails if the OS refuses to spawn the thread, attributing the error to `context`.
    pub(crate) fn spawn(
        name: &str,
        context: &'static str,
        mut land: impl FnMut(T) + Send + 'static,
    ) -> Result<Self> {
        let (items, landings) = crossbeam_channel::unbounded::<T>();
        let slot_ctx = crate::process::control::host::EpochContext::current();
        let thread = std::thread::Builder::new()
            .name(name.to_owned())
            .spawn(move || {
                let _ctx = slot_ctx.enter();
                for item in landings {
                    land(item);
                }
            })
            .map_err(|error| crate::error::Error::transport_source(context, error))?;
        Ok(Self {
            items: Some(items),
            thread: Some(thread),
        })
    }

    /// Queues `item` behind every earlier item; returns `Err(Box::new(item))` if the thread has
    /// stopped.
    pub(crate) fn submit(&self, item: T) -> std::result::Result<(), Box<T>> {
        match &self.items {
            Some(items) => items.send(item).map_err(|returned| Box::new(returned.0)),
            None => Err(Box::new(item)),
        }
    }
}

impl<T> Drop for Lander<T> {
    fn drop(&mut self) {
        // Closing the channel lets the thread drain every queued item before exiting.
        drop(self.items.take());
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::{Arc, Mutex};

    use super::Lander;

    #[test]
    fn lander_processes_items_in_fifo_order_and_drains_on_drop() {
        let seen = Arc::new(Mutex::new(Vec::new()));
        let seen_worker = Arc::clone(&seen);
        {
            let lander = Lander::spawn("test-lander", "starting test lander", move |value: u32| {
                service::lock(&seen_worker).push(value);
            })
            .expect("spawn lander");
            for value in 0..32_u32 {
                lander.submit(value).expect("submit item");
            }
        }
        assert_eq!(*service::lock(&seen), (0..32_u32).collect::<Vec<_>>());
    }
}
