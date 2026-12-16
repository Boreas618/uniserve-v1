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
use crate::storage::pool::{BlockCopy, NumericalFaultContext, PageTable};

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
    /// (`speculative_config.num_speculative_tokens`), for which the process loads the model's proposer
    /// (`crate::process::binding`); the runner reads its buckets' strides alone.
    pub drafts: u32,
    /// The rule by which the deployment's model accepts its drafts
    /// (`speculative_config.rejection_sample_method`, `draft_sample_method` and
    /// `synthetic_acceptance_length`), which
    /// the model reads when the process opens it; the runner reads none of it.
    pub rejection_sampling: (hlse::progress::Rule, hlse::progress::Drafting, Option<f32>),
    /// The directory of the drafter released as a checkpoint of its own
    /// (`speculative_config.model_dir`), which the process opens the model's checkpoint with as
    /// its `drafter` component; the runner reads none of it.
    pub drafter: Option<std::path::PathBuf>,
    /// The deployment's root package whose module's model the runner computes with; `None`
    /// for the engine's own family. Shared with the generation's options
    /// (`proto::config::GraphOptions::package`), never copied.
    pub package: Option<std::sync::Arc<proto::config::Package>>,
    /// The built-in packages whose module the runner's registries layer `package`'s over, shared
    /// as `package` is.
    pub builtins: std::sync::Arc<proto::config::Package>,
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
    /// Of `storage`, the bytes of the step pages the shape holds of its own, when it steps
    /// through more of them than the runner's arena laid out; zero otherwise. A preparation
    /// books exactly these bytes on the runner's device before it holds the runner's worker
    /// ([`PrepareConfig::Shape`]).
    pub pages: u64,
    /// The bytes the device's quota books for the rest of `storage`, the shape's private
    /// allocations beside its step pages (its ban masks, its future, its content staging, its
    /// state's constants), each as the private segment of its own it maps when no mapped
    /// segment holds it (`platform::private::segment_bytes`): what those allocations take of
    /// the quota at most. A preparation books these bytes before it holds the runner's worker
    /// as well; zero for a runner of no device.
    pub private: u64,
}

/// What two-phase hot-swappable resource a runner prepares alongside its serving state.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Resource {
    /// A replacement model/policy sharing the serving shape's graphs.
    Model,
    /// A replacement graph shape (graphs, buckets, slot layout, and model).
    Shape,
}

/// Input required to prepare one two-phase [`Resource`] for a generation.
pub enum PrepareConfig<'a> {
    /// Replacement model loaded over the serving weights (`Change::Model`).
    Model(&'a model::Model),
    /// Replacement graph shape (`Change::Shape`): options, optional model, kernels,
    /// `(region lease, input value bytes, planning region bytes)`, and the storage booked on
    /// the runner's device for the step pages the shape holds of its own ([`Measure::pages`])
    /// and for its other private allocations ([`Measure::private`]). The shape is prepared at
    /// a batch boundary, where a raise of the device's quota would wait for memory the held
    /// rank cannot give back, so what it maps there is booked before.
    Shape {
        options: &'a GraphOptions,
        model: Option<&'a model::Model>,
        kernels: std::sync::Arc<ops::Generation>,
        /// The region the shape computes in (`None` for the runner's own), the bytes of a
        /// replay's host values, of the planning region its captured buckets plan in, and of
        /// its native calls' device state, which a region of its own holds at its start.
        region: (Option<platform::Lease>, u64, u64, u64),
        /// The storage booked on the runner's device for the step pages the shape holds of its
        /// own (`crate::worker::Reshape::pages`), which the preparation maps; `None` for a
        /// shape that steps through the pages its arena laid out.
        pages: Option<platform::private::PrivateReservation>,
        /// The storage booked on the runner's device for the shape's other private allocations
        /// (`crate::worker::Reshape::private`), which they draw their segments from
        /// (`platform::private::draw_from`); `None` for a shape that books none.
        private: Option<platform::private::PrivateReservation>,
    },
}

/// Superseded runner state handed off from the serving worker thread after a generation commits
/// so Wasmtime stores and auxiliary device handles drop off the batch hot path.
pub struct Retired {
    _inner: RetiredInner,
}

enum RetiredInner {
    Model {
        _runner: Box<step::ModelRunner>,
    },
    Form {
        _form: Box<step::Form>,
    },
    #[cfg(test)]
    Guard {
        _hook: DropHook,
    },
}

#[cfg(test)]
struct DropHook(Option<Box<dyn FnOnce() + Send>>);

#[cfg(test)]
impl Drop for DropHook {
    fn drop(&mut self) {
        if let Some(hook) = self.0.take() {
            hook();
        }
    }
}

impl Retired {
    pub(in crate::runner) fn model(runner: Box<step::ModelRunner>) -> Self {
        Self {
            _inner: RetiredInner::Model { _runner: runner },
        }
    }

    pub(in crate::runner) fn form(form: Box<step::Form>) -> Self {
        Self {
            _inner: RetiredInner::Form { _form: form },
        }
    }

    #[cfg(test)]
    pub(crate) fn on_drop(hook: impl FnOnce() + Send + 'static) -> Self {
        Self {
            _inner: RetiredInner::Guard {
                _hook: DropHook(Some(Box::new(hook))),
            },
        }
    }
}

/// Outcome of committing one two-phase [`Resource`] on a runner.
pub struct Committed {
    /// Whether the runner held and committed a replacement for the requested generation.
    pub committed: bool,
    /// Superseded state to drop off the serving worker thread.
    pub retired: Option<Retired>,
}

impl Committed {
    /// No replacement was held for the requested generation.
    pub const NONE: Self = Self {
        committed: false,
        retired: None,
    };

    /// Replacement committed with optional superseded state to drop off the hot path.
    pub const fn new(committed: bool, retired: Option<Retired>) -> Self {
        Self { committed, retired }
    }
}

/// Generic two-phase hot-update slot backed by [`hlse_core::registry::Binding`].
///
/// Owns at most one in-flight candidate `(generation, T)` across the full two-phase lifecycle:
/// `prepare` -> `switch` (exchanging active state into the kept trial slot) -> `commit` (taking
/// the kept superseded value for off-worker teardown) or `rollback` (discarding an unswitched
/// candidate or restoring the kept value after a switch). Both model updates and shape updates
/// instantiate this single state machine.
pub(crate) struct Staged<T> {
    kind: &'static str,
    binding: hlse_core::registry::Binding<Option<(u64, T)>>,
}

impl<T> Staged<T> {
    /// Creates an idle two-phase slot for the named resource `kind` (e.g. `"model"` or `"shape"`).
    pub(crate) fn new(kind: &'static str) -> Self {
        Self {
            kind,
            binding: hlse_core::registry::Binding::new(None),
        }
    }

    /// Whether a candidate is currently prepared or serving on trial.
    pub(crate) fn is_active(&self) -> bool {
        self.binding.prepared().is_some() || self.binding.on_trial()
    }

    /// The prepared `(generation, &T)` awaiting a switch, if any.
    pub(crate) fn prepared(&self) -> Option<(u64, &T)> {
        self.binding
            .prepared()
            .and_then(Option::as_ref)
            .map(|(number, value)| (*number, value))
    }

    /// The superseded `(generation, &T)` kept on trial awaiting commit or rollback, if any.
    pub(crate) fn kept(&self) -> Option<(u64, &T)> {
        self.binding
            .on_trial()
            .then(|| self.binding.serving().as_ref())
            .flatten()
            .map(|(number, value)| (*number, value))
    }

    /// Stages `value` as the prepared candidate for `generation`. Refuses when another candidate
    /// is already prepared or on trial.
    pub(crate) fn prepare(&mut self, generation: u64, value: T) -> Result<()> {
        if self.is_active() {
            return Err(crate::error::Error::Invalid(format!(
                "a runner prepares one {} at a time: a generation's {} is held",
                self.kind, self.kind
            )));
        }
        let _ = self.binding.prepare(Some((generation, value)));
        Ok(())
    }

    /// Transitions a prepared candidate for `generation` into the trial slot.
    ///
    /// Returns `Ok(false)` if nothing is prepared, `Err(Invariant)` if a different generation is
    /// prepared. `apply` receives `&mut T` once moved into the trial slot so the caller can
    /// exchange it with live serving state.
    pub(crate) fn switch(
        &mut self,
        generation: u64,
        apply: impl FnOnce(&mut T) -> Result<()>,
    ) -> Result<bool> {
        match self.prepared() {
            None => return Ok(false),
            Some((prepared, _)) if prepared != generation => {
                return Err(crate::error::Error::Invariant(format!(
                    "generation {generation} switches, and the runner prepared the {} of \
                     generation {prepared}",
                    self.kind
                )));
            }
            Some(_) => {}
        }
        if !self.binding.switch() {
            return Err(crate::error::Error::Invariant(format!(
                "generation {generation}'s prepared {} left the runner during its switch",
                self.kind
            )));
        }
        if let Some((_, slot)) = self.binding.serving_mut().as_mut() {
            apply(slot)?;
        }
        Ok(true)
    }

    /// Commits the trial of `generation`, returning the superseded value for off-worker drop, or
    /// `None` if `generation` is not on trial in this slot.
    pub(crate) fn commit(&mut self, generation: u64) -> Option<T> {
        if !self.kept().is_some_and(|(kept, _)| kept == generation) {
            return None;
        }
        let _ = self.binding.commit();
        self.binding.serving_mut().take().map(|(_, kept)| kept)
    }

    /// Rolls back `generation`:
    /// - If `generation` is prepared (never switched), pops it and invokes `discard_prepared`,
    ///   returning `Ok(false)`.
    /// - If `generation` is on trial, runs `before_restore` (leaving the kept slot intact on
    ///   failure), pops the kept value, and invokes `restore_kept`, returning `Ok(true)`.
    /// - Otherwise returns `Ok(false)`.
    pub(crate) fn rollback(
        &mut self,
        generation: u64,
        discard_prepared: impl FnOnce(T) -> Result<()>,
        before_restore: impl FnOnce() -> Result<()>,
        restore_kept: impl FnOnce(T) -> Result<()>,
    ) -> Result<bool> {
        if self
            .prepared()
            .is_some_and(|(prepared, _)| prepared == generation)
        {
            if let Some((_, candidate)) = self.binding.rollback().flatten() {
                discard_prepared(candidate)?;
            }
            return Ok(false);
        }
        if !self.kept().is_some_and(|(kept, _)| kept == generation) {
            return Ok(false);
        }
        before_restore()?;
        let Some((_, kept)) = self.binding.rollback().flatten() else {
            return Err(crate::error::Error::Invariant(format!(
                "the {} generation {generation} kept left the runner during its rollback",
                self.kind
            )));
        };
        restore_kept(kept)?;
        Ok(true)
    }
}

/// A runner's member of an expert union as it leaves its runner ([`Runner::leave_union`]): what
/// the runner's worker releases once the runner is gone.
pub struct UnionMember(step::plan::Member);

impl UnionMember {
    /// The member `member` leaving its runner.
    pub(crate) const fn new(member: step::plan::Member) -> Self {
        Self(member)
    }

    /// Releases the member's transport, collectively over the union (`Member::release`):
    /// background work of the worker's retirement (`background`).
    ///
    /// # Errors
    ///
    /// As `Member::release`.
    pub(crate) fn release(self, background: &platform::Background) -> Result<()> {
        self.0.release(background)
    }
}

/// Off-thread host-tier copy submission run on the rank's copy lander (`worker-{rank}-copies`)
/// so bulk D2H/H2D page copies never execute CUDA submission loops on `hlse.worker.execute`.
pub(crate) type DeferredCopy = Box<
    dyn FnOnce(
            &crate::profiling::copies::CopyTiming,
            &mut Vec<crate::profiling::copies::TimedCopy>,
        ) -> Result<Event<Pending>>
        + Send,
>;

/// Pending device work and optional off-thread host-tier submission tasks returned by [`Runner::copy`].
pub struct CopyWork {
    pub pending: Event<Pending, Result<()>>,
    pub(crate) deferred: Vec<DeferredCopy>,
}

impl CopyWork {
    /// Copy work that completes entirely from `pending` with no deferred host-tier submissions.
    pub fn immediate(pending: Event<Pending, Result<()>>) -> Self {
        Self {
            pending,
            deferred: Vec::new(),
        }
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
    /// meets its group's collectives. The worker calls it again as background work between
    /// batches whenever [`Runner::wants_warm`] says a step wanted a capture: a capture holds the
    /// driver's resource lock, so a step makes none. The default captures nothing.
    ///
    /// # Errors
    ///
    /// What fails the warm-up; a runner that computes a bucket it could not capture eagerly
    /// returns none.
    fn warm(&mut self, background: &platform::Background) -> Result<()> {
        let _ = background;
        Ok(())
    }

    /// Whether a step wanted a capture only [`Runner::warm`] makes: a comparison the worker
    /// makes after a batch, calling no driver, to schedule `warm` as background work. The
    /// default wants none.
    fn wants_warm(&self) -> bool {
        false
    }

    /// The page-locked host bytes one step of the runner carves at most from the memory its
    /// rank reserved for its steps ([`platform::PinnedBuffer::carve`]), from what the runner's
    /// load made known: a step allocates no page-locked memory, so the rank reserves this once
    /// for each step its worker keeps in flight ([`platform::warm_pinned`]) before it serves. By
    /// default what the runner's graphs carve ([`Graphs::host_staging`]).
    fn host_staging(&self) -> u64 {
        self.graphs().host_staging(0)
    }

    /// The page-locked host bytes the step of `batch` carves beyond what [`Runner::host_staging`]
    /// states, measured for this batch's requests: what depends on a request's own content (an
    /// image's frame), which the rank's load cannot know. The worker reserves them with its
    /// capability before the batch's first turn, and only the batch waits for that reservation.
    /// The method reads the batch alone and calls no driver. None by default: a step whose
    /// staging the runner's load states carves within [`Runner::host_staging`].
    fn staging(&self, batch: &ScheduleOutput) -> u64 {
        let _ = batch;
        0
    }

    /// The `at_first_replay` bucket that `batch` is about to replay for the very first time and
    /// whose executable has never been instantiated yet, if any.
    ///
    /// Called by the worker thread with its `&Background` capability right before `batch`'s turn
    /// (before entering any `LaunchBarrier` or `GroupHold`), so lazy shape-per-bucket graphs
    /// (such as media denoising graphs installed via `Graphs::install_at_first_replay`) finish
    /// their one-time instantiation before step 0 without adding startup latency/VRAM or calling
    /// the driver on the step path. Already-instantiated buckets (including post-update renewals)
    /// return `None`.
    fn first_replay_bucket(&self, batch: &ScheduleOutput) -> Option<Bucket> {
        let _ = batch;
        None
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
        background: &platform::Background,
        options: &GraphOptions,
        model: Option<&model::Model>,
        kernels: &std::sync::Arc<ops::Generation>,
    ) -> Result<Option<Measure>> {
        let _ = (background, options, model, kernels);
        Ok(None)
    }

    /// The runner's shape under `options` as [`Runner::measure`] states it, over graphs whose
    /// profile run asks each native call's plan entry for the workspace and the device state the
    /// call takes ([`Graphs::measuring_workspaces`]): the shape's exact region, its plan-stated
    /// workspaces and its call state included, which a meta profile run cannot size. `kernels`
    /// is the generation the shape launches, every module of which is loaded on the device;
    /// `model` is the model it loads for the shape (`None` for the serving one). `None` for a
    /// runner whose computation no option shapes.
    ///
    /// # Errors
    ///
    /// Options the runner cannot serve in place. The default sizes nothing.
    fn size(
        &self,
        background: &platform::Background,
        options: &GraphOptions,
        model: Option<&model::Model>,
        kernels: &std::sync::Arc<ops::Generation>,
    ) -> Result<Option<Measure>> {
        let _ = (background, options, model, kernels);
        Ok(None)
    }

    /// The number of the generation whose shape [`Runner::prepare_resource`] prepared, and the
    /// shape's graphs, which its captures are installed in; `None` while none is prepared.
    fn reshaped(&self) -> Option<(u64, &Graphs)> {
        None
    }

    /// The number of the generation whose shape the runner switched to and serves on trial, the
    /// shape it replaced kept for a rollback; `None` while the runner serves no shape on trial.
    /// The shape's graphs are the runner's own from its switch on ([`Forward::graphs`]), and they
    /// serve the generation as a start's graphs do, so the trial is the runner's to state.
    fn trial_shape(&self) -> Option<u64> {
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
    fn reshaped_capture_pair(
        &self,
        background: &platform::Background,
    ) -> Result<(Pair, Vec<buckets::Bucket>)> {
        let (_, graphs) = self
            .reshaped()
            .ok_or(crate::error::Error::State("the runner prepares no shape"))?;
        let capture = self.reshaped_capturer(graphs.beside()?)?;
        let all_buckets = capture.buckets();
        let planning = self.reshaped_capturer(graphs.planning(background, &all_buckets)?)?;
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
    fn instances(
        &self,
        background: &platform::Background,
        model: &model::Model,
    ) -> Result<Option<Pair>> {
        let _ = (background, model);
        Ok(None)
    }

    /// Prepares one two-phase hot-update resource (`spec`, either a replacement model or a
    /// replacement graph shape) for generation `number` alongside the runner's serving state:
    /// background work (`background`), which allocates and writes the resource's device state.
    /// Returns whether this runner prepared the resource (`false` when the resource does not
    /// apply to this runner).
    ///
    /// # Errors
    ///
    /// Another resource of the same kind is already held, options cannot be served in place, or
    /// allocation/instantiation fails.
    fn prepare_resource(
        &mut self,
        background: &platform::Background,
        number: u64,
        spec: PrepareConfig<'_>,
    ) -> Result<bool> {
        let _ = (background, number, spec);
        Ok(false)
    }

    /// Switches `resource` to the candidate prepared for generation `number`, retaining the
    /// superseded serving state in the trial slot until commit or rollback. Returns `Ok(false)`
    /// when no candidate of `resource` was prepared.
    ///
    /// # Errors
    ///
    /// A candidate was prepared for a different generation, or pre-switch device work failed.
    fn switch_resource(&mut self, resource: Resource, number: u64) -> Result<bool> {
        let _ = (resource, number);
        Ok(false)
    }

    /// Commits `resource` for generation `number`, returning whether the runner committed a
    /// replacement together with any superseded [`Retired`] state to drop off the worker thread.
    ///
    /// # Errors
    ///
    /// A device wait failed while releasing superseded state.
    fn commit_resource(&mut self, resource: Resource, number: u64) -> Result<Committed> {
        let _ = (resource, number);
        Ok(Committed::NONE)
    }

    /// Rolls back `resource` for generation `number`: releases an unswitched candidate (returning
    /// `Ok(false)`), or restores the kept serving state after a switch (returning `Ok(true)`).
    ///
    /// # Errors
    ///
    /// A device wait failed while restoring or discarding state.
    fn rollback_resource(&mut self, resource: Resource, number: u64) -> Result<bool> {
        let _ = (resource, number);
        Ok(false)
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

    /// Drains any in-flight expert-union steps initiated by sibling groups ahead of a coordinated
    /// cross-group barrier (`Job::SanitizerSlot`) until every member of the union reaches the
    /// barrier together. No-op for runners outside an expert union.
    fn quiesce_union(&mut self) -> Result<()> {
        Ok(())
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
    /// The block copies that started with the batch are no part of its work: the worker observes
    /// their end apart from the batch's (`crate::worker`, "Copies").
    ///
    /// # Errors
    ///
    /// What refuses the batch; no work of it is left running then. The default starts none: the
    /// runner's [`Runner::execute`] does all of a batch's work.
    fn start(
        &mut self,
        batch: &std::sync::Arc<ScheduleOutput>,
        tables: &PageTable,
        resume: Waker,
    ) -> Result<bool> {
        let _ = (batch, tables, resume);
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

    /// Synchronizes `tables`'s pending entries onto the runner's serving stream without recording
    /// a separate completion event. Callers use this only when a subsequent forward on the exact
    /// same stream observes completion strictly behind the table writes.
    ///
    /// # Errors
    ///
    /// As [`Runner::write_tables`].
    fn write_tables_unrecorded(&mut self, tables: &PageTable) -> Result<()> {
        let _ = self.write_tables(tables)?;
        Ok(())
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

    /// Whether a page move `(from, to)` moves between two active VMM aliases of the same physical
    /// segment handle at the identical intra-segment offset: returns `(is_alias, zero_copy)`
    /// where `is_alias` exempts the move from copy-budget throttling and `zero_copy` skips
    /// invoking [`Self::move_pages`] completely (no per-page metadata to copy either).
    fn is_alias_move(
        &mut self,
        from: storage::runtime::Page,
        to: storage::runtime::Page,
    ) -> (bool, bool) {
        let _ = (from, to);
        (false, false)
    }

    /// Cold-path single-shot forensic snapshot invoked strictly after a completed step observes
    /// [`ErrorCode::NumericalFault`]. Never called on healthy batches.
    fn diagnose_numerical_fault(
        &mut self,
        background: &platform::Background,
        tables: &PageTable,
        ctx: &NumericalFaultContext<'_>,
    ) {
        let _ = (background, tables, ctx);
    }

    /// Issues `copies`, whose runs all lie in regions the runner maps ([`Runner::maps`]), on the
    /// rank's copy stream, each from its first run to its second, beside the batch the worker
    /// runs next, whose end does not wait for them. Returns the pending work of every copy issued
    /// immediately plus any deferred host-tier submission closures to execute off the online
    /// worker thread on the copy lander (`worker-{rank}-copies`). When any immediate or deferred
    /// copy fails, the worker reports every one of `copies` failed (`Finish { ok: false }`) once
    /// whatever was issued ended.
    ///
    /// The default refuses every copy: a runner that maps no region is passed none.
    fn copy(&mut self, copies: &[BlockCopy]) -> CopyWork {
        let issued = match copies.first() {
            Some(copy) => Err(crate::error::Error::Unsupported(format!(
                "this runner holds no request memory to run the copies of request {}",
                copy.request.0
            ))),
            None => Ok(()),
        };
        CopyWork::immediate(Event::pending(issued, Vec::new(), Vec::new()))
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

    #[test]
    fn staged_two_phase_lifecycle_commit_and_rollback() {
        let mut active = 10_u32;
        let mut slot = super::Staged::new("model");
        assert!(!slot.is_active());

        // Prepare -> duplicate prepare refused -> wrong-gen switch refused.
        slot.prepare(2, 20).expect("prepare gen 2");
        assert!(slot.is_active());
        assert_eq!(slot.prepared(), Some((2, &20)));
        assert!(slot.prepare(3, 30).is_err());
        assert!(slot.switch(3, |_| Ok(())).is_err());
        assert_eq!(slot.prepared(), Some((2, &20)));

        // Switch exchanges active <-> candidate and keeps superseded value in trial slot.
        let switched = slot
            .switch(2, |entry| {
                assert_eq!(*entry, 20);
                std::mem::swap(&mut active, entry);
                Ok(())
            })
            .expect("switch gen 2");
        assert!(switched);
        assert_eq!(active, 20);
        assert_eq!(slot.kept(), Some((2, &10)));

        // Commit returns the superseded value and clears the slot.
        assert_eq!(slot.commit(99), None);
        assert_eq!(slot.commit(2), Some(10));
        assert!(!slot.is_active());

        // Rollback from prepared discards without restoring active.
        slot.prepare(3, 30).expect("prepare gen 3");
        let mut discarded = None;
        let restored = slot
            .rollback(
                3,
                |cand| {
                    discarded = Some(cand);
                    Ok(())
                },
                || Ok(()),
                |_| panic!("unswitched candidate must not restore"),
            )
            .expect("rollback prepared");
        assert!(!restored);
        assert_eq!(discarded, Some(30));
        assert!(!slot.is_active());

        // Rollback from trial: pre-restore failure preserves kept; retry restores active.
        slot.prepare(4, 40).expect("prepare gen 4");
        slot.switch(4, |entry| {
            std::mem::swap(&mut active, entry);
            Ok(())
        })
        .expect("switch gen 4");
        assert_eq!(active, 40);
        assert!(
            slot.rollback(
                4,
                |_| Ok(()),
                || Err(crate::error::Error::State("settle failed")),
                |_| panic!("restore must not run on settle failure"),
            )
            .is_err()
        );
        assert_eq!(slot.kept(), Some((4, &20)));
        let restored = slot
            .rollback(
                4,
                |_| Ok(()),
                || Ok(()),
                |mut kept| {
                    std::mem::swap(&mut active, &mut kept);
                    assert_eq!(kept, 40);
                    Ok(())
                },
            )
            .expect("rollback trial");
        assert!(restored);
        assert_eq!(active, 20);
        assert!(!slot.is_active());
    }
}
