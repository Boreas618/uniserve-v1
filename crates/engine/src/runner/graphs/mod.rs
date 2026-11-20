//! `Graphs`: the single implementation of the profile run, the rehearsal, capture, replay and the
//! switch of generations, for every runner.
//!
//! A runner computes one forward per bucket ([`Forward::forward`]). `Graphs` runs it four ways,
//! and nothing else in the crate does:
//!
//! - **Profile run.** At load the forward runs under a meta context: it launches nothing and
//!   yields the bucket's launch table (operator, key and module path of every launch, in launch
//!   order), the peak of the allocator region, the bytes of its host-to-device copies and the
//!   most the shadow outputs of one compared call of it take from a shadow region. The keys name the
//!   modules the engine compiles and loads, and the peaks and the shadow bytes are what a
//!   device's memory is divided by.
//! - **Rehearsal.** A kernel whose first use is host work a capture cannot record (a native
//!   entry that builds its runner or allocates its workspace on first use) is first used by a
//!   rehearsal ([`Graphs::rehearse`]): the forward runs eagerly over idle inputs, under a
//!   rehearsal context ([`ops::Context::rehearsal`]), in device memory of its own, so it writes no
//!   tensor a serving forward reads and meets no other rank. Its kernels are ordered on the
//!   runner's stream, between the serving replays: a native library keeps scratch of its own per
//!   shape (cuBLASLt's workspace of a matmul) that the graphs which call the same library use as
//!   well, and a rehearsal running beside a replay on another stream writes it while the replay
//!   reads it.
//! - **Capture.** The forward is captured on a stream beside the serving one
//!   ([`Graphs::capture`]), with its launch table, its input copies and its output tensors, and
//!   instantiated. A capture launches nothing: it only records, so it runs while the runner
//!   serves.
//! - **Replay.** [`Graphs::prepare_inputs`] takes a slot of the input buffer, lets the runner
//!   write the bytes of its input tensors and, when the graph has input copies, runs the forward
//!   under a meta context over the same region with the kernels of the graph it prepares for,
//!   so the host values the model computes land in the slot at the offsets that graph's capture
//!   recorded. [`Graphs::replay`] then issues the slot's copies as one batched copy and launches
//!   the graph. Nothing is called back from the stream.
//!
//! ## Three kinds of graphs
//!
//! A runner's own graphs serve: they hold the captured graphs and replay them on the runner's
//! stream. Its worker's capture thread holds two more over the runner's second forward instance
//! (`Runner::capturer`): graphs **beside** the runner's ([`Graphs::beside`]), whose context
//! launches on a capture stream with an allocator over the runner's region, so a capture records
//! the addresses a capture of the runner would; and a **rehearsal**'s ([`Graphs::rehearsal`]),
//! whose input tensors and allocator region are, beside a serving generation, a device
//! allocation of its own, held while a generation is rehearsed ([`Graphs::release_rehearsal`]),
//! and at warm-up, when nothing replays, the runner's own region.
//!
//! ## Memory
//!
//! A runner's region is one range of device memory: the block of its input tensors at fixed
//! addresses, then the region of the context's allocator, which is emptied at the start of
//! every forward. A forward of one bucket therefore receives the same addresses when it is
//! captured, beside or not, and whenever it runs again, and a graph's output tensors are the
//! ones its capture allocated. They are read after the replay and before the next forward on the
//! runner. Two generations' graphs of a bucket address the same region: only one of them
//! replays at a time, on the runner's stream.
//!
//! ## Generations
//!
//! A new generation of kernels is prepared beside the serving graphs, one bucket at a time, by
//! the capture thread: a bucket none of whose launches changed keeps its graph, and any other is
//! captured again under the new kernels ([`Graphs::examine`], [`Graphs::capture`]); no graph is
//! ever modified. Each bucket's result is installed here on the worker thread
//! ([`Graphs::install`]). A bucket switches to the new generation once every rank of the groups
//! that hold it installed it ([`Graphs::switch_buckets`]), and the generation serves whole once
//! every bucket switched ([`Graphs::switch`]). A replay takes the newest graph of its bucket at or
//! below what the bucket switched to and what its batch's kernel stamp allows
//! ([`Graphs::stamp`]). The replaced graphs stay until the trial is committed, and serve again
//! after a rollback.
//!
//! Before the switch, a generation that changes functions runs a paired forward
//! ([`Graphs::compare`]): every call of a changed function is computed by both sides on the same
//! inputs, compared within the update's tolerance (`specs/design.md` §5.4).
//!
//! ## Without a device
//!
//! [`Graphs::meta`] holds no stream. It runs profile runs, and the whole generation state
//! machine with every device step left out: a capture records the launch table and the input
//! copies of a meta forward and no executable, a rehearsal runs nothing, and a replay is refused.
//! A runner built over it makes its input tensors on the meta device.

mod barrier;
mod capture;
mod input_buffer;
mod load;
mod update;

pub(crate) use self::barrier::LaunchBarrier;
pub(crate) use self::update::Chosen;
pub use self::update::Graph;
use self::update::{
    Cuda, Prepared, Read, State, Update, acquire_rehearsal_memory, backend, bracket,
    check_prepared_copies, check_steady_for_next, host_rows, host_tokens, input_bound,
    needs_generation_capture, needs_generation_rehearsal, same_launches, shadowed, split_region,
};

use std::borrow::Cow;
use std::cell::{Cell, RefCell};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;
use std::time::{Duration, Instant};

use ops::Generation;
use ops::allocator::ALIGNMENT;
use ops::breaks::BREAK;
use ops::{Context, ContextGuard, Group};
use platform::{DeviceRange, Event, EventFlags, Stream};
use proto::report::KernelLaunch;
use tensor::{DType, Device, Shape, Tensor};

use self::capture::{Executable, kernels_of};
use self::input_buffer::InputBuffer;
use crate::error::{Error, Result};
use crate::runner::buckets::Bucket;

/// A launch table: `(operator, key, module path)` per launch, in launch order.
type Table = Vec<(Cow<'static, str>, String, String)>;

/// A launch table as a context records it (`ops::Context::record_launches`): each launch with
/// the bytes the shadow outputs of a compared call of it take from a shadow region (`ops::call`).
type Recorded = Vec<(Cow<'static, str>, String, String, u64)>;

/// Input copies: `(offset in a slot's values, device address, bytes)` per copy, in the order the
/// forward makes them.
type Copies = Vec<(u64, u64, u64)>;

/// The axes of a forward's partition as [`Graphs::set_axes`] takes them: per axis its group and
/// this rank's place in it.
type Axes = Vec<(Option<Arc<Group>>, u64, u64)>;

/// What a runner computes, apart from how it serves: its buckets and the one forward that is run
/// on the meta device, captured, rehearsed and run again before each replay, over its graphs.
///
/// A runner is one ([`Runner`]), and so is the second instance of its forward a runner makes for
/// its worker's capture thread ([`Runner::capturer`]): the capture thread profiles, rehearses and
/// captures through this trait alone, and calls nothing else of a runner.
pub trait Forward: Send {
    /// The buckets warm-up captures, largest first.
    ///
    /// The ranks of a group state the same buckets in the same order: a collective captured in
    /// one rank's graph meets the same collective of every other rank's.
    fn buckets(&self) -> Vec<Bucket>;

    /// The buckets of the forwards the runner runs eagerly ([`Graphs::eager`]) and captures no
    /// graph of. A profile run states their launches and their peak with the captured buckets',
    /// so the runner's region holds them and every generation resolves their kernels; warm-up
    /// captures none of them. The default states none.
    fn eager_buckets(&self) -> Vec<Bucket> {
        Vec::new()
    }

    /// The forward of one bucket over the runner's input tensors: the one function that is run
    /// on the meta device, rehearsed, captured, and run again by `prepare_inputs` before each
    /// replay.
    ///
    /// It computes under the context installed on the thread, reads the runner's input tensors
    /// at their fixed addresses and returns the forward's outputs in an order the runner fixes
    /// per bucket. Its launches, allocations and host-to-device copies follow from the bucket
    /// alone, never from a request's values.
    ///
    /// # Errors
    ///
    /// What the model refuses, or a bucket this runner does not state.
    fn forward(&self, bucket: &Bucket) -> Result<Vec<Tensor>>;

    /// Writes into `columns`, the bytes of the runner's input tensors in the layout of their
    /// device block, the inputs of an idle step of `bucket`: rows that address no slot, page,
    /// token or request, so a forward over them reads and writes no request's state. A rehearsal
    /// runs a bucket's forward over these, in memory of its own, before the bucket is captured
    /// under kernels whose first use a capture cannot record ([`Graphs::rehearse`]).
    ///
    /// # Errors
    ///
    /// A bucket this runner does not state.
    fn idle_inputs(&self, bucket: &Bucket, columns: &mut [u8]) -> Result<()>;

    /// The graphs the forward computes under: the runner's, which the worker replays, switches
    /// and releases at a batch boundary, or the graphs of a capture instance.
    fn graphs(&self) -> &Graphs;
}

/// What one capture cost, as the capture thread measured it.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct Costs {
    /// The host time of the capture: the forward run on the capturing stream.
    pub capture: Duration,
    /// The host time of the instantiation of the captured segments, at the graph's first
    /// replay; zero before it.
    pub instantiate: Duration,
    /// The device bytes the instantiation took, as the device's free memory fell across it at
    /// the graph's first replay; zero before it and for graphs that hold no device.
    pub bytes: u64,
    /// The segments of the graph: one more than its graph breaks.
    pub segments: usize,
    /// The kernel nodes one replay of the graph launches.
    pub kernel_nodes: u64,
}

/// The captured graphs of one runner, the context its forwards compute under, and the
/// generations of kernels they launch.
pub struct Graphs {
    /// What issues on the device; `None` for graphs that hold no device.
    device: Option<Cuda>,
    /// The meta context of profile runs: it counts and holds no memory.
    profile: Context,
    /// The meta context of the forward of `prepare_inputs`: over the launching context's
    /// allocator region, so its copies' destinations are the capture's, and lent the values
    /// area of the slot being prepared. Graphs that hold no device count instead.
    preparing: Context,
    /// The bytes of the runner's input tensors.
    inputs: u64,
    /// Slots of the input buffer.
    slots: usize,
    /// Whether these are a rehearsal's graphs ([`Graphs::rehearsal`]).
    rehearses: bool,
    /// The device address of the runner's input tensors: the start of the runner's region, and
    /// for a rehearsal's graphs the start of the rehearsal's memory while it rehearses.
    inputs_at: Cell<u64>,
    /// Optional local-group spin barrier aligning TP ranks immediately before `cuGraphLaunch`.
    launch_barrier: RefCell<Option<Arc<LaunchBarrier>>>,
    state: RefCell<State>,
}

impl Graphs {
    /// Graphs that hold no device, serving `kernels`: profile runs, and captures and generation
    /// updates without their device steps. `inputs` is the bytes of the runner's input tensors.
    pub fn meta(kernels: Arc<Generation>, inputs: u64) -> Self {
        Self {
            device: None,
            profile: Context::meta(None),
            preparing: Context::meta(None),
            inputs,
            slots: 2,
            rehearses: false,
            inputs_at: Cell::new(0),
            launch_barrier: RefCell::new(None),
            state: RefCell::new(State::new(kernels, None)),
        }
    }

    /// Graphs that capture and replay on `stream` with `kernels`.
    ///
    /// `region` is the runner's region of device memory, at least [`Graphs::peak`] bytes of a
    /// profile run of the same runner: its start holds the `inputs` bytes of the runner's input
    /// tensors and the rest is the allocator's. `values` is the profile run's
    /// [`Graphs::input_peak`], the bytes of host values one replay copies, and `slots` the
    /// replays whose copies may be in flight at once.
    ///
    /// The caller keeps `region` mapped at its address for as long as these graphs, and the
    /// graphs beside them, exist.
    ///
    /// # Errors
    ///
    /// When the region cannot hold the input tensors, or the page-locked input buffer cannot be
    /// allocated.
    pub fn new(
        stream: Stream,
        kernels: Arc<Generation>,
        region: DeviceRange,
        inputs: u64,
        values: u64,
        slots: usize,
    ) -> Result<Self> {
        let device = stream.device();
        let ordinal = usize::try_from(device.0)
            .map_err(|_| Error::Invalid(format!("{device} names no GPU ordinal")))?;
        let (base, allocator) = split_region(region, inputs)?;

        let buffer = InputBuffer::pinned(device, inputs, values, slots)?;
        let cuda = Self::build_cuda(
            Context::new(ordinal, stream.clone(), Arc::clone(&kernels), allocator),
            stream.clone(),
            stream,
            region,
        );

        Ok(Self {
            device: Some(cuda),
            profile: Context::meta(None),
            preparing: Context::meta(Some(allocator)),
            inputs,
            slots,
            rehearses: false,
            inputs_at: Cell::new(base),
            launch_barrier: RefCell::new(None),
            state: RefCell::new(State::new(kernels, Some(buffer))),
        })
    }

    /// Graphs beside these, for the capture instance of the runner's forward
    /// (`Runner::capturer`): their context launches the same kernels through groups beside
    /// these graphs' ([`ops::Context::beside`]) on a capture stream of their own, and allocates
    /// over the same region, so a forward captured under them records the addresses one
    /// captured under these graphs would, and the graph replays here. Graphs that hold no
    /// device give graphs that hold none.
    ///
    /// Make them once the runner's groups and expert exchange are set
    /// ([`Graphs::set_axes`], [`Graphs::set_exchange`]): the context beside takes them as they
    /// stand.
    ///
    /// # Errors
    ///
    /// When the capture stream or a group's side stream cannot be created.
    pub fn beside(&self) -> Result<Self> {
        let state = self.state.borrow();
        let kernels = Arc::clone(&state.serving);

        let Some(cuda) = &self.device else {
            let graphs = Self::meta(kernels, self.inputs);
            self.apply_splits(&graphs)?;
            return Ok(graphs);
        };

        let stream = Stream::new(cuda.stream.device())?;
        let (base, allocator) = split_region(cuda.region, self.inputs)?;
        let graphs = Self {
            device: Some(Self::build_cuda(
                cuda.launching.beside(stream.clone())?,
                stream,
                cuda.replays_on.clone(),
                cuda.region,
            )),
            profile: Context::meta(None),
            preparing: Context::meta(Some(allocator)),
            inputs: self.inputs,
            slots: 1,
            rehearses: false,
            inputs_at: Cell::new(base),
            launch_barrier: RefCell::new(None),
            state: RefCell::new(State::new(kernels, None)),
        };
        self.apply_splits(&graphs)?;
        Ok(graphs)
    }

    /// Graphs of a rehearsal, for the rehearsal instance of the runner's forward
    /// (`Runner::capturer`): their input tensors and allocator region are a device allocation as
    /// large as the runner's region, made at the first rehearsal and held until
    /// [`Graphs::release_rehearsal`], and each rehearsal runs under a rehearsal context
    /// ([`ops::Context::rehearsal`]) on the runner's stream, between its replays (module
    /// documentation). Graphs that hold no device give graphs that hold none, whose rehearsals
    /// run nothing.
    ///
    /// # Errors
    ///
    /// When the stream, a group's side stream or the page-locked input buffer cannot be
    /// created.
    pub fn rehearsal(&self) -> Result<Self> {
        let Some(cuda) = &self.device else {
            return self.beside();
        };

        let state = self.state.borrow();
        let kernels = Arc::clone(&state.serving);
        let values = self.input_peak();
        let stream = cuda.stream.clone();
        let buffer = InputBuffer::pinned(cuda.stream.device(), self.inputs, values, 1)?;

        let graphs = Self {
            device: Some(Self::build_cuda(
                cuda.launching.beside(stream.clone())?,
                stream,
                cuda.replays_on.clone(),
                cuda.region,
            )),
            profile: Context::meta(None),
            preparing: Context::meta(None),
            inputs: self.inputs,
            slots: 1,
            rehearses: true,
            // No input tensor of a rehearsal's forward lies anywhere until it rehearses.
            inputs_at: Cell::new(0),
            launch_barrier: RefCell::new(None),
            state: RefCell::new(State::new(kernels, Some(buffer))),
        };
        self.apply_splits(&graphs)?;
        Ok(graphs)
    }

    /// Graphs of another shape of the runner, in these graphs' place (`Runner::reshape`): a
    /// kernel generation that captures the runner's graphs for other buckets, candidates or
    /// drafts lays its input tensors and its allocations out otherwise. Their forwards issue on
    /// the same stream, through the same groups, expert exchange and expert load, under
    /// `kernels`, the generation's; `inputs` is the bytes of the shape's input tensors, which lie
    /// at the start of `region`, the allocator's region following them, and `values` and the
    /// input buffer are as [`Graphs::new`] takes them.
    ///
    /// `region` is these graphs' own when it is `None`: the two shapes' graphs replay on one
    /// stream, in turn, so they address one region as two generations' graphs of a bucket do.
    /// The new graphs hold no graph: each bucket of the shape is captured for them under
    /// `kernels` and installed as a warm-up installs one ([`Graphs::install`]), and they serve once
    /// the runner switched to the shape ([`Graphs::take_over`]). Graphs that hold no device give
    /// graphs that hold none.
    ///
    /// # Errors
    ///
    /// When the region cannot hold the input tensors, or the page-locked input buffer cannot be
    /// allocated.
    pub fn over(
        &self,
        kernels: Arc<Generation>,
        region: Option<DeviceRange>,
        inputs: u64,
        values: u64,
    ) -> Result<Self> {
        let Some(cuda) = &self.device else {
            return self.measuring(kernels, inputs);
        };

        let region = region.unwrap_or(cuda.region);
        let (base, allocator) = split_region(region, inputs)?;
        let buffer = InputBuffer::pinned(cuda.stream.device(), inputs, values, self.slots)?;
        let launching = cuda.launching.over(allocator)?;
        launching.set_kernels(Arc::clone(&kernels));

        let graphs = Self {
            device: Some(Self::build_cuda(
                launching,
                cuda.stream.clone(),
                cuda.replays_on.clone(),
                region,
            )),
            profile: Context::meta(None),
            preparing: Context::meta(Some(allocator)),
            inputs,
            slots: self.slots,
            rehearses: false,
            inputs_at: Cell::new(base),
            launch_barrier: RefCell::new(self.launch_barrier.borrow().clone()),
            state: RefCell::new(State::new(kernels, Some(buffer))),
        };
        self.apply_splits(&graphs)?;
        Ok(graphs)
    }

    /// Attaches a local-group spin barrier so every local rank of a TP group enters
    /// `cuGraphLaunch` together.
    pub(crate) fn set_launch_barrier(&self, barrier: Arc<LaunchBarrier>) {
        *self.launch_barrier.borrow_mut() = Some(barrier);
    }

    /// Graphs that hold no device, serving `kernels`, for a forward instance of another shape of
    /// the runner whose input tensors take `inputs` bytes: what a profile run measures that
    /// shape over ([`Graphs::profile_run`]) before anything of it is allocated. Their meta
    /// contexts take these graphs' splits.
    ///
    /// # Errors
    ///
    /// As [`Graphs::set_axes`].
    pub fn measuring(&self, kernels: Arc<Generation>, inputs: u64) -> Result<Self> {
        let graphs = Self::meta(kernels, inputs);
        self.apply_splits(&graphs)?;
        Ok(graphs)
    }

    /// The bytes of the runner's region: what a forward of any shape these graphs' region serves
    /// allocates in, input tensors included ([`Graphs::peak`]). Zero for graphs that hold no
    /// device.
    pub(crate) fn region_bytes(&self) -> u64 {
        self.device
            .as_ref()
            .map_or(0, |cuda| cuda.region.bytes() as u64)
    }

    /// The base device address of the runner's region; zero for graphs that hold no device.
    pub(crate) fn region_base(&self) -> u64 {
        self.device
            .as_ref()
            .map_or(0, |cuda| cuda.region.ptr().address())
    }

    /// Takes over from `from`, the graphs of the shape the runner served until now, what counts
    /// the runner's serving forwards across shapes: the expert load's counters, the shadow region
    /// of paired forwards, the replays of each bucket, and the launches and forwards counted so
    /// far. These graphs serve from here on, and a later [`Graphs::take_over`] gives it back.
    ///
    /// # Errors
    ///
    /// When the device cannot be waited for: `from`'s forwards are counted once the device
    /// passed them.
    pub(crate) fn take_over(&self, from: &Self) -> Result<()> {
        from.settle()?;
        self.transfer_runtime_state(from);
        Ok(())
    }

    /// Whether these are a rehearsal's graphs ([`Graphs::rehearsal`]): their input tensors lie
    /// in memory of their own, so what a forward over them writes at a fixed address a served
    /// step reads must be the forward instance's own.
    pub fn rehearses(&self) -> bool {
        self.rehearses
    }

    /// The stream these graphs issue on; `None` for graphs that hold no device.
    pub(crate) fn stream(&self) -> Option<&Stream> {
        self.device.as_ref().map(|cuda| &cuda.stream)
    }

    /// The device a runner makes its tensors on: the GPU these graphs issue on, or the meta
    /// device for graphs that hold none.
    pub(crate) fn device(&self) -> Device {
        match &self.device {
            Some(cuda) => ops::cuda(cuda.stream.device().0 as usize),
            None => ops::meta(),
        }
    }

    /// The runner's input tensor of `shape` elements of `dtype` at byte `offset` of its input
    /// tensors' block: an external tensor at a fixed address, which a graph reads on every
    /// replay and which the batched copy of [`Graphs::replay`] fills from the same offset of
    /// the slot's columns.
    ///
    /// # Errors
    ///
    /// When the tensor does not lie inside the `inputs` bytes these graphs were made for.
    pub fn input(&self, offset: u64, shape: impl Into<Shape>, dtype: DType) -> Result<Tensor> {
        let shape = shape.into();
        let _ = self.validate_input_range(offset, &shape, dtype)?;

        let address = self
            .device
            .as_ref()
            .map_or(0, |_| self.inputs_at.get() + offset);

        // SAFETY: on a GPU the address lies in the input block at the start of the runner's
        // region, which the caller of `Graphs::new` keeps mapped for as long as these graphs and
        // the graphs beside them exist and which only the copies the runner's graphs issue
        // write; or in a rehearsal's memory, which these graphs hold while it rehearses. On the
        // meta device nothing is read.
        Ok(unsafe { ops::external(address, shape, dtype, &self.device()) }?)
    }

    /// Installs the launching context on this thread until the guard drops: what a runner reads
    /// a forward's output tensors under. The read waits for the stream.
    ///
    /// # Errors
    ///
    /// For graphs that hold no device.
    pub fn enter(&self) -> Result<ContextGuard<'_>> {
        Ok(self.cuda()?.launching.enter())
    }

    /// Waits for the device to pass everything these graphs issued: the last replay, eager
    /// forward or paired forward. Graphs that hold no device have nothing in flight.
    ///
    /// # Errors
    ///
    /// When the event cannot be waited for.
    pub fn wait(&self) -> Result<()> {
        self.settle()
    }

    /// States the step the next replay or eager forward of these graphs is: its batch's
    /// number. The forward is then issued between the step's two range markers, the end marker
    /// right behind its last launch, which name the step the stamps between them belong to.
    /// Without range markers in the process, or while no generation places probe points, nothing
    /// is launched.
    pub(crate) fn mark_step(&self, step: u64) {
        let mut state = self.state.borrow_mut();
        state.step = Some(step);
        state.align_step = Some(step);
    }

    /// Brackets a multi-graph step (such as a target forward followed by its speculative drafter)
    /// under a single `[STEP_BEGIN, STEP_END]` marker pair so range markers captured inside every
    /// graph of the step are attributed to the step and published into `probe_seconds`.
    ///
    /// When no device or no marked step is active, runs `run` directly.
    pub(crate) fn bracket_step<T>(&self, run: impl FnOnce() -> Result<T>) -> Result<T> {
        let step = self.state.borrow_mut().step.take();
        let Some(cuda) = &self.device else {
            return run();
        };
        let result = bracket(&cuda.stream, step, run)?;
        if step.is_some() {
            cuda.done.record(&cuda.stream)?;
        }
        result
    }

    /// States the kernel generation the batch whose step is prepared next was stamped with
    /// (`Batch::kernels`): its replay takes the newest graph of its bucket at or below it and at
    /// or below what the bucket switched to. The ranks of a group switch a bucket between the
    /// same two jobs and every rank's batch carries the same stamp, so every rank replays a
    /// batch with graphs of one generation.
    pub fn stamp(&self, kernels: u64) {
        self.state.borrow_mut().stamp = Some(kernels);
    }

    /// Runs the forward of every bucket `runner` states, the captured ones and the eager ones
    /// ([`Forward::eager_buckets`]), under the meta context and keeps each bucket's launch
    /// table and the most one paired call of it carves from a shadow region.
    ///
    /// # Errors
    ///
    /// What a forward refuses.
    pub fn profile_run(&self, runner: &dyn Forward) -> Result<()> {
        for bucket in runner.buckets().into_iter().chain(runner.eager_buckets()) {
            self.profile(runner, &bucket)?;
        }
        Ok(())
    }

    /// Profiles `bucket`: its forward under the meta profile context, whose launch table and
    /// largest paired call ([`shadowed`]) these graphs keep.
    fn profile(&self, runner: &dyn Forward, bucket: &Bucket) -> Result<Table> {
        let (table, copies, shadow) = self.meta_forward(&self.profile, runner, bucket)?;

        let mut state = self.state.borrow_mut();
        state.profiles.insert(bucket.clone(), table.clone());
        state.shadows.insert(bucket.clone(), shadow);
        state.inputs.insert(bucket.clone(), input_bound(&copies));
        Ok(table)
    }

    /// The kernels the profiled buckets launch, as `(operator, key)`: what the engine resolves
    /// for a generation these graphs serve.
    pub fn keys(&self) -> BTreeSet<(Cow<'static, str>, String)> {
        let state = self.state.borrow();

        state
            .profiles
            .values()
            .flatten()
            .filter(|(operator, _, _)| operator.as_ref() != BREAK)
            .map(|(operator, key, _)| (operator.clone(), key.clone()))
            .collect()
    }

    /// Whether the shadow comparison attached to these graphs holds superseded page-locked buffers
    /// awaiting quiescent boundary reclamation.
    pub(crate) fn has_retired(&self) -> bool {
        self.state
            .borrow()
            .shadow
            .as_ref()
            .is_some_and(|comparison| ops::comparison::lock(comparison).has_retired())
    }

    /// Drops superseded page-locked buffers retained by this runner's shadow comparison, returning
    /// the number of buffers released.
    pub(crate) fn drain_retired(&self) -> usize {
        self.state.borrow().shadow.as_ref().map_or(0, |comparison| {
            ops::comparison::lock(comparison).drain_retired()
        })
    }

    /// The bytes of device memory a runner of the profiled buckets needs for its region: its
    /// input tensors, and the furthest byte any profiled forward allocated.
    pub fn peak(&self) -> u64 {
        // One alignment unit covers a region whose first address is not aligned.
        ALIGNMENT + self.inputs.next_multiple_of(ALIGNMENT) + self.profile.peak()
    }

    /// The bytes of the shadow region the paired forwards of the profiled buckets need: the most
    /// one launch of any profiled forward carves from it, its outputs and the operands it writes
    /// in place (`ops::call`), and `cache_writes` beside that.
    ///
    /// A paired forward compares each paired call as soon as both kernels ran it, so the region
    /// holds one call's shadow outputs at a time ([`Graphs::compare`]). A paired call is a call of the
    /// profiled forward over other cache pages: `cache_writes` is what a cache write of a
    /// paired forward writes in place beyond what the profiled forward's did, the scratch pages'
    /// planes of one layer (the runner states it), zero for a runner whose paired forwards write
    /// no other pages. A call that needs more compares nothing, and its batch is reported
    /// uncompared ([`Graphs::compare`]).
    pub fn shadow_peak(&self, cache_writes: u64) -> u64 {
        let call = self
            .state
            .borrow()
            .shadows
            .values()
            .copied()
            .max()
            .unwrap_or(0);

        call + cache_writes
    }

    /// The bytes of the values area of one slot of the input buffer: what the host values of
    /// any profiled forward take there, each copy at the most its alignment adds to it
    /// ([`input_bound`]). A forward of no more copies and no more bytes than a profiled one
    /// fits whatever its sizes, which is what bounds an eager forward over shapes no profile
    /// ran: its runner profiles a forward that dominates it in both.
    pub fn input_peak(&self) -> u64 {
        let state = self.state.borrow();
        let bound = state.inputs.values().copied().max().unwrap_or(0);
        let held = state.buffer.as_ref().map_or(0, InputBuffer::values_bytes);

        bound.max(held).max(self.profile.input_peak())
    }

    /// The launch table of `bucket`: its serving graph's when it is captured, otherwise its
    /// profile run's; `None` for a bucket neither captured nor profiled.
    pub fn launch_table(
        &self,
        bucket: &Bucket,
    ) -> Option<Vec<(Cow<'static, str>, String, String)>> {
        let state = self.state.borrow();

        match state.served(bucket) {
            Some((_, graph)) => Some(graph.table.clone()),
            None => state.profiles.get(bucket).cloned(),
        }
    }

    /// The input copies of `bucket`'s serving graph, as
    /// `(offset in the slot's values, device address, bytes)`; `None` for an uncaptured bucket.
    pub fn input_copies(&self, bucket: &Bucket) -> Option<Vec<(u64, u64, u64)>> {
        let state = self.state.borrow();
        state.served(bucket).map(|(_, graph)| graph.copies.clone())
    }

    // ---- Replay ----

    /// The smallest captured bucket the serving generation serves from that `holds` a batch.
    ///
    /// `None` is the caller's error once warm-up has captured the runner's buckets: a batch no
    /// bucket holds is not served from another graph.
    pub fn select(&self, holds: impl Fn(&Bucket) -> bool) -> Option<Bucket> {
        let state = self.state.borrow();
        let serving = state.serving.number();

        state
            .graphs
            .keys()
            .filter(|(bucket, generation)| *generation <= serving && holds(bucket))
            .map(|(bucket, _)| bucket.clone())
            .min()
    }

    /// The captured buckets the serving generation serves from, in ascending order.
    pub(crate) fn buckets(&self) -> Vec<Bucket> {
        let state = self.state.borrow();
        let serving = state.serving.number();

        let buckets: BTreeSet<Bucket> = state
            .graphs
            .keys()
            .filter(|(_, generation)| *generation <= serving)
            .map(|(bucket, _)| bucket.clone())
            .collect();
        buckets.into_iter().collect()
    }

    /// Prepares the inputs of one step of `bucket`: takes the next slot of the input buffer,
    /// lets `fill` write the bytes of the runner's input tensors into it, and, when the graph
    /// the step replays has input copies, runs the bucket's forward under the meta context, with
    /// the kernels that graph was captured with, so the host values it computes land in the
    /// slot where that graph's copies read them.
    ///
    /// The graph is the bucket's newest at or below what the bucket switched to and the kernel
    /// stamp of the batch the step belongs to ([`Graphs::stamp`]). The step is
    /// issued by [`Graphs::replay`] for a captured bucket, or by [`Graphs::eager`].
    ///
    /// # Errors
    ///
    /// What `fill` or the forward refuses.
    pub fn prepare_inputs(
        &self,
        runner: &dyn Forward,
        bucket: &Bucket,
        fill: impl FnOnce(&mut [u8]) -> Result<()>,
    ) -> Result<()> {
        self.prepare_inputs_sized(runner, bucket, self.inputs, fill)
    }

    /// As [`Graphs::prepare_inputs`], copying only the leading `bytes` of the input block when
    /// the bucket reads no further.
    pub fn prepare_inputs_sized(
        &self,
        runner: &dyn Forward,
        bucket: &Bucket,
        bytes: u64,
        fill: impl FnOnce(&mut [u8]) -> Result<()>,
    ) -> Result<()> {
        let bytes = bytes.min(self.inputs);
        let slot = self.fill_slot_sized(bytes, fill)?;

        // An eager forward writes its host values itself, when it runs.
        let chosen = {
            let state = self.state.borrow();
            state
                .chosen(bucket, state.stamp)
                .map(|(generation, graph)| {
                    (
                        generation,
                        !graph.copies.is_empty(),
                        Arc::clone(&graph.kernels),
                    )
                })
        };
        if let Some((_, true, kernels)) = &chosen {
            self.preparing.set_kernels(Arc::clone(kernels));
            self.lend_values(&self.preparing, slot)?;
            self.meta_forward(&self.preparing, runner, bucket)?;
        }

        self.state.borrow_mut().prepared = Some(Prepared::Inputs(
            bucket.clone(),
            slot,
            chosen.map(|(generation, _, _)| generation),
            bytes,
        ));
        Ok(())
    }

    /// Prepares, in place of inputs, a paired forward of `bucket` that is not run, for
    /// `reason`: its runner cannot compute the shadow batch it was given without writing what a
    /// serving request reads (its rows need more scratch pages than its set holds). The paired
    /// forward [`Graphs::compare`] then issues for the bucket runs nothing, and
    /// [`Graphs::uncompared`] names the bucket with the reason.
    pub(crate) fn unpaired(&self, bucket: &Bucket, reason: String) {
        self.state.borrow_mut().prepared = Some(Prepared::Unpaired(bucket.clone(), reason));
    }

    /// Issues the step [`Graphs::prepare_inputs`] prepared for `bucket`: the batched copy of
    /// the slot's bytes to the input tensors and to the destinations of the graph's input
    /// copies, then the graph's launch. Returns the graph's output tensors, which hold the
    /// step's results once the stream has passed the launch ([`Graphs::wait`]) and until the
    /// next forward on these graphs.
    ///
    /// # Errors
    ///
    /// When no inputs are prepared for `bucket`, the bucket has no graph, these graphs hold no
    /// device, or the driver refuses the copies or the launch.
    pub fn replay(&self, bucket: &Bucket) -> Result<Vec<Tensor>> {
        let cuda = self.cuda()?;
        let (slot, generation, copy_bytes) = self.take_prepared(bucket)?;
        let generation = generation.ok_or_else(|| {
            Error::Invariant(format!("bucket {bucket} has no captured graph to replay"))
        })?;

        let mut state = self.state.borrow_mut();
        let State {
            graphs,
            buffer,
            step,
            align_step,
            launches,
            replays,
            uses,
            pending,
            ..
        } = &mut *state;
        let graph = graphs
            .get_mut(&(bucket.clone(), generation))
            .ok_or_else(|| {
            Error::Invariant(format!(
                "bucket {bucket} has no graph of generation {generation} to replay"
            ))
        })?;
        let (Some(executable), Some(buffer)) = (graph.executable.as_mut(), buffer.as_mut()) else {
            return Err(Error::State("the graph holds no executable to replay"));
        };
        // A graph is instantiated at its first replay, and an executable the process declared
        // stale since its instantiation (a remapping of the storage it addresses, a change of
        // how CUPTI traces graphs) again before this launch, and no other bucket's with it. The
        // first instantiation states the costs: its host time, and the device memory a graph
        // takes beside its region, what two generations' graphs of a bucket hold together until
        // the commit.
        Self::refresh_executable(cuda.stream.device(), executable, &mut graph.costs)?;

        buffer.issue(
            slot,
            &cuda.stream,
            self.inputs_at.get(),
            copy_bytes,
            &graph.copies,
        )?;
        buffer.release(slot, &cuda.stream)?;

        // Align all local ranks of a TP group right before `cuGraphLaunch` so Layer-0
        // collectives never absorb host scheduling or input-copy stagger.
        if let Some(align) = align_step.take()
            && let Some(barrier) = self.launch_barrier.borrow().as_ref()
        {
            barrier.wait(align);
        }

        // The backend launches the recording on the stream of the context installed here.
        let step = step.take();
        let backend = backend(&cuda.stream)?;
        let _guard = cuda.launching.enter();
        if let Some(step_id) = step {
            cuda.launching.sync_step(step_id);
        }
        bracket(&cuda.stream, step, || executable.launch(&*backend))??;
        cuda.done.record(&cuda.stream)?;
        *launches += executable.kernel_nodes();
        *replays += 1;
        *uses.entry(bucket.clone()).or_default() += 1;
        *pending.entry((bucket.clone(), Some(generation))).or_default() += 1;

        Ok(graph.outputs.clone())
    }

    /// Replays `bucket` directly over the input block already copied to the device by an
    /// immediately preceding replay on the same stream (such as a drafter behind its target).
    ///
    /// When the graph has no host-computed input copies, skips both host staging and HtoD
    /// transfers entirely. When it does have input copies, computes and copies only those values.
    pub fn replay_same_inputs(&self, runner: &dyn Forward, bucket: &Bucket) -> Result<Vec<Tensor>> {
        let cuda = self.cuda()?;
        let chosen = {
            let state = self.state.borrow();
            state
                .chosen(bucket, state.stamp)
                .map(|(generation, graph)| {
                    (
                        generation,
                        !graph.copies.is_empty(),
                        Arc::clone(&graph.kernels),
                    )
                })
        };
        let (generation, has_copies, kernels) = chosen.ok_or_else(|| {
            Error::Invariant(format!("bucket {bucket} has no captured graph to replay"))
        })?;

        let slot = if has_copies {
            let slot = self.with_buffer(InputBuffer::acquire)?;
            self.preparing.set_kernels(kernels);
            self.lend_values(&self.preparing, slot)?;
            self.meta_forward(&self.preparing, runner, bucket)?;
            Some(slot)
        } else {
            None
        };

        let mut state = self.state.borrow_mut();
        let State {
            graphs,
            buffer,
            step,
            launches,
            replays,
            uses,
            pending,
            ..
        } = &mut *state;
        let graph = graphs
            .get_mut(&(bucket.clone(), generation))
            .ok_or_else(|| {
            Error::Invariant(format!(
                "bucket {bucket} has no graph of generation {generation} to replay"
            ))
        })?;
        let Some(executable) = graph.executable.as_mut() else {
            return Err(Error::State("the graph holds no executable to replay"));
        };
        Self::refresh_executable(cuda.stream.device(), executable, &mut graph.costs)?;

        if let Some(slot) = slot {
            let Some(buffer) = buffer.as_mut() else {
                return Err(Error::State("the graphs hold no input buffer"));
            };
            buffer.issue(slot, &cuda.stream, self.inputs_at.get(), 0, &graph.copies)?;
            buffer.release(slot, &cuda.stream)?;
        }

        let step = step.take();
        let backend = backend(&cuda.stream)?;
        let _guard = cuda.launching.enter();
        bracket(&cuda.stream, step, || executable.launch(&*backend))??;
        cuda.done.record(&cuda.stream)?;
        *launches += executable.kernel_nodes();
        *replays += 1;
        *uses.entry(bucket.clone()).or_default() += 1;
        *pending.entry((bucket.clone(), Some(generation))).or_default() += 1;

        Ok(graph.outputs.clone())
    }

    /// Runs the step [`Graphs::prepare_inputs`] prepared for `bucket` eagerly, for a forward
    /// the runner captures no graph of: the copy of the slot's bytes to the input tensors, then
    /// the forward under the launching context. Returns the forward's outputs, valid until the
    /// next forward on these graphs.
    ///
    /// # Errors
    ///
    /// When no inputs are prepared for `bucket`, these graphs hold no device, or the forward or
    /// the driver fails.
    pub fn eager(&self, runner: &dyn Forward, bucket: &Bucket) -> Result<Vec<Tensor>> {
        let cuda = self.cuda()?;
        let (slot, _, copy_bytes) = self.take_prepared(bucket)?;

        self.with_buffer(|buffer| {
            buffer.issue(slot, &cuda.stream, self.inputs_at.get(), copy_bytes, &[])
        })?;
        self.lend_values(&cuda.launching, slot)?;

        let step = {
            let mut state = self.state.borrow_mut();
            state.align_step = None;
            state.step.take()
        };
        cuda.launching.reset();
        let outputs = bracket(&cuda.stream, step, || {
            let _guard = cuda.launching.enter();
            runner.forward(bucket)
        })?;

        // The forward's own copies read the slot, so the slot is free only behind them.
        self.with_buffer(|buffer| buffer.release(slot, &cuda.stream))?;
        cuda.done.record(&cuda.stream)?;

        // A forward that ran launched what the bucket's profile run did.
        if outputs.is_ok() {
            Self::record_eager_forward(&mut self.state.borrow_mut(), bucket);
        }
        outputs
    }

    /// The kernels the serving forwards of these graphs launched since they were made: every
    /// kernel node of each replayed graph and every launch of each eager forward. Paired
    /// forwards, rehearsals and captures are not serving forwards; graphs that hold no device
    /// launch none.
    pub(crate) fn launches(&self) -> u64 {
        self.state.borrow().launches
    }

    /// The operator launches of the serving forwards since the last take, by operator and
    /// descriptor key: each entry of a replayed graph's launch table, and of the profile run's
    /// table of a forward run eagerly.
    pub fn take_kernels(&self) -> BTreeMap<KernelLaunch, u64> {
        let mut state = self.state.borrow_mut();
        state.settle();
        std::mem::take(&mut state.kernels)
    }

    /// The serving forwards of these graphs since they were made, by how they ran: the graphs
    /// [`Graphs::replay`] launched, then the forwards [`Graphs::eager`] ran to the end. Paired
    /// forwards, rehearsals and captures are not serving forwards; graphs that hold no device
    /// run none.
    pub(crate) fn forwards(&self) -> (u64, u64) {
        let state = self.state.borrow();
        (state.replays, state.eager)
    }

    // ---- Capture: the capture thread's graphs ----

    /// Constructs the CUDA launching side over `region` with fresh completion and load cells.
    fn build_cuda(
        launching: Context,
        stream: Stream,
        replays_on: Stream,
        region: DeviceRange,
    ) -> Cuda {
        Cuda {
            launching,
            stream,
            replays_on,
            region,
            done: Event::new(EventFlags::default()),
            rehearsal: RefCell::new(None),
            load: RefCell::new(None),
        }
    }

    /// Copies these graphs' axis splits onto `target`'s profile and preparing meta contexts.
    fn apply_splits(&self, target: &Self) -> Result<()> {
        let splits = self.splits()?;
        target.profile.set_axes(splits.clone())?;
        target.preparing.set_axes(splits)?;
        Ok(())
    }

    /// Refreshes `executable` before replay and records first-instantiation time and memory cost.
    fn refresh_executable(
        device: platform::DeviceId,
        executable: &mut Executable,
        costs: &mut Costs,
    ) -> Result<()> {
        let first = executable.renewed().is_none();
        let free = match first {
            true => device.memory_info()?.free,
            false => 0,
        };
        let began = Instant::now();
        if executable.refresh()? && first {
            costs.instantiate = began.elapsed();
            costs.bytes = free.saturating_sub(device.memory_info()?.free);
        }
        Ok(())
    }

    /// Counts an eager forward's non-break profiled launches into `state`.
    fn record_eager_forward(state: &mut State, bucket: &Bucket) {
        let launched = state.profiles.get(bucket).map_or(0, |table| {
            table
                .iter()
                .filter(|(operator, _, _)| *operator != BREAK)
                .count() as u64
        });
        state.launches += launched;
        state.eager += 1;
        *state.pending.entry((bucket.clone(), None)).or_default() += 1;
    }

    /// Transfers settled serving counters and shadow comparison state from `from` into `self`.
    fn transfer_runtime_state(&self, from: &Self) {
        if let (Some(cuda), Some(held)) = (&self.device, &from.device) {
            let counters = held.load.borrow_mut().take();
            *cuda.load.borrow_mut() = counters;
        }
        let mut held = from.state.borrow_mut();
        held.settle();
        let mut state = self.state.borrow_mut();
        state.shadow = held.shadow.take();
        state.uses = std::mem::take(&mut held.uses);
        state.kernels = std::mem::take(&mut held.kernels);
        state.launches = held.launches;
        state.replays = held.replays;
        state.eager = held.eager;
    }

    /// Validates that an input tensor of `shape` and `dtype` fits aligned within `self.inputs`.
    fn validate_input_range(&self, offset: u64, shape: &Shape, dtype: DType) -> Result<u64> {
        let element = ops::abi::bytes(dtype).ok_or_else(|| {
            Error::Invalid(format!(
                "an input tensor of {} elements has no whole-byte layout",
                ops::abi::name(dtype)
            ))
        })?;
        let bytes = shape.elem_count() as u64 * element;
        if !offset.is_multiple_of(ALIGNMENT) || offset + bytes > self.inputs {
            return Err(Error::Invalid(format!(
                "an input tensor of {bytes} bytes at offset {offset} is unaligned or lies \
                 outside the {} bytes of input tensors",
                self.inputs
            )));
        }
        Ok(bytes)
    }

    /// Examines `bucket` for generation `next` beside `serving`, the generation whose graph of
    /// the bucket has the launch table `held` (`None` for a bucket with no graph yet, at
    /// warm-up, which `serving` is then `None` for): a profile run of the forward, which also
    /// states its launches for the capture's check. Returns whether the bucket is captured under
    /// `next`'s kernels and whether a rehearsal ([`Graphs::rehearse`]) precedes the capture.
    ///
    /// The bucket is captured when it has no graph, its launch table changed, a launch's kernel
    /// is another in `next`, or `next` places other probe points. It is rehearsed first
    /// when it launches a native kernel whose first use at the bucket's shapes a capture cannot
    /// record: one `serving` does not hold under the same key, and any native kernel of a bucket
    /// with no graph yet or whose launch table changed, since a native entry chooses its algorithm
    /// (a cuBLASLt matmul's, with its workspace) for each shape at that shape's first run, and a
    /// generation's new bucket, such as one an update adds, runs shapes no serving bucket ran.
    ///
    /// # Errors
    ///
    /// A profile run that fails, a launch `next` holds no kernel for (on graphs that hold no
    /// device, one the serving generation holds a kernel for), or a forward whose peak the
    /// runner's region cannot hold.
    pub fn examine(
        &self,
        runner: &dyn Forward,
        bucket: &Bucket,
        held: Option<&[(Cow<'static, str>, String, String)]>,
        serving: Option<&Generation>,
        next: &Generation,
    ) -> Result<(bool, bool)> {
        let profiled = self.profile(runner, bucket)?;
        self.verify_generation_launches(bucket, &profiled, serving, next)?;

        // The new generation's forward allocates in the runner's region as the serving one does.
        if let Some(cuda) = &self.device
            && self.peak() > cuda.region.bytes() as u64
        {
            return Err(Error::Resource(
                "a forward of the generation needs more than the runner's region holds",
            ));
        }

        let capture = needs_generation_capture(&profiled, held, serving, next);
        let rehearse = capture && needs_generation_rehearsal(&profiled, held, serving, next);
        Ok((capture, rehearse))
    }

    /// Checks that `next` supplies every kernel `bucket` launches on this device (or every kernel
    /// `serving` held for graphs without a device).
    fn verify_generation_launches(
        &self,
        bucket: &Bucket,
        profiled: &Table,
        serving: Option<&Generation>,
        next: &Generation,
    ) -> Result<()> {
        for (operator, key, _) in profiled {
            let launched = self.device.is_some()
                || serving.is_some_and(|serving| serving.contains(operator, key));
            if operator.as_ref() != BREAK && launched && !next.contains(operator, key) {
                return Err(Error::Interface(format!(
                    "generation {} holds no kernel of `{operator}` for `{key}`, which bucket \
                     {bucket} launches",
                    next.number()
                )));
            }
        }
        Ok(())
    }

    /// Rehearses `bucket` under `kernels`: its forward runs eagerly once over idle inputs
    /// ([`Forward::idle_inputs`]), on the runner's stream between its replays and in these
    /// graphs' own device memory, under a rehearsal context that issues no collective and no
    /// expert exchange. A kernel whose first use is host work a capture cannot record does that
    /// work here. Returns once the stream ran the forward. Graphs that hold no device run
    /// nothing.
    ///
    /// The memory is a region as large as the runner's. Beside a serving generation (`alone`
    /// false) it is an allocation of its own, made at the first rehearsal and kept for the next
    /// ones until [`Graphs::release_rehearsal`], so a rehearsal writes no tensor a replay reads.
    /// At warm-up (`alone`), when nothing replays on the device, it is the runner's own region:
    /// the warm-up's growth beside the storage the quota holds is then the graphs' executables and
    /// the libraries' state alone, and no second region as large as the runner's lies outside the
    /// quota. It is zeroed before each rehearsal, so a value a collective would have written reads
    /// as zero, which every index a kernel reads keeps within its bounds.
    ///
    /// # Errors
    ///
    /// When the memory cannot be allocated, the forward fails, or the driver refuses a copy or
    /// the wait.
    pub fn rehearse(
        &self,
        runner: &dyn Forward,
        bucket: &Bucket,
        kernels: &Arc<Generation>,
        alone: bool,
    ) -> Result<()> {
        let Some(cuda) = &self.device else {
            return Ok(());
        };

        let (memory, bytes) = acquire_rehearsal_memory(cuda, alone)?;
        let region = DeviceRange::new(platform::DevicePtr::from_address(memory), bytes);
        let (base, allocator) = split_region(region, self.inputs)?;
        self.inputs_at.set(base);

        // SAFETY: the range is the allocation these graphs hold, which nothing else addresses, or
        // at warm-up the runner's region, which nothing replays from until the warm-up ends.
        unsafe { platform::memset_d8(memory, 0, bytes, &cuda.stream) }?;

        let slot = self.fill_slot(|columns| runner.idle_inputs(bucket, columns))?;
        self.with_buffer(|buffer| buffer.issue(slot, &cuda.stream, base, self.inputs, &[]))?;

        let rehearsal = cuda.launching.rehearsal(cuda.stream.clone(), allocator)?;
        rehearsal.set_kernels(Arc::clone(kernels));
        self.lend_values(&rehearsal, slot)?;

        let rehearsed = {
            let _guard = rehearsal.enter();
            runner.forward(bucket)
        };

        // The forward's copies read the slot, and its kernels the memory: both are free once the
        // stream ran what the forward issued, whether it ran to its end or not. Preserve any
        // forward failure ahead of follow-on cleanup errors on a poisoned CUDA context.
        let released = self.with_buffer(|buffer| buffer.release(slot, &cuda.stream));
        let recorded = cuda.done.record(&cuda.stream);
        let synced = cuda.done.synchronize();
        rehearsed?;
        released?;
        recorded?;
        synced?;
        Ok(())
    }

    /// Releases the memory of the rehearsals, once the generation they served is captured.
    pub fn release_rehearsal(&self) {
        if let Some(cuda) = &self.device {
            cuda.rehearsal.borrow_mut().take();
        }
    }

    /// Captures `bucket`'s forward under `kernels` on these graphs' stream and instantiates it,
    /// checking the capture against the profile run ([`Graphs::examine`]) and against the
    /// forward of `prepare_inputs`. Nothing runs: the graph is replayed by the runner's graphs
    /// once installed ([`Graphs::install`]).
    ///
    /// Graphs that hold no device record the launch table and the input copies of a meta
    /// forward and no executable.
    ///
    /// # Errors
    ///
    /// When the forward fails, when the capture's launches are not the profile run's, when the
    /// forward of `prepare_inputs` would not write its host values where the capture's input
    /// copies read them, or when the driver refuses the capture or the instantiation.
    pub fn capture(
        &self,
        runner: &dyn Forward,
        bucket: &Bucket,
        kernels: &Arc<Generation>,
    ) -> Result<Graph> {
        // A bucket captured without a profile run is profiled here: its keys and peaks are
        // then known, and the capture is checked against them like any other.
        if !self.state.borrow().profiles.contains_key(bucket) {
            self.profile(runner, bucket)?;
        }

        let slot = self.fill_slot(|columns| runner.idle_inputs(bucket, columns))?;
        self.lend_values(&self.preparing, slot)?;
        let (_, prepared, _) = self.meta_forward(&self.preparing, runner, bucket)?;

        let Some(cuda) = &self.device else {
            let (table, copies, _) = self.meta_forward(&self.preparing, runner, bucket)?;
            self.check_profile(bucket, &table)?;

            return Ok(Graph {
                table,
                copies,
                outputs: Vec::new(),
                kernels: Arc::clone(kernels),
                executable: None,
                costs: Costs::default(),
            });
        };

        self.capture_cuda(cuda, runner, bucket, kernels, slot, &prepared)
    }

    /// Records `bucket`'s CUDA graph on `cuda`'s capturing stream and verifies it against the
    /// profile run and meta-prepared host-to-device input copies.
    fn capture_cuda(
        &self,
        cuda: &Cuda,
        runner: &dyn Forward,
        bucket: &Bucket,
        kernels: &Arc<Generation>,
        slot: usize,
        prepared: &Copies,
    ) -> Result<Graph> {
        cuda.launching.set_kernels(Arc::clone(kernels));
        self.lend_values(&cuda.launching, slot)?;
        cuda.launching.reset();
        cuda.launching.record_launches();

        // The device's backend records the forward's launches on the capturing stream, the
        // launching context's, and takes its graph breaks.
        let backend = backend(&cuda.stream)?;
        let began = Instant::now();
        let captured = {
            let _guard = cuda.launching.enter();
            capture::capture(&*backend, || {
                // A captured forward carries the range markers of the modules it enters and the
                // probes of the kernels its generation places, which every replay then runs; the
                // process's markers are a profiler only while the stream captures.
                cuda.launching
                    .set_profiler(crate::profiling::markers::profiler(
                        &cuda.stream,
                        &cuda.replays_on,
                        kernels.number(),
                    ));
                runner.forward(bucket)
            })
        };
        let capture = began.elapsed();
        cuda.launching.set_profiler(None);

        let (table, _) = shadowed(cuda.launching.take_launches());
        let copies = cuda.launching.take_input_copies();
        let (recording, outputs) = captured?;

        self.check_profile(bucket, &table)?;
        check_prepared_copies(bucket, prepared, &copies)?;

        // The recording is instantiated at the bucket's first replay ([`Graphs::replay`]), which
        // states the instantiation's costs.
        let executable = Executable::new(recording, kernels_of(kernels, &table)?);
        let costs = Costs {
            capture,
            instantiate: Duration::ZERO,
            bytes: 0,
            segments: executable.segments(),
            kernel_nodes: executable.kernel_nodes(),
        };
        Ok(Graph {
            table,
            copies,
            outputs,
            kernels: Arc::clone(kernels),
            executable: Some(executable),
            costs,
        })
    }

    /// Begins preparing `next` beside the serving generation and returns the captured buckets
    /// it examines, the most replayed first and otherwise in `runner`'s capture order. The
    /// capture thread examines and, where it needs, captures each, and the worker installs the
    /// results ([`Graphs::install`]). Beginning runs no forward.
    ///
    /// # Errors
    ///
    /// When an update is already in flight, or `next` is the serving generation's number.
    pub fn prepare(&self, runner: &dyn Forward, next: Arc<Generation>) -> Result<Vec<Bucket>> {
        let mut state = self.state.borrow_mut();
        check_steady_for_next(&state, &next)?;

        let mut order: Vec<Bucket> = runner
            .buckets()
            .into_iter()
            .filter(|bucket| state.served(bucket).is_some())
            .collect();
        // A stable sort keeps the capture order among buckets of as many replays.
        order.sort_by_key(|bucket| std::cmp::Reverse(state.uses.get(bucket).copied().unwrap_or(0)));

        state.uncompared.clear();
        state.update = Update::Preparing {
            next,
            pending: order.iter().cloned().collect(),
            switched: BTreeSet::new(),
        };
        Ok(order)
    }

    /// Runs the step [`Graphs::prepare_inputs`] prepared for `bucket` as a paired forward of
    /// the functions at the paths `changed`: `forward`, the serving shape computing with the
    /// prepared model, runs eagerly under the generation being prepared, and each call of a
    /// changed function is computed by both sides over the same inputs, the reference writing the
    /// tensors the forward goes on with, and compared within `tolerance` ([`ops::comparison`]).
    /// Returns the calls compared and the largest difference among them; `None` for a step
    /// prepared without paired inputs, which is reported uncompared.
    ///
    /// # Errors
    ///
    /// When no generation is being prepared, no step was prepared for `bucket`, these graphs
    /// hold no device or shadow region, the forward fails, or a call differs beyond `tolerance`.
    pub(crate) fn compare(
        &self,
        forward: &dyn Forward,
        bucket: &Bucket,
        (changed, tolerance): (&[String], f32),
    ) -> Result<Option<(usize, f32)>> {
        let (slot, copy_bytes) = match self.take_step(bucket)? {
            Prepared::Inputs(_, slot, _, copy_bytes) => (slot, copy_bytes),
            Prepared::Unpaired(_, reason) => {
                self.state.borrow_mut().uncompared.push(format!(
                    "the changed functions in bucket {bucket}: {reason}"
                ));
                return Ok(None);
            }
        };
        let cuda = self.cuda()?;
        let (serving, next, comparison) = {
            let state = self.state.borrow();
            let Update::Preparing { next, .. } = &state.update else {
                return Err(Error::State("no generation is being prepared"));
            };
            let comparison = state
                .shadow
                .clone()
                .ok_or(Error::State("the graphs were given no shadow region"))?;
            (Arc::clone(&state.serving), Arc::clone(next), comparison)
        };
        ops::comparison::lock(&comparison).begin(changed.to_vec(), tolerance);

        self.with_buffer(|buffer| {
            buffer.issue(slot, &cuda.stream, self.inputs_at.get(), copy_bytes, &[])
        })?;
        self.lend_values(&cuda.launching, slot)?;

        // A paired forward runs a batch the runner served already, so it counts no expert's
        // tokens again.
        let load = cuda.launching.expert_load();
        cuda.launching.set_expert_load(None);
        cuda.launching.set_kernels(next);
        cuda.launching.set_comparison(Some(Arc::clone(&comparison)));
        cuda.launching.reset();
        let outputs = {
            let _guard = cuda.launching.enter();
            forward.forward(bucket)
        };
        cuda.launching.set_comparison(None);
        cuda.launching.set_kernels(serving);
        cuda.launching.set_expert_load(load);

        self.with_buffer(|buffer| buffer.release(slot, &cuda.stream))?;
        cuda.done.record(&cuda.stream)?;
        outputs?;
        let compared = ops::comparison::lock(&comparison).finish()?;
        Ok(Some(compared))
    }

    /// What the step of `bucket` chooses over the prepared inputs when each side of an update
    /// computes it whole (`specs/design.md` §5.4, §9): the reference `reference` with the kernels
    /// `kernels.0` and the candidate `candidate` with `kernels.1`. While a generation is
    /// prepared, the reference is a paired forward of the serving model with the serving
    /// generation's kernels and the candidate one of the prepared model (the serving one when the
    /// generation changes no model) with the prepared generation's; while one is on trial, the
    /// reference is a forward of the kept model (the serving one when the generation changed no
    /// model) with the kept generation's kernels and the candidate one of the serving model with
    /// the serving generation's. A kernel a deployment's module registers belongs to its model,
    /// so each side runs its own model's forward. `read` takes a forward's chosen tokens and its
    /// most likely tokens at each position from its outputs. Returns `(candidate, reference)`,
    /// or `None` when the step has no paired inputs or the runner chooses no token.
    ///
    /// # Errors
    ///
    /// When a forward fails, or the device cannot be read.
    pub(crate) fn agreement(
        &self,
        (reference, candidate): (&dyn Forward, &dyn Forward),
        kernels: (Arc<Generation>, Arc<Generation>),
        bucket: &Bucket,
        read: &Read<'_>,
    ) -> Result<Option<(Chosen, Chosen)>> {
        let (slot, copy_bytes) = match self.take_step(bucket)? {
            Prepared::Inputs(_, slot, _, copy_bytes) => (slot, copy_bytes),
            Prepared::Unpaired(..) => return Ok(None),
        };
        let cuda = self.cuda()?;
        let serving = Arc::clone(&self.state.borrow().serving);

        // The reference first, then the candidate, each over the same inputs issued again: a
        // paired forward writes nothing the other side reads, so the second reads what the
        // first read.
        let mut chosen = Vec::with_capacity(2);
        for (forward, kernels) in [(reference, kernels.0), (candidate, kernels.1)] {
            chosen.push(self.run_agreement_side(
                cuda, slot, copy_bytes, forward, kernels, &serving, bucket, read,
            )?);
        }
        self.with_buffer(|buffer| buffer.release(slot, &cuda.stream))?;
        cuda.done.record(&cuda.stream)?;

        match (chosen.pop().flatten(), chosen.pop().flatten()) {
            (Some(candidate), Some(reference)) => Ok(Some((candidate, reference))),
            _ => Ok(None),
        }
    }

    /// Runs one side of a paired agreement forward over `slot` and reads its chosen tokens.
    #[expect(
        clippy::too_many_arguments,
        reason = "internal helper splitting agreement side execution"
    )]
    fn run_agreement_side(
        &self,
        cuda: &Cuda,
        slot: usize,
        copy_bytes: u64,
        forward: &dyn Forward,
        kernels: Arc<Generation>,
        serving: &Arc<Generation>,
        bucket: &Bucket,
        read: &Read<'_>,
    ) -> Result<Option<Chosen>> {
        self.with_buffer(|buffer| {
            buffer.issue(slot, &cuda.stream, self.inputs_at.get(), copy_bytes, &[])
        })?;
        self.lend_values(&cuda.launching, slot)?;
        let load = cuda.launching.expert_load();
        cuda.launching.set_expert_load(None);
        cuda.launching.set_kernels(kernels);
        cuda.launching.reset();
        // The side's choices are read on the host under the same context, once the stream
        // passed the forward: the other side's forward reuses the outputs' memory.
        let side = {
            let _guard = cuda.launching.enter();
            forward.forward(bucket).and_then(|outputs| {
                cuda.stream.synchronize()?;
                match read(&outputs) {
                    Some((tokens, candidates)) => Ok(Some(Chosen {
                        tokens: host_tokens(&tokens)?,
                        candidates: candidates
                            .map(|top| host_rows(&top))
                            .transpose()?
                            .unwrap_or_default(),
                    })),
                    None => Ok(None),
                }
            })
        };
        cuda.launching.set_kernels(Arc::clone(serving));
        cuda.launching.set_expert_load(load);
        side
    }

    // ---- What the public operations share ----

    /// The device side, or the refusal of graphs that hold none.
    fn cuda(&self) -> Result<&Cuda> {
        self.device
            .as_ref()
            .ok_or(Error::State("these graphs hold no device"))
    }

    /// Waits for the device to pass everything these graphs issued, before graphs are released.
    fn settle(&self) -> Result<()> {
        match &self.device {
            Some(cuda) => Ok(cuda.done.synchronize()?),
            None => Ok(()),
        }
    }

    /// Runs `bucket`'s forward under the meta context `context` from an empty allocator, and
    /// returns its launch table, its input copies and the most one paired call of it carves
    /// ([`shadowed`]).
    fn meta_forward(
        &self,
        context: &Context,
        runner: &dyn Forward,
        bucket: &Bucket,
    ) -> Result<(Table, Copies, u64)> {
        context.reset();
        context.record_launches();

        let forward = {
            let _guard = context.enter();
            runner.forward(bucket)
        };

        let (table, shadow) = shadowed(context.take_launches());
        let copies = context.take_input_copies();
        forward?;
        Ok((table, copies, shadow))
    }

    /// Runs `operation` on the input buffer, making a ring over ordinary host memory when the
    /// graphs hold none, or theirs has become too small for the profiled forwards: graphs that
    /// hold no device, and graphs beside a runner's, whose captures issue no copy.
    fn with_buffer<T>(&self, operation: impl FnOnce(&mut InputBuffer) -> Result<T>) -> Result<T> {
        let values = self.input_peak();
        let mut state = self.state.borrow_mut();

        let host = state
            .buffer
            .as_ref()
            .is_none_or(|buffer| buffer.is_host() && buffer.values_bytes() < values);
        if host {
            state.buffer = Some(InputBuffer::host(self.inputs, values, self.slots)?);
        }

        let buffer = state
            .buffer
            .as_mut()
            .ok_or(Error::State("the graphs hold no input buffer"))?;
        operation(buffer)
    }

    /// Takes the next slot of the input buffer and lets `fill` write the leading `bytes` of the
    /// runner's input tensors into it.
    fn fill_slot_sized(
        &self,
        bytes: u64,
        fill: impl FnOnce(&mut [u8]) -> Result<()>,
    ) -> Result<usize> {
        let len = bytes.min(self.inputs) as usize;

        self.with_buffer(|buffer| {
            let slot = buffer.acquire()?;
            fill(&mut buffer.columns_mut(slot)[..len])?;
            Ok(slot)
        })
    }

    /// Takes the next slot of the input buffer and lets `fill` write the columns of the
    /// runner's input tensors into it.
    fn fill_slot(&self, fill: impl FnOnce(&mut [u8]) -> Result<()>) -> Result<usize> {
        self.fill_slot_sized(self.inputs, fill)
    }

    /// Lends the values area of `slot` to `context` as its input buffer.
    fn lend_values(&self, context: &Context, slot: usize) -> Result<()> {
        let (base, bytes) = self.with_buffer(|buffer| Ok(buffer.values_ptr(slot)))?;

        // SAFETY: the area is `bytes` bytes of the ring's memory, which is replaced only by
        // `with_buffer`, before a slot is taken and lent again; nothing but the forwards of
        // this context writes it while the slot is taken, and the slot is taken again only once
        // the stream has passed the copies that read it.
        unsafe { context.set_input_buffer(base, bytes) };
        Ok(())
    }

    /// The slot holding the inputs prepared for `bucket`, which the caller now issues, the
    /// generation of the graph they were prepared for, and the leading column bytes to copy.
    fn take_prepared(&self, bucket: &Bucket) -> Result<(usize, Option<u64>, u64)> {
        match self.take_step(bucket)? {
            Prepared::Inputs(_, slot, generation, copy_bytes) => Ok((slot, generation, copy_bytes)),
            Prepared::Unpaired(..) => Err(Error::Invariant(format!(
                "bucket {bucket}'s step is a paired forward its runner prepared no inputs for"
            ))),
        }
    }

    /// The step prepared for `bucket`, which the caller now issues.
    fn take_step(&self, bucket: &Bucket) -> Result<Prepared> {
        match self.state.borrow_mut().prepared.take() {
            Some(step) if step.bucket() == bucket => Ok(step),
            Some(step) => Err(Error::Invariant(format!(
                "a step of bucket {} is prepared, and bucket {bucket} was issued",
                step.bucket()
            ))),
            None => Err(Error::State("no inputs are prepared for the step")),
        }
    }

    /// Refuses a capture whose launches are not the profile run's of the same bucket.
    fn check_profile(&self, bucket: &Bucket, table: &Table) -> Result<()> {
        let state = self.state.borrow();
        let Some(profiled) = state.profiles.get(bucket) else {
            return Ok(());
        };

        if same_launches(profiled, table) {
            return Ok(());
        }
        Err(Error::Invariant(format!(
            "the capture of bucket {bucket} launched {} kernels and its profile run stated {}, \
             or other keys: the kernels resolved from the profile run are not the capture's",
            table.len(),
            profiled.len()
        )))
    }
}

#[cfg(test)]
pub(crate) mod tests;
