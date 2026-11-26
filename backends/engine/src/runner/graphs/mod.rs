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
//!   device's memory is divided by. A rank's start runs it once, over graphs that hold no device,
//!   and the serving graphs and every forward instance beside them take its result
//!   ([`Profiles`], [`Graphs::adopt_profiles`]).
//! - **Rehearsal.** A kernel whose first use is host work a capture cannot record (a native
//!   entry that builds its runner, allocates its workspace or tunes its tactics on first use) is
//!   first used by a rehearsal ([`Graphs::rehearse`]), once per kernel on a device: a bucket is
//!   rehearsed only when it launches a native kernel no earlier rehearsal of the device ran
//!   ([`Graphs::first_uses`]). The forward runs eagerly over idle inputs, under a
//!   rehearsal context ([`ops::Context::rehearsal`]), in device memory of its own, so it writes no
//!   tensor a serving forward reads and meets no other rank. Its kernels are ordered on the
//!   runner's stream, between the serving replays: a native library may keep scratch of its own
//!   (the workspace of the MXFP8 block products, `mxfp8_gemm.cu`) that the graphs which call the
//!   same library use as well, and a rehearsal running beside a replay on another stream writes
//!   it while the replay reads it.
//! - **Capture.** The forward is captured on a stream beside the serving one
//!   ([`Graphs::capture`]), with its launch table, the fingerprint of each launch, its input
//!   copies and its output tensors, in one forward of the bucket, and instantiated at its first
//!   replay. A capture launches nothing: it only records, so it runs while the runner serves.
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
//! whose input tensors and allocator region are a device allocation as large as the runner's
//! region, made once and shared by every rehearsal's graphs of the runner: the rehearsal region
//! of the standing update room, so no generation allocates or releases it beside the serving
//! graphs.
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
//! ([`Graphs::compare_detached`]): every call of a changed function is computed by both sides on the same
//! inputs, compared within the update's tolerance.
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
pub(crate) use self::update::input_bound;
pub(crate) use self::update::{Chosen, RetargetPlan, Retargeted};
use self::update::{
    Cuda, Prepared, Read, State, backend, begin_preparing, bracket, check_prepared_copies,
    check_steady_for_next, first_uses, host_rows, host_tokens, needs_generation_capture,
    same_launches, shadowed, split_region,
};
pub use self::update::{Graph, Launches};

use std::borrow::Cow;
use std::cell::{Cell, RefCell};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;
use std::time::{Duration, Instant};

use ops::Generation;
use ops::allocator::ALIGNMENT;
use ops::breaks::BREAK;
use ops::{Context, ContextGuard};
use platform::{DeviceRange, Event, EventFlags, Stream};
use proto::report::KernelLaunch;
use tensor::{DType, Device, Shape, Tensor};

use self::capture::{Executable, kernels_of};
use self::input_buffer::InputBuffer;
use crate::error::{Error, Result};
use crate::runner::buckets::Bucket;

/// A launch table: `(operator, key, module path)` per launch, in launch order.
pub(crate) type Table = Vec<(Cow<'static, str>, String, String)>;

/// A launch table as a context records it (`ops::Context::record_launches`): each launch with
/// the bytes the shadow outputs of a compared call of it take from a shadow region (`ops::call`)
/// and its fingerprint (`ops::fingerprint`).
type Recorded = Vec<(Cow<'static, str>, String, String, u64, u64)>;

/// Input copies: `(offset in a slot's values, device address, bytes)` per copy, in the order the
/// forward makes them.
type Copies = Vec<(u64, u64, u64)>;

/// What a profile run found of each bucket it ran ([`Graphs::profile_run`]): its launch table,
/// the launch table of its paired forwards ([`Forward::paired_forwards`]), the most one paired
/// call of it carves from a shadow region, and the values area its input copies take, with the
/// furthest byte of the allocator's region and of the input buffer any of its forwards reached. A rank's start runs one profile pass, over graphs that hold no device,
/// its buckets shared among instances of the runner ([`Graphs::profile_buckets`]); the serving
/// graphs of its runners take its result ([`Graphs::adopt_profiles`]) instead of profiling
/// again, and every forward instance beside them reads it ([`Graphs::beside`],
/// [`Graphs::rehearsal`]).
#[derive(Clone, Debug, Default)]
pub struct Profiles {
    tables: std::collections::HashMap<Bucket, Table>,
    paired: std::collections::HashMap<Bucket, Table>,
    written_layouts: std::collections::HashSet<(DType, usize)>,
    shadows: std::collections::HashMap<Bucket, u64>,
    inputs: std::collections::HashMap<Bucket, u64>,
    /// The furthest byte of the allocator's region a profiled forward reached.
    peak: u64,
    /// The furthest byte of the input buffer a profiled forward reached.
    input_peak: u64,
}

/// The device's native kernels whose first use ran ([`Graphs::rehearse`]), keyed by the image's
/// address: a native entry's first use on a device (such as creating its cuBLASLt handle, or
/// building a trtllm-gen runner) is host work a capture cannot record, and
/// happens once per native image on a device, whichever bucket launches it first. The weak
/// reference keeps the address of an image the process released from naming another, and states
/// that it was released.
pub type FirstUses = std::collections::HashMap<usize, std::sync::Weak<ops::Image>>;

/// The axes of a forward's partition as [`Graphs::set_axes`] takes them: per axis its group and
/// this rank's place in it.
type Axes = Vec<ops::Member>;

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

    /// Computes, under the context installed on the thread, every paired forward of `bucket`
    /// a generation's shadow pass may run (`Runner::prepare_shadow_inputs`), over the runner's
    /// input tensors as they stand, and discards the outputs. A paired forward may launch
    /// kernels the bucket's step does not, such as the copy of each row's live recurrent state
    /// into the block it advances in its place; a profile run records these launches beside the
    /// step's ([`Graphs::keys`]), so every generation loads the modules its shadow pass
    /// launches. Like [`Forward::forward`], its launches follow from the bucket alone.
    ///
    /// Returns whether it computed one. The default computes none (`false`): the runner's
    /// paired forward of a bucket is its step's forward.
    ///
    /// # Errors
    ///
    /// What [`Forward::forward`] refuses.
    fn paired_forwards(&self, bucket: &Bucket) -> Result<bool> {
        let _ = bucket;
        Ok(false)
    }

    /// The graphs the forward computes under, given back once the forward is no longer needed: a
    /// paired forward's instance returns the graphs beside the runner's it was made over to the
    /// worker's free list of them (`Runner::reference`). `None` for a forward whose graphs are not
    /// reused.
    fn into_graphs(self: Box<Self>) -> Option<Graphs> {
        None
    }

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
    /// The device bytes the instantiation took, as the device's free memory fell across the
    /// bucket's first instantiation in the process (zero when it took no new 2 MiB chunk of the
    /// driver's), or the figure of the bucket's graph a recaptured graph replaces
    /// ([`Graph::instantiate`]); `None` while no instantiation of the bucket was measured, and
    /// for graphs that hold no device.
    pub bytes: Option<u64>,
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
    /// The slots the input buffer starts with.
    slots: usize,
    /// Whether these are a rehearsal's graphs ([`Graphs::rehearsal`]).
    rehearses: bool,
    /// The device address of the runner's input tensors: the start of the runner's region, and
    /// for a rehearsal's graphs the start of the rehearsal's memory while it rehearses.
    inputs_at: Cell<u64>,
    /// Optional local-group spin barrier aligning TP ranks immediately before `cuGraphLaunch`.
    launch_barrier: RefCell<Option<Arc<LaunchBarrier>>>,
    /// The page-locked buffer eager forwards stage their host values through
    /// ([`Graphs::run_eager`]): allocated by the first forward that stages and kept for the
    /// later ones, so serving allocates no page-locked memory a call.
    eager_staging: RefCell<Option<platform::PinnedBuffer>>,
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
            eager_staging: RefCell::new(None),
            state: RefCell::new(State::new(kernels, None)),
        }
    }

    /// Graphs that capture and replay on `stream` with `kernels`.
    ///
    /// `region` is the runner's region of device memory, at least [`Graphs::peak`] bytes of a
    /// profile run of the same runner: its start holds the `inputs` bytes of the runner's input
    /// tensors and the rest is the allocator's. `values` is the profile run's
    /// [`Graphs::input_peak`], the bytes of host values one replay copies, and `slots` the slots
    /// its input buffer starts with, which takes one more whenever every slot is still read by a
    /// replay's copies in flight.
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
            eager_staging: RefCell::new(None),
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
            graphs.adopt_profiles(&self.profiles());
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
            eager_staging: RefCell::new(None),
            state: RefCell::new(State::new(kernels, None)),
        };
        self.apply_splits(&graphs)?;
        // A capture beside these graphs is checked against the launches their profile states.
        graphs.adopt_profiles(&self.profiles());
        Ok(graphs)
    }

    /// Graphs of a rehearsal, for the rehearsal instance of the runner's forward
    /// (`Runner::capturer`): their input tensors and allocator region are a device allocation as
    /// large as the runner's region, which the first rehearsal's graphs of these graphs make and
    /// every later one shares, held for as long as any of them (the rehearsal region of the
    /// standing update room, `docs/configuration.md`), and each rehearsal runs under a rehearsal
    /// context
    /// ([`ops::Context::rehearsal`]) on the runner's stream, between its replays (module
    /// documentation). Graphs that hold no device give graphs that hold none, whose rehearsals
    /// run nothing.
    ///
    /// # Errors
    ///
    /// When the stream, a group's side stream, the page-locked input buffer or the rehearsal's
    /// device memory cannot be created.
    pub fn rehearsal(&self) -> Result<Self> {
        let Some(cuda) = &self.device else {
            return self.beside();
        };

        let state = self.state.borrow();
        let kernels = Arc::clone(&state.serving);
        let values = self.input_peak();
        let stream = cuda.stream.clone();
        let buffer = InputBuffer::pinned(cuda.stream.device(), self.inputs, values, 1)?;

        let memory = self.rehearsal_region()?;
        let rehearsing = Self::build_cuda(
            cuda.launching.beside(stream.clone())?,
            stream,
            cuda.replays_on.clone(),
            cuda.region,
        );
        *rehearsing.rehearsal.borrow_mut() = Some(memory);
        let graphs = Self {
            device: Some(rehearsing),
            profile: Context::meta(None),
            preparing: Context::meta(None),
            inputs: self.inputs,
            slots: 1,
            rehearses: true,
            // No input tensor of a rehearsal's forward lies anywhere until it rehearses.
            inputs_at: Cell::new(0),
            launch_barrier: RefCell::new(None),
            eager_staging: RefCell::new(None),
            state: RefCell::new(State::new(kernels, Some(buffer))),
        };
        self.apply_splits(&graphs)?;
        // A rehearsal's input values are bounded by the profiled forwards' ([`Graphs::input_peak`]).
        graphs.adopt_profiles(&self.profiles());
        Ok(graphs)
    }

    /// The runner's rehearsal region (`update::RehearsalRegion`): made once, by the first
    /// rehearsal's or detached graphs of these graphs (the worker's, before its warm-up), and
    /// shared by every later one, so no generation allocates or releases it beside the serving
    /// graphs (the standing update room's rehearsal region, `docs/configuration.md`).
    ///
    /// # Errors
    ///
    /// Graphs that hold no device, or memory that cannot be allocated.
    fn rehearsal_region(&self) -> Result<Arc<update::RehearsalRegion>> {
        let cuda = self.cuda()?;
        let mut held = cuda.rehearsal.borrow_mut();
        if let Some(region) = held.as_ref() {
            return Ok(Arc::clone(region));
        }

        let region = Arc::new(update::RehearsalRegion::new(
            cuda.stream.device(),
            cuda.region.bytes(),
        )?);
        *held = Some(Arc::clone(&region));
        Ok(region)
    }

    /// Graphs of the runner's detached paired forwards (`docs/architecture.md`, generations):
    /// their input tensors and allocations lie in the runner's rehearsal region
    /// ([`update::RehearsalRegion`]), their forwards launch through a context apart from the
    /// runner's (`ops::Context::apart`), on a stream of their own and through groups over
    /// communicators of their own, and they hold an input buffer of one slot. A paired forward
    /// computed under them ([`Graphs::compare_detached`]) therefore writes nothing a serving
    /// step reads or writes, and its launches and collectives never interleave with the
    /// serving forwards' on one stream or communicator. Graphs that hold no device give graphs
    /// that hold none.
    ///
    /// Every rank of a group makes them at the same point of its start, in the order of its
    /// runners: the communicators of their groups are split from the runner's, which every
    /// member of each group takes part in.
    ///
    /// # Errors
    ///
    /// When the stream, the input buffer, a group's communicator or the rehearsal region cannot
    /// be made.
    pub fn detached(&self) -> Result<Self> {
        let Some(cuda) = &self.device else {
            return self.beside();
        };

        let kernels = Arc::clone(&self.state.borrow().serving);
        let memory = self.rehearsal_region()?;
        let range = memory.range();
        let (base, allocator) = split_region(range, self.inputs)?;
        let stream = Stream::new(cuda.stream.device())?;
        let buffer = InputBuffer::pinned(stream.device(), self.inputs, self.input_peak(), 1)?;

        let apart = Self::build_cuda(
            cuda.launching.apart(stream.clone(), allocator)?,
            stream.clone(),
            stream,
            range,
        );
        *apart.rehearsal.borrow_mut() = Some(memory);
        let graphs = Self {
            device: Some(apart),
            profile: Context::meta(None),
            preparing: Context::meta(Some(allocator)),
            inputs: self.inputs,
            slots: 1,
            rehearses: false,
            inputs_at: Cell::new(base),
            launch_barrier: RefCell::new(None),
            eager_staging: RefCell::new(None),
            state: RefCell::new(State::new(kernels, Some(buffer))),
        };
        self.apply_splits(&graphs)?;
        graphs.adopt_profiles(&self.profiles());
        Ok(graphs)
    }

    /// The comparison of these graphs' paired forwards (`Graphs::set_shadow`); `None` for
    /// graphs given no shadow region.
    pub(crate) fn comparison(&self) -> Option<Arc<std::sync::Mutex<ops::Comparison>>> {
        self.state.borrow().shadow.clone()
    }

    /// Records an event on these graphs' stream, behind everything issued on it so far, and
    /// returns it; `None` for graphs that hold no device.
    ///
    /// # Errors
    ///
    /// When the driver refuses the record.
    pub(crate) fn mark(&self) -> Result<Option<Event>> {
        let Some(cuda) = &self.device else {
            return Ok(None);
        };
        let event = Event::new(EventFlags::default());
        event.record(&cuda.stream)?;
        Ok(Some(event))
    }

    /// Runs `launch` under the launching context of these graphs with `kernels` installed, on
    /// the runner's stream, behind everything issued on it: what a paired forward's snapshot
    /// issues before the forward is handed off (`Runner::snapshot_shadow`). The context's
    /// kernels are the serving generation's again afterwards.
    ///
    /// # Errors
    ///
    /// Graphs that hold no device, or what `launch` fails with.
    /// Issues `launch` as [`Graphs::launch`] does under the serving generation's kernels: base
    /// work on the runner's stream that no generation's comparison reads, such as the copy of
    /// the state a snapshot takes for a detached paired forward. Its calls are outside any
    /// comparison, so they carve no shadow output.
    ///
    /// # Errors
    ///
    /// As [`Graphs::launch`].
    pub(crate) fn launch_serving<T>(&self, launch: impl FnOnce() -> Result<T>) -> Result<T> {
        let serving = Arc::clone(&self.state.borrow().serving);
        ops::comparison::without_comparison(|| self.launch(&serving, launch))
    }

    pub(crate) fn launch<T>(
        &self,
        kernels: &Arc<Generation>,
        launch: impl FnOnce() -> Result<T>,
    ) -> Result<T> {
        let cuda = self.cuda()?;
        let serving = Arc::clone(&self.state.borrow().serving);
        cuda.launching.set_kernels(Arc::clone(kernels));
        let launched = {
            let _guard = cuda.launching.enter();
            launch()
        };
        cuda.launching.set_kernels(serving);
        launched
    }

    /// Graphs of another shape of the runner, in these graphs' place (`Runner::reshape`): a
    /// kernel generation that captures the runner's graphs for other buckets or candidates lays
    /// its input tensors and its allocations out otherwise. Their forwards issue on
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
            // A rehearsal's graphs stage through a buffer of their own, made when they first
            // stage, rather than the serving graphs' buffer a serving call may be using.
            eager_staging: RefCell::new(None),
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

    /// Brackets a multi-graph step (such as a forward followed by another graph on its stream)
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
    /// ([`Forward::eager_buckets`]), and its paired forwards ([`Forward::paired_forwards`]),
    /// under the meta context and keeps each bucket's launch table, its paired forwards' and the
    /// most one paired call of it carves from a shadow region.
    ///
    /// # Errors
    ///
    /// What a forward refuses.
    pub fn profile_run(&self, runner: &dyn Forward) -> Result<()> {
        let buckets: Vec<Bucket> = runner
            .buckets()
            .into_iter()
            .chain(runner.eager_buckets())
            .collect();
        self.profile_buckets(runner, &buckets)
    }

    /// The profile run of `buckets` alone, some of what `runner` states: a share of a profile
    /// pass that instances of one runner, each over graphs of its own, run at once, whose results
    /// one of them takes from the others ([`Graphs::adopt_profiles`]).
    ///
    /// # Errors
    ///
    /// What a forward refuses.
    pub fn profile_buckets(&self, runner: &dyn Forward, buckets: &[Bucket]) -> Result<()> {
        for bucket in buckets {
            self.profile(runner, bucket)?;
        }
        Ok(())
    }

    /// Profiles `bucket`: its forward and its paired forwards under the meta profile context,
    /// whose launch tables and largest paired call ([`shadowed`]) these graphs keep. The tensors
    /// either writes are the ones a shadow pass compares, so both state the layouts of the
    /// differences it computes ([`Graphs::written_layouts`]).
    fn profile(&self, runner: &dyn Forward, bucket: &Bucket) -> Result<Table> {
        let (table, _, copies, stepped) = self.meta_forward(&self.profile, runner, bucket, true)?;
        let mut written = self.profile.take_written_layouts();
        let (paired, shadow) = self.paired_launches(&self.profile, runner, bucket)?;
        let shadow = shadow.unwrap_or(stepped);
        written.extend(self.profile.take_written_layouts());

        self.keep_profile(bucket, &table, &copies, shadow);
        let mut state = self.state.borrow_mut();
        state.paired.insert(bucket.clone(), paired);
        state.written_layouts.extend(written);
        Ok(table)
    }

    /// The launch table of `bucket`'s paired forwards ([`Forward::paired_forwards`]) under
    /// `context`, a meta context, which records it, and the most one call of them a comparison
    /// carves ([`shadowed`]); `None` for that when the runner computes no paired forward of its
    /// own, whose paired forward of the bucket is the step's forward. Their input copies are a
    /// step's of the bucket and are not kept.
    ///
    /// The shadow region is sized by the forwards a comparison is installed on: a step's
    /// forward lends its calls views of the whole arena (a recurrent field, the pages a commit
    /// copies), which a paired forward replaces with the scratch pages' views, and the work a
    /// paired forward issues outside the comparison carves nothing
    /// (`ops::comparison::without_comparison`).
    ///
    /// # Errors
    ///
    /// What a paired forward refuses.
    fn paired_launches(
        &self,
        context: &Context,
        runner: &dyn Forward,
        bucket: &Bucket,
    ) -> Result<(Table, Option<u64>)> {
        context.reset();
        context.record_launches();

        let paired = {
            let _guard = context.enter();
            runner.paired_forwards(bucket)
        };

        let (table, _, shadow) = shadowed(context.take_launches());
        context.take_input_copies();
        Ok((table, paired?.then_some(shadow)))
    }

    /// What the profile runs of these graphs found of every bucket ([`Profiles`]), those they
    /// adopted included.
    pub fn profiles(&self) -> Profiles {
        let state = self.state.borrow();
        let (peak, input_peak) = state.adopted;

        Profiles {
            tables: state.profiles.clone(),
            paired: state.paired.clone(),
            written_layouts: state.written_layouts.clone(),
            shadows: state.shadows.clone(),
            inputs: state.inputs.clone(),
            peak: peak.max(self.profile.peak()),
            input_peak: input_peak.max(self.profile.input_peak()),
        }
    }

    /// Takes `profiles`, the result of a profile run of the same runner over graphs that hold no
    /// device, as these graphs' own: a bucket's launch table does not depend on where its forward
    /// allocates or on how many units the rank's cache holds, so the start profiles once, before
    /// it sizes the rank's pools, and the serving graphs, their capture instances and their
    /// captures read that pass ([`Graphs::capture`] checks every capture against it).
    pub fn adopt_profiles(&self, profiles: &Profiles) {
        let mut state = self.state.borrow_mut();

        // The pass's forwards reached what these graphs' own would have: their peaks are these
        // graphs' ([`Graphs::peak`], [`Graphs::input_peak`]).
        let (peak, input_peak) = state.adopted;
        state.adopted = (peak.max(profiles.peak), input_peak.max(profiles.input_peak));

        state.profiles.extend(
            profiles
                .tables
                .iter()
                .map(|(bucket, table)| (bucket.clone(), table.clone())),
        );
        state.paired.extend(
            profiles
                .paired
                .iter()
                .map(|(bucket, table)| (bucket.clone(), table.clone())),
        );
        state
            .written_layouts
            .extend(profiles.written_layouts.iter().copied());
        state.shadows.extend(
            profiles
                .shadows
                .iter()
                .map(|(bucket, shadow)| (bucket.clone(), *shadow)),
        );
        state.inputs.extend(
            profiles
                .inputs
                .iter()
                .map(|(bucket, bound)| (bucket.clone(), *bound)),
        );
    }

    /// Keeps `bucket`'s profile: its launch table, the most one paired call of it carves and the
    /// bound of its input copies.
    fn keep_profile(&self, bucket: &Bucket, table: &Table, copies: &Copies, shadow: u64) {
        let mut state = self.state.borrow_mut();
        state.profiles.insert(bucket.clone(), table.clone());
        state.shadows.insert(bucket.clone(), shadow);
        state.inputs.insert(bucket.clone(), input_bound(copies));
    }

    /// What `bucket`'s forward under `kernels` launches over the runner's region ([`Launches`]),
    /// and the furthest byte of the allocator's region it reached: a meta forward under a
    /// context whose allocations take the addresses a capture of these graphs takes, from the
    /// allocator region's start and without its end, with no input buffer lent, so its copies are
    /// counted and none is written. The bucket's profile is kept as a profile run keeps it, so a
    /// capture of it here checks against it, with the launches of its paired forwards under
    /// `kernels` ([`Graphs::keys`]), whose allocations the furthest byte counts too: a shadow
    /// pass computes them over the runner's region. These graphs are a capture instance's
    /// ([`Graphs::beside`]): their input tensors lie at the runner's, so the launches are those of
    /// a graph the runner replays, while the forward fits the region ([`Graphs::holds`]).
    ///
    /// # Errors
    ///
    /// What the forward refuses.
    pub fn forward_launches(
        &self,
        runner: &dyn Forward,
        bucket: &Bucket,
        kernels: &Arc<Generation>,
    ) -> Result<(Launches, u64)> {
        let context = match &self.device {
            Some(cuda) => {
                let (_, allocator) = split_region(cuda.region, self.inputs)?;
                let unbounded = (u64::MAX / 4) as usize;
                Context::meta(Some(DeviceRange::new(allocator.ptr(), unbounded)))
            }
            None => Context::meta(None),
        };
        context.set_axes(self.splits()?)?;
        context.set_kernels(Arc::clone(kernels));
        let (table, prints, copies, stepped) = self.meta_forward(&context, runner, bucket, true)?;
        let (paired, shadow) = self.paired_launches(&context, runner, bucket)?;
        let shadow = shadow.unwrap_or(stepped);

        self.keep_profile(bucket, &table, &copies, shadow);
        self.state
            .borrow_mut()
            .paired
            .insert(bucket.clone(), paired);
        let launches = Launches {
            table,
            prints,
            copies,
        };
        Ok((launches, context.peak()))
    }

    /// Whether a forward that reached `peak` bytes of the allocator's region ([`Graphs::forward_launches`])
    /// allocates within the runner's region; every forward does for graphs that hold no device.
    pub fn holds(&self, peak: u64) -> Result<bool> {
        match &self.device {
            Some(cuda) => {
                let (_, allocator) = split_region(cuda.region, self.inputs)?;
                Ok(peak <= allocator.bytes() as u64)
            }
            None => Ok(true),
        }
    }

    /// The launches of every captured bucket's graph the serving generation serves from
    /// ([`Graphs::served_launches`]), with the replays of the bucket since the graphs were made:
    /// what a generation's forward of each bucket is compared with before it is captured again.
    pub(crate) fn held(&self) -> Vec<(Bucket, Launches, u64)> {
        let buckets: BTreeSet<Bucket> = self
            .state
            .borrow()
            .graphs
            .keys()
            .map(|(bucket, _)| bucket.clone())
            .collect();

        buckets
            .into_iter()
            .filter_map(|bucket| {
                let launches = self.served_launches(&bucket)?;
                let uses = self.state.borrow().uses.get(&bucket).copied().unwrap_or(0);
                Some((bucket, launches, uses))
            })
            .collect()
    }

    /// The serving generation's resident set: every bucket whose serving graph is instantiated,
    /// each with the device bytes its instantiation took ([`Costs::bytes`]), which a graph
    /// captured again for it states in its place. Every graph is instantiated by the end of the
    /// warm-up ([`Graphs::instantiate`]), and a generation's graphs of these buckets are
    /// instantiated beside serving, so the set is every bucket the runner serves a graph of.
    pub(crate) fn resident(&self) -> Vec<(Bucket, u64)> {
        let state = self.state.borrow();
        let mut buckets: Vec<(Bucket, u64)> = state
            .graphs
            .keys()
            .filter_map(|(bucket, _)| {
                let (_, graph) = state.served(bucket)?;
                Some((bucket.clone(), graph.costs.bytes?))
            })
            .collect();
        buckets.sort_by(|a, b| a.0.cmp(&b.0));
        buckets.dedup_by(|a, b| a.0 == b.0);
        buckets
    }

    /// Instantiates every graph these graphs hold that is not instantiated, each measuring the
    /// device bytes its instantiation takes ([`Costs::bytes`]): what a worker does at the end of
    /// its warm-up, before it serves (`Worker::instantiate`). No replay then instantiates a
    /// graph on the serving thread, and the bytes of every serving graph are known when the rank
    /// reserves its standing update room. A graph's executable costs about three times its
    /// template's host memory (6.2 against 1.9 KiB a kernel node on GB200), for every bucket
    /// whether a workload replays it or not. Graphs that hold no device instantiate nothing.
    ///
    /// # Errors
    ///
    /// When the driver refuses an instantiation or the device's memory cannot be read.
    pub fn instantiate(&self) -> Result<()> {
        let Some(cuda) = &self.device else {
            return Ok(());
        };
        let device = cuda.stream.device();

        let mut state = self.state.borrow_mut();
        // A graph installed to be instantiated at its first replay is left to it.
        for graph in state
            .graphs
            .values_mut()
            .filter(|graph| !graph.at_first_replay)
        {
            if let Some(executable) = graph.executable.as_mut() {
                Self::refresh_executable(device, executable, &mut graph.costs)?;
            }
        }

        // A second executable of every graph, held together and then destroyed: the driver
        // keeps the memory of a destroyed executable for its next instantiations, so the
        // graphs a generation instantiates beside serving take memory the driver holds already
        // rather than allocating it while the serving thread issues, which held the serving
        // thread's driver calls for 75 to 1,160 ms in a process's first preparation. The memory
        // is the standing update room's graphs part, which the measurement of the process then
        // counts (`process::binding::Rank::update_reserve`).
        let copies = state
            .graphs
            .values()
            .filter(|graph| !graph.at_first_replay)
            .filter_map(|graph| graph.executable.as_ref())
            .map(|executable| {
                let mut copy = executable.clone_templates()?;
                copy.instantiate()?;
                Ok(copy)
            })
            .collect::<Result<Vec<_>>>()?;
        drop(copies);
        Ok(())
    }

    /// The launches of the graph the serving generation serves `bucket` from ([`Launches`]):
    /// its launch table, each entry's fingerprint and its input copies; `None` for a bucket with
    /// no graph.
    pub fn served_launches(&self, bucket: &Bucket) -> Option<Launches> {
        let state = self.state.borrow();
        let (_, graph) = state.served(bucket)?;
        Some(Launches {
            table: graph.table.clone(),
            prints: graph.prints.clone(),
            copies: graph.copies.clone(),
        })
    }

    /// The bytes of host values one slot of the runner's input buffer holds: what a forward of
    /// another generation's model may copy per replay before the runner reshapes. Zero for
    /// graphs that hold no page-locked buffer.
    pub(crate) fn values_bytes(&self) -> u64 {
        self.state
            .borrow()
            .buffer
            .as_ref()
            .map_or(0, InputBuffer::values_bytes)
    }

    /// The generation the next step of `bucket` computes at, under the stamp of the batch being
    /// prepared ([`Graphs::stamp`]): the generation whose model writes its host values before
    /// its replay (`update::State::computes_at`).
    pub(crate) fn computes_at(&self, bucket: &Bucket) -> u64 {
        let state = self.state.borrow();
        state.computes_at(bucket, state.stamp)
    }

    /// The kernels the profiled buckets launch, as `(operator, key)`: what the engine resolves
    /// for a generation these graphs serve. A bucket's paired forwards are among them
    /// ([`Forward::paired_forwards`]): a generation's shadow pass computes them under the
    /// generation it prepares, and a trial's under the generations it judges.
    pub fn keys(&self) -> BTreeSet<(Cow<'static, str>, String)> {
        let state = self.state.borrow();

        state
            .profiles
            .values()
            .chain(state.paired.values())
            .flatten()
            .filter(|(operator, _, _)| operator.as_ref() != BREAK)
            .map(|(operator, key, _)| (operator.clone(), key.clone()))
            .collect()
    }

    /// Distinct `(dtype, merged_rank)` layouts written during the profile runs of these graphs.
    pub fn written_layouts(&self) -> std::collections::HashSet<(DType, usize)> {
        self.state.borrow().written_layouts.clone()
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
        let (adopted, _) = self.state.borrow().adopted;

        // One alignment unit covers a region whose first address is not aligned.
        ALIGNMENT + self.inputs.next_multiple_of(ALIGNMENT) + self.profile.peak().max(adopted)
    }

    /// The bytes of the shadow region the paired forwards of the profiled buckets need: the most
    /// one launch of any profiled forward carves from it, its outputs and the operands it writes
    /// in place (`ops::call`), and `cache_writes` beside that.
    ///
    /// A paired forward compares each paired call as soon as both kernels ran it, so the region
    /// holds one call's shadow outputs at a time ([`Graphs::compare_detached`]). A paired call is a call of the
    /// profiled forward over other cache pages: `cache_writes` is what a cache write of a
    /// paired forward writes in place beyond what the profiled forward's did, the scratch pages'
    /// planes of one layer (the runner states it), zero for a runner whose paired forwards write
    /// no other pages. A call that needs more compares nothing, and its batch is reported
    /// uncompared ([`Graphs::compare_detached`]).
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
        let (_, adopted) = state.adopted;

        bound.max(held).max(self.profile.input_peak()).max(adopted)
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

        // An eager forward writes its host values itself, when it runs. A graph with input
        // copies has its host values computed here, and they must land where its capture's
        // copies read them.
        let chosen = {
            let state = self.state.borrow();
            state
                .chosen(bucket, state.stamp)
                .map(|(generation, graph)| {
                    (generation, graph.copies.clone(), Arc::clone(&graph.kernels))
                })
        };
        if let Some((_, captured, kernels)) = &chosen
            && !captured.is_empty()
        {
            self.preparing.set_kernels(Arc::clone(kernels));
            self.lend_values(&self.preparing, slot)?;
            let (_, _, copies, _) = self.meta_forward(&self.preparing, runner, bucket, false)?;
            check_prepared_copies(bucket, &copies, captured)?;
        }

        self.state.borrow_mut().prepared = Some(Prepared::Inputs(
            bucket.clone(),
            slot,
            chosen.map(|(generation, _, _)| generation),
            bytes,
        ));
        Ok(())
    }

    /// Prepares a step of `bucket` as [`Graphs::prepare_inputs_sized`] does, with no bytes of
    /// input tensors, for a forward whose launches its bucket does not fix alone (a media call,
    /// whose bucket stands for the request shapes that map to it): the forward runs under the
    /// meta context with the kernels of the graph it prepares for, recording its launches, and the
    /// step is prepared only when its launches, their fingerprints and its input copies are the
    /// ones that graph's capture recorded. Returns whether it was: `false`, with nothing prepared,
    /// when the bucket holds no graph or the forward launches otherwise, which the caller then
    /// computes eagerly.
    ///
    /// # Errors
    ///
    /// What the forward refuses.
    pub(crate) fn prepare_matching(&self, runner: &dyn Forward, bucket: &Bucket) -> Result<bool> {
        let chosen = {
            let state = self.state.borrow();
            state
                .chosen(bucket, state.stamp)
                .map(|(generation, graph)| {
                    (
                        generation,
                        (
                            graph.table.clone(),
                            graph.prints.clone(),
                            graph.copies.clone(),
                        ),
                        Arc::clone(&graph.kernels),
                    )
                })
        };
        let Some((generation, captured, kernels)) = chosen else {
            return Ok(false);
        };

        // A slot no replay takes is taken again by the next step: its copies are none.
        let slot = self.fill_slot_sized(0, |_| Ok(()))?;
        self.preparing.set_kernels(kernels);
        self.lend_values(&self.preparing, slot)?;
        let (table, prints, copies, _) =
            self.meta_forward(&self.preparing, runner, bucket, true)?;
        if (table, prints, copies) != captured {
            return Ok(false);
        }

        self.state.borrow_mut().prepared =
            Some(Prepared::Inputs(bucket.clone(), slot, Some(generation), 0));
        Ok(true)
    }

    /// States the changed functions in `bucket` uncompared for `reason`: a shadow batch whose
    /// paired forward computes none of its calls (`Runner::snapshot_shadow`). [`Graphs::uncompared`]
    /// names it until the generation ends.
    pub(crate) fn record_unpaired(&self, bucket: &Bucket, reason: &str) {
        self.state.borrow_mut().uncompared.push(format!(
            "the changed functions in bucket {bucket}: {reason}"
        ));
    }

    /// Prepares, in place of inputs, a paired forward of `bucket` that is not run: its runner
    /// cannot compute the shadow batch it was given without writing what a serving request
    /// reads (its rows need more scratch pages than its set holds). The whole-step forwards
    /// [`Graphs::agreement`] then issues for the bucket run nothing.
    pub(crate) fn unpaired(&self, bucket: &Bucket) {
        self.state.borrow_mut().prepared = Some(Prepared::Unpaired(bucket.clone()));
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
        *pending
            .entry((bucket.clone(), Some(generation)))
            .or_default() += 1;

        Ok(graph.outputs.clone())
    }

    /// Replays `bucket` directly over the input block already copied to the device by an
    /// immediately preceding replay on the same stream (such as one graph behind another).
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
                    (generation, graph.copies.clone(), Arc::clone(&graph.kernels))
                })
        };
        let (generation, captured, kernels) = chosen.ok_or_else(|| {
            Error::Invariant(format!("bucket {bucket} has no captured graph to replay"))
        })?;

        let slot = if !captured.is_empty() {
            let slot = self.with_buffer(InputBuffer::acquire)?;
            self.preparing.set_kernels(kernels);
            self.lend_values(&self.preparing, slot)?;
            let (_, _, copies, _) = self.meta_forward(&self.preparing, runner, bucket, false)?;
            check_prepared_copies(bucket, &copies, &captured)?;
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
        *pending
            .entry((bucket.clone(), Some(generation)))
            .or_default() += 1;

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

    /// Runs an uncaptured closure eagerly under this graph runner's launching context and stream
    /// (falling back to direct execution when these graphs hold no device). When `staging_bytes`
    /// is positive, lends the graphs' page-locked staging buffer of at least that many bytes for
    /// async host-to-device copies and synchronizes the stream before it returns, so the next
    /// forward may reuse the buffer.
    pub fn run_eager<T>(
        &self,
        staging_bytes: usize,
        f: impl FnOnce() -> nn::Result<T>,
    ) -> Result<T> {
        let Ok(cuda) = self.cuda() else {
            return f().map_err(Error::from);
        };
        // The staging buffer outlives the forward: a page-locked allocation of a call's
        // staging peak costs far more than the call's copies (a second for gigabytes), so it is
        // made once, at the first forward that stages, and grown only for a larger peak. The
        // stream is synchronized before this returns, so the next forward reuses it whole.
        let mut staging = self.eager_staging.borrow_mut();
        if staging_bytes > 0 && staging.as_ref().is_none_or(|held| held.len() < staging_bytes) {
            *staging = None;
            *staging = Some(platform::PinnedBuffer::new(
                cuda.stream.device(),
                staging_bytes,
            )?);
        }
        let pinned = staging.as_ref().filter(|_| staging_bytes > 0);
        if let Some(buf) = pinned {
            // SAFETY: `buf` stays alive and exclusively owned by this context until the stream
            // synchronizes below and the buffer pointer is cleared.
            unsafe {
                cuda.launching
                    .set_input_buffer(buf.as_ptr(), buf.len() as u64)
            };
        }
        cuda.launching.reset();
        let out = {
            let _guard = cuda.launching.enter();
            f().map_err(Error::from)
        };
        if pinned.is_some() {
            let synced = cuda.stream.synchronize();
            // SAFETY: null withdraws the staging buffer once all copies completed.
            unsafe { cuda.launching.set_input_buffer(std::ptr::null_mut(), 0) };
            synced?;
        }
        cuda.done.record(&cuda.stream)?;
        out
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

    /// Refreshes `executable` before replay and records its first instantiation's host time and,
    /// for a graph whose device bytes no figure states yet, the device memory it took.
    ///
    /// The bytes are measured by the device's free memory across the instantiation
    /// (`cuMemGetInfo`), a call that waits for the driver's resource lock: under load it took up
    /// to 131 ms on the thread that replays, where an instantiation took 3 to 7 ms. A graph
    /// captured again for a bucket whose graph was measured states that figure already
    /// ([`Graph::instantiate`]), so a bucket is measured once, at its first instantiation in the
    /// process, and never again at an update's switch.
    fn refresh_executable(
        device: platform::DeviceId,
        executable: &mut Executable,
        costs: &mut Costs,
    ) -> Result<()> {
        let first = executable.renewed().is_none();
        let measured = first && costs.bytes.is_none();
        let free = match measured {
            true => device.memory_info()?.free,
            false => 0,
        };
        let began = Instant::now();
        if executable.refresh()? && first {
            costs.instantiate = began.elapsed();
            if measured {
                costs.bytes = Some(free.saturating_sub(device.memory_info()?.free));
            }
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
    /// the bucket has the launches `held`: a meta forward of the bucket over the runner's region,
    /// which states its launches for the capture's check. Returns whether the bucket is captured
    /// under `next`'s kernels: it has no graph, its launch table changed, a launch's kernel is
    /// another in `next`, or `next` places other probe points. A warm-up examines nothing: its
    /// buckets have no graph, and the start's one profile pass states their launches.
    ///
    /// # Errors
    ///
    /// A forward that fails, or one whose peak the runner's region cannot hold.
    pub fn examine(
        &self,
        runner: &dyn Forward,
        bucket: &Bucket,
        held: Option<&Launches>,
        serving: Option<&Generation>,
        next: &Arc<Generation>,
    ) -> Result<bool> {
        let (profiled, peak) = self.forward_launches(runner, bucket, next)?;
        // The new generation's forward allocates in the runner's region as the serving one does.
        if !self.holds(peak)? {
            return Err(Error::Resource(
                "a forward of the generation needs more than the runner's region holds",
            ));
        }
        Ok(needs_generation_capture(&profiled, held, serving, next))
    }

    /// The native kernels `bucket`'s forward launches under `next` whose first use has not run on
    /// the device (`used`, [`FirstUses`]): a rehearsal of the bucket ([`Graphs::rehearse`]) runs
    /// them before its capture, and the caller records them in `used` once it did. Empty when
    /// every kernel the bucket launches is a cubin or ran before, which a capture records as it
    /// is: a native entry builds its runner, allocates its workspace and tunes its tactics at its
    /// first use on a device, once per kernel, so a warm-up rehearses once per distinct native
    /// kernel and not once per bucket. Checks that `next` holds every kernel the bucket launches.
    ///
    /// # Errors
    ///
    /// A bucket these graphs hold no launch table of, or a launch `next` holds no kernel for.
    pub fn first_uses(
        &self,
        bucket: &Bucket,
        serving: Option<&Generation>,
        next: &Generation,
        used: &FirstUses,
    ) -> Result<Vec<Arc<ops::Image>>> {
        let profiled = self
            .state
            .borrow()
            .profiles
            .get(bucket)
            .cloned()
            .ok_or_else(|| Error::Invariant(format!("bucket {bucket} was not profiled")))?;
        self.verify_generation_launches(bucket, &profiled, serving, next)?;

        Ok(first_uses(&profiled, next, used))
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
    /// The memory is the allocation these graphs hold ([`Graphs::rehearsal`]), a region as large
    /// as the runner's, so a rehearsal writes no tensor a replay reads. It is zeroed before each
    /// rehearsal, so a value a collective would have written reads as zero, which every index a
    /// kernel reads keeps within its bounds.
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
    ) -> Result<()> {
        let Some(cuda) = &self.device else {
            return Ok(());
        };

        let region = cuda.rehearsal.borrow().clone().ok_or(Error::State(
            "the graphs are not a rehearsal's and hold no memory to rehearse in",
        ))?;
        // The region is the rehearsal's until the device passed what it issued there, which
        // the wait below covers: a detached paired forward computes in it at no other time.
        let _lease = service::lock(&region.lease);
        let (memory, bytes) = (region.memory.address(), region.memory.len());
        let region = DeviceRange::new(platform::DevicePtr::from_address(memory), bytes);
        let (base, allocator) = split_region(region, self.inputs)?;
        self.inputs_at.set(base);

        // SAFETY: the range is the allocation these graphs hold, which nothing else addresses.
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

    /// Captures `bucket`'s forward under `kernels` on these graphs' stream, checking the
    /// capture's launches against the bucket's profile ([`Graphs::profile_run`], the start's one
    /// pass, or [`Graphs::examine`]). The capture is the bucket's one forward: it records the
    /// launch table, each entry's fingerprint and the input copies a replay issues, so no meta
    /// forward precedes it; a replay that computes host values checks that they land where the
    /// capture's copies read them ([`Graphs::prepare_inputs`]). Nothing runs: the graph is
    /// replayed by the runner's graphs once installed ([`Graphs::install`]), instantiated by the
    /// start's [`Graphs::instantiate`] at a warm-up and by the capture thread beside serving.
    ///
    /// Graphs that hold no device record the launch table and the input copies of a meta
    /// forward and no executable.
    ///
    /// # Errors
    ///
    /// When the forward fails, when the capture's launches are not the profile run's, or when
    /// the driver refuses the capture.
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

        let Some(cuda) = &self.device else {
            self.lend_values(&self.preparing, slot)?;
            self.preparing.set_kernels(Arc::clone(kernels));
            let (table, prints, copies, _) =
                self.meta_forward(&self.preparing, runner, bucket, true)?;
            self.check_profile(bucket, &table)?;

            return Ok(Graph {
                table,
                prints,
                _retained: self.preparing.take_referenced(),
                copies,
                outputs: Vec::new(),
                kernels: Arc::clone(kernels),
                executable: None,
                costs: Costs::default(),
                at_first_replay: false,
            });
        };

        self.capture_cuda(cuda, runner, bucket, kernels, slot)
    }

    /// Records `bucket`'s CUDA graph on `cuda`'s capturing stream, with the launch table, the
    /// fingerprints and the host-to-device input copies its forward records, and verifies the
    /// table against the bucket's profile.
    fn capture_cuda(
        &self,
        cuda: &Cuda,
        runner: &dyn Forward,
        bucket: &Bucket,
        kernels: &Arc<Generation>,
        slot: usize,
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

        // The context allocates over the runner's region as a meta forward over it does, so the
        // fingerprints of the captured launches are those a generation's examination of the
        // bucket states ([`Graphs::examine`]).
        let (table, prints, _) = shadowed(cuda.launching.take_launches());
        // The equal tables the captured kernel nodes read, which the graph keeps alive.
        let retained = cuda.launching.take_referenced();
        let copies = cuda.launching.take_input_copies();
        let (recording, outputs) = captured?;

        self.check_profile(bucket, &table)?;

        // The recording is instantiated at the bucket's first replay ([`Graphs::replay`]), which
        // states the instantiation's costs.
        let executable = Executable::new(recording, kernels_of(kernels, &table)?);
        let costs = Costs {
            capture,
            instantiate: Duration::ZERO,
            bytes: None,
            segments: executable.segments(),
            kernel_nodes: executable.kernel_nodes(),
        };
        Ok(Graph {
            table,
            prints,
            _retained: retained,
            copies,
            outputs,
            kernels: Arc::clone(kernels),
            executable: Some(executable),
            costs,
            at_first_replay: false,
        })
    }

    /// Begins preparing `next` beside the serving generation over `buckets`, the buckets it
    /// examines, and returns them in the order the capture thread takes them: those the serving
    /// generation serves no graph of first (a bucket another runner policy captures, which no
    /// kept graph serves until it switches), then the most replayed, and otherwise in the order
    /// given. The capture thread examines and, where it needs, captures each, and the worker
    /// installs the results ([`Graphs::install`]); every other bucket keeps its graph, as one a
    /// generation examined and found unchanged does. Beginning runs no forward.
    ///
    /// # Errors
    ///
    /// When an update is already in flight, or `next` is the serving generation's number.
    pub fn prepare(&self, buckets: Vec<Bucket>, next: Arc<Generation>) -> Result<Vec<Bucket>> {
        let mut state = self.state.borrow_mut();
        check_steady_for_next(&state, &next)?;

        let mut order = buckets;
        // A stable sort keeps the given order among buckets of as many replays.
        order.sort_by_key(|bucket| {
            let served = state.served(bucket).is_some();
            let uses = state.uses.get(bucket).copied().unwrap_or(0);
            (served, std::cmp::Reverse(uses))
        });

        begin_preparing(&mut state, next, &order);
        Ok(order)
    }

    /// Computes, on these graphs (the runner's detached graphs, [`Graphs::detached`]), the
    /// paired forward of `bucket` whose inputs `inputs` are: the bytes of the runner's input
    /// block a snapshot of a shadow batch filled (`Runner::snapshot_shadow`), its slot state and
    /// recurrent state already copied where the forward reads them. The forward waits on the
    /// device for `taken`, the snapshot's event on the runner's stream, and computes `forward`
    /// with the generation `next` while every call of a function at a path of `changed` is
    /// computed by both sides on the same inputs, the references under `serving` and every pair
    /// measured by `judge`'s `difference` kernel ([`ops::comparison`]): the candidate writes
    /// shadow outputs carved from the comparison's region in place of the tensors the call
    /// writes, the reference then writes the tensors themselves, which the forward goes on
    /// with. It computes in the runner's rehearsal region under its lease, and returns once the
    /// device passed what it issued: the calls compared and the largest difference among them.
    ///
    /// # Errors
    ///
    /// Graphs that hold no device or input buffer, a comparison refusal, or what the forward or
    /// the driver fails with.
    #[expect(
        clippy::too_many_arguments,
        reason = "the comparison's sides, generations and inputs are each the caller's"
    )]
    pub(crate) fn compare_detached(
        &self,
        (forward, judge): (&dyn Forward, Arc<dyn ops::Packages>),
        comparison: &Arc<std::sync::Mutex<ops::Comparison>>,
        (serving, next): (Arc<Generation>, Arc<Generation>),
        bucket: &Bucket,
        changed: &[String],
        inputs: &[u8],
        taken: Option<&Event>,
    ) -> Result<(usize, f32)> {
        let cuda = self.cuda()?;
        let region = cuda.rehearsal.borrow().clone().ok_or(Error::State(
            "detached graphs hold no rehearsal region to compute in",
        ))?;
        // The region is this forward's until the device passed it: the wait for the
        // comparison's differences, and the one below, cover every launch it issued.
        let _lease = service::lock(&region.lease);

        let bytes = (inputs.len() as u64).min(self.inputs);
        let slot = self.fill_slot_sized(bytes, |block| {
            block.copy_from_slice(&inputs[..block.len()]);
            Ok(())
        })?;
        // The snapshot's copies into the scratch set and the slot state precede everything
        // this forward issues.
        if let Some(taken) = taken {
            cuda.stream.wait_event(taken)?;
        }
        self.with_buffer(|buffer| {
            buffer.issue(slot, &cuda.stream, self.inputs_at.get(), bytes, &[])
        })?;
        self.lend_values(&cuda.launching, slot)?;

        ops::comparison::lock(comparison).begin(changed.to_vec(), Arc::clone(&serving), judge);
        // A paired forward computes a batch the runner served already: it counts no expert's
        // tokens again.
        cuda.launching.set_expert_load(None);
        cuda.launching.set_kernels(next);
        cuda.launching.set_comparison(Some(Arc::clone(comparison)));
        cuda.launching.reset();
        let outputs = {
            let _guard = cuda.launching.enter();
            forward.forward(bucket)
        };
        cuda.launching.set_comparison(None);
        cuda.launching.set_kernels(serving);

        let released = self.with_buffer(|buffer| buffer.release(slot, &cuda.stream));
        let recorded = cuda.done.record(&cuda.stream);
        // The comparison reads every compared call's differences once, behind the forward.
        let compared =
            outputs.and_then(|_| Ok(ops::comparison::lock(comparison).finish(&cuda.stream)?));
        let synced = cuda.done.synchronize();
        let compared = compared?;
        released?;
        recorded?;
        synced?;
        Ok(compared)
    }

    /// What the step of `bucket` chooses over the prepared inputs when each side of an update
    /// computes it whole: the reference `reference` with the kernels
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
    /// returns its launch table with each entry's fingerprint when `record` asks for them (empty
    /// otherwise: a forward that writes a step's host values needs none), its input copies and
    /// the most one paired call of it carves ([`shadowed`]).
    fn meta_forward(
        &self,
        context: &Context,
        runner: &dyn Forward,
        bucket: &Bucket,
        record: bool,
    ) -> Result<(Table, Vec<u64>, Copies, u64)> {
        context.reset();
        if record {
            context.record_launches();
        }

        let forward = {
            let _guard = context.enter();
            runner.forward(bucket)
        };

        let (table, prints, shadow) = match record {
            true => shadowed(context.take_launches()),
            false => (Vec::new(), Vec::new(), 0),
        };
        let copies = context.take_input_copies();
        forward?;
        Ok((table, prints, copies, shadow))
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
