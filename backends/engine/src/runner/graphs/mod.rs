//! `Graphs`: the single implementation of the profile run, the rehearsal, capture, replay and the
//! switch of generations, for every runner.
//!
//! A runner computes one forward per bucket ([`Forward::forward`]). `Graphs` runs it four ways,
//! and nothing else in the crate does:
//!
//! - **Profile run.** At load the forward runs under a meta context: it launches nothing and
//!   yields the bucket's launch table (operator, key and module path of every launch, in launch
//!   order), the peak of the allocator region, the bytes of its host-to-device copies and the
//!   most the shadow outputs of one compared call of it take from a shadow region (what a
//!   per-operator comparison of the resident shadow sandbox carves, `process::shadow`). The keys
//!   name the modules the engine compiles and loads, and the peaks are what a device's memory is
//!   divided by. A rank's start runs it once, over graphs that hold no device,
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
//! The region is lent as a lease (`platform::Lease`): every input tensor, every tensor a forward
//! allocates, and every graph captured over them hold it, as a capture holds the lease of every
//! operand its launches name (a weight, a table, the arena, a transport's views). A graph returns
//! its leases only after the device passed its last replay, so no memory it addresses is released
//! while it can still run.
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
//! Before any of this, a generation is verified in the engine's resident shadow sandbox, a
//! process of its own (`process::shadow`), whose graphs run its probe steps eagerly
//! ([`Graphs::run_shadow_eager`]) and, when the candidate's outputs leave the update's tolerance,
//! compare each call of a changed function on both sides ([`Graphs::run_shadow_diagnostic`]).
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
use self::update::{
    Cuda, Prepared, State, backend, begin_preparing, bracket, check_prepared_copies,
    check_steady_for_next, first_uses, needs_generation_capture, same_launches, shadowed,
    split_region,
};
pub use self::update::{Graph, Launches, Probed};
pub(crate) use self::update::{RetargetPlan, Retargeted};

use std::borrow::Cow;
use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;
use std::time::{Duration, Instant};

use ops::Generation;
use ops::allocator::ALIGNMENT;
use ops::breaks::BREAK;
use ops::{Context, ContextGuard};
use platform::{DeviceRange, Event, EventFlags, Issued, Lease, Stream};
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

/// Input copies, in the order the forward makes them: each from its offset in a slot's values to
/// its destination ([`ops::InputCopy`]).
type Copies = Vec<ops::InputCopy>;

/// What a profile run found of each bucket it ran ([`Graphs::profile_run`]): its launch table,
/// the most one compared call of it carves from a shadow region, and the values area its input
/// copies take, with the
/// furthest byte of the allocator's region and of the input buffer any of its forwards reached. A rank's start runs one profile pass, over graphs that hold no device,
/// its buckets shared among instances of the runner ([`Graphs::profile_buckets`]); the serving
/// graphs of its runners take its result ([`Graphs::adopt_profiles`]) instead of profiling
/// again, and every forward instance beside them reads it ([`Graphs::beside`],
/// [`Graphs::rehearsal`]).
#[derive(Clone, Debug, Default)]
pub struct Profiles {
    tables: std::collections::HashMap<Bucket, Table>,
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

/// The device bytes a probe of the warm-up's instantiation measures at least before it stops
/// ([`Graphs::probe`]): many times the 2 MiB chunks the driver's memory grows by, so that the
/// cost per kernel node read from it is not the rounding of a few chunks.
pub const PROBE_BYTES: u64 = 256 << 20;

/// The order in which a probe instantiates `count` graphs sorted by size ([`Graphs::probe`]):
/// their positions in the bit-reversed order of their binary numbers, so that every prefix of the
/// order is spread evenly over the sizes (the first half of any prefix of a power of two's length
/// takes one position from each half of the sorted graphs, a quarter from each quarter, and so
/// on). However few graphs the probe instantiates, they are a cross-section of all of them.
pub(crate) fn spread(count: usize) -> Vec<usize> {
    let bits = usize::BITS - count.saturating_sub(1).leading_zeros();
    let mut order: Vec<usize> = (0..count).collect();
    if bits > 0 {
        order.sort_by_key(|&position| position.reverse_bits() >> (usize::BITS - bits));
    }
    order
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
    /// The lease of the block of the runner's input tensors: the start of the runner's region,
    /// and for a rehearsal's graphs the start of the rehearsal's memory while it rehearses;
    /// `None` for graphs that hold no device, and for a rehearsal's before it rehearses.
    input_block: RefCell<Option<Lease>>,
    /// Optional local-group spin barrier aligning TP ranks immediately before `cuGraphLaunch`.
    launch_barrier: RefCell<Option<Arc<LaunchBarrier>>>,
    /// The page-locked buffer eager forwards stage their host values through
    /// ([`Graphs::run_eager`]): allocated by the first forward that stages and kept for the
    /// later ones, so serving allocates no page-locked memory a call.
    eager_staging: RefCell<Option<Arc<platform::PinnedBuffer>>>,
    /// The device arena the forwards address by index, whose held extent each launch leases
    /// until the device ran it ([`Graphs::launch_leases`]); `None` for graphs lent no arena.
    arena: RefCell<Option<crate::memory::pool::Extent>>,
    state: RefCell<State>,
}

impl Graphs {
    /// Lends these graphs the device arena their forwards address by index: every replay and
    /// eager forward leases its held extent as it is issued ([`Graphs::launch_leases`]).
    pub(crate) fn lend_arena(&self, extent: crate::memory::pool::Extent) {
        *self.arena.borrow_mut() = Some(extent);
    }

    /// What a launch on `cuda` holds until the device ran it: the region its context allocates
    /// from, which outlives these graphs' drop while the launch runs, and the arena's held
    /// extent, which a give-back of the arena's units waits for. Taken before the launch is
    /// issued and returned behind a point recorded after it ([`Issued`]).
    fn launch_leases(&self, cuda: &Cuda) -> Issued {
        let mut issued = Issued::new(&cuda.stream);
        issued.hold(cuda.region.clone());
        if let Some(extent) = self.arena.borrow().as_ref() {
            issued.hold(extent.lease());
        }
        issued
    }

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
            input_block: RefCell::new(None),
            launch_barrier: RefCell::new(None),
            eager_staging: RefCell::new(None),
            arena: RefCell::new(None),
            state: RefCell::new(State::new(kernels, None)),
        }
    }

    /// The device address of the runner's input tensors ([`Graphs::input_block`]); zero when
    /// they lie nowhere.
    fn inputs_at(&self) -> Option<Lease> {
        self.input_block.borrow().clone()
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
    /// `region` is the region's lease: every input tensor, every tensor a forward allocates and
    /// every graph captured over them holds it, so the region stays mapped at its address for as
    /// long as any of them exists.
    ///
    /// # Errors
    ///
    /// When the region cannot hold the input tensors, or the page-locked input buffer cannot be
    /// allocated.
    pub fn new(
        stream: Stream,
        kernels: Arc<Generation>,
        region: Lease,
        inputs: u64,
        values: u64,
        slots: usize,
    ) -> Result<Self> {
        let device = stream.device();
        let ordinal = usize::try_from(device.0)
            .map_err(|_| Error::Invalid(format!("{device} names no GPU ordinal")))?;
        let (block, allocator) = split_region(&region, inputs)?;

        let buffer = InputBuffer::pinned(device, inputs, values, slots)?;
        let preparing = Context::meta(Some(allocator.range()));
        let cuda = Self::build_cuda(
            Context::new(ordinal, stream.clone(), Arc::clone(&kernels), allocator),
            stream.clone(),
            stream,
            region,
        );

        Ok(Self {
            device: Some(cuda),
            profile: Context::meta(None),
            preparing,
            inputs,
            slots,
            rehearses: false,
            input_block: RefCell::new(Some(block)),
            launch_barrier: RefCell::new(None),
            eager_staging: RefCell::new(None),
            arena: RefCell::new(None),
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
            graphs
                .preparing
                .set_expert_load(self.preparing.expert_load());
            return Ok(graphs);
        };

        let stream = Stream::new(cuda.stream.device())?;
        let (block, allocator) = split_region(&cuda.region, self.inputs)?;
        let graphs = Self {
            device: Some(Self::build_cuda(
                cuda.launching.beside(stream.clone())?,
                stream,
                cuda.replays_on.clone(),
                cuda.region.clone(),
            )),
            profile: Context::meta(None),
            preparing: Context::meta(Some(allocator.range())),
            inputs: self.inputs,
            slots: 1,
            rehearses: false,
            input_block: RefCell::new(Some(block)),
            launch_barrier: RefCell::new(None),
            eager_staging: RefCell::new(None),
            arena: RefCell::new(None),
            state: RefCell::new(State::new(kernels, None)),
        };
        self.apply_splits(&graphs)?;
        // A capture beside these graphs is checked against the launches their profile states.
        graphs.adopt_profiles(&self.profiles());
        // Their launching context lends the load as it stands (`Context::beside`); their meta
        // forwards lend the same.
        graphs
            .preparing
            .set_expert_load(self.preparing.expert_load());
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
            cuda.region.clone(),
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
            input_block: RefCell::new(None),
            launch_barrier: RefCell::new(None),
            eager_staging: RefCell::new(None),
            arena: RefCell::new(None),
            state: RefCell::new(State::new(kernels, Some(buffer))),
        };
        self.apply_splits(&graphs)?;
        // A rehearsal's input values are bounded by the profiled forwards' ([`Graphs::input_peak`]).
        graphs.adopt_profiles(&self.profiles());
        Ok(graphs)
    }

    /// The runner's rehearsal region (`update::RehearsalRegion`): made once, by the first
    /// rehearsal's graphs of these graphs (the worker's, before its warm-up), and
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
            usize::try_from(cuda.region.bytes())
                .map_err(|_| Error::Invalid("a region past the address space".into()))?,
        )?);
        *held = Some(Arc::clone(&region));
        Ok(region)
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
        region: Option<Lease>,
        inputs: u64,
        values: u64,
    ) -> Result<Self> {
        let Some(cuda) = &self.device else {
            return self.measuring(kernels, inputs);
        };

        let region = region.unwrap_or_else(|| cuda.region.clone());
        let (block, allocator) = split_region(&region, inputs)?;
        let buffer = InputBuffer::pinned(cuda.stream.device(), inputs, values, self.slots)?;
        let preparing = Context::meta(Some(allocator.range()));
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
            preparing,
            inputs,
            slots: self.slots,
            rehearses: false,
            input_block: RefCell::new(Some(block)),
            launch_barrier: RefCell::new(self.launch_barrier.borrow().clone()),
            // A rehearsal's graphs stage through a buffer of their own, made when they first
            // stage, rather than the serving graphs' buffer a serving call may be using.
            eager_staging: RefCell::new(None),
            arena: RefCell::new(None),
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
        self.device.as_ref().map_or(0, |cuda| cuda.region.bytes())
    }

    /// The bytes of the runner's input tensors at the start of its region.
    pub(crate) fn inputs_bytes(&self) -> u64 {
        self.inputs
    }

    /// The base device address of the runner's region; zero for graphs that hold no device.
    pub(crate) fn region_base(&self) -> u64 {
        self.device.as_ref().map_or(0, |cuda| cuda.region.address())
    }

    /// Takes over from `from`, the graphs of the shape the runner served until now, what counts
    /// the runner's serving forwards across shapes: the expert load's counters, the replays of
    /// each bucket, and the launches and forwards counted so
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

        let block = self.input_block.borrow();
        let (Some(_), Some(block)) = (&self.device, block.as_ref()) else {
            return Ok(ops::meta_at(0, shape, dtype)?);
        };
        let bytes = (shape.elem_count() as u64)
            * ops::abi::bytes(dtype).ok_or_else(|| {
                Error::Invalid(format!("an input of {} elements", ops::abi::name(dtype)))
            })?;
        let lease = block.slice(offset, bytes)?;

        // SAFETY: the lease lies in the input block at the start of the runner's region, or in a
        // rehearsal's memory while it rehearses, which only the copies the runner's graphs issue
        // write.
        Ok(unsafe { ops::external(&lease, shape, dtype, &self.device()) }?)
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

    /// Waits for the device to pass everything these graphs issued: the last replay or eager
    /// forward. Graphs that hold no device have nothing in flight.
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
    /// ([`Forward::eager_buckets`]), under the meta context and keeps each bucket's launch table
    /// and the most one compared call of it carves from a shadow region.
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

    /// Profiles `bucket`: its forward under the meta profile context, whose launch table and
    /// largest compared call ([`shadowed`]) these graphs keep, with the layouts of the tensors
    /// it writes ([`Graphs::written_layouts`]), whose differences a per-operator comparison
    /// computes.
    fn profile(&self, runner: &dyn Forward, bucket: &Bucket) -> Result<Table> {
        self.profile_with(bucket, || runner.forward(bucket).map(|_| ()))
    }

    /// Profiles `bucket` by running `run` under the meta profile context, which the generation
    /// these graphs serve keys: its launches are `bucket`'s launch table, its input copies its
    /// copies, and the layouts it writes join [`Graphs::written_layouts`]. The resident shadow
    /// sandbox profiles its probe steps this way, each a whole step and its logits
    /// (`StepRunner::shadow_forward`), so every kernel the step launches is resolved.
    ///
    /// # Errors
    ///
    /// What `run` refuses.
    pub(crate) fn profile_with(
        &self,
        bucket: &Bucket,
        run: impl FnOnce() -> Result<()>,
    ) -> Result<Table> {
        // The meta context keys every launch against the generation these graphs serve, so a
        // profile after a generation update compiles the updated sources, not the startup ones.
        let kernels = Arc::clone(&self.state.borrow().serving);
        self.profile.set_kernels(kernels);
        self.profile.reset();
        self.profile.record_launches();
        let forward = {
            let _guard = self.profile.enter();
            run()
        };
        let (table, _, shadow) = shadowed(self.profile.take_launches());
        let copies = self.profile.take_input_copies();
        forward?;
        let written = self.profile.take_written_layouts();

        self.keep_profile(bucket, &table, &copies, shadow);
        self.state.borrow_mut().written_layouts.extend(written);
        Ok(table)
    }

    /// What the profile runs of these graphs found of every bucket ([`Profiles`]), those they
    /// adopted included.
    pub fn profiles(&self) -> Profiles {
        let state = self.state.borrow();
        let (peak, input_peak) = state.adopted;

        Profiles {
            tables: state.profiles.clone(),
            written_layouts: state.written_layouts.clone(),
            shadows: state.shadows.clone(),
            inputs: state.inputs.clone(),
            peak: peak.max(self.profile.peak()),
            input_peak: input_peak.max(self.profile.input_peak()),
        }
    }

    /// Makes `kernels` the generation these graphs serve, for graphs that capture nothing and
    /// keep no generation beside it: the shadow sandbox's, whose eager probe steps state their
    /// generation each, once a candidate committed. The generation they served before is no
    /// longer referenced by them, so its modules can be unloaded.
    pub(crate) fn serve_eagerly(&self, kernels: Arc<Generation>) {
        self.state.borrow_mut().serving = kernels;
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

    /// Keeps `bucket`'s profile: its launch table, the most one compared call of it carves and the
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
    /// capture of it here checks against it. These graphs are a capture instance's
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
                let (_, allocator) = split_region(&cuda.region, self.inputs)?;
                let unbounded = (u64::MAX / 4) as usize;
                #[expect(
                    clippy::disallowed_methods,
                    reason = "a meta context's address space is a value no launch reads"
                )]
                Context::meta(Some(DeviceRange::new(allocator.ptr(), unbounded)))
            }
            None => Context::meta(None),
        };
        context.set_axes(self.splits()?)?;
        context.set_kernels(Arc::clone(kernels));
        // The forward reads the expert load the graphs' captures counted into
        // ([`Graphs::lend_expert_load`]), so a routed layer's launch fingerprints as the captured
        // one does: a rank that counts the load (a tensor group's first) and one that counts none
        // examine a generation alike.
        context.set_expert_load(self.preparing.expert_load());
        let (table, prints, copies, shadow) = self.meta_forward(&context, runner, bucket, true)?;
        let written = context.take_written_layouts();
        self.keep_profile(bucket, &table, &copies, shadow);
        self.state.borrow_mut().written_layouts.extend(written);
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
                let (_, allocator) = split_region(&cuda.region, self.inputs)?;
                Ok(peak <= allocator.bytes())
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

    /// Instantiates graphs not yet instantiated, spread evenly over their sizes ([`spread`]),
    /// both executables of each (the graph's own and the copy [`Graphs::instantiate`] makes for
    /// the standing update room), until the device's free memory fell by at least
    /// [`PROBE_BYTES`] or none is left, and
    /// keeps what that took with the kernel nodes it covered ([`Probed`]): the measured cost of
    /// a kernel node's instantiation on this device, for this model and these kernels, from which
    /// the warm-up projects what the rest of its instantiation takes
    /// ([`Graphs::instantiation_ahead`]) before the start makes room for it. A second probe
    /// returns the first's figure. `None` for graphs that hold no device.
    ///
    /// # Errors
    ///
    /// When the driver refuses an instantiation or the device's memory cannot be read.
    pub fn probe(&self) -> Result<Option<Probed>> {
        let Some(cuda) = &self.device else {
            return Ok(None);
        };
        let device = cuda.stream.device();

        let mut state = self.state.borrow_mut();
        if let Some(probed) = state.probed {
            return Ok(Some(probed));
        }
        let mut pending: Vec<&mut Graph> = state
            .graphs
            .values_mut()
            .filter(|graph| !graph.at_first_replay)
            .filter(|graph| {
                graph
                    .executable
                    .as_ref()
                    .is_some_and(|executable| executable.renewed().is_none())
            })
            .collect();
        // A cross-section of the graphs, spread evenly over their sizes: what a graph's
        // instantiation takes a kernel node differs between graphs of different sizes, and the
        // probe stands for all of them.
        pending.sort_by_key(|graph| {
            graph
                .executable
                .as_ref()
                .map_or(0, Executable::kernel_nodes)
        });
        let order = spread(pending.len());
        let mut pending: Vec<Option<&mut Graph>> = pending.into_iter().map(Some).collect();

        let began = device.memory_info()?.free;
        let mut nodes = 0_u64;
        // The copies are held until the figure is read, as `instantiate` holds its own; the
        // driver keeps their memory once they are destroyed, for the instantiations after them.
        let mut copies = Vec::new();
        for index in order {
            let Some(graph) = pending[index].take() else {
                continue;
            };
            let Some(executable) = graph.executable.as_mut() else {
                continue;
            };
            Self::refresh_executable(device, executable, &mut graph.costs)?;
            let mut copy = executable.clone_templates()?;
            copy.instantiate()?;
            copies.push(copy);
            nodes = nodes.saturating_add(executable.kernel_nodes());
            if began.saturating_sub(device.memory_info()?.free) >= PROBE_BYTES {
                break;
            }
        }
        let bytes = began.saturating_sub(device.memory_info()?.free);
        drop(copies);

        let probed = Probed { bytes, nodes };
        state.probed = Some(probed);
        Ok(Some(probed))
    }

    /// The device bytes the instantiation of every graph not yet instantiated takes, both
    /// executables of each, at the cost per kernel node the probe measured
    /// ([`Graphs::probe`]): what the rest of the warm-up's instantiation adds to the process.
    /// Zero before a probe, once every graph is instantiated, and for graphs that hold no device.
    pub fn instantiation_ahead(&self) -> u64 {
        let state = self.state.borrow();
        let Some(probed) = state.probed else {
            return 0;
        };
        let nodes = state
            .graphs
            .values()
            .filter(|graph| !graph.at_first_replay)
            .filter_map(|graph| graph.executable.as_ref())
            .filter(|executable| executable.renewed().is_none())
            .map(Executable::kernel_nodes)
            .sum();
        probed.projected(nodes)
    }

    /// The graphs the warm-up has yet to instantiate, and the kernel nodes they launch: what a
    /// start that cannot make room for them names.
    pub fn instantiation_left(&self) -> (usize, u64) {
        let state = self.state.borrow();
        state
            .graphs
            .values()
            .filter(|graph| !graph.at_first_replay)
            .filter_map(|graph| graph.executable.as_ref())
            .filter(|executable| executable.renewed().is_none())
            .fold((0, 0), |(graphs, nodes), executable| {
                (graphs + 1, nodes + executable.kernel_nodes())
            })
    }

    /// What the probe of these graphs' instantiation measured ([`Graphs::probe`]); `None` before
    /// it, and for graphs that hold no device.
    pub fn probed(&self) -> Option<Probed> {
        self.state.borrow().probed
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

    /// Distinct `(dtype, merged_rank)` layouts written during the profile runs of these graphs.
    pub fn written_layouts(&self) -> std::collections::HashSet<(DType, usize)> {
        self.state.borrow().written_layouts.clone()
    }

    /// The bytes of device memory a runner of the profiled buckets needs for its region: its
    /// input tensors, and the furthest byte any profiled forward allocated.
    pub fn peak(&self) -> u64 {
        let (adopted, _) = self.state.borrow().adopted;

        // One alignment unit covers a region whose first address is not aligned.
        ALIGNMENT + self.inputs.next_multiple_of(ALIGNMENT) + self.profile.peak().max(adopted)
    }

    /// The bytes of the shadow region a per-operator comparison of the profiled buckets needs
    /// ([`Graphs::run_shadow_diagnostic`]): the most one launch of any profiled forward carves
    /// from it, its outputs and the operands it writes in place (`ops::call`). The comparison
    /// compares each call as soon as both kernels ran it, so the region holds one call's shadow
    /// outputs at a time.
    pub fn shadow_peak(&self) -> u64 {
        self.state
            .borrow()
            .shadows
            .values()
            .copied()
            .max()
            .unwrap_or(0)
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
    pub fn input_copies(&self, bucket: &Bucket) -> Option<Copies> {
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

        // The copies and the launch return their leases behind one point, after the launch.
        let mut held = self.launch_leases(cuda);
        held.join(buffer.issue(
            slot,
            &cuda.stream,
            self.inputs_at().as_ref(),
            copy_bytes,
            &graph.copies,
        )?)?;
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
        let launched = bracket(&cuda.stream, step, || executable.launch(&*backend));
        drop(held);
        launched??;
        cuda.traced_forward()?;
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

        let mut held = self.launch_leases(cuda);
        if let Some(slot) = slot {
            let Some(buffer) = buffer.as_mut() else {
                return Err(Error::State("the graphs hold no input buffer"));
            };
            held.join(buffer.issue(
                slot,
                &cuda.stream,
                self.inputs_at().as_ref(),
                0,
                &graph.copies,
            )?)?;
            buffer.release(slot, &cuda.stream)?;
        }

        let step = step.take();
        let backend = backend(&cuda.stream)?;
        let _guard = cuda.launching.enter();
        let launched = bracket(&cuda.stream, step, || executable.launch(&*backend));
        drop(held);
        launched??;
        cuda.traced_forward()?;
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

        let copied = self.with_buffer(|buffer| {
            buffer.issue(
                slot,
                &cuda.stream,
                self.inputs_at().as_ref(),
                copy_bytes,
                &[],
            )
        })?;
        self.lend_values(&cuda.launching, slot)?;

        let step = {
            let mut state = self.state.borrow_mut();
            state.align_step = None;
            state.step.take()
        };
        cuda.launching.reset();
        // The forward's launches hold the region and the arena until the device ran them, not
        // until the host call returns.
        let mut held = self.launch_leases(cuda);
        held.join(copied)?;
        let outputs = bracket(&cuda.stream, step, || {
            let _guard = cuda.launching.enter();
            runner.forward(bucket)
        });
        drop(held);
        let outputs = outputs?;

        // The forward's own copies read the slot, so the slot is free only behind them.
        self.with_buffer(|buffer| buffer.release(slot, &cuda.stream))?;
        cuda.traced_forward()?;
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
        if staging_bytes > 0
            && staging
                .as_ref()
                .is_none_or(|held| held.len() < staging_bytes)
        {
            *staging = None;
            *staging = Some(Arc::new(platform::PinnedBuffer::new(
                cuda.stream.device(),
                staging_bytes,
            )?));
        }
        let pinned = staging.as_ref().filter(|_| staging_bytes > 0);
        if let Some(buf) = pinned {
            // SAFETY: `buf` stays alive and exclusively owned by this context until the stream
            // synchronizes below and the buffer pointer is cleared; the copies from it hold its
            // lease.
            unsafe {
                cuda.launching
                    .set_input_buffer(buf.as_ptr(), buf.len() as u64, Some(buf.lease()))
            }?;
        }
        cuda.launching.reset();
        let held = self.launch_leases(cuda);
        let out = {
            let _guard = cuda.launching.enter();
            f().map_err(Error::from)
        };
        drop(held);
        // The forward is stated before the synchronize below, which observes it.
        cuda.traced_forward()?;
        if pinned.is_some() {
            let synced = cuda.stream.synchronize();
            // SAFETY: null withdraws the staging buffer once all copies completed.
            unsafe {
                cuda.launching
                    .set_input_buffer(std::ptr::null_mut(), 0, None)
            }?;
            synced?;
        }
        cuda.done.record(&cuda.stream)?;
        out
    }

    /// The kernels the serving forwards of these graphs launched since they were made: every
    /// kernel node of each replayed graph and every launch of each eager forward. Rehearsals and
    /// captures are not serving forwards; graphs that hold no device launch none.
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
    /// [`Graphs::replay`] launched, then the forwards [`Graphs::eager`] ran to the end.
    /// Rehearsals and captures are not serving forwards; graphs that hold no device run none.
    pub(crate) fn forwards(&self) -> (u64, u64) {
        let state = self.state.borrow();
        (state.replays, state.eager)
    }

    // ---- Capture: the capture thread's graphs ----

    /// Constructs the CUDA launching side over `region` with fresh completion and load cells.
    fn build_cuda(launching: Context, stream: Stream, replays_on: Stream, region: Lease) -> Cuda {
        // The graphs' recordings give back their leases only after their last replay (`ops`),
        // so the trace's lease of the region returns behind the graphs' stream.
        let lease =
            platform::trace::Lease::grant(platform::trace::Range::Address(region.ptr().address()))
                .behind(stream.clone());
        Cuda {
            launching,
            stream,
            replays_on,
            lease,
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

    /// Transfers settled serving counters from `from` into `self`.
    fn transfer_runtime_state(&self, from: &Self) {
        if let (Some(cuda), Some(held)) = (&self.device, &from.device) {
            let counters = held.load.borrow_mut().take();
            *cuda.load.borrow_mut() = counters;
        }
        let mut held = from.state.borrow_mut();
        held.settle();
        let mut state = self.state.borrow_mut();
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
        // the wait below covers.
        let _turn = service::lock(&region.turn);
        let memory = region.memory.lease();
        let (block, allocator) = split_region(&memory, self.inputs)?;
        *self.input_block.borrow_mut() = Some(block.clone());

        // The rehearsal's fill and copies hold the region until the device passed them.
        let mut held = platform::fill_u8(&memory, 0, &cuda.stream)?;

        let slot = self.fill_slot(|columns| runner.idle_inputs(bucket, columns))?;
        held.join(self.with_buffer(|buffer| {
            buffer.issue(slot, &cuda.stream, Some(&block), self.inputs, &[])
        })?)?;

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
            // The memory trace names the arena views this capture takes by the graph.
            let _traced = platform::trace::capture(
                cuda.stream.device().0,
                cuda.region.ptr().address(),
                bucket,
                kernels.number(),
            );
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

    /// Runs `bucket` eagerly once under `kernels`, over the inputs `fill` writes, in the
    /// resident shadow sandbox (`process::shadow`): `run` issues the step's forward under the
    /// launching context, on the runner's stream, with every kernel issued back to back as a
    /// replay issues them, and reads what it needs of the outputs. The stream is synchronized
    /// once behind it and the device's sticky error checked, so a kernel that faulted fails the
    /// run instead of a later one. The context's kernels are the serving generation's again
    /// afterwards.
    ///
    /// # Errors
    ///
    /// Graphs that hold no device, what `fill` or `run` fails with, or the device's fault.
    pub(crate) fn run_shadow_eager<T>(
        &self,
        runner: &dyn Forward,
        bucket: &Bucket,
        kernels: Arc<Generation>,
        fill: impl FnOnce(&mut [u8]) -> Result<()>,
        run: impl FnOnce(&Stream) -> Result<T>,
    ) -> Result<T> {
        self.prepare_inputs(runner, bucket, fill)?;
        let (slot, _, copy_bytes) = self.take_prepared(bucket)?;
        let cuda = self.cuda()?;
        let serving = Arc::clone(&self.state.borrow().serving);

        // The copies hold the slot and the input tensors until the device passed them.
        let _copied = self.with_buffer(|buffer| {
            buffer.issue(
                slot,
                &cuda.stream,
                self.inputs_at().as_ref(),
                copy_bytes,
                &[],
            )
        })?;
        self.lend_values(&cuda.launching, slot)?;

        // A probe step serves no request: it counts no expert's tokens.
        let load = cuda.launching.expert_load();
        cuda.launching.set_expert_load(None);
        cuda.launching.set_kernels(kernels);
        cuda.launching.reset();
        let result = {
            let _guard = cuda.launching.enter();
            run(&cuda.stream)
        };
        cuda.launching.set_kernels(serving);
        cuda.launching.set_expert_load(load);

        let released = self.with_buffer(|buffer| buffer.release(slot, &cuda.stream));
        cuda.traced_forward()?;
        let recorded = cuda.done.record(&cuda.stream);
        let synced = cuda.stream.synchronize();
        let value = result?;
        released?;
        recorded?;
        synced?;
        check_sticky(&cuda.stream)?;
        Ok(value)
    }

    /// Runs `bucket` once over the inputs `fill` writes with every call of a function at a path
    /// of `changed` computed by both sides on the same inputs ([`ops::comparison`]): the
    /// candidate under `candidate` writes shadow outputs carved from `comparison`'s region, the
    /// reference under `serving` writes the tensors themselves, and `judge`'s `difference`
    /// kernel measures each pair. The resident shadow sandbox runs it on the probe step whose
    /// logits left its strict tolerance, to name the operator that diverged. Returns the calls
    /// compared, the largest difference among them and the function that differed most.
    ///
    /// # Errors
    ///
    /// Graphs that hold no device, a comparison refusal, what the forward fails with, or the
    /// device's fault.
    #[expect(
        clippy::too_many_arguments,
        reason = "the comparison's sides, generations and inputs are each the caller's"
    )]
    pub(crate) fn run_shadow_diagnostic(
        &self,
        runner: &dyn Forward,
        bucket: &Bucket,
        (serving, candidate): (Arc<Generation>, Arc<Generation>),
        judge: Arc<dyn ops::Packages>,
        changed: &[String],
        comparison: &Arc<std::sync::Mutex<ops::Comparison>>,
        fill: impl FnOnce(&mut [u8]) -> Result<()>,
    ) -> Result<ops::Compared> {
        self.prepare_inputs(runner, bucket, fill)?;
        let (slot, _, copy_bytes) = self.take_prepared(bucket)?;
        let cuda = self.cuda()?;
        let held = Arc::clone(&self.state.borrow().serving);

        ops::comparison::lock(comparison).begin(changed.to_vec(), serving, judge);
        // The copies hold the slot and the input tensors until the device passed them.
        let _copied = self.with_buffer(|buffer| {
            buffer.issue(
                slot,
                &cuda.stream,
                self.inputs_at().as_ref(),
                copy_bytes,
                &[],
            )
        })?;
        self.lend_values(&cuda.launching, slot)?;

        let load = cuda.launching.expert_load();
        cuda.launching.set_expert_load(None);
        cuda.launching.set_kernels(candidate);
        cuda.launching.set_comparison(Some(Arc::clone(comparison)));
        cuda.launching.reset();
        let outputs = {
            let _guard = cuda.launching.enter();
            runner.forward(bucket)
        };
        cuda.launching.set_comparison(None);
        cuda.launching.set_kernels(held);
        cuda.launching.set_expert_load(load);

        let released = self.with_buffer(|buffer| buffer.release(slot, &cuda.stream));
        cuda.traced_forward()?;
        let recorded = cuda.done.record(&cuda.stream);
        // The comparison reads every compared call's differences once, behind the forward.
        let compared =
            outputs.and_then(|_| Ok(ops::comparison::lock(comparison).finish(&cuda.stream)?));
        let synced = cuda.stream.synchronize();
        let compared = compared?;
        released?;
        recorded?;
        synced?;
        check_sticky(&cuda.stream)?;
        Ok(compared)
    }

    // ---- What the public operations share ----

    /// The device side, or the refusal of graphs that hold none.
    fn cuda(&self) -> Result<&Cuda> {
        self.device
            .as_ref()
            .ok_or(Error::State("these graphs hold no device"))
    }

    /// Waits for the device to pass everything issued on these graphs' stream (forwards, device
    /// table writes, and counter reads), before graphs or backing memory are released.
    fn settle(&self) -> Result<()> {
        match &self.device {
            Some(cuda) => Ok(cuda.stream.synchronize()?),
            None => Ok(()),
        }
    }

    /// Runs `bucket`'s forward under the meta context `context` from an empty allocator, and
    /// returns its launch table with each entry's fingerprint when `record` asks for them (empty
    /// otherwise: a forward that writes a step's host values needs none), its input copies and
    /// the most one compared call of it carves ([`shadowed`]).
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
        let (base, bytes, lease) = self.with_buffer(|buffer| buffer.values_ptr(slot))?;

        // SAFETY: the area is `bytes` bytes of the ring's memory, which is replaced only by
        // `with_buffer`, before a slot is taken and lent again; nothing but the forwards of
        // this context writes it while the slot is taken, and the slot is taken again only once
        // the stream has passed the copies that read it. Copies read it through `lease`.
        unsafe { context.set_input_buffer(base, bytes, lease) }?;
        Ok(())
    }

    /// The slot holding the inputs prepared for `bucket`, which the caller now issues, the
    /// generation of the graph they were prepared for, and the leading column bytes to copy.
    fn take_prepared(&self, bucket: &Bucket) -> Result<(usize, Option<u64>, u64)> {
        let Prepared::Inputs(_, slot, generation, copy_bytes) = self.take_step(bucket)?;
        Ok((slot, generation, copy_bytes))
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

/// Fails with the sticky error of `stream`'s device when one was raised: a kernel that faulted
/// poisons the context, and every later launch fails.
///
/// # Errors
///
/// The sticky error, or the driver's failure to read it.
fn check_sticky(stream: &Stream) -> Result<()> {
    match platform::PrimaryContext::retain(stream.device())?.sticky_error()? {
        Some(sticky) => Err(sticky.into()),
        None => Ok(()),
    }
}

#[cfg(test)]
pub(crate) mod tests;
