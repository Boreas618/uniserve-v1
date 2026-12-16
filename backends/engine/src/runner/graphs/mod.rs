//! `Graphs`: the single implementation of the profile run, the planning walk, capture, replay and the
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
//! - **Planning.** A native module's launch may do host work a capture cannot record: build a
//!   cuBLASLt plan or a vendor runner for a shape, load a kernel library, raise a function
//!   attribute. A planning walk ([`Graphs::plan`]) does that work before the bucket's capture:
//!   the forward runs over idle inputs under a planning context ([`ops::Context::planning`]),
//!   which launches nothing, issues no copy and meets no other rank, and hands each native call
//!   to its module's plan entry ([`ops::plan`]). An entry runs a kernel only where the work it
//!   does is done by running one (cuBLASLt's first `cublasLtMatmul` of an algorithm loads its
//!   kernels), once per device and algorithm, writing only into the walk's own planning region
//!   (every native plan entry takes caller-supplied scratch inside that region and shares no
//!   mutable device workspace with serving replays). Those runs execute on the planning graphs'
//!   own non-blocking stream rather than the runner's serving stream, so background planning of
//!   cold buckets never serializes behind, synchronizes, or opens local timing captures on the
//!   live serving stream.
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
//! the addresses a capture of the runner would; and **planning** graphs ([`Graphs::planning`]),
//! whose input tensors and allocator addresses lie in a device allocation sized for the
//! forwards of the runner's captured buckets, the only ones a planning walk walks
//! ([`Graphs::planning_peak`]), and whose plan entries' runs write in it: made once and shared
//! by every planning graphs of the runner, the planning region of the standing update room, so
//! no generation that plans within it allocates or releases it beside the serving graphs. A generation whose captured buckets outgrow it states a region of
//! its own in what it takes beside serving before it plans ([`Graphs::over`]).
//!
//! ## Memory
//!
//! A runner's region is one range of device memory: the block of the device state its native
//! calls keep from one launch to the next (`ops::compute::state`, zeroed once when the region is
//! made and returned to zero by every launch that uses it), the block of its input tensors at
//! fixed addresses, then the region of the context's allocator, which is emptied at the start of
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
//! copies of a meta forward and no executable, a planning walk plans nothing, and a replay is
//! refused.
//! A runner built over it makes its input tensors on the meta device.

mod barrier;
mod capture;
mod input_buffer;
mod load;
mod update;

pub(crate) use self::barrier::{LaunchBarrier, LaunchPermit, StepExecution};
pub(crate) use self::update::input_bound;
pub(crate) use self::update::{
    BucketIds, InstantiatedGraph, PlanningRegion, RetargetPlan, Retargeted,
};
use self::update::{
    Cuda, Prepared, Split, State, addresses, backend, bracket, check_prepared_copies, first_uses,
    needs_generation_capture, same_launches, shadowed, split_region, zero_state,
};
pub use self::update::{Graph, Launches};

use std::cell::RefCell;
use std::collections::VecDeque;
use std::sync::Arc;
use std::time::{Duration, Instant};

use ops::Generation;
use ops::allocator::ALIGNMENT;
use ops::{Context, ContextGuard, LaunchRecord};
use platform::{Completed, CudaEvent, Event, EventFlags, Lease, Pending, Recording, Stream};
use tensor::{DType, Device, Shape, Tensor};

use self::capture::{Executable, kernels_of};
use self::input_buffer::InputBuffer;
use crate::error::{Error, Result};
use crate::runner::buckets::Bucket;

/// Input copies, in the order the forward makes them: each from its offset in a slot's values to
/// its destination ([`ops::InputCopy`]).
type Copies = Vec<ops::InputCopy>;

/// Per-bucket profile measurements collected by meta profiling or planning walks.
#[derive(Clone, Debug, Default)]
pub(super) struct BucketProfile {
    pub(super) table: Option<Arc<Vec<LaunchRecord>>>,
    /// Generation number under which `table` was profiled, retargeted, or captured (`None` when
    /// `table` is `None`; `Some(0)` during pre-serving startup meta profiling).
    pub(super) table_generation: Option<u64>,
    pub(super) shadow: Option<u64>,
    /// The most page-locked bytes the comparison of one of the bucket's calls holds at once
    /// ([`Graphs::comparison_staging`]).
    pub(super) readback: Option<u64>,
    pub(super) inputs: Option<u64>,
    pub(super) peak: Option<u64>,
}

/// What a profile run found of each bucket it ran ([`Graphs::profile_run`]): its launch table,
/// the most one compared call of it carves from a shadow region, and the values area its input
/// copies take, with the furthest byte of the allocator's region and of the input buffer any of
/// its forwards reached. A rank's start runs one profile pass, over graphs that hold no device,
/// its buckets shared among instances of the runner ([`Graphs::profile_buckets`]); the serving
/// graphs of its runners take its result ([`Graphs::adopt_profiles`]) instead of profiling again,
/// and every forward instance beside them reads it ([`Graphs::beside`], [`Graphs::planning`]).
#[derive(Clone, Debug, Default)]
pub struct Profiles {
    pub(super) buckets: std::collections::HashMap<Bucket, BucketProfile>,
    written_layouts: std::collections::HashSet<(DType, usize)>,
    /// The furthest byte of the allocator's region a profiled forward reached.
    pub(super) peak: u64,
    /// The furthest byte of the input buffer a profiled forward reached.
    pub(super) input_peak: u64,
    /// The bytes of device state the runner's native calls keep from one launch to the next:
    /// the most any planning walk of its buckets stated (`ops::plan::Planned::state`), which the
    /// runner holds zeroed at its region's start for as long as it lives
    /// ([`ops::compute::state`]). A meta profile run consults no plan entry and states none.
    pub(super) state: u64,
    /// The most bytes of outputs a profiled forward of a bucket returned, each output from an
    /// [`ALIGNMENT`] boundary as a step's readback lays them out: what one step of the runner
    /// reads back at most, captured or eager ([`Graphs::outputs_bytes`]).
    pub(super) outputs: u64,
}

impl Profiles {
    /// Takes the furthest byte each bucket's planning walk reached ([`PlanCost::reached`]) as
    /// that bucket's peak, in place of its profiled forward's: a walk's forward allocates what a
    /// launch of it does, the workspaces its plan entries state included, which a meta forward
    /// cannot size. A bucket no walk planned (an eager one) keeps its profiled peak, and the
    /// runner's peak is the furthest any bucket reached. `state` is the most device state any
    /// call of the walks stated (`ops::plan::Planned::state`), which the runner holds from here
    /// on ([`Profiles::region_bytes`]).
    pub fn plan_peaks(&mut self, reached: &std::collections::HashMap<Bucket, u64>, state: u64) {
        self.state = self.state.max(state);
        for (bucket, bytes) in reached {
            self.buckets.entry(bucket.clone()).or_default().peak = Some(*bytes);
        }
        self.peak = self
            .buckets
            .values()
            .filter_map(|profile| profile.peak)
            .max()
            .unwrap_or(0);
    }

    /// Per-bucket activation peak bytes currently recorded in these profiles (omitting buckets
    /// with no recorded peak).
    pub(crate) fn bucket_peaks(&self) -> std::collections::HashMap<Bucket, u64> {
        self.buckets
            .iter()
            .filter_map(|(bucket, profile)| profile.peak.map(|peak| (bucket.clone(), peak)))
            .collect()
    }

    /// The profiles of a runner that profiles no bucket (a media rank's, whose calls are profiled
    /// apart: `MediaRunner::profile`), whose forwards stage `values` bytes of host values.
    pub(crate) fn of_values(values: u64) -> Self {
        Self {
            input_peak: values,
            ..Self::default()
        }
    }

    /// The bytes of device state the runner's native calls keep ([`Profiles::plan_peaks`]),
    /// which the block at its region's start holds.
    pub fn state(&self) -> u64 {
        self.state
    }

    /// The bytes of the region a runner of `inputs` bytes of input tensors takes for these
    /// profiles: its calls' device state and the input tensors (each rounded to alignment), and
    /// the furthest byte any bucket's forward reached (`Graphs::peak`). Every region base is VMM
    /// granularity-aligned, so no extra origin alignment margin is needed.
    pub fn region_bytes(&self, inputs: u64) -> u64 {
        self.state.next_multiple_of(ALIGNMENT) + inputs.next_multiple_of(ALIGNMENT) + self.peak
    }

    /// Furthest byte of the allocator's region reached by any profiled bucket in `buckets`,
    /// falling back to the overall profiled peak if none matched.
    pub fn peak_for(&self, buckets: &[Bucket]) -> u64 {
        buckets
            .iter()
            .filter_map(|bucket| self.buckets.get(bucket).and_then(|profile| profile.peak))
            .max()
            .unwrap_or(self.peak)
    }

    /// Furthest byte of the host input buffer reached by any profiled bucket in `buckets`,
    /// falling back to the overall profiled input peak if none matched.
    pub fn input_peak_for(&self, buckets: &[Bucket]) -> u64 {
        buckets
            .iter()
            .filter_map(|bucket| self.buckets.get(bucket).and_then(|profile| profile.inputs))
            .max()
            .unwrap_or(self.input_peak)
    }

    /// Exact device activation region bytes needed for `inputs` and `buckets` (matching
    /// [`Graphs::peak`] and [`Profiles::region_bytes`], zero headroom): the calls' device state,
    /// the input tensors and the furthest byte the forwards of `buckets` reached.
    pub fn region_bytes_for(&self, inputs: u64, buckets: &[Bucket]) -> u64 {
        self.state.next_multiple_of(ALIGNMENT)
            + inputs.next_multiple_of(ALIGNMENT)
            + self.peak_for(buckets)
    }

    /// Exact peak offline per-operator diagnostic scratch bytes recorded for any profiled bucket
    /// in `buckets` (matching [`Graphs::shadow_peak`], zero headroom).
    pub fn diagnostic_bytes_for(&self, buckets: &[Bucket]) -> u64 {
        buckets
            .iter()
            .filter_map(|bucket| self.buckets.get(bucket).and_then(|profile| profile.shadow))
            .max()
            .unwrap_or(0)
    }

    /// The most page-locked bytes the comparison of one call of any of `buckets` holds at once,
    /// as their profile runs recorded it ([`Graphs::comparison_staging`]).
    pub fn readback_bytes_for(&self, buckets: &[Bucket]) -> u64 {
        buckets
            .iter()
            .filter_map(|bucket| {
                self.buckets
                    .get(bucket)
                    .and_then(|profile| profile.readback)
            })
            .max()
            .unwrap_or(0)
    }

    pub(super) fn table(&self, bucket: &Bucket) -> Option<&[LaunchRecord]> {
        self.buckets
            .get(bucket)
            .and_then(|profile| profile.table.as_deref().map(Vec::as_slice))
    }

    pub(super) fn table_entry(&self, bucket: &Bucket) -> Option<(Option<u64>, &[LaunchRecord])> {
        self.buckets.get(bucket).and_then(|profile| {
            profile
                .table
                .as_deref()
                .map(|table| (profile.table_generation, table.as_slice()))
        })
    }

    pub(super) fn has_table_for(&self, bucket: &Bucket, generation: u64) -> bool {
        self.table_entry(bucket)
            .is_some_and(|(table_gen, _)| table_gen == Some(generation))
    }

    pub(super) fn tables(&self) -> impl Iterator<Item = &[LaunchRecord]> {
        self.buckets
            .values()
            .filter_map(|profile| profile.table.as_deref().map(Vec::as_slice))
    }

    pub(super) fn set_table_for(
        &mut self,
        bucket: Bucket,
        table: Vec<LaunchRecord>,
        generation: u64,
    ) {
        let entry = self.buckets.entry(bucket).or_default();
        entry.table = Some(Arc::new(table));
        entry.table_generation = Some(generation);
    }

    pub(super) fn ensure_table(
        &mut self,
        bucket: &Bucket,
        generation: u64,
        table: impl FnOnce() -> Vec<LaunchRecord>,
    ) {
        let entry = self.buckets.entry(bucket.clone()).or_default();
        if entry.table.is_none() {
            entry.table = Some(Arc::new(table()));
            entry.table_generation = Some(generation);
        }
    }

    pub(super) fn clear_tables(&mut self) {
        for profile in self.buckets.values_mut() {
            profile.table = None;
            profile.table_generation = None;
        }
    }

    pub(super) fn stamp_table_generation(&mut self, generation: u64) {
        for profile in self.buckets.values_mut() {
            if profile.table.is_some() {
                profile.table_generation = Some(generation);
            }
        }
    }

    pub(super) fn retain_tables(&mut self, mut keep: impl FnMut(&Bucket, &[LaunchRecord]) -> bool) {
        for (bucket, profile) in &mut self.buckets {
            if let Some(table) = &profile.table
                && !keep(bucket, table)
            {
                profile.table = None;
                profile.table_generation = None;
            }
        }
    }

    pub(super) fn retarget_tables(
        &mut self,
        replaced: &std::collections::BTreeMap<builder::Key, builder::Key>,
        generation: u64,
        mut keep: impl FnMut(&Bucket, &[LaunchRecord], &[LaunchRecord]) -> bool,
    ) {
        for (bucket, profile) in &mut self.buckets {
            let Some(table) = &profile.table else {
                continue;
            };
            let retargeted: Vec<LaunchRecord> = table
                .iter()
                .map(|record| {
                    LaunchRecord::new(
                        record.operator.clone(),
                        record.key.retargeted(replaced),
                        record.path.clone(),
                    )
                })
                .collect();
            if keep(bucket, table, &retargeted) {
                profile.table = Some(Arc::new(retargeted));
                profile.table_generation = Some(generation);
            } else {
                profile.table = None;
                profile.table_generation = None;
            }
        }
    }

    pub(super) fn record(
        &mut self,
        bucket: &Bucket,
        table: Vec<LaunchRecord>,
        generation: u64,
        (shadow, readback): (u64, u64),
        inputs: u64,
        peak: u64,
    ) {
        let entry = self.buckets.entry(bucket.clone()).or_default();
        entry.table = Some(Arc::new(table));
        entry.table_generation = Some(generation);
        entry.shadow = Some(shadow);
        entry.readback = Some(readback);
        entry.inputs = Some(inputs);
        entry.peak = Some(peak);
    }

    pub(super) fn note_input_bound(&mut self, bucket: &Bucket, bound: u64) {
        let entry = self.buckets.entry(bucket.clone()).or_default();
        entry.inputs = Some(entry.inputs.unwrap_or(0).max(bound));
    }

    pub(super) fn max_inputs(&self) -> u64 {
        self.buckets
            .values()
            .filter_map(|profile| profile.inputs)
            .max()
            .unwrap_or(0)
    }

    pub(super) fn peak_of(&self, bucket: &Bucket) -> Option<u64> {
        self.buckets.get(bucket).and_then(|profile| profile.peak)
    }

    pub(super) fn written_layouts(&self) -> &std::collections::HashSet<(DType, usize)> {
        &self.written_layouts
    }

    pub(super) fn extend_written_layouts(
        &mut self,
        layouts: impl IntoIterator<Item = (DType, usize)>,
    ) {
        self.written_layouts.extend(layouts);
    }

    pub(super) fn adopt(&mut self, other: &Self, default_generation: u64) {
        self.peak = self.peak.max(other.peak);
        self.outputs = self.outputs.max(other.outputs);
        self.input_peak = self.input_peak.max(other.input_peak);
        self.state = self.state.max(other.state);
        self.written_layouts
            .extend(other.written_layouts.iter().copied());
        for (bucket, incoming) in &other.buckets {
            let entry = self.buckets.entry(bucket.clone()).or_default();
            if let Some(table) = &incoming.table {
                entry.table = Some(Arc::clone(table));
                // Startup meta profiling runs under generation 0 before serving generation 1
                // opens; adopt lifts generation-0 tables onto the adopter's serving generation
                // while preserving explicit non-zero generations.
                entry.table_generation = incoming
                    .table_generation
                    .filter(|&g| g != 0)
                    .or(Some(default_generation));
            }
            if let Some(shadow) = incoming.shadow {
                entry.shadow = Some(shadow);
            }
            if let Some(readback) = incoming.readback {
                entry.readback = Some(readback);
            }
            if let Some(inputs) = incoming.inputs {
                entry.inputs = Some(inputs);
            }
            if let Some(peak) = incoming.peak {
                entry.peak = Some(peak);
            }
        }
    }
}

/// The device's native kernels whose first use a planning walk planned ([`Graphs::plan`]), keyed
/// by the image's address: a native entry's first use on a device (such as creating its cuBLASLt
/// handle, or building a trtllm-gen runner) is host work a capture cannot record, which its plan
/// entry does once per native image on a device, whichever bucket launches it first. The weak
/// reference keeps the address of an image the process released from naming another, and states
/// that it was released.
pub type FirstUses = std::collections::HashMap<usize, std::sync::Weak<ops::Image>>;

/// What a served rank's load planning pass did on its device (`Graphs::load_planning`): the
/// planning region its walks grew, settled, the native kernels whose first use it planned and
/// the buckets it walked, every bucket the serving runner captures. The serving runner's graphs
/// hold it from the rank's opening ([`Graphs::hold_planning`]), and the rank's worker starts its
/// capture thread from it ([`Graphs::take_load_plan`]), so the warm-up captures without planning.
pub(crate) struct LoadPlan {
    /// The planning region: the standing update room's, measured with the process when the
    /// division of the GPU's quota counted it.
    pub(crate) region: Arc<update::PlanningRegion>,
    /// The native kernels whose first use the pass planned on the device.
    pub(crate) used: FirstUses,
    /// The buckets the pass planned.
    pub(crate) buckets: Vec<Bucket>,
}

/// The axes of a forward's partition as [`Graphs::set_axes`] takes them: per axis its group and
/// this rank's place in it.
type Axes = Vec<ops::Member>;

/// What a runner computes, apart from how it serves: its buckets and the one forward that is run
/// on the meta device, captured, planned and run again before each replay, over its graphs.
///
/// A runner is one ([`Runner`]), and so is the second instance of its forward a runner makes for
/// its worker's capture thread ([`Runner::capturer`]): the capture thread profiles, plans and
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
    /// on the meta device, planned, captured, and run again by `prepare_inputs` before each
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
    /// token or request, so a forward over them reads and writes no request's state. A planning
    /// walk walks a bucket's forward over these before the bucket is captured ([`Graphs::plan`]).
    ///
    /// # Errors
    ///
    /// A bucket this runner does not state.
    fn idle_inputs(&self, bucket: &Bucket, columns: &mut [u8]) -> Result<()>;

    /// The graphs the forward computes under: the runner's, which the worker replays, switches
    /// and releases at a batch boundary, or the graphs of a capture instance.
    fn graphs(&self) -> &Graphs;

    /// The packages the forward's operator calls resolve their kernels in: the modules of the
    /// model it computes with, which its graphs enter around every computation they run of it
    /// ([`computing`]), its base's own operators (a step's inputs, its commit, a copy) included.
    fn packages(&self) -> Arc<dyn ops::Packages>;
}

/// Runs `compute` with `packages` entered, under `context` installed on this thread: how graphs
/// run every computation, a runner's forward or an eager closure, so that no path that computes
/// through them can leave the model's packages out. `None` runs `compute` under the context the
/// thread has installed (graphs that hold no device).
fn computing<T>(
    context: Option<&Context>,
    packages: Arc<dyn ops::Packages>,
    compute: impl FnOnce() -> T,
) -> T {
    let _packages = ops::packages::enter(packages);
    let _context = context.map(Context::enter);
    compute()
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

/// What one planning walk of a bucket cost ([`Graphs::plan`]): its host time, what its plan
/// entries did, and the furthest byte of its allocator's addresses its forward reached. Zero for
/// graphs that hold no device.
#[derive(Clone, Copy, Debug, Default)]
pub struct PlanCost {
    /// The host time of the walk, the plan entries' runs and the waits for them included.
    pub walk: Duration,
    /// The plan entries the walk called, the runs they enqueued and the time of those runs.
    pub planned: ops::plan::Planned,
    /// The furthest byte of the allocator's addresses the forward reached: what a launch of the
    /// bucket allocates, the workspaces its plan entries stated included, which a meta forward
    /// does not size.
    pub reached: u64,
}

/// What step key a runner's collective [`LaunchBarrier`] matches peers on.
#[derive(Clone, Copy, PartialEq, Eq)]
enum AlignKey {
    /// Local TP group: every rank receives the same scheduler `batch.id`.
    Batch,
    /// Expert union across local groups: every entering and joining rank agrees on the union's
    /// monotonic `round`, independent of each scheduler's `batch.id`.
    Union,
}

/// Cached captured CUDA graph for one `(bucket, generation)` sanitizer probe step
/// (`ModelRunner::shadow_forward`), replayed on the sanitizer's least-priority primary-context
/// stream without per-step kernel launch overhead.
struct ShadowGraph {
    executable: Arc<Executable>,
    copies: Copies,
    kernels: Arc<Generation>,
    outputs: Option<(Tensor, Tensor)>,
}

/// Prepared input-staging and context-save state returned by [`Graphs::begin_shadow_step`] so
/// eager and offline-diagnostic sanitizer forwards can dispatch their GPU launch through
/// `SanitizerSlot` while dropping the runner lock during dispatch, then complete readback and
/// synchronization via [`Graphs::finish_shadow_step`].
pub(crate) struct ShadowStepPrep {
    slot: usize,
    serving: Arc<Generation>,
    load: Option<ops::moe::ExpertLoad>,
    stream: Stream,
    held: Event<Recording>,
}

impl ShadowStepPrep {
    /// Sanitizer compute stream on which the prepared step will launch.
    pub(crate) fn stream(&self) -> &Stream {
        &self.stream
    }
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
    /// The lease of the block of the runner's input tensors: the start of the runner's region,
    /// and for a planning walk's graphs the start of the planning walk's memory while it plans;
    /// `None` for graphs that hold no device, and for a planning walk's before it plans.
    input_block: RefCell<Option<Lease>>,
    /// Optional local collective launch barrier aligning peer ranks immediately before
    /// `cuGraphLaunch` under `platform::driver_gate`.
    launch_barrier: RefCell<Option<(Arc<LaunchBarrier>, AlignKey)>>,
    /// Additional per-function collective launch barriers registered on these graphs (such as a
    /// media runner's per-function model-parallel barriers) so pre-replay aborts and worker
    /// shutdown close/wake every peer barrier even when no single barrier is currently active.
    extra_launch_barriers: RefCell<Vec<Arc<LaunchBarrier>>>,
    /// In-flight page-locked buffers eager forwards stage host values through
    /// ([`Graphs::run_eager`]), each paired with the stream-ordered [`Event<Pending>`] of the
    /// eager run that read from it. Completed buffers are recycled or dropped directly back to
    /// the pinned slab pool in O(1) without blocking or calling `cuMemFreeHost`.
    eager_staging: RefCell<VecDeque<(Arc<platform::PinnedBuffer>, Event<Pending>)>>,
    /// Cached sanitizer CUDA graphs keyed by `(bucket, generation_number)` for graphed replay on
    /// the sanitizer's least-priority primary-context stream.
    shadow_graphs: RefCell<std::collections::HashMap<(Bucket, u64), ShadowGraph>>,
    /// The device arena the forwards address by index, whose held extent each launch leases
    /// until the device ran it ([`Graphs::launch_leases`]); `None` for graphs lent no arena.
    arena: RefCell<Option<crate::storage::pool::Extent>>,
    state: RefCell<State>,
}

impl Graphs {
    /// Lends these graphs the device arena their forwards address by index: every replay and
    /// eager forward leases its held extent as it is issued ([`Graphs::launch_leases`]).
    pub(crate) fn lend_arena(&self, extent: crate::storage::pool::Extent) {
        *self.arena.borrow_mut() = Some(extent);
    }

    /// What a launch on `cuda` holds until the device ran it: the region its context allocates
    /// from, which outlives these graphs' drop while the launch runs, and the arena's held
    /// extent, which a give-back of the arena's units waits for. Taken before the launch is
    /// issued and returned behind a point recorded after it ([`Issued`]).
    ///
    /// # Errors
    ///
    /// The arena's held extent reaches past its storage ([`Extent::lease`]).
    ///
    /// [`Extent::lease`]: crate::storage::pool::Extent::lease
    fn launch_leases(&self, cuda: &Cuda) -> Result<Event<Recording>> {
        let mut issued = Event::recording(&cuda.stream);
        issued.hold(cuda.region.clone());
        if let Some(extent) = self.arena.borrow().as_ref() {
            issued.hold(extent.lease()?);
        }
        Ok(issued)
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
            input_block: RefCell::new(None),
            launch_barrier: RefCell::new(None),
            extra_launch_barriers: RefCell::new(Vec::new()),
            eager_staging: RefCell::new(VecDeque::new()),
            shadow_graphs: RefCell::new(std::collections::HashMap::new()),
            arena: RefCell::new(None),
            state: RefCell::new(State::new(kernels, None)),
        }
    }

    /// Meta graphs backed by a workspace-sizing context on `stream` ([`Context::sizing`]):
    /// allocates no device memory and launches no kernels, while answering native `hlse_plan`
    /// workspace queries so each profiled bucket's peak includes exact plan-sized temporary
    /// workspaces (`Tensor::temporary`).
    pub fn sizing(stream: Stream, kernels: Arc<Generation>, inputs: u64) -> Self {
        Self {
            device: None,
            profile: Context::sizing(stream),
            preparing: Context::meta(None),
            inputs,
            slots: 2,
            input_block: RefCell::new(None),
            launch_barrier: RefCell::new(None),
            extra_launch_barriers: RefCell::new(Vec::new()),
            eager_staging: RefCell::new(VecDeque::new()),
            shadow_graphs: RefCell::new(std::collections::HashMap::new()),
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
    /// profile run of the same runner: its start holds the `state` bytes of device state its
    /// native calls keep ([`Profiles::state`]), which these graphs zero on `stream` before any
    /// forward reads them, then the `inputs` bytes of the runner's input tensors, and the rest
    /// is the allocator's. `values` is the profile run's
    /// [`Graphs::input_peak`], the bytes of host values one replay copies, and `slots` the slots
    /// its input buffer starts with, which takes one more, carved from the rank's page-locked
    /// reservation, whenever every slot is still read by a replay's copies in flight. Background
    /// work (`background`), which allocates the slots.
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
        background: &platform::Background,
        stream: Stream,
        kernels: Arc<Generation>,
        region: Lease,
        (state, inputs): (u64, u64),
        values: u64,
        slots: usize,
    ) -> Result<Self> {
        Self::new_with_markers(
            background,
            stream,
            kernels,
            region,
            (state, inputs),
            (values, slots),
            None,
        )
    }

    /// Graphs that capture and replay on `stream` with `kernels`, wired to the slot's range
    /// `markers` (when present) and unregistering `stream` from `markers` when the final owner of
    /// this serving stream drops. `(values, slots)` is the input buffer as [`Graphs::new`] takes
    /// it: the bytes of host values one replay copies and the slots it starts with.
    pub(crate) fn new_with_markers(
        background: &platform::Background,
        stream: Stream,
        kernels: Arc<Generation>,
        region: Lease,
        (state, inputs): (u64, u64),
        (values, slots): (u64, usize),
        markers: Option<Arc<crate::profiling::markers::Markers>>,
    ) -> Result<Self> {
        let device = stream.device();
        let ordinal = usize::try_from(device.0)
            .map_err(|_| Error::Invalid(format!("{device} names no GPU ordinal")))?;
        let split = split_region(&region, state, inputs)?;
        zero_state(split.state.as_ref(), &stream)?;

        let buffer = InputBuffer::pinned(background, device, inputs, values, slots)?;
        let preparing = Context::meta(Some(addresses(&split.allocator)));
        let stream_owner = markers.as_ref().map(|m| {
            Arc::new(update::StreamGuard::new(
                Arc::clone(m),
                device,
                stream.raw(),
            ))
        });
        let launching = Context::new(
            ordinal,
            stream.clone(),
            Arc::clone(&kernels),
            split.allocator,
        );
        launching.set_call_state(split.state);
        let cuda = Self::build_cuda(
            launching,
            stream.clone(),
            stream,
            region,
            markers,
            stream_owner,
        );

        Ok(Self {
            device: Some(cuda),
            profile: Context::meta(None),
            preparing,
            inputs,
            slots,
            input_block: RefCell::new(Some(split.inputs)),
            launch_barrier: RefCell::new(None),
            extra_launch_barriers: RefCell::new(Vec::new()),
            eager_staging: RefCell::new(VecDeque::new()),
            shadow_graphs: RefCell::new(std::collections::HashMap::new()),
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

        // Capture beside serving runs at least priority so live serving compute (`serving_priority`)
        // always wins GPU scheduling slots; graphs captured here still replay on `cuda.replays_on`.
        let stream = Stream::with_least_priority(cuda.stream.device())?;
        // The capture context lends the call state the launching context does
        // (`Context::beside`), so the split's own lease of it goes unused.
        let split = split_region(&cuda.region, self.state_bytes(), self.inputs)?;
        let graphs = Self {
            device: Some(Self::build_cuda(
                cuda.launching.beside(stream.clone())?,
                stream,
                cuda.replays_on.clone(),
                cuda.region.clone(),
                cuda.markers.clone(),
                None,
            )),
            profile: Context::meta(None),
            preparing: Context::meta(Some(addresses(&split.allocator))),
            inputs: self.inputs,
            slots: 1,
            input_block: RefCell::new(Some(split.inputs)),
            launch_barrier: RefCell::new(None),
            extra_launch_barriers: RefCell::new(Vec::new()),
            eager_staging: RefCell::new(VecDeque::new()),
            shadow_graphs: RefCell::new(std::collections::HashMap::new()),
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

    /// Graphs of a planning walk, for the planning instance of the runner's forward
    /// (`Runner::capturer`): their input tensors and allocator region are the runner's planning
    /// region, which the first planning graphs of these graphs make, sized for `captured`, the
    /// buckets the runner captures and so plans ([`Graphs::planning_peak`]), and every later
    /// one shares, held for as long as any of them (the planning region of the standing update
    /// room, `docs/configuration.md`). Each planning walk walks under a planning context
    /// ([`ops::Context::planning`]) whose runs execute on a dedicated non-blocking stream of its
    /// own, isolated from the runner's serving stream (module documentation). Graphs that hold no
    /// device give graphs that hold none, whose planning walks plan nothing.
    ///
    /// # Errors
    ///
    /// When the stream, a group's side stream, the page-locked input buffer or the planning walk's
    /// device memory cannot be created.
    pub fn planning(&self, background: &platform::Background, captured: &[Bucket]) -> Result<Self> {
        let Some(cuda) = &self.device else {
            return self.beside();
        };

        let state = self.state.borrow();
        let kernels = Arc::clone(&state.serving);
        let values = self.input_peak();
        // Planning walks run at least priority so native shape-tuning kernels yield to live
        // serving compute (`serving_priority`). `Context::planning` sets `device: None` and never
        // issues H2D DMA from the input buffer, so ordinary host memory suffices with zero pinned
        // slabs and zero stream events.
        let stream = Stream::with_least_priority(cuda.stream.device())?;
        let buffer = InputBuffer::host(self.inputs, values, 1)?;

        let memory = self.planning_region(background, captured)?;
        let planning = Self::build_cuda(
            cuda.launching.beside(stream.clone())?,
            stream,
            cuda.replays_on.clone(),
            cuda.region.clone(),
            cuda.markers.clone(),
            None,
        );
        *planning.planning.borrow_mut() = Some(memory);
        let graphs = Self {
            device: Some(planning),
            profile: Context::meta(None),
            preparing: Context::meta(None),
            inputs: self.inputs,
            slots: 1,
            // No input tensor of a planning walk's forward lies anywhere until it plans.
            input_block: RefCell::new(None),
            launch_barrier: RefCell::new(None),
            extra_launch_barriers: RefCell::new(Vec::new()),
            eager_staging: RefCell::new(VecDeque::new()),
            shadow_graphs: RefCell::new(std::collections::HashMap::new()),
            arena: RefCell::new(None),
            state: RefCell::new(State::new(kernels, Some(buffer))),
        };
        self.apply_splits(&graphs)?;
        // A planning walk's input values are bounded by the profiled forwards' ([`Graphs::input_peak`]).
        graphs.adopt_profiles(&self.profiles());
        Ok(graphs)
    }

    /// The runner's planning region (`update::PlanningRegion`): the one the rank's load planning
    /// pass grew ([`Graphs::hold_planning`]), or else made once, by the first planning graphs of
    /// these graphs, as large as a planning of any bucket of `captured` needs
    /// ([`Graphs::planning_peak`]); shared by
    /// every later one, so no generation that plans within it allocates or releases it beside
    /// the serving graphs (the standing update room's planning region,
    /// `docs/configuration.md`). Graphs of a shape hold theirs from [`Graphs::over`] on.
    ///
    /// The region holds what the planning walks walk, the captured buckets' forwards, and not the
    /// runner's region, which is sized for the widest step the deployment's options allow: a
    /// generation whose buckets outgrow it states a larger one in what it takes beside serving
    /// before it plans (`Worker::measure`, `Worker::profile`).
    ///
    /// # Errors
    ///
    /// Graphs that hold no device, or memory that cannot be allocated.
    fn planning_region(
        &self,
        background: &platform::Background,
        captured: &[Bucket],
    ) -> Result<Arc<update::PlanningRegion>> {
        let cuda = self.cuda()?;
        let mut held = cuda.planning.borrow_mut();
        if let Some(region) = held.as_ref() {
            return Ok(Arc::clone(region));
        }

        let bytes = self.planning_peak(captured);
        let region = Arc::new(update::PlanningRegion::new(
            background,
            cuda.stream.device(),
            usize::try_from(bytes)
                .map_err(|_| Error::Invalid("a region past the address space".into()))?,
        )?);
        tracing::info!(
            device = ?cuda.stream.device(),
            bytes,
            region = cuda.region.bytes(),
            buckets = captured.len(),
            "the runner's planning region holds its captured buckets"
        );
        *held = Some(Arc::clone(&region));
        Ok(region)
    }

    /// Graphs of a rank's load planning pass, over `stream` with `kernels`, for a forward
    /// instance of the rank's runner whose input tensors take `inputs` bytes, after the start's
    /// one profile pass (`profiles`) and before the division of the GPU's quota: each bucket the
    /// runner captures is walked under a planning context ([`Graphs::plan`]) in a planning region
    /// made here growing, as large as the input tensors to begin with, which grows on demand to
    /// the exact byte count any plan entry requests (`ops::plan::NEED_SCRATCH`,
    /// `update::PlanningRegion`) and covers the captured buckets' measured forward peak
    /// (`Graphs::planning_peak`) before settling, with no rounding or margin. What the walks
    /// reached sizes the runner's region ([`Profiles::plan_peaks`]),
    /// and the region they grew is the planning region the rank's worker keeps
    /// ([`Graphs::hold_planning`]), measured with the process when the quota is divided. `region`
    /// is a region an earlier pass of the rank grew and settled, which the walks take instead of a
    /// new one: a rank whose division chose fewer request slots plans its runner of those again
    /// within it.
    ///
    /// # Errors
    ///
    /// When the stream's device names no GPU ordinal, or the page-locked input buffer or the
    /// region cannot be allocated.
    pub(crate) fn load_planning(
        background: &platform::Background,
        stream: Stream,
        kernels: Arc<Generation>,
        inputs: u64,
        profiles: &Profiles,
        region: Option<Arc<update::PlanningRegion>>,
    ) -> Result<Self> {
        let device = stream.device();
        let ordinal = usize::try_from(device.0)
            .map_err(|_| Error::Invalid(format!("{device} names no GPU ordinal")))?;

        let region = match region {
            Some(region) => region,
            None => {
                let bytes = inputs.next_multiple_of(ALIGNMENT).max(ALIGNMENT);
                Arc::new(update::PlanningRegion::growing(
                    background,
                    device,
                    usize::try_from(bytes)
                        .map_err(|_| Error::Invalid("a region past the address space".into()))?,
                )?)
            }
        };

        // The launching context launches nothing: it holds the runner's splits and groups, which
        // each walk's planning context takes, over no memory of its own. `Context::planning` never
        // issues H2D DMA from the input buffer, so ordinary host memory avoids touching pinned
        // slabs entirely.
        let buffer = InputBuffer::host(inputs, profiles.input_peak, 1)?;
        let mut cuda = Self::build_cuda(
            Context::new(
                ordinal,
                stream.clone(),
                Arc::clone(&kernels),
                Lease::empty(),
            ),
            stream.clone(),
            stream,
            region.lease(),
            None,
            None,
        );
        cuda.load_planning = true;
        *cuda.planning.borrow_mut() = Some(region);
        let graphs = Self {
            device: Some(cuda),
            profile: Context::meta(None),
            preparing: Context::meta(None),
            inputs,
            slots: 1,
            input_block: RefCell::new(None),
            launch_barrier: RefCell::new(None),
            extra_launch_barriers: RefCell::new(Vec::new()),
            eager_staging: RefCell::new(VecDeque::new()),
            shadow_graphs: RefCell::new(std::collections::HashMap::new()),
            arena: RefCell::new(None),
            state: RefCell::new(State::new(kernels, Some(buffer))),
        };
        graphs.adopt_profiles(profiles);
        Ok(graphs)
    }

    /// The planning region these graphs hold: a load planning pass's
    /// ([`Graphs::load_planning`]) as its walks grew it so far. `None` for graphs that hold none.
    pub(crate) fn planning_held(&self) -> Option<Arc<update::PlanningRegion>> {
        self.device.as_ref()?.planning.borrow().clone()
    }

    /// Makes `plan`, what the rank's load planning pass did, these serving graphs': its region
    /// is the runner's planning region from here on, which every planning graphs of these graphs
    /// share ([`Graphs::planning`]), and its kernels and buckets wait for the worker's capture
    /// thread ([`Graphs::take_load_plan`]). Graphs that hold no device hold none.
    pub(crate) fn hold_planning(&self, plan: LoadPlan) {
        if let Some(cuda) = &self.device {
            *cuda.planning.borrow_mut() = Some(plan.region);
            *cuda.load_plan.borrow_mut() = Some((plan.used, plan.buckets));
        }
    }

    /// Takes what the rank's load planning pass planned on the device, the native kernels whose
    /// first use it planned and the buckets it walked ([`Graphs::hold_planning`]): `None` once
    /// taken, and for graphs that never held it.
    pub(crate) fn take_load_plan(&self) -> Option<(FirstUses, Vec<Bucket>)> {
        self.device.as_ref()?.load_plan.borrow_mut().take()
    }

    /// The bytes of planning region a planning walk of any bucket of `captured` walks in
    /// ([`Graphs::plan`]), whose addresses its forward takes and whose memory its runs write: one
    /// alignment unit for an unaligned start, the input tensors, and the furthest byte of the allocator's region the profiled forward of any of them reached.
    /// A bucket these graphs hold no profile of counts as the furthest any profiled forward
    /// reached ([`Graphs::peak`]). Zero for no bucket.
    pub fn planning_peak(&self, captured: &[Bucket]) -> u64 {
        if captured.is_empty() {
            return 0;
        }

        let state = self.state.borrow();
        let furthest = state.profiles.peak.max(self.profile.peak());
        let reached = captured
            .iter()
            .map(|bucket| state.profiles.peak_of(bucket).unwrap_or(furthest))
            .max()
            .unwrap_or(0);

        self.inputs.next_multiple_of(ALIGNMENT) + reached
    }

    /// The GPU these graphs issue on; `None` for graphs that hold no device.
    pub(crate) fn gpu(&self) -> Option<platform::DeviceId> {
        self.device.as_ref().map(|cuda| cuda.stream.device())
    }

    /// The bytes of the planning region these graphs hold ([`Graphs::planning`]); zero while
    /// they hold none, and for graphs that hold no device.
    pub(crate) fn planning_bytes(&self) -> u64 {
        self.device.as_ref().map_or(0, |cuda| {
            cuda.planning
                .borrow()
                .as_ref()
                .map_or(0, |held| held.bytes())
        })
    }

    /// Whether the planning region these graphs hold holds a planning walk of a forward that
    /// reached `peak` bytes of the allocator's region ([`Graphs::forward_launches`]), after their
    /// input tensors; every forward does for graphs that hold no device, whose planning walks plan
    /// nothing.
    pub(crate) fn plans(&self, peak: u64) -> bool {
        if self.device.is_none() {
            return true;
        }

        self.inputs.next_multiple_of(ALIGNMENT) + peak <= self.planning_bytes()
    }

    /// Graphs of another shape of the runner, in these graphs' place (`Runner::reshape`): a
    /// kernel generation that captures the runner's graphs for other buckets or candidates lays
    /// its input tensors and its allocations out otherwise. Their forwards issue on
    /// the same stream, through the same groups, expert exchange and expert load, under
    /// `kernels`, the generation's; `inputs` is the bytes of the shape's input tensors, which lie
    /// at the start of `region`, the allocator's region following them, and `values` and the
    /// input buffer are as [`Graphs::new`] takes them. `planning` is the bytes of planning
    /// region the planning walks of the shape's captured buckets walk in, as its measure stated
    /// them ([`Graphs::planning_peak`]); zero for graphs that plan nothing.
    ///
    /// `region` is these graphs' own when it is `None`: the two shapes' graphs replay on one
    /// stream, in turn, so they address one region as two generations' graphs of a bucket do,
    /// and they take the one block of call state at its start, which every launch leaves zero.
    /// A region of the shape's own holds `state` bytes of call state at its start, zeroed on the
    /// stream before any forward of the shape reads them; `state` is ignored for `None`, and a
    /// call of the shape that keeps more state than its block holds is refused at its capture.
    /// The new graphs hold no graph: each bucket of the shape is captured for them under
    /// `kernels` and installed as a warm-up installs one ([`Graphs::install`]), and they serve once
    /// the runner switched to the shape ([`Graphs::take_over`]). Graphs that hold no device give
    /// graphs that hold none.
    ///
    /// # Errors
    ///
    /// When the region cannot hold the input tensors, or the page-locked input buffer or the
    /// shape's own planning region cannot be allocated.
    pub fn over(
        &self,
        background: &platform::Background,
        kernels: Arc<Generation>,
        region: Option<Lease>,
        inputs: u64,
        (values, planning, state): (u64, u64, u64),
    ) -> Result<Self> {
        let Some(cuda) = &self.device else {
            return self.measuring(kernels, inputs);
        };

        let split = match region.as_ref() {
            None => split_region(&cuda.region, self.state_bytes(), inputs)?,
            Some(region) => {
                let split = split_region(region, state, inputs)?;
                // Nothing computes in a region of the shape's own yet: its state is zeroed
                // before any of its forwards is issued on the stream.
                zero_state(split.state.as_ref(), &cuda.stream)?;
                split
            }
        };
        let region = region.unwrap_or_else(|| cuda.region.clone());
        let buffer =
            InputBuffer::pinned(background, cuda.stream.device(), inputs, values, self.slots)?;
        let preparing = Context::meta(Some(addresses(&split.allocator)));
        let launching = cuda.launching.over(split.allocator)?;
        launching.set_kernels(Arc::clone(&kernels));
        launching.set_call_state(split.state);

        // The runner's planning region, held from the worker's start, is the standing update
        // room's: a shape whose planning walks it holds plans in it, so it allocates no
        // planning memory beside serving. A shape whose captured buckets outgrow it takes a
        // planning region of its own, which its measure counted in what the generation takes
        // beside serving (`Worker::measure`), and which serves the generations after it once
        // the shape commits.
        let held = cuda
            .planning
            .borrow()
            .as_ref()
            .filter(|held| held.bytes() >= planning)
            .map(Arc::clone);
        let standing = match held {
            Some(held) => Some(held),
            None if planning > 0 => Some(Arc::new(update::PlanningRegion::new(
                background,
                cuda.stream.device(),
                usize::try_from(planning)
                    .map_err(|_| Error::Invalid("a region past the address space".into()))?,
            )?)),
            None => None,
        };
        let device = Self::build_cuda(
            launching,
            cuda.stream.clone(),
            cuda.replays_on.clone(),
            region,
            cuda.markers.clone(),
            cuda.stream_owner.clone(),
        );
        *device.planning.borrow_mut() = standing;

        let graphs = Self {
            device: Some(device),
            profile: Context::meta(None),
            preparing,
            inputs,
            slots: self.slots,
            input_block: RefCell::new(Some(split.inputs)),
            launch_barrier: RefCell::new(self.launch_barrier.borrow().clone()),
            extra_launch_barriers: RefCell::new(self.extra_launch_barriers.borrow().clone()),
            // Graphs of a shape stage through a buffer of their own, made when they first
            // stage, rather than the serving graphs' buffer a serving call may be using.
            eager_staging: RefCell::new(VecDeque::new()),
            shadow_graphs: RefCell::new(std::collections::HashMap::new()),
            arena: RefCell::new(self.arena.borrow().clone()),
            state: RefCell::new(State::new(kernels, Some(buffer))),
        };
        self.apply_splits(&graphs)?;
        Ok(graphs)
    }

    /// Attaches a local-group launch barrier keyed by scheduler `batch.id` so every local rank of
    /// a TP group enters `cuGraphLaunch` together under the process-wide collective submission
    /// gate.
    pub(crate) fn set_launch_barrier(&self, barrier: Arc<LaunchBarrier>) {
        *self.launch_barrier.borrow_mut() = Some((barrier, AlignKey::Batch));
    }

    /// Attaches an expert-union launch barrier keyed by the union's agreed `round`
    /// ([`Graphs::set_align_step`]) so every local rank of the union (including dedicated expert
    /// ranks in separate worker groups) finishes lazy graph instantiation and enters
    /// `cuGraphLaunch` together under `platform::driver_gate`.
    pub(crate) fn set_union_launch_barrier(&self, barrier: Arc<LaunchBarrier>) {
        *self.launch_barrier.borrow_mut() = Some((barrier, AlignKey::Union));
    }

    /// Returns the local collective launch barrier attached to these graphs, if any.
    #[cfg(test)]
    pub(crate) fn launch_barrier(&self) -> Option<Arc<LaunchBarrier>> {
        self.launch_barrier
            .borrow()
            .as_ref()
            .map(|(barrier, _)| Arc::clone(barrier))
    }

    /// Registers an additional batch-keyed collective launch barrier owned by this runner (for
    /// example, a media runner's per-function barrier) so failure aborts and worker shutdown
    /// cover it even before that function selects it as the active barrier.
    pub(crate) fn register_launch_barrier(&self, barrier: Arc<LaunchBarrier>) {
        let mut extras = self.extra_launch_barriers.borrow_mut();
        if !extras.iter().any(|held| Arc::ptr_eq(held, &barrier)) {
            extras.push(barrier);
        }
    }

    /// Clears the active launch barrier and any armed alignment step before a replay that runs
    /// without a local collective rendezvous.
    pub(crate) fn clear_launch_barrier(&self) {
        *self.launch_barrier.borrow_mut() = None;
        self.state.borrow_mut().align_step = None;
    }

    /// Returns every distinct local collective launch barrier associated with these graphs
    /// (both the active barrier and any additional registered barriers).
    pub(crate) fn all_launch_barriers(&self) -> Vec<Arc<LaunchBarrier>> {
        let mut barriers = Vec::new();
        if let Some((active, _)) = self.launch_barrier.borrow().as_ref() {
            barriers.push(Arc::clone(active));
        }
        for barrier in self.extra_launch_barriers.borrow().iter() {
            if !barriers.iter().any(|held| Arc::ptr_eq(held, barrier)) {
                barriers.push(Arc::clone(barrier));
            }
        }
        barriers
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

    /// As [`Graphs::measuring`], but uses a workspace-sizing context on these graphs' device
    /// stream when present ([`Graphs::sizing`]) so each profiled bucket's peak includes exact
    /// native `hlse_plan` workspaces (`Tensor::temporary`) without allocating GPU memory or
    /// launching kernels.
    ///
    /// # Errors
    ///
    /// As [`Graphs::set_axes`].
    pub fn measuring_workspaces(&self, kernels: Arc<Generation>, inputs: u64) -> Result<Self> {
        let graphs = match &self.device {
            Some(cuda) => Self::sizing(cuda.stream.clone(), kernels, inputs),
            None => Self::meta(kernels, inputs),
        };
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

    /// The bytes of device state the runner's native calls keep from one launch to the next
    /// ([`ops::compute::state`]): the block at the start of its region, or for graphs that hold
    /// no device what their profiles state ([`Graphs::profiles`]), which a workspace-sizing
    /// profile run measures ([`Graphs::measuring_workspaces`]) and a meta one states as none.
    pub(crate) fn state_bytes(&self) -> u64 {
        match &self.device {
            Some(cuda) => cuda.launching.call_state().map_or(0, |state| state.bytes()),
            None => self.profiles().state,
        }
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

    /// Whether these graphs serve or capture forwards on a device: `true` for serving, capture
    /// and beside-serving graphs, `false` for meta graphs ([`Graphs::meta`]) and load-planning
    /// graphs ([`Graphs::load_planning`]), whose launching context holds no region and which only
    /// walk forwards under a planning context.
    pub(crate) fn serves_device(&self) -> bool {
        self.device.as_ref().is_some_and(|cuda| !cuda.load_planning)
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
            return Ok(ops::meta_at(ALIGNMENT + offset, shape, dtype)?);
        };
        let bytes = (shape.elem_count() as u64)
            * ops::abi::bytes(dtype).ok_or_else(|| {
                Error::Invalid(format!("an input of {} elements", ops::abi::name(dtype)))
            })?;
        let lease = block.slice(offset, bytes)?;

        // SAFETY: the lease lies in the input block at the start of the runner's region, which
        // only the copies the runner's graphs issue write, or in the input block of a planning
        // region while a walk holds it, which nothing writes.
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

    /// The pending work of everything issued on these graphs' stream so far (forwards, device
    /// table writes, resets): a point recorded behind it, observed with the work it ends. Graphs
    /// that hold no device issue nothing, and their work has no point.
    ///
    /// # Errors
    ///
    /// The driver's refusal to record the point.
    pub fn behind(&self) -> Result<Event<Pending>> {
        let points = match &self.device {
            Some(cuda) => vec![platform::Point::record(&cuda.stream)?],
            None => Vec::new(),
        };
        Ok(Event::pending((), Vec::new(), points))
    }

    /// Like [`Graphs::behind`], but records a blocking-sync point (`CU_EVENT_BLOCKING_SYNC`) so a
    /// background waiter sleeps instead of spinning a host CPU core while the stream finishes.
    ///
    /// # Errors
    ///
    /// The driver's refusal to record the point.
    pub fn behind_blocking(&self) -> Result<Event<Pending>> {
        let points = match &self.device {
            Some(cuda) => vec![platform::Point::record_blocking(&cuda.stream)?],
            None => Vec::new(),
        };
        Ok(Event::pending((), Vec::new(), points))
    }

    /// The observed end of everything issued on these graphs' stream so far ([`Graphs::behind`]).
    ///
    /// # Errors
    ///
    /// The driver's refusal to record the point, or a device fault reported for the work.
    pub fn observe(&self) -> Result<Event<Completed>> {
        Ok(self.behind()?.wait()?)
    }

    /// States the step the next replay or eager forward of these graphs is: its batch's
    /// number. The forward is then issued between the step's two range markers, the end marker
    /// right behind its last launch, which name the step the stamps between them belong to.
    /// Without range markers in the process, or while no generation places probe points, nothing
    /// is launched.
    pub(crate) fn mark_step(&self, step: u64) {
        let mut state = self.state.borrow_mut();
        state.step = Some(step);
        if !matches!(
            self.launch_barrier.borrow().as_ref(),
            Some((_, AlignKey::Union))
        ) {
            state.align_step = Some(step);
        }
    }

    /// Arms the collective launch barrier's step key for the next [`Graphs::replay`] without
    /// altering profiling step markers ([`Graphs::mark_step`]). Used by expert-union members so
    /// every entering and joining rank aligns on the union's agreed `round`.
    pub(crate) fn set_align_step(&self, step: u64) {
        self.state.borrow_mut().align_step = Some(step);
    }

    /// Consumes the armed collective launch barrier step key without clearing the profiling step
    /// marker (`state.step`). Used when a caller enters [`LaunchBarrier::enter_consensus`]
    /// directly and then delegates to [`Graphs::replay_with_permit`] or
    /// [`Graphs::run_eager_with_permit`].
    pub(crate) fn take_align_step(&self) -> Option<u64> {
        self.state.borrow_mut().align_step.take()
    }

    /// Aborts any unconsumed launch-barrier step after a failure before `cuGraphLaunch`.
    ///
    /// For a union-keyed barrier this aborts only an already-agreed union round armed via
    /// [`Graphs::set_align_step`], never a batch id from before union agreement; for a
    /// batch-keyed TP barrier it falls back to `batch_step` so failures before `mark_step` still
    /// wake peers.
    pub(crate) fn abort_pending_launch(&self, batch_step: Option<u64>) {
        let pending = self.state.borrow_mut().align_step.take();
        let active = self.launch_barrier.borrow().clone();
        if let Some((barrier, scope)) = active.as_ref() {
            let step = match scope {
                AlignKey::Batch => pending.or(batch_step),
                AlignKey::Union => pending,
            };
            if let Some(step) = step {
                barrier.abort_step(step);
            }
        }
        if let Some(step) = pending.or(batch_step) {
            for barrier in self.extra_launch_barriers.borrow().iter() {
                if active
                    .as_ref()
                    .is_some_and(|(current, _)| Arc::ptr_eq(current, barrier))
                {
                    continue;
                }
                barrier.abort_step(step);
            }
        }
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
        let result = bracket(&cuda.stream, cuda.markers.as_deref(), step, run)?;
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

    /// Drains and returns the symmetric buffer reservations the profile runs on these graphs'
    /// meta profile context recorded: a profile run makes no buffer (`ops::collective::symmetric`),
    /// so its caller, background work, makes them in canonical order
    /// ([`ops::collective::commit_symmetric`]).
    pub(crate) fn take_deferred_profile_symmetric(
        &self,
    ) -> Vec<ops::collective::DeferredSymmetric> {
        self.profile.take_deferred_symmetric()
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
    fn profile(&self, runner: &dyn Forward, bucket: &Bucket) -> Result<Vec<LaunchRecord>> {
        let kernels = Arc::clone(&self.state.borrow().serving);
        self.profile_for(runner, bucket, &kernels)
    }

    /// Profiles `bucket` under an explicit kernel `generation` (used both by [`Self::profile`]
    /// with `state.serving` and by [`Self::capture`] when capturing an unprofiled or
    /// generation-invalidated cold bucket).
    fn profile_for(
        &self,
        runner: &dyn Forward,
        bucket: &Bucket,
        kernels: &Arc<Generation>,
    ) -> Result<Vec<LaunchRecord>> {
        self.profile_with_kernels(bucket, Arc::clone(kernels), runner.packages(), || {
            let outputs = runner.forward(bucket)?;
            let bytes = outputs_bytes(&outputs);
            let mut state = self.state.borrow_mut();
            state.profiles.outputs = state.profiles.outputs.max(bytes);
            Ok(())
        })
    }

    /// Profiles `bucket` by running `run` under the meta profile context, which the generation
    /// these graphs serve keys, with `packages` entered ([`computing`]): its launches are `bucket`'s launch table, its input copies its
    /// copies, and the layouts it writes join [`Graphs::written_layouts`]. The resident shadow
    /// sandbox profiles its probe steps this way, each a whole step and its logits
    /// (`ModelRunner::shadow_forward`), so every kernel the step launches is resolved.
    ///
    /// # Errors
    ///
    /// What `run` refuses.
    pub(crate) fn profile_with(
        &self,
        bucket: &Bucket,
        packages: Arc<dyn ops::Packages>,
        run: impl FnOnce() -> Result<()>,
    ) -> Result<Vec<LaunchRecord>> {
        // The meta context keys every launch against the generation these graphs serve, so a
        // profile after a generation update compiles the updated sources, not the startup ones.
        let kernels = Arc::clone(&self.state.borrow().serving);
        self.profile_with_kernels(bucket, kernels, packages, run)
    }

    fn profile_with_kernels(
        &self,
        bucket: &Bucket,
        kernels: Arc<Generation>,
        packages: Arc<dyn ops::Packages>,
        run: impl FnOnce() -> Result<()>,
    ) -> Result<Vec<LaunchRecord>> {
        let generation = kernels.number();
        self.profile.set_kernels(kernels);
        self.profile.reset();
        self.profile.record_launches();
        let forward = computing(Some(&self.profile), packages, run);
        let (table, _, shadow) = shadowed(self.profile.take_launches());
        let copies = self.profile.take_input_copies();
        forward?;
        let written = self.profile.take_written_layouts();
        let reached = self.profile.reached();

        self.keep_profile(bucket, (&table, &copies), generation, (shadow, reached));
        self.state
            .borrow_mut()
            .profiles
            .extend_written_layouts(written);
        Ok(table)
    }

    /// What the profile runs of these graphs found of every bucket ([`Profiles`]), those they
    /// adopted included.
    pub fn profiles(&self) -> Profiles {
        let mut profiles = self.state.borrow().profiles.clone();
        profiles.peak = profiles.peak.max(self.profile.peak());
        profiles.input_peak = profiles.input_peak.max(self.profile.input_peak());
        // A workspace-sizing profile ([`Graphs::sizing`]) asks each native call's plan entry,
        // which states the device state the call keeps as well as its workspace.
        if let Some(planner) = self.profile.planner() {
            profiles.state = profiles.state.max(planner.planned().state);
        }
        profiles
    }

    /// Takes `profiles`, the result of a profile run of the same runner over graphs that hold no
    /// device, as these graphs' own: a bucket's launch table does not depend on where its forward
    /// allocates or on how many units the rank's cache holds, so the start profiles once, before
    /// it sizes the rank's pools, and the serving graphs, their capture instances and their
    /// captures read that pass ([`Graphs::capture`] checks every capture against it).
    pub fn adopt_profiles(&self, profiles: &Profiles) {
        let mut state = self.state.borrow_mut();
        let default_generation = state.serving.number();
        state.profiles.adopt(profiles, default_generation);
    }

    /// Stamps every currently populated bucket launch table in these graphs as verified for
    /// `generation` (used when handing a candidate `Change::Model` capture instance profiled
    /// under `keyed(serving, sources)` to the capture thread for `next`).
    pub(crate) fn stamp_profile_generation(&self, generation: u64) {
        self.state
            .borrow_mut()
            .profiles
            .stamp_table_generation(generation);
    }

    /// Promotes a capture or planning `Graphs` instance to match the newly committed `serving`
    /// generation and `profiles`, releasing references to superseded kernel generations and
    /// pruning stale bucket tables cleared by [`Graphs::commit`].
    pub(crate) fn promote_committed(&self, serving: Arc<Generation>, profiles: Profiles) {
        let number = serving.number();
        let mut state = self.state.borrow_mut();
        state.generations.clear();
        state.generations.insert(number, Arc::clone(&serving));
        state.serving = serving;
        state.refresh_captured_count();
        state.lifecycle = hlse_core::graph_lease::GraphLifecycle::new(number);
        state.staged_profiles = None;
        state.profiles = profiles;
    }

    /// Keeps `bucket`'s profile: its launch table, the bound of its input copies, the most one
    /// compared call of it carves (`shadow`) and the furthest byte of the allocator's region its
    /// forward reached (`reached`).
    fn keep_profile(
        &self,
        bucket: &Bucket,
        (table, copies): (&[LaunchRecord], &Copies),
        generation: u64,
        (shadow, reached): ((u64, u64), u64),
    ) {
        self.state.borrow_mut().profiles.record(
            bucket,
            table.to_vec(),
            generation,
            shadow,
            input_bound(copies),
            reached,
        );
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
                let allocator =
                    split_region(&cuda.region, self.state_bytes(), self.inputs)?.allocator;
                // A meta context's addresses are values no launch reads, so the measure counts
                // from the region's first byte without an upper bound (capped below `u64::MAX` to
                // avoid overflow when adding tensor offsets).
                const UNBOUNDED_META_SPAN: u64 = u64::MAX / 4;
                let start = allocator.address();
                Context::meta(Some(start..start.saturating_add(UNBOUNDED_META_SPAN)))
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
        // Retain symmetric buffer reservations recorded by this meta forward on `self.profile` so
        // `commit_symmetric` (during generation preparation or `capture`) materializes any newly
        // introduced or resized buffers even when `has_table_for` skips `profile_for`.
        self.profile
            .record_deferred_symmetric(context.take_deferred_symmetric());
        // The context ran this one forward: its peak is the bucket's.
        let reached = context.peak();
        self.keep_profile(
            bucket,
            (&table, &copies),
            kernels.number(),
            (shadow, reached),
        );
        self.state
            .borrow_mut()
            .profiles
            .written_layouts
            .extend(written);
        let launches = Launches {
            table,
            prints,
            copies,
        };
        Ok((launches, reached))
    }

    /// Whether a forward that reached `peak` bytes of the allocator's region ([`Graphs::forward_launches`])
    /// allocates within the runner's region; every forward does for graphs that hold no device.
    pub fn holds(&self, peak: u64) -> Result<bool> {
        match &self.device {
            Some(cuda) => {
                let allocator =
                    split_region(&cuda.region, self.state_bytes(), self.inputs)?.allocator;
                Ok(peak <= allocator.bytes())
            }
            None => Ok(true),
        }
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
        // Clear any previously prepared step first so a failure never leaves stale prepared state.
        self.state.borrow_mut().prepared = None;
        let bytes = bytes.min(self.inputs);
        let slot = self.fill_slot_sized(bytes, fill)?;
        self.bind_prepared_slot(runner, bucket, slot, bytes)
    }

    /// Rebinds an already-filled prepared input slot to `bucket` without re-copying the input
    /// columns, recomputing host input copies when `bucket` selects a captured graph with copies.
    /// Used when an expert-union step agrees on a different capacity class after `prepare_batch`
    /// already populated the pinned input slot for the base bucket.
    pub fn rebind_prepared(&self, runner: &dyn Forward, bucket: &Bucket) -> Result<()> {
        let Some(prepared) = self.state.borrow_mut().prepared.take() else {
            return Err(Error::State(
                "rebind_prepared called without a prepared input slot",
            ));
        };
        self.bind_prepared_slot(runner, bucket, prepared.slot, prepared.copy_bytes)
    }

    fn bind_prepared_slot(
        &self,
        runner: &dyn Forward,
        bucket: &Bucket,
        slot: usize,
        bytes: u64,
    ) -> Result<()> {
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

        self.state.borrow_mut().prepared = Some(Prepared {
            bucket: bucket.clone(),
            slot,
            generation: chosen.map(|(generation, _, _)| generation),
            copy_bytes: bytes,
        });
        Ok(())
    }

    /// Clears any staged prepared input slot when a coordinated batch aborts before launch.
    pub(crate) fn clear_prepared(&self) {
        self.state.borrow_mut().prepared = None;
    }

    /// Computes a non-zero MoE `expert_exchange` sequence signature for `bucket` from its
    /// captured or profiled launch table.
    ///
    /// Phases that run the same MoE exchange collective sequence (such as `"prefill"`, `"decode"`,
    /// `"verify"`, and `"expert_join"` on one model) produce the exact same signature, while
    /// functions with distinct exchange counts produce distinct signatures. Returns `None` when
    /// `bucket` has not been profiled or no exchange module key is present in its generation.
    pub fn exchange_signature(
        &self,
        bucket: &Bucket,
        shape: &ops::moe::exchange::TransportShape,
    ) -> Option<u64> {
        let state = self.state.borrow();
        let (table, kernels): (&[ops::LaunchRecord], &ops::Generation) =
            if let Some((_, graph)) = state.chosen(bucket, state.stamp) {
                (&graph.table, graph.kernels.as_ref())
            } else if let Some(profile) = state.profiles.buckets.get(bucket)
                && let Some(table) = profile.table.as_deref()
            {
                let generation = profile
                    .table_generation
                    .and_then(|g| state.generations.get(&g))
                    .unwrap_or(&state.serving);
                (table, generation.as_ref())
            } else if let Some((table, generation)) =
                state.profiles.buckets.iter().find_map(|(b, p)| {
                    (b.function == bucket.function)
                        .then(|| {
                            let table = p.table.as_deref()?;
                            let generation = p
                                .table_generation
                                .and_then(|g| state.generations.get(&g))
                                .unwrap_or(&state.serving);
                            Some((table, generation.as_ref()))
                        })
                        .flatten()
                })
            {
                (table, generation)
            } else {
                return None;
            };
        let key = ops::moe::exchange::Transport::module_key(kernels, shape).ok()?;
        let count = table
            .iter()
            .filter(|record| record.key.module_keys.contains(&key))
            .count() as u64;
        Some((count << 1) | 1)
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
        self.state.borrow_mut().prepared = None;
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

        self.state.borrow_mut().prepared = Some(Prepared {
            bucket: bucket.clone(),
            slot,
            generation: Some(generation),
            copy_bytes: 0,
        });
        Ok(true)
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

        // Complete all fallible host preparation (input-copy validation, host values binding, and
        // region/arena lease acquisition) BEFORE entering the collective launch barrier so a local
        // error wakes peer ranks cleanly instead of stranding them inside a collective.
        let copy_batch = self.prepare_eager_copies(slot, copy_bytes)?;
        self.lend_values(&cuda.launching, slot)?;
        let held = self.launch_leases(cuda)?;

        let (step, align) = self.take_launch_meta();
        let barrier = self
            .launch_barrier
            .borrow()
            .as_ref()
            .map(|(barrier, _)| Arc::clone(barrier));
        // Rendezvous all local TP ranks and acquire `CAPTURE_PLAN_GATE (Side B) -> GATE (Side A)`
        // BEFORE issuing H2D input copies or launching eager collective kernels, matching
        // `Graphs::replay` so peer aborts leave zero stale writes and `cuLibraryLoadData` /
        // `cuGraphInstantiateWithFlags` / stream capture cannot deadlock against eager collectives.
        let launch_permit = match (align, barrier) {
            (Some(align), Some(barrier)) => Some(barrier.enter_eager(align)?),
            _ => None,
        };
        self.launch_eager_prepared(
            cuda,
            runner,
            bucket,
            (slot, step),
            (held, copy_batch),
            launch_permit,
        )
    }

    /// Executes an already-prepared step eagerly under `launch_permit` (or a solo collective
    /// eager scope when no multi-rank barrier permit is held), honoring the step's generation
    /// stamp (`computes_at`) across steady, preparing, and trial phases.
    fn launch_eager_prepared(
        &self,
        cuda: &Cuda,
        runner: &dyn Forward,
        bucket: &Bucket,
        (slot, step): (usize, Option<u64>),
        (mut held, copy_batch): (Event<Recording>, platform::CopyBatch),
        launch_permit: Option<barrier::LaunchPermit>,
    ) -> Result<Vec<Tensor>> {
        let _solo_eager = launch_permit.is_none().then(|| {
            platform::driver_gate::GroupHold::enter(platform::driver_gate::GroupMode::Eager)
        });

        let (serving_gen, target_gen) = {
            let state = self.state.borrow();
            let target = state.computes_at(bucket, state.stamp);
            let swapped = (target != state.serving.number())
                .then(|| state.generations.get(&target).cloned())
                .flatten();
            (Arc::clone(&state.serving), swapped)
        };

        let copied = copy_batch.submit(&cuda.stream)?;
        // The forward's launches hold the region and the arena until the device ran them, not
        // until the host call returns. Join copies before swapping kernels so an early `?` never
        // runs while `cuda.launching` holds a temporary generation.
        held.join(copied)?;

        struct KernelRestore<'a> {
            context: &'a Context,
            restore: Option<Arc<Generation>>,
        }
        impl Drop for KernelRestore<'_> {
            fn drop(&mut self) {
                if let Some(previous) = self.restore.take() {
                    self.context.set_kernels(previous);
                }
            }
        }
        let kernel_restore = KernelRestore {
            context: &cuda.launching,
            restore: target_gen.as_ref().map(|_| Arc::clone(&serving_gen)),
        };
        if let Some(target) = target_gen {
            cuda.launching.set_kernels(target);
        }
        cuda.launching.reset();
        let outputs = bracket(&cuda.stream, cuda.markers.as_deref(), step, || {
            computing(Some(&cuda.launching), runner.packages(), || {
                runner.forward(bucket)
            })
        });
        drop(kernel_restore);
        drop(held);
        drop(_solo_eager);
        drop(launch_permit);
        let outputs = outputs?;

        // The forward's own copies read the slot, so the slot is free only behind them.
        self.with_buffer(|buffer| buffer.release(slot, &cuda.stream))?;
        let traced_outputs = outputs.as_deref().unwrap_or(&[]);
        cuda.traced_forward(traced_outputs, None)?;
        cuda.done.record(&cuda.stream)?;

        // A forward that ran launched what the bucket's profile run did.
        if outputs.is_ok() {
            Self::record_eager_forward(&mut self.state.borrow_mut(), bucket);
        }
        outputs
    }

    /// The page-locked bytes an eager run asked for `bytes` of staging carves ([`Graphs::run_eager`]):
    /// at least what any profiled forward of these graphs copies from the host
    /// ([`Graphs::input_peak`]), in whole [`ALIGNMENT`] units.
    pub(crate) fn eager_staging(&self, bytes: u64) -> u64 {
        bytes
            .max(self.input_peak())
            .max(ALIGNMENT)
            .checked_next_multiple_of(ALIGNMENT)
            .unwrap_or(u64::MAX)
    }

    /// The host bytes an eager run of `compute` stages ([`Graphs::run_eager`]): `compute` runs
    /// once under the meta context that states a forward's host values ([`Graphs::prepare_inputs`]),
    /// which launches and copies nothing, and the bytes are where its last host-to-device copy
    /// ends, as an eager run lays its copies out in the staging. A measurement of the exact
    /// request a later eager run of the same shapes makes, which calls no driver.
    ///
    /// # Errors
    ///
    /// What `compute` refuses.
    pub(crate) fn eager_inputs<T, E>(
        &self,
        packages: Arc<dyn ops::Packages>,
        compute: impl FnOnce() -> std::result::Result<T, E>,
    ) -> Result<u64>
    where
        Error: From<E>,
    {
        let kernels = Arc::clone(&self.state.borrow().serving);
        self.preparing.set_kernels(kernels);
        self.preparing.reset();
        let ran = computing(Some(&self.preparing), packages, compute).map_err(Error::from);
        let copies = self.preparing.take_input_copies();
        ran?;
        Ok(copies
            .iter()
            .map(|copy| copy.offset().saturating_add(copy.bytes()))
            .max()
            .unwrap_or(0))
    }

    /// Runs an uncaptured closure eagerly under this graph runner's launching context and stream
    /// (falling back to direct execution when these graphs hold no device), with `packages`, the
    /// modules of the model the runner computes with, entered ([`computing`]). Every eager run is
    /// lent a page-locked staging buffer sized to at least `staging_bytes` and [`Graphs::input_peak`]
    /// (aligned to [`ALIGNMENT`]), protected by a stream-ordered event so this call returns
    /// asynchronously without synchronizing the stream. An eager run is a step's, so the buffer is
    /// a completed earlier run's or one carved from the page-locked memory the rank reserved for
    /// its steps ([`platform::PinnedBuffer::carve`]): it calls no driver.
    ///
    /// # Errors
    ///
    /// What the forward fails with, [`platform::Error::PinnedReserve`] when the reservation holds
    /// no room for the staging, or the driver's refusal of a launch or an event.
    pub fn run_eager<T, E>(
        &self,
        packages: Arc<dyn ops::Packages>,
        staging_bytes: usize,
        f: impl FnOnce() -> std::result::Result<T, E>,
    ) -> Result<T>
    where
        Error: From<E>,
    {
        self.run_eager_with_permit(packages, staging_bytes, None, f)
    }

    /// Runs `f` eagerly under the launching context, reusing an already-acquired collective
    /// [`LaunchPermit`] (holding [`platform::driver_gate::GroupMode::Eager`] acquired after
    /// [`LaunchBarrier::enter_consensus`]) when `permit` is `Some`, or acquiring a solo
    /// [`platform::driver_gate::GroupHold`] when `permit` is `None`.
    pub(crate) fn run_eager_with_permit<T, E>(
        &self,
        packages: Arc<dyn ops::Packages>,
        staging_bytes: usize,
        permit: Option<&LaunchPermit>,
        f: impl FnOnce() -> std::result::Result<T, E>,
    ) -> Result<T>
    where
        Error: From<E>,
    {
        let Ok(cuda) = self.cuda() else {
            return computing(None, packages, f).map_err(Error::from);
        };
        // Reclaim completed staging buffers (returning unneeded slices straight back to the
        // reserved pool) and reuse a completed buffer that fits; when every retained buffer is
        // still in flight on `cuda.stream`, carve a fresh one from the reservation without
        // blocking the worker thread.
        let staging_bytes =
            usize::try_from(self.eager_staging(staging_bytes as u64)).unwrap_or(usize::MAX);
        let mut reused: Option<Arc<platform::PinnedBuffer>> = None;
        {
            let mut staging = self.eager_staging.borrow_mut();
            let mut idx = 0;
            while idx < staging.len() {
                if staging[idx].1.is_complete()? {
                    if let Some((held, _)) = staging.remove(idx)
                        && reused.is_none()
                        && held.len() >= staging_bytes
                    {
                        reused = Some(held);
                    }
                } else {
                    idx += 1;
                }
            }
        }
        let buf = match reused {
            Some(held) => held,
            None => Arc::new(platform::PinnedBuffer::carve_read_only(
                cuda.stream.device(),
                staging_bytes,
            )?),
        };
        // SAFETY: `buf` stays alive and exclusively owned by this context until withdrawn below;
        // every async copy from it holds its lease, and `pending` guards reuse on a later call.
        unsafe {
            cuda.launching
                .set_input_buffer(buf.as_ptr(), buf.len() as u64, Some(buf.lease()))
        }?;
        cuda.launching.reset();
        let held = self.launch_leases(cuda)?;
        // Multi-rank collective callers pass a `LaunchPermit` whose shared `GroupHold(Eager)` was
        // acquired strictly after all local peers passed `LaunchBarrier::enter_consensus`
        // (preserving `LaunchBarrier (0) < GATE (4)`). Solo callers enter `GroupHold` locally.
        let _eager_scope = permit.is_none().then(|| {
            platform::driver_gate::GroupHold::enter(platform::driver_gate::GroupMode::Eager)
        });
        let out = computing(Some(&cuda.launching), packages, f).map_err(Error::from);
        drop(_eager_scope);
        drop(held);
        // SAFETY: null withdraws the staging buffer pointer from the launching context; any async
        // copies already queued on `cuda.stream` hold `buf.lease()` inside `pending`.
        let cleared = unsafe {
            cuda.launching
                .set_input_buffer(std::ptr::null_mut(), 0, None)
        };
        let point = platform::Point::record_blocking(&cuda.stream);
        if let Ok(point) = point {
            let pending = Event::pending((), vec![buf.lease()], vec![point]);
            self.eager_staging.borrow_mut().push_back((buf, pending));
        } else {
            // If recording the point failed, synchronize before dropping `buf` so no in-flight copy
            // reads freed host memory.
            let _ = cuda.stream.synchronize();
            point?;
        }
        cleared?;
        cuda.traced_forward(&[], None)?;
        cuda.done.record(&cuda.stream)?;
        out
    }

    /// Constructs the CUDA launching side over `region` with fresh completion and load cells.
    fn build_cuda(
        launching: Context,
        stream: Stream,
        replays_on: Stream,
        region: Lease,
        markers: Option<Arc<crate::profiling::markers::Markers>>,
        stream_owner: Option<Arc<update::StreamGuard>>,
    ) -> Cuda {
        Cuda {
            launching,
            stream,
            replays_on,
            markers,
            stream_owner,
            region,
            done: CudaEvent::new(EventFlags::default()),
            planning: RefCell::new(None),
            load_plan: RefCell::new(None),
            load: RefCell::new(None),
            load_planning: false,
        }
    }

    /// Copies these graphs' axis splits onto `target`'s profile and preparing meta contexts.
    fn apply_splits(&self, target: &Self) -> Result<()> {
        let splits = self.splits()?;
        target.profile.set_axes(splits.clone())?;
        target.preparing.set_axes(splits)?;
        Ok(())
    }

    /// Counts an eager forward's profiled launches into `state`.
    fn record_eager_forward(state: &mut State, bucket: &Bucket) {
        let launched = state
            .profiles
            .table(bucket)
            .map_or(0, |table| table.len() as u64);
        state.counts.record_eager(bucket, launched);
    }

    /// Transfers settled serving counters from `from` into `self`.
    fn transfer_runtime_state(&self, from: &Self) {
        if let (Some(cuda), Some(held)) = (&self.device, &from.device) {
            let counters = held.load.borrow_mut().take();
            *cuda.load.borrow_mut() = counters;
        }
        let held = &mut *from.state.borrow_mut();
        held.settle();
        let ids = &held.ids;
        let transferred_uses: Vec<(Bucket, u64)> = held
            .uses
            .drain()
            .filter_map(|(bid, count)| ids.get(bid).map(|b| (b.clone(), count)))
            .collect();
        let mut state = self.state.borrow_mut();
        state.uses.clear();
        for (bucket, count) in transferred_uses {
            let bid = state.intern_bucket(&bucket);
            state.uses.insert(bid, count);
        }
        state.counts.take_settled_from(&mut held.counts);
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
        Ok(needs_generation_capture(
            &profiled,
            held,
            serving,
            next,
            self.device.as_ref().and_then(|c| c.markers.as_deref()),
        ))
    }

    /// Re-profiles `bucket` against `runner` under `next` when no profile is held for `next`'s
    /// generation or the held profile references kernel keys absent from `next` (for example, an
    /// uncaptured or `evict_unused`-dropped bucket whose cached profile was recorded under a prior
    /// generation). Callers still invoke [`Self::first_uses`] afterwards, so a generation that
    /// genuinely lacks a kernel launched by `runner` is still refused.
    pub(crate) fn refresh_profile_if_stale(
        &self,
        runner: &dyn Forward,
        bucket: &Bucket,
        serving: Option<&Generation>,
        next: &Arc<Generation>,
    ) -> Result<()> {
        let stale = {
            let state = self.state.borrow();
            match state.profiles.table_entry(bucket) {
                None => true,
                Some((table_gen, profiled)) => {
                    table_gen != Some(next.number())
                        || self
                            .verify_generation_launches(bucket, profiled, serving, next)
                            .is_err()
                }
            }
        };
        if stale {
            self.forward_launches(runner, bucket, next)?;
        }
        Ok(())
    }

    /// The native kernels `bucket`'s forward launches under `next` whose first use has not run on
    /// the device (`used`, [`FirstUses`]): a planning walk of the bucket ([`Graphs::plan`]) plans
    /// them before its capture, and the caller records them in `used` once it did. Empty when
    /// every kernel the bucket launches is a cubin or was planned before, which a capture records
    /// as it is: a native entry builds its runner, allocates its workspace and tunes its tactics
    /// at its first use on a device, once per kernel. Checks that `next` holds every kernel the bucket launches.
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
            .table(bucket)
            .map(<[LaunchRecord]>::to_vec)
            .ok_or_else(|| Error::Invariant(format!("bucket {bucket} was not profiled")))?;
        self.verify_generation_launches(bucket, &profiled, serving, next)?;

        Ok(first_uses(&profiled, next, used))
    }

    /// Checks that `next` supplies every kernel `bucket` launches on this device (or every kernel
    /// `serving` held for graphs without a device).
    fn verify_generation_launches(
        &self,
        bucket: &Bucket,
        profiled: &[LaunchRecord],
        serving: Option<&Generation>,
        next: &Generation,
    ) -> Result<()> {
        for record in profiled {
            let launched = self.device.is_some()
                || serving.is_some_and(|serving| serving.contains(&record.key));
            if launched && !next.contains(&record.key) {
                return Err(Error::Interface(format!(
                    "generation {} holds no kernel of `{}` for `{}`, which bucket \
                     {bucket} launches",
                    next.number(),
                    record.operator,
                    record.key,
                )));
            }
        }
        Ok(())
    }

    /// Plans `bucket` under `kernels`: its forward is walked once over idle inputs
    /// ([`Forward::idle_inputs`]) under a planning context ([`ops::Context::planning`]), which
    /// hands each native call to its module's plan entry, so a later capture of the bucket finds
    /// every piece of host work its launches would do on their first use of a shape done. The
    /// walk launches nothing of the forward, issues no copy and meets no other rank; an entry's
    /// runs execute on these planning graphs' dedicated stream, isolated from serving replays, and
    /// write in the planning region these graphs hold ([`Graphs::planning`]), which no replay
    /// reads. Returns once the stream ran them. Graphs that hold no device plan nothing.
    ///
    /// # Errors
    ///
    /// When these graphs hold no planning region, the forward or a plan entry fails, or the
    /// driver refuses a wait.
    pub fn plan(
        &self,
        background: &platform::Background,
        runner: &dyn Forward,
        bucket: &Bucket,
        kernels: &Arc<Generation>,
    ) -> Result<PlanCost> {
        let region = match &self.device {
            Some(cuda) => cuda.planning.borrow().clone().ok_or(Error::State(
                "the graphs are not planning graphs and hold no memory to plan in",
            ))?,
            None => return Ok(PlanCost::default()),
        };
        self.walk(background, runner, bucket, kernels, &region, || {
            runner.forward(bucket).map(drop)
        })
    }

    /// Ensures this sanitizer runner owns its private [`update::PlanningRegion`], allocating it
    /// off-window before any serving-quiescent planning walk so `plan_shadow_bucket_once` never
    /// triggers a Storage Server VMM allocation while overlapping serving workers are parked.
    pub(crate) fn ensure_shadow_planning_region(
        &self,
        background: &platform::Background,
    ) -> Result<Option<Arc<update::PlanningRegion>>> {
        let Some(cuda) = &self.device else {
            return Ok(None);
        };
        let mut held = cuda.planning.borrow_mut();
        match held.as_ref() {
            Some(region) => Ok(Some(Arc::clone(region))),
            None => {
                let bytes = self.inputs.next_multiple_of(ALIGNMENT).max(ALIGNMENT);
                let region = Arc::new(update::PlanningRegion::growing(
                    background,
                    cuda.stream.device(),
                    usize::try_from(bytes)
                        .map_err(|_| Error::Invalid("a region past the address space".into()))?,
                )?);
                *held = Some(Arc::clone(&region));
                Ok(Some(region))
            }
        }
    }

    /// Runs a single planning walk of `bucket` inside an already-allocated `region` without ever
    /// growing `region` (so zero Storage Server VMM allocations occur while overlapping serving
    /// workers are parked in a quiescent `SanitizerSlot` window).
    ///
    /// Returns `Ok(Ok(cost))` when planning succeeded, `Ok(Err(wanted))` when a plan entry
    /// requested a larger scratch region of `wanted` bytes (caller must grow `region` outside the
    /// quiescent window via [`update::PlanningRegion::grow_to`] and retry), or `Err(error)` on any
    /// other failure.
    pub(crate) fn plan_shadow_bucket_once(
        &self,
        background: &platform::Background,
        runner: &dyn Forward,
        bucket: &Bucket,
        kernels: &Arc<Generation>,
        region: &Arc<update::PlanningRegion>,
        mut forward: impl FnMut() -> Result<()>,
    ) -> Result<std::result::Result<PlanCost, u64>> {
        if self.device.is_none() {
            return Ok(Ok(PlanCost::default()));
        }
        // Hold `CAPTURE_PLAN_GATE` Side B once across the entire per-bucket shadow planning walk:
        // this runs inside a quiescent serving micro-window (`with_quiescent_serving_devices`), so
        // acquiring it per-op would let concurrent background graph captures interleave between
        // dozens of layers and stall parked serving workers for hundreds of milliseconds.
        let _plan_gate = platform::driver_gate::enter_plan("shadow_plan");
        let walked = self.walk_once(background, runner, bucket, kernels, region, &mut forward);
        if let Some(wanted) = region.take_wanted() {
            return Ok(Err(wanted));
        }
        walked.map(Ok)
    }

    /// The planning walk of `bucket` under `kernels` in `region` ([`Graphs::plan`]): `forward`
    /// computes the bucket's forward under the walk's planning context. The input tensors these
    /// graphs held before the walk are theirs again after it.
    ///
    /// A plan entry that asks a growing region for more scratch than it holds is refused, since
    /// the walk's forward holds no capability to allocate, and the region records the exact
    /// bytes asked for ([`update::PlanningRegion::take_wanted`]). This background work then
    /// grows the region to them and walks the bucket again; every such round grows the region
    /// past what an entry was refused, so the walks end once no entry asks for more.
    fn walk(
        &self,
        background: &platform::Background,
        runner: &dyn Forward,
        bucket: &Bucket,
        kernels: &Arc<Generation>,
        region: &Arc<update::PlanningRegion>,
        mut forward: impl FnMut() -> Result<()>,
    ) -> Result<PlanCost> {
        loop {
            let walked = self.walk_once(background, runner, bucket, kernels, region, &mut forward);
            let Some(wanted) = region.take_wanted() else {
                return walked;
            };
            // The walk returned its turn once the device passed every run it wrote in the
            // region, so the growth replaces memory nothing on the device writes.
            let _turn = service::lock(&region.turn);
            region.grow(background, wanted)?;
        }
    }

    /// One walk of [`Graphs::walk`] in `region` as it stands.
    fn walk_once(
        &self,
        background: &platform::Background,
        runner: &dyn Forward,
        bucket: &Bucket,
        kernels: &Arc<Generation>,
        region: &Arc<update::PlanningRegion>,
        forward: &mut dyn FnMut() -> Result<()>,
    ) -> Result<PlanCost> {
        let cuda = self.cuda()?;
        let began = std::time::Instant::now();
        // The region is this walk's until the device passed the runs it wrote there, which each
        // entry that ran something waits for (`ops::plan::Planner`).
        let _turn = service::lock(&region.turn);
        // The walk's input tensors lie at the region's start and its allocations follow them,
        // unbounded: no entry reads an address of the walk (`ops::plan`), and the scratch its
        // runs write is the region, which grows to what the walk reached while it grows.
        let memory = region.lease();
        // A walk launches nothing, so it lays out no call state: its calls' plan entries state
        // the bytes ([`PlanCost::planned`]) and the runs they enqueue keep theirs in scratch.
        let Split {
            inputs: block,
            allocator,
            ..
        } = split_region(&memory, 0, self.inputs)?;
        // A planning instance holds no input tensors outside a walk; the sanitizer's graphs hold
        // their runner's, which their captures read once the walk ends.
        let held = self.input_block.borrow_mut().replace(block);
        let scratch = Arc::new(update::WalkScratch {
            region: Arc::clone(region),
        });

        // The forward computes its host values from the columns of an idle step, lent as a meta
        // forward's are; `Context::planning` sets `device: None` and copies none of them to the
        // device, so the slot needs no stream release event and any growth uses the background
        // general pool rather than reserved serving staging.
        let slot =
            self.fill_slot_background(background, |columns| runner.idle_inputs(bucket, columns))?;
        let planning =
            cuda.launching
                .planning(cuda.stream.clone(), allocator.address(), scratch)?;
        planning.set_kernels(Arc::clone(kernels));
        let lent = self.lend_values(&planning, slot);

        let walked = lent.and_then(|()| computing(Some(&planning), runner.packages(), forward));
        // The input tensors lie in the region as it stood: a region grown since is the one the
        // next walk takes.
        *self.input_block.borrow_mut() = held;
        walked?;

        let planned = planning
            .planner()
            .map(|planner| planner.planned())
            .unwrap_or_default();
        Ok(PlanCost {
            walk: began.elapsed(),
            planned,
            reached: planning.reached(),
        })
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
        background: &platform::Background,
        runner: &dyn Forward,
        bucket: &Bucket,
        kernels: &Arc<Generation>,
    ) -> Result<Graph> {
        // A bucket captured without a profile run for `kernels`' generation is profiled here: its
        // keys and peaks are then known, and the capture is checked against them like any other.
        if !self
            .state
            .borrow()
            .profiles
            .has_table_for(bucket, kernels.number())
        {
            self.profile_for(runner, bucket, kernels)?;
        }
        // A profile run records the symmetric buffers its forward reaches and makes none; the
        // captured forward launches over them, so the capture makes what the bucket's profile
        // runs recorded first, in canonical order.
        let deferred = self.profile.take_deferred_symmetric();
        if !deferred.is_empty() {
            ops::collective::commit_symmetric(background, deferred)?;
        }

        let slot =
            self.fill_slot_background(background, |columns| runner.idle_inputs(bucket, columns))?;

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
                wanted: false,
            });
        };

        self.capture_cuda(background, cuda, runner, bucket, kernels, slot)
    }

    /// Records `bucket`'s CUDA graph on `cuda`'s capturing stream, with the launch table, the
    /// fingerprints and the host-to-device input copies its forward records, and verifies the
    /// table against the bucket's profile.
    fn capture_cuda(
        &self,
        background: &platform::Background,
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

        // The operator library records the forward's launches on the capturing stream, the
        // launching context's, and takes its graph breaks.
        let began = Instant::now();
        let captured = computing(Some(&cuda.launching), runner.packages(), || {
            // The memory trace names the arena views this capture takes by the graph.
            let _traced = platform::trace::capture(
                cuda.stream.device().0,
                cuda.region.ptr().address(),
                bucket,
                kernels.number(),
            );
            capture::capture(background, || {
                // A captured forward carries the range markers of the modules it enters and the
                // probes of the kernels its generation places, which every replay then runs; the
                // process's markers are a profiler only while the stream captures.
                cuda.launching
                    .set_profiler(cuda.markers.as_ref().and_then(|markers| {
                        markers.profiler(&cuda.stream, &cuda.replays_on, kernels.number())
                    }));
                runner.forward(bucket)
            })
        });
        let capture = began.elapsed();
        cuda.launching.set_profiler(None);

        // The context allocates over the runner's region as a meta forward over it does, so the
        // fingerprints of the captured launches are those a generation's examination of the
        // bucket states ([`Graphs::examine`]).
        let (table, prints, _) = shadowed(cuda.launching.take_launches());
        let copies = cuda.launching.take_input_copies();
        let (recording, outputs) = captured?;

        self.check_profile(bucket, &table)?;

        // The recording is instantiated by background work before the bucket replays
        // ([`Graphs::plan_instantiate`]), which states the instantiation's costs.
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
            wanted: false,
        })
    }

    /// Prepares inputs, stages H2D copies onto the sanitizer stream, and binds `kernels` onto the
    /// launching context ahead of a dispatched eager or offline-diagnostic sanitizer forward.
    /// Pair every call with [`Self::finish_shadow_step`] to restore context state, release the
    /// input buffer slot, synchronize once, and check sticky device faults.
    pub(crate) fn begin_shadow_step(
        &self,
        runner: &dyn Forward,
        bucket: &Bucket,
        kernels: Arc<Generation>,
        fill: impl FnOnce(&mut [u8]) -> Result<()>,
    ) -> Result<ShadowStepPrep> {
        self.prepare_inputs(runner, bucket, fill)?;
        let (slot, _, copy_bytes) = self.take_prepared(bucket)?;
        let cuda = self.cuda()?;
        let serving = Arc::clone(&self.state.borrow().serving);

        // The copies hold the slot and the input tensors until the device passes them.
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
        let held = self.launch_leases(cuda)?;
        Ok(ShadowStepPrep {
            slot,
            serving,
            load,
            stream: cuda.stream.clone(),
            held,
        })
    }

    /// Executes an eager sanitizer forward body on the launching context under `watch` (called
    /// on the overlapping serving worker thread inside `Job::SanitizerSlot` when a serving route
    /// shares the GPU, or on the sanitizer rank thread when none does).
    pub(crate) fn execute_shadow_eager_body<T>(
        &self,
        runner: &dyn Forward,
        watch: Arc<dyn ops::Profiler>,
        run: impl FnOnce(&Stream) -> Result<T>,
    ) -> Result<T> {
        let cuda = self.cuda()?;
        cuda.launching.set_profiler(Some(watch));
        let result = computing(Some(&cuda.launching), runner.packages(), || {
            run(&cuda.stream)
        });
        cuda.launching.set_profiler(None);
        result
    }

    /// Executes an offline per-operator diagnostic forward body on the launching context under
    /// `comparison` (called either directly or via `Job::SanitizerSlot`).
    pub(crate) fn execute_shadow_diagnostic_body(
        &self,
        runner: &dyn Forward,
        bucket: &Bucket,
        comparison: Arc<std::sync::Mutex<ops::Comparison>>,
    ) -> Result<()> {
        let cuda = self.cuda()?;
        cuda.launching.set_comparison(Some(comparison));
        let result = computing(Some(&cuda.launching), runner.packages(), || {
            runner.forward(bucket).map(drop)
        });
        cuda.launching.set_comparison(None);
        result
    }

    /// Completes a shadow step prepared by [`Self::begin_shadow_step`]: runs `read` on the
    /// sanitizer stream after `launch_result` succeeds, restores the launching context's serving
    /// kernels and expert load counters, releases the input buffer slot, synchronizes the
    /// sanitizer stream once, and checks sticky device faults.
    pub(crate) fn finish_shadow_step<T>(
        &self,
        runner: &dyn Forward,
        prep: ShadowStepPrep,
        launch_result: Result<()>,
        read: impl FnOnce(&Stream) -> Result<T>,
    ) -> Result<T> {
        let cuda = self.cuda()?;
        drop(prep.held);
        let read_result = launch_result.and_then(|()| {
            cuda.traced_forward(&[], None)?;
            computing(Some(&cuda.launching), runner.packages(), || {
                read(&cuda.stream)
            })
        });
        cuda.launching.set_kernels(prep.serving);
        cuda.launching.set_expert_load(prep.load);

        let released = self.with_buffer(|buffer| buffer.release(prep.slot, &cuda.stream));
        let recorded = cuda.done.record(&cuda.stream);
        let synced = cuda.stream.synchronize();
        let value = read_result?;
        released?;
        recorded?;
        synced?;
        check_sticky(&cuda.stream)?;
        Ok(value)
    }

    /// Captures and instantiates a sanitizer CUDA graph for `(bucket, kernels.number())` on this
    /// runner's least-priority primary-context stream using `fill` (typically idle inputs) and
    /// `capture_fn` (`ModelRunner::shadow_forward`), caching the executable for repeated
    /// [`Self::run_shadow_graphed`] replays. The caller planned the bucket first
    /// ([`Self::plan_shadow_bucket`]), as a serving bucket is planned before its capture.
    ///
    /// # Errors
    ///
    /// When these graphs hold no device, capture is refused by a kernel or backend, or graph
    /// instantiation fails. Callers treat capture refusal as a clean fallback to
    /// [`Self::run_shadow_eager`].
    pub(crate) fn capture_shadow_bucket(
        &self,
        background: &platform::Background,
        runner: &dyn Forward,
        bucket: &Bucket,
        kernels: Arc<Generation>,
        fill: impl FnOnce(&mut [u8]) -> Result<()>,
        capture_fn: impl FnOnce() -> Result<Option<(Tensor, Tensor)>>,
    ) -> Result<()> {
        let key = (bucket.clone(), kernels.number());
        if self.shadow_graphs.borrow().contains_key(&key) {
            return Ok(());
        }
        let cuda = self.cuda()?;
        // Graph capture writes host staging and records `InputCopy` metadata without executing any
        // H2D DMA on `cuda.stream`, so the slot needs no stream release event and any fallback
        // growth uses the background general pool rather than reserved serving staging.
        let slot = self.fill_slot_background(background, fill)?;
        let serving = Arc::clone(&self.state.borrow().serving);
        let load = cuda.launching.expert_load();
        cuda.launching.set_expert_load(None);
        cuda.launching.set_kernels(Arc::clone(&kernels));
        self.lend_values(&cuda.launching, slot)?;
        cuda.launching.reset();
        cuda.launching.record_launches();

        let captured = computing(Some(&cuda.launching), runner.packages(), || {
            capture::capture(background, capture_fn)
        });
        let (table, _, _) = shadowed(cuda.launching.take_launches());
        let copies = cuda.launching.take_input_copies();
        cuda.launching.set_kernels(serving);
        cuda.launching.set_expert_load(load);
        let (recording, outputs) = captured?;

        let mut executable = Executable::new(recording, kernels_of(&kernels, &table)?);
        let _ = executable.refresh(background)?;
        self.shadow_graphs.borrow_mut().insert(
            key,
            ShadowGraph {
                executable: Arc::new(executable),
                copies,
                kernels,
                outputs,
            },
        );
        Ok(())
    }

    /// Returns whether a captured sanitizer CUDA graph is cached for `(bucket, generation)`.
    pub(crate) fn has_shadow_graph(&self, bucket: &Bucket, generation: u64) -> bool {
        self.shadow_graphs
            .borrow()
            .contains_key(&(bucket.clone(), generation))
    }

    /// Releases all cached sanitizer CUDA graphs so graph executables and their held kernel images
    /// drop promptly before teardown or generation discard.
    pub(crate) fn clear_shadow_graphs(&self) {
        self.shadow_graphs.borrow_mut().clear();
    }

    /// Evicts cached sanitizer CUDA graphs belonging to `generation` while keeping pinned Gen 0
    /// `GoldenRef` graphs intact.
    pub(crate) fn evict_shadow_generation(&self, generation: u64) {
        self.shadow_graphs
            .borrow_mut()
            .retain(|(_, gen_id), _| *gen_id != generation);
    }

    /// Replays a cached sanitizer CUDA graph for `(bucket, kernels.number())` over the inputs
    /// written by `fill`, dispatching the pure `'static + Send` `cuGraphLaunch` closure through
    /// `dispatch_launch` (hardware-fenced on the overlapping serving worker thread via
    /// `Job::SanitizerSlot` when a serving route shares the GPU, or directly on the sanitizer
    /// thread when none does), then invokes `read_outputs` on the cached output tensors,
    /// synchronizes the sanitizer stream once, and checks sticky device errors.
    pub(crate) fn run_shadow_graphed<T>(
        &self,
        background: &platform::Background,
        runner: &dyn Forward,
        (bucket, kernels): (&Bucket, Arc<Generation>),
        (fill, prepare_forward): (
            impl FnOnce(&mut [u8]) -> Result<()>,
            impl FnOnce() -> Result<()>,
        ),
        dispatch_launch: impl FnOnce(
            Stream,
            platform::driver_gate::GroupMode,
            Box<dyn FnOnce() -> Result<()> + Send>,
        ) -> Result<()>,
        read_outputs: impl FnOnce(Option<&(Tensor, Tensor)>, &Stream) -> Result<T>,
    ) -> Result<T> {
        let cuda = self.cuda()?;
        let key = (bucket.clone(), kernels.number());

        let (needs_refresh, copies, graph_kernels) = {
            let graphs = self.shadow_graphs.borrow();
            let graph = graphs.get(&key).ok_or_else(|| {
                Error::Invariant(format!(
                    "bucket {bucket} generation {} has no cached sanitizer graph",
                    key.1
                ))
            })?;
            (
                graph.executable.needs_refresh(),
                graph.copies.clone(),
                Arc::clone(&graph.kernels),
            )
        };
        if needs_refresh {
            let mut graphs = self.shadow_graphs.borrow_mut();
            if let Some(graph) = graphs.get_mut(&key) {
                if let Some(exec) = Arc::get_mut(&mut graph.executable) {
                    let _ = exec.refresh(background)?;
                } else {
                    let mut cloned = graph.executable.clone_for_instantiation()?;
                    let _ = cloned.refresh(background)?;
                    graph.executable = Arc::new(cloned);
                }
            }
        }

        let slot = self.fill_slot(fill)?;
        if !copies.is_empty() {
            self.preparing.set_kernels(Arc::clone(&graph_kernels));
            self.lend_values(&self.preparing, slot)?;
            self.preparing.reset();
            self.preparing.record_launches();
            let forward = computing(Some(&self.preparing), runner.packages(), prepare_forward);
            let _ = self.preparing.take_launches();
            let prepared = self.preparing.take_input_copies();
            forward?;
            check_prepared_copies(bucket, &prepared, &copies)?;
        }

        let _copied = self.with_buffer(|buffer| {
            buffer.issue(
                slot,
                &cuda.stream,
                self.inputs_at().as_ref(),
                self.inputs,
                &copies,
            )
        })?;
        self.lend_values(&cuda.launching, slot)?;

        let serving = Arc::clone(&self.state.borrow().serving);
        let load = cuda.launching.expert_load();
        cuda.launching.set_expert_load(None);
        cuda.launching.set_kernels(graph_kernels);
        cuda.launching.reset();
        let held = self.launch_leases(cuda)?;

        let executable = {
            let graphs = self.shadow_graphs.borrow();
            let graph = graphs.get(&key).ok_or_else(|| {
                Error::Invariant(format!(
                    "bucket {bucket} generation {} disappeared before sanitizer graph launch",
                    key.1
                ))
            })?;
            Arc::clone(&graph.executable)
        };
        let launch_stream = cuda.stream.clone();
        let launching = cuda.launching.clone();
        let packages = runner.packages();
        let launch_result = dispatch_launch(
            cuda.stream.clone(),
            platform::driver_gate::GroupMode::GraphSubmit,
            Box::new(move || {
                let backend = backend(&launch_stream)?;
                computing(Some(&launching), packages, || executable.launch(&*backend))
            }),
        );
        drop(held);

        let read_result = launch_result.and_then(|()| {
            cuda.traced_forward(&[], None)?;
            let graphs = self.shadow_graphs.borrow();
            let outputs = graphs.get(&key).and_then(|graph| graph.outputs.as_ref());
            computing(Some(&cuda.launching), runner.packages(), || {
                read_outputs(outputs, &cuda.stream)
            })
        });
        cuda.launching.set_kernels(serving);
        cuda.launching.set_expert_load(load);

        let released = self.with_buffer(|buffer| buffer.release(slot, &cuda.stream));
        let recorded = cuda.done.record(&cuda.stream);
        let synced = cuda.stream.synchronize();
        let value = read_result?;
        released?;
        recorded?;
        synced?;
        check_sticky(&cuda.stream)?;
        Ok(value)
    }

    // ---- What the public operations share ----

    /// The device side, or the refusal of graphs that hold none.
    fn cuda(&self) -> Result<&Cuda> {
        self.device
            .as_ref()
            .ok_or(Error::State("these graphs hold no device"))
    }

    /// The serving compute stream of these graphs (`None` on meta graphs).
    pub(crate) fn serving_stream(&self) -> Option<Stream> {
        self.device.as_ref().map(|cuda| cuda.stream.clone())
    }

    /// Waits for the device to pass everything issued on these graphs' stream (forwards, device
    /// table writes, and counter reads), before graphs or backing memory are released.
    fn settle(&self) -> Result<()> {
        if let Some(cuda) = &self.device {
            cuda.stream.synchronize()?;
        }
        // Drain observed stream items in `GraphLifecycle` so `stream_queue` stays bounded and
        // every dropped launched graph transitions to observed and returns its leases.
        let mut state = self.state.borrow_mut();
        state.stream_drains.reset();
        while state.pass_one_stream_item() {}
        Ok(())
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
    ) -> Result<MetaForward> {
        context.reset();
        if record {
            context.record_launches();
        }

        let forward = computing(Some(context), runner.packages(), || runner.forward(bucket));

        let (table, prints, shadow) = match record {
            true => shadowed(context.take_launches()),
            false => (Vec::new(), Vec::new(), (0, 0)),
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

    /// Background counterpart of [`Self::fill_slot`] for planning and capture paths holding
    /// `&Background`, growing via the general pinned pool rather than reserved serving staging.
    fn fill_slot_background(
        &self,
        background: &platform::Background,
        fill: impl FnOnce(&mut [u8]) -> Result<()>,
    ) -> Result<usize> {
        let len = self.inputs as usize;

        self.with_buffer(|buffer| {
            let slot = buffer.acquire_background(background)?;
            fill(&mut buffer.columns_mut(slot)[..len])?;
            Ok(slot)
        })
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
        let prepared = self.take_step(bucket)?;
        Ok((prepared.slot, prepared.generation, prepared.copy_bytes))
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
    fn check_profile(&self, bucket: &Bucket, table: &[LaunchRecord]) -> Result<()> {
        let state = self.state.borrow();
        let Some(profiled) = state.profiles.table(bucket) else {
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

/// What a meta forward of a bucket states ([`Graphs::meta_forward`]): its launch table, the
/// fingerprint of each entry, its input copies, and, of its calls compared one at a time, the
/// most one carves from a shadow region and the most page-locked bytes one's comparison holds.
type MetaForward = (Vec<LaunchRecord>, Vec<u64>, Copies, (u64, u64));

/// The bytes a step's readback takes for `outputs`: each output's bytes from an [`ALIGNMENT`]
/// boundary, as the readback lays them out one after another.
pub(super) fn outputs_bytes(outputs: &[Tensor]) -> u64 {
    outputs
        .iter()
        .map(|output| {
            output
                .dtype()
                .storage_bytes(output.elem_count())
                .and_then(|bytes| (bytes as u64).checked_next_multiple_of(ALIGNMENT))
                .unwrap_or(u64::MAX)
        })
        .fold(0, u64::saturating_add)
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
