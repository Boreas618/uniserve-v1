//! Graph state, generation transitions, axis configuration, and profile helpers for [`Graphs`].

use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::Arc;

use hlse_core::graph_lease::{
    BucketId, CommitPlan, GraphLifecycle, InstallOutcome, LifecycleError, LifecycleInput,
    LifecycleOutput, Phase, RollbackPlan, StreamItem, StreamItemKind,
};
use hlse_core::machine::Machine;

#[inline]
pub(super) fn lc_step(lc: &mut GraphLifecycle, input: LifecycleInput) -> LifecycleOutput {
    lc.take(input);
    let Some(out) = lc.next() else {
        unreachable!("GraphLifecycle::take must emit exactly one LifecycleOutput")
    };
    out
}

#[inline]
pub(super) fn lc_ack(
    lc: &mut GraphLifecycle,
    input: LifecycleInput,
) -> std::result::Result<(), LifecycleError> {
    match lc_step(lc, input) {
        LifecycleOutput::Ok => Ok(()),
        LifecycleOutput::Refused(err) => Err(err),
        other => unreachable!("unexpected GraphLifecycle output {other:?}"),
    }
}

#[inline]
pub(super) fn lc_install(
    lc: &mut GraphLifecycle,
    input: LifecycleInput,
) -> std::result::Result<InstallOutcome, LifecycleError> {
    match lc_step(lc, input) {
        LifecycleOutput::Installed(out) => Ok(out),
        LifecycleOutput::Refused(err) => Err(err),
        other => unreachable!("unexpected GraphLifecycle output {other:?}"),
    }
}

#[inline]
pub(super) fn lc_commit(
    lc: &mut GraphLifecycle,
    generation: u64,
) -> std::result::Result<CommitPlan, LifecycleError> {
    match lc_step(lc, LifecycleInput::Commit { generation }) {
        LifecycleOutput::Committed(plan) => Ok(plan),
        LifecycleOutput::Refused(err) => Err(err),
        other => unreachable!("unexpected GraphLifecycle output {other:?}"),
    }
}

#[inline]
pub(super) fn lc_rollback(
    lc: &mut GraphLifecycle,
    generation: u64,
) -> std::result::Result<RollbackPlan, LifecycleError> {
    match lc_step(lc, LifecycleInput::Rollback { generation }) {
        LifecycleOutput::RolledBack(plan) => Ok(plan),
        LifecycleOutput::Refused(err) => Err(err),
        other => unreachable!("unexpected GraphLifecycle output {other:?}"),
    }
}

#[inline]
pub(super) fn lc_launch(
    lc: &mut GraphLifecycle,
    graph: hlse_core::graph_lease::GraphId,
) -> std::result::Result<hlse_core::graph_lease::GraphId, LifecycleError> {
    match lc_step(lc, LifecycleInput::LaunchGraph { graph }) {
        LifecycleOutput::Launched(gid) => Ok(gid),
        LifecycleOutput::Refused(err) => Err(err),
        other => unreachable!("unexpected GraphLifecycle output {other:?}"),
    }
}

#[inline]
pub(super) fn lc_pass_stream(
    lc: &mut GraphLifecycle,
) -> std::result::Result<StreamItem, LifecycleError> {
    match lc_step(lc, LifecycleInput::PassStream) {
        LifecycleOutput::Passed(item) => Ok(item),
        LifecycleOutput::Refused(err) => Err(err),
        other => unreachable!("unexpected GraphLifecycle output {other:?}"),
    }
}
use ops::allocator::ALIGNMENT;
use ops::collective::Meeting;
use ops::moe::{ExchangeTransport, ExpertLoad};
use ops::{Context, Generation, Group, LaunchRecord};
use platform::private::{self, PrivateAllocation};
use platform::{CudaEvent, DeviceId, Lease, Stream};
use proto::report::KernelLaunch;
use tensor::backend::Recording;
use tensor::{DType, Device, Tensor};

use super::capture::Executable;
use super::input_buffer::InputBuffer;
use super::load::Counters;
use super::{Axes, Bucket, Copies, Costs, FirstUses, Graphs};
use crate::error::{Error, Result};

/// Module images a retarget replaces, each with the image that replaces it.
type ImagePairs = Vec<(Arc<ops::Image>, Arc<ops::Image>)>;

/// A retarget's cloned graph templates, the images they launch, and the replaced images.
type Templates = (Box<dyn Recording>, Vec<Arc<ops::Image>>, ImagePairs);

/// The planning region of a runner's standing update room (`docs/configuration.md`): the device
/// memory a planning walk's plan entries' runs write in ([`Graphs::plan`]), which no replay reads.
/// A rank's load makes it growing, for its planning pass (`Graphs::load_planning`): when a plan
/// entry's run needs more scratch than the region holds, it states the exact byte count it needs
/// (`ops::plan::NEED_SCRATCH`), and the region grows to that exact size, so it ends as large as
/// the largest single plan entry run needs (at least the walk's input tensors), and is measured
/// with the process before the division of the GPU's quota counts it. The rank's worker then keeps
/// it, settled, for every later walk ([`PlanningRegion::settle`]). A planning walk takes the
/// region's turn for its whole use and returns it only once the device passed the runs it wrote
/// there, so no two planning walks use it at once.
///
/// Growing allocates device memory, which only background work does ([`platform::Background`]),
/// and a plan entry asks for scratch from inside the walk's forward, which holds no capability.
/// So the entry's request is refused and recorded ([`PlanningRegion::take_wanted`]); the walk's
/// caller, background work, grows the region to the recorded size and walks the bucket again
/// ([`Graphs::plan`]).
pub(crate) struct PlanningRegion {
    device: platform::DeviceId,
    /// The memory itself: replaced by a larger allocation while the region grows, between two
    /// runs of the one walk holding its turn, which waited for the runs before.
    memory: std::sync::Mutex<PrivateAllocation>,
    /// Whether a walk grows the region: during the load's planning pass alone.
    grows: std::sync::atomic::AtomicBool,
    /// The largest scratch a plan entry asked for past the region's bytes while it grows, which
    /// the walk's caller grows the region to before it walks again; zero when none asked.
    wanted: std::sync::atomic::AtomicU64,
    /// Held by the planning walk in the region, so no two use it at once.
    pub(super) turn: std::sync::Mutex<()>,
}

impl PlanningRegion {
    /// A settled region of `bytes` bytes of `device`'s memory, which background work
    /// (`background`) allocates.
    pub(super) fn new(
        background: &platform::Background,
        device: platform::DeviceId,
        bytes: usize,
    ) -> Result<Self> {
        Ok(Self {
            device,
            memory: std::sync::Mutex::new(private::allocate(background, device, bytes)?),
            grows: std::sync::atomic::AtomicBool::new(false),
            wanted: std::sync::atomic::AtomicU64::new(0),
            turn: std::sync::Mutex::new(()),
        })
    }

    /// A region of `bytes` bytes of `device`'s memory to begin with, which walks grow
    /// ([`PlanningRegion::settle`]).
    pub(super) fn growing(
        background: &platform::Background,
        device: platform::DeviceId,
        bytes: usize,
    ) -> Result<Self> {
        let region = Self::new(background, device, bytes)?;
        region
            .grows
            .store(true, std::sync::atomic::Ordering::Release);
        Ok(region)
    }

    /// Ends the region's growth: its size stays what the walks so far grew it to.
    pub(crate) fn settle(&self) {
        self.grows
            .store(false, std::sync::atomic::Ordering::Release);
    }

    /// Grows the region while it grows to at least `wanted` bytes, the exact size of the
    /// allocation that replaces it; a no-op when the region already holds `wanted` bytes, and
    /// refuses once settled (`PlanningRegion::settle`). Background work (`background`), which
    /// allocates; no walk uses the region meanwhile (its turn).
    pub(crate) fn grow_to(&self, background: &platform::Background, wanted: u64) -> Result<()> {
        let _turn = service::lock(&self.turn);
        self.grow(background, wanted)
    }

    /// The scratch a plan entry asked for past the region while it grows, which the caller of
    /// the walk that asked grows the region to ([`PlanningRegion::grow`]) before walking again;
    /// `None` when no entry asked since the last call.
    pub(super) fn take_wanted(&self) -> Option<u64> {
        match self.wanted.swap(0, std::sync::atomic::Ordering::AcqRel) {
            0 => None,
            wanted => Some(wanted),
        }
    }

    /// The bytes of the region.
    pub(crate) fn bytes(&self) -> u64 {
        service::lock(&self.memory).bytes() as u64
    }

    /// The lease of the region's memory as it stands.
    pub(super) fn lease(&self) -> Lease {
        service::lock(&self.memory).lease()
    }

    /// The lease of the region's memory when it holds `wanted` bytes, for a plan entry's run.
    /// A region that holds fewer refuses: a settled one was sized for every walk it serves (the
    /// load's planning pass, or a shape's measure, `Graphs::over`), and a growing one records
    /// `wanted` for the walk's caller to grow it to ([`PlanningRegion::take_wanted`]), since the
    /// walk holds no capability to allocate.
    fn scratch(&self, wanted: u64) -> ops::Result<Lease> {
        let memory = service::lock(&self.memory);
        let held = memory.bytes() as u64;
        if wanted <= held {
            return Ok(memory.lease());
        }
        if self.grows.load(std::sync::atomic::Ordering::Acquire) {
            self.wanted
                .fetch_max(wanted, std::sync::atomic::Ordering::AcqRel);
        }
        Err(ops::Error::OutOfMemory {
            needed: wanted,
            used: 0,
            capacity: held,
        })
    }

    /// Grows the region, while it grows, to `wanted` bytes, the exact size of the allocation
    /// that replaces it; a no-op when it holds `wanted` bytes, and a settled region smaller than
    /// `wanted` refuses. The caller holds the region's turn, and the device ran every run
    /// enqueued in the memory replaced: a lease of that memory a tensor of a walk holds keeps it
    /// until the walk ends.
    pub(super) fn grow(&self, background: &platform::Background, wanted: u64) -> Result<()> {
        let mut memory = service::lock(&self.memory);
        let held = memory.bytes() as u64;
        if wanted <= held {
            return Ok(());
        }
        if !self.grows.load(std::sync::atomic::Ordering::Acquire) {
            return Err(ops::Error::OutOfMemory {
                needed: wanted,
                used: 0,
                capacity: held,
            }
            .into());
        }
        let bytes = usize::try_from(wanted)
            .map_err(|_| Error::Invalid("a planning region past the address space".into()))?;
        *memory = private::allocate(background, self.device, bytes)?;
        Ok(())
    }
}

/// The scratch memory of one planning walk ([`ops::plan::Scratch`]): its region, grown while it
/// grows to the exact byte count each plan entry requests.
pub(super) struct WalkScratch {
    pub(super) region: Arc<PlanningRegion>,
}

impl ops::plan::Scratch for WalkScratch {
    fn lease(&self, needed: u64) -> ops::Result<Lease> {
        // A growth is the walk's caller's, between two walks ([`PlanningRegion::scratch`]).
        self.region.scratch(needed)
    }
}

/// RAII registration owning one serving stream's step-cell entry in [`Markers`]. Cloned across
/// reshaped [`Graphs::over`] instances that share the same serving stream so
/// [`Markers::unregister_stream`] fires once when the final owner of that stream drops.
pub(super) struct StreamGuard {
    markers: Arc<crate::profiling::markers::Markers>,
    device: DeviceId,
    stream: usize,
}

impl StreamGuard {
    pub(super) fn new(
        markers: Arc<crate::profiling::markers::Markers>,
        device: DeviceId,
        stream: usize,
    ) -> Self {
        Self {
            markers,
            device,
            stream,
        }
    }
}

impl Drop for StreamGuard {
    fn drop(&mut self) {
        self.markers.unregister_stream(self.device, self.stream);
    }
}

/// The device side of a runner's graphs.
pub(super) struct Cuda {
    pub(super) stream: Stream,
    /// The stream these graphs' captures are replayed on: their own, or for graphs beside a
    /// runner's, the runner's, whose step markers the captured range markers read.
    pub(super) replays_on: Stream,
    /// The slot's device range markers used for capture profiling, step bracketing, and generation
    /// probe-point checks.
    pub(super) markers: Option<Arc<crate::profiling::markers::Markers>>,
    /// Shared RAII owner of `stream`'s step-cell registration in `markers`; held only by serving
    /// graphs (`Graphs::new_with_markers` and reshapes cloned via `Graphs::over`), never by
    /// beside-capture or planning graphs.
    pub(super) stream_owner: Option<Arc<StreamGuard>>,
    /// The context that launches: a serving runner's eager forwards compute under it, and graphs
    /// beside them capture under it. Planning graphs derive each walk's planning context from it.
    pub(super) launching: Context,
    /// The lease of the runner's region: its input tensors, then its allocator's. Every input
    /// tensor, every tensor a forward allocates and every graph captured over them holds it.
    pub(super) region: Lease,
    /// Recorded on the stream behind each replay and eager forward: what a reader of the
    /// outputs waits on.
    pub(super) done: CudaEvent,
    /// The device memory planning walks of these graphs' buckets walk in: the region the rank's
    /// load planning pass grew (`Graphs::hold_planning`), or one sized for the captured buckets of
    /// the generation it was made for ([`Graphs::planning_peak`]), made by the first
    /// [`Graphs::planning`] of the graphs; shared by every graphs made from them so, and by
    /// the graphs of a shape whose planning walks it holds ([`Graphs::over`]). Held for as long as
    /// any of them, so no generation that plans within it allocates or releases it beside
    /// the serving graphs. `None` until the first such graphs are made.
    pub(super) planning: RefCell<Option<Arc<PlanningRegion>>>,
    /// What the rank's load planning pass planned on the device, held by a serving runner's
    /// graphs from its opening until its worker takes it for its capture thread
    /// ([`Graphs::hold_planning`], [`Graphs::take_load_plan`]). `None` for any other graphs.
    pub(super) load_plan: RefCell<Option<(FirstUses, Vec<Bucket>)>>,
    /// The runner's expert load, which the launching context lends its forwards, once it was
    /// given its routed layers ([`Graphs::set_expert_load`]).
    pub(super) load: RefCell<Option<Counters>>,
    /// Whether these graphs belong to a rank's load planning pass ([`Graphs::load_planning`]):
    /// their launching context holds no region of its own and launches nothing, so a runner built
    /// over them takes no serving stream.
    pub(super) load_planning: bool,
}

impl Cuda {
    /// States, in the memory trace and live ledger, a forward these graphs issued on their stream
    /// over their region, holding `region`'s own traced lease, and witnesses filling writes on
    /// every contiguous non-empty device output tensor produced by that forward so subsequent
    /// readback copies see initialized ranges.
    ///
    /// When `held` is provided, output sub-slice leases ride on that existing stream recording
    /// event with zero extra CUDA events; otherwise a local recording event keeps them live until
    /// `self.stream` passes the forward.
    pub(super) fn traced_forward(
        &self,
        outputs: &[Tensor],
        held: Option<&mut platform::Event<platform::Recording>>,
    ) -> Result<()> {
        // A forward writes some of its region's bytes, which fills it for no reader, and reads
        // the device tables written on its stream.
        platform::trace::try_step(&self.stream, &self.region)?;
        if outputs.is_empty() || !platform::trace::wants("issue") {
            return Ok(());
        }
        let mut leases = Vec::with_capacity(outputs.len());
        for output in outputs {
            if !output.is_contiguous() {
                continue;
            }
            let Some(size) = output.dtype().storage_bytes(output.elem_count()) else {
                continue;
            };
            if size == 0 {
                continue;
            }
            if let Ok(lease) = crate::runner::span(output, size as u64) {
                leases.push(lease);
            }
        }
        if leases.is_empty() {
            return Ok(());
        }
        let refs: Vec<&Lease> = leases.iter().collect();
        platform::trace::try_step_outputs(&self.stream, &refs)?;
        match held {
            Some(recording) => {
                for lease in leases {
                    recording.hold(lease);
                }
            }
            None => {
                let mut recording = platform::Event::recording(&self.stream);
                for lease in leases {
                    recording.hold(lease);
                }
                drop(recording.record()?);
            }
        }
        Ok(())
    }
}

impl Drop for Cuda {
    fn drop(&mut self) {
        let region = std::mem::replace(&mut self.region, Lease::empty());
        if region.bytes() == 0 || platform::reclaim::discarding() {
            return;
        }
        // Keep both `region`'s trace lease and its backing owner alive until `self.stream` passes
        // every forward/replay issued over it, so `Lease` returns its `TraceId` strictly after
        // stream completion and strictly before the owner unmaps.
        let mut pending = platform::Event::recording(&self.stream);
        pending.hold(region);
    }
}

/// Bidirectional interner mapping concrete [`Bucket`] values to dense [`BucketId`] keys for
/// [`GraphLifecycle`] and [`hlse_core::graph_lease::CaptureCoordinator`].
#[derive(Default)]
pub(crate) struct BucketIds {
    to_id: HashMap<Bucket, BucketId>,
    by_id: Vec<Bucket>,
}

impl BucketIds {
    pub(crate) fn intern(&mut self, bucket: &Bucket) -> BucketId {
        if let Some(&id) = self.to_id.get(bucket) {
            return id;
        }
        let id = self.by_id.len() as BucketId;
        self.by_id.push(bucket.clone());
        self.to_id.insert(bucket.clone(), id);
        id
    }

    pub(crate) fn lookup(&self, bucket: &Bucket) -> Option<BucketId> {
        self.to_id.get(bucket).copied()
    }

    pub(crate) fn get(&self, id: BucketId) -> Option<&Bucket> {
        self.by_id.get(id as usize)
    }
}

/// Serving execution counters and deferred operator-launch accounting.
#[derive(Default)]
pub(super) struct ExecutionCounts {
    pub(super) launches: u64,
    pub(super) replays: u64,
    pub(super) eager: u64,
    pending: HashMap<(Bucket, Option<u64>), u64>,
    kernels: BTreeMap<KernelLaunch, u64>,
}

impl ExecutionCounts {
    pub(super) fn record_replay(&mut self, bucket: Bucket, generation: u64, kernel_nodes: u64) {
        self.launches += kernel_nodes;
        self.replays += 1;
        *self.pending.entry((bucket, Some(generation))).or_default() += 1;
    }

    pub(super) fn record_eager(&mut self, bucket: &Bucket, launched: u64) {
        self.launches += launched;
        self.eager += 1;
        *self.pending.entry((bucket.clone(), None)).or_default() += 1;
    }

    pub(super) fn settle(
        &mut self,
        graphs: &HashMap<(Bucket, u64), Graph>,
        profiles: &super::Profiles,
    ) {
        for ((bucket, generation), forwards) in self.pending.drain() {
            let table = match generation {
                Some(generation) => graphs
                    .get(&(bucket, generation))
                    .map(|graph| graph.table.as_slice()),
                None => profiles.table(&bucket),
            };
            for record in table.into_iter().flatten() {
                let launch = KernelLaunch {
                    operator: record.operator.as_ref().to_owned(),
                    kernel: record.key.to_string(),
                };
                *self.kernels.entry(launch).or_default() += forwards;
            }
        }
    }

    pub(super) fn take_kernels(&mut self) -> BTreeMap<KernelLaunch, u64> {
        std::mem::take(&mut self.kernels)
    }

    pub(super) fn take_settled_from(&mut self, other: &mut Self) {
        self.kernels = std::mem::take(&mut other.kernels);
        self.launches = other.launches;
        self.replays = other.replays;
        self.eager = other.eager;
    }
}

/// Generation-scoped profile update staged alongside [`Graphs::prepare`] and applied atomically
/// in [`Graphs::commit`] (or discarded in [`Graphs::rollback`]).
pub(super) enum StagedProfiles {
    /// Complete candidate profiles measured for a `Change::Model` update (`Worker::profile`).
    Profiles(super::Profiles),
    /// Module compile-key replacements for a `Change::Sources` update (identical model modules).
    Retarget(BTreeMap<builder::Key, builder::Key>),
}

/// What changes while a runner serves.
pub(super) struct State {
    /// The generation that serves whole: eager forwards launch its kernels, and every bucket not
    /// switched ahead of it replays its graphs.
    pub(super) serving: Arc<Generation>,
    /// Authoritative dual-generation graph lifecycle state machine verified in `hlse-core`.
    pub(super) lifecycle: GraphLifecycle,
    /// Bidirectional `Bucket <-> BucketId` interner for [`Self::lifecycle`].
    pub(super) ids: BucketIds,
    /// Held `Arc<Generation>` handles by generation number (`serving`, `next`, `kept`).
    pub(super) generations: BTreeMap<u64, Arc<Generation>>,
    /// The kernel generation the step being prepared was stamped with ([`Graphs::stamp`]): the
    /// newest generation its replay may take a graph of.
    pub(super) stamp: Option<u64>,
    /// Authoritative per-bucket profile measurements (launch tables, shadow scratch, input
    /// bounds, peaks, written layouts, and adopted overall peaks).
    pub(super) profiles: super::Profiles,
    /// Staged profile update for the in-flight prepared/trial generation (`None` for raw
    /// `Change::Kernels` / direct `Graphs::prepare`). Applied atomically in [`Graphs::commit`] and
    /// discarded in [`Graphs::rollback`] so rollback leaves [`Self::profiles`] untouched.
    pub(super) staged_profiles: Option<(u64, StagedProfiles)>,
    /// The graph of each captured bucket, by the generation it was captured for.
    pub(super) graphs: HashMap<(Bucket, u64), Graph>,
    /// Phase-1 staged cold graphs validated against [`Self::lifecycle`] and awaiting group-wide
    /// Phase-2 activation (`activate_staged_on_demand`) or discard (`discard_staged_on_demand`).
    /// Never replayed until activated so cross-host groups never split between graph and eager.
    pub(super) staged_cold: HashMap<(Bucket, u64), Graph>,
    /// The replays of each bucket since the graphs were made, indexed by interned [`BucketId`]:
    /// what orders a generation's captures, the most used bucket first ([`Graphs::prepare`]).
    pub(super) uses: HashMap<BucketId, u64>,
    /// Monotonic logical clock incremented on every replay and on-demand graph install to order
    /// deterministic LRU eviction identically across TP ranks.
    pub(super) lru_tick: u64,
    /// Last logical tick at which each interned [`BucketId`] was installed or replayed.
    pub(super) last_used: HashMap<BucketId, u64>,
    /// Cached count of distinct buckets holding at least one graph at or below `serving`, kept in
    /// sync whenever `graphs` or `serving` mutates so [`Graphs::captured_count`] is O(1).
    pub(super) captured_serving_count: usize,
    /// Optional steady-state cap on resident serving graphs; when exceeded by `install_on_demand`
    /// in `Phase::Steady`, the least-recently-used serving graph is deterministically evicted and
    /// parked behind a non-blocking stream event.
    pub(super) max_resident_graphs: Option<usize>,
    /// `(generation, bucket)` pairs evicted from `graphs` (via `max_resident_graphs` LRU or
    /// `evict_unused_matching`), drained by `worker::Thread` so `Readiness` does not treat a
    /// subsequently evicted bucket as already ready for cross-rank cold synchronization.
    pub(super) evicted_ready: Vec<(u64, Bucket)>,
    /// The input buffer: page-locked for graphs that serve or plan, and made at the first
    /// use over ordinary host memory for graphs that hold no device or capture beside.
    pub(super) buffer: Option<InputBuffer>,
    /// The step prepared for a bucket, until the replay or the eager forward that issues it.
    pub(super) prepared: Option<Prepared>,
    /// The step the next replay or eager forward is, when the worker stated one
    /// ([`Graphs::mark_step`]): its batch's number.
    pub(super) step: Option<u64>,
    /// The step id for aligning local TP ranks in [`Graphs::replay`]; kept independent of
    /// `step` so [`Graphs::bracket_step`] can consume `step` without suppressing replay alignment.
    pub(super) align_step: Option<u64>,
    /// Serving forward counters and deferred operator-launch accounting.
    pub(super) counts: ExecutionCounts,
    /// FIFO tracker of non-blocking CUDA stream points and incremental `stream_queue` entry counts
    /// (from GPU LRU eviction or async commit) so `GraphLifecycle::stream_queue` and retired
    /// `lifecycle.graphs` entries drain continuously without calling `cuStreamSynchronize` on the
    /// serving worker thread.
    pub(super) stream_drains: StreamDrainQueue<platform::Point>,
}

/// Outcome of non-blockingly polling a recorded stream drain point.
pub(super) enum StreamPoll<P> {
    Ready,
    Pending(P),
    Faulted,
}

/// FIFO tracker aligning non-blocking CUDA stream points with incremental
/// `GraphLifecycle::stream_queue` entry counts. On any stream/event fault, freezes advancement
/// without decrementing `tracked` so later points can never skip past the faulted front or
/// prematurely return leases for unverified/faulted graphs.
pub(super) struct StreamDrainQueue<P = platform::Point> {
    pending: std::collections::VecDeque<(P, usize)>,
    tracked: usize,
    faulted: bool,
}

impl<P> StreamDrainQueue<P> {
    pub(super) fn new() -> Self {
        Self {
            pending: std::collections::VecDeque::new(),
            tracked: 0,
            faulted: false,
        }
    }

    pub(super) fn untracked(&self, stream_len: usize) -> usize {
        stream_len.saturating_sub(self.tracked)
    }

    pub(super) fn record(&mut self, stream_len: usize, point: P) {
        if self.faulted {
            return;
        }
        let delta = self.untracked(stream_len);
        if delta == 0 {
            return;
        }
        self.tracked = self.tracked.saturating_add(delta);
        self.pending.push_back((point, delta));
    }

    pub(super) fn drain(
        &mut self,
        mut poll: impl FnMut(P) -> StreamPoll<P>,
        mut pass_one: impl FnMut() -> bool,
    ) {
        if self.faulted {
            return;
        }
        while let Some((point, count)) = self.pending.pop_front() {
            match poll(point) {
                StreamPoll::Ready => {
                    self.tracked = self.tracked.saturating_sub(count);
                    for _ in 0..count {
                        if !pass_one() {
                            break;
                        }
                    }
                }
                StreamPoll::Pending(still_pending) => {
                    self.pending.push_front((still_pending, count));
                    break;
                }
                StreamPoll::Faulted => {
                    // The stream or event faulted: freeze/quarantine the drain queue without
                    // decrementing `tracked` or popping `stream_queue` so subsequent ready points
                    // cannot shift FIFO alignment and prematurely return faulted graphs' leases.
                    self.faulted = true;
                    self.pending.clear();
                    break;
                }
            }
        }
    }

    pub(super) fn mark_faulted(&mut self) {
        self.faulted = true;
        self.pending.clear();
    }

    pub(super) fn reset(&mut self) {
        self.pending.clear();
        self.tracked = 0;
        self.faulted = false;
    }

    #[cfg(test)]
    pub(super) fn is_faulted(&self) -> bool {
        self.faulted
    }
}

/// The step prepared for a bucket ([`Graphs::prepare_inputs`]).
pub(super) struct Prepared {
    pub(super) bucket: Bucket,
    pub(super) slot: usize,
    pub(super) generation: Option<u64>,
    pub(super) copy_bytes: u64,
}

impl Prepared {
    /// The bucket the step is of.
    pub(super) const fn bucket(&self) -> &Bucket {
        &self.bucket
    }
}

/// What one bucket's forward launches over the runner's region, as a meta forward of it states
/// it ([`Graphs::forward_launches`]): its launch table, the fingerprint of each entry
/// (`ops::fingerprint`) and its input copies. Two forwards of a bucket whose launches are equal
/// capture the same graph.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Launches {
    pub(crate) table: Vec<LaunchRecord>,
    pub(crate) prints: Vec<u64>,
    pub(crate) copies: Copies,
}

/// One bucket's captured forward, as a capture made it.
pub struct Graph {
    /// The launches of the forward.
    pub(super) table: Vec<LaunchRecord>,
    /// The fingerprint of each entry of `table`, as the capture recorded it over the runner's
    /// region ([`Graphs::capture`]): what a later generation's forward of the bucket, a meta
    /// forward over the same region, is compared with ([`needs_generation_capture`]).
    pub(super) prints: Vec<u64>,
    /// The input copies a replay issues before the launch.
    pub(super) copies: Copies,
    /// The forward's outputs, at the addresses the capture allocated.
    pub(super) outputs: Vec<Tensor>,
    /// The kernels the graph was captured with: what the forward of `prepare_inputs` runs
    /// under before its replay.
    pub(super) kernels: Arc<Generation>,
    /// What a replay launches; `None` for graphs that hold no device.
    pub(super) executable: Option<Executable>,
    /// What the capture cost.
    pub(super) costs: Costs,
    /// Whether the graph is instantiated only once a step wants to replay it, which a start's
    /// instantiation ([`Graphs::instantiate`]) and the standing update room leave out
    /// ([`Graphs::install_at_first_replay`]).
    pub(super) at_first_replay: bool,
    /// Whether a step wanted to replay the graph while its executable was not current and ran
    /// its forward eagerly instead: the background instantiates it then
    /// ([`Graphs::plan_instantiate`]) even when it is instantiated at first replay alone.
    pub(super) wanted: bool,
}

/// Off-worker plan for instantiating one serving graph without calling CUDA, NVML, or Storage
/// Server RPCs on the owning worker thread.
///
/// Created on the worker thread by [`Graphs::plan_instantiate`] (cloning only template handles and
/// held kernel image `Arc`s), executed off-worker via [`PendingInstantiation::execute`], and
/// committed back on the worker thread in microseconds via [`Graphs::install_instantiated`].
pub(crate) struct PendingInstantiation {
    key: (Bucket, u64),
    device: platform::DeviceId,
    executable: Executable,
    first: bool,
}

/// Instantiated executable and measured first-instantiation costs produced off-worker by
/// [`PendingInstantiation::execute`].
pub(crate) struct InstantiatedGraph {
    key: (Bucket, u64),
    executable: Executable,
    first: bool,
    instantiate: std::time::Duration,
    bytes: Option<u64>,
}

impl PendingInstantiation {
    /// Instantiates the cloned template on `self.device` inside `self.device`'s exclusive per-GPU
    /// measurement window without blocking the owning worker thread.
    ///
    /// # Errors
    ///
    /// When the driver refuses instantiation or device memory cannot be sampled.
    pub(crate) fn execute(
        mut self,
        background: &platform::Background,
    ) -> Result<InstantiatedGraph> {
        let mut costs = Costs::default();
        self.executable
            .refresh_costs(background, self.device, &mut costs)?;
        Ok(InstantiatedGraph {
            key: self.key,
            executable: self.executable,
            first: self.first,
            instantiate: costs.instantiate,
            bytes: costs.bytes,
        })
    }
}

/// Off-thread plan for retargeting one serving graph to a new kernel-source generation.
///
/// Created on the worker thread without calling CUDA (`ops::clone_templates` clones only template
/// handles), then executed on the background capture thread pool so cloning and patching CUDA
/// graph templates never stalls serving decode steps.
pub(crate) struct RetargetPlan {
    table: Vec<LaunchRecord>,
    prints: Vec<u64>,
    copies: Copies,
    outputs: Vec<Tensor>,
    next: Arc<Generation>,
    costs: Costs,
    /// The cloned graph templates, the images they launch and the images the retarget replaces
    /// in them; `None` for a graph that holds no templates.
    templates: Option<Templates>,
    device: Option<platform::DeviceId>,
    pre_instantiate: bool,
}

impl RetargetPlan {
    /// Clones and retargets the graph template without instantiating it, returning the
    /// uninstantiated [`Graph`], the number of replaced kernel nodes, and the optional target
    /// [`platform::DeviceId`] to instantiate on so the caller can release and re-acquire the
    /// serving-priority background lane between `cuGraphClone`/`cuGraphKernelNodeSetParams` and
    /// `cuGraphInstantiateWithFlags`.
    ///
    /// # Errors
    ///
    /// Returns any CUDA driver error from cloning or retargeting the template graph.
    pub(crate) fn build_template(
        self,
        background: &platform::Background,
    ) -> Result<(Graph, usize, Option<platform::DeviceId>)> {
        let (executable, nodes) = match self.templates {
            Some((recording, kernels, pairs)) => {
                let (retargeted, nodes) = ops::retarget(background, &*recording, &pairs)?;
                (Some(Executable::new(retargeted, kernels)), nodes)
            }
            None => (None, 0),
        };
        let instantiate_on = if self.pre_instantiate && executable.is_some() {
            self.device
        } else {
            None
        };
        let mut graph = Graph {
            table: self.table,
            prints: self.prints,
            copies: self.copies,
            outputs: self.outputs,
            kernels: self.next,
            executable,
            costs: self.costs,
            at_first_replay: false,
            wanted: false,
        };
        if self.pre_instantiate
            && instantiate_on.is_none()
            && let Some(executable) = graph.executable.as_mut()
        {
            executable.refresh(background)?;
        }
        Ok((graph, nodes, instantiate_on))
    }
}

impl Graph {
    /// Whether the background instantiates the graph's executable ahead of its replay and it is
    /// not current: a graph instantiated at first replay alone only once a step wanted it.
    fn instantiated_ahead(&self) -> bool {
        (!self.at_first_replay || self.wanted)
            && self
                .executable
                .as_ref()
                .is_some_and(Executable::needs_refresh)
    }

    /// Instantiates the graph's executable on `device`, off the thread that replays it: a graph
    /// captured beside serving for a bucket that serves is then replayed after the switch with
    /// its launch alone. `bytes` is the device memory the instantiation of the bucket's serving
    /// graph took ([`Costs::bytes`]), which this graph of the same bucket states in its place;
    /// `None` has the instantiation measured ([`Graphs::replay`]). A graph that holds no
    /// executable has nothing to instantiate, and a renewal declared later instantiates it
    /// again at its next replay.
    ///
    /// # Errors
    ///
    /// When the device refuses the instantiation; the graph then stays uninstantiated.
    pub(crate) fn instantiate(
        &mut self,
        background: &platform::Background,
        device: platform::DeviceId,
        bytes: Option<u64>,
    ) -> Result<()> {
        let Some(executable) = self.executable.as_mut() else {
            return Ok(());
        };
        if let Some(known) = bytes {
            let first = executable.renewed().is_none();
            let began = std::time::Instant::now();
            if executable.refresh(background)? && first {
                self.costs.instantiate = began.elapsed();
                self.costs.bytes = Some(known);
            }
            return Ok(());
        }
        executable.refresh_costs(background, device, &mut self.costs)
    }

    /// What the capture of this graph cost.
    pub fn costs(&self) -> Costs {
        self.costs
    }

    /// Builds a [`RetargetPlan`] for generation `next` without invoking CUDA, cloning only metadata
    /// and uninstantiated template handles so the background capture pool can perform
    /// `cuGraphClone` / `cuGraphKernelNodeSetParams` without blocking serving steps.
    fn plan_retarget(
        &self,
        next: &Arc<Generation>,
        replaced: &BTreeMap<builder::Key, builder::Key>,
        pairs: Vec<(Arc<ops::Image>, Arc<ops::Image>)>,
        device: Option<platform::DeviceId>,
        pre_instantiate: bool,
    ) -> Result<RetargetPlan> {
        let table: Vec<LaunchRecord> = self
            .table
            .iter()
            .map(|record| {
                LaunchRecord::new(
                    record.operator.clone(),
                    record.key.retargeted(replaced),
                    record.path.clone(),
                )
            })
            .collect();
        let templates = match &self.executable {
            Some(executable) => {
                let kernels = super::capture::kernels_of(next, &table)?;
                let recording = executable.clone_templates()?;
                Some((recording, kernels, pairs))
            }
            None => None,
        };
        Ok(RetargetPlan {
            table,
            prints: self.prints.clone(),
            copies: self.copies.clone(),
            outputs: self.outputs.clone(),
            next: Arc::clone(next),
            costs: self.costs,
            templates,
            device,
            pre_instantiate,
        })
    }
}

/// The modules `graph`, the graph `bucket` serves from, launches that `next` compiles under the
/// keys `replaced` maps them to, each with its image in `next`, the kept one first: what a copy of
/// the graph launches in their place. `None` when the call of such a
/// module may launch the new one otherwise ([`ops::Replacement::Capture`]).
///
/// # Errors
///
/// A module the generations do not hold, or a new module of other parameters than its call's
/// launch packs.
fn retargeted_pairs(
    bucket: &Bucket,
    graph: &Graph,
    next: &Generation,
    replaced: &BTreeMap<builder::Key, builder::Key>,
) -> Result<Option<ImagePairs>> {
    let mut pairs: ImagePairs = Vec::new();
    for record in &graph.table {
        for key in &record.key.module_keys {
            let Some(next_key) = replaced.get(key) else {
                continue;
            };
            let kept = graph.kernels.module(key).ok_or_else(|| {
                Error::Invariant(format!("bucket {bucket}'s graph holds no module {key}"))
            })?;
            let image = next.module(next_key).ok_or_else(|| {
                Error::Invariant(format!(
                    "generation {} holds no module {next_key}",
                    next.number()
                ))
            })?;
            match kept.replacement(&image)? {
                ops::Replacement::Function => {
                    if !pairs.iter().any(|(held, _)| Arc::ptr_eq(held, &kept)) {
                        pairs.push((kept, image));
                    }
                }
                ops::Replacement::Capture => return Ok(None),
            }
        }
    }
    Ok(Some(pairs))
}

/// What a generation of other kernel sources does with the graph a bucket serves from
/// ([`Graphs::retargets`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Retargeted {
    /// The graph launches no module the generation compiles from a changed source: it serves
    /// the generation as it is.
    Kept,
    /// The generation holds the graph's copy whose kernel nodes launch the modules compiled from
    /// the changed sources, this many nodes of it.
    Nodes(usize),
    /// A module of the graph the generation compiles from a changed source launches otherwise
    /// (a native module, other definitions, scratch, cluster or launch modes): the bucket is
    /// captured again under the generation.
    Capture,
}

impl Graphs {
    /// The group of the runner's partitioned forwards: this rank is member `rank` of `ranks`,
    /// and collectives are issued through `group`. The meta contexts take the split alone.
    ///
    /// # Errors
    ///
    /// As `ops::Context::set_group`.
    pub(crate) fn set_group(&self, group: Option<Arc<Group>>, rank: u64, ranks: u64) -> Result<()> {
        self.set_axes(vec![ops::Member::new(group, rank, ranks)])
    }

    /// The axes of the runner's forwards partitioned along several: per axis, in the order the
    /// model addresses them by (`ops::collective::along`), its group and this rank's place in it
    /// as [`Graphs::set_group`] takes one. The meta contexts take the places without the groups
    /// ([`ops::Member::split`]): a profile run issues no collective, and reserves the symmetric
    /// buffers of the groups' communicators as the launching context does.
    ///
    /// # Errors
    ///
    /// As `ops::Context::set_axes`.
    pub(crate) fn set_axes(&self, axes: Axes) -> Result<()> {
        let splits: Axes = axes.iter().map(ops::Member::split).collect();
        self.profile.set_axes(splits.clone())?;
        self.preparing.set_axes(splits)?;

        if let Some(cuda) = &self.device {
            cuda.launching.set_axes(axes)?;
        }
        Ok(())
    }

    /// The groups the runner's forwards communicate over (`ops::Context::groups`): its launching
    /// context's; none for graphs that hold no device.
    pub(crate) fn groups(&self) -> Vec<Arc<Group>> {
        self.device
            .as_ref()
            .map(|cuda| cuda.launching.groups())
            .unwrap_or_default()
    }

    /// The expert exchange of the runner's forwards and the meeting of its eager launches
    /// (`ops::Context::set_exchange`).
    pub(crate) fn set_exchange(
        &self,
        transport: Option<ExchangeTransport>,
        meeting: Option<Arc<Meeting>>,
    ) {
        if let Some(cuda) = &self.device {
            cuda.launching.set_exchange(transport, meeting);
        }
    }

    /// Every meeting the runner's eager forwards wait in for the other ranks of this process
    /// (`ops::Context::meetings`); none for graphs that hold no device.
    ///
    /// Whoever learns that this rank stops ends them (`ops::collective::Meeting::end`), so the
    /// ranks waiting for it fail instead of waiting on.
    pub(crate) fn meetings(&self) -> Vec<Arc<Meeting>> {
        self.device
            .as_ref()
            .map(|cuda| cuda.launching.meetings())
            .unwrap_or_default()
    }

    /// Counts the tokens each expert of `layers`, the model's routed layers by module path with
    /// their expert counts, takes in the serving forwards of these graphs: zeroed counters on
    /// the device, which the launching context lends the forwards as their expert load
    /// (`ops::moe::ExpertLoad`) and [`Graphs::take_expert_tokens`] reads. Graphs that hold no
    /// device count nothing.
    ///
    /// Set it before graphs beside these are made ([`Graphs::beside`]): their context lends the
    /// load as it stands, so the graphs they capture count into the same counters. A planning walk
    /// and a shadow probe step count nothing.
    ///
    /// Background work of the runner's load (`background`), which allocates the counters.
    ///
    /// # Errors
    ///
    /// The driver's refusal of the counters' memory, or a layer of no expert.
    pub fn set_expert_load(
        &self,
        background: &platform::Background,
        layers: &BTreeMap<String, u32>,
    ) -> Result<()> {
        let Some(cuda) = &self.device else {
            return Ok(());
        };

        let (counters, load) = Counters::new(background, layers, &cuda.stream)?;
        self.lend_expert_load(load);
        *cuda.load.borrow_mut() = Some(counters);
        Ok(())
    }

    /// Lends `load` to the forwards of these graphs: those the launching context issues and
    /// captures, and the meta forwards that state a bucket's launches and their fingerprints
    /// ([`Graphs::forward_launches`], the captures of graphs that hold no device). The counters'
    /// addresses are operands of every routed layer's launch, so a meta forward that lent no load
    /// would state launches other than the graphs captured, and a generation would capture again
    /// every bucket on the rank that counts the load, and none on the ranks of its group that
    /// count none. The caller keeps the counters valid for as long as a graph captured under them
    /// replays ([`Graphs::set_expert_load`]).
    pub(crate) fn lend_expert_load(&self, load: ExpertLoad) {
        if let Some(cuda) = &self.device {
            cuda.launching.set_expert_load(Some(load.clone()));
        }
        self.preparing.set_expert_load(Some(load));
    }

    /// The tokens each routed layer's experts took in the serving forwards these graphs issued
    /// up to the previous take, since the take before it, by layer module path and the model's
    /// own expert id, of the layers whose experts took any. The device is not waited for: the
    /// counts of a take's own period are read behind the stream and stated by the next one.
    /// Empty for graphs that count no expert load.
    ///
    /// # Errors
    ///
    /// The driver's refusal of the read.
    pub fn take_expert_tokens(&self) -> Result<BTreeMap<String, Vec<u64>>> {
        let Some(cuda) = &self.device else {
            return Ok(BTreeMap::new());
        };

        match cuda.load.borrow_mut().as_mut() {
            Some(counters) => counters.take(),
            None => Ok(BTreeMap::new()),
        }
    }

    /// The places on the axes the profile context holds, with no group: what the meta contexts
    /// of graphs beside these take.
    pub(super) fn splits(&self) -> Result<Axes> {
        Ok(self.profile.members())
    }

    // ---- The profile run ----

    // ---- Generations ----

    /// The number of the generation that serves whole.
    pub fn generation(&self) -> u64 {
        self.state.borrow().serving.number()
    }

    /// The generation that serves whole: the kernels an eager forward launches, which the
    /// device's context loaded. The engine builds the next generation of the device from it,
    /// and the memories of the device's rank launch their own work from it.
    pub fn kernels(&self) -> Arc<Generation> {
        Arc::clone(&self.state.borrow().serving)
    }

    /// The kernel generation `number` currently held by these graphs (serving, preparing, or
    /// kept during a trial), if any.
    pub(crate) fn generation_kernels(&self, number: u64) -> Option<Arc<Generation>> {
        let state = self.state.borrow();
        if state.serving.number() == number {
            return Some(Arc::clone(&state.serving));
        }
        state.generations.get(&number).cloned()
    }

    /// Stages the candidate model's freshly measured `profiles` for in-flight generation `number`,
    /// applied atomically in [`Graphs::commit`] and discarded in [`Graphs::rollback`].
    pub(crate) fn stage_profiles(&self, number: u64, profiles: super::Profiles) {
        self.state.borrow_mut().staged_profiles =
            Some((number, StagedProfiles::Profiles(profiles)));
    }

    /// Stages the `Change::Sources` module-key replacement map `replaced` for in-flight generation
    /// `number`, applied to uncaptured cold/eager profile tables in [`Graphs::commit`] and
    /// discarded in [`Graphs::rollback`].
    pub(crate) fn stage_retarget_profiles(
        &self,
        number: u64,
        replaced: BTreeMap<builder::Key, builder::Key>,
    ) {
        self.state.borrow_mut().staged_profiles =
            Some((number, StagedProfiles::Retarget(replaced)));
    }

    /// Installs `graph` as [`Graphs::install`] does, to be instantiated at its first replay: a
    /// start's instantiation of every graph ([`Graphs::instantiate`]) and the standing update
    /// room leave it out. What a runner installs whose buckets a workload replays few of (a media
    /// runner's request shapes, each a graph), so only the shapes served take an executable's
    /// host and device memory, and the first replay of each its instantiation.
    ///
    /// # Errors
    ///
    /// As [`Graphs::install`].
    pub(crate) fn install_at_first_replay(
        &self,
        bucket: &Bucket,
        number: u64,
        mut graph: Graph,
    ) -> Result<()> {
        graph.at_first_replay = true;
        self.install(bucket, number, Some(graph))
    }

    /// Installs a captured graph of `bucket` for the generation of `number`, the serving one at
    /// warm-up or the one being prepared, or for the one being prepared the finding that the
    /// bucket keeps its graph (`graph` is `None`). The bucket is then ready to switch.
    ///
    /// # Errors
    ///
    /// When `number` is neither, or the bucket was installed already.
    pub fn install(&self, bucket: &Bucket, number: u64, graph: Option<Graph>) -> Result<()> {
        let mut state = self.state.borrow_mut();
        let bid = state.intern_bucket(bucket);
        let serving = state.serving.number();
        match lc_install(
            &mut state.lifecycle,
            LifecycleInput::InstallBackground {
                bucket: bid,
                generation: number,
                has_graph: graph.is_some(),
                ranges: Vec::new(),
            },
        ) {
            Ok(InstallOutcome::AlreadyInstalled) => return Ok(()),
            Ok(InstallOutcome::Installed(_)) => {}
            Err(LifecycleError::BucketNotPending) => {
                return Err(Error::Invariant(format!(
                    "bucket {bucket} of generation {number} was installed already, or is \
                     none the generation examines"
                )));
            }
            Err(LifecycleError::WarmupMissingGraph) => {
                return Err(Error::Invariant(format!(
                    "bucket {bucket} is warmed up with no graph"
                )));
            }
            Err(_) => {
                return Err(Error::Invariant(format!(
                    "generation {number} is neither being prepared nor warmed up: generation \
                     {serving} serves"
                )));
            }
        }
        if let Some(graph) = graph {
            record_installed_graph(&mut state, bucket.clone(), number, graph);
        }
        Ok(())
    }

    /// Sets a steady-state upper bound on the number of resident serving graphs retained in the
    /// LRU cache (`None` disables automatic LRU eviction).
    pub(crate) fn set_max_resident_graphs(&self, cap: Option<usize>) {
        self.state.borrow_mut().max_resident_graphs = cap.filter(|&n| n > 0);
    }

    /// Whether an active serving or trial graph for `(bucket, number)` is already installed.
    pub(crate) fn is_installed(&self, bucket: &Bucket, number: u64) -> bool {
        self.state
            .borrow()
            .graphs
            .contains_key(&(bucket.clone(), number))
    }

    /// Whether a Phase-1 staged cold graph for `(bucket, number)` is already parked awaiting
    /// cross-rank `Activate`/`Discard`.
    pub(crate) fn is_staged_on_demand(&self, bucket: &Bucket, number: u64) -> bool {
        self.state
            .borrow()
            .staged_cold
            .contains_key(&(bucket.clone(), number))
    }

    /// Phase 1 of cross-rank cold activation: validates that `(bucket, number)` is permitted by
    /// [`GraphLifecycle`] and parks `graph` in [`State::staged_cold`] without activating replay
    /// yet. Returns `Ok(())` when already installed or successfully staged; returns `Err` (and
    /// drops `graph`) if the generation no longer matches the active lifecycle phase.
    pub(crate) fn stage_on_demand(&self, bucket: &Bucket, number: u64, graph: Graph) -> Result<()> {
        let replaced = {
            let mut state = self.state.borrow_mut();
            if state.graphs.contains_key(&(bucket.clone(), number)) {
                return Ok(());
            }
            let serving = state.lifecycle.serving();
            let allowed = match state.lifecycle.phase() {
                Phase::Steady => serving == number,
                Phase::Preparing => serving == number || state.lifecycle.next_gen() == Some(number),
                Phase::Trial => serving == number || state.lifecycle.kept_gen() == Some(number),
            };
            if !allowed {
                return Err(Error::Invariant(format!(
                    "staged on-demand install for bucket {bucket} of generation {number} does not \
                     match serving generation {serving}"
                )));
            }
            state.staged_cold.insert((bucket.clone(), number), graph)
        };
        if let Some(replaced) = replaced {
            self.retire_unlaunched_graphs(vec![replaced]);
        }
        Ok(())
    }

    /// Phase 2 (commit) of cross-rank cold activation: promotes the Phase-1 staged graph for
    /// `(bucket, number)` into active serving/trial graphs through [`Self::install_on_demand`].
    /// Returns `Ok(true)` when the graph is now active (newly promoted or already installed),
    /// `Ok(false)` when no staged graph existed (e.g. superseded by an intervening lockstep
    /// `commit`/`rollback`).
    pub(crate) fn activate_staged_on_demand(&self, bucket: &Bucket, number: u64) -> Result<bool> {
        let staged = self
            .state
            .borrow_mut()
            .staged_cold
            .remove(&(bucket.clone(), number));
        match staged {
            Some(graph) => {
                self.install_on_demand(bucket, number, graph)?;
                Ok(true)
            }
            None => Ok(self.is_installed(bucket, number)),
        }
    }

    /// Phase 2 (abort) of cross-rank cold activation: discards any dormant Phase-1 staged graph
    /// for `(bucket, number)` outside the state borrow.
    pub(crate) fn discard_staged_on_demand(&self, bucket: &Bucket, number: u64) {
        let dropped = self
            .state
            .borrow_mut()
            .staged_cold
            .remove(&(bucket.clone(), number));
        if let Some(dropped) = dropped {
            self.retire_unlaunched_graphs(vec![dropped]);
        }
    }

    /// Installs a cold bucket captured on demand for generation `number`, supporting steady
    /// serving, in-flight preparation (for either the serving or preparing generation), and
    /// active trials (for either the trial or kept generation). Idempotent if the same
    /// `(bucket, number)` graph was already installed by background capture.
    ///
    /// In [`Phase::Steady`], if installing this graph exceeds `max_resident_graphs`, the
    /// least-recently-used serving graph (excluding `bucket`, tie-broken deterministically by
    /// [`Bucket`]'s total order so TP ranks evict identically in lockstep) is dropped through
    /// [`GraphLifecycle::drop_graph`] and parked asynchronously behind a non-blocking stream event.
    pub(crate) fn install_on_demand(
        &self,
        bucket: &Bucket,
        number: u64,
        graph: Graph,
    ) -> Result<()> {
        let mut parked_evicted = Vec::new();
        {
            let mut state = self.state.borrow_mut();
            state.drain_completed_stream_points();
            let bid = state.intern_bucket(bucket);
            let serving = state.serving.number();
            match lc_install(
                &mut state.lifecycle,
                LifecycleInput::InstallOnDemand {
                    bucket: bid,
                    generation: number,
                    ranges: Vec::new(),
                },
            ) {
                Ok(InstallOutcome::AlreadyInstalled) => return Ok(()),
                Ok(InstallOutcome::Installed(_)) => {}
                Err(_) => {
                    return Err(Error::Invariant(format!(
                        "on-demand install for bucket {bucket} of generation {number} does not \
                         match serving generation {serving}"
                    )));
                }
            }
            let installed_bid = state.intern_bucket(bucket);
            record_installed_graph(&mut state, bucket.clone(), number, graph);
            state.lru_tick = state.lru_tick.saturating_add(1);
            let tick = state.lru_tick;
            state.last_used.insert(installed_bid, tick);

            if state.lifecycle.phase() == Phase::Steady
                && let Some(cap) = state.max_resident_graphs
            {
                while state.graphs.len() > cap {
                    let victim = state
                        .graphs
                        .keys()
                        .filter(|(b, g)| *g == serving && b != bucket)
                        .min_by(|(a, _), (b, _)| {
                            let ta = state
                                .lookup_bucket(a)
                                .and_then(|id| state.last_used.get(&id).copied())
                                .unwrap_or(0);
                            let tb = state
                                .lookup_bucket(b)
                                .and_then(|id| state.last_used.get(&id).copied())
                                .unwrap_or(0);
                            ta.cmp(&tb).then_with(|| a.cmp(b))
                        })
                        .map(|(b, _)| b.clone());
                    let Some(victim) = victim else {
                        break;
                    };
                    let Some(vbid) = state.lookup_bucket(&victim) else {
                        break;
                    };
                    let Some(&gid) = state.lifecycle.active().get(&(vbid, serving)) else {
                        break;
                    };
                    let launched = state
                        .lifecycle
                        .graphs()
                        .get(&gid)
                        .is_some_and(|rec| rec.launched);
                    if lc_ack(
                        &mut state.lifecycle,
                        LifecycleInput::DropGraph { graph: gid },
                    )
                    .is_err()
                    {
                        break;
                    }
                    if !launched {
                        let _ = lc_ack(
                            &mut state.lifecycle,
                            LifecycleInput::ReturnLeases { graph: gid },
                        );
                    }
                    state.last_used.remove(&vbid);
                    if let Some(evicted) = state.graphs.remove(&(victim.clone(), serving)) {
                        state.evicted_ready.push((serving, victim));
                        parked_evicted.push((evicted, launched));
                    }
                }
                state.refresh_captured_count();
                if self.device.is_none() {
                    while state.pass_one_stream_item() {}
                }
            }
        }
        if !parked_evicted.is_empty() {
            let needs_point = parked_evicted.iter().any(|(_, launched)| *launched);
            let graphs: Vec<Graph> = parked_evicted.into_iter().map(|(g, _)| g).collect();
            if needs_point && let Some(cuda) = &self.device {
                let (reclaim_point, drain_point) = match (
                    platform::Point::record(&cuda.stream),
                    platform::Point::record(&cuda.stream),
                ) {
                    (Ok(reclaim_point), Ok(drain_point)) => (reclaim_point, drain_point),
                    (Err(err), _) | (_, Err(err)) => {
                        // `graphs` were already removed from `state.graphs` and dropped in
                        // `GraphLifecycle`: quarantine them for process lifetime and freeze
                        // stream advancement so potentially executing `GraphExec` handles are
                        // never dropped on unwind or prematurely released.
                        self.state.borrow_mut().stream_drains.mark_faulted();
                        platform::reclaim::quarantine(graphs);
                        return Err(err.into());
                    }
                };
                self.state
                    .borrow_mut()
                    .record_stream_drain_point(drain_point);
                platform::reclaim::park(vec![reclaim_point], graphs);
            } else {
                crate::reaper::run(move |_| {
                    drop(graphs);
                    crate::heap::release();
                });
            }
        }
        Ok(())
    }

    /// Returns the generation that must be captured on demand before `bucket` can replay under
    /// the current step stamp, or `None` when a valid graph is already installed.
    pub(crate) fn needs_capture(&self, bucket: &Bucket) -> Option<u64> {
        let state = self.state.borrow();
        // Dense interned bucket ids start at 0, so `BucketId::MAX` is guaranteed un-interned.
        let bid = state.lookup_bucket(bucket).unwrap_or(BucketId::MAX);
        state.lifecycle.needs_capture(bid, state.stamp)
    }

    /// Drains any `(generation, bucket)` pairs evicted by LRU or `evict_unused_matching` since
    /// the last call so `Readiness` clears their cold-readiness cache.
    pub(crate) fn take_evicted(&self) -> Vec<(u64, Bucket)> {
        std::mem::take(&mut self.state.borrow_mut().evicted_ready)
    }

    /// Records a meta-graph replay in CPU unit tests, updating `uses` and `last_used` identically
    /// to GPU `replay` so `evict_unused` and LRU eviction observe realistic usage.
    #[cfg(test)]
    pub(crate) fn record_replay(&self, bucket: &Bucket) {
        let mut state = self.state.borrow_mut();
        let bid = state.intern_bucket(bucket);
        *state.uses.entry(bid).or_default() += 1;
        state.lru_tick = state.lru_tick.saturating_add(1);
        let tick = state.lru_tick;
        state.last_used.insert(bid, tick);
    }

    /// Number of distinct buckets currently holding at least one graph at or below the serving
    /// generation.
    pub(crate) fn captured_count(&self) -> usize {
        self.state.borrow().captured_serving_count
    }

    /// Whether any on-demand cold bucket captured during preparation has not yet been replaced by
    /// the trial generation.
    pub(crate) fn has_unexamined(&self) -> bool {
        self.state.borrow().lifecycle.has_unexamined()
    }

    /// Snapshot of cumulative replay counts by bucket for prioritizing hot buckets across shape
    /// updates.
    pub(crate) fn uses_snapshot(&self) -> HashMap<Bucket, u64> {
        let state = self.state.borrow();
        state
            .uses
            .iter()
            .filter_map(|(&bid, &count)| state.ids.get(bid).map(|b| (b.clone(), count)))
            .collect()
    }

    /// What generation `next`, of the serving modules byte for byte and other kernel sources,
    /// does with the graph `bucket` serves from ([`Retargeted`]), where `replaced` maps the keys
    /// of the serving modules compiled from a changed source to the keys `next` compiles them
    /// under ([`ops::Generation::replaced`]): a graph that launches none of them serves `next` as
    /// it is, one that launches them as their calls launch the new modules is copied
    /// ([`Graphs::retargets`]), and one that launches any otherwise ([`ops::Replacement::Capture`])
    /// is captured again. Nothing is changed.
    ///
    /// # Errors
    ///
    /// A module the generations do not hold, or a module compiled from a changed source that
    /// takes other parameters than the call's launch packs: the update is refused while it
    /// prepares, the serving graphs untouched.
    pub(crate) fn retargets(
        &self,
        bucket: &Bucket,
        next: &Generation,
        replaced: &BTreeMap<builder::Key, builder::Key>,
    ) -> Result<Retargeted> {
        let state = self.state.borrow();
        let Some((_, graph)) = state.served(bucket) else {
            return Ok(Retargeted::Kept);
        };
        Ok(match retargeted_pairs(bucket, graph, next, replaced)? {
            None => Retargeted::Capture,
            Some(pairs) if pairs.is_empty() => Retargeted::Kept,
            Some(_) => Retargeted::Nodes(0),
        })
    }

    /// Creates an off-thread [`RetargetPlan`] for `bucket` under generation `number` without
    /// calling CUDA on the worker serving thread. The resulting graph is later installed through
    /// [`Graphs::install`] once the background capture pool finishes cloning and patching its
    /// templates.
    ///
    /// # Errors
    ///
    /// When `number` is not being prepared, `bucket` has no retargetable serving graph, or a
    /// module image is missing.
    pub(crate) fn plan_retarget(
        &self,
        number: u64,
        bucket: &Bucket,
        replaced: &BTreeMap<builder::Key, builder::Key>,
    ) -> Result<RetargetPlan> {
        let state = self.state.borrow();
        let next = if state.lifecycle.phase() == Phase::Preparing
            && state.lifecycle.next_gen() == Some(number)
        {
            state.generations.get(&number).cloned().ok_or_else(|| {
                Error::Invariant(format!(
                    "generation {number} handle missing while preparing"
                ))
            })?
        } else {
            return Err(Error::Invariant(format!(
                "generation {number} is not being prepared: generation {} serves",
                state.serving.number()
            )));
        };
        let Some((_, graph)) = state.served(bucket) else {
            return Err(Error::Invariant(format!(
                "bucket {bucket} has no serving graph to retarget for generation {number}"
            )));
        };
        let pairs = match retargeted_pairs(bucket, graph, &next, replaced)? {
            Some(pairs) if !pairs.is_empty() => pairs,
            _ => {
                return Err(Error::Invariant(format!(
                    "bucket {bucket} is not retargetable for generation {number}"
                )));
            }
        };
        // A copy of a graph whose serving executable is instantiated is instantiated beside
        // serving, as a graph captured again for its bucket is (`worker::capture`): every
        // bucket the warm-up instantiated, whether a workload replayed it yet or not, so no
        // first replay after the switch takes a `cuGraphInstantiate` on the serving thread. Its
        // device memory lies in the rank's standing update room, which holds a second executable
        // of every such graph (`Graphs::instantiate`).
        let pre_instantiate = !graph.at_first_replay
            && graph
                .executable
                .as_ref()
                .is_some_and(|executable| executable.renewed().is_some());
        let device = self.device.as_ref().map(|cuda| cuda.stream.device());
        graph.plan_retarget(&next, replaced, pairs, device, pre_instantiate)
    }

    /// Begins preparing `next` beside the serving generation when the generation captures the
    /// runner's graphs for another shape of it (`Runner::reshape`): no bucket of these graphs is
    /// examined, since the shape's graphs are captured for graphs of their own
    /// ([`Graphs::over`]). The preparation ends with [`Graphs::rollback`] of `next`, at the switch
    /// to the shape as when the generation is given back. Beginning runs no forward.
    ///
    /// # Errors
    ///
    /// As [`Graphs::prepare`].
    pub fn prepare_shape(&self, next: Arc<Generation>) -> Result<()> {
        let mut state = self.state.borrow_mut();
        let number = next.number();
        map_prepare_err(
            lc_ack(
                &mut state.lifecycle,
                LifecycleInput::PrepareShape { next: number },
            ),
            number,
        )?;
        state.generations.insert(number, next);
        Ok(())
    }

    /// The buckets of the generation being prepared, or on trial, whose result is not installed
    /// yet, in ascending order; empty when every one is, or no generation is in flight.
    pub(crate) fn pending(&self) -> Vec<Bucket> {
        let state = self.state.borrow();
        let mut out: Vec<Bucket> = state
            .lifecycle
            .pending_buckets()
            .into_iter()
            .filter_map(|bid| state.ids.get(bid).cloned())
            .collect();
        out.sort();
        out
    }

    /// Whether `number` is currently being prepared or serving on trial on these graphs.
    pub(crate) fn is_rollbackable(&self, number: u64) -> bool {
        let state = self.state.borrow();
        (state.lifecycle.phase() == Phase::Preparing && state.lifecycle.next_gen() == Some(number))
            || (state.lifecycle.phase() == Phase::Trial && state.lifecycle.serving() == number)
    }

    /// Switches `buckets` to the prepared generation `number` ahead of the others: from the
    /// next step on, a batch stamped with it ([`Graphs::stamp`]) replays their graphs of that
    /// generation, or the graph each kept. A bucket these graphs hold no graph of is none of
    /// theirs and is passed over.
    ///
    /// # Errors
    ///
    /// When `number` is not the generation being prepared, or a bucket's result is not
    /// installed yet.
    /// On trial, the buckets of `buckets` the kept generation still serves switch to the
    /// generation on trial the same way, which serves them from then on.
    pub fn switch_buckets(&self, number: u64, buckets: &[Bucket]) -> Result<()> {
        let mut state = self.state.borrow_mut();
        let serving = state.serving.number();
        let bids: Vec<BucketId> = buckets
            .iter()
            .filter_map(|bucket| state.lookup_bucket(bucket))
            .collect();
        match lc_ack(
            &mut state.lifecycle,
            LifecycleInput::SwitchBuckets {
                generation: number,
                buckets: bids,
            },
        ) {
            Ok(()) => Ok(()),
            Err(LifecycleError::BucketPending) => Err(Error::Invariant(format!(
                "a bucket switches to generation {number} before its capture was installed"
            ))),
            Err(_) => Err(Error::Invariant(format!(
                "generation {number} is neither being prepared nor on trial: generation \
                 {serving} serves"
            ))),
        }
    }

    /// Switches to the prepared generation `number` whole: from the next step on every bucket
    /// it keeps the graph of and every bucket switched ahead replays that graph, eager forwards
    /// launch its kernels, and it serves on trial, the generation it replaces kept. A bucket it
    /// captures again that has not switched ahead is held: the kept generation's graph serves it
    /// until its capture is installed on every rank and it switches ([`Graphs::switch_buckets`]),
    /// its capture going on meanwhile.
    ///
    /// # Errors
    ///
    /// When `number` is not the prepared generation.
    pub fn switch(&self, number: u64) -> Result<()> {
        let mut state = self.state.borrow_mut();
        let serving = state.serving.number();
        lc_ack(
            &mut state.lifecycle,
            LifecycleInput::Switch { generation: number },
        )
        .map_err(|_| {
            Error::Invariant(format!(
                "generation {number} was not prepared: generation {serving} serves"
            ))
        })?;
        let next = state.generations.get(&number).cloned().ok_or_else(|| {
            Error::Invariant(format!("generation {number} handle missing at switch"))
        })?;
        if let Some(cuda) = &self.device {
            cuda.launching.set_kernels(Arc::clone(&next));
        }
        state.serving = next;
        state.refresh_captured_count();
        Ok(())
    }

    /// Commits the trial of generation `number`: every bucket the generation still held switches
    /// to its graph, and the kept generation is released, with every graph a newer one replaced
    /// and the kernels only they held, once the device has passed the last batch that replayed
    /// one.
    ///
    /// On a CUDA device, commit never blocks the serving worker thread in `cuStreamSynchronize`:
    /// it records a single non-blocking stream [`platform::Point`] and parks evicted graphs and
    /// superseded generation handles on `platform::reclaim::park` (`cuda-reclaim-park`), which
    /// drops them asynchronously as soon as the device passes that point and chains heavy CUDA
    /// destruction (`cuGraphExecDestroy` / `cuGraphDestroy`) onto `cuda-reclaim`.
    ///
    /// # Errors
    ///
    /// When `number` is not serving on trial, a bucket capture is still pending, or the stream
    /// event cannot be recorded.
    pub fn commit(&self, number: u64) -> Result<()> {
        {
            let state = self.state.borrow();
            if state.lifecycle.phase() != Phase::Trial || state.lifecycle.serving() != number {
                return Err(Error::Invariant(format!(
                    "generation {number} is not on trial: generation {} serves",
                    state.serving.number()
                )));
            }
            if let Some(bid) = state.lifecycle.pending_buckets().first().copied() {
                let name = state
                    .ids
                    .get(bid)
                    .map(ToString::to_string)
                    .unwrap_or_else(|| bid.to_string());
                return Err(Error::Invariant(format!(
                    "generation {number} commits while bucket {name}'s capture is still to be \
                     installed"
                )));
            }
        }
        // Record a single non-blocking stream event before evicting graphs so evicted `GraphExec`
        // handles and superseded kernel generations stay alive until the GPU passes every replay
        // already submitted on `cuda.stream`, without blocking the serving worker thread.
        let commit_point = match &self.device {
            Some(cuda) => Some(platform::Point::record(&cuda.stream)?),
            None => None,
        };

        let mut state = self.state.borrow_mut();
        state.drain_completed_stream_points();
        let plan = lc_commit(&mut state.lifecycle, number).map_err(|_| {
            Error::Invariant(format!(
                "generation {number} is not on trial: generation {} serves",
                state.serving.number()
            ))
        })?;
        state.settle();
        let mut evicted_graphs = Vec::with_capacity(plan.evict.len());
        for (bid, generation) in plan.evict {
            if let Some(bucket) = state.ids.get(bid).cloned()
                && let Some(graph) = state.graphs.remove(&(bucket, generation))
            {
                evicted_graphs.push(graph);
            }
        }
        state.refresh_captured_count();
        let stale_staged: Vec<(Bucket, u64)> = state
            .staged_cold
            .keys()
            .filter(|(_, generation)| *generation != number)
            .cloned()
            .collect();
        for key in stale_staged {
            if let Some(graph) = state.staged_cold.remove(&key) {
                evicted_graphs.push(graph);
            }
        }
        // Keep `state.profiles` synchronized with the committed generation `number`:
        // - Every active serving graph remaining in `state.graphs` (captured/retargeted for
        //   `number` or explicitly kept unchanged) is authoritative for `number`.
        // - For `Change::Model`, replace prior-generation tables with the staged candidate profiles
        //   so cold and eager buckets reflect the new model's launches.
        // - For `Change::Sources` (identical model modules), retarget uncaptured cold/eager tables
        //   with `replaced` so `Graphs::keys()` retains them across consecutive source updates.
        // - Otherwise, invalidate uncaptured buckets' prior-generation launch tables (preserving
        //   sizing watermarks) so cold buckets never mismatch `check_profile` on first hit even
        //   when all prior kernel keys still exist in `number`.
        let serving_buckets: BTreeSet<Bucket> = state
            .graphs
            .keys()
            .map(|(bucket, _)| bucket.clone())
            .collect();
        let serving_tables: Vec<(Bucket, Vec<LaunchRecord>)> = serving_buckets
            .iter()
            .filter_map(|bucket| {
                state
                    .served(bucket)
                    .map(|(_, graph)| (bucket.clone(), graph.table.clone()))
            })
            .collect();
        let kept_kernels: Vec<Arc<Generation>> = state
            .generations
            .iter()
            .filter(|&(&g, _)| g != number)
            .map(|(_, kernels)| Arc::clone(kernels))
            .collect();
        let has_device = self.device.is_some();
        let committed_gen = Arc::clone(&state.serving);
        let staged = state
            .staged_profiles
            .take()
            .filter(|(g, _)| *g == number)
            .map(|(_, staged)| staged);
        match staged {
            Some(StagedProfiles::Profiles(mut candidate)) => {
                candidate.stamp_table_generation(number);
                state.profiles.clear_tables();
                state.profiles.adopt(&candidate, number);
                for (bucket, table) in serving_tables {
                    state.profiles.set_table_for(bucket, table, number);
                }
                state.profiles.retain_tables(|bucket, table| {
                    if serving_buckets.contains(bucket) {
                        return true;
                    }
                    table.iter().all(|record| {
                        let launched = has_device
                            || kept_kernels.iter().any(|kept| kept.contains(&record.key));
                        !launched || committed_gen.contains(&record.key)
                    })
                });
            }
            Some(StagedProfiles::Retarget(replaced)) => {
                state.profiles.retarget_tables(
                    &replaced,
                    number,
                    |bucket, original, retargeted| {
                        if serving_buckets.contains(bucket) {
                            return true;
                        }
                        original.iter().zip(retargeted).all(|(orig, next_rec)| {
                            let launched = has_device
                                || kept_kernels.iter().any(|kept| kept.contains(&orig.key));
                            !launched || committed_gen.contains(&next_rec.key)
                        })
                    },
                );
                for (bucket, table) in serving_tables {
                    state.profiles.set_table_for(bucket, table, number);
                }
            }
            None => {
                state
                    .profiles
                    .retain_tables(|bucket, _| serving_buckets.contains(bucket));
                for (bucket, table) in serving_tables {
                    state.profiles.set_table_for(bucket, table, number);
                }
            }
        }

        // Remove superseded generation handles; park them behind `commit_point` on GPU so their
        // kernel references stay alive until every in-flight replay on `cuda.stream` completes.
        let mut evicted_generations = Vec::new();
        let superseded_ids: Vec<u64> = state
            .generations
            .keys()
            .copied()
            .filter(|&g| g != number)
            .collect();
        for g in superseded_ids {
            if let Some(gen_handle) = state.generations.remove(&g) {
                evicted_generations.push(gen_handle);
            }
        }
        if !has_device {
            while state.pass_one_stream_item() {}
        } else if state.untracked_stream_entries() > 0
            && let Some(cuda) = &self.device
            && let Ok(drain_point) = platform::Point::record(&cuda.stream)
        {
            state.record_stream_drain_point(drain_point);
        }
        drop(state);

        if let Some(point) = commit_point
            && (!evicted_graphs.is_empty() || !evicted_generations.is_empty())
        {
            platform::reclaim::park(vec![point], (evicted_graphs, evicted_generations));
        } else {
            drop((evicted_graphs, evicted_generations));
        }
        Ok(())
    }

    /// Rolls generation `number` back. Being prepared, its buckets switched ahead serve their
    /// kept graphs again from the next batch on and its graphs are released; on trial, the kept
    /// generation serves again from the next batch on and the rolled-back generation's graphs
    /// are released. A graph is released once the device has passed the last batch that
    /// replayed it, through the process's reclaimer, which the rollback does not wait for (as
    /// [`Graphs::commit`]).
    ///
    /// # Errors
    ///
    /// When `number` is neither on trial nor being prepared, or the device cannot be waited
    /// for.
    pub fn rollback(&self, number: u64) -> Result<()> {
        {
            let state = self.state.borrow();
            let valid = (state.lifecycle.phase() == Phase::Trial
                && state.lifecycle.serving() == number)
                || (state.lifecycle.phase() == Phase::Preparing
                    && state.lifecycle.next_gen() == Some(number));
            if !valid {
                return Err(Error::Invariant(format!(
                    "generation {number} is neither on trial nor being prepared: generation {} serves",
                    state.serving.number()
                )));
            }
        }
        self.settle()?;

        let mut state = self.state.borrow_mut();
        let plan = lc_rollback(&mut state.lifecycle, number).map_err(|_| {
            Error::Invariant(format!(
                "generation {number} is neither on trial nor being prepared: generation {} serves",
                state.serving.number()
            ))
        })?;
        if state.serving.number() != plan.restored_serving {
            let kept = state
                .generations
                .get(&plan.restored_serving)
                .cloned()
                .ok_or_else(|| {
                    Error::Invariant(format!(
                        "restored generation {} handle missing at rollback",
                        plan.restored_serving
                    ))
                })?;
            if let Some(cuda) = &self.device {
                cuda.launching.set_kernels(Arc::clone(&kept));
            }
            state.serving = kept;
        }
        state.settle();
        let mut dropped_graphs = Vec::with_capacity(plan.evict.len());
        for (bid, generation) in plan.evict {
            if let Some(bucket) = state.ids.get(bid).cloned()
                && let Some(graph) = state.graphs.remove(&(bucket, generation))
            {
                dropped_graphs.push(graph);
            }
        }
        state.refresh_captured_count();
        let stale_staged: Vec<(Bucket, u64)> = state
            .staged_cold
            .keys()
            .filter(|(_, generation)| *generation == number)
            .cloned()
            .collect();
        for key in stale_staged {
            if let Some(graph) = state.staged_cold.remove(&key) {
                dropped_graphs.push(graph);
            }
        }
        if state
            .staged_profiles
            .as_ref()
            .is_some_and(|(g, _)| *g == number)
        {
            state.staged_profiles = None;
        }
        let dropped_generation = state.generations.remove(&number);
        drop(state);
        if !dropped_graphs.is_empty() || dropped_generation.is_some() {
            // `self.settle()` has already synchronized the device stream, so tearing down the
            // rolled-back graphs and generation handle on the low-priority reaper avoids blocking
            // the serving worker thread on `cuGraphExecDestroy` or host teardown.
            crate::reaper::reap((dropped_graphs, dropped_generation));
        }
        Ok(())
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
                let uses = self.state.borrow().uses_of(&bucket);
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

    /// Builds an off-worker [`PendingInstantiation`] plan for `bucket`'s chosen graph at `stamp`
    /// when it is an uninstantiated `at_first_replay` template (`executable.renewed().is_none()`),
    /// marking it wanted so background renewals track it as well. Returns `Ok(None)` when the
    /// runner holds no device or the bucket's executable has already been instantiated.
    ///
    /// # Errors
    ///
    /// When cloning the graph's template handles fails.
    pub(crate) fn plan_instantiate_bucket(
        &self,
        bucket: &Bucket,
        stamp: u64,
    ) -> Result<Option<PendingInstantiation>> {
        let Some(cuda) = &self.device else {
            return Ok(None);
        };
        self.plan_instantiate_bucket_on(bucket, stamp, cuda.stream.device())
    }

    /// As [`Self::plan_instantiate_bucket`], targeting an explicit `device` so pure-CPU unit
    /// tests can exercise single-bucket first-replay planning without a live CUDA stream.
    pub(super) fn plan_instantiate_bucket_on(
        &self,
        bucket: &Bucket,
        stamp: u64,
        device: platform::DeviceId,
    ) -> Result<Option<PendingInstantiation>> {
        let mut state = self.state.borrow_mut();
        let Some((generation, _)) = state.chosen(bucket, Some(stamp)) else {
            return Ok(None);
        };
        let key = (bucket.clone(), generation);
        let Some(graph) = state.graphs.get_mut(&key) else {
            return Ok(None);
        };
        if !graph.at_first_replay {
            return Ok(None);
        }
        let Some(executable) = graph.executable.as_ref() else {
            return Ok(None);
        };
        if executable.renewed().is_some() {
            return Ok(None);
        }
        graph.wanted = true;
        let cloned = executable.clone_for_instantiation()?;
        Ok(Some(PendingInstantiation {
            key,
            device,
            executable: cloned,
            first: true,
        }))
    }

    /// Builds off-worker [`PendingInstantiation`] plans for every graph held by these graphs
    /// whose executable is not current ([`Executable::needs_refresh`]) and that is instantiated
    /// ahead of its replay: every graph but those instantiated at first replay alone
    /// ([`Graphs::install_at_first_replay`]), and those too once a step wanted them. Performs
    /// zero CUDA, NVML, or Storage Server calls, so the thread that launches steps makes the
    /// plans and installs what the background instantiated ([`Graphs::install_instantiated`]);
    /// a step meanwhile runs the bucket's forward eagerly ([`Graphs::launch_step`]).
    ///
    /// Graphs that hold no device return an empty plan.
    ///
    /// # Errors
    ///
    /// When cloning a graph's template handles fails.
    pub(crate) fn plan_instantiate(&self) -> Result<Vec<PendingInstantiation>> {
        let Some(cuda) = &self.device else {
            return Ok(Vec::new());
        };
        self.plan_instantiate_on(cuda.stream.device())
    }

    /// Retires unlaunched graphs off the worker thread so `cuGraphDestroy` / `cuGraphExecDestroy`
    /// never acquires the process-wide NVIDIA driver lock on the serving worker thread.
    fn retire_unlaunched_graphs(&self, retired: Vec<Graph>) {
        if retired.is_empty() {
            return;
        }
        if self.device.is_some() {
            crate::reaper::run(move |_| {
                drop(retired);
                crate::heap::release();
            });
        } else {
            drop(retired);
        }
    }

    /// Retires replaced or stale executables off the worker thread: any executable that was
    /// previously instantiated (`renewed().is_some()`) may still be executing on `cuda.stream`,
    /// so it is parked behind a non-blocking stream point via [`platform::reclaim::park`] (or
    /// quarantined if recording the point fails); uninstantiated templates are reaped directly on
    /// the low-priority reaper thread.
    fn retire_executables(&self, retired: Vec<Executable>) {
        if retired.is_empty() {
            return;
        }
        let Some(cuda) = &self.device else {
            drop(retired);
            return;
        };
        let may_be_in_flight = retired.iter().any(|exec| exec.renewed().is_some());
        if may_be_in_flight {
            match platform::Point::record(&cuda.stream) {
                Ok(point) => platform::reclaim::park(vec![point], retired),
                Err(_) => {
                    // Never drop a potentially executing `CUgraphExec` synchronously on the worker
                    // thread or before the stream drains; quarantine it for process lifetime.
                    self.state.borrow_mut().stream_drains.mark_faulted();
                    platform::reclaim::quarantine(retired);
                }
            }
        } else {
            crate::reaper::run(move |_| {
                drop(retired);
                crate::heap::release();
            });
        }
    }

    /// As [`Self::plan_instantiate`], targeting an explicit `device` so unit tests can exercise
    /// the split plan/execute/install flow without a live CUDA stream.
    ///
    /// When a graph already holds a stale `CUgraphExec` (`renewed().is_some()` and
    /// `needs_refresh()`), that executable can never be launched again (`replay_needs_refresh`
    /// forces eager execution until refreshed). Replacing it immediately with a template-only
    /// placeholder and parking the dead `CUgraphExec` for reclamation prevents 2x graph VRAM
    /// bloat while off-worker instantiation builds the replacement executables.
    pub(super) fn plan_instantiate_on(
        &self,
        device: platform::DeviceId,
    ) -> Result<Vec<PendingInstantiation>> {
        let mut retired = Vec::new();
        let plans = {
            let mut state = self.state.borrow_mut();
            let mut keys: Vec<(Bucket, u64)> = state
                .graphs
                .iter()
                .filter(|(_, graph)| graph.instantiated_ahead())
                .map(|(key, _)| key.clone())
                .collect();
            keys.sort_by(|a, b| a.1.cmp(&b.1).then_with(|| a.0.cmp(&b.0)));

            let mut plans = Vec::with_capacity(keys.len());
            for key in keys {
                let Some(graph) = state.graphs.get_mut(&key) else {
                    continue;
                };
                let Some(executable) = graph.executable.as_ref() else {
                    continue;
                };
                let was_instantiated = executable.renewed().is_some();
                let first = !was_instantiated && graph.costs.bytes.is_none();
                let cloned = executable.clone_for_instantiation()?;
                if was_instantiated {
                    // Strip the unlaunchable stale `CUgraphExec` right away while retaining its
                    // uninstantiated template in `state.graphs` so aborts/retries stay intact.
                    let placeholder = executable.clone_for_instantiation()?;
                    if let Some(stale) = graph.executable.replace(placeholder) {
                        retired.push(stale);
                    }
                }
                plans.push(PendingInstantiation {
                    key,
                    device,
                    executable: cloned,
                    first,
                });
            }
            plans
        };
        self.retire_executables(retired);
        Ok(plans)
    }

    /// Installs off-worker instantiated executables produced by [`PendingInstantiation::execute`]
    /// back into `self.state` in microseconds (zero CUDA/NVML/RPC calls on the worker thread).
    ///
    /// Skips any graph that was evicted or already instantiated at a newer renewal count in the
    /// meantime, retiring replaced executables off the worker thread so `cuGraphExecDestroy`
    /// never contends on the NVIDIA driver lock during serving steps.
    pub(crate) fn install_instantiated(&self, installed: Vec<InstantiatedGraph>) {
        if installed.is_empty() {
            return;
        }
        let mut replaced = Vec::new();
        {
            let mut state = self.state.borrow_mut();
            for item in installed {
                let Some(graph) = state.graphs.get_mut(&item.key) else {
                    replaced.push(item.executable);
                    continue;
                };
                let existing_renewed = graph.executable.as_ref().and_then(Executable::renewed);
                let incoming_renewed = item.executable.renewed();
                if existing_renewed.is_some() && existing_renewed >= incoming_renewed {
                    replaced.push(item.executable);
                    continue;
                }
                if let Some(old) = graph.executable.replace(item.executable) {
                    replaced.push(old);
                }
                if item.first && graph.costs.bytes.is_none() {
                    graph.costs.instantiate = item.instantiate;
                    graph.costs.bytes = item.bytes;
                }
            }
        }
        self.retire_executables(replaced);
    }

    /// Instantiates every graph these graphs hold that is not instantiated, each measuring the
    /// device bytes its instantiation takes ([`Costs::bytes`]): what a worker does at the end of
    /// its warm-up, before it serves (`Worker::instantiate`). No replay then instantiates a
    /// graph on the serving thread, and the bytes of every serving graph are known when the rank
    /// reserves its standing update room. Each graph runs in its per-GPU `MeasuredWindow`, while
    /// `Graph::instantiate` coordinates with serving collectives through
    /// `driver_gate::enter_driver_op`. Graphs that hold no device instantiate nothing.
    ///
    /// Plans are executed and installed one bucket at a time so transient driver memory stays
    /// bounded to a single bucket rather than buffering all instantiated graphs at once.
    ///
    /// # Errors
    ///
    /// When the driver refuses an instantiation or the device's memory cannot be read.
    pub fn instantiate(&self, background: &platform::Background) -> Result<()> {
        let plans = self.plan_instantiate()?;
        for plan in plans {
            let ready = plan.execute(background)?;
            self.install_instantiated(vec![ready]);
        }
        Ok(())
    }

    /// Whether `bucket`'s chosen graph for `stamp` is an `install_at_first_replay` template whose
    /// executable has never been instantiated yet. Already-instantiated buckets (including those
    /// awaiting an asynchronous refresh after a renewal bump) return `false`.
    pub(crate) fn needs_first_replay(&self, bucket: &Bucket, stamp: u64) -> bool {
        self.device.is_some() && self.needs_first_replay_unconditional(bucket, stamp)
    }

    /// Device-independent core of [`Self::needs_first_replay`] for pure-CPU unit tests.
    pub(super) fn needs_first_replay_unconditional(&self, bucket: &Bucket, stamp: u64) -> bool {
        let state = self.state.borrow();
        let Some((_, graph)) = state.chosen(bucket, Some(stamp)) else {
            return false;
        };
        graph.at_first_replay
            && graph
                .executable
                .as_ref()
                .is_some_and(|executable| executable.renewed().is_none())
    }

    /// Whether a graph these graphs hold waits for the background to instantiate it
    /// ([`Graphs::plan_instantiate`]): one instantiated ahead of its replay whose executable is
    /// not current, after the process's renewal number moved ([`crate::profiling::graph_renewals`])
    /// or once a step wanted a graph instantiated at first replay alone. A comparison of
    /// numbers, which the thread that launches steps makes after a step to hand the plans to the
    /// background; it calls no driver.
    pub(crate) fn wants_instantiation(&self) -> bool {
        self.device.is_some()
            && self
                .state
                .borrow()
                .graphs
                .values()
                .any(Graph::instantiated_ahead)
    }

    /// Evicts serving graphs that have never been replayed (`uses == 0`) while the runner is
    /// `Steady` and actively serving at least one other bucket.
    ///
    /// Called before preparing a live generation update so inactive startup buckets do not cause
    /// redundant background planning/capture/instantiation beside active decode traffic; if a
    /// future batch needs an evicted bucket, `Graphs::needs_capture` captures it on demand under
    /// the active generation. Idle runners (`all uses == 0`) evict nothing.
    pub fn evict_unused(&self) -> Vec<Bucket> {
        self.evict_unused_matching(|_| true)
    }

    /// Like [`Graphs::evict_unused`], but only evicts unused (`uses == 0`) serving graphs for
    /// which `predicate(bucket)` returns `true`.
    ///
    /// Preserves unchanged or retargetable graphs across a generation update so buckets that did
    /// not change remain hot and instantiated without triggering foreground on-demand captures
    /// later (for example when a role changes from prefill to decode/unified).
    pub fn evict_unused_matching(&self, predicate: impl Fn(&Bucket) -> bool) -> Vec<Bucket> {
        let mut state = self.state.borrow_mut();
        if !matches!(state.lifecycle.phase(), Phase::Steady)
            || !state.uses.values().any(|&count| count > 0)
        {
            return Vec::new();
        }
        let serving = state.serving.number();
        let candidates: Vec<(Bucket, hlse_core::graph_lease::GraphId)> = state
            .graphs
            .keys()
            .filter_map(|(bucket, generation)| {
                if *generation != serving {
                    return None;
                }
                if state.uses_of(bucket) > 0 {
                    return None;
                }
                if !predicate(bucket) {
                    return None;
                }
                let bid = state.lookup_bucket(bucket)?;
                let gid = *state.lifecycle.active().get(&(bid, *generation))?;
                let rec = state.lifecycle.graphs().get(&gid)?;
                (!rec.launched).then(|| (bucket.clone(), gid))
            })
            .collect();

        let mut evicted = Vec::with_capacity(candidates.len());
        let mut dropped = Vec::with_capacity(candidates.len());
        for (bucket, gid) in candidates {
            if lc_ack(
                &mut state.lifecycle,
                LifecycleInput::DropGraph { graph: gid },
            )
            .is_ok()
            {
                let _ = lc_ack(
                    &mut state.lifecycle,
                    LifecycleInput::ReturnLeases { graph: gid },
                );
                if let Some(graph) = state.graphs.remove(&(bucket.clone(), serving)) {
                    state.evicted_ready.push((serving, bucket.clone()));
                    dropped.push(graph);
                }
                evicted.push(bucket);
            }
        }
        if !dropped.is_empty() {
            state.refresh_captured_count();
        }
        drop(state);
        if !dropped.is_empty() {
            // Evicted unused graphs were never launched (`!rec.launched`), so deferring their
            // `cuGraphExecDestroy` / capture-arena teardown to the low-priority reaper thread
            // prevents `hlse.worker.prepare` from burning tens of milliseconds on the worker loop.
            crate::reaper::run(move |_| {
                drop(dropped);
                crate::heap::release();
            });
        }
        evicted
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

    /// The kernels the profiled buckets launch, deduplicated by `(operator, key)`: what the
    /// engine resolves for a generation these graphs serve.
    pub fn keys(&self) -> BTreeSet<LaunchRecord> {
        let state = self.state.borrow();

        state
            .profiles
            .tables()
            .flatten()
            .map(LaunchRecord::key_only)
            .collect()
    }

    /// Distinct `(dtype, merged_rank)` layouts written during the profile runs of these graphs.
    pub fn written_layouts(&self) -> std::collections::HashSet<(DType, usize)> {
        self.state.borrow().profiles.written_layouts().clone()
    }

    /// The bytes of device memory a runner of the profiled buckets needs for its region: its
    /// calls' device state ([`Graphs::state_bytes`]), its input tensors, and the furthest byte
    /// any profiled forward allocated.
    pub fn peak(&self) -> u64 {
        let adopted = self.state.borrow().profiles.peak;

        self.state_bytes().next_multiple_of(ALIGNMENT)
            + self.inputs.next_multiple_of(ALIGNMENT)
            + self.profile.peak().max(adopted)
    }

    /// The bytes of the shadow region a per-operator comparison of the forwards of `buckets`
    /// needs ([`Graphs::run_shadow_diagnostic`]): the most one launch of the profiled forward of
    /// any of them carves from it, its outputs and the operands it writes in place (`ops::call`).
    /// The comparison compares each call as soon as both kernels ran it, so the region holds one
    /// call's shadow outputs at a time. The buckets are those a diagnostic forward computes: a
    /// bucket the runner computes for another purpose (the settle of its state rings) is never
    /// compared, and what its calls would carve takes no part of the region. A bucket of no
    /// profile takes none.
    pub fn shadow_peak(&self, buckets: &[Bucket]) -> u64 {
        self.state.borrow().profiles.diagnostic_bytes_for(buckets)
    }

    /// The most page-locked bytes one diagnostic forward of any of `buckets` holds at once from
    /// the staging its thread reserves before it (`platform::reserve_pinned`): the comparison of
    /// one call at a time, the call whose comparison holds the most
    /// ([`ops::LaunchRecord::comparison_bytes`]), as the profile run of each bucket recorded it.
    /// Zero for buckets no profile ran.
    pub(crate) fn comparison_staging(&self, buckets: &[Bucket]) -> u64 {
        self.state.borrow().profiles.readback_bytes_for(buckets)
    }

    /// The bytes of the values area of one slot of the input buffer: what the host values of
    /// any profiled forward take there, each copy at the most its alignment adds to it
    /// ([`input_bound`]). A forward of no more copies and no more bytes than a profiled one
    /// fits whatever its sizes, which is what bounds an eager forward over shapes no profile
    /// ran: its runner profiles a forward that dominates it in both.
    pub fn input_peak(&self) -> u64 {
        let state = self.state.borrow();
        let bound = state.profiles.max_inputs();
        let held = state.buffer.as_ref().map_or(0, InputBuffer::values_bytes);
        let adopted = state.profiles.input_peak;

        bound.max(held).max(self.profile.input_peak()).max(adopted)
    }

    /// The most bytes of outputs one step of these graphs reads back to the host: what the
    /// profile runs of its buckets, captured and eager, returned at most ([`Profiles`]), and the
    /// outputs of every held graph, each output from an [`ALIGNMENT`] boundary as the runner's
    /// readback lays them out.
    pub(crate) fn outputs_bytes(&self) -> u64 {
        let state = self.state.borrow();
        let captured = state
            .graphs
            .values()
            .map(|graph| super::outputs_bytes(&graph.outputs))
            .max()
            .unwrap_or(0);
        captured.max(state.profiles.outputs)
    }

    /// The page-locked bytes one step of these graphs carves at most from the memory the rank
    /// reserved for its steps: an eager run's staging ([`Graphs::run_eager`], at least
    /// [`Graphs::input_peak`]) and an input slot taken while every slot is still read
    /// ([`Graphs::replay`]). Zero for graphs that hold no device.
    pub(crate) fn host_staging(&self, eager: u64) -> u64 {
        if self.device.is_none() {
            return 0;
        }
        let staging = self.eager_staging(eager);
        let slot = self
            .state
            .borrow()
            .buffer
            .as_ref()
            .map_or(0, InputBuffer::staging_bytes);
        staging + slot
    }

    /// The launch table of `bucket`: its serving graph's when it is captured, otherwise its
    /// profile run's; `None` for a bucket neither captured nor profiled.
    pub fn launch_table(&self, bucket: &Bucket) -> Option<Vec<LaunchRecord>> {
        let state = self.state.borrow();

        match state.served(bucket) {
            Some((_, graph)) => Some(graph.table.clone()),
            None => state.profiles.table(bucket).map(<[LaunchRecord]>::to_vec),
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

        state
            .graphs
            .keys()
            .filter(|(bucket, _)| holds(bucket) && state.chosen(bucket, state.stamp).is_some())
            .map(|(bucket, _)| bucket)
            .min()
            .cloned()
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
        self.replay_inner(bucket, None)
    }

    /// Replays `bucket` using a [`super::barrier::LaunchPermit`] already obtained from
    /// [`super::barrier::LaunchBarrier::enter_consensus`], without re-entering the launch
    /// barrier.
    pub(crate) fn replay_with_permit(
        &self,
        bucket: &Bucket,
        launch_permit: Option<super::barrier::LaunchPermit>,
    ) -> Result<Vec<Tensor>> {
        self.replay_inner(bucket, Some(launch_permit))
    }

    fn replay_inner(
        &self,
        bucket: &Bucket,
        pre_acquired_permit: Option<Option<super::barrier::LaunchPermit>>,
    ) -> Result<Vec<Tensor>> {
        let cuda = self.cuda()?;
        let (slot, generation, copy_bytes) = self.take_prepared(bucket)?;
        let generation = generation.ok_or_else(|| {
            Error::Invariant(format!("bucket {bucket} has no captured graph to replay"))
        })?;
        let key = (bucket.clone(), generation);

        // Validate graph/executable presence and complete all fallible host preparation
        // (executable currency, backend lookup, copy batch validation/slicing, and region/arena
        // lease acquisition) BEFORE consuming `(step, align_step)` and entering the collective
        // launch barrier, so any local error preserves `align_step` for `abort_pending_launch`
        // and wakes sibling ranks instead of stranding them in NCCL while leaving zero stale H2D
        // writes on `cuda.stream`. A step never instantiates: its caller replays only a bucket
        // whose executable is current ([`Graphs::is_current`]), and runs it eagerly otherwise.
        if self.replay_needs_refresh(&key)? {
            self.want(&key);
            return Err(Error::State(
                "the bucket's executable is not current: the background instantiates it",
            ));
        }
        let backend = backend(&cuda.stream)?;
        let copy_batch = self.prepare_graph_copies(slot, &key, copy_bytes)?;
        let held = self.launch_leases(cuda)?;

        let (step, align) = self.take_launch_meta();
        let launch_permit = match pre_acquired_permit {
            Some(permit) => permit,
            None => {
                let barrier = self
                    .launch_barrier
                    .borrow()
                    .as_ref()
                    .map(|(barrier, _)| Arc::clone(barrier));
                match (align, barrier) {
                    (Some(align), Some(barrier)) => Some(barrier.enter(align)?),
                    _ => None,
                }
            }
        };

        self.launch_prepared(
            cuda,
            &*backend,
            key,
            (slot, step),
            (held, copy_batch),
            launch_permit,
        )
    }

    /// Issues the step [`Graphs::prepare_inputs`] prepared for `bucket`, choosing deterministically
    /// across all local collective ranks between CUDA graph replay and eager execution through
    /// [`super::barrier::LaunchBarrier::enter_consensus`].
    ///
    /// When `force_eager` is `false` and `bucket` has an installed graph for the batch's generation
    /// stamp whose executable is current, this rank votes
    /// [`super::barrier::StepExecution::GraphLaunch`]; otherwise it votes
    /// [`super::barrier::StepExecution::Eager`]. A step never instantiates an executable: one
    /// that is not current (never instantiated, or stale after a renewal) is marked wanted and
    /// the background instantiates it ([`Graphs::plan_instantiate`]), while this step and those
    /// before the background installs it run eagerly. If any local rank in the collective barrier votes
    /// eager (for example while its background cold capture is still in flight), every rank runs
    /// eager together under `CAPTURE_PLAN_GATE (Side B) -> GATE (Side A)` without aborting or
    /// splitting collective modes.
    pub(crate) fn launch_step(
        &self,
        runner: &dyn super::Forward,
        bucket: &Bucket,
        force_eager: bool,
    ) -> Result<Vec<Tensor>> {
        use super::barrier::StepExecution;

        let cuda = self.cuda()?;
        let (slot, generation, copy_bytes) = self.take_prepared(bucket)?;

        let mut replay_key = match (force_eager, generation) {
            (false, Some(generation)) => Some((bucket.clone(), generation)),
            _ => None,
        };
        if let Some(key) = &replay_key
            && self.replay_needs_refresh(key)?
        {
            self.want(key);
            replay_key = None;
        }
        // Complete all fallible preparation for the voted path BEFORE entering `enter_consensus`
        // so any validation/lease error surfaces before peer ranks rendezvous. Hot `GraphLaunch`
        // steps skip building `prepare_eager_copies` and `lend_values` on the fast path; if a
        // peer rank downgrades consensus to `Eager` during a cold capture, `prepare_graph_copies`
        // already validated `(slot, inputs_at, copy_bytes)` and the rare eager branch prepares
        // its copies and host values lazily right before launching.
        let (backend_dev, mut graph_copies, mut eager_copies) = if let Some(key) = &replay_key {
            let dev = backend(&cuda.stream)?;
            let copies = self.prepare_graph_copies(slot, key, copy_bytes)?;
            (Some(dev), Some(copies), None)
        } else {
            let copies = self.prepare_eager_copies(slot, copy_bytes)?;
            self.lend_values(&cuda.launching, slot)?;
            (None, None, Some(copies))
        };
        let held = self.launch_leases(cuda)?;

        let (step, align) = self.take_launch_meta();
        let barrier = self
            .launch_barrier
            .borrow()
            .as_ref()
            .map(|(barrier, _)| Arc::clone(barrier));
        let requested = if replay_key.is_some() {
            StepExecution::GraphLaunch
        } else {
            StepExecution::Eager
        };
        let (launch_permit, resolved) = match (align, barrier) {
            (Some(align), Some(barrier)) => {
                let (permit, mode) = barrier.enter_consensus(align, requested)?;
                (Some(permit), mode)
            }
            _ => (None, requested),
        };

        match resolved {
            StepExecution::GraphLaunch => {
                let key = replay_key.take().ok_or_else(|| {
                    Error::Invariant(format!(
                        "collective launch barrier resolved GraphLaunch for uncaptured bucket \
                         {bucket}"
                    ))
                })?;
                let backend_dev = backend_dev.ok_or_else(|| {
                    Error::Invariant("missing CUDA backend device for graph replay".into())
                })?;
                let copy_batch = graph_copies.take().ok_or_else(|| {
                    Error::Invariant("missing prepared input copies for graph replay".into())
                })?;
                self.launch_prepared(
                    cuda,
                    &*backend_dev,
                    key,
                    (slot, step),
                    (held, copy_batch),
                    launch_permit,
                )
            }
            StepExecution::Eager => {
                drop(graph_copies);
                let eager_copies = match eager_copies.take() {
                    Some(copies) => copies,
                    None => {
                        let copies = self.prepare_eager_copies(slot, copy_bytes)?;
                        self.lend_values(&cuda.launching, slot)?;
                        copies
                    }
                };
                self.launch_eager_prepared(
                    cuda,
                    runner,
                    bucket,
                    (slot, step),
                    (held, eager_copies),
                    launch_permit,
                )
            }
        }
    }

    /// Validates and builds the H2D copy batch for replaying `key` from `slot` without issuing
    /// stream work, so all copy/lease errors surface before the collective launch barrier.
    pub(super) fn prepare_graph_copies(
        &self,
        slot: usize,
        key: &(Bucket, u64),
        copy_bytes: u64,
    ) -> Result<platform::CopyBatch> {
        let state = self.state.borrow();
        let graph = state.graphs.get(key).ok_or_else(|| {
            Error::Invariant(format!(
                "bucket {} has no graph of generation {} to replay",
                key.0, key.1
            ))
        })?;
        let buffer = state
            .buffer
            .as_ref()
            .ok_or(Error::State("the graph holds no executable to replay"))?;
        buffer.prepare_copies(slot, self.inputs_at().as_ref(), copy_bytes, &graph.copies)
    }

    /// Validates and builds the column H2D copy batch for eager execution from `slot` without
    /// issuing stream work, so all copy/lease errors surface before the collective launch barrier.
    pub(super) fn prepare_eager_copies(
        &self,
        slot: usize,
        copy_bytes: u64,
    ) -> Result<platform::CopyBatch> {
        self.with_buffer(|buffer| {
            buffer.prepare_copies(slot, self.inputs_at().as_ref(), copy_bytes, &[])
        })
    }

    /// Checks whether `key`'s installed graph executable needs instantiation or renewal without
    /// consuming step/alignment state.
    pub(super) fn replay_needs_refresh(&self, key: &(Bucket, u64)) -> Result<bool> {
        let state = self.state.borrow();
        let graph = state.graphs.get(key).ok_or_else(|| {
            Error::Invariant(format!(
                "bucket {} has no graph of generation {} to replay",
                key.0, key.1
            ))
        })?;
        let (Some(executable), true) = (graph.executable.as_ref(), state.buffer.is_some()) else {
            return Err(Error::State("the graph holds no executable to replay"));
        };
        Ok(executable.needs_refresh())
    }

    /// Consumes `(step, align_step)` right before entering the collective launch barrier, after
    /// every fallible pre-barrier preparation step has succeeded.
    pub(super) fn take_launch_meta(&self) -> (Option<u64>, Option<u64>) {
        let mut state = self.state.borrow_mut();
        (state.step.take(), state.align_step.take())
    }

    /// Marks `bucket`'s chosen `at_first_replay` graph wanted ahead of its first replay when its
    /// executable is not current yet, so background instantiation starts during earlier calls of
    /// the same request (e.g. `encode` before `denoise`). Calls no driver.
    pub(crate) fn want_bucket(&self, bucket: &Bucket) {
        let mut state = self.state.borrow_mut();
        let Some(bid) = state.lookup_bucket(bucket) else {
            return;
        };
        let Some(generation) = state.lifecycle.chosen(bid, state.stamp) else {
            return;
        };
        let Some(graph) = state.graphs.get_mut(&(bucket.clone(), generation)) else {
            return;
        };
        if !graph.wanted
            && graph.at_first_replay
            && graph
                .executable
                .as_ref()
                .is_some_and(Executable::needs_refresh)
        {
            graph.wanted = true;
        }
    }

    /// Marks `key`'s graph wanted by a step that found its executable not current, so the
    /// background instantiates it ([`Graphs::wants_instantiation`]).
    fn want(&self, key: &(Bucket, u64)) {
        if let Some(graph) = self.state.borrow_mut().graphs.get_mut(key) {
            graph.wanted = true;
        }
    }

    /// Whether `bucket`'s graph of the batch's generation stamp can be replayed now: installed,
    /// holding an executable that is current. A step that finds it is not replays nothing and
    /// runs the bucket's forward eagerly; the graph is then marked wanted, so the background
    /// instantiates it ([`Graphs::wants_instantiation`]).
    pub(crate) fn is_current(&self, bucket: &Bucket) -> bool {
        let key = {
            let state = self.state.borrow();
            let Some((generation, _)) = state.chosen(bucket, state.stamp) else {
                return false;
            };
            (bucket.clone(), generation)
        };
        match self.replay_needs_refresh(&key) {
            Ok(false) => true,
            Ok(true) => {
                self.want(&key);
                false
            }
            Err(_) => false,
        }
    }

    /// Issues staged H2D input copies, launches the captured executable under `launch_permit`,
    /// records tracing/lifecycle state, and returns the graph's output tensors.
    fn launch_prepared(
        &self,
        cuda: &Cuda,
        backend: &dyn tensor::backend::BackendDevice,
        key: (Bucket, u64),
        (slot, step): (usize, Option<u64>),
        (mut held, copy_batch): (platform::Event<platform::Recording>, platform::CopyBatch),
        launch_permit: Option<super::barrier::LaunchPermit>,
    ) -> Result<Vec<Tensor>> {
        let mut state = self.state.borrow_mut();
        let bid = state.intern_bucket(&key.0);
        let State {
            lifecycle,
            graphs,
            buffer,
            uses,
            lru_tick,
            last_used,
            counts,
            ..
        } = &mut *state;
        let graph = graphs.get_mut(&key).ok_or_else(|| {
            Error::Invariant(format!(
                "bucket {} has no graph of generation {} to replay",
                key.0, key.1
            ))
        })?;
        let (Some(executable), Some(buffer)) = (graph.executable.as_mut(), buffer.as_mut()) else {
            return Err(Error::State("the graph holds no executable to replay"));
        };

        // The copies and the launch return their leases behind one point, after the launch.
        held.join(copy_batch.submit(&cuda.stream)?)?;
        buffer.release(slot, &cuda.stream)?;

        // The backend launches the recording on the stream of the context installed here.
        let _guard = cuda.launching.enter();
        let launched = bracket(&cuda.stream, cuda.markers.as_deref(), step, || {
            executable.launch(backend)
        });
        drop(launch_permit);
        if let Err(err) = launched.and_then(|inner| inner) {
            drop(held);
            return Err(err);
        }
        cuda.traced_forward(&graph.outputs, Some(&mut held))?;
        drop(held);
        cuda.done.record(&cuda.stream)?;
        // Record the first launch of this graph handle in `GraphLifecycle` so `evict_unused` sees
        // accurate `rec.launched` state without growing `stream_queue` per step.
        if let Some(&gid) = lifecycle.active().get(&(bid, key.1))
            && lifecycle
                .graphs()
                .get(&gid)
                .is_some_and(|rec| !rec.launched)
        {
            let _ = lc_launch(lifecycle, gid);
        }
        *uses.entry(bid).or_default() += 1;
        *lru_tick = lru_tick.saturating_add(1);
        last_used.insert(bid, *lru_tick);
        counts.record_replay(key.0, key.1, executable.kernel_nodes());
        let outputs = graph.outputs.clone();
        state.drain_completed_stream_points();

        Ok(outputs)
    }

    /// The kernels the serving forwards of these graphs launched since they were made: every
    /// kernel node of each replayed graph and every launch of each eager forward. Plans and
    /// captures are not serving forwards; graphs that hold no device launch none.
    pub(crate) fn launches(&self) -> u64 {
        self.state.borrow().counts.launches
    }

    /// The operator launches of the serving forwards since the last take, by operator and
    /// descriptor key: each entry of a replayed graph's launch table, and of the profile run's
    /// table of a forward run eagerly.
    pub fn take_kernels(&self) -> BTreeMap<KernelLaunch, u64> {
        let mut state = self.state.borrow_mut();
        state.settle();
        state.counts.take_kernels()
    }

    /// The serving forwards of these graphs since they were made, by how they ran: the graphs
    /// [`Graphs::replay`] launched, then the forwards [`Graphs::eager`] ran to the end.
    /// Plans and captures are not serving forwards; graphs that hold no device run none.
    pub(crate) fn forwards(&self) -> (u64, u64) {
        let state = self.state.borrow();
        (state.counts.replays, state.counts.eager)
    }

    // ---- Capture: the capture thread's graphs ----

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
        let number = next.number();

        let mut order = buckets;
        // A stable sort keeps the given order among buckets of as many replays.
        order.sort_by_key(|bucket| {
            let served = state.served(bucket).is_some();
            let uses = state.uses_of(bucket);
            (served, std::cmp::Reverse(uses))
        });

        let bids: Vec<BucketId> = order.iter().map(|b| state.intern_bucket(b)).collect();
        map_prepare_err(
            lc_ack(
                &mut state.lifecycle,
                LifecycleInput::Prepare {
                    next: number,
                    buckets: bids,
                },
            ),
            number,
        )?;
        state.generations.insert(number, next);
        Ok(order)
    }
}

/// Whether two launch tables hold the same launches: the same operators with the same keys in
/// the same order, breaks included. Module paths are not compared: they name where a launch
/// was issued, not what it launches.
pub(super) fn same_launches(left: &[LaunchRecord], right: &[LaunchRecord]) -> bool {
    left.len() == right.len()
        && left
            .iter()
            .zip(right)
            .all(|(left, right)| left.operator == right.operator && left.key == right.key)
}

/// Whether `next` launches the call under `key` with another kernel than `serving`.
fn kernel_changed(key: &ops::LaunchKey, serving: &Generation, next: &Generation) -> bool {
    let (held, new) = (serving.images(key), next.images(key));
    held.len() != new.len()
        || held
            .iter()
            .zip(&new)
            .any(|(held, new)| !Arc::ptr_eq(held, new))
}

/// The launches of `table` whose kernel is another in `next` than in `serving`, as indices
/// into the table's launches in launch order.
fn changed_launches(table: &[LaunchRecord], serving: &Generation, next: &Generation) -> Vec<usize> {
    table
        .iter()
        .enumerate()
        .filter(|(_, record)| kernel_changed(&record.key, serving, next))
        .map(|(index, _)| index)
        .collect()
}

/// Whether a bucket whose forward under `next` launches `profiled` needs a fresh capture beside
/// `serving` and `held`, the launches of the graph it serves from: it has no graph, its launches
/// are not the held graph's (another table, another fingerprint of an entry, other input
/// copies), a launch's kernel is another image in `next`, or `next` places other probe points.
/// A bucket none of these holds for captures the graph it holds.
pub(super) fn needs_generation_capture(
    profiled: &Launches,
    held: Option<&Launches>,
    serving: Option<&Generation>,
    next: &Generation,
    markers: Option<&crate::profiling::markers::Markers>,
) -> bool {
    let probes_moved = |serving: &Generation| {
        markers.is_some_and(|markers| markers.moved(serving.number(), next.number()))
    };
    match (held, serving) {
        (Some(held), Some(serving)) => {
            held != profiled
                || !changed_launches(&profiled.table, serving, next).is_empty()
                || probes_moved(serving)
        }
        _ => true,
    }
}

/// The native kernels `profiled`, a bucket's launch table for `bucket`, launches under `next`
/// whose first use on the device was not planned (`used` holds the ones that were,
/// [`super::FirstUses`]), each once, in launch order: what a planning walk of the bucket plans
/// first, before it is captured. A cubin has no first use a capture cannot record.
pub(super) fn first_uses(
    profiled: &[LaunchRecord],
    next: &Generation,
    used: &super::FirstUses,
) -> Vec<Arc<ops::Image>> {
    let mut first: Vec<Arc<ops::Image>> = Vec::new();
    for record in profiled {
        for kernel in next.images(&record.key) {
            let address = Arc::as_ptr(&kernel) as usize;
            let ran = used
                .get(&address)
                .is_some_and(|used| used.strong_count() > 0);
            if !kernel.is_cubin() && !ran && !first.iter().any(|held| Arc::ptr_eq(held, &kernel)) {
                first.push(kernel);
            }
        }
    }
    first
}

/// Checks that the host-to-device copies `prepared`, which the meta forward before a replay of
/// `bucket` made as it wrote the step's host values, are `copies`, those the bucket's capture
/// recorded: the replay then issues the values where the graph reads them. A forward whose host
/// values do not follow from the bucket alone fails its replay here.
pub(super) fn check_prepared_copies(
    bucket: &Bucket,
    prepared: &Copies,
    copies: &Copies,
) -> Result<()> {
    if prepared != copies {
        return Err(Error::Invariant(format!(
            "the forward of bucket {bucket} makes {} host-to-device copies when it is \
             captured and {} under the meta context, or makes them at other offsets or \
             addresses: its host values do not follow from the bucket alone",
            copies.len(),
            prepared.len()
        )));
    }
    Ok(())
}

/// Maps a [`GraphLifecycle::prepare`] error to the runner's public error surface.
fn map_prepare_err(res: std::result::Result<(), LifecycleError>, number: u64) -> Result<()> {
    match res {
        Ok(()) => Ok(()),
        Err(LifecycleError::UpdateInFlight) => Err(Error::State(
            "a generation update is in flight: commit or roll it back first",
        )),
        Err(LifecycleError::SameGeneration) => Err(Error::Invariant(format!(
            "generation {number} serves and cannot be prepared beside itself"
        ))),
        Err(other) => Err(Error::Invariant(format!(
            "preparing generation {number} failed: {other:?}"
        ))),
    }
}

/// Inserts an installed `graph` for `(bucket, number)` and updates input-value bounds and profile.
fn record_installed_graph(state: &mut State, bucket: Bucket, number: u64, graph: Graph) {
    state
        .profiles
        .note_input_bound(&bucket, input_bound(&graph.copies));
    state
        .profiles
        .ensure_table(&bucket, number, || graph.table.clone());
    state.graphs.insert((bucket, number), graph);
    state.refresh_captured_count();
}

impl State {
    pub(super) fn new(serving: Arc<Generation>, buffer: Option<InputBuffer>) -> Self {
        let number = serving.number();
        let mut generations = BTreeMap::new();
        generations.insert(number, Arc::clone(&serving));
        Self {
            serving,
            lifecycle: GraphLifecycle::new(number),
            ids: BucketIds::default(),
            generations,
            stamp: None,
            profiles: super::Profiles::default(),
            staged_profiles: None,
            graphs: HashMap::new(),
            staged_cold: HashMap::new(),
            uses: HashMap::new(),
            lru_tick: 0,
            last_used: HashMap::new(),
            captured_serving_count: 0,
            max_resident_graphs: None,
            evicted_ready: Vec::new(),
            buffer,
            prepared: None,
            step: None,
            align_step: None,
            counts: ExecutionCounts::default(),
            stream_drains: StreamDrainQueue::new(),
        }
    }

    pub(super) fn uses_of(&self, bucket: &Bucket) -> u64 {
        self.lookup_bucket(bucket)
            .and_then(|bid| self.uses.get(&bid).copied())
            .unwrap_or(0)
    }

    pub(super) fn refresh_captured_count(&mut self) {
        let serving = self.serving.number();
        let distinct: BTreeSet<&Bucket> = self
            .graphs
            .keys()
            .filter(|(_, generation)| *generation <= serving)
            .map(|(bucket, _)| bucket)
            .collect();
        self.captured_serving_count = distinct.len();
    }

    /// Number of entries currently in `lifecycle.stream_queue` not yet covered by a queued
    /// non-blocking GPU drain point.
    pub(super) fn untracked_stream_entries(&self) -> usize {
        self.stream_drains
            .untracked(self.lifecycle.stream_queue().len())
    }

    /// Enqueues `point` to drain all currently untracked `lifecycle.stream_queue` entries once the
    /// GPU passes `point`.
    pub(super) fn record_stream_drain_point(&mut self, point: platform::Point) {
        let len = self.lifecycle.stream_queue().len();
        self.stream_drains.record(len, point);
    }

    /// Pops one item from `lifecycle.stream_queue` and, if it is a drop-observation point,
    /// immediately returns that dropped graph's leases so `lifecycle.graphs` stays strictly bounded.
    pub(super) fn pass_one_stream_item(&mut self) -> bool {
        match lc_pass_stream(&mut self.lifecycle) {
            Ok(item) => {
                if matches!(item.kind, StreamItemKind::Point) {
                    let _ = lc_ack(
                        &mut self.lifecycle,
                        LifecycleInput::ReturnLeases { graph: item.graph },
                    );
                }
                true
            }
            Err(_) => false,
        }
    }

    /// Non-blockingly advances `lifecycle.stream_queue` for every front drain point the GPU has
    /// passed, returning dropped graphs' leases so both `stream_queue` and `lifecycle.graphs`
    /// stay strictly bounded in steady state without requiring `commit()` or `cuStreamSynchronize`.
    pub(super) fn drain_completed_stream_points(&mut self) {
        let lifecycle = &mut self.lifecycle;
        self.stream_drains.drain(
            |point| match point.poll() {
                Ok(Ok(_observed)) => StreamPoll::Ready,
                Ok(Err(still_pending)) => StreamPoll::Pending(still_pending),
                Err(_) => StreamPoll::Faulted,
            },
            || match lc_pass_stream(lifecycle) {
                Ok(item) => {
                    if matches!(item.kind, StreamItemKind::Point) {
                        let _ = lc_ack(
                            lifecycle,
                            LifecycleInput::ReturnLeases { graph: item.graph },
                        );
                    }
                    true
                }
                Err(_) => false,
            },
        );
    }

    /// Interns `bucket` to a dense [`BucketId`] for [`Self::lifecycle`].
    pub(super) fn intern_bucket(&mut self, bucket: &Bucket) -> BucketId {
        self.ids.intern(bucket)
    }

    /// Looks up an already-interned [`BucketId`].
    pub(super) fn lookup_bucket(&self, bucket: &Bucket) -> Option<BucketId> {
        self.ids.lookup(bucket)
    }

    /// Counts every pending forward by operator and descriptor key, through the launch table of
    /// the graph it replayed or the profile run of the bucket it ran eagerly. A forward whose
    /// table is gone counts nothing; every graph is settled before it is released.
    pub(super) fn settle(&mut self) {
        self.counts.settle(&self.graphs, &self.profiles);
    }

    /// The graph the serving generation serves `bucket` from, with the generation it was
    /// captured for.
    pub(super) fn served(&self, bucket: &Bucket) -> Option<(u64, &Graph)> {
        let bid = self.lookup_bucket(bucket)?;
        let gen_id = self.lifecycle.served_gen(bid, self.lifecycle.serving())?;
        self.graphs
            .get(&(bucket.clone(), gen_id))
            .map(|graph| (gen_id, graph))
    }

    /// The graph a step of `bucket` stamped with kernel generation `stamp` replays, with its
    /// generation: delegates selection to the verified [`GraphLifecycle::chosen`] machine.
    pub(super) fn chosen(&self, bucket: &Bucket, stamp: Option<u64>) -> Option<(u64, &Graph)> {
        let bid = self.lookup_bucket(bucket)?;
        let gen_id = self.lifecycle.chosen(bid, stamp)?;
        self.graphs
            .get(&(bucket.clone(), gen_id))
            .map(|graph| (gen_id, graph))
    }

    /// The generation a step of `bucket` stamped with kernel generation `stamp` computes at:
    /// delegates directly to [`GraphLifecycle::computes_at`].
    pub(super) fn computes_at(&self, bucket: &Bucket, stamp: Option<u64>) -> u64 {
        let bid = self.lookup_bucket(bucket).unwrap_or(BucketId::MAX);
        self.lifecycle.computes_at(bid, stamp)
    }
}

/// A runner's region split as its forwards address it ([`split_region`]).
pub(super) struct Split {
    /// The block of the device state the runner's native calls keep from one launch to the next
    /// (`ops::compute::state`): `None` for a runner whose calls keep none.
    pub(super) state: Option<Lease>,
    /// The block of the runner's input tensors.
    pub(super) inputs: Lease,
    /// The allocator's region, emptied at the start of every forward.
    pub(super) allocator: Lease,
}

/// Splits `region`, a runner's region, from its first aligned address into the block of its
/// calls' device state (`state` bytes), the block of its input tensors (`inputs` bytes), which
/// follows it, and the allocator's region, which follows that ([`region_ranges`]).
///
/// # Errors
///
/// When the region cannot hold the state and the input tensors.
pub(super) fn split_region(region: &Lease, state: u64, inputs: u64) -> Result<Split> {
    let [kept, block, rest] = region_ranges(region.address(), region.bytes(), state, inputs)?;
    let narrow = |range: std::ops::Range<u64>| region.narrow(range.start, range.end - range.start);

    Ok(Split {
        state: (state > 0).then(|| narrow(kept)).transpose()?,
        inputs: narrow(block)?,
        allocator: narrow(rest)?,
    })
}

/// The address ranges of a runner's region of `bytes` bytes from `start`, as [`split_region`]
/// splits it: from the region's first aligned address, the `state` bytes of its calls' device
/// state, then its input tensors' block of `inputs` bytes rounded to alignment, from the next
/// aligned address, then the allocator's region, the rest. The state lies first, so every shape
/// of the runner that computes in the same region finds it at the same address
/// ([`Graphs::over`]), whatever its input tensors take.
///
/// # Errors
///
/// When the region cannot hold the state and the input tensors.
pub(super) fn region_ranges(
    start: u64,
    bytes: u64,
    state: u64,
    inputs: u64,
) -> Result<[std::ops::Range<u64>; 3]> {
    let base = start.next_multiple_of(ALIGNMENT);
    let block_at = base + state.next_multiple_of(ALIGNMENT);
    let rest_at = block_at + inputs.next_multiple_of(ALIGNMENT);
    let end = start + bytes;
    if rest_at > end {
        return Err(Error::Invalid(format!(
            "a region of {bytes} bytes cannot hold {state} bytes of call state and {inputs} bytes \
             of input tensors"
        )));
    }

    Ok([base..base + state, block_at..rest_at, rest_at..end])
}

/// Zeroes `state`, the block of call state at the start of a region nothing computes in yet
/// ([`split_region`]), on `stream`, ahead of every forward later issued there: the calls that
/// keep state find it zero at their first launch and leave it zero at every launch after
/// (`ops::plan`). Nothing for a region that holds no call state.
///
/// # Errors
///
/// The driver's refusal of the fill.
pub(super) fn zero_state(state: Option<&Lease>, stream: &Stream) -> Result<()> {
    if let Some(state) = state {
        // The fill's lease returns behind a point on the stream once its event drops; the
        // region's own lease outlives it in any case.
        drop(platform::fill_u8(state, 0, stream)?);
    }
    Ok(())
}

/// The addresses `lease` spans, as the values a meta context allocates from
/// (`ops::Context::meta`).
pub(super) fn addresses(lease: &Lease) -> std::ops::Range<u64> {
    lease.address()..lease.address() + lease.bytes()
}

/// Runs `run`, a step's launches on `stream`, between the step's range markers when the worker
/// stated a step and the process holds range markers (`Markers::bracket`), and alone otherwise.
/// The device backend of the GPU `stream` issues on: what captures and replays its graphs.
pub(super) fn backend(stream: &Stream) -> Result<Arc<dyn tensor::backend::BackendDevice>> {
    let ordinal = usize::try_from(stream.device().0)
        .map_err(|_| Error::Invariant(format!("a stream of device {}", stream.device().0)))?;
    match ops::cuda(ordinal) {
        Device::Backend(backend) => Ok(backend),
        Device::Cpu => Err(Error::Invariant(
            "the CUDA device is not a backend device".into(),
        )),
    }
}

pub(super) fn bracket<T>(
    stream: &Stream,
    markers: Option<&crate::profiling::markers::Markers>,
    step: Option<u64>,
    run: impl FnOnce() -> T,
) -> Result<T> {
    match (step, markers) {
        (Some(step), Some(markers)) => markers.bracket(stream, step, run),
        _ => Ok(run()),
    }
}

/// The bytes a slot's values area needs to hold `copies`, a forward's input copies, at any
/// offsets: each copy's bytes and the most its start's alignment can add to them.
///
/// A copy starts at the first aligned offset after the one before it ends (`ops::input`), so the
/// copies of another forward of no more copies and no more bytes in all end within this, however
/// their sizes fall against the alignment.
pub(crate) fn input_bound(copies: &[ops::InputCopy]) -> u64 {
    copies
        .iter()
        .map(|copy| copy.bytes() + (ALIGNMENT - 1))
        .sum()
}

/// The launch table of the forward `recorded` states, the fingerprint of each entry, and, of the
/// launches compared one at a time, the most one carves from a shadow region (its outputs and
/// the operands it writes in place) and the most page-locked bytes one's comparison holds at once
/// ([`LaunchRecord::comparison_bytes`]). A graph break carves nothing.
pub(super) fn shadowed(recorded: Vec<LaunchRecord>) -> (Vec<LaunchRecord>, Vec<u64>, (u64, u64)) {
    let mut most = 0;
    let mut readback = 0;
    let mut table = Vec::with_capacity(recorded.len());
    let mut prints = Vec::with_capacity(recorded.len());

    for record in recorded {
        most = most.max(record.shadow_bytes);
        readback = readback.max(record.comparison_bytes);
        prints.push(record.fingerprint);
        table.push(LaunchRecord::new(record.operator, record.key, record.path));
    }
    (table, prints, (most, readback))
}
