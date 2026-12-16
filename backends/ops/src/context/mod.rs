//! Execution context, input buffer, launch recording, and CUDA graph capture.

mod capture;
mod launch;

pub use crate::base::{BRANCH_STREAMS, Group};
pub use crate::sources::{Generation, ScopeGuard, SourceScope, current_scope};
pub(crate) use capture::{CudaRecording, MetaRecording};
pub use capture::{capture, clone_templates, instantiate, retarget};
pub use launch::{LaunchKey, LaunchRecord};
pub(crate) use launch::{LaunchRecorder, fold_installed, note_written};

use std::cell::RefCell;
use std::collections::BTreeMap;
use std::marker::PhantomData;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use platform::nccl::{Reservation, SymmetricHeap};
use platform::{CaptureStatus, Event, Lease, Recording as EventRecording, Stream};
use tensor::Tensor;

use crate::base::{
    ALIGNMENT, Allocation, Allocator, Branch, ExchangeTransport, ExpertLoad, Meeting, Profiler,
};
use crate::comparison::Comparison;
use crate::microbatch::Order;
use crate::offload::Streaming;
use crate::plan::Planner;
use crate::tls_stack::{self, ThreadStack};
use crate::{Error, Result};

thread_local! {
    /// Stack of contexts installed on this thread (innermost last), keyed by unique guard token.
    pub(super) static INSTALLED: RefCell<ThreadStack<Arc<Context>>> = const { RefCell::new(ThreadStack::new()) };
}

/// Host-to-device input staging state owned independently of [`State`] so copies and
/// synchronizations never hold the context state lock.
#[derive(Default)]
struct InputStaging {
    /// The host memory lent as the input buffer: its address and size in bytes, and the lease of
    /// those bytes when they are page-locked memory copies may read.
    memory: Option<(u64, u64, Option<Lease>)>,
    /// The leases of the copies this forward issued eagerly from the input buffer, returned
    /// behind a point at the next reset ([`Context::reset`]).
    issued: Option<Event<EventRecording>>,
    /// The first byte of the input buffer no host-to-device copy of this forward has taken.
    cursor: u64,
    /// The furthest `cursor` any forward reached.
    peak: u64,
    /// The input copies of this forward: the host-to-device copies made while the stream was
    /// being captured, or under a meta context.
    copies: Vec<InputCopy>,
}

/// A probe placed before a call's launches: the profiler that placed it, the stream it is on and
/// the site its stamp behind the launches takes (`Profiler::launch`, `launched`).
pub(crate) type Site = (Arc<dyn Profiler>, platform::Stream, u32);

/// One axis of a forward's partition: the group its collectives go through and this rank's place
/// in it, `None` on an axis the forward is not partitioned along.
pub(crate) type Axis = (
    Option<Arc<Group>>,
    Option<(u64, u64)>,
    Option<SymmetricHeap>,
);

/// Distributed collective and expert-exchange state owned independently of [`State`].
#[derive(Default)]
pub(crate) struct Distributed {
    /// The communicator collectives are issued through: the group of the axis the forward
    /// addresses ([`crate::collective::along`]), the first axis outside any.
    pub(crate) group: Option<Arc<Group>>,
    /// This rank's index in that group and the group's member count, when the forward is
    /// partitioned along it.
    pub(crate) split: Option<(u64, u64)>,
    /// The heap of symmetric buffers of the current axis's communicator ([`Member::symmetric`]).
    pub(crate) symmetric: Option<SymmetricHeap>,
    /// Symmetric buffer reservations collected under a meta context, preserved across
    /// [`Context::reset`] and drained by [`Context::take_deferred_symmetric`].
    pub(crate) deferred_symmetric: BTreeMap<(String, Reservation, usize), SymmetricHeap>,
    /// Every axis of a forward partitioned along several ([`Context::set_axes`]), in the order
    /// the forward addresses them by.
    pub(crate) axes: Vec<Axis>,
    /// The transport the expert exchange of this context's forwards runs over: the package's
    /// handle for this device and expert group, borrowed from execution, which keeps it alive
    /// for as long as it is set.
    pub(crate) exchange: Option<ExchangeTransport>,
    /// Where an eager forward meets the expert group's other ranks in this process before each
    /// exchange launch ([`Context::set_exchange`]).
    pub(crate) meet: Option<Arc<Meeting>>,
    /// The counters the forwards' routed layers add their routes into ([`ExpertLoad`]),
    /// borrowed from execution, which keeps their memory for as long as they are set.
    pub(crate) load: Option<ExpertLoad>,
}

/// Profiler range and probe state owned independently of [`State`].
#[derive(Default)]
pub(crate) struct Profiling {
    /// What launches the range markers of the modules a forward enters.
    pub(crate) profiler: Option<Arc<dyn Profiler>>,
    /// The probes placed around the calls of a module's kernels in progress, innermost last
    /// ([`crate::begin_call`]): the profiler, the stream and the site each one's exit stamp
    /// takes, `None` for a call that carries no probe.
    pub(crate) sites: Vec<Option<Site>>,
}

/// Core execution state of a context: active kernel generation, diagnostic comparison handle, and
/// persistent native call state.
pub(crate) struct State {
    /// The generation whose loaded modules a launching context's calls reach. A meta context
    /// holds an empty one until a profile run sets the generation it profiles.
    pub(crate) kernels: Option<Arc<Generation>>,
    /// The comparison of an update's two sides a diagnostic forward computes under
    /// ([`crate::comparison`]).
    pub(crate) comparison: Option<Arc<Mutex<Comparison>>>,
    /// The device state the native calls of the forwards keep from one launch to the next
    /// ([`crate::compute::state`], `crate::plan`): a zeroed block the runner computing under the
    /// context holds for as long as it lives, set by its owner ([`Context::set_call_state`]).
    /// The forwards' launches are ordered on the context's stream, so their calls take it in
    /// turn. `None` for a context whose runner holds none, and for every meta context.
    pub(crate) call_state: Option<Lease>,
}

impl State {
    /// The state of a new context serving from `kernels`.
    fn new(kernels: Option<Arc<Generation>>) -> Self {
        Self {
            kernels,
            comparison: None,
            call_state: None,
        }
    }
}

/// The execution resources of one runner's forwards.
#[derive(Clone)]
pub struct Context {
    /// The GPU ordinal and the stream of a context that launches; a meta context has neither.
    device: Option<(usize, Stream)>,
    /// Where a forward's tensors take their memory. Shared, because a storage keeps its
    /// allocator to return its block when the tensor drops, on whatever thread that is.
    allocator: Arc<Allocator>,
    /// Core execution state (`kernels`, `comparison`, `call_state`).
    state: Arc<Mutex<State>>,
    /// Distributed collective and expert-exchange state (isolated from `state` and `recorder`).
    distributed: Arc<Mutex<Distributed>>,
    /// Launch-table recording and operand-fingerprinting state (isolated from `state`).
    recorder: Arc<Mutex<LaunchRecorder>>,
    /// Profiler and active probe stack (isolated from `state`).
    profiling: Arc<Mutex<Profiling>>,
    /// Host-to-device input buffer staging (isolated from `state` so copy/sync calls never hold
    /// `state`).
    input: Arc<Mutex<InputStaging>>,
    /// Active microbatch cut-step ordering (isolated from `state` so capture fence/resume calls
    /// never hold `state`).
    order: Arc<Mutex<Option<Order>>>,
    /// Offloaded layer streaming states (isolated from `state` so copy-stream event/copy calls
    /// never hold `state`).
    offload: Arc<Mutex<Vec<Streaming>>>,
    /// The device side of a planning context ([`Context::planning`]): a meta context that hands
    /// each native call to its module's plan entry. `None` for every other context.
    planner: Option<Arc<Planner>>,
    /// Whether a launch table is being recorded ([`Context::record_launches`]): read outside the
    /// recorder's lock by what folds into a call's fingerprint ([`fold_installed`]), which runs
    /// for every kernel operand.
    pub(super) recording: Arc<AtomicBool>,
    /// The branch its started launches run on, made at the first one ([`Context::branch`]):
    /// shared with a context over another region ([`Context::over`]), whose forwards issue on
    /// the same stream in turn with this one's, and no other.
    branch: Arc<Mutex<Option<Arc<Branch>>>>,
}

/// This rank's place on one axis of a forward's partition, as [`Context::set_axes`] takes it:
/// the group the axis's collectives go through (none under a context that issues none), the
/// rank's index and the axis's ranks, and the heap of symmetric buffers the group's communicator
/// has, which the kernels that meet the ranks through memory reserve their buffers in
/// ([`crate::collective::symmetric`]). The heap is the communicator's capability, decided when it
/// was created: a meta context and a planning one keep it beside the rank's place, so every context
/// of a forward answers alike.
#[derive(Clone)]
pub struct Member {
    pub group: Option<Arc<Group>>,
    pub rank: u64,
    pub ranks: u64,
    pub symmetric: Option<SymmetricHeap>,
}

impl Member {
    /// Member `rank` of `ranks` of `group`, with the heap of symmetric buffers its communicator
    /// has.
    pub fn new(group: Option<Arc<Group>>, rank: u64, ranks: u64) -> Self {
        let symmetric = group.as_ref().and_then(|group| group.symmetric());
        Self {
            group,
            rank,
            ranks,
            symmetric,
        }
    }

    /// The same place without its group: what a context that issues no collective takes.
    pub fn split(&self) -> Self {
        Self {
            group: None,
            ..self.clone()
        }
    }
}

/// Keeps a context installed on the thread that entered it; dropping it joins offloaded copies
/// on this guard's own context and removes only its own stack entry (safe even under out-of-order
/// drops or TLS teardown).
#[must_use = "the context is installed only until the guard drops"]
pub struct ContextGuard<'a> {
    /// The exact context instance this guard installed.
    installed: Arc<Context>,
    /// Monotonic token identifying this guard's entry in [`INSTALLED`].
    token: u64,
    /// The guard borrows its context, and stays on the thread whose installed context it
    /// restores (a raw pointer is neither `Send` nor `Sync`).
    _installed: PhantomData<(&'a Context, *const ())>,
}

impl Context {
    /// A context that launches: `stream` and `kernels` on GPU `ordinal`, allocating in the device
    /// memory `region` lends. Every tensor the context allocates holds the lease, and so does
    /// every graph captured under it.
    pub fn new(ordinal: usize, stream: Stream, kernels: Arc<Generation>, region: Lease) -> Self {
        Self {
            device: Some((ordinal, stream)),
            allocator: Arc::new(Allocator::leased(region)),
            state: Arc::new(Mutex::new(State::new(Some(kernels)))),
            distributed: Arc::default(),
            recorder: Arc::default(),
            profiling: Arc::default(),
            input: Arc::default(),
            order: Arc::default(),
            offload: Arc::default(),
            planner: None,
            recording: Arc::default(),
            branch: Arc::default(),
        }
    }

    /// A launching context beside this one, for a capture on another thread: the same GPU,
    /// kernels, axes, expert exchange, expert load and call state, each group's collectives issued
    /// through a group beside it ([`Group::beside`]), on `stream`, and an allocator of its own
    /// over this context's region, which hands out the addresses this one's does for the same
    /// forward. It holds no profiler, meeting or input buffer: whoever captures under it sets
    /// those it needs.
    ///
    /// Nothing is shared with this context but the kernels, the communicators and the region's
    /// addresses, so the two may run forwards on two threads at once. A forward captured under
    /// it launches nothing, and its graph addresses the region this context's forwards use: it
    /// is replayed on this context's stream, in turn with them.
    ///
    /// # Errors
    ///
    /// [`Error::Unsupported`] for a meta context; [`Error::Platform`] when a group's side stream
    /// cannot be created.
    pub fn beside(&self, stream: Stream) -> Result<Self> {
        let ordinal = match &self.device {
            Some((ordinal, _)) => *ordinal,
            None => {
                return Err(Error::Unsupported {
                    operation: "a context beside another",
                    reason: "only a launching context has one".to_owned(),
                });
            }
        };

        // Snapshot handles briefly under independent locks, then release BEFORE calling
        // `group.beside()` (which locks `group.communicator()` and creates a CUDA stream) so we
        // never hold context locks across communicator locks or driver calls.
        let (kernels, call_state) = {
            let held = self.state();
            (held.kernels.clone(), held.call_state.clone())
        };
        let (axes, exchange, load) = {
            let held = self.distributed();
            (held.axes.clone(), held.exchange, held.load.clone())
        };

        let mut beside = Vec::with_capacity(axes.len());
        for (group, split, symmetric) in axes {
            let group = match group {
                Some(group) => Some(Arc::new(group.beside()?)),
                None => None,
            };
            beside.push((group, split, symmetric));
        }

        let mut state = State::new(kernels);
        // A forward captured beside this context replays on this one's stream, so it names the
        // call state this context's forwards take.
        state.call_state = call_state;

        let (group, split, symmetric) = beside.first().cloned().unwrap_or((None, None, None));
        let distributed = Distributed {
            group,
            split,
            symmetric,
            deferred_symmetric: BTreeMap::new(),
            axes: beside,
            exchange,
            meet: None,
            load,
        };

        Ok(Self {
            device: Some((ordinal, stream)),
            allocator: Arc::new(self.allocator.alike()),
            state: Arc::new(Mutex::new(state)),
            distributed: Arc::new(Mutex::new(distributed)),
            recorder: Arc::default(),
            profiling: Arc::default(),
            input: Arc::default(),
            order: Arc::default(),
            offload: Arc::default(),
            planner: None,
            recording: Arc::default(),
            branch: Arc::default(),
        })
    }

    /// A launching context over another region in this one's place: the same GPU, stream,
    /// kernels, groups, axes, expert exchange and expert load, and an allocator of its own over
    /// `region`. It is what a runner's forwards compute under once their input tensors and their
    /// allocations are laid out otherwise (a kernel generation that captures its graphs for other
    /// buckets, candidates or drafts): its forwards and this one's issue on one stream through
    /// the same communicators, so the runner runs them in turn, never at once. It holds no
    /// profiler, input buffer or call state: the owner of `region` sets the call state its
    /// forwards take ([`Context::set_call_state`]), and setting one on either context leaves the
    /// other's as it is.
    ///
    /// The context's tensors, and the graphs captured under it, hold `region`'s lease.
    ///
    /// # Errors
    ///
    /// [`Error::Unsupported`] for a meta context.
    pub fn over(&self, region: Lease) -> Result<Self> {
        let device = match &self.device {
            Some(device) => device.clone(),
            None => {
                return Err(Error::Unsupported {
                    operation: "a context over another region",
                    reason: "only a launching context has one".to_owned(),
                });
            }
        };

        let state = State::new(self.state().kernels.clone());
        let distributed = {
            let held = self.distributed();
            Distributed {
                group: held.group.clone(),
                split: held.split,
                symmetric: held.symmetric.clone(),
                deferred_symmetric: BTreeMap::new(),
                axes: held.axes.clone(),
                exchange: held.exchange,
                meet: held.meet.clone(),
                load: held.load.clone(),
            }
        };

        Ok(Self {
            device: Some(device),
            allocator: Arc::new(Allocator::leased(region)),
            state: Arc::new(Mutex::new(state)),
            distributed: Arc::new(Mutex::new(distributed)),
            recorder: Arc::default(),
            profiling: Arc::default(),
            input: Arc::default(),
            order: Arc::default(),
            offload: Arc::default(),
            planner: None,
            recording: Arc::default(),
            branch: Arc::clone(&self.branch),
        })
    }

    /// A planning context of this launching context ([`crate::plan`]): a meta context of the
    /// same kernels and splits, whose allocations take addresses from `base` on, which no memory
    /// backs and no bound limits, and which hands each native call of a forward run under it to
    /// its module's plan entry. The entries' runs are ordered on `stream` and write in the
    /// memory `scratch` lends, whose bytes nothing else reads. Like any meta context it launches
    /// no kernel, issues no copy and meets no other rank: a forward under it walks the calls a
    /// capture of it would record and puts nothing on the device but the runs a module needs
    /// once, and what it reached of its addresses ([`Context::reached`]) is what a launch of the
    /// forward allocates, the workspaces its plan entries state included.
    ///
    /// # Errors
    ///
    /// [`Error::Unsupported`] for a meta context.
    pub fn planning(
        &self,
        stream: Stream,
        base: u64,
        scratch: Arc<dyn crate::plan::Scratch>,
    ) -> Result<Self> {
        if self.device.is_none() {
            return Err(Error::Unsupported {
                operation: "a planning context",
                reason: "a meta context holds no device to plan for".to_owned(),
            });
        }

        let state = State::new(self.state().kernels.clone());
        let distributed = {
            let held = self.distributed();
            let axes: Vec<Axis> = held
                .axes
                .iter()
                .map(|(_, split, symmetric)| (None, *split, symmetric.clone()))
                .collect();
            let split = axes.first().and_then(|(_, split, _)| *split);
            let symmetric = axes.first().and_then(|(_, _, symmetric)| symmetric.clone());
            Distributed {
                split,
                symmetric,
                axes,
                ..Distributed::default()
            }
        };

        // The walk's addresses are values no entry reads (`crate::plan`), so they run on past any
        // memory: a quarter of the address space bounds no forward.
        let allocator = Arc::new(Allocator::new(
            base.next_multiple_of(ALIGNMENT),
            u64::MAX / 4,
        ));
        Ok(Self {
            device: None,
            allocator,
            state: Arc::new(Mutex::new(state)),
            distributed: Arc::new(Mutex::new(distributed)),
            recorder: Arc::default(),
            profiling: Arc::default(),
            input: Arc::default(),
            order: Arc::default(),
            offload: Arc::default(),
            planner: Some(Planner::new(stream, scratch)),
            recording: Arc::default(),
            branch: Arc::default(),
        })
    }

    /// A meta context that holds `stream` solely to answer native workspace queries
    /// ([`crate::compute::workspace`]) without executing GPU kernels or allocating scratch memory.
    ///
    /// Allocations start at [`ALIGNMENT`] (non-null and aligned so native plan checks accept them
    /// without dereferencing them) and [`Context::reached`] records the exact peak bytes a live
    /// forward allocates, plan-sized temporary workspaces included.
    pub fn sizing(stream: Stream) -> Self {
        Self {
            device: None,
            allocator: Arc::new(Allocator::new(ALIGNMENT, u64::MAX / 4)),
            state: Arc::new(Mutex::new(State::new(Some(Arc::new(Generation::new(0)))))),
            distributed: Arc::default(),
            recorder: Arc::default(),
            profiling: Arc::default(),
            input: Arc::default(),
            order: Arc::default(),
            offload: Arc::default(),
            planner: Some(Planner::sizing(stream)),
            recording: Arc::default(),
            branch: Arc::default(),
        }
    }

    /// A meta context: it launches nothing.
    ///
    /// With a region, the addresses `region` spans, its allocations receive the addresses a
    /// launching context over the memory at those addresses gives; without one it only counts.
    /// The addresses are values: no memory backs them, and no launch reads them.
    pub fn meta(region: Option<std::ops::Range<u64>>) -> Self {
        // A meta context holds an empty generation until one is set ([`Context::set_kernels`]): a
        // profile run of a generation sets that generation's.
        Self {
            device: None,
            allocator: Arc::new(region.map_or_else(Allocator::counting, addresses)),
            state: Arc::new(Mutex::new(State::new(Some(Arc::new(Generation::new(0)))))),
            distributed: Arc::default(),
            recorder: Arc::default(),
            profiling: Arc::default(),
            input: Arc::default(),
            order: Arc::default(),
            offload: Arc::default(),
            planner: None,
            recording: Arc::default(),
            branch: Arc::default(),
        }
    }

    /// Installs the context on this thread until the guard drops; the previous one returns then.
    pub fn enter(&self) -> ContextGuard<'_> {
        // The thread holds its own handle on the context's resources instead of a pointer to the
        // caller's value, so a guard that is never dropped cannot leave the thread with a context
        // that no longer exists.
        let installed = Arc::new(self.clone());
        let token = tls_stack::push(&INSTALLED, Arc::clone(&installed));

        ContextGuard {
            installed,
            token,
            _installed: PhantomData,
        }
    }

    /// Empties the allocator and the input-buffer cursor: the start of a forward.
    ///
    /// A block allocated before the reset is no longer the allocator's when its tensor drops, and
    /// the input copies an earlier forward recorded and nobody took are dropped with it.
    pub fn reset(&self) {
        self.allocator.reset();
        self.recorder().reached.clear();
        {
            let mut input = self.input();
            input.cursor = 0;
            input.copies.clear();
            // The copies the last forward issued return their leases behind one point.
            drop(input.issued.take());
        }

        // A forward starts a stretch of offloaded-layer copies that trusts no slot it did not
        // fill itself ([`crate::offload`]).
        self.end_offload();
    }

    /// Ends the stretch of offloaded-layer copies of this context without holding `state`: the
    /// stream waits for every copy, and the next stretch knows nothing of the slots
    /// ([`crate::offload`]).
    fn end_offload(&self) {
        let Some(stream) = self.stream() else {
            return;
        };
        let mut offload = self.offload();
        if let Err(error) = crate::offload::end_stretch(&mut offload, stream) {
            tracing::error!(%error, "the stream did not wait for its offloaded-layer copies");
            offload.clear();
        }
    }

    /// [`Self::end_offload`] with the failure returned: the end of a captured segment, whose
    /// capture fails when a copy it issued is not joined.
    pub(crate) fn end_offload_stretch(&self) -> Result<()> {
        let Some(stream) = self.stream() else {
            return Ok(());
        };
        let mut offload = self.offload();
        crate::offload::end_stretch(&mut offload, stream)
    }

    /// Drops this context's offloaded-layer streaming: what a failed capture leaves of its copy
    /// streams is not reused.
    pub(crate) fn discard_offload(&self) {
        self.offload().clear();
    }

    /// The furthest byte of the region any forward reached.
    pub fn peak(&self) -> u64 {
        self.allocator.peak()
    }

    /// The furthest byte of the region the forward since the last [`Context::reset`] reached.
    pub fn reached(&self) -> u64 {
        self.allocator.reached()
    }

    /// The furthest byte of the input buffer any forward reached.
    pub fn input_peak(&self) -> u64 {
        self.input().peak
    }

    /// Where host-to-device copies write their bytes: page-locked memory of this replay's slot,
    /// whose lease `lease` is, or host memory no copy reads (`lease` is `None`), whose copies are
    /// only recorded or counted.
    ///
    /// A null `base` withdraws the buffer. The cursor is not moved: [`Context::reset`] starts the
    /// forward that fills the buffer.
    ///
    /// # Errors
    ///
    /// [`Error::Platform`] when `lease` does not lend exactly the `bytes` from `base`.
    ///
    /// # Safety
    ///
    /// `base` addresses `bytes` bytes of host memory that stay valid, and that nothing but this
    /// context's forwards writes, until another buffer is set. While the buffer is set, the caller
    /// resets the context only once the copies issued from the buffer have completed: the
    /// forward after a reset writes where they read. The memory stays mapped for as long as a
    /// copy reads it by the lease, which the copies hold.
    pub unsafe fn set_input_buffer(
        &self,
        base: *mut u8,
        bytes: u64,
        lease: Option<Lease>,
    ) -> Result<()> {
        if let Some(lease) = &lease
            && (lease.address() != base as u64 || lease.bytes() != bytes)
        {
            return Err(platform::Error::InvalidArgument(format!(
                "the lease of {} bytes at {:#x} is not the input buffer's {bytes} bytes at {:#x}",
                lease.bytes(),
                lease.address(),
                base as u64
            ))
            .into());
        }
        self.input().memory = (!base.is_null()).then_some((base as u64, bytes, lease));
        Ok(())
    }

    /// Starts the recording of a launch table: `(operator, key, module path, bytes)` per launch,
    /// in launch order. A table already being recorded is dropped.
    ///
    /// `bytes` is what the shadow outputs of the call take when an update compares it
    /// ([`crate::comparison::bytes`]): the tensors it writes ([`crate::Args::written`]), each from
    /// a 256-byte boundary, or twice the bound of what it writes of a tensor it writes part of
    /// ([`crate::Extents::bounds`]). A graph break's entry states zero, and a call of a package's
    /// module kernel what its host states ([`crate::end_call`]).
    ///
    /// Execution starts and takes a table outside the forward it records, so a profiler range
    /// lies wholly inside or wholly outside the recording.
    ///
    /// Each entry carries its fingerprint ([`crate::fingerprint`]): what the call's operands and
    /// launches put on the device, so two tables of the same entries and fingerprints are one
    /// capture's.
    pub fn record_launches(&self) {
        let mut recorder = self.recorder();
        recorder.launches = Some(Vec::new());
        recorder.written_layouts.clear();
        recorder.reached.clear();
        recorder.folding.clear();
        self.recording.store(true, Ordering::Release);
    }

    /// Ends the recording and returns the launch table; empty when none was being recorded.
    pub fn take_launches(&self) -> Vec<LaunchRecord> {
        self.recording.store(false, Ordering::Release);
        let mut recorder = self.recorder();
        recorder.reached.clear();
        recorder.folding.clear();
        recorder.launches.take().unwrap_or_default()
    }

    /// Returns and clears the distinct `(dtype, merged_rank)` shapes written during recording on
    /// this meta context.
    pub fn take_written_layouts(&self) -> std::collections::HashSet<(tensor::DType, usize)> {
        std::mem::take(&mut self.recorder().written_layouts)
    }

    /// Merges symmetric buffer reservations recorded on another meta context into this context's
    /// deferred set so a later [`Self::take_deferred_symmetric`] returns them in canonical order.
    pub fn record_deferred_symmetric(
        &self,
        entries: impl IntoIterator<Item = crate::collective::DeferredSymmetric>,
    ) {
        let mut distributed = self.distributed();
        for entry in entries {
            let (heap, name, reservation) = entry.into_parts();
            let team_id = heap.team_id();
            distributed
                .deferred_symmetric
                .entry((name, reservation, team_id))
                .or_insert(heap);
        }
    }

    /// Drains and returns the symmetric buffer reservations the forwards of this meta context
    /// recorded ([`crate::collective::symmetric`]), in canonical `(name, reservation)` order, for
    /// [`crate::collective::commit_symmetric`] to make.
    pub fn take_deferred_symmetric(&self) -> Vec<crate::collective::DeferredSymmetric> {
        std::mem::take(&mut self.distributed().deferred_symmetric)
            .into_iter()
            .map(|((name, reservation, _), heap)| {
                crate::collective::DeferredSymmetric::new(heap, name, reservation)
            })
            .collect()
    }

    /// The input copies of the forward since the last reset, in the order the forward made them:
    /// those a capture recorded, or those a meta forward states a capture of it records.
    pub fn take_input_copies(&self) -> Vec<InputCopy> {
        std::mem::take(&mut self.input().copies)
    }

    /// The generation launches resolve from, from the next launch on: set at a switch.
    pub fn set_kernels(&self, kernels: Arc<Generation>) {
        self.state().kernels = Some(kernels);
    }

    /// The group of a partitioned forward: this rank is member `rank` of `ranks`, and its
    /// collectives are issued through `group`. `ranks == 0` states an unpartitioned forward.
    ///
    /// A meta context issues nothing, so it needs the split alone and takes `None` for the
    /// group.
    ///
    /// # Errors
    ///
    /// [`Error::Collective`] when `rank` is not below `ranks`, when `group` is not member `rank`
    /// of `ranks`, or when a context that launches is given a split without a group.
    pub fn set_group(&self, group: Option<Arc<Group>>, rank: u64, ranks: u64) -> Result<()> {
        self.set_axes(vec![Member::new(group, rank, ranks)])
    }

    /// The axes of a forward partitioned along several: per axis, in the order the forward
    /// addresses them by ([`crate::collective::along`]), its group and this rank's place in it,
    /// as [`Context::set_group`] takes one. The forward's collectives go along the first axis
    /// unless it addresses another.
    ///
    /// # Errors
    ///
    /// As [`Context::set_group`], for any axis.
    pub fn set_axes(&self, axes: Vec<Member>) -> Result<()> {
        let mut checked = Vec::with_capacity(axes.len());
        for member in axes {
            checked.push(self.axis(member)?);
        }

        let mut distributed = self.distributed();
        let (group, split, symmetric) = checked.first().cloned().unwrap_or((None, None, None));
        distributed.group = group;
        distributed.split = split;
        distributed.symmetric = symmetric;
        distributed.axes = checked;
        Ok(())
    }

    /// One axis's group and this rank's place in it, checked as [`Context::set_group`] states.
    fn axis(
        &self,
        Member {
            group,
            rank,
            ranks,
            symmetric,
        }: Member,
    ) -> Result<Axis> {
        let refused = |problem: String| Error::Collective {
            collective: "set_group",
            problem,
        };

        if ranks == 0 {
            if group.is_some() {
                return Err(refused("a group of no members".to_owned()));
            }
            return Ok((None, None, None));
        }

        if rank >= ranks {
            return Err(refused(format!(
                "rank {rank} is not a member of a group of {ranks}"
            )));
        }

        match &group {
            // The collectives size their buffers by `ranks` and NCCL writes by the communicator's
            // own count, so the two must be one number.
            Some(group) => {
                let (member, size) = group.place();
                if (member, size) != (rank, ranks) {
                    return Err(refused(format!(
                        "the communicator is member {member} of {size}, not {rank} of {ranks}"
                    )));
                }
            }
            None if !self.is_meta() => {
                return Err(refused(
                    "a context that launches issues its collectives through a communicator, \
                     and none was given"
                        .to_owned(),
                ));
            }
            None => {}
        }
        Ok((group, Some((rank, ranks)), symmetric))
    }

    /// This rank's place on each axis of the forward's partition ([`Context::set_axes`]), in
    /// the order the forward addresses them by, as `(rank, ranks)`; `(0, 0)` on an axis the
    /// forward is not partitioned along.
    pub fn splits(&self) -> Vec<(u64, u64)> {
        self.distributed()
            .axes
            .iter()
            .map(|(_, split, _)| split.unwrap_or((0, 0)))
            .collect()
    }

    /// This rank's place on each axis without its group ([`Member::split`]), in the order the
    /// forward addresses them by: what a context beside this one that issues no collective
    /// takes.
    pub fn members(&self) -> Vec<Member> {
        self.distributed()
            .axes
            .iter()
            .map(|(_, split, symmetric)| {
                let (rank, ranks) = split.unwrap_or((0, 0));
                Member {
                    group: None,
                    rank,
                    ranks,
                    symmetric: symmetric.clone(),
                }
            })
            .collect()
    }

    /// The groups the forward's collectives go through, one per axis that has one
    /// ([`Context::set_axes`]), in the order the forward addresses them by.
    pub fn groups(&self) -> Vec<Arc<Group>> {
        self.distributed()
            .axes
            .iter()
            .filter_map(|(group, _, _)| group.clone())
            .collect()
    }

    /// The expert exchange of this context's forwards: `transport` is the package's transport for
    /// this device and expert group, which an exchange launch runs over
    /// ([`crate::collective::expert_exchange`]), and `None` withdraws it.
    ///
    /// `meeting`, when given, is where the expert group's ranks in this process meet before each
    /// exchange launch of a context that launches outside a capture, as a group's ranks meet
    /// before its collectives ([`Group::with_meet`]): an exchange launch waits on its device for
    /// the same launch of every rank, so no rank launches before each has reached the launch.
    /// An expert group with no other rank in this process gives none.
    ///
    /// A meta context launches nothing and needs neither. The transport is borrowed: execution
    /// keeps it valid, as the handle's constructor requires, for as long as it is set here.
    pub fn set_exchange(
        &self,
        transport: Option<ExchangeTransport>,
        meeting: Option<Arc<Meeting>>,
    ) {
        let mut distributed = self.distributed();
        distributed.exchange = transport;
        distributed.meet = meeting;
    }

    /// Every meeting an eager forward of this context waits in: that of each axis's group
    /// ([`Group::with_meet`]) and that of its expert exchange ([`Self::set_exchange`]).
    ///
    /// Execution ends them ([`Meeting::end`]) when this context's rank stops, so the other ranks
    /// do not wait for it.
    pub fn meetings(&self) -> Vec<Arc<Meeting>> {
        let distributed = self.distributed();
        let groups = distributed
            .axes
            .iter()
            .filter_map(|(group, _, _)| group.as_ref()?.meeting().cloned());
        groups.chain(distributed.meet.clone()).collect()
    }

    /// What launches the range markers of the modules a forward enters, or `None`.
    pub fn set_profiler(&self, profiler: Option<Arc<dyn Profiler>>) {
        self.profiling().profiler = profiler;
    }

    /// The expert load this context lends its forwards' routed layers, or `None` to count
    /// nothing. A context beside this one, made afterwards, lends the same counters
    /// ([`Context::beside`]): a forward captured there replays here.
    pub fn set_expert_load(&self, load: Option<ExpertLoad>) {
        self.distributed().load = load;
    }

    /// The expert load this context lends, as [`Context::set_expert_load`] set it.
    pub fn expert_load(&self) -> Option<ExpertLoad> {
        self.distributed().load.clone()
    }

    /// The device state the native calls of this context's forwards keep from one launch to the
    /// next ([`crate::compute::state`]): `state`, a block of the runner computing under the
    /// context, zeroed before any launch reads it and held for as long as the runner lives; or
    /// `None` for a runner that holds none. A context beside this one, made afterwards, lends the
    /// same block ([`Context::beside`]): a forward captured there replays here.
    pub fn set_call_state(&self, state: Option<Lease>) {
        self.state().call_state = state;
    }

    /// The call state this context lends, as [`Context::set_call_state`] set it.
    pub fn call_state(&self) -> Option<Lease> {
        self.state().call_state.clone()
    }

    /// Where the context's forwards take their memory.
    pub(crate) fn allocator(&self) -> &Arc<Allocator> {
        &self.allocator
    }

    /// Whether this is a meta context: one with no stream, which launches and copies nothing.
    pub(crate) fn is_meta(&self) -> bool {
        self.device.is_none()
    }

    /// The stream launches, copies and collectives are issued on; `None` under a meta context.
    pub(crate) fn stream(&self) -> Option<&Stream> {
        self.device.as_ref().map(|(_, stream)| stream)
    }

    /// The planner of a planning context ([`Context::planning`]); `None` for every other.
    pub fn planner(&self) -> Option<&Arc<Planner>> {
        self.planner.as_ref()
    }

    /// The branch the context's started launches run on, made on its first use; `None` under a
    /// meta context, which launches nothing.
    ///
    /// # Errors
    ///
    /// [`Error::Platform`] when the branch's stream cannot be made.
    pub(crate) fn branch(&self) -> Result<Option<Arc<Branch>>> {
        let Some((ordinal, stream)) = &self.device else {
            return Ok(None);
        };
        let mut held = self.branch.lock().unwrap_or_else(PoisonError::into_inner);
        if held.is_none() {
            let device =
                platform::DeviceId(i32::try_from(*ordinal).map_err(|_| Error::Unsupported {
                    operation: "a branch stream",
                    reason: format!("GPU {ordinal} has no driver ordinal"),
                })?);
            let priority = stream.priority()?;
            *held = Some(Arc::new(Branch::with_priority(device, priority)?));
        }
        Ok(held.clone())
    }

    /// The branch made so far, without making one.
    pub(crate) fn made_branch(&self) -> Option<Arc<Branch>> {
        self.branch
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }

    /// Makes `count` streams of `device` at both live-serving and least (background capture)
    /// branch priorities and leaves them idle ([`Stream::reserve`]): the branches of serving and
    /// beside-serving contexts take them without runtime driver stream creation.
    ///
    /// # Errors
    ///
    /// When a stream cannot be created.
    pub fn reserve_branch_streams(device: platform::DeviceId, count: usize) -> Result<()> {
        let serving = Stream::serving_priority(device)?;
        Stream::reserve(device, serving, count)?;
        let (least, _) = Stream::priority_range(device)?;
        if least != serving {
            Stream::reserve(device, least, count)?;
        }
        Ok(())
    }

    /// The GPU a launching context's tensors are on; `None` under a meta context.
    pub(crate) fn ordinal(&self) -> Option<usize> {
        self.device.as_ref().map(|(ordinal, _)| *ordinal)
    }

    /// Allocates a block of `bytes` bytes from this context's allocator.
    pub(crate) fn allocate(&self, bytes: u64) -> Result<Allocation> {
        Allocation::take(Arc::clone(&self.allocator), bytes)
    }

    /// Allocates a block of `bytes` bytes at addresses unused since the last reset.
    pub(crate) fn allocate_unused(&self, bytes: u64) -> Result<Allocation> {
        Allocation::take_unused(Arc::clone(&self.allocator), bytes)
    }

    /// Core execution state (`kernels`, `comparison`, `call_state`), for one short section.
    ///
    /// Never held across a call that leaves this crate or while locking another context mutex.
    pub(crate) fn state(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Distributed collective and expert-exchange state lock (independent of `state`).
    pub(crate) fn distributed(&self) -> MutexGuard<'_, Distributed> {
        self.distributed
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
    }

    /// Launch-table recording and operand-fingerprinting lock (independent of `state`).
    pub(crate) fn recorder(&self) -> MutexGuard<'_, LaunchRecorder> {
        self.recorder.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Profiler and probe-stack lock (independent of `state`).
    pub(crate) fn profiling(&self) -> MutexGuard<'_, Profiling> {
        self.profiling
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
    }

    /// Host-to-device input staging lock (independent of `state`).
    fn input(&self) -> MutexGuard<'_, InputStaging> {
        self.input.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Microbatch cut-step ordering lock (independent of `state`).
    pub(crate) fn order(&self) -> MutexGuard<'_, Option<Order>> {
        self.order.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Offloaded layer streaming states lock (independent of `state`).
    pub(crate) fn offload(&self) -> MutexGuard<'_, Vec<Streaming>> {
        self.offload.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

impl Drop for ContextGuard<'_> {
    fn drop(&mut self) {
        // The context's work ends here for now: join offloaded-layer copies on THIS guard's own
        // context (not whichever context happens to sit on top of TLS if guards drop out of order)
        // and outside `state()`.
        if let Some(stream) = self.installed.stream() {
            let mut offload = self.installed.offload();
            if let Err(error) = crate::offload::join(&mut offload, stream) {
                tracing::error!(%error, "the stream did not wait for its offloaded-layer copies");
                offload.clear();
            }
        }

        // Remove only this guard's own entry; safe during TLS teardown.
        tls_stack::remove(&INSTALLED, self.token);
    }
}

/// The context installed on this thread, when one is.
pub(crate) fn installed() -> Option<Arc<Context>> {
    tls_stack::with_top(&INSTALLED, Arc::clone)
}

/// The active CUDA stream of the context installed on the calling thread, or `None` outside a
/// CUDA context (such as a meta profile run or CPU test).
pub fn current_stream() -> Option<Stream> {
    installed().and_then(|context| context.stream().cloned())
}

/// The context installed on this thread, which `operation` needs.
///
/// # Errors
///
/// [`Error::NoContext`], naming `operation`, when none is installed.
pub(crate) fn current(operation: &'static str) -> Result<Arc<Context>> {
    installed().ok_or(Error::NoContext { operation })
}

/// The counters of the routed layer at module path `module` that the context installed on this
/// thread lends; `None` with no context installed, or one that lends no load for the layer.
pub fn layer_load(module: &str) -> Option<Tensor> {
    let context = installed()?;
    let distributed = context.distributed();

    distributed.load.as_ref()?.layer(module).cloned()
}

/// The allocator of a meta forward over the addresses of `region`, which no memory backs.
///
/// The region's first address is aligned up to [`ALIGNMENT`] and the same bytes are taken off its
/// size, as [`Allocator::leased`] aligns a device region, so a meta forward over a runner's region
/// gives its tensors the addresses a launching forward over it does.
fn addresses(region: std::ops::Range<u64>) -> Allocator {
    let address = region.start;
    let base = address.next_multiple_of(ALIGNMENT);
    let capacity = region
        .end
        .saturating_sub(address)
        .saturating_sub(base - address);

    Allocator::new(base, capacity)
}

// ---------------------------------------------------------------------------
// Input buffer
// ---------------------------------------------------------------------------

/// One host-to-device copy a forward made through the input buffer: `bytes` from byte `offset` of
/// a slot's values area to the device memory at `address`.
///
/// A copy made while the stream was being captured holds the lease of its destination, which the
/// graph it belongs to keeps for as long as it replays: the copy a replay issues reaches device
/// memory only through it ([`InputCopy::destination`]). A meta forward's copy states the address
/// a capture of it takes, which is compared ([`PartialEq`] compares offset, address and bytes)
/// and never written.
#[derive(Clone, Debug)]
pub struct InputCopy {
    offset: u64,
    address: u64,
    bytes: u64,
    destination: Option<Lease>,
}

impl PartialEq for InputCopy {
    fn eq(&self, other: &Self) -> bool {
        (self.offset, self.address, self.bytes) == (other.offset, other.address, other.bytes)
    }
}

impl Eq for InputCopy {}

impl InputCopy {
    /// The copy's source: its byte offset in a slot's values area.
    pub fn offset(&self) -> u64 {
        self.offset
    }

    /// The bytes copied.
    pub fn bytes(&self) -> u64 {
        self.bytes
    }

    /// The destination's address, as a value to compare and report.
    pub fn address(&self) -> u64 {
        self.address
    }

    /// The lease of exactly the destination's bytes; `None` for a meta forward's copy, which no
    /// replay issues.
    pub fn destination(&self) -> Option<&Lease> {
        self.destination.as_ref()
    }
}

/// Copies `bytes` to the device storage `to` by the context installed on this thread.
///
/// The caller allocated the destination; this reserves the bytes' place in the input buffer,
/// writes them there, and issues or records the copy as the module documentation states. An
/// empty slice reserves nothing.
///
/// An eager copy of a launching context that does not fit what is left of the input buffer is
/// made in pieces ([`copy_in_pieces`]): the buffer's size bounds what one piece carries, not
/// what a forward copies, so a forward's host values need not fit the buffer the profile sized.
/// A captured copy, which a replay repeats from its place in the buffer, and a meta context's,
/// which only measures, still take one place.
///
/// The destination is `(address, lease)`: `lease` under a launching context (the eager copy holds
/// it until the device passed the copy, a captured one gives it to the recording), `address`
/// alone under a meta context, which writes nothing.
///
/// # Errors
///
/// [`Error::NoContext`]; [`Error::NoInputBuffer`] under a context that launches and has no
/// input buffer, or one no copy may read; [`Error::InputBufferExhausted`] when the lent memory
/// cannot hold the bytes of a captured or measured copy; [`Error::Unleased`] for a destination
/// of no lease under a launching context; [`Error::Platform`] when the stream cannot be
/// queried, waited for or the copy issued.
pub(crate) fn copy_to_device(address: u64, lease: Option<&Lease>, bytes: &[u8]) -> Result<()> {
    let context = current("a host-to-device copy")?;
    if bytes.is_empty() {
        return Ok(());
    }
    let length = bytes.len() as u64;

    // Read before the cursor moves, so a copy that cannot be made leaves the buffer as it was.
    let captured = match context.stream() {
        Some(stream) => Some(stream.capture_status()? != CaptureStatus::None),
        None => None,
    };
    // A launching context reaches the destination only through its lease.
    let destination = match captured {
        Some(_) => Some(
            lease
                .ok_or(Error::Unleased { address })?
                .narrow(address, length)?,
        ),
        None => None,
    };

    copy_to_device_staged(&context, captured, address, destination, bytes)
}

/// Stages and (for eager launches) issues a non-empty host-to-device copy under `context`.
///
/// `captured` distinguishes the three context modes:
/// - `Some(true)`: CUDA graph capture — writes into host staging (pinned or unpinned) and records
///   an [`InputCopy`] without issuing DMA.
/// - `Some(false)`: eager launch — requires a page-locked [`Lease`] on the input buffer and issues
///   [`platform::copy`] DMA (falling back to [`copy_in_pieces`] when the buffer is full).
/// - `None`: meta/measuring context — counts or stages without a device stream.
fn copy_to_device_staged(
    context: &Context,
    captured: Option<bool>,
    address: u64,
    destination: Option<Lease>,
    bytes: &[u8],
) -> Result<()> {
    let length = bytes.len() as u64;

    // Reserve space under the input lock, then release it before any CUDA copy or stream sync.
    let reserved = {
        let mut input = context.input();
        match captured {
            // Graph capture only writes host staging and records `InputCopy` metadata without
            // issuing DMA, so an unpinned host buffer (`InputBuffer::host`, `lease == None`) is
            // valid; only a missing buffer is rejected.
            Some(true) if input.memory.is_none() => return Err(Error::NoInputBuffer),
            // Eager launching copies issue `platform::copy` DMA and require a page-locked `Lease`.
            Some(false) if !matches!(&input.memory, Some((_, _, Some(_)))) => {
                return Err(Error::NoInputBuffer);
            }
            _ => {}
        }
        match reserve(&mut input, length) {
            Ok(offset) => {
                let memory = input.memory.clone();
                if captured != Some(false) {
                    if let Some(destination) = &destination {
                        // The capture keeps the destination for as long as its graph replays.
                        crate::base::hold(destination)?;
                    }
                    input.copies.push(InputCopy {
                        offset,
                        address,
                        bytes: length,
                        destination,
                    });
                    if let Some((base, _, _)) = memory {
                        // SAFETY: `base + offset` lies inside the lent buffer reserved above.
                        unsafe { write_input(base + offset, bytes) };
                    }
                    return Ok(());
                }
                Ok((offset, memory))
            }
            Err(exhausted) => Err((exhausted, input.memory.clone())),
        }
    };

    let (offset, memory) = match reserved {
        Ok(ok) => ok,
        Err((exhausted, memory)) => {
            return match (context.stream(), captured, &destination, memory) {
                (
                    Some(stream),
                    Some(false),
                    Some(destination),
                    Some((base, capacity, Some(memory))),
                ) => copy_in_pieces(
                    context,
                    stream,
                    destination,
                    (base, capacity, memory),
                    bytes,
                ),
                _ => Err(exhausted),
            };
        }
    };

    let (Some(stream), Some(destination)) = (context.stream(), destination) else {
        return Ok(());
    };
    let Some((base, _, Some(memory))) = memory else {
        return Err(Error::NoInputBuffer);
    };

    // SAFETY: `base + offset` is `length` bytes inside the memory lent by `set_input_buffer`,
    // whose caller keeps it valid and writes it through this context alone; `reserve` gave these
    // bytes to no other copy since the reset.
    unsafe { write_input(base + offset, bytes) };
    let source = memory.slice(offset, length)?;
    let issued = platform::copy(&destination, &source, stream)?;
    keep_issued(&mut context.input(), issued)
}

/// Writes `bytes` at the host address `at`.
///
/// # Safety
///
/// `at` is the first of `bytes.len()` bytes of the lent input buffer that no copy in flight reads
/// and nothing else writes.
unsafe fn write_input(at: u64, bytes: &[u8]) {
    // SAFETY: forwarded from the caller; `bytes` holds exactly its own bytes.
    unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), at as *mut u8, bytes.len()) };
}

/// Adds the leases of an eager input copy to those the forward returns at its end.
fn keep_issued(input: &mut InputStaging, issued: Event<EventRecording>) -> Result<()> {
    match &mut input.issued {
        Some(kept) => Ok(kept.join(issued)?),
        None => {
            input.issued = Some(issued);
            Ok(())
        }
    }
}

/// Copies `bytes` to `destination` on `stream` through the context's input buffer, a piece of at
/// most the buffer's size at a time from its start: the stream is waited for before a piece is
/// written, so no copy still reads the bytes it overwrites, and the input cursor is advanced
/// immediately after each piece is submitted (never holding `context.input()` across sync/copy).
fn copy_in_pieces(
    context: &Context,
    stream: &Stream,
    destination: &Lease,
    (base, capacity, memory): (u64, u64, Lease),
    bytes: &[u8],
) -> Result<()> {
    let piece = usize::try_from(capacity)
        .unwrap_or(usize::MAX)
        .min(bytes.len());
    if piece == 0 {
        return Err(Error::InputBufferExhausted {
            needed: bytes.len() as u64,
            at: 0,
            capacity,
        });
    }

    let mut written = 0;
    for chunk in bytes.chunks(piece) {
        // Every earlier copy out of the buffer has completed before its bytes are overwritten.
        stream.synchronize()?;

        // SAFETY: `chunk` is at most `capacity` bytes, written at the start of the lent buffer,
        // which no copy reads any more.
        unsafe { write_input(base, chunk) };
        let chunk_len = chunk.len() as u64;
        let to = destination.slice(written as u64, chunk_len)?;
        let from = memory.slice(0, chunk_len)?;
        let issued = platform::copy(&to, &from, stream)?;
        {
            let mut input = context.input();
            keep_issued(&mut input, issued)?;
            // Advance cursor and peak per piece so a later piece error never leaves stale cursor
            // state pointing behind an in-flight chunk.
            input.cursor = chunk_len;
            input.peak = input.peak.max(chunk_len);
        }
        written += chunk.len();
    }

    Ok(())
}

/// Takes `bytes` bytes of the input buffer at its next aligned offset and returns the offset.
///
/// The offsets share the allocator's alignment, so a copy's source is aligned as its
/// destination block is. Lent memory bounds the cursor; with none the cursor only counts.
fn reserve(input: &mut InputStaging, bytes: u64) -> Result<u64> {
    let at = input.cursor.next_multiple_of(ALIGNMENT);
    let capacity = input
        .memory
        .as_ref()
        .map_or(u64::MAX, |(_, bytes, _)| *bytes);

    let end = at.checked_add(bytes).filter(|end| *end <= capacity).ok_or(
        Error::InputBufferExhausted {
            needed: bytes,
            at,
            capacity,
        },
    )?;

    input.cursor = end;
    input.peak = input.peak.max(end);
    Ok(at)
}

#[cfg(test)]
mod context_tests {
    use super::Context;
    use crate::allocator::ALIGNMENT;
    use crate::collective::{along, finish, split};
    use crate::{Error, Result};

    /// Whether `result` is the refusal of an operation that found no context installed.
    fn uninstalled(result: Result<()>) -> bool {
        matches!(result, Err(Error::NoContext { .. }))
    }

    /// A context's split tells it from another's, so `split()` shows which one an operation
    /// finds installed.
    #[test]
    fn guards_nest_and_return_the_previous_context() {
        let outer = Context::meta(None);
        let inner = Context::meta(None);
        outer.set_group(None, 0, 2).unwrap();
        inner.set_group(None, 1, 4).unwrap();

        assert!(uninstalled(finish(0)));
        {
            let _outer = outer.enter();
            assert_eq!(split(), Some((0, 2)));
            {
                let _inner = inner.enter();
                assert_eq!(split(), Some((1, 4)));
            }
            assert_eq!(split(), Some((0, 2)));
        }
        assert!(uninstalled(finish(0)));
    }

    #[test]
    fn an_installed_context_sees_what_is_set_after_it_was_entered() {
        let context = Context::meta(None);
        let _guard = context.enter();
        assert_eq!(split(), None);

        context.set_group(None, 1, 4).unwrap();
        assert_eq!(split(), Some((1, 4)));
    }

    /// A forward partitioned along several axes reads each axis's place while it addresses it,
    /// and the first axis's outside, an operation that fails included; an axis the context does
    /// not state is refused.
    #[test]
    fn a_forward_addresses_each_axis_and_returns_to_the_one_before() {
        let context = Context::meta(None);
        context
            .set_axes(vec![
                super::Member::new(None, 1, 2),
                super::Member::new(None, 0, 0),
                super::Member::new(None, 3, 4),
            ])
            .unwrap();
        let _guard = context.enter();
        assert_eq!(split(), Some((1, 2)));

        let nested = along(2, || {
            assert_eq!(split(), Some((3, 4)));
            along(1, split).unwrap()
        });
        assert_eq!(nested.unwrap(), None);
        assert_eq!(split(), Some((1, 2)));

        let failed: Result<Result<()>> = along(2, || Err(Error::NoContext { operation: "x" }));
        assert!(failed.unwrap().is_err());
        assert_eq!(split(), Some((1, 2)));

        assert!(along(3, split).is_err());
    }

    #[test]
    fn a_context_moves_to_the_thread_of_its_device() {
        fn shared<T: Send + Sync>() {}
        shared::<Context>();
    }

    #[test]
    fn a_skewed_region_is_aligned_before_anything_is_allocated() {
        let context = Context::meta(Some(0x1_0008..0x1_0008 + 4096));

        let first = context.allocate(8).unwrap();
        assert_eq!(first.address(), 0x1_0100);

        // The bytes below the aligned base are not the allocator's: 4096 - 0xF8 are left, which
        // hold fourteen whole blocks after the first and not one more.
        let rest = context.allocate(14 * ALIGNMENT).unwrap();
        assert!(context.allocate(1).is_err());
        drop((first, rest));
    }

    #[test]
    fn a_group_is_refused_when_the_rank_is_not_a_member() {
        let context = Context::meta(None);
        let refused = context.set_group(None, 2, 2).unwrap_err();
        assert!(matches!(
            refused,
            Error::Collective {
                collective: "set_group",
                ..
            }
        ));

        // No members: the forward is unpartitioned again.
        context.set_group(None, 0, 2).unwrap();
        context.set_group(None, 0, 0).unwrap();
        let _guard = context.enter();
        assert_eq!(split(), None);
    }
}

#[cfg(test)]
mod expert_load_tests {
    use std::collections::BTreeMap;

    use tensor::DType;

    use super::{ExpertLoad, layer_load};
    use crate::Context;

    #[test]
    fn a_layer_reads_the_counters_the_installed_context_lends_it() {
        let counters = crate::meta_tensor(8, DType::I64).unwrap();
        let context = Context::meta(None);
        context.set_expert_load(Some(ExpertLoad::new(BTreeMap::from([(
            "layers.1.mlp.experts".to_owned(),
            counters,
        )]))));

        assert!(layer_load("layers.1.mlp.experts").is_none());
        let _guard = context.enter();
        let lent = layer_load("layers.1.mlp.experts").unwrap();
        assert_eq!((lent.dims(), lent.dtype()), (&[8][..], DType::I64));
        assert!(layer_load("layers.0.mlp.experts").is_none());

        context.set_expert_load(None);
        assert!(layer_load("layers.1.mlp.experts").is_none());
    }
}

#[cfg(test)]
mod input_tests {
    use platform::Lease;

    use super::{copy_to_device, copy_to_device_staged};
    use crate::{Context, Error};

    /// A device address no meta context writes.
    const UNREAD: u64 = 0x8000;

    /// Makes the three host-to-device copies of one forward: 3, 300 and 1 bytes.
    fn forward(context: &Context, value: u8) {
        context.reset();
        let _guard = context.enter();

        copy_to_device(UNREAD, None, &[value; 3]).unwrap();
        copy_to_device(UNREAD, None, &[value + 1; 300]).unwrap();
        copy_to_device(UNREAD, None, &[value + 2; 1]).unwrap();
    }

    #[test]
    fn copies_write_their_bytes_at_aligned_offsets_of_the_lent_memory() {
        // An ordinary heap buffer stands in for page-locked memory: a meta context only writes it.
        let mut memory = vec![0_u8; 1024];
        let context = Context::meta(None);
        // SAFETY: `memory` outlives the context's forwards and nothing else writes it meanwhile.
        unsafe { context.set_input_buffer(memory.as_mut_ptr(), memory.len() as u64, None) }
            .unwrap();

        forward(&context, 10);

        // 3 bytes at 0; 300 bytes at 256, ending at 556; 1 byte at the next multiple of 256.
        assert_eq!(memory[..3], [10; 3]);
        assert_eq!(memory[3], 0);
        assert_eq!(memory[256..556], [11; 300]);
        assert_eq!(memory[556], 0);
        assert_eq!(memory[768], 12);
        assert_eq!(context.input_peak(), 769);

        // A meta context issues nothing and states the input copies a capture would record.
        let copies: Vec<_> = context
            .take_input_copies()
            .iter()
            .map(|copy| {
                (
                    copy.offset(),
                    copy.address(),
                    copy.bytes(),
                    copy.destination().is_none(),
                )
            })
            .collect();
        assert_eq!(
            copies,
            [
                (0, UNREAD, 3, true),
                (256, UNREAD, 300, true),
                (768, UNREAD, 1, true)
            ]
        );
    }

    #[test]
    fn the_same_copies_after_a_reset_take_the_same_offsets() {
        let mut memory = vec![0_u8; 1024];
        let context = Context::meta(None);
        // SAFETY: as above.
        unsafe { context.set_input_buffer(memory.as_mut_ptr(), memory.len() as u64, None) }
            .unwrap();

        forward(&context, 10);
        forward(&context, 20);

        // The second forward's values lie where the first forward's did.
        assert_eq!(memory[..3], [20; 3]);
        assert_eq!(memory[256..556], [21; 300]);
        assert_eq!(memory[768], 22);
        assert_eq!(context.input_peak(), 769);
    }

    #[test]
    fn a_meta_context_without_memory_counts_what_its_copies_need() {
        let context = Context::meta(None);

        forward(&context, 0);

        assert_eq!(context.input_peak(), 769);
    }

    #[test]
    fn a_copy_past_the_lent_memory_is_refused_and_takes_nothing() {
        let mut memory = vec![0_u8; 512];
        let context = Context::meta(None);
        // SAFETY: as above.
        unsafe { context.set_input_buffer(memory.as_mut_ptr(), memory.len() as u64, None) }
            .unwrap();
        let _guard = context.enter();

        copy_to_device(UNREAD, None, &[1; 300]).unwrap();
        let refused = copy_to_device(UNREAD, None, &[2; 300]).unwrap_err();

        assert!(matches!(
            refused,
            Error::InputBufferExhausted {
                needed: 300,
                at: 512,
                capacity: 512
            }
        ));
        assert_eq!(context.input_peak(), 300);
    }

    #[test]
    fn a_copy_with_no_context_installed_names_what_is_missing() {
        let refused = copy_to_device(UNREAD, None, &[1]).unwrap_err();
        assert!(matches!(
            refused,
            Error::NoContext {
                operation: "a host-to-device copy"
            }
        ));
    }

    #[test]
    fn a_captured_copy_accepts_an_unpinned_host_buffer_and_rejects_no_buffer() {
        let context = Context::meta(None);
        let missing =
            copy_to_device_staged(&context, Some(true), UNREAD, Some(Lease::empty()), &[7; 16])
                .unwrap_err();
        assert!(matches!(missing, Error::NoInputBuffer));
        assert_eq!(context.input_peak(), 0);
        assert!(context.take_input_copies().is_empty());

        // Beside graph capture (`Graphs::beside` + `InputBuffer::host`) stages into ordinary host
        // memory (`lease == None`) and records `InputCopy` metadata without issuing DMA.
        let mut memory = vec![0_u8; 1024];
        // SAFETY: `memory` outlives the copies below and nothing else writes it meanwhile.
        unsafe { context.set_input_buffer(memory.as_mut_ptr(), memory.len() as u64, None) }
            .unwrap();

        copy_to_device_staged(&context, Some(true), UNREAD, Some(Lease::empty()), &[7; 16])
            .unwrap();
        copy_to_device_staged(
            &context,
            Some(true),
            UNREAD + 256,
            Some(Lease::empty()),
            &[8; 300],
        )
        .unwrap();

        assert_eq!(memory[..16], [7; 16]);
        assert_eq!(memory[256..556], [8; 300]);
        assert_eq!(context.input_peak(), 556);
        let copies: Vec<_> = context
            .take_input_copies()
            .iter()
            .map(|copy| {
                (
                    copy.offset(),
                    copy.address(),
                    copy.bytes(),
                    copy.destination().is_some(),
                )
            })
            .collect();
        assert_eq!(
            copies,
            [(0, UNREAD, 16, true), (256, UNREAD + 256, 300, true)]
        );
    }

    #[test]
    fn an_eager_copy_requires_a_page_locked_input_buffer_lease_without_moving_cursor() {
        let context = Context::meta(None);
        let missing = copy_to_device_staged(
            &context,
            Some(false),
            UNREAD,
            Some(Lease::empty()),
            &[9; 16],
        )
        .unwrap_err();
        assert!(matches!(missing, Error::NoInputBuffer));
        assert_eq!(context.input_peak(), 0);

        // An unpinned host buffer (`lease == None`) cannot back eager `platform::copy` DMA.
        let mut memory = vec![0_u8; 1024];
        // SAFETY: `memory` outlives the rejected call and nothing else writes it meanwhile.
        unsafe { context.set_input_buffer(memory.as_mut_ptr(), memory.len() as u64, None) }
            .unwrap();

        let refused = copy_to_device_staged(
            &context,
            Some(false),
            UNREAD,
            Some(Lease::empty()),
            &[9; 16],
        )
        .unwrap_err();
        assert!(matches!(refused, Error::NoInputBuffer));
        assert_eq!(memory, vec![0_u8; 1024]);
        assert_eq!(context.input_peak(), 0);
        assert!(context.take_input_copies().is_empty());
    }
}
