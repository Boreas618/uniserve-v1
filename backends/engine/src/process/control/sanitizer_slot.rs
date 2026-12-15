//! Process-owned hardware-ordered `SanitizerSlot` rendezvous between live serving worker threads
//! and colocated in-process sanitizer ranks.
//!
//! An in-process sanitizer shares its GPUs with live serving epochs on full-SM `PrimaryContext`
//! streams, and CUDA stream priority never preempts resident CTAs. Every sanitizer step is
//! therefore ordered on the device against the serving steps of each GPU it shares, whatever the
//! topology: it starts once the serving work issued before it has completed, and serving work
//! issued after it starts once it has completed, so the kernels of a sanitizer step and of a
//! serving step are never resident on one GPU together. On one GPU that keeps the two streams'
//! kernels apart; across `>= 2` GPUs it also keeps unserialized concurrent multi-GPU collectives
//! (`all_reduce`, `gpu_mc_barrier`, NCCL) out of a cross-GPU AB-BA SM spin deadlock.
//!
//! To order them with zero SM partitioning (no Green Contexts) and zero host wait on sanitizer
//! CPU/IO work:
//! 1. Each sanitizer rank finishes all host preparation (staging, H2D input copies, compilation,
//!    graph capture, `PoisonPool`) on its own thread and registers a ready-to-launch
//!    [`SanitizerSlotAction`] under `(device, token)` in this process-owned
//!    [`SanitizerSlotRegistry`].
//! 2. Serving workers receive `Job::SanitizerSlot { route_id, token }` ordered strictly between
//!    serving batches through `Route`:
//!    - Phase 1 performs a `< 1us` non-blocking [`SanitizerSlotRegistry::is_ready`] check (never
//!      waiting on sanitizer CPU/IO threads).
//!    - Phase 2 (after cluster-wide consensus commits `token`) runs strictly on GPU streams with
//!      zero `stream.synchronize()` and zero host wait:
//!      `E_pre.record(H_r) -> L_r.wait_event(E_pre) -> launch L_k on L_r -> E_post.record(L_r) -> H_r.wait_event(E_post)`
//!      with `cuEventRecord(E_post, L_r)` strictly preceding `cuStreamWaitEvent(H_r, E_post)`.
//!
//!    Only the scheduler node of a serving epoch orders a job among every rank of a group, so
//!    it is the one that enqueues the slot: for a sanitizer whose session spans its host, at
//!    that host's dispatch; for a sanitizer that runs only on a peer host of the epoch, when the
//!    peer asks it over the epoch's peer link (`executor::upstream::SlotAsks`). A step is
//!    registered only once each overlapping route has one of the two.
//! 3. If an overlapping serving route closes after `token` has already committed (mid-switch),
//!    idempotent route-id removal (`note_serving_declined` / `note_serving_route_closed`) hands
//!    the unclaimed action back to the sanitizer rank thread ([`SlotWaitOutcome::RunDirect`]) —
//!    or lets a surviving co-resident serving route launch it — so sibling groups/hosts never
//!    hang half-way through a multi-GPU collective.
//! 4. A sanitizer that is cancelled stops waiting: before commit its coordinator aborts the
//!    slot on every host, and after commit a sanitizer whose every rank is on this host
//!    withdraws the step while no serving worker has claimed a launch of it
//!    ([`SanitizerSlotRegistry::withdraw_unclaimed`]).

use std::collections::{BTreeSet, HashMap};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use platform::driver_gate::{GroupHold, GroupMember, GroupMode};
use platform::{CudaEvent, DeviceId, EventFlags, Stream};
use service::lock;

use crate::error::{Error, Result};
use crate::process::control::host::{CancelSignal, LaunchPermit, RemapGate};

/// The host-shared driver-gate hold of one multi-rank sanitizer step, taken under the borrower's
/// remap gate first.
///
/// Every lock taker orders [`RemapGate`] before `driver_gate`: a remapping store holds its
/// `RemapPermit` while `Storage::rebind` enters the driver gate, so a step must take its launch
/// permit before it acquires its `GroupHold`, never the other way round. A multi-rank step takes
/// one permit for the whole step, which every rank's launch shares through this hold, so no rank
/// waits on the gate while a sibling rank already launched into a collective that needs it.
/// A step is admitted only once every serving worker it fences has parked at the slot, so no
/// worker that the step waits on is itself remapping while the permit is held.
pub(crate) struct StepHold {
    /// Declared before `_launch`: the driver gate is released before the launch permit.
    hold: GroupHold,
    _launch: Option<LaunchPermit>,
}

impl StepHold {
    /// Takes a launch permit of `gate` (none without a borrower gate), then the step's
    /// host-shared `GroupHold` in `mode`.
    pub(crate) fn acquire(gate: Option<&Arc<RemapGate>>, mode: GroupMode) -> Self {
        let launch = gate.map(RemapGate::launch);
        Self {
            hold: GroupHold::acquire(mode),
            _launch: launch,
        }
    }

    /// Records the calling rank thread's participation in the step's hold.
    fn join(&self) -> GroupMember {
        self.hold.join()
    }
}

/// Runs `launch` under the step's shared `hold` when the step has several ranks, or else under a
/// launch permit of `gate` taken before a single-thread `GroupHold` in `mode`
/// ([`RemapGate`] → `driver_gate` lock order either way).
fn launch_under(
    hold: Option<&StepHold>,
    gate: Option<&Arc<RemapGate>>,
    mode: GroupMode,
    launch: Box<dyn FnOnce() -> Result<()> + Send>,
) -> Result<()> {
    match hold {
        Some(step) => {
            let _member = step.join();
            launch()
        }
        None => {
            // Locals drop in reverse: the driver gate leaves before the launch permit.
            let _launching = gate.map(RemapGate::launch);
            let _member = GroupHold::enter(mode);
            launch()
        }
    }
}

/// Pre-staged, ready-to-launch sanitizer GPU step registered for `(device, token)`.
///
/// The closure issues only the GPU stream launch (`cuGraphLaunch` for graphed replay steps, or a
/// pre-prepared eager forward for fallback/offline-diagnostic steps) onto `stream`. All CPU/IO
/// preparation happens before registration; all D2H readback, stream sync, and `NumericGate`
/// evaluation happen on the sanitizer rank thread after completion.
pub(crate) struct SanitizerSlotAction {
    stream: Option<Stream>,
    mode: GroupMode,
    /// The remap gate of the borrower whose weights the launch reads, held around the launch so a
    /// serving store never remaps a shared address while the launch submits
    /// ([`crate::process::control::host::RemapGate`]).
    gate: Option<Arc<RemapGate>>,
    launch: Box<dyn FnOnce() -> Result<()> + Send>,
}

impl SanitizerSlotAction {
    /// Creates a ready-to-launch sanitizer step targeting optional CUDA `stream` under `mode`.
    pub(crate) fn new(
        stream: Option<Stream>,
        mode: GroupMode,
        launch: impl FnOnce() -> Result<()> + Send + 'static,
    ) -> Self {
        Self {
            stream,
            mode,
            gate: None,
            launch: Box::new(launch),
        }
    }

    /// This action, submitting its launch under a launch permit of `gate`.
    pub(crate) fn guarded_by(mut self, gate: Arc<RemapGate>) -> Self {
        self.gate = Some(gate);
        self
    }

    /// The remap gate this action's launch submits under, if any.
    pub(crate) fn remap_gate(&self) -> Option<&Arc<RemapGate>> {
        self.gate.as_ref()
    }

    /// Driver-gate collective mode required by this launch (`GraphSubmit` or `Eager`).
    pub(crate) fn mode(&self) -> GroupMode {
        self.mode
    }

    /// Executes the step directly on the calling sanitizer thread under optional host-shared
    /// `hold` (used for non-overlapping GPUs or post-commit mid-switch handoff when no serving
    /// worker remains on this GPU).
    pub(crate) fn execute_direct_under(self, hold: Option<Arc<StepHold>>) -> Result<()> {
        let result = launch_under(hold.as_deref(), self.gate.as_ref(), self.mode, self.launch);
        drop(hold);
        result
    }
}

/// Terminal outcome returned to a waiting sanitizer rank thread by
/// [`SanitizerSlotRegistry::wait_or_take`].
pub(crate) enum SlotWaitOutcome {
    /// Executed by an overlapping serving worker under hardware stream fences (`E_pre`/`E_post`
    /// already recorded and ordered).
    Completed(Result<()>),
    /// Handed off to the sanitizer rank thread for direct execution (either a non-overlapping GPU
    /// or an overlapping serving route closed after commit), carrying any host-shared
    /// [`StepHold`] so all local ranks join one `driver_gate` hold.
    RunDirect(SanitizerSlotAction, Option<Arc<StepHold>>),
    /// Aborted during Phase 1 before any rank launched; returns the unlaunched action so the
    /// sanitizer can re-query active serving topology and retry or run directly.
    Aborted(SanitizerSlotAction, String),
}

enum SlotStatus {
    Registered,
    Running,
    /// Every overlapping serving worker on this device has parked at `Job::SanitizerSlot` and
    /// synchronized its serving streams (`h_stream.synchronize()`), holding serving quiescent
    /// until the sanitizer calls [`SanitizerSlotRegistry::release_quiescent`].
    Quiesced,
    Done(Option<Result<()>>),
    Handoff,
    Aborted(String),
}

/// How a serving worker takes part in one `Job::SanitizerSlot` ([`SanitizerSlotRegistry::role`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SlotRole {
    /// The sanitizer runs on the worker's device and expects the worker's route: the worker
    /// fences its serving streams and may launch the registered action.
    Target,
    /// The sanitizer runs on the worker's device, but its entry is no longer launchable by this
    /// route (claimed, aborted, or not expecting it): Phase 1 fails.
    Unready,
    /// The sanitizer does not run on the worker's device: the worker parks at the slot's place
    /// in its queue so its group stays in lockstep, and takes no action.
    Bystander,
}

struct SlotEntry {
    action: Option<SanitizerSlotAction>,
    stream: Option<Stream>,
    mode: GroupMode,
    hold: Option<Arc<StepHold>>,
    /// Distinct live serving route IDs expected to fence `(device, token)` before launch.
    /// Idempotent removal guarantees route close + queue cancel never double-decrement a sibling
    /// co-resident route's expectation.
    expected_routes: BTreeSet<u64>,
    /// Number of serving workers that have already entered `execute_on_serving_worker` and have
    /// not yet observed `post_event` (prevents `wait_or_take` from deleting `post_event` before
    /// every co-resident fencer enqueues `H_r.wait_event(&E_post)`), or for quiescent host-op slots
    /// the number of serving workers still syncing or parked inside `execute_on_serving_worker`.
    pending_post_fencers: usize,
    /// True when this slot is a quiescent host-op barrier (`register_quiesce`) rather than a
    /// stream-fenced GPU launch (`register`).
    quiesce: bool,
    /// Number of serving workers currently executing `h_stream.synchronize()` for a quiescent
    /// slot outside `self.state`; `SlotStatus::Quiesced` is entered only once both
    /// `expected_routes.is_empty()` and `syncing_quiesce_workers == 0`.
    syncing_quiesce_workers: usize,
    /// Set by [`SanitizerSlotRegistry::release_quiescent`] once the sanitizer finishes its
    /// guarded host/driver work so all parked serving workers wake and resume immediately.
    quiesce_released: bool,
    committed: bool,
    done_taken: bool,
    post_event: Option<Arc<CudaEvent>>,
    post_ready: bool,
    status: SlotStatus,
}

enum TokenHoldState {
    Acquiring,
    Assigned,
}

/// Per-device measured-GPU-time duty-cycle ledger bounding the fraction of live serving GPU time
/// consumed by colocated sanitizer steps (`sanitizer_config.gpu_budget_fraction`).
///
/// When live serving is active on `device` (a serving step completed on that specific device since
/// the previous sanitizer step) and the sanitizer step actually launched through an overlapping
/// serving worker (`run_launch_and_record_post` recorded hardware `CudaEvent` timestamps), its
/// measured GPU duration `T_san` accrues `T_san * (1 - f) / f` of serving-time debt on that device.
/// Live serving steps on `device` pay down the debt on completion (`record_serving_step`), while
/// the wall-clock `deadline = now + debt` bounds any single wait so the sanitizer never stalls if
/// serving goes idle mid-wait. Non-overlapping GPUs (for example GPUs 2..3 during a `TP2 -> TP4`
/// partial-overlap upgrade) and idle GPUs never accrue debt.
struct DeviceDuty {
    debt: Duration,
    accrued_at: Instant,
    deadline: Instant,
    serving_observed: bool,
}

impl Default for DeviceDuty {
    fn default() -> Self {
        let now = Instant::now();
        Self {
            debt: Duration::ZERO,
            accrued_at: now,
            deadline: now,
            serving_observed: false,
        }
    }
}

#[derive(Default)]
struct RegistryState {
    entries: HashMap<(DeviceId, u64), SlotEntry>,
    token_holds: HashMap<u64, TokenHoldState>,
    duty: HashMap<DeviceId, DeviceDuty>,
    last_step_events: HashMap<DeviceId, (Arc<CudaEvent>, Arc<CudaEvent>)>,
}

impl RegistryState {
    fn remove_entry(&mut self, device: DeviceId, token: u64) {
        self.entries.remove(&(device, token));
        if !self.entries.keys().any(|&(_, tok)| tok == token) {
            self.token_holds.remove(&token);
        }
    }
}

/// The low bits of a token, which its registry counts in; the bits above them are the registry's
/// identity among the processes of a deployment.
const TOKEN_COUNT_BITS: u32 = 32;

/// Process-owned registry coordinating `(device, token)` sanitizer steps between sanitizer rank
/// threads and overlapping serving workers. Held inside `EpochContext` (zero global statics).
pub(crate) struct SanitizerSlotRegistry {
    /// The registry's identity in the high bits of every token it issues. A token names a slot
    /// in the registry of every process a serving route or a sanitizer session spans, so the
    /// tokens of two processes must never coincide: a worker classifies itself by `(device,
    /// token)`, and a route keys its prepare barriers by token.
    identity: u64,
    next_count: AtomicU64,
    /// Number of active sanitizer replay sessions tracking live serving duty cycles. When zero,
    /// [`Self::record_serving_step`] returns after a single relaxed atomic load without locking.
    duty_sessions: AtomicUsize,
    state: Mutex<RegistryState>,
    changed: Condvar,
}

impl Default for SanitizerSlotRegistry {
    fn default() -> Self {
        use std::hash::{BuildHasher as _, Hasher as _};

        // The standard library keys every `RandomState` from the operating system's random
        // source, so the hash of nothing under a fresh one differs between processes.
        let random = std::collections::hash_map::RandomState::new()
            .build_hasher()
            .finish();
        Self {
            identity: random >> TOKEN_COUNT_BITS,
            next_count: AtomicU64::new(1),
            duty_sessions: AtomicUsize::new(0),
            state: Mutex::new(RegistryState::default()),
            changed: Condvar::new(),
        }
    }
}

/// Deduplicates `streams` by raw driver handle while preserving order so multi-runner workers
/// fence each distinct serving stream exactly once.
fn unique_streams(streams: &[Stream]) -> Vec<&Stream> {
    let mut unique: Vec<&Stream> = Vec::with_capacity(streams.len());
    for stream in streams {
        if !unique.iter().any(|held| held.raw() == stream.raw()) {
            unique.push(stream);
        }
    }
    unique
}

/// Runs `action.launch` under `hold` (joining the step's host-shared [`StepHold`] when provided, or
/// taking a launch permit and entering a standalone hold), records timing events `E_start` and
/// `E_post` bracketing the launch on `l_stream`, and returns `(result, post_event, timing_pair)`
/// strictly AFTER `cuEventRecord(E_post, L_r)` has completed so callers can enqueue
/// `H_r.wait_event(&E_post)` safely.
type StepTimingEvents = (Arc<CudaEvent>, Arc<CudaEvent>);

fn run_launch_and_record_post(
    action: SanitizerSlotAction,
    hold: Option<Arc<StepHold>>,
) -> (Result<()>, Option<Arc<CudaEvent>>, Option<StepTimingEvents>) {
    let l_stream = action.stream;
    let timing_flags = EventFlags {
        timing: true,
        ..EventFlags::default()
    };
    let start_event = l_stream.as_ref().and_then(|stream| {
        let ev = Arc::new(CudaEvent::new(timing_flags));
        ev.record(stream).ok().map(|()| ev)
    });
    let launch_result = launch_under(
        hold.as_deref(),
        action.gate.as_ref(),
        action.mode,
        action.launch,
    );
    drop(hold);
    let Some(l_stream) = l_stream else {
        return (launch_result, None, None);
    };
    let post = Arc::new(CudaEvent::new(timing_flags));
    match post.record(&l_stream) {
        Ok(()) => {
            let timing = start_event.map(|start| (start, Arc::clone(&post)));
            (launch_result, Some(post), timing)
        }
        Err(error) => {
            let result = match launch_result {
                Ok(()) => Err(Error::from(error)),
                Err(existing) => Err(existing),
            };
            (result, None, None)
        }
    }
}

/// Guard ensuring that if a launcher worker panics mid-launch, the slot still transitions to
/// `Done(Err(...))` and `post_ready = true` so neither sibling fencers nor the sanitizer thread
/// can ever hang waiting on `changed`.
struct LaunchCompletionGuard<'a> {
    registry: &'a SanitizerSlotRegistry,
    device: DeviceId,
    token: u64,
    finished: bool,
}

impl Drop for LaunchCompletionGuard<'_> {
    fn drop(&mut self) {
        if !self.finished {
            self.registry.finish_launch(
                self.device,
                self.token,
                Err(Error::Invariant(
                    "serving worker unwound before completing sanitizer slot launch".into(),
                )),
                None,
                None,
            );
        }
    }
}

/// Guard ensuring that if a serving worker panics while synchronizing its streams for a
/// quiescent host-op slot, the slot still transitions to `Done(Err(...))` and wakes the waiting
/// sanitizer thread so it never hangs.
struct QuiesceArrivalGuard<'a> {
    registry: &'a SanitizerSlotRegistry,
    device: DeviceId,
    token: u64,
    armed: bool,
}

impl Drop for QuiesceArrivalGuard<'_> {
    fn drop(&mut self) {
        if self.armed {
            self.registry.fail_quiesce_arrival(
                self.device,
                self.token,
                Error::Invariant(
                    "serving worker unwound while synchronizing streams for sanitizer quiesce"
                        .into(),
                ),
            );
        }
    }
}

impl SanitizerSlotRegistry {
    /// This registry's identity among the processes of a deployment: nonzero in the tokens it
    /// issues, and how the hosts of a sanitizer session name one of themselves.
    pub(crate) fn identity(&self) -> u64 {
        self.identity
    }

    /// Allocates a nonzero slot token no other process of the deployment issues: this
    /// registry's identity above its own count.
    pub(crate) fn next_token(&self) -> u64 {
        let count_mask = (1_u64 << TOKEN_COUNT_BITS) - 1;
        loop {
            let count = self.next_count.fetch_add(1, Ordering::Relaxed) & count_mask;
            let token = (self.identity << TOKEN_COUNT_BITS) | count;
            if token != 0 {
                return token;
            }
        }
    }

    /// Registers a pre-staged `action` for `(device, token)` expecting every serving route in
    /// `expected_routes` to fence `device` (empty for an idle/non-overlapping GPU).
    pub(crate) fn register(
        &self,
        device: DeviceId,
        token: u64,
        expected_routes: BTreeSet<u64>,
        action: SanitizerSlotAction,
    ) {
        let stream = action.stream.clone();
        let mode = action.mode;
        let entry = SlotEntry {
            action: Some(action),
            stream,
            mode,
            hold: None,
            expected_routes,
            pending_post_fencers: 0,
            quiesce: false,
            syncing_quiesce_workers: 0,
            quiesce_released: false,
            committed: false,
            done_taken: false,
            post_event: None,
            post_ready: false,
            status: SlotStatus::Registered,
        };
        let mut state = lock(&self.state);
        state.entries.insert((device, token), entry);
        self.changed.notify_all();
    }

    /// Registers a cluster-wide quiescent host-op barrier on `(device, token)` expecting every
    /// serving route in `expected_routes` to park at `Job::SanitizerSlot`, synchronize its serving
    /// streams (`h_stream.synchronize()`), and remain parked until
    /// [`Self::release_quiescent`] is called.
    pub(crate) fn register_quiesce(
        &self,
        device: DeviceId,
        token: u64,
        expected_routes: BTreeSet<u64>,
    ) {
        let entry = SlotEntry {
            action: None,
            stream: None,
            mode: GroupMode::GraphSubmit,
            hold: None,
            expected_routes,
            pending_post_fencers: 0,
            quiesce: true,
            syncing_quiesce_workers: 0,
            quiesce_released: false,
            committed: false,
            done_taken: false,
            post_event: None,
            post_ready: false,
            status: SlotStatus::Registered,
        };
        let mut state = lock(&self.state);
        state.entries.insert((device, token), entry);
        self.changed.notify_all();
    }

    /// Non-blocking `< 1us` Phase-1 classification of a serving worker of `route_id` on `device`
    /// for `token`. Never waits on any sanitizer thread.
    ///
    /// This host's registry is the authoritative statement of which of its devices the sanitizer
    /// targets for `token`: every sanitizer rank registers its device before the cluster-wide
    /// agreement that precedes dispatching `Job::SanitizerSlot` on any host, and an entry leaves
    /// before commit only on paths that abort `token` everywhere. A device with no entry is
    /// therefore one the sanitizer does not run on (a non-overlapping rank of a serving group
    /// wider than the sanitizer, such as `TP4` serving under a `TP2` sanitizer, or a host the
    /// sanitizer does not span at all): its worker only parks in lockstep.
    pub(crate) fn role(&self, device: DeviceId, token: u64, route_id: u64) -> SlotRole {
        let state = lock(&self.state);
        match state.entries.get(&(device, token)) {
            None => SlotRole::Bystander,
            Some(entry)
                if (entry.quiesce || entry.action.is_some())
                    && matches!(entry.status, SlotStatus::Registered)
                    && entry.expected_routes.contains(&route_id) =>
            {
                SlotRole::Target
            }
            Some(_) => SlotRole::Unready,
        }
    }

    /// Ensures that if `> 1` unlaunched local sanitizer ranks are registered for `token` on this
    /// host, at most one host-shared [`StepHold`] (launch permit, then driver gate) is acquired
    /// (strictly outside `self.state`) and
    /// attached to every registered entry for `token`.
    ///
    /// Safe to invoke concurrently from `StepSync`, `PreparedSanitizerSlot::proceed`, and peer
    /// `Route::release_sanitizer_slot`: every co-resident serving worker and `RunDirect` sanitizer
    /// rank on this host joins that single shared hold without `driver_gate` Side-B starvation.
    pub(crate) fn ensure_hold_attached(&self, token: u64) {
        let (mode, gate) = {
            let mut state = lock(&self.state);
            loop {
                match state.token_holds.get(&token) {
                    Some(TokenHoldState::Assigned) => return,
                    Some(TokenHoldState::Acquiring) => {
                        state = self
                            .changed
                            .wait(state)
                            .unwrap_or_else(std::sync::PoisonError::into_inner);
                    }
                    None => {
                        let mut count = 0_usize;
                        let mut mode = GroupMode::GraphSubmit;
                        // Every local rank of one step submits under the same borrower gate.
                        let mut gate = None;
                        for (&(_, tok), entry) in &state.entries {
                            if tok == token
                                && matches!(entry.status, SlotStatus::Registered)
                                && let Some(action) = &entry.action
                            {
                                count += 1;
                                if entry.mode == GroupMode::Eager {
                                    mode = GroupMode::Eager;
                                }
                                if gate.is_none() {
                                    gate = action.remap_gate().cloned();
                                }
                            }
                        }
                        if count <= 1 {
                            return;
                        }
                        state.token_holds.insert(token, TokenHoldState::Acquiring);
                        break (mode, gate);
                    }
                }
            }
        };

        struct HoldAcquireGuard<'a> {
            registry: &'a SanitizerSlotRegistry,
            token: u64,
            done: bool,
        }
        impl Drop for HoldAcquireGuard<'_> {
            fn drop(&mut self) {
                if !self.done {
                    let mut state = lock(&self.registry.state);
                    if matches!(
                        state.token_holds.get(&self.token),
                        Some(TokenHoldState::Acquiring)
                    ) {
                        state.token_holds.remove(&self.token);
                        self.registry.changed.notify_all();
                    }
                }
            }
        }

        let mut guard = HoldAcquireGuard {
            registry: self,
            token,
            done: false,
        };
        let hold = Arc::new(StepHold::acquire(gate.as_ref(), mode));

        let mut state = lock(&self.state);
        let mut attached = false;
        for (&(_, tok), entry) in &mut state.entries {
            if tok == token
                && matches!(entry.status, SlotStatus::Registered)
                && entry.action.is_some()
            {
                entry.hold = Some(Arc::clone(&hold));
                attached = true;
            }
        }
        if attached {
            state.token_holds.insert(token, TokenHoldState::Assigned);
        } else {
            state.token_holds.remove(&token);
        }
        guard.done = true;
        self.changed.notify_all();
        drop(state);
        drop(hold);
    }

    /// Marks `token` as cluster-wide committed across `devices`. Any device whose overlapping
    /// serving routes have all closed (or that had zero overlapping serving routes) immediately
    /// transitions to [`SlotStatus::Handoff`] so its sanitizer rank thread launches directly.
    pub(crate) fn mark_committed(&self, devices: &[DeviceId], token: u64) {
        let mut notify = false;
        let mut state = lock(&self.state);
        for &device in devices {
            if let Some(entry) = state.entries.get_mut(&(device, token)) {
                entry.committed = true;
                if entry.quiesce {
                    if matches!(entry.status, SlotStatus::Registered)
                        && entry.expected_routes.is_empty()
                        && entry.syncing_quiesce_workers == 0
                    {
                        entry.status = SlotStatus::Quiesced;
                        notify = true;
                    }
                } else if matches!(entry.status, SlotStatus::Registered)
                    && entry.action.is_some()
                    && entry.expected_routes.is_empty()
                    && entry.pending_post_fencers == 0
                {
                    entry.status = SlotStatus::Handoff;
                    notify = true;
                }
            }
        }
        if notify {
            self.changed.notify_all();
        }
    }

    /// Aborts an uncommitted `(device, token)` after Phase-1 failure so the sanitizer rank thread
    /// recovers its unlaunched [`SanitizerSlotAction`] cleanly.
    pub(crate) fn abort_before_commit(&self, device: DeviceId, token: u64, reason: String) {
        let mut state = lock(&self.state);
        if let Some(entry) = state.entries.get_mut(&(device, token))
            && matches!(entry.status, SlotStatus::Registered)
            && !entry.committed
            && (entry.quiesce || entry.action.is_some())
        {
            entry.hold = None;
            entry.status = SlotStatus::Aborted(reason);
            self.changed.notify_all();
        }
    }

    /// Withdraws `token` from every device of this host, committed or not, when its sanitizer
    /// is cancelled, provided no serving worker has claimed any of its launches yet: each entry
    /// becomes aborted, which hands its unlaunched action back to its sanitizer rank thread
    /// ([`SlotWaitOutcome::Aborted`]) and lets a serving worker that arrives later pass the slot
    /// without launching. Returns whether it withdrew.
    ///
    /// Once a worker claimed one launch of the step, the others must launch too (a collective
    /// launched on some ranks only never completes on the device), so nothing is withdrawn then.
    /// For the same reason the caller withdraws only a step whose every rank is on this host.
    pub(crate) fn withdraw_unclaimed(&self, token: u64, reason: &str) -> bool {
        let mut state = lock(&self.state);
        let mut entries = state
            .entries
            .iter()
            .filter(|&(&(_, held), _)| held == token)
            .map(|(_, entry)| entry)
            .peekable();
        // An entry handed off to its sanitizer rank thread, which did not take it yet, is as
        // unclaimed as one no serving worker reached.
        let unclaimed = entries.peek().is_some()
            && entries.all(|entry| {
                entry.action.is_some()
                    && matches!(entry.status, SlotStatus::Registered | SlotStatus::Handoff)
            });
        if !unclaimed {
            return false;
        }

        for (&(_, held), entry) in &mut state.entries {
            if held == token {
                entry.hold = None;
                entry.status = SlotStatus::Aborted(reason.to_owned());
            }
        }
        state.token_holds.remove(&token);
        self.changed.notify_all();
        true
    }

    /// Idempotently records that serving route `route_id` on `device` exited or cancelled
    /// `Job::SanitizerSlot` for `token` without fencing/claiming it.
    ///
    /// - If another co-resident serving route already arrived on `device` and is waiting for this
    ///   route, removing `route_id` lets that surviving route launch immediately.
    /// - If no serving route remains and `token` is already committed, transitions immediately to
    ///   [`SlotStatus::Handoff`] so the sanitizer rank thread executes `action` directly.
    pub(crate) fn note_serving_declined(&self, device: DeviceId, token: u64, route_id: u64) {
        let mut state = lock(&self.state);
        let Some(entry) = state.entries.get_mut(&(device, token)) else {
            return;
        };
        if Self::decline_route_entry(entry, route_id) {
            self.changed.notify_all();
        }
    }

    /// Idempotently records that serving route `route_id` has closed across all its devices.
    pub(crate) fn note_serving_route_closed(&self, route_id: u64) {
        let mut notify = false;
        let mut state = lock(&self.state);
        for entry in state.entries.values_mut() {
            if Self::decline_route_entry(entry, route_id) {
                notify = true;
            }
        }
        // Clear pending duty-cycle debt across closing routes so a sanitizer never lingers behind
        // a departing epoch during handover.
        if !state.duty.is_empty() {
            for duty in state.duty.values_mut() {
                duty.debt = Duration::ZERO;
                duty.serving_observed = false;
            }
            notify = true;
        }
        if notify {
            self.changed.notify_all();
        }
    }

    fn decline_route_entry(entry: &mut SlotEntry, route_id: u64) -> bool {
        if !matches!(entry.status, SlotStatus::Registered) {
            return false;
        }
        if !entry.quiesce && entry.action.is_none() {
            return false;
        }
        if !entry.expected_routes.remove(&route_id) {
            return false;
        }
        if entry.expected_routes.is_empty() {
            if entry.quiesce {
                if entry.syncing_quiesce_workers == 0 && entry.committed {
                    entry.status = SlotStatus::Quiesced;
                }
                return true;
            }
            if entry.pending_post_fencers == 0 && entry.committed {
                entry.status = SlotStatus::Handoff;
            }
            return true;
        }
        false
    }

    /// Executes the Phase-2 hardware-ordered fence and (for the final arriving fencer on `device`)
    /// the pre-staged sanitizer launch on the serving worker thread of `route_id`:
    /// `E_pre.record(H_r) -> L_r.wait_event(E_pre) -> launch L_k on L_r -> E_post.record(L_r) -> H_r.wait_event(E_post)`.
    ///
    /// Never waits on any sanitizer thread and never calls `stream.synchronize()`.
    pub(crate) fn execute_on_serving_worker(
        &self,
        device: DeviceId,
        token: u64,
        route_id: u64,
        serving_streams: &[Stream],
    ) -> Result<()> {
        let unique_serving = unique_streams(serving_streams);

        // Step 1: Snapshot sanitizer stream `L_r` (or claim a quiescent host-op arrival) and
        // register as an active fencer before releasing `state` so `E_pre` is guaranteed to be
        // ordered on `L_r` ahead of `launch`, and quiescent workers cannot miss `release_quiescent`.
        let (is_quiesce, l_stream) = {
            let mut state = lock(&self.state);
            let Some(entry) = state.entries.get_mut(&(device, token)) else {
                return Ok(());
            };
            if !entry.expected_routes.contains(&route_id)
                || matches!(
                    entry.status,
                    SlotStatus::Aborted(_)
                        | SlotStatus::Handoff
                        | SlotStatus::Quiesced
                        | SlotStatus::Done(_)
                )
            {
                return Ok(());
            }
            entry.pending_post_fencers += 1;
            if entry.quiesce {
                entry.expected_routes.remove(&route_id);
                entry.syncing_quiesce_workers += 1;
                (true, None)
            } else {
                (false, entry.stream.clone())
            }
        };

        if is_quiesce {
            return self.execute_quiesce_on_serving_worker(device, token, &unique_serving);
        }

        // Step 2: Fence every distinct serving stream `H_r` into `L_r` (`E_pre`) outside the lock.
        if let Some(l_stream) = l_stream.as_ref() {
            for h_stream in &unique_serving {
                let e_pre = CudaEvent::new(EventFlags::default());
                if let Err(error) = e_pre
                    .record(h_stream)
                    .and_then(|()| l_stream.wait_event(&e_pre))
                {
                    self.abort_fencer_arrival(device, token, route_id, Error::from(error));
                    return Ok(());
                }
            }
        }

        // Step 3: Remove `route_id` from `expected_routes`; the final arriving fencer claims
        // `action` atomically (`Option::take()`) and launches `L_k`, while any earlier co-resident
        // fencer waits for `post_ready` (signalled immediately once `E_post.record(L_r)` runs).
        let (claimed, post_event) = {
            let mut state = lock(&self.state);
            let Some(entry) = state.entries.get_mut(&(device, token)) else {
                return Ok(());
            };
            entry.expected_routes.remove(&route_id);
            loop {
                let Some(entry) = state.entries.get_mut(&(device, token)) else {
                    return Ok(());
                };
                if matches!(entry.status, SlotStatus::Registered)
                    && entry.expected_routes.is_empty()
                    && entry.action.is_some()
                {
                    let action = entry.action.take().ok_or_else(|| {
                        Error::Invariant("sanitizer slot action vanished after check".into())
                    })?;
                    let hold = entry.hold.take();
                    entry.status = SlotStatus::Running;
                    break (Some((action, hold)), None);
                }
                if entry.post_ready {
                    let post = entry.post_event.clone();
                    entry.pending_post_fencers = entry.pending_post_fencers.saturating_sub(1);
                    if entry.pending_post_fencers == 0 && entry.done_taken {
                        state.remove_entry(device, token);
                    }
                    break (None, post);
                }
                if matches!(
                    entry.status,
                    SlotStatus::Aborted(_) | SlotStatus::Handoff | SlotStatus::Done(_)
                ) {
                    entry.pending_post_fencers = entry.pending_post_fencers.saturating_sub(1);
                    if entry.pending_post_fencers == 0 && entry.done_taken {
                        state.remove_entry(device, token);
                    }
                    return Ok(());
                }
                state = self
                    .changed
                    .wait(state)
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
            }
        };

        // Step 4: If we claimed `action`, launch `L_k` and record `E_post` on `L_r` STRICTLY BEFORE
        // publishing `post_event` or enqueueing `H_r.wait_event(&E_post)`.
        let post_event = if let Some((action, hold)) = claimed {
            let mut guard = LaunchCompletionGuard {
                registry: self,
                device,
                token,
                finished: false,
            };
            let (launch_result, post, timing) = run_launch_and_record_post(action, hold);
            self.finish_launch(device, token, launch_result, post.clone(), timing);
            guard.finished = true;
            post
        } else {
            post_event
        };

        // Step 5: Fence every serving stream `H_r` behind `E_post` (`cuStreamWaitEvent` strictly
        // after `cuEventRecord(E_post, L_r)`).
        if let Some(post) = post_event {
            for h_stream in &unique_serving {
                h_stream.wait_event(&post)?;
            }
        }
        Ok(())
    }

    fn execute_quiesce_on_serving_worker(
        &self,
        device: DeviceId,
        token: u64,
        unique_serving: &[&Stream],
    ) -> Result<()> {
        let mut guard = QuiesceArrivalGuard {
            registry: self,
            device,
            token,
            armed: true,
        };
        for h_stream in unique_serving {
            if let Err(error) = h_stream.synchronize() {
                guard.armed = false;
                let failure = Error::from(error);
                self.fail_quiesce_arrival(device, token, Error::Invalid(failure.to_string()));
                return Err(failure);
            }
        }
        guard.armed = false;

        let mut state = lock(&self.state);
        if let Some(entry) = state.entries.get_mut(&(device, token)) {
            entry.syncing_quiesce_workers = entry.syncing_quiesce_workers.saturating_sub(1);
            if entry.expected_routes.is_empty()
                && entry.syncing_quiesce_workers == 0
                && entry.committed
                && matches!(entry.status, SlotStatus::Registered)
            {
                entry.status = SlotStatus::Quiesced;
                self.changed.notify_all();
            }
        }
        loop {
            let Some(entry) = state.entries.get_mut(&(device, token)) else {
                return Ok(());
            };
            if entry.quiesce_released
                || matches!(entry.status, SlotStatus::Aborted(_) | SlotStatus::Done(_))
            {
                entry.pending_post_fencers = entry.pending_post_fencers.saturating_sub(1);
                if entry.pending_post_fencers == 0 && entry.done_taken {
                    state.remove_entry(device, token);
                }
                return Ok(());
            }
            state = self
                .changed
                .wait(state)
                .unwrap_or_else(std::sync::PoisonError::into_inner);
        }
    }

    fn fail_quiesce_arrival(&self, device: DeviceId, token: u64, error: Error) {
        let mut state = lock(&self.state);
        if let Some(entry) = state.entries.get_mut(&(device, token)) {
            entry.syncing_quiesce_workers = entry.syncing_quiesce_workers.saturating_sub(1);
            entry.pending_post_fencers = entry.pending_post_fencers.saturating_sub(1);
            if matches!(entry.status, SlotStatus::Registered) {
                entry.status = SlotStatus::Done(Some(Err(error)));
            }
            if entry.pending_post_fencers == 0 && entry.done_taken {
                state.remove_entry(device, token);
            }
            self.changed.notify_all();
        }
    }

    /// Blocks until every overlapping serving worker on `device` for quiescent slot `token` has
    /// parked and completed `h_stream.synchronize()` (`SlotStatus::Quiesced`), or returns an error
    /// if the slot failed or was aborted.
    pub(crate) fn wait_quiesced(&self, device: DeviceId, token: u64) -> Result<()> {
        let mut state = lock(&self.state);
        loop {
            match state.entries.get_mut(&(device, token)) {
                None => {
                    return Err(Error::Invariant(format!(
                        "quiescent sanitizer slot ({device}, {token}) missing from registry"
                    )));
                }
                Some(entry) => match &mut entry.status {
                    SlotStatus::Quiesced => return Ok(()),
                    SlotStatus::Done(result) => {
                        return result.take().unwrap_or(Ok(()));
                    }
                    SlotStatus::Aborted(reason) => {
                        return Err(Error::Invalid(format!(
                            "quiescent sanitizer slot aborted: {reason}"
                        )));
                    }
                    SlotStatus::Registered | SlotStatus::Running | SlotStatus::Handoff => {
                        state = self
                            .changed
                            .wait(state)
                            .unwrap_or_else(std::sync::PoisonError::into_inner);
                    }
                },
            }
        }
    }

    /// Releases every serving worker parked on `devices` for quiescent slot `token` and removes
    /// the slot entry once no worker still references it.
    pub(crate) fn release_quiescent(&self, devices: &[DeviceId], token: u64) {
        let mut state = lock(&self.state);
        for &device in devices {
            if let Some(entry) = state.entries.get_mut(&(device, token)) {
                entry.quiesce_released = true;
                entry.done_taken = true;
                if entry.pending_post_fencers == 0 {
                    state.remove_entry(device, token);
                }
            }
        }
        self.changed.notify_all();
    }

    /// Removes a quiescent slot entry after Phase-1 abort before commit.
    pub(crate) fn clear_aborted_quiesce(&self, devices: &[DeviceId], token: u64) {
        let mut state = lock(&self.state);
        for &device in devices {
            if let Some(entry) = state.entries.get_mut(&(device, token)) {
                entry.quiesce_released = true;
                entry.done_taken = true;
                if entry.pending_post_fencers == 0 {
                    state.remove_entry(device, token);
                }
            }
        }
        self.changed.notify_all();
    }

    fn abort_fencer_arrival(&self, device: DeviceId, token: u64, route_id: u64, error: Error) {
        let mut state = lock(&self.state);
        if let Some(entry) = state.entries.get_mut(&(device, token)) {
            entry.expected_routes.remove(&route_id);
            entry.pending_post_fencers = entry.pending_post_fencers.saturating_sub(1);
            if entry.action.is_some() && matches!(entry.status, SlotStatus::Registered) {
                entry.action = None;
                entry.hold = None;
                entry.post_ready = true;
                entry.status = SlotStatus::Done(Some(Err(error)));
            }
            if entry.pending_post_fencers == 0 && entry.done_taken {
                state.remove_entry(device, token);
            }
            self.changed.notify_all();
        }
    }

    fn finish_launch(
        &self,
        device: DeviceId,
        token: u64,
        result: Result<()>,
        post_event: Option<Arc<CudaEvent>>,
        timing_events: Option<StepTimingEvents>,
    ) {
        let mut state = lock(&self.state);
        if let Some(timing) = timing_events {
            state.last_step_events.insert(device, timing);
        }
        if let Some(entry) = state.entries.get_mut(&(device, token)) {
            entry.pending_post_fencers = entry.pending_post_fencers.saturating_sub(1);
            entry.post_event = post_event;
            entry.post_ready = true;
            entry.status = SlotStatus::Done(Some(result));
            self.changed.notify_all();
        }
    }

    /// Blocks the calling sanitizer rank thread until `(device, token)` either completes on a
    /// serving worker ([`SlotWaitOutcome::Completed`]), hands off for direct execution after commit
    /// ([`SlotWaitOutcome::RunDirect`]), or aborts before commit ([`SlotWaitOutcome::Aborted`]).
    pub(crate) fn wait_or_take(&self, device: DeviceId, token: u64) -> SlotWaitOutcome {
        let mut state = lock(&self.state);
        loop {
            let outcome = match state.entries.get_mut(&(device, token)) {
                None => {
                    return SlotWaitOutcome::Completed(Err(Error::Invariant(format!(
                        "sanitizer slot ({device}, {token}) missing from registry"
                    ))));
                }
                Some(entry) => match &mut entry.status {
                    SlotStatus::Done(res_slot) => {
                        let result = res_slot.take().unwrap_or(Ok(()));
                        entry.done_taken = true;
                        if entry.pending_post_fencers == 0 {
                            state.remove_entry(device, token);
                        }
                        Some(SlotWaitOutcome::Completed(result))
                    }
                    SlotStatus::Handoff => {
                        if let Some(action) = entry.action.take() {
                            let hold = entry.hold.take();
                            if entry.pending_post_fencers == 0 {
                                state.remove_entry(device, token);
                            } else {
                                entry.done_taken = true;
                            }
                            Some(SlotWaitOutcome::RunDirect(action, hold))
                        } else {
                            None
                        }
                    }
                    SlotStatus::Aborted(_) => {
                        if let Some(action) = entry.action.take() {
                            entry.hold = None;
                            let reason = match &entry.status {
                                SlotStatus::Aborted(reason) => reason.clone(),
                                _ => "sanitizer slot aborted".to_owned(),
                            };
                            if entry.pending_post_fencers == 0 {
                                state.remove_entry(device, token);
                            } else {
                                entry.done_taken = true;
                            }
                            Some(SlotWaitOutcome::Aborted(action, reason))
                        } else {
                            None
                        }
                    }
                    SlotStatus::Registered | SlotStatus::Running | SlotStatus::Quiesced => None,
                },
            };
            if let Some(outcome) = outcome {
                return outcome;
            }
            state = self
                .changed
                .wait(state)
                .unwrap_or_else(std::sync::PoisonError::into_inner);
        }
    }

    /// Removes any still-registered uncommitted entry for `(device, token)` on early cleanup
    /// (for example if a sibling sanitizer rank failed before cluster consensus).
    pub(crate) fn remove_if_unclaimed(&self, device: DeviceId, token: u64) {
        let mut state = lock(&self.state);
        if state
            .entries
            .get(&(device, token))
            .is_some_and(|entry| matches!(entry.status, SlotStatus::Registered))
        {
            state.remove_entry(device, token);
            self.changed.notify_all();
        }
    }

    /// Activates duty-cycle tracking for an active sanitizer replay session.
    pub(crate) fn enter_duty_tracking(&self) {
        self.duty_sessions.fetch_add(1, Ordering::Release);
    }

    /// Deactivates duty-cycle tracking when a sanitizer replay session finishes.
    pub(crate) fn leave_duty_tracking(&self) {
        if self.duty_sessions.fetch_sub(1, Ordering::AcqRel) == 1 {
            let mut state = lock(&self.state);
            state.duty.clear();
            state.last_step_events.clear();
            self.changed.notify_all();
        }
    }

    /// Wakes any sanitizer threads waiting in [`Self::wait_duty_budget`] (for example on cancel).
    pub(crate) fn notify_duty_waiters(&self) {
        self.changed.notify_all();
    }

    /// Credits a completed live serving step of hardware GPU duration `elapsed` on `device`
    /// against any pending sanitizer duty-cycle debt. Performs only a single relaxed atomic load
    /// when no sanitizer replay session is active.
    #[cfg(test)]
    pub(crate) fn record_serving_step(&self, device: DeviceId, elapsed: Duration) {
        self.record_serving_step_at(device, elapsed, Instant::now());
    }

    /// Credits a completed live serving step of hardware GPU duration `elapsed` that finished on
    /// `device` at `completed_at` against any pending sanitizer duty-cycle debt. Steps that
    /// completed at or before the current debt's `accrued_at` timestamp (for example a pipelined
    /// step whose host `Job::Resume` ran after a sanitizer step settled) still mark serving active
    /// on `device` without erasing debt accrued after they finished.
    pub(crate) fn record_serving_step_at(
        &self,
        device: DeviceId,
        elapsed: Duration,
        completed_at: Instant,
    ) {
        if self.duty_sessions.load(Ordering::Relaxed) == 0 || elapsed.is_zero() {
            return;
        }
        let mut state = lock(&self.state);
        let duty = state.duty.entry(device).or_default();
        duty.serving_observed = true;
        if !duty.debt.is_zero() && completed_at > duty.accrued_at {
            duty.debt = duty.debt.saturating_sub(elapsed);
            if duty.debt.is_zero() {
                self.changed.notify_all();
            }
        }
    }

    /// Settles the hardware GPU execution time of the sanitizer step just completed on `device`
    /// from the `CudaEvent` pair recorded around its launch in [`run_launch_and_record_post`] and
    /// accrues duty-cycle debt under `budget_fraction` when live serving is active on `device`.
    ///
    /// Non-overlapping GPUs that ran directly (`SlotWaitOutcome::RunDirect`) have no recorded slot
    /// events and therefore accrue zero debt; host wall time (which may include prior duty-budget
    /// waits) is never fed back into the ledger.
    pub(crate) fn record_completed_step_duty(&self, device: DeviceId, budget_fraction: f64) {
        let Some((start, end)) = ({
            let mut state = lock(&self.state);
            state.last_step_events.remove(&device)
        }) else {
            return;
        };
        let Ok(ms) = start.elapsed_ms(&end) else {
            return;
        };
        if !ms.is_finite() || ms <= 0.0 {
            return;
        }
        self.record_sanitizer_step(
            device,
            Duration::from_secs_f64(f64::from(ms) / 1000.0),
            budget_fraction,
        );
    }

    /// Accrues `gpu_elapsed * (1 - budget_fraction) / budget_fraction` of serving-time debt on
    /// `device` when live serving has been observed on that specific `device` since the previous
    /// sanitizer step. Non-overlapping or idle devices accrue zero debt so offline/idle
    /// sanitization and partial-overlap topologies never stall.
    pub(crate) fn record_sanitizer_step(
        &self,
        device: DeviceId,
        gpu_elapsed: Duration,
        budget_fraction: f64,
    ) {
        if gpu_elapsed.is_zero() || !(budget_fraction > 0.0 && budget_fraction < 1.0) {
            return;
        }
        let mut state = lock(&self.state);
        let duty = state.duty.entry(device).or_default();
        let serving_active = duty.serving_observed;
        duty.serving_observed = false;
        if !serving_active {
            duty.debt = Duration::ZERO;
            return;
        }
        let ratio = (1.0 - budget_fraction) / budget_fraction;
        let added = Duration::from_secs_f64((gpu_elapsed.as_secs_f64() * ratio).max(0.0));
        let now = Instant::now();
        let remaining = if now < duty.deadline {
            duty.debt.min(duty.deadline.saturating_duration_since(now))
        } else {
            Duration::ZERO
        };
        let total = remaining.saturating_add(added);
        duty.debt = total;
        duty.accrued_at = duty.accrued_at.max(now);
        duty.deadline = now + total;
    }

    /// Waits until pending sanitizer GPU duty-cycle debt on `devices` has been paid down by live
    /// serving steps (or bounded wall-clock elapsed time) before admitting the next overlapping
    /// `Job::SanitizerSlot`. Returns immediately on cancellation or when no debt is owed.
    pub(crate) fn wait_duty_budget(
        &self,
        devices: &[DeviceId],
        cancel: &CancelSignal,
    ) -> Result<()> {
        let mut state = lock(&self.state);
        loop {
            if cancel.is_cancelled() {
                return Err(Error::Invalid("sanitizer replay cancelled".into()));
            }
            let now = Instant::now();
            let mut max_wait = Duration::ZERO;
            for &device in devices {
                if let Some(duty) = state.duty.get_mut(&device) {
                    if now >= duty.deadline {
                        duty.debt = Duration::ZERO;
                    } else if !duty.debt.is_zero() {
                        let wall_left = duty.deadline.saturating_duration_since(now);
                        let wait = duty.debt.min(wall_left);
                        if wait > max_wait {
                            max_wait = wait;
                        }
                    }
                }
            }
            if max_wait.is_zero() {
                return Ok(());
            }
            let (next, _) = self
                .changed
                .wait_timeout(state, max_wait)
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            state = next;
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::time::{Duration, Instant};

    use platform::DeviceId;

    use super::SanitizerSlotRegistry;
    use crate::process::control::host::CancelSignal;

    #[test]
    fn duty_ledger_paces_under_active_serving_and_skips_when_idle() {
        let registry = Arc::new(SanitizerSlotRegistry::default());
        let cancel = Arc::new(CancelSignal::default());
        let device = DeviceId(0);
        registry.enter_duty_tracking();

        // Idle server (no serving steps observed or in flight): zero debt, zero wait.
        registry.record_sanitizer_step(device, Duration::from_millis(20), 0.10);
        let began = Instant::now();
        registry
            .wait_duty_budget(&[device], &cancel)
            .expect("idle duty wait must succeed");
        assert!(began.elapsed() < Duration::from_millis(20));

        // Active serving observed: 10ms sanitizer step at f=0.10 accrues 90ms serving debt.
        registry.record_serving_step(device, Duration::from_millis(5));
        registry.record_sanitizer_step(device, Duration::from_millis(10), 0.10);

        // Serving steps pay down the 90ms debt on another thread before wall-clock deadline.
        let payer = Arc::clone(&registry);
        let handle = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(15));
            payer.record_serving_step(device, Duration::from_millis(50));
            payer.record_serving_step(device, Duration::from_millis(50));
        });
        let wait_began = Instant::now();
        registry
            .wait_duty_budget(&[device], &cancel)
            .expect("duty wait must complete once serving pays debt");
        let waited = wait_began.elapsed();
        handle.join().unwrap();
        assert!(
            waited >= Duration::from_millis(10) && waited < Duration::from_millis(75),
            "expected serving paydown wake around 15ms before 90ms deadline, waited {waited:?}"
        );

        // Cancellation wakes an active duty wait immediately.
        registry.record_serving_step(device, Duration::from_millis(5));
        registry.record_sanitizer_step(device, Duration::from_millis(50), 0.10);
        let waiter_reg = Arc::clone(&registry);
        let waiter_cancel = Arc::clone(&cancel);
        let cancel_handle = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(15));
            waiter_cancel.trigger();
            waiter_reg.notify_duty_waiters();
        });
        let cancel_began = Instant::now();
        let err = registry.wait_duty_budget(&[device], &cancel);
        cancel_handle.join().unwrap();
        assert!(err.is_err(), "cancelled duty wait must return error");
        assert!(
            cancel_began.elapsed() < Duration::from_millis(150),
            "cancel must wake duty wait promptly instead of waiting 450ms"
        );

        registry.leave_duty_tracking();
    }

    #[test]
    fn partial_overlap_non_serving_gpus_never_accrue_duty_debt_or_feedback_stall() {
        let registry = Arc::new(SanitizerSlotRegistry::default());
        let cancel = Arc::new(CancelSignal::default());
        let all_devices = [DeviceId(0), DeviceId(1), DeviceId(2), DeviceId(3)];
        registry.enter_duty_tracking();

        // Simulate a partial-overlap `TP2 -> TP4` upgrade: serving runs on GPUs 0..1 with an
        // online `step_slack::Launcher` step actively in flight process-wide, while GPUs 2..3 have
        // no serving worker (direct handoff, no slot events, no `record_serving_step`).
        let launcher = platform::step_slack::Launcher::new();
        let _in_flight = launcher.issue(Some(Instant::now() + Duration::from_secs(5)));

        let began = Instant::now();
        for _step in 0..12 {
            // Overlapping GPUs 0..1 receive serving credit; non-overlapping GPUs 2..3 never do.
            registry.record_serving_step(DeviceId(0), Duration::from_millis(6));
            registry.record_serving_step(DeviceId(1), Duration::from_millis(6));
            // Neither missing hardware events nor direct `record_sanitizer_step` on non-serving
            // GPUs 2..3 may accrue debt from process-wide `any_in_flight()`.
            registry.record_completed_step_duty(DeviceId(2), 0.10);
            registry.record_completed_step_duty(DeviceId(3), 0.10);
            registry.record_sanitizer_step(DeviceId(2), Duration::from_millis(30), 0.10);
            registry.record_sanitizer_step(DeviceId(3), Duration::from_millis(30), 0.10);
            registry
                .wait_duty_budget(&all_devices, &cancel)
                .expect("non-overlapping GPUs must never stall wait_duty_budget");
        }
        assert!(
            began.elapsed() < Duration::from_millis(50),
            "12 partial-overlap steps with zero debt on GPUs 2..3 must complete immediately, took {:?}",
            began.elapsed()
        );

        registry.leave_duty_tracking();
    }

    #[test]
    fn duty_ledger_uses_hardware_gpu_exec_and_ignores_pre_accrual_completions() {
        // Hardware CUDA event `gpu_exec_us` takes precedence over pipelined `device_us` (which
        // includes stream queue delay and any sanitizer inter-step gap); zero `gpu_exec_us` falls
        // back to `device_us` for non-CUDA test runners.
        let pipelined = crate::batch::TimingCounters {
            queued_us: 100,
            device_us: 13_500,
            gpu_exec_us: 6_000,
            copy_us: 0,
            host_us: 200,
        };
        assert_eq!(pipelined.serving_gpu_exec(), Duration::from_millis(6));
        let cpu_runner = crate::batch::TimingCounters {
            device_us: 5_000,
            ..Default::default()
        };
        assert_eq!(cpu_runner.serving_gpu_exec(), Duration::from_millis(5));

        let registry = Arc::new(SanitizerSlotRegistry::default());
        let cancel = Arc::new(CancelSignal::default());
        let device = DeviceId(0);
        registry.enter_duty_tracking();

        // Mark serving active, then accrue 90ms of serving debt (`10ms` sanitizer step at f=0.10).
        let before_accrual = Instant::now();
        registry.record_serving_step_at(device, pipelined.serving_gpu_exec(), before_accrual);
        std::thread::sleep(Duration::from_millis(2));
        registry.record_sanitizer_step(device, Duration::from_millis(10), 0.10);

        // Stale pre-accrual completions (`completed_at <= accrued_at`) must never erase debt even
        // if their host `Job::Resume` arrives after `record_sanitizer_step`.
        for _ in 0..3 {
            registry.record_serving_step_at(device, Duration::from_millis(50), before_accrual);
        }

        // Now pay down on another thread using true hardware `gpu_exec` (`6ms` per step). Seven
        // steps (`42ms`, which would falsely exceed `90ms` if `13.5ms` `device_us` were credited)
        // must NOT wake the waiter; the remaining eight steps (`15 * 6ms = 90ms`) must wake it
        // promptly before the 90ms wall-clock deadline.
        let payer = Arc::clone(&registry);
        let step_gpu_exec = pipelined.serving_gpu_exec();
        let (mid_tx, mid_rx) = std::sync::mpsc::channel();
        let handle = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(10));
            let post_accrual = Instant::now();
            for _ in 0..7 {
                payer.record_serving_step_at(device, step_gpu_exec, post_accrual);
            }
            let _ = mid_tx.send(Instant::now());
            std::thread::sleep(Duration::from_millis(20));
            let later = Instant::now();
            for _ in 0..8 {
                payer.record_serving_step_at(device, step_gpu_exec, later);
            }
        });

        let wait_began = Instant::now();
        registry
            .wait_duty_budget(&[device], &cancel)
            .expect("duty wait must complete once full hardware gpu_exec debt is paid");
        let woke_at = Instant::now();
        let mid_at = mid_rx.recv().expect("midpoint timestamp");
        handle.join().unwrap();

        assert!(
            woke_at >= mid_at + Duration::from_millis(15),
            "duty waiter woke early after only 42ms hardware gpu_exec (elapsed={:?})",
            woke_at.duration_since(wait_began)
        );
        assert!(
            woke_at.duration_since(wait_began) < Duration::from_millis(75),
            "duty waiter should wake on 90ms hardware gpu_exec paydown before 90ms wall deadline, took {:?}",
            woke_at.duration_since(wait_began)
        );

        registry.leave_duty_tracking();
    }
}
