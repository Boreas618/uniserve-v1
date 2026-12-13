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
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};

use platform::driver_gate::{GroupHold, GroupMember, GroupMode};
use platform::{CudaEvent, DeviceId, EventFlags, Stream};
use service::lock;

use crate::error::{Error, Result};
use crate::process::control::host::{LaunchPermit, RemapGate};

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

#[derive(Default)]
struct RegistryState {
    entries: HashMap<(DeviceId, u64), SlotEntry>,
    token_holds: HashMap<u64, TokenHoldState>,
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
/// taking a launch permit and entering a standalone hold), then unconditionally records `E_post` on
/// `l_stream` strictly BEFORE returning `(result, post_event)` so callers can enqueue
/// `H_r.wait_event(&E_post)` only after `cuEventRecord(E_post, L_r)` has completed.
fn run_launch_and_record_post(
    action: SanitizerSlotAction,
    hold: Option<Arc<StepHold>>,
) -> (Result<()>, Option<Arc<CudaEvent>>) {
    let l_stream = action.stream;
    let launch_result = launch_under(
        hold.as_deref(),
        action.gate.as_ref(),
        action.mode,
        action.launch,
    );
    drop(hold);
    let Some(l_stream) = l_stream else {
        return (launch_result, None);
    };
    let post = Arc::new(CudaEvent::new(EventFlags::default()));
    match post.record(&l_stream) {
        Ok(()) => (launch_result, Some(post)),
        Err(error) => {
            let result = match launch_result {
                Ok(()) => Err(Error::from(error)),
                Err(existing) => Err(existing),
            };
            (result, None)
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
            let (launch_result, post) = run_launch_and_record_post(action, hold);
            self.finish_launch(device, token, launch_result, post.clone());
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
    ) {
        let mut state = lock(&self.state);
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
}
