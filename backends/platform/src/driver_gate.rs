//! Process-wide serving-priority synchronization between multi-rank collective submission and
//! driver-syncing CUDA calls, mutual exclusion between stream capture and native planning, and
//! five-rank acyclic lock-order enforcement.
//!
//! Thin OS wrappers (`Mutex` + `Condvar` + `thread_local!`) delegating all gate, priority,
//! wake-up, and lock-order decisions to the Verus-verified
//! [`hlse_core::graph_lease::gate::GroupMutex`] and
//! [`hlse_core::graph_lease::gate::ThreadLockState`] state machines.
//!
//! Lock ordering across the crate is strictly acyclic and verified in `core/src/graph_lease/gate.rs`:
//! `LaunchBarrier (0) < private::lock_device_window(device) (1) < CAPTURE_PLAN_GATE (2) < GRAPH_DRIVER_LOCK (3) < GATE (4) < CUDA driver locks`.
//! Never hold `GATE` across `reclaim::flush()`, `MeasuredWindow`, or any blocking Storage Server
//! RPC that can trigger in-process reclaim.

use std::cell::Cell;
use std::marker::PhantomData;
use std::panic::Location;
use std::sync::{Condvar, Mutex};
use std::time::Instant;

pub use hlse_core::graph_lease::{GateError, GroupMode, LockRank};
use hlse_core::graph_lease::{
    GateInput, GateOutput, GroupMutex, ThreadLockInput, ThreadLockOutput, ThreadLockState,
};
use hlse_core::machine::Machine;

#[inline]
fn gate_ok(gate: &mut GroupMutex, input: GateInput) -> bool {
    gate.take(input);
    match gate.next() {
        Some(GateOutput::Ok(ok)) => ok,
        other => unreachable!("unexpected GroupMutex output {other:?} for {input:?}"),
    }
}

#[inline]
fn gate_notify(gate: &mut GroupMutex, input: GateInput) -> bool {
    gate.take(input);
    match gate.next() {
        Some(GateOutput::Notify(notify)) => notify,
        other => unreachable!("unexpected GroupMutex output {other:?} for {input:?}"),
    }
}

#[inline]
fn lock_unit(ts: &mut ThreadLockState, input: ThreadLockInput) -> Result<(), GateError> {
    ts.take(input);
    match ts.next() {
        Some(ThreadLockOutput::Unit(res)) => res,
        other => unreachable!("unexpected ThreadLockState output {other:?} for {input:?}"),
    }
}

#[inline]
fn lock_flag(ts: &mut ThreadLockState, input: ThreadLockInput) -> Result<bool, GateError> {
    ts.take(input);
    match ts.next() {
        Some(ThreadLockOutput::Flag(res)) => res,
        other => unreachable!("unexpected ThreadLockState output {other:?} for {input:?}"),
    }
}

#[inline]
fn lock_acquired(ts: &mut ThreadLockState, input: ThreadLockInput) -> bool {
    ts.take(input);
    match ts.next() {
        Some(ThreadLockOutput::Acquired(acquired)) => acquired,
        other => unreachable!("unexpected ThreadLockState output {other:?} for {input:?}"),
    }
}

pub use crate::observability::{
    SlowOpSink, SlowOpThresholds, set_slow_op_sink, set_slow_op_thresholds,
};
use crate::{Background, Reclaim};

#[derive(Clone, Copy)]
enum Side {
    A,
    B,
}

#[derive(Clone, Copy)]
struct HolderInfo {
    tag: &'static str,
    loc: &'static Location<'static>,
    since: Instant,
}

struct GateState {
    gate: GroupMutex,
    holders_a: Vec<(u64, HolderInfo)>,
    holders_b: Vec<(u64, HolderInfo)>,
    /// Last holder whose release drained its side to zero while opposite callers were waiting,
    /// paired with the exact duration it held the gate (recorded only on contended drain exits).
    last_release_a: Option<(HolderInfo, u64)>,
    last_release_b: Option<(HolderInfo, u64)>,
    next_token: u64,
}

impl GateState {
    const fn new() -> Self {
        Self {
            gate: GroupMutex::new(),
            holders_a: Vec::new(),
            holders_b: Vec::new(),
            last_release_a: None,
            last_release_b: None,
            next_token: 1,
        }
    }

    fn alloc_token(&mut self) -> u64 {
        let token = self.next_token;
        self.next_token = self.next_token.wrapping_add(1).max(1);
        token
    }

    fn holders_mut(&mut self, side: Side) -> &mut Vec<(u64, HolderInfo)> {
        match side {
            Side::A => &mut self.holders_a,
            Side::B => &mut self.holders_b,
        }
    }

    fn oldest_opposite(&self, side: Side) -> Option<HolderInfo> {
        let slots = match side {
            Side::A => &self.holders_b,
            Side::B => &self.holders_a,
        };
        slots.iter().map(|&(_, info)| info).min_by_key(|i| i.since)
    }

    fn last_release_opposite(&self, side: Side) -> Option<(HolderInfo, u64)> {
        match side {
            Side::A => self.last_release_b,
            Side::B => self.last_release_a,
        }
    }
}

/// Process-wide OS condition-variable wrapper over the verified [`GroupMutex`] state machine.
struct Gate {
    op_a: &'static str,
    op_b: &'static str,
    state: Mutex<GateState>,
    wake: Condvar,
}

impl Gate {
    const fn new(op_a: &'static str, op_b: &'static str) -> Self {
        Self {
            op_a,
            op_b,
            state: Mutex::new(GateState::new()),
            wake: Condvar::new(),
        }
    }

    fn wait_side_a_idle<'a>(
        &self,
        mut state: std::sync::MutexGuard<'a, GateState>,
    ) -> std::sync::MutexGuard<'a, GateState> {
        if state.gate.should_defer_b() {
            let deferred = gate_ok(&mut state.gate, GateInput::BeginDeferB);
            while state.gate.should_defer_b() {
                state = self
                    .wake
                    .wait(state)
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
            }
            if deferred {
                let ended = gate_ok(&mut state.gate, GateInput::EndDeferB);
                debug_assert!(ended);
            }
        }
        state
    }

    fn enter(
        &self,
        side: Side,
        prefer_a: bool,
        tag: &'static str,
        caller: &'static Location<'static>,
        sink: Option<SlowOpSink>,
        threshold_us: u64,
    ) -> u64 {
        let mut state = crate::lock(&self.state);
        if matches!(side, Side::B) && prefer_a {
            state = self.wait_side_a_idle(state);
        }
        let can_enter = |g: &GroupMutex| match side {
            Side::A => g.can_enter_a(),
            Side::B => g.can_enter_b(),
        };
        let (wait_start, blocker, released) = if !can_enter(&state.gate) {
            let start = Instant::now();
            let blocker = state.oldest_opposite(side);
            let waited = match side {
                Side::A => gate_ok(&mut state.gate, GateInput::BeginWaitA),
                Side::B => gate_ok(&mut state.gate, GateInput::BeginWaitB),
            };
            while !can_enter(&state.gate) {
                state = self
                    .wake
                    .wait(state)
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
            }
            let entered = match side {
                Side::A => gate_ok(&mut state.gate, GateInput::FinishEnterA { waited }),
                Side::B => gate_ok(&mut state.gate, GateInput::FinishEnterB { waited }),
            };
            debug_assert!(entered);
            (Some(start), blocker, state.last_release_opposite(side))
        } else {
            let entered = match side {
                Side::A => gate_ok(&mut state.gate, GateInput::FinishEnterA { waited: false }),
                Side::B => gate_ok(&mut state.gate, GateInput::FinishEnterB { waited: false }),
            };
            debug_assert!(entered);
            (None, None, None)
        };
        let acquired = Instant::now();
        let token = state.alloc_token();
        state.holders_mut(side).push((
            token,
            HolderInfo {
                tag,
                loc: caller,
                since: acquired,
            },
        ));
        drop(state);

        if let Some(start) = wait_start {
            let wait_us =
                u64::try_from(acquired.duration_since(start).as_micros()).unwrap_or(u64::MAX);
            if wait_us >= threshold_us {
                let op = match side {
                    Side::A => self.op_a,
                    Side::B => self.op_b,
                };
                record_gate_wait(sink, op, acquired, wait_us, blocker, released, caller);
            }
        }
        token
    }

    fn exit(&self, side: Side, token: u64) {
        let mut state = crate::lock(&self.state);
        let slots = state.holders_mut(side);
        let exited_info = slots
            .iter()
            .position(|&(t, _)| t == token)
            .map(|pos| slots.swap_remove(pos).1);
        let notify = match side {
            Side::A => gate_notify(&mut state.gate, GateInput::ExitA),
            Side::B => gate_notify(&mut state.gate, GateInput::ExitB),
        };
        if notify {
            if let Some(info) = exited_info {
                let held_us = u64::try_from(
                    Instant::now()
                        .saturating_duration_since(info.since)
                        .as_micros(),
                )
                .unwrap_or(u64::MAX);
                match side {
                    Side::A => state.last_release_a = Some((info, held_us)),
                    Side::B => state.last_release_b = Some((info, held_us)),
                }
            }
            self.wake.notify_all();
        }
    }
}

#[cold]
#[inline(never)]
fn record_gate_wait(
    sink: Option<SlowOpSink>,
    op: &'static str,
    acquired: Instant,
    wait_us: u64,
    blocker: Option<HolderInfo>,
    released: Option<(HolderInfo, u64)>,
    caller: &'static Location<'static>,
) {
    let Some(sink) = sink.or_else(crate::observability::sink) else {
        return;
    };
    let holder = match (released, blocker) {
        (Some((info, held_us)), _) => format!(
            "{}@{}:{} (held {held_us}us)",
            info.tag,
            info.loc.file(),
            info.loc.line()
        ),
        (None, Some(info)) => {
            let held_us = u64::try_from(acquired.saturating_duration_since(info.since).as_micros())
                .unwrap_or(u64::MAX);
            format!(
                "{}@{}:{} (held {held_us}us)",
                info.tag,
                info.loc.file(),
                info.loc.line()
            )
        }
        (None, None) => "unknown".to_owned(),
    };
    sink(op, wait_us, &holder, caller);
}

#[cold]
#[inline(never)]
pub(crate) fn snapshot_active_driver_holder() -> String {
    if LOCK_STATE.get().driver_op_depth() > 0 {
        return String::new();
    }
    let now = Instant::now();
    let blocker = GATE
        .state
        .try_lock()
        .ok()
        .and_then(|state| state.oldest_opposite(Side::A));
    match blocker {
        Some(info) => {
            let held_us = u64::try_from(now.saturating_duration_since(info.since).as_micros())
                .unwrap_or(u64::MAX);
            format!(
                "{}@{}:{} (held {held_us}us)",
                info.tag,
                info.loc.file(),
                info.loc.line()
            )
        }
        None => String::new(),
    }
}

/// Returns whether any active Side-B holder currently holds the process-wide `driver_gate` under
/// `tag`, safe under concurrent test threads that may hold other Side-B tags at the same time.
#[cfg(test)]
pub(crate) fn has_active_driver_holder(tag: &str) -> bool {
    let state = crate::lock(&GATE.state);
    state.holders_b.iter().any(|(_, info)| info.tag == tag)
}

static GATE: Gate = Gate::new("collective_submit", "driver_op");
static CAPTURE_PLAN_GATE: Gate = Gate::new("capture", "plan");

/// Process-wide leaf serializer for GPU-wide TLB/MMU-shootdown VMM driver calls (`cuMemUnmap`,
/// `cuMemSetAccess`) at Verus-verified `LockRank::GraphDriver` (rank 3, strictly below `GATE`
/// rank 4). Serializing concurrent per-GPU VMM calls prevents N threads from piling N× driver MMU
/// locks into `GATE Side B` simultaneously and lets foreground `collective_submit` preempt between
/// every individual VMM segment. `cuMemImportFromShareableHandle` intentionally stays on
/// `enter_driver_op` so multi-GPU zero-copy segment imports remain parallel across GPUs.
static VMM_DRIVER_LOCK: Mutex<()> = Mutex::new(());

thread_local! {
    static LOCK_STATE: Cell<ThreadLockState> = const { Cell::new(ThreadLockState::new()) };
}

/// Unwind-safe holder for the Tier 1 Side B token while [`GroupHold::try_acquire`] acquires
/// Tier 2 Side A for [`GroupMode::Eager`].
struct PendingPlanToken(Option<u64>);

impl Drop for PendingPlanToken {
    fn drop(&mut self) {
        if let Some(tok) = self.0.take() {
            CAPTURE_PLAN_GATE.exit(Side::B, tok);
        }
    }
}

/// Non-Copy, cross-thread RAII token representing locks held jointly by a collective thread group.
///
/// - [`GroupMode::GraphSubmit`]: holds Tier 2 Side A (`GATE`).
/// - [`GroupMode::Eager`]: holds Tier 1 Side B (`CAPTURE_PLAN_GATE`) and Tier 2 Side A (`GATE`).
///
/// Acquired by the last thread arriving at the collective rendezvous and dropped by the last
/// finishing thread, releasing the held gates in strict reverse lock order (`GATE` then
/// `CAPTURE_PLAN_GATE`). Every participating thread records its participation via
/// [`GroupHold::join`] (or [`GroupHold::enter`] for single-thread / re-entrant scopes).
#[derive(Debug)]
pub struct GroupHold {
    mode: GroupMode,
    plan_token: Option<u64>,
    submit_token: u64,
}

impl GroupHold {
    /// Attempts to acquire a new [`GroupHold`] in `mode`, validating the calling thread's lock
    /// order before blocking on any gate.
    #[track_caller]
    pub fn try_acquire(mode: GroupMode) -> Result<Self, GateError> {
        let caller = Location::caller();
        LOCK_STATE.get().check_acquire_group(mode)?;
        let threshold = crate::observability::gate_wait_threshold_us();
        let mut pending_plan = match mode {
            GroupMode::GraphSubmit => PendingPlanToken(None),
            GroupMode::Eager => PendingPlanToken(Some(CAPTURE_PLAN_GATE.enter(
                Side::B,
                false,
                "group_eager",
                caller,
                None,
                threshold,
            ))),
        };
        let tag = match mode {
            GroupMode::GraphSubmit => "group_graph_submit",
            GroupMode::Eager => "group_eager",
        };
        let submit_token = GATE.enter(Side::A, false, tag, caller, None, threshold);
        Ok(Self {
            mode,
            plan_token: pending_plan.0.take(),
            submit_token,
        })
    }

    /// Acquires a new [`GroupHold`] in `mode`, panicking on lock-order violation.
    #[track_caller]
    pub fn acquire(mode: GroupMode) -> Self {
        Self::try_acquire(mode).unwrap_or_else(|err| {
            panic!("group hold acquire ({mode:?}) violated lock order: {err:?}")
        })
    }

    /// Returns the mode of this group hold.
    pub const fn mode(&self) -> GroupMode {
        self.mode
    }

    /// Records the calling thread's participation in this live [`GroupHold`] in its
    /// [`ThreadLockState`]. Returns a `!Send` RAII [`GroupMember`] that clears participation on
    /// drop.
    pub fn try_join(&self) -> Result<GroupMember, GateError> {
        let mut ts = LOCK_STATE.get();
        let _outer = lock_flag(&mut ts, ThreadLockInput::JoinGroup(self.mode))?;
        LOCK_STATE.set(ts);
        Ok(GroupMember {
            mode: self.mode,
            hold: None,
            _not_send: PhantomData,
        })
    }

    /// Records the calling thread's participation in this live [`GroupHold`], panicking on
    /// lock-order or mode-compatibility violation.
    pub fn join(&self) -> GroupMember {
        self.try_join().unwrap_or_else(|err| {
            panic!(
                "group hold join ({:?}) violated lock order: {err:?}",
                self.mode
            )
        })
    }

    /// Enters a single-thread (or nested re-entrant) group scope for `mode`.
    ///
    /// On outermost entry, acquires a [`GroupHold`] and records participation in the calling
    /// thread's [`ThreadLockState`]. When the calling thread already participates in `mode`,
    /// increments participation depth without re-acquiring global gates.
    #[track_caller]
    pub fn try_enter(mode: GroupMode) -> Result<GroupMember, GateError> {
        if LOCK_STATE.get().in_group(mode) {
            let mut ts = LOCK_STATE.get();
            let _outer = lock_flag(&mut ts, ThreadLockInput::JoinGroup(mode))?;
            LOCK_STATE.set(ts);
            return Ok(GroupMember {
                mode,
                hold: None,
                _not_send: PhantomData,
            });
        }
        let hold = Self::try_acquire(mode)?;
        let mut ts = LOCK_STATE.get();
        let _outer = lock_flag(&mut ts, ThreadLockInput::JoinGroup(mode))?;
        LOCK_STATE.set(ts);
        Ok(GroupMember {
            mode,
            hold: Some(hold),
            _not_send: PhantomData,
        })
    }

    /// Enters a single-thread (or nested re-entrant) group scope for `mode`, panicking on
    /// lock-order violation.
    #[track_caller]
    pub fn enter(mode: GroupMode) -> GroupMember {
        Self::try_enter(mode).unwrap_or_else(|err| {
            panic!("group hold enter ({mode:?}) violated lock order: {err:?}")
        })
    }
}

impl Drop for GroupHold {
    fn drop(&mut self) {
        GATE.exit(Side::A, self.submit_token);
        if let Some(plan_token) = self.plan_token.take() {
            CAPTURE_PLAN_GATE.exit(Side::B, plan_token);
        }
    }
}

/// `!Send` / `!Sync` RAII guard recording one thread's active participation in a [`GroupHold`].
///
/// Clears participation from the thread's [`ThreadLockState`] on drop strictly before releasing
/// any owned solo [`GroupHold`].
pub struct GroupMember {
    mode: GroupMode,
    hold: Option<GroupHold>,
    _not_send: PhantomData<*const ()>,
}

impl GroupMember {
    /// Returns the mode of the enclosing group hold.
    pub const fn mode(&self) -> GroupMode {
        self.mode
    }
}

impl Drop for GroupMember {
    fn drop(&mut self) {
        let mut ts = LOCK_STATE.get();
        let left = lock_flag(&mut ts, ThreadLockInput::LeaveGroup(self.mode));
        debug_assert!(left.is_ok());
        LOCK_STATE.set(ts);
        drop(self.hold.take());
    }
}

mod sealed {
    pub trait GateKind {
        fn exit(token: Option<u64>);
    }
}

/// Sealed compile-time marker for the lock rank and gate side proven by a [`GateGuard`].
pub trait GateKind: sealed::GateKind {}
impl<K: sealed::GateKind> GateKind for K {}

/// Compile-time marker proving rank 1 (`DeviceWindow`) is held on this thread.
pub struct DeviceWindow(());
/// Compile-time marker proving rank 2 Side A (`CAPTURE_PLAN_GATE`, stream capture) is held on
/// this thread (requires `&Background`).
pub struct Capture(());
/// Compile-time marker proving rank 2 Side B (`CAPTURE_PLAN_GATE`, planning/library load) is held
/// on this thread.
pub struct Plan(());
/// Compile-time marker proving rank 3 (`GRAPH_DRIVER_LOCK`) is held on this thread (requires
/// `&Reclaim`).
pub struct GraphDriver(());
/// Compile-time marker proving rank 4 Side B (`GATE`, driver-syncing op) is held on this thread
/// (requires `&Reclaim` or an active [`Capture`]).
pub struct DriverOp(());
/// Compile-time marker proving rank 4 Side A (`GATE`, solo `GraphExec::launch`) is held on this
/// thread.
pub struct GraphLaunch(());

impl sealed::GateKind for DeviceWindow {
    fn exit(_token: Option<u64>) {
        let mut ts = LOCK_STATE.get();
        let exited = lock_unit(&mut ts, ThreadLockInput::ExitDeviceWindow);
        debug_assert!(exited.is_ok());
        LOCK_STATE.set(ts);
    }
}

impl sealed::GateKind for Capture {
    fn exit(token: Option<u64>) {
        let mut ts = LOCK_STATE.get();
        let release = lock_flag(&mut ts, ThreadLockInput::ExitCapture);
        debug_assert!(release.is_ok());
        LOCK_STATE.set(ts);
        if release == Ok(true)
            && let Some(tok) = token
        {
            CAPTURE_PLAN_GATE.exit(Side::A, tok);
        }
    }
}

impl sealed::GateKind for Plan {
    fn exit(token: Option<u64>) {
        let mut ts = LOCK_STATE.get();
        let release = lock_flag(&mut ts, ThreadLockInput::ExitPlan);
        debug_assert!(release.is_ok());
        LOCK_STATE.set(ts);
        if release == Ok(true)
            && let Some(tok) = token
        {
            CAPTURE_PLAN_GATE.exit(Side::B, tok);
        }
    }
}

impl sealed::GateKind for GraphDriver {
    fn exit(_token: Option<u64>) {
        let mut ts = LOCK_STATE.get();
        let exited = lock_unit(&mut ts, ThreadLockInput::ExitGraphDriver);
        debug_assert!(exited.is_ok());
        LOCK_STATE.set(ts);
    }
}

impl sealed::GateKind for DriverOp {
    fn exit(token: Option<u64>) {
        let mut ts = LOCK_STATE.get();
        let release = lock_flag(&mut ts, ThreadLockInput::ExitDriverOp);
        debug_assert!(release.is_ok());
        LOCK_STATE.set(ts);
        if release == Ok(true)
            && let Some(tok) = token
        {
            GATE.exit(Side::B, tok);
        }
    }
}

impl sealed::GateKind for GraphLaunch {
    fn exit(token: Option<u64>) {
        if let Some(tok) = token {
            let mut ts = LOCK_STATE.get();
            let exited = lock_unit(&mut ts, ThreadLockInput::ExitGraphLaunch);
            debug_assert!(exited.is_ok());
            LOCK_STATE.set(ts);
            GATE.exit(Side::A, tok);
        }
    }
}

/// `!Send` / `!Sync` RAII guard tracking one single-thread lock entry of kind `K` in
/// [`ThreadLockState`] and releasing the backing gate on outermost drop.
///
/// The phantom marker `K` distinguishes gate capabilities at compile time so a capture guard
/// cannot satisfy a driver-op requirement (or vice versa), and guards cannot cross thread
/// boundaries:
///
/// ```compile_fail,E0277
/// fn require_send<T: Send>() {}
/// require_send::<platform::driver_gate::DriverOpGuard>();
/// ```
///
/// ```compile_fail,E0277
/// fn require_sync<T: Sync>() {}
/// require_sync::<platform::driver_gate::CaptureGuard>();
/// ```
///
/// ```compile_fail,E0308
/// fn needs_driver_op(_: &platform::driver_gate::DriverOpGuard) {}
/// fn reject_capture(cap: &platform::driver_gate::CaptureGuard) {
///     needs_driver_op(cap);
/// }
/// ```
pub struct GateGuard<K: GateKind> {
    token: Option<u64>,
    /// The timing of a driver call that [`crate::step_slack`] admitted, ended when the call
    /// leaves the gate.
    admitted: Option<crate::step_slack::Admitted>,
    _kind: PhantomData<K>,
    _not_send: PhantomData<*const ()>,
}

/// Typed RAII proof that `GATE Side B` (rank 4, driver-syncing op) is held on this thread.
pub type DriverOpGuard = GateGuard<DriverOp>;
/// Typed RAII proof that `CAPTURE_PLAN_GATE Side A` (rank 2, stream capture) is held on this thread.
pub type CaptureGuard = GateGuard<Capture>;
/// Typed RAII proof that `CAPTURE_PLAN_GATE Side B` (rank 2, planning/library load) is held.
pub(crate) type PlanGuard = GateGuard<Plan>;
/// Typed RAII proof that `GRAPH_DRIVER_LOCK` (rank 3) is held on this thread.
pub(crate) type GraphDriverGuard = GateGuard<GraphDriver>;
/// Typed RAII proof that `DeviceWindow` (rank 1) is held on this thread.
pub(crate) type DeviceWindowGuard = GateGuard<DeviceWindow>;
/// Typed RAII proof that `GATE Side A` (rank 4, solo `GraphExec::launch`) is held on this thread.
pub(crate) type GraphLaunchGuard = GateGuard<GraphLaunch>;

impl<K: GateKind> GateGuard<K> {
    fn new(token: Option<u64>, admitted: Option<crate::step_slack::Admitted>) -> Self {
        Self {
            token,
            admitted,
            _kind: PhantomData,
            _not_send: PhantomData,
        }
    }
}

impl<K: GateKind> Drop for GateGuard<K> {
    fn drop(&mut self) {
        K::exit(self.token.take());
        if let Some(admitted) = self.admitted.take() {
            admitted.left();
        }
    }
}

/// Validates that the calling thread holds no locks before entering `LaunchBarrier` (rank 0).
pub fn check_enter_launch_barrier() -> Result<(), GateError> {
    LOCK_STATE.get().check_enter_launch_barrier()
}

/// Validates lock rank 1 (`DeviceWindow`) before running `acquire`, then records the held window
/// in [`ThreadLockState`] until the returned [`GateGuard`] drops. A device's window measures its
/// memory around driver calls, so only external background work enters one ([`Background`]):
/// `cuda-reclaim` and per-device park lanes are refused immediately with
/// [`GateError::LockOrderViolation`] because `MeasuredWindow` holds `DeviceWindow` across
/// `reclaim::flush()`.
pub(crate) fn try_enter_device_window<T>(
    _background: &Background,
    acquire: impl FnOnce() -> T,
) -> Result<(T, DeviceWindowGuard), GateError> {
    if crate::reclaim::on_reclaimer() || crate::reclaim::on_park_reclaimer() {
        return Err(GateError::LockOrderViolation);
    }
    let mut ts = LOCK_STATE.get();
    lock_unit(&mut ts, ThreadLockInput::EnterDeviceWindow)?;
    let value = acquire();
    LOCK_STATE.set(ts);
    Ok((value, GateGuard::new(None, None)))
}

/// Validates lock rank 1 (`DeviceWindow`) before running `acquire`, panicking on lock-order
/// violation.
#[track_caller]
pub(crate) fn enter_device_window<T>(
    background: &Background,
    acquire: impl FnOnce() -> T,
) -> (T, DeviceWindowGuard) {
    try_enter_device_window(background, acquire)
        .unwrap_or_else(|err| panic!("device window entry violated lock order: {err:?}"))
}

/// Validates lock rank 3 (`GraphDriver`) before running `acquire`, then records the held lock in
/// [`ThreadLockState`] until the returned [`GraphDriverGuard`] drops.
pub(crate) fn try_enter_graph_driver<T>(
    _reclaim: &Reclaim,
    acquire: impl FnOnce() -> T,
) -> Result<(T, GraphDriverGuard), GateError> {
    let mut ts = LOCK_STATE.get();
    lock_unit(&mut ts, ThreadLockInput::EnterGraphDriver)?;
    let value = acquire();
    LOCK_STATE.set(ts);
    Ok((value, GateGuard::new(None, None)))
}

/// Validates lock rank 3 (`GraphDriver`) before running `acquire`, panicking on lock-order
/// violation.
#[track_caller]
pub(crate) fn enter_graph_driver<T>(
    reclaim: &Reclaim,
    acquire: impl FnOnce() -> T,
) -> (T, GraphDriverGuard) {
    try_enter_graph_driver(reclaim, acquire)
        .unwrap_or_else(|err| panic!("graph driver lock entry violated lock order: {err:?}"))
}

/// Attempts to enter stream capture (Tier 1 Side A, re-entrant on the same thread; mutually
/// exclusive with planning and eager group holds). A capture ends in a graph that is instantiated
/// before it replays, so only background work captures ([`Background`]).
///
/// When `background` yields to online steps ([`crate::Admission::Slack`]), an outermost capture
/// awaits step slack strictly before acquiring `CAPTURE_PLAN_GATE` (holding no locks during the
/// wait, preserving the five-rank acyclic lock order verified in `core/src/graph_lease/gate.rs`).
#[track_caller]
pub fn try_enter_capture(background: &Background) -> Result<CaptureGuard, GateError> {
    let caller = Location::caller();
    let mut probe = LOCK_STATE.get();
    let outer = lock_flag(&mut probe, ThreadLockInput::EnterCapture)?;
    let site = if outer {
        await_step_slack_at(background, caller)
    } else {
        None
    };
    let mut ts = LOCK_STATE.get();
    let outer = lock_flag(&mut ts, ThreadLockInput::EnterCapture)?;
    let token = outer.then(|| {
        CAPTURE_PLAN_GATE.enter(
            Side::A,
            false,
            "capture",
            caller,
            None,
            crate::observability::gate_wait_threshold_us(),
        )
    });
    LOCK_STATE.set(ts);
    let admitted = site.map(crate::step_slack::entered);
    Ok(GateGuard::new(token, admitted))
}

/// Enters stream capture (re-entrant on the same thread; mutually exclusive with planning).
#[track_caller]
pub fn enter_capture(background: &Background) -> CaptureGuard {
    try_enter_capture(background)
        .unwrap_or_else(|err| panic!("stream capture violated lock order: {err:?}"))
}

/// Attempts to enter planning / library load (Tier 1 Side B, re-entrant on the same thread).
#[track_caller]
pub fn try_enter_plan(tag: &'static str) -> Result<PlanGuard, GateError> {
    let caller = Location::caller();
    let mut ts = LOCK_STATE.get();
    let outer = lock_flag(&mut ts, ThreadLockInput::EnterPlan)?;
    let token = outer.then(|| {
        CAPTURE_PLAN_GATE.enter(
            Side::B,
            false,
            tag,
            caller,
            None,
            crate::observability::gate_wait_threshold_us(),
        )
    });
    LOCK_STATE.set(ts);
    Ok(GateGuard::new(token, None))
}

#[track_caller]
pub fn enter_plan(tag: &'static str) -> PlanGuard {
    try_enter_plan(tag)
        .unwrap_or_else(|err| panic!("planning/library op `{tag}` violated lock order: {err:?}"))
}

/// Whether the calling thread currently holds an active [`CaptureGuard`] (`CAPTURE_PLAN_GATE`
/// Side A).
pub fn in_capture() -> bool {
    LOCK_STATE.get().in_capture()
}

/// Whether the calling thread is currently participating in a [`GroupHold`] of `mode`.
pub fn in_group(mode: GroupMode) -> bool {
    LOCK_STATE.get().in_group(mode)
}

/// Runs a native host-side planning callback under capture/plan mutual exclusion, deferring once
/// to active collective submissions without holding `enter_driver_op` across the callback.
///
/// Inside an active [`GroupMode::Eager`] group hold, the enclosing group already holds
/// `CAPTURE_PLAN_GATE (Side B)` and `GATE (Side A)`, so `call` runs directly without re-entering
/// or self-blocking.
#[track_caller]
pub fn run_plan_gated<T>(has_scratch: bool, call: impl FnOnce() -> T) -> T {
    if !LOCK_STATE.get().needs_plan_gate_for_run_plan(has_scratch) {
        return call();
    }
    let _plan_gate = enter_plan("ops_plan");
    if let Err(err) = LOCK_STATE.get().check_defer_side_a_idle() {
        panic!("run_plan_gated violated lock order: {err:?}");
    }
    let state = crate::lock(&GATE.state);
    drop(GATE.wait_side_a_idle(state));
    call()
}

/// Attempts to enter a driver-syncing CUDA call (Tier 2 Side B, re-entrant; yields priority to
/// collective submission). Immediately returns `Err(GateError::DriverOpWhileSubmit)` if this
/// thread holds a graph-launch guard or participates in any [`GroupHold`].
///
/// Only background or deferred-release work makes such a call ([`Background`] / [`Reclaim`]).
/// When the caller's capability yields to online steps ([`crate::Admission::Slack`]), the
/// outermost entry first waits for the slack of the online steps in flight, for a time
/// [`crate::step_slack`]'s rule bounds.
#[track_caller]
pub fn try_enter_driver_op(
    reclaim: &Reclaim,
    tag: &'static str,
) -> Result<DriverOpGuard, GateError> {
    let caller = Location::caller();
    let site = await_step_slack_at(reclaim, caller);
    try_enter_driver_op_at(tag, caller, site)
}

/// Enters a driver-syncing CUDA call (re-entrant; yields priority to collective submission).
#[track_caller]
pub fn enter_driver_op(reclaim: &Reclaim, tag: &'static str) -> DriverOpGuard {
    try_enter_driver_op(reclaim, tag)
        .unwrap_or_else(|err| panic!("driver-op `{tag}` violated lock order: {err:?}"))
}

/// RAII guard for a single heavy VMM driver call serialized at `LockRank::GraphDriver` (rank 3)
/// outside `GATE` (rank 4).
///
/// Field declaration drop order releases `driver_op` (`GATE Side B`) strictly before `_lock`
/// (`VMM_DRIVER_LOCK`) and `_rank`, so any waiting foreground `collective_submit` (Side A) always
/// preempts between individual segments before the next background VMM thread enters.
pub(crate) struct SerializedDriverOpGuard {
    driver_op: DriverOpGuard,
    _lock: Option<std::sync::MutexGuard<'static, ()>>,
    _rank: Option<GraphDriverGuard>,
}

impl std::ops::Deref for SerializedDriverOpGuard {
    type Target = DriverOpGuard;

    fn deref(&self) -> &Self::Target {
        &self.driver_op
    }
}

/// Serializes a GPU-wide TLB/MMU-shootdown VMM driver call (`cuMemUnmap`, `cuMemSetAccess`) one
/// at a time across background/reclaim threads so N GPUs never stack N× driver MMU locks on
/// `GATE Side B`, waiting for a fresh [`crate::step_slack`] window per serialized call.
#[track_caller]
pub(crate) fn enter_serialized_driver_op(
    reclaim: &Reclaim,
    tag: &'static str,
) -> SerializedDriverOpGuard {
    let caller = Location::caller();
    let (lock, rank) = if LOCK_STATE.get().driver_op_depth() > 0 {
        (None, None)
    } else {
        match try_enter_graph_driver(reclaim, || crate::lock(&VMM_DRIVER_LOCK)) {
            Ok((lock, rank)) => (Some(lock), Some(rank)),
            Err(_) => (None, None),
        }
    };
    let site = await_step_slack_at(reclaim, caller);
    let driver_op = try_enter_driver_op_at(tag, caller, site)
        .unwrap_or_else(|err| panic!("driver-op `{tag}` violated lock order: {err:?}"));
    SerializedDriverOpGuard {
        driver_op,
        _lock: lock,
        _rank: rank,
    }
}

/// Acquires `GATE Side B` (rank 4, re-entrant; yields priority to foreground collective submits)
/// strictly on behalf of an NCCL communicator call recorded inside an active stream capture.
///
/// Serializes background capture calls touching `ncclComm_t` (`Group::beside()` / `Communicator`)
/// against concurrent foreground `GroupMode::GraphSubmit` (`StepExecution::GraphLaunch`) and solo
/// `GraphExec::launch` (`GATE Side A`). Lock order `CapturePlan (2) < DriverGate (4)` is strictly
/// acyclic and verified in [`hlse_core::graph_lease::gate::ThreadLockState::inv`].
///
/// Refuses immediately with [`GateError::LockOrderViolation`] if this thread does not hold an
/// active [`CaptureGuard`] (which itself requires [`Background`]).
#[track_caller]
pub fn try_enter_capture_nccl(tag: &'static str) -> Result<DriverOpGuard, GateError> {
    if !LOCK_STATE.get().in_capture() {
        return Err(GateError::LockOrderViolation);
    }
    try_enter_driver_op_at(tag, Location::caller(), None)
}

/// Waits for the slack of online steps on behalf of the driver call the calling thread makes
/// next ([`crate::step_slack`]), and returns what [`enter_driver_op_admitted`] times the call by.
///
/// A caller that serializes its driver calls under a lock of its own waits here *before* it
/// takes that lock, so a thread that waits for slack never keeps another thread's call out.
#[track_caller]
pub(crate) fn await_step_slack(reclaim: &Reclaim) -> Option<crate::step_slack::AdmittedSite> {
    await_step_slack_at(reclaim, Location::caller())
}

fn await_step_slack_at(
    reclaim: &Reclaim,
    caller: &'static Location<'static>,
) -> Option<crate::step_slack::AdmittedSite> {
    // A call nested in another holds the gate already: only the outermost one is admitted.
    if LOCK_STATE.get().driver_op_depth() > 0 {
        return None;
    }
    crate::step_slack::admit(reclaim.slack(), caller)
}

/// Enters the driver-syncing CUDA call [`await_step_slack`] returned `site` for.
#[track_caller]
pub(crate) fn enter_driver_op_admitted(
    _reclaim: &Reclaim,
    tag: &'static str,
    site: Option<crate::step_slack::AdmittedSite>,
) -> DriverOpGuard {
    try_enter_driver_op_at(tag, Location::caller(), site)
        .unwrap_or_else(|err| panic!("driver-op `{tag}` violated lock order: {err:?}"))
}

fn try_enter_driver_op_at(
    tag: &'static str,
    caller: &'static Location<'static>,
    site: Option<crate::step_slack::AdmittedSite>,
) -> Result<DriverOpGuard, GateError> {
    let mut ts = LOCK_STATE.get();
    let outer = lock_flag(&mut ts, ThreadLockInput::EnterDriverOp)?;
    let token = outer.then(|| GATE.enter(Side::B, true, tag, caller, None, u64::MAX));
    // The call is timed from its entry into the gate: the time a launch may wait for it.
    let admitted = site.filter(|_| outer).map(crate::step_slack::entered);
    LOCK_STATE.set(ts);

    Ok(GateGuard::new(token, admitted))
}

/// Enters a CUDA graph launch, acquiring Tier 2 Side A only when [`ThreadLockState`] reports that
/// no enclosing [`GroupHold`], capture, driver op, or outer launch already covers this thread.
#[track_caller]
pub(crate) fn enter_graph_launch() -> GraphLaunchGuard {
    let mut ts = LOCK_STATE.get();
    let token = if lock_acquired(&mut ts, ThreadLockInput::EnterGraphLaunch) {
        let tok = GATE.enter(
            Side::A,
            false,
            "graph_launch",
            Location::caller(),
            None,
            crate::observability::gate_wait_threshold_us(),
        );
        LOCK_STATE.set(ts);
        Some(tok)
    } else {
        None
    };
    GateGuard::new(token, None)
}

#[cfg(test)]
mod tests {
    use std::panic::Location;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::thread;
    use std::time::{Duration, Instant};

    use super::{Gate, GateError, GroupHold, GroupMode, Side};

    fn test_gate() -> Gate {
        Gate::new("collective_submit", "driver_op")
    }

    #[test]
    fn collective_submit_and_driver_ops_are_strictly_mutually_exclusive() {
        let gate = Arc::new(test_gate());
        let active_submits = Arc::new(AtomicUsize::new(0));
        let active_drivers = Arc::new(AtomicUsize::new(0));
        let overlap_detected = Arc::new(AtomicBool::new(false));

        let mut handles = Vec::new();
        for _ in 0..4 {
            let gate = Arc::clone(&gate);
            let active_submits = Arc::clone(&active_submits);
            let active_drivers = Arc::clone(&active_drivers);
            let overlap_detected = Arc::clone(&overlap_detected);
            handles.push(thread::spawn(move || {
                for _ in 0..300 {
                    let tok = gate.enter(Side::A, false, "a", Location::caller(), None, u64::MAX);
                    active_submits.fetch_add(1, Ordering::AcqRel);
                    if active_drivers.load(Ordering::Acquire) > 0 {
                        overlap_detected.store(true, Ordering::Release);
                    }
                    active_submits.fetch_sub(1, Ordering::AcqRel);
                    gate.exit(Side::A, tok);
                }
            }));
        }

        for _ in 0..4 {
            let gate = Arc::clone(&gate);
            let active_submits = Arc::clone(&active_submits);
            let active_drivers = Arc::clone(&active_drivers);
            let overlap_detected = Arc::clone(&overlap_detected);
            handles.push(thread::spawn(move || {
                for _ in 0..300 {
                    let tok = gate.enter(Side::B, true, "b", Location::caller(), None, u64::MAX);
                    active_drivers.fetch_add(1, Ordering::AcqRel);
                    if active_submits.load(Ordering::Acquire) > 0 {
                        overlap_detected.store(true, Ordering::Release);
                    }
                    active_drivers.fetch_sub(1, Ordering::AcqRel);
                    gate.exit(Side::B, tok);
                }
            }));
        }

        for h in handles {
            h.join().expect("worker completed cleanly");
        }
        assert!(
            !overlap_detected.load(Ordering::Acquire),
            "collective submit and driver op overlapped"
        );
    }

    #[test]
    fn prefer_a_driver_op_never_blocks_waiting_collective_submit() {
        let gate = Arc::new(test_gate());
        let (b_entered_tx, b_entered_rx) = std::sync::mpsc::sync_channel(1);
        let (b_release_tx, b_release_rx) = std::sync::mpsc::sync_channel(1);

        let g1 = Arc::clone(&gate);
        let t1 = thread::spawn(move || {
            let tok = g1.enter(Side::B, true, "first", Location::caller(), None, u64::MAX);
            b_entered_tx.send(()).unwrap();
            b_release_rx.recv().unwrap();
            g1.exit(Side::B, tok);
        });
        b_entered_rx.recv().unwrap();

        let a_ran = Arc::new(AtomicBool::new(false));
        let a_ran_c = Arc::clone(&a_ran);
        let g2 = Arc::clone(&gate);
        let t2 = thread::spawn(move || {
            let tok = g2.enter(Side::A, false, "submit", Location::caller(), None, u64::MAX);
            a_ran_c.store(true, Ordering::Release);
            g2.exit(Side::A, tok);
        });

        let deadline = Instant::now() + Duration::from_secs(2);
        while crate::lock(&gate.state).gate.waiters_a() == 0 {
            assert!(Instant::now() < deadline, "side A waiter did not register");
            std::hint::spin_loop();
        }

        let b2_jumped = Arc::new(AtomicBool::new(false));
        let b2_jumped_c = Arc::clone(&b2_jumped);
        let a_obs = Arc::clone(&a_ran);
        let g3 = Arc::clone(&gate);
        let t3 = thread::spawn(move || {
            let tok = g3.enter(Side::B, true, "late", Location::caller(), None, u64::MAX);
            if !a_obs.load(Ordering::Acquire) {
                b2_jumped_c.store(true, Ordering::Release);
            }
            g3.exit(Side::B, tok);
        });

        let deadline = Instant::now() + Duration::from_secs(2);
        while crate::lock(&gate.state).gate.deferred_b() == 0 {
            assert!(Instant::now() < deadline, "deferred side B did not park");
            std::hint::spin_loop();
        }
        assert_eq!(crate::lock(&gate.state).gate.waiters_b(), 0);

        b_release_tx.send(()).unwrap();
        t1.join().unwrap();
        t2.join().unwrap();
        t3.join().unwrap();
        assert!(!b2_jumped.load(Ordering::Acquire));
    }

    #[test]
    fn reentrant_guards_and_lock_order_are_enforced() {
        crate::background::run(crate::Admission::Immediate, |background| {
            let outer = super::enter_driver_op(background, "test");
            let inner = super::enter_driver_op(background, "test");
            drop(inner);
            drop(outer);

            assert!(!super::in_capture());
            {
                let outer = super::enter_capture(background);
                assert!(super::in_capture());
                let inner = super::enter_capture(background);
                drop(inner);
                assert!(super::in_capture());
                drop(outer);
            }
            assert!(!super::in_capture());

            // Lock-order violations fail immediately with structured errors.
            {
                let _driver = super::enter_driver_op(background, "outer_op");
                assert_eq!(
                    super::try_enter_plan("illegal_inner_plan").err(),
                    Some(GateError::LockOrderViolation)
                );
                assert_eq!(
                    super::try_enter_device_window(background, || ()).err(),
                    Some(GateError::LockOrderViolation)
                );
                assert_eq!(
                    super::try_enter_graph_driver(background, || ()).err(),
                    Some(GateError::LockOrderViolation)
                );
                assert_eq!(
                    GroupHold::try_acquire(GroupMode::GraphSubmit).err(),
                    Some(GateError::SubmitWhileDriverOp)
                );
            }

            // Valid five-rank order: DeviceWindow (1) -> Plan (2) -> GraphDriver (3) -> DriverOp (4).
            {
                let ((), _win) = super::enter_device_window(background, || ());
                assert_eq!(
                    super::try_enter_device_window(background, || ()).err(),
                    Some(GateError::LockOrderViolation)
                );
                let _plan = super::enter_plan("recovery_plan");
                let ((), _graph_drv) = super::enter_graph_driver(background, || ());
                assert_eq!(
                    super::try_enter_graph_driver(background, || ()).err(),
                    Some(GateError::LockOrderViolation)
                );
                let _driver = super::enter_driver_op(background, "recovery_op");
            }
        })
    }

    #[test]
    fn serving_wait_on_driver_op_records_holder_tag_and_caller() {
        static CAPTURED: std::sync::Mutex<Vec<(&'static str, u64, String, String)>> =
            std::sync::Mutex::new(Vec::new());

        fn capture_sink(op: &'static str, wall_us: u64, holder: &str, caller: &Location<'static>) {
            crate::lock(&CAPTURED).push((
                op,
                wall_us,
                holder.to_owned(),
                format!("{}:{}", caller.file(), caller.line()),
            ));
        }

        crate::lock(&CAPTURED).clear();
        let gate = Arc::new(test_gate());
        let (entered_tx, entered_rx) = std::sync::mpsc::sync_channel(1);
        let (release_tx, release_rx) = std::sync::mpsc::sync_channel(1);

        let g1 = Arc::clone(&gate);
        let holder = thread::spawn(move || {
            let tok = g1.enter(
                Side::B,
                true,
                "cuMemHostAlloc",
                Location::caller(),
                None,
                u64::MAX,
            );
            entered_tx.send(()).unwrap();
            release_rx.recv().unwrap();
            g1.exit(Side::B, tok);
        });
        entered_rx.recv().unwrap();

        let g2 = Arc::clone(&gate);
        let waiter = thread::spawn(move || {
            let tok = g2.enter(
                Side::A,
                false,
                "collective_submit",
                Location::caller(),
                Some(capture_sink),
                0,
            );
            g2.exit(Side::A, tok);
        });

        let deadline = Instant::now() + Duration::from_secs(2);
        while crate::lock(&gate.state).gate.waiters_a() == 0 {
            assert!(Instant::now() < deadline, "waiter did not register");
            std::hint::spin_loop();
        }
        release_tx.send(()).unwrap();

        holder.join().unwrap();
        waiter.join().unwrap();

        let events = crate::lock(&CAPTURED);
        assert_eq!(events.len(), 1);
        assert_eq!(events[0].0, "collective_submit");
        assert!(events[0].2.starts_with("cuMemHostAlloc@"));
        assert!(events[0].3.contains("driver_gate.rs:"));
    }

    #[test]
    fn group_eager_allows_nested_run_plan_and_excludes_capture_and_driver_ops() {
        crate::background::run(crate::Admission::Immediate, |background| {
            assert!(!super::in_group(GroupMode::Eager));
            {
                let _member = GroupHold::enter(GroupMode::Eager);
                assert!(super::in_group(GroupMode::Eager));
                // Nested re-entrant eager entry and internal `run_plan_gated` calls run without
                // self-deadlocking on `CAPTURE_PLAN_GATE` or `GATE::wait_side_a_idle`.
                let _nested = GroupHold::enter(GroupMode::Eager);
                assert_eq!(super::run_plan_gated(false, || 7usize), 7);
                assert_eq!(super::run_plan_gated(true, || 11usize), 11);
                // Graph launch inside a group hold skips re-acquiring Tier 2 Side A.
                let _launch = super::enter_graph_launch();
                assert!(_launch.token.is_none());
                // Violating lock order inside an eager group fails fast instead of self-blocking.
                assert_eq!(
                    super::try_enter_driver_op(background, "illegal_in_eager").err(),
                    Some(GateError::DriverOpWhileSubmit)
                );
                assert_eq!(
                    super::try_enter_capture(background).err(),
                    Some(GateError::CaptureWhilePlan)
                );
            }
            assert!(!super::in_group(GroupMode::Eager));

            // Stress concurrent eager groups + internal `run_plan_gated` against `enter_capture` and
            // `enter_plan + enter_driver_op("cuLibraryLoadData")` with zero overlap and zero deadlock.
            let in_eager = Arc::new(AtomicUsize::new(0));
            let in_capture = Arc::new(AtomicUsize::new(0));
            let in_driver_load = Arc::new(AtomicUsize::new(0));
            let overlap = Arc::new(AtomicBool::new(false));
            let done = Arc::new(AtomicBool::new(false));

            let c_eager = Arc::clone(&in_eager);
            let c_cap = Arc::clone(&in_capture);
            let c_ov = Arc::clone(&overlap);
            let c_done = Arc::clone(&done);
            let capture_thread = crate::background::spawn_immediate(move |background| {
                let mut n = 0usize;
                while !c_done.load(Ordering::Acquire) || n < 20 {
                    let _cap = super::enter_capture(background);
                    c_cap.fetch_add(1, Ordering::AcqRel);
                    if c_eager.load(Ordering::Acquire) > 0 {
                        c_ov.store(true, Ordering::Release);
                    }
                    c_cap.fetch_sub(1, Ordering::AcqRel);
                    n += 1;
                }
                n
            });

            let l_eager = Arc::clone(&in_eager);
            let l_load = Arc::clone(&in_driver_load);
            let l_ov = Arc::clone(&overlap);
            let l_done = Arc::clone(&done);
            let load_thread = crate::background::spawn_immediate(move |background| {
                let mut n = 0usize;
                while !l_done.load(Ordering::Acquire) || n < 20 {
                    let _plan = super::enter_plan("cuLibraryLoadData");
                    let _op = super::enter_driver_op(background, "cuLibraryLoadData");
                    l_load.fetch_add(1, Ordering::AcqRel);
                    if l_eager.load(Ordering::Acquire) > 0 {
                        l_ov.store(true, Ordering::Release);
                    }
                    l_load.fetch_sub(1, Ordering::AcqRel);
                    n += 1;
                }
                n
            });

            let mut eager_workers = Vec::new();
            for _ in 0..3 {
                let w_eager = Arc::clone(&in_eager);
                let w_cap = Arc::clone(&in_capture);
                let w_load = Arc::clone(&in_driver_load);
                let w_ov = Arc::clone(&overlap);
                eager_workers.push(thread::spawn(move || {
                    for _ in 0..80 {
                        let _member = GroupHold::enter(GroupMode::Eager);
                        w_eager.fetch_add(1, Ordering::AcqRel);
                        let planned = super::run_plan_gated(false, || {
                            w_cap.load(Ordering::Acquire) + w_load.load(Ordering::Acquire)
                        });
                        if planned > 0
                            || w_cap.load(Ordering::Acquire) > 0
                            || w_load.load(Ordering::Acquire) > 0
                        {
                            w_ov.store(true, Ordering::Release);
                        }
                        w_eager.fetch_sub(1, Ordering::AcqRel);
                    }
                }));
            }

            for w in eager_workers {
                w.join().expect("eager worker completed without deadlock");
            }
            done.store(true, Ordering::Release);
            assert!(capture_thread.join().expect("capture thread joined") >= 20);
            assert!(load_thread.join().expect("load thread joined") >= 20);
            assert!(
                !overlap.load(Ordering::Acquire),
                "collective eager overlapped capture or cuLibraryLoadData"
            );
        })
    }

    #[test]
    fn driver_op_inside_graph_submit_group_fails_immediately_instead_of_hanging() {
        let (done_tx, done_rx) = std::sync::mpsc::sync_channel(1);
        let hold = Arc::new(GroupHold::acquire(GroupMode::GraphSubmit));
        let worker_hold = Arc::clone(&hold);

        let worker = crate::background::spawn_immediate(move |background| {
            let _member = worker_hold.join();
            assert!(super::in_group(GroupMode::GraphSubmit));
            // Participating threads skip redundant Tier 2 lock acquisition on graph launch.
            let launch = super::enter_graph_launch();
            assert!(launch.token.is_none());
            drop(launch);
            // Issuing a driver op while participating in the group hold returns an immediate
            // error rather than blocking forever on the group's own Tier 2 Side A hold.
            let err = super::try_enter_driver_op(background, "driver_op_inside_group").err();
            let _ = done_tx.send(err);
        });

        let outcome = done_rx.recv_timeout(Duration::from_millis(500));
        drop(hold);
        worker.join().expect("worker exited cleanly");

        assert_eq!(
            outcome,
            Ok(Some(GateError::DriverOpWhileSubmit)),
            "driver_op inside graph-submit group must fail immediately instead of hanging"
        );
    }

    #[test]
    fn waiting_plan_stops_concurrent_capture_daisy_chaining_at_bucket_boundary() {
        // Reproduces the 4-worker warm-up contention pattern on `CAPTURE_PLAN_GATE`:
        // 4 concurrent background capture threads each loop over 8 buckets back-to-back with zero
        // gap while an online serving worker enters Side B (`plan` / `GroupMode::Eager`).
        // Once Side B registers as waiting, NO capture thread may start a second bucket ahead of
        // Side B: Side B must run strictly after the single in-flight wave of 4 buckets drains.
        const CAPTURE_WORKERS: usize = 4;
        const BUCKETS_PER_WORKER: usize = 8;

        let gate = Arc::new(Gate::new("capture", "plan"));
        let wave_one_entered = Arc::new(std::sync::Barrier::new(CAPTURE_WORKERS + 1));
        let wave_one_release = Arc::new(std::sync::Barrier::new(CAPTURE_WORKERS + 1));
        let captures_started = Arc::new(AtomicUsize::new(0));
        let plan_entered = Arc::new(AtomicBool::new(false));
        let captures_before_plan = Arc::new(AtomicUsize::new(0));
        let plan_saw_overlap = Arc::new(AtomicBool::new(false));
        let active_captures = Arc::new(AtomicUsize::new(0));

        let mut workers = Vec::with_capacity(CAPTURE_WORKERS);
        for _ in 0..CAPTURE_WORKERS {
            let g = Arc::clone(&gate);
            let w_enter = Arc::clone(&wave_one_entered);
            let w_rel = Arc::clone(&wave_one_release);
            let started = Arc::clone(&captures_started);
            let active = Arc::clone(&active_captures);
            workers.push(thread::spawn(move || {
                for bucket in 0..BUCKETS_PER_WORKER {
                    let tok = g.enter(
                        Side::A,
                        false,
                        "capture",
                        Location::caller(),
                        None,
                        u64::MAX,
                    );
                    active.fetch_add(1, Ordering::AcqRel);
                    started.fetch_add(1, Ordering::AcqRel);
                    if bucket == 0 {
                        w_enter.wait();
                        w_rel.wait();
                    }
                    active.fetch_sub(1, Ordering::AcqRel);
                    g.exit(Side::A, tok);
                }
            }));
        }

        // Wait until all 4 capture workers hold bucket 0 concurrently (`active_a == 4`).
        wave_one_entered.wait();
        assert_eq!(captures_started.load(Ordering::Acquire), CAPTURE_WORKERS);

        // Online worker enters Side B (`plan`) while all 4 captures are in flight.
        let g_plan = Arc::clone(&gate);
        let p_entered = Arc::clone(&plan_entered);
        let c_started = Arc::clone(&captures_started);
        let c_before = Arc::clone(&captures_before_plan);
        let p_overlap = Arc::clone(&plan_saw_overlap);
        let active_obs = Arc::clone(&active_captures);
        let plan_thread = thread::spawn(move || {
            let tok = g_plan.enter(Side::B, false, "plan", Location::caller(), None, u64::MAX);
            if active_obs.load(Ordering::Acquire) > 0 {
                p_overlap.store(true, Ordering::Release);
            }
            c_before.store(c_started.load(Ordering::Acquire), Ordering::Release);
            p_entered.store(true, Ordering::Release);
            g_plan.exit(Side::B, tok);
        });

        let deadline = Instant::now() + Duration::from_secs(2);
        while crate::lock(&gate.state).gate.waiters_b() == 0 {
            assert!(Instant::now() < deadline, "plan waiter did not register");
            std::hint::spin_loop();
        }
        // As soon as Side B registered, `prefer_a` flipped to `false`, blocking capture bucket 1.
        assert!(!crate::lock(&gate.state).gate.prefer_a());
        assert!(!crate::lock(&gate.state).gate.can_enter_a());

        // Release bucket 0 on all 4 capture workers: every worker must yield at the bucket 0 -> 1
        // boundary so `plan_thread` runs BEFORE ANY worker starts bucket 1.
        wave_one_release.wait();
        plan_thread.join().expect("plan thread completed");
        for w in workers {
            w.join().expect("capture worker completed");
        }

        assert!(plan_entered.load(Ordering::Acquire));
        assert!(!plan_saw_overlap.load(Ordering::Acquire));
        assert_eq!(
            captures_before_plan.load(Ordering::Acquire),
            CAPTURE_WORKERS,
            "background capture daisy-chained past a waiting online plan instead of yielding at bucket boundary"
        );
        assert_eq!(
            captures_started.load(Ordering::Acquire),
            CAPTURE_WORKERS * BUCKETS_PER_WORKER
        );
    }

    #[test]
    fn fair_plan_never_starves_waiting_capture() {
        let gate = Arc::new(Gate::new("capture", "plan"));
        let (p1_entered_tx, p1_entered_rx) = std::sync::mpsc::sync_channel(1);
        let (p1_release_tx, p1_release_rx) = std::sync::mpsc::sync_channel(1);

        let g1 = Arc::clone(&gate);
        let p1 = thread::spawn(move || {
            let tok = g1.enter(Side::B, false, "plan1", Location::caller(), None, u64::MAX);
            p1_entered_tx.send(()).unwrap();
            p1_release_rx.recv().unwrap();
            g1.exit(Side::B, tok);
        });
        p1_entered_rx.recv().unwrap();

        let cap_ran = Arc::new(AtomicBool::new(false));
        let cap_ran_c = Arc::clone(&cap_ran);
        let g_cap = Arc::clone(&gate);
        let cap = thread::spawn(move || {
            let tok = g_cap.enter(
                Side::A,
                false,
                "capture",
                Location::caller(),
                None,
                u64::MAX,
            );
            cap_ran_c.store(true, Ordering::Release);
            g_cap.exit(Side::A, tok);
        });

        let deadline = Instant::now() + Duration::from_secs(2);
        while crate::lock(&gate.state).gate.waiters_a() == 0 {
            assert!(Instant::now() < deadline, "capture waiter did not register");
            std::hint::spin_loop();
        }
        assert!(crate::lock(&gate.state).gate.prefer_a());
        assert!(!crate::lock(&gate.state).gate.can_enter_b());

        let p2_jumped = Arc::new(AtomicBool::new(false));
        let p2_jumped_c = Arc::clone(&p2_jumped);
        let cap_obs = Arc::clone(&cap_ran);
        let g2 = Arc::clone(&gate);
        let p2 = thread::spawn(move || {
            let tok = g2.enter(Side::B, false, "plan2", Location::caller(), None, u64::MAX);
            if !cap_obs.load(Ordering::Acquire) {
                p2_jumped_c.store(true, Ordering::Release);
            }
            g2.exit(Side::B, tok);
        });

        let deadline = Instant::now() + Duration::from_secs(2);
        while crate::lock(&gate.state).gate.waiters_b() == 0 {
            assert!(Instant::now() < deadline, "late plan waiter did not park");
            std::hint::spin_loop();
        }

        p1_release_tx.send(()).unwrap();
        p1.join().unwrap();
        cap.join().unwrap();
        p2.join().unwrap();
        assert!(
            !p2_jumped.load(Ordering::Acquire),
            "late Side B plan daisy-chained ahead of waiting Side A capture"
        );
    }

    #[test]
    fn capture_nccl_fails_closed_outside_active_capture() {
        assert_eq!(
            super::try_enter_capture_nccl("ncclAllGather").err(),
            Some(GateError::LockOrderViolation)
        );
        let _eager = GroupHold::enter(GroupMode::Eager);
        assert_eq!(
            super::try_enter_capture_nccl("ncclAllGather").err(),
            Some(GateError::LockOrderViolation)
        );
        drop(_eager);
        let _graph = GroupHold::enter(GroupMode::GraphSubmit);
        assert_eq!(
            super::try_enter_capture_nccl("ncclAllGather").err(),
            Some(GateError::LockOrderViolation)
        );
    }

    #[test]
    fn capture_nccl_and_graph_submit_are_strictly_mutually_exclusive_without_deadlock() {
        // Models the #558 concurrency boundary: background cold-bucket capture (`enter_capture`
        // + `try_enter_capture_nccl`, rank 2 -> rank 4 Side B) racing against foreground
        // `GroupMode::GraphSubmit` (`StepExecution::GraphLaunch`, rank 4 Side A) and foreground
        // `GroupMode::Eager` (rank 2 Side B -> rank 4 Side A). Verifies zero overlap between
        // NCCL-under-capture and `GraphSubmit`, zero overlap between `Capture` and `Eager`,
        // re-entrant nesting (`Group::communicator_for` -> `nccl::group` -> `Communicator`),
        // and zero deadlock.
        let active_capture_nccl = Arc::new(AtomicUsize::new(0));
        let active_capture = Arc::new(AtomicUsize::new(0));
        let active_graph_submit = Arc::new(AtomicUsize::new(0));
        let active_eager = Arc::new(AtomicUsize::new(0));
        let nccl_graph_overlap = Arc::new(AtomicBool::new(false));
        let capture_eager_overlap = Arc::new(AtomicBool::new(false));

        let mut handles = Vec::new();
        for _ in 0..2 {
            let cap_nccl = Arc::clone(&active_capture_nccl);
            let cap = Arc::clone(&active_capture);
            let graph = Arc::clone(&active_graph_submit);
            let eager = Arc::clone(&active_eager);
            let nccl_ov = Arc::clone(&nccl_graph_overlap);
            let cap_ov = Arc::clone(&capture_eager_overlap);
            handles.push(crate::background::spawn_immediate(move |background| {
                for _ in 0..120 {
                    let _cap_guard = super::enter_capture(background);
                    cap.fetch_add(1, Ordering::AcqRel);
                    if eager.load(Ordering::Acquire) > 0 {
                        cap_ov.store(true, Ordering::Release);
                    }
                    // Simulate nested `Group::communicator_for` -> `nccl::group` -> `Communicator`.
                    let outer = super::try_enter_capture_nccl("ops::Group::communicator_for")
                        .expect("active capture must allow capture-NCCL entry");
                    let inner = super::try_enter_capture_nccl("ncclAllGather")
                        .expect("nested capture-NCCL entry must re-enter cleanly");
                    cap_nccl.fetch_add(1, Ordering::AcqRel);
                    if graph.load(Ordering::Acquire) > 0 || eager.load(Ordering::Acquire) > 0 {
                        nccl_ov.store(true, Ordering::Release);
                    }
                    cap_nccl.fetch_sub(1, Ordering::AcqRel);
                    drop(inner);
                    drop(outer);
                    cap.fetch_sub(1, Ordering::AcqRel);
                }
            }));
        }

        for _ in 0..2 {
            let cap_nccl = Arc::clone(&active_capture_nccl);
            let graph = Arc::clone(&active_graph_submit);
            let nccl_ov = Arc::clone(&nccl_graph_overlap);
            handles.push(thread::spawn(move || {
                for _ in 0..200 {
                    let _submit = GroupHold::enter(GroupMode::GraphSubmit);
                    graph.fetch_add(1, Ordering::AcqRel);
                    if cap_nccl.load(Ordering::Acquire) > 0 {
                        nccl_ov.store(true, Ordering::Release);
                    }
                    graph.fetch_sub(1, Ordering::AcqRel);
                }
            }));
        }

        {
            let cap_nccl = Arc::clone(&active_capture_nccl);
            let cap = Arc::clone(&active_capture);
            let eager = Arc::clone(&active_eager);
            let nccl_ov = Arc::clone(&nccl_graph_overlap);
            let cap_ov = Arc::clone(&capture_eager_overlap);
            handles.push(thread::spawn(move || {
                for _ in 0..120 {
                    let _submit = GroupHold::enter(GroupMode::Eager);
                    eager.fetch_add(1, Ordering::AcqRel);
                    if cap.load(Ordering::Acquire) > 0 {
                        cap_ov.store(true, Ordering::Release);
                    }
                    if cap_nccl.load(Ordering::Acquire) > 0 {
                        nccl_ov.store(true, Ordering::Release);
                    }
                    eager.fetch_sub(1, Ordering::AcqRel);
                }
            }));
        }

        for h in handles {
            h.join().expect("stress worker must not panic");
        }
        assert!(
            !nccl_graph_overlap.load(Ordering::Acquire),
            "background NCCL capture overlapped foreground GraphSubmit/Eager on GATE"
        );
        assert!(
            !capture_eager_overlap.load(Ordering::Acquire),
            "background Capture overlapped foreground Eager on CAPTURE_PLAN_GATE"
        );
    }

    /// Regression for P0 #4 (W3/W5 807-942ms `hlse.worker.sanitizer_slot` stall): holding one
    /// outer `enter_plan("shadow_plan")` across a multi-op planning walk prevents concurrent
    /// background capture threads from interleaving between inner `run_plan_gated` calls, with
    /// zero capture/plan overlap and prompt capture resumption on drop.
    #[test]
    fn outer_enter_plan_coalesces_inner_run_plan_gated_against_concurrent_captures() {
        let stop = Arc::new(AtomicBool::new(false));
        let captures_active = Arc::new(AtomicUsize::new(0));
        let plan_holding = Arc::new(AtomicBool::new(false));
        let interleaved = Arc::new(AtomicUsize::new(0));
        let overlap = Arc::new(AtomicBool::new(false));
        let captures_completed = Arc::new(AtomicUsize::new(0));

        let mut capturers = Vec::new();
        for _ in 0..4 {
            let stop = Arc::clone(&stop);
            let active = Arc::clone(&captures_active);
            let holding = Arc::clone(&plan_holding);
            let interleaved = Arc::clone(&interleaved);
            let completed = Arc::clone(&captures_completed);
            capturers.push(thread::spawn(move || {
                crate::background::run(crate::Admission::Immediate, |background| {
                    while !stop.load(Ordering::Acquire) {
                        let _cap = super::enter_capture(background);
                        if holding.load(Ordering::Acquire) {
                            interleaved.fetch_add(1, Ordering::AcqRel);
                        }
                        active.fetch_add(1, Ordering::AcqRel);
                        thread::yield_now();
                        active.fetch_sub(1, Ordering::AcqRel);
                        completed.fetch_add(1, Ordering::AcqRel);
                    }
                });
            }));
        }

        // Wait until background capture threads are actively cycling on Side A.
        while captures_completed.load(Ordering::Acquire) == 0 {
            thread::yield_now();
        }

        {
            let _outer = super::enter_plan("shadow_plan");
            plan_holding.store(true, Ordering::Release);
            for _ in 0..40 {
                super::run_plan_gated(true, || {
                    if captures_active.load(Ordering::Acquire) > 0 {
                        overlap.store(true, Ordering::Release);
                    }
                });
                thread::yield_now();
            }
            plan_holding.store(false, Ordering::Release);
        }

        // Verify background capture threads resume cleanly once the outer plan guard drops.
        let after_drop = captures_completed.load(Ordering::Acquire);
        let deadline = Instant::now() + Duration::from_secs(2);
        while captures_completed.load(Ordering::Acquire) == after_drop {
            assert!(
                Instant::now() < deadline,
                "background capture threads did not resume after outer enter_plan dropped"
            );
            thread::yield_now();
        }

        stop.store(true, Ordering::Release);
        for h in capturers {
            h.join().expect("capture thread must not panic");
        }

        assert!(
            !overlap.load(Ordering::Acquire),
            "inner run_plan_gated overlapped active capture under outer enter_plan"
        );
        assert_eq!(
            interleaved.load(Ordering::Acquire),
            0,
            "background capture interleaved between inner run_plan_gated calls while outer enter_plan was held"
        );
    }

    #[test]
    fn serialized_driver_op_never_overlaps_concurrent_vmm_threads_and_yields_to_submit() {
        let active_vmm = Arc::new(AtomicUsize::new(0));
        let max_vmm = Arc::new(AtomicUsize::new(0));
        let submit_overlap = Arc::new(AtomicBool::new(false));
        let active_submit = Arc::new(AtomicUsize::new(0));
        let done = Arc::new(AtomicBool::new(false));

        let mut handles = Vec::new();
        for _ in 0..4 {
            let active_vmm = Arc::clone(&active_vmm);
            let max_vmm = Arc::clone(&max_vmm);
            let active_submit = Arc::clone(&active_submit);
            let submit_overlap = Arc::clone(&submit_overlap);
            handles.push(thread::spawn(move || {
                crate::background::run(crate::Admission::Immediate, |background| {
                    for _ in 0..30 {
                        let _op = super::enter_serialized_driver_op(background, "cuMemUnmap");
                        let cur = active_vmm.fetch_add(1, Ordering::AcqRel) + 1;
                        max_vmm.fetch_max(cur, Ordering::AcqRel);
                        if active_submit.load(Ordering::Acquire) > 0 {
                            submit_overlap.store(true, Ordering::Release);
                        }
                        thread::yield_now();
                        active_vmm.fetch_sub(1, Ordering::AcqRel);
                    }
                });
            }));
        }

        let submitter = {
            let active_vmm = Arc::clone(&active_vmm);
            let active_submit = Arc::clone(&active_submit);
            let submit_overlap = Arc::clone(&submit_overlap);
            let done = Arc::clone(&done);
            thread::spawn(move || {
                let mut submits = 0usize;
                while !done.load(Ordering::Acquire) || submits < 20 {
                    let _hold = GroupHold::enter(GroupMode::GraphSubmit);
                    active_submit.fetch_add(1, Ordering::AcqRel);
                    if active_vmm.load(Ordering::Acquire) > 0 {
                        submit_overlap.store(true, Ordering::Release);
                    }
                    thread::yield_now();
                    active_submit.fetch_sub(1, Ordering::AcqRel);
                    submits += 1;
                }
            })
        };

        for h in handles {
            h.join().expect("vmm thread must not panic");
        }
        done.store(true, Ordering::Release);
        submitter.join().expect("submitter thread must not panic");

        assert_eq!(
            max_vmm.load(Ordering::Acquire),
            1,
            "concurrent VMM driver ops must serialize one at a time on GATE Side B"
        );
        assert!(
            !submit_overlap.load(Ordering::Acquire),
            "serialized VMM driver op must never overlap foreground collective_submit"
        );
    }
}
