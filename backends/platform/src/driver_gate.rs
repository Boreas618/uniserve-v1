//! Process-wide serving-priority synchronization between multi-rank collective graph submission
//! and driver-syncing CUDA calls, plus mutual exclusion between stream capture and native planning.
//!
//! Stateless OS wrappers (`Mutex` + `Condvar` + `thread_local!`) executing the Verus- and
//! TLAPS-verified [`hlse_core::graph_lease::gate::BipartiteGate`] and
//! [`hlse_core::graph_lease::gate::ThreadLockState`] state machines.
//!
//! Lock ordering across the crate is strictly acyclic:
//! `capture_plan_gate < private::lock_device_window(device) < driver_gate < CUDA driver locks`.
//! Never hold `driver_gate` across `reclaim::flush()`, `MeasuredWindow`, or any blocking Storage
//! Server RPC that can trigger in-process reclaim.

use std::cell::Cell;
use std::marker::PhantomData;
use std::panic::Location;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Condvar, Mutex};
use std::time::Instant;

use hlse_core::graph_lease::{BipartiteGate, ThreadLockState};

pub use crate::observability::{
    SlowOpSink, SlowOpThresholds, set_slow_op_sink, set_slow_op_thresholds,
};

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
    gate: BipartiteGate,
    holders_a: Vec<(u64, HolderInfo)>,
    holders_b: Vec<(u64, HolderInfo)>,
    next_token: u64,
}

impl GateState {
    const fn new() -> Self {
        Self {
            gate: BipartiteGate::new(),
            holders_a: Vec::new(),
            holders_b: Vec::new(),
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
}

/// Process-wide OS condition-variable wrapper over the verified [`BipartiteGate`] state machine.
struct Gate {
    op_a: &'static str,
    op_b: &'static str,
    state: Mutex<GateState>,
    wake: Condvar,
    /// Side-B callers deferring on `wake` without registering `waiters_b` so Side A retains
    /// strict priority. Checked on Side-A exit to avoid syscalls when zero.
    deferred_b: AtomicUsize,
}

impl Gate {
    const fn new(op_a: &'static str, op_b: &'static str) -> Self {
        Self {
            op_a,
            op_b,
            state: Mutex::new(GateState::new()),
            wake: Condvar::new(),
            deferred_b: AtomicUsize::new(0),
        }
    }

    fn wait_side_a_idle<'a>(
        &self,
        mut state: std::sync::MutexGuard<'a, GateState>,
    ) -> std::sync::MutexGuard<'a, GateState> {
        if state.gate.active_a > 0 || state.gate.waiters_a > 0 {
            self.deferred_b.fetch_add(1, Ordering::AcqRel);
            while state.gate.active_a > 0 || state.gate.waiters_a > 0 {
                state = self
                    .wake
                    .wait(state)
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
            }
            self.deferred_b.fetch_sub(1, Ordering::Release);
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
        let can_enter = |g: &BipartiteGate| match side {
            Side::A => g.can_enter_a(),
            Side::B => g.can_enter_b(),
        };
        let (wait_start, blocker) = if !can_enter(&state.gate) {
            let start = Instant::now();
            let blocker = state.oldest_opposite(side);
            let waited = match side {
                Side::A => state.gate.begin_wait_a(),
                Side::B => state.gate.begin_wait_b(),
            };
            while !can_enter(&state.gate) {
                state = self
                    .wake
                    .wait(state)
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
            }
            match side {
                Side::A => state.gate.finish_enter_a(waited),
                Side::B => state.gate.finish_enter_b(waited),
            };
            (Some(start), blocker)
        } else {
            match side {
                Side::A => state.gate.finish_enter_a(false),
                Side::B => state.gate.finish_enter_b(false),
            };
            (None, None)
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
                record_gate_wait(sink, op, acquired, wait_us, blocker, caller);
            }
        }
        token
    }

    fn exit(&self, side: Side, token: Option<u64>) {
        let mut state = crate::lock(&self.state);
        if let Some(tok) = token {
            let slots = state.holders_mut(side);
            if let Some(pos) = slots.iter().position(|&(t, _)| t == tok) {
                slots.swap_remove(pos);
            }
        } else if matches!(side, Side::A) && state.gate.active_a == 1 {
            state.holders_mut(side).clear();
        }
        let notify = match side {
            Side::A => {
                debug_assert!(state.gate.active_a > 0);
                state.gate.exit_a()
                    || (state.gate.active_a == 0
                        && state.gate.waiters_a == 0
                        && self.deferred_b.load(Ordering::Acquire) > 0)
            }
            Side::B => {
                debug_assert!(state.gate.active_b > 0);
                state.gate.exit_b()
            }
        };
        if notify {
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
    caller: &'static Location<'static>,
) {
    let Some(sink) = sink.or_else(crate::observability::sink) else {
        return;
    };
    let holder = match blocker {
        Some(info) => {
            let held_us = u64::try_from(acquired.saturating_duration_since(info.since).as_micros())
                .unwrap_or(u64::MAX);
            format!(
                "{}@{}:{} (held {held_us}us)",
                info.tag,
                info.loc.file(),
                info.loc.line()
            )
        }
        None => "unknown".to_owned(),
    };
    sink(op, wait_us, &holder, caller);
}

#[cold]
#[inline(never)]
pub(crate) fn snapshot_active_driver_holder() -> String {
    if LOCK_STATE.get().driver_op_depth > 0 {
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

static GATE: Gate = Gate::new("collective_submit", "driver_op");
static CAPTURE_PLAN_GATE: Gate = Gate::new("capture", "plan");

thread_local! {
    static LOCK_STATE: Cell<ThreadLockState> = const { Cell::new(ThreadLockState::new()) };
    /// Nesting depth of collective eager scopes active on this thread whose group already holds
    /// `CAPTURE_PLAN_GATE (Side B)` and `GATE (Side A)`.
    static COLLECTIVE_EAGER_DEPTH: Cell<u32> = const { Cell::new(0) };
}

/// Opaque cross-thread group token returned by [`enter_collective_eager_group`] and consumed by
/// [`exit_collective_eager_group`], preserving exact holder attribution on both gates.
#[derive(Debug)]
pub struct CollectiveEagerToken {
    plan_token: u64,
    submit_token: u64,
}

/// `!Send` / `!Sync` RAII participant mark held by each rank thread executing inside an active
/// collective eager group so internal [`run_plan_gated`] calls recognize the group's already-held
/// `CAPTURE_PLAN_GATE (Side B) + GATE (Side A)` protection without re-entering or self-blocking.
pub struct CollectiveEagerParticipant {
    _not_send: PhantomData<*const ()>,
}

impl Drop for CollectiveEagerParticipant {
    fn drop(&mut self) {
        let depth = COLLECTIVE_EAGER_DEPTH.get();
        debug_assert!(depth > 0);
        COLLECTIVE_EAGER_DEPTH.set(depth.saturating_sub(1));
    }
}

/// `!Send` / `!Sync` RAII scope for solo (single-rank or unaligned) eager execution, acquiring
/// `CAPTURE_PLAN_GATE (Side B)` then `GATE (Side A)` on outermost entry (re-entrant when already
/// inside a collective eager scope) and releasing in strict reverse order on drop.
pub struct CollectiveEagerScope {
    participant: Option<CollectiveEagerParticipant>,
    token: Option<CollectiveEagerToken>,
    _not_send: PhantomData<*const ()>,
}

impl Drop for CollectiveEagerScope {
    fn drop(&mut self) {
        drop(self.participant.take());
        if let Some(token) = self.token.take() {
            exit_collective_eager_group(token);
        }
    }
}

#[derive(Clone, Copy)]
enum GuardKind {
    Capture,
    Plan,
    DriverOp,
    GraphLaunch,
}

/// `!Send` / `!Sync` RAII guard returned by [`enter_capture`] and [`enter_driver_op`].
pub struct GateGuard {
    kind: GuardKind,
    token: Option<u64>,
    _not_send: PhantomData<*const ()>,
}

impl Drop for GateGuard {
    fn drop(&mut self) {
        match self.kind {
            GuardKind::Capture => {
                let mut ts = LOCK_STATE.get();
                let release = ts.exit_capture();
                debug_assert!(release.is_ok());
                LOCK_STATE.set(ts);
                if release == Ok(true) {
                    CAPTURE_PLAN_GATE.exit(Side::A, self.token);
                }
            }
            GuardKind::Plan => {
                let mut ts = LOCK_STATE.get();
                let release = ts.exit_plan();
                debug_assert!(release.is_ok());
                LOCK_STATE.set(ts);
                if release == Ok(true) {
                    CAPTURE_PLAN_GATE.exit(Side::B, self.token);
                }
            }
            GuardKind::DriverOp => {
                let mut ts = LOCK_STATE.get();
                let release = ts.exit_driver_op();
                debug_assert!(release.is_ok());
                LOCK_STATE.set(ts);
                if release == Ok(true) {
                    GATE.exit(Side::B, self.token);
                }
            }
            GuardKind::GraphLaunch => {
                if let Some(tok) = self.token.take() {
                    GATE.exit(Side::A, Some(tok));
                }
            }
        }
    }
}

/// Enters stream capture (re-entrant on the same thread; mutually exclusive with planning).
#[track_caller]
pub fn enter_capture() -> GateGuard {
    assert!(
        !in_collective_eager(),
        "stream capture must not be entered inside an active collective eager scope"
    );
    let caller = Location::caller();
    let mut ts = LOCK_STATE.get();
    let outer = ts
        .try_enter_capture()
        .unwrap_or_else(|err| panic!("stream capture violated lock order: {err:?}"));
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
    GateGuard {
        kind: GuardKind::Capture,
        token,
        _not_send: PhantomData,
    }
}

#[track_caller]
pub(crate) fn enter_plan(tag: &'static str) -> GateGuard {
    assert!(
        !in_collective_eager(),
        "plan/library op `{tag}` must not be entered directly inside a collective eager scope"
    );
    let caller = Location::caller();
    let mut ts = LOCK_STATE.get();
    let outer = ts
        .try_enter_plan()
        .unwrap_or_else(|err| panic!("planning/library load violated lock order: {err:?}"));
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
    GateGuard {
        kind: GuardKind::Plan,
        token,
        _not_send: PhantomData,
    }
}

pub(crate) fn in_capture() -> bool {
    LOCK_STATE.get().in_capture()
}

/// Whether the calling thread is currently executing inside an active collective eager scope whose
/// group already holds `CAPTURE_PLAN_GATE (Side B)` and `GATE (Side A)`.
pub fn in_collective_eager() -> bool {
    COLLECTIVE_EAGER_DEPTH.get() > 0
}

/// Runs a native host-side planning callback under capture/plan mutual exclusion, deferring once
/// to active collective submissions without holding `enter_driver_op` across the callback.
///
/// Inside an active collective eager scope ([`in_collective_eager`]), the enclosing group already
/// holds `CAPTURE_PLAN_GATE (Side B)` and `GATE (Side A)` in acyclic lock order, so `call` runs
/// directly without re-entering `CAPTURE_PLAN_GATE` or self-waiting on `wait_side_a_idle`.
#[track_caller]
pub fn run_plan_gated<T>(has_scratch: bool, call: impl FnOnce() -> T) -> T {
    if in_collective_eager() {
        return call();
    }
    let needs_plan_gate = has_scratch || !in_capture();
    let _plan_gate = needs_plan_gate.then(|| enter_plan("ops_plan"));
    if needs_plan_gate {
        let state = crate::lock(&GATE.state);
        drop(GATE.wait_side_a_idle(state));
    }
    call()
}

/// Enters a driver-syncing CUDA call (re-entrant; yields priority to collective submission).
#[track_caller]
pub fn enter_driver_op(tag: &'static str) -> GateGuard {
    assert!(
        !in_collective_eager(),
        "driver op `{tag}` must not be entered inside an active collective eager scope"
    );
    let caller = Location::caller();
    let mut ts = LOCK_STATE.get();
    let outer = ts
        .try_enter_driver_op()
        .unwrap_or_else(|err| panic!("driver-op entry violated lock order: {err:?}"));
    let token = outer.then(|| GATE.enter(Side::B, true, tag, caller, None, u64::MAX));
    LOCK_STATE.set(ts);
    GateGuard {
        kind: GuardKind::DriverOp,
        token,
        _not_send: PhantomData,
    }
}

#[track_caller]
pub(crate) fn enter_graph_launch() -> GateGuard {
    let ts = LOCK_STATE.get();
    let token =
        (ts.driver_op_depth == 0 && !ts.in_capture() && !in_collective_eager()).then(|| {
            GATE.enter(
                Side::A,
                false,
                "graph_launch",
                Location::caller(),
                None,
                crate::observability::gate_wait_threshold_us(),
            )
        });
    GateGuard {
        kind: GuardKind::GraphLaunch,
        token,
        _not_send: PhantomData,
    }
}

/// Acquires `CAPTURE_PLAN_GATE (Side B)` followed by `GATE (Side A)` in strict acyclic lock order
/// on behalf of a collective eager group after lock-free peer rendezvous.
///
/// Must pair 1:1 with [`exit_collective_eager_group`].
#[track_caller]
pub fn enter_collective_eager_group() -> CollectiveEagerToken {
    let caller = Location::caller();
    let ts = LOCK_STATE.get();
    assert!(
        !ts.in_capture() && ts.plan_depth == 0 && ts.driver_op_depth == 0 && !in_collective_eager(),
        "collective eager group must not be entered while holding capture, plan, driver-op, or eager guards"
    );
    let threshold = crate::observability::gate_wait_threshold_us();
    let plan_token =
        CAPTURE_PLAN_GATE.enter(Side::B, false, "collective_eager", caller, None, threshold);
    let submit_token = GATE.enter(Side::A, false, "collective_eager", caller, None, threshold);
    CollectiveEagerToken {
        plan_token,
        submit_token,
    }
}

/// Releases the group's collective eager gates in strict reverse order (`GATE (Side A)` then
/// `CAPTURE_PLAN_GATE (Side B)`), waking any waiting driver-syncing calls and stream captures.
pub fn exit_collective_eager_group(token: CollectiveEagerToken) {
    GATE.exit(Side::A, Some(token.submit_token));
    CAPTURE_PLAN_GATE.exit(Side::B, Some(token.plan_token));
}

/// Marks the calling rank thread as participating in an already-acquired collective eager group
/// so internal [`run_plan_gated`] calls run directly under the group's held gates.
pub fn enter_collective_eager_participant() -> CollectiveEagerParticipant {
    let ts = LOCK_STATE.get();
    assert!(
        !ts.in_capture() && ts.driver_op_depth == 0,
        "collective eager participant must not hold capture or driver-op guards"
    );
    let depth = COLLECTIVE_EAGER_DEPTH.get();
    let next = depth
        .checked_add(1)
        .unwrap_or_else(|| panic!("collective eager participation depth overflow"));
    COLLECTIVE_EAGER_DEPTH.set(next);
    CollectiveEagerParticipant {
        _not_send: PhantomData,
    }
}

/// Enters a single-thread (or nested re-entrant) collective eager scope, acquiring
/// `CAPTURE_PLAN_GATE (Side B) -> GATE (Side A)` on outermost entry and setting the thread-local
/// participation mark.
#[track_caller]
pub fn enter_collective_eager_scope() -> CollectiveEagerScope {
    let token = (!in_collective_eager()).then(enter_collective_eager_group);
    let participant = enter_collective_eager_participant();
    CollectiveEagerScope {
        participant: Some(participant),
        token,
        _not_send: PhantomData,
    }
}

/// Enters one collective submission epoch (must pair 1:1 with [`exit_collective_submit`]).
#[track_caller]
pub fn enter_collective_submit() {
    let caller = Location::caller();
    if let Err(err) = LOCK_STATE.get().check_enter_collective_submit() {
        panic!(
            "collective submission must not be entered while holding a driver-op guard: {err:?}"
        );
    }
    let _ = GATE.enter(
        Side::A,
        false,
        "collective_submit",
        caller,
        None,
        crate::observability::gate_wait_threshold_us(),
    );
}

/// Exits one collective submission epoch, waking any waiting driver ops.
pub fn exit_collective_submit() {
    GATE.exit(Side::A, None);
}

#[cfg(test)]
mod tests {
    use std::panic::Location;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::thread;
    use std::time::{Duration, Instant};

    use super::{Gate, Side};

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
                    gate.exit(Side::A, Some(tok));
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
                    gate.exit(Side::B, Some(tok));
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
            g1.exit(Side::B, Some(tok));
        });
        b_entered_rx.recv().unwrap();

        let a_ran = Arc::new(AtomicBool::new(false));
        let a_ran_c = Arc::clone(&a_ran);
        let g2 = Arc::clone(&gate);
        let t2 = thread::spawn(move || {
            let tok = g2.enter(Side::A, false, "submit", Location::caller(), None, u64::MAX);
            a_ran_c.store(true, Ordering::Release);
            g2.exit(Side::A, Some(tok));
        });

        let deadline = Instant::now() + Duration::from_secs(2);
        while crate::lock(&gate.state).gate.waiters_a == 0 {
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
            g3.exit(Side::B, Some(tok));
        });

        let deadline = Instant::now() + Duration::from_secs(2);
        while gate.deferred_b.load(Ordering::Acquire) == 0 {
            assert!(Instant::now() < deadline, "deferred side B did not park");
            std::hint::spin_loop();
        }
        assert_eq!(crate::lock(&gate.state).gate.waiters_b, 0);

        b_release_tx.send(()).unwrap();
        t1.join().unwrap();
        t2.join().unwrap();
        t3.join().unwrap();
        assert!(!b2_jumped.load(Ordering::Acquire));
    }

    #[test]
    fn reentrant_guards_and_lock_order_are_enforced() {
        let outer = super::enter_driver_op("test");
        let inner = super::enter_driver_op("test");
        drop(inner);
        drop(outer);

        assert!(!super::in_capture());
        {
            let outer = super::enter_capture();
            assert!(super::in_capture());
            let inner = super::enter_capture();
            drop(inner);
            assert!(super::in_capture());
            drop(outer);
        }
        assert!(!super::in_capture());

        let result = std::panic::catch_unwind(|| {
            let _driver = super::enter_driver_op("outer_op");
            let _plan = super::enter_plan("illegal_inner_plan");
        });
        assert!(result.is_err());

        let _plan = super::enter_plan("recovery_plan");
        let _driver = super::enter_driver_op("recovery_op");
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
            g1.exit(Side::B, Some(tok));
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
            g2.exit(Side::A, Some(tok));
        });

        let deadline = Instant::now() + Duration::from_secs(2);
        while crate::lock(&gate.state).gate.waiters_a == 0 {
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
    fn collective_eager_scope_allows_nested_run_plan_and_excludes_capture_and_driver_ops() {
        assert!(!super::in_collective_eager());
        {
            let _scope = super::enter_collective_eager_scope();
            assert!(super::in_collective_eager());
            // Nested re-entrant eager scope and internal `run_plan_gated` calls must run without
            // self-deadlocking on `CAPTURE_PLAN_GATE` or `GATE::wait_side_a_idle`.
            let _nested = super::enter_collective_eager_scope();
            assert_eq!(super::run_plan_gated(false, || 7usize), 7);
            assert_eq!(super::run_plan_gated(true, || 11usize), 11);
            // Violating lock order inside an eager scope panics cleanly rather than self-blocking.
            assert!(
                std::panic::catch_unwind(|| super::enter_driver_op("illegal_in_eager")).is_err()
            );
            assert!(std::panic::catch_unwind(super::enter_capture).is_err());
        }
        assert!(!super::in_collective_eager());

        // Stress concurrent eager scopes + internal `run_plan_gated` against `enter_capture` and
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
        let capture_thread = thread::spawn(move || {
            let mut n = 0usize;
            while !c_done.load(Ordering::Acquire) || n < 20 {
                let _cap = super::enter_capture();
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
        let load_thread = thread::spawn(move || {
            let mut n = 0usize;
            while !l_done.load(Ordering::Acquire) || n < 20 {
                let _plan = super::enter_plan("cuLibraryLoadData");
                let _op = super::enter_driver_op("cuLibraryLoadData");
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
                    let _scope = super::enter_collective_eager_scope();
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
    }
}
