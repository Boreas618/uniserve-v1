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

/// Snapshot of one thread currently holding a gate side.
#[derive(Clone, Copy)]
struct HolderInfo {
    tag: &'static str,
    loc: &'static Location<'static>,
    since: Instant,
}

/// Verified [`BipartiteGate`] state paired with active-holder attribution entries.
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

    fn insert_holder(slots: &mut Vec<(u64, HolderInfo)>, token: u64, info: HolderInfo) {
        slots.push((token, info));
    }

    fn remove_holder(slots: &mut Vec<(u64, HolderInfo)>, token: u64) {
        if let Some(pos) = slots.iter().position(|&(t, _)| t == token) {
            slots.swap_remove(pos);
        }
    }

    fn oldest_holder(slots: &[(u64, HolderInfo)]) -> Option<HolderInfo> {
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
    /// strict priority (`enter_b_prefer_a` and `wait_serving_idle`). Checked on `exit_a` to avoid
    /// syscalls when zero.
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

    fn enter_a_with(
        &self,
        tag: &'static str,
        caller: &'static Location<'static>,
        sink: Option<SlowOpSink>,
        threshold_us: u64,
    ) -> u64 {
        let mut state = crate::lock(&self.state);
        if !state.gate.can_enter_a() {
            let wait_start = Instant::now();
            let blocker = GateState::oldest_holder(&state.holders_b);
            let waited = state.gate.begin_wait_a();
            while !state.gate.can_enter_a() {
                state = self
                    .wake
                    .wait(state)
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
            }
            let _ = state.gate.finish_enter_a(waited);
            let acquired = Instant::now();
            let token = state.alloc_token();
            GateState::insert_holder(
                &mut state.holders_a,
                token,
                HolderInfo {
                    tag,
                    loc: caller,
                    since: acquired,
                },
            );
            drop(state);

            let wait_us =
                u64::try_from(acquired.duration_since(wait_start).as_micros()).unwrap_or(u64::MAX);
            if wait_us >= threshold_us {
                record_gate_wait(sink, self.op_a, acquired, wait_us, blocker, caller);
            }
            token
        } else {
            let _ = state.gate.finish_enter_a(false);
            let token = state.alloc_token();
            GateState::insert_holder(
                &mut state.holders_a,
                token,
                HolderInfo {
                    tag,
                    loc: caller,
                    since: Instant::now(),
                },
            );
            token
        }
    }

    fn exit_a(&self, token: Option<u64>) {
        let mut state = crate::lock(&self.state);
        debug_assert!(state.gate.active_a > 0);
        if let Some(tok) = token {
            GateState::remove_holder(&mut state.holders_a, tok);
        } else if state.gate.active_a == 1 {
            state.holders_a.clear();
        }
        if state.gate.exit_a()
            || (state.gate.active_a == 0
                && state.gate.waiters_a == 0
                && self.deferred_b.load(Ordering::Acquire) > 0)
        {
            self.wake.notify_all();
        }
    }

    fn enter_b_with(
        &self,
        tag: &'static str,
        caller: &'static Location<'static>,
        sink: Option<SlowOpSink>,
        threshold_us: u64,
    ) -> u64 {
        let mut state = crate::lock(&self.state);
        if !state.gate.can_enter_b() {
            let wait_start = Instant::now();
            let blocker = GateState::oldest_holder(&state.holders_a);
            let waited = state.gate.begin_wait_b();
            while !state.gate.can_enter_b() {
                state = self
                    .wake
                    .wait(state)
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
            }
            let _ = state.gate.finish_enter_b(waited);
            let acquired = Instant::now();
            let token = state.alloc_token();
            GateState::insert_holder(
                &mut state.holders_b,
                token,
                HolderInfo {
                    tag,
                    loc: caller,
                    since: acquired,
                },
            );
            drop(state);

            let wait_us =
                u64::try_from(acquired.duration_since(wait_start).as_micros()).unwrap_or(u64::MAX);
            if wait_us >= threshold_us {
                record_gate_wait(sink, self.op_b, acquired, wait_us, blocker, caller);
            }
            token
        } else {
            let _ = state.gate.finish_enter_b(false);
            let token = state.alloc_token();
            GateState::insert_holder(
                &mut state.holders_b,
                token,
                HolderInfo {
                    tag,
                    loc: caller,
                    since: Instant::now(),
                },
            );
            token
        }
    }

    /// Side-B entry that strictly defers to active or waiting Side-A callers (live collective
    /// graph launches) without registering `waiters_b` or flipping `prefer_a = false`.
    fn enter_b_prefer_a(&self, tag: &'static str, caller: &'static Location<'static>) -> u64 {
        let mut state = crate::lock(&self.state);
        if state.gate.active_a > 0 || state.gate.waiters_a > 0 {
            self.deferred_b.fetch_add(1, Ordering::AcqRel);
            let _deferred = DeferredDrop(&self.deferred_b);
            while state.gate.active_a > 0 || state.gate.waiters_a > 0 {
                state = self
                    .wake
                    .wait(state)
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
            }
        }
        if !state.gate.can_enter_b() {
            let waited = state.gate.begin_wait_b();
            while !state.gate.can_enter_b() {
                state = self
                    .wake
                    .wait(state)
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
            }
            let _ = state.gate.finish_enter_b(waited);
        } else {
            let _ = state.gate.finish_enter_b(false);
        }
        let token = state.alloc_token();
        GateState::insert_holder(
            &mut state.holders_b,
            token,
            HolderInfo {
                tag,
                loc: caller,
                since: Instant::now(),
            },
        );
        token
    }

    fn exit_b(&self, token: u64) {
        let mut state = crate::lock(&self.state);
        debug_assert!(state.gate.active_b > 0);
        GateState::remove_holder(&mut state.holders_b, token);
        if state.gate.exit_b() {
            self.wake.notify_all();
        }
    }

    /// Defers cleanly on `self.wake` while any Side-A collective submission is active or waiting,
    /// without incrementing `active_b` or `waiters_b` so Side A retains strict priority.
    fn wait_serving_idle(&self) {
        let mut state = crate::lock(&self.state);
        if state.gate.active_a > 0 || state.gate.waiters_a > 0 {
            self.deferred_b.fetch_add(1, Ordering::AcqRel);
            let _deferred = DeferredDrop(&self.deferred_b);
            while state.gate.active_a > 0 || state.gate.waiters_a > 0 {
                state = self
                    .wake
                    .wait(state)
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
            }
        }
    }
}

/// RAII guard balancing `Gate::deferred_b` across condvar waits and unwinds.
struct DeferredDrop<'a>(&'a AtomicUsize);

impl Drop for DeferredDrop<'_> {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::Release);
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
        .and_then(|state| GateState::oldest_holder(&state.holders_b));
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
    /// Per-thread verified lock-order and re-entrancy state (`core::graph_lease::ThreadLockState`).
    static LOCK_STATE: Cell<ThreadLockState> = const { Cell::new(ThreadLockState::new()) };
}

/// RAII guard for an active CUDA stream capture obtained via [`enter_capture`].
///
/// Strictly `!Send` and `!Sync`: must drop on the thread that acquired it.
pub struct CaptureGuard {
    token: Option<u64>,
    _not_send: PhantomData<*const ()>,
}

impl Drop for CaptureGuard {
    fn drop(&mut self) {
        let mut ts = LOCK_STATE.get();
        let release = ts.exit_capture();
        debug_assert!(release.is_ok());
        LOCK_STATE.set(ts);
        if release == Ok(true) {
            CAPTURE_PLAN_GATE.exit_a(self.token);
        }
    }
}

/// RAII guard for a native planning or library-load entry obtained via [`enter_plan`].
///
/// Strictly `!Send` and `!Sync`: must drop on the thread that acquired it.
pub(crate) struct PlanGuard {
    token: Option<u64>,
    _not_send: PhantomData<*const ()>,
}

impl Drop for PlanGuard {
    fn drop(&mut self) {
        let mut ts = LOCK_STATE.get();
        let release = ts.exit_plan();
        debug_assert!(release.is_ok());
        LOCK_STATE.set(ts);
        if release == Ok(true)
            && let Some(token) = self.token
        {
            CAPTURE_PLAN_GATE.exit_b(token);
        }
    }
}

/// Enters the stream-capture side of the capture/plan gate until the returned guard drops.
///
/// Re-entrant on the same thread; concurrent with other threads capturing streams; mutually
/// exclusive with native planning and library loads (`enter_plan`). Must be acquired outside
/// [`enter_driver_op`].
#[track_caller]
pub fn enter_capture() -> CaptureGuard {
    let caller = Location::caller();
    let mut ts = LOCK_STATE.get();
    let outer = ts
        .try_enter_capture()
        .unwrap_or_else(|err| panic!("stream capture violated lock order: {err:?}"));
    let token = if outer {
        Some(CAPTURE_PLAN_GATE.enter_a_with(
            "capture",
            caller,
            None,
            crate::observability::gate_wait_threshold_us(),
        ))
    } else {
        None
    };
    LOCK_STATE.set(ts);
    CaptureGuard {
        token,
        _not_send: PhantomData,
    }
}

/// Enters the planning / library-load side of the capture/plan gate until the returned guard
/// drops, attributing the hold to static `tag` and caller location (`"tag@file:line"`).
#[track_caller]
pub(crate) fn enter_plan(tag: &'static str) -> PlanGuard {
    let caller = Location::caller();
    let mut ts = LOCK_STATE.get();
    let outer = ts
        .try_enter_plan()
        .unwrap_or_else(|err| panic!("planning/library load violated lock order: {err:?}"));
    let token = if outer {
        Some(CAPTURE_PLAN_GATE.enter_b_with(
            tag,
            caller,
            None,
            crate::observability::gate_wait_threshold_us(),
        ))
    } else {
        None
    };
    LOCK_STATE.set(ts);
    PlanGuard {
        token,
        _not_send: PhantomData,
    }
}

/// Returns whether the current thread holds an active stream-capture guard from [`enter_capture`].
pub(crate) fn in_capture() -> bool {
    LOCK_STATE.get().in_capture()
}

/// Runs a native host-side planning callback (`hlse_plan`) under capture/plan mutual exclusion
/// (skipped for scratchless read-only workspace queries already inside stream capture), deferring
/// once to any active foreground [`enter_collective_submit`] before entry without holding
/// [`enter_driver_op`] across the callback.
#[track_caller]
pub(crate) fn run_plan_gated<T>(has_scratch: bool, call: impl FnOnce() -> T) -> T {
    let needs_plan_gate = has_scratch || !in_capture();
    let _plan_gate = needs_plan_gate.then(|| enter_plan("ops_plan"));
    if needs_plan_gate {
        GATE.wait_serving_idle();
    }
    call()
}

/// RAII guard for a driver-syncing CUDA call obtained via [`enter_driver_op`].
///
/// Strictly `!Send` and `!Sync`: must drop on the thread that acquired it.
pub struct DriverOpGuard {
    token: Option<u64>,
    _not_send: PhantomData<*const ()>,
}

impl Drop for DriverOpGuard {
    fn drop(&mut self) {
        let mut ts = LOCK_STATE.get();
        let release = ts.exit_driver_op();
        debug_assert!(release.is_ok());
        LOCK_STATE.set(ts);
        if release == Ok(true)
            && let Some(token) = self.token
        {
            GATE.exit_b(token);
        }
    }
}

/// Enters the driver-operation side of the process-wide gate until the returned guard drops,
/// attributing the hold to static `tag` and caller location (`"tag@file:line"`).
///
/// Re-entrant on the same thread; concurrent with other threads calling `enter_driver_op`;
/// strictly yields priority to collective submission epochs.
#[track_caller]
pub fn enter_driver_op(tag: &'static str) -> DriverOpGuard {
    let caller = Location::caller();
    let mut ts = LOCK_STATE.get();
    let outer = ts
        .try_enter_driver_op()
        .unwrap_or_else(|err| panic!("driver-op entry violated lock order: {err:?}"));
    let token = if outer {
        Some(GATE.enter_b_prefer_a(tag, caller))
    } else {
        None
    };
    LOCK_STATE.set(ts);
    DriverOpGuard {
        token,
        _not_send: PhantomData,
    }
}

/// RAII guard holding `driver_gate` Side A across one `GraphExec::launch` (`cuGraphLaunch`).
pub(crate) struct GraphLaunchGuard {
    token: Option<u64>,
    _not_send: PhantomData<*const ()>,
}

impl Drop for GraphLaunchGuard {
    fn drop(&mut self) {
        if let Some(token) = self.token.take() {
            GATE.exit_a(Some(token));
        }
    }
}

/// Enters `driver_gate` Side A for a `GraphExec::launch` call unless the thread already holds
/// `driver_op` or `capture`.
#[track_caller]
pub(crate) fn enter_graph_launch() -> GraphLaunchGuard {
    let ts = LOCK_STATE.get();
    if ts.driver_op_depth > 0 || ts.in_capture() {
        return GraphLaunchGuard {
            token: None,
            _not_send: PhantomData,
        };
    }
    let token = GATE.enter_a_with(
        "graph_launch",
        Location::caller(),
        None,
        crate::observability::gate_wait_threshold_us(),
    );
    GraphLaunchGuard {
        token: Some(token),
        _not_send: PhantomData,
    }
}

/// Enters one collective submission epoch on the process-wide gate.
///
/// Must be paired with exactly one matching [`exit_collective_submit`] once every local rank of
/// the submitting TP group has returned from `cuGraphLaunch`.
#[track_caller]
pub fn enter_collective_submit() {
    let caller = Location::caller();
    if let Err(err) = LOCK_STATE.get().check_enter_collective_submit() {
        panic!(
            "collective submission must not be entered while holding a driver-op guard: {err:?}"
        );
    }
    let _ = GATE.enter_a_with(
        "collective_submit",
        caller,
        None,
        crate::observability::gate_wait_threshold_us(),
    );
}

/// Exits one collective submission epoch on the process-wide gate, waking any waiting driver ops.
pub fn exit_collective_submit() {
    GATE.exit_a(None);
}

#[cfg(test)]
mod tests {
    use std::panic::Location;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::thread;
    use std::time::{Duration, Instant};

    use super::Gate;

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
                    let tok = gate.enter_a_with("a", Location::caller(), None, u64::MAX);
                    active_submits.fetch_add(1, Ordering::AcqRel);
                    if active_drivers.load(Ordering::Acquire) > 0 {
                        overlap_detected.store(true, Ordering::Release);
                    }
                    active_submits.fetch_sub(1, Ordering::AcqRel);
                    gate.exit_a(Some(tok));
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
                    let tok = gate.enter_b_prefer_a("b", Location::caller());
                    active_drivers.fetch_add(1, Ordering::AcqRel);
                    if active_submits.load(Ordering::Acquire) > 0 {
                        overlap_detected.store(true, Ordering::Release);
                    }
                    active_drivers.fetch_sub(1, Ordering::AcqRel);
                    gate.exit_b(tok);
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
            let tok = g1.enter_b_prefer_a("first", Location::caller());
            b_entered_tx.send(()).unwrap();
            b_release_rx.recv().unwrap();
            g1.exit_b(tok);
        });
        b_entered_rx.recv().unwrap();

        let a_ran = Arc::new(AtomicBool::new(false));
        let a_ran_c = Arc::clone(&a_ran);
        let g2 = Arc::clone(&gate);
        let t2 = thread::spawn(move || {
            let tok = g2.enter_a_with("submit", Location::caller(), None, u64::MAX);
            a_ran_c.store(true, Ordering::Release);
            g2.exit_a(Some(tok));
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
            let tok = g3.enter_b_prefer_a("late", Location::caller());
            if !a_obs.load(Ordering::Acquire) {
                b2_jumped_c.store(true, Ordering::Release);
            }
            g3.exit_b(tok);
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
            let tok = g1.enter_b_prefer_a("cuMemHostAlloc", Location::caller());
            entered_tx.send(()).unwrap();
            release_rx.recv().unwrap();
            g1.exit_b(tok);
        });
        entered_rx.recv().unwrap();

        let g2 = Arc::clone(&gate);
        let waiter = thread::spawn(move || {
            let tok = g2.enter_a_with(
                "collective_submit",
                Location::caller(),
                Some(capture_sink),
                0,
            );
            g2.exit_a(Some(tok));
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
}
