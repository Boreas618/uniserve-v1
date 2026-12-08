//! Process-wide serving-priority synchronization between multi-rank collective graph submission,
//! heavy background RM/VMM/planning/instantiation work, and driver-syncing CUDA calls, plus
//! mutual exclusion between stream capture and native planning.
//!
//! Stateless OS wrappers (`Mutex` + `Condvar` + `thread_local!`) executing the Verus- and
//! TLAPS-verified [`hlse_core::graph_lease::gate::BipartiteGate`] and
//! [`hlse_core::graph_lease::gate::ThreadLockState`] state machines, paired with a process-wide
//! single-lane serving-priority background gate ([`enter_background`] / [`try_enter_background`]).
//!
//! Lock ordering across the crate is strictly acyclic:
//! `background_lane < capture_plan_gate < private::lock_device_window(device) < driver_gate < CUDA driver locks`.
//! Never call `reclaim::flush()` or perform RPCs while holding a `driver_gate` guard.

use std::cell::Cell;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Condvar, Mutex};

use hlse_core::graph_lease::{BipartiteGate, ThreadLockState};

/// Process-wide OS condition-variable wrapper over the verified [`BipartiteGate`] state machine.
struct Gate {
    state: Mutex<BipartiteGate>,
    wake: Condvar,
    /// Side-B callers deferring on `wake` without registering `waiters_b` so Side A retains
    /// strict priority (`enter_b_prefer_a` and `wait_serving_idle`). Checked on `exit_a` to avoid
    /// syscalls when zero.
    deferred_b: AtomicUsize,
}

impl Gate {
    const fn new() -> Self {
        Self {
            state: Mutex::new(BipartiteGate::new()),
            wake: Condvar::new(),
            deferred_b: AtomicUsize::new(0),
        }
    }

    fn enter_a(&self) {
        let mut state = crate::lock(&self.state);
        if !state.can_enter_a() {
            let waited = state.begin_wait_a();
            while !state.can_enter_a() {
                state = self
                    .wake
                    .wait(state)
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
            }
            let _ = state.finish_enter_a(waited);
        } else {
            let _ = state.finish_enter_a(false);
        }
    }

    fn exit_a(&self) {
        let mut state = crate::lock(&self.state);
        debug_assert!(state.active_a > 0);
        if state.exit_a()
            || (state.active_a == 0
                && state.waiters_a == 0
                && self.deferred_b.load(Ordering::Acquire) > 0)
        {
            self.wake.notify_all();
        }
    }

    fn enter_b(&self) {
        let mut state = crate::lock(&self.state);
        if !state.can_enter_b() {
            let waited = state.begin_wait_b();
            while !state.can_enter_b() {
                state = self
                    .wake
                    .wait(state)
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
            }
            let _ = state.finish_enter_b(waited);
        } else {
            let _ = state.finish_enter_b(false);
        }
    }

    /// Side-B entry that strictly defers to active or waiting Side-A callers (live collective
    /// graph launches) without registering `waiters_b` or flipping `prefer_a = false`.
    ///
    /// Deadlock-free because a thread looping here has not incremented `active_b` or `waiters_b`,
    /// exerting zero blocking on `can_enter_a()`, and every Side-A exit calls `notify_all()`.
    fn enter_b_prefer_a(&self) {
        let mut state = crate::lock(&self.state);
        if state.active_a > 0 || state.waiters_a > 0 {
            self.deferred_b.fetch_add(1, Ordering::AcqRel);
            while state.active_a > 0 || state.waiters_a > 0 {
                state = self
                    .wake
                    .wait(state)
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
            }
            self.deferred_b.fetch_sub(1, Ordering::Release);
        }
        if !state.can_enter_b() {
            let waited = state.begin_wait_b();
            while !state.can_enter_b() {
                state = self
                    .wake
                    .wait(state)
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
            }
            let _ = state.finish_enter_b(waited);
        } else {
            let _ = state.finish_enter_b(false);
        }
    }

    fn exit_b(&self) {
        let mut state = crate::lock(&self.state);
        debug_assert!(state.active_b > 0);
        if state.exit_b() {
            self.wake.notify_all();
        }
    }

    /// Defers cleanly on `self.wake` while any Side-A collective submission is active or waiting,
    /// without incrementing `active_b` or `waiters_b` so Side A retains strict priority.
    /// Returns `false` if `cancelled` becomes `true` before Side A drains.
    fn wait_serving_idle(&self, cancelled: Option<&AtomicBool>) -> bool {
        let mut state = crate::lock(&self.state);
        if cancelled.is_some_and(|flag| flag.load(Ordering::Acquire)) {
            return false;
        }
        if state.active_a > 0 || state.waiters_a > 0 {
            self.deferred_b.fetch_add(1, Ordering::AcqRel);
            struct DeferredDrop<'a>(&'a AtomicUsize);
            impl Drop for DeferredDrop<'_> {
                fn drop(&mut self) {
                    self.0.fetch_sub(1, Ordering::Release);
                }
            }
            let _deferred = DeferredDrop(&self.deferred_b);
            while state.active_a > 0 || state.waiters_a > 0 {
                if cancelled.is_some_and(|flag| flag.load(Ordering::Acquire)) {
                    return false;
                }
                state = self
                    .wake
                    .wait(state)
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
            }
        }
        !cancelled.is_some_and(|flag| flag.load(Ordering::Acquire))
    }

    fn notify_waiters(&self) {
        let _state = crate::lock(&self.state);
        self.wake.notify_all();
    }
}

/// Process-wide single-lane serialization for heavy background RM/VMM/planning/instantiation work.
struct BackgroundLane {
    active: Mutex<bool>,
    wake: Condvar,
}

impl BackgroundLane {
    const fn new() -> Self {
        Self {
            active: Mutex::new(false),
            wake: Condvar::new(),
        }
    }

    fn acquire(&self, cancelled: Option<&AtomicBool>) -> bool {
        let mut active = crate::lock(&self.active);
        while *active {
            if cancelled.is_some_and(|flag| flag.load(Ordering::Acquire)) {
                return false;
            }
            active = self
                .wake
                .wait(active)
                .unwrap_or_else(std::sync::PoisonError::into_inner);
        }
        if cancelled.is_some_and(|flag| flag.load(Ordering::Acquire)) {
            return false;
        }
        *active = true;
        true
    }

    fn release(&self) {
        let mut active = crate::lock(&self.active);
        debug_assert!(*active);
        *active = false;
        self.wake.notify_all();
    }

    fn notify_all(&self) {
        let _active = crate::lock(&self.active);
        self.wake.notify_all();
    }
}

static BACKGROUND_LANE: BackgroundLane = BackgroundLane::new();
static GATE: Gate = Gate::new();
static CAPTURE_PLAN_GATE: Gate = Gate::new();

thread_local! {
    /// Per-thread verified lock-order and re-entrancy state (`core::graph_lease::ThreadLockState`).
    static LOCK_STATE: Cell<ThreadLockState> = const { Cell::new(ThreadLockState::new()) };
    /// Per-thread re-entrancy depth for the single-lane serving-priority background gate.
    static BG_DEPTH: Cell<usize> = const { Cell::new(0) };
}

/// RAII guard for the process-wide single-lane serving-priority background driver lane obtained
/// via [`enter_background`] or [`try_enter_background`].
///
/// Serializes heavy background RM/VMM/planning/instantiation work to one active operation across
/// all local ranks and co-resident slots while deferring to active or waiting serving collective
/// submissions ([`enter_collective_submit`]) via condvar notification without blind sleeping.
///
/// Re-entrant on the same thread. Must be acquired outside [`enter_capture`], [`enter_plan`],
/// `private::lock_device_window`, [`enter_driver_op`], and [`enter_collective_submit`].
pub struct BackgroundGuard {
    _private: (),
}

impl Drop for BackgroundGuard {
    fn drop(&mut self) {
        let depth = BG_DEPTH.get();
        debug_assert!(depth > 0);
        let next = depth.saturating_sub(1);
        BG_DEPTH.set(next);
        if next == 0 {
            BACKGROUND_LANE.release();
        }
    }
}

fn enter_background_inner(cancelled: Option<&AtomicBool>) -> Option<BackgroundGuard> {
    let depth = BG_DEPTH.get();
    if depth > 0 {
        debug_assert!(depth < usize::MAX, "background lane re-entrancy overflow");
        BG_DEPTH.set(depth + 1);
        return Some(BackgroundGuard { _private: () });
    }

    let ts = LOCK_STATE.get();
    debug_assert!(
        ts.capture_depth == 0 && ts.plan_depth == 0 && ts.driver_op_depth == 0,
        "background lane violated lock order (must be acquired outside capture/plan/driver_op): {ts:?}"
    );
    if cancelled.is_some_and(|flag| flag.load(Ordering::Acquire)) {
        return None;
    }

    if !BACKGROUND_LANE.acquire(cancelled) {
        return None;
    }
    BG_DEPTH.set(1);
    let guard = BackgroundGuard { _private: () };

    // Defer cleanly on `GATE` if a live serving collective submission is active or waiting,
    // releasing `BACKGROUND_LANE` automatically via `guard` if cancelled while waiting.
    if !GATE.wait_serving_idle(cancelled) {
        drop(guard);
        return None;
    }
    Some(guard)
}

/// Enters the process-wide single-lane serving-priority background driver lane unconditionally.
///
/// Re-entrant on the same thread. Defers via condvar whenever serving collective submissions are
/// active or waiting.
pub fn enter_background() -> BackgroundGuard {
    #[expect(
        clippy::expect_used,
        reason = "unconditional enter_background passes cancelled = None and cannot return None"
    )]
    enter_background_inner(None).expect("unconditional background entry cannot cancel")
}

/// Enters the process-wide single-lane serving-priority background driver lane unless `cancelled`
/// becomes `true` before the lane is acquired (returning `None` on cancellation).
///
/// Re-entrant on the same thread: nested calls on a thread already holding [`BackgroundGuard`]
/// always succeed. Call [`notify_background_waiters`] after setting `cancelled` to wake parked
/// threads immediately without polling.
pub fn try_enter_background(cancelled: &AtomicBool) -> Option<BackgroundGuard> {
    enter_background_inner(Some(cancelled))
}

/// Wakes any thread currently waiting in [`try_enter_background`] so a newly-set `cancelled` flag
/// is observed immediately without polling or sleep.
pub fn notify_background_waiters() {
    BACKGROUND_LANE.notify_all();
    GATE.notify_waiters();
}

/// RAII guard for an active CUDA stream capture obtained via [`enter_capture`].
pub struct CaptureGuard {
    _private: (),
}

impl Drop for CaptureGuard {
    fn drop(&mut self) {
        let mut ts = LOCK_STATE.get();
        let release = ts.exit_capture();
        debug_assert!(release.is_ok());
        LOCK_STATE.set(ts);
        if release == Ok(true) {
            CAPTURE_PLAN_GATE.exit_a();
        }
    }
}

/// RAII guard for a native planning or library-load entry obtained via [`enter_plan`].
pub struct PlanGuard {
    _private: (),
}

impl Drop for PlanGuard {
    fn drop(&mut self) {
        let mut ts = LOCK_STATE.get();
        let release = ts.exit_plan();
        debug_assert!(release.is_ok());
        LOCK_STATE.set(ts);
        if release == Ok(true) {
            CAPTURE_PLAN_GATE.exit_b();
        }
    }
}

/// Enters the stream-capture side of the capture/plan gate until the returned guard drops.
///
/// Re-entrant on the same thread; concurrent with other threads capturing streams; mutually
/// exclusive with [`enter_plan`]. Must be acquired outside [`enter_driver_op`].
pub fn enter_capture() -> CaptureGuard {
    let mut ts = LOCK_STATE.get();
    let outer = ts.try_enter_capture();
    debug_assert!(
        outer.is_ok(),
        "stream capture violated lock order: {outer:?}"
    );
    if outer == Ok(true) {
        CAPTURE_PLAN_GATE.enter_a();
    }
    LOCK_STATE.set(ts);
    CaptureGuard { _private: () }
}

/// Enters the planning / library-load side of the capture/plan gate until the returned guard
/// drops.
///
/// Re-entrant on the same thread; concurrent with other planning threads; mutually exclusive with
/// active stream captures ([`enter_capture`]). Must be acquired outside [`enter_driver_op`].
pub fn enter_plan() -> PlanGuard {
    let mut ts = LOCK_STATE.get();
    let outer = ts.try_enter_plan();
    debug_assert!(
        outer.is_ok(),
        "planning/library load violated lock order: {outer:?}"
    );
    if outer == Ok(true) {
        CAPTURE_PLAN_GATE.enter_b();
    }
    LOCK_STATE.set(ts);
    PlanGuard { _private: () }
}

/// Returns whether the current thread holds an active stream-capture guard from [`enter_capture`].
pub fn in_capture() -> bool {
    LOCK_STATE.get().in_capture()
}

/// RAII guard for a driver-syncing CUDA call obtained via [`enter_driver_op`].
pub struct DriverOpGuard {
    _private: (),
}

impl Drop for DriverOpGuard {
    fn drop(&mut self) {
        let mut ts = LOCK_STATE.get();
        let release = ts.exit_driver_op();
        debug_assert!(release.is_ok());
        LOCK_STATE.set(ts);
        if release == Ok(true) {
            GATE.exit_b();
        }
    }
}

/// Enters the driver-operation side of the process-wide gate until the returned guard drops.
///
/// Re-entrant on the same thread; concurrent with other threads calling `enter_driver_op`;
/// mutually exclusive with collective submission epochs.
pub fn enter_driver_op() -> DriverOpGuard {
    let mut ts = LOCK_STATE.get();
    let outer = ts.try_enter_driver_op();
    debug_assert!(outer.is_ok(), "driver-op entry failed: {outer:?}");
    if outer == Ok(true) {
        GATE.enter_b_prefer_a();
    }
    LOCK_STATE.set(ts);
    DriverOpGuard { _private: () }
}

/// Enters one collective submission epoch on the process-wide gate.
///
/// Must be paired with exactly one matching [`exit_collective_submit`] once every local rank of
/// the submitting TP group has returned from `cuGraphLaunch`.
pub fn enter_collective_submit() {
    debug_assert!(
        BG_DEPTH.get() == 0,
        "collective submission must not be entered while holding a background-lane guard"
    );
    let check = LOCK_STATE.get().check_enter_collective_submit();
    debug_assert!(
        check.is_ok(),
        "collective submission must not be entered while holding a driver-op guard: {check:?}"
    );
    GATE.enter_a();
}

/// Exits one collective submission epoch on the process-wide gate, waking any waiting driver ops.
pub fn exit_collective_submit() {
    GATE.exit_a();
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::thread;
    use std::time::{Duration, Instant};

    use super::Gate;

    #[test]
    fn collective_submit_and_driver_ops_are_strictly_mutually_exclusive() {
        let gate = Arc::new(Gate::new());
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
                    gate.enter_a();
                    active_submits.fetch_add(1, Ordering::AcqRel);
                    if active_drivers.load(Ordering::Acquire) > 0 {
                        overlap_detected.store(true, Ordering::Release);
                    }
                    thread::yield_now();
                    active_submits.fetch_sub(1, Ordering::AcqRel);
                    gate.exit_a();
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
                    gate.enter_b();
                    active_drivers.fetch_add(1, Ordering::AcqRel);
                    if active_submits.load(Ordering::Acquire) > 0 {
                        overlap_detected.store(true, Ordering::Release);
                    }
                    thread::yield_now();
                    active_drivers.fetch_sub(1, Ordering::AcqRel);
                    gate.exit_b();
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
    fn staggered_driver_ops_do_not_starve_waiting_collective_submit() {
        let gate = Arc::new(Gate::new());
        let (first_entered_tx, first_entered_rx) = std::sync::mpsc::sync_channel(1);
        let (release_first_tx, release_first_rx) = std::sync::mpsc::sync_channel(1);

        let g1 = Arc::clone(&gate);
        let t1 = thread::spawn(move || {
            g1.enter_b();
            first_entered_tx.send(()).unwrap();
            release_first_rx.recv().unwrap();
            g1.exit_b();
        });
        first_entered_rx.recv().unwrap();

        let submit_done = Arc::new(AtomicBool::new(false));
        let submit_done_c = Arc::clone(&submit_done);
        let g2 = Arc::clone(&gate);
        let t2 = thread::spawn(move || {
            g2.enter_a();
            submit_done_c.store(true, Ordering::Release);
            g2.exit_a();
        });

        let deadline = Instant::now() + Duration::from_secs(2);
        while crate::lock(&gate.state).waiters_a == 0 {
            assert!(Instant::now() < deadline, "submit waiter did not register");
            thread::sleep(Duration::from_millis(1));
        }

        let late_driver_ran_before_submit = Arc::new(AtomicBool::new(false));
        let late_flag = Arc::clone(&late_driver_ran_before_submit);
        let submit_done_obs = Arc::clone(&submit_done);
        let g3 = Arc::clone(&gate);
        let t3 = thread::spawn(move || {
            g3.enter_b();
            if !submit_done_obs.load(Ordering::Acquire) {
                late_flag.store(true, Ordering::Release);
            }
            g3.exit_b();
        });

        let deadline = Instant::now() + Duration::from_secs(2);
        while crate::lock(&gate.state).waiters_b == 0 {
            assert!(Instant::now() < deadline, "late driver op did not block");
            thread::sleep(Duration::from_millis(1));
        }

        release_first_tx.send(()).unwrap();
        t1.join().unwrap();
        t2.join().unwrap();
        t3.join().unwrap();

        assert!(
            !late_driver_ran_before_submit.load(Ordering::Acquire),
            "late driver op jumped ahead of waiting collective submit"
        );
    }

    #[test]
    fn reentrant_enter_driver_op_does_not_self_deadlock() {
        let outer = super::enter_driver_op();
        let inner = super::enter_driver_op();
        drop(inner);
        drop(outer);
    }

    #[test]
    fn capture_and_plan_guards_are_reentrant_and_mutually_exclusive() {
        assert!(!super::in_capture());
        {
            let outer = super::enter_capture();
            assert!(super::in_capture());
            let inner = super::enter_capture();
            assert!(super::in_capture());
            drop(inner);
            assert!(super::in_capture());
            drop(outer);
        }
        assert!(!super::in_capture());

        {
            let outer = super::enter_plan();
            let inner = super::enter_plan();
            drop(inner);
            drop(outer);
        }

        let active_captures = Arc::new(AtomicUsize::new(0));
        let active_plans = Arc::new(AtomicUsize::new(0));
        let overlap = Arc::new(AtomicBool::new(false));
        let mut handles = Vec::new();
        for _ in 0..3 {
            let ac = Arc::clone(&active_captures);
            let ap = Arc::clone(&active_plans);
            let ov = Arc::clone(&overlap);
            handles.push(thread::spawn(move || {
                for _ in 0..200 {
                    let _g = super::enter_capture();
                    ac.fetch_add(1, Ordering::AcqRel);
                    if ap.load(Ordering::Acquire) > 0 {
                        ov.store(true, Ordering::Release);
                    }
                    thread::yield_now();
                    ac.fetch_sub(1, Ordering::AcqRel);
                }
            }));
        }
        for _ in 0..3 {
            let ac = Arc::clone(&active_captures);
            let ap = Arc::clone(&active_plans);
            let ov = Arc::clone(&overlap);
            handles.push(thread::spawn(move || {
                for _ in 0..200 {
                    let _g = super::enter_plan();
                    ap.fetch_add(1, Ordering::AcqRel);
                    if ac.load(Ordering::Acquire) > 0 {
                        ov.store(true, Ordering::Release);
                    }
                    thread::yield_now();
                    ap.fetch_sub(1, Ordering::AcqRel);
                }
            }));
        }
        for h in handles {
            h.join().expect("worker completed cleanly");
        }
        assert!(
            !overlap.load(Ordering::Acquire),
            "capture and plan overlapped"
        );
    }

    #[test]
    fn prefer_a_driver_op_never_blocks_waiting_collective_submit() {
        let gate = Arc::new(Gate::new());
        let (b_entered_tx, b_entered_rx) = std::sync::mpsc::sync_channel(1);
        let (b_release_tx, b_release_rx) = std::sync::mpsc::sync_channel(1);

        let g1 = Arc::clone(&gate);
        let t1 = thread::spawn(move || {
            g1.enter_b_prefer_a();
            b_entered_tx.send(()).unwrap();
            b_release_rx.recv().unwrap();
            g1.exit_b();
        });
        b_entered_rx.recv().unwrap();

        let a_ran = Arc::new(AtomicBool::new(false));
        let a_ran_c = Arc::clone(&a_ran);
        let g2 = Arc::clone(&gate);
        let t2 = thread::spawn(move || {
            g2.enter_a();
            a_ran_c.store(true, Ordering::Release);
            g2.exit_a();
        });

        let deadline = Instant::now() + Duration::from_secs(2);
        while crate::lock(&gate.state).waiters_a == 0 {
            assert!(Instant::now() < deadline, "side A waiter did not register");
            thread::sleep(Duration::from_millis(1));
        }

        let b2_jumped = Arc::new(AtomicBool::new(false));
        let b2_jumped_c = Arc::clone(&b2_jumped);
        let a_obs = Arc::clone(&a_ran);
        let g3 = Arc::clone(&gate);
        let t3 = thread::spawn(move || {
            g3.enter_b_prefer_a();
            if !a_obs.load(Ordering::Acquire) {
                b2_jumped_c.store(true, Ordering::Release);
            }
            g3.exit_b();
        });

        // Give `t3` time to park on `waiters_a > 0`; it must NOT register `waiters_b` or flip
        // `prefer_a` while Side A is waiting.
        thread::sleep(Duration::from_millis(5));
        assert_eq!(crate::lock(&gate.state).waiters_b, 0);

        b_release_tx.send(()).unwrap();
        t1.join().unwrap();
        t2.join().unwrap();
        t3.join().unwrap();
        assert!(!b2_jumped.load(Ordering::Acquire));
    }

    #[test]
    fn background_lane_serializes_concurrent_ops_and_is_reentrant() {
        {
            let outer = super::enter_background();
            let cancelled = AtomicBool::new(true);
            // Nested re-entry succeeds even if an inner cancel flag is set, and obeys lock order
            // with `enter_plan` and `enter_driver_op`.
            let inner = super::try_enter_background(&cancelled);
            assert!(inner.is_some());
            {
                let _plan = super::enter_plan();
                let _driver = super::enter_driver_op();
            }
            drop(inner);
            drop(outer);
        }

        let active = Arc::new(AtomicUsize::new(0));
        let peak = Arc::new(AtomicUsize::new(0));
        let completed = Arc::new(AtomicUsize::new(0));

        let handles: Vec<_> = (0..4)
            .map(|_| {
                let active = Arc::clone(&active);
                let peak = Arc::clone(&peak);
                let completed = Arc::clone(&completed);
                thread::spawn(move || {
                    for _ in 0..40 {
                        let _bg = super::enter_background();
                        let now = active.fetch_add(1, Ordering::AcqRel) + 1;
                        peak.fetch_max(now, Ordering::AcqRel);
                        thread::yield_now();
                        active.fetch_sub(1, Ordering::AcqRel);
                        completed.fetch_add(1, Ordering::AcqRel);
                    }
                })
            })
            .collect();

        for h in handles {
            h.join().unwrap();
        }
        assert_eq!(completed.load(Ordering::Acquire), 160);
        assert_eq!(
            peak.load(Ordering::Acquire),
            1,
            "background lane must serialize heavy RM/planning ops to one active thread"
        );
    }

    #[test]
    fn background_lane_defers_to_active_serving_and_wakes_on_cancel() {
        use super::BackgroundLane;

        // Exercise isolated `Gate` + `BackgroundLane` instances so parallel lib tests sharing the
        // process-wide `GATE` can never perturb timing assertions.
        let gate = Arc::new(Gate::new());
        let lane = Arc::new(BackgroundLane::new());

        // 1. Serving priority: a background thread that acquired the lane defers cleanly on
        // `gate.wait_serving_idle` while Side A is active, and proceeds as soon as Side A exits.
        gate.enter_a();
        let bg_entered = Arc::new(AtomicBool::new(false));
        let bg_entered_c = Arc::clone(&bg_entered);
        let g1 = Arc::clone(&gate);
        let l1 = Arc::clone(&lane);
        let waiter = thread::spawn(move || {
            assert!(l1.acquire(None));
            assert!(g1.wait_serving_idle(None));
            bg_entered_c.store(true, Ordering::Release);
            l1.release();
        });
        let deadline = Instant::now() + Duration::from_secs(2);
        while gate.deferred_b.load(Ordering::Acquire) == 0 {
            assert!(
                Instant::now() < deadline,
                "background waiter did not park on gate"
            );
            thread::sleep(Duration::from_millis(1));
        }
        assert!(
            !bg_entered.load(Ordering::Acquire),
            "background lane entered while serving collective submit was active"
        );
        gate.exit_a();
        waiter.join().unwrap();
        assert!(bg_entered.load(Ordering::Acquire));

        // 2. Cancellation while blocked behind active serving wakes immediately via
        // `notify_waiters()` without leaving `deferred_b` or `lane` wedged.
        gate.enter_a();
        let cancelled = Arc::new(AtomicBool::new(false));
        let cancel_c = Arc::clone(&cancelled);
        let g2 = Arc::clone(&gate);
        let l2 = Arc::clone(&lane);
        let cancel_waiter = thread::spawn(move || {
            if !l2.acquire(Some(&cancel_c)) {
                return false;
            }
            let ok = g2.wait_serving_idle(Some(&cancel_c));
            l2.release();
            ok
        });
        let deadline = Instant::now() + Duration::from_secs(2);
        while gate.deferred_b.load(Ordering::Acquire) == 0 {
            assert!(
                Instant::now() < deadline,
                "cancellable waiter did not park on gate"
            );
            thread::sleep(Duration::from_millis(1));
        }
        cancelled.store(true, Ordering::Release);
        gate.notify_waiters();
        assert!(
            !cancel_waiter.join().unwrap(),
            "cancelled wait_serving_idle must return false"
        );
        assert_eq!(gate.deferred_b.load(Ordering::Acquire), 0);
        gate.exit_a();

        // 3. Cancellation while queued behind an active background holder also wakes immediately
        // through the public `try_enter_background` + `notify_background_waiters` entry points.
        let holder_guard = super::enter_background();
        let cancelled2 = Arc::new(AtomicBool::new(false));
        let cancel2_c = Arc::clone(&cancelled2);
        let queued_waiter =
            thread::spawn(move || super::try_enter_background(&cancel2_c).is_some());
        thread::sleep(Duration::from_millis(5));
        cancelled2.store(true, Ordering::Release);
        super::notify_background_waiters();
        assert!(
            !queued_waiter.join().unwrap(),
            "cancelled queued try_enter_background must return None"
        );
        drop(holder_guard);

        let _post = super::enter_background();
    }
}
