//! Process-wide mutual exclusion between multi-rank collective graph submission and
//! driver-syncing CUDA calls, plus mutual exclusion between stream capture and native planning.
//!
//! Stateless OS wrapper (`Mutex` + `Condvar` + `thread_local!`) executing the Verus- and
//! TLAPS-verified [`hlse_core::graph_lease::gate::BipartiteGate`] and
//! [`hlse_core::graph_lease::gate::ThreadLockState`] state machines.
//!
//! Lock ordering across the crate is strictly acyclic:
//! `capture_plan_gate < private::lock_device_window(device) < driver_gate < CUDA driver locks`.
//! Never call `reclaim::flush()` or perform RPCs while holding a `driver_gate` guard.

use std::cell::Cell;
use std::sync::{Condvar, Mutex};

use hlse_core::graph_lease::{BipartiteGate, ThreadLockState};

/// Process-wide OS condition-variable wrapper over the verified [`BipartiteGate`] state machine.
struct Gate {
    state: Mutex<BipartiteGate>,
    wake: Condvar,
    /// Side-B callers deferring on `wake` without registering `waiters_b` so Side A retains
    /// strict priority (`enter_b_prefer_a`). Checked on `exit_a` to avoid syscalls when zero.
    deferred_b: std::sync::atomic::AtomicUsize,
}

impl Gate {
    const fn new() -> Self {
        Self {
            state: Mutex::new(BipartiteGate::new()),
            wake: Condvar::new(),
            deferred_b: std::sync::atomic::AtomicUsize::new(0),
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
                && self.deferred_b.load(std::sync::atomic::Ordering::Acquire) > 0)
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
            self.deferred_b
                .fetch_add(1, std::sync::atomic::Ordering::AcqRel);
            while state.active_a > 0 || state.waiters_a > 0 {
                state = self
                    .wake
                    .wait(state)
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
            }
            self.deferred_b
                .fetch_sub(1, std::sync::atomic::Ordering::Release);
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
}

static GATE: Gate = Gate::new();
static CAPTURE_PLAN_GATE: Gate = Gate::new();

thread_local! {
    /// Per-thread verified lock-order and re-entrancy state (`core::graph_lease::ThreadLockState`).
    static LOCK_STATE: Cell<ThreadLockState> = const { Cell::new(ThreadLockState::new()) };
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
}
