//! Process-wide mutual exclusion between multi-rank collective graph submission and
//! driver-syncing CUDA calls.
//!
//! # Why this gate exists
//!
//! All local tensor-parallel ranks of an engine share one OS process and one NVIDIA CUDA driver
//! instance. Certain driver calls (`cuGraphInstantiateWithFlags`, `cuGraphExecUpdate_v2`,
//! `cuGraphExecDestroy`, `cuGraphDestroy`, `cuMemUnmap`, `cuMemRelease`, `cuMemFree_v2`,
//! `cuMemFreeHost`, `cuMemHostRegister_v2`, `cuMemHostUnregister`, `cuDeviceGraphMemTrim`,
//! `cuLibraryLoadData`, `cuLibraryUnload`, `cuFuncSetAttribute`, and native plan entries) acquire
//! a process-wide CUDA driver lock and may wait for a device to drain before releasing it.
//!
//! If some local ranks have already submitted a collective graph (`cuGraphLaunch`) to their GPUs
//! while a peer rank has not yet submitted that same step, the already-submitted GPUs spin inside
//! NCCL waiting for the lagging peer. If any thread enters one of those driver-syncing calls in
//! that window, it holds the process-wide CUDA driver lock waiting for a spinning GPU to drain,
//! while the lagging peer blocks on the same driver lock before it can submit the matching
//! collective—producing a permanent host/device deadlock.
//!
//! # Invariant
//!
//! Two modes never overlap inside a process:
//!
//! - **Collective submission (`enter_collective_submit` / `exit_collective_submit`)**: held across
//!   a local TP group's collective `cuGraphLaunch` window after all local ranks have arrived at
//!   their pre-launch rendezvous, until every local rank in the group has returned from
//!   `cuGraphLaunch`. Multiple independent TP groups in the same process may submit concurrently.
//! - **Driver operations (`enter_driver_op`)**: held around leaf driver-syncing calls listed above.
//!   Multiple background threads (for example, per-GPU capture threads instantiating graphs or
//!   unmapping segments) may run concurrently with each other while no collective submission is in
//!   flight.
//!
//! Because every collective already queued on any GPU before a driver operation enters has been
//! submitted by all local ranks, every GPU drains in finite time. Strict phase alternation
//! prevents either side from starving the other and prevents staggered background instantiations
//! from daisy-chaining across consecutive decode steps.
//!
//! Lock ordering across the crate is strictly acyclic:
//! `private::lock_device_window(device) < driver_gate < CUDA driver internal locks`.
//! Never call `reclaim::flush()` or perform RPCs while holding a `driver_gate` guard.

use std::cell::Cell;
use std::sync::{Condvar, Mutex};

/// Internal gate counters and phase alternation state.
struct GateState {
    /// Active collective submission epochs across local TP groups.
    submits: usize,
    /// Active driver-syncing CUDA operations across background/reclaim/capture threads.
    driver_ops: usize,
    /// Collective submission epochs waiting for active driver operations to finish.
    submit_waiters: usize,
    /// Driver operations waiting for active collective submissions to finish.
    driver_waiters: usize,
    /// Fairness turn bit used when both sides have waiters: `true` grants the next empty-gate
    /// transition to collective submission; `false` grants it to driver operations.
    prefer_submit: bool,
}

impl GateState {
    const fn new() -> Self {
        Self {
            submits: 0,
            driver_ops: 0,
            submit_waiters: 0,
            driver_waiters: 0,
            prefer_submit: true,
        }
    }
}

/// Process-wide gate instance. Isolated instances are constructed directly in unit tests so tests
/// never interfere with each other or with global state.
struct Gate {
    state: Mutex<GateState>,
    wake: Condvar,
}

impl Gate {
    const fn new() -> Self {
        Self {
            state: Mutex::new(GateState::new()),
            wake: Condvar::new(),
        }
    }

    fn enter_collective_submit(&self) {
        let mut state = crate::lock(&self.state);
        if state.driver_ops > 0 || (state.driver_waiters > 0 && !state.prefer_submit) {
            state.submit_waiters += 1;
            // Once a serving collective is waiting behind an active driver-op burst, prevent
            // newly arriving driver ops from joining that burst and daisy-chaining decode gaps.
            if state.driver_ops > 0 {
                state.prefer_submit = true;
            }
            while state.driver_ops > 0 || (state.driver_waiters > 0 && !state.prefer_submit) {
                state = self
                    .wake
                    .wait(state)
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
            }
            state.submit_waiters -= 1;
        }
        state.submits += 1;
    }

    fn exit_collective_submit(&self) {
        let mut state = crate::lock(&self.state);
        debug_assert!(state.submits > 0);
        state.submits -= 1;
        if state.submits == 0 {
            if state.driver_waiters > 0 {
                state.prefer_submit = false;
                self.wake.notify_all();
            } else if state.submit_waiters > 0 {
                state.prefer_submit = true;
                self.wake.notify_all();
            }
        }
    }

    fn enter_driver_op(&self) {
        let mut state = crate::lock(&self.state);
        if state.submits > 0 || (state.submit_waiters > 0 && state.prefer_submit) {
            state.driver_waiters += 1;
            while state.submits > 0 || (state.submit_waiters > 0 && state.prefer_submit) {
                state = self
                    .wake
                    .wait(state)
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
            }
            state.driver_waiters -= 1;
        }
        state.driver_ops += 1;
    }

    fn exit_driver_op(&self) {
        let mut state = crate::lock(&self.state);
        debug_assert!(state.driver_ops > 0);
        state.driver_ops -= 1;
        if state.driver_ops == 0 {
            if state.submit_waiters > 0 {
                state.prefer_submit = true;
                self.wake.notify_all();
            } else if state.driver_waiters > 0 {
                self.wake.notify_all();
            }
        }
    }
}

static GATE: Gate = Gate::new();

thread_local! {
    /// Re-entrancy depth of [`enter_driver_op`] on the current thread.
    ///
    /// Nested driver-op calls (for instance, a native `hlse_plan` entry that invokes a gated CUDA
    /// helper on the same thread) inherit the outer guard rather than waiting behind a newly
    /// arrived collective submission waiter, which would otherwise self-deadlock.
    static DRIVER_OP_DEPTH: Cell<usize> = const { Cell::new(0) };
}

/// RAII guard for a driver-syncing CUDA call obtained via [`enter_driver_op`].
pub struct DriverOpGuard {
    _private: (),
}

impl Drop for DriverOpGuard {
    fn drop(&mut self) {
        let depth = DRIVER_OP_DEPTH.get();
        debug_assert!(depth > 0);
        let next = depth - 1;
        DRIVER_OP_DEPTH.set(next);
        if next == 0 {
            GATE.exit_driver_op();
        }
    }
}

/// Enters the driver-operation side of the process-wide gate until the returned guard drops.
///
/// Re-entrant on the same thread; concurrent with other threads calling `enter_driver_op`;
/// mutually exclusive with collective submission epochs.
pub fn enter_driver_op() -> DriverOpGuard {
    let depth = DRIVER_OP_DEPTH.get();
    if depth == 0 {
        GATE.enter_driver_op();
    }
    DRIVER_OP_DEPTH.set(depth + 1);
    DriverOpGuard { _private: () }
}

/// Enters one collective submission epoch on the process-wide gate.
///
/// Must be paired with exactly one matching [`exit_collective_submit`] once every local rank of
/// the submitting TP group has returned from `cuGraphLaunch`.
pub fn enter_collective_submit() {
    debug_assert_eq!(
        DRIVER_OP_DEPTH.get(),
        0,
        "collective submission must not be entered while holding a driver-op guard"
    );
    GATE.enter_collective_submit();
}

/// Exits one collective submission epoch on the process-wide gate, waking any waiting driver ops.
pub fn exit_collective_submit() {
    GATE.exit_collective_submit();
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
                    gate.enter_collective_submit();
                    active_submits.fetch_add(1, Ordering::AcqRel);
                    if active_drivers.load(Ordering::Acquire) > 0 {
                        overlap_detected.store(true, Ordering::Release);
                    }
                    thread::yield_now();
                    active_submits.fetch_sub(1, Ordering::AcqRel);
                    gate.exit_collective_submit();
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
                    gate.enter_driver_op();
                    active_drivers.fetch_add(1, Ordering::AcqRel);
                    if active_submits.load(Ordering::Acquire) > 0 {
                        overlap_detected.store(true, Ordering::Release);
                    }
                    thread::yield_now();
                    active_drivers.fetch_sub(1, Ordering::AcqRel);
                    gate.exit_driver_op();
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

        // Thread 1 holds a driver op open.
        let g1 = Arc::clone(&gate);
        let t1 = thread::spawn(move || {
            g1.enter_driver_op();
            first_entered_tx.send(()).unwrap();
            release_first_rx.recv().unwrap();
            g1.exit_driver_op();
        });
        first_entered_rx.recv().unwrap();

        // Thread 2 queues a collective submit behind Thread 1.
        let submit_done = Arc::new(AtomicBool::new(false));
        let submit_done_c = Arc::clone(&submit_done);
        let g2 = Arc::clone(&gate);
        let t2 = thread::spawn(move || {
            g2.enter_collective_submit();
            submit_done_c.store(true, Ordering::Release);
            g2.exit_collective_submit();
        });

        // Wait until the submit thread is registered as a waiter.
        let deadline = Instant::now() + Duration::from_secs(2);
        while crate::lock(&gate.state).submit_waiters == 0 {
            assert!(Instant::now() < deadline, "submit waiter did not register");
            thread::sleep(Duration::from_millis(1));
        }

        // Thread 3 arrives with a late driver op AFTER the submit waiter registered: it must wait
        // for the collective submit rather than jumping ahead and extending the burst.
        let late_driver_ran_before_submit = Arc::new(AtomicBool::new(false));
        let late_flag = Arc::clone(&late_driver_ran_before_submit);
        let submit_done_obs = Arc::clone(&submit_done);
        let g3 = Arc::clone(&gate);
        let t3 = thread::spawn(move || {
            g3.enter_driver_op();
            if !submit_done_obs.load(Ordering::Acquire) {
                late_flag.store(true, Ordering::Release);
            }
            g3.exit_driver_op();
        });

        // Give Thread 3 time to block on the gate.
        let deadline = Instant::now() + Duration::from_secs(2);
        while crate::lock(&gate.state).driver_waiters == 0 {
            assert!(Instant::now() < deadline, "late driver op did not block");
            thread::sleep(Duration::from_millis(1));
        }

        // Releasing Thread 1 must grant the turn to Thread 2 (collective submit) before Thread 3.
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
}
