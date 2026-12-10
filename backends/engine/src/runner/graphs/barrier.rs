//! Two-tier collective launch barrier aligning local tensor-parallel workers immediately before
//! `cuGraphLaunch` and coordinating with [`platform::driver_gate`].
//!
//! # Why unbounded rendezvous + `driver_gate` are both required
//!
//! 1. Without host alignment, workers in a local TP group can enter `cuGraphLaunch` 50–900 µs
//!    apart (for example when one rank is issuing host-offload copies in `start_copies` or
//!    experiencing OS scheduling jitter). If early ranks proceed past the barrier and submit a
//!    4-GPU collective graph while a peer rank has not yet submitted that step, the already
//!    submitted GPUs spin inside NCCL waiting for the lagging peer.
//! 2. If any background thread (`capture`, `cuda-reclaim`, VMM unmap/release, or native planning)
//!    then enters a driver-syncing CUDA call (`cuGraphInstantiateWithFlags`, `cuMemUnmap`,
//!    `cuGraphExecDestroy`, etc.), NVIDIA's driver holds its process-wide lock while draining the
//!    spinning GPU, which blocks the lagging peer's next CUDA call—causing a permanent deadlock.
//!
//! Therefore, local TP ranks perform a **mandatory rendezvous** (no timeout fallback into a
//! partial collective): early ranks park directly on a `Condvar` until all local ranks arrive.
//! Only once **all** local ranks have arrived does the last arriving rank enter
//! [`platform::driver_gate::enter_collective_submit`] (waiting for any active driver-syncing call
//! to drain already-complete GPU steps) before releasing all ranks into `cuGraphLaunch` together.
//! Each rank holds a [`LaunchPermit`] across `cuGraphLaunch`; the last permit dropped exits
//! `driver_gate`.
//!
//! If any worker fails before reaching `replay`, hits a sticky CUDA error, or exits/retires, it
//! calls [`LaunchBarrier::abort_step`] or [`LaunchBarrier::close`] so waiting peers wake up
//! immediately with an error instead of launching a partial collective or hanging.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicU8, AtomicU32, Ordering};
use std::sync::{Arc, Condvar, Mutex};

use crate::error::{Error, Result};
use service::{lock, wait};

const GATHERING: u8 = 0;
const RELEASED: u8 = 1;
const ABORTED: u8 = 2;

/// Gate acquisition mode for a barrier epoch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum EpochKind {
    /// Captured graph replay (`cuGraphLaunch`): acquires `GATE (Side A)` only so background stream
    /// capture (`CAPTURE_PLAN_GATE Side A`) can proceed concurrently.
    GraphLaunch,
    /// Eager multi-rank collective forward: acquires `CAPTURE_PLAN_GATE (Side B) -> GATE (Side A)`
    /// in strict acyclic order and marks every participating rank thread via
    /// [`platform::driver_gate::enter_collective_eager_participant`] so internal `run_plan_gated`
    /// calls run directly under the group's held gates without AB-BA deadlock or self-blocking.
    Eager,
}

/// Per-step rendezvous state shared by the local ranks of one TP group.
struct Epoch {
    step: u64,
    kind: EpochKind,
    arrived: AtomicU32,
    /// Lifecycle state: [`GATHERING`] -> [`RELEASED`] (collective gate acquired) or [`ABORTED`].
    status: AtomicU8,
    /// Ranks that have not yet finished launching after [`RELEASED`]; the drop that brings this
    /// to zero releases the group's `driver_gate` token(s).
    remaining: AtomicU32,
    /// Exact group gate tokens held for [`EpochKind::Eager`] from `RELEASED` until `remaining`
    /// reaches zero.
    eager_token: Mutex<Option<platform::driver_gate::CollectiveEagerToken>>,
}

impl Epoch {
    fn new(step: u64, kind: EpochKind, parties: u32) -> Self {
        Self {
            step,
            kind,
            arrived: AtomicU32::new(0),
            status: AtomicU8::new(GATHERING),
            remaining: AtomicU32::new(parties),
            eager_token: Mutex::new(None),
        }
    }

    fn aborted(step: u64) -> Self {
        Self {
            step,
            kind: EpochKind::GraphLaunch,
            arrived: AtomicU32::new(0),
            status: AtomicU8::new(ABORTED),
            remaining: AtomicU32::new(0),
            eager_token: Mutex::new(None),
        }
    }

    fn is_reclaimable(&self) -> bool {
        match self.status.load(Ordering::Acquire) {
            ABORTED => true,
            RELEASED => self.remaining.load(Ordering::Acquire) == 0,
            _ => false,
        }
    }
}

struct BarrierState {
    closed: bool,
    epochs: VecDeque<Arc<Epoch>>,
}

/// RAII permit held by one local TP rank across `cuGraphLaunch` or eager collective execution.
///
/// For eager epochs, holds a thread-local [`platform::driver_gate::CollectiveEagerParticipant`]
/// mark that is cleared before decrementing `epoch.remaining`. The last permit of an epoch
/// dropped releases the group's token(s) in [`platform::driver_gate`], unblocking any waiting
/// driver-syncing calls and stream captures.
pub(crate) struct LaunchPermit {
    participant: Option<platform::driver_gate::CollectiveEagerParticipant>,
    solo_eager: Option<platform::driver_gate::CollectiveEagerScope>,
    epoch: Option<Arc<Epoch>>,
}

impl Drop for LaunchPermit {
    fn drop(&mut self) {
        // Clear this thread's participation mark strictly BEFORE releasing the shared group
        // gates so no thread can observe `in_collective_eager()` after group exit.
        drop(self.participant.take());
        drop(self.solo_eager.take());
        if let Some(epoch) = self.epoch.take()
            && epoch.remaining.fetch_sub(1, Ordering::AcqRel) == 1
        {
            match epoch.kind {
                EpochKind::GraphLaunch => platform::driver_gate::exit_collective_submit(),
                EpochKind::Eager => {
                    if let Some(token) = lock(&epoch.eager_token).take() {
                        platform::driver_gate::exit_collective_eager_group(token);
                    }
                }
            }
        }
    }
}

/// Step-tagged collective launch barrier shared by the local ranks of a worker group.
pub(crate) struct LaunchBarrier {
    parties: u32,
    state: Mutex<BarrierState>,
    wake: Condvar,
}

impl LaunchBarrier {
    /// Creates a barrier for `parties` local ranks.
    pub(crate) fn new(parties: u32) -> Self {
        Self {
            parties,
            state: Mutex::new(BarrierState {
                closed: false,
                epochs: VecDeque::with_capacity(8),
            }),
            wake: Condvar::new(),
        }
    }

    /// Rendezvous all `parties` local ranks on `step` and acquire the process-wide collective
    /// submission gate before any rank issues `cuGraphLaunch`.
    ///
    /// Returns a [`LaunchPermit`] that must be held across `cuGraphLaunch` and dropped immediately
    /// after `cuGraphLaunch` returns.
    ///
    /// # Errors
    ///
    /// Returns [`Error::State`] if a peer aborted `step` or the barrier was closed before all
    /// ranks arrived, or [`Error::Invariant`] if more than `parties` callers enter the same step.
    pub(crate) fn enter(&self, step: u64) -> Result<LaunchPermit> {
        if self.parties <= 1 {
            return Ok(LaunchPermit {
                participant: None,
                solo_eager: None,
                epoch: None,
            });
        }
        self.enter_kind(step, EpochKind::GraphLaunch)
    }

    /// Rendezvous all `parties` local ranks on `step` and acquire
    /// `CAPTURE_PLAN_GATE (Side B) -> GATE (Side A)` in strict acyclic lock order before any rank
    /// executes eager collective kernels, marking each participating rank thread so internal
    /// `run_plan_gated` calls run directly without re-entering or self-blocking.
    ///
    /// For single-rank (`parties <= 1`) callers, directly acquires a solo
    /// [`platform::driver_gate::CollectiveEagerScope`] so cross-node eager collectives remain
    /// serialized against `cuLibraryLoadData` and stream capture.
    ///
    /// # Errors
    ///
    /// Returns [`Error::State`] if a peer aborted `step` or closed the barrier, or
    /// [`Error::Invariant`] if ranks disagree on eager vs. graph-launch mode or exceed `parties`.
    pub(crate) fn enter_eager(&self, step: u64) -> Result<LaunchPermit> {
        if self.parties <= 1 {
            return Ok(LaunchPermit {
                participant: None,
                solo_eager: Some(platform::driver_gate::enter_collective_eager_scope()),
                epoch: None,
            });
        }
        self.enter_kind(step, EpochKind::Eager)
    }

    fn enter_kind(&self, step: u64, kind: EpochKind) -> Result<LaunchPermit> {
        let epoch = {
            let mut state = lock(&self.state);
            if state.closed {
                return Err(Error::State(
                    "collective launch barrier closed by a peer worker",
                ));
            }
            if let Some(existing) = state.epochs.iter().find(|epoch| epoch.step == step) {
                if existing.status.load(Ordering::Acquire) == ABORTED {
                    return Err(Error::State(
                        "a peer rank failed before entering the collective launch barrier",
                    ));
                }
                if existing.kind != kind {
                    let _ = existing.status.compare_exchange(
                        GATHERING,
                        ABORTED,
                        Ordering::SeqCst,
                        Ordering::SeqCst,
                    );
                    self.wake.notify_all();
                    return Err(Error::Invariant(format!(
                        "collective launch barrier for step {step} received mixed modes \
                         ({:?} vs {kind:?})",
                        existing.kind
                    )));
                }
                Arc::clone(existing)
            } else {
                // Reclaim every finished front epoch whose permits have all dropped before pushing
                // the new step epoch (retaining unarrived future aborts until superseded).
                while state
                    .epochs
                    .front()
                    .is_some_and(|e| e.step < step && e.is_reclaimable())
                {
                    state.epochs.pop_front();
                }
                let created = Arc::new(Epoch::new(step, kind, self.parties));
                state.epochs.push_back(Arc::clone(&created));
                created
            }
        };

        if epoch.status.load(Ordering::Acquire) == ABORTED {
            return Err(Error::State(
                "a peer rank failed before entering the collective launch barrier",
            ));
        }

        let order = epoch.arrived.fetch_add(1, Ordering::AcqRel) + 1;
        if order > self.parties {
            return Err(Error::Invariant(format!(
                "collective launch barrier for step {step} received arrival {order} > {}",
                self.parties
            )));
        }

        if order == self.parties {
            if epoch.status.load(Ordering::SeqCst) == ABORTED {
                return Err(Error::State(
                    "a peer rank failed before entering the collective launch barrier",
                ));
            }

            // All local ranks have arrived. Enter the process-wide gate(s) in strict acyclic
            // order outside `self.state` so no driver-syncing CUDA call (or capture for eager)
            // can overlap the collective launch.
            let acquired_eager = match kind {
                EpochKind::GraphLaunch => {
                    platform::driver_gate::enter_collective_submit();
                    None
                }
                EpochKind::Eager => Some(platform::driver_gate::enter_collective_eager_group()),
            };

            let _guard = lock(&self.state);
            if let Some(token) = acquired_eager {
                *lock(&epoch.eager_token) = Some(token);
            }
            if epoch
                .status
                .compare_exchange(GATHERING, RELEASED, Ordering::SeqCst, Ordering::SeqCst)
                .is_err()
            {
                let rolled_back = lock(&epoch.eager_token).take();
                drop(_guard);
                match kind {
                    EpochKind::GraphLaunch => platform::driver_gate::exit_collective_submit(),
                    EpochKind::Eager => {
                        if let Some(token) = rolled_back {
                            platform::driver_gate::exit_collective_eager_group(token);
                        }
                    }
                }
                return Err(Error::State(
                    "a peer rank failed before entering the collective launch barrier",
                ));
            }
            self.wake.notify_all();
            let mut permit = LaunchPermit {
                participant: None,
                solo_eager: None,
                epoch: Some(epoch),
            };
            if kind == EpochKind::Eager {
                permit.participant =
                    Some(platform::driver_gate::enter_collective_eager_participant());
            }
            return Ok(permit);
        }

        // Park cleanly on the condition variable without holding `driver_gate`, so any active
        // driver-syncing op drains and the lagging peer can finish preparing and arrive.
        let mut state = lock(&self.state);
        loop {
            match epoch.status.load(Ordering::SeqCst) {
                RELEASED => {
                    drop(state);
                    let mut permit = LaunchPermit {
                        participant: None,
                        solo_eager: None,
                        epoch: Some(epoch),
                    };
                    if kind == EpochKind::Eager {
                        permit.participant =
                            Some(platform::driver_gate::enter_collective_eager_participant());
                    }
                    return Ok(permit);
                }
                ABORTED => {
                    return Err(Error::State(
                        "a peer rank failed before entering the collective launch barrier",
                    ));
                }
                _ => {}
            }
            if state.closed {
                return Err(Error::State(
                    "collective launch barrier closed by a peer worker",
                ));
            }
            state = wait(&self.wake, state);
        }
    }

    /// Aborts a single `step` after one rank failed before reaching `replay`, immediately waking
    /// any peer ranks waiting at `enter(step)` without poisoning future steps.
    ///
    /// A no-op if `step` has already been released to `cuGraphLaunch`.
    pub(crate) fn abort_step(&self, step: u64) {
        if self.parties <= 1 {
            return;
        }
        let mut state = lock(&self.state);
        if let Some(existing) = state.epochs.iter().find(|epoch| epoch.step == step) {
            let _ = existing.status.compare_exchange(
                GATHERING,
                ABORTED,
                Ordering::SeqCst,
                Ordering::SeqCst,
            );
        } else {
            while state
                .epochs
                .front()
                .is_some_and(|e| e.step < step && e.is_reclaimable())
            {
                state.epochs.pop_front();
            }
            state.epochs.push_back(Arc::new(Epoch::aborted(step)));
        }
        self.wake.notify_all();
    }

    /// Permanently closes the barrier when a worker retires, panics, or observes a sticky CUDA
    /// error, waking all waiting peers immediately.
    pub(crate) fn close(&self) {
        if self.parties <= 1 {
            return;
        }
        let mut state = lock(&self.state);
        state.closed = true;
        for epoch in &state.epochs {
            let _ = epoch.status.compare_exchange(
                GATHERING,
                ABORTED,
                Ordering::SeqCst,
                Ordering::SeqCst,
            );
        }
        self.wake.notify_all();
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::sync::{Arc, Barrier};

    use super::LaunchBarrier;

    #[test]
    fn four_ranks_align_across_consecutive_steps_and_reclaim_old_epochs() {
        let barrier = Arc::new(LaunchBarrier::new(4));
        let handles: Vec<_> = (0..4)
            .map(|_| {
                let barrier = Arc::clone(&barrier);
                std::thread::spawn(move || {
                    for step in 0..64_u64 {
                        let _permit = barrier.enter(step).expect("step released cleanly");
                    }
                })
            })
            .collect();
        for handle in handles {
            handle.join().expect("rank thread completed cleanly");
        }
        let retained = barrier.state.lock().unwrap().epochs.len();
        assert!(
            retained <= 2,
            "finished epochs must be reclaimed without an arbitrary retention cap, found {retained}"
        );
    }

    #[test]
    fn abort_step_wakes_waiting_peers_without_poisoning_next_step() {
        let barrier = Arc::new(LaunchBarrier::new(3));
        let entered = Arc::new(Barrier::new(3));
        let b1 = Arc::clone(&barrier);
        let e1 = Arc::clone(&entered);
        let b2 = Arc::clone(&barrier);
        let e2 = Arc::clone(&entered);

        let t1 = std::thread::spawn(move || {
            e1.wait();
            b1.enter(10).is_err()
        });
        let t2 = std::thread::spawn(move || {
            e2.wait();
            b2.enter(10).is_err()
        });

        entered.wait();
        barrier.abort_step(10);

        assert!(t1.join().unwrap(), "rank 0 must observe aborted step 10");
        assert!(t2.join().unwrap(), "rank 1 must observe aborted step 10");

        // Step 11 must still succeed cleanly across all 3 ranks.
        let handles: Vec<_> = (0..3)
            .map(|_| {
                let b = Arc::clone(&barrier);
                std::thread::spawn(move || {
                    let _permit = b.enter(11).expect("step 11 succeeds after step 10 abort");
                })
            })
            .collect();
        for h in handles {
            h.join().unwrap();
        }
    }

    #[test]
    fn early_abort_before_peers_arrive_prevents_hang() {
        let barrier = Arc::new(LaunchBarrier::new(2));
        barrier.abort_step(42);
        assert!(barrier.enter(42).is_err());
    }

    #[test]
    fn close_permanently_wakes_waiters_and_rejects_future_entries() {
        let barrier = Arc::new(LaunchBarrier::new(2));
        let entered = Arc::new(Barrier::new(2));
        let b1 = Arc::clone(&barrier);
        let e1 = Arc::clone(&entered);
        let t1 = std::thread::spawn(move || {
            e1.wait();
            b1.enter(7).is_err()
        });

        entered.wait();
        barrier.close();

        assert!(t1.join().unwrap());
        assert!(barrier.enter(8).is_err());
    }

    #[test]
    fn collective_launch_excludes_driver_ops_and_delayed_peer_never_deadlocks_driver() {
        let barrier = Arc::new(LaunchBarrier::new(4));
        let in_launch = Arc::new(AtomicUsize::new(0));
        let in_driver_op = Arc::new(AtomicUsize::new(0));
        let overlap = Arc::new(AtomicBool::new(false));
        let done = Arc::new(AtomicBool::new(false));
        let (driver_started_tx, driver_started_rx) = std::sync::mpsc::sync_channel::<()>(1);

        // Background thread simulating `cuGraphInstantiateWithFlags` holding `driver_gate`.
        let driver_in_launch = Arc::clone(&in_launch);
        let driver_in_op = Arc::clone(&in_driver_op);
        let driver_overlap = Arc::clone(&overlap);
        let driver_done = Arc::clone(&done);
        let driver_thread = std::thread::spawn(move || {
            let mut ops = 0_usize;
            while !driver_done.load(Ordering::Acquire) {
                let _guard = platform::driver_gate::enter_driver_op("barrier_test");
                driver_in_op.fetch_add(1, Ordering::AcqRel);
                if ops == 0 {
                    let _ = driver_started_tx.try_send(());
                }
                if driver_in_launch.load(Ordering::Acquire) > 0 {
                    driver_overlap.store(true, Ordering::Release);
                }
                driver_in_op.fetch_sub(1, Ordering::AcqRel);
                ops += 1;
            }
            ops
        });
        driver_started_rx.recv().unwrap();

        // 4 TP workers where rank 0 periodically enters a driver op before arriving while ranks
        // 1..3 wait at the rendezvous WITHOUT holding `driver_gate`.
        let workers: Vec<_> = (0..4)
            .map(|rank| {
                let barrier = Arc::clone(&barrier);
                let in_launch = Arc::clone(&in_launch);
                let in_driver_op = Arc::clone(&in_driver_op);
                let overlap = Arc::clone(&overlap);
                std::thread::spawn(move || {
                    for step in 0..40_u64 {
                        if rank == 0 && step % 5 == 0 {
                            let _copy_touch =
                                platform::driver_gate::enter_driver_op("barrier_test");
                        }
                        let _permit = barrier.enter(step).expect("rendezvous succeeded");
                        in_launch.fetch_add(1, Ordering::AcqRel);
                        if in_driver_op.load(Ordering::Acquire) > 0 {
                            overlap.store(true, Ordering::Release);
                        }
                        in_launch.fetch_sub(1, Ordering::AcqRel);
                    }
                })
            })
            .collect();

        for w in workers {
            w.join().expect("worker finished without deadlock");
        }
        done.store(true, Ordering::Release);
        let ops = driver_thread.join().expect("driver thread finished");
        assert!(ops > 0, "background driver ops made progress");
        assert!(
            !overlap.load(Ordering::Acquire),
            "driver_op overlapped a collective launch"
        );
    }

    #[test]
    fn collective_eager_barrier_excludes_capture_and_library_load_while_allowing_run_plan() {
        let barrier = Arc::new(LaunchBarrier::new(4));
        let in_eager = Arc::new(AtomicUsize::new(0));
        let in_capture = Arc::new(AtomicUsize::new(0));
        let in_driver_load = Arc::new(AtomicUsize::new(0));
        let overlap = Arc::new(AtomicBool::new(false));
        let done = Arc::new(AtomicBool::new(false));

        let c_eager = Arc::clone(&in_eager);
        let c_cap = Arc::clone(&in_capture);
        let c_ov = Arc::clone(&overlap);
        let c_done = Arc::clone(&done);
        let capture_thread = std::thread::spawn(move || {
            let mut ops = 0usize;
            while !c_done.load(Ordering::Acquire) || ops < 10 {
                let _cap = platform::driver_gate::enter_capture();
                c_cap.fetch_add(1, Ordering::AcqRel);
                if c_eager.load(Ordering::Acquire) > 0 {
                    c_ov.store(true, Ordering::Release);
                }
                c_cap.fetch_sub(1, Ordering::AcqRel);
                ops += 1;
            }
            ops
        });

        let l_eager = Arc::clone(&in_eager);
        let l_load = Arc::clone(&in_driver_load);
        let l_ov = Arc::clone(&overlap);
        let l_done = Arc::clone(&done);
        let load_thread = std::thread::spawn(move || {
            let mut ops = 0usize;
            while !l_done.load(Ordering::Acquire) || ops < 10 {
                // Models `cuLibraryLoadData`: `enter_driver_op` (Side B of GATE) while concurrent
                // captures and multi-rank eager collectives run.
                let _op = platform::driver_gate::enter_driver_op("cuLibraryLoadData");
                l_load.fetch_add(1, Ordering::AcqRel);
                if l_eager.load(Ordering::Acquire) > 0 {
                    l_ov.store(true, Ordering::Release);
                }
                l_load.fetch_sub(1, Ordering::AcqRel);
                ops += 1;
            }
            ops
        });

        // 4 TP ranks rendezvous lock-free on `enter_eager(step)` (rank 0 periodically performs a
        // driver op before arriving), invoke `run_plan_gated` inside the permit without
        // self-blocking, and verify zero overlap with both `enter_capture` and `cuLibraryLoadData`.
        let workers: Vec<_> = (0..4)
            .map(|rank| {
                let barrier = Arc::clone(&barrier);
                let in_eager = Arc::clone(&in_eager);
                let in_capture = Arc::clone(&in_capture);
                let in_driver_load = Arc::clone(&in_driver_load);
                let overlap = Arc::clone(&overlap);
                std::thread::spawn(move || {
                    for step in 0..40_u64 {
                        if rank == 0 && step % 5 == 0 {
                            let _prep = platform::driver_gate::enter_driver_op("pre_eager_prep");
                        }
                        let _permit = barrier.enter_eager(step).expect("eager rendezvous ok");
                        assert!(platform::driver_gate::in_collective_eager());
                        in_eager.fetch_add(1, Ordering::AcqRel);
                        let saw_conflict = platform::driver_gate::run_plan_gated(false, || {
                            in_capture.load(Ordering::Acquire)
                                + in_driver_load.load(Ordering::Acquire)
                        });
                        if saw_conflict > 0
                            || in_capture.load(Ordering::Acquire) > 0
                            || in_driver_load.load(Ordering::Acquire) > 0
                        {
                            overlap.store(true, Ordering::Release);
                        }
                        in_eager.fetch_sub(1, Ordering::AcqRel);
                    }
                    assert!(!platform::driver_gate::in_collective_eager());
                })
            })
            .collect();

        for w in workers {
            w.join().expect("eager rank finished without deadlock");
        }
        done.store(true, Ordering::Release);
        assert!(capture_thread.join().expect("capture thread joined") >= 10);
        assert!(load_thread.join().expect("load thread joined") >= 10);
        assert!(
            !overlap.load(Ordering::Acquire),
            "eager collective overlapped capture or cuLibraryLoadData"
        );
    }
}
