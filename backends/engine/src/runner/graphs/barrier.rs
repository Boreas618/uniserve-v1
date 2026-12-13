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
//! Only once **all** local ranks have arrived does the last arriving rank acquire a
//! [`platform::driver_gate::GroupHold`] (waiting for any active driver-syncing call to drain
//! already-complete GPU steps) before releasing all ranks into `cuGraphLaunch` or eager forward
//! together. Each rank joins the hold via a [`LaunchPermit`] (recording participation in its own
//! `ThreadLockState`); the last permit dropped drops the [`platform::driver_gate::GroupHold`].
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

const MODE_GRAPH: u8 = 0;
const MODE_EAGER: u8 = 1;

/// Execution mode agreed across all local collective ranks for one step.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum StepExecution {
    /// Captured graph replay (`cuGraphLaunch`): acquires `GATE (Side A)` only so background stream
    /// capture (`CAPTURE_PLAN_GATE Side A`) can proceed concurrently.
    GraphLaunch,
    /// Eager multi-rank collective forward: acquires a [`platform::driver_gate::GroupHold`] in
    /// [`platform::driver_gate::GroupMode::Eager`] (`CAPTURE_PLAN_GATE Side B -> GATE Side A`)
    /// and joins every participating rank thread via [`platform::driver_gate::GroupHold::join`] so
    /// internal `run_plan_gated` calls run directly under the group's held gates without AB-BA
    /// deadlock or self-blocking.
    Eager,
}

impl StepExecution {
    const fn to_u8(self) -> u8 {
        match self {
            Self::GraphLaunch => MODE_GRAPH,
            Self::Eager => MODE_EAGER,
        }
    }

    const fn from_u8(raw: u8) -> Self {
        match raw {
            MODE_GRAPH => Self::GraphLaunch,
            _ => Self::Eager,
        }
    }
}

/// Per-step rendezvous state shared by the local ranks of one TP group.
struct Epoch {
    step: u64,
    /// When `true` (`enter` / `enter_eager`), ranks must supply identical modes or the step aborts.
    /// When `false` (`enter_consensus`), any rank voting [`StepExecution::Eager`] resolves the
    /// entire local group to [`StepExecution::Eager`] so cold-bucket background installs never
    /// split modes across sibling ranks.
    strict: bool,
    /// Accumulated step mode (`MODE_GRAPH` or `MODE_EAGER`); updated only under
    /// [`LaunchBarrier::state`] while `status == GATHERING` and immutable once all parties arrive.
    kind: AtomicU8,
    arrived: AtomicU32,
    /// Lifecycle state: [`GATHERING`] -> [`RELEASED`] (collective gate acquired) or [`ABORTED`].
    status: AtomicU8,
    /// Ranks that have not yet finished launching after [`RELEASED`]; the drop that brings this
    /// to zero drops [`Self::hold`].
    remaining: AtomicU32,
    /// Joint group lock hold ([`GroupMode::GraphSubmit`] or [`GroupMode::Eager`]) acquired by the
    /// last arriving rank and dropped by the last finishing rank.
    hold: Mutex<Option<platform::driver_gate::GroupHold>>,
}

impl Epoch {
    fn new(step: u64, kind: StepExecution, strict: bool, parties: u32) -> Self {
        Self {
            step,
            strict,
            kind: AtomicU8::new(kind.to_u8()),
            arrived: AtomicU32::new(0),
            status: AtomicU8::new(GATHERING),
            remaining: AtomicU32::new(parties),
            hold: Mutex::new(None),
        }
    }

    fn aborted(step: u64) -> Self {
        Self {
            step,
            strict: true,
            kind: AtomicU8::new(MODE_GRAPH),
            arrived: AtomicU32::new(0),
            status: AtomicU8::new(ABORTED),
            remaining: AtomicU32::new(0),
            hold: Mutex::new(None),
        }
    }

    fn resolved_kind(&self) -> StepExecution {
        StepExecution::from_u8(self.kind.load(Ordering::Acquire))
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
/// Holds this thread's [`platform::driver_gate::GroupMember`] participation guard, which is
/// dropped strictly before decrementing `epoch.remaining`. The last permit of an epoch dropped
/// drops `epoch.hold` ([`platform::driver_gate::GroupHold`]), unblocking any waiting
/// driver-syncing calls and stream captures.
pub(crate) struct LaunchPermit {
    member: Option<platform::driver_gate::GroupMember>,
    epoch: Option<Arc<Epoch>>,
}

impl Drop for LaunchPermit {
    fn drop(&mut self) {
        // Clear this thread's participation record strictly BEFORE decrementing `remaining` so
        // no thread still appears joined when the final permit drops `GroupHold`.
        drop(self.member.take());
        if let Some(epoch) = self.epoch.take()
            && epoch.remaining.fetch_sub(1, Ordering::AcqRel) == 1
        {
            drop(lock(&epoch.hold).take());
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
                member: None,
                epoch: None,
            });
        }
        self.enter_impl(step, StepExecution::GraphLaunch, true)
            .map(|(permit, _)| permit)
    }

    /// Rendezvous all `parties` local ranks on `step` and acquire a
    /// [`platform::driver_gate::GroupHold`] in [`platform::driver_gate::GroupMode::Eager`]
    /// (`CAPTURE_PLAN_GATE Side B -> GATE Side A`) before any rank executes eager collective
    /// kernels, joining each participating rank thread so internal `run_plan_gated` calls run
    /// directly without re-entering or self-blocking.
    ///
    /// For single-rank (`parties <= 1`) callers, directly enters a solo
    /// [`platform::driver_gate::GroupMode::Eager`] hold so cross-node eager collectives remain
    /// serialized against `cuLibraryLoadData` and stream capture.
    ///
    /// # Errors
    ///
    /// Returns [`Error::State`] if a peer aborted `step` or closed the barrier, or
    /// [`Error::Invariant`] if ranks disagree on eager vs. graph-launch mode or exceed `parties`.
    pub(crate) fn enter_eager(&self, step: u64) -> Result<LaunchPermit> {
        if self.parties <= 1 {
            let member = platform::driver_gate::GroupHold::try_enter(
                platform::driver_gate::GroupMode::Eager,
            )
            .map_err(|err| {
                Error::Invariant(format!(
                    "solo eager entry for step {step} violated lock order: {err:?}"
                ))
            })?;
            return Ok(LaunchPermit {
                member: Some(member),
                epoch: None,
            });
        }
        self.enter_impl(step, StepExecution::Eager, true)
            .map(|(permit, _)| permit)
    }

    /// Rendezvous all `parties` local ranks on `step` with deterministic mode consensus: every
    /// rank reports whether it can replay an installed, already-instantiated CUDA graph
    /// ([`StepExecution::GraphLaunch`]) or must execute eagerly ([`StepExecution::Eager`]). If
    /// every rank reports [`StepExecution::GraphLaunch`], all ranks share a
    /// [`platform::driver_gate::GroupHold`] in [`platform::driver_gate::GroupMode::GraphSubmit`];
    /// if any rank reports [`StepExecution::Eager`], all ranks share a
    /// [`platform::driver_gate::GroupHold`] in [`platform::driver_gate::GroupMode::Eager`].
    ///
    /// # Errors
    ///
    /// Returns [`Error::State`] if a peer aborted `step` or closed the barrier, or
    /// [`Error::Invariant`] if more than `parties` callers enter the same step.
    pub(crate) fn enter_consensus(
        &self,
        step: u64,
        requested: StepExecution,
    ) -> Result<(LaunchPermit, StepExecution)> {
        if self.parties <= 1 {
            let member = if requested == StepExecution::Eager {
                Some(
                    platform::driver_gate::GroupHold::try_enter(
                        platform::driver_gate::GroupMode::Eager,
                    )
                    .map_err(|err| {
                        Error::Invariant(format!(
                            "solo eager consensus for step {step} violated lock order: {err:?}"
                        ))
                    })?,
                )
            } else {
                None
            };
            return Ok((
                LaunchPermit {
                    member,
                    epoch: None,
                },
                requested,
            ));
        }
        self.enter_impl(step, requested, false)
    }

    fn enter_impl(
        &self,
        step: u64,
        requested: StepExecution,
        strict: bool,
    ) -> Result<(LaunchPermit, StepExecution)> {
        // Lock rank 0 (`LaunchBarrier`): a rank must hold no driver/window locks before entering
        // the collective rendezvous.
        platform::driver_gate::check_enter_launch_barrier().map_err(|err| {
            Error::Invariant(format!(
                "collective launch barrier for step {step} violated lock order: {err:?}"
            ))
        })?;
        // Hold `self.state` across lookup, mode vote accumulation, and arrival count so every
        // rank's vote is guaranteed visible before the last arriving rank reads `resolved_kind()`.
        // `self.state` is strictly released before entering `driver_gate`.
        let (epoch, resolved_for_last) = {
            let mut state = lock(&self.state);
            if state.closed {
                return Err(Error::State(
                    "collective launch barrier closed by a peer worker",
                ));
            }
            let epoch = if let Some(existing) = state.epochs.iter().find(|epoch| epoch.step == step)
            {
                if existing.status.load(Ordering::Acquire) == ABORTED {
                    return Err(Error::State(
                        "a peer rank failed before entering the collective launch barrier",
                    ));
                }
                if strict || existing.strict {
                    let existing_kind = existing.resolved_kind();
                    if existing_kind != requested {
                        let _ = existing.status.compare_exchange(
                            GATHERING,
                            ABORTED,
                            Ordering::SeqCst,
                            Ordering::SeqCst,
                        );
                        self.wake.notify_all();
                        return Err(Error::Invariant(format!(
                            "collective launch barrier for step {step} received mixed modes \
                             ({existing_kind:?} vs {requested:?})"
                        )));
                    }
                } else if requested == StepExecution::Eager {
                    existing.kind.store(MODE_EAGER, Ordering::Release);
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
                let created = Arc::new(Epoch::new(step, requested, strict, self.parties));
                state.epochs.push_back(Arc::clone(&created));
                created
            };

            let order = epoch.arrived.fetch_add(1, Ordering::AcqRel) + 1;
            if order > self.parties {
                return Err(Error::Invariant(format!(
                    "collective launch barrier for step {step} received arrival {order} > {}",
                    self.parties
                )));
            }
            let resolved_for_last = (order == self.parties).then(|| epoch.resolved_kind());
            (epoch, resolved_for_last)
        };

        if let Some(resolved) = resolved_for_last {
            if epoch.status.load(Ordering::SeqCst) == ABORTED {
                return Err(Error::State(
                    "a peer rank failed before entering the collective launch barrier",
                ));
            }

            // All local ranks have arrived. Acquire the single `GroupHold` outside `self.state`
            // so no driver-syncing CUDA call (or capture for eager) can overlap the collective.
            let mode = match resolved {
                StepExecution::GraphLaunch => platform::driver_gate::GroupMode::GraphSubmit,
                StepExecution::Eager => platform::driver_gate::GroupMode::Eager,
            };
            let acquired = platform::driver_gate::GroupHold::try_acquire(mode).and_then(|hold| {
                match hold.try_join() {
                    Ok(member) => Ok((hold, member)),
                    Err(err) => {
                        drop(hold);
                        Err(err)
                    }
                }
            });
            let (hold, member) = match acquired {
                Ok(pair) => pair,
                Err(err) => {
                    // Wake parked peer ranks so none can strand on an aborted epoch.
                    let _guard = lock(&self.state);
                    let _ = epoch.status.compare_exchange(
                        GATHERING,
                        ABORTED,
                        Ordering::SeqCst,
                        Ordering::SeqCst,
                    );
                    self.wake.notify_all();
                    return Err(Error::Invariant(format!(
                        "collective launch barrier for step {step} failed to acquire group hold: {err:?}"
                    )));
                }
            };

            let _guard = lock(&self.state);
            if epoch
                .status
                .compare_exchange(GATHERING, RELEASED, Ordering::SeqCst, Ordering::SeqCst)
                .is_err()
            {
                drop(_guard);
                drop(member);
                drop(hold);
                return Err(Error::State(
                    "a peer rank failed before entering the collective launch barrier",
                ));
            }
            *lock(&epoch.hold) = Some(hold);
            self.wake.notify_all();
            return Ok((
                LaunchPermit {
                    member: Some(member),
                    epoch: Some(epoch),
                },
                resolved,
            ));
        }

        // Park cleanly on the condition variable without holding `driver_gate`, so any active
        // driver-syncing op drains and the lagging peer can finish preparing and arrive.
        let mut state = lock(&self.state);
        loop {
            match epoch.status.load(Ordering::SeqCst) {
                RELEASED => {
                    let resolved = epoch.resolved_kind();
                    drop(state);
                    let joined = {
                        let hold_guard = lock(&epoch.hold);
                        hold_guard
                            .as_ref()
                            .ok_or_else(|| {
                                Error::Invariant(format!(
                                    "released collective epoch for step {step} missing GroupHold"
                                ))
                            })
                            .and_then(|hold| {
                                hold.try_join().map_err(|err| {
                                    Error::Invariant(format!(
                                        "collective launch barrier peer for step {step} violated lock order: {err:?}"
                                    ))
                                })
                            })
                    };
                    match joined {
                        Ok(member) => {
                            return Ok((
                                LaunchPermit {
                                    member: Some(member),
                                    epoch: Some(epoch),
                                },
                                resolved,
                            ));
                        }
                        Err(err) => {
                            // Ensure `epoch.remaining` still decrements so `GroupHold` never leaks.
                            let _cleanup = LaunchPermit {
                                member: None,
                                epoch: Some(epoch),
                            };
                            return Err(err);
                        }
                    }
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
            platform::background::run(platform::Admission::Immediate, move |background| {
                let mut ops = 0_usize;
                while !driver_done.load(Ordering::Acquire) {
                    let _guard = platform::driver_gate::enter_driver_op(background, "barrier_test");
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
            })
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
                    platform::background::run(platform::Admission::Immediate, move |background| {
                        for step in 0..40_u64 {
                            if rank == 0 && step % 5 == 0 {
                                let _copy_touch = platform::driver_gate::enter_driver_op(
                                    background,
                                    "barrier_test",
                                );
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
            platform::background::run(platform::Admission::Immediate, move |background| {
                let mut ops = 0usize;
                while !c_done.load(Ordering::Acquire) || ops < 10 {
                    let _cap = platform::driver_gate::enter_capture(background);
                    c_cap.fetch_add(1, Ordering::AcqRel);
                    if c_eager.load(Ordering::Acquire) > 0 {
                        c_ov.store(true, Ordering::Release);
                    }
                    c_cap.fetch_sub(1, Ordering::AcqRel);
                    ops += 1;
                }
                ops
            })
        });

        let l_eager = Arc::clone(&in_eager);
        let l_load = Arc::clone(&in_driver_load);
        let l_ov = Arc::clone(&overlap);
        let l_done = Arc::clone(&done);
        let load_thread = std::thread::spawn(move || {
            platform::background::run(platform::Admission::Immediate, move |background| {
                let mut ops = 0usize;
                while !l_done.load(Ordering::Acquire) || ops < 10 {
                    // Models `cuLibraryLoadData`: `enter_driver_op` (Side B of GATE) while concurrent
                    // captures and multi-rank eager collectives run.
                    let _op =
                        platform::driver_gate::enter_driver_op(background, "cuLibraryLoadData");
                    l_load.fetch_add(1, Ordering::AcqRel);
                    if l_eager.load(Ordering::Acquire) > 0 {
                        l_ov.store(true, Ordering::Release);
                    }
                    l_load.fetch_sub(1, Ordering::AcqRel);
                    ops += 1;
                }
                ops
            })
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
                    platform::background::run(platform::Admission::Immediate, move |background| {
                        for step in 0..40_u64 {
                            if rank == 0 && step % 5 == 0 {
                                let _prep = platform::driver_gate::enter_driver_op(
                                    background,
                                    "pre_eager_prep",
                                );
                            }
                            let _permit = barrier.enter_eager(step).expect("eager rendezvous ok");
                            assert!(platform::driver_gate::in_group(
                                platform::driver_gate::GroupMode::Eager
                            ));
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
                        assert!(!platform::driver_gate::in_group(
                            platform::driver_gate::GroupMode::Eager
                        ));
                    })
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

    #[test]
    fn consensus_resolves_to_eager_when_any_rank_is_cold_and_graph_when_all_ready() {
        use super::StepExecution;

        // Solo barrier preserves direct mode selection and solo eager gate semantics.
        let solo = LaunchBarrier::new(1);
        {
            let (_permit, mode) = solo
                .enter_consensus(1, StepExecution::Eager)
                .expect("solo eager consensus");
            assert_eq!(mode, StepExecution::Eager);
            assert!(platform::driver_gate::in_group(
                platform::driver_gate::GroupMode::Eager
            ));
        }
        assert!(!platform::driver_gate::in_group(
            platform::driver_gate::GroupMode::Eager
        ));
        {
            let (_permit, mode) = solo
                .enter_consensus(2, StepExecution::GraphLaunch)
                .expect("solo graph consensus");
            assert_eq!(mode, StepExecution::GraphLaunch);
            assert!(!platform::driver_gate::in_group(
                platform::driver_gate::GroupMode::Eager
            ));
        }

        // 4 local TP ranks with concurrent background stream capture and driver-syncing
        // instantiation ops verify mode consensus across all-cold, mixed (3 ready + 1 cold), and
        // all-ready steps with zero overlap against incompatible driver gates.
        let barrier = Arc::new(LaunchBarrier::new(4));
        let in_eager = Arc::new(AtomicUsize::new(0));
        let in_graph = Arc::new(AtomicUsize::new(0));
        let in_capture = Arc::new(AtomicUsize::new(0));
        let in_driver_op = Arc::new(AtomicUsize::new(0));
        let overlap = Arc::new(AtomicBool::new(false));
        let done = Arc::new(AtomicBool::new(false));

        let c_eager = Arc::clone(&in_eager);
        let c_cap = Arc::clone(&in_capture);
        let c_ov = Arc::clone(&overlap);
        let c_done = Arc::clone(&done);
        let capture_thread = std::thread::spawn(move || {
            platform::background::run(platform::Admission::Immediate, move |background| {
                let mut ops = 0usize;
                while !c_done.load(Ordering::Acquire) || ops < 10 {
                    let _cap = platform::driver_gate::enter_capture(background);
                    c_cap.fetch_add(1, Ordering::AcqRel);
                    if c_eager.load(Ordering::Acquire) > 0 {
                        c_ov.store(true, Ordering::Release);
                    }
                    c_cap.fetch_sub(1, Ordering::AcqRel);
                    ops += 1;
                }
                ops
            })
        });

        let d_eager = Arc::clone(&in_eager);
        let d_graph = Arc::clone(&in_graph);
        let d_op = Arc::clone(&in_driver_op);
        let d_ov = Arc::clone(&overlap);
        let d_done = Arc::clone(&done);
        let driver_thread = std::thread::spawn(move || {
            platform::background::run(platform::Admission::Immediate, move |background| {
                let mut ops = 0usize;
                while !d_done.load(Ordering::Acquire) || ops < 10 {
                    let _op = platform::driver_gate::enter_driver_op(
                        background,
                        "cuGraphInstantiateWithFlags",
                    );
                    d_op.fetch_add(1, Ordering::AcqRel);
                    if d_eager.load(Ordering::Acquire) > 0 || d_graph.load(Ordering::Acquire) > 0 {
                        d_ov.store(true, Ordering::Release);
                    }
                    d_op.fetch_sub(1, Ordering::AcqRel);
                    ops += 1;
                }
                ops
            })
        });

        let workers: Vec<_> = (0..4)
            .map(|rank| {
                let barrier = Arc::clone(&barrier);
                let in_eager = Arc::clone(&in_eager);
                let in_graph = Arc::clone(&in_graph);
                let in_capture = Arc::clone(&in_capture);
                let in_driver_op = Arc::clone(&in_driver_op);
                let overlap = Arc::clone(&overlap);
                std::thread::spawn(move || {
                    for step in 0..45_u64 {
                        let (requested, expected) = match step % 3 {
                            0 => (StepExecution::Eager, StepExecution::Eager),
                            1 => {
                                // Ranks 0..=2 already installed the cold graph; rank 3 is still
                                // capturing -> all 4 ranks must agree on `Eager`.
                                let vote = if rank == 3 {
                                    StepExecution::Eager
                                } else {
                                    StepExecution::GraphLaunch
                                };
                                (vote, StepExecution::Eager)
                            }
                            _ => (StepExecution::GraphLaunch, StepExecution::GraphLaunch),
                        };
                        let (permit, resolved) = barrier
                            .enter_consensus(step, requested)
                            .expect("consensus rendezvous succeeded");
                        assert_eq!(resolved, expected, "rank {rank} step {step}");
                        match resolved {
                            StepExecution::Eager => {
                                assert!(platform::driver_gate::in_group(
                                    platform::driver_gate::GroupMode::Eager
                                ));
                                in_eager.fetch_add(1, Ordering::AcqRel);
                                let saw = platform::driver_gate::run_plan_gated(false, || {
                                    in_capture.load(Ordering::Acquire)
                                        + in_driver_op.load(Ordering::Acquire)
                                });
                                if saw > 0
                                    || in_capture.load(Ordering::Acquire) > 0
                                    || in_driver_op.load(Ordering::Acquire) > 0
                                {
                                    overlap.store(true, Ordering::Release);
                                }
                                in_eager.fetch_sub(1, Ordering::AcqRel);
                            }
                            StepExecution::GraphLaunch => {
                                assert!(platform::driver_gate::in_group(
                                    platform::driver_gate::GroupMode::GraphSubmit
                                ));
                                assert!(!platform::driver_gate::in_group(
                                    platform::driver_gate::GroupMode::Eager
                                ));
                                in_graph.fetch_add(1, Ordering::AcqRel);
                                if in_driver_op.load(Ordering::Acquire) > 0 {
                                    overlap.store(true, Ordering::Release);
                                }
                                in_graph.fetch_sub(1, Ordering::AcqRel);
                            }
                        }
                        drop(permit);
                        assert!(!platform::driver_gate::in_group(
                            platform::driver_gate::GroupMode::Eager
                        ));
                        assert!(!platform::driver_gate::in_group(
                            platform::driver_gate::GroupMode::GraphSubmit
                        ));
                    }
                })
            })
            .collect();

        for w in workers {
            w.join().expect("rank worker finished cleanly");
        }
        done.store(true, Ordering::Release);
        assert!(capture_thread.join().expect("capture thread joined") >= 10);
        assert!(driver_thread.join().expect("driver thread joined") >= 10);
        assert!(
            !overlap.load(Ordering::Acquire),
            "consensus collective overlapped an excluded driver gate"
        );

        // Strict `enter` vs `enter_eager` must still abort on mixed modes without poisoning
        // subsequent consensus steps.
        let strict_barrier = Arc::new(LaunchBarrier::new(2));
        let ready = Arc::new(Barrier::new(2));
        let sb0 = Arc::clone(&strict_barrier);
        let r0 = Arc::clone(&ready);
        let t0 = std::thread::spawn(move || {
            r0.wait();
            sb0.enter(100).is_err()
        });
        let sb1 = Arc::clone(&strict_barrier);
        let r1 = Arc::clone(&ready);
        let t1 = std::thread::spawn(move || {
            r1.wait();
            sb1.enter_eager(100).is_err()
        });
        assert!(t0.join().unwrap(), "strict enter must reject mixed mode");
        assert!(
            t1.join().unwrap(),
            "strict enter_eager must reject mixed mode"
        );

        let sb0 = Arc::clone(&strict_barrier);
        let sb1 = Arc::clone(&strict_barrier);
        let c0 = std::thread::spawn(move || {
            let (_permit, mode) = sb0
                .enter_consensus(101, StepExecution::GraphLaunch)
                .unwrap();
            mode
        });
        let c1 = std::thread::spawn(move || {
            let (_permit, mode) = sb1.enter_consensus(101, StepExecution::Eager).unwrap();
            mode
        });
        assert_eq!(c0.join().unwrap(), StepExecution::Eager);
        assert_eq!(c1.join().unwrap(), StepExecution::Eager);
    }

    #[test]
    fn group_hold_acquired_by_one_rank_and_released_by_another_blocks_driver_op_until_release() {
        use std::sync::mpsc;
        use std::time::Duration;

        for (step, eager) in [(1_u64, false), (2_u64, true)] {
            let barrier = Arc::new(LaunchBarrier::new(2));
            let (r0_waiting_tx, r0_waiting_rx) = mpsc::sync_channel(1);
            let (r0_acquired_tx, r0_acquired_rx) = mpsc::sync_channel(1);
            let (r0_release_tx, r0_release_rx) = mpsc::sync_channel(1);
            let (r0_released_tx, r0_released_rx) = mpsc::sync_channel(1);

            let b0 = Arc::clone(&barrier);
            let rank0 = std::thread::spawn(move || {
                r0_waiting_tx.send(()).unwrap();
                let permit = if eager {
                    b0.enter_eager(step).expect("rank 0 eager enter")
                } else {
                    b0.enter(step).expect("rank 0 graph enter")
                };
                r0_acquired_tx.send(()).unwrap();
                r0_release_rx.recv().unwrap();
                drop(permit);
                r0_released_tx.send(()).unwrap();
            });
            r0_waiting_rx.recv().unwrap();

            // Wait deterministically until rank 0 has registered arrival so rank 1 is guaranteed
            // to be the last arriving thread that acquires the group's gate hold.
            let deadline = std::time::Instant::now() + Duration::from_secs(2);
            loop {
                let arrived = {
                    let st = service::lock(&barrier.state);
                    st.epochs
                        .iter()
                        .find(|e| e.step == step)
                        .map_or(0, |e| e.arrived.load(Ordering::Acquire))
                };
                if arrived == 1 {
                    break;
                }
                assert!(
                    std::time::Instant::now() < deadline,
                    "rank 0 did not arrive at barrier for step {step}"
                );
                std::hint::spin_loop();
            }

            // Rank 1 arrives last (acquiring the group hold) and drops its permit FIRST while
            // rank 0 still holds its permit.
            let b1 = Arc::clone(&barrier);
            let rank1 = std::thread::spawn(move || {
                let permit = if eager {
                    b1.enter_eager(step).expect("rank 1 eager enter")
                } else {
                    b1.enter(step).expect("rank 1 graph enter")
                };
                drop(permit);
            });

            r0_acquired_rx.recv().unwrap();
            rank1.join().expect("acquiring rank dropped its permit");

            // Now the acquiring thread (rank 1) has finished, while rank 0 still holds the group's
            // permit. A concurrent driver op must wait until rank 0 drops its permit.
            let released = Arc::new(AtomicBool::new(false));
            let released_obs = Arc::clone(&released);
            let (driver_ready_tx, driver_ready_rx) = mpsc::sync_channel(1);
            let (driver_entered_tx, driver_entered_rx) = mpsc::sync_channel(1);
            let driver = std::thread::spawn(move || {
                platform::background::run(platform::Admission::Immediate, move |background| {
                    driver_ready_tx.send(()).unwrap();
                    let _op = platform::driver_gate::enter_driver_op(
                        background,
                        "cross_thread_group_release",
                    );
                    let saw_released = released_obs.load(Ordering::Acquire);
                    driver_entered_tx.send(saw_released).unwrap();
                })
            });
            driver_ready_rx.recv().unwrap();

            assert!(
                driver_entered_rx
                    .recv_timeout(Duration::from_millis(100))
                    .is_err(),
                "driver_op entered before the non-acquiring last rank released step {step}"
            );

            released.store(true, Ordering::Release);
            r0_release_tx.send(()).unwrap();
            r0_released_rx.recv().unwrap();

            let saw_released = driver_entered_rx
                .recv_timeout(Duration::from_secs(2))
                .expect("driver_op did not proceed after last rank released");
            assert!(
                saw_released,
                "driver_op observed group hold released before rank 0 dropped permit"
            );

            rank0.join().expect("rank 0 exited cleanly");
            driver.join().expect("driver op exited cleanly");
        }
    }
}
