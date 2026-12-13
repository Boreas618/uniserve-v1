//! Active GPU reclaim coordination state and event-driven bound-cancellation wakeups.
//!
//! All protocol control state lives in the Verus-verified
//! [`hlse_core::reclaim::ReclaimControl`] state machine and mutates exclusively through
//! [`hlse_core::Machine::take`]. This wrapper holds only OS synchronization primitives and
//! channel-wakeup senders indexed by waiter IDs assigned by `ReclaimControl`.

use std::collections::BTreeMap;
use std::sync::{Arc, Condvar, Mutex};

use crossbeam_channel::{Receiver, Sender};
use hlse_core::Machine;
pub(super) use hlse_core::reclaim::{AttachedHost, GroupClaim};
use hlse_core::reclaim::{ReclaimControl, ReclaimInput, ReclaimOutput};
use service::lock;

/// Active Storage Server GPU-reclaim coordination state for one engine process.
pub(crate) struct ReclaimState {
    /// Verified single control state machine for all reclaim and switch-host protocol state.
    control: ReclaimControl,
    /// Count + condvar of currently executing detached reclaim workers so `lift_reclaim` awaits
    /// cancelled workers' unwind before regrowing KV segments.
    workers: Arc<(Mutex<usize>, Condvar)>,
    /// Serializes dynamic switch-time `AttachHost` / `DetachHost` RPCs without holding
    /// `ReclaimState`'s lock across Storage Server or scheduler calls.
    host_op: Arc<Mutex<()>>,
    /// Channel senders for active event-driven cancellation waiters, keyed by the waiter ID
    /// assigned by `ReclaimControl`. Dropping a sender wakes its `select!` immediately.
    waiter_signals: BTreeMap<u64, Sender<()>>,
}

impl Default for ReclaimState {
    fn default() -> Self {
        Self {
            control: ReclaimControl::new(),
            workers: Arc::new((Mutex::new(0), Condvar::new())),
            host_op: Arc::new(Mutex::new(())),
            waiter_signals: BTreeMap::new(),
        }
    }
}

/// RAII guard tracking one live detached reclaim worker in `ReclaimState::workers`.
pub(super) struct ReclaimWorkerGuard {
    workers: Arc<(Mutex<usize>, Condvar)>,
}

impl Drop for ReclaimWorkerGuard {
    fn drop(&mut self) {
        let (count, idle) = &*self.workers;
        let mut active = lock(count);
        *active = active.saturating_sub(1);
        if *active == 0 {
            idle.notify_all();
        }
    }
}

impl ReclaimState {
    /// Applies one input to the verified [`ReclaimControl`] machine and drains its single
    /// directive.
    fn step(&mut self, input: ReclaimInput) -> ReclaimOutput {
        self.control.take(input);
        let Some(output) = self.control.next() else {
            unreachable!("ReclaimControl produces exactly one output per input");
        };
        debug_assert!(self.control.next().is_none());
        output
    }

    /// Drops the channel senders for all waiter IDs woken by a cancellation transition.
    fn drop_woken_waiters(&mut self, wake_waiters: Vec<u64>) {
        for id in wake_waiters {
            self.waiter_signals.remove(&id);
        }
        debug_assert_eq!(
            self.control.cancel_waiter_count(),
            self.waiter_signals.len()
        );
    }

    /// Registers one live reclaim worker thread and returns an RAII guard that decrements the
    /// count and wakes any waiting `lift_reclaim` when the worker exits.
    pub(super) fn enter_worker(&self) -> ReclaimWorkerGuard {
        let workers = Arc::clone(&self.workers);
        let (count, _) = &*workers;
        *lock(count) += 1;
        ReclaimWorkerGuard { workers }
    }

    /// Clones the worker-tracking handle so callers can wait for active reclaim workers to finish
    /// unwinding without holding `ReclaimState`'s lock.
    pub(super) fn worker_tracker(&self) -> Arc<(Mutex<usize>, Condvar)> {
        Arc::clone(&self.workers)
    }

    /// Clones the serialization mutex for dynamic switch-time host attach/detach operations.
    pub(super) fn host_op_lock(&self) -> Arc<Mutex<()>> {
        Arc::clone(&self.host_op)
    }

    /// Snapshot of currently attached temporary switch-time host regions.
    pub(super) fn attached_hosts(&self) -> Vec<AttachedHost> {
        self.control.attached_hosts()
    }

    /// Records or updates a temporary switch-time host region entry.
    pub(super) fn upsert_attached_host(&mut self, entry: AttachedHost) {
        let output = self.step(ReclaimInput::UpsertAttachedHost(entry));
        debug_assert_eq!(output, ReclaimOutput::Ok);
    }

    /// Takes all currently attached temporary switch-time host regions for clean teardown,
    /// which ends a close of them.
    pub(super) fn take_attached_hosts(&mut self) -> Vec<AttachedHost> {
        match self.step(ReclaimInput::TakeAttachedHosts) {
            ReclaimOutput::AttachedHostsTaken(hosts) => hosts,
            other => unreachable!("unexpected output for TakeAttachedHosts: {other:?}"),
        }
    }

    /// Begins closing the attached host regions to stores and returns the close's number;
    /// `None` when nothing is attached or a close is already under way, whose job detaches them.
    pub(super) fn begin_close(&mut self) -> Option<u64> {
        match self.step(ReclaimInput::BeginClose) {
            ReclaimOutput::CloseBegun(number) => number,
            other => unreachable!("unexpected output for BeginClose: {other:?}"),
        }
    }

    /// Whether close `number` is still the one under way: no switch reclaim opened the regions
    /// again and nothing detached them since it began.
    pub(super) fn is_closing(&self, number: u64) -> bool {
        self.control.is_closing(number)
    }

    /// Ends close `number` without a detach, when it is still the one under way.
    pub(super) fn end_close(&mut self, number: u64) {
        let output = self.step(ReclaimInput::EndClose { number });
        debug_assert_eq!(output, ReclaimOutput::Ok);
    }

    /// Opens the attached host regions to stores again for a switch reclaim; returns the classes
    /// to open at the schedulers, none when no close was under way.
    pub(super) fn reopen_hosts(&mut self) -> Vec<u8> {
        match self.step(ReclaimInput::ReopenHosts) {
            ReclaimOutput::HostsReopened(classes) => classes,
            other => unreachable!("unexpected output for ReopenHosts: {other:?}"),
        }
    }

    /// Whether any temporary switch-time host regions are currently attached.
    pub(crate) fn has_attached_hosts(&self) -> bool {
        self.control.has_attached_hosts()
    }

    /// Records the latest Storage Server reclaim demand for `gpu`, returning `true` when the
    /// caller should dispatch a new reclaim worker for `gpu`.
    pub(crate) fn enqueue_reclaim(&mut self, gpu: [u8; 16], bytes: u64) -> bool {
        match self.step(ReclaimInput::EnqueueReclaim { gpu, bytes }) {
            ReclaimOutput::Enqueued { dispatch_worker } => dispatch_worker,
            other => unreachable!("unexpected output for EnqueueReclaim: {other:?}"),
        }
    }

    /// Cancels any queued-not-yet-started reclaim demand for `gpu`, clears `gpu` from
    /// `active_gpus` and `dispatched_gpus`, advances `lift_epoch[gpu]`, wakes cancelled waiters,
    /// and returns the monotonic lift generation.
    #[cfg(test)]
    pub(crate) fn clear_pending(&mut self, gpu: [u8; 16]) -> u64 {
        self.clear_pending_with_regions(gpu).0
    }

    /// Cancels any queued-not-yet-started reclaim demand for `gpu`, wakes event-driven bound
    /// waiters whose group/GPU became cancelled, and returns `(lift_gen, cancelled_regions,
    /// all_clear)`.
    pub(crate) fn clear_pending_with_regions(&mut self, gpu: [u8; 16]) -> (u64, Vec<u8>, bool) {
        match self.step(ReclaimInput::ClearPending { gpu }) {
            ReclaimOutput::PendingCleared {
                lift_gen,
                cancelled_regions,
                all_clear,
                wake_waiters,
            } => {
                self.drop_woken_waiters(wake_waiters);
                (lift_gen, cancelled_regions, all_clear)
            }
            other => unreachable!("unexpected output for ClearPending: {other:?}"),
        }
    }

    /// Cancels every active or queued reclaim across all GPUs, waking all waiting bounds
    /// immediately. Returns `true` if any GPU had an active or queued reclaim.
    pub(crate) fn clear_all_pending(&mut self) -> bool {
        match self.step(ReclaimInput::ClearAllPending) {
            ReclaimOutput::AllPendingCleared {
                had_any,
                wake_waiters,
            } => {
                self.drop_woken_waiters(wake_waiters);
                had_any
            }
            other => unreachable!("unexpected output for ClearAllPending: {other:?}"),
        }
    }

    /// Registers an event-driven cancellation receiver for `(gpu, start_lift_epoch, active_group)`,
    /// returning `None` if already cancelled.
    pub(super) fn register_cancel_waiter(
        &mut self,
        gpu: [u8; 16],
        start_lift_epoch: u64,
        active_group: Option<u64>,
    ) -> Option<(u64, Receiver<()>)> {
        let id = match self.step(ReclaimInput::RegisterCancelWaiter {
            gpu,
            start_lift_epoch,
            active_group,
        }) {
            ReclaimOutput::WaiterRegistered(Some(id)) => id,
            ReclaimOutput::WaiterRegistered(None) => return None,
            other => unreachable!("unexpected output for RegisterCancelWaiter: {other:?}"),
        };
        let (tx, rx) = crossbeam_channel::bounded(0);
        self.waiter_signals.insert(id, tx);
        debug_assert_eq!(
            self.control.cancel_waiter_count(),
            self.waiter_signals.len()
        );
        Some((id, rx))
    }

    /// Removes a previously registered cancellation waiter once its `select!` returns.
    pub(super) fn unregister_cancel_waiter(&mut self, waiter_id: u64) {
        let output = self.step(ReclaimInput::UnregisterCancelWaiter { waiter_id });
        debug_assert_eq!(output, ReclaimOutput::Ok);
        self.waiter_signals.remove(&waiter_id);
        debug_assert_eq!(
            self.control.cancel_waiter_count(),
            self.waiter_signals.len()
        );
    }

    /// Marks `gpu` active for a direct pass that no Storage Server demand queued (the epoch's own
    /// pass for its generation, `reclaim_own`, and `reclaim_gpu` in tests) and returns the
    /// starting `lift_epoch` used to detect concurrent lifts or rollbacks.
    pub(super) fn enter_direct_reclaim(&mut self, gpu: [u8; 16]) -> u64 {
        match self.step(ReclaimInput::EnterDirectReclaim { gpu }) {
            ReclaimOutput::DirectEntered { start_lift_epoch } => start_lift_epoch,
            other => unreachable!("unexpected output for EnterDirectReclaim: {other:?}"),
        }
    }

    /// Whether an in-flight reclaim for `gpu` that began at `start_lift_epoch` has been lifted or
    /// cancelled (including when lifted and followed by a brand-new reclaim).
    pub(super) fn is_reclaim_cancelled(&self, gpu: [u8; 16], start_lift_epoch: u64) -> bool {
        self.control.is_reclaim_cancelled(gpu, start_lift_epoch)
    }

    /// Whether every coalesced GPU in active group `gid` has been lifted or cancelled.
    pub(super) fn is_group_cancelled(&self, gid: u64) -> bool {
        self.control.is_group_cancelled(gid)
    }

    /// Current maximum reclaim byte demand across all GPUs coalesced into active group `gid`.
    #[cfg(test)]
    pub(super) fn group_demand_bytes(&self, gid: u64) -> u64 {
        self.control.group_demand_bytes(gid)
    }

    #[cfg(test)]
    pub(super) fn cancel_waiter_count(&self) -> usize {
        self.control.cancel_waiter_count()
    }

    /// Claims `regions` for a unified reclaim pass starting from `gpu`, or coalesces `gpu` into
    /// an already-active group owning any of `regions`.
    pub(super) fn claim_or_coalesce_group(
        &mut self,
        gpu: [u8; 16],
        bytes: u64,
        start_lift_epoch: u64,
        regions: &[u8],
        touched_gpus: &[[u8; 16]],
    ) -> GroupClaim {
        match self.step(ReclaimInput::ClaimOrCoalesceGroup {
            gpu,
            bytes,
            start_lift_epoch,
            regions: regions.to_vec(),
            touched_gpus: touched_gpus.to_vec(),
        }) {
            ReclaimOutput::GroupClaimed(claim) => claim,
            other => unreachable!("unexpected output for ClaimOrCoalesceGroup: {other:?}"),
        }
    }

    /// Releases active group `gid` and its region claims, returning `(reported_peers,
    /// interrupted)` so the caller reports `Reclaimed` for all non-cancelled coalesced GPUs
    /// together.
    pub(super) fn finish_group(&mut self, gid: u64) -> (Vec<[u8; 16]>, bool) {
        match self.step(ReclaimInput::FinishGroup { gid }) {
            ReclaimOutput::GroupFinished {
                reported_peers,
                interrupted,
            } => (reported_peers, interrupted),
            other => unreachable!("unexpected output for FinishGroup: {other:?}"),
        }
    }

    /// Clears `active_gpus` for a GPU that this engine does not serve.
    pub(super) fn clear_foreign_gpu(&mut self, gpu: [u8; 16], start_lift_epoch: u64) {
        let output = self.step(ReclaimInput::ClearForeignGpu {
            gpu,
            start_lift_epoch,
        });
        debug_assert_eq!(output, ReclaimOutput::Ok);
    }

    /// Confirms an `Event::LiftReclaim` on the serial operations thread, removing `gpu` from
    /// active reclaims if `lift_gen` is still current and returning whether all GPUs are now
    /// clear to await unwinding workers and regrow.
    pub(super) fn confirm_lift(&mut self, gpu: [u8; 16], lift_gen: u64) -> bool {
        match self.step(ReclaimInput::ConfirmLift { gpu, lift_gen }) {
            ReclaimOutput::LiftChecked { should_grow } => should_grow,
            other => unreachable!("unexpected output for ConfirmLift: {other:?}"),
        }
    }

    /// Whether any GPU of this engine is currently under an active Storage Server reclaim window.
    pub(crate) fn has_active_reclaim(&self) -> bool {
        self.control.has_active_reclaim()
    }

    /// Whether any GPU has queued reclaim demand waiting for a worker.
    pub(super) fn has_pending_reclaim(&self) -> bool {
        self.control.has_pending_reclaim()
    }

    /// Whether `lift_gen` is still the latest signal for `gpu` (no newer `Event::Reclaim` or
    /// `Event::LiftReclaim` superseded it).
    pub(super) fn is_current_lift(&self, gpu: [u8; 16], lift_gen: u64) -> bool {
        self.control.is_current_lift(gpu, lift_gen)
    }

    /// Pops the queued reclaim demand and starting `lift_epoch` for `gpu` when its worker starts,
    /// returning `None` if `gpu` was already lifted/cancelled or swept into a sibling group before
    /// execution began.
    pub(super) fn take_queued(&mut self, gpu: [u8; 16]) -> Option<(u64, u64)> {
        match self.step(ReclaimInput::TakeQueued { gpu }) {
            ReclaimOutput::QueuedTaken(queued) => queued,
            other => unreachable!("unexpected output for TakeQueued: {other:?}"),
        }
    }

    /// Snapshots each touched GPU's current signal generation before a multi-GPU segment release
    /// starts, so [`Self::credit_freed`] only credits demands that existed *before* the release.
    pub(super) fn snapshot_gens(&self, gpus: &[[u8; 16]]) -> Vec<([u8; 16], u64)> {
        self.control.snapshot_gens(gpus)
    }

    /// Credits `freed_bytes` released across shared multi-GPU segments against pre-release queued
    /// reclaim demands on peer GPUs whose signal generation has not advanced since
    /// `pre_release_gens`.
    pub(super) fn credit_freed(
        &mut self,
        pre_release_gens: &[([u8; 16], u64)],
        freed_bytes: u64,
    ) -> Vec<[u8; 16]> {
        match self.step(ReclaimInput::CreditFreed {
            pre_release_gens: pre_release_gens.to_vec(),
            freed_bytes,
        }) {
            ReclaimOutput::FreedCredited(cleared) => cleared,
            other => unreachable!("unexpected output for CreditFreed: {other:?}"),
        }
    }
}

/// Waits on `workers`'s condvar until all active detached reclaim workers have exited.
pub(super) fn wait_workers_idle(workers: &(Mutex<usize>, Condvar)) {
    let (count, idle) = workers;
    let guard = lock(count);
    drop(idle.wait_while(guard, |active| *active > 0));
}
