//! Dual-generation graph lifecycle, capture-thread lease coordination, and two-tier CUDA driver
//! gate state machines (`graph_lease`).
//!
//! Each submodule defines a pure deterministic state machine verified in place by Verus:
//! - [`lifecycle::GraphLifecycle`]: dual-generation hot-first / lazy-cold graph transitions,
//!   `unexamined` cold-bucket isolation/eviction/preservation, retarget lease inheritance, and
//!   range-lease stream retirement (`NoUnmappedUse`, `RetargetLeaseInherited`,
//!   `UnexaminedNeverServedAsTrial`, `UnexaminedEvictedOnCommit`,
//!   `UnexaminedPreservedOnRollback`, `PendingEmptyBeforeCommit`).
//! - [`capture::CaptureCoordinator`]: capture-thread `Work`/`Instances`/`Stash` lease ownership,
//!   cancellation, idempotent background vs. on-demand handoff, readiness tracking, and priority
//!   `Renew` preemption (`NoStaleInstallAfterCancel`, `NoUnmapWhileCaptureHoldsLease`,
//!   `RenewPreemptsColdCapture`).
//! - [`gate::TwoTierGate`]: two-tier phase-alternating bipartite mutual exclusion
//!   (`capture_plan` + `driver`) and per-thread acyclic lock ordering (`GateMutualExclusion`,
//!   `LockOrderAcyclic`).

pub mod capture;
pub mod gate;
pub mod lifecycle;

pub use capture::{
    BucketId, CaptureAction, CaptureCoordinator, CaptureInput, CaptureOutput, GenId,
    InstallDecision, OnDemandDecision, RunnerId, StashOutcome, WorkerKey,
};
pub use gate::{BipartiteGate, GateError, GateInput, GateOutput, ThreadLockState, TwoTierGate};
pub use lifecycle::{
    CommitPlan, GraphId, GraphLifecycle, GraphRecord, GraphState, InstallOutcome, LifecycleError,
    LifecycleInput, LifecycleOutput, Phase, RangeId, RangeRecord, RollbackPlan, StreamItem,
    StreamItemKind,
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lifecycle_unexamined_trial_isolation_commit_evict_and_rollback_preserve() {
        let mut lc = GraphLifecycle::new(1);
        lc.map_range(0).unwrap();
        // Capture hot bucket 10 under gen 1.
        lc.install_background(10, 1, true, &[0]).unwrap();
        // Prepare gen 2 examining only hot bucket 10.
        lc.prepare(2, &[10]).unwrap();
        // Cold bucket 20 captured on demand under serving gen 1 -> enters `unexamined`.
        lc.install_on_demand(20, 1, &[0]).unwrap();
        assert_eq!(lc.chosen(20, Some(1)), Some(1));

        // Hot bucket 10 retargeted for gen 2, inheriting range 0 lease.
        let retargeted = lc.retarget(10, 2).unwrap();
        assert!(lc.graph_leases.contains_key(&(retargeted, 0)));
        lc.switch_buckets(2, &[10]).unwrap();
        lc.switch(2).unwrap();

        // During Trial, unexamined bucket 20 MUST NOT serve gen 1 under stamp 2.
        assert_eq!(lc.chosen(20, Some(2)), None);
        assert_eq!(lc.needs_capture(20, Some(2)), Some(2));
        // Under an older stamp 1 (kept), gen 1 is still chosen.
        assert_eq!(lc.chosen(20, Some(1)), Some(1));

        // Build a matching Trial state to verify rollback preserves unexamined bucket 20.
        let mut rolled = GraphLifecycle::new(1);
        rolled.map_range(0).unwrap();
        rolled.install_background(10, 1, true, &[0]).unwrap();
        rolled.prepare(2, &[10]).unwrap();
        rolled.install_on_demand(20, 1, &[0]).unwrap();
        rolled.retarget(10, 2).unwrap();
        rolled.switch_buckets(2, &[10]).unwrap();
        rolled.switch(2).unwrap();
        let rb = rolled.rollback(2).unwrap();
        assert_eq!(rb.restored_serving, 1);
        assert_eq!(rolled.chosen(20, Some(1)), Some(1));

        // Commit evicts unexamined bucket 20 of gen 1 and superseded bucket 10 of gen 1.
        let cm = lc.commit(2).unwrap();
        assert!(cm.evict.contains(&(20, 1)));
        assert!(cm.evict.contains(&(10, 1)));
        assert_eq!(lc.chosen(20, Some(2)), None);
        assert_eq!(lc.chosen(10, Some(2)), Some(2));

        // Range 0 cannot be released while retargeted live graph still holds its lease.
        lc.give_back_range(0).unwrap();
        assert_eq!(lc.release_range(0), Err(LifecycleError::RangeStillLeased));
    }

    #[test]
    fn capture_coordinator_enforces_cancel_drain_and_renew_preemption() {
        let mut cc = CaptureCoordinator::new();
        assert!(cc.register_instance(0, 1));
        assert!(cc.submit_work(1));
        assert_eq!(
            cc.dispatch_next(),
            CaptureAction::StartBgWork { generation: 1 }
        );

        // Prepare gen 2 cancels older gen 1 background work and submits gen 2 work.
        cc.cancel_background_older_than(2);
        assert_eq!(
            cc.finish_bg_capture(1, (0, 5), true),
            StashOutcome::DroppedCancelled
        );
        assert_eq!(
            cc.take_for_install(1, (0, 5)),
            InstallDecision::DropCancelled
        );
        cc.finish_active_work();

        // Start gen 2 cold work, then enqueue high-priority Renew: Renew must preempt cold work.
        assert!(cc.submit_work(2));
        assert_eq!(
            cc.dispatch_next(),
            CaptureAction::StartBgWork { generation: 2 }
        );
        assert!(cc.enqueue_renew(0, 2));
        assert_eq!(
            cc.dispatch_next(),
            CaptureAction::RunRenew {
                runner: 0,
                generation: 2
            }
        );

        // Retiring gen 2 cannot complete drain while active_work == Some(2).
        cc.cancel_and_drain(2);
        assert!(!cc.is_drained(2));
        assert_eq!(
            cc.dispatch_next(),
            CaptureAction::RunBgBucket { generation: 2 }
        );
        cc.finish_active_work();
        // Default instance still holds gen 2, so drain still blocks until Renew moves off 2.
        assert!(cc.flush_drains().is_empty());
        assert!(cc.enqueue_renew(0, 3));
        assert_eq!(
            cc.dispatch_next(),
            CaptureAction::RunRenew {
                runner: 0,
                generation: 3
            }
        );
        assert_eq!(
            cc.dispatch_next(),
            CaptureAction::CompleteDrain { generation: 2 }
        );
        assert!(cc.is_drained(2));
    }

    #[test]
    fn two_tier_gate_enforces_mutual_exclusion_and_lock_order() {
        let mut gate = TwoTierGate::new();
        // Thread 1 enters Capture (Tier 1 A).
        assert_eq!(
            gate.step(GateInput::EnterCapture {
                thread: 1,
                waited: false,
            }),
            GateOutput::Entered { reentrant: false }
        );
        // Thread 2 cannot enter Plan (Tier 1 B) while Capture is active.
        assert_eq!(
            gate.step(GateInput::EnterPlan {
                thread: 2,
                waited: false,
            }),
            GateOutput::Refused(GateError::Blocked)
        );
        // Thread 1 can re-enter Capture and enter DriverOp (Tier 1 < Tier 2).
        assert_eq!(
            gate.step(GateInput::EnterCapture {
                thread: 1,
                waited: false,
            }),
            GateOutput::Entered { reentrant: true }
        );
        assert_eq!(
            gate.step(GateInput::EnterDriverOp {
                thread: 1,
                waited: false,
            }),
            GateOutput::Entered { reentrant: false }
        );
        // Thread 3 enters DriverOp, then tries to acquire Tier 1 Plan -> LockOrderInversion!
        assert_eq!(
            gate.step(GateInput::EnterDriverOp {
                thread: 3,
                waited: false,
            }),
            GateOutput::Entered { reentrant: false }
        );
        assert_eq!(
            gate.step(GateInput::EnterPlan {
                thread: 3,
                waited: false,
            }),
            GateOutput::Refused(GateError::TierOrderInversion)
        );
        // Exiting thread 3's DriverOp prunes its zero-depth entry from `gate.threads`.
        assert!(gate.threads.contains_key(&3));
        assert_eq!(
            gate.step(GateInput::ExitDriverOp { thread: 3 }),
            GateOutput::Exited { notify: false }
        );
        assert!(!gate.threads.contains_key(&3));
    }

    #[test]
    fn two_tier_gate_rejects_same_thread_collective_submit_driver_op_reentrancy() {
        let mut gate = TwoTierGate::new();

        // Thread 1 enters CollectiveSubmit, then tries DriverOp or Tier 1 -> fail-fast errors.
        assert_eq!(
            gate.step(GateInput::EnterCollectiveSubmit {
                thread: 1,
                waited: false,
            }),
            GateOutput::Entered { reentrant: false }
        );
        assert_eq!(gate.thread_state(1).collective_submit_depth, 1);
        assert_eq!(
            gate.step(GateInput::EnterDriverOp {
                thread: 1,
                waited: false,
            }),
            GateOutput::Refused(GateError::DriverOpWhileSubmit)
        );
        assert_eq!(
            gate.step(GateInput::EnterCapture {
                thread: 1,
                waited: false,
            }),
            GateOutput::Refused(GateError::TierOrderInversion)
        );
        assert_eq!(
            gate.step(GateInput::EnterPlan {
                thread: 1,
                waited: false,
            }),
            GateOutput::Refused(GateError::TierOrderInversion)
        );
        // Re-entrant CollectiveSubmit succeeds and exit prunes zero-depth thread entry.
        assert_eq!(
            gate.step(GateInput::EnterCollectiveSubmit {
                thread: 1,
                waited: false,
            }),
            GateOutput::Entered { reentrant: true }
        );
        assert_eq!(
            gate.step(GateInput::ExitCollectiveSubmit { thread: 1 }),
            GateOutput::Exited { notify: false }
        );
        assert!(gate.threads.contains_key(&1));
        assert_eq!(
            gate.step(GateInput::ExitCollectiveSubmit { thread: 1 }),
            GateOutput::Exited { notify: false }
        );
        assert!(!gate.threads.contains_key(&1));

        // Reverse direction: DriverOp -> CollectiveSubmit fails fast with SubmitWhileDriverOp.
        assert_eq!(
            gate.step(GateInput::EnterDriverOp {
                thread: 2,
                waited: false,
            }),
            GateOutput::Entered { reentrant: false }
        );
        assert_eq!(
            gate.step(GateInput::EnterCollectiveSubmit {
                thread: 2,
                waited: false,
            }),
            GateOutput::Refused(GateError::SubmitWhileDriverOp)
        );
        assert_eq!(
            gate.step(GateInput::ExitDriverOp { thread: 2 }),
            GateOutput::Exited { notify: false }
        );
        assert!(!gate.threads.contains_key(&2));
    }

    #[test]
    fn lifecycle_return_leases_and_capture_coordinator_reclaim_history() {
        // S9-046: GraphLifecycle::return_leases reclaims `graphs` and `graph_names`.
        let mut lc = GraphLifecycle::new(1);
        lc.map_range(0).unwrap();
        let InstallOutcome::Installed(Some(gid)) =
            lc.install_background(10, 1, true, &[0]).unwrap()
        else {
            panic!("expected graph id");
        };
        assert!(lc.graphs.contains_key(&gid));
        assert!(lc.graph_names.contains_key(&(gid, 0)));
        lc.drop_graph(gid).unwrap();
        lc.return_leases(gid).unwrap();
        assert!(!lc.graphs.contains_key(&gid));
        assert!(!lc.graph_names.contains_key(&(gid, 0)));
        assert!(!lc.graph_leases.contains_key(&(gid, 0)));

        // S9-046: CaptureCoordinator compacts contiguous drained generations out of
        // `retired`, `drained`, and `bg_cancelled` while preserving out-of-order rollbacks.
        let mut cc = CaptureCoordinator::new();
        assert!(cc.register_instance(0, 1));
        // Roll back gen 2 before gen 1 drains: gen 2 stays in maps until gen 1 also drains.
        cc.cancel_and_drain(2);
        assert_eq!(cc.flush_drains(), vec![2]);
        assert!(cc.is_drained(2));
        assert!(!cc.is_drained(1));
        assert_eq!(cc.drained_below, 1);

        // Renew to gen 3, then cancel & drain gen 1 -> both gen 1 and gen 2 compact away!
        assert!(cc.enqueue_renew(0, 3));
        assert!(cc.run_renew_for(0, 3));
        cc.cancel_and_drain(1);
        assert_eq!(cc.flush_drains(), vec![1]);
        assert_eq!(cc.drained_below, 3);
        assert!(cc.drained.is_empty());
        assert!(cc.retired.is_empty());
        assert!(cc.bg_cancelled.is_empty());
        assert!(cc.is_drained(1));
        assert!(cc.is_drained(2));
        assert!(cc.is_retired(1));
        assert!(cc.is_retired(2));
        assert!(cc.is_bg_cancelled(1));
        assert!(cc.is_bg_cancelled(2));
        assert!(!cc.is_drained(3));
        assert!(!cc.is_retired(3));
    }

    #[test]
    fn on_demand_capture_now_does_not_prematurely_mark_readiness() {
        let mut cc = CaptureCoordinator::new();
        cc.begin_readiness(2, vec![(0, 7)], 1, 1);
        assert_eq!(
            cc.on_demand_capture(2, (0, 7)),
            OnDemandDecision::CaptureNow
        );
        assert_eq!(cc.readiness_settled(2, None), None);
        cc.mark_ready(2, (0, 7));
        assert_eq!(cc.readiness_settled(2, None), Some(Ok(())));
    }
}
