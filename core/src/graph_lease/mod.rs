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
//! - [`gate::GroupMutex`] & [`gate::ThreadLockState`]: verified bipartite mutual exclusion
//!   with strict-priority Side-B deferral, five-rank total lock ordering (`LaunchBarrier <
//!   DeviceWindow < CapturePlan < GraphDriver < DriverGate`), `GroupMode` collective participation,
//!   and proof-only composed deadlock freedom (`GateSystem`).
//! - `refinement` (`#[cfg(verus_keep_ghost)]`): proof-only refinement coupling both
//!   [`lifecycle::GraphLifecycle`] and [`capture::CaptureCoordinator`] to the single runtime
//!   address-region authority [`crate::regions::PermissionMap`] and transitively to
//!   [`crate::ledger::model`] and [`crate::device::DeviceModel`].

pub mod capture;
pub mod collective;
pub mod gate;
pub mod lifecycle;
#[cfg(verus_keep_ghost)]
pub mod refinement;

pub use capture::{
    BucketId, CaptureAction, CaptureCoordinator, CaptureInput, CaptureOutput, ColdFinishDecision,
    ColdFinishKind, ColdInstallDecision, ColdQuery, ColdState, Generation, InstallDecision,
    OnDemandDecision, RunnerId, StashOutcome, WorkerKey,
};
pub use collective::{
    CollectiveLease, CollectiveLeaseInput, CollectiveLeaseOutput, GpuId, Holder, HolderId,
    HolderMode, OwnerId, StepLease,
};
pub use gate::{
    GateError, GateInput, GateOutput, GroupMode, GroupMutex, LockRank, ThreadLockInput,
    ThreadLockOutput, ThreadLockState,
};
pub use lifecycle::{
    BucketRole, CommitPlan, GraphId, GraphLifecycle, GraphRecord, GraphState, InstallOutcome,
    LifecycleError, LifecycleInput, LifecycleOutput, Phase, RangeId, RangeMapping, RollbackPlan,
    StreamItem, StreamItemKind,
};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::machine::Machine;

    #[test]
    fn lifecycle_unexamined_trial_isolation_commit_evict_and_rollback_preserve() {
        let mut lc = GraphLifecycle::new(1);
        lc.map_range(0).unwrap();
        // Capture hot bucket 10 under gen 1.
        lc.install_background(10, 1, true, &[0]).unwrap();
        // Prepare gen 2 examining only hot bucket 10.
        lc.prepare(2, &[10]).unwrap();
        assert_eq!(lc.roles.get(&10), Some(&BucketRole::Pending));
        assert_eq!(lc.pending_buckets(), vec![10]);
        // Cold bucket 20 captured on demand under serving gen 1 -> enters `Unexamined`.
        lc.install_on_demand(20, 1, &[0]).unwrap();
        assert_eq!(lc.roles.get(&20), Some(&BucketRole::Unexamined));
        assert_eq!(lc.chosen(20, Some(1)), Some(1));

        // Hot bucket 10 retargeted for gen 2, inheriting range 0 lease; transitions Pending -> Held.
        let retargeted = lc.retarget(10, 2).unwrap();
        assert!(lc.graph_leases.contains_key(&(retargeted, 0)));
        assert_eq!(lc.roles.get(&10), Some(&BucketRole::Held));
        lc.switch_buckets(2, &[10]).unwrap();
        assert_eq!(lc.roles.get(&10), Some(&BucketRole::Switched));
        lc.switch(2).unwrap();
        // Switched bucket leaves `roles` in Trial; Unexamined bucket remains isolated.
        assert_eq!(lc.roles.get(&10), None);
        assert_eq!(lc.roles.get(&20), Some(&BucketRole::Unexamined));
        assert!(lc.has_unexamined());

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
        assert!(rolled.roles.is_empty());
        assert_eq!(rolled.chosen(20, Some(1)), Some(1));

        // Commit evicts unexamined bucket 20 of gen 1 and superseded bucket 10 of gen 1.
        let cm = lc.commit(2).unwrap();
        assert!(lc.roles.is_empty());
        assert!(!lc.has_unexamined());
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
        assert_eq!(cc.complete_next_drain(), None);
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
    fn bipartite_gate_enforces_mutual_exclusion_and_strict_priority_deferral() {
        let mut gate = GroupMutex::new();
        assert!(gate.can_enter_a());
        assert!(gate.can_enter_b());
        assert!(!gate.should_defer_b());

        // Side A enters: Side B cannot enter and must defer.
        assert!(gate.finish_enter_a(false));
        assert_eq!(gate.active_a, 1);
        assert!(!gate.can_enter_b());
        assert!(gate.should_defer_b());

        // Strict-priority Side B defers without registering in `waiters_b` or flipping `prefer_a`.
        assert!(gate.begin_defer_b());
        assert_eq!(gate.deferred_b, 1);
        assert_eq!(gate.waiters_b, 0);
        assert!(gate.prefer_a);
        // Second Side A still enters freely while Side B defers.
        assert!(gate.can_enter_a());
        assert!(gate.finish_enter_a(false));
        assert_eq!(gate.active_a, 2);

        // First Side A exits: another Side A remains active -> no wake yet.
        assert!(!gate.exit_a());
        assert_eq!(gate.active_a, 1);
        // Final Side A exits with `deferred_b == 1` -> must wake deferred Side B!
        assert!(gate.exit_a());
        assert_eq!(gate.active_a, 0);
        assert!(!gate.should_defer_b());
        assert!(gate.end_defer_b());
        assert_eq!(gate.deferred_b, 0);

        // Side B enters, Side A queues a waiter -> Side B must defer and exit_b wakes Side A.
        assert!(gate.finish_enter_b(false));
        assert!(gate.begin_wait_a());
        assert!(gate.should_defer_b());
        assert!(gate.prefer_a);
        assert!(gate.exit_b());
        assert!(gate.can_enter_a());
        assert!(gate.finish_enter_a(true));
        assert!(!gate.exit_a());

        // Symmetric anti-daisy-chaining: when 4 concurrent Side A holders (e.g. multi-worker
        // background captures) are active and Side B (`plan` / `GroupMode::Eager`) begins waiting,
        // `prefer_a` flips to `false` immediately so no Side A holder exiting its current bucket
        // can barge into a second bucket ahead of Side B.
        let mut cp = GroupMutex::new();
        for _ in 0..4 {
            assert!(cp.can_enter_a());
            assert!(cp.finish_enter_a(false));
        }
        assert!(cp.prefer_a);
        assert!(cp.begin_wait_b());
        assert!(!cp.prefer_a);
        assert!(!cp.can_enter_a());
        // Three of four Side A holders finish their current bucket: Side A still cannot re-enter!
        for _ in 0..3 {
            assert!(!cp.exit_a());
            assert!(!cp.can_enter_a());
            assert!(cp.begin_wait_a());
            assert!(!cp.prefer_a);
        }
        // Final Side A holder exits -> wakes waiting Side B immediately.
        assert!(cp.exit_a());
        assert!(cp.can_enter_b());
        assert!(!cp.can_enter_a());
        // Side B enters: last Side B waiter drains while Side A waiters remain -> flips `prefer_a`
        // back to `true` so new Side B arrivals cannot daisy-chain past waiting Side A.
        assert!(cp.finish_enter_b(true));
        assert!(cp.prefer_a);
        assert!(!cp.can_enter_b());
        assert!(cp.exit_b());
        assert!(cp.can_enter_a());
    }

    #[test]
    fn capture_coordinator_cold_lifecycle_eviction_retry_and_lease_drain() {
        let mut cc = CaptureCoordinator::new();
        cc.set_staged_cold_install(true);
        assert!(!cc.is_cold_blocked(1));

        // 1. Admit a cold bucket on gen 1, mark active, and verify active_cold blocks drain.
        let epoch0 = cc.try_start_cold(1, (0, 10)).expect("gen 1 admitted");
        assert!(cc.begin_active_cold(1));
        assert!(cc.gen_lease_held(1));
        assert_eq!(cc.query_cold_status(1, (0, 10)), ColdQuery::Pending);

        // 2. Prepare(2) cancels ONLY currently in-flight/stashed cold captures < 2 without
        //    blocking new cold admissions on live serving gen 1!
        cc.take(CaptureInput::CancelBackgroundOlderThan { next: 2 });
        assert_eq!(cc.next(), Some(CaptureOutput::Ack));
        cc.take(CaptureInput::CancelInFlightCold { below: 2 });
        assert_eq!(cc.next(), Some(CaptureOutput::Ack));
        assert!(cc.is_bg_cancelled(1));
        assert!(!cc.is_cold_blocked(1));
        assert!(cc.is_cold_job_cancelled(1, epoch0, (0, 10)));

        // Stale epoch0 finishing after CancelInFlightCold is dropped cleanly.
        cc.finish_active_cold();
        assert_eq!(
            cc.finish_cold(1, epoch0, (0, 10), ColdFinishKind::Captured),
            ColdFinishDecision::DroppedCancelled {
                settle_waiters: false
            }
        );

        // 3. New cold admission on live gen 1 succeeds during Prepare(2), transient retry leaves
        //    no permanent tombstone, and immediate re-admission succeeds with a fresh token.
        let epoch1 = cc
            .try_start_cold(1, (0, 10))
            .expect("gen 1 stays unblocked during Prepare(2)");
        assert_ne!(epoch1, epoch0);
        assert_eq!(
            cc.finish_cold(1, epoch1, (0, 10), ColdFinishKind::TransientRetry),
            ColdFinishDecision::Retryable
        );
        assert_eq!(cc.query_cold_status(1, (0, 10)), ColdQuery::Pending);
        let epoch2 = cc.try_start_cold(1, (0, 10)).expect("retry re-admitted");
        assert_ne!(epoch2, epoch1);

        // Stashing holds a lease of gen 1 until taken/discarded.
        assert_eq!(
            cc.finish_cold(1, epoch2, (0, 10), ColdFinishKind::Captured),
            ColdFinishDecision::Stashed { direct: false }
        );
        assert!(cc.gen_lease_held(1));
        assert_eq!(cc.query_cold_status(1, (0, 10)), ColdQuery::Ready);
        assert_eq!(
            cc.take_cold_for_install(1, (0, 10)),
            ColdInstallDecision::Install
        );
        assert!(!cc.gen_lease_held(1));

        // 4. Mark ready then evict_ready: query_cold_status immediately drops back to Pending.
        cc.mark_ready(1, (0, 10));
        assert_eq!(cc.query_cold_status(1, (0, 10)), ColdQuery::Ready);
        cc.take(CaptureInput::EvictReady {
            generation: 1,
            runner: 0,
            bucket: 10,
        });
        assert_eq!(cc.next(), Some(CaptureOutput::Ack));
        assert_eq!(cc.query_cold_status(1, (0, 10)), ColdQuery::Pending);

        // 5. Permanent failure writes a tombstone that survives CancelInFlightCold, while
        //    CommitCold(2) permanently blocks gen 1 and purges its entries.
        let epoch_fail = cc.try_start_cold(1, (0, 11)).unwrap();
        assert_eq!(
            cc.finish_cold(1, epoch_fail, (0, 11), ColdFinishKind::PermanentFailure),
            ColdFinishDecision::Failed
        );
        assert_eq!(cc.query_cold_status(1, (0, 11)), ColdQuery::Failed);
        cc.cancel_in_flight_cold(2);
        assert_eq!(cc.query_cold_status(1, (0, 11)), ColdQuery::Failed);
        cc.take(CaptureInput::CommitCold { generation: 2 });
        assert_eq!(cc.next(), Some(CaptureOutput::Ack));
        assert!(cc.is_cold_blocked(1));
        assert!(!cc.is_cold_blocked(2));
        assert!(!cc.cold_state.contains_key(&(1, (0, 11))));
    }

    #[test]
    fn thread_lock_state_enforces_five_rank_total_order_and_group_participation() {
        let mut ts = ThreadLockState::new();

        // Valid ascending order: DeviceWindow (1) -> CapturePlan::Plan (2) -> GraphDriver (3) -> DriverOp (4).
        assert!(ts.check_enter_launch_barrier().is_ok());
        assert!(ts.try_enter_device_window().is_ok());
        assert_eq!(
            ts.check_enter_launch_barrier(),
            Err(GateError::LockOrderViolation)
        );
        // Second DeviceWindow on the same thread is refused immediately.
        assert_eq!(
            ts.try_enter_device_window(),
            Err(GateError::LockOrderViolation)
        );
        assert_eq!(ts.try_enter_plan(), Ok(true));
        assert_eq!(ts.try_enter_plan(), Ok(false));
        assert_eq!(ts.try_enter_capture(), Err(GateError::CaptureWhilePlan));
        assert!(ts.try_enter_graph_driver().is_ok());
        assert_eq!(
            ts.try_enter_graph_driver(),
            Err(GateError::LockOrderViolation)
        );
        assert_eq!(ts.try_enter_driver_op(), Ok(true));
        assert_eq!(ts.try_enter_driver_op(), Ok(false));
        // Entering any lower rank while holding DriverOp is refused immediately.
        assert_eq!(ts.try_enter_plan(), Err(GateError::LockOrderViolation));
        assert_eq!(
            ts.try_enter_device_window(),
            Err(GateError::LockOrderViolation)
        );
        assert_eq!(
            ts.check_acquire_group(GroupMode::GraphSubmit),
            Err(GateError::SubmitWhileDriverOp)
        );
        assert_eq!(
            ts.check_acquire_group(GroupMode::Eager),
            Err(GateError::SubmitWhileDriverOp)
        );
        // Unwind cleanly in reverse order.
        assert_eq!(ts.exit_driver_op(), Ok(false));
        assert_eq!(ts.exit_driver_op(), Ok(true));
        assert!(ts.exit_graph_driver().is_ok());
        assert_eq!(ts.exit_plan(), Ok(false));
        assert_eq!(ts.exit_plan(), Ok(true));
        assert!(ts.exit_device_window().is_ok());
        assert!(ts.check_enter_launch_barrier().is_ok());

        // GroupHold(GraphSubmit) participation: skips graph-launch lock, rejects DriverOp and lower ranks.
        assert!(ts.check_acquire_group(GroupMode::GraphSubmit).is_ok());
        assert_eq!(ts.try_join_group(GroupMode::GraphSubmit), Ok(true));
        assert!(!ts.needs_graph_launch_lock());
        assert!(!ts.try_enter_graph_launch());
        assert_eq!(
            ts.try_enter_driver_op(),
            Err(GateError::DriverOpWhileSubmit)
        );
        assert_eq!(ts.try_enter_plan(), Err(GateError::LockOrderViolation));
        assert_eq!(ts.try_enter_capture(), Err(GateError::LockOrderViolation));
        assert_eq!(
            ts.try_enter_device_window(),
            Err(GateError::LockOrderViolation)
        );
        assert_eq!(
            ts.try_join_group(GroupMode::Eager),
            Err(GateError::IncompatibleGroupMode)
        );
        assert_eq!(ts.leave_group(GroupMode::GraphSubmit), Ok(true));

        // GroupHold(Eager) participation: skips graph-launch lock AND run_plan_gated, rejects DriverOp/Capture.
        assert!(ts.check_acquire_group(GroupMode::Eager).is_ok());
        assert_eq!(ts.try_join_group(GroupMode::Eager), Ok(true));
        assert!(!ts.needs_graph_launch_lock());
        assert!(!ts.needs_plan_gate_for_run_plan(false));
        assert!(!ts.needs_plan_gate_for_run_plan(true));
        assert_eq!(
            ts.try_enter_driver_op(),
            Err(GateError::DriverOpWhileSubmit)
        );
        assert_eq!(ts.try_enter_capture(), Err(GateError::CaptureWhilePlan));
        assert_eq!(ts.try_join_group(GroupMode::Eager), Ok(false));
        assert_eq!(ts.leave_group(GroupMode::Eager), Ok(false));
        assert_eq!(ts.leave_group(GroupMode::Eager), Ok(true));

        // Solo graph launch acquires Tier 2 Side A and blocks DriverOp until exited.
        assert!(ts.needs_graph_launch_lock());
        assert!(ts.try_enter_graph_launch());
        assert_eq!(
            ts.try_enter_driver_op(),
            Err(GateError::DriverOpWhileSubmit)
        );
        assert!(ts.exit_graph_launch().is_ok());
        assert!(ts.needs_graph_launch_lock());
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
        assert_eq!(cc.complete_next_drain(), Some(2));
        assert_eq!(cc.complete_next_drain(), None);
        assert!(cc.is_drained(2));
        assert!(!cc.is_drained(1));
        assert_eq!(cc.drained_below, 1);

        // Renew to gen 3, then cancel & drain gen 1 -> both gen 1 and gen 2 compact away!
        assert!(cc.enqueue_renew(0, 3));
        assert!(cc.run_renew_for(0, 3));
        cc.cancel_and_drain(1);
        assert_eq!(cc.complete_next_drain(), Some(1));
        assert_eq!(cc.complete_next_drain(), None);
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

    #[test]
    fn graph_lifecycle_and_capture_coordinator_couple_with_permission_map() {
        use crate::regions::{PermissionMap, RegionAccess, RegionError, RegionInput, RegionOutput};

        let step_pm = |pm: &mut PermissionMap, input: RegionInput| -> RegionOutput {
            pm.take(input);
            pm.next()
                .expect("every PermissionMap input produces one output")
        };

        // 1. GraphLifecycle range lease + retarget inheritance <-> PermissionMap.
        let mut lc = GraphLifecycle::new(1);
        let mut pm = PermissionMap::new();
        lc.map_range(7).unwrap();
        let RegionOutput::Granted { region: r0 } = step_pm(
            &mut pm,
            RegionInput::Map {
                start: 7,
                bytes: 1,
                access: RegionAccess::ReadWrite,
            },
        ) else {
            panic!("expected Map granted");
        };

        let InstallOutcome::Installed(Some(src_gid)) =
            lc.install_background(10, 1, true, &[7]).unwrap()
        else {
            panic!("expected source graph id");
        };
        let dst_gid = lc.retarget_graph(src_gid).unwrap();

        // Owner gives back range 7 -> PermissionMap::Retire granted, Unmap refused while leased.
        lc.give_back_range(7).unwrap();
        assert_eq!(
            step_pm(&mut pm, RegionInput::Retire { region: r0 }),
            RegionOutput::Granted { region: r0 }
        );
        assert_eq!(
            step_pm(&mut pm, RegionInput::Unmap { region: r0 }),
            RegionOutput::Refused {
                rule: RegionError::State
            }
        );

        // Dropping and returning `src_gid` alone does not free range 7 because `dst_gid` inherited it.
        lc.drop_graph(src_gid).unwrap();
        lc.return_leases(src_gid).unwrap();
        assert_eq!(lc.release_range(7), Err(LifecycleError::RangeStillLeased));
        assert_eq!(
            step_pm(&mut pm, RegionInput::Unmap { region: r0 }),
            RegionOutput::Refused {
                rule: RegionError::State
            }
        );

        // Once `dst_gid` is also dropped and returned, ReleaseRange succeeds -> Drain + Unmap grant,
        // and RemapRange allocates a strictly fresh region ID distinct from `r0`.
        lc.drop_graph(dst_gid).unwrap();
        lc.return_leases(dst_gid).unwrap();
        lc.release_range(7).unwrap();
        assert_eq!(
            step_pm(&mut pm, RegionInput::Drain { region: r0 }),
            RegionOutput::Granted { region: r0 }
        );
        assert_eq!(
            step_pm(&mut pm, RegionInput::Unmap { region: r0 }),
            RegionOutput::Granted { region: r0 }
        );
        lc.remap_range(7).unwrap();
        let RegionOutput::Granted { region: r1 } = step_pm(
            &mut pm,
            RegionInput::Map {
                start: 7,
                bytes: 1,
                access: RegionAccess::ReadWrite,
            },
        ) else {
            panic!("expected Remap granted");
        };
        assert_ne!(r1, r0);

        // 2. CaptureCoordinator generation drain <-> PermissionMap.
        let mut cc = CaptureCoordinator::new();
        let mut cpm = PermissionMap::new();
        let RegionOutput::Granted { region: g1_reg } = step_pm(
            &mut cpm,
            RegionInput::Map {
                start: 1,
                bytes: 1,
                access: RegionAccess::ReadWrite,
            },
        ) else {
            panic!("expected gen 1 Map granted");
        };
        assert!(cc.register_instance(0, 1));
        cc.cancel_and_drain(1);
        assert_eq!(
            step_pm(&mut cpm, RegionInput::Retire { region: g1_reg }),
            RegionOutput::Granted { region: g1_reg }
        );
        // Default instance still holds gen 1 -> drain blocks and PermissionMap refuses Unmap.
        assert!(!cc.complete_drain_for(1));
        assert_eq!(
            step_pm(&mut cpm, RegionInput::Unmap { region: g1_reg }),
            RegionOutput::Refused {
                rule: RegionError::State
            }
        );
        // Renew moves runner 0 off gen 1 -> CompleteDrain fires -> Drain + Unmap grant.
        assert!(cc.enqueue_renew(0, 2));
        assert_eq!(
            cc.dispatch_next(),
            CaptureAction::RunRenew {
                runner: 0,
                generation: 2
            }
        );
        assert_eq!(
            cc.dispatch_next(),
            CaptureAction::CompleteDrain { generation: 1 }
        );
        assert_eq!(
            step_pm(&mut cpm, RegionInput::Drain { region: g1_reg }),
            RegionOutput::Granted { region: g1_reg }
        );
        assert_eq!(
            step_pm(&mut cpm, RegionInput::Unmap { region: g1_reg }),
            RegionOutput::Granted { region: g1_reg }
        );
    }

    fn drain_collective(m: &mut CollectiveLease) -> Vec<CollectiveLeaseOutput> {
        let mut out = Vec::new();
        while let Some(ev) = m.next() {
            out.push(ev);
        }
        out
    }

    #[test]
    fn collective_lease_disjoint_holders_start_exclusive_without_revocation() {
        let mut m = CollectiveLease::new();
        m.take(CollectiveLeaseInput::Register {
            owner: 1,
            holder: 10,
            gpus: vec![3, 1, 0, 2, 1],
        });
        assert_eq!(
            drain_collective(&mut m),
            vec![CollectiveLeaseOutput::Registered {
                owner: 1,
                holder: 10,
                exclusive: true,
            }]
        );
        assert_eq!(m.holder_mode(10), Some(HolderMode::Exclusive));

        m.take(CollectiveLeaseInput::Register {
            owner: 2,
            holder: 20,
            gpus: vec![4, 5, 6, 7],
        });
        assert_eq!(
            drain_collective(&mut m),
            vec![CollectiveLeaseOutput::Registered {
                owner: 2,
                holder: 20,
                exclusive: true,
            }]
        );
        assert_eq!(m.holder_mode(10), Some(HolderMode::Exclusive));
        assert_eq!(m.holder_mode(20), Some(HolderMode::Exclusive));
    }

    #[test]
    fn collective_lease_overlap_revoke_yield_alternating_steps_and_repromotion() {
        let mut m = CollectiveLease::new();
        let all8: Vec<GpuId> = (0..8).collect();
        m.take(CollectiveLeaseInput::Register {
            owner: 1,
            holder: 45,
            gpus: all8.clone(),
        });
        assert_eq!(
            drain_collective(&mut m),
            vec![CollectiveLeaseOutput::Registered {
                owner: 1,
                holder: 45,
                exclusive: true,
            }]
        );

        // Epoch 46 registers on the same 8 GPUs -> revokes 45, registers 46 Contended.
        m.take(CollectiveLeaseInput::Register {
            owner: 2,
            holder: 46,
            gpus: all8,
        });
        assert_eq!(
            drain_collective(&mut m),
            vec![
                CollectiveLeaseOutput::RevokeExclusive {
                    owner: 1,
                    holder: 45,
                },
                CollectiveLeaseOutput::Registered {
                    owner: 2,
                    holder: 46,
                    exclusive: false,
                },
            ]
        );
        assert_eq!(m.holder_mode(45), Some(HolderMode::Revoking));
        assert_eq!(m.holder_mode(46), Some(HolderMode::Contended));

        // 46 cannot start a step while 45 is still Revoking.
        m.take(CollectiveLeaseInput::AcquireStep {
            owner: 2,
            holder: 46,
            seq: 1,
        });
        assert!(drain_collective(&mut m).is_empty());
        assert!(m.active_steps().is_empty());
        assert_eq!(m.waiting_steps().len(), 1);

        // 45 yields -> 46 immediately receives StepGranted(seq=1).
        m.take(CollectiveLeaseInput::Yielded {
            owner: 1,
            holder: 45,
        });
        assert_eq!(
            drain_collective(&mut m),
            vec![CollectiveLeaseOutput::StepGranted {
                owner: 2,
                holder: 46,
                seq: 1,
            }]
        );
        assert_eq!(m.active_steps().len(), 1);

        // 45 queues while 46 is active; 46 releases -> 45 granted.
        m.take(CollectiveLeaseInput::AcquireStep {
            owner: 1,
            holder: 45,
            seq: 1,
        });
        assert!(drain_collective(&mut m).is_empty());
        m.take(CollectiveLeaseInput::ReleaseStep {
            owner: 2,
            holder: 46,
            seq: 1,
        });
        assert_eq!(
            drain_collective(&mut m),
            vec![CollectiveLeaseOutput::StepGranted {
                owner: 1,
                holder: 45,
                seq: 1,
            }]
        );

        // 45 unregisters -> 46 is idle and uncontended -> automatically promoted to Exclusive!
        m.take(CollectiveLeaseInput::Unregister {
            owner: 1,
            holder: 45,
        });
        assert_eq!(
            drain_collective(&mut m),
            vec![CollectiveLeaseOutput::GrantExclusive {
                owner: 2,
                holder: 46,
            }]
        );
        assert_eq!(m.holder_mode(46), Some(HolderMode::Exclusive));
    }

    #[test]
    fn collective_lease_dp2_tp4_vs_tp8_parallel_disjoint_and_fair_fifo_non_starvation() {
        let mut m = CollectiveLease::new();
        m.take(CollectiveLeaseInput::Register {
            owner: 1,
            holder: 1,
            gpus: vec![0, 1, 2, 3],
        });
        m.take(CollectiveLeaseInput::Register {
            owner: 1,
            holder: 2,
            gpus: vec![4, 5, 6, 7],
        });
        m.take(CollectiveLeaseInput::Register {
            owner: 2,
            holder: 3,
            gpus: vec![0, 1, 2, 3, 4, 5, 6, 7],
        });
        let _ = drain_collective(&mut m);
        m.take(CollectiveLeaseInput::Yielded {
            owner: 1,
            holder: 1,
        });
        m.take(CollectiveLeaseInput::Yielded {
            owner: 1,
            holder: 2,
        });
        let _ = drain_collective(&mut m);

        // Disjoint DP0 and DP1 run in parallel.
        m.take(CollectiveLeaseInput::AcquireStep {
            owner: 1,
            holder: 1,
            seq: 1,
        });
        m.take(CollectiveLeaseInput::AcquireStep {
            owner: 1,
            holder: 2,
            seq: 1,
        });
        assert_eq!(drain_collective(&mut m).len(), 2);
        assert_eq!(m.active_steps().len(), 2);

        // TP8 waits behind DP0 + DP1.
        m.take(CollectiveLeaseInput::AcquireStep {
            owner: 2,
            holder: 3,
            seq: 1,
        });
        assert!(drain_collective(&mut m).is_empty());

        // DP0 releases and immediately re-requests while DP1 is still active -> MUST NOT starve TP8!
        m.take(CollectiveLeaseInput::ReleaseStep {
            owner: 1,
            holder: 1,
            seq: 1,
        });
        assert!(drain_collective(&mut m).is_empty());
        m.take(CollectiveLeaseInput::AcquireStep {
            owner: 1,
            holder: 1,
            seq: 2,
        });
        assert!(
            drain_collective(&mut m).is_empty(),
            "DP0 must wait behind head-of-line TP8 reservation"
        );

        // DP1 releases -> TP8 is granted immediately!
        m.take(CollectiveLeaseInput::ReleaseStep {
            owner: 1,
            holder: 2,
            seq: 1,
        });
        assert_eq!(
            drain_collective(&mut m),
            vec![CollectiveLeaseOutput::StepGranted {
                owner: 2,
                holder: 3,
                seq: 1,
            }]
        );
    }

    #[test]
    fn collective_lease_three_way_partial_overlap_and_disconnect_cleanup() {
        let mut m = CollectiveLease::new();
        m.take(CollectiveLeaseInput::Register {
            owner: 1,
            holder: 1,
            gpus: vec![0, 1],
        });
        m.take(CollectiveLeaseInput::Register {
            owner: 2,
            holder: 2,
            gpus: vec![1, 2],
        });
        m.take(CollectiveLeaseInput::Register {
            owner: 3,
            holder: 3,
            gpus: vec![2, 0],
        });
        let _ = drain_collective(&mut m);
        m.take(CollectiveLeaseInput::Yielded {
            owner: 1,
            holder: 1,
        });
        let _ = drain_collective(&mut m);

        // All three request steps -> strictly 1 active at a time.
        m.take(CollectiveLeaseInput::AcquireStep {
            owner: 1,
            holder: 1,
            seq: 1,
        });
        m.take(CollectiveLeaseInput::AcquireStep {
            owner: 2,
            holder: 2,
            seq: 1,
        });
        m.take(CollectiveLeaseInput::AcquireStep {
            owner: 3,
            holder: 3,
            seq: 1,
        });
        assert_eq!(
            drain_collective(&mut m),
            vec![CollectiveLeaseOutput::StepGranted {
                owner: 1,
                holder: 1,
                seq: 1,
            }]
        );
        assert_eq!(m.active_steps().len(), 1);
        assert_eq!(m.waiting_steps().len(), 2);

        // Owner 1 crashes (Disconnect) -> Owner 2 immediately receives StepGranted!
        m.take(CollectiveLeaseInput::Disconnect { owner: 1 });
        assert_eq!(
            drain_collective(&mut m),
            vec![CollectiveLeaseOutput::StepGranted {
                owner: 2,
                holder: 2,
                seq: 1,
            }]
        );
        assert_eq!(m.holder_mode(1), None);

        // Owner 2 crashes -> Owner 3 immediately receives StepGranted, and upon release promotes Exclusive!
        m.take(CollectiveLeaseInput::Disconnect { owner: 2 });
        assert_eq!(
            drain_collective(&mut m),
            vec![CollectiveLeaseOutput::StepGranted {
                owner: 3,
                holder: 3,
                seq: 1,
            }]
        );
        m.take(CollectiveLeaseInput::ReleaseStep {
            owner: 3,
            holder: 3,
            seq: 1,
        });
        assert_eq!(
            drain_collective(&mut m),
            vec![CollectiveLeaseOutput::GrantExclusive {
                owner: 3,
                holder: 3,
            }]
        );
    }
}
