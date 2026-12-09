//! Dual-side Rust safety harness for `core/src/graph_lease/{lifecycle,capture,gate}.rs`.
//!
//! Exercises the shipped `GraphLifecycle`, `CaptureCoordinator`, and `TwoTierGate` machines across
//! every safety property of `GraphLease.tla`. Under unmutated shipped code this harness exits 0;
//! under any single-guard mutation in `rust_hazards.py` it fails with `VIOLATED:<PropertyName>`.

use hlse_core::graph_lease::{
    CaptureAction, CaptureCoordinator, GateError, GateInput, GateOutput, GraphLifecycle,
    GraphState, LifecycleError, Phase, StashOutcome, StreamItemKind, TwoTierGate,
};
use hlse_core::replay::violate;

/// Checks `NoUnmappedUse` and `RetargetLeaseInherited` on a [`GraphLifecycle`] state.
fn check_lease_safety(lc: &GraphLifecycle, ctx: &str) {
    for (&gid, rec) in lc.graphs.iter() {
        if rec.state == GraphState::Live {
            for (&(g, r), &ep) in lc.graph_names.iter() {
                if g != gid {
                    continue;
                }
                if !lc.graph_leases.contains_key(&(gid, r)) {
                    violate("RetargetLeaseInherited", format!("{ctx}: live graph {gid} missing lease for range {r}"));
                }
                let range = lc.ranges.get(&r).expect("named range exists");
                if !range.mapped || range.epoch != ep {
                    violate("NoUnmappedUse", format!("{ctx}: live graph {gid} addresses unmapped/remapped range {r}"));
                }
            }
        }
    }
    for item in lc.stream_queue.iter() {
        if item.kind == StreamItemKind::Replay {
            let gid = item.graph;
            if !lc.graphs.contains_key(&gid) {
                violate(
                    "NoUnmappedUse",
                    format!("{ctx}: queued replay of reclaimed graph {gid} after early lease return"),
                );
            }
            for (&(g, r), &ep) in lc.graph_names.iter() {
                if g != gid {
                    continue;
                }
                let range = lc.ranges.get(&r).expect("named range exists");
                if !range.mapped || range.epoch != ep {
                    violate("NoUnmappedUse", format!("{ctx}: queued replay of graph {gid} addresses unmapped/remapped range {r}"));
                }
            }
        }
    }
}

/// 1. Lease capture, launch, drop, early-drop guard, ignore-leases guard, and remap safety.
fn test_lease_and_retarget() {
    // (a) MissingLease / IgnoreLeases: capture over range 0, give back, attempt release while live.
    let mut lc = GraphLifecycle::new(1);
    lc.map_range(0).unwrap();
    lc.map_range(1).unwrap();
    lc.install_background(10, 1, true, &[0, 1]).unwrap();
    lc.give_back_range(0).unwrap();
    let _ = lc.release_range(0);
    // If MissingLease or IgnoreLeases mutated a guard, range 0 unmapped while live graph uses it!
    for (&gid, rec) in lc.graphs.iter() {
        if rec.state == GraphState::Live {
            for (&(g, r), &ep) in lc.graph_names.iter() {
                if g == gid {
                    let range = lc.ranges.get(&r).unwrap();
                    if !range.mapped || range.epoch != ep {
                        violate("NoUnmappedUse", format!("range {r} unmapped while live graph {gid} uses it"));
                    }
                }
            }
        }
    }
    check_lease_safety(&lc, "capture-live");

    // (b) EarlyDrop: launch graph, drop it (point queued behind replay), attempt return before pass.
    let gid = *lc.active.get(&(10, 1)).unwrap();
    lc.launch_graph(gid).unwrap();
    lc.drop_graph(gid).unwrap();
    let _ = lc.return_leases(gid);
    let _ = lc.release_range(0);
    check_lease_safety(&lc, "early-drop-before-pass");
    // Now pass replay & point cleanly; leases return and range releases.
    lc.pass_stream().unwrap();
    lc.pass_stream().unwrap();
    lc.return_leases(gid).unwrap();
    assert!(!lc.graphs.contains_key(&gid));
    assert!(!lc.graph_names.iter().any(|(&(g, _), _)| g == gid));
    lc.release_range(0).unwrap();
    lc.remap_range(0).unwrap();
    check_lease_safety(&lc, "after-pass-remap");

    // (c) RetargetDropsLease: retarget graph 10 from gen 1 -> gen 2, commit gen 2 (dropping gen 1),
    // return gen 1 leases, retire range 0 and attempt release while retargeted gen 2 is still live!
    let mut rt = GraphLifecycle::new(1);
    rt.map_range(0).unwrap();
    rt.install_background(10, 1, true, &[0]).unwrap();
    let src_gid = *rt.active.get(&(10, 1)).unwrap();
    rt.prepare(2, &[10]).unwrap();
    let dst_gid = rt.retarget(10, 2).unwrap();
    // Check both RetargetLeaseInherited and NoUnmappedUse after source drops!
    if !rt.graph_leases.contains_key(&(dst_gid, 0)) {
        violate("RetargetLeaseInherited", format!("retargeted graph {dst_gid} dropped lease of range 0"));
    }
    rt.switch_buckets(2, &[10]).unwrap();
    rt.switch(2).unwrap();
    rt.commit(2).unwrap();
    rt.return_leases(src_gid).unwrap();
    rt.give_back_range(0).unwrap();
    let _ = rt.release_range(0);
    check_lease_safety(&rt, "retarget-live-after-src-dropped");
}

/// 2. Dual-generation hot-first / lazy-cold `unexamined` isolation, commit eviction, and rollback.
fn test_dual_generation_unexamined() {
    let mut lc = GraphLifecycle::new(1);
    lc.map_range(0).unwrap();
    lc.install_background(10, 1, true, &[0]).unwrap();
    lc.prepare(2, &[10]).unwrap();
    // Cold bucket 20 captured on demand under serving gen 1 -> enters `unexamined`.
    lc.install_on_demand(20, 1, &[0]).unwrap();
    lc.install_background(10, 2, true, &[0]).unwrap();
    lc.switch_buckets(2, &[10]).unwrap();
    lc.switch(2).unwrap();

    // UnexaminedNeverServedAsTrial: during Trial, bucket 20 at stamp 2 MUST NOT return gen 1!
    assert_eq!(lc.phase, Phase::Trial);
    if let Some(g) = lc.chosen(20, Some(2)) {
        if g != 2 {
            violate(
                "UnexaminedNeverServedAsTrial",
                format!("trial served unexamined kept graph gen {g} for bucket 20 at stamp 2"),
            );
        }
    }

    // Rollback preserves unexamined bucket 20 under gen 1.
    let mut rb = GraphLifecycle::new(1);
    rb.map_range(0).unwrap();
    rb.install_background(10, 1, true, &[0]).unwrap();
    rb.prepare(2, &[10]).unwrap();
    rb.install_on_demand(20, 1, &[0]).unwrap();
    rb.install_background(10, 2, true, &[0]).unwrap();
    rb.switch_buckets(2, &[10]).unwrap();
    rb.switch(2).unwrap();
    rb.rollback(2).unwrap();
    if rb.chosen(20, Some(1)) != Some(1) {
        violate("UnexaminedPreservedOnRollback", "rollback lost unexamined cold bucket 20");
    }

    // Commit MUST evict unexamined bucket 20 of gen 1.
    lc.commit(2).unwrap();
    if lc.active.contains_key(&(20, 1)) {
        violate(
            "UnexaminedEvictedOnCommit",
            "commit leaked unexamined cold bucket (20, 1) into active graphs",
        );
    }
}

/// 3. Capture coordinator: cancel vs stale background install, drain vs active work lease,
/// and priority Renew preemption over background cold captures.
fn test_capture_coordinator() {
    // (a) StaleBackgroundInstall: cancel older gen 1, then background capture tries to stash gen 1.
    let mut cc = CaptureCoordinator::new();
    assert!(cc.register_instance(0, 1));
    assert!(cc.submit_work(1));
    assert_eq!(cc.dispatch_next(), CaptureAction::StartBgWork { generation: 1 });
    cc.cancel_background_older_than(2);
    let outcome = cc.finish_bg_capture(1, (0, 5), true);
    if outcome == StashOutcome::Stashed || cc.stash.contains_key(&(1, (0, 5))) {
        violate(
            "NoStaleInstallAfterCancel",
            "cancelled generation 1 stashed a background capture",
        );
    }
    cc.finish_active_work();

    // (b) ColdCaptureBlocksRenew: active cold background work for gen 2 + queued high-priority
    // Renew(0, 2) -> dispatch_next MUST service Renew before advancing another cold bucket!
    assert!(cc.submit_work(2));
    assert_eq!(cc.dispatch_next(), CaptureAction::StartBgWork { generation: 2 });
    assert!(cc.enqueue_renew(0, 2));
    let action = cc.dispatch_next();
    if !matches!(action, CaptureAction::RunRenew { runner: 0, generation: 2 }) {
        violate(
            "RenewPreemptsColdCapture",
            format!("cold capture blocked high-priority Renew: got {action:?}"),
        );
    }

    // (c) DrainBeforeWorkDropped: retire gen 2 while active_work == Some(2) -> dispatch_next
    // MUST NOT complete drain of gen 2 while active_work holds its lease!
    cc.cancel_and_drain(2);
    let action2 = cc.dispatch_next();
    if matches!(action2, CaptureAction::CompleteDrain { generation: 2 }) || cc.is_drained(2) {
        violate(
            "NoUnmapWhileCaptureHoldsLease",
            "DrainGeneration(2) completed while active_work still held gen 2 lease",
        );
    }
    // Finish active work and renew runner 0 off gen 2 -> now drain completes cleanly.
    cc.finish_active_work();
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

/// 4. Two-tier gate: bipartite mutual exclusion and acyclic lock ordering.
fn test_two_tier_gate() {
    // (a) GateMutualExclusionBroken: thread 1 holds Plan (Tier 1 B); thread 2 attempts Capture (Tier 1 A).
    let mut g = TwoTierGate::new();
    assert_eq!(
        g.step(GateInput::EnterPlan {
            thread: 1,
            waited: false,
        }),
        GateOutput::Entered { reentrant: false }
    );
    let out = g.step(GateInput::EnterCapture {
        thread: 2,
        waited: false,
    });
    if g.capture_plan.active_a > 0 && g.capture_plan.active_b > 0 {
        violate(
            "GateMutualExclusion",
            format!("Capture and Plan overlapped on Tier 1 gate (out={out:?})"),
        );
    }
    assert_eq!(out, GateOutput::Refused(GateError::Blocked));
    assert_eq!(
        g.step(GateInput::ExitPlan { thread: 1 }),
        GateOutput::Exited { notify: false }
    );

    // (b) LockOrderInversion: thread 3 holds Tier 2 DriverOp, then attempts Tier 1 Capture.
    assert_eq!(
        g.step(GateInput::EnterDriverOp {
            thread: 3,
            waited: false,
        }),
        GateOutput::Entered { reentrant: false }
    );
    let inv = g.step(GateInput::EnterCapture {
        thread: 3,
        waited: false,
    });
    if !matches!(inv, GateOutput::Refused(GateError::TierOrderInversion)) {
        violate(
            "LockOrderAcyclic",
            format!("Tier 1 Capture entered while holding Tier 2 DriverOp (out={inv:?})"),
        );
    }
    // Valid Tier 1 -> Tier 2 nesting succeeds.
    assert_eq!(
        g.step(GateInput::EnterPlan {
            thread: 4,
            waited: false,
        }),
        GateOutput::Entered { reentrant: false }
    );
    assert_eq!(
        g.step(GateInput::EnterDriverOp {
            thread: 4,
            waited: false,
        }),
        GateOutput::Entered { reentrant: false }
    );
    assert_eq!(
        g.step(GateInput::ExitDriverOp { thread: 4 }),
        GateOutput::Exited { notify: false }
    );
    assert_eq!(
        g.step(GateInput::ExitPlan { thread: 4 }),
        GateOutput::Exited { notify: false }
    );
    assert_eq!(
        g.step(GateInput::ExitDriverOp { thread: 3 }),
        GateOutput::Exited { notify: false }
    );

    // (c) Same-thread CollectiveSubmit <-> DriverOp reentrancy fails fast instead of deadlocking.
    assert_eq!(
        g.step(GateInput::EnterCollectiveSubmit {
            thread: 5,
            waited: false,
        }),
        GateOutput::Entered { reentrant: false }
    );
    let reenter = g.step(GateInput::EnterDriverOp {
        thread: 5,
        waited: false,
    });
    if !matches!(reenter, GateOutput::Refused(GateError::DriverOpWhileSubmit)) {
        violate(
            "LockOrderAcyclic",
            format!("DriverOp entered/blocked while holding CollectiveSubmit on same thread (out={reenter:?})"),
        );
    }
    assert_eq!(
        g.step(GateInput::ExitCollectiveSubmit { thread: 5 }),
        GateOutput::Exited { notify: false }
    );
}

fn main() {
    test_lease_and_retarget();
    test_dual_generation_unexamined();
    test_capture_coordinator();
    test_two_tier_gate();
    println!("ok    graph-lease Rust harness: all safety checks passed");
}
