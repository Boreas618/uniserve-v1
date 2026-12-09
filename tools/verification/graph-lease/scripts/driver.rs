//! Bidirectional TLC -> Rust replay driver for `core/src/graph_lease/{lifecycle,capture,gate}.rs`.
//!
//! Replays simulated TLC behaviours of `MC_GraphLease`, `MC_Lifecycle`, `MC_Capture`, and `MC_Gate`
//! against the real Verus-verified Rust machines and checks full post-state agreement at every step.

use std::collections::{BTreeMap, BTreeSet};

use hlse_core::graph_lease::{
    BucketId, CaptureCoordinator, GateInput, GateOutput, GenId, GraphId, GraphLifecycle,
    GraphState, Phase, RangeId, RunnerId, StreamItemKind, TwoTierGate,
};
use hlse_core::replay::{JsonValue, ReplayDriver, StepAction, TraceReplay, TraceStep, numbered_ids};

struct Ids {
    ranges: BTreeMap<String, RangeId>,
    graphs: BTreeMap<String, usize>,
    buckets: BTreeMap<String, BucketId>,
    runners: BTreeMap<String, RunnerId>,
    worker_buckets: BTreeMap<String, BucketId>,
    threads: BTreeMap<String, usize>,
    capture_gens: Vec<GenId>,
}

struct State {
    config: String,
    lc: GraphLifecycle,
    /// Maps TLA+ symbolic graph names (`g1`, `g2`) to Rust `GraphId`s for `MC_GraphLease`.
    graph_ids: BTreeMap<String, GraphId>,
    cc: CaptureCoordinator,
    gate: TwoTierGate,
}

fn as_str_set(v: &JsonValue) -> BTreeSet<String> {
    v.as_tla_set().iter().map(|x| x.as_str().to_owned()).collect()
}

fn as_u64_set(v: &JsonValue) -> BTreeSet<u64> {
    v.as_tla_set().iter().map(JsonValue::as_u64).collect()
}

fn assert_lease_matches(st: &State, tla: &JsonValue, ids: &Ids, ctx: &str) {
    let lc = &st.lc;
    for (r_str, &r_id) in &ids.ranges {
        let rec = lc.ranges.get(&r_id).unwrap_or_else(|| panic!("{ctx}: missing range {r_str}"));
        assert_eq!(rec.mapped, tla.get("mapped").tla_fn_get(r_str).as_bool(), "{ctx}: mapped[{r_str}]");
        assert_eq!(rec.epoch, tla.get("epoch").tla_fn_get(r_str).as_u64(), "{ctx}: epoch[{r_str}]");
        assert_eq!(rec.owned, tla.get("owned").tla_fn_get(r_str).as_bool(), "{ctx}: owned[{r_str}]");
    }
    for g_str in ids.graphs.keys() {
        let exp_state = tla.get("gstate").tla_fn_get(g_str).as_str();
        match st.graph_ids.get(g_str) {
            None => assert_eq!(exp_state, "none", "{ctx}: gstate[{g_str}]"),
            Some(&gid) => {
                if exp_state == "gone" {
                    assert!(
                        !lc.graphs.contains_key(&gid),
                        "{ctx}: reclaimed gone graph {g_str} still present in lc.graphs"
                    );
                } else {
                    let rec = lc.graphs.get(&gid).unwrap_or_else(|| panic!("{ctx}: missing graph {g_str}"));
                    let got_state = match rec.state {
                        GraphState::Live => "live",
                        GraphState::Dropped => "dropped",
                    };
                    assert_eq!(got_state, exp_state, "{ctx}: gstate[{g_str}]");
                    assert_eq!(rec.launched, tla.get("launched").tla_fn_get(g_str).as_bool(), "{ctx}: launched[{g_str}]");
                    assert_eq!(rec.observed, tla.get("observed").tla_fn_get(g_str).as_bool(), "{ctx}: observed[{g_str}]");
                }

                let exp_leases: BTreeSet<RangeId> = tla
                    .get("leases")
                    .tla_fn_get(g_str)
                    .as_tla_set()
                    .iter()
                    .map(|x| ids.ranges[x.as_str()])
                    .collect();
                let got_leases: BTreeSet<RangeId> = lc
                    .graph_leases
                    .iter()
                    .filter(|&(&(g, _), _)| g == gid)
                    .map(|(&(_, r), _)| r)
                    .collect();
                assert_eq!(got_leases, exp_leases, "{ctx}: leases[{g_str}]");

                let exp_names: BTreeSet<(RangeId, u64)> = tla
                    .get("names")
                    .tla_fn_get(g_str)
                    .as_tla_set()
                    .iter()
                    .map(|pair| {
                        let arr = pair.as_arr();
                        (ids.ranges[arr[0].as_str()], arr[1].as_u64())
                    })
                    .collect();
                let got_names: BTreeSet<(RangeId, u64)> = lc
                    .graph_names
                    .iter()
                    .filter(|&(&(g, _), _)| g == gid)
                    .map(|(&(_, r), &ep)| (r, ep))
                    .collect();
                assert_eq!(got_names, exp_names, "{ctx}: names[{g_str}]");
            }
        }
    }
    let exp_q = tla.get("queue").as_arr();
    assert_eq!(lc.stream_queue.len(), exp_q.len(), "{ctx}: queue len");
    for (idx, (got, exp)) in lc.stream_queue.iter().zip(exp_q).enumerate() {
        let exp_kind = exp.get("kind").as_str();
        let got_kind = match got.kind {
            StreamItemKind::Replay => "replay",
            StreamItemKind::Point => "point",
        };
        assert_eq!(got_kind, exp_kind, "{ctx}: queue[{idx}].kind");
        let exp_gid = st.graph_ids[exp.get("g").as_str()];
        assert_eq!(got.graph, exp_gid, "{ctx}: queue[{idx}].g");
    }
}

fn assert_lifecycle_matches(st: &State, tla: &JsonValue, ids: &Ids, ctx: &str) {
    let lc = &st.lc;
    assert_eq!(lc.serving, tla.get("serving").as_u64(), "{ctx}: serving");
    let got_phase = match lc.phase {
        Phase::Steady => "steady",
        Phase::Preparing => "preparing",
        Phase::Trial => "trial",
    };
    assert_eq!(got_phase, tla.get("phase").as_str(), "{ctx}: phase");
    assert_eq!(lc.next_gen.unwrap_or(0), tla.get("nextGen").as_u64(), "{ctx}: nextGen");
    assert_eq!(lc.kept_gen.unwrap_or(0), tla.get("keptGen").as_u64(), "{ctx}: keptGen");

    let check_bset = |name: &str, got_map: &hlse_core::collections::DenseMap<BucketId, bool>| {
        let exp: BTreeSet<BucketId> = as_str_set(tla.get(name)).iter().map(|b| ids.buckets[b]).collect();
        let got: BTreeSet<BucketId> = got_map.keys().iter().copied().collect();
        assert_eq!(got, exp, "{ctx}: {name}");
    };
    check_bset("examined", &lc.examined);
    check_bset("pending", &lc.pending);
    check_bset("switched", &lc.switched);
    check_bset("held", &lc.held);
    check_bset("unexamined", &lc.unexamined);

    let exp_active: BTreeSet<(BucketId, GenId)> = tla
        .get("active")
        .as_tla_set()
        .iter()
        .map(|pair| {
            let arr = pair.as_arr();
            (ids.buckets[arr[0].as_str()], arr[1].as_u64())
        })
        .collect();
    let got_active: BTreeSet<(BucketId, GenId)> = lc.active.keys().iter().copied().collect();
    assert_eq!(got_active, exp_active, "{ctx}: active");
}

fn assert_capture_matches(st: &State, tla: &JsonValue, ids: &Ids, ctx: &str) {
    let cc = &st.cc;
    assert_eq!(cc.active_work.unwrap_or(0), tla.get("activeWork").as_u64(), "{ctx}: activeWork");
    let got_q: BTreeSet<GenId> = cc.queued_work.iter().copied().collect();
    assert_eq!(got_q, as_u64_set(tla.get("queuedWork")), "{ctx}: queuedWork");
    for (r_str, &r_id) in &ids.runners {
        let exp = tla.get("defaultInst").tla_fn_get(r_str).as_u64();
        let got = *cc.default_instances.get(&r_id).unwrap_or_else(|| panic!("{ctx}: missing defaultInst[{r_str}]"));
        assert_eq!(got, exp, "{ctx}: defaultInst[{r_str}]");
    }
    let exp_stash: BTreeSet<(GenId, (RunnerId, BucketId))> = tla
        .get("stash")
        .as_tla_set()
        .iter()
        .map(|pair| {
            let arr = pair.as_arr();
            let key = arr[1].as_arr();
            (arr[0].as_u64(), (ids.runners[key[0].as_str()], ids.worker_buckets[key[1].as_str()]))
        })
        .collect();
    let got_stash: BTreeSet<(GenId, (RunnerId, BucketId))> = cc.stash.keys().iter().copied().collect();
    assert_eq!(got_stash, exp_stash, "{ctx}: stash");

    let exp_bg_c = as_u64_set(tla.get("bgCancelled"));
    let exp_ret = as_u64_set(tla.get("retired"));
    let exp_dr = as_u64_set(tla.get("drained"));
    for &g in &ids.capture_gens {
        assert_eq!(cc.is_bg_cancelled(g), exp_bg_c.contains(&g), "{ctx}: bgCancelled[{g}]");
        assert_eq!(cc.is_retired(g), exp_ret.contains(&g), "{ctx}: retired[{g}]");
        assert_eq!(cc.is_drained(g), exp_dr.contains(&g), "{ctx}: drained[{g}]");
    }
    let got_pd: BTreeSet<GenId> = cc.pending_drains.iter().copied().collect();
    assert_eq!(got_pd, as_u64_set(tla.get("pendingDrains")), "{ctx}: pendingDrains");
    let exp_ren: BTreeSet<(RunnerId, GenId)> = tla
        .get("renewPending")
        .as_tla_set()
        .iter()
        .map(|pair| {
            let arr = pair.as_arr();
            (ids.runners[arr[0].as_str()], arr[1].as_u64())
        })
        .collect();
    let got_ren: BTreeSet<(RunnerId, GenId)> = cc.renew_pending.iter().copied().collect();
    assert_eq!(got_ren, exp_ren, "{ctx}: renewPending");
}

fn assert_gate_matches(st: &State, tla: &JsonValue, ids: &Ids, ctx: &str) {
    let g = &st.gate;
    assert_eq!(g.capture_plan.active_a, tla.get("cpActiveA").as_usize(), "{ctx}: cpActiveA");
    assert_eq!(g.capture_plan.active_b, tla.get("cpActiveB").as_usize(), "{ctx}: cpActiveB");
    assert_eq!(g.capture_plan.prefer_a, tla.get("cpPreferA").as_bool(), "{ctx}: cpPreferA");
    assert_eq!(g.driver.active_a, tla.get("drActiveA").as_usize(), "{ctx}: drActiveA");
    assert_eq!(g.driver.active_b, tla.get("drActiveB").as_usize(), "{ctx}: drActiveB");
    assert_eq!(g.driver.prefer_a, tla.get("drPreferA").as_bool(), "{ctx}: drPreferA");
    for (t_str, &t_id) in &ids.threads {
        let ts = g.thread_state(t_id);
        assert_eq!(ts.capture_depth, tla.get("tCapDepth").tla_fn_get(t_str).as_usize(), "{ctx}: tCapDepth[{t_str}]");
        assert_eq!(ts.plan_depth, tla.get("tPlanDepth").tla_fn_get(t_str).as_usize(), "{ctx}: tPlanDepth[{t_str}]");
        assert_eq!(ts.driver_op_depth, tla.get("tDrvDepth").tla_fn_get(t_str).as_usize(), "{ctx}: tDrvDepth[{t_str}]");
        assert_eq!(
            ts.collective_submit_depth > 0,
            tla.get("tSubmitActive").tla_fn_get(t_str).as_bool(),
            "{ctx}: tSubmitActive[{t_str}]"
        );
    }
}

fn assert_matches(st: &State, tla: &JsonValue, ids: &Ids, ctx: &str) {
    match st.config.as_str() {
        "MC_GraphLease" => assert_lease_matches(st, tla, ids, ctx),
        "MC_Lifecycle" => assert_lifecycle_matches(st, tla, ids, ctx),
        "MC_Capture" => assert_capture_matches(st, tla, ids, ctx),
        "MC_Gate" => assert_gate_matches(st, tla, ids, ctx),
        other => panic!("unknown config {other}"),
    }
}

struct GraphLeaseReplay {
    config: String,
    ids: Ids,
}

impl TraceReplay for GraphLeaseReplay {
    type State = State;

    fn begin_trace(
        &mut self,
        _root: &JsonValue,
        _trace: &JsonValue,
        steps: &[JsonValue],
        _trace_index: usize,
        init_ctx: &str,
    ) -> Self::State {
        let mut lc = GraphLifecycle::new(1);
        for &r_id in self.ids.ranges.values() {
            lc.map_range(r_id).expect("map initial range");
        }
        let mut cc = CaptureCoordinator::new();
        if let Some(&min_g) = self.ids.capture_gens.first() {
            for &r_id in self.ids.runners.values() {
                assert!(cc.register_instance(r_id, min_g));
            }
        }
        let st = State {
            config: self.config.clone(),
            lc,
            graph_ids: BTreeMap::new(),
            cc,
            gate: TwoTierGate::new(),
        };
        assert_matches(&st, steps[0].get("state"), &self.ids, init_ctx);
        st
    }

    fn step(&mut self, st: &mut Self::State, step: &TraceStep<'_>) -> StepAction {
        let post = step.post_state();
        let act = step.action;
        let args = step.args();
        let ctx = step.context();
        let ids = &self.ids;

        match act {
            // Part 1: Lease & Retarget
            "Capture" => {
                let g_str = args[0].as_str().to_owned();
                let b_id = ids.graphs[&g_str] as u64;
                let ranges: Vec<RangeId> = args[1]
                    .as_tla_set()
                    .iter()
                    .map(|x| ids.ranges[x.as_str()])
                    .collect();
                let out = st
                    .lc
                    .install_background(b_id, 1, true, &ranges)
                    .unwrap_or_else(|e| panic!("{ctx}: Capture failed: {e:?}"));
                let hlse_core::graph_lease::InstallOutcome::Installed(Some(gid)) = out else {
                    panic!("{ctx}: expected Installed(Some(gid)), got {out:?}");
                };
                st.graph_ids.insert(g_str, gid);
            }
            "Retarget" => {
                let src_gid = st.graph_ids[args[0].as_str()];
                let dst_str = args[1].as_str().to_owned();
                let dst_gid = st
                    .lc
                    .retarget_graph(src_gid)
                    .unwrap_or_else(|e| panic!("{ctx}: Retarget failed: {e:?}"));
                st.graph_ids.insert(dst_str, dst_gid);
            }
            "Launch" => {
                let gid = st.graph_ids[args[0].as_str()];
                st.lc.launch_graph(gid).unwrap_or_else(|e| panic!("{ctx}: Launch failed: {e:?}"));
            }
            "Drop" => {
                let gid = st.graph_ids[args[0].as_str()];
                st.lc.drop_graph(gid).unwrap_or_else(|e| panic!("{ctx}: Drop failed: {e:?}"));
            }
            "Pass" => {
                st.lc.pass_stream().unwrap_or_else(|e| panic!("{ctx}: Pass failed: {e:?}"));
            }
            "Return" => {
                let gid = st.graph_ids[args[0].as_str()];
                st.lc.return_leases(gid).unwrap_or_else(|e| panic!("{ctx}: Return failed: {e:?}"));
            }
            "GiveBack" => {
                let r_id = ids.ranges[args[0].as_str()];
                st.lc.give_back_range(r_id).unwrap_or_else(|e| panic!("{ctx}: GiveBack failed: {e:?}"));
            }
            "Release" => {
                let r_id = ids.ranges[args[0].as_str()];
                st.lc.release_range(r_id).unwrap_or_else(|e| panic!("{ctx}: Release failed: {e:?}"));
            }
            "Remap" => {
                let r_id = ids.ranges[args[0].as_str()];
                st.lc.remap_range(r_id).unwrap_or_else(|e| panic!("{ctx}: Remap failed: {e:?}"));
            }

            // Part 2: Dual-Generation Lifecycle
            "LcInstallSteady" => {
                let b_id = ids.buckets[args[0].as_str()];
                let g = st.lc.serving;
                st.lc
                    .install_background(b_id, g, true, &[])
                    .unwrap_or_else(|e| panic!("{ctx}: LcInstallSteady failed: {e:?}"));
            }
            "LcPrepare" => {
                let n = args[0].as_u64();
                let buckets: Vec<BucketId> = args[1]
                    .as_tla_set()
                    .iter()
                    .map(|x| ids.buckets[x.as_str()])
                    .collect();
                st.lc.prepare(n, &buckets).unwrap_or_else(|e| panic!("{ctx}: LcPrepare failed: {e:?}"));
            }
            "LcInstallBg" => {
                let b_id = ids.buckets[args[0].as_str()];
                let g = args[1].as_u64();
                st.lc
                    .install_background(b_id, g, true, &[])
                    .unwrap_or_else(|e| panic!("{ctx}: LcInstallBg failed: {e:?}"));
            }
            "LcInstallOnDemand" => {
                let b_id = ids.buckets[args[0].as_str()];
                let g = args[1].as_u64();
                st.lc
                    .install_on_demand(b_id, g, &[])
                    .unwrap_or_else(|e| panic!("{ctx}: LcInstallOnDemand failed: {e:?}"));
            }
            "LcSwitchBucket" => {
                let b_id = ids.buckets[args[0].as_str()];
                let g = match st.lc.phase {
                    Phase::Preparing => st.lc.next_gen.unwrap(),
                    Phase::Trial => st.lc.serving,
                    Phase::Steady => panic!("{ctx}: LcSwitchBucket in steady"),
                };
                st.lc
                    .switch_buckets(g, &[b_id])
                    .unwrap_or_else(|e| panic!("{ctx}: LcSwitchBucket failed: {e:?}"));
            }
            "LcSwitch" => {
                let n = st.lc.next_gen.unwrap();
                st.lc.switch(n).unwrap_or_else(|e| panic!("{ctx}: LcSwitch failed: {e:?}"));
            }
            "LcCommit" => {
                let g = st.lc.serving;
                st.lc.commit(g).unwrap_or_else(|e| panic!("{ctx}: LcCommit failed: {e:?}"));
            }
            "LcRollback" => {
                let target = match st.lc.phase {
                    Phase::Preparing => st.lc.next_gen.unwrap(),
                    Phase::Trial => st.lc.serving,
                    Phase::Steady => panic!("{ctx}: LcRollback in steady"),
                };
                st.lc.rollback(target).unwrap_or_else(|e| panic!("{ctx}: LcRollback failed: {e:?}"));
            }

            // Part 3: Capture Coordinator
            "CapSubmitWork" => {
                let g = args[0].as_u64();
                assert!(st.cc.submit_work(g), "{ctx}: CapSubmitWork({g}) refused");
            }
            "CapCancelBgOlder" => {
                let next = args[0].as_u64();
                st.cc.cancel_background_older_than(next);
            }
            "CapCancelAndDrain" => {
                let g = args[0].as_u64();
                st.cc.cancel_and_drain(g);
            }
            "CapEnqueueRenew" => {
                let r = ids.runners[args[0].as_str()];
                let g = args[1].as_u64();
                assert!(st.cc.enqueue_renew(r, g), "{ctx}: CapEnqueueRenew refused");
            }
            "CapRunRenew" => {
                let r = ids.runners[args[0].as_str()];
                let g = args[1].as_u64();
                assert!(st.cc.run_renew_for(r, g), "{ctx}: CapRunRenew refused");
            }
            "CapCompleteDrain" => {
                let g = args[0].as_u64();
                assert!(st.cc.complete_drain_for(g), "{ctx}: CapCompleteDrain({g}) refused");
            }
            "CapStartBgWork" => {
                let g = args[0].as_u64();
                assert!(st.cc.start_bg_work_for(g), "{ctx}: CapStartBgWork({g}) refused");
            }
            "CapFinishBgBucket" => {
                let key_arr = args[0].as_arr();
                let key = (ids.runners[key_arr[0].as_str()], ids.worker_buckets[key_arr[1].as_str()]);
                let g = st.cc.active_work.expect("active_work present");
                let _ = st.cc.finish_bg_capture(g, key, true);
            }
            "CapFinishActiveWork" => {
                st.cc.finish_active_work();
            }
            "CapTakeForInstall" => {
                let g = args[0].as_u64();
                let key_arr = args[1].as_arr();
                let key = (ids.runners[key_arr[0].as_str()], ids.worker_buckets[key_arr[1].as_str()]);
                let _ = st.cc.take_for_install(g, key);
            }

            // Part 4: Two-Tier Gate
            "GateEnterCapture" => {
                let t = ids.threads[args[0].as_str()];
                assert!(matches!(
                    st.gate.step(GateInput::EnterCapture { thread: t, waited: false }),
                    GateOutput::Entered { .. }
                ), "{ctx}: GateEnterCapture failed");
            }
            "GateExitCapture" => {
                let t = ids.threads[args[0].as_str()];
                assert!(matches!(
                    st.gate.step(GateInput::ExitCapture { thread: t }),
                    GateOutput::Exited { .. }
                ), "{ctx}: GateExitCapture failed");
            }
            "GateEnterPlan" => {
                let t = ids.threads[args[0].as_str()];
                assert!(matches!(
                    st.gate.step(GateInput::EnterPlan { thread: t, waited: false }),
                    GateOutput::Entered { .. }
                ), "{ctx}: GateEnterPlan failed");
            }
            "GateExitPlan" => {
                let t = ids.threads[args[0].as_str()];
                assert!(matches!(
                    st.gate.step(GateInput::ExitPlan { thread: t }),
                    GateOutput::Exited { .. }
                ), "{ctx}: GateExitPlan failed");
            }
            "GateEnterSubmit" => {
                let t = ids.threads[args[0].as_str()];
                assert!(matches!(
                    st.gate.step(GateInput::EnterCollectiveSubmit { thread: t, waited: false }),
                    GateOutput::Entered { .. }
                ), "{ctx}: GateEnterSubmit failed");
            }
            "GateExitSubmit" => {
                let t = ids.threads[args[0].as_str()];
                assert!(matches!(
                    st.gate.step(GateInput::ExitCollectiveSubmit { thread: t }),
                    GateOutput::Exited { .. }
                ), "{ctx}: GateExitSubmit failed");
            }
            "GateEnterDriverOp" => {
                let t = ids.threads[args[0].as_str()];
                assert!(matches!(
                    st.gate.step(GateInput::EnterDriverOp { thread: t, waited: false }),
                    GateOutput::Entered { .. }
                ), "{ctx}: GateEnterDriverOp failed");
            }
            "GateExitDriverOp" => {
                let t = ids.threads[args[0].as_str()];
                assert!(matches!(
                    st.gate.step(GateInput::ExitDriverOp { thread: t }),
                    GateOutput::Exited { .. }
                ), "{ctx}: GateExitDriverOp failed");
            }

            other => panic!("{ctx}: unhandled GraphLease action {other:?}"),
        }

        assert_matches(st, post, ids, &ctx);
        StepAction::Continue
    }
}

fn main() {
    let path = std::env::args().nth(1).expect("JSON path");
    let raw = std::fs::read_to_string(&path).expect("read JSON");
    let root = JsonValue::parse(&raw).expect("parse JSON");
    let config = root.get("config").as_str().to_owned();
    let constants = root.get("constants");

    let mut capture_gens: Vec<GenId> = constants
        .get("MCCaptureGens")
        .as_tla_set()
        .iter()
        .map(JsonValue::as_u64)
        .collect();
    capture_gens.sort();

    let ids = Ids {
        ranges: numbered_ids(constants.get("MCRanges").tla_str_set(), 0),
        graphs: numbered_ids::<u64>(constants.get("MCGraphs").tla_str_set(), 1)
            .into_iter()
            .map(|(k, v)| (k, v as usize))
            .collect(),
        buckets: numbered_ids(constants.get("MCBuckets").tla_str_set(), 1),
        runners: numbered_ids::<u64>(constants.get("MCRunners").tla_str_set(), 0)
            .into_iter()
            .map(|(k, v)| (k, v as usize))
            .collect(),
        worker_buckets: numbered_ids(constants.get("MCWorkerBuckets").tla_str_set(), 1),
        threads: numbered_ids::<u64>(constants.get("MCThreads").tla_str_set(), 1)
            .into_iter()
            .map(|(k, v)| (k, v as usize))
            .collect(),
        capture_gens,
    };

    let report = ReplayDriver::new(GraphLeaseReplay { config, ids }).run(&root);
    println!("{}", report.summary_line("graph-lease"));
}
