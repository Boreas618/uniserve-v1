//! Bidirectional TLC -> Rust replay driver for `core/src/graph_lease/{lifecycle,capture,gate}.rs`.
//!
//! Replays simulated TLC behaviours of `MC_GraphLease`, `MC_Lifecycle`, `MC_Capture`, and `MC_Gate`
//! against the real Verus-verified Rust production types (`GraphLifecycle`, `CaptureCoordinator`,
//! `BipartiteGate`, `ThreadLockState`) and checks full post-state agreement at every step.

use std::collections::{BTreeMap, BTreeSet};

use hlse_core::graph_lease::{
    BipartiteGate, BucketId, BucketRole, CaptureCoordinator, ColdFinishKind, ColdState, GenId,
    GraphId, GraphLifecycle, GraphState, GroupMode, LockRank, Phase, RangeId, RunnerId,
    StreamItemKind, ThreadLockState,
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

/// Replay harness over the exact production `BipartiteGate` + `ThreadLockState` primitives
/// mirroring `backends/platform/src/driver_gate.rs` (two independent gates, per-thread lock
/// states, explicit wait tracking, exclusive DeviceWindow / GraphDriver holders, and GroupHold).
struct GateHarness {
    tier1: BipartiteGate,
    tier2: BipartiteGate,
    dev_win_holder: Option<usize>,
    graph_drv_holder: Option<usize>,
    grp_graph_held: bool,
    grp_graph_members: BTreeSet<usize>,
    grp_eager_held: bool,
    grp_eager_members: BTreeSet<usize>,
    eager_acq: BTreeSet<usize>,
    threads: BTreeMap<usize, ThreadLockState>,
    waiting: BTreeMap<usize, &'static str>,
}

impl GateHarness {
    fn new(thread_ids: impl IntoIterator<Item = usize>) -> Self {
        let mut threads = BTreeMap::new();
        let mut waiting = BTreeMap::new();
        for t in thread_ids {
            threads.insert(t, ThreadLockState::new());
            waiting.insert(t, "none");
        }
        Self {
            tier1: BipartiteGate::new(),
            tier2: BipartiteGate::new(),
            dev_win_holder: None,
            graph_drv_holder: None,
            grp_graph_held: false,
            grp_graph_members: BTreeSet::new(),
            grp_eager_held: false,
            grp_eager_members: BTreeSet::new(),
            eager_acq: BTreeSet::new(),
            threads,
            waiting,
        }
    }

    fn thread_mut(&mut self, t: usize) -> &mut ThreadLockState {
        self.threads.entry(t).or_insert_with(ThreadLockState::new)
    }

    fn thread(&self, t: usize) -> ThreadLockState {
        self.threads.get(&t).copied().unwrap_or_else(ThreadLockState::new)
    }
}

struct State {
    config: String,
    lc: GraphLifecycle,
    /// Maps TLA+ symbolic graph names (`g1`, `g2`) to Rust `GraphId`s for `MC_GraphLease`.
    graph_ids: BTreeMap<String, GraphId>,
    cc: CaptureCoordinator,
    gate: GateHarness,
}

fn as_str_set(v: &JsonValue) -> BTreeSet<String> {
    v.as_tla_set().iter().map(|x| x.as_str().to_owned()).collect()
}

fn as_u64_set(v: &JsonValue) -> BTreeSet<u64> {
    v.as_tla_set().iter().map(JsonValue::as_u64).collect()
}

fn parse_opt_thread(v: &JsonValue, ids: &Ids) -> Option<usize> {
    match v {
        JsonValue::Str(s) => Some(ids.threads[s]),
        JsonValue::Int(0) => None,
        other => panic!("expected thread string or 0, got {other:?}"),
    }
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

    for (b_str, &b_id) in &ids.buckets {
        let got_role = match lc.roles.get(&b_id) {
            None => "none",
            Some(BucketRole::Pending) => "pending",
            Some(BucketRole::Held) => "held",
            Some(BucketRole::Switched) => "switched",
            Some(BucketRole::Unexamined) => "unexamined",
        };
        assert_eq!(got_role, tla.get("role").tla_fn_get(b_str).as_str(), "{ctx}: role[{b_str}]");
    }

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
    assert_eq!(cc.active_cold.unwrap_or(0), tla.get("activeCold").as_u64(), "{ctx}: activeCold");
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

    let mut exp_cold: BTreeMap<(GenId, (RunnerId, BucketId)), &str> = BTreeMap::new();
    for entry in tla.get("coldState").get("$fn").as_arr() {
        let pair = entry.as_arr();
        let tup = pair[0].as_arr();
        let g = tup[0].as_u64();
        let key = tup[1].as_arr();
        let wk = (ids.runners[key[0].as_str()], ids.worker_buckets[key[1].as_str()]);
        exp_cold.insert((g, wk), pair[1].as_str());
    }
    for (&(g, wk), &exp_state) in &exp_cold {
        let got_state = match cc.cold_state.get(&(g, wk)) {
            None => "none",
            Some(ColdState::InFlight { .. }) => "in_flight",
            Some(ColdState::Stashed) => "stashed",
            Some(ColdState::Failed) => "failed",
        };
        assert_eq!(got_state, exp_state, "{ctx}: coldState[({g}, {wk:?})]");
    }

    let exp_bg_c = as_u64_set(tla.get("bgCancelled"));
    let exp_ret = as_u64_set(tla.get("retired"));
    let exp_dr = as_u64_set(tla.get("drained"));
    let exp_committed = tla.get("coldCommittedGen").as_u64();
    assert_eq!(cc.committed_gen, exp_committed, "{ctx}: coldCommittedGen");
    for &g in &ids.capture_gens {
        assert_eq!(cc.is_bg_cancelled(g), exp_bg_c.contains(&g), "{ctx}: bgCancelled[{g}]");
        assert_eq!(cc.is_retired(g), exp_ret.contains(&g), "{ctx}: retired[{g}]");
        assert_eq!(cc.is_drained(g), exp_dr.contains(&g), "{ctx}: drained[{g}]");
        let exp_cold_blocked = g < exp_committed || exp_ret.contains(&g);
        assert_eq!(cc.is_cold_blocked(g), exp_cold_blocked, "{ctx}: coldBlocked[{g}]");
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
    assert_eq!(g.tier1.active_a, tla.get("cpActiveA").as_usize(), "{ctx}: cpActiveA");
    assert_eq!(g.tier1.active_b, tla.get("cpActiveB").as_usize(), "{ctx}: cpActiveB");
    assert_eq!(g.tier1.waiters_a, tla.get("cpWaitA").as_usize(), "{ctx}: cpWaitA");
    assert_eq!(g.tier1.waiters_b, tla.get("cpWaitB").as_usize(), "{ctx}: cpWaitB");
    assert_eq!(g.tier1.deferred_b, tla.get("cpDeferB").as_usize(), "{ctx}: cpDeferB");
    assert_eq!(g.tier1.prefer_a, tla.get("cpPreferA").as_bool(), "{ctx}: cpPreferA");
    assert_eq!(g.tier2.active_a, tla.get("drActiveA").as_usize(), "{ctx}: drActiveA");
    assert_eq!(g.tier2.active_b, tla.get("drActiveB").as_usize(), "{ctx}: drActiveB");
    assert_eq!(g.tier2.waiters_a, tla.get("drWaitA").as_usize(), "{ctx}: drWaitA");
    assert_eq!(g.tier2.waiters_b, tla.get("drWaitB").as_usize(), "{ctx}: drWaitB");
    assert_eq!(g.tier2.deferred_b, tla.get("drDeferB").as_usize(), "{ctx}: drDeferB");
    assert_eq!(g.tier2.prefer_a, tla.get("drPreferA").as_bool(), "{ctx}: drPreferA");
    assert_eq!(g.dev_win_holder, parse_opt_thread(tla.get("devWinHolder"), ids), "{ctx}: devWinHolder");
    assert_eq!(g.graph_drv_holder, parse_opt_thread(tla.get("graphDrvHolder"), ids), "{ctx}: graphDrvHolder");
    assert_eq!(g.grp_graph_held, tla.get("grpGraphHeld").as_bool(), "{ctx}: grpGraphHeld");
    assert_eq!(g.grp_eager_held, tla.get("grpEagerHeld").as_bool(), "{ctx}: grpEagerHeld");
    let exp_gg: BTreeSet<usize> = as_str_set(tla.get("grpGraphMembers")).iter().map(|s| ids.threads[s]).collect();
    let exp_ge: BTreeSet<usize> = as_str_set(tla.get("grpEagerMembers")).iter().map(|s| ids.threads[s]).collect();
    assert_eq!(g.grp_graph_members, exp_gg, "{ctx}: grpGraphMembers");
    assert_eq!(g.grp_eager_members, exp_ge, "{ctx}: grpEagerMembers");

    for (t_str, &t_id) in &ids.threads {
        let ts = g.thread(t_id);
        assert_eq!(ts.device_window_depth > 0, tla.get("tDevWin").tla_fn_get(t_str).as_bool(), "{ctx}: tDevWin[{t_str}]");
        assert_eq!(ts.capture_depth, tla.get("tCapDepth").tla_fn_get(t_str).as_usize(), "{ctx}: tCapDepth[{t_str}]");
        assert_eq!(ts.plan_depth, tla.get("tPlanDepth").tla_fn_get(t_str).as_usize(), "{ctx}: tPlanDepth[{t_str}]");
        assert_eq!(ts.graph_driver_depth > 0, tla.get("tGraphDrv").tla_fn_get(t_str).as_bool(), "{ctx}: tGraphDrv[{t_str}]");
        assert_eq!(ts.graph_launch_depth > 0, tla.get("tGraphLaunch").tla_fn_get(t_str).as_bool(), "{ctx}: tGraphLaunch[{t_str}]");
        assert_eq!(ts.in_group(GroupMode::GraphSubmit), tla.get("tGroupGraph").tla_fn_get(t_str).as_bool(), "{ctx}: tGroupGraph[{t_str}]");
        assert_eq!(ts.in_group(GroupMode::Eager), tla.get("tGroupEager").tla_fn_get(t_str).as_bool(), "{ctx}: tGroupEager[{t_str}]");
        assert_eq!(ts.driver_op_depth, tla.get("tDrvDepth").tla_fn_get(t_str).as_usize(), "{ctx}: tDrvDepth[{t_str}]");
        assert_eq!(g.eager_acq.contains(&t_id), tla.get("tEagerAcq").tla_fn_get(t_str).as_bool(), "{ctx}: tEagerAcq[{t_str}]");
        assert_eq!(g.waiting[&t_id], tla.get("tWait").tla_fn_get(t_str).as_str(), "{ctx}: tWait[{t_str}]");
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
            gate: GateHarness::new(self.ids.threads.values().copied()),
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
            "CapCancelInFlightCold" => {
                let below = args[0].as_u64();
                st.cc.cancel_in_flight_cold(below);
            }
            "CapCommitCold" => {
                let g = args[0].as_u64();
                st.cc.commit_cold(g);
            }
            "CapTryStartCold" => {
                let g = args[0].as_u64();
                let key_arr = args[1].as_arr();
                let key = (ids.runners[key_arr[0].as_str()], ids.worker_buckets[key_arr[1].as_str()]);
                assert!(
                    st.cc.try_start_cold(g, key).is_some(),
                    "{ctx}: CapTryStartCold({g}, {key:?}) refused"
                );
            }
            "CapBeginActiveCold" => {
                let g = args[0].as_u64();
                assert!(
                    st.cc.begin_active_cold(g),
                    "{ctx}: CapBeginActiveCold({g}) refused"
                );
            }
            "CapFinishActiveCold" => {
                st.cc.finish_active_cold();
            }
            "CapFinishCold" => {
                let g = args[0].as_u64();
                let key_arr = args[1].as_arr();
                let key = (ids.runners[key_arr[0].as_str()], ids.worker_buckets[key_arr[1].as_str()]);
                let kind = match args[2].as_str() {
                    "stashed" => ColdFinishKind::Captured,
                    "retryable" => ColdFinishKind::TransientRetry,
                    "failed" => ColdFinishKind::PermanentFailure,
                    "cancelled" => ColdFinishKind::Cancelled,
                    other => panic!("{ctx}: unknown CapFinishCold outcome {other}"),
                };
                let Some(&ColdState::InFlight { epoch }) = st.cc.cold_state.get(&(g, key)) else {
                    panic!("{ctx}: CapFinishCold({g}, {key:?}) expected InFlight");
                };
                let _ = st.cc.finish_cold(g, epoch, key, kind);
            }
            "CapTakeColdForInstall" => {
                let g = args[0].as_u64();
                let key_arr = args[1].as_arr();
                let key = (ids.runners[key_arr[0].as_str()], ids.worker_buckets[key_arr[1].as_str()]);
                let _ = st.cc.take_cold_for_install(g, key);
            }
            "CapDiscardCold" => {
                let g = args[0].as_u64();
                let key_arr = args[1].as_arr();
                let key = (ids.runners[key_arr[0].as_str()], ids.worker_buckets[key_arr[1].as_str()]);
                let permanent = args[2].as_bool();
                st.cc.discard_cold(g, key, permanent);
            }

            // Part 4: Production BipartiteGate + ThreadLockState + GroupHold actions
            "GateBeginWaitDevWin" => {
                let t = ids.threads[args[0].as_str()];
                assert!(st.gate.thread(t).can_wait_for(LockRank::DeviceWindow), "{ctx}: can_wait_for(DeviceWindow)");
                assert!(st.gate.dev_win_holder.is_some(), "{ctx}: devWinHolder must be held");
                st.gate.waiting.insert(t, "devWin");
            }
            "GateEnterDevWin" => {
                let t = ids.threads[args[0].as_str()];
                assert!(st.gate.dev_win_holder.is_none(), "{ctx}: devWinHolder must be free");
                st.gate.thread_mut(t).try_enter_device_window().unwrap_or_else(|e| panic!("{ctx}: try_enter_device_window: {e:?}"));
                st.gate.dev_win_holder = Some(t);
                st.gate.waiting.insert(t, "none");
            }
            "GateExitDevWin" => {
                let t = ids.threads[args[0].as_str()];
                assert_eq!(st.gate.dev_win_holder, Some(t), "{ctx}: devWinHolder mismatch");
                st.gate.thread_mut(t).exit_device_window().unwrap_or_else(|e| panic!("{ctx}: exit_device_window: {e:?}"));
                st.gate.dev_win_holder = None;
            }
            "GateBeginWaitCapture" => {
                let t = ids.threads[args[0].as_str()];
                let mut probe = st.gate.thread(t);
                assert_eq!(probe.try_enter_capture(), Ok(true), "{ctx}: try_enter_capture probe");
                assert!(!st.gate.tier1.can_enter_a(), "{ctx}: tier1.can_enter_a must be false");
                assert!(st.gate.tier1.begin_wait_a(), "{ctx}: tier1.begin_wait_a");
                st.gate.waiting.insert(t, "tier1A");
            }
            "GateEnterCapture" => {
                let t = ids.threads[args[0].as_str()];
                let waited = st.gate.waiting[&t] == "tier1A";
                let outer = st.gate.thread_mut(t).try_enter_capture().unwrap_or_else(|e| panic!("{ctx}: try_enter_capture: {e:?}"));
                if outer {
                    assert!(st.gate.tier1.finish_enter_a(waited), "{ctx}: tier1.finish_enter_a");
                }
                st.gate.waiting.insert(t, "none");
            }
            "GateExitCapture" => {
                let t = ids.threads[args[0].as_str()];
                let release = st.gate.thread_mut(t).exit_capture().unwrap_or_else(|e| panic!("{ctx}: exit_capture: {e:?}"));
                if release {
                    let _ = st.gate.tier1.exit_a();
                }
            }
            "GateBeginWaitPlan" => {
                let t = ids.threads[args[0].as_str()];
                let mut probe = st.gate.thread(t);
                assert_eq!(probe.try_enter_plan(), Ok(true), "{ctx}: try_enter_plan probe");
                assert!(!st.gate.tier1.can_enter_b(), "{ctx}: tier1.can_enter_b must be false");
                assert!(st.gate.tier1.begin_wait_b(), "{ctx}: tier1.begin_wait_b");
                st.gate.waiting.insert(t, "tier1B");
            }
            "GateEnterPlan" => {
                let t = ids.threads[args[0].as_str()];
                let waited = st.gate.waiting[&t] == "tier1B";
                let outer = st.gate.thread_mut(t).try_enter_plan().unwrap_or_else(|e| panic!("{ctx}: try_enter_plan: {e:?}"));
                if outer {
                    assert!(st.gate.tier1.finish_enter_b(waited), "{ctx}: tier1.finish_enter_b");
                }
                st.gate.waiting.insert(t, "none");
            }
            "GateExitPlan" => {
                let t = ids.threads[args[0].as_str()];
                let release = st.gate.thread_mut(t).exit_plan().unwrap_or_else(|e| panic!("{ctx}: exit_plan: {e:?}"));
                if release {
                    let _ = st.gate.tier1.exit_b();
                }
            }
            "GateBeginWaitGraphDrv" => {
                let t = ids.threads[args[0].as_str()];
                assert!(st.gate.thread(t).can_wait_for(LockRank::GraphDriver), "{ctx}: can_wait_for(GraphDriver)");
                assert!(st.gate.graph_drv_holder.is_some(), "{ctx}: graphDrvHolder must be held");
                st.gate.waiting.insert(t, "graphDrv");
            }
            "GateEnterGraphDrv" => {
                let t = ids.threads[args[0].as_str()];
                assert!(st.gate.graph_drv_holder.is_none(), "{ctx}: graphDrvHolder must be free");
                st.gate.thread_mut(t).try_enter_graph_driver().unwrap_or_else(|e| panic!("{ctx}: try_enter_graph_driver: {e:?}"));
                st.gate.graph_drv_holder = Some(t);
                st.gate.waiting.insert(t, "none");
            }
            "GateExitGraphDrv" => {
                let t = ids.threads[args[0].as_str()];
                assert_eq!(st.gate.graph_drv_holder, Some(t), "{ctx}: graphDrvHolder mismatch");
                st.gate.thread_mut(t).exit_graph_driver().unwrap_or_else(|e| panic!("{ctx}: exit_graph_driver: {e:?}"));
                st.gate.graph_drv_holder = None;
            }
            "GateBeginWaitGraphLaunch" => {
                let t = ids.threads[args[0].as_str()];
                assert!(st.gate.thread(t).needs_graph_launch_lock(), "{ctx}: needs_graph_launch_lock");
                assert!(!st.gate.tier2.can_enter_a(), "{ctx}: tier2.can_enter_a must be false");
                assert!(st.gate.tier2.begin_wait_a(), "{ctx}: tier2.begin_wait_a");
                st.gate.waiting.insert(t, "tier2A");
            }
            "GateEnterGraphLaunch" => {
                let t = ids.threads[args[0].as_str()];
                let waited = st.gate.waiting[&t] == "tier2A";
                assert!(st.gate.thread_mut(t).try_enter_graph_launch(), "{ctx}: try_enter_graph_launch");
                assert!(st.gate.tier2.finish_enter_a(waited), "{ctx}: tier2.finish_enter_a");
                st.gate.waiting.insert(t, "none");
            }
            "GateExitGraphLaunch" => {
                let t = ids.threads[args[0].as_str()];
                st.gate.thread_mut(t).exit_graph_launch().unwrap_or_else(|e| panic!("{ctx}: exit_graph_launch: {e:?}"));
                let _ = st.gate.tier2.exit_a();
            }
            "GateBeginDeferDriverOp" => {
                let t = ids.threads[args[0].as_str()];
                let mut probe = st.gate.thread(t);
                assert_eq!(probe.try_enter_driver_op(), Ok(true), "{ctx}: try_enter_driver_op probe");
                assert!(st.gate.tier2.should_defer_b(), "{ctx}: tier2.should_defer_b");
                assert!(st.gate.tier2.begin_defer_b(), "{ctx}: tier2.begin_defer_b");
                st.gate.waiting.insert(t, "tier2DeferB");
            }
            "GateEndDeferDriverOp" => {
                let t = ids.threads[args[0].as_str()];
                assert!(!st.gate.tier2.should_defer_b(), "{ctx}: tier2.should_defer_b must be false");
                assert!(st.gate.tier2.end_defer_b(), "{ctx}: tier2.end_defer_b");
                st.gate.waiting.insert(t, "none");
            }
            "GateBeginWaitDriverOp" => {
                let t = ids.threads[args[0].as_str()];
                let mut probe = st.gate.thread(t);
                assert_eq!(probe.try_enter_driver_op(), Ok(true), "{ctx}: try_enter_driver_op probe");
                assert!(!st.gate.tier2.should_defer_b(), "{ctx}: tier2.should_defer_b must be false");
                assert!(!st.gate.tier2.can_enter_b(), "{ctx}: tier2.can_enter_b must be false");
                assert!(st.gate.tier2.begin_wait_b(), "{ctx}: tier2.begin_wait_b");
                st.gate.waiting.insert(t, "tier2B");
            }
            "GateEnterDriverOp" => {
                let t = ids.threads[args[0].as_str()];
                let waited = st.gate.waiting[&t] == "tier2B";
                let outer = st.gate.thread_mut(t).try_enter_driver_op().unwrap_or_else(|e| panic!("{ctx}: try_enter_driver_op: {e:?}"));
                if outer {
                    assert!(st.gate.tier2.finish_enter_b(waited), "{ctx}: tier2.finish_enter_b");
                }
                st.gate.waiting.insert(t, "none");
            }
            "GateExitDriverOp" => {
                let t = ids.threads[args[0].as_str()];
                let release = st.gate.thread_mut(t).exit_driver_op().unwrap_or_else(|e| panic!("{ctx}: exit_driver_op: {e:?}"));
                if release {
                    let _ = st.gate.tier2.exit_b();
                }
            }
            "GateBeginWaitGroupGraph" => {
                let t = ids.threads[args[0].as_str()];
                st.gate.thread(t).check_acquire_group(GroupMode::GraphSubmit).unwrap_or_else(|e| panic!("{ctx}: check_acquire_group: {e:?}"));
                assert!(!st.gate.tier2.can_enter_a(), "{ctx}: tier2.can_enter_a must be false");
                assert!(st.gate.tier2.begin_wait_a(), "{ctx}: tier2.begin_wait_a");
                st.gate.waiting.insert(t, "grpGraphTier2A");
            }
            "GateAcquireGroupGraph" => {
                let t = ids.threads[args[0].as_str()];
                let waited = st.gate.waiting[&t] == "grpGraphTier2A";
                if !waited {
                    st.gate.thread(t).check_acquire_group(GroupMode::GraphSubmit).unwrap_or_else(|e| panic!("{ctx}: check_acquire_group: {e:?}"));
                }
                assert!(st.gate.tier2.finish_enter_a(waited), "{ctx}: tier2.finish_enter_a");
                st.gate.grp_graph_held = true;
                st.gate.waiting.insert(t, "none");
            }
            "GateJoinGroupGraph" => {
                let t = ids.threads[args[0].as_str()];
                assert!(st.gate.grp_graph_held, "{ctx}: grp_graph_held");
                assert_eq!(st.gate.thread_mut(t).try_join_group(GroupMode::GraphSubmit), Ok(true), "{ctx}: try_join_group(GraphSubmit)");
                st.gate.grp_graph_members.insert(t);
            }
            "GateLeaveGroupGraph" => {
                let t = ids.threads[args[0].as_str()];
                assert_eq!(st.gate.thread_mut(t).leave_group(GroupMode::GraphSubmit), Ok(true), "{ctx}: leave_group(GraphSubmit)");
                assert!(st.gate.grp_graph_members.remove(&t), "{ctx}: grp_graph_members remove");
            }
            "GateReleaseGroupGraph" => {
                assert!(st.gate.grp_graph_held && st.gate.grp_graph_members.is_empty(), "{ctx}: grp_graph release precondition");
                st.gate.grp_graph_held = false;
                let _ = st.gate.tier2.exit_a();
            }
            "GateBeginWaitGroupEagerT1" => {
                let t = ids.threads[args[0].as_str()];
                st.gate.thread(t).check_acquire_group(GroupMode::Eager).unwrap_or_else(|e| panic!("{ctx}: check_acquire_group(Eager): {e:?}"));
                assert!(!st.gate.tier1.can_enter_b(), "{ctx}: tier1.can_enter_b must be false");
                assert!(st.gate.tier1.begin_wait_b(), "{ctx}: tier1.begin_wait_b");
                st.gate.waiting.insert(t, "eagerTier1B");
            }
            "GateAcquireGroupEagerT1" => {
                let t = ids.threads[args[0].as_str()];
                let waited = st.gate.waiting[&t] == "eagerTier1B";
                if !waited {
                    st.gate.thread(t).check_acquire_group(GroupMode::Eager).unwrap_or_else(|e| panic!("{ctx}: check_acquire_group(Eager): {e:?}"));
                }
                assert!(st.gate.tier1.finish_enter_b(waited), "{ctx}: tier1.finish_enter_b");
                st.gate.eager_acq.insert(t);
                st.gate.waiting.insert(t, "none");
            }
            "GateBeginWaitGroupEagerT2" => {
                let t = ids.threads[args[0].as_str()];
                assert!(st.gate.eager_acq.contains(&t), "{ctx}: eager_acq");
                assert!(!st.gate.tier2.can_enter_a(), "{ctx}: tier2.can_enter_a must be false");
                assert!(st.gate.tier2.begin_wait_a(), "{ctx}: tier2.begin_wait_a");
                st.gate.waiting.insert(t, "eagerTier2A");
            }
            "GateAcquireGroupEagerT2" => {
                let t = ids.threads[args[0].as_str()];
                let waited = st.gate.waiting[&t] == "eagerTier2A";
                assert!(st.gate.eager_acq.remove(&t), "{ctx}: eager_acq remove");
                assert!(st.gate.tier2.finish_enter_a(waited), "{ctx}: tier2.finish_enter_a");
                st.gate.grp_eager_held = true;
                st.gate.waiting.insert(t, "none");
            }
            "GateJoinGroupEager" => {
                let t = ids.threads[args[0].as_str()];
                assert!(st.gate.grp_eager_held, "{ctx}: grp_eager_held");
                assert_eq!(st.gate.thread_mut(t).try_join_group(GroupMode::Eager), Ok(true), "{ctx}: try_join_group(Eager)");
                st.gate.grp_eager_members.insert(t);
            }
            "GateLeaveGroupEager" => {
                let t = ids.threads[args[0].as_str()];
                assert_eq!(st.gate.thread_mut(t).leave_group(GroupMode::Eager), Ok(true), "{ctx}: leave_group(Eager)");
                assert!(st.gate.grp_eager_members.remove(&t), "{ctx}: grp_eager_members remove");
            }
            "GateReleaseGroupEager" => {
                assert!(st.gate.grp_eager_held && st.gate.grp_eager_members.is_empty(), "{ctx}: grp_eager release precondition");
                st.gate.grp_eager_held = false;
                let _ = st.gate.tier2.exit_a();
                let _ = st.gate.tier1.exit_b();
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
