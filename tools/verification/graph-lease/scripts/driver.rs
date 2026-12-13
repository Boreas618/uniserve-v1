//! Bidirectional TLC -> Rust replay driver for `core/src/graph_lease/{lifecycle,capture,gate}.rs`.
//!
//! Replays simulated TLC behaviours of `MC_GraphLease`, `MC_Lifecycle`, `MC_Capture`, and `MC_Gate`
//! against the real Verus-verified Rust production types (`GraphLifecycle`, `CaptureCoordinator`,
//! `BipartiteGate`, `ThreadLockState`) and checks full post-state agreement at every step.

use std::collections::{BTreeMap, BTreeSet};

use hlse_core::graph_lease::{
    BipartiteGate, BucketId, BucketRole, CaptureCoordinator, CaptureInput, CaptureOutput,
    ColdFinishKind, ColdState, GateError, GateInput, GateOutput, Generation, GraphId, GraphLifecycle,
    GraphState, GroupMode, InstallOutcome, LifecycleInput, LifecycleOutput, LockRank, Phase,
    RangeId, RunnerId, StreamItemKind, ThreadLockInput, ThreadLockOutput, ThreadLockState,
};
use hlse_core::machine::Machine;
use hlse_core::replay::{JsonValue, ReplayDriver, StepAction, TraceReplay, TraceStep, numbered_ids};

fn lc_step(lc: &mut GraphLifecycle, input: LifecycleInput) -> LifecycleOutput {
    lc.take(input);
    lc.next().expect("GraphLifecycle::take emits one output")
}

fn cc_step(cc: &mut CaptureCoordinator, input: CaptureInput) -> CaptureOutput {
    cc.take(input);
    cc.next().expect("CaptureCoordinator::take emits one output")
}

fn gate_ok(gate: &mut BipartiteGate, input: GateInput) -> bool {
    gate.take(input);
    match gate.next() {
        Some(GateOutput::Ok(ok)) => ok,
        other => panic!("unexpected BipartiteGate output {other:?}"),
    }
}

fn gate_notify(gate: &mut BipartiteGate, input: GateInput) -> bool {
    gate.take(input);
    match gate.next() {
        Some(GateOutput::Notify(notify)) => notify,
        other => panic!("unexpected BipartiteGate output {other:?}"),
    }
}

fn lock_unit(ts: &mut ThreadLockState, input: ThreadLockInput) -> Result<(), GateError> {
    ts.take(input);
    match ts.next() {
        Some(ThreadLockOutput::Unit(res)) => res,
        other => panic!("unexpected ThreadLockState output {other:?}"),
    }
}

fn lock_flag(ts: &mut ThreadLockState, input: ThreadLockInput) -> Result<bool, GateError> {
    ts.take(input);
    match ts.next() {
        Some(ThreadLockOutput::Flag(res)) => res,
        other => panic!("unexpected ThreadLockState output {other:?}"),
    }
}

fn lock_acquired(ts: &mut ThreadLockState, input: ThreadLockInput) -> bool {
    ts.take(input);
    match ts.next() {
        Some(ThreadLockOutput::Acquired(acquired)) => acquired,
        other => panic!("unexpected ThreadLockState output {other:?}"),
    }
}

struct Ids {
    ranges: BTreeMap<String, RangeId>,
    graphs: BTreeMap<String, usize>,
    buckets: BTreeMap<String, BucketId>,
    runners: BTreeMap<String, RunnerId>,
    worker_buckets: BTreeMap<String, BucketId>,
    threads: BTreeMap<String, usize>,
    capture_gens: Vec<Generation>,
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
        let rec = lc.ranges().get(&r_id).unwrap_or_else(|| panic!("{ctx}: missing range {r_str}"));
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
                        !lc.graphs().contains_key(&gid),
                        "{ctx}: reclaimed gone graph {g_str} still present in lc.graphs"
                    );
                } else {
                    let rec = lc.graphs().get(&gid).unwrap_or_else(|| panic!("{ctx}: missing graph {g_str}"));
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
                    .graph_leases()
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
                    .graph_names()
                    .iter()
                    .filter(|&(&(g, _), _)| g == gid)
                    .map(|(&(_, r), &ep)| (r, ep))
                    .collect();
                assert_eq!(got_names, exp_names, "{ctx}: names[{g_str}]");
            }
        }
    }
    let exp_q = tla.get("queue").as_arr();
    assert_eq!(lc.stream_queue().len(), exp_q.len(), "{ctx}: queue len");
    for (idx, (got, exp)) in lc.stream_queue().iter().zip(exp_q).enumerate() {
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
    assert_eq!(lc.serving(), tla.get("serving").as_u64(), "{ctx}: serving");
    let got_phase = match lc.phase() {
        Phase::Steady => "steady",
        Phase::Preparing => "preparing",
        Phase::Trial => "trial",
    };
    assert_eq!(got_phase, tla.get("phase").as_str(), "{ctx}: phase");
    assert_eq!(lc.next_gen().unwrap_or(0), tla.get("nextGen").as_u64(), "{ctx}: nextGen");
    assert_eq!(lc.kept_gen().unwrap_or(0), tla.get("keptGen").as_u64(), "{ctx}: keptGen");

    for (b_str, &b_id) in &ids.buckets {
        let got_role = match lc.roles().get(&b_id) {
            None => "none",
            Some(BucketRole::Pending) => "pending",
            Some(BucketRole::Held) => "held",
            Some(BucketRole::Switched) => "switched",
            Some(BucketRole::Unexamined) => "unexamined",
        };
        assert_eq!(got_role, tla.get("role").tla_fn_get(b_str).as_str(), "{ctx}: role[{b_str}]");
    }

    let exp_active: BTreeSet<(BucketId, Generation)> = tla
        .get("active")
        .as_tla_set()
        .iter()
        .map(|pair| {
            let arr = pair.as_arr();
            (ids.buckets[arr[0].as_str()], arr[1].as_u64())
        })
        .collect();
    let got_active: BTreeSet<(BucketId, Generation)> = lc.active().keys().iter().copied().collect();
    assert_eq!(got_active, exp_active, "{ctx}: active");
}

fn assert_capture_matches(st: &State, tla: &JsonValue, ids: &Ids, ctx: &str) {
    let cc = &st.cc;
    assert_eq!(cc.active_work().unwrap_or(0), tla.get("activeWork").as_u64(), "{ctx}: activeWork");
    assert_eq!(cc.active_cold().unwrap_or(0), tla.get("activeCold").as_u64(), "{ctx}: activeCold");
    let got_q: BTreeSet<Generation> = cc.queued_work().iter().copied().collect();
    assert_eq!(got_q, as_u64_set(tla.get("queuedWork")), "{ctx}: queuedWork");
    for (r_str, &r_id) in &ids.runners {
        let exp = tla.get("defaultInst").tla_fn_get(r_str).as_u64();
        let got = *cc.default_instances().get(&r_id).unwrap_or_else(|| panic!("{ctx}: missing defaultInst[{r_str}]"));
        assert_eq!(got, exp, "{ctx}: defaultInst[{r_str}]");
    }
    let exp_stash: BTreeSet<(Generation, (RunnerId, BucketId))> = tla
        .get("stash")
        .as_tla_set()
        .iter()
        .map(|pair| {
            let arr = pair.as_arr();
            let key = arr[1].as_arr();
            (arr[0].as_u64(), (ids.runners[key[0].as_str()], ids.worker_buckets[key[1].as_str()]))
        })
        .collect();
    let got_stash: BTreeSet<(Generation, (RunnerId, BucketId))> = cc.stash().keys().iter().copied().collect();
    assert_eq!(got_stash, exp_stash, "{ctx}: stash");

    let mut exp_cold: BTreeMap<(Generation, (RunnerId, BucketId)), &str> = BTreeMap::new();
    for entry in tla.get("coldState").get("$fn").as_arr() {
        let pair = entry.as_arr();
        let tup = pair[0].as_arr();
        let g = tup[0].as_u64();
        let key = tup[1].as_arr();
        let wk = (ids.runners[key[0].as_str()], ids.worker_buckets[key[1].as_str()]);
        exp_cold.insert((g, wk), pair[1].as_str());
    }
    for (&(g, wk), &exp_state) in &exp_cold {
        let got_state = match cc.cold_state().get(&(g, wk)) {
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
    assert_eq!(cc.committed_gen(), exp_committed, "{ctx}: coldCommittedGen");
    for &g in &ids.capture_gens {
        assert_eq!(cc.is_bg_cancelled(g), exp_bg_c.contains(&g), "{ctx}: bgCancelled[{g}]");
        assert_eq!(cc.is_retired(g), exp_ret.contains(&g), "{ctx}: retired[{g}]");
        assert_eq!(cc.is_drained(g), exp_dr.contains(&g), "{ctx}: drained[{g}]");
        let exp_cold_blocked = g < exp_committed || exp_ret.contains(&g);
        assert_eq!(cc.is_cold_blocked(g), exp_cold_blocked, "{ctx}: coldBlocked[{g}]");
    }
    let got_pd: BTreeSet<Generation> = cc.pending_drains().iter().copied().collect();
    assert_eq!(got_pd, as_u64_set(tla.get("pendingDrains")), "{ctx}: pendingDrains");
    let exp_ren: BTreeSet<(RunnerId, Generation)> = tla
        .get("renewPending")
        .as_tla_set()
        .iter()
        .map(|pair| {
            let arr = pair.as_arr();
            (ids.runners[arr[0].as_str()], arr[1].as_u64())
        })
        .collect();
    let got_ren: BTreeSet<(RunnerId, Generation)> = cc.renew_pending().iter().copied().collect();
    assert_eq!(got_ren, exp_ren, "{ctx}: renewPending");
}

fn assert_gate_matches(st: &State, tla: &JsonValue, ids: &Ids, ctx: &str) {
    let g = &st.gate;
    assert_eq!(g.tier1.active_a(), tla.get("cpActiveA").as_usize(), "{ctx}: cpActiveA");
    assert_eq!(g.tier1.active_b(), tla.get("cpActiveB").as_usize(), "{ctx}: cpActiveB");
    assert_eq!(g.tier1.waiters_a(), tla.get("cpWaitA").as_usize(), "{ctx}: cpWaitA");
    assert_eq!(g.tier1.waiters_b(), tla.get("cpWaitB").as_usize(), "{ctx}: cpWaitB");
    assert_eq!(g.tier1.deferred_b(), tla.get("cpDeferB").as_usize(), "{ctx}: cpDeferB");
    assert_eq!(g.tier1.prefer_a(), tla.get("cpPreferA").as_bool(), "{ctx}: cpPreferA");
    assert_eq!(g.tier2.active_a(), tla.get("drActiveA").as_usize(), "{ctx}: drActiveA");
    assert_eq!(g.tier2.active_b(), tla.get("drActiveB").as_usize(), "{ctx}: drActiveB");
    assert_eq!(g.tier2.waiters_a(), tla.get("drWaitA").as_usize(), "{ctx}: drWaitA");
    assert_eq!(g.tier2.waiters_b(), tla.get("drWaitB").as_usize(), "{ctx}: drWaitB");
    assert_eq!(g.tier2.deferred_b(), tla.get("drDeferB").as_usize(), "{ctx}: drDeferB");
    assert_eq!(g.tier2.prefer_a(), tla.get("drPreferA").as_bool(), "{ctx}: drPreferA");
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
        assert_eq!(ts.device_window_depth() > 0, tla.get("tDevWin").tla_fn_get(t_str).as_bool(), "{ctx}: tDevWin[{t_str}]");
        assert_eq!(ts.capture_depth(), tla.get("tCapDepth").tla_fn_get(t_str).as_usize(), "{ctx}: tCapDepth[{t_str}]");
        assert_eq!(ts.plan_depth(), tla.get("tPlanDepth").tla_fn_get(t_str).as_usize(), "{ctx}: tPlanDepth[{t_str}]");
        assert_eq!(ts.graph_driver_depth() > 0, tla.get("tGraphDrv").tla_fn_get(t_str).as_bool(), "{ctx}: tGraphDrv[{t_str}]");
        assert_eq!(ts.graph_launch_depth() > 0, tla.get("tGraphLaunch").tla_fn_get(t_str).as_bool(), "{ctx}: tGraphLaunch[{t_str}]");
        assert_eq!(ts.in_group(GroupMode::GraphSubmit), tla.get("tGroupGraph").tla_fn_get(t_str).as_bool(), "{ctx}: tGroupGraph[{t_str}]");
        assert_eq!(ts.in_group(GroupMode::Eager), tla.get("tGroupEager").tla_fn_get(t_str).as_bool(), "{ctx}: tGroupEager[{t_str}]");
        assert_eq!(ts.driver_op_depth(), tla.get("tDrvDepth").tla_fn_get(t_str).as_usize(), "{ctx}: tDrvDepth[{t_str}]");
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
            assert_eq!(
                lc_step(&mut lc, LifecycleInput::MapRange { range: r_id }),
                LifecycleOutput::Ok,
                "map initial range"
            );
        }
        let mut cc = CaptureCoordinator::new();
        if let Some(&min_g) = self.ids.capture_gens.first() {
            for &r_id in self.ids.runners.values() {
                assert_eq!(
                    cc_step(
                        &mut cc,
                        CaptureInput::RegisterInstance {
                            runner: r_id,
                            generation: min_g,
                        },
                    ),
                    CaptureOutput::Ack
                );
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
                let out = lc_step(
                    &mut st.lc,
                    LifecycleInput::InstallBackground {
                        bucket: b_id,
                        generation: 1,
                        has_graph: true,
                        ranges,
                    },
                );
                let LifecycleOutput::Installed(InstallOutcome::Installed(Some(gid))) = out else {
                    panic!("{ctx}: expected Installed(Some(gid)), got {out:?}");
                };
                st.graph_ids.insert(g_str, gid);
            }
            "Retarget" => {
                let src_gid = st.graph_ids[args[0].as_str()];
                let dst_str = args[1].as_str().to_owned();
                let out = lc_step(&mut st.lc, LifecycleInput::RetargetGraph { source: src_gid });
                let LifecycleOutput::Retargeted(dst_gid) = out else {
                    panic!("{ctx}: Retarget failed: {out:?}");
                };
                st.graph_ids.insert(dst_str, dst_gid);
            }
            "Launch" => {
                let gid = st.graph_ids[args[0].as_str()];
                assert_eq!(
                    lc_step(&mut st.lc, LifecycleInput::LaunchGraph { graph: gid }),
                    LifecycleOutput::Launched(gid),
                    "{ctx}: Launch failed"
                );
            }
            "Drop" => {
                let gid = st.graph_ids[args[0].as_str()];
                assert_eq!(
                    lc_step(&mut st.lc, LifecycleInput::DropGraph { graph: gid }),
                    LifecycleOutput::Ok,
                    "{ctx}: Drop failed"
                );
            }
            "Pass" => {
                let out = lc_step(&mut st.lc, LifecycleInput::PassStream);
                assert!(
                    matches!(out, LifecycleOutput::Passed(_)),
                    "{ctx}: Pass failed: {out:?}"
                );
            }
            "Return" => {
                let gid = st.graph_ids[args[0].as_str()];
                assert_eq!(
                    lc_step(&mut st.lc, LifecycleInput::ReturnLeases { graph: gid }),
                    LifecycleOutput::Ok,
                    "{ctx}: Return failed"
                );
            }
            "GiveBack" => {
                let r_id = ids.ranges[args[0].as_str()];
                assert_eq!(
                    lc_step(&mut st.lc, LifecycleInput::GiveBackRange { range: r_id }),
                    LifecycleOutput::Ok,
                    "{ctx}: GiveBack failed"
                );
            }
            "Release" => {
                let r_id = ids.ranges[args[0].as_str()];
                assert_eq!(
                    lc_step(&mut st.lc, LifecycleInput::ReleaseRange { range: r_id }),
                    LifecycleOutput::Ok,
                    "{ctx}: Release failed"
                );
            }
            "Remap" => {
                let r_id = ids.ranges[args[0].as_str()];
                assert_eq!(
                    lc_step(&mut st.lc, LifecycleInput::RemapRange { range: r_id }),
                    LifecycleOutput::Ok,
                    "{ctx}: Remap failed"
                );
            }

            // Part 2: Dual-Generation Lifecycle
            "LcInstallSteady" => {
                let b_id = ids.buckets[args[0].as_str()];
                let g = st.lc.serving();
                let out = lc_step(
                    &mut st.lc,
                    LifecycleInput::InstallBackground {
                        bucket: b_id,
                        generation: g,
                        has_graph: true,
                        ranges: Vec::new(),
                    },
                );
                assert!(
                    matches!(out, LifecycleOutput::Installed(_)),
                    "{ctx}: LcInstallSteady failed: {out:?}"
                );
            }
            "LcPrepare" => {
                let n = args[0].as_u64();
                let buckets: Vec<BucketId> = args[1]
                    .as_tla_set()
                    .iter()
                    .map(|x| ids.buckets[x.as_str()])
                    .collect();
                assert_eq!(
                    lc_step(&mut st.lc, LifecycleInput::Prepare { next: n, buckets }),
                    LifecycleOutput::Ok,
                    "{ctx}: LcPrepare failed"
                );
            }
            "LcInstallBg" => {
                let b_id = ids.buckets[args[0].as_str()];
                let g = args[1].as_u64();
                let out = lc_step(
                    &mut st.lc,
                    LifecycleInput::InstallBackground {
                        bucket: b_id,
                        generation: g,
                        has_graph: true,
                        ranges: Vec::new(),
                    },
                );
                assert!(
                    matches!(out, LifecycleOutput::Installed(_)),
                    "{ctx}: LcInstallBg failed: {out:?}"
                );
            }
            "LcInstallOnDemand" => {
                let b_id = ids.buckets[args[0].as_str()];
                let g = args[1].as_u64();
                let out = lc_step(
                    &mut st.lc,
                    LifecycleInput::InstallOnDemand {
                        bucket: b_id,
                        generation: g,
                        ranges: Vec::new(),
                    },
                );
                assert!(
                    matches!(out, LifecycleOutput::Installed(_)),
                    "{ctx}: LcInstallOnDemand failed: {out:?}"
                );
            }
            "LcSwitchBucket" => {
                let b_id = ids.buckets[args[0].as_str()];
                let g = match st.lc.phase() {
                    Phase::Preparing => st.lc.next_gen().unwrap(),
                    Phase::Trial => st.lc.serving(),
                    Phase::Steady => panic!("{ctx}: LcSwitchBucket in steady"),
                };
                assert_eq!(
                    lc_step(
                        &mut st.lc,
                        LifecycleInput::SwitchBuckets {
                            generation: g,
                            buckets: vec![b_id],
                        },
                    ),
                    LifecycleOutput::Ok,
                    "{ctx}: LcSwitchBucket failed"
                );
            }
            "LcSwitch" => {
                let n = st.lc.next_gen().unwrap();
                assert_eq!(
                    lc_step(&mut st.lc, LifecycleInput::Switch { generation: n }),
                    LifecycleOutput::Ok,
                    "{ctx}: LcSwitch failed"
                );
            }
            "LcCommit" => {
                let g = st.lc.serving();
                let out = lc_step(&mut st.lc, LifecycleInput::Commit { generation: g });
                assert!(
                    matches!(out, LifecycleOutput::Committed(_)),
                    "{ctx}: LcCommit failed: {out:?}"
                );
            }
            "LcRollback" => {
                let target = match st.lc.phase() {
                    Phase::Preparing => st.lc.next_gen().unwrap(),
                    Phase::Trial => st.lc.serving(),
                    Phase::Steady => panic!("{ctx}: LcRollback in steady"),
                };
                let out = lc_step(&mut st.lc, LifecycleInput::Rollback { generation: target });
                assert!(
                    matches!(out, LifecycleOutput::RolledBack(_)),
                    "{ctx}: LcRollback failed: {out:?}"
                );
            }

            // Part 3: Capture Coordinator
            "CapSubmitWork" => {
                let g = args[0].as_u64();
                assert_eq!(
                    cc_step(&mut st.cc, CaptureInput::SubmitWork { generation: g }),
                    CaptureOutput::Ack,
                    "{ctx}: CapSubmitWork({g}) refused"
                );
            }
            "CapCancelBgOlder" => {
                let next = args[0].as_u64();
                let _ = cc_step(
                    &mut st.cc,
                    CaptureInput::CancelBackgroundOlderThan { next },
                );
            }
            "CapCancelAndDrain" => {
                let g = args[0].as_u64();
                let _ = cc_step(&mut st.cc, CaptureInput::CancelAndDrain { generation: g });
            }
            "CapEnqueueRenew" => {
                let r = ids.runners[args[0].as_str()];
                let g = args[1].as_u64();
                assert_eq!(
                    cc_step(
                        &mut st.cc,
                        CaptureInput::EnqueueRenew {
                            runner: r,
                            generation: g,
                        },
                    ),
                    CaptureOutput::Ack,
                    "{ctx}: CapEnqueueRenew refused"
                );
            }
            "CapRunRenew" => {
                let r = ids.runners[args[0].as_str()];
                let g = args[1].as_u64();
                assert_eq!(
                    cc_step(
                        &mut st.cc,
                        CaptureInput::RunRenewFor {
                            runner: r,
                            generation: g,
                        },
                    ),
                    CaptureOutput::Ack,
                    "{ctx}: CapRunRenew refused"
                );
            }
            "CapCompleteDrain" => {
                let g = args[0].as_u64();
                assert_eq!(
                    cc_step(&mut st.cc, CaptureInput::CompleteDrainFor { generation: g }),
                    CaptureOutput::Ack,
                    "{ctx}: CapCompleteDrain({g}) refused"
                );
            }
            "CapStartBgWork" => {
                let g = args[0].as_u64();
                assert_eq!(
                    cc_step(&mut st.cc, CaptureInput::StartBgWorkFor { generation: g }),
                    CaptureOutput::Ack,
                    "{ctx}: CapStartBgWork({g}) refused"
                );
            }
            "CapFinishBgBucket" => {
                let key_arr = args[0].as_arr();
                let runner = ids.runners[key_arr[0].as_str()];
                let bucket = ids.worker_buckets[key_arr[1].as_str()];
                let g = st.cc.active_work().expect("active_work present");
                let _ = cc_step(
                    &mut st.cc,
                    CaptureInput::FinishBgCapture {
                        generation: g,
                        runner,
                        bucket,
                        has_graph: true,
                    },
                );
            }
            "CapFinishActiveWork" => {
                let _ = cc_step(&mut st.cc, CaptureInput::FinishActiveWork);
            }
            "CapTakeForInstall" => {
                let g = args[0].as_u64();
                let key_arr = args[1].as_arr();
                let runner = ids.runners[key_arr[0].as_str()];
                let bucket = ids.worker_buckets[key_arr[1].as_str()];
                let _ = cc_step(
                    &mut st.cc,
                    CaptureInput::TakeForInstall {
                        generation: g,
                        runner,
                        bucket,
                    },
                );
            }
            "CapCancelInFlightCold" => {
                let below = args[0].as_u64();
                let _ = cc_step(&mut st.cc, CaptureInput::CancelInFlightCold { below });
            }
            "CapCommitCold" => {
                let g = args[0].as_u64();
                let _ = cc_step(&mut st.cc, CaptureInput::CommitCold { generation: g });
            }
            "CapTryStartCold" => {
                let g = args[0].as_u64();
                let key_arr = args[1].as_arr();
                let runner = ids.runners[key_arr[0].as_str()];
                let bucket = ids.worker_buckets[key_arr[1].as_str()];
                let out = cc_step(
                    &mut st.cc,
                    CaptureInput::TryStartCold {
                        generation: g,
                        runner,
                        bucket,
                    },
                );
                assert!(
                    matches!(out, CaptureOutput::ColdAdmitted(Some(_))),
                    "{ctx}: CapTryStartCold({g}, ({runner}, {bucket})) refused: {out:?}"
                );
            }
            "CapBeginActiveCold" => {
                let g = args[0].as_u64();
                assert_eq!(
                    cc_step(&mut st.cc, CaptureInput::BeginActiveCold { generation: g }),
                    CaptureOutput::Ack,
                    "{ctx}: CapBeginActiveCold({g}) refused"
                );
            }
            "CapFinishActiveCold" => {
                let _ = cc_step(&mut st.cc, CaptureInput::FinishActiveCold);
            }
            "CapFinishCold" => {
                let g = args[0].as_u64();
                let key_arr = args[1].as_arr();
                let runner = ids.runners[key_arr[0].as_str()];
                let bucket = ids.worker_buckets[key_arr[1].as_str()];
                let key = (runner, bucket);
                let kind = match args[2].as_str() {
                    "stashed" => ColdFinishKind::Captured,
                    "retryable" => ColdFinishKind::TransientRetry,
                    "failed" => ColdFinishKind::PermanentFailure,
                    "cancelled" => ColdFinishKind::Cancelled,
                    other => panic!("{ctx}: unknown CapFinishCold outcome {other}"),
                };
                let Some(&ColdState::InFlight { epoch }) = st.cc.cold_state().get(&(g, key)) else {
                    panic!("{ctx}: CapFinishCold({g}, {key:?}) expected InFlight");
                };
                let _ = cc_step(
                    &mut st.cc,
                    CaptureInput::FinishCold {
                        generation: g,
                        epoch,
                        runner,
                        bucket,
                        kind,
                    },
                );
            }
            "CapTakeColdForInstall" => {
                let g = args[0].as_u64();
                let key_arr = args[1].as_arr();
                let runner = ids.runners[key_arr[0].as_str()];
                let bucket = ids.worker_buckets[key_arr[1].as_str()];
                let _ = cc_step(
                    &mut st.cc,
                    CaptureInput::TakeColdForInstall {
                        generation: g,
                        runner,
                        bucket,
                    },
                );
            }
            "CapDiscardCold" => {
                let g = args[0].as_u64();
                let key_arr = args[1].as_arr();
                let runner = ids.runners[key_arr[0].as_str()];
                let bucket = ids.worker_buckets[key_arr[1].as_str()];
                let permanent = args[2].as_bool();
                let _ = cc_step(
                    &mut st.cc,
                    CaptureInput::DiscardCold {
                        generation: g,
                        runner,
                        bucket,
                        permanent,
                    },
                );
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
                lock_unit(st.gate.thread_mut(t), ThreadLockInput::EnterDeviceWindow)
                    .unwrap_or_else(|e| panic!("{ctx}: try_enter_device_window: {e:?}"));
                st.gate.dev_win_holder = Some(t);
                st.gate.waiting.insert(t, "none");
            }
            "GateExitDevWin" => {
                let t = ids.threads[args[0].as_str()];
                assert_eq!(st.gate.dev_win_holder, Some(t), "{ctx}: devWinHolder mismatch");
                lock_unit(st.gate.thread_mut(t), ThreadLockInput::ExitDeviceWindow)
                    .unwrap_or_else(|e| panic!("{ctx}: exit_device_window: {e:?}"));
                st.gate.dev_win_holder = None;
            }
            "GateBeginWaitCapture" => {
                let t = ids.threads[args[0].as_str()];
                let mut probe = st.gate.thread(t);
                assert_eq!(lock_flag(&mut probe, ThreadLockInput::EnterCapture), Ok(true), "{ctx}: try_enter_capture probe");
                assert!(!st.gate.tier1.can_enter_a(), "{ctx}: tier1.can_enter_a must be false");
                assert!(gate_ok(&mut st.gate.tier1, GateInput::BeginWaitA), "{ctx}: tier1.begin_wait_a");
                st.gate.waiting.insert(t, "tier1A");
            }
            "GateEnterCapture" => {
                let t = ids.threads[args[0].as_str()];
                let waited = st.gate.waiting[&t] == "tier1A";
                let outer = lock_flag(st.gate.thread_mut(t), ThreadLockInput::EnterCapture)
                    .unwrap_or_else(|e| panic!("{ctx}: try_enter_capture: {e:?}"));
                if outer {
                    assert!(gate_ok(&mut st.gate.tier1, GateInput::FinishEnterA { waited }), "{ctx}: tier1.finish_enter_a");
                }
                st.gate.waiting.insert(t, "none");
            }
            "GateExitCapture" => {
                let t = ids.threads[args[0].as_str()];
                let release = lock_flag(st.gate.thread_mut(t), ThreadLockInput::ExitCapture)
                    .unwrap_or_else(|e| panic!("{ctx}: exit_capture: {e:?}"));
                if release {
                    let _ = gate_notify(&mut st.gate.tier1, GateInput::ExitA);
                }
            }
            "GateBeginWaitPlan" => {
                let t = ids.threads[args[0].as_str()];
                let mut probe = st.gate.thread(t);
                assert_eq!(lock_flag(&mut probe, ThreadLockInput::EnterPlan), Ok(true), "{ctx}: try_enter_plan probe");
                assert!(!st.gate.tier1.can_enter_b(), "{ctx}: tier1.can_enter_b must be false");
                assert!(gate_ok(&mut st.gate.tier1, GateInput::BeginWaitB), "{ctx}: tier1.begin_wait_b");
                st.gate.waiting.insert(t, "tier1B");
            }
            "GateEnterPlan" => {
                let t = ids.threads[args[0].as_str()];
                let waited = st.gate.waiting[&t] == "tier1B";
                let outer = lock_flag(st.gate.thread_mut(t), ThreadLockInput::EnterPlan)
                    .unwrap_or_else(|e| panic!("{ctx}: try_enter_plan: {e:?}"));
                if outer {
                    assert!(gate_ok(&mut st.gate.tier1, GateInput::FinishEnterB { waited }), "{ctx}: tier1.finish_enter_b");
                }
                st.gate.waiting.insert(t, "none");
            }
            "GateExitPlan" => {
                let t = ids.threads[args[0].as_str()];
                let release = lock_flag(st.gate.thread_mut(t), ThreadLockInput::ExitPlan)
                    .unwrap_or_else(|e| panic!("{ctx}: exit_plan: {e:?}"));
                if release {
                    let _ = gate_notify(&mut st.gate.tier1, GateInput::ExitB);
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
                lock_unit(st.gate.thread_mut(t), ThreadLockInput::EnterGraphDriver)
                    .unwrap_or_else(|e| panic!("{ctx}: try_enter_graph_driver: {e:?}"));
                st.gate.graph_drv_holder = Some(t);
                st.gate.waiting.insert(t, "none");
            }
            "GateExitGraphDrv" => {
                let t = ids.threads[args[0].as_str()];
                assert_eq!(st.gate.graph_drv_holder, Some(t), "{ctx}: graphDrvHolder mismatch");
                lock_unit(st.gate.thread_mut(t), ThreadLockInput::ExitGraphDriver)
                    .unwrap_or_else(|e| panic!("{ctx}: exit_graph_driver: {e:?}"));
                st.gate.graph_drv_holder = None;
            }
            "GateBeginWaitGraphLaunch" => {
                let t = ids.threads[args[0].as_str()];
                assert!(st.gate.thread(t).needs_graph_launch_lock(), "{ctx}: needs_graph_launch_lock");
                assert!(!st.gate.tier2.can_enter_a(), "{ctx}: tier2.can_enter_a must be false");
                assert!(gate_ok(&mut st.gate.tier2, GateInput::BeginWaitA), "{ctx}: tier2.begin_wait_a");
                st.gate.waiting.insert(t, "tier2A");
            }
            "GateEnterGraphLaunch" => {
                let t = ids.threads[args[0].as_str()];
                let waited = st.gate.waiting[&t] == "tier2A";
                assert!(lock_acquired(st.gate.thread_mut(t), ThreadLockInput::EnterGraphLaunch), "{ctx}: try_enter_graph_launch");
                assert!(gate_ok(&mut st.gate.tier2, GateInput::FinishEnterA { waited }), "{ctx}: tier2.finish_enter_a");
                st.gate.waiting.insert(t, "none");
            }
            "GateExitGraphLaunch" => {
                let t = ids.threads[args[0].as_str()];
                lock_unit(st.gate.thread_mut(t), ThreadLockInput::ExitGraphLaunch)
                    .unwrap_or_else(|e| panic!("{ctx}: exit_graph_launch: {e:?}"));
                let _ = gate_notify(&mut st.gate.tier2, GateInput::ExitA);
            }
            "GateBeginDeferDriverOp" => {
                let t = ids.threads[args[0].as_str()];
                let mut probe = st.gate.thread(t);
                assert_eq!(lock_flag(&mut probe, ThreadLockInput::EnterDriverOp), Ok(true), "{ctx}: try_enter_driver_op probe");
                assert!(st.gate.tier2.should_defer_b(), "{ctx}: tier2.should_defer_b");
                assert!(gate_ok(&mut st.gate.tier2, GateInput::BeginDeferB), "{ctx}: tier2.begin_defer_b");
                st.gate.waiting.insert(t, "tier2DeferB");
            }
            "GateEndDeferDriverOp" => {
                let t = ids.threads[args[0].as_str()];
                assert!(!st.gate.tier2.should_defer_b(), "{ctx}: tier2.should_defer_b must be false");
                assert!(gate_ok(&mut st.gate.tier2, GateInput::EndDeferB), "{ctx}: tier2.end_defer_b");
                st.gate.waiting.insert(t, "none");
            }
            "GateBeginWaitDriverOp" => {
                let t = ids.threads[args[0].as_str()];
                let mut probe = st.gate.thread(t);
                assert_eq!(lock_flag(&mut probe, ThreadLockInput::EnterDriverOp), Ok(true), "{ctx}: try_enter_driver_op probe");
                assert!(!st.gate.tier2.should_defer_b(), "{ctx}: tier2.should_defer_b must be false");
                assert!(!st.gate.tier2.can_enter_b(), "{ctx}: tier2.can_enter_b must be false");
                assert!(gate_ok(&mut st.gate.tier2, GateInput::BeginWaitB), "{ctx}: tier2.begin_wait_b");
                st.gate.waiting.insert(t, "tier2B");
            }
            "GateEnterDriverOp" => {
                let t = ids.threads[args[0].as_str()];
                let waited = st.gate.waiting[&t] == "tier2B";
                let outer = lock_flag(st.gate.thread_mut(t), ThreadLockInput::EnterDriverOp)
                    .unwrap_or_else(|e| panic!("{ctx}: try_enter_driver_op: {e:?}"));
                if outer {
                    assert!(gate_ok(&mut st.gate.tier2, GateInput::FinishEnterB { waited }), "{ctx}: tier2.finish_enter_b");
                }
                st.gate.waiting.insert(t, "none");
            }
            "GateExitDriverOp" => {
                let t = ids.threads[args[0].as_str()];
                let release = lock_flag(st.gate.thread_mut(t), ThreadLockInput::ExitDriverOp)
                    .unwrap_or_else(|e| panic!("{ctx}: exit_driver_op: {e:?}"));
                if release {
                    let _ = gate_notify(&mut st.gate.tier2, GateInput::ExitB);
                }
            }
            "GateBeginWaitGroupGraph" => {
                let t = ids.threads[args[0].as_str()];
                st.gate.thread(t).check_acquire_group(GroupMode::GraphSubmit).unwrap_or_else(|e| panic!("{ctx}: check_acquire_group: {e:?}"));
                assert!(!st.gate.tier2.can_enter_a(), "{ctx}: tier2.can_enter_a must be false");
                assert!(gate_ok(&mut st.gate.tier2, GateInput::BeginWaitA), "{ctx}: tier2.begin_wait_a");
                st.gate.waiting.insert(t, "grpGraphTier2A");
            }
            "GateAcquireGroupGraph" => {
                let t = ids.threads[args[0].as_str()];
                let waited = st.gate.waiting[&t] == "grpGraphTier2A";
                if !waited {
                    st.gate.thread(t).check_acquire_group(GroupMode::GraphSubmit).unwrap_or_else(|e| panic!("{ctx}: check_acquire_group: {e:?}"));
                }
                assert!(gate_ok(&mut st.gate.tier2, GateInput::FinishEnterA { waited }), "{ctx}: tier2.finish_enter_a");
                st.gate.grp_graph_held = true;
                st.gate.waiting.insert(t, "none");
            }
            "GateJoinGroupGraph" => {
                let t = ids.threads[args[0].as_str()];
                assert!(st.gate.grp_graph_held, "{ctx}: grp_graph_held");
                assert_eq!(lock_flag(st.gate.thread_mut(t), ThreadLockInput::JoinGroup(GroupMode::GraphSubmit)), Ok(true), "{ctx}: try_join_group(GraphSubmit)");
                st.gate.grp_graph_members.insert(t);
            }
            "GateLeaveGroupGraph" => {
                let t = ids.threads[args[0].as_str()];
                assert_eq!(lock_flag(st.gate.thread_mut(t), ThreadLockInput::LeaveGroup(GroupMode::GraphSubmit)), Ok(true), "{ctx}: leave_group(GraphSubmit)");
                assert!(st.gate.grp_graph_members.remove(&t), "{ctx}: grp_graph_members remove");
            }
            "GateReleaseGroupGraph" => {
                assert!(st.gate.grp_graph_held && st.gate.grp_graph_members.is_empty(), "{ctx}: grp_graph release precondition");
                st.gate.grp_graph_held = false;
                let _ = gate_notify(&mut st.gate.tier2, GateInput::ExitA);
            }
            "GateBeginWaitGroupEagerT1" => {
                let t = ids.threads[args[0].as_str()];
                st.gate.thread(t).check_acquire_group(GroupMode::Eager).unwrap_or_else(|e| panic!("{ctx}: check_acquire_group(Eager): {e:?}"));
                assert!(!st.gate.tier1.can_enter_b(), "{ctx}: tier1.can_enter_b must be false");
                assert!(gate_ok(&mut st.gate.tier1, GateInput::BeginWaitB), "{ctx}: tier1.begin_wait_b");
                st.gate.waiting.insert(t, "eagerTier1B");
            }
            "GateAcquireGroupEagerT1" => {
                let t = ids.threads[args[0].as_str()];
                let waited = st.gate.waiting[&t] == "eagerTier1B";
                if !waited {
                    st.gate.thread(t).check_acquire_group(GroupMode::Eager).unwrap_or_else(|e| panic!("{ctx}: check_acquire_group(Eager): {e:?}"));
                }
                assert!(gate_ok(&mut st.gate.tier1, GateInput::FinishEnterB { waited }), "{ctx}: tier1.finish_enter_b");
                st.gate.eager_acq.insert(t);
                st.gate.waiting.insert(t, "none");
            }
            "GateBeginWaitGroupEagerT2" => {
                let t = ids.threads[args[0].as_str()];
                assert!(st.gate.eager_acq.contains(&t), "{ctx}: eager_acq");
                assert!(!st.gate.tier2.can_enter_a(), "{ctx}: tier2.can_enter_a must be false");
                assert!(gate_ok(&mut st.gate.tier2, GateInput::BeginWaitA), "{ctx}: tier2.begin_wait_a");
                st.gate.waiting.insert(t, "eagerTier2A");
            }
            "GateAcquireGroupEagerT2" => {
                let t = ids.threads[args[0].as_str()];
                let waited = st.gate.waiting[&t] == "eagerTier2A";
                assert!(st.gate.eager_acq.remove(&t), "{ctx}: eager_acq remove");
                assert!(gate_ok(&mut st.gate.tier2, GateInput::FinishEnterA { waited }), "{ctx}: tier2.finish_enter_a");
                st.gate.grp_eager_held = true;
                st.gate.waiting.insert(t, "none");
            }
            "GateJoinGroupEager" => {
                let t = ids.threads[args[0].as_str()];
                assert!(st.gate.grp_eager_held, "{ctx}: grp_eager_held");
                assert_eq!(lock_flag(st.gate.thread_mut(t), ThreadLockInput::JoinGroup(GroupMode::Eager)), Ok(true), "{ctx}: try_join_group(Eager)");
                st.gate.grp_eager_members.insert(t);
            }
            "GateLeaveGroupEager" => {
                let t = ids.threads[args[0].as_str()];
                assert_eq!(lock_flag(st.gate.thread_mut(t), ThreadLockInput::LeaveGroup(GroupMode::Eager)), Ok(true), "{ctx}: leave_group(Eager)");
                assert!(st.gate.grp_eager_members.remove(&t), "{ctx}: grp_eager_members remove");
            }
            "GateReleaseGroupEager" => {
                assert!(st.gate.grp_eager_held && st.gate.grp_eager_members.is_empty(), "{ctx}: grp_eager release precondition");
                st.gate.grp_eager_held = false;
                let _ = gate_notify(&mut st.gate.tier2, GateInput::ExitA);
                let _ = gate_notify(&mut st.gate.tier1, GateInput::ExitB);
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

    let mut capture_gens: Vec<Generation> = constants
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
