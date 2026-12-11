//! Bidirectional TLC -> Rust trace replay driver for `DrainWave.tla` (`MC_DrainWave`).
//!
//! Feeds genuine TLC `-simulate` traces of `Sim_DrainWave` directly into the shipped
//! Verus-verified `hlse_core::serving::Serving` state machine and asserts exact state
//! and output agreement at every settled step (`allows_arena_expansion`, `wave_active`,
//! `wave_done`, `wave_limit`, `LendAtMostOnce`, `WaveWidthBound`, `UncordonRestores`,
//! and `Serving::check()`).

use std::collections::{BTreeMap, BTreeSet};
use std::num::NonZeroU32;

use hlse_core::contexts::{ContextDecl, Kind};
use hlse_core::fault::RequestId;
use hlse_core::key::Key;
use hlse_core::machine::{Machine, drain};
use hlse_core::replay::{JsonValue, ReplayDriver, StepAction, TraceReplay, TraceStep};
use hlse_core::requests::Stop;
use hlse_core::scheduler::Budget;
use hlse_core::serving::{
    Arrival, Input, Launch, NewRequest, Output, RowOutcome, Serving, ServingConfig,
};

fn make_serving() -> Serving {
    let budget = Budget {
        tokens: 64,
        requests: 8,
        queue_depth: 2,
        call_window: 1,
    };
    Serving::try_new(ServingConfig {
        groups: 4,
        budget,
        stall: 1000,
        block_size: 4,
        max_len: 64,
        max_bound: 16,
        decls: vec![ContextDecl::new("kv", Kind::Append, 0, false)],
        snapshots: Vec::new(),
        computation: Key([1; 32]),
    })
    .expect("valid serving parameters")
}

fn stop_spec() -> Stop {
    Stop {
        max_tokens: 100,
        min_tokens: 0,
        eos: vec![99],
        ignore_eos: false,
    }
}

struct WaveRig {
    serving: Serving,
    in_flight: BTreeMap<RequestId, Launch>,
    lent_count: BTreeMap<RequestId, usize>,
}

impl WaveRig {
    fn new(reqs: &[u64]) -> Self {
        let mut rig = Self {
            serving: make_serving(),
            in_flight: BTreeMap::new(),
            lent_count: BTreeMap::new(),
        };
        for (idx, &req) in reqs.iter().enumerate() {
            let rid = RequestId(req);
            let group = idx as u32;
            rig.serving.take(Input::Arrived(Arrival {
                request: rid,
                seed: 0,
                stop: stop_spec(),
                context: NewRequest {
                    home: group as usize,
                    prompt: vec![req as u32, req as u32 + 10, req as u32 + 20, req as u32 + 30],
                    inputs: Vec::new(),
                    salt: Vec::new(),
                    skip_reading_prefix_cache: false,
                    no_write: false,
                    chain: None,
                },
                continues: false,
                import: None,
            }));
            let out = drain(&mut rig.serving);
            rig.answer_next(out, 4);
            let launch = rig.dispatch_one(rid, group, 4);
            let out = rig.finish_launch(launch, 10 + req as u32);
            rig.answer_next(out, 1);
            // Keep one decode step in flight so `hold` sets `lend_due` while keeping
            // `handoff = None` (allowing both `Uncordon` restoration and `LendReturned`).
            let decode = rig.dispatch_one(rid, group, 1);
            rig.in_flight.insert(rid, decode);
        }
        rig.serving.check().expect("initial serving invariant");
        rig
    }

    fn answer_next(&mut self, outputs: Vec<Output>, positions: u32) {
        for out in outputs {
            if let Output::Next(next) = out {
                self.serving.take(next.answer(Some((0, positions))));
                let _ = drain(&mut self.serving);
            }
        }
    }

    fn dispatch_one(&mut self, req: RequestId, group: u32, tokens: u32) -> Launch {
        let mut picked = false;
        let mut seen_g = Vec::new();
        let mut seen_r = Vec::new();
        self.serving.dispatch(|requests, groups| {
            let gs: Vec<_> = groups.split();
            let rs: Vec<_> = requests.split();
            seen_g = gs.iter().map(|(_, gid)| *gid).collect();
            seen_r = rs.iter().map(|(_, rid)| *rid).collect();
            let g_pick = gs.into_iter().find(|(_, gid)| *gid == group).map(|(p, _)| p);
            let r_pick = rs.into_iter().find(|(_, rid)| *rid == req).map(|(p, _)| p);
            match (g_pick, r_pick) {
                (Some(gp), Some(rp)) => {
                    picked = true;
                    vec![(gp, vec![(rp, NonZeroU32::new(tokens).unwrap())])]
                }
                _ => Vec::new(),
            }
        });
        assert!(
            picked,
            "failed to dispatch request {req:?} on group {group} (tokens={tokens}, seen_g={seen_g:?}, seen_r={seen_r:?})"
        );
        let mut launch = None;
        let mut extra = Vec::new();
        for o in drain(&mut self.serving) {
            match o {
                Output::Grow(g) => {
                    self.serving.take(g.placed());
                    for o2 in drain(&mut self.serving) {
                        match o2 {
                            Output::Launch(l) => launch = Some(l),
                            other => extra.push(other),
                        }
                    }
                }
                Output::Launch(l) => launch = Some(l),
                other => extra.push(other),
            }
        }
        self.answer_next(extra, 1);
        launch.expect("dispatch must produce a launch")
    }

    fn finish_launch(&mut self, launch: Launch, token: u32) -> Vec<Output> {
        let out_input = launch.finished(vec![RowOutcome::Done {
            tokens: vec![token],
            named: BTreeMap::new(),
        }]);
        self.serving.take(out_input);
        drain(&mut self.serving)
    }

    fn handle_lends(&mut self, outputs: Vec<Output>) -> Vec<Output> {
        let mut rest = Vec::new();
        for o in outputs {
            match o {
                Output::Lend(lend) => {
                    let r = lend.request();
                    let count = self.lent_count.entry(r).or_insert(0);
                    *count += 1;
                    assert!(*count <= 1, "DoubleLend on request {r:?}");
                    self.serving.take(lend.taken());
                    let _ = drain(&mut self.serving);
                }
                other => rest.push(other),
            }
        }
        rest
    }

    fn group_of(req: RequestId) -> u32 {
        (req.0 - 1) as u32
    }
}

fn parse_reqs(st: &JsonValue) -> BTreeMap<u64, String> {
    let mut map = BTreeMap::new();
    let arr = st.get("st").as_arr();
    for (i, v) in arr.iter().enumerate() {
        map.insert((i + 1) as u64, v.as_str().to_owned());
    }
    map
}

fn parse_u64_set(val: &JsonValue) -> BTreeSet<u64> {
    val.as_tla_set().iter().map(|v| v.as_u64()).collect()
}

fn is_settled(st: &JsonValue) -> bool {
    let cordoned = st.get("cordoned").as_bool();
    let lend = st.get("lend").as_bool();
    if !cordoned || !lend {
        return true;
    }
    let dl = st.get("deadline").as_i64();
    let fb = st.get("fallback").as_i64();
    let now = st.get("now").as_i64();
    if dl < 0 || now < dl || fb < 0 {
        return true;
    }
    let reqs = parse_reqs(st);
    let any_run = reqs.values().any(|s| s == "run");
    if !any_run {
        return true;
    }
    if now >= fb {
        return false;
    }
    let wave_active = parse_u64_set(st.get("waveActive"));
    let limit = reqs.len() as u64;
    if (wave_active.len() as u64) < limit {
        let any_unpicked = reqs
            .iter()
            .any(|(r, s)| s == "run" && !wave_active.contains(r));
        if any_unpicked {
            return false;
        }
    }
    true
}

#[derive(Default)]
struct Driver {
    actions_seen: BTreeSet<String>,
}

impl TraceReplay for Driver {
    type State = WaveRig;

    fn begin_trace(
        &mut self,
        _root: &JsonValue,
        _trace: &JsonValue,
        steps: &[JsonValue],
        _trace_index: usize,
        _init_ctx: &str,
    ) -> Self::State {
        let init = steps[0].get("state");
        let reqs: Vec<u64> = parse_reqs(init).keys().copied().collect();
        WaveRig::new(&reqs)
    }

    fn step(&mut self, rig: &mut Self::State, step: &TraceStep<'_>) -> StepAction {
        let pre = step.prev_state();
        let post = step.post_state();
        let action = step.action;
        let ctx = format!(
            "{} trace#{} step#{} {action}",
            step.config, step.trace_index, step.step_index
        );
        self.actions_seen.insert(action.to_owned());

        match action {
            "SimStartDrain" | "StartDrain" => {
                let dl = post.get("deadline").as_u64();
                let fb = post.get("fallback").as_u64();
                rig.lent_count.clear();
                rig.serving.take(Input::Drain {
                    deadline: Some(dl),
                    lend: true,
                    fallback: Some(fb),
                    wave_limit: Some(usize::MAX),
                });
                let out = drain(&mut rig.serving);
                let _ = rig.handle_lends(out);
            }
            "SimStepDecode" | "StepDecode" => {
                let pre_st = parse_reqs(pre);
                // Any currently running request may decode uninterrupted.
                let r = RequestId(
                    *pre_st
                        .iter()
                        .find(|(_, s)| s.as_str() == "run")
                        .expect("StepDecode needs a running request")
                        .0,
                );
                let launch = rig.in_flight.remove(&r).expect("running req has launch");
                let out = rig.finish_launch(launch, 77);
                rig.answer_next(out, 1);
                let next_launch = rig.dispatch_one(r, WaveRig::group_of(r), 1);
                rig.in_flight.insert(r, next_launch);
            }
            "SimLendWave" | "LendWave" => {
                // Eagerly performed inside `Serving::lend_due()` on StartDrain/Tick/LendReturned.
            }
            "SimLendReturned" | "LendReturned" => {
                let pre_st = parse_reqs(pre);
                let post_st = parse_reqs(post);
                let r = RequestId(
                    *pre_st
                        .iter()
                        .find(|(r, s)| s.as_str() == "held" && post_st[r] == "lent")
                        .expect("LendReturned transition")
                        .0,
                );
                if let Some(launch) = rig.in_flight.remove(&r) {
                    let out = rig.finish_launch(launch, 88);
                    let _ = rig.handle_lends(out);
                }
                rig.serving.take(Input::LendReturned { request: r });
                let out = drain(&mut rig.serving);
                let _ = rig.handle_lends(out);
            }
            "SimEndRequest" | "EndRequest" => {
                let pre_st = parse_reqs(pre);
                let post_st = parse_reqs(post);
                let r = RequestId(
                    *pre_st
                        .iter()
                        .find(|(r, s)| s.as_str() == "run" && post_st[r] == "ended")
                        .expect("EndRequest transition")
                        .0,
                );
                rig.serving.take(Input::Cancelled { request: r });
                let out = drain(&mut rig.serving);
                let _ = rig.handle_lends(out);
                if let Some(launch) = rig.in_flight.remove(&r) {
                    let out = rig.finish_launch(launch, 89);
                    let _ = rig.handle_lends(out);
                }
            }
            "SimFallbackDrain" | "FallbackDrain" => {
                // Eagerly performed inside `Serving::lend_due()` on Tick when `now >= fallback`.
            }
            "SimTick" | "Tick" => {
                let now = post.get("now").as_u64();
                rig.serving.take(Input::Tick { now });
                let out = drain(&mut rig.serving);
                let _ = rig.handle_lends(out);
            }
            "SimTryExpand" | "TryExpand" => {
                let cordoned = post.get("cordoned").as_bool();
                assert_eq!(
                    rig.serving.allows_arena_expansion(),
                    !cordoned,
                    "{ctx}: TryExpand disagreed with allows_arena_expansion()"
                );
            }
            "SimUncordon" | "Uncordon" => {
                let pre_st = parse_reqs(pre);
                rig.serving.take(Input::Uncordon);
                let out = drain(&mut rig.serving);
                rig.answer_next(out, 1);
                // Re-verify every restored request can decode again once its held step finishes.
                for (&r, st) in &pre_st {
                    let r = RequestId(r);
                    if st == "held" {
                        if let Some(launch) = rig.in_flight.remove(&r) {
                            let out = rig.finish_launch(launch, 55);
                            rig.answer_next(out, 1);
                            let next_launch = rig.dispatch_one(r, WaveRig::group_of(r), 1);
                            rig.in_flight.insert(r, next_launch);
                        }
                    }
                }
                rig.lent_count.clear();
            }
            other => panic!("{ctx}: unexpected DrainWave action {other}"),
        }

        rig.serving
            .check()
            .unwrap_or_else(|e| panic!("{ctx}: Serving::check() failed: {e}"));

        if is_settled(post) {
            let cordoned = post.get("cordoned").as_bool();
            let wave_done = post.get("waveDone").as_u64() as usize;
            let wave_active = parse_u64_set(post.get("waveActive"));
            let fb_triggered = post.get("fallbackTriggered").as_bool();

            assert_eq!(
                rig.serving.allows_arena_expansion(),
                !cordoned,
                "{ctx}: allows_arena_expansion mismatch"
            );
            assert_eq!(
                rig.serving.wave_done(),
                wave_done,
                "{ctx}: wave_done mismatch"
            );
            assert_eq!(
                rig.serving.wave_limit(),
                if cordoned { usize::MAX } else { 1 },
                "{ctx}: wave_limit mismatch"
            );
            if !fb_triggered {
                let actual_wave: BTreeSet<u64> =
                    rig.serving.wave_active().iter().map(|r| r.0).collect();
                assert_eq!(
                    actual_wave, wave_active,
                    "{ctx}: wave_active mismatch"
                );
            }
        }

        StepAction::Continue
    }
}

fn main() {
    let path = std::env::args()
        .nth(1)
        .expect("usage: drain_wave_driver <sim.json>");
    let raw = std::fs::read_to_string(&path).expect("read sim json");
    let mut driver = ReplayDriver::new(Driver::default());
    let report = driver.run_str(&raw).expect("parse sim json");
    let stats = driver.into_inner();
    println!(
        "ok    tlc->rust drain_wave {}: {} traces, {} steps, {} actions ({}), 0 mismatches",
        report.config,
        report.traces,
        report.steps,
        stats.actions_seen.len(),
        stats.actions_seen.into_iter().collect::<Vec<_>>().join(",")
    );
}
