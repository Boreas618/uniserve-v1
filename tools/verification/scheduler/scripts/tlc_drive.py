#!/usr/bin/env python3
"""Bidirectional TLC -> Rust cross-check driver for `Scheduler` and `Executor`.

Generates genuine TLA+ behaviours via `tools/verification/tlc_sim.py`
(`tla2tools.jar -simulate`):
  - `KvScheduler.tla` (`MC_Step`: 25 traces, depth 35; `MC_Starve`: 25 traces, depth 35)
    driven against shipped `uniserve_core::scheduler::Scheduler`
  - `KvExecutor.tla` (`MC_Executor`: 30 traces, depth 40)
    driven against shipped `uniserve_core::scheduler::Executor`

Compiles ONLY `(collections, handles, fault, machine, scheduler)` via
`rustc --edition=2024 -C panic=abort` against cached `vstd`/`verus_builtin`/
`verus_builtin_macros` rlibs (reusing `tools/verification/tlc_drive.py` and
`tools/verification/rust_hazards.py`) so it never blocks on sibling modules.

Checks item-for-item outputs and full projected state at every step.

Usage:
    tlc_drive.py [--seed S] [--deps-dir DIR] [scheduler|executor|all]
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
MODEL_DIR = HERE.parent
VERIF_DIR = MODEL_DIR.parent
REPO = VERIF_DIR.parents[1]

sys.path.insert(0, str(VERIF_DIR))
import rust_hazards  # noqa: E402
import tlc_sim  # noqa: E402


def _load_shared_tlc_drive():
    spec = importlib.util.spec_from_file_location(
        "shared_tlc_drive", VERIF_DIR / "tlc_drive.py"
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["shared_tlc_drive"] = mod
    spec.loader.exec_module(mod)
    return mod


shared_tlc_drive = _load_shared_tlc_drive()

CORE_MODULES = ("collections", "handles", "fault", "machine", "scheduler")

# ---------------------------------------------------------------------------
# Parse config constants (`Stall`, `Order`, `Prompt`, `Total`) from MC_*.{cfg,tla}
# ---------------------------------------------------------------------------


def parse_scheduler_config_meta(config: str) -> dict[str, Any]:
    cfg_text = (MODEL_DIR / "configs" / f"{config}.cfg").read_text()
    tla_text = (MODEL_DIR / "configs" / f"{config}.tla").read_text()

    m_stall = re.search(r"^\s*Stall\s*=\s*(\d+)", cfg_text, re.M)
    if not m_stall:
        raise ValueError(f"Could not find Stall constant in {config}.cfg")
    stall = int(m_stall.group(1))

    m_order = re.search(r"MCOrder\s*==\s*(<<.*?>>)", tla_text)
    if not m_order:
        raise ValueError(f"Could not find MCOrder in {config}.tla")
    order: list[str] = tlc_sim.parse_tla_value(m_order.group(1))

    def parse_req_nat_fn(op_name: str) -> dict[str, int]:
        m = re.search(rf"{op_name}\s*==\s*\[r\s*\\in\s*\{{[^}}]+\}}\s*\|->\s*(.+)\]", tla_text)
        if not m:
            raise ValueError(f"Could not parse {op_name} in {config}.tla")
        expr = m.group(1).strip()
        if expr.isdigit():
            return dict.fromkeys(order, int(expr))
        m_if = re.match(r'IF\s+r\s*=\s*"([^"]+)"\s+THEN\s+(\d+)\s+ELSE\s+(\d+)', expr)
        if m_if:
            target, then_v, else_v = m_if.group(1), int(m_if.group(2)), int(m_if.group(3))
            return {r: (then_v if r == target else else_v) for r in order}
        raise ValueError(f"Unsupported {op_name} expression in {config}.tla: {expr}")

    return {
        "config": config,
        "stall": stall,
        "order": order,
        "prompt": parse_req_nat_fn("MCPrompt"),
        "total": parse_req_nat_fn("MCTotal"),
    }


# ---------------------------------------------------------------------------
# Rust Driver 1: `KvScheduler.tla` (`MC_Step`, `MC_Starve`) -> `Scheduler`
# ---------------------------------------------------------------------------

SCHEDULER_DRIVER_RS = shared_tlc_drive.RUST_JSON_PARSER + r"""
use std::collections::{BTreeMap, BTreeSet};
use uniserve_core::fault::{Fault, GroupId, RequestId};
use uniserve_core::machine::{Machine, drain};
use uniserve_core::scheduler::{Batch, Budget, Input, Output, Scheduler, Work};

#[derive(Clone, Debug, PartialEq, Eq)]
struct SnapReq {
    pending: u32,
    group: Option<GroupId>,
    idle: u32,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct SchedDebugSnap {
    requests: BTreeMap<RequestId, SnapReq>,
    running: Vec<bool>,
}

/// Parses `format!("{sched:?}")` to verify private fields (`idle`, `group`, `running`)
/// alongside every public `Scheduler` getter without modifying `crates/core/src/scheduler.rs`.
fn parse_sched_debug(sched: &Scheduler) -> SchedDebugSnap {
    let s = format!("{sched:?}");
    let req_marker = "requests: [";
    let run_marker = "], running: [";
    let out_marker = "], outputs: ";
    let req_start = s.find(req_marker).expect("requests marker") + req_marker.len();
    let req_end = s[req_start..].find(run_marker).expect("running marker") + req_start;
    let run_start = req_end + run_marker.len();
    let run_end = s[run_start..].find(out_marker).expect("outputs marker") + run_start;

    let req_str = &s[req_start..req_end];
    let run_str = &s[run_start..run_end];

    let running: Vec<bool> = if run_str.trim().is_empty() {
        Vec::new()
    } else {
        run_str
            .split(',')
            .map(|tok| match tok.trim() {
                "true" => true,
                "false" => false,
                other => panic!("unexpected bool in running: {other:?}"),
            })
            .collect()
    };

    let mut requests = BTreeMap::new();
    let mut rest = req_str.trim();
    while !rest.is_empty() {
        rest = rest.trim_start_matches(|c: char| c == ',' || c.is_whitespace());
        if rest.is_empty() {
            break;
        }
        assert!(rest.starts_with('('), "expected '(' in {rest:?}");
        rest = &rest[1..];
        let comma = rest.find(", Request { ").expect("Request prefix");
        let id: RequestId = rest[..comma].trim().parse().expect("request id");
        rest = &rest[comma + ", Request { ".len()..];
        let close = rest.find(" })").expect("Request close");
        let body = &rest[..close];
        rest = &rest[close + " })".len()..];

        let mut pending: Option<u32> = None;
        let mut group: Option<Option<GroupId>> = None;
        let mut idle: Option<u32> = None;
        for part in body.split(", ") {
            let (k, v) = part.split_once(": ").expect("field: val");
            match k {
                "pending" => pending = Some(v.parse().expect("pending u32")),
                "group" => {
                    if v == "None" {
                        group = Some(None);
                    } else if let Some(inner) = v.strip_prefix("Some(").and_then(|x| x.strip_suffix(')')) {
                        group = Some(Some(inner.parse().expect("group u32")));
                    } else {
                        panic!("unexpected group {v:?}");
                    }
                }
                "idle" => idle = Some(v.parse().expect("idle u32")),
                other => panic!("unexpected Request field {other:?}"),
            }
        }
        requests.insert(
            id,
            SnapReq {
                pending: pending.expect("pending"),
                group: group.expect("group"),
                idle: idle.expect("idle"),
            },
        );
    }

    SchedDebugSnap { requests, running }
}

fn tla_str_set(v: &JVal) -> BTreeSet<String> {
    v.as_tla_set().iter().map(|x| x.as_str().to_owned()).collect()
}

fn tla_u32_set(v: &JVal) -> BTreeSet<u32> {
    v.as_tla_set().iter().map(|x| x.as_u64() as u32).collect()
}

fn assert_scheduler_projected_state(
    sched: &Scheduler,
    sched_mode: &str,
    st: &JVal,
    order: &[String],
    req_ids: &BTreeMap<String, RequestId>,
    totals: &BTreeMap<String, u32>,
    ctx: &str,
) {
    sched
        .check_invariants()
        .unwrap_or_else(|e| panic!("{ctx}: check_invariants failed: {e}"));
    assert_eq!(sched.groups(), 1, "{ctx}: groups count");

    let s = st.get("s");
    let x = st.get("x");
    let tla_sched = s.get("sched").as_str();
    assert_eq!(sched_mode, tla_sched, "{ctx}: active schedule mode mismatch");

    let batch = tla_str_set(x.get("batch"));
    assert_eq!(
        sched.is_group_free(0),
        batch.is_empty(),
        "{ctx}: group 0 free mismatch (batch={batch:?})"
    );

    let snap = parse_sched_debug(sched);
    assert_eq!(snap.running, vec![!batch.is_empty()], "{ctx}: running bitmap mismatch");

    for r_name in order {
        let r_id = req_ids[r_name];
        let total = totals[r_name];
        let r_st = s.get("st").tla_fn_get(r_name).as_str();
        let r_comp = s.get("comp").tla_fn_get(r_name).as_u64() as u32;
        let r_shr = s.get("shr").tla_fn_get(r_name).as_u64() as u32;
        let r_infl = s.get("infl").tla_fn_get(r_name).as_bool();
        let r_know = tla_u32_set(s.get("know").tla_fn_get(r_name));
        let r_idle = s.get("idle").tla_fn_get(r_name).as_u64() as u32;

        if r_st == "run" {
            let snap_r = snap
                .requests
                .get(&r_id)
                .unwrap_or_else(|| panic!("{ctx}: running request {r_name} missing in Scheduler"));
            let exp_rem = total - r_comp;
            if r_infl {
                assert!(batch.contains(r_name), "{ctx}: infl request {r_name} not in x.batch");
                assert_eq!(snap_r.group, Some(0), "{ctx}: infl request {r_name} group");
                assert!(!sched.is_ready(r_id), "{ctx}: infl request {r_name} must not be ready");
                assert_eq!(sched.pending(r_id), Some(exp_rem), "{ctx}: infl pending[{r_name}]");
            } else {
                assert_eq!(snap_r.group, None, "{ctx}: idle request {r_name} group");
                let block_ready = r_comp < total && r_know.contains(&r_comp) && r_comp >= r_shr;
                let exp_pending = if block_ready { exp_rem } else { 0 };
                assert_eq!(
                    sched.pending(r_id),
                    Some(exp_pending),
                    "{ctx}: idle pending[{r_name}] (comp={r_comp}, know={r_know:?}, shr={r_shr})"
                );
                assert_eq!(
                    sched.is_ready(r_id),
                    block_ready,
                    "{ctx}: is_ready[{r_name}]"
                );
            }
            if tla_sched == "custom" {
                assert_eq!(
                    snap_r.idle, r_idle,
                    "{ctx}: watchdog idle counter mismatch for {r_name}"
                );
            }
        } else if r_st == "drop" {
            // Preempted while in flight; still occupying group 0 until ApplyOutputs finishes.
            let snap_r = snap
                .requests
                .get(&r_id)
                .unwrap_or_else(|| panic!("{ctx}: drop request {r_name} missing"));
            assert_eq!(snap_r.group, Some(0), "{ctx}: drop request group");
        } else {
            assert_eq!(
                sched.pending(r_id),
                None,
                "{ctx}: non-running request {r_name} (st={r_st}) present in Scheduler"
            );
            assert!(!sched.is_ready(r_id), "{ctx}: non-running request ready");
            assert!(!snap.requests.contains_key(&r_id));
        }
    }
}

fn main() {
    let path = std::env::args().nth(1).expect("JSON path");
    let raw = std::fs::read_to_string(&path).expect("read JSON");
    let root = JParser::new(&raw).parse();
    let cfg_name = root.get("config").as_str();
    let stall = root.get("stall").as_u64() as u32;
    let order: Vec<String> = root
        .get("order")
        .as_arr()
        .iter()
        .map(|v| v.as_str().to_owned())
        .collect();
    let mut req_ids: BTreeMap<String, RequestId> = BTreeMap::new();
    for (idx, name) in order.iter().enumerate() {
        req_ids.insert(name.clone(), (idx + 1) as RequestId);
    }
    let mut totals: BTreeMap<String, u32> = BTreeMap::new();
    for r_name in &order {
        totals.insert(
            r_name.clone(),
            root.get("total").get(r_name).as_u64() as u32,
        );
    }

    let traces = root.get("traces").as_arr();
    let mut total_steps = 0usize;
    let mut actions_seen: BTreeSet<String> = BTreeSet::new();
    let mut launches = 0usize;
    let mut ended_count = 0usize;
    let mut refused_count = 0usize;
    let mut stalled_count = 0usize;

    for (ti, tr) in traces.iter().enumerate() {
        let steps = tr.as_arr();
        let budget = Budget {
            tokens: order.len() as u32,
            requests: order.len() as u32,
        };
        let mut sched = Scheduler::new(1, budget, stall);
        let mut sched_mode = "custom".to_owned();

        assert_scheduler_projected_state(
            &sched,
            &sched_mode,
            steps[0].get("state"),
            &order,
            &req_ids,
            &totals,
            &format!("{cfg_name} trace#{ti} Init"),
        );

        for si in 1..steps.len() {
            let prev_st = steps[si - 1].get("state");
            let post_st = steps[si].get("state");
            let act = steps[si].get("action").as_str();
            let ctx = format!("{cfg_name} trace#{ti} step#{si} {act}");
            actions_seen.insert(act.to_owned());
            total_steps += 1;

            match act {
                "Step" => {
                    let prev_s = prev_st.get("s");
                    let prev_x = prev_st.get("x");
                    let post_s = post_st.get("s");
                    let post_x = post_st.get("x");
                    let post_h = post_st.get("h");

                    // 1. ApplyOutputs: if previous batch had finished on device, feed `Finished { group: 0 }`.
                    let prev_finished = prev_x.get("finished").as_bool();
                    let prev_batch = tla_str_set(prev_x.get("batch"));
                    if prev_finished {
                        let mut exp_ended: Vec<Output> = Vec::new();
                        let mut to_drop: Vec<RequestId> = Vec::new();
                        for r_name in &order {
                            if !prev_batch.contains(r_name) {
                                continue;
                            }
                            let r_id = req_ids[r_name];
                            let p_st = prev_s.get("st").tla_fn_get(r_name).as_str();
                            let p_comp = prev_s.get("comp").tla_fn_get(r_name).as_u64() as u32;
                            if p_st == "drop" {
                                to_drop.push(r_id);
                            } else if p_comp == totals[r_name] {
                                exp_ended.push(Output::Ended(r_id));
                                ended_count += 1;
                            }
                        }
                        sched.take(Input::Finished { group: 0 });
                        let got_fin = drain(&mut sched);
                        assert_eq!(got_fin, exp_ended, "{ctx}: Finished outputs mismatch");
                        assert!(sched.is_group_free(0), "{ctx}: group 0 must be free after Finished");
                        for r_id in to_drop {
                            sched.take(Input::Dropped { request: r_id });
                            assert!(drain(&mut sched).is_empty());
                        }
                    }

                    // Reconstruct exact `rows` launched in this `Step` from `x.launched` and `x.batch`.
                    let prev_launched = prev_x.get("launched").as_u64();
                    let post_launched = post_x.get("launched").as_u64();
                    let rows: BTreeSet<String> = if post_launched > prev_launched {
                        assert_eq!(post_launched, prev_launched + 1, "{ctx}: launched + 1");
                        tla_str_set(post_x.get("batch"))
                    } else {
                        BTreeSet::new()
                    };

                    // 2. ApplyAnswers + Start: synchronize arrivals, drops, and ready-block demands at `s4`.
                    let mut s4_ready: BTreeMap<RequestId, bool> = BTreeMap::new();
                    for r_name in &order {
                        let r_id = req_ids[r_name];
                        let p_st = prev_s.get("st").tla_fn_get(r_name).as_str();
                        let q_st = post_s.get("st").tla_fn_get(r_name).as_str();
                        if q_st == "run" {
                            let post_comp = post_s.get("comp").tla_fn_get(r_name).as_u64() as u32;
                            let post_shr = post_s.get("shr").tla_fn_get(r_name).as_u64() as u32;
                            let post_know = tla_u32_set(post_s.get("know").tla_fn_get(r_name));
                            let in_rows = rows.contains(r_name);
                            let s4_comp = if in_rows { post_comp - 1 } else { post_comp };
                            let s4_infl = if prev_finished || p_st != "run" {
                                false
                            } else {
                                prev_s.get("infl").tla_fn_get(r_name).as_bool()
                            };
                            let block_ready = s4_comp < totals[r_name]
                                && post_know.contains(&s4_comp)
                                && s4_comp >= post_shr;
                            let s4_demand = if block_ready { totals[r_name] - s4_comp } else { 0 };
                            if sched.pending(r_id).is_none() {
                                sched.take(Input::Arrived {
                                    request: r_id,
                                    pending: s4_demand,
                                });
                                assert!(drain(&mut sched).is_empty(), "{ctx}: Arrived output");
                            } else if !s4_infl {
                                sched.take(Input::Demand {
                                    request: r_id,
                                    pending: s4_demand,
                                });
                                assert!(drain(&mut sched).is_empty(), "{ctx}: Demand output");
                            }
                            let is_rdy = !s4_infl && block_ready;
                            assert_eq!(sched.is_ready(r_id), is_rdy, "{ctx}: s4 is_ready[{r_name}]");
                            s4_ready.insert(r_id, is_rdy);
                        } else if sched.pending(r_id).is_some() && q_st != "drop" {
                            // Preempted idle request returning to `wait`.
                            sched.take(Input::Dropped { request: r_id });
                            assert!(drain(&mut sched).is_empty(), "{ctx}: Dropped output");
                        }
                    }

                    // 3. Picked(batches): construct chosen batch and check item-for-item outputs.
                    let mut work = Vec::new();
                    for r_name in &order {
                        if rows.contains(r_name) {
                            work.push(Work {
                                request: req_ids[r_name],
                                tokens: 1,
                            });
                        }
                    }
                    let batches = if work.is_empty() {
                        Vec::new()
                    } else {
                        vec![Batch { group: 0, work }]
                    };

                    let was_custom = prev_s.get("sched").as_str() == "custom";
                    let tla_stalled = was_custom
                        && post_s.get("sched").as_str() == "arrival"
                        && post_h.get("fault").as_str() == "stalled";

                    // Precompute expected Fault::Stalled (smallest ready skipped RequestId with idle+1 > stall).
                    let mut exp_stalled_fault: Option<Fault> = None;
                    if was_custom && sched.is_group_free(0) {
                        for r_name in &order {
                            let r_id = req_ids[r_name];
                            if s4_ready.get(&r_id).copied().unwrap_or(false) && !rows.contains(r_name) {
                                let prev_idle = prev_s.get("idle").tla_fn_get(r_name).as_u64() as u32;
                                let next_idle = prev_idle.saturating_add(1);
                                if next_idle > stall && exp_stalled_fault.is_none() {
                                    exp_stalled_fault = Some(Fault::Stalled {
                                        request: r_id,
                                        steps: next_idle,
                                    });
                                }
                            }
                        }
                    }
                    if was_custom {
                        assert_eq!(
                            exp_stalled_fault.is_some(),
                            tla_stalled,
                            "{ctx}: stall watchdog trigger mismatch with TLA+"
                        );
                    }

                    sched.take(Input::Picked(batches.clone()));
                    let got_outs = drain(&mut sched);

                    let mut exp_launches: Vec<Output> = Vec::new();
                    if !batches.is_empty() {
                        exp_launches.push(Output::Launch(batches[0].clone()));
                        launches += 1;
                    }

                    if was_custom {
                        let mut exp_outs: Vec<Output> = Vec::new();
                        if let Some(f) = exp_stalled_fault {
                            exp_outs.push(Output::Fault(f));
                            sched_mode = "arrival".to_owned();
                            stalled_count += 1;
                        }
                        exp_outs.extend(exp_launches);
                        assert_eq!(got_outs, exp_outs, "{ctx}: custom Picked outputs mismatch");
                    } else {
                        // Already running built-in fallback `arrival`: verify ZERO validation faults
                        // and exact Launch outputs. (Once unregistered, `arrival` is not further
                        // unregistered by the custom-schedule watchdog.)
                        let mut non_stall_outs = Vec::new();
                        for o in got_outs {
                            match o {
                                Output::Fault(Fault::Stalled { .. }) => {}
                                other => non_stall_outs.push(other),
                            }
                        }
                        assert_eq!(
                            non_stall_outs, exp_launches,
                            "{ctx}: arrival Picked outputs mismatch"
                        );
                    }
                }
                "PickRefused" => {
                    assert_eq!(sched_mode, "custom", "{ctx}: PickRefused requires custom schedule");
                    let before = sched.clone();
                    // Construct a state-grounded illegal answer matching `~Check(s, x, ans)`.
                    let (bad_batches, exp_fault) = if !sched.is_group_free(0) {
                        (
                            vec![Batch {
                                group: 0,
                                work: vec![Work {
                                    request: req_ids[&order[0]],
                                    tokens: 1,
                                }],
                            }],
                            Fault::NoGroup(0),
                        )
                    } else if let Some(&zero_id) = order
                        .iter()
                        .map(|n| &req_ids[n])
                        .find(|&&id| sched.pending(id) == Some(0))
                    {
                        (
                            vec![Batch {
                                group: 0,
                                work: vec![Work {
                                    request: zero_id,
                                    tokens: 1,
                                }],
                            }],
                            Fault::BeyondPending {
                                request: zero_id,
                                tokens: 1,
                                pending: 0,
                            },
                        )
                    } else {
                        (
                            vec![Batch {
                                group: 0,
                                work: vec![Work {
                                    request: 99,
                                    tokens: 1,
                                }],
                            }],
                            Fault::NoRequest(99),
                        )
                    };

                    sched.take(Input::Picked(bad_batches));
                    let got = drain(&mut sched);
                    assert_eq!(got, vec![Output::Fault(exp_fault)], "{ctx}: PickRefused output");
                    assert_eq!(sched, before, "{ctx}: PickRefused mutated Scheduler state");
                    // Unregister faulty custom schedule -> fallback to built-in `arrival`.
                    sched_mode = "arrival".to_owned();
                    refused_count += 1;
                }
                // Buffer-pool / device / stamping / environment actions leave `Scheduler`'s
                // projected state unchanged (Finish sets `x.finished`, consumed by next Step).
                "PoolTake" | "PoolDue" | "Finish" | "Stamp" | "OtherCache" | "OtherPin"
                | "OtherUnpin" | "OtherEvict" | "OtherTake" | "OtherGive" | "HostEvict" => {}
                other => panic!("{ctx}: unhandled KvScheduler action {other:?}"),
            }

            assert_scheduler_projected_state(
                &sched,
                &sched_mode,
                post_st,
                &order,
                &req_ids,
                &totals,
                &ctx,
            );
        }
    }

    println!(
        "ok    tlc->rust scheduler {cfg_name}: {} traces, {} steps, {} launches, {} ended, {} refused, {} stalled, {} actions ({}), 0 mismatches",
        traces.len(),
        total_steps,
        launches,
        ended_count,
        refused_count,
        stalled_count,
        actions_seen.len(),
        actions_seen.into_iter().collect::<Vec<_>>().join(",")
    );
}
"""

# ---------------------------------------------------------------------------
# Rust Driver 2: `KvExecutor.tla` (`MC_Executor`) -> `Executor`
# ---------------------------------------------------------------------------

EXECUTOR_DRIVER_RS = shared_tlc_drive.RUST_JSON_PARSER + r"""
use std::collections::{BTreeMap, BTreeSet};
use uniserve_core::machine::{Machine, drain};
use uniserve_core::scheduler::{
    BatchSeq, Executor, ExecutorInput, ExecutorOutput, Position, StampId, Unit,
};

#[derive(Clone, Debug, PartialEq, Eq)]
struct RankSnap {
    at: usize,
    table: Vec<(Position, Unit)>,
    launched: BatchSeq,
    running: Vec<(BatchSeq, Vec<(Position, Unit)>)>,
    done: BatchSeq,
    ended: BatchSeq,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct StampSnap {
    id: StampId,
    position: Position,
    unit: Unit,
    rank_stamps: Vec<Option<BatchSeq>>,
    collected: usize,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct ExecDebugSnap {
    jobs_len: usize,
    nbatch: BatchSeq,
    ranks: Vec<RankSnap>,
    stamps: Vec<StampSnap>,
    word: BatchSeq,
}

/// Minimal recursive parser for `format!("{exec:?}")` so we verify every rank table,
/// running stream queue (including read snapshots), pending stamp table, and word
/// against `KvExecutor.tla` without altering `crates/core/src/scheduler.rs`.
struct Dbg<'a> {
    b: &'a [u8],
    i: usize,
}

impl<'a> Dbg<'a> {
    fn new(s: &'a str) -> Self {
        Self { b: s.as_bytes(), i: 0 }
    }
    fn ws(&mut self) {
        while self.i < self.b.len() && self.b[self.i].is_ascii_whitespace() {
            self.i += 1;
        }
    }
    fn peek(&mut self) -> Option<u8> {
        self.ws();
        self.b.get(self.i).copied()
    }
    fn eat(&mut self, lit: &str) {
        self.ws();
        assert!(
            self.b[self.i..].starts_with(lit.as_bytes()),
            "expected {lit:?} at {:?}",
            std::str::from_utf8(&self.b[self.i..self.b.len().min(self.i + 40)]).unwrap()
        );
        self.i += lit.len();
    }
    fn try_eat(&mut self, lit: &str) -> bool {
        self.ws();
        if self.b[self.i..].starts_with(lit.as_bytes()) {
            self.i += lit.len();
            true
        } else {
            false
        }
    }
    fn u64(&mut self) -> u64 {
        self.ws();
        let start = self.i;
        while self.i < self.b.len() && self.b[self.i].is_ascii_digit() {
            self.i += 1;
        }
        std::str::from_utf8(&self.b[start..self.i]).unwrap().parse().unwrap()
    }
    fn skip_balanced(&mut self, open: u8, close: u8) {
        self.ws();
        assert_eq!(self.b[self.i], open);
        let mut depth = 0usize;
        while self.i < self.b.len() {
            let c = self.b[self.i];
            self.i += 1;
            if c == open {
                depth += 1;
            } else if c == close {
                depth -= 1;
                if depth == 0 {
                    return;
                }
            }
        }
        panic!("unterminated balanced block");
    }
    fn parse_table(&mut self) -> Vec<(Position, Unit)> {
        self.eat("[");
        let mut out = Vec::new();
        if self.try_eat("]") {
            return out;
        }
        loop {
            self.eat("(");
            let p = self.u64() as Position;
            self.eat(",");
            let u = self.u64() as Unit;
            self.eat(")");
            out.push((p, u));
            if self.try_eat(",") {
                continue;
            }
            self.eat("]");
            return out;
        }
    }
    fn parse_running_queue(&mut self) -> Vec<(BatchSeq, Vec<(Position, Unit)>)> {
        self.eat("RunningQueue { slots: [");
        let mut slots: Vec<Option<(BatchSeq, Vec<(Position, Unit)>)>> = Vec::new();
        if !self.try_eat("]") {
            loop {
                if self.try_eat("None") {
                    slots.push(None);
                } else {
                    self.eat("Some((");
                    let seq = self.u64();
                    self.eat(",");
                    let tbl = self.parse_table();
                    self.eat("))");
                    slots.push(Some((seq, tbl)));
                }
                if self.try_eat(",") {
                    continue;
                }
                self.eat("]");
                break;
            }
        }
        self.eat(", head: ");
        let head = self.u64() as usize;
        self.eat("}");
        slots[head..]
            .iter()
            .map(|opt| opt.clone().expect("active slot must be Some"))
            .collect()
    }
    fn parse_rank(&mut self) -> RankSnap {
        self.eat("RankState { at: ");
        let at = self.u64() as usize;
        self.eat(", table: ");
        let table = self.parse_table();
        self.eat(", launched: ");
        let launched = self.u64();
        self.eat(", running: ");
        let running = self.parse_running_queue();
        self.eat(", done: ");
        let done = self.u64();
        self.eat(", ended: ");
        let ended = self.u64();
        self.eat("}");
        RankSnap { at, table, launched, running, done, ended }
    }
    fn parse_stamp(&mut self) -> StampSnap {
        self.eat("StampEntry { id: ");
        let id = self.u64();
        self.eat(", position: ");
        let position = self.u64() as Position;
        self.eat(", unit: ");
        let unit = self.u64() as Unit;
        self.eat(", rank_stamps: [");
        let mut rank_stamps = Vec::new();
        if !self.try_eat("]") {
            loop {
                if self.try_eat("None") {
                    rank_stamps.push(None);
                } else {
                    self.eat("Some(");
                    let v = self.u64();
                    self.eat(")");
                    rank_stamps.push(Some(v));
                }
                if self.try_eat(",") {
                    continue;
                }
                self.eat("]");
                break;
            }
        }
        self.eat(", collected: ");
        let collected = self.u64() as usize;
        self.eat("}");
        StampSnap { id, position, unit, rank_stamps, collected }
    }
    fn count_jobs_list(&mut self) -> usize {
        self.eat("[");
        if self.try_eat("]") {
            return 0;
        }
        let mut count = 0usize;
        loop {
            // Each job is `Map { ... }`, `Stamp { ... }`, or `Batch { ... }`.
            while let Some(c) = self.peek() {
                if c == b'{' {
                    self.skip_balanced(b'{', b'}');
                    break;
                }
                self.i += 1;
            }
            count += 1;
            if self.try_eat(",") {
                continue;
            }
            self.eat("]");
            return count;
        }
    }
}

fn parse_exec_debug(exec: &Executor) -> ExecDebugSnap {
    let raw = format!("{exec:?}");
    let mut d = Dbg::new(&raw);
    d.eat("Executor { jobs: ");
    let jobs_len = d.count_jobs_list();
    d.eat(", nbatch: ");
    let nbatch = d.u64();
    d.eat(", next_stamp_id: ");
    let _next_stamp_id = d.u64();
    d.eat(", ranks: [");
    let mut ranks = Vec::new();
    if !d.try_eat("]") {
        loop {
            ranks.push(d.parse_rank());
            if d.try_eat(",") {
                continue;
            }
            d.eat("]");
            break;
        }
    }
    d.eat(", stamps: [");
    let mut stamps = Vec::new();
    if !d.try_eat("]") {
        loop {
            stamps.push(d.parse_stamp());
            if d.try_eat(",") {
                continue;
            }
            d.eat("]");
            break;
        }
    }
    d.eat(", word: ");
    let word = d.u64();
    ExecDebugSnap { jobs_len, nbatch, ranks, stamps, word }
}

fn assert_executor_matches_tla(
    exec: &Executor,
    st: &JVal,
    rank_names: &[String],
    pos_names: &[String],
    pos_ids: &BTreeMap<String, Position>,
    unit_ids: &BTreeMap<String, Unit>,
    submitted: &BTreeMap<StampId, (Position, Unit, BatchSeq)>,
    ctx: &str,
) {
    exec.check()
        .unwrap_or_else(|e| panic!("{ctx}: Executor::check failed: {e}"));
    assert_eq!(exec.rank_count(), rank_names.len() as u32, "{ctx}: rank_count");
    assert_eq!(exec.completed_word(), st.get("word").as_u64(), "{ctx}: word");
    assert_eq!(exec.last_batch(), st.get("nbatch").as_u64(), "{ctx}: nbatch");

    let snap = parse_exec_debug(exec);
    assert_eq!(snap.jobs_len, st.get("jobs").as_arr().len(), "{ctx}: jobs len");
    assert_eq!(snap.nbatch, st.get("nbatch").as_u64(), "{ctx}: snap nbatch");
    assert_eq!(snap.word, st.get("word").as_u64(), "{ctx}: snap word");
    assert_eq!(snap.ranks.len(), rank_names.len(), "{ctx}: ranks len");

    for (ri, r_name) in rank_names.iter().enumerate() {
        let rk = &snap.ranks[ri];
        assert_eq!(rk.at, st.get("at").tla_fn_get(r_name).as_usize(), "{ctx}: at[{r_name}]");
        assert_eq!(rk.launched, st.get("launched").tla_fn_get(r_name).as_u64(), "{ctx}: launched[{r_name}]");
        assert_eq!(rk.done, st.get("done").tla_fn_get(r_name).as_u64(), "{ctx}: done[{r_name}]");
        assert_eq!(rk.ended, st.get("ended").tla_fn_get(r_name).as_u64(), "{ctx}: ended[{r_name}]");

        // Compare rank's device block table (`tbl[r]`).
        let tla_tbl = st.get("tbl").tla_fn_get(r_name);
        let mut exp_tbl: Vec<(Position, Unit)> = Vec::new();
        for p_name in pos_names {
            let u_str = tla_tbl.tla_fn_get(p_name).as_str();
            if u_str != "none" {
                exp_tbl.push((pos_ids[p_name], unit_ids[u_str]));
            }
        }
        exp_tbl.sort();
        assert_eq!(rk.table, exp_tbl, "{ctx}: tbl[{r_name}]");

        // Compare rank's running stream queue (`running[r]`) including every read entry.
        let mut exp_running: Vec<(BatchSeq, Vec<(Position, Unit)>)> = Vec::new();
        for b in st.get("running").tla_fn_get(r_name).as_tla_set() {
            let n = b.get("n").as_u64();
            let mut reads: Vec<(Position, Unit)> = b
                .get("reads")
                .as_tla_set()
                .iter()
                .map(|pair| {
                    let arr = pair.as_arr();
                    (pos_ids[arr[0].as_str()], unit_ids[arr[1].as_str()])
                })
                .collect();
            reads.sort();
            exp_running.push((n, reads));
        }
        exp_running.sort_by_key(|(n, _)| *n);
        assert_eq!(rk.running, exp_running, "{ctx}: running[{r_name}]");
    }

    // Compare pending stamp collection (`stamps`) and completed stamps (`submitted`).
    let tla_stamps = st.get("stamps").as_arr();
    let tla_jobs = st.get("jobs").as_arr();
    let mut job_by_stamp_id: BTreeMap<StampId, (Position, Unit)> = BTreeMap::new();
    for j in tla_jobs {
        if j.get("k").as_str() == "stamp" {
            job_by_stamp_id.insert(
                j.get("id").as_u64(),
                (pos_ids[j.get("p").as_str()], unit_ids[j.get("u").as_str()]),
            );
        }
    }

    let mut snap_stamps_by_id: BTreeMap<StampId, &StampSnap> = BTreeMap::new();
    for s in &snap.stamps {
        snap_stamps_by_id.insert(s.id, s);
    }

    let mut expected_pending_ids: BTreeSet<StampId> = BTreeSet::new();
    for (idx, st_fn) in tla_stamps.iter().enumerate() {
        let id = (idx + 1) as StampId;
        let (exp_p, exp_u) = job_by_stamp_id[&id];
        let mut exp_rs: Vec<Option<BatchSeq>> = Vec::new();
        let mut collected = 0usize;
        let mut max_s: BatchSeq = 0;
        for r_name in rank_names {
            let v = st_fn.tla_fn_get(r_name).as_i64();
            if v < 0 {
                exp_rs.push(None);
            } else {
                let u = v as BatchSeq;
                exp_rs.push(Some(u));
                collected += 1;
                if u > max_s {
                    max_s = u;
                }
            }
        }
        if collected < rank_names.len() {
            expected_pending_ids.insert(id);
            let got_s = snap_stamps_by_id
                .get(&id)
                .unwrap_or_else(|| panic!("{ctx}: missing pending stamp id={id}"));
            assert_eq!(got_s.position, exp_p, "{ctx}: stamp[{id}].position");
            assert_eq!(got_s.unit, exp_u, "{ctx}: stamp[{id}].unit");
            assert_eq!(got_s.rank_stamps, exp_rs, "{ctx}: stamp[{id}].rank_stamps");
            assert_eq!(got_s.collected, collected, "{ctx}: stamp[{id}].collected");
        } else {
            assert!(
                !snap_stamps_by_id.contains_key(&id),
                "{ctx}: fully stamped id={id} should have been submitted & removed"
            );
            assert_eq!(
                submitted.get(&id),
                Some(&(exp_p, exp_u, max_s)),
                "{ctx}: submitted stamp[{id}] mismatch"
            );
        }
    }
    assert_eq!(
        snap_stamps_by_id.keys().copied().collect::<BTreeSet<_>>(),
        expected_pending_ids,
        "{ctx}: pending stamp id set mismatch"
    );
}

fn main() {
    let path = std::env::args().nth(1).expect("JSON path");
    let raw = std::fs::read_to_string(&path).expect("read JSON");
    let root = JParser::new(&raw).parse();
    let cfg_name = root.get("config").as_str();
    let traces = root.get("traces").as_arr();

    let mut total_steps = 0usize;
    let mut actions_seen: BTreeSet<String> = BTreeSet::new();
    let mut stamped_outs = 0usize;
    let mut word_outs = 0usize;

    for (ti, tr) in traces.iter().enumerate() {
        let steps = tr.as_arr();
        let init_st = steps[0].get("state");

        let mut rank_names: Vec<String> = init_st
            .get("at")
            .as_tla_fn()
            .into_iter()
            .map(|(k, _)| k)
            .collect();
        rank_names.sort();
        let rank_ids: BTreeMap<String, u32> = rank_names
            .iter()
            .enumerate()
            .map(|(i, s)| (s.clone(), i as u32))
            .collect();

        let mut pos_names: Vec<String> = init_st
            .get("owner")
            .as_tla_fn()
            .into_iter()
            .map(|(k, _)| k)
            .collect();
        pos_names.sort();
        let pos_ids: BTreeMap<String, Position> = pos_names
            .iter()
            .enumerate()
            .map(|(i, s)| (s.clone(), i as Position))
            .collect();

        let mut unit_names: Vec<String> = init_st
            .get("free")
            .as_tla_set()
            .iter()
            .map(|v| v.as_str().to_owned())
            .collect();
        unit_names.sort();
        let unit_ids: BTreeMap<String, Unit> = unit_names
            .iter()
            .enumerate()
            .map(|(i, s)| (s.clone(), (i + 1) as Unit))
            .collect();

        let mut exec = Executor::new(rank_names.len() as u32);
        let mut submitted: BTreeMap<StampId, (Position, Unit, BatchSeq)> = BTreeMap::new();

        assert_executor_matches_tla(
            &exec,
            init_st,
            &rank_names,
            &pos_names,
            &pos_ids,
            &unit_ids,
            &submitted,
            &format!("{cfg_name} trace#{ti} Init"),
        );

        for si in 1..steps.len() {
            let prev_st = steps[si - 1].get("state");
            let post_st = steps[si].get("state");
            let act = steps[si].get("action").as_str();
            let args = steps[si].get("args").as_arr();
            let ctx = format!("{cfg_name} trace#{ti} step#{si} {act}");
            actions_seen.insert(act.to_owned());
            total_steps += 1;

            match act {
                "Allocate" => {
                    let p = pos_ids[args[0].as_str()];
                    let u = unit_ids[args[1].as_str()];
                    exec.take(ExecutorInput::Map { position: p, unit: u });
                    assert_eq!(drain(&mut exec), vec![], "{ctx}: Allocate output");
                }
                "Release" => {
                    let p_name = args[0].as_str();
                    let u_name = prev_st.get("owner").tla_fn_get(p_name).as_str();
                    let p = pos_ids[p_name];
                    let u = unit_ids[u_name];
                    exec.take(ExecutorInput::Release { position: p, unit: u });
                    assert_eq!(drain(&mut exec), vec![], "{ctx}: Release output");
                }
                "Batch" => {
                    exec.take(ExecutorInput::HandBatch);
                    assert_eq!(drain(&mut exec), vec![], "{ctx}: Batch output");
                }
                "Step" => {
                    let r_name = args[0].as_str();
                    let r = rank_ids[r_name];
                    let prev_at = prev_st.get("at").tla_fn_get(r_name).as_usize();
                    let job = &prev_st.get("jobs").as_arr()[prev_at];
                    exec.take(ExecutorInput::RankStep { rank: r });
                    let got = drain(&mut exec);

                    if job.get("k").as_str() == "stamp" {
                        let id = job.get("id").as_u64();
                        let st_fn = &post_st.get("stamps").as_arr()[(id - 1) as usize];
                        let mut all_done = true;
                        let mut max_s: BatchSeq = 0;
                        for rn in &rank_names {
                            let v = st_fn.tla_fn_get(rn).as_i64();
                            if v < 0 {
                                all_done = false;
                            } else if (v as BatchSeq) > max_s {
                                max_s = v as BatchSeq;
                            }
                        }
                        if all_done {
                            let p = pos_ids[job.get("p").as_str()];
                            let u = unit_ids[job.get("u").as_str()];
                            assert_eq!(
                                got,
                                vec![ExecutorOutput::SubmitStamped {
                                    id,
                                    position: p,
                                    unit: u,
                                    stamp: max_s,
                                }],
                                "{ctx}: final rank stamp must emit SubmitStamped"
                            );
                            assert!(submitted.insert(id, (p, u, max_s)).is_none());
                            stamped_outs += 1;
                        } else {
                            assert_eq!(got, vec![], "{ctx}: partial rank stamp output");
                        }
                    } else {
                        assert_eq!(got, vec![], "{ctx}: map/batch Step output");
                    }
                }
                "Submit" => {
                    // TLA+ separates `Submit(i)` from the last rank's `Step(r)`; Rust emits
                    // `SubmitStamped` atomically on the final rank step. Cross-check the exact tuple!
                    let job_idx = args[0].as_usize() - 1;
                    let job = &post_st.get("jobs").as_arr()[job_idx];
                    let id = job.get("id").as_u64();
                    let p = pos_ids[job.get("p").as_str()];
                    let u = unit_ids[job.get("u").as_str()];
                    let st_fn = &post_st.get("stamps").as_arr()[(id - 1) as usize];
                    let exp_s = rank_names
                        .iter()
                        .map(|rn| st_fn.tla_fn_get(rn).as_u64())
                        .max()
                        .unwrap();
                    assert_eq!(
                        submitted.get(&id),
                        Some(&(p, u, exp_s)),
                        "{ctx}: Submit(i) does not match Rust SubmitStamped"
                    );
                }
                "Take" => {
                    // Pool R3 take: verify `completed_word >= q.s` and no running batch accesses `(p, u)`.
                    let q = &args[0];
                    let q_p = pos_ids[q.get("p").as_str()];
                    let q_u = unit_ids[q.get("u").as_str()];
                    let q_s = q.get("s").as_u64();
                    assert!(
                        exec.completed_word() >= q_s,
                        "{ctx}: Take with word {} < stamp {q_s}",
                        exec.completed_word()
                    );
                    let snap = parse_exec_debug(&exec);
                    for rk in &snap.ranks {
                        for (b_seq, reads) in &rk.running {
                            assert!(
                                !reads.contains(&(q_p, q_u)),
                                "{ctx}: running batch {b_seq} still reads freed ({q_p},{q_u})!"
                            );
                        }
                    }
                }
                "Next" => {
                    // TLC labels state-dependent existential disjuncts (`Submit(i)` over `1..Len(jobs)`
                    // and `Take(q)` over `pending`) as `Next` with empty args; decode from state diff.
                    let prev_sent: BTreeSet<u64> = prev_st
                        .get("sent")
                        .as_tla_set()
                        .iter()
                        .map(|v| v.as_u64())
                        .collect();
                    let post_sent: BTreeSet<u64> = post_st
                        .get("sent")
                        .as_tla_set()
                        .iter()
                        .map(|v| v.as_u64())
                        .collect();
                    let prev_pend: BTreeSet<(Position, Unit, BatchSeq)> = prev_st
                        .get("pending")
                        .as_tla_set()
                        .iter()
                        .map(|q| {
                            (
                                pos_ids[q.get("p").as_str()],
                                unit_ids[q.get("u").as_str()],
                                q.get("s").as_u64(),
                            )
                        })
                        .collect();
                    let post_pend: BTreeSet<(Position, Unit, BatchSeq)> = post_st
                        .get("pending")
                        .as_tla_set()
                        .iter()
                        .map(|q| {
                            (
                                pos_ids[q.get("p").as_str()],
                                unit_ids[q.get("u").as_str()],
                                q.get("s").as_u64(),
                            )
                        })
                        .collect();

                    if post_sent.len() == prev_sent.len() + 1 {
                        // `Submit(i)` added one stamp id to `sent` and its `(p, u, s)` to `pending`.
                        actions_seen.remove("Next");
                        actions_seen.insert("Submit".to_owned());
                        let id = *post_sent.difference(&prev_sent).next().unwrap();
                        let added: Vec<_> = post_pend.difference(&prev_pend).copied().collect();
                        assert_eq!(added.len(), 1, "{ctx}: Submit expected 1 new pending item");
                        assert_eq!(
                            submitted.get(&id),
                            Some(&added[0]),
                            "{ctx}: Submit({id}) tuple {:?} does not match Rust SubmitStamped {:?}",
                            added[0],
                            submitted.get(&id)
                        );
                    } else if prev_pend.len() == post_pend.len() + 1 {
                        // `Take(q)` removed one pending release `(p, u, s)` once `word >= s`.
                        actions_seen.remove("Next");
                        actions_seen.insert("Take".to_owned());
                        let (q_p, q_u, q_s) = *prev_pend.difference(&post_pend).next().unwrap();
                        assert!(
                            exec.completed_word() >= q_s,
                            "{ctx}: Take with word {} < stamp {q_s}",
                            exec.completed_word()
                        );
                        let snap = parse_exec_debug(&exec);
                        for rk in &snap.ranks {
                            for (b_seq, reads) in &rk.running {
                                assert!(
                                    !reads.contains(&(q_p, q_u)),
                                    "{ctx}: running batch {b_seq} still reads freed ({q_p},{q_u})!"
                                );
                            }
                        }
                    } else {
                        panic!(
                            "{ctx}: unrecognized Next step (prev_sent={prev_sent:?} post_sent={post_sent:?} prev_pend={prev_pend:?} post_pend={post_pend:?})"
                        );
                    }
                }
                "DeviceEnd" => {
                    let r = rank_ids[args[0].as_str()];
                    exec.take(ExecutorInput::DeviceEnd { rank: r });
                    assert_eq!(drain(&mut exec), vec![], "{ctx}: DeviceEnd output");
                }
                "Report" => {
                    let r = rank_ids[args[0].as_str()];
                    let prev_word = prev_st.get("word").as_u64();
                    let post_word = post_st.get("word").as_u64();
                    exec.take(ExecutorInput::ReportEnded { rank: r });
                    let got = drain(&mut exec);
                    if post_word > prev_word {
                        assert_eq!(
                            got,
                            vec![ExecutorOutput::WordAdvanced { word: post_word }],
                            "{ctx}: WordAdvanced output mismatch"
                        );
                        word_outs += 1;
                    } else {
                        assert_eq!(got, vec![], "{ctx}: non-advancing Report output");
                    }
                }
                other => panic!("{ctx}: unhandled KvExecutor action {other:?}"),
            }

            assert_executor_matches_tla(
                &exec,
                post_st,
                &rank_names,
                &pos_names,
                &pos_ids,
                &unit_ids,
                &submitted,
                &ctx,
            );
        }
    }

    println!(
        "ok    tlc->rust executor {cfg_name}: {} traces, {} steps, {} SubmitStamped, {} WordAdvanced, {} actions ({}), 0 mismatches",
        traces.len(),
        total_steps,
        stamped_outs,
        word_outs,
        actions_seen.len(),
        actions_seen.into_iter().collect::<Vec<_>>().join(",")
    );
}
"""


def run_scheduler_replay(deps_tuple: tuple[Path, Path, Path, Path], seed: int) -> int:
    spec = shared_tlc_drive.ReplaySpec(
        name="scheduler",
        model_dir="tools/verification/scheduler",
        configs=(
            ("MC_Step", 25, 35),
            ("MC_Starve", 25, 35),
        ),
        core_modules=CORE_MODULES,
        core_dirs=(),
        driver_rs=SCHEDULER_DRIVER_RS,
    )
    with tempfile.TemporaryDirectory(prefix="tlc-drive-scheduler-") as tmp:
        tmp_path = Path(tmp)
        drv_bin = shared_tlc_drive.compile_driver(spec, deps_tuple, tmp_path)
        rc = 0
        for idx, (cfg, num, depth) in enumerate(spec.configs):
            meta = parse_scheduler_config_meta(cfg)
            traces = tlc_sim.simulate(
                MODEL_DIR,
                cfg,
                num=num,
                depth=depth,
                seed=seed + idx,
            )
            payload = dict(meta, traces=traces)
            sim_json = tmp_path / f"{cfg}.json"
            sim_json.write_text(json.dumps(payload))
            res = subprocess.run([str(drv_bin), str(sim_json)], capture_output=True, text=True)
            if res.stdout.strip():
                print(res.stdout.strip())
            if res.returncode != 0:
                print(f"FAIL  tlc->rust scheduler {cfg}:\n{res.stderr}", file=sys.stderr)
                rc = 1
        return rc


def run_executor_replay(deps_tuple: tuple[Path, Path, Path, Path], seed: int) -> int:
    spec = shared_tlc_drive.ReplaySpec(
        name="executor",
        model_dir="tools/verification/scheduler",
        configs=(("MC_Executor", 30, 40),),
        core_modules=CORE_MODULES,
        core_dirs=(),
        driver_rs=EXECUTOR_DRIVER_RS,
    )
    with tempfile.TemporaryDirectory(prefix="tlc-drive-executor-") as tmp:
        tmp_path = Path(tmp)
        drv_bin = shared_tlc_drive.compile_driver(spec, deps_tuple, tmp_path)
        rc = 0
        for idx, (cfg, num, depth) in enumerate(spec.configs):
            traces = tlc_sim.simulate(
                MODEL_DIR,
                cfg,
                num=num,
                depth=depth,
                seed=seed + 100 + idx,
            )
            sim_json = tmp_path / f"{cfg}.json"
            sim_json.write_text(json.dumps({"config": cfg, "traces": traces}))
            res = subprocess.run([str(drv_bin), str(sim_json)], capture_output=True, text=True)
            if res.stdout.strip():
                print(res.stdout.strip())
            if res.returncode != 0:
                print(f"FAIL  tlc->rust executor {cfg}:\n{res.stderr}", file=sys.stderr)
                rc = 1
        return rc


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Drive shipped Rust Scheduler & Executor machines from TLC behaviours."
    )
    ap.add_argument(
        "target",
        nargs="?",
        default="all",
        choices=("scheduler", "executor", "all"),
    )
    ap.add_argument("--seed", type=int, default=12345)
    ap.add_argument("--deps-dir", type=Path, default=None)
    args = ap.parse_args()

    deps_tuple = rust_hazards.find_compatible_verus_deps(args.deps_dir)
    rc = 0
    if args.target in ("scheduler", "all"):
        if run_scheduler_replay(deps_tuple, args.seed) != 0:
            rc = 1
    if args.target in ("executor", "all"):
        if run_executor_replay(deps_tuple, args.seed) != 0:
            rc = 1
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
