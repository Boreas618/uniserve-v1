#!/usr/bin/env python3
"""Bidirectional TLC -> Rust cross-check driver for the `convergence` model.

Generates genuine TLC `-simulate` behaviours from:
  - `MC_Generation`     (25 traces, depth 35)
  - `MC_GenerationWake` (20 traces, depth 30)
  - `MC_Epoch`          (25 traces, depth 35)
  - `MC_EpochFaults`    (25 traces, depth 35)
  - `MC_Shared`         (20 traces, depth 35)
  - `MC_Replicas`       (20 traces, depth 35)
  - `MC_Revisions`      (20 traces, depth 30)

Compiles ONLY `collections`, `machine`, and `updater` from the shipped
`crates/core/src/` via `rustc --edition=2024 -C panic=abort` against cached
`vstd`/`verus_builtin`/`verus_builtin_macros` rlibs, drives the real shipped
`uniserve_core::updater::Updater` machine at every `Apply`, `Decide`, `Wake`,
and `RelaunchPrevious` step, and asserts:
  1. Item-for-item identical outputs:
     - Exact `Convergence.tla` `Deliver(env0, out)` agreement on `cmds`, `eng`,
       `pages`, `req`, `served`, and `exits`;
     - Exact `Updater.tla` `Act(pre, input, refuse).out == out` item-for-item
       verification via `steps.py` (`Command`, `Spawn`, `Claim`, `Publish`,
       `KeepWeights`, `Stop`, `Serve`, `AskRoom`);
     - Exact Rust lifecycle outputs (`Adopt`, `StageEntered`, `EpochRecorded`,
       `EpochSwitched`, `EpochCommitted`, `EpochRolledBack`, `UpdateEnded`).
  2. Full post-state agreement of `Updater`'s projected state (`active`, `u`
     with all fields, `records`, `ended`, `unavailable`, `retire`,
     `trial_observing`) with TLC's `d` and `Updater::check().is_ok()`.
  3. Full `MC_Revisions` replay on a real filesystem revision directory
     mirroring `crates/daemon/src/package/revision.rs` + `serve.rs`, asserting
     full post-state agreement on `cur`, `revs`, `ended`, `serves`, `leader`
     and C1 invariants (`CurrentConverged`, `CurrentCommitted`, `ServesCurrent`).
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
MODEL_DIR = HERE.parent
VERIF_DIR = MODEL_DIR.parent
REPO = VERIF_DIR.parents[1]


def _load_module(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


sys.path.insert(0, str(VERIF_DIR))
shared_hazards = _load_module("_shared_rust_hazards", VERIF_DIR / "rust_hazards.py")
shared_drive = _load_module("_shared_tlc_drive", VERIF_DIR / "tlc_drive.py")
tlc_sim = _load_module("_shared_tlc_sim", VERIF_DIR / "tlc_sim.py")
convergence_steps = _load_module("_convergence_steps", HERE / "steps.py")


# Exact `MC_Plan`, `MC_Relaunch`, `MC_Refusals`, `MC_Info`, and `MaxEvents`
# from each `tools/verification/convergence/configs/MC_*.tla` / `.cfg`.
def _node(launch: int, host: int, head: int, layout: str, epoch: int, scopes: list[str]) -> dict[str, Any]:
    return {
        "launch": launch,
        "host": host,
        "head": head,
        "layout": layout,
        "epoch": epoch,
        "scopes": scopes,
    }


CONVERGENCE_CONFIGS: list[dict[str, Any]] = [
    {
        "config": "MC_Generation",
        "num": 25,
        "depth": 35,
        "max_events": 1,
        "info": {
            "1": {"host": 1, "head": 1, "epoch": 1},
            "2": {"host": 2, "head": 1, "epoch": 1},
        },
        "relaunch": {},
        "refusals": [],
        "plan": [
            {
                "n": 1,
                "form": "generation",
                "digest": "target",
                "se": 1,
                "nodes": [
                    _node(1, 1, 1, "A", 1, ["model/0"]),
                    _node(2, 2, 1, "A", 1, ["model/1"]),
                ],
                "tmods": "m2",
                "te": 0,
                "launches": [],
                "keeps": "parked",
                "recompute": False,
                "complete": False,
                "tlayouts": [],
                "bystanders": [],
            }
        ],
    },
    {
        "config": "MC_GenerationWake",
        "num": 20,
        "depth": 30,
        "max_events": 2,
        "info": {
            "1": {"host": 1, "head": 1, "epoch": 1},
            "2": {"host": 2, "head": 1, "epoch": 1},
        },
        "relaunch": {},
        "refusals": [],
        "plan": [
            {
                "n": 1,
                "form": "generation",
                "digest": "target",
                "se": 1,
                "nodes": [
                    _node(1, 1, 1, "A", 1, ["model/0"]),
                    _node(2, 2, 1, "A", 1, ["model/1"]),
                ],
                "tmods": "m2",
                "te": 0,
                "launches": [],
                "keeps": "parked",
                "recompute": False,
                "complete": False,
                "tlayouts": [],
                "bystanders": [],
            }
        ],
    },
    {
        "config": "MC_Epoch",
        "num": 25,
        "depth": 35,
        "max_events": 1,
        "info": {
            "1": {"host": 1, "head": 1, "epoch": 1},
            "9": {"host": 1, "head": 9, "epoch": 2},
            "10": {"host": 2, "head": 9, "epoch": 2},
        },
        "relaunch": {},
        "refusals": [],
        "plan": [
            {
                "n": 1,
                "form": "epoch",
                "digest": "target",
                "se": 1,
                "nodes": [_node(1, 1, 1, "A", 1, ["model/0"])],
                "tmods": "m2",
                "te": 2,
                "launches": [
                    _node(9, 1, 9, "B", 2, ["model/0"]),
                    _node(10, 2, 9, "B", 2, ["model/1"]),
                ],
                "keeps": "parked",
                "recompute": False,
                "complete": False,
                "tlayouts": ["B"],
                "bystanders": [],
            }
        ],
    },
    {
        "config": "MC_EpochFaults",
        "num": 25,
        "depth": 35,
        "max_events": 1,
        "info": {
            "1": {"host": 1, "head": 1, "epoch": 1},
            "9": {"host": 1, "head": 9, "epoch": 2},
            "10": {"host": 2, "head": 9, "epoch": 2},
        },
        "relaunch": {},
        "refusals": [{"k": "claim", "host": 2, "epoch": 2}],
        "plan": [
            {
                "n": 1,
                "form": "epoch",
                "digest": "target",
                "se": 1,
                "nodes": [_node(1, 1, 1, "A", 1, ["model/0"])],
                "tmods": "m2",
                "te": 2,
                "launches": [
                    _node(9, 1, 9, "B", 2, ["model/0"]),
                    _node(10, 2, 9, "B", 2, ["model/1"]),
                ],
                "keeps": "parked",
                "recompute": False,
                "complete": False,
                "tlayouts": ["B"],
                "bystanders": [],
            }
        ],
    },
    {
        "config": "MC_Shared",
        "num": 20,
        "depth": 35,
        "max_events": 1,
        "info": {
            "1": {"host": 1, "head": 1, "epoch": 1},
            "9": {"host": 1, "head": 9, "epoch": 2},
            "21": {"host": 1, "head": 21, "epoch": 1},
        },
        "relaunch": {"1": 21},
        "refusals": [],
        "plan": [
            {
                "n": 1,
                "form": "epoch",
                "digest": "target",
                "se": 1,
                "nodes": [_node(1, 1, 1, "A", 1, ["model/0"])],
                "tmods": "m2",
                "te": 2,
                "launches": [_node(9, 1, 9, "A", 2, ["model/0"])],
                "keeps": "weights",
                "recompute": False,
                "complete": False,
                "tlayouts": ["A"],
                "bystanders": [],
            }
        ],
    },
    {
        "config": "MC_Replicas",
        "num": 20,
        "depth": 35,
        "max_events": 1,
        "info": {
            "1": {"host": 1, "head": 1, "epoch": 1},
            "5": {"host": 2, "head": 5, "epoch": 1},
            "9": {"host": 1, "head": 9, "epoch": 2},
        },
        "relaunch": {},
        "refusals": [],
        "plan": [
            {
                "n": 1,
                "form": "epoch",
                "digest": "target",
                "se": 1,
                "nodes": [_node(1, 1, 1, "A", 1, ["model/0"])],
                "tmods": "m2",
                "te": 2,
                "launches": [_node(9, 1, 9, "B", 2, ["model/0"])],
                "keeps": "parked",
                "recompute": False,
                "complete": False,
                "tlayouts": ["B"],
                "bystanders": [_node(5, 2, 5, "A", 1, ["model/1"])],
            }
        ],
    },
]

REVISIONS_CONFIG = {
    "config": "MC_Revisions",
    "num": 20,
    "depth": 30,
}


CONVERGENCE_DRIVER_RS = shared_drive.RUST_JSON_PARSER + r"""
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::io::Write as _;
use std::path::{Path, PathBuf};

use uniserve_core::machine::Machine;
use uniserve_core::updater::{
    ActiveModel, EffectReply, EngineCommand, EngineEvent, EngineReport, EpochPlan, EpochRecord,
    EpochStatus, Failure, FailureKind, Input, KeepPrevious, Node, Output, Scope, Stage,
    TargetLaunch, UpdateForm, UpdateSpec, Updater,
};

fn fmt_host(h: u64) -> String {
    format!("h{h:04}")
}

/// Extract a TLA+ function keyed by positive integers: TLC prints functions with domain `1..N`
/// (including the empty function `[x \in {} |-> 0]`) as sequences `<<...>>` (`JVal::Arr`), and
/// sparse functions as `(k1 :> v1 @@ k2 :> v2)` (`{"$fn": [...]}`).
fn tla_int_fn(v: &JVal) -> Vec<(u64, &JVal)> {
    if let Some(arr) = v.try_get("$fn") {
        arr.as_arr()
            .iter()
            .map(|pair| {
                let p = pair.as_arr();
                let k = match &p[0] {
                    JVal::Int(n) => *n as u64,
                    JVal::Str(s) => s.parse::<u64>().expect("int fn key"),
                    other => panic!("unexpected int fn key {other:?}"),
                };
                (k, &p[1])
            })
            .collect()
    } else if let JVal::Arr(items) = v {
        items
            .iter()
            .enumerate()
            .map(|(i, item)| ((i + 1) as u64, item))
            .collect()
    } else if let JVal::Obj(entries) = v {
        entries
            .iter()
            .map(|(k, val)| (k.parse::<u64>().expect("obj int key"), val))
            .collect()
    } else {
        panic!("expected TLA int function ($fn/Arr/Obj), got {v:?}")
    }
}

fn tla_int_fn_get<'a>(v: &'a JVal, key: u64) -> &'a JVal {
    for (k, val) in tla_int_fn(v) {
        if k == key {
            return val;
        }
    }
    panic!("missing int key {key} in {v:?}");
}

fn parse_host_num(h: &str) -> u64 {
    h.strip_prefix('h')
        .expect("host prefix h")
        .parse::<u64>()
        .expect("host number")
}

fn parse_scope(s: &str) -> Scope {
    let (group, rank_s) = s.rsplit_once('/').expect("scope group/rank");
    Scope {
        group: group.to_owned(),
        rank: rank_s.parse::<u32>().expect("scope rank"),
    }
}

fn fmt_scope(s: &Scope) -> String {
    format!("{}/{}", s.group, s.rank)
}

fn parse_status(s: &str) -> EpochStatus {
    match s {
        "preparing" => EpochStatus::Preparing,
        "serving" => EpochStatus::Serving,
        "trial" => EpochStatus::Trial,
        "released" => EpochStatus::Released,
        other => panic!("unknown EpochStatus {other:?}"),
    }
}

fn parse_keeps(s: &str) -> KeepPrevious {
    match s {
        "parked" => KeepPrevious::Parked,
        "weights" => KeepPrevious::Weights,
        "host" => KeepPrevious::Host,
        other => panic!("unknown KeepPrevious {other:?}"),
    }
}

fn parse_stage(s: &str) -> Stage {
    match s {
        "preparing" => Stage::Preparing,
        "switching" => Stage::Switching,
        "trial" => Stage::Trial,
        "committed" => Stage::Committed,
        "rolled_back" => Stage::RolledBack,
        "abandoned" => Stage::Abandoned,
        other => panic!("unknown Stage {other:?}"),
    }
}

fn parse_plan_node(v: &JVal) -> Node {
    let scopes: Vec<Scope> = v.get("scopes").as_arr().iter().map(|s| parse_scope(s.as_str())).collect();
    let rank = scopes.first().map_or(0, |s| s.rank);
    Node::new(
        fmt_host(v.get("host").as_u64()),
        rank,
        v.get("launch").as_u64(),
        v.get("head").as_u64(),
        scopes,
        v.get("layout").as_str().to_owned(),
        v.get("epoch").as_u64(),
    )
}

fn parse_plan_launch(v: &JVal) -> TargetLaunch {
    let scopes: Vec<Scope> = v.get("scopes").as_arr().iter().map(|s| parse_scope(s.as_str())).collect();
    let rank = scopes.first().map_or(0, |s| s.rank);
    TargetLaunch {
        host: fmt_host(v.get("host").as_u64()),
        rank,
        launch: v.get("launch").as_u64(),
        head: v.get("head").as_u64(),
        scopes,
        layout: v.get("layout").as_str().to_owned(),
        epoch: v.get("epoch").as_u64(),
    }
}

fn build_spec(plan_v: &JVal) -> UpdateSpec {
    let nodes: Vec<Node> = plan_v.get("nodes").as_arr().iter().map(parse_plan_node).collect();
    let tmods = plan_v.get("tmods").as_str().to_owned();
    let form = match plan_v.get("form").as_str() {
        "generation" => UpdateForm::Generation,
        "epoch" => {
            let launches = plan_v
                .get("launches")
                .as_arr()
                .iter()
                .map(parse_plan_launch)
                .collect();
            let target_layouts = plan_v
                .get("tlayouts")
                .as_arr()
                .iter()
                .map(|s| s.as_str().to_owned())
                .collect();
            let bystanders = plan_v
                .get("bystanders")
                .as_arr()
                .iter()
                .map(parse_plan_node)
                .collect();
            UpdateForm::Epoch(Box::new(EpochPlan {
                epoch: plan_v.get("te").as_u64(),
                modules: tmods.clone(),
                launches,
                keeps: parse_keeps(plan_v.get("keeps").as_str()),
                recompute: plan_v.get("recompute").as_bool(),
                drain_ms: 1000,
                complete: plan_v.get("complete").as_bool(),
                target_layouts,
                retire: Vec::new(),
                bystanders,
            }))
        }
        other => panic!("unknown plan form {other:?}"),
    };
    UpdateSpec {
        number: plan_v.get("n").as_u64(),
        digest: plan_v.get("digest").as_str().to_owned(),
        serving_epoch: plan_v.get("se").as_u64(),
        group: "engine".to_owned(),
        target_modules: tmods,
        has_package_source: false,
        nodes,
        trial_ns: 3_600_000_000_000,
        form,
    }
}

fn parse_event(v: &JVal) -> EngineEvent {
    let host = fmt_host(v.get("host").as_u64());
    let launch = v.get("launch").as_u64();
    match v.get("k").as_str() {
        "hello" => EngineEvent::Hello {
            host,
            launch,
            build: v.get("build").as_str().to_owned(),
        },
        "exit" => EngineEvent::Exit {
            host,
            launch,
            status: "exited".to_owned(),
            reason: String::new(),
        },
        "report" => {
            let r = v.get("r");
            let report = match r.get("k").as_str() {
                "prepared" => EngineReport::Prepared {
                    generation: r.get("g").as_u64(),
                    uncompared: Vec::new(),
                },
                "prepare_failed" => EngineReport::PrepareFailed {
                    reason: "prepare failed".to_owned(),
                },
                "switched" => EngineReport::Switched {
                    generation: r.get("g").as_u64(),
                },
                "rolled_back" => EngineReport::RolledBack {
                    reason: "rolled back".to_owned(),
                },
                "parked" => {
                    let shares_regions = match r.get("shares").as_str() {
                        "yes" => Some(true),
                        "no" => Some(false),
                        "none" => None,
                        other => panic!("unknown shares {other:?}"),
                    };
                    EngineReport::Parked {
                        generation: r.get("g").as_u64(),
                        shares_regions,
                    }
                }
                "serving" => EngineReport::Serving {
                    generation: r.get("g").as_u64(),
                },
                "drained" => EngineReport::Drained {
                    epoch: r.get("epoch").as_u64(),
                },
                "shrunk" => EngineReport::Shrunk {
                    host: fmt_host(r.get("host").as_u64()),
                },
                "room_wanted" => EngineReport::RoomWanted {
                    id: r.get("id").as_u64(),
                    devices: Vec::new(),
                },
                "fault" => EngineReport::Fault(Failure::new(FailureKind::Fault, "fault".to_owned())),
                other => panic!("unknown report kind {other:?}"),
            };
            EngineEvent::Report {
                host,
                launch,
                report,
            }
        }
        other => panic!("unknown event kind {other:?}"),
    }
}

/// Drive `Updater` to quiescence, replying to every request-reply output.
fn drive_updater(
    u: &mut Updater,
    input: Input,
    refuse_claims: &BTreeSet<(String, u64)>,
    refuse_spawns: &BTreeSet<u64>,
) -> Vec<(Output, bool)> {
    let mut emitted = Vec::new();
    u.take(input);
    while let Some(out) = u.next() {
        let mut refused = false;
        match &out {
            Output::CopySource { .. } => {
                u.take(Input::EffectReply(EffectReply::SourceCopied {
                    ok: true,
                    reason: String::new(),
                }));
            }
            Output::Spawn { launch, .. } => {
                refused = refuse_spawns.contains(launch);
                u.take(Input::EffectReply(EffectReply::Spawned {
                    ok: !refused,
                    reason: if refused {
                        "refused".to_owned()
                    } else {
                        String::new()
                    },
                }));
            }
            Output::Claim { host, epoch, .. } => {
                refused = refuse_claims.contains(&(host.clone(), *epoch));
                u.take(Input::EffectReply(EffectReply::Claimed {
                    ok: !refused,
                    reason: if refused {
                        "refused".to_owned()
                    } else {
                        String::new()
                    },
                }));
            }
            Output::KeepWeights { host, .. } => {
                u.take(Input::EffectReply(EffectReply::WeightsKept {
                    host: host.clone(),
                    moved_bytes: 0,
                    refused: String::new(),
                    error: None,
                }));
            }
            _ => {}
        }
        emitted.push((out, refused));
    }
    emitted
}

// ---------------------------------------------------------------------------
// JSON serialization helpers (for exporting exact `steps.py` transitions)
// ---------------------------------------------------------------------------

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn json_strs(items: &[String]) -> String {
    let parts: Vec<String> = items.iter().map(|s| json_escape(s)).collect();
    format!("[{}]", parts.join(","))
}

fn json_u64s(items: &[u64]) -> String {
    let parts: Vec<String> = items.iter().map(|n| n.to_string()).collect();
    format!("[{}]", parts.join(","))
}

fn json_idx_set(set: &BTreeSet<usize>) -> String {
    let parts: Vec<String> = set.iter().map(|i| (i + 1).to_string()).collect();
    format!("[{}]", parts.join(","))
}

fn json_node(n: &Node) -> String {
    let mut scopes: Vec<String> = n.scopes.iter().map(fmt_scope).collect();
    scopes.sort();
    scopes.dedup();
    let shares = match n.shares {
        None => "none",
        Some(true) => "yes",
        Some(false) => "no",
    };
    format!(
        "{{\"launch\":{},\"host\":{},\"head\":{},\"layout\":{},\"epoch\":{},\"scopes\":{},\"gen\":{},\"shares\":{}}}",
        n.launch,
        json_escape(&n.host),
        n.head,
        json_escape(&n.layout),
        n.epoch,
        json_strs(&scopes),
        n.generation.unwrap_or(0),
        json_escape(shares),
    )
}

fn json_launch(l: &TargetLaunch) -> String {
    let mut scopes: Vec<String> = l.scopes.iter().map(fmt_scope).collect();
    scopes.sort();
    scopes.dedup();
    format!(
        "{{\"launch\":{},\"host\":{},\"head\":{},\"layout\":{},\"epoch\":{},\"scopes\":{}}}",
        l.launch,
        json_escape(&l.host),
        l.head,
        json_escape(&l.layout),
        l.epoch,
        json_strs(&scopes),
    )
}

fn json_active(m: &ActiveModel) -> String {
    let nodes: Vec<String> = m.nodes.iter().map(json_node).collect();
    let (
        te,
        tmods,
        launches,
        targets,
        build,
        parked,
        tserving,
        draining,
        drained,
        tdraining,
        tleft,
        prev_stopped,
        prev_exited,
        weights_kept,
        relaunch_due,
        claimed,
        keeps,
        recompute,
        complete,
        tlayouts,
        retire,
        bystanders,
    ) = if let Some(ep) = &m.epoch {
        let mut layouts = ep.target_layouts.clone();
        layouts.sort();
        layouts.dedup();
        let mut ret = ep.retire.clone();
        ret.sort_unstable();
        ret.dedup();
        (
            ep.target_epoch,
            ep.modules.as_str(),
            ep.launches.iter().map(json_launch).collect::<Vec<_>>(),
            ep.targets.iter().map(json_node).collect::<Vec<_>>(),
            ep.build.as_deref().unwrap_or(""),
            json_idx_set(&ep.parked),
            json_idx_set(&ep.serving),
            ep.draining,
            json_idx_set(&ep.drained),
            ep.targets_draining,
            json_idx_set(&ep.target_left),
            ep.previous_stopped,
            json_idx_set(&ep.previous_exited),
            json_idx_set(&ep.weights_kept),
            json_idx_set(&ep.relaunch_due),
            ep.claimed,
            ep.keeps.name(),
            ep.recompute,
            ep.complete,
            layouts,
            ret,
            ep.bystanders.iter().map(json_node).collect::<Vec<_>>(),
        )
    } else {
        (
            0,
            m.target_modules.as_str(),
            Vec::new(),
            Vec::new(),
            "",
            "[]".to_owned(),
            "[]".to_owned(),
            false,
            "[]".to_owned(),
            false,
            "[]".to_owned(),
            false,
            "[]".to_owned(),
            "[]".to_owned(),
            "[]".to_owned(),
            false,
            "parked",
            false,
            false,
            Vec::new(),
            Vec::new(),
            Vec::new(),
        )
    };
    format!(
        "{{\"n\":{},\"form\":{},\"digest\":{},\"se\":{},\"phase\":{},\"back\":{},\"failed\":{},\
         \"commitAsked\":{},\"rollbackAsked\":{},\"trialBegan\":{},\"switchBegan\":{},\
         \"nodes\":[{}],\"acked\":{},\"tmods\":{},\"te\":{},\"launches\":[{}],\"targets\":[{}],\
         \"build\":{},\"parked\":{},\"tserving\":{},\"draining\":{},\"drained\":{},\
         \"tdraining\":{},\"tleft\":{},\"prevStopped\":{},\"prevExited\":{},\"weightsKept\":{},\
         \"relaunchDue\":{},\"claimed\":{},\"keeps\":{},\"recompute\":{},\"complete\":{},\
         \"tlayouts\":{},\"retire\":{},\"bystanders\":[{}]}}",
        m.number,
        json_escape(if m.is_epoch { "epoch" } else { "generation" }),
        json_escape(&m.digest),
        m.serving_epoch,
        json_escape(m.stage.name()),
        m.back,
        m.failed,
        m.commit_asked,
        m.rollback_asked,
        m.trial_began,
        m.switch_began,
        nodes.join(","),
        json_idx_set(&m.acknowledged),
        json_escape(tmods),
        te,
        launches.join(","),
        targets.join(","),
        json_escape(build),
        parked,
        tserving,
        draining,
        drained,
        tdraining,
        tleft,
        prev_stopped,
        prev_exited,
        weights_kept,
        relaunch_due,
        claimed,
        json_escape(keeps),
        recompute,
        complete,
        json_strs(&tlayouts),
        json_u64s(&retire),
        bystanders.join(","),
    )
}

fn json_daemon(u: &Updater) -> String {
    let mut recs = Vec::new();
    for (ep, r) in u.epochs() {
        let prev = r.previous.as_deref().unwrap_or("none");
        recs.push(format!(
            "{}:{{\"status\":{},\"mods\":{},\"prev\":{},\"gen\":{}}}",
            json_escape(&ep.to_string()),
            json_escape(r.status.name()),
            json_escape(&r.modules),
            json_escape(prev),
            r.generation.unwrap_or(0),
        ));
    }
    let ended: Vec<String> = u
        .ended_updates()
        .iter()
        .map(|(n, st)| format!("[{},{}]", n, json_escape(st.name())))
        .collect();
    let unavail: Vec<String> = u.unavailable_marks().keys().cloned().collect();
    let mut ret = u.retiring().to_vec();
    ret.sort_unstable();
    ret.dedup();
    let u_json = match u.active_model() {
        Some(m) => json_active(&m),
        None => "null".to_owned(),
    };
    format!(
        "{{\"active\":{},\"u\":{},\"ended\":[{}],\"unavailable\":{},\"retire\":{},\"recs\":{{{}}},\"trial\":{},\"cur\":0,\"revs\":{{}}}}",
        u.is_active(),
        u_json,
        ended.join(","),
        json_strs(&unavail),
        json_u64s(&ret),
        recs.join(","),
        u.trial_observing(),
    )
}

fn json_model_outputs(emitted: &[(Output, bool)]) -> String {
    let mut items = Vec::new();
    for (out, refused) in emitted {
        let s = match out {
            Output::Command { launch, command, .. } => match command {
                EngineCommand::Prepare => format!("{{\"k\":\"prepare\",\"to\":{launch}}}"),
                EngineCommand::Switch { generation } => {
                    format!("{{\"k\":\"switch\",\"to\":{launch},\"g\":{generation}}}")
                }
                EngineCommand::Commit => format!("{{\"k\":\"commit\",\"to\":{launch}}}"),
                EngineCommand::Rollback { .. } => format!("{{\"k\":\"rollback\",\"to\":{launch}}}"),
                EngineCommand::Promote { recompute, grow } => {
                    format!(
                        "{{\"k\":\"promote\",\"to\":{launch},\"recompute\":{recompute},\"grow\":{grow}}}"
                    )
                }
                EngineCommand::Drain {
                    epoch,
                    shrink,
                    complete,
                    ..
                } => format!(
                    "{{\"k\":\"drain\",\"to\":{launch},\"epoch\":{epoch},\"shrink\":{shrink},\"complete\":{complete}}}"
                ),
                EngineCommand::Grow => format!("{{\"k\":\"grow\",\"to\":{launch}}}"),
                EngineCommand::Room { id, refused } => format!(
                    "{{\"k\":\"room\",\"to\":{launch},\"id\":{id},\"refused\":{}}}",
                    !refused.is_empty()
                ),
            },
            Output::Spawn { launch, .. } => {
                format!("{{\"k\":\"spawn\",\"launch\":{launch},\"refused\":{refused}}}")
            }
            Output::Claim {
                host,
                epoch,
                scopes,
                retire,
                release,
            } => {
                let mut sc: Vec<String> = scopes.iter().map(fmt_scope).collect();
                sc.sort();
                sc.dedup();
                let mut rel: Vec<String> = release.iter().map(fmt_scope).collect();
                rel.sort();
                rel.dedup();
                let mut ret = retire.clone();
                ret.sort_unstable();
                ret.dedup();
                format!(
                    "{{\"k\":\"claim\",\"host\":{},\"epoch\":{epoch},\"scopes\":{},\"retire\":{},\"release\":{},\"refused\":{refused}}}",
                    json_escape(host),
                    json_strs(&sc),
                    json_u64s(&ret),
                    json_strs(&rel),
                )
            }
            Output::Publish { host, epoch } => format!(
                "{{\"k\":\"publish\",\"host\":{},\"epoch\":{epoch},\"refused\":{refused}}}",
                json_escape(host)
            ),
            Output::KeepWeights {
                host,
                epoch,
                to_host,
            } => format!(
                "{{\"k\":\"keep\",\"host\":{},\"epoch\":{epoch},\"toHost\":{to_host},\"refused\":{refused}}}",
                json_escape(host)
            ),
            Output::Stop { launch, .. } => format!("{{\"k\":\"stop\",\"launch\":{launch}}}"),
            Output::Serve { epoch } => format!("{{\"k\":\"serve\",\"epoch\":{epoch}}}"),
            Output::AskRoom(req) => {
                format!("{{\"k\":\"room_wanted\",\"launch\":{},\"id\":{}}}", req.launch, req.id)
            }
            // Internal daemon lifecycle / supervision outputs (not part of `Updater.tla` `out`)
            Output::Adopt { .. }
            | Output::CopySource { .. }
            | Output::StageEntered { .. }
            | Output::EpochSwitched { .. }
            | Output::EpochCommitted { .. }
            | Output::EpochRolledBack { .. }
            | Output::EpochRecorded { .. }
            | Output::UpdateEnded { .. }
            | Output::RefusedInProgress => continue,
        };
        items.push(s);
    }
    format!("[{}]", items.join(","))
}

fn json_spec_apply_input(spec: &UpdateSpec) -> String {
    let nodes: Vec<String> = spec.nodes.iter().map(json_node).collect();
    let (form, te, tmods, launches, keeps, recompute, complete, tlayouts, bystanders) = match &spec.form {
        UpdateForm::Generation => (
            "generation",
            0,
            spec.target_modules.as_str(),
            Vec::new(),
            "parked",
            false,
            false,
            Vec::new(),
            Vec::new(),
        ),
        UpdateForm::Epoch(p) => {
            let mut tl = p.target_layouts.clone();
            tl.sort();
            tl.dedup();
            (
                "epoch",
                p.epoch,
                p.modules.as_str(),
                p.launches.iter().map(json_launch).collect::<Vec<_>>(),
                p.keeps.name(),
                p.recompute,
                p.complete,
                tl,
                p.bystanders.iter().map(json_node).collect::<Vec<_>>(),
            )
        }
    };
    format!(
        "{{\"k\":\"apply\",\"n\":{},\"form\":{},\"digest\":{},\"se\":{},\"nodes\":[{}],\
         \"tmods\":{},\"te\":{},\"launches\":[{}],\"keeps\":{},\"recompute\":{},\
         \"complete\":{},\"tlayouts\":{},\"bystanders\":[{}]}}",
        spec.number,
        json_escape(form),
        json_escape(&spec.digest),
        spec.serving_epoch,
        nodes.join(","),
        json_escape(tmods),
        te,
        launches.join(","),
        json_escape(keeps),
        recompute,
        complete,
        json_strs(&tlayouts),
        bystanders.join(","),
    )
}

fn json_event(ev: &EngineEvent) -> String {
    match ev {
        EngineEvent::Hello { host, launch, build } => format!(
            "{{\"k\":\"hello\",\"host\":{},\"launch\":{launch},\"build\":{}}}",
            json_escape(host),
            json_escape(build)
        ),
        EngineEvent::Exit { host, launch, .. } => format!(
            "{{\"k\":\"exit\",\"host\":{},\"launch\":{launch}}}",
            json_escape(host)
        ),
        EngineEvent::Report {
            host,
            launch,
            report,
        } => {
            let r = match report {
                EngineReport::Prepared { generation, .. } => {
                    format!("{{\"k\":\"prepared\",\"g\":{generation}}}")
                }
                EngineReport::PrepareFailed { .. } => "{\"k\":\"prepare_failed\"}".to_owned(),
                EngineReport::Switched { generation } => {
                    format!("{{\"k\":\"switched\",\"g\":{generation}}}")
                }
                EngineReport::RolledBack { .. } => "{\"k\":\"rolled_back\"}".to_owned(),
                EngineReport::Parked {
                    generation,
                    shares_regions,
                } => {
                    let sh = match shares_regions {
                        None => "none",
                        Some(true) => "yes",
                        Some(false) => "no",
                    };
                    format!("{{\"k\":\"parked\",\"g\":{generation},\"shares\":{}}}", json_escape(sh))
                }
                EngineReport::Serving { generation } => {
                    format!("{{\"k\":\"serving\",\"g\":{generation}}}")
                }
                EngineReport::Drained { epoch } => format!("{{\"k\":\"drained\",\"epoch\":{epoch}}}"),
                EngineReport::Shrunk { host } => {
                    format!("{{\"k\":\"shrunk\",\"host\":{}}}", json_escape(host))
                }
                EngineReport::RoomWanted { id, .. } => {
                    format!("{{\"k\":\"room_wanted\",\"id\":{id}}}")
                }
                EngineReport::Fault(_) => "{\"k\":\"fault\"}".to_owned(),
            };
            format!(
                "{{\"k\":\"report\",\"host\":{},\"launch\":{launch},\"r\":{r}}}",
                json_escape(host)
            )
        }
    }
}

// ---------------------------------------------------------------------------
// Exact post-state comparison (`Updater` <-> TLC `d`)
// ---------------------------------------------------------------------------

fn check_nodes_eq(rust_nodes: &[Node], tla_nodes: &[JVal], label: &str) -> Result<(), String> {
    if rust_nodes.len() != tla_nodes.len() {
        return Err(format!("{label}: len {} != {}", rust_nodes.len(), tla_nodes.len()));
    }
    for (idx, (rn, tn)) in rust_nodes.iter().zip(tla_nodes.iter()).enumerate() {
        if rn.launch != tn.get("launch").as_u64() {
            return Err(format!("{label}[{idx}].launch"));
        }
        if parse_host_num(&rn.host) != tn.get("host").as_u64() {
            return Err(format!("{label}[{idx}].host"));
        }
        if rn.head != tn.get("head").as_u64() {
            return Err(format!("{label}[{idx}].head"));
        }
        if rn.layout != tn.get("layout").as_str() {
            return Err(format!("{label}[{idx}].layout"));
        }
        if rn.epoch != tn.get("epoch").as_u64() {
            return Err(format!("{label}[{idx}].epoch"));
        }
        let r_scopes: BTreeSet<String> = rn.scopes.iter().map(fmt_scope).collect();
        let t_scopes: BTreeSet<String> = tn
            .get("scopes")
            .as_tla_set()
            .iter()
            .map(|s| s.as_str().to_owned())
            .collect();
        if r_scopes != t_scopes {
            return Err(format!("{label}[{idx}].scopes {r_scopes:?} != {t_scopes:?}"));
        }
        if rn.generation.unwrap_or(0) != tn.get("gen").as_u64() {
            return Err(format!(
                "{label}[{idx}].gen {} != {}",
                rn.generation.unwrap_or(0),
                tn.get("gen").as_u64()
            ));
        }
        let r_shares = match rn.shares {
            None => "none",
            Some(true) => "yes",
            Some(false) => "no",
        };
        if r_shares != tn.get("shares").as_str() {
            return Err(format!(
                "{label}[{idx}].shares {r_shares:?} != {:?}",
                tn.get("shares").as_str()
            ));
        }
    }
    Ok(())
}

fn check_idx_set_eq(rust_set: &BTreeSet<usize>, tla_set: &JVal, label: &str) -> Result<(), String> {
    let r: BTreeSet<u64> = rust_set.iter().map(|i| (*i + 1) as u64).collect();
    let t: BTreeSet<u64> = tla_set.as_tla_set().iter().map(|v| v.as_u64()).collect();
    if r != t {
        return Err(format!("{label}: {r:?} != {t:?}"));
    }
    Ok(())
}

fn check_updater_matches_tla_d(u: &Updater, tla_d: &JVal) -> Result<(), String> {
    u.check().map_err(|e| format!("Updater::check failed: {e}"))?;
    let active = tla_d.get("active").as_bool();
    if u.is_active() != active {
        return Err(format!("active: {} != {active}", u.is_active()));
    }
    if u.trial_observing() != tla_d.get("trial").as_bool() {
        return Err(format!(
            "trial_observing: {} != {}",
            u.trial_observing(),
            tla_d.get("trial").as_bool()
        ));
    }
    // ended
    let r_ended: Vec<(u64, String)> = u
        .ended_updates()
        .iter()
        .map(|(n, st)| (*n, st.name().to_owned()))
        .collect();
    let t_ended: Vec<(u64, String)> = tla_d
        .get("ended")
        .as_arr()
        .iter()
        .map(|p| {
            let a = p.as_arr();
            (a[0].as_u64(), a[1].as_str().to_owned())
        })
        .collect();
    if r_ended != t_ended {
        return Err(format!("ended: {r_ended:?} != {t_ended:?}"));
    }
    // unavailable
    let r_unavail: BTreeSet<String> = u.unavailable_marks().keys().cloned().collect();
    let t_unavail: BTreeSet<String> = tla_d
        .get("unavailable")
        .as_tla_set()
        .iter()
        .map(|s| s.as_str().to_owned())
        .collect();
    if r_unavail != t_unavail {
        return Err(format!("unavailable: {r_unavail:?} != {t_unavail:?}"));
    }
    // retire
    let r_retire: BTreeSet<u64> = u.retiring().iter().copied().collect();
    let t_retire: BTreeSet<u64> = tla_d
        .get("retire")
        .as_tla_set()
        .iter()
        .map(|v| v.as_u64())
        .collect();
    if r_retire != t_retire {
        return Err(format!("retire: {r_retire:?} != {t_retire:?}"));
    }
    // records (`d.recs`)
    let r_recs = u.epochs();
    let mut t_recs: BTreeMap<u64, EpochRecord> = BTreeMap::new();
    for (ep, v) in tla_int_fn(tla_d.get("recs")) {
        let prev_s = v.get("prev").as_str();
        let cur_gen = v.get("gen").as_u64();
        t_recs.insert(
            ep,
            EpochRecord {
                status: parse_status(v.get("status").as_str()),
                modules: v.get("mods").as_str().to_owned(),
                previous: if prev_s == "none" {
                    None
                } else {
                    Some(prev_s.to_owned())
                },
                generation: if cur_gen == 0 { None } else { Some(cur_gen) },
            },
        );
    }
    if r_recs != t_recs {
        return Err(format!("recs: {r_recs:?} != {t_recs:?}"));
    }
    // active update `d.u`
    if active {
        let m = u.active_model().ok_or_else(|| "missing active_model".to_owned())?;
        let tu = tla_d.get("u");
        if m.number != tu.get("n").as_u64() {
            return Err(format!("u.n: {} != {}", m.number, tu.get("n").as_u64()));
        }
        let exp_epoch = tu.get("form").as_str() == "epoch";
        if m.is_epoch != exp_epoch {
            return Err(format!("u.form: is_epoch={} != {exp_epoch}", m.is_epoch));
        }
        if m.digest != tu.get("digest").as_str() {
            return Err("u.digest mismatch".to_owned());
        }
        if m.serving_epoch != tu.get("se").as_u64() {
            return Err("u.se mismatch".to_owned());
        }
        if m.stage != parse_stage(tu.get("phase").as_str()) {
            return Err(format!(
                "u.phase: {:?} != {:?}",
                m.stage,
                tu.get("phase").as_str()
            ));
        }
        if m.back != tu.get("back").as_bool() {
            return Err(format!("u.back: {} != {}", m.back, tu.get("back").as_bool()));
        }
        if m.failed != tu.get("failed").as_bool() {
            return Err("u.failed mismatch".to_owned());
        }
        if m.commit_asked != tu.get("commitAsked").as_bool() {
            return Err("u.commitAsked mismatch".to_owned());
        }
        if m.rollback_asked != tu.get("rollbackAsked").as_bool() {
            return Err("u.rollbackAsked mismatch".to_owned());
        }
        if m.trial_began != tu.get("trialBegan").as_bool() {
            return Err("u.trialBegan mismatch".to_owned());
        }
        if m.switch_began != tu.get("switchBegan").as_bool() {
            return Err("u.switchBegan mismatch".to_owned());
        }
        check_nodes_eq(&m.nodes, tu.get("nodes").as_arr(), "u.nodes")?;
        check_idx_set_eq(&m.acknowledged, tu.get("acked"), "u.acked")?;
        if m.target_modules != tu.get("tmods").as_str() {
            return Err("u.tmods mismatch".to_owned());
        }
        if let Some(ep) = &m.epoch {
            if ep.target_epoch != tu.get("te").as_u64() {
                return Err("u.te mismatch".to_owned());
            }
            check_nodes_eq(&ep.targets, tu.get("targets").as_arr(), "u.targets")?;
            if ep.build.as_deref().unwrap_or("") != tu.get("build").as_str() {
                return Err(format!(
                    "u.build: {:?} != {:?}",
                    ep.build,
                    tu.get("build").as_str()
                ));
            }
            check_idx_set_eq(&ep.parked, tu.get("parked"), "u.parked")?;
            check_idx_set_eq(&ep.serving, tu.get("tserving"), "u.tserving")?;
            if ep.draining != tu.get("draining").as_bool() {
                return Err("u.draining mismatch".to_owned());
            }
            check_idx_set_eq(&ep.drained, tu.get("drained"), "u.drained")?;
            if ep.targets_draining != tu.get("tdraining").as_bool() {
                return Err("u.tdraining mismatch".to_owned());
            }
            check_idx_set_eq(&ep.target_left, tu.get("tleft"), "u.tleft")?;
            if ep.previous_stopped != tu.get("prevStopped").as_bool() {
                return Err("u.prevStopped mismatch".to_owned());
            }
            check_idx_set_eq(&ep.previous_exited, tu.get("prevExited"), "u.prevExited")?;
            check_idx_set_eq(&ep.weights_kept, tu.get("weightsKept"), "u.weightsKept")?;
            check_idx_set_eq(&ep.relaunch_due, tu.get("relaunchDue"), "u.relaunchDue")?;
            if ep.claimed != tu.get("claimed").as_bool() {
                return Err("u.claimed mismatch".to_owned());
            }
            if ep.keeps != parse_keeps(tu.get("keeps").as_str()) {
                return Err("u.keeps mismatch".to_owned());
            }
            if ep.recompute != tu.get("recompute").as_bool() {
                return Err("u.recompute mismatch".to_owned());
            }
            if ep.complete != tu.get("complete").as_bool() {
                return Err("u.complete mismatch".to_owned());
            }
            let r_tl: BTreeSet<String> = ep.target_layouts.iter().cloned().collect();
            let t_tl: BTreeSet<String> = tu
                .get("tlayouts")
                .as_tla_set()
                .iter()
                .map(|s| s.as_str().to_owned())
                .collect();
            if r_tl != t_tl {
                return Err("u.tlayouts mismatch".to_owned());
            }
            let r_ret: BTreeSet<u64> = ep.retire.iter().copied().collect();
            let t_ret: BTreeSet<u64> = tu
                .get("retire")
                .as_tla_set()
                .iter()
                .map(|v| v.as_u64())
                .collect();
            if r_ret != t_ret {
                return Err("u.retire mismatch".to_owned());
            }
            check_nodes_eq(&ep.bystanders, tu.get("bystanders").as_arr(), "u.bystanders")?;
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Exact `Convergence.tla` `Deliver(env0, out)` verification against TLC post_st
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq, Eq)]
struct SimCmd {
    k: String,
    to: u64,
    g: Option<u64>,
    recompute: Option<bool>,
    grow: Option<bool>,
    epoch: Option<u64>,
    shrink: Option<bool>,
    complete: Option<bool>,
    id: Option<u64>,
    refused: Option<bool>,
}

fn parse_tla_cmd(v: &JVal) -> SimCmd {
    SimCmd {
        k: v.get("k").as_str().to_owned(),
        to: v.get("to").as_u64(),
        g: v.try_get("g").map(|x| x.as_u64()),
        recompute: v.try_get("recompute").map(|x| x.as_bool()),
        grow: v.try_get("grow").map(|x| x.as_bool()),
        epoch: v.try_get("epoch").map(|x| x.as_u64()),
        shrink: v.try_get("shrink").map(|x| x.as_bool()),
        complete: v.try_get("complete").map(|x| x.as_bool()),
        id: v.try_get("id").map(|x| x.as_u64()),
        refused: v.try_get("refused").map(|x| x.as_bool()),
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct SimPage {
    owners: BTreeSet<u64>,
    holder: u64,
    key_none: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct SimReq {
    st: String,
    engine: u64,
    host: u64,
    page: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct SimEnv {
    cmds: BTreeMap<u64, Vec<SimCmd>>,
    eng_life: BTreeMap<u64, String>,
    pages: BTreeMap<u64, BTreeMap<u64, SimPage>>,
    req: BTreeMap<u64, SimReq>,
    served: u64,
    exits: Vec<(u64, u64)>, // (host, launch)
}

fn extract_env(st: &JVal) -> SimEnv {
    let mut cmds = BTreeMap::new();
    for (l, v) in tla_int_fn(st.get("cmds")) {
        let list = v.as_arr().iter().map(parse_tla_cmd).collect();
        cmds.insert(l, list);
    }
    let mut eng_life = BTreeMap::new();
    for (l, v) in tla_int_fn(st.get("eng")) {
        eng_life.insert(l, v.get("life").as_str().to_owned());
    }
    let mut pages = BTreeMap::new();
    for (h, hv) in tla_int_fn(st.get("pages")) {
        let mut hmap = BTreeMap::new();
        for (p, pv) in tla_int_fn(hv) {
            let owners = pv
                .get("owners")
                .as_tla_set()
                .iter()
                .map(|x| x.as_u64())
                .collect();
            let key_arr = pv.get("key").as_arr();
            let key_none = key_arr.len() == 2 && key_arr[0].as_str() == "none";
            hmap.insert(
                p,
                SimPage {
                    owners,
                    holder: pv.get("holder").as_u64(),
                    key_none,
                },
            );
        }
        pages.insert(h, hmap);
    }
    let mut req = BTreeMap::new();
    for (q, qv) in tla_int_fn(st.get("req")) {
        req.insert(
            q,
            SimReq {
                st: qv.get("st").as_str().to_owned(),
                engine: qv.get("engine").as_u64(),
                host: qv.get("host").as_u64(),
                page: qv.get("page").as_u64(),
            },
        );
    }
    let exits = st
        .get("exits")
        .as_arr()
        .iter()
        .map(|e| (e.get("host").as_u64(), e.get("launch").as_u64()))
        .collect();
    SimEnv {
        cmds,
        eng_life,
        pages,
        req,
        served: st.get("served").as_u64(),
        exits,
    }
}

fn deliver_outputs(
    mut env: SimEnv,
    emitted: &[(Output, bool)],
    launch_host: &BTreeMap<u64, u64>,
) -> SimEnv {
    for (out, refused) in emitted {
        match out {
            Output::Command { launch, command, .. } => {
                let cmd = match command {
                    EngineCommand::Prepare => SimCmd {
                        k: "prepare".to_owned(),
                        to: *launch,
                        g: None,
                        recompute: None,
                        grow: None,
                        epoch: None,
                        shrink: None,
                        complete: None,
                        id: None,
                        refused: None,
                    },
                    EngineCommand::Switch { generation } => SimCmd {
                        k: "switch".to_owned(),
                        to: *launch,
                        g: Some(*generation),
                        recompute: None,
                        grow: None,
                        epoch: None,
                        shrink: None,
                        complete: None,
                        id: None,
                        refused: None,
                    },
                    EngineCommand::Commit => SimCmd {
                        k: "commit".to_owned(),
                        to: *launch,
                        g: None,
                        recompute: None,
                        grow: None,
                        epoch: None,
                        shrink: None,
                        complete: None,
                        id: None,
                        refused: None,
                    },
                    EngineCommand::Rollback { .. } => SimCmd {
                        k: "rollback".to_owned(),
                        to: *launch,
                        g: None,
                        recompute: None,
                        grow: None,
                        epoch: None,
                        shrink: None,
                        complete: None,
                        id: None,
                        refused: None,
                    },
                    EngineCommand::Promote { recompute, grow } => SimCmd {
                        k: "promote".to_owned(),
                        to: *launch,
                        g: None,
                        recompute: Some(*recompute),
                        grow: Some(*grow),
                        epoch: None,
                        shrink: None,
                        complete: None,
                        id: None,
                        refused: None,
                    },
                    EngineCommand::Drain {
                        epoch,
                        shrink,
                        complete,
                        ..
                    } => SimCmd {
                        k: "drain".to_owned(),
                        to: *launch,
                        g: None,
                        recompute: None,
                        grow: None,
                        epoch: Some(*epoch),
                        shrink: Some(*shrink),
                        complete: Some(*complete),
                        id: None,
                        refused: None,
                    },
                    EngineCommand::Grow => SimCmd {
                        k: "grow".to_owned(),
                        to: *launch,
                        g: None,
                        recompute: None,
                        grow: None,
                        epoch: None,
                        shrink: None,
                        complete: None,
                        id: None,
                        refused: None,
                    },
                    EngineCommand::Room { id, refused } => SimCmd {
                        k: "room".to_owned(),
                        to: *launch,
                        g: None,
                        recompute: None,
                        grow: None,
                        epoch: None,
                        shrink: None,
                        complete: None,
                        id: Some(*id),
                        refused: Some(!refused.is_empty()),
                    },
                };
                env.cmds.entry(*launch).or_default().push(cmd);
            }
            Output::Spawn { launch, .. } => {
                if !*refused {
                    env.eng_life.insert(*launch, "starting".to_owned());
                }
            }
            Output::Claim {
                host,
                epoch,
                scopes,
                retire,
                ..
            } => {
                if !*refused {
                    let h = parse_host_num(host);
                    let mut ends: BTreeSet<u64> = retire.iter().copied().collect();
                    if scopes.is_empty() {
                        ends.insert(*epoch);
                    }
                    if let Some(hpages) = env.pages.get_mut(&h) {
                        for pg in hpages.values_mut() {
                            for e in &ends {
                                pg.owners.remove(e);
                            }
                            if pg.owners.is_empty() {
                                pg.holder = 0;
                                pg.key_none = true;
                            }
                        }
                    }
                }
            }
            Output::Stop { launch, .. } => {
                let life = env.eng_life.get(launch).map(String::as_str).unwrap_or("absent");
                if !matches!(life, "absent" | "stopped" | "exited") {
                    env.eng_life.insert(*launch, "stopped".to_owned());
                    let h = *launch_host.get(launch).expect("launch host");
                    env.exits.push((h, *launch));
                    let mut ended_pages = Vec::new();
                    for rq in env.req.values_mut() {
                        if rq.st == "running" && rq.engine == *launch {
                            rq.st = "done".to_owned();
                            ended_pages.push((rq.host, rq.page));
                        }
                    }
                    for (ph, pk) in ended_pages {
                        if let Some(pg) = env.pages.get_mut(&ph).and_then(|m| m.get_mut(&pk)) {
                            pg.holder = 0;
                        }
                    }
                }
            }
            Output::Serve { epoch } => {
                env.served = *epoch;
            }
            _ => {}
        }
    }
    env
}

/// Assert Rust-side lifecycle outputs (`StageEntered`, `UpdateEnded`, `Adopt`, `Epoch*`) are
/// strictly consistent with the observed `(pre, post)` transition.
fn check_lifecycle_outputs(pre: &Updater, post: &Updater, emitted: &[(Output, bool)], ctx: &str) {
    let pre_active = pre.is_active();
    let post_active = post.is_active();
    let ended_count = emitted
        .iter()
        .filter(|(o, _)| matches!(o, Output::UpdateEnded { .. }))
        .count();
    let entered_stages: Vec<Stage> = emitted
        .iter()
        .filter_map(|(o, _)| match o {
            Output::StageEntered { stage, .. } => Some(*stage),
            _ => None,
        })
        .collect();

    if !pre_active && post_active {
        assert_eq!(
            entered_stages.first().copied(),
            Some(Stage::Preparing),
            "{ctx}: Apply must enter Preparing first"
        );
        assert_eq!(ended_count, 0, "{ctx}: active update must not emit UpdateEnded");
    } else if !pre_active && !post_active && post.ended_updates().len() > pre.ended_updates().len() {
        assert_eq!(ended_count, 1, "{ctx}: settled Apply must emit 1 UpdateEnded");
    } else if pre_active && !post_active {
        assert_eq!(ended_count, 1, "{ctx}: settling step must emit exactly 1 UpdateEnded");
        let last_ended = post.ended_updates().last().unwrap().1;
        assert_eq!(
            entered_stages.last().copied(),
            Some(last_ended),
            "{ctx}: final StageEntered must match settled terminal stage"
        );
    } else if pre_active && post_active {
        assert_eq!(ended_count, 0, "{ctx}: in-flight step must not emit UpdateEnded");
        let post_stage = post.active_model().unwrap().stage;
        if let Some(&last_st) = entered_stages.last() {
            assert_eq!(last_st, post_stage, "{ctx}: last StageEntered must match post stage");
        }
    }
}

fn run_convergence_replay(root: &JVal, export_path: &Path) {
    let cfg_name = root.get("config").as_str();
    let traces = root.get("traces").as_arr();
    let plan = root.get("plan").as_arr();
    let max_events = root.get("max_events").as_usize();

    let mut launch_host: BTreeMap<u64, u64> = BTreeMap::new();
    for (k, v) in root.get("info").as_tla_fn() {
        launch_host.insert(k.parse::<u64>().unwrap(), v.get("host").as_u64());
    }
    let mut relaunch_map: BTreeMap<u64, u64> = BTreeMap::new();
    for (k, v) in root.get("relaunch").as_tla_fn() {
        relaunch_map.insert(k.parse::<u64>().unwrap(), v.as_u64());
    }
    let mut possible_claim_refusals: Vec<(String, u64)> = Vec::new();
    for r in root.get("refusals").as_arr() {
        if r.get("k").as_str() == "claim" {
            possible_claim_refusals.push((fmt_host(r.get("host").as_u64()), r.get("epoch").as_u64()));
        }
    }
    // Enumerate subsets of `possible_claim_refusals` (size <= 2 in all configs).
    let mut refusal_subsets: Vec<BTreeSet<(String, u64)>> = vec![BTreeSet::new()];
    for item in &possible_claim_refusals {
        let mut extra = Vec::new();
        for s in &refusal_subsets {
            let mut next = s.clone();
            next.insert(item.clone());
            extra.push(next);
        }
        refusal_subsets.extend(extra);
    }

    let mut export_file = fs::File::create(export_path).expect("create transitions export");
    let mut total_steps = 0usize;
    let mut daemon_steps = 0usize;
    let mut total_outputs = 0usize;
    let mut actions_seen: BTreeSet<String> = BTreeSet::new();

    for (ti, tr) in traces.iter().enumerate() {
        let steps = tr.as_arr();
        let init_st = steps[0].get("state");
        let mut u = Updater::new();
        for (ep, rec_v) in tla_int_fn(init_st.get("d").get("recs")) {
            let prev_s = rec_v.get("prev").as_str();
            let cur_gen = rec_v.get("gen").as_u64();
            u.record_epoch(
                ep,
                EpochRecord {
                    status: parse_status(rec_v.get("status").as_str()),
                    modules: rec_v.get("mods").as_str().to_owned(),
                    previous: if prev_s == "none" {
                        None
                    } else {
                        Some(prev_s.to_owned())
                    },
                    generation: if cur_gen == 0 { None } else { Some(cur_gen) },
                },
            );
        }
        check_updater_matches_tla_d(&u, init_st.get("d"))
            .unwrap_or_else(|e| panic!("{cfg_name} trace#{ti} Init: {e}"));

        let mut now_ns: u64 = 1_000;
        for si in 1..steps.len() {
            let prev_st = steps[si - 1].get("state");
            let step = &steps[si];
            let post_st = step.get("state");
            let act = step.get("action").as_str();
            let args = step.get("args").as_arr();
            let ctx = format!("{cfg_name} trace#{ti} step#{si} {act}");
            actions_seen.insert(act.to_owned());
            total_steps += 1;
            now_ns += 1_000;

            let is_daemon_act = matches!(act, "Apply" | "Decide" | "Wake" | "RelaunchPrevious");
            if !is_daemon_act {
                // Environment-only action must leave `d` unchanged.
                check_updater_matches_tla_d(&u, post_st.get("d"))
                    .unwrap_or_else(|e| panic!("{ctx}: env step changed d: {e}"));
                continue;
            }
            daemon_steps += 1;

            let pre_json = json_daemon(&u);
            let post_env = extract_env(post_st);

            // Build candidate `(input, input_json, base_env)` pairs (only Wake with Stop + MaxEvents>1
            // can have >1 candidate for `c`; all other steps have exactly 1 candidate).
            let mut candidates: Vec<(Input, String, SimEnv)> = Vec::new();
            match act {
                "Apply" => {
                    let next_idx = prev_st.get("next").as_usize();
                    let spec = build_spec(&plan[next_idx - 1]);
                    let in_json = json_spec_apply_input(&spec);
                    candidates.push((Input::Apply { spec, now_ns }, in_json, extract_env(prev_st)));
                }
                "Decide" => {
                    let kind = args[0].as_str();
                    let inp = match kind {
                        "commit" => Input::Commit { now_ns },
                        "rollback" => Input::Rollback {
                            failure: Failure::new(FailureKind::Decision, "operator".to_owned()),
                            now_ns,
                        },
                        "begin_trial" => Input::BeginTrial,
                        "threshold" => {
                            let num = u.in_flight().map_or(0, |(n, _)| n);
                            Input::ThresholdFailed {
                                update: num,
                                failure: Failure::new(FailureKind::Threshold, "threshold".to_owned()),
                                now_ns,
                            }
                        }
                        other => panic!("{ctx}: unknown Decide kind {other:?}"),
                    };
                    let in_json = format!("{{\"k\":{}}}", json_escape(kind));
                    candidates.push((inp, in_json, extract_env(prev_st)));
                }
                "RelaunchPrevious" => {
                    let mut chosen = None;
                    for (&prev_l, &new_l) in &relaunch_map {
                        let pre_life = tla_int_fn_get(prev_st.get("eng"), new_l)
                            .get("life")
                            .as_str();
                        let post_life = tla_int_fn_get(post_st.get("eng"), new_l)
                            .get("life")
                            .as_str();
                        if pre_life == "absent" && post_life != "absent" {
                            chosen = Some((prev_l, new_l));
                            break;
                        }
                    }
                    let (previous, launch) =
                        chosen.unwrap_or_else(|| panic!("{ctx}: could not identify relaunched pair"));
                    let mut base_env = extract_env(prev_st);
                    base_env.eng_life.insert(launch, "serving".to_owned());
                    let in_json = format!(
                        "{{\"k\":\"relaunched\",\"previous\":{previous},\"launch\":{launch}}}"
                    );
                    candidates.push((
                        Input::Relaunched {
                            previous,
                            launch,
                            now_ns,
                        },
                        in_json,
                        base_env,
                    ));
                }
                "Wake" => {
                    let pre_h = prev_st.get("hellos").as_arr();
                    let post_h = post_st.get("hellos").as_arr();
                    let pre_r = prev_st.get("reports").as_arr();
                    let post_r = post_st.get("reports").as_arr();
                    let pre_x = prev_st.get("exits").as_arr();
                    let a = pre_h.len() - post_h.len();
                    let b = pre_r.len() - post_r.len();
                    let c_min = if a + b == 0 { 1 } else { 0 };
                    let c_max = pre_x.len().min(max_events.saturating_sub(a + b));
                    for c in c_min..=c_max {
                        let mut base_env = extract_env(prev_st);
                        base_env.exits = base_env.exits[c..].to_vec();
                        // `base_env.exits` must be a prefix of `post_env.exits`.
                        if base_env.exits.len() > post_env.exits.len()
                            || post_env.exits[..base_env.exits.len()] != base_env.exits[..]
                        {
                            continue;
                        }
                        let mut events = Vec::with_capacity(a + b + c);
                        for ev in &pre_h[..a] {
                            events.push(parse_event(ev));
                        }
                        for ev in &pre_r[..b] {
                            events.push(parse_event(ev));
                        }
                        for ev in &pre_x[..c] {
                            events.push(parse_event(ev));
                        }
                        let ev_jsons: Vec<String> = events.iter().map(json_event).collect();
                        let in_json = format!("{{\"k\":\"advance\",\"events\":[{}]}}", ev_jsons.join(","));
                        candidates.push((Input::Events { events, now_ns }, in_json, base_env));
                    }
                }
                _ => unreachable!(),
            }

            let mut matched: Option<(Updater, Vec<(Output, bool)>, String)> = None;
            let mut last_err = String::new();
            'search: for (inp, in_json, base_env) in candidates {
                for refuse_claims in &refusal_subsets {
                    let mut trial_u = u.clone();
                    let emitted =
                        drive_updater(&mut trial_u, inp.clone(), refuse_claims, &BTreeSet::new());
                    match check_updater_matches_tla_d(&trial_u, post_st.get("d")) {
                        Ok(()) => {
                            let deliv = deliver_outputs(base_env.clone(), &emitted, &launch_host);
                            if deliv == post_env {
                                matched = Some((trial_u, emitted, in_json));
                                break 'search;
                            } else {
                                last_err = format!(
                                    "Deliver mismatch:\n  got:  {deliv:?}\n  want: {post_env:?}"
                                );
                            }
                        }
                        Err(e) => {
                            last_err = format!("state mismatch: {e}");
                        }
                    }
                }
            }

            let (next_u, emitted, in_json) = matched.unwrap_or_else(|| {
                panic!("{ctx}: no refusal/wake candidate matched TLC post-state ({last_err})")
            });
            check_lifecycle_outputs(&u, &next_u, &emitted, &ctx);
            total_outputs += emitted.len();

            let post_json = json_daemon(&next_u);
            let out_json = json_model_outputs(&emitted);
            writeln!(
                export_file,
                "{{\"pre\":{pre_json},\"input\":{in_json},\"out\":{out_json},\"post\":{post_json}}}"
            )
            .expect("write transition");

            u = next_u;
        }
    }

    println!(
        "ok    tlc->rust convergence {cfg_name}: {} traces, {} steps ({} daemon steps, {} outputs), actions=({}), 0 mismatches",
        traces.len(),
        total_steps,
        daemon_steps,
        total_outputs,
        actions_seen.into_iter().collect::<Vec<_>>().join(",")
    );
}

// ---------------------------------------------------------------------------
// `MC_Revisions` replay on a real filesystem state directory (`revision.rs` rules)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RevStatus {
    Converging,
    Converged,
    RolledBack,
    Abandoned,
}

impl RevStatus {
    fn as_str(self) -> &'static str {
        match self {
            Self::Converging => "converging",
            Self::Converged => "converged",
            Self::RolledBack => "rolled_back",
            Self::Abandoned => "abandoned",
        }
    }
    fn parse(s: &str) -> Self {
        match s {
            "converging" => Self::Converging,
            "converged" => Self::Converged,
            "rolled_back" => Self::RolledBack,
            "abandoned" => Self::Abandoned,
            other => panic!("unknown RevStatus {other:?}"),
        }
    }
}

struct FsRevisions {
    root: PathBuf,
}

impl FsRevisions {
    fn open(root: PathBuf) -> Self {
        fs::create_dir_all(root.join("revisions")).expect("create revisions dir");
        Self { root }
    }

    fn rev_dir(&self, n: u64) -> PathBuf {
        self.root.join("revisions").join(n.to_string())
    }

    fn numbers(&self) -> Vec<u64> {
        let mut out = Vec::new();
        for entry in fs::read_dir(self.root.join("revisions")).expect("read_dir") {
            let entry = entry.expect("dir entry");
            if let Some(n) = entry.file_name().to_str().and_then(|s| s.parse::<u64>().ok()) {
                out.push(n);
            }
        }
        out.sort_unstable();
        out
    }

    fn current(&self) -> Option<u64> {
        let link = self.root.join("current");
        match fs::read_link(&link) {
            Ok(target) => target
                .file_name()
                .and_then(|s| s.to_str())
                .and_then(|s| s.parse::<u64>().ok()),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => None,
            Err(e) => panic!("read_link failed: {e}"),
        }
    }

    fn status(&self, n: u64) -> RevStatus {
        let txt = fs::read_to_string(self.rev_dir(n).join("revision.toml")).expect("read status");
        RevStatus::parse(txt.trim())
    }

    fn write_status(&self, n: u64, st: RevStatus) {
        let dir = self.rev_dir(n);
        assert!(dir.is_dir(), "revision {n} not stored");
        let tmp = dir.join("revision.toml.new");
        fs::write(&tmp, st.as_str()).expect("write tmp");
        fs::rename(&tmp, dir.join("revision.toml")).expect("rename status");
    }

    fn begin(&self, next: u64) {
        let tmp = self.root.join("revisions").join(format!("{next}.new"));
        if tmp.exists() {
            fs::remove_dir_all(&tmp).expect("clean tmp");
        }
        fs::create_dir_all(tmp.join("source")).expect("mkdir source");
        fs::write(tmp.join("revision.toml"), RevStatus::Converging.as_str()).expect("write");
        fs::rename(&tmp, self.rev_dir(next)).expect("rename rev dir");
    }

    fn converged(&self, n: u64, kept: usize) {
        self.write_status(n, RevStatus::Converged);
        let tmp = self.root.join("current.new");
        let _ = fs::remove_file(&tmp);
        std::os::unix::fs::symlink(Path::new("revisions").join(n.to_string()), &tmp)
            .expect("symlink");
        fs::rename(&tmp, self.root.join("current")).expect("rename current");
        self.prune(kept);
    }

    fn ended(&self, n: u64, outcome: RevStatus) {
        self.write_status(n, outcome);
    }

    fn prune(&self, kept: usize) {
        let cur = self.current();
        let nums = self.numbers();
        let old = nums.len().saturating_sub(kept);
        for n in nums.into_iter().take(old) {
            if Some(n) == cur || self.status(n) == RevStatus::Converging {
                continue;
            }
            fs::remove_dir_all(self.rev_dir(n)).expect("remove pruned rev");
        }
    }

    fn discard(&self, n: u64) {
        assert_ne!(self.current(), Some(n), "PruneCurrent violated");
        assert_ne!(self.status(n), RevStatus::Converging, "discarding converging rev");
        fs::remove_dir_all(self.rev_dir(n)).expect("remove discarded rev");
    }

    fn abandon(&self) {
        for n in self.numbers() {
            if self.status(n) == RevStatus::Converging {
                self.write_status(n, RevStatus::Abandoned);
            }
        }
    }
}

fn run_revisions_replay(root: &JVal, tmp_dir: &Path) {
    let cfg_name = root.get("config").as_str();
    let traces = root.get("traces").as_arr();
    let mut total_steps = 0usize;
    let mut actions_seen: BTreeSet<String> = BTreeSet::new();

    for (ti, tr) in traces.iter().enumerate() {
        let steps = tr.as_arr();
        let state_dir = tmp_dir.join(format!("revs-trace-{ti}"));
        let _ = fs::remove_dir_all(&state_dir);
        let revs = FsRevisions::open(state_dir);
        let mut ended: Vec<(u64, String)> = Vec::new();
        let mut serves: u64 = 0;
        let mut leader: bool = true;

        for si in 1..steps.len() {
            let step = &steps[si];
            let post_st = step.get("state");
            let act = step.get("action").as_str();
            let args = step.get("args").as_arr();
            let ctx = format!("{cfg_name} trace#{ti} step#{si} {act}");
            actions_seen.insert(act.to_owned());
            total_steps += 1;

            match act {
                "Begin" => {
                    assert!(leader, "{ctx}: Begin while leader down");
                    let nums = revs.numbers();
                    let next = match nums.last() {
                        Some(&last) => last + 1,
                        None => revs.current().unwrap_or(0) + 1,
                    };
                    revs.begin(next);
                }
                "Ends" => {
                    assert!(leader, "{ctx}: Ends while leader down");
                    let phase = args[0].as_str().to_owned();
                    let conv = revs
                        .numbers()
                        .into_iter()
                        .find(|&n| revs.status(n) == RevStatus::Converging)
                        .expect("converging rev for Ends");
                    ended.push((conv, phase));
                }
                "Converge" => {
                    assert!(leader, "{ctx}: Converge while leader down");
                    let conv = revs
                        .numbers()
                        .into_iter()
                        .find(|&n| revs.status(n) == RevStatus::Converging)
                        .expect("converging rev for Converge");
                    let failed = ended
                        .iter()
                        .any(|(n, ph)| *n == conv && (ph == "rolled_back" || ph == "abandoned"));
                    assert!(!failed, "{ctx}: UncheckedConverge guard breached");
                    revs.converged(conv, 64);
                    serves = conv;
                }
                "End" => {
                    assert!(leader, "{ctx}: End while leader down");
                    let conv = revs
                        .numbers()
                        .into_iter()
                        .find(|&n| revs.status(n) == RevStatus::Converging)
                        .expect("converging rev for End");
                    revs.ended(conv, RevStatus::RolledBack);
                }
                "Discard" => {
                    let n = args[0].as_u64();
                    revs.discard(n);
                }
                "Crash" => {
                    assert!(leader);
                    leader = false;
                }
                "Restart" => {
                    assert!(!leader);
                    leader = true;
                    revs.abandon();
                    serves = match revs.current() {
                        None => 0,
                        Some(cur) => {
                            assert!(revs.numbers().contains(&cur), "{ctx}: current missing on Restart");
                            cur
                        }
                    };
                }
                other => panic!("{ctx}: unhandled Revisions action {other:?}"),
            }

            // Assert full post-state agreement with TLC + C1 invariants.
            let td = post_st.get("d");
            let cur = revs.current().unwrap_or(0);
            assert_eq!(cur, td.get("cur").as_u64(), "{ctx}: cur mismatch");
            assert_eq!(serves, post_st.get("serves").as_u64(), "{ctx}: serves mismatch");
            assert_eq!(leader, post_st.get("leader").as_bool(), "{ctx}: leader mismatch");

            let mut rust_revs: BTreeMap<u64, String> = BTreeMap::new();
            for n in revs.numbers() {
                rust_revs.insert(n, revs.status(n).as_str().to_owned());
            }
            let mut tla_revs: BTreeMap<u64, String> = BTreeMap::new();
            for (k, v) in tla_int_fn(td.get("revs")) {
                tla_revs.insert(k, v.get("result").as_str().to_owned());
            }
            assert_eq!(rust_revs, tla_revs, "{ctx}: revs mismatch");

            let tla_ended: Vec<(u64, String)> = td
                .get("ended")
                .as_arr()
                .iter()
                .map(|p| {
                    let a = p.as_arr();
                    (a[0].as_u64(), a[1].as_str().to_owned())
                })
                .collect();
            assert_eq!(ended, tla_ended, "{ctx}: ended mismatch");

            // C1 invariants
            if cur != 0 {
                assert_eq!(
                    rust_revs.get(&cur).map(String::as_str),
                    Some("converged"),
                    "{ctx}: CurrentConverged violated"
                );
                assert!(
                    !ended
                        .iter()
                        .any(|(n, ph)| *n == cur && (ph == "rolled_back" || ph == "abandoned")),
                    "{ctx}: CurrentCommitted violated"
                );
            }
            if leader {
                assert_eq!(serves, cur, "{ctx}: ServesCurrent violated");
            }
        }
    }

    println!(
        "ok    tlc->rust convergence {cfg_name}: {} traces, {} steps, actions=({}), 0 mismatches",
        traces.len(),
        total_steps,
        actions_seen.into_iter().collect::<Vec<_>>().join(",")
    );
}

fn main() {
    let mode = std::env::args().nth(1).expect("mode: convergence|revisions");
    let json_path = std::env::args().nth(2).expect("JSON path");
    let aux_path = std::env::args().nth(3).expect("aux path");
    let raw = fs::read_to_string(&json_path).expect("read JSON");
    let root = JParser::new(&raw).parse();
    match mode.as_str() {
        "convergence" => run_convergence_replay(&root, Path::new(&aux_path)),
        "revisions" => run_revisions_replay(&root, Path::new(&aux_path)),
        other => panic!("unknown mode {other:?}"),
    }
}
"""


def compile_convergence_driver(
    deps_tuple: tuple[Path, Path, Path, Path],
    tmp_path: Path,
) -> Path:
    spec = shared_drive.ReplaySpec(
        name="convergence",
        model_dir="tools/verification/convergence",
        configs=(),
        core_modules=("collections", "machine"),
        core_dirs=("updater",),
        driver_rs=CONVERGENCE_DRIVER_RS,
    )
    return shared_drive.compile_driver(spec, deps_tuple, tmp_path)


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Bidirectional TLC -> Rust cross-check for convergence (`Updater` & `Revisions`)."
    )
    ap.add_argument("--seed", type=int, default=12345)
    ap.add_argument("--deps-dir", type=Path, default=None)
    ap.add_argument(
        "--skip-steps-verify",
        action="store_true",
        help="Skip secondary TLC `Updater.tla` `Act` cross-check of exported Rust outputs",
    )
    args = ap.parse_args()

    deps_tuple = shared_hazards.find_compatible_verus_deps(args.deps_dir)
    rc = 0

    with tempfile.TemporaryDirectory(prefix="tlc-drive-convergence-") as tmp:
        tmp_path = Path(tmp)
        drv_bin = compile_convergence_driver(deps_tuple, tmp_path)
        all_transitions: list[dict[str, Any]] = []

        for idx, entry in enumerate(CONVERGENCE_CONFIGS):
            cfg = entry["config"]
            traces = tlc_sim.simulate(
                MODEL_DIR,
                cfg,
                num=entry["num"],
                depth=entry["depth"],
                seed=args.seed + idx,
            )
            sim_json = tmp_path / f"{cfg}.json"
            sim_json.write_text(
                json.dumps(
                    {
                        "config": cfg,
                        "max_events": entry["max_events"],
                        "info": entry["info"],
                        "relaunch": entry["relaunch"],
                        "refusals": entry["refusals"],
                        "plan": entry["plan"],
                        "traces": traces,
                    }
                )
            )
            export_jsonl = tmp_path / f"{cfg}.transitions.jsonl"
            res = subprocess.run(
                [str(drv_bin), "convergence", str(sim_json), str(export_jsonl)],
                capture_output=True,
                text=True,
            )
            if res.stdout.strip():
                print(res.stdout.strip())
            if res.returncode != 0:
                print(f"FAIL  tlc->rust convergence {cfg}:\n{res.stderr}", file=sys.stderr)
                rc = 1
                continue
            for line in export_jsonl.read_text().splitlines():
                if line.strip():
                    all_transitions.append(json.loads(line))

        # Cross-verify EVERY Rust-emitted `out` and `post` sequence directly against
        # `Updater.tla`'s `Act(pre, input, refuse)` via `steps.py` (guarantees
        # item-for-item identical outputs including `Publish`, `KeepWeights`, `Claim`).
        if rc == 0 and not args.skip_steps_verify and all_transitions:
            steps_work = tmp_path / "steps-check"
            steps_work.mkdir(parents=True, exist_ok=True)
            bad = convergence_steps.check("tlc->rust outputs", all_transitions, str(steps_work))
            if bad:
                print(
                    f"FAIL  tlc->rust convergence Updater.tla out-check: {bad} / {len(all_transitions)} mismatches",
                    file=sys.stderr,
                )
                rc = 1
            else:
                print(
                    f"ok    tlc->rust convergence Updater.tla: {len(all_transitions)} daemon transitions verified item-for-item (out + post)"
                )

        # Replay `MC_Revisions` (20 traces, depth 30) on a real filesystem `Revisions` state dir.
        rev_cfg = REVISIONS_CONFIG["config"]
        rev_traces = tlc_sim.simulate(
            MODEL_DIR,
            rev_cfg,
            num=REVISIONS_CONFIG["num"],
            depth=REVISIONS_CONFIG["depth"],
            seed=args.seed + 100,
        )
        rev_json = tmp_path / f"{rev_cfg}.json"
        rev_json.write_text(json.dumps({"config": rev_cfg, "traces": rev_traces}))
        rev_dir = tmp_path / "revisions-fs"
        rev_dir.mkdir(parents=True, exist_ok=True)
        res_rev = subprocess.run(
            [str(drv_bin), "revisions", str(rev_json), str(rev_dir)],
            capture_output=True,
            text=True,
        )
        if res_rev.stdout.strip():
            print(res_rev.stdout.strip())
        if res_rev.returncode != 0:
            print(f"FAIL  tlc->rust convergence {rev_cfg}:\n{res_rev.stderr}", file=sys.stderr)
            rc = 1

    return rc


if __name__ == "__main__":
    raise SystemExit(main())
