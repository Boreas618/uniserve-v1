#!/usr/bin/env python3
"""TLC -> Rust: behaviours of the models drive the shipped `Scheduler` and `Executor`.

- `model/Scheduler.tla` (`MC_Core`, `MC_Window`) against `evoserve_core::scheduler::Scheduler`:
  each step of a TLC behaviour (`tlc_sim.simulate`) is read as the input it takes (`as_inputs`:
  the action's parameters follow from the states before and after it, since TLC names only the
  action), fed to the shipped scheduler, and the state it reaches is compared with the model's
  (`known`, `pending`, `group`, `inflight`, `idle`, `queue`, `step`, `refused`, and `Ready`),
  item for item with its outputs; in every state reached, `Scheduler::accepts` is compared with
  the decision's judgment of the whole step (R4, `core_rs.incremental`).
- `model/KvExecutor.tla` (`MC_Executor`) against `evoserve_core::scheduler::Executor`.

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
sys.path.append(str(HERE))
import core_rs  # noqa: E402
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

# ---------------------------------------------------------------------------
# `Scheduler.tla` behaviours as the scheduler's inputs
# ---------------------------------------------------------------------------


def config_constants(config: str) -> dict[str, Any]:
    """The constants of `configs/<config>.cfg` the replay needs."""
    text = (MODEL_DIR / "configs" / f"{config}.cfg").read_text()

    def value(name: str) -> Any:
        found = re.search(rf"^\s*{name}\s*=\s*(.+)$", text, re.M)
        if not found:
            raise ValueError(f"{config}.cfg states no {name}")
        return tlc_sim.parse_tla_value(found.group(1).strip())

    return {
        "requests": sorted(value("Requests")["$set"]),
        "groups": sorted(value("Groups")["$set"]),
        **{
            key: value(name)
            for key, name in (
                ("queue_depth", "QueueDepth"),
                ("call_window", "CallWindow"),
                ("tokens", "TokenBudget"),
                ("works", "RequestBudget"),
                ("stall", "Stall"),
                ("max_pending", "MaxPending"),
                ("max_refused", "MaxRefused"),
            )
        },
    }


def as_fn(value: Any) -> dict[Any, Any]:
    """A TLA+ function as TLC prints it (`(k :> v @@ ...)`, a record, or a sequence)."""
    if isinstance(value, dict) and "$fn" in value:
        return dict(value["$fn"])
    if isinstance(value, list):
        return {i + 1: v for i, v in enumerate(value)}
    return dict(value)


class State:
    """One state of a `Scheduler.tla` behaviour, its requests by name and its groups by id."""

    def __init__(self, raw: dict[str, Any], meta: dict[str, Any]):
        self.meta = meta
        self.known = set(raw["known"]["$set"])
        self.pending = as_fn(raw["pending"])
        self.group = as_fn(raw["group"])
        self.inflight = as_fn(raw["inflight"])
        self.idle = as_fn(raw["idle"])
        self.fresh = as_fn(raw["fresh"])
        self.queue = {g: list(q) for g, q in as_fn(raw["queue"]).items()}
        self.step = raw["step"]
        self.refused = raw["refused"]

    def free(self, g: int) -> bool:
        return len(self.queue[g]) < self.meta["queue_depth"]

    def ready(self, r: str) -> bool:
        room = (
            any(self.free(g) for g in self.queue)
            if self.group[r] == -1
            else self.free(self.group[r])
        )
        return (
            r in self.known
            and self.pending[r] > 0
            and self.inflight[r] < self.meta["call_window"]
            and room
        )

    def expect(self, ids: dict[str, int]) -> dict[str, Any]:
        """The state the shipped scheduler must reach: its requests ascending by id."""
        requests = [
            [
                ids[r],
                self.pending[r],
                None if self.group[r] == -1 else self.group[r],
                self.inflight[r],
                self.idle[r],
            ]
            for r in sorted(self.known, key=ids.get)
        ]
        queues = [
            [
                [b["step"], sorted(ids[m] for m in b["members"]["$set"])]
                for b in self.queue[g]
            ]
            for g in self.meta["groups"]
        ]
        ready = sorted(ids[r] for r in self.known if self.ready(r))
        return {
            "requests": requests,
            "queues": queues,
            "step": self.step,
            "refused": self.refused,
            "ready": ready,
        }

    def as_input(
        self, action: str, post: State, ids: dict[str, int]
    ) -> dict[str, Any]:
        """The scheduler's input a step of `action` from `self` to `post` takes.

        The input carries the outputs the scheduler must give for it.
        """
        names = self.meta["requests"]
        if action == "Demand":
            changed = [
                r
                for r in names
                if (r in self.known) != (r in post.known)
                or self.pending[r] != post.pending[r]
                or self.fresh[r] != post.fresh[r]
            ]
            # A restatement of what a held request already has changes nothing.
            r = changed[0] if changed else sorted(post.known)[0]
            assert len(changed) <= 1, changed
            return {
                "kind": "demand",
                "request": ids[r],
                "pending": post.pending[r],
            }
        if action == "Dropped":
            gone = [
                r for r in names if r in self.known and r not in post.known
            ]
            # A drop of a request the scheduler does not hold changes nothing.
            r = (
                gone[0]
                if gone
                else next(r for r in names if r not in self.known)
            )
            return {"kind": "dropped", "request": ids[r]}
        if action == "Answer":
            mentioned = [
                r for r in names if post.inflight[r] == self.inflight[r] + 1
            ]
            batches = {}
            for r in mentioned:
                batches.setdefault(post.group[r], []).append([ids[r], 1])
            batches = [[g, batches[g]] for g in sorted(batches)]
            stalled = [
                r
                for r in names
                if self.ready(r)
                and r not in mentioned
                and min(self.idle[r] + 1, self.meta["stall"] + 1)
                > self.meta["stall"]
            ]
            return {
                "kind": "decide",
                "batches": batches,
                "step": self.step,
                "stalled": ids[min(stalled, key=ids.get)] if stalled else None,
            }
        if action == "PickRefused":
            # A lent answer the decision refuses: a request whose steps run on one group placed on
            # another (`Pinned`), else one token more than its statement (`BeyondPending`).
            ready = [r for r in names if self.ready(r)]
            for r in ready:
                others = [
                    g
                    for g in self.meta["groups"]
                    if g != self.group[r] and self.free(g)
                ]
                if self.group[r] != -1 and others:
                    return {
                        "kind": "refuse",
                        "batches": [[others[0], [[ids[r], 1]]]],
                        "fault": {
                            "name": "Pinned",
                            "request": ids[r],
                            "group": others[0],
                        },
                    }
            r = ready[0]
            g = (
                self.group[r]
                if self.group[r] != -1
                else next(g for g in self.meta["groups"] if self.free(g))
            )
            tokens = self.pending[r] + 1
            return {
                "kind": "refuse",
                "batches": [[g, [[ids[r], tokens]]]],
                "fault": {
                    "name": "BeyondPending",
                    "request": ids[r],
                    "tokens": tokens,
                    "pending": self.pending[r],
                },
            }
        if action == "Finish":
            g = next(
                g
                for g in self.meta["groups"]
                if len(post.queue[g]) == len(self.queue[g]) - 1
            )
            return {
                "kind": "finish",
                "group": g,
                "step": self.queue[g][0]["step"],
            }
        if action == "FinishStale":
            # A report of the step the next decision launches under: no batch of it is in flight.
            return {
                "kind": "stale",
                "group": self.meta["groups"][0],
                "step": self.step,
            }
        raise ValueError(f"unhandled Scheduler.tla action {action}")


ACTIONS = (
    "Demand",
    "Dropped",
    "Answer",
    "PickRefused",
    "Finish",
    "FinishStale",
)
MODEL_LINES = (MODEL_DIR / "model" / "Scheduler.tla").read_text().splitlines()


def action_of(step: dict[str, Any]) -> str:
    """The action of a TLC step.

    TLC names a step under a quantifier of `Next` by `Next`; its line in `Scheduler.tla` is the
    disjunct that names the action.
    """
    if step["action"] != "Next":
        return step["action"]
    line = MODEL_LINES[step["line"] - 1]
    named = [a for a in ACTIONS if re.search(rf"\b{a}\(", line)]
    if len(named) != 1:
        raise ValueError(
            f"Scheduler.tla line {step['line']} names no single action: {line!r}"
        )
    return named[0]


def as_inputs(
    trace: list[dict[str, Any]], meta: dict[str, Any]
) -> list[dict[str, Any]]:
    """A TLC behaviour as the scheduler's inputs, each with the state it must reach."""
    ids = {r: i + 1 for i, r in enumerate(meta["requests"])}
    states = [State(step["state"], meta) for step in trace]
    steps = [
        {
            "action": "Init",
            "input": {"kind": "init"},
            "expect": states[0].expect(ids),
        }
    ]
    for i in range(1, len(trace)):
        action = action_of(trace[i])
        steps.append(
            {
                "action": action,
                "input": states[i - 1].as_input(action, states[i], ids),
                "expect": states[i].expect(ids),
            }
        )
    return steps


SCHEDULER_DRIVER_RS = (
    shared_tlc_drive.RUST_JSON_PARSER
    + core_rs.COMMON_RS
    + r"""
fn batches_of(v: &JVal) -> Vec<Batch> {
    v.as_arr()
        .iter()
        .map(|b| {
            let b = b.as_arr();
            Batch {
                group: b[0].as_u64() as GroupId,
                work: b[1]
                    .as_arr()
                    .iter()
                    .map(|w| Work { request: w.as_arr()[0].as_u64(), tokens: w.as_arr()[1].as_u64() as u32 })
                    .collect(),
            }
        })
        .collect()
}

fn fault_of(v: &JVal) -> Fault {
    let request = v.get("request").as_u64();
    match v.get("name").as_str() {
        "Pinned" => Fault::Pinned { request, group: v.get("group").as_u64() as GroupId },
        "BeyondPending" => Fault::BeyondPending {
            request,
            tokens: v.get("tokens").as_u64() as u32,
            pending: v.get("pending").as_u64() as u32,
        },
        other => panic!("unexpected fault {other}"),
    }
}

/// The scheduler's state against the model's: `idle` capped at `Stall + 1` and `refused` at
/// `MaxRefused`, as the model caps them.
fn assert_state(s: &Scheduler, expect: &JVal, stall: u32, max_refused: u64, ctx: &str) {
    s.check_invariants().unwrap_or_else(|e| panic!("{ctx}: check_invariants: {e}"));
    let got = snapshot(s);
    let requests: Vec<(RequestId, u32, Option<GroupId>, u32, u32)> = expect
        .get("requests")
        .as_arr()
        .iter()
        .map(|r| {
            let r = r.as_arr();
            let group = match &r[2] {
                JVal::Null => None,
                g => Some(g.as_u64() as GroupId),
            };
            (r[0].as_u64(), r[1].as_u64() as u32, group, r[3].as_u64() as u32, r[4].as_u64() as u32)
        })
        .collect();
    let capped: Vec<_> = got.requests.iter().map(|&(id, p, g, f, idle)| (id, p, g, f, idle.min(stall + 1))).collect();
    assert_eq!(capped, requests, "{ctx}: requests (id, pending, group, inflight, idle)");
    let queues: Vec<Vec<(u64, Vec<RequestId>)>> = expect
        .get("queues")
        .as_arr()
        .iter()
        .map(|q| {
            q.as_arr()
                .iter()
                .map(|b| {
                    let b = b.as_arr();
                    (b[0].as_u64(), b[1].as_arr().iter().map(|m| m.as_u64()).collect())
                })
                .collect()
        })
        .collect();
    let sorted: Vec<Vec<(u64, Vec<RequestId>)>> = got
        .queues
        .iter()
        .map(|q| q.iter().map(|(step, m)| { let mut m = m.clone(); m.sort(); (*step, m) }).collect())
        .collect();
    assert_eq!(sorted, queues, "{ctx}: queues");
    assert_eq!(got.step, expect.get("step").as_u64(), "{ctx}: step");
    assert_eq!(got.refused.min(max_refused), expect.get("refused").as_u64(), "{ctx}: refused");
    let ready: Vec<RequestId> = expect.get("ready").as_arr().iter().map(|r| r.as_u64()).collect();
    assert_eq!(got.ready, ready, "{ctx}: Ready");
}

fn main() {
    let path = std::env::args().nth(1).expect("JSON path");
    let raw = std::fs::read_to_string(&path).expect("read JSON");
    let root = JParser::new(&raw).parse();
    let config = root.get("config").as_str().to_owned();
    let groups = root.get("groups").as_u64() as u32;
    let budget = Budget {
        tokens: root.get("tokens").as_u64() as u32,
        requests: root.get("works").as_u64() as u32,
        queue_depth: root.get("queue_depth").as_u64() as u32,
        call_window: root.get("call_window").as_u64() as u32,
    };
    let stall = root.get("stall").as_u64() as u32;
    let max_refused = root.get("max_refused").as_u64();
    let max_tokens = root.get("max_pending").as_u64() as u32;

    let traces = root.get("traces").as_arr();
    let mut steps = 0usize;
    let mut launches = 0usize;
    let mut judged = 0usize;
    let mut actions: BTreeMap<String, usize> = BTreeMap::new();

    for (ti, trace) in traces.iter().enumerate() {
        let mut s = Scheduler::new(groups, budget, stall);
        let mut launched: BTreeMap<GroupId, VecDeque<Launch>> = BTreeMap::new();

        for (si, step) in trace.as_arr().iter().enumerate() {
            let action = step.get("action").as_str();
            let input = step.get("input");
            let ctx = format!("{config} trace#{ti} step#{si} {action}");
            *actions.entry(action.to_owned()).or_default() += 1;
            steps += 1;

            let before = snapshot(&s);
            let outputs = match input.get("kind").as_str() {
                "init" => Vec::new(),
                "demand" => {
                    s.take(Input::Demand {
                        request: input.get("request").as_u64(),
                        pending: input.get("pending").as_u64() as u32,
                    });
                    drain(&mut s)
                }
                "dropped" => {
                    s.take(Input::Dropped { request: input.get("request").as_u64() });
                    drain(&mut s)
                }
                "decide" | "refuse" => {
                    let batches = batches_of(input.get("batches"));
                    assert!(lends(&s, &batches), "{ctx}: the decision lends no answer {batches:?}");
                    let mut lent = true;
                    s.decide(|requests, groups| picks(requests, groups, &batches, &mut lent));
                    drain(&mut s)
                }
                "finish" => {
                    let group = input.get("group").as_u64() as GroupId;
                    let launch = launched
                        .get_mut(&group)
                        .and_then(|q| q.pop_front())
                        .unwrap_or_else(|| panic!("{ctx}: no batch in flight on group {group}"));
                    assert_eq!(launch.step(), input.get("step").as_u64(), "{ctx}: the oldest launch's step");
                    s.take(launch.finished());
                    drain(&mut s)
                }
                "stale" => {
                    s.take(recorded::finished(input.get("step").as_u64(), input.get("group").as_u64() as GroupId));
                    drain(&mut s)
                }
                other => panic!("{ctx}: unknown input {other}"),
            };

            // The outputs the model's step gives, item for item.
            let mut expected: Vec<Out> = Vec::new();
            match input.get("kind").as_str() {
                "decide" => {
                    if let JVal::Int(r) = input.get("stalled") {
                        let id = *r as RequestId;
                        let idle = before.request(id).map_or(0, |r| r.3);
                        expected.push(Out::Fault(Fault::Stalled { request: id, steps: idle + 1 }));
                    }
                    for batch in batches_of(input.get("batches")) {
                        expected.push(Out::Launch(input.get("step").as_u64(), batch));
                    }
                }
                "refuse" => expected.push(Out::Fault(fault_of(input.get("fault")))),
                _ => {}
            }
            let mut got: Vec<Out> = Vec::new();
            for output in outputs {
                match output {
                    Output::Launch(launch) => {
                        got.push(Out::Launch(launch.step(), launch.batch().clone()));
                        launches += 1;
                        launched.entry(launch.group()).or_default().push_back(launch);
                    }
                    Output::Fault(fault) => got.push(Out::Fault(fault)),
                }
            }
            assert_eq!(got, expected, "{ctx}: outputs");

            assert_state(&s, step.get("expect"), stall, max_refused, &ctx);
            judged += incremental(&s, groups, max_tokens).unwrap_or_else(|e| panic!("{ctx}: R4: {e}"));
        }
    }

    let actions: Vec<String> = actions.iter().map(|(a, n)| format!("{a} {n}")).collect();
    println!(
        "ok    tlc->rust scheduler {config}: {} traces, {steps} steps ({}), {launches} launches, {judged} accepts judgments, 0 mismatches",
        traces.len(),
        actions.join(", ")
    );
}

/// An output as the replay compares it: a launch's step and batch, or a fault.
#[derive(Debug, PartialEq)]
enum Out {
    Launch(u64, Batch),
    Fault(Fault),
}
"""
)

# ---------------------------------------------------------------------------
# `KvExecutor.tla` behaviours against `Executor`
# ---------------------------------------------------------------------------

EXECUTOR_DRIVER_RS = (
    shared_tlc_drive.RUST_JSON_PARSER
    + r"""
use std::collections::{BTreeMap, BTreeSet};
use evoserve_core::machine::{Machine, drain};
use evoserve_core::scheduler::{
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
/// against `KvExecutor.tla` without altering `core/src/scheduler.rs`.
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
)


# Each replay: its driver, the configurations it simulates (traces, depth), and the JSON a trace
# set becomes.
REPLAYS = {
    "scheduler": (
        SCHEDULER_DRIVER_RS,
        (("MC_Core", 25, 30), ("MC_Window", 25, 30)),
        lambda cfg, traces: dict(
            config_constants(cfg),
            config=cfg,
            groups=len(config_constants(cfg)["groups"]),
            traces=[as_inputs(t, config_constants(cfg)) for t in traces],
        ),
    ),
    "executor": (
        EXECUTOR_DRIVER_RS,
        (("MC_Executor", 30, 40),),
        lambda cfg, traces: {"config": cfg, "traces": traces},
    ),
}


def run_replay(
    name: str, deps_tuple: tuple[Path, Path, Path, Path], seed: int
) -> int:
    driver_rs, configs, payload = REPLAYS[name]
    spec = shared_tlc_drive.ReplaySpec(
        name=name,
        model_dir="tools/verification/scheduler",
        configs=configs,
        roots=("scheduler",),
        driver_rs=driver_rs,
    )
    with tempfile.TemporaryDirectory(prefix=f"tlc-drive-{name}-") as tmp:
        tmp_path = Path(tmp)
        driver = shared_tlc_drive.compile_driver(spec, deps_tuple, tmp_path)
        rc = 0
        for idx, (cfg, num, depth) in enumerate(configs):
            traces = tlc_sim.simulate(
                MODEL_DIR, cfg, num=num, depth=depth, seed=seed + idx
            )
            sim_json = tmp_path / f"{cfg}.json"
            sim_json.write_text(json.dumps(payload(cfg, traces)))
            res = subprocess.run(
                [str(driver), str(sim_json)], capture_output=True, text=True
            )
            if res.stdout.strip():
                print(res.stdout.strip())
            if res.returncode != 0:
                print(
                    f"FAIL  tlc->rust {name} {cfg}:\n{res.stderr}",
                    file=sys.stderr,
                )
                rc = 1
        return rc


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Drive the shipped Scheduler and Executor from TLC behaviours."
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
    targets = (
        ("scheduler", "executor") if args.target == "all" else (args.target,)
    )
    rc = 0
    for name in targets:
        if run_replay(name, deps_tuple, args.seed) != 0:
            rc = 1
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
