#!/usr/bin/env python3
"""Rust -> TLC: the shipped `Scheduler` and `Executor`, run and checked against their models.

Both machines are those of `core/src/scheduler.rs`.

- `Scheduler`: the shared workloads (`core_rs.workloads`) run on the shipped scheduler, and each
  run's inputs become a behaviour of `model/Scheduler.tla`: every input is the action it takes
  (`Demand`, `Dropped`, `Answer`, `PickRefused`, `Finish`, `FinishStale`; the clock is a
  stutter) with the state the scheduler reached after it. TLC walks the behaviour
  (`TraceRun.tla`, written per run) with every property of `properties/SchedulerCore.tla` as an
  invariant; a run is accepted when TLC reaches its last state with no violation. One run with a
  launch that keeps its statement must be rejected.
- `Executor`: one scripted execution exported and checked against `model/KvExecutor.tla` and
  `properties/ExecutorSafety.tla`.

Usage:
    trace.py [--work DIR] [--deps-dir DIR]
"""

from __future__ import annotations

import argparse
import copy
import importlib.util
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
MODEL_DIR = HERE.parent
VERIF_DIR = MODEL_DIR.parent
REPO = VERIF_DIR.parents[1]

sys.path.insert(0, str(VERIF_DIR))
sys.path.append(str(HERE))
import core_rs  # noqa: E402
import rust_hazards  # noqa: E402
import tlc_sim  # noqa: E402
import tool_paths as _tool_paths  # noqa: E402

TLA_TOOLS = _tool_paths.find_tla_tools()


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

EXPORTER_RS = (
    core_rs.COMMON_RS
    + core_rs.RUNS_RS
    + r"""
use evoserve_core::scheduler::{BatchSeq, Executor, ExecutorInput, ExecutorOutput, Position, Unit};

fn json_batches(batches: &[Batch]) -> String {
    let items: Vec<String> = batches
        .iter()
        .map(|b| {
            let work: Vec<String> = b.work.iter().map(|w| format!("[{},{}]", w.request, w.tokens)).collect();
            format!("[{},[{}]]", b.group, work.join(","))
        })
        .collect();
    format!("[{}]", items.join(","))
}

fn json_snapshot(s: &Snapshot) -> String {
    let requests: Vec<String> = s
        .requests
        .iter()
        .map(|&(id, pending, group, in_flight, idle)| {
            let group = group.map_or("null".to_owned(), |g| g.to_string());
            format!("[{id},{pending},{group},{in_flight},{idle}]")
        })
        .collect();
    let queues: Vec<String> = s
        .queues
        .iter()
        .map(|queue| {
            let batches: Vec<String> = queue
                .iter()
                .map(|(step, members)| {
                    let members: Vec<String> = members.iter().map(|m| m.to_string()).collect();
                    format!("[{step},[{}]]", members.join(","))
                })
                .collect();
            format!("[{}]", batches.join(","))
        })
        .collect();
    format!(
        r#"{{"requests":[{}],"queues":[{}],"step":{},"refused":{}}}"#,
        requests.join(","),
        queues.join(","),
        s.step,
        s.refused
    )
}

fn json_action(action: &Action) -> String {
    match action {
        Action::Demand(r, p) => format!(r#"{{"name":"Demand","args":[{r},{p}]}}"#),
        Action::Dropped(r) => format!(r#"{{"name":"Dropped","args":[{r}]}}"#),
        Action::Answer(b) => format!(r#"{{"name":"Answer","batches":{}}}"#, json_batches(b)),
        Action::PickRefused(b) => format!(r#"{{"name":"PickRefused","batches":{}}}"#, json_batches(b)),
        Action::Finish(s, g) => format!(r#"{{"name":"Finish","args":[{s},{g}]}}"#),
        Action::FinishStale(s, g) => format!(r#"{{"name":"FinishStale","args":[{s},{g}]}}"#),
        Action::Tick(now) => format!(r#"{{"name":"Tick","args":[{now}]}}"#),
    }
}

fn json_run(run: &Run) -> String {
    let events: Vec<String> = run
        .events
        .iter()
        .map(|e| format!(r#"{{"action":{},"post":{}}}"#, json_action(&e.action), json_snapshot(&e.post)))
        .collect();
    format!(
        r#"{{"name":"{}","groups":{},"budget":[{},{},{},{}],"stall":{},"events":[{}]}}"#,
        run.name,
        run.groups,
        run.budget.tokens,
        run.budget.requests,
        run.budget.queue_depth,
        run.budget.call_window,
        run.stall,
        events.join(",")
    )
}

"""
    + r"""
fn export_executor_trace() -> String {
    let mut exec = Executor::new(2);
    let mut events: Vec<String> = Vec::new();
    let mut owner: BTreeMap<Position, Unit> = BTreeMap::new();
    let mut pending_submitted: Vec<(Position, Unit, BatchSeq)> = Vec::new();

    let pos_name = |p: Position| if p == 0 { "p1" } else { "p2" };
    let unit_name = |u: Unit| if u == 1 { "u1" } else { "u2" };
    let rank_name = |r: u32| if r == 0 { "r1" } else { "r2" };

    // 1. Allocate(p1, u1) -> Map(0, 1)
    owner.insert(0, 1);
    exec.take(ExecutorInput::Map { position: 0, unit: 1 });
    assert!(drain(&mut exec).is_empty());
    events.push(format!(
        r#"{{"action":"Allocate","p":"{}","u":"{}","word":{},"nbatch":{}}}"#,
        pos_name(0), unit_name(1), exec.completed_word(), exec.last_batch()
    ));

    // 2. Batch (n=1)
    exec.take(ExecutorInput::HandBatch);
    assert!(drain(&mut exec).is_empty());
    events.push(format!(
        r#"{{"action":"Batch","word":{},"nbatch":{}}}"#,
        exec.completed_word(), exec.last_batch()
    ));

    // 3. Allocate(p2, u2) -> Map(1, 2)
    owner.insert(1, 2);
    exec.take(ExecutorInput::Map { position: 1, unit: 2 });
    assert!(drain(&mut exec).is_empty());
    events.push(format!(
        r#"{{"action":"Allocate","p":"{}","u":"{}","word":{},"nbatch":{}}}"#,
        pos_name(1), unit_name(2), exec.completed_word(), exec.last_batch()
    ));

    // 4. Release(p1) -> Stamp(id=1, p1, u1)
    let u = owner[&0];
    exec.take(ExecutorInput::Release { position: 0, unit: u });
    assert!(drain(&mut exec).is_empty());
    events.push(format!(
        r#"{{"action":"Release","p":"{}","word":{},"nbatch":{}}}"#,
        pos_name(0), exec.completed_word(), exec.last_batch()
    ));

    // 5. Rank 0 steps through all 4 jobs (Map p1, Batch 1, Map p2, Stamp p1).
    for _ in 0..4 {
        exec.take(ExecutorInput::RankStep { rank: 0 });
        assert!(drain(&mut exec).is_empty());
        events.push(format!(
            r#"{{"action":"Step","r":"{}","word":{},"nbatch":{}}}"#,
            rank_name(0), exec.completed_word(), exec.last_batch()
        ));
    }

    // 6. Rank 1 steps through first 3 jobs (Map p1, Batch 1, Map p2), then Stamp p1 (emits SubmitStamped!).
    for s in 0..4 {
        exec.take(ExecutorInput::RankStep { rank: 1 });
        let outs = drain(&mut exec);
        events.push(format!(
            r#"{{"action":"Step","r":"{}","word":{},"nbatch":{}}}"#,
            rank_name(1), exec.completed_word(), exec.last_batch()
        ));
        if s < 3 {
            assert!(outs.is_empty());
        } else {
            match outs.as_slice() {
                [ExecutorOutput::SubmitStamped { id, position, unit, stamp }] => {
                    assert_eq!((*id, *position, *unit, *stamp), (1, 0, 1, 1));
                    pending_submitted.push((*position, *unit, *stamp));
                    events.push(format!(
                        r#"{{"action":"Submit","job_idx":4,"p":"{}","u":"{}","s":{},"word":{},"nbatch":{}}}"#,
                        pos_name(*position), unit_name(*unit), stamp, exec.completed_word(), exec.last_batch()
                    ));
                }
                other => panic!("expected SubmitStamped, got {other:?}"),
            }
        }
    }

    // 7. Rank 0 ends batch 1 and reports -> word stays 0!
    exec.take(ExecutorInput::DeviceEnd { rank: 0 });
    assert!(drain(&mut exec).is_empty());
    events.push(format!(
        r#"{{"action":"DeviceEnd","r":"{}","word":{},"nbatch":{}}}"#,
        rank_name(0), exec.completed_word(), exec.last_batch()
    ));
    exec.take(ExecutorInput::ReportEnded { rank: 0 });
    assert!(drain(&mut exec).is_empty());
    assert_eq!(exec.completed_word(), 0);
    events.push(format!(
        r#"{{"action":"Report","r":"{}","word":{},"nbatch":{}}}"#,
        rank_name(0), exec.completed_word(), exec.last_batch()
    ));

    // 8. Rank 1 ends batch 1 and reports -> word rises to 1!
    exec.take(ExecutorInput::DeviceEnd { rank: 1 });
    assert!(drain(&mut exec).is_empty());
    events.push(format!(
        r#"{{"action":"DeviceEnd","r":"{}","word":{},"nbatch":{}}}"#,
        rank_name(1), exec.completed_word(), exec.last_batch()
    ));
    exec.take(ExecutorInput::ReportEnded { rank: 1 });
    assert_eq!(drain(&mut exec), vec![ExecutorOutput::WordAdvanced { word: 1 }]);
    assert_eq!(exec.completed_word(), 1);
    events.push(format!(
        r#"{{"action":"Report","r":"{}","word":{},"nbatch":{}}}"#,
        rank_name(1), exec.completed_word(), exec.last_batch()
    ));

    // 9. Pool Take(p1, u1, s=1) now enabled since word=1 >= 1!
    let (tp, tu, ts) = pending_submitted.remove(0);
    assert!(exec.completed_word() >= ts);
    owner.remove(&tp);
    events.push(format!(
        r#"{{"action":"Take","p":"{}","u":"{}","s":{},"word":{},"nbatch":{}}}"#,
        pos_name(tp), unit_name(tu), ts, exec.completed_word(), exec.last_batch()
    ));

    // 10. Reuse unit u1 on p1, launch Batch 2, run on both ranks, end & advance word to 2!
    owner.insert(0, 1);
    exec.take(ExecutorInput::Map { position: 0, unit: 1 });
    assert!(drain(&mut exec).is_empty());
    events.push(format!(
        r#"{{"action":"Allocate","p":"{}","u":"{}","word":{},"nbatch":{}}}"#,
        pos_name(0), unit_name(1), exec.completed_word(), exec.last_batch()
    ));

    exec.take(ExecutorInput::HandBatch);
    assert!(drain(&mut exec).is_empty());
    events.push(format!(
        r#"{{"action":"Batch","word":{},"nbatch":{}}}"#,
        exec.completed_word(), exec.last_batch()
    ));

    for rank in 0..2 {
        for _ in 0..2 {
            exec.take(ExecutorInput::RankStep { rank });
            assert!(drain(&mut exec).is_empty());
            events.push(format!(
                r#"{{"action":"Step","r":"{}","word":{},"nbatch":{}}}"#,
                rank_name(rank), exec.completed_word(), exec.last_batch()
            ));
        }
        exec.take(ExecutorInput::DeviceEnd { rank });
        assert!(drain(&mut exec).is_empty());
        events.push(format!(
            r#"{{"action":"DeviceEnd","r":"{}","word":{},"nbatch":{}}}"#,
            rank_name(rank), exec.completed_word(), exec.last_batch()
        ));
        exec.take(ExecutorInput::ReportEnded { rank });
        let outs = drain(&mut exec);
        if rank == 0 {
            assert!(outs.is_empty());
        } else {
            assert_eq!(outs, vec![ExecutorOutput::WordAdvanced { word: 2 }]);
        }
        events.push(format!(
            r#"{{"action":"Report","r":"{}","word":{},"nbatch":{}}}"#,
            rank_name(rank), exec.completed_word(), exec.last_batch()
        ));
    }

    exec.check().unwrap();
    format!("[{}]", events.join(","))
}

"""
    + r"""
fn main() {
    let out_dir = std::env::args().nth(1).expect("output dir");
    let runs: Vec<String> = workloads().iter().map(json_run).collect();
    std::fs::write(format!("{out_dir}/scheduler.json"), format!("[{}]", runs.join(","))).expect("write scheduler.json");
    std::fs::write(format!("{out_dir}/executor.json"), export_executor_trace()).expect("write executor.json");
}
"""
)


def request_name(request: int) -> str:
    return f"r{request}"


def tla_set(items) -> str:
    return "{" + ", ".join(items) + "}"


def tla_fn(pairs: list[tuple[str, str]]) -> str:
    """A function as `(k1 :> v1 @@ k2 :> v2)`."""
    return "(" + " @@ ".join(f"{k} :> {v}" for k, v in pairs) + ")"


def tla_answer(batches) -> str:
    """An answer `<<[group |-> g, work |-> <<[req |-> r, tokens |-> t], ...>>], ...>>`."""
    items = []
    for group, work in batches:
        works = ", ".join(
            f'[req |-> "{request_name(r)}", tokens |-> {t}]' for r, t in work
        )
        items.append(f"[group |-> {group}, work |-> <<{works}>>]")
    return "<<" + ", ".join(items) + ">>"


def tla_post(post, requests: list[int], groups: int, stall: int) -> str:
    """The primed variables equal to the scheduler's state after an input.

    `idle` is capped at `Stall + 1`, as `IncIdle` caps it.
    """
    held = {r[0]: r for r in post["requests"]}

    def field(index: int, absent: str, show=str) -> str:
        return tla_fn(
            [
                (
                    f'"{request_name(r)}"',
                    show(held[r][index]) if r in held else absent,
                )
                for r in requests
            ]
        )

    queues = []
    for g in range(groups):
        flights = ", ".join(
            f"[step |-> {step}, members |-> {tla_set(chr(34) + request_name(m) + chr(34) for m in members)}]"
            for step, members in post["queues"][g]
        )
        queues.append((str(g), f"<<{flights}>>"))
    return " /\\ ".join(
        [
            f"known' = {tla_set(chr(34) + request_name(r) + chr(34) for r in sorted(held))}",
            f"pending' = {field(1, '0')}",
            f"group' = {field(2, 'None', lambda g: 'None' if g is None else str(g))}",
            f"inflight' = {field(3, '0')}",
            f"idle' = {field(4, '0', lambda i: str(min(i, stall + 1)))}",
            f"queue' = {tla_fn(queues)}",
            f"step' = {post['step']}",
            f"refused' = {post['refused']}",
        ]
    )


def tla_action(action) -> tuple[str, str | None]:
    """The model's action an input takes, and the answer it puts, if any."""
    name = action["name"]
    args = action.get("args", [])
    if name == "Demand":
        return f'Demand("{request_name(args[0])}", {args[1]})', None
    if name == "Dropped":
        return f'Dropped("{request_name(args[0])}")', None
    if name in ("Answer", "PickRefused"):
        answer = tla_answer(action["batches"])
        return f"{name}({answer})", answer
    if name in ("Finish", "FinishStale"):
        return f"{name}({args[0]}, {args[1]})", None
    if name == "Tick":
        return "UNCHANGED vars", None
    raise ValueError(f"unknown action {name}")


def build_module(run) -> tuple[str, str, int]:
    """`TraceRun.tla` and `TraceRun.cfg` of one run, and the number of states its behaviour has."""
    events = run["events"]
    groups, stall = run["groups"], run["stall"]
    tokens, works, depth, window = run["budget"]
    requests = sorted(
        {
            e["action"]["args"][0]
            for e in events
            if e["action"]["name"] in ("Demand", "Dropped")
        }
        | {
            w[0]
            for e in events
            for b in e["action"].get("batches", [])
            for w in b[1]
        }
    )
    answers: set[str] = set()
    branches = []
    for index, event in enumerate(events):
        action, answer = tla_action(event["action"])
        if answer is not None:
            answers.add(answer)
        post = tla_post(event["post"], requests, groups, stall)
        branches.append(
            f"    \\/ t = {index} /\\ {action} /\\ {post} /\\ t' = {index + 1}"
        )

    demanded = [
        e["action"]["args"][1]
        for e in events
        if e["action"]["name"] == "Demand"
    ]
    launched = sum(1 for e in events if e["action"]["name"] == "Answer")
    refused = max([e["post"]["refused"] for e in events] or [0])
    module = "\n".join(
        [
            "---- MODULE TraceRun ----",
            "EXTENDS SchedulerCore, TLC",
            "VARIABLE t",
            f"TAnswers == {tla_set(sorted(answers) or ['<<>>'])}",
            "TraceInit == Init /\\ t = 0",
            "TraceNext ==",
            *branches,
            "TraceSpec == TraceInit /\\ [][TraceNext]_<<vars, t>>",
            "====",
            "",
        ]
    )
    config = "\n".join(
        [
            "SPECIFICATION TraceSpec",
            "CONSTANTS",
            f"    Requests = {tla_set(chr(34) + request_name(r) + chr(34) for r in requests)}",
            f"    Groups = {tla_set(str(g) for g in range(groups))}",
            f"    QueueDepth = {depth}",
            f"    CallWindow = {window}",
            f"    TokenBudget = {tokens}",
            f"    RequestBudget = {works}",
            f"    Stall = {stall}",
            f"    MaxPending = {max(demanded or [1])}",
            f"    MaxSteps = {launched + 1}",
            f"    MaxRefused = {refused + 1}",
            "    Answers <- TAnswers",
            "    Hazards = {}",
            "INVARIANTS",
            "    TypeOK",
            "    Depth Window Isolation Order FromCandidates InOrder Stated Watchdog Incremental",
            "CHECK_DEADLOCK FALSE",
            "",
        ]
    )
    return module, config, len(events) + 1


def check_run(run, work: Path, expect_accept: bool = True) -> tuple[bool, str]:
    """TLC walks one run's behaviour; an accepted run reaches all its states with no error."""
    module, config, states = build_module(run)
    case = work / run["name"]
    case.mkdir(parents=True, exist_ok=True)
    (case / "TraceRun.tla").write_text(module)
    (case / "TraceRun.cfg").write_text(config)
    env = dict(
        os.environ,
        TLC_CONFIGS=str(case),
        TLC_LOGS=str(case),
        TLC_STATES=str(case),
        TLC_WORKERS="1",
        TLC_HEAP=os.environ.get("TLC_HEAP", "2g"),
    )
    res = subprocess.run(
        [str(HERE / "tlc.sh"), "TraceRun"],
        env=env,
        capture_output=True,
        text=True,
    )
    log = case / "TraceRun.log"
    out = log.read_text() if log.exists() else res.stdout + res.stderr
    found = re.search(r"(\d+) distinct states found", out)
    distinct = int(found.group(1)) if found else -1
    accepted = (
        res.returncode == 0
        and "No error has been found" in out
        and distinct == states
    )
    # A rejection is TLC's search ending short of the run's last state, not a module that failed
    # to parse or check.
    rejected = res.returncode == 0 and 0 < distinct < states
    kind = "pos" if expect_accept else "neg"
    events = states - 1
    if accepted if expect_accept else rejected:
        verdict = (
            "accepted"
            if accepted
            else f"rejected at state {distinct} of {states}"
        )
        return (
            True,
            f"ok    rust->tlc scheduler [{kind}] {run['name']}: {verdict} ({events} inputs)",
        )
    errors = [line for line in out.splitlines() if line.startswith("Error")]
    return False, (
        f"FAIL  rust->tlc scheduler [{kind}] {run['name']}: rc={res.returncode}, {distinct}/{states} "
        f"states, {errors[:2]}; log {log}"
    )


def keeps_statement(run):
    """The run with its first launch keeping the statement it used: no behaviour of the model."""
    tampered = copy.deepcopy(run)
    tampered["name"] = f"{run['name']}-keeps-statement"
    for event in tampered["events"]:
        if event["action"]["name"] == "Answer" and event["action"]["batches"]:
            launched = event["action"]["batches"][0][1][0][0]
            for record in event["post"]["requests"]:
                if record[0] == launched:
                    record[1] = 1
            return tampered
    raise ValueError(f"run {run['name']} launches nothing")


def check_executor_trace_tlc(
    work: Path, events: list[dict]
) -> tuple[bool, str]:
    """Generate a TLA+ trace-replay module extending `ExecutorSafety` and check it with TLC."""
    branches: list[str] = []
    for idx, ev in enumerate(events):
        act = ev["action"]
        if act == "Allocate":
            act_expr = f'Allocate("{ev["p"]}", "{ev["u"]}")'
        elif act == "Release":
            act_expr = f'Release("{ev["p"]}")'
        elif act == "Batch":
            act_expr = "Batch"
        elif act == "Step":
            act_expr = f'Step("{ev["r"]}")'
        elif act == "Submit":
            act_expr = f"Submit({ev['job_idx']})"
        elif act == "DeviceEnd":
            act_expr = f'DeviceEnd("{ev["r"]}")'
        elif act == "Report":
            act_expr = f'Report("{ev["r"]}")'
        elif act == "Take":
            act_expr = (
                f'Take([p |-> "{ev["p"]}", u |-> "{ev["u"]}", s |-> {ev["s"]}])'
            )
        else:
            raise ValueError(f"unknown executor trace action {act}")
        branches.append(
            f"    \\/ (step = {idx} /\\ {act_expr} /\\ word' = {ev['word']} /\\ nbatch' = {ev['nbatch']})"
        )

    module = "MC_ExecTrace"
    tla_src = (
        f"---- MODULE {module} ----\n"
        "EXTENDS ExecutorSafety, TLC\n"
        "VARIABLE step\n"
        "traceVars == <<vars, step>>\n"
        "TraceInit == Init /\\ step = 0\n"
        "TraceAction ==\n" + "\n".join(branches) + "\n"
        "TraceStep ==\n"
        f"    /\\ step < {len(events)}\n"
        "    /\\ step' = step + 1\n"
        "    /\\ TraceAction\n"
        "TraceSpec == TraceInit /\\ [][TraceStep]_traceVars\n"
        "====\n"
    )
    cfg_src = (
        "SPECIFICATION TraceSpec\n"
        "CONSTANTS\n"
        '    Ranks = {"r1", "r2"}\n'
        '    Positions = {"p1", "p2"}\n'
        '    Units = {"u1", "u2"}\n'
        "    MaxBatch = 3\n"
        "    MaxJobs = 8\n"
        "    Hazards = {}\n"
        "INVARIANTS\n"
        "    TypeOK\n"
        "    Mapped Stamped Completed Isolated\n"
        "PROPERTIES\n"
        "    Rising\n"
        "CHECK_DEADLOCK FALSE\n"
    )
    (work / f"{module}.tla").write_text(tla_src)
    (work / f"{module}.cfg").write_text(cfg_src)

    java = tlc_sim.find_java()
    lib = f"{MODEL_DIR / 'model'}:{MODEL_DIR / 'properties'}"
    res = subprocess.run(
        [
            java,
            "-Xmx2g",
            f"-DTLA-Library={lib}",
            "-cp",
            str(TLA_TOOLS / "tla2tools.jar"),
            "tlc2.TLC",
            "-workers",
            "1",
            "-noGenerateSpecTE",
            "-metadir",
            str(work / "exec_states"),
            "-config",
            f"{module}.cfg",
            f"{module}.tla",
        ],
        cwd=work,
        capture_output=True,
        text=True,
    )
    out = res.stdout + res.stderr
    expected_states = len(events) + 1
    m_dist = re.search(r"(\d+) distinct states found", out)
    distinct = int(m_dist.group(1)) if m_dist else -1
    if (
        res.returncode == 0
        and "Model checking completed. No error has been found." in out
        and distinct == expected_states
    ):
        return (
            True,
            f"ok    rust->tlc executor: {len(events)} steps matched KvExecutor!Next & ExecutorSafety ({distinct} states)",
        )
    return (
        False,
        f"FAIL  rust->tlc executor: expected {expected_states} states & 0 errors, got rc={res.returncode}, distinct={distinct}\n{out[-1200:]}",
    )


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Export the shipped Scheduler and Executor runs and check them with TLC."
    )
    ap.add_argument("--work", type=Path, default=None)
    ap.add_argument("--deps-dir", type=Path, default=None)
    args = ap.parse_args()

    deps_tuple = rust_hazards.find_compatible_verus_deps(args.deps_dir)
    spec = shared_tlc_drive.ReplaySpec(
        name="scheduler-trace",
        model_dir="tools/verification/scheduler",
        configs=(),
        roots=("scheduler",),
        driver_rs=EXPORTER_RS,
    )

    with tempfile.TemporaryDirectory(prefix="sched-rust-trace-") as tmp:
        work = args.work or Path(tmp)
        work.mkdir(parents=True, exist_ok=True)
        exporter = shared_tlc_drive.compile_driver(spec, deps_tuple, work)
        res = subprocess.run(
            [str(exporter), str(work)], capture_output=True, text=True
        )
        if res.returncode != 0:
            print(
                f"FAIL  rust->tlc exporter failed:\n{res.stderr}",
                file=sys.stderr,
            )
            return 1

        all_ok = True
        runs = json.loads((work / "scheduler.json").read_text())
        cases = [(run, True) for run in runs] + [
            (keeps_statement(runs[0]), False)
        ]
        for run, expect_accept in cases:
            ok, msg = check_run(run, work / "runs", expect_accept)
            print(msg)
            all_ok &= ok

        events = json.loads((work / "executor.json").read_text())
        ok, msg = check_executor_trace_tlc(work, events)
        print(msg)
        all_ok &= ok
        return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
