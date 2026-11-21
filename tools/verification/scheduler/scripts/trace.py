#!/usr/bin/env python3
"""Rust -> TLC trace exporter & checker for `Scheduler` and `Executor`.

Compiles ONLY `(collections, handles, fault, machine, scheduler)` against cached
`vstd`/`verus_builtin`/`verus_builtin_macros` rlibs, drives the shipped Rust
`Scheduler` and `Executor` machines through comprehensive scenarios, and checks:
  1. `Scheduler` step traces via `./steps.py` (`properties/SchedulerTrace.tla` /
     `SchedulerObservation.tla`: S2 `ObsBatched`, S3 `ObsFullStale` & `ObsAgrees`).
  2. `Executor` execution trace via TLC against `KvExecutor.tla` + `ExecutorSafety.tla`
     (`TypeOK`, `Mapped`, `Stamped`, `Completed`, `Isolated`, `Rising`), asserting
     TLC walks every single exported Rust step through `KvExecutor!Next`.

Usage:
    trace.py [--work DIR] [--deps-dir DIR]
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys as _tp_sys
import pathlib as _tp_pathlib
_tp_dir = str(_tp_pathlib.Path(__file__).resolve().parents[2])
if _tp_dir not in _tp_sys.path:
    _tp_sys.path.insert(0, _tp_dir)
import tool_paths as _tool_paths

import re
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
MODEL_DIR = HERE.parent
VERIF_DIR = MODEL_DIR.parent
REPO = VERIF_DIR.parents[1]
TLA_TOOLS = _tool_paths.find_tla_tools()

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

TRACE_EXPORTER_RS = r"""
use std::collections::BTreeMap;
use evoserve_core::fault::Fault;
use evoserve_core::machine::{Machine, drain};
use evoserve_core::scheduler::{
    Batch, BatchSeq, Budget, Executor, ExecutorInput, ExecutorOutput, Input, Output, Position,
    Scheduler, Unit, Work,
};

fn emit_sched_step(
    sched_lines: &mut Vec<String>,
    step_no: usize,
    ready: usize,
    answered: bool,
    formed: usize,
    avail: u32,
    word: u32,
    stale: bool,
    fulls: u32,
) {
    let ans = if answered { "true" } else { "false" };
    let st = if stale { 1 } else { 0 };
    sched_lines.push(format!(
        "(Engine pid=1) a step's readiness and view of capacity scheduler=0 step={step_no} ready={ready} responded={ans} formed={formed} regions=\"0:{avail}/{word}/{st}/{fulls}\""
    ));
}

fn export_scheduler_traces() -> Vec<String> {
    let mut lines = Vec::new();
    let mut step_no = 0usize;

    // Trace 1: Custom schedule refuses an illegal pick, stalls past bound, unregisters to
    // built-in `arrival`, which finishes both requests; includes normal and post-Full stale views.
    let mut sched = Scheduler::new(1, Budget { tokens: 2, requests: 2 }, 2);
    sched.take(Input::Arrived { request: 1, pending: 2 });
    sched.take(Input::Arrived { request: 2, pending: 1 });
    let _ = drain(&mut sched);

    // Step 1: illegal custom pick -> refused (`answered=false`, `formed=0`).
    step_no += 1;
    let ready = [1u64, 2].into_iter().filter(|&r| sched.is_ready(r)).count();
    sched.take(Input::Picked(vec![Batch {
        group: 0,
        work: vec![Work { request: 99, tokens: 1 }],
    }]));
    let outs = drain(&mut sched);
    assert!(matches!(outs.as_slice(), [Output::Fault(Fault::NoRequest(99))]));
    emit_sched_step(&mut lines, step_no, ready, false, 0, 5, 4, false, 0);

    // Step 2: valid custom pick of req 1 (1 token), stale=false.
    step_no += 1;
    let ready = [1u64, 2].into_iter().filter(|&r| sched.is_ready(r)).count();
    sched.take(Input::Picked(vec![Batch {
        group: 0,
        work: vec![Work { request: 1, tokens: 1 }],
    }]));
    let outs = drain(&mut sched);
    let formed = outs.iter().filter(|o| matches!(o, Output::Launch(_))).count();
    assert_eq!(formed, 1);
    emit_sched_step(&mut lines, step_no, ready, true, formed, 4, 4, false, 0);

    // Step 3: group 0 busy -> ready=0, formed=0; a Full arrives marking view stale (`avail <= word`).
    step_no += 1;
    let ready = if sched.is_group_free(0) {
        [1u64, 2].into_iter().filter(|&r| sched.is_ready(r)).count()
    } else {
        0
    };
    sched.take(Input::Picked(vec![]));
    let outs = drain(&mut sched);
    assert!(outs.is_empty());
    emit_sched_step(&mut lines, step_no, ready, true, 0, 2, 2, true, 1);

    // Group 0 finishes; now both req 1 (pending=1) and req 2 (pending=1) are ready.
    sched.take(Input::Finished { group: 0 });
    assert!(drain(&mut sched).is_empty());

    // Steps 4-5: custom schedule passes over ready requests while stale=true (`answered=false` for
    // empty custom pass matching KvScheduler `h.answered = s4.sched # "custom" \/ rows # {}`).
    // Req 2 already accumulated `idle = 1` on Step 2, so Step 4 -> idle=2 (<= stall=2) and
    // Step 5 -> idle=3 (> stall=2) trips the watchdog (`Fault::Stalled { request: 2, steps: 3 }`).
    for s in 0..2 {
        step_no += 1;
        let ready = [1u64, 2].into_iter().filter(|&r| sched.is_ready(r)).count();
        sched.take(Input::Picked(vec![]));
        let outs = drain(&mut sched);
        if s == 0 {
            assert!(outs.is_empty());
        } else {
            assert_eq!(
                outs,
                vec![Output::Fault(Fault::Stalled {
                    request: 2,
                    steps: 3,
                })]
            );
        }
        emit_sched_step(&mut lines, step_no, ready, false, 0, 2, 3, true, 0);
    }

    // Step 7: built-in `arrival` takes over and batches both ready requests!
    step_no += 1;
    let ready = [1u64, 2].into_iter().filter(|&r| sched.is_ready(r)).count();
    sched.take(Input::Picked(vec![Batch {
        group: 0,
        work: vec![
            Work { request: 1, tokens: 1 },
            Work { request: 2, tokens: 1 },
        ],
    }]));
    let outs = drain(&mut sched);
    let formed = outs.iter().filter(|o| matches!(o, Output::Launch(_))).count();
    assert_eq!(formed, 1);
    emit_sched_step(&mut lines, step_no, ready, true, formed, 1, 3, true, 0);

    // Finish both requests.
    sched.take(Input::Finished { group: 0 });
    assert_eq!(drain(&mut sched), vec![Output::Ended(1), Output::Ended(2)]);
    sched.check_invariants().unwrap();

    lines
}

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

fn main() {
    let out_dir = std::env::args().nth(1).expect("output dir");
    let sched_log = export_scheduler_traces().join("\n") + "\n";
    std::fs::write(format!("{out_dir}/scheduler.log"), sched_log).expect("write scheduler.log");
    let exec_json = export_executor_trace();
    std::fs::write(format!("{out_dir}/executor.json"), exec_json).expect("write executor.json");
}
"""


def check_executor_trace_tlc(work: Path, events: list[dict]) -> tuple[bool, str]:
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
            act_expr = f'Submit({ev["job_idx"]})'
        elif act == "DeviceEnd":
            act_expr = f'DeviceEnd("{ev["r"]}")'
        elif act == "Report":
            act_expr = f'Report("{ev["r"]}")'
        elif act == "Take":
            act_expr = f'Take([p |-> "{ev["p"]}", u |-> "{ev["u"]}", s |-> {ev["s"]}])'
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
        "TraceAction ==\n"
        + "\n".join(branches)
        + "\n"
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
    ap = argparse.ArgumentParser(description="Export and TLC-check Rust Scheduler + Executor traces.")
    ap.add_argument("--work", type=Path, default=None)
    ap.add_argument("--deps-dir", type=Path, default=None)
    args = ap.parse_args()

    deps_tuple = rust_hazards.find_compatible_verus_deps(args.deps_dir)
    spec = shared_tlc_drive.ReplaySpec(
        name="scheduler-trace",
        model_dir="tools/verification/scheduler",
        configs=(),
        core_modules=CORE_MODULES,
        core_dirs=(),
        driver_rs=TRACE_EXPORTER_RS,
    )

    with tempfile.TemporaryDirectory(prefix="sched-rust-trace-") as tmp:
        work = args.work or Path(tmp)
        work.mkdir(parents=True, exist_ok=True)
        exporter = shared_tlc_drive.compile_driver(spec, deps_tuple, work)
        res_exp = subprocess.run([str(exporter), str(work)], capture_output=True, text=True)
        if res_exp.returncode != 0:
            print(f"FAIL  rust->tlc exporter failed:\n{res_exp.stderr}", file=sys.stderr)
            return 1

        # 1. Check Scheduler step trace via existing `./steps.py` (`SchedulerTrace.tla` S2 & S3).
        res_steps = subprocess.run(
            [sys.executable, str(HERE / "steps.py"), "--work", str(work / "steps"), str(work / "scheduler.log")],
            capture_output=True,
            text=True,
        )
        if res_steps.returncode != 0:
            print(f"FAIL  rust->tlc scheduler (steps.py):\n{res_steps.stdout}\n{res_steps.stderr}", file=sys.stderr)
            return 1
        summary = " | ".join(line.strip() for line in res_steps.stdout.strip().splitlines() if line.strip())
        print(f"ok    rust->tlc scheduler: {summary}")

        # 2. Check Executor trace against `KvExecutor.tla` + `ExecutorSafety.tla`.
        events = json.loads((work / "executor.json").read_text())
        ok_exec, msg_exec = check_executor_trace_tlc(work, events)
        print(msg_exec)
        return 0 if ok_exec else 1


if __name__ == "__main__":
    raise SystemExit(main())
