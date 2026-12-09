#!/usr/bin/env python3
"""Rust -> TLC: the shipped scheduler and executor, checked against models.

Both are those of `core/src/scheduler.rs` and `core/src/scheduler/`.

- `Scheduler`: the shared workloads (`core_rs.workloads`) run on the shipped scheduler, and each
  run's inputs become a behaviour of `model/Scheduler.tla`: every input is the action it takes
  (`Demand`, `Dropped`, `Answer`, `PickRefused`, `Finish`, `FinishStale`; the clock is a
  stutter) with the state the scheduler reached after it. TLC walks the behaviour
  (`TraceRun.tla`, written per run) with every property of `properties/SchedulerCore.tla` as an
  invariant; a run is accepted when TLC reaches its last state with no violation. One run with a
  launch that keeps its statement must be rejected.
- The executor's parties (`Sequencer`, `Rank`, `merge`, `Word` of
  `core/src/executor.rs`): one scripted run, with batches that end
  out of order, exported as a behaviour of `model/KvExecutor.tla` whose every
  state states the parties' values (`nbatch`, `launched`, `done`, `ended`,
  `word`, and each submitted release's merged stamp), and checked by TLC
  against `KvExecutor!Next` with `properties/ExecutorSafety.tla`'s invariants
  and `Rising`.

Usage:
    trace.py [--work DIR] [--deps-dir DIR]
"""

from __future__ import annotations

import argparse
import copy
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
import core_compile  # noqa: E402
import tlc_sim  # noqa: E402
import tool_paths as _tool_paths  # noqa: E402

TLA_TOOLS = _tool_paths.find_tla_tools()
shared_tlc_drive = _tool_paths.load_module("shared_tlc_drive", VERIF_DIR / "tlc_drive.py")

EXPORTER_RS = core_rs.COMMON_RS + core_rs.RUNS_RS + (HERE / "trace_export.rs").read_text()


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
            "    Depth Window Isolation Order FromCandidates InOrder Stated Watchdog",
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
        [str(HERE.parents[1] / "scripts" / "tlc.sh"), "scheduler", "TraceRun"],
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


RANKS = ("r1", "r2")


def tla_ranks(values: list[int]) -> str:
    """A function of the trace's ranks, `("r1" :> v1 @@ "r2" :> v2)`."""
    pairs = zip(RANKS, values, strict=True)
    return tla_fn([(f'"{r}"', str(v)) for r, v in pairs])


def executor_action(ev: dict) -> str:
    """The `KvExecutor` action an exported event takes, with its parameters."""
    act = ev["action"]
    if act == "Allocate":
        return f'Allocate("{ev["p"]}", "{ev["u"]}")'
    if act == "Release":
        return f'Release("{ev["p"]}")'
    if act == "Batch":
        return "Batch"
    if act == "Step":
        return f'Step("{ev["r"]}")'
    if act == "Submit":
        # The release `Submit` puts in `pending` carries the stamp the ranks'
        # stamps merged to.
        release = f'[p |-> "{ev["p"]}", u |-> "{ev["u"]}", s |-> {ev["s"]}]'
        return f"Submit({ev['job']}) /\\ {release} \\in pending'"
    if act == "DeviceEnd":
        # The batch that ends is the rank's running batch of that number; `d`
        # is what the rank stated ended.
        rank = f'"{ev["r"]}"'
        return (
            f"\\E b \\in running[{rank}] : "
            f"b.n = {ev['n']} /\\ DeviceEnd({rank}, b, {ev['d']})"
        )
    if act == "Report":
        return f'Report("{ev["r"]}")'
    if act == "Take":
        return f'Take([p |-> "{ev["p"]}", u |-> "{ev["u"]}", s |-> {ev["s"]}])'
    if act == "Unchanged":
        # A report that raises no reporter's number changes nothing.
        return "UNCHANGED vars"
    raise ValueError(f"unknown executor trace action {act}")


def check_executor_trace_tlc(
    work: Path, events: list[dict]
) -> tuple[bool, str]:
    """TLC walks the exported run as a behaviour of `KvExecutor`.

    Every step is the action the event names, and its state is the parties'
    values after it; the run is accepted when TLC reaches its last state with
    no violation of `ExecutorSafety`.
    """
    branches: list[str] = []
    for idx, ev in enumerate(events):
        values = " /\\ ".join(
            [
                f"nbatch' = {ev['nbatch']}",
                f"launched' = {tla_ranks(ev['launched'])}",
                f"done' = {tla_ranks(ev['done'])}",
                f"ended' = {tla_ranks(ev['ended'])}",
                f"word' = {ev['word']}",
            ]
        )
        action = executor_action(ev)
        branches.append(
            f"    \\/ (step = {idx} /\\ ({action}) /\\ {values})"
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
        f"    Ranks = {tla_set(chr(34) + r + chr(34) for r in RANKS)}\n"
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
            f"ok    rust->tlc executor: accepted, {len(events)} steps of the "
            f"parties matched KvExecutor!Next with ExecutorSafety "
            f"({distinct} states)",
        )
    return (
        False,
        f"FAIL  rust->tlc executor: expected {expected_states} states & 0 errors, got rc={res.returncode}, distinct={distinct}\n{out[-1200:]}",
    )


def main() -> int:
    ap = argparse.ArgumentParser(
        description=(
            "Export runs of the shipped scheduler and executor and check them "
            "with TLC."
        )
    )
    ap.add_argument("--work", type=Path, default=None)
    ap.add_argument("--deps-dir", type=Path, default=None)
    args = ap.parse_args()

    deps_tuple = core_compile.find_compatible_verus_deps(args.deps_dir)
    spec = shared_tlc_drive.ReplaySpec(
        name="scheduler-trace",
        model_dir="tools/verification/scheduler",
        configs=(),
        roots=("scheduler", "executor"),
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
