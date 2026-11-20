#!/usr/bin/env python3
"""Checks the scheduler's step traces against its model.

    steps.py [--work DIR] LOG...

A step trace is what a scheduler writes with `RUST_LOG=engine::scheduler::steps=debug`: per step,
the record "a step's readiness and view of capacity" (`engine::scheduler::trace_view`) with the
scheduler's data-parallel rank, the step, `ready` (running requests ready and with room when the
step began choosing its work), `answered` (whether its policy decided the step), `formed` (the
batches it formed) and `regions` (per region of the queue pair `index:available/word/stale/fulls`). A LOG is an engine's log, whose records each
process names as `(Engine pid=N)`, or the output of the scheduler's integration suite run with
`--nocapture --test-threads=1`, whose records follow the line `test NAME ... ` of their case.

Each scheduler's records, per process or per case, are one trace. The traces are written as the
constant `Traces` of a module that extends `properties/SchedulerTrace.tla`, and TLC evaluates the
model's step properties (`properties/SchedulerObservation.tla`: S2 and S3) on every step of every
trace. Prints the traces and steps checked, and every step that breaks a property with its trace's
name; exits non-zero when one does.
"""

from __future__ import annotations

import argparse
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
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
PART = 2000  # the most steps one module states
TOOLS = _tool_paths.find_tla_tools()

ANSI = re.compile(r"\x1b\[[0-9;]*m")
CASE = re.compile(r"^test (\S+) \.\.\. ")
ENGINE = re.compile(r"\((?:Engine|Worker) pid=(\d+)\)")
RECORD = "a step's readiness and view of capacity"
FIELD = re.compile(r'(\w+)=("[^"]*"|\S+)')


def observations(paths: list[Path]) -> dict[str, list[dict]]:
    """Every trace of the logs: its name and its observations in order."""
    traces: dict[str, list[dict]] = {}
    for path in paths:
        case = None
        for raw in path.read_text(errors="replace").splitlines():
            line = ANSI.sub("", raw)
            started = CASE.match(line)
            if started:
                case = started.group(1)
            if RECORD not in line:
                continue
            fields = {key: value.strip('"') for key, value in FIELD.findall(line.split(RECORD, 1)[1])}
            engine = ENGINE.search(line)
            source = f"{path.name}:{case}" if case else f"{path.name}:pid {engine.group(1) if engine else '?'}"
            name = f"{source}:scheduler {fields.get('scheduler', '0')}"
            regions = []
            for region in filter(None, fields.get("regions", "").split(",")):
                _, values = region.split(":", 1)
                avail, word, stale, fulls = (int(value) for value in values.split("/"))
                regions.append({"avail": avail, "word": word, "stale": stale, "fulls": fulls})
            traces.setdefault(name, []).append(
                {"step": int(fields["step"]), "ready": int(fields["ready"]),
                 "answered": int(fields.get("responded", fields.get("answered", "true")) == "true"),
                 "formed": int(fields["formed"]), "regions": regions})
    return traces


def tla(traces: list[list[dict]]) -> str:
    """The constant `Traces` in TLA+: each step a tuple."""
    def step(o: dict) -> str:
        regions = ", ".join(f"<<{r['avail']}, {r['word']}, {r['stale']}, {r['fulls']}>>" for r in o["regions"])
        return f"<<{o['ready']}, {o['answered']}, {o['formed']}, <<{regions}>>>>"
    return "<<" + ",\n  ".join("<<" + ", ".join(step(o) for o in trace) + ">>" for trace in traces) + ">>"


def check(work: Path, part: int, traces: list[list[dict]]) -> tuple[list[tuple[int, int]], bool, Path]:
    """TLC on one module of `traces`: the steps that break a property, by trace and place within
    the part, and whether TLC evaluated them."""
    module = f"MC_Trace{part}"
    (work / f"{module}.tla").write_text(
        f"---- MODULE {module} ----\nEXTENDS SchedulerTrace\n\nMCTraces ==\n{tla(traces)}\n====\n")
    (work / f"{module}.cfg").write_text("INIT Init\nNEXT Next\nCONSTANTS\n    Traces <- MCTraces\n")
    java = next(TOOLS.glob("jdk-*/bin/java"))
    result = subprocess.run(
        [str(java), "-Xmx4g", f"-DTLA-Library={HERE / 'properties'}", "-cp", str(TOOLS / "tla2tools.jar"),
         "tlc2.TLC", "-workers", "1", "-metadir", str(work / f"states{part}"), "-config", f"{module}.cfg",
         f"{module}.tla"],
        cwd=work, capture_output=True, text=True)
    log = work / f"{module}.log"
    log.write_text(result.stdout + result.stderr)
    bad = re.search(r'<<\s*"bad",\s*(\{.*?\})\s*>>', result.stdout, re.S)
    if bad is None:
        return [], False, log
    found = [(int(n), int(j)) for n, j in re.findall(r"<<(\d+), (\d+)>>", bad.group(1))]
    return found, True, log


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("logs", nargs="+", type=Path)
    parser.add_argument("--work", type=Path, help="where the trace modules are written (kept)")
    parser.add_argument("--jobs", type=int, default=16, help="TLC runs at once")
    args = parser.parse_args()

    traces = observations(args.logs)
    steps = sum(len(trace) for trace in traces.values())
    if not traces:
        sys.exit("no step trace in the logs: run with RUST_LOG=engine::scheduler::steps=debug")
    work = args.work or Path(tempfile.mkdtemp(prefix="scheduler-steps-"))
    work.mkdir(parents=True, exist_ok=True)
    names = list(traces)
    (work / "names.txt").write_text("\n".join(names) + "\n")

    # Modules of at most PART steps, a trace whole in one, checked in parallel.
    parts: list[list[int]] = [[]]
    size = 0
    for index, name in enumerate(names):
        if parts[-1] and size + len(traces[name]) > PART:
            parts.append([])
            size = 0
        parts[-1].append(index)
        size += len(traces[name])
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        results = list(pool.map(
            lambda item: check(work, item[0], [traces[names[i]] for i in item[1]]), enumerate(parts)))

    print(f"{len(traces)} traces, {steps} steps, {len(parts)} modules")
    failed = False
    for members, (found, ran, log) in zip(parts, results):
        if not ran:
            print(f"ERROR TLC did not evaluate {log}")
            failed = True
        for n, j in found:
            name = names[members[n - 1]]
            o = traces[name][j - 1]
            print(f"BAD   {name} step {o['step']}: ready {o['ready']} formed {o['formed']} regions {o['regions']}")
            failed = True
    if failed:
        sys.exit(1)
    print("every step satisfies S2 and S3")


if __name__ == "__main__":
    main()
