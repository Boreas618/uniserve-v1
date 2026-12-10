#!/usr/bin/env python3
"""Checks runs of the Rust device machine as behaviours of the device interface's model.

    trace.py [--limit N] STEPS...

Each STEPS file is what `device-verify check --steps DIR` wrote for one memory trace: a header
(`streams=N ranks=R direct=0101... read_only=0010... guard=0001...`) and every input the check
gave `DeviceModel`, refused ones marked. For each, a module `MC_<name>` in a work directory states
the run as the constant `Steps` of `DeviceTrace.tla`, and TLC follows it: the check passes when
TLC reaches the run's end (it reports `Unfinished` violated), with every taken input an action of
`Device.tla` and every refused one an input the model cannot take either, and with `TypeOK`,
`NoUnmappedUse`, `ReportCovers`, `NoRace`, `NoUninitRead`, `NoStaleEntry`, `NoWriteToReadOnlyAlias`
and `GuardPageIsolation` holding in every state. A run longer than `--limit` inputs (default 3000)
is checked on its first `--limit` inputs, which the verdict states.

Prints one line per run: ok, or FAIL with TLC's verdict; exits non-zero on any FAIL.
"""
import argparse
import os
import pathlib
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent
MODEL = HERE.parent


class Raw(str):
    """A preformatted TLA+ expression written verbatim into MC_<name>.tla."""


def parse(path, limit):
    lines = path.read_text().splitlines()
    header = dict(field.split("=", 1) for field in lines[0].split())
    streams, ranks = int(header["streams"]), int(header["ranks"])
    direct = header["direct"]
    read_only = header.get("read_only", "0" * len(direct))
    guard = header.get("guard", "0" * len(direct))
    units = int(header.get("units", "0"))
    entries_raw = header.get("entries", "-")
    entry_streams = [] if entries_raw in ("", "-") else [int(s) for s in entries_raw.split(",")]
    steps = []
    for line in lines[1 : 1 + limit]:
        words = line.split()
        refused = words[-1] == "refused"
        if refused:
            words = words[:-1]
        step = {"a": words[0], "s": 0, "r": ranks, "b": 0, "x": 0, "w": False, "f": False, "m": False,
                "l": 0, "p": 0, "e": 0, "u": units, "E": Raw("{}"), "refused": refused}
        args = words[1:]
        kind = words[0]
        if kind == "issue":
            if len(args) == 9:
                stream, rank, batch, range_, write, fill, moved, lease, tables = args
            else:
                stream, rank, batch, range_, write, fill, moved, lease = args
                tables = "0"
            stream_id = int(stream)
            entries_expr = Raw(f"MCStreamEntries[{stream_id}]") if tables == "1" else Raw("{}")
            step.update(s=stream_id, r=ranks if rank == "-" else int(rank), b=int(batch),
                        x=int(range_), w=write == "1", f=fill == "1", m=moved == "1",
                        l=0 if lease == "-" else int(lease) + 1, E=entries_expr)
        elif kind in ("record", "pass", "lose"):
            step.update(s=int(args[0]))
        elif kind == "wait":
            step.update(s=int(args[0]), p=int(args[1]) + 1)
        elif kind == "observe":
            step.update(p=int(args[0]) + 1)
        elif kind == "report":
            step.update(r=int(args[0]), b=int(args[1]))
        elif kind in ("grant", "map", "release", "unmap", "place", "remap"):
            step.update(x=int(args[0]))
        elif kind == "return":
            step.update(l=int(args[0]) + 1)
        elif kind == "entry":
            entry_id, unit = args
            step.update(e=int(entry_id), u=units if unit == "-" else int(unit))
        elif kind in ("giveback", "grow"):
            step.update(u=int(args[0]))
        else:
            raise SystemExit(f"{path}: no input {kind}")
        steps.append(step)
    return streams, ranks, direct, read_only, guard, units, entry_streams, steps, len(lines) - 1


def value(item):
    if isinstance(item, bool):
        return "TRUE" if item else "FALSE"
    if isinstance(item, int):
        return str(item)
    if isinstance(item, Raw):
        return str(item)
    if isinstance(item, (set, frozenset)):
        return "{" + ", ".join(str(x) for x in sorted(item)) + "}"
    return f'"{item}"'


def write_module(work, name, streams, ranks, direct, read_only, guard, units, entry_streams, steps):
    issues = sum(step["a"] == "issue" for step in steps)
    records = sum(step["a"] == "record" for step in steps)
    grants = sum(step["a"] == "grant" for step in steps)
    maps = sum(step["a"] in ("map", "place") for step in steps)
    grows = sum(step["a"] == "grow" for step in steps)
    items = {}
    for step in steps:
        if step["refused"]:
            continue
        if step["a"] in ("issue", "record", "wait"):
            items[step["s"]] = items.get(step["s"], 0) + 1
        elif step["a"] == "entry":
            owner = entry_streams[step["e"]]
            items[owner] = items.get(owner, 0) + 1
    batch = max([step["b"] for step in steps] + [1])
    rows = ",\n    ".join(
        "[" + ", ".join(f"{key} |-> {value(item)}" for key, item in step.items()) + "]"
        for step in steps)
    direct_set = ", ".join(str(index) for index, flag in enumerate(direct) if flag == "1")
    read_only_set = ", ".join(str(index) for index, flag in enumerate(read_only) if flag == "1")
    guard_set = ", ".join(str(index) for index, flag in enumerate(guard) if flag == "1")
    if entry_streams:
        owners = ", ".join(str(stream) for stream in entry_streams)
        entry_stream_def = f"[e \\in Entries |-> <<{owners}>>[e + 1]]"
    else:
        entry_stream_def = "<<>>"
    module = f"""---- MODULE MC_{name} ----
EXTENDS DeviceTrace, DeviceSafety

MCEntryStream == {entry_stream_def}
MCStreamEntries == [s \\in Streams |-> {{e \\in Entries : MCEntryStream[e] = s}}]

MCSteps == <<
    {rows}
>>
====
"""
    (work / f"MC_{name}.tla").write_text(module)
    config = f"""CONSTANTS
    Streams = {{{", ".join(str(s) for s in range(max(streams, 1)))}}}
    Ranks = {{{", ".join(str(r) for r in range(ranks))}}}
    NoRank = {ranks}
    Ranges = {{{", ".join(str(x) for x in range(len(direct)))}}}
    Direct = {{{direct_set}}}
    ReadOnly = {{{read_only_set}}}
    Guard = {{{guard_set}}}
    MaxBatch = {batch}
    MaxUses = {issues + 1}
    MaxPoints = {records + 1}
    MaxItems = {max(items.values(), default=0) + 1}
    MaxLeases = {grants + 1}
    MaxEpoch = {maps + 1}
    Units = {{{", ".join(str(u) for u in range(units))}}}
    Entries = {{{", ".join(str(e) for e in range(len(entry_streams)))}}}
    NoUnit = {units}
    EntryStream <- MCEntryStream
    MaxGrow = {grows + 1}
    Hazards = {{}}
    Steps <- MCSteps

INIT TraceInit
NEXT TraceNext

INVARIANTS
    TypeOK
    NoUnmappedUse
    ReportCovers
    NoRace
    NoUninitRead
    NoStaleEntry
    NoWriteToReadOnlyAlias
    GuardPageIsolation
    Unfinished

CHECK_DEADLOCK TRUE
"""
    (work / f"MC_{name}.cfg").write_text(config)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=3000)
    parser.add_argument("--work", default=os.environ.get("TRACE_WORK"))
    parser.add_argument("steps", nargs="+")
    options = parser.parse_args()
    work = pathlib.Path(options.work or MODEL.parent.parent.parent / "artifacts/verification/device/trace")
    work.mkdir(parents=True, exist_ok=True)
    failed = False
    for path in map(pathlib.Path, options.steps):
        name = "".join(c if c.isalnum() else "_" for c in path.stem)
        streams, ranks, direct, read_only, guard, units, entry_streams, steps, total = parse(
            path, options.limit
        )
        write_module(
            work, name, streams, ranks, direct, read_only, guard, units, entry_streams, steps
        )
        env = dict(os.environ, TLC_CONFIGS=str(work), TLC_LOGS=str(work))
        result = subprocess.run(
            [str(HERE.parents[1] / "scripts" / "tlc.sh"), "device", f"MC_{name}"],
            env=env,
            capture_output=True,
            text=True,
        )
        output = result.stdout + result.stderr
        scope = f"{len(steps)} of {total} inputs" if len(steps) < total else f"{total} inputs"
        if "Invariant Unfinished is violated" in output:
            print(f"ok    {path.name}: {scope} are a behaviour of Device.tla")
        else:
            failed = True
            verdict = next((line for line in output.splitlines() if line.startswith("Error:")),
                           output.strip().splitlines()[-1] if output.strip() else "no output")
            states = sum(line.startswith("State ") for line in output.splitlines())
            print(f"FAIL  {path.name}: {scope}: {verdict} after {states} states")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
