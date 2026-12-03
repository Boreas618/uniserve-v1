"""Measures one point of the fault experiment from its evidence.

`python3 report.py RUN POINT [--control BUNDLE] --json OUT.json --markdown
OUT.md` reads, under the run directory `RUN`
(`artifacts/ownership/faults/<run>`), the point's harness bundle
(`POINT/requests.jsonl`, `POINT/timeline.json`, each change's `FAULT-CYCLE` or
`FAULT-KILL` line, which the harness keeps as the change's output), its
deployment's log (`server-logs/POINT.log`), its samples (`samples-POINT.jsonl`,
and for a remote point `peer-samples-POINT.jsonl`) and the control bundle, and
writes the point's measurements and pass criteria (protocol.md sections 5 to 7)
as JSON and Markdown:

- per fault: its instant, the fallback the log states around it, its recovery
  (the longest gap between token arrivals over its window) and its
  reference;
- per kind: median, p90 and max of the recoveries, beside the steady state's
  arrival gaps outside every fault window;
- at rest: each reading before and after the load, and whether it came back;
- integrity: every request complete with 256 tokens, and its agreement with
  the control by vLLM's near-tie rule.

Times are nanoseconds of the leader host's `CLOCK_REALTIME`: the harness's
run clock plus the timeline's `clock_offset` for client times.
"""

from __future__ import annotations

import argparse
import datetime
import importlib.util
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent

# The hot-update experiment's helpers: quantiles, near ties, client gaps.
_SPEC = importlib.util.spec_from_file_location(
    "updates_report", HERE.parent / "updates" / "report.py"
)
assert _SPEC is not None and _SPEC.loader is not None
updates = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(updates)

CYCLE = "FAULT-CYCLE "
KILL = "FAULT-KILL "

#: Every request's output, in tokens.
OUTPUT_TOKENS = 256

#: A fault window's length after the fault's instant, by kind, in ns
#: (protocol.md section 5).
SECOND = 1_000_000_000
BOUND_NS = {
    "trap": SECOND,
    "fuel": SECOND,
    "handler": SECOND,
    "deadline": 6 * SECOND,
    "stall": 32 * SECOND,
}
REFERENCE_NS = 10 * SECOND

#: How long a faulting plugin serves from its first call, in ns (packages.py).
SERVES_NS = 5 * SECOND

#: The instant a plugin's panic message states for its fault.
FAULT = re.compile(r"e5 fault (\w+) ([ab]) begins at (\d+)")

#: The deployment log's lines of a fallback, by what they state.
FALLBACK = {
    "schedule_faulted": "the schedule faulted",
    "mount_falls_back": "its mount point falls back",
    "unregistered": "unregistered faulted schedule",
    "handler_fell_back": "the deployment's handler faulted",
    "router_faulted": "faulted on the request path",
    "rolled_back": "ScheduleRolledBack",
    "scheduler_failed": "scheduler failed",
}

#: The log lines of a lease left outstanding or a mount point refused.
LEASES = {
    "ended_holds_leases": "an ended schedule holds leases",
    "kept_did_not_leave": "the kept schedule did not leave its mount point",
    "lends_no_share": "lends no share",
}

#: The readings compared at rest, by metric family.
AT_REST = (
    "evoserve_kv_cache_used_pages",
    "evoserve_gpu_reserved_bytes",
    "evoserve_host_unallocated_bytes",
    "evoserve_requests_in_flight",
    "evoserve_requests_held",
    "evoserve_scheduler_running_requests",
    "evoserve_scheduler_waiting_requests",
)

#: Device memory the driver may round a context's allocations to, in MiB.
GPU_TOLERANCE_MIB = 64

ESCAPES = re.compile(r"\x1b\[[0-9;]*m")
STAMP = re.compile(r" (\d\d-\d\d \d\d:\d\d:\d\d) ")


def log_lines(path: Path, year: int) -> list[tuple[int | None, str]]:
    """The log's lines without colors, each with its second (UTC, ns)."""
    lines = []
    if not path.exists():
        return lines
    for line in path.read_text(errors="replace").splitlines():
        line = ESCAPES.sub("", line)
        found = STAMP.search(line)
        when = None
        if found:
            moment = datetime.datetime.strptime(
                f"{year}-{found.group(1)}", "%Y-%m-%d %H:%M:%S"
            ).replace(tzinfo=datetime.UTC)
            when = int(moment.timestamp()) * SECOND
        lines.append((when, line))
    return lines


def changes_of(timeline: dict[str, Any], prefix: str) -> list[dict[str, Any]]:
    """Each change's result line of `prefix`, with its name and error."""
    found = []
    for change in timeline.get("changes", []):
        output = change.get("output") or ""
        line = next(
            (t for t in output.splitlines() if t.startswith(prefix)), None
        )
        result = json.loads(line[len(prefix) :]) if line else {}
        result["name"] = change.get("name")
        result["harness_error"] = change.get("error")
        found.append(result)
    return found


def arrivals_of(records: list[dict[str, Any]], offset: float) -> list[int]:
    return sorted(
        int((time + offset) * 1e9)
        for record in records
        for time in record.get("token_times") or []
        if time is not None
    )


def steady(
    arrivals: list[int], windows: list[tuple[int, int]]
) -> dict[str, Any]:
    """The gaps between consecutive arrivals outside every fault window, 1 s
    margin on each side.
    """  # noqa: D205
    excluded = [(low - SECOND, high + SECOND) for low, high in windows]
    gaps = [
        (b - a) / 1e6
        for a, b in zip(arrivals, arrivals[1:], strict=False)
        if all(b < start or a > end for start, end in excluded)
    ]
    return {
        "n": len(gaps),
        "p50": updates.percentile(gaps, 0.5),
        "p99": updates.percentile(gaps, 0.99),
        "max": max(gaps) if gaps else None,
    }


def plugin_faults(
    cycles: list[dict[str, Any]],
    lines: list[tuple[int | None, str]],
    arrivals: list[int],
) -> list[dict[str, Any]]:
    """Each cycle's fault (protocol.md section 5, amendment 1): its window,
    from 2 s before the fault is due (`SERVES` after the cycle's command
    converged) to its kind's bound after it; the instant a trap states in its
    panic message where the log holds one; the fallback lines of the seconds
    from the command's end to the cycle's end; the recovery and its reference;
    and the arrival gap over the command itself (the update that mounts the
    plugin).
    """  # noqa: D205
    instants = sorted(
        int(found.group(3))
        for _, line in lines
        if (found := FAULT.search(line))
    )
    rows = []
    for cycle in cycles:
        kind = (cycle.get("name") or "").split("-")[0]
        spawned, ended = cycle.get("spawned"), cycle.get("ended")
        held = cycle.get("held_until")
        row: dict[str, Any] = {
            "name": cycle.get("name"),
            "kind": kind,
            "converged": bool(cycle.get("converged")),
            "revision": cycle.get("revision"),
            "command_ms": updates.ms(ended - spawned) if ended else None,
            "harness_error": cycle.get("harness_error"),
        }
        if not (spawned and ended and held):
            rows.append(row)
            continue
        due = ended + SERVES_NS
        start = due - 2 * SECOND
        end = due + BOUND_NS.get(kind, SECOND) + SECOND
        stated = next((i for i in instants if ended <= i <= held), None)
        fallback: Counter = Counter()
        for when, line in lines:
            if when is None or not ended // SECOND * SECOND <= when <= held:
                continue
            for key, text in FALLBACK.items():
                if text in line:
                    fallback[key] += 1
        reference_high = spawned - SECOND
        reference_low = reference_high - min(end - start, REFERENCE_NS)
        row.update(
            {
                "window": [start, end],
                "span": [spawned, max(held, end)],
                "stated_fault": stated,
                "since_converged_ms": updates.ms(stated - ended)
                if stated
                else None,
                "fallback": dict(fallback),
                # A schedule's fault is logged by the base; a handler's is
                # absorbed by its fallback and stated by its own message.
                "faulted": bool(stated)
                or fallback["schedule_faulted"] > 0
                or fallback["handler_fell_back"] > 0,
                "recovery_ms": updates.ms(
                    updates.client_gap(arrivals, start, end)
                ),
                "reference_ms": updates.ms(
                    updates.client_gap(arrivals, reference_low, reference_high)
                ),
                "command_gap_ms": updates.ms(
                    updates.client_gap(arrivals, spawned, ended)
                ),
            }
        )
        rows.append(row)
    return rows


def remote_faults(
    kills: list[dict[str, Any]], arrivals: list[int], end: int
) -> list[dict[str, Any]]:
    """Each kill: its instant (bounded by the ssh around it) and the longest
    arrival gap from it to the load's end, beside the reference before it.
    """  # noqa: D205
    rows = []
    for kill in kills:
        start = kill.get("asked")
        row = {
            "name": kill.get("name"),
            "matches": kill.get("matches"),
            "killed_remote": kill.get("killed"),
            "asked": start,
            "answered": kill.get("answered"),
            "harness_error": kill.get("harness_error"),
        }
        if start:
            reference_high = start - SECOND
            row.update(
                {
                    "window": [start, end],
                    "recovery_ms": updates.ms(
                        updates.client_gap(arrivals, start, end)
                    ),
                    "reference_ms": updates.ms(
                        updates.client_gap(
                            arrivals,
                            reference_high - REFERENCE_NS,
                            reference_high,
                        )
                    ),
                }
            )
        rows.append(row)
    return rows


def remote_ends(
    records: list[dict[str, Any]],
    offset: float,
    kill: int,
    samples: list[dict[str, Any]],
) -> dict[str, Any]:
    """What a remote kill at `kill` (ns) did to the requests (protocol.md
    section 6, Remote): each replica's requests in flight in the last sample
    before it, how the requests in flight at it ended (completed, or failed
    with their errors), and how long after it the first request completed.
    """  # noqa: D205
    before = [s for s in samples if "m" in s and s["t"] * 1e9 <= kill]
    in_flight = (
        {
            key: value
            for key, value in before[-1]["m"].items()
            if key.startswith("evoserve_requests_in_flight")
        }
        if before
        else {}
    )

    def ns(time: float | None) -> int | None:
        return None if time is None else int((time + offset) * 1e9)

    spanning = [
        record
        for record in records
        if (ns(record.get("client_send_time")) or kill + 1) <= kill
        and (ns(record.get("final_event_time")) or kill + 1) >= kill
    ]
    errors = Counter(
        (record.get("error") or "")[:200]
        for record in spanning
        if not record.get("success")
    )
    completions = sorted(
        end
        for record in records
        if record.get("success")
        and (end := ns(record.get("final_event_time"))) is not None
        and end > kill
    )
    return {
        "in_flight": in_flight,
        "spanning": len(spanning),
        "completed": sum(bool(r.get("success")) for r in spanning),
        "failed": dict(errors),
        "first_completion_ms": updates.ms(completions[0] - kill)
        if completions
        else None,
    }


def rest_readings(
    samples: list[dict[str, Any]],
    interval: dict[str, float],
    devices: set[str] | None,
) -> dict:
    """The last sample inside a rest: its readings of `AT_REST`, the memory
    of the deployment's GPUs (`devices`, every GPU when `None`) and the
    deployment's processes by command; with how many samples the rest holds.
    """  # noqa: D205
    inside = [
        s for s in samples if interval["start"] <= s["t"] <= interval["end"]
    ]
    if not inside:
        return {"samples": 0}
    last = next((s for s in reversed(inside) if "m" in s), inside[-1])
    readings = {
        key: value
        for key, value in (last.get("m") or {}).items()
        if key.split("{", 1)[0] in AT_REST
    }
    return {
        "samples": len(inside),
        "t": last["t"],
        "readings": readings,
        "gpus": {
            index: gpu["used_mib"]
            for index, gpu in (last.get("gpus") or {}).items()
            if devices is None or index in devices
        },
        "processes": sorted(
            re.sub(r"--launch \d+", "--launch N", p["cmd"])
            for p in last.get("processes") or []
        ),
    }


def gpus_of(path: Path, prefix: str) -> set[str] | None:
    """The GPU indices a run's state file names after `prefix`
    (`run_point.sh`: `GPUs 0,1, state ...`, `peer GPU 2`); `None` when it
    names none.
    """  # noqa: D205
    if not path.exists():
        return None
    for line in path.read_text().splitlines():
        if line.startswith(prefix):
            listed = (
                line[len(prefix) :].split(",  state")[0].split(", state")[0]
            )
            return {part.strip() for part in listed.split(",") if part.strip()}
    return None


def compare_rests(before: dict, after: dict) -> dict[str, Any]:
    """What differs between the two rests: readings, GPU memory beyond the
    tolerance, processes.
    """  # noqa: D205
    differs = {}
    keys = set(before.get("readings", {})) | set(after.get("readings", {}))
    for key in sorted(keys):
        a = before.get("readings", {}).get(key)
        b = after.get("readings", {}).get(key)
        if a != b:
            differs[key] = [a, b]
    gpus = {}
    for index in set(before.get("gpus", {})) | set(after.get("gpus", {})):
        a = before.get("gpus", {}).get(index)
        b = after.get("gpus", {}).get(index)
        if a is None or b is None or abs(a - b) > GPU_TOLERANCE_MIB:
            gpus[index] = [a, b]
    processes = before.get("processes") != after.get("processes")
    return {
        "readings": differs,
        "gpus": gpus,
        "processes": [before.get("processes"), after.get("processes")]
        if processes
        else None,
        "returned": not differs and not gpus and not processes,
    }


def integrity(
    records: list[dict[str, Any]], control: list[dict[str, Any]]
) -> dict[str, Any]:
    """Protocol section 7 item 2."""
    incomplete, miscounted, departed, exact, compared = [], [], [], 0, 0
    reference = updates.first_outputs(control)
    for record in records:
        tokens = len(record.get("token_ids") or [])
        if not record.get("success") or record.get("finish_reason") != "length":
            incomplete.append(
                {
                    "request": record.get("request_id"),
                    "row": updates.row_of(record),
                    "error": (record.get("error") or "")[:300],
                    "finish_reason": record.get("finish_reason"),
                    "tokens": tokens,
                }
            )
            continue
        if tokens != OUTPUT_TOKENS or record.get("output_len") != OUTPUT_TOKENS:
            miscounted.append(
                {
                    "request": record.get("request_id"),
                    "tokens": tokens,
                    "usage": record.get("output_len"),
                }
            )
        first = reference.get(updates.row_of(record))
        if first is None:
            continue
        compared += 1
        if updates.ids(record) == updates.ids(first):
            exact += 1
        position = updates.near_tie_mismatch(record, first)
        if position is not None:
            departed.append(
                {
                    "request": record.get("request_id"),
                    "row": updates.row_of(record),
                    "position": position,
                }
            )
    return {
        "requests": len(records),
        "incomplete": incomplete,
        "miscounted": miscounted,
        "compared": compared,
        "exact": exact,
        "departed": departed,
    }


def control_self(control: list[dict[str, Any]]) -> dict[str, Any]:
    """The control's own repeated servings of a row against its first."""
    reference = updates.first_outputs(control)
    compared = exact = departed = 0
    for record in control:
        first = reference.get(updates.row_of(record))
        if first is None or first is record or not record.get("success"):
            continue
        compared += 1
        exact += updates.ids(record) == updates.ids(first)
        departed += updates.near_tie_mismatch(record, first) is not None
    return {"compared": compared, "exact": exact, "departed": departed}


def per_kind(rows: list[dict[str, Any]]) -> dict[str, Any]:
    kinds: dict[str, Any] = {}
    for kind in sorted({row["kind"] for row in rows}):
        mine = [row for row in rows if row["kind"] == kind]
        kinds[kind] = {
            "cycles": len(mine),
            "converged": sum(row["converged"] for row in mine),
            "faulted": sum(row.get("faulted", False) for row in mine),
            "recovery_ms": updates.summary(
                [row.get("recovery_ms") for row in mine]
            ),
            "reference_ms": updates.summary(
                [row.get("reference_ms") for row in mine]
            ),
            "since_converged_ms": updates.summary(
                [row.get("since_converged_ms") for row in mine]
            ),
            "command_ms": updates.summary(
                [row.get("command_ms") for row in mine]
            ),
            "command_gap_ms": updates.summary(
                [row.get("command_gap_ms") for row in mine]
            ),
            "fallback": dict(
                sum(
                    (Counter(row.get("fallback") or {}) for row in mine),
                    Counter(),
                )
            ),
        }
    return kinds


def measure(run: Path, point: str, control: Path | None) -> dict[str, Any]:
    bundle = run / point
    timeline = json.loads((bundle / "timeline.json").read_text())
    records = updates.read_jsonl(bundle / "requests.jsonl")
    offset = float(timeline.get("clock_offset") or 0.0)
    arrivals = arrivals_of(records, offset)
    year = datetime.datetime.fromtimestamp(timeline["load_start"] + offset).year
    lines = log_lines(run / "server-logs" / f"{point}.log", year)
    issue_end = int(
        (timeline["load_start"] + timeline["issue_end_s"] + offset) * 1e9
    )

    result: dict[str, Any] = {"point": point, "requests": len(records)}
    if point.startswith("remote-"):
        faults = remote_faults(changes_of(timeline, KILL), arrivals, issue_end)
        result["faults"] = faults
        windows = [tuple(row["window"]) for row in faults if row.get("window")]
    else:
        faults = plugin_faults(changes_of(timeline, CYCLE), lines, arrivals)
        result["faults"] = faults
        result["kinds"] = per_kind(faults)
        # The steady state leaves out each cycle whole: update and fault.
        windows = [tuple(row["span"]) for row in faults if row.get("span")]
    result["steady_ms"] = steady(arrivals, windows)

    result["log"] = {
        key: sum(text in line for _, line in lines)
        for key, text in {**FALLBACK, **LEASES}.items()
    }
    result["log"]["lost_node"] = sum(
        "the daemon of a node is lost" in line for _, line in lines
    )

    samples_path = run / f"samples-{point}.jsonl"
    quiet = timeline.get("quiet") or []
    devices = gpus_of(run / f"host-start-{point}.txt", "GPUs ")
    if point.startswith("remote-") and samples_path.exists():
        samples = updates.read_jsonl(samples_path)
        for row in result["faults"]:
            if row.get("asked"):
                row["ends"] = remote_ends(
                    records, offset, row["asked"], samples
                )
    if samples_path.exists() and len(quiet) == 2:
        samples = updates.read_jsonl(samples_path)
        before = rest_readings(samples, quiet[0], devices)
        after = rest_readings(samples, quiet[1], devices)
        result["rest"] = {
            "before": before,
            "after": after,
            "compared": compare_rests(before, after),
        }
    peer = run / f"peer-samples-{point}.jsonl"
    if peer.exists() and len(quiet) == 2:
        samples = updates.read_jsonl(peer)
        devices = gpus_of(run / f"peer-start-{point}.txt", "peer GPU ")
        before = rest_readings(samples, quiet[0], devices)
        after = rest_readings(samples, quiet[1], devices)
        result["peer_rest"] = {
            "before": before,
            "after": after,
            "compared": compare_rests(before, after),
        }

    if control is not None:
        reference = updates.read_jsonl(control / "requests.jsonl")
        result["integrity"] = integrity(records, reference)
        if control.name == point:
            result["control_self"] = control_self(reference)
    return result


def fmt(value: Any, digits: int = 1) -> str:
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def markdown(result: dict[str, Any]) -> str:
    lines = [
        f"# {result['point']}",
        "",
        f"Requests measured: {result['requests']}.",
        "",
    ]
    if "kinds" in result:
        lines += [
            "| Kind | cycles | converged | faulted "
            "| recovery ms median / p90 / max "
            "| reference ms median / max "
            "| fault after convergence ms | fallback lines |",
            "| --- | ---: | ---: | ---: | --- | --- | ---: | --- |",
        ]
        for kind, row in result["kinds"].items():
            rec, ref = row["recovery_ms"], row["reference_ms"]
            lines.append(
                f"| {kind} | {row['cycles']} | {row['converged']} | "
                f"{row['faulted']} | "
                f"{fmt(rec['median'])} / {fmt(rec['p90'])} / "
                f"{fmt(rec['max'])} | "
                f"{fmt(ref['median'])} / {fmt(ref['max'])} | "
                f"{fmt(row['since_converged_ms']['median'])} | "
                f"{json.dumps(row['fallback'])} |"
            )
        lines.append("")
    else:
        for row in result["faults"]:
            lines.append(
                f"- {row['name']}: matches {row.get('matches')}, recovery "
                f"{fmt(row.get('recovery_ms'))} ms (reference "
                f"{fmt(row.get('reference_ms'))} ms)"
            )
            ends = row.get("ends")
            if ends:
                lines.append(
                    f"  - in flight before the kill: "
                    f"{json.dumps(ends['in_flight'])}; of the "
                    f"{ends['spanning']} requests in flight at it, "
                    f"{ends['completed']} completed, failed: "
                    f"{json.dumps(ends['failed'])}; first completion "
                    f"{fmt(ends['first_completion_ms'])} ms after it"
                )
        lines.append("")
    steady_ms = result["steady_ms"]
    lines += [
        f"Steady arrival gaps (ms): p50 {fmt(steady_ms['p50'], 2)}, p99 "
        f"{fmt(steady_ms['p99'], 2)}, max {fmt(steady_ms['max'], 2)} over "
        f"{steady_ms['n']} gaps.",
        "",
        f"Log: {json.dumps(result['log'])}",
        "",
    ]
    for name in ("rest", "peer_rest"):
        rest = result.get(name)
        if not rest:
            continue
        compared = rest["compared"]
        lines += [
            f"{name}: samples {rest['before'].get('samples')} / "
            f"{rest['after'].get('samples')}; "
            f"returned: {compared['returned']}; "
            f"differs: {json.dumps(compared['readings'])}; GPUs: "
            f"{json.dumps(compared['gpus'])}; processes differ: "
            f"{compared['processes'] is not None}",
            "",
        ]
    check = result.get("integrity")
    if check:
        lines += [
            f"Integrity: {check['requests']} requests, "
            f"{len(check['incomplete'])} "
            f"incomplete, {len(check['miscounted'])} miscounted, "
            f"{check['exact']}/{check['compared']} exactly the control's, "
            f"{len(check['departed'])} departing beyond a near tie.",
            "",
        ]
    if result.get("control_self"):
        lines += [
            f"Control against itself: {json.dumps(result['control_self'])}",
            "",
        ]
    return "\n".join(lines)


#: The formal points, in the summary's order (protocol.md section 9).
FORMAL = (
    "plugin-run",
    "deadline-run",
    "remote-transfer-run",
    "remote-engine-run",
    "remote-daemon-run",
)


def summarize(root: Path) -> str:
    """Every formal point under `root/runs` against `root/control/control`,
    and the control against itself, into `root/results.json` and the
    Markdown it returns (written to `root/summary.md`).
    """  # noqa: D205
    control = root / "control" / "control"
    results = {"control": measure(root / "control", "control", control)}
    for point in FORMAL:
        if (root / "runs" / point / "timeline.json").exists():
            results[point] = measure(root / "runs", point, control)
    (root / "results.json").write_text(json.dumps(results, indent=1) + "\n")
    parts = [
        "# Faults",
        "",
        "Protocol: `tools/cases/faults/protocol.md`. Qwen3.6-35B-A3B on GB200; "
        "written by `tools/cases/faults/report.py --summary` from "
        "`results.json`.",
        "",
    ]
    parts += [markdown(result) for result in results.values()]
    text = "\n".join(parts) + "\n"
    (root / "summary.md").write_text(text)
    return text


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run", type=Path)
    parser.add_argument("point", nargs="?")
    parser.add_argument("--control", type=Path)
    parser.add_argument("--json", type=Path)
    parser.add_argument("--markdown", type=Path)
    parser.add_argument(
        "--summary",
        action="store_true",
        help="RUN is the experiment's root: summarize every formal point",
    )
    args = parser.parse_args()
    if args.summary:
        print(summarize(args.run))
        return
    result = measure(args.run, args.point, args.control)
    if args.json:
        args.json.write_text(json.dumps(result, indent=1) + "\n")
    if args.markdown:
        args.markdown.write_text(markdown(result) + "\n")
    print(markdown(result))


if __name__ == "__main__":
    main()
