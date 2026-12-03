"""Measures the composition experiment's runs and writes its summary.

`python3 report.py ROOT` reads `ROOT` (`artifacts/ownership/composition`): the
`alone` bundle under `calibration/`, and for each repetition `r<n>/` the
bundles `<package>-<level>/` (`requests.jsonl`, `summary.json`), the samples
of its suite (`samples-<package>-rates.jsonl`) and its server log
(`server-logs/`), and writes `ROOT/results.json` and `ROOT/summary.md`
(protocol.md sections 6 to 8). With `--run DIR` it measures the points of
one run directory alone (a slice) and prints them.

A suite's points share one deployment start, whose log is named after the
suite's first point: conflict is measured over the whole start (its log and
the refusal counters between its first and last sample), per package and
run, beside each point's own window.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any

TENANTS = ("interactive", "batch")

#: Each tenant's objective: TTFT and TPOT bounds in ms (protocol.md section 2,
#: MLPerf Inference v5.0's interactive and server LLM scenarios).
SLO = {"interactive": (450.0, 40.0), "batch": (2000.0, 200.0)}

PACKAGES = ("single", "role", "tenant")
LEVELS = ("low", "high")
REPLICAS = ("0", "1")

#: The deployment counters read per replica, by what they count.
PER_REPLICA = {
    "admitted": "evoserve_scheduler_admitted_requests_total",
    "tokens": "evoserve_batch_tokens_total",
    "imported": "evoserve_request_imports_total",
    "batches": "evoserve_batches_total",
    "refusals": "evoserve_schedule_refusals_total",
}

#: The log lines of a conflict (protocol.md section 6).
CONFLICT = {
    "schedule_faulted": "the schedule faulted",
    "router_faulted": "faulted on the request path",
    "lends_no_share": "lends no share",
    "mount_refused": "mount point refused",
    "returned_illegal": "the schedule returned",
}

ESCAPES = re.compile(r"\x1b\[[0-9;]*m")


def percentile(values: list[float], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    low, high = math.floor(position), math.ceil(position)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text().splitlines()
        if line.strip()
    ]


def tenant_of(record: dict[str, Any]) -> str:
    return (record.get("example") or {}).get("metadata", {}).get("tenant", "")


def alone_latency(bundle: Path) -> dict[str, float]:
    """Each tenant's median end-to-end latency alone, in ms."""
    records = read_jsonl(bundle / "requests.jsonl")
    return {
        tenant: statistics.median(
            r["e2e_ms"]
            for r in records
            if tenant_of(r) == tenant and r.get("success")
        )
        for tenant in TENANTS
    }


def window_of(records: list[dict[str, Any]]) -> tuple[float, float]:
    """The measured window in wall seconds: the first send to the last event."""
    start = min(r["client_send_time"] for r in records)
    end = max(
        r["final_event_time"] for r in records if r.get("final_event_time")
    )
    return start, end


def counters(samples: list[dict[str, Any]], low: float, high: float) -> dict:
    """Per replica, each counter's increase between the samples nearest the
    window's start and end (a counter not yet exported reads 0).
    """  # noqa: D205
    scraped = [s for s in samples if "m" in s]
    if not scraped:
        return {}
    first = min(scraped, key=lambda s: abs(s["t"] - low))
    last = min(scraped, key=lambda s: abs(s["t"] - high))

    def total(sample: dict, family: str, replica: str) -> float:
        return sum(
            value
            for key, value in sample["m"].items()
            if key.split("{", 1)[0] == family and f'replica="{replica}"' in key
        )

    return {
        replica: {
            name: total(last, family, replica) - total(first, family, replica)
            for name, family in PER_REPLICA.items()
        }
        for replica in REPLICAS
    }


def held_max(samples: list[dict[str, Any]], low: float, high: float) -> float:
    """The most requests the leader held unrouted at once between `low` and
    `high` (wall seconds): a request the schedule places nowhere waits there,
    and only such a request is subject to the request path's starvation bound.
    """  # noqa: D205
    return max(
        (
            s["m"].get("evoserve_requests_held", 0.0)
            for s in samples
            if "m" in s and low <= s["t"] <= high
        ),
        default=0.0,
    )


def conflicts(log: Path) -> dict[str, int]:
    text = (
        ESCAPES.sub("", log.read_text(errors="replace")) if log.exists() else ""
    )
    return {key: text.count(phrase) for key, phrase in CONFLICT.items()}


def measure_point(
    bundle: Path,
    samples: list[dict[str, Any]],
    alone: dict[str, float] | None,
    offset: float,
) -> dict[str, Any]:
    """One point's metrics (protocol.md section 6). `offset` turns the
    harness's run clock into wall seconds (the bundle's `run.json`).
    """  # noqa: D205
    records = read_jsonl(bundle / "requests.jsonl")
    summary = json.loads((bundle / "summary.json").read_text())
    metrics = summary.get("metrics", {})
    ok = [r for r in records if r.get("success")]
    start, end = window_of(records)
    span = end - start
    result: dict[str, Any] = {
        "requests": len(records),
        "succeeded": len(ok),
        "complete": sum(
            r.get("finish_reason") == "length"
            and r.get("output_len") == r.get("requested_output_len")
            for r in ok
        ),
        "output_throughput": metrics.get("output_throughput"),
        "request_throughput": metrics.get("request_throughput"),
        "window_s": span,
        "tenants": {},
    }
    met_total = 0
    slowdowns = {}
    for tenant in TENANTS:
        mine = [r for r in ok if tenant_of(r) == tenant]
        ttft = [r["ttft_ms"] for r in mine if r.get("ttft_ms") is not None]
        tpot = [r["tpot_ms"] for r in mine if r.get("tpot_ms") is not None]
        bound_ttft, bound_tpot = SLO[tenant]
        met = sum(
            r.get("ttft_ms") is not None
            and r.get("tpot_ms") is not None
            and r["ttft_ms"] <= bound_ttft
            and r["tpot_ms"] <= bound_tpot
            for r in mine
        )
        met_total += met
        row = {
            "requests": len(mine),
            "ttft_ms": {
                f"p{q}": percentile(ttft, q / 100) for q in (50, 90, 99)
            },
            "tpot_ms": {
                f"p{q}": percentile(tpot, q / 100) for q in (50, 90, 99)
            },
            "slo_attainment": met / len(mine) if mine else None,
        }
        if alone:
            slowdown = [r["e2e_ms"] / alone[tenant] for r in mine]
            row["mean_slowdown"] = (
                statistics.mean(slowdown) if slowdown else None
            )
            slowdowns[tenant] = row["mean_slowdown"]
        result["tenants"][tenant] = row
    result["goodput"] = met_total / span if span > 0 else None
    values = [value for value in slowdowns.values() if value is not None]
    if len(values) == len(TENANTS):
        result["fairness"] = sum(values) ** 2 / (
            len(values) * sum(v * v for v in values)
        )
    result["replicas"] = counters(samples, start + offset, end + offset)
    result["held_max"] = held_max(samples, start + offset, end + offset)
    return result


def division_holds(package: str, point: dict[str, Any]) -> bool | None:
    """Validity 4 (protocol.md section 8): `role` hands every completed
    request to replica 1, `tenant` admits each tenant's requests on its own
    replica alone; `single` divides nothing (None).
    """  # noqa: D205
    replicas = point["replicas"]
    if not replicas:
        return False
    if package == "role":
        return replicas["1"]["imported"] == point["succeeded"]
    if package == "tenant":
        tenants = point["tenants"]
        return (
            replicas["0"]["admitted"] == tenants["interactive"]["requests"]
            and replicas["1"]["admitted"] == tenants["batch"]["requests"]
        )
    return None


def clock_offset(bundle: Path) -> float:
    """Wall seconds minus the harness's run clock: request times are in the
    run clock, which starts with the point (`run.json`'s `started_at`, wall
    seconds), samples in wall seconds. The counters are sampled once a
    second, so the point's start is precise enough to find the samples
    nearest its window.
    """  # noqa: D205
    return float(json.loads((bundle / "run.json").read_text())["started_at"])


def measure_run(run: Path, alone: dict[str, float] | None) -> dict[str, Any]:
    """The run's points and, per suite (one deployment start), its conflict
    evidence over the start: the log's lines, the refused answers between the
    start's first and last samples, and the most requests held unrouted.
    """  # noqa: D205
    points = {}
    suites = {}
    for bundle in sorted(
        p for p in run.iterdir() if (p / "requests.jsonl").exists()
    ):
        name = bundle.name
        suite = name.rsplit("-", 1)[0] + "-rates"
        samples_path = next(
            (
                path
                for path in (
                    run / f"samples-{suite}.jsonl",
                    run / f"samples-{name}.jsonl",
                )
                if path.exists()
            ),
            None,
        )
        samples = read_jsonl(samples_path) if samples_path else []
        point = measure_point(bundle, samples, alone, clock_offset(bundle))
        package = name.rsplit("-", 1)[0]
        point["division_holds"] = division_holds(package, point)
        points[name] = point
        if package not in suites:
            logs = sorted((run / "server-logs").glob(f"{package}-*.log"))
            scraped = [s for s in samples if "m" in s]
            whole = (
                counters(scraped, scraped[0]["t"], scraped[-1]["t"])
                if scraped
                else {}
            )
            suites[package] = {
                "log": [path.name for path in logs],
                "conflict_log": conflicts(logs[0])
                if logs
                else dict.fromkeys(CONFLICT, 0),
                "refusals": sum(
                    counts["refusals"] for counts in whole.values()
                ),
                "held_max": held_max(samples, float("-inf"), float("inf")),
            }
    return {"points": points, "suites": suites}


def spread(values: list[float | None]) -> dict[str, Any]:
    present = [v for v in values if v is not None]
    return {
        "n": len(present),
        "median": statistics.median(present) if present else None,
        "min": min(present) if present else None,
        "max": max(present) if present else None,
    }


def cell(stats: dict[str, Any], digits: int = 1) -> str:
    """A median with its minimum and maximum in brackets, `—` when none."""
    if not stats["n"]:
        return "—"
    median, low, high = (
        f"{stats[key]:.{digits}f}" for key in ("median", "min", "max")
    )
    return f"{median} [{low}–{high}]"


def row(*cells: object) -> str:
    """One Markdown table row of `cells`."""
    return "| " + " | ".join(str(value) for value in cells) + " |"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", type=Path)
    parser.add_argument("--run", type=Path)
    args = parser.parse_args()

    alone_bundle = args.root / "calibration" / "alone"
    alone = alone_latency(alone_bundle) if alone_bundle.exists() else None
    if args.run:
        print(json.dumps(measure_run(args.run, alone), indent=1))
        return

    runs = {
        path.name: measure_run(path, alone)
        for path in sorted(args.root.glob("r[0-9]"))
        if path.is_dir()
    }
    table: dict[str, dict[str, Any]] = defaultdict(dict)
    for package in PACKAGES:
        for level in LEVELS:
            name = f"{package}-{level}"
            measured = [
                run["points"][name]
                for run in runs.values()
                if name in run["points"]
            ]

            def pick(path, rows=measured):
                values = []
                for row in rows:
                    value = row
                    for key in path:
                        value = (
                            (value or {}).get(key)
                            if isinstance(value, dict)
                            else None
                        )
                    values.append(value)
                return spread(values)

            entry = {
                "valid": len(measured),
                "output_throughput": pick(["output_throughput"]),
                "request_throughput": pick(["request_throughput"]),
                "goodput": pick(["goodput"]),
                "fairness": pick(["fairness"]),
            }
            for tenant in TENANTS:
                for metric in ("ttft_ms", "tpot_ms"):
                    for q in ("p50", "p90", "p99"):
                        entry[f"{tenant}_{metric}_{q}"] = pick(
                            ["tenants", tenant, metric, q]
                        )
                entry[f"{tenant}_slo"] = pick(
                    ["tenants", tenant, "slo_attainment"]
                )
                entry[f"{tenant}_slowdown"] = pick(
                    ["tenants", tenant, "mean_slowdown"]
                )
            for replica in REPLICAS:
                for counter in PER_REPLICA:
                    entry[f"replica{replica}_{counter}"] = pick(
                        ["replicas", replica, counter]
                    )
            entry["complete"] = sum(
                row["complete"] == row["requests"] for row in measured
            )
            entry["division_holds"] = [
                row["division_holds"] for row in measured
            ]
            entry["held_max"] = max(
                (row["held_max"] for row in measured), default=0.0
            )
            table[package][level] = entry

    (args.root / "results.json").write_text(
        json.dumps({"alone_ms": alone, "runs": runs, "table": table}, indent=1)
        + "\n"
    )

    lines = [
        "# Composed schedules",
        "",
        "Protocol: `tools/cases/composition/protocol.md`. Qwen3.6-35B-A3B on "
        "two GB200 of one host (one replica each), two tenants under Poisson "
        "arrivals. A cell is the median of the valid repetitions, their "
        "minimum and maximum in brackets. Written by "
        "`tools/cases/composition/report.py` from `results.json`.",
        "",
        f"Alone (median end-to-end ms): {json.dumps(alone)}",
        "",
        "## Throughput, goodput and fairness",
        "",
        row(
            "Package",
            "rate",
            "valid",
            "output tok/s",
            "req/s",
            "goodput req/s",
            "Jain fairness",
            "interactive SLO",
            "batch SLO",
        ),
        row("---", "---", "---:", *["---"] * 6),
    ]
    for package in PACKAGES:
        for level in LEVELS:
            e = table[package][level]
            lines.append(
                row(
                    package,
                    level,
                    e["valid"],
                    cell(e["output_throughput"]),
                    cell(e["request_throughput"], 2),
                    cell(e["goodput"], 2),
                    cell(e["fairness"], 3),
                    cell(e["interactive_slo"], 3),
                    cell(e["batch_slo"], 3),
                )
            )
    lines += [
        "",
        "## Latency per tenant (ms)",
        "",
        row(
            "Package",
            "rate",
            "tenant",
            "TTFT p50",
            "TTFT p99",
            "TPOT p50",
            "TPOT p99",
            "mean slowdown",
        ),
        row(*["---"] * 8),
    ]
    for package in PACKAGES:
        for level in LEVELS:
            e = table[package][level]
            for tenant in TENANTS:
                lines.append(
                    row(
                        package,
                        level,
                        tenant,
                        cell(e[f"{tenant}_ttft_ms_p50"]),
                        cell(e[f"{tenant}_ttft_ms_p99"]),
                        cell(e[f"{tenant}_tpot_ms_p50"], 2),
                        cell(e[f"{tenant}_tpot_ms_p99"], 2),
                        cell(e[f"{tenant}_slowdown"], 2),
                    )
                )
    lines += [
        "",
        "## Per replica (increase over the window)",
        "",
        row(
            "Package",
            "rate",
            "replica",
            "admitted",
            "tokens computed",
            "imported",
            "batches",
        ),
        row(*["---"] * 7),
    ]
    for package in PACKAGES:
        for level in LEVELS:
            e = table[package][level]
            for replica in REPLICAS:
                lines.append(
                    row(
                        package,
                        level,
                        replica,
                        *(
                            cell(e[f"replica{replica}_{counter}"], 0)
                            for counter in (
                                "admitted",
                                "tokens",
                                "imported",
                                "batches",
                            )
                        ),
                    )
                )
    lines += [
        "",
        "## Validity (protocol.md section 8)",
        "",
        row(
            "Package",
            "rate",
            "runs complete",
            "division holds per run",
            "most requests held unrouted",
        ),
        row("---", "---", "---:", "---", "---:"),
    ]
    for package in PACKAGES:
        for level in LEVELS:
            e = table[package][level]
            lines.append(
                row(
                    package,
                    level,
                    f"{e['complete']} of {e['valid']}",
                    json.dumps(e["division_holds"]),
                    f"{e['held_max']:.0f}",
                )
            )
    lines += [
        "",
        "## Conflict over each deployment start (pass: all zero)",
        "",
        row("Run", "package", "refused answers", "log lines"),
        row("---", "---", "---:", "---"),
    ]
    for run_name, run in runs.items():
        for package in PACKAGES:
            suite = run["suites"].get(package)
            if suite is None:
                continue
            lines.append(
                row(
                    run_name,
                    package,
                    f"{suite['refusals']:.0f}",
                    json.dumps(suite["conflict_log"]),
                )
            )
    (args.root / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
