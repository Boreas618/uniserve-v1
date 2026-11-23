"""Writes the serving-cost comparison's summary.md and results.json.

`python3 report.py <e2 directory>` reads every run under
`<e2>/<system>/<run>/` (protocol.md) and writes `<e2>/results.json` and
`<e2>/summary.md`:

- each point's harness metrics and its validity (protocol section 8: the
  harness's validation, and every request's 1024 prompt and 1024 output
  tokens by the server's usage), and per point the median of the valid
  repetitions `r1`..`r3` with their minimum and maximum; the slices are
  reported on their own;
- for EvoServe, the cost counters' increase over each point's window
  (`server_metrics.json`) as the per-step figures of protocol section 6, the
  buffer pool's logged ledger over the window, and the step time and
  throughput derived without the checks (section 7).

A run that is missing or invalid is reported as such and enters no median.
"""

from __future__ import annotations

import json
import re
import statistics
import sys
from datetime import UTC, datetime
from pathlib import Path

SYSTEMS = ("evoserve", "vllm", "sglang")
POINTS = ("c1", "c16", "c64", "c256")
RUNS = ("r1", "r2", "r3")
PROMPT_TOKENS = 1024
OUTPUT_TOKENS = 1024

#: One clock read on the Grace (Neoverse-V2) cores: half of an
#: `Instant::now` and `elapsed` pair, measured at 66 ns. A timed entry's
#: interval holds about one read.
CLOCK_READ_S = 33e-9

#: The harness's metrics a point reports: name, path in `metrics`.
METRICS = (
    ("output_tok_s", ("output_throughput",)),
    ("total_tok_s", ("total_throughput",)),
    ("request_s", ("request_throughput",)),
    ("ttft_p50_ms", ("ttft_ms", "p50")),
    ("ttft_p99_ms", ("ttft_ms", "p99")),
    ("tpot_p50_ms", ("tpot_ms", "p50")),
    ("tpot_p99_ms", ("tpot_ms", "p99")),
    ("itl_p50_ms", ("itl_ms", "p50")),
    ("itl_p99_ms", ("itl_ms", "p99")),
)

#: EvoServe's per-step figures aggregated over the repetitions: paths in a
#: point's `costs`.
COSTS = (
    ("step_ms",),
    ("steps_per_batch",),
    ("batch_ms",),
    ("checks_us_per_batch",),
    ("ledger", "operations_per_step"),
    ("ledger", "inputs_per_step"),
    ("ledger", "us_per_step"),
    ("boundary", "us_per_step", "answers"),
    ("boundary", "us_per_step", "views"),
    ("boundary", "us_per_step", "next"),
    ("boundary", "us_per_step", "reject"),
    ("boundary", "us_per_step", "pick"),
    ("boundary", "us_per_call", "next"),
    ("boundary", "us_per_call", "reject"),
    ("boundary", "us_per_call", "pick"),
    ("boundary", "fuel_per_call", "next"),
    ("boundary", "fuel_per_call", "reject"),
    ("boundary", "fuel_per_call", "pick"),
    ("boundary", "us_per_call", "route"),
    ("boundary", "fuel_per_call", "route"),
    ("checks_us_per_step",),
    ("checks_share_of_step",),
    ("clock_bias_us_per_step",),
    ("derived_unchecked", "step_ms"),
    ("derived_unchecked", "output_tok_s_upper"),
    ("device", "busy_share"),
    ("device", "formation_ms_per_batch"),
    ("device", "worker_wait_ms_per_batch"),
    ("device", "device_ms_per_batch"),
    ("buffer_pool", "us_per_step"),
    ("buffer_pool", "inputs_per_step"),
)

SERIES = re.compile(r"^([A-Za-z_:][A-Za-z0-9_:]*)(?:\{(.*)\})?$")
LABEL = re.compile(r'([A-Za-z_][A-Za-z0-9_]*)=("(?:[^"\\]|\\.)*")')
STAMP = re.compile(r"(\d{2})-(\d{2}) (\d{2}):(\d{2}):(\d{2})")
COLOUR = re.compile(r"\x1b\[[0-9;]*m")


def series(key: str) -> tuple[str, dict[str, str]]:
    """Split a Prometheus series key into its metric name and labels."""
    match = SERIES.match(key)
    if not match:
        return key, {}
    pairs = LABEL.findall(match.group(2) or "")
    return match.group(1), {name: json.loads(text) for name, text in pairs}


def grouped(before: dict, after: dict) -> dict:
    """Group the increases of the series `after` holds by metric name.

    The result maps a metric name to one `(labels, increase)` per series.
    """
    out: dict = {}
    for key, value in after.items():
        if value is None:
            continue
        name, labels = series(key)
        increase = value - (before.get(key) or 0.0)
        out.setdefault(name, []).append((labels, increase))
    return out


def increases(bundle: Path, start: float, end: float) -> tuple[dict, float]:
    """Read each counter's increase over a point's window, and its span.

    The harness's reads of the store just before and after the window
    (`server_metrics.json`) are used when it holds them, spanning the window
    itself; otherwise the run's once-a-second scrapes (`metrics.jsonl` beside
    the bundle), the scrape nearest each edge, spanning the time between the
    two scrapes. A counter the scheduler reports once a second lags its
    activity by up to a report period at both edges alike.
    """
    path = bundle / "server_metrics.json"
    if path.exists():
        read = json.loads(path.read_text())
        for origin, after in (read.get("after") or {}).items():
            before = (read.get("before") or {}).get(origin)
            if after is not None and before is not None:
                return grouped(before, after), end - start
    scrapes = bundle.parent / "metrics.jsonl"
    if not scrapes.exists():
        return {}, 0.0
    samples = [json.loads(line) for line in scrapes.read_text().splitlines()]
    if not samples:
        return {}, 0.0
    first = min(samples, key=lambda sample: abs(sample["t"] - start))
    last = min(samples, key=lambda sample: abs(sample["t"] - end))
    return grouped(first["m"], last["m"]), last["t"] - first["t"]


def total(counters: dict, name: str, **match: str) -> float:
    """Sum the increase of `name` over the series whose labels hold `match`."""
    return sum(
        value
        for labels, value in counters.get(name, [])
        if all(labels.get(key) == want for key, want in match.items())
    )


def by_label(counters: dict, name: str, label: str) -> dict[str, float]:
    """Sum the increase of `name` per value of its label `label`."""
    out: dict[str, float] = {}
    for labels, value in counters.get(name, []):
        if label in labels:
            out[labels[label]] = out.get(labels[label], 0.0) + value
    return out


def dig(record, path: tuple[str, ...]):
    """Follow `path` through nested dictionaries; None where it ends."""
    for key in path:
        if not isinstance(record, dict) or key not in record:
            return None
        record = record[key]
    return record


def requests_valid(bundle: Path) -> tuple[bool, str]:
    """Check every measured request's success and token counts.

    Every request must succeed, end by its length, and carry exactly the
    protocol's prompt and output tokens by the server's usage. The second
    value names the first request that does not.
    """
    path = bundle / "requests.jsonl"
    if not path.exists():
        return False, "no requests.jsonl"
    for line in path.read_text().splitlines():
        record = json.loads(line)
        name = record.get("request_id")
        if not record.get("success"):
            return False, f"{name} failed: {record.get('error')}"
        if record.get("prompt_len") != PROMPT_TOKENS:
            return False, f"{name} prompt {record.get('prompt_len')}"
        if record.get("output_len") != OUTPUT_TOKENS:
            return False, f"{name} output {record.get('output_len')}"
        if record.get("finish_reason") != "length":
            return False, f"{name} finished {record.get('finish_reason')}"
    return True, ""


def window(bundle: Path, summary: dict) -> tuple[float, float, float]:
    """Return the point's window: its length, start and end in seconds.

    The length is the harness's denominator (output tokens over output
    throughput); start and end place it on the wall clock: the run's start
    plus the first measured send and the last measured final event.
    """
    output = dig(summary, ("metrics", "total_output_tokens")) or 0.0
    rate = dig(summary, ("metrics", "output_throughput")) or 0.0
    length = output / rate if rate else 0.0
    started = json.loads((bundle / "run.json").read_text())["started_at"]
    sends, ends = [], []
    for line in (bundle / "requests.jsonl").read_text().splitlines():
        record = json.loads(line)
        sends.append(record["client_send_time"])
        ends.append(record["final_event_time"])
    return length, started + min(sends), started + max(ends)


def pool_lines(run_dir: Path, year: int) -> list[tuple[float, dict]]:
    """Read the buffer pool's ledger lines of a run's server logs.

    Each line gives its timestamp on the wall clock (the end of its period)
    and its numeric fields. The log writes `MM-DD HH:MM:SS` in the host's
    time zone, UTC on the measurement host, with terminal colour codes; the
    year is the run's.
    """
    logs = run_dir / "server-logs"
    out = []
    for log in sorted(logs.glob("*.log")) if logs.exists() else []:
        for raw in log.read_text(errors="replace").splitlines():
            if "the buffer pool's ledger" not in raw:
                continue
            line = COLOUR.sub("", raw)
            stamp = STAMP.search(line)
            if not stamp:
                continue
            month, day, hour, minute, second = map(int, stamp.groups())
            at = datetime(
                year, month, day, hour, minute, second, tzinfo=UTC
            ).timestamp()
            fields = re.findall(r"(\w+)=(\d+(?:\.\d+)?)\b", line)
            out.append((at, {key: float(value) for key, value in fields}))
    return out


def pool_over(lines, start: float, end: float) -> dict | None:
    """Rate the buffer pool's ledger over the lines inside a window.

    A line counts when its whole period lies in `[start, end]`; the rates
    are per second of the counted periods.
    """
    inside = [
        fields
        for at, fields in lines
        if at - fields.get("period_ms", 0.0) / 1e3 >= start and at <= end
    ]
    seconds = sum(fields.get("period_ms", 0.0) for fields in inside) / 1e3
    if not inside or seconds <= 0:
        return None

    def take(key: str) -> float:
        return sum(fields.get(key, 0.0) for fields in inside)

    return {
        "lines": len(inside),
        "seconds": seconds,
        "requests_per_s": take("requests") / seconds,
        "completed_per_s": take("completed") / seconds,
        "ticks_per_s": take("ticks") / seconds,
        "us_per_s": (
            take("request_us") + take("completed_us") + take("tick_us")
        )
        / seconds,
        "us_per_request": take("request_us") / max(take("requests"), 1.0),
        "us_per_completed": take("completed_us") / max(take("completed"), 1.0),
    }


def ratio(numerators: dict, denominators: dict, scale: float = 1.0) -> dict:
    """Divide each key's numerator by its nonzero denominator."""
    return {
        key: value / denominators[key] * scale
        for key, value in numerators.items()
        if denominators.get(key)
    }


def costs(bundle: Path, edges: tuple, rate: float, pool) -> dict | None:
    """Compute EvoServe's check costs over one point's window.

    Protocol sections 6 and 7: per step of the window, the ledger's
    operations, machine inputs and host time, the boundary's calls, time and
    fuel, the checks' share of the step, the device's busy share and the
    batches' wait for their worker, and the derived step without the checks.
    `edges` are the window's start and end on the wall clock, and `rate` the
    output throughput.
    """
    counters, length = increases(bundle, *edges)
    if length <= 0:
        return None
    steps = total(
        counters, "evoserve_ledger_operations_total", operation="step"
    )
    if steps <= 0:
        return None
    operations = by_label(
        counters, "evoserve_ledger_operations_total", "operation"
    )
    inputs = by_label(counters, "evoserve_ledger_inputs_total", "operation")
    ledger_s = by_label(counters, "evoserve_ledger_seconds_total", "operation")
    calls = by_label(counters, "evoserve_boundary_calls_total", "call")
    fuel = by_label(counters, "evoserve_boundary_fuel_total", "call")
    boundary_s = by_label(counters, "evoserve_boundary_seconds_total", "call")
    stream = by_label(counters, "evoserve_stream_seconds_total", "state")
    phases = by_label(
        counters, "evoserve_scheduler_domain_seconds_total", "phase"
    )
    batches = total(counters, "evoserve_batches_total")
    launched = total(
        counters, "evoserve_scheduler_domain_calls_total", status="launched"
    )

    step_s = length / steps
    ledger = sum(ledger_s.values()) / steps
    answers = boundary_s.get("answers", 0.0) / steps
    checks = ledger + answers
    # Each timed entry holds about one clock read: every ledger operation but
    # the untimed progress reads, and every answer check.
    timed = sum(v for k, v in operations.items() if k != "progress")
    timed += calls.get("answers", 0.0)
    unchecked = step_s - checks
    device = stream.get("busy", 0.0) + stream.get("gap", 0.0)
    out = {
        "counted_s": length,
        "steps": steps,
        "batches": batches,
        "steps_per_batch": steps / batches if batches else None,
        "step_ms": step_s * 1e3,
        # A step is one decision; a step that formed nothing (every request's
        # call in flight) is one too. Per batch the device ran instead:
        "batch_ms": length / batches * 1e3 if batches else None,
        "checks_us_per_batch": checks * steps / batches * 1e6
        if batches
        else None,
        "ledger": {
            "operations_per_step": sum(operations.values()) / steps,
            "by_operation_per_step": {
                key: value / steps for key, value in operations.items()
            },
            "inputs_per_step": sum(inputs.values()) / steps,
            "us_per_step": ledger * 1e6,
            "us_per_step_by_operation": {
                key: value / steps * 1e6 for key, value in ledger_s.items()
            },
            "ns_per_operation": ratio(ledger_s, operations, 1e9),
        },
        "boundary": {
            "calls_per_step": ratio(calls, dict.fromkeys(calls, steps)),
            "us_per_step": ratio(
                boundary_s, dict.fromkeys(boundary_s, steps), 1e6
            ),
            "us_per_call": ratio(boundary_s, calls, 1e6),
            "fuel_per_call": ratio(fuel, calls),
        },
        "checks_us_per_step": checks * 1e6,
        "checks_share_of_step": checks / step_s,
        "clock_bias_us_per_step": timed / steps * CLOCK_READ_S * 1e6,
        "derived_unchecked": {
            "step_ms": unchecked * 1e3,
            "output_tok_s_upper": rate * step_s / unchecked
            if unchecked > 0
            else None,
        },
        # Whether the checks overlapped the device: the scheduler's time from a
        # step's start to its batch's submission (`queue`, charged to every
        # call of the batch), the batch's wait in its worker's queue before it
        # ran (`launch`), and its device time, each per batch.
        "device": {
            "busy_share": stream.get("busy", 0.0) / device if device else None,
            "gap_share": stream.get("gap", 0.0) / device if device else None,
            "formation_ms_per_batch": phases.get("queue", 0.0) / launched * 1e3
            if launched
            else None,
            "worker_wait_ms_per_batch": phases.get("launch", 0.0)
            / batches
            * 1e3
            if batches
            else None,
            "device_ms_per_batch": phases.get("device", 0.0) / batches * 1e3
            if batches
            else None,
        },
    }
    if pool is not None and length > 0:
        steps_per_s = steps / length
        inputs_per_s = pool["requests_per_s"] + pool["completed_per_s"]
        out["buffer_pool"] = dict(
            pool,
            inputs_per_step=inputs_per_s / steps_per_s,
            us_per_step=pool["us_per_s"] / steps_per_s,
        )
    return out


def point(system: str, run_dir: Path, name: str) -> dict:
    """Read one point of one run: metrics, validity and EvoServe's costs."""
    bundle = run_dir / f"{system}-{name}"
    if not (bundle / "summary.json").exists():
        return {"valid": False, "why": "no bundle"}
    summary = json.loads((bundle / "summary.json").read_text())
    validation = summary.get("validation", {})
    rows_valid, why = requests_valid(bundle)
    harness_valid = bool(validation.get("valid"))
    record = {
        "valid": harness_valid and rows_valid,
        "why": why if harness_valid else f"harness: {validation}",
        "requests": summary.get("ok_count"),
        "metrics": {
            key: dig(summary, ("metrics", *path)) for key, path in METRICS
        },
    }
    length, start, end = window(bundle, summary)
    record["window_s"] = length
    if system == "evoserve":
        year = datetime.fromtimestamp(start, UTC).year
        pool = pool_over(pool_lines(run_dir, year), start, end)
        rate = record["metrics"]["output_tok_s"] or 0.0
        record["costs"] = costs(bundle, (start, end), rate, pool)
    return record


def spread(values: list) -> dict | None:
    """Summarise values as their median, minimum, maximum and count."""
    values = [value for value in values if value is not None]
    if not values:
        return None
    return {
        "median": statistics.median(values),
        "min": min(values),
        "max": max(values),
        "n": len(values),
    }


def aggregate(system: str, valid: list[dict]) -> dict:
    """Aggregate a point's valid repetitions, metric by metric."""
    out = {
        key: spread([record["metrics"][key] for record in valid])
        for key, _ in METRICS
    }
    if system == "evoserve":
        for path in COSTS:
            values = [dig(record.get("costs"), path) for record in valid]
            out[".".join(path)] = spread(values)
    return out


def main() -> None:
    """Read every run under the directory named and write the summary."""
    root = Path(sys.argv[1])
    results: dict = {"systems": {}, "slices": {}}
    for system in SYSTEMS:
        if (root / system / "slice").exists():
            results["slices"][system] = point(
                system, root / system / "slice", "slice"
            )
        points = {}
        for name in POINTS:
            runs = {
                run: point(system, root / system / run, name)
                for run in RUNS
                if (root / system / run).exists()
            }
            valid = [record for record in runs.values() if record["valid"]]
            points[name] = {
                "runs": runs,
                "valid_runs": len(valid),
                "aggregate": aggregate(system, valid),
            }
        results["systems"][system] = points
    text = json.dumps(results, indent=2, sort_keys=True) + "\n"
    (root / "results.json").write_text(text)
    (root / "summary.md").write_text(summary_md(results))


def cell(stat: dict | None, digits: int = 1, scale: float = 1.0) -> str:
    """Format a spread as `median [min–max]`."""
    if not stat:
        return "—"
    median = stat["median"] * scale
    if stat["n"] == 1:
        return f"{median:.{digits}f}"
    low, high = stat["min"] * scale, stat["max"] * scale
    return f"{median:.{digits}f} [{low:.{digits}f}–{high:.{digits}f}]"


def row(cells: list[str]) -> str:
    """Format one Markdown table row."""
    return "| " + " | ".join(cells) + " |"


def table(header: list[str], rows: list[list[str]]) -> list[str]:
    """Format a Markdown table whose first column is text, the rest numbers."""
    rule = ["---"] + ["---:"] * (len(header) - 1)
    return [row(header), row(rule), *(row(cells) for cells in rows)]


INTRODUCTION = (
    "Protocol: `tools/cases/cost/protocol.md`. Qwen3.6-35B-A3B in BF16 on "
    "one GB200 (rank-2, GPU 0), a closed loop of `c` streams, 1024 prompt "
    "and 1024 output tokens a request, greedy, prefix cache off, no "
    "speculative decoding. A cell is the median of the valid repetitions, "
    "their minimum and maximum in brackets; `valid` counts them. Written by "
    "`tools/cases/cost/report.py` from `results.json`."
)

COST_NOTE = (
    "A step is one decision of the scheduler (the window over the steps it "
    "formed). Ledger figures are the verified core's operations on the "
    "scheduler's thread; `answers` is the boundary's answer checks; "
    "`checks` = ledger + answers; `bias` is the clock reads inside the timed "
    "entries (33 ns each), included in the measured times. The device's "
    "busy share and the batches' wait for their worker tell whether the "
    "checks overlapped device work."
)

BOUNDARY_NOTE = (
    "Host time per call (encoding, the call with its crossings back into the "
    "base, decoding) and fuel per call (WebAssembly instructions executed). "
    "`views` is the step's queue made for the schedule, per step; `route` is "
    "the engine process's routing decision of a request (protocol.md section "
    "11.1), off the step. The buffer pool's ledger runs on the Storage "
    "Server's thread, beside the step."
)

#: The mismatches between the systems that protocol.md section 9 discloses.
PARITY = (
    "Kernels are each system's own defaults on SM100: EvoServe its built-in "
    "kernel package; vLLM FlashInfer attention (trtllm-gen decode), the "
    "FlashInfer GDN prefill kernel and FlashInfer TRT-LLM MoE; SGLang "
    "trtllm_mha attention and Triton linear attention. Differences between "
    "systems mix kernels, batch formation and host overhead; the check cost "
    "is measured within EvoServe and does not depend on them.",
    "Batch formation is each system's default: vLLM mixes prompt chunks and "
    "decodes in one forward; SGLang runs prefill and decode batches apart; "
    "EvoServe forms a batch per function in the same step.",
    "Graphs: vLLM captures breakable graphs at token counts to 8192, "
    "which hold its decode batches of up to 256 sequences; SGLang decode "
    "graphs to 256 rows and breakable prefill graphs; EvoServe decode to "
    "256 rows (stated; its default stops at 128) and its default prefill "
    "buckets, to 8192 tokens and 256 rows.",
    "vLLM skips its vision tower (no image input in the workload); EvoServe "
    "and SGLang load it.",
    "EvoServe's counts come from a once-a-second scrape of /metrics, so a "
    "point's counted span differs from its window by up to about a second "
    "at each edge; per-step ratios are unaffected.",
    "The checks' times include one clock read each (the `bias` column).",
)

SLICE_KEYS = ("output_tok_s", "ttft_p50_ms", "tpot_p50_ms")

SLICE_NOTE = (
    "Each system's slice ran once, before the formal runs, to probe the "
    "setup; it enters no other table."
)

DERIVED_NOTE = (
    "Derived, not run: the step time without the checks, `T − checks`, and "
    "the output throughput it would give if every check lay on the step's "
    "critical path, an upper bound of the gain (protocol section 7). Where "
    "the device stayed busy and batches waited for their worker, the checks "
    "overlapped device work and the measured throughput is the derived one."
)


def summary_md(results: dict) -> str:
    """Write the summary's Markdown from the results."""
    lines = ["# Serving cost of the ownership checks (E2)", "", INTRODUCTION]

    rows = []
    for system, points in results["systems"].items():
        for name, data in points.items():
            a = data["aggregate"]
            rows.append(
                [system, name[1:], str(data["valid_runs"])]
                + [cell(a["output_tok_s"]), cell(a["total_tok_s"])]
                + [cell(a[key]) for key in ("ttft_p50_ms", "ttft_p99_ms")]
                + [
                    cell(a[key], 2)
                    for key in (
                        "tpot_p50_ms",
                        "tpot_p99_ms",
                        "itl_p50_ms",
                        "itl_p99_ms",
                    )
                ]
            )
    header = ["System", "c", "valid", "output tok/s", "total tok/s"]
    header += ["TTFT p50 ms", "TTFT p99 ms", "TPOT p50 ms", "TPOT p99 ms"]
    header += ["ITL p50 ms", "ITL p99 ms"]
    lines += ["", "## Throughput and latency", ""] + table(header, rows)

    rows = []
    for system, record in results["slices"].items():
        m = record.get("metrics") or {}
        costs = record.get("costs") or {}
        share = costs.get("checks_share_of_step")
        rows.append(
            [system, "valid" if record["valid"] else record.get("why", "")]
            + [f"{m[key]:.1f}" if m.get(key) else "—" for key in SLICE_KEYS]
            + [f"{share * 100:.2f} %" if share is not None else "—"]
        )
    header = ["System", "validity", "output tok/s", "TTFT p50 ms"]
    header += ["TPOT p50 ms", "checks share"]
    lines += ["", "## Slices (64 requests at c = 64; setup probes)", ""]
    lines += [SLICE_NOTE, ""] + table(header, rows)

    evo = results["systems"].get("evoserve", {})
    rows = []
    for name, data in evo.items():
        a = data["aggregate"]
        rows.append(
            [
                name[1:],
                cell(a.get("step_ms"), 2),
                cell(a.get("ledger.operations_per_step")),
                cell(a.get("ledger.inputs_per_step")),
                cell(a.get("ledger.us_per_step")),
                cell(a.get("boundary.us_per_step.answers")),
                cell(a.get("checks_us_per_step")),
                cell(a.get("batch_ms"), 2),
                cell(a.get("checks_us_per_batch")),
                cell(a.get("checks_share_of_step"), 2, 100.0) + " %",
                cell(a.get("clock_bias_us_per_step")),
                cell(a.get("device.busy_share"), 1, 100.0) + " %",
                cell(a.get("device.formation_ms_per_batch"), 2),
                cell(a.get("device.worker_wait_ms_per_batch"), 2),
                cell(a.get("device.device_ms_per_batch"), 2),
            ]
        )
    header = ["c", "step ms", "ledger ops/step", "inputs/step"]
    header += ["ledger µs/step", "answers µs/step", "checks µs/step"]
    header += ["batch ms", "checks µs/batch"]
    header += ["checks share", "bias µs/step", "device busy"]
    header += ["formation ms/batch", "worker wait ms/batch"]
    header += ["device ms/batch"]
    lines += ["", "## EvoServe: the checks per step", "", COST_NOTE, ""]
    lines += table(header, rows)

    rows = []
    for name, data in evo.items():
        a = data["aggregate"]
        cells = [name[1:]]
        for call in ("next", "reject", "pick", "route"):
            cells.append(cell(a.get(f"boundary.us_per_call.{call}"), 2))
            cells.append(cell(a.get(f"boundary.fuel_per_call.{call}"), 0))
        cells.append(cell(a.get("boundary.us_per_step.views")))
        cells.append(cell(a.get("buffer_pool.us_per_step")))
        cells.append(cell(a.get("buffer_pool.inputs_per_step")))
        rows.append(cells)
    header = ["c", "next µs", "next fuel", "reject µs", "reject fuel"]
    header += ["pick µs", "pick fuel", "route µs", "route fuel"]
    header += ["views µs/step"]
    header += ["pool µs/step", "pool inputs/step"]
    lines += ["", "## EvoServe: the WebAssembly boundary", "", BOUNDARY_NOTE]
    lines += [""] + table(header, rows)

    rows = []
    for name, data in evo.items():
        a = data["aggregate"]
        rows.append(
            [
                name[1:],
                cell(a.get("step_ms"), 3),
                cell(a.get("derived_unchecked.step_ms"), 3),
                cell(a.get("output_tok_s")),
                cell(a.get("derived_unchecked.output_tok_s_upper")),
            ]
        )
    header = ["c", "measured step ms", "derived step ms"]
    header += ["measured output tok/s", "derived output tok/s (bound)"]
    lines += ["", "## EvoServe with checks disabled", "", DERIVED_NOTE, ""]
    lines += table(header, rows)

    excluded = [
        f"- {system} {name} {run}: {record.get('why')}"
        for system, points in results["systems"].items()
        for name, data in points.items()
        for run, record in data["runs"].items()
        if not record["valid"]
    ]
    lines += ["", "## Runs excluded", ""] + (excluded or ["None."])
    lines += ["", "## Comparability", ""] + [f"- {note}" for note in PARITY]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()
