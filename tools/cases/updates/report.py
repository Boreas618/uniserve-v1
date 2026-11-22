"""Measures one point of the hot-update experiment from its bundle.

`python3 report.py BUNDLE --control-base DIR [--control-kernel DIR]
--json OUT.json --markdown OUT.md` reads the harness bundle `BUNDLE` of a
scheduler or kernel point (`requests.jsonl`, `timeline.json`, `summary.json`,
and each cycle's `E3-CYCLE` line, which the harness keeps as the change's
output) and the control bundles, and writes the point's metrics and loss
checks (protocol.md sections 4, 5 and 7) as JSON and Markdown:

- per cycle and side (switch, rollback): the window, the client gap, the
  engine gap and their reference values, and whether the window's spans cover
  it;
- per side: median, p90 and max of each metric over the cycles, and the
  steady-state gap distributions;
- the loss checks: every request complete, 256 tokens streamed and counted,
  agreement with the controls (exact and by vLLM's near-tie rule), and every
  update ended as the protocol states.

Times are nanoseconds of the host's `CLOCK_REALTIME`: the harness's run clock
plus the timeline's `clock_offset` for client times, the store's own times for
events and spans.
"""

from __future__ import annotations

import argparse
import bisect
import json
import math
from pathlib import Path
from typing import Any

#: The cycle line `cycle.py` prints.
CYCLE = "E3-CYCLE "

#: The reference window's longest length and its distance before the cycle's
#: first command, in nanoseconds (protocol.md section 4).
REFERENCE_NS = 10_000_000_000
REFERENCE_GAP_NS = 1_000_000_000

#: The margin around a cycle that steady-state gaps leave out, in nanoseconds.
STEADY_MARGIN_NS = 1_000_000_000

#: Every request's output, in tokens.
OUTPUT_TOKENS = 256

SIDES = ("switch", "rollback")


def percentile(values: list[float], fraction: float) -> float | None:
    """The `fraction` quantile by linear interpolation between order
    statistics (numpy's default).
    """  # noqa: D205
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    low = math.floor(position)
    high = math.ceil(position)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def summary(values: list[float]) -> dict[str, Any]:
    present = [value for value in values if value is not None]
    return {
        "n": len(present),
        "median": percentile(present, 0.5),
        "p90": percentile(present, 0.9),
        "max": max(present) if present else None,
    }


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text().splitlines()
        if line.strip()
    ]


def token_id(value: Any) -> Any:
    """A token's id as an integer when the server named it (`token_id:<id>`)."""
    if isinstance(value, str) and value.startswith("token_id:"):
        return int(value.removeprefix("token_id:"))
    return value


def row_of(record: dict[str, Any]) -> str:
    example = record.get("example") or {}
    return str(example.get("id"))


def ids(record: dict[str, Any]) -> list[Any]:
    return [token_id(value) for value in record.get("token_ids") or []]


def candidates(record: dict[str, Any], position: int) -> set[Any]:
    tops = record.get("top_logprobs") or []
    if position >= len(tops):
        return set()
    return {token_id(pair[0]) for pair in tops[position]}


def near_tie_mismatch(
    first: dict[str, Any], second: dict[str, Any]
) -> int | None:
    """The near-tie rule of vLLM's `check_logprobs_close` (`near_tie_tol = 0`):
    the first position where the ids differ and either side's token is not
    among the other's top candidates there, or `None` when they agree.
    """  # noqa: D205
    one, other = ids(first), ids(second)
    for position, (a, b) in enumerate(zip(one, other, strict=False)):
        if a == b:
            continue
        near = a in candidates(second, position) and b in candidates(
            first, position
        )
        return None if near else position
    return None


def first_outputs(records: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Each row's first successful output with tokens, in send order."""
    outputs: dict[str, dict[str, Any]] = {}
    for record in sorted(
        records, key=lambda item: item.get("client_send_time") or 0
    ):
        if record.get("success") and record.get("token_ids"):
            outputs.setdefault(row_of(record), record)
    return outputs


def longest_gap(
    starts_ends: list[tuple[int, int]], low: int, high: int
) -> int | None:
    """The longest gap between consecutive intervals of a sorted, merged list
    (`(start, end)` pairs) that intersects `[low, high]`; `None` when the
    intervals do not reach past both edges (the window is not covered).
    """  # noqa: D205
    if not starts_ends or starts_ends[0][0] > low or starts_ends[-1][1] < high:
        return None
    longest = 0
    for (_, end), (start, _) in zip(starts_ends, starts_ends[1:], strict=False):
        # The idle interval (end, start) meets the window.
        if end <= high and start >= low:
            longest = max(longest, start - end)
    return longest


def merged(intervals: list[list[int]]) -> list[tuple[int, int]]:
    """Overlapping or touching intervals joined, in start order."""
    out: list[list[int]] = []
    for start, end in sorted(intervals):
        if out and start <= out[-1][1]:
            out[-1][1] = max(out[-1][1], end)
        else:
            out.append([start, end])
    return [(start, end) for start, end in out]


def launches(spans: dict[str, list[list[int]]]) -> list[tuple[int, int]]:
    """The union of every worker's launch spans: the times the GPU replayed a
    batch.
    """  # noqa: D205
    union: list[list[int]] = []
    for track, intervals in spans.items():
        if track.startswith("launch@"):
            union.extend(intervals)
    return merged(union)


def client_gap(arrivals: list[int], low: int, high: int) -> int | None:
    """The longest interval between consecutive token arrivals that
    intersects `[low, high]`; `None` when no arrival lies on each side.
    """  # noqa: D205
    first = bisect.bisect_right(arrivals, low) - 1
    last = bisect.bisect_left(arrivals, high)
    if first < 0 or last >= len(arrivals):
        return None
    return max(
        arrivals[index + 1] - arrivals[index] for index in range(first, last)
    )


def ms(value: int | None) -> float | None:
    return None if value is None else value / 1e6


def cycles_of(timeline: dict[str, Any]) -> list[dict[str, Any]]:
    """Each change's cycle line, with the change's name and harness times."""
    cycles = []
    for change in timeline.get("changes", []):
        output = change.get("output") or ""
        line = next(
            (text for text in output.splitlines() if text.startswith(CYCLE)),
            None,
        )
        cycle = json.loads(line[len(CYCLE) :]) if line else {}
        cycle["name"] = change.get("name")
        cycle["harness_error"] = change.get("error")
        cycles.append(cycle)
    return cycles


def window_of(cycle: dict[str, Any], side: str) -> tuple[int, int] | None:
    part = cycle.get(side) or {}
    window = part.get("window")
    return (int(window[0]), int(window[1])) if window else None


def cycle_span(cycle: dict[str, Any]) -> tuple[int, int]:
    """From the cycle's first command to the last time it recorded."""
    ends = [int(cycle["issued"])]
    for side in SIDES:
        window = window_of(cycle, side)
        if window:
            ends.append(window[1])
    command = cycle.get("command") or {}
    if command.get("ended"):
        ends.append(int(command["ended"]))
    for side in SIDES:
        ended = (cycle.get(side) or {}).get("window")
        if ended:
            ends.append(int(ended[1]))
    return int(cycle["issued"]), max(ends)


def reference_spans(cycle: dict[str, Any]) -> dict[str, list[list[int]]]:
    """The spans of the cycle's reference window: `cycle.py` reads them with
    the switch's, from before the first command to the switch's end.
    """  # noqa: D205
    switch = cycle.get("switch") or {}
    return switch.get("spans") or {}


def measure_cycles(
    cycles: list[dict[str, Any]], arrivals: list[int]
) -> list[dict[str, Any]]:
    rows = []
    for cycle in cycles:
        row: dict[str, Any] = {
            "name": cycle.get("name"),
            "as_stated": bool(cycle.get("as_stated")),
            "harness_error": cycle.get("harness_error"),
        }
        issued = int(cycle["issued"]) if cycle.get("issued") else None
        reference_launches = launches(reference_spans(cycle))
        for side in SIDES:
            window = window_of(cycle, side)
            if window is None or issued is None:
                row[side] = None
                continue
            low, high = window
            length = high - low
            reference_high = issued - REFERENCE_GAP_NS
            reference_low = reference_high - min(length, REFERENCE_NS)
            side_launches = launches(cycle[side].get("spans") or {})
            engine = longest_gap(side_launches, low, high)
            reference_engine = longest_gap(
                reference_launches, reference_low, reference_high
            )
            row[side] = {
                "window": [low, high],
                "window_ms": ms(length),
                "client_gap_ms": ms(client_gap(arrivals, low, high)),
                "engine_gap_ms": ms(engine),
                "reference_client_gap_ms": ms(
                    client_gap(arrivals, reference_low, reference_high)
                ),
                "reference_engine_gap_ms": ms(reference_engine),
                "covered": engine is not None and reference_engine is not None,
                "switch_ms": cycle[side].get("switch_ms"),
            }
        rows.append(row)
    return rows


def steady_gaps(
    arrivals: list[int], cycles: list[dict[str, Any]]
) -> dict[str, dict[str, Any]]:
    """The distributions of the gaps outside every cycle: client arrival gaps
    over the whole run, engine launch gaps over the reference windows' spans.
    """  # noqa: D205
    spans = [cycle_span(cycle) for cycle in cycles if cycle.get("issued")]
    excluded = [
        (low - STEADY_MARGIN_NS, high + STEADY_MARGIN_NS) for low, high in spans
    ]

    def outside(low: int, high: int) -> bool:
        return all(high < start or low > end for start, end in excluded)

    client = [
        (second - first) / 1e6
        for first, second in zip(arrivals, arrivals[1:], strict=False)
        if outside(first, second)
    ]
    engine: list[float] = []
    for cycle in cycles:
        merged_launches = launches(reference_spans(cycle))
        engine += [
            (start - end) / 1e6
            for (_, end), (start, _) in zip(
                merged_launches, merged_launches[1:], strict=False
            )
            if outside(end, start)
        ]

    def described(values: list[float]) -> dict[str, Any]:
        return {
            "n": len(values),
            "p50": percentile(values, 0.5),
            "p99": percentile(values, 0.99),
            "max": max(values) if values else None,
        }

    return {
        "client_gap_ms": described(client),
        "engine_gap_ms": described(engine),
    }


def loss_checks(
    records: list[dict[str, Any]],
    offset: float,
    cycles: list[dict[str, Any]],
    kind: str,
    controls: dict[str, list[dict[str, Any]]],
) -> dict[str, Any]:
    """The loss criteria of protocol.md section 7."""
    incomplete, miscounted = [], []
    for record in records:
        if not record.get("success") or record.get("finish_reason") != "length":
            incomplete.append(
                {
                    "request": record.get("request_id"),
                    "classifier": record.get("classifier"),
                    "finish_reason": record.get("finish_reason"),
                    "error": record.get("error"),
                }
            )
            continue
        streamed = len(record.get("token_ids") or [])
        counted = record.get("output_len")
        source = record.get("output_len_source")
        if (
            streamed != OUTPUT_TOKENS
            or source != "server_usage"
            or counted != OUTPUT_TOKENS
        ):
            miscounted.append(
                {
                    "request": record.get("request_id"),
                    "streamed": streamed,
                    "usage": counted,
                    "usage_source": source,
                }
            )

    # The configurations a request may have run on: the kernel package while
    # its life meets a kernel cycle from its switch's start to its rollback's
    # end.
    trials = []
    if kind == "kernel":
        for cycle in cycles:
            switch, rollback = (
                window_of(cycle, "switch"),
                window_of(cycle, "rollback"),
            )
            if switch:
                trials.append(
                    (switch[0], rollback[1] if rollback else switch[1])
                )
    references = {name: first_outputs(rows) for name, rows in controls.items()}

    exact = near = 0
    disagreements = []
    for record in records:
        if not record.get("success"):
            continue
        sent = (record["client_send_time"] + offset) * 1e9
        ended = (record["final_event_time"] + offset) * 1e9
        names = ["base"]
        if any(sent <= high and ended >= low for low, high in trials):
            names.append("kernel")
        row = row_of(record)
        matched_exactly = matched = False
        faults = []
        for name in names:
            reference = references.get(name, {}).get(row)
            if reference is None:
                faults.append(f"{name} has no output of row {row}")
                continue
            if ids(record) == ids(reference):
                matched_exactly = True
            position = near_tie_mismatch(record, reference)
            if position is None:
                matched = True
            else:
                faults.append(f"disagrees with {name} at token {position}")
        exact += matched_exactly
        near += matched
        if not matched:
            disagreements.append(
                {
                    "request": record.get("request_id"),
                    "row": row,
                    "faults": faults,
                }
            )

    successful = sum(1 for record in records if record.get("success"))
    stated = [
        cycle.get("name") for cycle in cycles if not cycle.get("as_stated")
    ]
    return {
        "requests": len(records),
        "complete": len(records) - len(incomplete),
        "incomplete": incomplete,
        "token_count_faults": miscounted,
        "exactly_equal_to_control": exact,
        "agree_by_near_tie_rule": near,
        "compared": successful,
        "disagreements": disagreements,
        "updates_not_as_stated": stated,
        "pass": {
            "every_request_completes": not incomplete,
            "no_token_lost_or_duplicated": not miscounted,
            "outputs_agree_with_no_update_run": near == successful
            and successful > 0,
            "every_update_as_stated": not stated and bool(cycles),
        },
    }


def control_consistency(records: list[dict[str, Any]]) -> dict[str, Any]:
    """In a control run, each later serving of a row against its first: how
    often batching alone changes a greedy output.
    """  # noqa: D205
    first = first_outputs(records)
    repeated = exact = near = 0
    for record in records:
        if not record.get("success") or not record.get("token_ids"):
            continue
        reference = first[row_of(record)]
        if reference is record:
            continue
        repeated += 1
        exact += ids(record) == ids(reference)
        near += near_tie_mismatch(record, reference) is None
    return {
        "repeated_servings": repeated,
        "exactly_equal": exact,
        "agree_by_near_tie_rule": near,
    }


def cell(value: Any) -> str:
    """A table cell of milliseconds, a dash for none."""
    return "—" if value is None else f"{value:.2f}"


#: The metrics of the per-side table, in its order.
METRICS = (
    "client_gap_ms",
    "engine_gap_ms",
    "window_ms",
    "reference_client_gap_ms",
    "reference_engine_gap_ms",
)

#: The per-cycle table's columns.
CYCLE_HEADER = (
    "| Cycle | Side | Window ms | Client gap ms | Engine gap ms "
    "| Ref client ms | Ref engine ms | Covered |"
)


def markdown(result: dict[str, Any]) -> str:
    """The point's report: per-side statistics, steady state, loss, cycles."""
    validation = "passed" if result["harness_valid"] else "FAILED"
    lines = [
        f"# E3 hot updates: {result['kind']} ({result['point']})",
        "",
        f"Bundle `{result['bundle']}`; protocol "
        f"`tools/cases/updates/protocol.md`. {result['cycles_measured']} "
        f"cycles; harness validation {validation}.",
        "",
        "| Side | Metric | n | Median | p90 | Max |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for side in SIDES:
        for metric in METRICS:
            stats = result["summary"][side][metric]
            lines.append(
                f"| {side} | {metric} | {stats['n']} | "
                f"{cell(stats['median'])} | {cell(stats['p90'])} | "
                f"{cell(stats['max'])} |"
            )

    client = result["steady_state"]["client_gap_ms"]
    engine = result["steady_state"]["engine_gap_ms"]
    lines += [
        "",
        "Steady state outside every cycle (ms): client arrival gaps "
        f"p50 {cell(client['p50'])}, p99 {cell(client['p99'])}, "
        f"max {cell(client['max'])} (n {client['n']}); engine launch gaps "
        f"p50 {cell(engine['p50'])}, p99 {cell(engine['p99'])}, "
        f"max {cell(engine['max'])} (n {engine['n']}).",
        "",
        "## Loss",
        "",
    ]

    loss = result["loss"]
    faults = len(loss["token_count_faults"])
    lines += [
        f"- Requests: {loss['requests']}, complete {loss['complete']}.",
        f"- Token count faults (streamed or usage not 256): {faults}.",
        "- Agreement with the no-update controls: "
        f"{loss['exactly_equal_to_control']} of {loss['compared']} exactly "
        f"equal, {loss['agree_by_near_tie_rule']} by the near-tie rule.",
        f"- Updates not as stated: {loss['updates_not_as_stated'] or 'none'}.",
        f"- Pass: {json.dumps(loss['pass'])}.",
    ]
    consistency = result.get("control_consistency")
    if consistency:
        lines.append(
            "- Control-base self-consistency: "
            f"{consistency['exactly_equal']} of "
            f"{consistency['repeated_servings']} repeated servings of a row "
            "exactly equal its first, "
            f"{consistency['agree_by_near_tie_rule']} by the near-tie rule."
        )

    lines += ["", "## Cycles", "", CYCLE_HEADER, "| --- " * 8 + "|"]
    for row in result["cycles"]:
        for side in SIDES:
            part = row.get(side)
            if not part:
                lines.append(
                    f"| {row['name']} | {side} |" + " — |" * 5 + " no |"
                )
                continue
            values = [part[metric] for metric in METRICS]
            ordered = [values[2], values[0], values[1], values[3], values[4]]
            covered = "yes" if part["covered"] else "no"
            lines.append(
                f"| {row['name']} | {side} | "
                + " | ".join(cell(value) for value in ordered)
                + f" | {covered} |"
            )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("--control-base", type=Path, required=True)
    parser.add_argument("--control-kernel", type=Path)
    parser.add_argument("--json", type=Path, required=True)
    parser.add_argument("--markdown", type=Path, required=True)
    args = parser.parse_args()

    bundle = args.bundle.resolve()
    timeline = json.loads((bundle / "timeline.json").read_text())
    harness = json.loads((bundle / "summary.json").read_text())
    records = read_jsonl(bundle / "requests.jsonl")
    offset = float(timeline["clock_offset"])
    cycles = cycles_of(timeline)
    kind = next(
        (cycle.get("kind") for cycle in cycles if cycle.get("kind")), "unknown"
    )

    arrivals = sorted(
        int((time + offset) * 1e9)
        for record in records
        for time in record.get("token_times") or []
        if time is not None
    )
    rows = measure_cycles(cycles, arrivals)
    summaries = {
        side: {
            metric: summary(
                [row[side][metric] if row.get(side) else None for row in rows]
            )
            for metric in (
                "window_ms",
                "client_gap_ms",
                "engine_gap_ms",
                "reference_client_gap_ms",
                "reference_engine_gap_ms",
            )
        }
        for side in SIDES
    }
    controls = {
        "base": read_jsonl(args.control_base.resolve() / "requests.jsonl")
    }
    if args.control_kernel:
        controls["kernel"] = read_jsonl(
            args.control_kernel.resolve() / "requests.jsonl"
        )

    result = {
        "point": bundle.name,
        "bundle": str(bundle),
        "kind": kind,
        "harness_valid": bool(harness.get("validation", {}).get("valid")),
        "cycles_measured": len(rows),
        "every_window_covered": all(
            row[side] and row[side]["covered"] for row in rows for side in SIDES
        ),
        "summary": summaries,
        "steady_state": steady_gaps(arrivals, cycles),
        "loss": loss_checks(records, offset, cycles, kind, controls),
        "control_consistency": control_consistency(controls["base"]),
        "cycles": rows,
    }
    args.json.write_text(json.dumps(result, indent=1) + "\n")
    args.markdown.write_text(markdown(result))
    print(markdown(result))


if __name__ == "__main__":
    main()
