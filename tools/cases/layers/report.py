"""Tabulates case 3's run: per change, what the protocol's pass item 2 reports.

The protocol is artifacts/cases/layers/protocol.md. Usage:

    python3 report.py <bundle> > changes.md

The bundle is the run's, after `evoserve-eval check-case` wrote its
`case.json`. Per change of the run (its rollback and its commit each a row):
how it ended (the command's output), the time preparing (from the update's
first `preparing` event to its `switching` event), the pause (the largest
`switch_ms` or `pause_ms` its events state), and from check-case's window of
the change: the requests submitted in it and those failed, closed or
truncated, the time to first token of those requests (p50, p99, longest), the
longest gap between two tokens of a stream meeting the window, and the
requests in flight at its start with how many of them it cut.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path


def number(value, digits=0) -> str:
    return "-" if value is None else f"{value:,.{digits}f}"


def update_phases(events: list[dict], start: float, end: float) -> dict:
    """The update events of source `update` in [start, end] of the load.

    Each phase's first time on the load's clock, and the largest pause any of
    them states.
    """
    phases: dict[str, float] = {}
    pause = None
    for event in events:
        at = event.get("at_s")
        labels = event.get("labels") or {}
        if at is None or not (start <= at <= end + 1.0):
            continue
        if event.get("kind") != "log" or labels.get("source") != "update":
            continue
        fields = event.get("fields") or {}
        phase = fields.get("phase")
        if phase and phase not in phases:
            phases[phase] = at
        for key in ("pause_ms", "switch_ms"):
            value = fields.get(key)
            try:
                value = float(value)
            except (TypeError, ValueError):
                continue
            pause = value if pause is None else max(pause, value)
    return {"phases": phases, "pause_ms": pause}


def ending(change: dict) -> str:
    """How the change's command ended, from its output's last update line."""
    if change.get("error") and "returncode" not in change:
        return f"error: {change['error']}"
    lines = [
        line
        for line in str(change.get("output", "")).splitlines()
        if line.startswith("evoserve: ") or line.startswith("killed ")
    ]
    for line in reversed(lines):
        if "revision" in line or line.startswith("killed "):
            return line.removeprefix("evoserve: ")
    return lines[-1].removeprefix("evoserve: ") if lines else "-"


def main() -> None:
    bundle = Path(sys.argv[1])
    case = json.loads((bundle / "case.json").read_text())
    timeline = json.loads((bundle / "timeline.json").read_text())
    events = timeline.get("events", [])
    windows = {window["name"]: window for window in case["windows"]}
    print(
        "| Change | Ended | Preparing (s) | Pause (ms) | Submitted | "
        "Failed, closed or truncated | TTFT p50 / p99 / max (ms) | "
        "Longest gap (ms) | In flight at start | Of them cut |"
    )
    print("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for change in timeline.get("changes", []):
        name = change["name"]
        window = windows.get(name, {})
        start = change.get("issued_s", 0.0)
        end = change.get("ended_s", start)
        update = update_phases(events, start, end)
        phases = update["phases"]
        preparing = None
        if "preparing" in phases and "switching" in phases:
            preparing = phases["switching"] - phases["preparing"]
        ttft = " / ".join(
            number(window.get(key))
            for key in ("ttft_p50_ms", "ttft_p99_ms", "ttft_max_ms")
        )
        print(
            f"| {name} | {ending(change)} | {number(preparing, 1)} | "
            f"{number(update['pause_ms'])} | "
            f"{number(window.get('submitted'))} | "
            f"{number(window.get('failed_closed_or_truncated'))} | {ttft} | "
            f"{number(window.get('longest_gap_ms'))} | "
            f"{number(window.get('in_flight_at_start'))} | "
            f"{number(window.get('in_flight_cut'))} |"
        )
    items = case.get("items", {})
    print()
    for key, item in items.items():
        first = item.get("first") or "none"
        print(f"- `{key}`: {item.get('count')} of {item.get('of')} ({first})")


if __name__ == "__main__":
    main()
