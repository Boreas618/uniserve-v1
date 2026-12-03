"""Lines up the update phases of a point's processes with its token arrivals.

`python3 phases.py BUNDLE SERVER_LOG [--gap-ms MS]` reads the harness bundle
`BUNDLE` (its requests' token arrivals and each cycle's `UPDATE-CYCLE` line) and
the point's server log, whose daemon and engines log every phase of an update
with its wall time and its end on `CLOCK_REALTIME`
(`service::logging::phase`), and prints, cycle by cycle, each phase with its
start relative to the cycle's command and its length, then every interval of
the run longer than `--gap-ms` with no token arrival and the phases it
overlaps: what an update's preparation and switch cost the streams, phase by
phase.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

#: A phase's log line: the process, the phase, its length and its end.
PHASE = re.compile(
    r"\((Daemon|Engine) pid=\d+\).*phase=\"(\w+)\" ms=([0-9.e+-]+) "
    r"ended_ms=([0-9.e+-]+)"
)

#: Terminal colour sequences the log carries.
ANSI = re.compile(r"\x1b\[[0-9;]*m")

CYCLE = "UPDATE-CYCLE "


def phases_of(log: Path) -> list[tuple[str, str, int, int]]:
    """Every phase the log holds: process, phase, start and end in ns."""
    found = []
    with log.open(errors="replace") as lines:
        for line in lines:
            match = PHASE.search(ANSI.sub("", line))
            if not match:
                continue
            process, phase, ms, ended = match.groups()
            end = int(float(ended) * 1e6)
            found.append((process, phase, end - int(float(ms) * 1e6), end))
    return found


def arrivals_of(bundle: Path) -> list[int]:
    """Every token arrival of the run on `CLOCK_REALTIME`, in ns, sorted."""
    timeline = json.loads((bundle / "timeline.json").read_text())
    offset = float(timeline["clock_offset"])
    arrivals = []
    with (bundle / "requests.jsonl").open() as lines:
        for line in lines:
            record = json.loads(line)
            arrivals.extend(
                int((time + offset) * 1e9)
                for time in record.get("token_times") or []
                if time is not None
            )
    return sorted(arrivals)


def cycles_of(bundle: Path) -> list[dict]:
    timeline = json.loads((bundle / "timeline.json").read_text())
    cycles = []
    for change in timeline.get("changes", []):
        output = change.get("output") or ""
        line = next(
            (text for text in output.splitlines() if text.startswith(CYCLE)),
            None,
        )
        if line:
            cycle = json.loads(line[len(CYCLE) :])
            cycle["name"] = change.get("name")
            cycles.append(cycle)
    return cycles


def commands_of(cycle: dict) -> list[tuple[str, int, int]]:
    """Each command of the cycle: its side, start and end in ns."""
    commands = []
    for side in ("switch", "rollback"):
        part = cycle.get(side) or {}
        if "spawned" in part and "ended" in part:
            commands.append((side, int(part["spawned"]), int(part["ended"])))
    command = cycle.get("command") or {}
    if "spawned" in command and "ended" in command:
        commands.append(
            ("command", int(command["spawned"]), int(command["ended"]))
        )
    return commands


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("log", type=Path)
    parser.add_argument("--gap-ms", type=float, default=50.0)
    args = parser.parse_args()

    phases = phases_of(args.log)
    arrivals = arrivals_of(args.bundle)
    for cycle in cycles_of(args.bundle):
        for side, start, end in commands_of(cycle):
            print(f"## {cycle['name']} {side}: {(end - start) / 1e6:.1f} ms")
            for process, phase, began, ended in phases:
                if began >= start - 1e9 and ended <= end + 1e9:
                    print(
                        f"  {process:6} {phase:9}"
                        f" at {(began - start) / 1e6:9.1f} ms"
                        f"  for {(ended - began) / 1e6:9.1f} ms"
                    )

    print(f"## intervals longer than {args.gap_ms} ms without a token")
    threshold = int(args.gap_ms * 1e6)
    for low, high in zip(arrivals, arrivals[1:]):
        if high - low < threshold:
            continue
        overlapping = sorted(
            {
                f"{process}:{phase}"
                for process, phase, began, ended in phases
                if began < high and ended > low
            }
        )
        print(
            f"  {(high - low) / 1e6:8.1f} ms ending {high / 1e9:.3f}: "
            + (", ".join(overlapping) or "no phase")
        )


if __name__ == "__main__":
    main()
