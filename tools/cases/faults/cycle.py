"""Mounts one faulting plugin through the operator path and holds it to fault.

`evoserve-eval` runs this script as a `command` change of a timeline load, in
the deployment's working directory and environment (protocol.md section 4):
`evoserve serve PACKAGE` applies a package whose plugin faults `SERVES` after
its first call (packages.py); the change must converge with effect
`program`, which mounts the plugin at the engines' next step. The script then
holds for `--hold-s` seconds, during which the plugin faults and the base
falls back to the implementation it covered, and ends.

It records when the command was spawned and each line it printed, stamped as it
arrived (the host's `CLOCK_REALTIME`, nanoseconds), and the revision the command
printed; the fault's instant and the fallback are read from the deployment's log
afterwards (report.py). It prints one line, `FAULT-CYCLE <json>`, which the
harness keeps in `timeline.json` with the change, and exits 0 when the change
converged as a program, 1 otherwise (the harness then stops issuing the cycles
that follow).
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import threading
import time

#: The line the command prints once a change converged, rolled back or was
#: abandoned (cli/src/serve.rs).
REVISION = re.compile(r"^evoserve: revision (\d+) (.+?) \(effect (\w+)")


def apply(evoserve: str, package: str) -> dict:
    """Runs `evoserve serve PACKAGE` to its end, its lines stamped."""
    spawned = time.time_ns()
    process = subprocess.Popen(
        [evoserve, "serve", package],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    lines: list[list] = []

    def read() -> None:
        assert process.stdout is not None
        for line in process.stdout:
            lines.append([time.time_ns(), line.rstrip("\n")])

    reader = threading.Thread(target=read, daemon=True)
    reader.start()
    code = process.wait()
    ended = time.time_ns()
    reader.join()
    revision = None
    for _, line in lines:
        match = REVISION.match(line)
        if match:
            revision = {
                "revision": int(match.group(1)),
                "result": match.group(2),
                "effect": match.group(3),
            }
    return {
        "package": package,
        "spawned": spawned,
        "ended": ended,
        "code": code,
        "lines": lines,
        "revision": revision,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--evoserve", required=True)
    parser.add_argument("--package", required=True)
    parser.add_argument("--hold-s", type=float, required=True)
    args = parser.parse_args()

    applied = apply(args.evoserve, args.package)
    revision = applied["revision"] or {}
    converged = (
        applied["code"] == 0
        and revision.get("result") == "converged"
        and revision.get("effect") == "program"
    )
    if converged:
        time.sleep(args.hold_s)
    result = {**applied, "held_until": time.time_ns(), "converged": converged}
    print("FAULT-CYCLE " + json.dumps(result), flush=True)
    sys.exit(0 if converged else 1)


if __name__ == "__main__":
    main()
