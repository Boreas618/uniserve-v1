"""Runs one update cycle of the hot-update experiment through the operator path.

`evoserve-eval` runs this script as a `command` change of a timeline load, in
the deployment's working directory and environment (protocol.md section 3):

- `--kind scheduler`: `evoserve serve TO` (the switch), `--hold-s` seconds of
  serving, `evoserve serve BACK` (the rollback); each must converge with effect
  `program`.
- `--kind kernel`: `evoserve serve TO`; once the command prints `trial`, after
  `--hold-s` seconds, SIGINT to it, which rolls the trial back; the update must
  reach `trial` with effect `generation` and end `rolled_back`.

Times are the host's `CLOCK_REALTIME` in nanoseconds. The script stamps every
line the command prints as it arrives (the update's phases as the daemon reports
them), and reads each change's revision record from the deployment's state
directory (`$XDG_STATE_HOME/evoserve/deployments/<name>/revisions/`), which
states when the change began, how long it took and how it ended (protocol.md
sections 4 and 12). It prints one line, `UPDATE-CYCLE <json>`, which the harness
keeps in `timeline.json` with the change, and exits 0 when the cycle went as the
protocol states, 1 otherwise (the harness then stops issuing the cycles that
follow).
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
import tomllib
from pathlib import Path
from typing import Any

#: The deployment's name, which every package of the experiment states.
DEPLOYMENT = "hot-updates"

#: The line the command prints once a change converged, rolled back or was
#: abandoned (cli/src/serve.rs).
REVISION = re.compile(r"^evoserve: revision (\d+) (.+?) \(effect (\w+)")

#: How long an update may take to report a phase before the cycle fails, in
#: seconds: a first preparation compiles the kernel package's module.
PHASE_TIMEOUT_S = 1800.0

#: How long a rolled-back update may take to record how it ended, in seconds.
RECORD_TIMEOUT_S = 300.0


def revisions_directory() -> Path:
    """The deployment's revisions in its persistent state directory."""
    state = Path(os.environ["XDG_STATE_HOME"])
    return state / "evoserve" / "deployments" / DEPLOYMENT / "revisions"


def nanoseconds(stamp: str) -> int:
    """A record's UTC time (RFC 3339, milliseconds) in nanoseconds."""
    moment = datetime.datetime.fromisoformat(stamp.replace("Z", "+00:00"))
    whole = int(moment.timestamp())
    return whole * 1_000_000_000 + moment.microsecond * 1_000


def record_of(number: int) -> dict[str, Any] | None:
    """Revision `number`'s record: when it began (`began`, nanoseconds), its
    effect, result, reason and duration (`seconds`), and its package's
    directory; `None` while it has none.
    """  # noqa: D205
    path = revisions_directory() / str(number) / "revision.toml"
    try:
        record = tomllib.loads(path.read_text())
    except (OSError, tomllib.TOMLDecodeError):
        return None
    return {
        "revision": record.get("revision"),
        "began": nanoseconds(record["time"]),
        "effect": record.get("effect"),
        "result": record.get("result"),
        "reason": record.get("reason"),
        "seconds": record.get("seconds"),
        "directory": record.get("source", {}).get("directory"),
    }


def ended_record_since(since: int, timeout_s: float) -> dict[str, Any] | None:
    """The record of the newest revision begun at or after `since`, once it
    states how it ended, waiting for it up to `timeout_s`.
    """  # noqa: D205
    deadline = time.monotonic() + timeout_s
    while True:
        numbers = sorted(
            (
                int(entry.name)
                for entry in revisions_directory().iterdir()
                if entry.name.isdigit()
            ),
            reverse=True,
        )
        for number in numbers:
            record = record_of(number)
            if record is None or record["began"] < since:
                break
            if record["result"] not in (None, "converging"):
                return record
        if time.monotonic() >= deadline:
            return None
        time.sleep(0.5)


class Command:
    """`evoserve serve <package>` running, its output lines stamped as they
    arrive, read on a thread of its own.
    """  # noqa: D205

    def __init__(self, evoserve: str, package: str) -> None:
        self.spawned = time.time_ns()
        self.process = subprocess.Popen(
            [evoserve, "serve", package],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        self.lines: list[tuple[int, str]] = []
        self.changed = threading.Condition()
        self.reader = threading.Thread(target=self._read, daemon=True)
        self.reader.start()

    def _read(self) -> None:
        assert self.process.stdout is not None
        for line in self.process.stdout:
            with self.changed:
                self.lines.append((time.time_ns(), line.rstrip("\n")))
                self.changed.notify_all()
        with self.changed:
            self.changed.notify_all()

    def stamp(self, text: str) -> int | None:
        """The time the line `text` arrived, if it did."""
        with self.changed:
            return next(
                (stamp for stamp, line in self.lines if line == text), None
            )

    def wait_for_line(self, text: str, timeout_s: float) -> int | None:
        """The time the line `text` arrived, waiting for it up to `timeout_s`;
        `None` when the command ended or the time ran out without it.
        """  # noqa: D205
        deadline = time.monotonic() + timeout_s
        with self.changed:
            while True:
                for stamp, line in self.lines:
                    if line == text:
                        return stamp
                remaining = deadline - time.monotonic()
                if remaining <= 0 or not self.reader.is_alive():
                    return None
                self.changed.wait(min(remaining, 1.0))

    def wait(self) -> tuple[int, int]:
        """Waits for the command's end: its exit status and when it ended."""
        code = self.process.wait()
        ended = time.time_ns()
        self.reader.join()
        return code, ended

    def interrupt(self) -> int:
        """Sends SIGINT to the running command and returns the timestamp in
        nanoseconds.
        """  # noqa: D205
        interrupted = time.time_ns()
        self.process.send_signal(signal.SIGINT)
        return interrupted

    def revision(self) -> dict[str, Any] | None:
        """The revision line's number, result and effect."""
        for _, line in self.lines:
            match = REVISION.match(line)
            if match:
                return {
                    "revision": int(match.group(1)),
                    "result": match.group(2),
                    "effect": match.group(3),
                }
        return None

    def record(self) -> dict[str, Any]:
        return {
            "spawned": self.spawned,
            "lines": [[stamp, line] for stamp, line in self.lines],
            "revision": self.revision(),
        }


def converge(evoserve: str, package: str) -> dict[str, Any]:
    """Applies `package` and waits for its command's end; the change's window
    is its revision's, from when the daemon began it to its convergence.
    """  # noqa: D205
    command = Command(evoserve, package)
    code, ended = command.wait()
    result = {**command.record(), "code": code, "ended": ended}
    printed = result["revision"] or {}
    record = record_of(printed["revision"]) if printed else None
    result["revision_record"] = record
    if record is not None and record["seconds"] is not None:
        began = record["began"]
        result["window"] = [began, began + int(record["seconds"] * 1e9)]
    result["as_stated"] = (
        code == 0
        and record is not None
        and record["result"] == "converged"
        and record["effect"] == "program"
        and "window" in result
    )
    return result


def unchanged_cycle(evoserve: str, package: str) -> dict[str, Any]:
    """The unchanged cycle: `evoserve serve` of the package the deployment
    serves, byte for byte; the command ends with the current revision's
    record and no change, so its whole life is the daemon reading and
    comparing the package.
    """  # noqa: D205
    command = Command(evoserve, package)
    code, ended = command.wait()
    result: dict[str, Any] = {
        "switch": {**command.record(), "code": code, "ended": ended}
    }
    result["switch"]["window"] = [command.spawned, ended]
    result["as_stated"] = code == 0
    return result


def place(path: Path, text: str) -> None:
    """Writes `text` at `path` through a rename, as an editor saves a file."""
    staged = path.with_name(f".{path.name}.staged")
    staged.write_text(text)
    staged.replace(path)


def edit_cycle(evoserve: str, package: str, hold_s: float) -> dict[str, Any]:
    """The edit cycle: one file of the serving package edited in place (its
    `main` registers `priority` instead of `arrival`, with a comment that
    makes the source new to every cache) and applied, `hold_s` seconds of
    serving, then the file restored and applied again (the rollback, whose
    source the deployment served before).
    """  # noqa: D205
    main = Path(package) / "src" / "main.rs"
    original = main.read_text()
    edited = (
        original.replace("arrival::register()", "priority::register()")
        + f"// edit {time.time_ns()}\n"
    )
    place(main, edited)
    try:
        switch = converge(evoserve, package)
        if switch["as_stated"]:
            time.sleep(hold_s)
    finally:
        # The package's directory holds its original source whatever happens.
        place(main, original)
    result: dict[str, Any] = {"switch": switch}
    if not switch["as_stated"]:
        result["as_stated"] = False
        return result
    result["rollback"] = converge(evoserve, package)
    result["as_stated"] = result["rollback"]["as_stated"]
    return result


def kernel_cycle(evoserve: str, to: str, hold_s: float) -> dict[str, Any]:
    """The kernel cycle: switch to `to`, hold on trial, roll back by SIGINT."""
    command = Command(evoserve, to)
    result: dict[str, Any] = {}

    trial = command.wait_for_line("evoserve: trial", PHASE_TIMEOUT_S)
    switching = command.stamp("evoserve: switching")
    if trial is None or switching is None:
        code, ended = command.wait()
        result["command"] = {**command.record(), "code": code, "ended": ended}
        result["failure"] = "the update did not reach its trial"
        result["as_stated"] = False
        return result
    result["switch"] = {"window": [switching, trial]}

    # The hold counts from the trial line; the interrupt is the operator's
    # rollback, which the daemon carries out once the command has ended.
    time.sleep(max(0.0, trial / 1e9 + hold_s - time.time_ns() / 1e9))
    interrupted = command.interrupt()
    code, ended = command.wait()
    result["command"] = {
        **command.record(),
        "code": code,
        "ended": ended,
        "interrupted": interrupted,
    }

    record = ended_record_since(command.spawned, RECORD_TIMEOUT_S)
    result["revision_record"] = record
    if record is not None and record["seconds"] is not None:
        finished = record["began"] + int(record["seconds"] * 1e9)
        result["rollback"] = {"window": [interrupted, finished]}
    result["as_stated"] = (
        code != 0
        and record is not None
        and record["effect"] == "generation"
        and record["result"] == "rolled_back"
        and "rollback" in result
    )
    return result


def scheduler_cycle(
    evoserve: str, to: str, back: str, hold_s: float
) -> dict[str, Any]:
    """The scheduler cycle: switch to `to`, hold, apply `back` again."""
    result: dict[str, Any] = {"switch": converge(evoserve, to)}
    if not result["switch"]["as_stated"]:
        result["as_stated"] = False
        return result
    time.sleep(hold_s)
    result["rollback"] = converge(evoserve, back)
    result["as_stated"] = result["rollback"]["as_stated"]
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--kind",
        choices=("scheduler", "kernel", "unchanged", "edit"),
        required=True,
    )
    parser.add_argument("--evoserve", required=True)
    parser.add_argument("--to", required=True)
    parser.add_argument("--back")
    parser.add_argument("--hold-s", type=float, default=10.0)
    args = parser.parse_args()
    if args.kind == "scheduler" and not args.back:
        parser.error("--kind scheduler needs --back")
    evoserve = str(Path(args.evoserve).resolve())

    issued = time.time_ns()
    if args.kind == "scheduler":
        result = scheduler_cycle(evoserve, args.to, args.back, args.hold_s)
    elif args.kind == "unchanged":
        result = unchanged_cycle(evoserve, args.to)
    elif args.kind == "edit":
        result = edit_cycle(evoserve, args.to, args.hold_s)
    else:
        result = kernel_cycle(evoserve, args.to, args.hold_s)
    result.update({"kind": args.kind, "issued": issued})
    print(
        "UPDATE-CYCLE " + json.dumps(result, separators=(",", ":")), flush=True
    )
    return 0 if result.get("as_stated") else 1


if __name__ == "__main__":
    sys.exit(main())
