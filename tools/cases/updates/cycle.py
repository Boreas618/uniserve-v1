"""Runs one update cycle of the hot-update experiment through the operator path.

`evoserve-eval` runs this script as a `command` change of a timeline load, in
the deployment's working directory and environment (protocol.md section 3):

- `--kind scheduler`: `evoserve serve TO` (the switch), `--hold-s` seconds of
  serving, `evoserve serve BACK` (the rollback); each must converge with effect
  `program`.
- `--kind kernel`: `evoserve serve TO`; once the command prints `trial`, after
  `--hold-s` seconds, SIGINT to it, which rolls the trial back; the update must
  reach `trial` with effect `generation` and end `rolled_back`.

Times are the host's `CLOCK_REALTIME` in nanoseconds, the clock the
observation store stamps its events and spans with. The script reads the
store only after a window ended, never before a switch: the spans from the
reference window to the switch's end once the switch ended, those of the
rollback once it ended, since the engine keeps them in per-thread rings of
bounded length. Every read is bounded and recorded (`queries`). It prints one
line, `E3-CYCLE <json>`, which the harness keeps in `timeline.json` with the
change, and exits 0 when the cycle went as the protocol states, 1 otherwise
(the harness then stops issuing the cycles that follow).
"""

from __future__ import annotations

import argparse
import glob
import http.client
import json
import os
import re
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.parse
from pathlib import Path
from typing import Any

#: The line the command prints once a change converged, rolled back or was
#: abandoned (cli/src/serve.rs).
REVISION = re.compile(r"^evoserve: revision (\d+) (.+?) \(effect (\w+)")

#: The longest reference window, and how far before the first command it ends,
#: in nanoseconds (protocol.md section 4).
REFERENCE_NS = 10_000_000_000
REFERENCE_GAP_NS = 1_000_000_000

#: The margin around a window whose spans are read, in nanoseconds: a gap that
#: crosses the window's edge needs the span on the other side.
MARGIN_NS = 1_000_000_000

#: How long an update may take to report a phase before the cycle fails, in
#: seconds: a first preparation compiles the kernel package's module.
PHASE_TIMEOUT_S = 1800.0

#: How long one store query may take, in seconds. A query that takes longer
#: is recorded as failed and the cycle goes on without its rows.
QUERY_TIMEOUT_S = 20.0


class UnixConnection(http.client.HTTPConnection):
    """An HTTP/1.1 connection over the admin API's Unix socket."""

    def __init__(self, path: str) -> None:
        super().__init__("admin", timeout=QUERY_TIMEOUT_S)
        self.path = path

    def connect(self) -> None:
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.sock.settimeout(self.timeout)
        self.sock.connect(self.path)


def admin_socket() -> str:
    """The admin socket of the one daemon under `$XDG_RUNTIME_DIR`."""
    runtime = os.environ["XDG_RUNTIME_DIR"]
    found = glob.glob(f"{runtime}/evoserve/daemon.*/admin.sock")
    if len(found) != 1:
        raise RuntimeError(
            f"expected one admin socket under {runtime}, found {found}"
        )
    return found[0]


def query(admin: str, statement: str) -> list[dict[str, Any]]:
    """The rows of one SQL statement over the observation store.

    The statement travels as the query parameter `q` of a `GET`, the form
    in which the daemon reads an `events` statement's `kind = '...'`
    condition and then gathers that kind's rows alone, without reading the
    engines' span rings (`admin_query_events_filter` of the daemon's node
    service); only the span statements here read the rings.
    """
    connection = UnixConnection(admin)
    target = "/admin/query?" + urllib.parse.urlencode(
        {"q": statement}, quote_via=urllib.parse.quote
    )
    connection.request("GET", target, headers={"Accept": "application/json"})
    response = connection.getresponse()
    text = response.read().decode()
    connection.close()
    if response.status != 200:
        raise RuntimeError(f"/admin/query responded {response.status}: {text}")
    return json.loads(text)


class Store:
    """The observation store, read through `/admin/query`: every query is
    bounded by `QUERY_TIMEOUT_S` and recorded in `log` with its duration and
    outcome, so a store that does not answer costs the cycle its rows, never
    its updates.
    """  # noqa: D205

    def __init__(self, admin: str) -> None:
        self.admin = admin
        self.log: list[dict[str, Any]] = []

    def rows(self, what: str, statement: str) -> list[dict[str, Any]] | None:
        """The statement's rows, or `None` when the store did not answer."""
        began = time.monotonic()
        entry: dict[str, Any] = {"what": what, "at": time.time_ns()}
        try:
            rows = query(self.admin, statement)
        except (OSError, RuntimeError, ValueError) as error:
            entry["error"] = f"{type(error).__name__}: {error}"
            rows = None
        else:
            entry["rows"] = len(rows)
        entry["seconds"] = time.monotonic() - began
        self.log.append(entry)
        return rows

    def spans(self, low: int, high: int) -> dict[str, list[list[int]]] | None:
        """The worker `launch` spans and the scheduler `batch` spans
        (formation of a batch, membership records left out) that intersect
        `[low, high]`, each as `[start, end]` in nanoseconds, by stage and
        place; `None` when the store did not answer.
        """  # noqa: D205
        rows = self.rows(
            "spans",
            "SELECT labels, fields FROM events WHERE kind = 'span' "
            "AND fields['stage'] IN ('launch', 'batch') "
            "AND fields['request'] IS NULL "
            f"AND CAST(fields['end'] AS BIGINT) >= {low} "
            f"AND CAST(fields['start'] AS BIGINT) <= {high}",
        )
        if rows is None:
            return None
        tracks: dict[str, list[list[int]]] = {}
        for row in rows:
            labels, fields = row["labels"], row["fields"]
            place = ".".join(
                str(labels.get(key))
                for key in ("process", "replica", "scheduler", "group", "rank")
                if labels.get(key) is not None
            )
            track = f"{fields['stage']}@{place}"
            interval = [int(fields["start"]), int(fields["end"])]
            tracks.setdefault(track, []).append(interval)
        for intervals in tracks.values():
            intervals.sort()
        return tracks

    def update_events(self, since: int) -> list[dict[str, Any]] | None:
        """The `update` log events from `since` on, in time order."""
        rows = self.rows(
            "update events",
            "SELECT CAST(time AS BIGINT) AS t, labels, fields FROM events "
            "WHERE kind = 'log' AND labels['source'] = 'update' "
            f"AND CAST(time AS BIGINT) >= {since} ORDER BY time",
        )
        if rows is None:
            return None
        return [
            {
                "t": int(row["t"]),
                "update": row["labels"].get("update"),
                **row["fields"],
            }
            for row in rows
        ]

    def revisions(self, since: int) -> list[dict[str, Any]] | None:
        """The `revision` events from `since` on, in time order."""
        rows = self.rows(
            "revisions",
            "SELECT CAST(time AS BIGINT) AS t, fields FROM events "
            f"WHERE kind = 'revision' AND CAST(time AS BIGINT) >= {since} "
            "ORDER BY time",
        )
        if rows is None:
            return None
        return [{"t": int(row["t"]), **row["fields"]} for row in rows]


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


def converge(
    store: Store, evoserve: str, package: str, since: int
) -> dict[str, Any]:
    """Applies `package` and waits for its command's end; the window is the
    command's life, and the spans from `since` to its end are read once it
    ended.
    """  # noqa: D205
    command = Command(evoserve, package)
    code, ended = command.wait()
    record = command.record()
    record.update(
        {
            "code": code,
            "window": [command.spawned, ended],
            "spans": store.spans(since, ended + MARGIN_NS),
        }
    )
    revision = record["revision"] or {}
    record["as_stated"] = (
        code == 0
        and revision.get("result") == "converged"
        and revision.get("effect") == "program"
    )
    return record


def phase(
    events: list[dict[str, Any]], name: str, rollback: bool | None
) -> dict | None:
    """The first event of the phase `name`: of the rollback, of the forward
    switch, or either (`rollback` `None`).
    """  # noqa: D205
    for event in events:
        if event.get("phase") != name:
            continue
        backward = str(event.get("rollback")).lower() == "true"
        if rollback is None or backward == rollback:
            return event
    return None


def wait_for_event(
    store: Store,
    since: int,
    name: str,
    rollback: bool | None,
    timeout_s: float,
) -> tuple[dict | None, list[dict[str, Any]]]:
    """Polls the store for the update event of the phase `name`; returns it
    and the events last read (none when the store never answered).
    """  # noqa: D205
    deadline = time.monotonic() + timeout_s
    events: list[dict[str, Any]] = []
    while True:
        read = store.update_events(since)
        if read is not None:
            events = read
            found = phase(events, name, rollback)
            if found is not None:
                return found, events
        if time.monotonic() >= deadline:
            return None, events
        time.sleep(0.5)


def kernel_cycle(
    store: Store, evoserve: str, to: str, hold_s: float, since: int
) -> dict:
    """The kernel cycle: switch to `to`, hold on trial, roll back by SIGINT."""
    command = Command(evoserve, to)
    result: dict[str, Any] = {}

    trial_line = command.wait_for_line("evoserve: trial", PHASE_TIMEOUT_S)
    if trial_line is None:
        code, ended = command.wait()
        result["command"] = {**command.record(), "code": code, "ended": ended}
        result["failure"] = "the update did not reach its trial"
        return result

    # The switch's window from the store's phase events, and the spans from
    # the reference window to the switch's end, read at once.
    trial, events = wait_for_event(store, since, "trial", False, 30.0)
    switching = phase(events, "switching", False)
    if trial is not None and switching is not None:
        result["switch"] = {
            "window": [switching["t"], trial["t"]],
            "switch_ms": trial.get("switch_ms"),
            "spans": store.spans(since, trial["t"] + MARGIN_NS),
        }

    # The hold counts from the trial line; the interrupt is the operator's
    # rollback.
    time.sleep(max(0.0, trial_line / 1e9 + hold_s - time.time_ns() / 1e9))
    interrupted = time.time_ns()
    command.process.send_signal(signal.SIGINT)
    code, ended = command.wait()

    rolled_back, later = wait_for_event(store, since, "rolled_back", None, 90.0)
    events = later or events
    if rolled_back is not None:
        result["rollback"] = {
            "window": [interrupted, rolled_back["t"]],
            "spans": store.spans(
                interrupted - MARGIN_NS, rolled_back["t"] + MARGIN_NS
            ),
        }
    result["command"] = {
        **command.record(),
        "code": code,
        "ended": ended,
        "interrupted": interrupted,
    }
    result["events"] = events

    # The command ends at the interrupt, before the rollback it causes: the
    # update's events state how it ended.
    reached = {event.get("phase") for event in events}
    result["as_stated"] = (
        "switch" in result
        and "rollback" in result
        and code != 0
        and "abandoned" not in reached
        and "committed" not in reached
    )
    return result


def scheduler_cycle(
    store: Store,
    evoserve: str,
    to: str,
    back: str,
    hold_s: float,
    since: int,
) -> dict:
    """The scheduler cycle: switch to `to`, hold, apply `back` again."""
    result: dict[str, Any] = {"switch": converge(store, evoserve, to, since)}
    if not result["switch"]["as_stated"]:
        result["as_stated"] = False
        return result
    time.sleep(hold_s)
    began = time.time_ns() - MARGIN_NS
    result["rollback"] = converge(store, evoserve, back, began)
    result["as_stated"] = result["rollback"]["as_stated"]
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--kind", choices=("scheduler", "kernel"), required=True
    )
    parser.add_argument("--evoserve", required=True)
    parser.add_argument("--to", required=True)
    parser.add_argument("--back")
    parser.add_argument("--hold-s", type=float, default=10.0)
    args = parser.parse_args()
    if args.kind == "scheduler" and not args.back:
        parser.error("--kind scheduler needs --back")
    evoserve = str(Path(args.evoserve).resolve())

    store = Store(admin_socket())
    issued = time.time_ns()
    # The reference window precedes the first command; its spans are read
    # with the switch's, after the switch.
    since = issued - REFERENCE_GAP_NS - REFERENCE_NS - MARGIN_NS
    if args.kind == "scheduler":
        result = scheduler_cycle(
            store, evoserve, args.to, args.back, args.hold_s, since
        )
    else:
        result = kernel_cycle(store, evoserve, args.to, args.hold_s, since)
    result.update(
        {
            "kind": args.kind,
            "issued": issued,
            "revisions": store.revisions(issued - MARGIN_NS),
            "queries": store.log,
        }
    )
    print("E3-CYCLE " + json.dumps(result, separators=(",", ":")), flush=True)
    return 0 if result.get("as_stated") else 1


if __name__ == "__main__":
    sys.exit(main())
