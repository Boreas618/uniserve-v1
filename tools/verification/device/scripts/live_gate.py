#!/usr/bin/env python3
"""Gate a serving deployment on the device-interface checkers it runs.

Every engine process asks the region permission map (the verified
`hlse_core::regions::PermissionMap`, checker `permission_map`) before each
map, unmap and remap of a directly addressed region, always. A deployment
whose package sets `worker_config.device_check = true` also runs the device
ledger (`platform::ledger::DeviceLedger` over the verified
`hlse_core::device::DeviceModel`, checker `device_model`) in every engine
process from its first device operation on. Each engine reports, per
checker and once a `report_period`, the operations it checked and refused
since the process started; the leader records that record as the gauges
`hlse_conformance_inputs` and `hlse_conformance_refusals` (labels
`replica`, `epoch`, `checker`), written in every report, and each kept
refusal as a `log` event of source `conformance`.

The command reads those rows through `/admin/query` on the admin socket
and judges the epoch every replica serves now by the newest reading of its
record, which stands at the epoch's totals however long ago the epoch
started and across the daemon's exec into another image. Exit status: 0 when
every required checker reported operations for every serving replica and
refused none; 1 when a checker refused an operation (the first refusals
are printed); 2 when no verdict could be reached: a required checker
reported nothing for a serving replica (the option is off, or the engine
has not reported yet), a replica serves a revision before `--revision`,
or the store could not be read.

`docs/admin.md` (Checking the device interface) describes the workflow
and how to read a refusal.
"""

from __future__ import annotations

import argparse
import http.client
import json
import socket
import sys
import time
import urllib.parse

# The rules of the device interface (`tools/verification/device/README.md`)
# with the refusal rules of the device model (`hlse_core::device::Rule`)
# that enforce each.
RULES = {
    "completion": (
        "a rank reports batches ended only once every use of them was observed",
        ("Completion",),
    ),
    "order": (
        "a use that conflicts with another stream's use is issued only "
        "once that use ended or a wait covers it",
        ("Order", "Wait"),
    ),
    "lease": (
        "a direct range is used under a live lease of its mapping, a lease "
        "returns once its uses ended, a range is unmapped once given up "
        "with no live lease",
        ("Lease", "Return", "Owner", "Leased"),
    ),
    "truth": (
        "only an observed point ends a use, and a point is observed only "
        "once the device passed it",
        ("Passed", "Lost"),
    ),
    "address": (
        "a range is mapped again only once it was unmapped",
        ("Address",),
    ),
    "contents": (
        "a use reads a range only after a write that fills it since it "
        "was mapped or placed",
        ("Unwritten", "Access", "Page"),
    ),
    "tables": (
        "a table entry names only a held unit; a unit is given back or "
        "grown once no entry names it and every step that read one ended",
        ("Unit", "Table", "Stamp"),
    ),
    "region": (
        "a region is mapped only over addresses no held region covers, "
        "unmapped only once retired with no lease held, and its backing "
        "replaced or given back only while its device is quiet",
        ("Empty", "Overlap", "State", "Device"),
    ),
}

# Refusal rules of an operation that names something the ledger does not
# hold, or a count past what it counts.
WELL_FORMED = ("Unknown", "Batch", "Capacity")

# How many kept refusals the command prints.
SHOWN = 16


class AdminConnection(http.client.HTTPConnection):
    """An HTTP connection over the daemon's admin socket (Unix stream)."""

    def __init__(self, path: str, timeout: float):
        super().__init__("admin", timeout=timeout)
        self.socket_path = path

    def connect(self) -> None:
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.sock.settimeout(self.timeout)
        self.sock.connect(self.socket_path)


class StoreError(Exception):
    """The observation store could not be read."""


def query(admin: str, statement: str, wait: float) -> list[dict]:
    """Runs one read-only SQL statement on `/admin/query`; returns its rows.

    While no engine serves (between two epochs) the daemon answers `503`
    with `Retry-After`; the statement is asked again after that delay
    until `wait` seconds passed.
    """
    deadline = time.monotonic() + wait
    target = "/admin/query?" + urllib.parse.urlencode({"q": statement})

    while True:
        connection = AdminConnection(admin, timeout=30.0)
        try:
            connection.request("GET", target)
            response = connection.getresponse()
            body = response.read()
            retry = response.getheader("Retry-After")
        except OSError as error:
            raise StoreError(f"{admin}: {error}") from error
        finally:
            connection.close()

        if response.status == 200:
            return json.loads(body)

        if response.status == 503 and time.monotonic() < deadline:
            time.sleep(float(retry or 1))
            continue

        text = body.decode(errors="replace")
        raise StoreError(f"/admin/query answered {response.status}: {text}")


def latest(admin: str, gauge: str, wait: float) -> dict[str, int]:
    """Each replica's value of a per-second gauge in its latest bucket."""
    rows = query(
        admin,
        "SELECT labels['replica'] AS replica, value FROM stats "
        f"WHERE name = '{gauge}' "
        f"AND time = (SELECT max(time) FROM stats WHERE name = '{gauge}')",
        wait,
    )
    return {row["replica"]: int(float(row["value"])) for row in rows}


def records(admin: str, gauge: str, wait: float) -> dict[tuple, int]:
    """A conformance gauge's newest reading per series.

    Keyed by (replica, epoch, checker), the gauge's labels. A series is
    one engine process's record since it started, which only grows, so its
    largest reading is its newest.
    """
    rows = query(
        admin,
        "SELECT labels['replica'] AS replica, labels['epoch'] AS epoch, "
        "labels['checker'] AS checker, max(value) AS total FROM stats "
        f"WHERE name = '{gauge}' GROUP BY 1, 2, 3",
        wait,
    )
    return {
        (row["replica"], row["epoch"], row["checker"]): int(float(row["total"]))
        for row in rows
    }


def explain(rule: str) -> str:
    """The rule of the device interface a model refusal rule enforces."""
    for name, (statement, members) in RULES.items():
        if rule in members:
            return f"{name}: {statement}"

    if rule in WELL_FORMED:
        return "well-formedness: it names what the ledger does not hold"

    return "a rule this command does not know"


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--admin", required=True, help="the leader daemon's admin.sock"
    )
    parser.add_argument(
        "--revision",
        type=int,
        help="require every replica to serve this revision or a later one",
    )
    parser.add_argument(
        "--checker",
        action="append",
        help="a checker every serving replica must report, repeatable "
        "(default: device_model and permission_map)",
    )
    parser.add_argument(
        "--wait",
        type=float,
        default=60.0,
        help="seconds to ask again while the daemon answers 503 (60)",
    )
    return parser.parse_args()


def main() -> int:
    args = arguments()
    required = args.checker or ["device_model", "permission_map"]

    try:
        epochs = latest(args.admin, "hlse_replica_epoch", args.wait)
        revisions = latest(args.admin, "hlse_replica_revision", args.wait)
        inputs = records(args.admin, "hlse_conformance_inputs", args.wait)
        refusals = records(args.admin, "hlse_conformance_refusals", args.wait)
        events = query(
            args.admin,
            "SELECT time, labels['replica'] AS replica, "
            "labels['epoch'] AS epoch, labels['checker'] AS checker, "
            "fields['operation'] AS operation, fields['rule'] AS rule, "
            "fields['input'] AS input FROM events WHERE kind = 'log' "
            "AND labels['source'] = 'conformance' ORDER BY time",
            args.wait,
        )
    except StoreError as error:
        print(
            f"live_gate: the store could not be read: {error}", file=sys.stderr
        )
        return 2

    if not epochs:
        print("live_gate: no replica serves", file=sys.stderr)
        return 2

    print("Checked: every device operation of the serving engine processes,")
    print("from each process's first one on, against the rules:")
    for name, (statement, _) in RULES.items():
        print(f"  {name:<10} {statement}")
    print()

    inconclusive = []
    if args.revision is not None:
        behind = {
            replica: revision
            for replica, revision in revisions.items()
            if revision < args.revision
        }
        if behind or not revisions:
            inconclusive.append(
                f"replicas before revision {args.revision}: {behind or 'all'}"
            )

    # A serving replica is judged by the epoch it serves now: an update's
    # target reports under the replaced engines' replica, its own epoch.
    serving = {(replica, str(epoch)) for replica, epoch in epochs.items()}
    reported = sorted(
        {
            checker
            for replica, epoch, checker in inputs
            if (replica, epoch) in serving
        }
    )
    checkers = required + [name for name in reported if name not in required]

    refused = 0
    for replica, epoch in sorted(serving, key=lambda key: int(key[0])):
        for checker in checkers:
            key = (replica, epoch, checker)
            if key not in inputs:
                if checker in required:
                    inconclusive.append(
                        f"replica {replica} epoch {epoch}: "
                        f"{checker} reported nothing"
                    )
                continue

            count = refusals.get(key, 0)
            refused += count
            print(
                f"replica {replica} epoch {epoch} {checker}: "
                f"{inputs[key]} operations checked, {count} refused"
            )

    kept = [e for e in events if (e["replica"], e["epoch"]) in serving]
    if refused or kept:
        print()
        shown = min(len(kept), SHOWN)
        print(f"FAIL: {refused} operations refused; the first {shown}:")
        for event in kept[:SHOWN]:
            rule = event["rule"]
            print(
                f"  replica {event['replica']} epoch {event['epoch']} "
                f"{event['checker']}: {event['operation']} refused by "
                f"{rule} ({explain(rule)})"
            )
            print(f"    {event['input']}")
        if refused and not kept:
            print(
                "  (refusal events are kept for an hour, the epoch's record "
                "while it serves)"
            )
        return 1

    if inconclusive:
        print()
        print("INCONCLUSIVE: the checkers did not cover the deployment:")
        for reason in inconclusive:
            print(f"  {reason}")
        return 2

    print()
    print("ok: no device operation was refused")
    return 0


if __name__ == "__main__":
    sys.exit(main())
