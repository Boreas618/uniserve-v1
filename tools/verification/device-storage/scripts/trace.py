#!/usr/bin/env python3
"""Checks a run of the Storage Server as one behaviour of its model.

    trace.py RUN_DIR [--work DIR] [--tlc TLC_SH]

RUN_DIR holds the trace files the servers of one run wrote
(`storage_config.server_trace`): one per server process, an exec's successor's
after its predecessor's. Each input the server's ledger took becomes the
model's step of the same name (`spec_take`,
`core/src/device_storage/actions.rs`), checked against the ledger's image after
it; each other event becomes the model's Transfer Server, task and restart
steps, checked against the server's whole recorded state
(`model/StorageTrace.tla`). The script writes the run as the model's steps
(`TraceRun.tla`), runs TLC on it, and prints `accepted` when TLC reaches the
end of the run, else the first event the model does not take with the server's
state before and after it. It exits 0 when accepted, 1 when not, and 2 when the
run holds what the model leaves out (named).
"""

import argparse
import json
import math
import os
import re
import subprocess
import sys
from pathlib import Path

# The ledger numbers GPUs below this location number and host locations from it
# (`backends/storage-server/src/server/ledger.rs`, `GPUS`).
GPUS = 64
# The items of a reservation by the ledger's number (`ledger::item_id`): what a
# worker reserves (graph pool, process storage, staging, its sanitizer,
# private VMM storage) and what the Transfer Server reserves (staging, its
# context), as `Server::reserve` admits them. The sanitizer's item
# (`SANITIZER_ITEM`) lies outside its deployment's quota and counts on its GPU's
# room alone.
WORKER_ITEMS = {0, 1, 2, 4, 5}
TRANSFER_ITEMS = {2, 3}
OUTSIDE_ITEMS = {4}
# A refused submit whose reason is the byte bounds of its spans, which the model
# leaves out (README, `Not established`): the model has no bytes of a span.
SPAN_BOUNDS = (
    "a span copies at least one byte",
    "reaches past its region",
    "a span's rows overlap",
    "a span's rows overflow",
)


class Outside(Exception):  # noqa: N818 (a verdict, not an error)
    """The run holds what the model leaves out."""


# TLA+ values


class Fn:
    """A TLA+ function by its pairs."""

    def __init__(self, pairs):
        self.pairs = list(pairs)

    def tla(self):
        if not self.pairs:
            return "<<>>"
        return (
            "("
            + " @@ ".join(
                f"{tla(key)} :> {tla(value)}" for key, value in self.pairs
            )
            + ")"
        )

    def __eq__(self, other):
        return isinstance(other, Fn) and self.pairs == other.pairs


def tla(value):
    """A Python value as TLA+.

    Strings, integers, booleans, sets (frozenset or set), tuples (sequences),
    functions (`Fn`), and dicts with string keys (records).
    """
    if isinstance(value, bool):
        return "TRUE" if value else "FALSE"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, str):
        return json.dumps(value)
    if isinstance(value, (set, frozenset)):
        return "{" + ", ".join(sorted(tla(item) for item in value)) + "}"
    if isinstance(value, tuple):
        return "<<" + ", ".join(tla(item) for item in value) + ">>"
    if isinstance(value, Fn):
        return value.tla()
    if isinstance(value, dict):
        return (
            "["
            + ", ".join(
                f"{name} |-> {tla(item)}" for name, item in value.items()
            )
            + "]"
        )
    raise TypeError(f"no TLA+ form for {value!r}")


# The ledger's inputs, as the trace prints them (Rust's `Debug`)

TOKEN = re.compile(
    r"\s*(?:(?P<word>[A-Za-z0-9_]+)"
    r"|(?P<punct>[{}()\[\],:])"
    r'|(?P<string>"(?:\\.|[^"\\])*"))'
)


def parse_debug(text):
    """A value Rust's `Debug` printed.

    `Name { field: value }` as a dict (its name under `_`), `Name(value, ...)`
    as a dict with `_` and `args`, `[...]` and `(...)` as lists, `Some(x)` as
    x, `None` as None, integers, booleans, and `Key(hex)` as its hex.
    """
    tokens = []
    position = 0
    while position < len(text):
        match = TOKEN.match(text, position)
        if not match or match.end() == position:
            if text[position:].strip() == "":
                break
            rest = text[position : position + 40]
            raise ValueError(f"unparsed input at {position}: {rest!r}")
        position = match.end()
        tokens.append(
            match.group("word") or match.group("punct") or match.group("string")
        )
    tokens = [token for token in tokens if token is not None]
    index = 0

    def peek():
        return tokens[index] if index < len(tokens) else None

    def take(expected=None):
        nonlocal index
        token = tokens[index]
        if expected is not None and token != expected:
            raise ValueError(f"expected {expected!r}, found {token!r}")
        index += 1
        return token

    def items(close):
        values = []
        while peek() != close:
            values.append(value())
            if peek() == ",":
                take(",")
        take(close)
        return values

    def value():
        token = take()
        if token == "[":
            return items("]")
        if token == "(":
            return items(")")
        if token.startswith('"'):
            return json.loads(token)
        if re.fullmatch(r"[0-9]+", token):
            return int(token)
        if token in ("true", "false"):
            return token == "true"
        if token == "None":
            return None
        if token == "Key" and peek() == "(":
            take("(")
            hexkey = take()
            take(")")
            return hexkey.lower()
        if token == "Some" and peek() == "(":
            take("(")
            inner = value()
            take(")")
            return inner
        if peek() == "{":
            take("{")
            record = {"_": token}
            while peek() != "}":
                name = take()
                take(":")
                record[name] = value()
                if peek() == ",":
                    take(",")
            take("}")
            return record
        if peek() == "(":
            take("(")
            return {"_": token, "args": items(")")}
        return {"_": token}

    result = value()
    if index != len(tokens):
        raise ValueError(f"trailing input: {tokens[index:]}")
    return result


# The run's records


def records(run_dir):
    """The runs of RUN_DIR: a server's records, then its exec successors'."""
    files = {}
    for path in sorted(Path(run_dir).glob("server-*.jsonl")):
        lines = [
            json.loads(line)
            for line in path.read_text().splitlines()
            if line.strip()
        ]
        if lines:
            files[path] = lines
    if not files:
        raise SystemExit(f"no trace in {run_dir}")

    def pid(path):
        return int(path.name.split("-")[1])

    # A server that goes on after an exec keeps its process id: its file is the
    # next number of it.
    def number(path):
        return int(path.stem.split("-")[2])

    firsts = [
        path
        for path, lines in files.items()
        if lines[0]["event"]["kind"] == "start"
    ]
    runs = []
    for first in firsts:
        chain, path = [], first
        while path is not None:
            chain.append(path)
            handovers = [
                rec
                for rec in files[path]
                if rec["event"]["kind"] == "handed_over"
            ]
            current, path = path, None
            if handovers:
                successor = handovers[-1]["event"]["successor"]
                successors = [
                    p
                    for p in files
                    if pid(p) == successor
                    and files[p][0]["event"]["kind"] == "taken_over"
                    and p not in chain
                    and (pid(p) != pid(current) or number(p) > number(current))
                ]
                path = min(successors, key=number) if successors else None
                if path is None:
                    raise Outside("a handover whose successor recorded nothing")
        out = []
        for incarnation, path in enumerate(chain):
            for rec in files[path]:
                rec["incarnation"] = incarnation
                out.append(rec)
        runs.append((first.stem, out))
    return runs


# The owners of the Transfer Server tasks the server submits for itself rather
# than for a connection (`Server::trace_tasks`): a move of storage, a derivation
# of weights, a buffer pool's copy and the timing of a task's fixed cost. The
# model states only the tasks of its clients, so these are no model tasks and
# their owners no clients.
SERVER_OWNERS = ("move", "derive", "pool", "timing")


class Run:
    """A server's records and its successors', as the model's terms."""

    def __init__(self, recs):
        self.recs = recs
        for rec in recs:
            if rec["state"].get("ledger") is None:
                raise SystemExit(
                    f"record {rec['seq']} states no ledger image: "
                    "the trace cannot be checked"
                )
            ev = rec["event"]
            if ev["kind"] == "input":
                ev["parsed"] = parse_debug(ev["input"])
        self.deployments, self.scopes, self.epochs, self.claimants = (
            set(),
            set(),
            set(),
            set(),
        )
        self.heads, self.procs, self.roles = {}, {}, {}
        self.keys, self.access, self.locs, self.storages = {}, {}, set(), set()
        self.items, self.tasks, self.gens = set(), set(), set()
        self.claims = self.restarts = self.ts_starts = 0
        self.bytes = []
        self.collect()
        # Bytes in units of their greatest common divisor, so that TLC's
        # integers hold them; a quota compares sums, which the unit keeps.
        nonzero = [value for value in self.bytes if value]
        self.unit = math.gcd(*nonzero) if nonzero else 1
        if max(nonzero, default=0) // self.unit * max(1, len(nonzero)) >= 2**31:
            raise Outside("bytes past TLC's integers in any common unit")
        # A GPU's room is no multiple of the unit: what the server counts on a
        # GPU is, so the room's whole units compare with it as its bytes do.
        # No count exceeds every byte value of the run together, so a room
        # past that sum compares as the sum plus one unit does, which keeps
        # it within TLC's integers.
        self.room_cap = sum(nonzero) // self.unit + 1

    # Names
    def key(self, hexkey):
        if hexkey not in self.keys:
            self.keys[hexkey] = f"k{len(self.keys) + 1}"
        return self.keys[hexkey]

    @staticmethod
    def dep(number):
        return f"d{number}"

    @staticmethod
    def scope(number):
        return f"s{number}"

    @staticmethod
    def loc(number):
        return f"l{number}"

    @staticmethod
    def item(number):
        return f"i{number}"

    @staticmethod
    def sto(number):
        # The model's storage numbers are positive (0 is none); the ledger's
        # count from 0.
        return number + 1

    @staticmethod
    def proc(number):
        return f"p{number}"

    @staticmethod
    def head(number):
        return f"h{number}"

    def client(self, name):
        """The model's client of the server's connection `cN`.

        A worker's process the ledger knows, or a head of this host (one that
        connected to the ledger); any other connection (another host's head, a
        peer, an operator) is none, and so is a task owner that is the server
        itself ([`SERVER_OWNERS`]).
        """
        if not re.fullmatch(r"c\d+", name):
            return None
        role = self.roles.get(name)
        number = int(name[1:])
        if role == "worker" and number in self.procs:
            return self.proc(number)
        if role == "head" and number in self.heads:
            return self.head(number)
        return None

    def put_access(self, hexkey, access):
        # An image states the access as its name, an input as the value `Debug`
        # printed.
        access = access["_"] if isinstance(access, dict) else access
        acc = "ro" if access == "Shared" else "x"
        if self.access.setdefault(hexkey, acc) != acc:
            raise Outside(
                "a key put both read-only and exclusive, "
                "whose access the model fixes per key"
            )

    # Constants
    def collect(self):
        for rec in self.recs:
            self.collect_image(rec["state"]["ledger"])
            ev = rec["event"]
            kind = ev["kind"]
            if kind == "hello":
                self.roles[ev["client"]] = ev["role"]
                if ev["role"] == "transfer":
                    self.ts_starts += 1
            elif kind == "handed_over":
                self.restarts += 1
            elif kind == "input":
                self.collect_input(ev["parsed"])
            elif kind == "request" and ev["request"] == "submit":
                for span in ev.get("spans", []):
                    for region in span:
                        if "key" in region:
                            self.key(region["key"])
                            if isinstance(region["at"], int):
                                self.locs.add(self.loc(region["at"]))
                if ev["status"] == "ok":
                    self.tasks.add(f"{rec['incarnation']}:{ev['task']}")
            for tid, task in rec["state"]["tasks"].items():
                if task["owner"] not in SERVER_OWNERS:
                    self.tasks.add(f"{rec['incarnation']}:{tid}")

    def collect_image(self, image):
        for head, (deployment, _) in image["heads"]:
            self.heads.setdefault(head, deployment)
            self.deployments.add(deployment)
        for d, entry in image["deployments"]:
            self.deployments.add(d)
            self.epochs.update(entry["epochs"])
            for epoch, named in entry["named"]:
                self.epochs.add(epoch)
                for claimant, scopes in named:
                    self.claimants.add(claimant)
                    self.scopes.update(scopes)
        for p, state in image["procs"]:
            identity = state["identity"]
            self.procs.setdefault(p, identity)
            self.deployments.add(identity["deployment"])
            self.scopes.add(identity["scope"])
            self.epochs.add(state["epoch"])
            for (location, item), value in state["reservations"]:
                self.locs.add(self.loc(location))
                self.items.add(item)
                self.bytes.append(value)
        for (keybytes, location), tensor in image["tensors"]:
            hexkey = bytes(keybytes).hex()
            self.key(hexkey)
            self.put_access(hexkey, tensor["access"])
            self.locs.add(self.loc(location))
            self.storages.add(tensor["storage"])
            for d, scope, epoch in tensor["retainers"]:
                self.scopes.add(scope)
                self.epochs.add(epoch)
            self.epochs.add(tensor["publisher"][1])
            self.bytes += [tensor["offset"], tensor["len"]]
        for s, storage in image["storages"]:
            self.storages.add(s)
            self.locs.add(self.loc(storage["location"]))
            if storage["origin"] is not None:
                self.locs.add(self.loc(storage["origin"]))
            self.bytes.append(storage["size"])
        for (d, location, epoch), limit in image["limits"]:
            self.locs.add(self.loc(location))
            self.epochs.add(epoch)
            self.bytes.append(limit)
        for (d, location), cap in image.get("outside_limits", []):
            self.deployments.add(d)
            self.locs.add(self.loc(location))
            self.bytes.append(cap)
        for (d, scope, epoch), slots in image["lost"]:
            self.scopes.add(scope)
            self.epochs.add(epoch)
            for (location, item), value in slots:
                self.locs.add(self.loc(location))
                self.items.add(item)
                self.bytes.append(value)
        for d, epoch in image["weights_only"]:
            self.epochs.add(epoch)
        for (location, item), value in image["ts_reservations"]:
            self.locs.add(self.loc(location))
            self.items.add(item)
            self.bytes.append(value)
        for (d, epoch, generation), _ in image["sessions"]:
            self.epochs.add(epoch)
            self.gens.add(generation)

    def collect_input(self, m):
        name = m["_"]
        for field in ("keys", "keep_exclusive"):
            for hexkey in m.get(field, []):
                self.key(hexkey)
        for location in m.get("at", []):
            self.locs.add(self.loc(location))
        if name == "HeadConnect":
            self.heads.setdefault(m["head"], m["deployment"])
            self.deployments.add(m["deployment"])
        elif name == "Claim":
            self.claims += 1
            self.claimants.add(m["claimant"])
            self.scopes.update(m["scopes"])
            self.epochs.add(m["epoch"])
            self.epochs.update(m["retire"])
        elif name == "Unclaim":
            self.epochs.add(m["epoch"])
            self.scopes.update(m["scopes"])
        elif name in ("Publish", "KeepWeights"):
            self.epochs.update(m["epochs"])
        elif name == "LaunchProc":
            identity = m["identity"]
            self.procs.setdefault(
                m["proc_id"],
                {
                    "deployment": identity["deployment"],
                    "scope": identity["scope"],
                    "generation": identity["generation"],
                },
            )
            self.deployments.add(identity["deployment"])
            self.scopes.add(identity["scope"])
            self.epochs.add(m["epoch"])
        elif name == "Allocate":
            self.locs.add(self.loc(m["location"]))
            self.bytes.append(m["bytes"])
        elif name == "AllocateBatch":
            self.locs.add(self.loc(m["location"]))
            self.bytes.extend(m["sizes"])
        elif name in ("Allocated", "Moved"):
            inner = m["args"][0]
            if inner.get("bytes") is not None:
                self.bytes.append(inner["bytes"])
            for field in ("storage", "source", "target"):
                if field in inner:
                    self.storages.add(inner[field])
        elif name == "AllocatedBatch":
            inner = m["args"][0]
            if inner.get("bytes") is not None:
                self.bytes.extend(inner["bytes"])
            for s in inner.get("storages", []):
                self.storages.add(s)
        elif name == "Put":
            for put in m["tensors"]:
                self.key(put["key"])
                self.put_access(put["key"], put["access"])
                self.storages.add(put["storage"])
                self.bytes += [put["offset"], put["len"]]
            for storage in m["storages"]:
                self.storages.add(storage)
        elif name in ("Reserve", "TransferServerReserve"):
            self.locs.add(self.loc(m["gpu"]))
            if m.get("limit") is not None:
                self.bytes.append(m["limit"])
            for item, value in m["items"]:
                self.items.add(item)
                self.bytes.append(value)
        elif name in ("Offload",):
            self.locs.add(self.loc(m["host"]))
            self.epochs.add(m["epoch"])
        elif name in ("OpenSession", "CloseSession"):
            self.epochs.add(m["epoch"])
            self.gens.add(m["generation"])
        elif name == "Calibrate":
            # The room's bytes are scaled down to whole units (`room`), not
            # counted in the unit.
            self.locs.add(self.loc(m["gpu"]))
        elif name == "SetOutsideLimit":
            self.deployments.add(m["deployment"])
            self.locs.add(self.loc(m["gpu"]))
            self.bytes.append(m["bytes"])

    # Values
    def b(self, value):
        if value % self.unit:
            raise AssertionError(
                f"{value} is no multiple of the unit {self.unit}"
            )
        return value // self.unit

    @property
    def gpus(self):
        return {loc for loc in self.locs if int(loc[1:]) < GPUS}

    def slots(self):
        return [
            (g, self.item(i))
            for g in sorted(self.gpus)
            for i in sorted(self.items)
        ]

    def room(self, value):
        """A GPU's room in whole units, at most `room_cap`."""
        return min(value // self.unit, self.room_cap)

    def slotted(self, pairs):
        got = {
            (self.loc(location), self.item(item)): self.b(value)
            for (location, item), value in pairs
        }
        return Fn((slot, got.get(slot, 0)) for slot in self.slots())

    def ledger_view(self, image):
        """The ledger's image as `StorageTrace!LedgerView` states it."""
        deployments = dict(image["deployments"])
        deps = []
        for d in sorted(self.deployments):
            entry = deployments.get(d)
            named = {}
            for epoch, by in (entry or {}).get("named", []):
                named[epoch] = dict(by)
            byepoch = Fn(
                (
                    e,
                    Fn(
                        (
                            c,
                            frozenset(
                                self.scope(s)
                                for s in named.get(e, {}).get(c, [])
                            ),
                        )
                        for c in sorted(self.claimants)
                    ),
                )
                for e in sorted(self.epochs)
            )
            deps.append(
                (
                    self.dep(d),
                    {
                        "claim": entry["claim"] if entry else 0,
                        "head": self.head(entry["head"])
                        if entry and entry["head"] is not None
                        else "none",
                        "epochs": frozenset(entry["epochs"])
                        if entry
                        else frozenset(),
                        "pub": frozenset(entry["published"])
                        if entry
                        else frozenset(),
                        "disc": frozenset(entry["discarded"])
                        if entry
                        else frozenset(),
                        "named": byepoch,
                    },
                )
            )
        heads = {h: connected for h, (_, connected) in image["heads"]}
        procs = dict(image["procs"])
        proc = []
        for p in sorted(self.procs):
            state = procs.get(p)
            if state is None:
                proc.append(
                    (
                        self.proc(p),
                        {
                            "st": "absent",
                            "e": 0,
                            "c": 0,
                            "alive": False,
                            "shot": "none",
                        },
                    )
                )
            else:
                proc.append(
                    (
                        self.proc(p),
                        {
                            "st": state["lifecycle"].lower(),
                            "e": state["epoch"],
                            "c": state["claim"],
                            "alive": state["alive"],
                            "shot": state["shoot"].lower(),
                        },
                    )
                )
        tensors = {
            (bytes(k).hex(), self.loc(location)): t
            for (k, location), t in image["tensors"]
        }
        ten = []
        for hexkey in sorted(self.keys, key=lambda h: self.keys[h]):
            for loc in sorted(self.locs):
                t = tensors.get((hexkey, loc))
                if t is None:
                    value = {
                        "on": False,
                        "acc": "ro",
                        "ret": frozenset(),
                        "pub": ("none", 0),
                        "writer": "none",
                        "standby": frozenset(),
                        "sto": 0,
                        "wrote": frozenset(),
                        "off": 0,
                        "len": 0,
                    }
                else:
                    value = {
                        "on": True,
                        "acc": "ro" if t["access"] == "Shared" else "x",
                        "ret": frozenset(
                            (self.dep(d), self.scope(s), e)
                            for d, s, e in t["retainers"]
                        ),
                        "pub": (self.dep(t["publisher"][0]), t["publisher"][1]),
                        "writer": self.proc(t["writer"])
                        if t["writer"] is not None
                        else "none",
                        "standby": frozenset(
                            self.proc(q) for q in t["standby"]
                        ),
                        "sto": self.sto(t["storage"]),
                        "wrote": frozenset(self.proc(q) for q in t["wrote"]),
                        "off": self.b(t["offset"]),
                        "len": self.b(t["len"]),
                    }
                ten.append(((self.keys[hexkey], loc), value))
        storages = dict(image["storages"])
        sto = []
        for s in sorted(self.storages):
            entry = storages.get(s)
            if entry is None:
                sto.append(
                    (
                        self.sto(s),
                        {
                            "on": False,
                            "size": 0,
                            "loc": "none",
                            "dep": "none",
                            "st": "none",
                            "holder": "none",
                            "origin": "none",
                        },
                    )
                )
                continue
            state = entry["state"]
            if state == "Retained":
                st, holder = "retained", "none"
            else:
                ((phase, who),) = state.items()
                st = phase.lower()
                if who == "Move":
                    holder = "move"
                elif "Derive" in who:
                    holder = "derive"
                else:
                    holder = self.proc(who["Proc"])
            sto.append(
                (
                    self.sto(s),
                    {
                        "on": True,
                        "size": self.b(entry["size"]),
                        "loc": self.loc(entry["location"]),
                        "dep": self.dep(entry["owner"]),
                        "st": st,
                        "holder": holder,
                        "origin": self.loc(entry["origin"])
                        if entry["origin"] is not None
                        else "none",
                    },
                )
            )
        limits = {
            (self.dep(d), g, e): 0
            for d in sorted(self.deployments)
            for g in sorted(self.gpus)
            for e in sorted(self.epochs)
        }
        for (d, location, e), limit in image["limits"]:
            limits[(self.dep(d), self.loc(location), e)] = self.b(limit)
        outside_limits = {
            (self.dep(d), g): 0
            for d in sorted(self.deployments)
            for g in sorted(self.gpus)
        }
        for (d, location), cap in image.get("outside_limits", []):
            outside_limits[(self.dep(d), self.loc(location))] = self.b(cap)
        res = [
            (
                self.proc(p),
                self.slotted(procs[p]["reservations"] if p in procs else []),
            )
            for p in sorted(self.procs)
        ]
        lost = {
            (self.dep(d), self.scope(s), e): []
            for d in sorted(self.deployments)
            for s in sorted(self.scopes)
            for e in sorted(self.epochs)
        }
        for (d, s, e), slots in image["lost"]:
            lost[(self.dep(d), self.scope(s), e)] = slots
        sessions = {tuple(k): value for k, value in image["sessions"]}
        rooms = {
            self.loc(location): value
            for location, value in image["device_room"]
        }
        sess = []
        for d in sorted(self.deployments):
            for e in sorted(self.epochs):
                for g in sorted(self.gens):
                    value = sessions.get((d, e, g))
                    sess.append(
                        (
                            (self.dep(d), e, g),
                            {
                                "on": True,
                                "opener": self.head(value[0]),
                                "closing": value[1],
                            }
                            if value
                            else {
                                "on": False,
                                "opener": "none",
                                "closing": False,
                            },
                        )
                    )
        return {
            "dep": Fn(deps),
            "hconn": Fn(
                (self.head(h), heads.get(h, False)) for h in sorted(self.heads)
            ),
            "proc": Fn(proc),
            "ten": Fn(ten),
            "sto": Fn(sto),
            "limits": Fn(sorted(limits.items())),
            "outsideLimits": Fn(sorted(outside_limits.items())),
            "res": Fn(res),
            "lost": Fn(
                (key, self.slotted(slots))
                for key, slots in sorted(lost.items())
            ),
            "wonly": frozenset(
                (self.dep(d), e) for d, e in image["weights_only"]
            ),
            "sess": Fn(sess),
            "tsres": self.slotted(image["ts_reservations"]),
            "room": Fn(
                (
                    g,
                    {"on": True, "bytes": self.room(rooms[g])}
                    if g in rooms
                    else {"on": False, "bytes": 0},
                )
                for g in sorted(self.gpus)
            ),
        }

    def view(self, st, incarnation, ended):
        """The server's state `st` as `StorageTrace!View`.

        `ended` holds the tasks the server held before and holds no more.
        """
        held = {
            f"{incarnation}:{tid}": task
            for tid, task in st["tasks"].items()
            if task["owner"] not in SERVER_OWNERS
        }
        tasks = []
        for t in sorted(self.tasks):
            task = held.get(t)
            if task is not None:
                tasks.append(
                    (
                        t,
                        {
                            "st": "lost" if task["lost"] else "run",
                            "owner": self.client(task["owner"]),
                            "prio": task["priority"],
                            "cancel": task["cancelled"],
                        },
                    )
                )
            elif t in ended:
                tasks.append((t, ended[t]))
            else:
                tasks.append(
                    (
                        t,
                        {
                            "st": "free",
                            "owner": "none",
                            "prio": 0,
                            "cancel": False,
                        },
                    )
                )
        return {
            "ledger": self.ledger_view(st["ledger"]),
            "ts": {
                "st": "up" if st["transfer"]["up"] else "down",
                "conn": st["transfer"]["connected"],
            },
            "task": Fn(tasks),
        }

    # Steps
    def steps(self):
        """The run as the model's steps.

        Per record, its steps, the last checked against the state it states.
        """
        steps, ended = [], {}
        start = None
        for index, rec in enumerate(self.recs):
            ev, st = rec["event"], rec["state"]
            kind = ev["kind"]
            if index == 0:
                if kind != "start":
                    raise Outside(f"a run that begins with {kind}")
                start = self.view(st, rec["incarnation"], ended)
                continue
            if kind == "input":
                after = (
                    self.recs[index + 1]["state"]
                    if index + 1 < len(self.recs)
                    else None
                )
                if after is None:
                    raise Outside(
                        "a run whose last record is an input, "
                        "with no image after it"
                    )
                acts = self.input_steps(
                    ev["parsed"], st["ledger"], after["ledger"]
                )
                view = self.ledger_view(after["ledger"])
                for position, act in enumerate(acts):
                    last = position == len(acts) - 1
                    act = dict(act, event=index)
                    # A refusal changes nothing, which `Same` states.
                    act["check"] = (
                        "ledger" if last and act["act"] != "Refused" else "none"
                    )
                    act["view"] = view if act["check"] == "ledger" else "none"
                    steps.append(act)
                continue
            acts = self.event_steps(ev, rec, self.recs[index - 1]["state"])
            # A task the server held before and holds no more ended, with what
            # it was when last held.
            for tid, task in self.recs[index - 1]["state"]["tasks"].items():
                name = f"{self.recs[index - 1]['incarnation']}:{tid}"
                if name in self.tasks and (
                    tid not in st["tasks"]
                    or rec["incarnation"] != self.recs[index - 1]["incarnation"]
                ):
                    ended[name] = {
                        "st": "ended",
                        "owner": self.client(task["owner"]),
                        "prio": task["priority"],
                        "cancel": task["cancelled"],
                    }
            view = self.view(st, rec["incarnation"], ended)
            for position, act in enumerate(acts):
                last = position == len(acts) - 1
                act = dict(act, event=index)
                act["check"] = "all" if last else "none"
                act["view"] = view if last else "none"
                steps.append(act)
        return start, steps

    def ids(self, keys, at):
        """The model's ids of `keys` at `at` (every location when empty)."""
        locs = (
            [self.loc(location) for location in at] if at else sorted(self.locs)
        )
        return frozenset(
            (self.key(hexkey), loc) for hexkey in keys for loc in locs
        )

    def input_steps(self, m, before, after):
        """The model's step of ledger input `m`, from `before` to `after`."""
        name = m["_"]
        changed = self.ledger_view(before) != self.ledger_view(after)
        act = "Input" if changed else "Refused"
        {p for p, _ in before["procs"]} | {p for p, _ in after["procs"]}
        proc_id = m.get("proc_id")
        if (
            name == "Fenced"
            or name == "Allocated"
            or name == "AllocatedBatch"
            or name == "Moved"
            or name == "Session"
        ):
            inner = m["args"][0]
            proc_id = inner.get("proc_id")
        if proc_id is not None and proc_id not in self.procs:
            # A process the ledger never held: the model has none such, and the
            # ledger refuses it.
            if changed:
                raise AssertionError(
                    f"input {name} of a process the ledger never held "
                    "changed the ledger"
                )
            return [{"act": "Same"}]
        head = m.get("head")
        if head is not None and head not in self.heads:
            if changed:
                raise AssertionError(
                    f"input {name} of a head the ledger never held "
                    "changed the ledger"
                )
            return [{"act": "Same"}]
        h = self.head(head) if head is not None else None
        p = self.proc(proc_id) if proc_id is not None else None

        def step(model, **arguments):
            return [dict({"act": act, "in": model}, **arguments)]

        if name == "HeadConnect":
            return step("HeadConnect", h=h)
        if name == "HeadDisconnect":
            return step("HeadDisconnect", h=h)
        if name == "HeadMove":
            if m["from"] not in self.heads or m["to"] not in self.heads:
                if changed:
                    raise AssertionError(
                        "input HeadMove of a head the ledger never held changed the ledger"
                    )
                return [{"act": "Same"}]
            return step("HeadMove", f=self.head(m["from"]), t=self.head(m["to"]))
        if name == "Claim":
            return step(
                "Claim",
                h=h,
                cl=m["claimant"],
                scopes=frozenset(self.scope(s) for s in m["scopes"]),
                e=m["epoch"],
                retire=frozenset(m["retire"]),
            )
        if name == "Unclaim":
            return step(
                "Unclaim",
                h=h,
                e=m["epoch"],
                scopes=frozenset(self.scope(s) for s in m["scopes"]),
            )
        if name == "Publish":
            return step("Publish", h=h, epochs=frozenset(m["epochs"]))
        if name == "KeepWeights":
            return step(
                "KeepWeights",
                h=h,
                epochs=frozenset(m["epochs"]),
                keys=frozenset(self.key(k) for k in m["keep_exclusive"]),
            )
        if name == "LaunchProc":
            return step(
                "Launch",
                p=p,
                e=m["epoch"],
                c=self.claim_of(
                    before, m["identity"]["deployment"], m["token"]
                ),
            )
        if name == "ConnectProc":
            return step("Connect", p=p)
        if name == "DisconnectProc":
            return step("Disconnect", p=p)
        if name == "ProcDied":
            return step("Die", p=p)
        if name == "Fenced":
            return step("Fenced" if inner["exited"] else "ShootFail", p=p)
        if name == "Allocate":
            return step(
                "Allocate", p=p, l=self.loc(m["location"]), b=self.b(m["bytes"])
            )
        if name == "AllocateBatch":
            if not changed:
                if not m["sizes"]:
                    return step(
                        "AllocateBatch",
                        p=p,
                        l=self.loc(m["location"]),
                        B=Fn([]),
                    )
                total = sum(self.b(x) for x in m["sizes"])
                return step("Allocate", p=p, l=self.loc(m["location"]), b=total)
            before_stos = dict(before["storages"])
            created = [
                (s, entry)
                for s, entry in after["storages"]
                if s not in before_stos
            ]
            return step(
                "AllocateBatch",
                p=p,
                l=self.loc(m["location"]),
                B=Fn(
                    (self.sto(s), self.b(entry["size"])) for s, entry in created
                ),
            )
        if name == "Allocated":
            if inner["bytes"] is None:
                return step("Unallocate", s=self.sto(inner["storage"]))
            return step(
                "Allocated",
                s=self.sto(inner["storage"]),
                b=self.b(inner["bytes"]),
            )
        if name == "AllocatedBatch":
            stos = inner["storages"]
            obs = inner["bytes"]
            if obs is None or len(obs) != len(stos) or not stos:
                return step(
                    "UnallocateBatch",
                    S=frozenset(self.sto(s) for s in stos),
                )
            return step(
                "AllocatedBatch",
                B=Fn((self.sto(s), self.b(b)) for s, b in zip(stos, obs)),
            )
        if name == "Put":
            storages = dict(before["storages"])
            for put in m["tensors"]:
                if put["storage"] not in storages and changed:
                    raise AssertionError(
                        "a put into a storage the ledger does not hold "
                        "changed the ledger"
                    )
            puts = frozenset(
                (
                    self.key(put["key"]),
                    self.sto(put["storage"]),
                    self.b(put["offset"]),
                    self.b(put["len"]),
                )
                for put in m["tensors"]
            )
            # The storages the put names besides its tensors': one no tensor lies in is freed.
            named = frozenset(self.sto(storage) for storage in m["storages"])
            return step("Put", p=p, puts=puts, named=named)
        if name == "Get":
            return step(
                "Get",
                p=p,
                ids=self.ids(m["keys"], m["at"]),
                mode=m["mode"]["_"].lower(),
            )
        if name == "Retain":
            return step("Retain", p=p, ids=self.ids(m["keys"], m["at"]))
        if name == "Promote":
            return step(
                "Promote", p=p, keys=frozenset(self.key(k) for k in m["keys"])
            )
        if name == "ReleaseWrite":
            return step(
                "ReleaseWrite",
                p=p,
                keys=frozenset(self.key(k) for k in m["keys"]),
            )
        if name == "Reserve":
            limit = self.b(m["limit"]) if m["limit"] is not None else 0
            items = frozenset((self.item(i), self.b(v)) for i, v in m["items"])
            return step(
                "Reserve", p=p, g=self.loc(m["gpu"]), lim=limit, items=items
            )
        if name == "TransferServerReserve":
            items = frozenset((self.item(i), self.b(v)) for i, v in m["items"])
            return [
                {
                    "act": act,
                    "in": "TsReserve",
                    "g": self.loc(m["gpu"]),
                    "items": items,
                }
            ]
        if name == "Calibrate":
            return step(
                "Calibrate", g=self.loc(m["gpu"]), b=self.room(m["bytes"])
            )
        if name == "SetOutsideLimit":
            return step(
                "SetOutsideLimit",
                d=self.dep(m["deployment"]),
                g=self.loc(m["gpu"]),
                b=self.b(m["bytes"]),
            )
        if name == "TransferServerReset":
            # Outside an exec, the Transfer Server's connection closed
            # (`transfer_server_gone`): the model's `TsClose`, which ends its
            # reservations and loses its tasks.
            return [{"act": "Input", "in": "TsClose"}]
        if name in ("Offload", "Restore"):
            if not changed:
                # The model chooses which storages a move copies, which a
                # refusal does not name: a refused move is checked as no change
                # alone.
                return [{"act": "Same"}]
            created = [
                (s, entry)
                for s, entry in after["storages"]
                if s not in dict(before["storages"])
                and entry["state"] == {"Allocating": "Move"}
            ]
            targets = frozenset(self.sto(s) for s, _ in created)
            at = Fn(
                (self.sto(s), self.loc(entry["location"]))
                for s, entry in created
            )
            origin = Fn(
                (
                    self.sto(s),
                    self.loc(entry["origin"])
                    if entry["origin"] is not None
                    else "none",
                )
                for s, entry in created
            )
            return step("MoveBegin", h=h, targets=targets, at=at, origin=origin)
        if name == "Moved":
            if inner["bytes"] is None:
                return step("Unallocate", s=self.sto(inner["target"]))
            return step(
                "Moved",
                src=self.sto(inner["source"]),
                tgt=self.sto(inner["target"]),
                b=self.b(inner["bytes"]),
            )
        if name == "OpenSession":
            d = self.heads[head]
            return step(
                "OpenSession",
                h=h,
                e=m["epoch"],
                g=m["generation"],
                c=self.claim_of(before, d, m["token"]),
            )
        if name == "CloseSession":
            return step(
                "CloseSession",
                h=h,
                k=(self.dep(self.heads[head]), m["epoch"], m["generation"]),
            )
        if name == "Session":
            d, e, g = inner["session"]
            return step("SessionEnd", k=(self.dep(d), e, g))
        if name == "Prune":
            gone_procs = {q for q, _ in before["procs"]} - {
                q for q, _ in after["procs"]
            }
            gone_heads = {x for x, _ in before["heads"]} - {
                x for x, _ in after["heads"]
            }
            return step(
                "Prune",
                procs=frozenset(self.proc(q) for q in gone_procs),
                heads=frozenset(self.head(x) for x in gone_heads),
            )
        raise Outside(f"a ledger input {name}")

    @staticmethod
    def claim_of(image, deployment, token):
        """The claim number a token states.

        Its deployment's current claim when it is that claim's token, else none
        (0).
        """
        if token is None:
            return 0
        for d, entry in image["deployments"]:
            if (
                d == deployment
                and entry["claim"] > 0
                and entry["secret"] == str(token)
            ):
                return entry["claim"]
        return 0

    def event_steps(self, ev, rec, before):
        kind = ev["kind"]
        if kind in ("start",):
            raise Outside("a second start in one run")
        if kind == "hello":
            return (
                [{"act": "TsStart"}]
                if ev["role"] == "transfer"
                else [{"act": "Same"}]
            )
        if kind == "stop":
            # The server stops: the state it stops with.
            return [{"act": "Same"}]
        if kind == "disconnect":
            # A head's and a worker's close are the ledger's inputs, a Transfer
            # Server's its `TransferServerReset` (`TsClose`).
            return [{"act": "Same"}]
        if kind == "task_end":
            name = f"{rec['incarnation']}:{ev['task']}"
            if name not in self.tasks:
                return [{"act": "Same"}]
            return [{"act": "TsReport", "t": name}]
        if kind == "transfer_reaped":
            if not before["transfer"]["up"]:
                # The reaped process never said hello: a Transfer Server
                # that failed to start. The model's `TsStart` starts only a
                # process that connects, so it has no process that ends
                # before it connected.
                raise Outside(
                    "a Transfer Server process that ended before it connected"
                )
            return [{"act": "TsOut"}, {"act": "TsReap"}]
        if kind == "tasks_settled":
            return [{"act": "TsSettle"}]
        if kind in ("handover_begun", "boundary", "handover_refused"):
            return [{"act": "Same"}]
        if kind == "handed_over":
            return [{"act": "BeginRestart"}, {"act": "Agree"}]
        if kind == "taken_over":
            if rec["state"]["transfer"]["up"]:
                raise Outside(
                    "a handover that kept its Transfer Server running"
                )
            return [{"act": "Handover"}]
        if kind == "request":
            return self.request_steps(ev, rec, before)
        raise Outside(f"an event of kind {kind}")

    def region(self, region, deployment, image):
        """A task's region as the model's id.

        The copy its key names at its location, or the key's only copy its
        deployment retains.
        """
        if "outside" in region:
            raise Outside(f"a task's region is {region['outside']}")
        hexkey = region["key"]
        if region["at"] == "unknown":
            return ("none", "none")
        if region["at"] is not None:
            return (self.key(hexkey), self.loc(region["at"]))
        copies = [
            self.loc(location)
            for (k, location), t in image["tensors"]
            if bytes(k).hex() == hexkey
            and any(r[0] == deployment for r in t["retainers"])
        ]
        return (
            (self.key(hexkey), copies[0])
            if len(copies) == 1
            else ("none", "none")
        )

    def request_steps(self, ev, rec, before):
        request, status = ev["request"], ev["status"]
        c = self.client(ev["client"])
        if request == "submit":
            outside = any(
                "outside" in region for span in ev["spans"] for region in span
            )
            if status == "refused" and (
                c is None
                or outside
                or any(bound in ev.get("message", "") for bound in SPAN_BOUNDS)
            ):
                # Refused, changing nothing, as a task the model does not state:
                # of a client neither a worker nor a head of this host, with a
                # region the model leaves out, or refused for the byte bounds of
                # a span, which the model leaves out too.
                return [{"act": "Same"}]
            if c is None:
                raise Outside(
                    "a task of a client that is neither a worker "
                    "nor a head of this host"
                )
            deployment = self.deployment_of(c, before["ledger"])
            spans = [
                (
                    self.region(source, deployment, before["ledger"]),
                    self.region(destination, deployment, before["ledger"]),
                )
                for source, destination in ev["spans"]
            ]
            srcs = frozenset(source for source, _ in spans)
            dsts = frozenset(destination for _, destination in spans)
            if status == "ok":
                name = f"{rec['incarnation']}:{ev['task']}"
                if str(ev["task"]) not in rec["state"]["tasks"]:
                    raise Outside(
                        "a task that ended within its submit's turn, "
                        "whose state the trace does not record"
                    )
                return [
                    {
                        "act": "Submit",
                        "c": c,
                        "t": name,
                        "srcs": srcs,
                        "dsts": dsts,
                        "prio": ev["priority"],
                    }
                ]
            return [
                {
                    "act": "SubmitRefused",
                    "c": c,
                    "srcs": srcs,
                    "dsts": dsts,
                    "prio": 0,
                }
            ]
        if request == "cancel":
            if c is None:
                return [{"act": "Same"}]
            if status != "ok":
                return [{"act": "CancelRefused", "c": c}]
            cancelled = [
                f"{rec['incarnation']}:{t}"
                for t, task in rec["state"]["tasks"].items()
                if task["cancelled"]
                and not before["tasks"].get(t, {}).get("cancelled", False)
                and f"{rec['incarnation']}:{t}" in self.tasks
            ]
            return [{"act": "Cancel", "c": c, "t": t} for t in cancelled] or [
                {"act": "Same"}
            ]
        # Every other request reaches the ledger through its inputs, or changes
        # nothing the model states.
        return [{"act": "Same"}]

    def deployment_of(self, client, image):
        number = int(client[1:])
        if client.startswith("p"):
            return self.procs[number]["deployment"]
        return self.heads.get(number)


def module(run, start, steps):
    def fn_of(pairs):
        return Fn(pairs).tla()

    procs = sorted(run.procs)
    proc_of = fn_of(
        (
            run.proc(p),
            {
                "d": run.dep(run.procs[p]["deployment"]),
                "s": run.scope(run.procs[p]["scope"]),
                "gen": run.procs[p]["generation"],
            },
        )
        for p in procs
    )
    heads = sorted(run.heads)
    head_of = fn_of((run.head(h), run.dep(run.heads[h])) for h in heads)
    access = fn_of(
        (run.keys[h], run.access.get(h, "ro")) for h in sorted(run.keys)
    )
    offsets = fn_of((run.keys[h], 0) for h in sorted(run.keys))
    definitions = {
        "TDeployments": tla(frozenset(run.dep(d) for d in run.deployments)),
        "THeads": tla(frozenset(run.head(h) for h in heads)),
        "THeadOf": head_of,
        "TProcs": tla(frozenset(run.proc(p) for p in procs)),
        "TProcOf": proc_of,
        "TScopes": tla(frozenset(run.scope(s) for s in run.scopes)),
        "TEpochs": tla(frozenset(run.epochs)),
        "TClaimants": tla(frozenset(run.claimants)),
        "TKeys": tla(frozenset(run.keys.values())),
        "TKeyAccess": access,
        "TKeyOffset": offsets,
        "TLocs": tla(frozenset(run.locs)),
        "TGpus": tla(frozenset(run.gpus)),
        "TStorages": tla(frozenset(run.sto(s) for s in run.storages)),
        "TItems": tla(frozenset(run.item(i) for i in run.items)),
        "TWorkerItems": tla(frozenset(run.item(i) for i in WORKER_ITEMS)),
        "TTransferItems": tla(frozenset(run.item(i) for i in TRANSFER_ITEMS)),
        "TOutsideItems": tla(frozenset(run.item(i) for i in OUTSIDE_ITEMS)),
        "TGens": tla(frozenset(run.gens)),
        "TTasks": tla(frozenset(run.tasks)),
        "TMaxClaims": str(run.claims),
        "TMaxRestarts": str(run.restarts),
        "TMaxTsStarts": str(run.ts_starts),
        "TStart": tla(start),
        "TRunLength": str(len(steps)),
    }
    # Each step a definition of its own, reached through a balanced tree of
    # comparisons, so that TLC evaluates only the step it takes.
    for index, step in enumerate(steps, 1):
        definitions[f"TStep{index}"] = tla(
            {name: value for name, value in step.items() if name != "event"}
        )

    def tree(low, high):
        if low == high:
            return f"TStep{low}"
        middle = (low + high) // 2
        return (
            f"IF i <= {middle} THEN {tree(low, middle)} "
            f"ELSE {tree(middle + 1, high)}"
        )

    body = "\n".join(
        f"{name} == {value}" for name, value in definitions.items()
    )
    empty = '[act |-> "Same", check |-> "none"]'
    body += f"\nTRunAt(i) == {tree(1, len(steps)) if steps else empty}"
    text = f"---- MODULE TraceRun ----\nEXTENDS StorageTrace\n{body}\n====\n"
    constants = {
        "Deployments": "TDeployments",
        "Heads": "THeads",
        "HeadOf": "THeadOf",
        "Procs": "TProcs",
        "ProcOf": "TProcOf",
        "Scopes": "TScopes",
        "Epochs": "TEpochs",
        "Claimants": "TClaimants",
        "Keys": "TKeys",
        "KeyAccess": "TKeyAccess",
        "KeyOffset": "TKeyOffset",
        "Locs": "TLocs",
        "Gpus": "TGpus",
        "Storages": "TStorages",
        "Items": "TItems",
        "WorkerItems": "TWorkerItems",
        "TransferItems": "TTransferItems",
        "OutsideItems": "TOutsideItems",
        "Gens": "TGens",
        "Tasks": "TTasks",
        "MaxClaims": "TMaxClaims",
        "MaxRestarts": "TMaxRestarts",
        "MaxTsStarts": "TMaxTsStarts",
        "RunAt": "TRunAt",
        "RunLength": "TRunLength",
        "Start": "TStart",
    }
    cfg = ["INIT TraceInit", "NEXT TraceNext", "CONSTANTS"]
    cfg += [f"    {name} <- {value}" for name, value in constants.items()]
    # What only `Next` and the hazards read: the environment's choices, which a
    # run's steps name.
    cfg += [
        "    Sizes = {}",
        "    Limits = {}",
        "    DeviceRooms = {}",
        "    Bytes = {}",
        "    Priorities = {}",
        "    Chunks = 1",
        "    Env = {}",
        "    Hazards = {}",
        "POSTCONDITION Accepted",
        "CHECK_DEADLOCK FALSE",
    ]
    return text, "\n".join(cfg) + "\n"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run")
    parser.add_argument("--work", default=None)
    parser.add_argument("--tlc", default=None)
    args = parser.parse_args()
    tlc_cmd = (
        [args.tlc]
        if args.tlc
        else [
            str(Path(__file__).resolve().parents[2] / "scripts" / "tlc.sh"),
            "device-storage",
        ]
    )
    try:
        runs = records(args.run)
    except Outside as outside:
        print(f"outside the model: {outside}")
        sys.exit(2)
    verdicts = []
    for name, recs in runs:
        verdicts.append(
            check(
                name,
                recs,
                Path(args.work or Path(args.run) / "check") / name,
                tlc_cmd,
            )
        )
    # The run is accepted when every server's is; outside when any holds what
    # the model leaves out.
    for code in (1, 2):
        if code in verdicts:
            sys.exit(code)
    print(f"accepted: {len(runs)} servers")
    sys.exit(0)


def check(name, recs, work, tlc_cmd):
    """Checks one server's records (and its successors') and prints its verdict.

    Returns 0 when the model accepts it, 1 when not, 2 when it holds what the
    model leaves out.
    """
    try:
        run = Run(recs)
        start, steps = run.steps()
    except Outside as outside:
        print(f"outside the model: {name}: {outside}")
        return 2
    work.mkdir(parents=True, exist_ok=True)
    text, cfg = module(run, start, steps)
    (work / "TraceRun.tla").write_text(text)
    (work / "TraceRun.cfg").write_text(cfg)
    env = dict(
        os.environ,
        TLC_CONFIGS=str(work),
        TLC_LOGS=str(work),
        TLC_WORKERS=os.environ.get("TLC_WORKERS", "1"),
        TLC_HEAP=os.environ.get("TLC_HEAP", "2g"),
    )
    output = subprocess.run(
        [*tlc_cmd, "TraceRun"], env=env, capture_output=True, text=True
    ).stdout
    log = (
        (work / "TraceRun.log").read_text()
        if (work / "TraceRun.log").exists()
        else output
    )
    if (
        "Model checking completed. No error has been found." in log
        and "postcondition" not in log.lower()
    ):
        print(f"accepted: {name}: {len(recs)} records, {len(steps)} steps")
        return 0
    errors = [line for line in log.splitlines() if line.startswith("Error")]
    print("not accepted")
    if errors:
        print("\n".join(errors[:10]))
    depth = re.search(
        r"The depth of the complete state graph search is (\d+)", log
    )
    if depth and int(depth.group(1)) <= len(steps):
        # TLC's longest behaviour took the steps before this one: it is the
        # first the model does not take.
        failed = steps[int(depth.group(1)) - 1]
        rec = recs[failed["event"]]
        print(
            f"the model does not take step {int(depth.group(1))}, "
            f"{failed['act']} {failed.get('in', '')}, of record {rec['seq']}:"
        )
        print(
            json.dumps(
                {
                    name: value
                    for name, value in rec["event"].items()
                    if name != "parsed"
                }
            )
        )
        # The server's state before the event and after it: an input's record
        # states the one before it, the next record the one after.
        before = (
            recs[failed["event"] - 1]["state"]
            if rec["event"]["kind"] != "input"
            else rec["state"]
        )
        after = (
            recs[failed["event"] + 1]["state"]
            if rec["event"]["kind"] == "input"
            else rec["state"]
        )
        print(f"  the server's state before it: {json.dumps(before)}")
        for part in ("ledger", "transfer", "tasks"):
            if part == "ledger":
                for name in after["ledger"]:
                    if after["ledger"][name] != before["ledger"].get(name):
                        print(
                            f"  after it, ledger {name}: "
                            f"{json.dumps(after['ledger'][name])}"
                        )
            elif after[part] != before[part]:
                print(f"  after it, {part}: {json.dumps(after[part])}")
    print(log[-3000:])
    return 1


if __name__ == "__main__":
    main()
