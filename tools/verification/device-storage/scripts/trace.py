#!/usr/bin/env python3
"""Checks a run of the Storage Server, as its trace records it, as one behaviour of the device
storage model (`model/StorageTrace.tla`).

    trace.py RUN_DIR [--work DIR] [--tlc TLC_SH]

RUN_DIR holds the trace files the servers of one run wrote (`storage_config.server_trace`): one
per server process, a restart in place's successor's after its predecessor's. The script writes
the run as the model's actions with the recorded arguments and states (`TraceRun.tla`), runs TLC
on it, and prints `accepted` when TLC reaches the end of the run, else the first event the model
does not take and the state TLC holds before it. It exits 0 when accepted, 1 when not, and 2 when
the run holds what the model leaves out (named).
"""

import argparse
import json
import math
import os
import re
import subprocess
import sys
from pathlib import Path


class Outside(Exception):
    """The run holds what the model leaves out."""


def tla(value):
    """A Python value as TLA+: strings, integers, booleans, sets (frozenset or set), tuples
    (sequences), and dicts with string keys (records)."""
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
        return "[" + ", ".join(f"{name} |-> {tla(item)}" for name, item in value.items()) + "]"
    raise TypeError(f"no TLA+ form for {value!r}")


class Fn:
    """A TLA+ function by its pairs."""

    def __init__(self, pairs):
        self.pairs = list(pairs)

    def tla(self):
        if not self.pairs:
            return "<<>>"
        return "(" + " @@ ".join(f"{tla(key)} :> {tla(value)}" for key, value in self.pairs) + ")"


def records(run_dir):
    """The run's records, its servers' files in order: each successor's after the file whose
    handover names it."""
    files = {}
    for path in sorted(Path(run_dir).glob("server-*.jsonl")):
        lines = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        if lines:
            files[path] = lines
    if not files:
        raise SystemExit(f"no trace in {run_dir}")
    pid = lambda path: int(path.name.split("-")[1])
    # A server that goes on after an exec keeps its process id: its file is the next number of it.
    number = lambda path: int(path.stem.split("-")[2])
    firsts = [path for path, lines in files.items() if lines[0]["event"]["kind"] == "start"]
    runs = []
    for first in firsts:
        chain, path = [], first
        while path is not None:
            chain.append(path)
            last = files[path][-1]["event"]
            current, path = path, None
            if last["kind"] == "handover":
                successors = [p for p in files if pid(p) == last["successor"] and files[p][0]["event"]["kind"] == "resumed"
                              and (pid(p) != pid(current) or number(p) > number(current))]
                path = min(successors, key=number) if successors else None
                if path is None:
                    raise Outside("a handover whose successor recorded nothing")
        # A server numbers its tasks from 1: a task is named by the server process that ran it.
        out = []
        for incarnation, path in enumerate(chain):
            for rec in files[path]:
                rec["incarnation"] = incarnation
                out.append(rec)
        runs.append((first.stem, out))
    return runs


class Run:
    def __init__(self, recs):
        self.recs = recs
        self.deployments, self.heads, self.procs = set(), {}, {}
        self.scopes, self.epochs, self.claimants = set(), set(), set()
        self.keys, self.access, self.locs, self.storages = {}, {}, set(), set()
        self.items, self.tasks, self.tokens = set(), set(), {}
        self.restarts = self.ts_starts = 0
        self.bytes = []
        self.collect()
        # Bytes in units of their greatest common divisor, so that TLC's integers hold them; a
        # quota compares sums, which the unit keeps.
        nonzero = [value for value in self.bytes if value]
        self.unit = math.gcd(*nonzero) if nonzero else 1
        if max(nonzero, default=0) // self.unit * max(1, len(nonzero)) >= 2**31:
            raise Outside("bytes past TLC's integers in any common unit")

    # Names ------------------------------------------------------------------------------------
    def key(self, hexkey):
        if hexkey not in self.keys:
            self.keys[hexkey] = f"k{len(self.keys) + 1}"
        return self.keys[hexkey]

    def token(self, deployment, hextoken):
        return self.tokens.get(deployment, {}).get(hextoken, 0)

    def collect(self):
        for rec in self.recs:
            ev, st = rec["event"], rec["state"]
            for name, entry in st["deployments"].items():
                self.deployments.add(name)
                order = self.tokens.setdefault(name, {})
                order.setdefault(entry["claim"], len(order) + 1)
                self.epochs.update(entry["epochs"])
                for epoch, named in entry["claimed"].items():
                    self.epochs.add(int(epoch))
                    for claimant, scopes in named.items():
                        self.claimants.add(claimant)
                        self.scopes.update(scopes)
            for client, deployment in st["heads"]:
                self.heads[client] = deployment
                self.deployments.add(deployment)
            for client, worker in st["workers"].items():
                self.procs[client] = worker
                self.scopes.add(worker["scope"])
                self.epochs.add(worker["epoch"])
            for tensor in st["tensors"]:
                self.key(tensor["key"])
                self.access[tensor["key"]] = tensor["access"]
                self.locs.add(tensor["location"])
                self.storages.add(int(tensor["storage"]))
                for d, scope, epoch in tensor["retainers"]:
                    self.scopes.add(scope)
                    self.epochs.add(epoch)
                self.epochs.add(tensor["publisher"][1])
            for sid, storage in st["storages"].items():
                if storage.get("outside"):
                    raise Outside(f"storage {sid} is a host region's part or a weight move's")
                self.storages.add(int(sid))
                self.locs.add(storage["location"])
                self.bytes.append(storage["bytes"])
            quotas = st["quotas"]
            for d, gpu, epoch, limit in quotas["limits"]:
                self.locs.add(gpu)
                self.epochs.add(epoch)
                self.bytes.append(limit)
            for items in list(quotas["workers"].values()) + [quotas["transfer"]]:
                for slot, value in items.items():
                    gpu, item = slot.split("|")
                    self.locs.add(gpu)
                    self.items.add(item)
                    self.bytes.append(value)
            for d, scope, epoch, items in quotas["lost"]:
                self.scopes.add(scope)
                self.epochs.add(epoch)
                for slot, value in items.items():
                    self.items.add(slot.split("|")[1])
                    self.bytes.append(value)
            for d, epoch in quotas["weights_only"]:
                self.epochs.add(epoch)
            for tid, task in st["tasks"].items():
                self.tasks.add(f"{rec['incarnation']}:{tid}")
                if task["owner"] in ("pool", "move"):
                    raise Outside(f"task {tid} is the server's own ({task['owner']})")
            if st["shot"]["failed"]:
                raise Outside("a shoot-down failed")
            for name in st["shot"]["killing"]:
                if not name.startswith("c"):
                    raise Outside("a shoot-down of a process the server follows for a buffer pool session")
            kind = ev["kind"]
            if kind == "worker_hello":
                self.procs[ev["client"]] = ev
                self.scopes.add(ev["scope"])
                self.epochs.add(ev["epoch"])
            elif kind == "head_hello":
                self.heads[ev["client"]] = ev["deployment"]
            elif kind == "transfer_hello":
                self.ts_starts += 1
            elif kind == "request":
                self.collect_request(ev, rec["incarnation"])

    def collect_request(self, ev, incarnation):
        request = ev["request"]
        if ev.get("outside"):
            return
        for name in ("keys",):
            for key in ev.get(name, []):
                self.key(key)
        for loc in ev.get("at", []):
            self.locs.add(loc)
        if request == "claim":
            self.claimants.add(ev["claimant"])
            self.scopes.update(ev["scopes"])
            self.epochs.add(ev["epoch"])
            self.epochs.update(ev["retire"])
        elif request in ("unclaim",):
            self.epochs.add(ev["epoch"])
            self.scopes.update(ev["scopes"])
        elif request in ("publish", "keep_weights"):
            self.epochs.update(ev["epochs"])
        elif request == "put":
            for tensor in ev["tensors"]:
                self.key(tensor["key"])
                self.access.setdefault(tensor["key"], tensor["access"])
            for index, storage in enumerate(ev["storages"]):
                self.locs.add(storage["location"])
                self.storages.add(ev["first"] + index)
                self.bytes.append(storage["bytes"])
        elif request == "allocate_host":
            self.key(ev["key"])
            self.access.setdefault(ev["key"], "x")
            self.locs.add(ev["location"])
            self.storages.add(ev["first"])
            self.bytes.append(ev["bytes"])
        elif request == "quota":
            self.locs.add(ev["gpu"])
            if ev["limit"] is not None:
                self.bytes.append(ev["limit"])
            for item, value in ev["items"]:
                self.items.add(item)
                self.bytes.append(value)
        elif request == "submit":
            for region in ev["sources"] + ev["destinations"]:
                if "outside" in region:
                    raise Outside(f"a task's region is {region['outside']}")
                self.key(region["tensor"])
                if region["at"]:
                    self.locs.add(region["at"])
            if ev["outcome"] == "ok":
                self.tasks.add(f"{incarnation}:{ev['task']}")
        elif request == "restart":
            self.restarts += 1

    # Values -------------------------------------------------------------------------------------
    def b(self, value):
        return value // self.unit

    @property
    def gpus(self):
        return {loc for loc in self.locs if loc.startswith("gpu:")}

    def ids(self, keys, at, state):
        """The model's ids of a request's keys at the locations `at` (every location when
        empty)."""
        locs = at or sorted(self.locs)
        return frozenset((self.key(key), loc) for key in keys for loc in locs)

    def only_copy(self, hexkey, at, state):
        """A task region's tensor: the copy at `at`, or the key's only copy."""
        if at:
            return (self.key(hexkey), at)
        copies = [t["location"] for t in state["tensors"] if t["key"] == hexkey]
        return (self.key(hexkey), copies[0] if len(copies) == 1 else sorted(self.locs)[0])

    def view(self, st, seen, submitted, incarnation):
        """The recorded state `st` as `StorageTrace!View`; `seen` the workers connected before,
        `submitted` the tasks submitted before."""
        deps = {}
        for d in sorted(self.deployments):
            entry = st["deployments"].get(d)
            named = {}
            for e in sorted(self.epochs):
                byc = (entry or {}).get("claimed", {}).get(str(e), {})
                named[e] = Fn((c, frozenset(byc.get(c, []))) for c in sorted(self.claimants))
            deps[d] = {
                "claim": self.token(d, entry["claim"]) if entry else 0,
                "head": (entry["head"] if entry and entry["head"] else "none"),
                "epochs": frozenset(entry["epochs"]) if entry else frozenset(),
                "pub": frozenset(entry["published"]) if entry else frozenset(),
                "disc": frozenset(entry["discarded"]) if entry else frozenset(),
                "named": Fn(sorted(named.items())),
            }
        heads = {client for client, _ in st["heads"]}
        procs = []
        for p in sorted(self.procs):
            worker = st["workers"].get(p)
            if worker is None and p not in seen:
                procs.append((p, {"st": "absent"}))
            else:
                hello = self.procs[p]
                procs.append((p, {"st": "connected" if worker else "closed", "e": hello["epoch"],
                                  "c": self.token(hello["deployment"], hello["claim"])}))
        tensors = {(t["key"], t["location"]): t for t in st["tensors"]}
        ten = []
        for hexkey in sorted(self.keys, key=lambda h: self.keys[h]):
            for loc in sorted(self.locs):
                t = tensors.get((hexkey, loc))
                if t is None:
                    value = {"on": False, "acc": "ro", "ret": frozenset(), "pub": ("none", 0), "writer": "none",
                             "standby": frozenset(), "sto": "none", "wrote": frozenset()}
                else:
                    value = {"on": True, "acc": t["access"], "ret": frozenset(tuple(r) for r in t["retainers"]),
                             "pub": tuple(t["publisher"]), "writer": t["writer"] or "none",
                             "standby": frozenset(t["standby"]), "sto": int(t["storage"]), "wrote": frozenset()}
                ten.append(((self.keys[hexkey], loc), value))
        sto = []
        for s in sorted(self.storages):
            entry = st["storages"].get(str(s))
            sto.append((s, {"on": True, "size": self.b(entry["bytes"]), "loc": entry["location"]} if entry
                        else {"on": False, "size": 0, "loc": "none"}))
        quotas = st["quotas"]
        limits = {(d, g, e): 0 for d in sorted(self.deployments) for g in sorted(self.gpus) for e in sorted(self.epochs)}
        for d, g, e, limit in quotas["limits"]:
            limits[(d, g, e)] = self.b(limit)
        slots = [(g, i) for g in sorted(self.gpus) for i in sorted(self.items)]
        def slotted(items):
            got = {tuple(slot.split("|")): self.b(value) for slot, value in items.items()}
            return Fn((slot, got.get(slot, 0)) for slot in slots)
        res = [(p, slotted(quotas["workers"].get(p, {}))) for p in sorted(self.procs)]
        lost = {(d, s, e): {} for d in sorted(self.deployments) for s in sorted(self.scopes) for e in sorted(self.epochs)}
        for d, s, e, items in quotas["lost"]:
            lost[(d, s, e)] = items
        tasks = []
        held = {f"{incarnation}:{tid}": task for tid, task in st["tasks"].items()}
        for t in sorted(self.tasks):
            task = held.get(t)
            if task is not None:
                tasks.append((t, {"st": "lost" if task["lost"] else "run", "owner": task["owner"],
                                  "prio": task["priority"], "cancel": task["cancelled"]}))
            elif t in submitted:
                tasks.append((t, submitted[t]))
            else:
                tasks.append((t, {"st": "free", "owner": "none", "prio": 0, "cancel": False}))
        transfer = st["transfer"]
        return {
            "dep": Fn(sorted(deps.items())),
            "hconn": Fn((h, h in heads) for h in sorted(self.heads)),
            "proc": Fn(procs),
            "shot": frozenset(st["shot"]["killing"]),
            "ten": Fn(ten),
            "sto": Fn(sto),
            "limits": Fn(sorted(limits.items())),
            "res": Fn(res),
            "lost": Fn((key, slotted(items)) for key, items in sorted(lost.items())),
            "wonly": frozenset(tuple(x) for x in quotas["weights_only"]),
            "ts": {"st": "up" if transfer["up"] else "down", "conn": transfer["connected"],
                   "res": slotted(quotas["transfer"])},
            "task": Fn(tasks),
            "rs": st["restart"],
        }

    # Actions ------------------------------------------------------------------------------------
    def actions(self):
        """The run as the model's actions: per record, its actions, the last with the recorded
        state."""
        steps, seen, known = [], set(), {}
        previous = None
        for index, rec in enumerate(self.recs):
            ev, st = rec["event"], rec["state"]
            kind = ev["kind"]
            if kind == "start":
                start = self.view(st, seen, known, rec["incarnation"])
                previous = st
                continue
            self.incarnation = rec["incarnation"]
            acts = self.event_actions(ev, previous, st)
            if kind == "worker_hello":
                seen.add(ev["client"])
            # A task the server no longer holds ended, as the model keeps it: done, with what it
            # was when last held.
            for tid, task in st["tasks"].items():
                known[f"{rec['incarnation']}:{tid}"] = {"st": "done", "owner": task["owner"],
                                                        "prio": task["priority"], "cancel": task["cancelled"]}
            view = self.view(st, seen, known, rec["incarnation"])
            for position, act in enumerate(acts):
                act = dict(act)
                act["event"] = index
                act["check"] = position == len(acts) - 1
                act["view"] = view if act["check"] else "none"
                steps.append(act)
            previous = st
        return start, steps

    def event_actions(self, ev, before, after):
        kind = ev["kind"]
        c = ev.get("client")
        if kind == "head_hello":
            return [{"act": "HeadConnect", "c": c}]
        if kind == "worker_hello":
            token = self.token(ev["deployment"], ev["claim"])
            return [{"act": "Launch", "c": c, "e": ev["epoch"], "token": token}, {"act": "Connect", "c": c}]
        if kind == "transfer_hello":
            return [{"act": "TsStart"}]
        if kind == "hello":
            return [{"act": "Same"}]
        if kind == "disconnect":
            return [{"act": {"head": "HeadDisconnect", "worker": "Disconnect", "transfer": "TsClose"}[ev["role"]], "c": c}]
        if kind == "shoot_done":
            if ev["failed"]:
                raise Outside("a shoot-down failed")
            acts = []
            for p in sorted(ev["processes"]):
                if p not in self.procs:
                    raise Outside(f"a shoot-down of {p}, which the run names by its process alone")
                acts += [{"act": "Out", "c": p}, {"act": "ShootDone", "c": p}]
            return acts or [{"act": "Same"}]
        if kind == "task_end":
            name = f"{self.incarnation}:{ev['task']}"
            if name not in self.tasks:
                # Submitted by the server itself between two records: a buffer pool's task.
                raise Outside("a task the server runs for a buffer pool")
            return [{"act": "TsReport", "t": name}]
        if kind == "transfer_reaped":
            return [{"act": "TsOut"}, {"act": "TsReap"}]
        if kind == "tasks_settled":
            return [{"act": "TsSettle"}]
        if kind == "restart_agreed":
            return [{"act": "Agree"}]
        if kind == "restart_given_up":
            return [{"act": "GiveUp"}]
        # The handover is one step of the model: from the predecessor's state before it to the
        # state its successor resumed with.
        if kind == "handover":
            return []
        if kind == "resumed":
            return [{"act": "Handover"}]
        if kind == "request":
            return self.request_actions(ev, before, after)
        raise Outside(f"an event of kind {kind}")

    def request_actions(self, ev, before, after):
        request, outcome, c = ev["request"], ev["outcome"], ev["client"]
        if ev.get("outside"):
            return [{"act": "Same"}]
        ok, wait = outcome == "ok", outcome == "wait"
        # A request of another role's (a head's request from a worker, or the reverse) is refused
        # by the protocol before any action of the model's; a host storage admission or a
        # descriptor the server cannot hold (`Resource`) is a refusal the model leaves out: each
        # changes nothing.
        heads = ("claim", "unclaim", "publish", "keep_weights")
        if outcome == "refused" and ((request in heads) != (ev["role"] == "head") and request not in ("submit", "cancel", "quota", "restart")
                                     or ev.get("error") == "Resource"):
            return [{"act": "Same"}]
        def named(act, **arguments):
            return [dict({"act": act if ok else act + "Refused", "c": c}, **arguments)]
        if request == "claim":
            arguments = {"claimant": ev["claimant"], "scopes": frozenset(ev["scopes"]), "e": ev["epoch"],
                         "retire": frozenset(ev["retire"])}
            if wait:
                return [{"act": "ClaimWait", "c": c}]
            return named("Claim", **arguments)
        if request == "unclaim":
            return named("Unclaim", e=ev["epoch"], scopes=frozenset(ev["scopes"]))
        if request == "publish":
            return named("Publish", epochs=frozenset(ev["epochs"]))
        if request == "keep_weights":
            return named("KeepWeights", epochs=frozenset(ev["epochs"]), keys=frozenset(self.key(k) for k in ev["keys"]))
        if request == "retain":
            return named("Retain", ids=self.ids(ev["keys"], ev["at"], before))
        if request == "get":
            mode = ev["mode"]
            ids = self.ids(ev["keys"], ev["at"], before)
            if wait:
                return [{"act": "GetWait", "c": c, "ids": ids}]
            return named("Get", ids=ids, mode=mode)
        if request == "put":
            news = frozenset((ev["first"] + i, s["location"], self.b(s["bytes"])) for i, s in enumerate(ev["storages"]))
            puts = frozenset((self.key(t["key"]), ev["first"] + t["storage"]) for t in ev["tensors"])
            return named("Put", puts=puts, news=news)
        if request == "allocate_host":
            first = ev["first"]
            put = {"act": "Put" if ok else "PutRefused", "c": c, "puts": frozenset({(self.key(ev["key"]), first)}),
                   "news": frozenset({(first, ev["location"], self.b(ev["bytes"]))})}
            if not ok:
                return [put]
            return [put, {"act": "Get", "c": c, "ids": frozenset({(self.key(ev["key"]), ev["location"])}), "mode": "write"}]
        if request == "promote":
            ids = []
            for key in ev["keys"]:
                copies = [t for t in before["tensors"] if t["key"] == key and c in t["standby"]]
                ids.append((self.key(key), copies[0]["location"] if copies else sorted(self.locs)[0]))
            if wait:
                return [{"act": "PromoteWait", "c": c, "id": i} for i in ids]
            if ok:
                return [{"act": "Promote", "c": c, "id": i} for i in ids]
            return [{"act": "PromoteRefused", "c": c, "ids": frozenset(ids)}]
        if request == "release":
            return [{"act": "Release", "c": c, "keys": frozenset(self.key(k) for k in ev["keys"])}]
        if request == "quota":
            items = frozenset((item, self.b(value)) for item, value in ev["items"])
            if ev["role"] == "transfer":
                return [{"act": "TsReserve" if ok else "TsReserveRefused", "g": ev["gpu"], "items": items}]
            limit = self.b(ev["limit"]) if ev["limit"] is not None else 0
            return named("Reserve", g=ev["gpu"], limit=limit, items=items)
        if request == "submit":
            srcs = frozenset(self.only_copy(r["tensor"], r["at"], before) for r in ev["sources"])
            dsts = frozenset(self.only_copy(r["tensor"], r["at"], before) for r in ev["destinations"])
            if ok:
                return [{"act": "Submit", "c": c, "t": f"{self.incarnation}:{ev['task']}", "srcs": srcs, "dsts": dsts,
                         "prio": ev["priority"]}]
            return [{"act": "SubmitRefused", "c": c, "srcs": srcs, "dsts": dsts, "prio": ev["priority"]}]
        if request == "cancel":
            if not ok:
                return [{"act": "CancelRefused", "c": c}]
            cancelled = [f"{self.incarnation}:{t}" for t, task in after["tasks"].items()
                         if task["cancelled"] and not before["tasks"].get(t, {}).get("cancelled", False)]
            return [{"act": "Cancel", "c": c, "t": t} for t in cancelled] or [{"act": "Same"}]
        if request == "restart":
            return [{"act": "BeginRestart" if ok else "BeginRestartRefused"}]
        raise Outside(f"a request {request}")


def module(run, start, steps):
    def fn_of(pairs):
        return Fn(pairs).tla()
    procs = sorted(run.procs)
    proc_of = fn_of((p, {"d": run.procs[p]["deployment"], "s": run.procs[p]["scope"], "gen": run.procs[p]["generation"]})
                    for p in procs)
    heads = sorted(run.heads)
    head_of = fn_of((h, run.heads[h]) for h in heads)
    keys = sorted(run.keys.values())
    access = fn_of((run.keys[h], run.access.get(h, "ro")) for h in sorted(run.keys))
    max_claims = max([len(order) for order in run.tokens.values()] + [0])
    definitions = {
        "TDeployments": tla(frozenset(run.deployments)),
        "THeads": tla(frozenset(heads)),
        "THeadOf": head_of,
        "TProcs": tla(frozenset(procs)),
        "TProcOf": proc_of,
        "TScopes": tla(frozenset(run.scopes)),
        "TEpochs": tla(frozenset(run.epochs)),
        "TClaimants": tla(frozenset(run.claimants)),
        "TKeys": tla(frozenset(keys)),
        "TKeyAccess": access,
        "TLocs": tla(frozenset(run.locs)),
        "TGpus": tla(frozenset(run.gpus)),
        "TStorages": tla(frozenset(run.storages)),
        "TItems": tla(frozenset(run.items)),
        # What `Server::reserve` takes of each: a worker's graph pool, process storage and
        # staging, the Transfer Server's staging and context.
        "TWorkerItems": tla(frozenset({"graph_pool", "process", "staging"})),
        "TTransferItems": tla(frozenset({"staging", "transfer_context"})),
        "TTasks": tla(frozenset(run.tasks)),
        "TMaxClaims": str(max_claims),
        "TMaxRestarts": str(run.restarts),
        "TMaxTsStarts": str(run.ts_starts),
        "TStart": tla(start),
        "TRunLength": str(len(steps)),
    }
    # Each action a definition of its own, reached through a balanced tree of comparisons, so
    # that TLC evaluates only the action a step takes.
    for index, step in enumerate(steps, 1):
        definitions[f"TStep{index}"] = tla(step)
    def tree(low, high):
        if low == high:
            return f"TStep{low}"
        middle = (low + high) // 2
        return f"IF i <= {middle} THEN {tree(low, middle)} ELSE {tree(middle + 1, high)}"
    body = "\n".join(f"{name} == {value}" for name, value in definitions.items())
    body += f"\nTRunAt(i) == {tree(1, len(steps)) if steps else '[act |-> \"Same\", check |-> FALSE]'}"
    text = f"---- MODULE TraceRun ----\nEXTENDS StorageTrace\n{body}\n====\n"
    constants = {
        "Deployments": "TDeployments", "Heads": "THeads", "HeadOf": "THeadOf", "Procs": "TProcs",
        "ProcOf": "TProcOf", "Scopes": "TScopes", "Epochs": "TEpochs", "Claimants": "TClaimants",
        "Keys": "TKeys", "KeyAccess": "TKeyAccess", "Locs": "TLocs", "Gpus": "TGpus",
        "Storages": "TStorages", "Items": "TItems", "WorkerItems": "TWorkerItems",
        "TransferItems": "TTransferItems",
        "Tasks": "TTasks", "MaxClaims": "TMaxClaims", "MaxRestarts": "TMaxRestarts",
        "MaxTsStarts": "TMaxTsStarts", "RunAt": "TRunAt", "RunLength": "TRunLength", "Start": "TStart",
    }
    cfg = ["INIT TraceInit", "NEXT TraceNext", "CONSTANTS"]
    cfg += [f"    {name} <- {value}" for name, value in constants.items()]
    cfg += ["    Sizes = {}", "    Limits = {}", "    Bytes = {}", "    Priorities = {}", "    Chunks = 1",
            "    Hazards = {}", "POSTCONDITION Accepted", "CHECK_DEADLOCK FALSE"]
    return text, "\n".join(cfg) + "\n"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run")
    parser.add_argument("--work", default=None)
    parser.add_argument("--tlc", default=str(Path(__file__).parent / "tlc.sh"))
    args = parser.parse_args()
    try:
        runs = records(args.run)
    except Outside as outside:
        print(f"outside the model: {outside}")
        sys.exit(2)
    verdicts = []
    for name, recs in runs:
        verdicts.append(check(name, recs, Path(args.work or Path(args.run) / "check") / name, args.tlc))
    # The run is accepted when every server's is; outside when any holds what the model leaves out.
    for code in (1, 2):
        if code in verdicts:
            sys.exit(code)
    print(f"accepted: {len(runs)} servers")
    sys.exit(0)


def check(name, recs, work, tlc):
    """Checks one server's records (and its successors'); prints its verdict and returns 0 when
    the model accepts it, 1 when not, 2 when it holds what the model leaves out."""
    try:
        run = Run(recs)
        start, steps = run.actions()
    except Outside as outside:
        print(f"outside the model: {name}: {outside}")
        return 2
    work.mkdir(parents=True, exist_ok=True)
    text, cfg = module(run, start, steps)
    (work / "TraceRun.tla").write_text(text)
    (work / "TraceRun.cfg").write_text(cfg)
    env = dict(os.environ, TLC_CONFIGS=str(work), TLC_LOGS=str(work), TLC_WORKERS=os.environ.get("TLC_WORKERS", "1"),
               TLC_HEAP=os.environ.get("TLC_HEAP", "2g"))
    output = subprocess.run([tlc, "TraceRun"], env=env, capture_output=True, text=True).stdout
    if "Model checking completed. No error has been found." in output and "postcondition" not in output.lower():
        print(f"accepted: {name}: {len(recs)} records, {len(steps)} actions")
        return 0
    log = (work / "TraceRun.log").read_text() if (work / "TraceRun.log").exists() else output
    errors = [line for line in log.splitlines() if line.startswith("Error")]
    print("not accepted")
    if errors:
        print("\n".join(errors[:10]))
    depth = re.search(r"The depth of the complete state graph search is (\d+)", output)
    if depth:
        # TLC's longest behaviour took the actions before this one: it is the first the model
        # does not take.
        failed = steps[int(depth.group(1)) - 1]
        rec = recs[failed["event"]]
        print(f"the model does not take action {int(depth.group(1))}, {failed['act']}, of record {rec['seq']}:")
        print(json.dumps(rec["event"]))
        before = recs[failed["event"] - 1]["state"]
        for name in rec["state"]:
            if rec["state"][name] != before.get(name):
                print(f"  {name}: {json.dumps(before.get(name))}\n    -> {json.dumps(rec['state'][name])}")
    print(output[-1500:])
    return 1


if __name__ == "__main__":
    main()
