#!/usr/bin/env python3
"""A serving run's trace of the KV data plane, checked against `KvPlane`.

    trace.py [options] OUT HOST=VIEWS...

Each `HOST=VIEWS` names one host of the run and the directory of its buffer
pool's views (`buffer-pool-verify plane TRACE_DIR VIEWS`: one `<deployment>.plane`
file of JSON lines per deployment; `--deployment` names the one read). The
script places the hosts' lines on one time line, by the real-time clock each
trace records beside its pool's, composes them into the states of the data
plane's model (`model/KvPlane.tla`) and checks every transition between two
consecutive states as one step of it, with TLC, in `OUT`.

The abstraction:

- A request is a handoff, named by its continuation's `Import`: its prefill
  owner is the import's lender, its decode owner the importing owner. A
  replica is its group's device memory, which names its host (`host-0/cuda:0`).
- A request's items are the positions of the lend's KV class: each full page,
  shared and cached under its key, and the tail, the last page, private. A
  frame is a device block of an item's position or of a key of a request's
  page; a slot is a host block of such a key.
- Read off the pools after every input: `fkey` (a frame's device copy of a
  request's page key), `owner` (a private block of an item's position, or a
  block an import writes for it, or the tail once its page is cached under a
  key no request's page has), `pins` (a shared block of an item's position),
  `hkey`. A prefill's blocks are the model's from its `Compute`, the lend's
  taking effect; until then the blocks of a request being computed are free to
  the model.
- Followed from the inputs that make them: `phase`, `rp`, `rd`, `ps`, `ds`
  (the route, at the prefill owner's attach), `pstate`, `pf` (the lend), `df`,
  `via`, `fill`, `lease`, `xfers` (the import, its task's end), and `content`,
  which follows the blocks each copy read.

One input may be several steps of the model (an import that evicts, then
reserves, chooses and starts its copies); each is a state of its own, and what
the input changed that no named step accounts for is one more transition.
Every transition is a window: TLC starts from its first state, takes one step
of the action it names (or any step of `Next`), and must reach its second
state. One TLC run checks every window (`-continue`); every recorded state is
also held to the model's invariants. Prints one verdict line, writes the first
transition that is not a step to `OUT/failure.txt`, and exits non-zero unless
every transition is a step.

Options:
    --deployment NAME   the deployment whose trace is read (default: the only one)
    --role R=ROLE       a replica's role (R is its device, `host-0/cuda:0`), `mixed` by default
    --forge             check, beside the run's, a transition made by hand that the
                        model forbids (a push that reads another page than its
                        prefill's), which must be reported
    --jobs N            TLC's workers (default 32)
"""
import argparse
import collections
from concurrent.futures import ThreadPoolExecutor
import json
import os
import sys as _tp_sys
import pathlib as _tp_pathlib
_tp_dir = str(_tp_pathlib.Path(__file__).resolve().parents[2])
if _tp_dir not in _tp_sys.path:
    _tp_sys.path.insert(0, _tp_dir)
import tool_paths as _tool_paths

import pathlib
import re
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent
MODEL = HERE.parent
TOOLS = _tool_paths.find_tla_tools()

NONE = "none"
TAIL = "tail"
STATE = "state"
SEED = "s1"


# ---------------------------------------------------------------------------
# TLA+ values: records, functions, sets, strings, numbers.

class Rec(tuple):
    """A record, as a sorted tuple of its fields."""

    def __new__(cls, **fields):
        return super().__new__(cls, sorted(fields.items()))

    def get(self, name):
        return dict(self)[name]


def tla(value):
    if isinstance(value, bool):
        return "TRUE" if value else "FALSE"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, str):
        return '"' + value + '"'
    if isinstance(value, Rec):
        return "[" + ", ".join(f"{name} |-> {tla(field)}" for name, field in value) + "]"
    if isinstance(value, dict):
        if not value:
            return "<<>>"
        pairs = sorted((tla(name), tla(field)) for name, field in value.items())
        return "(" + " @@ ".join(f"{name} :> {field}" for name, field in pairs) + ")"
    if isinstance(value, (set, frozenset)):
        return "{" + ", ".join(sorted(tla(member) for member in value)) + "}"
    raise TypeError(repr(value))


def key(prefix):
    return Rec(s=SEED, p=prefix)


NOKEY = Rec(s=NONE, p=NONE)


def content(s=NONE, p=NONE, q=NONE, u=NONE):
    return Rec(s=s, p=p, q=q, u=u)


ZERO = content()


def page_of(value):
    """A page of the one layout: one rank holding the one head (no resharding)."""
    return {1: Rec(c=value, h=frozenset({"x1"}))}


# ---------------------------------------------------------------------------
# The pools.

class Pool:
    """One host's buffer pool as its views state it, line by line."""

    def __init__(self, host, lines):
        self.host = host
        self.lines = lines
        self.reset()

    def reset(self):
        self.parts = {"owners": {}, "cache": {}, "lends": {}, "imports": {}}
        self.layout = {"sessions": {}, "groups": {}, "regions": []}

    def advance(self, line):
        if "layout" in line:
            self.layout = line["layout"]
        for part, entries in self.parts.items():
            for name, value in line.get(part, {}).items():
                if value is None:
                    entries.pop(name, None)
                else:
                    entries[name] = value

    def replica(self, owner, group):
        # A group's device memory names its host and its device (`host-0/cuda:0`).
        client = owner.split(".")[0]
        return self.layout["groups"].get(f"{client}.{group}")

    def table(self, owner):
        """An owner's table: (class, position) -> (private?, block)."""
        found = self.parts["owners"].get(owner)
        if not found:
            return None
        return {(class_, position): (kind == "p", block)
                for class_, position, kind, block in found["t"]}

    def device_keys(self):
        """Each device block of the KV class's cache -> its key."""
        held = {}
        for hexkey, entry in self.parts["cache"].items():
            if entry.get("c") == 0:
                for block in entry["d"]:
                    held[block] = hexkey
        return held

    def host_keys(self):
        return {entry["h"]: hexkey for hexkey, entry in self.parts["cache"].items()
                if entry.get("c") == 0 and entry.get("h")}

    def import_of(self, owner):
        for importing in self.parts["imports"].values():
            if importing["o"] == owner:
                return importing
        return None


def load(views, deployment):
    files = sorted(pathlib.Path(views).glob("*.plane"))
    if deployment:
        files = [path for path in files if path.stem == deployment]
    if len(files) != 1:
        raise SystemExit(f"{views}: expected one view, found {[path.name for path in files]}")
    return [json.loads(line) for line in files[0].read_text().splitlines()]


def timeline(pools):
    """Every host's lines on one time line, each host's in its order."""
    merged = []
    for host, pool in pools.items():
        last = 0
        for index, line in enumerate(pool.lines):
            last = line.get("real") or last
            merged.append((last, host, index, line))
    merged.sort(key=lambda item: (item[0], item[1], item[2]))
    return [(host, line) for _, host, _, line in merged]


# ---------------------------------------------------------------------------
# The run's requests.

class Request:
    def __init__(self, name):
        self.name = name
        self.prefill = None     # (host, owner)
        self.decode = None      # (host, owner)
        self.rp = self.rd = None
        self.push = True
        self.items = []         # item names
        self.places = {}        # (class, position) -> item
        self.full = []          # full pages' names
        self.prefix = {}        # full page -> its key's hex

    def item(self, place):
        return self.places.get(tuple(place))


def requests_of(pools, endpoints):
    """Every handoff of the run, from the imports, the lends and the attaches."""
    found = {}
    by_prefill, by_decode = {}, {}
    for pool in pools.values():
        for line in pool.lines:
            fields = line.get("fields")
            if fields and fields["k"] == "import":
                endpoint, session, number = fields["lender"]
                address = None if endpoint is None else endpoint.rsplit(":", 1)[0]
                host = pool.host if endpoint is None else endpoints.get(address, address)
                request = Request(f"q{len(found) + 1}")
                request.prefill = (host, f"{session}.{number}")
                request.decode = (pool.host, fields["o"])
                request.push = fields["push"]
                # The lend's pages of the KV class: the import's table of class 0.
                # The lend's pages the import copies, by class: the KV class's pages, and a
                # hybrid model's state class's snapshot.
                request.tables = [tuple(table) for table in fields["tables"]]
                found[request.name] = request
                by_prefill[request.prefill] = request
                by_decode[request.decode] = request
    # Replicas from each side's attach; items from the prefill's table at its lend.
    for pool in pools.values():
        pool.reset()
        for line in pool.lines:
            pool.advance(line)
            fields = line.get("fields") or {}
            side = (pool.host, fields.get("o"))
            if fields.get("k") == "attach":
                if side in by_prefill:
                    by_prefill[side].rp = pool.replica(fields["o"], fields["g"])
                if side in by_decode:
                    by_decode[side].rd = pool.replica(fields["o"], fields["g"])
            for name, value in line.get("lends", {}).items():
                request = by_prefill.get((pool.host, name))
                if value is None or request is None or request.items:
                    continue
                table = pool.table(name)
                keys = pool.device_keys()
                for class_, at, count in request.tables:
                    for position in range(at, at + count):
                        entry = table.get((class_, position))
                        if entry is None:
                            continue
                        private, block = entry
                        if class_ == 0 and not private and block in keys:
                            # A full page is named by its position, as every request's
                            # page at that position is one item of the model (`Full[q]`
                            # the positions a request has, `Prefix[q][p]` its key): the
                            # model's functions over items then grow with a prompt's
                            # length, not with the run's requests.
                            item = f"p{position}"
                            request.full.append(item)
                            request.prefix[item] = keys[block]
                        else:
                            item = TAIL if class_ == 0 else STATE
                        request.items.append(item)
                        request.places[(class_, position)] = item
    return found, by_prefill, by_decode


# ---------------------------------------------------------------------------
# The states.

class Composer:
    """The model's states, one per step, from the pools' views."""

    def __init__(self, pools, requests, by_prefill, by_decode, roles):
        self.pools = pools
        self.requests = requests
        self.by_prefill = by_prefill
        self.by_decode = by_decode
        self.roles = roles
        replicas = {r.rp for r in requests.values()} | {r.rd for r in requests.values()}
        self.role = {r: roles.get(r, "mixed") for r in replicas}
        self.switches = 0
        self.pagekeys = {prefix for request in requests.values() for prefix in request.prefix.values()}
        names = list(requests)
        self.phase = {q: "new" for q in names}
        self.pstate = {q: "none" for q in names}
        self.rp, self.rd = {}, {}
        self.pf = {q: {} for q in names}
        self.df = {q: {} for q in names}
        self.via = {q: {} for q in names}
        self.fill = {q: {} for q in names}
        self.content = {}
        self.hcontent = {}
        self.dir = {}
        # Host copies stored from a page no request of the model held, by slot: outside it.
        self.outside = {}
        self.moves = set()
        self.nmoves = 0
        self.lease = collections.defaultdict(set)
        self.xfers = set()
        # The requests whose continuation left before it decoded (`abort`).
        self.gone = set()
        self.misread = set()
        self.observed = self.observe()
        self.steps = []         # (label, action, state)
        self.frames, self.slots = set(), set()
        self.step("init", None)

    # -- The observed variables.
    def observe(self):
        fkey, owner, pins, hkey = {}, {}, collections.defaultdict(set), {}
        hidden, mine = set(), {}
        for request in self.requests.values():
            if self.phase[request.name] == "routed" and self.pstate[request.name] == "none":
                host, name = request.prefill
                # Its new blocks, not the cached pages it pins, which the model holds already.
                for _, block in (self.pools[host].table(name) or {}).values():
                    if f"{host}/{block}" not in getattr(self, "observed", {}).get("fkey", {}):
                        hidden.add(f"{host}/{block}")
        hidden_keys = set()
        known = {f for pages in self.pf.values() for f in pages.values()}
        known |= {f for pages in self.df.values() for f in pages.values()}
        for host, pool in self.pools.items():
            for block, hexkey in pool.device_keys().items():
                frame = f"{host}/{block}"
                # A page a request of the model computed or decoded; a key another owner
                # cached (a request one replica served whole, a migrated one) is the model's
                # once a request of it takes the block, by its `Compute`.
                if hexkey in self.pagekeys and frame not in hidden and frame in known:
                    fkey[frame] = key(hexkey)
                elif frame in hidden:
                    hidden_keys.add(hexkey)
        for host, pool in self.pools.items():
            # A host copy of a page being computed is the model's once the page is: its
            # store is a demotion of the computed page (`StartMove`, `FinishMove`).
            for block, hexkey in pool.host_keys().items():
                slot = f"{host}/{block}"
                if hexkey in self.pagekeys and hexkey not in hidden_keys \
                        and self.outside.get(slot) != hexkey:
                    hkey[slot] = key(hexkey)
        for request in self.requests.values():
            q = request.name
            sides = []
            if self.pstate[q] == "computed":
                sides.append(request.prefill)
            if self.df[q]:
                sides.append(request.decode)
            for host, name in sides:
                pool = self.pools[host]
                decoding = (host, name) == request.decode and self.phase[q] in ("handoff", "decode")
                is_decode = (host, name) == request.decode
                for place, (private, block) in (pool.table(name) or {}).items():
                    item = request.item(place)
                    if item is None or (is_decode and item == STATE):
                        continue
                    frame = f"{host}/{block}"
                    if decoding and not private:
                        # A decode commits its delivered pages before it ends (`imported`); to
                        # the model they stay its private pages until its `Finish` publishes
                        # them, which another request's pin of one contradicts.
                        mine[frame] = q
                    # An unkeyed item is its request's private page to the model, though the
                    # pool may hold it shared: the tail once its page filled with generated
                    # tokens and was committed, a hybrid model's state snapshot, committed
                    # under the key of its boundary in the state class.
                    if private or (item in (TAIL, STATE) and frame not in fkey):
                        owner[frame] = q
                    else:
                        pins[frame].add(q)
                if is_decode:
                    importing = pool.import_of(name)
                    for class_, position, write, _ in (importing or {}).get("c", []):
                        if request.item((class_, position)) not in (None, STATE):
                            owner[f"{host}/{write}"] = q
                    # A hybrid model's state reaches the decode's slot, its live state: the
                    # import's snapshot block is a step on the way, which the decode releases
                    # once it computed the tail's tokens from it.
                    if STATE in self.df[q] and pool.parts["owners"].get(name):
                        owner[self.df[q][STATE]] = q
        for frame, q in mine.items():
            if pins.get(frame, set()) <= {q}:
                fkey.pop(frame, None)
                pins.pop(frame, None)
                owner[frame] = q
        return {"fkey": fkey, "owner": owner, "pins": {f: frozenset(p) for f, p in pins.items()},
                "hkey": hkey}

    # -- Steps.
    def step(self, label, action, frames=None):
        """One state: the ghost variables as they stand, and the observed ones, all of them
        (`frames` None) or only those of `frames`, as the pools state them now."""
        now = self.observe()
        if frames is None:
            self.observed = now
        else:
            for part in ("fkey", "owner", "pins"):
                for frame in frames:
                    if frame in now[part]:
                        self.observed[part][frame] = now[part][frame]
                    else:
                        self.observed[part].pop(frame, None)
        for part in ("fkey", "owner", "pins"):
            self.frames.update(self.observed[part])
        self.slots.update(self.observed["hkey"])
        for request in self.pf.values():
            self.frames.update(f for f in request.values())
        for request in self.df.values():
            self.frames.update(f for f in request.values())
        state = {
            "fkey": dict(self.observed["fkey"]),
            "owner": dict(self.observed["owner"]),
            "pins": dict(self.observed["pins"]),
            "hkey": dict(self.observed["hkey"]),
            "content": dict(self.content),
            "hcontent": dict(self.hcontent),
            "dir": dict(self.dir),
            "role": dict(self.role),
            "switches": self.switches,
            "moves": frozenset(self.moves),
            "nmoves": self.nmoves,
            "lease": {f: frozenset(qs) for f, qs in self.lease.items() if qs},
            "phase": dict(self.phase),
            "pstate": dict(self.pstate),
            "rp": dict(self.rp),
            "rd": dict(self.rd),
            "pf": {q: dict(v) for q, v in self.pf.items()},
            "df": {q: dict(v) for q, v in self.df.items()},
            "via": {q: dict(v) for q, v in self.via.items()},
            "fill": {q: dict(v) for q, v in self.fill.items()},
            "xfers": frozenset(self.xfers),
            "misread": frozenset(self.misread),
        }
        if self.steps and self.steps[-1][2] == state:
            return
        self.steps.append((label, action, state))

    def want(self, request, item):
        if item in request.prefix:
            return content(s=SEED, p=request.prefix[item])
        return content(s=SEED, q=request.name, u=item)

    def holds(self, frame, value):
        return self.content.get(frame, ZERO) == value

    # -- One line of one host's view.
    def advance(self, host, line):
        pool = self.pools[host]
        before_keys = {f"{host}/{block}": hexkey for block, hexkey in pool.device_keys().items()}
        pool.advance(line)
        label = f"{host}:{line['n']} {line['input']}"
        fields = line.get("fields") or {}
        side = (host, fields.get("o"))

        # A request's key leaves a frame: an eviction, its own step, first.
        after_keys = {f"{host}/{block}": hexkey for block, hexkey in pool.device_keys().items()}
        for frame, hexkey in sorted(before_keys.items()):
            if after_keys.get(frame) != hexkey and self.observed["fkey"].get(frame) == key(hexkey):
                self.step(f"{label} (evict)", ("EvictFrame", frame), {frame})

        if line["input"] == "report":
            # The node's report states its pool as it stands: its cached pages, device and host.
            entries = {Rec(tier="device", k=k, at=f) for f, k in self.observed["fkey"].items()
                       if f.startswith(host + "/")}
            entries |= {Rec(tier="host", k=k, at=h) for h, k in self.observed["hkey"].items()
                        if h.startswith(host + "/")}
            self.dir[host] = frozenset(entries)
            self.step(f"{label} (report)", ("Report", host), set())
        if fields.get("k") == "attach" and side in self.by_prefill:
            self.route(self.by_prefill[side], label)
        for name, value in line.get("lends", {}).items():
            request = self.by_prefill.get((host, name))
            if value is not None and request is not None:
                self.compute(request, pool, name, label)
        if fields.get("k") == "import" and side in self.by_decode:
            self.import_taken(self.by_decode[side], pool, fields["o"], label)
        if line["input"].startswith("ended"):
            self.import_ended(pool, line, label)
        for name, value in line.get("lends", {}).items():
            request = self.by_prefill.get((host, name))
            if value is None and request is not None and self.pstate[request.name] == "computed":
                self.release(request, label)
        for name, value in line.get("owners", {}).items():
            request = self.by_decode.get((host, name))
            if value is None and request is not None and self.phase[request.name] == "decode":
                self.finish(request, label)
            elif value is None and request is not None and self.phase[request.name] in ("routed", "handoff"):
                # The continuation left before it decoded (a drain migrated it): the request
                # ends as the model's `Abort`, once no copy writes its pages, since an
                # import's task keeps its blocks until it ends (R9).
                self.gone.add(request.name)
                if not any(t.get("q") == request.name for t in self.xfers):
                    self.abort(request, label)
        self.host_copies(label)
        # What else the pools state now: one more transition, if anything changed.
        self.step(label, None)

    def host_copies(self, label):
        """A request's page stored on its node's host tier is a demotion of its device page
        (`StartMove`, then `FinishMove`); a host copy that leaves the tier is evicted
        (`EvictSlot`)."""
        now = self.observe()["hkey"]
        before = self.observed["hkey"]
        for slot in sorted(before):
            if now.get(slot) != before[slot]:
                del self.observed["hkey"][slot]
                self.step(f"{label} (evict host {slot})", ("EvictSlot", slot), set())
        for slot in sorted(now):
            if before.get(slot) == now[slot]:
                continue
            node = slot.split("/")[0]
            sources = sorted(f for f, k in self.observed["fkey"].items()
                             if k == now[slot] and f.startswith(node + "/"))
            if not sources:
                # A store of a page no request of the model holds stays outside it.
                self.outside[slot] = dict(now[slot])["p"]
                continue
            source = sources[0]
            move = Rec(src=source or NONE, **{"from": "device"}, dst=slot, to="host", k=now[slot],
                       l="l1", held=True)
            self.moves.add(move)
            self.nmoves += 1
            self.step(f"{label} (store {slot})", ("StartMove",), set())
            self.moves.discard(move)
            self.hcontent[slot] = self.content.get(source, ZERO)
            self.observed["hkey"][slot] = now[slot]
            self.step(f"{label} (stored {slot})", ("FinishMove", slot), set())

    def route(self, request, label):
        q = request.name
        if self.phase[q] != "new":
            return
        # A role switch takes effect at its replica's next step, which no pool records: it is
        # the model's step before the first route that needs it (E1).
        for replica, wanted, takes in ((request.rp, "prefill", ("prefill", "mixed")),
                                       (request.rd, "decode", ("decode", "mixed"))):
            if self.role[replica] not in takes:
                self.role[replica] = wanted
                self.switches += 1
                self.step(f"{label} (role {replica} {wanted})", ("RoleSwitch", replica, wanted), set())
        self.phase[q] = "routed"
        self.rp[q], self.rd[q] = request.rp, request.rd
        self.step(f"{label} (route)", ("Route", q), set())

    def compute(self, request, pool, name, label):
        q = request.name
        if self.pstate[q] != "none" or self.phase[q] != "routed":
            return
        table = pool.table(name) or {}
        cached = {frame for frame, value in self.observed["fkey"].items() if value != NOKEY}
        reused = set()
        for place, (_, block) in sorted(table.items()):
            item = request.item(place)
            if item is None:
                continue
            frame = f"{pool.host}/{block}"
            self.pf[q][item] = frame
            want = self.want(request, item)
            if item in request.prefix and frame in cached:
                reused.add(frame)
                if not self.holds(frame, want):
                    self.misread.add(Rec(q=q, i=item, at="prefill"))
            else:
                self.content[frame] = want
        self.pstate[q] = "computed"
        self.step(f"{label} (compute)", ("Compute", q), set(self.pf[q].values()) | self.prefill_blocks(request))

    def prefill_blocks(self, request):
        host, name = request.prefill
        return {f"{host}/{block}" for _, block in (self.pools[host].table(name) or {}).values()}

    def import_taken(self, request, pool, name, label):
        q = request.name
        importing = pool.import_of(name)
        if importing is None or self.phase[q] != "routed":
            return
        writes = {}
        for class_, position, write, _ in importing["c"]:
            item = request.item((class_, position))
            if item == STATE:
                writes[item] = f"{pool.host}/slot:{name}"
            elif item is not None:
                writes[item] = f"{pool.host}/{write}"
        for item in request.items:
            if item in writes:
                self.df[q][item] = writes[item]
                self.fill[q][item] = "wait"
                self.via[q][item] = NONE
        self.step(f"{label} (reserve)", ("Reserve", q), set(writes.values()))
        way = "push" if request.push else "read"
        for item in request.items:
            if self.fill[q].get(item) == "wait":
                self.via[q][item] = way
                if way == "read":
                    self.lease[self.pf[q][item]].add(q)
        self.phase[q] = "handoff"
        self.step(f"{label} (choose)", ("Choose", q), set())
        for item in request.items:
            if self.fill[q].get(item) != "wait":
                continue
            self.fill[q][item] = "moving"
            self.xfers.add(self.copy(way, request, item, self.pf[q][item]))
            self.step(f"{label} (start {item})", ("Start" + way.capitalize(), q, item), set())
        self.reads = getattr(self, "reads", {})
        for class_, position, write, reads in importing["c"]:
            item = request.item((class_, position))
            if item is not None:
                self.reads[(q, item)] = f"{pool.host}/{reads[0]}" if reads else None

    def copy(self, kind, request, item, source, left=(1,)):
        return Rec(kind=kind, q=request.name, i=item, src=source, dst=self.df[request.name][item],
                   k=NOKEY, l=NONE, held=kind == "push", left=frozenset(left))

    def import_ended(self, pool, line, label):
        ok = "ok=1" in line["input"]
        for request in self.requests.values():
            q = request.name
            if request.decode[0] != pool.host or self.phase[q] != "handoff":
                continue
            if pool.import_of(request.decode[1]) is not None:
                continue
            moving = [t for t in sorted(self.xfers) if t.get("q") == q]
            if not moving:
                continue
            for t in moving:
                item = t.get("i")
                if ok:
                    # The copy read the block the import's task read: its content arrives.
                    source = self.reads.get((q, item)) or t.get("src")
                    self.content[t.get("dst")] = self.content.get(source, ZERO)
                    self.xfers.discard(t)
                    spanned = Rec(**{**dict(t), "left": frozenset()})
                    self.xfers.add(spanned)
                    self.step(f"{label} (span {item})", ("Span", q, item), set())
                    self.xfers.discard(spanned)
                    if t.get("kind") == "push":
                        self.fill[q][item] = "ok"
                        self.step(f"{label} (finish {item})", ("FinishPush", q, item), set())
                    else:
                        kept = q in self.lease[t.get("src")]
                        self.fill[q][item] = "ok" if kept else "miss"
                        self.lease[t.get("src")].discard(q)
                        self.step(f"{label} (ack {item})", ("Ack", q, item), set())
                else:
                    self.xfers.discard(t)
                    self.fill[q][item] = "miss"
                    if t.get("kind") == "read":
                        self.lease[t.get("src")].discard(q)
                    self.step(f"{label} (fail {item})", ("Fail", q, item), set())
            for item in request.items:
                if self.fill[q].get(item) == "miss":
                    self.content[self.df[q][item]] = self.want(request, item)
                    self.fill[q][item] = "redone"
                    self.step(f"{label} (recompute {item})", ("Recompute", q, item), set())
            if q in self.gone:
                self.abort(request, label)
                continue
            if all(self.fill[q].get(item) in ("ok", "redone") for item in request.items):
                for item in request.items:
                    if not self.holds(self.df[q][item], self.want(request, item)):
                        self.misread.add(Rec(q=q, i=item, at="decode"))
                self.phase[q] = "decode"
                self.step(f"{label} (decode)", ("Decode", q), set())

    def release(self, request, label):
        q = request.name
        self.pstate[q] = "released"
        self.step(f"{label} (release)", ("Release", q), self.prefill_frames(request))

    def prefill_frames(self, request):
        return set(self.pf[request.name].values()) | {
            f for f in self.observed["owner"] if self.observed["owner"][f] == request.name
            and f.startswith(request.prefill[0] + "/")} | {
            f for f, qs in self.observed["pins"].items() if request.name in qs}

    def finish(self, request, label):
        q = request.name
        self.phase[q] = "done"
        self.step(f"{label} (finish)", ("Finish", q), None)

    def abort(self, request, label):
        q = request.name
        self.phase[q] = "done"
        self.step(f"{label} (abort)", ("Abort", q), None)

    def window_count(self):
        """Number of recorded state transitions."""
        return len(self.steps) - 1

    def step_at(self, index):
        """Recorded `(label, action, state)` tuple at `index`."""
        return self.steps[index]

    def step_label(self, index):
        """Log label for the step at `index`."""
        return self.steps[index][0]

    def write_steps(self, path):
        """Writes each step index, label, and action to `path`."""
        with path.open("w") as written:
            for index, (label, action, _) in enumerate(self.steps):
                written.write(f"{index} {label} -> {action_text(action) if index else ''}\n")

    def action_counts(self, real_transitions):
        """Counts actions across the `real_transitions` observed transitions."""
        return collections.Counter(
            action[0] if action else "other"
            for _, action, _ in self.steps[1:real_transitions + 1]
        )

    def stale_directory_states(self, count):
        """Counts states among the first `count` where any node's directory lags its pages."""
        stale = 0
        for _, _, state in self.steps[:count]:
            for node in {f.split("/")[0] for f in state["fkey"]} | set(state["dir"]):
                entries = {
                    Rec(tier="device", k=k, at=f)
                    for f, k in state["fkey"].items()
                    if f.startswith(node + "/")
                }
                entries |= {
                    Rec(tier="host", k=k, at=h)
                    for h, k in state["hkey"].items()
                    if h.startswith(node + "/")
                }
                if state["dir"].get(node, frozenset()) != entries:
                    stale += 1
                    break
        return stale

    def forge_push(self):
        """Appends a transition made by hand that the model forbids: the run's first push, its
        destination written with another request's content. Returns its window."""
        found = next(
            (
                (index, action)
                for index, (_, action, _) in enumerate(self.steps)
                if action and action[0] == "FinishPush"
            ),
            None,
        )
        if found is None:
            raise SystemExit("FAIL  the run has no push to forge")
        index, action = found
        q, item = action[1], action[2]
        before = self.steps[index - 2]          # the state before the push's span
        span_label, span_action, spanned = self.steps[index - 1]
        wrong = dict(spanned)
        wrong["content"] = dict(spanned["content"])
        frame = spanned["df"][q][item]
        other = next(name for name in self.requests if name != q)
        wrong["content"][frame] = content(s=SEED, q=other, u=TAIL)
        self.steps.append((before[0] + " (copy)", before[1], before[2]))
        self.steps.append((span_label + " (forged)", span_action, wrong))
        return len(self.steps) - 2


# ---------------------------------------------------------------------------
# The check.

VARIABLES = ["content", "fkey", "owner", "pins", "lease", "hkey", "hcontent", "store", "dir", "seen",
             "role", "seed", "switches", "phase", "rp", "rd", "ps", "ds", "pstate", "pf", "df", "via",
             "fill", "xfers", "moves", "nmoves", "misread"]


def full_state(state, composer, constants):
    """A state of every variable of the model, over the run's constants."""
    frames, slots, requests, items = (constants["Frames"], constants["Slots"],
                                      constants["Requests"], constants["Items"])
    keys = constants["Keys"]
    return {
        "content": {f: page_of(state["content"].get(f, ZERO)) for f in frames},
        "fkey": {f: state["fkey"].get(f, NOKEY) for f in frames},
        "owner": {f: state["owner"].get(f, NONE) for f in frames},
        "pins": {f: state["pins"].get(f, frozenset()) for f in frames},
        "lease": {f: state["lease"].get(f, frozenset()) for f in frames},
        "hkey": {h: state["hkey"].get(h, NOKEY) for h in slots},
        "hcontent": {h: page_of(state["hcontent"].get(h, ZERO)) for h in slots},
        "store": {k: {"l1": {1: Rec(c=content(u="absent"), h=frozenset())}} for k in keys},
        "dir": {n: state["dir"].get(n, frozenset()) for n in constants["Nodes"]},
        "seen": frozenset(),
        "role": state["role"],
        "seed": constants["InitialSeed"],
        "switches": state["switches"],
        "phase": state["phase"],
        "rp": {q: state["rp"].get(q, NONE) for q in requests},
        "rd": {q: state["rd"].get(q, NONE) for q in requests},
        "ps": {q: SEED if q in state["rp"] else NONE for q in requests},
        "ds": {q: SEED if q in state["rd"] else NONE for q in requests},
        "pstate": state["pstate"],
        "pf": {q: {i: state["pf"][q].get(i, NONE) for i in items} for q in requests},
        "df": {q: {i: state["df"][q].get(i, NONE) for i in items} for q in requests},
        "via": {q: {i: state["via"][q].get(i, NONE) for i in items} for q in requests},
        "fill": {q: {i: state["fill"][q].get(i, NONE) for i in items} for q in requests},
        "xfers": state["xfers"],
        "moves": state["moves"],
        "nmoves": state["nmoves"],
        "misread": state["misread"],
    }


def constants_of(composer, roles):
    requests = composer.requests
    frames = sorted(composer.frames)
    slots = sorted(composer.slots)
    replicas = sorted({r.rp for r in requests.values()} | {r.rd for r in requests.values()}
                      | {f.rsplit(":", 1)[0].rsplit("/", 1)[0] for f in ()})
    frame_replica = {}
    for request in requests.values():
        for item, frame in [(i, f) for q in (request.name,) for i, f in composer.pf[q].items()]:
            frame_replica[frame] = request.rp
        for item, frame in composer.df[request.name].items():
            frame_replica[frame] = request.rd
    # Every other frame: the replica of the host's group whose region holds it.
    region_replica = {}
    for request in requests.values():
        for frame, replica in list(frame_replica.items()):
            region_replica[frame.rsplit(":", 1)[0]] = replica
    for frame in frames:
        frame_replica.setdefault(frame, region_replica.get(frame.rsplit(":", 1)[0], replicas[0]))
    nodes = sorted({replica.split("/")[0] for replica in replicas} | {s.split("/")[0] for s in slots})
    full = {q: frozenset(r.full) for q, r in requests.items()}
    names = sorted({page for r in requests.values() for page in r.full})
    prefixes = sorted({p for r in requests.values() for p in r.prefix.values()})
    prefix = {}
    for q, r in requests.items():
        prefix[q] = {page: r.prefix.get(page, prefixes[0] if prefixes else "none") for page in names}
    last = {q: (r.full[-1] if r.full else (names[0] if names else "none")) for q, r in requests.items()}
    items = names + [TAIL] + ([STATE] if any(STATE in r.items for r in requests.values()) else [])
    return {
        "Replicas": frozenset(replicas),
        "Nodes": frozenset(nodes),
        "ReplicaNode": {r: r.split("/")[0] for r in replicas},
        "Frames": frames,
        "FrameReplica": {f: frame_replica[f] for f in frames},
        "Slots": slots,
        "SlotNode": {s: s.split("/")[0] for s in slots},
        "Heads": frozenset({"x1"}),
        "Ranks": frozenset({1}),
        "Layouts": frozenset({"l1"}),
        "Part": {"l1": {1: frozenset({"x1"})}},
        "ReplicaLayout": {r: "l1" for r in replicas},
        "SlotLayout": {s: "l1" for s in slots},
        "Requests": sorted(requests),
        "Full": full,
        "Prefix": prefix,
        "Last": last,
        # A hybrid model's run hands each request's state off beside its tail.
        "Unkeyed": frozenset({TAIL} | ({STATE} if any(STATE in r.items for r in requests.values()) else set())),
        "Prefixes": frozenset(prefixes),
        "Seeds": frozenset({SEED}),
        "InitialSeed": {r: SEED for r in replicas},
        "InitialRole": {r: roles.get(r, "mixed") for r in replicas},
        "MaxSwitches": composer.switches,
        "MaxMoves": composer.nmoves,
        "Items": items,
        "Keys": [key(p) for p in prefixes],
    }


def action_text(action):
    """The step a window takes: the action an input names, or any step of the model."""
    if action is None:
        return "Next"
    name, *args = action
    if name in ("Route", "Compute", "Reserve", "Choose", "Decode", "Finish", "Release", "Abort"):
        return f"{name}({tla(args[0])})"
    if name in ("StartPush", "StartRead", "Recompute"):
        return f"{name}({tla(args[0])}, {tla(args[1])})"
    if name in ("Span", "FinishPush", "Ack", "Fail", "FinishGet"):
        q, item = args
        step = f"{name}(t, 1)" if name == "Span" else f"{name}(t)"
        return f"\\E t \\in xfers : t.q = {tla(q)} /\\ t.i = {tla(item)} /\\ {step}"
    if name == "EvictFrame":
        return f"EvictFrame({tla(args[0])})"
    if name == "EvictSlot":
        return f"EvictSlot({tla(args[0])})"
    if name == "RoleSwitch":
        return f"RoleSwitch({tla(args[0])}, {tla(args[1])})"
    if name == "Report":
        return f"Report({tla(args[0])})"
    if name == "StartMove":
        return "StartMove"
    if name == "FinishMove":
        return f"\\E m \\in moves : m.dst = {tla(args[0])} /\\ FinishMove(m)"
    return "Next"


#: The windows one TLC run checks: the states a run's module states grow with them.
BATCH = 400


def write_check(out, composer, constants, windows):
    """The modules and configurations whose TLC runs check every window, `BATCH` a run:
    `out/batch-<n>/PlaneTrace.tla` and `.cfg`. Returns the batches' directories."""
    constant_lines = []
    for name, value in constants.items():
        if name in ("Items", "Keys"):
            continue
        if isinstance(value, list):
            value = frozenset(value)
        constant_lines.append(f"Const{name} == {tla(value)}")
    cfg = ["INIT TraceInit", "NEXT TraceNext", "CONSTANTS"]
    cfg += [f"    {line.split(' ==')[0][len('Const'):]} <- {line.split(' ==')[0]}" for line in constant_lines]
    cfg += ["    Assignments <- TraceAssignments", "    Pinned <- TracePinned", "    Hazards = {}",
            "CONSTRAINT First", "INVARIANTS",
            "    TypeOK Faithful Filled Integrity Reserved LeaseHeld Holding UnkeyedPushed OneKey Resharded",
            "CHECK_DEADLOCK FALSE"]

    batches = []
    for number, first in enumerate(range(0, len(windows), BATCH)):
        batch = windows[first:first + BATCH]
        indices = sorted({i for w in batch for i in (w, w + 1)})
        # The assignments the batch's states hold: every request's prefill and decode pages,
        # each item without one given any frame (`Compute` and `Reserve` read only the items
        # they write).
        witnesses = set()
        for index in indices:
            _, _, step_state = composer.step_at(index)
            for part in ("pf", "df"):
                for assigned in step_state[part].values():
                    if assigned:
                        filler = next(iter(assigned.values()))
                        witnesses.add(tla({i: assigned.get(i, filler) for i in constants["Items"]}))
        # The held items each of the batch's reservations pinned: those its next state reads
        # through a hit. Any other request's reservation may pin any of its held items.
        pinned = {}
        for index in batch:
            _, action, after = composer.step_at(index + 1)
            if action and action[0] == "Reserve":
                q = action[1]
                pinned[q] = frozenset(i for i, way in after["via"].get(q, {}).items() if way == "hit")
        lines = ["---------------------------- MODULE PlaneTrace ----------------------------",
                 "(* Windows of a serving run's trace (scripts/trace.py): each starts from a *)",
                 "(* recorded state and must reach the next by the step it names.           *)",
                 "EXTENDS PlaneSafety, TLC", ""]
        lines += constant_lines
        lines += ["", "VARIABLE w", ""]
        for index in indices:
            _, _, step_state = composer.step_at(index)
            lines.append(f"S{index} == {tla(Rec(**full_state(step_state, composer, constants)))}")
        lines.append("(* The run's states, by their number.                                   *)")
        lines.append("States == " + " @@ ".join(f"({index} :> S{index})" for index in indices))
        lines.append(f"Windows == {tla(frozenset(batch))}")
        lines.append("Is(s) == " + " /\\ ".join(f"{name} = s.{name}" for name in VARIABLES))
        lines.append("Becomes(s) == " + " /\\ ".join(f"{name}' = s.{name}" for name in VARIABLES))
        lines.append("(* The variables a step leaves other than its window's next state has.    *)")
        lines.append("Differs(s) == " + " \\cup ".join(
            f"(IF {name}' = s.{name} THEN {{}} ELSE {{\"{name}\"}})" for name in VARIABLES))
        lines.append("(* Window i goes from state i to state i + 1.                           *)")
        lines.append("TraceInit == \\E i \\in Windows : w = i /\\ Is(States[i])")
        lines.append("Step(i) ==")
        for index in batch:
            # Window i goes from state i to state i + 1, by the step that made the latter.
            _, action, _ = composer.step_at(index + 1)
            lines.append(f"    IF i = {index} THEN {action_text(action)} ELSE")
        lines.append("    FALSE")
        lines.append("(* A step that reaches its window's next state is printed: the windows    *)")
        lines.append("(* printed are the transitions that are steps of the model.               *)")
        lines.append("TraceNext ==")
        lines.append("    /\\ UNCHANGED w")
        lines.append("    /\\ Step(w)")
        lines.append("    /\\ IF Becomes(States[w + 1]) THEN PrintT(<<\"reached\", w>>)")
        lines.append("       ELSE PrintT(<<\"differs\", w, Differs(States[w + 1])>>)")
        lines.append("(* The windows stop after one step.                                     *)")
        lines.append("First == \\E i \\in Windows : Is(States[i])")
        lines.append("TraceAssignments == {" + ", ".join(sorted(witnesses)) + "}")
        lines.append(f"TracePins == {tla(pinned) if pinned else '<<>>'}")
        lines.append("TracePinned(q, held) == IF q \\in DOMAIN TracePins THEN {TracePins[q]} ELSE SUBSET held")
        lines.append("=" * 77)
        directory = out / f"batch-{number}"
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "PlaneTrace.tla").write_text("\n".join(lines) + "\n")
        (directory / "PlaneTrace.cfg").write_text("\n".join(cfg) + "\n")
        batches.append(directory)
    return batches


def run_tlc(directory, workers):
    """One batch's TLC run; its output."""
    log = directory / "tlc.log"
    command = [_tool_paths.find_java(), "-XX:+UseParallelGC", f"-Xmx{os.environ.get('TLC_HEAP', '16g')}",
               f"-DTLA-Library={MODEL / 'model'}:{MODEL / 'properties'}:{MODEL / 'proof'}",
               "-cp", str(TOOLS / "tla2tools.jar"), "tlc2.TLC", "-workers", str(workers), "-continue",
               "-noGenerateSpecTE", "-metadir", str(directory / "states"), "-config", "PlaneTrace.cfg",
               "PlaneTrace.tla"]
    with log.open("w") as written:
        subprocess.run(command, cwd=directory, stdout=written, stderr=subprocess.STDOUT, check=False)
    subprocess.run(["rm", "-rf", str(directory / "states")], check=False)
    return log.read_text()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("out")
    parser.add_argument("hosts", nargs="+")
    parser.add_argument("--deployment")
    parser.add_argument("--role", action="append", default=[])
    parser.add_argument("--forge", action="store_true")
    parser.add_argument("--endpoint", action="append", default=[],
                        help="ADDRESS=HOST: the host of a Storage Server's endpoint address")
    parser.add_argument("--jobs", type=int, default=32)
    args = parser.parse_args()

    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    pools = {}
    for spec in args.hosts:
        host, views = spec.split("=", 1)
        pools[host] = Pool(host, load(views, args.deployment))
    roles = dict(spec.split("=", 1) for spec in args.role)
    requests, by_prefill, by_decode = requests_of(pools, dict(spec.split("=", 1) for spec in args.endpoint))
    if not requests:
        raise SystemExit("FAIL  the run hands no request off")
    for pool in pools.values():
        pool.reset()
    composer = Composer(pools, requests, by_prefill, by_decode, roles)
    unknown = sorted(set(roles) - set(composer.role))
    if unknown:
        raise SystemExit(f"FAIL  no replica of the run is named {', '.join(unknown)}")
    for host, line in timeline(pools):
        composer.advance(host, line)

    constants = constants_of(composer, roles)
    windows = list(range(composer.window_count()))
    forged = None
    if args.forge:
        forged = composer.forge_push()
        windows.append(forged)
    composer.write_steps(out / "steps.txt")
    batches = write_check(out, composer, constants, windows)
    # The batches' TLC runs, a few side by side, the workers shared among them: a batch's
    # windows are independent initial states, which TLC's workers take in parallel.
    runs = max(1, min(len(batches), args.jobs // 16))
    workers = max(4, args.jobs // runs)
    with ThreadPoolExecutor(max_workers=runs) as pool:
        output = "\n".join(pool.map(lambda batch: run_tlc(batch, workers), batches))
    reached = {int(match) for match in re.findall(r'<<"reached", (\d+)>>', output)}
    errors = [line for line in output.splitlines() if line.startswith("Error:")]
    missing = [index for index in windows if index not in reached and index != forged]
    real = len(windows) - (forged is not None)
    actions = composer.action_counts(real)
    counted = ", ".join(f"{count} {name}" for name, count in sorted(actions.items()) if count)
    summary = f"{len(requests)} requests, {real} transitions ({counted})"
    # How stale the directory ran: the states in which some node's entries differ from its pages.
    stale = composer.stale_directory_states(real + 1)
    summary += f"; the directory differs from its nodes' pages in {stale} of {real + 1} states"
    if forged is not None:
        if forged in reached:
            print(f"FAIL  {summary}; the forged transition is a step of the model")
            return 1
        summary += "; the forged transition (a push that wrote another request's content) is reported"
    if missing or errors:
        first = missing[0] if missing else None
        detail = composer.step_label(first + 1) if first is not None else errors[0]
        differs = sorted(set(re.findall(rf'<<"differs", {first}, ([^>]*)>>', output)))
        (out / "failure.txt").write_text(f"transition {first} -> {first + 1 if first is not None else ''}: {detail}\n"
                                         + "".join(f"a step of it differs from the next state in {d}\n" for d in differs)
                                         + "\n".join(errors[:20]) + "\n")
        print(f"FAIL  {summary}; {len(missing)} not a step of the model, the first: {detail}")
        return 1
    print(f"ok    {summary}: every transition a step of the model, every state within its invariants")
    return 0


if __name__ == "__main__":
    sys.exit(main())
