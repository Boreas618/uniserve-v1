# ruff: noqa: E501
"""TLA+ and Rust state parsing, value views, and invariant checks for `DeviceStorage`."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

# ---------------------------------------------------------------------------
# Values: TLA+ values as TLC prints them, and Rust values as `Debug` prints them.
# ---------------------------------------------------------------------------


def conv(v: Any) -> Any:
    """A parsed TLC value made hashable.

    Tuples for sequences and tuples, frozensets for sets, dicts for functions (keys
    converted) and records.
    """
    if isinstance(v, list):
        return tuple(conv(x) for x in v)
    if isinstance(v, dict):
        if "$set" in v:
            return frozenset(conv(x) for x in v["$set"])
        if "$fn" in v:
            return {conv(k): conv(x) for k, x in v["$fn"]}
        return {k: conv(x) for k, x in v.items()}
    return v


def fn(v: Any) -> dict[Any, Any]:
    """A TLA+ function as a dict: TLC prints a function on `1..n` as a sequence."""
    if isinstance(v, dict):
        return v
    if isinstance(v, tuple):
        return {i + 1: x for i, x in enumerate(v)}
    raise TypeError(f"not a function: {v!r}")


DEBUG_TOKEN = re.compile(
    r"\s*(?:(?P<num>\d+)|(?P<ident>[A-Za-z_][A-Za-z0-9_]*)|(?P<str>\"(?:\\.|[^\"\\])*\")|(?P<punct>[{}()\[\],:]))"
)


def parse_debug(text: str) -> Any:
    """Parse a value Rust's derived `Debug` printed.

    A struct is a dict with its name under `$`; a tuple struct or variant with fields is
    a dict with its fields as a list under `_`; a unit variant (and `None`) is its name;
    a tuple is a tuple, a `Vec` a list. A `Key` is the string `K<hex>`.
    """
    text = re.sub(r"Key\(([0-9a-f]{64})\)", r"K\1", text)
    toks: list[tuple[str, str]] = []
    pos = 0
    while pos < len(text):
        m = DEBUG_TOKEN.match(text, pos)
        if m is None:
            if text[pos:].strip() == "":
                break
            raise ValueError(
                f"unexpected Debug text at {pos}: {text[pos : pos + 40]!r}"
            )
        kind = m.lastgroup
        assert kind is not None
        toks.append((kind, m.group(kind)))
        pos = m.end()
    i = 0

    def peek(v: str) -> bool:
        return i < len(toks) and toks[i] == ("punct", v)

    def eat(v: str) -> None:
        nonlocal i
        if not peek(v):
            raise ValueError(f"expected {v!r} at token {i}: {toks[i : i + 6]}")
        i += 1

    def seq(close: str) -> list[Any]:
        out: list[Any] = []
        while not peek(close):
            out.append(value())
            if peek(","):
                eat(",")
        eat(close)
        return out

    def value() -> Any:
        nonlocal i
        kind, tok = toks[i]
        i += 1
        if kind == "num":
            return int(tok)
        if kind == "str":
            return tok[1:-1]
        if kind == "punct":
            if tok == "(":
                return tuple(seq(")"))
            if tok == "[":
                return seq("]")
            raise ValueError(f"unexpected {tok!r} at token {i - 1}")
        if tok in ("true", "false"):
            return tok == "true"
        if peek("{"):
            eat("{")
            rec: dict[str, Any] = {"$": tok}
            while not peek("}"):
                field = toks[i][1]
                i += 1
                eat(":")
                rec[field] = value()
                if peek(","):
                    eat(",")
            eat("}")
            return rec
        if peek("("):
            eat("(")
            return {"$": tok, "_": seq(")")}
        return tok

    return value()


def opt(v: Any) -> Any:
    """An `Option` as `Debug` printed it: `None` or the value of `Some`."""
    if v == "None":
        return None
    assert isinstance(v, dict) and v["$"] == "Some", v
    return v["_"][0]


class DivergenceError(Exception):
    """The machine and the model disagree at a step."""


# ---------------------------------------------------------------------------
# Symbols: the model's constants and the machine's numbers for them.
# ---------------------------------------------------------------------------

SHOT = {
    "none": "None",
    "killing": "Killing",
    "done": "Done",
    "failed": "Failed",
}
LIFECYCLE = {
    "launched": "Launched",
    "connected": "Connected",
    "closed": "Closed",
}
ACCESS = {"ro": "Shared", "x": "Private"}


def numbered(names: Any, first: int = 1) -> dict[Any, int]:
    return {n: i for i, n in enumerate(sorted(names), start=first)}


# The machine's item outside its deployment's quota, on the device alone: the
# sanitizer's (`SANITIZER_ITEM` of `core/src/device_storage`).
SANITIZER_ITEM = 4


def item_numbers(items: Any, outside: Any) -> dict[Any, int]:
    """The machine's item of each model item.

    The outside item is the shadow sandbox's; the others are numbered from 1 past it, so
    that the machine counts an item outside its quota exactly when the model does.
    """
    outside = set(outside)
    if len(outside) > 1:
        raise ValueError(
            f"more than one item outside the quota: {sorted(outside)}"
        )
    numbers = dict.fromkeys(outside, SANITIZER_ITEM)
    free = (n for n in range(1, len(items) + 2) if n != SANITIZER_ITEM)
    for i in sorted(set(items) - outside):
        numbers[i] = next(free)
    return numbers


@dataclass(frozen=True)
class Symbols:
    """The constants of a configuration, numbered for the machine.

    As `Sim_<cfg>` printed them: deployments, heads, processes, scopes, keys, locations
    (GPUs first) and items from 1 (the item outside the quota the shadow sandbox's,
    `item_numbers`), claimants from 0; epochs and generations are numbers already.
    """

    dep: dict[Any, int]
    head: dict[Any, int]
    head_of: dict[Any, Any]
    head_dep: dict[Any, int]
    head_dep_by_id: dict[int, int]
    epochs: list[Any]
    proc: dict[Any, int]
    scope: dict[Any, int]
    proc_of: dict[Any, Any]
    claimant: dict[Any, int]
    key: dict[Any, int]
    key_access: dict[Any, Any]
    offset: dict[Any, Any]
    loc: dict[Any, int]
    gpus: frozenset[Any]
    item: dict[Any, int]
    outside: frozenset[Any]
    tasks: list[Any]
    chunks: Any
    env: Any
    identity: dict[Any, tuple[int, int, int]]


def symbols_of(meta: dict[str, Any]) -> Symbols:
    """Build the immutable numbered symbol table from `Sim_<cfg>` metadata."""
    dep = numbered(meta["deployments"])
    head_of = fn(meta["heads"])
    head = numbered(head_of)
    head_dep = {h: dep[d] for h, d in head_of.items()}
    head_dep_by_id = {head[h]: d for h, d in head_dep.items()}
    proc_of = fn(meta["procs"])
    proc = numbered(proc_of)
    scope = numbered(meta["scopes"])
    key_access = fn(meta["keys"])
    gpus = sorted(meta["gpus"])
    loc = {
        g: i
        for i, g in enumerate(
            gpus + sorted(set(meta["locs"]) - set(gpus)), start=1
        )
    }
    return Symbols(
        dep=dep,
        head=head,
        head_of=head_of,
        head_dep=head_dep,
        head_dep_by_id=head_dep_by_id,
        epochs=sorted(meta["epochs"]),
        proc=proc,
        scope=scope,
        proc_of=proc_of,
        claimant=numbered(meta["claimants"], first=0),
        key=numbered(key_access),
        key_access=key_access,
        offset=fn(meta["offsets"]),
        loc=loc,
        gpus=frozenset(meta["gpus"]),
        item=item_numbers(meta["items"], meta["outside"]),
        outside=frozenset(meta["outside"]),
        tasks=sorted(meta["tasks"]),
        chunks=meta["chunks"],
        env=meta["env"],
        identity={
            p: (dep[r["d"]], scope[r["s"]], r["gen"])
            for p, r in proc_of.items()
        },
    )


def claim_secret(d: int, claim: int) -> int:
    """The token the replay draws for claim `claim` of deployment `d`."""
    return d * 1_000_000 + claim if claim > 0 else 0


def retainer_id(sym: Symbols, r: tuple[Any, Any, int]) -> tuple[int, int, int]:
    """Translate a TLA+ retainer triple `(dep, scope, epoch)` to machine ids."""
    return (sym.dep[r[0]], sym.scope[r[1]], r[2])


@dataclass(frozen=True)
class Tla:
    """One state of the model.

    With the operators of `DeviceStorage.tla` the replay evaluates on it.
    """

    sym: Symbols
    st: dict[str, Any]
    dep: dict[Any, Any]
    hconn: dict[Any, Any]
    proc: dict[Any, Any]
    shot: dict[Any, Any]
    ten: dict[Any, Any]
    sto: dict[Any, Any]
    res: dict[Any, Any]
    lost: dict[Any, Any]
    limits: dict[Any, Any]
    outside_limits: dict[Any, Any]
    sess: dict[Any, Any]
    ts: Any
    task: dict[Any, Any]
    rs: Any
    room: dict[Any, Any]

    @classmethod
    def from_state(cls, sym: Symbols, st: dict[str, Any]) -> Tla:
        return cls(
            sym=sym,
            st=st,
            dep=fn(st["dep"]),
            hconn=fn(st["hconn"]),
            proc=fn(st["proc"]),
            shot=fn(st["shot"]),
            ten={k: v for k, v in fn(st["ten"]).items() if v["on"]},
            sto={k: v for k, v in fn(st["sto"]).items() if v["on"]},
            res=fn(st["res"]),
            lost=fn(st["lost"]),
            limits=fn(st["limits"]),
            outside_limits=fn(st["outsideLimits"]),
            sess={k: v for k, v in fn(st["sess"]).items() if v["on"]},
            ts=st["ts"],
            task=fn(st["task"]),
            rs=st["rs"],
            room=fn(st["room"]),
        )

    def dep_of(self, p: Any) -> Any:
        return self.sym.proc_of[p]["d"]

    def connected(self, p: Any) -> bool:
        return self.proc[p]["st"] == "connected"

    def current(self, p: Any) -> bool:
        return (
            self.proc[p]["c"] == self.dep[self.dep_of(p)]["claim"]
            and self.proc[p]["c"] > 0
        )

    def held(self, p: Any) -> bool:
        return (
            self.current(p)
            and self.proc[p]["e"] in self.dep[self.dep_of(p)]["epochs"]
        )

    def private(self, d: Any) -> frozenset[int]:
        dv = self.dep[d]
        return (dv["epochs"] - dv["pub"]) | dv["disc"]

    def sees(self, p: Any, t: dict[str, Any]) -> bool:
        d = self.dep_of(p)
        return t["pub"] == (d, self.proc[p]["e"]) or (
            t["pub"][0] == d and t["pub"][1] not in self.private(t["pub"][0])
        )

    def visible(self, p: Any, ks: Any, ls: Any) -> list[tuple[Any, Any]]:
        return sorted(
            i
            for i in self.ten
            if i[0] in ks and i[1] in ls and self.sees(p, self.ten[i])
        )

    def refers(self, t: dict[str, Any], p: Any) -> bool:
        return t["writer"] == p or p in t["standby"] or p in t["wrote"]

    def claim_victims(self, d: Any) -> set[Any]:
        claim = self.dep[d]["claim"]
        holders = {
            p
            for p in self.proc
            if self.dep_of(p) == d
            and any(self.refers(t, p) for t in self.ten.values())
        }
        return {
            p
            for p in self.proc
            if self.shot[p] != "done"
            and (
                (self.connected(p) and self.dep_of(p) == d)
                or (p in holders and (self.proc[p]["c"] != claim or claim == 0))
            )
        }

    def write_victims(self, p: Any, found: Any) -> set[Any]:
        return {
            self.ten[i]["writer"]
            for i in found
            if self.ten[i]["acc"] == "x"
            and self.ten[i]["writer"] not in ("none", p)
            and self.shot[self.ten[i]["writer"]] != "done"
        }

    def promote_victims(self, p: Any, found: Any) -> set[Any]:
        return {
            self.ten[i]["writer"]
            for i in found
            if self.ten[i]["writer"] not in ("none", p)
            and self.shot[self.ten[i]["writer"]] != "done"
        }

    def standby_copies(self, p: Any, ks: Any) -> list[tuple[Any, Any]]:
        return sorted(
            i
            for i, t in self.ten.items()
            if i[0] in ks and self.sees(p, t) and p in t["standby"]
        )

    def usage_parts(self, d: Any, g: Any) -> tuple[int, int, int]:
        """`Usage(d, g)` by part.

        The storages, the worker reservations of the items inside the quota (the
        largest per scope, epoch and item) and the Transfer Server's reservations.
        """
        storages = sum(
            s["size"]
            for s in self.sto.values()
            if s["loc"] == g and s["dep"] == d
        )
        best: dict[tuple[Any, int, Any], int] = {}
        for p in self.proc:
            if self.connected(p) and self.dep_of(p) == d:
                for (gg, item), b in fn(self.res[p]).items():
                    if gg == g and b > 0 and item not in self.sym.outside:
                        key = (
                            self.sym.proc_of[p]["s"],
                            self.proc[p]["e"],
                            item,
                        )
                        best[key] = max(best.get(key, 0), b)
        for (dd, s, e), slots in self.lost.items():
            if dd == d:
                for (gg, item), b in fn(slots).items():
                    if gg == g and b > 0 and item not in self.sym.outside:
                        best[(s, e, item)] = max(best.get((s, e, item), 0), b)
        transfer = sum(
            b for (gg, _), b in fn(self.ts["res"]).items() if gg == g
        )
        return storages, sum(best.values()), transfer

    def limit(self, d: Any, g: Any) -> int | None:
        stated = [
            v
            for (dd, gg, _), v in self.limits.items()
            if dd == d and gg == g and v > 0
        ]
        return min(stated) if stated else None

    def model_view(self, smap: dict[int, int]) -> dict[str, Any]:
        """What the machine's image must state in model state `t`."""
        view: dict[str, Any] = {}
        view["heads"] = frozenset(
            self.sym.head[h] for h, c in self.hconn.items() if c
        )
        deps = {}
        for d, dv in self.dep.items():
            named = frozenset(
                (e, self.sym.claimant[c], self.sym.scope[s])
                for e, byc in fn(dv["named"]).items()
                for c, scs in fn(byc).items()
                for s in scs
            )
            head = None if dv["head"] == "none" else self.sym.head[dv["head"]]
            rec = (
                dv["claim"],
                claim_secret(self.sym.dep[d], dv["claim"]),
                head,
                dv["epochs"],
                dv["pub"],
                dv["disc"],
                named,
            )
            if rec != (
                0,
                0,
                None,
                frozenset(),
                frozenset(),
                frozenset(),
                frozenset(),
            ):
                deps[self.sym.dep[d]] = rec
        view["deployments"] = deps
        procs = {}
        for p, pv in self.proc.items():
            if pv["st"] in LIFECYCLE:
                res = frozenset(
                    ((self.sym.loc[g], self.sym.item[i]), b)
                    for (g, i), b in fn(self.res[p]).items()
                    if b > 0
                )
                procs[self.sym.proc[p]] = (
                    self.sym.identity[p],
                    LIFECYCLE[pv["st"]],
                    pv["e"],
                    pv["c"],
                    pv["alive"],
                    SHOT[self.shot[p]],
                    res,
                )
        view["procs"] = procs
        tensors = {}
        for (k, loc), tv in self.ten.items():
            if tv["sto"] not in smap:
                raise DivergenceError(
                    f"tensor {(k, loc)} lies in storage {tv['sto']}, which no output of the machine named"
                )
            tensors[(self.sym.key[k], self.sym.loc[loc])] = (
                ACCESS[tv["acc"]],
                frozenset(retainer_id(self.sym, r) for r in tv["ret"]),
                (self.sym.dep[tv["pub"][0]], tv["pub"][1]),
                None if tv["writer"] == "none" else self.sym.proc[tv["writer"]],
                frozenset(self.sym.proc[q] for q in tv["standby"]),
                smap[tv["sto"]],
                frozenset(self.sym.proc[q] for q in tv["wrote"]),
                tv["off"],
                tv["len"],
                (),
            )
        view["tensors"] = tensors
        storages = {}
        for s, sv in self.sto.items():
            if s not in smap:
                raise DivergenceError(
                    f"storage {s} of the model has no storage of the machine"
                )
            origin = (
                None if sv["origin"] == "none" else self.sym.loc[sv["origin"]]
            )
            storages[smap[s]] = (
                self.sym.loc[sv["loc"]],
                sv["size"],
                self.sym.dep[sv["dep"]],
                holder_state(self.sym, sv),
                origin,
            )
        view["storages"] = storages
        view["limits"] = {
            (self.sym.dep[d], self.sym.loc[g], e): v
            for (d, g, e), v in self.limits.items()
            if v > 0
        }
        view["outside_limits"] = {
            (self.sym.dep[d], self.sym.loc[g]): v
            for (d, g), v in self.outside_limits.items()
            if v > 0
        }
        view["lost"] = {
            (
                self.sym.dep[d],
                self.sym.scope[s],
                e,
                self.sym.loc[g],
                self.sym.item[i],
            ): b
            for (d, s, e), slots in self.lost.items()
            for (g, i), b in fn(slots).items()
            if b > 0
        }
        view["weights_only"] = frozenset(
            (self.sym.dep[d], e) for d, e in self.st["wonly"]
        )
        view["ts_reservations"] = {
            (self.sym.loc[g], self.sym.item[i]): b
            for (g, i), b in fn(self.ts["res"]).items()
            if b > 0
        }
        view["sessions"] = {
            (self.sym.dep[d], e, g): (self.sym.head[v["opener"]], v["closing"])
            for (d, e, g), v in self.sess.items()
        }
        view["gpu_locations"] = frozenset(
            self.sym.loc[g] for g in self.sym.gpus
        )
        view["device_room"] = {
            self.sym.loc[g]: r["bytes"] for g, r in self.room.items() if r["on"]
        }
        return view


def ids(xs: Any) -> str:
    """A list for the executor: comma-separated, `-` when empty."""
    xs = list(xs)
    return ",".join(str(x) for x in xs) if xs else "-"


def holder_state(sym: Symbols, s: dict[str, Any]) -> Any:
    if s["st"] == "retained":
        return "Retained"
    if s["holder"] in ("move", "derive"):
        holder = s["holder"].capitalize()
    else:
        holder = ("Proc", sym.proc[s["holder"]])
    return ("Allocating" if s["st"] == "allocating" else "Allocated", holder)


def rust_holder_state(v: Any) -> Any:
    if v == "Retained":
        return "Retained"
    h = v["_"][0]
    if h == "Move":
        return (v["$"], "Move")
    # The model's storage held for a derivation names no process: its task does.
    if h["$"] == "Derive":
        return (v["$"], "Derive")
    return (v["$"], ("Proc", h["_"][0]))


def machine_view(img: dict[str, Any]) -> dict[str, Any]:
    """The same view of the machine's image."""
    view: dict[str, Any] = {}
    view["heads"] = frozenset(h for h, (_, c) in img["heads"] if c)
    deps = {}
    for d, dv in img["deployments"]:
        named = frozenset(
            (e, c, s) for e, byc in dv["named"] for c, scs in byc for s in scs
        )
        rec = (
            dv["claim"],
            dv["secret"],
            opt(dv["head"]),
            frozenset(dv["epochs"]),
            frozenset(dv["published"]),
            frozenset(dv["discarded"]),
            named,
        )
        if rec != (
            0,
            0,
            None,
            frozenset(),
            frozenset(),
            frozenset(),
            frozenset(),
        ):
            deps[d] = rec
    view["deployments"] = deps
    view["procs"] = {
        p: (
            (
                pv["identity"]["deployment"],
                pv["identity"]["scope"],
                pv["identity"]["generation"],
            ),
            pv["lifecycle"],
            pv["epoch"],
            pv["claim"],
            pv["alive"],
            pv["shoot"],
            frozenset(pv["reservations"]),
        )
        for p, pv in img["procs"]
    }
    view["tensors"] = {
        (int(k[1:3], 16), loc): (
            tv["access"],
            frozenset(tv["retainers"]),
            tv["publisher"],
            opt(tv["writer"]),
            frozenset(tv["standby"]),
            tv["storage"],
            frozenset(tv["wrote"]),
            tv["offset"],
            tv["len"],
            tuple(tv["meta"]),
        )
        for (k, loc), tv in img["tensors"]
    }
    view["storages"] = {
        s: (
            sv["location"],
            sv["size"],
            sv["owner"],
            rust_holder_state(sv["state"]),
            opt(sv["origin"]),
        )
        for s, sv in img["storages"]
    }
    view["limits"] = dict(img["limits"])
    view["outside_limits"] = dict(img["outside_limits"])
    view["lost"] = {
        (d, s, e, g, i): b
        for (d, s, e), slots in img["lost"]
        for (g, i), b in slots
    }
    view["weights_only"] = frozenset(img["weights_only"])
    view["ts_reservations"] = dict(img["ts_reservations"])
    view["sessions"] = dict(img["sessions"])
    view["gpu_locations"] = frozenset(img["gpu_locations"])
    view["device_room"] = dict(img["device_room"])
    return view


def norm_out(o: Any) -> tuple[Any, ...]:
    """An output as a tuple, with the fields the model states as sets as sets."""
    if o == "Wait":
        return ("Wait",)
    kind = o["$"]
    if kind == "Refused":
        return ("Refused", o["reason"])
    body = o["_"][0]
    if kind == "Done":
        if isinstance(body, str):
            return ("Done", body)
        name = body["$"]
        if name == "Claimed":
            return (
                "Done",
                name,
                body["deployment"],
                body["claim"],
                body["secret"],
                frozenset(body["rolled_back"]),
            )
        if name == "Retained":
            return ("Done", name, body["released"])
        if name == "Published":
            return ("Done", name, frozenset(body["newly"]))
        if name == "Reserved":
            return ("Done", name, body["gpu"], opt(body["deployment"]))
        if name in ("Moved", "Derived"):
            return ("Done", name, body["tag"])
        raise ValueError(f"unknown Done {body!r}")
    if kind == "Kill":
        return ("Kill", body["proc_id"])
    if kind == "Allocate":
        return (
            "Allocate",
            body["storage"],
            body["location"],
            body["bytes"],
            body["tag"],
        )
    if kind == "AllocateBatch":
        return (
            "AllocateBatch",
            tuple(tuple(pair) for pair in body["storages"]),
            body["location"],
            body["tag"],
        )
    if kind == "Granting":
        return ("Granting", body["storage"], body["location"], body["bytes"])
    if kind == "GrantingBatch":
        return (
            "GrantingBatch",
            tuple(tuple(pair) for pair in body["storages"]),
            body["location"],
        )
    if kind == "Grant":
        tensors = frozenset(
            (
                int(g["key"][1:3], 16),
                g["location"],
                g["storage"],
                g["offset"],
                g["len"],
                g["access"],
                tuple(g["meta"]),
            )
            for g in body["tensors"]
        )
        missing = frozenset(int(k[1:3], 16) for k in body["missing"])
        if (
            len(tensors) != len(body["tensors"])
            or len(missing) != len(body["missing"])
            or len(set(body["storages"])) != len(body["storages"])
        ):
            return ("Grant", "repeated", repr(body))
        return ("Grant", tensors, frozenset(body["storages"]), missing)
    if kind == "Release":
        if len(set(body["storages"])) != len(body["storages"]):
            return ("Release", "repeated", tuple(body["storages"]))
        return ("Release", frozenset(body["storages"]))
    if kind == "Move":
        return (
            "Move",
            body["source"],
            body["target"],
            body["location"],
            body["bytes"],
            body["tag"],
        )
    if kind == "Derive":
        return (
            "Derive",
            body["storage"],
            body["location"],
            body["bytes"],
            body["tag"],
        )
    if kind == "Open":
        return ("Open", body["head"], body["session"])
    if kind == "Close":
        return (
            "Close",
            body["head"],
            body["session"],
            body["follow"],
            frozenset(body["procs"]),
            frozenset(body["locations"]),
        )
    raise ValueError(f"unknown output {o!r}")


def runs_sorted(outs: list[tuple[Any, ...]]) -> list[tuple[Any, ...]]:
    """Outputs with each run of fences, copies or closes sorted.

    The model states them as a set, the machine gives them in the order of its tables.
    """
    out: list[tuple[Any, ...]] = []
    run: list[tuple[Any, ...]] = []
    for o in [*outs, ("",)]:
        if run and o[0] == run[0][0]:
            run.append(o)
            continue
        out.extend(sorted(run, key=repr))
        run = []
        if o[0] in ("Kill", "Move", "Close"):
            run = [o]
        elif o != ("",):
            out.append(o)
    return out


def diff(got: dict[str, Any], want: dict[str, Any]) -> str:
    lines = []
    for k in want:
        if got.get(k) != want[k]:
            g, w = got.get(k), want[k]
            if isinstance(g, dict) and isinstance(w, dict):
                keys = sorted(set(g) | set(w), key=repr)
                parts = [
                    f"{x!r}: machine {g.get(x)!r} model {w.get(x)!r}"
                    for x in keys
                    if g.get(x) != w.get(x)
                ]
                lines.append(f"{k}: " + "; ".join(parts))
            else:
                lines.append(f"{k}: machine {g!r} model {w!r}")
    return "\n    " + "\n    ".join(lines)


def check_state(img: dict[str, Any], ts_conn: bool, ctx: str) -> None:
    """The state properties on the machine's image.

    S2 `OneWriter`, S3 `ReservedLive` and S8 `Layout`.
    """
    procs = dict(img["procs"])
    storages = dict(img["storages"])
    tensors = {(k, loc): tv for (k, loc), tv in img["tensors"]}
    for p, pv in procs.items():
        if pv["reservations"] and pv["lifecycle"] != "Connected":
            raise DivergenceError(
                f"{ctx}: ReservedLive: process {p} reserves while {pv['lifecycle']}"
            )
    if img["ts_reservations"] and not ts_conn:
        raise DivergenceError(
            f"{ctx}: ReservedLive: the Transfer Server reserves while not connected"
        )
    for (d, s, e), slots in img["lost"]:
        for (g, i), b in slots:
            if i == SANITIZER_ITEM and b > 0:
                raise DivergenceError(
                    f"{ctx}: NoLostOutside: lost slot {(d, s, e, g, i)} holds {b}"
                )
    for (d, g), cap in img["outside_limits"]:
        best_out: dict[tuple[int, int, int], int] = {}
        for pv in procs.values():
            if (
                pv["lifecycle"] == "Connected"
                and pv["identity"]["deployment"] == d
            ):
                for (gg, i), b in pv["reservations"]:
                    if gg == g and i == SANITIZER_ITEM and b > 0:
                        k = (pv["identity"]["scope"], pv["epoch"], i)
                        best_out[k] = max(best_out.get(k, 0), b)
        for (dd, s, e), slots in img["lost"]:
            if dd == d:
                for (gg, i), b in slots:
                    if gg == g and i == SANITIZER_ITEM and b > 0:
                        best_out[(s, e, i)] = max(best_out.get((s, e, i), 0), b)
        if sum(best_out.values()) > cap:
            raise DivergenceError(
                f"{ctx}: OutsideBound: deployment {d} on GPU {g} holds {sum(best_out.values())} > {cap}"
            )
    for i, tv in tensors.items():
        if sum(1 for q in tv["wrote"] if procs[q]["alive"]) > 1:
            raise DivergenceError(
                f"{ctx}: OneWriter: tensor {i} has two live writers {tv['wrote']}"
            )
        s = storages.get(tv["storage"])
        if (
            s is None
            or s["state"] != "Retained"
            or s["location"] != i[1]
            or s["owner"] != tv["publisher"][0]
        ):
            raise DivergenceError(
                f"{ctx}: OwnStorage: tensor {i} in storage {tv['storage']} {s}"
            )
        if tv["offset"] + tv["len"] > s["size"]:
            raise DivergenceError(
                f"{ctx}: WithinStorage: tensor {i} past its storage's end"
            )
        if any(r[0] != tv["publisher"][0] for r in tv["retainers"]):
            raise DivergenceError(
                f"{ctx}: OwnStorage: tensor {i} retained by another deployment"
            )
        if tv["access"] == "Private" and any(
            j != i and u["storage"] == tv["storage"] for j, u in tensors.items()
        ):
            raise DivergenceError(
                f"{ctx}: ExclusiveAlone: tensor {i} shares its storage"
            )
    for s, sv in storages.items():
        holds = any(tv["storage"] == s for tv in tensors.values())
        if (sv["state"] == "Retained") != holds:
            raise DivergenceError(
                f"{ctx}: StorageHeld: storage {s} {sv['state']} holding a tensor: {holds}"
            )


def grant_ok(img: dict[str, Any], q: int, t: dict[str, Any]) -> bool:
    """`GrantOK(q, t)` of `StorageSafety.tla` on the machine's image."""
    procs = dict(img["procs"])
    deps = dict(img["deployments"])
    pv = procs.get(q)
    if pv is None:
        return False
    d = pv["identity"]["deployment"]
    dv = deps.get(d)
    if (
        dv is None
        or pv["claim"] == 0
        or pv["claim"] != dv["claim"]
        or pv["epoch"] not in dv["epochs"]
    ):
        return False
    private = (set(dv["epochs"]) - set(dv["published"])) | set(dv["discarded"])
    return t["publisher"][0] == d and (
        t["publisher"][1] == pv["epoch"] or t["publisher"][1] not in private
    )


def check_step(before: dict[str, Any], after: dict[str, Any], ctx: str) -> None:
    """The properties of steps on the machine's images before and after a step.

    S2 `Scoped` and `SessionScoped`, S5 `Retired`.
    """
    t0 = {(k, loc): tv for (k, loc), tv in before["tensors"]}
    t1 = {(k, loc): tv for (k, loc), tv in after["tensors"]}
    retainer = {
        p: (pv["identity"]["deployment"], pv["identity"]["scope"], pv["epoch"])
        for p, pv in before["procs"]
    }
    for i, t in t1.items():
        old = t0.get(i)
        for r in set(t["retainers"]) - set(old["retainers"] if old else ()):
            granted = any(
                retainer[q] == r and grant_ok(before, q, t) for q in retainer
            )
            carried = any(
                j[0] == i[0] and j != i and j not in t1 and r in u["retainers"]
                for j, u in t0.items()
            )
            if not granted and not carried:
                raise DivergenceError(
                    f"{ctx}: Scoped: retainer {r} of tensor {i}"
                )
        w = opt(t["writer"])
        if (
            w is not None
            and w != (opt(old["writer"]) if old else None)
            and not grant_ok(before, w, t)
        ):
            raise DivergenceError(f"{ctx}: Scoped: writer {w} of tensor {i}")
        for q in set(t["standby"]) - set(old["standby"] if old else ()):
            if not grant_ok(before, q, t):
                raise DivergenceError(
                    f"{ctx}: Scoped: standby {q} of tensor {i}"
                )
    p0 = dict(before["procs"])
    deps0 = dict(before["deployments"])
    for p, pv in after["procs"]:
        res0 = dict(p0[p]["reservations"]) if p in p0 else {}
        if any(b > res0.get(slot, 0) for slot, b in pv["reservations"]):
            q = p0.get(p)
            dv = deps0.get(pv["identity"]["deployment"])
            if (
                q is None
                or dv is None
                or q["claim"] == 0
                or q["claim"] != dv["claim"]
            ):
                raise DivergenceError(
                    f"{ctx}: Scoped: process {p} reserves more under a claim not current"
                )
    heads0 = dict(before["heads"])
    s0 = dict(before["sessions"])
    for k, (h, _) in after["sessions"]:
        if k not in s0:
            d, e, _ = k
            dv = deps0.get(d)
            if (
                heads0.get(h) != (d, True)
                or dv is None
                or dv["claim"] == 0
                or e not in dv["epochs"]
            ):
                raise DivergenceError(
                    f"{ctx}: SessionScoped: session {k} opened by head {h}"
                )
    deps1 = dict(after["deployments"])
    for d, dv in deps0.items():
        dv1 = deps1.get(d)
        for e in dv["epochs"]:
            if (
                dv1 is not None
                and e not in dv1["epochs"]
                and (dv1["claim"] == dv["claim"] or e not in dv["published"])
            ):
                if any(
                    r[0] == d and r[2] == e
                    for t in t1.values()
                    for r in t["retainers"]
                ):
                    raise DivergenceError(
                        f"{ctx}: Retired: epoch {e} of deployment {d} still retains a tensor"
                    )
    sto0 = dict(before["storages"])
    sto1 = dict(after["storages"])
    for s1, sv1 in sto0.items():
        h1 = rust_holder_state(sv1["state"])
        if h1[0] != "Allocating" or not isinstance(h1[1], int):
            continue
        after1 = sto1.get(s1)
        if (
            after1 is None
            or rust_holder_state(after1["state"])[0] != "Allocated"
        ):
            continue
        for s2, sv2 in sto0.items():
            if rust_holder_state(sv2["state"]) == h1 and s2 not in sto1:
                raise DivergenceError(
                    f"{ctx}: BatchAtomicity: storage {s1} granted while {s2} of proc {h1[1]} was dropped"
                )
