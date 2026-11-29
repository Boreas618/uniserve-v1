#!/usr/bin/env python3
# ruff: noqa: E501
"""TLC -> Rust replay of the context layer's design model.

Generates behaviours of `model/Contexts.tla` with `tla2tools.jar -simulate` for
every design configuration (`configs/MC_*.cfg`), compiles a replay driver
against the shipped `core/src/contexts/` (an isolated `evoserve_core` crate of
`collections`, `machine`, `key`, `sha256` and `contexts`), and drives the Rust
machine through `Machine::take` / `drain` one TLA action at a time. At every
step the driver asserts:

  1. the outputs the Rust machine gives equal the ones the TLA step implies
     (the cells it maps, reserves, publishes and releases, the digests and the
     buffer pool's identities it names);
  2. the executable post-state equals the TLA post-state: every request's
     phase, record, committed positions, group, cell kinds (each TLA key
     mapped to the SHA-256 chain digest of the key it names), live flags and
     steps (bound, placed, forwarded, base, top, committed positions, the
     record each leaves), the declaration version, and the catalogue's
     `(group, digest)` set with the identities bound to it;
  3. `Contexts::check()` holds.

The layer speaks positions only, so a TLA action maps to Rust inputs as
follows. TLA requests start waiting: the driver adds them first. `Placed(r)`
places the oldest unplaced reservation through the `top` of its `Picked`
output. `Learned(g, key)` names a fresh block identity with the `BlockKey` the
Rust machine published under that key. `Reclaim(g, key)` reclaims the block by
its identity; an entry the pool never named is first bound to one by a
`Learned` input, a TLA stutter. `Commit(r)` lists the snapshots the TLA step
took. `KeepTail(r)` publishes the tails the TLA step added to the catalogue,
and an `Admit` that starts past a block boundary names the tails it clones. `AddRequest(r)` after `Forget(r)` reuses the lowest free Rust slot, and
the driver follows the request to it.

Usage:
    tlc_drive.py [CFG ...] [--num N] [--depth D] [--seed S] [--deps-dir DIR]
"""

from __future__ import annotations

import argparse
import concurrent.futures
import importlib.util
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
MODEL_ROOT = HERE.parent
VERIF_ROOT = MODEL_ROOT.parent
REPO = VERIF_ROOT.parents[1]
MODEL_DIR = MODEL_ROOT / "model"
CONFIGS_DIR = MODEL_ROOT / "configs"
PROPERTIES_DIR = MODEL_ROOT / "properties"
PROOF_DIR = MODEL_ROOT / "proof"


def _load_module(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


# The shared helpers import `tool_paths` by name from their own directory.
sys.path.insert(0, str(VERIF_ROOT))
tool_paths = _load_module("_ctx_tool_paths", VERIF_ROOT / "tool_paths.py")
shared_hazards = _load_module(
    "_ctx_shared_rust_hazards", VERIF_ROOT / "rust_hazards.py"
)
shared_drive = _load_module(
    "_ctx_shared_tlc_drive", VERIF_ROOT / "tlc_drive.py"
)
tlc_sim = _load_module("_ctx_shared_tlc_sim", VERIF_ROOT / "tlc_sim.py")

ALL_CONFIGS: tuple[str, ...] = (
    "MC_Text",
    "MC_Hybrid",
    "MC_Window",
    "MC_Content",
    "MC_Handoff",
    "MC_Groups",
    "MC_Mtp",
    "MC_Tenants",
    "MC_Tier",
    "MC_Disagg",
    "MC_SkipReading",
    "MC_NoWrite",
    "MC_Tail",
    "MC_Snapshots",
)

# The operator definitions of each `configs/MC_*.tla` the `.cfg` substitutes
# (`Prompt`, `Home`, `Salt` and the per-context declarations). The scalar constants
# (`B`, `MaxLen`, `MaxBound`, `MaxInFlight`, `Groups`, `Requests`) are read
# from the `.cfg` itself; the driver checks the prompts and homes against the
# TLA initial state.
_KV = {"kind": "append", "window": 0, "content": False, "ahead": 0, "after": 0}
_GDN = {
    "kind": "overwrite",
    "window": 0,
    "content": False,
    "ahead": 0,
    "after": 0,
}
_ENC = {"kind": "append", "window": 0, "content": True, "ahead": 0, "after": 0}
CONFIG_DECLS: dict[str, dict[str, Any]] = {
    "MC_Text": {
        "contexts": [("kv", _KV)],
        "prompts": {"r1": "aba", "r2": "abb"},
        "homes": {"r1": "g1", "r2": "g1"},
    },
    "MC_Hybrid": {
        "contexts": [("kv", _KV), ("gdn", _GDN)],
        "prompts": {"r1": "aba", "r2": "abb"},
        "homes": {"r1": "g1", "r2": "g1"},
    },
    "MC_Snapshots": {
        "contexts": [("kv", _KV), ("gdn", _GDN)],
        "prompts": {"r1": "aba", "r2": "abb"},
        "homes": {"r1": "g1", "r2": "g1"},
    },
    "MC_Window": {
        "contexts": [("swa", {**_KV, "window": 1}), ("enc", _ENC)],
        "prompts": {"r1": "aba", "r2": "bab"},
        "homes": {"r1": "g1", "r2": "g1"},
    },
    "MC_Content": {
        "contexts": [("enc", _ENC)],
        "prompts": {"r1": "bbab", "r2": "aba"},
        "homes": {"r1": "g1", "r2": "g1"},
    },
    "MC_Handoff": {
        "contexts": [("kv", _KV), ("gdn", _GDN)],
        "prompts": {"r1": "aba"},
        "homes": {"r1": "g1"},
    },
    "MC_Groups": {
        "contexts": [("kv", _KV), ("gdn", _GDN)],
        "prompts": {"r1": "aba", "r2": "abb"},
        "homes": {"r1": "g1", "r2": "g2"},
    },
    "MC_Mtp": {
        "contexts": [("mtp", {**_KV, "ahead": 1, "after": 1})],
        "prompts": {"r1": "aba", "r2": "abb"},
        "homes": {"r1": "g1", "r2": "g1"},
    },
    "MC_Tenants": {
        "contexts": [("kv", _KV), ("gdn", _GDN)],
        "prompts": {"r1": "aba", "r2": "aba"},
        "homes": {"r1": "g1", "r2": "g1"},
        "salts": {"r1": "s1", "r2": "s2"},
    },
    "MC_Tier": {
        "contexts": [("kv", _KV), ("gdn", _GDN)],
        "prompts": {"r1": "aba", "r2": "abb"},
        "homes": {"r1": "g1", "r2": "g1"},
    },
    "MC_Disagg": {
        "contexts": [("kv", _KV), ("gdn", _GDN)],
        "prompts": {"r1": "aba", "r2": "aba"},
        "homes": {"r1": "g1", "r2": "g2"},
    },
    "MC_SkipReading": {
        "contexts": [("kv", _KV)],
        "prompts": {"r1": "aba", "r2": "aba"},
        "homes": {"r1": "g1", "r2": "g1"},
    },
    "MC_NoWrite": {
        "contexts": [("kv", _KV), ("gdn", _GDN)],
        "prompts": {"r1": "aba", "r2": "aba"},
        "homes": {"r1": "g1", "r2": "g1"},
    },
    "MC_Tail": {
        "contexts": [("kv", _KV), ("swa", {**_KV, "window": 1})],
        "prompts": {"r1": "aba", "r2": "abaa"},
        "homes": {"r1": "g1", "r2": "g1"},
    },
}

# The tokens of every configuration (`Vocab`), numbered from 1.
VOCAB = ("a", "b")


def read_cfg(cfg: str) -> dict[str, str]:
    """The `NAME = value` constants of `configs/<cfg>.cfg`."""
    consts: dict[str, str] = {}
    for line in (CONFIGS_DIR / f"{cfg}.cfg").read_text().splitlines():
        m = re.match(r"^\s*([A-Za-z]\w*)\s*=\s*(.+?)\s*$", line)
        if m:
            consts[m.group(1)] = m.group(2)
    return consts


def tla_names(text: str) -> list[str]:
    """The sorted members of a TLA set of strings such as `{"r1", "r2"}`."""
    return sorted(re.findall(r'"([^"]+)"', text))


def config_meta(cfg: str) -> dict[str, Any]:
    """The configuration's constants in the driver's numbering.

    Requests, groups and tokens are numbered in sorted order; contexts in the
    order `CONFIG_DECLS` lists them (the Rust declaration order, which the
    digests carry as the context index).
    """
    consts = read_cfg(cfg)
    decls = CONFIG_DECLS[cfg]
    requests = tla_names(consts["Requests"])
    groups = tla_names(consts["Groups"])
    assert sorted(decls["prompts"]) == requests, cfg
    tok = {t: i + 1 for i, t in enumerate(VOCAB)}
    return {
        "b": int(consts["B"]),
        "max_len": int(consts["MaxLen"]),
        "max_bound": int(consts["MaxBound"]),
        "max_in_flight": int(consts["MaxInFlight"]),
        "requests": requests,
        "groups": groups,
        "contexts": [
            {
                "name": name,
                "kind": d["kind"],
                "window": d["window"],
                "by_content": d["content"],
                "ahead": d["ahead"],
                "after": d["after"],
            }
            for name, d in decls["contexts"]
        ],
        "prompts": [[tok[t] for t in decls["prompts"][r]] for r in requests],
        "homes": [groups.index(decls["homes"][r]) for r in requests],
        # Each request's isolation key (`Salt`): the bytes of its TLA string; one
        # salt for every request unless the configuration states them.
        "salts": [decls.get("salts", {}).get(r, "s1") for r in requests],
        # Each request's `skip_reading_prefix_cache`: its membership of `SkipReading`.
        "skips": [r in tla_names(consts.get("SkipReading", "{}")) for r in requests],
        # Each request's `no_write`: its membership of `NoWrite`.
        "no_writes": [
            r in tla_names(consts.get("NoWrite", "{}")) for r in requests
        ],
    }


def fn_get(value: Any, key: str) -> Any:
    """`value[key]` of a TLA function printed as a record or `(k :> v)`."""
    if isinstance(value, dict) and "$fn" in value:
        for k, v in value["$fn"]:
            if k == key:
                return v
        raise KeyError(key)
    return value[key]


class Normalizer:
    """Turns TLC's values into the driver's numbered JSON form.

    A key becomes `[ver, context, form, tokens, salt]`; a cell `[]` (`None`),
    `["own"]` (`Own`) or the key it refers to (`Ref(key)`).
    """

    def __init__(self, meta: dict[str, Any]):
        self.meta = meta
        self.ctx = [c["name"] for c in meta["contexts"]]
        self.tok = {t: i + 1 for i, t in enumerate(VOCAB)}

    def tokens(self, seq: list[str]) -> list[int]:
        return [self.tok[t] for t in seq]

    def key(self, key: list[Any]) -> list[Any]:
        ver, ctx, form, toks, salt = key
        return [ver, self.ctx.index(ctx), form, self.tokens(toks), salt]

    def cell(self, cell: list[Any]) -> list[Any]:
        if cell == ["none"]:
            return []
        if cell == ["own"]:
            return ["own"]
        assert cell[0] == "ref", cell
        return self.key(cell[1])

    def state(self, st: dict[str, Any]) -> dict[str, Any]:
        reqs = self.meta["requests"]
        groups = self.meta["groups"]

        def per_request(var: str) -> list[Any]:
            return [fn_get(st[var], r) for r in reqs]

        # The TLA configuration declares exactly the contexts listed here.
        for row in per_request("tab"):
            assert sorted(row) == sorted(self.ctx), (row.keys(), self.ctx)

        return {
            "phase": per_request("phase"),
            "rec": [self.tokens(x) for x in per_request("rec")],
            "n": per_request("n"),
            "grp": [groups.index(g) for g in per_request("grp")],
            "tab": [
                [[self.cell(x) for x in fn_get(row, c)] for c in self.ctx]
                for row in per_request("tab")
            ],
            "live": [
                [fn_get(row, c) for c in self.ctx]
                for row in per_request("live")
            ],
            "steps": [
                [
                    {
                        "bound": s["bound"],
                        "placed": s["placed"],
                        "fwd": s["fwd"],
                        "base": s["base"],
                        "top": s["top"],
                        "m": s["m"],
                        "out": self.tokens(s["out"]),
                        "inputs": self.tokens(s["inputs"]),
                        # Per context, the blocks the step's reservation made
                        # private (TLA indices are 1-based).
                        "grew": [
                            sorted(i - 1 for i in fn_get(s["grew"], c)["$set"])
                            for c in self.ctx
                        ],
                    }
                    for s in seq
                ]
                for seq in per_request("steps")
            ],
            "shared": [
                [groups.index(s[0]), self.key(s[1])]
                for s in st["shared"]["$set"]
            ],
            "tier": sorted(
                (self.key(t[0]) for t in st["tier"]["$set"]), key=json.dumps
            ),
            "ver": st["ver"],
        }

    def trace(self, trace: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Each step of a TLA behaviour: its action, names and state.

        A step names the request, group and key its action takes. TLC names the disjuncts of `Next` that quantify over the shared blocks
        (`Reclaim(s[1], s[2])`, `Store(s[1], s[2])`, `Demote(s[1], s[2])`),
        over the published keys (`Learned(g, key)`, `TierLearned(key)`) and
        over the tier (`Load(g, t[1])`) by `Next` alone: the step that drops
        one shared block is `Demote` of it when the tier gains its key, else
        `Reclaim`; the one that adds one is `Load` of it when the tier holds
        its key, else `Learned`; the one that only adds a key to the tier is
        `TierLearned` when no group knows the key or the step first reaches
        `tierLearned`, else `Store` (the two leave the same state: the tier
        gains the key with the content it names).
        """
        out: list[dict[str, Any]] = []
        prev: dict[str, Any] | None = None
        prev_seen: list[Any] = []
        for step in trace:
            act = step["action"]
            args = step["args"]
            st = self.state(step["state"])
            seen = step["state"]["seen"]["$set"]
            norm: dict[str, Any] = {"act": act, "s": st}
            if act == "Next":
                assert prev is not None
                before = {json.dumps(e) for e in prev["shared"]}
                after = {json.dumps(e) for e in st["shared"]}
                tier_before = {json.dumps(k) for k in prev["tier"]}
                tier_after = {json.dumps(k) for k in st["tier"]}
                if len(after) == len(before) - 1 and after < before:
                    (entry,) = before - after
                    key = json.dumps(json.loads(entry)[1])
                    gained = key in tier_after and key not in tier_before
                    norm["act"] = "Demote" if gained else "Reclaim"
                elif len(after) == len(before) + 1 and before < after:
                    (entry,) = after - before
                    key = json.dumps(json.loads(entry)[1])
                    norm["act"] = "Load" if key in tier_before else "Learned"
                elif (
                    after == before and len(tier_after) == len(tier_before) + 1
                ):
                    (key,) = tier_after - tier_before
                    known = sorted(
                        e for e in before if json.dumps(json.loads(e)[1]) == key
                    )
                    learned = (
                        "tierLearned" in seen and "tierLearned" not in prev_seen
                    )
                    if learned or not known:
                        norm["act"] = "TierLearned"
                        norm["key"] = json.loads(key)
                        out.append(norm)
                        prev, prev_seen = st, seen
                        continue
                    norm["act"] = "Store"
                    entry = known[0]
                else:
                    raise ValueError(f"unidentified Next step: {step}")
                norm["g"], norm["key"] = json.loads(entry)
            elif act == "Move":
                norm["r"] = self.meta["requests"].index(args[0])
                norm["g"] = self.meta["groups"].index(args[1])
            elif act == "Fault":
                norm["g"] = self.meta["groups"].index(args[0])
            elif args:
                norm["r"] = self.meta["requests"].index(args[0])
            out.append(norm)
            prev, prev_seen = st, seen
        return out


def simulate_config(
    cfg: str, num: int, depth: int, seed: int
) -> list[list[dict[str, Any]]]:
    """Runs TLC `-simulate` on `configs/<cfg>.tla` and parses its behaviours.

    The configuration's invariants and action properties are checked by TLC
    on every state it generates.
    """
    tla2tools = tlc_sim.TLA_TOOLS / "tla2tools.jar"
    if not tla2tools.is_file():
        raise FileNotFoundError(f"missing tla2tools.jar at {tla2tools}")
    java = tlc_sim.find_java()

    with tempfile.TemporaryDirectory(prefix=f"tlc-ctx-{cfg}-") as tmp:
        tmp_path = Path(tmp)
        trace_prefix = tmp_path / "trace"
        lib = ":".join(
            str(d) for d in (CONFIGS_DIR, MODEL_DIR, PROPERTIES_DIR, PROOF_DIR)
        )
        cmd = [
            java,
            "-XX:+UseParallelGC",
            "-Xmx2g",
            f"-DTLA-Library={lib}",
            "-cp",
            str(tla2tools),
            "tlc2.TLC",
            "-noTE",
            "-workers",
            "1",
            "-metadir",
            str(tmp_path / "meta"),
            "-seed",
            str(seed),
            "-depth",
            str(depth),
            "-simulate",
            f"num={num},file={trace_prefix}",
            "-config",
            str(CONFIGS_DIR / f"{cfg}.cfg"),
            str(CONFIGS_DIR / f"{cfg}.tla"),
        ]
        res = subprocess.run(
            cmd,
            cwd=tmp_path,
            env=dict(os.environ, TLA_LIBRARY=lib),
            capture_output=True,
            text=True,
        )
        if res.returncode != 0:
            raise RuntimeError(
                f"TLC simulate failed for {cfg} (rc={res.returncode}):\n"
                f"{res.stdout[-2000:]}\n{res.stderr[-2000:]}"
            )
        files = sorted(tmp_path.glob("trace*"))
        if not files:
            raise RuntimeError(f"TLC produced no traces for {cfg}")
        return [tlc_sim.parse_trace_file(f) for f in files]


# The block, snapshot and tail digests of `core/src/contexts/keys.rs`
# (`spec_block_digest`, `spec_snap_digest`, `spec_tail_digest`), recomputed from the public SHA-256
# chain primitives of `evoserve_core::key`: what a key names, independent of the
# contexts module's own composition of them. Needs `Digest`, `Key`, `page_key`,
# `KeyForm` and `Token` in scope.
KEY_DIGEST_RS = r"""
/// The chain value of the first `blocks` blocks of `toks` under `salt` (`spec_chain`).
fn chain(salt: &[u8], toks: &[Token], blocks: usize, b: usize) -> Key {
    let mut root = Digest::new(b"evoserve-context-chain");
    root.bytes(salt);
    let mut key = root.key();
    for j in 0..blocks {
        key = page_key(&key, 0, 0, &toks[j * b..(j + 1) * b]);
    }
    key
}

/// `spec_final`: a key's digest from its version, context, form, chain value and tail.
fn final_digest(ver: usize, ctx: usize, form: KeyForm, chain: &Key, tail: &[Token]) -> Key {
    let x = page_key(chain, 0, 1, tail);
    let tag: u64 = match form {
        KeyForm::Content => 0,
        KeyForm::Prefix => 1,
        KeyForm::Snapshot => 2,
        KeyForm::Tail => 3,
    };
    let mut digest = Digest::new(b"evoserve-context-key");
    digest.number(ver as u64);
    digest.number(ctx as u64);
    digest.number(tag);
    digest.bytes(&x.0);
    digest.key()
}

/// `spec_block_digest`: the digest of block `k` (0-based) of an appended context over the
/// tokens `s`: with `content` its own tokens alone, else the chain through it and the
/// `after` tokens past it.
fn block_digest(ver: usize, c: usize, by_content: bool, after: usize, salt: &[u8], s: &[Token], k: usize, b: usize) -> Key {
    if by_content {
        final_digest(ver, c, KeyForm::Content, &chain(salt, &s[k * b..(k + 1) * b], 1, b), &[])
    } else {
        final_digest(ver, c, KeyForm::Prefix, &chain(salt, s, k + 1, b), &s[(k + 1) * b..(k + 1) * b + after])
    }
}

/// `spec_snap_digest`: the digest of the snapshot at block-aligned depth `d` over `s`.
fn snap_digest(ver: usize, c: usize, salt: &[u8], s: &[Token], d: usize, b: usize) -> Key {
    final_digest(ver, c, KeyForm::Snapshot, &chain(salt, s, d / b, b), &[])
}

/// `spec_tail_digest`: the digest of the tail of the first `e` positions of `s` (`e` not a
/// multiple of `b`): the chain through its full blocks and the tokens of its partial block
/// (the configurations hold no input rows).
fn tail_digest(ver: usize, c: usize, salt: &[u8], s: &[Token], e: usize, b: usize) -> Key {
    let full = e / b;
    final_digest(ver, c, KeyForm::Tail, &chain(salt, s, full, b), &s[full * b..e])
}
"""

CONTEXTS_DRIVER_RS = (
    shared_drive.RUST_JSON_PARSER
    + KEY_DIGEST_RS
    + r"""
use std::collections::{BTreeMap, BTreeSet};

use evoserve_core::contexts::{
    BlockKey, Cell, ContextDecl, Contexts, Input, KeyForm, Kind, Output, RequestState, Token,
};
use evoserve_core::key::{Digest, Key, page_key};
use evoserve_core::machine::{Machine, drain};

// ---------------------------------------------------------------------------
// The TLA state in the driver's numbering (requests, groups, contexts and
// tokens by index; block indices 0-based: TLA index `k` is Rust index `k - 1`).
// ---------------------------------------------------------------------------

/// A TLA key `<<ver, context, form, tokens, salt>>`.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct TKey {
    ver: usize,
    ctx: usize,
    form: KeyForm,
    toks: Vec<Token>,
    salt: Vec<u8>,
}

/// A TLA cell: `None`, `Own` or `Ref(key)`.
#[derive(Clone, Debug, PartialEq, Eq)]
enum TCell {
    None,
    Own,
    Ref(TKey),
}

/// A TLA step record; `out` is the whole record the step leaves.
#[derive(Clone, Debug)]
struct TStep {
    bound: usize,
    placed: bool,
    fwd: bool,
    base: usize,
    top: usize,
    m: usize,
    out: Vec<Token>,
    inputs: Vec<Token>,
    /// Per context, the blocks the step's reservation made private.
    grew: Vec<Vec<usize>>,
}

#[derive(Clone, Debug)]
struct TState {
    phase: Vec<RequestState>,
    rec: Vec<Vec<Token>>,
    n: Vec<usize>,
    grp: Vec<usize>,
    tab: Vec<Vec<Vec<TCell>>>,
    live: Vec<Vec<bool>>,
    steps: Vec<Vec<TStep>>,
    shared: BTreeSet<(usize, TKey)>,
    tier: BTreeSet<TKey>,
    ver: usize,
}

impl TState {
    fn has(&self, g: usize, key: &TKey) -> bool {
        self.shared.contains(&(g, key.clone()))
    }
}

fn parse_tokens(v: &JVal) -> Vec<Token> {
    v.as_arr().iter().map(|x| x.as_usize() as Token).collect()
}

fn parse_form(s: &str) -> KeyForm {
    match s {
        "content" => KeyForm::Content,
        "prefix" => KeyForm::Prefix,
        "snapshot" => KeyForm::Snapshot,
        "tail" => KeyForm::Tail,
        other => panic!("unknown key form {other:?}"),
    }
}

fn parse_key(v: &JVal) -> TKey {
    let a = v.as_arr();
    assert_eq!(a.len(), 5, "key {v:?}");
    TKey {
        ver: a[0].as_usize(),
        ctx: a[1].as_usize(),
        form: parse_form(a[2].as_str()),
        toks: parse_tokens(&a[3]),
        salt: a[4].as_str().as_bytes().to_vec(),
    }
}

fn parse_cell(v: &JVal) -> TCell {
    match v.as_arr().len() {
        0 => TCell::None,
        1 => {
            assert_eq!(v.as_arr()[0].as_str(), "own");
            TCell::Own
        }
        _ => TCell::Ref(parse_key(v)),
    }
}

fn parse_phase(s: &str) -> RequestState {
    match s {
        "waiting" => RequestState::Waiting,
        "running" => RequestState::Running,
        "done" => RequestState::Done,
        "free" => RequestState::Free,
        other => panic!("unknown phase {other:?}"),
    }
}

fn parse_state(v: &JVal) -> TState {
    TState {
        phase: v.get("phase").as_arr().iter().map(|p| parse_phase(p.as_str())).collect(),
        rec: v.get("rec").as_arr().iter().map(parse_tokens).collect(),
        n: v.get("n").as_arr().iter().map(|x| x.as_usize()).collect(),
        grp: v.get("grp").as_arr().iter().map(|x| x.as_usize()).collect(),
        tab: v
            .get("tab")
            .as_arr()
            .iter()
            .map(|rows| {
                rows.as_arr()
                    .iter()
                    .map(|row| row.as_arr().iter().map(parse_cell).collect())
                    .collect()
            })
            .collect(),
        live: v
            .get("live")
            .as_arr()
            .iter()
            .map(|row| row.as_arr().iter().map(|x| x.as_bool()).collect())
            .collect(),
        steps: v
            .get("steps")
            .as_arr()
            .iter()
            .map(|seq| {
                seq.as_arr()
                    .iter()
                    .map(|s| TStep {
                        bound: s.get("bound").as_usize(),
                        placed: s.get("placed").as_bool(),
                        fwd: s.get("fwd").as_bool(),
                        base: s.get("base").as_usize(),
                        top: s.get("top").as_usize(),
                        m: s.get("m").as_usize(),
                        out: parse_tokens(s.get("out")),
                        inputs: parse_tokens(s.get("inputs")),
                        grew: s
                            .get("grew")
                            .as_arr()
                            .iter()
                            .map(|row| row.as_arr().iter().map(|x| x.as_usize()).collect())
                            .collect(),
                    })
                    .collect()
            })
            .collect(),
        shared: v
            .get("shared")
            .as_arr()
            .iter()
            .map(|e| {
                let a = e.as_arr();
                (a[0].as_usize(), parse_key(&a[1]))
            })
            .collect(),
        tier: v.get("tier").as_arr().iter().map(parse_key).collect(),
        ver: v.get("ver").as_usize(),
    }
}

/// Steps that ran: a prefix of the steps in flight (`LastRan`).
fn ran(steps: &[TStep]) -> usize {
    steps.iter().take_while(|s| s.fwd).count()
}

fn sum_bounds(steps: &[TStep]) -> usize {
    steps.iter().map(|s| s.bound).sum()
}

/// `DevRec(r)`: the record the steps that ran leave.
fn dev_rec(st: &TState, r: usize) -> Vec<Token> {
    let k = ran(&st.steps[r]);
    if k == 0 { st.rec[r].clone() } else { st.steps[r][k - 1].out.clone() }
}

// ---------------------------------------------------------------------------
// The digest a TLA key names (`spec_block_digest`, `spec_snap_digest`).
// ---------------------------------------------------------------------------

/// The digest of a TLA key: a content key is the block's own tokens; a prefix key the
/// tokens through its block and the context's `after` tokens past it; a snapshot key its
/// whole (block-aligned) prefix; a tail key the prefix through its last position.
fn digest(key: &TKey, decls: &[ContextDecl], b: usize) -> Key {
    let after = decls[key.ctx].after;
    match key.form {
        KeyForm::Content => block_digest(key.ver, key.ctx, true, 0, &key.salt, &key.toks, 0, b),
        KeyForm::Prefix => {
            let blocks = (key.toks.len() - after) / b;
            assert_eq!(blocks * b + after, key.toks.len(), "prefix key off a block boundary");
            block_digest(key.ver, key.ctx, false, after, &key.salt, &key.toks, blocks - 1, b)
        }
        KeyForm::Snapshot => {
            assert_eq!(key.toks.len() % b, 0, "snapshot key off a block boundary");
            snap_digest(key.ver, key.ctx, &key.salt, &key.toks, key.toks.len(), b)
        }
        KeyForm::Tail => {
            assert_ne!(key.toks.len() % b, 0, "tail key on a block boundary");
            tail_digest(key.ver, key.ctx, &key.salt, &key.toks, key.toks.len(), b)
        }
    }
}

/// An output with its list fields in a canonical order: the outputs state sets, not
/// sequences, of cells, digests and requests.
fn canon(o: Output) -> Output {
    match o {
        Output::Admitted { request, group, prefix, mut mapped, mut live, mut cloned } => {
            mapped.sort();
            live.sort();
            cloned.sort();
            Output::Admitted { request, group, prefix, mapped, live, cloned }
        }
        Output::TailKept { request, tokens, mut published } => {
            published.sort_by_key(|(c, k, _)| (*c, *k));
            Output::TailKept { request, tokens, published }
        }
        Output::Committed { request, committed_pos, done, mut published, mut released } => {
            published.sort_by_key(|(c, k, _)| (*c, *k));
            released.sort();
            Output::Committed { request, committed_pos, done, published, released }
        }
        Output::Withdrawn { request, steps, mut released, mut dropped } => {
            released.sort();
            dropped.sort();
            Output::Withdrawn { request, steps, released, dropped }
        }
        Output::Discarded { request, mut released } => {
            released.sort();
            Output::Discarded { request, released }
        }
        Output::Preempted { request, mut released } => {
            released.sort();
            Output::Preempted { request, released }
        }
        Output::FaultRecovered { mut reset, mut kept, mut released } => {
            reset.sort();
            kept.sort();
            released.sort();
            Output::FaultRecovered { reset, kept, released }
        }
        Output::Replaced { ver, mut reset } => {
            reset.sort();
            Output::Replaced { ver, reset }
        }
        Output::MovedGroup { request, from, to, mut copied } => {
            copied.sort();
            Output::MovedGroup { request, from, to, copied }
        }
        other => other,
    }
}

// ---------------------------------------------------------------------------
// The replay of one behaviour
// ---------------------------------------------------------------------------

struct Driver {
    m: Contexts,
    decls: Vec<ContextDecl>,
    b: usize,
    max_len: usize,
    groups: usize,
    homes: Vec<usize>,
    prompts: Vec<Vec<Token>>,
    /// Per TLA request, its isolation key.
    salts: Vec<Vec<u8>>,
    /// Per TLA request, whether it skips reading the prefix cache (`SkipReading`).
    skips: Vec<bool>,
    /// Per TLA request, whether it writes nothing to the prefix cache (`NoWrite`).
    no_writes: Vec<bool>,
    /// TLA request -> Rust slot.
    slot: Vec<usize>,
    /// Per TLA request, the `top` of the `Picked` output of each step in flight (`asked`).
    asked: Vec<Vec<usize>>,
    /// The identities the driver named for the pool's blocks, by `(group, digest)`.
    ids: BTreeMap<(usize, Key), usize>,
    next_id: usize,
    /// The `BlockKey` the Rust machine published under each TLA key.
    published: BTreeMap<TKey, BlockKey>,
    /// How often the replay reached each behaviour of note (its coverage).
    cover: BTreeMap<&'static str, usize>,
}

impl Driver {
    fn new(meta: &JVal, decls: &[ContextDecl]) -> Self {
        let b = meta.get("b").as_usize();
        let max_len = meta.get("max_len").as_usize();
        let groups = meta.get("groups").as_arr().len();
        let m = Contexts::new(
            b,
            max_len,
            meta.get("max_bound").as_usize(),
            meta.get("max_in_flight").as_usize(),
            decls.to_vec(),
            groups,
        );
        let homes: Vec<usize> = meta.get("homes").as_arr().iter().map(|x| x.as_usize()).collect();
        let prompts: Vec<Vec<Token>> = meta.get("prompts").as_arr().iter().map(parse_tokens).collect();
        let salts: Vec<Vec<u8>> = meta.get("salts").as_arr().iter().map(|x| x.as_str().as_bytes().to_vec()).collect();
        let skips: Vec<bool> = meta.get("skips").as_arr().iter().map(|x| x.as_bool()).collect();
        let no_writes: Vec<bool> = meta.get("no_writes").as_arr().iter().map(|x| x.as_bool()).collect();
        let n = homes.len();
        Self {
            m,
            decls: decls.to_vec(),
            b,
            max_len,
            groups,
            homes,
            prompts,
            salts,
            skips,
            no_writes,
            slot: (0..n).collect(),
            asked: vec![Vec::new(); n],
            ids: BTreeMap::new(),
            next_id: 0,
            published: BTreeMap::new(),
            cover: BTreeMap::new(),
        }
    }

    fn note(&mut self, what: &'static str, reached: bool) {
        if reached {
            *self.cover.entry(what).or_default() += 1;
        }
    }

    fn digest(&self, key: &TKey) -> Key {
        digest(key, &self.decls, self.b)
    }

    fn ni(&self) -> usize {
        self.m.num_indices()
    }

    fn rust_cell(&self, cell: &TCell) -> Cell {
        match cell {
            TCell::None => Cell::Empty,
            TCell::Own => Cell::Own,
            TCell::Ref(key) => Cell::Shared(self.digest(key)),
        }
    }

    /// The `BlockKey` the pool states for a TLA key: the one the Rust machine published, or
    /// (for a key published before by another group's request and never stated here) its
    /// executable identity alone.
    fn block_key(&self, key: &TKey) -> BlockKey {
        match self.published.get(key) {
            Some(k) => k.clone(),
            None => BlockKey::stated(key.ver, key.ctx, key.form, self.digest(key)),
        }
    }

    /// Takes `input`, drains every output, and asserts they equal `want` (as sets of cells,
    /// digests and requests).
    fn expect(&mut self, input: Input, want: Vec<Output>, ctx: &str) -> Vec<Output> {
        let shown = format!("{input:?}");
        self.m.take(input);
        let got = drain(&mut self.m);
        let gc: Vec<Output> = got.iter().cloned().map(canon).collect();
        let wc: Vec<Output> = want.into_iter().map(canon).collect();
        assert_eq!(gc, wc, "{ctx}: outputs of {shown}");
        got
    }

    /// The non-empty cells of TLA request `r` in `st` (`(context, index)`).
    fn held(&self, st: &TState, r: usize) -> Vec<(usize, usize)> {
        let mut out = Vec::new();
        for (c, row) in st.tab[r].iter().enumerate() {
            for (k, cell) in row.iter().enumerate() {
                if *cell != TCell::None {
                    out.push((c, k));
                }
            }
        }
        out
    }

    /// The cells of TLA request `r` private in `pre` and empty in `post`.
    fn emptied(&self, pre: &TState, post: &TState, r: usize) -> Vec<(usize, usize)> {
        let mut out = Vec::new();
        for (c, row) in pre.tab[r].iter().enumerate() {
            for (k, cell) in row.iter().enumerate() {
                if *cell == TCell::Own && post.tab[r][c][k] == TCell::None {
                    out.push((c, k));
                }
            }
        }
        out
    }

    /// Asserts the executable post-state of the Rust machine is the TLA state `st`, and that
    /// `Contexts::check` holds.
    fn compare(&self, st: &TState, ctx: &str) {
        let m = &self.m;
        assert_eq!(m.version(), st.ver, "{ctx}: ver");
        assert_eq!(m.requests().len(), st.phase.len(), "{ctx}: request slots");

        for r in 0..st.phase.len() {
            let s = self.slot[r];
            let q = &m.requests()[s];
            assert_eq!(q.state, st.phase[r], "{ctx}: phase of r{r} (slot {s})");
            // A forgotten slot's record goes in Rust; the TLA slot keeps the ended one.
            if st.phase[r] != RequestState::Free {
                assert_eq!(q.rec, st.rec[r], "{ctx}: rec of r{r}");
            }
            assert_eq!(q.n, st.n[r], "{ctx}: n of r{r}");
            assert_eq!(q.group, st.grp[r], "{ctx}: grp of r{r}");

            for (c, row) in st.tab[r].iter().enumerate() {
                assert_eq!(q.tab[c].len(), row.len(), "{ctx}: indices of r{r} context {c}");
                for (k, cell) in row.iter().enumerate() {
                    assert_eq!(q.tab[c][k], self.rust_cell(cell), "{ctx}: tab of r{r} ({c}, {k}) = {cell:?}");
                }
                assert_eq!(q.live[c], st.live[r][c], "{ctx}: live of r{r} context {c}");
            }

            let steps = &st.steps[r];
            assert_eq!(q.steps.len(), steps.len(), "{ctx}: steps of r{r}");
            assert_eq!(self.asked[r].len(), steps.len(), "{ctx}: asked of r{r}");
            for (j, (t, s)) in steps.iter().zip(q.steps.iter()).enumerate() {
                let at = format!("{ctx}: step {j} of r{r}");
                assert_eq!(s.bound, t.bound, "{at}: bound");
                assert_eq!(s.placed, t.placed, "{at}: placed");
                assert_eq!(s.forwarded, t.fwd, "{at}: forwarded");
                assert_eq!(s.base, t.base, "{at}: base");
                assert_eq!(s.top, t.top, "{at}: top");
                assert_eq!(s.committed_pos, t.m, "{at}: committed");
                assert_eq!(s.asked, self.asked[r][j], "{at}: asked");
                // Rust keeps the tokens a step adds to the record before it.
                let prev = if j == 0 { &st.rec[r] } else { &steps[j - 1].out };
                if t.fwd {
                    let mut record = prev.clone();
                    record.extend_from_slice(&s.out);
                    assert_eq!(record, t.out, "{at}: out");
                } else {
                    assert!(s.out.is_empty() && t.out.is_empty(), "{at}: out before it ran");
                }
            }
        }

        // The catalogue: every group's (digest, key) under the TLA keys, with the identities
        // the driver named.
        let want: BTreeMap<(usize, Key), &TKey> =
            st.shared.iter().map(|(g, key)| ((*g, self.digest(key)), key)).collect();
        assert_eq!(want.len(), st.shared.len(), "{ctx}: two TLA keys under one digest");
        let mut got: BTreeSet<(usize, Key)> = BTreeSet::new();
        for g in 0..self.groups {
            for (d, e) in m.shared_blocks(g) {
                let Some(key) = want.get(&(g, d)) else {
                    panic!("{ctx}: Rust group {g} knows {} the TLA state lacks", d.hex());
                };
                assert_eq!((e.ver, e.ctx, e.form), (key.ver, key.ctx, key.form), "{ctx}: entry {key:?}");
                assert_eq!(e.id, self.ids.get(&(g, d)).copied(), "{ctx}: identity of {key:?}");
                got.insert((g, d));
            }
        }
        let want_set: BTreeSet<(usize, Key)> = want.keys().copied().collect();
        assert_eq!(got, want_set, "{ctx}: catalogue");

        // The host tier: the digests of the TLA tier's keys.
        let want_tier: BTreeSet<Key> = st.tier.iter().map(|key| self.digest(key)).collect();
        let got_tier: BTreeSet<Key> = m.tier_blocks().into_iter().map(|(d, _)| d).collect();
        assert_eq!(got_tier, want_tier, "{ctx}: tier");

        if let Err(e) = m.check() {
            panic!("{ctx}: Contexts::check failed: {e}");
        }
    }

    /// The expected outcome of TLA `Commit(r)`: the snapshots the TLA step took, the
    /// `Committed` output, the keys of the cells it publishes, and whether a window dropped a
    /// cell. Recomputes TLA's `Commit` over the pre-state and checks the table it gives against
    /// the post-state's.
    fn commit(&self, pre: &TState, post: &TState, r: usize, ctx: &str) -> (Vec<usize>, Output, Vec<(usize, usize, TKey)>, bool, bool, bool) {
        let b = self.b as i64;
        let nc = self.decls.len();
        let ni = self.ni();
        let steps = &pre.steps[r];
        let s = &steps[0];
        let rest = &steps[1..];
        let g = pre.grp[r];
        let ver = pre.ver;
        let r2 = &s.out;
        let kept = s.m as i64;
        let done = r2.len() >= self.max_len;

        let reserved = |c: usize| -> i64 {
            kept + sum_bounds(rest) as i64 + if rest.is_empty() { 0 } else { self.decls[c].ahead as i64 }
        };
        // TLA index `k + 1` left the window.
        let passed = |c: usize, k: usize| -> bool {
            let w = self.decls[c].window as i64;
            w > 0 && (k as i64 + 1) * b <= kept - w
        };
        let append = |c: usize| self.decls[c].kind == Kind::Append;
        let cell = |c: usize, k: usize| &pre.tab[r][c][k];
        let dropped = |c: usize, k: usize| {
            append(c) && *cell(c, k) == TCell::Own && ((k as i64) * b >= reserved(c) || passed(c, k))
        };
        let unheld = |c: usize, k: usize| append(c) && matches!(cell(c, k), TCell::Ref(_)) && passed(c, k);
        // A block the kept positions newly fill (an earlier commit's duplicate stays as it is). A
        // request of `NoWrite` keeps the blocks it fills as its own.
        let n = pre.n[r] as i64;
        let full = |c: usize, k: usize| {
            append(c)
                && *cell(c, k) == TCell::Own
                && (k as i64 + 1) * b > n
                && (k as i64 + 1) * b <= kept
                && !passed(c, k)
                && !self.no_writes[r]
        };
        // Every key the request publishes is named under its own salt.
        let salt = self.salts[r].clone();
        let pub_key = |c: usize, k: usize| -> TKey {
            let bu = self.b;
            if self.decls[c].by_content {
                TKey { ver, ctx: c, form: KeyForm::Content, toks: r2[k * bu..(k + 1) * bu].to_vec(), salt: salt.clone() }
            } else {
                TKey {
                    ver,
                    ctx: c,
                    form: KeyForm::Prefix,
                    toks: r2[..(k + 1) * bu + self.decls[c].after].to_vec(),
                    salt: salt.clone(),
                }
            }
        };

        // The deepest block boundary the step crossed and committed.
        let crossed = (s.m / self.b) * self.b;
        let boundary = if crossed > s.base { crossed } else { 0 };
        let snap_key = |c: usize| -> TKey {
            assert_eq!(s.inputs[..boundary], r2[..boundary], "{ctx}: inputs and record differ below the boundary");
            TKey { ver, ctx: c, form: KeyForm::Snapshot, toks: s.inputs[..boundary].to_vec(), salt: salt.clone() }
        };

        // The snapshots TLA took: a snapshot cell at the boundary, or (the request ending) a
        // snapshot entry the step added. A snapshot the group knew already leaves no trace in
        // the post-state of a request that ends, and the driver does not list it.
        let mut snaps: Vec<usize> = Vec::new();
        if boundary > 0 {
            for c in (0..nc).filter(|&c| !append(c)) {
                let key = snap_key(c);
                let took = if done {
                    post.has(g, &key) && !pre.has(g, &key)
                } else {
                    post.tab[r][c][boundary / self.b - 1] == TCell::Ref(key)
                };
                if took {
                    snaps.push(c);
                }
            }
        }

        // The cells TLA gives the request when it does not end.
        let mut table: Vec<Vec<TCell>> = pre.tab[r].clone();
        for c in 0..nc {
            for k in 0..ni {
                table[c][k] = if snaps.contains(&c) && (k + 1) * self.b == boundary {
                    TCell::Ref(snap_key(c))
                } else if append(c) && (dropped(c, k) || unheld(c, k)) {
                    TCell::None
                } else if full(c, k) && !pre.has(g, &pub_key(c, k)) {
                    TCell::Ref(pub_key(c, k))
                } else {
                    cell(c, k).clone()
                };
            }
        }
        if !done {
            assert_eq!(table, post.tab[r], "{ctx}: the driver's Commit disagrees with TLC's table");
        }

        // The cells handed the pool under their keys, and released cells. Every block the kept
        // positions newly fill and every snapshot taken goes to the pool, a duplicate (its key
        // the group knows) too; the group gains the keys it did not know.
        let mut published: Vec<(usize, usize, TKey)> = Vec::new();
        let mut released: Vec<(usize, usize)> = Vec::new();
        let mut duplicated = false;
        let mut window = false;
        for c in 0..nc {
            for k in 0..ni {
                window |= *cell(c, k) != TCell::None && append(c) && passed(c, k);
                if full(c, k) {
                    let key = pub_key(c, k);
                    duplicated |= pre.has(g, &key);
                    published.push((c, k, key));
                }
                if dropped(c, k) || unheld(c, k) {
                    released.push((c, k));
                } else if done && table[c][k] != TCell::None {
                    released.push((c, k));
                }
            }
            if snaps.contains(&c) {
                let key = snap_key(c);
                let idx = boundary / self.b - 1;
                duplicated |= pre.has(g, &key);
                published.push((c, idx, key));
            }
        }

        // The group gains exactly the keys published.
        let mut gained = pre.shared.clone();
        for (_, _, key) in &published {
            gained.insert((g, key.clone()));
        }
        assert_eq!(gained, post.shared, "{ctx}: the driver's Commit disagrees with TLC's catalogue");

        let out = Output::Committed {
            request: self.slot[r],
            committed_pos: s.m,
            done,
            published: published
                .iter()
                .map(|(c, k, key)| (*c, *k, BlockKey::stated(key.ver, key.ctx, key.form, self.digest(key))))
                .collect(),
            released,
        };
        // The contexts the driver lists: those TLA took at a crossed boundary; at none, every
        // overwritten context, as the serving machine lists them on every commit (TLA's `listed`
        // is any set there, its snapshots none), unless the request writes nothing.
        let listed: Vec<usize> = if boundary == 0 && !self.no_writes[r] {
            (0..nc).filter(|&c| !append(c)).collect()
        } else {
            snaps.clone()
        };
        let drafts = boundary == 0 && (s.top / self.b) * self.b > s.base && (0..nc).any(|c| !append(c));
        (listed, out, published, window, drafts, duplicated)
    }

    /// Replays one TLA step from `pre` to `post`.
    fn step(&mut self, act: &str, v: &JVal, pre: &TState, post: &TState, ctx: &str) {
        let r = v.try_get("r").map(|x| x.as_usize());
        let s = r.map(|r| self.slot[r]);
        match act {
            "Admit" => {
                let (r, s) = (r.unwrap(), s.unwrap());
                // An admission maps shared cells and clones, into the private cell after the
                // block boundary it starts past, the tail every context holds there.
                let e = post.n[r];
                let mut mapped = Vec::new();
                let mut cloned = Vec::new();
                for (c, row) in post.tab[r].iter().enumerate() {
                    for (k, cell) in row.iter().enumerate() {
                        match cell {
                            TCell::Ref(key) => mapped.push((c, k, self.digest(key))),
                            TCell::Own => {
                                let key = TKey {
                                    ver: pre.ver,
                                    ctx: c,
                                    form: KeyForm::Tail,
                                    toks: pre.rec[r][..e].to_vec(),
                                    salt: self.salts[r].clone(),
                                };
                                assert!(pre.has(pre.grp[r], &key), "{ctx}: a clone of a tail the group lacks");
                                cloned.push((c, k, self.digest(&key)));
                            }
                            TCell::None => {}
                        }
                    }
                }
                let live = (0..self.decls.len()).filter(|&c| self.decls[c].kind == Kind::Overwrite).collect();
                let tail_hit = !cloned.is_empty();
                let want = Output::Admitted { request: s, group: pre.grp[r], prefix: e, mapped, live, cloned };
                self.expect(Input::Admit { request: s }, vec![want], ctx);
                self.note("hit", e > 0);
                self.note("tailHit", tail_hit);
            }
            "Pick" => {
                let (r, s) = (r.unwrap(), s.unwrap());
                let bound = post.steps[r].last().expect("a picked step").bound;
                let base = pre.n[r] + sum_bounds(&pre.steps[r]);
                let top = base + bound;
                let reserve = (0..self.decls.len())
                    .filter(|&c| self.decls[c].kind == Kind::Append)
                    .map(|c| (c, top + self.decls[c].ahead))
                    .collect();
                let got = self.expect(Input::Pick { request: s, bound }, vec![Output::Picked { request: s, base, top, reserve }], ctx);
                let Output::Picked { top, .. } = got[0] else { unreachable!() };
                self.asked[r].push(top);
            }
            "Import" => {
                // The positions another host computed, through `top`, as one step.
                let (r, s) = (r.unwrap(), s.unwrap());
                let bound = post.steps[r].last().expect("an imported step").bound;
                let base = pre.n[r];
                let top = base + bound;
                let reserve = (0..self.decls.len())
                    .filter(|&c| self.decls[c].kind == Kind::Append)
                    .map(|c| (c, top + self.decls[c].ahead))
                    .collect();
                let got = self.expect(Input::Import { request: s, through: top }, vec![Output::Picked { request: s, base, top, reserve }], ctx);
                let Output::Picked { top, .. } = got[0] else { unreachable!() };
                self.asked[r].push(top);
                self.note("imported", true);
            }
            "Placed" => {
                let (r, s) = (r.unwrap(), s.unwrap());
                let i = pre.steps[r].iter().position(|t| !t.placed).expect("an unplaced step");
                let through = self.asked[r][i];
                self.expect(Input::Placed { request: s, through }, vec![Output::Placed { request: s, through }], ctx);
            }
            "Forward" => {
                let (r, s) = (r.unwrap(), s.unwrap());
                let i = ran(&pre.steps[r]);
                let t = &post.steps[r][i];
                let dev = dev_rec(pre, r);
                // The tokens the step's record holds past the device's: none when that reaches
                // past the bound.
                let tokens = if t.top < dev.len() {
                    assert_eq!(t.out, dev, "{ctx}: a step behind the record changed it");
                    Vec::new()
                } else {
                    assert_eq!(t.out[..dev.len()], dev[..], "{ctx}: the step's record extends the device's");
                    t.out[dev.len()..].to_vec()
                };
                self.expect(Input::Forward { request: s, tokens }, vec![Output::Forwarded { request: s }], ctx);
            }
            "Commit" => {
                let (r, s) = (r.unwrap(), s.unwrap());
                let (snapshots, want, keys, window, drafts, duplicated) = self.commit(pre, post, r, ctx);
                let snapped = matches!(&want, Output::Committed { published, .. }
                    if published.iter().any(|(c, _, _)| self.decls[*c].kind == Kind::Overwrite));
                self.note("draftBoundary", drafts);
                let s0 = &pre.steps[r][0];
                self.note("rejected", s0.top > pre.rec[r].len() && s0.m < s0.top);
                self.note("window", window);
                let got = self.expect(Input::Commit { request: s, snapshots }, vec![want], ctx);
                let Output::Committed { published, released, done, .. } = &got[0] else { unreachable!() };
                self.note("published", !published.is_empty());
                self.note("deduplicated", duplicated);
                self.note("snapshot", snapped);
                self.note("released", !released.is_empty());
                self.note("ended", *done);
                for (c, k, bk) in published {
                    let (_, _, key) = keys.iter().find(|(c2, k2, _)| c2 == c && k2 == k).expect("published cell");
                    self.published.insert(key.clone(), bk.clone());
                }
                if *done {
                    self.asked[r].clear();
                } else {
                    self.asked[r].remove(0);
                }
            }
            "KeepTail" => {
                // The tails the TLA step added to the catalogue: the partial block of each
                // context the group did not know, under the request's own tail key.
                let (r, s) = (r.unwrap(), s.unwrap());
                let n = pre.n[r];
                let g = pre.grp[r];
                let mut published = Vec::new();
                let mut keys = Vec::new();
                for (gg, key) in post.shared.difference(&pre.shared) {
                    assert_eq!((*gg, key.form), (g, KeyForm::Tail), "{ctx}: KeepTail added {key:?}");
                    assert_eq!(key.toks, pre.rec[r][..n], "{ctx}: a tail of other tokens");
                    published.push((key.ctx, n / self.b, BlockKey::stated(key.ver, key.ctx, key.form, self.digest(key))));
                    keys.push(key.clone());
                }
                let want = Output::TailKept { request: s, tokens: n % self.b, published };
                let got = self.expect(Input::KeepTail { request: s }, vec![want], ctx);
                let Output::TailKept { published, .. } = &got[0] else { unreachable!() };
                self.note("tailed", !published.is_empty());
                for (c, _, bk) in published {
                    let key = keys.iter().find(|key| key.ctx == *c).expect("published tail");
                    self.published.insert(key.clone(), bk.clone());
                }
            }
            "Discard" => {
                let (r, s) = (r.unwrap(), s.unwrap());
                let released = self.held(pre, r);
                self.expect(Input::Discard { request: s }, vec![Output::Discarded { request: s, released }], ctx);
                self.asked[r].clear();
            }
            "Withdraw" => {
                let (r, s) = (r.unwrap(), s.unwrap());
                // What the unplaced reservations grew waits for the pool's answer: those cells
                // are dropped, every other one emptied is released (all of them when every step
                // is placed).
                let unplaced = pre.steps[r].iter().position(|t| !t.placed).unwrap_or(pre.steps[r].len());
                let grown = |c: usize, k: usize| pre.steps[r][unplaced..].iter().any(|t| t.grew[c].contains(&k));
                let (dropped, released): (Vec<_>, Vec<_>) =
                    self.emptied(pre, post, r).into_iter().partition(|(c, k)| grown(*c, *k));
                self.expect(Input::Withdraw { request: s }, vec![Output::Withdrawn { request: s, steps: 1, released, dropped }], ctx);
                self.asked[r].pop();
            }
            "Short" => {
                let (r, s) = (r.unwrap(), s.unwrap());
                let keep = pre.steps[r].iter().position(|t| !t.placed).expect("an unplaced step");
                let steps = pre.steps[r].len() - keep;
                // The pool gave up what the unplaced reservations grew: those cells are
                // dropped, every other one emptied is released.
                let grown = |c: usize, k: usize| pre.steps[r][keep..].iter().any(|t| t.grew[c].contains(&k));
                let (dropped, released): (Vec<_>, Vec<_>) =
                    self.emptied(pre, post, r).into_iter().partition(|(c, k)| grown(*c, *k));
                self.expect(Input::Short { request: s }, vec![Output::Withdrawn { request: s, steps, released, dropped }], ctx);
                self.asked[r].truncate(keep);
            }
            "Preempt" => {
                let (r, s) = (r.unwrap(), s.unwrap());
                let released = self.held(pre, r);
                self.expect(Input::Preempt { request: s }, vec![Output::Preempted { request: s, released }], ctx);
            }
            "Forget" => {
                let s = s.unwrap();
                self.expect(Input::Forget { request: s }, vec![Output::Forgotten { request: s }], ctx);
            }
            "AddRequest" => {
                let r = r.unwrap();
                let home = self.homes[r];
                let prompt = self.prompts[r].clone();
                let salt = self.salts[r].clone();
                let skip_reading_prefix_cache = self.skips[r];
                let no_write = self.no_writes[r];
                // Rust reuses its lowest free slot: the driver follows TLA request `r` there,
                // and the forgotten TLA request that held it to `r`'s former slot.
                let s2 = (0..self.m.requests().len())
                    .find(|&i| self.m.requests()[i].state == RequestState::Free)
                    .unwrap_or_else(|| panic!("{ctx}: no free Rust slot"));
                self.expect(
                    Input::AddRequest { home, prompt, inputs: Vec::new(), salt, skip_reading_prefix_cache, no_write },
                    vec![Output::Added { request: s2 }],
                    ctx,
                );
                let r2 = self.slot.iter().position(|&x| x == s2).expect("slot owner");
                assert_eq!(pre.phase[r2], RequestState::Free, "{ctx}: the reused slot's TLA request");
                self.slot.swap(r, r2);
            }
            "Learned" => {
                let g = v.get("g").as_usize();
                let key = parse_key(v.get("key"));
                let d = self.digest(&key);
                let block = self.next_id;
                self.next_id += 1;
                let bk = self.block_key(&key);
                self.expect(Input::Learned { group: g, block, key: bk }, vec![Output::Learned { group: g, block, digest: d }], ctx);
                self.ids.insert((g, d), block);
            }
            "Load" => {
                let g = v.get("g").as_usize();
                let key = parse_key(v.get("key"));
                let d = self.digest(&key);
                let block = self.next_id;
                self.next_id += 1;
                self.expect(Input::Load { group: g, block, digest: d }, vec![Output::Loaded { group: g, block, digest: d }], ctx);
                self.ids.insert((g, d), block);
            }
            "TierLearned" => {
                let key = parse_key(v.get("key"));
                let d = self.digest(&key);
                let bk = self.block_key(&key);
                self.expect(Input::TierLearned { key: bk }, vec![Output::TierLearned { digest: d }], ctx);
            }
            "Reclaim" | "Store" | "Demote" => {
                let g = v.get("g").as_usize();
                let key = parse_key(v.get("key"));
                let d = self.digest(&key);
                let block = match self.ids.get(&(g, d)) {
                    Some(&id) => id,
                    None => {
                        // The pool names the block before it can name it a victim: a TLA
                        // stutter that binds an identity to the entry the layer knows.
                        let id = self.next_id;
                        self.next_id += 1;
                        let bk = self.block_key(&key);
                        self.expect(Input::Learned { group: g, block: id, key: bk }, vec![Output::Learned { group: g, block: id, digest: d }], ctx);
                        self.ids.insert((g, d), id);
                        self.compare(pre, &format!("{ctx} (binding)"));
                        id
                    }
                };
                match act {
                    "Store" => {
                        self.expect(Input::Store { group: g, block }, vec![Output::Stored { group: g, block, digest: d }], ctx);
                    }
                    "Demote" => {
                        self.expect(Input::Demote { block }, vec![Output::Demoted { group: g, block, digest: d }], ctx);
                        self.ids.remove(&(g, d));
                    }
                    _ => {
                        self.expect(Input::Reclaim { block }, vec![Output::Reclaimed { group: g, block, digest: d }], ctx);
                        self.ids.remove(&(g, d));
                    }
                }
            }
            "Fault" => {
                let g = v.get("g").as_usize();
                let has_ow = self.decls.iter().any(|d| d.kind == Kind::Overwrite);
                let (mut reset, mut kept, mut released) = (Vec::new(), Vec::new(), Vec::new());
                for r in 0..pre.phase.len() {
                    let lost = pre.phase[r] == RequestState::Running && !pre.steps[r].is_empty() && pre.grp[r] == g;
                    if !lost {
                        continue;
                    }
                    let s = self.slot[r];
                    if ran(&pre.steps[r]) > 0 && has_ow {
                        reset.push(s);
                        released.extend(self.held(pre, r).into_iter().map(|(c, k)| (s, c, k)));
                    } else {
                        kept.push(s);
                        released.extend(self.emptied(pre, post, r).into_iter().map(|(c, k)| (s, c, k)));
                    }
                    self.asked[r].clear();
                }
                self.expect(Input::Fault { group: g }, vec![Output::FaultRecovered { reset, kept, released }], ctx);
            }
            "Replace" => {
                let reset = (0..pre.phase.len())
                    .filter(|&r| pre.phase[r] == RequestState::Running)
                    .map(|r| self.slot[r])
                    .collect();
                self.expect(Input::Replace { decls: None }, vec![Output::Replaced { ver: pre.ver + 1, reset }], ctx);
            }
            "Move" => {
                let (r, s) = (r.unwrap(), s.unwrap());
                let g2 = v.get("g").as_usize();
                let mut copied: BTreeSet<Key> = BTreeSet::new();
                if pre.phase[r] == RequestState::Running {
                    for row in &pre.tab[r] {
                        for cell in row {
                            if let TCell::Ref(key) = cell {
                                if !pre.has(g2, key) {
                                    copied.insert(self.digest(key));
                                }
                            }
                        }
                    }
                }
                self.note("copied", !copied.is_empty());
                let want = Output::MovedGroup { request: s, from: pre.grp[r], to: g2, copied: copied.into_iter().collect() };
                self.expect(Input::MoveGroup { request: s, group: g2 }, vec![want], ctx);
            }
            other => panic!("{ctx}: unhandled Contexts.tla action {other:?}"),
        }
    }
}

fn main() {
    let path = std::env::args().nth(1).expect("JSON path");
    let raw = std::fs::read_to_string(&path).expect("read JSON");
    let root = JParser::new(&raw).parse();
    let cfg = root.get("config").as_str().to_owned();
    let meta = root.get("meta");
    let traces = root.get("traces").as_arr();

    let decls: Vec<ContextDecl> = meta
        .get("contexts")
        .as_arr()
        .iter()
        .map(|c| {
            let kind = match c.get("kind").as_str() {
                "append" => Kind::Append,
                "overwrite" => Kind::Overwrite,
                other => panic!("unknown kind {other:?}"),
            };
            ContextDecl::new(c.get("name").as_str(), kind, c.get("window").as_usize(), c.get("by_content").as_bool())
                .ahead(c.get("ahead").as_usize())
                .after(c.get("after").as_usize())
        })
        .collect();

    let mut steps_total = 0usize;
    let mut actions: BTreeMap<String, usize> = BTreeMap::new();
    let mut cover: BTreeMap<&'static str, usize> = BTreeMap::new();
    for (ti, tr) in traces.iter().enumerate() {
        let steps = tr.as_arr();
        let mut d = Driver::new(meta, &decls);

        // TLA requests start waiting: they arrive in Rust first, in slots `0 ..`.
        let init = parse_state(steps[0].get("s"));
        let ctx0 = format!("{cfg} trace#{ti} Init");
        for r in 0..init.phase.len() {
            assert_eq!(init.rec[r], d.prompts[r], "{ctx0}: prompt of r{r}");
            assert_eq!(init.grp[r], d.homes[r], "{ctx0}: home of r{r}");
            let (home, prompt, salt) = (d.homes[r], d.prompts[r].clone(), d.salts[r].clone());
            let skip_reading_prefix_cache = d.skips[r];
            let no_write = d.no_writes[r];
            d.expect(
                Input::AddRequest { home, prompt, inputs: Vec::new(), salt, skip_reading_prefix_cache, no_write },
                vec![Output::Added { request: r }],
                &ctx0,
            );
        }
        d.compare(&init, &ctx0);

        let mut pre = init;
        for (si, v) in steps.iter().enumerate().skip(1) {
            let act = v.get("act").as_str();
            let post = parse_state(v.get("s"));
            let ctx = format!("{cfg} trace#{ti} step#{si} {act}");
            d.step(act, v, &pre, &post, &ctx);
            d.compare(&post, &ctx);
            *actions.entry(act.to_owned()).or_default() += 1;
            steps_total += 1;
            pre = post;
        }
        for (what, n) in &d.cover {
            *cover.entry(what).or_default() += n;
        }
    }

    let shown: Vec<String> = actions.iter().map(|(a, n)| format!("{a}:{n}")).collect();
    let reached: Vec<String> = cover.iter().map(|(a, n)| format!("{a}:{n}")).collect();
    println!(
        "ok    tlc->rust context-layer {cfg}: {} traces, {} steps, {} actions ({}), 0 mismatches; reached {}",
        traces.len(),
        steps_total,
        actions.len(),
        shown.join(" "),
        reached.join(" "),
    );
}
"""
)


def rustc_lib(
    src: Path, out: Path, deps_tuple: tuple[Path, Path, Path, Path]
) -> list[str]:
    """The `rustc` command compiling the isolated `evoserve_core` crate."""
    deps, vstd_rlib, builtin_rlib, macros_so = deps_tuple
    return [
        tool_paths.find_rustc(),
        "--edition=2024",
        "-C",
        "panic=abort",
        "--crate-type=rlib",
        "--crate-name=evoserve_core",
        "-Awarnings",
        "-L",
        f"dependency={deps}",
        "--extern",
        f"vstd={vstd_rlib}",
        "--extern",
        f"verus_builtin={builtin_rlib}",
        "--extern",
        f"verus_builtin_macros={macros_so}",
        str(src),
        "-o",
        str(out),
    ]


def compile_driver(
    tmp_path: Path, deps_tuple: tuple[Path, Path, Path, Path]
) -> Path:
    """Compiles the isolated `evoserve_core` crate and the replay driver."""
    deps = deps_tuple[0]
    src_dir = tmp_path / "src"
    shared_hazards.copy_core_subset(("contexts",), src_dir)

    core_rlib = tmp_path / "libevoserve_core.rlib"
    res = subprocess.run(
        rustc_lib(src_dir / "lib.rs", core_rlib, deps_tuple),
        capture_output=True,
        text=True,
    )
    if res.returncode != 0:
        raise RuntimeError(f"compiling evoserve_core failed:\n{res.stderr}")

    drv_src = tmp_path / "driver.rs"
    drv_src.write_text(CONTEXTS_DRIVER_RS)
    drv_bin = tmp_path / "driver"
    res = subprocess.run(
        [
            tool_paths.find_rustc(),
            "--edition=2024",
            "-C",
            "panic=abort",
            "-C",
            "opt-level=1",
            "--crate-type=bin",
            "-Awarnings",
            "-L",
            f"dependency={deps}",
            "-L",
            f"dependency={tmp_path}",
            "--extern",
            f"evoserve_core={core_rlib}",
            str(drv_src),
            "-o",
            str(drv_bin),
        ],
        capture_output=True,
        text=True,
    )
    if res.returncode != 0:
        raise RuntimeError(f"compiling the replay driver failed:\n{res.stderr}")
    return drv_bin


def run_config(
    cfg: str,
    drv_bin: Path,
    tmp_path: Path,
    num: int,
    depth: int,
    seed: int,
) -> tuple[bool, str]:
    """Simulates `cfg` with TLC and replays every behaviour on the driver."""
    try:
        meta = config_meta(cfg)
        norm = Normalizer(meta)
        traces = [
            norm.trace(trace)
            for trace in simulate_config(cfg, num=num, depth=depth, seed=seed)
        ]
        json_path = tmp_path / f"{cfg}.json"
        json_path.write_text(
            json.dumps({"config": cfg, "meta": meta, "traces": traces})
        )
        res = subprocess.run(
            [str(drv_bin), str(json_path)],
            capture_output=True,
            text=True,
            timeout=600,
        )
    except Exception as exc:  # noqa: BLE001 - reported as the config's failure
        return False, f"FAIL  tlc->rust context-layer {cfg}: {exc}"
    if res.returncode == 0:
        return True, res.stdout.strip()
    return (
        False,
        f"FAIL  tlc->rust context-layer {cfg}: rc={res.returncode}\n"
        f"{res.stdout[-1500:]}\n{res.stderr[-3000:]}",
    )


def main() -> int:
    ap = argparse.ArgumentParser(
        description="TLC -> Rust replay of Contexts across every design config."
    )
    ap.add_argument("configs", nargs="*", help="configs (default: all)")
    ap.add_argument(
        "--num", type=int, default=2000, help="behaviours per config"
    )
    ap.add_argument("--depth", type=int, default=60, help="steps per behaviour")
    ap.add_argument("--seed", type=int, default=12345, help="base TLC seed")
    ap.add_argument("--deps-dir", type=Path, default=None)
    ap.add_argument("--workers", type=int, default=len(ALL_CONFIGS))
    args = ap.parse_args()

    cfgs = tuple(args.configs) if args.configs else ALL_CONFIGS
    for c in cfgs:
        if c not in CONFIG_DECLS:
            raise SystemExit(f"unknown config {c!r}; valid: {ALL_CONFIGS}")

    deps_tuple = shared_hazards.find_compatible_verus_deps(args.deps_dir)

    with tempfile.TemporaryDirectory(prefix="tlc-drive-ctx-") as tmp:
        tmp_path = Path(tmp)
        drv_bin = compile_driver(tmp_path, deps_tuple)

        all_ok = True
        workers = max(1, min(args.workers, len(cfgs)))
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            futs = [
                pool.submit(
                    run_config,
                    cfg,
                    drv_bin,
                    tmp_path,
                    args.num,
                    args.depth,
                    args.seed + ALL_CONFIGS.index(cfg),
                )
                for cfg in cfgs
            ]
            for fut in futs:
                ok, msg = fut.result()
                print(msg, flush=True)
                all_ok &= ok
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
