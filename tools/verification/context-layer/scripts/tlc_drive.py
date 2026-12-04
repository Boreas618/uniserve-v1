#!/usr/bin/env python3
# ruff: noqa: E501
"""TLC -> Rust replay of the context layer's design model.

Generates behaviours of `model/Contexts.tla` with `tla2tools.jar -simulate` for
every design configuration (`configs/MC_*.cfg`), compiles a replay driver
against the shipped `core/src/contexts/` (an isolated `hlse_core` crate of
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

# The shared helpers import `tool_paths` by name from their own directory.
if str(VERIF_ROOT) not in sys.path:
    sys.path.insert(0, str(VERIF_ROOT))
import tool_paths  # noqa: E402

shared_hazards = tool_paths.load_module(
    "_ctx_shared_rust_hazards", VERIF_ROOT / "rust_hazards.py"
)
shared_drive = tool_paths.load_module(
    "_ctx_shared_tlc_drive", VERIF_ROOT / "tlc_drive.py"
)
tlc_sim = tool_paths.load_module("_ctx_shared_tlc_sim", VERIF_ROOT / "tlc_sim.py")

ALL_CONFIGS: tuple[str, ...] = (
    "MC_Text",
    "MC_Hybrid",
    "MC_Window",
    "MC_Content",
    "MC_Handoff",
    "MC_Groups",
    "MC_Mtp",
    "MC_MtpLong",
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
    "MC_MtpLong": {
        "contexts": [("mtp", {**_KV, "ahead": 1, "after": 1})],
        "prompts": {"r1": "aba"},
        "homes": {"r1": "g1"},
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
# chain primitives of `hlse_core::key`: what a key names, independent of the
# contexts module's own composition of them. Needs `Digest`, `Key`, `page_key`,
# `KeyForm` and `Token` in scope.
KEY_DIGEST_RS = (HERE / "key_digest.rs").read_text()

CONTEXTS_DRIVER_RS = shared_drive.RUST_JSON_PARSER + KEY_DIGEST_RS + (HERE / "driver.rs").read_text()


def compile_driver(
    tmp_path: Path, deps_tuple: tuple[Path, Path, Path, Path]
) -> Path:
    """Compiles the isolated `hlse_core` crate and the replay driver."""
    src_dir = tmp_path / "src"
    shared_hazards.copy_core_subset(("contexts",), src_dir)

    core_rlib = tmp_path / "libhlse_core.rlib"
    res = shared_hazards.compile_core_rlib(src_dir, core_rlib, deps_tuple)
    if res.returncode != 0:
        raise RuntimeError(f"compiling hlse_core failed:\n{res.stderr}")

    drv_src = tmp_path / "driver.rs"
    drv_src.write_text(CONTEXTS_DRIVER_RS)
    drv_bin = tmp_path / "driver"
    res = shared_hazards.compile_core_bin(
        drv_src, drv_bin, core_rlib, deps_tuple, opt_level="1"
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
