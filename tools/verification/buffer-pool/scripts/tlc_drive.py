#!/usr/bin/env python3
"""Bidirectional TLC -> Rust cross-check driver for `buffer-pool` (`KvCore.tla`).

Generates genuine TLC `-simulate` behaviours across all 8 `KvCore.tla` configs
(`MC_Core`, `MC_Copies`, `MC_Handoff`, `MC_Trial`, `MC_Tiers`, `MC_Resize`,
`MC_Loss`, `MC_Cross`), compiles a Rust driver directly against the shipped
Verus-verified `core/src/buffer_pool/` (WITHOUT `serde`), feeds every
TLC action step-by-step into `evoserve_core::buffer_pool::BufferPool`, and at
every settled step/burst asserts:

  1. Item-for-item identical outputs: every `Completion` (`next_completion()`),
     every started task (`next_started()`), and every stopped task
     (`next_stopped()`),
  2. Full post-state agreement: canonical `replay_stated` line-for-line match
     (completed words, epochs/trial visibility, free units, owners/groups/slots/
     tables, device/host/remote cache, valid memories/parts, deferred releases/
     commits/finishes/lends/replicates, in-flight copies, lends, borrows, and
     import/replicate/prefetch/put tasks),
  3. Exact per-region P7 capacity identity (`free + private + shared + retired
     == region_units`) and member-unit count agreement via `counts()` and
     `region_units()`, AND
  4. `pool.check().is_ok()`.

Usage:
    tlc_drive.py [CFG ...] [--num N] [--depth D] [--seed S] [--deps-dir DIR]
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import sys as _tp_sys
import pathlib as _tp_pathlib
_tp_dir = str(_tp_pathlib.Path(__file__).resolve().parents[2])
if _tp_dir not in _tp_sys.path:
    _tp_sys.path.insert(0, _tp_dir)
import tool_paths as _tool_paths

import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
VERIF_ROOT = HERE.parents[1]
REPO = HERE.parents[3]
MODEL_DIR = HERE.parent / "model"
CONFIGS_DIR = HERE.parent / "configs"
PROPERTIES_DIR = HERE.parent / "properties"
PROOF_DIR = HERE.parent / "proof"

sys.path.insert(0, str(VERIF_ROOT))
import rust_hazards as shared_hazards  # noqa: E402
import tlc_drive as shared_drive  # noqa: E402
import tlc_sim  # noqa: E402

# ---------------------------------------------------------------------------
# All 8 `KvCore.tla` configurations and their static layout metadata
# ---------------------------------------------------------------------------

ALL_CONFIGS: tuple[str, ...] = (
    "MC_Core",
    "MC_Copies",
    "MC_Handoff",
    "MC_Trial",
    "MC_Tiers",
    "MC_Resize",
    "MC_Loss",
    "MC_Cross",
)

CONFIG_META: dict[str, dict[str, Any]] = {
    "MC_Core": {
        "epochs": ["e1"],
        "trial": [],
        "groups": [
            {"name": "g1", "epoch": "e1", "memory": "g1", "region": "kv", "parts": ["hp"]},
        ],
        "owners": [
            {"name": "o1", "epoch": "e1"},
            {"name": "o2", "epoch": "e1"},
        ],
        "kv_regions": [
            {"name": "kv", "units": ["u1", "u2"], "chunks": [0, 1], "init": ["u1", "u2"]},
        ],
        "slots": [
            {"name": "s1", "group": "g1", "init": True},
            {"name": "s2", "group": "g1", "init": True},
        ],
        "host_units": [],
        "host_init": [],
        "keys": ["k1"],
        "positions": ["p1"],
        "readers": {},
    },
    "MC_Copies": {
        "epochs": ["e1"],
        "trial": [],
        "groups": [
            {"name": "g1", "epoch": "e1", "memory": "g1", "region": "kv", "parts": ["hp"]},
        ],
        "owners": [
            {"name": "o1", "epoch": "e1"},
            {"name": "o2", "epoch": "e1"},
        ],
        "kv_regions": [
            {"name": "kv", "units": ["u1", "u2"], "chunks": [0, 1], "init": ["u1", "u2"]},
        ],
        "slots": [
            {"name": "s1", "group": "g1", "init": True},
        ],
        "host_units": ["h1"],
        "host_init": ["h1"],
        "keys": ["k1"],
        "positions": ["p1"],
        "readers": {},
    },
    "MC_Handoff": {
        "epochs": ["e1"],
        "trial": [],
        "groups": [
            {"name": "ga", "epoch": "e1", "memory": "ga", "region": "kv", "parts": ["hp"]},
            {"name": "gb", "epoch": "e1", "memory": "gb", "region": "kv", "parts": ["hp"]},
        ],
        "owners": [
            {"name": "o1", "epoch": "e1"},
            {"name": "o2", "epoch": "e1"},
        ],
        "kv_regions": [
            {"name": "kv", "units": ["u1", "u2"], "chunks": [0, 1], "init": ["u1", "u2"]},
        ],
        "slots": [
            {"name": "sa", "group": "ga", "init": True},
            {"name": "sb", "group": "gb", "init": True},
        ],
        "host_units": [],
        "host_init": [],
        "keys": ["k1"],
        "positions": ["p1"],
        "readers": {},
    },
    "MC_Trial": {
        "epochs": ["e1", "e2"],
        "trial": ["e2"],
        "groups": [
            {"name": "g1", "epoch": "e1", "memory": "m", "region": "kv", "parts": ["hp"]},
            {"name": "g2", "epoch": "e2", "memory": "m", "region": "kv", "parts": ["hp"]},
        ],
        "owners": [
            {"name": "o1", "epoch": "e1"},
            {"name": "o2", "epoch": "e2"},
        ],
        "kv_regions": [
            {"name": "kv", "units": ["u1", "u2"], "chunks": [0, 1], "init": ["u1", "u2"]},
        ],
        "slots": [
            {"name": "s1", "group": "g1", "init": True},
            {"name": "s2", "group": "g2", "init": True},
        ],
        "host_units": [],
        "host_init": [],
        "keys": ["k1"],
        "positions": ["p1"],
        "readers": {},
    },
    "MC_Tiers": {
        "epochs": ["e1"],
        "trial": [],
        "groups": [
            {"name": "g1", "epoch": "e1", "memory": "g1", "region": "kv", "parts": ["hp"]},
        ],
        "owners": [
            {"name": "o1", "epoch": "e1"},
        ],
        "kv_regions": [
            {"name": "kv", "units": ["u1"], "chunks": [0], "init": ["u1"]},
        ],
        "slots": [
            {"name": "s1", "group": "g1", "init": True},
        ],
        "host_units": ["h1", "h2"],
        "host_init": ["h1", "h2"],
        "keys": ["k1"],
        "positions": ["p1"],
        "readers": {},
    },
    "MC_Resize": {
        "epochs": ["e1", "e2"],
        "trial": [],
        "groups": [
            {"name": "ga", "epoch": "e1", "memory": "ga", "region": "A", "parts": ["hp"]},
            {"name": "gb", "epoch": "e2", "memory": "gb", "region": "B", "parts": ["hp"]},
        ],
        "owners": [
            {"name": "o1", "epoch": "e1"},
            {"name": "o2", "epoch": "e2"},
        ],
        "kv_regions": [
            {"name": "A", "units": ["a1", "a2"], "chunks": [0, 1], "init": ["a1", "a2"]},
            {"name": "B", "units": ["b1", "b2"], "chunks": [0, 1], "init": []},
        ],
        "slots": [
            {"name": "sa", "group": "ga", "init": True},
            {"name": "sb", "group": "gb", "init": False},
        ],
        "host_units": [],
        "host_init": [],
        "keys": ["k1"],
        "positions": ["p1"],
        "readers": {},
    },
    "MC_Loss": {
        "epochs": ["e1", "e2"],
        "trial": [],
        "groups": [
            {"name": "g1", "epoch": "e1", "memory": "m", "region": "kv", "parts": ["hp"]},
            {"name": "g2", "epoch": "e2", "memory": "m", "region": "kv", "parts": ["hp"]},
        ],
        "owners": [
            {"name": "o1", "epoch": "e1"},
            {"name": "o2", "epoch": "e2"},
        ],
        "kv_regions": [
            {"name": "kv", "units": ["u1", "u2"], "chunks": [0, 1], "init": ["u1", "u2"]},
        ],
        "slots": [
            {"name": "s1", "group": "g1", "init": True},
            {"name": "s2", "group": "g2", "init": True},
        ],
        "host_units": [],
        "host_init": [],
        "keys": ["k1"],
        "positions": ["p1"],
        "readers": {},
    },
    "MC_Cross": {
        "epochs": ["e1"],
        "trial": [],
        "groups": [
            {"name": "ga", "epoch": "e1", "memory": "ga", "region": "kv", "parts": ["hp"]},
            {"name": "gb", "epoch": "e1", "memory": "gb", "region": "kv", "parts": ["hp"]},
        ],
        "owners": [
            {"name": "o1", "epoch": "e1"},
        ],
        "kv_regions": [
            {"name": "kv", "units": ["u1", "u2"], "chunks": [0, 1], "init": ["u1", "u2"]},
        ],
        "slots": [
            {"name": "sa", "group": "ga", "init": True},
            {"name": "sb", "group": "gb", "init": True},
        ],
        "host_units": [],
        "host_init": [],
        "keys": ["k1"],
        "positions": ["p1"],
        "readers": {"ga": ["gb"]},
    },
}


# ---------------------------------------------------------------------------
# Temporary `Sim_<Cfg>.tla` wrapper (pure subset of `KvCore!Next` with named
# actions and eager settle/sweep bursts matching `BufferPool::settle`/`sweep`)
# ---------------------------------------------------------------------------

SIM_MODULE_TEMPLATE = r"""
------------------------------ MODULE {sim_mod} ------------------------------
EXTENDS {cfg}

{unit_order}
DueReleaseSet == {{d \in deferred : d.kind = "release" /\ Reached(d.after)}}
DueCommitSet  == {{d \in deferred : d.kind = "commit"  /\ Reached(d.after)}}
DueFinishSet  == {{d \in deferred : d.kind = "finish"  /\ Reached(d.after)}}
DueLendSet    == {{d \in deferred : d.kind = "lend"    /\ Reached(d.after)}}
DueReplicateSet == {{d \in deferred :
    /\ d.kind = "replicate"
    /\ Reached(d.after)
    /\ LET u == CHOOSE x \in d.units : TRUE
       IN /\ ~\E c \in copies : c.fill /\ c.write = u /\ Mem(c.g) = Mem(d.to)
          /\ ~\E t \in tasks : t.kind = "replicate" /\ Mem(t.to) = Mem(d.to) /\ u \in t.writes}}

HasDue ==
    \/ DueReleaseSet # {{}}
    \/ DueCommitSet # {{}}
    \/ DueFinishSet # {{}}
    \/ DueLendSet # {{}}
    \/ DueReplicateSet # {{}}

DueSweepDeviceKeys == {{k \in Keys :
    cache[k] # NONE /\ vis[k].d # NONE /\ trial[vis[k].d] = "rolled" /\ Evictable(cache[k])}}
DueSweepHostKeys == {{k \in Keys :
    hcache[k] # NONE /\ vis[k].h # NONE /\ trial[vis[k].h] = "rolled" /\ Evictable(hcache[k])}}

HasSweep == DueSweepDeviceKeys # {{}} \/ DueSweepHostKeys # {{}}

SimDueRelease   == (\E d \in DueReleaseSet   : ReleaseDue(d))   /\ UNCHANGED rare
SimDueCommit    == (\E d \in DueCommitSet    : CommitDue(d))    /\ UNCHANGED rare
SimDueFinish    == (\E d \in DueFinishSet    : FinishDue(d))    /\ UNCHANGED rare
SimDueLend      == (\E d \in DueLendSet      : LendDue(d))      /\ UNCHANGED rare
SimDueReplicate == (\E d \in DueReplicateSet : ReplicateDue(d)) /\ UNCHANGED rare

SimSweepEvict     == ~HasDue /\ (\E k \in DueSweepDeviceKeys : Evict(k))     /\ UNCHANGED rare
SimSweepEvictHost == ~HasDue /\ (\E k \in DueSweepHostKeys   : EvictHost(k)) /\ UNCHANGED rare

ReadyGuard == ~HasDue /\ ~HasSweep

SimAttach(o, g)       == ReadyGuard /\ Attach(o, g) /\ UNCHANGED rare
SimAllocate(o, p)     == ReadyGuard /\ Allocate(o, p) /\ UNCHANGED rare
SimPin(o, p, k)       == ReadyGuard /\ Pin(o, p, k) /\ UNCHANGED rare
SimClone(o, p, k)     == ReadyGuard /\ Clone(o, p, k) /\ UNCHANGED rare
SimLoad(o, p, k)      == ReadyGuard /\ Load(o, p, k) /\ UNCHANGED rare
(* Rust `copied(client, owner)` blocks Save/Restore while any copy of `o` runs. *)
SimSave(o, k)         == ReadyGuard /\ (~\E c \in copies : c.o = o) /\ Save(o, k) /\ UNCHANGED rare
SimRestore(o, k)      == ReadyGuard /\ (~\E c \in copies : c.o = o) /\ Restore(o, k) /\ UNCHANGED rare
SimStore(g, k)        == ReadyGuard /\ Store(g, k) /\ UNCHANGED rare
SimEvict(k)           == ReadyGuard /\ Evict(k) /\ UNCHANGED rare
SimIssue              == ReadyGuard /\ Issue /\ UNCHANGED rare
SimExecStamp          == ReadyGuard /\ (\E g \in Groups, r \in requests : ExecStamp(g, r)) /\ UNCHANGED rare
SimExecMap            == ReadyGuard /\ (\E h \in handoff : ExecMap(h)) /\ UNCHANGED rare
SimDropCompletion     == ReadyGuard /\ (\E h \in handoff : DropCompletion(h)) /\ UNCHANGED rare
SimLaunch(g)          == ReadyGuard /\ Launch(g) /\ UNCHANGED rare
SimEndBatch           == ReadyGuard /\ (\E b \in inflight : EndBatch(b)) /\ UNCHANGED rare
SimExecFinish         == ReadyGuard /\ (\E c \in copies, ok \in BOOLEAN : ExecFinish(c, ok)) /\ UNCHANGED rare
SimTakeRelease        == ReadyGuard /\ (\E r \in requests : TakeRelease(r)) /\ UNCHANGED rare
SimTakeDetach         == ReadyGuard /\ (\E r \in requests : TakeDetach(r)) /\ UNCHANGED rare
(* Avoid two deferred commits/finishes sharing the exact same future stamp (FIFO tie-break). *)
SimTakeCommit         == ReadyGuard /\ (\E r \in requests :
    /\ (Reached(r.after) \/ ~\E d \in deferred : d.kind \in {{"commit", "finish"}} /\ d.after = r.after)
    /\ TakeCommit(r)) /\ UNCHANGED rare
SimTakeFinish         == ReadyGuard /\ (\E r \in requests :
    /\ (Reached(r.after) \/ ~\E d \in deferred : d.kind \in {{"commit", "finish"}} /\ d.after = r.after)
    /\ TakeFinish(r)) /\ UNCHANGED rare
SimTakeLend           == ReadyGuard /\ (\E r \in requests : TakeLend(r)) /\ UNCHANGED rare
(* Rust `replicating()` refuses a duplicate Replicate for the same (o, p, to). *)
SimTakeReplicate      == ReadyGuard /\ (\E r \in requests :
    /\ ~\E d \in deferred : d.kind = "replicate" /\ d.o = r.o /\ d.p = r.p /\ d.to = r.to
    /\ ~\E t \in tasks : t.kind = "replicate" /\ t.o = r.o /\ t.p = r.p /\ t.to = r.to
    /\ TakeReplicate(r)) /\ UNCHANGED rare
SimImport(o, ps, l)   == ReadyGuard /\ Import(o, ps, l) /\ UNCHANGED rare
SimBorrow(o)          == ReadyGuard /\ Borrow(o) /\ UNCHANGED rare
SimGiveBack           == ReadyGuard /\ (\E t \in tasks : GiveBack(t)) /\ UNCHANGED rare
SimReleaseBorrow      == ReadyGuard /\ (\E t \in tasks : ReleaseBorrow(t)) /\ UNCHANGED rare
(* A borrow's connection closes, and later its revocation is answered. *)
SimBorrowerGone       == ReadyGuard /\ (\E t \in tasks : BorrowerGone(t)) /\ UNCHANGED rare
SimRevoked            == ReadyGuard /\ (\E t \in tasks : Revoked(t)) /\ UNCHANGED rare
SimImportEnd          == ReadyGuard /\ (\E t \in tasks, ok \in BOOLEAN : ImportEnd(t, ok)) /\ UNCHANGED rare
SimReplicateEnd       == ReadyGuard /\ (\E t \in tasks, ok \in BOOLEAN : ReplicateEnd(t, ok)) /\ UNCHANGED rare
SimCommitUpdate(e)    == ReadyGuard /\ CommitUpdate(e) /\ UNCHANGED rare
(* Rust `roll_back(epoch)` requires the trial epoch's session to be closed first. *)
SimRollback(e)        ==
    /\ ReadyGuard
    /\ ~\E b \in inflight : GroupEpoch[b.g] = e
    /\ ~\E c \in copies : GroupEpoch[c.g] = e
    /\ ~\E d \in deferred :
         \/ (d.o # NONE /\ OwnerEpoch[d.o] = e)
         \/ (d.kind = "release" /\ \E g \in Groups : GroupEpoch[g] = e /\ d.after[g] > 0)
    /\ ~\E t \in tasks : t.o # NONE /\ OwnerEpoch[t.o] = e
    /\ ~\E r \in requests : r.e = e
    /\ Rollback(e) /\ UNCHANGED rare
(* An arena's bytes are a prefix of its region: `Resize` takes a KV unit    *)
(* from its end and gives the lowest outside one. Host units and slot rows *)
(* are interchangeable: the driver names the one the Rust pool takes.      *)
SimShrink(u)          ==
    /\ ReadyGuard
    /\ u \in Units => \A v \in member \cap Units : SimRegion[v] = SimRegion[u] => SimRank[v] <= SimRank[u]
    /\ Shrink(u) /\ UNCHANGED rare
SimGrow(u)            ==
    /\ ReadyGuard
    /\ u \in Units => \A v \in Units : (SimRegion[v] = SimRegion[u] /\ SimRank[v] < SimRank[u]) => v \in member
    /\ Grow(u) /\ UNCHANGED rare
SimPrefetch(k, g)     == ReadyGuard /\ Prefetch(k, g)
SimStoreRemote(k)     == ReadyGuard /\ StoreRemote(k)
SimDeadline           == ReadyGuard /\ (\E t \in tasks : Deadline(t))
SimPrefetchEnd        == ReadyGuard /\ (\E t \in tasks, ok \in BOOLEAN : PrefetchEnd(t, ok))
SimPutEnd             == ReadyGuard /\ (\E t \in tasks, ok \in BOOLEAN : PutEnd(t, ok))
SimLose(e)            == ReadyGuard /\ Lose(e)

SimNext ==
    \/ SimDueRelease
    \/ SimDueCommit
    \/ SimDueFinish
    \/ SimDueLend
    \/ SimDueReplicate
    \/ SimSweepEvict
    \/ SimSweepEvictHost
    \/ \E o \in Owners, g \in Groups : SimAttach(o, g)
    \/ \E o \in Owners, p \in Positions : SimAllocate(o, p)
    \/ \E o \in Owners, p \in Positions, k \in Keys :
         SimPin(o, p, k) \/ SimClone(o, p, k) \/ SimLoad(o, p, k)
    \/ \E o \in Owners, k \in Keys : SimSave(o, k) \/ SimRestore(o, k)
    \/ \E g \in Groups, k \in Keys : SimStore(g, k)
    \* No request evicts a host copy: the Rust pool lets one go only by the sweep of a
    \* rolled-back epoch's copies (`SimSweepEvictHost`) and by closing its region.
    \/ \E k \in Keys : SimEvict(k)
    \/ SimIssue
    \/ SimExecStamp
    \/ SimExecMap
    \/ SimDropCompletion
    \/ \E g \in Groups : SimLaunch(g)
    \/ SimEndBatch
    \/ SimExecFinish
    \/ SimTakeRelease
    \/ SimTakeDetach
    \/ SimTakeCommit
    \/ SimTakeFinish
    \/ SimTakeLend
    \/ SimTakeReplicate
    \/ \E o \in Owners, ps \in SUBSET Positions, l \in Owners \cup {{NONE}} : SimImport(o, ps, l)
    \/ \E o \in Owners : SimBorrow(o)
    \/ SimGiveBack
    \/ SimReleaseBorrow
    \/ SimBorrowerGone
    \/ SimRevoked
    \/ SimImportEnd
    \/ SimReplicateEnd
    \/ \E e \in Epochs : SimCommitUpdate(e) \/ SimRollback(e)
    \/ \E u \in AllUnits : SimShrink(u) \/ SimGrow(u)
    \/ \E k \in Keys, g \in Groups : SimPrefetch(k, g)
    \/ \E k \in Keys : SimStoreRemote(k)
    \/ SimDeadline
    \/ SimPrefetchEnd
    \/ SimPutEnd
    \/ \E e \in Epochs : SimLose(e)

SimSpec == Init /\ [][SimNext]_vars
=============================================================================
"""


def simulate_config(cfg: str, num: int, depth: int, seed: int) -> list[list[dict[str, Any]]]:
    """Run TLC `-simulate` on `Sim_<cfg>` in an isolated temp directory."""
    tla2tools = tlc_sim.TLA_TOOLS / "tla2tools.jar"
    if not tla2tools.is_file():
        raise FileNotFoundError(f"missing tla2tools.jar at {tla2tools}")
    java = tlc_sim.find_java()

    sim_mod = f"Sim_{cfg}"
    # The region each unit lies in and its rank there, in the Rust pool's
    # numbering: a KV unit by its chunk (its place in the arena), a host unit
    # and a slot row by its index.
    meta = CONFIG_META[cfg]
    region_of: dict[str, str] = {}
    rank_of: dict[str, int] = {}
    for region in meta["kv_regions"]:
        for unit, chunk in zip(region["units"], region["chunks"]):
            region_of[unit], rank_of[unit] = region["name"], chunk
    for index, unit in enumerate(meta["host_units"]):
        region_of[unit], rank_of[unit] = "host", index
    for group in meta["groups"]:
        name = group["name"]
        rows = [s["name"] for s in meta["slots"] if s["group"] == name]
        for index, unit in enumerate(rows):
            region_of[unit], rank_of[unit] = "slots_" + name, index
    # The units are model values: each is looked up by its name (`ToString`).
    sim_region = " @@ ".join(
        f'("{u}" :> "{r}")' for u, r in sorted(region_of.items())
    )
    sim_rank = " @@ ".join(
        f'("{u}" :> {n})' for u, n in sorted(rank_of.items())
    )
    unit_order = (
        f"SimRegionOf == {sim_region}\n"
        f"SimRankOf == {sim_rank}\n"
        "SimRegion == [u \\in AllUnits |-> SimRegionOf[ToString(u)]]\n"
        "SimRank == [u \\in AllUnits |-> SimRankOf[ToString(u)]]\n"
    )

    with tempfile.TemporaryDirectory(prefix=f"tlc-bp-{cfg}-") as tmp:
        tmp_path = Path(tmp)
        (tmp_path / f"{sim_mod}.tla").write_text(
            SIM_MODULE_TEMPLATE.format(
                sim_mod=sim_mod, cfg=cfg, unit_order=unit_order
            )
        )

        # Build Sim_<cfg>.cfg from the real MC_<cfg>.cfg, swapping Spec -> SimSpec
        # and stripping SYMMETRY/INVARIANTS (TLC -simulate does not use SYMMETRY).
        orig_lines = (CONFIGS_DIR / f"{cfg}.cfg").read_text().splitlines()
        out_lines: list[str] = []
        skip_inv = False
        for line in orig_lines:
            stripped = line.strip()
            if stripped.startswith("SPECIFICATION"):
                out_lines.append("SPECIFICATION SimSpec")
                skip_inv = False
            elif stripped.startswith("SYMMETRY"):
                skip_inv = False
                continue
            elif stripped.startswith("INVARIANTS") or stripped.startswith("PROPERTIES"):
                skip_inv = True
                continue
            elif stripped.startswith("CHECK_DEADLOCK"):
                skip_inv = False
                out_lines.append(line)
            elif skip_inv:
                if stripped and not line[0].isspace():
                    skip_inv = False
                    out_lines.append(line)
            else:
                out_lines.append(line)
        (tmp_path / f"{sim_mod}.cfg").write_text("\n".join(out_lines) + "\n")

        trace_prefix = tmp_path / "trace"
        meta_dir = tmp_path / "meta"
        env = dict(os.environ)
        tla_lib = f"{MODEL_DIR}:{PROPERTIES_DIR}:{PROOF_DIR}:{CONFIGS_DIR}:{tmp_path}"
        env["TLA_LIBRARY"] = tla_lib
        cmd = [
            java,
            "-XX:+UseParallelGC",
            "-Xmx2g",
            f"-DTLA-Library={tla_lib}",
            "-cp",
            str(tla2tools),
            "tlc2.TLC",
            "-noTE",
            "-workers",
            "1",
            "-metadir",
            str(meta_dir),
            "-seed",
            str(seed),
            "-depth",
            str(depth),
            "-simulate",
            f"num={num},file={trace_prefix}",
            "-config",
            str(tmp_path / f"{sim_mod}.cfg"),
            str(tmp_path / f"{sim_mod}.tla"),
        ]
        res = subprocess.run(cmd, cwd=tmp_path, env=env, capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError(
                f"TLC simulate failed for {cfg} (rc={res.returncode}):\n"
                f"{res.stdout}\n{res.stderr}"
            )
        trace_files = sorted(tmp_path.glob("trace_*"))
        if not trace_files:
            raise RuntimeError(f"TLC produced no trace files for {cfg}:\n{res.stdout}\n{res.stderr}")
        return [tlc_sim.parse_trace_file(p) for p in trace_files]


# ---------------------------------------------------------------------------
# Rust replay driver (`evoserve_core::buffer_pool::BufferPool`)
# ---------------------------------------------------------------------------

BUFFER_POOL_DRIVER_RS = (
    shared_drive.RUST_JSON_PARSER
    + r"""
use std::collections::{BTreeMap, BTreeSet};
use evoserve_core::buffer_pool::model::SessionNames;
use evoserve_core::buffer_pool::{BufferPool, ClientId, Memories, Output, QueueId, Revoke};
use evoserve_core::key::Key;
use evoserve_core::machine::Machine;
use evoserve_core::storage::{
    BlockState, Cause, Class, Completion, Context, GroupId, Lender, Medium, Open, OwnerId, Page,
    Region, Request, RequestId, Stamps, TransportCode, VERSIONS,
};

const UNIT_BYTES: u64 = 4096;
const LARGE_LEASE: u64 = 1_000_000_000_000;
const HUGE_DEADLINE: u64 = 1_000_000_000_000;

#[derive(Clone)]
struct GroupMeta {
    name: String,
    epoch: String,
    memory_name: String,
    memory_bit: u8,
    region_name: String,
    kv_region: u8,
    slot_region: u8,
    parts_names: Vec<String>,
    parts_mask: Memories,
    client: ClientId,
    gid: GroupId,
}

#[derive(Clone)]
struct KvRegionMeta {
    name: String,
    region_id: u8,
    units: Vec<String>,
    chunks: Vec<u32>,
    init: Vec<String>,
}

#[derive(Clone)]
struct ConfigMeta {
    name: String,
    epochs: Vec<String>,
    trial: BTreeSet<String>,
    groups: Vec<GroupMeta>,
    owner_epoch: BTreeMap<String, String>,
    kv_regions: Vec<KvRegionMeta>,
    host_region: Option<u8>,
    host_units: Vec<String>,
    host_init: Vec<String>,
    slot_to_group: BTreeMap<String, String>,
    keys: Vec<String>,
    positions: Vec<String>,
    readers: BTreeMap<String, BTreeSet<String>>,
}

#[derive(Clone, Debug)]
struct CopyMeta {
    kind: String,
    owner: String,
    pos: String,
    key: String,
    fill: bool,
    group: String,
    tla_read: String,
    tla_write: String,
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct TaskKey {
    kind: String,
    o: String,
    p: String,
    to: String,
    k: String,
    h: String,
    writes: Vec<String>,
    places: Vec<(String, String)>,
}

fn key_for_tla(name: &str) -> Key {
    let mut b = [0u8; 32];
    let bytes = name.as_bytes();
    for (i, &ch) in bytes.iter().take(32).enumerate() {
        b[i] = ch;
    }
    Key(b)
}

fn pos_index(cfg: &ConfigMeta, p: &str) -> u32 {
    cfg.positions
        .iter()
        .position(|x| x == p)
        .unwrap_or_else(|| panic!("unknown position {p}")) as u32
}

fn is_due_or_sweep(act: &str) -> bool {
    matches!(
        act,
        "SimDueRelease"
            | "SimDueCommit"
            | "SimDueFinish"
            | "SimDueLend"
            | "SimDueReplicate"
            | "SimSweepEvict"
            | "SimSweepEvictHost"
    )
}

fn tla_completed_of(st: &JVal, g: &str) -> u64 {
    let launched = st.get("launched").tla_fn_get(g).as_u64();
    let mut min_seq: Option<u64> = None;
    for b in st.get("inflight").as_tla_set() {
        if b.get("g").as_str() == g {
            let s = b.get("seq").as_u64();
            min_seq = Some(match min_seq {
                Some(m) => m.min(s),
                None => s,
            });
        }
    }
    match min_seq {
        Some(m) => m - 1,
        None => launched,
    }
}

fn tla_after_reached(st: &JVal, after: &JVal, groups: &[GroupMeta]) -> bool {
    for gm in groups {
        let stamp = after.tla_fn_get(&gm.name).as_u64();
        if stamp > tla_completed_of(st, &gm.name) {
            return false;
        }
    }
    true
}

fn tla_after_stamps(cfg: &ConfigMeta, epoch: &str, after: &JVal) -> Stamps {
    let mut out = Vec::new();
    for gm in &cfg.groups {
        if gm.epoch == epoch {
            let s = after.tla_fn_get(&gm.name).as_u64();
            if s > 0 {
                out.push((gm.gid, s));
            }
        }
    }
    out
}

fn jval_set_diff<'a>(prev: &'a [JVal], post: &'a [JVal]) -> Vec<&'a JVal> {
    let mut out = Vec::new();
    for x in prev {
        if !post.iter().any(|y| y == x) {
            out.push(x);
        }
    }
    out
}

fn tla_task_key(t: &JVal) -> TaskKey {
    let mut writes: Vec<String> = t
        .get("writes")
        .as_tla_set()
        .iter()
        .map(|v| v.as_str().to_owned())
        .collect();
    writes.sort();
    let mut places: Vec<(String, String)> = t
        .get("places")
        .as_tla_set()
        .iter()
        .map(|pair| {
            let a = pair.as_arr();
            (a[0].as_str().to_owned(), a[1].as_str().to_owned())
        })
        .collect();
    places.sort();
    TaskKey {
        kind: t.get("kind").as_str().to_owned(),
        o: t.get("o").as_str().to_owned(),
        p: t.get("p").as_str().to_owned(),
        to: t.get("to").as_str().to_owned(),
        k: t.get("k").as_str().to_owned(),
        h: t.get("h").as_str().to_owned(),
        writes,
        places,
    }
}

fn tla_free_set(st: &JVal) -> BTreeSet<String> {
    st.get("free")
        .as_tla_set()
        .iter()
        .map(|v| v.as_str().to_owned())
        .collect()
}

fn tla_member_set(st: &JVal) -> BTreeSet<String> {
    st.get("member")
        .as_tla_set()
        .iter()
        .map(|v| v.as_str().to_owned())
        .collect()
}

struct Driver {
    cfg: ConfigMeta,
    pool: BufferPool,
    names: SessionNames,
    epoch_to_client: BTreeMap<String, ClientId>,
    epoch_to_num: BTreeMap<String, u64>,
    client_to_epoch: BTreeMap<ClientId, String>,
    group_by_name: BTreeMap<String, usize>,
    next_req_id: BTreeMap<QueueId, u64>,
    next_owner_num: u64,
    tla_owner_to_rust: BTreeMap<String, OwnerId>,
    tla_unit_to_rust: BTreeMap<String, (u8, u32)>,
    rust_unit_to_tla: BTreeMap<(u8, u32), String>,
    unit_chunk: BTreeMap<String, u32>,
    tla_mem_to_bit: BTreeMap<String, u8>,
    tla_part_to_bit: BTreeMap<String, u8>,
    copy_map: BTreeMap<i64, (QueueId, RequestId, CopyMeta)>,
    // Pending deferred completions waiting to fire during SimDue*:
    // keyed by semantic identity so SimDue* can pull the exact expected (QueueId, RequestId, Completion)
    pending_commits: Vec<(String, String, String, QueueId, RequestId)>, // (o, p, k, q, rid)
    pending_finishes: BTreeMap<i64, (QueueId, RequestId, bool)>,        // tla_cid -> (q, rid, ok)
    pending_lends: BTreeMap<String, (QueueId, RequestId)>,              // o -> (q, rid)
    pending_replicates: Vec<(String, String, String, QueueId, RequestId)>, // (o, p, to, q, rid)
    // Active tasks (import / replicate / prefetch / put)
    active_tasks: BTreeMap<TaskKey, (QueueId, RequestId, Vec<Key>)>,
    // Active borrows keyed by (tla_owner, sorted_tla_units) -> peer_id
    active_borrows: BTreeMap<(String, Vec<String>), u64>,
    // Borrows whose connection closed, held for their revocation: the pool's `Revoke` of each,
    // keyed as the model's expired borrow (tla_owner, sorted_tla_units). Borrows of one lend with
    // the same blocks are one record of the model's `tasks`, so a key may hold several.
    revokes: BTreeMap<(String, Vec<String>), Vec<Revoke>>,
    next_peer_id: u64,
    // Accumulated expected & actual outputs within current step/burst
    exp_completions: Vec<(QueueId, RequestId, Completion)>,
    got_completions: Vec<(QueueId, RequestId, Completion)>,
    exp_started: Vec<(QueueId, RequestId)>,
    got_started: Vec<(QueueId, RequestId)>,
    exp_stopped: Vec<(QueueId, RequestId)>,
    got_stopped: Vec<(QueueId, RequestId)>,
    // Pre-scanned deadline step index for each SimPrefetch / SimStoreRemote step
    step_deadlines: BTreeMap<usize, u64>,
    // The session whose scheduler holds the lease of each KV arena's ledger: the first that
    // names it, until it is lost and another takes the lease.
    lessees: BTreeMap<u8, ClientId>,
}

impl Driver {
    fn new(cfg_j: &JVal, trace: &[JVal]) -> Self {
        let name = cfg_j.get("name").as_str().to_owned();
        let epochs: Vec<String> = cfg_j
            .get("epochs")
            .as_arr()
            .iter()
            .map(|v| v.as_str().to_owned())
            .collect();
        let trial: BTreeSet<String> = cfg_j
            .get("trial")
            .as_arr()
            .iter()
            .map(|v| v.as_str().to_owned())
            .collect();
        let keys: Vec<String> = cfg_j
            .get("keys")
            .as_arr()
            .iter()
            .map(|v| v.as_str().to_owned())
            .collect();
        let positions: Vec<String> = cfg_j
            .get("positions")
            .as_arr()
            .iter()
            .map(|v| v.as_str().to_owned())
            .collect();
        let host_units: Vec<String> = cfg_j
            .get("host_units")
            .as_arr()
            .iter()
            .map(|v| v.as_str().to_owned())
            .collect();
        let host_init: Vec<String> = cfg_j
            .get("host_init")
            .as_arr()
            .iter()
            .map(|v| v.as_str().to_owned())
            .collect();

        let mut owner_epoch = BTreeMap::new();
        for o in cfg_j.get("owners").as_arr() {
            owner_epoch.insert(
                o.get("name").as_str().to_owned(),
                o.get("epoch").as_str().to_owned(),
            );
        }

        let mut readers: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
        if let JVal::Obj(entries) = cfg_j.get("readers") {
            for (k, v) in entries {
                let s: BTreeSet<String> = v
                    .as_arr()
                    .iter()
                    .map(|x| x.as_str().to_owned())
                    .collect();
                readers.insert(k.clone(), s);
            }
        }

        let mut pool = BufferPool::new((HUGE_DEADLINE, HUGE_DEADLINE));

        // The pool is set up as the Storage Server admits engines' layouts: each epoch's session
        // states its KV regions, its groups' slot regions and the host region, by name, and
        // admission opens each region the first time a layout names it. The KV class is an
        // appended context of one page a block, in its group's KV region: an arena, whose ledger
        // admission gives the session's one scheduler. The model's device units are the arena's
        // places, unit `i` of a KV region the page at offset `i` units (its `chunk`); the KV
        // regions of an update's two layouts lie over one memory space, unit `i` of either over
        // the same bytes.
        let kv_regs_j = cfg_j.get("kv_regions").as_arr();
        let mut kv_regions = Vec::new();
        for r in kv_regs_j {
            let strs = |key: &str| -> Vec<String> {
                r.get(key).as_arr().iter().map(|v| v.as_str().to_owned()).collect()
            };
            kv_regions.push(KvRegionMeta {
                name: r.get("name").as_str().to_owned(),
                region_id: u8::MAX,
                units: strs("units"),
                chunks: r.get("chunks").as_arr().iter().map(|v| v.as_u64() as u32).collect(),
                init: strs("init"),
            });
        }
        let slots_j = cfg_j.get("slots").as_arr();
        let mut slot_to_group = BTreeMap::new();
        let mut slots_by_group: BTreeMap<String, Vec<(String, bool)>> = BTreeMap::new();
        for s in slots_j {
            let sname = s.get("name").as_str().to_owned();
            let gname = s.get("group").as_str().to_owned();
            slot_to_group.insert(sname.clone(), gname.clone());
            slots_by_group.entry(gname).or_default().push((sname, s.get("init").as_bool()));
        }

        let mut epoch_to_client = BTreeMap::new();
        let mut epoch_to_num = BTreeMap::new();
        let mut client_to_epoch = BTreeMap::new();
        for (ei, ep) in epochs.iter().enumerate() {
            let cid = (ei + 1) as ClientId;
            epoch_to_client.insert(ep.clone(), cid);
            epoch_to_num.insert(ep.clone(), (ei + 1) as u64);
            client_to_epoch.insert(cid, ep.clone());
        }

        // The memories: each group's, then its host parts, numbered as admission finds them.
        let mut reserved = Memories::none();
        let mut tla_mem_to_bit = BTreeMap::new();
        let mut tla_part_to_bit = BTreeMap::new();
        let mut groups = Vec::new();
        let mut group_by_name = BTreeMap::new();
        let mut per_epoch_gid: BTreeMap<String, u8> = BTreeMap::new();
        for g in cfg_j.get("groups").as_arr() {
            let gname = g.get("name").as_str().to_owned();
            let ep = g.get("epoch").as_str().to_owned();
            let mname = g.get("memory").as_str().to_owned();
            let parts_names: Vec<String> =
                g.get("parts").as_arr().iter().map(|v| v.as_str().to_owned()).collect();
            let mbit = *tla_mem_to_bit.entry(mname.clone()).or_insert_with(|| {
                pool.number_memory_for_verification((mname.clone(), None), &mut reserved)
            });
            let mut pmask = Memories::none();
            for pname in &parts_names {
                let pbit = *tla_part_to_bit.entry(pname.clone()).or_insert_with(|| {
                    pool.number_memory_for_verification((pname.clone(), Some(0)), &mut reserved)
                });
                pmask = pmask.union(Memories::one(pbit));
            }
            let next_g = per_epoch_gid.entry(ep.clone()).or_insert(0);
            let gid = GroupId(*next_g);
            *next_g += 1;
            group_by_name.insert(gname.clone(), groups.len());
            groups.push(GroupMeta {
                name: gname,
                client: epoch_to_client[&ep],
                epoch: ep,
                memory_name: mname,
                memory_bit: mbit,
                region_name: g.get("region").as_str().to_owned(),
                kv_region: u8::MAX,
                slot_region: u8::MAX,
                parts_names,
                parts_mask: pmask,
                gid,
            });
        }

        // The spaces in the order admission meets them (its numbering of the quota), and what
        // each region states: name, tier, space, units at the start and in all.
        let mut spaces: Vec<String> = Vec::new();
        let mut stated: BTreeMap<String, (Medium, String, u32, u32)> = BTreeMap::new();
        for kr in &kv_regions {
            stated.insert(kr.name.clone(), (Medium::Device, "kv".to_owned(), kr.init.len() as u32, kr.units.len() as u32));
        }
        for gm in &groups {
            let rows = slots_by_group.get(&gm.name).cloned().unwrap_or_default();
            let init = rows.iter().filter(|(_, init)| *init).count() as u32;
            let name = format!("slots_{}", gm.name);
            stated.insert(name.clone(), (Medium::Device, name, init, rows.len() as u32));
        }
        if !host_units.is_empty() {
            stated.insert("host".to_owned(), (Medium::Host, "host".to_owned(), host_init.len() as u32, host_units.len() as u32));
        }

        let mut region_ids: BTreeMap<String, u8> = BTreeMap::new();
        for ep in &epochs {
            let client = epoch_to_client[ep];
            let mut regions: Vec<Region> = Vec::new();
            let mut index_of = |regions: &mut Vec<Region>, name: &str| -> u8 {
                if let Some(at) = regions.iter().position(|r| r.name == name) {
                    return at as u8;
                }
                let (tier, space, init, all) = stated[name].clone();
                regions.push(Region {
                    name: name.to_owned(),
                    tier,
                    space,
                    unit_bytes: UNIT_BYTES,
                    part_bytes: UNIT_BYTES,
                    reserved: 0,
                    units: init,
                    limit: all,
                    segments: Vec::new(),
                    memory: String::new(),
                });
                (regions.len() - 1) as u8
            };
            let host_index = (!host_units.is_empty()).then(|| index_of(&mut regions, "host"));
            let mut stated_groups = Vec::new();
            for gm in groups.iter().filter(|gm| &gm.epoch == ep) {
                let kv = index_of(&mut regions, &gm.region_name);
                let rows = index_of(&mut regions, &format!("slots_{}", gm.name));
                stated_groups.push(evoserve_core::storage::Group {
                    id: gm.gid,
                    memory: gm.memory_name.clone(),
                    slots: rows,
                    regions: vec![vec![kv]],
                    receives: Vec::new(),
                    parts: vec![gm.parts_names.iter().map(|p| (p.clone(), 0)).collect()],
                });
            }
            for region in &regions {
                if !spaces.contains(&region.space) {
                    spaces.push(region.space.clone());
                }
            }
            let class0 = Class {
                units: 1,
                host: host_index.map(|h| (h, 1)),
                tensors: [0u8; 32],
                encoding: [0u8; 32],
                context: Some(Context::Appended { positions: 1 }),
                pages: vec![(UNIT_BYTES, UNIT_BYTES)],
            };
            let open = Open {
                oldest: VERSIONS.oldest(),
                newest: Some(VERSIONS.newest()),
                epoch: epoch_to_num[ep],
                trial: trial.contains(ep),
                regions: regions.clone(),
                classes: vec![class0],
                trajectory: 0,
                schedulers: vec![stated_groups.iter().map(|g| g.id).collect()],
                groups: stated_groups,
            };
            let numbers = pool
                .admit(client, &open)
                .unwrap_or_else(|err| panic!("admitting epoch {ep}: {err}"));
            for (region, (number, _)) in regions.iter().zip(numbers) {
                region_ids.insert(region.name.clone(), number);
            }
        }
        // A region of units that starts with fewer units than it may hold grows from the quota
        // of its space: the rest of the space is granted (admission grants a device region's
        // units at the start; the KV regions of an update share theirs).
        for (name, (tier, space, init, all)) in &stated {
            if *tier == Medium::Device && space != "kv" && init < all {
                let idx = spaces.iter().position(|s| s == space).expect("space") as u8;
                pool.grant(idx, u64::from(*init) * UNIT_BYTES, u64::from(all - init) * UNIT_BYTES);
            }
            let _ = name;
        }

        let mut tla_unit_to_rust = BTreeMap::new();
        let mut rust_unit_to_tla = BTreeMap::new();
        let mut unit_chunk = BTreeMap::new();
        for kr in &mut kv_regions {
            kr.region_id = region_ids[&kr.name];
            for (u, &ch) in kr.units.iter().zip(kr.chunks.iter()) {
                tla_unit_to_rust.insert(u.clone(), (kr.region_id, ch));
                rust_unit_to_tla.insert((kr.region_id, ch), u.clone());
                unit_chunk.insert(u.clone(), ch);
            }
        }
        let mut lessees: BTreeMap<u8, ClientId> = BTreeMap::new();
        for gm in &groups {
            lessees.entry(region_ids[&gm.region_name]).or_insert(gm.client);
        }
        let host_region = (!host_units.is_empty()).then(|| region_ids["host"]);
        if let Some(hrid) = host_region {
            for (idx, hu) in host_units.iter().enumerate() {
                tla_unit_to_rust.insert(hu.clone(), (hrid, idx as u32));
                rust_unit_to_tla.insert((hrid, idx as u32), hu.clone());
            }
        }
        for gm in &mut groups {
            gm.kv_region = region_ids[&gm.region_name];
            gm.slot_region = region_ids[&format!("slots_{}", gm.name)];
            let rows = slots_by_group.get(&gm.name).cloned().unwrap_or_default();
            for (sidx, (sname, _)) in rows.iter().enumerate() {
                tla_unit_to_rust.insert(sname.clone(), (gm.slot_region, sidx as u32));
                rust_unit_to_tla.insert((gm.slot_region, sidx as u32), sname.clone());
            }
        }

        let mut names = SessionNames::default();
        names.update(&pool.open_sessions());

        let mut next_req_id = BTreeMap::new();
        for ep in &epochs {
            next_req_id.insert((epoch_to_client[ep], 0), 1u64);
        }

        // Pre-scan the trace to find the exact future SimDeadline step index for each
        // SimPrefetch / SimStoreRemote task so we assign exact deadlines cleanly.
        let step_deadlines = compute_step_deadlines(trace);

        let cfg = ConfigMeta {
            name,
            epochs,
            trial,
            groups,
            owner_epoch,
            kv_regions,
            host_region,
            host_units,
            host_init,
            slot_to_group,
            keys,
            positions,
            readers,
        };

        Self {
            cfg,
            pool,
            names,
            epoch_to_client,
            epoch_to_num,
            client_to_epoch,
            group_by_name,
            next_req_id,
            next_owner_num: 1,
            tla_owner_to_rust: BTreeMap::new(),
            tla_unit_to_rust,
            rust_unit_to_tla,
            unit_chunk,
            tla_mem_to_bit,
            tla_part_to_bit,
            copy_map: BTreeMap::new(),
            pending_commits: Vec::new(),
            pending_finishes: BTreeMap::new(),
            pending_lends: BTreeMap::new(),
            pending_replicates: Vec::new(),
            active_tasks: BTreeMap::new(),
            active_borrows: BTreeMap::new(),
            revokes: BTreeMap::new(),
            next_peer_id: 1,
            exp_completions: Vec::new(),
            got_completions: Vec::new(),
            exp_started: Vec::new(),
            got_started: Vec::new(),
            exp_stopped: Vec::new(),
            got_stopped: Vec::new(),
            step_deadlines,
            lessees,
        }
    }

    fn alloc_req(&mut self, q: QueueId) -> RequestId {
        let next = self.next_req_id.entry(q).or_insert(1);
        let id = RequestId(*next);
        *next += 1;
        id
    }

    fn queue_of_epoch(&self, ep: &str) -> QueueId {
        (self.epoch_to_client[ep], 0)
    }

    /// Once the session of `client` is gone, every KV arena its scheduler held the lease of
    /// passes to the open session that maps it, as an engine takes the lease when it is promoted
    /// (`Lease`): its allocator answers that arena's questions from now on.
    fn promote_lessees(&mut self, client: ClientId) {
        for kr in self.cfg.kv_regions.clone() {
            if self.lessees.get(&kr.region_id) != Some(&client) {
                continue;
            }
            let heir = self
                .cfg
                .groups
                .iter()
                .find(|gm| gm.kv_region == kr.region_id && self.pool.has_session(gm.client))
                .map(|gm| gm.client);
            if let Some(heir) = heir {
                let q = (heir, 0);
                let rid = self.alloc_req(q);
                self.pool.take(q, rid, Request::Lease { arena: u32::from(kr.region_id) });
                self.drain_outputs();
                self.exp_completions.push((q, rid, Completion::Done));
                self.lessees.insert(kr.region_id, heir);
            }
        }
    }

    /// The queue pair that resizes region `reg`: for a KV region (an arena), the session that
    /// holds its ledger's lease; for any other region, the first open session.
    fn resize_queue(&self, reg: u8) -> QueueId {
        if let Some(&lessee) = self.lessees.get(&reg) {
            return (lessee, 0);
        }
        let gm = self
            .cfg
            .groups
            .iter()
            .find(|gm| self.pool.has_session(gm.client))
            .expect("no open session to resize a region");
        (gm.client, 0)
    }

    /// The page of the model's device unit `tla_u`: the place of the arena its region is, at the
    /// unit's offset.
    fn page_of(&self, tla_u: &str) -> Page {
        let (r, u) = self.tla_unit_to_rust[tla_u];
        Page {
            arena: u32::from(r),
            offset: u64::from(u) * UNIT_BYTES,
            bytes: UNIT_BYTES,
        }
    }

    /// The model's `(region, unit)` numbering of a page of one unit.
    fn unit_of_page(page: &Page) -> (u8, u32) {
        assert_eq!(page.bytes, UNIT_BYTES, "a page of one unit: {page:?}");
        (page.arena as u8, (page.offset / UNIT_BYTES) as u32)
    }

    /// Answers the allocator questions the pool asked: the pages demanded, in order, at the
    /// places of the model's units `units` (the units the model's step took for new blocks, in
    /// the order the pool asks for their pages). The fixture's allocator answers with the model's
    /// choice; it migrates nothing. Freed places return to the allocator, which the model's
    /// `free` states. Every unit must be asked for, and no more.
    fn answer_asked(&mut self, units: &[String]) {
        let mut next = 0;
        while let Some(output) = self.pool.next_asked() {
            let input = match output {
                Output::Allocate(question) => {
                    let demands: Vec<_> = question.demands().to_vec();
                    let mut offsets = Vec::new();
                    for demand in &demands {
                        let tla_u = units.get(next).unwrap_or_else(|| {
                            panic!("the pool asks for a page the model placed no unit for: {demands:?}")
                        });
                        let page = self.page_of(tla_u);
                        assert_eq!(
                            demand.arena, page.arena,
                            "the pool asks for a page of arena {} where the model took {tla_u}",
                            demand.arena
                        );
                        offsets.push(Some(page.offset));
                        next += 1;
                    }
                    question.answer(offsets)
                }
                Output::Migrate(question) => question.answer(Vec::new()),
                Output::Freed { .. } => continue,
                other => panic!("unexpected allocator output {other:?}"),
            };
            Machine::take(&mut self.pool, input);
        }
        assert_eq!(next, units.len(), "the pool asked for {next} pages, the model took {units:?}");
    }

    fn drain_outputs(&mut self) {
        // The pool gives a `completed` word only when it moves, as the Storage Server does; the
        // bytes an input gave up with no batch reading them return with that input
        // (`BufferPool::return_due`).
        self.answer_asked(&[]);
        while let Some(c) = self.pool.next_completion() {
            self.got_completions.push(c);
        }
        while let Some(s) = self.pool.next_started() {
            self.got_started.push(s);
        }
        while let Some(s) = self.pool.next_stopped() {
            self.got_stopped.push(s);
        }
    }

    fn swap_units_in_region(&mut self, region: u8, u_a: u32, u_b: u32) {
        if u_a == u_b {
            return;
        }
        // If this is a shared-chunk KV region pair (like MC_Resize A/B), swap across all KV
        // regions sharing those chunks so `UnitChunk` stays consistent!
        let is_kv = self.cfg.kv_regions.iter().any(|kr| kr.region_id == region);
        if is_kv && self.cfg.kv_regions.len() > 1 {
            for kr in self.cfg.kv_regions.clone() {
                let ra = (kr.region_id, u_a);
                let rb = (kr.region_id, u_b);
                if let (Some(ta), Some(tb)) = (
                    self.rust_unit_to_tla.get(&ra).cloned(),
                    self.rust_unit_to_tla.get(&rb).cloned(),
                ) {
                    self.tla_unit_to_rust.insert(ta.clone(), rb);
                    self.tla_unit_to_rust.insert(tb.clone(), ra);
                    self.rust_unit_to_tla.insert(rb, ta);
                    self.rust_unit_to_tla.insert(ra, tb);
                }
            }
        } else {
            let ra = (region, u_a);
            let rb = (region, u_b);
            let ta = self.rust_unit_to_tla[&ra].clone();
            let tb = self.rust_unit_to_tla[&rb].clone();
            self.tla_unit_to_rust.insert(ta.clone(), rb);
            self.tla_unit_to_rust.insert(tb.clone(), ra);
            self.rust_unit_to_tla.insert(rb, ta);
            self.rust_unit_to_tla.insert(ra, tb);
        }
    }

    /// Aligns the bijection when Rust picked `rust_unit` in `region` while TLC picked `tla_unit`,
    /// asserting both were indistinguishable free/outside units before the transition.
    fn align_unit(&mut self, prev: &JVal, tla_unit: &str, rust_reg: u8, rust_u: u32, must_be_free: bool) {
        let cur = self.tla_unit_to_rust[tla_unit];
        assert_eq!(cur.0, rust_reg, "unit {tla_unit} region mismatch: expected {}, got {rust_reg}", cur.0);
        if cur.1 == rust_u {
            return;
        }
        let other_tla = self.rust_unit_to_tla[&(rust_reg, rust_u)].clone();
        if must_be_free {
            let prev_free = tla_free_set(prev);
            assert!(
                prev_free.contains(tla_unit) && prev_free.contains(&other_tla),
                "cannot swap non-free units {tla_unit} and {other_tla} in region {rust_reg}"
            );
            // If multi-region KV chunks (MC_Resize), also verify paired units in other KV regions are symmetric!
            if self.cfg.kv_regions.len() > 1 && self.cfg.kv_regions.iter().any(|kr| kr.region_id == rust_reg) {
                let prev_mem = tla_member_set(prev);
                for kr in &self.cfg.kv_regions {
                    if kr.region_id != rust_reg {
                        let p_a = &self.rust_unit_to_tla[&(kr.region_id, cur.1)];
                        let p_b = &self.rust_unit_to_tla[&(kr.region_id, rust_u)];
                        assert!(
                            !prev_mem.contains(p_a) && !prev_mem.contains(p_b),
                            "paired chunk units {p_a} / {p_b} not both outside before swap"
                        );
                    }
                }
            }
        } else {
            let prev_mem = tla_member_set(prev);
            assert!(
                !prev_mem.contains(tla_unit) && !prev_mem.contains(&other_tla),
                "cannot swap member units {tla_unit} and {other_tla} on grow in region {rust_reg}"
            );
            if self.cfg.kv_regions.len() > 1 && self.cfg.kv_regions.iter().any(|kr| kr.region_id == rust_reg) {
                for kr in &self.cfg.kv_regions {
                    let p_a = &self.rust_unit_to_tla[&(kr.region_id, cur.1)];
                    let p_b = &self.rust_unit_to_tla[&(kr.region_id, rust_u)];
                    assert!(
                        !prev_mem.contains(p_a) && !prev_mem.contains(p_b),
                        "paired chunk units {p_a} / {p_b} not both outside on grow swap"
                    );
                }
            }
        }
        self.swap_units_in_region(rust_reg, cur.1, rust_u);
    }

    fn unit_str(&self, tla_u: &str) -> String {
        let (r, u) = self.tla_unit_to_rust[tla_u];
        format!("{r}:{u}")
    }

    fn owner_str(&self, tla_o: &str) -> String {
        let ep = &self.cfg.owner_epoch[tla_o];
        let enum_val = self.epoch_to_num[ep];
        let oid = self.tla_owner_to_rust[tla_o];
        format!("e{enum_val}.{}", oid.0)
    }

    fn group_str(&self, tla_g: &str) -> String {
        let gm = &self.cfg.groups[self.group_by_name[tla_g]];
        let enum_val = self.epoch_to_num[&gm.epoch];
        format!("e{enum_val}.g{}", gm.gid.0)
    }

    fn epoch_str(&self, tla_e: &str) -> String {
        format!("e{}", self.epoch_to_num[tla_e])
    }

    fn run_step(&mut self, step_idx: usize, act: &str, args: &[JVal], prev: &JVal, post: &JVal) {
        match act {
            "SimIssue" | "SimExecStamp" | "SimExecMap" | "SimDropCompletion" | "SimLaunch"
            | "SimExecFinish" => {
                // Pure control-plane / executor actions; BufferPool state is untouched.
            }

            "SimEndBatch" => {
                // Check if any open group's `completed(g)` increased; call `pool.advance`.
                for gm in &self.cfg.groups.clone() {
                    if !self.pool.has_session(gm.client) {
                        continue;
                    }
                    let pre_c = tla_completed_of(prev, &gm.name);
                    let post_c = tla_completed_of(post, &gm.name);
                    if post_c > pre_c {
                        self.pool.advance(gm.client, gm.gid, post_c);
                        self.drain_outputs();
                    }
                }
            }

            "SimAttach" => {
                let o = args[0].as_str();
                let g = args[1].as_str();
                let gm = self.cfg.groups[self.group_by_name[g]].clone();
                let q = self.queue_of_epoch(&gm.epoch);
                let rid = self.alloc_req(q);
                let oid = OwnerId(self.next_owner_num);
                self.next_owner_num += 1;
                self.tla_owner_to_rust.insert(o.to_owned(), oid);

                self.pool.take(q, rid, Request::Attach { owner: oid, group: gm.gid });
                self.drain_outputs();

                let tla_slot = post.get("oslot").tla_fn_get(o).as_str();
                // Find the Attached completion to learn which slot unit Rust picked.
                let slot_u = match self.got_completions.last() {
                    Some((cq, crid, Completion::Attached { slot })) if *cq == q && *crid == rid => *slot,
                    other => panic!("step {step_idx} SimAttach({o},{g}): expected Attached, got {other:?}"),
                };
                self.align_unit(prev, tla_slot, gm.slot_region, slot_u, true);
                self.exp_completions.push((q, rid, Completion::Attached { slot: slot_u }));
            }

            "SimAllocate" => {
                let o = args[0].as_str();
                let p = args[1].as_str();
                let g = prev.get("ogroup").tla_fn_get(o).as_str();
                let gm = self.cfg.groups[self.group_by_name[g]].clone();
                let q = self.queue_of_epoch(&gm.epoch);
                let rid = self.alloc_req(q);
                let oid = self.tla_owner_to_rust[o];
                let at = pos_index(&self.cfg, p);

                // `Grow` of the owner's KV context through the position: one block, whose page
                // the allocator places at the unit the model took (`Obtain`: a free one).
                let stamp = self.pool.group_completed(gm.client, gm.gid).unwrap_or(0) + 1;
                self.pool.take(
                    q,
                    rid,
                    Request::Grow {
                        group: gm.gid,
                        stamp,
                        items: vec![(oid, vec![(0, at + 1)])],
                    },
                );
                let tla_u = post.get("table").tla_fn_get(o).tla_fn_get(p).get("u").as_str().to_owned();
                self.answer_asked(std::slice::from_ref(&tla_u));
                self.drain_outputs();
                let page = self.page_of(&tla_u);
                self.exp_completions.push((
                    q,
                    rid,
                    Completion::Place {
                        owner: oid,
                        through: at + 1,
                        blocks: vec![(0, at, vec![page])],
                    },
                ));
            }

            "SimPin" => {
                let o = args[0].as_str();
                let p = args[1].as_str();
                let k = args[2].as_str();
                let g = prev.get("ogroup").tla_fn_get(o).as_str();
                let gm = self.cfg.groups[self.group_by_name[g]].clone();
                let q = self.queue_of_epoch(&gm.epoch);
                let rid = self.alloc_req(q);
                let oid = self.tla_owner_to_rust[o];
                let at = pos_index(&self.cfg, p);
                let key = key_for_tla(k);

                self.pool.take(
                    q,
                    rid,
                    Request::Pin {
                        owner: oid,
                        class: 0,
                        at,
                        keys: vec![key],
                    },
                );
                self.drain_outputs();

                let tla_u = post.get("table").tla_fn_get(o).tla_fn_get(p).get("u").as_str();
                let page = self.page_of(tla_u);
                self.exp_completions.push((
                    q,
                    rid,
                    Completion::Pinned {
                        blocks: vec![vec![page]],
                        host: 0,
                    },
                ));
            }

            "SimClone" => {
                let o = args[0].as_str();
                let p = args[1].as_str();
                let k = args[2].as_str();
                let g = prev.get("ogroup").tla_fn_get(o).as_str();
                let gm = self.cfg.groups[self.group_by_name[g]].clone();
                let q = self.queue_of_epoch(&gm.epoch);
                let rid = self.alloc_req(q);
                let oid = self.tla_owner_to_rust[o];
                let at = pos_index(&self.cfg, p);
                let key = key_for_tla(k);

                self.pool.take(
                    q,
                    rid,
                    Request::Clone {
                        owner: oid,
                        class: 0,
                        at,
                        key,
                    },
                );

                let added = jval_set_diff(post.get("copies").as_tla_set(), prev.get("copies").as_tla_set());
                assert_eq!(added.len(), 1, "SimClone must add 1 copy");
                let c = added[0];
                let cid = c.get("id").as_i64();
                let tla_read = c.get("read").as_str().to_owned();
                let tla_write = c.get("write").as_str().to_owned();
                // The clone's new block is placed at the unit the model took.
                self.answer_asked(std::slice::from_ref(&tla_write));
                self.drain_outputs();

                let from = self.page_of(&tla_read);
                let to = self.page_of(&tla_write);
                self.copy_map.insert(
                    cid,
                    (
                        q,
                        rid,
                        CopyMeta {
                            kind: "clone".to_owned(),
                            owner: o.to_owned(),
                            pos: p.to_owned(),
                            key: k.to_owned(),
                            fill: false,
                            group: g.to_owned(),
                            tla_read,
                            tla_write,
                        },
                    ),
                );
                self.exp_completions.push((
                    q,
                    rid,
                    Completion::Copy {
                        group: gm.gid,
                        keys: vec![key],
                        from: vec![from],
                        to: vec![to],
                        encodings: None,
                        parts: Vec::new(),
                    },
                ));
            }

            "SimLoad" => {
                let o = args[0].as_str();
                let p = args[1].as_str();
                let k = args[2].as_str();
                let g = prev.get("ogroup").tla_fn_get(o).as_str();
                let gm = self.cfg.groups[self.group_by_name[g]].clone();
                let q = self.queue_of_epoch(&gm.epoch);
                let rid = self.alloc_req(q);
                let oid = self.tla_owner_to_rust[o];
                let at = pos_index(&self.cfg, p);
                let key = key_for_tla(k);

                self.pool.take(
                    q,
                    rid,
                    Request::Load {
                        owner: oid,
                        class: 0,
                        at,
                        keys: vec![key],
                    },
                );

                let added = jval_set_diff(post.get("copies").as_tla_set(), prev.get("copies").as_tla_set());
                assert_eq!(added.len(), 1, "SimLoad must add 1 copy");
                let c = added[0];
                let cid = c.get("id").as_i64();
                let fill = c.get("fill").as_bool();
                let tla_read = c.get("read").as_str().to_owned();
                let tla_write = c.get("write").as_str().to_owned();
                // A new block is placed at the unit the model took; a fill writes the key's block.
                if fill {
                    self.answer_asked(&[]);
                } else {
                    self.answer_asked(std::slice::from_ref(&tla_write));
                }
                self.drain_outputs();

                let from = self.page_of(&tla_read);
                let to = self.page_of(&tla_write);
                self.copy_map.insert(
                    cid,
                    (
                        q,
                        rid,
                        CopyMeta {
                            kind: "load".to_owned(),
                            owner: o.to_owned(),
                            pos: p.to_owned(),
                            key: k.to_owned(),
                            fill,
                            group: g.to_owned(),
                            tla_read,
                            tla_write,
                        },
                    ),
                );
                self.exp_completions.push((
                    q,
                    rid,
                    Completion::Copy {
                        group: gm.gid,
                        keys: vec![key],
                        from: vec![from],
                        to: vec![to],
                        encodings: None,
                        parts: Vec::new(),
                    },
                ));
            }

            "SimStore" => {
                let g = args[0].as_str();
                let k = args[1].as_str();
                let gm = self.cfg.groups[self.group_by_name[g]].clone();
                let q = self.queue_of_epoch(&gm.epoch);
                let rid = self.alloc_req(q);
                let key = key_for_tla(k);

                self.pool.take(
                    q,
                    rid,
                    Request::Store {
                        group: gm.gid,
                        keys: vec![key],
                        tier: Medium::Host,
                    },
                );
                self.drain_outputs();

                let added = jval_set_diff(post.get("copies").as_tla_set(), prev.get("copies").as_tla_set());
                assert_eq!(added.len(), 1, "SimStore must add 1 copy");
                let c = added[0];
                let cid = c.get("id").as_i64();
                let fill = c.get("fill").as_bool();
                let tla_read = c.get("read").as_str().to_owned();
                let tla_write = c.get("write").as_str().to_owned();

                let to_page: Page = match self.got_completions.last() {
                    Some((cq, crid, Completion::Copy { to, .. })) if *cq == q && *crid == rid => {
                        assert_eq!(to.len(), 1);
                        to[0]
                    }
                    other => panic!("step {step_idx} SimStore: expected Copy, got {other:?}"),
                };
                if !fill {
                    let (tr, tu) = Self::unit_of_page(&to_page);
                    self.align_unit(prev, &tla_write, tr, tu, true);
                }
                let from = self.page_of(&tla_read);
                let parts_mask_val = (1u64 << gm.parts_names.len()) - 1;
                self.copy_map.insert(
                    cid,
                    (
                        q,
                        rid,
                        CopyMeta {
                            kind: "store".to_owned(),
                            owner: "none".to_owned(),
                            pos: "none".to_owned(),
                            key: k.to_owned(),
                            fill,
                            group: g.to_owned(),
                            tla_read,
                            tla_write,
                        },
                    ),
                );
                self.exp_completions.push((
                    q,
                    rid,
                    Completion::Copy {
                        group: gm.gid,
                        keys: vec![key],
                        from: vec![from],
                        to: vec![to_page],
                        encodings: None,
                        parts: vec![parts_mask_val],
                    },
                ));
            }

            "SimSave" => {
                let o = args[0].as_str();
                let k = args[1].as_str();
                let g = prev.get("ogroup").tla_fn_get(o).as_str();
                let gm = self.cfg.groups[self.group_by_name[g]].clone();
                let q = self.queue_of_epoch(&gm.epoch);
                let rid = self.alloc_req(q);
                let oid = self.tla_owner_to_rust[o];
                let key = key_for_tla(k);

                self.pool.take(
                    q,
                    rid,
                    Request::Save {
                        owner: oid,
                        key,
                        units: 1,
                    },
                );
                self.drain_outputs();

                let added = jval_set_diff(post.get("copies").as_tla_set(), prev.get("copies").as_tla_set());
                assert_eq!(added.len(), 1, "SimSave must add 1 copy");
                let c = added[0];
                let cid = c.get("id").as_i64();
                let tla_read = c.get("read").as_str().to_owned();
                let tla_write = c.get("write").as_str().to_owned();

                let to_page: Page = match self.got_completions.last() {
                    Some((cq, crid, Completion::Copy { to, .. })) if *cq == q && *crid == rid => {
                        assert_eq!(to.len(), 1);
                        to[0]
                    }
                    other => panic!("step {step_idx} SimSave: expected Copy, got {other:?}"),
                };
                let (tr, tu) = Self::unit_of_page(&to_page);
                self.align_unit(prev, &tla_write, tr, tu, true);
                let from = self.page_of(&tla_read);
                let parts_mask_val = (1u64 << gm.parts_names.len()) - 1;
                self.copy_map.insert(
                    cid,
                    (
                        q,
                        rid,
                        CopyMeta {
                            kind: "save".to_owned(),
                            owner: o.to_owned(),
                            pos: "none".to_owned(),
                            key: k.to_owned(),
                            fill: false,
                            group: g.to_owned(),
                            tla_read,
                            tla_write,
                        },
                    ),
                );
                self.exp_completions.push((
                    q,
                    rid,
                    Completion::Copy {
                        group: gm.gid,
                        keys: vec![key],
                        from: vec![from],
                        to: vec![to_page],
                        encodings: None,
                        parts: vec![parts_mask_val],
                    },
                ));
            }

            "SimRestore" => {
                let o = args[0].as_str();
                let k = args[1].as_str();
                let g = prev.get("ogroup").tla_fn_get(o).as_str();
                let gm = self.cfg.groups[self.group_by_name[g]].clone();
                let q = self.queue_of_epoch(&gm.epoch);
                let rid = self.alloc_req(q);
                let oid = self.tla_owner_to_rust[o];
                let key = key_for_tla(k);

                self.pool.take(q, rid, Request::Restore { owner: oid, key });
                self.drain_outputs();

                let added = jval_set_diff(post.get("copies").as_tla_set(), prev.get("copies").as_tla_set());
                assert_eq!(added.len(), 1, "SimRestore must add 1 copy");
                let c = added[0];
                let cid = c.get("id").as_i64();
                let tla_read = c.get("read").as_str().to_owned();
                let tla_write = c.get("write").as_str().to_owned();
                let from = self.page_of(&tla_read);
                let to = self.page_of(&tla_write);

                self.copy_map.insert(
                    cid,
                    (
                        q,
                        rid,
                        CopyMeta {
                            kind: "restore".to_owned(),
                            owner: o.to_owned(),
                            pos: "none".to_owned(),
                            key: k.to_owned(),
                            fill: false,
                            group: g.to_owned(),
                            tla_read,
                            tla_write,
                        },
                    ),
                );
                self.exp_completions.push((
                    q,
                    rid,
                    Completion::Copy {
                        group: gm.gid,
                        keys: vec![key],
                        from: vec![from],
                        to: vec![to],
                        encodings: None,
                        parts: Vec::new(),
                    },
                ));
            }

            "SimEvict" => {
                let k = args[0].as_str();
                let key = key_for_tla(k);
                // Pick any open session's queue to issue `Evict`.
                let open_ep = self
                    .cfg
                    .epochs
                    .iter()
                    .find(|ep| self.pool.has_session(self.epoch_to_client[*ep]))
                    .cloned()
                    .expect("no open session for SimEvict");
                let q = self.queue_of_epoch(&open_ep);
                let rid = self.alloc_req(q);
                self.pool.take(q, rid, Request::Evict { keys: vec![key] });
                self.drain_outputs();
                self.exp_completions
                    .push((q, rid, Completion::Evicted { keys: vec![key] }));
            }

            "SimSweepEvict" | "SimSweepEvictHost" => {
                // Already performed eagerly by `pool.roll_back` / `pool.close` / `pool.give_back`!
            }

            "SimTakeRelease" => {
                let removed = jval_set_diff(prev.get("requests").as_tla_set(), post.get("requests").as_tla_set());
                assert_eq!(removed.len(), 1);
                let r = removed[0];
                let ep = r.get("e").as_str();
                let o = r.get("o").as_str();
                let q = self.queue_of_epoch(ep);
                let rid = self.alloc_req(q);
                let ps_set = r.get("ps").as_tla_set();
                let at = pos_index(&self.cfg, ps_set[0].as_str());
                let count = ps_set.len() as u32;
                let after = tla_after_stamps(&self.cfg, ep, r.get("after"));

                let oid = self.tla_owner_to_rust.get(o).copied().unwrap_or(OwnerId(9000));
                let accepted = prev.get("ostate").tla_fn_get(o).as_str() == "live"
                    && self.cfg.owner_epoch[o] == ep
                    && !self.is_moving_tla(prev, o)
                    && ps_set
                        .iter()
                        .all(|p| prev.get("table").tla_fn_get(o).tla_fn_get(p.as_str()).get("k").as_str() != "none");

                self.pool.take(
                    q,
                    rid,
                    Request::Release {
                        owner: oid,
                        class: 0,
                        at,
                        count,
                        after,
                    },
                );
                self.drain_outputs();

                if accepted {
                    self.exp_completions.push((q, rid, Completion::Done));
                } else {
                    let cause = if !self.pool.has_session(q.0) {
                        Cause::Request
                    } else if prev.get("ostate").tla_fn_get(o).as_str() != "live"
                        || self.cfg.owner_epoch[o] != ep
                        || self.is_moving_tla(prev, o)
                    {
                        Cause::Owner
                    } else {
                        Cause::Position
                    };
                    self.exp_completions
                        .push((q, rid, Completion::Refused { cause }));
                }
            }

            "SimTakeDetach" => {
                let removed = jval_set_diff(prev.get("requests").as_tla_set(), post.get("requests").as_tla_set());
                assert_eq!(removed.len(), 1);
                let r = removed[0];
                let ep = r.get("e").as_str();
                let o = r.get("o").as_str();
                let q = self.queue_of_epoch(ep);
                let rid = self.alloc_req(q);
                let after = tla_after_stamps(&self.cfg, ep, r.get("after"));
                let oid = self.tla_owner_to_rust.get(o).copied().unwrap_or(OwnerId(9000));
                let accepted =
                    prev.get("ostate").tla_fn_get(o).as_str() == "live" && self.cfg.owner_epoch[o] == ep;

                self.pool
                    .take(q, rid, Request::Detach { owner: oid, after });
                self.drain_outputs();

                if accepted {
                    self.exp_completions.push((q, rid, Completion::Done));
                } else {
                    let cause = if !self.pool.has_session(q.0) {
                        Cause::Request
                    } else {
                        Cause::Owner
                    };
                    self.exp_completions
                        .push((q, rid, Completion::Refused { cause }));
                }
            }

            "SimTakeCommit" => {
                let removed = jval_set_diff(prev.get("requests").as_tla_set(), post.get("requests").as_tla_set());
                assert_eq!(removed.len(), 1);
                let r = removed[0];
                let ep = r.get("e").as_str();
                let o = r.get("o").as_str();
                let p = r.get("p").as_str();
                let k = r.get("k").as_str();
                let q = self.queue_of_epoch(ep);
                let rid = self.alloc_req(q);
                let oid = self.tla_owner_to_rust.get(o).copied().unwrap_or(OwnerId(9000));
                let at = pos_index(&self.cfg, p);
                let key = key_for_tla(k);
                let after = tla_after_stamps(&self.cfg, ep, r.get("after"));

                let added_def =
                    jval_set_diff(post.get("deferred").as_tla_set(), prev.get("deferred").as_tla_set());
                let accepted = !added_def.is_empty();

                self.pool.take(
                    q,
                    rid,
                    Request::Commit {
                        owner: oid,
                        class: 0,
                        at,
                        key,
                        tokens: 1,
                        after,
                    },
                );
                self.drain_outputs();

                if accepted {
                    self.pending_commits
                        .push((o.to_owned(), p.to_owned(), k.to_owned(), q, rid));
                } else {
                    let cause = if !self.pool.has_session(q.0) {
                        Cause::Request
                    } else if prev.get("ostate").tla_fn_get(o).as_str() != "live"
                        || self.cfg.owner_epoch[o] != ep
                        || self.is_moving_tla(prev, o)
                    {
                        Cause::Owner
                    } else {
                        Cause::Position
                    };
                    self.exp_completions
                        .push((q, rid, Completion::Refused { cause }));
                }
            }

            "SimTakeFinish" => {
                let removed = jval_set_diff(prev.get("requests").as_tla_set(), post.get("requests").as_tla_set());
                assert_eq!(removed.len(), 1);
                let r = removed[0];
                let ep = r.get("e").as_str();
                let cid = r.get("c").as_i64();
                let ok = r.get("ok").as_bool();
                let q = self.queue_of_epoch(ep);
                let rid = self.alloc_req(q);
                let after = tla_after_stamps(&self.cfg, ep, r.get("after"));

                let added_def =
                    jval_set_diff(post.get("deferred").as_tla_set(), prev.get("deferred").as_tla_set());
                let accepted = !added_def.is_empty();

                let copy_req_id = match self.copy_map.get(&cid) {
                    Some((cq, crid, _)) if *cq == q => *crid,
                    _ => RequestId(900_000 + cid as u64),
                };

                self.pool.take(
                    q,
                    rid,
                    Request::Finish {
                        copy: copy_req_id,
                        ok,
                        after,
                    },
                );
                self.drain_outputs();

                if accepted {
                    self.pending_finishes.insert(cid, (q, rid, ok));
                } else {
                    let cause = if !self.pool.has_session(q.0) {
                        Cause::Request
                    } else {
                        Cause::Copy
                    };
                    self.exp_completions
                        .push((q, rid, Completion::Refused { cause }));
                }
            }

            "SimTakeLend" => {
                let removed = jval_set_diff(prev.get("requests").as_tla_set(), post.get("requests").as_tla_set());
                assert_eq!(removed.len(), 1);
                let r = removed[0];
                let ep = r.get("e").as_str();
                let o = r.get("o").as_str();
                let q = self.queue_of_epoch(ep);
                let rid = self.alloc_req(q);
                let oid = self.tla_owner_to_rust.get(o).copied().unwrap_or(OwnerId(9000));
                let after = tla_after_stamps(&self.cfg, ep, r.get("after"));

                let added_def =
                    jval_set_diff(post.get("deferred").as_tla_set(), prev.get("deferred").as_tla_set());
                let accepted = !added_def.is_empty();

                self.pool.take(
                    q,
                    rid,
                    Request::Lend {
                        owner: oid,
                        lease: LARGE_LEASE,
                        after,
                    },
                );
                self.drain_outputs();

                if accepted {
                    self.pending_lends.insert(o.to_owned(), (q, rid));
                } else {
                    // `BufferPool::lend` refuses an owner that is not settled (gone, of another
                    // session, or moving) for the owner, and one that a copy writes for or whose
                    // crossing waits or runs for the copy.
                    let cause = if !self.pool.has_session(q.0) {
                        Cause::Request
                    } else if prev.get("ostate").tla_fn_get(o).as_str() != "live"
                        || self.cfg.owner_epoch[o] != ep
                        || self.is_moving_tla(prev, o)
                    {
                        Cause::Owner
                    } else {
                        Cause::Copy
                    };
                    self.exp_completions
                        .push((q, rid, Completion::Refused { cause }));
                }
            }

            "SimTakeReplicate" => {
                let removed = jval_set_diff(prev.get("requests").as_tla_set(), post.get("requests").as_tla_set());
                assert_eq!(removed.len(), 1);
                let r = removed[0];
                let ep = r.get("e").as_str();
                let o = r.get("o").as_str();
                let p = r.get("p").as_str();
                let to = r.get("to").as_str();
                let o_live = prev.get("ostate").tla_fn_get(o).as_str() == "live";
                let o_group = prev.get("ogroup").tla_fn_get(o).as_str();

                // Check whether TLC rejected purely because `to \notin ReadersOf(o)` (directed policy).
                let is_reader = o_live
                    && self
                        .cfg
                        .readers
                        .get(o_group)
                        .is_some_and(|rs| rs.contains(to));
                let to_gm = self.cfg.groups[self.group_by_name[to]].clone();
                let basic_ok = o_live
                    && self.cfg.owner_epoch[o] == ep
                    && !self.is_moving_tla(prev, o)
                    && prev.get("table").tla_fn_get(o).tla_fn_get(p).get("k").as_str() != "none"
                    && to_gm.epoch == ep;
                if basic_ok && !is_reader {
                    // Control-plane `Readers` check rejected the request in TLC; BufferPool groups
                    // share `regions = [[kv]]` without directed reader edges.
                    return;
                }

                let q = self.queue_of_epoch(ep);
                let rid = self.alloc_req(q);
                let oid = self.tla_owner_to_rust.get(o).copied().unwrap_or(OwnerId(9000));
                let at = pos_index(&self.cfg, p);
                let from_reg = if o_live {
                    self.cfg.groups[self.group_by_name[o_group]].kv_region
                } else {
                    self.cfg.kv_regions[0].region_id
                };
                let after = tla_after_stamps(&self.cfg, ep, r.get("after"));

                let added_def =
                    jval_set_diff(post.get("deferred").as_tla_set(), prev.get("deferred").as_tla_set());

                self.pool.take(
                    q,
                    rid,
                    Request::Replicate {
                        owner: oid,
                        class: 0,
                        at,
                        from: from_reg,
                        group: to_gm.gid,
                        after,
                    },
                );
                self.drain_outputs();

                if !added_def.is_empty() {
                    self.pending_replicates
                        .push((o.to_owned(), p.to_owned(), to.to_owned(), q, rid));
                } else if basic_ok && is_reader {
                    // Either R5 (already valid in `to`) or R8 (trial visibility mismatch).
                    let u = prev.get("table").tla_fn_get(o).tla_fn_get(p).get("u").as_str();
                    let entry_k = prev.get("table").tla_fn_get(o).tla_fn_get(p).get("k").as_str();
                    let valid_mems: BTreeSet<&str> = prev
                        .get("valid")
                        .tla_fn_get(u)
                        .as_tla_set()
                        .iter()
                        .map(|v| v.as_str())
                        .collect();
                    let r8_fail = if entry_k == "shared" {
                        let sk = prev.get("sharedKey").tla_fn_get(u).as_str();
                        let vd = prev.get("vis").tla_fn_get(sk).get("d").as_str();
                        let made_by = if prev.get("trial").tla_fn_get(ep).as_str() == "yes" {
                            ep
                        } else {
                            "none"
                        };
                        vd != made_by
                    } else {
                        false
                    };
                    if r8_fail {
                        self.exp_completions
                            .push((q, rid, Completion::Refused { cause: Cause::Key }));
                    } else if valid_mems.contains(to_gm.memory_name.as_str()) {
                        let page = self.page_of(u);
                        self.exp_completions.push((
                            q,
                            rid,
                            Completion::Replicated { pages: vec![page] },
                        ));
                    } else {
                        panic!("unexpected SimTakeReplicate refusal at step {step_idx}");
                    }
                } else {
                    let cause = if !o_live || self.cfg.owner_epoch[o] != ep || self.is_moving_tla(prev, o) {
                        Cause::Owner
                    } else if prev.get("table").tla_fn_get(o).tla_fn_get(p).get("k").as_str() == "none" {
                        Cause::Position
                    } else {
                        Cause::Group
                    };
                    self.exp_completions
                        .push((q, rid, Completion::Refused { cause }));
                }
            }

            "SimDueRelease" => {
                // Already executed eagerly by `pool.take` / `pool.advance`.
            }

            "SimDueCommit" => {
                let removed =
                    jval_set_diff(prev.get("deferred").as_tla_set(), post.get("deferred").as_tla_set());
                assert_eq!(removed.len(), 1);
                let d = removed[0];
                let o = d.get("o").as_str();
                let p = d.get("p").as_str();
                let k = d.get("k").as_str();
                let idx = self
                    .pending_commits
                    .iter()
                    .position(|(po, pp, pk, _, _)| po == o && pp == p && pk == k)
                    .unwrap_or_else(|| panic!("missing pending commit ({o},{p},{k}) at step {step_idx}"));
                let (_, _, _, q, rid) = self.pending_commits.remove(idx);
                let comp = if prev.get("cache").tla_fn_get(k).as_str() != "none" {
                    Completion::Duplicate
                } else {
                    Completion::Committed
                };
                self.exp_completions.push((q, rid, comp));
            }

            "SimDueFinish" => {
                let removed =
                    jval_set_diff(prev.get("deferred").as_tla_set(), post.get("deferred").as_tla_set());
                assert_eq!(removed.len(), 1);
                let d = removed[0];
                let cid = d.get("c").as_i64();
                let ok = d.get("ok").as_bool();
                let (q, rid, exp_ok) = self
                    .pending_finishes
                    .remove(&cid)
                    .unwrap_or_else(|| panic!("missing pending finish c={cid} at step {step_idx}"));
                assert_eq!(ok, exp_ok);
                let (_, _, cmeta) = self
                    .copy_map
                    .remove(&cid)
                    .unwrap_or_else(|| panic!("missing copy meta c={cid} at step {step_idx}"));
                let comp = if !ok {
                    Completion::Done
                } else {
                    match cmeta.kind.as_str() {
                        "clone" => Completion::Cloned,
                        "load" => {
                            if !cmeta.fill && prev.get("cache").tla_fn_get(&cmeta.key).as_str() != "none" {
                                Completion::Duplicate
                            } else {
                                Completion::Loaded
                            }
                        }
                        "restore" => Completion::Restored,
                        "save" => Completion::Saved,
                        "store" => Completion::Stored { keys: Vec::new() },
                        other => panic!("unknown copy kind {other}"),
                    }
                };
                self.exp_completions.push((q, rid, comp));
            }

            "SimDueLend" => {
                let removed =
                    jval_set_diff(prev.get("deferred").as_tla_set(), post.get("deferred").as_tla_set());
                assert_eq!(removed.len(), 1);
                let d = removed[0];
                let o = d.get("o").as_str();
                let (q, rid) = self
                    .pending_lends
                    .remove(o)
                    .unwrap_or_else(|| panic!("missing pending lend {o} at step {step_idx}"));
                self.exp_completions.push((q, rid, Completion::Done));
            }

            "SimDueReplicate" => {
                let removed =
                    jval_set_diff(prev.get("deferred").as_tla_set(), post.get("deferred").as_tla_set());
                assert_eq!(removed.len(), 1);
                let d = removed[0];
                let o = d.get("o").as_str();
                let p = d.get("p").as_str();
                let to = d.get("to").as_str();
                let idx = self
                    .pending_replicates
                    .iter()
                    .position(|(po, pp, pto, _, _)| po == o && pp == p && pto == to)
                    .unwrap_or_else(|| panic!("missing pending replicate ({o},{p},{to}) at step {step_idx}"));
                let (_, _, _, q, rid) = self.pending_replicates.remove(idx);

                let added_tasks =
                    jval_set_diff(post.get("tasks").as_tla_set(), prev.get("tasks").as_tla_set());
                if let Some(t) = added_tasks.first() {
                    let tkey = tla_task_key(t);
                    self.active_tasks.insert(tkey, (q, rid, Vec::new()));
                    self.exp_started.push((q, rid));
                } else {
                    let u = d.get("units").as_tla_set()[0].as_str();
                    let still_held = prev.get("ostate").tla_fn_get(o).as_str() == "live"
                        && prev.get("table").tla_fn_get(o).tla_fn_get(p).get("u").as_str() == u;
                    if still_held {
                        let page = self.page_of(u);
                        self.exp_completions.push((
                            q,
                            rid,
                            Completion::Replicated { pages: vec![page] },
                        ));
                    } else {
                        self.exp_completions.push((q, rid, Completion::Failed));
                    }
                }
            }

            "SimImport" => {
                let o = args[0].as_str();
                let ps = args[1].as_tla_set();
                let lender_tla = args[2].as_str();
                let g = prev.get("ogroup").tla_fn_get(o).as_str();
                let gm = self.cfg.groups[self.group_by_name[g]].clone();
                let q = self.queue_of_epoch(&gm.epoch);
                let rid = self.alloc_req(q);
                let oid = self.tla_owner_to_rust[o];

                let tables: Vec<(u8, u32, u32)> = if ps.is_empty() {
                    Vec::new()
                } else {
                    let at = pos_index(&self.cfg, ps[0].as_str());
                    vec![(0, at, ps.len() as u32)]
                };
                let lender = if lender_tla == "none" {
                    Lender {
                        endpoint: Some("remote".to_owned()),
                        session: 0,
                        owner: OwnerId(0),
                    }
                } else {
                    let lep = &self.cfg.owner_epoch[lender_tla];
                    Lender {
                        endpoint: None,
                        session: self.epoch_to_client[lep],
                        owner: self.tla_owner_to_rust[lender_tla],
                    }
                };

                self.pool.take(
                    q,
                    rid,
                    Request::Import {
                        owner: oid,
                        tables,
                        lender,
                        push: false,
                        transport: TransportCode(0),
                        trace: 0,
                    },
                );
                let added_tasks =
                    jval_set_diff(post.get("tasks").as_tla_set(), prev.get("tasks").as_tla_set());
                assert_eq!(added_tasks.len(), 1, "SimImport must add 1 task");
                let t = added_tasks[0];
                // The import's new blocks are placed at the units the model took, in the order of
                // their positions; its task starts once they are.
                let places: Vec<String> = ps
                    .iter()
                    .map(|p| {
                        t.get("places")
                            .as_tla_set()
                            .iter()
                            .find(|pr| pr.as_arr()[0].as_str() == p.as_str())
                            .unwrap()
                            .as_arr()[1]
                            .as_str()
                            .to_owned()
                    })
                    .collect();
                self.answer_asked(&places);
                self.drain_outputs();
                let tkey = tla_task_key(t);
                self.active_tasks.insert(tkey, (q, rid, Vec::new()));
                self.exp_started.push((q, rid));
            }

            "SimBorrow" => {
                let o = args[0].as_str();
                let added = jval_set_diff(post.get("tasks").as_tla_set(), prev.get("tasks").as_tla_set());
                if added.is_empty() {
                    // TLA+ set union stutter: an identical borrow task was already in `tasks`.
                    return;
                }
                let t = added[0];
                let mut units: Vec<String> = t
                    .get("units")
                    .as_tla_set()
                    .iter()
                    .map(|v| v.as_str().to_owned())
                    .collect();
                units.sort();
                let ep = &self.cfg.owner_epoch[o];
                let client = self.epoch_to_client[ep];
                let oid = self.tla_owner_to_rust[o];
                let peer = self.next_peer_id;
                self.next_peer_id += 1;
                let res = self.pool.borrow(peer, client, oid);
                assert!(res.is_some(), "step {step_idx} SimBorrow({o}) returned None");
                self.active_borrows.insert((o.to_owned(), units), peer);
                self.drain_outputs();
            }

            "SimGiveBack" => {
                let removed = jval_set_diff(prev.get("tasks").as_tla_set(), post.get("tasks").as_tla_set());
                assert_eq!(removed.len(), 1);
                let o = removed[0].get("o").as_str();
                let ep = &self.cfg.owner_epoch[o];
                let client = self.epoch_to_client[ep];
                let oid = self.tla_owner_to_rust[o];
                let changed = self.pool.give_back(client, oid);
                assert!(changed, "step {step_idx} SimGiveBack({o}) returned false");
                self.drain_outputs();
            }

            "SimReleaseBorrow" => {
                let removed = jval_set_diff(prev.get("tasks").as_tla_set(), post.get("tasks").as_tla_set());
                assert_eq!(removed.len(), 1);
                let t = removed[0];
                let o = t.get("o").as_str();
                let mut units: Vec<String> = t
                    .get("units")
                    .as_tla_set()
                    .iter()
                    .map(|v| v.as_str().to_owned())
                    .collect();
                units.sort();
                let ep = &self.cfg.owner_epoch[o];
                let client = self.epoch_to_client[ep];
                let oid = self.tla_owner_to_rust[o];
                let peer = self
                    .active_borrows
                    .remove(&(o.to_owned(), units))
                    .unwrap_or_else(|| panic!("missing active borrow for {o} at step {step_idx}"));
                let changed = self.pool.release_borrows(peer, (client, oid));
                assert!(changed, "step {step_idx} SimReleaseBorrow({o}) returned false");
                self.drain_outputs();
            }

            "SimBorrowerGone" => {
                // The model replaces the borrow by an expired one, which may already stand
                // (the same blocks borrowed again and closed before): the borrow taken is the
                // one that left `tasks` unexpired.
                let removed = jval_set_diff(prev.get("tasks").as_tla_set(), post.get("tasks").as_tla_set());
                let gone: Vec<&JVal> = removed
                    .into_iter()
                    .filter(|t| t.get("kind").as_str() == "borrow" && !t.get("expired").as_bool())
                    .collect();
                assert_eq!(gone.len(), 1, "step {step_idx} SimBorrowerGone: one borrow closes");
                let t = gone[0];
                let o = t.get("o").as_str();
                let mut units: Vec<String> = t
                    .get("units")
                    .as_tla_set()
                    .iter()
                    .map(|v| v.as_str().to_owned())
                    .collect();
                units.sort();
                let key = (o.to_owned(), units);
                let peer = self
                    .active_borrows
                    .remove(&key)
                    .unwrap_or_else(|| panic!("missing active borrow for {o} at step {step_idx}"));
                // R9: the pool keeps the borrow's blocks and asks for its revocation, one per
                // borrow of the closed connection.
                let asked = self.pool.borrower_gone(peer);
                assert_eq!(asked.len(), 1, "step {step_idx} SimBorrowerGone({o}): one revocation asked");
                self.revokes.entry(key).or_default().extend(asked);
                self.drain_outputs();
            }

            "SimRevoked" => {
                let removed = jval_set_diff(prev.get("tasks").as_tla_set(), post.get("tasks").as_tla_set());
                assert_eq!(removed.len(), 1);
                let t = removed[0];
                let o = t.get("o").as_str();
                let mut units: Vec<String> = t
                    .get("units")
                    .as_tla_set()
                    .iter()
                    .map(|v| v.as_str().to_owned())
                    .collect();
                units.sort();
                let asked = self
                    .revokes
                    .remove(&(o.to_owned(), units))
                    .unwrap_or_else(|| panic!("missing revocation for {o} at step {step_idx}"));
                // Every connection's borrow the model's one expired record stands for is let go.
                for revoke in asked {
                    let released = self.pool.revoked(revoke.revoked());
                    assert!(released, "step {step_idx} SimRevoked({o}) released nothing");
                }
                self.drain_outputs();
            }

            "SimImportEnd" => {
                let removed = jval_set_diff(prev.get("tasks").as_tla_set(), post.get("tasks").as_tla_set());
                assert_eq!(removed.len(), 1);
                let t = removed[0];
                let tkey = tla_task_key(t);
                let (q, rid, _) = self
                    .active_tasks
                    .remove(&tkey)
                    .unwrap_or_else(|| panic!("missing active import task at step {step_idx}"));
                let o = t.get("o").as_str();
                let o_live = prev.get("ostate").tla_fn_get(o).as_str() == "live";
                let places = t.get("places").as_tla_set();

                // Determine `ok`: if non-empty places and o_live, check whether table got populated.
                // If empty places and o_live, inspect `got_completions` after passing `ok = true` or `false`?
                // Wait: for empty places (`ps = {}`), TLC post-state is IDENTICAL for `ok = true` and `ok = false`!
                // Both keep `table` unchanged and `moving = false`; we pass `ok = true` (deterministic) and
                // assert `Completion::Imported { runs: [], evicted: [] }`.
                let ok = if !o_live {
                    false
                } else if places.is_empty() {
                    true
                } else {
                    let p0 = places[0].as_arr()[0].as_str();
                    post.get("table").tla_fn_get(o).tla_fn_get(p0).get("k").as_str() == "private"
                };

                self.pool.ended((q, rid), ok);
                self.drain_outputs();

                if o_live {
                    if ok {
                        let mut placed: Vec<(String, Page)> = places
                            .iter()
                            .map(|pr| {
                                let a = pr.as_arr();
                                (a[0].as_str().to_owned(), self.page_of(a[1].as_str()))
                            })
                            .collect();
                        placed.sort_by_key(|(p, _)| pos_index(&self.cfg, p));
                        let pages = placed.into_iter().map(|(_, page)| page).collect();
                        self.exp_completions
                            .push((q, rid, Completion::Imported { pages }));
                    } else {
                        self.exp_completions.push((q, rid, Completion::Failed));
                    }
                }
            }

            "SimReplicateEnd" => {
                let removed = jval_set_diff(prev.get("tasks").as_tla_set(), post.get("tasks").as_tla_set());
                assert_eq!(removed.len(), 1);
                let t = removed[0];
                let tkey = tla_task_key(t);
                let (q, rid, _) = self
                    .active_tasks
                    .remove(&tkey)
                    .unwrap_or_else(|| panic!("missing active replicate task at step {step_idx}"));
                let o = t.get("o").as_str();
                let p = t.get("p").as_str();
                let to = t.get("to").as_str();
                let to_mem = &self.cfg.groups[self.group_by_name[to]].memory_name;
                let u = t.get("units").as_tla_set()[0].as_str();

                let ok = post
                    .get("valid")
                    .tla_fn_get(u)
                    .as_tla_set()
                    .iter()
                    .any(|m| m.as_str() == to_mem.as_str());

                self.pool.ended((q, rid), ok);
                self.drain_outputs();

                let o_open = self.pool.has_session(q.0);
                if o_open {
                    let still_held = prev.get("ostate").tla_fn_get(o).as_str() == "live"
                        && prev.get("table").tla_fn_get(o).tla_fn_get(p).get("u").as_str() == u;
                    if ok && still_held {
                        let page = self.page_of(u);
                        self.exp_completions.push((
                            q,
                            rid,
                            Completion::Replicated { pages: vec![page] },
                        ));
                    } else {
                        self.exp_completions.push((q, rid, Completion::Failed));
                    }
                }
            }

            "SimCommitUpdate" => {
                let ep = args[0].as_str();
                let epoch_num = self.epoch_to_num[ep];
                self.pool.commit_update(epoch_num);
                self.drain_outputs();
            }

            "SimRollback" => {
                let ep = args[0].as_str();
                let client = self.epoch_to_client[ep];
                let epoch_num = self.epoch_to_num[ep];
                self.pool.close(client);
                self.pool.roll_back(epoch_num);
                self.names.update(&self.pool.open_sessions());
                self.drain_outputs();
            }

            "SimShrink" | "SimGrow" => {
                // `Resize` of the unit's region by one unit, taken from its end or given from
                // its lowest outside unit (the simulation's guards): an arena's by the queue pair
                // that holds its lease, a region of units' by any open session's.
                let u_tla = args[0].as_str();
                let (reg, _) = self.tla_unit_to_rust[u_tla];
                let is_kv = self.cfg.kv_regions.iter().any(|kr| kr.region_id == reg);
                let q = self.resize_queue(reg);
                let prev_units = self.pool.region_units(reg);
                let target = if act == "SimShrink" { prev_units - 1 } else { prev_units + 1 };
                let free_before = self.rust_free_units_in(reg);
                // A region of units shrinks by every free unit at or past the end it is resized
                // to: resized to just past its second highest free unit, its highest free unit
                // leaves alone, whose name the model's unit takes (free units are
                // interchangeable). An arena shrinks at its end.
                let stated = if act == "SimShrink" && !is_kv {
                    let mut free = free_before.iter().rev();
                    let highest = *free.next().expect("a free unit to shrink");
                    let end = free.next().map_or(0, |second| second + 1);
                    assert!(end < prev_units, "step {step_idx} {act}({u_tla}): no end leaves one unit");
                    self.align_unit(prev, u_tla, reg, highest, true);
                    end
                } else {
                    target
                };

                let rid = self.alloc_req(q);
                self.pool.take(
                    q,
                    rid,
                    Request::Resize {
                        arena: u32::from(reg),
                        bytes: u64::from(stated) * UNIT_BYTES,
                    },
                );
                self.drain_outputs();
                let new_units = self.pool.region_units(reg);
                assert_eq!(new_units, target, "step {step_idx} {act}({u_tla}): units {new_units} != {target}");
                self.exp_completions.push((
                    q,
                    rid,
                    Completion::Resized {
                        bytes: u64::from(target) * UNIT_BYTES,
                    },
                ));

                let free_after = self.rust_free_units_in(reg);
                let changed: Vec<u32> = if act == "SimShrink" {
                    free_before.difference(&free_after).copied().collect()
                } else {
                    free_after.difference(&free_before).copied().collect()
                };
                assert_eq!(changed.len(), 1, "step {step_idx} {act}({u_tla}) must change exactly 1 free unit");
                if is_kv || act == "SimShrink" {
                    // A KV unit is a place of the arena, which its offset names; a shrunk unit
                    // was named above.
                    assert_eq!(self.tla_unit_to_rust[u_tla], (reg, changed[0]), "step {step_idx} {act}({u_tla})");
                } else {
                    self.align_unit(prev, u_tla, reg, changed[0], false);
                }
            }

            "SimPrefetch" => {
                let k = args[0].as_str();
                let g = args[1].as_str();
                let gm = self.cfg.groups[self.group_by_name[g]].clone();
                let q = self.queue_of_epoch(&gm.epoch);
                let rid = self.alloc_req(q);
                let key = key_for_tla(k);
                let deadline = self
                    .step_deadlines
                    .get(&step_idx)
                    .copied()
                    .unwrap_or(HUGE_DEADLINE);

                self.pool.take(
                    q,
                    rid,
                    Request::Prefetch {
                        group: gm.gid,
                        class: 0,
                        units: 0,
                        keys: vec![key],
                        deadline,
                    },
                );
                self.drain_outputs();

                let added = jval_set_diff(post.get("tasks").as_tla_set(), prev.get("tasks").as_tla_set());
                assert_eq!(added.len(), 1, "SimPrefetch must add 1 task");
                let t = added[0];
                let tla_h = t.get("h").as_str();
                let hrid = self.cfg.host_region.expect("host region");
                let free_before = self.rust_free_units_from_tla(prev, hrid);
                let free_after = self.rust_free_units_in(hrid);
                let taken: Vec<u32> = free_before.difference(&free_after).copied().collect();
                assert_eq!(taken.len(), 1, "SimPrefetch must allocate 1 host unit");
                self.align_unit(prev, tla_h, hrid, taken[0], true);

                let tkey = tla_task_key(t);
                self.active_tasks.insert(tkey, (q, rid, Vec::new()));
                self.exp_started.push((q, rid));
            }

            "SimStoreRemote" => {
                let k = args[0].as_str();
                let key = key_for_tla(k);
                // Pick the first open group.
                let gm = self
                    .cfg
                    .groups
                    .iter()
                    .find(|gm| self.pool.has_session(gm.client))
                    .cloned()
                    .expect("no open group for SimStoreRemote");
                let q = self.queue_of_epoch(&gm.epoch);
                let rid = self.alloc_req(q);
                let deadline = self
                    .step_deadlines
                    .get(&step_idx)
                    .copied()
                    .unwrap_or(HUGE_DEADLINE);
                let put_dur = deadline.saturating_sub(self.pool.now());
                self.pool.set_deadlines_ns(HUGE_DEADLINE, put_dur);

                self.pool.take(
                    q,
                    rid,
                    Request::Store {
                        group: gm.gid,
                        keys: vec![key],
                        tier: Medium::Remote,
                    },
                );
                self.drain_outputs();

                let added = jval_set_diff(post.get("tasks").as_tla_set(), prev.get("tasks").as_tla_set());
                assert_eq!(added.len(), 1, "SimStoreRemote must add 1 task");
                let tkey = tla_task_key(added[0]);
                self.active_tasks.insert(tkey, (q, rid, Vec::new()));
                self.exp_started.push((q, rid));
            }

            "SimDeadline" => {
                let removed = jval_set_diff(prev.get("tasks").as_tla_set(), post.get("tasks").as_tla_set());
                assert_eq!(removed.len(), 1);
                let t = removed[0];
                let tkey = tla_task_key(t);
                let (q, rid, _) = self.active_tasks[&tkey].clone();
                let target_now = 1_000_000 + (step_idx as u64) * 10;
                let changed = self.pool.tick(target_now);
                assert!(changed, "step {step_idx} SimDeadline tick({target_now}) returned false");
                self.drain_outputs();

                self.exp_stopped.push((q, rid));
                let comp = match t.get("kind").as_str() {
                    "prefetch" => Completion::Prefetched { found: 0 },
                    "put" => Completion::Stored { keys: Vec::new() },
                    other => panic!("unexpected deadline task kind {other}"),
                };
                self.exp_completions.push((q, rid, comp));
            }

            "SimPrefetchEnd" => {
                let removed = jval_set_diff(prev.get("tasks").as_tla_set(), post.get("tasks").as_tla_set());
                assert_eq!(removed.len(), 1);
                let t = removed[0];
                let tkey = tla_task_key(t);
                let (q, rid, _) = self
                    .active_tasks
                    .remove(&tkey)
                    .unwrap_or_else(|| panic!("missing active prefetch at step {step_idx}"));
                let k = t.get("k").as_str();
                let expired = t.get("expired").as_bool();
                let found = !expired && post.get("hcache").tla_fn_get(k).as_str() == t.get("h").as_str();

                if found {
                    self.pool.done((q, rid), 1);
                    self.drain_outputs();
                    self.exp_completions.push((
                        q,
                        rid,
                        Completion::Prefetched { found: 1 },
                    ));
                } else {
                    self.pool.ended((q, rid), false);
                    self.drain_outputs();
                    if !expired {
                        self.exp_completions.push((
                            q,
                            rid,
                            Completion::Prefetched { found: 0 },
                        ));
                    }
                }
            }

            "SimPutEnd" => {
                let removed = jval_set_diff(prev.get("tasks").as_tla_set(), post.get("tasks").as_tla_set());
                assert_eq!(removed.len(), 1);
                let t = removed[0];
                let tkey = tla_task_key(t);
                let (q, rid, _) = self
                    .active_tasks
                    .remove(&tkey)
                    .unwrap_or_else(|| panic!("missing active put at step {step_idx}"));
                let k = t.get("k").as_str();
                let expired = t.get("expired").as_bool();
                let stored = !expired
                    && post
                        .get("remote")
                        .as_tla_set()
                        .iter()
                        .any(|v| v.as_str() == k);

                if stored {
                    self.pool.done((q, rid), 0);
                    self.drain_outputs();
                    self.exp_completions.push((
                        q,
                        rid,
                        Completion::Stored {
                            keys: vec![key_for_tla(k)],
                        },
                    ));
                } else {
                    self.pool.ended((q, rid), false);
                    self.drain_outputs();
                    if !expired {
                        self.exp_completions
                            .push((q, rid, Completion::Stored { keys: Vec::new() }));
                    }
                }
            }

            "SimLose" => {
                let ep = args[0].as_str();
                let client = self.epoch_to_client[ep];

                // Any in-flight task (import / replicate / non-expired tier task) belonging to `client`
                // will be pushed onto `stopped` by `pool.close(client)`.
                let mut stopped_mine: Vec<(QueueId, RequestId)> = Vec::new();
                for (tkey, &(q, rid, _)) in &self.active_tasks {
                    if q.0 == client {
                        let still_waiting_resp = match tkey.kind.as_str() {
                            "import" | "replicate" => true,
                            "prefetch" | "put" => {
                                // Check whether TLC task was not already expired.
                                prev.get("tasks")
                                    .as_tla_set()
                                    .iter()
                                    .find(|tv| tla_task_key(tv) == *tkey)
                                    .is_some_and(|tv| !tv.get("expired").as_bool())
                            }
                            _ => false,
                        };
                        if still_waiting_resp {
                            stopped_mine.push((q, rid));
                        }
                    }
                }
                stopped_mine.sort();
                self.exp_stopped.extend(stopped_mine);

                // Clean up pending deferred maps and worker copies of `client`.
                self.copy_map.retain(|_, (q, _, _)| q.0 != client);
                self.pending_commits.retain(|(_, _, _, q, _)| q.0 != client);
                self.pending_finishes.retain(|_, (q, _, _)| q.0 != client);
                self.pending_lends.retain(|_, (q, _)| q.0 != client);
                self.pending_replicates.retain(|(_, _, _, q, _)| q.0 != client);

                self.pool.close(client);
                self.names.update(&self.pool.open_sessions());
                self.drain_outputs();
                self.promote_lessees(client);
            }

            other => panic!("unhandled TLC action {other} at step {step_idx}"),
        }
    }

    fn is_moving_tla(&self, st: &JVal, o: &str) -> bool {
        st.get("tasks")
            .as_tla_set()
            .iter()
            .any(|t| matches!(t.get("kind").as_str(), "lend" | "import") && t.get("o").as_str() == o)
            || st
                .get("deferred")
                .as_tla_set()
                .iter()
                .any(|d| d.get("kind").as_str() == "lend" && d.get("o").as_str() == o)
    }

    fn rust_free_units_in(&self, region: u8) -> BTreeSet<u32> {
        let mut out = BTreeSet::new();
        let stated = self.pool.replay_stated(&self.names, &[], 0);
        for line in stated.lines() {
            if let Some(rest) = line.strip_prefix("free ") {
                for tok in rest.split_whitespace() {
                    let (r_str, span) = tok.split_once(':').unwrap();
                    if r_str.parse::<u8>().unwrap() != region {
                        continue;
                    }
                    if let Some((lo, hi)) = span.split_once('-') {
                        for u in lo.parse::<u32>().unwrap()..=hi.parse::<u32>().unwrap() {
                            out.insert(u);
                        }
                    } else {
                        out.insert(span.parse::<u32>().unwrap());
                    }
                }
            }
        }
        out
    }

    fn rust_free_units_from_tla(&self, st: &JVal, region: u8) -> BTreeSet<u32> {
        let mut out = BTreeSet::new();
        for u in tla_free_set(st) {
            if let Some(&(r, idx)) = self.tla_unit_to_rust.get(&u) {
                if r == region {
                    out.insert(idx);
                }
            }
        }
        out
    }

    /// Asserts exact output equality, `pool.check().is_ok()`, P7 capacity identity per region,
    /// and line-for-line canonical `replay_stated` agreement against TLC `st`.
    fn verify_settled(&mut self, trace_idx: usize, step_idx: usize, act: &str, st: &JVal) {
        // 1. Structural invariant check on real `BufferPool`.
        if let Err(err) = self.pool.check() {
            panic!(
                "cfg={} trace={trace_idx} step={step_idx} ({act}): BufferPool::check() failed: {err}",
                self.cfg.name
            );
        }

        // 2. Exact item-for-item completions, started, stopped equality.
        // Sort by `(QueueId, RequestId)` to stay invariant under settle-burst internal ordering
        // while keeping exact 1-to-1 `(queue, req_id, Completion)` identity!
        let mut got_c = std::mem::take(&mut self.got_completions);
        let mut exp_c = std::mem::take(&mut self.exp_completions);
        got_c.sort_by_key(|(q, r, _)| (*q, *r));
        exp_c.sort_by_key(|(q, r, _)| (*q, *r));
        if got_c != exp_c {
            panic!(
                "cfg={} trace={trace_idx} step={step_idx} ({act}): completions mismatch!\n  expected: {exp_c:?}\n  actual:   {got_c:?}",
                self.cfg.name
            );
        }

        let mut got_s = std::mem::take(&mut self.got_started);
        let mut exp_s = std::mem::take(&mut self.exp_started);
        got_s.sort();
        exp_s.sort();
        if got_s != exp_s {
            panic!(
                "cfg={} trace={trace_idx} step={step_idx} ({act}): started tasks mismatch!\n  expected: {exp_s:?}\n  actual:   {got_s:?}",
                self.cfg.name
            );
        }

        let mut got_st = std::mem::take(&mut self.got_stopped);
        let mut exp_st = std::mem::take(&mut self.exp_stopped);
        got_st.sort();
        exp_st.sort();
        if got_st != exp_st {
            panic!(
                "cfg={} trace={trace_idx} step={step_idx} ({act}): stopped tasks mismatch!\n  expected: {exp_st:?}\n  actual:   {got_st:?}",
                self.cfg.name
            );
        }

        // 3. Per-region P7 capacity identity (`free + private + shared + retired == region_units`)
        //    and exact member/free counts against TLC.
        let counts = self.pool.counts();
        let tla_mem = tla_member_set(st);
        let tla_free = tla_free_set(st);
        let all_regions: BTreeSet<u8> = self.rust_unit_to_tla.keys().map(|&(r, _)| r).collect();
        for r in all_regions {
            let rust_units = self.pool.region_units(r);
            let tla_r_mem = tla_mem
                .iter()
                .filter(|u| self.tla_unit_to_rust[*u].0 == r)
                .count() as u32;
            assert_eq!(
                rust_units, tla_r_mem,
                "cfg={} trace={trace_idx} step={step_idx} ({act}): region {r} units {rust_units} != tla member {tla_r_mem}",
                self.cfg.name
            );
            let rust_free = self.rust_free_units_in(r).len() as u32;
            let tla_r_free = tla_free
                .iter()
                .filter(|u| self.tla_unit_to_rust[*u].0 == r)
                .count() as u32;
            assert_eq!(
                rust_free, tla_r_free,
                "cfg={} trace={trace_idx} step={step_idx} ({act}): region {r} free {rust_free} != tla free {tla_r_free}",
                self.cfg.name
            );
            let mut priv_c = 0u32;
            let mut shar_c = 0u32;
            let mut ret_c = 0u32;
            for (&(cr, _, bs), &cnt) in &counts {
                if cr == r {
                    match bs {
                        BlockState::Private => priv_c += cnt,
                        BlockState::Shared => shar_c += cnt,
                        BlockState::Retired => ret_c += cnt,
                    }
                }
            }
            assert_eq!(
                rust_free + priv_c + shar_c + ret_c,
                rust_units,
                "cfg={} trace={trace_idx} step={step_idx} ({act}): P7 capacity identity failed in region {r}: free={rust_free} priv={priv_c} shar={shar_c} ret={ret_c} != units={rust_units}",
                self.cfg.name
            );
        }

        // 4. Full line-for-line canonical state projection (`replay_stated`) agreement!
        let owners_arg: Vec<(QueueId, OwnerId)> = self
            .tla_owner_to_rust
            .iter()
            .map(|(tla_o, &oid)| (self.queue_of_epoch(&self.cfg.owner_epoch[tla_o]), oid))
            .collect();
        let ncopy = st.get("ncopy").as_u64() as u32;
        let rust_stated = self.pool.replay_stated(&self.names, &owners_arg, ncopy);
        let tla_stated = self.tla_to_stated(st);

        if rust_stated != tla_stated {
            let r_set: BTreeSet<&str> = rust_stated.lines().collect();
            let t_set: BTreeSet<&str> = tla_stated.lines().collect();
            let only_rust: Vec<&&str> = r_set.difference(&t_set).collect();
            let only_tla: Vec<&&str> = t_set.difference(&r_set).collect();
            panic!(
                "cfg={} trace={trace_idx} step={step_idx} ({act}): FULL STATE MISMATCH!\n  only in Rust: {only_rust:?}\n  only in TLC:  {only_tla:?}\n--- Rust ---\n{rust_stated}\n--- TLC ---\n{tla_stated}",
                self.cfg.name
            );
        }
    }

    /// Projects TLC state `st` into the exact canonical line format of `BufferPool::replay_stated`.
    fn tla_to_stated(&self, st: &JVal) -> String {
        let mut lines: Vec<String> = Vec::new();
        let ncopy = st.get("ncopy").as_u64();
        lines.push(format!("ncopy {ncopy}"));

        let lost: BTreeSet<&str> = st
            .get("lost")
            .as_tla_set()
            .iter()
            .map(|v| v.as_str())
            .collect();
        let is_open_epoch = |ep: &str| -> bool {
            !lost.contains(ep) && st.get("trial").tla_fn_get(ep).as_str() != "rolled"
        };

        // `completed` line
        let mut comp_map: BTreeMap<String, u64> = BTreeMap::new();
        for gm in &self.cfg.groups {
            if is_open_epoch(&gm.epoch) {
                comp_map.insert(self.group_str(&gm.name), tla_completed_of(st, &gm.name));
            }
        }
        let comp_line = comp_map
            .iter()
            .fold("completed".to_owned(), |acc, (g, v)| format!("{acc} {g}={v}"));
        lines.push(comp_line);

        // `epoch` lines
        let mut referenced_closed: BTreeSet<String> = BTreeSet::new();
        for k in &self.cfg.keys {
            let vis = st.get("vis").tla_fn_get(k);
            if st.get("cache").tla_fn_get(k).as_str() != "none" {
                let vd = vis.get("d").as_str();
                if vd != "none" {
                    referenced_closed.insert(vd.to_owned());
                }
            }
            if st.get("hcache").tla_fn_get(k).as_str() != "none" {
                let vh = vis.get("h").as_str();
                if vh != "none" {
                    referenced_closed.insert(vh.to_owned());
                }
            }
        }
        for ep in &self.cfg.epochs {
            let tr = st.get("trial").tla_fn_get(ep).as_str();
            if is_open_epoch(ep) {
                lines.push(format!("epoch {} open trial={tr}", self.epoch_str(ep)));
            } else if tr == "yes" || referenced_closed.contains(ep) {
                lines.push(format!("epoch {} closed trial={tr}", self.epoch_str(ep)));
            }
        }

        // `free` line
        let tla_free = tla_free_set(st);
        let mut by_reg: BTreeMap<u8, Vec<u32>> = BTreeMap::new();
        for u in &tla_free {
            let (r, idx) = self.tla_unit_to_rust[u];
            by_reg.entry(r).or_default().push(idx);
        }
        let mut free_tokens: Vec<String> = Vec::new();
        for (r, mut idxs) in by_reg {
            idxs.sort_unstable();
            let mut joined: Vec<(u32, u32)> = Vec::new();
            for u in idxs {
                match joined.last_mut() {
                    Some(prev) if prev.1 + 1 == u => prev.1 = u,
                    _ => joined.push((u, u)),
                }
            }
            for (lo, hi) in joined {
                if lo == hi {
                    free_tokens.push(format!("{r}:{lo}"));
                } else {
                    free_tokens.push(format!("{r}:{lo}-{hi}"));
                }
            }
        }
        lines.push(format!("free {}", free_tokens.join(" ")));

        // `owner` lines + collect units for `valid`
        let mut valid_units: BTreeSet<String> = BTreeSet::new();
        for (tla_o, ep) in &self.cfg.owner_epoch {
            if !is_open_epoch(ep) {
                continue;
            }
            if !self.tla_owner_to_rust.contains_key(tla_o) {
                continue;
            }
            let os = st.get("ostate").tla_fn_get(tla_o).as_str();
            let oname = self.owner_str(tla_o);
            if os == "live" {
                let g = st.get("ogroup").tla_fn_get(tla_o).as_str();
                let sl = st.get("oslot").tla_fn_get(tla_o).as_str();
                let mut line = format!("owner {oname} live {} slot={}", self.group_str(g), self.unit_str(sl));
                for (pi, p) in self.cfg.positions.iter().enumerate() {
                    let e = st.get("table").tla_fn_get(tla_o).tla_fn_get(p);
                    let ek = e.get("k").as_str();
                    if ek != "none" {
                        let eu = e.get("u").as_str();
                        valid_units.insert(eu.to_owned());
                        line.push_str(&format!(" p{pi}={ek}:{}", self.unit_str(eu)));
                    }
                }
                lines.push(line);
            } else {
                lines.push(format!("owner {oname} {os}"));
            }
        }

        // `key` lines
        let remote_set: BTreeSet<&str> = st
            .get("remote")
            .as_tla_set()
            .iter()
            .map(|v| v.as_str())
            .collect();
        for k in &self.cfg.keys {
            let d = st.get("cache").tla_fn_get(k).as_str();
            let h = st.get("hcache").tla_fn_get(k).as_str();
            let rem = remote_set.contains(k.as_str());
            if d == "none" && h == "none" && !rem {
                continue;
            }
            let d_str = if d == "none" {
                "-".to_owned()
            } else {
                valid_units.insert(d.to_owned());
                self.unit_str(d)
            };
            let h_str = if h == "none" {
                "-".to_owned()
            } else {
                valid_units.insert(h.to_owned());
                self.unit_str(h)
            };
            let vis = st.get("vis").tla_fn_get(k);
            let vd = if d == "none" || vis.get("d").as_str() == "none" {
                "-".to_owned()
            } else {
                self.epoch_str(vis.get("d").as_str())
            };
            let vh = if h == "none" || vis.get("h").as_str() == "none" {
                "-".to_owned()
            } else {
                self.epoch_str(vis.get("h").as_str())
            };
            lines.push(format!(
                "key {} d={d_str} h={h_str} remote={} vd={vd} vh={vh}",
                key_for_tla(k).hex(),
                u8::from(rem)
            ));
        }

        // Helper for pending stamps formatting
        let format_pending = |ep: &str, after: &JVal| -> String {
            let mut waits: BTreeMap<String, u64> = BTreeMap::new();
            for gm in &self.cfg.groups {
                if gm.epoch == ep {
                    let s = after.tla_fn_get(&gm.name).as_u64();
                    if s > tla_completed_of(st, &gm.name) {
                        waits.insert(self.group_str(&gm.name), s);
                    }
                }
            }
            waits
                .into_iter()
                .map(|(g, s)| format!("{g}:{s}"))
                .collect::<Vec<_>>()
                .join(",")
        };

        // Helper for `copy_line`
        let copy_line = |c: &JVal| -> String {
            let kind = c.get("kind").as_str();
            let g = c.get("g").as_str();
            let gm = &self.cfg.groups[self.group_by_name[g]];
            let read_s = self.unit_str(c.get("read").as_str());
            let write_s = self.unit_str(c.get("write").as_str());
            let s_ep = self.epoch_str(&gm.epoch);
            let (o_str, p_str, fill_u8, mem_str, k_str, parts_str) = match kind {
                "clone" => (
                    self.owner_str(c.get("o").as_str()),
                    pos_index(&self.cfg, c.get("p").as_str()).to_string(),
                    0u8,
                    format!("m{}", gm.memory_bit),
                    "-".to_owned(),
                    String::new(),
                ),
                "load" => (
                    self.owner_str(c.get("o").as_str()),
                    pos_index(&self.cfg, c.get("p").as_str()).to_string(),
                    u8::from(c.get("fill").as_bool()),
                    format!("m{}", gm.memory_bit),
                    key_for_tla(c.get("k").as_str()).hex(),
                    String::new(),
                ),
                "restore" => (
                    self.owner_str(c.get("o").as_str()),
                    "-".to_owned(),
                    0u8, // Rust copies.rs::restore sets `fill: false`
                    "-".to_owned(),
                    "-".to_owned(),
                    String::new(),
                ),
                "save" => {
                    let o = c.get("o").as_str();
                    let owner_live = st.get("ostate").tla_fn_get(o).as_str() == "live"
                        && st.get("oslot").tla_fn_get(o).as_str() == c.get("read").as_str();
                    let os = if owner_live {
                        self.owner_str(o)
                    } else {
                        "-".to_owned()
                    };
                    let mut pbits: Vec<u8> = gm
                        .parts_names
                        .iter()
                        .map(|p| self.tla_part_to_bit[p])
                        .collect();
                    pbits.sort_unstable();
                    let pstr: Vec<String> = pbits.iter().map(|b| format!("m{b}")).collect();
                    (
                        os,
                        "-".to_owned(),
                        0u8,
                        "-".to_owned(),
                        key_for_tla(c.get("k").as_str()).hex(),
                        pstr.join(","),
                    )
                }
                "store" => {
                    let fill = c.get("fill").as_bool();
                    let mut pbits: Vec<u8> = if fill {
                        c.get("parts")
                            .as_tla_set()
                            .iter()
                            .map(|p| self.tla_part_to_bit[p.as_str()])
                            .collect()
                    } else {
                        gm.parts_names
                            .iter()
                            .map(|p| self.tla_part_to_bit[p])
                            .collect()
                    };
                    pbits.sort_unstable();
                    let pstr: Vec<String> = pbits.iter().map(|b| format!("m{b}")).collect();
                    (
                        "-".to_owned(),
                        "-".to_owned(),
                        u8::from(fill),
                        "-".to_owned(),
                        key_for_tla(c.get("k").as_str()).hex(),
                        pstr.join(","),
                    )
                }
                other => panic!("unexpected copy kind {other}"),
            };
            format!(
                "kind={kind} o={o_str} p={p_str} read={read_s} write={write_s} fill={fill_u8} mem={mem_str} k={k_str} parts={parts_str} s={s_ep}"
            )
        };

        // `deferred` lines
        for d in st.get("deferred").as_tla_set() {
            match d.get("kind").as_str() {
                "release" => {
                    let units: BTreeSet<String> = d
                        .get("units")
                        .as_tla_set()
                        .iter()
                        .map(|u| self.unit_str(u.as_str()))
                        .collect();
                    let u_str = units.into_iter().collect::<Vec<_>>().join(" ");
                    // Rust `retire()` inserts one `Deferred::Release` per unreached stamp!
                    for gm in &self.cfg.groups {
                        let s = d.get("after").tla_fn_get(&gm.name).as_u64();
                        if s > tla_completed_of(st, &gm.name) && is_open_epoch(&gm.epoch) {
                            lines.push(format!(
                                "release after={}:{s} {u_str}",
                                self.group_str(&gm.name)
                            ));
                        }
                    }
                }
                "commit" => {
                    let o = d.get("o").as_str();
                    let ep = &self.cfg.owner_epoch[o];
                    let p = pos_index(&self.cfg, d.get("p").as_str());
                    let u = d.get("units").as_tla_set()[0].as_str();
                    valid_units.insert(u.to_owned());
                    let k = key_for_tla(d.get("k").as_str()).hex();
                    lines.push(format!(
                        "commit o={} p={p} u={} k={k} after={}",
                        self.owner_str(o),
                        self.unit_str(u),
                        format_pending(ep, d.get("after"))
                    ));
                }
                "finish" => {
                    let cid = d.get("c").as_i64();
                    let ok = u8::from(d.get("ok").as_bool());
                    let c = st
                        .get("copies")
                        .as_tla_set()
                        .iter()
                        .find(|c| c.get("id").as_i64() == cid)
                        .expect("finish deferred without copy");
                    let ep = &self.cfg.groups[self.group_by_name[c.get("g").as_str()]].epoch;
                    lines.push(format!(
                        "finish ok={ok} after={} {}",
                        format_pending(ep, d.get("after")),
                        copy_line(c)
                    ));
                }
                "lend" => {
                    let o = d.get("o").as_str();
                    let ep = &self.cfg.owner_epoch[o];
                    lines.push(format!(
                        "lend o={} after={}",
                        self.owner_str(o),
                        format_pending(ep, d.get("after"))
                    ));
                }
                "replicate" => {
                    let o = d.get("o").as_str();
                    let ep = &self.cfg.owner_epoch[o];
                    let p = pos_index(&self.cfg, d.get("p").as_str());
                    let to = d.get("to").as_str();
                    let u = d.get("units").as_tla_set()[0].as_str();
                    lines.push(format!(
                        "replicate o={} p={p} to={} u={} after={}",
                        self.owner_str(o),
                        self.group_str(to),
                        self.unit_str(u),
                        format_pending(ep, d.get("after"))
                    ));
                }
                other => panic!("unexpected deferred kind {other}"),
            }
        }

        // `valid` lines for all units referenced by owner tables, deferred commits, and cache
        for u in valid_units {
            let mut bits: Vec<u8> = st
                .get("valid")
                .tla_fn_get(&u)
                .as_tla_set()
                .iter()
                .map(|m| {
                    let ms = m.as_str();
                    if let Some(&b) = self.tla_mem_to_bit.get(ms) {
                        b
                    } else {
                        self.tla_part_to_bit[ms]
                    }
                })
                .collect();
            bits.sort_unstable();
            bits.dedup();
            let mstr: Vec<String> = bits.iter().map(|b| format!("m{b}")).collect();
            lines.push(format!("valid {} {}", self.unit_str(&u), mstr.join(" ")).trim_end().to_owned());
        }

        // `copy` lines
        for c in st.get("copies").as_tla_set() {
            lines.push(format!("copy {}", copy_line(c)));
        }

        // `tasks` lines (`lend`, `borrow`, `import`, `replicate`, `prefetch`, `put`)
        for t in st.get("tasks").as_tla_set() {
            match t.get("kind").as_str() {
                "lend" => {
                    let o = t.get("o").as_str();
                    let ep = &self.cfg.owner_epoch[o];
                    if is_open_epoch(ep) && st.get("ostate").tla_fn_get(o).as_str() == "live" {
                        lines.push(format!("lent o={}", self.owner_str(o)));
                    }
                }
                "borrow" => {
                    let o = t.get("o").as_str();
                    let held: BTreeSet<String> = t
                        .get("units")
                        .as_tla_set()
                        .iter()
                        .map(|u| self.unit_str(u.as_str()))
                        .collect();
                    let h_str = held.into_iter().collect::<Vec<_>>().join(" ");
                    lines.push(format!("borrow o={} {h_str}", self.owner_str(o)).trim_end().to_owned());
                }
                "import" => {
                    let o = t.get("o").as_str();
                    let mut line = format!("task import o={}", self.owner_str(o));
                    let mut places: Vec<(u32, String)> = t
                        .get("places")
                        .as_tla_set()
                        .iter()
                        .map(|pr| {
                            let a = pr.as_arr();
                            (pos_index(&self.cfg, a[0].as_str()), self.unit_str(a[1].as_str()))
                        })
                        .collect();
                    places.sort_by_key(|(pi, _)| *pi);
                    for (pi, us) in &places {
                        line.push_str(&format!(" p{pi}={us}"));
                    }
                    let writes: BTreeSet<&str> = t
                        .get("writes")
                        .as_tla_set()
                        .iter()
                        .map(|w| w.as_str())
                        .collect();
                    let reads: BTreeSet<String> = t
                        .get("units")
                        .as_tla_set()
                        .iter()
                        .filter(|u| !writes.contains(u.as_str()))
                        .map(|u| self.unit_str(u.as_str()))
                        .collect();
                    let r_str = if reads.is_empty() {
                        "-".to_owned()
                    } else {
                        reads.into_iter().collect::<Vec<_>>().join(",")
                    };
                    line.push_str(&format!(" reads={r_str}"));
                    lines.push(line);
                }
                "replicate" => {
                    let o = t.get("o").as_str();
                    let p = pos_index(&self.cfg, t.get("p").as_str());
                    let to = t.get("to").as_str();
                    let u = t.get("units").as_tla_set()[0].as_str();
                    lines.push(format!(
                        "task replicate o={} p={p} to={} u={}",
                        self.owner_str(o),
                        self.group_str(to),
                        self.unit_str(u)
                    ));
                }
                "prefetch" => {
                    let h = self.unit_str(t.get("h").as_str());
                    let exp = u8::from(t.get("expired").as_bool());
                    let k = key_for_tla(t.get("k").as_str()).hex();
                    let g = t.get("to").as_str();
                    let gm = &self.cfg.groups[self.group_by_name[g]];
                    let mut pbits: Vec<u8> = gm
                        .parts_names
                        .iter()
                        .map(|pn| self.tla_part_to_bit[pn])
                        .collect();
                    pbits.sort_unstable();
                    let pstr: Vec<String> = pbits.iter().map(|b| format!("m{b}")).collect();
                    lines.push(format!(
                        "task prefetch h={h} expired={exp} k={k} parts={} s={}",
                        pstr.join(","),
                        self.epoch_str(&gm.epoch)
                    ));
                }
                "put" => {
                    let h = self.unit_str(t.get("h").as_str());
                    let exp = u8::from(t.get("expired").as_bool());
                    let k = key_for_tla(t.get("k").as_str()).hex();
                    lines.push(format!("task put h={h} expired={exp} k={k} parts= s=-"));
                }
                other => panic!("unexpected task kind {other}"),
            }
        }

        lines.sort_unstable();
        lines.dedup();
        lines.join("\n")
    }
}

/// Pre-scans a TLC trace to match each `SimPrefetch` / `SimStoreRemote` step with the
/// future `SimDeadline` step (if any) that expires its task, assigning deadline
/// `1_000_000 + deadline_step_idx * 10`.
fn compute_step_deadlines(trace: &[JVal]) -> BTreeMap<usize, u64> {
    let mut active_start: BTreeMap<TaskKey, usize> = BTreeMap::new();
    let mut out: BTreeMap<usize, u64> = BTreeMap::new();

    for i in 1..trace.len() {
        let act = trace[i].get("action").as_str();
        let prev = trace[i - 1].get("state");
        let post = trace[i].get("state");
        match act {
            "SimPrefetch" | "SimStoreRemote" => {
                let added = jval_set_diff(post.get("tasks").as_tla_set(), prev.get("tasks").as_tla_set());
                if let Some(t) = added.first() {
                    active_start.insert(tla_task_key(t), i);
                }
            }
            "SimDeadline" => {
                let removed = jval_set_diff(prev.get("tasks").as_tla_set(), post.get("tasks").as_tla_set());
                if let Some(t) = removed.first() {
                    if let Some(start_idx) = active_start.get(&tla_task_key(t)).copied() {
                        out.insert(start_idx, 1_000_000 + (i as u64) * 10);
                    }
                }
            }
            "SimPrefetchEnd" | "SimPutEnd" => {
                let removed = jval_set_diff(prev.get("tasks").as_tla_set(), post.get("tasks").as_tla_set());
                if let Some(t) = removed.first() {
                    active_start.remove(&tla_task_key(t));
                }
            }
            _ => {}
        }
    }
    out
}

fn main() {
    let path = std::env::args().nth(1).expect("usage: driver <sim.json>");
    let text = std::fs::read_to_string(&path).expect("read sim json");
    let root = JParser::new(&text).parse();
    let cfg_j = root.get("meta");
    let cfg_name = cfg_j.get("name").as_str();
    let traces = root.get("traces").as_arr();

    let mut total_steps: usize = 0;
    let mut actions_seen: BTreeSet<String> = BTreeSet::new();
    // Traces whose comparison ends at a step the pool's interface cannot be offered.
    let mut ended_early: usize = 0;

    for (ti, tr) in traces.iter().enumerate() {
        let steps = tr.as_arr();
        let mut drv = Driver::new(cfg_j, steps);
        drv.verify_settled(ti, 0, "Init", steps[0].get("state"));

        for si in 1..steps.len() {
            let act = steps[si].get("action").as_str();
            let args = steps[si].get("args").as_arr();
            let prev = steps[si - 1].get("state");
            let post = steps[si].get("state");

            if std::env::var_os("BP_TRACE").is_some() {
                eprintln!("trace {ti} step {si}: {act} {args:?}");
            }
            // The model's control plane evicts at any time, the pool only on a request of an
            // open session's queue pair: once every session is closed, an eviction has no
            // counterpart, and the trace is compared up to the state before it.
            if act == "SimEvict" && !drv.any_session_open() {
                ended_early += 1;
                break;
            }
            drv.run_step(si, act, args, prev, post);
            actions_seen.insert(act.to_owned());
            total_steps += 1;

            // Check whether the next TLC step continues an eager settle/sweep burst.
            let next_is_due = si + 1 < steps.len()
                && is_due_or_sweep(steps[si + 1].get("action").as_str());

            if !next_is_due {
                // If the trace was truncated by `-depth` while TLC still had due work or
                // rolled-back copies awaiting sweep, Rust already ran them eagerly; still
                // verify `pool.check().is_ok()`.
                let truncated_mid_burst = si + 1 == steps.len()
                    && (drv.has_tla_due_or_sweep(post));
                if truncated_mid_burst {
                    drv.pool.check().expect("BufferPool::check() at truncated depth");
                } else {
                    drv.verify_settled(ti, si, act, post);
                }
            }
        }
    }

    let act_list: Vec<&str> = actions_seen.iter().map(String::as_str).collect();
    println!(
        "ok    tlc->rust buffer-pool {cfg_name}: {} traces ({ended_early} ended at an eviction with no session open), {total_steps} steps, {} actions ({}), 0 mismatches",
        traces.len(),
        act_list.len(),
        act_list.join(",")
    );
}

impl Driver {
    /// Whether a session of any epoch of the configuration is open, so that a request can be
    /// issued on its queue pair.
    fn any_session_open(&self) -> bool {
        self.cfg
            .epochs
            .iter()
            .any(|ep| self.pool.has_session(self.epoch_to_client[ep]))
    }

    fn has_tla_due_or_sweep(&self, st: &JVal) -> bool {
        for d in st.get("deferred").as_tla_set() {
            if tla_after_reached(st, d.get("after"), &self.cfg.groups) {
                if d.get("kind").as_str() != "replicate" {
                    return true;
                }
                let u = d.get("units").as_tla_set()[0].as_str();
                let to = d.get("to").as_str();
                let to_mem = &self.cfg.groups[self.group_by_name[to]].memory_name;
                let blocked_copy = st.get("copies").as_tla_set().iter().any(|c| {
                    c.get("fill").as_bool()
                        && c.get("write").as_str() == u
                        && &self.cfg.groups[self.group_by_name[c.get("g").as_str()]].memory_name == to_mem
                });
                let blocked_task = st.get("tasks").as_tla_set().iter().any(|t| {
                    t.get("kind").as_str() == "replicate"
                        && &self.cfg.groups[self.group_by_name[t.get("to").as_str()]].memory_name == to_mem
                        && t.get("writes").as_tla_set().iter().any(|w| w.as_str() == u)
                });
                if !blocked_copy && !blocked_task {
                    return true;
                }
            }
        }
        // Check swept rolled-back copies
        for k in &self.cfg.keys {
            let vis = st.get("vis").tla_fn_get(k);
            let d = st.get("cache").tla_fn_get(k).as_str();
            if d != "none" && vis.get("d").as_str() != "none" {
                if st.get("trial").tla_fn_get(vis.get("d").as_str()).as_str() == "rolled" {
                    return true;
                }
            }
            let h = st.get("hcache").tla_fn_get(k).as_str();
            if h != "none" && vis.get("h").as_str() != "none" {
                if st.get("trial").tla_fn_get(vis.get("h").as_str()).as_str() == "rolled" {
                    return true;
                }
            }
        }
        false
    }
}
"""
)


def compile_driver(
    deps_tuple: tuple[Path, Path, Path, Path],
    tmp_path: Path,
) -> Path:
    """Compile minimal `evoserve_core` (`--cfg feature="verification"`, NO `serde`) + driver binary."""
    deps, vstd_rlib, builtin_rlib, macros_so = deps_tuple
    rustc = _tool_paths.find_rustc()
    src_dir = tmp_path / "src"
    shared_hazards.copy_core_subset(("buffer_pool",), src_dir, BUFFER_POOL_DRIVER_RS)
    core_rlib = tmp_path / "libevoserve_core.rlib"
    res_lib = subprocess.run(
        [
            rustc,
            "--edition=2024",
            "-C",
            "panic=abort",
            "--cfg",
            'feature="verification"',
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
            str(src_dir / "lib.rs"),
            "-o",
            str(core_rlib),
        ],
        capture_output=True,
        text=True,
    )
    if res_lib.returncode != 0:
        raise RuntimeError(f"failed to compile evoserve_core for buffer-pool:\n{res_lib.stderr}")

    drv_rs = tmp_path / "driver.rs"
    drv_rs.write_text(BUFFER_POOL_DRIVER_RS)
    drv_bin = tmp_path / "driver"
    res_bin = subprocess.run(
        [
            rustc,
            "--edition=2024",
            "-C",
            "panic=abort",
            "--crate-type=bin",
            "-Awarnings",
            "-L",
            f"dependency={deps}",
            "-L",
            f"dependency={tmp_path}",
            "--extern",
            f"evoserve_core={core_rlib}",
            str(drv_rs),
            "-o",
            str(drv_bin),
        ],
        capture_output=True,
        text=True,
    )
    if res_bin.returncode != 0:
        raise RuntimeError(f"failed to compile buffer-pool driver:\n{res_bin.stderr}")
    return drv_bin


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Drive shipped Rust BufferPool from genuine TLC -simulate behaviours."
    )
    ap.add_argument(
        "configs",
        nargs="*",
        default=[],
        help=f"MC_* configs to cross-check (default: all 8: {', '.join(ALL_CONFIGS)}).",
    )
    ap.add_argument("--num", type=int, default=20, help="TLC traces per config (default: 20).")
    ap.add_argument("--depth", type=int, default=30, help="Max steps per trace (default: 30).")
    ap.add_argument("--seed", type=int, default=12345, help="Base TLC RNG seed.")
    ap.add_argument("--deps-dir", type=Path, default=None, help="Cached Verus deps directory.")
    args = ap.parse_args()
    selected = args.configs or list(ALL_CONFIGS)
    for cfg in selected:
        if cfg not in CONFIG_META:
            ap.error(f"unknown config {cfg!r}; choose from {', '.join(ALL_CONFIGS)}")

    deps_tuple = shared_hazards.find_compatible_verus_deps(args.deps_dir)

    with tempfile.TemporaryDirectory(prefix="tlc-drive-buffer-pool-") as tmp:
        tmp_path = Path(tmp)
        # Compile the Rust driver in parallel with TLC simulations across all selected configs.
        with concurrent.futures.ThreadPoolExecutor(max_workers=min(9, len(selected) + 1)) as ex:
            compile_fut = ex.submit(compile_driver, deps_tuple, tmp_path)
            sim_futs = {
                cfg: ex.submit(simulate_config, cfg, args.num, args.depth, args.seed + idx)
                for idx, cfg in enumerate(selected)
            }
            drv_bin = compile_fut.result()
            rc = 0
            for cfg in selected:
                traces = sim_futs[cfg].result()
                meta = dict(CONFIG_META[cfg])
                meta["name"] = cfg
                sim_json = tmp_path / f"{cfg}.json"
                sim_json.write_text(json.dumps({"meta": meta, "traces": traces}))
                res = subprocess.run([str(drv_bin), str(sim_json)], capture_output=True, text=True)
                if res.stdout.strip():
                    print(res.stdout.strip())
                if res.returncode != 0:
                    print(f"FAIL  tlc->rust buffer-pool {cfg}:\n{res.stderr}", file=sys.stderr)
                    rc = 1
        return rc


if __name__ == "__main__":
    raise SystemExit(main())
