#!/usr/bin/env python3
"""Bidirectional TLC -> Rust cross-check driver for `buffer-pool` (`KvCore.tla`).

Generates genuine TLC `-simulate` behaviours across all 11 `KvCore.tla` configs
(`MC_Core`, `MC_Copies`, `MC_Handoff`, `MC_Trial`, `MC_Tiers`, `MC_Resize`,
`MC_Loss`, `MC_Cross`, the handover through host memory, `MC_Swap` and
`MC_SwapTake`, and the import between block sizes, `MC_Covers`), compiles a Rust driver directly against the shipped
Verus-verified `core/src/buffer_pool/` (WITHOUT `serde`), feeds every
TLC action step-by-step into `hlse_core::buffer_pool::BufferPool`, and at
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
    tlc_drive.py [CFG ...] [--num N] [--depth D] [--seed S]
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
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
import cargo_driver  # noqa: E402
import tlc_sim  # noqa: E402

# ---------------------------------------------------------------------------
# All 11 `KvCore.tla` configurations and their static layout metadata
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
    "MC_Swap",
    "MC_SwapTake",
    "MC_Covers",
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
    # A lend of each of two epochs' owners swapped out to host memory, transferred to the other
    # epoch's session and imported by the old owner's name; either session may end.
    "MC_Swap": {
        "epochs": ["e1", "e2"],
        "trial": [],
        "groups": [
            {"name": "ga", "epoch": "e1", "memory": "ga", "region": "kv", "parts": ["hp"]},
            {"name": "gb", "epoch": "e2", "memory": "gb", "region": "kv", "parts": ["hp"]},
        ],
        "owners": [
            {"name": "o1", "epoch": "e1"},
            {"name": "o2", "epoch": "e2"},
        ],
        "kv_regions": [
            {"name": "kv", "units": ["u1", "u2"], "chunks": [0, 1], "init": ["u1", "u2"]},
        ],
        "slots": [
            {"name": "sa", "group": "ga", "init": True},
            {"name": "sb", "group": "gb", "init": True},
        ],
        "host_units": ["h1"],
        "host_init": ["h1"],
        "keys": [],
        "positions": ["p1"],
        "readers": {},
    },
    # A lend swapped out to host memory, taken in place or imported by another owner of its
    # session, or borrowed by another host's server; the two groups address one device memory.
    "MC_SwapTake": {
        "epochs": ["e1"],
        "trial": [],
        "groups": [
            {"name": "ga", "epoch": "e1", "memory": "m", "region": "kv", "parts": ["hp"]},
            {"name": "gb", "epoch": "e1", "memory": "m", "region": "kv", "parts": ["hp"]},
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
        "host_units": ["h1"],
        "host_init": ["h1"],
        "keys": ["k1"],
        "positions": ["p1"],
        "readers": {},
    },
    # Two epochs whose KV blocks cover different numbers of request positions: a block of e1
    # covers two, a block of e2 one; an owner of either imports from a lend of the other.
    "MC_Covers": {
        "epochs": ["e1", "e2"],
        "trial": [],
        "groups": [
            {"name": "ga", "epoch": "e1", "memory": "ga", "region": "kv", "parts": ["hp"]},
            {"name": "gb", "epoch": "e2", "memory": "gb", "region": "kv", "parts": ["hp"]},
        ],
        "owners": [
            {"name": "o1", "epoch": "e1"},
            {"name": "o2", "epoch": "e2"},
        ],
        "kv_regions": [
            {
                "name": "kv",
                "units": ["u1", "u2", "u3"],
                "chunks": [0, 1, 2],
                "init": ["u1", "u2", "u3"],
            },
        ],
        "slots": [
            {"name": "sa", "group": "ga", "init": True},
            {"name": "sb", "group": "gb", "init": True},
        ],
        "host_units": [],
        "host_init": [],
        "keys": [],
        "positions": ["p1", "p2"],
        "readers": {},
        "block_positions": {"e1": 2, "e2": 1},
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
SimSwapOut(o)         == ReadyGuard /\ SwapOut(o) /\ UNCHANGED rare
SimTransfer(o, e)     == ReadyGuard /\ Transfer(o, e) /\ UNCHANGED rare
SimImportReturn(o, l) == ReadyGuard /\ ImportReturn(o, l) /\ UNCHANGED rare
SimTransferImport(o, ps, l) == ReadyGuard /\ TransferImport(o, ps, l) /\ UNCHANGED rare
(* Rust `take_lent` takes a private block only once a commit left it with the lent owner (it is *)
(* committed), which the model does not tell apart: the simulation takes shared blocks alone.  *)
SimTake(o, l, ps)     ==
    /\ ReadyGuard
    /\ \A p \in ps : table[l][p].k = "shared"
    /\ Take(o, l, ps) /\ UNCHANGED rare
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
    \* Before `SimGiveBack` and `SimReleaseBorrow`, whose steps an empty import's are: TLC names a
    \* step by the first disjunct that reaches it, and the driver drives the step it names.
    \/ \E o, l \in Owners : SimImportReturn(o, l)
    \/ SimGiveBack
    \/ SimReleaseBorrow
    \/ SimBorrowerGone
    \/ SimRevoked
    \/ SimImportEnd
    \/ \E o \in Owners : SimSwapOut(o)
    \/ \E o \in Owners, e \in Epochs : SimTransfer(o, e)
    \/ \E o, l \in Owners, ps \in SUBSET Positions : SimTransferImport(o, ps, l) \/ SimTake(o, l, ps)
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
# Rust replay driver (`hlse_core::buffer_pool::BufferPool`)
# ---------------------------------------------------------------------------

BUFFER_POOL_DRIVER_RS = (HERE / "driver.rs").read_text()
RESIZE_ORDER_DRIVER_RS = (HERE / "resize_order_driver.rs").read_text()
IMPORT_DEDUP_DRIVER_RS = (HERE / "import_dedup_driver.rs").read_text()

EXTRA_CONFIGS: dict[str, tuple[str, int, int]] = {
    "MC_ResizeOrder": (RESIZE_ORDER_DRIVER_RS, 80, 30),
    "MC_ImportDedup": (IMPORT_DEDUP_DRIVER_RS, 80, 25),
}


def compile_extra_driver(
    driver_rs: str,
    tag: str,
    tmp_path: Path,
) -> Path:
    """Compile a standalone Rust replay driver against shipped `hlse-core` via Cargo."""
    sub = tmp_path / f"extra-{tag}"
    sub.mkdir(parents=True, exist_ok=True)
    bin_name = f"buffer_pool_{tag.lower()}"
    return cargo_driver.build_driver(bin_name, driver_rs, sub, verification=True)


def run_extra_config(
    cfg: str,
    tmp_path: Path,
    seed: int,
) -> int:
    driver_rs, num, depth = EXTRA_CONFIGS[cfg]
    drv_bin = compile_extra_driver(driver_rs, cfg, tmp_path)
    traces = tlc_sim.simulate(HERE.parent, cfg, num=num, depth=depth, seed=seed)
    sim_json = tmp_path / f"{cfg}.json"
    sim_json.write_text(json.dumps({"config": cfg, "traces": traces}))
    res = subprocess.run([str(drv_bin), str(sim_json)], capture_output=True, text=True)
    if res.stdout.strip():
        print(res.stdout.strip())
    if res.returncode != 0:
        print(f"FAIL  tlc->rust buffer-pool {cfg}:\n{res.stderr}", file=sys.stderr)
        return 1
    return 0


def compile_driver(tmp_path: Path) -> Path:
    """Compile `hlse-core` (`verification` feature, no `serde`) + driver binary via Cargo."""
    return cargo_driver.build_driver(
        "driver_buffer_pool", BUFFER_POOL_DRIVER_RS, tmp_path, verification=True
    )


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Drive shipped Rust BufferPool from genuine TLC -simulate behaviours."
    )
    ap.add_argument(
        "configs",
        nargs="*",
        default=[],
        help=f"MC_* configs to cross-check (default: all 11: {', '.join(ALL_CONFIGS)}).",
    )
    ap.add_argument("--num", type=int, default=20, help="TLC traces per config (default: 20).")
    ap.add_argument("--depth", type=int, default=30, help="Max steps per trace (default: 30).")
    ap.add_argument("--seed", type=int, default=12345, help="Base TLC RNG seed.")
    args = ap.parse_args()
    all_valid = list(ALL_CONFIGS) + list(EXTRA_CONFIGS)
    selected = args.configs or all_valid
    for cfg in selected:
        if cfg not in CONFIG_META and cfg not in EXTRA_CONFIGS:
            ap.error(f"unknown config {cfg!r}; choose from {', '.join(all_valid)}")

    kv_selected = [c for c in selected if c in CONFIG_META]
    extra_selected = [c for c in selected if c in EXTRA_CONFIGS]

    with tempfile.TemporaryDirectory(prefix="tlc-drive-buffer-pool-") as tmp:
        tmp_path = Path(tmp)
        rc = 0
        if kv_selected:
            # Compile the Rust driver in parallel with TLC simulations across all selected KvCore configs.
            with concurrent.futures.ThreadPoolExecutor(max_workers=min(9, len(kv_selected) + 1)) as ex:
                compile_fut = ex.submit(compile_driver, tmp_path)
                sim_futs = {
                    cfg: ex.submit(simulate_config, cfg, args.num, args.depth, args.seed + idx)
                    for idx, cfg in enumerate(kv_selected)
                }
                drv_bin = compile_fut.result()
                for cfg in kv_selected:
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
        for idx, cfg in enumerate(extra_selected):
            if run_extra_config(cfg, tmp_path, args.seed + 100 + idx) != 0:
                rc = 1
        return rc


if __name__ == "__main__":
    raise SystemExit(main())
