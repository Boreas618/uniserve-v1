#!/usr/bin/env python3
# ruff: noqa: E501
"""TLC -> Rust replay of `DeviceStorage`: model behaviours driven into the shipped machine.

Generates behaviours of `model/DeviceStorage.tla` with TLC `-simulate` in each of the
nine design configurations (`MC_Tasks`, `MC_Quota`, `MC_Restart`, `MC_Foreign`,
`MC_Claims`, `MC_Moves`, `MC_Merge`, `MC_Sessions`, `MC_Derive`) and replays every step into the
shipped `evoserve_core::device_storage::DeviceStorage`, compiled from
`core/src/device_storage/` without the `verification` feature, so that the replay can
only reach the machine through its public API: each step is the input the step names,
and a step that ends an effect answers it by consuming the effect's output (`Fenced`
and `ShootDone` by `Kill::exited`, `ShootFail` by `Kill::failed`, `Allocated` by
`Allocate::done`, `Relocate` by `Move::done`, `Unallocate` by `Allocate::failed` or
`Move::failed`, `SessionEnd` by `Open::refused` or `Close::closed`, `DeriveEnd` by
`Derive::done` when the derivation's task copied every chunk and was not cancelled, by
`Derive::failed` otherwise).

At every step it asserts:

  1. Output agreement, item for item: the outputs the machine gives are the ones the
     model's step implies (a `Done` of the step's request, a refusal where the model
     has the request wait on a failed fence, the fences it starts, the allocations
     and copies it asks for, the grants, the storages it releases, the sessions it
     opens and closes). A field the model states as a set (released storages,
     granted tensors, victims) is compared as a set without repetition.
  2. State agreement over every field of `DeviceStorage::image()` that the model
     states: heads, deployments (claim, its token, head, epochs, published,
     discarded, named scopes), processes, tensors (with offsets and lengths),
     storages (location, size, deployment, state and holder, origin), limits, lost
     reservations, weights kept alone, Transfer Server reservations, sessions, and
     `DeviceStorage::quota` of every deployment at every location. Storage numbers
     are matched through a bijection the replay builds as storages are created: the
     model reuses a free number, the machine never does.
  3. The machine's invariant: `DeviceStorage::restore(image())`, which checks an
     image against `spec_inv`, accepts the image and restores the same machine.
  4. The safety properties evaluated on the machine's own state: S1 `QuotaBound`,
     S2 `OneWriter`, `Scoped` and `SessionScoped`, S3 `ReservedLive` and
     `HandsOver` (a handover is `TransferServerReset` followed by `image()` and
     `restore()`), S4 `TaskEnd`, S5 `Retired`, S6 `PriorityOrder` and S8 `Layout`.

The Transfer Server's tasks and the restart in place are the server's, not the
machine's: the replay carries them beside the machine as the model states them, and
checks a task's admission against the machine's state.

The simulated specification (`Sim_<config>`) takes `DeviceStorage`'s actions with
the arguments the machine's inputs can state: a retention or a get names keys at a
set of locations; a promotion names keys and promotes every copy the process stands
by for; an offload or a restore moves every storage the machine plans for the epoch
(`OffloadPlan`, `RestorePlan`); a copy ends with the source it began with, which a
history variable `mvsrc` records; only an allocation still being created is freed;
the server forgets every forgettable process at once; a claim by a head that holds
the deployment is a disjunct of its own (`SimClaimHeld`).

A uniform random walk of the model rarely gets past a few steps of a process's life:
the environment's steps that end or undo what a behaviour built are enabled at nearly
every step. Each configuration therefore runs in batches (swarm sampling, `SWARM`):
the first of the whole model, the second without any of the disjuncts `SWARM` names,
every other without each of them with probability one half. Every behaviour of every
batch is one of the model's; the comparisons are the same in each.

A divergence is reported with the first step at which the machine and the model
disagree, and both states and the behaviour that led to it are written to `--out`.

Usage:
    tlc_drive.py [CFG ...] [--num N] [--batches B] [--depth D] [--seed S] [--jobs J]
                 [--deps-dir DIR] [--out DIR]
"""

from __future__ import annotations

import argparse
import concurrent.futures
import importlib.util
import os
import random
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


sys.path.insert(0, str(VERIF_ROOT))
shared_hazards = _load_module(
    "_ds_shared_rust_hazards", VERIF_ROOT / "rust_hazards.py"
)
tlc_sim = _load_module("_ds_shared_tlc_sim", VERIF_ROOT / "tlc_sim.py")
tool_paths = _load_module("_ds_shared_tool_paths", VERIF_ROOT / "tool_paths.py")

ALL_CONFIGS: tuple[str, ...] = (
    "MC_Tasks",
    "MC_Quota",
    "MC_Restart",
    "MC_Foreign",
    "MC_Claims",
    "MC_Moves",
    "MC_Merge",
    "MC_Sessions",
    "MC_Derive",
)

# The modules of `core/src/` the machine needs: the machine and its collections, and
# the content address of a tensor's key with the digest it is built on.
# ---------------------------------------------------------------------------
# The simulated specification: `DeviceStorage`'s actions with the arguments the
# machine's inputs state, each a named operator so that TLC prints it with its
# arguments.
# ---------------------------------------------------------------------------

SIM_MODULE_TEMPLATE = r"""
------------------------------ MODULE {sim_mod} ------------------------------
EXTENDS {cfg}

(* The source each move's target was created for, 0 for none: a history       *)
(* variable. A move's copy ends with the source its output names; the model's *)
(* `Relocate` may name any source. The record is forgotten once its source or *)
(* target is freed, so that a storage number used again is not taken for it.  *)
VARIABLE mvsrc

ASSUME PrintT(<<"META", [deployments |-> Deployments, heads |-> HeadOf, procs |-> ProcOf,
    scopes |-> Scopes, epochs |-> Epochs, claimants |-> Claimants, keys |-> KeyAccess,
    offsets |-> KeyOffset, locs |-> Locs, gpus |-> Gpus, storages |-> Storages, items |-> Items,
    tasks |-> Tasks, chunks |-> Chunks, gens |-> Gens, env |-> Env]>>)

Track(T) ==
    mvsrc' = [t \in Storages |->
                IF \E z \in T : z[1] = t THEN (CHOOSE z \in T : z[1] = t)[2]
                ELSE IF mvsrc[t] # 0 /\ sto'[t].on /\ sto'[mvsrc[t]].on THEN mvsrc[t] ELSE 0]
Same == Track({{}})

(* The tensors that lie in storage s.                                         *)
Members(s) == {{id \in Ids : Exists(id) /\ ten[id].sto = s}}
(* Storage s holds a read-only tensor a scope of d's epoch e retains.          *)
Planned(d, e, s) ==
    \E id \in Members(s) : ten[id].acc = "ro" /\ \E r \in ten[id].ret : r[1] = d /\ r[3] = e
(* What an offload of d's epoch e to host storage l moves: each storage on a   *)
(* GPU of read-only tensors that epoch alone retains.                          *)
OffloadPlan(d, e, l) ==
    {{s \in Storages :
        /\ Movable(d, s) /\ Planned(d, e, s)
        /\ sto[s].loc \in Gpus /\ sto[s].loc # l
        /\ \A id \in Members(s) : \A r \in ten[id].ret : r[1] = d /\ r[3] = e}}
(* What a restore of d's epoch e moves: each host copy an offload made.        *)
RestorePlan(d, e) ==
    {{s \in Storages : Movable(d, s) /\ Planned(d, e, s) /\ sto[s].origin \notin {{None, sto[s].loc}}}}
Free == {{s \in Storages : ~sto[s].on}}
(* The processes the server forgets at once.                                  *)
Forgettable == {{q \in Procs : ForgettableProc(q)}}

SimHeadConnect(h) == TRUE /\ HeadConnect(h) /\ Same
SimHeadDisconnect(h) == TRUE /\ HeadDisconnect(h) /\ Same
SimClaimWait(h) == TRUE /\ ClaimWait(h) /\ Same
(* A claim by a head that does not hold the deployment, and one by its head.  *)
SimClaim(h, cl, S, e, R) == dep[HeadOf[h]].head # h /\ e \notin R /\ Claim(h, cl, S, e, R) /\ Same
SimClaimHeld(h, cl, S, e, R) == dep[HeadOf[h]].head = h /\ e \notin R /\ Claim(h, cl, S, e, R) /\ Same
SimUnclaim(h, e, S) == S # {{}} /\ Unclaim(h, e, S) /\ Same
SimPublish(h, E) == E # {{}} /\ Publish(h, E) /\ Same
SimKeepWeights(h, E) == E # {{}} /\ KeepWeights(h, E, {{}}) /\ Same
(* The pairs T of a free target and a source, one for each storage of `plan`. *)
Targets(T, plan) ==
    /\ {{z[2] : z \in T}} = plan
    /\ \A z \in T : ~sto[z[1]].on
    /\ \A z, zz \in T : z[1] = zz[1] <=> z[2] = zz[2]
(* An offload or a restore of every storage its plan names, each to the free *)
(* storage T pairs it with.                                                   *)
SimOffload(h, e, l, T) ==
    /\ Targets(T, OffloadPlan(HeadOf[h], e, l))
    /\ MoveBegin(h, {{<<z[1], z[2], l, sto[z[2]].loc>> : z \in T}})
    /\ Track(T)
SimRestore(h, e, T) ==
    /\ Targets(T, RestorePlan(HeadOf[h], e))
    /\ MoveBegin(h, {{<<z[1], z[2], sto[z[2]].origin, None>> : z \in T}})
    /\ Track(T)
SimRelocate(src, tgt, b) == src # 0 /\ mvsrc[tgt] = src /\ Relocate(src, tgt, b) /\ Same
(* A head states its claim's token or none it was given.                      *)
SimOpenSession(h, e, g, c) == c \in {{0, dep[HeadOf[h]].claim}} /\ OpenSession(h, e, g, c) /\ Same
SimCloseSession(h, k) == TRUE /\ CloseSession(h, k) /\ Same
SimSessionEnd(k) == TRUE /\ SessionEnd(k) /\ Same

SimLaunch(p, e, c) == c \in {{0, dep[Dep(p)].claim}} /\ Launch(p, e, c) /\ Same
SimConnect(p) == TRUE /\ Connect(p) /\ Same
SimDie(p) == TRUE /\ Die(p) /\ Same
SimKill(p) == TRUE /\ Kill(p) /\ Same
SimDisconnect(p) == TRUE /\ Disconnect(p) /\ Same
SimShootDone(p) == TRUE /\ ShootDone(p) /\ Same
SimFenced(p) == TRUE /\ Fenced(p) /\ Same
SimShootFail(p) == "fail" \in Env /\ ShootFail(p) /\ Same
SimPrune(P) == "prune" \in Env /\ P # {{}} /\ Prune(P, {{}}) /\ Same
SimAllocate(p, s, l, b) == Free # {{}} /\ s = FreeStorage /\ Allocate(p, s, l, b) /\ Same
SimAllocated(s, b) == b >= sto[s].size /\ Allocated(s, b) /\ Same
SimUnallocate(s) == "unallocate" \in Env /\ sto[s].st = "allocating" /\ Unallocate(s) /\ Same
SimRetain(p, Ks, Ls) == TRUE /\ Retain(p, Ks \X Ls) /\ Same
SimGetWait(p, Ks, Ls) == TRUE /\ GetWait(p, Ks \X Ls) /\ Same
SimGet(p, Ks, Ls, mode) == Ks # {{}} /\ Get(p, Ks \X Ls, mode) /\ Same
(* The copies of the keys Ks that p sees and stands by for: what a promotion *)
(* of Ks takes, each key with one at least.                                 *)
StandbyCopies(p, Ks) ==
    {{id \in Ids : id[1] \in Ks /\ Exists(id) /\ Sees(p, ten[id]) /\ p \in ten[id].standby}}
Covers(p, Ks) == \A k \in Ks : \E id \in StandbyCopies(p, Ks) : id[1] = k
SimPromoteWait(p, Ks) == Covers(p, Ks) /\ PromoteWait(p, StandbyCopies(p, Ks)) /\ Same
SimPromote(p, Ks) == Covers(p, Ks) /\ Promote(p, StandbyCopies(p, Ks)) /\ Same
SimPut(p, s, C) == sto[s].on /\ Put(p, {{<<k, sto[s].loc, s, KeyOffset[k], 1>> : k \in C}}) /\ Same
SimReleaseWrite(p, k) == (\E id \in Ids : id[1] = k /\ Exists(id) /\ ten[id].writer = p) /\ ReleaseWrite(p, {{k}}) /\ Same
SimReserve(p, g, lim, i, b) == TRUE /\ Reserve(p, g, lim, {{<<i, b>>}}) /\ Same
SimCancel(p, t) == TRUE /\ Cancel(p, t) /\ Same
SimSubmit(p, t, src, dst, prio, dl) == TRUE /\ Submit(p, t, {{src}}, {{dst}}, prio, dl) /\ Same
SimDerive(p, t, k, l, b, src, prio) ==
    "derive" \in Env /\ Free # {{}} /\ Derive(p, t, k, l, FreeStorage, b, {{src}}, prio) /\ Same
SimDeriveRemote(p, t, k, l, b, prio) ==
    "derive" \in Env /\ Free # {{}} /\ Derive(p, t, k, l, FreeStorage, b, {{}}, prio) /\ Same
(* A derivation's end that publishes its key, and one that frees its storage. *)
SimDerivePublish(t, b) == DeriveEnd(t, b) /\ task'[t].dst = "published" /\ Same
SimDeriveFail(t, b) == DeriveEnd(t, b) /\ task'[t].dst = "failed" /\ Same

SimTsStart == TRUE /\ TsStart /\ Same
SimTsDie == TRUE /\ TsDie /\ Same
SimTsClose == TRUE /\ TsClose /\ Same
SimTsReap == TRUE /\ TsReap /\ Same
SimTsSettle == TRUE /\ TsSettle /\ Same
SimTsReserve(g, i, b) == TRUE /\ TsReserve(g, {{<<i, b>>}}) /\ Same
SimStartChunk(t) == TRUE /\ StartChunk(t) /\ Same
SimEndChunk(t) == TRUE /\ EndChunk(t) /\ Same
SimTsReport(t) == TRUE /\ TsReport(t) /\ Same
SimExpire(t) == TRUE /\ Expire(t) /\ Same
SimBeginRestart == TRUE /\ BeginRestart /\ Same
SimAgree == TRUE /\ Agree /\ Same
SimGiveUp == TRUE /\ GiveUp /\ Same
SimHandover == TRUE /\ Handover /\ Same

(* The disjuncts the replay takes this run (`SIM_NEXT`), each one operator  *)
(* application, which TLC prints with its arguments as the step's action.   *)
SimNext ==
{next}

(* TLC `-simulate` does not fingerprint states, so lazily evaluated function *)
(* values (`Drop`, `Settle`, `Out`) nest across steps unless each state is    *)
(* evaluated once: this invariant, listed first, evaluates it.               *)
SimForceEval == TLCEval(vars) = vars

SimSpec == Init /\ mvsrc = [t \in Storages |-> 0] /\ [][SimNext]_<<vars, mvsrc>>
=============================================================================
"""


# The disjuncts of `SimNext`, by name: every action of `DeviceStorage`'s `Next`, the
# launch and the session's opening split by whether the process or head states its
# claim's token.
SIM_NEXT: tuple[tuple[str, str], ...] = (
    ("HeadConnect", r"\E h \in Heads : SimHeadConnect(h)"),
    ("HeadDisconnect", r"\E h \in Heads : SimHeadDisconnect(h)"),
    ("ClaimWait", r"\E h \in Heads : SimClaimWait(h)"),
    (
        "Claim",
        r"\E h \in Heads, cl \in Claimants, S \in SUBSET Scopes, e \in Epochs, R \in SUBSET Epochs : SimClaim(h, cl, S, e, R)",
    ),
    (
        "ClaimHeld",
        r"\E h \in Heads, cl \in Claimants, S \in SUBSET Scopes, e \in Epochs, R \in SUBSET Epochs : SimClaimHeld(h, cl, S, e, R)",
    ),
    (
        "Unclaim",
        r"\E h \in Heads, e \in Epochs, S \in SUBSET Scopes : SimUnclaim(h, e, S)",
    ),
    ("Publish", r"\E h \in Heads, E \in SUBSET Epochs : SimPublish(h, E)"),
    (
        "KeepWeights",
        r"\E h \in Heads, E \in SUBSET Epochs : SimKeepWeights(h, E)",
    ),
    (
        "Offload",
        r"\E h \in Heads, e \in Epochs, l \in Locs \ Gpus, T \in SUBSET (Storages \X Storages) : SimOffload(h, e, l, T)",
    ),
    (
        "Restore",
        r"\E h \in Heads, e \in Epochs, T \in SUBSET (Storages \X Storages) : SimRestore(h, e, T)",
    ),
    (
        "OpenSession",
        r"\E h \in Heads, e \in Epochs, g \in Gens, c \in 1..MaxClaims : SimOpenSession(h, e, g, c)",
    ),
    (
        "OpenUnclaimed",
        r"\E h \in Heads, e \in Epochs, g \in Gens : SimOpenSession(h, e, g, 0)",
    ),
    ("CloseSession", r"\E h \in Heads, k \in Sessions : SimCloseSession(h, k)"),
    (
        "Launch",
        r"\E p \in Procs, e \in Epochs, c \in 1..MaxClaims : SimLaunch(p, e, c)",
    ),
    ("LaunchUnclaimed", r"\E p \in Procs, e \in Epochs : SimLaunch(p, e, 0)"),
    ("Connect", r"\E p \in Procs : SimConnect(p)"),
    ("Die", r"\E p \in Procs : SimDie(p)"),
    ("Disconnect", r"\E p \in Procs : SimDisconnect(p)"),
    ("ShootDone", r"\E p \in Procs : SimShootDone(p)"),
    ("Kill", r"\E p \in Procs : SimKill(p)"),
    ("Fenced", r"\E p \in Procs : SimFenced(p)"),
    ("ShootFail", r"\E p \in Procs : SimShootFail(p)"),
    (
        "Allocate",
        r"\E p \in Procs, s \in Storages, l \in Locs, b \in Sizes : SimAllocate(p, s, l, b)",
    ),
    (
        "Retain",
        r"\E p \in Procs, Ks \in SUBSET Keys, Ls \in (SUBSET Locs) \ {{}} : SimRetain(p, Ks, Ls)",
    ),
    (
        "GetWait",
        r"\E p \in Procs, Ks \in SUBSET Keys, Ls \in (SUBSET Locs) \ {{}} : SimGetWait(p, Ks, Ls)",
    ),
    (
        "Get",
        r'\E p \in Procs, Ks \in SUBSET Keys, Ls \in (SUBSET Locs) \ {{}}, mode \in {"read", "write", "standby"} : SimGet(p, Ks, Ls, mode)',
    ),
    (
        "PromoteWait",
        r"\E p \in Procs, Ks \in (SUBSET Keys) \ {{}} : SimPromoteWait(p, Ks)",
    ),
    (
        "Promote",
        r"\E p \in Procs, Ks \in (SUBSET Keys) \ {{}} : SimPromote(p, Ks)",
    ),
    (
        "Put",
        r"\E p \in Procs, s \in Storages, C \in (SUBSET Keys) \ {{}} : SimPut(p, s, C)",
    ),
    ("ReleaseWrite", r"\E p \in Procs, k \in Keys : SimReleaseWrite(p, k)"),
    (
        "Reserve",
        r"\E p \in Procs, g \in Gpus, lim \in Limits \cup {0}, i \in Items, b \in Bytes \cup {0} : SimReserve(p, g, lim, i, b)",
    ),
    ("Cancel", r"\E p \in Procs, t \in Tasks : SimCancel(p, t)"),
    (
        "Submit",
        r"\E p \in Procs, t \in Tasks, src, dst \in Ids, prio \in Priorities, dl \in BOOLEAN : SimSubmit(p, t, src, dst, prio, dl)",
    ),
    (
        "Derive",
        r"\E p \in Procs, t \in Tasks, k \in Keys, l \in Locs, b \in Sizes, src \in Ids, prio \in Priorities : SimDerive(p, t, k, l, b, src, prio)",
    ),
    (
        "DeriveRemote",
        r"\E p \in Procs, t \in Tasks, k \in Keys, l \in Locs, b \in Sizes, prio \in Priorities : SimDeriveRemote(p, t, k, l, b, prio)",
    ),
    ("DerivePublish", r"\E t \in Tasks, b \in Sizes : SimDerivePublish(t, b)"),
    ("DeriveFail", r"\E t \in Tasks, b \in Sizes : SimDeriveFail(t, b)"),
    ("Prune", r"SimPrune(Forgettable)"),
    ("Unallocate", r"\E s \in Storages : SimUnallocate(s)"),
    ("Allocated", r"\E s \in Storages, b \in Sizes : SimAllocated(s, b)"),
    (
        "Relocate",
        r"\E src, tgt \in Storages, b \in Sizes : SimRelocate(src, tgt, b)",
    ),
    ("SessionEnd", r"\E k \in Sessions : SimSessionEnd(k)"),
    ("TsStart", r"SimTsStart"),
    ("TsDie", r"SimTsDie"),
    ("TsClose", r"SimTsClose"),
    ("TsReap", r"SimTsReap"),
    ("TsSettle", r"SimTsSettle"),
    (
        "TsReserve",
        r"\E g \in Gpus, i \in Items, b \in Bytes \cup {0} : SimTsReserve(g, i, b)",
    ),
    ("StartChunk", r"\E t \in Tasks : SimStartChunk(t)"),
    ("EndChunk", r"\E t \in Tasks : SimEndChunk(t)"),
    ("TsReport", r"\E t \in Tasks : SimTsReport(t)"),
    ("Expire", r"\E t \in Tasks : SimExpire(t)"),
    ("BeginRestart", r"SimBeginRestart"),
    ("Agree", r"SimAgree"),
    ("GiveUp", r"SimGiveUp"),
    ("Handover", r"SimHandover"),
)

# Swarm sampling (Groce, Zhang, Eide, Chen, Regehr, "Swarm Testing", ISSTA 2012): a
# uniform random walk of the model rarely gets past a few steps of a process's life,
# because the environment's steps that end or undo what a behaviour built are enabled at
# nearly every step. Each batch after the first leaves out each of these disjuncts with
# probability one half; every behaviour of a batch is still one of the model's.
SWARM: frozenset[str] = frozenset(
    {
        "HeadDisconnect",
        "ClaimHeld",
        "Unclaim",
        "KeepWeights",
        "OpenUnclaimed",
        "CloseSession",
        "LaunchUnclaimed",
        "Die",
        "Disconnect",
        "ShootFail",
        "Retain",
        "Cancel",
        "Prune",
        "Unallocate",
        "TsDie",
        "TsClose",
        "Expire",
        "GiveUp",
        # Requests that change nothing a derivation's end reads: left out, a behaviour reaches
        # the end of a derivation's copies more often.
        "Get",
        "Reserve",
        "Submit",
        "Publish",
    }
)


def simulate_config(
    cfg: str,
    num: int,
    depth: int,
    seed: int,
    omit: frozenset[str] = frozenset(),
) -> tuple[dict[str, Any], list[list[dict[str, Any]]]]:
    """Run TLC `-simulate` on `Sim_<cfg>` in a temporary directory.

    The disjuncts `omit` names are left out of `SimNext`.
    Returns the configuration's constants (printed by the module's `ASSUME`) and the
    behaviours, each a list of steps with the action, its arguments and the state after.
    """
    tla2tools = tlc_sim.TLA_TOOLS / "tla2tools.jar"
    if not tla2tools.is_file():
        raise FileNotFoundError(f"missing tla2tools.jar at {tla2tools}")
    java = tlc_sim.find_java()
    sim_mod = f"Sim_{cfg}"
    next_text = "\n".join(
        f"    \\/ {text}" for name, text in SIM_NEXT if name not in omit
    )

    with tempfile.TemporaryDirectory(prefix=f"tlc-ds-{cfg}-") as tmp:
        tmp_path = Path(tmp)
        (tmp_path / f"{sim_mod}.tla").write_text(
            SIM_MODULE_TEMPLATE.format(sim_mod=sim_mod, cfg=cfg, next=next_text)
        )

        # `Sim_<cfg>.cfg` is `configs/<cfg>.cfg` with `SimSpec` for `Spec`, the state
        # invariants kept behind `SimForceEval`, and the properties of steps left out:
        # `-simulate` does not check them, the replay checks them on the machine.
        out_lines: list[str] = []
        skip_props = False
        for line in (CONFIGS_DIR / f"{cfg}.cfg").read_text().splitlines():
            stripped = line.strip()
            if stripped.startswith("SPECIFICATION"):
                out_lines.append("SPECIFICATION SimSpec")
                skip_props = False
            elif stripped.startswith("PROPERTIES"):
                skip_props = True
            elif stripped.startswith("INVARIANTS"):
                skip_props = False
                out_lines.append(line)
                out_lines.append("    SimForceEval")
            elif skip_props and stripped and not line[0].isspace():
                skip_props = False
                out_lines.append(line)
            elif not skip_props:
                out_lines.append(line)
        (tmp_path / f"{sim_mod}.cfg").write_text("\n".join(out_lines) + "\n")

        trace_prefix = tmp_path / "trace"
        tla_lib = (
            f"{MODEL_DIR}:{PROPERTIES_DIR}:{PROOF_DIR}:{CONFIGS_DIR}:{tmp_path}"
        )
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
            str(tmp_path / "meta"),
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
        res = subprocess.run(cmd, cwd=tmp_path, capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError(
                f"TLC simulate failed for {cfg} (rc={res.returncode}):\n{res.stdout[-3000:]}\n{res.stderr[-2000:]}"
            )
        # The constants, as `PrintT` printed them over one line or several.
        at = res.stdout.find('"META"')
        if at < 0:
            raise RuntimeError(
                f"TLC printed no constants for {cfg}:\n{res.stdout[-2000:]}"
            )
        start = res.stdout.rfind("<<", 0, at)
        meta_lines = []
        for ln in res.stdout[start:].splitlines():
            meta_lines.append(ln)
            if ln.rstrip().endswith(">>"):
                break
        meta = conv(tlc_sim.parse_tla_value("\n".join(meta_lines)))[1]
        trace_files = sorted(tmp_path.glob("trace_*"))
        if not trace_files:
            raise RuntimeError(
                f"TLC produced no behaviours for {cfg}:\n{res.stdout[-2000:]}"
            )
        return meta, [tlc_sim.parse_trace_file(p) for p in trace_files]


# ---------------------------------------------------------------------------
# The executor: a thin process around the shipped machine. It reads one command per
# line, takes the input it names (or answers an output it holds by consuming it),
# and prints the outputs, the image, the quotas and whether `restore` accepts the
# image. It holds every output that awaits an answer; a command answers only one it
# holds.
# ---------------------------------------------------------------------------

EXECUTOR_RS = r"""
use std::collections::BTreeMap;
use std::io::{self, BufRead, Write};
use std::str::FromStr;

use evoserve_core::device_storage::{
    Allocate, Close, DeploymentId, Derive, DeviceStorage, GetMode, Input, Kill, LocationId, Move, Open,
    Output, ProcId, ProcIdentity, Put, SessionId, StorageId, TensorAccess,
};
use evoserve_core::key::Key;
use evoserve_core::machine::{Machine, drain};

/// The outputs that await an answer, by what they name.
#[derive(Default)]
struct Held {
    kill: BTreeMap<ProcId, Kill>,
    allocate: BTreeMap<StorageId, Allocate>,
    moves: BTreeMap<StorageId, Move>,
    derives: BTreeMap<StorageId, Derive>,
    open: BTreeMap<SessionId, Open>,
    close: BTreeMap<SessionId, Close>,
}

fn num<T: FromStr>(s: &str) -> T
where
    T::Err: std::fmt::Debug,
{
    s.parse().unwrap_or_else(|e| panic!("bad number {s:?}: {e:?}"))
}

/// A comma-separated list, `-` for an empty one.
fn list<T: FromStr>(s: &str) -> Vec<T>
where
    T::Err: std::fmt::Debug,
{
    if s == "-" { Vec::new() } else { s.split(',').map(num).collect() }
}

/// Key number `i` is the content address of 32 bytes `i`.
fn keys(s: &str) -> Vec<Key> {
    list::<u8>(s).into_iter().map(|i| Key([i; 32])).collect()
}

fn token(s: &str) -> Option<u128> {
    if s == "-" { None } else { Some(num(s)) }
}

fn session(s: &str) -> SessionId {
    let v: Vec<u64> = list(s);
    (v[0] as DeploymentId, v[1], v[2])
}

fn input(w: &[&str]) -> Input {
    match w[0] {
        "head_connect" => Input::HeadConnect { head: num(w[1]), deployment: num(w[2]) },
        "head_disconnect" => Input::HeadDisconnect { head: num(w[1]) },
        "claim" => Input::Claim {
            head: num(w[1]),
            claimant: num(w[2]),
            epoch: num(w[3]),
            secret: num(w[4]),
            scopes: list(w[5]),
            retire: list(w[6]),
        },
        "unclaim" => Input::Unclaim { head: num(w[1]), epoch: num(w[2]), scopes: list(w[3]) },
        "publish" => Input::Publish { head: num(w[1]), epochs: list(w[2]) },
        "keep" => Input::KeepWeights { head: num(w[1]), epochs: list(w[2]), keep_exclusive: keys(w[3]) },
        "launch" => Input::LaunchProc {
            proc_id: num(w[1]),
            identity: ProcIdentity { deployment: num(w[2]), scope: num(w[3]), generation: num(w[4]) },
            epoch: num(w[5]),
            token: token(w[6]),
        },
        "connect" => Input::ConnectProc { proc_id: num(w[1]) },
        "disconnect" => Input::DisconnectProc { proc_id: num(w[1]) },
        "died" => Input::ProcDied { proc_id: num(w[1]) },
        "allocate" => Input::Allocate { proc_id: num(w[1]), location: num(w[2]), bytes: num(w[3]), tag: num(w[4]) },
        "put" => Input::Put {
            proc_id: num(w[1]),
            tensors: w[2]
                .split(',')
                .map(|t| {
                    let f: Vec<&str> = t.split(':').collect();
                    Put {
                        key: Key([num(f[0]); 32]),
                        access: if f[1] == "x" { TensorAccess::Private } else { TensorAccess::Shared },
                        storage: num(f[2]),
                        offset: num(f[3]),
                        len: num(f[4]),
                        meta: Vec::new(),
                    }
                })
                .collect(),
        },
        "get" => Input::Get {
            proc_id: num(w[1]),
            keys: keys(w[2]),
            at: list(w[3]),
            mode: match w[4] {
                "read" => GetMode::Read,
                "write" => GetMode::Write,
                _ => GetMode::Standby,
            },
        },
        "retain" => Input::Retain { proc_id: num(w[1]), keys: keys(w[2]), at: list(w[3]) },
        "promote" => Input::Promote { proc_id: num(w[1]), keys: keys(w[2]) },
        "release" => Input::ReleaseWrite { proc_id: num(w[1]), keys: keys(w[2]) },
        "reserve" => Input::Reserve {
            proc_id: num(w[1]),
            gpu: num(w[2]),
            limit: if w[3] == "-" { None } else { Some(num(w[3])) },
            items: w[4].split(',').map(|x| {
                let f: Vec<&str> = x.split(':').collect();
                (num(f[0]), num(f[1]))
            }).collect(),
        },
        "ts_reserve" => Input::TransferServerReserve {
            gpu: num(w[1]),
            items: w[2].split(',').map(|x| {
                let f: Vec<&str> = x.split(':').collect();
                (num(f[0]), num(f[1]))
            }).collect(),
        },
        "ts_reset" => Input::TransferServerReset,
        "offload" => Input::Offload { head: num(w[1]), epoch: num(w[2]), host: num(w[3]), tag: num(w[4]) },
        "restore" => Input::Restore { head: num(w[1]), epoch: num(w[2]), tag: num(w[3]) },
        "derive" => Input::Derive {
            proc_id: num(w[1]),
            key: Key([num(w[2]); 32]),
            location: num(w[3]),
            bytes: num(w[4]),
            sources: if w[5] == "-" {
                Vec::new()
            } else {
                w[5]
                    .split(',')
                    .map(|x| {
                        let f: Vec<&str> = x.split(':').collect();
                        (Key([num(f[0]); 32]), num(f[1]))
                    })
                    .collect()
            },
            meta: Vec::new(),
            tag: num(w[6]),
        },
        "open" => Input::OpenSession { head: num(w[1]), epoch: num(w[2]), generation: num(w[3]), token: token(w[4]) },
        "close" => Input::CloseSession { head: num(w[1]), epoch: num(w[2]), generation: num(w[3]) },
        "prune" => Input::Prune,
        other => panic!("unknown input {other:?}"),
    }
}

/// The input that answers a held output, consuming it; `None` when none is held.
fn answer(held: &mut Held, w: &[&str]) -> Option<Input> {
    match w[0] {
        "kill" => held.kill.remove(&num(w[1])).map(|k| if w[2] == "exited" { k.exited() } else { k.failed() }),
        "allocate" => held.allocate.remove(&num(w[1])).map(|a| if w[2] == "done" { a.done(num(w[3])) } else { a.failed() }),
        "move" => held.moves.remove(&num(w[1])).map(|m| if w[2] == "done" { m.done(num(w[3])) } else { m.failed() }),
        "derive" => held.derives.remove(&num(w[1])).map(|d| if w[2] == "done" { d.done(num(w[3])) } else { d.failed() }),
        "open" => held.open.remove(&session(w[1])).map(|o| o.refused()),
        "close" => {
            // A session that closes was not refused: its opening needs no answer any more.
            let s = session(w[1]);
            held.open.remove(&s);
            held.close.remove(&s).map(|c| c.closed())
        }
        other => panic!("unknown answer {other:?}"),
    }
}

/// Prints the outputs the machine gave and holds the ones that await an answer.
fn hold(held: &mut Held, outputs: Vec<Output>) {
    for out in outputs {
        println!("OUT {out:?}");
        let fresh = match out {
            Output::Kill(k) => held.kill.insert(k.proc_id(), k).is_none(),
            Output::Allocate(a) => held.allocate.insert(a.storage(), a).is_none(),
            Output::Move(m) => held.moves.insert(m.target(), m).is_none(),
            Output::Derive(d) => held.derives.insert(d.storage(), d).is_none(),
            Output::Open(o) => held.open.insert(o.session(), o).is_none(),
            Output::Close(c) => held.close.insert(c.session(), c).is_none(),
            _ => true,
        };
        if !fresh {
            println!("ERR an output awaiting an answer was given again");
        }
    }
}

fn report(m: &DeviceStorage, pairs: &[(DeploymentId, LocationId)]) {
    let image = m.image();
    println!("IMG {image:?}");
    for &(d, g) in pairs {
        println!("QUOTA {d} {g} {:?}", m.quota(d, g));
    }
    let restored = DeviceStorage::restore(m.image()).map(|r| r.image() == image);
    println!("INV {}", if restored == Some(true) { "ok" } else { "fail" });
}

fn main() {
    let stdin = io::stdin();
    let mut m = DeviceStorage::new(Vec::new());
    let mut held = Held::default();
    let mut pairs: Vec<(DeploymentId, LocationId)> = Vec::new();
    for line in stdin.lock().lines() {
        let line = line.expect("read command");
        let w: Vec<&str> = line.split_whitespace().collect();
        match w[0] {
            "new" => {
                m = DeviceStorage::new(list(w[1]));
                held = Held::default();
                pairs = w[2]
                    .split(',')
                    .map(|p| {
                        let f: Vec<&str> = p.split(':').collect();
                        (num(f[0]), num(f[1]))
                    })
                    .collect();
            }
            "take" => {
                m.take(input(&w[1..]));
                hold(&mut held, drain(&mut m));
            }
            "answer" => match answer(&mut held, &w[1..]) {
                Some(inp) => {
                    m.take(inp);
                    hold(&mut held, drain(&mut m));
                }
                None => println!("ERR no output awaits the answer {:?}", &w[1..]),
            },
            "handover" => {
                // The handover stops the Transfer Server and passes the machine on as its
                // image, which the successor restores.
                m.take(Input::TransferServerReset);
                hold(&mut held, drain(&mut m));
                match DeviceStorage::restore(m.image()) {
                    Some(next) => m = next,
                    None => println!("ERR the image of the machine was not restored"),
                }
            }
            other => panic!("unknown command {other:?}"),
        }
        report(&m, &pairs);
        println!("END");
        io::stdout().flush().expect("flush");
    }
}
"""


def compile_executor(
    deps_tuple: tuple[Path, Path, Path, Path], tmp_path: Path
) -> Path:
    """Compile `core/src/device_storage/` and the executor.

    Without the `verification` feature: the inputs that report an effect can then only
    come from its output.
    """
    deps, vstd_rlib, builtin_rlib, macros_so = deps_tuple
    rustc = tool_paths.find_rustc()
    src_dir = tmp_path / "src"
    shared_hazards.copy_core_subset(("device_storage",), src_dir, EXECUTOR_RS)
    externs = [
        "-L",
        f"dependency={deps}",
        "--extern",
        f"vstd={vstd_rlib}",
        "--extern",
        f"verus_builtin={builtin_rlib}",
        "--extern",
        f"verus_builtin_macros={macros_so}",
    ]
    core_rlib = tmp_path / "libevoserve_core.rlib"
    common = [
        rustc,
        "--edition=2024",
        "-C",
        "panic=abort",
        "-C",
        "opt-level=1",
        "-Awarnings",
    ]
    res = subprocess.run(
        [
            *common,
            "--crate-type=rlib",
            "--crate-name=evoserve_core",
            *externs,
            str(src_dir / "lib.rs"),
            "-o",
            str(core_rlib),
        ],
        capture_output=True,
        text=True,
    )
    if res.returncode != 0:
        raise RuntimeError(
            f"failed to compile core/src/device_storage:\n{res.stderr[-4000:]}"
        )
    exe_rs = tmp_path / "executor.rs"
    exe_rs.write_text(EXECUTOR_RS)
    exe = tmp_path / "executor"
    res = subprocess.run(
        [
            *common,
            "--crate-type=bin",
            "-L",
            f"dependency={deps}",
            "-L",
            f"dependency={tmp_path}",
            "--extern",
            f"evoserve_core={core_rlib}",
            str(exe_rs),
            "-o",
            str(exe),
        ],
        capture_output=True,
        text=True,
    )
    if res.returncode != 0:
        raise RuntimeError(
            f"failed to compile the executor:\n{res.stderr[-4000:]}"
        )
    return exe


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


class Symbols:
    """The constants of a configuration, numbered for the machine.

    As `Sim_<cfg>` printed them: deployments, heads, processes, scopes, keys, locations
    (GPUs first) and items from 1, claimants from 0; epochs and generations are numbers
    already.
    """

    def __init__(self, meta: dict[str, Any]) -> None:
        self.dep = numbered(meta["deployments"])
        head_of = fn(meta["heads"])
        self.head = numbered(head_of)
        self.head_of = head_of
        self.head_dep = {h: self.dep[d] for h, d in head_of.items()}
        self.head_dep_by_id = {
            self.head[h]: d for h, d in self.head_dep.items()
        }
        self.epochs = sorted(meta["epochs"])
        proc_of = fn(meta["procs"])
        self.proc = numbered(proc_of)
        self.scope = numbered(meta["scopes"])
        self.proc_of = proc_of
        self.claimant = numbered(meta["claimants"], first=0)
        key_access = fn(meta["keys"])
        self.key = numbered(key_access)
        self.key_access = key_access
        self.offset = fn(meta["offsets"])
        gpus = sorted(meta["gpus"])
        self.loc = {
            g: i
            for i, g in enumerate(
                gpus + sorted(set(meta["locs"]) - set(gpus)), start=1
            )
        }
        self.gpus = frozenset(meta["gpus"])
        self.item = numbered(meta["items"])
        self.tasks = sorted(meta["tasks"])
        self.chunks = meta["chunks"]
        self.env = meta["env"]
        self.identity = {
            p: (self.dep[r["d"]], self.scope[r["s"]], r["gen"])
            for p, r in proc_of.items()
        }

    @staticmethod
    def secret(d: int, claim: int) -> int:
        """The token the replay draws for claim `claim` of deployment `d`."""
        return d * 1_000_000 + claim if claim > 0 else 0

    def retainer(self, r: tuple[Any, Any, int]) -> tuple[int, int, int]:
        return (self.dep[r[0]], self.scope[r[1]], r[2])


def ids(xs: Any) -> str:
    """A list for the executor: comma-separated, `-` when empty."""
    xs = list(xs)
    return ",".join(str(x) for x in xs) if xs else "-"


# ---------------------------------------------------------------------------
# The executor process.
# ---------------------------------------------------------------------------


class Response:
    def __init__(self, lines: list[str]) -> None:
        self.raw_outs = [ln[4:] for ln in lines if ln.startswith("OUT ")]
        self.outs = [parse_debug(o) for o in self.raw_outs]
        self.errors = [ln[4:] for ln in lines if ln.startswith("ERR ")]
        img = next(ln for ln in lines if ln.startswith("IMG "))
        self.raw_image = img[4:]
        self.image = parse_debug(self.raw_image)
        self.quotas: dict[tuple[int, int], Any] = {}
        for ln in lines:
            if ln.startswith("QUOTA "):
                _, d, g, rest = ln.split(" ", 3)
                self.quotas[(int(d), int(g))] = parse_debug(rest)
        self.inv = "INV ok" in lines


class Executor:
    def __init__(self, exe: Path) -> None:
        self.proc = subprocess.Popen(
            [str(exe)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )

    def send(self, line: str) -> Response:
        assert self.proc.stdin is not None and self.proc.stdout is not None
        self.proc.stdin.write(line + "\n")
        self.proc.stdin.flush()
        lines: list[str] = []
        while True:
            ln = self.proc.stdout.readline()
            if not ln:
                err = self.proc.stderr.read() if self.proc.stderr else ""
                raise DivergenceError(
                    f"the executor ended on {line!r}: {err[-2000:]}"
                )
            ln = ln.rstrip("\n")
            if ln == "END":
                return Response(lines)
            lines.append(ln)

    def close(self) -> None:
        if self.proc.stdin:
            self.proc.stdin.close()
        self.proc.wait(timeout=30)


# ---------------------------------------------------------------------------
# The model's state, in the machine's terms.
# ---------------------------------------------------------------------------


class Tla:
    """One state of the model.

    With the operators of `DeviceStorage.tla` the replay evaluates on it.
    """

    def __init__(self, sym: Symbols, st: dict[str, Any]) -> None:
        self.sym = sym
        self.st = st
        self.dep = fn(st["dep"])
        self.hconn = fn(st["hconn"])
        self.proc = fn(st["proc"])
        self.shot = fn(st["shot"])
        self.ten = {k: v for k, v in fn(st["ten"]).items() if v["on"]}
        self.sto = {k: v for k, v in fn(st["sto"]).items() if v["on"]}
        self.res = fn(st["res"])
        self.lost = fn(st["lost"])
        self.limits = fn(st["limits"])
        self.sess = {k: v for k, v in fn(st["sess"]).items() if v["on"]}
        self.ts = st["ts"]
        self.task = fn(st["task"])
        self.rs = st["rs"]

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
        storages = sum(
            s["size"]
            for s in self.sto.values()
            if s["loc"] == g and s["dep"] == d
        )
        best: dict[tuple[Any, int, Any], int] = {}
        for p in self.proc:
            if self.connected(p) and self.dep_of(p) == d:
                for (gg, item), b in fn(self.res[p]).items():
                    if gg == g and b > 0:
                        key = (
                            self.sym.proc_of[p]["s"],
                            self.proc[p]["e"],
                            item,
                        )
                        best[key] = max(best.get(key, 0), b)
        for (dd, s, e), slots in self.lost.items():
            if dd == d:
                for (gg, item), b in fn(slots).items():
                    if gg == g and b > 0:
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


def model_view(sym: Symbols, t: Tla, smap: dict[int, int]) -> dict[str, Any]:
    """What the machine's image must state in model state `t`."""
    view: dict[str, Any] = {}
    view["heads"] = frozenset(sym.head[h] for h, c in t.hconn.items() if c)
    deps = {}
    for d, dv in t.dep.items():
        named = frozenset(
            (e, sym.claimant[c], sym.scope[s])
            for e, byc in fn(dv["named"]).items()
            for c, scs in fn(byc).items()
            for s in scs
        )
        head = None if dv["head"] == "none" else sym.head[dv["head"]]
        rec = (
            dv["claim"],
            Symbols.secret(sym.dep[d], dv["claim"]),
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
            deps[sym.dep[d]] = rec
    view["deployments"] = deps
    procs = {}
    for p, pv in t.proc.items():
        if pv["st"] in LIFECYCLE:
            res = frozenset(
                ((sym.loc[g], sym.item[i]), b)
                for (g, i), b in fn(t.res[p]).items()
                if b > 0
            )
            procs[sym.proc[p]] = (
                sym.identity[p],
                LIFECYCLE[pv["st"]],
                pv["e"],
                pv["c"],
                pv["alive"],
                SHOT[t.shot[p]],
                res,
            )
    view["procs"] = procs
    tensors = {}
    for (k, loc), tv in t.ten.items():
        if tv["sto"] not in smap:
            raise DivergenceError(
                f"tensor {(k, loc)} lies in storage {tv['sto']}, which no output of the machine named"
            )
        tensors[(sym.key[k], sym.loc[loc])] = (
            ACCESS[tv["acc"]],
            frozenset(sym.retainer(r) for r in tv["ret"]),
            (sym.dep[tv["pub"][0]], tv["pub"][1]),
            None if tv["writer"] == "none" else sym.proc[tv["writer"]],
            frozenset(sym.proc[q] for q in tv["standby"]),
            smap[tv["sto"]],
            frozenset(sym.proc[q] for q in tv["wrote"]),
            tv["off"],
            tv["len"],
            (),
        )
    view["tensors"] = tensors
    storages = {}
    for s, sv in t.sto.items():
        if s not in smap:
            raise DivergenceError(
                f"storage {s} of the model has no storage of the machine"
            )
        origin = None if sv["origin"] == "none" else sym.loc[sv["origin"]]
        storages[smap[s]] = (
            sym.loc[sv["loc"]],
            sv["size"],
            sym.dep[sv["dep"]],
            holder_state(sym, sv),
            origin,
        )
    view["storages"] = storages
    view["limits"] = {
        (sym.dep[d], sym.loc[g], e): v
        for (d, g, e), v in t.limits.items()
        if v > 0
    }
    view["lost"] = {
        (sym.dep[d], sym.scope[s], e, sym.loc[g], sym.item[i]): b
        for (d, s, e), slots in t.lost.items()
        for (g, i), b in fn(slots).items()
        if b > 0
    }
    view["weights_only"] = frozenset((sym.dep[d], e) for d, e in t.st["wonly"])
    view["ts_reservations"] = {
        (sym.loc[g], sym.item[i]): b
        for (g, i), b in fn(t.ts["res"]).items()
        if b > 0
    }
    view["sessions"] = {
        (sym.dep[d], e, g): (sym.head[v["opener"]], v["closing"])
        for (d, e, g), v in t.sess.items()
    }
    view["gpu_locations"] = frozenset(sym.loc[g] for g in sym.gpus)
    return view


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
    view["lost"] = {
        (d, s, e, g, i): b
        for (d, s, e), slots in img["lost"]
        for (g, i), b in slots
    }
    view["weights_only"] = frozenset(img["weights_only"])
    view["ts_reservations"] = dict(img["ts_reservations"])
    view["sessions"] = dict(img["sessions"])
    view["gpu_locations"] = frozenset(img["gpu_locations"])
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
    if kind == "Granting":
        return ("Granting", body["storage"], body["location"], body["bytes"])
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


# ---------------------------------------------------------------------------
# One behaviour, replayed.
# ---------------------------------------------------------------------------


class Replay:
    """One behaviour of the model replayed into a fresh machine."""

    def __init__(self, sym: Symbols, ex: Executor) -> None:
        self.sym = sym
        self.ex = ex
        # Model storage number -> machine storage number, for every storage the model holds.
        self.smap: dict[int, int] = {}
        # Every storage number the machine named: it never names one twice.
        self.named: set[int] = set()
        self.tag = 0
        self.ts = {"st": "down", "conn": False, "alive": False, "starts": 0}
        self.task = {t: self.no_task() for t in sym.tasks}
        self.rs = {"st": "none", "n": 0, "handed": 0}
        # The tag of the move each model target storage was created by.
        self.move_tag: dict[int, int] = {}
        # The tag of the derivation each model task copies for.
        self.derive_tag: dict[Any, int] = {}
        # The machine's last report: the state every step starts from.
        self.last: Response | None = None
        self.pre_image: dict[str, Any] | None = None

    @staticmethod
    def no_task() -> dict[str, Any]:
        return {
            "st": "free",
            "owner": "none",
            "prio": 0,
            "regions": frozenset(),
            "cancel": False,
            "deadline": False,
            "left": 0,
            "inflight": False,
            "reaped": False,
            "dkey": "none",
            "dsto": 0,
            "dst": "none",
        }

    def start(self, st: dict[str, Any]) -> None:
        sym = self.sym
        gpus = sorted(sym.loc[g] for g in sym.gpus)
        pairs = ",".join(
            f"{d}:{g}"
            for d in sorted(sym.dep.values())
            for g in sorted(sym.loc.values())
        )
        self.compare(
            Tla(sym, st), self.ex.send(f"new {ids(gpus)} {pairs}"), "Init"
        )

    def next_tag(self) -> int:
        self.tag += 1
        return self.tag

    # The step: the command and the outputs the model's step implies.

    def step(
        self,
        act: str,
        args: list[Any],
        pre_st: dict[str, Any],
        post_st: dict[str, Any],
        ctx: str,
    ) -> None:
        sym = self.sym
        pre, post = Tla(sym, pre_st), Tla(sym, post_st)
        a = [conv(x) for x in args]
        handler = getattr(
            self, "on_" + re.sub(r"(?<!^)(?=[A-Z])", "_", act[3:]).lower(), None
        )
        if handler is None:
            raise DivergenceError(f"{ctx}: the replay does not take {act}")
        before = self.pre_image
        assert before is not None and self.last is not None
        result = handler(pre, post, *a)
        if result is None:
            # A step of the server's Transfer Server or restart in place alone: the
            # machine takes no input, and the model's state of it is unchanged.
            self.compare(post, self.last, ctx)
            self.compare_server(post, ctx)
            return
        resp, expected = result
        if resp.errors:
            raise DivergenceError(f"{ctx}: {resp.errors}")
        got = runs_sorted([norm_out(o) for o in resp.outs])
        want = runs_sorted(expected(resp))
        if got != want:
            raise DivergenceError(
                f"{ctx}: outputs differ\n  machine: {got}\n  model:   {want}\n  raw:     {resp.raw_outs}"
            )
        for s in [s for s in self.smap if s not in post.sto]:
            del self.smap[s]
        self.compare(post, resp, ctx)
        self.compare_server(post, ctx)
        check_step(before, resp.image, ctx)

    def take(self, line: str) -> Response:
        return self.ex.send("take " + line)

    def released(self, pre: Tla, post: Tla) -> list[tuple[Any, ...]]:
        gone = frozenset(self.smap[s] for s in pre.sto if s not in post.sto)
        return [("Release", gone)] if gone else []

    def fenced(self, pre: Tla, victims: set[Any]) -> list[tuple[Any, ...]]:
        """The outputs of a request that waits for `victims`.

        Refused when a fence of one failed, else the fences it starts and the wait.
        """
        if any(pre.shot[v] == "failed" for v in victims):
            return [("Refused", "ShootDownFailed")]
        return [
            ("Kill", self.sym.proc[v]) for v in victims if pre.shot[v] == "none"
        ] + [("Wait",)]

    def at(self, ls: frozenset[Any]) -> str:
        """The locations a request names: none for every location."""
        return (
            "-"
            if ls == frozenset(self.sym.loc)
            else ids(sorted(self.sym.loc[x] for x in ls))
        )

    def gone(self, pre: Tla, post: Tla) -> int:
        return sum(1 for i in pre.ten if i not in post.ten)

    # Heads.

    def on_head_connect(self, pre: Tla, post: Tla, h: Any) -> Any:
        return self.take(
            f"head_connect {self.sym.head[h]} {self.sym.head_dep[h]}"
        ), lambda r: []

    def on_head_disconnect(self, pre: Tla, post: Tla, h: Any) -> Any:
        sym = self.sym
        for t in self.task.values():
            if t["owner"] == h and t["st"] in ("run", "lost"):
                t["cancel"] = True
        gpus = frozenset(sym.loc[g] for g in sym.gpus)
        closes = []
        for (d, e, g), v in pre.sess.items():
            if v["opener"] == h and not v["closing"]:
                engine = frozenset(
                    sym.proc[p]
                    for p, pv in pre.proc.items()
                    if pv["st"] in LIFECYCLE
                    and sym.proc_of[p]["d"] == d
                    and pv["e"] == e
                    and sym.proc_of[p]["gen"] == g
                )
                closes.append(
                    (
                        "Close",
                        sym.head[h],
                        (sym.dep[d], e, g),
                        True,
                        engine,
                        gpus,
                    )
                )
        return self.take(f"head_disconnect {sym.head[h]}"), lambda r: closes

    def on_claim_wait(self, pre: Tla, post: Tla, h: Any) -> Any:
        # A claim of a head that does not hold the deployment, with victims: its
        # claimant, scopes and epoch do not matter until the victims are out.
        sym = self.sym
        dsym = sym.head_of[h]
        victims = pre.claim_victims(dsym)
        secret = Symbols.secret(sym.dep[dsym], pre.dep[dsym]["claim"] + 1)
        resp = self.take(
            f"claim {sym.head[h]} {min(sym.claimant.values())} {min(sym.epochs)} {secret} - -"
        )
        return resp, lambda r: self.fenced(pre, victims)

    def on_claim(
        self,
        pre: Tla,
        post: Tla,
        h: Any,
        cl: Any,
        scopes: Any,
        e: int,
        retire: Any,
    ) -> Any:
        sym = self.sym
        dsym = sym.head_of[h]
        d = sym.dep[dsym]
        held = pre.dep[dsym]["head"] == h
        trial = pre.dep[dsym]["epochs"] - pre.dep[dsym]["pub"]
        rolled = frozenset(
            x for x in trial if x in retire or (not held and x != e)
        )
        claim = post.dep[dsym]["claim"]
        line = f"claim {sym.head[h]} {sym.claimant[cl]} {e} {Symbols.secret(d, pre.dep[dsym]['claim'] + 1)} {ids(sorted(sym.scope[s] for s in scopes))} {ids(sorted(retire))}"
        return self.take(line), lambda r: [
            ("Done", "Claimed", d, claim, Symbols.secret(d, claim), rolled),
            *self.released(pre, post),
        ]

    on_claim_held = on_claim

    def on_unclaim(
        self, pre: Tla, post: Tla, h: Any, e: int, scopes: Any
    ) -> Any:
        resp = self.take(
            f"unclaim {self.sym.head[h]} {e} {ids(sorted(self.sym.scope[s] for s in scopes))}"
        )
        return resp, lambda r: [
            ("Done", "Retained", self.gone(pre, post)),
            *self.released(pre, post),
        ]

    def on_publish(self, pre: Tla, post: Tla, h: Any, epochs: Any) -> Any:
        newly = frozenset(epochs) - pre.dep[self.sym.head_of[h]]["pub"]
        return self.take(
            f"publish {self.sym.head[h]} {ids(sorted(epochs))}"
        ), lambda r: [("Done", "Published", newly)]

    def on_keep_weights(self, pre: Tla, post: Tla, h: Any, epochs: Any) -> Any:
        resp = self.take(f"keep {self.sym.head[h]} {ids(sorted(epochs))} -")
        return resp, lambda r: [
            ("Done", "Retained", self.gone(pre, post)),
            *self.released(pre, post),
        ]

    def moves(
        self, pre: Tla, line: str, targets: Any, tag: int, location: Any
    ) -> Any:
        """A move of the storages `targets` names to `location(source)`.

        `targets` are pairs of a model target and its source: one copy per pair, each
        target bound to the storage the machine created for its source. A move of
        nothing is done at once.
        """
        resp = self.take(line)
        sym = self.sym

        def expected(r: Response) -> list[tuple[Any, ...]]:
            if not targets:
                return [("Done", "Moved", tag)]
            by_source = {self.smap[src]: tgt for tgt, src in targets}
            for o in r.outs:
                if isinstance(o, dict) and o["$"] == "Move":
                    m = o["_"][0]
                    tgt = by_source.get(m["source"])
                    if tgt is not None and tgt not in self.smap:
                        self.bind(tgt, m["target"])
                        self.move_tag[tgt] = tag
            return [
                (
                    "Move",
                    self.smap[src],
                    self.smap.get(tgt, -1),
                    sym.loc[location(src)],
                    pre.sto[src]["size"],
                    tag,
                )
                for tgt, src in targets
            ]

        return resp, expected

    def on_offload(
        self, pre: Tla, post: Tla, h: Any, e: int, host: Any, targets: Any
    ) -> Any:
        tag = self.next_tag()
        return self.moves(
            pre,
            f"offload {self.sym.head[h]} {e} {self.sym.loc[host]} {tag}",
            sorted(targets),
            tag,
            lambda src: host,
        )

    def on_restore(
        self, pre: Tla, post: Tla, h: Any, e: int, targets: Any
    ) -> Any:
        tag = self.next_tag()
        return self.moves(
            pre,
            f"restore {self.sym.head[h]} {e} {tag}",
            sorted(targets),
            tag,
            lambda src: pre.sto[src]["origin"],
        )

    def on_relocate(
        self, pre: Tla, post: Tla, src: int, tgt: int, b: int
    ) -> Any:
        resp = self.ex.send(f"answer move {self.smap[tgt]} done {b}")
        return resp, lambda r: [
            ("Done", "Moved", self.move_tag[tgt]),
            *self.released(pre, post),
        ]

    def on_open_session(
        self, pre: Tla, post: Tla, h: Any, e: int, g: int, c: int
    ) -> Any:
        sym = self.sym
        d = sym.head_dep[h]
        token = Symbols.secret(d, c) if c > 0 else "-"
        return self.take(f"open {sym.head[h]} {e} {g} {token}"), lambda r: [
            ("Open", sym.head[h], (d, e, g))
        ]

    def on_close_session(self, pre: Tla, post: Tla, h: Any, k: Any) -> Any:
        sym = self.sym
        d, e, g = k
        return self.take(f"close {sym.head[h]} {e} {g}"), lambda r: [
            (
                "Close",
                sym.head[h],
                (sym.dep[d], e, g),
                False,
                frozenset(),
                frozenset(),
            )
        ]

    def on_session_end(self, pre: Tla, post: Tla, k: Any) -> Any:
        d, e, g = k
        how = "close" if pre.sess[k]["closing"] else "open"
        return self.ex.send(
            f"answer {how} {self.sym.dep[d]},{e},{g}"
        ), lambda r: []

    # Worker processes.

    def on_launch(self, pre: Tla, post: Tla, p: Any, e: int, c: int) -> Any:
        sym = self.sym
        d, s, gen = sym.identity[p]
        token = Symbols.secret(d, c) if c > 0 else "-"
        return self.take(
            f"launch {sym.proc[p]} {d} {s} {gen} {e} {token}"
        ), lambda r: []

    def on_connect(self, pre: Tla, post: Tla, p: Any) -> Any:
        return self.take(f"connect {self.sym.proc[p]}"), lambda r: []

    def on_die(self, pre: Tla, post: Tla, p: Any) -> Any:
        return self.take(f"died {self.sym.proc[p]}"), lambda r: []

    on_kill = on_die

    def on_disconnect(self, pre: Tla, post: Tla, p: Any) -> Any:
        for t in self.task.values():
            if t["owner"] == p and t["st"] in ("run", "lost"):
                t["cancel"] = True
        return self.take(f"disconnect {self.sym.proc[p]}"), lambda r: [
            ("Done", "Released"),
            *self.released(pre, post),
        ]

    def on_shoot_done(self, pre: Tla, post: Tla, p: Any) -> Any:
        return self.ex.send(
            f"answer kill {self.sym.proc[p]} exited"
        ), lambda r: []

    on_fenced = on_shoot_done

    def on_shoot_fail(self, pre: Tla, post: Tla, p: Any) -> Any:
        return self.ex.send(
            f"answer kill {self.sym.proc[p]} failed"
        ), lambda r: []

    def on_prune(self, pre: Tla, post: Tla) -> Any:
        # The server forgets every process (and head) nothing refers to; TLC prints the
        # action without its argument, the set `Forgettable`.
        return self.take("prune"), lambda r: []

    def bind(self, s: int, rust: int) -> None:
        if rust in self.named:
            raise DivergenceError(f"the machine named storage {rust} again")
        self.named.add(rust)
        self.smap[s] = rust

    def on_allocate(
        self, pre: Tla, post: Tla, p: Any, s: int, loc: Any, b: int
    ) -> Any:
        sym = self.sym
        tag = self.next_tag()
        resp = self.take(f"allocate {sym.proc[p]} {sym.loc[loc]} {b} {tag}")

        def expected(r: Response) -> list[tuple[Any, ...]]:
            made = [
                o["_"][0]["storage"]
                for o in r.outs
                if isinstance(o, dict) and o["$"] == "Allocate"
            ]
            if len(made) == 1:
                self.bind(s, made[0])
            return [("Allocate", self.smap.get(s, -1), sym.loc[loc], b, tag)]

        return resp, expected

    def on_allocated(self, pre: Tla, post: Tla, s: int, b: int) -> Any:
        resp = self.ex.send(f"answer allocate {self.smap[s]} done {b}")
        return resp, lambda r: [
            ("Granting", self.smap[s], self.sym.loc[pre.sto[s]["loc"]], b)
        ]

    def on_unallocate(self, pre: Tla, post: Tla, s: int) -> Any:
        how = "move" if pre.sto[s]["holder"] == "move" else "allocate"
        rust = self.smap[s]
        return self.ex.send(f"answer {how} {rust} failed"), lambda r: [
            ("Refused", "NotAllocated"),
            ("Release", frozenset([rust])),
        ]

    def on_retain(self, pre: Tla, post: Tla, p: Any, ks: Any, ls: Any) -> Any:
        resp = self.take(
            f"retain {self.sym.proc[p]} {ids(sorted(self.sym.key[k] for k in ks))} {self.at(ls)}"
        )
        return resp, lambda r: [
            ("Done", "Retained", self.gone(pre, post)),
            *self.released(pre, post),
        ]

    def on_get_wait(self, pre: Tla, post: Tla, p: Any, ks: Any, ls: Any) -> Any:
        victims = pre.write_victims(p, pre.visible(p, ks, ls))
        resp = self.take(
            f"get {self.sym.proc[p]} {ids(sorted(self.sym.key[k] for k in ks))} {self.at(ls)} write"
        )
        return resp, lambda r: self.fenced(pre, victims)

    def on_get(
        self, pre: Tla, post: Tla, p: Any, ks: Any, ls: Any, mode: str
    ) -> Any:
        sym = self.sym
        found = pre.visible(p, ks, ls)
        resp = self.take(
            f"get {sym.proc[p]} {ids(sorted(sym.key[k] for k in ks))} {self.at(ls)} {mode}"
        )

        def expected(r: Response) -> list[tuple[Any, ...]]:
            tensors = frozenset(
                (
                    sym.key[k],
                    sym.loc[loc],
                    self.smap[post.ten[(k, loc)]["sto"]],
                    post.ten[(k, loc)]["off"],
                    post.ten[(k, loc)]["len"],
                    ACCESS[post.ten[(k, loc)]["acc"]],
                    (),
                )
                for k, loc in found
            )
            storages = frozenset(
                (
                    self.smap[post.ten[i]["sto"]],
                    sym.loc[post.sto[post.ten[i]["sto"]]["loc"]],
                    post.sto[post.ten[i]["sto"]]["size"],
                )
                for i in found
            )
            missing = frozenset(
                sym.key[k] for k in ks if not any(i[0] == k for i in found)
            )
            return [("Grant", tensors, storages, missing)]

        return resp, expected

    def on_promote_wait(self, pre: Tla, post: Tla, p: Any, ks: Any) -> Any:
        victims = pre.promote_victims(p, pre.standby_copies(p, ks))
        resp = self.take(
            f"promote {self.sym.proc[p]} {ids(sorted(self.sym.key[k] for k in ks))}"
        )
        return resp, lambda r: self.fenced(pre, victims)

    def on_promote(self, pre: Tla, post: Tla, p: Any, ks: Any) -> Any:
        return self.take(
            f"promote {self.sym.proc[p]} {ids(sorted(self.sym.key[k] for k in ks))}"
        ), lambda r: [("Done", "Promoted")]

    def on_put(self, pre: Tla, post: Tla, p: Any, s: int, keys: Any) -> Any:
        sym = self.sym
        acc = {"ro": "r", "x": "x"}
        puts = ",".join(
            f"{sym.key[k]}:{acc[sym.key_access[k]]}:{self.smap[s]}:{sym.offset[k]}:1"
            for k in sorted(keys)
        )
        return self.take(f"put {sym.proc[p]} {puts}"), lambda r: [
            ("Done", "Put"),
            *self.released(pre, post),
        ]

    def on_release_write(self, pre: Tla, post: Tla, p: Any, k: Any) -> Any:
        return self.take(
            f"release {self.sym.proc[p]} {self.sym.key[k]}"
        ), lambda r: [("Done", "Released")]

    def on_reserve(
        self, pre: Tla, post: Tla, p: Any, g: Any, lim: int, item: Any, b: int
    ) -> Any:
        sym = self.sym
        resp = self.take(
            f"reserve {sym.proc[p]} {sym.loc[g]} {lim if lim > 0 else '-'} {sym.item[item]}:{b}"
        )
        return resp, lambda r: [
            ("Done", "Reserved", sym.loc[g], sym.identity[p][0])
        ]

    # The Transfer Server: its reservations are the machine's, its tasks the server's.

    def on_ts_reserve(
        self, pre: Tla, post: Tla, g: Any, item: Any, b: int
    ) -> Any:
        if not self.ts["conn"]:
            raise DivergenceError(
                "TsReserve while the Transfer Server is not connected"
            )
        sym = self.sym
        return self.take(
            f"ts_reserve {sym.loc[g]} {sym.item[item]}:{b}"
        ), lambda r: [("Done", "Reserved", sym.loc[g], None)]

    def on_ts_start(self, pre: Tla, post: Tla) -> Any:
        self.ts.update(
            st="up", conn=True, alive=True, starts=self.ts["starts"] + 1
        )

    def on_ts_die(self, pre: Tla, post: Tla) -> Any:
        self.ts["alive"] = False
        for t in self.task.values():
            t["inflight"] = False

    def on_ts_close(self, pre: Tla, post: Tla) -> Any:
        reaped = self.ts["st"] == "down"
        self.ts["conn"] = False
        for t in self.task.values():
            if t["st"] == "run":
                t.update(st="lost", reaped=reaped)
        return self.take("ts_reset"), lambda r: []

    def on_ts_reap(self, pre: Tla, post: Tla) -> Any:
        self.ts["st"] = "down"
        for t in self.task.values():
            if t["st"] == "lost":
                t["st"] = "done"

    def on_ts_settle(self, pre: Tla, post: Tla) -> Any:
        for t in self.task.values():
            if t["st"] == "lost" and t["reaped"]:
                t["st"] = "done"

    def on_submit(
        self,
        pre: Tla,
        post: Tla,
        p: Any,
        t: Any,
        src: Any,
        dst: Any,
        prio: int,
        dl: bool,
    ) -> Any:
        # The server admits a task against the machine: its owner connected under the
        # current claim, its regions retained by the owner's deployment, its
        # destinations exclusive.
        sym = self.sym
        img = self.pre_image
        assert img is not None
        pid = sym.proc[p]
        procs = dict(img["procs"])
        deps = dict(img["deployments"])
        tensors = {
            (int(k[1:3], 16), loc): tv for (k, loc), tv in img["tensors"]
        }
        ps = procs.get(pid)
        d = sym.identity[p][0]
        if (
            ps is None
            or ps["lifecycle"] != "Connected"
            or ps["claim"] == 0
            or ps["claim"] != deps[d]["claim"]
        ):
            raise DivergenceError(
                f"Submit by {p}, which the machine does not hold connected under the current claim"
            )
        for region in (src, dst):
            tv = tensors.get((sym.key[region[0]], sym.loc[region[1]]))
            if tv is None or not any(r[0] == d for r in tv["retainers"]):
                raise DivergenceError(
                    f"Submit of {region}, which the machine does not hold retained by {p}'s deployment"
                )
        if (
            tensors[(sym.key[dst[0]], sym.loc[dst[1]])]["access"] != "Private"
            or not self.ts["conn"]
            or self.task[t]["st"] != "free"
        ):
            raise DivergenceError(
                f"Submit of task {t} the server does not admit"
            )
        self.task[t] = {
            "st": "run",
            "owner": p,
            "prio": prio,
            "regions": frozenset({src, dst}),
            "cancel": False,
            "deadline": dl,
            "left": sym.chunks,
            "inflight": False,
            "reaped": False,
            "dkey": "none",
            "dsto": 0,
            "dst": "none",
        }

    def on_derive(
        self,
        pre: Tla,
        post: Tla,
        p: Any,
        t: Any,
        k: Any,
        loc: Any,
        b: int,
        src: Any,
        prio: int,
    ) -> Any:
        return self._derive(pre, post, p, t, k, loc, b, frozenset({src}), prio)

    def on_derive_remote(
        self,
        pre: Tla,
        post: Tla,
        p: Any,
        t: Any,
        k: Any,
        loc: Any,
        b: int,
        prio: int,
    ) -> Any:
        return self._derive(pre, post, p, t, k, loc, b, frozenset(), prio)

    def _derive(
        self,
        pre: Tla,
        post: Tla,
        p: Any,
        t: Any,
        k: Any,
        loc: Any,
        b: int,
        srcs: frozenset[Any],
        prio: int,
    ) -> Any:
        # The server admits a derivation's task beside the machine: its Transfer Server
        # connected and the task free; the machine admits the derivation itself.
        sym = self.sym
        if not self.ts["conn"] or self.task[t]["st"] != "free":
            raise DivergenceError(
                f"Derive into task {t} the server does not admit"
            )
        s = post.task[t]["dsto"]
        tag = self.next_tag()
        self.derive_tag[t] = tag
        src_arg = (
            ",".join(
                f"{sym.key[src[0]]}:{sym.loc[src[1]]}"
                for src in sorted(
                    srcs, key=lambda x: (sym.key[x[0]], sym.loc[x[1]])
                )
            )
            if srcs
            else "-"
        )
        resp = self.take(
            f"derive {sym.proc[p]} {sym.key[k]} {sym.loc[loc]} {b} {src_arg} {tag}"
        )
        self.task[t] = {
            "st": "run",
            "owner": p,
            "prio": prio,
            "regions": srcs,
            "cancel": False,
            "deadline": False,
            "left": sym.chunks,
            "inflight": False,
            "reaped": False,
            "dkey": k,
            "dsto": s,
            "dst": "copying",
        }

        def expected(r: Response) -> list[tuple[Any, ...]]:
            made = [
                o["_"][0]["storage"]
                for o in r.outs
                if isinstance(o, dict) and o["$"] == "Derive"
            ]
            if len(made) == 1:
                self.bind(s, made[0])
            return [("Derive", self.smap.get(s, -1), sym.loc[loc], b, tag)]

        return resp, expected

    def on_derive_publish(self, pre: Tla, post: Tla, t: Any, b: int) -> Any:
        return self.on_derive_end(pre, post, t, b)

    def on_derive_fail(self, pre: Tla, post: Tla, t: Any, b: int) -> Any:
        return self.on_derive_end(pre, post, t, b)

    def on_derive_end(self, pre: Tla, post: Tla, t: Any, b: int) -> Any:
        # The task's end goes back to the machine: done when it copied every chunk and was
        # not cancelled, failed otherwise; the machine decides whether the key is published.
        tk = self.task[t]
        rust = self.smap[tk["dsto"]]
        landed = tk["st"] == "done" and tk["left"] == 0 and not tk["cancel"]
        how = f"done {b}" if landed else "failed"
        resp = self.ex.send(f"answer derive {rust} {how}")
        published = post.task[t]["dst"] == "published"
        tag = self.derive_tag[t]
        tk.update(dst=post.task[t]["dst"], dsto=0)

        def expected(r: Response) -> list[tuple[Any, ...]]:
            if published:
                return [("Done", "Derived", tag)]
            refused = [
                o for o in r.outs if isinstance(o, dict) and o["$"] == "Refused"
            ]
            reason = refused[0]["reason"] if refused else "-"
            return [("Refused", reason), ("Release", frozenset([rust]))]

        return resp, expected

    def on_cancel(self, pre: Tla, post: Tla, p: Any, t: Any) -> Any:
        self.task[t]["cancel"] = True

    def on_expire(self, pre: Tla, post: Tla, t: Any) -> Any:
        self.task[t]["cancel"] = True

    def on_start_chunk(self, pre: Tla, post: Tla, t: Any) -> Any:
        # S6 `PriorityOrder`: the chunk taken is of a task of the highest priority queued.
        for u, tk in self.task.items():
            queued = (
                (tk["st"] == "run" or (tk["st"] == "lost" and not tk["reaped"]))
                and not tk["cancel"]
                and tk["left"] > 0
            )
            if queued and tk["prio"] > self.task[t]["prio"]:
                raise DivergenceError(
                    f"PriorityOrder: {t} started while {u} of a higher priority is queued"
                )
        self.task[t]["inflight"] = True

    def on_end_chunk(self, pre: Tla, post: Tla, t: Any) -> Any:
        self.task[t]["inflight"] = False
        self.task[t]["left"] -= 1

    def on_ts_report(self, pre: Tla, post: Tla, t: Any) -> Any:
        self.task[t]["st"] = "done"

    def on_begin_restart(self, pre: Tla, post: Tla) -> Any:
        self.rs["st"] = "pending"

    def on_agree(self, pre: Tla, post: Tla) -> Any:
        self.rs["st"] = "agreed"

    def on_give_up(self, pre: Tla, post: Tla) -> Any:
        self.rs.update(st="none", n=self.rs["n"] + 1)

    def on_handover(self, pre: Tla, post: Tla) -> Any:
        # The server hands over once quiet: no fence runs and no task is held.
        img = self.pre_image
        assert img is not None
        if any(pv["shoot"] == "Killing" for _, pv in img["procs"]) or any(
            t["st"] not in ("free", "done") for t in self.task.values()
        ):
            raise DivergenceError(
                "Handover while a fence runs or a task is held"
            )
        self.ts.update(st="down", conn=False, alive=False)
        for t in self.task.values():
            t["inflight"] = False
            if t["st"] in ("run", "lost"):
                t["st"] = "orphan"
        self.rs.update(
            st="none", n=self.rs["n"] + 1, handed=self.rs["handed"] + 1
        )
        resp = self.ex.send("handover")
        # S3 `HandsOver`: everything but the Transfer Server's reservations is carried.
        before = machine_view(img)
        after = machine_view(resp.image)
        before["ts_reservations"] = {}
        if before != after:
            raise DivergenceError(
                f"HandsOver: the restored machine differs: {diff(after, before)}"
            )
        return resp, lambda r: []

    # Comparisons.

    def compare(self, t: Tla, resp: Response, ctx: str) -> None:
        sym = self.sym
        want = model_view(sym, t, self.smap)
        got = machine_view(resp.image)
        if got != want:
            raise DivergenceError(
                f"{ctx}: states differ: {diff(got, want)}\n  machine image: {resp.raw_image}"
            )
        for h, (d, _) in resp.image["heads"]:
            if sym.head_dep_by_id.get(h) != d:
                raise DivergenceError(f"{ctx}: head {h} of deployment {d}")
        if not resp.inv:
            raise DivergenceError(
                f"{ctx}: restore refused the machine's image (spec_inv fails)"
            )
        # `locations` and `next_storage` have no counterpart in the model: the machine
        # lists every GPU and every location a copy lies at (where a request that names
        # no location looks), and numbers its storages below `next_storage`.
        locations = set(resp.image["locations"])
        if not set(resp.image["gpu_locations"]) <= locations or any(
            loc not in locations for (_, loc), _ in resp.image["tensors"]
        ):
            raise DivergenceError(
                f"{ctx}: locations {sorted(locations)} miss a GPU or a copy's location"
            )
        if any(
            s >= resp.image["next_storage"] for s, _ in resp.image["storages"]
        ):
            raise DivergenceError(
                f"{ctx}: a storage number at or past next_storage"
            )
        for d_sym, d in sym.dep.items():
            for l_sym, g in sym.loc.items():
                q = resp.quotas[(d, g)]
                parts = t.usage_parts(d_sym, l_sym)
                got_q = (
                    opt(q["limit"]),
                    q["storages"],
                    opt(q["reservations"]),
                    opt(q["transfer"]),
                )
                want_q = (t.limit(d_sym, l_sym), *parts)
                if got_q != want_q:
                    raise DivergenceError(
                        f"{ctx}: quota({d_sym}, {l_sym}) is {got_q}, the model's {want_q}"
                    )
                # S1 `QuotaBound`, on the machine's own quota.
                if (
                    l_sym in sym.gpus
                    and got_q[0] is not None
                    and sum(got_q[1:]) > got_q[0]
                ):
                    raise DivergenceError(
                        f"{ctx}: QuotaBound: quota({d_sym}, {l_sym}) is {got_q}"
                    )
        check_state(resp.image, self.ts["conn"], ctx)
        self.last = resp
        self.pre_image = resp.image

    def compare_server(self, post: Tla, ctx: str) -> None:
        ts = post.ts
        for f in ("st", "conn", "alive", "starts"):
            if self.ts[f] != ts[f]:
                raise DivergenceError(
                    f"{ctx}: ts.{f} is {self.ts[f]}, the model's {ts[f]}"
                )
        for t, tv in post.task.items():
            for f, v in self.task[t].items():
                if tv[f] != v:
                    raise DivergenceError(
                        f"{ctx}: task[{t}].{f} is {v}, the model's {tv[f]}"
                    )
            # S4 `TaskEnd`.
            if tv["st"] == "done" and tv["inflight"]:
                raise DivergenceError(
                    f"{ctx}: TaskEnd: task {t} ended with a chunk in flight"
                )
        for f, v in self.rs.items():
            if post.rs[f] != v:
                raise DivergenceError(
                    f"{ctx}: rs.{f} is {v}, the model's {post.rs[f]}"
                )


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


def swarm(seed: int, batch: int) -> frozenset[str]:
    """The disjuncts batch `batch` leaves out.

    None in the first batch, every one of `SWARM` in the second (a process lives and a
    head holds its claim until the behaviour ends), each of `SWARM` with probability one
    half in every other.
    """
    if batch == 0:
        return frozenset()
    if batch == 1:
        return SWARM
    rng = random.Random(seed * 1000 + batch)
    return frozenset(name for name in sorted(SWARM) if rng.random() < 0.5)


def replay_config(
    cfg: str,
    num: int,
    depth: int,
    batches: int,
    seed: int,
    exe: Path,
    out_dir: Path | None,
) -> tuple[bool, str]:
    """Simulate `batches` batches of `num` behaviours of `cfg` and replay them.

    Each behaviour is replayed into a fresh machine; the run stops at the first step
    where the machine and the model disagree.
    """
    traces_run = 0
    steps = 0
    actions: set[str] = set()
    for batch in range(batches):
        omit = swarm(seed, batch)
        meta, traces = simulate_config(cfg, num, depth, seed + batch, omit)
        sym = Symbols(meta)
        ex = Executor(exe)
        try:
            for ti, trace in enumerate(traces):
                rp = Replay(sym, ex)
                rp.start(conv(trace[0]["state"]))
                for si in range(1, len(trace)):
                    act, args = trace[si]["action"], trace[si]["args"]
                    ctx = f"{cfg} batch#{batch} trace#{ti} step#{si} {act}{tuple(conv(a) for a in args)}"
                    try:
                        rp.step(
                            act,
                            args,
                            conv(trace[si - 1]["state"]),
                            conv(trace[si]["state"]),
                            ctx,
                        )
                    except DivergenceError as exc:
                        agreed = f"{traces_run} traces and {steps} steps agreed before it"
                        return (
                            False,
                            f"FAIL  tlc->rust device-storage {cfg}: {agreed}; {divergence(exc, cfg, batch, omit, trace, si, out_dir)}",
                        )
                    steps += 1
                    actions.add(act[3:])
                traces_run += 1
        finally:
            ex.close()
    return (
        True,
        f"ok    tlc->rust device-storage {cfg}: {traces_run} traces ({batches} batches: whole model, all of SWARM left out, {batches - 2} swarm), {steps} steps, "
        f"{len(actions)} actions ({','.join(sorted(actions))}), 0 mismatches",
    )


def divergence(
    exc: DivergenceError,
    cfg: str,
    batch: int,
    omit: frozenset[str],
    trace: list[dict[str, Any]],
    si: int,
    out_dir: Path | None,
) -> str:
    """The first divergent step, on one line when written to `out_dir`.

    The full difference, both states and the behaviour that led to it are written to
    `out_dir` when given.
    """
    msg = str(exc)
    if out_dir is None:
        return msg
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"tlc-drive-{cfg}-divergence.txt"
    steps = "\n".join(
        f"{j}: {trace[j]['action']}{tuple(conv(a) for a in trace[j]['args'])}"
        for j in range(1, si + 1)
    )
    path.write_text(
        f"{msg}\n\nbatch {batch}, left out: {sorted(omit)}\n\nmodel state before:\n{trace[si - 1]['state']}\n\n"
        f"model state after:\n{trace[si]['state']}\n\nbehaviour so far:\n{steps}\n"
    )
    first = " ".join(line.strip() for line in msg.splitlines()[:2])
    return f"{first} (the difference, both states and the behaviour: {path})"


def default_deps_dir() -> Path | None:
    target = os.environ.get("CARGO_TARGET_DIR")
    if target and (Path(target) / "debug" / "deps").is_dir():
        return Path(target) / "debug" / "deps"
    return None


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Replay TLC behaviours of DeviceStorage.tla into the shipped DeviceStorage."
    )
    ap.add_argument(
        "configs",
        nargs="*",
        help=f"configurations (default: all of {', '.join(ALL_CONFIGS)})",
    )
    ap.add_argument(
        "--num",
        type=int,
        default=100,
        help="behaviours per batch (default: 100)",
    )
    ap.add_argument(
        "--batches",
        type=int,
        default=8,
        help="batches per configuration: one of the whole model, the others swarm (default: 8)",
    )
    ap.add_argument(
        "--depth",
        type=int,
        default=60,
        help="steps per behaviour at most (default: 60)",
    )
    ap.add_argument(
        "--seed",
        type=int,
        default=12345,
        help="TLC seed of the first batch of the first configuration",
    )
    ap.add_argument(
        "--jobs",
        type=int,
        default=4,
        help="configurations at once, each one TLC worker and one replay (default: 4)",
    )
    ap.add_argument(
        "--deps-dir",
        type=Path,
        default=None,
        help="Verus dependencies (default: $CARGO_TARGET_DIR/debug/deps)",
    )
    ap.add_argument(
        "--out",
        type=Path,
        default=Path(os.environ["TLC_LOGS"])
        if os.environ.get("TLC_LOGS")
        else None,
        help="where a divergence is written (default: $TLC_LOGS)",
    )
    args = ap.parse_args()
    if args.batches < 2:
        ap.error(
            "--batches is at least 2: the whole model and the model without SWARM"
        )

    selected = tuple(args.configs) if args.configs else ALL_CONFIGS
    for cfg in selected:
        if cfg not in ALL_CONFIGS:
            print(
                f"unknown config {cfg!r}; expected one of {', '.join(ALL_CONFIGS)}",
                file=sys.stderr,
            )
            return 2

    deps_tuple = shared_hazards.find_compatible_verus_deps(
        args.deps_dir or default_deps_dir()
    )
    with tempfile.TemporaryDirectory(prefix="tlc-drive-device-storage-") as tmp:
        exe = compile_executor(deps_tuple, Path(tmp))
        with concurrent.futures.ProcessPoolExecutor(
            max_workers=max(1, args.jobs)
        ) as pool:
            futs = [
                pool.submit(
                    replay_config,
                    cfg,
                    args.num,
                    args.depth,
                    args.batches,
                    args.seed + 100 * idx,
                    exe,
                    args.out,
                )
                for idx, cfg in enumerate(selected)
            ]
            results = [f.result() for f in futs]
    for _, line in results:
        print(line)
    return 0 if all(ok for ok, _ in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
