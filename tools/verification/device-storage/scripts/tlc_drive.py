#!/usr/bin/env python3
# ruff: noqa: E501
"""Bidirectional TLC -> Rust cross-check driver for `DeviceStorage`.

Generates genuine TLA+ behaviours from `DeviceStorage.tla` via `tla2tools.jar
-simulate` across all 5 design configurations (`MC_Tasks`, `MC_Quota`,
`MC_Restart`, `MC_Foreign`, `MC_Claims`), compiles a Rust replay driver directly
against the shipped Verus-verified `crates/core/src/device_storage.rs` (using an
isolated minimal `uniserve_core` crate containing ONLY `collections`, `machine`,
and `device_storage`), feeds every TLC action step-by-step into `DeviceStorage`
via `Machine::take` / `drain(&mut m)`, and asserts at EVERY step:

  1. Item-for-item identical `Vec<Output>` (`Claimed`, `ShootDown`,
     `ReleasedStorages`, `Admitted`, or empty for notifications);
  2. Full post-state agreement across every `DeviceStorage` field — heads
     (`hconn`), deployments (`claim`, `head`, `epochs`, `published`,
     `discarded`, `named`), processes (`lifecycle`, `epoch`, `claim`, `alive`,
     `shoot`, `reservations`), tensors (`access`, `retainers`, `publisher`,
     `writer`, `standby`, `storage`, `wrote`), storages (`location`, `size`),
     per-epoch `limits`, `lost` reservations, `weights_only`, and Transfer
     Server reservations (`ts.res`) — checked through BOTH public getters
     (`deployment`, `tensor`, `storage`, `usage`, `limit`) AND full `Debug`
     snapshot parsing;
  3. Exact Transfer Server / task / restart controller state agreement (`ts`,
     `task`, `rs`) coupled with `DeviceStorage` carried-state invariance across
     `Handover` (`S3 HandsOver`);
  4. `DeviceStorage::check().is_ok()` and all step/state safety invariants
     (S1 `QuotaBound`, S2 `Scoped` & `OneWriter`, S3 `HandsOver` &
     `ReservedLive`, S4 `TaskEnd`, S5 `Retired`, S6 `PriorityOrder`).

Usage:
    tlc_drive.py [CFG ...] [--num N] [--depth D] [--seed S] [--deps-dir DIR]
"""

from __future__ import annotations

import argparse
import concurrent.futures
import importlib.util
import json
import os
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
shared_hazards = _load_module("_ds_shared_rust_hazards", VERIF_ROOT / "rust_hazards.py")
shared_drive = _load_module("_ds_shared_tlc_drive", VERIF_ROOT / "tlc_drive.py")
tlc_sim = _load_module("_ds_shared_tlc_sim", VERIF_ROOT / "tlc_sim.py")

CORE_MODULES = ("collections", "machine", "device_storage")

ALL_CONFIGS: tuple[str, ...] = (
    "MC_Tasks",
    "MC_Quota",
    "MC_Restart",
    "MC_Foreign",
    "MC_Claims",
)

# Static configuration metadata mirroring `configs/MC_*.{tla,cfg}`.
CONFIG_META: dict[str, dict[str, Any]] = {
    "MC_Tasks": {
        "deployments": ["d1"],
        "heads": {"h1": "d1"},
        "procs": {"p1": {"d": "d1", "s": "s1", "gen": 1}},
        "scopes": ["s1"],
        "epochs": [1],
        "claimants": ["c1"],
        "keys": {"x": "x"},
        "locs": ["g1"],
        "gpus": ["g1"],
        "storages": [1],
        "items": ["process"],
        "tasks": ["t1", "t2"],
        "chunks": 1,
    },
    "MC_Quota": {
        "deployments": ["d1"],
        "heads": {"h1": "d1"},
        "procs": {
            "p1": {"d": "d1", "s": "s1", "gen": 1},
            "p2": {"d": "d1", "s": "s1", "gen": 2},
        },
        "scopes": ["s1"],
        "epochs": [1, 2],
        "claimants": ["c1"],
        "keys": {"w": "ro"},
        "locs": ["g1"],
        "gpus": ["g1"],
        "storages": [1, 2],
        "items": ["process"],
        "tasks": [],
        "chunks": 0,
    },
    "MC_Restart": {
        "deployments": ["d1"],
        "heads": {"h1": "d1"},
        "procs": {"p1": {"d": "d1", "s": "s1", "gen": 1}},
        "scopes": ["s1"],
        "epochs": [1],
        "claimants": ["c1"],
        "keys": {"x": "x"},
        "locs": ["g1"],
        "gpus": ["g1"],
        "storages": [1],
        "items": ["process"],
        "tasks": ["t1"],
        "chunks": 1,
    },
    "MC_Foreign": {
        "deployments": ["d1", "d2"],
        "heads": {"h1": "d1", "h2": "d2"},
        "procs": {
            "p1": {"d": "d1", "s": "s1", "gen": 1},
            "p2": {"d": "d2", "s": "s1", "gen": 1},
        },
        "scopes": ["s1"],
        "epochs": [1],
        "claimants": ["c1"],
        "keys": {"w": "ro"},
        "locs": ["g1"],
        "gpus": ["g1"],
        "storages": [1, 2],
        "items": ["process"],
        "tasks": [],
        "chunks": 0,
    },
    "MC_Claims": {
        "deployments": ["d1"],
        "heads": {"h1": "d1", "h2": "d1"},
        "procs": {
            "p1": {"d": "d1", "s": "s1", "gen": 1},
            "p2": {"d": "d1", "s": "s1", "gen": 2},
        },
        "scopes": ["s1"],
        "epochs": [1, 2],
        "claimants": ["c1"],
        "keys": {"x": "x"},
        "locs": ["g1"],
        "gpus": ["g1"],
        "storages": [1],
        "items": ["process"],
        "tasks": [],
        "chunks": 0,
    },
}

# ---------------------------------------------------------------------------
# Temporary `Sim_<Cfg>.tla` wrapper: pure subset of `DeviceStorage!Next` with
# named top-level actions so TLC prints every action name and its arguments.
# ---------------------------------------------------------------------------

SIM_MODULE_TEMPLATE = r"""
------------------------------ MODULE {sim_mod} ------------------------------
EXTENDS {cfg}

SimHeadConnect(h) == TRUE /\ HeadConnect(h)
SimHeadDisconnect(h) == TRUE /\ HeadDisconnect(h)
SimClaimWait(h) == TRUE /\ ClaimWait(h)
SimClaim(h, cl, S, e, R) == e \notin R /\ Claim(h, cl, S, e, R)
SimUnclaim(h, e, S) == S # {{}} /\ Unclaim(h, e, S)
SimPublish(h, E) == E # {{}} /\ Publish(h, E)
SimKeepWeights(h, E) == E # {{}} /\ KeepWeights(h, E, {{}})

SimLaunch(p, e, c) == c \in {{0, dep[Dep(p)].claim}} /\ Launch(p, e, c)
SimConnect(p) == TRUE /\ Connect(p)
SimDie(p) == TRUE /\ Die(p)
SimDisconnect(p) == TRUE /\ Disconnect(p)
SimShootDone(p) == TRUE /\ ShootDone(p)
SimKill(p) == TRUE /\ Kill(p)

SimGetWait(p, K) == TRUE /\ GetWait(p, K)
(* Rust `DeviceStorage` enforces `writer \notin standby` (`D3`): a writer does
   not add itself to `standby`, and a standby upgrades via `Promote`. *)
SimGet(p, K, mode) ==
    /\ K # {{}}
    /\ (mode = "standby" => \A id \in Visible(p, K) : ten[id].acc = "x" => ten[id].writer # p)
    /\ (mode = "write" => \A id \in Visible(p, K) : ten[id].acc = "x" => p \notin ten[id].standby)
    /\ Get(p, K, mode)
SimPut(p, k, s, l, size) ==
    /\ (\E u \in Storages : ~sto[u].on)
    /\ s = FreeStorage
    /\ Put(p, {{<<k, s>>}}, {{<<s, l, size>>}})
SimPromoteWait(p, id) == TRUE /\ PromoteWait(p, id)
SimPromote(p, id) == TRUE /\ Promote(p, id)
SimReleaseWrite(p, k) ==
    /\ (\E id \in Ids : id[1] = k /\ Exists(id) /\ ten[id].writer = p)
    /\ ReleaseWrite(p, {{k}})
SimReserve(p, g, lim, i, b) == TRUE /\ Reserve(p, g, lim, {{<<i, b>>}})

SimCancel(p, t) == TRUE /\ Cancel(p, t)
SimSubmit(p, t, src, dst, prio, dl) == TRUE /\ Submit(p, t, {{src}}, {{dst}}, prio, dl)

SimTsStart == TRUE /\ TsStart
SimTsDie == TRUE /\ TsDie
SimTsClose == TRUE /\ TsClose
SimTsReap == TRUE /\ TsReap
SimTsSettle == TRUE /\ TsSettle
SimTsReserve(g, i, b) == TRUE /\ TsReserve(g, {{<<i, b>>}})
SimStartChunk(t) == TRUE /\ StartChunk(t)
SimEndChunk(t) == TRUE /\ EndChunk(t)
SimTsReport(t) == TRUE /\ TsReport(t)
SimExpire(t) == TRUE /\ Expire(t)

SimBeginRestart == TRUE /\ BeginRestart
SimAgree == TRUE /\ Agree
SimGiveUp == TRUE /\ GiveUp
SimHandover == TRUE /\ Handover

SimNext ==
    \/ \E h \in Heads : SimHeadConnect(h)
    \/ \E h \in Heads : SimHeadDisconnect(h)
    \/ \E h \in Heads : SimClaimWait(h)
    \/ \E h \in Heads, cl \in Claimants, S \in SUBSET Scopes, e \in Epochs, R \in SUBSET Epochs :
          SimClaim(h, cl, S, e, R)
    \/ \E h \in Heads, e \in Epochs, S \in SUBSET Scopes : SimUnclaim(h, e, S)
    \/ \E h \in Heads, E \in SUBSET Epochs : SimPublish(h, E)
    \/ \E h \in Heads, E \in SUBSET Epochs : SimKeepWeights(h, E)
    \/ \E p \in Procs, e \in Epochs, c \in 0..MaxClaims : SimLaunch(p, e, c)
    \/ \E p \in Procs : SimConnect(p)
    \/ \E p \in Procs : SimDie(p)
    \/ \E p \in Procs : SimDisconnect(p)
    \/ \E p \in Procs : SimShootDone(p)
    \/ \E p \in Procs : SimKill(p)
    \/ \E p \in Procs, K \in SUBSET Ids : SimGetWait(p, K)
    \/ \E p \in Procs, K \in SUBSET Ids, mode \in {{"read", "write", "standby"}} : SimGet(p, K, mode)
    \/ \E p \in Procs, k \in Keys, s \in Storages, l \in Locs, size \in Sizes : SimPut(p, k, s, l, size)
    \/ \E p \in Procs, id \in Ids : SimPromoteWait(p, id)
    \/ \E p \in Procs, id \in Ids : SimPromote(p, id)
    \/ \E p \in Procs, k \in Keys : SimReleaseWrite(p, k)
    \/ \E p \in Procs, g \in Gpus, lim \in Limits \cup {{0}}, i \in Items, b \in Bytes \cup {{0}} :
          SimReserve(p, g, lim, i, b)
    \/ \E p \in Procs, t \in Tasks : SimCancel(p, t)
    \/ \E p \in Procs, t \in Tasks, src \in Ids, dst \in Ids, prio \in Priorities, dl \in BOOLEAN :
          SimSubmit(p, t, src, dst, prio, dl)
    \/ SimTsStart
    \/ SimTsDie
    \/ SimTsClose
    \/ SimTsReap
    \/ SimTsSettle
    \/ \E g \in Gpus, i \in Items, b \in Bytes \cup {{0}} : SimTsReserve(g, i, b)
    \/ \E t \in Tasks : SimStartChunk(t)
    \/ \E t \in Tasks : SimEndChunk(t)
    \/ \E t \in Tasks : SimTsReport(t)
    \/ \E t \in Tasks : SimExpire(t)
    \/ SimBeginRestart
    \/ SimAgree
    \/ SimGiveUp
    \/ SimHandover

(* Materialize lazy `FcnLambdaValue` closures (`Drop`, `Claim`, `Disconnect`,
   `Reserve`) once per chosen simulated state: unlike BFS mode, TLC `-simulate`
   does not fingerprint states, so un-materialized function closures otherwise
   nest exponentially across steps. Evaluating `TLCEval(vars)` first in
   `INVARIANTS` caches `FcnLambdaValue.fcnRcd` in place. *)
SimForceEval == TLCEval(vars) = vars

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

    with tempfile.TemporaryDirectory(prefix=f"tlc-ds-{cfg}-") as tmp:
        tmp_path = Path(tmp)
        (tmp_path / f"{sim_mod}.tla").write_text(
            SIM_MODULE_TEMPLATE.format(sim_mod=sim_mod, cfg=cfg)
        )

        # Build `Sim_<cfg>.cfg` from `configs/<cfg>.cfg`: swap `Spec` -> `SimSpec`,
        # keep all constants and state invariants, strip temporal `PROPERTIES` (not
        # evaluated by `-simulate`), and encode `Storages` as opaque string IDs
        # (`{"1", ...}`) so TLC's `SimulationWorker.getTrace` never hits Java
        # `IntValue.equals(StringValue("none"))` when comparing `ten[id].sto`.
        orig_lines = (CONFIGS_DIR / f"{cfg}.cfg").read_text().splitlines()
        out_lines: list[str] = []
        skip_props = False
        for line in orig_lines:
            stripped = line.strip()
            if stripped.startswith("SPECIFICATION"):
                out_lines.append("SPECIFICATION SimSpec")
                skip_props = False
            elif stripped.startswith("Storages ="):
                nums = CONFIG_META[cfg]["storages"]
                sto_str = ", ".join(f'"{n}"' for n in nums)
                out_lines.append(f"    Storages = {{{sto_str}}}")
                skip_props = False
            elif stripped.startswith("PROPERTIES"):
                skip_props = True
                continue
            elif stripped.startswith("INVARIANTS"):
                skip_props = False
                out_lines.append(line)
                out_lines.append("    SimForceEval")
            elif stripped.startswith(("CHECK_DEADLOCK", "CONSTANTS")):
                skip_props = False
                out_lines.append(line)
            elif skip_props:
                if stripped and not line[0].isspace():
                    skip_props = False
                    out_lines.append(line)
            else:
                out_lines.append(line)
        (tmp_path / f"{sim_mod}.cfg").write_text("\n".join(out_lines) + "\n")

        trace_prefix = tmp_path / "trace"
        meta_dir = tmp_path / "meta"
        tla_lib = f"{MODEL_DIR}:{PROPERTIES_DIR}:{PROOF_DIR}:{CONFIGS_DIR}:{tmp_path}"
        env = dict(os.environ, TLA_LIBRARY=tla_lib)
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
                f"{res.stdout[-2000:]}\n{res.stderr[-2000:]}"
            )
        trace_files = sorted(tmp_path.glob("trace_*"))
        if not trace_files:
            raise RuntimeError(
                f"TLC produced no trace files for {cfg}:\n{res.stdout[-2000:]}\n{res.stderr[-2000:]}"
            )
        return [tlc_sim.parse_trace_file(p) for p in trace_files]


# ---------------------------------------------------------------------------
# Rust replay driver (`uniserve_core::device_storage::DeviceStorage`)
# ---------------------------------------------------------------------------

DEVICE_STORAGE_DRIVER_RS = (
    shared_drive.RUST_JSON_PARSER
    + r"""
use std::collections::{BTreeMap, BTreeSet};
use uniserve_core::device_storage::{
    ClaimantId, DeploymentId, DeviceStorage, EpochId, GetMode, HeadId, Input, ItemId, LocationId,
    Output, ProcId, ProcIdentity, ProcLifecycle, Retainer, ScopeId, ShootState, StorageId,
    TensorAccess, TensorKey,
};
use uniserve_core::machine::{Machine, drain};

// ---------------------------------------------------------------------------
// Generic TLA+ function/tuple JSON helpers
// ---------------------------------------------------------------------------

fn tla_pairs<'a>(v: &'a JVal) -> Vec<(&'a JVal, &'a JVal)> {
    if let Some(arr) = v.try_get("$fn") {
        arr.as_arr()
            .iter()
            .map(|pair| {
                let p = pair.as_arr();
                (&p[0], &p[1])
            })
            .collect()
    } else if let JVal::Arr(items) = v {
        if items.is_empty() {
            Vec::new()
        } else {
            panic!("use tla_int_entries for non-empty sequence-encoded TLA+ function: {v:?}");
        }
    } else {
        panic!("expected $fn or empty [], got {v:?}");
    }
}

fn parse_sto_id(v: &JVal) -> StorageId {
    match v {
        JVal::Int(n) => {
            assert!(*n >= 0);
            *n as StorageId
        }
        JVal::Str(s) => s.parse::<StorageId>().expect("storage id string"),
        other => panic!("unexpected storage id {other:?}"),
    }
}

fn tla_int_entries<'a>(v: &'a JVal) -> Vec<(u64, &'a JVal)> {
    if let Some(arr) = v.try_get("$fn") {
        arr.as_arr()
            .iter()
            .map(|pair| {
                let p = pair.as_arr();
                (parse_sto_id(&p[0]), &p[1])
            })
            .collect()
    } else if let JVal::Arr(items) = v {
        items
            .iter()
            .enumerate()
            .map(|(i, item)| ((i + 1) as u64, item))
            .collect()
    } else {
        panic!("expected int-keyed TLA+ function or sequence, got {v:?}");
    }
}

fn tla_str_fn<'a>(v: &'a JVal) -> BTreeMap<String, &'a JVal> {
    let mut out = BTreeMap::new();
    for (k, val) in tla_pairs(v) {
        out.insert(k.as_str().to_owned(), val);
    }
    out
}

fn tla_str_set(v: &JVal) -> BTreeSet<String> {
    v.as_tla_set().iter().map(|x| x.as_str().to_owned()).collect()
}

fn tla_u64_set(v: &JVal) -> BTreeSet<u64> {
    v.as_tla_set().iter().map(|x| x.as_u64()).collect()
}

fn tla_id_set(v: &JVal) -> BTreeSet<(String, String)> {
    v.as_tla_set()
        .iter()
        .map(|x| {
            let a = x.as_arr();
            (a[0].as_str().to_owned(), a[1].as_str().to_owned())
        })
        .collect()
}

// ---------------------------------------------------------------------------
// Recursive parser for `format!("{m:?}")` to inspect ALL DeviceStorage fields
// without modifying `crates/core/src/device_storage.rs`.
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq, Eq)]
struct ProcSnap {
    identity: ProcIdentity,
    lifecycle: ProcLifecycle,
    epoch: EpochId,
    claim: u64,
    alive: bool,
    shoot: ShootState,
    reservations: BTreeMap<(LocationId, ItemId), u64>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct DepSnap {
    claim: u64,
    head: Option<HeadId>,
    epochs: BTreeSet<EpochId>,
    published: BTreeSet<EpochId>,
    discarded: BTreeSet<EpochId>,
    named: BTreeMap<EpochId, BTreeMap<ClaimantId, BTreeSet<ScopeId>>>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct TensorSnap {
    access: TensorAccess,
    retainers: BTreeSet<Retainer>,
    publisher: (DeploymentId, EpochId),
    writer: Option<ProcId>,
    standby: BTreeSet<ProcId>,
    storage: StorageId,
    wrote: BTreeSet<ProcId>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct StorageSnap {
    location: LocationId,
    size: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct DsSnap {
    heads: BTreeMap<HeadId, (DeploymentId, bool)>,
    deployments: BTreeMap<DeploymentId, DepSnap>,
    procs: BTreeMap<ProcId, ProcSnap>,
    tensors: BTreeMap<(TensorKey, LocationId), TensorSnap>,
    storages: BTreeMap<StorageId, StorageSnap>,
    limits: BTreeMap<(DeploymentId, LocationId, EpochId), u64>,
    lost: BTreeMap<Retainer, BTreeMap<(LocationId, ItemId), u64>>,
    weights_only: BTreeSet<(DeploymentId, EpochId)>,
    ts_reservations: BTreeMap<(LocationId, ItemId), u64>,
}

struct Dbg<'a> {
    b: &'a [u8],
    i: usize,
}

impl<'a> Dbg<'a> {
    fn new(s: &'a str) -> Self {
        Self { b: s.as_bytes(), i: 0 }
    }
    fn ws(&mut self) {
        while self.i < self.b.len() && self.b[self.i].is_ascii_whitespace() {
            self.i += 1;
        }
    }
    fn eat(&mut self, lit: &str) {
        self.ws();
        assert!(
            self.b[self.i..].starts_with(lit.as_bytes()),
            "expected {lit:?} at {:?}",
            std::str::from_utf8(&self.b[self.i..self.b.len().min(self.i + 60)]).unwrap()
        );
        self.i += lit.len();
    }
    fn try_eat(&mut self, lit: &str) -> bool {
        self.ws();
        if self.b[self.i..].starts_with(lit.as_bytes()) {
            self.i += lit.len();
            true
        } else {
            false
        }
    }
    fn u64(&mut self) -> u64 {
        self.ws();
        let start = self.i;
        while self.i < self.b.len() && self.b[self.i].is_ascii_digit() {
            self.i += 1;
        }
        std::str::from_utf8(&self.b[start..self.i])
            .unwrap()
            .parse()
            .unwrap()
    }
    fn bool(&mut self) -> bool {
        if self.try_eat("true") {
            true
        } else {
            self.eat("false");
            false
        }
    }
    fn ident(&mut self) -> String {
        self.ws();
        let start = self.i;
        while self.i < self.b.len() && (self.b[self.i].is_ascii_alphanumeric() || self.b[self.i] == b'_') {
            self.i += 1;
        }
        std::str::from_utf8(&self.b[start..self.i]).unwrap().to_owned()
    }
    fn opt_u32(&mut self) -> Option<u32> {
        if self.try_eat("None") {
            None
        } else {
            self.eat("Some(");
            let v = self.u64() as u32;
            self.eat(")");
            Some(v)
        }
    }
    fn vec_of<T>(&mut self, mut f: impl FnMut(&mut Self) -> T) -> Vec<T> {
        self.eat("[");
        let mut out = Vec::new();
        if self.try_eat("]") {
            return out;
        }
        loop {
            out.push(f(self));
            if self.try_eat(",") {
                if self.try_eat("]") {
                    return out;
                }
                continue;
            }
            self.eat("]");
            return out;
        }
    }
    fn parse_slot_map(&mut self) -> BTreeMap<(LocationId, ItemId), u64> {
        let entries = self.vec_of(|p| {
            p.eat("((");
            let loc = p.u64() as LocationId;
            p.eat(",");
            let it = p.u64() as ItemId;
            p.eat("),");
            let bytes = p.u64();
            p.eat(")");
            ((loc, it), bytes)
        });
        entries.into_iter().collect()
    }
    fn parse_dep(&mut self) -> DepSnap {
        self.eat("DeploymentState {");
        self.eat("claim:");
        let claim = self.u64();
        self.eat(", head:");
        let head = self.opt_u32();
        self.eat(", epochs:");
        let epochs: BTreeSet<EpochId> = self.vec_of(|p| p.u64()).into_iter().collect();
        self.eat(", published:");
        let published: BTreeSet<EpochId> = self.vec_of(|p| p.u64()).into_iter().collect();
        self.eat(", discarded:");
        let discarded: BTreeSet<EpochId> = self.vec_of(|p| p.u64()).into_iter().collect();
        self.eat(", named:");
        let named_vec = self.vec_of(|p| {
            p.eat("(");
            let ep = p.u64();
            p.eat(",");
            let cls = p.vec_of(|q| {
                q.eat("(");
                let cl = q.u64() as ClaimantId;
                q.eat(",");
                let scs: BTreeSet<ScopeId> = q.vec_of(|r| r.u64() as ScopeId).into_iter().collect();
                q.eat(")");
                (cl, scs)
            });
            p.eat(")");
            (ep, cls.into_iter().collect::<BTreeMap<_, _>>())
        });
        self.eat("}");
        DepSnap {
            claim,
            head,
            epochs,
            published,
            discarded,
            named: named_vec.into_iter().collect(),
        }
    }
    fn parse_proc(&mut self) -> ProcSnap {
        self.eat("ProcState {");
        self.eat("identity: ProcIdentity {");
        self.eat("deployment:");
        let deployment = self.u64() as DeploymentId;
        self.eat(", scope:");
        let scope = self.u64() as ScopeId;
        self.eat(", generation:");
        let generation = self.u64();
        self.eat("}");
        self.eat(", lifecycle:");
        let lifecycle = match self.ident().as_str() {
            "Idle" => ProcLifecycle::Idle,
            "Launched" => ProcLifecycle::Launched,
            "Connected" => ProcLifecycle::Connected,
            "Closed" => ProcLifecycle::Closed,
            other => panic!("unexpected ProcLifecycle {other:?}"),
        };
        self.eat(", epoch:");
        let epoch = self.u64();
        self.eat(", claim:");
        let claim = self.u64();
        self.eat(", alive:");
        let alive = self.bool();
        self.eat(", shoot:");
        let shoot = match self.ident().as_str() {
            "None" => ShootState::None,
            "Killing" => ShootState::Killing,
            "Done" => ShootState::Done,
            other => panic!("unexpected ShootState {other:?}"),
        };
        self.eat(", reservations:");
        let reservations = self.parse_slot_map();
        self.eat("}");
        ProcSnap {
            identity: ProcIdentity {
                deployment,
                scope,
                generation,
            },
            lifecycle,
            epoch,
            claim,
            alive,
            shoot,
            reservations,
        }
    }
    fn parse_tensor(&mut self) -> TensorSnap {
        self.eat("TensorRecord {");
        self.eat("access:");
        let access = match self.ident().as_str() {
            "Shared" => TensorAccess::Shared,
            "Private" => TensorAccess::Private,
            other => panic!("unexpected TensorAccess {other:?}"),
        };
        self.eat(", retainers:");
        let retainers: BTreeSet<Retainer> = self
            .vec_of(|p| {
                p.eat("(");
                let d = p.u64() as DeploymentId;
                p.eat(",");
                let s = p.u64() as ScopeId;
                p.eat(",");
                let e = p.u64();
                p.eat(")");
                (d, s, e)
            })
            .into_iter()
            .collect();
        self.eat(", publisher: (");
        let pub_d = self.u64() as DeploymentId;
        self.eat(",");
        let pub_e = self.u64();
        self.eat(")");
        self.eat(", writer:");
        let writer = self.opt_u32();
        self.eat(", standby:");
        let standby: BTreeSet<ProcId> = self.vec_of(|p| p.u64() as ProcId).into_iter().collect();
        self.eat(", storage:");
        let storage = self.u64();
        self.eat(", wrote:");
        let wrote: BTreeSet<ProcId> = self.vec_of(|p| p.u64() as ProcId).into_iter().collect();
        self.eat("}");
        TensorSnap {
            access,
            retainers,
            publisher: (pub_d, pub_e),
            writer,
            standby,
            storage,
            wrote,
        }
    }
    fn parse_ds(&mut self) -> DsSnap {
        self.eat("DeviceStorage {");
        self.eat("heads:");
        let heads: BTreeMap<HeadId, (DeploymentId, bool)> = self
            .vec_of(|p| {
                p.eat("(");
                let h = p.u64() as HeadId;
                p.eat(", (");
                let d = p.u64() as DeploymentId;
                p.eat(",");
                let c = p.bool();
                p.eat("))");
                (h, (d, c))
            })
            .into_iter()
            .collect();
        self.eat(", deployments:");
        let deployments: BTreeMap<DeploymentId, DepSnap> = self
            .vec_of(|p| {
                p.eat("(");
                let d = p.u64() as DeploymentId;
                p.eat(",");
                let st = p.parse_dep();
                p.eat(")");
                (d, st)
            })
            .into_iter()
            .collect();
        self.eat(", procs:");
        let procs: BTreeMap<ProcId, ProcSnap> = self
            .vec_of(|p| {
                p.eat("(");
                let pid = p.u64() as ProcId;
                p.eat(",");
                let st = p.parse_proc();
                p.eat(")");
                (pid, st)
            })
            .into_iter()
            .collect();
        self.eat(", tensors:");
        let tensors: BTreeMap<(TensorKey, LocationId), TensorSnap> = self
            .vec_of(|p| {
                p.eat("((");
                let k = p.u64();
                p.eat(",");
                let loc = p.u64() as LocationId;
                p.eat("),");
                let rec = p.parse_tensor();
                p.eat(")");
                ((k, loc), rec)
            })
            .into_iter()
            .collect();
        self.eat(", storages:");
        let storages: BTreeMap<StorageId, StorageSnap> = self
            .vec_of(|p| {
                p.eat("(");
                let sid = p.u64();
                p.eat(", StorageRecord { location:");
                let location = p.u64() as LocationId;
                p.eat(", size:");
                let size = p.u64();
                p.eat("})");
                (sid, StorageSnap { location, size })
            })
            .into_iter()
            .collect();
        self.eat(", limits:");
        let limits: BTreeMap<(DeploymentId, LocationId, EpochId), u64> = self
            .vec_of(|p| {
                p.eat("((");
                let d = p.u64() as DeploymentId;
                p.eat(",");
                let g = p.u64() as LocationId;
                p.eat(",");
                let e = p.u64();
                p.eat("),");
                let lim = p.u64();
                p.eat(")");
                ((d, g, e), lim)
            })
            .into_iter()
            .collect();
        self.eat(", lost:");
        let lost: BTreeMap<Retainer, BTreeMap<(LocationId, ItemId), u64>> = self
            .vec_of(|p| {
                p.eat("((");
                let d = p.u64() as DeploymentId;
                p.eat(",");
                let s = p.u64() as ScopeId;
                p.eat(",");
                let e = p.u64();
                p.eat("),");
                let mp = p.parse_slot_map();
                p.eat(")");
                ((d, s, e), mp)
            })
            .into_iter()
            .collect();
        self.eat(", weights_only:");
        let weights_only: BTreeSet<(DeploymentId, EpochId)> = self
            .vec_of(|p| {
                p.eat("(");
                let d = p.u64() as DeploymentId;
                p.eat(",");
                let e = p.u64();
                p.eat(")");
                (d, e)
            })
            .into_iter()
            .collect();
        self.eat(", ts_reservations:");
        let ts_reservations = self.parse_slot_map();
        DsSnap {
            heads,
            deployments,
            procs,
            tensors,
            storages,
            limits,
            lost,
            weights_only,
            ts_reservations,
        }
    }
}

fn snap_ds(m: &DeviceStorage) -> DsSnap {
    let s = format!("{m:?}");
    Dbg::new(&s).parse_ds()
}

// ---------------------------------------------------------------------------
// Transfer Server & Restart Controller state coupled with `DeviceStorage`
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq, Eq)]
struct TsCtrl {
    st: &'static str, // "down" | "up"
    conn: bool,
    alive: bool,
    starts: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct TaskCtrl {
    st: &'static str, // "free" | "run" | "lost" | "done" | "orphan"
    owner: String,
    prio: u64,
    regions: BTreeSet<(String, String)>,
    cancel: bool,
    deadline: bool,
    left: u64,
    inflight: bool,
    reaped: bool,
}

impl Default for TaskCtrl {
    fn default() -> Self {
        Self {
            st: "free",
            owner: "none".to_owned(),
            prio: 0,
            regions: BTreeSet::new(),
            cancel: false,
            deadline: false,
            left: 0,
            inflight: false,
            reaped: false,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct RsCtrl {
    st: &'static str, // "none" | "pending" | "agreed"
    n: u64,
    handed: u64,
}

struct SymTable {
    dep_to_id: BTreeMap<String, DeploymentId>,
    head_to_id: BTreeMap<String, HeadId>,
    head_dep: BTreeMap<String, DeploymentId>,
    proc_to_id: BTreeMap<String, ProcId>,
    proc_ident: BTreeMap<String, ProcIdentity>,
    scope_to_id: BTreeMap<String, ScopeId>,
    claimant_to_id: BTreeMap<String, ClaimantId>,
    key_to_id: BTreeMap<String, TensorKey>,
    key_access: BTreeMap<String, TensorAccess>,
    loc_to_id: BTreeMap<String, LocationId>,
    gpu_syms: Vec<String>,
    item_to_id: BTreeMap<String, ItemId>,
    epochs: Vec<EpochId>,
    claimants: Vec<String>,
    tasks: Vec<String>,
    chunks: u64,
}

impl SymTable {
    fn from_meta(meta: &JVal) -> Self {
        let mut dep_to_id = BTreeMap::new();
        for (i, v) in meta.get("deployments").as_arr().iter().enumerate() {
            dep_to_id.insert(v.as_str().to_owned(), (i + 1) as DeploymentId);
        }
        let mut head_to_id = BTreeMap::new();
        let mut head_dep = BTreeMap::new();
        for (i, (h, dv)) in meta.get("heads").as_tla_fn().into_iter().enumerate() {
            head_to_id.insert(h.clone(), (i + 1) as HeadId);
            head_dep.insert(h, dep_to_id[dv.as_str()]);
        }
        let mut scope_to_id = BTreeMap::new();
        for (i, v) in meta.get("scopes").as_arr().iter().enumerate() {
            scope_to_id.insert(v.as_str().to_owned(), (i + 1) as ScopeId);
        }
        let mut proc_to_id = BTreeMap::new();
        let mut proc_ident = BTreeMap::new();
        for (i, (p, pv)) in meta.get("procs").as_tla_fn().into_iter().enumerate() {
            proc_to_id.insert(p.clone(), (i + 1) as ProcId);
            proc_ident.insert(
                p,
                ProcIdentity {
                    deployment: dep_to_id[pv.get("d").as_str()],
                    scope: scope_to_id[pv.get("s").as_str()],
                    generation: pv.get("gen").as_u64(),
                },
            );
        }
        let mut claimant_to_id = BTreeMap::new();
        let mut claimants = Vec::new();
        for (i, v) in meta.get("claimants").as_arr().iter().enumerate() {
            let s = v.as_str().to_owned();
            claimant_to_id.insert(s.clone(), (i + 1) as ClaimantId);
            claimants.push(s);
        }
        let mut key_to_id = BTreeMap::new();
        let mut key_access = BTreeMap::new();
        for (i, (k, av)) in meta.get("keys").as_tla_fn().into_iter().enumerate() {
            key_to_id.insert(k.clone(), (i + 1) as TensorKey);
            let acc = match av.as_str() {
                "ro" => TensorAccess::Shared,
                "x" => TensorAccess::Private,
                other => panic!("unknown KeyAccess {other:?}"),
            };
            key_access.insert(k, acc);
        }
        let mut loc_to_id = BTreeMap::new();
        for (i, v) in meta.get("locs").as_arr().iter().enumerate() {
            loc_to_id.insert(v.as_str().to_owned(), (i + 1) as LocationId);
        }
        let gpu_syms: Vec<String> = meta
            .get("gpus")
            .as_arr()
            .iter()
            .map(|v| v.as_str().to_owned())
            .collect();
        let mut item_to_id = BTreeMap::new();
        for (i, v) in meta.get("items").as_arr().iter().enumerate() {
            item_to_id.insert(v.as_str().to_owned(), (i + 1) as ItemId);
        }
        let epochs: Vec<EpochId> = meta.get("epochs").as_arr().iter().map(|v| v.as_u64()).collect();
        let tasks: Vec<String> = meta
            .get("tasks")
            .as_arr()
            .iter()
            .map(|v| v.as_str().to_owned())
            .collect();
        let chunks = meta.get("chunks").as_u64();
        Self {
            dep_to_id,
            head_to_id,
            head_dep,
            proc_to_id,
            proc_ident,
            scope_to_id,
            claimant_to_id,
            key_to_id,
            key_access,
            loc_to_id,
            gpu_syms,
            item_to_id,
            epochs,
            claimants,
            tasks,
            chunks,
        }
    }
}

fn live_storages_tla(st: &JVal) -> BTreeSet<StorageId> {
    let mut out = BTreeSet::new();
    for (sid, sv) in tla_int_entries(st.get("sto")) {
        if sv.get("on").as_bool() {
            out.insert(sid);
        }
    }
    out
}

fn tla_usage(st: &JVal, d_sym: &str, g_sym: &str, sym: &SymTable) -> u64 {
    // 1. Storage bytes of live storages referenced by any tensor retained by `d_sym` at `g_sym`.
    let mut sto_sizes: BTreeMap<u64, (String, u64)> = BTreeMap::new();
    for (sid, sv) in tla_int_entries(st.get("sto")) {
        if sv.get("on").as_bool() {
            sto_sizes.insert(sid, (sv.get("loc").as_str().to_owned(), sv.get("size").as_u64()));
        }
    }
    let mut used_stos: BTreeSet<u64> = BTreeSet::new();
    for (_, tv) in tla_pairs(st.get("ten")) {
        if !tv.get("on").as_bool() {
            continue;
        }
        let has_dep = tv.get("ret").as_tla_set().iter().any(|r| r.as_arr()[0].as_str() == d_sym);
        if has_dep {
            let sid = parse_sto_id(tv.get("sto"));
            if let Some((loc, _)) = sto_sizes.get(&sid) {
                if loc == g_sym {
                    used_stos.insert(sid);
                }
            }
        }
    }
    let storage_bytes: u64 = used_stos.iter().map(|s| sto_sizes[s].1).sum();

    // 2. Worker + lost max reservations per (scope, epoch, item).
    let proc_map = tla_str_fn(st.get("proc"));
    let res_map = tla_str_fn(st.get("res"));
    let mut max_by_key: BTreeMap<(String, u64, String), u64> = BTreeMap::new();
    for (p_sym, pv) in &proc_map {
        if pv.get("st").as_str() != "connected" {
            continue;
        }
        let pident = sym.proc_ident[p_sym];
        if pident.deployment != sym.dep_to_id[d_sym] {
            continue;
        }
        let sc_sym = sym
            .scope_to_id
            .iter()
            .find(|(_, id)| **id == pident.scope)
            .unwrap()
            .0
            .clone();
        let ep = pv.get("e").as_u64();
        for (slot_v, bv) in tla_pairs(res_map[p_sym]) {
            let sl = slot_v.as_arr();
            if sl[0].as_str() == g_sym {
                let b = bv.as_u64();
                if b > 0 {
                    let e = max_by_key
                        .entry((sc_sym.clone(), ep, sl[1].as_str().to_owned()))
                        .or_insert(0);
                    if b > *e {
                        *e = b;
                    }
                }
            }
        }
    }
    for (ret_v, slot_fn) in tla_pairs(st.get("lost")) {
        let ra = ret_v.as_arr();
        if ra[0].as_str() != d_sym {
            continue;
        }
        let sc_sym = ra[1].as_str().to_owned();
        let ep = ra[2].as_u64();
        for (slot_v, bv) in tla_pairs(slot_fn) {
            let sl = slot_v.as_arr();
            if sl[0].as_str() == g_sym {
                let b = bv.as_u64();
                if b > 0 {
                    let e = max_by_key
                        .entry((sc_sym.clone(), ep, sl[1].as_str().to_owned()))
                        .or_insert(0);
                    if b > *e {
                        *e = b;
                    }
                }
            }
        }
    }
    let worker_bytes: u64 = max_by_key.values().sum();

    // 3. Transfer Server reservations on `g_sym`.
    let mut ts_bytes: u64 = 0;
    for (slot_v, bv) in tla_pairs(st.get("ts").get("res")) {
        let sl = slot_v.as_arr();
        if sl[0].as_str() == g_sym {
            ts_bytes += bv.as_u64();
        }
    }
    storage_bytes + worker_bytes + ts_bytes
}

fn assert_state_matches_tla(
    m: &DeviceStorage,
    ts_ctrl: &TsCtrl,
    task_ctrl: &BTreeMap<String, TaskCtrl>,
    rs_ctrl: &RsCtrl,
    st: &JVal,
    sym: &SymTable,
    ctx: &str,
) {
    m.check().unwrap_or_else(|e| panic!("{ctx}: DeviceStorage::check() failed: {e}"));
    let snap = snap_ds(m);

    // 1. Heads (`hconn`)
    for (h_sym, conn_v) in tla_str_fn(st.get("hconn")) {
        let exp_conn = conn_v.as_bool();
        let hid = sym.head_to_id[&h_sym];
        let got_conn = snap.heads.get(&hid).map_or(false, |&(_, c)| c);
        assert_eq!(got_conn, exp_conn, "{ctx}: hconn[{h_sym}] mismatch");
    }

    // 2. Deployments (`dep`: claim, head, epochs, published, discarded, named)
    for (d_sym, dv) in tla_str_fn(st.get("dep")) {
        let did = sym.dep_to_id[&d_sym];
        let exp_claim = dv.get("claim").as_u64();
        let exp_head = match dv.get("head").as_str() {
            "none" => None,
            h => Some(sym.head_to_id[h]),
        };
        let exp_epochs = tla_u64_set(dv.get("epochs"));
        let exp_pub = tla_u64_set(dv.get("pub"));
        let exp_disc = tla_u64_set(dv.get("disc"));

        // Verify public `m.deployment(did)` matches snapshot
        match m.deployment(did) {
            Some(pub_dep) => {
                let s_dep = &snap.deployments[&did];
                assert_eq!(pub_dep.claim, s_dep.claim, "{ctx}: pub dep.claim");
                assert_eq!(pub_dep.head, s_dep.head, "{ctx}: pub dep.head");
            }
            None => assert!(!snap.deployments.contains_key(&did)),
        }

        let got_dep = snap.deployments.get(&did);
        let got_claim = got_dep.map_or(0, |d| d.claim);
        let got_head = got_dep.and_then(|d| d.head);
        let got_epochs = got_dep.map_or_else(BTreeSet::new, |d| d.epochs.clone());
        let got_pub = got_dep.map_or_else(BTreeSet::new, |d| d.published.clone());
        let got_disc = got_dep.map_or_else(BTreeSet::new, |d| d.discarded.clone());
        assert_eq!(got_claim, exp_claim, "{ctx}: dep[{d_sym}].claim");
        assert_eq!(got_head, exp_head, "{ctx}: dep[{d_sym}].head");
        assert_eq!(got_epochs, exp_epochs, "{ctx}: dep[{d_sym}].epochs");
        assert_eq!(got_pub, exp_pub, "{ctx}: dep[{d_sym}].pub");
        assert_eq!(got_disc, exp_disc, "{ctx}: dep[{d_sym}].disc");

        // Compare `dep[d].named[e][cl]` across every (epoch, claimant)
        let mut tla_named: BTreeMap<EpochId, BTreeMap<ClaimantId, BTreeSet<ScopeId>>> = BTreeMap::new();
        for (ep, by_cl_v) in tla_int_entries(dv.get("named")) {
            let mut cl_map = BTreeMap::new();
            for (cl_sym, sc_set_v) in tla_str_fn(by_cl_v) {
                let cid = sym.claimant_to_id[&cl_sym];
                let scs: BTreeSet<ScopeId> = tla_str_set(sc_set_v)
                    .into_iter()
                    .map(|s| sym.scope_to_id[&s])
                    .collect();
                cl_map.insert(cid, scs);
            }
            tla_named.insert(ep, cl_map);
        }
        for &ep in &sym.epochs {
            for cl_sym in &sym.claimants {
                let cid = sym.claimant_to_id[cl_sym];
                let exp_scs = tla_named
                    .get(&ep)
                    .and_then(|m| m.get(&cid))
                    .cloned()
                    .unwrap_or_default();
                let got_scs = got_dep
                    .and_then(|d| d.named.get(&ep))
                    .and_then(|m| m.get(&cid))
                    .cloned()
                    .unwrap_or_default();
                assert_eq!(got_scs, exp_scs, "{ctx}: dep[{d_sym}].named[{ep}][{cl_sym}]");
            }
        }
    }

    // 3. Processes (`proc`, `shot`, `res`)
    let shot_map = tla_str_fn(st.get("shot"));
    let res_map = tla_str_fn(st.get("res"));
    for (p_sym, pv) in tla_str_fn(st.get("proc")) {
        let pid = sym.proc_to_id[&p_sym];
        let exp_st = pv.get("st").as_str();
        let exp_shot = match shot_map[&p_sym].as_str() {
            "none" => ShootState::None,
            "killing" => ShootState::Killing,
            "done" => ShootState::Done,
            other => panic!("unknown shot {other:?}"),
        };
        let mut exp_res: BTreeMap<(LocationId, ItemId), u64> = BTreeMap::new();
        for (slot_v, bv) in tla_pairs(res_map[&p_sym]) {
            let b = bv.as_u64();
            if b > 0 {
                let sa = slot_v.as_arr();
                exp_res.insert(
                    (sym.loc_to_id[sa[0].as_str()], sym.item_to_id[sa[1].as_str()]),
                    b,
                );
            }
        }
        if exp_st == "idle" {
            assert!(!snap.procs.contains_key(&pid), "{ctx}: idle proc {p_sym} present in Rust");
            assert!(exp_res.is_empty());
        } else {
            let gp = snap
                .procs
                .get(&pid)
                .unwrap_or_else(|| panic!("{ctx}: missing proc {p_sym} in Rust"));
            let exp_lc = match exp_st {
                "launched" => ProcLifecycle::Launched,
                "connected" => ProcLifecycle::Connected,
                "closed" => ProcLifecycle::Closed,
                other => panic!("unknown proc.st {other:?}"),
            };
            assert_eq!(gp.identity, sym.proc_ident[&p_sym], "{ctx}: proc[{p_sym}].identity");
            assert_eq!(gp.lifecycle, exp_lc, "{ctx}: proc[{p_sym}].lifecycle");
            assert_eq!(gp.epoch, pv.get("e").as_u64(), "{ctx}: proc[{p_sym}].epoch");
            assert_eq!(gp.claim, pv.get("c").as_u64(), "{ctx}: proc[{p_sym}].claim");
            assert_eq!(gp.alive, pv.get("alive").as_bool(), "{ctx}: proc[{p_sym}].alive");
            assert_eq!(gp.shoot, exp_shot, "{ctx}: shot[{p_sym}]");
            assert_eq!(gp.reservations, exp_res, "{ctx}: res[{p_sym}]");
            // S3 ReservedLive for worker reservations:
            if !gp.reservations.is_empty() {
                assert_eq!(gp.lifecycle, ProcLifecycle::Connected, "{ctx}: ReservedLive violation for {p_sym}");
            }
        }
    }

    // 4. Tensors (`ten`) via BOTH `m.tensor(k, loc)` and `snap.tensors`
    let mut exp_ten_count = 0usize;
    for (id_v, tv) in tla_pairs(st.get("ten")) {
        let ia = id_v.as_arr();
        let kid = sym.key_to_id[ia[0].as_str()];
        let lid = sym.loc_to_id[ia[1].as_str()];
        if !tv.get("on").as_bool() {
            assert!(m.tensor(kid, lid).is_none(), "{ctx}: absent tensor {:?} present in Rust", (ia[0].as_str(), ia[1].as_str()));
            continue;
        }
        exp_ten_count += 1;
        let pub_t = m
            .tensor(kid, lid)
            .unwrap_or_else(|| panic!("{ctx}: missing tensor {:?}", (ia[0].as_str(), ia[1].as_str())));
        let gt = &snap.tensors[&(kid, lid)];
        let exp_acc = match tv.get("acc").as_str() {
            "ro" => TensorAccess::Shared,
            "x" => TensorAccess::Private,
            other => panic!("unknown acc {other:?}"),
        };
        let exp_ret: BTreeSet<Retainer> = tv
            .get("ret")
            .as_tla_set()
            .iter()
            .map(|r| {
                let ra = r.as_arr();
                (
                    sym.dep_to_id[ra[0].as_str()],
                    sym.scope_to_id[ra[1].as_str()],
                    ra[2].as_u64(),
                )
            })
            .collect();
        let pub_arr = tv.get("pub").as_arr();
        let exp_pub = (sym.dep_to_id[pub_arr[0].as_str()], pub_arr[1].as_u64());
        let exp_writer = match tv.get("writer").as_str() {
            "none" => None,
            p => Some(sym.proc_to_id[p]),
        };
        let exp_standby: BTreeSet<ProcId> = tla_str_set(tv.get("standby"))
            .into_iter()
            .map(|p| sym.proc_to_id[&p])
            .collect();
        let exp_sto = parse_sto_id(tv.get("sto"));
        let exp_wrote: BTreeSet<ProcId> = tla_str_set(tv.get("wrote"))
            .into_iter()
            .map(|p| sym.proc_to_id[&p])
            .collect();

        assert_eq!(pub_t.access, exp_acc, "{ctx}: ten.access");
        assert_eq!(gt.retainers, exp_ret, "{ctx}: ten.ret");
        assert_eq!(pub_t.publisher, exp_pub, "{ctx}: ten.pub");
        assert_eq!(pub_t.writer, exp_writer, "{ctx}: ten.writer");
        assert_eq!(gt.standby, exp_standby, "{ctx}: ten.standby");
        assert_eq!(pub_t.storage, exp_sto, "{ctx}: ten.sto");
        assert_eq!(gt.wrote, exp_wrote, "{ctx}: ten.wrote");

        // S2 OneWriter: at most 1 alive process in `wrote`.
        let alive_writers = gt
            .wrote
            .iter()
            .filter(|pid| snap.procs.get(pid).is_some_and(|p| p.alive))
            .count();
        assert!(alive_writers <= 1, "{ctx}: S2 OneWriter violated (alive_writers={alive_writers})");
    }
    assert_eq!(snap.tensors.len(), exp_ten_count, "{ctx}: live tensor count");

    // 5. Storages (`sto`) via BOTH `m.storage(s)` and `snap.storages`
    let mut exp_sto_count = 0usize;
    for (sid, sv) in tla_int_entries(st.get("sto")) {
        if !sv.get("on").as_bool() {
            assert!(m.storage(sid).is_none(), "{ctx}: inactive storage {sid} present in Rust");
            continue;
        }
        exp_sto_count += 1;
        let gs = m.storage(sid).unwrap_or_else(|| panic!("{ctx}: missing storage {sid}"));
        assert_eq!(gs.location, sym.loc_to_id[sv.get("loc").as_str()], "{ctx}: sto[{sid}].loc");
        assert_eq!(gs.size, sv.get("size").as_u64(), "{ctx}: sto[{sid}].size");
    }
    assert_eq!(snap.storages.len(), exp_sto_count, "{ctx}: live storage count");

    // 6. Per-epoch `limits` + `m.limit(d, g)` + `m.usage(d, g)` + S1 `QuotaBound`
    let mut exp_limits: BTreeMap<(DeploymentId, LocationId, EpochId), u64> = BTreeMap::new();
    for (kv, lv) in tla_pairs(st.get("limits")) {
        let lim = lv.as_u64();
        if lim > 0 {
            let ka = kv.as_arr();
            exp_limits.insert(
                (sym.dep_to_id[ka[0].as_str()], sym.loc_to_id[ka[1].as_str()], ka[2].as_u64()),
                lim,
            );
        }
    }
    assert_eq!(snap.limits, exp_limits, "{ctx}: per-epoch limits mismatch");

    for (d_sym, &did) in &sym.dep_to_id {
        for g_sym in &sym.gpu_syms {
            let gid = sym.loc_to_id[g_sym];
            let exp_min_lim = exp_limits
                .iter()
                .filter(|&(&(d, g, _), _)| d == did && g == gid)
                .map(|(_, &v)| v)
                .min();
            assert_eq!(m.limit(did, gid), exp_min_lim, "{ctx}: limit({d_sym}, {g_sym})");
            let exp_u = tla_usage(st, d_sym, g_sym, sym);
            let got_u = m.usage(did, gid);
            assert_eq!(got_u, exp_u, "{ctx}: usage({d_sym}, {g_sym})");
            if let Some(lim) = exp_min_lim {
                assert!(got_u <= lim, "{ctx}: S1 QuotaBound violated ({got_u} > {lim})");
            }
        }
    }

    // 7. Lost reservations (`lost`)
    let mut exp_lost: BTreeMap<Retainer, BTreeMap<(LocationId, ItemId), u64>> = BTreeMap::new();
    for (ret_v, slot_fn) in tla_pairs(st.get("lost")) {
        let ra = ret_v.as_arr();
        let ret = (sym.dep_to_id[ra[0].as_str()], sym.scope_to_id[ra[1].as_str()], ra[2].as_u64());
        let mut inner = BTreeMap::new();
        for (slot_v, bv) in tla_pairs(slot_fn) {
            let b = bv.as_u64();
            if b > 0 {
                let sa = slot_v.as_arr();
                inner.insert(
                    (sym.loc_to_id[sa[0].as_str()], sym.item_to_id[sa[1].as_str()]),
                    b,
                );
            }
        }
        if !inner.is_empty() {
            exp_lost.insert(ret, inner);
        }
    }
    assert_eq!(snap.lost, exp_lost, "{ctx}: lost reservations mismatch");

    // 8. `weights_only` (`wonly`)
    let exp_wonly: BTreeSet<(DeploymentId, EpochId)> = st
        .get("wonly")
        .as_tla_set()
        .iter()
        .map(|v| {
            let a = v.as_arr();
            (sym.dep_to_id[a[0].as_str()], a[1].as_u64())
        })
        .collect();
    assert_eq!(snap.weights_only, exp_wonly, "{ctx}: weights_only mismatch");

    // 9. Transfer Server state & reservations (`ts`) + S3 `ReservedLive`
    let ts_v = st.get("ts");
    assert_eq!(ts_ctrl.st, ts_v.get("st").as_str(), "{ctx}: ts.st");
    assert_eq!(ts_ctrl.conn, ts_v.get("conn").as_bool(), "{ctx}: ts.conn");
    assert_eq!(ts_ctrl.alive, ts_v.get("alive").as_bool(), "{ctx}: ts.alive");
    assert_eq!(ts_ctrl.starts, ts_v.get("starts").as_u64(), "{ctx}: ts.starts");
    let mut exp_ts_res: BTreeMap<(LocationId, ItemId), u64> = BTreeMap::new();
    for (slot_v, bv) in tla_pairs(ts_v.get("res")) {
        let b = bv.as_u64();
        if b > 0 {
            let sa = slot_v.as_arr();
            exp_ts_res.insert(
                (sym.loc_to_id[sa[0].as_str()], sym.item_to_id[sa[1].as_str()]),
                b,
            );
        }
    }
    assert_eq!(snap.ts_reservations, exp_ts_res, "{ctx}: ts.res mismatch");
    if !snap.ts_reservations.is_empty() {
        assert!(ts_ctrl.conn, "{ctx}: S3 ReservedLive violated (ts_res non-empty while !ts.conn)");
    }

    // 10. Tasks (`task`) + S4 `TaskEnd`
    if !sym.tasks.is_empty() {
        let tla_tasks = tla_str_fn(st.get("task"));
        for t_sym in &sym.tasks {
            let tv = tla_tasks[t_sym];
            let gt = &task_ctrl[t_sym];
            assert_eq!(gt.st, tv.get("st").as_str(), "{ctx}: task[{t_sym}].st");
            assert_eq!(gt.owner, tv.get("owner").as_str(), "{ctx}: task[{t_sym}].owner");
            assert_eq!(gt.prio, tv.get("prio").as_u64(), "{ctx}: task[{t_sym}].prio");
            assert_eq!(gt.regions, tla_id_set(tv.get("regions")), "{ctx}: task[{t_sym}].regions");
            assert_eq!(gt.cancel, tv.get("cancel").as_bool(), "{ctx}: task[{t_sym}].cancel");
            assert_eq!(gt.deadline, tv.get("deadline").as_bool(), "{ctx}: task[{t_sym}].deadline");
            assert_eq!(gt.left, tv.get("left").as_u64(), "{ctx}: task[{t_sym}].left");
            assert_eq!(gt.inflight, tv.get("inflight").as_bool(), "{ctx}: task[{t_sym}].inflight");
            assert_eq!(gt.reaped, tv.get("reaped").as_bool(), "{ctx}: task[{t_sym}].reaped");
            if gt.st == "done" {
                assert!(!gt.inflight, "{ctx}: S4 TaskEnd violated for {t_sym}");
            }
        }
    }

    // 11. Restart state (`rs`)
    let rs_v = st.get("rs");
    assert_eq!(rs_ctrl.st, rs_v.get("st").as_str(), "{ctx}: rs.st");
    assert_eq!(rs_ctrl.n, rs_v.get("n").as_u64(), "{ctx}: rs.n");
    assert_eq!(rs_ctrl.handed, rs_v.get("handed").as_u64(), "{ctx}: rs.handed");
}

fn main() {
    let path = std::env::args().nth(1).expect("JSON path");
    let raw = std::fs::read_to_string(&path).expect("read JSON");
    let root = JParser::new(&raw).parse();
    let cfg_name = root.get("config").as_str();
    let sym = SymTable::from_meta(root.get("meta"));
    let traces = root.get("traces").as_arr();

    let mut total_steps = 0usize;
    let mut actions_seen: BTreeSet<String> = BTreeSet::new();

    for (ti, tr) in traces.iter().enumerate() {
        let steps = tr.as_arr();
        let gpu_ids: Vec<LocationId> = sym.gpu_syms.iter().map(|g| sym.loc_to_id[g]).collect();
        let mut m = DeviceStorage::new(gpu_ids);
        let mut ts_ctrl = TsCtrl {
            st: "down",
            conn: false,
            alive: false,
            starts: 0,
        };
        let mut task_ctrl: BTreeMap<String, TaskCtrl> = sym
            .tasks
            .iter()
            .map(|t| (t.clone(), TaskCtrl::default()))
            .collect();
        let mut rs_ctrl = RsCtrl {
            st: "none",
            n: 0,
            handed: 0,
        };
        let mut proc_launch_order: Vec<ProcId> = Vec::new();

        assert_state_matches_tla(
            &m,
            &ts_ctrl,
            &task_ctrl,
            &rs_ctrl,
            steps[0].get("state"),
            &sym,
            &format!("{cfg_name} trace#{ti} Init"),
        );

        for si in 1..steps.len() {
            let step = &steps[si];
            let prev_st = steps[si - 1].get("state");
            let post_st = step.get("state");
            let act = step.get("action").as_str();
            let args = step.get("args").as_arr();
            let ctx = format!("{cfg_name} trace#{ti} step#{si} {act}");
            actions_seen.insert(act.to_owned());
            total_steps += 1;

            let prev_stos = live_storages_tla(prev_st);
            let post_stos = live_storages_tla(post_st);
            let released_stos: Vec<StorageId> = prev_stos.difference(&post_stos).copied().collect();

            let pre_snap = snap_ds(&m);
            let expected_out: Vec<Output> = match act {
                "SimHeadConnect" => {
                    let h_sym = args[0].as_str();
                    m.take(Input::HeadConnect {
                        head: sym.head_to_id[h_sym],
                        deployment: sym.head_dep[h_sym],
                    });
                    vec![]
                }
                "SimHeadDisconnect" => {
                    let h_sym = args[0].as_str();
                    m.take(Input::HeadDisconnect {
                        head: sym.head_to_id[h_sym],
                    });
                    for tk in task_ctrl.values_mut() {
                        if tk.owner == h_sym && matches!(tk.st, "run" | "lost") {
                            tk.cancel = true;
                        }
                    }
                    vec![]
                }
                "SimClaimWait" => {
                    let h_sym = args[0].as_str();
                    let head = sym.head_to_id[h_sym];
                    let did = sym.head_dep[h_sym];
                    // Compute expected victims in `self.procs` insertion order (`proc_launch_order`).
                    let dep_claim = pre_snap.deployments.get(&did).map_or(0, |d| d.claim);
                    let mut holders: BTreeSet<ProcId> = BTreeSet::new();
                    for t in pre_snap.tensors.values() {
                        if let Some(w) = t.writer {
                            holders.insert(w);
                        }
                        for &sb in &t.standby {
                            holders.insert(sb);
                        }
                    }
                    let mut exp_victims: Vec<ProcId> = Vec::new();
                    for &pid in &proc_launch_order {
                        let p = &pre_snap.procs[&pid];
                        if p.shoot != ShootState::Done && p.identity.deployment == did {
                            let conn = p.lifecycle == ProcLifecycle::Connected;
                            let stale_h = holders.contains(&pid) && (p.claim != dep_claim || dep_claim == 0);
                            if conn || stale_h {
                                exp_victims.push(pid);
                            }
                        }
                    }
                    m.take(Input::Claim {
                        head,
                        claimant: sym.claimant_to_id[&sym.claimants[0]],
                        scopes: BTreeSet::new(),
                        epoch: sym.epochs[0],
                        retire: BTreeSet::new(),
                    });
                    vec![Output::ShootDown {
                        victims: exp_victims,
                    }]
                }
                "SimClaim" => {
                    let h_sym = args[0].as_str();
                    let cl_sym = args[1].as_str();
                    let scopes: BTreeSet<ScopeId> = tla_str_set(&args[2])
                        .into_iter()
                        .map(|s| sym.scope_to_id[&s])
                        .collect();
                    let epoch = args[3].as_u64();
                    let retire = tla_u64_set(&args[4]);
                    let did = sym.head_dep[h_sym];
                    let d_sym = sym
                        .dep_to_id
                        .iter()
                        .find(|(_, id)| **id == did)
                        .unwrap()
                        .0
                        .as_str();
                    let post_claim = tla_str_fn(post_st.get("dep"))[d_sym].get("claim").as_u64();
                    m.take(Input::Claim {
                        head: sym.head_to_id[h_sym],
                        claimant: sym.claimant_to_id[cl_sym],
                        scopes,
                        epoch,
                        retire,
                    });
                    let mut outs = Vec::new();
                    if !released_stos.is_empty() {
                        outs.push(Output::ReleasedStorages {
                            storages: released_stos.clone(),
                        });
                    }
                    outs.push(Output::Claimed {
                        deployment: did,
                        claim: post_claim,
                    });
                    outs
                }
                "SimUnclaim" => {
                    let h_sym = args[0].as_str();
                    let epoch = args[1].as_u64();
                    let scopes: BTreeSet<ScopeId> = tla_str_set(&args[2])
                        .into_iter()
                        .map(|s| sym.scope_to_id[&s])
                        .collect();
                    m.take(Input::Unclaim {
                        head: sym.head_to_id[h_sym],
                        epoch,
                        scopes,
                    });
                    let mut outs = Vec::new();
                    if !released_stos.is_empty() {
                        outs.push(Output::ReleasedStorages {
                            storages: released_stos.clone(),
                        });
                    }
                    outs.push(Output::Admitted);
                    outs
                }
                "SimPublish" => {
                    let h_sym = args[0].as_str();
                    let epochs = tla_u64_set(&args[1]);
                    m.take(Input::Publish {
                        head: sym.head_to_id[h_sym],
                        epochs,
                    });
                    vec![Output::Admitted]
                }
                "SimKeepWeights" => {
                    let h_sym = args[0].as_str();
                    let epochs = tla_u64_set(&args[1]);
                    m.take(Input::KeepWeights {
                        head: sym.head_to_id[h_sym],
                        epochs,
                        keep_exclusive: BTreeSet::new(),
                    });
                    let mut outs = Vec::new();
                    if !released_stos.is_empty() {
                        outs.push(Output::ReleasedStorages {
                            storages: released_stos.clone(),
                        });
                    }
                    outs.push(Output::Admitted);
                    outs
                }
                "SimLaunch" => {
                    let p_sym = args[0].as_str();
                    let pid = sym.proc_to_id[p_sym];
                    let epoch = args[1].as_u64();
                    let claim = args[2].as_u64();
                    proc_launch_order.push(pid);
                    m.take(Input::LaunchProc {
                        proc_id: pid,
                        identity: sym.proc_ident[p_sym],
                        epoch,
                        claim,
                    });
                    vec![]
                }
                "SimConnect" => {
                    let pid = sym.proc_to_id[args[0].as_str()];
                    m.take(Input::ConnectProc { proc_id: pid });
                    vec![]
                }
                "SimDie" | "SimKill" => {
                    let pid = sym.proc_to_id[args[0].as_str()];
                    m.take(Input::ProcDied { proc_id: pid });
                    vec![]
                }
                "SimDisconnect" => {
                    let p_sym = args[0].as_str();
                    let pid = sym.proc_to_id[p_sym];
                    m.take(Input::DisconnectProc { proc_id: pid });
                    for tk in task_ctrl.values_mut() {
                        if tk.owner == p_sym && matches!(tk.st, "run" | "lost") {
                            tk.cancel = true;
                        }
                    }
                    vec![]
                }
                "SimShootDone" => {
                    let pid = sym.proc_to_id[args[0].as_str()];
                    m.take(Input::ShootDone { proc_id: pid });
                    vec![]
                }
                "SimGetWait" => {
                    let p_sym = args[0].as_str();
                    let pid = sym.proc_to_id[p_sym];
                    let keys: Vec<(TensorKey, LocationId)> = tla_id_set(&args[1])
                        .into_iter()
                        .map(|(k, l)| (sym.key_to_id[&k], sym.loc_to_id[&l]))
                        .collect();
                    let mut exp_victims: Vec<ProcId> = Vec::new();
                    for &(k, loc) in &keys {
                        if let Some(t) = pre_snap.tensors.get(&(k, loc)) {
                            if t.access == TensorAccess::Private {
                                if let Some(w) = t.writer {
                                    let w_done = pre_snap
                                        .procs
                                        .get(&w)
                                        .is_some_and(|wp| wp.shoot == ShootState::Done);
                                    if w != pid && !w_done && !exp_victims.contains(&w) {
                                        exp_victims.push(w);
                                    }
                                }
                            }
                        }
                    }
                    m.take(Input::Get {
                        proc_id: pid,
                        keys,
                        mode: GetMode::Write,
                    });
                    vec![Output::ShootDown {
                        victims: exp_victims,
                    }]
                }
                "SimGet" => {
                    let pid = sym.proc_to_id[args[0].as_str()];
                    let keys: Vec<(TensorKey, LocationId)> = tla_id_set(&args[1])
                        .into_iter()
                        .map(|(k, l)| (sym.key_to_id[&k], sym.loc_to_id[&l]))
                        .collect();
                    let mode = match args[2].as_str() {
                        "read" => GetMode::Read,
                        "write" => GetMode::Write,
                        "standby" => GetMode::Standby,
                        other => panic!("unknown Get mode {other:?}"),
                    };
                    m.take(Input::Get {
                        proc_id: pid,
                        keys,
                        mode,
                    });
                    vec![Output::Admitted]
                }
                "SimPut" => {
                    let pid = sym.proc_to_id[args[0].as_str()];
                    let k_sym = args[1].as_str();
                    let storage = parse_sto_id(&args[2]);
                    let l_sym = args[3].as_str();
                    let size = args[4].as_u64();
                    m.take(Input::Put {
                        proc_id: pid,
                        key: sym.key_to_id[k_sym],
                        access: sym.key_access[k_sym],
                        storage,
                        location: sym.loc_to_id[l_sym],
                        size,
                    });
                    let mut outs = Vec::new();
                    if !released_stos.is_empty() {
                        outs.push(Output::ReleasedStorages {
                            storages: released_stos.clone(),
                        });
                    }
                    outs.push(Output::Admitted);
                    outs
                }
                "SimPromoteWait" => {
                    let pid = sym.proc_to_id[args[0].as_str()];
                    let id_arr = args[1].as_arr();
                    let kid = sym.key_to_id[id_arr[0].as_str()];
                    let lid = sym.loc_to_id[id_arr[1].as_str()];
                    let w = pre_snap.tensors[&(kid, lid)].writer.expect("promote victim");
                    m.take(Input::Promote {
                        proc_id: pid,
                        key: kid,
                        location: lid,
                    });
                    vec![Output::ShootDown { victims: vec![w] }]
                }
                "SimPromote" => {
                    let pid = sym.proc_to_id[args[0].as_str()];
                    let id_arr = args[1].as_arr();
                    m.take(Input::Promote {
                        proc_id: pid,
                        key: sym.key_to_id[id_arr[0].as_str()],
                        location: sym.loc_to_id[id_arr[1].as_str()],
                    });
                    vec![Output::Admitted]
                }
                "SimReleaseWrite" => {
                    let pid = sym.proc_to_id[args[0].as_str()];
                    let kid = sym.key_to_id[args[1].as_str()];
                    m.take(Input::ReleaseWrite {
                        proc_id: pid,
                        keys: BTreeSet::from([kid]),
                    });
                    vec![]
                }
                "SimReserve" => {
                    let pid = sym.proc_to_id[args[0].as_str()];
                    let gid = sym.loc_to_id[args[1].as_str()];
                    let lim = args[2].as_u64();
                    let it = sym.item_to_id[args[3].as_str()];
                    let b = args[4].as_u64();
                    m.take(Input::Reserve {
                        proc_id: pid,
                        gpu: gid,
                        limit: if lim == 0 { None } else { Some(lim) },
                        items: BTreeMap::from([(it, b)]),
                    });
                    vec![Output::Admitted]
                }
                "SimTsReserve" => {
                    let gid = sym.loc_to_id[args[0].as_str()];
                    let it = sym.item_to_id[args[1].as_str()];
                    let b = args[2].as_u64();
                    m.take(Input::TransferServerReserve {
                        gpu: gid,
                        items: BTreeMap::from([(it, b)]),
                    });
                    vec![Output::Admitted]
                }
                "SimTsStart" => {
                    assert_eq!(ts_ctrl.st, "down");
                    assert!(!ts_ctrl.conn);
                    ts_ctrl.st = "up";
                    ts_ctrl.conn = true;
                    ts_ctrl.alive = true;
                    ts_ctrl.starts += 1;
                    vec![]
                }
                "SimTsDie" => {
                    assert!(ts_ctrl.alive);
                    ts_ctrl.alive = false;
                    for tk in task_ctrl.values_mut() {
                        tk.inflight = false;
                    }
                    vec![]
                }
                "SimTsClose" => {
                    assert!(ts_ctrl.conn);
                    let was_down = ts_ctrl.st == "down";
                    ts_ctrl.conn = false;
                    for tk in task_ctrl.values_mut() {
                        if tk.st == "run" {
                            tk.st = "lost";
                            tk.reaped = was_down;
                        }
                    }
                    m.take(Input::TransferServerReset);
                    vec![]
                }
                "SimTsReap" => {
                    assert_eq!(ts_ctrl.st, "up");
                    assert!(!ts_ctrl.alive);
                    ts_ctrl.st = "down";
                    for tk in task_ctrl.values_mut() {
                        if tk.st == "lost" {
                            tk.st = "done";
                        }
                    }
                    vec![]
                }
                "SimTsSettle" => {
                    for tk in task_ctrl.values_mut() {
                        if tk.st == "lost" && tk.reaped {
                            tk.st = "done";
                        }
                    }
                    vec![]
                }
                "SimSubmit" => {
                    let p_sym = args[0].as_str();
                    let pid = sym.proc_to_id[p_sym];
                    let t_sym = args[1].as_str();
                    let src_a = args[2].as_arr();
                    let dst_a = args[3].as_arr();
                    let prio = args[4].as_u64();
                    let dl = args[5].as_bool();
                    // Verify admission against real `DeviceStorage` state!
                    let p_snap = &pre_snap.procs[&pid];
                    assert_eq!(p_snap.lifecycle, ProcLifecycle::Connected, "{ctx}: submit proc connected");
                    let dep_claim = pre_snap
                        .deployments
                        .get(&p_snap.identity.deployment)
                        .map_or(0, |d| d.claim);
                    assert!(p_snap.claim > 0 && p_snap.claim == dep_claim, "{ctx}: S2 submit requires current claim");
                    let src_t = m
                        .tensor(sym.key_to_id[src_a[0].as_str()], sym.loc_to_id[src_a[1].as_str()])
                        .expect("submit src tensor");
                    let dst_t = m
                        .tensor(sym.key_to_id[dst_a[0].as_str()], sym.loc_to_id[dst_a[1].as_str()])
                        .expect("submit dst tensor");
                    assert!(
                        src_t.retainers.iter().any(|r| r.0 == p_snap.identity.deployment),
                        "{ctx}: submit src not retained by deployment"
                    );
                    assert!(
                        dst_t.retainers.iter().any(|r| r.0 == p_snap.identity.deployment),
                        "{ctx}: submit dst not retained by deployment"
                    );
                    assert_eq!(dst_t.access, TensorAccess::Private, "{ctx}: submit dst must be exclusive");
                    assert!(ts_ctrl.conn, "{ctx}: submit requires TS connected");
                    let tk = task_ctrl.get_mut(t_sym).unwrap();
                    assert_eq!(tk.st, "free");
                    let mut regions = BTreeSet::new();
                    regions.insert((src_a[0].as_str().to_owned(), src_a[1].as_str().to_owned()));
                    regions.insert((dst_a[0].as_str().to_owned(), dst_a[1].as_str().to_owned()));
                    *tk = TaskCtrl {
                        st: "run",
                        owner: p_sym.to_owned(),
                        prio,
                        regions,
                        cancel: false,
                        deadline: dl,
                        left: sym.chunks,
                        inflight: false,
                        reaped: false,
                    };
                    vec![]
                }
                "SimCancel" => {
                    let p_sym = args[0].as_str();
                    let pid = sym.proc_to_id[p_sym];
                    let t_sym = args[1].as_str();
                    let p_snap = &pre_snap.procs[&pid];
                    assert_eq!(p_snap.lifecycle, ProcLifecycle::Connected);
                    let dep_claim = pre_snap
                        .deployments
                        .get(&p_snap.identity.deployment)
                        .map_or(0, |d| d.claim);
                    assert!(p_snap.claim > 0 && p_snap.claim == dep_claim);
                    let tk = task_ctrl.get_mut(t_sym).unwrap();
                    assert!(matches!(tk.st, "run" | "lost") && !tk.cancel);
                    tk.cancel = true;
                    vec![]
                }
                "SimExpire" => {
                    let t_sym = args[0].as_str();
                    let tk = task_ctrl.get_mut(t_sym).unwrap();
                    assert!(tk.st == "run" && tk.deadline && !tk.cancel);
                    tk.cancel = true;
                    vec![]
                }
                "SimStartChunk" => {
                    let t_sym = args[0].as_str();
                    assert!(ts_ctrl.alive);
                    // S6 PriorityOrder: `t_sym` must have highest priority among all queued tasks.
                    let t_prio = task_ctrl[t_sym].prio;
                    for (u_sym, u) in &task_ctrl {
                        let copying = u.st == "run" || (u.st == "lost" && !u.reaped);
                        let queued = copying && !u.cancel && u.left > 0;
                        if queued {
                            assert!(
                                u.prio <= t_prio,
                                "{ctx}: S6 PriorityOrder violated ({u_sym} prio {} > {t_sym} prio {t_prio})",
                                u.prio
                            );
                        }
                    }
                    let tk = task_ctrl.get_mut(t_sym).unwrap();
                    assert!(!tk.inflight && tk.left > 0);
                    tk.inflight = true;
                    vec![]
                }
                "SimEndChunk" => {
                    let t_sym = args[0].as_str();
                    assert!(ts_ctrl.alive);
                    let tk = task_ctrl.get_mut(t_sym).unwrap();
                    assert!(tk.inflight && tk.left > 0);
                    tk.inflight = false;
                    tk.left -= 1;
                    vec![]
                }
                "SimTsReport" => {
                    let t_sym = args[0].as_str();
                    assert!(ts_ctrl.conn && ts_ctrl.alive);
                    let tk = task_ctrl.get_mut(t_sym).unwrap();
                    assert!(tk.st == "run" && !tk.inflight);
                    tk.st = "done";
                    vec![]
                }
                "SimBeginRestart" => {
                    assert_eq!(rs_ctrl.st, "none");
                    rs_ctrl.st = "pending";
                    vec![]
                }
                "SimAgree" => {
                    assert_eq!(rs_ctrl.st, "pending");
                    rs_ctrl.st = "agreed";
                    vec![]
                }
                "SimGiveUp" => {
                    assert!(matches!(rs_ctrl.st, "pending" | "agreed"));
                    rs_ctrl.st = "none";
                    rs_ctrl.n += 1;
                    vec![]
                }
                "SimHandover" => {
                    assert_eq!(rs_ctrl.st, "agreed");
                    // Quiet check against real `DeviceStorage` + tasks:
                    for p in pre_snap.procs.values() {
                        assert_ne!(p.shoot, ShootState::Killing, "{ctx}: handover during shootdown");
                    }
                    for tk in task_ctrl.values() {
                        assert!(matches!(tk.st, "free" | "done"), "{ctx}: handover while task busy");
                    }
                    m.take(Input::TransferServerReset);
                    ts_ctrl.st = "down";
                    ts_ctrl.conn = false;
                    ts_ctrl.alive = false;
                    rs_ctrl.st = "none";
                    rs_ctrl.n += 1;
                    rs_ctrl.handed += 1;
                    // S3 HandsOver: every carried field in `DeviceStorage` must be IDENTICAL!
                    let post_snap = snap_ds(&m);
                    assert_eq!(post_snap.heads, pre_snap.heads, "{ctx}: S3 HandsOver heads");
                    assert_eq!(post_snap.deployments, pre_snap.deployments, "{ctx}: S3 HandsOver deployments");
                    assert_eq!(post_snap.procs, pre_snap.procs, "{ctx}: S3 HandsOver procs");
                    assert_eq!(post_snap.tensors, pre_snap.tensors, "{ctx}: S3 HandsOver tensors");
                    assert_eq!(post_snap.storages, pre_snap.storages, "{ctx}: S3 HandsOver storages");
                    assert_eq!(post_snap.limits, pre_snap.limits, "{ctx}: S3 HandsOver limits");
                    assert_eq!(post_snap.lost, pre_snap.lost, "{ctx}: S3 HandsOver lost");
                    assert_eq!(post_snap.weights_only, pre_snap.weights_only, "{ctx}: S3 HandsOver weights_only");
                    assert!(post_snap.ts_reservations.is_empty(), "{ctx}: S3 ReservedLive after Handover");
                    vec![]
                }
                other => panic!("{ctx}: unhandled DeviceStorage action {other:?}"),
            };

            let got_out = drain(&mut m);
            assert_eq!(got_out, expected_out, "{ctx}: item-for-item Output mismatch");

            // Check S5 `RetiredStep` across the transition:
            let post_snap = snap_ds(&m);
            for (&did, pre_dep) in &pre_snap.deployments {
                let post_dep = &post_snap.deployments[&did];
                for &ep in &pre_dep.epochs {
                    if !post_dep.epochs.contains(&ep)
                        && (post_dep.claim == pre_dep.claim || !pre_dep.published.contains(&ep))
                    {
                        for t in post_snap.tensors.values() {
                            for &(rd, _, re) in &t.retainers {
                                assert!(
                                    !(rd == did && re == ep),
                                    "{ctx}: S5 Retired violated (retired epoch {ep} still retains tensor)"
                                );
                            }
                        }
                    }
                }
            }

            assert_state_matches_tla(&m, &ts_ctrl, &task_ctrl, &rs_ctrl, post_st, &sym, &ctx);
        }
    }

    println!(
        "ok    tlc->rust device-storage {cfg_name}: {} traces, {} steps, {} actions ({}), 0 mismatches",
        traces.len(),
        total_steps,
        actions_seen.len(),
        actions_seen.into_iter().collect::<Vec<_>>().join(",")
    );
}
"""
)


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Bidirectional TLC -> Rust cross-check for DeviceStorage across all 5 configs."
    )
    ap.add_argument("configs", nargs="*", help="Subset of configs (default: all 5)")
    ap.add_argument("--num", type=int, default=100, help="Traces per config (default: 100)")
    ap.add_argument("--depth", type=int, default=60, help="Depth per trace (default: 60)")
    ap.add_argument("--seed", type=int, default=12345, help="Deterministic TLC seed")
    ap.add_argument("--deps-dir", type=Path, default=None)
    args = ap.parse_args()

    selected = tuple(args.configs) if args.configs else ALL_CONFIGS
    for cfg in selected:
        if cfg not in CONFIG_META:
            print(f"unknown config {cfg!r}; expected one of {', '.join(ALL_CONFIGS)}", file=sys.stderr)
            return 2

    deps_tuple = shared_hazards.find_compatible_verus_deps(args.deps_dir)
    spec = shared_drive.ReplaySpec(
        name="device-storage",
        model_dir="tools/verification/device-storage",
        configs=tuple((cfg, args.num, args.depth) for cfg in selected),
        core_modules=CORE_MODULES,
        core_dirs=(),
        driver_rs=DEVICE_STORAGE_DRIVER_RS,
    )

    with tempfile.TemporaryDirectory(prefix="tlc-drive-device-storage-") as tmp:
        tmp_path = Path(tmp)
        drv_bin = shared_drive.compile_driver(spec, deps_tuple, tmp_path)

        # Simulate all selected configs concurrently (each is an independent TLC process).
        sim_results: dict[str, list[list[dict[str, Any]]]] = {}
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(selected)) as pool:
            futs = {
                pool.submit(simulate_config, cfg, args.num, args.depth, args.seed + idx): cfg
                for idx, cfg in enumerate(selected)
            }
            for fut in concurrent.futures.as_completed(futs):
                cfg = futs[fut]
                sim_results[cfg] = fut.result()

        rc = 0
        for cfg in selected:
            sim_json = tmp_path / f"{cfg}.json"
            sim_json.write_text(
                json.dumps(
                    {
                        "config": cfg,
                        "meta": CONFIG_META[cfg],
                        "traces": sim_results[cfg],
                    }
                )
            )
            res = subprocess.run([str(drv_bin), str(sim_json)], capture_output=True, text=True)
            if res.stdout.strip():
                print(res.stdout.strip())
            if res.returncode != 0:
                print(
                    f"FAIL  tlc->rust device-storage {cfg}:\n{res.stderr}",
                    file=sys.stderr,
                )
                rc = 1
        return rc


if __name__ == "__main__":
    raise SystemExit(main())
