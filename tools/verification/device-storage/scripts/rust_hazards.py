#!/usr/bin/env python3
# ruff: noqa: E501
"""Rust-side hazard checks of `DeviceStorage` (`core/src/device_storage/`).

Every hazard `suite.sh` switches on in the model is reproduced in a temporary copy of the
shipped machine by changing the guard the design puts against it, found verbatim in the
shipped source, and the run shows the property of `properties/StorageSafety.tla` the
change breaks. The workspace is never modified.

  Thirteen hazards of the machine itself: a harness (`HARNESS_RS`) drives the machine
  through its public API only, as a backend does: it answers each output by consuming it
  (`Allocate::done`, `Move::done`, ...), records the size its allocator made each storage,
  and after every input checks on the machine's images the properties
  `StorageSafety.tla` states: of steps, `Scoped` and `SessionScoped` (S2) and `Retired`
  (S5); of states, `QuotaBound` (S1, every storage counted at the size its allocator made
  it), `OneWriter` (S2), `ReservedLive` (S3) and `Layout`'s `WithinStorage`,
  `OwnStorage`, `ExclusiveAlone` and `StorageHeld` (S8). It prints
  `VIOLATED:<property>` at the first property that fails. Each hazard has a scenario: the
  unchanged machine runs every scenario with no property violated; the changed machine
  runs its hazard's scenario and must violate the property `suite.sh` states for it.
    - `ShrinkingLimit`       -> `QuotaBound`    (a stated limit below the usage)
    - `NoAdmission`          -> `QuotaBound`    (an allocation without admission)
    - `StatedAdmission`      -> `QuotaBound`    (an observed size without admission)
    - `UnadmittedReplace`    -> `QuotaBound`    (a replacing put into storage the quota
                                                 counts only at the size asked)
    - `StaleAccess`          -> `Scoped`        (a process of no current claim reserves)
    - `ForeignRead`          -> `Scoped`        (a process reads another deployment's copy)
    - `TrialVisible`         -> `Scoped`        (an epoch maps another epoch's trial copy)
    - `UnheldEpoch`          -> `Scoped`        (a process of an unheld epoch puts)
    - `BlindPromote`         -> `Scoped`        (a standby promoted to a copy it no longer
                                                 sees)
    - `UnfencedWriter`       -> `OneWriter`     (a write taken without fencing the writer)
    - `KeptChildReservation` -> `ReservedLive`  (the Transfer Server's reservations
                                                 outlive it)
    - `ForeignMerge`         -> `OwnStorage`    (a relocation merges into another
                                                 deployment's copy)
    - `UnclaimedSession`     -> `SessionScoped` (a session opens without the claim)

  Three hazards of the Transfer Server's tasks and of the restart in place, which the
  server carries out (`backends/storage-server/src/`) and the machine states in its spec
  (`spec_ts_report`, `spec_start_chunk`, `spec_handover`): each guard is changed in a
  copy of `spec.rs`, and Verus must reject `lemma_step_misc_preserves`, which proves the
  property of every such step, while the unchanged copy verifies; the server's guard is
  checked verbatim in `backends/storage-server/src/`.
    - `EarlyEnd`      -> `TaskEnd`       (a task reported ended with a chunk in flight)
    - `PriorityBlind` -> `PriorityOrder` (a chunk of any task taken, whatever its
                                          priority)
    - `BusyHandover`  -> `TaskFinality`  (a handover while a task runs, which no one ends)

Compiles `core/src/` modules `collections`, `machine`, `sha256`, `key` and
`device_storage` with `rustc --edition=2024 -C panic=abort` against the cached
`vstd`/`verus_builtin`/`verus_builtin_macros` rlibs, without the `verification` feature.

Usage:
    rust_hazards.py [--deps-dir DIR] [--workers N]
"""

from __future__ import annotations

import argparse
import concurrent.futures
import dataclasses
import importlib.util
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
MODEL_DIR = HERE.parent
VERIF_DIR = MODEL_DIR.parent
REPO = VERIF_DIR.parents[1]


def _load_module(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


sys.path.insert(0, str(VERIF_DIR))
shared_hazards = _load_module("_ds_haz_shared", VERIF_DIR / "rust_hazards.py")
tool_paths = _load_module("_ds_haz_tool_paths", VERIF_DIR / "tool_paths.py")

CORE_MODULES = ("collections", "machine", "sha256", "key")
CORE_MODEL = shared_hazards.ModelSpec(
    name="device-storage",
    core_modules=CORE_MODULES,
    core_dirs=("device_storage",),
    harness_rs="",
    hazards=(),
)

# The server's guards of the three Transfer Server and restart hazards, checked verbatim
# in `backends/storage-server/src/` so that a change to them is seen.
SERVER_SIBLING_GUARDS: tuple[tuple[str, str, str], ...] = (
    (
        "EarlyEnd_mark_lost",
        "backends/storage-server/src/server/transfers.rs",
        "entry.lost = Some(pid);",
    ),
    (
        "EarlyEnd_settle_exited",
        "backends/storage-server/src/server/transfers.rs",
        ".filter(|(_, entry)| entry.lost.is_some_and(exited))",
    ),
    (
        "PriorityBlind_take_highest",
        "backends/storage-server/src/transfer/threads.rs",
        "let level = queue.levels.iter_mut().find(|level| !level.is_empty())?;",
    ),
    (
        "BusyHandover_quiescent",
        "backends/storage-server/src/server/exec.rs",
        "&& self.transfers.tasks.is_empty()",
    ),
)


HARNESS_RS = r"""
use std::collections::{BTreeMap, BTreeSet};
use std::process::exit;

use evoserve_core::device_storage::{
    Allocate, Close, DeploymentId, DeviceStorage, EpochId, GetMode, HeadId, Image, Input, Kill,
    LocationId, Move, Open, Output, ProcId, ProcIdentity, ProcLifecycle, Put, Retainer,
    SessionId, ShootState, StorageId, StorageState, TensorAccess, TensorRecord,
};
use evoserve_core::key::Key;
use evoserve_core::machine::{Machine, drain};

fn violated(prop: &str, msg: String) -> ! {
    println!("VIOLATED:{prop}: {msg}");
    exit(1);
}

/// A scenario's own premise failed: the run shows nothing about a property.
fn premise(ok: bool, msg: &str) {
    if !ok {
        println!("PREMISE: {msg}");
        exit(2);
    }
}

fn key(i: u8) -> Key {
    Key([i; 32])
}

const GPU: LocationId = 1;
const HOST: LocationId = 2;

/// The machine and the backend around it: the outputs that await an answer, the size the
/// allocator made each storage, and whether the Transfer Server is connected.
struct Rig {
    m: DeviceStorage,
    kills: BTreeMap<ProcId, Kill>,
    allocs: BTreeMap<StorageId, Allocate>,
    moves: BTreeMap<StorageId, Move>,
    opens: BTreeMap<SessionId, Open>,
    closes: BTreeMap<SessionId, Close>,
    made: BTreeMap<StorageId, u64>,
    ts_conn: bool,
    tag: u64,
}

impl Rig {
    fn new() -> Self {
        Rig {
            m: DeviceStorage::new(vec![GPU]),
            kills: BTreeMap::new(),
            allocs: BTreeMap::new(),
            moves: BTreeMap::new(),
            opens: BTreeMap::new(),
            closes: BTreeMap::new(),
            made: BTreeMap::new(),
            ts_conn: false,
            tag: 0,
        }
    }

    /// Takes `input`, holds the outputs that await an answer, forgets the storages the
    /// machine releases, checks every property, and returns the other outputs.
    fn take(&mut self, input: Input) -> Vec<String> {
        let token = match &input {
            Input::OpenSession { token, .. } => Some(*token),
            _ => None,
        };
        let before = self.m.image();
        self.m.take(input);
        let mut said = Vec::new();
        for out in drain(&mut self.m) {
            match out {
                Output::Kill(k) => {
                    self.kills.insert(k.proc_id(), k);
                }
                Output::Allocate(a) => {
                    self.allocs.insert(a.storage(), a);
                }
                Output::Move(m) => {
                    self.moves.insert(m.target(), m);
                }
                Output::Open(o) => {
                    self.opens.insert(o.session(), o);
                }
                Output::Close(c) => {
                    self.closes.insert(c.session(), c);
                }
                Output::Release(r) => {
                    for s in r.storages() {
                        self.made.remove(s);
                    }
                    said.push(format!("{r:?}"));
                }
                other => said.push(format!("{other:?}")),
            }
        }
        let after = self.m.image();
        check_step(&before, &after, token);
        self.check_state(&after);
        said
    }

    fn head(&mut self, head: HeadId, deployment: DeploymentId) {
        self.take(Input::HeadConnect { head, deployment });
    }

    fn claim(&mut self, head: HeadId, epoch: EpochId, retire: Vec<EpochId>, secret: u128) -> Vec<String> {
        self.take(Input::Claim { head, claimant: 0, scopes: vec![1], epoch, retire, secret })
    }

    fn publish(&mut self, head: HeadId, epochs: Vec<EpochId>) {
        self.take(Input::Publish { head, epochs });
    }

    /// Process `p` of scope 1 starts with the token `token` and connects.
    fn launch(&mut self, p: ProcId, deployment: DeploymentId, generation: u64, epoch: EpochId, token: Option<u128>) {
        let identity = ProcIdentity { deployment, scope: 1, generation };
        self.take(Input::LaunchProc { proc_id: p, identity, epoch, token });
        self.take(Input::ConnectProc { proc_id: p });
    }

    fn reserve(&mut self, p: ProcId, limit: Option<u64>, items: Vec<(u8, u64)>) -> Vec<String> {
        self.take(Input::Reserve { proc_id: p, gpu: GPU, limit, items })
    }

    /// `p` asks for `bytes` at `location`: the storage the machine creates for it, if any.
    fn allocate(&mut self, p: ProcId, location: LocationId, bytes: u64) -> Option<StorageId> {
        self.tag += 1;
        let pending: BTreeSet<StorageId> = self.allocs.keys().copied().collect();
        self.take(Input::Allocate { proc_id: p, location, bytes, tag: self.tag });
        self.allocs.keys().copied().find(|s| !pending.contains(s))
    }

    /// The allocator made storage `s`, `observed` bytes long.
    fn made(&mut self, s: StorageId, observed: u64) -> Vec<String> {
        let a = self.allocs.remove(&s).expect("an allocation awaits its size");
        self.made.insert(s, observed);
        self.take(a.done(observed))
    }

    /// An allocation of `bytes` made at that size, its storage.
    fn storage(&mut self, p: ProcId, location: LocationId, bytes: u64) -> StorageId {
        let s = self.allocate(p, location, bytes);
        premise(s.is_some(), "the allocation is asked for");
        let s = s.unwrap();
        let said = self.made(s, bytes);
        premise(said.iter().any(|o| o.starts_with("Granting")), "the allocation is granted");
        s
    }

    fn put(&mut self, p: ProcId, k: u8, access: TensorAccess, storage: StorageId) -> Vec<String> {
        let t = Put { key: key(k), access, storage, offset: 0, len: 1, meta: Vec::new() };
        self.take(Input::Put { proc_id: p, tensors: vec![t] })
    }

    fn get(&mut self, p: ProcId, k: u8, mode: GetMode) -> Vec<String> {
        self.take(Input::Get { proc_id: p, keys: vec![key(k)], at: Vec::new(), mode })
    }

    fn tensor(&self, k: u8, location: LocationId) -> Option<&TensorRecord> {
        self.m.tensor(key(k), location)
    }

    /// QuotaBound (S1), every storage at the size its allocator made it; OneWriter (S2);
    /// ReservedLive (S3); Layout (S8).
    fn check_state(&self, img: &Image) {
        let procs: BTreeMap<ProcId, _> = img.procs.iter().map(|(p, st)| (*p, st)).collect();
        for (d, _) in &img.deployments {
            for g in &img.gpu_locations {
                let q = self.m.quota(*d, *g);
                let Some(limit) = q.limit else { continue };
                let mut bytes: u64 = 0;
                for (s, st) in &img.storages {
                    if st.owner == *d && st.location == *g {
                        bytes += self.made.get(s).copied().unwrap_or(st.size);
                    }
                }
                let usage = bytes.saturating_add(q.reservations.unwrap_or(u64::MAX)).saturating_add(q.transfer.unwrap_or(u64::MAX));
                if usage > limit {
                    violated("QuotaBound", format!("deployment {d} on GPU {g} holds {usage} bytes past its limit {limit}"));
                }
            }
        }
        for (p, st) in &img.procs {
            if !st.reservations.is_empty() && st.lifecycle != ProcLifecycle::Connected {
                violated("ReservedLive", format!("process {p} reserves while {:?}", st.lifecycle));
            }
        }
        if !img.ts_reservations.is_empty() && !self.ts_conn {
            violated("ReservedLive", format!("the Transfer Server's reservations {:?} outlive its connection", img.ts_reservations));
        }
        for ((k, loc), t) in &img.tensors {
            let live = t.wrote.iter().filter(|q| procs.get(q).is_some_and(|st| st.alive)).count();
            if live > 1 {
                violated("OneWriter", format!("{} live writers of {k:?} at {loc}: {:?}", live, t.wrote));
            }
            match img.storages.iter().find(|(s, _)| *s == t.storage) {
                Some((_, s)) => {
                    if t.offset + t.len > s.size {
                        violated("WithinStorage", format!("{k:?} at {loc} past the end of storage {}", t.storage));
                    }
                    if s.state != StorageState::Retained || s.location != *loc || s.owner != t.publisher.0 {
                        violated("OwnStorage", format!("{k:?} at {loc} in storage {} {s:?}", t.storage));
                    }
                }
                None => violated("OwnStorage", format!("{k:?} at {loc} in storage {}, which the machine does not hold", t.storage)),
            }
            if t.retainers.iter().any(|r| r.0 != t.publisher.0) {
                violated("OwnStorage", format!("{k:?} at {loc} of deployment {} retained by {:?}", t.publisher.0, t.retainers));
            }
            if t.access == TensorAccess::Private
                && img.tensors.iter().any(|((k2, l2), u)| (k2, l2) != (k, loc) && u.storage == t.storage)
            {
                violated("ExclusiveAlone", format!("{k:?} at {loc} shares storage {}", t.storage));
            }
        }
        for (s, st) in &img.storages {
            let holds = img.tensors.iter().any(|(_, t)| t.storage == *s);
            if (st.state == StorageState::Retained) != holds {
                violated("StorageHeld", format!("storage {s} {:?} holding a tensor: {holds}", st.state));
            }
        }
    }
}

/// `GrantOK(q, t)` of `StorageSafety.tla` in the state `img`.
fn grant_ok(img: &Image, q: ProcId, t: &TensorRecord) -> bool {
    let Some((_, st)) = img.procs.iter().find(|(p, _)| *p == q) else { return false };
    let d = st.identity.deployment;
    let Some((_, dep)) = img.deployments.iter().find(|(x, _)| *x == d) else { return false };
    let holds = st.claim > 0 && st.claim == dep.claim && dep.epochs.contains(&st.epoch);
    let private = |e: EpochId| (dep.epochs.contains(&e) && !dep.published.contains(&e)) || dep.discarded.contains(&e);
    holds && t.publisher.0 == d && (t.publisher.1 == st.epoch || !private(t.publisher.1))
}

/// `Scoped` and `SessionScoped` (S2) and `Retired` (S5) of a step from `before` to `after`;
/// `token` is the token an opening of a session stated.
fn check_step(before: &Image, after: &Image, token: Option<Option<u128>>) {
    let retainer = |st: &evoserve_core::device_storage::ProcState| -> Retainer { (st.identity.deployment, st.identity.scope, st.epoch) };
    let old = |id: &(Key, LocationId)| before.tensors.iter().find(|(x, _)| x == id).map(|(_, t)| t);
    for (id, t) in &after.tensors {
        let prev = old(id);
        for r in &t.retainers {
            if prev.is_some_and(|p| p.retainers.contains(r)) {
                continue;
            }
            let granted = before.procs.iter().any(|(q, st)| retainer(st) == *r && grant_ok(before, *q, t));
            // A retainer a relocation carries from a copy of the key it took away.
            let carried = before.tensors.iter().any(|(from, u)| {
                from.0 == id.0 && from != id && !after.tensors.iter().any(|(x, _)| x == from) && u.retainers.contains(r)
            });
            if !granted && !carried {
                violated("Scoped", format!("retainer {r:?} of {:?} at {}", id.0, id.1));
            }
        }
        if let Some(w) = t.writer {
            if prev.map_or(true, |p| p.writer != Some(w)) && !grant_ok(before, w, t) {
                violated("Scoped", format!("writer {w} of {:?} at {}", id.0, id.1));
            }
        }
        for q in &t.standby {
            if !prev.is_some_and(|p| p.standby.contains(q)) && !grant_ok(before, *q, t) {
                violated("Scoped", format!("standby {q} of {:?} at {}", id.0, id.1));
            }
        }
    }
    for (p, st) in &after.procs {
        let prev = before.procs.iter().find(|(q, _)| q == p).map(|(_, s)| s);
        let grew = st.reservations.iter().any(|(slot, b)| {
            *b > prev.and_then(|s| s.reservations.iter().find(|(x, _)| x == slot)).map_or(0, |(_, v)| *v)
        });
        if grew {
            let dep = before.deployments.iter().find(|(d, _)| *d == st.identity.deployment).map(|(_, d)| d);
            let current = prev.is_some_and(|s| s.claim > 0 && dep.is_some_and(|d| d.claim == s.claim));
            if !current {
                violated("Scoped", format!("process {p} reserves more under a claim not current"));
            }
        }
    }
    for ((d, e, g), (h, _)) in &after.sessions {
        if before.sessions.iter().any(|(k, _)| *k == (*d, *e, *g)) {
            continue;
        }
        let dep = before.deployments.iter().find(|(x, _)| x == d).map(|(_, x)| x);
        let head_ok = before.heads.iter().any(|(x, (hd, c))| x == h && hd == d && *c);
        let claim_ok = dep.is_some_and(|dep| dep.claim > 0 && token == Some(Some(dep.secret)) && dep.epochs.contains(e));
        if !head_ok || !claim_ok {
            violated("SessionScoped", format!("session {:?} opened by head {h} with token {token:?}", (d, e, g)));
        }
    }
    for (d, dep) in &before.deployments {
        let Some((_, dep1)) = after.deployments.iter().find(|(x, _)| x == d) else { continue };
        for e in &dep.epochs {
            let retired = !dep1.epochs.contains(e) && (dep1.claim == dep.claim || !dep.published.contains(e));
            if retired && after.tensors.iter().any(|(_, t)| t.retainers.iter().any(|r| r.0 == *d && r.2 == *e)) {
                violated("Retired", format!("retired epoch {e} of deployment {d} still retains a tensor"));
            }
        }
    }
}

// ---------------------------------------------------------------------------
// One scenario per hazard. Each states its premise and then takes the step the hazard's
// guard refuses in the design; the properties are checked after every step.
// ---------------------------------------------------------------------------

/// A limit stated below the usage: refused in the design.
fn shrinking_limit() {
    let mut r = Rig::new();
    r.head(1, 1);
    r.claim(1, 1, vec![], 11);
    r.launch(1, 1, 1, 1, Some(11));
    let s = r.storage(1, GPU, 2);
    r.put(1, 1, TensorAccess::Shared, s);
    premise(r.m.quota(1, GPU).storages == 2, "the deployment holds two bytes");
    r.reserve(1, Some(1), vec![]);
}

/// An allocation past the limit: refused in the design.
fn no_admission() {
    let mut r = Rig::new();
    r.head(1, 1);
    r.claim(1, 1, vec![], 11);
    r.launch(1, 1, 1, 1, Some(11));
    r.reserve(1, Some(2), vec![]);
    premise(r.m.quota(1, GPU).limit == Some(2), "a limit of two bytes stands");
    r.allocate(1, GPU, 3);
}

/// An allocation of one byte the allocator made two beside one of two, over the limit of
/// three: refused at the size observed in the design.
fn stated_admission() {
    let mut r = Rig::new();
    r.head(1, 1);
    r.claim(1, 1, vec![], 11);
    r.launch(1, 1, 1, 1, Some(11));
    r.reserve(1, Some(3), vec![]);
    r.storage(1, GPU, 2);
    let s = r.allocate(1, GPU, 1);
    premise(s.is_some(), "the allocation of one byte is admitted");
    r.made(s.unwrap(), 2);
}

/// A put of epoch 2 in place of epoch 1's copy it does not see, into an allocation whose
/// allocator has not reported the size it made: the design puts only into an allocation
/// granted at its observed size, so a put never brings storage the quota counts at the
/// size asked. The allocator made two bytes of the one asked; the quota then admits a
/// further allocation past the limit of two.
fn unadmitted_replace() {
    let mut r = Rig::new();
    r.head(1, 1);
    r.claim(1, 1, vec![], 11);
    r.claim(1, 2, vec![], 11);
    r.launch(1, 1, 1, 1, Some(11));
    r.launch(2, 1, 2, 2, Some(11));
    r.reserve(1, Some(2), vec![]);
    let s1 = r.storage(1, GPU, 1);
    r.put(1, 1, TensorAccess::Shared, s1);
    let s2 = r.allocate(2, GPU, 1);
    premise(s2.is_some(), "epoch 2's allocation of one byte is admitted");
    let s2 = s2.unwrap();
    r.put(2, 1, TensorAccess::Shared, s2);
    r.made(s2, 2);
    r.allocate(1, GPU, 1);
}

/// A process that stated no token reserves.
fn stale_access() {
    let mut r = Rig::new();
    r.head(1, 1);
    r.claim(1, 1, vec![], 11);
    r.launch(1, 1, 1, 1, None);
    r.reserve(1, None, vec![(1, 10)]);
}

/// A process of deployment 2 reads deployment 1's published copy.
fn foreign_read() {
    let mut r = Rig::new();
    r.head(1, 1);
    r.claim(1, 1, vec![], 11);
    r.publish(1, vec![1]);
    r.launch(1, 1, 1, 1, Some(11));
    let s = r.storage(1, GPU, 1);
    r.put(1, 1, TensorAccess::Shared, s);
    r.head(2, 2);
    r.claim(2, 1, vec![], 21);
    r.launch(2, 2, 1, 1, Some(21));
    premise(r.tensor(1, GPU).is_some(), "deployment 1 holds the copy");
    r.get(2, 1, GetMode::Read);
}

/// A process of the published epoch 1 stands by for an exclusive copy of epoch 2, which is
/// on trial.
fn trial_visible() {
    let mut r = Rig::new();
    r.head(1, 1);
    r.claim(1, 1, vec![], 11);
    r.publish(1, vec![1]);
    r.claim(1, 2, vec![], 11);
    r.launch(1, 1, 1, 1, Some(11));
    r.launch(2, 1, 2, 2, Some(11));
    let s = r.storage(2, GPU, 1);
    r.put(2, 1, TensorAccess::Private, s);
    premise(r.tensor(1, GPU).is_some_and(|t| t.publisher == (1, 2)), "epoch 2 holds the copy");
    r.get(1, 1, GetMode::Standby);
}

/// A process of epoch 2, which its deployment does not hold, allocates and puts.
fn unheld_epoch() {
    let mut r = Rig::new();
    r.head(1, 1);
    r.claim(1, 1, vec![], 11);
    r.launch(1, 1, 1, 2, Some(11));
    let Some(s) = r.allocate(1, GPU, 1) else { return };
    r.made(s, 1);
    r.put(1, 1, TensorAccess::Private, s);
}

/// `log.md` entry 3's behaviour: epoch 2's process stands by for epoch 1's exclusive
/// copy; epoch 1 is retired and claimed again, on trial, so epoch 2 no longer sees the
/// copy; the standby asks to be promoted.
fn blind_promote() {
    let mut r = Rig::new();
    r.head(1, 1);
    r.claim(1, 1, vec![], 11);
    r.publish(1, vec![1]);
    r.launch(1, 1, 1, 1, Some(11));
    let s = r.storage(1, GPU, 1);
    r.put(1, 1, TensorAccess::Private, s);
    r.claim(1, 2, vec![], 11);
    r.launch(2, 1, 2, 2, Some(11));
    r.get(2, 1, GetMode::Standby);
    r.take(Input::ReleaseWrite { proc_id: 1, keys: vec![key(1)] });
    r.claim(1, 2, vec![1], 11);
    r.claim(1, 1, vec![], 11);
    premise(r.tensor(1, GPU).is_some_and(|t| t.standby.contains(&2) && t.writer.is_none()), "epoch 2's process stands by for the copy");
    r.take(Input::Promote { proc_id: 2, keys: vec![key(1)] });
}

/// A later generation of the scope writes the exclusive copy its earlier generation writes.
fn unfenced_writer() {
    let mut r = Rig::new();
    r.head(1, 1);
    r.claim(1, 1, vec![], 11);
    r.launch(1, 1, 1, 1, Some(11));
    let s = r.storage(1, GPU, 1);
    r.put(1, 1, TensorAccess::Private, s);
    r.launch(2, 1, 2, 1, Some(11));
    premise(r.tensor(1, GPU).is_some_and(|t| t.writer == Some(1)), "the first generation writes the copy");
    r.get(2, 1, GetMode::Write);
}

/// The Transfer Server reserves, then its connection closes.
fn kept_child_reservation() {
    let mut r = Rig::new();
    r.head(1, 1);
    r.claim(1, 1, vec![], 11);
    r.ts_conn = true;
    r.take(Input::TransferServerReserve { gpu: GPU, items: vec![(1, 50)] });
    premise(r.m.quota(1, GPU).transfer == Some(50), "the Transfer Server reserves");
    r.ts_conn = false;
    r.take(Input::TransferServerReset);
}

/// Deployment 1 offloads its copy of a key to host storage, where deployment 2's copy of
/// the key lies.
fn foreign_merge() {
    let mut r = Rig::new();
    r.head(1, 1);
    r.claim(1, 1, vec![], 11);
    r.launch(1, 1, 1, 1, Some(11));
    let s1 = r.storage(1, GPU, 1);
    r.put(1, 1, TensorAccess::Shared, s1);
    r.head(2, 2);
    r.claim(2, 1, vec![], 21);
    r.launch(2, 2, 1, 1, Some(21));
    let s2 = r.storage(2, HOST, 1);
    r.put(2, 1, TensorAccess::Shared, s2);
    premise(r.tensor(1, HOST).is_some_and(|t| t.publisher.0 == 2), "deployment 2 holds the copy in host storage");
    r.take(Input::Offload { head: 1, epoch: 1, host: HOST, tag: 7 });
    premise(r.moves.len() == 1, "the offload copies deployment 1's storage");
    let (target, mv) = r.moves.pop_first().unwrap();
    r.made.insert(target, 1);
    r.take(mv.done(1));
}

/// A head opens a session of epoch 2, which its deployment does not hold, stating no token.
fn unclaimed_session() {
    let mut r = Rig::new();
    r.head(1, 1);
    r.claim(1, 1, vec![], 11);
    r.take(Input::OpenSession { head: 1, epoch: 2, generation: 1, token: None });
}

fn main() {
    let scenarios: [(&str, fn()); 13] = [
        ("ShrinkingLimit", shrinking_limit),
        ("NoAdmission", no_admission),
        ("StatedAdmission", stated_admission),
        ("UnadmittedReplace", unadmitted_replace),
        ("StaleAccess", stale_access),
        ("ForeignRead", foreign_read),
        ("TrialVisible", trial_visible),
        ("UnheldEpoch", unheld_epoch),
        ("BlindPromote", blind_promote),
        ("UnfencedWriter", unfenced_writer),
        ("KeptChildReservation", kept_child_reservation),
        ("ForeignMerge", foreign_merge),
        ("UnclaimedSession", unclaimed_session),
    ];
    let only = std::env::args().nth(1);
    for (name, run) in scenarios {
        if only.as_deref().map_or(true, |o| o == name) {
            run();
        }
    }
}
"""


@dataclasses.dataclass(frozen=True)
class Hazard:
    """A hazard of the machine: its guard's change and the property it must violate."""

    name: str
    expected_prop: str
    mutations: tuple[Any, ...]


def mutation(rel: str, old: str, new: str, count: int = 1) -> Any:
    return shared_hazards.Mutation(
        rel_path=f"core/src/device_storage/{rel}", old=old, new=new, count=count
    )


HAZARDS: tuple[Hazard, ...] = (
    # `Overrun` refuses only a quota that grows past its limit, for a worker's and the
    # Transfer Server's reservations alike.
    Hazard(
        "ShrinkingLimit",
        "QuotaBound",
        (
            mutation(
                "procs.rs",
                "Some(u1) if u1 <= lim => {}",
                "Some(u1) if u1 <= lim || u1 <= self.usage(d, gpu) => {}",
                count=2,
            ),
        ),
    ),
    Hazard(
        "NoAdmission",
        "QuotaBound",
        (
            mutation(
                "tensors.rs",
                "if !self.admits(d, location, 0, bytes) {",
                "if false && !self.admits(d, location, 0, bytes) {",
            ),
        ),
    ),
    Hazard(
        "StatedAdmission",
        "QuotaBound",
        (
            mutation(
                "tensors.rs",
                "} else if !self.admits(owner, location, size, observed) {",
                "} else if false && !self.admits(owner, location, size, observed) {",
            ),
        ),
    ),
    # The design's put names only an allocation its caller was granted at the size the
    # allocator observed (`check_puts`); the change also takes one still being created.
    Hazard(
        "UnadmittedReplace",
        "QuotaBound",
        (
            mutation(
                "tensors.rs",
                """                    let held = match rec.state {
                        StorageState::Allocated(StorageHolder::Proc(q)) => q == p,""",
                """                    let held = match rec.state {
                        StorageState::Allocated(StorageHolder::Proc(q)) | StorageState::Allocating(StorageHolder::Proc(q)) => q == p,""",
            ),
        ),
    ),
    Hazard(
        "StaleAccess",
        "Scoped",
        (
            mutation(
                "procs.rs",
                "if !self.is_current(proc_id) {",
                "if false && !self.is_current(proc_id) {",
            ),
        ),
    ),
    Hazard(
        "ForeignRead",
        "Scoped",
        (
            mutation(
                "ops.rs",
                """        if t.publisher.0 != d {
            return false;
        }""",
                """        if false && t.publisher.0 != d {
            return false;
        }""",
            ),
        ),
    ),
    Hazard(
        "TrialVisible",
        "Scoped",
        (
            mutation(
                "ops.rs",
                "!set_u64_contains(&priv_eps, t.publisher.1)",
                "true || !set_u64_contains(&priv_eps, t.publisher.1)",
            ),
        ),
    ),
    Hazard(
        "UnheldEpoch",
        "Scoped",
        (
            mutation(
                "ops.rs",
                "&& set_u64_contains(&self.deployments[d_idx].1.epochs, epoch)",
                "&& (true || set_u64_contains(&self.deployments[d_idx].1.epochs, epoch))",
            ),
        ),
    ),
    # A promotion takes the copies its process sees (`visible`); the change takes every
    # copy of the keys.
    Hazard(
        "BlindPromote",
        "Scoped",
        (
            mutation(
                "tensors.rs",
                "        let (copies, _) = self.visible(proc_id, keys, &Vec::new());",
                """        let mut copies: Vec<TensorId> = Vec::new();
        let mut ki: usize = 0;
        while ki < keys.len() {
            let locs = self.copies(keys[ki]);
            let mut li: usize = 0;
            while li < locs.len() {
                copies.push((keys[ki], locs[li]));
                li += 1;
            }
            ki += 1;
        }""",
            ),
        ),
    ),
    Hazard(
        "UnfencedWriter",
        "OneWriter",
        (
            mutation(
                "tensors.rs",
                """            let victims = self.write_victims(proc_id, &found);
            if victims.len() > 0 {""",
                """            let victims = self.write_victims(proc_id, &found);
            if false && victims.len() > 0 {""",
            ),
        ),
    ),
    Hazard(
        "KeptChildReservation",
        "ReservedLive",
        (
            mutation(
                "procs.rs",
                "        self.ts_reservations.clear();",
                "        // KeptChildReservation: self.ts_reservations.clear();",
            ),
        ),
    ),
    Hazard(
        "ForeignMerge",
        "OwnStorage",
        (
            mutation(
                "moves.rs",
                """                    if c.publisher.0 != d {
                        return Err(Refusal::ForeignDeployment);""",
                """                    if false && c.publisher.0 != d {
                        return Err(Refusal::ForeignDeployment);""",
            ),
        ),
    ),
    # A session opens only under the current claim's token, of an epoch the claim holds.
    Hazard(
        "UnclaimedSession",
        "SessionScoped",
        (
            mutation(
                "sessions.rs",
                "        if claim == 0 {",
                "        if false && claim == 0 {",
            ),
            mutation(
                "sessions.rs",
                "        if !held {",
                "        if false && !held {",
            ),
        ),
    ),
)


@dataclasses.dataclass(frozen=True)
class SpecHazard:
    """A hazard of the Transfer Server or the restart in place.

    The guard of its step in `spec.rs`, which Verus must then fail to prove the property
    of.
    """

    name: str
    expected_prop: str
    verus_fn: str
    server_note: str
    mutation: Any


SPEC_HAZARDS: tuple[SpecHazard, ...] = (
    SpecHazard(
        "EarlyEnd",
        "TaskEnd",
        "lemma_step_misc_preserves",
        "backends/storage-server/src/server/transfers.rs (`entry.lost = Some(pid)`, `settle_lost_tasks`)",
        mutation(
            "spec.rs",
            """    &&& pre.tasks[task_id].st == SpecTaskState::Run
    &&& !pre.tasks[task_id].inflight""",
            """    &&& pre.tasks[task_id].st == SpecTaskState::Run
    &&& true""",
        ),
    ),
    SpecHazard(
        "PriorityBlind",
        "PriorityOrder",
        "lemma_step_misc_preserves",
        "backends/storage-server/src/transfer/threads.rs (`State::take`, the highest priority level)",
        mutation(
            "spec.rs",
            "&&& forall|u: u64| pre.task_queued(u) ==> pre.tasks[u].prio <= pre.tasks[task_id].prio",
            "&&& true",
        ),
    ),
    SpecHazard(
        "BusyHandover",
        "TaskFinality",
        "lemma_step_misc_preserves",
        "backends/storage-server/src/server/exec.rs (`Server::quiescent`, `self.transfers.tasks.is_empty()`)",
        mutation(
            "spec.rs",
            """    &&& forall|t: u64| #[trigger] pre.tasks.contains_key(t) ==>
        (pre.tasks[t].st == SpecTaskState::Free || pre.tasks[t].st == SpecTaskState::Done)""",
            "    &&& true",
        ),
    ),
)


def compile_harness(
    src_dir: Path, tmp_path: Path, deps_tuple: tuple[Path, Path, Path, Path]
) -> tuple[Path | None, str]:
    """Compile the machine in `src_dir` and the harness against it."""
    deps, vstd_rlib, builtin_rlib, macros_so = deps_tuple
    rustc = tool_paths.find_rustc()
    common = [rustc, "--edition=2024", "-C", "panic=abort", "-Awarnings"]
    core_rlib = tmp_path / "libevoserve_core.rlib"
    res = subprocess.run(
        [
            *common,
            "--crate-type=rlib",
            "--crate-name=evoserve_core",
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
    if res.returncode != 0:
        return None, f"core compile failed:\n{res.stderr[-1500:]}"
    harness_rs = tmp_path / "harness.rs"
    harness_rs.write_text(HARNESS_RS)
    harness = tmp_path / "harness"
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
            str(harness_rs),
            "-o",
            str(harness),
        ],
        capture_output=True,
        text=True,
    )
    if res.returncode != 0:
        return None, f"harness compile failed:\n{res.stderr[-1500:]}"
    return harness, ""


def run_case(
    hazard: Hazard | None, deps_tuple: tuple[Path, Path, Path, Path]
) -> tuple[bool, str]:
    """Run the harness on the unchanged machine or on a hazard's change.

    The unchanged machine (`hazard` None) runs every scenario; the machine with
    `hazard`'s change runs the hazard's scenario.
    """
    label = (
        "rust-baseline device-storage"
        if hazard is None
        else f"rust-hazard device-storage {hazard.name}"
    )
    with tempfile.TemporaryDirectory(prefix="rust-haz-ds-") as tmp:
        tmp_path = Path(tmp)
        src_dir = tmp_path / "src"
        shared_hazards.copy_core_subset(CORE_MODEL, src_dir)
        if hazard is not None:
            try:
                shared_hazards.apply_mutations(src_dir, hazard.mutations)
            except Exception as exc:
                return (
                    False,
                    f"FAIL  {label}: the guard is not found verbatim: {exc}",
                )
        harness, err = compile_harness(src_dir, tmp_path, deps_tuple)
        if harness is None:
            return False, f"FAIL  {label}: {err}"
        res = subprocess.run(
            [str(harness)] + ([hazard.name] if hazard else []),
            capture_output=True,
            text=True,
            timeout=60,
        )
        out = (res.stdout + "\n" + res.stderr).strip()
        violated = re.findall(r"VIOLATED:([A-Za-z0-9_]+)", out)
        if hazard is None:
            if res.returncode == 0 and not violated:
                return (
                    True,
                    f"ok    {label}: {len(HAZARDS)} scenarios, every property holds",
                )
            return (
                False,
                f"FAIL  {label}: expected no violation, rc={res.returncode}: {out[-600:]}",
            )
        if (
            res.returncode == 1
            and violated
            and re.fullmatch(hazard.expected_prop, violated[0])
        ):
            return True, f"ok    {label}: {violated[0]}"
        return (
            False,
            f"FAIL  {label}: expected {hazard.expected_prop}, rc={res.returncode}: {out[-600:]}",
        )


def verify_server_guards() -> tuple[bool, str]:
    for label, rel, snip in SERVER_SIBLING_GUARDS:
        path = REPO / rel
        if not path.is_file():
            return False, f"FAIL  server-guard {label}: missing file {rel}"
        count = path.read_text().count(snip)
        if count != 1:
            return (
                False,
                f"FAIL  server-guard {label}: expected 1 occurrence of {snip!r} in {rel}, found {count}",
            )
    return (
        True,
        f"ok    server-guards device-storage: {len(SERVER_SIBLING_GUARDS)} storage-server guards found verbatim",
    )


def run_verus(src_dir: Path, function: str) -> tuple[int, str]:
    res = subprocess.run(
        [
            str(tool_paths.find_verus()),
            "--edition=2024",
            "--crate-type=lib",
            "--triggers-mode",
            "silent",
            "--num-threads",
            os.environ.get("VERUS_THREADS", "4"),
            "--verify-only-module",
            "device_storage::spec",
            "--verify-function",
            function,
            str(src_dir / "lib.rs"),
        ],
        capture_output=True,
        text=True,
        env=tool_paths.cargo_env(),
        timeout=900,
    )
    return res.returncode, (res.stdout + "\n" + res.stderr).strip()


def run_spec_case(hazard: SpecHazard | None) -> tuple[bool, str]:
    """Run Verus on `spec.rs` unchanged or with a hazard's guard changed.

    Unchanged (`hazard` None) it must verify; with `hazard`'s guard changed it must
    fail to prove the property.
    """
    function = (
        "lemma_step_misc_preserves" if hazard is None else hazard.verus_fn
    )
    with tempfile.TemporaryDirectory(prefix="verus-ds-") as tmp:
        src_dir = Path(tmp) / "src"
        shared_hazards.copy_core_subset(CORE_MODEL, src_dir)
        if hazard is None:
            rc, out = run_verus(src_dir, function)
            verified = re.search(
                r"verification results:: \d+ verified, 0 errors", out
            )
            if rc == 0 and verified:
                return (
                    True,
                    f"ok    rust-baseline device-storage-verus({function}): {verified.group(0)}",
                )
            return (
                False,
                f"FAIL  rust-baseline device-storage-verus({function}): rc={rc}: {out[-600:]}",
            )
        try:
            shared_hazards.apply_mutations(src_dir, (hazard.mutation,))
        except Exception as exc:
            return (
                False,
                f"FAIL  rust-hazard device-storage {hazard.name}: the guard is not found verbatim: {exc}",
            )
        rc, out = run_verus(src_dir, function)
        # The first error and the source line Verus shows for it: the clause it fails.
        failed = re.search(
            r"error: (postcondition not satisfied|assertion failed|precondition not satisfied)[\s\S]*?\n\s*\d+\s*\|\s*(\S.*)",
            out,
        )
        if rc != 0 and failed:
            clause = failed.group(2).strip()
            # A postcondition is shown at its function's head; Verus marks the clause below.
            lines = out.splitlines()
            for i, line in enumerate(lines):
                if (
                    "failed this postcondition" in line
                    and i > 0
                    and "|" in lines[i - 1]
                ):
                    clause = lines[i - 1].split("|", 1)[1].strip()
                    break
            return (
                True,
                f"ok    rust-hazard device-storage {hazard.name}: {hazard.expected_prop} (Verus rejects {function}: {failed.group(1)} at `{clause}`; server guard {hazard.server_note})",
            )
        return (
            False,
            f"FAIL  rust-hazard device-storage {hazard.name}: expected Verus to reject {function}, rc={rc}: {out[-600:]}",
        )


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Rust-side hazard checks of DeviceStorage: the unchanged machine and every hazard suite.sh lists."
    )
    ap.add_argument(
        "--deps-dir",
        type=Path,
        default=None,
        help="Verus dependencies (default: $CARGO_TARGET_DIR/debug/deps)",
    )
    ap.add_argument(
        "--workers", type=int, default=4, help="cases at once (default: 4)"
    )
    args = ap.parse_args()

    deps_dir = args.deps_dir
    target = os.environ.get("CARGO_TARGET_DIR")
    if (
        deps_dir is None
        and target
        and (Path(target) / "debug" / "deps").is_dir()
    ):
        deps_dir = Path(target) / "debug" / "deps"
    deps_tuple = shared_hazards.find_compatible_verus_deps(deps_dir)

    ok, msg = verify_server_guards()
    print(msg, flush=True)
    if not ok:
        return 1

    # The unchanged machine and spec first: a hazard's verdict means something only when
    # they pass.
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        baselines = [
            pool.submit(run_case, None, deps_tuple),
            pool.submit(run_spec_case, None),
        ]
        results = [f.result() for f in baselines]
    for ok, msg in results:
        print(msg, flush=True)
    if not all(ok for ok, _ in results):
        return 1

    with concurrent.futures.ThreadPoolExecutor(
        max_workers=max(1, args.workers)
    ) as pool:
        futs = [pool.submit(run_case, h, deps_tuple) for h in HAZARDS] + [
            pool.submit(run_spec_case, h) for h in SPEC_HAZARDS
        ]
        results = [f.result() for f in futs]
    for ok, msg in results:
        print(msg, flush=True)
    return 0 if all(ok for ok, _ in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
