#!/usr/bin/env python3
# ruff: noqa: E501
"""Rust-side hazard checks of `DeviceStorage` (`core/src/device_storage/`).

Every hazard `suite.sh` switches on in the model is reproduced in a temporary copy of the
shipped machine by changing the guard the design puts against it, found verbatim in the
shipped source, and the run shows the property of `properties/StorageSafety.tla` the
change breaks. The workspace is never modified.

  Seventeen hazards of the machine itself: a harness (`HARNESS_RS`) drives the machine
  through its public API only, as a backend does: it answers each output by consuming it
  (`Allocate::done`, `Move::done`, ...), records the size its allocator made each storage,
  and after every input checks on the machine's images the properties
  `StorageSafety.tla` states: of steps, `Scoped`, `SessionScoped`, `CopyKept` and
  `MergeSeen` (S2) and `Retired` (S5); of states, `QuotaBound` (S1) and `DeviceBound` (S10),
  every storage counted at the size its allocator made it, `OneWriter` (S2), `ReservedLive` (S3)
  and `Layout`'s `WithinStorage`, `OwnStorage`, `ExclusiveAlone` and `StorageHeld` (S8). It prints
  `VIOLATED:<property>` at the first property that fails. Each hazard has a scenario: the
  unchanged machine runs every scenario with no property violated; the changed machine
  runs its hazard's scenario and must violate the property `suite.sh` states for it.
    - `ShrinkingLimit`       -> `QuotaBound`    (a stated limit below the usage)
    - `NoAdmission`          -> `QuotaBound`    (an allocation without admission)
    - `StatedAdmission`      -> `QuotaBound`    (an observed size without admission)
    - `UnadmittedReplace`    -> `QuotaBound`    (a replacing put into storage the quota
                                                 counts only at the size asked)
    - `HiddenReplace`        -> `CopyKept`      (a put takes the place of a copy a held,
                                                 unpublished epoch reads)
    - `HiddenMerge`          -> `MergeSeen`     (a restore merges a retainer into a copy
                                                 a held, unpublished epoch reads)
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
    - `DiscardedReuse`       -> `PublishedReadable` (reclaiming a discarded trial epoch)
    - `NoDeviceAdmission`    -> `DeviceBound`   (an allocation past a calibrated GPU's room)

  Three hazards of the Transfer Server's tasks and of the restart in place, which the
  server carries out (`backends/storage-server/src/`) and the machine states in its spec
  (`spec_ts_report`, `spec_start_chunk`, `spec_handover`): each guard is changed in a
  copy of `spec/actions.rs`, and Verus must reject `lemma_step_misc_preserves`, which proves the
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

if str(VERIF_DIR) not in sys.path:
    sys.path.insert(0, str(VERIF_DIR))
import tool_paths  # noqa: E402

shared_hazards = tool_paths.load_module(
    "_ds_haz_shared", VERIF_DIR / "rust_hazards.py"
)

# The machine the hazards change; its crate is built with what the harness and Verus need.
CORE_ROOTS = ("device_storage",)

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
        "BusyHandover_main_loop_quiet",
        "backends/storage-server/src/server/succession.rs",
        "&& self.transfers.quiescent()",
    ),
    (
        "BusyHandover_transfers_quiescent",
        "backends/storage-server/src/server/transfers.rs",
        "self.tasks.is_empty()",
    ),
)


HARNESS_RS = (HERE / "harness.rs").read_text()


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
    # allocator observed (`check_puts`); the change also takes one still being created, here
    # one that takes the place of a discarded epoch's copy another epoch still retains.
    Hazard(
        "UnadmittedReplace",
        "QuotaBound",
        (
            mutation(
                "tensors/puts.rs",
                """                    let held = match rec.state {
                        StorageState::Allocated(StorageHolder::Proc(q)) => q == p,
                        _ => false,
                    };
                    if !held || rec.owner != d || t.offset > rec.size || t.len > rec.size - t.offset {""",
                """                    let held = match rec.state {
                        StorageState::Allocated(StorageHolder::Proc(q)) | StorageState::Allocating(StorageHolder::Proc(q)) => q == p,
                        _ => false,
                    };
                    if !held || rec.owner != d || t.offset > rec.size || t.len > rec.size - t.offset {""",
            ),
        ),
    ),
    # A relocation merges a copy into the copy of its key at the location only when its
    # retainers read that copy (`relocation`); the change lets a restore merge the served
    # epoch's retainer into its trial's copy.
    Hazard(
        "HiddenMerge",
        "MergeSeen",
        (
            mutation(
                "moves.rs",
                "if !self.seen_by(t, c) {",
                "if false && !self.seen_by(t, c) {",
            ),
        ),
    ),
    # A put takes the place of a copy its caller does not see only once the epoch that
    # published it was discarded (`check_puts`); the change lets it take a held epoch's copy.
    Hazard(
        "HiddenReplace",
        "CopyKept",
        (
            mutation(
                "tensors/puts.rs",
                "if !self.sees(p, existing) && !self.dropped(existing) {",
                "if false && !self.sees(p, existing) && !self.dropped(existing) {",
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
    # A head cannot reclaim a discarded trial epoch under the same claim, and publish removes
    # published epochs from `discarded`.
    Hazard(
        "DiscardedReuse",
        "PublishedReadable",
        (
            mutation(
                "claims.rs",
                "                if set_u64_contains(&self.deployments[d_idx].1.discarded, epoch) {",
                "                if false && set_u64_contains(&self.deployments[d_idx].1.discarded, epoch) {",
            ),
            mutation(
                "claims.rs",
                "            set_u64_remove(&mut dep_pair.1.discarded, epochs[k]);",
                "            // DiscardedReuse: set_u64_remove(&mut dep_pair.1.discarded, epochs[k]);",
            ),
        ),
    ),
    # An allocation on a calibrated GPU checks the whole-device room besides the deployment's quota.
    Hazard(
        "NoDeviceAdmission",
        "DeviceBound",
        (
            mutation(
                "tensors.rs",
                "if !self.device_admits(location, 0, bytes) {",
                "if false && !self.device_admits(location, 0, bytes) {",
            ),
        ),
    ),
    # ReclaimQueue hazards (`reclaim.rs` / `DeviceReclaim.tla`):
    # 1. In-place head promotion checks whether all promoted targets are already exhausted.
    Hazard(
        "NoExhaustedCheckOnPromote",
        "NoExhaustedPending",
        (
            mutation(
                "reclaim.rs",
                """        self.rebuild_demands();
        if self.all_targets_exhausted(&self.pending[idx]) {
            let entry = self.pending.remove(idx);""",
                """        self.rebuild_demands();
        if false && self.all_targets_exhausted(&self.pending[idx]) {
            let entry = self.pending.remove(idx);""",
            ),
        ),
    ),
    # 2. Target exhaustion only refuses positive-shortfall entries, never zero-shortfall FIFO waiters.
    Hazard(
        "RefuseZeroShortfallOnExhausted",
        "NoZeroShortfallExhaustedRefusal",
        (
            mutation(
                "reclaim.rs",
                "if entry.gpu == gpu && entry.bytes > 0 && self.all_targets_exhausted(entry) {",
                "if entry.gpu == gpu && self.all_targets_exhausted(entry) {",
            ),
        ),
    ),
    # 3. Predecessor disconnect drops only its own overruns, preserving overrun demands owned by
    #    other live processes against its epoch.
    Hazard(
        "DropOverrunDemandOnDeath",
        "OverrunDemandKept",
        (
            mutation(
                "reclaim.rs",
                "            if owner_eq(ov.owner, owner) {",
                "            if owner_eq(ov.owner, owner) || matches!(owner, WindowOwner::Proc(_)) {",
            ),
        ),
    ),
    # 4. Zero-shortfall requests blocked behind a transient window enqueue FIFO instead of refusing.
    Hazard(
        "WindowBlockDropsRequest",
        "NoWindowBlockDrop",
        (
            mutation(
                "reclaim.rs",
                """        if bytes == 0 {
            if raw_targets.len() > 0 {""",
                """        if bytes == 0 {
            if true || raw_targets.len() > 0 {""",
            ),
        ),
    ),
    # 5. Same-deployment epoch monotonicity: an older epoch must never target a strictly newer epoch
    #    of its own deployment on overrun or pending admission.
    Hazard(
        "AllowNewerEpochTarget",
        "EpochMonotoneTargets",
        (
            mutation(
                "reclaim.rs",
                "                    e > 0 && pair.0 == d && if allow_self { pair.1 > e } else { pair.1 >= e }",
                "                    e > 0 && pair.0 == d && if allow_self { false } else { pair.1 == e }",
            ),
        ),
    ),
    # Batch allocation checks combined quota (S1) and calibrated GPU room (S10) at request and
    # observed settlement, and settles atomically all-or-nothing (S11 BatchAtomicity).
    Hazard(
        "NoBatchAdmission",
        "QuotaBound",
        (
            mutation(
                "tensors/batch.rs",
                "if !self.admits(d, location, 0, total) {",
                "if false && !self.admits(d, location, 0, total) {",
            ),
        ),
    ),
    Hazard(
        "BatchStatedAdmission",
        "QuotaBound",
        (
            mutation(
                "tensors/batch.rs",
                "if !self.admits(owner, location, asked_total, obs_total) {",
                "if false && !self.admits(owner, location, asked_total, obs_total) {",
            ),
        ),
    ),
    Hazard(
        "NoBatchDeviceAdmission",
        "DeviceBound",
        (
            mutation(
                "tensors/batch.rs",
                "if !self.device_admits(location, 0, total) {",
                "if false && !self.device_admits(location, 0, total) {",
            ),
        ),
    ),
    Hazard(
        "PartialBatchGrant",
        "BatchAtomicity",
        (
            mutation(
                "tensors/batch.rs",
                """            Some(reason) => {
                self.finish_allocated_batch_refuse(ab, holder, reason);
            }""",
                """            Some(Refusal::QuotaExceeded) if ab.bytes.is_some() => {
                let obs = ab.bytes.unwrap();
                let mut granted: Vec<(StorageId, u64)> = Vec::new();
                let mut freed: Vec<StorageId> = Vec::new();
                let mut i: usize = 0;
                while i < ab.storages.len() {
                    let s = ab.storages[i];
                    let b = obs[i];
                    let old_sz = self.storages.get(&s).unwrap().size;
                    if self.admits(owner, location, old_sz, b) && self.device_admits(location, old_sz, b) {
                        self.update_storage(s, b, StorageState::Allocated(StorageHolder::Proc(holder)));
                        granted.push((s, b));
                    } else {
                        self.remove_storage(s);
                        freed.push(s);
                    }
                    i += 1;
                }
                if !granted.is_empty() {
                    self.outputs.push_back(Output::GrantingBatch(GrantingBatch { storages: granted, location }));
                }
                if !freed.is_empty() {
                    self.outputs.push_back(Output::Release(Release { storages: freed }));
                }
            }
            Some(reason) => {
                self.finish_allocated_batch_refuse(ab, holder, reason);
            }""",
            ),
        ),
    ),
    # Disconnecting a worker drops outside-quota reservations instead of retaining them in `lost`.
    Hazard(
        "LostOutside",
        "NoLostOutside",
        (
            mutation(
                "procs.rs",
                "if !item_outside_exec(slot.1) && !another_holds {",
                "if !another_holds {",
            ),
        ),
    ),
    # Reserving outside-quota items checks the deployment's per-GPU outside cap (`OutsideBound`).
    Hazard(
        "NoOutsideLimitAdmission",
        "OutsideBound",
        (
            mutation(
                "procs.rs",
                "Some(out1) if out1 <= out_lim => {}",
                "Some(_out1) => {}",
            ),
        ),
    ),
)


@dataclasses.dataclass(frozen=True)
class SpecHazard:
    """A hazard of the Transfer Server or the restart in place.

    The guard of its step in `spec/actions.rs`, which Verus must then fail to prove the property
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
            "spec/actions.rs",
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
            "spec/actions.rs",
            "&&& forall|u: u64| pre.task_queued(u) ==> pre.tasks[u].prio <= pre.tasks[task_id].prio",
            "&&& true",
        ),
    ),
    SpecHazard(
        "BusyHandover",
        "TaskFinality",
        "lemma_step_misc_preserves",
        "backends/storage-server/src/server/succession.rs (`Server::main_loop_quiet`) and transfers.rs (`Transfers::quiescent`, `self.tasks.is_empty()`)",
        mutation(
            "spec/actions.rs",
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
    core_rlib = tmp_path / "libhlse_core.rlib"
    res = shared_hazards.compile_core_rlib(
        src_dir, core_rlib, deps_tuple, verification=True
    )
    if res.returncode != 0:
        return None, f"core compile failed:\n{res.stderr[-1500:]}"
    harness_rs = tmp_path / "harness.rs"
    harness_rs.write_text(HARNESS_RS)
    harness = tmp_path / "harness"
    res = shared_hazards.compile_core_bin(
        harness_rs, harness, core_rlib, deps_tuple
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
        shared_hazards.copy_core_subset(CORE_ROOTS, src_dir, HARNESS_RS)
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
            "device_storage::spec::proofs",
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
    """Run Verus on the spec unchanged or with a hazard's guard changed.

    Unchanged (`hazard` None) it must verify; with `hazard`'s guard changed it must
    fail to prove the property.
    """
    function = (
        "lemma_step_misc_preserves" if hazard is None else hazard.verus_fn
    )
    with tempfile.TemporaryDirectory(prefix="verus-ds-") as tmp:
        src_dir = Path(tmp) / "src"
        shared_hazards.copy_core_subset(CORE_ROOTS, src_dir)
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
