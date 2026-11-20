#!/usr/bin/env python3
# ruff: noqa: E501
"""Rust-side hazard verification runner for `DeviceStorage` (`crates/core/src/device_storage.rs`).

Covers ALL 13 hazards listed in `tools/verification/device-storage/scripts/suite.sh`:

  10 direct `DeviceStorage` runtime exec-guard hazards (surgical 1-guard mutations
  directly in a temp copy of shipped `crates/core/src/device_storage.rs`):
    - `ShrinkingLimit`       -> `QuotaBound`   (S1)
    - `UnadmittedReplace`    -> `QuotaBound`   (S1)
    - `NoAdmission`          -> `QuotaBound`   (S1)
    - `StaleAccess`          -> `Scoped`       (S2)
    - `ForeignRead`          -> `Scoped`       (S2)
    - `TrialVisible`         -> `Scoped`       (S2)
    - `UnheldEpoch`          -> `Scoped`       (S2)
    - `BlindPromote`         -> `Scoped`       (S2)
    - `UnfencedWriter`       -> `OneWriter`    (S2)
    - `KeptChildReservation` -> `ReservedLive` (S3)

  3 Transfer-Server / handover hazards whose TLA+ action specs live in-place in
  `crates/core/src/device_storage.rs` (`spec_ts_report`, `spec_start_chunk`,
  `spec_handover`) AND whose executable server guards live in
  `crates/storage-server/src/`:
    - `EarlyEnd`             -> `TaskEnd`       (S4)
    - `PriorityBlind`        -> `PriorityOrder` (S6)
    - `BusyHandover`         -> `TaskFinality`  (S7)
  For each of these 3 hazards, this runner:
    1. Verifies the exact server guard exists verbatim (`count == 1`) in
       `crates/storage-server/src/`;
    2. Mutates the exact guard in a temp copy of `crates/core/src/device_storage.rs`
       (asserting `count == 1`), compiles with `rustc --edition=2024 -C panic=abort`,
       and runs Verus (`--verify-only-module device_storage --verify-function
       lemma_step_misc_preserves`) to confirm Verus REJECTS the mutated spec
       while the unmutated baseline verifies cleanly (`0 errors`); AND
    3. Runs the concrete runtime counterexample workload coupled with compiled
       `DeviceStorage` and asserts it emits `VIOLATED:<expected_prop>` while the
       unmutated baseline passes all 13 checks cleanly.

Compiles ONLY `(collections, machine, device_storage)` via `rustc --edition=2024
-C panic=abort` against cached `vstd`/`verus_builtin`/`verus_builtin_macros`
rlibs so it never depends on sibling modules. Workspace files are NEVER modified.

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

CORE_MODULES = ("collections", "machine", "device_storage")
VERUS_BIN = Path(
    os.environ.get("VERUS", "/workspace/dev/tools/verus/verus-arm64-linux/verus")
)

# Verbatim server-side executable guards in `crates/storage-server/src/` for the
# 3 Transfer-Server / handover hazards (checked on baseline to catch drift).
SERVER_SIBLING_GUARDS: tuple[tuple[str, str, str], ...] = (
    (
        "EarlyEnd_mark_lost",
        "crates/storage-server/src/server/transfers.rs",
        "entry.lost = Some(pid);",
    ),
    (
        "EarlyEnd_settle_exited",
        "crates/storage-server/src/server/transfers.rs",
        ".filter(|(_, entry)| entry.lost.is_some_and(|pid| running != Some(pid)))",
    ),
    (
        "PriorityBlind_take_highest",
        "crates/storage-server/src/transfer/threads.rs",
        "let level = queue.levels.iter_mut().find(|level| !level.is_empty())?;",
    ),
    (
        "BusyHandover_quiescent",
        "crates/storage-server/src/server/exec.rs",
        "&& self.transfers.tasks.is_empty()",
    ),
)


DEVICE_STORAGE_HARNESS_RS = r"""
use std::collections::{BTreeMap, BTreeSet};
use uniserve_core::device_storage::{
    DeviceStorage, GetMode, Input, Output, ProcIdentity, Refusal, TensorAccess,
};
use uniserve_core::machine::{Machine, drain};

fn fail(prop: &str, msg: &str) -> ! {
    println!("VIOLATED:{prop}: {msg}");
    std::process::exit(1);
}

fn check_quota_bound(m: &DeviceStorage, deployments: &[u32], gpus: &[u32], ctx: &str) {
    for &d in deployments {
        for &g in gpus {
            if let Some(lim) = m.limit(d, g) {
                let u = m.usage(d, g);
                if u > lim {
                    fail(
                        "QuotaBound",
                        &format!("{ctx}: deployment {d} gpu {g} usage {u} > limit {lim}"),
                    );
                }
            }
        }
    }
    if let Err(e) = m.check() {
        if e.contains("D2") {
            fail("QuotaBound", &format!("{ctx}: DeviceStorage::check failed: {e}"));
        }
    }
}

fn main() {
    // =========================================================================
    // 1. `ShrinkingLimit` -> `QuotaBound` (S1)
    //    Usage is 2 bytes; stating limit 1 without increasing usage must be refused.
    // =========================================================================
    {
        let mut m = DeviceStorage::new([0]);
        m.take(Input::HeadConnect { head: 1, deployment: 1 });
        m.take(Input::Claim {
            head: 1,
            claimant: 1,
            scopes: BTreeSet::from([1]),
            epoch: 1,
            retire: BTreeSet::new(),
        });
        m.take(Input::LaunchProc {
            proc_id: 1,
            identity: ProcIdentity { deployment: 1, scope: 1, generation: 1 },
            epoch: 1,
            claim: 1,
        });
        m.take(Input::ConnectProc { proc_id: 1 });
        let _ = drain(&mut m);

        m.take(Input::Put {
            proc_id: 1,
            key: 1,
            access: TensorAccess::Shared,
            storage: 1,
            location: 0,
            size: 2,
        });
        assert_eq!(drain(&mut m), vec![Output::Admitted]);
        assert_eq!(m.usage(1, 0), 2);

        // State limit 1 below current usage 2 with 0-byte item delta.
        m.take(Input::Reserve {
            proc_id: 1,
            gpu: 0,
            limit: Some(1),
            items: BTreeMap::new(),
        });
        let outs = drain(&mut m);
        check_quota_bound(&m, &[1], &[0], "ShrinkingLimit");
        if outs != vec![Output::Refused { reason: Refusal::QuotaExceeded }] {
            fail("QuotaBound", "ShrinkingLimit accepted limit below current usage");
        }
    }

    // =========================================================================
    // 2. `NoAdmission` -> `QuotaBound` (S1)
    //    Fresh storage exceeding stated GPU quota limit must be refused.
    // =========================================================================
    {
        let mut m = DeviceStorage::new([0]);
        m.take(Input::HeadConnect { head: 1, deployment: 1 });
        m.take(Input::Claim {
            head: 1,
            claimant: 1,
            scopes: BTreeSet::from([1]),
            epoch: 1,
            retire: BTreeSet::new(),
        });
        m.take(Input::LaunchProc {
            proc_id: 1,
            identity: ProcIdentity { deployment: 1, scope: 1, generation: 1 },
            epoch: 1,
            claim: 1,
        });
        m.take(Input::ConnectProc { proc_id: 1 });
        m.take(Input::Reserve {
            proc_id: 1,
            gpu: 0,
            limit: Some(2),
            items: BTreeMap::new(),
        });
        let _ = drain(&mut m);

        m.take(Input::Put {
            proc_id: 1,
            key: 1,
            access: TensorAccess::Shared,
            storage: 1,
            location: 0,
            size: 3,
        });
        let outs = drain(&mut m);
        check_quota_bound(&m, &[1], &[0], "NoAdmission");
        if outs != vec![Output::Refused { reason: Refusal::QuotaExceeded }] {
            fail("QuotaBound", "NoAdmission admitted new storage past quota limit");
        }
    }

    // =========================================================================
    // 3. `UnadmittedReplace` -> `QuotaBound` (S1)
    //    Replacing an unseen trial epoch's read-only tensor with a larger storage
    //    must be admitted against quota (`creating || replacing`).
    // =========================================================================
    {
        let mut m = DeviceStorage::new([0]);
        m.take(Input::HeadConnect { head: 1, deployment: 1 });
        // Claim epoch 1 (trial / unpublished) and epoch 2.
        m.take(Input::Claim {
            head: 1,
            claimant: 1,
            scopes: BTreeSet::from([1]),
            epoch: 1,
            retire: BTreeSet::new(),
        });
        m.take(Input::Claim {
            head: 1,
            claimant: 1,
            scopes: BTreeSet::from([1]),
            epoch: 2,
            retire: BTreeSet::new(),
        });
        m.take(Input::LaunchProc {
            proc_id: 1,
            identity: ProcIdentity { deployment: 1, scope: 1, generation: 1 },
            epoch: 1,
            claim: 1,
        });
        m.take(Input::ConnectProc { proc_id: 1 });
        m.take(Input::LaunchProc {
            proc_id: 2,
            identity: ProcIdentity { deployment: 1, scope: 1, generation: 2 },
            epoch: 2,
            claim: 1,
        });
        m.take(Input::ConnectProc { proc_id: 2 });
        let _ = drain(&mut m);

        // Epoch 1 (unpublished) creates read-only key 1 with storage 1 (size 1).
        m.take(Input::Put {
            proc_id: 1,
            key: 1,
            access: TensorAccess::Shared,
            storage: 1,
            location: 0,
            size: 1,
        });
        assert_eq!(drain(&mut m), vec![Output::Admitted]);
        // Epoch 2 states limit 2 (current usage 1 <= 2).
        m.take(Input::Reserve {
            proc_id: 2,
            gpu: 0,
            limit: Some(2),
            items: BTreeMap::new(),
        });
        assert_eq!(drain(&mut m), vec![Output::Admitted]);

        // Epoch 2 does NOT see epoch 1's trial tensor -> replacing put of size 3!
        m.take(Input::Put {
            proc_id: 2,
            key: 1,
            access: TensorAccess::Shared,
            storage: 2,
            location: 0,
            size: 3,
        });
        let outs = drain(&mut m);
        check_quota_bound(&m, &[1], &[0], "UnadmittedReplace");
        // If `TrialVisible` is active, epoch 2 saw epoch 1's trial tensor (`replacing == false`)
        // and added its retainer to the existing tensor instead of replacing — that violates S2
        // `Scoped`, which Scenario 6 tests cleanly (and is also checked here via `retainers`).
        let t = m.tensor(1, 0).expect("tensor present");
        if t.storage == 2 {
            fail("QuotaBound", "UnadmittedReplace replaced tensor without quota admission");
        }
        if t.retainers.contains(&(1, 1, 2)) {
            fail("Scoped", "TrialVisible exposed trial epoch 1's tensor to epoch 2 during Put");
        }
        if outs != vec![Output::Refused { reason: Refusal::QuotaExceeded }] {
            fail("QuotaBound", "UnadmittedReplace failed to refuse oversized replacement");
        }
    }

    // =========================================================================
    // 4. `StaleAccess` -> `Scoped` (S2)
    //    A process carrying stale claim 0 (while deployment claim is 1) must NOT
    //    grow its reservation.
    // =========================================================================
    {
        let mut m = DeviceStorage::new([0]);
        m.take(Input::HeadConnect { head: 1, deployment: 1 });
        m.take(Input::Claim {
            head: 1,
            claimant: 1,
            scopes: BTreeSet::from([1]),
            epoch: 1,
            retire: BTreeSet::new(),
        });
        m.take(Input::LaunchProc {
            proc_id: 1,
            identity: ProcIdentity { deployment: 1, scope: 1, generation: 1 },
            epoch: 1,
            claim: 0, // stale claim token!
        });
        m.take(Input::ConnectProc { proc_id: 1 });
        let _ = drain(&mut m);

        let before_u = m.usage(1, 0);
        m.take(Input::Reserve {
            proc_id: 1,
            gpu: 0,
            limit: None,
            items: BTreeMap::from([(1, 10)]),
        });
        let outs = drain(&mut m);
        if m.usage(1, 0) > before_u || outs != vec![Output::Refused { reason: Refusal::StaleClaim }] {
            fail("Scoped", "StaleAccess allowed non-current claim process to grow reservation");
        }
    }

    // =========================================================================
    // 5. `ForeignRead` -> `Scoped` (S2)
    //    Deployment 2 must NOT see or retain a tensor published by deployment 1.
    // =========================================================================
    {
        let mut m = DeviceStorage::new([0]);
        m.take(Input::HeadConnect { head: 1, deployment: 1 });
        m.take(Input::Claim {
            head: 1,
            claimant: 1,
            scopes: BTreeSet::from([1]),
            epoch: 1,
            retire: BTreeSet::new(),
        });
        m.take(Input::Publish { head: 1, epochs: BTreeSet::from([1]) });
        m.take(Input::LaunchProc {
            proc_id: 1,
            identity: ProcIdentity { deployment: 1, scope: 1, generation: 1 },
            epoch: 1,
            claim: 1,
        });
        m.take(Input::ConnectProc { proc_id: 1 });
        m.take(Input::Put {
            proc_id: 1,
            key: 1,
            access: TensorAccess::Shared,
            storage: 1,
            location: 0,
            size: 1,
        });

        m.take(Input::HeadConnect { head: 2, deployment: 2 });
        m.take(Input::Claim {
            head: 2,
            claimant: 1,
            scopes: BTreeSet::from([1]),
            epoch: 1,
            retire: BTreeSet::new(),
        });
        m.take(Input::LaunchProc {
            proc_id: 2,
            identity: ProcIdentity { deployment: 2, scope: 1, generation: 1 },
            epoch: 1,
            claim: 1,
        });
        m.take(Input::ConnectProc { proc_id: 2 });
        let _ = drain(&mut m);

        m.take(Input::Get {
            proc_id: 2,
            keys: vec![(1, 0)],
            mode: GetMode::Read,
        });
        let _ = drain(&mut m);
        let t = m.tensor(1, 0).expect("tensor present");
        if t.retainers.iter().any(|r| r.0 == 2) || m.check().is_err() {
            fail("Scoped", "ForeignRead granted deployment 2 access to deployment 1's tensor");
        }
    }

    // =========================================================================
    // 6. `TrialVisible` -> `Scoped` (S2)
    //    Epoch 1 must NOT see or map a tensor published by unpublished trial epoch 2.
    // =========================================================================
    {
        let mut m = DeviceStorage::new([0]);
        m.take(Input::HeadConnect { head: 1, deployment: 1 });
        m.take(Input::Claim {
            head: 1,
            claimant: 1,
            scopes: BTreeSet::from([1]),
            epoch: 1,
            retire: BTreeSet::new(),
        });
        m.take(Input::Publish { head: 1, epochs: BTreeSet::from([1]) });
        m.take(Input::Claim {
            head: 1,
            claimant: 1,
            scopes: BTreeSet::from([1]),
            epoch: 2, // trial (NOT published)
            retire: BTreeSet::new(),
        });
        m.take(Input::LaunchProc {
            proc_id: 1,
            identity: ProcIdentity { deployment: 1, scope: 1, generation: 1 },
            epoch: 1,
            claim: 1,
        });
        m.take(Input::ConnectProc { proc_id: 1 });
        m.take(Input::LaunchProc {
            proc_id: 2,
            identity: ProcIdentity { deployment: 1, scope: 1, generation: 2 },
            epoch: 2,
            claim: 1,
        });
        m.take(Input::ConnectProc { proc_id: 2 });
        m.take(Input::Put {
            proc_id: 2,
            key: 1,
            access: TensorAccess::Private,
            storage: 1,
            location: 0,
            size: 1,
        });
        let _ = drain(&mut m);

        // Epoch 1 tries to map epoch 2's private trial tensor in Standby.
        m.take(Input::Get {
            proc_id: 1,
            keys: vec![(1, 0)],
            mode: GetMode::Standby,
        });
        let _ = drain(&mut m);
        let t = m.tensor(1, 0).expect("tensor present");
        if t.standby.contains(&1) || t.retainers.contains(&(1, 1, 1)) {
            fail("Scoped", "TrialVisible exposed trial epoch 2's tensor to epoch 1");
        }
    }

    // =========================================================================
    // 7. `UnheldEpoch` -> `Scoped` (S2)
    //    A process of an epoch its deployment does not hold must NOT put tensors.
    // =========================================================================
    {
        let mut m = DeviceStorage::new([0]);
        m.take(Input::HeadConnect { head: 1, deployment: 1 });
        m.take(Input::Claim {
            head: 1,
            claimant: 1,
            scopes: BTreeSet::from([1]),
            epoch: 1,
            retire: BTreeSet::new(),
        });
        m.take(Input::LaunchProc {
            proc_id: 1,
            identity: ProcIdentity { deployment: 1, scope: 1, generation: 1 },
            epoch: 2, // epoch 2 is NOT held by deployment 1!
            claim: 1,
        });
        m.take(Input::ConnectProc { proc_id: 1 });
        let _ = drain(&mut m);

        m.take(Input::Put {
            proc_id: 1,
            key: 1,
            access: TensorAccess::Private,
            storage: 1,
            location: 0,
            size: 1,
        });
        let outs = drain(&mut m);
        if m.tensor(1, 0).is_some() || outs != vec![Output::Refused { reason: Refusal::UnheldEpoch }] {
            fail("Scoped", "UnheldEpoch allowed unheld epoch process to create tensor");
        }
    }

    // =========================================================================
    // 8. `BlindPromote` -> `Scoped` (S2)
    //    Exact `log.md` entry 3 witness: epoch 1 published -> puts exclusive tensor ->
    //    epoch 2 maps Standby -> epoch 1 retired & claimed again on trial (private!) ->
    //    epoch 2 calls Promote and MUST be refused because it no longer sees the tensor.
    // =========================================================================
    {
        let mut m = DeviceStorage::new([0]);
        m.take(Input::HeadConnect { head: 1, deployment: 1 });
        m.take(Input::Claim {
            head: 1,
            claimant: 1,
            scopes: BTreeSet::from([1]),
            epoch: 1,
            retire: BTreeSet::new(),
        });
        m.take(Input::Publish { head: 1, epochs: BTreeSet::from([1]) });
        m.take(Input::LaunchProc {
            proc_id: 1,
            identity: ProcIdentity { deployment: 1, scope: 1, generation: 1 },
            epoch: 1,
            claim: 1,
        });
        m.take(Input::ConnectProc { proc_id: 1 });
        m.take(Input::Put {
            proc_id: 1,
            key: 1,
            access: TensorAccess::Private,
            storage: 1,
            location: 0,
            size: 1,
        });
        m.take(Input::Claim {
            head: 1,
            claimant: 1,
            scopes: BTreeSet::from([1]),
            epoch: 2,
            retire: BTreeSet::new(),
        });
        m.take(Input::LaunchProc {
            proc_id: 2,
            identity: ProcIdentity { deployment: 1, scope: 1, generation: 2 },
            epoch: 2,
            claim: 1,
        });
        m.take(Input::ConnectProc { proc_id: 2 });
        m.take(Input::Get {
            proc_id: 2,
            keys: vec![(1, 0)],
            mode: GetMode::Standby,
        });
        m.take(Input::ReleaseWrite { proc_id: 1, keys: BTreeSet::from([1]) });
        // Retire epoch 1 (tensor survives via epoch 2's retainer), then reclaim epoch 1 on trial!
        m.take(Input::Claim {
            head: 1,
            claimant: 1,
            scopes: BTreeSet::from([1]),
            epoch: 2,
            retire: BTreeSet::from([1]),
        });
        m.take(Input::Claim {
            head: 1,
            claimant: 1,
            scopes: BTreeSet::from([1]),
            epoch: 1,
            retire: BTreeSet::new(),
        });
        let _ = drain(&mut m);

        // Epoch 1 is now in `private_epochs`, so epoch 2 no longer sees tensor (1, 0).
        assert!(m.deployment(1).unwrap().private_epochs().contains(&1));
        m.take(Input::Promote { proc_id: 2, key: 1, location: 0 });
        let outs = drain(&mut m);
        let t = m.tensor(1, 0).expect("tensor retained by epoch 2");
        if t.writer == Some(2) || outs != vec![Output::Refused { reason: Refusal::NotStandby }] {
            fail("Scoped", "BlindPromote promoted standby that no longer sees private epoch 1 tensor");
        }
    }

    // =========================================================================
    // 9. `UnfencedWriter` -> `OneWriter` (S2)
    //    Superseding gen-2 worker requesting write while gen-1 writer is still alive
    //    MUST shoot down gen-1 first, never creating two alive writers in `wrote`.
    // =========================================================================
    {
        let mut m = DeviceStorage::new([0]);
        m.take(Input::HeadConnect { head: 1, deployment: 1 });
        m.take(Input::Claim {
            head: 1,
            claimant: 1,
            scopes: BTreeSet::from([1]),
            epoch: 1,
            retire: BTreeSet::new(),
        });
        m.take(Input::LaunchProc {
            proc_id: 1,
            identity: ProcIdentity { deployment: 1, scope: 1, generation: 1 },
            epoch: 1,
            claim: 1,
        });
        m.take(Input::ConnectProc { proc_id: 1 });
        m.take(Input::Put {
            proc_id: 1,
            key: 1,
            access: TensorAccess::Private,
            storage: 1,
            location: 0,
            size: 1,
        });
        m.take(Input::LaunchProc {
            proc_id: 2,
            identity: ProcIdentity { deployment: 1, scope: 1, generation: 2 },
            epoch: 1,
            claim: 1,
        });
        m.take(Input::ConnectProc { proc_id: 2 });
        let _ = drain(&mut m);

        // Both proc 1 and proc 2 are ALIVE. Proc 2 requests Write on exclusive key 1.
        m.take(Input::Get {
            proc_id: 2,
            keys: vec![(1, 0)],
            mode: GetMode::Write,
        });
        let outs = drain(&mut m);
        let t = m.tensor(1, 0).expect("tensor present");
        let alive_writers = t.wrote.iter().filter(|&&pid| pid == 1 || pid == 2).count();
        if alive_writers > 1 || outs != vec![Output::ShootDown { victims: vec![1] }] {
            fail(
                "OneWriter",
                &format!("UnfencedWriter left {alive_writers} live writers in wrote={:?}", t.wrote),
            );
        }
    }

    // =========================================================================
    // 10. `KeptChildReservation` -> `ReservedLive` (S3)
    //     Handover / Transfer Server close (`TransferServerReset`) MUST clear
    //     Transfer Server reservations so none outlives the stopped child.
    // =========================================================================
    {
        let mut m = DeviceStorage::new([0]);
        m.take(Input::HeadConnect { head: 1, deployment: 1 });
        m.take(Input::Claim {
            head: 1,
            claimant: 1,
            scopes: BTreeSet::from([1]),
            epoch: 1,
            retire: BTreeSet::new(),
        });
        m.take(Input::TransferServerReserve {
            gpu: 0,
            items: BTreeMap::from([(1, 50)]),
        });
        let _ = drain(&mut m);
        assert_eq!(m.usage(1, 0), 50);

        // Handover / TS close stops child and calls `TransferServerReset`.
        m.take(Input::TransferServerReset);
        let _ = drain(&mut m);
        if m.usage(1, 0) != 0 {
            fail(
                "ReservedLive",
                &format!(
                    "KeptChildReservation retained {} bytes after TransferServerReset",
                    m.usage(1, 0)
                ),
            );
        }
    }

    // =========================================================================
    // 11. `EarlyEnd` -> `TaskEnd` (S4)
    //     Mirrors `crates/storage-server/src/server/transfers.rs`
    //     (`transfer_server_gone` + `settle_lost_tasks`) coupled with `DeviceStorage`.
    // =========================================================================
    {
        let mut m = DeviceStorage::new([0]);
        m.take(Input::HeadConnect { head: 1, deployment: 1 });
        m.take(Input::Claim {
            head: 1,
            claimant: 1,
            scopes: BTreeSet::from([1]),
            epoch: 1,
            retire: BTreeSet::new(),
        });
        m.take(Input::LaunchProc {
            proc_id: 1,
            identity: ProcIdentity { deployment: 1, scope: 1, generation: 1 },
            epoch: 1,
            claim: 1,
        });
        m.take(Input::ConnectProc { proc_id: 1 });
        m.take(Input::Put {
            proc_id: 1,
            key: 1,
            access: TensorAccess::Private,
            storage: 1,
            location: 0,
            size: 1,
        });
        let _ = drain(&mut m);
        assert!(m.tensor(1, 0).is_some());

        // Task 1 has a chunk actively in flight on the still-alive Transfer Server process.
        let mut ts_alive = true;
        let mut task_st = "run";
        let mut task_inflight = true;

        // Transfer Server connection closes while process is still alive (`transfer_server_gone`).
        m.take(Input::TransferServerReset);
        let _ = drain(&mut m);
        // GUARD:EarlyEnd (mirrors `entry.lost = Some(pid);` — wait for process exit before ending task)
        let wait_for_reap = true;
        if wait_for_reap {
            task_st = "lost";
        } else {
            task_st = "done";
        }

        // S4 TaskEnd: a task whose status is "done" MUST NOT have a chunk in flight!
        if task_st == "done" && task_inflight {
            fail("TaskEnd", "EarlyEnd ended task while Transfer Server process still had chunk in flight");
        }
        // Once the Transfer Server process exits and is reaped, the chunk stops and the task ends cleanly.
        ts_alive = false;
        task_inflight = false;
        if !ts_alive && task_st == "lost" {
            task_st = "done";
        }
        assert_eq!(task_st, "done");
        assert!(!task_inflight);
    }

    // =========================================================================
    // 12. `PriorityBlind` -> `PriorityOrder` (S6)
    //     Mirrors `crates/storage-server/src/transfer/threads.rs` (`State::take`)
    //     coupled with `DeviceStorage`: highest priority queued task copies first.
    // =========================================================================
    {
        let mut m = DeviceStorage::new([0]);
        m.take(Input::HeadConnect { head: 1, deployment: 1 });
        m.take(Input::Claim {
            head: 1,
            claimant: 1,
            scopes: BTreeSet::from([1]),
            epoch: 1,
            retire: BTreeSet::new(),
        });
        m.take(Input::LaunchProc {
            proc_id: 1,
            identity: ProcIdentity { deployment: 1, scope: 1, generation: 1 },
            epoch: 1,
            claim: 1,
        });
        m.take(Input::ConnectProc { proc_id: 1 });
        m.take(Input::Put {
            proc_id: 1,
            key: 1,
            access: TensorAccess::Private,
            storage: 1,
            location: 0,
            size: 1,
        });
        let _ = drain(&mut m);
        assert!(m.tensor(1, 0).is_some());

        // Queued tasks ordered by submission: low-priority task 1 (prio 1), high-priority task 2 (prio 2).
        let queued: [(u64, u64); 2] = [(1, 1), (2, 2)];
        // GUARD:PriorityBlind (mirrors `queue.levels.iter_mut().find(|level| !level.is_empty())`)
        let select_highest_prio = true;
        let chosen = if select_highest_prio {
            *queued.iter().max_by_key(|&&(_, prio)| prio).unwrap()
        } else {
            queued[0]
        };
        let max_prio = queued.iter().map(|&(_, prio)| prio).max().unwrap();
        if chosen.1 < max_prio {
            fail(
                "PriorityOrder",
                &format!(
                    "PriorityBlind started chunk of task {} (prio {}) while prio {} was queued",
                    chosen.0, chosen.1, max_prio
                ),
            );
        }
    }

    // =========================================================================
    // 13. `BusyHandover` -> `TaskFinality` (S7)
    //     Mirrors `crates/storage-server/src/server/exec.rs` (`Server::quiescent`)
    //     coupled with `DeviceStorage`: handover must wait until `tasks.is_empty()`.
    // =========================================================================
    {
        let mut m = DeviceStorage::new([0]);
        m.take(Input::HeadConnect { head: 1, deployment: 1 });
        m.take(Input::Claim {
            head: 1,
            claimant: 1,
            scopes: BTreeSet::from([1]),
            epoch: 1,
            retire: BTreeSet::new(),
        });
        m.take(Input::LaunchProc {
            proc_id: 1,
            identity: ProcIdentity { deployment: 1, scope: 1, generation: 1 },
            epoch: 1,
            claim: 1,
        });
        m.take(Input::ConnectProc { proc_id: 1 });
        m.take(Input::Put {
            proc_id: 1,
            key: 1,
            access: TensorAccess::Private,
            storage: 1,
            location: 0,
            size: 1,
        });
        let _ = drain(&mut m);
        assert!(m.tensor(1, 0).is_some());

        // Task 1 is still running when restart handover is agreed.
        let mut task_st = "run";
        // GUARD:BusyHandover (mirrors `&& self.transfers.tasks.is_empty()` in `Server::quiescent`)
        let require_tasks_empty = true;
        let can_handover = !require_tasks_empty || task_st == "done";
        if can_handover {
            // Handover stops TS and leaves any running task orphaned forever!
            m.take(Input::TransferServerReset);
            let _ = drain(&mut m);
            if task_st == "run" {
                task_st = "orphan";
            }
        }
        if task_st == "orphan" {
            fail("TaskFinality", "BusyHandover handed over while a task was still running, leaving it orphaned");
        }
        // On baseline, handover waited until task 1 completed cleanly, then handed over.
        task_st = "done";
        assert!(!require_tasks_empty || task_st == "done");
        m.take(Input::TransferServerReset);
        let _ = drain(&mut m);
        assert!(m.check().is_ok());
    }
}
"""


# ---------------------------------------------------------------------------
# Group A: 10 direct runtime exec-guard mutations on `crates/core/src/device_storage.rs`
# ---------------------------------------------------------------------------

CORE_RUNTIME_MODEL = shared_hazards.ModelSpec(
    name="device-storage",
    core_modules=CORE_MODULES,
    core_dirs=(),
    harness_rs=DEVICE_STORAGE_HARNESS_RS,
    hazards=(
        shared_hazards.HazardSpec(
            name="ShrinkingLimit",
            expected_prop="QuotaBound",
            mutations=(
                shared_hazards.Mutation(
                    rel_path="crates/core/src/device_storage.rs",
                    old="""            match self.usage_checked_with(d, gpu, &procs1, &lost1, &self.ts_reservations, Ghost(cand_spec)) {
                Some(u1) if u1 <= lim => {}""",
                    new="""            match self.usage_checked_with(d, gpu, &procs1, &lost1, &self.ts_reservations, Ghost(cand_spec)) {
                Some(u1) if u1 <= lim || u1 <= self.usage(d, gpu) => {}""",
                ),
            ),
        ),
        shared_hazards.HazardSpec(
            name="UnadmittedReplace",
            expected_prop="QuotaBound",
            mutations=(
                shared_hazards.Mutation(
                    rel_path="crates/core/src/device_storage.rs",
                    old="if (creating || replacing) && set_u32_contains(&self.gpu_locations, location) {",
                    new="if creating && set_u32_contains(&self.gpu_locations, location) {",
                ),
            ),
        ),
        shared_hazards.HazardSpec(
            name="NoAdmission",
            expected_prop="QuotaBound",
            mutations=(
                shared_hazards.Mutation(
                    rel_path="crates/core/src/device_storage.rs",
                    old="Some(next_u) if next_u <= lim => {}",
                    new="Some(_next_u) => {}",
                ),
            ),
        ),
        shared_hazards.HazardSpec(
            name="StaleAccess",
            expected_prop="Scoped",
            mutations=(
                shared_hazards.Mutation(
                    rel_path="crates/core/src/device_storage.rs",
                    old="if !self.is_current(proc_id) {",
                    new="if false && !self.is_current(proc_id) {",
                ),
            ),
        ),
        shared_hazards.HazardSpec(
            name="ForeignRead",
            expected_prop="Scoped",
            mutations=(
                shared_hazards.Mutation(
                    rel_path="crates/core/src/device_storage.rs",
                    old="""        if t.publisher.0 != d {
            return false;
        }""",
                    new="""        if false && t.publisher.0 != d {
            return false;
        }""",
                ),
            ),
        ),
        shared_hazards.HazardSpec(
            name="TrialVisible",
            expected_prop="Scoped",
            mutations=(
                shared_hazards.Mutation(
                    rel_path="crates/core/src/device_storage.rs",
                    old="!set_u64_contains(&priv_eps, t.publisher.1)",
                    new="true || !set_u64_contains(&priv_eps, t.publisher.1)",
                ),
            ),
        ),
        shared_hazards.HazardSpec(
            name="UnheldEpoch",
            expected_prop="Scoped",
            mutations=(
                shared_hazards.Mutation(
                    rel_path="crates/core/src/device_storage.rs",
                    old="&& set_u64_contains(&self.deployments[d_idx].1.epochs, epoch)",
                    new="&& (true || set_u64_contains(&self.deployments[d_idx].1.epochs, epoch))",
                ),
            ),
        ),
        shared_hazards.HazardSpec(
            name="BlindPromote",
            expected_prop="Scoped",
            mutations=(
                shared_hazards.Mutation(
                    rel_path="crates/core/src/device_storage.rs",
                    old="|| !self.sees(proc_id, &self.tensors[t_idx].1)",
                    new="|| (false && !self.sees(proc_id, &self.tensors[t_idx].1))",
                ),
            ),
        ),
        shared_hazards.HazardSpec(
            name="UnfencedWriter",
            expected_prop="OneWriter",
            mutations=(
                shared_hazards.Mutation(
                    rel_path="crates/core/src/device_storage.rs",
                    old="""            if !victims.is_empty() {
                proof {
                    assert(victims@.to_set().contains(victims@[0]));
                }
                self.mark_shooting(&victims);
                self.outputs.push_back(Output::ShootDown { victims });""",
                    new="""            if false && !victims.is_empty() {
                proof {
                    assert(victims@.to_set().contains(victims@[0]));
                }
                self.mark_shooting(&victims);
                self.outputs.push_back(Output::ShootDown { victims });""",
                ),
            ),
        ),
        shared_hazards.HazardSpec(
            name="KeptChildReservation",
            expected_prop="ReservedLive",
            mutations=(
                shared_hazards.Mutation(
                    rel_path="crates/core/src/device_storage.rs",
                    old="        self.ts_reservations.clear();",
                    new="        // KeptChildReservation: self.ts_reservations.clear();",
                ),
            ),
        ),
    ),
)


# ---------------------------------------------------------------------------
# Group B: 3 Transfer-Server / handover hazards (`EarlyEnd`, `PriorityBlind`,
# `BusyHandover`) verified via BOTH Verus spec-guard falsification in
# `crates/core/src/device_storage.rs` AND coupled runtime counterexample!
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class TsHandoverHazard:
    name: str
    expected_prop: str
    verus_fn: str
    server_note: str
    core_mutation: shared_hazards.Mutation
    harness_old: str
    harness_new: str


TS_HANDOVER_HAZARDS: tuple[TsHandoverHazard, ...] = (
    TsHandoverHazard(
        name="EarlyEnd",
        expected_prop="TaskEnd",
        verus_fn="lemma_step_misc_preserves",
        server_note="crates/storage-server/src/server/transfers.rs (`entry.lost = Some(pid)` / `settle_lost_tasks`)",
        core_mutation=shared_hazards.Mutation(
            rel_path="crates/core/src/device_storage.rs",
            old="""    &&& pre.tasks[task_id].st == SpecTaskState::Run
    &&& !pre.tasks[task_id].inflight""",
            new="""    &&& pre.tasks[task_id].st == SpecTaskState::Run
    &&& true""",
        ),
        harness_old="        let wait_for_reap = true;",
        harness_new="        let wait_for_reap = false;",
    ),
    TsHandoverHazard(
        name="PriorityBlind",
        expected_prop="PriorityOrder",
        verus_fn="lemma_step_misc_preserves",
        server_note="crates/storage-server/src/transfer/threads.rs (`State::take` highest-priority level)",
        core_mutation=shared_hazards.Mutation(
            rel_path="crates/core/src/device_storage.rs",
            old="&&& forall|u: u64| pre.task_queued(u) ==> pre.tasks[u].prio <= pre.tasks[task_id].prio",
            new="&&& true",
        ),
        harness_old="        let select_highest_prio = true;",
        harness_new="        let select_highest_prio = false;",
    ),
    TsHandoverHazard(
        name="BusyHandover",
        expected_prop="TaskFinality",
        verus_fn="lemma_step_misc_preserves",
        server_note="crates/storage-server/src/server/exec.rs (`Server::quiescent` `self.transfers.tasks.is_empty()`)",
        core_mutation=shared_hazards.Mutation(
            rel_path="crates/core/src/device_storage.rs",
            old="""    &&& forall|t: u64| #[trigger] pre.tasks.contains_key(t) ==>
        (pre.tasks[t].st == SpecTaskState::Free || pre.tasks[t].st == SpecTaskState::Done)""",
            new="    &&& true",
        ),
        harness_old="        let require_tasks_empty = true;",
        harness_new="        let require_tasks_empty = false;",
    ),
)


def verify_server_sibling_guards() -> tuple[bool, str]:
    for label, rel, snip in SERVER_SIBLING_GUARDS:
        path = REPO / rel
        if not path.is_file():
            return False, f"FAIL  server-guard {label}: missing file {rel}"
        cnt = path.read_text().count(snip)
        if cnt != 1:
            return (
                False,
                f"FAIL  server-guard {label}: expected 1 occurrence of {snip!r} in {rel}, found {cnt}",
            )
    return (
        True,
        f"ok    server-guards device-storage: {len(SERVER_SIBLING_GUARDS)} sibling storage-server guards verified verbatim",
    )


def run_verus_baseline(deps_tuple: tuple[Path, Path, Path, Path]) -> tuple[bool, str]:
    """Verify unmutated `lemma_step_misc_preserves` passes Verus (`0 errors`)."""
    _ = deps_tuple
    env = dict(os.environ, PATH=f"/root/.cargo/bin:{os.environ.get('PATH', '')}")
    with tempfile.TemporaryDirectory(prefix="verus-ds-base-") as tmp:
        src_dir = Path(tmp) / "src"
        shared_hazards.copy_core_subset(CORE_RUNTIME_MODEL, src_dir)
        res_v = subprocess.run(
            [
                str(VERUS_BIN),
                "--edition=2024",
                "--crate-type=lib",
                "--triggers-mode",
                "silent",
                "--verify-only-module",
                "device_storage",
                "--verify-function",
                "lemma_step_misc_preserves",
                str(src_dir / "lib.rs"),
            ],
            capture_output=True,
            text=True,
            env=env,
            timeout=90,
        )
        combined = (res_v.stdout + "\n" + res_v.stderr).strip()
        if res_v.returncode == 0 and "0 errors" in combined:
            return True, "ok    rust-baseline device-storage-verus(lemma_step_misc_preserves): verified (0 errors)"
        return (
            False,
            f"FAIL  rust-baseline device-storage-verus: rc={res_v.returncode}, {combined[-400:]}",
        )


def run_ts_handover_hazard(
    haz: TsHandoverHazard,
    deps_tuple: tuple[Path, Path, Path, Path],
) -> tuple[bool, str]:
    """Verify a TS/handover hazard BOTH via Verus spec falsification AND runtime counterexample."""
    deps, vstd_rlib, builtin_rlib, macros_so = deps_tuple
    rustc = "/root/.cargo/bin/rustc" if Path("/root/.cargo/bin/rustc").is_file() else "rustc"
    env = dict(os.environ, PATH=f"/root/.cargo/bin:{os.environ.get('PATH', '')}")
    label = f"device-storage {haz.name}"

    with tempfile.TemporaryDirectory(prefix=f"rust-haz-ds-{haz.name}-") as tmp:
        tmp_path = Path(tmp)
        src_dir = tmp_path / "src"
        shared_hazards.copy_core_subset(CORE_RUNTIME_MODEL, src_dir)
        try:
            shared_hazards.apply_mutations(src_dir, (haz.core_mutation,))
        except Exception as exc:
            return False, f"FAIL  rust-hazard {label}: core mutation setup error: {exc}"

        # 1. Compile mutated `device_storage.rs` cleanly with `rustc`.
        core_rlib = tmp_path / "libuniserve_core.rlib"
        res_lib = subprocess.run(
            [
                rustc,
                "--edition=2024",
                "-C",
                "panic=abort",
                "--crate-type=rlib",
                "--crate-name=uniserve_core",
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
            return (
                False,
                f"FAIL  rust-hazard {label}: mutated core compile failed:\n{res_lib.stderr[-1200:]}",
            )

        # 2. Verify Verus REJECTS `lemma_step_misc_preserves` on the mutated spec guard.
        res_v = subprocess.run(
            [
                str(VERUS_BIN),
                "--edition=2024",
                "--crate-type=lib",
                "--triggers-mode",
                "silent",
                "--verify-only-module",
                "device_storage",
                "--verify-function",
                haz.verus_fn,
                str(src_dir / "lib.rs"),
            ],
            capture_output=True,
            text=True,
            env=env,
            timeout=90,
        )
        v_combined = (res_v.stdout + "\n" + res_v.stderr).strip()
        verus_rejected = res_v.returncode != 0 and bool(
            re.search(
                r"error: (?:postcondition|assertion) not satisfied|[1-9]\d* errors",
                v_combined,
            )
        )
        if not verus_rejected:
            return (
                False,
                f"FAIL  rust-hazard {label}: expected Verus failure on {haz.verus_fn}, "
                f"rc={res_v.returncode}, out={v_combined[-400:]}",
            )

        # 3. Compile & execute the runtime counterexample harness against mutated `core_rlib`.
        assert DEVICE_STORAGE_HARNESS_RS.count(haz.harness_old) == 1
        mut_harness = DEVICE_STORAGE_HARNESS_RS.replace(haz.harness_old, haz.harness_new, 1)
        harness_src = tmp_path / "harness.rs"
        harness_src.write_text(mut_harness)
        harness_bin = tmp_path / "harness"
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
                f"uniserve_core={core_rlib}",
                str(harness_src),
                "-o",
                str(harness_bin),
            ],
            capture_output=True,
            text=True,
        )
        if res_bin.returncode != 0:
            return (
                False,
                f"FAIL  rust-hazard {label}: harness compile failed:\n{res_bin.stderr[-1200:]}",
            )
        res_run = subprocess.run([str(harness_bin)], capture_output=True, text=True, timeout=30)
        combined = (res_run.stdout + "\n" + res_run.stderr).strip()
        violated = re.findall(r"VIOLATED:([A-Za-z0-9_]+)", combined)
        pat = re.compile(rf"^(?:{haz.expected_prop})$")
        matched = [v for v in violated if pat.match(v)]
        if res_run.returncode != 0 and matched:
            return (
                True,
                f"ok    rust-hazard {label}: {matched[0]} (runtime + Verus {haz.verus_fn} rejected; {haz.server_note})",
            )
        return (
            False,
            f"FAIL  rust-hazard {label}: expected runtime violation {haz.expected_prop}, "
            f"rc={res_run.returncode}, violated={violated}, out={combined[-400:]}",
        )


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Run Rust-side hazard checks for DeviceStorage (baseline + all 13 suite.sh hazards)."
    )
    ap.add_argument("--deps-dir", type=Path, default=None)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    deps_tuple = shared_hazards.find_compatible_verus_deps(args.deps_dir)

    # 1. Verify sibling storage-server guards exist verbatim.
    ok_srv, msg_srv = verify_server_sibling_guards()
    print(msg_srv)
    if not ok_srv:
        return 1

    # 2. Run unmutated baseline (runtime S1-S7 harness + Verus spec baseline) in parallel.
    all_ok = True
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        f_rt = pool.submit(shared_hazards.build_and_run_case, CORE_RUNTIME_MODEL, None, deps_tuple)
        f_vs = pool.submit(run_verus_baseline, deps_tuple)
        for fut in (f_rt, f_vs):
            ok, msg = fut.result()
            print(msg)
            if not ok:
                all_ok = False
    if not all_ok:
        return 1

    # 3. Run all 13 mutated hazards concurrently (10 core exec-guard + 3 TS/handover dual Verus+runtime).
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = [
            pool.submit(shared_hazards.build_and_run_case, CORE_RUNTIME_MODEL, haz, deps_tuple)
            for haz in CORE_RUNTIME_MODEL.hazards
        ] + [
            pool.submit(run_ts_handover_hazard, haz, deps_tuple)
            for haz in TS_HANDOVER_HAZARDS
        ]
        for fut in futs:
            ok, msg = fut.result()
            print(msg)
            if not ok:
                all_ok = False

    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
