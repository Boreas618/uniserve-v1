#!/usr/bin/env python3
"""Dual-side Rust hazard verification for the `graph-lease` model.

Compiles shipped `core/src/graph_lease/{mod,lifecycle,capture,gate}.rs` plus
standalone `harness.rs` against cached Verus deps, asserting the unmutated
baseline passes and every one of the 11 single-guard mutations violates its
exact `GraphLease.tla` safety property.

Usage:
    tools/verification/graph-lease/scripts/rust_hazards.py [--deps-dir DIR]
        [--workers N]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
VERIF_ROOT = HERE.parents[1]
sys.path.insert(0, str(VERIF_ROOT))

import rust_hazards as rh  # noqa: E402

HARNESS_RS = (HERE / "harness.rs").read_text(encoding="utf-8")


def _lc(old: str, new: str, count: int = 1) -> rh.Mutation:
    return rh.Mutation("core/src/graph_lease/lifecycle.rs", old, new, count)


def _cap(old: str, new: str, count: int = 1) -> rh.Mutation:
    return rh.Mutation("core/src/graph_lease/capture.rs", old, new, count)


def _gate(old: str, new: str, count: int = 1) -> rh.Mutation:
    return rh.Mutation("core/src/graph_lease/gate.rs", old, new, count)


MISSING_LEASE_HDR = (
    "// Guard (`MissingLease`): every range addressed by the captured graph"
    " must be leased.\n"
)
EARLY_DROP_HDR = (
    "// Guard (`EarlyDrop`): leases may return only after the drop's stream"
    " point is observed.\n"
)
IGNORE_LEASES_HDR = (
    "// Guard (`IgnoreLeases`): never unmap while any graph holds a lease of"
    " this range.\n"
)
RETARGET_LEASE_HDR = (
    "// Guard (`RetargetDropsLease`): retargeted graph MUST inherit every"
    " lease from source.\n"
)
UNEXAMINED_COMMIT_HDR = (
    "// Guard (`UnexaminedLeakedAtCommit`): evict unexamined cold buckets of"
    " older gens.\n"
)
DRAIN_WORK_HDR = (
    "// Guard (`DrainBeforeWorkDropped`): never complete a drain while any"
    " lease of `g`\n"
    "            // remains held in active work, queued work, stash, or"
    " default instances.\n"
)
RENEW_PREEMPT_HDR = (
    "// Priority 1: high-priority `Renew` always preempts background cold"
    " captures.\n"
)

GRAPH_LEASE_MODEL = rh.ModelSpec(
    name="graph-lease",
    roots=("graph_lease",),
    harness_rs=HARNESS_RS,
    hazards=(
        rh.HazardSpec(
            name="MissingLease",
            expected_prop=r"NoUnmappedUse",
            mutations=(
                _lc(
                    MISSING_LEASE_HDR
                    + "            let _ = self.graph_leases"
                    + ".insert((gid, r), true);",
                    MISSING_LEASE_HDR
                    + "            if i > 0 { let _ = self.graph_leases"
                    + ".insert((gid, r), true); }",
                ),
            ),
        ),
        rh.HazardSpec(
            name="EarlyDrop",
            expected_prop=r"NoUnmappedUse",
            mutations=(
                _lc(
                    EARLY_DROP_HDR + "        if !rec.observed {",
                    EARLY_DROP_HDR + "        if false && !rec.observed {",
                ),
            ),
        ),
        rh.HazardSpec(
            name="IgnoreLeases",
            expected_prop=r"NoUnmappedUse",
            mutations=(
                _lc(
                    IGNORE_LEASES_HDR
                    + "        if self.is_range_leased(range) {",
                    IGNORE_LEASES_HDR
                    + "        if false && self.is_range_leased(range) {",
                ),
            ),
        ),
        rh.HazardSpec(
            name="RetargetDropsLease",
            expected_prop=r"RetargetLeaseInherited|NoUnmappedUse",
            mutations=(
                _lc(
                    RETARGET_LEASE_HDR
                    + "            let _ = self.graph_leases"
                    + ".insert((dst_gid, r), true);",
                    RETARGET_LEASE_HDR
                    + "            if false { let _ = self.graph_leases"
                    + ".insert((dst_gid, r), true); }",
                ),
            ),
        ),
        rh.HazardSpec(
            name="StaleBackgroundInstall",
            expected_prop=r"NoStaleInstallAfterCancel",
            mutations=(
                _cap(
                    "if self.is_bg_cancelled(generation) {\n"
                    "            return StashOutcome::DroppedCancelled;",
                    "if false && self.is_bg_cancelled(generation) {\n"
                    "            return StashOutcome::DroppedCancelled;",
                ),
            ),
        ),
        rh.HazardSpec(
            name="UnexaminedLeakedAtCommit",
            expected_prop=r"UnexaminedEvictedOnCommit",
            mutations=(
                _lc(
                    UNEXAMINED_COMMIT_HDR
                    + "            let stale_unexamined ="
                    + " self.unexamined.contains_key(&k.0) && k.1 != number;",
                    UNEXAMINED_COMMIT_HDR
                    + "            let stale_unexamined = false &&"
                    + " self.unexamined.contains_key(&k.0) && k.1 != number;",
                ),
            ),
        ),
        rh.HazardSpec(
            name="UnexaminedUsedAsTrial",
            expected_prop=r"UnexaminedNeverServedAsTrial",
            mutations=(
                _lc(
                    "if matches!(self.phase, Phase::Trial)\n"
                    "            && top == self.serving\n"
                    "            && self.unexamined.contains_key(&bucket)",
                    "if false && matches!(self.phase, Phase::Trial)\n"
                    "            && top == self.serving\n"
                    "            && self.unexamined.contains_key(&bucket)",
                ),
            ),
        ),
        rh.HazardSpec(
            name="DrainBeforeWorkDropped",
            expected_prop=r"NoUnmapWhileCaptureHoldsLease",
            mutations=(
                _cap(
                    DRAIN_WORK_HDR
                    + "            if self.retired.contains_key(&g)"
                    + " && !self.gen_lease_held(g) {",
                    DRAIN_WORK_HDR
                    + "            if self.retired.contains_key(&g)"
                    + " && (true || !self.gen_lease_held(g)) {",
                ),
            ),
        ),
        rh.HazardSpec(
            name="GateMutualExclusionBroken",
            expected_prop=r"GateMutualExclusion",
            mutations=(
                _gate(
                    "pub const fn can_enter_a(&self) -> (res: bool)\n"
                    "        ensures\n"
                    "            res <==> self.spec_can_enter_a(),\n"
                    "    {\n"
                    "        self.active_b == 0"
                    " && !(self.waiters_b > 0 && !self.prefer_a)\n"
                    "    }",
                    "pub const fn can_enter_a(&self) -> (res: bool)\n"
                    "        ensures\n"
                    "            res <==> self.spec_can_enter_a(),\n"
                    "    {\n"
                    "        true"
                    " && !(self.waiters_b > 0 && !self.prefer_a)\n"
                    "    }",
                ),
            ),
        ),
        rh.HazardSpec(
            name="LockOrderInversion",
            expected_prop=r"LockOrderAcyclic",
            mutations=(
                _gate(
                    "if self.driver_op_depth > 0 {\n"
                    "            return Err(GateError::TierOrderInversion);\n"
                    "        }",
                    "if false && self.driver_op_depth > 0 {\n"
                    "            return Err(GateError::TierOrderInversion);\n"
                    "        }",
                    2,
                ),
            ),
        ),
        rh.HazardSpec(
            name="ColdCaptureBlocksRenew",
            expected_prop=r"RenewPreemptsColdCapture",
            mutations=(
                _cap(
                    RENEW_PREEMPT_HDR
                    + "        if !self.renew_pending.is_empty() {",
                    RENEW_PREEMPT_HDR
                    + "        if false && !self.renew_pending.is_empty() {",
                ),
            ),
        ),
    ),
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--deps-dir", type=Path, default=None)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    deps = rh.find_compatible_verus_deps(args.deps_dir)
    return rh.run_model(GRAPH_LEASE_MODEL, deps, workers=args.workers)


if __name__ == "__main__":
    raise SystemExit(main())
