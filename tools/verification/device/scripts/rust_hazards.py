#!/usr/bin/env python3
"""Dual-side Rust hazard verification for the `device` model.

1. Reuses `tools/verification/rust_hazards.py` to compile `core/src/device.rs`
   plus standalone `harness.rs` (zero embedded Rust string blobs) against
   cached Verus deps, asserting the unmutated baseline passes and every
   single-guard mutation violates its exact `Device.tla` safety property.
2. Verifies shipped backend sibling guards whose regressions broke live
   `DeviceLedger` runs (`BetweenBatchesScope`, `ObservedAfterRefusal`,
   `PendingBatchEnd`).

Usage:
    tools/verification/device/scripts/rust_hazards.py [--deps-dir DIR]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
VERIF_ROOT = HERE.parents[1]
REPO = VERIF_ROOT.parents[1]
sys.path.insert(0, str(VERIF_ROOT))

import rust_hazards as rh  # noqa: E402

HARNESS_RS = (HERE / "harness.rs").read_text(encoding="utf-8")


def _dev(old: str, new: str, count: int = 1) -> rh.Mutation:
    return rh.Mutation("core/src/device.rs", old, new, count)


DEVICE_MODEL = rh.ModelSpec(
    name="device",
    roots=("device",),
    harness_rs=HARNESS_RS,
    hazards=(
        rh.HazardSpec(
            name="UnawaitedWork",
            expected_prop=r"ReportCovers",
            mutations=(
                _dev(
                    "if ranked && last < use_.batch && use_.batch <= n "
                    "&& use_.pos >= self.observed[use_.stream] {",
                    "if false && ranked && last < use_.batch "
                    "&& use_.batch <= n "
                    "&& use_.pos >= self.observed[use_.stream] {",
                ),
            ),
        ),
        rh.HazardSpec(
            name="UnorderedReuse",
            expected_prop=r"NoRace",
            mutations=(
                _dev(
                    "if other.stream != s && other.range == x "
                    "&& (other.write || w) && !self.known(s, other) {",
                    "if false && other.stream != s && other.range == x "
                    "&& (other.write || w) && !self.known(s, other) {",
                    2,
                ),
            ),
        ),
        rh.HazardSpec(
            name="MissingLease",
            expected_prop=r"NoUnmappedUse",
            mutations=(_dev("if !leased {", "if false && !leased {"),),
        ),
        rh.HazardSpec(
            name="EarlyReturn",
            expected_prop=r"NoUnmappedUse",
            mutations=(
                _dev(
                    "if held && use_.pos >= self.observed[use_.stream] {",
                    "if false && held "
                    "&& use_.pos >= self.observed[use_.stream] {",
                ),
            ),
        ),
        rh.HazardSpec(
            name="ReleaseOnMessage",
            expected_prop=r"NoUnmappedUse",
            mutations=(
                _dev(
                    "if rec.range == x {",
                    "if false && rec.range == x {",
                ),
            ),
        ),
        rh.HazardSpec(
            name="ReissueLive",
            expected_prop=r"NoUnmappedUse",
            mutations=(
                _dev(
                    "if !range.direct "
                    "|| !matches!(range.mapping, Mapping::Free) {",
                    "if !range.direct {",
                ),
            ),
        ),
        rh.HazardSpec(
            name="RemapUnobserved",
            expected_prop=r"NoUnmappedUse",
            mutations=(
                _dev(
                    "if other.pos >= self.observed[other.stream] {",
                    "if false && other.pos >= self.observed[other.stream] {",
                    2,
                ),
            ),
        ),
        rh.HazardSpec(
            name="ReadUnwritten",
            expected_prop=r"NoUninitRead",
            mutations=(
                _dev(
                    "if !w && last.is_none() {",
                    "if false && !w && last.is_none() {",
                ),
            ),
        ),
        rh.HazardSpec(
            name="StaleContents",
            expected_prop=r"NoUninitRead",
            mutations=(
                _dev(
                    "self.set_range(x, RangeRecord "
                    "{ epoch: range.epoch + 1, written: None, ..range });",
                    "self.set_range(x, RangeRecord "
                    "{ epoch: range.epoch + 1, ..range });",
                ),
            ),
        ),
        rh.HazardSpec(
            name="PartialFill",
            expected_prop=r"NoUninitRead",
            mutations=(
                _dev(
                    "if w && f {\n            let mut range = self.ranges[x];",
                    "if w {\n            let mut range = self.ranges[x];",
                ),
            ),
        ),
        rh.HazardSpec(
            name="GiveBackUncleared",
            expected_prop=r"NoStaleEntry",
            mutations=(
                _dev(
                    "if self.tbl_refs[u] != 0 {",
                    "if false && self.tbl_refs[u] != 0 {",
                ),
            ),
        ),
        rh.HazardSpec(
            name="UnmapEarly",
            expected_prop=r"NoStaleEntry",
            mutations=(
                _dev(
                    "if id < stamp && use_.tables "
                    "&& use_.pos >= self.observed[use_.stream] {",
                    "if false && id < stamp && use_.tables "
                    "&& use_.pos >= self.observed[use_.stream] {",
                ),
            ),
        ),
        rh.HazardSpec(
            name="GrowWhileNamed",
            expected_prop=r"NoStaleEntry",
            mutations=(
                _dev(
                    "if self.tbl_refs[u] != 0 || self.dtbl_refs[u] != 0 {",
                    "if self.tbl_refs[u] != 0 {",
                ),
            ),
        ),
    ),
)

# Shipped backend sibling guards enforcing the DeviceModel boundary.
BACKEND_GUARDS: tuple[tuple[str, str, str], ...] = (
    (
        "BetweenBatchesScope",
        "backends/engine/src/worker/thread.rs",
        "self.end(end);\n"
        "                    if is_batch {\n"
        "                        self.collect_counts(&mut value.0);\n"
        "                    }",
    ),
    (
        "ObservedAfterRefusal",
        "backends/platform/src/trace.rs",
        "pub fn try_observe(point: u64) -> crate::Result<()> {\n"
        "    if point == 0 {\n"
        "        return Ok(());\n"
        "    }\n"
        "    apply_model_observed(",
    ),
    (
        "PendingBatchEnd",
        "backends/engine/src/worker/sequences.rs",
        "pub fn ended(&self, rank: usize, batch: Done<BatchEnd>)",
    ),
)


def verify_backend_guards() -> int:
    """Confirm each shipped engine/platform sibling guard exists uniquely."""
    fails = 0
    for name, rel_path, snippet in BACKEND_GUARDS:
        path = REPO / rel_path
        text = path.read_text(encoding="utf-8")
        count = text.count(snippet)
        if count != 1:
            print(
                f"FAIL  guard {name}: expected 1 occurrence in "
                f"{rel_path}, found {count}"
            )
            fails += 1
        else:
            print(f"ok    guard {name}: verified in {rel_path}")
    return fails


def main() -> int:
    """Run all `device` Rust-side hazard mutations and backend guard checks."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--deps-dir", type=Path, default=None)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    deps = rh.find_compatible_verus_deps(args.deps_dir)
    rc = rh.run_model(DEVICE_MODEL, deps, workers=args.workers)
    guard_fails = verify_backend_guards()
    return 1 if (rc != 0 or guard_fails != 0) else 0


if __name__ == "__main__":
    raise SystemExit(main())
