#!/usr/bin/env python3
"""Dual-side Rust hazard verification for the KV data plane (`KvPlane.tla`).

1. Reuses `tools/verification/rust_hazards.py` to compile `core/src/{key,
   buffer_pool}` plus standalone `harness.rs` (zero embedded Rust string blobs),
   asserting the unmutated baseline passes and each single-guard mutation
   violates its expected `KvPlane.tla` property (`D1`, `D4`, `D8`).
2. Checks shipped `storage-server` and `core/src/contexts/` sibling guards for
   cross-rank resharding (`SameRank`), Mooncake layout naming (`LayoutBlind`),
   and unkeyed tail separation (`KeyedTail`).

Usage:
    tools/verification/data-plane/scripts/rust_hazards.py [--deps-dir DIR]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
VERIF_ROOT = HERE.parents[1]
REPO = VERIF_ROOT.parents[1]
sys.path.insert(0, str(VERIF_ROOT))

import hazards_lib as rh  # noqa: E402

HARNESS_RS = (HERE / "harness.rs").read_text(encoding="utf-8")

DATA_PLANE_MODEL = rh.ModelSpec(
    name="data-plane",
    roots=("key", "buffer_pool"),
    harness_rs=HARNESS_RS,
    hazards=(
        rh.HazardSpec(
            name="SeedlessKey",
            expected_prop=r"D1",
            mutations=(
                rh.Mutation(
                    "core/src/key.rs",
                    '    let mut digest = Digest::new(b"hlse-page-root");\n'
                    "    digest.bytes(&seed.0);",
                    '    let mut digest = Digest::new(b"hlse-page-root");\n'
                    "    let _ = &seed.0;",
                ),
            ),
        ),
        rh.HazardSpec(
            name="IsolationBlind",
            expected_prop=r"D1",
            mutations=(
                rh.Mutation(
                    "core/src/key.rs",
                    "        Some(key) => {\n"
                    "            digest.number(1);\n"
                    "            digest.number(key);\n"
                    "        }",
                    "        Some(_key) => {\n"
                    "            digest.number(1);\n"
                    "        }",
                ),
            ),
        ),
        rh.HazardSpec(
            name="WriterBlind",
            expected_prop=r"D1",
            mutations=(
                rh.Mutation(
                    "core/src/key.rs",
                    "    digest.bytes(&identity.0);\n"
                    "    digest.bytes(writer_digest);",
                    "    digest.bytes(&identity.0);\n"
                    "    let _ = writer_digest;",
                ),
            ),
        ),
        rh.HazardSpec(
            name="Unfenced",
            expected_prop=r"D1",
            mutations=(
                rh.Mutation(
                    "core/src/buffer_pool/lends.rs",
                    "                let _ = "
                    "self.borrows_insert(held_by, held);",
                    "                let _ = "
                    "self.borrows_insert(held_by, held);\n"
                    "                let _ = self.release_borrow(held_by);",
                ),
            ),
        ),
        rh.HazardSpec(
            name="UnleasedHold",
            expected_prop=r"D8",
            mutations=(
                rh.Mutation(
                    "core/src/buffer_pool/lends.rs",
                    "            if self.handoffs.lends.val_at(i).0 <= now {",
                    "            if false && self.handoffs.lends.val_at(i).0 <= now {",
                ),
            ),
        ),
        rh.HazardSpec(
            name="EarlyRelease",
            expected_prop=r"D4",
            mutations=(
                rh.Mutation(
                    "core/src/buffer_pool/lends.rs",
                    "        if self.handoffs.lends_find(client, owner).is_none() {\n"
                    "            return None;\n"
                    "        }",
                    "        if false && "
                    "self.handoffs.lends_find(client, owner).is_none() {\n"
                    "            return None;\n"
                    "        }",
                ),
            ),
        ),
        rh.HazardSpec(
            name="StaleCarriedAfterLease",
            expected_prop=r"NoStaleCarryReuse",
            mutations=(
                rh.Mutation(
                    "core/src/buffer_pool/pages.rs",
                    "                            if "
                    "(prev.0 != lessee.0 || prev.1 != lessee.1) "
                    "&& self.topology.sessions_find(prev.0).is_some() {",
                    "                            if false && "
                    "(prev.0 != lessee.0 || prev.1 != lessee.1) "
                    "&& self.topology.sessions_find(prev.0).is_some() {",
                ),
            ),
        ),
        rh.HazardSpec(
            name="SameReprImportDedup",
            expected_prop=r"SameReprImportCommit",
            mutations=(
                rh.Mutation(
                    "core/src/buffer_pool/lends.rs",
                    "                !bytes32_eq("
                    "&wanted_repr.0, &lender_repr.0)\n"
                    "                    || !bytes32_eq("
                    "&wanted_repr.1, &lender_repr.1)",
                    "                let _ = (&wanted_repr, &lender_repr);\n"
                    "                true",
                ),
            ),
        ),
    ),
)

def main() -> int:
    """Run all `data-plane` Rust-side hazard mutations."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--deps-dir", type=Path, default=None)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    deps = rh.find_compatible_verus_deps(args.deps_dir)
    return rh.run_model(DATA_PLANE_MODEL, deps, workers=args.workers)


if __name__ == "__main__":
    raise SystemExit(main())
