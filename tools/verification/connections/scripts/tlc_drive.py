#!/usr/bin/env python3
# ruff: noqa: E501
"""Bidirectional TLC -> Rust replay driver for `Connections`.

Generates genuine TLA+ behaviours from `Connections.tla` via `tlc_sim.simulate`
on `MC_Stream`, `MC_Recovery`, and `MC_MultiRecovery`, compiles a Rust driver
directly against the shipped Verus-verified `core/src/connections.rs`,
drives `Connections` through `Machine::take` and `drain(&mut m)` for every TLA+
action, and asserts item-for-item identical `Vec<Output>`, full post-state
agreement, and `m.invariants_hold()` at every step.

Usage:
    tlc_drive.py [--seed S] [--deps-dir DIR]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
VERIF_DIR = HERE.parents[1]
sys.path = [str(VERIF_DIR)] + [
    p for p in sys.path if Path(p or ".").resolve() != HERE
]

import rust_hazards as shared_rust_hazards  # noqa: E402
import tlc_drive as shared_tlc_drive  # noqa: E402

CONNECTIONS_DRIVER_RS = (
    shared_tlc_drive.RUST_JSON_PARSER + (HERE / "driver.rs").read_text()
)

CONNECTIONS_REPLAY = shared_tlc_drive.ReplaySpec(
    name="connections",
    model_dir="tools/verification/connections",
    configs=(
        ("MC_Stream", 25, 35),
        ("MC_Recovery", 30, 40),
        ("MC_MultiRecovery", 30, 40),
    ),
    roots=("connections",),
    driver_rs=CONNECTIONS_DRIVER_RS,
)


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Drive shipped Rust Connections machine from TLC behaviours."
    )
    ap.add_argument("--seed", type=int, default=12345)
    ap.add_argument("--deps-dir", type=Path, default=None)
    args = ap.parse_args()

    deps_tuple = shared_rust_hazards.find_compatible_verus_deps(args.deps_dir)
    return shared_tlc_drive.run_replay_model(
        CONNECTIONS_REPLAY, deps_tuple, args.seed
    )


if __name__ == "__main__":
    raise SystemExit(main())
