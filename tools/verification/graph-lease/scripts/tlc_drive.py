#!/usr/bin/env python3
"""Bidirectional TLC -> Rust cross-check driver for `core/src/graph_lease/`.

Generates genuine TLC simulated behaviours across all four `GraphLease.tla`
configurations (`MC_GraphLease`, `MC_Lifecycle`, `MC_Capture`, `MC_Gate`),
compiles `scripts/driver.rs` against shipped `hlse-core` via Cargo, replays
every action into `GraphLifecycle`, `CaptureCoordinator`, and the production
`BipartiteGate` + `ThreadLockState` transitions, and asserts exact post-state
agreement at every step.

Usage:
    tools/verification/graph-lease/scripts/tlc_drive.py [--seed S]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
VERIF_DIR = HERE.parents[1]
if str(VERIF_DIR) not in sys.path:
    sys.path.insert(0, str(VERIF_DIR))

import tlc_drive  # noqa: E402

DRIVER_RS = (HERE / "driver.rs").read_text(encoding="utf-8")

SPEC = tlc_drive.ReplaySpec(
    name="graph-lease",
    model_dir="tools/verification/graph-lease",
    configs=(
        ("MC_GraphLease", 30, 35),
        ("MC_Lifecycle", 30, 35),
        ("MC_Capture", 30, 35),
        ("MC_Gate", 30, 35),
    ),
    driver_rs=DRIVER_RS,
)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, default=12345)
    args = ap.parse_args()

    return tlc_drive.run_replay_model(SPEC, seed=args.seed)


if __name__ == "__main__":
    raise SystemExit(main())
