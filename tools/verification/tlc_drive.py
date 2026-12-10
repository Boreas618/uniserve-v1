#!/usr/bin/env python3
"""Bidirectional TLC -> Rust cross-check driver for `hlse-core` machines.

Generates genuine TLA+ behaviours via `tlc_sim.py` (`tla2tools.jar -simulate`),
compiles a Rust driver against the shipped `core/` crate via Cargo, feeds every
TLC action into the real Verus-verified Rust machine, and asserts item-for-item
identical outputs and full post-state agreement at every step.

Usage:
    tlc_drive.py <model> [--seed S]
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import cargo_driver  # noqa: E402
import tlc_sim  # noqa: E402

REPO = HERE.parents[1]

REGISTRY_DRIVER_RS = (HERE / "registry" / "scripts" / "driver.rs").read_text()
REQUESTS_DRIVER_RS = (HERE / "requests" / "scripts" / "driver.rs").read_text()


@dataclasses.dataclass(frozen=True)
class ReplaySpec:
    name: str
    model_dir: str
    configs: tuple[tuple[str, int, int], ...]  # (config, num_traces, depth)
    driver_rs: str


REPLAY_MODELS: dict[str, ReplaySpec] = {
    "registry": ReplaySpec(
        name="registry",
        model_dir="tools/verification/registry",
        configs=(
            ("MC_Handles", 25, 35),
            ("MC_Hierarchy", 25, 35),
            ("MC_Combined", 30, 40),
        ),
        driver_rs=REGISTRY_DRIVER_RS,
    ),
    "requests": ReplaySpec(
        name="requests",
        model_dir="tools/verification/requests",
        configs=(
            ("MC_Decode", 20, 35),
            ("MC_Loss", 30, 40),
            ("MC_MultiReq", 30, 40),
            ("MC_Preempt", 20, 35),
        ),
        driver_rs=REQUESTS_DRIVER_RS,
    ),
}


def compile_driver(spec: ReplaySpec, tmp_path: Path) -> Path:
    bin_name = f"driver_{spec.name.replace('-', '_')}"
    return cargo_driver.build_driver(
        bin_name, spec.driver_rs, tmp_path, verification=True
    )


def config_constants(module: Path) -> dict[str, object]:
    """Returns a configuration module's one-line constant definitions.

    Each `MCName == value` line becomes a TLC value (`tlc_sim.parse_tla_value`),
    so that a driver builds its machine from the constants the behaviours were
    generated with.
    """
    constants: dict[str, object] = {}
    for line in module.read_text().splitlines():
        m = re.match(r"^(MC\w+) == (.+)$", line.strip())
        if not m:
            continue
        try:
            constants[m.group(1)] = tlc_sim.parse_tla_value(m.group(2))
        except tlc_sim.ParseError:
            continue
    return constants


def run_replay_model(spec: ReplaySpec, seed: int) -> int:
    with tempfile.TemporaryDirectory(prefix=f"tlc-drive-{spec.name}-") as tmp:
        tmp_path = Path(tmp)
        drv_bin = compile_driver(spec, tmp_path)
        rc = 0
        for idx, (cfg, num, depth) in enumerate(spec.configs):
            traces = tlc_sim.simulate(
                REPO / spec.model_dir,
                cfg,
                num=num,
                depth=depth,
                seed=seed + idx,
            )
            sim_json = tmp_path / f"{cfg}.json"
            constants = config_constants(
                REPO / spec.model_dir / "configs" / f"{cfg}.tla"
            )
            sim_json.write_text(
                json.dumps(
                    {"config": cfg, "constants": constants, "traces": traces}
                )
            )
            res = subprocess.run(
                [str(drv_bin), str(sim_json)], capture_output=True, text=True
            )
            if res.stdout.strip():
                print(res.stdout.strip())
            if res.returncode != 0:
                print(
                    f"FAIL  tlc->rust {spec.name} {cfg}:\n{res.stderr}",
                    file=sys.stderr,
                )
                rc = 1
        return rc


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Drive shipped Rust machines from TLC behaviours."
    )
    ap.add_argument("model", choices=sorted(REPLAY_MODELS.keys()) + ["all"])
    ap.add_argument("--seed", type=int, default=12345)
    args = ap.parse_args()

    selected = (
        list(REPLAY_MODELS.values())
        if args.model == "all"
        else [REPLAY_MODELS[args.model]]
    )
    rc = 0
    for spec in selected:
        if run_replay_model(spec, args.seed) != 0:
            rc = 1
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
