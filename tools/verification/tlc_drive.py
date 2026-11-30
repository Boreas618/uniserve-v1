#!/usr/bin/env python3
"""Bidirectional TLC -> Rust cross-check driver for `evoserve-core` machines.

Generates genuine TLA+ behaviours via `tlc_sim.py` (`tla2tools.jar -simulate`),
compiles a Rust driver directly against the shipped `core/src/` modules,
feeds every TLC action into the real Verus-verified Rust machine, and asserts
item-for-item identical outputs and full post-state agreement at every step.

Usage:
    tlc_drive.py <model> [--num N] [--depth D] [--seed S]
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

import rust_hazards  # noqa: E402
import tlc_sim  # noqa: E402

REPO = HERE.parents[1]

# Shared dependency-free recursive-descent JSON parser for Rust replay drivers.
RUST_JSON_PARSER = (HERE / "scripts" / "json_parser.rs").read_text()


# ===========================================================================
# 1. Registry TLC -> Rust Driver (`Handles`, `Registry`, `Binding`)
# ===========================================================================

REGISTRY_DRIVER_RS = RUST_JSON_PARSER + (HERE / "registry" / "scripts" / "driver.rs").read_text()


# ===========================================================================
# 2. Requests TLC -> Rust Driver (`Requests`)
# ===========================================================================

REQUESTS_DRIVER_RS = RUST_JSON_PARSER + (HERE / "requests" / "scripts" / "driver.rs").read_text()


@dataclasses.dataclass(frozen=True)
class ReplaySpec:
    name: str
    model_dir: str
    configs: tuple[tuple[str, int, int], ...]  # (config, num_traces, depth)
    # The top-level modules of `core/src/` the driver exercises (`rust_hazards.copy_core_subset`).
    roots: tuple[str, ...]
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
        roots=("registry",),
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
        roots=("requests",),
        driver_rs=REQUESTS_DRIVER_RS,
    ),
}


def compile_driver(
    spec: ReplaySpec,
    deps_tuple: tuple[Path, Path, Path, Path],
    tmp_path: Path,
) -> Path:
    src_dir = tmp_path / "src"
    rust_hazards.copy_core_subset(spec.roots, src_dir, spec.driver_rs)
    core_rlib = tmp_path / "libevoserve_core.rlib"
    res_lib = rust_hazards.compile_core_rlib(
        src_dir, core_rlib, deps_tuple, verification=True
    )
    if res_lib.returncode != 0:
        raise RuntimeError(f"failed to compile core for {spec.name}:\n{res_lib.stderr}")

    drv_rs = tmp_path / "driver.rs"
    drv_rs.write_text(spec.driver_rs)
    drv_bin = tmp_path / "driver"
    res_bin = rust_hazards.compile_core_bin(drv_rs, drv_bin, core_rlib, deps_tuple)
    if res_bin.returncode != 0:
        raise RuntimeError(f"failed to compile driver for {spec.name}:\n{res_bin.stderr}")
    return drv_bin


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


def run_replay_model(spec: ReplaySpec, deps_tuple: tuple[Path, Path, Path, Path], seed: int) -> int:
    with tempfile.TemporaryDirectory(prefix=f"tlc-drive-{spec.name}-") as tmp:
        tmp_path = Path(tmp)
        drv_bin = compile_driver(spec, deps_tuple, tmp_path)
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
            constants = config_constants(REPO / spec.model_dir / "configs" / f"{cfg}.tla")
            sim_json.write_text(
                json.dumps({"config": cfg, "constants": constants, "traces": traces})
            )
            res = subprocess.run([str(drv_bin), str(sim_json)], capture_output=True, text=True)
            if res.stdout.strip():
                print(res.stdout.strip())
            if res.returncode != 0:
                print(f"FAIL  tlc->rust {spec.name} {cfg}:\n{res.stderr}", file=sys.stderr)
                rc = 1
        return rc


def main() -> int:
    ap = argparse.ArgumentParser(description="Drive shipped Rust machines from TLC behaviours.")
    ap.add_argument("model", choices=sorted(REPLAY_MODELS.keys()) + ["all"])
    ap.add_argument("--seed", type=int, default=12345)
    ap.add_argument("--deps-dir", type=Path, default=None)
    args = ap.parse_args()

    deps_tuple = rust_hazards.find_compatible_verus_deps(args.deps_dir)
    selected = list(REPLAY_MODELS.values()) if args.model == "all" else [REPLAY_MODELS[args.model]]
    rc = 0
    for spec in selected:
        if run_replay_model(spec, deps_tuple, args.seed) != 0:
            rc = 1
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
