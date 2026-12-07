#!/usr/bin/env python3
"""Bidirectional TLC -> Rust cross-check driver for `DualPool.tla`.

Generates genuine TLC `-simulate` behaviours of `MC_DualPool`, compiles
`driver.rs` directly against the shipped Verus-verified `hlse_core::dual_pool`
and `hlse_core::buffer_pool::expand` modules (without `serde`), replays every
step into BOTH Rust machines, and asserts exact post-state, output, and
negative refusal agreement at every step.

Usage:
    tlc_drive.py [--num N] [--depth D] [--seed S] [--deps-dir DIR]
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
MODEL_DIR = HERE.parent
VERIF_ROOT = HERE.parents[1]

sys.path.insert(0, str(VERIF_ROOT))
import rust_hazards as shared_hazards  # noqa: E402
import tlc_sim  # noqa: E402

DRIVER_RS = (HERE / "driver.rs").read_text(encoding="utf-8")

# Wrapper that names every action disjunct cleanly so TLC `-simulate` logs
# exact action names and suppresses DualPool slot mutations while a policy
# pinned bit or flight is live so both machines stay strictly synchronized.
SIM_TLA = r"""
---------------------------- MODULE Sim_DualPool ----------------------------
EXTENDS MC_DualPool

PolicyQuiet == ~expandFlight.active /\ ~donorPinned["ro"] /\ ~donorPinned["rw"]

SimMapFree(t, c)           == PolicyQuiet /\ MapFree(t, c)
SimBeginRetire(k, c)       == BeginRetire(k, c)
SimObserveLeaseDrain       == ObserveLeaseDrain
SimObservePublishDrain     == ObservePublishDrain
SimCompleteRetire          == PolicyQuiet /\ CompleteRetire
SimCancelRetire            == CancelRetire
SimDetachOwnedTail(s)      == PolicyQuiet /\ DetachOwnedTail(s)
SimDetachWithPeerTail(s)   == PolicyQuiet /\ DetachWithPeerTail(s)
SimDetachParkedOwned(s)    == PolicyQuiet /\ DetachParkedOwned(s)
SimRestoreOne(s)           == PolicyQuiet /\ RestoreOne(s)
SimRehome(s)               == PolicyQuiet /\ Rehome(s)
SimSetSessions(n)          == SetSessions(n)
SimSetDraining(b)          == SetDraining(b)
SimSetResizing(b)          == SetResizing(b)
SimSetBounded(b)           == SetBounded(b)
SimSetRoReclaimable(b)     == SetRoReclaimable(b)
SimDonorFreed(s)           == DonorFreed(s)
SimRequestExpand(s)        == RequestExpand(s)
SimExpandResized(g)        == ExpandResized(g)

SimNext ==
    \/ \E t \in Sides, c \in 1..Cap : SimMapFree(t, c)
    \/ \E k \in RetireKinds, c \in 1..Cap : SimBeginRetire(k, c)
    \/ SimObserveLeaseDrain
    \/ SimObservePublishDrain
    \/ SimCompleteRetire
    \/ SimCancelRetire
    \/ \E s \in Sides :
        SimDetachOwnedTail(s) \/ SimDetachWithPeerTail(s)
        \/ SimDetachParkedOwned(s) \/ SimRestoreOne(s) \/ SimRehome(s)
    \/ \E n \in 1..MaxSessions : SimSetSessions(n)
    \/ \E b \in BOOLEAN :
        SimSetDraining(b) \/ SimSetResizing(b)
        \/ SimSetBounded(b) \/ SimSetRoReclaimable(b)
    \/ \E s \in Sides : SimDonorFreed(s) \/ SimRequestExpand(s)
    \/ \E g \in BOOLEAN : SimExpandResized(g)

SimSpec == Init /\ [][SimNext]_vars
=============================================================================
"""

SIM_CFG = """SPECIFICATION SimSpec

CONSTANTS
    Cap = 2
    MaxSessions = 2
    Hazards = {}

CHECK_DEADLOCK FALSE
"""


def _fn_get(fn_obj: Any, key: str) -> Any:
    if isinstance(fn_obj, dict) and "$fn" in fn_obj:
        for k, v in fn_obj["$fn"]:
            if k == key:
                return v
    if isinstance(fn_obj, dict) and key in fn_obj:
        return fn_obj[key]
    raise KeyError(f"key {key!r} not found in {fn_obj!r}")


def _fmt_slots(seq: list[str]) -> str:
    return ",".join(seq) if seq else "-"


def _fmt_pending(p: Any) -> str:
    if not p["active"]:
        return "none"
    ld = str(p["leaseDrained"]).lower()
    pd = str(p["publishDrained"]).lower()
    return f"{p['kind']}:{p['count']}:{ld}:{pd}"


def _fmt_flight(f: Any) -> str:
    if not f["active"]:
        return "none"
    return f"{f['target']}:{f['donor']}:{str(f['fromFree']).lower()}"


def _infer_action(
    prev: dict[str, Any],
    cur: dict[str, Any],
    raw_name: str,
    raw_args: list[Any],
) -> tuple[str, str, str]:
    """Decode `(action, arg1, arg2)` from TLC's action name and state diff."""
    name = raw_name.removeprefix("Sim")
    direct = (
        "ObserveLeaseDrain",
        "ObservePublishDrain",
        "CompleteRetire",
        "CancelRetire",
    )
    if name in direct:
        return name, "-", "-"
    prev_mapped = len(prev["roSlots"]) + len(prev["rwSlots"])
    cur_mapped = len(cur["roSlots"]) + len(cur["rwSlots"])
    if name == "MapFree" or (
        name == "SimNext"
        and len(cur["freeSlots"]) < len(prev["freeSlots"])
        and not cur["pending"]["active"]
        and cur_mapped > prev_mapped
    ):
        if len(cur["roSlots"]) > len(prev["roSlots"]):
            return (
                "MapFree",
                "ro",
                str(len(cur["roSlots"]) - len(prev["roSlots"])),
            )
        return "MapFree", "rw", str(len(cur["rwSlots"]) - len(prev["rwSlots"]))
    if name == "BeginRetire" or (
        not prev["pending"]["active"] and cur["pending"]["active"]
    ):
        return (
            "BeginRetire",
            cur["pending"]["kind"],
            str(cur["pending"]["count"]),
        )
    if prev["pending"]["active"] and cur["pending"]["active"]:
        if (
            not prev["pending"]["leaseDrained"]
            and cur["pending"]["leaseDrained"]
        ):
            return "ObserveLeaseDrain", "-", "-"
        if (
            not prev["pending"]["publishDrained"]
            and cur["pending"]["publishDrained"]
        ):
            return "ObservePublishDrain", "-", "-"
    if prev["pending"]["active"] and not cur["pending"]["active"]:
        same_slots = (
            cur["roSlots"] == prev["roSlots"]
            and cur["rwSlots"] == prev["rwSlots"]
            and cur["freeSlots"] == prev["freeSlots"]
        )
        if same_slots:
            return "CancelRetire", "-", "-"
        return "CompleteRetire", "-", "-"
    if cur["sessions"] != prev["sessions"]:
        return "SetSessions", str(cur["sessions"]), "-"
    if cur["draining"] != prev["draining"]:
        return "SetDraining", str(cur["draining"]).lower(), "-"
    if cur["resizing"] != prev["resizing"]:
        return "SetResizing", str(cur["resizing"]).lower(), "-"
    if cur["bounded"] != prev["bounded"]:
        return "SetBounded", str(cur["bounded"]).lower(), "-"
    if cur["roReclaimable"] != prev["roReclaimable"]:
        return "SetRoReclaimable", str(cur["roReclaimable"]).lower(), "-"
    if not prev["expandFlight"]["active"] and cur["expandFlight"]["active"]:
        return "RequestExpand", cur["expandFlight"]["target"], "-"
    if prev["expandFlight"]["active"] and not cur["expandFlight"]["active"]:
        f = prev["expandFlight"]
        if f["fromFree"]:
            return "ExpandResized", "true", "-"
        donor = f["donor"]
        grew = not bool(_fn_get(cur["donorPinned"], donor))
        return "ExpandResized", str(grew).lower(), "-"
    for side in ("ro", "rw"):
        if bool(_fn_get(prev["donorPinned"], side)) and not bool(
            _fn_get(cur["donorPinned"], side)
        ):
            return "DonorFreed", side, "-"
    prev_tot = prev_mapped + len(prev["freeSlots"])
    cur_tot = cur_mapped + len(cur["freeSlots"])
    if cur_tot == prev_tot:
        if (
            len(cur["roSlots"]) == len(prev["roSlots"])
            and len(cur["rwSlots"]) == len(prev["rwSlots"])
            and cur["freeSlots"] == prev["freeSlots"]
        ):
            if cur["roSlots"] != prev["roSlots"]:
                return "Rehome", "ro", "-"
            if cur["rwSlots"] != prev["rwSlots"]:
                return "Rehome", "rw", "-"
    if cur_tot == prev_tot + 1:
        if len(cur["roSlots"]) == len(prev["roSlots"]) + 1:
            return "RestoreOne", "ro", "-"
        if len(cur["rwSlots"]) == len(prev["rwSlots"]) + 1:
            return "RestoreOne", "rw", "-"
        return "RestoreOne", cur["freeSlots"][-1], "-"
    if cur_tot == prev_tot - 1:
        if len(cur["roSlots"]) == len(prev["roSlots"]) - 2:
            return "DetachWithPeerTail", "ro", "-"
        if len(cur["rwSlots"]) == len(prev["rwSlots"]) - 2:
            return "DetachWithPeerTail", "rw", "-"
        if len(cur["roSlots"]) == len(prev["roSlots"]) - 1:
            return "DetachOwnedTail", "ro", "-"
        if len(cur["rwSlots"]) == len(prev["rwSlots"]) - 1:
            return "DetachOwnedTail", "rw", "-"
        if len(cur["freeSlots"]) == len(prev["freeSlots"]) - 1:
            return "DetachParkedOwned", prev["freeSlots"][-1], "-"
    raise RuntimeError(
        f"could not infer action from raw={raw_name}({raw_args}) "
        f"prev={prev} cur={cur}"
    )


def simulate_dual_pool(
    num: int, depth: int, seed: int
) -> list[list[dict[str, Any]]]:
    """Run TLC `-simulate` on `Sim_DualPool` and parse every trace."""
    tla2tools = tlc_sim.TLA_TOOLS / "tla2tools.jar"
    java = tlc_sim.find_java()
    with tempfile.TemporaryDirectory(prefix="tlc-dual-pool-") as tmp:
        tmp_path = Path(tmp)
        (tmp_path / "Sim_DualPool.tla").write_text(SIM_TLA, encoding="utf-8")
        (tmp_path / "Sim_DualPool.cfg").write_text(SIM_CFG, encoding="utf-8")
        trace_prefix = tmp_path / "trace"
        meta_dir = tmp_path / "meta"
        tla_lib = f"{MODEL_DIR / 'model'}:{MODEL_DIR / 'configs'}:{tmp_path}"
        env = dict(os.environ, TLA_LIBRARY=tla_lib)
        cmd = [
            java,
            "-XX:+UseParallelGC",
            "-Xmx2g",
            f"-DTLA-Library={tla_lib}",
            "-cp",
            str(tla2tools),
            "tlc2.TLC",
            "-noTE",
            "-workers",
            "1",
            "-metadir",
            str(meta_dir),
            "-seed",
            str(seed),
            "-depth",
            str(depth),
            "-simulate",
            f"num={num},file={trace_prefix}",
            "-config",
            str(tmp_path / "Sim_DualPool.cfg"),
            str(tmp_path / "Sim_DualPool.tla"),
        ]
        res = subprocess.run(
            cmd, cwd=tmp_path, env=env, capture_output=True, text=True
        )
        files = sorted(tmp_path.glob("trace_*"))
        if res.returncode != 0 or not files:
            raise RuntimeError(
                f"TLC simulate failed (rc={res.returncode}):\n"
                f"{res.stdout}\n{res.stderr}"
            )
        return [tlc_sim.parse_trace_file(f) for f in files]


def main() -> int:
    """Replay genuine TLC `DualPool` traces into shipped Rust machines."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--num", type=int, default=40)
    ap.add_argument("--depth", type=int, default=40)
    ap.add_argument("--seed", type=int, default=12345)
    ap.add_argument("--deps-dir", type=Path, default=None)
    args = ap.parse_args()

    deps = shared_hazards.find_compatible_verus_deps(args.deps_dir)
    traces = simulate_dual_pool(args.num, args.depth, args.seed)

    lines: list[str] = []
    for t_idx, tr in enumerate(traces):
        lines.append(f"TRACE\t{t_idx}\t2")
        prev_st: dict[str, Any] | None = None
        for step in tr:
            st = step["state"]
            if prev_st is None:
                act, a1, a2 = "Init", "-", "-"
            else:
                act, a1, a2 = _infer_action(
                    prev_st, st, step["action"], step["args"]
                )
            pin_ro = str(bool(_fn_get(st["donorPinned"], "ro"))).lower()
            pin_rw = str(bool(_fn_get(st["donorPinned"], "rw"))).lower()
            lines.append(
                "\t".join(
                    [
                        "STEP",
                        act,
                        a1,
                        a2,
                        _fmt_slots(st["roSlots"]),
                        _fmt_slots(st["rwSlots"]),
                        _fmt_slots(st["freeSlots"]),
                        _fmt_pending(st["pending"]),
                        _fmt_flight(st["expandFlight"]),
                        pin_ro,
                        pin_rw,
                    ]
                )
            )
            prev_st = st

    with tempfile.TemporaryDirectory(prefix="tlc-drive-dual-pool-") as tmp:
        tmp_path = Path(tmp)
        src_dir = tmp_path / "src"
        shared_hazards.copy_core_subset(
            ("dual_pool", "buffer_pool"), src_dir, DRIVER_RS
        )
        core_rlib = tmp_path / "libhlse_core.rlib"
        res_lib = shared_hazards.compile_core_rlib(
            src_dir, core_rlib, deps, verification=True
        )
        if res_lib.returncode != 0:
            raise RuntimeError(
                f"failed to compile hlse_core:\n{res_lib.stderr}"
            )
        drv_rs = tmp_path / "driver.rs"
        drv_rs.write_text(DRIVER_RS, encoding="utf-8")
        drv_bin = tmp_path / "driver"
        res_bin = shared_hazards.compile_core_bin(
            drv_rs, drv_bin, core_rlib, deps
        )
        if res_bin.returncode != 0:
            raise RuntimeError(f"failed to compile driver:\n{res_bin.stderr}")
        steps_file = tmp_path / "steps.txt"
        steps_file.write_text("\n".join(lines) + "\n", encoding="utf-8")
        res_run = subprocess.run(
            [str(drv_bin), str(steps_file)], capture_output=True, text=True
        )
        if res_run.stdout.strip():
            print(res_run.stdout.strip())
        if res_run.returncode != 0:
            print(res_run.stderr, file=sys.stderr)
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
