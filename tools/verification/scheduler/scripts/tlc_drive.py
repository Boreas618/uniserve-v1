#!/usr/bin/env python3
"""TLC -> Rust: model behaviours drive the scheduler and the executor's parties.

- `model/Scheduler.tla` (`MC_Core`, `MC_Window`) against `hlse_core::scheduler::Scheduler`:
  each step of a TLC behaviour (`tlc_sim.simulate`) is read as the input it takes (`as_inputs`:
  the action's parameters follow from the states before and after it, since TLC names only the
  action), fed to the shipped scheduler, and the state it reaches is compared with the model's
  (`known`, `pending`, `group`, `inflight`, `idle`, `queue`, `step`, `refused`, and `Ready`),
  item for item with its outputs; in every state reached, `Scheduler::accepts` is compared with
  the decision's judgment of the whole step (R4, `core_rs.incremental`).
- `model/KvExecutor.tla` (`MC_Executor`) against the executor's parties
  (`hlse_core::scheduler::{Sequencer, Rank, merge, Word}`), run as the engine
  runs them; the job log, each rank's device table, each running batch's
  reads and each release's stamps per rank, which exist only in the model,
  are kept by the driver, and after every step the parties' values are
  compared with the model's state (`executor_driver.rs`). A behaviour may
  state less ended than `Rank::end` does, which states the largest number the
  model allows, so the driver checks the model's `done` at or below the
  rank's and reports the model's `done` to the `Word`.

Usage:
    tlc_drive.py [--seed S] [--deps-dir DIR] [scheduler|executor|all]
"""

from __future__ import annotations

import argparse
import json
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

sys.path.insert(0, str(VERIF_DIR))
sys.path.append(str(HERE))
import core_rs  # noqa: E402
import hazards_lib as rust_hazards  # noqa: E402
import tlc_sim  # noqa: E402
import tool_paths  # noqa: E402

shared_tlc_drive = tool_paths.load_module("shared_tlc_drive", VERIF_DIR / "tlc_drive.py")

# ---------------------------------------------------------------------------
# `Scheduler.tla` behaviours as the scheduler's inputs
# ---------------------------------------------------------------------------


def config_constants(config: str) -> dict[str, Any]:
    """The constants of `configs/<config>.cfg` the replay needs."""
    text = (MODEL_DIR / "configs" / f"{config}.cfg").read_text()

    def value(name: str) -> Any:
        found = re.search(rf"^\s*{name}\s*=\s*(.+)$", text, re.M)
        if not found:
            raise ValueError(f"{config}.cfg states no {name}")
        return tlc_sim.parse_tla_value(found.group(1).strip())

    return {
        "requests": sorted(value("Requests")["$set"]),
        "groups": sorted(value("Groups")["$set"]),
        **{
            key: value(name)
            for key, name in (
                ("queue_depth", "QueueDepth"),
                ("call_window", "CallWindow"),
                ("tokens", "TokenBudget"),
                ("works", "RequestBudget"),
                ("stall", "Stall"),
                ("max_pending", "MaxPending"),
                ("max_refused", "MaxRefused"),
            )
        },
    }


def as_fn(value: Any) -> dict[Any, Any]:
    """A TLA+ function as TLC prints it (`(k :> v @@ ...)`, a record, or a sequence)."""
    if isinstance(value, dict) and "$fn" in value:
        return dict(value["$fn"])
    if isinstance(value, list):
        return {i + 1: v for i, v in enumerate(value)}
    return dict(value)


class State:
    """One state of a `Scheduler.tla` behaviour, its requests by name and its groups by id."""

    def __init__(self, raw: dict[str, Any], meta: dict[str, Any]):
        self.meta = meta
        self.known = set(raw["known"]["$set"])
        self.pending = as_fn(raw["pending"])
        self.group = as_fn(raw["group"])
        self.inflight = as_fn(raw["inflight"])
        self.idle = as_fn(raw["idle"])
        self.fresh = as_fn(raw["fresh"])
        self.queue = {g: list(q) for g, q in as_fn(raw["queue"]).items()}
        self.step = raw["step"]
        self.refused = raw["refused"]

    def free(self, g: int) -> bool:
        return len(self.queue[g]) < self.meta["queue_depth"]

    def ready(self, r: str) -> bool:
        room = (
            any(self.free(g) for g in self.queue)
            if self.group[r] == -1
            else self.free(self.group[r])
        )
        return (
            r in self.known
            and self.pending[r] > 0
            and self.inflight[r] < self.meta["call_window"]
            and room
        )

    def expect(self, ids: dict[str, int]) -> dict[str, Any]:
        """The state the shipped scheduler must reach: its requests ascending by id."""
        requests = [
            [
                ids[r],
                self.pending[r],
                None if self.group[r] == -1 else self.group[r],
                self.inflight[r],
                self.idle[r],
            ]
            for r in sorted(self.known, key=ids.get)
        ]
        queues = [
            [
                [b["step"], sorted(ids[m] for m in b["members"]["$set"])]
                for b in self.queue[g]
            ]
            for g in self.meta["groups"]
        ]
        ready = sorted(ids[r] for r in self.known if self.ready(r))
        return {
            "requests": requests,
            "queues": queues,
            "step": self.step,
            "refused": self.refused,
            "ready": ready,
        }

    def as_input(
        self, action: str, post: State, ids: dict[str, int]
    ) -> dict[str, Any]:
        """The scheduler's input a step of `action` from `self` to `post` takes.

        The input carries the outputs the scheduler must give for it.
        """
        names = self.meta["requests"]
        if action == "Demand":
            changed = [
                r
                for r in names
                if (r in self.known) != (r in post.known)
                or self.pending[r] != post.pending[r]
                or self.fresh[r] != post.fresh[r]
            ]
            # A restatement of what a held request already has changes nothing.
            r = changed[0] if changed else sorted(post.known)[0]
            assert len(changed) <= 1, changed
            return {
                "kind": "demand",
                "request": ids[r],
                "pending": post.pending[r],
            }
        if action == "Dropped":
            gone = [
                r for r in names if r in self.known and r not in post.known
            ]
            # A drop of a request the scheduler does not hold changes nothing.
            r = (
                gone[0]
                if gone
                else next(r for r in names if r not in self.known)
            )
            return {"kind": "dropped", "request": ids[r]}
        if action == "Answer":
            mentioned = [
                r for r in names if post.inflight[r] == self.inflight[r] + 1
            ]
            batches = {}
            for r in mentioned:
                batches.setdefault(post.group[r], []).append([ids[r], 1])
            batches = [[g, batches[g]] for g in sorted(batches)]
            stalled = [
                r
                for r in names
                if self.ready(r)
                and r not in mentioned
                and min(self.idle[r] + 1, self.meta["stall"] + 1)
                > self.meta["stall"]
            ]
            return {
                "kind": "decide",
                "batches": batches,
                "step": self.step,
                "stalled": ids[min(stalled, key=ids.get)] if stalled else None,
            }
        if action == "PickRefused":
            # A lent answer the decision refuses: a request whose steps run on one group placed on
            # another (`Pinned`), else one token more than its statement (`BeyondPending`).
            ready = [r for r in names if self.ready(r)]
            for r in ready:
                others = [
                    g
                    for g in self.meta["groups"]
                    if g != self.group[r] and self.free(g)
                ]
                if self.group[r] != -1 and others:
                    return {
                        "kind": "refuse",
                        "batches": [[others[0], [[ids[r], 1]]]],
                        "fault": {
                            "name": "Pinned",
                            "request": ids[r],
                            "group": others[0],
                        },
                    }
            r = ready[0]
            g = (
                self.group[r]
                if self.group[r] != -1
                else next(g for g in self.meta["groups"] if self.free(g))
            )
            tokens = self.pending[r] + 1
            return {
                "kind": "refuse",
                "batches": [[g, [[ids[r], tokens]]]],
                "fault": {
                    "name": "BeyondPending",
                    "request": ids[r],
                    "tokens": tokens,
                    "pending": self.pending[r],
                },
            }
        if action == "Finish":
            g = next(
                g
                for g in self.meta["groups"]
                if len(post.queue[g]) == len(self.queue[g]) - 1
            )
            return {
                "kind": "finish",
                "group": g,
                "step": self.queue[g][0]["step"],
            }
        if action == "FinishStale":
            # A report of the step the next decision launches under: no batch of it is in flight.
            return {
                "kind": "stale",
                "group": self.meta["groups"][0],
                "step": self.step,
            }
        raise ValueError(f"unhandled Scheduler.tla action {action}")


ACTIONS = (
    "Demand",
    "Dropped",
    "Answer",
    "PickRefused",
    "Finish",
    "FinishStale",
)
MODEL_LINES = (MODEL_DIR / "model" / "Scheduler.tla").read_text().splitlines()


def action_of(step: dict[str, Any]) -> str:
    """The action of a TLC step.

    TLC names a step under a quantifier of `Next` by `Next`; its line in `Scheduler.tla` is the
    disjunct that names the action.
    """
    if step["action"] != "Next":
        return step["action"]
    line = MODEL_LINES[step["line"] - 1]
    named = [a for a in ACTIONS if re.search(rf"\b{a}\(", line)]
    if len(named) != 1:
        raise ValueError(
            f"Scheduler.tla line {step['line']} names no single action: {line!r}"
        )
    return named[0]


def as_inputs(
    trace: list[dict[str, Any]], meta: dict[str, Any]
) -> list[dict[str, Any]]:
    """A TLC behaviour as the scheduler's inputs, each with the state it must reach."""
    ids = {r: i + 1 for i, r in enumerate(meta["requests"])}
    states = [State(step["state"], meta) for step in trace]
    steps = [
        {
            "action": "Init",
            "input": {"kind": "init"},
            "expect": states[0].expect(ids),
        }
    ]
    for i in range(1, len(trace)):
        action = action_of(trace[i])
        steps.append(
            {
                "action": action,
                "input": states[i - 1].as_input(action, states[i], ids),
                "expect": states[i].expect(ids),
            }
        )
    return steps


SCHEDULER_DRIVER_RS = core_rs.COMMON_RS + (HERE / "scheduler_driver.rs").read_text()

# ---------------------------------------------------------------------------
# `KvExecutor.tla` behaviours against the executor's parties
# ---------------------------------------------------------------------------

EXECUTOR_DRIVER_RS = (HERE / "executor_driver.rs").read_text()

# ---------------------------------------------------------------------------
# `DrainWave.tla` (`MC_DrainWave`) against `hlse_core::serving::Serving`
# ---------------------------------------------------------------------------

DRAIN_WAVE_DRIVER_RS = (HERE / "drain_wave_driver.rs").read_text()

SIM_DRAIN_WAVE_TLA = r"""
------------------------------ MODULE Sim_DrainWave ------------------------------
EXTENDS MC_DrainWave

MaxEligible ==
    CHOOSE r \in Reqs :
        st[r] = "run" /\ r \notin waveActive
        /\ \A r2 \in Reqs : (st[r2] = "run" /\ r2 \notin waveActive) => r >= r2

HasEligible == \E r \in Reqs : st[r] = "run" /\ r \notin waveActive

EagerWave ==
    /\ cordoned /\ lend
    /\ deadline # NONE /\ now >= deadline
    /\ fallback # NONE /\ now < fallback
    /\ Cardinality(waveActive) < WaveLimit
    /\ HasEligible

EagerFallback ==
    /\ cordoned /\ lend
    /\ deadline # NONE /\ now >= deadline
    /\ fallback # NONE /\ now >= fallback
    /\ \E r \in Reqs : st[r] = "run"

Ready == ~EagerWave /\ ~EagerFallback

SimLendWave      == EagerWave /\ LendWave(MaxEligible)
SimFallbackDrain == EagerFallback /\ FallbackDrain
SimStartDrain    == Ready /\ (\E dl \in 0..MaxTime, fb \in 0..MaxTime : StartDrain(dl, fb))
SimStepDecode    == Ready /\ (\E r \in Reqs : StepDecode(r))
SimLendReturned  == Ready /\ (\E r \in Reqs : LendReturned(r))
SimEndRequest    == Ready /\ (\E r \in Reqs : EndRequest(r))
SimTick          == Ready /\ Tick
SimTryExpand     == Ready /\ TryExpand
SimUncordon      == Ready /\ Uncordon

SimNext ==
    \/ SimLendWave
    \/ SimFallbackDrain
    \/ SimStartDrain
    \/ SimStepDecode
    \/ SimLendReturned
    \/ SimEndRequest
    \/ SimTick
    \/ SimTryExpand
    \/ SimUncordon

SimSpec == Init /\ [][SimNext]_vars
=============================================================================
"""


def simulate_drain_wave(num: int, depth: int, seed: int) -> list[list[dict[str, Any]]]:
    """Run TLC `-simulate` on `Sim_DrainWave` (eager refinement of `DrainWave!Next`)."""
    tla2tools = tlc_sim.TLA_TOOLS / "tla2tools.jar"
    java = tlc_sim.find_java()
    configs_dir = MODEL_DIR / "configs"
    with tempfile.TemporaryDirectory(prefix="tlc-sim-drain-wave-") as tmp:
        tmp_path = Path(tmp)
        (tmp_path / "Sim_DrainWave.tla").write_text(SIM_DRAIN_WAVE_TLA)
        (tmp_path / "Sim_DrainWave.cfg").write_text(
            "SPECIFICATION SimSpec\n"
            "CONSTANTS\n"
            "    Reqs <- ReqsVal\n"
            "    MaxTime = 3\n"
            "    Hazards = {}\n"
            "CHECK_DEADLOCK FALSE\n"
        )
        trace_prefix = tmp_path / "trace"
        meta_dir = tmp_path / "meta"
        tla_lib = f"{MODEL_DIR / 'model'}:{MODEL_DIR / 'properties'}:{MODEL_DIR / 'proof'}:{configs_dir}:{tmp_path}"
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
            str(tmp_path / "Sim_DrainWave.cfg"),
            str(tmp_path / "Sim_DrainWave.tla"),
        ]
        res = subprocess.run(cmd, cwd=tmp_path, capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError(
                f"TLC simulate failed for MC_DrainWave (rc={res.returncode}):\n{res.stdout}\n{res.stderr}"
            )
        files = sorted(tmp_path.glob("trace_*"))
        return [tlc_sim.parse_trace_file(p) for p in files]


# Each replay: its driver, the configurations it simulates (traces, depth), and the JSON a trace
# set becomes.
REPLAYS = {
    "scheduler": (
        SCHEDULER_DRIVER_RS,
        (("MC_Core", 25, 30), ("MC_Window", 25, 30)),
        lambda cfg, traces: dict(
            config_constants(cfg),
            config=cfg,
            groups=len(config_constants(cfg)["groups"]),
            traces=[as_inputs(t, config_constants(cfg)) for t in traces],
        ),
    ),
    "executor": (
        EXECUTOR_DRIVER_RS,
        (("MC_Executor", 30, 40),),
        lambda cfg, traces: {"config": cfg, "traces": traces},
    ),
    "drain_wave": (
        DRAIN_WAVE_DRIVER_RS,
        (("MC_DrainWave", 100, 30),),
        lambda cfg, traces: {"config": cfg, "traces": traces},
    ),
}


def run_replay(
    name: str, deps_tuple: tuple[Path, Path, Path, Path], seed: int
) -> int:
    driver_rs, configs, payload = REPLAYS[name]
    roots = ("serving",) if name == "drain_wave" else ("scheduler",)
    spec = shared_tlc_drive.ReplaySpec(
        name=name,
        model_dir="tools/verification/scheduler",
        configs=configs,
        roots=roots,
        driver_rs=driver_rs,
    )
    with tempfile.TemporaryDirectory(prefix=f"tlc-drive-{name}-") as tmp:
        tmp_path = Path(tmp)
        driver = shared_tlc_drive.compile_driver(spec, deps_tuple, tmp_path)
        rc = 0
        for idx, (cfg, num, depth) in enumerate(configs):
            if name == "drain_wave":
                traces = simulate_drain_wave(num=num, depth=depth, seed=seed + idx)
            else:
                traces = tlc_sim.simulate(
                    MODEL_DIR, cfg, num=num, depth=depth, seed=seed + idx
                )
            sim_json = tmp_path / f"{cfg}.json"
            sim_json.write_text(json.dumps(payload(cfg, traces)))
            res = subprocess.run(
                [str(driver), str(sim_json)], capture_output=True, text=True
            )
            if res.stdout.strip():
                print(res.stdout.strip())
            if res.returncode != 0:
                print(
                    f"FAIL  tlc->rust {name} {cfg}:\n{res.stderr}",
                    file=sys.stderr,
                )
                rc = 1
        return rc


def main() -> int:
    ap = argparse.ArgumentParser(
        description=(
            "Drive the shipped scheduler and the executor's parties from TLC "
            "behaviours."
        )
    )
    ap.add_argument(
        "target",
        nargs="?",
        default="all",
        choices=("scheduler", "executor", "drain_wave", "all"),
    )
    ap.add_argument("--seed", type=int, default=12345)
    ap.add_argument("--deps-dir", type=Path, default=None)
    args = ap.parse_args()

    deps_tuple = rust_hazards.find_compatible_verus_deps(args.deps_dir)
    targets = (
        ("scheduler", "executor", "drain_wave")
        if args.target == "all"
        else (args.target,)
    )
    rc = 0
    for name in targets:
        if run_replay(name, deps_tuple, args.seed) != 0:
            rc = 1
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
