#!/usr/bin/env python3
"""Rust-side hazards of the core scheduler and executor (`core/src/scheduler*`).

Each hazard is one guard of the shipped source mutated in a temporary copy (the guard is first
found verbatim in the shipped file; the workspace is never touched). The harness compiled against
the copy must report the property the hazard breaks (`VIOLATED:<Property>`), and against the
unmutated source it must report none.

- The core scheduler (`model/Scheduler.tla`, `properties/SchedulerCore.tla`): the harness runs the
  shared workloads (`core_rs.workloads`) and checks C1 `Depth`, C2 `Window`, C3 `Isolation`,
  C4 `Order`, R1 `FromCandidates`, R2 `InOrder`, R3 `Stated`, S2 `Watchdog` and R4 `Incremental`
  of every input, and that no launch computes more tokens than were stated for it (the core's
  half of `KvScheduler`'s S1 `Reads`). Hazards: `NoDepth` and `NoWindow` (the decision lends a
  full group, a request at its window's depth), `AnyFinish`, `KeepPending`, `NoWatchdog`,
  `NoCheck` (no `Pinned` judgment), `PastEnd` (no `BeyondPending` judgment) and `Twice`
  (`accepts` admits work of a request the step names).
- The executor (`model/KvExecutor.tla`), whose parties (`Sequencer`, `Rank`,
  `merge`, `Word` of `core/src/scheduler/executor.rs` and its `rank.rs` and
  `word.rs`) the harness runs as the engine does, with batches that end out
  of order, and checks X2 `Stamped`, X3 `Completed` and `Rising`, and
  `KvScheduler`'s S4 `Stamps` of: `LargestWord` (the word is the largest
  reported number), `LaunchReport` (a rank states its last launched batch
  ended while a batch is still open), `EndedStamp` (a release is stamped
  with what the rank stated ended, not its last launched batch) and
  `Unstamped` (a release's stamps merge to no stamp).
- The serving/KV view and host tier, whose executable guards live in
  `backends/engine/src/scheduler/serving/` and whose laws S3 and S5 are Verus lemmas of
  `core/src/scheduler/safety.rs`: `NoResync` and `StoreLoop` mutate the lemma's statement and Verus must
  reject it; the engine guards are checked verbatim.

Usage:
    rust_hazards.py [--deps-dir DIR] [--workers N]
"""

from __future__ import annotations

import argparse
import concurrent.futures
import dataclasses
import re
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
VERIF_DIR = HERE.parents[1]
REPO = VERIF_DIR.parents[1]

# The shared runner of `tools/verification/` before this folder, whose runner has its name.
sys.path.insert(0, str(VERIF_DIR))
sys.path.append(str(HERE))
import core_rs  # noqa: E402
import rust_hazards as shared_hazards  # noqa: E402
import tool_paths as _tool_paths  # noqa: E402

VERUS_BIN = _tool_paths.find_verus()
# The scheduler machine's parts whose guards the hazards mutate.
OBSERVERS_RS = "core/src/scheduler/observers.rs"
CHECK_RS = "core/src/scheduler/check.rs"
LAUNCH_RS = "core/src/scheduler/launch.rs"
HANDLERS_RS = "core/src/scheduler/handlers.rs"
PROPOSAL_RS = "core/src/scheduler/proposal.rs"
SAFETY_RS = "core/src/scheduler/safety.rs"
EXECUTOR_RS = "core/src/scheduler/executor.rs"
RANK_RS = "core/src/scheduler/executor/rank.rs"
WORD_RS = "core/src/scheduler/executor/word.rs"
SERVING_PREEMPT_RS = "core/src/serving/ops/preemption.rs"
SERVING_DECISION_RS = "core/src/serving/ops/decision.rs"
SERVING_MOD_RS = "core/src/serving/ops.rs"
SERVING_DRAIN_RS = "core/src/serving/ops/drain.rs"
SERVING_DISAGG_RS = "core/src/serving/ops/disaggregation.rs"

# Engine guards of the hazards whose code lives in the engine, checked verbatim so that a change
# of them is seen here.
ENGINE_SIBLING_GUARDS: tuple[tuple[str, str, str], ...] = (
    (
        "ViewUnheld",
        "backends/engine/src/scheduler/serving/mod.rs",
        "if entry.moving\n"
        "            || entry.pins > 0\n"
        "            || !entry.missing.is_empty()\n"
        "            || self.yielding.contains(&id)\n"
        "        {",
    ),
    (
        "ViewUnheld_room",
        "backends/engine/src/scheduler/serving/mod.rs",
        "if !entry.has_room(ahead.saturating_add(step)) {",
    ),
    (
        "NoResync",
        "backends/engine/src/scheduler/serving/mod.rs",
        'self.relieve(id, index, top, credited, "shortage");',
    ),
    (
        "NoResync_beyond",
        "backends/engine/src/scheduler/serving/relief.rs",
        "self.shortages.insert(index);",
    ),
    (
        "TrustView",
        "backends/engine/src/scheduler/serving/blocks.rs",
        "entry.missing.push((\n"
        "            class,\n"
        "            at.saturating_add(held),\n"
        "            at.saturating_add(named),\n"
        "            vanished,\n"
        "        ));",
    ),
    (
        "StoreLoop_skipped",
        "backends/engine/src/scheduler/serving/tier.rs",
        "StoreEnd::Skipped => {}",
    ),
    (
        "DrainShrinkRelistCatalogue",
        "backends/engine/src/scheduler/mod.rs",
        "if asked < given && self.draining.is_some() && self.has_cached_evictables() {",
    ),
    (
        "DrainShrinkNoAsideSpin",
        "backends/engine/src/scheduler/mod.rs",
        "if !progressed && drain.retry_shrink_at.is_some_and(|at| Instant::now() < at) {",
    ),
    (
        "StoreLoop",
        "backends/engine/src/scheduler/serving/mod.rs",
        "if !self.hosted.contains(&class) || self.offered.contains(&key) {",
    ),
    (
        "ImportShortageExpand",
        "backends/engine/src/scheduler/serving/blocks.rs",
        "let expanded = self.expand_for_import_shortage(&needs, &in_flight);",
    ),
)

HARNESS_RS = core_rs.COMMON_RS + core_rs.RUNS_RS + (HERE / "harness.rs").read_text()
SERVING_HARNESS_RS = (HERE / "serving_harness.rs").read_text()


def guard(
    name: str,
    prop: str,
    old: str,
    new: str,
    path: str,
) -> shared_hazards.HazardSpec:
    """A hazard replacing the guard `old` of the source `path` with `new`."""
    return shared_hazards.HazardSpec(
        name=name,
        expected_prop=prop,
        mutations=(shared_hazards.Mutation(path, old, new),),
    )


MODEL = shared_hazards.ModelSpec(
    name="scheduler",
    roots=("scheduler",),
    harness_rs=HARNESS_RS,
    hazards=(
        # The core scheduler (`Scheduler.tla`'s hazards, and the core's half of `PastEnd`).
        guard(
            "NoDepth",
            "Depth|FromCandidates",
            "if self.running[g] < self.budget.queue_depth {\n                groups.push(g as GroupId);",
            "if true {\n                groups.push(g as GroupId);",
            OBSERVERS_RS,
        ),
        guard(
            "NoWindow",
            "Window|FromCandidates",
            "if r.pending > 0 && r.in_flight < self.budget.call_window && room {",
            "if r.pending > 0 && room {",
            OBSERVERS_RS,
        ),
        guard(
            "AnyFinish",
            "InOrder",
            "|| self.group_steps[g_idx][0] != step",
            "",
            HANDLERS_RS,
        ),
        guard(
            "KeepPending",
            "Stated|FromCandidates",
            "pending: 0,\n                            group: Some(batch.group),",
            "pending: self.requests[idx].1.pending,\n                            group: Some(batch.group),",
            LAUNCH_RS,
        ),
        guard(
            "NoWatchdog",
            "Watchdog",
            "if next_idle > self.stall && stalled.is_none() {",
            "if false && next_idle > self.stall && stalled.is_none() {",
            CHECK_RS,
        ),
        guard(
            "NoCheck",
            "Isolation",
            "Some(rg) => rg != batch.group,",
            "Some(rg) => false,",
            CHECK_RS,
        ),
        guard(
            "PastEnd",
            "Reads",
            "if work.tokens > req_pending {",
            "if false && work.tokens > req_pending {",
            CHECK_RS,
        ),
        guard(
            "Twice",
            "Incremental",
            "if !self.is_ready(request) || named {",
            "if !self.is_ready(request) {",
            PROPOSAL_RS,
        ),
        # The executor's parties (`KvExecutor.tla`'s hazards, and
        # `KvScheduler`'s `Unstamped` at the merge of a release's stamps).
        guard(
            "LargestWord",
            "Completed",
            "        if ended[k] < acc {",
            "        if ended[k] > acc {",
            WORD_RS,
        ),
        guard(
            "LaunchReport",
            "Completed",
            "        } else {\n            self.open[0] - 1\n        };",
            "        } else {\n            self.launched\n        };",
            RANK_RS,
        ),
        guard(
            "EndedStamp",
            "Stamped",
            "            res == self.launched_view(),\n"
            "    {\n        self.launched\n    }",
            "            res == self.launched_view(),\n"
            "    {\n        self.ended\n    }",
            RANK_RS,
        ),
        guard(
            "Unstamped",
            "Stamps",
            "        res == spec_merge(stamp, other),\n{\n"
            "    if stamp >= other {\n        stamp\n"
            "    } else {\n        other\n    }\n}",
            "        res == spec_merge(stamp, other),\n{\n    0\n}",
            EXECUTOR_RS,
        ),
    ),
)

SERVING_MODEL = shared_hazards.ModelSpec(
    name="serving",
    roots=("serving",),
    harness_rs=SERVING_HARNESS_RS,
    hazards=(
        guard(
            "EvictRoCacheOnRwShortage",
            "DualArenaReliefIsolation",
            "    match (shortage_role, cache_role) {\n"
            "        (ArenaRole::Mutable, ArenaRole::Immutable) => false,\n"
            "        _ => true,\n"
            "    }",
            "    let _ = (shortage_role, cache_role);\n    true",
            SERVING_PREEMPT_RS,
        ),
        guard(
            "CreditRoEvictToRw",
            "DualArenaReliefIsolation",
            "    match cache_role {\n"
            "        ArenaRole::Immutable => false,\n"
            "        ArenaRole::Mutable => true,\n"
            "    }",
            "    let _ = cache_role;\n    true",
            SERVING_PREEMPT_RS,
        ),
        guard(
            "PreemptZeroPageVictim",
            "NoZeroPagePreemption",
            "            if c.oversized && c.held_rw > 0 && !(alone && c.request == short_req) {",
            "            if c.oversized && !(alone && c.request == short_req) {",
            SERVING_PREEMPT_RS,
        ),
        guard(
            "StarveDecodeBehindGrowingShortage",
            "ShortWaitExclusionAndWake",
            "        self.demand(request, 0);",
            "        let _ = request;",
            SERVING_PREEMPT_RS,
        ),
        guard(
            "SpinOnZeroPlaced",
            "NoZeroPlacedBusySpin",
            "        if !self.has_deferrable_withheld() {\n            return None;\n        }",
            "        if false && !self.has_deferrable_withheld() {\n            return None;\n        }",
            SERVING_DECISION_RS,
        ),
    ),
)

DRAIN_WAVE_MODEL = shared_hazards.ModelSpec(
    name="drain-wave",
    roots=("serving",),
    harness_rs=(HERE / "drain_wave_harness.rs").read_text(),
    hazards=(
        shared_hazards.HazardSpec(
            name="DoubleLend",
            expected_prop="LendAtMostOnce",
            mutations=(
                shared_hazards.Mutation(
                    SERVING_DRAIN_RS,
                    "                e.ended.is_none() && e.handoff.is_none(),",
                    "                e.ended.is_none(),",
                ),
                shared_hazards.Mutation(
                    SERVING_DISAGG_RS,
                    "            Some(e) => e.id == request && !e.reserved && e.rows == 0 && e.ended.is_none() && e.handoff.is_none()",
                    "            Some(e) => e.id == request && !e.reserved && e.rows == 0 && e.ended.is_none()",
                ),
            ),
        ),
        guard(
            "WaveExceedsBound",
            "WaveWidthBound",
            "        } else if self.wave.done == 0 {\n            1\n        } else {\n            2",
            "        } else {\n            4",
            SERVING_DRAIN_RS,
        ),
        guard(
            "ExpandDuringDrain",
            "NoExpandDuringDrain",
            "    pub fn allows_arena_expansion(&self) -> bool {\n        !self.cordoned\n    }",
            "    pub fn allows_arena_expansion(&self) -> bool {\n        true\n    }",
            SERVING_MOD_RS,
        ),
        guard(
            "NoDeadlineFallback",
            "Progress",
            "        if self.fallback.is_some() && !self.fallback_passed() {",
            "        if self.fallback.is_some() {",
            SERVING_DRAIN_RS,
        ),
    ),
)


@dataclasses.dataclass(frozen=True)
class VerusLawHazard:
    """KV-view/host-tier hazard verified by Verus S3/S5 laws.

    The laws are lemmas of `core/src/scheduler/safety.rs`.

    The executable engine guards live in `backends/engine/src/scheduler/kv/`.
    """

    name: str
    expected_prop: str
    verus_fn: str
    engine_note: str
    mutations: tuple[shared_hazards.Mutation, ...]


VERUS_LAW_HAZARDS: tuple[VerusLawHazard, ...] = (
    VerusLawHazard(
        name="NoResync",
        expected_prop="NoFullLoop",
        verus_fn="lemma_kv_s3_preserved",
        engine_note=(
            "engine guard in backends/engine/src/scheduler/serving/ (`self.relieve` / `self.shortages`)"
        ),
        mutations=(
            shared_hazards.Mutation(
                rel_path=SAFETY_RS,
                old="let stale1 = pre.stale || got_full;",
                new="let stale1 = pre.stale;",
            ),
        ),
    ),
    VerusLawHazard(
        name="StoreLoop",
        expected_prop="NoStoreLoop",
        verus_fn="lemma_kv_s5_no_immediate_reoffer",
        engine_note=(
            "engine guard in backends/engine/src/scheduler/serving/ (`self.offered` / `StoreEnd::Skipped`)"
        ),
        mutations=(
            shared_hazards.Mutation(
                rel_path=SAFETY_RS,
                old="&& (v.host_stores > v.refused[key].0 || v.word_host_free > v.refused[key].1)",
                new="&& true",
            ),
        ),
    ),
)


def run_verus_law_case(
    haz: VerusLawHazard,
    mutated: bool,
    deps_tuple: tuple[Path, Path, Path, Path],
) -> tuple[bool, str]:
    env = _tool_paths.cargo_env()
    label = f"scheduler {haz.name}"

    with tempfile.TemporaryDirectory(prefix=f"verus-haz-{haz.name}-") as tmp:
        tmp_path = Path(tmp)
        src_dir = tmp_path / "src"
        shared_hazards.copy_core_subset(MODEL.roots, src_dir, MODEL.harness_rs)
        if mutated:
            try:
                shared_hazards.apply_mutations(src_dir, haz.mutations)
            except Exception as exc:
                return (
                    False,
                    f"FAIL  rust-hazard {label}: mutation setup error: {exc}",
                )

        # Confirm the copy compiles cleanly with rustc.
        core_rlib = tmp_path / "libhlse_core.rlib"
        res_lib = shared_hazards.compile_core_rlib(src_dir, core_rlib, deps_tuple)
        if res_lib.returncode != 0:
            return (
                False,
                f"FAIL  rust-hazard {label}: rustc compile failed:\n{res_lib.stderr[-1200:]}",
            )

        # Verify the S3/S5 law with Verus on the isolated core subset.
        res_v = subprocess.run(
            [
                str(VERUS_BIN),
                "--edition=2024",
                "--crate-type=lib",
                "--triggers-mode",
                "silent",
                "--verify-only-module",
                "scheduler::safety",
                "--verify-function",
                haz.verus_fn,
                str(src_dir / "lib.rs"),
            ],
            capture_output=True,
            text=True,
            env=env,
            timeout=60,
        )
        combined = (res_v.stdout + "\n" + res_v.stderr).strip()
        if not mutated:
            if res_v.returncode == 0 and "0 errors" in combined:
                return (
                    True,
                    f"ok    rust-baseline scheduler-{haz.verus_fn}: verified (0 errors)",
                )
            return (
                False,
                f"FAIL  rust-baseline scheduler-{haz.verus_fn}: rc={res_v.returncode}, {combined[-400:]}",
            )

        if res_v.returncode != 0 and re.search(
            r"error: postcondition not satisfied|1 errors|verification results::.*\b[1-9]\d* errors",
            combined,
        ):
            return (
                True,
                f"ok    rust-hazard {label}: VIOLATED:{haz.expected_prop} ({haz.verus_fn} rejected; {haz.engine_note})",
            )
        return (
            False,
            f"FAIL  rust-hazard {label}: expected Verus failure for {haz.expected_prop}, rc={res_v.returncode}, out={combined[-400:]}",
        )


def verify_engine_sibling_guards() -> tuple[bool, str]:
    for label, rel, snip in ENGINE_SIBLING_GUARDS:
        path = REPO / rel
        if not path.is_file():
            return False, f"FAIL  engine-guard {label}: missing file {rel}"
        count = path.read_text().count(snip)
        if count != 1:
            return (
                False,
                f"FAIL  engine-guard {label}: expected 1 occurrence of {snip!r} in {rel}, found {count}",
            )
    return (
        True,
        f"ok    engine-guards scheduler: {len(ENGINE_SIBLING_GUARDS)} engine KV/view guards found verbatim",
    )


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Run the Rust-side hazards of the scheduler and the executor."
    )
    ap.add_argument("--deps-dir", type=Path, default=None)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    deps_tuple = shared_hazards.find_compatible_verus_deps(args.deps_dir)

    ok, msg = verify_engine_sibling_guards()
    print(msg)
    if not ok:
        return 1

    # The unmutated source passes all three harnesses and the Verus laws.
    ok, msg = shared_hazards.build_and_run_case(MODEL, None, deps_tuple)
    print(msg)
    if not ok:
        return 1
    ok, msg = shared_hazards.build_and_run_case(SERVING_MODEL, None, deps_tuple)
    print(msg)
    if not ok:
        return 1
    ok, msg = shared_hazards.build_and_run_case(
        DRAIN_WAVE_MODEL, None, deps_tuple
    )
    print(msg)
    if not ok:
        return 1
    all_ok = True
    with concurrent.futures.ThreadPoolExecutor(
        max_workers=args.workers
    ) as pool:
        for ok, msg in pool.map(
            lambda haz: run_verus_law_case(haz, False, deps_tuple),
            VERUS_LAW_HAZARDS,
        ):
            print(msg)
            all_ok &= ok
    if not all_ok:
        return 1

    # Every hazard breaks its property.
    with concurrent.futures.ThreadPoolExecutor(
        max_workers=args.workers
    ) as pool:
        futures = [
            pool.submit(
                shared_hazards.build_and_run_case, MODEL, haz, deps_tuple
            )
            for haz in MODEL.hazards
        ]
        futures += [
            pool.submit(
                shared_hazards.build_and_run_case,
                SERVING_MODEL,
                haz,
                deps_tuple,
            )
            for haz in SERVING_MODEL.hazards
        ]
        futures += [
            pool.submit(
                shared_hazards.build_and_run_case,
                DRAIN_WAVE_MODEL,
                haz,
                deps_tuple,
            )
            for haz in DRAIN_WAVE_MODEL.hazards
        ]
        futures += [
            pool.submit(run_verus_law_case, haz, True, deps_tuple)
            for haz in VERUS_LAW_HAZARDS
        ]
        for future in futures:
            ok, msg = future.result()
            print(msg)
            all_ok &= ok
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
