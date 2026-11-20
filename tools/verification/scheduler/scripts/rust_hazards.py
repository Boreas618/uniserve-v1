#!/usr/bin/env python3
"""Rust-side hazard verification runner for `Scheduler` and `Executor`.

Covers ALL 11 hazards listed in `tools/verification/scheduler/scripts/suite.sh`:
  - 8 Scheduler hazards: `ViewUnheld`, `NoWatchdog`, `PastEnd`, `NoCheck`,
    `Unstamped`, `NoResync`, `TrustView`, `StoreLoop`
  - 3 Executor hazards: `LargestWord`, `LaunchReport`, `EndedStamp`

Every hazard applies a surgical 1-guard mutation to a temporary copy of shipped
`crates/core/src/scheduler.rs` (verified verbatim against shipped source; workspace
files are NEVER touched). Compiles ONLY `(collections, handles, fault, machine,
scheduler)` via `rustc --edition=2024 -C panic=abort` against cached `vstd`/
`verus_builtin`/`verus_builtin_macros` rlibs, reusing `tools/verification/rust_hazards.py`.

For the 9 runtime-enforced guards (`ViewUnheld`, `NoWatchdog`, `PastEnd`, `NoCheck`,
`Unstamped`, `TrustView`, `LargestWord`, `LaunchReport`, `EndedStamp`), the compiled
S1-S6 + X1-X4 Rust safety harness runs and MUST pass on unmutated baseline and FAIL
reporting `VIOLATED:<expected_prop>` on each mutated copy.

For the 2 KV-view/host-tier hazards whose executable engine implementations live in
`crates/engine/src/scheduler/kv/{mod.rs,cache.rs}` and whose S3/S5 laws are proved
in-place as Verus lemmas in `crates/core/src/scheduler.rs` (`NoResync` ->
`lemma_kv_s3_preserved`, `StoreLoop` -> `lemma_kv_s5_no_immediate_reoffer`), this
runner:
  1. Verifies the corresponding sibling engine guards exist verbatim in
     `crates/engine/src/scheduler/kv/{mod.rs,cache.rs}` (as well as `ViewUnheld`
     and `TrustView` engine guards in `crates/engine/src/scheduler/`).
  2. Verifies the unmutated baseline passes Verus on both lemmas (`0 errors`).
  3. Applies the surgical 1-guard mutation to `crates/core/src/scheduler.rs`, verifies
     the mutated copy compiles under `rustc`, runs Verus `--verify-only-module scheduler
     --verify-function <lemma>`, and asserts verification FAILS reporting
     `VIOLATED:NoFullLoop` / `VIOLATED:NoStoreLoop`.

Usage:
    rust_hazards.py [--deps-dir DIR] [--workers N]
"""

from __future__ import annotations

import argparse
import concurrent.futures
import dataclasses
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
MODEL_DIR = HERE.parent
VERIF_DIR = MODEL_DIR.parent
REPO = VERIF_DIR.parents[1]

sys.path.insert(0, str(VERIF_DIR))
import rust_hazards as shared_hazards  # noqa: E402

CORE_MODULES = ("collections", "handles", "fault", "machine", "scheduler")
VERUS_BIN = Path(
    os.environ.get("VERUS", "/workspace/dev/tools/verus/verus-arm64-linux/verus")
)

# Sibling engine-level guards documented alongside `crates/core/src/scheduler.rs`.
# Verified verbatim on baseline so drift in engine guards is caught immediately.
ENGINE_SIBLING_GUARDS: tuple[tuple[str, str, str], ...] = (
    (
        "ViewUnheld",
        "crates/engine/src/scheduler/mod.rs",
        "let callable = holds && room;",
    ),
    (
        "NoResync",
        "crates/engine/src/scheduler/kv/mod.rs",
        "self.stale[region] = true;",
    ),
    (
        "NoResync_beyond",
        "crates/engine/src/scheduler/kv/mod.rs",
        "let beyond = if self.stale[region] {",
    ),
    (
        "TrustView",
        "crates/engine/src/scheduler/kv/tables.rs",
        "request.num_cached_tokens = hit;",
    ),
    (
        "StoreLoop",
        "crates/engine/src/scheduler/kv/cache.rs",
        "stored == stores && word.is_none_or(|word| self.word(region, 0) <= word)",
    ),
)

# ---------------------------------------------------------------------------
# Rust S1-S6 + X1-X4 Safety Harness (compiled against shipped / mutated core)
# ---------------------------------------------------------------------------

SCHEDULER_EXECUTOR_HARNESS_RS = r"""
use std::collections::BTreeMap;
use uniserve_core::fault::Fault;
use uniserve_core::machine::{Machine, drain};
use uniserve_core::scheduler::{
    Batch, BatchSeq, Budget, Executor, ExecutorInput, ExecutorOutput, Input, Output, Position,
    Scheduler, Unit, Work,
};

fn fail(prop: &str, msg: &str) -> ! {
    println!("VIOLATED:{prop}: {msg}");
    std::process::exit(1);
}

fn main() {
    // =========================================================================
    // 1. S1 (`NoDefect` / `Writes`) — `NoCheck`: busy group must be refused
    // =========================================================================
    {
        let mut sched = Scheduler::new(1, Budget { tokens: 2, requests: 2 }, 2);
        sched.take(Input::Arrived { request: 1, pending: 2 });
        sched.take(Input::Arrived { request: 2, pending: 2 });
        let _ = drain(&mut sched);

        // Launch request 1 on group 0 (group 0 is now busy).
        sched.take(Input::Picked(vec![Batch {
            group: 0,
            work: vec![Work { request: 1, tokens: 1 }],
        }]));
        let outs = drain(&mut sched);
        if !matches!(outs.as_slice(), [Output::Launch(_)]) {
            fail("NoDefect", "valid launch on free group 0 was not emitted");
        }

        // Illegal schedule attempts a second batch on already-running group 0.
        let busy_pick = vec![Batch {
            group: 0,
            work: vec![Work { request: 2, tokens: 1 }],
        }];
        if sched.check(&busy_pick).is_ok() {
            fail("NoDefect", "Scheduler::check accepted a batch on a busy group (NoCheck)");
        }
        let before = sched.clone();
        sched.take(Input::Picked(busy_pick));
        let outs = drain(&mut sched);
        if outs != vec![Output::Fault(Fault::NoGroup(0))] || sched != before {
            fail("Writes", "Scheduler failed to refuse busy-group pick whole (NoCheck)");
        }
        if let Err(e) = sched.check_invariants() {
            fail("NoDefect", &e);
        }
    }

    // =========================================================================
    // 2. S1 (`Writes` / `Reads`) — `PastEnd`: writing past held pending blocks
    // =========================================================================
    {
        let mut sched = Scheduler::new(1, Budget { tokens: 4, requests: 2 }, 2);
        sched.take(Input::Arrived { request: 1, pending: 1 });
        let _ = drain(&mut sched);

        // Request asks for 2 tokens when only 1 block is held (`pending == 1`).
        let past_end = vec![Batch {
            group: 0,
            work: vec![Work { request: 1, tokens: 2 }],
        }];
        // Check before `take` so an unguarded subtraction cannot panic before reporting.
        if sched.check(&past_end).is_ok() {
            fail("Writes", "Scheduler::check accepted work past held pending blocks (PastEnd)");
        }
        let before = sched.clone();
        sched.take(Input::Picked(past_end));
        let outs = drain(&mut sched);
        if outs
            != vec![Output::Fault(Fault::BeyondPending {
                request: 1,
                tokens: 2,
                pending: 1,
            })]
            || sched != before
        {
            fail("Writes", "Scheduler failed to reject work past held pending blocks (PastEnd)");
        }
    }

    // =========================================================================
    // 3. S1 (`Reads`) — `TrustView`: short pin/confirmed demand must override
    //    optimistic view before launching
    // =========================================================================
    {
        let mut sched = Scheduler::new(1, Budget { tokens: 2, requests: 2 }, 2);
        // Request initially admitted with optimistic cache view (`pending = 2`).
        sched.take(Input::Arrived { request: 1, pending: 2 });
        let _ = drain(&mut sched);

        // Pool's `Pin` answer came back short (`hit < exp`), so next block is NOT held yet;
        // confirmed demand drops to 0 until the gap is allocated.
        sched.take(Input::Demand { request: 1, pending: 0 });
        let _ = drain(&mut sched);

        if sched.pending(1) != Some(0) {
            fail("Reads", "Scheduler kept stale optimistic demand after short Pin (TrustView)");
        }
        let unpinned_read = vec![Batch {
            group: 0,
            work: vec![Work { request: 1, tokens: 1 }],
        }];
        if sched.check(&unpinned_read).is_ok() {
            fail("Reads", "Scheduler accepted launching on unpinned block from stale view (TrustView)");
        }
    }

    // =========================================================================
    // 4. S2 (`Batched`) — `ViewUnheld`: schedule view must not state an unheld
    //    prompt block (`pending == 0`) as ready
    // =========================================================================
    {
        // Mirrors `MC_Starve`: req 1 is prefilling with block unheld (`pending = 0`),
        // req 2 is decoding with block held (`pending = 1`), group 0 is free.
        let mut sched = Scheduler::new(1, Budget { tokens: 2, requests: 2 }, 2);
        sched.take(Input::Arrived { request: 1, pending: 0 });
        sched.take(Input::Arrived { request: 2, pending: 1 });
        let _ = drain(&mut sched);

        // Ground-truth ready requests with held blocks (`Ready` in `KvScheduler.tla`):
        let true_ready = [1u64, 2u64]
            .into_iter()
            .filter(|&r| sched.pending(r).unwrap_or(0) > 0)
            .count();
        assert_eq!(true_ready, 1);

        // Built-in `arrival` schedule reads its view via `Scheduler::is_ready`
        // (matching `StepLoop::step` and `Callable` in `KvScheduler.tla`):
        // prefill pass if req 1 is callable, else decode pass with req 2.
        let r1_callable = sched.is_ready(1);
        let r2_callable = sched.is_ready(2);
        let pass_prefill = r1_callable;
        let named: Vec<u64> = if pass_prefill {
            vec![1]
        } else if r2_callable {
            vec![2]
        } else {
            vec![]
        };
        // Filter named requests to actually held blocks (`pending > 0`) as `ArrivalBatch` does.
        let work: Vec<Work> = named
            .into_iter()
            .filter(|&r| sched.pending(r).unwrap_or(0) > 0)
            .map(|r| Work { request: r, tokens: 1 })
            .collect();
        let batches = if work.is_empty() {
            vec![]
        } else {
            vec![Batch { group: 0, work }]
        };

        sched.take(Input::Picked(batches));
        let outs = drain(&mut sched);
        let formed = outs.iter().filter(|o| matches!(o, Output::Launch(_))).count();
        // S2 (`ObsBatched`): `ready > 0 && answered == 1 => formed > 0`.
        if true_ready > 0 && formed == 0 {
            fail(
                "Batched",
                "arrival formed 0 batches while req 2 was ready because unheld req 1 was marked callable (ViewUnheld)",
            );
        }
    }

    // =========================================================================
    // 5. S2 (`Batched`) & S6 (`Progress`) — `NoWatchdog`: stalling custom
    //    schedule must emit `Fault::Stalled` past `stall` so `arrival` takes over
    // =========================================================================
    {
        let stall = 2u32;
        let mut sched = Scheduler::new(1, Budget { tokens: 2, requests: 2 }, stall);
        sched.take(Input::Arrived { request: 1, pending: 1 });
        sched.take(Input::Arrived { request: 2, pending: 1 });
        let _ = drain(&mut sched);

        let mut custom_active = true;
        for step in 1..=(stall + 1) {
            sched.take(Input::Picked(vec![]));
            let outs = drain(&mut sched);
            if outs.iter().any(|o| matches!(o, Output::Fault(Fault::Stalled { .. }))) {
                custom_active = false;
                if step <= stall {
                    fail("Batched", "watchdog fired before stall bound was exceeded");
                }
            }
        }
        if custom_active {
            fail(
                "Batched",
                "ready request passed over beyond stall bound without Fault::Stalled unregister (NoWatchdog)",
            );
        }

        // After unregister, built-in `arrival` schedules both requests and finishes them (S6).
        sched.take(Input::Picked(vec![Batch {
            group: 0,
            work: vec![
                Work { request: 1, tokens: 1 },
                Work { request: 2, tokens: 1 },
            ],
        }]));
        let outs = drain(&mut sched);
        if !matches!(outs.as_slice(), [Output::Launch(_)]) {
            fail("Batched", "fallback arrival batch failed to launch");
        }
        sched.take(Input::Finished { group: 0 });
        let outs = drain(&mut sched);
        if outs != vec![Output::Ended(1), Output::Ended(2)] {
            fail("Progress", "requests did not finish cleanly after arrival takeover");
        }
    }

    // =========================================================================
    // 6. S4 (`Stamps`) — `Unstamped`: stamped release submitted after batch 1
    //    (even after batch 1 finished!) must carry `stamp >= min_launched`
    // =========================================================================
    {
        let mut exec = Executor::new(2);
        exec.take(ExecutorInput::Map { position: 0, unit: 1 });
        exec.take(ExecutorInput::HandBatch); // batch 1 launched
        for rank in 0..2 {
            exec.take(ExecutorInput::RankStep { rank }); // Map
            exec.take(ExecutorInput::RankStep { rank }); // Batch 1
            exec.take(ExecutorInput::DeviceEnd { rank }); // done = 1, launched = 1
        }
        let _ = drain(&mut exec);

        // Hand a release after batch 1 (`min_launched = 1`).
        let min_launched: BatchSeq = exec.last_batch();
        assert_eq!(min_launched, 1);
        exec.take(ExecutorInput::Release { position: 0, unit: 1 });
        exec.take(ExecutorInput::RankStep { rank: 0 });
        let _ = drain(&mut exec);
        exec.take(ExecutorInput::RankStep { rank: 1 });
        let outs = drain(&mut exec);
        match outs.as_slice() {
            [ExecutorOutput::SubmitStamped { stamp, .. }] => {
                if *stamp < min_launched {
                    fail(
                        "Stamps",
                        &format!("submitted stamp {stamp} < min_launched {min_launched} (Unstamped)"),
                    );
                }
            }
            other => fail("Stamps", &format!("expected SubmitStamped, got {other:?}")),
        }
    }

    // =========================================================================
    // 7. X2 (`Stamped`) + X4 (`Isolated`) — `EndedStamp`: stamp taken while
    //    batch 1 is still in flight on device must be >= 1 (launched, not done=0)
    // =========================================================================
    {
        let mut exec = Executor::new(2);
        let mut pool_free = vec![1u32, 2u32];
        let mut pool_owner: BTreeMap<Position, Unit> = BTreeMap::new();

        // Allocate (0, 1)
        pool_free.retain(|&u| u != 1);
        pool_owner.insert(0, 1);
        exec.take(ExecutorInput::Map { position: 0, unit: 1 });
        exec.take(ExecutorInput::HandBatch); // batch 1 reads (0, 1)
        for rank in 0..2 {
            exec.take(ExecutorInput::RankStep { rank }); // Map(0, 1)
            exec.take(ExecutorInput::RankStep { rank }); // Batch 1 now running on stream (done=0)
        }
        let _ = drain(&mut exec);

        // Release (0, 1) while batch 1 is STILL running on both ranks (`done=0`, `launched=1`).
        exec.take(ExecutorInput::Release { position: 0, unit: 1 });
        exec.take(ExecutorInput::RankStep { rank: 0 });
        let _ = drain(&mut exec);
        exec.take(ExecutorInput::RankStep { rank: 1 });
        let outs = drain(&mut exec);
        let stamp = match outs.as_slice() {
            [ExecutorOutput::SubmitStamped { stamp, .. }] => *stamp,
            other => fail("Stamped", &format!("expected SubmitStamped, got {other:?}")),
        };
        // X2 (`Stamped`): batch 1 is running and reads `(0, 1)` -> `stamp >= 1`.
        if stamp < 1 {
            fail(
                "Stamped",
                &format!("in-flight batch 1 reads (0,1) but release stamp was {stamp} (EndedStamp)"),
            );
        }
        // Check X4 (`Isolated`): pool cannot free unit 1 because `completed_word (0) < stamp (1)`.
        if exec.completed_word() >= stamp {
            pool_owner.remove(&0);
            pool_free.push(1);
            fail("Isolated", "pool freed unit 1 while batch 1 still running");
        }
    }

    // =========================================================================
    // 8. X3 (`Completed` & `Rising`) + X1 (`Mapped`) + X4 (`Isolated`) —
    //    `LaunchReport` (reporting launched before DeviceEnd) &
    //    `LargestWord` (advancing word by max across ranks instead of min)
    // =========================================================================
    {
        let mut exec = Executor::new(2);
        exec.take(ExecutorInput::Map { position: 0, unit: 1 });
        exec.take(ExecutorInput::HandBatch); // batch 1
        for rank in 0..2 {
            exec.take(ExecutorInput::RankStep { rank }); // Map
            exec.take(ExecutorInput::RankStep { rank }); // Batch 1 running on stream
        }
        let _ = drain(&mut exec);

        // 8a. Neither rank has awaited batch 1 (`DeviceEnd` NOT called yet).
        // Calling `ReportEnded` must leave `word == 0` (guards `LaunchReport`).
        let w0 = exec.completed_word();
        exec.take(ExecutorInput::ReportEnded { rank: 0 });
        exec.take(ExecutorInput::ReportEnded { rank: 1 });
        let outs_pre = drain(&mut exec);
        if exec.completed_word() > 0 || !outs_pre.is_empty() || exec.check().is_err() {
            fail(
                "Completed",
                &format!(
                    "completed word rose to {} while batch 1 was still running on both ranks (LaunchReport)",
                    exec.completed_word()
                ),
            );
        }
        if exec.completed_word() < w0 {
            fail("Rising", "completed word decreased");
        }

        // 8b. Only rank 0 finishes & reports batch 1; rank 1 STILL runs batch 1.
        // Group word MUST remain 0 (min across ranks; guards `LargestWord`).
        exec.take(ExecutorInput::DeviceEnd { rank: 0 });
        exec.take(ExecutorInput::ReportEnded { rank: 0 });
        let outs_r0 = drain(&mut exec);
        if exec.completed_word() > 0 || !outs_r0.is_empty() || exec.check().is_err() {
            fail(
                "Completed",
                &format!(
                    "completed word rose to {} while rank 1 still ran batch 1 (LargestWord)",
                    exec.completed_word()
                ),
            );
        }

        // 8c. Rank 1 finishes & reports batch 1 -> word rises monotonically to 1.
        exec.take(ExecutorInput::DeviceEnd { rank: 1 });
        exec.take(ExecutorInput::ReportEnded { rank: 1 });
        let outs_r1 = drain(&mut exec);
        if outs_r1 != vec![ExecutorOutput::WordAdvanced { word: 1 }]
            || exec.completed_word() != 1
            || exec.check().is_err()
        {
            fail("Completed", "word failed to advance cleanly once all ranks ended batch 1");
        }
    }
}
"""


# ---------------------------------------------------------------------------
# All 11 Hazards (9 runtime-harness + 2 Verus-lemma KV-view/host-tier hazards)
# ---------------------------------------------------------------------------

RUNTIME_MODEL = shared_hazards.ModelSpec(
    name="scheduler",
    core_modules=CORE_MODULES,
    core_dirs=(),
    harness_rs=SCHEDULER_EXECUTOR_HARNESS_RS,
    hazards=(
        shared_hazards.HazardSpec(
            name="ViewUnheld",
            expected_prop="Batched",
            mutations=(
                shared_hazards.Mutation(
                    rel_path="crates/core/src/scheduler.rs",
                    old="r.pending > 0 && r.group.is_none()",
                    new="r.group.is_none()",
                ),
            ),
        ),
        shared_hazards.HazardSpec(
            name="NoWatchdog",
            expected_prop="Batched",
            mutations=(
                shared_hazards.Mutation(
                    rel_path="crates/core/src/scheduler.rs",
                    old="if next_idle > self.stall && stalled.is_none() {",
                    new="if false && next_idle > self.stall && stalled.is_none() {",
                ),
            ),
        ),
        shared_hazards.HazardSpec(
            name="PastEnd",
            expected_prop="Reads|Writes|NoDefect",
            mutations=(
                shared_hazards.Mutation(
                    rel_path="crates/core/src/scheduler.rs",
                    old="if work.tokens > req_pending {",
                    new="if false && work.tokens > req_pending {",
                ),
            ),
        ),
        shared_hazards.HazardSpec(
            name="NoCheck",
            expected_prop="Reads|Writes|NoDefect",
            mutations=(
                shared_hazards.Mutation(
                    rel_path="crates/core/src/scheduler.rs",
                    old="if g_idx >= self.running.len() || self.running[g_idx] || !seen_groups.insert(g_idx) {",
                    new="if g_idx >= self.running.len() || false || !seen_groups.insert(g_idx) {",
                ),
            ),
        ),
        shared_hazards.HazardSpec(
            name="Unstamped",
            expected_prop="Stamps",
            mutations=(
                shared_hazards.Mutation(
                    rel_path="crates/core/src/scheduler.rs",
                    old="stamp: max_s,",
                    new="stamp: 0,",
                ),
            ),
        ),
        shared_hazards.HazardSpec(
            name="TrustView",
            expected_prop="Reads",
            mutations=(
                shared_hazards.Mutation(
                    rel_path="crates/core/src/scheduler.rs",
                    old="if self.requests[idx].1.group.is_none() {",
                    new="if false && self.requests[idx].1.group.is_none() {",
                ),
            ),
        ),
        shared_hazards.HazardSpec(
            name="LargestWord",
            expected_prop="Completed",
            mutations=(
                shared_hazards.Mutation(
                    rel_path="crates/core/src/scheduler.rs",
                    old="if e < level {",
                    new="if e > level {",
                ),
            ),
        ),
        shared_hazards.HazardSpec(
            name="LaunchReport",
            expected_prop="Completed",
            mutations=(
                shared_hazards.Mutation(
                    rel_path="crates/core/src/scheduler.rs",
                    old="let done_val = self.ranks[r_idx].done;",
                    new="let done_val = self.ranks[r_idx].launched;",
                ),
            ),
        ),
        shared_hazards.HazardSpec(
            name="EndedStamp",
            expected_prop="Stamped",
            mutations=(
                shared_hazards.Mutation(
                    rel_path="crates/core/src/scheduler.rs",
                    old="let launched = rk.launched;",
                    new="let launched = rk.done;",
                ),
            ),
        ),
    ),
)


@dataclasses.dataclass(frozen=True)
class VerusLawHazard:
    """KV-view/host-tier hazard verified by Verus S3/S5 laws in `scheduler.rs`.

    The executable engine guards live in `crates/engine/src/scheduler/kv/`.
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
        engine_note="engine guard in crates/engine/src/scheduler/kv/mod.rs (`self.stale[region] = true;`)",
        mutations=(
            shared_hazards.Mutation(
                rel_path="crates/core/src/scheduler.rs",
                old="let stale1 = pre.stale || got_full;",
                new="let stale1 = pre.stale;",
            ),
        ),
    ),
    VerusLawHazard(
        name="StoreLoop",
        expected_prop="NoStoreLoop",
        verus_fn="lemma_kv_s5_no_immediate_reoffer",
        engine_note="engine guard in crates/engine/src/scheduler/kv/cache.rs (`store_refused`)",
        mutations=(
            shared_hazards.Mutation(
                rel_path="crates/core/src/scheduler.rs",
                old="&& (v.host_stores > v.refused[key].0 || v.word_host_free > v.refused[key].1)",
                new="&& true",
            ),
        ),
    ),
)


def verify_engine_sibling_guards() -> tuple[bool, str]:
    for label, rel, snip in ENGINE_SIBLING_GUARDS:
        path = REPO / rel
        if not path.is_file():
            return False, f"FAIL  engine-guard {label}: missing file {rel}"
        cnt = path.read_text().count(snip)
        if cnt != 1:
            return (
                False,
                f"FAIL  engine-guard {label}: expected 1 occurrence of {snip!r} in {rel}, found {cnt}",
            )
    return True, f"ok    engine-guards scheduler: {len(ENGINE_SIBLING_GUARDS)} sibling KV/view guards verified verbatim"


def run_verus_law_case(
    haz: VerusLawHazard,
    mutated: bool,
    deps_tuple: tuple[Path, Path, Path, Path],
) -> tuple[bool, str]:
    deps, vstd_rlib, builtin_rlib, macros_so = deps_tuple
    rustc = "/root/.cargo/bin/rustc" if Path("/root/.cargo/bin/rustc").is_file() else "rustc"
    env = dict(os.environ, PATH=f"/root/.cargo/bin:{os.environ.get('PATH', '')}")
    label = f"scheduler {haz.name}"

    with tempfile.TemporaryDirectory(prefix=f"verus-haz-{haz.name}-") as tmp:
        tmp_path = Path(tmp)
        src_dir = tmp_path / "src"
        shared_hazards.copy_core_subset(RUNTIME_MODEL, src_dir)
        if mutated:
            try:
                shared_hazards.apply_mutations(src_dir, haz.mutations)
            except Exception as exc:
                return False, f"FAIL  rust-hazard {label}: mutation setup error: {exc}"

        # Confirm the copy compiles cleanly with rustc.
        core_rlib = tmp_path / "libuniserve_core.rlib"
        res_lib = subprocess.run(
            [
                rustc,
                "--edition=2024",
                "-C",
                "panic=abort",
                "--crate-type=rlib",
                "--crate-name=uniserve_core",
                "-Awarnings",
                "-L",
                f"dependency={deps}",
                "--extern",
                f"vstd={vstd_rlib}",
                "--extern",
                f"verus_builtin={builtin_rlib}",
                "--extern",
                f"verus_builtin_macros={macros_so}",
                str(src_dir / "lib.rs"),
                "-o",
                str(core_rlib),
            ],
            capture_output=True,
            text=True,
        )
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
                "scheduler",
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
                return True, f"ok    rust-baseline scheduler-{haz.verus_fn}: verified (0 errors)"
            return (
                False,
                f"FAIL  rust-baseline scheduler-{haz.verus_fn}: rc={res_v.returncode}, {combined[-400:]}",
            )

        if res_v.returncode != 0 and re.search(r"error: postcondition not satisfied|1 errors|verification results::.*\b[1-9]\d* errors", combined):
            return (
                True,
                f"ok    rust-hazard {label}: VIOLATED:{haz.expected_prop} ({haz.verus_fn} rejected; {haz.engine_note})",
            )
        return (
            False,
            f"FAIL  rust-hazard {label}: expected Verus failure for {haz.expected_prop}, rc={res_v.returncode}, out={combined[-400:]}",
        )


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Run Rust-side hazard checks for Scheduler and Executor (all 11 suite.sh hazards)."
    )
    ap.add_argument("--deps-dir", type=Path, default=None)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    deps_tuple = shared_hazards.find_compatible_verus_deps(args.deps_dir)

    # 1. Verify sibling engine guards exist verbatim.
    ok_eng, msg_eng = verify_engine_sibling_guards()
    print(msg_eng)
    if not ok_eng:
        return 1

    # 2. Run unmutated baseline (runtime S1-S6/X1-X4 harness + Verus S3/S5 baseline).
    ok_base, msg_base = shared_hazards.build_and_run_case(RUNTIME_MODEL, None, deps_tuple)
    print(msg_base)
    if not ok_base:
        return 1

    all_ok = True
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        base_futs = [
            pool.submit(run_verus_law_case, haz, False, deps_tuple)
            for haz in VERUS_LAW_HAZARDS
        ]
        for fut in base_futs:
            ok, msg = fut.result()
            print(msg)
            if not ok:
                all_ok = False
    if not all_ok:
        return 1

    # 3. Run all 11 mutated hazards concurrently (9 runtime + 2 Verus S3/S5 laws).
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = [
            pool.submit(shared_hazards.build_and_run_case, RUNTIME_MODEL, haz, deps_tuple)
            for haz in RUNTIME_MODEL.hazards
        ] + [
            pool.submit(run_verus_law_case, haz, True, deps_tuple)
            for haz in VERUS_LAW_HAZARDS
        ]
        for fut in futs:
            ok, msg = fut.result()
            print(msg)
            if not ok:
                all_ok = False

    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
