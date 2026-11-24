#!/usr/bin/env python3
"""Rust-side hazards of the core scheduler and the executor (`core/src/scheduler.rs`).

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
- The executor (`model/KvExecutor.tla`): `LargestWord`, `LaunchReport`, `EndedStamp` and
  `Unstamped`, checked on the executor's own scenarios.
- The KV view and host tier, whose executable guards live in `backends/engine/src/scheduler/kv/`
  and whose laws S3 and S5 are Verus lemmas of `core/src/scheduler.rs`: `NoResync` and
  `StoreLoop` mutate the lemma's statement and Verus must reject it; the engine guards are checked
  verbatim.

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
SCHEDULER_RS = "core/src/scheduler.rs"

# Engine guards of the hazards whose code lives in the engine, checked verbatim so that a change
# of them is seen here.
ENGINE_SIBLING_GUARDS: tuple[tuple[str, str, str], ...] = (
    (
        "ViewUnheld",
        "backends/engine/src/scheduler/mod.rs",
        "let callable = holds && room;",
    ),
    (
        "NoResync",
        "backends/engine/src/scheduler/kv/mod.rs",
        "self.stale[region] = true;",
    ),
    (
        "NoResync_beyond",
        "backends/engine/src/scheduler/kv/mod.rs",
        "let beyond = if self.stale[region] {",
    ),
    (
        "TrustView",
        "backends/engine/src/scheduler/kv/tables.rs",
        "request.num_cached_tokens = hit;",
    ),
    (
        "StoreLoop",
        "backends/engine/src/scheduler/kv/cache.rs",
        "stored == stores && word.is_none_or(|word| self.word(region, 0) <= word)",
    ),
)

HARNESS_RS = (
    core_rs.COMMON_RS
    + core_rs.RUNS_RS
    + r"""
use evoserve_core::scheduler::{BatchSeq, Executor, ExecutorInput, ExecutorOutput, Position, Unit};

fn fail(prop: &str, msg: &str) -> ! {
    println!("VIOLATED:{prop}: {msg}");
    std::process::exit(1);
}

/// The properties of `properties/SchedulerCore.tla` of every event of `run`, in the order they
/// are listed there, and the core's half of S1 `Reads`.
fn check_run(run: &Run) {
    let depth = run.budget.queue_depth;
    let window = run.budget.call_window;
    // Requests stated since their last launch (R3), and whether the watchdog faulted (S2).
    let mut fresh: BTreeSet<RequestId> = BTreeSet::new();
    let mut stalled = false;

    for (index, event) in run.events.iter().enumerate() {
        let ctx = format!("{} event {index} {:?}", run.name, event.action);
        let (pre, post) = (&event.pre, &event.post);

        // C1 `Depth`, C4 `Order`.
        for (group, queue) in post.queues.iter().enumerate() {
            if queue.len() > depth as usize {
                fail("Depth", &format!("{ctx}: group {group} holds {} batches", queue.len()));
            }
            if queue.windows(2).any(|pair| pair[0].0 >= pair[1].0) || queue.iter().any(|b| b.0 >= post.step) {
                fail("Order", &format!("{ctx}: group {group}'s steps {queue:?}, next {}", post.step));
            }
        }
        // C2 `Window`, C3 `Isolation`.
        for &(id, _, group, in_flight, _) in &post.requests {
            if in_flight > window {
                fail("Window", &format!("{ctx}: request {id} has {in_flight} steps in flight"));
            }
            if group.is_none() != (in_flight == 0) {
                fail("Isolation", &format!("{ctx}: request {id} on {group:?} with {in_flight} in flight"));
            }
            for (g, queue) in post.queues.iter().enumerate() {
                let named = queue.iter().filter(|b| b.1.contains(&id)).count() as u32;
                let expected = if group == Some(g as GroupId) { in_flight } else { 0 };
                if named != expected {
                    fail("Isolation", &format!("{ctx}: request {id} named by {named} batches of group {g}, expected {expected}"));
                }
            }
        }
        for queue in &post.queues {
            for (_, members) in queue {
                if members.iter().any(|&id| post.request(id).is_none()) {
                    fail("Isolation", &format!("{ctx}: a batch names a request not held: {queue:?}"));
                }
            }
        }

        match &event.action {
            Action::Demand(request, pending) => {
                if *pending > 0 {
                    fresh.insert(*request);
                } else {
                    fresh.remove(request);
                }
            }
            Action::Dropped(request) => {
                fresh.remove(request);
            }
            Action::Answer(batches) => {
                let mut named = BTreeSet::new();
                for batch in batches {
                    // R1 `FromCandidates`: a group with room, ready requests, each once.
                    if pre.queues[batch.group as usize].len() >= depth as usize {
                        fail("FromCandidates", &format!("{ctx}: group {} had no room", batch.group));
                    }
                    for work in &batch.work {
                        if !pre.ready.contains(&work.request) || !named.insert(work.request) {
                            fail("FromCandidates", &format!("{ctx}: request {} was not lent", work.request));
                        }
                        // S1 `Reads`, the core's half: no more tokens than stated.
                        let stated = pre.request(work.request).map_or(0, |r| r.0);
                        if work.tokens > stated {
                            fail("Reads", &format!("{ctx}: {} tokens of request {}, {stated} stated", work.tokens, work.request));
                        }
                        // R3 `Stated`: the launch consumes a statement made since the last one.
                        if !fresh.remove(&work.request) {
                            fail("Stated", &format!("{ctx}: request {} launched on no new statement", work.request));
                        }
                        if post.request(work.request).map_or(1, |r| r.0) != 0 {
                            fail("Stated", &format!("{ctx}: request {} keeps its statement", work.request));
                        }
                    }
                }
            }
            Action::Finish(step, group) => {
                // R2 `InOrder`: the batch that ends is the group's oldest, launched by `step`.
                let queue = &pre.queues[*group as usize];
                if queue.first().map(|b| b.0) != Some(*step) {
                    fail("InOrder", &format!("{ctx}: the report of step {step} ended {:?}", queue.first()));
                }
            }
            Action::PickRefused(_) | Action::FinishStale(..) | Action::Tick(_) => {
                if post.requests != pre.requests || post.queues != pre.queues || post.step != pre.step {
                    fail("Unchanged", &format!("{ctx}: a refused input changed the scheduler"));
                }
            }
        }

        // S2 `Watchdog`: a request passed over beyond the bound faulted the schedule.
        stalled |= event.outputs.iter().any(|o| matches!(o, Out::Fault(Fault::Stalled { .. })));
        if let Some(r) = post.requests.iter().find(|r| r.4 > run.stall) {
            if !stalled {
                fail("Watchdog", &format!("{ctx}: request {} passed over {} steps, no fault", r.0, r.4));
            }
        }
    }

}

/// The largest statement of `run`: the probes of R4 ask up to one token more.
fn max_tokens(run: &Run) -> u32 {
    run.events
        .iter()
        .filter_map(|e| match e.action {
            Action::Demand(_, pending) => Some(pending),
            _ => None,
        })
        .max()
        .unwrap_or(1)
}

/// Replays the inputs of `run` on a new scheduler, which reaches every state the run recorded,
/// and checks R4 `Incremental` in each.
fn replay_probing(run: &Run, max_tokens: u32) {
    let mut s = Scheduler::new(run.groups, run.budget, run.stall);
    for event in &run.events {
        if let Err(msg) = incremental(&s, run.groups, max_tokens) {
            fail("Incremental", &format!("{} before {:?}: {msg}", run.name, event.action));
        }
        match &event.action {
            Action::Demand(request, pending) => s.take(Input::Demand { request: *request, pending: *pending }),
            Action::Dropped(request) => s.take(Input::Dropped { request: *request }),
            Action::Tick(now) => s.take(Input::Tick { now: *now }),
            Action::Answer(batches) | Action::PickRefused(batches) => {
                let mut lent = true;
                s.decide(|requests, groups| picks(requests, groups, batches, &mut lent));
            }
            Action::Finish(step, group) | Action::FinishStale(step, group) => {
                s.take(recorded::finished(*step, *group));
            }
        }
        let _ = drain(&mut s);
        if snapshot(&s) != event.post {
            fail("Replay", &format!("{}: replaying {:?} reached another state", run.name, event.action));
        }
    }
    if let Err(msg) = incremental(&s, run.groups, max_tokens) {
        fail("Incremental", &format!("{} at its end: {msg}", run.name));
    }
}

fn executor_checks() {
    // =========================================================================
    // S4 (`Stamps`) — `Unstamped`: stamped release submitted after batch 1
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
    // X2 (`Stamped`) + X4 (`Isolated`) — `EndedStamp`: stamp taken while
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
    // X3 (`Completed` & `Rising`) + X1 (`Mapped`) + X4 (`Isolated`) —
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

fn main() {
    // The properties of every input first, then R4 of every state the runs reached.
    let runs = workloads();
    for run in &runs {
        check_run(run);
    }
    for run in &runs {
        replay_probing(run, max_tokens(run));
    }
    executor_checks();
}
"""
)


def guard(
    name: str, prop: str, old: str, new: str
) -> shared_hazards.HazardSpec:
    """A hazard that replaces the guard `old` of `core/src/scheduler.rs` with `new`."""
    return shared_hazards.HazardSpec(
        name=name,
        expected_prop=prop,
        mutations=(shared_hazards.Mutation(SCHEDULER_RS, old, new),),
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
        ),
        guard(
            "NoWindow",
            "Window|FromCandidates",
            "if r.pending > 0 && r.in_flight < self.budget.call_window && room {",
            "if r.pending > 0 && room {",
        ),
        guard(
            "AnyFinish", "InOrder", "|| self.group_steps[g_idx][0] != step", ""
        ),
        guard(
            "KeepPending",
            "Stated|FromCandidates",
            "pending: 0,\n                            group: Some(batch.group),",
            "pending: self.requests[idx].1.pending,\n                            group: Some(batch.group),",
        ),
        guard(
            "NoWatchdog",
            "Watchdog",
            "if next_idle > self.stall && stalled.is_none() {",
            "if false && next_idle > self.stall && stalled.is_none() {",
        ),
        guard(
            "NoCheck",
            "Isolation",
            "Some(rg) => rg != batch.group,",
            "Some(rg) => false,",
        ),
        guard(
            "PastEnd",
            "Reads",
            "if work.tokens > req_pending {",
            "if false && work.tokens > req_pending {",
        ),
        guard(
            "Twice",
            "Incremental",
            "if !self.is_ready(request) || named {",
            "if !self.is_ready(request) {",
        ),
        # The executor (`KvExecutor.tla`'s hazards, and `KvScheduler`'s `Unstamped` at its stamp).
        guard("LargestWord", "Completed", "if e < level {", "if e > level {"),
        guard(
            "LaunchReport",
            "Completed",
            "let done_val = self.ranks[r_idx].done;",
            "let done_val = self.ranks[r_idx].launched;",
        ),
        guard(
            "EndedStamp",
            "Stamped",
            "let launched = rk.launched;",
            "let launched = rk.done;",
        ),
        guard("Unstamped", "Stamps", "stamp: max_s,", "stamp: 0,"),
    ),
)


@dataclasses.dataclass(frozen=True)
class VerusLawHazard:
    """KV-view/host-tier hazard verified by Verus S3/S5 laws in `scheduler.rs`.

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
        engine_note="engine guard in backends/engine/src/scheduler/kv/mod.rs (`self.stale[region] = true;`)",
        mutations=(
            shared_hazards.Mutation(
                rel_path="core/src/scheduler.rs",
                old="let stale1 = pre.stale || got_full;",
                new="let stale1 = pre.stale;",
            ),
        ),
    ),
    VerusLawHazard(
        name="StoreLoop",
        expected_prop="NoStoreLoop",
        verus_fn="lemma_kv_s5_no_immediate_reoffer",
        engine_note="engine guard in backends/engine/src/scheduler/kv/cache.rs (`store_refused`)",
        mutations=(
            shared_hazards.Mutation(
                rel_path="core/src/scheduler.rs",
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
    deps, vstd_rlib, builtin_rlib, macros_so = deps_tuple
    rustc = _tool_paths.find_rustc()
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
        core_rlib = tmp_path / "libevoserve_core.rlib"
        res_lib = subprocess.run(
            [
                rustc,
                "--edition=2024",
                "-C",
                "panic=abort",
                "--crate-type=rlib",
                "--crate-name=evoserve_core",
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

    # The unmutated source passes the harness and the Verus laws.
    ok, msg = shared_hazards.build_and_run_case(MODEL, None, deps_tuple)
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
