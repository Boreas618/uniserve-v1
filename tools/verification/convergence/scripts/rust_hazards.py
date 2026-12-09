#!/usr/bin/env python3
"""Rust-side hazard verification runner for the `convergence` model.

Each hazard mutates the shipped `core/src/{updater,graph_lease}/` sources (or
the standalone `harness.rs`) inside a temporary directory, compiles against
cached Verus dependencies, and verifies that the mutated binary reports the
expected `VIOLATED:<Property>` while the unmutated baseline exits cleanly.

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
MODEL_DIR = HERE.parent
VERIF_DIR = MODEL_DIR.parent
REPO = VERIF_DIR.parents[1]

sys.path.insert(0, str(VERIF_DIR))
import hazards_lib as shared_hazards  # noqa: E402

CONVERGENCE_HARNESS_RS = (HERE / "harness.rs").read_text()


@dataclasses.dataclass(frozen=True)
class ConvergenceHazard:
    config: str
    name: str
    expected_prop: str
    mutations: tuple[shared_hazards.Mutation, ...]


HAZARDS: tuple[ConvergenceHazard, ...] = (
    ConvergenceHazard(
        config='MC_Generation',
        name='PerRankSwitch',
        expected_prop='OneGeneration',
        mutations=(
            shared_hazards.Mutation(
                rel_path='harness',
                old='        let switch_in_stream = true;',
                new='        let switch_in_stream = false;',
            ),
        ),
    ),
    ConvergenceHazard(
        config='MC_Generation',
        name='RollbackPerRank',
        expected_prop='NoNewAfterRollback|OneGeneration',
        mutations=(
            shared_hazards.Mutation(
                rel_path='harness',
                old='                    let rollback_in_stream = true;',
                new='                    let rollback_in_stream = false;',
            ),
        ),
    ),
    ConvergenceHazard(
        config='MC_Generation',
        name='UninstalledSwitch',
        expected_prop='HeldGraphs',
        mutations=(
            shared_hazards.Mutation(
                rel_path='harness',
                old='        let all_ranks_ready = [1u64, 2u64]\n            .iter()\n            .all(|r| self.installed[r].contains(&(b, g)));',
                new='        let all_ranks_ready = self.installed[&1].contains(&(b, g));',
            ),
        ),
    ),
    ConvergenceHazard(
        config='MC_Generation',
        name='ReleaseAtSwitch',
        expected_prop='ReleasedAfterCommit|HeldGraphs',
        mutations=(
            shared_hazards.Mutation(
                rel_path='core/src/graph_lease/lifecycle.rs',
                old='        self.kept_gen = Some(kept);',
                new='        let _ = kept;\n        self.kept_gen = None;',
            ),
        ),
    ),
    ConvergenceHazard(
        config='MC_Generation',
        name='EarlyRolledBack',
        expected_prop='NoNewAfterRollback',
        mutations=(
            shared_hazards.Mutation(
                rel_path='core/src/updater/transitions/progress.rs',
                old='        let all_serve = match &self.active {\n            Some(u) => u.acknowledged.len() == u.nodes.len(),\n            None => false,\n        };\n        if !all_serve {\n            return;\n        }',
                new='        let all_serve = match &self.active {\n            Some(u) => u.acknowledged.len() == u.nodes.len(),\n            None => false,\n        };\n        if false && !all_serve {\n            return;\n        }',
            ),
        ),
    ),
    ConvergenceHazard(
        config='MC_Epoch',
        name='EarlyRolledBack',
        expected_prop='NoNewAfterRollback',
        mutations=(
            shared_hazards.Mutation(
                rel_path='core/src/updater/transitions/progress.rs',
                old='        let all_serve = match &self.active {\n            Some(u) => u.acknowledged.len() == u.nodes.len(),\n            None => false,\n        };\n        if !all_serve {\n            return;\n        }',
                new='        let all_serve = match &self.active {\n            Some(u) => u.acknowledged.len() == u.nodes.len(),\n            None => false,\n        };\n        if false && !all_serve {\n            return;\n        }',
            ),
            shared_hazards.Mutation(
                rel_path='core/src/updater/transitions/progress.rs',
                old='        if !all_left {\n            return;\n        }',
                new='        if !all_left {\n            self.set_stage_and_emit(Stage::RolledBack);\n            self.finish_if_ended(now_ns);\n            return;\n        }',
            ),
        ),
    ),
    ConvergenceHazard(
        config='MC_Epoch',
        name='RetireEarly',
        expected_prop='Holding|Faithful',
        mutations=(
            shared_hazards.Mutation(
                rel_path='core/src/updater/transitions/rollback.rs',
                old='                self.previous_serves(still_serving[si]);\n                si = si + 1;\n            }\n        }\n        self.progress_rollback(now_ns);',
                new='                self.previous_serves(still_serving[si]);\n                si = si + 1;\n            }\n            let early_epoch = match &self.active {\n                Some(u) => match &u.form {\n                    ActiveForm::Epoch(t) => Some(t.plan.epoch),\n                    _ => None,\n                },\n                None => None,\n            };\n            if let Some(epoch) = early_epoch {\n                let mut ret: Vec<u64> = Vec::new();\n                ret.push(epoch);\n                let early_steps = self.retire_everywhere_steps(ret.as_slice());\n                let mut ei: usize = 0;\n                while ei < early_steps.len() {\n                    let ticket = self.issue();\n                    self.emit(Output::Claim(Claim {\n                        ticket,\n                        host: clone_string(&early_steps[ei].host),\n                        epoch: early_steps[ei].epoch,\n                        scopes: clone_scopes(early_steps[ei].scopes.as_slice()),\n                        retire: clone_u64_vec(early_steps[ei].retire.as_slice()),\n                        release: clone_scopes(early_steps[ei].release.as_slice()),\n                    }));\n                    ei = ei + 1;\n                }\n            }\n        }\n        self.progress_rollback(now_ns);',
            ),
        ),
    ),
    ConvergenceHazard(
        config='MC_Epoch',
        name='ShrinkHeld',
        expected_prop='Holding|Faithful',
        mutations=(
            shared_hazards.Mutation(
                rel_path='harness',
                old='        if pg.holder != 0 {\n            return false;\n        }',
                new='        if false && pg.holder != 0 {\n            return false;\n        }',
            ),
        ),
    ),
    ConvergenceHazard(
        config='MC_Epoch',
        name='KeepPublishes',
        expected_prop='Faithful',
        mutations=(
            shared_hazards.Mutation(
                rel_path='harness',
                old='        let cache_write = !x.keep;',
                new='        let cache_write = true;',
            ),
        ),
    ),
    ConvergenceHazard(
        config='MC_Epoch',
        name='Rebind',
        expected_prop='Holding|Faithful|KeptEpoch',
        mutations=(
            shared_hazards.Mutation(
                rel_path='harness',
                old='        let rebind_running = false;',
                new='        let rebind_running = true;',
            ),
        ),
    ),
    ConvergenceHazard(
        config='MC_Replicas',
        name='RoleFlush',
        expected_prop='Holding|Faithful|RoleOnly',
        mutations=(
            shared_hazards.Mutation(
                rel_path='harness',
                old='        let role_flushes_pages = false;',
                new='        let role_flushes_pages = true;',
            ),
        ),
    ),
    ConvergenceHazard(
        config='MC_Revisions',
        name='EarlyCurrent',
        expected_prop='CurrentConverged',
        mutations=(
            shared_hazards.Mutation(
                rel_path='harness',
                old='        let early_current = false;',
                new='        let early_current = true;',
            ),
        ),
    ),
    ConvergenceHazard(
        config='MC_Revisions',
        name='PruneCurrent',
        expected_prop='CurrentConverged',
        mutations=(
            shared_hazards.Mutation(
                rel_path='harness',
                old='            if Some(number) == current || self.status(number) == Some(RevStatus::Converging) {',
                new='            if false || self.status(number) == Some(RevStatus::Converging) {',
            ),
        ),
    ),
    ConvergenceHazard(
        config='MC_Revisions',
        name='UncheckedConverge',
        expected_prop='CurrentCommitted',
        mutations=(
            shared_hazards.Mutation(
                rel_path='harness',
                old='        if failed {\n            self.ended_rev(n, RevStatus::RolledBack);\n            return;\n        }',
                new='        if false && failed {\n            self.ended_rev(n, RevStatus::RolledBack);\n            return;\n        }',
            ),
        ),
    ),
    ConvergenceHazard(
        config='MC_Revisions',
        name='StartNewest',
        expected_prop='ServesCurrent',
        mutations=(
            shared_hazards.Mutation(
                rel_path='harness',
                old='        let start_rev = self.current();',
                new='        let start_rev = self.numbers().last().copied();',
            ),
        ),
    ),
    ConvergenceHazard(
        config='MC_Unproven',
        name='ReclaimUnproven',
        expected_prop='Holding|Faithful',
        mutations=(
            shared_hazards.Mutation(
                rel_path='core/src/updater/transitions/claims.rs',
                old='        let awaiting = match &self.active {\n            Some(u) => Self::unproven(u, stopped.as_slice()),',
                new='        let awaiting = match &self.active {\n            Some(u) => Vec::new(),',
            ),
            shared_hazards.Mutation(
                rel_path='core/src/updater/transitions/claims.rs',
                old='            Some(u) => Self::unproven_epochs(u, stopped.as_slice()),',
                new='            Some(u) => Vec::new(),',
            ),
        ),
    ),
    ConvergenceHazard(
        config='MC_Recovery',
        name='RetainUnproven',
        expected_prop='Holding|Faithful',
        mutations=(
            shared_hazards.Mutation(
                rel_path='core/src/updater/transitions/retention.rs',
                old='            if retention.unproven.len() > 0 {',
                new='            if false && retention.unproven.len() > 0 {',
            ),
        ),
    ),
    ConvergenceHazard(
        config='MC_Recovery',
        name='ServeUnstarted',
        expected_prop='RoutedStarted',
        mutations=(
            shared_hazards.Mutation(
                rel_path='core/src/updater/transitions/recovery.rs',
                old='                    r.started.len() > 0,',
                new='                    true,',
            ),
        ),
    ),
    ConvergenceHazard(
        config='MC_Sanitizer',
        name='ColdStartSpawnsSanitizer',
        expected_prop='NoColdStartEarlySanitizer',
        mutations=(
            shared_hazards.Mutation(
                rel_path='core/src/updater/sanitizer.rs',
                old='            Some(StartKind::ColdStart) => {\n                self.emit(SanitizerOutput::Refused(\n                    SanitizerRefusal::ColdStartCannotSpawnEarly,\n                ));\n            }',
                new='            Some(StartKind::ColdStart) => {\n                self.early_status = EarlyStatus::Running;\n                self.runtime = RuntimeState::Running {\n                    kind: RunKind::Succeed,\n                    generation: 0,\n                };\n                self.emit(SanitizerOutput::EarlyStarted);\n            }',
            ),
        ),
    ),
    ConvergenceHazard(
        config='MC_Sanitizer',
        name='EarlySanitizerUnpublishedWeights',
        expected_prop='EarlySanitizerNeedsPublishedWeights',
        mutations=(
            shared_hazards.Mutation(
                rel_path='core/src/updater/sanitizer.rs',
                old='                if matches!(self.startup_phase, StartupPhase::LoadingWeights) {\n                    self.emit(SanitizerOutput::Refused(\n                        SanitizerRefusal::WeightsNotPublished,\n                    ));\n                } else if !matches!(self.startup_phase, StartupPhase::WeightsPublished) {',
                new='                if !matches!(\n                    self.startup_phase,\n                    StartupPhase::LoadingWeights | StartupPhase::WeightsPublished\n                ) {',
            ),
        ),
    ),
    ConvergenceHazard(
        config='MC_Sanitizer',
        name='EarlySanitizerPastSettle',
        expected_prop='NoEarlySanitizerPastSettle',
        mutations=(
            shared_hazards.Mutation(
                rel_path='core/src/updater/sanitizer.rs',
                old='        } else if matches!(self.early_status, EarlyStatus::Running) || self.child_live() {',
                new='        } else if false && (matches!(self.early_status, EarlyStatus::Running) || self.child_live()) {',
            ),
        ),
    ),
    ConvergenceHazard(
        config='MC_Sanitizer',
        name='PromoteUnsanitizedTarget',
        expected_prop='NoUnsanitizedTargetParked',
        mutations=(
            shared_hazards.Mutation(
                rel_path='core/src/updater/sanitizer.rs',
                old='        if requires_sanitized && !self.target_sanitized {',
                new='        if false && requires_sanitized && !self.target_sanitized {',
            ),
        ),
    ),
    ConvergenceHazard(
        config='MC_Sanitizer',
        name='ConcurrentSanitizerRuns',
        expected_prop='AtMostOneSanitizerRun',
        mutations=(
            shared_hazards.Mutation(
                rel_path='core/src/updater/sanitizer.rs',
                old='            RuntimeState::Idle => {\n                self.runtime = RuntimeState::Running { kind, generation };\n                self.emit(SanitizerOutput::RunStarted { kind, generation });\n            }\n            RuntimeState::Running { .. } => {\n                self.emit(SanitizerOutput::Refused(\n                    SanitizerRefusal::ConcurrentRunActive,\n                ));\n            }',
                new='            RuntimeState::Idle | RuntimeState::Running { .. } => {\n                self.runtime = RuntimeState::Running { kind, generation };\n                self.emit(SanitizerOutput::RunStarted { kind, generation });\n            }',
            ),
        ),
    ),
    ConvergenceHazard(
        config='MC_Sanitizer',
        name='SanitizerWhileHeld',
        expected_prop='NoSanitizerWhileHeld',
        mutations=(
            shared_hazards.Mutation(
                rel_path='core/src/updater/sanitizer.rs',
                old='            RuntimeState::Holding { .. } | RuntimeState::Held => {\n                self.emit(SanitizerOutput::Refused(SanitizerRefusal::SanitizerHeld));\n            }\n            RuntimeState::Closed => {\n                self.emit(SanitizerOutput::Refused(SanitizerRefusal::SanitizerClosed));\n            }\n        }\n    }',
                new='            RuntimeState::Holding { .. } | RuntimeState::Held => {\n                self.runtime = RuntimeState::Running { kind, generation };\n                self.emit(SanitizerOutput::RunStarted { kind, generation });\n            }\n            RuntimeState::Closed => {\n                self.emit(SanitizerOutput::Refused(SanitizerRefusal::SanitizerClosed));\n            }\n        }\n    }',
            ),
        ),
    ),
    ConvergenceHazard(
        config='MC_Sanitizer',
        name='LazySkipOnNonZeroDiff',
        expected_prop='SoundLazyCalibrationSkip',
        mutations=(
            shared_hazards.Mutation(
                rel_path='core/src/updater/sanitizer.rs',
                old='    !t.reordered\n        && t.d_max_zero\n        && t.d_mean_zero\n        && t.flips == 0',
                new='    !t.reordered\n        && true\n        && true\n        && t.flips == 0',
            ),
        ),
    ),

)


def run_case(
    hazard: ConvergenceHazard | None,
    base_rlib: Path,
    deps_tuple: tuple[Path, Path, Path, Path],
) -> tuple[bool, str]:
    label = "baseline" if hazard is None else f"{hazard.config} {hazard.name}"
    with tempfile.TemporaryDirectory(prefix="rust-haz-conv-") as tmp:
        tmp_path = Path(tmp)
        core_rlib = base_rlib
        harness_code = CONVERGENCE_HARNESS_RS

        if hazard is not None:
            try:
                core_muts = tuple(m for m in hazard.mutations if m.rel_path != "harness")
                harness_muts = tuple(m for m in hazard.mutations if m.rel_path == "harness")

                if core_muts:
                    src_dir = tmp_path / "src"
                    shared_hazards.copy_core_subset(
                        ("updater", "graph_lease"), src_dir, CONVERGENCE_HARNESS_RS
                    )
                    shared_hazards.apply_mutations(src_dir, core_muts)
                    core_rlib = tmp_path / "libhlse_core.rlib"
                    res_lib = shared_hazards.compile_core_rlib(
                        src_dir, core_rlib, deps_tuple, verification=True
                    )
                    if res_lib.returncode != 0:
                        return (
                            False,
                            f"FAIL  rust-hazard convergence {label}: mutated core compile failed:\n{res_lib.stderr[-1500:]}",
                        )

                for mut in harness_muts:
                    if harness_code.count(mut.old) != mut.count:
                        raise AssertionError(
                            f"Mutation mismatch in harness: expected {mut.count}, found {harness_code.count(mut.old)}"
                        )
                    harness_code = harness_code.replace(mut.old, mut.new, mut.count)
            except Exception as exc:
                return False, f"FAIL  rust-hazard convergence {label}: setup error: {exc}"

        harness_src = tmp_path / "harness.rs"
        harness_src.write_text(harness_code)
        harness_bin = tmp_path / "harness"
        res_bin = shared_hazards.compile_core_bin(harness_src, harness_bin, core_rlib, deps_tuple)
        if res_bin.returncode != 0:
            return (
                False,
                f"FAIL  rust-hazard convergence {label}: harness compile failed:\n{res_bin.stderr[-1500:]}",
            )

        work_dir = tmp_path / "work"
        work_dir.mkdir()
        filter_arg = "all" if hazard is None else hazard.config
        res_run = subprocess.run(
            [str(harness_bin), str(work_dir), filter_arg],
            capture_output=True,
            text=True,
            timeout=30,
        )
        combined = (res_run.stdout + "\n" + res_run.stderr).strip()
        violated = re.findall(r"VIOLATED:([A-Za-z0-9_]+)", combined)

        if hazard is None:
            if res_run.returncode == 0 and not violated:
                return (
                    True,
                    "ok    rust-baseline convergence: all C1/C2/C3/E1-E4 safety properties hold",
                )
            return (
                False,
                f"FAIL  rust-baseline convergence: expected pass, rc={res_run.returncode}, "
                f"violated={violated}, out={combined[-400:]}",
            )

        pat = re.compile(rf"^(?:{hazard.expected_prop})$")
        matched = [v for v in violated if pat.match(v)]
        if res_run.returncode != 0 and matched:
            return True, f"ok    rust-hazard convergence {label}: {matched[0]}"
        return (
            False,
            f"FAIL  rust-hazard convergence {label}: expected {hazard.expected_prop}, "
            f"got rc={res_run.returncode}, violated={violated}, out={combined[-400:]}",
        )


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Run all Rust-side hazards for the convergence model."
    )
    ap.add_argument("--deps-dir", type=Path, default=None)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    deps_tuple = shared_hazards.find_compatible_verus_deps(args.deps_dir)
    with tempfile.TemporaryDirectory(prefix="rust-haz-conv-base-") as base_tmp:
        base_path = Path(base_tmp)
        base_src = base_path / "src"
        shared_hazards.copy_core_subset(
            ("updater", "graph_lease"), base_src, CONVERGENCE_HARNESS_RS
        )
        base_rlib = base_path / "libhlse_core.rlib"
        res_base_lib = shared_hazards.compile_core_rlib(
            base_src, base_rlib, deps_tuple, verification=True
        )
        if res_base_lib.returncode != 0:
            print(
                f"FAIL  rust-baseline convergence: core compile failed:\n{res_base_lib.stderr[-1500:]}",
                file=sys.stderr,
            )
            return 1

        ok_base, msg_base = run_case(None, base_rlib, deps_tuple)
        print(msg_base)
        if not ok_base:
            return 1

        all_ok = True
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
            futs = [pool.submit(run_case, haz, base_rlib, deps_tuple) for haz in HAZARDS]
            for fut in futs:
                ok, msg = fut.result()
                print(msg)
                if not ok:
                    all_ok = False
        return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
