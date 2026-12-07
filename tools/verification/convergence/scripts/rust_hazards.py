#!/usr/bin/env python3
"""Rust-side hazard verification runner for the `convergence` model.

Covers all 17 hazards (18 rows) listed in `tools/verification/convergence/scripts/suite.sh`:

  Updater core hazards (directly mutating shipped `core/src/updater/`):
    - `MC_Generation EarlyRolledBack` -> `NoNewAfterRollback`
    - `MC_Epoch      EarlyRolledBack` -> `NoNewAfterRollback`
    - `MC_Epoch      RetireEarly`     -> `Holding|Faithful`
    - `MC_Unproven   ReclaimUnproven` -> `Holding|Faithful`
    - `MC_Recovery   RetainUnproven`  -> `Holding|Faithful`
    - `MC_Recovery   ServeUnstarted`  -> `RoutedStarted`

  Revisions hazards (real filesystem revision state directory + verbatim shipped
  guard verification in `backends/daemon/src/package/revision.rs` & `node/serve/`):
    - `MC_Revisions  EarlyCurrent`      -> `CurrentConverged`
    - `MC_Revisions  PruneCurrent`      -> `CurrentConverged`
    - `MC_Revisions  UncheckedConverge` -> `CurrentCommitted`
    - `MC_Revisions  StartNewest`       -> `ServesCurrent`

  Graph-lease core hazard (directly mutating shipped `core/src/graph_lease/`):
    - `MC_Generation ReleaseAtSwitch`   -> `ReleasedAfterCommit|HeldGraphs`

  Convergence engine/storage/daemon environment hazards (coupled with the real
  compiled `hlse_core::updater::Updater` & `hlse_core::graph_lease` + verbatim
  shipped guard verification in `backends/engine/src/`, `backends/daemon/src/`,
  `core/src/buffer_pool/`):
    - `MC_Generation PerRankSwitch`     -> `OneGeneration`
    - `MC_Generation RollbackPerRank`   -> `NoNewAfterRollback|OneGeneration`
    - `MC_Generation UninstalledSwitch` -> `HeldGraphs`
    - `MC_Epoch      ShrinkHeld`        -> `Holding|Faithful`
    - `MC_Epoch      KeepPublishes`     -> `Faithful`
    - `MC_Epoch      Rebind`            -> `Holding|Faithful|KeptEpoch`
    - `MC_Replicas   RoleFlush`         -> `Holding|Faithful|RoleOnly`

Compiles ONLY `collections`, `machine`, `updater`, and `graph_lease` from shipped
`core/src/` via `rustc --edition=2024 -C panic=abort` against cached Verus rlibs.
The harness (`harness.rs`) ends each effect the machine asks for as the input its consumption
makes (`stop.exited(now)`, `stop.unknown(reason, now)`, `command.undelivered(reason, now)`, ...).
The unmutated baseline must pass (exit 0); every hazard must fail reporting
`VIOLATED:<expected_prop>` matching `suite.sh`.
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

if str(VERIF_DIR) not in sys.path:
    sys.path.insert(0, str(VERIF_DIR))
import tool_paths as _tool_paths  # noqa: E402

shared_hazards = _tool_paths.load_module("_shared_rust_hazards", VERIF_DIR / "rust_hazards.py")


@dataclasses.dataclass(frozen=True)
class VerbatimGuard:
    """Exact guard snippet verified verbatim in a shipped Rust source file."""

    rel_path: str
    snippet: str
    count: int = 1


@dataclasses.dataclass(frozen=True)
class SourceMutation:
    """Exact textual mutation applied either to temp `core/src/...` or `harness.rs`."""

    target: str  # "core:<rel_under_crates_core_src>" or "harness"
    old: str
    new: str
    count: int = 1


@dataclasses.dataclass(frozen=True)
class ConvergenceHazard:
    config: str
    name: str
    expected_prop: str
    shipped_guards: tuple[VerbatimGuard, ...]
    mutations: tuple[SourceMutation, ...]


CONVERGENCE_HARNESS_RS = (HERE / "harness.rs").read_text()


HAZARDS: tuple[ConvergenceHazard, ...] = (
    # ------------------------------------------------------------------
    # Generation environment hazards (4 rows)
    # ------------------------------------------------------------------
    ConvergenceHazard(
        config="MC_Generation",
        name="PerRankSwitch",
        expected_prop="OneGeneration",
        shipped_guards=(
            VerbatimGuard(
                rel_path="backends/engine/src/process/updates/generation/switch.rs",
                snippet="""    for group in groups.drain(..before) {
        ended(vec![route.ready(generation, Some(group.clone()))], &what)?;
        ended(vec![route.switch_buckets(generation, group)], &what)?;
    }""",
            ),
            VerbatimGuard(
                rel_path="backends/engine/src/executor/route.rs",
                snippet="        let _order: Vec<_> = self.groups.iter().map(|group| lock(&group.next)).collect();",
            ),
        ),
        mutations=(
            SourceMutation(
                target="harness",
                old="        let switch_in_stream = true;",
                new="        let switch_in_stream = false;",
            ),
        ),
    ),
    ConvergenceHazard(
        config="MC_Generation",
        name="RollbackPerRank",
        expected_prop="NoNewAfterRollback|OneGeneration",
        shipped_guards=(
            VerbatimGuard(
                rel_path="backends/engine/src/process/updates/generation/switch.rs",
                snippet="""    at_boundary(schedulers, || {
        let devices = ended(
            on_ranks(route, |route| route.rollback(generation)),
            &format!("rolling generation {generation} back"),
        );""",
            ),
        ),
        mutations=(
            SourceMutation(
                target="harness",
                old="                    let rollback_in_stream = true;",
                new="                    let rollback_in_stream = false;",
            ),
        ),
    ),
    ConvergenceHazard(
        config="MC_Generation",
        name="UninstalledSwitch",
        expected_prop="HeldGraphs",
        shipped_guards=(
            VerbatimGuard(
                rel_path="core/src/graph_lease/lifecycle.rs",
                snippet="""                    if self.examined.contains_key(&b) && self.pending.contains_key(&b) {
                        return Err(LifecycleError::BucketPending);
                    }""",
            ),
            VerbatimGuard(
                rel_path="backends/engine/src/runner/graphs/update.rs",
                snippet="""        match state.lifecycle.switch_buckets(number, &bids) {
            Ok(()) => Ok(()),
            Err(LifecycleError::BucketPending) => Err(Error::Invariant(format!(
                "a bucket switches to generation {number} before its capture was installed"
            ))),""",
            ),
        ),
        mutations=(
            SourceMutation(
                target="harness",
                old="""        let all_ranks_ready = [1u64, 2u64]
            .iter()
            .all(|r| self.installed[r].contains(&(b, g)));""",
                new="""        let all_ranks_ready = self.installed[&1].contains(&(b, g));""",
            ),
        ),
    ),
    ConvergenceHazard(
        config="MC_Generation",
        name="ReleaseAtSwitch",
        expected_prop="ReleasedAfterCommit|HeldGraphs",
        shipped_guards=(
            VerbatimGuard(
                rel_path="core/src/graph_lease/lifecycle.rs",
                snippet="""        let kept = self.serving;
        self.serving = number;
        self.phase = Phase::Trial;
        self.next_gen = None;
        self.kept_gen = Some(kept);
        self.examined.clear();
        self.switched.clear();
        self.held = next_held;""",
            ),
            VerbatimGuard(
                rel_path="backends/engine/src/runner/graphs/update.rs",
                snippet="""        state.lifecycle.switch(number).map_err(|_| {
            Error::Invariant(format!(
                "generation {number} was not prepared: generation {serving} serves"
            ))
        })?;""",
            ),
        ),
        mutations=(
            SourceMutation(
                target="core:graph_lease/lifecycle.rs",
                old="        self.kept_gen = Some(kept);",
                new="        let _ = kept;\n        self.kept_gen = None;",
            ),
        ),
    ),
    # ------------------------------------------------------------------
    # Direct `core/src/updater/` hazards (3 rows)
    # ------------------------------------------------------------------
    ConvergenceHazard(
        config="MC_Generation",
        name="EarlyRolledBack",
        expected_prop="NoNewAfterRollback",
        shipped_guards=(
            VerbatimGuard(
                rel_path="core/src/updater/transitions/progress.rs",
                snippet="""        let all_serve = match &self.active {
            Some(u) => u.acknowledged.len() == u.nodes.len(),
            None => false,
        };
        if !all_serve {
            return;
        }""",
            ),
        ),
        mutations=(
            SourceMutation(
                target="core:updater/transitions/progress.rs",
                old="""        let all_serve = match &self.active {
            Some(u) => u.acknowledged.len() == u.nodes.len(),
            None => false,
        };
        if !all_serve {
            return;
        }""",
                new="""        let all_serve = match &self.active {
            Some(u) => u.acknowledged.len() == u.nodes.len(),
            None => false,
        };
        if false && !all_serve {
            return;
        }""",
            ),
        ),
    ),
    ConvergenceHazard(
        config="MC_Epoch",
        name="EarlyRolledBack",
        expected_prop="NoNewAfterRollback",
        shipped_guards=(
            VerbatimGuard(
                rel_path="core/src/updater/transitions/progress.rs",
                snippet="""        let all_serve = match &self.active {
            Some(u) => u.acknowledged.len() == u.nodes.len(),
            None => false,
        };
        if !all_serve {
            return;
        }""",
            ),
            VerbatimGuard(
                rel_path="core/src/updater/transitions/progress.rs",
                snippet="""        if !all_left {
            return;
        }""",
            ),
        ),
        mutations=(
            SourceMutation(
                target="core:updater/transitions/progress.rs",
                old="""        let all_serve = match &self.active {
            Some(u) => u.acknowledged.len() == u.nodes.len(),
            None => false,
        };
        if !all_serve {
            return;
        }""",
                new="""        let all_serve = match &self.active {
            Some(u) => u.acknowledged.len() == u.nodes.len(),
            None => false,
        };
        if false && !all_serve {
            return;
        }""",
            ),
            SourceMutation(
                target="core:updater/transitions/progress.rs",
                old="""        if !all_left {
            return;
        }""",
                new="""        if !all_left {
            self.set_stage_and_emit(Stage::RolledBack);
            self.finish_if_ended(now_ns);
            return;
        }""",
            ),
        ),
    ),
    ConvergenceHazard(
        config="MC_Epoch",
        name="RetireEarly",
        expected_prop="Holding|Faithful",
        shipped_guards=(
            VerbatimGuard(
                rel_path="core/src/updater/transitions/rollback.rs",
                snippet="""                self.previous_serves(still_serving[si]);
                si = si + 1;
            }
        }
        self.progress_rollback(now_ns);""",
            ),
        ),
        mutations=(
            SourceMutation(
                target="core:updater/transitions/rollback.rs",
                old="""                self.previous_serves(still_serving[si]);
                si = si + 1;
            }
        }
        self.progress_rollback(now_ns);""",
                new="""                self.previous_serves(still_serving[si]);
                si = si + 1;
            }
            let early_epoch = match &self.active {
                Some(u) => match &u.form {
                    ActiveForm::Epoch(t) => Some(t.plan.epoch),
                    _ => None,
                },
                None => None,
            };
            if let Some(epoch) = early_epoch {
                let mut ret: Vec<u64> = Vec::new();
                ret.push(epoch);
                let early_steps = self.retire_everywhere_steps(ret.as_slice());
                let mut ei: usize = 0;
                while ei < early_steps.len() {
                    let ticket = self.issue();
                    self.emit(Output::Claim(Claim {
                        ticket,
                        host: clone_string(&early_steps[ei].host),
                        epoch: early_steps[ei].epoch,
                        scopes: clone_scopes(early_steps[ei].scopes.as_slice()),
                        retire: clone_u64_vec(early_steps[ei].retire.as_slice()),
                        release: clone_scopes(early_steps[ei].release.as_slice()),
                    }));
                    ei = ei + 1;
                }
            }
        }
        self.progress_rollback(now_ns);""",
            ),
        ),
    ),
    # ------------------------------------------------------------------
    # Epoch & Replicas environment hazards (4 rows)
    # ------------------------------------------------------------------
    ConvergenceHazard(
        config="MC_Epoch",
        name="ShrinkHeld",
        expected_prop="Holding|Faithful",
        shipped_guards=(
            VerbatimGuard(
                rel_path="backends/engine/src/process/updates/epoch/mod.rs",
                snippet="""            if let Err(refusal) = head.withdraw(&name, segment) {
                return (from, Err(refusal));
            }""",
            ),
            VerbatimGuard(
                rel_path="core/src/buffer_pool/sessions.rs",
                snippet="            if !self.withdraw(numbering.0, offset, bytes) {",
            ),
        ),
        mutations=(
            SourceMutation(
                target="harness",
                old="""        if pg.holder != 0 {
            return false;
        }""",
                new="""        if false && pg.holder != 0 {
            return false;
        }""",
            ),
        ),
    ),
    ConvergenceHazard(
        config="MC_Epoch",
        name="KeepPublishes",
        expected_prop="Faithful",
        shipped_guards=(
            VerbatimGuard(
                rel_path="backends/daemon/src/leader/wal.rs",
                snippet="""            if let Some(seeds) = kept.and_then(|kept| kept.prefix_seeds) {
                request.cache.state_seeds = seeds;
                request.cache.write = false;
            }""",
            ),
        ),
        mutations=(
            SourceMutation(
                target="harness",
                old="        let cache_write = !x.keep;",
                new="        let cache_write = true;",
            ),
        ),
    ),
    ConvergenceHazard(
        config="MC_Epoch",
        name="Rebind",
        expected_prop="Holding|Faithful|KeptEpoch",
        shipped_guards=(
            VerbatimGuard(
                rel_path="backends/daemon/src/engine/hold.rs",
                snippet="""    pub fn set_target(&self, target: HoldTarget) {
        self.serving.send_replace(target);
    }""",
            ),
        ),
        mutations=(
            SourceMutation(
                target="harness",
                old="        let rebind_running = false;",
                new="        let rebind_running = true;",
            ),
        ),
    ),
    ConvergenceHazard(
        config="MC_Replicas",
        name="RoleFlush",
        expected_prop="Holding|Faithful|RoleOnly",
        shipped_guards=(
            VerbatimGuard(
                rel_path="backends/engine/src/process/control/reports.rs",
                snippet="""                binding
                    .on_peers(&RankOperation::Tune(Box::new(tuning.clone())))
                    .map(|_| {
                        snapshot.store(Arc::new(tuning));
                        for inbox in &schedulers {
                            let _ = inbox.send(Message::Retune);
                        }
                        None
                    })""",
            ),
            VerbatimGuard(
                rel_path="backends/daemon/src/leader/updates/follow.rs",
                snippet="""        if current.flush != target.flush {
            self.flush_cache(&running);
        }""",
            ),
        ),
        mutations=(
            SourceMutation(
                target="harness",
                old="        let role_flushes_pages = false;",
                new="        let role_flushes_pages = true;",
            ),
        ),
    ),
    # ------------------------------------------------------------------
    # Revisions hazards (4 rows)
    # ------------------------------------------------------------------
    ConvergenceHazard(
        config="MC_Revisions",
        name="EarlyCurrent",
        expected_prop="CurrentConverged",
        shipped_guards=(
            VerbatimGuard(
                rel_path="backends/daemon/src/package/revision.rs",
                snippet="""        let path = self.path(number);
        std::fs::rename(&staged, &path)
            .with_context(|| format!("renaming {} into place", staged.display()))?;
        sync_directory(&self.root.join(REVISIONS))?;
        self.traced(serde_json::json!({"k": "begin", "rev": number}));
        Ok(number)""",
            ),
        ),
        mutations=(
            SourceMutation(
                target="harness",
                old="        let early_current = false;",
                new="        let early_current = true;",
            ),
        ),
    ),
    ConvergenceHazard(
        config="MC_Revisions",
        name="PruneCurrent",
        expected_prop="CurrentConverged",
        shipped_guards=(
            VerbatimGuard(
                rel_path="backends/daemon/src/package/revision.rs",
                snippet="""            if Some(number) == current || self.record(number)?.result == Status::Converging {
                continue;
            }""",
            ),
        ),
        mutations=(
            SourceMutation(
                target="harness",
                old="            if Some(number) == current || self.status(number) == Some(RevStatus::Converging) {",
                new="            if false || self.status(number) == Some(RevStatus::Converging) {",
            ),
        ),
    ),
    ConvergenceHazard(
        config="MC_Revisions",
        name="UncheckedConverge",
        expected_prop="CurrentCommitted",
        # Following an update succeeds only once it settled committed; every
        # other end is an error. The node marks the revision converged only on
        # success, and rolled back otherwise.
        shipped_guards=(
            VerbatimGuard(
                rel_path="backends/daemon/src/node/serve/converge.rs",
                snippet="""                    return match leader.updater().settled(id).await {
                        Some(Phase::Committed) => Ok(followed),
                        _ => Err(ChangeError::new("the updater ended before the update did")),
                    };
                }
                Some(Phase::RolledBack | Phase::Abandoned) | None => {""",
            ),
            VerbatimGuard(
                rel_path="backends/daemon/src/node/serve/mod.rs",
                snippet="""        revised(move || match refused {
            None => service::logging::timed("converged", || {
                revisions.converged(number, seconds, program)
            }),
            Some(reason) => revisions.ended(number, Status::RolledBack, reason, seconds),
        })""",
            ),
        ),
        mutations=(
            SourceMutation(
                target="harness",
                old="""        if failed {
            self.ended_rev(n, RevStatus::RolledBack);
            return;
        }""",
                new="""        if false && failed {
            self.ended_rev(n, RevStatus::RolledBack);
            return;
        }""",
            ),
        ),
    ),
    ConvergenceHazard(
        config="MC_Revisions",
        name="StartNewest",
        expected_prop="ServesCurrent",
        shipped_guards=(
            VerbatimGuard(
                rel_path="backends/daemon/src/node/serve/mod.rs",
                snippet="""        let current = self.revisions.current()?;
        let stored = current
            .map(|number| self.revisions.load(number))
            .transpose()?;""",
            ),
        ),
        mutations=(
            SourceMutation(
                target="harness",
                old="        let start_rev = self.current();",
                new="        let start_rev = self.numbers().last().copied();",
            ),
        ),
    ),
    # ------------------------------------------------------------------
    # Ends without proof and failed starts (`core/src/updater/`, 3 rows)
    # ------------------------------------------------------------------
    ConvergenceHazard(
        config="MC_Unproven",
        name="ReclaimUnproven",
        expected_prop="Holding|Faithful",
        shipped_guards=(
            VerbatimGuard(
                rel_path="core/src/updater/transitions/claims.rs",
                snippet="""        let awaiting = match &self.active {
            Some(u) => Self::unproven(u, stopped.as_slice()),""",
            ),
            VerbatimGuard(
                rel_path="core/src/updater/transitions/claims.rs",
                snippet="            Some(u) => Self::unproven_epochs(u, stopped.as_slice()),",
            ),
        ),
        mutations=(
            SourceMutation(
                target="core:updater/transitions/claims.rs",
                old="""        let awaiting = match &self.active {
            Some(u) => Self::unproven(u, stopped.as_slice()),""",
                new="""        let awaiting = match &self.active {
            Some(u) => Vec::new(),""",
            ),
            SourceMutation(
                target="core:updater/transitions/claims.rs",
                old="            Some(u) => Self::unproven_epochs(u, stopped.as_slice()),",
                new="            Some(u) => Vec::new(),",
            ),
        ),
    ),
    ConvergenceHazard(
        config="MC_Recovery",
        name="RetainUnproven",
        expected_prop="Holding|Faithful",
        shipped_guards=(
            VerbatimGuard(
                rel_path="core/src/updater/transitions/retention.rs",
                snippet="            if retention.unproven.len() > 0 {",
            ),
        ),
        mutations=(
            SourceMutation(
                target="core:updater/transitions/retention.rs",
                old="            if retention.unproven.len() > 0 {",
                new="            if false && retention.unproven.len() > 0 {",
            ),
        ),
    ),
    ConvergenceHazard(
        config="MC_Recovery",
        name="ServeUnstarted",
        expected_prop="RoutedStarted",
        shipped_guards=(
            VerbatimGuard(
                rel_path="core/src/updater/transitions/recovery.rs",
                snippet="                    r.started.len() > 0,",
            ),
        ),
        mutations=(
            SourceMutation(
                target="core:updater/transitions/recovery.rs",
                old="                    r.started.len() > 0,",
                new="                    true,",
            ),
        ),
    ),
    # ------------------------------------------------------------------
    # Direct `core/src/updater/sanitizer.rs` hazards (7 rows, MC_Sanitizer)
    # ------------------------------------------------------------------
    ConvergenceHazard(
        config="MC_Sanitizer",
        name="ColdStartSpawnsSanitizer",
        expected_prop="NoColdStartEarlySanitizer",
        shipped_guards=(
            VerbatimGuard(
                rel_path="core/src/updater/sanitizer.rs",
                snippet="""            StartKind::ColdStart => {
                self.emit(SanitizerOutput::Refused(
                    SanitizerRefusal::ColdStartCannotSpawnEarly,
                ));
            }""",
            ),
            VerbatimGuard(
                rel_path="backends/engine/src/process/sanitizer/mod.rs",
                snippet="        let outputs = self.step(SanitizerInput::BeginEarlySanitizer);",
            ),
        ),
        mutations=(
            SourceMutation(
                target="core:updater/sanitizer.rs",
                old="""            StartKind::ColdStart => {
                self.emit(SanitizerOutput::Refused(
                    SanitizerRefusal::ColdStartCannotSpawnEarly,
                ));
            }""",
                new="""            StartKind::ColdStart => {
                self.early_status = EarlyStatus::Running;
                self.runtime = RuntimeState::Running {
                    kind: RunKind::Succeed,
                    generation: 0,
                };
                self.emit(SanitizerOutput::EarlyStarted);
            }""",
            ),
        ),
    ),
    ConvergenceHazard(
        config="MC_Sanitizer",
        name="EarlySanitizerUnpublishedWeights",
        expected_prop="EarlySanitizerNeedsPublishedWeights",
        shipped_guards=(
            VerbatimGuard(
                rel_path="core/src/updater/sanitizer.rs",
                snippet="""                if matches!(self.startup_phase, StartupPhase::LoadingWeights) {
                    self.emit(SanitizerOutput::Refused(
                        SanitizerRefusal::WeightsNotPublished,
                    ));
                } else if !matches!(self.startup_phase, StartupPhase::WeightsPublished) {""",
            ),
            VerbatimGuard(
                rel_path="backends/engine/src/process/topology/start/mod.rs",
                snippet="""        sanitizer.weights_published();
        sanitizer.begin_early()?;""",
            ),
        ),
        mutations=(
            SourceMutation(
                target="core:updater/sanitizer.rs",
                old="""                if matches!(self.startup_phase, StartupPhase::LoadingWeights) {
                    self.emit(SanitizerOutput::Refused(
                        SanitizerRefusal::WeightsNotPublished,
                    ));
                } else if !matches!(self.startup_phase, StartupPhase::WeightsPublished) {""",
                new="""                if !matches!(
                    self.startup_phase,
                    StartupPhase::LoadingWeights | StartupPhase::WeightsPublished
                ) {""",
            ),
        ),
    ),
    ConvergenceHazard(
        config="MC_Sanitizer",
        name="EarlySanitizerPastSettle",
        expected_prop="NoEarlySanitizerPastSettle",
        shipped_guards=(
            VerbatimGuard(
                rel_path="core/src/updater/sanitizer.rs",
                snippet="""        } else if matches!(self.early_status, EarlyStatus::Running) || self.child_live() {
            self.emit(SanitizerOutput::Refused(
                SanitizerRefusal::EarlyStillRunning,
            ));""",
            ),
            VerbatimGuard(
                rel_path="backends/engine/src/process/sanitizer/mod.rs",
                snippet="        let outputs = self.step(SanitizerInput::BeginSettleWarm);",
            ),
        ),
        mutations=(
            SourceMutation(
                target="core:updater/sanitizer.rs",
                old="""        } else if matches!(self.early_status, EarlyStatus::Running) || self.child_live() {""",
                new="""        } else if false && (matches!(self.early_status, EarlyStatus::Running) || self.child_live()) {""",
            ),
        ),
    ),
    ConvergenceHazard(
        config="MC_Sanitizer",
        name="PromoteUnsanitizedTarget",
        expected_prop="NoUnsanitizedTargetParked",
        shipped_guards=(
            VerbatimGuard(
                rel_path="core/src/updater/sanitizer.rs",
                snippet="""        if requires_sanitized && !self.target_sanitized {
            self.emit(SanitizerOutput::Refused(
                SanitizerRefusal::UnsanitizedTarget,
            ));
            return;
        }""",
            ),
            VerbatimGuard(
                rel_path="backends/engine/src/process/sanitizer/mod.rs",
                snippet="        let outputs = self.step(SanitizerInput::MarkParked);",
            ),
        ),
        mutations=(
            SourceMutation(
                target="core:updater/sanitizer.rs",
                old="""        if requires_sanitized && !self.target_sanitized {""",
                new="""        if false && requires_sanitized && !self.target_sanitized {""",
            ),
        ),
    ),
    ConvergenceHazard(
        config="MC_Sanitizer",
        name="ConcurrentSanitizerRuns",
        expected_prop="AtMostOneSanitizerRun",
        shipped_guards=(
            VerbatimGuard(
                rel_path="core/src/updater/sanitizer.rs",
                snippet="""            RuntimeState::Idle => {
                self.runtime = RuntimeState::Running { kind, generation };
                self.emit(SanitizerOutput::RunStarted { kind, generation });
            }
            RuntimeState::Running { .. } => {
                self.emit(SanitizerOutput::Refused(
                    SanitizerRefusal::ConcurrentRunActive,
                ));
            }""",
            ),
            VerbatimGuard(
                rel_path="backends/engine/src/process/sanitizer/mod.rs",
                snippet="        let outputs = self.step(SanitizerInput::BeginRun { kind, generation });",
            ),
        ),
        mutations=(
            SourceMutation(
                target="core:updater/sanitizer.rs",
                old="""            RuntimeState::Idle => {
                self.runtime = RuntimeState::Running { kind, generation };
                self.emit(SanitizerOutput::RunStarted { kind, generation });
            }
            RuntimeState::Running { .. } => {
                self.emit(SanitizerOutput::Refused(
                    SanitizerRefusal::ConcurrentRunActive,
                ));
            }""",
                new="""            RuntimeState::Idle | RuntimeState::Running { .. } => {
                self.runtime = RuntimeState::Running { kind, generation };
                self.emit(SanitizerOutput::RunStarted { kind, generation });
            }""",
            ),
        ),
    ),
    ConvergenceHazard(
        config="MC_Sanitizer",
        name="SanitizerWhileHeld",
        expected_prop="NoSanitizerWhileHeld",
        shipped_guards=(
            VerbatimGuard(
                rel_path="core/src/updater/sanitizer.rs",
                snippet="""            RuntimeState::Holding { .. } | RuntimeState::Held => {
                self.emit(SanitizerOutput::Refused(SanitizerRefusal::SanitizerHeld));
            }
            RuntimeState::Closed => {
                self.emit(SanitizerOutput::Refused(SanitizerRefusal::SanitizerClosed));
            }
        }
    }""",
            ),
            VerbatimGuard(
                rel_path="backends/engine/src/process/sanitizer/mod.rs",
                snippet="        state.machine.take(SanitizerInput::RequestHold);",
            ),
        ),
        mutations=(
            SourceMutation(
                target="core:updater/sanitizer.rs",
                old="""            RuntimeState::Holding { .. } | RuntimeState::Held => {
                self.emit(SanitizerOutput::Refused(SanitizerRefusal::SanitizerHeld));
            }
            RuntimeState::Closed => {
                self.emit(SanitizerOutput::Refused(SanitizerRefusal::SanitizerClosed));
            }
        }
    }""",
                new="""            RuntimeState::Holding { .. } | RuntimeState::Held => {
                self.runtime = RuntimeState::Running { kind, generation };
                self.emit(SanitizerOutput::RunStarted { kind, generation });
            }
            RuntimeState::Closed => {
                self.emit(SanitizerOutput::Refused(SanitizerRefusal::SanitizerClosed));
            }
        }
    }""",
            ),
        ),
    ),
    ConvergenceHazard(
        config="MC_Sanitizer",
        name="LazySkipOnNonZeroDiff",
        expected_prop="SoundLazyCalibrationSkip",
        shipped_guards=(
            VerbatimGuard(
                rel_path="core/src/updater/sanitizer.rs",
                snippet="""    !t.reordered
        && t.d_max_zero
        && t.d_mean_zero
        && t.flips == 0""",
            ),
            VerbatimGuard(
                rel_path="backends/engine/src/process/sanitizer/numeric_gate.rs",
                snippet="        hlse_core::updater::sanitizer::may_skip_calibration(&summary)",
            ),
        ),
        mutations=(
            SourceMutation(
                target="core:updater/sanitizer.rs",
                old="""    !t.reordered
        && t.d_max_zero
        && t.d_mean_zero
        && t.flips == 0""",
                new="""    !t.reordered
        && true
        && true
        && t.flips == 0""",
            ),
        ),
    ),
)


def verify_shipped_guards(guards: tuple[VerbatimGuard, ...]) -> None:
    for g in guards:
        shipped = REPO / g.rel_path
        text = shipped.read_text()
        occ = text.count(g.snippet)
        if occ != g.count:
            raise AssertionError(
                f"Verbatim guard mismatch in shipped {g.rel_path}: expected {g.count} occurrence(s), found {occ}"
            )


def run_case(
    hazard: ConvergenceHazard | None,
    base_core_rlib: Path,
    deps_tuple: tuple[Path, Path, Path, Path],
) -> tuple[bool, str]:
    label = "baseline" if hazard is None else f"{hazard.config} {hazard.name}"
    with tempfile.TemporaryDirectory(prefix="rust-haz-convergence-") as tmp:
        tmp_path = Path(tmp)
        harness_code = CONVERGENCE_HARNESS_RS
        core_rlib = base_core_rlib

        if hazard is not None:
            try:
                verify_shipped_guards(hazard.shipped_guards)
                core_muts = [m for m in hazard.mutations if m.target.startswith("core:")]
                harness_muts = [m for m in hazard.mutations if m.target == "harness"]

                if core_muts:
                    src_dir = tmp_path / "src"
                    shared_hazards.copy_core_subset(
                        ("updater", "graph_lease"), src_dir, harness_code
                    )
                    for mut in core_muts:
                        rel = mut.target[len("core:") :]
                        target_file = src_dir / rel
                        cur = target_file.read_text()
                        if cur.count(mut.old) != mut.count:
                            raise AssertionError(
                                f"Mutation mismatch in temp {rel}: expected {mut.count}, found {cur.count(mut.old)}"
                            )
                        target_file.write_text(cur.replace(mut.old, mut.new, mut.count))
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
        description="Run all 17 Rust-side hazards (18 rows) for the convergence model."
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
