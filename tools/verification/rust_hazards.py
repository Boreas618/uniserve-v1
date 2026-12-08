#!/usr/bin/env python3
"""Rust-side hazard verification runner for `hlse-core` (`registry` and `requests`).

Shared compilation and mutation primitives live in `hazards_lib.py`.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from hazards_lib import (  # noqa: E402, F401
    HERE as VERIF_DIR,
    REPO,
    HazardSpec,
    ModelSpec,
    Mutation,
    apply_mutations,
    build_and_run_case,
    compile_core_bin,
    compile_core_rlib,
    copy_core_subset,
    core_modules,
    crate_paths,
    find_compatible_verus_deps,
    run_model,
)

# Model 1: Registry (`core/src/handles.rs`, `core/src/registry{.rs,/}`)
# ===========================================================================

REGISTRY_HARNESS_RS = (HERE / "registry" / "scripts" / "harness.rs").read_text()

REGISTRY_MODEL = ModelSpec(
    name="registry",
    roots=("registry",),
    harness_rs=REGISTRY_HARNESS_RS,
    hazards=(
        HazardSpec(
            name="NoEndCallClean",
            expected_prop="R1",
            mutations=(
                Mutation(
                    rel_path="core/src/handles/calls.rs",
                    old="""        let mut more = self.lent.len() > 0;
        while more
            invariant
                old(self).wf(),
                self.wf(),""",
                    new="""        let mut more = false;
        while more
            invariant
                old(self).wf(),
                self.wf(),""",
                ),
            ),
        ),
        HazardSpec(
            name="DeriveOwned",
            expected_prop="R1",
            mutations=(
                Mutation(
                    rel_path="core/src/handles/lending.rs",
                    old="self.lend(interface, object, extent, access, term)",
                    new="self.lend(interface, object, extent, access, Term::Mount)",
                ),
            ),
        ),
        HazardSpec(
            name="SkipHandleCheck",
            expected_prop="R1",
            mutations=(
                Mutation(
                    rel_path="core/src/handles/lending.rs",
                    old="""            if let Err(fault) = self.check(handle, interface, access) {
                return Err(fault);
            }""",
                    new="""            let _ = (handle, interface, access);""",
                ),
            ),
        ),
        HazardSpec(
            name="DeriveOutOfRange",
            expected_prop="R1",
            mutations=(
                Mutation(
                    rel_path="core/src/handles/lending.rs",
                    old="if !extent.subset_of(&outer) {",
                    new="if false && !extent.subset_of(&outer) {",
                ),
            ),
        ),
        HazardSpec(
            name="SkipAccessCheck",
            expected_prop="R2",
            mutations=(
                Mutation(
                    rel_path="core/src/handles/lending.rs",
                    old="""        if access_lt(entry.access, access) {
            return Err(Fault::ReadOnly(handle));
        }""",
                    new="""        if false && access_lt(entry.access, access) {
            return Err(Fault::ReadOnly(handle));
        }""",
                    count=1,
                ),
            ),
        ),
        HazardSpec(
            name="SkipAliasCheck",
            expected_prop="R2",
            mutations=(
                Mutation(
                    rel_path="core/src/handles/lending.rs",
                    old="if other == handle && writes {",
                    new="if false && other == handle && writes {",
                ),
            ),
        ),
        HazardSpec(
            name="DoubleWriteLend",
            expected_prop="R2",
            mutations=(
                Mutation(
                    rel_path="core/src/handles/lending.rs",
                    old="""        let entry = Entry {
            object,
            interface,
            extent,
            access,
            term,
            frame: self.depth,""",
                    new="""        let entry = Entry {
            object,
            interface,
            extent,
            access: Access::Write,
            term,
            frame: self.depth,""",
                ),
            ),
        ),
        HazardSpec(
            name="DeriveEscalate",
            expected_prop="R2",
            mutations=(
                Mutation(
                    rel_path="core/src/handles/lending.rs",
                    old="""        if access_lt(held, access) {
            return Err(Fault::ReadOnly(source));
        }""",
                    new="""        if false && access_lt(held, access) {
            return Err(Fault::ReadOnly(source));
        }""",
                ),
            ),
        ),
        HazardSpec(
            name="MidStepSwitch",
            expected_prop="R3|R4",
            mutations=(
                Mutation(
                    rel_path="core/src/registry.rs",
                    old="""        if self.kept.is_some() {
            return false;
        }""",
                    new="""        if false && self.kept.is_some() {
            return false;
        }""",
                ),
            ),
        ),
        HazardSpec(
            name="CallRemoved",
            expected_prop="R4",
            mutations=(
                Mutation(
                    rel_path="core/src/registry.rs",
                    old="""            Some(mut kept) => {
                core::mem::swap(&mut self.serving, &mut kept);
                Some(kept)
            }""",
                    new="""            Some(kept) => {
                Some(kept)
            }""",
                ),
            ),
        ),
        HazardSpec(
            name="UnregisterWipeAll",
            expected_prop="R5_UnregisterFallback",
            mutations=(
                Mutation(
                    rel_path="core/src/registry/unregister.rs",
                    old="let stack_empty = self.table[ii].paths[pi].stack.is_empty();",
                    new="self.table[ii].paths[pi].stack.clear(); let stack_empty = true;",
                ),
            ),
        ),
    ),
)


# ===========================================================================
# Model 2: Requests (`core/src/requests.rs`, `core/src/requests/`)
# ===========================================================================

REQUESTS_HARNESS_RS = (HERE / "requests" / "scripts" / "harness.rs").read_text()

GUARD_COMMIT_TOKENS = """            || self.records.entries[pos].1.steps.is_empty()
            || !self.records.entries[pos].1.steps[0].context_committed
        {
            self.reject("head step is not context-committed");"""

def _requests(old: str, new: str, count: int = 1) -> Mutation:
    return Mutation(rel_path="core/src/requests/handlers.rs", old=old, new=new, count=count)


REQUESTS_MODEL = ModelSpec(
    name="requests",
    roots=("requests",),
    harness_rs=REQUESTS_HARNESS_RS,
    hazards=(
        HazardSpec(
            name="PartialRankCommit",
            expected_prop="Q1_TokenFromCompletedStep",
            mutations=(
                _requests(
                    "if !all_ranks_done || committed > step_bound {",
                    "if committed > step_bound {",
                ),
            ),
        ),
        HazardSpec(
            name="UnlaunchedToken",
            expected_prop="Q1_TokenFromCompletedStep",
            mutations=(
                _requests(
                    GUARD_COMMIT_TOKENS,
                    """        {
            self.reject("not running and mounted");
            return;
        }
        if self.records.entries[pos].1.steps.is_empty() {
            self.records.entries[pos].1.steps.push(ActiveStep {
                bound: 1,
                ranks_done: RankSet::new(),
                context_committed: true,
                committed: 1,
            });
            self.records.entries[pos].1.ctx_committed += 1;
        }
        if !self.records.entries[pos].1.steps[0].context_committed {
            self.reject("head step is not context-committed");""",
                ),
            ),
        ),
        HazardSpec(
            name="WrongRequestToken",
            expected_prop="Q1_TokenFromCompletedStep",
            mutations=(
                _requests(
                    """TokenOrigin {
                request,
                ranks: ranks_copy,""",
                    """TokenOrigin {
                request: request.wrapping_add(1),
                ranks: ranks_copy,""",
                ),
            ),
        ),
        HazardSpec(
            name="OverwriteToken",
            expected_prop="Q2_TokensAppendOnly",
            mutations=(
                _requests(
                    "self.records.entries[pos].1.generated.push(tok);",
                    """if !self.records.entries[pos].1.generated.is_empty() {
                self.records.entries[pos].1.generated[0] = tok;
            }
            self.records.entries[pos].1.generated.push(tok);""",
                ),
            ),
        ),
        HazardSpec(
            name="RecordBeforeContext",
            expected_prop="Q1_TokenFromCompletedStep|Q3_PositionCommitted",
            mutations=(
                _requests(
                    GUARD_COMMIT_TOKENS,
                    """            || self.records.entries[pos].1.steps.is_empty()
        {
            self.reject("head step is not context-committed");""",
                ),
                _requests(
                    "let head_committed = self.records.entries[pos].1.steps[0].committed;",
                    """let head_committed = if self.records.entries[pos].1.steps[0].context_committed {
            self.records.entries[pos].1.steps[0].committed
        } else {
            self.records.entries[pos].1.steps[0].bound
        };""",
                    count=2,
                ),
            ),
        ),
        HazardSpec(
            name="IgnoreStop",
            expected_prop="Q5_RunningMeetsNoStop",
            mutations=(
                _requests(
                    "let first = Self::first_stop(&self.records.entries[pos].1.stop, generated_len, &tokens);",
                    "let first: Option<usize> = None;",
                ),
            ),
        ),
        HazardSpec(
            name="ForgetRunning",
            expected_prop="Q5_EndsOnce",
            mutations=(
                _requests(
                    "if !matches!(self.records.entries[pos].1.state, RecordState::Done) {",
                    "if false {",
                ),
            ),
        ),
        HazardSpec(
            name="PreemptKeepsPos",
            expected_prop="Q3_PositionCommitted",
            mutations=(
                _requests("        self.records.entries[pos].1.rec_pos = 0;\n", ""),
            ),
        ),
        HazardSpec(
            name="LoseDropsBlocks",
            expected_prop="Q3_PositionCommitted",
            mutations=(
                _requests(
                    "self.emit(Output::Lost { request, pos: rec_pos });",
                    """self.records.entries[pos].1.durable_pos = 0;
        self.emit(Output::Lost { request, pos: rec_pos });""",
                ),
            ),
        ),
        HazardSpec(
            name="CommitOutOfOrder",
            expected_prop="Q3_PositionCommitted",
            mutations=(
                _requests(
                    """            if !self.records.entries[pos].1.steps[i].context_committed {
                target = i;
                break;
            }""",
                    """            if !self.records.entries[pos].1.steps[i].context_committed {
                target = i;
            }""",
                ),
            ),
        ),
    ),
)

MODELS: dict[str, ModelSpec] = {
    "registry": REGISTRY_MODEL,
    "requests": REQUESTS_MODEL,
}


def main() -> int:
    ap = argparse.ArgumentParser(description="Run Rust-side hazard checks for hlse-core models.")
    ap.add_argument("model", choices=sorted(MODELS.keys()) + ["all"])
    ap.add_argument("--deps-dir", type=Path, default=None)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    deps_tuple = find_compatible_verus_deps(args.deps_dir)
    selected = list(MODELS.values()) if args.model == "all" else [MODELS[args.model]]
    rc = 0
    for m in selected:
        if run_model(m, deps_tuple, args.workers) != 0:
            rc = 1
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
