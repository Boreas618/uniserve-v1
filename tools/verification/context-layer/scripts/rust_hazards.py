#!/usr/bin/env python3
# ruff: noqa: E501
"""Rust-side hazards of the context layer (`core/src/contexts/`).

Each hazard of `scripts/suite.sh` is behaviour of an implementation that breaks
one rule of `Contexts.tla`. Here each is a surgical, verbatim (`count == 1`)
mutation of the Rust guard that implements that rule, applied to a temporary
copy of the shipped sources (the workspace is never touched), and shown to
break the property `suite.sh` states for it in one of two ways:

  runtime  the mutated crate compiles, and a workload built for the rule runs
           on it while the harness checks, after every input, the executable
           part of `ContextSafety.tla` (C1's cells and digests, C2, C5, C6,
           C7, C8, C9, C11, C12, C13, C14, C18) and `Contexts::check()`: some
           violation names the stated property;
  Verus    the property is about ghost contents (a position's or value's
           content, `ever`): Verus rejects the shipped proof of the single
           mutated function, which verifies unmutated.

The baseline runs every workload on the unmutated crate (no violation), Verus
on the whole shipped contexts module, and Verus on each function a Verus
hazard mutates. The device-side sibling of `KeepLive` (the copy of the
recurrent states by the indices the fused verification epilogue derives from
each row's last accepted token) is checked verbatim in the engine's runner.

Compiles an isolated `hlse_core` crate (`collections`, `machine`, `key`,
`sha256`, `contexts`) with `rustc` against cached `vstd`/`verus_builtin`
artifacts.

Usage:
    rust_hazards.py [NAME ...] [--deps-dir DIR] [--workers N]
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
from typing import Any

HERE = Path(__file__).resolve().parent
MODEL_DIR = HERE.parent
VERIF_DIR = MODEL_DIR.parent
REPO = VERIF_DIR.parents[1]

# The shared helpers import `tool_paths` by name from their own directory.
if str(VERIF_DIR) not in sys.path:
    sys.path.insert(0, str(VERIF_DIR))
import tool_paths  # noqa: E402

shared_hazards = tool_paths.load_module(
    "_ctx_haz_shared", VERIF_DIR / "rust_hazards.py"
)
tlc_drive = tool_paths.load_module("_ctx_haz_tlc_drive", HERE / "tlc_drive.py")

Mutation = shared_hazards.Mutation
CONTEXTS = "core/src/contexts"
# The machine the hazards change (`shared_hazards.copy_core_subset`).
CORE_ROOTS = ("contexts",)

# The device-side sibling of `KeepLive`: the fused commit operator turns, for
# a row of a step of a stride above one, its slot's state ring to the ring
# page that keeps the state after the row's last standing token
# (`at = first + last`), and the runner binds the ring's rotation to the
# commit, so the slot continues from that page.
ENGINE_SIBLING = (
    "KeepLive",
    (
        (
            "packages/kernels/builtin-kernels/kernels/sequence/commit/commit.cu",
            """      const int64_t at = first + last;
      const uint32_t chosen = tokens[logits + last];""",
        ),
        (
            "packages/kernels/builtin-kernels/kernels/sequence/commit/commit.cu",
            """          const uint32_t turned = rotation[slot] + 1u + static_cast<uint32_t>(last);
          rotation[slot] = turned % static_cast<uint32_t>(ring);""",
        ),
        (
            "backends/engine/src/runner/step/commit.rs",
            """            rotation: ops::operand(self.active.slots.rotation())?,""",
        ),
    ),
)


@dataclasses.dataclass(frozen=True)
class Hazard:
    """A suite hazard: its guard mutation and the evidence it breaks `prop`.

    `prop` is the pattern of property names `suite.sh` states. `workload`
    names the runtime workload; `verus` the `(module, function)` whose shipped
    proof Verus must reject.
    """

    name: str
    prop: str
    mutations: tuple[Any, ...]
    workload: str | None = None
    verus: tuple[str, str] | None = None


HAZARDS: tuple[Hazard, ...] = (
    Hazard(
        name="CommitAll",
        prop="Coherent",
        # Commit keeps only the positions that stood: `n` becomes the step's
        # committed positions, not its top.
        mutations=(
            Mutation(
                rel_path=f"{CONTEXTS}/ops_commit.rs",
                old="        let kept = landed.committed_pos;",
                new="        let kept = landed.top;",
            ),
        ),
        verus=("contexts::ops_commit", "*Contexts::land"),
    ),
    Hazard(
        name="KeepLive",
        prop="Coherent",
        # A step settles each overwritten value on the state after the
        # positions that stood, not after every position it computed.
        mutations=(
            Mutation(
                rel_path=f"{CONTEXTS}/ops_forward.rs",
                old="        req.lval = Ghost(forward_lval(pre, p, m as int, inputs));",
                new="        req.lval = Ghost(forward_lval(pre, p, top as int, inputs));",
            ),
        ),
        verus=("contexts::ops_forward", "*Contexts::forward"),
    ),
    Hazard(
        name="SnapshotDraft",
        prop="Snapshotted",
        # The snapshot boundary is the deepest one the step committed, not
        # the deepest one it computed.
        mutations=(
            Mutation(
                rel_path=f"{CONTEXTS}/ops_commit.rs",
                old="        let crossed = (kept / b) * b;",
                new="        let crossed = (self.reqs[request].steps[0].top / b) * b;",
            ),
        ),
        verus=("contexts::ops_commit", "*Contexts::commit"),
    ),
    Hazard(
        name="SnapshotsHeld",
        prop="OneSnapshot",
        # A commit that snapshots releases the snapshot the request held before: the mutation
        # keeps every one, so a request's snapshots grow with its record.
        mutations=(
            Mutation(
                rel_path=f"{CONTEXTS}/ops_commit.rs",
                old="            if prev < row.len() && prev != idx {\n                let cell = row[prev];\n                if !matches!(cell, Cell::Empty) {",
                new="            if false && prev < row.len() && prev != idx {\n                let cell = row[prev];\n                if !matches!(cell, Cell::Empty) {",
            ),
        ),
        workload="snapshots",
    ),
    Hazard(
        name="ReclaimHeld",
        prop="Retained|Isolated|Coherent",
        # Only a block no request of its group holds is reclaimed.
        mutations=(
            Mutation(
                rel_path=f"{CONTEXTS}/ops_tier.rs",
                old=(
                    "        if self.group_holds(g, &digest) {\n"
                    '            self.emit(Output::Rejected { reason: "reclaim: block held" });'
                ),
                new=(
                    "        if false && self.group_holds(g, &digest) {\n"
                    '            self.emit(Output::Rejected { reason: "reclaim: block held" });'
                ),
            ),
        ),
        workload="reclaim",
    ),
    Hazard(
        name="WindowEarly",
        prop="Retained",
        # A window drops a block only once it reads none of its positions.
        mutations=(
            Mutation(
                rel_path=f"{CONTEXTS}/ops_commit.rs",
                old="        let passed = w > 0 && w <= kept && (k + 1) * b <= kept - w;",
                new="        let passed = w > 0 && w <= kept + 1 && (k + 1) * b <= kept + 1 - w;",
            ),
        ),
        workload="window",
    ),
    Hazard(
        name="MapDeepest",
        prop="Retained|Coherent",
        # The start is the deepest depth every context reaches: an appended
        # context whose block is unknown narrows it.
        mutations=(
            Mutation(
                rel_path=f"{CONTEXTS}/ops_admit.rs",
                old="            if !reach {",
                new="            if false && !reach {",
            ),
        ),
        workload="hybrid_start",
    ),
    Hazard(
        name="FaultKeep",
        prop="Coherent",
        # A lost step that ran settled an overwritten value in place: its
        # request starts again.
        mutations=(
            Mutation(
                rel_path=f"{CONTEXTS}/ops_fault.rs",
                old="                if overwritten && self.reqs[r].steps[0].forwarded {",
                new="                if false && overwritten && self.reqs[r].steps[0].forwarded {",
            ),
        ),
        verus=("contexts::ops_fault", "*Contexts::fault"),
    ),
    Hazard(
        name="Versionless",
        prop="Keyed|Coherent",
        # A key's digest carries the declaration's version.
        mutations=(
            Mutation(
                rel_path=f"{CONTEXTS}/keys.rs",
                old="    digest.number(ver as u64);",
                new="    digest.number(1);",
            ),
        ),
        workload="replace",
    ),
    Hazard(
        name="PreemptStep",
        prop="Isolated|Coherent",
        # A request is preempted only at a step boundary.
        mutations=(
            Mutation(
                rel_path=f"{CONTEXTS}/ops_basic.rs",
                old="            || self.reqs[request].steps.len() > 0\n",
                new="            || (self.reqs[request].steps.len() > 0 && self.reqs[request].steps[0].forwarded)\n",
            ),
        ),
        workload="preempt",
    ),
    Hazard(
        name="MoveAppended",
        prop="HandoffKeeps",
        # Every context travels with a request that changes groups; the
        # mutation moves the appended ones alone, so a request with an
        # overwritten context starts again.
        mutations=(
            Mutation(
                rel_path=f"{CONTEXTS}/ops_move.rs",
                old="""        if running {
            self.move_copy_held(request, group, &mut copied, Ghost(pre));
        } else {""",
                new="""        if running && self.fault_overwritten() {
            let _ = self.release_cells(request);
            self.reqs[request].state = RequestState::Waiting;
            self.reqs[request].n = 0;
        } else if running {
            self.move_copy_held(request, group, &mut copied, Ghost(pre));
        } else {""",
            ),
        ),
        workload="move",
    ),
    Hazard(
        name="FaultReleases",
        prop="FaultKeeps",
        # A lost step releases only what it invalidated.
        mutations=(
            Mutation(
                rel_path=f"{CONTEXTS}/ops_fault.rs",
                old="                if overwritten && self.reqs[r].steps[0].forwarded {",
                new="                if true || (overwritten && self.reqs[r].steps[0].forwarded) {",
            ),
        ),
        workload="fault",
    ),
    Hazard(
        name="ReserveLanded",
        prop="Reserved|Isolated",
        # A step reserves its bound past every step in flight at its bound.
        mutations=(
            Mutation(
                rel_path=f"{CONTEXTS}/ops_reserve.rs",
                old="        let upper = upper_through(&self.reqs[request], self.reqs[request].steps.len());",
                new="        let upper = upper_through(&self.reqs[request], 0);",
            ),
        ),
        workload="overlap",
    ),
    Hazard(
        name="DiscardKeeps",
        prop="Released",
        # A request that ends with steps in flight releases what they
        # reserved.
        mutations=(
            Mutation(
                rel_path=f"{CONTEXTS}/ops_basic.rs",
                old="""        let emptied = if running {
            proof {
                lemma_wf_active_bounds(*self, request as int);
            }
            self.release_cells(request)
        } else {
            Vec::new()
        };
        let ghost after_release = *self;""",
                new="""        let emptied: Vec<(usize, usize)> = Vec::new();
        let ghost after_release = *self;""",
            ),
        ),
        workload="discard",
    ),
    Hazard(
        name="ReplaceInFlight",
        prop="Released",
        # A declaration changes only at a step boundary.
        mutations=(
            Mutation(
                rel_path=f"{CONTEXTS}/ops_basic.rs",
                old="""            if self.reqs[r].steps.len() > 0 {
                return Some("replace: steps in flight");
            }""",
                new="""            if false && self.reqs[r].steps.len() > 0 {
                return Some("replace: steps in flight");
            }""",
            ),
        ),
        workload="replace_in_flight",
    ),
    Hazard(
        name="ForwardUnplaced",
        prop="Placement",
        # A step runs only once the pool placed its reservation.
        mutations=(
            Mutation(
                rel_path=f"{CONTEXTS}/ops_forward.rs",
                old="        if !self.reqs[request].steps[i].placed {",
                new="        if false && !self.reqs[request].steps[i].placed {",
            ),
        ),
        workload="unplaced",
    ),
    Hazard(
        name="WithdrawRan",
        prop="Coherent",
        # Only the newest step that has not run is withdrawn.
        mutations=(
            Mutation(
                rel_path=f"{CONTEXTS}/ops_reserve.rs",
                old="        if self.reqs[request].steps[count - 1].forwarded {",
                new="        if false && self.reqs[request].steps[count - 1].forwarded {",
            ),
        ),
        verus=("contexts::ops_reserve", "*Contexts::withdraw"),
    ),
    Hazard(
        name="ShortPlaced",
        prop="Coherent",
        # A reservation the pool cannot place drops the steps it did not
        # place, not the placed ones before them.
        mutations=(
            Mutation(
                rel_path=f"{CONTEXTS}/ops_reserve.rs",
                old="""        let (released, dropped) = trim_request(
            &mut req,
            keep,""",
                new="""        let (released, dropped) = trim_request(
            &mut req,
            0,""",
            ),
        ),
        verus=("contexts::ops_reserve", "*Contexts::short"),
    ),
    Hazard(
        name="ShortReleasesUnplaced",
        prop="ShortReleasesHeld",
        # A shortage releases only the blocks below the lowest watermark of the
        # steps it drops, which the pool holds; the others it drops unreleased.
        mutations=(
            Mutation(
                rel_path=f"{CONTEXTS}/ops_reserve.rs",
                old="""            keep,
            true,""",
                new="""            keep,
            false,""",
            ),
        ),
        verus=("contexts::ops_reserve", "*Contexts::short"),
    ),
    Hazard(
        name="WithdrawReleasesUnplaced",
        prop="WithdrawReleasesHeld",
        # A withdrawal of a reservation the pool has not placed releases only
        # the blocks below the lowest watermark of the unplaced steps, which the
        # pool holds whatever it answers; the others wait for its answer.
        mutations=(
            Mutation(
                rel_path=f"{CONTEXTS}/ops_reserve.rs",
                old="""            count - 1,
            unplaced,""",
                new="""            count - 1,
            false,""",
            ),
        ),
        verus=("contexts::ops_reserve", "*Contexts::withdraw"),
    ),
    Hazard(
        name="CommitReleasesUnplaced",
        prop="CommitReleasesHeld",
        # A commit that lands before the pool answers a later reservation
        # releases only the emptied blocks below the lowest watermark of the
        # unplaced steps, which the pool holds whatever it answers; the others
        # wait for its answer.
        mutations=(
            Mutation(
                rel_path=f"{CONTEXTS}/ops_reserve.rs",
                old="""                k * b >= marks[c]""",
                new="""                false""",
            ),
        ),
        verus=("contexts::ops_reserve", "split_emptied"),
    ),
    Hazard(
        name="DiscardReleasesUnplaced",
        prop="DiscardReleasesHeld",
        # A request that ends while the pool has not answered its newest
        # reservations releases only the blocks below the lowest watermark of
        # the unplaced steps; the others the pool gives up if it answers short
        # and frees with the owner's table otherwise.
        mutations=(
            Mutation(
                rel_path=f"{CONTEXTS}/ops_basic.rs",
                old="""            split_emptied(emptied, &marks, &self.decls, b, Ghost(pre), Ghost(p))""",
                new="""            (emptied, Vec::new())""",
            ),
        ),
        verus=("contexts::ops_basic", "*Contexts::discard"),
    ),
    Hazard(
        name="ForgetRunning",
        prop="Released",
        # Only an ended request's slot is forgotten.
        mutations=(
            Mutation(
                rel_path=f"{CONTEXTS}/ops_basic.rs",
                old="        if request >= self.reqs.len() || !matches!(self.reqs[request].state, RequestState::Done) {",
                new="        if request >= self.reqs.len() || !matches!(self.reqs[request].state, RequestState::Done | RequestState::Running) {",
            ),
        ),
        workload="forget",
    ),
    Hazard(
        name="AheadUnreserved",
        prop="Reserved|Isolated",
        # A step reserves its contexts' `ahead` past its bound.
        mutations=(
            Mutation(
                rel_path=f"{CONTEXTS}/ops_reserve.rs",
                old="            let reach = top + decls[c].ahead;",
                new="            let reach = top;",
            ),
        ),
        workload="ahead",
    ),
    Hazard(
        name="AheadKept",
        prop="Released",
        # A landed step's `ahead` stays reserved only for a step behind it.
        mutations=(
            Mutation(
                rel_path=f"{CONTEXTS}/ops_commit.rs",
                old="        let reserved = kept + rest_bound + if rest_len > 0 { ahead } else { 0 };",
                new="        let reserved = kept + rest_bound + ahead;",
            ),
        ),
        workload="ahead",
    ),
    Hazard(
        name="KeyShort",
        prop="Coherent|Keyed",
        # A key of a context declared `after` covers the tokens past its
        # block.
        mutations=(
            Mutation(
                rel_path=f"{CONTEXTS}/keys.rs",
                old="        let tail = vstd::slice::slice_subrange(s, (k + 1) * b, (k + 1) * b + after);",
                new="        let tail = vstd::slice::slice_subrange(s, (k + 1) * b, (k + 1) * b);",
            ),
        ),
        workload="ahead",
    ),
    Hazard(
        name="KeepFilled",
        prop="Filled",
        # A commit publishes the private blocks the kept positions fill.
        mutations=(
            Mutation(
                rel_path=f"{CONTEXTS}/ops_commit.rs",
                old="                } else if !no_write && (k + 1) * b > n && (k + 1) * b <= kept {",
                new="                } else if false && !no_write && (k + 1) * b > n && (k + 1) * b <= kept {",
            ),
        ),
        workload="commit",
    ),
    Hazard(
        name="PublishNoWrite",
        prop="WriteAround",
        # A request that writes nothing keeps the blocks its commits fill as its own.
        mutations=(
            Mutation(
                rel_path=f"{CONTEXTS}/ops_commit.rs",
                old="                } else if !no_write && (k + 1) * b > n && (k + 1) * b <= kept {",
                new="                } else if (k + 1) * b > n && (k + 1) * b <= kept {",
            ),
        ),
        workload="no_write",
    ),
    Hazard(
        name="Saltless",
        prop="SaltIsolated",
        # A key carries the isolation key of the request that computes the block: the chain
        # starts from the salt's root.
        mutations=(
            Mutation(
                rel_path=f"{CONTEXTS}/keys.rs",
                old="    digest.bytes(salt);\n",
                new="    let _ = salt;\n",
            ),
        ),
        workload="tenants",
    ),
    Hazard(
        name="LoadUncompleted",
        prop="Coherent|Isolated",
        # A block of the host tier counts in a group only once its load completed: admission
        # looks prefixes up in the group's shared blocks alone.
        mutations=(
            # Both lookups of admission: a block's, and the tail's past the block boundary.
            Mutation(
                rel_path=f"{CONTEXTS}/ops_admit.rs",
                old="        let known = self.shared[req.group].contains_key(&x);",
                new="        let known = self.shared[req.group].contains_key(&x) || self.tier.contains_key(&x);",
            ),
            Mutation(
                rel_path=f"{CONTEXTS}/ops_admit.rs",
                old="""            let known = match self.shared[req.group].get(&x) {
                Some(entry) => matches!(entry.form, KeyForm::Tail),
                None => false,
            };""",
                new="""            let known = match self.shared[req.group].get(&x) {
                Some(entry) => matches!(entry.form, KeyForm::Tail),
                None => self.tier.contains_key(&x),
            };""",
            ),
            Mutation(
                rel_path=f"{CONTEXTS}/ops_admit.rs",
                old="                let known = self.shared[group].contains_key(&x);",
                new="                let known = self.shared[group].contains_key(&x) || self.tier.contains_key(&x);",
            ),
        ),
        workload="tier",
    ),
    Hazard(
        name="TierPartial",
        prop="Isolated|Coherent|Retained",
        # Admission starts from the deepest depth every context reaches, the overwritten ones'
        # snapshots included: a host hit on the appended blocks alone restores no state.
        mutations=(
            Mutation(
                rel_path=f"{CONTEXTS}/ops_admit.rs",
                old="            if ok[j] && self.snapshots_reach(r, depth) {",
                new="            if ok[j] {",
            ),
        ),
        workload="tier",
    ),
    Hazard(
        name="ImportStated",
        prop="Snapshotted|Keyed",
        # What a request imports is named by the layer at its commit: the snapshot of the state
        # after the positions that stood is taken at the deepest block boundary they reach,
        # never at a boundary past them (the state after 1,100 tokens named as the one after
        # 1,152).
        mutations=(
            Mutation(
                rel_path=f"{CONTEXTS}/ops_commit.rs",
                old="        let crossed = (kept / b) * b;",
                new="        let crossed = (kept / b) * b + if kept % b == 0 { 0 } else { b };",
            ),
        ),
        verus=("contexts::ops_commit", "*Contexts::commit"),
    ),
    Hazard(
        name="TailHeld",
        prop="Isolated|TailPrivate|Coherent",
        # Admission clones a tail into a private block of the request: the mutation maps the
        # shared tail itself, which the request's next step would write.
        mutations=(
            Mutation(
                rel_path=f"{CONTEXTS}/ops_admit.rs",
                old="            row.set(top, Cell::Own);",
                new="            row.set(top, Cell::Shared(x));",
            ),
        ),
        workload="tail",
    ),
    Hazard(
        name="TailAhead",
        prop="Published",
        # A kept tail holds the committed positions of its block: the mutation keeps the block
        # through the device's progress, positions a step in flight computed and has not
        # landed (ghost: the shipped proof that the tail names committed tokens, its own
        # record's, is rejected).
        mutations=(
            Mutation(
                rel_path=f"{CONTEXTS}/ops_admit.rs",
                old="        let n = self.reqs[request].n;",
                new="        let n = if self.reqs[request].steps.len() > 0 && self.reqs[request].steps[0].forwarded { self.reqs[request].steps[0].committed_pos } else { self.reqs[request].n };",
            ),
        ),
        verus=("contexts::ops_admit", "*Contexts::keep_tail"),
    ),
    Hazard(
        name="WindowLate",
        prop="Windowed",
        # A commit drops the blocks its window passed.
        mutations=(
            Mutation(
                rel_path=f"{CONTEXTS}/ops_commit.rs",
                old="        let passed = w > 0 && w <= kept && (k + 1) * b <= kept - w;",
                new="        let passed = false;",
            ),
        ),
        workload="window",
    ),
)

HARNESS_RS = tlc_drive.KEY_DIGEST_RS + (HERE / "harness.rs").read_text()


def suite_hazards() -> list[tuple[str, str]]:
    """The `(hazard, property pattern)` pairs `suite.sh` lists."""
    text = (HERE / "suite.sh").read_text()
    block = re.search(r'^hazards="\n(.*?)^"', text, re.S | re.M)
    assert block is not None, "no hazards block in suite.sh"
    pairs = []
    for line in block.group(1).splitlines():
        parts = line.split()
        if parts:
            pairs.append((parts[1], parts[2]))
    return pairs


def build(
    tmp: Path,
    mutations: tuple[Any, ...],
    deps_tuple: tuple[Path, Path, Path, Path],
    harness: bool,
) -> tuple[Path, str | None]:
    """Copies the shipped crate to `tmp`, mutates it, and compiles it.

    Compiles the harness too when `harness`. Returns the crate's `lib.rs` and
    `None`, or an error message as the second element on failure.
    """
    src = tmp / "src"
    if harness:
        shared_hazards.copy_core_subset(CORE_ROOTS, src, HARNESS_RS)
    else:
        shared_hazards.copy_core_subset(CORE_ROOTS, src)
    shared_hazards.apply_mutations(src, mutations)

    lib = tmp / "libhlse_core.rlib"
    res = shared_hazards.compile_core_rlib(
        src, lib, deps_tuple, verification=harness
    )
    if res.returncode != 0:
        return src / "lib.rs", f"crate compile failed:\n{res.stderr[-1500:]}"
    if not harness:
        return src / "lib.rs", None

    harness_rs = tmp / "harness.rs"
    harness_rs.write_text(HARNESS_RS)
    res = shared_hazards.compile_core_bin(
        harness_rs, tmp / "harness", lib, deps_tuple
    )
    if res.returncode != 0:
        return src / "lib.rs", f"harness compile failed:\n{res.stderr[-1500:]}"
    return src / "lib.rs", None


def verus(lib_rs: Path, modules: list[str], function: str | None) -> str:
    """Runs Verus on `modules` of the crate at `lib_rs`; returns its output.

    With `function`, verifies that one function of the one module alone.
    """
    args = [
        str(tool_paths.find_verus()),
        "--edition=2024",
        "--crate-type=lib",
        "--triggers-mode",
        "silent",
        "--num-threads",
        os.environ.get("VERUS_THREADS", "16"),
    ]
    if function is None:
        for m in modules:
            args += ["--verify-module", m]
    else:
        args += [
            "--verify-only-module",
            modules[0],
            "--verify-function",
            function,
        ]
    res = subprocess.run(
        [*args, str(lib_rs)],
        capture_output=True,
        text=True,
        env=tool_paths.cargo_env(),
        timeout=1800,
    )
    return f"rc={res.returncode}\n{res.stdout}\n{res.stderr}"


def verus_result(out: str) -> tuple[int, int] | None:
    """`(verified, errors)` of a Verus run that verified, else `None`."""
    m = re.search(r"verification results:: (\d+) verified, (\d+) errors", out)
    return (int(m.group(1)), int(m.group(2))) if m else None


def failures(out: str) -> str:
    """Each located Verus error as `message at file:line`, on one line."""
    found = re.findall(r"^error: (.*)\n\s*--> ([^:\n]+):(\d+)", out, re.M)
    return "; ".join(
        f"{msg} at {Path(f).name}:{line}" for msg, f, line in found
    )


def run_baseline(deps_tuple: tuple[Path, Path, Path, Path]) -> list[str]:
    """Every workload on the shipped crate: no violation."""
    with tempfile.TemporaryDirectory(prefix="ctx-haz-base-") as tmp:
        _, err = build(Path(tmp), (), deps_tuple, harness=True)
        if err:
            return [f"FAIL  rust-baseline context-layer: {err}"]
        res = subprocess.run(
            [str(Path(tmp) / "harness")],
            capture_output=True,
            text=True,
            timeout=120,
        )
    out = (res.stdout + res.stderr).strip()
    if res.returncode == 0 and "VIOLATED" not in out:
        n = out.count("ok    workload")
        return [
            f"ok    rust-baseline context-layer: {n} workloads, every property holds"
        ]
    return [
        f"FAIL  rust-baseline context-layer: rc={res.returncode}\n{out[-2000:]}"
    ]


def run_verus_module(deps_tuple: tuple[Path, Path, Path, Path]) -> str:
    """Verus on every module of the shipped contexts module (its unit tests are `cfg(test)`)."""
    modules = sorted(
        f"contexts::{p.stem}"
        for p in (REPO / CONTEXTS).glob("*.rs")
        if p.stem not in ("mod", "tests")
    )
    with tempfile.TemporaryDirectory(prefix="ctx-haz-verus-") as tmp:
        lib_rs, err = build(Path(tmp), (), deps_tuple, harness=False)
        if err:
            return f"FAIL  rust-baseline context-layer-verus: {err}"
        out = verus(lib_rs, modules, None)
    result = verus_result(out)
    if result is not None and result[1] == 0:
        return (
            f"ok    rust-baseline context-layer-verus: {len(modules)} modules, "
            f"{result[0]} verified, 0 errors"
        )
    shown = (
        f"{result[0]} verified, {result[1]} errors" if result else "no result"
    )
    return (
        f"FAIL  rust-baseline context-layer-verus: {len(modules)} modules, "
        f"{shown}: {failures(out) or out[-800:]}"
    )


def run_verus_function(
    deps_tuple: tuple[Path, Path, Path, Path], module: str, function: str
) -> str:
    """Verus on one shipped function that a Verus hazard mutates."""
    with tempfile.TemporaryDirectory(prefix="ctx-haz-vfn-") as tmp:
        lib_rs, err = build(Path(tmp), (), deps_tuple, harness=False)
        if err:
            return f"FAIL  rust-baseline context-layer-verus({function}): {err}"
        out = verus(lib_rs, [module], function)
    result = verus_result(out)
    if result is not None and result[0] > 0 and result[1] == 0:
        return (
            f"ok    rust-baseline context-layer-verus({function}): "
            f"{result[0]} verified, 0 errors"
        )
    return (
        f"FAIL  rust-baseline context-layer-verus({function}): "
        f"{failures(out) or out[-800:]}"
    )


def run_hazard(
    haz: Hazard, deps_tuple: tuple[Path, Path, Path, Path]
) -> tuple[bool, str]:
    """Mutates the guard of `haz` and shows the stated property breaks."""
    label = f"rust-hazard context-layer {haz.name}"
    pat = re.compile(rf"^(?:{haz.prop})$")
    with tempfile.TemporaryDirectory(prefix=f"ctx-haz-{haz.name}-") as tmp:
        try:
            lib_rs, err = build(
                Path(tmp), haz.mutations, deps_tuple, haz.workload is not None
            )
        except Exception as exc:  # noqa: BLE001 - reported as the hazard's failure
            return False, f"FAIL  {label}: mutation setup error: {exc}"
        if err:
            return False, f"FAIL  {label}: {err}"

        if haz.verus is not None:
            module, function = haz.verus
            out = verus(lib_rs, [module], function)
            result = verus_result(out)
            if result is not None and result[1] > 0:
                return True, (
                    f"ok    {label}: {haz.prop.split('|')[0]} "
                    f"(Verus rejects {function.lstrip('*')}: {failures(out)})"
                )
            return False, (
                f"FAIL  {label}: expected Verus to reject {function}, got "
                f"{result}: {out[-600:]}"
            )

        res = subprocess.run(
            [str(Path(tmp) / "harness"), str(haz.workload)],
            capture_output=True,
            text=True,
            timeout=120,
        )
    out = (res.stdout + res.stderr).strip()
    violated = re.findall(r"^VIOLATED:(\w+): (.*)$", out, re.M)
    matched = [(p, msg) for p, msg in violated if pat.match(p)]
    if res.returncode != 0 and matched:
        prop, msg = matched[0]
        return True, f"ok    {label}: {prop} (runtime: {msg})"
    return False, (
        f"FAIL  {label}: expected a violation of {haz.prop}, got "
        f"rc={res.returncode}, {[p for p, _ in violated]}: {out[-800:]}"
    )


def check_engine_sibling() -> tuple[bool, str]:
    name, guards = ENGINE_SIBLING
    for rel, snippet in guards:
        path = REPO / rel
        if not path.is_file():
            return False, f"FAIL  engine-guard context-layer {name}: no {rel}"
        count = path.read_text().count(snippet)
        if count != 1:
            return False, (
                f"FAIL  engine-guard context-layer {name}: {count} occurrences of "
                f"the state-frame settle in {rel}: {snippet.strip()[:60]!r}"
            )
    files = sorted({rel for rel, _ in guards})
    return True, (
        f"ok    engine-guard context-layer {name}: the state-frame settle of "
        f"{', '.join(files)} verified verbatim"
    )


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Rust-side hazards of Contexts: baseline and every suite hazard."
    )
    ap.add_argument("names", nargs="*", help="hazards (default: all)")
    ap.add_argument("--deps-dir", type=Path, default=None)
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()

    # Every hazard of the suite, with the property it states, has a mutation (a hazard the
    # suite searches in several configurations is listed once per configuration).
    listed = set(suite_hazards())
    ours = {(h.name, h.prop) for h in HAZARDS}
    if listed != ours:
        print(
            "FAIL  rust-hazards context-layer: suite.sh lists "
            f"{sorted(set(listed) ^ set(ours))} differently"
        )
        return 1
    hazards = [h for h in HAZARDS if not args.names or h.name in args.names]

    deps_tuple = shared_hazards.find_compatible_verus_deps(args.deps_dir)
    all_ok = True

    ok, msg = check_engine_sibling()
    print(msg, flush=True)
    all_ok &= ok

    verus_fns = sorted({h.verus for h in hazards if h.verus is not None})
    with concurrent.futures.ThreadPoolExecutor(
        max_workers=args.workers
    ) as pool:
        base = pool.submit(run_baseline, deps_tuple)
        module = pool.submit(run_verus_module, deps_tuple)
        fns = [
            pool.submit(run_verus_function, deps_tuple, m, f)
            for m, f in verus_fns
        ]
        futs = [pool.submit(run_hazard, h, deps_tuple) for h in hazards]

        for line in base.result():
            print(line, flush=True)
            all_ok &= line.startswith("ok")
        for fut in [module, *fns]:
            line = fut.result()
            print(line, flush=True)
            all_ok &= line.startswith("ok")
        for fut in futs:
            ok, msg = fut.result()
            print(msg, flush=True)
            all_ok &= ok
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
