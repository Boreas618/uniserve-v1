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

Compiles an isolated `evoserve_core` crate (`collections`, `machine`, `key`,
`sha256`, `contexts`) with `rustc` against cached `vstd`/`verus_builtin`
artifacts.

Usage:
    rust_hazards.py [NAME ...] [--deps-dir DIR] [--workers N]
"""

from __future__ import annotations

import argparse
import concurrent.futures
import dataclasses
import importlib.util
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


def _load_module(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


# The shared helpers import `tool_paths` by name from their own directory.
sys.path.insert(0, str(VERIF_DIR))
tool_paths = _load_module("_ctx_haz_tool_paths", VERIF_DIR / "tool_paths.py")
shared_hazards = _load_module("_ctx_haz_shared", VERIF_DIR / "rust_hazards.py")
tlc_drive = _load_module("_ctx_haz_tlc_drive", HERE / "tlc_drive.py")

Mutation = shared_hazards.Mutation
CONTEXTS = "core/src/contexts"
# The machine the hazards change (`shared_hazards.copy_core_subset`).
CORE_ROOTS = ("contexts",)

# The device-side sibling of `KeepLive`: the fused commit operator names, for
# a row of a step of a stride above one, the step token after the row's last
# standing token (`at = first + last`) as the one whose state pages its live
# state is copied from, and the runner copies the recurrent states' pages by
# those indices into the rows' live pages.
ENGINE_SIBLING = (
    "KeepLive",
    (
        (
            "packages/kernels/builtin-kernels/kernels/sequence/commit/commit.py",
            """            at = first + last
            chosen = tl.load(tokens + logits + last)""",
        ),
        (
            "packages/kernels/builtin-kernels/kernels/sequence/commit/commit.py",
            """            if count > 1:
                # The state after the last standing token is the live state
                # the slot continues from: a step of several tokens keeps the
                # state after each in a page of its own.
                tl.store(state_from + row, at.to(tl.int32))""",
        ),
        (
            "backends/engine/src/runner/step/execute.rs",
            """                copy_pages(state, (live, &token_pages), &state_from)?;""",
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
                old="            if k != idx && !matches!(row[k], Cell::Empty) {",
                new="            if false && k != idx && !matches!(row[k], Cell::Empty) {",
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
                rel_path=f"{CONTEXTS}/ops_basic.rs",
                old="        if self.group_holds(g, &digest) {",
                new="        if false && self.group_holds(g, &digest) {",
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
                old="            let passed = w > 0 && w <= kept && (k + 1) * b <= kept - w;",
                new="            let passed = w > 0 && w <= kept + 1 && (k + 1) * b <= kept + 1 - w;",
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
                rel_path=f"{CONTEXTS}/ops_fault_move.rs",
                old="                if overwritten && self.reqs[r].steps[0].forwarded {",
                new="                if false && overwritten && self.reqs[r].steps[0].forwarded {",
            ),
        ),
        verus=("contexts::ops_fault_move", "*Contexts::fault"),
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
                rel_path=f"{CONTEXTS}/ops_fault_move.rs",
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
                rel_path=f"{CONTEXTS}/ops_fault_move.rs",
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
                old="""        let released = self.release_cells(request);

        // The request ends; none of its steps commits.""",
                new="""        let released: Vec<(usize, usize)> = Vec::new();

        // The request ends; none of its steps commits.""",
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
                proof {
                    assert(old(self).reqs@[r as int].steps@.len() > 0);
                }""",
                new="""            if false && self.reqs[r].steps.len() > 0 {
                proof {
                    assert(old(self).reqs@[r as int].steps@.len() > 0);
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
                old="                    } else if !no_write && (k + 1) * b > n && (k + 1) * b <= kept {",
                new="                    } else if false && !no_write && (k + 1) * b > n && (k + 1) * b <= kept {",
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
                old="                    } else if !no_write && (k + 1) * b > n && (k + 1) * b <= kept {",
                new="                    } else if (k + 1) * b > n && (k + 1) * b <= kept {",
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
                count=2,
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
                old="                self.narrow_overwritten(r, c, depths, &mut ok);",
                new="                let _ = depths;",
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
                old="            let passed = w > 0 && w <= kept && (k + 1) * b <= kept - w;",
                new="            let passed = false;",
            ),
        ),
        workload="window",
    ),
)

HARNESS_RS = (
    tlc_drive.KEY_DIGEST_RS
    + r"""
use std::collections::{BTreeMap, BTreeSet};

use evoserve_core::contexts::{
    BlockKey, Cell, ContextDecl, Contexts, Input, KeyForm, Kind, Output, Request, RequestState, Token,
};
use evoserve_core::key::{Digest, Key, page_key};
use evoserve_core::machine::{Machine, drain};

const A: Token = 1;
const B: Token = 2;

/// The properties of `ContextSafety.tla` the executable state of `Contexts` and its outputs
/// show (contents and `ever` are ghost: Verus proves those). Each violation is named after
/// the property it breaks.
/// The properties of the context layer's state a run breaks. `salts` names the isolation key
/// each slot's request arrived with (empty when it named none).
fn state_violations(m: &Contexts, salts: &BTreeMap<usize, Vec<u8>>, pubs: &BTreeSet<Key>) -> Vec<(&'static str, String)> {
    let mut v: Vec<(&'static str, String)> = Vec::new();
    let b = m.block_size();
    let ver = m.version();
    let known: Vec<BTreeSet<Key>> =
        (0..m.groups()).map(|g| m.shared_blocks(g).into_iter().map(|(d, _)| d).collect()).collect();

    let tails: Vec<BTreeSet<Key>> = (0..m.groups())
        .map(|g| m.shared_blocks(g).into_iter().filter(|(_, e)| e.form == KeyForm::Tail).map(|(d, _)| d).collect())
        .collect();

    for (r, q) in m.requests().iter().enumerate() {
        // C5 Isolated: a shared block a request holds is one its group knows. C18 TailPrivate:
        // none is a tail, which a request only ever holds as its private copy.
        for (c, row) in q.tab.iter().enumerate() {
            for (k, cell) in row.iter().enumerate() {
                if let Cell::Shared(d) = cell {
                    if !known[q.group].contains(d) {
                        v.push(("Isolated", format!("request {r} ({c}, {k}) holds {} its group lacks", d.hex())));
                    }
                    if tails[q.group].contains(d) {
                        v.push(("TailPrivate", format!("request {r} ({c}, {k}) holds the tail {}", d.hex())));
                    }
                }
            }
        }

        // C12 Released: a request that is not running holds no step and no private position.
        if q.state != RequestState::Running {
            if !q.steps.is_empty() {
                v.push(("Released", format!("request {r} is {:?} with {} steps in flight", q.state, q.steps.len())));
            }
            if q.tab.iter().flatten().any(|cell| *cell == Cell::Own) {
                v.push(("Released", format!("request {r} is {:?} with private positions", q.state)));
            }
            continue;
        }

        let n = q.n;
        let upper = n + q.steps.iter().map(|s| s.bound).sum::<usize>();
        let salt: &[u8] = salts.get(&r).map(|s| s.as_slice()).unwrap_or(&[]);

        // C6 Placement: a step that ran was placed.
        for (j, s) in q.steps.iter().enumerate() {
            if s.forwarded && !s.placed {
                v.push(("Placement", format!("request {r} step {j} ran unplaced")));
            }
        }

        // C1 Coherent: the device's record extends the request's, its progress is at least
        // the committed positions, and every position through it lies within that record.
        let dev = m.dev_rec(r).unwrap_or_default();
        let dn = m.dev_n(r);
        if dn < n || dev.len() < q.rec.len() || dev[..q.rec.len()] != q.rec[..] {
            v.push(("Coherent", format!("request {r}: device progress {dn} over {dev:?}, committed {n} over {:?}", q.rec)));
        }

        for (c, decl) in m.decls().iter().enumerate() {
            let w = decl.window;
            if decl.kind == Kind::Overwrite {
                if !q.live[c] || dn > dev.len() {
                    v.push(("Coherent", format!("request {r} context {c} lost its overwritten value")));
                }
                // C20 OneSnapshot: the request holds at most one snapshot of the context.
                let held = q.tab[c].iter().filter(|cell| matches!(cell, Cell::Shared(_))).count();
                if held > 1 {
                    v.push(("OneSnapshot", format!("request {r} context {c} holds {held} snapshots")));
                }
                continue;
            }

            // C15 SaltIsolated: a shared block the request holds is named under its own salt:
            // the digest of its own key for the block over its record.
            for (k, cell) in q.tab[c].iter().enumerate() {
                if let Cell::Shared(d) = cell {
                    let own_key = (k + 1) * b + decl.after <= q.rec.len()
                        && *d == block_digest(ver, c, decl.by_content, decl.after, salt, &q.rec, k, b);
                    if !own_key {
                        v.push(("SaltIsolated", format!("request {r} ({c}, {k}) holds {}, not named under its salt", d.hex())));
                    }
                }
            }

            let reach = upper + if q.steps.is_empty() { 0 } else { decl.ahead };
            for (k, cell) in q.tab[c].iter().enumerate() {
                let own = *cell == Cell::Own;
                // C9 Reserved (a conjunct of C5 Isolated): the positions past the committed
                // ones through the steps' bounds and the context's `ahead` are private.
                if k * b < reach && (k + 1) * b > n && !own {
                    let msg = format!("request {r} ({c}, {k}) unreserved below {reach}");
                    v.push(("Reserved", msg.clone()));
                    v.push(("Isolated", msg));
                }
                // C12 Released: a private position lies in the reservation.
                if own && k * b >= reach {
                    v.push(("Released", format!("request {r} ({c}, {k}) private past its reservation {reach}")));
                }
                // C13 Filled: a private block of a request that writes lies within its committed
                // positions only as a duplicate a commit handed the pool under its key.
                if own && !q.no_write && (k + 1) * b <= n {
                    let published = (k + 1) * b + decl.after <= q.rec.len()
                        && pubs.contains(&block_digest(ver, c, decl.by_content, decl.after, salt, &q.rec, k, b));
                    if !published {
                        v.push(("Filled", format!("request {r} ({c}, {k}) private and filled by {n}, its key unpublished")));
                    }
                }
                // C14 Windowed: no block the window passed is held.
                if *cell != Cell::Empty && w > 0 && (k + 1) * b + w <= n {
                    v.push(("Windowed", format!("request {r} ({c}, {k}) held past window {w} at {n}")));
                }
            }

            // C2 Retained: every committed position the window reads is mapped, in a private
            // block or a shared block its group knows.
            for i in 0..n {
                if w > 0 && i + w < n {
                    continue;
                }
                match q.tab[c][i / b] {
                    Cell::Empty => v.push(("Retained", format!("request {r} context {c} lost position {i}"))),
                    Cell::Shared(d) if !known[q.group].contains(&d) => {
                        v.push(("Retained", format!("request {r} context {c} position {i} in {} its group lacks", d.hex())))
                    }
                    _ => {}
                }
            }

            // C1 Coherent: a mapped position through the device's progress lies within its
            // record (with `after`, through the token past it), and a shared block it maps is
            // the block its group knows under the digest of the request's own key for it.
            for i in 0..dn {
                let cell = q.tab[c][i / b];
                if (w > 0 && i + w < n) || cell == Cell::Empty {
                    continue;
                }
                if i + 1 + decl.after > dev.len() {
                    v.push(("Coherent", format!("request {r} context {c} position {i} past its record {dev:?}")));
                    continue;
                }
                if let Cell::Shared(d) = cell {
                    let k = i / b;
                    let own_key = (k + 1) * b + decl.after <= dev.len()
                        && d == block_digest(ver, c, decl.by_content, decl.after, salt, &dev, k, b);
                    if !known[q.group].contains(&d) || !own_key {
                        v.push(("Coherent", format!("request {r} context {c} position {i} maps {}, not its own key's block", d.hex())));
                    }
                }
            }
        }
    }

    // `Contexts::check`, its finding named by the property it tags.
    if let Err(e) = m.check() {
        let props: &[&'static str] = if e.contains("(C2)") {
            &["Retained"]
        } else if e.contains("(C5)") {
            &["Isolated"]
        } else if e.contains("(C6)") {
            &["Placement"]
        } else if e.contains("(C9)") {
            &["Reserved", "Isolated"]
        } else if e.contains("(C12)") {
            &["Released"]
        } else if e.contains("(C13)") {
            &["Filled"]
        } else if e.contains("(C14)") {
            &["Windowed"]
        } else {
            &["Check"]
        };
        for p in props {
            v.push((*p, format!("check: {e}")));
        }
    }
    v
}

fn ran(steps: &[evoserve_core::contexts::Step]) -> usize {
    steps.iter().take_while(|s| s.forwarded).count()
}

/// The action properties over one input: C6 (a step runs only once placed), C7
/// HandoffKeeps, C8 FaultKeeps, C11 Recorded and C17 WriteAround.
fn transition_violations(pre: &[Request], m: &Contexts, outs: &[Output], fault: bool) -> Vec<(&'static str, String)> {
    let mut v: Vec<(&'static str, String)> = Vec::new();
    let post = m.requests();
    let has_ow = m.decls().iter().any(|d| d.kind == Kind::Overwrite);
    let recovered = outs.iter().any(|o| matches!(o, Output::FaultRecovered { .. }));

    for o in outs {
        if let Output::Forwarded { request } = o {
            let p = &pre[*request];
            let i = ran(&p.steps);
            if i >= p.steps.len() || !p.steps[i].placed {
                v.push(("Placement", format!("request {request} ran step {i}, which the pool had not placed")));
            }
        }
        // C17 WriteAround: a commit of a request that writes nothing publishes nothing.
        if let Output::Committed { request, published, .. } = o {
            if pre.get(*request).is_some_and(|p| p.no_write) && !published.is_empty() {
                v.push(("WriteAround", format!("request {request} writes nothing and published {} blocks", published.len())));
            }
        }
    }
    for (r, p) in pre.iter().enumerate() {
        let Some(q) = post.get(r) else { continue };
        let kept = q.state == RequestState::Running && q.n == p.n;
        if q.group != p.group && p.state == RequestState::Running && !kept {
            v.push(("HandoffKeeps", format!("request {r} moved to group {} as {:?} at {}, from {}", q.group, q.state, q.n, p.n)));
        }
        if fault && recovered && p.state == RequestState::Running && (ran(&p.steps) == 0 || !has_ow) && !kept {
            v.push(("FaultKeeps", format!("request {r} lost a step and is {:?} at {}, from {}", q.state, q.n, p.n)));
        }
        if p.state != RequestState::Free && q.state != RequestState::Free && !q.rec.starts_with(&p.rec) {
            v.push(("Recorded", format!("request {r} record {:?} does not extend {:?}", q.rec, p.rec)));
        }
    }
    v
}

/// One workload: the machine, the inputs taken so far and the first violation of each
/// property, in the order they occurred.
struct Run {
    name: &'static str,
    m: Contexts,
    step: usize,
    seen: BTreeMap<&'static str, String>,
    order: Vec<&'static str>,
    /// The isolation key of the request in each slot.
    salts: BTreeMap<usize, Vec<u8>>,
    /// The digest of every key a commit or a kept tail handed the pool (`Contexts.tla` `pubs`).
    pubs: BTreeSet<Key>,
}

impl Run {
    /// Blocks of 2 positions, records of at most 6 tokens, steps of at most 2 positions, 2
    /// steps in flight.
    fn new(name: &'static str, decls: Vec<ContextDecl>, groups: usize) -> Self {
        Self {
            name,
            m: Contexts::new(2, 6, 2, 2, decls, groups),
            step: 0,
            seen: BTreeMap::new(),
            order: Vec::new(),
            salts: BTreeMap::new(),
            pubs: BTreeSet::new(),
        }
    }

    fn take(&mut self, input: Input) -> Vec<Output> {
        self.step += 1;
        let shown = format!("{input:?}");
        let pre: Vec<Request> = self.m.requests().to_vec();
        let fault = matches!(input, Input::Fault { .. });
        self.m.take(input);
        let outs = drain(&mut self.m);
        let mut found = transition_violations(&pre, &self.m, &outs, fault);
        for o in &outs {
            if let Output::Committed { published, .. } | Output::TailKept { published, .. } = o {
                self.pubs.extend(published.iter().map(|(_, _, key)| key.digest));
            }
        }
        found.extend(state_violations(&self.m, &self.salts, &self.pubs));
        for (prop, msg) in found {
            if !self.seen.contains_key(prop) {
                self.seen.insert(prop, format!("{} step {} {shown}: {msg}", self.name, self.step));
                self.order.push(prop);
            }
        }
        outs
    }

    fn add(&mut self, home: usize, prompt: &[Token]) -> usize {
        self.add_salted(home, prompt, b"")
    }

    /// Adds a request that writes nothing to the prefix cache.
    fn add_no_write(&mut self, home: usize, prompt: &[Token]) -> usize {
        let outs = self.take(Input::AddRequest { home, prompt: prompt.to_vec(), inputs: Vec::new(), salt: Vec::new(), skip_reading_prefix_cache: false, no_write: true });
        match outs.first() {
            Some(Output::Added { request }) => {
                self.salts.insert(*request, Vec::new());
                *request
            }
            other => panic!("{}: adding a request gave {other:?}", self.name),
        }
    }

    /// Adds a request of isolation key `salt`.
    fn add_salted(&mut self, home: usize, prompt: &[Token], salt: &[u8]) -> usize {
        let outs = self.take(Input::AddRequest { home, prompt: prompt.to_vec(), inputs: Vec::new(), salt: salt.to_vec(), skip_reading_prefix_cache: false, no_write: false });
        match outs.first() {
            Some(Output::Added { request }) => {
                self.salts.insert(*request, salt.to_vec());
                *request
            }
            other => panic!("{}: adding a request gave {other:?}", self.name),
        }
    }

    fn admit(&mut self, request: usize) -> Vec<Output> {
        self.take(Input::Admit { request })
    }

    /// Picks a step and returns the `top` it asks the pool to place.
    fn pick(&mut self, request: usize, bound: usize) -> Option<usize> {
        let outs = self.take(Input::Pick { request, bound });
        outs.iter().find_map(|o| match o {
            Output::Picked { top, .. } => Some(*top),
            _ => None,
        })
    }

    fn placed(&mut self, request: usize, through: usize) {
        self.take(Input::Placed { request, through });
    }

    fn forward(&mut self, request: usize, tokens: &[Token]) {
        self.take(Input::Forward { request, tokens: tokens.to_vec() });
    }

    fn commit(&mut self, request: usize, snapshots: &[usize]) -> Vec<Output> {
        self.take(Input::Commit { request, snapshots: snapshots.to_vec() })
    }

    /// A whole step: reserve `bound` positions, place them, run with the device reporting
    /// `tokens` past its record, and land with `snapshots`.
    fn step(&mut self, request: usize, bound: usize, tokens: &[Token], snapshots: &[usize]) -> Vec<Output> {
        if let Some(top) = self.pick(request, bound) {
            self.placed(request, top);
        }
        self.forward(request, tokens);
        self.commit(request, snapshots)
    }
}

/// The keys a commit published.
fn published(outs: &[Output]) -> Vec<BlockKey> {
    outs.iter()
        .flat_map(|o| match o {
            Output::Committed { published, .. } => published.iter().map(|(_, _, k)| k.clone()).collect(),
            _ => Vec::new(),
        })
        .collect()
}

fn kv() -> ContextDecl {
    ContextDecl::new("kv", Kind::Append, 0, false)
}

fn gdn() -> ContextDecl {
    ContextDecl::new("gdn", Kind::Overwrite, 0, false)
}

// ---------------------------------------------------------------------------
// The workloads, each for the rule of the hazards that name it
// ---------------------------------------------------------------------------

/// Two steps of a prefix-keyed context: the first commits the prompt's first block (filling
/// and publishing it), the second a block of its own tokens.
fn commit() -> Run {
    let mut run = Run::new("commit", vec![kv()], 1);
    let r = run.add(0, &[A, B, A]);
    run.admit(r);
    run.step(r, 2, &[], &[]);
    run.step(r, 2, &[B, A], &[]);
    run
}

/// A request that writes nothing runs to its length with the hybrid declaration: its steps fill
/// blocks and cross boundaries, and it lists no snapshot.
fn no_write() -> Run {
    let mut run = Run::new("no_write", vec![kv(), gdn()], 1);
    let r = run.add_no_write(0, &[A, B, A]);
    run.admit(r);
    run.step(r, 2, &[], &[]);
    run.step(r, 2, &[B, A], &[]);
    run.step(r, 2, &[B], &[]);
    run
}

/// The pool names the block a running request holds as a victim.
fn reclaim() -> Run {
    let mut run = Run::new("reclaim", vec![kv()], 1);
    let r = run.add(0, &[A, B, A]);
    run.admit(r);
    let outs = run.step(r, 2, &[], &[]);
    if let Some(key) = published(&outs).first() {
        run.take(Input::Learned { group: 0, block: 7, key: key.clone() });
        run.take(Input::Reclaim { block: 7 });
    }
    run
}

/// A window of one position over blocks of two: the first commit (2 positions) still reads
/// position 1; the second (4 positions) passes block 0.
fn window() -> Run {
    let mut run = Run::new("window", vec![ContextDecl::new("swa", Kind::Append, 1, false)], 1);
    let r = run.add(0, &[A, B, A, B]);
    run.admit(r);
    run.step(r, 2, &[], &[]);
    run.step(r, 2, &[A], &[]);
    run
}

/// A hybrid request publishes its first block and its snapshot there and is preempted; the
/// block is reclaimed, the snapshot stays; a request of the same first block is admitted:
/// the appended context reaches no block, so it starts at 0.
fn hybrid_start() -> Run {
    let mut run = Run::new("hybrid_start", vec![kv(), gdn()], 1);
    let r0 = run.add(0, &[A, B, A]);
    let r1 = run.add(0, &[A, B, B]);
    run.admit(r0);
    let outs = run.step(r0, 2, &[], &[1]);
    run.take(Input::Preempt { request: r0 });
    if let Some(key) = published(&outs).into_iter().find(|k| k.form == KeyForm::Prefix) {
        run.take(Input::Learned { group: 0, block: 7, key });
        run.take(Input::Reclaim { block: 7 });
    }
    run.admit(r1);
    run
}

/// A request publishes its first block, the declaration changes, and it is admitted again
/// under the new version.
fn replace() -> Run {
    let mut run = Run::new("replace", vec![kv()], 1);
    let r = run.add(0, &[A, B, A]);
    run.admit(r);
    run.step(r, 2, &[], &[]);
    run.take(Input::Replace { decls: None });
    run.admit(r);
    run
}

/// The declaration changes while a request has a step in flight.
fn replace_in_flight() -> Run {
    let mut run = Run::new("replace_in_flight", vec![kv()], 1);
    let r = run.add(0, &[A, B, A]);
    run.admit(r);
    run.pick(r, 2);
    run.take(Input::Replace { decls: None });
    run
}

/// A request with a step in flight that has not run is named a victim, then admitted again.
fn preempt() -> Run {
    let mut run = Run::new("preempt", vec![kv()], 1);
    let r = run.add(0, &[A, B, A]);
    run.admit(r);
    run.pick(r, 2);
    run.take(Input::Preempt { request: r });
    run.admit(r);
    run
}

/// A hybrid request with committed positions and a snapshot changes groups.
fn move_group() -> Run {
    let mut run = Run::new("move", vec![kv(), gdn()], 2);
    let r = run.add(0, &[A, B, A]);
    run.admit(r);
    run.step(r, 2, &[], &[1]);
    run.take(Input::MoveGroup { request: r, group: 1 });
    run
}

/// A request with committed positions loses a placed step that has not run.
/// A hybrid request computes its prompt in two steps, each crossing a block boundary: the
/// second commit's snapshot takes the place of the first's.
fn snapshots() -> Run {
    let mut run = Run::new("snapshots", vec![kv(), gdn()], 1);
    let r = run.add(0, &[A, B, A, B, A]);
    run.admit(r);
    run.step(r, 2, &[], &[1]);
    run.step(r, 2, &[], &[1]);
    run
}

fn fault() -> Run {
    let mut run = Run::new("fault", vec![kv()], 1);
    let r = run.add(0, &[A, B, A]);
    run.admit(r);
    run.step(r, 2, &[], &[]);
    if let Some(top) = run.pick(r, 1) {
        run.placed(r, top);
    }
    run.take(Input::Fault { group: 0 });
    run
}

/// Two steps in flight: the second reserves past the first's bound.
fn overlap() -> Run {
    let mut run = Run::new("overlap", vec![kv()], 1);
    let r = run.add(0, &[A, B, A, B, A]);
    run.admit(r);
    run.pick(r, 2);
    run.pick(r, 2);
    run
}

/// A request ends with a step in flight.
fn discard() -> Run {
    let mut run = Run::new("discard", vec![kv()], 1);
    let r = run.add(0, &[A, B, A]);
    run.admit(r);
    run.pick(r, 2);
    run.take(Input::Discard { request: r });
    run
}

/// The device reports a step the pool has not placed.
fn unplaced() -> Run {
    let mut run = Run::new("unplaced", vec![kv()], 1);
    let r = run.add(0, &[A, B, A]);
    run.admit(r);
    run.pick(r, 2);
    run.forward(r, &[]);
    run
}

/// The slot of a running request with a step in flight is forgotten.
fn forget() -> Run {
    let mut run = Run::new("forget", vec![kv()], 1);
    let r = run.add(0, &[A, B, A]);
    run.admit(r);
    run.pick(r, 2);
    run.take(Input::Forget { request: r });
    run
}

/// A multi-token prediction context (`ahead(1)`, `after(1)`): a step of 2 positions reserves
/// the drafter's chain at position 2 (block 1) and lands alone, publishing block 0 under the
/// key that covers the token after it.
fn ahead() -> Run {
    let mtp = ContextDecl::new("mtp", Kind::Append, 0, false).ahead(1).after(1);
    let mut run = Run::new("ahead", vec![mtp], 1);
    let r = run.add(0, &[A, B, A]);
    run.admit(r);
    run.step(r, 2, &[], &[]);
    run
}

/// Two clients send prompts of the same first block under different salts: the first
/// publishes it, the second is admitted.
fn tenants() -> Run {
    let mut run = Run::new("tenants", vec![kv()], 1);
    let r0 = run.add_salted(0, &[A, B, A], b"tenant-a");
    let r1 = run.add_salted(0, &[A, B, B], b"tenant-b");
    run.admit(r0);
    run.step(r0, 2, &[], &[]);
    run.admit(r1);
    run
}

/// A hybrid request publishes its first block and the snapshot there and ends; the pool names
/// both, demotes the block to the host tier and reclaims the snapshot, which its tier holds as
/// another scheduler stored it (`TierLearned`). A request of the same first block is admitted
/// before any load, and another once only the appended block was loaded back: neither reaches
/// depth 2 in the group for every context, so both start at 0.
fn tier() -> Run {
    let mut run = Run::new("tier", vec![kv(), gdn()], 1);
    let r0 = run.add(0, &[A, B, A]);
    let r1 = run.add(0, &[A, B, B]);
    let r2 = run.add(0, &[A, B, B]);
    run.admit(r0);
    let outs = run.step(r0, 2, &[], &[1]);
    let keys = published(&outs);
    for (i, key) in keys.iter().enumerate() {
        run.take(Input::Learned { group: 0, block: 7 + i, key: key.clone() });
    }
    run.take(Input::Discard { request: r0 });
    for (i, key) in keys.iter().enumerate() {
        if key.form == KeyForm::Prefix {
            run.take(Input::Demote { block: 7 + i });
        } else {
            run.take(Input::Reclaim { block: 7 + i });
            run.take(Input::TierLearned { key: key.clone() });
        }
    }
    run.admit(r1);
    if let Some(key) = keys.iter().find(|k| k.form == KeyForm::Prefix) {
        run.take(Input::Load { group: 0, block: 20, digest: key.digest });
    }
    run.admit(r2);
    run
}

/// P/D disaggregation: a hybrid request imports its whole prompt, which another host computed,
/// as one step past the step bound; the step lands with the token that host sampled, publishing
/// the block and the snapshot it filled; a request of the same first block maps both.
fn import() -> Run {
    let mut run = Run::new("import", vec![kv(), gdn()], 1);
    let r0 = run.add(0, &[A, B, A]);
    let r1 = run.add(0, &[A, B, B]);
    run.admit(r0);
    let outs = run.take(Input::Import { request: r0, through: 3 });
    let top = outs.iter().find_map(|o| match o {
        Output::Picked { top, .. } => Some(*top),
        _ => None,
    });
    if let Some(top) = top {
        run.placed(r0, top);
    }
    run.forward(r0, &[B]);
    run.commit(r0, &[1]);
    run.admit(r1);
    run
}

/// A request with a full attention and a sliding-window context commits three positions and
/// keeps its partial last block as a tail of each, then ends; a request of the same tokens is
/// admitted past the full block into a private copy of the tails and decodes on.
fn tail() -> Run {
    let swa = ContextDecl::new("swa", Kind::Append, 2, false);
    let mut run = Run::new("tail", vec![kv(), swa], 1);
    let r0 = run.add(0, &[A, B, A]);
    run.admit(r0);
    run.step(r0, 2, &[], &[]);
    run.step(r0, 1, &[B], &[]);
    run.take(Input::KeepTail { request: r0 });
    run.take(Input::Discard { request: r0 });
    let r1 = run.add(0, &[A, B, A, B]);
    run.admit(r1);
    run.step(r1, 1, &[A], &[]);
    run
}

fn main() {
    let workloads: Vec<(&str, fn() -> Run)> = vec![
        ("commit", commit),
        ("no_write", no_write),
        ("reclaim", reclaim),
        ("window", window),
        ("hybrid_start", hybrid_start),
        ("snapshots", snapshots),
        ("replace", replace),
        ("replace_in_flight", replace_in_flight),
        ("preempt", preempt),
        ("move", move_group),
        ("fault", fault),
        ("overlap", overlap),
        ("discard", discard),
        ("unplaced", unplaced),
        ("forget", forget),
        ("ahead", ahead),
        ("tenants", tenants),
        ("tier", tier),
        ("import", import),
        ("tail", tail),
    ];
    let wanted: Vec<String> = std::env::args().skip(1).collect();
    for w in &wanted {
        assert!(workloads.iter().any(|(n, _)| n == w), "unknown workload {w}");
    }

    let mut violated = false;
    for (name, f) in &workloads {
        if !wanted.is_empty() && !wanted.iter().any(|w| w == name) {
            continue;
        }
        let run = f();
        if run.order.is_empty() {
            println!("ok    workload {name}: {} inputs, every property holds", run.step);
        }
        for prop in &run.order {
            println!("VIOLATED:{prop}: {}", run.seen[prop]);
            violated = true;
        }
    }
    std::process::exit(if violated { 1 } else { 0 });
}
"""
)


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


def rustc(args: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [tool_paths.find_rustc(), *args], capture_output=True, text=True
    )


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
    shared_hazards.copy_core_subset(CORE_ROOTS, src)
    shared_hazards.apply_mutations(src, mutations)

    lib = tmp / "libevoserve_core.rlib"
    res = subprocess.run(
        tlc_drive.rustc_lib(src / "lib.rs", lib, deps_tuple),
        capture_output=True,
        text=True,
    )
    if res.returncode != 0:
        return src / "lib.rs", f"crate compile failed:\n{res.stderr[-1500:]}"
    if not harness:
        return src / "lib.rs", None

    (tmp / "harness.rs").write_text(HARNESS_RS)
    res = rustc(
        [
            "--edition=2024",
            "-C",
            "panic=abort",
            "--crate-type=bin",
            "-Awarnings",
            "-L",
            f"dependency={deps_tuple[0]}",
            "-L",
            f"dependency={tmp}",
            "--extern",
            f"evoserve_core={lib}",
            str(tmp / "harness.rs"),
            "-o",
            str(tmp / "harness"),
        ]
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
