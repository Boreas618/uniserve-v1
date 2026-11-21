#!/usr/bin/env python3
# ruff: noqa: E501
"""Rust-side hazard verification runner for `Contexts` (`core/src/contexts/`).

Covers the unmutated baseline (all 8 properties C1-C8 hold) PLUS ALL 11 hazards
listed in `tools/verification/context-layer/scripts/suite.sh`:

  10 direct `Contexts` runtime exec-guard hazards (surgical verbatim 1-guard
  mutations in a temp copy of shipped `core/src/contexts/`, compiled
  with `rustc --edition=2024 -C panic=abort`):
    1.  `CommitAll`     -> `Coherent`                     (C1)
    3.  `SnapshotDraft` -> `Snapshotted`                  (C4)
    4.  `ReclaimHeld`   -> `Retained|Isolated|Coherent`   (C2/C5/C1)
    5.  `WindowEarly`   -> `Retained`                     (C2)
    6.  `MapDeepest`    -> `Coherent`                     (C1)
    7.  `FaultKeep`     -> `Coherent`                     (C1)
    8.  `Versionless`   -> `Keyed|Coherent`               (C3/C1)
    9.  `PreemptStep`   -> `Isolated|Coherent`            (C5/C1)
    10. `MoveAppended`  -> `HandoffKeeps`                 (C7)
    11. `FaultReleases` -> `FaultKeeps`                   (C8)

  1 ghost-content + runner-speculation guard hazard (`KeepLive` -> `Coherent`, C1):
    2.  `KeepLive`      -> `Coherent`                     (C1)
        In `core/src/contexts/`, `Block.val` is ghost-tracked by Verus
        and rolled back to `m` via `self.commit_write_live(r, m, &r2);` in
        `commit_install_running`; the corresponding device-side settle copy lives
        in `backends/engine/src/runner/step/speculation.rs`. For `KeepLive`, this
        runner:
          a. Verifies the exact engine runner guard exists verbatim (`count == 1`)
             in `backends/engine/src/runner/step/speculation.rs`;
          b. Mutates `self.commit_write_live(r, m, &r2);` (`count == 1`) in a
             temp copy of `core/src/contexts/`, compiles cleanly with
             `rustc --edition=2024 -C panic=abort`, and runs Verus
             (`--verify-only-module contexts --verify-function Contexts::commit_install_running`)
             asserting Verus REJECTS the mutated code while the unmutated
             baseline verifies cleanly (`0 errors`); AND
          c. Runs the coupled runtime counterexample harness against compiled
             `Contexts` asserting `VIOLATED:Coherent`.

Compiles ONLY `(collections, machine, contexts)` against cached
`vstd`/`verus_builtin`/`verus_builtin_macros` rlibs. Workspace files are NEVER
modified.

Usage:
    rust_hazards.py [--deps-dir DIR] [--workers N]
"""

from __future__ import annotations

import argparse
import concurrent.futures
import dataclasses
import importlib.util
import os
import sys as _tp_sys
import pathlib as _tp_pathlib
_tp_dir = str(_tp_pathlib.Path(__file__).resolve().parents[2])
if _tp_dir not in _tp_sys.path:
    _tp_sys.path.insert(0, _tp_dir)
import tool_paths as _tool_paths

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


sys.path.insert(0, str(VERIF_DIR))
shared_hazards = _load_module("_ctx_haz_shared", VERIF_DIR / "rust_hazards.py")

CORE_MODULES = ("collections", "machine")
VERUS_BIN = _tool_paths.find_verus()

# Verbatim engine-runner guard in `backends/engine/src/runner/step/execute.rs`
# corresponding to `KeepLive` (copying recurrent state frames of `last` into live).
ENGINE_SIBLING_GUARDS: tuple[tuple[str, str, str], ...] = (
    (
        "KeepLive_settle_live_state",
        "backends/engine/src/runner/step/execute.rs",
        """                let read = self
                    .column(Column::TokenFrames, (tokens, frames))?
                    .index_select(&last, 0)?;""",
    ),
)

CONTEXTS_HARNESS_RS = r"""
use uniserve_core::contexts::{
    BlockKey, BlockState, ContextDecl, Contexts, Input, KeyForm, Kind, Output, RequestState, Token,
};
use uniserve_core::machine::{Machine, drain};

fn fail(prop: &str, msg: &str) -> ! {
    println!("VIOLATED:{prop}: {msg}");
    std::process::exit(1);
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct ContentVal {
    ver: usize,
    ctx: usize,
    tokens: Vec<Token>,
}

fn pos_content(ver: usize, ctx: usize, by_content: bool, seq: &[Token], i: usize) -> ContentVal {
    let tokens = if by_content {
        vec![seq[i]]
    } else {
        seq[..=i].to_vec()
    };
    ContentVal { ver, ctx, tokens }
}

fn state_at(ver: usize, ctx: usize, seq: &[Token], d: usize) -> ContentVal {
    ContentVal {
        ver,
        ctx,
        tokens: seq[..d].to_vec(),
    }
}

fn key_content(key: &BlockKey, bs: usize) -> Vec<Option<ContentVal>> {
    match key.form {
        KeyForm::Content => (0..bs)
            .map(|j| {
                Some(ContentVal {
                    ver: key.ver,
                    ctx: key.ctx,
                    tokens: vec![key.tokens[j]],
                })
            })
            .collect(),
        KeyForm::Prefix => {
            let base = key.tokens.len() - bs;
            (0..bs)
                .map(|j| {
                    Some(ContentVal {
                        ver: key.ver,
                        ctx: key.ctx,
                        tokens: key.tokens[..base + j + 1].to_vec(),
                    })
                })
                .collect()
        }
        KeyForm::Snapshot => (0..bs)
            .map(|j| {
                if j == 0 {
                    Some(ContentVal {
                        ver: key.ver,
                        ctx: key.ctx,
                        tokens: key.tokens.clone(),
                    })
                } else {
                    None
                }
            })
            .collect(),
    }
}

/// Shadow runner memory paired with real `Contexts` to check all 8 `ContextSafety.tla`
/// properties C1-C8 (`Coherent`, `Retained`, `Keyed`, `Snapshotted`, `Isolated`, `Bounded`,
/// `HandoffKeeps`, `FaultKeeps`) on every transition.
struct RunnerEnv {
    m: Contexts,
    bval: Vec<Vec<Option<ContentVal>>>,
    /// Dispatched runner steps that hold private step blocks until `Commit` or `Fault`.
    dispatched: Vec<Option<(usize, usize, Vec<Vec<Option<usize>>>)>>,
    /// Mirrors `KeepLive` runner settle-to-`last` guard (`speculation.rs`).
    settle_live_on_commit: bool,
}

impl RunnerEnv {
    fn new(
        bs: usize,
        max_len: usize,
        decls: Vec<ContextDecl>,
        caps: Vec<usize>,
        total_blocks: usize,
        settle_live_on_commit: bool,
    ) -> Self {
        Self {
            m: Contexts::new(bs, max_len, decls, caps, total_blocks),
            bval: vec![vec![None; bs]; total_blocks],
            dispatched: Vec::new(),
            settle_live_on_commit,
        }
    }

    fn step(&mut self, input: Input, tag: &str) -> Vec<Output> {
        let bs = self.m.block_size();
        let pre_ver = self.m.version();
        let pre_reqs = self.m.requests().to_vec();
        let has_ow = self.m.decls().iter().any(|d| d.kind == Kind::Overwrite);
        let is_fault = matches!(input, Input::Fault);

        self.m.take(input.clone());
        let outs = drain(&mut self.m);

        for out in &outs {
            match out {
                Output::Added { .. } => {
                    self.dispatched.push(None);
                }
                Output::Admitted {
                    request,
                    prefix,
                    live_blocks,
                    ..
                } => {
                    let req = &self.m.requests()[*request];
                    for &(c, lb) in live_blocks {
                        // In copy-on-write admission, an overwritten context copies from the
                        // mapped snapshot block (depth `prefix` if mapped, else initial state 0).
                        let restored_depth = if *prefix > 0
                            && req.tab[c][(*prefix / bs) - 1].is_some()
                        {
                            *prefix
                        } else {
                            0
                        };
                        self.bval[lb] = vec![None; bs];
                        self.bval[lb][0] = Some(state_at(pre_ver, c, &req.rec, restored_depth));
                    }
                }
                Output::Picked {
                    request, base, top, ..
                } => {
                    let s = self.m.requests()[*request].step.as_ref().expect("picked step");
                    self.dispatched[*request] = Some((*base, *top, s.blocks.clone()));
                }
                Output::Forwarded { request } => {
                    let req = &self.m.requests()[*request];
                    let s = req.step.as_ref().expect("forwarded step");
                    for (c, decl) in self.m.decls().iter().enumerate() {
                        match decl.kind {
                            Kind::Append => {
                                for i in s.base..s.top {
                                    let b = s.blocks[c][i / bs].expect("step append block");
                                    self.bval[b][i % bs] =
                                        Some(pos_content(pre_ver, c, decl.by_content, &s.inputs, i));
                                }
                            }
                            Kind::Overwrite => {
                                if let Some(lb) = req.live[c] {
                                    self.bval[lb] = vec![None; bs];
                                    self.bval[lb][0] = Some(state_at(pre_ver, c, &s.inputs, s.top));
                                }
                            }
                        }
                    }
                }
                Output::Committed {
                    request,
                    committed_pos,
                    done,
                    published,
                    freed,
                    ..
                } => {
                    let pre_s = pre_reqs[*request].step.as_ref().expect("commit pre step");
                    // Record newly created snapshot contents before clearing freed blocks.
                    for (b, key) in published {
                        if key.form == KeyForm::Snapshot {
                            self.bval[*b] = vec![None; bs];
                            self.bval[*b][0] = Some(ContentVal {
                                ver: pre_ver,
                                ctx: key.ctx,
                                tokens: key.tokens.clone(),
                            });
                        }
                    }
                    for &b in freed {
                        self.bval[b] = vec![None; bs];
                    }
                    if !*done {
                        let req = &self.m.requests()[*request];
                        for (c, decl) in self.m.decls().iter().enumerate() {
                            match decl.kind {
                                Kind::Overwrite => {
                                    if self.settle_live_on_commit {
                                        if let Some(lb) = req.live[c] {
                                            self.bval[lb] = vec![None; bs];
                                            self.bval[lb][0] =
                                                Some(state_at(pre_ver, c, &req.rec, *committed_pos));
                                        }
                                    }
                                }
                                Kind::Append => {
                                    for (k, &cell) in req.tab[c].iter().enumerate() {
                                        if let Some(b) = cell {
                                            if self.m.blocks()[b].state == BlockState::Private {
                                                for j in 0..bs {
                                                    let pos = k * bs + j;
                                                    if pos >= *committed_pos && pos < pre_s.top {
                                                        self.bval[b][j] = None;
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                    self.dispatched[*request] = None;
                }
                Output::Preempted { freed, .. } => {
                    // Notice: `dispatched[*request]` is intentionally NOT cleared on Preempt
                    // because a runner step already dispatched before a step boundary still
                    // references its blocks (`PreemptStep` -> `Isolated`).
                    for &b in freed {
                        self.bval[b] = vec![None; bs];
                    }
                }
                Output::Reclaimed { block } => {
                    self.bval[*block] = vec![None; bs];
                }
                Output::FaultRecovered { reset, kept, freed } => {
                    for &b in freed {
                        self.bval[b] = vec![None; bs];
                    }
                    for &r in reset {
                        self.dispatched[r] = None;
                    }
                    for &r in kept {
                        self.dispatched[r] = None;
                        let base = pre_reqs[r].n;
                        let req = &self.m.requests()[r];
                        for (c, decl) in self.m.decls().iter().enumerate() {
                            if decl.kind == Kind::Append {
                                for (k, &cell) in req.tab[c].iter().enumerate() {
                                    if let Some(b) = cell {
                                        if self.m.blocks()[b].state == BlockState::Private {
                                            for j in 0..bs {
                                                if k * bs + j >= base {
                                                    self.bval[b][j] = None;
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                Output::Replaced { freed, .. } => {
                    for &b in freed {
                        self.bval[b] = vec![None; bs];
                    }
                }
                Output::MovedGroup { copies, freed, .. } => {
                    let prev_bval = self.bval.clone();
                    for &(src, dst) in copies {
                        self.bval[dst] = prev_bval[src].clone();
                    }
                    for &b in freed {
                        self.bval[b] = vec![None; bs];
                    }
                }
                Output::Rejected { .. } => {}
            }
        }

        self.check_c1_to_c8(&pre_reqs, has_ow, is_fault, tag);
        outs
    }

    fn check_c1_to_c8(
        &self,
        pre_reqs: &[uniserve_core::contexts::Request],
        has_ow: bool,
        is_fault: bool,
        tag: &str,
    ) {
        let bs = self.m.block_size();
        let decls = self.m.decls();
        let blocks = self.m.blocks();
        let reqs = self.m.requests();
        let ver = self.m.version();

        // C7 HandoffKeeps
        for (r, pre) in pre_reqs.iter().enumerate() {
            let cur = &reqs[r];
            if cur.group != pre.group && pre.state == RequestState::Running {
                if cur.state != RequestState::Running || cur.n != pre.n {
                    fail(
                        "HandoffKeeps",
                        &format!("{tag}: moving req {r} dropped progress (state={:?}, n={} vs pre n={})", cur.state, cur.n, pre.n),
                    );
                }
            }
        }

        // C8 FaultKeeps
        if is_fault {
            for (r, pre) in pre_reqs.iter().enumerate() {
                let step_fwd = pre.step.as_ref().is_some_and(|s| s.forwarded);
                let must_keep = pre.state == RequestState::Running
                    && (pre.step.is_none() || !step_fwd || !has_ow);
                if must_keep {
                    let cur = &reqs[r];
                    if cur.state != RequestState::Running || cur.n != pre.n {
                        fail(
                            "FaultKeeps",
                            &format!("{tag}: fault reset req {r} that had no overwritten forward (state={:?}, n={} vs pre n={})", cur.state, cur.n, pre.n),
                        );
                    }
                }
            }
        }

        // C4 Snapshotted
        for (b, blk) in blocks.iter().enumerate() {
            if blk.state == BlockState::Shared {
                if let Some(ref key) = blk.key {
                    if key.form == KeyForm::Snapshot && !self.m.committed_prefixes().contains(&key.tokens) {
                        fail(
                            "Snapshotted",
                            &format!("{tag}: snapshot block {b} prefix {:?} was never committed", key.tokens),
                        );
                    }
                }
            }
        }

        // C3 Keyed
        for (b, blk) in blocks.iter().enumerate() {
            if blk.state == BlockState::Shared {
                let Some(ref key) = blk.key else {
                    fail("Keyed", &format!("{tag}: shared block {b} missing key"));
                };
                let exp = key_content(key, bs);
                if self.bval[b] != exp {
                    fail(
                        "Keyed",
                        &format!("{tag}: shared block {b} content {:?} != key_content({key:?})", self.bval[b]),
                    );
                }
            }
        }

        // C2 Retained
        for (r, req) in reqs.iter().enumerate() {
            if req.state != RequestState::Running {
                continue;
            }
            for (c, decl) in decls.iter().enumerate() {
                if decl.kind != Kind::Append {
                    continue;
                }
                for i in 0..req.n {
                    let reads = decl.window == 0 || i + decl.window >= req.n;
                    if reads {
                        match req.tab[c][i / bs] {
                            None => fail(
                                "Retained",
                                &format!("{tag}: req {r} ctx {c} dropped in-window position {i} (n={})", req.n),
                            ),
                            Some(b) => {
                                if blocks[b].state == BlockState::Free || self.bval[b][i % bs].is_none() {
                                    fail(
                                        "Retained",
                                        &format!("{tag}: req {r} ctx {c} pos {i} points to free/empty block {b}"),
                                    );
                                }
                            }
                        }
                    }
                }
            }
        }

        // C5 Isolated (including dispatched runner steps)
        for (b, blk) in blocks.iter().enumerate() {
            if blk.state == BlockState::Private {
                let holders: Vec<usize> = (0..reqs.len()).filter(|&r| self.m.holds(r, b)).collect();
                if holders.len() > 1 {
                    fail("Isolated", &format!("{tag}: private block {b} has multiple holders {holders:?}"));
                }
            }
        }
        for (r, req) in reqs.iter().enumerate() {
            for b in 0..blocks.len() {
                if self.m.holds(r, b) {
                    if blocks[b].state == BlockState::Free || blocks[b].group != Some(req.group) {
                        fail(
                            "Isolated",
                            &format!("{tag}: req {r} holds block {b} with state={:?}, group={:?}", blocks[b].state, blocks[b].group),
                        );
                    }
                }
            }
            if let Some((base, top, ref step_blocks)) = self.dispatched[r] {
                for (c, decl) in decls.iter().enumerate() {
                    if decl.kind == Kind::Append {
                        for k in 0..step_blocks[c].len() {
                            if k * bs < top && (k + 1) * bs > base {
                                let Some(b) = step_blocks[c][k] else {
                                    fail("Isolated", &format!("{tag}: dispatched step missing block"));
                                };
                                let holders: Vec<usize> = (0..reqs.len()).filter(|&rr| self.m.holds(rr, b)).collect();
                                if blocks[b].state != BlockState::Private || holders != vec![r] {
                                    fail(
                                        "Isolated",
                                        &format!("{tag}: dispatched step for req {r} references block {b} with state={:?}, holders={holders:?}", blocks[b].state),
                                    );
                                }
                            }
                        }
                    }
                }
            }
        }

        // C1 Coherent
        for (r, req) in reqs.iter().enumerate() {
            if req.state != RequestState::Running {
                continue;
            }
            for (c, decl) in decls.iter().enumerate() {
                match decl.kind {
                    Kind::Append => {
                        for i in 0..req.n {
                            let reads = decl.window == 0 || i + decl.window >= req.n;
                            if reads {
                                if let Some(b) = req.tab[c][i / bs] {
                                    if i >= req.rec.len() {
                                        fail(
                                            "Coherent",
                                            &format!("{tag}: req {r} n={} exceeds rec.len()={}", req.n, req.rec.len()),
                                        );
                                    }
                                    let exp = pos_content(ver, c, decl.by_content, &req.rec, i);
                                    if self.bval[b][i % bs].as_ref() != Some(&exp) {
                                        fail(
                                            "Coherent",
                                            &format!("{tag}: req {r} ctx {c} pos {i} content {:?} != expected {:?}", self.bval[b][i % bs], exp),
                                        );
                                    }
                                }
                            }
                        }
                    }
                    Kind::Overwrite => {
                        let Some(lb) = req.live[c] else {
                            fail("Coherent", &format!("{tag}: req {r} ctx {c} missing live block"));
                        };
                        let forwarded = req.step.as_ref().is_some_and(|s| s.forwarded);
                        let exp = if forwarded {
                            let s = req.step.as_ref().unwrap();
                            state_at(ver, c, &s.inputs, s.top)
                        } else {
                            if req.n > req.rec.len() {
                                fail("Coherent", &format!("{tag}: req {r} n={} > rec.len()={}", req.n, req.rec.len()));
                            }
                            state_at(ver, c, &req.rec, req.n)
                        };
                        if self.bval[lb][0].as_ref() != Some(&exp) {
                            fail(
                                "Coherent",
                                &format!("{tag}: req {r} ctx {c} live content {:?} != expected {:?}", self.bval[lb][0], exp),
                            );
                        }
                    }
                }
            }
        }

        // C6 Bounded + `Contexts::check()`
        if let Err(err) = self.m.check() {
            if err.contains("C4") {
                fail("Snapshotted", &format!("{tag}: check(): {err}"));
            } else if err.contains("C3") {
                fail("Keyed", &format!("{tag}: check(): {err}"));
            } else if err.contains("C2") {
                fail("Retained", &format!("{tag}: check(): {err}"));
            } else if err.contains("C5") || err.contains("wrong group") {
                fail("Isolated", &format!("{tag}: check(): {err}"));
            } else if err.contains("C6") {
                fail("Bounded", &format!("{tag}: check(): {err}"));
            } else {
                fail("Coherent", &format!("{tag}: check(): {err}"));
            }
        }
    }
}

fn main() {
    // =========================================================================
    // 1. `CommitAll` -> `Coherent` (C1)
    //    Prompt `[1, 2]` (`B = 2`): step 1 commits pos 0..1 (`n = 1`); step 2
    //    computes pos 1..3 with rejected draft `1` (`accepted = 0`, `sampled = Some(2)`).
    //    Commit must keep only `m = 2` and drop private block 1 (pos 2), NOT keep
    //    `top = 3` (which leaves rejected draft `1` at pos 2 while `rec[2] == 2`).
    // =========================================================================
    {
        let mut env = RunnerEnv::new(
            2,
            6,
            vec![ContextDecl::new("kv", Kind::Append, 0, false)],
            vec![5],
            5,
            true,
        );
        env.step(Input::AddRequest { home: 0, prompt: vec![1, 2] }, "CommitAll:add");
        env.step(Input::Admit { request: 0 }, "CommitAll:admit");
        env.step(Input::Pick { request: 0, tokens: 1, drafts: vec![] }, "CommitAll:pick1");
        env.step(Input::Forward { request: 0 }, "CommitAll:fwd1");
        env.step(
            Input::Commit { request: 0, accepted: 0, sampled: None, snapshots: vec![] },
            "CommitAll:commit1",
        );
        // Step 2: 1 committed prompt token (pos 1) + 1 draft `1` (pos 2), draft rejected (`sampled=2`).
        env.step(Input::Pick { request: 0, tokens: 2, drafts: vec![1] }, "CommitAll:pick2");
        env.step(Input::Forward { request: 0 }, "CommitAll:fwd2");
        env.step(
            Input::Commit { request: 0, accepted: 0, sampled: Some(2), snapshots: vec![] },
            "CommitAll:commit2",
        );
    }

    // =========================================================================
    // 2. `KeepLive` -> `Coherent` (C1)
    //    Hybrid Append+Overwrite: verification step computes past a rejected draft;
    //    Commit must settle live block back to `m = 3`, not leave `top = 4`.
    // =========================================================================
    {
        // GUARD:KeepLive (mirrors `speculation.rs` `place_rows_` settle-to-`last` + `commit_write_live`)
        let settle_live_on_commit = true;
        let mut env = RunnerEnv::new(
            2,
            6,
            vec![
                ContextDecl::new("kv", Kind::Append, 0, false),
                ContextDecl::new("gdn", Kind::Overwrite, 0, false),
            ],
            vec![6],
            6,
            settle_live_on_commit,
        );
        env.step(Input::AddRequest { home: 0, prompt: vec![1, 2, 1] }, "KeepLive:add");
        env.step(Input::Admit { request: 0 }, "KeepLive:admit");
        env.step(Input::Pick { request: 0, tokens: 2, drafts: vec![] }, "KeepLive:pick1");
        env.step(Input::Forward { request: 0 }, "KeepLive:fwd1");
        env.step(
            Input::Commit { request: 0, accepted: 0, sampled: None, snapshots: vec![1] },
            "KeepLive:commit1",
        );
        env.step(Input::Pick { request: 0, tokens: 2, drafts: vec![1] }, "KeepLive:pick2");
        env.step(Input::Forward { request: 0 }, "KeepLive:fwd2");
        env.step(
            Input::Commit { request: 0, accepted: 0, sampled: Some(2), snapshots: vec![] },
            "KeepLive:commit2",
        );
    }

    // =========================================================================
    // 3. `SnapshotDraft` -> `Snapshotted` (C4)
    //    Step with rejected draft reaches `top = 4` (block boundary 4) while `m = 3`
    //    (boundary 0 since `base = 2`). Requesting `snapshots: [1]` MUST be rejected;
    //    taking a snapshot at draft boundary 4 records an uncommitted prefix.
    // =========================================================================
    {
        let mut env = RunnerEnv::new(
            2,
            6,
            vec![
                ContextDecl::new("kv", Kind::Append, 0, false),
                ContextDecl::new("gdn", Kind::Overwrite, 0, false),
            ],
            vec![6],
            6,
            true,
        );
        env.step(Input::AddRequest { home: 0, prompt: vec![1, 2, 1] }, "SnapshotDraft:add");
        env.step(Input::Admit { request: 0 }, "SnapshotDraft:admit");
        env.step(Input::Pick { request: 0, tokens: 2, drafts: vec![] }, "SnapshotDraft:pick1");
        env.step(Input::Forward { request: 0 }, "SnapshotDraft:fwd1");
        env.step(
            Input::Commit { request: 0, accepted: 0, sampled: None, snapshots: vec![] },
            "SnapshotDraft:commit1",
        );
        env.step(Input::Pick { request: 0, tokens: 2, drafts: vec![1] }, "SnapshotDraft:pick2");
        env.step(Input::Forward { request: 0 }, "SnapshotDraft:fwd2");
        let outs = env.step(
            Input::Commit { request: 0, accepted: 0, sampled: Some(2), snapshots: vec![1] },
            "SnapshotDraft:commit2",
        );
        if !matches!(outs.as_slice(), [Output::Rejected { .. }]) {
            fail("Snapshotted", "SnapshotDraft accepted snapshot at uncommitted draft boundary");
        }
    }

    // =========================================================================
    // 4. `ReclaimHeld` -> `Retained|Isolated|Coherent`
    //    Reclaiming a shared block still held by a running request MUST be refused.
    // =========================================================================
    {
        let mut env = RunnerEnv::new(
            2,
            5,
            vec![ContextDecl::new("kv", Kind::Append, 0, false)],
            vec![5],
            5,
            true,
        );
        env.step(Input::AddRequest { home: 0, prompt: vec![1, 2, 1] }, "ReclaimHeld:add");
        env.step(Input::Admit { request: 0 }, "ReclaimHeld:admit");
        env.step(Input::Pick { request: 0, tokens: 2, drafts: vec![] }, "ReclaimHeld:pick");
        env.step(Input::Forward { request: 0 }, "ReclaimHeld:fwd");
        env.step(
            Input::Commit { request: 0, accepted: 0, sampled: None, snapshots: vec![] },
            "ReclaimHeld:commit",
        );
        let held_shared = env.m.requests()[0].tab[0][0].expect("shared block 0");
        assert_eq!(env.m.blocks()[held_shared].state, BlockState::Shared);
        let outs = env.step(Input::Reclaim { block: held_shared }, "ReclaimHeld:reclaim");
        if !matches!(outs.as_slice(), [Output::Rejected { .. }]) {
            fail("Retained", "ReclaimHeld reclaimed a shared block held by a running request");
        }
    }

    // =========================================================================
    // 5. `WindowEarly` -> `Retained` (C2)
    //    Sliding window `window = 2`, `B = 2`: at `n = 3`, position 1 (in block 0)
    //    is still read (`1 + 2 >= 3`), so block 0 MUST remain retained.
    // =========================================================================
    {
        let mut env = RunnerEnv::new(
            2,
            5,
            vec![
                ContextDecl::new("swa", Kind::Append, 2, false),
                ContextDecl::new("enc", Kind::Append, 0, true),
            ],
            vec![6],
            6,
            true,
        );
        env.step(Input::AddRequest { home: 0, prompt: vec![1, 2, 1] }, "WindowEarly:add");
        env.step(Input::Admit { request: 0 }, "WindowEarly:admit");
        env.step(Input::Pick { request: 0, tokens: 2, drafts: vec![] }, "WindowEarly:pick1");
        env.step(Input::Forward { request: 0 }, "WindowEarly:fwd1");
        env.step(
            Input::Commit { request: 0, accepted: 0, sampled: None, snapshots: vec![] },
            "WindowEarly:commit1",
        );
        env.step(Input::Pick { request: 0, tokens: 1, drafts: vec![] }, "WindowEarly:pick2");
        env.step(Input::Forward { request: 0 }, "WindowEarly:fwd2");
        env.step(
            Input::Commit { request: 0, accepted: 0, sampled: Some(2), snapshots: vec![] },
            "WindowEarly:commit2",
        );
    }

    // =========================================================================
    // 6. `MapDeepest` -> `Coherent` (C1)
    //    Exact `log.md` entry 3 witness: req 0 commits block 0 of `kv` while skipping
    //    `gdn` snapshot (`snapshots: []`). Req 1 (sharing prefix `[1, 2]`) admits:
    //    `kv` reaches depth 2 but `gdn` only reaches depth 0 -> MUST admit at 0,
    //    not depth 2 over an uninitialized `gdn` live value of depth 0.
    // =========================================================================
    {
        let mut env = RunnerEnv::new(
            2,
            5,
            vec![
                ContextDecl::new("kv", Kind::Append, 0, false),
                ContextDecl::new("gdn", Kind::Overwrite, 0, false),
            ],
            vec![6],
            6,
            true,
        );
        env.step(Input::AddRequest { home: 0, prompt: vec![1, 2, 1] }, "MapDeepest:add0");
        env.step(Input::AddRequest { home: 0, prompt: vec![1, 2, 2] }, "MapDeepest:add1");
        env.step(Input::Admit { request: 0 }, "MapDeepest:admit0");
        env.step(Input::Pick { request: 0, tokens: 2, drafts: vec![] }, "MapDeepest:pick0");
        env.step(Input::Forward { request: 0 }, "MapDeepest:fwd0");
        env.step(
            Input::Commit { request: 0, accepted: 0, sampled: None, snapshots: vec![] },
            "MapDeepest:commit0",
        );
        // Req 1 admits: only `kv` has depth 2; `gdn` has no snapshot at depth 2.
        env.step(Input::Admit { request: 1 }, "MapDeepest:admit1");
    }

    // =========================================================================
    // 7. `FaultKeep` -> `Coherent` (C1)
    //    Hybrid Append+Overwrite: after `Forward` overwrote `live[gdn]` in place to
    //    depth 2, `Fault` MUST reset req 0 to `Waiting` rather than keeping the
    //    corrupted live state at `n = 0`.
    // =========================================================================
    {
        let mut env = RunnerEnv::new(
            2,
            5,
            vec![
                ContextDecl::new("kv", Kind::Append, 0, false),
                ContextDecl::new("gdn", Kind::Overwrite, 0, false),
            ],
            vec![6],
            6,
            true,
        );
        env.step(Input::AddRequest { home: 0, prompt: vec![1, 2, 1] }, "FaultKeep:add");
        env.step(Input::Admit { request: 0 }, "FaultKeep:admit");
        env.step(Input::Pick { request: 0, tokens: 2, drafts: vec![] }, "FaultKeep:pick");
        env.step(Input::Forward { request: 0 }, "FaultKeep:fwd");
        env.step(Input::Fault, "FaultKeep:fault");
    }

    // =========================================================================
    // 8. `Versionless` -> `Keyed|Coherent` (C3/C1)
    //    After `Replace` bumps `ver` from 1 to 2, publishing a block computed under
    //    `ver = 2` MUST stamp key version 2 (not 1), and re-admitting MUST NOT map
    //    a stale `ver = 1` block.
    // =========================================================================
    {
        let mut env = RunnerEnv::new(
            2,
            5,
            vec![ContextDecl::new("kv", Kind::Append, 0, false)],
            vec![5],
            5,
            true,
        );
        env.step(Input::AddRequest { home: 0, prompt: vec![1, 2, 1] }, "Versionless:add");
        env.step(Input::Replace { decls: None }, "Versionless:replace");
        assert_eq!(env.m.version(), 2);
        env.step(Input::Admit { request: 0 }, "Versionless:admit");
        env.step(Input::Pick { request: 0, tokens: 2, drafts: vec![] }, "Versionless:pick");
        env.step(Input::Forward { request: 0 }, "Versionless:fwd");
        env.step(
            Input::Commit { request: 0, accepted: 0, sampled: None, snapshots: vec![] },
            "Versionless:commit",
        );
    }

    // =========================================================================
    // 9. `PreemptStep` -> `Isolated|Coherent` (C5/C1)
    //    Preempting a request while an unforwarded step is in flight MUST be refused.
    // =========================================================================
    {
        let mut env = RunnerEnv::new(
            2,
            5,
            vec![ContextDecl::new("kv", Kind::Append, 0, false)],
            vec![5],
            5,
            true,
        );
        env.step(Input::AddRequest { home: 0, prompt: vec![1, 2, 1] }, "PreemptStep:add");
        env.step(Input::Admit { request: 0 }, "PreemptStep:admit");
        env.step(Input::Pick { request: 0, tokens: 2, drafts: vec![] }, "PreemptStep:pick");
        let outs = env.step(Input::Preempt { request: 0 }, "PreemptStep:preempt");
        if !matches!(outs.as_slice(), [Output::Rejected { .. }]) {
            fail("Isolated", "PreemptStep preempted request while step was in flight");
        }
    }

    // =========================================================================
    // 10. `MoveAppended` -> `HandoffKeeps` (C7)
    //     Moving a running hybrid request from group 0 to group 1 MUST keep
    //     `state == Running` and `n == 2` (copying both appended and overwritten contexts).
    // =========================================================================
    {
        let mut env = RunnerEnv::new(
            2,
            5,
            vec![
                ContextDecl::new("kv", Kind::Append, 0, false),
                ContextDecl::new("gdn", Kind::Overwrite, 0, false),
            ],
            vec![5, 5],
            6,
            true,
        );
        env.step(Input::AddRequest { home: 0, prompt: vec![1, 2, 1] }, "MoveAppended:add");
        env.step(Input::Admit { request: 0 }, "MoveAppended:admit");
        env.step(Input::Pick { request: 0, tokens: 2, drafts: vec![] }, "MoveAppended:pick");
        env.step(Input::Forward { request: 0 }, "MoveAppended:fwd");
        env.step(
            Input::Commit { request: 0, accepted: 0, sampled: None, snapshots: vec![1] },
            "MoveAppended:commit",
        );
        env.step(Input::MoveGroup { request: 0, group: 1 }, "MoveAppended:move");
    }

    // =========================================================================
    // 11. `FaultReleases` -> `FaultKeeps` (C8)
    //     On an append-only model, a fault during a step MUST keep the running
    //     request's committed positions (`state == Running`, `n == 2`).
    // =========================================================================
    {
        let mut env = RunnerEnv::new(
            2,
            5,
            vec![ContextDecl::new("kv", Kind::Append, 0, false)],
            vec![5],
            5,
            true,
        );
        env.step(Input::AddRequest { home: 0, prompt: vec![1, 2, 1] }, "FaultReleases:add");
        env.step(Input::Admit { request: 0 }, "FaultReleases:admit");
        env.step(Input::Pick { request: 0, tokens: 2, drafts: vec![] }, "FaultReleases:pick1");
        env.step(Input::Forward { request: 0 }, "FaultReleases:fwd1");
        env.step(
            Input::Commit { request: 0, accepted: 0, sampled: None, snapshots: vec![] },
            "FaultReleases:commit1",
        );
        env.step(Input::Pick { request: 0, tokens: 1, drafts: vec![] }, "FaultReleases:pick2");
        env.step(Input::Forward { request: 0 }, "FaultReleases:fwd2");
        env.step(Input::Fault, "FaultReleases:fault");
    }
}
"""


CORE_RUNTIME_MODEL = shared_hazards.ModelSpec(
    name="context-layer",
    core_modules=CORE_MODULES,
    core_dirs=("contexts",),
    harness_rs=CONTEXTS_HARNESS_RS,
    hazards=(
        shared_hazards.HazardSpec(
            name="CommitAll",
            expected_prop="Coherent",
            mutations=(
                shared_hazards.Mutation(
                    rel_path="core/src/contexts/ops_commit.rs",
                    old="""            m = rec_len + accepted;
            let mut r2_buf = match &self.reqs[r].step {
                Some(s) => slice_tokens(&s.inputs, 0, m),""",
                    new="""            let true_m = rec_len + accepted;
            m = top;
            let mut r2_buf = match &self.reqs[r].step {
                Some(s) => slice_tokens(&s.inputs, 0, true_m),""",
                ),
            ),
        ),
        shared_hazards.HazardSpec(
            name="SnapshotDraft",
            expected_prop="Snapshotted",
            mutations=(
                shared_hazards.Mutation(
                    rel_path="core/src/contexts/ops_commit.rs",
                    old="        let q = m / bs;",
                    new="        let q = top / bs;",
                ),
            ),
        ),
        shared_hazards.HazardSpec(
            name="ReclaimHeld",
            expected_prop="Retained|Isolated|Coherent",
            mutations=(
                shared_hazards.Mutation(
                    rel_path="core/src/contexts/ops_basic.rs",
                    old="""        if self.is_block_held(b) {
            return false;
        }""",
                    new="""        if false && self.is_block_held(b) {
            return false;
        }""",
                ),
            ),
        ),
        shared_hazards.HazardSpec(
            name="WindowEarly",
            expected_prop="Retained",
            mutations=(
                shared_hazards.Mutation(
                    rel_path="core/src/contexts/ops_commit.rs",
                    old="                    let unheld = win > 0 && win <= m && end <= m - win;",
                    new="                    let unheld = win > 0 && win <= m + 1 && end <= m + 1 - win;",
                ),
            ),
        ),
        shared_hazards.HazardSpec(
            name="MapDeepest",
            expected_prop="Retained|Coherent",
            mutations=(
                shared_hazards.Mutation(
                    rel_path="core/src/contexts/ops_step.rs",
                    old="""            if !self.context_reaches(r, g, c, d) {
                return false;
            }
            c = c + 1;
        }
        true""",
                    new="""            if self.context_reaches(r, g, c, d) {
                return true;
            }
            c = c + 1;
        }
        false""",
                ),
            ),
        ),
        shared_hazards.HazardSpec(
            name="FaultKeep",
            expected_prop="Coherent",
            mutations=(
                shared_hazards.Mutation(
                    rel_path="core/src/contexts/ops_fault_move.rs",
                    old="                    if is_fwd && has_ow {",
                    new="                    if false && is_fwd && has_ow {",
                ),
            ),
        ),
        shared_hazards.HazardSpec(
            name="Versionless",
            expected_prop="Keyed|Coherent",
            mutations=(
                shared_hazards.Mutation(
                    rel_path="core/src/contexts/ops_basic.rs",
                    old="""        if self.decls[c].by_content {
            let start = k * bs;
            let toks = slice_tokens(rec, start, end);
            BlockKey { ver: self.ver, ctx: c, form: KeyForm::Content, tokens: toks }
        } else {
            let toks = slice_tokens(rec, 0, end);
            BlockKey { ver: self.ver, ctx: c, form: KeyForm::Prefix, tokens: toks }
        }""",
                    new="""        if self.decls[c].by_content {
            let start = k * bs;
            let toks = slice_tokens(rec, start, end);
            BlockKey { ver: 1, ctx: c, form: KeyForm::Content, tokens: toks }
        } else {
            let toks = slice_tokens(rec, 0, end);
            BlockKey { ver: 1, ctx: c, form: KeyForm::Prefix, tokens: toks }
        }""",
                ),
                shared_hazards.Mutation(
                    rel_path="core/src/contexts/ops_basic.rs",
                    old="        BlockKey { ver: self.ver, ctx: c, form: KeyForm::Snapshot, tokens: toks }",
                    new="        BlockKey { ver: 1, ctx: c, form: KeyForm::Snapshot, tokens: toks }",
                ),
            ),
        ),
        shared_hazards.HazardSpec(
            name="PreemptStep",
            expected_prop="Isolated|Coherent",
            mutations=(
                shared_hazards.Mutation(
                    rel_path="core/src/contexts/ops_basic.rs",
                    old="""        if !matches!(self.reqs[r].state, RequestState::Running) || self.reqs[r].step.is_some() {
            return None;
        }
        let freed = self.release_request(r);""",
                    new="""        if !matches!(self.reqs[r].state, RequestState::Running)
            || self.reqs[r].step.as_ref().is_some_and(|s| s.forwarded)
        {
            return None;
        }
        let freed = self.release_request(r);""",
                ),
            ),
        ),
        shared_hazards.HazardSpec(
            name="MoveAppended",
            expected_prop="HandoffKeeps",
            mutations=(
                shared_hazards.Mutation(
                    rel_path="core/src/contexts/ops_fault_move.rs",
                    old="""        if matches!(self.reqs[r].state, RequestState::Waiting) {
            self.move_group_waiting(r, g2);
            Some((from, Vec::new(), Vec::new()))
        } else {
            match self.move_group_running(r, g2) {
                Some((copies, freed)) => Some((from, copies, freed)),
                None => None,
            }
        }""",
                    new="""        if matches!(self.reqs[r].state, RequestState::Waiting) {
            self.move_group_waiting(r, g2);
            Some((from, Vec::new(), Vec::new()))
        } else if self.count_overwritten() > 0 {
            let freed = self.release_request(r);
            self.move_group_waiting(r, g2);
            Some((from, Vec::new(), freed))
        } else {
            match self.move_group_running(r, g2) {
                Some((copies, freed)) => Some((from, copies, freed)),
                None => None,
            }
        }""",
                ),
            ),
        ),
        shared_hazards.HazardSpec(
            name="FaultReleases",
            expected_prop="FaultKeeps",
            mutations=(
                shared_hazards.Mutation(
                    rel_path="core/src/contexts/ops_fault_move.rs",
                    old="                    if is_fwd && has_ow {",
                    new="                    if true || (is_fwd && has_ow) {",
                ),
            ),
        ),
    ),
)


@dataclasses.dataclass(frozen=True)
class GhostRunnerHazard:
    name: str
    expected_prop: str
    verus_fn: str
    sibling_note: str
    core_mutation: shared_hazards.Mutation
    harness_old: str
    harness_new: str


KEEP_LIVE_HAZARD = GhostRunnerHazard(
    name="KeepLive",
    expected_prop="Coherent",
    verus_fn="Contexts::commit_install_running",
    sibling_note="backends/engine/src/runner/step/speculation.rs (`place_rows_` settle-to-`last`)",
    core_mutation=shared_hazards.Mutation(
        rel_path="core/src/contexts/ops_commit.rs",
        old="        self.commit_write_live(r, m, &r2);",
        new="        // KeepLive: self.commit_write_live(r, m, &r2);",
    ),
    harness_old="        let settle_live_on_commit = true;",
    harness_new="        let settle_live_on_commit = false;",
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
    return (
        True,
        f"ok    engine-guards context-layer: {len(ENGINE_SIBLING_GUARDS)} sibling speculation.rs guard verified verbatim",
    )


def run_verus_baseline() -> tuple[bool, str]:
    """Verify unmutated `Contexts::commit_install_running` passes Verus (`0 errors`)."""
    env = _tool_paths.cargo_env()
    with tempfile.TemporaryDirectory(prefix="verus-ctx-base-") as tmp:
        src_dir = Path(tmp) / "src"
        shared_hazards.copy_core_subset(CORE_RUNTIME_MODEL, src_dir)
        res_v = subprocess.run(
            [
                str(VERUS_BIN),
                "--edition=2024",
                "--crate-type=lib",
                "--triggers-mode",
                "silent",
                "--verify-only-module",
                "contexts::ops_commit",
                "--verify-function",
                KEEP_LIVE_HAZARD.verus_fn,
                str(src_dir / "lib.rs"),
            ],
            capture_output=True,
            text=True,
            env=env,
            timeout=90,
        )
        combined = (res_v.stdout + "\n" + res_v.stderr).strip()
        if res_v.returncode == 0 and "0 errors" in combined:
            return (
                True,
                f"ok    rust-baseline context-layer-verus({KEEP_LIVE_HAZARD.verus_fn}): verified (0 errors)",
            )
        return (
            False,
            f"FAIL  rust-baseline context-layer-verus: rc={res_v.returncode}, {combined[-400:]}",
        )


def run_keep_live_hazard(
    haz: GhostRunnerHazard,
    deps_tuple: tuple[Path, Path, Path, Path],
) -> tuple[bool, str]:
    """Verify `KeepLive` via BOTH Verus falsification on `commit_install_running` AND coupled runtime."""
    deps, vstd_rlib, builtin_rlib, macros_so = deps_tuple
    rustc = _tool_paths.find_rustc()
    env = _tool_paths.cargo_env()
    label = f"context-layer {haz.name}"

    with tempfile.TemporaryDirectory(prefix=f"rust-haz-ctx-{haz.name}-") as tmp:
        tmp_path = Path(tmp)
        src_dir = tmp_path / "src"
        shared_hazards.copy_core_subset(CORE_RUNTIME_MODEL, src_dir)
        try:
            shared_hazards.apply_mutations(src_dir, (haz.core_mutation,))
        except Exception as exc:
            return False, f"FAIL  rust-hazard {label}: core mutation setup error: {exc}"

        # 1. Compile mutated `contexts.rs` cleanly with `rustc`.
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
                f"FAIL  rust-hazard {label}: mutated core compile failed:\n{res_lib.stderr[-1200:]}",
            )

        # 2. Verify Verus REJECTS `Contexts::commit_install_running` without `commit_write_live`.
        res_v = subprocess.run(
            [
                str(VERUS_BIN),
                "--edition=2024",
                "--crate-type=lib",
                "--triggers-mode",
                "silent",
                "--verify-only-module",
                "contexts::ops_commit",
                "--verify-function",
                haz.verus_fn,
                str(src_dir / "lib.rs"),
            ],
            capture_output=True,
            text=True,
            env=env,
            timeout=90,
        )
        v_combined = (res_v.stdout + "\n" + res_v.stderr).strip()
        verus_rejected = res_v.returncode != 0 and bool(
            re.search(
                r"error: (?:postcondition|precondition|assertion) not satisfied|[1-9]\d* errors",
                v_combined,
            )
        )
        if not verus_rejected:
            return (
                False,
                f"FAIL  rust-hazard {label}: expected Verus rejection on {haz.verus_fn}, "
                f"rc={res_v.returncode}, out={v_combined[-400:]}",
            )

        # 3. Compile & execute coupled runtime counterexample harness against mutated `core_rlib`.
        assert CONTEXTS_HARNESS_RS.count(haz.harness_old) == 1
        mut_harness = CONTEXTS_HARNESS_RS.replace(haz.harness_old, haz.harness_new, 1)
        harness_src = tmp_path / "harness.rs"
        harness_src.write_text(mut_harness)
        harness_bin = tmp_path / "harness"
        res_bin = subprocess.run(
            [
                rustc,
                "--edition=2024",
                "-C",
                "panic=abort",
                "--crate-type=bin",
                "-Awarnings",
                "-L",
                f"dependency={deps}",
                "-L",
                f"dependency={tmp_path}",
                "--extern",
                f"uniserve_core={core_rlib}",
                str(harness_src),
                "-o",
                str(harness_bin),
            ],
            capture_output=True,
            text=True,
        )
        if res_bin.returncode != 0:
            return (
                False,
                f"FAIL  rust-hazard {label}: harness compile failed:\n{res_bin.stderr[-1200:]}",
            )
        res_run = subprocess.run([str(harness_bin)], capture_output=True, text=True, timeout=30)
        combined = (res_run.stdout + "\n" + res_run.stderr).strip()
        violated = re.findall(r"VIOLATED:([A-Za-z0-9_]+)", combined)
        pat = re.compile(rf"^(?:{haz.expected_prop})$")
        matched = [v for v in violated if pat.match(v)]
        if res_run.returncode != 0 and matched:
            return (
                True,
                f"ok    rust-hazard {label}: {matched[0]} (runtime + Verus {haz.verus_fn} rejected; {haz.sibling_note})",
            )
        return (
            False,
            f"FAIL  rust-hazard {label}: expected runtime violation {haz.expected_prop}, "
            f"rc={res_run.returncode}, violated={violated}, out={combined[-400:]}",
        )


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Run Rust-side hazard checks for Contexts (baseline + all 11 suite.sh hazards)."
    )
    ap.add_argument("--deps-dir", type=Path, default=None)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    deps_tuple = shared_hazards.find_compatible_verus_deps(args.deps_dir)

    # 1. Verify sibling engine guard verbatim.
    ok_eng, msg_eng = verify_engine_sibling_guards()
    print(msg_eng)
    if not ok_eng:
        return 1

    # 2. Run unmutated baseline (runtime C1-C8 harness + Verus single-function baseline) in parallel.
    all_ok = True
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        f_rt = pool.submit(shared_hazards.build_and_run_case, CORE_RUNTIME_MODEL, None, deps_tuple)
        f_vs = pool.submit(run_verus_baseline)
        for fut in (f_rt, f_vs):
            ok, msg = fut.result()
            print(msg)
            if not ok:
                all_ok = False
    if not all_ok:
        return 1

    # 3. Run all 11 mutated hazards concurrently (10 direct exec-guard + KeepLive dual Verus+runtime).
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = [
            pool.submit(shared_hazards.build_and_run_case, CORE_RUNTIME_MODEL, haz, deps_tuple)
            for haz in CORE_RUNTIME_MODEL.hazards
        ] + [
            pool.submit(run_keep_live_hazard, KEEP_LIVE_HAZARD, deps_tuple),
        ]
        for fut in futs:
            ok, msg = fut.result()
            print(msg)
            if not ok:
                all_ok = False

    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
