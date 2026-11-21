#!/usr/bin/env python3
# ruff: noqa: E501
"""Bidirectional TLC -> Rust cross-check driver for `Contexts`.

Generates genuine TLA+ behaviours from `Contexts.tla` via `tla2tools.jar
-simulate` across all 6 design configurations (`MC_Text`, `MC_Hybrid`,
`MC_Window`, `MC_Content`, `MC_Handoff`, `MC_Groups`), compiles a Rust replay
driver directly against the shipped Verus-verified `core/src/contexts/`
(using an isolated minimal `evoserve_core` crate containing ONLY `collections`,
`machine`, and `contexts`), feeds every TLC action step-by-step into `Contexts`
via `Machine::take` / `drain(&mut m)`, and asserts at EVERY step:

  1. Item-for-item identical `Vec<Output>` (`Admitted`, `Picked`, `Forwarded`,
     `Committed`, `Discarded`, `Preempted`, `Reclaimed`, `FaultRecovered`,
     `Replaced`, `MovedGroup`);
  2. Full post-state agreement across every `Contexts` field — `version`,
     `committed_prefixes` (`ever`), `free_blocks`, per-group `group_used`,
     every request's `state`, `rec`, `n`, `group`, `tab`, `live`, `steps`
     (`bound`, `forwarded`, `base`, `top`, `committed_pos`, `out`, `blocks`),
     and every block's `state`, `group`, `key`, and exact slot-by-slot content
     `bval` under the live block-ID bijection (accounting for
     `Permutations(Blocks)` symmetry);
  3. `Contexts::check().is_ok()` and all 12 `ContextSafety.tla` properties
     C1-C12 (`Coherent`, `Retained`, `Keyed`, `Snapshotted`, `Isolated`,
     `Bounded`, `HandoffKeeps`, `FaultKeeps`, `Reserved`, `Published`,
     `Recorded`, `Released`), with 0 mismatches.

Usage:
    tlc_drive.py [CFG ...] [--num N] [--depth D] [--seed S] [--deps-dir DIR]
"""

from __future__ import annotations

import argparse
import concurrent.futures
import glob
import importlib.util
import json
import os
import sys as _tp_sys
import pathlib as _tp_pathlib
_tp_dir = str(_tp_pathlib.Path(__file__).resolve().parents[2])
if _tp_dir not in _tp_sys.path:
    _tp_sys.path.insert(0, _tp_dir)
import tool_paths as _tool_paths

import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
MODEL_ROOT = HERE.parent
VERIF_ROOT = MODEL_ROOT.parent
REPO = VERIF_ROOT.parents[1]
MODEL_DIR = MODEL_ROOT / "model"
CONFIGS_DIR = MODEL_ROOT / "configs"
PROPERTIES_DIR = MODEL_ROOT / "properties"
PROOF_DIR = MODEL_ROOT / "proof"


def _load_module(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


sys.path.insert(0, str(VERIF_ROOT))
shared_hazards = _load_module("_ctx_shared_rust_hazards", VERIF_ROOT / "rust_hazards.py")
shared_drive = _load_module("_ctx_shared_tlc_drive", VERIF_ROOT / "tlc_drive.py")
tlc_sim = _load_module("_ctx_shared_tlc_sim", VERIF_ROOT / "tlc_sim.py")

CORE_MODULES = ("collections", "machine")

ALL_CONFIGS: tuple[str, ...] = (
    "MC_Text",
    "MC_Hybrid",
    "MC_Window",
    "MC_Content",
    "MC_Handoff",
    "MC_Groups",
)

# Static configuration metadata mirroring `configs/MC_*.{tla,cfg}`.
CONFIG_META: dict[str, dict[str, Any]] = {
    "MC_Text": {
        "b": 2,
        "max_len": 5,
        "max_bound": 2,
        "max_in_flight": 2,
        "vocab": ["a", "b"],
        "groups": ["g1"],
        "caps": [5],
        "total_blocks": 5,
        "contexts": [
            {"name": "kv", "kind": "append", "window": 0, "by_content": False},
        ],
        "requests": [
            {"name": "r1", "home": "g1", "prompt": ["a", "b", "a"]},
            {"name": "r2", "home": "g1", "prompt": ["a", "b", "b"]},
        ],
    },
    "MC_Hybrid": {
        "b": 2,
        "max_len": 5,
        "max_bound": 2,
        "max_in_flight": 2,
        "vocab": ["a", "b"],
        "groups": ["g1"],
        "caps": [6],
        "total_blocks": 6,
        "contexts": [
            {"name": "kv", "kind": "append", "window": 0, "by_content": False},
            {"name": "gdn", "kind": "overwrite", "window": 0, "by_content": False},
        ],
        "requests": [
            {"name": "r1", "home": "g1", "prompt": ["a", "b", "a"]},
            {"name": "r2", "home": "g1", "prompt": ["a", "b", "b"]},
        ],
    },
    "MC_Window": {
        "b": 2,
        "max_len": 5,
        "max_bound": 1,
        "max_in_flight": 2,
        "vocab": ["a", "b"],
        "groups": ["g1"],
        "caps": [6],
        "total_blocks": 6,
        "contexts": [
            {"name": "swa", "kind": "append", "window": 2, "by_content": False},
            {"name": "enc", "kind": "append", "window": 0, "by_content": True},
        ],
        "requests": [
            {"name": "r1", "home": "g1", "prompt": ["a", "b", "a"]},
            {"name": "r2", "home": "g1", "prompt": ["b", "a", "b"]},
        ],
    },
    "MC_Content": {
        "b": 2,
        "max_len": 5,
        "max_bound": 1,
        "max_in_flight": 2,
        "vocab": ["a", "b"],
        "groups": ["g1"],
        "caps": [4],
        "total_blocks": 4,
        "contexts": [
            {"name": "enc", "kind": "append", "window": 0, "by_content": True},
        ],
        "requests": [
            {"name": "r1", "home": "g1", "prompt": ["b", "b", "a", "b"]},
            {"name": "r2", "home": "g1", "prompt": ["a", "b", "a"]},
        ],
    },
    "MC_Handoff": {
        "b": 2,
        "max_len": 5,
        "max_bound": 2,
        "max_in_flight": 2,
        "vocab": ["a", "b"],
        "groups": ["g1", "g2"],
        "caps": [5, 5],
        "total_blocks": 5,
        "contexts": [
            {"name": "kv", "kind": "append", "window": 0, "by_content": False},
            {"name": "gdn", "kind": "overwrite", "window": 0, "by_content": False},
        ],
        "requests": [
            {"name": "r1", "home": "g1", "prompt": ["a", "b", "a"]},
        ],
    },
    "MC_Groups": {
        "b": 2,
        "max_len": 5,
        "max_bound": 2,
        "max_in_flight": 2,
        "vocab": ["a", "b"],
        "groups": ["g1", "g2"],
        "caps": [5, 5],
        "total_blocks": 8,
        "contexts": [
            {"name": "kv", "kind": "append", "window": 0, "by_content": False},
            {"name": "gdn", "kind": "overwrite", "window": 0, "by_content": False},
        ],
        "requests": [
            {"name": "r1", "home": "g1", "prompt": ["a", "b", "a"]},
            {"name": "r2", "home": "g2", "prompt": ["a", "b", "b"]},
        ],
    },
}


def simulate_config(cfg: str, num: int, depth: int, seed: int) -> list[list[dict[str, Any]]]:
    """Run TLC `-simulate` on `configs/<cfg>.tla` with `SYMMETRY` stripped.

    Stripping `SYMMETRY Symmetry` avoids materializing `8! = 40,320` block
    permutations at startup in `-simulate` mode (which does not use symmetry
    deduplication), while preserving `SPECIFICATION Spec`, every constant, every
    state invariant, and both action properties (`HandoffKeeps`, `FaultKeeps`).
    """
    tla2tools = tlc_sim.TLA_TOOLS / "tla2tools.jar"
    if not tla2tools.is_file():
        raise FileNotFoundError(f"missing tla2tools.jar at {tla2tools}")
    java = tlc_sim.find_java()

    with tempfile.TemporaryDirectory(prefix=f"tlc-ctx-{cfg}-") as tmp:
        tmp_path = Path(tmp)
        orig_lines = (CONFIGS_DIR / f"{cfg}.cfg").read_text().splitlines()
        cfg_lines = [ln for ln in orig_lines if not ln.strip().startswith("SYMMETRY")]
        cfg_file = tmp_path / f"{cfg}.cfg"
        cfg_file.write_text("\n".join(cfg_lines) + "\n")

        trace_prefix = tmp_path / "trace"
        meta_dir = tmp_path / "meta"
        lib_dirs = [
            str(d)
            for d in (CONFIGS_DIR, MODEL_DIR, PROPERTIES_DIR, PROOF_DIR)
            if d.is_dir()
        ]
        tla_lib = ":".join(lib_dirs)
        env = dict(os.environ, TLA_LIBRARY=tla_lib)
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
            str(cfg_file),
            str(CONFIGS_DIR / f"{cfg}.tla"),
        ]
        res = subprocess.run(cmd, cwd=tmp_path, env=env, capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError(
                f"TLC simulate failed for {cfg} (rc={res.returncode}):\n"
                f"{res.stdout[-2000:]}\n{res.stderr[-2000:]}"
            )
        files = sorted(Path(p) for p in glob.glob(f"{trace_prefix}*"))
        if not files:
            raise RuntimeError(
                f"TLC produced no trace files for {cfg}:\n"
                f"{res.stdout[-2000:]}\n{res.stderr[-2000:]}"
            )
        return [tlc_sim.parse_trace_file(f) for f in files]


CONTEXTS_DRIVER_RS = (
    shared_drive.RUST_JSON_PARSER
    + r"""
use std::collections::{BTreeMap, BTreeSet};
use evoserve_core::contexts::{
    Block, BlockKey, BlockState, ContextDecl, Contexts, Input, KeyForm, Kind, Output, Request,
    RequestState, Step, Token,
};
use evoserve_core::machine::{Machine, drain};

fn ran_count(steps: &[Step]) -> usize {
    steps.iter().take_while(|s| s.forwarded).count()
}

fn sum_bounds(steps: &[Step]) -> usize {
    steps.iter().map(|s| s.bound).sum()
}

fn dev_n(req: &Request) -> usize {
    let rc = ran_count(&req.steps);
    if rc == 0 {
        req.n
    } else {
        req.steps[rc - 1].committed_pos
    }
}

fn dev_rec(req: &Request) -> &[Token] {
    let rc = ran_count(&req.steps);
    if rc == 0 {
        &req.rec
    } else {
        &req.steps[rc - 1].out
    }
}

fn written_max(kept: usize, rest: &[Step]) -> usize {
    rest.iter()
        .filter(|s| s.forwarded)
        .map(|s| s.top)
        .fold(kept, usize::max)
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct ContentVal {
    ver: usize,
    ctx: usize,
    tokens: Vec<Token>,
}

fn mc_next_token(seq: &[Token]) -> Token {
    // MCNext(s) == IF Len(s) % 2 = 1 THEN "b" ELSE "a", with "a" -> 1, "b" -> 2.
    if seq.len() % 2 == 1 { 2 } else { 1 }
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

fn key_content(key: &BlockKey, block_size: usize) -> Vec<Option<ContentVal>> {
    match key.form {
        KeyForm::Content => (0..block_size)
            .map(|j| {
                Some(ContentVal {
                    ver: key.ver,
                    ctx: key.ctx,
                    tokens: vec![key.tokens[j]],
                })
            })
            .collect(),
        KeyForm::Prefix => {
            let base = key.tokens.len() - block_size;
            (0..block_size)
                .map(|j| {
                    Some(ContentVal {
                        ver: key.ver,
                        ctx: key.ctx,
                        tokens: key.tokens[..base + j + 1].to_vec(),
                    })
                })
                .collect()
        }
        KeyForm::Snapshot => (0..block_size)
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

fn parse_tokens(v: &JVal, tok_ids: &BTreeMap<String, Token>) -> Vec<Token> {
    v.as_arr()
        .iter()
        .map(|x| *tok_ids.get(x.as_str()).unwrap_or_else(|| panic!("unknown token {x:?}")))
        .collect()
}

fn parse_phase(s: &str) -> RequestState {
    match s {
        "waiting" => RequestState::Waiting,
        "running" => RequestState::Running,
        "done" => RequestState::Done,
        other => panic!("unknown phase {other:?}"),
    }
}

fn parse_bstate(s: &str) -> BlockState {
    match s {
        "free" => BlockState::Free,
        "private" => BlockState::Private,
        "shared" => BlockState::Shared,
        other => panic!("unknown bstate {other:?}"),
    }
}

fn parse_bkey(
    v: &JVal,
    ctx_ids: &BTreeMap<String, usize>,
    tok_ids: &BTreeMap<String, Token>,
) -> Option<BlockKey> {
    let arr = v.as_arr();
    if arr.is_empty() {
        return None;
    }
    assert_eq!(arr.len(), 4, "expected 4-tuple bkey, got {arr:?}");
    let ver = arr[0].as_usize();
    let ctx = *ctx_ids.get(arr[1].as_str()).expect("bkey ctx");
    let form = match arr[2].as_str() {
        "content" => KeyForm::Content,
        "prefix" => KeyForm::Prefix,
        "snapshot" => KeyForm::Snapshot,
        other => panic!("unknown key form {other:?}"),
    };
    let tokens = parse_tokens(&arr[3], tok_ids);
    Some(BlockKey { ver, ctx, form, tokens })
}

fn parse_bval(
    v: &JVal,
    ctx_ids: &BTreeMap<String, usize>,
    tok_ids: &BTreeMap<String, Token>,
) -> Vec<Option<ContentVal>> {
    v.as_arr()
        .iter()
        .map(|slot| {
            let arr = slot.as_arr();
            if arr.is_empty() {
                None
            } else {
                assert_eq!(arr.len(), 3, "expected 3-tuple slot content, got {arr:?}");
                let ver = arr[0].as_usize();
                let ctx = *ctx_ids.get(arr[1].as_str()).expect("bval ctx");
                let tokens = parse_tokens(&arr[2], tok_ids);
                Some(ContentVal { ver, ctx, tokens })
            }
        })
        .collect()
}

fn collect_priv_blocks_of(decls: &[ContextDecl], blocks: &[Block], req: &Request) -> Vec<usize> {
    let mut out = Vec::new();
    for &cell in &req.live {
        if let Some(lb) = cell {
            out.push(lb);
        }
    }
    for (c, decl) in decls.iter().enumerate() {
        if decl.kind == Kind::Append {
            for &cell in &req.tab[c] {
                if let Some(b) = cell {
                    if blocks[b].state == BlockState::Private {
                        out.push(b);
                    }
                }
            }
        }
    }
    out
}

fn make_block_key_local(ver: usize, decls: &[ContextDecl], bs: usize, c: usize, rec: &[Token], k: usize) -> BlockKey {
    let end = (k + 1) * bs;
    if decls[c].by_content {
        BlockKey {
            ver,
            ctx: c,
            form: KeyForm::Content,
            tokens: rec[k * bs..end].to_vec(),
        }
    } else {
        BlockKey {
            ver,
            ctx: c,
            form: KeyForm::Prefix,
            tokens: rec[..end].to_vec(),
        }
    }
}

fn lookup_shared_local(blocks: &[Block], g: usize, key: &BlockKey) -> Option<usize> {
    blocks
        .iter()
        .enumerate()
        .find(|(_, blk)| blk.state == BlockState::Shared && blk.group == Some(g) && blk.key.as_ref() == Some(key))
        .map(|(i, _)| i)
}

fn next_free_indices(blocks: &[Block], count: usize) -> Vec<usize> {
    if count == 0 {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(count);
    for (i, blk) in blocks.iter().enumerate() {
        if blk.state == BlockState::Free {
            out.push(i);
            if out.len() == count {
                break;
            }
        }
    }
    assert_eq!(out.len(), count, "expected {count} free blocks, found {}", out.len());
    out
}

fn pair_block(
    tla_to_rs: &mut BTreeMap<String, usize>,
    rs_to_tla: &mut BTreeMap<usize, String>,
    b_tla: &str,
    b_rs: usize,
    ctx: &str,
) {
    assert_ne!(b_tla, "none", "{ctx}: cannot pair 'none' with Rust block {b_rs}");
    if let Some(&existing) = tla_to_rs.get(b_tla) {
        assert_eq!(existing, b_rs, "{ctx}: conflicting mapping for TLA block {b_tla}");
        return;
    }
    if let Some(existing) = rs_to_tla.get(&b_rs) {
        assert_eq!(existing, b_tla, "{ctx}: conflicting reverse mapping for Rust block {b_rs}");
        return;
    }
    tla_to_rs.insert(b_tla.to_owned(), b_rs);
    rs_to_tla.insert(b_rs, b_tla.to_owned());
}

fn unpair_tla_freed(
    prev_st: &JVal,
    post_st: &JVal,
    tla_to_rs: &mut BTreeMap<String, usize>,
    rs_to_tla: &mut BTreeMap<usize, String>,
    expected_rs_freed: &[usize],
    ctx: &str,
) {
    let mut tla_freed_rs: BTreeSet<usize> = BTreeSet::new();
    for (b_tla, post_v) in post_st.get("bstate").as_tla_fn() {
        let prev_bs = prev_st.get("bstate").tla_fn_get(&b_tla).as_str();
        if prev_bs != "free" && post_v.as_str() == "free" {
            let b_rs = tla_to_rs
                .remove(&b_tla)
                .unwrap_or_else(|| panic!("{ctx}: freed TLA block {b_tla} missing from bijection"));
            let rev = rs_to_tla.remove(&b_rs);
            assert_eq!(rev.as_deref(), Some(b_tla.as_str()), "{ctx}: reverse bijection mismatch");
            tla_freed_rs.insert(b_rs);
        }
    }
    let exp_set: BTreeSet<usize> = expected_rs_freed.iter().copied().collect();
    assert_eq!(
        tla_freed_rs, exp_set,
        "{ctx}: freed block set mismatch (TLA bijection vs Rust Output.freed)"
    );
}

#[derive(Clone, Debug)]
struct PreReqSnap {
    state: RequestState,
    n: usize,
    group: usize,
    rec: Vec<Token>,
    ran_count: usize,
}

fn assert_c1_to_c12(
    m: &Contexts,
    bval: &[Vec<Option<ContentVal>>],
    pre_reqs: Option<&[PreReqSnap]>,
    action: &str,
    ctx: &str,
) {
    let bs = m.block_size();
    let decls = m.decls();
    let blocks = m.blocks();
    let reqs = m.requests();
    let ver = m.version();
    let has_ow = decls.iter().any(|d| d.kind == Kind::Overwrite);

    // Runtime structural check (`Contexts::check`).
    m.check()
        .unwrap_or_else(|e| panic!("{ctx}: Contexts::check failed: {e}"));

    // C1 Coherent & C2 Retained
    for (r, req) in reqs.iter().enumerate() {
        if req.state != RequestState::Running {
            continue;
        }
        let dn = dev_n(req);
        let drec = dev_rec(req);
        assert_eq!(m.dev_n(r), dn, "{ctx}: dev_n getter mismatch for req {r}");
        assert_eq!(m.dev_rec(r), Some(drec), "{ctx}: dev_rec getter mismatch for req {r}");
        assert!(drec.len() >= req.rec.len(), "{ctx}: C1 DevRec shorter than rec");
        assert_eq!(&drec[..req.rec.len()], req.rec.as_slice(), "{ctx}: C1 DevRec prefix mismatch");
        assert!(req.n <= dn, "{ctx}: C1 n > DevN");

        for (c, decl) in decls.iter().enumerate() {
            match decl.kind {
                Kind::Append => {
                    for i in 0..req.n {
                        let reads = decl.window == 0 || i + decl.window >= req.n;
                        if reads {
                            let b = req.tab[c][i / bs].unwrap_or_else(|| {
                                panic!("{ctx}: C2 Retained violated for req {r} ctx {c} pos {i}")
                            });
                            assert_ne!(blocks[b].state, BlockState::Free, "{ctx}: C2 Retained free block");
                            assert!(
                                bval[b][i % bs].is_some(),
                                "{ctx}: C2 Retained empty slot for req {r} ctx {c} pos {i}"
                            );
                        }
                    }
                    for i in 0..dn {
                        let reads = decl.window == 0 || i + decl.window >= req.n;
                        if reads {
                            if let Some(b) = req.tab[c][i / bs] {
                                let slot = bval[b][i % bs].as_ref().unwrap_or_else(|| {
                                    panic!("{ctx}: C1 Coherent empty slot for req {r} ctx {c} pos {i}")
                                });
                                assert!(i < drec.len(), "{ctx}: C1 Coherent i >= drec.len()");
                                let exp = pos_content(ver, c, decl.by_content, drec, i);
                                assert_eq!(slot, &exp, "{ctx}: C1 Coherent append mismatch req {r} ctx {c} pos {i}");
                            }
                        }
                    }
                }
                Kind::Overwrite => {
                    let lb = req.live[c].unwrap_or_else(|| {
                        panic!("{ctx}: C1 Coherent missing live block for req {r} ctx {c}")
                    });
                    let got = bval[lb][0].as_ref().unwrap_or_else(|| {
                        panic!("{ctx}: C1 Coherent empty live block for req {r} ctx {c}")
                    });
                    assert!(dn <= drec.len(), "{ctx}: C1 Coherent DevN > DevRec.len()");
                    let exp = state_at(ver, c, drec, dn);
                    assert_eq!(got, &exp, "{ctx}: C1 Coherent live mismatch req {r} ctx {c}");
                }
            }
        }
    }

    // C3 Keyed, C4 Snapshotted, C10 Published
    for (b, blk) in blocks.iter().enumerate() {
        if blk.state == BlockState::Shared {
            let key = blk.key.as_ref().expect("shared key");
            let exp_val = key_content(key, bs);
            assert_eq!(bval[b], exp_val, "{ctx}: C3 Keyed violated on block {b}");
            if key.form == KeyForm::Snapshot {
                assert!(
                    m.committed_prefixes().contains(&key.tokens),
                    "{ctx}: C4 Snapshotted violated on block {b} key {key:?}"
                );
            }
            if matches!(key.form, KeyForm::Prefix | KeyForm::Snapshot) {
                assert!(
                    m.committed_prefixes().contains(&key.tokens),
                    "{ctx}: C10 Published violated on block {b} key {key:?}"
                );
            }
        }
    }

    // C9 Reserved & C5 Isolated
    for (b, blk) in blocks.iter().enumerate() {
        if blk.state == BlockState::Private {
            let holders: Vec<usize> = (0..reqs.len()).filter(|&r| m.holds(r, b)).collect();
            assert!(holders.len() <= 1, "{ctx}: C5 Isolated private block {b} holders={holders:?}");
        }
    }
    for (r, req) in reqs.iter().enumerate() {
        for b in 0..blocks.len() {
            if m.holds(r, b) {
                assert_ne!(blocks[b].state, BlockState::Free, "{ctx}: C5 Isolated held free block");
                assert_eq!(blocks[b].group, Some(req.group), "{ctx}: C5 Isolated wrong group");
            }
        }
        if req.state == RequestState::Running {
            let upper = req.n + sum_bounds(&req.steps);
            assert_eq!(m.upper(r), upper, "{ctx}: upper getter mismatch");
            for (c, decl) in decls.iter().enumerate() {
                if decl.kind == Kind::Append {
                    for k in 0..req.tab[c].len() {
                        if k * bs < upper && (k + 1) * bs > req.n {
                            let b = req.tab[c][k].unwrap_or_else(|| {
                                panic!("{ctx}: C9 Reserved missing block req {r} ctx {c} k {k}")
                            });
                            assert_eq!(blocks[b].state, BlockState::Private, "{ctx}: C9 Reserved not private");
                            let holders: Vec<usize> = (0..reqs.len()).filter(|&rr| m.holds(rr, b)).collect();
                            assert_eq!(holders, vec![r], "{ctx}: C9 Reserved wrong holders");
                        }
                    }
                }
            }
        }
        for (j, s) in req.steps.iter().enumerate() {
            let step_upper = req.n + sum_bounds(&req.steps[..=j]);
            for (c, decl) in decls.iter().enumerate() {
                if decl.kind == Kind::Append {
                    for k in 0..s.blocks[c].len() {
                        if k * bs < step_upper && (k + 1) * bs > req.n {
                            if let Some(b) = s.blocks[c][k] {
                                assert_eq!(blocks[b].state, BlockState::Private, "{ctx}: C5 step block not private");
                                let holders: Vec<usize> = (0..reqs.len()).filter(|&rr| m.holds(rr, b)).collect();
                                assert_eq!(holders, vec![r], "{ctx}: C5 step block wrong holders");
                            }
                        }
                    }
                }
            }
        }
        // C12 Released
        if req.state != RequestState::Running {
            assert!(req.steps.is_empty(), "{ctx}: C12 Released non-running request keeps steps");
            for row in &req.tab {
                for &cell in row {
                    if let Some(b) = cell {
                        assert_eq!(
                            blocks[b].state,
                            BlockState::Shared,
                            "{ctx}: C12 Released non-running request holds private block {b}"
                        );
                    }
                }
            }
        }
    }

    // C6 Bounded (already checked inside `m.check()`, double-checked against free_blocks).
    let non_free = blocks.iter().filter(|b| b.state != BlockState::Free).count();
    assert_eq!(blocks.len() - non_free, m.free_blocks(), "{ctx}: C6 free_blocks mismatch");

    // C7 HandoffKeeps, C8 FaultKeeps, C11 Recorded
    if let Some(prev) = pre_reqs {
        for (r, p) in prev.iter().enumerate() {
            let cur = &reqs[r];
            if cur.group != p.group && p.state == RequestState::Running {
                assert_eq!(cur.state, RequestState::Running, "{ctx}: C7 HandoffKeeps state");
                assert_eq!(cur.n, p.n, "{ctx}: C7 HandoffKeeps n");
            }
            if action == "Fault" && p.state == RequestState::Running && (p.ran_count == 0 || !has_ow) {
                assert_eq!(cur.state, RequestState::Running, "{ctx}: C8 FaultKeeps state");
                assert_eq!(cur.n, p.n, "{ctx}: C8 FaultKeeps n");
            }
            assert!(cur.rec.len() >= p.rec.len(), "{ctx}: C11 Recorded truncated rec for req {r}");
            assert_eq!(&cur.rec[..p.rec.len()], p.rec.as_slice(), "{ctx}: C11 Recorded mutated prefix for req {r}");
            for i in p.rec.len()..cur.rec.len() {
                assert_eq!(
                    cur.rec[i],
                    mc_next_token(&cur.rec[..i]),
                    "{ctx}: C11 Recorded non-sampled token at pos {i} for req {r}"
                );
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn assert_state_matches_tla(
    m: &Contexts,
    bval: &[Vec<Option<ContentVal>>],
    st: &JVal,
    req_names: &[String],
    ctx_names: &[String],
    grp_ids: &BTreeMap<String, usize>,
    ctx_ids: &BTreeMap<String, usize>,
    tok_ids: &BTreeMap<String, Token>,
    tla_to_rs: &BTreeMap<String, usize>,
    rs_to_tla: &BTreeMap<usize, String>,
    ctx: &str,
) {
    assert_eq!(m.version(), st.get("ver").as_usize(), "{ctx}: ver mismatch");

    // Committed prefixes (`ever`)
    let exp_ever: BTreeSet<Vec<Token>> = st
        .get("ever")
        .as_tla_set()
        .iter()
        .map(|seq| parse_tokens(seq, tok_ids))
        .collect();
    let got_ever: BTreeSet<Vec<Token>> = m.committed_prefixes().iter().cloned().collect();
    assert_eq!(got_ever, exp_ever, "{ctx}: ever mismatch");

    // Blocks & bijection
    let bstate_entries = st.get("bstate").as_tla_fn();
    assert_eq!(bstate_entries.len(), m.blocks().len(), "{ctx}: block count mismatch");

    let mut exp_free = 0usize;
    let mut exp_used = vec![0usize; grp_ids.len()];
    let mut non_free_tla = 0usize;

    for (b_tla, bs_v) in &bstate_entries {
        let exp_bs = parse_bstate(bs_v.as_str());
        let exp_grp_v = st.get("bgrp").tla_fn_get(b_tla).as_str();
        let exp_key = parse_bkey(st.get("bkey").tla_fn_get(b_tla), ctx_ids, tok_ids);
        let exp_val = parse_bval(st.get("bval").tla_fn_get(b_tla), ctx_ids, tok_ids);

        if exp_bs == BlockState::Free {
            exp_free += 1;
            assert!(
                !tla_to_rs.contains_key(b_tla),
                "{ctx}: free TLA block {b_tla} still mapped in bijection"
            );
            assert_eq!(exp_grp_v, "none");
            assert!(exp_key.is_none());
            assert!(exp_val.iter().all(|s| s.is_none()));
        } else {
            non_free_tla += 1;
            let &b_rs = tla_to_rs.get(b_tla).unwrap_or_else(|| {
                panic!("{ctx}: non-free TLA block {b_tla} missing from bijection")
            });
            assert_eq!(rs_to_tla.get(&b_rs).map(String::as_str), Some(b_tla.as_str()));
            let blk = &m.blocks()[b_rs];
            let exp_g = *grp_ids.get(exp_grp_v).expect("bgrp");
            exp_used[exp_g] += 1;
            assert_eq!(blk.state, exp_bs, "{ctx}: bstate[{b_tla} -> {b_rs}]");
            assert_eq!(blk.group, Some(exp_g), "{ctx}: bgrp[{b_tla} -> {b_rs}]");
            assert_eq!(blk.key, exp_key, "{ctx}: bkey[{b_tla} -> {b_rs}]");
            assert_eq!(bval[b_rs], exp_val, "{ctx}: bval[{b_tla} -> {b_rs}]");
        }
    }
    assert_eq!(tla_to_rs.len(), non_free_tla, "{ctx}: tla_to_rs size");
    assert_eq!(rs_to_tla.len(), non_free_tla, "{ctx}: rs_to_tla size");
    assert_eq!(m.free_blocks(), exp_free, "{ctx}: free_blocks");
    for (g, &u) in exp_used.iter().enumerate() {
        assert_eq!(m.group_used(g), u, "{ctx}: group_used({g})");
    }
    for (b_rs, blk) in m.blocks().iter().enumerate() {
        if blk.state == BlockState::Free {
            assert!(!rs_to_tla.contains_key(&b_rs), "{ctx}: free Rust block {b_rs} still in rs_to_tla");
            assert!(blk.group.is_none());
            assert!(blk.key.is_none());
            assert!(bval[b_rs].iter().all(|s| s.is_none()), "{ctx}: free Rust block {b_rs} has non-empty bval");
        }
    }

    // Requests
    assert_eq!(m.requests().len(), req_names.len());
    let map_cell = |cell: Option<usize>| -> String {
        match cell {
            None => "none".to_owned(),
            Some(b_rs) => rs_to_tla
                .get(&b_rs)
                .unwrap_or_else(|| panic!("{ctx}: held Rust block {b_rs} missing from rs_to_tla"))
                .clone(),
        }
    };
    for (r, r_name) in req_names.iter().enumerate() {
        let req = &m.requests()[r];
        let exp_phase = parse_phase(st.get("phase").tla_fn_get(r_name).as_str());
        let exp_rec = parse_tokens(st.get("rec").tla_fn_get(r_name), tok_ids);
        let exp_n = st.get("n").tla_fn_get(r_name).as_usize();
        let exp_g = *grp_ids.get(st.get("grp").tla_fn_get(r_name).as_str()).unwrap();
        assert_eq!(req.state, exp_phase, "{ctx}: phase[{r_name}]");
        assert_eq!(req.rec, exp_rec, "{ctx}: rec[{r_name}]");
        assert_eq!(req.n, exp_n, "{ctx}: n[{r_name}]");
        assert_eq!(req.group, exp_g, "{ctx}: grp[{r_name}]");

        let tab_r = st.get("tab").tla_fn_get(r_name);
        let live_r = st.get("live").tla_fn_get(r_name);
        for (c, c_name) in ctx_names.iter().enumerate() {
            let exp_row: Vec<&str> = tab_r.tla_fn_get(c_name).as_arr().iter().map(|v| v.as_str()).collect();
            let got_row: Vec<String> = req.tab[c].iter().map(|&cell| map_cell(cell)).collect();
            assert_eq!(got_row.len(), exp_row.len(), "{ctx}: tab[{r_name}][{c_name}] len");
            for (k, (g_s, e_s)) in got_row.iter().zip(exp_row.iter()).enumerate() {
                assert_eq!(g_s.as_str(), *e_s, "{ctx}: tab[{r_name}][{c_name}][{k}]");
            }
            let exp_live = live_r.tla_fn_get(c_name).as_str();
            let got_live = map_cell(req.live[c]);
            assert_eq!(got_live.as_str(), exp_live, "{ctx}: live[{r_name}][{c_name}]");
        }

        let steps_r = st.get("steps").tla_fn_get(r_name).as_arr();
        assert_eq!(req.steps.len(), steps_r.len(), "{ctx}: steps[{r_name}] len");
        for (si, step_tla) in steps_r.iter().enumerate() {
            let s = &req.steps[si];
            assert_eq!(s.bound, step_tla.get("bound").as_usize(), "{ctx}: steps[{r_name}][{si}].bound");
            assert_eq!(s.forwarded, step_tla.get("fwd").as_bool(), "{ctx}: steps[{r_name}][{si}].fwd");
            assert_eq!(s.base, step_tla.get("base").as_usize(), "{ctx}: steps[{r_name}][{si}].base");
            assert_eq!(s.top, step_tla.get("top").as_usize(), "{ctx}: steps[{r_name}][{si}].top");
            assert_eq!(s.committed_pos, step_tla.get("m").as_usize(), "{ctx}: steps[{r_name}][{si}].m");
            assert_eq!(s.out, parse_tokens(step_tla.get("out"), tok_ids), "{ctx}: steps[{r_name}][{si}].out");
            let step_upper = req.n + sum_bounds(&req.steps[..=si]);
            let blk_fn = step_tla.get("blk");
            for (c, c_name) in ctx_names.iter().enumerate() {
                if m.decls()[c].kind == Kind::Append {
                    let exp_row: Vec<&str> = blk_fn.tla_fn_get(c_name).as_arr().iter().map(|v| v.as_str()).collect();
                    assert_eq!(s.blocks[c].len(), exp_row.len(), "{ctx}: steps[{r_name}][{si}].blk[{c_name}] len");
                    for (k, (&cell, &e_s)) in s.blocks[c].iter().zip(exp_row.iter()).enumerate() {
                        if k * m.block_size() < step_upper && (k + 1) * m.block_size() > req.n {
                            let g_s = map_cell(cell);
                            assert_eq!(g_s.as_str(), e_s, "{ctx}: steps[{r_name}][{si}].blk[{c_name}][{k}]");
                        } else {
                            assert_eq!(
                                cell.is_some(),
                                e_s != "none",
                                "{ctx}: steps[{r_name}][{si}].blk[{c_name}][{k}] presence mismatch"
                            );
                        }
                    }
                }
            }
        }
    }
}

fn main() {
    let path = std::env::args().nth(1).expect("JSON path");
    let raw = std::fs::read_to_string(&path).expect("read JSON");
    let root = JParser::new(&raw).parse();
    let cfg_name = root.get("config").as_str();
    let meta = root.get("meta");
    let traces = root.get("traces").as_arr();

    let bs = meta.get("b").as_usize();
    let max_len = meta.get("max_len").as_usize();
    let max_bound = meta.get("max_bound").as_usize();
    let max_in_flight = meta.get("max_in_flight").as_usize();
    let total_blocks = meta.get("total_blocks").as_usize();
    let ni = (max_len + bs - 1) / bs;

    let tok_ids: BTreeMap<String, Token> = meta
        .get("vocab")
        .as_arr()
        .iter()
        .enumerate()
        .map(|(i, v)| (v.as_str().to_owned(), (i + 1) as Token))
        .collect();

    let grp_ids: BTreeMap<String, usize> = meta
        .get("groups")
        .as_arr()
        .iter()
        .enumerate()
        .map(|(i, v)| (v.as_str().to_owned(), i))
        .collect();

    let caps: Vec<usize> = meta.get("caps").as_arr().iter().map(|v| v.as_usize()).collect();

    let mut decls: Vec<ContextDecl> = Vec::new();
    let mut ctx_names: Vec<String> = Vec::new();
    let mut ctx_ids: BTreeMap<String, usize> = BTreeMap::new();
    for (ci, cv) in meta.get("contexts").as_arr().iter().enumerate() {
        let name = cv.get("name").as_str().to_owned();
        let kind = match cv.get("kind").as_str() {
            "append" => Kind::Append,
            "overwrite" => Kind::Overwrite,
            other => panic!("unknown kind {other:?}"),
        };
        let window = cv.get("window").as_usize();
        let by_content = cv.get("by_content").as_bool();
        decls.push(ContextDecl::new(name.clone(), kind, window, by_content));
        ctx_ids.insert(name.clone(), ci);
        ctx_names.push(name);
    }

    let mut req_names: Vec<String> = Vec::new();
    let mut req_ids: BTreeMap<String, usize> = BTreeMap::new();
    let mut req_inits: Vec<(usize, Vec<Token>)> = Vec::new();
    for (ri, rv) in meta.get("requests").as_arr().iter().enumerate() {
        let name = rv.get("name").as_str().to_owned();
        let home = *grp_ids.get(rv.get("home").as_str()).unwrap();
        let prompt = parse_tokens(rv.get("prompt"), &tok_ids);
        req_ids.insert(name.clone(), ri);
        req_names.push(name);
        req_inits.push((home, prompt));
    }

    let mut total_steps = 0usize;
    let mut actions_seen: BTreeSet<String> = BTreeSet::new();

    for (ti, tr) in traces.iter().enumerate() {
        let steps = tr.as_arr();
        let init_st = steps[0].get("state");

        let mut m = Contexts::new(
            bs,
            max_len,
            max_bound,
            max_in_flight,
            decls.clone(),
            caps.clone(),
            total_blocks,
        );
        for (ri, (home, prompt)) in req_inits.iter().enumerate() {
            m.take(Input::AddRequest {
                home: *home,
                prompt: prompt.clone(),
            });
            assert_eq!(drain(&mut m), vec![Output::Added { request: ri }]);
        }

        let mut tla_to_rs: BTreeMap<String, usize> = BTreeMap::new();
        let mut rs_to_tla: BTreeMap<usize, String> = BTreeMap::new();
        let mut bval: Vec<Vec<Option<ContentVal>>> = vec![vec![None; bs]; total_blocks];

        let init_ctx = format!("{cfg_name} trace#{ti} Init");
        assert_state_matches_tla(
            &m, &bval, init_st, &req_names, &ctx_names, &grp_ids, &ctx_ids, &tok_ids, &tla_to_rs,
            &rs_to_tla, &init_ctx,
        );
        assert_c1_to_c12(&m, &bval, None, "Init", &init_ctx);

        for si in 1..steps.len() {
            let step = &steps[si];
            let prev_st = steps[si - 1].get("state");
            let post_st = step.get("state");
            let act = step.get("action").as_str();
            let args = step.get("args").as_arr();
            let ctx = format!("{cfg_name} trace#{ti} step#{si} {act}");
            actions_seen.insert(act.to_owned());
            total_steps += 1;

            let pre_blocks = m.blocks().to_vec();
            let pre_reqs_full = m.requests().to_vec();
            let pre_ver = m.version();
            let pre_snaps: Vec<PreReqSnap> = pre_reqs_full
                .iter()
                .map(|r| PreReqSnap {
                    state: r.state,
                    n: r.n,
                    group: r.group,
                    rec: r.rec.clone(),
                    ran_count: ran_count(&r.steps),
                })
                .collect();

            match act {
                "Admit" => {
                    let r_name = args[0].as_str();
                    let r = *req_ids.get(r_name).unwrap();
                    let ow_ctxs: Vec<usize> = decls
                        .iter()
                        .enumerate()
                        .filter(|(_, d)| d.kind == Kind::Overwrite)
                        .map(|(c, _)| c)
                        .collect();
                    let free_bs = next_free_indices(&pre_blocks, ow_ctxs.len());
                    let exp_live: Vec<(usize, usize)> = ow_ctxs.into_iter().zip(free_bs).collect();
                    let exp_prefix = post_st.get("n").tla_fn_get(r_name).as_usize();
                    let exp_group = pre_reqs_full[r].group;

                    m.take(Input::Admit { request: r });
                    let outs = drain(&mut m);
                    assert_eq!(
                        outs,
                        vec![Output::Admitted {
                            request: r,
                            group: exp_group,
                            prefix: exp_prefix,
                            live_blocks: exp_live.clone(),
                        }],
                        "{ctx}: Output::Admitted mismatch"
                    );

                    let post_live_r = post_st.get("live").tla_fn_get(r_name);
                    for (c, b_rs) in exp_live {
                        let b_tla = post_live_r.tla_fn_get(&ctx_names[c]).as_str();
                        pair_block(&mut tla_to_rs, &mut rs_to_tla, b_tla, b_rs, &ctx);
                        bval[b_rs] = vec![None; bs];
                        bval[b_rs][0] = Some(state_at(pre_ver, c, &pre_reqs_full[r].rec, exp_prefix));
                    }
                }
                "Pick" => {
                    let r_name = args[0].as_str();
                    let r = *req_ids.get(r_name).unwrap();
                    let from = pre_reqs_full[r].n + sum_bounds(&pre_reqs_full[r].steps);
                    let post_steps = post_st.get("steps").tla_fn_get(r_name).as_arr();
                    let last_step = post_steps.last().expect("post step after Pick");
                    let bound = last_step.get("bound").as_usize();
                    let top = from + bound;

                    let mut need_slots: Vec<(usize, usize)> = Vec::new();
                    for (c, d) in decls.iter().enumerate() {
                        if d.kind == Kind::Append {
                            for k in 0..ni {
                                if k * bs < top && (k + 1) * bs > from && pre_reqs_full[r].tab[c][k].is_none() {
                                    need_slots.push((c, k));
                                }
                            }
                        }
                    }
                    let free_bs = next_free_indices(&pre_blocks, need_slots.len());
                    let exp_alloc: Vec<(usize, usize, usize)> = need_slots
                        .into_iter()
                        .zip(free_bs)
                        .map(|((c, k), b)| (c, k, b))
                        .collect();

                    m.take(Input::Pick { request: r, bound });
                    let outs = drain(&mut m);
                    assert_eq!(
                        outs,
                        vec![Output::Picked {
                            request: r,
                            base: from,
                            top,
                            allocated: exp_alloc.clone(),
                        }],
                        "{ctx}: Output::Picked mismatch"
                    );

                    let post_tab_r = post_st.get("tab").tla_fn_get(r_name);
                    for (c, k, b_rs) in exp_alloc {
                        let b_tla = post_tab_r.tla_fn_get(&ctx_names[c]).as_arr()[k].as_str();
                        pair_block(&mut tla_to_rs, &mut rs_to_tla, b_tla, b_rs, &ctx);
                    }
                }
                "Forward" => {
                    let r_name = args[0].as_str();
                    let r = *req_ids.get(r_name).unwrap();
                    let rc = ran_count(&pre_reqs_full[r].steps);
                    let s_pre = &pre_reqs_full[r].steps[rc];
                    let post_step = &post_st.get("steps").tla_fn_get(r_name).as_arr()[rc];
                    let base = dev_n(&pre_reqs_full[r]);
                    let top = base + s_pre.bound;
                    let drec = dev_rec(&pre_reqs_full[r]);
                    let l = drec.len();
                    let post_inputs = parse_tokens(post_step.get("inputs"), &tok_ids);
                    let post_m = post_step.get("m").as_usize();
                    let post_out = parse_tokens(post_step.get("out"), &tok_ids);

                    let tokens = if top < l {
                        assert_eq!(post_m, top, "{ctx}: prefill forward m mismatch");
                        assert_eq!(post_out.as_slice(), drec, "{ctx}: prefill forward out mismatch");
                        Vec::new()
                    } else {
                        let mut expected_acc = 0usize;
                        while l + expected_acc < top
                            && post_inputs[l + expected_acc] == mc_next_token(&post_inputs[..l + expected_acc])
                        {
                            expected_acc += 1;
                        }
                        assert_eq!(post_m, l + expected_acc, "{ctx}: accepted draft count mismatch");
                        let mut exp_out = post_inputs[..post_m].to_vec();
                        exp_out.push(mc_next_token(&post_inputs[..post_m]));
                        assert_eq!(post_out, exp_out, "{ctx}: forward out mismatch");
                        post_out[l..].to_vec()
                    };

                    m.take(Input::Forward { request: r, tokens });
                    let outs = drain(&mut m);
                    assert_eq!(outs, vec![Output::Forwarded { request: r }], "{ctx}: Output::Forwarded");

                    for (c, decl) in decls.iter().enumerate() {
                        match decl.kind {
                            Kind::Append => {
                                for i in base..top {
                                    let b = s_pre.blocks[c][i / bs].expect("forward append block");
                                    bval[b][i % bs] = Some(pos_content(pre_ver, c, decl.by_content, &post_inputs, i));
                                }
                            }
                            Kind::Overwrite => {
                                if let Some(lb) = pre_reqs_full[r].live[c] {
                                    bval[lb] = vec![None; bs];
                                    bval[lb][0] = Some(state_at(pre_ver, c, &post_inputs, post_m));
                                }
                            }
                        }
                    }
                }
                "Commit" => {
                    let r_name = args[0].as_str();
                    let r = *req_ids.get(r_name).unwrap();
                    let g = pre_reqs_full[r].group;
                    let s = &pre_reqs_full[r].steps[0];
                    let rest = &pre_reqs_full[r].steps[1..];
                    let m_pos = s.committed_pos;
                    let post_rec = parse_tokens(post_st.get("rec").tla_fn_get(r_name), &tok_ids);
                    assert_eq!(post_rec, s.out, "{ctx}: post rec != s.out");

                    let reserved = m_pos + sum_bounds(rest);
                    let written = written_max(m_pos, rest);
                    let qb = (m_pos / bs) * bs;
                    let boundary = if qb > s.base { qb } else { 0 };
                    let done = post_rec.len() >= max_len;

                    // Determine which overwritten contexts TLC snapshotted.
                    let mut snapshots: Vec<usize> = Vec::new();
                    let mut new_snap_tla: BTreeMap<usize, String> = BTreeMap::new();
                    if boundary > 0 {
                        let snap_k = (boundary / bs) - 1;
                        for (c, decl) in decls.iter().enumerate() {
                            if decl.kind != Kind::Overwrite {
                                continue;
                            }
                            let snap_key = BlockKey {
                                ver: pre_ver,
                                ctx: c,
                                form: KeyForm::Snapshot,
                                tokens: post_rec[..boundary].to_vec(),
                            };
                            // Check if TLC allocated a fresh shared block for this snapshot key.
                            let mut found_new_tla: Option<String> = None;
                            for (b_tla, post_bs_v) in post_st.get("bstate").as_tla_fn() {
                                if prev_st.get("bstate").tla_fn_get(&b_tla).as_str() == "free"
                                    && post_bs_v.as_str() == "shared"
                                {
                                    let bk = parse_bkey(post_st.get("bkey").tla_fn_get(&b_tla), &ctx_ids, &tok_ids);
                                    if bk.as_ref() == Some(&snap_key) {
                                        found_new_tla = Some(b_tla);
                                        break;
                                    }
                                }
                            }
                            if let Some(bt) = found_new_tla {
                                snapshots.push(c);
                                new_snap_tla.insert(c, bt);
                            } else if !done {
                                let cell = post_st.get("tab").tla_fn_get(r_name).tla_fn_get(&ctx_names[c]).as_arr()[snap_k].as_str();
                                if cell != "none" {
                                    snapshots.push(c);
                                }
                            }
                        }
                    }

                    // Predict exact `Output::Committed` fields before stepping.
                    let mut sim_blocks = pre_blocks.clone();
                    let mut exp_published: Vec<(usize, BlockKey)> = Vec::new();
                    let mut exp_protect_ro: Vec<usize> = Vec::new();
                    let mut exp_new_snap_rs: BTreeMap<usize, usize> = BTreeMap::new();
                    for &c in &snapshots {
                        let snap_key = BlockKey {
                            ver: pre_ver,
                            ctx: c,
                            form: KeyForm::Snapshot,
                            tokens: post_rec[..boundary].to_vec(),
                        };
                        if lookup_shared_local(&sim_blocks, g, &snap_key).is_none() {
                            let b_rs = next_free_indices(&sim_blocks, 1)[0];
                            sim_blocks[b_rs].state = BlockState::Shared;
                            sim_blocks[b_rs].group = Some(g);
                            sim_blocks[b_rs].key = Some(snap_key.clone());
                            exp_published.push((b_rs, snap_key));
                            exp_protect_ro.push(b_rs);
                            exp_new_snap_rs.insert(c, b_rs);
                        }
                    }

                    let mut exp_freed: Vec<usize> = Vec::new();
                    for (c, decl) in decls.iter().enumerate() {
                        if decl.kind != Kind::Append {
                            continue;
                        }
                        let win = decl.window;
                        for k in 0..ni {
                            let Some(b) = pre_reqs_full[r].tab[c][k] else {
                                continue;
                            };
                            let start = k * bs;
                            let end = (k + 1) * bs;
                            let is_priv = sim_blocks[b].state == BlockState::Private;
                            let unheld = win > 0 && win <= m_pos && end <= m_pos - win;
                            let dropped = is_priv && (start >= reserved || unheld);
                            let full = is_priv && end <= m_pos && !unheld;
                            if dropped || unheld {
                                if dropped {
                                    exp_freed.push(b);
                                }
                            } else if full {
                                let key = make_block_key_local(pre_ver, &decls, bs, c, &post_rec, k);
                                if lookup_shared_local(&sim_blocks, g, &key).is_some() {
                                    exp_freed.push(b);
                                } else {
                                    exp_published.push((b, key));
                                    exp_protect_ro.push(b);
                                }
                            } else if done && is_priv {
                                exp_freed.push(b);
                            }
                        }
                    }
                    if done {
                        for (c, decl) in decls.iter().enumerate() {
                            if decl.kind == Kind::Overwrite {
                                exp_freed.push(pre_reqs_full[r].live[c].expect("done live block"));
                            }
                        }
                    }

                    let exp_out = Output::Committed {
                        request: r,
                        committed_pos: if done { 0 } else { m_pos },
                        done,
                        published: exp_published,
                        freed: exp_freed.clone(),
                        protect_read_only: exp_protect_ro,
                    };

                    m.take(Input::Commit {
                        request: r,
                        snapshots: snapshots.clone(),
                    });
                    let outs = drain(&mut m);
                    assert_eq!(outs, vec![exp_out], "{ctx}: Output::Committed mismatch");

                    // Update bijection: unpair freed blocks, pair new snapshot blocks.
                    unpair_tla_freed(prev_st, post_st, &mut tla_to_rs, &mut rs_to_tla, &exp_freed, &ctx);
                    assert_eq!(exp_new_snap_rs.len(), new_snap_tla.len(), "{ctx}: new snap count");
                    for (c, b_rs) in &exp_new_snap_rs {
                        let b_tla = new_snap_tla.get(c).expect("matching new TLA snap block");
                        pair_block(&mut tla_to_rs, &mut rs_to_tla, b_tla, *b_rs, &ctx);
                        bval[*b_rs] = vec![None; bs];
                        bval[*b_rs][0] = Some(state_at(pre_ver, *c, &post_rec, boundary));
                    }

                    // Update shadow `bval`: clear freed blocks and uncommitted slots > written.
                    for &b_rs in &exp_freed {
                        bval[b_rs] = vec![None; bs];
                    }
                    if !done {
                        for (c, decl) in decls.iter().enumerate() {
                            if decl.kind == Kind::Append {
                                for k in 0..ni {
                                    if let Some(b_rs) = m.requests()[r].tab[c][k] {
                                        if m.blocks()[b_rs].state == BlockState::Private {
                                            for j in 0..bs {
                                                let pos = k * bs + j;
                                                if pos >= written && pos < s.top {
                                                    bval[b_rs][j] = None;
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                "Discard" => {
                    let r_name = args[0].as_str();
                    let r = *req_ids.get(r_name).unwrap();
                    let exp_freed = collect_priv_blocks_of(&decls, &pre_blocks, &pre_reqs_full[r]);

                    m.take(Input::Discard { request: r });
                    let outs = drain(&mut m);
                    assert_eq!(
                        outs,
                        vec![Output::Discarded {
                            request: r,
                            freed: exp_freed.clone(),
                        }],
                        "{ctx}: Output::Discarded mismatch"
                    );
                    unpair_tla_freed(prev_st, post_st, &mut tla_to_rs, &mut rs_to_tla, &exp_freed, &ctx);
                    for &b_rs in &exp_freed {
                        bval[b_rs] = vec![None; bs];
                    }
                }
                "Preempt" => {
                    let r_name = args[0].as_str();
                    let r = *req_ids.get(r_name).unwrap();
                    let exp_freed = collect_priv_blocks_of(&decls, &pre_blocks, &pre_reqs_full[r]);

                    m.take(Input::Preempt { request: r });
                    let outs = drain(&mut m);
                    assert_eq!(
                        outs,
                        vec![Output::Preempted {
                            request: r,
                            freed: exp_freed.clone(),
                        }],
                        "{ctx}: Output::Preempted mismatch"
                    );
                    unpair_tla_freed(prev_st, post_st, &mut tla_to_rs, &mut rs_to_tla, &exp_freed, &ctx);
                    for &b_rs in &exp_freed {
                        bval[b_rs] = vec![None; bs];
                    }
                }
                "Reclaim" => {
                    let b_tla = args[0].as_str();
                    let b_rs = *tla_to_rs.get(b_tla).expect("reclaim block mapped");

                    m.take(Input::Reclaim { block: b_rs });
                    let outs = drain(&mut m);
                    assert_eq!(outs, vec![Output::Reclaimed { block: b_rs }], "{ctx}: Output::Reclaimed");
                    unpair_tla_freed(prev_st, post_st, &mut tla_to_rs, &mut rs_to_tla, &[b_rs], &ctx);
                    bval[b_rs] = vec![None; bs];
                }
                "Fault" => {
                    let has_ow = decls.iter().any(|d| d.kind == Kind::Overwrite);
                    let mut exp_reset = Vec::new();
                    let mut exp_kept = Vec::new();
                    let mut exp_freed = Vec::new();
                    for (r, req) in pre_reqs_full.iter().enumerate() {
                        if req.state == RequestState::Running && !req.steps.is_empty() {
                            let is_fwd = req.steps[0].forwarded;
                            if is_fwd && has_ow {
                                exp_freed.extend(collect_priv_blocks_of(&decls, &pre_blocks, req));
                                exp_reset.push(r);
                            } else {
                                let base = req.n;
                                for (c, decl) in decls.iter().enumerate() {
                                    if decl.kind == Kind::Append {
                                        for k in 0..ni {
                                            if k * bs >= base {
                                                if let Some(b) = req.tab[c][k] {
                                                    exp_freed.push(b);
                                                }
                                            }
                                        }
                                    }
                                }
                                exp_kept.push(r);
                            }
                        }
                    }

                    m.take(Input::Fault);
                    let outs = drain(&mut m);
                    assert_eq!(
                        outs,
                        vec![Output::FaultRecovered {
                            reset: exp_reset,
                            kept: exp_kept.clone(),
                            freed: exp_freed.clone(),
                        }],
                        "{ctx}: Output::FaultRecovered mismatch"
                    );
                    unpair_tla_freed(prev_st, post_st, &mut tla_to_rs, &mut rs_to_tla, &exp_freed, &ctx);
                    for &b_rs in &exp_freed {
                        bval[b_rs] = vec![None; bs];
                    }
                    for &r in &exp_kept {
                        let base = pre_reqs_full[r].n;
                        for (c, decl) in decls.iter().enumerate() {
                            if decl.kind == Kind::Append {
                                for k in 0..ni {
                                    if let Some(b_rs) = m.requests()[r].tab[c][k] {
                                        if m.blocks()[b_rs].state == BlockState::Private {
                                            for j in 0..bs {
                                                if k * bs + j >= base {
                                                    bval[b_rs][j] = None;
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                "Replace" => {
                    let mut exp_freed = Vec::new();
                    for req in &pre_reqs_full {
                        if req.state == RequestState::Running {
                            exp_freed.extend(collect_priv_blocks_of(&decls, &pre_blocks, req));
                        }
                    }
                    let exp_ver = pre_ver + 1;

                    m.take(Input::Replace { decls: None });
                    let outs = drain(&mut m);
                    assert_eq!(
                        outs,
                        vec![Output::Replaced {
                            ver: exp_ver,
                            freed: exp_freed.clone(),
                        }],
                        "{ctx}: Output::Replaced mismatch"
                    );
                    unpair_tla_freed(prev_st, post_st, &mut tla_to_rs, &mut rs_to_tla, &exp_freed, &ctx);
                    for &b_rs in &exp_freed {
                        bval[b_rs] = vec![None; bs];
                    }
                }
                "Move" => {
                    let r_name = args[0].as_str();
                    let g2_name = args[1].as_str();
                    let r = *req_ids.get(r_name).unwrap();
                    let from = pre_reqs_full[r].group;
                    let to = *grp_ids.get(g2_name).unwrap();

                    m.take(Input::MoveGroup { request: r, group: to });
                    let outs = drain(&mut m);
                    assert_eq!(outs.len(), 1, "{ctx}: expected 1 Output::MovedGroup");

                    if pre_reqs_full[r].state == RequestState::Waiting {
                        assert_eq!(
                            outs[0],
                            Output::MovedGroup {
                                request: r,
                                from,
                                to,
                                copies: Vec::new(),
                                freed: Vec::new(),
                            },
                            "{ctx}: waiting Move output mismatch"
                        );
                    } else {
                        let exp_freed = collect_priv_blocks_of(&decls, &pre_blocks, &pre_reqs_full[r]);
                        let post_req = &m.requests()[r];
                        let mut exp_copies: Vec<(usize, usize)> = Vec::new();
                        let mut seen_src: BTreeSet<usize> = BTreeSet::new();
                        for c in 0..decls.len() {
                            for k in 0..ni {
                                if let (Some(src), Some(dst)) = (pre_reqs_full[r].tab[c][k], post_req.tab[c][k]) {
                                    if pre_blocks[dst].state == BlockState::Free && seen_src.insert(src) {
                                        exp_copies.push((src, dst));
                                    }
                                }
                            }
                        }
                        for c in 0..decls.len() {
                            if let (Some(src), Some(dst)) = (pre_reqs_full[r].live[c], post_req.live[c]) {
                                if pre_blocks[dst].state == BlockState::Free && seen_src.insert(src) {
                                    exp_copies.push((src, dst));
                                }
                            }
                        }
                        assert_eq!(
                            outs[0],
                            Output::MovedGroup {
                                request: r,
                                from,
                                to,
                                copies: exp_copies.clone(),
                                freed: exp_freed.clone(),
                            },
                            "{ctx}: running Move output mismatch"
                        );

                        // Update shadow `bval` (copy first, then clear freed).
                        let pre_bval = bval.clone();
                        for &(src, dst) in &exp_copies {
                            bval[dst] = pre_bval[src].clone();
                        }
                        for &b_rs in &exp_freed {
                            bval[b_rs] = vec![None; bs];
                        }

                        // Update bijection: unpair freed private blocks, pair newly allocated blocks in `to`.
                        unpair_tla_freed(prev_st, post_st, &mut tla_to_rs, &mut rs_to_tla, &exp_freed, &ctx);
                        let post_tab_r = post_st.get("tab").tla_fn_get(r_name);
                        let post_live_r = post_st.get("live").tla_fn_get(r_name);
                        for (c, c_name) in ctx_names.iter().enumerate() {
                            let row_tla = post_tab_r.tla_fn_get(c_name).as_arr();
                            for k in 0..ni {
                                let bt = row_tla[k].as_str();
                                if bt != "none" && prev_st.get("bstate").tla_fn_get(bt).as_str() == "free" {
                                    let b_rs = post_req.tab[c][k].expect("post move tab cell");
                                    pair_block(&mut tla_to_rs, &mut rs_to_tla, bt, b_rs, &ctx);
                                }
                            }
                            let lt = post_live_r.tla_fn_get(c_name).as_str();
                            if lt != "none" && prev_st.get("bstate").tla_fn_get(lt).as_str() == "free" {
                                let b_rs = post_req.live[c].expect("post move live cell");
                                pair_block(&mut tla_to_rs, &mut rs_to_tla, lt, b_rs, &ctx);
                            }
                        }
                    }
                }
                other => panic!("{ctx}: unhandled Contexts.tla action {other:?}"),
            }

            assert_state_matches_tla(
                &m, &bval, post_st, &req_names, &ctx_names, &grp_ids, &ctx_ids, &tok_ids,
                &tla_to_rs, &rs_to_tla, &ctx,
            );
            assert_c1_to_c12(&m, &bval, Some(&pre_snaps), act, &ctx);
        }
    }

    println!(
        "ok    tlc->rust context-layer {cfg_name}: {} traces, {} steps, {} actions ({}), 0 mismatches",
        traces.len(),
        total_steps,
        actions_seen.len(),
        actions_seen.into_iter().collect::<Vec<_>>().join(",")
    );
}
"""
)


def compile_driver(tmp_path: Path, deps_tuple: tuple[Path, Path, Path, Path]) -> Path:
    """Compile isolated `evoserve_core` (`collections`, `machine`, `contexts`) + driver binary."""
    deps, vstd_rlib, builtin_rlib, macros_so = deps_tuple
    rustc = _tool_paths.find_rustc()
    src_dir = tmp_path / "src"
    model_stub = shared_hazards.ModelSpec(
        name="context-layer",
        core_modules=CORE_MODULES,
        core_dirs=("contexts",),
        harness_rs="",
        hazards=(),
    )
    shared_hazards.copy_core_subset(model_stub, src_dir)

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
        raise RuntimeError(f"Failed compiling isolated evoserve_core:\n{res_lib.stderr}")

    drv_src = tmp_path / "driver.rs"
    drv_src.write_text(CONTEXTS_DRIVER_RS)
    drv_bin = tmp_path / "driver"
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
            f"evoserve_core={core_rlib}",
            str(drv_src),
            "-o",
            str(drv_bin),
        ],
        capture_output=True,
        text=True,
    )
    if res_bin.returncode != 0:
        raise RuntimeError(f"Failed compiling Contexts replay driver:\n{res_bin.stderr}")
    return drv_bin


def run_config(
    cfg: str,
    drv_bin: Path,
    tmp_path: Path,
    num: int,
    depth: int,
    seed: int,
) -> tuple[bool, str]:
    try:
        traces = simulate_config(cfg, num=num, depth=depth, seed=seed)
        payload = {
            "config": cfg,
            "meta": CONFIG_META[cfg],
            "traces": traces,
        }
        json_path = tmp_path / f"{cfg}.json"
        json_path.write_text(json.dumps(payload))
        res = subprocess.run(
            [str(drv_bin), str(json_path)],
            capture_output=True,
            text=True,
            timeout=60,
        )
        if res.returncode == 0:
            return True, res.stdout.strip()
        return (
            False,
            f"FAIL  tlc->rust context-layer {cfg}: rc={res.returncode}\n"
            f"{res.stdout[-1200:]}\n{res.stderr[-1200:]}",
        )
    except Exception as exc:
        return False, f"FAIL  tlc->rust context-layer {cfg}: {exc}"


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Bidirectional TLC -> Rust cross-check for Contexts across all 6 configs."
    )
    ap.add_argument("configs", nargs="*", help="Configs to check (default: all 6)")
    ap.add_argument("--num", type=int, default=30, help="Simulated traces per config")
    ap.add_argument("--depth", type=int, default=35, help="Max step depth per trace")
    ap.add_argument("--seed", type=int, default=12345, help="Base TLC simulation seed")
    ap.add_argument("--deps-dir", type=Path, default=None)
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()

    cfgs = tuple(args.configs) if args.configs else ALL_CONFIGS
    for c in cfgs:
        if c not in CONFIG_META:
            raise SystemExit(f"Unknown config {c!r}; valid: {', '.join(ALL_CONFIGS)}")

    deps_tuple = shared_hazards.find_compatible_verus_deps(args.deps_dir)

    with tempfile.TemporaryDirectory(prefix="tlc-drive-ctx-") as tmp:
        tmp_path = Path(tmp)
        drv_bin = compile_driver(tmp_path, deps_tuple)

        all_ok = True
        with concurrent.futures.ThreadPoolExecutor(max_workers=min(args.workers, len(cfgs))) as pool:
            futs = [
                pool.submit(
                    run_config,
                    cfg,
                    drv_bin,
                    tmp_path,
                    args.num,
                    args.depth,
                    args.seed + idx,
                )
                for idx, cfg in enumerate(cfgs)
            ]
            for fut in futs:
                ok, msg = fut.result()
                print(msg)
                if not ok:
                    all_ok = False

    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
