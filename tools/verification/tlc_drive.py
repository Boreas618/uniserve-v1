#!/usr/bin/env python3
"""Bidirectional TLC -> Rust cross-check driver for `evoserve-core` machines.

Generates genuine TLA+ behaviours via `tlc_sim.py` (`tla2tools.jar -simulate`),
compiles a Rust driver directly against the shipped `core/src/` modules,
feeds every TLC action into the real Verus-verified Rust machine, and asserts
item-for-item identical outputs and full post-state agreement at every step.

Usage:
    tlc_drive.py <model> [--num N] [--depth D] [--seed S]
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path
import tool_paths as _tool_paths


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import rust_hazards  # noqa: E402
import tlc_sim  # noqa: E402

REPO = HERE.parents[1]

# Shared dependency-free recursive-descent JSON parser for Rust replay drivers.
RUST_JSON_PARSER = r"""
#[derive(Clone, Debug, PartialEq)]
enum JVal {
    Null,
    Bool(bool),
    Int(i64),
    Str(String),
    Arr(Vec<JVal>),
    Obj(Vec<(String, JVal)>),
}

impl JVal {
    fn as_str(&self) -> &str {
        match self {
            JVal::Str(s) => s.as_str(),
            other => panic!("expected Str, got {other:?}"),
        }
    }
    fn as_bool(&self) -> bool {
        match self {
            JVal::Bool(b) => *b,
            other => panic!("expected Bool, got {other:?}"),
        }
    }
    fn as_i64(&self) -> i64 {
        match self {
            JVal::Int(n) => *n,
            other => panic!("expected Int, got {other:?}"),
        }
    }
    fn as_u64(&self) -> u64 {
        let n = self.as_i64();
        assert!(n >= 0, "negative int {n}");
        n as u64
    }
    fn as_usize(&self) -> usize {
        self.as_u64() as usize
    }
    fn as_arr(&self) -> &[JVal] {
        match self {
            JVal::Arr(v) => v.as_slice(),
            other => panic!("expected Arr, got {other:?}"),
        }
    }
    fn get(&self, key: &str) -> &JVal {
        match self {
            JVal::Obj(entries) => {
                for (k, v) in entries {
                    if k == key {
                        return v;
                    }
                }
                panic!("missing key {key:?} in {self:?}");
            }
            other => panic!("expected Obj for key {key:?}, got {other:?}"),
        }
    }
    fn try_get(&self, key: &str) -> Option<&JVal> {
        match self {
            JVal::Obj(entries) => {
                for (k, v) in entries {
                    if k == key {
                        return Some(v);
                    }
                }
                None
            }
            _ => None,
        }
    }
    fn as_tla_fn(&self) -> Vec<(String, &JVal)> {
        if let Some(arr) = self.try_get("$fn") {
            arr.as_arr()
                .iter()
                .map(|pair| {
                    let p = pair.as_arr();
                    let ks = match &p[0] {
                        JVal::Str(s) => s.clone(),
                        JVal::Int(n) => n.to_string(),
                        other => panic!("unexpected $fn key {other:?}"),
                    };
                    (ks, &p[1])
                })
                .collect()
        } else if let JVal::Obj(entries) = self {
            entries.iter().map(|(k, v)| (k.clone(), v)).collect()
        } else {
            panic!("expected TLA $fn or Obj, got {self:?}");
        }
    }
    fn tla_fn_get<'a>(&'a self, key_str: &str) -> &'a JVal {
        for (k, v) in self.as_tla_fn() {
            if k == key_str {
                return v;
            }
        }
        panic!("missing $fn key {key_str:?} in {self:?}");
    }
    fn as_tla_set(&self) -> &[JVal] {
        self.get("$set").as_arr()
    }
}

struct JParser<'a> {
    b: &'a [u8],
    i: usize,
}

impl<'a> JParser<'a> {
    fn new(s: &'a str) -> Self {
        Self { b: s.as_bytes(), i: 0 }
    }
    fn skip_ws(&mut self) {
        while self.i < self.b.len() && matches!(self.b[self.i], b' ' | b'\n' | b'\r' | b'\t') {
            self.i += 1;
        }
    }
    fn parse(&mut self) -> JVal {
        self.skip_ws();
        match self.b[self.i] {
            b'"' => JVal::Str(self.parse_str()),
            b'[' => self.parse_arr(),
            b'{' => self.parse_obj(),
            b't' => {
                assert_eq!(&self.b[self.i..self.i + 4], b"true");
                self.i += 4;
                JVal::Bool(true)
            }
            b'f' => {
                assert_eq!(&self.b[self.i..self.i + 5], b"false");
                self.i += 5;
                JVal::Bool(false)
            }
            b'n' => {
                assert_eq!(&self.b[self.i..self.i + 4], b"null");
                self.i += 4;
                JVal::Null
            }
            b'-' | b'0'..=b'9' => self.parse_int(),
            c => panic!("unexpected JSON byte {} at {}", c as char, self.i),
        }
    }
    fn parse_str(&mut self) -> String {
        assert_eq!(self.b[self.i], b'"');
        self.i += 1;
        let mut out = String::new();
        while self.i < self.b.len() {
            let c = self.b[self.i];
            self.i += 1;
            if c == b'"' {
                return out;
            }
            if c == b'\\' {
                let esc = self.b[self.i];
                self.i += 1;
                match esc {
                    b'"' => out.push('"'),
                    b'\\' => out.push('\\'),
                    b'/' => out.push('/'),
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    b'u' => {
                        let hex = std::str::from_utf8(&self.b[self.i..self.i + 4]).unwrap();
                        let code = u32::from_str_radix(hex, 16).unwrap();
                        out.push(char::from_u32(code).unwrap());
                        self.i += 4;
                    }
                    other => panic!("unknown escape \\{}", other as char),
                }
            } else {
                out.push(c as char);
            }
        }
        panic!("unterminated JSON string");
    }
    fn parse_int(&mut self) -> JVal {
        let start = self.i;
        if self.b[self.i] == b'-' {
            self.i += 1;
        }
        while self.i < self.b.len() && self.b[self.i].is_ascii_digit() {
            self.i += 1;
        }
        let s = std::str::from_utf8(&self.b[start..self.i]).unwrap();
        JVal::Int(s.parse::<i64>().unwrap())
    }
    fn parse_arr(&mut self) -> JVal {
        assert_eq!(self.b[self.i], b'[');
        self.i += 1;
        let mut items = Vec::new();
        self.skip_ws();
        if self.b[self.i] == b']' {
            self.i += 1;
            return JVal::Arr(items);
        }
        loop {
            items.push(self.parse());
            self.skip_ws();
            if self.b[self.i] == b',' {
                self.i += 1;
            } else {
                assert_eq!(self.b[self.i], b']');
                self.i += 1;
                return JVal::Arr(items);
            }
        }
    }
    fn parse_obj(&mut self) -> JVal {
        assert_eq!(self.b[self.i], b'{');
        self.i += 1;
        let mut entries = Vec::new();
        self.skip_ws();
        if self.b[self.i] == b'}' {
            self.i += 1;
            return JVal::Obj(entries);
        }
        loop {
            self.skip_ws();
            let k = self.parse_str();
            self.skip_ws();
            assert_eq!(self.b[self.i], b':');
            self.i += 1;
            let v = self.parse();
            entries.push((k, v));
            self.skip_ws();
            if self.b[self.i] == b',' {
                self.i += 1;
            } else {
                assert_eq!(self.b[self.i], b'}');
                self.i += 1;
                return JVal::Obj(entries);
            }
        }
    }
}
"""


# ===========================================================================
# 1. Registry TLC -> Rust Driver (`Handles`, `Registry`, `Binding`)
# ===========================================================================

REGISTRY_DRIVER_RS = RUST_JSON_PARSER + r"""
use std::collections::{BTreeMap, BTreeSet};
use evoserve_core::fault::Fault;
use evoserve_core::handles::{Access, Extent, Handle, Handles};
use evoserve_core::ledger::Term;
use evoserve_core::registry::{Binding, Registry};

const REG_IFACE: &str = "Op";

fn leak_str(s: &str) -> &'static str {
    Box::leak(s.to_owned().into_boxed_str())
}

fn parse_access(s: &str) -> Access {
    match s {
        "Read" => Access::Read,
        "Write" => Access::Write,
        other => panic!("unknown access {other:?}"),
    }
}

fn parse_term(s: &str) -> Term {
    match s {
        "Call" => Term::Call,
        "Mount" => Term::Mount,
        other => panic!("unknown term {other:?}"),
    }
}

/// A TLA+ extent `<<offset, length>>`.
fn parse_extent(v: &JVal) -> Extent {
    let pair = v.as_arr();
    Extent { offset: pair[0].as_u64(), length: pair[1].as_u64() }
}

fn build_reg_from_tla_table(tbl: &JVal) -> Registry<String> {
    let mut r = Registry::new();
    for (p_v, seq_v) in tbl.as_tla_fn() {
        let p = p_v.as_str();
        for m_v in seq_v.as_arr() {
            r.register(REG_IFACE, p, m_v.as_str().to_owned()).expect("register");
        }
    }
    r
}

fn assert_registry_matches_tla(reg: &Registry<String>, tla_tbl: &JVal, step_ctx: &str) {
    // Collect all TLA paths and stacks, compute expected best path for each path,
    // and assert Rust `resolve_with_path` matches TLA+ on every path.
    let entries = tla_tbl.as_tla_fn();
    let mut stacks: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for (p_v, seq_v) in &entries {
        let stack: Vec<String> = seq_v.as_arr().iter().map(|v| v.as_str().to_owned()).collect();
        stacks.insert(p_v.as_str().to_owned(), stack);
    }
    for k in stacks.keys() {
        // Compute TLA+ BestPath: longest covering path with non-empty stack.
        let mut best: Option<(&str, &str)> = None;
        for (p, st) in &stacks {
            if st.is_empty() {
                continue;
            }
            let covers = k == p || (k.len() > p.len() && k.starts_with(p.as_str()) && k.as_bytes()[p.len()] == b'/');
            if covers {
                if best.map_or(true, |(bp, _)| p.len() > bp.len()) {
                    best = Some((p.as_str(), st.last().unwrap().as_str()));
                }
            }
        }
        let got = reg.resolve_with_path(REG_IFACE, k).map(|(p, m)| (p, m.as_str()));
        assert_eq!(got, best, "{step_ctx}: resolve_with_path({k:?}) mismatch");
    }
}

fn assert_handles_match_tla(
    handles: &BTreeMap<String, Handles<String>>,
    bijection: &BTreeMap<(String, String), Handle>,
    tla_htable: &JVal,
    step_ctx: &str,
) {
    for (inst_v, hmap_v) in tla_htable.as_tla_fn() {
        let inst = inst_v.as_str();
        let tbl = handles.get(inst).expect("instance handles");
        let mut live_count = 0usize;
        for (h_v, slot_v) in hmap_v.as_tla_fn() {
            let h_name = h_v.as_str();
            let present = slot_v.get("present").as_bool();
            let key = (inst.to_owned(), h_name.to_owned());
            if present {
                live_count += 1;
                let &h_rs = bijection.get(&key).unwrap_or_else(|| {
                    panic!("{step_ctx}: missing Rust handle for present TLA slot {key:?}")
                });
                let exp_obj = slot_v.get("obj").as_str();
                let exp_iface = leak_str(slot_v.get("iface").as_str());
                let exp_acc = parse_access(slot_v.get("access").as_str());
                let got_obj = tbl
                    .check(h_rs, exp_iface, exp_acc)
                    .unwrap_or_else(|e| panic!("{step_ctx}: check({key:?}) failed: {e:?}"));
                assert_eq!(got_obj.as_str(), exp_obj, "{step_ctx}: object mismatch for {key:?}");
                let info = tbl
                    .info(h_rs)
                    .unwrap_or_else(|e| panic!("{step_ctx}: info({key:?}) failed: {e:?}"));
                assert_eq!(
                    info.extent,
                    parse_extent(slot_v.get("ext")),
                    "{step_ctx}: extent mismatch for {key:?}"
                );
                assert_eq!(info.access, exp_acc, "{step_ctx}: access mismatch for {key:?}");
                assert_eq!(
                    info.term,
                    parse_term(slot_v.get("term").as_str()),
                    "{step_ctx}: term mismatch for {key:?}"
                );
                if exp_acc == Access::Read {
                    assert_eq!(
                        tbl.check(h_rs, exp_iface, Access::Write),
                        Err(Fault::ReadOnly(h_rs)),
                        "{step_ctx}: Read handle must reject Write for {key:?}"
                    );
                }
            } else {
                assert!(
                    !bijection.contains_key(&key),
                    "{step_ctx}: absent TLA slot {key:?} still mapped in bijection"
                );
            }
        }
        assert_eq!(tbl.len(), live_count, "{step_ctx}: Handles::len mismatch for {inst}");
    }
}

fn main() {
    let path = std::env::args().nth(1).expect("JSON path");
    let raw = std::fs::read_to_string(&path).expect("read JSON");
    let root = JParser::new(&raw).parse();
    let cfg_name = root.get("config").as_str();
    let traces = root.get("traces").as_arr();

    let mut total_steps = 0usize;
    let mut actions_seen: BTreeSet<String> = BTreeSet::new();

    for (ti, tr) in traces.iter().enumerate() {
        let steps = tr.as_arr();
        let init_st = steps[0].get("state");
        let init_serving = init_st.get("servingReg").as_str();
        let init_reg_tbl = init_st.get("regTable").tla_fn_get(init_serving);
        let mut init_reg = build_reg_from_tla_table(init_reg_tbl);
        init_reg.seal();
        let mut binding = Binding::new(init_reg);
        let mut handles: BTreeMap<String, Handles<String>> = BTreeMap::new();
        for (inst_v, _) in init_st.get("htable").as_tla_fn() {
            handles.insert(inst_v.as_str().to_owned(), Handles::new());
        }
        let mut bijection: BTreeMap<(String, String), Handle> = BTreeMap::new();
        let mut lent_tla: BTreeMap<String, Vec<String>> = BTreeMap::new();

        for si in 1..steps.len() {
            let step = &steps[si];
            let prev_st = steps[si - 1].get("state");
            let post_st = step.get("state");
            let act = step.get("action").as_str();
            let args = step.get("args").as_arr();
            let ctx = format!("{cfg_name} trace#{ti} step#{si} {act}");
            actions_seen.insert(act.to_owned());
            total_steps += 1;

            match act {
                "BeginStep" | "EndStep" => {}
                "Invoke" => {
                    let k = args[1].as_str();
                    let target = post_st.get("callTarget").tla_fn_get(args[0].as_str()).as_arr();
                    let exp_path = target[1].as_str();
                    let exp_idx = target[2].as_usize();
                    let serving_id = post_st.get("servingReg").as_str();
                    let exp_impl = post_st
                        .get("regTable")
                        .tla_fn_get(serving_id)
                        .tla_fn_get(exp_path)
                        .as_arr()[exp_idx - 1]
                        .as_str();
                    let got = binding.serving().resolve_with_path(REG_IFACE, k);
                    assert_eq!(
                        got.map(|(p, m)| (p, m.as_str())),
                        Some((exp_path, exp_impl)),
                        "{ctx}: Invoke resolve mismatch"
                    );
                }
                "EndCall" => {
                    let inst = args[0].as_str();
                    let tbl = handles.get_mut(inst).unwrap();
                    let removed_names = lent_tla.remove(inst).unwrap_or_default();
                    let mut removed_rs = Vec::new();
                    for hn in &removed_names {
                        if let Some(h_rs) = bijection.remove(&(inst.to_owned(), hn.clone())) {
                            removed_rs.push(h_rs);
                        }
                    }
                    tbl.end_call();
                    // A handle whose term ended is refused as stale: its slot's generation
                    // moved on.
                    for h_rs in removed_rs {
                        assert_eq!(
                            tbl.check(h_rs, "IF1", Access::Read),
                            Err(Fault::Stale(h_rs)),
                            "{ctx}: lent handle survived EndCall"
                        );
                    }
                }
                "Lend" => {
                    let inst = args[0].as_str();
                    let h_tla = args[1].as_str();
                    let obj = args[2].as_str();
                    let extent = parse_extent(&args[3]);
                    let acc = parse_access(args[4].as_str());
                    let term = parse_term(args[5].as_str());
                    let iface = leak_str(
                        post_st
                            .get("htable")
                            .tla_fn_get(inst)
                            .tla_fn_get(h_tla)
                            .get("iface")
                            .as_str(),
                    );
                    let h_rs = handles
                        .get_mut(inst)
                        .unwrap()
                        .lend(iface, obj.to_owned(), extent, acc, term)
                        .unwrap_or_else(|e| panic!("{ctx}: lend failed: {e:?}"));
                    assert_ne!(h_rs, 0);
                    assert!(bijection.insert((inst.to_owned(), h_tla.to_owned()), h_rs).is_none());
                    if term == Term::Call {
                        lent_tla.entry(inst.to_owned()).or_default().push(h_tla.to_owned());
                    }
                }
                "Derive" => {
                    let inst = args[0].as_str();
                    let src_tla = args[1].as_str();
                    let new_tla = args[2].as_str();
                    let extent = parse_extent(&args[3]);
                    let acc = parse_access(args[4].as_str());
                    let src_rs = *bijection.get(&(inst.to_owned(), src_tla.to_owned())).unwrap();
                    let post_slot = post_st.get("htable").tla_fn_get(inst).tla_fn_get(new_tla);
                    let obj = post_slot.get("obj").as_str().to_owned();
                    let h_rs = handles
                        .get_mut(inst)
                        .unwrap()
                        .derive(src_rs, obj, extent, acc)
                        .unwrap_or_else(|e| panic!("{ctx}: derive failed: {e:?}"));
                    assert!(bijection.insert((inst.to_owned(), new_tla.to_owned()), h_rs).is_none());
                    if post_slot.get("term").as_str() == "Call" {
                        lent_tla.entry(inst.to_owned()).or_default().push(new_tla.to_owned());
                    }
                }
                "Downgrade" => {
                    let inst = args[0].as_str();
                    let h_tla = args[1].as_str();
                    let h_rs = *bijection.get(&(inst.to_owned(), h_tla.to_owned())).unwrap();
                    handles
                        .get_mut(inst)
                        .unwrap()
                        .downgrade(h_rs)
                        .unwrap_or_else(|e| panic!("{ctx}: downgrade failed: {e:?}"));
                }
                "Release" => {
                    let inst = args[0].as_str();
                    let h_tla = args[1].as_str();
                    let pre_obj = prev_st
                        .get("htable")
                        .tla_fn_get(inst)
                        .tla_fn_get(h_tla)
                        .get("obj")
                        .as_str();
                    let h_rs = bijection.remove(&(inst.to_owned(), h_tla.to_owned())).unwrap();
                    let released = handles.get_mut(inst).unwrap().release(h_rs);
                    assert_eq!(released.as_deref(), Some(pre_obj), "{ctx}: release output mismatch");
                }
                "BaseCall1" => {
                    let inst = args[0].as_str();
                    let iface = leak_str(args[1].as_str());
                    let h1_tla = args[2].as_str();
                    let a1 = parse_access(args[3].as_str());
                    let h1_rs = *bijection.get(&(inst.to_owned(), h1_tla.to_owned())).unwrap();
                    let exp_obj = post_st.get("lastReach").get("e1").get("obj").as_str();
                    let got = handles
                        .get(inst)
                        .unwrap()
                        .check(h1_rs, iface, a1)
                        .unwrap_or_else(|e| panic!("{ctx}: check failed: {e:?}"));
                    assert_eq!(got.as_str(), exp_obj, "{ctx}: BaseCall1 object mismatch");
                }
                "BaseCall2" => {
                    let inst = args[0].as_str();
                    let iface = leak_str(args[1].as_str());
                    let h1_tla = args[2].as_str();
                    let a1 = parse_access(args[3].as_str());
                    let h2_tla = args[4].as_str();
                    let a2 = parse_access(args[5].as_str());
                    let h1_rs = *bijection.get(&(inst.to_owned(), h1_tla.to_owned())).unwrap();
                    let h2_rs = *bijection.get(&(inst.to_owned(), h2_tla.to_owned())).unwrap();
                    handles
                        .get(inst)
                        .unwrap()
                        .borrow(iface, &[(h1_rs, a1), (h2_rs, a2)])
                        .unwrap_or_else(|e| panic!("{ctx}: borrow failed: {e:?}"));
                }
                "Prepare" => {
                    let r_id = args[0].as_str();
                    let base_tbl = post_st.get("regTable").tla_fn_get(r_id);
                    let prep = build_reg_from_tla_table(base_tbl);
                    let prev_prep = binding.prepare(prep);
                    assert!(prev_prep.is_none(), "{ctx}: unexpected prior prepared registry");
                }
                "Register" => {
                    let p = args[0].as_str();
                    let m = args[1].as_str();
                    binding
                        .prepared_mut()
                        .expect("prepared registry")
                        .register(REG_IFACE, p, m.to_owned())
                        .unwrap_or_else(|e| panic!("{ctx}: register failed: {e:?}"));
                }
                "AbortPrepare" => {
                    let dropped = binding.rollback();
                    assert!(dropped.is_some(), "{ctx}: AbortPrepare expected prepared registry");
                }
                "Switch" => {
                    binding.prepared_mut().expect("prepared").seal();
                    assert!(binding.switch(), "{ctx}: Switch returned false");
                }
                "Commit" => {
                    assert!(binding.commit().is_some(), "{ctx}: Commit returned None");
                }
                "Rollback" => {
                    assert!(binding.rollback().is_some(), "{ctx}: Rollback returned None");
                }
                "Unregister" => {
                    let k = args[0].as_str();
                    let pre_serving = prev_st.get("servingReg").as_str();
                    let pre_tbl = prev_st.get("regTable").tla_fn_get(pre_serving);
                    let exp_top = binding.serving().resolve(REG_IFACE, k).cloned();
                    let removed = binding.serving_mut().unregister(REG_IFACE, k);
                    assert_eq!(removed, exp_top, "{ctx}: unregister output mismatch");
                    let _ = pre_tbl;
                }
                other => panic!("{ctx}: unhandled Registry action {other:?}"),
            }

            // Verify full post-state agreement on serving registry, prepared registry, and all handle tables!
            let serving_id = post_st.get("servingReg").as_str();
            assert_registry_matches_tla(
                binding.serving(),
                post_st.get("regTable").tla_fn_get(serving_id),
                &ctx,
            );
            let phase = post_st.get("updatePhase").as_str();
            assert_eq!(binding.on_trial(), phase == "trial", "{ctx}: on_trial mismatch");
            assert_eq!(binding.prepared().is_some(), phase == "preparing", "{ctx}: prepared mismatch");
            if phase == "preparing" {
                let tr_id = post_st.get("trialReg").as_str();
                assert_registry_matches_tla(
                    binding.prepared().unwrap(),
                    post_st.get("regTable").tla_fn_get(tr_id),
                    &ctx,
                );
            }
            assert_handles_match_tla(&handles, &bijection, post_st.get("htable"), &ctx);
        }
    }

    println!(
        "ok    tlc->rust registry {cfg_name}: {} traces, {} steps, {} actions ({}), 0 mismatches",
        traces.len(),
        total_steps,
        actions_seen.len(),
        actions_seen.into_iter().collect::<Vec<_>>().join(",")
    );
}
"""


# ===========================================================================
# 2. Requests TLC -> Rust Driver (`Requests`)
# ===========================================================================

REQUESTS_DRIVER_RS = RUST_JSON_PARSER + r"""
use std::collections::{BTreeMap, BTreeSet};
use evoserve_core::machine::{Machine, drain};
use evoserve_core::requests::{Input, Output, RankId, RecordState, Requests, Stop, Token};

/// The model's symbols (requests, ranks, tokens, seeds) and the ids the machine knows them by.
struct Ids {
    reqs: BTreeMap<String, u64>,
    ranks: BTreeMap<String, RankId>,
    toks: BTreeMap<String, Token>,
    seeds: BTreeMap<String, u64>,
}

impl Ids {
    fn tokens(&self, v: &JVal) -> Vec<Token> {
        v.as_arr().iter().map(|t| self.toks[t.as_str()]).collect()
    }

    /// The machine's `Stop` for a `StopRecs` record; its end-of-sequence tokens in id order.
    fn stop(&self, v: &JVal) -> Stop {
        let mut eos: Vec<Token> = v.get("eos").as_tla_set().iter().map(|t| self.toks[t.as_str()]).collect();
        eos.sort();
        Stop {
            max_tokens: v.get("max").as_u64() as u32,
            min_tokens: v.get("min").as_u64() as u32,
            eos,
            ignore_eos: v.get("ignore").as_bool(),
        }
    }

    fn ranks(&self, v: &JVal) -> Vec<RankId> {
        let mut out: Vec<RankId> = v.as_tla_set().iter().map(|r| self.ranks[r.as_str()]).collect();
        out.sort();
        out
    }
}

fn numbered<T: TryFrom<usize>>(names: &BTreeSet<String>, first: usize) -> BTreeMap<String, T>
where
    T::Error: std::fmt::Debug,
{
    names
        .iter()
        .enumerate()
        .map(|(i, s)| (s.clone(), T::try_from(i + first).unwrap()))
        .collect()
}

fn assert_state_matches_tla(m: &Requests, st: &JVal, ids: &Ids, ctx: &str) {
    assert_eq!(m.engine_alive(), st.get("engineAlive").as_bool(), "{ctx}: engine_alive");
    assert_eq!(m.engine_gen(), st.get("engineGen").as_u64(), "{ctx}: engine_gen");
    assert_eq!(m.loss_count(), st.get("lossCount").as_u64(), "{ctx}: loss_count");
    m.check().unwrap_or_else(|e| panic!("{ctx}: Requests::check failed: {e}"));

    for (q_str, &q_id) in &ids.reqs {
        let rstate = st.get("rstate").tla_fn_get(q_str).as_str();
        if rstate == "new" {
            assert!(m.get(q_id).is_none(), "{ctx}: new request {q_str} should be absent in Rust");
            continue;
        }
        let rec = m.get(q_id).unwrap_or_else(|| panic!("{ctx}: missing request {q_str}"));
        let exp_state = match rstate {
            "running" => RecordState::Running,
            "done" => RecordState::Done,
            other => panic!("{ctx}: unknown rstate {other}"),
        };
        assert_eq!(rec.state, exp_state, "{ctx}: rstate[{q_str}]");
        assert_eq!(rec.prompt, ids.tokens(st.get("prompt").tla_fn_get(q_str)), "{ctx}: prompt[{q_str}]");
        assert_eq!(rec.seed, ids.seeds[st.get("seed").tla_fn_get(q_str).as_str()], "{ctx}: seed[{q_str}]");
        assert_eq!(rec.stop, ids.stop(st.get("stopOf").tla_fn_get(q_str)), "{ctx}: stopOf[{q_str}]");
        assert_eq!(rec.generated, ids.tokens(st.get("recTokens").tla_fn_get(q_str)), "{ctx}: recTokens[{q_str}]");
        assert_eq!(rec.rec_pos, st.get("recPos").tla_fn_get(q_str).as_usize(), "{ctx}: recPos[{q_str}]");
        assert_eq!(rec.durable_pos, st.get("durablePos").tla_fn_get(q_str).as_usize(), "{ctx}: durablePos[{q_str}]");
        assert_eq!(rec.mounted, st.get("mounted").tla_fn_get(q_str).as_bool(), "{ctx}: mounted[{q_str}]");
        assert_eq!(rec.ctx_committed, st.get("ctxCommitted").tla_fn_get(q_str).as_usize(), "{ctx}: ctxCommitted[{q_str}]");

        let origins = st.get("tokenOrigin").tla_fn_get(q_str).as_arr();
        assert_eq!(rec.origins.len(), origins.len(), "{ctx}: tokenOrigin[{q_str}] length");
        for (k, (got, exp)) in rec.origins.iter().zip(origins).enumerate() {
            assert!(exp.get("fromLaunch").as_bool(), "{ctx}: tokenOrigin[{q_str}][{k}] not launched");
            assert_eq!(got.request, ids.reqs[exp.get("req").as_str()], "{ctx}: tokenOrigin[{q_str}][{k}].req");
            let got_ranks: Vec<RankId> = got.ranks.iter().copied().collect();
            assert_eq!(got_ranks, ids.ranks(exp.get("ranks")), "{ctx}: tokenOrigin[{q_str}][{k}].ranks");
        }

        let steps = st.get("steps").tla_fn_get(q_str).as_arr();
        assert_eq!(rec.steps.len(), steps.len(), "{ctx}: steps[{q_str}] length");
        for (k, (got, exp)) in rec.steps.iter().zip(steps).enumerate() {
            assert_eq!(got.engine_gen, exp.get("gen").as_u64(), "{ctx}: steps[{q_str}][{k}].gen");
            assert_eq!(got.bound, exp.get("bound").as_usize(), "{ctx}: steps[{q_str}][{k}].bound");
            assert_eq!(got.context_committed, exp.get("ctxDone").as_bool(), "{ctx}: steps[{q_str}][{k}].ctxDone");
            assert_eq!(got.committed, exp.get("committed").as_usize(), "{ctx}: steps[{q_str}][{k}].committed");
            let got_ranks: Vec<RankId> = got.ranks_done.iter().copied().collect();
            assert_eq!(got_ranks, ids.ranks(exp.get("ranks")), "{ctx}: steps[{q_str}][{k}].ranks");
        }
    }
}

/// The running requests of a state, in id order (`EngineLost`, `EngineRestarted`).
fn running(st: &JVal, ids: &Ids) -> Vec<u64> {
    ids.reqs
        .iter()
        .filter(|(q, _)| st.get("rstate").tla_fn_get(q).as_str() == "running")
        .map(|(_, &id)| id)
        .collect()
}

fn main() {
    let path = std::env::args().nth(1).expect("JSON path");
    let raw = std::fs::read_to_string(&path).expect("read JSON");
    let root = JParser::new(&raw).parse();
    let cfg_name = root.get("config").as_str();
    let traces = root.get("traces").as_arr();
    let constants = root.get("constants");

    // The configuration's constants name every rank, token, seed and request.
    let set = |name: &str| -> BTreeSet<String> {
        constants.get(name).as_tla_set().iter().map(|v| v.as_str().to_owned()).collect()
    };
    let ids = Ids {
        reqs: numbered(&set("MCRequests"), 1),
        ranks: numbered(&set("MCRanks"), 0),
        toks: numbered(&set("MCTokens"), 1),
        seeds: numbered(&set("MCSeeds"), 1),
    };
    let max_in_flight = constants.get("MCMaxInFlight").as_usize();

    let mut total_steps = 0usize;
    let mut actions_seen: BTreeSet<String> = BTreeSet::new();

    for (ti, tr) in traces.iter().enumerate() {
        let steps = tr.as_arr();
        let mut m = Requests::new(ids.ranks.values().copied(), max_in_flight);
        assert_state_matches_tla(&m, steps[0].get("state"), &ids, &format!("{cfg_name} trace#{ti} Init"));

        for si in 1..steps.len() {
            let pre_st = steps[si - 1].get("state");
            let post_st = steps[si].get("state");
            let act = steps[si].get("action").as_str();
            let args = steps[si].get("args").as_arr();
            let ctx = format!("{cfg_name} trace#{ti} step#{si} {act}");
            actions_seen.insert(act.to_owned());
            total_steps += 1;

            let q_str = args.first().map(|a| a.as_str().to_owned()).unwrap_or_default();
            let q = ids.reqs.get(&q_str).copied().unwrap_or(0);
            let post = |var: &str| post_st.get(var).tla_fn_get(&q_str);
            let after_loss = post_st.get("lossCount").as_u64() > 0;

            let expected_out: Vec<Output> = match act {
                "Admit" => {
                    let prompt = ids.tokens(&args[1]);
                    let pending = prompt.len();
                    let seed = ids.seeds[args[2].as_str()];
                    let stop = ids.stop(&args[3]);
                    m.take(Input::Admit { request: q, prompt, seed, stop });
                    vec![Output::Admitted { request: q, pending }]
                }
                "Mount" => {
                    m.take(Input::Mount { request: q });
                    vec![Output::Mounted { request: q, resume_pos: post("recPos").as_usize(), after_loss }]
                }
                "Mapped" => {
                    let prefix = args[1].as_usize();
                    m.take(Input::Mapped { request: q, prefix });
                    vec![Output::Mapped { request: q, pos: prefix }]
                }
                "Launch" => {
                    let bound = args[1].as_usize();
                    m.take(Input::Launch { request: q, bound });
                    vec![Output::Launched { request: q, engine_gen: post_st.get("engineGen").as_u64(), bound }]
                }
                "RankFinish" => {
                    let rank = ids.ranks[args[1].as_str()];
                    m.take(Input::RankFinish { request: q, rank });
                    vec![]
                }
                "ContextCommit" => {
                    let committed = args[1].as_usize();
                    m.take(Input::ContextCommit { request: q, committed });
                    vec![Output::ContextCommitted { request: q, pos: post("ctxCommitted").as_usize() }]
                }
                "RecordCommitTokens" => {
                    let tokens = ids.tokens(&args[1]);
                    let pos = post("recPos").as_usize();
                    m.take(Input::RecordCommitTokens {
                        request: q,
                        tokens: tokens.clone(),
                        named_outputs: BTreeMap::new(),
                    });
                    if tokens.is_empty() {
                        vec![Output::PosCommitted { request: q, pos }]
                    } else {
                        vec![Output::TokensCommitted { request: q, tokens, pos, after_loss }]
                    }
                }
                "RecordStop" => {
                    // The record keeps the tokens up to the j-th, the first that meets a stop fact.
                    let tokens = ids.tokens(&args[1]);
                    let kept = tokens[..args[2].as_usize()].to_vec();
                    let pos = post("recPos").as_usize();
                    m.take(Input::RecordCommitTokens { request: q, tokens, named_outputs: BTreeMap::new() });
                    vec![
                        Output::TokensCommitted { request: q, tokens: kept, pos, after_loss },
                        Output::Stopped { request: q, pos, after_loss },
                    ]
                }
                "RecordFinish" => {
                    m.take(Input::RecordFinish { request: q, named_outputs: BTreeMap::new() });
                    vec![Output::Finished { request: q, pos: post("recPos").as_usize(), after_loss }]
                }
                "Discard" => {
                    m.take(Input::Discard { request: q });
                    vec![Output::Discarded { request: q, pos: post("recPos").as_usize() }]
                }
                "Forget" => {
                    m.take(Input::Forget { request: q });
                    vec![Output::Forgotten { request: q }]
                }
                "Preempt" => {
                    // The position the record held when the engine released its contexts.
                    let pos = pre_st.get("recPos").tla_fn_get(&q_str).as_usize();
                    m.take(Input::Preempt { request: q });
                    vec![Output::Preempted { request: q, pos }]
                }
                "Lose" => {
                    m.take(Input::Lose { request: q });
                    vec![Output::Lost { request: q, pos: post("recPos").as_usize() }]
                }
                "LoseEngine" => {
                    m.take(Input::LoseEngine);
                    vec![Output::EngineLost { resumable: running(post_st, &ids) }]
                }
                "RestartEngine" => {
                    m.take(Input::RestartEngine);
                    vec![Output::EngineRestarted {
                        engine_gen: post_st.get("engineGen").as_u64(),
                        resumable: running(post_st, &ids),
                    }]
                }
                other => panic!("{ctx}: unhandled Requests action {other:?}"),
            };

            let got_out = drain(&mut m);
            assert_eq!(got_out, expected_out, "{ctx}: item-for-item Output mismatch");
            assert_state_matches_tla(&m, post_st, &ids, &ctx);
        }
    }

    println!(
        "ok    tlc->rust requests {cfg_name}: {} traces, {} steps, {} actions ({}), 0 mismatches",
        traces.len(),
        total_steps,
        actions_seen.len(),
        actions_seen.into_iter().collect::<Vec<_>>().join(",")
    );
}
"""


@dataclasses.dataclass(frozen=True)
class ReplaySpec:
    name: str
    model_dir: str
    configs: tuple[tuple[str, int, int], ...]  # (config, num_traces, depth)
    # The top-level modules of `core/src/` the driver exercises (`rust_hazards.copy_core_subset`).
    roots: tuple[str, ...]
    driver_rs: str


REPLAY_MODELS: dict[str, ReplaySpec] = {
    "registry": ReplaySpec(
        name="registry",
        model_dir="tools/verification/registry",
        configs=(
            ("MC_Handles", 25, 35),
            ("MC_Hierarchy", 25, 35),
            ("MC_Combined", 30, 40),
        ),
        roots=("registry",),
        driver_rs=REGISTRY_DRIVER_RS,
    ),
    "requests": ReplaySpec(
        name="requests",
        model_dir="tools/verification/requests",
        configs=(
            ("MC_Decode", 20, 35),
            ("MC_Loss", 30, 40),
            ("MC_MultiReq", 30, 40),
            ("MC_Preempt", 20, 35),
        ),
        roots=("requests",),
        driver_rs=REQUESTS_DRIVER_RS,
    ),
}


def compile_driver(
    spec: ReplaySpec,
    deps_tuple: tuple[Path, Path, Path, Path],
    tmp_path: Path,
) -> Path:
    deps, vstd_rlib, builtin_rlib, macros_so = deps_tuple
    rustc = _tool_paths.find_rustc()
    src_dir = tmp_path / "src"
    rust_hazards.copy_core_subset(spec.roots, src_dir, spec.driver_rs)
    core_rlib = tmp_path / "libevoserve_core.rlib"
    res_lib = subprocess.run(
        [
            rustc,
            "--edition=2024",
            "-C",
            "panic=abort",
            "--crate-type=rlib",
            "--crate-name=evoserve_core",
            # The verification build: a trace states responses the machine did not hand out.
            "--cfg",
            'feature="verification"',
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
        raise RuntimeError(f"failed to compile core for {spec.name}:\n{res_lib.stderr}")

    drv_rs = tmp_path / "driver.rs"
    drv_rs.write_text(spec.driver_rs)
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
            str(drv_rs),
            "-o",
            str(drv_bin),
        ],
        capture_output=True,
        text=True,
    )
    if res_bin.returncode != 0:
        raise RuntimeError(f"failed to compile driver for {spec.name}:\n{res_bin.stderr}")
    return drv_bin


def config_constants(module: Path) -> dict[str, object]:
    """Returns a configuration module's one-line constant definitions.

    Each `MCName == value` line becomes a TLC value (`tlc_sim.parse_tla_value`),
    so that a driver builds its machine from the constants the behaviours were
    generated with.
    """
    constants: dict[str, object] = {}
    for line in module.read_text().splitlines():
        m = re.match(r"^(MC\w+) == (.+)$", line.strip())
        if not m:
            continue
        try:
            constants[m.group(1)] = tlc_sim.parse_tla_value(m.group(2))
        except tlc_sim.ParseError:
            continue
    return constants


def run_replay_model(spec: ReplaySpec, deps_tuple: tuple[Path, Path, Path, Path], seed: int) -> int:
    with tempfile.TemporaryDirectory(prefix=f"tlc-drive-{spec.name}-") as tmp:
        tmp_path = Path(tmp)
        drv_bin = compile_driver(spec, deps_tuple, tmp_path)
        rc = 0
        for idx, (cfg, num, depth) in enumerate(spec.configs):
            traces = tlc_sim.simulate(
                REPO / spec.model_dir,
                cfg,
                num=num,
                depth=depth,
                seed=seed + idx,
            )
            sim_json = tmp_path / f"{cfg}.json"
            constants = config_constants(REPO / spec.model_dir / "configs" / f"{cfg}.tla")
            sim_json.write_text(
                json.dumps({"config": cfg, "constants": constants, "traces": traces})
            )
            res = subprocess.run([str(drv_bin), str(sim_json)], capture_output=True, text=True)
            if res.stdout.strip():
                print(res.stdout.strip())
            if res.returncode != 0:
                print(f"FAIL  tlc->rust {spec.name} {cfg}:\n{res.stderr}", file=sys.stderr)
                rc = 1
        return rc


def main() -> int:
    ap = argparse.ArgumentParser(description="Drive shipped Rust machines from TLC behaviours.")
    ap.add_argument("model", choices=sorted(REPLAY_MODELS.keys()) + ["all"])
    ap.add_argument("--seed", type=int, default=12345)
    ap.add_argument("--deps-dir", type=Path, default=None)
    args = ap.parse_args()

    deps_tuple = rust_hazards.find_compatible_verus_deps(args.deps_dir)
    selected = list(REPLAY_MODELS.values()) if args.model == "all" else [REPLAY_MODELS[args.model]]
    rc = 0
    for spec in selected:
        if run_replay_model(spec, deps_tuple, args.seed) != 0:
            rc = 1
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
