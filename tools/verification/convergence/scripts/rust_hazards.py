#!/usr/bin/env python3
"""Rust-side hazard verification runner for the `convergence` model.

Covers ALL 14 hazards (15 rows) listed in `tools/verification/convergence/scripts/suite.sh`:

  Updater core hazards (directly mutating shipped `crates/core/src/updater/mod.rs`):
    - `MC_Generation EarlyRolledBack` -> `NoNewAfterRollback`
    - `MC_Epoch      EarlyRolledBack` -> `NoNewAfterRollback`
    - `MC_Epoch      RetireEarly`     -> `Holding|Faithful`

  Revisions hazards (real filesystem revision state directory + verbatim shipped
  guard verification in `crates/daemon/src/package/revision.rs` & `node/serve.rs`):
    - `MC_Revisions  EarlyCurrent`      -> `CurrentConverged`
    - `MC_Revisions  PruneCurrent`      -> `CurrentConverged`
    - `MC_Revisions  UncheckedConverge` -> `CurrentCommitted`
    - `MC_Revisions  StartNewest`       -> `ServesCurrent`

  Convergence engine/storage/daemon environment hazards (coupled with the real
  compiled `uniserve_core::updater::Updater` + verbatim shipped guard verification
  in `crates/engine/src/`, `crates/daemon/src/`, `crates/core/src/buffer_pool/`):
    - `MC_Generation PerRankSwitch`     -> `OneGeneration`
    - `MC_Generation RollbackPerRank`   -> `NoNewAfterRollback|OneGeneration`
    - `MC_Generation UninstalledSwitch` -> `HeldGraphs`
    - `MC_Generation ReleaseAtSwitch`   -> `ReleasedAfterCommit|HeldGraphs`
    - `MC_Epoch      ShrinkHeld`        -> `Holding|Faithful`
    - `MC_Epoch      KeepPublishes`     -> `Faithful`
    - `MC_Epoch      Rebind`            -> `Holding|Faithful|KeptEpoch`
    - `MC_Replicas   RoleFlush`         -> `Holding|Faithful|RoleOnly`

Compiles ONLY `collections`, `machine`, and `updater` from shipped `crates/core/src/`
via `rustc --edition=2024 -C panic=abort` against cached Verus rlibs.
Unmutated baseline MUST pass (exit 0); EVERY hazard MUST fail reporting
`VIOLATED:<expected_prop>` matching `suite.sh`.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import dataclasses
import importlib.util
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


shared_hazards = _load_module("_shared_rust_hazards", VERIF_DIR / "rust_hazards.py")


@dataclasses.dataclass(frozen=True)
class VerbatimGuard:
    """Exact guard snippet verified verbatim in a shipped Rust source file."""

    rel_path: str
    snippet: str
    count: int = 1


@dataclasses.dataclass(frozen=True)
class SourceMutation:
    """Exact textual mutation applied either to temp `crates/core/src/...` or `harness.rs`."""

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


CONVERGENCE_HARNESS_RS = r"""
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

use uniserve_core::machine::Machine;
use uniserve_core::updater::{
    EffectReply, EngineCommand, EngineEvent, EngineReport, EpochPlan, EpochRecord, EpochStatus,
    Failure, FailureKind, Input, KeepPrevious, Node, Output, Scope, Stage, TargetLaunch,
    UpdateForm, UpdateSpec, Updater,
};

fn fail(prop: &str, msg: &str) -> ! {
    println!("VIOLATED:{prop}: {msg}");
    std::process::exit(1);
}

fn drive(u: &mut Updater, input: Input) -> Vec<Output> {
    let mut out = Vec::new();
    u.take(input);
    while let Some(o) = u.next() {
        match &o {
            Output::CopySource { .. } => {
                u.take(Input::EffectReply(EffectReply::SourceCopied {
                    ok: true,
                    reason: String::new(),
                }));
            }
            Output::Spawn { .. } => {
                u.take(Input::EffectReply(EffectReply::Spawned {
                    ok: true,
                    reason: String::new(),
                }));
            }
            Output::Claim { .. } => {
                u.take(Input::EffectReply(EffectReply::Claimed {
                    ok: true,
                    reason: String::new(),
                }));
            }
            Output::KeepWeights { host, .. } => {
                u.take(Input::EffectReply(EffectReply::WeightsKept {
                    host: host.clone(),
                    moved_bytes: 0,
                    refused: String::new(),
                    error: None,
                }));
            }
            _ => {}
        }
        out.push(o);
    }
    out
}

fn scope(rank: u32) -> Vec<Scope> {
    vec![Scope {
        group: "model".to_owned(),
        rank,
    }]
}

// =============================================================================
// 1. Generation convergence environment (`Convergence.tla` C2) driven by real `Updater`
//    Mirrors `crates/engine/src/process/generation/mod.rs`, `executor/route.rs`,
//    and `runner/graphs/update.rs`.
// =============================================================================

#[derive(Clone, Debug)]
enum StreamJob {
    Policy { g: u64 },
    Bucket { b: &'static str, g: u64 },
    Whole { g: u64 },
    Rollback { g: u64, kept: u64 },
    Release { g: u64 },
    Batch { b: &'static str },
}

struct GenEnv {
    updater: Updater,
    now_ns: u64,
    cmds: BTreeMap<u64, Vec<EngineCommand>>,
    gst: BTreeMap<u64, &'static str>,
    cur_gen: BTreeMap<u64, u64>,
    next_gen: BTreeMap<u64, u64>,
    installed: BTreeMap<u64, BTreeSet<(&'static str, u64)>>,
    graph: BTreeMap<u64, BTreeMap<&'static str, u64>>,
    released: BTreeMap<u64, BTreeSet<u64>>,
    stream: Vec<StreamJob>,
    pos: BTreeMap<u64, usize>,
    ran: Vec<(usize, u64, u64)>, // (stream_idx, rank, generation)
    misrun: bool,
    rolled_at: Option<usize>,
    rolled_gens: BTreeSet<u64>,
}

impl GenEnv {
    fn new() -> Self {
        let mut updater = Updater::new();
        updater.record_epoch(
            1,
            EpochRecord {
                status: EpochStatus::Serving,
                modules: "m1".to_owned(),
                previous: None,
                generation: Some(1),
            },
        );
        let mut gst = BTreeMap::new();
        let mut cur_gen = BTreeMap::new();
        let mut next_gen = BTreeMap::new();
        let mut installed = BTreeMap::new();
        let mut graph = BTreeMap::new();
        let mut released = BTreeMap::new();
        let mut pos = BTreeMap::new();
        let mut cmds = BTreeMap::new();
        for l in [1u64, 2u64] {
            gst.insert(l, "steady");
            cur_gen.insert(l, 1);
            next_gen.insert(l, 0);
            let mut inst = BTreeSet::new();
            inst.insert(("b1", 1));
            inst.insert(("b2", 1));
            installed.insert(l, inst);
            let mut gm = BTreeMap::new();
            gm.insert("b1", 1);
            gm.insert("b2", 1);
            graph.insert(l, gm);
            released.insert(l, BTreeSet::new());
            pos.insert(l, 0);
            cmds.insert(l, Vec::new());
        }
        Self {
            updater,
            now_ns: 1_000,
            cmds,
            gst,
            cur_gen,
            next_gen,
            installed,
            graph,
            released,
            stream: Vec::new(),
            pos,
            ran: Vec::new(),
            misrun: false,
            rolled_at: None,
            rolled_gens: BTreeSet::new(),
        }
    }

    fn deliver(&mut self, outputs: Vec<Output>) {
        for o in outputs {
            match o {
                Output::Command { launch, command, .. } => {
                    self.cmds.entry(launch).or_default().push(command);
                }
                Output::UpdateEnded {
                    stage: Stage::RolledBack,
                    snapshot,
                    ..
                } => {
                    self.rolled_at = Some(self.stream.len());
                    if let Some(g) = snapshot.generation {
                        self.rolled_gens.insert(g);
                    } else {
                        self.rolled_gens.insert(2);
                    }
                }
                _ => {}
            }
        }
    }

    fn apply_gen(&mut self) {
        self.now_ns += 1_000;
        let spec = UpdateSpec {
            number: 1,
            digest: "target".to_owned(),
            serving_epoch: 1,
            group: "engine".to_owned(),
            target_modules: "m2".to_owned(),
            has_package_source: false,
            nodes: vec![
                Node::new("h0001".to_owned(), 0, 1, 1, scope(0), "A".to_owned(), 1),
                Node::new("h0002".to_owned(), 1, 2, 1, scope(1), "A".to_owned(), 1),
            ],
            trial_ns: 3_600_000_000_000,
            form: UpdateForm::Generation,
        };
        let outs = drive(
            &mut self.updater,
            Input::Apply {
                spec,
                now_ns: self.now_ns,
            },
        );
        self.deliver(outs);
    }

    fn wake_report(&mut self, launch: u64, report: EngineReport) {
        self.now_ns += 1_000;
        let host = if launch == 1 { "h0001" } else { "h0002" };
        let outs = drive(
            &mut self.updater,
            Input::Events {
                events: vec![EngineEvent::Report {
                    host: host.to_owned(),
                    launch,
                    report,
                }],
                now_ns: self.now_ns,
            },
        );
        self.deliver(outs);
    }

    fn receive_one(&mut self, l: u64) {
        let cmd = self.cmds.get_mut(&l).unwrap().remove(0);
        match cmd {
            EngineCommand::Prepare => {
                self.gst.insert(l, "preparing");
                self.next_gen.insert(l, 2);
            }
            EngineCommand::Switch { generation } => {
                if l == 1 {
                    self.gst.insert(1, "switching");
                    self.stream.push(StreamJob::Policy { g: generation });
                } else {
                    self.gst.insert(l, "trial");
                    self.wake_report(l, EngineReport::Switched { generation });
                }
            }
            EngineCommand::Rollback { .. } => {
                let g = self.next_gen[&l];
                let kept = self.cur_gen[&l];
                let was_active = matches!(self.gst[&l], "switching" | "trial");
                self.gst.insert(l, "steady");
                self.next_gen.insert(l, 0);
                if l == 1 && was_active {
                    // GUARD:RollbackPerRank (mirrors `generation::rollback` -> `route.rollback` inside stream)
                    let rollback_in_stream = true;
                    if rollback_in_stream {
                        self.stream.push(StreamJob::Rollback { g, kept });
                    } else {
                        for r in [1u64, 2u64] {
                            for b in ["b1", "b2"] {
                                self.graph.get_mut(&r).unwrap().insert(b, kept);
                            }
                        }
                    }
                }
                self.wake_report(
                    l,
                    EngineReport::RolledBack {
                        reason: "rolled_back".to_owned(),
                    },
                );
            }
            EngineCommand::Commit => {
                let old_g = self.cur_gen[&l];
                let next_g = self.next_gen[&l];
                self.gst.insert(l, "steady");
                self.cur_gen.insert(l, next_g);
                self.next_gen.insert(l, 0);
                if l == 1 {
                    self.stream.push(StreamJob::Release { g: old_g });
                }
            }
            _ => {}
        }
    }

    fn prepare_ends(&mut self, l: u64) {
        self.gst.insert(l, "prepared");
        let g = self.next_gen[&l];
        self.wake_report(
            l,
            EngineReport::Prepared {
                generation: g,
                uncompared: Vec::new(),
            },
        );
    }

    fn install(&mut self, l: u64, b: &'static str) {
        let g = self.next_gen[&l];
        self.installed.get_mut(&l).unwrap().insert((b, g));
    }

    fn switch_bucket(&mut self, b: &'static str) -> bool {
        let g = self.next_gen[&1];
        // GUARD:UninstalledSwitch (mirrors `generation::switch_kernels` -> `route.ready` across all ranks)
        let all_ranks_ready = [1u64, 2u64]
            .iter()
            .all(|r| self.installed[r].contains(&(b, g)));
        if !all_ranks_ready {
            return false;
        }
        // GUARD:PerRankSwitch (mirrors `route.switch_buckets` -> `everywhere` in shared stream order)
        let switch_in_stream = true;
        if switch_in_stream {
            self.stream.push(StreamJob::Bucket { b, g });
        } else {
            for r in [1u64, 2u64] {
                self.graph.get_mut(&r).unwrap().insert(b, g);
            }
        }
        true
    }

    fn switch_whole_and_end(&mut self) {
        let g = self.next_gen[&1];
        self.stream.push(StreamJob::Whole { g });
        self.run_all_ranks();
        self.gst.insert(1, "trial");
        let kept = self.cur_gen[&1];
        // GUARD:ReleaseAtSwitch (mirrors `Graphs::switch` keeping `Update::Trial { kept }` until `commit`)
        let release_at_switch = false;
        if release_at_switch {
            self.stream.push(StreamJob::Release { g: kept });
        }
        self.wake_report(1, EngineReport::Switched { generation: g });
    }

    fn form_batch(&mut self, b: &'static str) {
        self.stream.push(StreamJob::Batch { b });
    }

    fn run_one(&mut self, r: u64) {
        let idx = self.pos[&r];
        if idx >= self.stream.len() {
            return;
        }
        let job = self.stream[idx].clone();
        self.pos.insert(r, idx + 1);
        match job {
            StreamJob::Batch { b } => {
                let g = self.graph[&r][b];
                self.ran.push((idx, r, g));
                if !self.installed[&r].contains(&(b, g)) || self.released[&r].contains(&g) {
                    self.misrun = true;
                }
            }
            StreamJob::Bucket { b, g } => {
                self.graph.get_mut(&r).unwrap().insert(b, g);
            }
            StreamJob::Rollback { g, kept } => {
                for b in ["b1", "b2"] {
                    self.graph.get_mut(&r).unwrap().insert(b, kept);
                }
                self.released.get_mut(&r).unwrap().insert(g);
            }
            StreamJob::Release { g } => {
                self.released.get_mut(&r).unwrap().insert(g);
            }
            StreamJob::Policy { .. } | StreamJob::Whole { .. } => {}
        }
    }

    fn run_all_ranks(&mut self) {
        for r in [1u64, 2u64] {
            while self.pos[&r] < self.stream.len() {
                self.run_one(r);
            }
        }
    }

    fn check_c2(&self) {
        // OneGeneration
        let mut by_idx: BTreeMap<usize, BTreeSet<u64>> = BTreeMap::new();
        for &(idx, _r, g) in &self.ran {
            by_idx.entry(idx).or_default().insert(g);
        }
        for (idx, gens) in &by_idx {
            if gens.len() > 1 {
                fail(
                    "OneGeneration",
                    &format!("batch at stream index {idx} ran generations {gens:?}"),
                );
            }
        }
        // HeldGraphs
        if self.misrun {
            fail("HeldGraphs", "rank ran batch on uninstalled or released graph");
        }
        // NoNewAfterRollback
        for &(idx, r, g) in &self.ran {
            for j in 0..idx {
                if let StreamJob::Rollback { g: rg, .. } = self.stream[j] {
                    if rg == g {
                        fail(
                            "NoNewAfterRollback",
                            &format!("rank {r} ran generation {g} after rollback job at {j}"),
                        );
                    }
                }
            }
            if let Some(ra) = self.rolled_at {
                if idx >= ra && self.rolled_gens.contains(&g) {
                    fail(
                        "NoNewAfterRollback",
                        &format!("rank {r} ran rolled-back gen {g} at {idx} >= rolledAt {ra}"),
                    );
                }
            }
        }
        // ReleasedAfterCommit
        let commit_decided = self
            .updater
            .ended_updates()
            .iter()
            .any(|(_, s)| *s == Stage::Committed)
            || self
                .updater
                .active_model()
                .is_some_and(|m| m.stage == Stage::Committed);
        for (&r, rels) in &self.released {
            for &g in rels {
                let rolled_in_stream = self
                    .stream
                    .iter()
                    .any(|job| matches!(job, StreamJob::Rollback { g: rg, .. } if *rg == g));
                if !rolled_in_stream && !commit_decided {
                    fail(
                        "ReleasedAfterCommit",
                        &format!("rank {r} released gen {g} before commit decided"),
                    );
                }
            }
        }
    }
}

fn check_generation_scenarios() {
    // Scenario 1a: PerRankSwitch (rank 1 runs batch 0 before bucket switch, rank 2 after)
    {
        let mut env = GenEnv::new();
        env.apply_gen();
        env.receive_one(1);
        env.receive_one(2);
        env.prepare_ends(1);
        env.prepare_ends(2);
        env.receive_one(1);
        env.receive_one(2);
        env.install(1, "b1");
        env.install(2, "b1");
        env.form_batch("b1"); // batch at stream idx 1
        env.run_one(1); // policy
        env.run_one(1); // batch on rank 1 with gen 1
        assert!(env.switch_bucket("b1"));
        env.run_all_ranks(); // rank 2 runs policy + batch; if PerRankSwitch mutated graph directly, rank 2 runs gen 2!
        env.check_c2();
    }

    // Scenario 1b: UninstalledSwitch (head installs b1, peer has NOT installed b1 yet)
    {
        let mut env = GenEnv::new();
        env.apply_gen();
        env.receive_one(1);
        env.receive_one(2);
        env.prepare_ends(1);
        env.prepare_ends(2);
        env.receive_one(1);
        env.receive_one(2);
        env.install(1, "b1");
        // Peer rank 2 has NOT installed b1 yet!
        if env.switch_bucket("b1") {
            env.form_batch("b1");
            env.run_all_ranks();
        }
        env.check_c2();
    }

    // Scenario 1c: RollbackPerRank (bucket switch queued in stream, then rollback arrives)
    {
        let mut env = GenEnv::new();
        env.apply_gen();
        env.receive_one(1);
        env.receive_one(2);
        env.prepare_ends(1);
        env.prepare_ends(2);
        env.receive_one(1);
        env.receive_one(2);
        env.install(1, "b1");
        env.install(2, "b1");
        env.install(1, "b2");
        env.install(2, "b2");
        assert!(env.switch_bucket("b1"));
        // Do NOT drain stream yet; rank 1 runs policy + bucket + batch while rank 2 lags behind,
        // and operator asks to rollback.
        env.form_batch("b1");
        env.run_one(1); // policy
        env.run_one(1); // bucket b1 -> 2
        env.run_one(1); // batch b1 runs gen 2 on rank 1
        env.now_ns += 1_000;
        let outs = drive(
            &mut env.updater,
            Input::Rollback {
                failure: Failure::new(FailureKind::Decision, "op".to_owned()),
                now_ns: env.now_ns,
            },
        );
        env.deliver(outs);
        // Process rollback command on rank 1 while rank 2 has NOT run batch yet!
        // Note: in `Switching`, operator rollback sets `rollback_asked`; switch ends -> triggers rollback!
        env.switch_bucket("b2");
        env.switch_whole_and_end();
        // Now Rollback commands are queued for ranks 1 & 2!
        env.receive_one(1);
        env.form_batch("b1");
        env.run_all_ranks();
        env.check_c2();
    }

    // Scenario 1c-2: RollbackPerRank directly mid-stream before bucket job is consumed
    {
        let mut env = GenEnv::new();
        env.apply_gen();
        env.receive_one(1);
        env.receive_one(2);
        env.prepare_ends(1);
        env.prepare_ends(2);
        env.receive_one(1);
        env.receive_one(2);
        env.install(1, "b1");
        env.install(2, "b1");
        env.install(1, "b2");
        env.install(2, "b2");
        assert!(env.switch_bucket("b1"));
        assert!(env.switch_bucket("b2"));
        env.switch_whole_and_end();
        // Now in Trial. Queue a batch and run rank 1 (gen 2), leave rank 2 behind.
        env.form_batch("b1");
        env.run_one(1); // rank 1 runs batch on gen 2
        // Operator triggers Rollback -> Updater emits Rollback cmd to 1 and 2.
        env.now_ns += 1_000;
        let outs = drive(
            &mut env.updater,
            Input::Rollback {
                failure: Failure::new(FailureKind::Decision, "op".to_owned()),
                now_ns: env.now_ns,
            },
        );
        env.deliver(outs);
        // Check EarlyRolledBack BEFORE rank 1 receives Rollback command!
        // If EarlyRolledBack mutated Updater::progress_rollback, rolled_at is ALREADY set while
        // rank 1 still serves gen 2!
        env.form_batch("b1");
        env.run_one(1);
        env.check_c2();
        // Now rank 1 processes Rollback cmd while rank 2 still hasn't run the earlier batch!
        env.receive_one(1);
        env.receive_one(2);
        env.run_all_ranks();
        env.check_c2();
    }

    // Scenario 1d: ReleaseAtSwitch (check immediately after SwitchEnds before Commit)
    {
        let mut env = GenEnv::new();
        env.apply_gen();
        env.receive_one(1);
        env.receive_one(2);
        env.prepare_ends(1);
        env.prepare_ends(2);
        env.receive_one(1);
        env.receive_one(2);
        env.install(1, "b1");
        env.install(2, "b1");
        env.install(1, "b2");
        env.install(2, "b2");
        assert!(env.switch_bucket("b1"));
        assert!(env.switch_bucket("b2"));
        env.switch_whole_and_end();
        env.run_all_ranks();
        env.check_c2(); // ReleaseAtSwitch fails ReleasedAfterCommit right here!
        // Commit cleanly on baseline
        env.now_ns += 1_000;
        let outs = drive(&mut env.updater, Input::Commit { now_ns: env.now_ns });
        env.deliver(outs);
        env.receive_one(1);
        env.receive_one(2);
        env.run_all_ranks();
        env.check_c2();
    }
}

// =============================================================================
// 2. Epoch & Replicas convergence environment (`Convergence.tla` C2/C3/E1-E4)
//    driven by real `Updater`, mirroring `epoch/mod.rs`, `buffer_pool/sessions.rs`,
//    `leader/migration.rs`, `engine/hold.rs`, `leader/updates.rs`, `process/reports.rs`.
// =============================================================================

#[derive(Clone, Debug, PartialEq, Eq)]
enum PageContent {
    None,
    Seed(&'static str),
    Mixed,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct Page {
    owners: BTreeSet<u64>,
    holder: u64,
    content: PageContent,
    key: PageContent,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct Req {
    st: &'static str, // "idle", "running", "migrating", "done"
    replica: u64,
    epoch: u64,
    engine: u64,
    host: u64,
    page: u64,
    keep: bool,
    was: u64,
}

struct EpochEnv {
    updater: Updater,
    now_ns: u64,
    seed: BTreeMap<u64, &'static str>,
    eng_life: BTreeMap<u64, &'static str>,
    eng_epoch: BTreeMap<u64, u64>,
    eng_host: BTreeMap<u64, u64>,
    eng_replica: BTreeMap<u64, u64>,
    cmds: BTreeMap<u64, Vec<EngineCommand>>,
    pages: BTreeMap<(u64, u64), Page>,
    reqs: BTreeMap<u64, Req>,
    route: BTreeMap<u64, u64>,
    role: BTreeMap<u64, &'static str>,
    served: u64,
    rolled_targets: BTreeSet<u64>,
    misread: bool,
    late: bool,
}

impl EpochEnv {
    fn new(with_bystander: bool) -> Self {
        let mut updater = Updater::new();
        updater.record_epoch(
            1,
            EpochRecord {
                status: EpochStatus::Serving,
                modules: "m1".to_owned(),
                previous: None,
                generation: Some(1),
            },
        );
        let mut seed = BTreeMap::new();
        seed.insert(1, "s1");
        seed.insert(2, "s2");
        let mut eng_life = BTreeMap::new();
        let mut eng_epoch = BTreeMap::new();
        let mut eng_host = BTreeMap::new();
        let mut eng_replica = BTreeMap::new();
        eng_life.insert(1, "serving");
        eng_epoch.insert(1, 1);
        eng_host.insert(1, 1);
        eng_replica.insert(1, 1);
        eng_life.insert(9, "absent");
        eng_epoch.insert(9, 2);
        eng_host.insert(9, 1);
        eng_replica.insert(9, 1);
        if with_bystander {
            eng_life.insert(5, "serving");
            eng_epoch.insert(5, 1);
            eng_host.insert(5, 2);
            eng_replica.insert(5, 2);
        } else {
            eng_life.insert(10, "absent");
            eng_epoch.insert(10, 2);
            eng_host.insert(10, 2);
            eng_replica.insert(10, 1);
        }
        let mut pages = BTreeMap::new();
        pages.insert(
            (1, 1),
            Page {
                owners: BTreeSet::from([1]),
                holder: 0,
                content: PageContent::None,
                key: PageContent::None,
            },
        );
        pages.insert(
            (1, 2),
            Page {
                owners: BTreeSet::from([1]),
                holder: 0,
                content: PageContent::None,
                key: PageContent::None,
            },
        );
        pages.insert(
            (2, 1),
            Page {
                owners: if with_bystander {
                    BTreeSet::from([1])
                } else {
                    BTreeSet::new()
                },
                holder: 0,
                content: PageContent::None,
                key: PageContent::None,
            },
        );
        let mut route = BTreeMap::new();
        let mut role = BTreeMap::new();
        route.insert(1, 1);
        role.insert(1, "mixed");
        if with_bystander {
            route.insert(2, 1);
            role.insert(2, "mixed");
        }
        let mut reqs = BTreeMap::new();
        for q in [1u64, 2u64] {
            reqs.insert(
                q,
                Req {
                    st: "idle",
                    replica: 0,
                    epoch: 0,
                    engine: 0,
                    host: 0,
                    page: 0,
                    keep: false,
                    was: 0,
                },
            );
        }
        Self {
            updater,
            now_ns: 1_000,
            seed,
            eng_life,
            eng_epoch,
            eng_host,
            eng_replica,
            cmds: BTreeMap::new(),
            pages,
            reqs,
            route,
            role,
            served: 0,
            rolled_targets: BTreeSet::new(),
            misread: false,
            late: false,
        }
    }

    fn deliver(&mut self, outputs: Vec<Output>) {
        for o in outputs {
            match o {
                Output::Command { launch, command, .. } => {
                    self.cmds.entry(launch).or_default().push(command);
                }
                Output::Spawn { launch, .. } => {
                    self.eng_life.insert(launch, "starting");
                }
                Output::Claim {
                    host,
                    epoch,
                    scopes,
                    retire,
                    ..
                } => {
                    let h: u64 = host.strip_prefix('h').unwrap().parse().unwrap();
                    let mut ends: BTreeSet<u64> = retire.into_iter().collect();
                    if scopes.is_empty() {
                        ends.insert(epoch);
                    }
                    for ((ph, _), pg) in self.pages.iter_mut() {
                        if *ph == h {
                            for e in &ends {
                                pg.owners.remove(e);
                            }
                            if pg.owners.is_empty() {
                                pg.holder = 0;
                                pg.key = PageContent::None;
                            }
                        }
                    }
                }
                Output::Stop { launch, .. } => {
                    self.eng_life.insert(launch, "stopped");
                    for rq in self.reqs.values_mut() {
                        if rq.st == "running" && rq.engine == launch {
                            rq.st = "done";
                            if let Some(pg) = self.pages.get_mut(&(rq.host, rq.page)) {
                                pg.holder = 0;
                            }
                        }
                    }
                }
                Output::Serve { epoch } => {
                    self.served = epoch;
                }
                Output::UpdateEnded {
                    stage: Stage::RolledBack,
                    ..
                } => {
                    for (&l, &ep) in &self.eng_epoch {
                        if ep == 2 {
                            self.rolled_targets.insert(l);
                        }
                    }
                }
                _ => {}
            }
        }
    }

    fn apply_epoch(&mut self, with_bystander: bool) {
        self.now_ns += 1_000;
        let launches = if with_bystander {
            vec![TargetLaunch {
                host: "h0001".to_owned(),
                rank: 0,
                launch: 9,
                head: 9,
                scopes: scope(0),
                layout: "B".to_owned(),
                epoch: 2,
            }]
        } else {
            vec![
                TargetLaunch {
                    host: "h0001".to_owned(),
                    rank: 0,
                    launch: 9,
                    head: 9,
                    scopes: scope(0),
                    layout: "B".to_owned(),
                    epoch: 2,
                },
                TargetLaunch {
                    host: "h0002".to_owned(),
                    rank: 1,
                    launch: 10,
                    head: 9,
                    scopes: scope(1),
                    layout: "B".to_owned(),
                    epoch: 2,
                },
            ]
        };
        let bystanders = if with_bystander {
            vec![Node::new(
                "h0002".to_owned(),
                1,
                5,
                5,
                scope(1),
                "A".to_owned(),
                1,
            )]
        } else {
            Vec::new()
        };
        let spec = UpdateSpec {
            number: 1,
            digest: "target".to_owned(),
            serving_epoch: 1,
            group: "engine".to_owned(),
            target_modules: "m2".to_owned(),
            has_package_source: false,
            nodes: vec![Node::new(
                "h0001".to_owned(),
                0,
                1,
                1,
                scope(0),
                "A".to_owned(),
                1,
            )],
            trial_ns: 3_600_000_000_000,
            form: UpdateForm::Epoch(Box::new(EpochPlan {
                epoch: 2,
                modules: "m2".to_owned(),
                launches,
                keeps: KeepPrevious::Parked,
                recompute: false,
                drain_ms: 1000,
                complete: false,
                target_layouts: vec!["B".to_owned()],
                retire: Vec::new(),
                bystanders,
            })),
        };
        let outs = drive(
            &mut self.updater,
            Input::Apply {
                spec,
                now_ns: self.now_ns,
            },
        );
        self.deliver(outs);
    }

    fn wake(&mut self, events: Vec<EngineEvent>) {
        self.now_ns += 1_000;
        let outs = drive(
            &mut self.updater,
            Input::Events {
                events,
                now_ns: self.now_ns,
            },
        );
        self.deliver(outs);
    }

    fn receive_all(&mut self, l: u64) {
        let cmds = std::mem::take(self.cmds.entry(l).or_default());
        for cmd in cmds {
            match cmd {
                EngineCommand::Promote { .. } => {
                    self.eng_life.insert(l, "serving");
                    let h = format!("h{:04}", self.eng_host[&l]);
                    self.wake(vec![EngineEvent::Report {
                        host: h,
                        launch: l,
                        report: EngineReport::Serving { generation: 1 },
                    }]);
                }
                EngineCommand::Drain { .. } => {
                    self.eng_life.insert(l, "draining");
                }
                EngineCommand::Grow => {
                    let ep = self.eng_epoch[&l];
                    let hs: BTreeSet<u64> = self
                        .eng_epoch
                        .iter()
                        .filter(|(_, e)| **e == ep)
                        .map(|(x, _)| self.eng_host[x])
                        .collect();
                    for ((h, _), pg) in self.pages.iter_mut() {
                        if hs.contains(h) && pg.owners.is_empty() {
                            pg.owners.insert(ep);
                        }
                    }
                }
                _ => {}
            }
        }
    }

    fn give_back_page(&mut self, l: u64, page: u64) -> bool {
        let h = self.eng_host[&l];
        let ep = self.eng_epoch[&l];
        let pg = self.pages.get_mut(&(h, page)).unwrap();
        // GUARD:ShrinkHeld (mirrors `buffer_pool::sessions::withdraw_segment` & `epoch::withdraw_from`)
        if pg.holder != 0 {
            return false;
        }
        pg.owners.remove(&ep);
        if pg.owners.is_empty() {
            pg.holder = 0;
            pg.key = PageContent::None;
        }
        let host = format!("h{h:04}");
        self.wake(vec![EngineEvent::Report {
            host: host.clone(),
            launch: l,
            report: EngineReport::Shrunk { host },
        }]);
        true
    }

    fn arrive(&mut self, q: u64, r: u64, engine: u64, page: u64) {
        let e = self.route[&r];
        let h = self.eng_host[&engine];
        let was = self.reqs[&q].epoch;
        let keep = self.reqs[&q].st == "migrating";
        if self.rolled_targets.contains(&engine) {
            self.late = true;
        }
        let pg = self.pages.get_mut(&(h, page)).unwrap();
        assert!(pg.owners.contains(&e) && pg.holder == 0);
        if keep {
            pg.holder = q;
            pg.content = PageContent::Mixed;
            pg.key = PageContent::None;
            self.reqs.insert(
                q,
                Req {
                    st: "running",
                    replica: r,
                    epoch: e,
                    engine,
                    host: h,
                    page,
                    keep: true,
                    was,
                },
            );
        } else if pg.key == PageContent::Seed(self.seed[&e]) {
            if pg.content != PageContent::Seed(self.seed[&e]) {
                self.misread = true;
            }
            pg.holder = q;
            self.reqs.insert(
                q,
                Req {
                    st: "running",
                    replica: r,
                    epoch: e,
                    engine,
                    host: h,
                    page,
                    keep: false,
                    was,
                },
            );
        } else {
            pg.holder = q;
            pg.content = PageContent::Seed(self.seed[&e]);
            pg.key = PageContent::None;
            self.reqs.insert(
                q,
                Req {
                    st: "running",
                    replica: r,
                    epoch: e,
                    engine,
                    host: h,
                    page,
                    keep: false,
                    was,
                },
            );
        }
    }

    fn decode(&mut self, q: u64) {
        let x = self.reqs[&q].clone();
        let expected = if x.keep {
            PageContent::Mixed
        } else {
            PageContent::Seed(self.seed[&x.epoch])
        };
        let pg = &self.pages[&(x.host, x.page)];
        if pg.content != expected || pg.holder != q {
            self.misread = true;
        }
        if self.rolled_targets.contains(&x.engine) {
            self.late = true;
        }
    }

    fn finish(&mut self, q: u64) {
        let x = self.reqs[&q].clone();
        self.reqs.get_mut(&q).unwrap().st = "done";
        let pg = self.pages.get_mut(&(x.host, x.page)).unwrap();
        pg.holder = 0;
        // GUARD:KeepPublishes (mirrors `leader/migration.rs::continuation` setting `request.cache.write = false`)
        let cache_write = !x.keep;
        pg.key = if cache_write {
            PageContent::Seed(self.seed[&x.epoch])
        } else {
            PageContent::None
        };
    }

    fn migrate(&mut self, q: u64) {
        let x = self.reqs[&q].clone();
        self.reqs.get_mut(&q).unwrap().st = "migrating";
        let pg = self.pages.get_mut(&(x.host, x.page)).unwrap();
        pg.holder = 0;
        pg.key = if x.keep {
            PageContent::None
        } else {
            PageContent::Seed(self.seed[&x.epoch])
        };
    }

    fn follow(&mut self, r: u64) {
        let pre_reqs = self.reqs.clone();
        let pre_pages = self.pages.clone();
        self.route.insert(r, self.served);
        // GUARD:Rebind (mirrors `RequestHold::set_target` directing ONLY new/held submissions, not running requests)
        let rebind_running = false;
        if rebind_running {
            for rq in self.reqs.values_mut() {
                if rq.st == "running" && rq.replica == r {
                    rq.epoch = self.served;
                }
            }
        }
        // Check E2 (SwitchMovesNoBlock) & E3 (KeptEpoch)
        if self.pages != pre_pages {
            fail("SwitchMovesNoBlock", "Follow moved or altered pages");
        }
        for (q, pre_r) in &pre_reqs {
            let post_r = &self.reqs[q];
            if pre_r.st == "running" && post_r.st == "running" && post_r.epoch != pre_r.epoch {
                fail(
                    "KeptEpoch",
                    &format!("running request {q} rebound from epoch {} to {}", pre_r.epoch, post_r.epoch),
                );
            }
        }
    }

    fn role_switch(&mut self, r: u64, new_role: &'static str) {
        let pre_pages = self.pages.clone();
        let pre_reqs = self.reqs.clone();
        let pre_route = self.route.clone();
        self.role.insert(r, new_role);
        // GUARD:RoleFlush (mirrors `MainProcess::tune` & `Replica::take` never flushing cache on role/tuning change)
        let role_flushes_pages = false;
        if role_flushes_pages {
            for rq in self.reqs.values() {
                if rq.st == "running" && rq.replica == r {
                    if let Some(pg) = self.pages.get_mut(&(rq.host, rq.page)) {
                        pg.holder = 0;
                    }
                }
            }
        }
        // Check E1 (RoleOnly)
        if self.pages != pre_pages || self.reqs != pre_reqs || self.route != pre_route {
            fail("RoleOnly", "role switch modified pages, requests, or route");
        }
    }

    fn check_c2_c3(&self) {
        if self.late {
            fail("NoNewAfterRollback", "request computed on a rolled-back target");
        }
        if self.misread {
            fail("Faithful", "request read content mismatching its key");
        }
        for (&q, rq) in &self.reqs {
            if rq.st == "running" {
                let pg = &self.pages[&(rq.host, rq.page)];
                if !pg.owners.contains(&rq.epoch) || pg.holder != q {
                    fail(
                        "Holding",
                        &format!(
                            "running req {q} (epoch {}) lost page ({},{}) (owners={:?}, holder={})",
                            rq.epoch, rq.host, rq.page, pg.owners, pg.holder
                        ),
                    );
                }
            }
        }
    }
}

fn bring_epoch_to_trial(env: &mut EpochEnv) {
    env.apply_epoch(false);
    env.wake(vec![
        EngineEvent::Hello {
            host: "h0001".to_owned(),
            launch: 9,
            build: "build".to_owned(),
        },
        EngineEvent::Hello {
            host: "h0002".to_owned(),
            launch: 10,
            build: "build".to_owned(),
        },
        EngineEvent::Report {
            host: "h0001".to_owned(),
            launch: 9,
            report: EngineReport::Parked {
                generation: 1,
                shares_regions: Some(false),
            },
        },
        EngineEvent::Report {
            host: "h0002".to_owned(),
            launch: 10,
            report: EngineReport::Parked {
                generation: 1,
                shares_regions: None,
            },
        },
    ]);
    env.receive_all(9);
    env.receive_all(10);
    // Node 1 received Drain!
    env.receive_all(1);
}

fn check_epoch_and_replicas_scenarios() {
    // Scenario 2a: Epoch EarlyRolledBack + RetireEarly
    {
        let mut env = EpochEnv::new(false);
        bring_epoch_to_trial(&mut env);
        // Free page (1, 1) from epoch 1 and grow target 9 onto (1, 1).
        assert!(env.give_back_page(1, 1));
        assert!(env.give_back_page(1, 2));
        env.receive_all(9);
        // Node 1 reports Drained -> enters Trial.
        env.wake(vec![EngineEvent::Report {
            host: "h0001".to_owned(),
            launch: 1,
            report: EngineReport::Drained { epoch: 1 },
        }]);
        env.follow(1);
        // Start running request 1 on target 9 (epoch 2, host 1, page 1).
        env.arrive(1, 1, 9, 1);
        env.check_c2_c3();
        // Operator triggers Rollback while req 1 is STILL running on target 9!
        // - If RetireEarly mutated Updater::roll_back, epoch 2 is retired immediately -> breaks Holding!
        // - If EarlyRolledBack mutated Updater::progress_rollback, rollback ends while target 9 still serves -> Decode breaks NoNewAfterRollback!
        env.now_ns += 1_000;
        let outs = drive(
            &mut env.updater,
            Input::Rollback {
                failure: Failure::new(FailureKind::Decision, "op".to_owned()),
                now_ns: env.now_ns,
            },
        );
        env.deliver(outs);
        env.check_c2_c3();
        env.decode(1);
        env.check_c2_c3();
        // Promote node 1 back cleanly -> node 1 reports Serving -> triggers Drain on targets.
        env.receive_all(1);
        env.check_c2_c3();
        // Decode req 1 again right after all previous serve (before targets drain!)
        // On Epoch EarlyRolledBack, Updater ended rollback as soon as `all_serve` became true without waiting for `all_left`!
        env.decode(1);
        env.check_c2_c3();
        // Complete drain cleanly.
        env.finish(1);
        env.receive_all(9);
        env.receive_all(10);
        env.wake(vec![
            EngineEvent::Report {
                host: "h0001".to_owned(),
                launch: 9,
                report: EngineReport::Drained { epoch: 2 },
            },
            EngineEvent::Report {
                host: "h0002".to_owned(),
                launch: 10,
                report: EngineReport::Drained { epoch: 2 },
            },
        ]);
        env.check_c2_c3();
    }

    // Scenario 2b: ShrinkHeld
    {
        let mut env = EpochEnv::new(false);
        env.arrive(1, 1, 1, 1); // req 1 holds page (1, 1) on node 1 (epoch 1)
        bring_epoch_to_trial(&mut env);
        // Attempt to shrink held page (1, 1) while req 1 still holds it!
        let _ = env.give_back_page(1, 1);
        env.check_c2_c3();
    }

    // Scenario 2c: KeepPublishes
    {
        let mut env = EpochEnv::new(false);
        env.arrive(1, 1, 1, 1); // req 1 computes on epoch 1 (seed s1) on page (1, 1)
        bring_epoch_to_trial(&mut env);
        // Free page (1, 2) so target 9 (epoch 2) can grow onto it.
        assert!(env.give_back_page(1, 2));
        env.receive_all(9);
        // Migrate req 1 from draining node 1 to target 9 (with in_flight = keep!).
        env.migrate(1);
        env.follow(1);
        env.arrive(1, 1, 9, 2); // req 1 continues on target 9 with keep=true -> page (1, 2) holds Mixed!
        env.finish(1); // MUST NOT publish Mixed under key Seed("s2")!
        // Now req 2 arrives on epoch 2 (target 9, page (1, 2)): if KeepPublishes published Mixed under Seed("s2"),
        // req 2 reuses page (1, 2) expecting Seed("s2") and reads Mixed -> violates Faithful!
        env.arrive(2, 1, 9, 2);
        env.decode(2);
        env.check_c2_c3();
    }

    // Scenario 2d: Rebind
    {
        let mut env = EpochEnv::new(false);
        env.arrive(1, 1, 1, 1); // req 1 running on replica 1, epoch 1
        bring_epoch_to_trial(&mut env);
        // Replica 1 follows served=2 while req 1 is still running on epoch 1!
        env.follow(1); // Rebind violates KeptEpoch & Holding!
        env.check_c2_c3();
    }

    // Scenario 2e: RoleFlush (MC_Replicas)
    {
        let mut env = EpochEnv::new(true);
        env.arrive(1, 1, 1, 1); // req 1 running on replica 1
        env.role_switch(1, "prefill"); // RoleFlush violates RoleOnly & Holding!
        env.check_c2_c3();
    }
}

// =============================================================================
// 3. Revisions state directory (`Revisions.tla` C1), mirroring
//    `crates/daemon/src/package/revision.rs` and `crates/daemon/src/node/serve.rs`.
// =============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RevStatus {
    Converging,
    Converged,
    RolledBack,
    Abandoned,
}

impl RevStatus {
    fn as_str(self) -> &'static str {
        match self {
            Self::Converging => "converging",
            Self::Converged => "converged",
            Self::RolledBack => "rolled_back",
            Self::Abandoned => "abandoned",
        }
    }
    fn parse(s: &str) -> Self {
        match s {
            "converging" => Self::Converging,
            "converged" => Self::Converged,
            "rolled_back" => Self::RolledBack,
            "abandoned" => Self::Abandoned,
            other => panic!("unknown status {other:?}"),
        }
    }
}

struct RevisionStore {
    root: PathBuf,
    ended: Vec<(u64, Stage)>,
    serves: u64,
    leader: bool,
}

impl RevisionStore {
    fn open(root: PathBuf) -> Self {
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(root.join("revisions")).expect("mkdir revisions");
        Self {
            root,
            ended: Vec::new(),
            serves: 0,
            leader: true,
        }
    }

    fn rev_dir(&self, n: u64) -> PathBuf {
        self.root.join("revisions").join(n.to_string())
    }

    fn numbers(&self) -> Vec<u64> {
        let mut nums = Vec::new();
        for e in fs::read_dir(self.root.join("revisions")).expect("read_dir") {
            if let Some(n) = e.expect("e").file_name().to_str().and_then(|s| s.parse::<u64>().ok()) {
                nums.push(n);
            }
        }
        nums.sort_unstable();
        nums
    }

    fn current(&self) -> Option<u64> {
        match fs::read_link(self.root.join("current")) {
            Ok(target) => target
                .file_name()
                .and_then(|s| s.to_str())
                .and_then(|s| s.parse::<u64>().ok()),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => None,
            Err(e) => panic!("read_link: {e}"),
        }
    }

    fn status(&self, n: u64) -> Option<RevStatus> {
        fs::read_to_string(self.rev_dir(n).join("revision.toml"))
            .ok()
            .map(|s| RevStatus::parse(s.trim()))
    }

    fn set_current_link(&self, n: u64) {
        let tmp = self.root.join("current.new");
        let _ = fs::remove_file(&tmp);
        std::os::unix::fs::symlink(Path::new("revisions").join(n.to_string()), &tmp)
            .expect("symlink");
        fs::rename(&tmp, self.root.join("current")).expect("rename current");
    }

    fn begin(&mut self) -> u64 {
        let next = self.numbers().last().map_or(1, |last| last + 1);
        let tmp = self.root.join("revisions").join(format!("{next}.new"));
        fs::create_dir_all(tmp.join("source")).expect("mkdir");
        fs::write(tmp.join("revision.toml"), RevStatus::Converging.as_str()).expect("write");
        fs::rename(&tmp, self.rev_dir(next)).expect("rename");
        // GUARD:EarlyCurrent (mirrors `Revisions::begin` leaving `current` untouched until `converged`)
        let early_current = false;
        if early_current {
            self.set_current_link(next);
        }
        next
    }

    fn record_update_end(&mut self, n: u64, stage: Stage) {
        self.ended.push((n, stage));
    }

    fn converge(&mut self, n: u64, kept: usize) {
        let failed = self
            .ended
            .iter()
            .any(|(num, st)| *num == n && matches!(st, Stage::RolledBack | Stage::Abandoned));
        // GUARD:UncheckedConverge (mirrors `node/serve.rs::converge` only calling `revisions.converged` on `Phase::Committed`)
        if failed {
            self.ended_rev(n, RevStatus::RolledBack);
            return;
        }
        fs::write(self.rev_dir(n).join("revision.toml"), RevStatus::Converged.as_str()).expect("w");
        self.set_current_link(n);
        self.prune(kept);
        self.serves = n;
    }

    fn ended_rev(&mut self, n: u64, st: RevStatus) {
        fs::write(self.rev_dir(n).join("revision.toml"), st.as_str()).expect("w");
    }

    fn prune(&mut self, kept: usize) {
        let current = self.current();
        let numbers = self.numbers();
        let old = numbers.len().saturating_sub(kept);
        for number in numbers.into_iter().take(old) {
            // GUARD:PruneCurrent (mirrors `crates/daemon/src/package/revision.rs::prune` line 542)
            if Some(number) == current || self.status(number) == Some(RevStatus::Converging) {
                continue;
            }
            fs::remove_dir_all(self.rev_dir(number)).expect("remove pruned");
        }
    }

    fn crash_and_restart(&mut self) {
        self.leader = false;
        self.leader = true;
        for n in self.numbers() {
            if self.status(n) == Some(RevStatus::Converging) {
                fs::write(self.rev_dir(n).join("revision.toml"), RevStatus::Abandoned.as_str())
                    .expect("w");
            }
        }
        // GUARD:StartNewest (mirrors `node/serve.rs::start` loading `self.revisions.current()?`, not newest)
        let start_rev = self.current();
        self.serves = start_rev.unwrap_or(0);
    }

    fn check_c1(&self) {
        let cur = self.current().unwrap_or(0);
        if cur != 0 {
            match self.status(cur) {
                Some(RevStatus::Converged) => {}
                other => fail(
                    "CurrentConverged",
                    &format!("current revision {cur} has status {other:?} (not stored & converged)"),
                ),
            }
            if self
                .ended
                .iter()
                .any(|(n, st)| *n == cur && matches!(st, Stage::RolledBack | Stage::Abandoned))
            {
                fail(
                    "CurrentCommitted",
                    &format!("current revision {cur}'s update rolled back or was abandoned"),
                );
            }
        }
        if self.leader && self.serves != cur {
            fail(
                "ServesCurrent",
                &format!("leader serves revision {} != current {}", self.serves, cur),
            );
        }
    }
}

fn check_revisions_scenarios(work_dir: &Path) {
    // 3a: EarlyCurrent (check immediately after `begin` before `converge`)
    {
        let mut s = RevisionStore::open(work_dir.join("rev-early"));
        let r1 = s.begin();
        s.check_c1(); // EarlyCurrent fails CurrentConverged here!
        s.record_update_end(r1, Stage::Committed);
        s.converge(r1, 64);
        s.check_c1();
    }

    // 3b: PruneCurrent (rev 1 converges, rev 2 & rev 3 fail, then prune with kept=2 -> rev 1 is older than newest 2!)
    {
        let mut s = RevisionStore::open(work_dir.join("rev-prune"));
        let r1 = s.begin();
        s.record_update_end(r1, Stage::Committed);
        s.converge(r1, 2);
        let r2 = s.begin();
        s.ended_rev(r2, RevStatus::RolledBack);
        let r3 = s.begin();
        s.ended_rev(r3, RevStatus::RolledBack);
        s.prune(2);
        s.check_c1(); // PruneCurrent deleted rev 1 while current==1 -> fails CurrentConverged!
    }

    // 3c: UncheckedConverge (rev 1 converges, rev 2's update rolls back, attempt converge)
    {
        let mut s = RevisionStore::open(work_dir.join("rev-unchecked"));
        let r1 = s.begin();
        s.record_update_end(r1, Stage::Committed);
        s.converge(r1, 64);
        let r2 = s.begin();
        s.record_update_end(r2, Stage::RolledBack);
        s.converge(r2, 64);
        s.check_c1(); // UncheckedConverge makes rev 2 current -> fails CurrentCommitted!
    }

    // 3d: StartNewest (rev 1 converges, rev 2 begins and leader crashes & restarts)
    {
        let mut s = RevisionStore::open(work_dir.join("rev-restart"));
        let r1 = s.begin();
        s.record_update_end(r1, Stage::Committed);
        s.converge(r1, 64);
        let _r2 = s.begin();
        s.crash_and_restart();
        s.check_c1(); // StartNewest serves rev 2 while current==1 -> fails ServesCurrent!
    }
}

fn main() {
    let work_dir = PathBuf::from(std::env::args().nth(1).expect("work_dir"));
    let filter = std::env::args().nth(2).unwrap_or_else(|| "all".to_owned());
    match filter.as_str() {
        "MC_Generation" => check_generation_scenarios(),
        "MC_Epoch" | "MC_Replicas" => check_epoch_and_replicas_scenarios(),
        "MC_Revisions" => check_revisions_scenarios(&work_dir),
        _ => {
            check_generation_scenarios();
            check_epoch_and_replicas_scenarios();
            check_revisions_scenarios(&work_dir);
        }
    }
}
"""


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
                rel_path="crates/engine/src/process/generation/mod.rs",
                snippet="""    for chunk in order.chunks(SWITCHED_TOGETHER) {
        let keys = chunk.to_vec();
        ended(vec![route.ready(generation, Some(keys.clone()))], &what)?;
        ended(vec![route.switch_buckets(generation, keys)], &what)?;
    }""",
            ),
            VerbatimGuard(
                rel_path="crates/engine/src/executor/route.rs",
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
                rel_path="crates/engine/src/process/generation/mod.rs",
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
                rel_path="crates/engine/src/runner/graphs/update.rs",
                snippet="""            if pending.contains(bucket) {
                return Err(Error::Invariant(format!(
                    "bucket {bucket} switches to generation {number} before its capture was \\
                     installed"
                )));
            }""",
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
                rel_path="crates/engine/src/runner/graphs/update.rs",
                snippet="""        let kept = std::mem::replace(&mut state.serving, next);
        state.update = Update::Trial { kept };""",
            ),
        ),
        mutations=(
            SourceMutation(
                target="harness",
                old="        let release_at_switch = false;",
                new="        let release_at_switch = true;",
            ),
        ),
    ),
    # ------------------------------------------------------------------
    # Direct `crates/core/src/updater/mod.rs` hazards (3 rows)
    # ------------------------------------------------------------------
    ConvergenceHazard(
        config="MC_Generation",
        name="EarlyRolledBack",
        expected_prop="NoNewAfterRollback",
        shipped_guards=(
            VerbatimGuard(
                rel_path="crates/core/src/updater/mod.rs",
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
                target="core:updater/mod.rs",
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
                rel_path="crates/core/src/updater/mod.rs",
                snippet="""        let all_serve = match &self.active {
            Some(u) => u.acknowledged.len() == u.nodes.len(),
            None => false,
        };
        if !all_serve {
            return;
        }""",
            ),
            VerbatimGuard(
                rel_path="crates/core/src/updater/mod.rs",
                snippet="""        if !all_left {
            return;
        }""",
            ),
        ),
        mutations=(
            SourceMutation(
                target="core:updater/mod.rs",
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
                target="core:updater/mod.rs",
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
                rel_path="crates/core/src/updater/mod.rs",
                snippet="""                self.previous_serves(still_serving[si]);
                si = si + 1;
            }
        }
        self.progress_rollback(now_ns);""",
            ),
        ),
        mutations=(
            SourceMutation(
                target="core:updater/mod.rs",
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
                    ActiveForm::Generation => None,
                },
                None => None,
            };
            if let Some(epoch) = early_epoch {
                let mut ret: Vec<u64> = Vec::new();
                ret.push(epoch);
                let early_steps = self.retire_everywhere_steps(ret.as_slice());
                let mut ei: usize = 0;
                while ei < early_steps.len() {
                    self.emit(Output::Claim {
                        host: clone_string(&early_steps[ei].host),
                        epoch: early_steps[ei].epoch,
                        scopes: clone_scopes(early_steps[ei].scopes.as_slice()),
                        retire: clone_u64_vec(early_steps[ei].retire.as_slice()),
                        release: clone_scopes(early_steps[ei].release.as_slice()),
                    });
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
                rel_path="crates/engine/src/process/epoch/mod.rs",
                snippet="""        if let Err(refusal) = head.withdraw(&name, segment) {
            return (from, Err(refusal));
        }""",
            ),
            VerbatimGuard(
                rel_path="crates/core/src/buffer_pool/sessions.rs",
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
                rel_path="crates/daemon/src/leader/migration.rs",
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
                rel_path="crates/daemon/src/engine/hold.rs",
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
                rel_path="crates/engine/src/process/reports.rs",
                snippet="""            let relayed = binding
                .on_peers(&RankOperation::Tune(Box::new(tuning.clone())))
                .map(|_| {
                    snapshot.store(Arc::new(tuning));
                    None
                })""",
            ),
            VerbatimGuard(
                rel_path="crates/daemon/src/leader/updates.rs",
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
                rel_path="crates/daemon/src/package/revision.rs",
                snippet="""        let path = self.path(number);
        std::fs::rename(&temporary, &path)
            .with_context(|| format!("renaming {} into place", temporary.display()))?;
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
                rel_path="crates/daemon/src/package/revision.rs",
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
        shipped_guards=(
            VerbatimGuard(
                rel_path="crates/daemon/src/node/serve.rs",
                snippet="""                match leader.update_phase(id) {
                    Some(Phase::Committed) => break Ok(()),
                    Some(Phase::RolledBack | Phase::Abandoned) | None => {""",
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
                rel_path="crates/daemon/src/node/serve.rs",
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


def compile_core_rlib(
    src_dir: Path,
    core_rlib: Path,
    deps_tuple: tuple[Path, Path, Path, Path],
) -> subprocess.CompletedProcess[str]:
    deps, vstd_rlib, builtin_rlib, macros_so = deps_tuple
    rustc = "/root/.cargo/bin/rustc" if Path("/root/.cargo/bin/rustc").is_file() else "rustc"
    return subprocess.run(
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


def compile_harness_bin(
    harness_src: Path,
    harness_bin: Path,
    core_rlib: Path,
    deps_tuple: tuple[Path, Path, Path, Path],
) -> subprocess.CompletedProcess[str]:
    deps, _, _, _ = deps_tuple
    rustc = "/root/.cargo/bin/rustc" if Path("/root/.cargo/bin/rustc").is_file() else "rustc"
    return subprocess.run(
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
            f"dependency={core_rlib.parent}",
            "--extern",
            f"uniserve_core={core_rlib}",
            str(harness_src),
            "-o",
            str(harness_bin),
        ],
        capture_output=True,
        text=True,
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
                    dummy_model = shared_hazards.ModelSpec(
                        name="convergence",
                        core_modules=("collections", "machine"),
                        core_dirs=("updater",),
                        harness_rs="",
                        hazards=(),
                    )
                    shared_hazards.copy_core_subset(dummy_model, src_dir)
                    for mut in core_muts:
                        rel = mut.target[len("core:") :]
                        target_file = src_dir / rel
                        cur = target_file.read_text()
                        if cur.count(mut.old) != mut.count:
                            raise AssertionError(
                                f"Mutation mismatch in temp {rel}: expected {mut.count}, found {cur.count(mut.old)}"
                            )
                        target_file.write_text(cur.replace(mut.old, mut.new, mut.count))
                    core_rlib = tmp_path / "libuniserve_core.rlib"
                    res_lib = compile_core_rlib(src_dir, core_rlib, deps_tuple)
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
        res_bin = compile_harness_bin(harness_src, harness_bin, core_rlib, deps_tuple)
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
        description="Run all 14 Rust-side hazards (15 rows) for the convergence model."
    )
    ap.add_argument("--deps-dir", type=Path, default=None)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    deps_tuple = shared_hazards.find_compatible_verus_deps(args.deps_dir)
    with tempfile.TemporaryDirectory(prefix="rust-haz-conv-base-") as base_tmp:
        base_path = Path(base_tmp)
        base_src = base_path / "src"
        dummy_model = shared_hazards.ModelSpec(
            name="convergence",
            core_modules=("collections", "machine"),
            core_dirs=("updater",),
            harness_rs="",
            hazards=(),
        )
        shared_hazards.copy_core_subset(dummy_model, base_src)
        base_rlib = base_path / "libuniserve_core.rlib"
        res_base_lib = compile_core_rlib(base_src, base_rlib, deps_tuple)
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
