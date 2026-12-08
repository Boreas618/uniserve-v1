use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::fs;
use std::path::{Path, PathBuf};

use hlse_core::graph_lease::{CaptureCoordinator, GraphLifecycle};
use hlse_core::machine::Machine;
use hlse_core::replay::violate as fail;
use hlse_core::updater::sanitizer::{
    EarlyStatus, ReplayTallySummary, RunKind, RuntimeState, SanitizerInput, SanitizerMachine,
    SanitizerOutput, StartKind, StartupPhase, may_skip_calibration,
};
use hlse_core::updater::{
    EngineCommand, EngineEvent, EngineReport, EpochPlan, EpochRecord, EpochStatus, Failure,
    FailureKind, Input, Node, Output, Scope, Stage, TargetLaunch, UpdateForm, UpdateSpec, Updater,
};

/// What the updater gave, as the environment sees it: the fields of an effect the nodes carried
/// out, or any other output as given.
enum Seen {
    Command {
        launch: u64,
        command: EngineCommand,
    },
    Spawn {
        launch: u64,
    },
    Claim {
        host: String,
        epoch: u64,
        scopes: Vec<Scope>,
        retire: Vec<u64>,
    },
    Stop {
        launch: u64,
    },
    Other(Output),
}

/// Takes `input`, the nodes carrying out every effect it gives at once: each copy, spawn, claim,
/// publication and retention succeeds, and each stop ends with the node reaping the process.
/// Each effect's end is the input its consumption makes.
fn drive(u: &mut Updater, input: Input) -> Vec<Seen> {
    let mut out = Vec::new();
    u.take(input);
    while let Some(o) = u.next() {
        match o {
            Output::CopySource(copy) => u.take(copy.copied(0)),
            Output::HoldSanitizer(hold) => u.take(hold.done(0)),
            Output::Spawn(spawn) => {
                out.push(Seen::Spawn {
                    launch: spawn.launch(),
                });
                u.take(spawn.started(0));
            }
            Output::Claim(claim) => {
                out.push(Seen::Claim {
                    host: claim.host().to_owned(),
                    epoch: claim.epoch(),
                    scopes: claim.scopes().to_vec(),
                    retire: claim.retire().to_vec(),
                });
                u.take(claim.claimed(0));
            }
            Output::Publish(publish) => u.take(publish.published(0)),
            Output::KeepWeights(keep) => u.take(keep.kept(0, String::new(), 0)),
            Output::Stop(stop) => {
                out.push(Seen::Stop {
                    launch: stop.launch(),
                });
                u.take(stop.exited(0));
            }
            Output::Command(command) => out.push(Seen::Command {
                launch: command.launch(),
                command: command.command().clone(),
            }),
            other => out.push(Seen::Other(other)),
        }
    }
    out
}

/// An updater that took the serving epoch's record as a daemon's next image does.
fn serving_updater() -> Updater {
    let mut updater = Updater::new();
    updater.take(Input::Adopt {
        records: vec![(
            1,
            EpochRecord {
                status: EpochStatus::Serving,
                modules: "m1".to_owned(),
                previous: None,
                generation: Some(1),
            },
        )],
        unavailable: Vec::new(),
    });
    while updater.next().is_some() {}
    updater
}

fn scope(rank: u32) -> Vec<Scope> {
    vec![Scope {
        group: "model".to_owned(),
        rank,
    }]
}

// =============================================================================
// 1. Generation convergence environment (`Convergence.tla` C2) driven by real `Updater`
//    Mirrors `backends/engine/src/process/updates/mod.rs`, `executor/route.rs`,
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

fn bucket_id(b: &str) -> u64 {
    match b {
        "b1" => 1,
        "b2" => 2,
        _ => 0,
    }
}

struct GenEnv {
    updater: Updater,
    lifecycle: BTreeMap<u64, GraphLifecycle>,
    coordinator: BTreeMap<u64, CaptureCoordinator>,
    now_ns: u64,
    cmds: BTreeMap<u64, Vec<EngineCommand>>,
    gst: BTreeMap<u64, &'static str>,
    cur_gen: BTreeMap<u64, u64>,
    next_gen: BTreeMap<u64, u64>,
    /// The update each engine's last generation command named, which its reports echo.
    tag: BTreeMap<u64, u64>,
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
        let updater = serving_updater();
        let mut lifecycle = BTreeMap::new();
        let mut coordinator = BTreeMap::new();
        let mut gst = BTreeMap::new();
        let mut cur_gen = BTreeMap::new();
        let mut next_gen = BTreeMap::new();
        let mut installed = BTreeMap::new();
        let mut graph = BTreeMap::new();
        let mut released = BTreeMap::new();
        let mut pos = BTreeMap::new();
        let mut cmds = BTreeMap::new();
        for l in [1u64, 2u64] {
            let mut lc = GraphLifecycle::new(1);
            lc.map_range(0).expect("map range 0");
            lc.install_background(1, 1, true, &[0])
                .expect("install b1 gen 1");
            lc.install_background(2, 1, true, &[0])
                .expect("install b2 gen 1");
            lifecycle.insert(l, lc);

            let mut cc = CaptureCoordinator::new();
            assert!(cc.register_instance(0, 1));
            coordinator.insert(l, cc);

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
            lifecycle,
            coordinator,
            now_ns: 1_000,
            cmds,
            gst,
            cur_gen,
            next_gen,
            tag: BTreeMap::new(),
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

    fn deliver(&mut self, outputs: Vec<Seen>) {
        for o in outputs {
            match o {
                Seen::Command { launch, command } => {
                    self.cmds.entry(launch).or_default().push(command);
                }
                Seen::Other(Output::UpdateEnded {
                    stage: Stage::RolledBack,
                    snapshot,
                    ..
                }) => {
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
            EngineCommand::Prepare { update, generation } => {
                self.tag.insert(l, update);
                self.gst.insert(l, "preparing");
                self.next_gen.insert(l, generation);
                self.lifecycle
                    .get_mut(&l)
                    .unwrap()
                    .prepare(generation, &[1, 2])
                    .expect("lifecycle prepare");
                let cc = self.coordinator.get_mut(&l).unwrap();
                cc.cancel_background_older_than(generation);
                assert!(cc.submit_work(generation));
            }
            EngineCommand::Switch { generation, update } => {
                self.tag.insert(l, update);
                if l == 1 {
                    self.gst.insert(1, "switching");
                    self.stream.push(StreamJob::Policy { g: generation });
                } else {
                    self.gst.insert(l, "trial");
                    self.wake_report(l, EngineReport::Switched { generation, update });
                }
            }
            EngineCommand::Rollback { update, .. } => {
                self.tag.insert(l, update);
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
                        update,
                    },
                );
            }
            EngineCommand::Commit { .. } => {
                let old_g = self.cur_gen[&l];
                let next_g = self.next_gen[&l];
                self.lifecycle
                    .get_mut(&l)
                    .unwrap()
                    .commit(next_g)
                    .expect("lifecycle commit");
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
                update: self.tag.get(&l).copied().unwrap_or(0),
            },
        );
    }

    fn install(&mut self, l: u64, b: &'static str) {
        let g = self.next_gen[&l];
        self.installed.get_mut(&l).unwrap().insert((b, g));
        self.lifecycle
            .get_mut(&l)
            .unwrap()
            .install_background(bucket_id(b), g, true, &[0])
            .expect("lifecycle install_background");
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
        // Drive shipped `GraphLifecycle::switch` on every rank: keeping `kept_gen == Some(kept)`
        // until `Commit` is the `ReleaseAtSwitch` guard.
        for r in [1u64, 2u64] {
            self.lifecycle
                .get_mut(&r)
                .unwrap()
                .switch(g)
                .expect("lifecycle switch");
        }
        if [1u64, 2u64]
            .iter()
            .any(|r| self.lifecycle[r].kept_gen != Some(kept))
        {
            self.stream.push(StreamJob::Release { g: kept });
        }
        let update = self.tag.get(&1).copied().unwrap_or(0);
        self.wake_report(
            1,
            EngineReport::Switched {
                generation: g,
                update,
            },
        );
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
                let _ = self
                    .lifecycle
                    .get_mut(&r)
                    .unwrap()
                    .switch_buckets(g, &[bucket_id(b)]);
                self.graph.get_mut(&r).unwrap().insert(b, g);
            }
            StreamJob::Rollback { g, kept } => {
                let cc = self.coordinator.get_mut(&r).unwrap();
                cc.cancel_and_drain(g);
                cc.finish_active_work();
                let _ = cc.flush_drains();
                assert!(cc.is_drained(g));
                let _ = self.lifecycle.get_mut(&r).unwrap().rollback(g);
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
            fail(
                "HeldGraphs",
                "rank ran batch on uninstalled or released graph",
            );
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

    // Scenario 1d: ReleaseAtSwitch + hot-subset Trial + in-trial cold switch before Commit
    {
        let mut env = GenEnv::new();
        env.apply_gen();
        env.receive_one(1);
        env.receive_one(2);
        env.prepare_ends(1);
        env.prepare_ends(2);
        env.receive_one(1);
        env.receive_one(2);
        // Only hot bucket `b1` installs and switches before entering `Trial`.
        env.install(1, "b1");
        env.install(2, "b1");
        assert!(env.switch_bucket("b1"));
        env.switch_whole_and_end();
        // Cold bucket `b2` still executes on `kept` (gen 1) during `Trial`.
        env.form_batch("b2");
        env.run_all_ranks();
        env.check_c2(); // ReleaseAtSwitch fails HeldGraphs/ReleasedAfterCommit right here!
        // Cold bucket `b2` installs and switches during `Trial`, then runs gen 2 before `Commit`.
        env.install(1, "b2");
        env.install(2, "b2");
        assert!(env.switch_bucket("b2"));
        env.form_batch("b2");
        env.run_all_ranks();
        env.check_c2();
        // Commit cleanly on baseline once all buckets switched.
        env.now_ns += 1_000;
        let outs = drive(&mut env.updater, Input::Commit { now_ns: env.now_ns });
        env.deliver(outs);
        env.receive_one(1);
        env.receive_one(2);
        env.run_all_ranks();
        env.check_c2();
    }

    // Scenario 1e: Hot-subset Trial followed by Rollback before cold bucket installs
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
        assert!(env.switch_bucket("b1"));
        env.switch_whole_and_end();
        env.form_batch("b1");
        env.form_batch("b2");
        env.run_all_ranks();
        env.check_c2();
        env.now_ns += 1_000;
        let outs = drive(
            &mut env.updater,
            Input::Rollback {
                failure: Failure::new(FailureKind::Decision, "op".to_owned()),
                now_ns: env.now_ns,
            },
        );
        env.deliver(outs);
        env.receive_one(1);
        env.receive_one(2);
        env.form_batch("b1");
        env.form_batch("b2");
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
    /// The targets a rollback keeps serving a replica whose previous engine did not start again
    /// (`Output::TargetServes`): the rollback does not roll them back.
    staying: BTreeSet<u64>,
    rolled_targets: BTreeSet<u64>,
    misread: bool,
    late: bool,
}

impl EpochEnv {
    fn new(with_bystander: bool) -> Self {
        let updater = serving_updater();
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
            staying: BTreeSet::new(),
            rolled_targets: BTreeSet::new(),
            misread: false,
            late: false,
        }
    }

    fn deliver(&mut self, outputs: Vec<Seen>) {
        for o in outputs {
            match o {
                Seen::Command { launch, command } => {
                    self.cmds.entry(launch).or_default().push(command);
                }
                Seen::Spawn { launch } => {
                    self.eng_life.insert(launch, "starting");
                }
                Seen::Claim {
                    host,
                    epoch,
                    scopes,
                    retire,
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
                Seen::Stop { launch } => {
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
                Seen::Other(Output::Route { epoch, .. }) => {
                    self.served = epoch;
                }
                Seen::Other(Output::TargetServes { targets, .. }) => {
                    self.staying.extend(targets);
                }
                Seen::Other(Output::UpdateEnded {
                    stage: Stage::RolledBack,
                    ..
                }) => {
                    for (&l, &ep) in &self.eng_epoch {
                        if ep == 2 && !self.staying.contains(&l) {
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
                recompute: false,
                complete: false,
                share: hlse_core::updater::WHOLE,
                relaunch: false,
                target_layouts: vec!["B".to_owned()],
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
                EngineCommand::Grow { .. } => {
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
                    &format!(
                        "running request {q} rebound from epoch {} to {}",
                        pre_r.epoch, post_r.epoch
                    ),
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
            fail(
                "NoNewAfterRollback",
                "request computed on a rolled-back target",
            );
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
        env.follow(1);
        // Start running request 1 on target 9 (epoch 2, host 1, page 1).
        env.arrive(1, 1, 9, 1);
        env.check_c2_c3();
        // Operator asks for a rollback while node 1 still drains and req 1 is STILL running on
        // target 9: the switch ends into it, so the previous epoch, never stopped, is promoted.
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
        // Node 1 reports Drained -> the switch ends and the rollback begins.
        // - If RetireEarly mutated Updater::roll_back, epoch 2 is retired immediately -> breaks Holding!
        // - If EarlyRolledBack mutated Updater::progress_rollback, rollback ends while target 9 still serves -> Decode breaks NoNewAfterRollback!
        env.wake(vec![EngineEvent::Report {
            host: "h0001".to_owned(),
            launch: 1,
            report: EngineReport::Drained { epoch: 1 },
        }]);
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
//    `backends/daemon/src/package/revision.rs` and `backends/daemon/src/supervision/service/mod.rs`.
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
            if let Some(n) = e
                .expect("e")
                .file_name()
                .to_str()
                .and_then(|s| s.parse::<u64>().ok())
            {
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
        // GUARD:UncheckedConverge (mirrors `node/serve/mod.rs` calling `revisions.converged` only when
        // `node/serve/converge.rs::follow_update` saw the update settle `Phase::Committed`)
        if failed {
            self.ended_rev(n, RevStatus::RolledBack);
            return;
        }
        fs::write(
            self.rev_dir(n).join("revision.toml"),
            RevStatus::Converged.as_str(),
        )
        .expect("w");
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
            // GUARD:PruneCurrent (mirrors `backends/daemon/src/package/revision.rs::prune` line 542)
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
                fs::write(
                    self.rev_dir(n).join("revision.toml"),
                    RevStatus::Abandoned.as_str(),
                )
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
                    &format!(
                        "current revision {cur} has status {other:?} (not stored & converged)"
                    ),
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

// =============================================================================
// 4. Ends without proof and starts that failed (`Convergence.tla` C3 `Holding` and C4
//    `RoutedStarted` in `MC_Unproven` and `MC_Recovery`), driven by the real `Updater`.
//
//    The nodes end every effect at once, as `drive` does, except that the stops of the
//    launches in `unproven` end without proof (the node did not reap the process in time), the
//    commands to the launches in `undeliverable` do not reach their engine, and every start of a
//    recovery fails when `starts_fail`. An engine whose stop ended without proof may still run:
//    a request it serves still holds its page of the engine's epoch on its host, so a claim that
//    retires that epoch there, or a retention that releases the rest of its storage there,
//    takes the page from under the request.
// =============================================================================

/// What the nodes made of the effects of one scenario.
#[derive(Default)]
struct Ends {
    unproven: BTreeSet<u64>,
    undeliverable: BTreeSet<u64>,
    starts_fail: bool,
    /// `(host, epoch)` whose storage a claim retired.
    retired: Vec<(String, u64)>,
    /// `(host, epoch)` whose weights a retention kept, releasing the rest of its storage.
    kept: Vec<(String, u64)>,
    /// The epochs requests were routed to.
    served: Vec<u64>,
    /// The launches a recovery started.
    started: BTreeSet<u64>,
}

impl Ends {
    /// Takes `input` and every end of the effects it gives: the ends come back in the order the
    /// effects were asked for, each after the ends of the effects asked before it.
    fn take(&mut self, u: &mut Updater, input: Input) {
        let mut inputs = VecDeque::from([input]);
        while let Some(input) = inputs.pop_front() {
            u.take(input);
            while let Some(o) = u.next() {
                if let Some(end) = self.end(o) {
                    inputs.push_back(end);
                }
            }
        }
    }

    fn end(&mut self, o: Output) -> Option<Input> {
        match o {
            Output::CopySource(copy) => Some(copy.copied(0)),
            Output::HoldSanitizer(hold) => Some(hold.done(0)),
            Output::Spawn(spawn) => Some(spawn.started(0)),
            Output::Claim(claim) => {
                for epoch in claim.retire() {
                    self.retired.push((claim.host().to_owned(), *epoch));
                }
                if claim.scopes().is_empty() {
                    self.retired.push((claim.host().to_owned(), claim.epoch()));
                }
                Some(claim.claimed(0))
            }
            Output::Publish(publish) => Some(publish.published(0)),
            Output::KeepWeights(keep) => {
                self.kept.push((keep.host().to_owned(), keep.epoch()));
                Some(keep.kept(0, String::new(), 0))
            }
            Output::Stop(stop) => {
                if self.unproven.contains(&stop.launch()) {
                    Some(stop.unknown("the node did not reap it in time".to_owned(), 0))
                } else {
                    Some(stop.exited(0))
                }
            }
            Output::Command(command) => {
                if self.undeliverable.contains(&command.launch()) {
                    Some(command.undelivered("the engine's link closed".to_owned(), 0))
                } else {
                    None
                }
            }
            Output::Relaunch(relaunch) => Some(relaunch.failed("no engine to start".to_owned(), 0)),
            Output::Program(program) => Some(program.swapped(0)),
            Output::Restart(restart) => {
                if self.starts_fail {
                    Some(restart.failed("the replica's engine did not start".to_owned(), 0))
                } else {
                    let launch = 100 + restart.replica();
                    self.started.insert(launch);
                    Some(restart.started(launch, 0))
                }
            }
            Output::Route { epoch, .. } => {
                self.served.push(epoch);
                None
            }
            _ => None,
        }
    }

    /// `Holding`: a request of the engine of `launch`, whose stop ended without proof, holds a
    /// page of `epoch` on `host`; no claim retired that epoch there and no retention released it.
    fn check_holding(&self, host: &str, epoch: u64, launch: u64) {
        let taken = |(h, e): &(String, u64)| h == host && *e == epoch;
        if self.retired.iter().any(taken) {
            fail(
                "Holding",
                &format!(
                    "a claim retired epoch {epoch} on {host} while engine {launch} may still hold its page"
                ),
            );
        }
        if self.kept.iter().any(taken) {
            fail(
                "Holding",
                &format!(
                    "a retention released epoch {epoch} on {host} while engine {launch} may still hold its page"
                ),
            );
        }
    }

    /// `RoutedStarted`: requests are routed only to an epoch an engine of which started.
    fn check_routed_started(&self, epoch: u64) {
        if self.served.contains(&epoch) && self.started.is_empty() {
            fail(
                "RoutedStarted",
                &format!("requests are routed to epoch {epoch}, which no engine started"),
            );
        }
    }
}

fn h(n: u64) -> String {
    format!("h{n:04}")
}

fn check_unproven_scenarios() {
    // Scenario 4a: ReclaimUnproven (MC_Unproven). An epoch update on one host: the drain does
    // not reach the serving engine 1, which serves its request on; its stops end without proof,
    // and the commit's claims reclaim the previous epoch's storage.
    {
        let mut u = serving_updater();
        let mut ends = Ends {
            unproven: BTreeSet::from([1]),
            undeliverable: BTreeSet::from([1]),
            ..Ends::default()
        };
        let spec = UpdateSpec {
            number: 1,
            digest: "target".to_owned(),
            serving_epoch: 1,
            group: "engine".to_owned(),
            target_modules: "m2".to_owned(),
            has_package_source: false,
            nodes: vec![Node::new(h(1), 0, 1, 1, scope(0), "A".to_owned(), 1)],
            trial_ns: 3_600_000_000_000,
            form: UpdateForm::Epoch(Box::new(EpochPlan {
                epoch: 2,
                modules: "m2".to_owned(),
                launches: vec![TargetLaunch {
                    host: h(1),
                    rank: 0,
                    launch: 9,
                    head: 9,
                    scopes: scope(0),
                    layout: "B".to_owned(),
                    epoch: 2,
                }],
                recompute: false,
                complete: false,
                share: hlse_core::updater::WHOLE,
                relaunch: false,
                target_layouts: vec!["B".to_owned()],
                bystanders: Vec::new(),
            })),
        };
        ends.take(
            &mut u,
            Input::Apply {
                spec,
                now_ns: 1_000,
            },
        );
        let events = vec![
            EngineEvent::Hello {
                host: h(1),
                launch: 9,
                build: "build".to_owned(),
            },
            EngineEvent::Report {
                host: h(1),
                launch: 9,
                report: EngineReport::Parked {
                    generation: 1,
                    shares_regions: Some(false),
                },
            },
        ];
        ends.take(
            &mut u,
            Input::Events {
                events,
                now_ns: 2_000,
            },
        );
        let serving = vec![EngineEvent::Report {
            host: h(1),
            launch: 9,
            report: EngineReport::Serving { generation: 1 },
        }];
        ends.take(
            &mut u,
            Input::Events {
                events: serving,
                now_ns: 3_000,
            },
        );
        ends.take(&mut u, Input::Commit { now_ns: 4_000 });
        ends.check_holding(&h(1), 1, 1);
    }

    // Scenario 4b: RetainUnproven (MC_Recovery). The weights of epoch 1, which no replica
    // serves, are retained: the stop of its engine 1 ends without proof.
    {
        let mut u = serving_updater();
        let mut ends = Ends {
            unproven: BTreeSet::from([1]),
            ..Ends::default()
        };
        let input = Input::Retain {
            engines: vec![("engine".to_owned(), 1)],
            ended: Vec::new(),
            epochs: vec![1],
            hosts: vec![h(1)],
        };
        ends.take(&mut u, input);
        ends.check_holding(&h(1), 1, 1);
    }

    // Scenario 4c: ServeUnstarted (MC_Recovery). A recovery whose every start fails.
    {
        let mut u = serving_updater();
        let mut ends = Ends {
            starts_fail: true,
            ..Ends::default()
        };
        let spec = UpdateSpec {
            number: 1,
            digest: "target".to_owned(),
            serving_epoch: 1,
            group: "engine".to_owned(),
            target_modules: "m1".to_owned(),
            has_package_source: false,
            nodes: Vec::new(),
            trial_ns: 3_600_000_000_000,
            form: UpdateForm::Recovery {
                epoch: 3,
                replicas: vec![(1, h(1))],
                hosts: vec![h(1)],
            },
        };
        ends.take(
            &mut u,
            Input::Apply {
                spec,
                now_ns: 1_000,
            },
        );
        ends.check_routed_started(3);
    }
}

// =============================================================================
// 5. Sanitizer lifecycle & lazy calibration skip (`Sanitizer.tla`, 7 hazards)
// =============================================================================

fn drain_sanitizer(m: &mut SanitizerMachine) -> Vec<SanitizerOutput> {
    let mut out = Vec::new();
    while let Some(item) = m.next() {
        out.push(item);
    }
    out
}

fn check_sanitizer_scenarios() {
    // 1. ColdStartSpawnsSanitizer -> NoColdStartEarlySanitizer
    {
        let mut m = SanitizerMachine::new(StartKind::ColdStart);
        m.take(SanitizerInput::WeightsPublished);
        let _ = drain_sanitizer(&mut m);
        m.take(SanitizerInput::BeginEarlySanitizer);
        let outs = drain_sanitizer(&mut m);
        if m.early_status() != EarlyStatus::None
            || m.child_live()
            || outs.contains(&SanitizerOutput::EarlyStarted)
        {
            fail(
                "NoColdStartEarlySanitizer",
                "cold start spawned an early sanitizer",
            );
        }
    }

    // 2. EarlySanitizerUnpublishedWeights -> EarlySanitizerNeedsPublishedWeights
    {
        let mut m = SanitizerMachine::new(StartKind::EpochTarget {
            early_eligible: true,
            comparison_required: true,
        });
        m.take(SanitizerInput::BeginEarlySanitizer);
        let outs = drain_sanitizer(&mut m);
        if m.early_status() != EarlyStatus::None
            || m.child_live()
            || outs.contains(&SanitizerOutput::EarlyStarted)
        {
            fail(
                "EarlySanitizerNeedsPublishedWeights",
                "early sanitizer started before weights were published",
            );
        }
    }

    // 3. EarlySanitizerPastSettle -> NoEarlySanitizerPastSettle
    {
        let mut m = SanitizerMachine::new(StartKind::EpochTarget {
            early_eligible: true,
            comparison_required: true,
        });
        m.take(SanitizerInput::WeightsPublished);
        let _ = drain_sanitizer(&mut m);
        m.take(SanitizerInput::BeginEarlySanitizer);
        let _ = drain_sanitizer(&mut m);
        m.take(SanitizerInput::BeginSettleWarm);
        let outs = drain_sanitizer(&mut m);
        if m.startup_phase() == StartupPhase::SettledWarm
            || outs.contains(&SanitizerOutput::SettleWarmAllowed)
        {
            fail(
                "NoEarlySanitizerPastSettle",
                "settle_warm began while early sanitizer child was still running",
            );
        }
    }

    // 4. PromoteUnsanitizedTarget -> NoUnsanitizedTargetParked
    {
        let mut m = SanitizerMachine::new(StartKind::EpochTarget {
            early_eligible: true,
            comparison_required: true,
        });
        m.take(SanitizerInput::WeightsPublished);
        let _ = drain_sanitizer(&mut m);
        m.take(SanitizerInput::BeginEarlySanitizer);
        let _ = drain_sanitizer(&mut m);
        m.take(SanitizerInput::FinishEarlySanitizer {
            passed: false,
            published: false,
        });
        let _ = drain_sanitizer(&mut m);
        m.take(SanitizerInput::BeginSettleWarm);
        let _ = drain_sanitizer(&mut m);
        m.take(SanitizerInput::MarkParked);
        let outs = drain_sanitizer(&mut m);
        if m.startup_phase() == StartupPhase::Parked
            || outs.contains(&SanitizerOutput::ParkedAllowed)
        {
            fail(
                "NoUnsanitizedTargetParked",
                "unsanitized epoch target was allowed to enter Parked",
            );
        }
    }

    // 5. ConcurrentSanitizerRuns -> AtMostOneSanitizerRun
    {
        let mut m = SanitizerMachine::new_serving();
        let mut active_children = 0usize;
        m.take(SanitizerInput::BeginRun {
            kind: RunKind::Verify,
            generation: 1,
        });
        if drain_sanitizer(&mut m).contains(&SanitizerOutput::RunStarted {
            kind: RunKind::Verify,
            generation: 1,
        }) {
            active_children += 1;
        }
        m.take(SanitizerInput::BeginRun {
            kind: RunKind::Verify,
            generation: 2,
        });
        if drain_sanitizer(&mut m).contains(&SanitizerOutput::RunStarted {
            kind: RunKind::Verify,
            generation: 2,
        }) {
            active_children += 1;
        }
        if active_children > 1 {
            fail(
                "AtMostOneSanitizerRun",
                "second sanitizer child started while first was still active",
            );
        }
    }

    // 6. SanitizerWhileHeld -> NoSanitizerWhileHeld
    {
        let mut m = SanitizerMachine::new_serving();
        m.take(SanitizerInput::RequestHold);
        let _ = drain_sanitizer(&mut m);
        m.take(SanitizerInput::BeginRun {
            kind: RunKind::Verify,
            generation: 1,
        });
        let outs = drain_sanitizer(&mut m);
        if m.runtime() != RuntimeState::Held
            || m.child_live()
            || outs.contains(&SanitizerOutput::RunStarted {
                kind: RunKind::Verify,
                generation: 1,
            })
        {
            fail(
                "NoSanitizerWhileHeld",
                "sanitizer child started while HoldSanitizer hold was active",
            );
        }
    }

    // 7. LazySkipOnNonZeroDiff -> SoundLazyCalibrationSkip
    {
        let non_zero = ReplayTallySummary {
            rows: 4,
            d_max_zero: false,
            d_mean_zero: false,
            flips: 0,
            poison_tampered_bytes: 0,
            non_finite_rows: 0,
            suite_mismatch: false,
            reordered: false,
        };
        if may_skip_calibration(&non_zero) {
            fail(
                "SoundLazyCalibrationSkip",
                "may_skip_calibration skipped B/2 self-calibration on non-zero JSD diff",
            );
        }
        let reordered = ReplayTallySummary {
            d_max_zero: true,
            d_mean_zero: true,
            reordered: true,
            ..non_zero
        };
        if may_skip_calibration(&reordered) {
            fail(
                "SoundLazyCalibrationSkip",
                "may_skip_calibration skipped B/2 self-calibration on reordered layout",
            );
        }
        let exact_zero = ReplayTallySummary {
            d_max_zero: true,
            d_mean_zero: true,
            reordered: false,
            ..non_zero
        };
        if !may_skip_calibration(&exact_zero) {
            fail(
                "SoundLazyCalibrationSkip",
                "may_skip_calibration refused exact zero match with all hard gates passed",
            );
        }
    }
}

fn main() {
    let work_dir = PathBuf::from(std::env::args().nth(1).expect("work_dir"));
    let filter = std::env::args().nth(2).unwrap_or_else(|| "all".to_owned());
    match filter.as_str() {
        "MC_Generation" => check_generation_scenarios(),
        "MC_Epoch" | "MC_Replicas" => check_epoch_and_replicas_scenarios(),
        "MC_Revisions" => check_revisions_scenarios(&work_dir),
        "MC_Unproven" | "MC_Recovery" => check_unproven_scenarios(),
        "MC_Sanitizer" => check_sanitizer_scenarios(),
        _ => {
            check_generation_scenarios();
            check_epoch_and_replicas_scenarios();
            check_revisions_scenarios(&work_dir);
            check_unproven_scenarios();
            check_sanitizer_scenarios();
        }
    }
}
