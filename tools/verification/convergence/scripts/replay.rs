// The shipped updater (`core/src/updater/`) driven through the inputs of TLC behaviours of
// `Convergence.tla`, each in the model's terms (`Updater.tla`'s `Act` inputs), as
// `tlc_drive.py` derives them. The driver carries out nothing itself: it holds each effect the
// machine gives until the behaviour ends it, and makes the end by consuming the effect
// (`stop.exited(now)`, `claim.refused(reason, now)`, ...), as a backend does; a command that
// did not reach its engine ends by `Command::undelivered`. For every input it writes the
// transition `{"pre", "input", "out", "post"}` in the model's terms, which `tlc_drive.py`
// compares with the behaviour and `steps.py` checks to be a step of `Updater.tla`.
//
// Uses `hlse_core::replay::{JsonValue, ReplayDriver, StepAction, TraceReplay, TraceStep}`.

use std::collections::{BTreeMap, VecDeque};
use std::fs;
use std::io::Write as _;
use std::path::{Path, PathBuf};

use hlse_core::machine::Machine;
use hlse_core::replay::{JsonValue, ReplayDriver, StepAction, TraceReplay, TraceStep};
use hlse_core::updater::{
    Claim, Command, CopySource, EngineCommand, EngineEvent, EngineReport, EpochPlan, EpochRecord,
    EffectId, EpochRecordState, Failure, FailureKind, HoldSanitizer, Input, KeepWeights, Node,
    Output, Program, Publish, Relaunch, Restart, Revoke, Spawn, Stop, UpdateConfig, UpdateForm,
    WorkerId,
    Updater, WHOLE, model,
};

// -------------------------------------------------------------------------------------------
// JSON written in the model's terms (shared via `hlse_core::updater::model`)
// -------------------------------------------------------------------------------------------

fn s(v: &str) -> JsonValue {
    JsonValue::str(v)
}

/// `items` sorted and deduplicated: a set of the model.
fn int_set(items: &[u64]) -> JsonValue {
    JsonValue::int_set(items)
}

fn str_set(items: &[String]) -> JsonValue {
    JsonValue::str_set(items)
}

/// The updater's state `d` of `Updater.tla` (no revision moves in these behaviours).
fn daemon(u: &Updater) -> JsonValue {
    let recs = u
        .epochs()
        .into_iter()
        .map(|(e, r)| {
            (
                e.to_string(),
                JsonValue::obj(vec![
                    ("status", s(r.status.name())),
                    ("mods", s(&r.modules)),
                    ("prev", s(r.previous.as_deref().unwrap_or("none"))),
                    ("gen", JsonValue::uint(r.generation.unwrap_or(0))),
                ]),
            )
        })
        .collect();
    let unavailable: Vec<String> = u.unavailable_marks().keys().cloned().collect();
    JsonValue::obj(vec![
        ("active", JsonValue::Bool(u.is_active())),
        ("u", u.active().map_or(JsonValue::Null, model::active_json)),
        ("asked", int_set(&u.asked())),
        ("ticket", JsonValue::uint(u.next_ticket())),
        ("cont", model::continuation_json(u.continuation())),
        ("retention", model::retention_json(u.retention())),
        ("retirement", model::retirement_json(u.retirement())),
        ("refusals", JsonValue::uint(u.refusals())),
        (
            "ended",
            JsonValue::Arr(
                u.ended_updates()
                    .iter()
                    .map(|(n, st)| JsonValue::Arr(vec![JsonValue::uint(*n), s(st.name())]))
                    .collect(),
            ),
        ),
        ("unavailable", str_set(&unavailable)),
        ("retire", int_set(u.retiring())),
        ("held", model::held_json(u.held())),
        ("recs", JsonValue::Obj(recs)),
        ("trial", JsonValue::Bool(u.trial_observing())),
        ("cur", JsonValue::uint(0)),
        ("revs", JsonValue::Obj(Vec::new())),
    ])
}

// -------------------------------------------------------------------------------------------
// The effects the machine gave, held until the behaviour ends them
// -------------------------------------------------------------------------------------------

enum Held {
    Copy(CopySource),
    Spawn(Spawn),
    Stop(Stop),
    Claim(Claim),
    Publish(Publish),
    Keep(KeepWeights),
    Relaunch(Relaunch),
    Revoke(Revoke),
    Program(Program),
    Restart(Restart),
    HoldSanitizer(HoldSanitizer),
}

#[derive(Default)]
struct Backend {
    held: BTreeMap<EffectId, Held>,
    /// Each engine's commands, in the order given, until it takes them.
    commands: BTreeMap<u64, VecDeque<Command>>,
    /// The commands that did not reach their engine, until the updater takes their end.
    undelivered: BTreeMap<u64, VecDeque<Command>>,
}

impl Backend {
    /// Takes every output `u` gave, in order, holding each effect; returns `out` in the model's
    /// terms.
    fn collect(&mut self, u: &mut Updater) -> Vec<JsonValue> {
        let mut out = Vec::new();
        while let Some(o) = u.next() {
            if let Some(entry) = model::output_json(&o, true) {
                out.push(entry);
            }
            match o {
                Output::CopySource(c) => {
                    self.held.insert(c.ticket(), Held::Copy(c));
                }
                Output::Spawn(sp) => {
                    self.held.insert(sp.ticket(), Held::Spawn(sp));
                }
                Output::Command(c) => {
                    self.commands.entry(c.launch()).or_default().push_back(c);
                }
                Output::Stop(st) => {
                    self.held.insert(st.ticket(), Held::Stop(st));
                }
                Output::Claim(c) => {
                    self.held.insert(c.ticket(), Held::Claim(c));
                }
                Output::Publish(p) => {
                    self.held.insert(p.ticket(), Held::Publish(p));
                }
                Output::KeepWeights(k) => {
                    self.held.insert(k.ticket(), Held::Keep(k));
                }
                Output::Relaunch(r) => {
                    self.held.insert(r.ticket(), Held::Relaunch(r));
                }
                Output::Revoke(r) => {
                    self.held.insert(r.ticket(), Held::Revoke(r));
                }
                Output::Program(p) => {
                    self.held.insert(p.ticket(), Held::Program(p));
                }
                Output::Restart(r) => {
                    self.held.insert(r.ticket(), Held::Restart(r));
                }
                Output::HoldSanitizer(h) => {
                    self.held.insert(h.ticket(), Held::HoldSanitizer(h));
                }
                _ => {}
            }
        }
        out
    }

    /// The end the behaviour states (`done`: ticket, effect, outcome), made by consuming the
    /// effect it ends.
    fn end(&mut self, v: &JsonValue, now: u64, ctx: &str) -> Input {
        let ticket = v.get("ticket").as_u64();
        let effect = v.get("effect");
        let outcome = v.get("outcome");
        let k = outcome.get("k").as_str();
        let reason = || format!("the behaviour ends it as {k}");
        if effect.get("k").as_str() == "command" {
            let launch = effect.get("launch").as_u64();
            let c = self
                .undelivered
                .get_mut(&launch)
                .and_then(VecDeque::pop_front)
                .unwrap_or_else(|| panic!("{ctx}: no undelivered command to launch {launch}"));
            return c.undelivered(reason(), now);
        }
        let held = self
            .held
            .remove(&ticket)
            .unwrap_or_else(|| panic!("{ctx}: the behaviour ends ticket {ticket}, which the updater did not give"));
        match (held, k) {
            (Held::Copy(c), "done") => c.copied(now),
            (Held::Copy(c), _) => c.failed(reason(), now),
            (Held::Spawn(sp), "done") => sp.started(now),
            (Held::Spawn(sp), "unknown") => sp.lost(reason(), now),
            (Held::Spawn(sp), _) => sp.refused(reason(), now),
            (Held::Stop(st), "done") => st.exited(now),
            (Held::Stop(st), _) => st.unknown(reason(), now),
            (Held::Claim(c), "done") => c.claimed(now),
            (Held::Claim(c), _) => c.refused(reason(), now),
            (Held::Publish(p), "done") => p.published(now),
            (Held::Publish(p), _) => p.failed(reason(), now),
            (Held::Keep(kw), "kept") => kw.kept(0, String::new(), now),
            (Held::Keep(kw), _) => kw.failed(reason(), now),
            (Held::Relaunch(r), "started") => r.started(outcome.get("launch").as_u64(), now),
            // A start that failed while targets still serve the engine's replica names them.
            (Held::Relaunch(r), _) => {
                let beside: Vec<u64> = outcome
                    .get("beside")
                    .as_arr()
                    .iter()
                    .map(JsonValue::as_u64)
                    .collect();
                if beside.is_empty() {
                    r.failed(reason(), now)
                } else {
                    r.failed_beside(reason(), beside, now)
                }
            }
            (Held::Revoke(r), "done") => r.revoked(now),
            (Held::Revoke(r), _) => r.failed(reason(), now),
            (Held::Program(p), "done") => p.swapped(now),
            (Held::Program(p), "declined") => p.declined(now),
            (Held::Program(p), _) => p.failed(reason(), now),
            (Held::Restart(r), "started") => r.started(outcome.get("launch").as_u64(), now),
            (Held::Restart(r), _) => r.failed(reason(), now),
            (Held::HoldSanitizer(h), "done") => h.done(now),
            (Held::HoldSanitizer(h), _) => h.failed(reason(), now),
        }
    }
}

// -------------------------------------------------------------------------------------------
// The model's inputs as the machine's
// -------------------------------------------------------------------------------------------

fn parse_scope(v: &JsonValue) -> WorkerId {
    let (group, rank) = v.as_str().rsplit_once('/').expect("scope group/rank");
    WorkerId {
        group: group.to_owned(),
        rank: rank.parse().expect("scope rank"),
    }
}

fn parse_node(v: &JsonValue) -> Node {
    let scopes: Vec<WorkerId> = v.get("scopes").as_arr().iter().map(parse_scope).collect();
    let rank = scopes.first().map_or(0, |x| x.rank);
    Node::new(
        v.get("host").as_str().to_owned(),
        rank,
        v.get("launch").as_u64(),
        v.get("head").as_u64(),
        scopes,
        v.get("layout").as_str().to_owned(),
        v.get("epoch").as_u64(),
    )
}

fn apply_spec(v: &JsonValue) -> UpdateConfig {
    let tmods = v.get("tmods").as_str().to_owned();
    let form = match v.get("form").as_str() {
        "generation" => UpdateForm::Generation,
        "program" => UpdateForm::Program {
            standbys: v
                .get("standbys")
                .as_arr()
                .iter()
                .map(|x| (x.get("host").as_str().to_owned(), x.get("launch").as_u64()))
                .collect(),
        },
        "recovery" => UpdateForm::Recovery {
            epoch: v.get("te").as_u64(),
            replicas: v
                .get("replicas")
                .as_arr()
                .iter()
                .map(|x| (x.get("replica").as_u64(), x.get("host").as_str().to_owned()))
                .collect(),
            hosts: v.get("rhosts").as_arr().iter().map(|h| h.as_str().to_owned()).collect(),
        },
        "epoch" => UpdateForm::Epoch(Box::new(EpochPlan {
            epoch: v.get("te").as_u64(),
            modules: tmods.clone(),
            launches: v.get("launches").as_arr().iter().map(parse_node).collect(),
            recompute: v.get("recompute").as_bool(),
            complete: v.get("complete").as_bool(),
            // A plan that states no share gives the targets every new request.
            share: v.try_get("share").map_or(WHOLE, |share| share.as_u64() as u32),
            // A plan that states no relaunch rolls the update back on a lost target.
            relaunch: v.try_get("relaunch").is_some_and(|relaunch| relaunch.as_bool()),
            target_layouts: v.get("tlayouts").as_arr().iter().map(|x| x.as_str().to_owned()).collect(),
            bystanders: v.get("bystanders").as_arr().iter().map(parse_node).collect(),
        })),
        other => panic!("unknown form {other:?}"),
    };
    UpdateConfig {
        number: v.get("n").as_u64(),
        digest: v.get("digest").as_str().to_owned(),
        serving_epoch: v.get("se").as_u64(),
        group: "engine".to_owned(),
        target_modules: tmods,
        has_package_source: v.get("source").as_bool(),
        nodes: v.get("nodes").as_arr().iter().map(parse_node).collect(),
        trial_ns: 3_600_000_000_000,
        form,
    }
}

/// The update a report names (`n`), or 0 when the report carries no generation update tag.
fn tag(r: &JsonValue) -> u64 {
    r.try_get("n").map_or(0, JsonValue::as_u64)
}

fn parse_event(v: &JsonValue) -> EngineEvent {
    let host = v.get("host").as_str().to_owned();
    let launch = v.get("launch").as_u64();
    match v.get("k").as_str() {
        "hello" => EngineEvent::Hello {
            host,
            launch,
            build: v.get("build").as_str().to_owned(),
        },
        "exit" => EngineEvent::Exit {
            host,
            launch,
            status: "exited".to_owned(),
            reason: String::new(),
        },
        "report" => {
            let r = v.get("r");
            let report = match r.get("k").as_str() {
                "prepared" => EngineReport::Prepared {
                    generation: r.get("g").as_u64(),
                    uncompared: Vec::new(),
                    update: tag(r),
                },
                "prepare_failed" => EngineReport::PrepareFailed {
                    reason: "prepare failed".to_owned(),
                    update: tag(r),
                },
                "switched" => EngineReport::Switched {
                    generation: r.get("g").as_u64(),
                    update: tag(r),
                },
                "rolled_back" => EngineReport::RolledBack {
                    reason: "rolled back".to_owned(),
                    update: tag(r),
                },
                "parked" => EngineReport::Parked {
                    generation: r.get("g").as_u64(),
                    shares_regions: match r.get("shares").as_str() {
                        "yes" => Some(true),
                        "no" => Some(false),
                        _ => None,
                    },
                },
                "serving" => EngineReport::Serving {
                    generation: r.get("g").as_u64(),
                },
                "drained" => EngineReport::Drained {
                    epoch: r.get("epoch").as_u64(),
                },
                "drain_failed" => EngineReport::DrainFailed {
                    epoch: r.get("epoch").as_u64(),
                    reason: "drain failed".to_owned(),
                },
                "shrunk" => EngineReport::Shrunk {
                    host: r.get("host").as_str().to_owned(),
                },
                "handed_back" => EngineReport::HandedBack,
                "fault" => EngineReport::Fault(Failure::new(FailureKind::Fault, "fault".to_owned())),
                "incorrect" => EngineReport::Fault(Failure::new(
                    FailureKind::Incorrect,
                    "incorrect".to_owned(),
                )),
                other => panic!("unknown report {other:?}"),
            };
            EngineEvent::Report { host, launch, report }
        }
        other => panic!("unknown event {other:?}"),
    }
}

/// The machine's input for the model's input `v` (a `done` made by consuming its effect).
fn input_of(v: &JsonValue, backend: &mut Backend, number: u64, now: u64, ctx: &str) -> Input {
    match v.get("k").as_str() {
        "apply" => Input::Apply {
            spec: apply_spec(v),
            now_ns: now,
        },
        "advance" => Input::Events {
            events: v.get("events").as_arr().iter().map(parse_event).collect(),
            now_ns: now,
        },
        "commit" => Input::Commit { now_ns: now },
        "rollback" => Input::Rollback {
            failure: Failure::new(FailureKind::Decision, "the operator".to_owned()),
            now_ns: now,
        },
        "threshold" => Input::ThresholdFailed {
            update: number,
            failure: Failure::new(FailureKind::Threshold, "a threshold".to_owned()),
            now_ns: now,
        },
        "begin_trial" => Input::BeginTrial,
        "steer" => Input::Steer {
            recompute: v.get("recompute").as_bool(),
            share: v.get("share").as_u64() as u32,
            now_ns: now,
        },
        "done" => backend.end(v, now, ctx),
        "retain" => Input::Retain {
            engines: v
                .get("engines")
                .as_arr()
                .iter()
                .map(|l| ("engine".to_owned(), l.as_u64()))
                .collect(),
            ended: v.get("reaped").as_arr().iter().map(JsonValue::as_u64).collect(),
            epochs: v.get("epochs").as_arr().iter().map(JsonValue::as_u64).collect(),
            hosts: v.get("hosts").as_arr().iter().map(|h| h.as_str().to_owned()).collect(),
        },
        "retire" => Input::Retire {
            nodes: v.get("nodes").as_arr().iter().map(parse_node).collect(),
            hosts: v.get("hosts").as_arr().iter().map(|h| h.as_str().to_owned()).collect(),
        },
        "promote" => Input::PromoteStandby {
            host: v.get("host").as_str().to_owned(),
            group: "engine".to_owned(),
            rank: 0,
            launch: v.get("launch").as_u64(),
            program: v.get("program").as_bool(),
        },
        other => panic!("{ctx}: unknown input {other:?}"),
    }
}

struct ConvergenceTraceState {
    updater: Updater,
    backend: Backend,
    now: u64,
}

struct ConvergenceReplay {
    file: fs::File,
    inputs: usize,
}

impl TraceReplay for ConvergenceReplay {
    type State = ConvergenceTraceState;

    fn trace_steps<'a>(&self, trace: &'a JsonValue) -> &'a [JsonValue] {
        trace.get("steps").as_arr()
    }

    fn has_init_step(&self) -> bool {
        false
    }

    fn begin_trace(
        &mut self,
        _root: &JsonValue,
        trace: &JsonValue,
        _steps: &[JsonValue],
        _trace_index: usize,
        _init_ctx: &str,
    ) -> Self::State {
        let mut u = Updater::new();
        let records: Vec<(u64, EpochRecord)> = trace
            .get("recs")
            .as_arr()
            .iter()
            .map(|r| {
                let prev = r.get("prev").as_str();
                (
                    r.get("epoch").as_u64(),
                    EpochRecord {
                        status: match r.get("status").as_str() {
                            "preparing" => EpochRecordState::Preparing,
                            "serving" => EpochRecordState::Serving,
                            "trial" => EpochRecordState::Trial,
                            _ => EpochRecordState::Released,
                        },
                        modules: r.get("mods").as_str().to_owned(),
                        previous: (prev != "none").then(|| prev.to_owned()),
                        generation: Some(r.get("gen").as_u64()).filter(|g| *g != 0),
                    },
                )
            })
            .collect();
        u.take(Input::Adopt {
            records,
            unavailable: Vec::new(),
            retire: Vec::new(),
            held: Vec::new(),
        });
        while u.next().is_some() {}
        ConvergenceTraceState {
            updater: u,
            backend: Backend::default(),
            now: 1_000,
        }
    }

    fn step(&mut self, state: &mut Self::State, step: &TraceStep<'_>) -> StepAction {
        let ctx = format!("{} trace#{} step#{}", step.config, step.trace_index, step.step_index);
        state.now += 1_000;
        let u = &mut state.updater;
        let backend = &mut state.backend;
        match step.action {
            // An engine took the command at the head of its queue.
            "receive" => {
                let launch = step.step.get("launch").as_u64();
                backend.commands.get_mut(&launch).and_then(VecDeque::pop_front);
            }
            // The command at the head of an engine's queue did not reach it.
            "undeliver" => {
                let launch = step.step.get("launch").as_u64();
                let c = backend
                    .commands
                    .get_mut(&launch)
                    .and_then(VecDeque::pop_front)
                    .unwrap_or_else(|| panic!("{ctx}: no command queued at launch {launch}"));
                backend.undelivered.entry(launch).or_default().push_back(c);
            }
            "input" => {
                let v = step.step.get("input");
                let pre = daemon(u);
                let number = u.in_flight().map_or(0, |(n, _)| n);
                let input = input_of(v, backend, number, state.now, &ctx);
                u.take(input);
                let out = backend.collect(u);
                u.check().unwrap_or_else(|e| panic!("{ctx}: Updater::check: {e}"));
                let post = daemon(u);
                writeln!(
                    self.file,
                    "{{\"trace\":{},\"step\":{},\"pre\":{},\"input\":{},\"out\":{},\"post\":{}}}",
                    step.trace_index,
                    step.step.get("index").as_u64(),
                    pre.to_json(),
                    v.to_json(),
                    JsonValue::Arr(out).to_json(),
                    post.to_json(),
                )
                .expect("a transition is written");
                self.inputs += 1;
            }
            other => panic!("{ctx}: unknown step {other:?}"),
        }
        StepAction::Continue
    }
}

/// Replays each behaviour of `root` (`{"traces": [{"recs", "steps"}]}`), writing its
/// transitions to `export`.
fn run_convergence(root: &JsonValue, export: &Path) {
    let file = fs::File::create(export).expect("the transitions' file");
    let mut driver = ReplayDriver::new(ConvergenceReplay { file, inputs: 0 });
    let report = driver.run(root);
    let inputs = driver.into_inner().inputs;
    eprintln!("{}: {inputs} inputs replayed", report.config);
}
