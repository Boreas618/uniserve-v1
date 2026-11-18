//! The updater driven through every sequence of inputs of small deployments, each transition
//! recorded in the terms of the convergence model (`tools/verification/convergence`), which
//! `scripts/steps.py` there checks to be a step of `Updater.tla`.
//!
//! Each configuration is one update over fake engines and nodes (`testkit::process`): its
//! serving engines, its targets and the nodes' answers. From the update's apply, every input of
//! the configuration's alphabet (one event of one engine in a wake, the operator's commit and
//! rollback, the trial's beginning and a threshold crossed, a relaunch, an answer to an ask for
//! room) is applied to every state reached, breadth first, until no new state is reached or the
//! depth bound is. A state is the updater's state in the model's terms. Every input sequence is
//! replayed on a fresh deployment, since the updater cannot be copied.
//!
//! With `CONVERGENCE_TRANSITIONS` naming a directory, each configuration's transitions are
//! written there, one JSON line `{"pre", "input", "out", "post"}` each, as `<configuration>.jsonl`.

use std::sync::Arc;
use std::time::Duration;

use proto::admin::{EpochState, Failure, FailureKind, PreviousEpoch, RollbackConfig};
use proto::process::{self, report};
use serde_json::Value;
use testkit::process::Refusals;

use crate::config::{Config, UpdateConfig};
use crate::epoch::{Epoch, EpochRecord, Epochs, PackageRevision};
use crate::supervision::processes::Processes;
use crate::test_support::Engines;
use crate::updates::trace::Trace;
use crate::updates::trial::Trial;
use crate::updates::update::{EpochSwitch, Node, RoomWanted, Update};
use crate::updates::Updater;

const SERVING: u64 = 1;
const TARGET: u64 = 2;
const HOST: &str = "rank-0";
const OTHER: &str = "rank-1";
const BUILD: &str = "2.0.0+target";
const OTHER_BUILD: &str = "2.0.0+other";
/// A trial no input reaches the end of: only a decision ends it.
const LONG: Duration = Duration::from_secs(3600);

/// One engine of a configuration: its node, launch generation, first group rank, world's
/// scheduler node and epoch.
#[derive(Clone, Copy)]
struct Engine {
    host: &'static str,
    launch: u64,
    rank: u32,
    head: u64,
    epoch: u64,
}

/// One small deployment and its update.
struct Configuration {
    name: &'static str,
    form: Form,
    /// The serving engines the update moves.
    serving: Vec<Engine>,
    /// The serving engines of the replicas the update leaves as they are.
    bystanders: Vec<Engine>,
    /// The epoch form's targets; their layout is the serving engines' unless `across`.
    targets: Vec<Engine>,
    across: bool,
    keeps: PreviousEpoch,
    /// What the nodes refuse.
    refusals: Refusals,
    /// The launch generation the owner of a previous-epoch engine starts it again at.
    relaunch: Option<(u64, u64)>,
    /// Epochs an earlier update dropped, which the update's first claim retires.
    retire: Vec<u64>,
    /// How many inputs a sequence holds at most.
    depth: usize,
    /// Whether the nodes' refusal of claims changes between inputs.
    toggles_claims: bool,
}

#[derive(Clone, Copy, PartialEq)]
enum Form {
    Generation,
    Epoch,
}

/// One input of the alphabet.
#[derive(Clone, Debug)]
enum Input {
    Report(u64, process::report::Kind),
    Hello(u64, &'static str),
    Exit(u64),
    Commit,
    Rollback,
    BeginTrial,
    Threshold,
    Relaunched(u64, u64),
    RoomMade(u64, bool),
    /// The nodes refuse every claim from now on, or none: no input of the updater.
    RefuseClaims(bool),
}

fn configurations() -> Vec<Configuration> {
    let engine = |host, launch, rank, epoch| Engine {
        host,
        launch,
        rank,
        head: launch,
        epoch,
    };
    let epoch = |name, keeps| Configuration {
        name,
        form: Form::Epoch,
        serving: vec![engine(HOST, 4, 0, SERVING)],
        bystanders: Vec::new(),
        targets: vec![engine(HOST, 9, 0, TARGET)],
        across: false,
        keeps,
        refusals: Refusals::default(),
        relaunch: None,
        retire: Vec::new(),
        depth: 9,
        toggles_claims: false,
    };
    vec![
        Configuration {
            name: "generation",
            form: Form::Generation,
            serving: vec![engine(HOST, 4, 0, SERVING), engine(OTHER, 5, 1, SERVING)],
            bystanders: Vec::new(),
            targets: Vec::new(),
            across: false,
            keeps: PreviousEpoch::Parked,
            refusals: Refusals::default(),
            relaunch: None,
            retire: Vec::new(),
            depth: 9,
            toggles_claims: false,
        },
        epoch("epoch", PreviousEpoch::Parked),
        Configuration {
            relaunch: Some((4, 20)),
            ..epoch("epoch-weights", PreviousEpoch::Weights)
        },
        Configuration {
            targets: vec![
                engine(HOST, 9, 0, TARGET),
                Engine {
                    head: 9,
                    ..engine(OTHER, 10, 1, TARGET)
                },
            ],
            across: true,
            depth: 8,
            ..epoch("epoch-hosts", PreviousEpoch::Parked)
        },
        Configuration {
            bystanders: vec![engine(HOST, 5, 1, SERVING)],
            ..epoch("epoch-replicas", PreviousEpoch::Weights)
        },
        Configuration {
            retire: vec![3],
            toggles_claims: true,
            depth: 8,
            ..epoch("epoch-claims", PreviousEpoch::Weights)
        },
        Configuration {
            refusals: Refusals {
                spawn: Some("no such engine package".to_owned()),
                ..Refusals::default()
            },
            depth: 4,
            ..epoch("epoch-refused-spawn", PreviousEpoch::Parked)
        },
    ]
}

/// A deployment of `configuration` whose update was applied, recording into a memory trace.
struct Deployment {
    updater: Updater,
    engines: Engines,
    trace: Arc<Trace>,
}

fn scopes(rank: u32) -> Vec<process::Scope> {
    vec![process::Scope {
        group: "model".to_owned(),
        rank,
    }]
}

impl Deployment {
    fn new(configuration: &Configuration) -> Self {
        let epochs = Arc::new(Epochs::default());
        let (mut engines, link) = Engines::link(configuration.refusals.clone());
        for engine in configuration.serving.iter().chain(&configuration.bystanders) {
            engines.serve(engine.launch);
        }
        let processes = Processes::new(
            Arc::clone(&epochs),
            "deployment".to_owned(),
            link,
            crate::test_support::recorder(),
        );
        let updater = Updater::new(Arc::clone(&epochs), processes);
        updater.seed_retire(&configuration.retire);
        let trace = Trace::memory();

        // Both epochs pin a kernel package, so that the records the trace states hold kernels.
        let mut serving = Epoch::of(Config::default()).expect("the configuration resolves");
        serving.modules.kernels.insert(
            crate::epoch::KernelKey::all("rms_norm"),
            PackageRevision {
                backend: "base".to_owned(),
                revision: 1,
                arguments: toml::Table::new(),
            },
        );
        let recorded = epochs.record(
            SERVING,
            EpochRecord {
                config: serving.engine.clone(),
                kernels: serving.modules.kernels.clone(),
                policy: serving.modules.policy.clone(),
                processing: serving.modules.processing.clone(),
                previous: None,
                status: EpochState::Serving,
                generation: Some(1),
            },
        );
        let mut target = serving.clone();
        target.modules.policy = PackageRevision {
            revision: serving.modules.policy.revision + 1,
            ..serving.modules.policy.clone()
        };
        let layout = target.engine.layout();
        let node = |engine: &Engine| {
            Node::new(
                engine.host.to_owned(),
                engine.rank,
                engine.launch,
                engine.head,
                scopes(engine.rank),
                layout.clone(),
                engine.epoch,
            )
        };
        let nodes: Vec<Node> = configuration.serving.iter().map(node).collect();
        let update = match configuration.form {
            Form::Generation => Update::generation(
                1,
                target,
                Arc::clone(&epochs),
                recorded,
                "engine".to_owned(),
                nodes,
                LONG,
            ),
            Form::Epoch => {
                let mut record = epochs.get(SERVING).expect("the serving record");
                record.generation = None;
                record.kernels = target.modules.kernels.clone();
                record.policy = target.modules.policy.clone();
                let mut target_config = target.engine.clone();
                if configuration.across {
                    target_config.max_running_requests = target_config
                        .max_running_requests
                        .checked_add(1)
                        .expect("a slot count below the maximum");
                }
                let launches: Vec<(proto::config::EngineArgs, Vec<u64>)> = configuration
                    .targets
                    .iter()
                    .map(|engine| {
                        let mut args = proto::config::EngineArgs::new(
                            target_config.clone(),
                            target.modules.clone(),
                        );
                        args.epoch = engine.epoch;
                        args.host = engine.host.to_owned();
                        args.rank = engine.rank;
                        args.engine = engine.launch;
                        args.predecessor =
                            Some(proto::request::wire::Predecessor { epoch: SERVING });
                        if engine.head != engine.launch {
                            args.world = Some(proto::config::World {
                                scheduler: engine.head,
                                channel: String::new(),
                                store: String::new(),
                                peers: 0,
                                inherited: None,
                            });
                        }
                        (args, Vec::new())
                    })
                    .collect();
                let target_layouts = launches
                    .iter()
                    .map(|(args, _)| args.engine_config.layout())
                    .collect();
                let switch = EpochSwitch {
                    epoch: TARGET,
                    record,
                    launches,
                    keeps: configuration.keeps,
                    recompute: false,
                    drain: Duration::from_secs_f64(UpdateConfig::default().drain_s),
                    complete: false,
                    target_layouts,
                    retire: Vec::new(),
                    bystanders: configuration.bystanders.iter().map(node).collect(),
                };
                Update::epoch(
                    1,
                    target,
                    Arc::clone(&epochs),
                    recorded,
                    "engine".to_owned(),
                    nodes,
                    switch,
                    LONG,
                )
            }
        };
        let deployment = Self {
            updater,
            engines,
            trace,
        };
        deployment.updater.trace_to(Arc::clone(&deployment.trace));
        deployment
            .updater
            .apply(update)
            .expect("no update is in flight");
        deployment
    }

    /// Acts on `input` as the engines, the nodes or the operator would.
    fn act(&mut self, configuration: &Configuration, input: &Input) {
        let host_of = |launch: u64| {
            configuration
                .serving
                .iter()
                .chain(&configuration.targets)
                .chain(&configuration.bystanders)
                .find(|engine| engine.launch == launch)
                .map_or(HOST, |engine| engine.host)
        };
        match input {
            Input::Report(launch, kind) => {
                self.engines.report(
                    *launch,
                    process::Report {
                        kind: Some(kind.clone()),
                    },
                );
                self.updater.advance();
            }
            Input::Hello(launch, build) => {
                self.engines.greet(*launch, build);
                self.updater.advance();
            }
            Input::Exit(launch) => {
                self.engines.exit(host_of(*launch), *launch, "signal: 9");
                self.updater.advance();
            }
            Input::Commit => {
                self.updater.commit();
            }
            Input::Rollback => {
                self.updater
                    .rollback(Failure::new(FailureKind::Decision, "the operator".to_owned()));
            }
            Input::BeginTrial => {
                let thresholds = RollbackConfig {
                    failure_rate: Some(0.25),
                    ..Default::default()
                };
                self.updater
                    .begin_trial(|_| Trial::begin(thresholds, Vec::new(), (0, 0)));
            }
            Input::Threshold => {
                self.updater.read_trial(1, (10, 10));
            }
            Input::Relaunched(previous, launch) => {
                self.engines.started(host_of(*previous), *launch);
                self.updater.relaunched(*previous, *launch);
            }
            Input::RefuseClaims(refuse) => {
                self.engines.refuse(Refusals {
                    claim: refuse.then(|| "the Storage Server is restarting".to_owned()),
                    ..configuration.refusals.clone()
                });
            }
            Input::RoomMade(launch, ok) => {
                let wanted = RoomWanted {
                    update: 1,
                    host: host_of(*launch).to_owned(),
                    launch: *launch,
                    id: 1,
                    devices: Vec::new(),
                };
                let made = if *ok {
                    Ok(())
                } else {
                    Err("the serving engines hold the memory".to_owned())
                };
                self.updater.room_made(&wanted, made);
            }
        }
    }
}

/// The inputs of `configuration`: what each of its engines may report, the operator's
/// decisions, and the relaunch and the answers to an ask for room it may see.
fn alphabet(configuration: &Configuration) -> Vec<Input> {
    use report::Kind;

    let fault = || {
        Kind::Fault(process::Fault {
            kind: process::FaultKind::Device.into(),
            reason: "an illegal memory access".to_owned(),
            device: None,
        })
    };
    let mut inputs = Vec::new();
    for engine in &configuration.serving {
        let launch = engine.launch;
        inputs.push(Input::Report(launch, fault()));
        inputs.push(Input::Exit(launch));
        match configuration.form {
            Form::Generation => {
                for kind in [
                    Kind::Prepared(process::Prepared {
                        generation: 2,
                        uncompared: Vec::new(),
                    }),
                    Kind::PrepareFailed(process::PrepareFailed {
                        reason: "a kernel did not build".to_owned(),
                    }),
                    Kind::Switched(process::Switched { generation: 2 }),
                    Kind::RolledBack(process::RolledBack {
                        reason: "a capture failed".to_owned(),
                    }),
                ] {
                    inputs.push(Input::Report(launch, kind));
                }
            }
            Form::Epoch => {
                for kind in [
                    Kind::Drained(process::Drained {
                        epoch: engine.epoch,
                    }),
                    Kind::Serving(process::Serving {
                        generation: 1,
                        ..Default::default()
                    }),
                    Kind::Shrunk(process::Shrunk {
                        host: engine.host.to_owned(),
                        ..Default::default()
                    }),
                ] {
                    inputs.push(Input::Report(launch, kind));
                }
            }
        }
    }
    for engine in &configuration.targets {
        let launch = engine.launch;
        inputs.push(Input::Hello(launch, BUILD));
        inputs.push(Input::Hello(launch, OTHER_BUILD));
        for shares in [None, Some(true), Some(false)] {
            inputs.push(Input::Report(
                launch,
                report::Kind::Parked(process::Parked {
                    generation: 2,
                    shares_regions: shares,
                    ..Default::default()
                }),
            ));
        }
        for generation in [2, 3] {
            inputs.push(Input::Report(
                launch,
                report::Kind::Serving(process::Serving {
                    generation,
                    ..Default::default()
                }),
            ));
        }
        inputs.push(Input::Report(
            launch,
            report::Kind::Drained(process::Drained {
                epoch: engine.epoch,
            }),
        ));
        inputs.push(Input::Report(
            launch,
            report::Kind::Shrunk(process::Shrunk {
                host: engine.host.to_owned(),
                ..Default::default()
            }),
        ));
        inputs.push(Input::Report(
            launch,
            report::Kind::RoomWanted(process::RoomWanted {
                id: 1,
                devices: Vec::new(),
            }),
        ));
        inputs.push(Input::Report(launch, fault()));
        inputs.push(Input::Exit(launch));
        inputs.push(Input::RoomMade(launch, true));
        inputs.push(Input::RoomMade(launch, false));
    }
    inputs.extend([
        Input::Commit,
        Input::Rollback,
        Input::BeginTrial,
        Input::Threshold,
    ]);
    if let Some((previous, launch)) = configuration.relaunch {
        inputs.push(Input::Relaunched(previous, launch));
    }
    if configuration.toggles_claims {
        inputs.push(Input::RefuseClaims(true));
        inputs.push(Input::RefuseClaims(false));
    }
    inputs
}

/// The daemon state a record states, or the one before it when it states none.
fn daemon_of(record: &Value) -> Option<Value> {
    record.get("daemon").cloned()
}

/// One input applied after the input sequence `path`: the transition it makes, or `None` for
/// an input that is no updater's (the nodes' refusal changing), with the state reached and
/// whether the nodes refuse claims there.
fn step(
    configuration: &Configuration,
    alphabet: &[Input],
    path: &[usize],
    input: usize,
    (pre, refusing): (&Value, bool),
) -> (Option<Value>, Value, bool) {
    let mut deployment = Deployment::new(configuration);
    for step in path {
        deployment.act(configuration, &alphabet[*step]);
    }
    let before = deployment.trace.records().len();
    let input = &alphabet[input];
    deployment.act(configuration, input);
    let records = deployment.trace.records();
    let (recorded, out, post) = match records.get(before..) {
        Some([.., last]) => (
            last["input"].clone(),
            last["out"].clone(),
            daemon_of(last).expect("an updater's record states its state"),
        ),
        // The updater acted on nothing and recorded nothing: a step that changes nothing.
        _ => (stutter_input(input), serde_json::json!([]), pre.clone()),
    };
    match input {
        Input::RefuseClaims(refuse) => (None, post, *refuse),
        _ => (
            Some(serde_json::json!({"pre": pre, "input": recorded, "out": out, "post": post})),
            post,
            refusing,
        ),
    }
}

/// Enumerates `configuration` breadth first, level by level, the inputs of a level spread over
/// threads, and hands every transition to `write`; returns the states and transitions reached.
fn enumerate(configuration: &Configuration, write: &mut dyn FnMut(&Value)) -> (usize, usize) {
    let alphabet = alphabet(configuration);
    let start = Deployment::new(configuration);
    let records = start.trace.records();
    let initial = records
        .iter()
        .rev()
        .find_map(daemon_of)
        .expect("the apply is recorded");
    // The transition of the apply itself, from the state the trace opened with.
    let opened = daemon_of(&records[0]).expect("the trace opens with the updater's state");
    let last = &records[records.len() - 1];
    write(&serde_json::json!({
        "pre": opened, "input": last["input"], "out": last["out"], "post": initial,
    }));
    let mut transitions = 1;

    // A state is the updater's, with whether the nodes refuse claims, which no updater state
    // records.
    let mut seen: std::collections::BTreeSet<(String, bool)> =
        std::collections::BTreeSet::from([(initial.to_string(), false)]);
    let mut level: Vec<(Vec<usize>, Value, bool)> = vec![(Vec::new(), initial, false)];
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get().min(12));
    for _ in 0..configuration.depth {
        let work: Vec<(usize, usize)> = (0..level.len())
            .flat_map(|state| (0..alphabet.len()).map(move |input| (state, input)))
            .collect();
        let chunk = work.len().div_ceil(threads).max(1);
        let reached: Vec<(usize, usize, Option<Value>, Value, bool)> = std::thread::scope(|scope| {
            let handles: Vec<_> = work
                .chunks(chunk)
                .map(|part| {
                    let (level, alphabet) = (&level, &alphabet);
                    scope.spawn(move || {
                        part.iter()
                            .map(|&(state, input)| {
                                let (path, pre, refusing) = &level[state];
                                let (transition, post, refusing) =
                                    step(configuration, alphabet, path, input, (pre, *refusing));
                                (state, input, transition, post, refusing)
                            })
                            .collect::<Vec<_>>()
                    })
                })
                .collect();
            handles
                .into_iter()
                .flat_map(|handle| handle.join().expect("an enumeration thread"))
                .collect()
        });
        let mut next = Vec::new();
        for (state, input, transition, post, refusing) in reached {
            if let Some(transition) = transition {
                write(&transition);
                transitions += 1;
            }
            if seen.insert((post.to_string(), refusing)) {
                let mut path = level[state].0.clone();
                path.push(input);
                next.push((path, post, refusing));
            }
        }
        if next.is_empty() {
            break;
        }
        level = next;
    }
    (seen.len(), transitions)
}

/// The model's input for an input the updater recorded nothing for.
fn stutter_input(input: &Input) -> Value {
    match input {
        Input::Commit => serde_json::json!({"k": "commit"}),
        Input::Rollback => serde_json::json!({"k": "rollback"}),
        Input::BeginTrial => serde_json::json!({"k": "begin_trial"}),
        Input::Threshold => serde_json::json!({"k": "threshold"}),
        _ => serde_json::json!({"k": "advance", "events": []}),
    }
}

/// Enumerates the configuration named `name`: every transition states its input and a state
/// of the update's two ends is reached; with `CONVERGENCE_TRANSITIONS` the transitions are
/// written to `<directory>/<name>.jsonl`.
fn enumerate_named(name: &str) {
    use std::io::Write as _;

    let configuration = configurations()
        .into_iter()
        .find(|configuration| configuration.name == name)
        .expect("a configuration of that name");
    let mut file = std::env::var_os("CONVERGENCE_TRANSITIONS").map(|directory| {
        let directory = std::path::PathBuf::from(directory);
        std::fs::create_dir_all(&directory).expect("the transitions' directory");
        std::io::BufWriter::new(
            std::fs::File::create(directory.join(format!("{name}.jsonl")))
                .expect("the transitions' file"),
        )
    });
    let mut ends = std::collections::BTreeSet::new();
    let mut write = |transition: &Value| {
        assert!(
            transition["input"]["k"].is_string(),
            "{name}: a transition without an input"
        );
        if let Some(ended) = transition["post"]["ended"].as_array() {
            ends.extend(ended.iter().filter_map(|end| end[1].as_str().map(str::to_owned)));
        }
        if let Some(file) = file.as_mut() {
            writeln!(file, "{transition}").expect("a transition is written");
        }
    };
    let (states, transitions) = enumerate(&configuration, &mut write);
    if let Some(file) = file.as_mut() {
        file.flush().expect("the transitions are written");
    }
    eprintln!("{name}: {states} states, {transitions} transitions");
    if configuration.depth >= 8 {
        assert!(
            ends.contains("committed") && ends.contains("rolled_back"),
            "{name}: an update of each end is reached, reached {ends:?}"
        );
    }
}

#[test]
fn generation() {
    enumerate_named("generation");
}

#[test]
fn epoch() {
    enumerate_named("epoch");
}

#[test]
fn epoch_weights() {
    enumerate_named("epoch-weights");
}

#[test]
fn epoch_hosts() {
    enumerate_named("epoch-hosts");
}

#[test]
fn epoch_replicas() {
    enumerate_named("epoch-replicas");
}

#[test]
fn epoch_claims() {
    enumerate_named("epoch-claims");
}

#[test]
fn epoch_refused_spawn() {
    enumerate_named("epoch-refused-spawn");
}
