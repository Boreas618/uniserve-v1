//! The updater driven through every sequence of inputs of small deployments, each transition
//! recorded in the terms of the convergence model (`tools/verification/convergence`), which
//! `scripts/steps.py` there checks to be a step of `Updater.tla`.
//!
//! Each configuration is one update over fake engines and nodes (`testkit::process`): its
//! serving engines, its targets and the nodes' responses; a program update's replicas and
//! standby take the program as the leader reports, a recovery's replicas start or fail to, and
//! a retention of closed epochs' weights starts from no update at all. From the update's apply, every input of
//! the configuration's alphabet (one event of one engine in a wake, the operator's commit and
//! rollback, the trial's beginning and a threshold crossed, a relaunch, a response to an ask for
//! room) is applied to every state reached, breadth first, until no new state is reached or the
//! depth bound is. A state is the updater's state in the model's terms. Every input sequence is
//! replayed on a fresh deployment, since the updater cannot be copied.
//!
//! With `CONVERGENCE_TRANSITIONS` naming a directory, each configuration's transitions are
//! written there, one JSON line `{"pre", "input", "out", "post"}` each, as `<configuration>.jsonl`.

use std::sync::Arc;
use std::time::Duration;

use proto::admin::{EpochState, Failure, FailureKind, PreviousEpoch};
use proto::process::{self, report};
use serde_json::Value;
use testkit::process::Refusals;

use crate::config::{Config, UpdateConfig};
use crate::epoch::{Epoch, EpochRecord, Epochs};
use crate::package::trace::Trace;
use crate::supervision::processes::Processes;
use crate::test_support::Engines;
use crate::updates::Updater;
use crate::updates::observe::Trial;
use crate::updates::update::{EpochSwitch, Node, Recovery, Update};
use hlse_core::updater::WHOLE;

const SERVING: u64 = 1;
const TARGET: u64 = 2;
const HOST: &str = "host-0";
const OTHER: &str = "host-1";
const BUILD: &str = "2.0.0+target";
const OTHER_BUILD: &str = "2.0.0+other";
/// A trial no input reaches the end of: only a decision ends it.
const LONG: Duration = Duration::from_secs(3600);
/// An earlier update's number, which a report its command caused names.
const STALE: u64 = 7;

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
    /// Whether the continuations of the requests a drain migrates recompute their state rather
    /// than keep it (`EpochSwitch::recompute`); across layouts a drain lends them only when not.
    recompute: bool,
    /// The thousandths of new requests the targets take at first; below `WHOLE` the operator
    /// may set it whole (`Input::Steer`).
    share: u32,
    /// What the nodes refuse.
    refusals: Refusals,
    /// The launch generation the owner of a previous-epoch engine, or the leader of a target
    /// lost on trial, starts it again at. One that names a target makes the plan relaunch lost
    /// targets (`EpochPlan::relaunch`); every other plan rolls back on a lost target.
    relaunch: Option<(u64, u64)>,
    /// How many inputs a sequence holds at most.
    depth: usize,
    /// Whether the nodes' refusal of claims changes between inputs.
    toggles_claims: bool,
    /// Whether the nodes' failure to reap a stopped process in time changes between inputs.
    toggles_stops: bool,
}

#[derive(Clone, Copy, PartialEq)]
enum Form {
    Generation,
    Epoch,
    /// A program update of the serving engines' replicas, with the parked standby `STANDBY`.
    Program,
    /// A recovery of the closed replicas `RECOVERED` at epoch `TARGET`.
    Recovery,
    /// No update: the leader retains the serving epoch's weights once its engines ended.
    Retention,
}

/// A program update's parked standby: its host and launch generation.
const STANDBY: (&str, u64) = (HOST, 7);

/// A recovery's replicas: each one's ordinal, the host of its engine and the launch generation
/// the leader starts the engine at.
const RECOVERED: [(u64, &str, u64); 2] = [(0, HOST, 12), (1, OTHER, 13)];

/// How the leader reports a program a replica's engine took.
#[derive(Clone, Copy, Debug)]
enum ProgramEnd {
    Swapped,
    Declined,
    Failed,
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
    /// The operator sets the step options in flight: the share of new requests the targets
    /// take becomes whole.
    Steer,
    Relaunched(u64, u64),
    RoomMade(u64, bool),
    /// The leader reports how the engine of the launch took the program asked of it.
    Program(u64, ProgramEnd),
    /// The leader started the engine of the replica at the launch.
    Restarted(u64, u64),
    /// The leader did not start the engine of the replica.
    RestartFailed(u64),
    /// The leader retains the serving epoch's weights; with `true` its node reaped the engine.
    Retain(bool),
    /// The nodes refuse every claim from now on, or none: no input of the updater.
    RefuseClaims(bool),
    /// The nodes reap no stopped process in time from now on, or reap each: no input either.
    RefuseStops(bool),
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
        recompute: false,
        share: WHOLE,
        refusals: Refusals::default(),
        relaunch: None,
        depth: 9,
        toggles_claims: false,
        toggles_stops: false,
    };
    let replicas = vec![engine(HOST, 4, 0, SERVING), engine(OTHER, 5, 1, SERVING)];
    vec![
        Configuration {
            name: "generation",
            form: Form::Generation,
            serving: vec![engine(HOST, 4, 0, SERVING), engine(OTHER, 5, 1, SERVING)],
            bystanders: Vec::new(),
            targets: Vec::new(),
            across: false,
            keeps: PreviousEpoch::Weights,
            recompute: false,
            share: WHOLE,
            refusals: Refusals::default(),
            relaunch: None,
            depth: 9,
            toggles_claims: false,
            toggles_stops: false,
        },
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
            relaunch: Some((4, 20)),
            depth: 8,
            ..epoch("epoch-hosts", PreviousEpoch::Weights)
        },
        Configuration {
            bystanders: vec![engine(HOST, 5, 1, SERVING)],
            ..epoch("epoch-replicas", PreviousEpoch::Weights)
        },
        // One target of another layout on the serving engine's host: the drain gives memory back
        // and lends the requests it still runs at its deadline, or, with the update recomputing
        // them, lends nothing.
        Configuration {
            across: true,
            relaunch: Some((4, 20)),
            depth: 8,
            ..epoch("epoch-across", PreviousEpoch::Weights)
        },
        Configuration {
            across: true,
            recompute: true,
            relaunch: Some((4, 20)),
            depth: 8,
            ..epoch("epoch-across-recompute", PreviousEpoch::Weights)
        },
        // The target takes half of the new requests until the operator sets the share whole or
        // a commit does; lost on trial, the leader starts it again at launch 22.
        Configuration {
            share: WHOLE / 2,
            relaunch: Some((9, 22)),
            depth: 7,
            ..epoch("epoch-share", PreviousEpoch::Weights)
        },
        Configuration {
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
            ..epoch("epoch-refused-spawn", PreviousEpoch::Weights)
        },
        Configuration {
            form: Form::Program,
            serving: replicas.clone(),
            targets: Vec::new(),
            depth: 8,
            ..epoch("program", PreviousEpoch::Weights)
        },
        Configuration {
            form: Form::Recovery,
            serving: Vec::new(),
            targets: Vec::new(),
            depth: 6,
            ..epoch("recovery", PreviousEpoch::Weights)
        },
        Configuration {
            form: Form::Retention,
            serving: replicas,
            targets: Vec::new(),
            depth: 6,
            toggles_stops: true,
            ..epoch("retention", PreviousEpoch::Weights)
        },
    ]
}

/// A deployment of `configuration` whose update was applied, recording into a memory trace.
struct Deployment {
    updater: Updater,
    engines: Engines,
    trace: Arc<Trace>,
    /// The targets' asks for room, which the leader answers by consuming them.
    asks: tokio::sync::mpsc::UnboundedReceiver<hlse_core::updater::Room>,
    /// The asks taken that no input answered yet.
    unanswered: Vec<hlse_core::updater::Room>,
    /// The recovery's starts taken that no input reported yet.
    restarts: Vec<hlse_core::updater::Restart>,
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
        for engine in configuration
            .serving
            .iter()
            .chain(&configuration.bystanders)
        {
            engines.serve(engine.launch);
        }
        let processes = Processes::new(
            Arc::clone(&epochs),
            "deployment".to_owned(),
            link,
            crate::test_support::recorder(),
        );
        let updater = Updater::new(Arc::clone(&epochs), processes);
        let trace = Trace::memory();

        let serving = Epoch::of(Config::default()).expect("the configuration resolves");
        let recorded = epochs.record(
            SERVING,
            EpochRecord {
                config: serving.engine.clone(),
                previous: None,
                status: EpochState::Serving,
                generation: Some(1),
            },
        );
        // The updater takes the serving epoch's record as a daemon's next image does.
        updater.adopt_records(Vec::new());
        let mut target = serving.clone();
        target.engine.package = Some(proto::config::Package {
            directory: "/deployment".to_owned(),
            digest: "next".to_owned(),
            kernels: proto::config::Kernels::new(),
        });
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
            Form::Retention => None,
            Form::Program => Some(Update::program(
                1,
                target,
                recorded,
                "engine".to_owned(),
                nodes,
                vec![(STANDBY.0.to_owned(), STANDBY.1)],
                LONG,
            )),
            Form::Recovery => {
                let record = EpochRecord {
                    config: target.engine.clone(),
                    previous: None,
                    status: EpochState::Preparing,
                    generation: None,
                };
                let recovery = Recovery {
                    epoch: TARGET,
                    record,
                    replicas: RECOVERED
                        .iter()
                        .map(|(replica, host, _)| (*replica, (*host).to_owned()))
                        .collect(),
                    hosts: vec![HOST.to_owned(), OTHER.to_owned()],
                };
                Some(Update::recovery(
                    1,
                    target,
                    SERVING,
                    "engine".to_owned(),
                    recovery,
                ))
            }
            Form::Generation => Some(Update::generation(
                1,
                target,
                recorded,
                "engine".to_owned(),
                nodes,
                LONG,
            )),
            Form::Epoch => {
                let mut record = epochs.get(SERVING).expect("the serving record");
                record.generation = None;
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
                        let mut args = proto::config::EngineArgs::new(target_config.clone());
                        args.epoch = engine.epoch;
                        args.host = engine.host.to_owned();
                        args.rank = engine.rank;
                        args.engine = engine.launch;
                        args.predecessor = Some(proto::request::wire::Predecessor {
                            epoch: SERVING,
                            lent: 0.0,
                        });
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
                    recompute: configuration.recompute,
                    drain: Duration::from_secs_f64(UpdateConfig::default().drain_s),
                    complete: false,
                    share: configuration.share,
                    relaunch: configuration.relaunch.is_some_and(|(previous, _)| {
                        configuration
                            .targets
                            .iter()
                            .any(|target| target.launch == previous)
                    }),
                    target_layouts,
                    bystanders: configuration.bystanders.iter().map(node).collect(),
                };
                Some(Update::epoch(
                    1,
                    target,
                    recorded,
                    "engine".to_owned(),
                    nodes,
                    switch,
                    LONG,
                ))
            }
        };
        let asks = updater.room_asks().expect("the asks are read once");
        let deployment = Self {
            updater,
            engines,
            trace,
            asks,
            unanswered: Vec::new(),
            restarts: Vec::new(),
        };
        deployment.updater.trace_to(Arc::clone(&deployment.trace));
        if let Some(update) = update {
            deployment
                .updater
                .apply(update)
                .expect("no update is in flight");
        }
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
                self.updater.rollback(Failure::new(
                    FailureKind::Decision,
                    "the operator".to_owned(),
                ));
            }
            Input::BeginTrial => {
                let opts = hlse::options::Options {
                    model: "model".to_owned(),
                    max_model_len: 1024,
                    max_num_batched_tokens: 1024,
                    max_running_requests: 16,
                    chunked_prefill_size: 1024,
                    tensor_parallel_size: 1,
                    data_parallel_size: 1,
                    extra: Default::default(),
                };
                self.updater
                    .begin_trial(|_| Trial::begin(Vec::new(), (0, 0), opts.clone(), opts));
            }
            Input::Threshold => {
                let _ = self.updater.sample_trial(1, (10, 10));
                let _ = self.updater.controller_rollback(
                    1,
                    "trial",
                    "failure_rate breached".to_owned(),
                );
            }
            Input::Steer => {
                self.updater.steer(
                    configuration.keeps,
                    false,
                    Duration::from_secs_f64(UpdateConfig::default().drain_s),
                    WHOLE,
                );
            }
            Input::Relaunched(previous, launch) => {
                // The owner of the previous epoch, or the leader of a lost target, starts again
                // the engine the update asks it to.
                let asked = self.updater.relaunches();
                for relaunch in asked {
                    if relaunch.launch() == *previous {
                        self.engines.started(host_of(*previous), *launch);
                        self.updater
                            .done(|now_ns| relaunch.started(*launch, now_ns));
                    } else {
                        self.updater.done(|now_ns| {
                            relaunch.failed("the owner starts another engine".to_owned(), now_ns)
                        });
                    }
                }
            }
            Input::RefuseClaims(refuse) => {
                self.engines.refuse(Refusals {
                    claim: refuse.then(|| "the Storage Server is restarting".to_owned()),
                    ..configuration.refusals.clone()
                });
            }
            Input::RefuseStops(refuse) => {
                self.engines.refuse(Refusals {
                    stop: refuse.then(|| "the process did not end in time".to_owned()),
                    ..configuration.refusals.clone()
                });
            }
            Input::Program(launch, end) => {
                // The leader has the engine of `launch` take each program asked of it; the
                // others wait for their own input.
                for program in self.updater.programs(|program| program.launch() == *launch) {
                    self.updater.done(|now_ns| match end {
                        ProgramEnd::Swapped => program.swapped(now_ns),
                        ProgramEnd::Declined => program.declined(now_ns),
                        ProgramEnd::Failed => {
                            program.failed("the engine did not take it".to_owned(), now_ns)
                        }
                    });
                }
            }
            Input::Restarted(replica, launch) => {
                self.restarts.extend(self.updater.restarts());
                let (started, waiting) = std::mem::take(&mut self.restarts)
                    .into_iter()
                    .partition::<Vec<_>, _>(|restart| restart.replica() == *replica);
                self.restarts = waiting;
                for restart in started {
                    self.engines
                        .start_controlled(restart.host(), *launch, BUILD);
                    self.updater.restarted(restart, *launch, Some(3));
                }
            }
            Input::RestartFailed(replica) => {
                self.restarts.extend(self.updater.restarts());
                let (failed, waiting) = std::mem::take(&mut self.restarts)
                    .into_iter()
                    .partition::<Vec<_>, _>(|restart| restart.replica() == *replica);
                self.restarts = waiting;
                for restart in failed {
                    self.updater
                        .done(|now_ns| restart.failed("no device is free".to_owned(), now_ns));
                }
            }
            Input::Retain(reaped) => {
                let ended = if *reaped { vec![4] } else { Vec::new() };
                // The retention's end is not awaited: the enumeration reads the updater's
                // state after every input, which records it.
                drop(self.updater.retain(
                    vec![("engine".to_owned(), 4)],
                    ended,
                    vec![SERVING],
                    vec![HOST.to_owned()],
                ));
            }
            Input::RoomMade(launch, ok) => {
                // The leader answers the ask engine `launch` made, when it made one; the
                // others wait for their own input.
                while let Ok(wanted) = self.asks.try_recv() {
                    self.unanswered.push(wanted);
                }
                let (answered, waiting) = std::mem::take(&mut self.unanswered)
                    .into_iter()
                    .partition::<Vec<_>, _>(|wanted| wanted.launch() == *launch);
                self.unanswered = waiting;
                for wanted in answered {
                    if *ok {
                        self.updater.done(|now_ns| wanted.made(now_ns));
                    } else {
                        self.updater.done(|now_ns| {
                            wanted.refused("the serving engines hold the memory".to_owned(), now_ns)
                        });
                    }
                }
            }
        }
        // The nodes reply to what the input made the updater ask of them before the next input.
        self.engines.settle(&self.updater);
    }
}

/// The inputs of `configuration`: what each of its engines may report, the operator's
/// decisions, and the relaunch and the responses to an ask for room it may see.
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
                // Each report names the configuration's update (1); a rollback an earlier
                // update's command caused names that update (`STALE`), and answers nothing.
                for kind in [
                    Kind::Prepared(process::Prepared {
                        generation: 2,
                        update: 1,
                        ..Default::default()
                    }),
                    Kind::PrepareFailed(process::PrepareFailed {
                        reason: "a kernel did not build".to_owned(),
                        update: 1,
                    }),
                    Kind::Switched(process::Switched {
                        generation: 2,
                        update: 1,
                    }),
                    Kind::RolledBack(process::RolledBack {
                        reason: "a capture failed".to_owned(),
                        update: 1,
                    }),
                    Kind::RolledBack(process::RolledBack {
                        reason: "an earlier update's rollback".to_owned(),
                        update: STALE,
                    }),
                ] {
                    inputs.push(Input::Report(launch, kind));
                }
            }
            Form::Program => {
                for kind in [
                    Kind::Prepared(process::Prepared {
                        generation: 2,
                        update: 1,
                        ..Default::default()
                    }),
                    Kind::Switched(process::Switched {
                        generation: 2,
                        update: 1,
                    }),
                    Kind::RolledBack(process::RolledBack {
                        reason: "a capture failed".to_owned(),
                        update: 1,
                    }),
                ] {
                    inputs.push(Input::Report(launch, kind));
                }
                for end in [
                    ProgramEnd::Swapped,
                    ProgramEnd::Declined,
                    ProgramEnd::Failed,
                ] {
                    inputs.push(Input::Program(launch, end));
                }
            }
            Form::Recovery | Form::Retention => {}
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
    if configuration.share != WHOLE {
        inputs.push(Input::Steer);
    }
    if configuration.toggles_claims {
        inputs.push(Input::RefuseClaims(true));
        inputs.push(Input::RefuseClaims(false));
    }
    match configuration.form {
        Form::Program => {
            inputs.push(Input::Program(STANDBY.1, ProgramEnd::Swapped));
            inputs.push(Input::Program(STANDBY.1, ProgramEnd::Failed));
            room_asked(&mut inputs, configuration.serving[0].launch);
        }
        Form::Recovery => {
            for (replica, _, launch) in RECOVERED {
                inputs.push(Input::Restarted(replica, launch));
                inputs.push(Input::RestartFailed(replica));
            }
            // The first replica's engine asks for room as it loads, before or after its start
            // ended, and the leader makes it or not.
            let (_, _, launch) = RECOVERED[0];
            room_asked(&mut inputs, launch);
        }
        Form::Retention => {
            inputs.push(Input::Retain(false));
            inputs.push(Input::Retain(true));
        }
        Form::Generation => room_asked(&mut inputs, configuration.serving[0].launch),
        Form::Epoch => {}
    }
    if configuration.toggles_stops {
        inputs.push(Input::RefuseStops(true));
        inputs.push(Input::RefuseStops(false));
    }
    inputs
}

/// Engine `launch` asks for room as it loads, and the leader makes it or not. A generation
/// update's engine is granted it only while the update prepares its generation; a program
/// update's engine is refused it.
fn room_asked(inputs: &mut Vec<Input>, launch: u64) {
    inputs.push(Input::Report(
        launch,
        report::Kind::RoomWanted(process::RoomWanted {
            id: 1,
            devices: Vec::new(),
        }),
    ));
    inputs.push(Input::RoomMade(launch, true));
    inputs.push(Input::RoomMade(launch, false));
}

/// The daemon state a record states, or the one before it when it states none.
fn daemon_of(record: &Value) -> Option<Value> {
    record.get("daemon").cloned()
}

/// Enumerates `configuration` breadth first through the shared core verification harness
/// (`hlse_core::harness::enumerate`), handing every transition to `write`; returns the states
/// and transitions reached.
fn enumerate(configuration: &Configuration, write: &mut dyn FnMut(&Value)) -> (usize, usize) {
    use hlse_core::{Machine, harness};

    struct EnumMachine<'a> {
        configuration: &'a Configuration,
        deployment: Deployment,
        refusing: bool,
        /// The transitions the last input made: one per record the updater wrote for it, each
        /// from the state the one before left, since an input and the replies the nodes give to
        /// what it asked are each one step of the model.
        transitions: std::collections::VecDeque<Value>,
    }

    impl Machine for EnumMachine<'_> {
        type Input = Input;
        type Output = Value;

        fn take(&mut self, input: Input) {
            let before = self.deployment.trace.records().len();
            let mut pre = self
                .deployment
                .trace
                .records()
                .iter()
                .rev()
                .find_map(daemon_of)
                .expect("the updater's trace states its pre-state");
            self.deployment.act(self.configuration, &input);
            self.transitions.clear();

            let records = self.deployment.trace.records();
            let recorded = records.get(before..).unwrap_or_default();
            if recorded.is_empty() {
                // A switch of the nodes' answers is no input of the updater; any other input it
                // recorded nothing for leaves its state as it was.
                if let Input::RefuseClaims(refuse) | Input::RefuseStops(refuse) = input {
                    self.refusing = refuse;
                } else {
                    self.transitions.push_back(serde_json::json!({
                        "pre": pre.clone(),
                        "input": stutter_input(&input),
                        "out": [],
                        "post": pre,
                    }));
                }
                return;
            }
            for record in recorded {
                let post = daemon_of(record).expect("an updater's record states its state");
                self.transitions.push_back(serde_json::json!({
                    "pre": pre,
                    "input": record["input"].clone(),
                    "out": record["out"].clone(),
                    "post": post.clone(),
                }));
                pre = post;
            }
        }

        fn next(&mut self) -> Option<Value> {
            self.transitions.pop_front()
        }
    }

    #[derive(Clone)]
    struct Snapshot {
        daemon: String,
        refusing: bool,
    }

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
    let mut transitions = 0usize;
    if records.len() > 1 {
        write(&serde_json::json!({
            "pre": opened, "input": last["input"], "out": last["out"], "post": initial,
        }));
        transitions += 1;
    }

    let initial_machine = EnumMachine {
        configuration,
        deployment: start,
        refusing: false,
        transitions: std::collections::VecDeque::new(),
    };
    let report = harness::enumerate(
        initial_machine,
        configuration.depth,
        |m| {
            let daemon = m
                .deployment
                .trace
                .records()
                .iter()
                .rev()
                .find_map(daemon_of)
                .expect("the updater's trace states its state")
                .to_string();
            Snapshot {
                daemon,
                refusing: m.refusing,
            }
        },
        |_snap, path| {
            let mut deployment = Deployment::new(configuration);
            let mut refusing = false;
            for step in path {
                if let Input::RefuseClaims(flag) | Input::RefuseStops(flag) = step {
                    refusing = *flag;
                }
                deployment.act(configuration, step);
            }
            EnumMachine {
                configuration,
                deployment,
                refusing,
                transitions: std::collections::VecDeque::new(),
            }
        },
        |s| format!("{}:{}", s.daemon, s.refusing),
        |_| alphabet.clone(),
        |m| m.deployment.updater.check_invariants(),
        |t| {
            for transition in t.outputs {
                write(&transition);
                transitions += 1;
            }
        },
    )
    .expect("updater invariant holds on every reachable state");

    (report.states, transitions)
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
            ends.extend(
                ended
                    .iter()
                    .filter_map(|end| end[1].as_str().map(str::to_owned)),
            );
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
fn epoch_across() {
    enumerate_named("epoch-across");
}

#[test]
fn epoch_across_recompute() {
    enumerate_named("epoch-across-recompute");
}

#[test]
fn epoch_share() {
    enumerate_named("epoch-share");
}

#[test]
fn epoch_claims() {
    enumerate_named("epoch-claims");
}

#[test]
fn epoch_refused_spawn() {
    enumerate_named("epoch-refused-spawn");
}

#[test]
fn program() {
    enumerate_named("program");
}

#[test]
fn recovery() {
    enumerate_named("recovery");
}

#[test]
fn retention() {
    enumerate_named("retention");
}
