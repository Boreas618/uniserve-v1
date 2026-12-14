//! Unit and enumeration tests for [`Updater`].

use std::collections::BTreeSet;

use super::*;
use crate::harness;
use crate::machine::{Machine, drain};

/// Has `u` take epoch 1 as serving modules `base` at generation 1, as a deployment's first launch
/// records it, and takes what it gives.
fn adopt_serving(u: &mut Updater) {
    u.take(Input::Adopt {
        records: vec![(
            1,
            EpochRecord {
                status: EpochRecordState::Serving,
                modules: "base".to_owned(),
                previous: None,
                generation: Some(1),
            },
        )],
        unavailable: Vec::new(),
        retire: Vec::new(),
        held: Vec::new(),
    });
    let _ = drain(u);
}

fn gen_spec() -> UpdateConfig {
    UpdateConfig {
        number: 1,
        digest: "d1".to_owned(),
        serving_epoch: 1,
        group: "engine".to_owned(),
        target_modules: "next".to_owned(),
        has_package_source: false,
        nodes: vec![
            Node::new(
                "host-0".to_owned(),
                0,
                4,
                4,
                vec![WorkerId {
                    group: "model".to_owned(),
                    rank: 0,
                }],
                "L0".to_owned(),
                1,
            ),
            Node::new(
                "host-1".to_owned(),
                1,
                5,
                5,
                vec![WorkerId {
                    group: "model".to_owned(),
                    rank: 1,
                }],
                "L0".to_owned(),
                1,
            ),
        ],
        trial_ns: 1_000,
        form: UpdateForm::Generation,
    }
}

#[test]
fn generation_update_commits_on_tick_and_replays_deterministically() {
    let mut u = Updater::new();
    adopt_serving(&mut u);

    let make_inputs = || {
        vec![
            Input::Apply {
                spec: gen_spec(),
                now_ns: 10,
            },
            Input::Events {
                events: vec![
                    EngineEvent::Report {
                        host: "host-0".to_owned(),
                        launch: 4,
                        report: EngineReport::Prepared {
                            generation: 2,
                            uncompared: Vec::new(),
                            update: 1,
                        },
                    },
                    EngineEvent::Report {
                        host: "host-1".to_owned(),
                        launch: 5,
                        report: EngineReport::Prepared {
                            generation: 2,
                            uncompared: Vec::new(),
                            update: 1,
                        },
                    },
                ],
                now_ns: 20,
            },
            Input::Events {
                events: vec![
                    EngineEvent::Report {
                        host: "host-0".to_owned(),
                        launch: 4,
                        report: EngineReport::Switched {
                            generation: 2,
                            update: 1,
                        },
                    },
                    EngineEvent::Report {
                        host: "host-1".to_owned(),
                        launch: 5,
                        report: EngineReport::Switched {
                            generation: 2,
                            update: 1,
                        },
                    },
                ],
                now_ns: 30,
            },
            Input::Tick { now_ns: 1_030 },
        ]
    };

    let mut expected_outputs = Vec::new();
    for input in make_inputs() {
        u.take(input);
        let out = drain(&mut u);
        assert!(u.check().is_ok());
        expected_outputs.push(out);
    }
    assert_eq!(u.stage_of(1), Some(Stage::Committed));
    assert_eq!(u.epochs()[&1].modules, "next");
    assert_eq!(u.epochs()[&1].status, EpochRecordState::Serving);

    let mut replay_u = Updater::new();
    adopt_serving(&mut replay_u);
    let trace = make_inputs().into_iter().zip(expected_outputs);
    assert_eq!(
        harness::replay_checked(&mut replay_u, trace, Updater::check),
        Ok(4)
    );
}

#[test]
fn shared_harness_enumerates_generation_updater_without_invariant_violations() {
    #[derive(Clone, Copy)]
    enum Step {
        Prepared0,
        Prepared1,
        Switched0,
        Switched1,
        Commit,
        Rollback,
    }

    impl Step {
        fn into_input(self) -> Input {
            match self {
                Self::Prepared0 => Input::Events {
                    events: vec![EngineEvent::Report {
                        host: "host-0".to_owned(),
                        launch: 4,
                        report: EngineReport::Prepared {
                            generation: 2,
                            uncompared: Vec::new(),
                            update: 1,
                        },
                    }],
                    now_ns: 10,
                },
                Self::Prepared1 => Input::Events {
                    events: vec![EngineEvent::Report {
                        host: "host-1".to_owned(),
                        launch: 5,
                        report: EngineReport::Prepared {
                            generation: 2,
                            uncompared: Vec::new(),
                            update: 1,
                        },
                    }],
                    now_ns: 10,
                },
                Self::Switched0 => Input::Events {
                    events: vec![EngineEvent::Report {
                        host: "host-0".to_owned(),
                        launch: 4,
                        report: EngineReport::Switched {
                            generation: 2,
                            update: 1,
                        },
                    }],
                    now_ns: 20,
                },
                Self::Switched1 => Input::Events {
                    events: vec![EngineEvent::Report {
                        host: "host-1".to_owned(),
                        launch: 5,
                        report: EngineReport::Switched {
                            generation: 2,
                            update: 1,
                        },
                    }],
                    now_ns: 20,
                },
                Self::Commit => Input::Commit { now_ns: 30 },
                Self::Rollback => Input::Rollback {
                    failure: Failure::new(FailureKind::Decision, "op".to_owned()),
                    now_ns: 30,
                },
            }
        }
    }

    struct EnumUpdater(Updater);

    impl Machine for EnumUpdater {
        type Input = Step;
        type Output = Output;

        fn take(&mut self, step: Step) {
            self.0.take(step.into_input());
        }

        fn next(&mut self) -> Option<Output> {
            self.0.next()
        }
    }

    fn make_start() -> EnumUpdater {
        let mut start = Updater::new();
        adopt_serving(&mut start);
        start.take(Input::Apply {
            spec: gen_spec(),
            now_ns: 0,
        });
        let _ = drain(&mut start);
        EnumUpdater(start)
    }

    #[derive(Clone)]
    struct Snap {
        key: String,
        ended: Vec<(u64, Stage)>,
    }

    let alphabet = vec![
        Step::Prepared0,
        Step::Prepared1,
        Step::Switched0,
        Step::Switched1,
        Step::Commit,
        Step::Rollback,
    ];

    let mut ends = BTreeSet::new();
    let report = harness::enumerate(
        make_start(),
        6,
        harness::Exploration {
            capture: |m: &EnumUpdater| {
                let s = &m.0;
                Snap {
                    key: format!(
                        "{:?}|{:?}|{:?}",
                        s.in_flight(),
                        s.ended_updates(),
                        s.active().map(|u| {
                            let ack: std::collections::BTreeSet<usize> =
                                u.acknowledged.iter().copied().collect();
                            (ack, u.back, u.commit_asked)
                        })
                    ),
                    ended: s.ended_updates().to_vec(),
                }
            },
            rebuild: |_: &Snap, path: &[Step]| {
                let mut m = make_start();
                for &step in path {
                    m.take(step);
                    let _ = drain(&mut m);
                }
                m
            },
            state_key: |s: &Snap| s.key.clone(),
            alphabet: |_: &EnumUpdater| alphabet.clone(),
            check: |m: &EnumUpdater| m.0.check(),
            visit: |t: harness::Transition<Snap, Step, Output>| {
                for (_, stage) in &t.post.ended {
                    ends.insert(*stage);
                }
            },
        },
    )
    .unwrap();

    assert!(report.states > 3 && report.transitions > 10);
    assert!(ends.contains(&Stage::Committed));
    assert!(ends.contains(&Stage::Abandoned));
}

/// `gen_spec`'s update applied to `u`, its two nodes prepared and switched: on trial.
fn generation_on_trial(u: &mut Updater) {
    adopt_serving(u);
    for input in [
        Input::Apply {
            spec: gen_spec(),
            now_ns: 10,
        },
        Input::Events {
            events: vec![
                EngineEvent::Report {
                    host: "host-0".to_owned(),
                    launch: 4,
                    report: EngineReport::Prepared {
                        generation: 2,
                        uncompared: Vec::new(),
                        update: 1,
                    },
                },
                EngineEvent::Report {
                    host: "host-1".to_owned(),
                    launch: 5,
                    report: EngineReport::Prepared {
                        generation: 2,
                        uncompared: Vec::new(),
                        update: 1,
                    },
                },
            ],
            now_ns: 20,
        },
        Input::Events {
            events: vec![
                EngineEvent::Report {
                    host: "host-0".to_owned(),
                    launch: 4,
                    report: EngineReport::Switched {
                        generation: 2,
                        update: 1,
                    },
                },
                EngineEvent::Report {
                    host: "host-1".to_owned(),
                    launch: 5,
                    report: EngineReport::Switched {
                        generation: 2,
                        update: 1,
                    },
                },
            ],
            now_ns: 30,
        },
    ] {
        u.take(input);
        let _ = drain(u);
        assert!(u.check().is_ok());
    }
    assert_eq!(u.stage_of(1), Some(Stage::Trial));
}

#[test]
fn generation_rollback_settles_when_faulted_node_exits_during_rollback() {
    let mut u = Updater::new();
    generation_on_trial(&mut u);

    // Node 1 faults in Trial (triggering rollback across both nodes), node 0 rolls back,
    // and node 1 exits instead of reporting RolledBack: the update must settle to RolledBack.
    u.take(Input::Events {
        events: vec![EngineEvent::Report {
            host: "host-1".to_owned(),
            launch: 5,
            report: EngineReport::Fault(Failure::new(
                FailureKind::Fault,
                "batch failed".to_owned(),
            )),
        }],
        now_ns: 40,
    });
    let _ = drain(&mut u);
    assert!(u.check().is_ok());

    u.take(Input::Events {
        events: vec![EngineEvent::Report {
            host: "host-0".to_owned(),
            launch: 4,
            report: EngineReport::RolledBack {
                reason: "rollback requested".to_owned(),
                update: 1,
            },
        }],
        now_ns: 50,
    });
    let _ = drain(&mut u);
    assert!(u.check().is_ok());
    assert_eq!(u.stage_of(1), Some(Stage::Switching));

    u.take(Input::Events {
        events: vec![EngineEvent::Exit {
            host: "host-1".to_owned(),
            launch: 5,
            status: "exit status: 1".to_owned(),
            reason: "engine crashed".to_owned(),
        }],
        now_ns: 60,
    });
    let _ = drain(&mut u);
    assert!(u.check().is_ok());
    assert_eq!(u.stage_of(1), Some(Stage::RolledBack));
}

/// The generation command of `kind` sent to the engine of `launch`, among `outputs`.
fn command_to(outputs: Vec<Output>, launch: u64, kind: fn(&EngineCommand) -> bool) -> Command {
    outputs
        .into_iter()
        .find_map(|output| match output {
            Output::Command(command) if command.launch() == launch && kind(command.command()) => {
                Some(command)
            }
            _ => None,
        })
        .expect("the command is sent")
}

/// A generation command that did not reach its engine names its update, and the update in
/// flight takes the loss of an ended update's command as nothing of its own (`Undelivered` of
/// `Updater.tla`): update 1 prepares engine 4 alone and is rolled back while it prepares;
/// update 2 prepares engines 4 and 5; update 1's rollback does not reach engine 4. Update 2 goes
/// on to its switch, and the loss of a command of its own still fails it.
#[test]
fn a_lost_command_of_an_ended_update_leaves_the_next_update_going() {
    let mut u = Updater::new();
    adopt_serving(&mut u);

    // Update 1 prepares engine 4 and is rolled back while it prepares: it ends at once, its
    // rollback sent.
    let mut first = gen_spec();
    first.nodes.truncate(1);
    u.take(Input::Apply {
        spec: first,
        now_ns: 10,
    });
    let _ = drain(&mut u);
    u.take(Input::Rollback {
        failure: Failure::new(FailureKind::Decision, "the operator".to_owned()),
        now_ns: 20,
    });
    let outputs = drain(&mut u);
    let lost = command_to(outputs, 4, |c| {
        matches!(c, EngineCommand::Rollback { update: 1, .. })
    });
    assert!(!u.is_active());

    // Update 2 prepares engines 4 and 5; engine 5 prepared.
    let mut second = gen_spec();
    second.number = 2;
    second.digest = "d2".to_owned();
    u.take(Input::Apply {
        spec: second,
        now_ns: 30,
    });
    let outputs = drain(&mut u);
    let prepare = command_to(outputs, 4, |c| {
        matches!(c, EngineCommand::Prepare { update: 2, .. })
    });
    // Engine 4 was told to prepare generation 2 for update 1, so update 2 numbers its world past
    // it; engine 5 prepares generation 2.
    let prepared = |host: &str, launch: u64, generation: u64| EngineEvent::Report {
        host: host.to_owned(),
        launch,
        report: EngineReport::Prepared {
            generation,
            uncompared: Vec::new(),
            update: 2,
        },
    };
    u.take(Input::Events {
        events: vec![prepared("host-1", 5, 2)],
        now_ns: 40,
    });
    let _ = drain(&mut u);
    assert_eq!(u.in_flight(), Some((2, Stage::Preparing)));

    // Update 1's rollback does not reach engine 4: nothing of update 2 changes.
    u.take(lost.undelivered("the link closed".to_owned(), 50));
    let outputs = drain(&mut u);
    assert!(u.check().is_ok());
    assert!(
        outputs.is_empty(),
        "an ended update's lost command asks nothing: {outputs:?}"
    );
    assert_eq!(u.in_flight(), Some((2, Stage::Preparing)));

    // Engine 4 prepared update 2's generation: update 2 switches.
    u.take(Input::Events {
        events: vec![prepared("host-0", 4, 3)],
        now_ns: 60,
    });
    let _ = drain(&mut u);
    assert!(u.check().is_ok());
    assert_eq!(u.in_flight(), Some((2, Stage::Switching)));

    // The loss of a command of update 2 itself fails it: update 2 rolls back.
    u.take(prepare.undelivered("the link closed".to_owned(), 70));
    let outputs = drain(&mut u);
    assert!(u.check().is_ok());
    let _ = command_to(outputs, 5, |c| {
        matches!(c, EngineCommand::Rollback { update: 2, .. })
    });
}

/// The generations each prepare among `outputs` names, by the launch it is sent to.
fn prepared_numbers(outputs: &[Output]) -> Vec<(u64, u64)> {
    outputs
        .iter()
        .filter_map(|output| match output {
            Output::Command(command) => match command.command() {
                EngineCommand::Prepare { generation, .. } => Some((command.launch(), *generation)),
                _ => None,
            },
            _ => None,
        })
        .collect()
}

/// The generation a prepare names is one past its update's number, the same for every engine,
/// so a generation rolled back keeps its number: the next update's preparation is numbered past
/// it, whether the rolled-back preparation reported prepared or not, and an updater that adopts
/// the deployment anew (a daemon's restart) numbers it alike.
#[test]
fn the_generation_after_a_rollback_has_a_larger_number() {
    let mut u = Updater::new();
    adopt_serving(&mut u);

    // Update 1 prepares generation 2 on both worlds; engine 4 reports it prepared, and the
    // operator rolls the update back.
    u.take(Input::Apply {
        spec: gen_spec(),
        now_ns: 10,
    });
    let outputs = drain(&mut u);
    assert_eq!(prepared_numbers(&outputs), vec![(4, 2), (5, 2)]);
    u.take(Input::Events {
        events: vec![EngineEvent::Report {
            host: "host-0".to_owned(),
            launch: 4,
            report: EngineReport::Prepared {
                generation: 2,
                uncompared: Vec::new(),
                update: 1,
            },
        }],
        now_ns: 20,
    });
    let _ = drain(&mut u);
    u.take(Input::Rollback {
        failure: Failure::new(FailureKind::Decision, "the operator".to_owned()),
        now_ns: 30,
    });
    let _ = drain(&mut u);
    assert!(!u.is_active());

    // Update 2 numbers each world past generation 2, here and on an updater that adopted the
    // deployment after update 1 ended.
    let mut spec = gen_spec();
    spec.number = 2;
    spec.digest = "d2".to_owned();
    u.take(Input::Apply {
        spec: spec.clone(),
        now_ns: 40,
    });
    let outputs = drain(&mut u);
    assert!(u.check().is_ok());
    assert_eq!(prepared_numbers(&outputs), vec![(4, 3), (5, 3)]);

    let mut adopted = Updater::new();
    adopt_serving(&mut adopted);
    adopted.take(Input::Apply { spec, now_ns: 40 });
    let outputs = drain(&mut adopted);
    assert!(adopted.check().is_ok());
    assert_eq!(prepared_numbers(&outputs), vec![(4, 3), (5, 3)]);
}

/// A node whose rollback command does not reach it runs the generation rolled back until its
/// process ends: it is stopped, and the rollback ends only once its exit is taken, not when its
/// stop is asked.
#[test]
fn a_generation_rollback_that_does_not_reach_a_node_ends_at_its_exit() {
    let mut u = Updater::new();
    generation_on_trial(&mut u);

    u.take(Input::Rollback {
        failure: Failure::new(FailureKind::Decision, "the operator".to_owned()),
        now_ns: 40,
    });
    let outputs = drain(&mut u);
    let unreached = outputs
        .into_iter()
        .find_map(|output| match output {
            Output::Command(command)
                if command.launch() == 5
                    && matches!(command.command(), EngineCommand::Rollback { .. }) =>
            {
                Some(command)
            }
            _ => None,
        })
        .expect("node 5 is told to roll back");
    u.take(unreached.undelivered("the link closed".to_owned(), 50));
    let outputs = drain(&mut u);
    assert!(
        outputs
            .iter()
            .any(|output| matches!(output, Output::Stop(stop) if stop.launch() == 5)),
        "the node the rollback did not reach is stopped"
    );

    u.take(Input::Events {
        events: vec![EngineEvent::Report {
            host: "host-0".to_owned(),
            launch: 4,
            report: EngineReport::RolledBack {
                reason: "rollback requested".to_owned(),
                update: 1,
            },
        }],
        now_ns: 60,
    });
    let _ = drain(&mut u);
    assert!(u.check().is_ok());
    assert_eq!(
        u.stage_of(1),
        Some(Stage::Switching),
        "its stop is not its end"
    );

    u.take(Input::Events {
        events: vec![EngineEvent::Exit {
            host: "host-1".to_owned(),
            launch: 5,
            status: "signal: 9".to_owned(),
            reason: String::new(),
        }],
        now_ns: 70,
    });
    let _ = drain(&mut u);
    assert!(u.check().is_ok());
    assert_eq!(u.stage_of(1), Some(Stage::RolledBack));
}

/// The reports an earlier update's commands caused answer nothing the next update awaits
/// (`Updater.tla` `GenerationReport`, the `SpuriousProbe` behaviour): update 1, abandoned while it
/// prepared, has its engines' `Prepared` and `RolledBack` arrive while update 2 prepares and
/// switches, and update 2 still prepares, switches and commits on its own reports.
#[test]
fn an_earlier_updates_reports_answer_nothing_the_next_update_awaits() {
    let report = |launch: u64, report: EngineReport| EngineEvent::Report {
        host: if launch == 4 { "host-0" } else { "host-1" }.to_owned(),
        launch,
        report,
    };
    let stale_prepared = |launch| {
        report(
            launch,
            EngineReport::Prepared {
                generation: 2,
                uncompared: Vec::new(),
                update: 1,
            },
        )
    };
    let mut u = Updater::new();
    adopt_serving(&mut u);
    u.take(Input::Apply {
        spec: UpdateConfig {
            number: 2,
            ..gen_spec()
        },
        now_ns: 10,
    });
    let _ = drain(&mut u);
    u.take(Input::Events {
        events: vec![stale_prepared(4), stale_prepared(5)],
        now_ns: 20,
    });
    let _ = drain(&mut u);
    assert_eq!(
        u.stage_of(2),
        Some(Stage::Preparing),
        "update 1's prepared is not update 2's"
    );

    for launch in [4, 5] {
        u.take(Input::Events {
            events: vec![report(
                launch,
                EngineReport::Prepared {
                    generation: 2,
                    uncompared: Vec::new(),
                    update: 2,
                },
            )],
            now_ns: 30,
        });
        let _ = drain(&mut u);
    }
    assert_eq!(u.stage_of(2), Some(Stage::Switching));
    u.take(Input::Events {
        events: vec![report(
            4,
            EngineReport::RolledBack {
                reason: "update 1's rollback".to_owned(),
                update: 1,
            },
        )],
        now_ns: 40,
    });
    let _ = drain(&mut u);
    assert_eq!(
        u.stage_of(2),
        Some(Stage::Switching),
        "update 1's rollback is not update 2's"
    );

    for launch in [4, 5] {
        u.take(Input::Events {
            events: vec![report(
                launch,
                EngineReport::Switched {
                    generation: 2,
                    update: 2,
                },
            )],
            now_ns: 50,
        });
        let _ = drain(&mut u);
    }
    assert_eq!(u.stage_of(2), Some(Stage::Trial));
    u.take(Input::Commit { now_ns: 60 });
    let _ = drain(&mut u);
    assert!(u.check().is_ok());
    assert_eq!(u.stage_of(2), Some(Stage::Committed));
}

/// A program update of `gen_spec`'s two replicas, whose engines of launches 4 and 5 each hold
/// their world's first rank.
fn program_spec() -> UpdateConfig {
    UpdateConfig {
        form: UpdateForm::Program {
            standbys: Vec::new(),
        },
        ..gen_spec()
    }
}

/// The program effects among `outputs`, each as (launch, builds, restores), and the others.
fn programs_of(outputs: Vec<Output>) -> (Vec<Program>, Vec<Output>) {
    let mut programs = Vec::new();
    let mut others = Vec::new();
    for output in outputs {
        match output {
            Output::Program(program) => programs.push(program),
            other => others.push(other),
        }
    }
    (programs, others)
}

/// How the update that ended among `outputs` ended, with its failure's reason.
fn ended_of(outputs: &[Output]) -> Option<(Stage, Option<String>, bool)> {
    outputs.iter().find_map(|output| match output {
        Output::UpdateEnded {
            stage,
            snapshot,
            unavailable,
            ..
        } => Some((
            *stage,
            snapshot
                .failure
                .as_ref()
                .map(|failure| failure.reason.clone()),
            unavailable.is_some(),
        )),
        _ => None,
    })
}

/// A program update commands the engines nothing: the first replica's engine builds and takes
/// the target's program, then the other installs it, and the update commits with the serving
/// epoch's record stating the target's modules.
#[test]
fn a_program_update_commits_once_every_replica_takes_the_program() {
    let mut u = Updater::new();
    adopt_serving(&mut u);

    u.take(Input::Apply {
        spec: program_spec(),
        now_ns: 10,
    });
    let (mut programs, others) = programs_of(drain(&mut u));
    assert!(
        others
            .iter()
            .all(|output| !matches!(output, Output::Command(_)))
    );
    assert_eq!(programs.len(), 1);
    let build = programs.remove(0);
    assert_eq!(
        (build.launch(), build.builds(), build.restores()),
        (4, true, false)
    );

    u.take(build.swapped(20));
    let (mut programs, others) = programs_of(drain(&mut u));
    assert!(others.contains(&Output::EpochRecorded {
        epoch: 1,
        record: EpochRecord {
            status: EpochRecordState::Trial,
            modules: "next".to_owned(),
            previous: Some("base".to_owned()),
            generation: Some(1),
        },
        build: None,
    }));
    assert_eq!(programs.len(), 1);
    let install = programs.remove(0);
    assert_eq!(
        (install.launch(), install.builds(), install.restores()),
        (5, false, false)
    );
    assert_eq!(u.stage_of(1), Some(Stage::Switching));
    assert_eq!(u.snapshot().unwrap().form, ChangeForm::Program);

    u.take(install.swapped(30));
    let outputs = drain(&mut u);
    assert!(outputs.contains(&Output::EpochRecorded {
        epoch: 1,
        record: EpochRecord {
            status: EpochRecordState::Serving,
            modules: "next".to_owned(),
            previous: None,
            generation: Some(1),
        },
        build: None,
    }));
    assert_eq!(ended_of(&outputs), Some((Stage::Committed, None, false)));
    assert!(
        outputs
            .iter()
            .all(|output| !matches!(output, Output::Command(_)))
    );
    assert_eq!(u.refusals(), 0);
    assert!(u.check().is_ok());
}

/// A replica's engine that does not take the target's program takes the update back: every
/// replica that took it is restored, a restore that does not end in the serving program is
/// named in the update's failure, and the target is marked unavailable.
#[test]
fn a_replica_that_does_not_take_the_program_rolls_every_replica_back() {
    let mut u = Updater::new();
    adopt_serving(&mut u);
    u.take(Input::Apply {
        spec: program_spec(),
        now_ns: 10,
    });
    let (mut programs, _) = programs_of(drain(&mut u));
    u.take(programs.remove(0).swapped(20));
    let (mut programs, _) = programs_of(drain(&mut u));

    u.take(
        programs
            .remove(0)
            .failed("the engine's connection closed".to_owned(), 30),
    );
    let (mut programs, _) = programs_of(drain(&mut u));
    assert_eq!(programs.len(), 1);
    let restore = programs.remove(0);
    assert_eq!(
        (restore.launch(), restore.builds(), restore.restores()),
        (4, false, true)
    );
    assert_eq!(u.stage_of(1), Some(Stage::Switching));

    u.take(restore.failed("the engine did not answer within 600s".to_owned(), 40));
    let outputs = drain(&mut u);
    assert!(outputs.contains(&Output::EpochRecorded {
        epoch: 1,
        record: EpochRecord {
            status: EpochRecordState::Serving,
            modules: "base".to_owned(),
            previous: None,
            generation: Some(1),
        },
        build: None,
    }));
    let (stage, reason, marked) = ended_of(&outputs).expect("the update ended");
    assert_eq!(stage, Stage::RolledBack);
    assert!(
        marked,
        "a program no replica could keep is marked unavailable"
    );
    let reason = reason.expect("the update failed");
    assert!(
        reason.contains(
            "launch generation 5 did not take the program: the engine's connection closed"
        ),
        "{reason}"
    );
    assert!(
        reason.contains("launch generation 4 was not shown to execute the serving program again")
            && reason.ends_with("the engine did not answer within 600s"),
        "{reason}"
    );
    assert!(u.check().is_ok());
}

/// The first replica's engine that finds the modules computing otherwise on the devices
/// declines the program, and the update goes on as a generation's: every engine prepares.
#[test]
fn a_program_the_first_replica_declines_goes_on_as_a_generation_update() {
    let mut u = Updater::new();
    adopt_serving(&mut u);
    u.take(Input::Apply {
        spec: program_spec(),
        now_ns: 10,
    });
    let (mut programs, _) = programs_of(drain(&mut u));
    assert_eq!(
        u.snapshot().map(|update| update.form),
        Some(ChangeForm::Program)
    );

    u.take(programs.remove(0).declined(20));
    let (programs, others) = programs_of(drain(&mut u));
    assert!(programs.is_empty());
    let prepared: BTreeSet<u64> = others
        .iter()
        .filter_map(|output| match output {
            Output::Command(command)
                if matches!(command.command(), EngineCommand::Prepare { .. }) =>
            {
                Some(command.launch())
            }
            _ => None,
        })
        .collect();
    assert_eq!(prepared, BTreeSet::from([4, 5]));
    assert_eq!(
        u.snapshot().map(|update| update.form),
        Some(ChangeForm::Generation)
    );
    assert_eq!(u.stage_of(1), Some(Stage::Preparing));
}

/// A program update of `gen_spec`'s two replicas (launch 4 on `host-0`, launch 5 on `host-1`)
/// whose target carries the deployment package's source, with a parked standby (launch 8) on
/// `host-2`.
fn program_spec_with_source() -> UpdateConfig {
    UpdateConfig {
        has_package_source: true,
        form: UpdateForm::Program {
            standbys: vec![("host-2".to_owned(), 8)],
        },
        ..gen_spec()
    }
}

/// The source copies among `outputs`, and the others.
fn copies_of(outputs: Vec<Output>) -> (Vec<CopySource>, Vec<Output>) {
    let mut copies = Vec::new();
    let mut others = Vec::new();
    for output in outputs {
        match output {
            Output::CopySource(copy) => copies.push(copy),
            other => others.push(other),
        }
    }
    (copies, others)
}

/// An engine installs a module of the source's digest from its own node's copy, so a program
/// update has every host of its engines (each replica's and the standby's) hold the source, one
/// copy at a time, before the first replica's engine is asked to build; the update then goes on
/// as one without a source does.
#[test]
fn a_program_update_copies_the_source_to_every_host_before_the_first_replica_builds() {
    let mut u = Updater::new();
    adopt_serving(&mut u);
    u.take(Input::Apply {
        spec: program_spec_with_source(),
        now_ns: 10,
    });

    let mut copied_hosts = Vec::new();
    let mut outputs = drain(&mut u);
    let build = loop {
        let (mut copies, others) = copies_of(outputs);
        let (mut programs, _) = programs_of(others);
        if let Some(copy) = copies.pop() {
            assert!(
                copies.is_empty() && programs.is_empty(),
                "a copy goes out alone, with no program before the last copy ended"
            );
            copied_hosts.push(copy.host().to_owned());
            u.take(copy.copied(20));
            outputs = drain(&mut u);
            continue;
        }
        assert_eq!(programs.len(), 1);
        break programs.remove(0);
    };
    assert_eq!(copied_hosts, ["host-0", "host-1", "host-2"]);
    assert_eq!(
        (build.launch(), build.builds(), build.restores()),
        (4, true, false)
    );

    u.take(build.swapped(30));
    let (mut programs, _) = programs_of(drain(&mut u));
    assert_eq!(programs.len(), 1);
    let install = programs.remove(0);
    assert_eq!(
        (install.launch(), install.builds(), install.restores()),
        (5, false, false)
    );
    u.take(install.swapped(40));
    let (_, others) = programs_of(drain(&mut u));
    assert_eq!(ended_of(&others), Some((Stage::Committed, None, false)));
    assert_eq!(u.refusals(), 0);
    assert!(u.check().is_ok());
}

/// A copy of the source that fails abandons the program update before any replica's engine is
/// asked to take the program, naming the copy's failure.
#[test]
fn a_program_update_whose_source_copy_fails_is_abandoned_before_any_program() {
    let mut u = Updater::new();
    adopt_serving(&mut u);
    u.take(Input::Apply {
        spec: program_spec_with_source(),
        now_ns: 10,
    });
    let (mut copies, others) = copies_of(drain(&mut u));
    assert!(programs_of(others).0.is_empty());
    u.take(copies.remove(0).copied(20));

    let (mut copies, others) = copies_of(drain(&mut u));
    assert!(programs_of(others).0.is_empty());
    let copy = copies.remove(0);
    assert_eq!(copy.host(), "host-1");
    u.take(copy.failed("no space left on device".to_owned(), 30));

    let outputs = drain(&mut u);
    assert!(
        outputs
            .iter()
            .all(|output| !matches!(output, Output::Program(_) | Output::CopySource(_)))
    );
    let (stage, reason, _) = ended_of(&outputs).expect("the update ended");
    assert_eq!(stage, Stage::Abandoned);
    assert_eq!(reason.as_deref(), Some("no space left on device"));
    assert_eq!(u.refusals(), 0);
    assert!(u.check().is_ok());
}

/// A retention of epoch 1's weights, whose engines are launches 4 and 5, of which `ended` were
/// reaped already.
fn retain_epoch_one(u: &mut Updater, ended: Vec<u64>) -> Vec<Output> {
    u.take(Input::Retain {
        engines: vec![("engine".to_owned(), 4), ("engine".to_owned(), 5)],
        ended,
        epochs: vec![1],
        hosts: vec!["host-0".to_owned()],
    });
    drain(u)
}

/// The hosts keep an epoch's weights only once each engine of the epoch was proven ended: the
/// one not reaped yet is stopped first, and the retention ends once the host kept them.
#[test]
fn a_retention_keeps_the_weights_once_every_engine_is_proven_ended() {
    let mut u = Updater::new();
    adopt_serving(&mut u);

    let outputs = retain_epoch_one(&mut u, vec![5]);
    let mut stops: Vec<Stop> = outputs
        .into_iter()
        .filter_map(|output| match output {
            Output::Stop(stop) => Some(stop),
            Output::KeepWeights(_) => panic!("weights kept before every engine ended"),
            _ => None,
        })
        .collect();
    assert_eq!(stops.iter().map(Stop::launch).collect::<Vec<_>>(), vec![4]);

    u.take(stops.remove(0).exited(10));
    let mut keeps: Vec<KeepWeights> = drain(&mut u)
        .into_iter()
        .filter_map(|output| match output {
            Output::KeepWeights(keep) => Some(keep),
            _ => None,
        })
        .collect();
    assert_eq!(keeps.len(), 1);
    assert_eq!((keeps[0].host(), keeps[0].epoch()), ("host-0", 1));

    u.take(keeps.remove(0).kept(0, String::new(), 20));
    let outputs = drain(&mut u);
    assert!(outputs.contains(&Output::Retained {
        epochs: vec![1],
        kept: true,
        reason: String::new(),
    }));
    assert_eq!(u.refusals(), 0);
}

/// A stop whose end is unknown proves nothing: no host is asked to keep the epoch's weights or
/// release its storage, and the retention ends saying why.
#[test]
fn a_retention_whose_stop_proves_nothing_releases_no_storage() {
    let mut u = Updater::new();
    adopt_serving(&mut u);

    let outputs = retain_epoch_one(&mut u, Vec::new());
    let stops: Vec<Stop> = outputs
        .into_iter()
        .filter_map(|output| match output {
            Output::Stop(stop) => Some(stop),
            _ => None,
        })
        .collect();
    assert_eq!(stops.len(), 2);
    let mut outputs = Vec::new();
    for stop in stops {
        let launch = stop.launch();
        if launch == 4 {
            u.take(stop.unknown("no node replied in time".to_owned(), 10));
        } else {
            u.take(stop.exited(10));
        }
        outputs.extend(drain(&mut u));
    }
    assert!(
        outputs
            .iter()
            .all(|output| !matches!(output, Output::KeepWeights(_)))
    );
    let reason = outputs
        .iter()
        .find_map(|output| match output {
            Output::Retained {
                kept: false,
                reason,
                ..
            } => Some(reason.clone()),
            _ => None,
        })
        .expect("the retention ended without keeping the weights");
    assert!(reason.contains("launch generation 4"), "{reason}");
}

/// A recovery of replicas 0 and 1, whose engines' first ranks are on `host-0` and `host-1`, at
/// epoch 2, which both hosts publish.
fn recovery_spec() -> UpdateConfig {
    UpdateConfig {
        number: 3,
        nodes: Vec::new(),
        form: UpdateForm::Recovery {
            epoch: 2,
            replicas: vec![(0, "host-0".to_owned()), (1, "host-1".to_owned())],
            hosts: vec!["host-0".to_owned(), "host-1".to_owned()],
        },
        ..gen_spec()
    }
}

/// The effects of a recovery among `outputs`: its starts, its publications, and the others.
fn recovery_effects_of(outputs: Vec<Output>) -> (Vec<Restart>, Vec<Publish>, Vec<Output>) {
    let mut restarts = Vec::new();
    let mut publications = Vec::new();
    let mut others = Vec::new();
    for output in outputs {
        match output {
            Output::Restart(restart) => restarts.push(restart),
            Output::Publish(publish) => publications.push(publish),
            other => others.push(other),
        }
    }
    (restarts, publications, others)
}

/// The snapshot of the update that ended among `outputs`.
fn ended_snapshot(outputs: &[Output]) -> Option<UpdateSnapshot> {
    outputs.iter().find_map(|output| match output {
        Output::UpdateEnded { snapshot, .. } => Some((**snapshot).clone()),
        _ => None,
    })
}

/// Every replica of a recovery starts at its epoch, which is recorded preparing, then serving
/// once every start ended; the engines that started are adopted as serving it, every host
/// publishes it, and the recovery commits once every publication ended.
#[test]
fn a_recovery_commits_once_every_replica_started_and_every_host_published() {
    let mut u = Updater::new();
    adopt_serving(&mut u);

    u.take(Input::Apply {
        spec: recovery_spec(),
        now_ns: 10,
    });
    let (mut restarts, publications, others) = recovery_effects_of(drain(&mut u));
    assert!(publications.is_empty());
    assert!(others.contains(&Output::EpochRecorded {
        epoch: 2,
        record: EpochRecord {
            status: EpochRecordState::Preparing,
            modules: "next".to_owned(),
            previous: None,
            generation: None,
        },
        build: None,
    }));
    assert_eq!(
        restarts
            .iter()
            .map(|restart| (
                restart.replica(),
                restart.host().to_owned(),
                restart.epoch()
            ))
            .collect::<Vec<_>>(),
        vec![(0, "host-0".to_owned(), 2), (1, "host-1".to_owned(), 2)]
    );
    assert_eq!(u.stage_of(3), Some(Stage::Preparing));

    // The operator's decisions move a recovery nowhere.
    u.take(Input::Rollback {
        failure: Failure::new(FailureKind::Decision, "operator".to_owned()),
        now_ns: 15,
    });
    u.take(Input::Commit { now_ns: 16 });
    let _ = drain(&mut u);
    assert_eq!(u.stage_of(3), Some(Stage::Preparing));

    let second = restarts.pop().expect("two starts");
    let first = restarts.pop().expect("two starts");
    u.take(first.started(40, 20));
    let (restarts, publications, others) = recovery_effects_of(drain(&mut u));
    assert!(restarts.is_empty() && publications.is_empty());
    assert!(others.contains(&Output::Adopt {
        host: "host-0".to_owned(),
        group: "engine".to_owned(),
        rank: 0,
        launch: 40,
        epoch: Some(2),
    }));
    assert_eq!(u.stage_of(3), Some(Stage::Preparing));

    u.take(second.started(41, 30));
    let (_, publications, others) = recovery_effects_of(drain(&mut u));
    assert!(others.contains(&Output::EpochRecorded {
        epoch: 2,
        record: EpochRecord {
            status: EpochRecordState::Serving,
            modules: "next".to_owned(),
            previous: None,
            generation: None,
        },
        build: None,
    }));
    assert!(others.contains(&Output::Route {
        epoch: 2,
        share: WHOLE
    }));
    assert_eq!(publications.len(), 2);
    assert_eq!(u.stage_of(3), Some(Stage::Committed));
    assert_eq!(u.epochs()[&2].status, EpochRecordState::Serving);

    let mut publications = publications.into_iter();
    let published = publications.next().expect("two publications");
    let refused = publications.next().expect("two publications");
    u.take(published.published(40));
    assert!(ended_snapshot(&drain(&mut u)).is_none());
    u.take(refused.failed("no claim of the deployment".to_owned(), 50));
    let snapshot = ended_snapshot(&drain(&mut u)).expect("the recovery ended");
    assert_eq!(snapshot.stage, Stage::Committed);
    assert!(snapshot.form == ChangeForm::Recovery && snapshot.failure.is_none());
    assert_eq!(snapshot.publish_failed.len(), 1);
    assert_eq!(u.refusals(), 0);
    assert!(u.check().is_ok());
}

/// A replica whose engine does not start serves nothing and is the recovery's failure, while
/// the replica that started serves the epoch; when no replica starts, the epoch is released and
/// the recovery abandoned, publishing nothing.
#[test]
fn a_failed_start_is_the_recoverys_failure() {
    let mut u = Updater::new();
    adopt_serving(&mut u);
    u.take(Input::Apply {
        spec: recovery_spec(),
        now_ns: 10,
    });
    let (mut restarts, _, _) = recovery_effects_of(drain(&mut u));
    let second = restarts.pop().expect("two starts");
    let first = restarts.pop().expect("two starts");
    u.take(first.failed("no device is free".to_owned(), 20));
    u.take(second.started(41, 30));
    let (_, publications, _) = recovery_effects_of(drain(&mut u));
    assert_eq!(publications.len(), 2);
    for publication in publications {
        u.take(publication.published(40));
    }
    let snapshot = ended_snapshot(&drain(&mut u)).expect("the recovery ended");
    assert_eq!(snapshot.stage, Stage::Committed);
    let failure = snapshot
        .failure
        .expect("the failed start is the recovery's failure");
    assert_eq!(failure.kind, FailureKind::SpawnFailed);
    assert!(
        failure.reason.contains("no device is free"),
        "{}",
        failure.reason
    );
    assert_eq!(snapshot.unserved, vec![(0, "no device is free".to_owned())]);

    let mut u = Updater::new();
    adopt_serving(&mut u);
    u.take(Input::Apply {
        spec: recovery_spec(),
        now_ns: 10,
    });
    let (restarts, _, _) = recovery_effects_of(drain(&mut u));
    for restart in restarts {
        u.take(restart.failed("the node refused".to_owned(), 20));
    }
    let (_, publications, others) = recovery_effects_of(drain(&mut u));
    assert!(publications.is_empty());
    assert!(others.contains(&Output::EpochRecorded {
        epoch: 2,
        record: EpochRecord {
            status: EpochRecordState::Released,
            modules: "next".to_owned(),
            previous: None,
            generation: None,
        },
        build: None,
    }));
    assert!(!others.contains(&Output::Route {
        epoch: 2,
        share: WHOLE
    }));
    assert_eq!(
        ended_of(&others).map(|(stage, _, unavailable)| (stage, unavailable)),
        Some((Stage::Abandoned, false))
    );
    assert!(u.check().is_ok());
}

/// Once a program update committed, every parked standby installs the target's program, and a
/// promoted standby executes the replica's serving program: each is an effect whose end the
/// updater takes.
#[test]
fn standbys_take_programs_through_the_updater() {
    let mut u = Updater::new();
    adopt_serving(&mut u);
    u.take(Input::Apply {
        spec: UpdateConfig {
            form: UpdateForm::Program {
                standbys: vec![("host-0".to_owned(), 8)],
            },
            ..gen_spec()
        },
        now_ns: 10,
    });
    let (mut programs, _) = programs_of(drain(&mut u));
    u.take(programs.remove(0).swapped(20));
    let (mut programs, _) = programs_of(drain(&mut u));
    u.take(programs.remove(0).swapped(30));
    let (mut programs, others) = programs_of(drain(&mut u));
    assert_eq!(ended_of(&others), Some((Stage::Committed, None, false)));
    assert_eq!(programs.len(), 1);
    let standby = programs.remove(0);
    assert_eq!(
        (standby.launch(), standby.builds(), standby.restores()),
        (8, false, false)
    );
    u.take(standby.failed("the standby is gone".to_owned(), 40));
    assert!(drain(&mut u).is_empty());
    assert_eq!(u.refusals(), 0);

    u.take(Input::PromoteStandby {
        host: "host-0".to_owned(),
        group: "engine".to_owned(),
        rank: 0,
        launch: 9,
        program: true,
    });
    let (mut programs, others) = programs_of(drain(&mut u));
    assert!(
        others
            .iter()
            .any(|output| matches!(output, Output::Command(_)))
    );
    assert_eq!(programs.len(), 1);
    let promoted = programs.remove(0);
    assert_eq!(
        (promoted.launch(), promoted.builds(), promoted.restores()),
        (9, false, true)
    );
    u.take(promoted.swapped(50));
    assert!(drain(&mut u).is_empty());
    assert_eq!(u.refusals(), 0);
    assert!(u.check().is_ok());
}

/// Builds a single-node epoch update specification targeting `target_epoch` (launch 10 on `host-0`).
fn epoch_spec(number: u64, target_epoch: u64, share: u32, relaunch: bool) -> UpdateConfig {
    UpdateConfig {
        number,
        digest: format!("d{number}"),
        serving_epoch: 1,
        group: "engine".to_owned(),
        target_modules: "next".to_owned(),
        has_package_source: false,
        nodes: vec![Node::new(
            "host-0".to_owned(),
            0,
            4,
            4,
            vec![WorkerId {
                group: "model".to_owned(),
                rank: 0,
            }],
            "L0".to_owned(),
            1,
        )],
        trial_ns: 1_000,
        form: UpdateForm::Epoch(Box::new(EpochPlan {
            epoch: target_epoch,
            modules: "next".to_owned(),
            launches: vec![Node::new(
                "host-0".to_owned(),
                0,
                10,
                10,
                vec![WorkerId {
                    group: "model".to_owned(),
                    rank: 0,
                }],
                "L0".to_owned(),
                target_epoch,
            )],
            recompute: false,
            share,
            complete: false,
            relaunch,
            target_layouts: vec!["L0".to_owned()],
            bystanders: Vec::new(),
        })),
    }
}

/// Drives an epoch update on `u` from `Apply` through `HoldSanitizer`, `Spawn`, `Claim`, `Parked`,
/// `Serving`, and (when `share == WHOLE`) `Drained` until it enters `Stage::Trial`.
fn epoch_to_trial(u: &mut Updater, spec: UpdateConfig) {
    let previous_nodes: Vec<(String, u64, u64)> = spec
        .nodes
        .iter()
        .map(|node| (node.host.clone(), node.launch, node.epoch))
        .collect();
    let (target_epoch, share, target_launches): (u64, u32, Vec<(String, u64)>) = match &spec.form {
        UpdateForm::Epoch(plan) => (
            plan.epoch,
            plan.share,
            plan.launches
                .iter()
                .map(|launch| (launch.host.clone(), launch.launch))
                .collect(),
        ),
        _ => panic!("expected epoch spec"),
    };
    u.take(Input::Apply { spec, now_ns: 10 });
    let mut outputs = drain(u);

    // Complete HoldSanitizer(held = true), Spawn, Claim(prepare) in order.
    let mut t = 20u64;
    loop {
        let mut stepped = false;
        for out in outputs.drain(..) {
            match out {
                Output::HoldSanitizer(h) => {
                    assert!(h.held());
                    u.take(h.done(t));
                    t += 10;
                    stepped = true;
                }
                Output::Spawn(s) => {
                    u.take(s.started(t));
                    t += 10;
                    stepped = true;
                }
                Output::Claim(c) => {
                    u.take(c.claimed(t));
                    t += 10;
                    stepped = true;
                }
                _ => {}
            }
        }
        if !stepped {
            break;
        }
        outputs = drain(u);
    }

    // Every target parks -> Updater switches (Promote).
    u.take(Input::Events {
        events: target_launches
            .iter()
            .map(|(host, launch)| EngineEvent::Report {
                host: host.clone(),
                launch: *launch,
                report: EngineReport::Parked {
                    generation: 2,
                    shares_regions: Some(true),
                },
            })
            .collect(),
        now_ns: t,
    });
    let _ = drain(u);
    t += 10;

    // Every target reports Serving.
    u.take(Input::Events {
        events: target_launches
            .iter()
            .map(|(host, launch)| EngineEvent::Report {
                host: host.clone(),
                launch: *launch,
                report: EngineReport::Serving { generation: 2 },
            })
            .collect(),
        now_ns: t,
    });
    let _ = drain(u);
    t += 10;

    if share == WHOLE {
        // Every previous engine reports Drained -> Trial.
        u.take(Input::Events {
            events: previous_nodes
                .iter()
                .map(|(host, launch, epoch)| EngineEvent::Report {
                    host: host.clone(),
                    launch: *launch,
                    report: EngineReport::Drained { epoch: *epoch },
                })
                .collect(),
            now_ns: t,
        });
        let _ = drain(u);
    }
    assert_eq!(u.in_flight().map(|(_, s)| s), Some(Stage::Trial));
    assert_eq!(u.epochs()[&target_epoch].status, EpochRecordState::Trial);
}

/// A failed revocation during epoch rollback must not livelock: the updater retains the unproven
/// target epoch's storage (`storage_kept` non-empty, target epoch not retired), releases the held
/// sanitizer, settles to `RolledBack`, becomes quiescent once all tickets finish, and accepts a
/// subsequent update.
#[test]
fn failed_revoke_during_epoch_rollback_retains_storage_and_settles_without_livelock() {
    let mut u = Updater::new();
    adopt_serving(&mut u);
    assert!(u.is_quiescent());

    epoch_to_trial(&mut u, epoch_spec(1, 2, WHOLE, false));
    assert!(!u.is_quiescent());

    // Roll back from Trial: previous engine returns to Serving, target drains, Updater stops target.
    u.take(Input::Rollback {
        failure: Failure::new(FailureKind::Decision, "operator".to_owned()),
        now_ns: 100,
    });
    let _ = drain(&mut u);

    u.take(Input::Events {
        events: vec![
            EngineEvent::Report {
                host: "host-0".to_owned(),
                launch: 4,
                report: EngineReport::Serving { generation: 1 },
            },
            EngineEvent::Report {
                host: "host-0".to_owned(),
                launch: 10,
                report: EngineReport::Drained { epoch: 2 },
            },
        ],
        now_ns: 110,
    });
    let outputs = drain(&mut u);
    let stop = outputs
        .into_iter()
        .find_map(|o| match o {
            Output::Stop(s) => Some(s),
            _ => None,
        })
        .expect("rollback stops target engine");
    assert_eq!(stop.launch(), 10);

    // Stop ends without proof -> Updater asks for Revoke of launch 10.
    u.take(stop.unknown("node unreachable".to_owned(), 120));
    let outputs = drain(&mut u);
    let revoke = outputs
        .into_iter()
        .find_map(|o| match o {
            Output::Revoke(r) => Some(r),
            _ => None,
        })
        .expect("unproven stop during rollback requests Revoke");
    assert_eq!((revoke.launch(), revoke.epoch()), (10, 2));

    // Revoke itself fails -> Updater must NOT stay stuck waiting; it keeps epoch 2 out of retire,
    // runs the rollback claims, releases the held sanitizer, and settles to RolledBack.
    u.take(revoke.failed("storage server timeout".to_owned(), 130));
    let mut outputs = drain(&mut u);
    let mut release_sanitizers = Vec::new();
    let mut ended = None;
    let mut t = 140u64;
    loop {
        let mut claims = Vec::new();
        for out in outputs.drain(..) {
            match out {
                Output::Claim(c) => {
                    assert!(
                        !c.retire().contains(&2),
                        "unproven target epoch 2 must not be retired: {:?}",
                        c.retire()
                    );
                    claims.push(c);
                }
                Output::HoldSanitizer(h) => {
                    assert!(!h.held(), "rollback settlement releases held sanitizer");
                    release_sanitizers.push(h);
                }
                Output::UpdateEnded { snapshot, .. } => {
                    ended = Some(*snapshot);
                }
                _ => {}
            }
        }
        if claims.is_empty() {
            break;
        }
        for c in claims {
            u.take(c.claimed(t));
            t += 10;
        }
        outputs = drain(&mut u);
    }

    let snap = ended.expect("rollback must settle even when Revoke fails");
    assert_eq!(snap.stage, Stage::RolledBack);
    assert!(
        snap.storage_kept
            .iter()
            .any(|msg| msg.contains("storage server timeout")),
        "revocation failure must be recorded in storage_kept: {:?}",
        snap.storage_kept
    );
    assert!(
        snap.storage_kept.iter().any(|msg| msg.contains("epoch 2")),
        "unproven epoch 2 must be recorded in storage_kept: {:?}",
        snap.storage_kept
    );
    assert!(!release_sanitizers.is_empty());
    // Still not quiescent while the sanitizer-release ticket is awaited.
    assert!(!u.is_quiescent());
    for h in release_sanitizers {
        u.take(h.done(t));
        t += 10;
    }
    let _ = drain(&mut u);
    assert!(u.is_quiescent());
    assert!(u.check().is_ok());

    // Subsequent update is accepted cleanly (no livelock).
    u.take(Input::Apply {
        spec: gen_spec(),
        now_ns: t,
    });
    assert_eq!(u.in_flight(), Some((1, Stage::Preparing)));
    assert!(u.check().is_ok());
}

/// The serving engine of epoch 1 that `epoch_spec`'s updates move from, as the backend states the
/// layout that serves for a retirement.
fn serving_node() -> Node {
    Node::new(
        "host-0".to_owned(),
        0,
        4,
        4,
        vec![WorkerId {
            group: "model".to_owned(),
            rank: 0,
        }],
        "L0".to_owned(),
        1,
    )
}

/// Abandons the epoch update to epoch 2 (target launch 10) before its target parks, with the
/// target's stop ending without proof, and takes every effect it asks; returns the time reached.
/// The update ends with epoch 2's storage held for the target.
fn abandon_with_unproven_target(u: &mut Updater) -> u64 {
    u.take(Input::Apply {
        spec: epoch_spec(1, 2, WHOLE, false),
        now_ns: 10,
    });
    let mut outputs = drain(u);
    let mut t = 20u64;
    let mut stop = None;
    let mut released = Vec::new();
    let mut ended = None;
    let mut abandoned = false;
    loop {
        let mut stepped = false;
        for out in outputs.drain(..) {
            match out {
                Output::HoldSanitizer(h) if h.held() => u.take(h.done(t)),
                Output::HoldSanitizer(h) => released.push(h),
                Output::Spawn(s) => u.take(s.started(t)),
                Output::Claim(c) => {
                    assert!(
                        !c.retire().contains(&2),
                        "no claim retires the epoch an unproven target may use: {:?}",
                        c.retire()
                    );
                    u.take(c.claimed(t));
                }
                Output::Stop(s) => stop = Some(s),
                Output::UpdateEnded {
                    stage, snapshot, ..
                } => ended = Some((stage, *snapshot)),
                _ => continue,
            }
            t += 10;
            stepped = true;
        }
        if !abandoned && u.in_flight() == Some((1, Stage::Preparing)) && !stepped {
            abandoned = true;
            u.take(Input::Rollback {
                failure: Failure::new(FailureKind::Decision, "operator".to_owned()),
                now_ns: t,
            });
            stepped = true;
        }
        if let Some(s) = stop.take() {
            assert_eq!(s.launch(), 10);
            u.take(s.unknown("the target's process did not end in time".to_owned(), t));
            stepped = true;
        }
        if !stepped {
            break;
        }
        outputs = drain(u);
    }
    let (stage, snapshot) = ended.expect("the abandoned update ends");
    assert_eq!(stage, Stage::Abandoned);
    assert!(
        snapshot
            .storage_kept
            .iter()
            .any(|kept| kept.contains("epoch 2")),
        "{:?}",
        snapshot.storage_kept
    );
    for h in released {
        u.take(h.done(t));
    }
    let _ = drain(u);
    t
}

/// The exit of the engine of launch `launch`, which its node reaped, at `now_ns`.
fn exit_of(launch: u64, now_ns: u64) -> Input {
    Input::Events {
        events: vec![EngineEvent::Exit {
            host: "host-0".to_owned(),
            launch,
            status: "exit status: 1".to_owned(),
            reason: String::new(),
        }],
        now_ns,
    }
}

/// The storage of an abandoned epoch update's target whose stop proved nothing stays held past
/// the update, and is retired once the target's exit proves it ended, though no update is in
/// flight then: the exit names the epoch retirable, and the serving layout the backend states
/// retires it by claims of its own, during which no update starts. A daemon's next image that
/// takes over the storage held frees it as the image that held it would have.
#[test]
fn an_abandoned_epoch_is_retired_once_its_unproven_target_exits_with_no_update_in_flight() {
    let mut u = Updater::new();
    adopt_serving(&mut u);
    let t = abandon_with_unproven_target(&mut u);
    assert!(u.is_quiescent());
    assert_eq!(u.held(), [(2, 10)]);
    assert!(u.retiring().is_empty());

    // The daemon's next image takes over what this one held, and nothing else.
    let mut next = Updater::new();
    next.take(Input::Adopt {
        records: u.epochs().into_iter().collect(),
        unavailable: Vec::new(),
        retire: u.retiring().to_vec(),
        held: u.held().to_vec(),
    });
    let _ = drain(&mut next);
    assert_eq!(next.held(), [(2, 10)]);

    // The target's process exits while no update is in flight: its end is proven, and epoch 2
    // awaits retirement.
    next.take(exit_of(10, t));
    assert_eq!(
        drain(&mut next),
        vec![Output::Retirable { epochs: vec![2] }]
    );
    assert!(next.held().is_empty());
    assert_eq!(next.retiring(), [2]);

    // The backend states the layout that serves: epoch 1 claims its host, retiring epoch 2.
    next.take(Input::Retire {
        nodes: vec![serving_node()],
        hosts: vec!["host-0".to_owned()],
    });
    let mut outputs = drain(&mut next);
    assert_eq!(outputs.len(), 1, "{outputs:?}");
    let Some(Output::Claim(claim)) = outputs.pop() else {
        panic!("the retirement claims its host");
    };
    assert_eq!(claim.host(), "host-0");
    assert_eq!(claim.epoch(), 1);
    assert_eq!(claim.retire(), [2]);
    assert!(!next.is_quiescent());

    // No update starts while the retirement's claims are in flight.
    next.take(Input::Apply {
        spec: epoch_spec(2, 3, WHOLE, false),
        now_ns: t + 10,
    });
    assert_eq!(drain(&mut next), vec![Output::RefusedInProgress]);
    assert!(next.in_flight().is_none());

    // The host retires epoch 2: its storage returns, and nothing awaits retirement.
    next.take(claim.claimed(t + 20));
    let outputs = drain(&mut next);
    assert!(
        outputs.contains(&Output::Retired {
            epochs: vec![2],
            retired: true,
            reason: String::new(),
        }),
        "{outputs:?}"
    );
    assert!(next.retiring().is_empty());
    assert!(next.is_quiescent());
    assert_eq!(next.refusals(), 0);
    assert!(next.check().is_ok());
}

/// A retirement whose claim a host refuses leaves the epochs awaiting retirement, and the next
/// epoch update's first claim retires them; a retirement stated while an update is in flight
/// changes nothing.
#[test]
fn a_refused_retirement_leaves_the_epoch_to_the_next_epoch_update() {
    let mut u = Updater::new();
    adopt_serving(&mut u);
    let t = abandon_with_unproven_target(&mut u);
    u.take(exit_of(10, t));
    let _ = drain(&mut u);
    assert_eq!(u.retiring(), [2]);

    u.take(Input::Retire {
        nodes: vec![serving_node()],
        hosts: vec!["host-0".to_owned()],
    });
    let Some(Output::Claim(claim)) = drain(&mut u).pop() else {
        panic!("the retirement claims its host");
    };
    u.take(claim.refused("the Storage Server refused the claim".to_owned(), t + 10));
    let outputs = drain(&mut u);
    assert!(
        outputs.iter().any(|out| matches!(
            out,
            Output::Retired { epochs, retired: false, reason }
                if epochs == &[2] && reason.contains("refused the claim")
        )),
        "{outputs:?}"
    );
    assert_eq!(u.retiring(), [2]);
    assert!(u.is_quiescent());

    // The next epoch update's first claim retires epoch 2; a retirement stated meanwhile
    // changes nothing.
    let mut spec = epoch_spec(2, 3, WHOLE, false);
    if let UpdateForm::Epoch(plan) = &mut spec.form {
        plan.launches[0].launch = 11;
        plan.launches[0].head = 11;
    }
    u.take(Input::Apply {
        spec,
        now_ns: t + 20,
    });
    let mut outputs = drain(&mut u);
    u.take(Input::Retire {
        nodes: vec![serving_node()],
        hosts: vec!["host-0".to_owned()],
    });
    assert!(drain(&mut u).is_empty());
    let mut first_claim = None;
    while first_claim.is_none() {
        let mut stepped = false;
        for out in outputs.drain(..) {
            match out {
                Output::HoldSanitizer(h) => u.take(h.done(t)),
                Output::Spawn(s) => u.take(s.started(t)),
                Output::Claim(c) => {
                    first_claim = Some(c);
                    break;
                }
                _ => continue,
            }
            stepped = true;
        }
        if first_claim.is_none() {
            assert!(stepped, "the epoch update claims its target epoch");
            outputs = drain(&mut u);
        }
    }
    let claim = first_claim.expect("the first claim");
    assert_eq!(claim.epoch(), 3);
    assert_eq!(claim.retire(), [2]);
    assert!(u.retiring().is_empty());
    assert_eq!(u.refusals(), 0);
}

/// A late `Publish::failed` from an earlier committed epoch update must not pollute a subsequent
/// active epoch update or recovery with `publish_failed`.
#[test]
fn stale_publish_failure_from_earlier_epoch_does_not_pollute_next_update() {
    let mut u = Updater::new();
    adopt_serving(&mut u);

    epoch_to_trial(&mut u, epoch_spec(1, 2, WHOLE, false));
    u.take(Input::Commit { now_ns: 100 });
    let mut outputs = drain(&mut u);

    let mut delayed_publish: Option<Publish> = None;
    let mut t = 110u64;
    loop {
        let mut stepped = false;
        for out in outputs.drain(..) {
            match out {
                Output::Publish(p) => {
                    delayed_publish = Some(p);
                }
                Output::Stop(s) => {
                    u.take(s.exited(t));
                    t += 10;
                    stepped = true;
                }
                Output::Claim(c) => {
                    u.take(c.claimed(t));
                    t += 10;
                    stepped = true;
                }
                _ => {}
            }
        }
        if !stepped {
            break;
        }
        outputs = drain(&mut u);
    }
    assert_eq!(u.stage_of(1), Some(Stage::Committed));
    let delayed_publish = delayed_publish.expect("commit emitted Publish for epoch 2");
    assert_eq!(delayed_publish.epoch(), 2);
    // The delayed Publish ticket is still awaited, so the updater is not yet quiescent.
    assert!(!u.is_quiescent());

    // Start a Recovery for epoch 3 (or a new epoch update) while epoch 2's Publish is still in flight.
    let mut rec = recovery_spec();
    rec.number = 2;
    if let UpdateForm::Recovery { ref mut epoch, .. } = rec.form {
        *epoch = 3;
    }
    u.take(Input::Apply {
        spec: rec,
        now_ns: t,
    });
    let _ = drain(&mut u);
    assert_eq!(u.in_flight(), Some((2, Stage::Preparing)));

    // Now the stale Publish for epoch 2 fails: must not record into Recovery #2 (epoch 3).
    u.take(delayed_publish.failed("stale node timeout".to_owned(), t + 10));
    let _ = drain(&mut u);
    let snap = u.snapshot().expect("recovery is active");
    assert!(
        snap.publish_failed.is_empty(),
        "stale Publish failure from epoch 2 must not pollute recovery for epoch 3: {:?}",
        snap.publish_failed
    );
    assert_eq!(u.refusals(), 0);
    assert!(u.check().is_ok());
}

/// When `KeepWeights::kept` reports a non-empty `refused` reason, retention must end with
/// `kept: false` naming the refusal rather than reporting success.
#[test]
fn retention_fails_when_keep_weights_reports_refused_reason() {
    let mut u = Updater::new();
    adopt_serving(&mut u);
    assert!(u.is_quiescent());

    let outputs = retain_epoch_one(&mut u, vec![4, 5]);
    assert!(!u.is_quiescent());
    let keep = outputs
        .into_iter()
        .find_map(|o| match o {
            Output::KeepWeights(k) => Some(k),
            _ => None,
        })
        .expect("retention emitted KeepWeights");

    u.take(keep.kept(0, "host storage full".to_owned(), 20));
    let outputs = drain(&mut u);
    let retained = outputs.into_iter().find_map(|o| match o {
        Output::Retained { kept, reason, .. } => Some((kept, reason)),
        _ => None,
    });
    let (kept, reason) = retained.expect("retention ended");
    assert!(!kept, "non-empty refused must fail retention");
    assert!(reason.contains("host storage full"), "{reason}");
    assert!(u.is_quiescent());
    assert!(u.check().is_ok());
}

/// Exercises part-share epoch `Steer` (500 -> WHOLE), target loss + `Relaunch` on trial, and
/// verifies that a generation node exiting during rollback is recorded in `unserved`.
#[test]
fn epoch_steer_and_target_relaunch_and_generation_rollback_exit_unserved() {
    let mut u = Updater::new();
    adopt_serving(&mut u);

    // Part-share (500) epoch update enters Trial with previous epoch still serving.
    epoch_to_trial(&mut u, epoch_spec(1, 2, 500, true));

    // Target 10 crashes during Trial -> plan.relaunch == true emits Relaunch + TargetLost.
    u.take(Input::Events {
        events: vec![EngineEvent::Exit {
            host: "host-0".to_owned(),
            launch: 10,
            status: "signal: 9".to_owned(),
            reason: "oom".to_owned(),
        }],
        now_ns: 100,
    });
    let outputs = drain(&mut u);
    assert!(outputs.contains(&Output::TargetLost {
        update: 1,
        launch: 10,
        epoch: 2,
    }));
    let relaunch = outputs
        .into_iter()
        .find_map(|o| match o {
            Output::Relaunch(r) => Some(r),
            _ => None,
        })
        .expect("relaunching plan emits Relaunch");
    u.take(relaunch.started(11, 110));
    let _ = drain(&mut u);

    // Steer share from 500 to WHOLE -> emits Route(WHOLE) and drains previous epoch 4.
    u.take(Input::Steer {
        recompute: true,
        share: WHOLE,
        now_ns: 120,
    });
    let outputs = drain(&mut u);
    assert!(outputs.contains(&Output::Route {
        epoch: 2,
        share: WHOLE,
    }));
    assert!(outputs.iter().any(|o| matches!(
        o,
        Output::Command(c) if c.launch() == 4 && matches!(c.command(), EngineCommand::Drain { .. })
    )));
    assert!(u.check().is_ok());

    // Generation rollback where node 5 crashes during rollback records launch 5 as unserved.
    let mut g = Updater::new();
    generation_on_trial(&mut g);
    g.take(Input::Rollback {
        failure: Failure::new(FailureKind::Decision, "op".to_owned()),
        now_ns: 40,
    });
    let _ = drain(&mut g);
    g.take(Input::Events {
        events: vec![
            EngineEvent::Report {
                host: "host-0".to_owned(),
                launch: 4,
                report: EngineReport::RolledBack {
                    reason: "rollback requested".to_owned(),
                    update: 1,
                },
            },
            EngineEvent::Exit {
                host: "host-1".to_owned(),
                launch: 5,
                status: "exit status: 1".to_owned(),
                reason: "crashed".to_owned(),
            },
        ],
        now_ns: 50,
    });
    let outputs = drain(&mut g);
    let snap = ended_snapshot(&outputs).expect("generation rollback settled");
    assert_eq!(snap.stage, Stage::RolledBack);
    assert_eq!(snap.unserved.len(), 1);
    assert_eq!(snap.unserved[0].0, 5);
    assert!(
        snap.unserved[0].1.contains("crashed"),
        "{}",
        snap.unserved[0].1
    );
    assert!(g.check().is_ok());
}

#[test]
fn untagged_zero_update_reports_are_ignored_while_faults_still_apply() {
    let mut u = Updater::new();
    adopt_serving(&mut u);
    u.take(Input::Apply {
        spec: gen_spec(),
        now_ns: 10,
    });
    let _ = drain(&mut u);
    assert_eq!(u.in_flight(), Some((1, Stage::Preparing)));

    // Untagged (`update: 0`) Prepared and PrepareFailed reports must not advance or abandon
    // update 1.
    u.take(Input::Events {
        events: vec![
            EngineEvent::Report {
                host: "host-0".to_owned(),
                launch: 4,
                report: EngineReport::Prepared {
                    generation: 2,
                    uncompared: Vec::new(),
                    update: 0,
                },
            },
            EngineEvent::Report {
                host: "host-1".to_owned(),
                launch: 5,
                report: EngineReport::PrepareFailed {
                    reason: "untagged".to_owned(),
                    update: 0,
                },
            },
        ],
        now_ns: 15,
    });
    assert!(drain(&mut u).is_empty());
    assert_eq!(u.in_flight(), Some((1, Stage::Preparing)));

    // Matching tag advances to Switching; untagged Switched and RolledBack are ignored.
    u.take(Input::Events {
        events: vec![
            EngineEvent::Report {
                host: "host-0".to_owned(),
                launch: 4,
                report: EngineReport::Prepared {
                    generation: 2,
                    uncompared: Vec::new(),
                    update: 1,
                },
            },
            EngineEvent::Report {
                host: "host-1".to_owned(),
                launch: 5,
                report: EngineReport::Prepared {
                    generation: 2,
                    uncompared: Vec::new(),
                    update: 1,
                },
            },
        ],
        now_ns: 20,
    });
    let _ = drain(&mut u);
    assert_eq!(u.in_flight(), Some((1, Stage::Switching)));

    u.take(Input::Events {
        events: vec![
            EngineEvent::Report {
                host: "host-0".to_owned(),
                launch: 4,
                report: EngineReport::Switched {
                    generation: 2,
                    update: 0,
                },
            },
            EngineEvent::Report {
                host: "host-1".to_owned(),
                launch: 5,
                report: EngineReport::RolledBack {
                    reason: "untagged".to_owned(),
                    update: 0,
                },
            },
        ],
        now_ns: 25,
    });
    assert!(drain(&mut u).is_empty());
    assert_eq!(u.in_flight(), Some((1, Stage::Switching)));

    // Untagged `EngineReport::Fault` carries no update tag and still triggers rollback.
    u.take(Input::Events {
        events: vec![EngineEvent::Report {
            host: "host-0".to_owned(),
            launch: 4,
            report: EngineReport::Fault(Failure::new(
                FailureKind::Fault,
                "engine fault".to_owned(),
            )),
        }],
        now_ns: 30,
    });
    let outputs = drain(&mut u);
    assert!(outputs.iter().any(|o| matches!(
        o,
        Output::Command(c) if matches!(c.command(), EngineCommand::Rollback { update: 1, .. })
    )));
    assert!(u.check().is_ok());
}

/// Helper: drives an epoch update to `Stage::Switching (!back)` with the target serving and the
/// previous engine sent `Drain` (not yet drained).
fn epoch_to_draining_switch(u: &mut Updater, spec: UpdateConfig, shares_regions: Option<bool>) {
    u.take(Input::Apply { spec, now_ns: 10 });
    let mut outputs = drain(u);
    let mut t = 20u64;
    loop {
        let mut stepped = false;
        for out in outputs.drain(..) {
            match out {
                Output::HoldSanitizer(h) => {
                    assert!(h.held());
                    u.take(h.done(t));
                    t += 10;
                    stepped = true;
                }
                Output::Spawn(s) => {
                    u.take(s.started(t));
                    t += 10;
                    stepped = true;
                }
                Output::Claim(c) => {
                    u.take(c.claimed(t));
                    t += 10;
                    stepped = true;
                }
                _ => {}
            }
        }
        if !stepped {
            break;
        }
        outputs = drain(u);
    }

    // Target parks -> Updater enters Switching and promotes target.
    u.take(Input::Events {
        events: vec![EngineEvent::Report {
            host: "host-0".to_owned(),
            launch: 10,
            report: EngineReport::Parked {
                generation: 2,
                shares_regions,
            },
        }],
        now_ns: t,
    });
    let _ = drain(u);
    t += 10;

    // Target serves -> Updater sends Drain to previous engine (launch 4) and stays in Switching.
    u.take(Input::Events {
        events: vec![EngineEvent::Report {
            host: "host-0".to_owned(),
            launch: 10,
            report: EngineReport::Serving { generation: 2 },
        }],
        now_ns: t,
    });
    let outputs = drain(u);
    assert!(outputs.iter().any(|o| matches!(
        o,
        Output::Command(c) if c.launch() == 4 && matches!(c.command(), EngineCommand::Drain { .. })
    )));
    assert_eq!(u.in_flight(), Some((1, Stage::Switching)));
}

#[test]
fn rollback_during_epoch_switching_takes_effect_immediately_and_promotes_undrained_previous() {
    let mut u = Updater::new();
    adopt_serving(&mut u);
    let mut spec = epoch_spec(1, 2, WHOLE, false);
    if let UpdateForm::Epoch(ref mut plan) = spec.form {
        plan.launches[0].layout = "L1".to_owned();
        plan.target_layouts = vec!["L1".to_owned()];
    }
    epoch_to_draining_switch(&mut u, spec, Some(false));

    // Rollback arrives while previous engine (launch 4) is still draining and never sends Drained.
    // It must take effect immediately (`back == true`) and promote launch 4 back to serving right
    // away without waiting for `Drained`.
    u.take(Input::Rollback {
        failure: Failure::new(FailureKind::Decision, "operator".to_owned()),
        now_ns: 100,
    });
    let outputs = drain(&mut u);
    assert!(
        u.active().is_some_and(|m| m.back),
        "rollback in Switching must take effect immediately instead of deferring"
    );
    assert!(
        outputs.iter().any(|o| matches!(
            o,
            Output::Command(c)
                if c.launch() == 4 && matches!(c.command(), EngineCommand::Promote { .. })
        )),
        "undrained previous engine must be promoted immediately on switch rollback: {outputs:?}"
    );
    assert_eq!(u.epochs()[&2].status, EpochRecordState::Released);

    // Previous engine resumes Serving directly (no Drained ever arrived) -> target drains and
    // stops -> rollback settles cleanly.
    u.take(Input::Events {
        events: vec![EngineEvent::Report {
            host: "host-0".to_owned(),
            launch: 4,
            report: EngineReport::Serving { generation: 1 },
        }],
        now_ns: 110,
    });
    let outputs = drain(&mut u);
    assert!(outputs.iter().any(|o| matches!(
        o,
        Output::Command(c) if c.launch() == 10 && matches!(c.command(), EngineCommand::Drain { .. })
    )));

    u.take(Input::Events {
        events: vec![EngineEvent::Report {
            host: "host-0".to_owned(),
            launch: 10,
            report: EngineReport::Drained { epoch: 2 },
        }],
        now_ns: 120,
    });
    let mut outputs = drain(&mut u);
    let mut t = 130u64;
    let mut settled = None;
    loop {
        let mut stepped = false;
        for out in outputs.drain(..) {
            match out {
                Output::Stop(s) => {
                    u.take(s.exited(t));
                    t += 10;
                    stepped = true;
                }
                Output::Claim(c) => {
                    u.take(c.claimed(t));
                    t += 10;
                    stepped = true;
                }
                Output::HoldSanitizer(h) => {
                    u.take(h.done(t));
                    t += 10;
                    stepped = true;
                }
                Output::UpdateEnded { snapshot, .. } => settled = Some(*snapshot),
                _ => {}
            }
        }
        if !stepped {
            break;
        }
        outputs = drain(&mut u);
    }
    assert_eq!(settled.map(|s| s.stage), Some(Stage::RolledBack));
    assert_eq!(u.in_flight(), None);

    // A subsequent update must be accepted rather than permanently rejected.
    u.take(Input::Apply {
        spec: epoch_spec(2, 3, WHOLE, false),
        now_ns: t,
    });
    let _ = drain(&mut u);
    assert_eq!(u.in_flight(), Some((2, Stage::Preparing)));
    assert!(u.check().is_ok());
}

/// A rollback in an epoch update's switch whose target never reports `Drained` ends once the
/// daemon accounts that the target holds no request (`EngineReport::HandedBack`): the target is
/// stopped, the update settles rolled back, and the next update is accepted. The same account
/// before the rollback, while the target serves the update, leaves the update going.
#[test]
fn rollback_ends_on_handed_back_target_without_its_drained() {
    let mut u = Updater::new();
    adopt_serving(&mut u);
    let mut spec = epoch_spec(1, 2, WHOLE, false);
    if let UpdateForm::Epoch(ref mut plan) = spec.form {
        plan.launches[0].layout = "L1".to_owned();
        plan.target_layouts = vec!["L1".to_owned()];
    }
    epoch_to_draining_switch(&mut u, spec, Some(false));
    let handed_back = |now_ns| Input::Events {
        events: vec![EngineEvent::Report {
            host: "host-0".to_owned(),
            launch: 10,
            report: EngineReport::HandedBack,
        }],
        now_ns,
    };

    // The target serves the update: an account of it moves nothing.
    u.take(handed_back(90));
    let outputs = drain(&mut u);
    assert!(
        !outputs
            .iter()
            .any(|o| matches!(o, Output::Stop(s) if s.launch() == 10)),
        "a target that serves the update is not stopped: {outputs:?}"
    );
    assert_eq!(u.in_flight(), Some((1, Stage::Switching)));

    u.take(Input::Rollback {
        failure: Failure::new(FailureKind::Decision, "operator".to_owned()),
        now_ns: 100,
    });
    let _ = drain(&mut u);
    u.take(Input::Events {
        events: vec![EngineEvent::Report {
            host: "host-0".to_owned(),
            launch: 4,
            report: EngineReport::Serving { generation: 1 },
        }],
        now_ns: 110,
    });
    let outputs = drain(&mut u);
    assert!(outputs.iter().any(|o| matches!(
        o,
        Output::Command(c) if c.launch() == 10 && matches!(c.command(), EngineCommand::Drain { .. })
    )));

    // The target's drain never ends; the daemon's account of it does.
    u.take(handed_back(120));
    let mut outputs = drain(&mut u);
    assert!(
        outputs
            .iter()
            .any(|o| matches!(o, Output::Stop(s) if s.launch() == 10)),
        "a handed-back target is stopped: {outputs:?}"
    );
    let mut t = 130u64;
    let mut settled = None;
    loop {
        let mut stepped = false;
        for out in outputs.drain(..) {
            match out {
                Output::Stop(s) => {
                    u.take(s.exited(t));
                    t += 10;
                    stepped = true;
                }
                Output::Claim(c) => {
                    u.take(c.claimed(t));
                    t += 10;
                    stepped = true;
                }
                Output::HoldSanitizer(h) => {
                    u.take(h.done(t));
                    t += 10;
                    stepped = true;
                }
                Output::UpdateEnded { snapshot, .. } => settled = Some(*snapshot),
                _ => {}
            }
        }
        if !stepped {
            break;
        }
        outputs = drain(&mut u);
    }
    assert_eq!(settled.map(|s| s.stage), Some(Stage::RolledBack));
    assert_eq!(u.in_flight(), None);

    u.take(Input::Apply {
        spec: epoch_spec(2, 3, WHOLE, false),
        now_ns: t,
    });
    let _ = drain(&mut u);
    assert_eq!(u.in_flight(), Some((2, Stage::Preparing)));
    assert!(u.check().is_ok());
}

#[test]
fn rollback_during_generation_switching_takes_effect_immediately() {
    let mut u = Updater::new();
    adopt_serving(&mut u);
    u.take(Input::Apply {
        spec: gen_spec(),
        now_ns: 10,
    });
    let _ = drain(&mut u);
    u.take(Input::Events {
        events: vec![
            EngineEvent::Report {
                host: "host-0".to_owned(),
                launch: 4,
                report: EngineReport::Prepared {
                    generation: 2,
                    uncompared: Vec::new(),
                    update: 1,
                },
            },
            EngineEvent::Report {
                host: "host-1".to_owned(),
                launch: 5,
                report: EngineReport::Prepared {
                    generation: 2,
                    uncompared: Vec::new(),
                    update: 1,
                },
            },
        ],
        now_ns: 20,
    });
    let _ = drain(&mut u);
    assert_eq!(u.in_flight(), Some((1, Stage::Switching)));

    // Neither engine has reported Switched; rollback must take effect immediately.
    u.take(Input::Rollback {
        failure: Failure::new(FailureKind::Decision, "operator".to_owned()),
        now_ns: 30,
    });
    let outputs = drain(&mut u);
    assert!(
        u.active().is_some_and(|m| m.back),
        "generation rollback in Switching must set back=true immediately"
    );
    let rolled_launches: Vec<u64> = outputs
        .iter()
        .filter_map(|o| match o {
            Output::Command(c)
                if matches!(c.command(), EngineCommand::Rollback { update: 1, .. }) =>
            {
                Some(c.launch())
            }
            _ => None,
        })
        .collect();
    assert_eq!(rolled_launches, vec![4, 5]);
    assert!(u.check().is_ok());
}

#[test]
fn drain_failed_on_previous_and_target_exits_switching_cleanly() {
    // 1. Cross-layout (`shares_regions = Some(false)`) previous engine reports `DrainFailed`:
    //    rolls back immediately, promotes previous engine, and target rollback `DrainFailed`
    //    stops the target rather than stalling rollback.
    let mut u = Updater::new();
    adopt_serving(&mut u);
    let mut spec = epoch_spec(1, 2, WHOLE, false);
    if let UpdateForm::Epoch(ref mut plan) = spec.form {
        plan.launches[0].layout = "L1".to_owned();
        plan.target_layouts = vec!["L1".to_owned()];
    }
    epoch_to_draining_switch(&mut u, spec, Some(false));

    // Wrong epoch tag is ignored.
    u.take(Input::Events {
        events: vec![EngineEvent::Report {
            host: "host-0".to_owned(),
            launch: 4,
            report: EngineReport::DrainFailed {
                epoch: 99,
                reason: "stale epoch".to_owned(),
            },
        }],
        now_ns: 95,
    });
    assert!(drain(&mut u).is_empty());
    assert!(!u.active().unwrap().back);

    // Matching epoch tag triggers immediate rollback and promotes launch 4.
    u.take(Input::Events {
        events: vec![EngineEvent::Report {
            host: "host-0".to_owned(),
            launch: 4,
            report: EngineReport::DrainFailed {
                epoch: 1,
                reason: "target cannot fit migrated KV cache".to_owned(),
            },
        }],
        now_ns: 100,
    });
    let outputs = drain(&mut u);
    assert!(u.active().is_some_and(|m| m.back));
    assert!(outputs.iter().any(|o| matches!(
        o,
        Output::Command(c)
            if c.launch() == 4 && matches!(c.command(), EngineCommand::Promote { .. })
    )));

    // Previous engine returns to Serving -> target is sent Drain -> target reports DrainFailed
    // -> Updater marks target left and stops it immediately without stalling.
    u.take(Input::Events {
        events: vec![EngineEvent::Report {
            host: "host-0".to_owned(),
            launch: 4,
            report: EngineReport::Serving { generation: 1 },
        }],
        now_ns: 110,
    });
    let _ = drain(&mut u);
    u.take(Input::Events {
        events: vec![EngineEvent::Report {
            host: "host-0".to_owned(),
            launch: 10,
            report: EngineReport::DrainFailed {
                epoch: 2,
                reason: "rollback target drain failed".to_owned(),
            },
        }],
        now_ns: 120,
    });
    let mut outputs = drain(&mut u);
    let mut saw_stop = false;
    let mut t = 130u64;
    let mut settled = None;
    loop {
        let mut stepped = false;
        for out in outputs.drain(..) {
            match out {
                Output::Stop(s) => {
                    assert_eq!(s.launch(), 10);
                    saw_stop = true;
                    u.take(s.exited(t));
                    t += 10;
                    stepped = true;
                }
                Output::Claim(c) => {
                    u.take(c.claimed(t));
                    t += 10;
                    stepped = true;
                }
                Output::HoldSanitizer(h) => {
                    u.take(h.done(t));
                    t += 10;
                    stepped = true;
                }
                Output::UpdateEnded { snapshot, .. } => settled = Some(*snapshot),
                _ => {}
            }
        }
        if !stepped {
            break;
        }
        outputs = drain(&mut u);
    }
    assert!(
        saw_stop,
        "target DrainFailed during rollback must Stop the target"
    );
    let snap = settled.expect("rollback must settle cleanly");
    assert_eq!(snap.stage, Stage::RolledBack);
    assert_eq!(
        snap.failure.as_ref().and_then(|f| f.tag.as_deref()),
        Some("drain_fault")
    );
    assert_eq!(u.in_flight(), None);

    // Subsequent update is accepted cleanly.
    u.take(Input::Apply {
        spec: epoch_spec(2, 3, WHOLE, false),
        now_ns: t,
    });
    let _ = drain(&mut u);
    assert_eq!(u.in_flight(), Some((2, Stage::Preparing)));
    assert!(u.check().is_ok());
}

#[test]
fn drain_failed_during_trial_after_steering_to_whole_rolls_back_immediately() {
    let mut u = Updater::new();
    adopt_serving(&mut u);
    let mut spec = epoch_spec(1, 2, 500, false);
    if let UpdateForm::Epoch(ref mut plan) = spec.form {
        plan.launches[0].layout = "L1".to_owned();
        plan.target_layouts = vec!["L1".to_owned()];
    }
    epoch_to_trial(&mut u, spec);

    // Steer share to WHOLE during Trial -> previous engine starts draining.
    u.take(Input::Steer {
        recompute: false,
        share: WHOLE,
        now_ns: 200,
    });
    let outputs = drain(&mut u);
    assert!(outputs.iter().any(|o| matches!(
        o,
        Output::Command(c) if c.launch() == 4 && matches!(c.command(), EngineCommand::Drain { .. })
    )));

    // Untagged `DrainFailed { epoch: 0 }` during Trial drain rolls back immediately and promotes 4.
    u.take(Input::Events {
        events: vec![EngineEvent::Report {
            host: "host-0".to_owned(),
            launch: 4,
            report: EngineReport::DrainFailed {
                epoch: 0,
                reason: "target out of space".to_owned(),
            },
        }],
        now_ns: 210,
    });
    let outputs = drain(&mut u);
    assert!(u.active().is_some_and(|m| m.back));
    assert!(outputs.iter().any(|o| matches!(
        o,
        Output::Command(c)
            if c.launch() == 4 && matches!(c.command(), EngineCommand::Promote { .. })
    )));
    assert!(u.check().is_ok());
}

/// Regression test (`HANDOFF.md:342-351`): when an epoch update's target fails with
/// `FailureKind::Incorrect` (or any untrusted failure kind), the rollback promotes the previous
/// epoch with `recompute = true` and drains surviving targets with `lend = false`. Conversely, an
/// operator `Decision` rollback preserves lending (`recompute = false`, `lend = true`).
#[test]
fn epoch_rollback_lends_only_on_trusted_failure_kinds() {
    let mut u = Updater::new();
    adopt_serving(&mut u);
    let mut spec = epoch_spec(1, 2, WHOLE, false);
    if let UpdateForm::Epoch(ref mut plan) = spec.form {
        plan.launches.push(Node::new(
            "host-1".to_owned(),
            0,
            11,
            11,
            vec![WorkerId {
                group: "model".to_owned(),
                rank: 0,
            }],
            "L0".to_owned(),
            2,
        ));
    }
    epoch_to_trial(&mut u, spec);
    assert_eq!(u.snapshot().unwrap().form, ChangeForm::Epoch);

    // Target 10 reports `FailureKind::Incorrect` during trial -> rollback promotes launch 4 with
    // `recompute: true` (even though `plan.recompute == false`).
    u.take(Input::Events {
        events: vec![EngineEvent::Report {
            host: "host-0".to_owned(),
            launch: 10,
            report: EngineReport::Fault(Failure::new(
                FailureKind::Incorrect,
                "non-finite logits".to_owned(),
            )),
        }],
        now_ns: 200,
    });
    let outputs = drain(&mut u);
    assert!(
        outputs.iter().any(|o| matches!(
            o,
            Output::Command(c)
                if c.launch() == 4
                    && matches!(
                        c.command(),
                        EngineCommand::Promote {
                            recompute: true,
                            ..
                        }
                    )
        )),
        "Incorrect failure must promote previous epoch with recompute=true: {outputs:?}"
    );

    // Once previous engine 4 serves again, surviving target 11 is drained with `lend: false`.
    u.take(Input::Events {
        events: vec![EngineEvent::Report {
            host: "host-0".to_owned(),
            launch: 4,
            report: EngineReport::Serving { generation: 1 },
        }],
        now_ns: 210,
    });
    let outputs = drain(&mut u);
    assert!(
        outputs.iter().any(|o| matches!(
            o,
            Output::Command(c)
                if c.launch() == 11
                    && matches!(c.command(), EngineCommand::Drain { lend: false, .. })
        )),
        "Incorrect failure must drain surviving target with lend=false: {outputs:?}"
    );
    assert!(u.check().is_ok());

    // Trusted rollback (`FailureKind::Decision`) keeps `recompute: false` and `lend: true`.
    let mut trusted = Updater::new();
    adopt_serving(&mut trusted);
    epoch_to_trial(&mut trusted, epoch_spec(1, 2, WHOLE, false));
    trusted.take(Input::Rollback {
        failure: Failure::new(FailureKind::Decision, "operator".to_owned()),
        now_ns: 200,
    });
    let outputs = drain(&mut trusted);
    assert!(
        outputs.iter().any(|o| matches!(
            o,
            Output::Command(c)
                if c.launch() == 4
                    && matches!(
                        c.command(),
                        EngineCommand::Promote {
                            recompute: false,
                            ..
                        }
                    )
        )),
        "operator rollback must keep recompute=false: {outputs:?}"
    );
    trusted.take(Input::Events {
        events: vec![EngineEvent::Report {
            host: "host-0".to_owned(),
            launch: 4,
            report: EngineReport::Serving { generation: 1 },
        }],
        now_ns: 210,
    });
    let outputs = drain(&mut trusted);
    assert!(
        outputs.iter().any(|o| matches!(
            o,
            Output::Command(c)
                if c.launch() == 10
                    && matches!(c.command(), EngineCommand::Drain { lend: true, .. })
        )),
        "operator rollback must drain target with lend=true: {outputs:?}"
    );
    assert!(trusted.check().is_ok());
}

/// Regression test (`HANDOFF.md:342`): in-place generation rollback sets `untrusted` on
/// `EngineCommand::Rollback` solely from `FailureKind::is_untrusted()` (`Fault`, `Incorrect`,
/// `RolledBack`, `ProcessExit` => `true`; `Decision`, `Threshold` => `false`), while `abandon`
/// before switching always emits `untrusted: false`.
#[test]
fn generation_rollback_sets_untrusted_flag_from_failure_kind() {
    let drive_to_trial = |u: &mut Updater| {
        adopt_serving(u);
        u.take(Input::Apply {
            spec: gen_spec(),
            now_ns: 10,
        });
        let _ = drain(u);
        u.take(Input::Events {
            events: vec![
                EngineEvent::Report {
                    host: "host-0".to_owned(),
                    launch: 4,
                    report: EngineReport::Prepared {
                        generation: 2,
                        uncompared: Vec::new(),
                        update: 1,
                    },
                },
                EngineEvent::Report {
                    host: "host-1".to_owned(),
                    launch: 5,
                    report: EngineReport::Prepared {
                        generation: 2,
                        uncompared: Vec::new(),
                        update: 1,
                    },
                },
            ],
            now_ns: 20,
        });
        let _ = drain(u);
        u.take(Input::Events {
            events: vec![
                EngineEvent::Report {
                    host: "host-0".to_owned(),
                    launch: 4,
                    report: EngineReport::Switched {
                        generation: 2,
                        update: 1,
                    },
                },
                EngineEvent::Report {
                    host: "host-1".to_owned(),
                    launch: 5,
                    report: EngineReport::Switched {
                        generation: 2,
                        update: 1,
                    },
                },
            ],
            now_ns: 30,
        });
        let _ = drain(u);
        assert_eq!(u.snapshot().unwrap().form, ChangeForm::Generation);
    };

    for (kind, expected_untrusted) in [
        (FailureKind::Fault, true),
        (FailureKind::Incorrect, true),
        (FailureKind::RolledBack, true),
        (FailureKind::ProcessExit, true),
        (FailureKind::Decision, false),
        (FailureKind::Threshold, false),
    ] {
        assert_eq!(kind.is_untrusted(), expected_untrusted);
        let mut u = Updater::new();
        drive_to_trial(&mut u);
        u.take(Input::Rollback {
            failure: Failure::new(kind, "test".to_owned()),
            now_ns: 40,
        });
        let outputs = drain(&mut u);
        let rollback_flags: Vec<bool> = outputs
            .iter()
            .filter_map(|o| match o {
                Output::Command(c) => match c.command() {
                    EngineCommand::Rollback { untrusted, .. } => Some(*untrusted),
                    _ => None,
                },
                _ => None,
            })
            .collect();
        assert_eq!(
            rollback_flags,
            vec![expected_untrusted, expected_untrusted],
            "kind {kind:?} must emit untrusted={expected_untrusted}"
        );
    }

    // Abandoning in `Preparing` (even on `Fault`) emits `untrusted: false` because the trial never
    // switched onto the serving engines.
    let mut prep = Updater::new();
    adopt_serving(&mut prep);
    prep.take(Input::Apply {
        spec: gen_spec(),
        now_ns: 10,
    });
    let _ = drain(&mut prep);
    prep.take(Input::Events {
        events: vec![EngineEvent::Report {
            host: "host-0".to_owned(),
            launch: 4,
            report: EngineReport::Fault(Failure::new(FailureKind::Incorrect, "prep fault".into())),
        }],
        now_ns: 20,
    });
    let outputs = drain(&mut prep);
    let flags: Vec<bool> = outputs
        .iter()
        .filter_map(|o| match o {
            Output::Command(c) => match c.command() {
                EngineCommand::Rollback { untrusted, .. } => Some(*untrusted),
                _ => None,
            },
            _ => None,
        })
        .collect();
    assert_eq!(flags, vec![false, false]);
}

#[test]
fn generation_commit_tracks_releasing_commit_and_trial_observed_snapshot() {
    let mut u = Updater::new();
    adopt_serving(&mut u);
    u.take(Input::Apply {
        spec: gen_spec(),
        now_ns: 10,
    });
    let _ = drain(&mut u);
    u.take(Input::Events {
        events: vec![
            EngineEvent::Report {
                host: "host-0".to_owned(),
                launch: 4,
                report: EngineReport::Prepared {
                    generation: 2,
                    uncompared: Vec::new(),
                    update: 1,
                },
            },
            EngineEvent::Report {
                host: "host-1".to_owned(),
                launch: 5,
                report: EngineReport::Prepared {
                    generation: 2,
                    uncompared: Vec::new(),
                    update: 1,
                },
            },
        ],
        now_ns: 20,
    });
    let _ = drain(&mut u);
    u.take(Input::Events {
        events: vec![
            EngineEvent::Report {
                host: "host-0".to_owned(),
                launch: 4,
                report: EngineReport::Switched {
                    generation: 2,
                    update: 1,
                },
            },
            EngineEvent::Report {
                host: "host-1".to_owned(),
                launch: 5,
                report: EngineReport::Switched {
                    generation: 2,
                    update: 1,
                },
            },
        ],
        now_ns: 30,
    });
    let _ = drain(&mut u);
    assert!(!u.snapshot().unwrap().trial_observed);

    u.take(Input::BeginTrial);
    let _ = drain(&mut u);
    assert!(u.snapshot().unwrap().trial_observed);

    u.take(Input::Commit { now_ns: 50 });
    let outputs = drain(&mut u);
    let snap = ended_snapshot(&outputs).expect("generation commit ended");
    assert!(snap.trial_observed);
    assert_eq!(u.releasing_commit(), Some((1, Stage::Committed)));
    assert!(!u.is_quiescent());

    // First engine reports Committed; second still releasing.
    u.take(Input::Events {
        events: vec![EngineEvent::Report {
            host: "host-0".to_owned(),
            launch: 4,
            report: EngineReport::Committed { update: 1 },
        }],
        now_ns: 60,
    });
    let _ = drain(&mut u);
    assert_eq!(u.releasing_commit(), Some((1, Stage::Committed)));
    assert!(!u.is_quiescent());

    // Second engine exits -> releasing_commit clears and updater becomes quiescent.
    u.take(Input::Events {
        events: vec![EngineEvent::Exit {
            host: "host-1".to_owned(),
            launch: 5,
            status: "exit 0".to_owned(),
            reason: String::new(),
        }],
        now_ns: 70,
    });
    let _ = drain(&mut u);
    assert_eq!(u.releasing_commit(), None);
    assert!(u.is_quiescent());
}

#[test]
fn epoch_rollback_emits_give_up_epochs_once_per_host() {
    let mut u = Updater::new();
    adopt_serving(&mut u);
    epoch_to_trial(&mut u, epoch_spec(1, 2, WHOLE, false));

    u.take(Input::Rollback {
        failure: Failure::new(FailureKind::Decision, "operator".to_owned()),
        now_ns: 100,
    });
    let outputs = drain(&mut u);
    let give_ups: Vec<(u64, String, Vec<u64>)> = outputs
        .into_iter()
        .filter_map(|o| match o {
            Output::GiveUpEpochs {
                update,
                host,
                epochs,
            } => Some((update, host, epochs)),
            _ => None,
        })
        .collect();
    assert_eq!(give_ups, vec![(1, "host-0".to_owned(), vec![2])]);

    // Subsequent rollback input during Switching(back=true) emits no duplicate GiveUpEpochs.
    u.take(Input::Rollback {
        failure: Failure::new(FailureKind::Decision, "duplicate".to_owned()),
        now_ns: 110,
    });
    let outputs = drain(&mut u);
    assert!(
        outputs
            .iter()
            .all(|o| !matches!(o, Output::GiveUpEpochs { .. }))
    );
}

/// Reproduces the multi-host cross-layout rollback deadlock where one target (`launch 11`,
/// mirroring an idle prefill replica on `host-0`) reports `HandedBack` before every previous
/// engine resumes serving (`launch 5` on `host-1` still promoting) while sibling targets on
/// `host-1` (`launches 12, 13`) hold lent requests waiting for the previous epoch to grow into
/// `host-0`'s freed quota. Each leaving target must be stopped immediately when siblings remain,
/// its first proven exit (whether via `Stop::exited` or `EngineEvent::Exit`) must grow the
/// previous epoch's head once without duplicating `Grow`, and final rollback claims must not
/// re-stop targets already proven exited.
#[test]
fn rollback_stops_early_handed_back_and_drained_targets_and_grows_previous_before_siblings_finish()
{
    let mut u = Updater::new();
    adopt_serving(&mut u);
    let spec = UpdateConfig {
        number: 1,
        digest: "d1".to_owned(),
        serving_epoch: 1,
        group: "engine".to_owned(),
        target_modules: "next".to_owned(),
        has_package_source: false,
        nodes: vec![
            Node::new(
                "host-0".to_owned(),
                0,
                4,
                4,
                vec![WorkerId {
                    group: "model".to_owned(),
                    rank: 0,
                }],
                "tp8".to_owned(),
                1,
            ),
            Node::new(
                "host-1".to_owned(),
                1,
                5,
                4,
                vec![WorkerId {
                    group: "model".to_owned(),
                    rank: 1,
                }],
                "tp8".to_owned(),
                1,
            ),
        ],
        trial_ns: 1_000,
        form: UpdateForm::Epoch(Box::new(EpochPlan {
            epoch: 2,
            modules: "next".to_owned(),
            launches: vec![
                Node::new(
                    "host-0".to_owned(),
                    0,
                    10,
                    10,
                    vec![WorkerId {
                        group: "model-0".to_owned(),
                        rank: 0,
                    }],
                    "dp4tp2".to_owned(),
                    2,
                ),
                Node::new(
                    "host-0".to_owned(),
                    0,
                    11,
                    11,
                    vec![WorkerId {
                        group: "model-1".to_owned(),
                        rank: 0,
                    }],
                    "dp4tp2".to_owned(),
                    2,
                ),
                Node::new(
                    "host-1".to_owned(),
                    0,
                    12,
                    12,
                    vec![WorkerId {
                        group: "model-2".to_owned(),
                        rank: 0,
                    }],
                    "dp4tp2".to_owned(),
                    2,
                ),
                Node::new(
                    "host-1".to_owned(),
                    0,
                    13,
                    13,
                    vec![WorkerId {
                        group: "model-3".to_owned(),
                        rank: 0,
                    }],
                    "dp4tp2".to_owned(),
                    2,
                ),
            ],
            recompute: false,
            share: WHOLE,
            complete: false,
            relaunch: false,
            target_layouts: vec!["dp4tp2".to_owned()],
            bystanders: Vec::new(),
        })),
    };

    // Drive through prepare -> switch -> previous draining.
    u.take(Input::Apply { spec, now_ns: 10 });
    let mut outputs = drain(&mut u);
    let mut t = 20u64;
    loop {
        let mut stepped = false;
        for out in outputs.drain(..) {
            match out {
                Output::HoldSanitizer(h) => {
                    u.take(h.done(t));
                    t += 10;
                    stepped = true;
                }
                Output::Spawn(s) => {
                    u.take(s.started(t));
                    t += 10;
                    stepped = true;
                }
                Output::Claim(c) => {
                    u.take(c.claimed(t));
                    t += 10;
                    stepped = true;
                }
                _ => {}
            }
        }
        if !stepped {
            break;
        }
        outputs = drain(&mut u);
    }
    u.take(Input::Events {
        events: vec![
            ("host-0", 10),
            ("host-0", 11),
            ("host-1", 12),
            ("host-1", 13),
        ]
        .into_iter()
        .map(|(host, launch)| EngineEvent::Report {
            host: host.to_owned(),
            launch,
            report: EngineReport::Parked {
                generation: 2,
                shares_regions: Some(false),
            },
        })
        .collect(),
        now_ns: t,
    });
    let _ = drain(&mut u);
    t += 10;
    u.take(Input::Events {
        events: vec![
            ("host-0", 10),
            ("host-0", 11),
            ("host-1", 12),
            ("host-1", 13),
        ]
        .into_iter()
        .map(|(host, launch)| EngineEvent::Report {
            host: host.to_owned(),
            launch,
            report: EngineReport::Serving { generation: 2 },
        })
        .collect(),
        now_ns: t,
    });
    let _ = drain(&mut u);
    t += 10;

    // Rollback while previous engines are draining -> promotes launch 4 and launch 5.
    u.take(Input::Rollback {
        failure: Failure::new(FailureKind::Decision, "stall".to_owned()),
        now_ns: t,
    });
    let _ = drain(&mut u);
    t += 10;

    // Host-0's previous engine (launch 4) resumes serving first; host-1 (launch 5) has not yet.
    u.take(Input::Events {
        events: vec![EngineEvent::Report {
            host: "host-0".to_owned(),
            launch: 4,
            report: EngineReport::Serving { generation: 1 },
        }],
        now_ns: t,
    });
    let _ = drain(&mut u);
    t += 10;

    // Target 11 reports HandedBack BEFORE launch 5 serves (so DrainTargets has not run yet).
    // Target 11 must be stopped immediately rather than staying alive holding host-0 GPUs.
    u.take(Input::Events {
        events: vec![EngineEvent::Report {
            host: "host-0".to_owned(),
            launch: 11,
            report: EngineReport::HandedBack,
        }],
        now_ns: t,
    });
    let outputs = drain(&mut u);
    t += 10;
    let stop_11 = outputs
        .into_iter()
        .find_map(|o| match o {
            Output::Stop(s) if s.launch() == 11 => Some(s),
            _ => None,
        })
        .expect("early HandedBack target must be stopped immediately");

    // Host-1's previous engine (launch 5) now reports Serving -> Drain goes only to 10, 12, 13.
    u.take(Input::Events {
        events: vec![EngineEvent::Report {
            host: "host-1".to_owned(),
            launch: 5,
            report: EngineReport::Serving { generation: 1 },
        }],
        now_ns: t,
    });
    let outputs = drain(&mut u);
    t += 10;
    let drained_launches: BTreeSet<u64> = outputs
        .iter()
        .filter_map(|o| match o {
            Output::Command(c) if matches!(c.command(), EngineCommand::Drain { .. }) => {
                Some(c.launch())
            }
            _ => None,
        })
        .collect();
    assert_eq!(drained_launches, BTreeSet::from([10, 12, 13]));

    // Target 11's early Stop completes proven while siblings 10, 12, 13 remain -> Grow must be
    // emitted immediately to launch 4 (previous head covering host-0).
    u.take(stop_11.exited(t));
    let outputs = drain(&mut u);
    t += 10;
    let grows: Vec<u64> = outputs
        .iter()
        .filter_map(|o| match o {
            Output::Command(c) if matches!(c.command(), EngineCommand::Grow { .. }) => {
                Some(c.launch())
            }
            _ => None,
        })
        .collect();
    assert_eq!(
        grows,
        vec![4],
        "proven early target exit must grow previous head"
    );

    // Subsequent Exit event for already-proven launch 11 must not emit a duplicate Grow.
    u.take(Input::Events {
        events: vec![EngineEvent::Exit {
            host: "host-0".to_owned(),
            launch: 11,
            status: "exit 0".to_owned(),
            reason: String::new(),
        }],
        now_ns: t,
    });
    let outputs = drain(&mut u);
    t += 10;
    assert!(
        outputs
            .iter()
            .all(|o| !matches!(o, Output::Command(c) if matches!(c.command(), EngineCommand::Grow { .. }))),
        "duplicate exit notice must not emit a second Grow: {outputs:?}"
    );

    // Target 10 reports Drained while 12, 13 still hold lends -> stopped immediately.
    u.take(Input::Events {
        events: vec![EngineEvent::Report {
            host: "host-0".to_owned(),
            launch: 10,
            report: EngineReport::Drained { epoch: 2 },
        }],
        now_ns: t,
    });
    let outputs = drain(&mut u);
    t += 10;
    let stop_10 = outputs
        .into_iter()
        .find_map(|o| match o {
            Output::Stop(s) if s.launch() == 10 => Some(s),
            _ => None,
        })
        .expect("early Drained target must be stopped immediately");

    // Reverse exit notification order: EngineEvent::Exit arrives before Stop::exited.
    u.take(Input::Events {
        events: vec![EngineEvent::Exit {
            host: "host-0".to_owned(),
            launch: 10,
            status: "exit 0".to_owned(),
            reason: String::new(),
        }],
        now_ns: t,
    });
    let outputs = drain(&mut u);
    t += 10;
    assert!(outputs.iter().any(|o| matches!(
        o,
        Output::Command(c) if c.launch() == 4 && matches!(c.command(), EngineCommand::Grow { .. })
    )));
    u.take(stop_10.exited(t));
    let outputs = drain(&mut u);
    t += 10;
    assert!(outputs.iter().all(|o| !matches!(
        o,
        Output::Command(c) if matches!(c.command(), EngineCommand::Grow { .. })
    )));

    // Target 12 on host-1 reports HandedBack while 13 remains -> stopped immediately, and its exit
    // on host-1 grows previous head (launch 4, whose world spans host-1 via launch 5).
    u.take(Input::Events {
        events: vec![EngineEvent::Report {
            host: "host-1".to_owned(),
            launch: 12,
            report: EngineReport::HandedBack,
        }],
        now_ns: t,
    });
    let outputs = drain(&mut u);
    t += 10;
    let stop_12 = outputs
        .into_iter()
        .find_map(|o| match o {
            Output::Stop(s) if s.launch() == 12 => Some(s),
            _ => None,
        })
        .expect("host-1 early HandedBack target must be stopped immediately");
    u.take(stop_12.exited(t));
    let outputs = drain(&mut u);
    t += 10;
    assert!(outputs.iter().any(|o| matches!(
        o,
        Output::Command(c) if c.launch() == 4 && matches!(c.command(), EngineCommand::Grow { .. })
    )));

    // Final target 13 reports HandedBack -> ProgressRollback stops ONLY unproven launch 13
    // (never re-stopping already-exited 10, 11, 12), runs claims, and settles RolledBack.
    u.take(Input::Events {
        events: vec![EngineEvent::Report {
            host: "host-1".to_owned(),
            launch: 13,
            report: EngineReport::HandedBack,
        }],
        now_ns: t,
    });
    let mut outputs = drain(&mut u);
    t += 10;
    let final_stops: Vec<u64> = outputs
        .iter()
        .filter_map(|o| match o {
            Output::Stop(s) => Some(s.launch()),
            _ => None,
        })
        .collect();
    assert_eq!(
        final_stops,
        vec![13],
        "already-exited early-stopped targets must not be stopped again"
    );

    let mut settled = None;
    let mut final_grow = false;
    loop {
        let mut stepped = false;
        for out in outputs.drain(..) {
            match out {
                Output::Stop(s) => {
                    u.take(s.exited(t));
                    t += 10;
                    stepped = true;
                }
                Output::Claim(c) => {
                    u.take(c.claimed(t));
                    t += 10;
                    stepped = true;
                }
                Output::HoldSanitizer(h) => {
                    u.take(h.done(t));
                    t += 10;
                    stepped = true;
                }
                Output::Command(c)
                    if c.launch() == 4 && matches!(c.command(), EngineCommand::Grow { .. }) =>
                {
                    final_grow = true;
                }
                Output::UpdateEnded { snapshot, .. } => settled = Some(*snapshot),
                _ => {}
            }
        }
        if !stepped {
            break;
        }
        outputs = drain(&mut u);
    }
    assert!(final_grow);
    assert_eq!(settled.map(|s| s.stage), Some(Stage::RolledBack));
    assert_eq!(u.in_flight(), None);
    assert!(u.check().is_ok());
}

/// If an early stop emitted on `HandedBack` ends without proof (`Stop::unknown`) before sibling
/// targets leave, `ProgressRollback` must still re-stop that unproven target when claims begin so
/// `ResolveStops` can revoke it and settle without deadlocking or retiring storage prematurely.
#[test]
fn rollback_early_stop_unproven_still_stops_and_revokes_at_claims() {
    let mut u = Updater::new();
    adopt_serving(&mut u);
    let mut spec = epoch_spec(1, 2, WHOLE, false);
    if let UpdateForm::Epoch(ref mut plan) = spec.form {
        plan.launches.push(Node::new(
            "host-0".to_owned(),
            0,
            11,
            11,
            vec![WorkerId {
                group: "model-1".to_owned(),
                rank: 0,
            }],
            "L0".to_owned(),
            2,
        ));
    }
    epoch_to_trial(&mut u, spec);

    u.take(Input::Rollback {
        failure: Failure::new(FailureKind::Decision, "operator".to_owned()),
        now_ns: 200,
    });
    let _ = drain(&mut u);
    u.take(Input::Events {
        events: vec![EngineEvent::Report {
            host: "host-0".to_owned(),
            launch: 4,
            report: EngineReport::Serving { generation: 1 },
        }],
        now_ns: 210,
    });
    let _ = drain(&mut u);

    // Target 10 leaves first -> stopped immediately, but its early stop ends without proof.
    u.take(Input::Events {
        events: vec![EngineEvent::Report {
            host: "host-0".to_owned(),
            launch: 10,
            report: EngineReport::HandedBack,
        }],
        now_ns: 220,
    });
    let outputs = drain(&mut u);
    let early_stop_10 = outputs
        .into_iter()
        .find_map(|o| match o {
            Output::Stop(s) if s.launch() == 10 => Some(s),
            _ => None,
        })
        .expect("early HandedBack must stop target 10");
    u.take(early_stop_10.unknown("timeout".to_owned(), 230));
    let _ = drain(&mut u);

    // Target 11 leaves -> ProgressRollback must re-stop unproven target 10 alongside 11.
    u.take(Input::Events {
        events: vec![EngineEvent::Report {
            host: "host-0".to_owned(),
            launch: 11,
            report: EngineReport::HandedBack,
        }],
        now_ns: 240,
    });
    let mut outputs = drain(&mut u);
    let claim_stops: BTreeSet<u64> = outputs
        .iter()
        .filter_map(|o| match o {
            Output::Stop(s) => Some(s.launch()),
            _ => None,
        })
        .collect();
    assert_eq!(claim_stops, BTreeSet::from([10, 11]));

    let mut t = 250u64;
    let mut revoked_10 = false;
    let mut settled = None;
    loop {
        let mut stepped = false;
        for out in outputs.drain(..) {
            match out {
                Output::Stop(s) if s.launch() == 10 => {
                    u.take(s.unknown("still unproven".to_owned(), t));
                    t += 10;
                    stepped = true;
                }
                Output::Stop(s) => {
                    u.take(s.exited(t));
                    t += 10;
                    stepped = true;
                }
                Output::Revoke(r) => {
                    assert_eq!(r.launch(), 10);
                    revoked_10 = true;
                    u.take(r.revoked(t));
                    t += 10;
                    stepped = true;
                }
                Output::Claim(c) => {
                    u.take(c.claimed(t));
                    t += 10;
                    stepped = true;
                }
                Output::HoldSanitizer(h) => {
                    u.take(h.done(t));
                    t += 10;
                    stepped = true;
                }
                Output::UpdateEnded { snapshot, .. } => settled = Some(*snapshot),
                _ => {}
            }
        }
        if !stepped {
            break;
        }
        outputs = drain(&mut u);
    }
    assert!(revoked_10, "unproven early-stopped target must be revoked");
    assert_eq!(settled.map(|s| s.stage), Some(Stage::RolledBack));
    assert!(u.check().is_ok());
}

/// During a partial rollback where a target stays serving a replica whose previous engine failed
/// to relaunch (`staying`), `HandedBack` and `Drained` reports for that staying target must be
/// ignored and must never stop it.
#[test]
fn rollback_ignores_handed_back_and_drained_for_staying_target() {
    let mut u = Updater::new();
    adopt_serving(&mut u);
    let spec = UpdateConfig {
        number: 1,
        digest: "d1".to_owned(),
        serving_epoch: 1,
        group: "engine".to_owned(),
        target_modules: "next".to_owned(),
        has_package_source: false,
        nodes: vec![
            Node::new(
                "host-0".to_owned(),
                0,
                4,
                4,
                vec![WorkerId {
                    group: "model-0".to_owned(),
                    rank: 0,
                }],
                "L0".to_owned(),
                1,
            ),
            Node::new(
                "host-1".to_owned(),
                0,
                5,
                5,
                vec![WorkerId {
                    group: "model-1".to_owned(),
                    rank: 0,
                }],
                "L0".to_owned(),
                1,
            ),
        ],
        trial_ns: 1_000,
        form: UpdateForm::Epoch(Box::new(EpochPlan {
            epoch: 2,
            modules: "next".to_owned(),
            launches: vec![
                Node::new(
                    "host-0".to_owned(),
                    0,
                    10,
                    10,
                    vec![WorkerId {
                        group: "model-0".to_owned(),
                        rank: 0,
                    }],
                    "L0".to_owned(),
                    2,
                ),
                Node::new(
                    "host-1".to_owned(),
                    0,
                    11,
                    11,
                    vec![WorkerId {
                        group: "model-1".to_owned(),
                        rank: 0,
                    }],
                    "L0".to_owned(),
                    2,
                ),
            ],
            recompute: false,
            share: WHOLE,
            complete: false,
            relaunch: false,
            target_layouts: vec!["L0".to_owned()],
            bystanders: Vec::new(),
        })),
    };
    epoch_to_trial(&mut u, spec);

    // Previous engine 5 on host-1 exits during trial; rollback asks to relaunch it.
    u.take(Input::Events {
        events: vec![EngineEvent::Exit {
            host: "host-1".to_owned(),
            launch: 5,
            status: "exit 1".to_owned(),
            reason: "crashed".to_owned(),
        }],
        now_ns: 200,
    });
    let _ = drain(&mut u);

    u.take(Input::Rollback {
        failure: Failure::new(FailureKind::Decision, "operator".to_owned()),
        now_ns: 210,
    });
    let outputs = drain(&mut u);
    let relaunch_5 = outputs
        .into_iter()
        .find_map(|o| match o {
            Output::Relaunch(r) if r.launch() == 5 => Some(r),
            _ => None,
        })
        .expect("rollback must relaunch exited previous engine 5");

    // Relaunch of 5 fails while target 11 still serves replica 1 -> target 11 enters `staying`.
    u.take(relaunch_5.failed_beside("oom".to_owned(), vec![11], 220));
    let outputs = drain(&mut u);
    assert!(
        outputs
            .iter()
            .any(|o| matches!(o, Output::TargetServes { targets, .. } if targets == &vec![11])),
        "target 11 must stay serving: {outputs:?}"
    );

    // Spurious HandedBack and Drained for staying target 11 must never stop it.
    u.take(Input::Events {
        events: vec![
            EngineEvent::Report {
                host: "host-1".to_owned(),
                launch: 11,
                report: EngineReport::HandedBack,
            },
            EngineEvent::Report {
                host: "host-1".to_owned(),
                launch: 11,
                report: EngineReport::Drained { epoch: 2 },
            },
        ],
        now_ns: 230,
    });
    let outputs = drain(&mut u);
    assert!(
        outputs
            .iter()
            .all(|o| !matches!(o, Output::Stop(s) if s.launch() == 11)),
        "staying target 11 must never be stopped: {outputs:?}"
    );
    assert!(u.check().is_ok());
}

/// On a multi-host replica (head on `host-0`, peer on `host-1` sharing `head = 1`), rollback
/// must not emit `Output::Route { epoch: 1, share: WHOLE }` when only the scheduler-less peer
/// acknowledges `Promote`: routing back to the previous epoch waits until the complete replica
/// (including its head) acknowledges `Serving`.
#[test]
fn multi_host_rollback_waits_for_complete_replica_before_routing_previous_epoch() {
    let mut u = Updater::new();
    adopt_serving(&mut u);
    let spec = UpdateConfig {
        number: 1,
        digest: "d".to_owned(),
        serving_epoch: 1,
        group: "dep".to_owned(),
        target_modules: "next".to_owned(),
        has_package_source: false,
        nodes: vec![
            Node::new(
                "host-0".to_owned(),
                0,
                4,
                4,
                vec![WorkerId {
                    group: "model-0".to_owned(),
                    rank: 0,
                }],
                "tp8".to_owned(),
                1,
            ),
            Node::new(
                "host-1".to_owned(),
                1,
                5,
                4,
                vec![WorkerId {
                    group: "model-0".to_owned(),
                    rank: 1,
                }],
                "tp8".to_owned(),
                1,
            ),
        ],
        trial_ns: 1_000,
        form: UpdateForm::Epoch(Box::new(EpochPlan {
            epoch: 2,
            modules: "next".to_owned(),
            launches: vec![
                Node::new(
                    "host-0".to_owned(),
                    0,
                    10,
                    10,
                    vec![WorkerId {
                        group: "model-0".to_owned(),
                        rank: 0,
                    }],
                    "tp8".to_owned(),
                    2,
                ),
                Node::new(
                    "host-1".to_owned(),
                    1,
                    11,
                    10,
                    vec![WorkerId {
                        group: "model-0".to_owned(),
                        rank: 1,
                    }],
                    "tp8".to_owned(),
                    2,
                ),
            ],
            recompute: false,
            share: WHOLE,
            complete: false,
            relaunch: false,
            target_layouts: vec!["tp8".to_owned(), "tp8".to_owned()],
            bystanders: Vec::new(),
        })),
    };
    u.take(Input::Apply { spec, now_ns: 0 });
    let mut t = 10;
    let mut outputs = drain(&mut u);
    loop {
        let mut stepped = false;
        for out in outputs {
            match out {
                Output::HoldSanitizer(h) => {
                    u.take(h.done(t));
                    t += 10;
                    stepped = true;
                }
                Output::Spawn(s) => {
                    u.take(s.started(t));
                    t += 10;
                    stepped = true;
                }
                Output::Claim(c) => {
                    u.take(c.claimed(t));
                    t += 10;
                    stepped = true;
                }
                _ => {}
            }
        }
        if !stepped {
            break;
        }
        outputs = drain(&mut u);
    }
    for (host, launch) in [("host-0", 10), ("host-1", 11)] {
        u.take(Input::Events {
            events: vec![EngineEvent::Report {
                host: host.to_owned(),
                launch,
                report: EngineReport::Parked {
                    generation: 2,
                    shares_regions: Some(true),
                },
            }],
            now_ns: t,
        });
        let _ = drain(&mut u);
        t += 10;
    }
    for (host, launch) in [("host-0", 10), ("host-1", 11)] {
        u.take(Input::Events {
            events: vec![EngineEvent::Report {
                host: host.to_owned(),
                launch,
                report: EngineReport::Serving { generation: 2 },
            }],
            now_ns: t,
        });
        let _ = drain(&mut u);
        t += 10;
    }
    assert_eq!(u.in_flight(), Some((1, Stage::Switching)));

    // Peer host-1 drains immediately; head host-0 stays Draining.
    u.take(Input::Events {
        events: vec![EngineEvent::Report {
            host: "host-1".to_owned(),
            launch: 5,
            report: EngineReport::Drained { epoch: 1 },
        }],
        now_ns: t,
    });
    let _ = drain(&mut u);
    t += 10;

    // Operator triggers rollback while host-0 (head of epoch 1) is still Draining.
    u.take(Input::Rollback {
        failure: Failure::new(FailureKind::Decision, "operator interrupt".to_owned()),
        now_ns: t,
    });
    let _ = drain(&mut u);
    t += 10;

    // Peer host-1 (launch 5) acknowledges Promote first: MUST NOT emit Route yet because head
    // host-0 (launch 4) sharing `head = 4` has not acknowledged Serving.
    u.take(Input::Events {
        events: vec![EngineEvent::Report {
            host: "host-1".to_owned(),
            launch: 5,
            report: EngineReport::Serving { generation: 1 },
        }],
        now_ns: t,
    });
    let peer_outputs = drain(&mut u);
    assert!(
        !peer_outputs
            .iter()
            .any(|o| matches!(o, Output::Route { epoch: 1, .. })),
        "peer ack alone must not route traffic back to epoch 1 while head is still draining: {peer_outputs:?}"
    );
    t += 10;

    // Head host-0 (launch 4) acknowledges Promote -> complete replica now serves -> emit Route!
    u.take(Input::Events {
        events: vec![EngineEvent::Report {
            host: "host-0".to_owned(),
            launch: 4,
            report: EngineReport::Serving { generation: 1 },
        }],
        now_ns: t,
    });
    let head_outputs = drain(&mut u);
    assert!(
        head_outputs.contains(&Output::Route {
            epoch: 1,
            share: WHOLE,
        }),
        "complete replica ack must emit Route back to epoch 1: {head_outputs:?}"
    );
    assert!(u.check().is_ok());
}
