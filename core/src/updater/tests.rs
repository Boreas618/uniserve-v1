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
                status: EpochStatus::Serving,
                modules: "base".to_owned(),
                previous: None,
                generation: Some(1),
            },
        )],
        unavailable: Vec::new(),
    });
    let _ = drain(u);
}

fn gen_spec() -> UpdateSpec {
    UpdateSpec {
        number: 1,
        digest: "d1".to_owned(),
        serving_epoch: 1,
        group: "engine".to_owned(),
        target_modules: "next".to_owned(),
        has_package_source: false,
        nodes: vec![
            Node::new(
                "rank-0".to_owned(),
                0,
                4,
                4,
                vec![Scope {
                    group: "model".to_owned(),
                    rank: 0,
                }],
                "L0".to_owned(),
                1,
            ),
            Node::new(
                "rank-1".to_owned(),
                1,
                5,
                5,
                vec![Scope {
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

    let inputs = vec![
        Input::Apply {
            spec: gen_spec(),
            now_ns: 10,
        },
        Input::Events {
            events: vec![
                EngineEvent::Report {
                    host: "rank-0".to_owned(),
                    launch: 4,
                    report: EngineReport::Prepared {
                        generation: 2,
                        uncompared: Vec::new(),
                    },
                },
                EngineEvent::Report {
                    host: "rank-1".to_owned(),
                    launch: 5,
                    report: EngineReport::Prepared {
                        generation: 2,
                        uncompared: Vec::new(),
                    },
                },
            ],
            now_ns: 20,
        },
        Input::Events {
            events: vec![
                EngineEvent::Report {
                    host: "rank-0".to_owned(),
                    launch: 4,
                    report: EngineReport::Switched { generation: 2 },
                },
                EngineEvent::Report {
                    host: "rank-1".to_owned(),
                    launch: 5,
                    report: EngineReport::Switched { generation: 2 },
                },
            ],
            now_ns: 30,
        },
        Input::Tick { now_ns: 1_030 },
    ];

    let mut trace = Vec::new();
    for input in inputs {
        u.take(input.clone());
        let out = drain(&mut u);
        assert!(u.check().is_ok());
        trace.push((input, out));
    }
    assert_eq!(u.stage_of(1), Some(Stage::Committed));
    assert_eq!(u.epochs()[&1].modules, "next");
    assert_eq!(u.epochs()[&1].status, EpochStatus::Serving);

    let mut replay_u = Updater::new();
    adopt_serving(&mut replay_u);
    assert_eq!(
        harness::replay_checked(&mut replay_u, trace, Updater::check),
        Ok(4)
    );
}

#[test]
fn shared_harness_enumerates_generation_updater_without_invariant_violations() {
    let mut start = Updater::new();
    adopt_serving(&mut start);
    start.take(Input::Apply {
        spec: gen_spec(),
        now_ns: 0,
    });
    let _ = drain(&mut start);

    let alphabet = vec![
        Input::Events {
            events: vec![EngineEvent::Report {
                host: "rank-0".to_owned(),
                launch: 4,
                report: EngineReport::Prepared {
                    generation: 2,
                    uncompared: Vec::new(),
                },
            }],
            now_ns: 10,
        },
        Input::Events {
            events: vec![EngineEvent::Report {
                host: "rank-1".to_owned(),
                launch: 5,
                report: EngineReport::Prepared {
                    generation: 2,
                    uncompared: Vec::new(),
                },
            }],
            now_ns: 10,
        },
        Input::Events {
            events: vec![EngineEvent::Report {
                host: "rank-0".to_owned(),
                launch: 4,
                report: EngineReport::Switched { generation: 2 },
            }],
            now_ns: 20,
        },
        Input::Events {
            events: vec![EngineEvent::Report {
                host: "rank-1".to_owned(),
                launch: 5,
                report: EngineReport::Switched { generation: 2 },
            }],
            now_ns: 20,
        },
        Input::Commit { now_ns: 30 },
        Input::Rollback {
            failure: Failure::new(FailureKind::Decision, "op".to_owned()),
            now_ns: 30,
        },
    ];

    let mut ends = BTreeSet::new();
    let report = harness::enumerate(
        start,
        6,
        Clone::clone,
        |s, _| s.clone(),
        |s| {
            format!(
                "{:?}|{:?}|{:?}",
                s.in_flight(),
                s.ended_updates(),
                s.phases.active.as_ref().map(|u| (
                    &u.acknowledged,
                    u.back,
                    u.commit_asked,
                    u.rollback_asked.is_some()
                ))
            )
        },
        |_| alphabet.clone(),
        Updater::check,
        |t| {
            for (_, stage) in t.post.ended_updates() {
                ends.insert(*stage);
            }
        },
    )
    .unwrap();

    assert!(report.states > 3 && report.transitions > 10);
    assert!(ends.contains(&Stage::Committed));
    assert!(ends.contains(&Stage::Abandoned));
}

#[test]
fn generation_rollback_settles_when_faulted_node_exits_during_rollback() {
    let mut u = Updater::new();
    adopt_serving(&mut u);

    // Prepare and switch both nodes into Trial.
    for input in [
        Input::Apply {
            spec: gen_spec(),
            now_ns: 10,
        },
        Input::Events {
            events: vec![
                EngineEvent::Report {
                    host: "rank-0".to_owned(),
                    launch: 4,
                    report: EngineReport::Prepared {
                        generation: 2,
                        uncompared: Vec::new(),
                    },
                },
                EngineEvent::Report {
                    host: "rank-1".to_owned(),
                    launch: 5,
                    report: EngineReport::Prepared {
                        generation: 2,
                        uncompared: Vec::new(),
                    },
                },
            ],
            now_ns: 20,
        },
        Input::Events {
            events: vec![
                EngineEvent::Report {
                    host: "rank-0".to_owned(),
                    launch: 4,
                    report: EngineReport::Switched { generation: 2 },
                },
                EngineEvent::Report {
                    host: "rank-1".to_owned(),
                    launch: 5,
                    report: EngineReport::Switched { generation: 2 },
                },
            ],
            now_ns: 30,
        },
    ] {
        u.take(input);
        let _ = drain(&mut u);
        assert!(u.check().is_ok());
    }
    assert_eq!(u.stage_of(1), Some(Stage::Trial));

    // Node 1 faults in Trial (triggering rollback across both nodes), node 0 rolls back,
    // and node 1 exits instead of reporting RolledBack: the update must settle to RolledBack.
    u.take(Input::Events {
        events: vec![EngineEvent::Report {
            host: "rank-1".to_owned(),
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
            host: "rank-0".to_owned(),
            launch: 4,
            report: EngineReport::RolledBack {
                reason: "rollback requested".to_owned(),
            },
        }],
        now_ns: 50,
    });
    let _ = drain(&mut u);
    assert!(u.check().is_ok());
    assert_eq!(u.stage_of(1), Some(Stage::Switching));

    u.take(Input::Events {
        events: vec![EngineEvent::Exit {
            host: "rank-1".to_owned(),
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

/// A program update of `gen_spec`'s two replicas, whose engines of launches 4 and 5 each hold
/// their world's first rank.
fn program_spec() -> UpdateSpec {
    UpdateSpec {
        form: UpdateForm::Program,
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
    assert!(others.contains(&Output::EpochSwitched { epoch: 1 }));
    assert_eq!(programs.len(), 1);
    let install = programs.remove(0);
    assert_eq!(
        (install.launch(), install.builds(), install.restores()),
        (5, false, false)
    );
    assert_eq!(u.stage_of(1), Some(Stage::Switching));

    u.take(install.swapped(30));
    let outputs = drain(&mut u);
    assert!(outputs.contains(&Output::EpochCommitted { epoch: 1 }));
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
    assert!(outputs.contains(&Output::EpochRolledBack { epoch: 1 }));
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
    assert_eq!(u.snapshot().map(|update| update.program), Some(true));

    u.take(programs.remove(0).declined(20));
    let (programs, others) = programs_of(drain(&mut u));
    assert!(programs.is_empty());
    let prepared: BTreeSet<u64> = others
        .iter()
        .filter_map(|output| match output {
            Output::Command(command) if *command.command() == EngineCommand::Prepare => {
                Some(command.launch())
            }
            _ => None,
        })
        .collect();
    assert_eq!(prepared, BTreeSet::from([4, 5]));
    assert_eq!(u.snapshot().map(|update| update.program), Some(false));
    assert_eq!(u.stage_of(1), Some(Stage::Preparing));
}

/// A retention of epoch 1's weights, whose engines are launches 4 and 5, of which `ended` were
/// reaped already.
fn retain_epoch_one(u: &mut Updater, ended: Vec<u64>) -> Vec<Output> {
    u.take(Input::Retain {
        engines: vec![("engine".to_owned(), 4), ("engine".to_owned(), 5)],
        ended,
        epochs: vec![1],
        hosts: vec!["rank-0".to_owned()],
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
    assert_eq!((keeps[0].host(), keeps[0].epoch()), ("rank-0", 1));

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
