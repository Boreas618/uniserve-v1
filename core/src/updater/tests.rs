//! Unit and enumeration tests for [`Updater`].

use std::collections::BTreeSet;

use super::*;
use crate::harness;
use crate::machine::{Machine, drain};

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
    u.record_epoch(
        1,
        EpochRecord {
            status: EpochStatus::Serving,
            modules: "base".to_owned(),
            previous: None,
            generation: Some(1),
        },
    );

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
    replay_u.record_epoch(
        1,
        EpochRecord {
            status: EpochStatus::Serving,
            modules: "base".to_owned(),
            previous: None,
            generation: Some(1),
        },
    );
    assert_eq!(
        harness::replay_checked(&mut replay_u, trace, Updater::check),
        Ok(4)
    );
}

#[test]
fn shared_harness_enumerates_generation_updater_without_invariant_violations() {
    let mut start = Updater::new();
    start.record_epoch(
        1,
        EpochRecord {
            status: EpochStatus::Serving,
            modules: "base".to_owned(),
            previous: None,
            generation: Some(1),
        },
    );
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
                s.active.as_ref().map(|u| (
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
    u.record_epoch(
        1,
        EpochRecord {
            status: EpochStatus::Serving,
            modules: "base".to_owned(),
            previous: None,
            generation: Some(1),
        },
    );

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
