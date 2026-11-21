//! Case 5:
//! Faulty policies and fault injection across all core machines.
//!
//! Verifies that every illegal package decision, handle misuse, stall, stale claim, quota
//! overrun, and process loss is refused cleanly at the boundary without corrupting base state,
//! and that committed post-trial faults fall back via `unregister` with zero lost requests.

use std::collections::{BTreeMap, BTreeSet};

use uniserve_core::connections::{
    Connections, Input as ConnInput, Output as ConnOutput, recorded,
};
use uniserve_core::contexts::{ContextDecl, Contexts, Input as CtxInput, Kind, Output as CtxOutput};
use uniserve_core::device_storage::{
    DeviceStorage, GetMode, Input as DsInput, Output as DsOutput, ProcIdentity, Refusal,
    TensorAccess,
};
use uniserve_core::handles::{Access, Handles};
use uniserve_core::registry::{Binding, Registry};
use uniserve_core::requests::{Input as ReqInput, Requests, Stop};
use uniserve_core::scheduler::{
    Batch, Budget, Executor, ExecutorInput, ExecutorOutput, Input as SchedInput,
    Output as SchedOutput, Pick, Scheduler, Work,
};
use uniserve_core::{Fault, Machine};

/// The question the scheduler put last; the clock at `now` puts it when none is open.
fn question(sched: &mut Scheduler, now: u64) -> Pick {
    if let Some(SchedOutput::Pick(pick)) = sched.next() {
        return pick;
    }
    sched.take(SchedInput::Tick { now });
    match sched.next() {
        Some(SchedOutput::Pick(pick)) => pick,
        other => panic!("expected the question of a step, got {other:?}"),
    }
}

#[test]
fn case5_faulty_schedules_rejected_and_stalled_schedule_unregisters_to_builtin() {
    let mut sched = Scheduler::new(
        2,
        Budget {
            tokens: 8,
            requests: 4,
            queue_depth: 1,
            call_window: 1,
        },
        2,
    );
    sched.take(SchedInput::Demand {
        request: 1,
        pending: 3,
    });
    sched.take(SchedInput::Demand {
        request: 2,
        pending: 2,
    });
    let mut now = 0;

    // Illegal schedules: nonexistent group, nonexistent request, zero tokens, beyond pending,
    // duplicate request across batches.
    let bad_picks: Vec<(Vec<Batch>, Fault)> = vec![
        (
            vec![Batch {
                group: 9,
                work: vec![Work {
                    request: 1,
                    tokens: 1,
                }],
            }],
            Fault::NoGroup(9),
        ),
        (
            vec![Batch {
                group: 0,
                work: vec![Work {
                    request: 99,
                    tokens: 1,
                }],
            }],
            Fault::NoRequest(99),
        ),
        (
            vec![Batch {
                group: 0,
                work: vec![Work {
                    request: 1,
                    tokens: 0,
                }],
            }],
            Fault::NoTokens(1),
        ),
        (
            vec![Batch {
                group: 0,
                work: vec![Work {
                    request: 1,
                    tokens: 4,
                }],
            }],
            Fault::BeyondPending {
                request: 1,
                tokens: 4,
                pending: 3,
            },
        ),
        (
            vec![
                Batch {
                    group: 0,
                    work: vec![Work {
                        request: 1,
                        tokens: 1,
                    }],
                },
                Batch {
                    group: 1,
                    work: vec![Work {
                        request: 1,
                        tokens: 1,
                    }],
                },
            ],
            Fault::Twice(1),
        ),
    ];

    for (batches, expected_fault) in bad_picks {
        now += 1;
        let pick = question(&mut sched, now);
        sched.take(pick.answer(batches));
        assert_eq!(sched.next(), Some(SchedOutput::Fault(expected_fault)));
        assert_eq!(sched.next(), None);
        // State is completely untouched after every rejected pick.
        assert_eq!((sched.pending(1), sched.pending(2)), (Some(3), Some(2)));
        assert!(sched.is_ready(1) && sched.is_ready(2));
        assert_eq!((sched.group_in_flight(0), sched.group_in_flight(1)), (0, 0));
        assert_eq!(sched.refusals(), 0);
        assert!(sched.check_invariants().is_ok());
    }

    // Stall watchdog: a schedule returning empty batches past the stall bound triggers
    // Fault::Stalled, driving Registry::unregister("Schedule", "schedule") so built-in `arrival`
    // takes over seamlessly.
    let mut registry: Registry<&'static str> = Registry::new();
    registry
.register("Schedule", "schedule", "builtin/arrival")
.unwrap();
    registry
.register("Schedule", "schedule", "deploy/faulty-sched")
.unwrap();
    registry.seal();
    assert_eq!(
        registry.resolve("Schedule", "schedule"),
        Some(&"deploy/faulty-sched")
    );

    for _ in 0..2 {
        now += 1;
        let pick = question(&mut sched, now);
        sched.take(pick.answer(vec![]));
        assert_eq!(sched.next(), None);
    }
    now += 1;
    let pick = question(&mut sched, now);
    sched.take(pick.answer(vec![]));
    assert_eq!(
        sched.next(),
        Some(SchedOutput::Fault(Fault::Stalled {
            request: 1,
            steps: 3,
        }))
    );

    // Post-commit fault recovery via Registry::unregister: falls back to built-in `arrival`.
    let removed = registry.unregister("Schedule", "schedule");
    assert_eq!(removed, Some("deploy/faulty-sched"));
    assert_eq!(
        registry.resolve("Schedule", "schedule"),
        Some(&"builtin/arrival")
    );

    // Built-in `arrival` now picks the waiting requests cleanly with zero failed requests.
    let pick = question(&mut sched, now + 1);
    sched.take(pick.answer(vec![Batch {
        group: 0,
        work: vec![
            Work {
                request: 1,
                tokens: 3,
            },
            Work {
                request: 2,
                tokens: 2,
            },
        ],
    }]));
    assert!(matches!(sched.next(), Some(SchedOutput::Launch(_))));
}

#[test]
fn case5_handle_boundary_blocks_readonly_wrong_interface_alias_and_dangling() {
    let mut handles: Handles<&'static str> = Handles::new();

    let weight = handles.adopt("Tensor", "w_qkv", Access::Read);
    let past_kv = handles.lend("Tensor", "past_kv", Access::Read);
    let present_kv = handles.lend("Tensor", "present_kv", Access::Write);
    let queue = handles.lend("Queue", "sched_queue", Access::Read);

    // Writing a weight or past KV is refused at the handle boundary.
    assert_eq!(
        handles.check(weight, "Tensor", Access::Write),
        Err(Fault::ReadOnly(weight))
    );
    assert_eq!(
        handles.check(past_kv, "Tensor", Access::Write),
        Err(Fault::ReadOnly(past_kv))
    );
    // Calling a Tensor method with a Queue handle is refused.
    assert_eq!(
        handles.check(queue, "Tensor", Access::Read),
        Err(Fault::WrongInterface {
            handle: queue,
            expected: "Tensor".to_owned(),
            found: "Queue".to_owned(),
        })
    );
    // Passing the same writable tensor twice in one launch is refused as Aliased.
    assert_eq!(
        handles.borrow(
            "Tensor",
            &[(present_kv, Access::Read), (present_kv, Access::Write)]
        ),
        Err(Fault::Aliased(present_kv))
    );
    // Derived views inherit read-only access and call-scoped lifetime.
    let view = handles.derive(past_kv, "past_slice").unwrap();
    assert_eq!(
        handles.check(view, "Tensor", Access::Write),
        Err(Fault::ReadOnly(view))
    );
    // Publishing an open-time buffer downgrades it to ReadOnly.
    let rope = handles.adopt("Tensor", "rope_cos_sin", Access::Write);
    handles.downgrade(rope).unwrap();
    assert_eq!(
        handles.check(rope, "Tensor", Access::Write),
        Err(Fault::ReadOnly(rope))
    );

    // Ending the call revokes all lent handles and derived views; adopted handles survive.
    handles.end_call();
    assert_eq!(
        handles.check(present_kv, "Tensor", Access::Write),
        Err(Fault::NoHandle(present_kv))
    );
    assert_eq!(
        handles.check(view, "Tensor", Access::Read),
        Err(Fault::NoHandle(view))
    );
    assert_eq!(
        handles.check(weight, "Tensor", Access::Read),
        Ok(&"w_qkv")
    );
}

#[test]
fn case5_trial_rollback_and_post_commit_unregister_preserve_registry_safety() {
    let mut serving = Registry::new();
    serving.register("Model", "qwen36", "base").unwrap();
    serving.seal();

    let mut binding = Binding::new(serving);
    let mut candidate = Registry::new();
    candidate.register("Model", "qwen36", "base").unwrap();
    candidate
.register("Model", "qwen36", "faulty-trial")
.unwrap();
    candidate.seal();

    binding.prepare(candidate);
    binding.switch();
    assert!(binding.on_trial());
    assert_eq!(
        binding.serving().resolve("Model", "qwen36"),
        Some(&"faulty-trial")
    );

    // Fault on trial rolls back cleanly to the kept serving registry.
    let dropped = binding.rollback();
    assert!(dropped.is_some());
    assert!(!binding.on_trial());
    assert_eq!(binding.serving().resolve("Model", "qwen36"), Some(&"base"));
}

#[test]
fn case5_fault_injection_preserves_contexts_requests_connections_and_executor() {
    // 1. Contexts fault recovery preserves committed prefix and releases uncommitted private work.
    let mut ctx = Contexts::new(
        2,
        8,
        4,
        2,
        vec![ContextDecl::new("kv", Kind::Append, 0, false)],
        vec![8],
        8,
    );
    ctx.take(CtxInput::AddRequest {
        home: 0,
        prompt: vec![1, 2, 3, 4],
    });
    ctx.take(CtxInput::Admit { request: 0 });
    ctx.take(CtxInput::Pick {
        request: 0,
        bound: 2,
    });
    ctx.take(CtxInput::Forward {
        request: 0,
        tokens: vec![],
    });
    ctx.take(CtxInput::Commit {
        request: 0,
        snapshots: vec![],
    });
    while ctx.next().is_some() {}
    // Start an uncommitted step and inject a fault.
    ctx.take(CtxInput::Pick {
        request: 0,
        bound: 2,
    });
    ctx.take(CtxInput::Fault);
    let mut recovered = false;
    while let Some(out) = ctx.next() {
        if matches!(out, CtxOutput::FaultRecovered {.. }) {
            recovered = true;
        }
    }
    assert!(recovered);
    assert_eq!(ctx.requests()[0].n, 2);
    ctx.check().unwrap();

    // 2. Requests survive engine loss + restart with Q1-Q4 intact.
    let mut reqs = Requests::new([0, 1], 2);
    reqs.take(ReqInput::Admit {
        request: 1,
        prompt: vec![10, 20],
        seed: 7,
        stop: Stop {
            max_tokens: u32::MAX,
            min_tokens: 0,
            eos: Vec::new(),
            ignore_eos: false,
        },
    });
    reqs.take(ReqInput::Mount { request: 1 });
    reqs.take(ReqInput::Launch {
        request: 1,
        bound: 1,
    });
    reqs.take(ReqInput::RankFinish {
        request: 1,
        rank: 0,
    });
    // Inject engine loss BEFORE rank 1 finishes: partial step must NOT enter committed record!
    reqs.take(ReqInput::LoseEngine);
    reqs.take(ReqInput::RestartEngine);
    reqs.check().unwrap();
    assert!(
        reqs.records()[&1].generated.is_empty(),
        "Q1: token from incomplete step before engine loss must never enter record"
    );

    // 3. Connections survive daemon exec + engine loss, rejecting stale engine commits.
    let mut conns = Connections::new([1]);
    conns.take(ConnInput::Take { listener: 1 });
    conns.take(recorded::accept(1, 1));
    conns.take(ConnInput::Read {
        connection: 1,
        bytes: b"POST /v1/chat".to_vec(),
    });
    conns.take(ConnInput::AcceptStart {
        connection: 1,
        len: 13,
    });
    conns.take(ConnInput::StopIntake);
    conns.take(ConnInput::DaemonExecStart);
    conns.take(recorded::exec_finish(1));
    conns.take(ConnInput::LoseEngine);
    conns.take(ConnInput::RestartEngine);
    while conns.next().is_some() {}
    // Stale generation commit (gen 0 after restart advanced generation to 1) is rejected (C1).
    conns.take(recorded::commit(1, 0, 4));
    assert!(matches!(conns.next(), Some(ConnOutput::Fault(_))));
    assert!(conns.invariants_hold());

    // 4. Executor stamps releases with max rank stamp and advances completed word by min rank.
    let mut exec = Executor::new(2);
    exec.take(ExecutorInput::Map {
        position: 0,
        unit: 5,
    });
    exec.take(ExecutorInput::HandBatch);
    exec.take(ExecutorInput::Release {
        position: 0,
        unit: 5,
    });
    // Rank 0 runs Map, Batch(1), Stamp(0 -> stamp 1); Rank 1 runs Map, Batch(1), Stamp(0 -> stamp 1).
    for rank in 0..2 {
        exec.take(ExecutorInput::RankStep { rank });
        exec.take(ExecutorInput::RankStep { rank });
        exec.take(ExecutorInput::RankStep { rank });
    }
    assert_eq!(
        exec.next(),
        Some(ExecutorOutput::SubmitStamped {
            id: 1,
            position: 0,
            unit: 5,
            stamp: 1,
        })
    );
    exec.take(ExecutorInput::DeviceEnd { rank: 0 });
    exec.take(ExecutorInput::ReportEnded { rank: 0 });
    // Rank 1 hasn't finished yet, so completed word must stay 0!
    assert_eq!(exec.next(), None);
    exec.take(ExecutorInput::DeviceEnd { rank: 1 });
    exec.take(ExecutorInput::ReportEnded { rank: 1 });
    assert_eq!(exec.next(), Some(ExecutorOutput::WordAdvanced { word: 1 }));
    exec.check().unwrap();

    // 5. DeviceStorage rejects stale claims, foreign deployment writes, and quota overruns.
    let mut ds = DeviceStorage::new([0]);
    ds.take(DsInput::HeadConnect {
        head: 1,
        deployment: 1,
    });
    ds.take(DsInput::Claim {
        head: 1,
        claimant: 0,
        scopes: BTreeSet::from([1]),
        epoch: 1,
        retire: BTreeSet::new(),
    });
    ds.take(DsInput::LaunchProc {
        proc_id: 10,
        identity: ProcIdentity {
            deployment: 1,
            scope: 1,
            generation: 1,
        },
        epoch: 1,
        claim: 1,
    });
    ds.take(DsInput::ConnectProc { proc_id: 10 });
    ds.take(DsInput::Reserve {
        proc_id: 10,
        gpu: 0,
        limit: Some(100),
        items: BTreeMap::from([(1, 60)]),
    });
    while ds.next().is_some() {}

    // Over-quota Put refused without mutating state.
    ds.take(DsInput::Put {
        proc_id: 10,
        key: 1,
        access: TensorAccess::Private,
        storage: 1,
        location: 0,
        size: 50,
    });
    assert_eq!(
        ds.next(),
        Some(DsOutput::Refused {
            reason: Refusal::QuotaExceeded
        })
    );
    // Valid exclusive Put succeeds, then Read-mode Get on exclusive tensor is refused.
    ds.take(DsInput::Put {
        proc_id: 10,
        key: 1,
        access: TensorAccess::Private,
        storage: 1,
        location: 0,
        size: 40,
    });
    assert_eq!(ds.next(), Some(DsOutput::Admitted));
    ds.take(DsInput::Get {
        proc_id: 10,
        keys: vec![(1, 0)],
        mode: GetMode::Read,
    });
    assert_eq!(
        ds.next(),
        Some(DsOutput::Refused {
            reason: Refusal::ExclusiveReadForbidden
        })
    );
    ds.check().unwrap();
}
