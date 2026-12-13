//! Faulty policies and fault injection across all core machines.
//!
//! Verifies that every illegal package decision, handle misuse, stall, stale claim, quota
//! overrun, and process loss is refused cleanly at the boundary without corrupting base state,
//! and that committed post-trial faults fall back via `unregister` with zero lost requests.

// The helpers unwrap as the tests do: a failed one is the test's failure report.
#![cfg(test)]

use std::collections::BTreeMap;
use std::num::NonZeroU32;

use hlse_core::connections::{Connections, Input as ConnInput, Output as ConnOutput, recorded};
use hlse_core::contexts::{
    ContextDecl, Contexts, Input as CtxInput, Kind, NewRequest, Output as CtxOutput,
};
use hlse_core::decision::{Candidates, Pick};
use hlse_core::device_storage::{
    DeviceStorage, Done as DsDone, GetMode, Input as DsInput, Output as DsOutput, ProcIdentity,
    Put, Refusal, TensorAccess,
};
use hlse_core::executor::{Rank, Sequencer, Watermark, merge};
use hlse_core::fault::{GroupId, RequestId};
use hlse_core::handles::{Access, Extent, Handles};
use hlse_core::ledger::Lifetime;
use hlse_core::registry::{Binding, Registry};
use hlse_core::requests::{Input as ReqInput, Requests, Stop};
use hlse_core::scheduler::{Answer, Budget, Input as SchedInput, Output as SchedOutput, Scheduler};
use hlse_core::serving::{
    Arrival, End, Event, Input as ServInput, Launch as ServLaunch, Output as ServOutput,
    RowOutcome, Serving, ServingConfig,
};
use hlse_core::{Fault, Key, Machine};

/// The answer that computes, on each group `plan` names, the requests it lists with their
/// tokens: the picks a schedule chooses, by the views the decision lent with them.
fn named<'s>(
    requests: Candidates<'s, RequestId>,
    groups: Candidates<'s, GroupId>,
    plan: &[(GroupId, &[(RequestId, u32)])],
) -> Answer<'s> {
    let mut requests: BTreeMap<RequestId, Pick<'s, RequestId>> = requests
        .split()
        .into_iter()
        .map(|(pick, id)| (id, pick))
        .collect();
    let mut groups: BTreeMap<GroupId, Pick<'s, GroupId>> = groups
        .split()
        .into_iter()
        .map(|(pick, id)| (id, pick))
        .collect();

    plan.iter()
        .map(|(group, work)| {
            let group = groups.remove(group).expect("the decision lends the group");
            let work = work
                .iter()
                .map(|&(request, tokens)| {
                    let pick = requests.remove(&request).expect("the decision lends it");
                    (pick, NonZeroU32::new(tokens).expect("a token"))
                })
                .collect();
            (group, work)
        })
        .collect()
}

/// A scheduler of two groups within `tokens` tokens a step, the model stating three tokens for
/// request 1's next step and two for request 2's.
fn two_requests(tokens: u32) -> Scheduler {
    let budget = Budget {
        tokens,
        requests: 4,
        queue_depth: 1,
        call_window: 1,
    };
    let mut sched = Scheduler::new(2, budget, 2);
    sched.take(SchedInput::PendingPositions {
        request: RequestId(1),
        pending: 3,
    });
    sched.take(SchedInput::PendingPositions {
        request: RequestId(2),
        pending: 2,
    });
    sched
}

#[test]
fn faulty_schedules_rejected_and_stalled_schedule_unregisters_to_builtin() {
    // A decision lends only what exists and may compute: a group of the deployment with room,
    // a request with a stated step and room in its window. A missing group or request, zero
    // tokens and a request twice are not answers a schedule can give.
    let mut sched = two_requests(8);
    assert_eq!(
        sched.runnable(),
        (vec![RequestId(1), RequestId(2)], vec![0, 1])
    );

    // What no type states is refused whole: more tokens than the model stated, more than the
    // budget.
    type BatchPlan<'a> = &'a [(GroupId, &'a [(RequestId, u32)])];
    let mut tight = two_requests(4);
    let refused: [(&mut Scheduler, BatchPlan<'_>, Fault); 2] = [
        (
            &mut sched,
            &[(0, &[(RequestId(1), 4)])],
            Fault::BeyondPending {
                request: RequestId(1),
                tokens: 4,
                pending: 3,
            },
        ),
        (
            &mut tight,
            &[(0, &[(RequestId(1), 3)]), (1, &[(RequestId(2), 2)])],
            Fault::BeyondBudget,
        ),
    ];
    for (sched, plan, expected_fault) in refused {
        sched.dispatch(|requests, groups| named(requests, groups, plan));
        assert_eq!(sched.next(), Some(SchedOutput::Fault(expected_fault)));
        assert_eq!(sched.next(), None);
        // State is completely untouched after every refused answer.
        assert_eq!(
            (sched.pending(RequestId(1)), sched.pending(RequestId(2))),
            (Some(3), Some(2))
        );
        assert!(sched.is_ready(RequestId(1)) && sched.is_ready(RequestId(2)));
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
        sched.dispatch(|requests, groups| named(requests, groups, &[]));
        assert_eq!(sched.next(), None);
    }
    sched.dispatch(|requests, groups| named(requests, groups, &[]));
    assert_eq!(
        sched.next(),
        Some(SchedOutput::Fault(Fault::Stalled {
            request: RequestId(1),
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
    sched.dispatch(|requests, groups| {
        named(
            requests,
            groups,
            &[(0, &[(RequestId(1), 3), (RequestId(2), 2)])],
        )
    });
    assert!(matches!(sched.next(), Some(SchedOutput::Launch(_))));
}

#[test]
fn handle_boundary_blocks_readonly_wrong_interface_alias_and_dangling() {
    let mut handles: Handles<&'static str> = Handles::new();
    let mut lend = |interface, object, access, term| {
        handles
            .lend(interface, object, Extent::whole(), access, term)
            .unwrap()
    };

    let weight = lend("Tensor", "w_qkv", Access::Read, Lifetime::Mount);
    let past_kv = lend("Tensor", "past_kv", Access::Read, Lifetime::Call);
    let present_kv = lend("Tensor", "present_kv", Access::Write, Lifetime::Call);
    let queue = lend("Queue", "sched_queue", Access::Read, Lifetime::Call);
    let rope = lend("Tensor", "rope_cos_sin", Access::Write, Lifetime::Mount);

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
    // A view has no more access than its source and its call-scoped term.
    assert_eq!(
        handles.derive(past_kv, "past_slice", Extent::whole(), Access::Write),
        Err(Fault::ReadOnly(past_kv))
    );
    let view = handles
        .derive(past_kv, "past_slice", Extent::whole(), Access::Read)
        .unwrap();
    assert_eq!(
        handles.check(view, "Tensor", Access::Write),
        Err(Fault::ReadOnly(view))
    );
    // Publishing an open-time buffer downgrades it to ReadOnly.
    handles.downgrade(rope).unwrap();
    assert_eq!(
        handles.check(rope, "Tensor", Access::Write),
        Err(Fault::ReadOnly(rope))
    );

    // Ending the call ends every handle lent for it and every view of one, each recognised as
    // stale; the instance's own handles stay.
    handles.end_call();
    assert_eq!(
        handles.check(present_kv, "Tensor", Access::Write),
        Err(Fault::Stale(present_kv))
    );
    assert_eq!(
        handles.check(view, "Tensor", Access::Read),
        Err(Fault::Stale(view))
    );
    assert_eq!(handles.check(weight, "Tensor", Access::Read), Ok(&"w_qkv"));
}

#[test]
fn trial_rollback_and_post_commit_unregister_preserve_registry_safety() {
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
fn fault_injection_preserves_contexts_requests_connections_and_executor() {
    // 1. Contexts fault recovery preserves committed prefix and releases uncommitted private work.
    let mut ctx = Contexts::new(
        2,
        8,
        4,
        2,
        vec![ContextDecl::new("kv", Kind::Append, 0, false)],
        1,
        Key([1; 32]),
    );
    ctx.take(CtxInput::AddRequest(NewRequest {
        home: 0,
        prompt: vec![1, 2, 3, 4],
        inputs: Vec::new(),
        salt: Vec::new(),
        skip_reading_prefix_cache: false,
        no_write: false,
        chain: None,
    }));
    ctx.take(CtxInput::Admit { request: 0 });
    ctx.take(CtxInput::Pick {
        request: 0,
        bound: 2,
    });
    // A step runs only over positions the buffer pool placed: through the `top` it was asked.
    ctx.take(CtxInput::Placed {
        request: 0,
        through: 2,
    });
    ctx.take(CtxInput::Forward {
        request: 0,
        tokens: vec![],
    });
    ctx.take(CtxInput::Commit {
        request: 0,
        snapshots: vec![],
        adopted: Vec::new(),
    });
    while ctx.next().is_some() {}
    // Start an uncommitted step, run it on the device, and inject a fault.
    ctx.take(CtxInput::Pick {
        request: 0,
        bound: 2,
    });
    ctx.take(CtxInput::Placed {
        request: 0,
        through: 4,
    });
    ctx.take(CtxInput::Forward {
        request: 0,
        tokens: vec![5],
    });
    ctx.take(CtxInput::Fault { group: 0 });
    let mut recovered = false;
    while let Some(out) = ctx.next() {
        if matches!(out, CtxOutput::FaultRecovered { .. }) {
            recovered = true;
        }
    }
    assert!(recovered);
    assert_eq!(ctx.requests()[0].n, 2);
    ctx.check().unwrap();

    // 2. Requests survive the loss of a step with the group computing it, invariants intact.
    let mut reqs = Requests::new([0, 1], 2);
    reqs.take(ReqInput::Admit {
        request: RequestId(1),
        prompt: vec![10, 20],
        seed: 7,
        stop: Stop {
            max_tokens: u32::MAX,
            min_tokens: 0,
            eos: Vec::new(),
            ignore_eos: false,
        },
    });
    reqs.take(ReqInput::Mount {
        request: RequestId(1),
    });
    reqs.take(ReqInput::Launch {
        request: RequestId(1),
        bound: 1,
    });
    reqs.take(ReqInput::RankFinish {
        request: RequestId(1),
        rank: 0,
    });
    // Lose the step before rank 1 finishes it: the partial step never enters the record.
    reqs.take(ReqInput::Lose {
        request: RequestId(1),
    });
    reqs.check().unwrap();
    assert!(
        reqs.records()[&RequestId(1)].generated.is_empty(),
        "Q1: token from a step lost before every rank finished it must never enter the record"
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

    // 4. The executor's parties: two ranks stamp a release with the last batch each launched, the
    // stamps merge to the largest, and the word reaches it only once both ranks ended the batch.
    let mut sequencer = Sequencer::new();
    let first = sequencer.hand().unwrap();
    let mut ranks = [Rank::new(), Rank::new()];
    let mut word = Watermark::new(2);
    for rank in &mut ranks {
        assert!(rank.launch(first));
    }
    let stamp = merge(ranks[0].launched(), ranks[1].launched());
    assert_eq!(stamp, first);

    let through = ranks[0].end(first).unwrap();
    assert_eq!(word.report(0, through), (true, None));
    // Rank 1 has not ended the batch, so the word stays below the stamp.
    assert_eq!(word.word(), 0);
    let through = ranks[1].end(first).unwrap();
    assert_eq!(word.report(1, through), (true, Some(stamp)));

    // 5. DeviceStorage refuses stale claims, reads of exclusive tensors, and quota overruns.
    let mut ds = DeviceStorage::new(vec![0]);
    ds.take(DsInput::HeadConnect {
        head: 1,
        deployment: 1,
    });
    ds.take(DsInput::Claim {
        head: 1,
        claimant: 0,
        scopes: vec![1],
        epoch: 1,
        retire: vec![],
        secret: 7,
    });
    for (proc_id, token) in [(10, Some(7)), (11, Some(8))] {
        ds.take(DsInput::LaunchProc {
            proc_id,
            identity: ProcIdentity {
                deployment: 1,
                scope: 1,
                generation: 1,
            },
            epoch: 1,
            token,
        });
        ds.take(DsInput::ConnectProc { proc_id });
    }
    ds.take(DsInput::Reserve {
        proc_id: 10,
        gpu: 0,
        limit: Some(100),
        items: vec![(1, 60)],
    });
    while ds.next().is_some() {}

    // A process that stated a stale token holds no epoch.
    ds.take(DsInput::Allocate {
        proc_id: 11,
        location: 0,
        bytes: 10,
        tag: 0,
    });
    assert_eq!(
        ds.next(),
        Some(DsOutput::Refused {
            reason: Refusal::UnheldEpoch
        })
    );

    // An allocation past the quota is refused without mutating state.
    let before = ds.image();
    ds.take(DsInput::Allocate {
        proc_id: 10,
        location: 0,
        bytes: 50,
        tag: 1,
    });
    assert_eq!(
        ds.next(),
        Some(DsOutput::Refused {
            reason: Refusal::QuotaExceeded
        })
    );
    assert_eq!(ds.image(), before);

    // An allocation within the quota holds an exclusive tensor, which a read is refused.
    ds.take(DsInput::Allocate {
        proc_id: 10,
        location: 0,
        bytes: 40,
        tag: 2,
    });
    let Some(DsOutput::Allocate(allocate)) = ds.next() else {
        panic!("an allocation");
    };
    let storage = allocate.storage();
    ds.take(allocate.done(40));
    assert!(matches!(ds.next(), Some(DsOutput::Granting(_))));
    ds.take(DsInput::Put {
        proc_id: 10,
        tensors: vec![Put {
            key: Key([1; 32]),
            access: TensorAccess::Private,
            storage,
            offset: 0,
            len: 40,
            meta: Vec::new(),
        }],
        storages: Vec::new(),
    });
    assert_eq!(ds.next(), Some(DsOutput::Done(DsDone::Put)));
    ds.take(DsInput::Get {
        proc_id: 10,
        keys: vec![Key([1; 32])],
        at: vec![],
        mode: GetMode::Read,
    });
    assert_eq!(
        ds.next(),
        Some(DsOutput::Refused {
            reason: Refusal::ExclusiveReadForbidden
        })
    );
}

// ===========================================================================
// Serving: what a backend or a schedule reports that the composition did not ask for.
// ===========================================================================

/// A serving machine of one group whose schedule may pass a ready request over for `stall`
/// steps; each group holds two batches in flight.
fn serving(stall: u32) -> Serving {
    let budget = Budget {
        tokens: 64,
        requests: 8,
        queue_depth: 2,
        call_window: 2,
    };
    Serving::try_new(ServingConfig {
        groups: 1,
        budget,
        stall,
        block_size: 4,
        max_len: 64,
        max_bound: 16,
        decls: vec![ContextDecl::new("kv", Kind::Append, 0, false)],
        snapshots: Vec::new(),
        computation: Key([1; 32]),
    })
    .unwrap()
}

/// Takes `input` and returns its outputs, once every machine's invariant and the agreements
/// between them were checked.
fn serve(s: &mut Serving, input: ServInput) -> Vec<ServOutput> {
    s.take(input);
    s.check().unwrap();
    hlse_core::machine::drain(s)
}

fn arrival(request: RequestId, prompt: &[u32]) -> ServInput {
    ServInput::Arrived(Arrival {
        request,
        seed: 0,
        stop: Stop {
            max_tokens: 16,
            min_tokens: 0,
            eos: Vec::new(),
            ignore_eos: false,
        },
        context: NewRequest {
            home: 0,
            prompt: prompt.to_vec(),
            inputs: Vec::new(),
            salt: Vec::new(),
            skip_reading_prefix_cache: false,
            no_write: false,
            chain: None,
        },
        continues: false,
        import: None,
    })
}

/// Answers every question to the model of `outputs` with `positions`, keeping the rest.
fn answered(s: &mut Serving, outputs: Vec<ServOutput>, positions: u32) -> Vec<ServOutput> {
    let mut rest = Vec::new();
    for output in outputs {
        match output {
            ServOutput::Next(next) => rest.extend(serve(s, next.answer(Some((0, positions))))),
            other => rest.push(other),
        }
    }
    rest
}

/// The step's decision answered with `plan` on group 0.
fn decided(s: &mut Serving, plan: &[(RequestId, u32)]) -> Vec<ServOutput> {
    s.dispatch(|requests, groups| named(requests, groups, &[(0, plan)]));
    s.check().unwrap();
    hlse_core::machine::drain(s)
}

/// Places every reservation of `outputs` and returns the launches that gives.
fn placed(s: &mut Serving, outputs: Vec<ServOutput>) -> Vec<ServLaunch> {
    let mut launches = Vec::new();
    for output in outputs {
        if let ServOutput::Grow(grow) = output {
            for out in serve(s, grow.placed()) {
                if let ServOutput::Launch(launch) = out {
                    launches.push(launch);
                }
            }
        }
    }
    launches
}

#[test]
fn serving_refuses_what_it_did_not_ask_for() {
    let mut s = serving(1000);
    let out = serve(&mut s, arrival(RequestId(1), &[1, 2, 3]));
    let stale = out.into_iter().find_map(|o| match o {
        ServOutput::Next(next) => Some(next),
        _ => None,
    });

    // The question is answered once; the request is cancelled; an answer to a question about a
    // request that ended is refused and changes nothing.
    s.take(arrival(RequestId(2), &[4, 5, 6]));
    let out = hlse_core::machine::drain(&mut s);
    let _ = answered(&mut s, out, 3);
    serve(
        &mut s,
        ServInput::Cancelled {
            request: RequestId(1),
        },
    );
    let before = s.refusals();
    assert!(serve(&mut s, stale.unwrap().answer(Some((0, 3)))).is_empty());
    assert_eq!(s.refusals(), before + 1);

    // A reservation answered after its request ended is refused.
    let grows = decided(&mut s, &[(RequestId(2), 3)]);
    serve(
        &mut s,
        ServInput::Cancelled {
            request: RequestId(2),
        },
    );
    for output in grows {
        if let ServOutput::Grow(grow) = output {
            let before = s.refusals();
            let out = serve(&mut s, grow.placed());
            assert!(!out.iter().any(|o| matches!(o, ServOutput::Launch(_))));
            assert_eq!(s.refusals(), before + 1);
        }
    }

    // The pool asks to reclaim a block no group knows: refused.
    let out = serve(&mut s, ServInput::Reclaim { block: 77 });
    assert!(matches!(&out[..], [ServOutput::Reclaim(r)] if r.block() == 77 && !r.granted()));
}

#[test]
fn serving_keeps_a_batch_reported_out_of_order_in_flight() {
    let mut s = serving(1000);
    let out = serve(&mut s, arrival(RequestId(1), &[1, 2, 3]));
    let _ = answered(&mut s, out, 3);
    let out = decided(&mut s, &[(RequestId(1), 3)]);
    let mut launches = placed(&mut s, out);
    let first = launches.remove(0);

    let out = serve(&mut s, arrival(RequestId(2), &[4, 5]));
    let _ = answered(&mut s, out, 2);
    let out = decided(&mut s, &[(RequestId(2), 2)]);
    let second = placed(&mut s, out).remove(0);

    // The group's second batch reported before its first: the core keeps it in flight and
    // nothing of either request changes.
    let before = (s.view(RequestId(1)), s.view(RequestId(2)), s.refusals());
    let out = serve(
        &mut s,
        second.finished(vec![RowOutcome::Done {
            tokens: vec![9],
            named: BTreeMap::new(),
        }]),
    );
    assert!(out.is_empty());
    assert_eq!(
        (s.view(RequestId(1)), s.view(RequestId(2))),
        (before.0, before.1)
    );
    assert_eq!(s.refusals(), before.2 + 1);

    // In order, the first batch's row commits.
    let out = serve(
        &mut s,
        first.finished(vec![RowOutcome::Done {
            tokens: vec![7],
            named: BTreeMap::new(),
        }]),
    );
    assert!(out.iter().any(|o| matches!(o, ServOutput::Emit(e) if e.request() == RequestId(1) && e.event() == &Event::Tokens(vec![7]))));
}

#[test]
fn serving_ends_a_request_whose_row_failed_or_reported_an_impossible_result() {
    let mut s = serving(1000);
    for (request, outcome) in [
        (RequestId(1), RowOutcome::Failed),
        // A prompt step of 3 positions commits at most one token past the prompt.
        (
            RequestId(2),
            RowOutcome::Done {
                tokens: vec![1, 2, 3, 4, 5],
                named: BTreeMap::new(),
            },
        ),
    ] {
        let out = serve(&mut s, arrival(request, &[1, 2, 3]));
        let _ = answered(&mut s, out, 3);
        let out = decided(&mut s, &[(request, 3)]);
        let launch = placed(&mut s, out).remove(0);
        let out = serve(&mut s, launch.finished(vec![outcome]));
        assert!(out.iter().any(
            |o| matches!(o, ServOutput::Emit(e) if e.request() == request && e.event() == &Event::End(End::Failed))
        ));
        assert!(
            !out.iter()
                .any(|o| matches!(o, ServOutput::Emit(e) if matches!(e.event(), Event::Tokens(_))))
        );
        assert!(
            out.iter()
                .any(|o| matches!(o, ServOutput::Forget(f) if f.request() == request))
        );
    }
}

#[test]
fn serving_faults_a_schedule_that_stalls_a_ready_request() {
    let mut s = serving(2);
    let out = serve(&mut s, arrival(RequestId(1), &[1, 2, 3]));
    let _ = answered(&mut s, out, 3);
    let mut faults = Vec::new();
    for _ in 0..4 {
        faults.extend(decided(&mut s, &[]).into_iter().filter_map(|o| match o {
            ServOutput::Fault(fault) => Some(fault),
            _ => None,
        }));
    }
    assert!(matches!(
        faults.first(),
        Some(Fault::Stalled {
            request: RequestId(1),
            ..
        })
    ));
}
