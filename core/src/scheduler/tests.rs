use std::collections::{BTreeMap, BTreeSet};

use super::recorded::finished;
use super::*;
use crate::machine::{drain, replay};
use crate::registry::Registry;

/// The answer that computes, on each group `plan` names, the requests it lists with their
/// tokens. Every group and request it names is one the decision lends.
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

/// The answer that computes on the first group the decision lends, if `group`, the lent
/// requests at the distinct positions `work` lists, each with its tokens.
fn positional<'s>(
    requests: Candidates<'s, RequestId>,
    groups: Candidates<'s, GroupId>,
    group: bool,
    work: &[(usize, NonZeroU32)],
) -> Answer<'s> {
    let Some((first, _)) = groups.split().into_iter().next().filter(|_| group) else {
        return Vec::new();
    };
    let mut picks: Vec<Option<Pick<'s, RequestId>>> = requests
        .split()
        .into_iter()
        .map(|(pick, _)| Some(pick))
        .collect();
    let work = work
        .iter()
        .map(|&(position, tokens)| (picks[position].take().expect("distinct"), tokens))
        .collect();
    vec![(first, work)]
}

/// Two requests on one group, the model stating two tokens for request 1's next step and one
/// for request 2's.
fn two_requests() -> Scheduler {
    let budget = Budget {
        tokens: 2,
        requests: 2,
        queue_depth: 1,
        call_window: 1,
    };
    let mut scheduler = Scheduler::new(1, budget, 2);

    scheduler.take(Input::Demand {
        request: 1,
        pending: 2,
    });
    scheduler.take(Input::Demand {
        request: 2,
        pending: 1,
    });
    assert!(drain(&mut scheduler).is_empty());

    scheduler
}

/// Every answer a schedule can give the decision of [`two_requests`] (requests 1 and 2 lent
/// at positions 0 and 1, group 0 lent): no batch, or a batch of group 0 computing up to two
/// distinct requests of one to three tokens each.
fn every_answer() -> Vec<(bool, Vec<(usize, NonZeroU32)>)> {
    let counts: Vec<NonZeroU32> = (1..=3).filter_map(NonZeroU32::new).collect();
    let mut works = vec![Vec::new()];
    for first in 0..2 {
        for &tokens in &counts {
            works.push(vec![(first, tokens)]);
            for &others in &counts {
                works.push(vec![(first, tokens), (1 - first, others)]);
            }
        }
    }

    let mut answers = vec![(false, Vec::new())];
    answers.extend(works.into_iter().map(|work| (true, work)));
    answers
}

/// The step's decision of `batches` as a schedule answering it with picks would meet it: `Ok`
/// when it accepts them, `Err(None)` when the decision lends no group, request or token count
/// it names, else the fault it refuses them with.
fn decided(scheduler: &Scheduler, batches: &[Batch]) -> Result<(), Option<Fault>> {
    let mut unlent = false;
    let judged = scheduler.dry_run(|requests, groups| {
        let mut requests: BTreeMap<RequestId, Pick<'_, RequestId>> = requests
            .split()
            .into_iter()
            .map(|(pick, id)| (id, pick))
            .collect();
        let mut groups: BTreeMap<GroupId, Pick<'_, GroupId>> = groups
            .split()
            .into_iter()
            .map(|(pick, id)| (id, pick))
            .collect();

        let mut answer = Vec::new();
        for batch in batches {
            let Some(group) = groups.remove(&batch.group) else {
                unlent = true;
                return Vec::new();
            };
            let mut work = Vec::new();
            for entry in &batch.work {
                let (Some(request), Some(tokens)) = (
                    requests.remove(&entry.request),
                    NonZeroU32::new(entry.tokens),
                ) else {
                    unlent = true;
                    return Vec::new();
                };
                work.push((request, tokens));
            }
            answer.push((group, work));
        }
        answer
    });
    if unlent {
        Err(None)
    } else {
        judged.map_err(Some)
    }
}

/// `batches` with `work` added on `group`: appended to the group's batch, or a batch of its
/// own after the others.
fn added(batches: &[Batch], group: GroupId, work: Work) -> Vec<Batch> {
    let mut trial = batches.to_vec();
    match trial.iter_mut().find(|batch| batch.group == group) {
        Some(batch) => batch.work.push(work),
        None => trial.push(Batch {
            group,
            work: vec![work],
        }),
    }
    trial
}

/// From `proposal`, every piece of work over `groups`, `requests` and token counts up to 3:
/// `accepts` answers what the step's decision answers of the proposal with it added, and each
/// accepted one is followed further.
fn follow(
    scheduler: &Scheduler,
    proposal: &Proposal,
    groups: &[GroupId],
    requests: &[RequestId],
) -> usize {
    let mut judged = 0;
    for &group in groups {
        for &request in requests {
            for tokens in 0..=3 {
                let work = Work { request, tokens };
                let trial = added(proposal.batches(), group, work.clone());
                let accepted = scheduler.accepts(proposal, group, &work);

                match (&accepted, decided(scheduler, &trial)) {
                    (Ok(()), Ok(()))
                    | (
                        Err(Refusal::Group(_) | Refusal::Request(_) | Refusal::Empty(_)),
                        Err(None),
                    ) => {}
                    (Err(Refusal::Fault(fault)), Err(Some(decided))) => {
                        assert_eq!(*fault, decided)
                    }
                    (accepted, decided) => panic!(
                        "work {work:?} on group {group} beside {:?}: accepts {accepted:?}, the decision {decided:?}",
                        proposal.batches()
                    ),
                }
                judged += 1;

                if accepted.is_ok() {
                    let mut next = Proposal::new();
                    for batch in proposal.batches() {
                        for work in &batch.work {
                            assert!(next.push(batch.group, work.clone()));
                        }
                    }
                    assert!(next.push(group, work));
                    assert_eq!(next.batches(), &trial);
                    judged += follow(scheduler, &next, groups, requests);
                }
            }
        }
    }
    judged
}

/// A step formed one piece of work at a time is judged as the step's decision judges the
/// whole step: over two groups, a request pinned to group 1 by a step in flight, a request
/// with no tokens waiting and one the scheduler does not hold, every piece of work `accepts`
/// accepts or refuses beside every proposal it accepted is what the decision accepts or
/// refuses of the step with it added, with the same fault.
#[test]
fn a_step_formed_call_by_call_is_judged_as_the_whole_step() {
    let budget = Budget {
        tokens: 5,
        requests: 3,
        queue_depth: 2,
        call_window: 2,
    };
    let mut scheduler = Scheduler::new(2, budget, u32::MAX);
    for (request, pending) in [(1, 2), (2, 1), (3, 1), (4, 0)] {
        scheduler.take(Input::Demand { request, pending });
    }
    scheduler.dispatch(|requests, groups| named(requests, groups, &[(1, &[(3, 1)])]));
    assert!(matches!(
        drain(&mut scheduler).as_slice(),
        [Output::Launch(_)]
    ));
    scheduler.take(Input::Demand {
        request: 3,
        pending: 2,
    });
    assert!(drain(&mut scheduler).is_empty());

    let judged = follow(&scheduler, &Proposal::new(), &[0, 1, 2], &[1, 2, 3, 4, 5]);
    assert!(judged > 1000, "the walk judged {judged} pieces of work");
}

#[test]
fn whatever_a_schedule_answers_the_step_is_legal_or_refused_whole() {
    let start = two_requests();
    assert_eq!(start.runnable(), (vec![1, 2], vec![0]));
    let (mut accepted, mut refused) = (0, 0);

    for (group, work) in every_answer() {
        let judged = start.dry_run(|requests, groups| positional(requests, groups, group, &work));
        let mut scheduler = two_requests();
        scheduler.dispatch(|requests, groups| positional(requests, groups, group, &work));
        let outputs = drain(&mut scheduler);
        assert!(scheduler.check_invariants().is_ok());

        if judged.is_err() {
            // The refusal is the only output, and the next decision sees the state the
            // refused one saw.
            assert!(matches!(outputs.as_slice(), [Output::Fault(_)]));
            assert_eq!(scheduler, start);
            refused += 1;
            continue;
        }

        let mut tokens = 0;
        let mut requests = BTreeSet::new();
        for output in &outputs {
            let Output::Launch(launch) = output else {
                panic!("an accepted first answer launches and faults nothing: {output:?}");
            };

            assert_eq!(launch.step(), 0);
            assert_eq!(launch.group(), 0);
            for work in &launch.batch().work {
                let pending = if work.request == 1 { 2 } else { 1 };

                assert!((1..=pending).contains(&work.tokens));
                assert!(requests.insert(work.request));
                assert_eq!(scheduler.pending(work.request), Some(0));
                tokens += work.tokens;
            }
        }

        assert!(tokens <= 2);
        accepted += 1;
    }

    assert!(accepted > 0 && refused > 0);
}

#[test]
fn a_schedule_that_passes_a_ready_request_over_is_at_fault_and_unregistered() {
    let mut schedules = Registry::new();
    schedules.register("schedule", "", "arrival").unwrap();
    schedules.register("schedule", "", "idle").unwrap();

    let mut scheduler = two_requests();
    let mut faults = Vec::new();

    // The schedule in effect answers no work, decision after decision, while both requests
    // are ready and the group is free.
    for now in 1..=3 {
        scheduler.dispatch(|requests, groups| named(requests, groups, &[]));
        scheduler.take(Input::Tick { now });

        for output in drain(&mut scheduler) {
            if let Output::Fault(fault) = output {
                schedules.unregister("schedule", "");
                faults.push(fault);
            }
        }
    }

    assert_eq!(
        faults,
        [Fault::Stalled {
            request: 1,
            steps: 3
        }]
    );
    assert_eq!(schedules.resolve("schedule", ""), Some(&"arrival"));
    assert_eq!(scheduler.now(), 3);

    // The requests lost nothing: the schedule it covered answers the next decision.
    scheduler.dispatch(|requests, groups| named(requests, groups, &[(0, &[(1, 1), (2, 1)])]));

    assert!(matches!(
        drain(&mut scheduler).as_slice(),
        [Output::Launch(_)]
    ));
}

#[test]
fn a_report_the_scheduler_did_not_ask_for_changes_nothing() {
    let mut scheduler = two_requests();

    // The end of a batch that never launched: a backend that took a timeout for an end.
    scheduler.take(finished(0, 0));
    assert_eq!(scheduler.refusals(), 1);
    assert!(drain(&mut scheduler).is_empty());
    assert!(scheduler.is_ready(1) && scheduler.is_ready(2));

    // A decision launches under its own step, and its launch ends only by that step's report.
    scheduler.dispatch(|requests, groups| named(requests, groups, &[(0, &[(1, 1)])]));
    assert!(matches!(
        drain(&mut scheduler).as_slice(),
        [Output::Launch(launch)] if launch.step() == 0
    ));

    scheduler.take(finished(1, 0));
    assert_eq!(scheduler.refusals(), 2);
    assert!(!scheduler.is_ready(1));

    // The end of the launched batch frees the group: request 2 is ready. Request 1 consumed
    // its stated step and waits for the model's next.
    scheduler.take(finished(0, 0));
    assert_eq!(scheduler.refusals(), 2);
    assert!(!scheduler.is_ready(1));
    assert!(scheduler.is_ready(2));
    assert_eq!(scheduler.runnable(), (vec![2], vec![0]));

    scheduler.take(Input::Demand {
        request: 1,
        pending: 1,
    });
    assert!(scheduler.is_ready(1));
    assert!(drain(&mut scheduler).is_empty());

    // An end already accepted is refused when reported again.
    scheduler.take(finished(0, 0));
    assert_eq!(scheduler.refusals(), 3);
    assert!(scheduler.check_invariants().is_ok());
}

#[test]
fn a_recorded_run_replays_to_the_same_outputs() {
    let budget = Budget {
        tokens: 2,
        requests: 2,
        queue_depth: 1,
        call_window: 1,
    };
    // Request 1 has two tokens stated; a decision asking three is refused whole and spends
    // no step, and one asking two launches under step 0.
    let started = || {
        let mut scheduler = Scheduler::new(1, budget, 2);
        scheduler.take(Input::Demand {
            request: 1,
            pending: 2,
        });
        scheduler
    };
    let mut scheduler = started();
    scheduler.dispatch(|requests, groups| named(requests, groups, &[(0, &[(1, 3)])]));
    assert_eq!(
        drain(&mut scheduler),
        [Output::Fault(Fault::BeyondPending {
            request: 1,
            tokens: 3,
            pending: 2
        })]
    );
    let launched = |scheduler: &mut Scheduler| {
        scheduler.dispatch(|requests, groups| named(requests, groups, &[(0, &[(1, 2)])]));
        drain(scheduler)
    };
    assert_eq!(
        launched(&mut scheduler),
        [Output::Launch(Launch {
            step: 0,
            batch: Batch {
                group: 0,
                work: vec![Work {
                    request: 1,
                    tokens: 2
                }]
            }
        })]
    );

    // The inputs after the decision replay to the outputs they gave.
    let inputs = || {
        vec![
            Input::Tick { now: 1 },
            finished(0, 0),
            Input::Demand {
                request: 1,
                pending: 1,
            },
        ]
    };
    let replaying = || {
        let mut scheduler = started();
        launched(&mut scheduler);
        scheduler
    };
    let recorded = || -> Vec<Vec<Output>> {
        let mut scheduler = replaying();
        inputs()
            .into_iter()
            .map(|input| {
                scheduler.take(input);
                drain(&mut scheduler)
            })
            .collect()
    };
    let trace = inputs().into_iter().zip(recorded());
    assert_eq!(replay(&mut replaying(), trace), Ok(()));

    // A trace whose recorded output the machine does not give is reported at its input.
    let mut outputs = recorded();
    outputs[1].push(Output::Fault(Fault::BeyondBudget));
    let trace = inputs().into_iter().zip(outputs);
    assert_eq!(replay(&mut replaying(), trace), Err(1));
}

#[test]
fn a_request_waits_for_its_window_and_for_the_model_to_state_its_next_step() {
    let budget = Budget {
        tokens: 4,
        requests: 2,
        queue_depth: 2,
        call_window: 1,
    };
    let mut scheduler = Scheduler::new(1, budget, 4);

    scheduler.take(Input::Demand {
        request: 1,
        pending: 3,
    });
    assert_eq!(scheduler.runnable(), (vec![1], vec![0]));

    // A chunk of the stated step launches; the launch consumes the statement whole.
    scheduler.dispatch(|requests, groups| named(requests, groups, &[(0, &[(1, 2)])]));
    assert!(matches!(
        drain(&mut scheduler).as_slice(),
        [Output::Launch(_)]
    ));
    assert_eq!(scheduler.pending(1), Some(0));
    assert!(!scheduler.is_ready(1));

    // The model states the next step while the first is in flight, but the request's window
    // holds one step: the decision does not lend it until the first lands.
    scheduler.take(Input::Demand {
        request: 1,
        pending: 1,
    });
    scheduler.take(Input::Tick { now: 1 });
    assert!(!scheduler.is_ready(1));
    assert_eq!(scheduler.runnable(), (vec![], vec![0]));

    scheduler.take(finished(0, 0));
    assert!(scheduler.is_ready(1));
    assert_eq!(scheduler.runnable(), (vec![1], vec![0]));
    assert!(scheduler.check_invariants().is_ok());
}

#[test]
fn scheduler_queue_depth_two_pipelining_and_isolation() {
    let mut sched = Scheduler::new(
        2,
        Budget {
            tokens: 8,
            requests: 4,
            queue_depth: 2,
            call_window: 2,
        },
        4,
    );
    sched.take(Input::Demand {
        request: 1,
        pending: 4,
    });
    sched.take(Input::Demand {
        request: 2,
        pending: 2,
    });
    assert!(drain(&mut sched).is_empty());

    // Batch of step 0 on group 0: request 1 (2 tokens).
    sched.dispatch(|requests, groups| named(requests, groups, &[(0, &[(1, 2)])]));
    assert!(matches!(drain(&mut sched).as_slice(), [Output::Launch(_)]));
    assert_eq!(sched.group_in_flight(0), 1);
    assert_eq!(sched.request_in_flight(1), 1);
    assert!(sched.check_invariants().is_ok());

    // The model states request 1's next step while its first is in flight: it is lent again.
    sched.take(Input::Demand {
        request: 1,
        pending: 2,
    });
    assert_eq!(sched.runnable(), (vec![1, 2], vec![0, 1]));

    // Single-writer isolation refuses request 1 on group 1 while in flight on group 0.
    sched.dispatch(|requests, groups| named(requests, groups, &[(1, &[(1, 1)])]));
    assert_eq!(
        drain(&mut sched),
        [Output::Fault(Fault::Pinned {
            request: 1,
            group: 1
        })]
    );

    // Batch of step 1 pipelined on group 0: request 1 (2 tokens) and request 2 (2 tokens).
    sched.dispatch(|requests, groups| named(requests, groups, &[(0, &[(1, 2), (2, 2)])]));
    assert!(matches!(
        drain(&mut sched).as_slice(),
        [Output::Launch(launch)] if launch.step() == 1
    ));
    assert_eq!(sched.group_in_flight(0), 2);
    assert_eq!(sched.request_in_flight(1), 2);
    assert_eq!(sched.request_in_flight(2), 1);
    assert!(sched.check_invariants().is_ok());

    // A third request is ready on group 1. Group 0 is full and is not lent; request 2, whose
    // step runs on the full group 0, is not lent either.
    sched.take(Input::Demand {
        request: 3,
        pending: 1,
    });
    sched.take(Input::Demand {
        request: 2,
        pending: 1,
    });
    assert_eq!(sched.runnable(), (vec![3], vec![1]));

    // The end of step 1's batch is refused while step 0's runs ahead of it on group 0.
    sched.take(finished(1, 0));
    assert_eq!(sched.refusals(), 1);
    assert_eq!(sched.group_in_flight(0), 2);

    // Step 0's end leaves step 1's batch: request 1 has one step in flight, request 2 one.
    sched.take(finished(0, 0));
    assert!(drain(&mut sched).is_empty());
    assert_eq!(sched.group_in_flight(0), 1);
    assert_eq!(sched.request_in_flight(1), 1);
    assert_eq!(sched.request_in_flight(2), 1);
    assert!(sched.check_invariants().is_ok());

    // Step 1's end leaves nothing in flight; the requests keep their records.
    sched.take(finished(1, 0));
    assert_eq!(sched.group_in_flight(0), 0);
    assert_eq!(sched.request_in_flight(1), 0);
    assert_eq!(sched.request_in_flight(2), 0);
    assert_eq!(sched.pending(1), Some(0));
    assert!(sched.check_invariants().is_ok());

    // A drop while in flight strips the request from its batch, so a re-registration under
    // the same id starts clean and the batch's end touches it not.
    sched.dispatch(|requests, groups| named(requests, groups, &[(1, &[(3, 1)])]));
    assert!(matches!(
        drain(&mut sched).as_slice(),
        [Output::Launch(launch)] if launch.step() == 2
    ));
    sched.take(Input::Dropped { request: 3 });
    assert_eq!(sched.pending(3), None);
    sched.take(Input::Demand {
        request: 3,
        pending: 3,
    });
    sched.take(finished(2, 1));
    assert_eq!(sched.group_in_flight(1), 0);
    assert_eq!(sched.request_in_flight(3), 0);
    assert_eq!(sched.pending(3), Some(3));
    assert_eq!(sched.refusals(), 1);
    assert!(sched.check_invariants().is_ok());
}
