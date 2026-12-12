//! Limits: what bounds a request's admission and a step's work. The waiting queue's bound; the
//! running requests the scheduler admits, and the slots a group holds for them; the calls and the
//! tokens one step charges; the pages a step must have placed before it launches; the batches a
//! group holds in flight; the consumer's window of events, which stops a request whose consumer is
//! slow and still lets its terminal through; and the step values a `Tune` changes in place.
//!
//! The window's numbers: 64 events per request, and a reserve of 2 for the terminal. Every event a
//! request is sent takes one credit, its `Scheduled` included, and a request's next step is
//! answered only while its credit covers the tokens of its steps in flight, those of the step and
//! the reserve, so a request whose consumer takes nothing is sent `64 - 1 - 2` tokens: it stops at
//! 61.

use std::num::NonZeroUsize;

use engine::batch::ScheduleOutput;
use engine::scheduler::Message;
use proto::request::{Event, FinishReason, RejectionKind, RequestId};
use storage::runtime::{Completion, Request};

use crate::harness::{A, BLOCK, Deployment, Harness, row_positions, token};

/// The tokens a request whose consumer takes no event is sent before its window stops it (module
/// documentation).
const UNCONSUMED: usize = 61;

/// The batches one step formed.
fn stepped(harness: &mut Harness) -> Vec<ScheduleOutput> {
    let before = harness.batches().len();
    harness.step();
    harness.batches().split_off(before)
}

/// Whether request `id` left the waiting queue: its `Scheduled` was sent.
fn scheduled(harness: &Harness, id: RequestId) -> bool {
    let events = harness.events(id);
    events
        .iter()
        .any(|event| matches!(event, Event::Scheduled { .. }))
}

/// The requests of `ids` that left the waiting queue and have not ended.
fn live(harness: &Harness, ids: &[RequestId]) -> usize {
    let running = ids
        .iter()
        .filter(|id| scheduled(harness, **id) && harness.terminal(**id).is_none());
    running.count()
}

/// The rejection request `id` was sent as its only event, if it was.
fn rejection(harness: &Harness, id: RequestId) -> Option<(RejectionKind, String)> {
    match &harness.events(id)[..] {
        [Event::Rejected { kind, message }] => Some((*kind, message.clone())),
        _ => None,
    }
}

/// The `Finished` of a token request of `prompt_tokens` that generated `completion_tokens`.
fn finished(reason: FinishReason, prompt_tokens: usize, completion_tokens: usize) -> String {
    let event = Event::Finished {
        reason,
        stop_reason: None,
        prompt_tokens,
        completion_tokens,
    };
    format!("{event:?}")
}

/// The cache positions request `id`'s rows wrote, over its batches in order.
fn written(harness: &Harness, id: RequestId) -> Vec<i32> {
    let batches = harness.batches_of(id);
    batches
        .iter()
        .flat_map(|batch| row_positions(batch, id))
        .collect()
}

/// The waiting queue's bound counts the requests that wait, not those that run, and a request that
/// leaves the queue makes room for one more.
#[test]
fn the_queue_bound_counts_the_waiting_requests_and_frees_as_they_are_admitted() {
    let mut harness = Deployment::tokens().slots(1).max_queued(2).build();
    let running = harness.submit(token(1, 6, 4));
    harness.run_until(10, |harness| !harness.tokens(running).is_empty());

    // One request runs and two wait: the queue is at its bound.
    let first = harness.submit(token(2, 6, 4));
    let second = harness.submit(token(3, 6, 4));
    let refused = harness.submit(token(4, 6, 4));
    let overloaded = Some((
        RejectionKind::Overloaded,
        "scheduler waiting queue is full".to_owned(),
    ));
    assert_eq!(rejection(&harness, refused), overloaded);
    assert!(harness.events(first).is_empty());
    assert!(harness.events(second).is_empty());

    // Once the first waiting request is admitted, the queue takes one more, and only one.
    harness.run_until(100, |harness| scheduled(harness, first));
    assert!(!scheduled(&harness, second));
    let taken = harness.submit(token(5, 6, 4));
    let refused = harness.submit(token(6, 6, 4));
    assert!(harness.events(taken).is_empty(), "it waits");
    assert_eq!(rejection(&harness, refused), overloaded);

    harness.settle(300);
    for id in [running, first, second, taken] {
        assert_eq!(harness.tokens(id).len(), 4, "{}", harness.summary());
    }
}

/// No more requests run at once than the groups hold slots for: `max_running_requests` is the slots
/// of the deployment, and an admission waits while that many run.
#[test]
fn no_more_requests_run_at_once_than_the_groups_hold_slots_for() {
    let mut harness = Deployment::tokens().slots(2).build();
    let ids: Vec<RequestId> = (1..=5).map(|id| harness.submit(token(id, 6, 5))).collect();

    let mut most = 0;
    for _ in 0..300 {
        if ids.iter().all(|id| harness.terminal(*id).is_some()) {
            break;
        }
        harness.step();
        let running = live(&harness, &ids);
        assert!(running <= 2, "{running} requests run at once");
        most = most.max(running);
    }
    assert_eq!(most, 2, "the bound is reached");
    harness.settle(100);
    for id in &ids {
        assert_eq!(harness.tokens(*id).len(), 5);
    }
}

/// A step charges at most `max_batch` calls over all its batches, and a batch holds at most the
/// rows of the largest bucket.
#[test]
fn a_step_charges_at_most_max_batch_calls() {
    let mut harness = Deployment::tokens().batch(2, 64).build();
    let ids: Vec<RequestId> = (1..=5).map(|id| harness.submit(token(id, 6, 6))).collect();

    let mut fullest = 0;
    for _ in 0..300 {
        if ids.iter().all(|id| harness.terminal(*id).is_some()) {
            break;
        }
        let formed = stepped(&mut harness);
        let calls: usize = formed.iter().map(|batch| batch.requests.len()).sum();
        assert!(calls <= 2, "a step charged {calls} calls");
        for batch in &formed {
            assert!(batch.shape.rows <= 2, "{:?}", batch.shape);
        }
        fullest = fullest.max(calls);
    }
    assert_eq!(fullest, 2, "the bound is reached");
    harness.settle(100);
    for id in &ids {
        assert_eq!(harness.tokens(*id).len(), 6);
    }
}

/// A step charges at most `max_num_batched_tokens` tokens over all its batches: a prefill chunk is
/// cut to the tokens the step has left, and its prompt's next chunk continues it.
#[test]
fn a_step_charges_at_most_max_num_batched_tokens() {
    let mut harness = Deployment::tokens().batch(8, 16).chunk(16).build();
    let first = harness.submit(token(1, 12, 3));
    let second = harness.submit(token(2, 12, 3));

    let mut steps = Vec::new();
    for _ in 0..100 {
        if [first, second]
            .iter()
            .all(|id| harness.terminal(*id).is_some())
        {
            break;
        }
        steps.push(stepped(&mut harness));
    }
    for formed in &steps {
        let tokens: usize = formed.iter().map(|batch| batch.columns.tokens()).sum();
        assert!(tokens <= 16, "a step charged {tokens} tokens");
    }

    // The first prefill step takes request 1's prompt whole and the four tokens it leaves of
    // request 2's; request 2's next chunk takes the rest.
    let chunks = |id: RequestId| -> Vec<Vec<i32>> {
        let prefills = harness.batches_of_function(id, "prefill");
        prefills
            .iter()
            .map(|batch| row_positions(batch, id))
            .collect()
    };
    assert_eq!(chunks(first), [(0..12).collect::<Vec<i32>>()]);
    assert_eq!(
        chunks(second),
        [(0..4).collect::<Vec<i32>>(), (4..12).collect()]
    );
    let together = steps.iter().any(|formed| {
        formed
            .iter()
            .any(|batch| batch.function == "prefill" && batch.requests == [first, second])
    });
    assert!(together, "the first chunks share one step");
    harness.settle(100);
    assert_eq!(harness.tokens(first).len(), 3);
    assert_eq!(harness.tokens(second).len(), 3);
}

/// A policy whose package states no step token budget is given the scheduler's: with buckets of
/// 16384 prefill tokens, three prompts of 3000 tokens admitted together are prefilled whole in one
/// step of 9000 tokens, above the 8192 tokens a policy declares by default.
#[test]
fn a_policy_that_states_no_token_budget_is_budgeted_by_the_scheduler() {
    const PROMPT: u32 = 3000;
    let mut harness = Deployment::tokens()
        .batch(8, 16384)
        .chunk(8192)
        .unstated_budget()
        // Room for the three prompts' blocks of 4 tokens, and for their admissions' responses.
        .kv_units(4096)
        .ring_bytes(1 << 20)
        .build();
    let ids: Vec<RequestId> = (1..=3)
        .map(|id| harness.submit(token(id, PROMPT, 2)))
        .collect();

    let mut prefills = Vec::new();
    for _ in 0..20 {
        let formed = stepped(&mut harness);
        prefills.extend(
            formed
                .into_iter()
                .filter(|batch| batch.function == "prefill"),
        );
        if !prefills.is_empty() {
            break;
        }
    }
    let [prefill] = &prefills[..] else {
        panic!("one step forms the first prefill: {}", harness.summary());
    };
    assert_eq!(prefill.requests, ids, "every prompt joins the step");
    assert_eq!(prefill.columns.tokens(), 3 * PROMPT as usize, "each whole");

    harness.settle(100);
    for id in ids {
        assert_eq!(harness.tokens(id).len(), 2);
    }
}

/// A request is admitted only onto a group with a free slot: with one slot on each of two groups, a
/// third request waits until a request ends, and runs on the group whose slot that request gave
/// back, while the other still runs.
#[test]
fn a_request_waits_for_a_free_slot_and_runs_where_one_was_given_back() {
    let mut harness = Deployment::tokens().copies(2).slots(1).build();
    let short = harness.submit(token(1, 6, 2));
    let long = harness.submit(token(2, 6, 30));
    let waiting = harness.submit(token(3, 6, 4));
    harness.run_until(10, |harness| {
        !harness.tokens(short).is_empty() && !harness.tokens(long).is_empty()
    });
    assert!(harness.events(waiting).is_empty(), "no slot is free");

    let group = |harness: &Harness, id: RequestId| harness.batches_of(id)[0].group;
    assert_ne!(group(&harness, short), group(&harness, long));
    harness.run_until(100, |harness| scheduled(harness, waiting));
    assert!(harness.terminal(short).is_some());
    assert!(
        harness.terminal(long).is_none(),
        "it took the first slot free"
    );

    harness.settle(200);
    let freed = group(&harness, short);
    let groups = harness.batches_of(waiting).into_iter();
    assert!(groups.map(|batch| batch.group).all(|of| of == freed));
    assert_eq!(harness.tokens(waiting).len(), 4);
    assert_eq!(harness.tokens(long).len(), 30);
}

/// A slot row a request gave back takes another request only once the buffer pool freed it: the
/// pool takes the request's `Detach` at once, and frees its row once the group's `completed` word
/// passed the batch the `Detach` was stamped behind. With two slots, the short request ends while
/// the long one's next batch is still on the device, and its `Detach` is stamped behind that
/// batch: while the device keeps it, the request that waits for a slot is not attached, and once
/// it returned, that request takes the slot and runs to its end.
#[test]
fn a_returned_slot_takes_a_request_once_the_batches_its_detach_was_stamped_behind_returned() {
    let mut harness = Deployment::tokens().slots(2).build();
    harness.fake.hold();
    let short = harness.submit(token(1, 6, 3));
    let long = harness.submit(token(2, 6, 40));
    let waiting = harness.submit(token(3, 6, 3));

    // The device returns its oldest batch and keeps the one launched after it.
    for _ in 0..100 {
        harness.step();
        if harness.fake.held() > 1 {
            harness.fake.release(1);
        }
        if harness.terminal(short).is_some() {
            break;
        }
    }
    assert_eq!(harness.tokens(short).len(), 3, "{}", harness.summary());
    assert!(
        harness.fake.held() > 0,
        "the long request's batch is on the device"
    );

    // The device keeps that batch a while: the short request's row is still the pool's.
    harness.run(5);

    harness.fake.resume();
    harness.run_until(200, |harness| harness.terminal(waiting).is_some());
    assert!(
        harness.terminal(long).is_none(),
        "the long request still runs"
    );
    assert_eq!(
        format!("{:?}", harness.terminal(waiting).unwrap()),
        finished(FinishReason::MaxTokens, 6, 3),
        "{}",
        harness.summary()
    );
}

/// A step launches only once the buffer pool placed every page it writes: while the `Place` of
/// one request's `Grow` is withheld, no batch of the step that reserved it runs, and the rows
/// that ran wrote only positions of blocks their request held; once the placement arrives, the
/// step launches and the request continues where it stopped: a `Launch` exists only after the core
/// accepted its step and the pool placed every position it writes.
#[test]
fn a_step_launches_only_once_the_pool_placed_every_page_it_writes() {
    let mut harness = Deployment::tokens().build();
    let id = harness.submit(token(1, 5, 40));
    harness.run_until(20, |harness| harness.tokens(id).len() >= 2);
    let owner = harness.owner(id, A).unwrap();
    harness.pool.withhold(move |request, completion| {
        matches!(request, Request::Grow { .. })
            && matches!(completion, Completion::Place { owner: of, .. } if *of == owner)
    });

    let mut idle = 0;
    for _ in 0..60 {
        let formed = stepped(&mut harness);
        if formed.iter().any(|batch| batch.requests.contains(&id)) {
            idle = 0;
        } else {
            idle += 1;
        }
        if idle == 5 {
            break;
        }
    }
    assert_eq!(idle, 5, "its step waits for its pages");
    assert!(harness.pool.withheld() > 0);

    // Every position it wrote lies in a block it holds.
    let entries = harness.fake.entries(A);
    let held = entries
        .iter()
        .filter(|((_, class, _), entry)| *class == 0 && entry.owner == owner)
        .count();
    let last = written(&harness, id).into_iter().max().unwrap();
    assert!(
        last < (held as u32 * BLOCK) as i32,
        "{last} beyond {held} blocks"
    );

    harness.pool.release();
    harness.settle(200);
    assert_eq!(harness.tokens(id).len(), 40);
    let positions = written(&harness, id);
    assert_eq!(positions, (0..44).collect::<Vec<i32>>(), "it continues");
}

/// A group holds at most its queue depth of batches on the device: while none returns, the steps
/// form no more for it.
#[test]
fn a_group_holds_at_most_its_queue_depth_of_batches_on_the_device() {
    for depth in [1, 3] {
        let mut harness = Deployment::tokens().queue_depth(depth).build();
        harness.fake.hold();
        let mut most = 0;
        for id in 1..=10 {
            harness.submit(token(id, 6, 4));
            harness.step();
            let held = harness.fake.held();
            assert!(held <= depth, "{held} batches on the device, depth {depth}");
            most = most.max(held);
        }
        assert_eq!(most, depth, "the depth is reached");

        harness.fake.resume();
        harness.settle(300);
        for id in 1..=10 {
            assert_eq!(harness.tokens(RequestId(id)).len(), 4);
        }
    }
}

/// A request whose consumer takes no event runs while its window holds the events of its next call
/// and its terminal, and then has no call in flight and keeps its slot, while other requests run to
/// their end; the credit its consumer returns lets it run to its own.
#[test]
fn a_slow_consumer_stops_its_request_at_its_window_while_others_run() {
    let mut harness = Deployment::tokens().build();
    let slow = harness.submit(token(1, 6, 200));
    harness.consume_by_hand(slow);
    harness.run_until(200, |harness| harness.tokens(slow).len() >= UNCONSUMED);
    let owner = harness.owner(slow, A).unwrap();
    let carried = harness.batches_of(slow).len();

    let other = harness.submit(token(2, 6, 10));
    harness.run_until(100, |harness| harness.terminal(other).is_some());
    harness.run(10);
    assert_eq!(harness.tokens(other).len(), 10);
    assert_eq!(harness.tokens(slow).len(), UNCONSUMED);
    assert_eq!(harness.events(slow).len(), UNCONSUMED + 1);
    assert_eq!(harness.batches_of(slow).len(), carried, "no call of it ran");
    let detached = harness
        .taken()
        .into_iter()
        .any(|request| matches!(request, Request::Detach { owner: of, .. } if of == owner));
    assert!(!detached, "it keeps its slot");

    // The consumer takes every event it was sent, as it is sent.
    let mut taken = 0;
    harness.run_until(400, |harness| {
        let sent = harness.events(slow).len();
        harness.apply(Message::Consumed(slow, (sent - taken) as u32));
        taken = sent;
        harness.terminal(slow).is_some()
    });
    assert_eq!(harness.tokens(slow).len(), 200);
    assert_eq!(
        format!("{:?}", harness.terminal(slow).unwrap()),
        finished(FinishReason::MaxTokens, 6, 200)
    );
}

/// The window keeps room for a request's terminal: a request whose last call leaves the window its
/// reserve ends at its limit with no credit returned, and a request stopped at its window is sent
/// its cancel's terminal at once.
#[test]
fn a_terminal_is_sent_behind_a_full_window() {
    let mut harness = Deployment::tokens().build();
    let ending = harness.submit(token(1, 6, UNCONSUMED));
    let stopped = harness.submit(token(2, 6, 200));
    harness.consume_by_hand(ending);
    harness.consume_by_hand(stopped);
    harness.run_until(300, |harness| {
        harness.terminal(ending).is_some() && harness.tokens(stopped).len() >= UNCONSUMED
    });
    harness.run(5);

    let events = harness.events(ending);
    assert_eq!(events.len(), UNCONSUMED + 2);
    assert_eq!(
        format!("{:?}", events.last().unwrap()),
        finished(FinishReason::MaxTokens, 6, UNCONSUMED)
    );

    assert_eq!(harness.tokens(stopped).len(), UNCONSUMED);
    harness.apply(Message::Cancel(stopped, FinishReason::Cancelled));
    assert_eq!(
        format!("{:?}", harness.terminal(stopped).unwrap()),
        finished(FinishReason::Cancelled, 6, UNCONSUMED)
    );
    assert_eq!(harness.events(stopped).len(), UNCONSUMED + 2);
    harness.settle(100);
}

/// A change of the step values serves from the next step on, without a new policy instance:
/// a queue bound that arrives refuses the submissions beyond it, and one that leaves admits them
/// again.
#[test]
fn step_values_take_effect_at_the_next_step() {
    let mut harness = Deployment::tokens().slots(1).build();
    let running = harness.submit(token(1, 6, 4));
    harness.run_until(10, |harness| !harness.tokens(running).is_empty());
    let overloaded = Some((
        RejectionKind::Overloaded,
        "scheduler waiting queue is full".to_owned(),
    ));

    // No bound: two requests wait beside the running one.
    let first = harness.submit(token(2, 6, 4));
    let second = harness.submit(token(3, 6, 4));
    assert!(harness.events(first).is_empty() && harness.events(second).is_empty());

    // A bound of two arrives: the queue is at it from the next step on.
    harness.tune(|tuning| tuning.max_queued_requests = NonZeroUsize::new(2));
    harness.step();
    let refused = harness.submit(token(4, 6, 4));
    assert_eq!(rejection(&harness, refused), overloaded);

    // The bound leaves again: the queue takes one more.
    harness.tune(|tuning| tuning.max_queued_requests = None);
    harness.step();
    let taken = harness.submit(token(5, 6, 4));
    assert_ne!(rejection(&harness, taken), overloaded);

    harness.settle(400);
    for id in [running, first, second, taken] {
        assert_eq!(harness.tokens(id).len(), 4, "{}", harness.summary());
    }
}

/// A kernel generation's graphs bound the steps from the boundary that installs them on
/// (`Message::SetGraphs`): every batch formed after it fits their shapes, and a request asking
/// for more candidates a position than they compute is rejected at its arrival while one within
/// them is served; the serving graphs, given back, bound the steps again as before (the
/// generation's `max_logprobs` and buckets; the architecture's kernel generations).
#[test]
fn a_generation_s_graphs_bound_the_steps_from_the_next_one_on() {
    const ROWS: u32 = 2;
    const TOKENS: u32 = 16;

    let serving = Deployment::tokens();
    let mut harness = serving.clone().build();
    let switch = |harness: &mut Harness, graphs: engine::scheduler::GraphLimits| {
        let (reply, paused) = crossbeam_channel::bounded(1);
        harness.apply(Message::Pause(reply));
        harness.run_until(40, |_| !paused.is_empty());
        let (reply, switched) = crossbeam_channel::bounded(1);
        harness.apply(Message::SetGraphs(std::sync::Arc::new(graphs), reply));
        switched.try_recv().unwrap();
        harness.apply(Message::Resume);
    };
    let asking = |id: u64, candidates: u32| {
        let mut request = token(id, 6, 2);
        request.sampling.n_logprobs = candidates;
        request
    };
    let ids: Vec<RequestId> = (1..=6)
        .map(|id| harness.submit(token(id, 10, 12)))
        .collect();
    harness.run_until(50, |harness| harness.tokens(ids[0]).len() >= 2);

    // The generation captures steps of two rows and sixteen prefill tokens, and three
    // candidates a position.
    let mut generation = Deployment::tokens().batch(ROWS, TOKENS).graphs();
    generation.max_logprobs = 3;
    switch(&mut harness, generation);
    let formed = harness.batches().len();
    let beyond = harness.submit(asking(7, 4));
    let within = harness.submit(asking(8, 3));
    let long = harness.submit(token(9, 40, 2));
    harness.settle(400);

    let Some((RejectionKind::Invalid, message)) = rejection(&harness, beyond) else {
        panic!("{:?}", harness.events(beyond));
    };
    assert!(message.contains("logprobs"), "{message}");
    for id in ids.iter().chain([&within, &long]) {
        assert!(
            matches!(harness.terminal(*id), Some(Event::Finished { .. })),
            "{:?}",
            harness.events(*id)
        );
    }
    let after = harness.batches().split_off(formed);
    assert!(!after.is_empty());
    for batch in &after {
        assert!(
            batch.shape.rows <= ROWS && batch.shape.tokens <= TOKENS,
            "{} of {} rows and {} tokens",
            batch.function,
            batch.shape.rows,
            batch.shape.tokens
        );
    }

    // The serving graphs again: a request of four candidates is served, and steps carry more
    // than two rows.
    switch(&mut harness, serving.graphs());
    let formed = harness.batches().len();
    let served: Vec<RequestId> = (10..=13).map(|id| harness.submit(asking(id, 4))).collect();
    harness.settle(400);
    for id in &served {
        assert!(
            matches!(harness.terminal(*id), Some(Event::Finished { .. })),
            "{:?}",
            harness.events(*id)
        );
    }
    let widest = harness.batches()[formed..]
        .iter()
        .map(|batch| batch.shape.rows)
        .max();
    assert!(widest > Some(ROWS), "{widest:?}");
}
