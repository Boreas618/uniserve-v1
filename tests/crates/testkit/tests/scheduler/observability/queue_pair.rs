//! Queue pair (SD §8.1): the scheduler's end of its queue pair with the buffer pool (SD §3.1,
//! §3.5, §4.1; the architecture documentation, §11). Requests are held when the queues have no
//! room; each completion is matched to its request by its number, dropped when its owner is
//! gone, and passed to the executor before a batch reads it; a `Commit` outlives its owner's
//! `Detach`; a refusal of a request's pages fails that request; and every question the pool asks
//! the queue pair's allocator is answered once.
//!
//! The case of completions delayed and reordered with every request ending is L6's (`l6.rs`).
//! Every step of every case checks the scheduler's side of A1 to A4.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use engine::scheduler::Message;
use proto::request::{Event, FinishReason, GenerationRequest, RequestId};
use storage::runtime::{Cause, Completion, Request};

use crate::harness::{BLOCK, Deployment, Harness, prompt, token};

/// The requests the buffer pool took, each with its number, in the order taken.
fn numbered(harness: &Harness) -> Vec<(u64, Request)> {
    let taken = harness.pool.requests().iter();
    taken
        .map(|(_, id, request)| (id.0, request.clone()))
        .collect()
}

/// The completion the buffer pool wrote for the request it took under number `id`.
fn response_to(harness: &Harness, id: u64) -> Option<Completion> {
    let mut written = harness.pool.completions().iter();
    written
        .find(|(_, responded, _)| responded.0 == id)
        .map(|(_, _, completion)| completion.clone())
}

/// Token request `id` that may generate `max` tokens, whose prompt is request `of`'s prompt of
/// `tokens` tokens: it reads the blocks that request committed.
fn sharing(id: u64, of: u64, tokens: u32, max: usize) -> GenerationRequest {
    GenerationRequest {
        prompt_token_ids: prompt(of, tokens),
        ..token(id, tokens, max)
    }
}

/// While the buffer pool takes nothing, its submission queue fills: the scheduler holds the
/// requests it has no room for and forms no step whose pages are not placed; once the buffer
/// pool serves again, it writes what it held and every request runs to its end (SD §3.1; BP §10).
#[test]
fn a_stopped_pool_holds_the_requests_and_every_request_ends_once_it_serves_again() {
    let mut harness = Deployment::tokens().ring_bytes(256).build();
    let ids: Vec<RequestId> = (1..=4).map(|id| harness.submit(token(id, 5, 40))).collect();
    harness.run_until(30, |harness| {
        ids.iter().all(|id| harness.tokens(*id).len() >= 2)
    });

    harness.pool.stop(true);
    let taken = harness.pool.requests().len();
    harness.run(30);
    assert_eq!(
        harness.pool.requests().len(),
        taken,
        "a stopped pool takes nothing"
    );
    assert_eq!(harness.failure(), None);

    harness.pool.stop(false);
    harness.settle(400);
    for id in &ids {
        assert_eq!(harness.tokens(*id).len(), 40);
    }
}

/// The scheduler writes a request only while the completion queue has room for the responses of
/// every request outstanding: while the buffer pool withholds every response, it stops writing;
/// once released, every withheld response fits the completion queue at once (SD §3.1; BP §9).
#[test]
fn nothing_is_written_while_the_completion_queue_lacks_room_for_every_response() {
    const RING: usize = 512;
    let mut harness = Deployment::tokens().ring_bytes(RING).build();
    let before = harness.pool.requests().len();
    harness.pool.withhold(|_, _| true);
    for id in 1..=8 {
        harness.submit(token(id, 5, 4));
    }
    harness.run(10);
    // An allocator's answer consumes the pool's question and is responded to by nothing.
    let mut outstanding: Vec<(u64, Request)> = numbered(&harness).split_off(before);
    outstanding.retain(|(_, request)| !matches!(request, Request::Reply { .. }));
    assert!(!outstanding.is_empty());
    assert!(
        outstanding.len() < 16,
        "eight admissions of an `Attach` and a `Grow` each were not all written"
    );

    // The responses withheld fall due together at the next turn; a `Grow`'s waits for the
    // allocator's answer, which the scheduler writes at its next step.
    harness.pool.release();
    harness.pool.turn().unwrap();
    let bytes: usize = outstanding
        .iter()
        .filter_map(|(number, _)| {
            let completion = response_to(&harness, *number)?;
            let mut record = Vec::new();
            completion.encode(storage::runtime::RequestId(*number), &mut record);
            Some(record.len() + 8)
        })
        .sum();
    assert!(bytes > 0);
    assert!(
        bytes <= RING,
        "{bytes} bytes of responses in a ring of {RING}"
    );
}

/// A completion for an owner the scheduler gave up is dropped: a request cancelled while its
/// admission's responses were withheld has its owner detached, and its responses reach no worker
/// (SD §3.5 `responded`).
#[test]
fn a_completion_for_a_forgotten_owner_is_dropped() {
    let mut harness = Deployment::tokens().build();
    harness.pool.withhold(|_, _| true);
    let cancelled = harness.submit(token(1, 5, 4));
    let attached = |harness: &Harness| {
        harness
            .taken()
            .into_iter()
            .find_map(|request| match request {
                Request::Attach { owner, .. } => Some(owner),
                _ => None,
            })
    };
    harness.run_until(10, |harness| attached(harness).is_some());
    let owner = attached(&harness).unwrap();
    harness.apply(Message::Cancel(cancelled, FinishReason::Cancelled));
    harness.pool.release();
    harness.run(10);

    let mapped = harness
        .fake
        .mapped()
        .into_iter()
        .any(|(.., request, _)| match request {
            Request::Attach { owner: of, .. } => of == owner,
            Request::Grow { items, .. } => items.iter().any(|(of, _)| *of == owner),
            _ => false,
        });
    assert!(
        !mapped,
        "a response of the forgotten owner reached a worker"
    );
    let detached = harness
        .taken()
        .into_iter()
        .any(|request| matches!(request, Request::Detach { owner: of, .. } if of == owner));
    assert!(detached);

    let next = harness.submit(token(2, 5, 4));
    harness.settle(100);
    assert_eq!(harness.tokens(next).len(), 4);
    assert_eq!(harness.failure(), None);
}

/// Every completion is matched to its request by its number, whatever the order the buffer pool
/// writes them in: with every response held over windows of steps and written in reverse, each
/// response reaches the executor with the request it responds, and every request ends.
#[test]
fn completions_in_any_order_are_matched_to_their_requests_by_number() {
    let mut harness = Deployment::tokens().build();
    harness.reorder(Some(4));
    let ids: Vec<RequestId> = (1..=4).map(|id| harness.submit(token(id, 9, 8))).collect();
    harness.settle(500);
    reversed_and_ended(&harness, &ids);
}

/// The completions of requests the buffer pool defers to their stamps (`Commit`, `Release`,
/// `Detach`) arrive in another order than the requests (BP §9 "Order"): withheld over several
/// steps, they are written after the responses of requests taken after them; each is matched to
/// its request by its number, and every request ends.
#[test]
fn completions_of_stamped_requests_in_another_order_are_matched_by_number() {
    let mut harness = Deployment::tokens().build();
    harness.pool.withhold(|request, _| {
        matches!(
            request,
            Request::Commit { .. } | Request::Release { .. } | Request::Detach { .. }
        )
    });
    let ids: Vec<RequestId> = (1..=4).map(|id| harness.submit(token(id, 9, 8))).collect();
    harness.run_until(30, |harness| harness.pool.withheld() >= 4);
    harness.run(5);
    harness.pool.release();
    harness.settle(200);
    reversed_and_ended(&harness, &ids);
}

/// The buffer pool wrote some completion before that of a request it took earlier; every
/// completion the executor was passed is the buffer pool's response to the request passed with
/// it (the fake's record, checked at every step); each of `ids` generated all its tokens.
fn reversed_and_ended(harness: &Harness, ids: &[RequestId]) {
    let order: HashMap<u64, usize> = numbered(harness)
        .iter()
        .enumerate()
        .map(|(at, (number, _))| (*number, at))
        .collect();
    let written: Vec<usize> = harness
        .pool
        .completions()
        .iter()
        .filter_map(|(_, id, _)| order.get(&id.0).copied())
        .collect();
    assert!(
        written.windows(2).any(|pair| pair[0] > pair[1]),
        "every completion was written in the order of its request"
    );
    for id in ids {
        assert_eq!(harness.tokens(*id).len(), 8);
    }
    assert_eq!(harness.failure(), None);
}

/// Every completion that gives entries is passed to the executor with the request it responds,
/// and before any batch reads the entries: every block a batch's rows read, the cached prefix a
/// request pinned included, is in the workers' tables under the row's slot when the batch is
/// formed (SD §3.5 `responded`; BP §9, obligation 1).
#[test]
fn every_completion_with_entries_is_mapped_before_a_batch_reads_them() {
    let mut harness = Deployment::tokens().build();
    harness.submit(token(1, 13, 3));
    harness.settle(100);
    let ids = [
        harness.submit(sharing(2, 1, 13, 6)),
        harness.submit(token(3, 10, 6)),
    ];

    for _ in 0..100 {
        let before = harness.batches().len();
        harness.step();
        for batch in harness.batches().split_off(before) {
            let entries = harness.fake.entries(batch.group);
            let rows = &batch.columns.rows;
            for call in &rows.calls {
                let tokens = rows.query_offsets[call.rows.start as usize] as usize
                    ..rows.query_offsets[call.rows.end as usize] as usize;
                let end = rows.cache_positions[tokens]
                    .iter()
                    .max()
                    .copied()
                    .unwrap_or(0);
                for block in 0..=(end as u32 / BLOCK) {
                    assert!(
                        entries.contains_key(&(call.slot, 0, block)),
                        "batch {} reads block {block} of slot {}, which no response gave",
                        batch.id.0,
                        call.slot
                    );
                }
            }
        }
        if ids.iter().all(|id| harness.terminal(*id).is_some()) {
            break;
        }
    }
    harness.settle(100);

    // Each response with entries was passed on with its request and number.
    let mapped: HashSet<(u64, String)> = harness
        .fake
        .mapped()
        .into_iter()
        .map(|(_, _, id, request, completion)| (id.0, format!("{request:?} {completion:?}")))
        .collect();
    for (number, request) in numbered(&harness) {
        if matches!(request, Request::Reply { .. }) {
            continue;
        }
        let completion = response_to(&harness, number).unwrap();
        let gives = match &completion {
            Completion::Attached { .. } | Completion::Pinned { .. } => true,
            Completion::Place { blocks, .. } => !blocks.is_empty(),
            _ => false,
        };
        if gives {
            assert!(
                mapped.contains(&(number, format!("{request:?} {completion:?}"))),
                "{request:?} was responded to {completion:?} and not mapped"
            );
        }
    }
}

/// A `Commit` followed by its request's `Detach` still commits the block (BP §9, R6): the
/// buffer pool takes the commit before the detach, answers it `Committed`, and a later request
/// of a prompt that continues the block's computes from after it.
#[test]
fn a_commit_followed_by_its_requests_detach_still_commits() {
    let mut harness = Deployment::tokens().build();
    // Request 1's prompt fills one block; it ends with the token its prefill samples.
    let first = harness.submit(token(1, 4, 1));
    harness.settle(100);
    assert!(harness.finished_with(first, FinishReason::MaxTokens));

    let taken = numbered(&harness);
    let commit = taken.iter().find_map(|(number, request)| match request {
        Request::Commit { .. } => Some(*number),
        _ => None,
    });
    let detach = taken
        .iter()
        .find_map(|(number, request)| matches!(request, Request::Detach { .. }).then_some(*number));
    let (Some(commit), Some(detach)) = (commit, detach) else {
        panic!("{taken:#?}");
    };
    assert!(commit < detach, "the detach is taken after the commit");
    assert_eq!(response_to(&harness, commit), Some(Completion::Committed));

    // The reader's prompt continues request 1's: its reuse limit reaches the full block.
    let mut reader = token(3, 9, 2);
    reader.prompt_token_ids = prompt(1, 4).into_iter().chain(prompt(3, 5)).collect();
    let skip = harness.batches().len();
    let reader = harness.submit(reader);
    harness.settle(100);
    let batches = harness.batches().into_iter().skip(skip);
    let mut prefills = batches.filter(|batch| batch.requests.contains(&reader));
    let prefill = prefills.next().expect("a prefill of the reader");
    assert_eq!(crate::harness::row_positions(&prefill, reader)[0], 4);
    assert_eq!(harness.tokens(reader).len(), 2);
}

/// A refusal of a request's pages ends that request with an error naming the cause, and the
/// scheduler serves on: a later request whose pages the pool places runs to its end (SD §3.5
/// `Refused`).
#[test]
fn a_refused_grow_fails_its_request_with_the_cause() {
    let mut harness = Deployment::tokens().build();
    let refusing = Arc::new(AtomicBool::new(true));
    let refuses = Arc::clone(&refusing);
    harness.pool.refuse(move |request| {
        let refused = refuses.load(Ordering::Relaxed) && matches!(request, Request::Grow { .. });
        refused.then_some(Cause::Position)
    });
    let id = harness.submit(token(1, 5, 4));
    harness.run_until(10, |harness| harness.terminal(id).is_some());
    let events = harness.events(id);
    let [
        ..,
        Event::Error { message },
        Event::Finished {
            reason: FinishReason::Error,
            ..
        },
    ] = &events[..]
    else {
        panic!("{events:?}");
    };
    assert!(message.contains("Position"), "{message}");
    assert!(harness.batches_of(id).is_empty());

    refusing.store(false, Ordering::Relaxed);
    let next = harness.submit(token(2, 5, 4));
    harness.settle(100);
    assert_eq!(harness.tokens(next).len(), 4);
    assert_eq!(harness.failure(), None);
}

/// Every question the buffer pool asks the queue pair's allocator (`Completion::Upcall`) is
/// answered once, by an `Answer` naming it (BP: the queue pair's allocator).
#[test]
fn every_question_the_pool_asks_is_answered_once() {
    let mut harness = Deployment::tokens().build();
    let ids: Vec<RequestId> = (1..=3).map(|id| harness.submit(token(id, 9, 6))).collect();
    harness.settle(200);
    for id in &ids {
        assert_eq!(harness.tokens(*id).len(), 6);
    }

    let asked: Vec<u64> = harness
        .pool
        .completions()
        .iter()
        .filter_map(|(_, _, completion)| match completion {
            Completion::Upcall { question, .. } => Some(*question),
            _ => None,
        })
        .collect();
    assert!(!asked.is_empty());
    let mut answered: HashMap<u64, usize> = HashMap::new();
    for (_, request) in numbered(&harness) {
        if let Request::Reply { question, .. } = request {
            *answered.entry(question).or_default() += 1;
        }
    }
    let asked_once: HashSet<u64> = asked.iter().copied().collect();
    assert_eq!(asked_once.len(), asked.len(), "each question is asked once");
    for question in asked {
        assert_eq!(answered.get(&question), Some(&1), "question {question}");
    }
}

/// A commit the pool refuses ends its request with an error naming the cause: the step placed
/// every page the commit names, so the refusal is no missing page, and the machine took the
/// block as published. The scheduler serves on: a later request whose commits the pool takes
/// runs to its end.
#[test]
fn a_refused_commit_fails_its_request_with_the_cause() {
    let mut harness = Deployment::tokens().build();
    let refusing = Arc::new(AtomicBool::new(true));
    let refuses = Arc::clone(&refusing);
    harness.pool.refuse(move |request| {
        let refused = refuses.load(Ordering::Relaxed) && matches!(request, Request::Commit { .. });
        refused.then_some(Cause::Owner)
    });
    let id = harness.submit(token(1, 9, 4));
    harness.run_until(40, |harness| harness.terminal(id).is_some());
    let events = harness.events(id);
    let [
        ..,
        Event::Error { message },
        Event::Finished {
            reason: FinishReason::Error,
            ..
        },
    ] = &events[..]
    else {
        panic!("{events:?}");
    };
    assert!(
        message.contains("commit") && message.contains("Owner"),
        "{message}"
    );

    refusing.store(false, Ordering::Relaxed);
    let next = harness.submit(token(2, 9, 4));
    harness.settle(100);
    assert_eq!(harness.tokens(next).len(), 4);
    assert_eq!(harness.failure(), None);
}
