//! Drain: leaving the engine. A drain admits nothing; the requests that wait leave at once as
//! migratable, and those that run end by themselves or leave as migratable at the deadline; the
//! daemon resubmits a migrated request with what it generated, and it continues its budget and its
//! usage from the blocks it committed. With `shrink` (a drain to an epoch of another layout), the
//! scheduler gives its device memory back as its requests end: it evicts the cached blocks no
//! request holds, asks each context arena to keep only what its live requests hold and may still
//! take (`Resize`), reports each `Resized` as `Output::Shrunk`, and responds to the drain once no
//! request remains and every arena answered a shrink to nothing.
//!
//! A drain's reply is the engine's signal that the epoch is drained; after it the scheduler forms
//! no batch until `Resume`. Every step of every case checks the scheduler's side of A1 to A4.

use std::collections::HashSet;
use std::time::{Duration, Instant};

use engine::batch::cache::ContextPolicy;
use engine::batch::{ErrorCode, ScheduleOutput};
use engine::scheduler::{Message, Output};
use proto::request::{Event, FinishReason, GenerationRequest, Lend, MigrationCause, RequestId};
use storage::Key;
use storage::runtime::{Completion, OwnerId, Request};

use crate::harness::{A, BLOCK, Deployment, Harness, sharing, token};

/// Whether `event` is the `Migratable` of a drain with no stored step.
fn drained(event: Option<&Event>) -> bool {
    matches!(
        event,
        Some(Event::Migratable {
            cause: MigrationCause::Drain,
            denoised_steps: 0,
            stored_layout,
            lend: None,
        }) if stored_layout.is_empty()
    )
}

/// Steps until `replied` holds the drain's reply, at most `steps` steps; returns whether it came.
fn replied_within(
    harness: &mut Harness,
    replied: &crossbeam_channel::Receiver<()>,
    steps: u64,
) -> bool {
    for _ in 0..steps {
        if replied.try_recv().is_ok() {
            return true;
        }
        harness.step();
    }
    replied.try_recv().is_ok()
}

/// A drain ends the waiting requests at once as migratable, and a request that arrives while it
/// drains at the next pass, none of them admitted; the running request keeps stepping until the
/// deadline and leaves then, once its call in flight returned. The drain is responded to once no
/// request remains.
#[test]
fn waiting_requests_leave_at_once_and_running_ones_at_the_deadline() {
    let mut harness = Deployment::tokens().slots(1).build();
    let running = harness.submit(token(1, 6, 1_000));
    let waiting = harness.submit(token(2, 6, 4));
    harness.run_until(20, |harness| harness.tokens(running).len() >= 2);
    assert!(harness.events(waiting).is_empty(), "one slot: it waits");

    let deadline = Instant::now() + Duration::from_millis(300);
    let replied = harness.drain(deadline);
    let events = harness.events(waiting);
    assert!(events.len() == 1 && drained(events.first()), "{events:?}");

    // Admission is closed: a request that arrives now leaves at the next pass.
    let late = harness.submit(token(3, 6, 4));
    harness.step();
    let events = harness.events(late);
    assert!(events.len() == 1 && drained(events.first()), "{events:?}");
    assert!(harness.batches_of(late).is_empty());

    // The running request runs on until the deadline.
    let generated = harness.tokens(running).len();
    while harness.terminal(running).is_none() {
        assert!(
            Instant::now() < deadline + Duration::from_secs(5),
            "the running request did not leave at its deadline: {}",
            harness.summary()
        );
        assert!(
            replied.try_recv().is_err(),
            "the drain was responded to while a request ran"
        );
        harness.step();
        std::thread::sleep(Duration::from_millis(2));
    }
    assert!(Instant::now() >= deadline, "it left before the deadline");
    assert!(
        harness.tokens(running).len() > generated,
        "it stepped while the drain waited for its deadline"
    );
    assert!(drained(harness.events(running).last()));
    assert!(replied_within(&mut harness, &replied, 10));
    assert_eq!(harness.batches_of(waiting).len(), 0);
}

/// Running requests that end by themselves before the deadline end on this engine, as they would
/// have without the drain, and the drain is responded to once the last of them ended.
#[test]
fn requests_that_end_before_the_deadline_end_on_this_engine() {
    let mut harness = Deployment::tokens().build();
    let ids = [
        harness.submit(token(1, 6, 8)),
        harness.submit(token(2, 10, 5)),
    ];
    harness.run_until(20, |harness| {
        ids.iter().all(|id| !harness.tokens(*id).is_empty())
    });

    let replied = harness.drain(Instant::now() + Duration::from_secs(60));
    for _ in 0..100 {
        if ids.iter().all(|id| harness.terminal(*id).is_some()) {
            break;
        }
        assert!(
            replied.try_recv().is_err(),
            "the drain was responded to while a request ran"
        );
        harness.step();
    }
    for (id, max) in ids.into_iter().zip([8, 5]) {
        let Some(Event::Finished {
            reason,
            completion_tokens,
            ..
        }) = harness.terminal(id)
        else {
            panic!("request {} did not finish: {:?}", id.0, harness.events(id));
        };
        assert_eq!(reason, FinishReason::MaxTokens);
        assert_eq!(completion_tokens, max);
        assert_eq!(harness.tokens(id).len(), max);
    }
    assert!(replied_within(&mut harness, &replied, 10));
}

/// A drain that gives the device memory back shrinks the scheduler's arenas only after the
/// owner of the request it ended was detached, so the shrink finds the request's pages given
/// up: the buffer pool takes the owner's `Detach`, which waits for its group's stamp, before the
/// `Resize` to nothing. The request writes no cache, so no commit holds the drain's reply back.
#[test]
fn a_shrinking_drain_resizes_the_arenas_after_its_requests_owners_left() {
    let mut harness = Deployment::tokens().slots(1).build();
    let mut unwritten = token(1, 6, 1_000);
    unwritten.cache.write = false;
    let running = harness.submit(unwritten);
    harness.run_until(20, |harness| harness.tokens(running).len() >= 2);

    let replied = harness.drain_to(Instant::now(), true);
    assert!(
        replied_within(&mut harness, &replied, 50),
        "{}",
        harness.summary()
    );
    assert!(drained(harness.events(running).last()));

    let taken = harness.taken();
    let detached = taken
        .iter()
        .position(|request| matches!(request, Request::Detach { .. }));
    let shrunk = taken
        .iter()
        .position(|request| matches!(request, Request::Resize { bytes: 0, .. }));
    assert!(
        matches!((detached, shrunk), (Some(detached), Some(shrunk)) if detached < shrunk),
        "the pool took the Detach at {detached:?} and the shrink at {shrunk:?}"
    );
}

/// The tokens a migrated request may generate in all.
const BUDGET: usize = 12;

/// Request 1 of a prompt of `prompt` tokens runs until it was sent two tokens; a drain whose
/// deadline has passed then ends it as migratable, its blocks holding the prompt and its first
/// generated token. Returns the request and the tokens it generated, with admission open again
/// (`Resume`).
fn migrated(harness: &mut Harness, prompt: u32) -> (GenerationRequest, Vec<u32>) {
    let request = token(1, prompt, BUDGET);
    let id = harness.submit(request.clone());
    harness.run_until(20, |harness| harness.tokens(id).len() >= 2);

    let replied = harness.drain(Instant::now());
    assert!(replied_within(harness, &replied, 10));
    assert!(drained(harness.events(id).last()));
    let generated = harness.tokens(id);

    // Its `Detach` reaches the buffer pool once the workers stamped it.
    harness.run_until(10, |harness| {
        let taken = harness.taken();
        taken
            .iter()
            .any(|request| matches!(request, Request::Detach { .. }))
    });
    harness.apply(Message::Resume);
    (request, generated)
}

/// The daemon resubmits `request` with the tokens it generated until the request finishes.
/// Returns the batches formed meanwhile.
fn resubmitted(
    harness: &mut Harness,
    mut request: GenerationRequest,
    generated: Vec<u32>,
) -> Vec<ScheduleOutput> {
    let id = request.request_id;
    let before = harness.batches().len();
    request.generated_token_ids = generated;
    harness.submit(request);
    harness.run_until(200, |harness| {
        matches!(harness.terminal(id), Some(Event::Finished { .. }))
    });
    harness.batches().split_off(before)
}

/// The resumed request `id` was not charged its generated tokens again, and its usage counts its
/// original prompt and every token of both lives; its first call, a decode, wrote `positions`.
fn continued(
    harness: &Harness,
    id: RequestId,
    prompt: u32,
    batches: &[ScheduleOutput],
    positions: &[i32],
) {
    let Some(Event::Finished {
        reason,
        prompt_tokens,
        completion_tokens,
        ..
    }) = harness.terminal(id)
    else {
        panic!("{:?}", harness.events(id));
    };
    assert_eq!(reason, FinishReason::MaxTokens);
    assert_eq!(
        prompt_tokens, prompt as usize,
        "usage charges the original prompt"
    );
    assert_eq!(completion_tokens, BUDGET, "usage counts both lives");
    assert_eq!(
        harness.tokens(id).len(),
        BUDGET,
        "it generates what its budget had left"
    );

    // Its first call feeds its last sampled token to a decode, as the engine that sampled it
    // would have.
    let first = batches
        .iter()
        .find(|batch| {
            (batch.function == "prefill" || batch.function == "decode")
                && batch.requests.contains(&id)
        })
        .unwrap();
    assert_eq!(
        first.function, "decode",
        "its first call decodes its last token"
    );
    assert_eq!(first.columns.rows.cache_positions, positions);
}

/// A request that leaves as migratable is resubmitted by the daemon with the tokens it generated:
/// it is not charged them again, its usage counts the original prompt and every token of both
/// lives, and it reuses the blocks it committed, those of its generated tokens included, so that
/// its first call decodes only the last token of its context. Its blocks end at a block boundary:
/// it pins them all.
#[test]
fn a_migrated_request_continues_its_budget_and_usage_from_its_committed_blocks() {
    // A prompt of seven tokens and one generated token written: two full blocks. The resubmitted
    // context is nine tokens, whose last its first decode computes.
    let mut harness = Deployment::tokens().build();
    let (request, generated) = migrated(&mut harness, 7);
    let id = request.request_id;
    let batches = resubmitted(&mut harness, request, generated);
    let pinned = harness
        .responses()
        .into_iter()
        .find_map(|response| match response {
            (Request::Pin { keys, .. }, Completion::Pinned { blocks, .. }) => {
                Some((keys.len(), blocks.len()))
            }
            _ => None,
        });
    assert_eq!(pinned, Some((2, 2)), "its admission pins its two blocks");
    continued(&harness, id, 7, &batches, &[8]);
}

/// A migrated request whose blocks end inside a block commits that partial block under its tail key
/// with the tokens it holds, and the resubmitted request clones it, so that its first call decodes
/// only the last token of its context.
#[test]
fn a_migrated_request_clones_its_committed_tail_and_continues_from_it() {
    // A prompt of five tokens: the request leaves with its prompt and the tokens it generated
    // but the last written, one full block and a partial one. The resubmitted context holds
    // every token, whose last its first decode computes.
    let mut harness = Deployment::tokens().build();
    let (request, generated) = migrated(&mut harness, 5);
    let id = request.request_id;
    let written = 5 + generated.len() as u32 - 1;
    assert!(
        !written.is_multiple_of(BLOCK),
        "{written} positions end inside a block"
    );
    let tails: Vec<(u32, u16)> = harness
        .taken()
        .into_iter()
        .filter_map(|request| match request {
            Request::Commit { at, tokens, .. } if u32::from(tokens) < BLOCK => Some((at, tokens)),
            _ => None,
        })
        .collect();
    assert_eq!(
        tails,
        [(written / BLOCK, (written % BLOCK) as u16)],
        "its partial last block is committed under its tail key"
    );

    let batches = resubmitted(&mut harness, request, generated);
    let cloned = harness.responses().into_iter().any(|response| {
        matches!(
            response,
            (Request::Finish { ok: true, .. }, Completion::Cloned)
        )
    });
    assert!(cloned, "its admission clones its tail");
    continued(&harness, id, 5, &batches, &[written as i32]);
}

/// The keys of the `Commit`s of request `id`'s owner on the deployment's group the buffer pool
/// took.
fn commits_of(harness: &Harness, id: RequestId) -> Vec<Key> {
    let group = harness.batches_of(id)[0].group;
    let owner = harness
        .owner(id, group)
        .expect("the request is attached to its group");
    harness.committed(owner)
}

/// A request drained while a prefill chunk of it is on the device, whose call then fails, commits
/// nothing of the positions that chunk counted: they hold no bytes the chunk wrote, and a request
/// one of whose calls failed commits nothing more as it leaves.
#[test]
fn a_drained_request_whose_chunk_failed_commits_nothing_of_it() {
    let mut harness = Deployment::tokens().chunk(8).build();
    harness.fake.hold();
    let id = harness.submit(token(1, 20, 4));
    harness.run_until(20, |harness| harness.fake.held() >= 1);

    // The first chunk lands; the second goes to the device, where its call fails.
    harness.fake.release(1);
    let full = 8 / BLOCK as usize;
    harness.run_until(20, |harness| {
        harness.fake.held() >= 1 && commits_of(harness, id).len() >= full
    });
    let landed = commits_of(&harness, id);
    assert_eq!(
        landed.len(),
        full,
        "the blocks of the first chunk's 8 tokens"
    );
    harness.fail_calls(id, Some((ErrorCode::ResourceError, None)));

    let replied = harness.drain(Instant::now());
    harness.fake.resume();
    assert!(replied_within(&mut harness, &replied, 10));
    harness.run(10);

    assert_eq!(
        commits_of(&harness, id),
        landed,
        "nothing of the failed chunk is committed"
    );
}

/// P/D: a request that transfers ends once its prompt is computed and its first token sampled, as
/// migratable for a handoff naming the lend of its prompt's positions, whose owner the pool keeps
/// for the lend (it is never detached); its continuation, submitted with the lend and the token,
/// imports the lent positions and decodes the token as its first call, then generates the rest of
/// its budget.
#[test]
fn a_transferring_request_lends_its_prompt_and_its_continuation_imports_it() {
    const PROMPT: u32 = 13;
    let mut harness = Deployment::tokens().build();
    let mut request = token(1, PROMPT, BUDGET);
    request.transfer = true;
    let id = harness.submit(request.clone());
    harness.run_until(50, |harness| harness.terminal(id).is_some());

    let Some(Event::Migratable {
        cause: MigrationCause::Handoff,
        lend: Some(lend),
        ..
    }) = harness.terminal(id)
    else {
        panic!("{:?}", harness.events(id));
    };
    assert_eq!(lend.tokens, PROMPT);
    let generated = harness.tokens(id);
    assert_eq!(generated.len(), 1);
    let taken = harness.taken();
    assert!(
        taken
            .iter()
            .any(|request| matches!(request, Request::Lend { owner, .. } if owner.0 == lend.owner))
    );
    assert!(
        !taken.iter().any(
            |request| matches!(request, Request::Detach { owner, .. } if owner.0 == lend.owner)
        ),
        "the lent owner is the lend's"
    );

    let mut continuation = request;
    continuation.transfer = false;
    continuation.lend = Some(lend);
    let batches = resubmitted(&mut harness, continuation, generated);
    assert!(
        harness
            .taken()
            .iter()
            .any(|request| matches!(request, Request::Import { .. }))
    );
    continued(&harness, id, PROMPT, &batches, &[PROMPT as i32]);
}

/// P/D of replicas whose host's Storage Server listens at a TCP endpoint, which every lend of
/// theirs names: a continuation on the lender's host imports the lend from this host's pool. Its
/// `Import` names no other host's server, the lend ends with the import as a lend of this pool
/// does, and the continuation decodes its sampled token as its first call.
#[test]
fn a_continuation_on_the_lender_s_host_imports_the_lend_from_this_host_s_pool() {
    const PROMPT: u32 = 13;
    const ENDPOINT: &str = "10.0.0.1:7000";
    // A lease longer than the case: only the import ends the lend.
    let mut harness = Deployment::tokens()
        .storage(ENDPOINT)
        .lease(Duration::from_secs(600))
        .build();
    let mut request = token(1, PROMPT, BUDGET);
    request.transfer = true;
    let id = harness.submit(request.clone());
    harness.run_until(50, |harness| harness.terminal(id).is_some());

    let Some(Event::Migratable {
        cause: MigrationCause::Handoff,
        lend: Some(lend),
        ..
    }) = harness.terminal(id)
    else {
        panic!("{:?}", harness.events(id));
    };
    assert_eq!(lend.endpoint.as_deref(), Some(ENDPOINT));
    let generated = harness.tokens(id);

    let mut continuation = request;
    continuation.transfer = false;
    continuation.lend = Some(lend.clone());
    let batches = resubmitted(&mut harness, continuation, generated);
    assert!(
        harness.taken().iter().any(|request| matches!(
            request,
            Request::Import { lender, .. }
                if lender.owner.0 == lend.owner && lender.endpoint.is_none()
        )),
        "the import names another host's server for a lend of this host's pool"
    );
    assert!(
        !harness.pool.give_back(lend.session, OwnerId(lend.owner)),
        "the lend stood past its import"
    );
    continued(&harness, id, PROMPT, &batches, &[PROMPT as i32]);
}

/// P/D of a model that keeps a recurrent state: the continuation pins the attention blocks the
/// lend holds in this pool, and its import brings the state's checkpoint at the prompt's last block
/// boundary beside the live state and the attention tail; its commit, which publishes the pinned
/// blocks as they lie and that checkpoint as the prompt's snapshot, is taken: the continuation
/// decodes the sampled token as its first call and generates the rest of its budget.
#[test]
fn a_recurrent_state_s_continuation_imports_the_checkpoint_its_commit_publishes() {
    // Two whole blocks and a partial one: the prompt's last block boundary is position 8, whose
    // checkpoint the commit of the imported step publishes.
    const PROMPT: u32 = 2 * BLOCK + 3;
    let mut harness = Deployment::tokens()
        .cache(&[
            (ContextPolicy::append(), BLOCK),
            (ContextPolicy::overwrite(), BLOCK),
        ])
        .build();
    let mut request = token(1, PROMPT, BUDGET);
    request.transfer = true;
    let id = harness.submit(request.clone());
    harness.run_until(50, |harness| harness.terminal(id).is_some());
    let Some(Event::Migratable {
        cause: MigrationCause::Handoff,
        lend: Some(lend),
        ..
    }) = harness.terminal(id)
    else {
        panic!("{:?}", harness.events(id));
    };
    let generated = harness.tokens(id);

    // The decode replica knows none of the prompt's blocks: the blocks the prefill published here
    // are evicted, so the continuation imports every lent position and publishes them.
    let (reply, replied) = crossbeam_channel::bounded(1);
    harness.apply(Message::Flush(reply));
    replied.try_recv().unwrap();
    harness.run(5);
    let mut continuation = request;
    continuation.transfer = false;
    continuation.lend = Some(lend);
    let batches = resubmitted(&mut harness, continuation, generated);
    continued(&harness, id, PROMPT, &batches, &[PROMPT as i32]);
}

/// P/D of a model that keeps a recurrent state, whose decode replica holds a cached prefix of the
/// prompt in the same pool: the continuation skips the prefix cache, takes every committed block
/// of its lent owner in place by position (`Request::Take`), imports only the tail block and the
/// recurrent state's live value and checkpoint, and decodes from the imported state without
/// restoring any checkpoint.
#[test]
fn a_recurrent_state_s_continuation_over_a_cached_prefix_decodes_from_the_imported_state() {
    // Five whole blocks and a partial one: the decode replica holds the prompt's first two
    // blocks and the checkpoint after them, and the import's commit takes the checkpoint at the
    // prompt's last block boundary, position 20.
    const PROMPT: u32 = 5 * BLOCK + 3;
    const CACHED: u32 = 2 * BLOCK;
    let mut harness = Deployment::tokens()
        .cache(&[
            (ContextPolicy::append(), BLOCK),
            (ContextPolicy::overwrite(), BLOCK),
        ])
        .build();
    let mut request = token(1, PROMPT, BUDGET);
    request.transfer = true;
    let id = harness.submit(request.clone());
    harness.run_until(50, |harness| harness.terminal(id).is_some());
    let Some(Event::Migratable {
        cause: MigrationCause::Handoff,
        lend: Some(lend),
        ..
    }) = harness.terminal(id)
    else {
        panic!("{:?}", harness.events(id));
    };
    let generated = harness.tokens(id);

    // The decode replica forgets the prompt's blocks, then computes a request whose prompt is the
    // prompt's first two blocks and a token past them: it publishes those blocks and the
    // checkpoint at their end.
    let (reply, replied) = crossbeam_channel::bounded(1);
    harness.apply(Message::Flush(reply));
    replied.try_recv().unwrap();
    harness.run(5);
    let prefix = harness.submit(sharing(2, 1, CACHED + 1, 1));
    harness.run_until(50, |harness| harness.terminal(prefix).is_some());
    assert!(harness.finished_with(prefix, FinishReason::MaxTokens));

    let mut continuation = request;
    continuation.transfer = false;
    continuation.lend = Some(lend);
    let skip = harness.taken().len();
    let batches = resubmitted(&mut harness, continuation, generated);
    // A continuation of a lend in this pool skips the prefix cache (no Pin), takes all whole
    // committed blocks from position 0 and the overwritten checkpoint via Take, and imports only
    // the tail block and the overwritten live value.
    let mut taken: Vec<u32> = Vec::new();
    let mut taken_state: Vec<u32> = Vec::new();
    let mut imported: Vec<u32> = Vec::new();
    let mut imported_state: Vec<u32> = Vec::new();
    let mut pinned = 0usize;
    for request in harness.taken().into_iter().skip(skip) {
        match request {
            Request::Pin { class: 0, .. } => pinned += 1,
            Request::Take {
                class: 0,
                at,
                count,
                ..
            } => {
                taken.extend(at..at + count);
            }
            Request::Take {
                class: 1,
                at,
                count,
                ..
            } => {
                taken_state.extend(at..at + count);
            }
            Request::Import { tables, .. } => {
                for (class, at, count) in tables {
                    if class == 0 {
                        imported.extend(at..at + count);
                    } else if class == 1 {
                        imported_state.extend(at..at + count);
                    }
                }
            }
            _ => {}
        }
    }
    taken.sort_unstable();
    taken_state.sort_unstable();
    imported.sort_unstable();
    imported_state.sort_unstable();
    assert_eq!(pinned, 0, "same-pool lend skips the prefix cache");
    assert_eq!(
        taken,
        (0..PROMPT / BLOCK).collect::<Vec<u32>>(),
        "Take covers every whole committed block from position 0"
    );
    assert_eq!(
        taken_state,
        vec![PROMPT / BLOCK],
        "Take covers the committed overwritten checkpoint"
    );
    assert_eq!(
        imported,
        vec![PROMPT / BLOCK],
        "Import brings only the uncommitted tail block"
    );
    assert_eq!(
        imported_state,
        vec![0],
        "Import brings only the live overwritten state, not the taken checkpoint"
    );
    continued(&harness, id, PROMPT, &batches, &[PROMPT as i32]);

    let first = batches
        .iter()
        .find(|batch| batch.requests.contains(&id))
        .unwrap();
    assert!(
        first.columns.state_copies.is_empty(),
        "the first decode continues from the imported state: {:?}",
        first.columns.state_copies
    );
}

/// Under target-side eviction pressure while a lend stands, a continuation's prefix blocks stay
/// held by its lent owner and move directly into the continuation via `Take` (no prefix-cache
/// lookup, no gap where neither owner holds them): the continuation completes its full decode
/// budget with no missing blocks.
#[test]
fn a_lent_owner_s_prefix_blocks_complete_under_target_eviction_pressure() {
    const PROMPT: u32 = 4 * BLOCK + 2;
    let mut harness = Deployment::tokens()
        .slots(2)
        .kv_units(20)
        .cache(&[
            (ContextPolicy::append(), BLOCK),
            (ContextPolicy::overwrite(), BLOCK),
        ])
        .build();

    // First request primes and caches the first two blocks so the lent request commits duplicates
    // alongside unique blocks.
    let primer = harness.submit(sharing(10, 1, 2 * BLOCK + 1, 1));
    harness.run_until(50, |harness| harness.terminal(primer).is_some());
    assert!(harness.finished_with(primer, FinishReason::MaxTokens));

    // The request to hand off computes the same prefix with cache reads off so its first two
    // commits hit Duplicate (committed private blocks), then commits two further shared blocks
    // plus a tail, and lends its owner.
    let mut request = sharing(1, 1, PROMPT, BUDGET);
    request.cache.read = false;
    request.transfer = true;
    let id = harness.submit(request.clone());
    harness.run_until(50, |harness| harness.terminal(id).is_some());
    let Some(Event::Migratable {
        cause: MigrationCause::Handoff,
        lend: Some(lend),
        ..
    }) = harness.terminal(id)
    else {
        panic!("{:?}", harness.events(id));
    };
    let generated = harness.tokens(id);
    let commits: Vec<_> = harness
        .responses()
        .into_iter()
        .filter(|(req, _)| matches!(req, Request::Commit { class: 0, .. }))
        .collect();
    let duplicate_keys: Vec<Key> = commits
        .iter()
        .filter_map(|(req, comp)| match (req, comp) {
            (
                Request::Commit {
                    owner,
                    class: 0,
                    key,
                    ..
                },
                Completion::Duplicate,
            ) if owner.0 == lend.owner => Some(*key),
            _ => None,
        })
        .collect();
    assert_eq!(
        duplicate_keys.len(),
        2,
        "the lent owner ({}) holds two committed private duplicate blocks: {commits:?}",
        lend.owner
    );

    // Target-side eviction pressure: flush the cache (evicting the primer's cached copies of the
    // duplicate keys while the lent owner keeps its private copies and shared blocks) and churn
    // unrelated requests that fill and evict the remaining pool capacity while the lend stands.
    let pressure_start = harness.responses().len();
    let (reply, replied) = crossbeam_channel::bounded(1);
    harness.apply(Message::Flush(reply));
    replied.try_recv().unwrap();
    harness.run(5);
    for seq in 20u64..24 {
        let filler = harness.submit(token(seq, 4 * BLOCK + 1, 2));
        harness.run_until(50, |harness| harness.terminal(filler).is_some());
        assert!(harness.finished_with(filler, FinishReason::MaxTokens));
    }
    let evicted: HashSet<Key> = harness
        .responses()
        .into_iter()
        .skip(pressure_start)
        .filter_map(|(_, comp)| match comp {
            Completion::Evicted { keys } => Some(keys),
            _ => None,
        })
        .flatten()
        .collect();
    assert!(
        duplicate_keys.iter().all(|key| evicted.contains(key)),
        "eviction pressure removed the cached copies of the duplicate keys while the lend stood"
    );

    // Continuation arrives under that eviction pressure: Take moves all four committed blocks
    // (both the two duplicate private blocks and the two shared blocks) directly from the lent
    // owner, Import copies only the tail and recurrent state, and the request completes intact.
    let mut continuation = request;
    continuation.cache.read = true;
    continuation.transfer = false;
    continuation.lend = Some(lend);
    let skip = harness.responses().len();
    let batches = resubmitted(&mut harness, continuation, generated);

    let mut taken_blocks = 0usize;
    let mut taken_state_blocks = 0usize;
    let mut pinned = 0usize;
    let mut imported: Vec<u32> = Vec::new();
    let mut imported_state: Vec<u32> = Vec::new();
    for (req, comp) in harness.responses().into_iter().skip(skip) {
        match (req, comp) {
            (Request::Pin { class: 0, .. }, _) => pinned += 1,
            (Request::Take { class: 0, .. }, Completion::Taken { blocks }) => {
                taken_blocks += blocks.len();
            }
            (Request::Take { class: 1, .. }, Completion::Taken { blocks }) => {
                taken_state_blocks += blocks.len();
            }
            (Request::Import { tables, .. }, Completion::Imported { .. }) => {
                for (class, at, count) in tables {
                    if class == 0 {
                        imported.extend(at..at + count);
                    } else if class == 1 {
                        imported_state.extend(at..at + count);
                    }
                }
            }
            _ => {}
        }
    }
    assert_eq!(pinned, 0, "same-pool lend skips the prefix cache");
    assert_eq!(
        taken_blocks,
        (PROMPT / BLOCK) as usize,
        "every committed prefix block (duplicate and shared) was taken in place"
    );
    assert_eq!(
        taken_state_blocks, 1,
        "the committed overwritten checkpoint was taken in place"
    );
    assert_eq!(
        imported,
        vec![PROMPT / BLOCK],
        "only the tail block was imported"
    );
    assert_eq!(
        imported_state,
        vec![0],
        "only the live overwritten state was imported"
    );
    continued(&harness, id, PROMPT, &batches, &[PROMPT as i32]);
}

/// A request a drain evicts leaves as migratable only once the commits of its blocks completed:
/// the daemon admits it on the engine that serves next as soon as it reads the terminal, and
/// that admission looks up the blocks the request committed, which the pool publishes only when
/// each commit takes effect. The drain is responded to after that terminal.
#[test]
fn a_drained_request_s_terminal_waits_for_its_commits() {
    let mut harness = Deployment::tokens().build();
    // The pool holds back every commit's answer: each block the request fills stays committing.
    harness
        .pool
        .withhold(|request, _| matches!(request, Request::Commit { .. }));
    let id = harness.submit(token(1, 2 * BLOCK, BUDGET));
    harness.run_until(20, |harness| harness.tokens(id).len() >= 2);

    let replied = harness.drain(Instant::now());
    assert!(!replied_within(&mut harness, &replied, 10));
    assert!(
        !drained(harness.events(id).last()),
        "{:?}",
        harness.events(id)
    );

    harness.pool.release();
    assert!(replied_within(&mut harness, &replied, 10));
    assert!(
        drained(harness.events(id).last()),
        "{:?}",
        harness.events(id)
    );
}

/// The keys of the host-tier `Store`s the scheduler asked the pool for.
fn host_stores(harness: &Harness) -> Vec<Key> {
    let taken = harness.taken().into_iter();
    taken
        .flat_map(|request| match request {
            Request::Store { keys, .. } => keys,
            _ => Vec::new(),
        })
        .collect()
}

/// A drain waits for the host-tier stores still copying, and only for those: a store the pool
/// answers without a copy has ended. A successor epoch that computes again a prompt its predecessor
/// computed and stored on the host publishes the prompt's blocks and offers them to the host tier,
/// which holds them already; once its request ended, its drain is responded to.
#[test]
fn a_drain_is_responded_to_after_stores_the_host_already_held() {
    let mut first = Deployment::tokens().host(64).build();
    let computed = first.submit(token(1, 13, 3));
    first.settle(100);
    assert!(first.terminal(computed).is_some());
    let stored = host_stores(&first);
    assert!(!stored.is_empty(), "the first epoch stores its blocks");

    let mut successor = first.succeed(Deployment::tokens().host(64));
    // The same prompt, read from no cache: the successor computes and publishes its blocks.
    let mut again = sharing(2, 1, 13, 3);
    again.cache.read = false;
    let id = successor.submit(again);
    successor.run_until(200, |harness| harness.terminal(id).is_some());
    assert!(successor.finished_with(id, FinishReason::MaxTokens));
    successor.settle(50);
    assert!(
        host_stores(&successor)
            .iter()
            .any(|key| stored.contains(key)),
        "the successor offers a block the host holds"
    );

    let replied = successor.drain(Instant::now() + Duration::from_secs(60));
    assert!(
        replied_within(&mut successor, &replied, 20),
        "{}",
        successor.summary()
    );
}

/// A store the host tier has no room for has ended as well: a request whose prompt fills more
/// blocks than a host tier of one block holds runs to its end, and the drain after it is
/// responded to.
#[test]
fn a_drain_is_responded_to_after_stores_the_host_had_no_room_for() {
    let mut harness = Deployment::tokens().host(1).build();
    let id = harness.submit(token(1, 13, 3));
    harness.run_until(200, |harness| harness.terminal(id).is_some());
    assert!(harness.finished_with(id, FinishReason::MaxTokens));
    harness.settle(50);
    assert!(
        host_stores(&harness).len() > 1,
        "more blocks than the host holds are offered"
    );

    let replied = harness.drain(Instant::now() + Duration::from_secs(60));
    assert!(
        replied_within(&mut harness, &replied, 20),
        "{}",
        harness.summary()
    );
}

/// The committed keys whose `Commit` the buffer pool responded to with `Committed`.
fn committed(harness: &Harness) -> HashSet<Key> {
    let responses = harness.responses().into_iter();
    responses
        .filter_map(|response| match response {
            (Request::Commit { key, .. }, Completion::Committed) => Some(key),
            _ => None,
        })
        .collect()
}

/// A deployment where three requests committed ten full blocks each and ended, thirty blocks no
/// request holds, and a fourth request running. Returns the committed keys and the running
/// request.
fn cached_and_running(harness: &mut Harness, max_tokens: usize) -> (HashSet<Key>, RequestId) {
    for id in 1..=3 {
        harness.submit(token(id, 40, 2));
    }
    harness.settle(100);
    let cached = committed(harness);
    assert_eq!(cached.len(), 30);

    let running = harness.submit(token(4, 6, max_tokens));
    harness.run_until(20, |harness| !harness.tokens(running).is_empty());
    (cached, running)
}

/// The `(region, units)` of each `Output::Shrunk` the scheduler reported, in order.
fn shrunk(harness: &Harness) -> Vec<(u8, u32)> {
    harness
        .outputs()
        .iter()
        .filter_map(|output| match output {
            Output::Shrunk(region, units) => Some((*region, *units)),
            _ => None,
        })
        .collect()
}

/// Steps until the drain is responded to; returns how many completions the buffer pool had
/// written by then.
///
/// # Panics
///
/// When the drain is not responded to within 200 steps.
fn responded_after(harness: &mut Harness, replied: &crossbeam_channel::Receiver<()>) -> usize {
    for _ in 0..200 {
        harness.step();
        if replied.try_recv().is_ok() {
            return harness.pool.completions().len();
        }
    }
    panic!("the drain was not responded to: {}", harness.summary());
}

/// A drain to an epoch of another layout gives the device memory back as requests end: the cached
/// blocks no request holds are evicted; every `Resized` of a context arena is reported as
/// `Output::Shrunk` with the units the arena reached; once no request remains the arena gives back
/// everything; and the drain is responded to only after an arena's `Resize` taken after the last
/// `Detach` was answered.
#[test]
fn a_shrinking_drain_gives_the_device_memory_back_as_requests_end() {
    let mut harness = Deployment::tokens().build();
    let kv = harness.region("kv-0");
    let (cached, running) = cached_and_running(&mut harness, 30);

    // At its deadline the running request leaves once its call in flight returned.
    let replied = harness.drain_to(Instant::now(), true);
    let responded_at = responded_after(&mut harness, &replied);
    assert!(drained(harness.events(running).last()));

    // The shrink evicted every cached block.
    let evicted: HashSet<Key> = harness
        .responses()
        .into_iter()
        .filter_map(|response| match response {
            (Request::Evict { .. }, Completion::Evicted { keys }) => Some(keys),
            _ => None,
        })
        .flatten()
        .collect();
    assert!(
        cached.is_subset(&evicted),
        "the shrink evicts the cached blocks"
    );

    // Every `Resized` of the arena is reported, with the units it reached, the last nothing.
    let resized: Vec<u64> = harness
        .responses()
        .into_iter()
        .filter_map(|response| match response {
            (Request::Resize { arena, .. }, Completion::Resized { bytes })
                if arena == u32::from(kv) =>
            {
                Some(bytes)
            }
            _ => None,
        })
        .collect();
    let reported: Vec<(u8, u32)> = shrunk(&harness)
        .into_iter()
        .filter(|(region, _)| *region == kv)
        .collect();
    assert_eq!(reported.len(), resized.len(), "{reported:?} {resized:?}");
    assert_eq!(
        reported.last(),
        Some(&(kv, 0)),
        "the arena gives back everything"
    );

    // The reply waited for a `Resize` taken after the last `Detach`, and for its response.
    let numbered = harness.pool.requests().to_vec();
    let last_detach = numbered
        .iter()
        .filter(|(_, _, request)| matches!(request, Request::Detach { .. }))
        .map(|(_, number, _)| number.0)
        .max()
        .unwrap();
    let responded: HashSet<u64> = harness.pool.completions()[..responded_at]
        .iter()
        .map(|(_, number, _)| number.0)
        .collect();
    let after = numbered.iter().any(|(_, number, request)| {
        matches!(request, Request::Resize { .. })
            && number.0 > last_detach
            && responded.contains(&number.0)
    });
    assert!(
        after,
        "no `Resize` taken after the last `Detach` was answered before the reply"
    );
}

/// A request running when a drain to an epoch of another layout begins steps on to its end, as
/// the shrink gives back only what no live request holds or may still take: no request fails or
/// leaves for the shrink before the deadline, and the drain is responded to once it ended.
#[test]
fn a_request_running_through_a_shrinking_drain_steps_on_to_its_end() {
    let mut harness = Deployment::tokens().build();
    let (_, running) = cached_and_running(&mut harness, 30);
    let replied = harness.drain_to(Instant::now() + Duration::from_secs(60), true);
    responded_after(&mut harness, &replied);

    let Some(Event::Finished {
        reason,
        completion_tokens,
        ..
    }) = harness.terminal(running)
    else {
        panic!("{:?}", harness.events(running));
    };
    assert_eq!((reason, completion_tokens), (FinishReason::MaxTokens, 30));
}

/// A request running alone through a shrinking drain keeps room for every page of the blocks
/// it may still take, a block of a model of several layers holding a page per layer: the shrink
/// keeps its held pages and that many pages for each of its remaining blocks, and the request
/// steps on to its end rather than meeting a shortage the shrink made.
#[test]
fn a_shrink_keeps_room_for_every_page_of_the_blocks_a_running_request_may_take() {
    let mut harness = Deployment::tokens().pages(4).kv_units(1024).build();
    let running = harness.submit(token(1, 6, 60));
    harness.run_until(20, |harness| !harness.tokens(running).is_empty());
    let replied = harness.drain_to(Instant::now() + Duration::from_secs(60), true);
    responded_after(&mut harness, &replied);

    let Some(Event::Finished {
        reason,
        completion_tokens,
        ..
    }) = harness.terminal(running)
    else {
        panic!("{:?}", harness.events(running));
    };
    assert_eq!((reason, completion_tokens), (FinishReason::MaxTokens, 60));
}

/// A shrinking drain gives memory back while a request still runs, not only once the last one
/// ended: once the cached blocks are evicted, the arena is reported shrunk below what it took
/// before the drain while the running request steps on, and the request, whose blocks grow past
/// what it held when the drain began, still reaches its end.
#[test]
fn a_shrinking_drain_gives_memory_back_while_a_request_runs_and_keeps_what_it_takes() {
    // Blocks of sixteen tokens: the running request fills none when the drain begins and three
    // by its end.
    const WIDE_BLOCK: u32 = 16;
    let mut harness = Deployment::tokens()
        .cache(&[(ContextPolicy::append(), WIDE_BLOCK)])
        .build();
    let kv = harness.region("kv-0");
    for id in 1..=3 {
        harness.submit(token(id, 40, 2));
    }
    harness.settle(100);
    let running = harness.submit(token(4, 6, 40));
    harness.run_until(20, |harness| !harness.tokens(running).is_empty());

    let replied = harness.drain_to(Instant::now() + Duration::from_secs(60), true);
    harness.run_until(50, |harness| {
        shrunk(harness).iter().any(|(region, _)| *region == kv)
    });
    assert!(
        harness.terminal(running).is_none(),
        "the arena was shrunk while the request ran: {:?}",
        shrunk(&harness)
    );
    responded_after(&mut harness, &replied);
    let Some(Event::Finished {
        reason,
        completion_tokens,
        ..
    }) = harness.terminal(running)
    else {
        panic!("{:?}", harness.events(running));
    };
    assert_eq!((reason, completion_tokens), (FinishReason::MaxTokens, 40));
}

/// P/D: an import has no bound. A continuation whose import the pool answers only long after a
/// copy of its size would be given up (`kv_cache_config.prefetch_timeout_base`, which bounds the
/// copies of cached blocks alone; a transfer's one-time setup, such as the Transfer Server taking
/// its GPUs' contexts, can take that long) waits for the answer, sends nothing meanwhile, and
/// then runs on from the imported positions to its end as an import, not a migration.
#[test]
fn an_import_the_pool_answers_late_lands_as_an_import() {
    const PROMPT: u32 = 13;
    let mut harness = Deployment::tokens().build();
    let mut request = token(1, PROMPT, BUDGET);
    request.transfer = true;
    // Nothing is published under keys, so the continuation finds the lent positions only by
    // importing them.
    request.cache.write = false;
    let id = harness.submit(request.clone());
    harness.run_until(50, |harness| harness.terminal(id).is_some());
    let Some(Event::Migratable {
        lend: Some(lend), ..
    }) = harness.terminal(id)
    else {
        panic!("{:?}", harness.events(id));
    };
    let generated = harness.tokens(id);

    // The pool holds the import's answer back far past a copy's bound.
    harness
        .pool
        .withhold(|request, _| matches!(request, Request::Import { .. }));
    let mut continuation = request;
    continuation.transfer = false;
    continuation.lend = Some(lend);
    continuation.generated_token_ids = generated;
    let before = harness.events(id).len();
    harness.submit(continuation);
    harness.run_until(20, |harness| {
        harness
            .taken()
            .iter()
            .any(|request| matches!(request, Request::Import { .. }))
    });
    harness.advance(proto::config::DEFAULT_PREFETCH_TIMEOUT_BASE * 10);
    harness.run(20);
    assert!(harness.pool.withheld() > 0, "the import is unanswered");
    assert_eq!(
        harness.events(id).len(),
        before,
        "nothing of it is sent while the import is unanswered: {:?}",
        harness.events(id)
    );

    harness.pool.release();
    harness.run_until(200, |harness| {
        harness.terminal(id).is_some() && harness.events(id).len() > before
    });
    assert!(
        harness.finished_with(id, FinishReason::MaxTokens),
        "{:?}",
        harness.events(id)
    );
    let migrations = harness
        .events(id)
        .iter()
        .filter(|event| matches!(event, Event::Migratable { .. }))
        .count();
    assert_eq!(
        migrations,
        1,
        "only the handoff migrated it: {:?}",
        harness.events(id)
    );
    assert_eq!(harness.failure(), None);
}

/// P/D: a continuation whose group's arena cannot hold the imported pages now, with growth
/// outstanding (a promoted target growing into its predecessor's memory), waits for the room
/// however long it takes without giving the import up, and once the arena grew its import lands
/// and the request runs on from the lent positions, computing none of them here.
#[test]
fn an_import_waiting_for_room_lands_once_the_arena_grew() {
    // Ten blocks: more than the room the arena keeps beside the lender's blocks below.
    const PROMPT: u32 = 10 * BLOCK;
    let mut harness = Deployment::tokens().build();
    let mut request = token(1, PROMPT, BUDGET);
    request.transfer = true;
    // Nothing is published under keys, so the continuation finds the lent positions only by
    // importing them.
    request.cache.write = false;
    let id = harness.submit(request.clone());
    harness.run_until(50, |harness| harness.terminal(id).is_some());
    let Some(Event::Migratable {
        lend: Some(lend), ..
    }) = harness.terminal(id)
    else {
        panic!("{:?}", harness.events(id));
    };
    let generated = harness.tokens(id);

    // The arena keeps little more than the lent blocks, and grows later.
    let kv = harness.region("kv-0");
    let reached = harness.resize("kv-0", 12);
    assert!(
        reached < 2 * 10,
        "the arena keeps less than two records: {reached}"
    );
    harness.apply(Message::Growing(kv, Some(256)));

    let mut continuation = request;
    continuation.transfer = false;
    continuation.lend = Some(lend);
    continuation.generated_token_ids = generated;
    harness.submit(continuation);
    harness.run(20);
    harness.advance(proto::config::DEFAULT_PREFETCH_TIMEOUT_BASE * 4);
    harness.run(20);
    let migrated = |harness: &mut Harness| {
        harness
            .events(id)
            .iter()
            .filter(|event| matches!(event, Event::Migratable { .. }))
            .count()
            > 1
    };
    assert!(
        !migrated(&mut harness),
        "the import was given up while it waited for room: {:?}",
        harness.events(id)
    );

    assert_eq!(harness.resize("kv-0", 256), 256);
    harness.apply(Message::Growing(kv, None));
    harness.run_until(200, |harness| {
        harness.finished_with(id, FinishReason::MaxTokens) || migrated(harness)
    });
    assert!(
        harness.finished_with(id, FinishReason::MaxTokens),
        "{:?}",
        harness.events(id)
    );
    assert!(
        harness
            .taken()
            .iter()
            .any(|request| matches!(request, Request::Import { .. })),
        "the continuation imported the lent positions"
    );
    assert_eq!(harness.failure(), None);
}

/// A shrinking drain gives back the blocks the pool kept while a request that leaves held them: its
/// give-back evicts the cached blocks the running request committed, which the pool keeps while the
/// request's table holds them, and the request leaves at the deadline with a batch on the device,
/// its release waiting for that batch. The kept blocks are evicted again once the release retired,
/// and the drain is responded to only once the arena gave back everything.
#[test]
fn a_shrinking_drain_gives_back_the_blocks_kept_while_a_leaving_request_held_them() {
    let mut harness = Deployment::tokens().build();
    let kv = harness.region("kv-0");
    let running = harness.submit(token(1, 40, 60));
    harness.run_until(30, |harness| harness.tokens(running).len() >= 2);

    // From here each batch stays on the device through the step after it: the request leaves at
    // the deadline with a batch on the device, whose completion its release waits for.
    harness.fake.hold();
    harness.step_slow();
    let replied = harness.drain_to(Instant::now(), true);
    let mut responded = false;
    for _ in 0..200 {
        harness.step_slow();
        if replied.try_recv().is_ok() {
            responded = true;
            break;
        }
    }
    assert!(
        responded,
        "the drain was not responded to: {}",
        harness.summary()
    );
    assert!(drained(harness.events(running).last()));
    assert_eq!(
        shrunk(&harness)
            .into_iter()
            .rfind(|(region, _)| *region == kv),
        Some((kv, 0)),
        "the arena gives back everything before the drain is responded to: {}",
        harness.summary()
    );
}

/// A shrinking drain waits for every page retired behind a batch on the device to free and for
/// the final shrink to reach zero before replying, even when the leaving request wrote no cached
/// blocks (`kept` is empty and no `Evict` is in flight).
#[test]
fn a_shrinking_drain_waits_for_retiring_pages_of_an_uncached_request_before_replying() {
    let mut harness = Deployment::tokens().build();
    let kv = harness.region("kv-0");
    let mut unwritten = token(1, 40, 60);
    unwritten.cache.write = false;
    let running = harness.submit(unwritten);
    harness.run_until(30, |harness| harness.tokens(running).len() >= 2);

    // Freeze the pool's observed `completed` sequence before the next batch lands so the leaving
    // request's `Detach` retires its pages behind an unreached stamp when `Resize(0)` arrives.
    harness.fake.hold_completed();
    harness.step();
    let replied = harness.drain_to(Instant::now(), true);
    for _ in 0..8 {
        harness.step();
    }
    assert!(
        replied.try_recv().is_err(),
        "the drain replied while retiring pages still held arena units: shrunk={:?}",
        shrunk(&harness)
    );
    harness.fake.release_completed();

    assert!(
        replied_within(&mut harness, &replied, 200),
        "the drain was not responded to: {}",
        harness.summary()
    );
    assert!(drained(harness.events(running).last()));
    assert_eq!(
        shrunk(&harness)
            .into_iter()
            .rfind(|(region, _)| *region == kv),
        Some((kv, 0)),
        "the arena gives back everything before the drain is responded to: {}",
        harness.summary()
    );
}

/// A shrinking drain whose cached blocks are kept behind an unreached batch stamp does not
/// accept a short `Resized` as the final shrink: once the batch retires and the kept blocks
/// evict, the drain shrinks the arena to zero before replying.
#[test]
fn a_shrinking_drain_waits_for_final_shrink_to_reach_zero_behind_a_held_batch() {
    let mut harness = Deployment::tokens().build();
    let kv = harness.region("kv-0");
    let running = harness.submit(token(1, 40, 60));
    harness.run_until(30, |harness| harness.tokens(running).len() >= 2);

    // Freeze the pool's observed `completed` sequence before the next batch lands so `Detach`,
    // `Evict` and any premature `Resize(0)` hit the pool while the stamp is still unreached.
    harness.fake.hold_completed();
    harness.step();
    let replied = harness.drain_to(Instant::now(), true);
    for _ in 0..20 {
        harness.step();
    }
    assert!(
        replied.try_recv().is_err(),
        "the drain replied while kept/retiring blocks still held arena units: shrunk={:?}",
        shrunk(&harness)
    );
    harness.fake.release_completed();

    assert!(
        replied_within(&mut harness, &replied, 200),
        "the drain was not responded to: {}",
        harness.summary()
    );
    assert!(drained(harness.events(running).last()));
    assert_eq!(
        shrunk(&harness)
            .into_iter()
            .rfind(|(region, _)| *region == kv),
        Some((kv, 0)),
        "the arena gives back everything before the drain is responded to: {}",
        harness.summary()
    );
}

/// A drain to a replica that holds its pages in regions of its own lends request 1, still running
/// at the drain's `deadline`, for the deployment's lease: the request ends as migratable for the
/// drain, naming the lend its continuation imports. Returns the lend and the receiver of the
/// drain's reply.
fn lent(harness: &mut Harness, deadline: Instant) -> (Lend, crossbeam_channel::Receiver<()>) {
    let id = harness.submit(token(1, 2 * BLOCK, BUDGET));
    harness.run_until(20, |harness| harness.tokens(id).len() >= 2);

    let replied = harness.drain_lending(deadline);
    harness.run_until(50, |harness| harness.terminal(id).is_some());
    let Some(Event::Migratable {
        cause: MigrationCause::Drain,
        lend: Some(lend),
        ..
    }) = harness.terminal(id)
    else {
        panic!("{:?}", harness.events(id));
    };
    (lend, replied)
}

/// A drain's reply is the epoch's `Drained`, after which the epoch's processes may exit and its
/// session close, which ends every lend it holds. The reply therefore waits, past the lent
/// request's end, until the replica that continues it returned the lend once its import ended,
/// and then comes at once.
#[test]
fn a_drain_s_reply_waits_until_the_importer_returns_its_lend() {
    // A lease longer than the case: only the importer's return ends the lend.
    let mut harness = Deployment::tokens().lease(Duration::from_secs(600)).build();
    let (lend, replied) = lent(&mut harness, Instant::now());
    assert!(
        !replied_within(&mut harness, &replied, 20),
        "the drain was responded to while its lend stood"
    );

    assert!(harness.pool.give_back(lend.session, OwnerId(lend.owner)));
    assert!(replied_within(&mut harness, &replied, 20));
}

/// A lend no replica returns ends with its lease (`kv_cache_config.lease`): the drain's reply
/// comes then, never later than that one lease past the lend.
#[test]
fn a_drain_s_reply_comes_once_the_lease_of_its_unreturned_lend_passed() {
    let lease = Duration::from_millis(300);
    let mut harness = Deployment::tokens().lease(lease).build();
    let drained_at = Instant::now();
    let (_, replied) = lent(&mut harness, drained_at);

    while replied.try_recv().is_err() {
        assert!(
            drained_at.elapsed() < lease + Duration::from_secs(5),
            "the lease passed and the drain was not responded to: {}",
            harness.summary()
        );
        harness.step();
        std::thread::sleep(Duration::from_millis(2));
    }
    // The lend took effect after the drain began, and its lease is the deployment's.
    assert!(
        drained_at.elapsed() >= lease,
        "responded to before the lease passed"
    );
}

/// The running requests of a lending drain (to an epoch of another layout, which gives the
/// arenas' memory back) whose deadline is far away step on to their own ends on this engine,
/// each on the owner it held before the drain: none is preempted, ended early or lent.
#[test]
fn a_lending_drain_s_running_requests_run_to_their_ends_before_its_deadline() {
    let mut harness = Deployment::tokens().pages(4).kv_units(1024).build();
    let ids = [
        harness.submit(token(1, 2 * BLOCK, 40)),
        harness.submit(token(2, 2 * BLOCK, 40)),
    ];
    harness.run_until(20, |harness| {
        ids.iter().all(|id| harness.tokens(*id).len() >= 2)
    });
    let owners: Vec<Option<OwnerId>> = ids.iter().map(|id| harness.owner(*id, A)).collect();

    let replied = harness.drain_lending(Instant::now() + Duration::from_secs(60));
    harness.run_until(400, |harness| {
        ids.iter().all(|id| harness.terminal(*id).is_some())
    });

    for (id, owner) in ids.into_iter().zip(owners) {
        let Some(Event::Finished {
            reason,
            completion_tokens,
            ..
        }) = harness.terminal(id)
        else {
            panic!("request {} did not finish: {:?}", id.0, harness.events(id));
        };
        assert_eq!((reason, completion_tokens), (FinishReason::MaxTokens, 40));
        assert_eq!(
            harness.owner(id, A),
            owner,
            "request {} was preempted",
            id.0
        );
    }
    assert!(replied_within(&mut harness, &replied, 20));
}

/// `Message::Precopy` runs its `Owners` listing rounds on the scheduler's loop and replies once
/// the listing converges, so an epoch update's target can pre-copy after shadow verification and
/// immediately before reporting `Parked`.
#[test]
fn precopy_message_lists_owners_and_replies_on_convergence() {
    let mut harness = Deployment::tokens().build();
    let (reply, replied) = crossbeam_channel::bounded(1);
    harness.apply(Message::Precopy(reply));
    assert!(
        replied_within(&mut harness, &replied, 20),
        "Message::Precopy did not converge and reply: {}",
        harness.summary()
    );
    assert!(
        harness
            .taken()
            .iter()
            .any(|request| matches!(request, Request::Owners)),
        "Message::Precopy submitted no Request::Owners"
    );
}

/// A shrinking lending drain must not call `Request::Evict` (avoiding spurious `Kept` replies on
/// lent blocks) while lent owners stand, yet once running steps and lend creation finish it
/// shrinks unheld tail memory down to the exact lent reach (via `BufferPool::evict_past` + one
/// tail `Resize`) so a cross-layout successor can grow its arena and import the lends. Once the
/// importer returns the lend, the drain flushes, shrinks to zero, and replies.
#[test]
fn a_shrinking_lending_drain_gives_back_unheld_tail_without_evicting_while_lends_stand() {
    let mut harness = Deployment::tokens().lease(Duration::from_secs(600)).build();

    // Populate the prefix cache with a completed request before the crossing request starts.
    let cached = harness.submit(token(1, 2 * BLOCK, 2));
    harness.run_until(40, |harness| harness.terminal(cached).is_some());

    let crossing = harness.submit(token(2, 2 * BLOCK, BUDGET));
    harness.run_until(20, |harness| harness.tokens(crossing).len() >= 2);

    let before_drain = harness.taken().len();
    let replied = harness.drain_lending(Instant::now());
    harness.run_until(50, |harness| harness.terminal(crossing).is_some());
    let Some(Event::Migratable {
        cause: MigrationCause::Drain,
        lend: Some(lend),
        ..
    }) = harness.terminal(crossing)
    else {
        panic!("{:?}", harness.events(crossing));
    };

    assert!(
        !replied_within(&mut harness, &replied, 20),
        "the drain replied while its lend stood"
    );
    let while_lent = &harness.taken()[before_drain..];
    assert!(
        !while_lent
            .iter()
            .any(|req| matches!(req, Request::Evict { .. })),
        "a shrinking lending drain must not submit Request::Evict while lends stand: {while_lent:?}"
    );
    assert!(
        while_lent
            .iter()
            .any(|req| matches!(req, Request::Resize { bytes, .. } if *bytes > 0)),
        "a shrinking lending drain must shrink unheld tail to lent reach so the successor can \
         grow and import: {while_lent:?}"
    );

    assert!(harness.pool.give_back(lend.session, OwnerId(lend.owner)));
    assert!(replied_within(&mut harness, &replied, 20));
    assert!(
        harness.taken()[before_drain..]
            .iter()
            .any(|req| matches!(req, Request::Resize { bytes: 0, .. })),
        "returning the lend did not trigger the final shrink to zero"
    );
}

/// When two running requests stand lent concurrently in Wave 2 (`W = 2`) of a shrinking rolling-
/// wave drain and the higher-offset lend returns first, dropping its published shared blocks from
/// `refs == 2` to `refs == 1` must re-trigger `evict_past(0)` and shrink the arena down to the
/// remaining lend's reach before the second lend returns.
#[test]
fn returning_a_tail_lend_re_evicts_published_blocks_and_shrinks_while_another_lend_stands() {
    let mut harness = Deployment::tokens().lease(Duration::from_secs(600)).build();

    // Three requests staged in order so any two remaining in Wave 2 (`W = 2`) after Wave 1
    // (`W = 1`) returns have strictly ordered arena offsets (`lo` < `hi`).
    let r1 = harness.submit(token(1, 2 * BLOCK, 100));
    harness.run_until(30, |harness| harness.tokens(r1).len() >= 2);
    let r2 = harness.submit(token(2, 4 * BLOCK, 100));
    harness.run_until(40, |harness| harness.tokens(r2).len() >= 2);
    let r3 = harness.submit(token(3, 6 * BLOCK, 100));
    harness.run_until(50, |harness| harness.tokens(r3).len() >= 2);
    let ids = [r1, r2, r3];

    let replied = harness.drain_lending(Instant::now());

    // Wave 1 (seed, W = 1): wait for the first request to lend, then return it to unlock Wave 2.
    harness.run_until(60, |harness| {
        ids.iter().any(|id| harness.terminal(*id).is_some())
    });
    let lend_of = |harness: &Harness, id| match harness.terminal(id) {
        Some(Event::Migratable {
            cause: MigrationCause::Drain,
            lend: Some(lend),
            ..
        }) => Some(lend),
        _ => None,
    };
    let (w1_id, w1_lend) = ids
        .iter()
        .find_map(|&id| lend_of(&harness, id).map(|lend| (id, lend)))
        .expect("Wave 1 must emit one drain lend");
    assert!(
        harness
            .pool
            .give_back(w1_lend.session, OwnerId(w1_lend.owner))
    );

    // Wave 2 (W = 2): both remaining requests lend concurrently (`lo` has lower arena offsets than
    // `hi`).
    let wave2: Vec<RequestId> = ids.into_iter().filter(|&id| id != w1_id).collect();
    assert_eq!(wave2.len(), 2);
    harness.run_until(80, |harness| {
        wave2.iter().all(|id| harness.terminal(*id).is_some())
    });
    let lend_lo = lend_of(&harness, wave2[0])
        .unwrap_or_else(|| panic!("expected Wave 2 drain lend for {:?}", wave2[0]));
    let lend_hi = lend_of(&harness, wave2[1])
        .unwrap_or_else(|| panic!("expected Wave 2 drain lend for {:?}", wave2[1]));

    // Let the initial tail-shrink settle while both Wave 2 lends stand.
    assert!(!replied_within(&mut harness, &replied, 15));
    let kv = harness.region("kv-0");
    let before_return = shrunk(&harness)
        .into_iter()
        .filter(|(region, _)| *region == kv)
        .map(|(_, units)| units)
        .min()
        .unwrap_or(u32::MAX);

    // Returning the higher-offset (tail) lend must evict its newly-unheld published blocks and
    // shrink the arena strictly below `before_return` while `lend_lo` still stands.
    assert!(
        harness
            .pool
            .give_back(lend_hi.session, OwnerId(lend_hi.owner))
    );
    assert!(!replied_within(&mut harness, &replied, 20));
    let after_tail_return = shrunk(&harness)
        .into_iter()
        .filter(|(region, _)| *region == kv)
        .map(|(_, units)| units)
        .min()
        .unwrap_or(u32::MAX);
    assert!(
        after_tail_return < before_return,
        "returning the tail lend must shrink arena strictly below {before_return}, got \
         {after_tail_return}"
    );

    assert!(
        harness
            .pool
            .give_back(lend_lo.session, OwnerId(lend_lo.owner))
    );
    assert!(replied_within(&mut harness, &replied, 20));
}

/// A shrinking lending drain with multiple running requests lends them in bounded rolling waves
/// (`W = 1` seed, `W = 2` steady state) driven by `hlse_core::serving::Serving`: non-selected
/// peers continue decoding uninterrupted while active lends stand, returning a wave's lend via
/// `give_back` advances the next wave, no arena expands during the drain, and once all lends
/// return the drain shrinks to zero and replies.
#[test]
fn a_rolling_wave_lending_drain_keeps_peers_decoding_and_advances_on_return() {
    let mut harness = Deployment::tokens()
        .slots(4)
        .pages(8)
        .kv_units(1024)
        .lease(Duration::from_secs(600))
        .build();
    let ids = [
        harness.submit(token(1, 2 * BLOCK, 100)),
        harness.submit(token(2, 2 * BLOCK, 100)),
        harness.submit(token(3, 2 * BLOCK, 100)),
        harness.submit(token(4, 2 * BLOCK, 100)),
    ];
    harness.run_until(40, |harness| {
        ids.iter().all(|id| harness.tokens(*id).len() >= 2)
    });

    let before_drain = harness.taken().len();
    let replied = harness.drain_lending(Instant::now());

    // Wave 1 (seed): exactly 1 request lends while all 3 peers continue decoding.
    harness.run_until(60, |harness| {
        ids.iter()
            .filter(|id| harness.terminal(**id).is_some())
            .count()
            >= 1
    });
    let wave1_lent: Vec<(RequestId, Lend)> = ids
        .iter()
        .filter_map(|&id| match harness.terminal(id) {
            Some(Event::Migratable {
                cause: MigrationCause::Drain,
                lend: Some(lend),
                ..
            }) => Some((id, lend)),
            _ => None,
        })
        .collect();
    assert_eq!(
        wave1_lent.len(),
        1,
        "Wave 1 must lend exactly 1 seed request; got {}",
        wave1_lent.len()
    );
    let (w1_id, w1_lend) = wave1_lent[0].clone();
    let peer_counts_before: Vec<(RequestId, usize)> = ids
        .iter()
        .copied()
        .filter(|&id| id != w1_id)
        .map(|id| (id, harness.tokens(id).len()))
        .collect();

    // Step while Wave 1's lend stands: peers decode more tokens, no second wave starts yet,
    // and the drain does not reply.
    harness.run(20);
    assert!(
        replied.try_recv().is_err(),
        "drain replied while Wave 1 stood"
    );
    for (peer_id, before) in &peer_counts_before {
        assert!(
            harness.terminal(*peer_id).is_none(),
            "peer {} should not lend before Wave 1 returns",
            peer_id.0
        );
        assert!(
            harness.tokens(*peer_id).len() > *before,
            "peer {} stalled during Wave 1 (before={before}, after={})",
            peer_id.0,
            harness.tokens(*peer_id).len()
        );
    }

    // Returning Wave 1 widens the rolling wave to W = 2: 2 peers lend while the 4th still runs.
    assert!(
        harness
            .pool
            .give_back(w1_lend.session, OwnerId(w1_lend.owner))
    );
    harness.run_until(60, |harness| {
        ids.iter()
            .filter(|id| harness.terminal(**id).is_some())
            .count()
            >= 3
    });
    let wave2_lent: Vec<(RequestId, Lend)> = ids
        .iter()
        .filter_map(|&id| {
            if id == w1_id {
                return None;
            }
            match harness.terminal(id) {
                Some(Event::Migratable {
                    cause: MigrationCause::Drain,
                    lend: Some(lend),
                    ..
                }) => Some((id, lend)),
                _ => None,
            }
        })
        .collect();
    assert_eq!(
        wave2_lent.len(),
        2,
        "Wave 2 must lend 2 requests while the 4th peer continues; got {}",
        wave2_lent.len()
    );
    let last_peer = ids
        .iter()
        .copied()
        .find(|&id| id != w1_id && !wave2_lent.iter().any(|(w, _)| *w == id))
        .expect("4th peer remains active during Wave 2");
    let last_before = harness.tokens(last_peer).len();
    harness.run(15);
    assert!(
        harness.terminal(last_peer).is_none(),
        "4th peer should wait for Wave 2 return"
    );
    assert!(
        harness.tokens(last_peer).len() > last_before,
        "4th peer stalled during Wave 2"
    );

    // Return Wave 2 lends -> Wave 3 lends the 4th peer -> return it -> drain shrinks & replies.
    for (_, lend) in &wave2_lent {
        assert!(harness.pool.give_back(lend.session, OwnerId(lend.owner)));
    }
    harness.run_until(60, |harness| harness.terminal(last_peer).is_some());
    let Some(Event::Migratable {
        cause: MigrationCause::Drain,
        lend: Some(w3_lend),
        ..
    }) = harness.terminal(last_peer)
    else {
        panic!(
            "4th peer did not lend in Wave 3: {:?}",
            harness.events(last_peer)
        );
    };
    assert!(
        harness
            .pool
            .give_back(w3_lend.session, OwnerId(w3_lend.owner))
    );
    assert!(
        replied_within(&mut harness, &replied, 40),
        "drain did not reply after all wave lends returned: {}",
        harness.summary()
    );

    // Every arena `Resize` during drain is strictly non-increasing (`NoExpandDuringDrain`),
    // ending with a shrink to 0 bytes after the final wave return.
    let during_drain = &harness.taken()[before_drain..];
    let mut last_bytes: std::collections::BTreeMap<u32, u64> = std::collections::BTreeMap::new();
    for req in during_drain {
        if let Request::Resize { arena, bytes } = *req
            && let Some(prev) = last_bytes.insert(arena, bytes)
        {
            assert!(
                bytes <= prev,
                "drain must not grow arena {arena} (NoExpandDuringDrain): {prev} -> {bytes}"
            );
        }
    }
    assert!(
        during_drain
            .iter()
            .any(|req| matches!(req, Request::Resize { bytes: 0, .. })),
        "drain did not shrink arenas to zero after final wave return"
    );
}

/// Regression test for Defect L: cross-replica P/D disaggregation on one host (distinct sessions
/// and distinct device arenas, identical `(tensors, encoding)` representation, including dual-arena
/// `WriteProtection::Always`) transfers a prompt with multiple committed full blocks (`>= 1` full
/// blocks + partial tail). `Take` takes nothing (separate device memories), `Request::Import`
/// copies every block as `Held::Private`, and the decode scheduler's `Request::Commit` for every
/// imported full block succeeds without `Cause::Position`, completing the request cleanly.
///
/// Conversely, when the target replica states a different class representation (`encoding`),
/// `Scheduler::lend_root` differs even when page seeds match (as in `E4M3 <-> BF16` or
/// single-head KV `TP4 <-> TP8`), so the target submits zero `Request::Commit`s while `BufferPool`
/// deduplicates committed source blocks in `imported_sources`.
#[test]
fn cross_replica_pd_import_commits_multiple_full_blocks_and_cross_representation_skips_commit() {
    const PROMPT: u32 = 3 * BLOCK + 3;

    // Part A: Same-representation P/D across separate device arenas (with dual-arena decode).
    let mut prefill = Deployment::tokens()
        .replica("prefill")
        .encoding([5; 32])
        .lease(Duration::from_secs(600))
        .build();
    let mut req = token(1, PROMPT, BUDGET);
    req.transfer = true;
    let id = prefill.submit(req.clone());
    prefill.run_until(80, |h| h.terminal(id).is_some());

    let Some(Event::Migratable {
        cause: MigrationCause::Handoff,
        lend: Some(lend),
        ..
    }) = prefill.terminal(id)
    else {
        panic!("prefill did not lend: {:?}", prefill.events(id));
    };
    assert_eq!(lend.tokens, PROMPT);
    let generated = prefill.tokens(id);
    assert_eq!(generated.len(), 1);

    let mut decode = prefill.beside(
        Deployment::tokens()
            .replica("decode")
            .encoding([5; 32])
            .dual_arena(64)
            .lease(Duration::from_secs(600)),
    );
    let assert_continued_on_replica =
        |harness: &Harness, req_id: RequestId, prefilled: usize, batches: &[ScheduleOutput]| {
            let Some(Event::Finished {
                reason,
                prompt_tokens,
                completion_tokens,
                ..
            }) = harness.terminal(req_id)
            else {
                panic!(
                    "replica did not finish {req_id:?}: {:?}",
                    harness.events(req_id)
                );
            };
            assert_eq!(reason, FinishReason::MaxTokens);
            assert_eq!(prompt_tokens, PROMPT as usize);
            assert_eq!(completion_tokens, BUDGET);
            assert_eq!(harness.tokens(req_id).len(), BUDGET - prefilled);
            let first = batches
                .iter()
                .find(|batch| {
                    (batch.function == "prefill" || batch.function == "decode")
                        && batch.requests.contains(&req_id)
                })
                .expect("decode replica ran at least one batch for continuation");
            assert_eq!(first.function, "decode");
            assert_eq!(first.columns.rows.cache_positions, &[PROMPT as i32]);
        };

    let mut continuation = req.clone();
    continuation.transfer = false;
    continuation.lend = Some(lend);
    let prefilled_a = generated.len();
    let before_decode = decode.taken().len();
    let batches = resubmitted(&mut decode, continuation, generated);
    let decode_reqs = &decode.taken()[before_decode..];
    assert!(
        decode_reqs
            .iter()
            .any(|r| matches!(r, Request::Import { .. })),
        "decode replica must import from prefill replica across separate arenas"
    );
    assert!(
        decode_reqs
            .iter()
            .any(|r| matches!(r, Request::Commit { at: 0, .. })),
        "same-representation decode replica must commit imported full blocks into its cache"
    );
    assert_continued_on_replica(&decode, id, prefilled_a, &batches);

    // Part B: Cross-representation continuation with identical page seeds (`encoding` differs):
    // `lend_root` differs so target publishes nothing (`0` `Request::Commit`s) and finishes
    // cleanly without `Cause::Position` while `BufferPool` uses `imported_sources` dedup.
    let mut src = Deployment::tokens()
        .replica("src")
        .encoding([1; 32])
        .lease(Duration::from_secs(600))
        .build();
    let mut req2 = token(2, PROMPT, BUDGET);
    req2.transfer = true;
    let id2 = src.submit(req2.clone());
    src.run_until(80, |h| h.terminal(id2).is_some());

    let Some(Event::Migratable {
        cause: MigrationCause::Handoff,
        lend: Some(lend2),
        ..
    }) = src.terminal(id2)
    else {
        panic!("source did not lend: {:?}", src.events(id2));
    };
    let gen2 = src.tokens(id2);

    let mut dst = src.beside(
        Deployment::tokens()
            .replica("dst")
            .encoding([2; 32])
            .lease(Duration::from_secs(600)),
    );
    let mut cont2 = req2;
    cont2.transfer = false;
    cont2.lend = Some(lend2);
    let prefilled_b = gen2.len();
    let before_dst = dst.taken().len();
    let batches2 = resubmitted(&mut dst, cont2, gen2);
    let dst_reqs = &dst.taken()[before_dst..];
    assert!(
        dst_reqs.iter().any(|r| matches!(r, Request::Import { .. })),
        "cross-representation target must import from source"
    );
    assert!(
        !dst_reqs.iter().any(|r| matches!(r, Request::Commit { .. })),
        "cross-representation target must not commit imported blocks into its prefix cache"
    );
    assert_continued_on_replica(&dst, id2, prefilled_b, &batches2);
}
