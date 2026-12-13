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
use std::time::Duration;

use engine::batch::{ErrorCode, ScheduleOutput};
use engine::scheduler::Message;
use hlse_core::contexts::ContextDecl;
use proto::request::{Event, FinishReason, GenerationRequest, MigrationCause, RequestId};
use storage::Key;
use storage::runtime::{Completion, OwnerId, Request};

use crate::harness::{BLOCK, Deployment, Harness, sharing, token};

/// Whether `event` is the `Migratable` of a drain with no stored step.
pub(super) fn drained(event: Option<&Event>) -> bool {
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
pub(super) fn replied_within<T>(
    harness: &mut Harness,
    replied: &crossbeam_channel::Receiver<T>,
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

    let deadline = harness.now() + Duration::from_millis(300);
    let replied = harness.drain(deadline);
    let events = harness.events(waiting);
    assert!(events.len() == 1 && drained(events.first()), "{events:?}");

    // Admission is closed: a request that arrives now leaves at the next pass.
    let late = harness.submit(token(3, 6, 4));
    harness.step();
    let events = harness.events(late);
    assert!(events.len() == 1 && drained(events.first()), "{events:?}");
    assert!(harness.batches_of(late).is_empty());

    // The running request runs on until the deadline on the driven clock.
    let generated = harness.tokens(running).len();
    for _ in 0..100 {
        if harness.terminal(running).is_some() {
            break;
        }
        assert!(
            replied.try_recv().is_err(),
            "the drain was responded to while a request ran"
        );
        harness.advance(Duration::from_millis(10));
        harness.step();
    }
    assert!(
        harness.terminal(running).is_some(),
        "the running request did not leave at its deadline: {}",
        harness.summary()
    );
    assert!(harness.now() >= deadline, "it left before the deadline");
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

    let replied = harness.drain(harness.now() + Duration::from_secs(60));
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

    let replied = harness.drain_to(harness.now(), true);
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
        .position(|request| matches!(request, Request::SetTarget { bytes: 0, .. }));
    assert!(
        matches!((detached, shrunk), (Some(detached), Some(shrunk)) if detached < shrunk),
        "the pool took the Detach at {detached:?} and the shrink at {shrunk:?}"
    );
}

/// The tokens a migrated request may generate in all.
pub(super) const BUDGET: usize = 12;

/// Request 1 of a prompt of `prompt` tokens runs until it was sent two tokens; a drain whose
/// deadline has passed then ends it as migratable, its blocks holding the prompt and its first
/// generated token. Returns the request and the tokens it generated, with admission open again
/// (`Resume`).
pub(super) fn migrated(harness: &mut Harness, prompt: u32) -> (GenerationRequest, Vec<u32>) {
    let request = token(1, prompt, BUDGET);
    let id = harness.submit(request.clone());
    harness.run_until(20, |harness| harness.tokens(id).len() >= 2);

    let replied = harness.drain(harness.now());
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
pub(super) fn resubmitted(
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

    let replied = harness.drain(harness.now());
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
            (ContextDecl::append(), BLOCK),
            (ContextDecl::overwrite(), BLOCK),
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
            (ContextDecl::append(), BLOCK),
            (ContextDecl::overwrite(), BLOCK),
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
            (ContextDecl::append(), BLOCK),
            (ContextDecl::overwrite(), BLOCK),
        ])
        .build();

    // First request primes and caches the first two blocks so the lent request commits duplicates
    // alongside unique blocks; a second unrelated primer caches blocks that Flush must evict.
    let primer = harness.submit(sharing(10, 1, 2 * BLOCK + 1, 1));
    harness.run_until(50, |harness| harness.terminal(primer).is_some());
    assert!(harness.finished_with(primer, FinishReason::MaxTokens));
    let unrelated = harness.submit(sharing(11, 99, 2 * BLOCK + 1, 1));
    harness.run_until(50, |harness| harness.terminal(unrelated).is_some());
    assert!(harness.finished_with(unrelated, FinishReason::MaxTokens));

    // The request to hand off computes the same prefix with cache reads off so its first two
    // commits hit Duplicate (zero-copy repointed onto the primer's shared cached blocks), then
    // commits two further shared blocks plus a tail, and lends its owner.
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
        "the lent owner ({}) committed two duplicate prefix blocks: {commits:?}",
        lend.owner
    );

    // Target-side eviction pressure: flush the cache and churn unrelated requests while the lend
    // stands. Unheld cached blocks are evicted, while the lent owner's zero-copy repointed shared
    // references keep both duplicate prefix blocks pinned and protected from eviction.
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
        !evicted.is_empty(),
        "eviction pressure must evict unheld cached blocks while the lend stands"
    );
    assert!(
        duplicate_keys.iter().all(|key| !evicted.contains(key)),
        "zero-copy repointed duplicate blocks stay held by the lent owner and must not be evicted"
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

    let replied = harness.drain(harness.now());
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

    let replied = successor.drain(successor.now() + Duration::from_secs(60));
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

    let replied = harness.drain(harness.now() + Duration::from_secs(60));
    assert!(
        replied_within(&mut harness, &replied, 20),
        "{}",
        harness.summary()
    );
}
