//! Keys: the key of every block the scheduler publishes and what an admission and a request's
//! outputs ask of the buffer pool by key. A request commits each full block of its context once it
//! is computed, at its position and under a key of its own; an admission pins, by those keys, the
//! deepest cached prefix of its prompt within the reuse limit, and its prefill starts there; a
//! resumed request's prompt holds the tokens it generated before, so its admission pins the blocks
//! the request it continues committed. A request's cache policy decides what it reads and writes,
//! and its isolation key roots a chain that only its own requests reach.
//!
//! The keys are the serving machine's chain digests: equal for equal token prefixes and distinct
//! otherwise. The cases assert that relation through the `Commit`s and `Pin`s the buffer pool
//! takes, never a key's bytes.

use engine::batch::cache::ContextPolicy;
use engine::scheduler::Message;
use proto::request::{Event, FinishReason, GenerationRequest, MigrationCause, RequestId};
use storage::Key;
use storage::runtime::{Cause, Completion, OwnerId, Request};

use crate::harness::{A, BLOCK, Deployment, Harness, prompt, row_positions, token};

/// The `Commit`s the buffer pool took for `owner`, in order: class, position, key, tokens.
fn commits(harness: &Harness, owner: OwnerId) -> Vec<(u8, u32, Key, u16)> {
    let taken = harness.taken().into_iter();
    taken
        .filter_map(|request| match request {
            Request::Commit {
                owner: of,
                class,
                at,
                key,
                tokens,
                ..
            } if of == owner => Some((class, at, key, tokens)),
            _ => None,
        })
        .collect()
}

/// The keys of the `Commit`s the buffer pool took for `owner`, in order.
fn committed(harness: &Harness, owner: OwnerId) -> Vec<Key> {
    let commits = commits(harness, owner).into_iter();
    commits.map(|(_, _, key, _)| key).collect()
}

/// The `Pin`s the buffer pool took after the first `skip` requests it took, in order.
fn pins(harness: &Harness, skip: usize) -> Vec<Request> {
    let taken = harness.taken().into_iter().skip(skip);
    taken
        .filter(|request| matches!(request, Request::Pin { .. }))
        .collect()
}

/// The first cache position request `id`'s first prefill or decode after the `skip` first
/// batches the executor was passed wrote: where its computation started.
fn first_written(harness: &Harness, id: RequestId, skip: usize) -> i32 {
    let batches = harness.batches().into_iter().skip(skip);
    let mut calls = batches.filter(|batch| {
        (batch.function == "prefill" || batch.function == "decode") && batch.requests.contains(&id)
    });
    let first = calls.next().expect("a call of the request");
    row_positions(&first, id)[0]
}

/// The cached tokens the scheduling event of request `id` reports: the prompt tokens its
/// admission found cached.
fn cached(harness: &Harness, id: RequestId) -> usize {
    let events = harness.events(id);
    let Some(Event::Scheduled { cached_tokens, .. }) = events.first() else {
        panic!("request {} was not scheduled first: {events:?}", id.0);
    };
    *cached_tokens
}

/// Request `of`'s prompt of `tokens` tokens, followed by `more` tokens of request `id`'s: a
/// request that continues another's prompt.
fn continuing(id: u64, of: u64, tokens: u32, more: u32, max: usize) -> GenerationRequest {
    let mut request = token(id, tokens + more, max);
    request.prompt_token_ids = prompt(of, tokens)
        .into_iter()
        .chain(prompt(id, more))
        .collect();
    request
}

/// Runs request `request` to its end alone and returns its owner on group [`A`].
fn served(harness: &mut Harness, request: GenerationRequest) -> OwnerId {
    let id = harness.submit(request);
    harness.run_until(10, |harness| harness.owner(id, A).is_some());
    let owner = harness.owner(id, A).unwrap();
    harness.settle(100);
    owner
}

/// A request commits each full block of its context once it is computed: block `k` at position `k`
/// of class 0 with [`BLOCK`] tokens, each under a key of its own; a request of the same prompt
/// commits the same keys, and one of another prompt none of them.
#[test]
fn a_request_commits_each_full_block_under_the_key_of_its_prefix() {
    let mut harness = Deployment::tokens().build();
    let mut first = token(1, 8, 1);
    first.prompt_token_ids = (1..=8).collect();
    let owner = served(&mut harness, first);

    let commits = commits(&harness, owner);
    let places: Vec<(u8, u32, u16)> = commits
        .iter()
        .map(|(class, at, _, tokens)| (*class, *at, *tokens))
        .collect();
    assert_eq!(places, [(0, 0, BLOCK as u16), (0, 1, BLOCK as u16)]);
    assert_ne!(commits[0].2, commits[1].2);

    // A prompt of other tokens: its blocks are keyed apart from the first's.
    let mut other = token(2, 8, 1);
    other.prompt_token_ids = (101..=108).collect();
    let other = served(&mut harness, other);
    let keys = committed(&harness, other);
    assert_eq!(keys.len(), 2);
    assert!(
        keys.iter()
            .all(|key| !committed(&harness, owner).contains(key))
    );
}

/// An admission pins the blocks of its hit from position 0, at most the reuse limit
/// `(prompt_len - 1) / block * block`, so that its prefill computes at least its last prompt token;
/// its prefill starts at the hit, which its scheduling event reports as its cached tokens.
#[test]
fn an_admission_pins_its_hit_within_the_reuse_limit_and_its_prefill_starts_there() {
    let mut harness = Deployment::tokens().build();
    let first = served(&mut harness, token(1, 12, 1));
    let keys = committed(&harness, first);
    assert_eq!(keys.len(), 3);

    // The same prompt: its reuse limit is 8, two blocks of the three cached. Its admission pins
    // them; its prefill computes the third, which its commit keeps as its own: the group already
    // holds a block under that key.
    let mut same = token(2, 12, 1);
    same.prompt_token_ids = prompt(1, 12);
    let skip = (harness.batches().len(), harness.taken().len());
    let same = harness.submit(same);
    harness.settle(100);
    let pinned = pins(&harness, skip.1);
    let [
        Request::Pin {
            class,
            at,
            keys: pinned,
            ..
        },
    ] = &pinned[..]
    else {
        panic!("{pinned:?}");
    };
    assert!(harness.finished_with(same, FinishReason::MaxTokens));
    assert_eq!((*class, *at, &pinned[..]), (0, 0, &keys[..2]));
    assert_eq!(first_written(&harness, same, skip.0), 8);
    assert_eq!(cached(&harness, same), 8);

    // A prompt that continues it: all three blocks.
    let skip = (harness.batches().len(), harness.taken().len());
    let longer = harness.submit(continuing(3, 1, 12, 5, 1));
    harness.settle(100);
    let pinned = pins(&harness, skip.1);
    let [
        Request::Pin {
            class,
            at,
            keys: pinned,
            ..
        },
    ] = &pinned[..]
    else {
        panic!("{pinned:?}");
    };
    assert_eq!((*class, *at, pinned), (0, 0, &keys));
    assert_eq!(first_written(&harness, longer, skip.0), 12);
    assert_eq!(harness.tokens(longer).len(), 1);
    assert_eq!(cached(&harness, longer), 12);
}

/// A `Pin` the pool refuses (the catalogue the scheduler learned names blocks the pool no longer
/// holds under those keys) is a miss, never the request's end: a new request of a cached prompt
/// computes its prompt from position 0, and a resumed request computes the blocks over its
/// generated tokens; each runs to its full budget and the scheduler goes on serving.
#[test]
fn a_request_whose_pin_is_refused_computes_the_blocks_and_completes_in_full() {
    let mut harness = Deployment::tokens().build();
    let first = served(&mut harness, token(1, 12, 1));
    assert_eq!(committed(&harness, first).len(), 3);
    harness
        .pool
        .refuse(|request| matches!(request, Request::Pin { .. }).then_some(Cause::Key));

    // A new request of the same prompt: the catalogue names two blocks within its reuse limit.
    let mut same = token(2, 12, 6);
    same.prompt_token_ids = prompt(1, 12);
    let skip = (harness.batches().len(), harness.taken().len());
    let same = harness.submit(same);
    harness.settle(200);
    assert!(!pins(&harness, skip.1).is_empty(), "its admission pins");
    assert!(harness.finished_with(same, FinishReason::MaxTokens));
    assert_eq!(harness.tokens(same).len(), 6);
    assert_eq!(first_written(&harness, same, skip.0), 0);

    // A resumed request whose generated tokens span cached blocks: they are computed again, and it
    // continues its budget.
    let id = harness.submit(token(3, 6, 20));
    let (_, generated, _) = migrate(&mut harness, id, 5);
    harness.run(5);
    let (events, _) = resume(&mut harness, id, generated);
    assert!(
        matches!(events.last(), Some(Event::Finished { .. })),
        "{events:?}"
    );
    assert!(harness.finished_with(id, FinishReason::MaxTokens));
    assert_eq!(harness.tokens(id).len(), 20, "it continues its budget");
    assert_eq!(harness.failure(), None);
}

/// A request that computes a block its group already holds under the same key keeps its own copy
/// and runs on: its commit hands the block to the pool under that key, which keeps the group's
/// block (`Duplicate`), and the request decodes to its budget over its own pages, pinning nothing
/// for the block.
#[test]
fn a_request_whose_computed_block_the_group_holds_runs_on_over_its_own_copy() {
    let mut harness = Deployment::tokens().build();
    let first = served(&mut harness, token(1, 12, 1));
    let keys = committed(&harness, first);
    assert_eq!(keys.len(), 3);

    // Its reuse limit maps two blocks; the third, which its prefill computes, the group holds.
    let mut same = token(2, 12, 6);
    same.prompt_token_ids = prompt(1, 12);
    let skip = harness.taken().len();
    let same = harness.submit(same);
    harness.run_until(10, |harness| harness.owner(same, A).is_some());
    let owner = harness.owner(same, A).unwrap();
    harness.settle(100);

    let pinned = pins(&harness, skip);
    assert!(
        !pinned
            .iter()
            .any(|pin| matches!(pin, Request::Pin { at: 2, .. })),
        "{pinned:?}"
    );
    let kept = harness.responses().into_iter().any(|response| {
        matches!(
            response,
            (Request::Commit { owner: of, at: 2, key, .. }, Completion::Duplicate)
                if of == owner && key == keys[2]
        )
    });
    assert!(
        kept,
        "the computed block is committed under the group's key and kept as a duplicate"
    );
    assert!(
        harness.finished_with(same, FinishReason::MaxTokens),
        "{:?}",
        harness.events(same)
    );
    assert_eq!(harness.tokens(same).len(), 6);
}

/// An isolation key roots a chain of its own: a request of the same prompt without it finds nothing
/// and computes the prompt, and one with it pins the blocks the first committed.
#[test]
fn an_isolation_key_roots_a_chain_only_its_own_requests_reach() {
    let mut harness = Deployment::tokens().build();
    let mut first = token(1, 13, 1);
    first.cache.isolation_key = Some(7);
    let owner = served(&mut harness, first);
    let keys = committed(&harness, owner);
    assert_eq!(keys.len(), 3);

    let mut open = token(2, 13, 1);
    open.prompt_token_ids = prompt(1, 13);
    let skip = (harness.batches().len(), harness.taken().len());
    let open = harness.submit(open);
    harness.settle(100);
    assert_eq!(first_written(&harness, open, skip.0), 0);
    assert!(pins(&harness, skip.1).is_empty());

    let mut same = token(3, 13, 1);
    same.prompt_token_ids = prompt(1, 13);
    same.cache.isolation_key = Some(7);
    let skip = (harness.batches().len(), harness.taken().len());
    let same = harness.submit(same);
    harness.settle(100);
    assert_eq!(first_written(&harness, same, skip.0), 12);
    let pinned = pins(&harness, skip.1);
    let [
        Request::Pin {
            class,
            at,
            keys: pinned,
            ..
        },
    ] = &pinned[..]
    else {
        panic!("{pinned:?}");
    };
    assert_eq!((*class, *at, pinned), (0, 0, &keys));
}

/// A request whose cache policy reads nothing pins nothing at its admission and computes its
/// prompt, though its blocks are cached (what it computes and its group holds under the same keys
/// its commits map afterwards); one that writes nothing commits nothing over its life.
#[test]
fn a_request_that_reads_nothing_pins_nothing_and_one_that_writes_nothing_commits_nothing() {
    let mut harness = Deployment::tokens().build();
    served(&mut harness, token(1, 13, 1));

    let mut unread = token(2, 13, 4);
    unread.prompt_token_ids = prompt(1, 13);
    unread.cache.read = false;
    let skip = harness.batches().len();
    let unread = harness.submit(unread);
    harness.settle(100);
    assert_eq!(first_written(&harness, unread, skip), 0);
    assert_eq!(cached(&harness, unread), 0);

    let mut unwritten = token(3, 13, 12);
    unwritten.cache.write = false;
    let unwritten_owner = served(&mut harness, unwritten);
    assert!(commits(&harness, unwritten_owner).is_empty());
    assert_eq!(harness.tokens(RequestId(3)).len(), 12);
}

/// A deployment that caches no prefixes (`kv_cache.prefix_caching = false`) neither writes nor
/// reads them, whatever the requests' cache policies say: a request commits no block, and a request
/// of the same prompt maps no cached prefix and computes its prompt from position 0. Switched on
/// again, the requests admitted from then on commit their blocks.
#[test]
fn a_deployment_that_caches_no_prefixes_commits_and_maps_no_block() {
    let mut harness = Deployment::tokens().build();
    harness.tune(|tuning| tuning.prefix_caching = false);
    harness.step();

    let first = served(&mut harness, token(1, 13, 4));
    assert!(commits(&harness, first).is_empty());

    let mut same = token(2, 13, 4);
    same.prompt_token_ids = prompt(1, 13);
    let skip = (harness.batches().len(), harness.taken().len());
    let same = harness.submit(same);
    harness.settle(100);
    assert!(pins(&harness, skip.1).is_empty());
    assert_eq!(cached(&harness, same), 0);
    assert_eq!(first_written(&harness, same, skip.0), 0);
    assert_eq!(harness.tokens(same).len(), 4);

    harness.tune(|tuning| tuning.prefix_caching = true);
    harness.step();
    let cached_again = served(&mut harness, token(3, 13, 4));
    assert_eq!(commits(&harness, cached_again).len(), 4);
}

/// A resumed request's prompt holds the tokens it generated before: its admission pins the blocks
/// the request it continues committed over its prompt and those tokens, its prefill starts after
/// them, and it generates the rest of its budget.
#[test]
fn a_resumed_request_pins_the_blocks_over_its_generated_tokens_and_continues_its_budget() {
    let mut harness = Deployment::tokens().build();
    let first = token(1, 6, 6);
    let owner = served(&mut harness, first);
    let generated = harness.tokens(RequestId(1));
    assert_eq!(generated.len(), 6);
    // Its prompt and the first five tokens it generated were computed: two full blocks.
    let keys = committed(&harness, owner);
    assert_eq!(keys.len(), 2);

    let mut resumed = token(2, 6, 20);
    resumed.prompt_token_ids = prompt(1, 6);
    resumed.generated_token_ids = generated;
    let skip = (harness.batches().len(), harness.taken().len());
    let resumed = harness.submit(resumed);
    harness.settle(300);

    let pinned = pins(&harness, skip.1);
    let [
        Request::Pin {
            class,
            at,
            keys: pinned,
            ..
        },
    ] = &pinned[..]
    else {
        panic!("{pinned:?}");
    };
    assert_eq!((*class, *at, pinned), (0, 0, &keys));
    assert_eq!(first_written(&harness, resumed, skip.0), 8);
    assert_eq!(harness.tokens(resumed).len(), 14, "it continues its budget");
}

/// Requests of one prompt that arrive together each compute its blocks, and the commits of all but
/// the first map the blocks the first published: a map whose blocks are still committing at the
/// buffer pool waits for those commits, so every request finds the blocks it maps and runs to its
/// end.
#[test]
fn requests_of_one_prompt_arriving_together_map_the_blocks_the_first_commits() {
    let mut harness = Deployment::tokens().build();
    let ids: Vec<RequestId> = (1..=6u64)
        .map(|id| {
            let mut request = token(id, 20, 12);
            request.prompt_token_ids = prompt(1, 20);
            harness.submit(request)
        })
        .collect();
    harness.settle(400);

    for id in ids {
        assert!(
            harness.finished_with(id, FinishReason::MaxTokens),
            "{:?}",
            harness.events(id)
        );
        assert_eq!(harness.tokens(id).len(), 12);
    }
}

/// A request that reads nothing computes a prompt whose blocks its group holds: each commit maps
/// the group's block in place of the pages it computed, releasing those pages first. Its next
/// batch, formed while its prefill ran, reads the prompt's positions through its slot's table, so
/// it reaches the executor only once the table holds the mapped blocks (the fake reports a read of
/// a block its slot holds no entry for), and the request decodes to its budget.
#[test]
fn a_batch_formed_across_a_commit_s_map_reads_the_mapped_blocks() {
    let mut harness = Deployment::tokens().build();
    served(&mut harness, token(1, 13, 1));

    let mut unread = token(2, 13, 4);
    unread.prompt_token_ids = prompt(1, 13);
    unread.cache.read = false;
    let unread = harness.submit(unread);
    harness.settle(100);

    assert!(
        harness.finished_with(unread, FinishReason::MaxTokens),
        "{:?}",
        harness.events(unread)
    );
    assert_eq!(harness.tokens(unread).len(), 4);
}

/// Runs request `id` until it was sent `tokens` tokens, then drains the deployment with a deadline
/// that has passed, so that the request leaves as migratable, and opens admission again. Returns
/// the request's owner on group [`A`], the tokens it generated and the positions it wrote.
fn migrate(harness: &mut Harness, id: RequestId, tokens: usize) -> (OwnerId, Vec<u32>, u32) {
    harness.run_until(100, |harness| harness.tokens(id).len() >= tokens);
    let owner = harness.owner(id, A).unwrap();
    let (reply, paused) = crossbeam_channel::bounded(1);
    harness.apply(Message::Pause(reply));
    harness.run_until(10, |_| paused.try_recv().is_ok());

    let (reply, drained) = crossbeam_channel::bounded(1);
    harness.apply(Message::Drain(
        MigrationCause::Drain,
        Some(std::time::Instant::now()),
        false,
        false,
        reply,
    ));
    harness.run_until(50, |_| drained.try_recv().is_ok());
    harness.apply(Message::Resume);
    let Some(Event::Migratable { .. }) = harness.terminal(id) else {
        panic!("{:?}", harness.events(id));
    };

    let written = harness
        .batches_of(id)
        .iter()
        .flat_map(|batch| row_positions(batch, id))
        .max()
        .unwrap();
    (owner, harness.tokens(id), written as u32 + 1)
}

/// The `Pin`s, `Load`s and `Clone`s the buffer pool took after the first `skip` requests it took,
/// in order: what admissions read of the cache.
fn read_requests(harness: &Harness, skip: usize) -> Vec<Request> {
    let taken = harness.taken().into_iter().skip(skip);
    taken
        .filter(|request| {
            matches!(
                request,
                Request::Pin { .. } | Request::Load { .. } | Request::Clone { .. }
            )
        })
        .collect()
}

/// A request that leaves as migratable commits, in each full-attention and sliding-window class,
/// its partial last block under its tail key with its token count, after the full blocks it
/// committed as they filled: each class's full blocks under keys of their own, and its tail under a
/// key that names no full block and no other class's tail.
#[test]
fn a_migrating_request_commits_its_partial_last_block_of_each_class_under_its_tail_key() {
    let window = ContextPolicy::windowed(8);
    let mut harness = Deployment::tokens()
        .cache(&[(ContextPolicy::append(), BLOCK), (window, BLOCK)])
        .build();
    let id = harness.submit(token(1, 6, 20));
    let (owner, _, written) = migrate(&mut harness, id, 5);
    let (full, rest) = (written / BLOCK, written % BLOCK);
    assert!(rest > 0, "{written} tokens end in a partial block");
    harness.run(5);

    let commits = commits(&harness, owner);
    let mut tails = Vec::new();
    for class in [0, 1] {
        let of_class: Vec<(u8, u32, Key, u16)> = commits
            .iter()
            .filter(|commit| commit.0 == class)
            .copied()
            .collect();
        let shape: Vec<(u32, u16)> = of_class.iter().map(|c| (c.1, c.3)).collect();
        let mut expected: Vec<(u32, u16)> = (0..full).map(|at| (at, BLOCK as u16)).collect();
        expected.push((full, rest as u16));
        assert_eq!(shape, expected, "class {class}");
        tails.push(of_class.last().unwrap().2);
    }
    for tail in &tails {
        let named = commits.iter().filter(|commit| commit.2 == *tail).count();
        assert_eq!(named, 1, "a tail's key names no other block");
    }
}

/// A resumed request whose hit ends in the partial last block the request it continues committed as
/// it left clones that block under its tail key, at the position after the blocks it pins, and
/// continues from it.
#[test]
fn a_resumed_request_clones_the_partial_last_block_its_predecessor_left() {
    let mut harness = Deployment::tokens().build();
    let id = harness.submit(token(1, 6, 20));
    let (owner, generated, written) = migrate(&mut harness, id, 5);
    let (full, rest) = (written / BLOCK, written % BLOCK);
    assert!(rest > 0, "{written} tokens end in a partial block");
    harness.run(5);
    let commits = commits(&harness, owner);
    let tail = commits
        .iter()
        .find(|commit| commit.1 == full && commit.3 == rest as u16)
        .map(|commit| commit.2)
        .expect("the tail's commit");

    let mut resumed = token(1, 6, 20);
    resumed.generated_token_ids = generated;
    let skip = (harness.batches().len(), harness.taken().len());
    harness.submit(resumed);
    harness.run_until(300, |harness| {
        matches!(harness.events(id).last(), Some(Event::Finished { .. }))
    });

    let reads = read_requests(&harness, skip.1);
    let pinned: Vec<Key> = commits
        .iter()
        .filter(|commit| commit.1 < full)
        .map(|commit| commit.2)
        .collect();
    let [
        Request::Pin {
            class: 0,
            at: 0,
            keys,
            ..
        },
        Request::Clone {
            class: 0, at, key, ..
        },
    ] = &reads[..]
    else {
        panic!("{reads:?}");
    };
    assert_eq!(keys, &pinned);
    assert_eq!((*at, *key), (full, tail));
    assert_eq!(
        first_written(&harness, id, skip.0),
        written as i32,
        "its first call decodes the last token of its context"
    );
    assert_eq!(harness.tokens(id).len(), 20, "it continues its budget");
}

/// The second life of request `id`, resumed with the tokens it `generated` before, until it
/// ends: its events from that life on, and the requests the pool took meanwhile.
fn resume(harness: &mut Harness, id: RequestId, generated: Vec<u32>) -> (Vec<Event>, Vec<Request>) {
    let lives = harness.events(id).len();
    let taken = harness.taken().len();
    let mut resumed = token(id.0, 6, 20);
    resumed.generated_token_ids = generated;
    harness.submit(resumed);
    harness.run_until(300, |harness| {
        let events = harness.events(id);
        events.len() > lives
            && matches!(
                events.last(),
                Some(Event::Finished { .. } | Event::Migratable { .. })
            )
    });
    let events = harness.events(id).split_off(lives);
    let requests = harness.taken().split_off(taken);
    (events, requests)
}

/// A clone the pool refuses for its key (the tail the request it continues kept is gone) is a miss:
/// the resumed request is admitted again without the tail, computes the tail's positions from the
/// end of its full blocks on this engine, asks for the tail once, and runs on to its budget.
#[test]
fn a_clone_refused_for_its_key_is_a_miss_the_request_computes() {
    let mut harness = Deployment::tokens().build();
    let id = harness.submit(token(1, 6, 20));
    let (_, generated, written) = migrate(&mut harness, id, 5);
    let full = written / BLOCK * BLOCK;
    harness.run(5);
    harness
        .pool
        .refuse(|request| matches!(request, Request::Clone { .. }).then_some(Cause::Key));

    let skip = harness.batches().len();
    let (events, requests) = resume(&mut harness, id, generated);
    assert!(
        matches!(events.last(), Some(Event::Finished { .. })),
        "{events:?}"
    );
    let clones = requests
        .iter()
        .filter(|request| matches!(request, Request::Clone { .. }))
        .count();
    assert_eq!(clones, 1, "the tail is asked for once");
    let prefills = harness
        .batches()
        .into_iter()
        .skip(skip)
        .filter(|batch| batch.function == "prefill" && batch.requests.contains(&id));
    let starts: Vec<i32> = prefills.map(|batch| row_positions(&batch, id)[0]).collect();
    assert_eq!(starts.first(), Some(&(full as i32)), "{starts:?}");
    assert_eq!(harness.tokens(id).len(), 20, "it continues its budget");
}

/// A clone whose copy the group's workers have not finished by its bound (the prefetch timeouts of
/// the block it moves) is given up through the group (`Finish { ok: false }`); its tail is a miss
/// the request computes on this engine, and it runs on to its budget
/// (`kv_cache_config.prefetch_timeout_base`).
#[test]
fn a_clone_given_up_at_its_bound_is_a_miss_the_request_computes() {
    let mut harness = Deployment::tokens().build();
    let id = harness.submit(token(1, 6, 20));
    let (_, generated, _) = migrate(&mut harness, id, 5);
    harness.run(5);

    // The group's batches stay on the device: the clone's copy does not finish.
    harness.fake.hold();
    let lives = harness.events(id).len();
    let skip = harness.taken().len();
    let mut resumed = token(1, 6, 20);
    resumed.generated_token_ids = generated;
    harness.submit(resumed);
    harness.run_until(30, |harness| {
        read_requests(harness, skip)
            .iter()
            .any(|request| matches!(request, Request::Clone { .. }))
    });
    harness.run(5);
    assert_eq!(harness.events(id).len(), lives + 1, "only its admission");

    harness.advance(proto::config::DEFAULT_PREFETCH_TIMEOUT_BASE * 2);
    harness.run(5);
    let given_up = harness
        .taken()
        .into_iter()
        .skip(skip)
        .any(|request| matches!(request, Request::Finish { ok: false, .. }));
    assert!(given_up, "the copy is given up through its group");
    harness.fake.resume();
    harness.run_until(300, |harness| {
        matches!(harness.events(id).last(), Some(Event::Finished { .. }))
    });
    let events = harness.events(id).split_off(lives);
    assert!(
        !events
            .iter()
            .any(|event| matches!(event, Event::Migratable { .. })),
        "{events:?}"
    );
    assert_eq!(harness.tokens(id).len(), 20, "it continues its budget");
}

/// A clone the pool answers `Shortage` (no room for the copy's page) took no page and leaves the
/// tail cached: the resumed request, which formed no step meanwhile, gives way, is resumed once
/// its group has room, maps and clones the tail again, and runs on to its budget.
#[test]
fn a_clone_short_of_room_is_asked_again_when_the_request_resumes() {
    let mut harness = Deployment::tokens().build();
    let id = harness.submit(token(1, 6, 20));
    let (_, generated, _) = migrate(&mut harness, id, 5);
    harness.run(5);
    // The first clone finds no room; the pool has room for the ones after it.
    let shorted = std::cell::Cell::new(false);
    harness
        .pool
        .short(move |request| matches!(request, Request::Clone { .. }) && !shorted.replace(true));

    let (events, requests) = resume(&mut harness, id, generated);
    assert!(
        matches!(events.last(), Some(Event::Finished { .. })),
        "{events:?}"
    );
    let clones = requests
        .iter()
        .filter(|request| matches!(request, Request::Clone { .. }))
        .count();
    assert_eq!(
        clones, 2,
        "the tail is cloned again once the request resumes"
    );
    assert_eq!(harness.tokens(id).len(), 20, "it continues its budget");
    harness.settle(100);
    assert_eq!(harness.held(), 0);
}

/// A resumed request whose admission map is a miss (its full blocks were evicted while its pin
/// waited) while the clone of its tail is still copying gives back what it holds only once the
/// copy ended: no `Release` of the tail's position overtakes the copy that fills it, so the pool
/// accepts every release, the executor's tables never take the clone's page after its release,
/// and the request runs on to its budget.
#[test]
fn a_map_missed_during_a_clone_gives_its_tail_back_after_the_copy() {
    // Seven blocks of four positions: the second request's growth evicts the cached full blocks
    // the resumed request's pin names.
    let mut harness = Deployment::tokens().kv_units(7).build();
    let id = harness.submit(token(1, 6, 20));
    let (_, generated, _) = migrate(&mut harness, id, 5);
    harness.run(5);
    let growing = harness.submit(token(2, 12, 30));
    let (events, requests) = resume(&mut harness, id, generated);

    assert!(
        matches!(events.last(), Some(Event::Finished { .. })),
        "{events:?}"
    );
    assert!(
        requests
            .iter()
            .any(|request| matches!(request, Request::Clone { .. })),
        "the tail is cloned"
    );
    let refused: Vec<_> = harness
        .responses()
        .into_iter()
        .filter(|(request, completion)| {
            matches!(request, Request::Release { .. })
                && matches!(completion, Completion::Refused { .. })
        })
        .collect();
    assert!(refused.is_empty(), "{refused:?}");
    assert_eq!(harness.tokens(id).len(), 20, "it continues its budget");
    harness.settle(300);
    assert!(
        matches!(harness.terminal(growing), Some(Event::Finished { .. })),
        "{}",
        harness.summary()
    );
    assert_eq!(harness.held(), 0);
}

/// Replacing only `speculative_config.model` / `model_dir` in a kernel generation keeps the
/// epoch's startup page seeds and package code unchanged, so the drafter's weights identity
/// carried in `Numerics` must isolate draft-cache block keys across switch, trial, commit and
/// rollback: blocks cached under drafter A are never matched under drafter B (or the trial
/// between them), and rolling back to drafter A restores drafter A's block keys without matching
/// anything drafter B or the trial wrote.
#[test]
fn a_generation_changing_only_the_drafter_keys_draft_cache_blocks_apart() {
    use crossbeam_channel::bounded;
    use engine::batch::Numerics;

    let build = builder::Build::new("meta", "meta", "meta");
    let kernels = proto::config::Kernels::new();
    let drafter_a = Key([0x11; 32]);
    let drafter_b = Key([0x22; 32]);
    let numerics_a = Numerics::with_drafter(&build, ("", &kernels), None, Some(&drafter_a));
    let numerics_b = Numerics::with_drafter(&build, ("", &kernels), None, Some(&drafter_b));
    let trial = Numerics::trial(numerics_a, numerics_b);

    let mut harness = Deployment::tokens()
        .speculative(3)
        .cache(&[
            (ContextPolicy::append(), BLOCK),
            (ContextPolicy::append(), BLOCK),
        ])
        .numerics(numerics_a)
        .build();

    let draft_commits = |harness: &Harness, owner: OwnerId| -> Vec<Key> {
        commits(harness, owner)
            .into_iter()
            .filter(|(class, ..)| *class == 1)
            .map(|(_, _, key, _)| key)
            .collect()
    };
    let draft_pins = |harness: &Harness, skip: usize| -> Vec<Key> {
        pins(harness, skip)
            .into_iter()
            .filter_map(|request| match request {
                Request::Pin { class: 1, keys, .. } => Some(keys),
                _ => None,
            })
            .flatten()
            .collect()
    };
    let renumber = |harness: &mut Harness, numerics: Numerics| {
        let (reply, replied) = bounded(1);
        harness.apply(Message::Numerics(numerics, reply));
        replied.try_recv().unwrap();
    };

    // Drafter A commits draft-cache blocks (class 1), and a second request under drafter A hits them.
    let first_a = served(&mut harness, token(1, 12, 1));
    let draft_a = draft_commits(&harness, first_a);
    assert_eq!(
        draft_a.len(),
        3,
        "three full draft-cache blocks under drafter A"
    );

    let mut hit_a = token(2, 12, 1);
    hit_a.prompt_token_ids = prompt(1, 12);
    let skip = harness.taken().len();
    served(&mut harness, hit_a);
    assert_eq!(draft_pins(&harness, skip), draft_a[..2]);

    // Switching to the trial between drafter A and drafter B isolates cached draft blocks.
    renumber(&mut harness, trial);
    let mut on_trial = token(3, 12, 1);
    on_trial.prompt_token_ids = prompt(1, 12);
    let skip = harness.taken().len();
    let trial_owner = served(&mut harness, on_trial);
    assert!(
        draft_pins(&harness, skip).is_empty(),
        "trial must not pin drafter A's draft-cache blocks"
    );
    let draft_trial = draft_commits(&harness, trial_owner);
    assert_eq!(draft_trial.len(), 3);
    assert!(
        draft_trial.iter().all(|key| !draft_a.contains(key)),
        "trial draft-cache keys must differ from drafter A's"
    );

    // Committing drafter B produces distinct draft-cache keys and pins nothing from A or trial.
    renumber(&mut harness, numerics_b);
    let mut on_b = token(4, 12, 1);
    on_b.prompt_token_ids = prompt(1, 12);
    let skip = harness.taken().len();
    let owner_b = served(&mut harness, on_b);
    assert!(
        draft_pins(&harness, skip).is_empty(),
        "drafter B must not pin drafter A's or trial's draft-cache blocks"
    );
    let draft_b = draft_commits(&harness, owner_b);
    assert_eq!(draft_b.len(), 3);
    assert!(
        draft_b
            .iter()
            .all(|key| !draft_a.contains(key) && !draft_trial.contains(key)),
        "drafter B's draft-cache keys must differ from both drafter A's and trial's"
    );

    // Rolling back to drafter A triggers a fresh replacement version: it pins nothing from
    // drafter B or the trial, commits its own distinct draft-cache keys, and serves hits under
    // those keys on subsequent requests.
    renumber(&mut harness, numerics_a);
    let mut back_to_a = token(5, 12, 1);
    back_to_a.prompt_token_ids = prompt(1, 12);
    let skip = harness.taken().len();
    let owner_back = served(&mut harness, back_to_a);
    assert!(
        draft_pins(&harness, skip).is_empty(),
        "rollback to drafter A must never pin drafter B's or trial's draft-cache blocks"
    );
    let draft_back = draft_commits(&harness, owner_back);
    assert_eq!(draft_back.len(), 3);
    assert!(
        draft_back
            .iter()
            .all(|key| !draft_b.contains(key) && !draft_trial.contains(key)),
        "post-rollback draft-cache keys must differ from drafter B's and trial's"
    );

    let mut hit_back = token(6, 12, 1);
    hit_back.prompt_token_ids = prompt(1, 12);
    let skip = harness.taken().len();
    served(&mut harness, hit_back);
    assert_eq!(draft_pins(&harness, skip), draft_back[..2]);

    // Across two fresh epochs sharing one buffer pool (same initial declaration version),
    // identical drafter A shares `draft_a` keys while a different drafter B produces distinct
    // draft-cache keys and never pins `draft_a`.
    let spec_deployment = |numerics: Numerics| {
        Deployment::tokens()
            .speculative(3)
            .cache(&[
                (ContextPolicy::append(), BLOCK),
                (ContextPolicy::append(), BLOCK),
            ])
            .numerics(numerics)
    };
    let mut epoch1 = spec_deployment(numerics_a).build();
    let epoch1_owner = served(&mut epoch1, token(1, 12, 1));
    let epoch1_draft_a = draft_commits(&epoch1, epoch1_owner);
    assert_eq!(epoch1_draft_a, draft_a);

    let mut epoch2_b = epoch1.beside(spec_deployment(numerics_b));
    let mut req_b = token(11, 12, 1);
    req_b.prompt_token_ids = prompt(1, 12);
    let skip = epoch2_b.taken().len();
    let epoch2_b_owner = served(&mut epoch2_b, req_b);
    assert!(
        draft_pins(&epoch2_b, skip).is_empty(),
        "a fresh epoch with drafter B must not pin drafter A's cached draft blocks"
    );
    let epoch2_draft_b: Vec<Key> = epoch2_b
        .taken()
        .into_iter()
        .skip(skip)
        .filter_map(|request| match request {
            Request::Commit {
                owner,
                class: 1,
                key,
                ..
            } if owner == epoch2_b_owner => Some(key),
            _ => None,
        })
        .collect();
    assert_eq!(epoch2_draft_b.len(), 3);
    assert!(
        epoch2_draft_b
            .iter()
            .all(|key| !epoch1_draft_a.contains(key)),
        "a fresh epoch with drafter B must commit distinct draft-cache keys from drafter A"
    );

    let epoch1_back = epoch2_b.roll_back();
    let mut epoch3_a = epoch1_back.beside(spec_deployment(numerics_a));
    let mut req_a = token(12, 12, 1);
    req_a.prompt_token_ids = prompt(1, 12);
    let skip = epoch3_a.taken().len();
    served(&mut epoch3_a, req_a);
    assert_eq!(
        draft_pins(&epoch3_a, skip),
        epoch1_draft_a[..2],
        "a fresh epoch with the same drafter A pins drafter A's cached draft blocks"
    );
}
