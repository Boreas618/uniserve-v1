//! Memory decisions: what each request's contexts ask of the buffer pool as it runs.
//!
//! A full-attention context holds every block before its request's end, so a prompt longer than its
//! arena is refused its pages; a sliding window gives up the blocks behind its window as its
//! request runs (`Release`), never one a later row reads, so that a prompt longer than the arena is
//! computed in chunks within it. With a host tier, the write policy stores every block a commit
//! publishes of a class with a host copy, each once, a sliding window's only where it still reads
//! it at an aligned boundary of its prompt.

use std::collections::HashMap;
use std::time::Duration;

use engine::batch::cache::ContextPolicy;
use engine::batch::{ScheduleOutput, StateCopy};
use engine::scheduler::Message;
use proto::report::StreamTime;
use proto::request::{FinishReason, GenerationRequest, RequestId};
use storage::Key;
use storage::runtime::{Cause, Completion, GroupId, Medium, OwnerId, Request};

use crate::harness::{A, BLOCK, Deployment, Harness, prompt, row_positions, sharing, token};

/// A sliding window of eight tokens, two blocks.
const WINDOW: ContextPolicy = ContextPolicy::windowed(8);

/// The model of a full-attention cache group (class 0) and a sliding window (class 1).
const HYBRID: [(ContextPolicy, u32); 2] = [(ContextPolicy::append(), BLOCK), (WINDOW, BLOCK)];

/// A prompt whose blocks outnumber the arena's units is rejected before it is scheduled when every
/// block must be held at once (full attention), and is computed in chunks when a sliding window
/// bounds the blocks that must coexist, giving up the blocks behind its window as it goes.
#[test]
fn a_prompt_longer_than_the_region_is_computed_in_chunks_when_a_window_bounds_its_blocks() {
    // Ten blocks of prompt in a region of eight units, in chunks of eight tokens.
    let mut full = Deployment::tokens().kv_units(8).chunk(8).build();
    let refused = full.submit(token(1, 40, 2));
    full.settle(50);
    assert!(
        full.rejected_for_capacity(refused),
        "{:?}",
        full.events(refused)
    );
    assert!(full.batches_of(refused).is_empty());

    let mut windowed = Deployment::tokens()
        .cache(&[(WINDOW, BLOCK)])
        .kv_units(8)
        .chunk(8)
        .build();
    let id = windowed.submit(token(1, 40, 2));
    windowed.settle(200);
    assert_eq!(windowed.tokens(id).len(), 2);
    let prefills = windowed
        .batches_of(id)
        .iter()
        .filter(|batch| batch.function == "prefill")
        .count();
    // Four chunks of eight tokens through 32, then 32..36 (preserving the window read at the
    // prompt's deepest reusable boundary 36) and 36..40.
    assert_eq!(
        prefills, 6,
        "four 8-token chunks plus the reusable boundary split 32..36 and 36..40"
    );
    let released = windowed
        .taken()
        .into_iter()
        .any(|request| matches!(request, Request::Release { class: 0, .. }));
    assert!(released, "the blocks behind the window were given up");

    // Reissuing the same 40-token prompt reuses the window blocks preserved at 36.
    let mut again = token(2, 40, 2);
    again.prompt_token_ids = prompt(1, 40);
    let again = windowed.submit(again);
    windowed.settle(200);
    let again_prefills = windowed.batches_of_function(again, "prefill");
    assert_eq!(again_prefills.len(), 1);
    assert_eq!(
        again_prefills[0].columns.rows.cache_positions,
        [36, 37, 38, 39]
    );
}

/// The batches `harness`'s workers launched on group `group`, in launch order: a stamp names
/// the last of them by its position from 1.
fn launched(harness: &Harness, group: GroupId) -> Vec<ScheduleOutput> {
    let batches = harness.batches().into_iter();
    batches.filter(|batch| batch.group == group).collect()
}

/// A sliding window gives up its blocks behind the window as the request runs, and never one a
/// later call reads: while the request runs, `Release`s of the window's class name blocks that lie
/// entirely before the window of every row launched after the workers stamped them
/// (`[position + 1 - window, position]`), following each other from the table's first block, and
/// the full-attention class gives up nothing before the request's last batch.
#[test]
fn a_sliding_window_gives_up_its_blocks_behind_the_window_and_never_one_a_later_call_reads() {
    let mut harness = Deployment::tokens().cache(&HYBRID).build();
    let id = harness.submit(token(1, 6, 30));
    harness.settle(200);
    assert_eq!(harness.tokens(id).len(), 30);
    let owner = harness.owner(id, A).unwrap();

    let releases: Vec<(u8, u32, u32, u64)> = harness
        .taken()
        .into_iter()
        .filter_map(|request| match request {
            Request::Release {
                owner: of,
                class,
                at,
                count,
                after,
            } if of == owner => Some((class, at, count, after.first()?.1)),
            _ => None,
        })
        .collect();
    // A release stamped with the request's last batch gives up what the request held at its end.
    let batches = launched(&harness, A);
    let last = batches.len() as u64;
    let running: Vec<(u8, u32, u32, u64)> = releases
        .into_iter()
        .filter(|(.., stamp)| *stamp < last)
        .collect();
    assert!(
        !running.is_empty(),
        "the window gave nothing up while it ran"
    );
    let mut next = 0;
    for (class, at, count, stamp) in running {
        assert_eq!(class, 1, "full attention keeps every block");
        assert_eq!(at, next, "each release continues the last");
        next = at + count;
        let later = batches.iter().skip(usize::try_from(stamp).unwrap());
        for batch in later {
            for position in &batch.columns.rows.cache_positions {
                let window_start = (*position + 1 - 8).max(0) as u32;
                assert!(
                    next * BLOCK <= window_start,
                    "blocks to {next} given up before batch {} read position {position}",
                    batch.id.0
                );
            }
        }
    }
}

/// A model with a recurrent state holds, beside its appended blocks, the state's live page, the
/// checkpoint its last commit took and the checkpoints its steps in flight write: a commit that
/// snapshots gives up the checkpoints the request took before, which stay in the cache as blocks no
/// request holds. A prompt whose blocks fit the arena is therefore admitted and computed in chunks
/// whatever its length, though its chunks' checkpoints together outnumber the arena's spare units,
/// and a later request that shares it continues from the checkpoint where the shared prefix ends.
#[test]
fn a_long_prompt_of_a_recurrent_model_runs_holding_one_checkpoint_and_its_prefix_is_reused() {
    let recurrent = [
        (ContextPolicy::append(), BLOCK),
        (ContextPolicy::overwrite(), BLOCK),
    ];
    // A prompt of 32 blocks, computed in eight chunks of four blocks, in an arena of 40 units:
    // its 33 blocks with the live page, one held checkpoint and those of the two steps in
    // flight fit; a checkpoint held for every chunk (41 units) or for every block (66) do not.
    let mut harness = Deployment::tokens()
        .cache(&recurrent)
        .kv_units(40)
        .chunk(4 * BLOCK)
        .build();
    let long = harness.submit(token(1, 32 * BLOCK, 2));
    harness.settle(400);
    assert!(
        harness.finished_with(long, FinishReason::MaxTokens),
        "{:?}",
        harness.events(long)
    );
    // Seven chunks of four blocks through 28 * BLOCK, then 28..31 * BLOCK (publishing the
    // checkpoint at the prompt's deepest reusable boundary 31 * BLOCK) and 31..32 * BLOCK
    // (publishing checkpoint 32 * BLOCK for longer continuations).
    assert_eq!(harness.batches_of_function(long, "prefill").len(), 9);

    // An identical 32-block prompt restores the checkpoint at 31 * BLOCK (column 31) and computes
    // only the final block in one step.
    let mut repeat = token(2, 32 * BLOCK, 2);
    repeat.prompt_token_ids = prompt(1, 32 * BLOCK);
    let repeat = harness.submit(repeat);
    harness.settle(400);
    assert!(
        harness.finished_with(repeat, FinishReason::MaxTokens),
        "{:?}",
        harness.events(repeat)
    );
    let repeat_prefills = harness.batches_of_function(repeat, "prefill");
    assert_eq!(repeat_prefills.len(), 1);
    let repeat_slot = repeat_prefills[0].columns.rows.calls[0].slot;
    let last_start = i32::try_from(31 * BLOCK).unwrap();
    assert_eq!(
        repeat_prefills[0].columns.rows.cache_positions,
        (last_start..last_start + i32::try_from(BLOCK).unwrap()).collect::<Vec<i32>>()
    );
    assert_eq!(
        repeat_prefills[0].columns.state_copies,
        [StateCopy {
            slot: repeat_slot,
            position: 31,
        }]
    );

    // A request whose prompt continues the long one by a block restores the checkpoint the long
    // prompt's final step took, after 32 blocks (the state table's column 32), and computes only
    // the block past it.
    let again = harness.submit(sharing(3, 1, 33 * BLOCK, 2));
    harness.settle(400);
    assert!(
        harness.finished_with(again, FinishReason::MaxTokens),
        "{:?}",
        harness.events(again)
    );
    let prefill = harness.batches_of_function(again, "prefill").remove(0);
    let slot = prefill.columns.rows.calls[0].slot;
    let first = i32::try_from(32 * BLOCK).unwrap();
    assert_eq!(
        prefill.columns.rows.cache_positions,
        (first..first + i32::try_from(BLOCK).unwrap()).collect::<Vec<i32>>()
    );
    assert_eq!(
        prefill.columns.state_copies,
        [StateCopy { slot, position: 32 }]
    );
}

/// The commits of `owner` the buffer pool took, per class, each class's keys by position.
fn commits(harness: &Harness, owner: OwnerId) -> HashMap<u8, Vec<(u32, Key)>> {
    let mut commits: HashMap<u8, Vec<(u32, Key)>> = HashMap::new();
    for request in harness.taken() {
        if let Request::Commit {
            owner: of,
            class,
            at,
            key,
            ..
        } = request
            && of == owner
        {
            commits.entry(class).or_default().push((at, key));
        }
    }
    commits
}

/// The keys of class `class` among `commits`, by position.
fn keys_of(commits: &HashMap<u8, Vec<(u32, Key)>>, class: u8) -> Vec<Key> {
    let keys = commits.get(&class).into_iter().flatten();
    keys.map(|(_, key)| *key).collect()
}

/// Every key a `Store` to the host tier the buffer pool took named, in order.
fn host_stores(harness: &Harness) -> Vec<Key> {
    let stores = harness
        .taken()
        .into_iter()
        .flat_map(|request| match request {
            Request::Store {
                keys,
                tier: Medium::Host,
                ..
            } => keys,
            _ => Vec::new(),
        });
    stores.collect()
}

/// The keys the host tier holds a copy of: those of a `Store` answered `Stored`, at once or
/// once the `Finish` of its copy (which names the `Store` by its number) was.
fn on_the_host(harness: &Harness) -> Vec<Key> {
    let stores: HashMap<u64, Vec<Key>> = harness
        .pool
        .requests()
        .iter()
        .filter_map(|(_, number, request)| match request {
            Request::Store { keys, .. } => Some((number.0, keys.clone())),
            _ => None,
        })
        .collect();
    let stored = harness
        .responses()
        .into_iter()
        .flat_map(|response| match response {
            (Request::Store { .. }, Completion::Stored { keys }) => keys,
            (Request::Finish { copy, .. }, Completion::Stored { .. }) => {
                stores.get(&copy.0).cloned().unwrap_or_default()
            }
            _ => Vec::new(),
        });
    stored.collect()
}

/// With a host tier, every committed full-attention block is stored to the host, and a sliding
/// window's block only when it lies in the window before an aligned boundary: here the last
/// boundary a reissue of the prompt can reuse and the last of the prompt, both 20 tokens, so the
/// window's blocks 3 and 4, and not block 5, which the request still holds in its window; no block
/// is offered twice, and every block offered reaches the host.
#[test]
fn full_attention_blocks_are_stored_and_windows_only_before_aligned_boundaries_each_once() {
    let mut harness = Deployment::tokens().cache(&HYBRID).host(64).build();
    let id = harness.submit(token(1, 21, 20));
    harness.run_until(40, |harness| harness.tokens(id).len() >= 6);
    let (pause, _paused) = crossbeam_channel::bounded(1);
    harness.apply(Message::Pause(pause));
    harness.run(10);
    let cached = commits(&harness, harness.owner(id, A).unwrap());

    let stored = host_stores(&harness);
    let full = keys_of(&cached, 0);
    assert!(full.len() >= 6, "at least 24 tokens fill blocks");
    assert!(full.iter().all(|key| stored.contains(key)));
    // A window publishes the blocks it still reads as they fill: blocks 3 and 4 of the prompt's
    // commit, block 5 of a decode's.
    let window = |at: u32| {
        cached[&1]
            .iter()
            .find(|(position, _)| *position == at)
            .map(|(_, key)| *key)
            .expect("the window's block is published")
    };
    assert!(stored.contains(&window(3)) && stored.contains(&window(4)));
    assert!(!stored.contains(&window(5)), "past the aligned boundaries");

    harness.apply(Message::Resume);
    harness.run_until(100, |harness| harness.terminal(id).is_some());
    harness.settle(100);
    let stored = host_stores(&harness);
    let mut unique = stored.clone();
    unique.sort_unstable_by_key(|key| key.0);
    unique.dedup();
    assert_eq!(unique.len(), stored.len(), "each block is offered once");
    let held = on_the_host(&harness);
    assert!(
        stored.iter().all(|key| held.contains(key)),
        "every block offered reaches the host"
    );
}

/// Before a region gives memory back (`Message::Demote`), every cached block the write policy
/// has not stored is stored to the host tier, and the reply, the blocks it stored, waits for
/// those stores; a deployment without a host tier demotes nothing.
#[test]
fn a_demotion_stores_the_cached_blocks_the_host_lacks_before_it_replies() {
    let mut harness = Deployment::tokens().cache(&HYBRID).host(64).build();
    let id = harness.submit(token(1, 21, 2));
    harness.settle(100);
    assert!(harness.terminal(id).is_some());
    let cached = commits(&harness, harness.owner(id, A).unwrap());
    let before = host_stores(&harness);
    // The window's blocks past the aligned boundary were not offered by the write policy.
    let window = keys_of(&cached, 1);
    let unstored: Vec<Key> = window
        .iter()
        .filter(|key| !before.contains(key))
        .copied()
        .collect();
    assert!(!unstored.is_empty(), "{window:?} {before:?}");

    let kv = harness.region("kv-0");
    let (reply, replied) = crossbeam_channel::bounded(1);
    harness.apply(Message::Demote(kv, 0, reply));
    let mut demoted = None;
    for _ in 0..50 {
        harness.step();
        demoted = replied.try_recv().ok();
        if demoted.is_some() {
            break;
        }
    }
    let held = on_the_host(&harness);
    assert!(unstored.iter().all(|key| held.contains(key)), "{held:?}");
    assert_eq!(demoted, Some(u32::try_from(unstored.len()).unwrap()));

    let mut plain = Deployment::tokens().build();
    plain.submit(token(1, 13, 2));
    plain.settle(100);
    let kv = plain.region("kv-0");
    let (reply, replied) = crossbeam_channel::bounded(1);
    plain.apply(Message::Demote(kv, 0, reply));
    plain.step();
    assert_eq!(replied.try_recv().ok(), Some(0));
}

/// A block the machine reclaims while its host-tier store still copies it gives its device pages
/// back once the store ended: every prompt of a run of prompts that each push the last one's blocks
/// out of a device of 32 blocks is computed, none refused for room the stored blocks kept, and the
/// first prompt is found on the host.
#[test]
fn a_block_reclaimed_while_it_is_stored_gives_its_pages_back_once_stored() {
    let mut harness = filled(32, 60, 6);
    let reader = harness.submit(sharing(2, 1, 13, 2));
    harness.run_until(400, |harness| harness.terminal(reader).is_some());
    assert!(harness.finished_with(reader, FinishReason::MaxTokens));
    assert_eq!(hits(&mut harness), (12, 12));
}

/// What the workers observed while they ran a batch reaches the reports from every batch, a batch
/// that carries copies alone included: a request of one output token ends with the step that fills
/// its blocks, so the copies its host-tier stores need run on a batch of their own, whose
/// copy-stream time is reported beside the time of the batches that computed.
#[test]
fn the_copy_stream_time_of_a_batch_of_copies_alone_is_reported() {
    let mut harness = Deployment::tokens().host(64).build();
    harness.observe_copies(1);
    let id = harness.submit(token(1, 13, 1));
    harness.run_until(100, |harness| harness.terminal(id).is_some());
    let keys = keys_of(&commits(&harness, harness.owner(id, A).unwrap()), 0);
    harness.run_until(100, |harness| {
        let held = on_the_host(harness);
        keys.iter().all(|key| held.contains(key))
    });
    harness.settle(20);
    harness.next_report();

    let batches = harness.batches();
    assert!(
        batches.iter().any(|batch| batch.requests.is_empty()),
        "the stores' copies ran on a batch of their own"
    );
    let copy = StreamTime {
        stream: "copy".to_owned(),
        state: "busy".to_owned(),
    };
    let reported: u64 = harness
        .reports()
        .iter()
        .filter_map(|report| report.worker_forward_stats.as_ref())
        .filter_map(|stats| stats.stream_us.get(&copy))
        .sum();
    // Each batch's workers observed one microsecond.
    assert_eq!(reported, batches.len() as u64);
}

/// A host-tier load the device has no room for waits for the room the group's relief frees, and
/// loads every block the host holds: a prompt stored on the host, whose device fills with other
/// prompts' cached blocks, is found as deep as the host holds it and computed from there.
#[test]
fn a_host_load_short_of_room_loads_every_block_once_room_returns() {
    let mut harness = filled(24, 40, 10);
    let reader = harness.submit(sharing(2, 1, 13, 2));
    harness.run_until(400, |harness| harness.terminal(reader).is_some());
    assert!(harness.finished_with(reader, FinishReason::MaxTokens));
    assert_eq!(first_written(&harness, reader), Some(12));
    assert_eq!(hits(&mut harness), (12, 12));
}

/// Requests whose host hits together take more units than the device has all end, each reading its
/// prefix from the host once. A request waiting for its loads holds the pages placed for them:
/// loads started side by side into room for one of them would each hold part of it and wait for the
/// rest for ever, and a load that made a request already running on its loaded blocks give way
/// would have that request load them again. A load starts once the room its group's running and
/// loading requests leave holds its request's record, and a load short of room gives way to its
/// group's shortage in the schedule's order, as a running request does.
///
/// Four prompts of 31 full blocks each leave their blocks on the host and none on the device,
/// then each is asked again with a tail of three more blocks, all four at once: the device's 64
/// units hold one such request and not two.
#[test]
fn host_hits_beyond_what_the_device_has_free_are_loaded_in_turn_and_all_end() {
    host_hits_beyond_the_device(64, 31, 12);
}

/// As [`host_hits_beyond_what_the_device_has_free_are_loaded_in_turn_and_all_end`], at the size
/// of a GPU deployment's arena: four requests each find 255 blocks on the host, and the
/// device's 512 units hold one such request with its tail and not two.
#[test]
fn host_hits_of_requests_each_beyond_half_the_device_are_loaded_in_turn_and_all_end() {
    host_hits_beyond_the_device(512, 255, 40);
}

/// Four prompts of `blocks` full blocks each (and two tokens more) are computed one after the
/// other on a device of `units` units with a host tier, which stores every block; a flush
/// evicts their device copies. Then each is asked again with `tail` more tokens, all four at
/// once. Each ends, read its `blocks` blocks from the host and was counted once.
fn host_hits_beyond_the_device(units: u32, blocks: u32, tail: u32) {
    let mut harness = Deployment::tokens()
        .kv_units(units)
        .host(units * 4)
        .batch(8, 32)
        .chunk(32)
        .build();
    let steps = u64::from(blocks) * 16;
    let hit = blocks * BLOCK;
    let tail = prompt(9, tail);
    let asked = |turn: u64, tail: &[u32]| -> Vec<u32> {
        prompt(turn, hit + 2)
            .into_iter()
            .chain(tail.iter().copied())
            .chain([7])
            .collect()
    };
    for turn in 1..=4 {
        let mut request = token(turn, 1, 1);
        request.prompt_token_ids = asked(turn, &[]);
        let id = harness.submit(request);
        harness.run_until(steps, |harness| harness.terminal(id).is_some());
    }
    // Every full block of the four prompts reaches the host; then none is left on the device.
    let stored = 4 * blocks as usize;
    harness.run_until(steps, |harness| on_the_host(harness).len() == stored);
    let (reply, flushed) = crossbeam_channel::bounded(1);
    harness.apply(Message::Flush(reply));
    harness.run_until(10, |_| flushed.try_recv().is_ok());
    harness.settle(50);
    let before = hits(&mut harness);

    let ids: Vec<RequestId> = (1..=4)
        .map(|turn| {
            let mut request = token(10 + turn, 1, 1);
            request.prompt_token_ids = asked(turn, &tail);
            harness.submit(request)
        })
        .collect();
    harness.settle(steps * 8);

    for id in &ids {
        assert!(
            harness.finished_with(*id, FinishReason::MaxTokens),
            "{:?}",
            harness.events(*id)
        );
        assert_eq!(
            first_written(&harness, *id),
            Some(hit as i32),
            "it read {blocks} blocks"
        );
    }
    let (found, host) = hits(&mut harness);
    let read = 4 * u64::from(hit);
    assert_eq!((found - before.0, host - before.1), (read, read));
    let refused = harness.responses().into_iter().any(|(request, response)| {
        matches!(request, Request::Load { .. })
            && matches!(response, Completion::Refused { .. } | Completion::Failed)
    });
    assert!(!refused, "no load was refused");
}

/// A deployment of `kv` device blocks with a host tier where request 1, of a prompt of 13
/// tokens, ran, and then `fills` prompts of `tokens` tokens each, one after the other, whose
/// blocks push older ones out of the device. Every fill is computed to its one token.
fn filled(kv: u32, tokens: u32, fills: u64) -> Harness {
    let mut harness = Deployment::tokens().host(256).kv_units(kv).build();
    let first = harness.submit(token(1, 13, 3));
    harness.run_until(200, |harness| harness.terminal(first).is_some());
    for index in 0..fills {
        let fill = harness.submit(token(100 + index, tokens, 1));
        harness.run_until(400, |harness| harness.terminal(fill).is_some());
        assert!(
            harness.finished_with(fill, FinishReason::MaxTokens),
            "fill {index}: {:?}",
            harness.terminal(fill)
        );
    }
    harness
}

/// A prompt loaded from the host into every appended context counts its tokens once as host hits,
/// not once per context: a deployment of two cache groups whose prompt of 13 tokens the host holds
/// loads its 3 blocks of each group and counts 12 tokens, as many as it counts hits.
#[test]
fn a_host_hit_of_several_contexts_counts_its_tokens_once() {
    let mut harness = Deployment::tokens()
        .cache(&[
            (ContextPolicy::append(), BLOCK),
            (ContextPolicy::append(), BLOCK),
        ])
        .host(64)
        .build();
    let first = harness.submit(token(1, 13, 3));
    harness.settle(100);
    assert_eq!(
        keys_of(&commits(&harness, harness.owner(first, A).unwrap()), 1).len(),
        3
    );
    let (reply, flushed) = crossbeam_channel::bounded(1);
    harness.apply(Message::Flush(reply));
    harness.run_until(10, |_| flushed.try_recv().is_ok());
    harness.run(10);

    let before = hits(&mut harness);
    let reader = harness.submit(sharing(2, 1, 13, 2));
    harness.run_until(200, |harness| harness.terminal(reader).is_some());
    assert!(harness.finished_with(reader, FinishReason::MaxTokens));
    let (hit, host) = hits(&mut harness);
    assert_eq!((hit - before.0, host - before.1), (12, 12));
}

/// The hit counters of every report up to the next one: the tokens of the hits, and those
/// loaded from the host.
fn hits(harness: &mut Harness) -> (u64, u64) {
    harness.next_report();
    let reports = harness.reports();
    let stats = reports.iter().map(|report| &report.prefix_cache_stats);
    stats.fold((0, 0), |(hits, host), stats| {
        (hits + stats.base.hits, host + stats.host_hits)
    })
}

/// The first cache position request `id`'s first prefill or decode wrote.
fn first_written(harness: &Harness, id: RequestId) -> Option<i32> {
    let batches = harness.batches().into_iter();
    let mut calls = batches.filter(|batch| {
        (batch.function == "prefill" || batch.function == "decode") && batch.requests.contains(&id)
    });
    calls
        .next()
        .and_then(|first| row_positions(&first, id).first().copied())
}

/// A deployment with a host tier of 64 units where request 1, of a prompt of 13 tokens,
/// committed its three prompt blocks and stored them on the host, whose device copies a flush
/// then evicted: a request of the same prompt finds them on the host alone. Returns the harness
/// and the blocks' keys.
fn stored_on_the_host() -> (Harness, Vec<Key>) {
    let mut harness = Deployment::tokens().host(64).build();
    let first = harness.submit(token(1, 13, 3));
    harness.settle(100);
    let keys = keys_of(&commits(&harness, harness.owner(first, A).unwrap()), 0);
    assert_eq!(keys.len(), 3);
    let held = on_the_host(&harness);
    assert!(keys.iter().all(|key| held.contains(key)), "{held:?}");
    let (reply, flushed) = crossbeam_channel::bounded(1);
    harness.apply(Message::Flush(reply));
    harness.run_until(10, |_| flushed.try_recv().is_ok());
    harness.settle(50);
    (harness, keys)
}

/// A prefix the device no longer holds and the host does is loaded into the request's own pages at
/// its positions, and the request computes from it; its hit is counted as a hit and a host hit.
#[test]
fn a_host_hit_is_loaded_and_counted_as_a_host_hit() {
    let (mut harness, keys) = stored_on_the_host();
    let skip = harness.taken().len();
    let reader = harness.submit(sharing(2, 1, 13, 2));
    harness.settle(100);

    let owner = harness.owner(reader, A).unwrap();
    let loads: Vec<(u32, Vec<Key>)> = harness
        .taken()
        .into_iter()
        .skip(skip)
        .filter_map(|request| match request {
            Request::Load {
                owner: of,
                at,
                keys,
                ..
            } if of == owner => Some((at, keys)),
            _ => None,
        })
        .collect();
    let expected: Vec<(u32, Vec<Key>)> =
        (0..).zip(&keys).map(|(at, key)| (at, vec![*key])).collect();
    assert_eq!(loads, expected);
    assert_eq!(first_written(&harness, reader), Some(12));
    assert_eq!(harness.tokens(reader).len(), 2);
    assert_eq!(hits(&mut harness), (12, 12));
}

/// A `Load` the pool refuses for its class (the host copy was written by a layout whose encoding
/// describes other tensors) is a miss, not a failure: the request computes the blocks it could not
/// load, from its first position, and runs to its end.
#[test]
fn a_load_refused_for_its_class_is_a_miss_the_request_computes() {
    let (mut harness, _) = stored_on_the_host();
    harness
        .pool
        .refuse(|request| matches!(request, Request::Load { .. }).then_some(Cause::Class));
    let skip = harness.taken().len();
    let reader = harness.submit(sharing(2, 1, 13, 2));
    harness.settle(100);

    let loads = harness.taken().into_iter().skip(skip);
    let loads = loads.filter(|request| matches!(request, Request::Load { .. }));
    assert!(loads.count() > 0, "the request asked for its host hit");
    assert_eq!(first_written(&harness, reader), Some(0));
    assert!(harness.finished_with(reader, FinishReason::MaxTokens));
    assert_eq!(harness.tokens(reader).len(), 2);
    assert_eq!(harness.failure(), None);
}

/// A successor epoch learns the host copies of the blocks it finds cached on the device, not only
/// the device copies: a prompt the first epoch computed and stored on the host is found on the
/// device by the successor's first request, and once the successor's flush evicted the device
/// copies, a request of the same prompt loads it from the host, as deep as before.
#[test]
fn a_successor_finds_on_the_host_the_blocks_it_found_cached_once_they_leave_the_device() {
    let mut first = Deployment::tokens().host(64).build();
    let computed = first.submit(token(1, 13, 3));
    first.settle(100);
    let keys = keys_of(&commits(&first, first.owner(computed, A).unwrap()), 0);
    let held = on_the_host(&first);
    assert!(keys.iter().all(|key| held.contains(key)), "{held:?}");

    let mut successor = first.succeed(Deployment::tokens().host(64));
    let cached = successor.submit(sharing(2, 1, 13, 2));
    successor.run_until(200, |harness| harness.terminal(cached).is_some());
    let found = hits(&mut successor);
    assert_eq!(found, (12, 0));

    let (reply, flushed) = crossbeam_channel::bounded(1);
    successor.apply(Message::Flush(reply));
    successor.run_until(10, |_| flushed.try_recv().is_ok());
    successor.settle(50);
    let reader = successor.submit(sharing(3, 1, 13, 2));
    successor.run_until(200, |harness| harness.terminal(reader).is_some());
    assert!(successor.finished_with(reader, FinishReason::MaxTokens));
    // The counters sum every report: the reader's are what they grew by.
    let (hit, host) = hits(&mut successor);
    assert_eq!((hit - found.0, host - found.1), (12, 12));
}

/// A block belongs to the weights that computed it: a successor epoch of other weights, sharing
/// the regions of the first, finds none of the first epoch's blocks of a prompt, on the device
/// or on the host, and computes the prompt from its first position; once its flush evicted the
/// device copies, a request of the same prompt loads from the host the blocks the successor
/// computed itself.
#[test]
fn a_successor_of_other_weights_finds_none_of_the_blocks_of_the_first_weights() {
    let mut first = Deployment::tokens().host(64).build();
    let computed = first.submit(token(1, 13, 3));
    first.settle(100);
    let keys = keys_of(&commits(&first, first.owner(computed, A).unwrap()), 0);
    let held = on_the_host(&first);
    assert!(keys.iter().all(|key| held.contains(key)), "{held:?}");

    let mut successor = first.succeed(Deployment::tokens().host(64).weights("other-weights"));
    let cached = successor.submit(sharing(2, 1, 13, 2));
    successor.run_until(200, |harness| harness.terminal(cached).is_some());
    assert!(successor.finished_with(cached, FinishReason::MaxTokens));
    assert_eq!(first_written(&successor, cached), Some(0));
    assert_eq!(hits(&mut successor), (0, 0));

    let (reply, flushed) = crossbeam_channel::bounded(1);
    successor.apply(Message::Flush(reply));
    successor.run_until(10, |_| flushed.try_recv().is_ok());
    successor.settle(50);
    let reader = successor.submit(sharing(3, 1, 13, 2));
    successor.run_until(200, |harness| harness.terminal(reader).is_some());
    assert!(successor.finished_with(reader, FinishReason::MaxTokens));
    assert_eq!(first_written(&successor, reader), Some(12));
    assert_eq!(hits(&mut successor), (12, 12));
}

/// A map of blocks another session evicted since this scheduler learned them is a miss, not an
/// error: an epoch that computed and stored a prompt is rolled back to after the epoch beside it,
/// sharing its regions, evicted the prompt's device copies; its next request of the prompt, which
/// it maps from what it knew, is admitted again without them, loads the prompt from the host and
/// runs to its end.
#[test]
fn a_map_of_blocks_another_session_evicted_loads_them_from_the_host_instead() {
    rolled_back_reader_loads_from_the_host(|| Deployment::tokens().host(64));
}

/// A map of several runs (one per cache group) whose every run another session evicted is one
/// miss: the request waits for every run's answer and is admitted again once, without any of
/// the vanished blocks, rather than ending at the second short run.
#[test]
fn a_map_of_several_runs_another_session_evicted_is_one_miss() {
    rolled_back_reader_loads_from_the_host(|| {
        Deployment::tokens()
            .cache(&[
                (ContextPolicy::append(), BLOCK),
                (ContextPolicy::append(), BLOCK),
            ])
            .host(64)
    });
}

/// The rollback case of [`a_map_of_blocks_another_session_evicted_loads_them_from_the_host_instead`]
/// on deployments `deployment` makes: the serving epoch computes and stores a prompt, the
/// target beside it finds the prompt on the device and evicts it there, and after the rollback
/// the serving epoch's request of the prompt loads it from the host and runs to its end.
fn rolled_back_reader_loads_from_the_host(deployment: impl Fn() -> Deployment) {
    let mut serving = deployment().build();
    let computed = serving.submit(token(1, 13, 3));
    serving.settle(100);
    let keys = keys_of(&commits(&serving, serving.owner(computed, A).unwrap()), 0);
    let held = on_the_host(&serving);
    assert!(keys.iter().all(|key| held.contains(key)), "{held:?}");

    // The target finds the prompt on the device, then evicts it there.
    let mut target = serving.beside(deployment());
    let reader = target.submit(sharing(2, 1, 13, 2));
    target.run_until(200, |harness| harness.terminal(reader).is_some());
    // Once the reader ended and gave its blocks back, the flush evicts them; its evictions
    // reach the pool with the steps after it.
    target.settle(50);
    let (reply, flushed) = crossbeam_channel::bounded(1);
    target.apply(Message::Flush(reply));
    target.run_until(10, |_| flushed.try_recv().is_ok());
    target.run(10);

    let mut serving = target.roll_back();
    let before = hits(&mut serving);
    let again = serving.submit(sharing(3, 1, 13, 2));
    serving.run_until(200, |harness| harness.terminal(again).is_some());
    assert!(
        serving.finished_with(again, FinishReason::MaxTokens),
        "{:?}",
        serving.terminal(again)
    );
    assert_eq!(first_written(&serving, again), Some(12));
    let (hit, host) = hits(&mut serving);
    assert_eq!((hit - before.0, host - before.1), (12, 12));
}

/// A request whose commit finds its block already published, under a key whose device copy another
/// session evicted since, keeps its own copy: the serving epoch's first request computed a prompt
/// and the block its tokens fill past it; after the target beside it evicted every block and the
/// deployment rolled back, a request of the same prompt that samples the same tokens loads the
/// prompt from the host, computes that block again and commits it, and runs to its end with those
/// tokens.
#[test]
fn a_commit_onto_a_block_another_session_evicted_keeps_the_request_s_own_copy() {
    let mut serving = Deployment::tokens().host(64).build();
    let computed = serving.submit(token(1, 13, 4));
    serving.settle(100);
    let generated = serving.tokens(computed);
    let keys = keys_of(&commits(&serving, serving.owner(computed, A).unwrap()), 0);
    assert_eq!(
        keys.len(),
        4,
        "the prompt's three blocks and the one its tokens fill"
    );
    // Its stores to the host end before it is parked, as a drain waits for them.
    serving.run_until(50, |harness| {
        keys.iter().all(|key| on_the_host(harness).contains(key))
    });
    serving.run(10);

    let mut target = serving.beside(Deployment::tokens().host(64));
    let reader = target.submit(sharing(2, 1, 13, 2));
    target.run_until(200, |harness| harness.terminal(reader).is_some());
    // The reader gives its blocks back with the steps after its end.
    target.run(30);
    let (reply, flushed) = crossbeam_channel::bounded(1);
    target.apply(Message::Flush(reply));
    target.run_until(10, |_| flushed.try_recv().is_ok());
    target.run(10);

    let mut serving = target.roll_back();
    let again = serving.submit(sharing(3, 1, 13, 8));
    serving.sample(again, &generated);
    serving.run_until(200, |harness| harness.terminal(again).is_some());
    assert!(
        serving.finished_with(again, FinishReason::MaxTokens),
        "{:?}",
        serving.terminal(again)
    );
    assert_eq!(serving.tokens(again)[..4], generated[..]);
}

/// After a rollback, a request whose prompt the target computed reads none of the target's
/// cached blocks past the serving epoch's own units: those units lie in the target's segments,
/// which the serving epoch's ranks never mapped. The serving epoch computed a prompt of its own
/// whose blocks fill its low units, and drained; the target beside it, grown into units 16 to 63,
/// computed another prompt, whose blocks follow them past unit 16. After the rollback, a request
/// of the target's prompt is pinned only pages within the epoch's 16 units, computes the rest,
/// and runs to its end.
#[test]
fn a_request_of_the_target_s_prompt_reads_no_block_past_the_rolled_back_epoch_s_units() {
    let mut serving = Deployment::tokens().kv_units(16).kv_limit(64).build();
    serving.submit(token(1, 40, 1));
    serving.settle(100);
    let replied = serving.drain(serving.now() + Duration::from_secs(60));
    serving.run_until(50, |_| replied.try_recv().is_ok());

    let mut target = serving.beside(Deployment::tokens().kv_units(64));
    target.grant("kv-0", 1, 16, 48);
    assert_eq!(target.resize("kv-0", 64), 64);
    let computed = target.submit(sharing(2, 7, 40, 1));
    target.run_until(200, |harness| harness.terminal(computed).is_some());
    target.settle(50);
    let before = target.responses().len();

    let mut serving = target.roll_back();
    serving.apply(Message::Resume);
    let again = serving.submit(sharing(3, 7, 40, 4));
    serving.run_until(400, |harness| harness.terminal(again).is_some());
    assert!(
        serving.finished_with(again, FinishReason::MaxTokens),
        "{:?}",
        serving.terminal(again)
    );
    assert_eq!(serving.tokens(again).len(), 4);

    let own = 16 * crate::harness::KV_UNIT;
    let pinned: Vec<storage::runtime::Page> = serving
        .responses()
        .into_iter()
        .skip(before)
        .filter_map(|response| match response {
            (Request::Pin { .. }, Completion::Pinned { blocks, .. }) => Some(blocks),
            _ => None,
        })
        .flatten()
        .flatten()
        .collect();
    assert!(
        pinned.iter().all(|page| page.offset + page.bytes <= own),
        "a pin names a page past the epoch's units: {pinned:?}"
    );
}

/// The pins of `owner` the buffer pool answered with fewer blocks than they named.
fn short_pins(harness: &Harness, owner: OwnerId) -> usize {
    let pins = harness.responses().into_iter().filter(|response| {
        matches!(
            response,
            (Request::Pin { owner: of, keys, .. }, Completion::Pinned { blocks, .. })
                if *of == owner && blocks.len() < keys.len()
        )
    });
    pins.count()
}

/// The serving epoch drains as an update's switch does, and the target beside it evicts every
/// block of the shared regions; after the rollback the serving epoch serves again (`Resume`).
/// Returns it.
fn rolled_back_after_eviction(serving: Harness, deployment: impl Fn() -> Deployment) -> Harness {
    let mut serving = serving;
    let replied = serving.drain(serving.now() + Duration::from_secs(60));
    serving.run_until(50, |_| replied.try_recv().is_ok());

    let mut target = serving.beside(deployment());
    let reader = target.submit(sharing(2, 1, 13, 2));
    target.run_until(200, |harness| harness.terminal(reader).is_some());
    target.settle(50);
    let (reply, flushed) = crossbeam_channel::bounded(1);
    target.apply(Message::Flush(reply));
    target.run_until(10, |_| flushed.try_recv().is_ok());
    target.run(10);

    let mut serving = target.roll_back();
    serving.apply(Message::Resume);
    serving
}

/// A scheduler that serves again after a drain learns the pool's catalogue again before it admits
/// anything, and forgets the blocks another session evicted while it was parked: after the rollback
/// a request of the prompt the serving epoch computed asks for no block the pool no longer holds,
/// computes the prompt and runs to its end.
#[test]
fn a_scheduler_serving_again_after_a_drain_forgets_the_blocks_the_pool_no_longer_holds() {
    let mut serving = Deployment::tokens().build();
    let computed = serving.submit(token(1, 13, 3));
    serving.settle(100);
    assert_eq!(
        keys_of(&commits(&serving, serving.owner(computed, A).unwrap()), 0).len(),
        3,
        "the prompt's three blocks are published"
    );

    let mut serving = rolled_back_after_eviction(serving, Deployment::tokens);
    let listed = serving.taken().len();
    let again = serving.submit(sharing(3, 1, 13, 2));
    serving.run_until(200, |harness| harness.terminal(again).is_some());
    assert!(
        serving.finished_with(again, FinishReason::MaxTokens),
        "{:?}",
        serving.terminal(again)
    );
    let asked = serving.taken().split_off(listed);
    assert!(
        asked.iter().any(|request| matches!(request, Request::List)),
        "the arrival after the rollback lists the pool's catalogue"
    );
    let owner = serving.owner(again, A).unwrap();
    assert_eq!(short_pins(&serving, owner), 0);
    assert_eq!(first_written(&serving, again), Some(0));
}

/// A commit of a block whose key the machine knows, while the pool no longer holds that key
/// (another session evicted it since), publishes the request's own copy under the key: the serving
/// epoch's request computed a prompt and the block its tokens fill, and the target beside it
/// evicted the whole record; after the rollback, with no drain between that would list the
/// catalogue again, a request of the same prompt that samples the same tokens computes that block
/// again and commits it, and runs to its end; its commit is answered `Committed`, and a later
/// request of its record finds that block on the device.
#[test]
fn a_commit_of_a_block_the_pool_no_longer_holds_publishes_the_request_s_own_copy() {
    let mut serving = Deployment::tokens().build();
    let computed = serving.submit(token(1, 13, 4));
    serving.settle(100);
    let generated = serving.tokens(computed);
    let keys = keys_of(&commits(&serving, serving.owner(computed, A).unwrap()), 0);
    assert_eq!(
        keys.len(),
        4,
        "the prompt's three blocks and the one its tokens fill"
    );

    // The target maps the whole record, the block past the prompt included, and evicts it.
    let mut record: Vec<u32> = crate::harness::prompt(1, 13);
    record.extend_from_slice(&generated);
    let mut target = serving.beside(Deployment::tokens());
    let reader = target.submit(GenerationRequest {
        prompt_token_ids: record.clone(),
        ..token(2, 17, 1)
    });
    target.run_until(200, |harness| harness.terminal(reader).is_some());
    target.settle(50);
    let (reply, flushed) = crossbeam_channel::bounded(1);
    target.apply(Message::Flush(reply));
    target.run_until(10, |_| flushed.try_recv().is_ok());
    target.run(10);

    let mut serving = target.roll_back();
    let again = serving.submit(sharing(3, 1, 13, 8));
    serving.sample(again, &generated);
    serving.run_until(200, |harness| harness.terminal(again).is_some());
    assert!(
        serving.finished_with(again, FinishReason::MaxTokens),
        "{:?}",
        serving.terminal(again)
    );
    let owner = serving.owner(again, A).unwrap();
    let republished = serving.responses().into_iter().any(|response| {
        matches!(
            response,
            (Request::Commit { owner: of, key, .. }, Completion::Committed) if of == owner && key == keys[3]
        )
    });
    assert!(
        republished,
        "the block past the prompt is committed under its key again"
    );
    serving.settle(50);

    // A request whose prompt is that record maps its four blocks, the last the one republished.
    let before = hits(&mut serving);
    let reader = serving.submit(GenerationRequest {
        prompt_token_ids: record,
        ..token(4, 17, 1)
    });
    serving.run_until(200, |harness| harness.terminal(reader).is_some());
    let (hit, _) = hits(&mut serving);
    assert_eq!(hit - before.0, 16, "{}", serving.summary());
}

/// A block the host tier's load put in a waiting request's pages, which its admission's map does
/// not reach, is a position the request computes: the blocks of the prefix before it left the
/// device while the load waited, so the prefix ends short of it. The request writes only pages it
/// holds writable (A4, checked at each step) and ends with its tokens.
///
/// Request 1's prompt of three full blocks reaches the host, and a flush evicts its device
/// copies; request 3, of its first two blocks, loads those two back to the device, where they
/// stay cached once it ends. Request 2, of request 1's prompt again, finds those two on the
/// device and loads the third from the host; while that load waits, a flush evicts the two.
#[test]
fn a_loaded_block_past_where_the_prefix_ends_is_given_back_before_it_is_computed() {
    let mut harness = Deployment::tokens().host(256).build();
    let first = harness.submit(token(1, 14, 1));
    harness.run_until(200, |harness| harness.terminal(first).is_some());
    harness.run_until(200, |harness| on_the_host(harness).len() == 3);
    flush(&mut harness);

    let prefix = harness.submit(sharing(3, 1, 9, 1));
    harness.run_until(200, |harness| harness.terminal(prefix).is_some());
    harness.settle(50);

    // The third block's load waits while the two before it leave the device.
    harness
        .pool
        .withhold(|request, _| matches!(request, Request::Load { .. }));
    let reader = harness.submit(sharing(2, 1, 14, 2));
    harness.run_until(50, |harness| harness.pool.withheld() > 0);
    flush(&mut harness);
    harness.pool.release();
    harness.run_until(400, |harness| harness.terminal(reader).is_some());

    assert!(
        harness.finished_with(reader, FinishReason::MaxTokens),
        "{:?}",
        harness.events(reader)
    );
    let loads = harness
        .taken()
        .into_iter()
        .filter(|request| matches!(request, Request::Load { at: 2, .. }))
        .count();
    assert!(loads > 0, "the third block was loaded from the host");
    assert_eq!(
        first_written(&harness, reader),
        Some(0),
        "the prefix ended short"
    );
}

/// Host-tier stores for a long prompt are batched into `copy_budget`-sized waves instead of
/// submitting one `Request::Store` and one empty carrier batch per block: all committed blocks
/// reach the host tier, waves respect `copy_budget`, and active decoding is not flooded with
/// empty carrier batches.
#[test]
fn host_stores_batch_within_copy_budget_without_carrier_storm() {
    let mut harness = Deployment::tokens().host(256).kv_units(256).build();
    // Cap each wave to 3 blocks so a 12-block prompt must be stored in multiple paced waves.
    harness.tune(|tuning| tuning.copy_budget = Some(3 * crate::harness::KV_UNIT));

    let id = harness.submit(token(1, 12 * BLOCK + 1, 8));
    harness.run_until(400, |harness| harness.terminal(id).is_some());
    assert!(harness.finished_with(id, FinishReason::MaxTokens));

    let committed = keys_of(&commits(&harness, harness.owner(id, A).unwrap()), 0);
    assert!(committed.len() >= 12, "expected at least 12 full blocks");
    harness.run_until(200, |harness| {
        let held = on_the_host(harness);
        committed.iter().all(|key| held.contains(key))
    });
    harness.settle(50);

    let store_requests: Vec<Vec<Key>> = harness
        .taken()
        .into_iter()
        .filter_map(|request| match request {
            Request::Store {
                keys,
                tier: Medium::Host,
                ..
            } => Some(keys),
            _ => None,
        })
        .collect();
    assert!(
        store_requests.iter().any(|keys| keys.len() > 1),
        "expected batched Request::Store waves, got {store_requests:?}"
    );
    assert!(
        store_requests.iter().all(|keys| keys.len() <= 3),
        "each Request::Store wave must stay within copy_budget (3 blocks), got {:?}",
        store_requests.iter().map(Vec::len).collect::<Vec<_>>()
    );
    assert!(
        store_requests.len() < committed.len(),
        "expected fewer Request::Store submissions ({}) than blocks ({})",
        store_requests.len(),
        committed.len()
    );
    let given_up = harness
        .taken()
        .into_iter()
        .filter(|request| matches!(request, Request::Finish { ok: false, .. }))
        .count();
    assert_eq!(given_up, 0, "no host-tier store copy should time out");
    let held = on_the_host(&harness);
    assert!(
        committed.iter().all(|key| held.contains(key)),
        "every committed block must reach the host tier"
    );
}

/// Sends `Flush` and steps until it is replied to.
fn flush(harness: &mut Harness) {
    let (reply, flushed) = crossbeam_channel::bounded(1);
    harness.apply(Message::Flush(reply));
    harness.run_until(10, |_| flushed.try_recv().is_ok());
}
