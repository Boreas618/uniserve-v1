//! Memory decisions (SD §8.1): what each request's contexts ask of the buffer pool as it runs
//! (SD §4.4).
//!
//! A full-attention context holds every block before its request's end, so a prompt longer than
//! its arena is refused its pages; a sliding window gives up the blocks behind its window as its
//! request runs (`Release`), never one a later row reads, so that a prompt longer than the arena
//! is computed in chunks within it.

use engine::batch::Batch;
use engine::batch::cache::ContextPolicy;
use proto::request::FinishReason;
use storage::runtime::{GroupId, Request};

use crate::harness::{A, BLOCK, Deployment, Harness, token};

/// A sliding window of eight tokens, two blocks.
const WINDOW: ContextPolicy = ContextPolicy::windowed(8);

/// The model of a full-attention cache group (class 0) and a sliding window (class 1).
const HYBRID: [(ContextPolicy, u32); 2] = [(ContextPolicy::append(), BLOCK), (WINDOW, BLOCK)];

/// A prompt whose blocks outnumber the arena's units ends with the pool's refusal of its pages
/// when every block must be held at once (full attention), and is computed in chunks when a
/// sliding window bounds the blocks that must coexist, giving up the blocks behind its window as
/// it goes (SD §4.4 "The blocks a call needs").
#[test]
fn a_prompt_longer_than_the_region_is_computed_in_chunks_when_a_window_bounds_its_blocks() {
    // Ten blocks of prompt in a region of eight units, in chunks of eight tokens.
    let mut full = Deployment::tokens().kv_units(8).chunk(8).build();
    let refused = full.submit(token(1, 40, 2));
    full.settle(50);
    assert!(
        full.finished_with(refused, FinishReason::Error),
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
    assert_eq!(prefills, 5, "five chunks of eight tokens");
    let released = windowed
        .taken()
        .into_iter()
        .any(|request| matches!(request, Request::Release { class: 0, .. }));
    assert!(released, "the blocks behind the window were given up");
}

/// The batches `harness`'s workers launched on group `group`, in launch order: a stamp names
/// the last of them by its position from 1.
fn launched(harness: &Harness, group: GroupId) -> Vec<Batch> {
    let batches = harness.batches().into_iter();
    batches.filter(|batch| batch.group == group).collect()
}

/// A sliding window gives up its blocks behind the window as the request runs, and never one a
/// later call reads: while the request runs, `Release`s of the window's class name blocks that
/// lie entirely before the window of every row launched after the workers stamped them
/// (`[position + 1 - window, position]`), following each other from the table's first block, and
/// the full-attention class gives up nothing before the request's last batch (SD §4.4 "Giving up
/// behind", §7.4).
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

/// A model with a recurrent state holds, beside its appended blocks, the state's live page and,
/// for a request that writes the cache, the checkpoint after each whole block its positions
/// cross, which its commits snapshot. A prompt whose pages with those checkpoints outnumber the
/// arena's units is refused its pages before it computes anything, while a request of the same
/// prompt that writes nothing takes no checkpoint and runs (SD §3.4 "Recurrent-state
/// checkpoints", §4.3 "Writing").
#[test]
fn a_recurrent_state_s_checkpoints_count_toward_the_pages_a_prompt_needs() {
    // Five blocks of prompt and one live page fit ten units; with five checkpoints they do not.
    let recurrent = [
        (ContextPolicy::append(), BLOCK),
        (ContextPolicy::overwrite(), BLOCK),
    ];
    let mut harness = Deployment::tokens().cache(&recurrent).kv_units(10).build();
    let refused = harness.submit(token(1, 5 * BLOCK, 2));
    harness.settle(50);
    assert!(
        harness.finished_with(refused, FinishReason::Error),
        "{:?}",
        harness.events(refused)
    );
    assert!(harness.batches_of(refused).is_empty());

    let mut unwritten = token(2, 5 * BLOCK, 2);
    unwritten.cache.write = false;
    let unwritten = harness.submit(unwritten);
    harness.settle(100);
    assert!(
        harness.finished_with(unwritten, FinishReason::MaxTokens),
        "{:?}",
        harness.events(unwritten)
    );
}
