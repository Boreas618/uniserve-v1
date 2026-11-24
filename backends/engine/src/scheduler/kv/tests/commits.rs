use super::*;
use storage::key::{Digest, encoder_output};

use crate::scheduler::kv::Step;
use crate::scheduler::kv::tables::{commit, fit_chunk, kept_for, restored, run, state_position};
use crate::scheduler::types::{migratable, span};

/// With `kv_events_config` stated, the scheduler records the pages its queue pair commits
/// and learns evicted in its pure in-memory KV event log (zero ZMQ/tokio on the scheduler
/// thread; SGLang wire encoding and ZMTP framing live in the `kv-events` package).
#[test]
fn the_pages_it_commits_and_loses_are_recorded_as_kv_events() {
    use crate::scheduler::kv::KvEventRecord;

    let mut session = serving(&[full(4)], KvCacheConfig::default());
    session.scheduler.tune(|tuning| {
        tuning.kv_events.endpoint = Some("tcp://127.0.0.1:15555".to_owned());
        tuning.kv_events.topic = "kv".to_owned();
        // No page is offloaded, so the cache's requests are the case's own.
        tuning.host_tier = false;
    });
    // The step takes the settings and records the initial clear marker.
    session.scheduler.step();

    // A request of ten tokens fills two pages of four, whose commits are responded to.
    let id = session.request(1, (1..=10).collect());
    let keys = session.row(id).keys[0].clone();
    let request = session.row_mut(id);
    request.status = RequestStatus::Running;
    request.num_computed_tokens = 10;
    request.blocks[0] = Blocks {
        first: 0,
        shared: 0,
        end: 3,
        asked: 3,
    };
    session
        .scheduler
        .commit_filled(id, (&batch("prefill", 0), 0, 0));
    let commits: Vec<runtime::Request> = session
        .stamped()
        .into_iter()
        .map(|mut commit| {
            if let runtime::Request::Commit { after, .. } = &mut commit {
                after.push((A, 1));
            }
            commit
        })
        .collect();
    assert_eq!(commits.len(), 2);
    session.scheduler.stamped(commits);
    session.scheduler.post().unwrap();
    let mut record = Vec::new();
    while session.pool.next_request(&mut record).unwrap() {
        let (number, _) = runtime::Request::decode(&record).unwrap();
        record.clear();
        Completion::Committed.encode(number, &mut record);
        assert!(session.pool.complete(&record).unwrap());
        record.clear();
    }
    session.scheduler.step();

    // The buffer pool lists only the first page: the second left the device.
    session.list(&[(keys[0], 0, DEVICE)]);
    session.scheduler.step();

    let batches = session.scheduler.kv.drain_kv_event_batches();
    assert_eq!(
        batches.len(),
        3,
        "clear, store batch, removal batch: {batches:?}"
    );
    assert_eq!(batches[0], [KvEventRecord::Cleared]);
    assert_eq!(
        batches[1],
        [
            KvEventRecord::Stored {
                key: keys[0],
                parent: None,
                tokens: vec![1, 2, 3, 4],
                block_size: 4,
                isolation: None,
            },
            KvEventRecord::Stored {
                key: keys[1],
                parent: Some(keys[0]),
                tokens: vec![5, 6, 7, 8],
                block_size: 4,
                isolation: None,
            },
        ]
    );
    assert_eq!(batches[2], [KvEventRecord::Removed { key: keys[1] }]);
}

#[test]
fn filled_blocks_are_committed_in_order_and_a_migrating_tail_under_its_tail_key() {
    let mut session = serving(&[full(4)], KvCacheConfig::default());
    let id = session.request(1, (1..=10).collect());
    let keys = session.row(id).keys[0].clone();
    let request = session.row_mut(id);
    request.status = RequestStatus::Running;
    // Its prompt is computed, and its prefill sampled its first token.
    request.num_computed_tokens = 10;
    request.token_ids.push(11);
    request.blocks[0] = Blocks {
        first: 0,
        shared: 0,
        end: 3,
        asked: 3,
    };

    let commit = |at: u32, key: Key, tokens: u16| runtime::Request::Commit {
        owner: OwnerId(1),
        class: 0,
        at,
        key,
        tokens,
        after: Vec::new(),
    };
    session
        .scheduler
        .commit_filled(id, (&batch("prefill", 0), 0, 0));
    assert_eq!(
        session.stamped(),
        [commit(0, keys[0], 4), commit(1, keys[1], 4)]
    );
    assert_eq!(session.row(id).blocks[0].shared, 2);

    // Leaving as migratable, its partial last block is committed under its tail key.
    let tail = session
        .scheduler
        .kv
        .tail_key(session.row(id), (0, 10), &session.scheduler.groups)
        .unwrap();
    session.scheduler.commit_tails(id);
    assert_eq!(session.stamped(), [commit(2, tail, 2)]);

    // A request that does not write commits nothing as it fills.
    let other = session.request(2, (1..=10).collect());
    if let proto::request::Request::Generation(input) = &mut session.row_mut(other).input {
        input.cache.write = false;
    }
    session.row_mut(other).num_computed_tokens = 10;
    session.row_mut(other).blocks[0] = Blocks {
        first: 0,
        shared: 0,
        end: 3,
        asked: 3,
    };
    session
        .scheduler
        .commit_filled(other, (&batch("prefill", 0), 0, 0));
    assert!(session.stamped().is_empty());
}

/// A request that leaves as migratable with a decode in flight commits its tail as its
/// resubmission looks it up: up to the token before the last it was sent, whose entry the
/// decode in flight wrote and which the resubmission computes again (SD §4.4 "The hit").
#[test]
fn a_tail_left_with_a_decode_in_flight_ends_where_its_resubmission_looks_it_up() {
    let mut session = serving(&[full(4)], KvCacheConfig::default());
    let id = session.request(1, (1..=10).collect());
    let request = session.row_mut(id);
    request.status = RequestStatus::Running;
    // Two tokens were sent; the decode that read the second wrote position 11 and its
    // output was dropped as the request left.
    request.token_ids.extend([11, 12]);
    request.num_computed_tokens = 12;
    request.blocks[0] = Blocks {
        first: 0,
        shared: 2,
        end: 4,
        asked: 4,
    };

    let tail = session
        .scheduler
        .kv
        .tail_key(session.row(id), (0, 11), &session.scheduler.groups)
        .unwrap();
    session.scheduler.commit_tails(id);
    let commit = runtime::Request::Commit {
        owner: OwnerId(1),
        class: 0,
        at: 2,
        key: tail,
        tokens: 3,
        after: Vec::new(),
    };
    assert_eq!(session.stamped(), [commit]);
}

/// A request that leaves by a drain sends its `Migratable` only once the commit of its tail
/// completed: the commit reaches the buffer pool after its group's stamp, and the daemon admits
/// the request on the engine that serves next as it reads the terminal, whose lookup finds the
/// tail only once it is committed.
#[test]
fn a_drained_request_leaves_once_its_tail_is_committed() {
    let mut session = serving(&[full(4)], KvCacheConfig::default());
    let (output, outputs) = crossbeam_channel::unbounded();
    session.scheduler.output = output;
    let id = session.request(1, (1..=10).collect());
    let request = session.row_mut(id);
    request.status = RequestStatus::Running;
    request.num_computed_tokens = 10;
    request.token_ids.push(11);
    request.blocks[0] = Blocks {
        first: 0,
        shared: 2,
        end: 3,
        asked: 3,
    };
    let left = |outputs: &crossbeam_channel::Receiver<Output>| {
        outputs
            .try_iter()
            .flat_map(|output| match output {
                Output::Events(events) => events,
                _ => Vec::new(),
            })
            .filter(|(of, event)| *of == id && matches!(event, Event::Migratable { .. }))
            .count()
    };

    session
        .scheduler
        .finish(id, migratable(proto::request::MigrationCause::Drain));
    let [commit @ runtime::Request::Commit { .. }, _] = &session.stamped()[..] else {
        panic!("the tail's `Commit` and the `Detach` are passed to group A");
    };
    assert_eq!(
        left(&outputs),
        0,
        "the request left before its tail was committed"
    );

    // Group A stamps the commit, and the buffer pool commits it.
    let mut commit = commit.clone();
    if let runtime::Request::Commit { after, .. } = &mut commit {
        after.push((A, 1));
    }
    session.scheduler.stamped(vec![commit]);
    session.scheduler.post().unwrap();
    let mut record = Vec::new();
    assert!(session.pool.next_request(&mut record).unwrap());
    let (number, _) = runtime::Request::decode(&record).unwrap();
    record.clear();
    Completion::Committed.encode(number, &mut record);
    assert!(session.pool.complete(&record).unwrap());
    while let Some((number, owner, request, completion)) =
        session.scheduler.next_completion().unwrap()
    {
        session
            .scheduler
            .responded(number, owner, request, completion);
    }
    assert_eq!(left(&outputs), 1);
}

/// A migratable request's tail is committed as it leaves, and its response arrives after the
/// owner's `Detach`: the commit outlives the `Detach` (BP §9, R6), so the response is applied
/// and the write policy stores the block to the host from the group that stamped it.
#[test]
fn a_tail_committed_as_its_request_leaves_is_stored_after_the_detach() {
    let kv = KvCacheConfig {
        host_tier: true,
        ..KvCacheConfig::default()
    };
    let mut session = serving(&[full(4)], kv);
    let id = session.request(1, (1..=10).collect());
    let request = session.row_mut(id);
    request.status = RequestStatus::Running;
    request.num_computed_tokens = 10;
    request.token_ids.push(11);
    request.blocks[0] = Blocks {
        first: 0,
        shared: 2,
        end: 3,
        asked: 3,
    };
    let tail = session
        .scheduler
        .kv
        .tail_key(session.row(id), (0, 10), &session.scheduler.groups)
        .unwrap();

    session.scheduler.commit_tails(id);
    session.scheduler.submit(runtime::Request::Detach {
        owner: OwnerId(1),
        after: Vec::new(),
    });
    let [commit @ runtime::Request::Commit { .. }, _] = &session.stamped()[..] else {
        panic!("the tail's `Commit` and the `Detach` are passed to group A");
    };
    let mut commit = commit.clone();
    if let runtime::Request::Commit { after, .. } = &mut commit {
        after.push((A, 1));
    }
    session.scheduler.stamped(vec![commit]);

    session.scheduler.post().unwrap();
    let mut record = Vec::new();
    assert!(session.pool.next_request(&mut record).unwrap());
    let (number, _) = runtime::Request::decode(&record).unwrap();
    record.clear();
    Completion::Committed.encode(number, &mut record);
    assert!(session.pool.complete(&record).unwrap());
    while let Some((number, owner, request, completion)) =
        session.scheduler.next_completion().unwrap()
    {
        session
            .scheduler
            .responded(number, owner, request, completion);
    }

    let store = runtime::Request::Store {
        group: A,
        keys: vec![tail],
        tier: Medium::Host,
    };
    session.scheduler.post().unwrap();
    record.clear();
    assert!(session.pool.next_request(&mut record).unwrap());
    assert_eq!(runtime::Request::decode(&record).unwrap().1, store);
}

#[test]
fn a_sliding_window_gives_up_what_lies_behind_it() {
    let mut session = serving(&[full(4), window(8, 4)], KvCacheConfig::default());
    let id = session.request(1, (1..=24).collect());
    let request = session.row_mut(id);
    request.num_computed_tokens = 20;
    request.blocks[0] = Blocks {
        first: 0,
        shared: 0,
        end: 6,
        asked: 6,
    };
    request.blocks[1] = Blocks {
        first: 0,
        shared: 1,
        end: 6,
        asked: 6,
    };

    // Later calls read from token 12 on: blocks 0 to 2 go, the full-attention class keeps all.
    session
        .scheduler
        .give_up_behind(id, (&batch("decode", 0), 0, 0));
    assert_eq!(session.stamped(), [release(1, 1, 0, 3)]);
    assert_eq!(
        session.row(id).blocks[1],
        Blocks {
            first: 3,
            shared: 3,
            end: 6,
            asked: 6
        }
    );
    assert_eq!(session.row(id).blocks[0].first, 0);
}

/// A prompt that transfers its KV keeps the recurrent state at its last block boundary and at its
/// end, in two chunks: a chunk that would reach the end past the boundary stops there, and
/// the chunk after it keeps the state at the end, inside a block, in the checkpoint of the
/// block that holds it. A prompt that does not transfer reaches its end in one chunk and
/// keeps the boundary alone.
#[test]
fn a_prompt_that_transfers_keeps_its_last_boundary_and_its_end() {
    let state = (ContextPolicy::overwrite(), 4);
    let mut session = serving(&[full(4), state], KvCacheConfig::default());
    let id = session.request(1, (1..=18).collect());

    // Computed to 8, holding the checkpoint ending at 8 and the one ending at 16 ahead.
    session.row_mut(id).num_computed_tokens = 8;
    session.row_mut(id).blocks[1] = Blocks {
        first: 1,
        shared: 2,
        end: 4,
        asked: 4,
    };
    let chunk =
        |session: &Session| fit_chunk(session.row(id), "prefill", 10, &session.scheduler.groups);
    let kept = |session: &Session| kept_for(session.row(id), true, (16, 18), 4, 4);
    assert_eq!(chunk(&session), 10);
    assert_eq!(kept(&session), None);

    if let proto::request::Request::Generation(input) = &mut session.row_mut(id).input {
        input.transfer = true;
    }
    assert_eq!(chunk(&session), 8);
    assert_eq!(kept(&session), Some(18));
    assert_eq!(state_position(18, 4), 4);
    assert_eq!(state_position(16, 4), 3);
}

/// A handoff's continuation from inside a block holds what its import brought: the full
/// pages, the partial last page and the checkpoint of the state after the lend's tokens as its
/// table's base; with the first call's page it is settled, and its first row restores that
/// checkpoint.
#[test]
fn a_continuation_from_inside_a_block_is_settled_on_its_imported_state() {
    let state = (ContextPolicy::overwrite(), 4);
    let mut session = serving(&[full(4), state], KvCacheConfig::default());
    let id = session.request(1, (1..=18).collect());
    if let proto::request::Request::Generation(input) = &mut session.row_mut(id).input {
        input.lend = Some(proto::request::Lend {
            endpoint: None,
            session: 1,
            owner: 7,
            tokens: 18,
            stored: 0,
        });
    }

    // Pages 0 to 3 committed and page 4 partial, of 18 tokens; the state after 18 tokens in
    // the checkpoint of page 4; the first call's page ahead.
    let request = session.row_mut(id);
    request.num_cached_tokens = 18;
    request.blocks[0] = Blocks {
        first: 0,
        shared: 4,
        end: 6,
        asked: 6,
    };
    request.blocks[1] = Blocks {
        first: 4,
        shared: 4,
        end: 5,
        asked: 5,
    };
    assert!(settled(
        session.row(id),
        &session.scheduler.groups,
        &session.scheduler.budget
    ));
    assert_eq!(restored(session.row(id), 18, 4), Some(4));
    assert_eq!(restored(session.row(id), 17, 4), None);
}

/// A multimodal PD handoff imports the prompt's KV pages and recurrent state checkpoint for both
/// unaligned and block-aligned multimodal prompt lengths, without resetting the hit or leaving
/// out the encoder class slot.
#[test]
fn a_multimodal_handoff_imports_state_and_settles_without_reencoding() {
    use proto::request::{ImageEncoder, ImageEncoderInput, ImageInput};
    use storage::runtime::Lender;
    use evoserve::kv::{Path, Transport};

    let state = (ContextPolicy::overwrite(), 4);
    for (prompt_text_len, image_rows) in [(6usize, 12u32), (4usize, 12u32)] {
        // Total original multimodal prompt length is 18 (unaligned) or 16 (aligned to block 4).
        let lend_tokens = prompt_text_len as u32 + image_rows;
        let mut session = layout(&[full(4), state], KvCacheConfig::default(), 1);
        let id = RequestId(1);
        let mut input = GenerationRequest {
            trace: 0,
            request_id: id,
            prompt_token_ids: (1..=prompt_text_len as u32).collect(),
            multimodal_inputs: Default::default(),
            sampling: Default::default(),
            max_und_tokens: 16,
            priority: 0,
            cache: Default::default(),
            generated_token_ids: vec![99],
            adapter: 0,
            transfer: false,
            lend: Some(proto::request::Lend {
                endpoint: None,
                session: 1,
                owner: 7,
                tokens: lend_tokens,
                stored: 0,
            }),
        };
        input.multimodal_inputs.images.push(ImageInput {
            digest: [5; 32],
            encoded: Vec::new(),
            position: 2,
            num_positions: image_rows,
            encoders: vec![ImageEncoderInput {
                encoder: ImageEncoder::Vision,
                num_cache_tokens: Some(image_rows),
                max_cache_tokens: Some(image_rows),
                height: None,
                width: None,
            }],
        });
        let mut request = Request::new(
            proto::request::Request::Generation(Box::new(input)),
            1,
            Instant::now(),
            WINDOW,
            0,
        );
        assert_eq!(request.num_prompt_tokens, lend_tokens + 1);
        request.groups.insert("prefill".to_owned(), A);
        request.groups.insert("decode".to_owned(), A);
        request.groups.insert("encode_image".to_owned(), A);
        request.attachments.push((A, OwnerId(1), 0, false));
        request.encodings = vec![(Key([5; 32]), None)];
        request.path = Some(Path::Push(Transport::Nixl));
        request.keys = session
            .scheduler
            .kv
            .keys_of(&request, &session.scheduler.groups);
        session.scheduler.owners.insert(OwnerId(1), id);
        session.scheduler.requests.insert(id, request);

        let lender = Lender {
            endpoint: None,
            session: 1,
            owner: OwnerId(7),
        };
        let mut request = session.scheduler.requests.remove(&id).unwrap();
        let asks = {
            let step = Step {
                groups: &session.scheduler.groups,
                config: &session.scheduler.config,
                budget: &session.scheduler.budget,
                prefetch_min_tokens: 0,
            };
            session
                .scheduler
                .kv
                .handoff_requests(&mut request, Some(lender), &step)
        };
        // `request.blocks` covers all session classes (KV, state, encoder, trajectory), not just KV shapes.
        assert_eq!(request.blocks.len(), session.scheduler.kv.class_count());
        let [runtime::Request::Import { tables, .. }] = &asks[..] else {
            panic!("expected one Import, got {asks:?}");
        };
        // Both the attention pages and the recurrent state checkpoint at `lend_tokens` are imported.
        let expected_state_pos = state_position(lend_tokens, 4);
        assert!(
            tables.contains(&(1, expected_state_pos, 1)),
            "missing state checkpoint for lend_tokens={lend_tokens}: {tables:?}"
        );

        let follow = {
            let step = Step {
                groups: &session.scheduler.groups,
                config: &session.scheduler.config,
                budget: &session.scheduler.budget,
                prefetch_min_tokens: 0,
            };
            session.scheduler.kv.filled(
                &mut request,
                (
                    &asks[0],
                    &Completion::Imported {
                        runs: Vec::new(),
                        evicted: Vec::new(),
                    },
                ),
                &step,
            )
        };
        session.scheduler.owners.insert(OwnerId(1), id);
        session.scheduler.requests.insert(id, request);
        // No encoder allocation is issued because the image lies before `reached == lend_tokens`.
        assert!(
            !follow.iter().any(|req| matches!(
                req,
                runtime::Request::Allocate { class: 2, .. }
                    | runtime::Request::Pin { class: 2, .. }
                    | runtime::Request::Load { class: 2, .. }
            )),
            "unexpected encoder ask after full multimodal handoff: {follow:?}"
        );
        // Respond to each follow-up allocation (live state block + first chunk/watermark).
        for req in &follow {
            let completion = match req {
                runtime::Request::Allocate { count, .. } => allocated(*count),
                _ => Completion::Committed,
            };
            session.respond(std::slice::from_ref(req), &[completion]);
        }
        assert_eq!(session.row(id).num_cached_tokens, lend_tokens);
        assert!(
            settled(
                session.row(id),
                &session.scheduler.groups,
                &session.scheduler.budget
            ),
            "multimodal handoff with lend_tokens={lend_tokens} did not settle: {:?}",
            session.row(id).blocks
        );
        assert_eq!(
            restored(session.row(id), lend_tokens, 4),
            Some(expected_state_pos)
        );
    }
}

#[test]
fn a_recurrent_state_table_keeps_its_base_and_one_checkpoint_ahead() {
    let state = (ContextPolicy::overwrite(), 4);
    let mut session = serving(&[full(4), state], KvCacheConfig::default());
    let id = session.request(1, (1..=20).collect());

    // No hit: the live block, and the first chunk of 8 tokens, which keeps the checkpoint
    // ending at token 8.
    let asks = session.scheduler.admission_requests(id);
    let live = crate::batch::cache::LIVE;
    assert_eq!(
        asks,
        [
            allocate(1, 1, live, 1),
            allocate(1, 0, 0, 3),
            allocate(1, 1, 1, 1)
        ]
    );
    session.respond(&asks, &[allocated(1), allocated(3), allocated(1)]);
    assert_eq!(session.row(id).live, 1);
    assert!(settled(
        session.row(id),
        &session.scheduler.groups,
        &session.scheduler.budget
    ));
    session.row_mut(id).status = RequestStatus::Running;

    // The chunk ran: the next one keeps the checkpoint ending at 16, asked ahead.
    session.row_mut(id).num_computed_tokens = 8;
    session
        .scheduler
        .give_up_behind(id, (&batch("prefill", 8), 0, 0));
    assert!(session.stamped().is_empty());
    assert_eq!(
        ahead(session.row(id), &session.scheduler.kv_step())[1],
        (1, 3, 1, 1)
    );
    count_asked(session.row_mut(id), 1, 3, 1);
    session.respond(&[allocate(1, 1, 3, 1)], &[allocated(1)]);
    session.row_mut(id).blocks[0].end = 5;

    // A chunk ends where the table holds its checkpoint, or short of the next boundary.
    assert!(holds_blocks_for(
        session.row(id),
        ("prefill", 8),
        &session.scheduler.groups,
        &session.scheduler.config
    ));
    assert!(!holds_blocks_for(
        session.row(id),
        ("prefill", 5),
        &session.scheduler.groups,
        &session.scheduler.config
    ));
    assert_eq!(
        fit_chunk(session.row(id), "prefill", 12, &session.scheduler.groups),
        11
    );
    assert_eq!(
        fit_chunk(session.row(id), "prefill", 5, &session.scheduler.groups),
        3
    );

    // Once the call wrote the checkpoint ahead, the base is given up.
    session.row_mut(id).num_computed_tokens = 16;
    session
        .scheduler
        .give_up_behind(id, (&batch("prefill", 16), 0, 8));
    assert_eq!(session.stamped(), [release(1, 1, 1, 1)]);
    assert_eq!(
        session.row(id).blocks[1],
        Blocks {
            first: 3,
            shared: 3,
            end: 4,
            asked: 4
        }
    );
    // Leaving as migratable, the base the target wrote is committed with the blocks.
    session.scheduler.commit_tails(id);
    let state = session.row(id).keys[1][3];
    let committed = session.stamped();
    assert_eq!(
        committed.len(),
        5,
        "four full blocks and the checkpoint: {committed:?}"
    );
    assert_eq!(committed[4], commit(OwnerId(1), 1, 3, state, 4));
}

/// A verification keeps its checkpoint before it learns which drafts are accepted. When it
/// rejects a draft before the boundary, the checkpoint holds the state of tokens the request
/// does not have: it is neither committed nor taken for written, so the base stays and the
/// next call that reaches the boundary finds the entry writable and keeps it again, which is
/// committed once the accepted tokens reach the boundary.
#[test]
fn a_verification_commits_its_checkpoint_once_its_accepted_tokens_reach_the_boundary() {
    let kv = KvCacheConfig {
        state_interval: std::num::NonZeroU32::new(8).unwrap(),
        ..KvCacheConfig::default()
    };
    let mut session = serving(&[full(4), (ContextPolicy::overwrite(), 4)], kv);
    let id = session.request(1, (1..=6).collect());
    let request = session.row_mut(id);
    request.status = RequestStatus::Running;
    request.groups.insert("verify".to_owned(), A);
    // The verification of token 7 and its draft at position 7 ran up to 8 and kept the state
    // there; the draft was rejected, so 7 tokens are computed and the corrected token 9 is
    // sampled. The full-attention table holds three blocks, the first committed; the state
    // table its committed base at boundary 4 and the checkpoint at boundary 8 ahead of it.
    request.token_ids.extend([7, 9]);
    request.num_computed_tokens = 7;
    let table = |shared, end| Blocks {
        first: 0,
        shared,
        end,
        asked: end,
    };
    request.blocks = vec![table(1, 3), table(1, 2)];
    // Its live block and the block of the state after its one verified token.
    request.live = 2;

    // It started at position 6, the committed token 7.
    let verified = batch("verify", 8);
    session.scheduler.commit_filled(id, (&verified, 0, 6));
    session.scheduler.give_up_behind(id, (&verified, 0, 6));
    assert!(session.stamped().is_empty());
    assert_eq!(session.row(id).blocks[1], table(1, 2));
    assert!(holds_blocks_for(
        session.row(id),
        ("verify", 1),
        &session.scheduler.groups,
        &session.scheduler.config
    ));

    // The next verification reached 8 again and its draft was accepted: 9 tokens are
    // computed. Its checkpoint is committed with the full block it filled, and the base is
    // given up.
    let request = session.row_mut(id);
    request.token_ids.extend([10, 11]);
    request.num_computed_tokens = 9;
    session.scheduler.commit_filled(id, (&verified, 0, 7));
    session.scheduler.give_up_behind(id, (&verified, 0, 7));
    let keys = session.row(id).keys.clone();
    assert_eq!(
        session.stamped(),
        [
            commit(OwnerId(1), 0, 1, keys[0][1], 4),
            commit(OwnerId(1), 1, 1, keys[1][1], 4),
            release(1, 1, 0, 1),
        ]
    );
    assert_eq!(
        session.row(id).blocks[1],
        Blocks {
            first: 1,
            shared: 2,
            end: 2,
            asked: 2
        }
    );
}

#[test]
fn the_write_policy_stores_full_blocks_and_windows_before_aligned_boundaries() {
    let kv = KvCacheConfig {
        boundary_interval: std::num::NonZeroU32::new(4).unwrap(),
        ..KvCacheConfig::default()
    };
    let mut session = serving(&[full(4), window(4, 4)], kv);
    let id = session.request(1, (1..=100).collect());
    let key = session.row(id).keys[0][5];
    // A `Commit` is written with the stamp of group A, whose table held the entry.
    let commit = |class, at| runtime::Request::Commit {
        owner: OwnerId(1),
        class,
        at,
        key,
        tokens: 4,
        after: vec![(A, 1)],
    };
    let store = |tier| runtime::Request::Store {
        group: A,
        keys: vec![key],
        tier,
    };
    let policy = |session: &Session, asked: &runtime::Request, response: &Completion| {
        let scheduler = &session.scheduler;
        let holder = scheduler.requests.get(&id);
        let response = (asked, response);
        let budget = &scheduler.budget;
        scheduler
            .kv
            .write_policy(response, holder, &scheduler.groups, budget)
    };

    assert_eq!(
        policy(&session, &commit(0, 5), &Completion::Committed),
        Some(store(Medium::Host))
    );
    assert_eq!(
        policy(&session, &commit(0, 5), &Completion::Duplicate),
        None
    );
    // A window block is stored only before a boundary of 16 blocks... of 4 tokens: block 15
    // ends at 64; block 14 lies outside the window of 4 tokens before it; the last boundary
    // a reissue reuses, 96, ends block 23.
    assert_eq!(
        policy(&session, &commit(1, 15), &Completion::Committed),
        Some(store(Medium::Host))
    );
    assert_eq!(
        policy(&session, &commit(1, 14), &Completion::Committed),
        None
    );
    assert_eq!(
        policy(&session, &commit(1, 23), &Completion::Committed),
        Some(store(Medium::Host))
    );

    // A host copy is stored on to the remote store only when the deployment has one.
    let stored = Completion::Stored { keys: Vec::new() };
    assert_eq!(policy(&session, &store(Medium::Host), &stored), None);
    let kv = KvCacheConfig {
        mooncake: Some(storage::connector::Settings {
            master: "master:1".parse().unwrap(),
            metadata: storage::connector::Metadata::P2pHandshake,
            transport: storage::connector::Transport::Tcp,
            device: String::new(),
            segment_gib: 0,
            events: None,
        }),
        ..KvCacheConfig::default()
    };
    session.scheduler.groups[0].capacity.kv_cache = Some(kv);
    assert_eq!(
        policy(&session, &store(Medium::Host), &stored),
        Some(store(Medium::Remote))
    );
}

#[test]
fn an_admission_needs_its_first_chunk_or_what_its_prompt_needs_in_chunks() {
    // SD §7.2: blocks of 64 tokens, a 1000-token prompt and chunks of 512.
    let mut session = serving(&[full(64), window(128, 64)], KvCacheConfig::default());
    session
        .scheduler
        .tune(|tuning| tuning.chunked_prefill_size = std::num::NonZeroUsize::new(512));
    let id = session.request(1, (1..=1000).collect());

    // Without a hit: every block of the full class, and of the window what a chunk's window
    // and query span: 16 + min(16, ceil(640 / 64) + 1).
    assert_eq!(session.scheduler.units_alone(session.row(id))[0], 16 + 11);
    assert_eq!(
        session.scheduler.units_needed(session.row(id), 0)[0],
        16 + 11
    );

    // A hit of 896 tokens leaves 2 blocks after the prefix, the first chunk's and one more.
    assert_eq!(
        session.scheduler.units_needed(session.row(id), 896)[0],
        3 + 3
    );
}

#[test]
fn an_encoder_output_is_pinned_where_cached_and_else_allocated_and_committed_once_encoded() {
    let mut session = layout(&[full(4)], KvCacheConfig::default(), 14);
    let id = session.request(1, vec![1, 2, 3]);
    let image = proto::request::ImageInput {
        digest: [9; 32],
        encoded: Vec::new(),
        position: 1,
        num_positions: 1,
        encoders: vec![proto::request::ImageEncoderInput {
            encoder: proto::request::ImageEncoder::Vision,
            num_cache_tokens: Some(32),
            max_cache_tokens: None,
            height: None,
            width: None,
        }],
    };
    if let proto::request::Request::Generation(input) = &mut session.row_mut(id).input {
        input.multimodal_inputs.images = vec![image];
    }
    // SD §4.3: the output's key covers the image's digest, the build that decodes it, and no
    // draw, bound to the numerics that encode it.
    let mut inputs = Digest::new(b"image-encoding");
    inputs.bytes(&[9; 32]);
    inputs.text(proto::ENGINE_BUILD);
    inputs.number(0);
    let content = Key(encoder_output("vision_features", "", &inputs.finish()));
    let key = crate::scheduler::tests::numerics().key(&content);
    let encodings = session.scheduler.kv.encodings_of(session.row(id));
    assert_eq!(encodings, [(key, None)]);
    session.row_mut(id).encodings = encodings;

    // Not cached: allocated at its input's position, 32 rows of 64 KiB in 1 MiB units.
    let encoder = |asks: Vec<runtime::Request>| -> Vec<runtime::Request> {
        let class = |ask: &runtime::Request| span(ask).and_then(|(_, class, _)| class);
        asks.into_iter()
            .filter(|ask| class(ask) == Some(1))
            .collect()
    };
    let asks = session.scheduler.admission_requests(id);
    assert_eq!(encoder(asks), [sized(1, 1, 0, 2)]);

    // Cached on the device: pinned; a pin that finds nothing allocates it at once.
    session.list(&[(key, 1, DEVICE)]);
    let asks = encoder(session.scheduler.admission_requests(id));
    assert_eq!(asks, [pin(1, 1, 0, &[key])]);
    assert_eq!(session.respond(&asks, &[pinned(0)]), [sized(1, 1, 0, 2)]);
    assert_eq!(session.row(id).encodings[0].1, None);

    // The encode computed it: it is committed under its key, its rows as tokens, and held.
    let mut encoded = batch("encode_image", 0);
    encoded.media.push(crate::batch::MediaRow {
        request: id,
        slot: 1,
        conditioning: Vec::new(),
        media: Vec::new(),
        step: 0,
        steps: 0,
        seed: 0,
        width: 0,
        height: 0,
        frames: 0,
        rounds: 0,
        unit: 0,
        rank: None,
        image: None,
        results: vec![0],
        reads: 0,
    });
    session.scheduler.commit_encoding(id, &encoded, 0);
    assert_eq!(session.stamped(), [commit(OwnerId(1), 1, 0, key, 32)]);
    assert_eq!(session.row(id).encodings[0].1, Some(0));
}

#[test]
fn the_admission_reserve_is_what_running_requests_need_to_their_low_watermark() {
    let mut session = serving(&[full(4)], KvCacheConfig::default());
    for (id, computed) in [(1, 10), (2, 12)] {
        let id = session.request(id, (1..=computed).collect());
        let request = session.row_mut(id);
        request.status = RequestStatus::Running;
        request.num_computed_tokens = computed;
        request.blocks[0] = run(0, 0, 3);
        request.blocks[0].asked = 3;
        session.scheduler.running.push(id);
    }
    // Request 1 decodes token 10 and lacks one block beyond it; request 2 decodes token 12
    // into block 3 and lacks it and one more.
    assert_eq!(session.scheduler.admission_reserve()[0], 1 + 2);
}

/// The KV decisions built alone respond to an admission from the keys its request needs and the
/// group it runs on: the leading blocks `cache` holds on the device in that group are pinned
/// as the hit, and the blocks of the first chunk after it and the low watermark are
/// allocated, for the request's owner there.
#[test]
fn the_kv_decisions_alone_pin_the_hit_and_allocate_the_first_chunk() {
    use proto::config::DEFAULT_PREFETCH_MIN_TOKENS;

    use crate::scheduler::Budget;
    use crate::scheduler::kv::fixture::kv;
    use crate::scheduler::tests::{KV, OWNER_A, attached};

    // Group A keeps one full-attention cache group of 2-token blocks, which prefixes are
    // cached in; the request prefills and decodes there.
    let (mut kv, mut groups) = kv(4096);
    groups[0].capacity.cache_groups = vec![full(2)];
    groups[0].capacity.kv_cache = Some(KvCacheConfig {
        prefix_caching: true,
        ..KvCacheConfig::default()
    });
    let mut request = attached(&[(A, OWNER_A, 3)]);
    request.groups.insert("prefill".to_owned(), A);
    request.token_ids = (1..=9).collect();
    request.num_prompt_tokens = 9;
    request.keys = kv.keys_of(&request, &groups);
    let keys = request.keys[0].clone();
    assert_eq!(keys.len(), 4, "the complete blocks of nine tokens");

    // The buffer pool lists the first three blocks on group A's device.
    let listing = keys[..3]
        .iter()
        .map(|&key| (key, KV, 2, DEVICE, 1, 0))
        .collect();
    kv.submitted(&runtime::Request::List);
    let listed = (&runtime::Request::List, None);
    let completion = Completion::Listing { keys: listing };
    kv.learn(listed, None, &completion, &groups);

    let config = SchedulerConfig::default();
    let budget = Budget {
        revision: 0,
        tokens: 64,
        calls: 8,
        chunk: 64,
        queued: None,
        prefix_caching: true,
        host_tier: true,
        copy_budget: 0,
        state_blocks: 1,
    };
    let step = Step {
        groups: &groups,
        config: &config,
        budget: &budget,
        prefetch_min_tokens: DEFAULT_PREFETCH_MIN_TOKENS,
    };
    assert_eq!(kv.expected(&request, &groups, &budget), 6);
    let asks = kv.admission_requests(&mut request, &step);
    assert_eq!(
        asks,
        [
            pin(OWNER_A.0, KV, 0, &keys[..3]),
            allocate(OWNER_A.0, KV, 3, 3)
        ]
    );
    // The table holds nothing until the responses arrive, and asked for six positions.
    assert_eq!(request.num_cached_tokens, 6);
    let asked = Blocks {
        first: 0,
        shared: 0,
        end: 0,
        asked: 6,
    };
    assert_eq!(request.blocks[0], asked);
}

#[test]
fn finalize_resets_asked_to_finalized_range_so_growth_leaves_no_hole() {
    let mut session = serving(&[full(4)], KvCacheConfig::default());
    let id = session.request(1, (1..=120).collect());

    // Round 1 expected a 29-block hit (116 tokens) and asked through block 30, but only blocks
    // 0..5 landed read-only while the later blocks were released and nothing past them is held.
    {
        let row = session.row_mut(id);
        row.num_cached_tokens = 116;
        row.blocks[0] = Blocks {
            first: 0,
            shared: 5,
            end: 5,
            asked: 30,
        };
    }

    let asks = session.scheduler.missing_requests(id);
    // Chunk size in `serving` is 8 tokens (2 blocks) + LOW_WATERMARK (1) -> reach = 8.
    assert_eq!(asks, [allocate(1, 0, 5, 3)]);
    assert_eq!(
        session.row(id).blocks[0],
        Blocks {
            first: 0,
            shared: 5,
            end: 5,
            asked: 8,
        },
        "finalize must reset stale asked=30 down to 8 so later allocations start at 8 with no hole"
    );
}
