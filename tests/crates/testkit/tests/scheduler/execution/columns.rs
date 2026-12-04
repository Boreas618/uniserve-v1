//! The batch's columns: what each token phase's row writes into the host columns the runner copies
//! into its input tensors, restated on the batches `schedule` hands to the executor.
//!
//! A batch states one row per request, on the request's slot (the row contract between the
//! scheduler and the runner, `engine::batch::Columns`). A prompt chunk's row is staged: it states
//! its prompt tokens, their rotary and cache positions, the draw position of the token it samples
//! and, for a chunk that does not end its prompt, the prompt token after it. A row of a progress
//! step (a decode, a verification) continues from its slot's progress on the device, which
//! computes its tokens, positions and cache slots; what the host states of it is where it expects
//! the row to start. A row that samples names its logits row, and states whether the tokens it
//! commits count toward its penalties. The device commits each row (`hlse::progress::Commit`):
//! no batch states how a slot's progress advances.

use std::borrow::Cow;

use engine::batch::cache::ContextPolicy;
use engine::batch::philox::request_sampling_key;
use engine::batch::{NewSlot, Row, StateCopy, StepMode};
use proto::request::{FinishReason, GenerationRequest, SamplingParams};
use storage::runtime::{Completion, Request};

use crate::harness::{BLOCK, Deployment, Harness, chat_image, prompt, token};

/// The slot rows the buffer pool gave the session's owners, in the order it gave them.
fn attached(harness: &Harness) -> Vec<u32> {
    let responses = harness.responses().into_iter();
    responses
        .filter_map(|response| match response {
            (Request::Attach { .. }, Completion::Attached { slot }) => Some(slot),
            _ => None,
        })
        .collect()
}

/// A token request whose sampler is shaped by every parameter it states.
fn tuned(id: u64, prompt_tokens: u32, max_tokens: usize) -> GenerationRequest {
    let mut request = token(id, prompt_tokens, max_tokens);
    request.sampling = SamplingParams {
        temperature: 0.5,
        top_k: 7,
        top_p: 0.9,
        min_p: 0.05,
        repetition_penalty: 1.25,
        frequency_penalty: 0.5,
        presence_penalty: 0.75,
        seed: Some(77),
        ..SamplingParams::default()
    };
    request
}

/// The sampler parameters of a row of [`tuned`], in the sampler's order: temperature, top-k, top-p,
/// min-p, the repetition, frequency and presence penalties, and a column no operator reads.
const TUNED: [f32; 8] = [0.5, 7.0, 0.9, 0.05, 1.25, 0.5, 0.75, 0.0];

/// The sampler parameters of a greedy row with no penalty.
const GREEDY: [f32; 8] = [0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0];

/// A prefill that ends two prompts in one batch: one row per request, each of its prompt's tokens
/// at their positions, each sampling its last token at the position after its prompt in its own
/// stream, and each starting its request's sampling state on its slot.
#[test]
fn a_prefill_row_states_its_prompt_positions_lengths_sampling_and_penalties() {
    let mut harness = Deployment::tokens().build();
    let plain = harness.submit(token(1, 6, 2));
    let tuned = harness.submit(tuned(2, 10, 2));
    harness.run_until(10, |harness| !harness.batches().is_empty());
    let batch = harness.batches().remove(0);
    assert_eq!(batch.function, "prefill");
    assert_eq!(batch.requests, [plain, tuned]);

    let columns = &batch.columns;
    let rows = &columns.rows;
    let slots: Vec<u32> = rows.calls.iter().map(|call| call.slot).collect();
    let mut given = attached(&harness);
    given.sort_unstable();
    let mut named = slots.clone();
    named.sort_unstable();
    assert_eq!(named, given, "each row names its request's slot");
    assert!(slots.iter().all(|slot| *slot >= 1));

    let row = |slot, rows| Row {
        slot,
        function: Cow::Borrowed("prefill"),
        cache_group: 0,
        rows,
    };
    assert_eq!(rows.calls, [row(slots[0], 0..1), row(slots[1], 1..2)]);
    let ids: Vec<i32> = prompt(1, 6)
        .into_iter()
        .chain(prompt(2, 10))
        .map(|token| token as i32)
        .collect();
    assert_eq!(columns.input_ids, ids);
    let positions: Vec<i32> = (0..6).chain(0..10).collect();
    assert_eq!(rows.positions, positions);
    assert_eq!(rows.cache_positions, positions);
    assert_eq!(rows.seq_lens, [6, 10]);
    assert_eq!(rows.query_offsets, [0, 6, 16]);
    assert_eq!(rows.logits_rows, [0, 1]);
    let row_slots: Vec<i32> = slots.iter().map(|slot| *slot as i32).collect();
    assert_eq!(columns.slots, row_slots);
    assert_eq!(columns.parameters, [GREEDY, TUNED].concat());

    // Each row draws at the position after its prompt: an unseeded request in a stream of its
    // own, a seeded one in its seed's whatever its identity.
    assert_eq!(columns.draws[0].position, 6);
    assert_eq!(columns.draws[1].position, 10);
    assert_eq!(
        columns.draws[1].key,
        request_sampling_key(Some(77), 0, 0, 0)
    );
    assert_ne!(columns.draws[0].key, columns.draws[1].key);

    // Both chunks end their prompts: each samples its last token, the token after it is the
    // one it chooses, and only the tuned request's committed tokens count toward its penalties.
    assert!(columns.following.is_empty());
    assert_eq!(columns.penalties, [false, true]);

    // Both rows start their requests on their slots, with nothing generated before them.
    let mut new_slots: Vec<NewSlot> = slots
        .iter()
        .map(|slot| NewSlot {
            slot: *slot,
            history: Vec::new(),
            bias: Vec::new(),
            allowed: None,
            context: Vec::new(),
        })
        .collect();
    new_slots.sort_unstable_by_key(|new| new.slot);
    assert_eq!(batch.new_slots, new_slots);

    // A drawing row makes the batch a drawing one; the columns no row needs stay empty.
    assert_eq!(batch.shape.rows, 2);
    assert_eq!(batch.shape.tokens, 16);
    assert_eq!(batch.shape.mode, StepMode::PREFILL_OUTPUT);
    assert!(columns.banned.is_empty() && columns.biased.is_empty());
    assert!(columns.targets.is_empty() && columns.vision.is_empty());
    assert!(columns.state_copies.is_empty());
    harness.settle(100);
}

/// A decode is one row of one token per request: the token its request sampled last, at the
/// position after its context, sampling the next position in its stream, advancing its slot's
/// lengths by one; its request's slot has seen it, so it starts nothing.
#[test]
fn a_decode_row_continues_its_slot_one_token_on() {
    let mut harness = Deployment::tokens().build();
    let plain = harness.submit(token(1, 6, 3));
    let tuned = harness.submit(tuned(2, 10, 3));
    harness.settle(100);

    let prefill = harness.batches_of_function(plain, "prefill").remove(0);
    let batch = harness.batches_of_function(plain, "decode").remove(0);
    assert_eq!(batch.requests, [plain, tuned]);
    let columns = &batch.columns;
    let rows = &columns.rows;
    let slots: Vec<u32> = prefill
        .columns
        .rows
        .calls
        .iter()
        .map(|call| call.slot)
        .collect();
    let row = |slot, rows| Row {
        slot,
        function: Cow::Borrowed("decode"),
        cache_group: 0,
        rows,
    };
    assert_eq!(rows.calls, [row(slots[0], 0..1), row(slots[1], 1..2)]);

    // The device's progress of each slot holds the token the row reads.
    assert_eq!(columns.input_ids.len(), 2);
    assert_eq!(rows.positions, [6, 10]);
    assert_eq!(rows.cache_positions, [6, 10]);
    assert_eq!(rows.seq_lens, [7, 11]);
    assert_eq!(rows.query_offsets, [0, 1, 2]);
    assert_eq!(rows.logits_rows, [0, 1]);
    assert_eq!(columns.parameters, [GREEDY, TUNED].concat());

    // The same streams as the prompts', one position on.
    assert_eq!(columns.draws[0].key, prefill.columns.draws[0].key);
    assert_eq!(columns.draws[1].key, prefill.columns.draws[1].key);
    assert_eq!(columns.draws[0].position, 7);
    assert_eq!(columns.draws[1].position, 11);
    assert_eq!(columns.penalties, [false, true]);
    assert!(batch.new_slots.is_empty());
    assert_eq!(batch.shape.mode, StepMode::DECODE_SAMPLED);
}

/// A decode is formed while a call of its request is still on the device: it continues its slot's
/// progress, which the device computes, so the decodes write the positions after the context in
/// order, whether or not a call of the request was in flight when each was formed.
#[test]
fn a_decode_behind_a_call_in_flight_continues_the_positions_after_it() {
    let mut harness = Deployment::tokens().build();
    let id = harness.submit(token(1, 6, 12));
    harness.run_until(20, |harness| harness.tokens(id).len() >= 3);

    // From here, each batch stays on the device through the step after it.
    harness.fake.hold();
    let mut pipelined = 0;
    let mut in_flight = false;
    for _ in 0..40 {
        if harness.terminal(id).is_some() {
            break;
        }
        let before = harness.batches().len();
        harness.step_slow();
        let formed = harness.batches().split_off(before);
        let carried = formed.iter().any(|batch| batch.requests.contains(&id));
        pipelined += usize::from(carried && in_flight);
        in_flight = carried;
    }
    harness.fake.resume();
    harness.settle(100);
    assert!(pipelined > 0, "a decode was formed behind another");
    let written: Vec<i32> = harness
        .batches_of(id)
        .iter()
        .filter(|batch| batch.function == "decode")
        .map(|batch| batch.columns.rows.cache_positions[0])
        .collect();
    assert_eq!(written, (6..17).collect::<Vec<i32>>());
    assert_eq!(harness.tokens(id).len(), 12);
}

/// A model with a recurrent state computes a request's rows with no state copy, and the first row
/// on a slot that continues a cached prefix restores the checkpoint its prefix ends at, the one of
/// the block that ends there, before the forward.
#[test]
fn a_recurrent_state_is_restored_where_a_cached_prefix_ends() {
    let mut harness = Deployment::tokens()
        .cache(&[
            (ContextPolicy::append(), BLOCK),
            (ContextPolicy::overwrite(), BLOCK),
        ])
        .build();
    let first = harness.submit(token(1, 10, 3));
    harness.settle(100);
    assert!(
        harness.finished_with(first, FinishReason::MaxTokens),
        "{:?}",
        harness.events(first)
    );
    assert_eq!(harness.tokens(first).len(), 3);

    for batch in harness.batches_of(first) {
        assert!(batch.columns.state_copies.is_empty());
    }

    // A request of the same prompt continues from its hit at 8, which the checkpoint ending at
    // 8 restores: the state table's column 2, the page after two blocks (column 0 is the live
    // page).
    let mut again = token(2, 10, 2);
    again.prompt_token_ids = prompt(1, 10);
    let again = harness.submit(again);
    harness.settle(100);
    let prefill = harness.batches_of_function(again, "prefill").remove(0);
    let slot = prefill.columns.rows.calls[0].slot;
    assert_eq!(prefill.columns.rows.cache_positions, [8, 9]);
    assert_eq!(
        prefill.columns.state_copies,
        [StateCopy { slot, position: 2 }]
    );
}

/// A request of a model with a recurrent state whose admission found the blocks of its prompt
/// cached deeper than any checkpoint of the state ends its first prompt chunk where those blocks
/// end, so its commit takes the checkpoint there: a later request of the same prompt continues
/// from that depth and computes only the positions past it, in one chunk, since its own blocks
/// are cached through the prompt's last block boundary and a checkpoint there would serve only
/// the same prompt sent again.
#[test]
fn a_recurrent_prompt_s_chunk_ends_where_its_cached_blocks_end() {
    let mut harness = Deployment::tokens()
        .chunk(8)
        .cache(&[
            (ContextPolicy::append(), BLOCK),
            (ContextPolicy::overwrite(), BLOCK),
        ])
        .build();
    // Chunks of 8 positions checkpoint the state at 8 and 16 alone.
    let first = harness.submit(token(1, 20, 1));
    harness.settle(100);
    assert!(harness.finished_with(first, FinishReason::MaxTokens));

    // A prompt that leaves the first one's after 14 positions: its blocks are cached through 12,
    // the state only at 8. Its chunks compute 8..12, then 12..20.
    let mut shared = prompt(1, 14);
    shared.extend(prompt(9, 6));
    let mut second = token(2, 20, 1);
    second.prompt_token_ids = shared.clone();
    let second = harness.submit(second);
    harness.settle(100);
    let starts: Vec<i32> = harness
        .batches_of_function(second, "prefill")
        .iter()
        .map(|batch| batch.columns.rows.cache_positions[0])
        .collect();
    assert_eq!(starts, [8, 12]);

    // A request of that prompt continues from 12, restoring the checkpoint of column 3 (three
    // blocks; column 0 is the live page), and computes 12..20 in one chunk.
    let mut third = token(3, 20, 1);
    third.prompt_token_ids = shared;
    let third = harness.submit(third);
    harness.settle(100);
    let mut prefills = harness.batches_of_function(third, "prefill");
    assert_eq!(prefills.len(), 1);
    let prefill = prefills.remove(0);
    let slot = prefill.columns.rows.calls[0].slot;
    assert_eq!(prefill.columns.rows.cache_positions[0], 12);
    assert_eq!(
        prefill.columns.state_copies,
        [StateCopy { slot, position: 3 }]
    );
}

/// A request's first row on a group starts its sampling state there: the tokens it generated
/// before, which its penalties count; its logit bias, each token once with its last bias, in token
/// order; the tokens it allows, sorted once each; the two tokens before the row. Its rows add the
/// bias row; later rows on the group start nothing.
#[test]
fn a_new_slot_starts_its_requests_history_bias_and_context() {
    let mut harness = Deployment::tokens().build();
    let mut request = token(1, 6, 8);
    request.generated_token_ids = vec![1500, 1501];
    request.sampling.frequency_penalty = 0.5;
    request.sampling.logit_bias = vec![(1700, 0.5), (1300, 1.0), (1700, -0.25)];
    request.sampling.allowed_token_ids = Some(vec![1900, 1300, 1900, 1500]);
    let id = harness.submit(request);
    harness.settle(100);

    let batches = harness.batches_of(id);
    let slot = batches[0].columns.rows.calls[0].slot;
    assert_eq!(
        batches[0].new_slots,
        [NewSlot {
            slot,
            history: vec![1500, 1501],
            bias: vec![(1300, 1.0), (1700, -0.25)],
            allowed: Some(vec![1300, 1500, 1900]),
            context: Vec::new(),
        }]
    );
    for batch in &batches {
        assert_eq!(batch.columns.biased, [true]);
    }
    assert!(batches[1..].iter().all(|batch| batch.new_slots.is_empty()));
}

/// One batch is served by one mode: greedily only while every row that samples is greedy (a
/// temperature of zero, no penalty, no bias, no ban), with a draw as soon as one row draws. A batch
/// flags the rows of a request with a bias and only those; a batch whose rows have none states no
/// bias column.
#[test]
fn a_batch_is_greedy_only_while_no_row_draws_and_flags_its_biased_rows_alone() {
    // Two greedy requests: every batch of theirs is greedy and states no bias.
    let mut harness = Deployment::tokens().build();
    let first = harness.submit(token(1, 6, 3));
    let second = harness.submit(token(2, 8, 3));
    harness.settle(100);
    for batch in harness.batches_of(first) {
        assert!(batch.requests.contains(&second), "{:?}", batch.requests);
        let greedy = match batch.function.as_ref() {
            "prefill" => StepMode::PREFILL_GREEDY,
            _ => StepMode::DECODE_GREEDY,
        };
        assert_eq!(batch.shape.mode, greedy, "{}", batch.function);
        assert!(batch.columns.biased.is_empty());
    }

    // A request with a logit bias beside a greedy one: its row draws, so every batch of the two
    // draws, and only its row is flagged.
    let mut harness = Deployment::tokens().build();
    let greedy = harness.submit(token(1, 6, 3));
    let mut request = token(2, 8, 3);
    request.sampling.logit_bias = vec![(1300, 1.0)];
    let biased = harness.submit(request);
    harness.settle(100);
    for batch in harness.batches_of(greedy) {
        assert_eq!(batch.requests, [greedy, biased]);
        let drawn = match batch.function.as_ref() {
            "prefill" => StepMode::PREFILL_OUTPUT,
            _ => StepMode::DECODE_SAMPLED,
        };
        assert_eq!(batch.shape.mode, drawn, "{}", batch.function);
        assert_eq!(batch.columns.biased, [false, true]);
    }
}

/// A chunk that does not end its prompt states the prompt token after it, which a model whose
/// context reads ahead of its positions embeds at the chunk's last one; the chunk that ends the
/// prompt states none, its own sample coming next.
#[test]
fn a_chunk_that_does_not_end_its_prompt_states_the_prompt_token_after_it() {
    let mut harness = Deployment::tokens().chunk(8).build();
    let id = harness.submit(token(1, 20, 2));
    harness.settle(100);

    let tokens = prompt(1, 20);
    let following: Vec<i32> = harness
        .batches_of_function(id, "prefill")
        .iter()
        .map(|batch| {
            let row = batch.requests.iter().position(|of| *of == id).unwrap();
            batch.columns.following.get(row).copied().unwrap_or(-1)
        })
        .collect();
    assert_eq!(following, [tokens[8] as i32, tokens[16] as i32, -1]);
}

/// A model with a recurrent state decodes a request past its prompt to its length, every
/// overwritten context snapshotted: a decode step inside a block crosses no boundary and takes no
/// snapshot.
#[test]
fn a_recurrent_request_decodes_to_its_length() {
    let mut harness = Deployment::tokens()
        .cache(&[
            (ContextPolicy::append(), BLOCK),
            (ContextPolicy::overwrite(), BLOCK),
        ])
        .build();
    let id = harness.submit(token(1, 10, 8));
    harness.settle(200);
    assert!(
        harness.finished_with(id, FinishReason::MaxTokens),
        "{:?}",
        harness.events(id)
    );
    assert_eq!(harness.tokens(id).len(), 8);
}

/// An image block in a prefill row is named in the batch's vision rows: the token of the batch
/// its rows start at, its rows, the rotary position they all share and the image the batch
/// encodes; the text after it continues the rotary positions after the image's, and the row's
/// ids hold the prompt's text around the block and no id for its rows.
#[test]
fn an_image_block_is_named_in_the_vision_rows_of_its_prefill() {
    let mut harness = Deployment::tokens().images().build();
    let chat = harness.submit(chat_image(1, 8, 6, 2));
    harness.settle(100);

    let batch = harness.batches_of_function(chat, "prefill").remove(0);
    assert_eq!(batch.requests, [chat]);
    let columns = &batch.columns;
    // Its image lies at prompt position 4 and takes 6 rows and 6 positions.
    let blocks: Vec<(u32, u32, u32, &[u8])> = columns
        .vision
        .iter()
        .map(|block| (block.token, block.rows, block.start, &*block.image))
        .collect();
    assert_eq!(blocks, [(4, 6, 4, &b"image"[..])]);
    let positions: Vec<i32> = (0..4).chain([4; 6]).chain(10..14).collect();
    assert_eq!(columns.rows.positions, positions);
    assert_eq!(columns.rows.cache_positions, (0..14).collect::<Vec<i32>>());
    assert_eq!(columns.rows.seq_lens, [14]);
    assert_eq!(columns.draws[0].position, 14);

    let text = prompt(1, 8);
    let ids: Vec<i32> = text[..4]
        .iter()
        .map(|token| *token as i32)
        .chain([0; 6])
        .chain(text[4..].iter().map(|token| *token as i32))
        .collect();
    assert_eq!(columns.input_ids, ids);
}

/// An image whose logical positions are fewer than its rows: every row rotates from the image's
/// start, and the text after it, and the decodes after the prompt, continue from the start plus
/// the image's positions.
#[test]
fn the_text_after_an_image_rotates_on_from_its_logical_positions() {
    let mut harness = Deployment::tokens().images().build();
    let mut request = chat_image(1, 8, 6, 2);
    request.multimodal_inputs.images[0].num_positions = 2;
    let chat = harness.submit(request);
    harness.settle(100);

    let prefill = harness.batches_of_function(chat, "prefill").remove(0);
    let positions: Vec<i32> = (0..4).chain([4; 6]).chain(6..10).collect();
    assert_eq!(prefill.columns.rows.positions, positions);
    assert_eq!(
        prefill.columns.rows.cache_positions,
        (0..14).collect::<Vec<i32>>()
    );

    let decode = harness.batches_of_function(chat, "decode").remove(0);
    assert_eq!(decode.columns.rows.cache_positions, [14]);
    assert_eq!(decode.columns.rows.positions, [10]);
}
