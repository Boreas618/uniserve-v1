use std::time::Instant;

use crate::batch::cache::CacheGroupKind;
use crate::batch::philox::{DrawAddress, request_sampling_key};
use crate::batch::{
    Batch, BatchId, Columns, DraftWork, Extent, MediaRow, NewSlot, Phase, Row, Shape, StateCopy,
    Variant, VisionRows,
};
use proto::config::{BlockConfig, BlockDistribution};
use proto::module::commit::{self, COMMIT_FIELDS};
use proto::request::{
    ConditionExtent, DiffusionRequest, DiffusionSamplingParams, GenerationRequest, ImageEncoder,
    ImageEncoderInput, ImageInput, RequestId, SamplingParams,
};
use storage::Key;
use storage::runtime::{GroupId, OwnerId};

use super::super::tests::bench;
use super::super::{Request, RequestStatus, Scheduler};
use super::banned_tokens;

const A: GroupId = GroupId(0);
const BOS: u32 = 151;
const EOS: u32 = 2;
/// Tokens per block of every cache group.
const BLOCK: u32 = 4;

/// A scheduler whose groups serve a model with a full-attention cache group of blocks of four
/// tokens, then `groups`, and four denoising steps.
fn scheduler(groups: &[(CacheGroupKind, u32)]) -> Scheduler {
    let mut scheduler = bench(1024).scheduler;
    for group in &mut scheduler.groups {
        let capacity = &mut group.capacity_mut();
        // A group that holds a cache states its deployment's cache configuration, the
        // default's here.
        capacity.kv_cache = Some(proto::config::KvCacheConfig::default());
        capacity.cache_groups = [(CacheGroupKind::Full, BLOCK)]
            .into_iter()
            .chain(groups.iter().copied())
            .collect();
        capacity.bos_token_id = BOS;
        capacity.eos_token_ids = vec![EOS];
        capacity.token_history = 2;
        capacity.denoise_steps = 4;
    }
    scheduler
}

/// Sampling parameters that differ per column, with penalties.
fn sampling() -> SamplingParams {
    SamplingParams {
        temperature: 0.5,
        top_k: 40,
        top_p: 0.9,
        min_p: 0.05,
        repetition_penalty: 1.1,
        frequency_penalty: 0.2,
        presence_penalty: 0.3,
        ..SamplingParams::default()
    }
}

/// The sampling of a request whose penalties count nothing.
fn neutral() -> SamplingParams {
    SamplingParams {
        repetition_penalty: 1.0,
        frequency_penalty: 0.0,
        presence_penalty: 0.0,
        ..sampling()
    }
}

/// Token request `id` with prompt `prompt` on slot `slot` of group A, which has served it,
/// with the first `computed` positions of its context computed.
fn request(id: u64, prompt: Vec<u32>, slot: u32, computed: u32) -> Request {
    let input = GenerationRequest {
        trace: 0,
        request_id: RequestId(id),
        prompt_token_ids: prompt.clone(),
        multimodal_inputs: Default::default(),
        sampling: sampling(),
        max_und_tokens: 16,
        stop_strings: Vec::new(),
        stop_token_ids: Vec::new(),
        priority: 0,
        cache: Default::default(),
        include_stop_token: false,
        generated_token_ids: Vec::new(),
        adapter: 0,
        transfer: false,
        lend: None,
    };
    let prompt_tokens = u32::try_from(prompt.len()).unwrap();
    row(id, input.into(), prompt, prompt_tokens, slot, computed)
}

/// A running request of `input` on slot `slot` of group A, which has served it.
fn row(
    id: u64,
    input: proto::request::Request,
    token_ids: Vec<u32>,
    prompt_tokens: u32,
    slot: u32,
    computed: u32,
) -> Request {
    let mut request = Request::new(
        input,
        0,
        Instant::now(),
        std::num::NonZeroU32::new(64).unwrap(),
        0,
        0,
    );
    request.set_id_for_test(RequestId(id));
    request.set_status_for_test(RequestStatus::Running);
    request.set_queued_for_test(false);
    request.set_all_placements_for_test([Some(A); Phase::COUNT]);
    request.set_attachments_for_test(vec![(A, OwnerId(id), slot, true)]);
    *request.token_ids_mut_for_test() = token_ids;
    request.set_prompt_tokens_for_test(prompt_tokens);
    request.set_computed_tokens_for_test(computed);
    request
}

/// The token request a test changes.
fn input(request: &mut Request) -> &mut GenerationRequest {
    match request.input_mut_for_test() {
        proto::request::Request::Generation(input) => input,
        proto::request::Request::Diffusion(_) => unreachable!("a token request"),
    }
}

/// An image at prompt position `position` whose one encoder writes `rows` rows and which
/// takes two logical positions.
fn image(position: u32, encoder: ImageEncoder, rows: u32) -> ImageInput {
    ImageInput {
        digest: [0; 32],
        encoded: b"image".to_vec(),
        position,
        num_positions: 2,
        encoders: vec![ImageEncoderInput {
            encoder,
            num_cache_tokens: Some(rows),
            max_cache_tokens: None,
            height: None,
            width: None,
        }],
    }
}

/// An empty batch of `phase` on group A.
fn batch(phase: Phase) -> Batch {
    Batch {
        id: BatchId(1),
        group: A,
        phase,
        kernels: 0,
        schedule: 0,
        revision: 0,
        copy_budget: proto::config::DEFAULT_COPY_BUDGET,
        shape: Shape::decode(0, Variant::DecodeGreedy),
        requests: Vec::new(),
        columns: Columns::default(),
        media: Vec::new(),
        new_slots: Vec::new(),
    }
}

/// One cell of the commit table, which is column-major over the batch's calls.
fn cell(batch: &Batch, column: usize, call: usize) -> i64 {
    batch.columns.commit[column * batch.columns.calls() + call]
}

/// A batch of one row of `phase` and `tokens` tokens for `request`.
fn one(scheduler: &mut Scheduler, request: Request, phase: Phase, tokens: u32) -> Batch {
    let id = request.id();
    scheduler.requests.insert(id, request);
    let mut batch = batch(phase);
    assert!(scheduler.push_token_rows(&mut batch, id, phase, tokens));
    batch
}

#[test]
fn two_prefill_chunks_are_two_rows_at_their_own_positions() {
    let mut scheduler = scheduler(&[]);
    // Request 1 continues its prompt of 16 tokens at 8; request 2 ends its prompt of 14.
    scheduler
        .requests
        .insert(RequestId(1), request(1, (1..=16).collect(), 1, 8));
    scheduler
        .requests
        .insert(RequestId(2), request(2, (21..=34).collect(), 2, 12));
    let mut batch = batch(Phase::Prefill);
    assert!(scheduler.push_token_rows(&mut batch, RequestId(1), Phase::Prefill, 4));
    assert!(scheduler.push_token_rows(&mut batch, RequestId(2), Phase::Prefill, 2));

    let rows = &batch.columns.rows;
    let row = |slot, rows| Row {
        slot,
        kind: Phase::Prefill,
        cache_group: 0,
        rows,
    };
    assert_eq!(rows.calls, vec![row(1, 0..1), row(2, 1..2)]);
    // A text token's cache position is its position in its request, and it rotates from it.
    assert_eq!(rows.positions, vec![8, 9, 10, 11, 12, 13]);
    assert_eq!(rows.cache_positions, vec![8, 9, 10, 11, 12, 13]);
    assert_eq!(rows.seq_lens, vec![12, 14]);
    assert_eq!(rows.query_offsets, vec![0, 4, 6]);
    // Only the chunk that ends its prompt samples, at its own row.
    assert_eq!(rows.logits_rows, vec![-1, 1]);
    assert_eq!(batch.columns.input_ids, vec![9, 10, 11, 12, 33, 34]);
    assert_eq!(batch.columns.slots, vec![1, 2]);
    assert_eq!(
        (batch.columns.page_size, batch.columns.max_kv_len),
        (BLOCK, 4096)
    );
    assert_eq!(batch.requests, vec![RequestId(1), RequestId(2)]);
    let tasks: Vec<i64> = (0..2)
        .map(|call| cell(&batch, commit::column::TASK, call))
        .collect();
    assert_eq!(tasks, vec![-1, 0]);

    scheduler.seal(&mut batch).unwrap();
    assert_eq!(batch.shape, Shape::prefill(2, 6, Variant::PrefillOutput));
}

#[test]
fn a_prefill_that_samples_installs_its_token_at_the_host_coordinates() {
    let mut scheduler = scheduler(&[]);
    let batch = one(
        &mut scheduler,
        request(1, (1..=12).collect(), 1, 8),
        Phase::Prefill,
        4,
    );

    assert_eq!(
        cell(&batch, commit::column::MODE, 0),
        commit::mode::EXPLICIT
    );
    assert_eq!(cell(&batch, commit::column::CACHE_LENGTH, 0), 12);
    assert_eq!(
        cell(&batch, commit::column::LOGICAL, 0),
        12,
        "the position after the prompt"
    );
    assert_eq!(
        cell(&batch, commit::column::SAMPLING, 0),
        1,
        "the request's draws after the one this prefill makes"
    );
    assert_eq!(cell(&batch, commit::column::VISIBLE, 0), 0);
    assert_eq!(cell(&batch, commit::column::TASK, 0), 0);
    assert_eq!(cell(&batch, commit::column::PENALTIES, 0), 1);
    assert_eq!(batch.columns.draws[0].position, 12);
}

#[test]
fn a_prefill_that_samples_nothing_still_states_its_cache_extent() {
    let mut scheduler = scheduler(&[]);
    let mut chunk = request(1, (1..=16).collect(), 1, 8);
    input(&mut chunk).sampling = neutral();
    let mut batch = one(&mut scheduler, chunk, Phase::Prefill, 2);

    assert_eq!(cell(&batch, commit::column::MODE, 0), commit::mode::CACHE);
    assert_eq!(cell(&batch, commit::column::CACHE_LENGTH, 0), 10);
    assert_eq!(cell(&batch, commit::column::TASK, 0), -1);
    for column in [
        commit::column::LOGICAL,
        commit::column::SAMPLING,
        commit::column::VISIBLE,
        commit::column::PENALTIES,
    ] {
        assert_eq!(cell(&batch, column, 0), 0);
    }
    assert_eq!(batch.columns.rows.logits_rows, vec![-1]);

    scheduler.seal(&mut batch).unwrap();
    assert_eq!(batch.shape.variant, Variant::PrefillWrite);
}

#[test]
fn a_decode_advances_its_own_slot_and_states_only_its_task() {
    let mut scheduler = scheduler(&[]);
    let mut decoding = request(1, (1..=12).collect(), 3, 12);
    decoding.token_ids_mut_for_test().push(42);
    let mut batch = one(&mut scheduler, decoding, Phase::Decode, 1);

    // The row embeds the token its prompt sampled, at the position after the prompt.
    let rows = &batch.columns.rows;
    assert_eq!(batch.columns.input_ids, vec![42]);
    assert_eq!(rows.positions, vec![12]);
    assert_eq!(rows.cache_positions, vec![12]);
    assert_eq!(rows.seq_lens, vec![13]);
    assert_eq!(rows.query_offsets, vec![0, 1]);
    assert_eq!(rows.logits_rows, vec![0]);
    assert_eq!(cell(&batch, commit::column::SLOT, 0), 3);
    assert_eq!(cell(&batch, commit::column::MODE, 0), commit::mode::DECODE);
    assert_eq!(cell(&batch, commit::column::TASK, 0), 0);
    for column in [
        commit::column::CACHE_LENGTH,
        commit::column::LOGICAL,
        commit::column::SAMPLING,
        commit::column::VISIBLE,
    ] {
        assert_eq!(
            cell(&batch, column, 0),
            0,
            "the device advances a decode's lengths from its own state"
        );
    }
    assert_eq!(cell(&batch, commit::column::PENALTIES, 0), 1);
    assert_eq!(batch.columns.commit.len(), COMMIT_FIELDS);
    assert_eq!(batch.columns.draws[0].position, 13);

    scheduler.seal(&mut batch).unwrap();
    assert_eq!(batch.shape, Shape::decode(1, Variant::DecodeSampled));
}

/// A decode behind one in flight reads the token its slot sampled last, and its floor of
/// `min_tokens` counts the decode in flight.
#[test]
fn a_pipelined_decode_reads_the_token_its_slot_sampled_last() {
    let mut scheduler = scheduler(&[]);
    let mut decoding = request(1, (1..=12).collect(), 1, 12);
    decoding.token_ids_mut_for_test().push(42);
    input(&mut decoding).sampling.min_tokens = 2;
    let first = one(&mut scheduler, decoding, Phase::Decode, 1);
    assert_eq!(first.columns.banned, vec![vec![EOS]]);

    let request = scheduler.requests.get_mut(&RequestId(1)).unwrap();
    request.set_computed_tokens_for_test(13);
    request.scheduled_mut_for_test()[Phase::Decode.index()] = 1;
    let mut second = batch(Phase::Decode);
    assert!(scheduler.push_token_rows(&mut second, RequestId(1), Phase::Decode, 1));
    assert_eq!(second.columns.input_ids, vec![-1]);
    assert_eq!(second.columns.rows.positions, vec![13]);
    assert_eq!(second.columns.rows.cache_positions, vec![13]);
    assert!(second.columns.banned.is_empty());
    scheduler.seal(&mut second).unwrap();
}

#[test]
fn a_verification_is_one_row_of_its_committed_token_and_its_drafts() {
    let mut scheduler = scheduler(&[(CacheGroupKind::Draft, BLOCK)]);
    scheduler.config.draft_tokens = 2;
    let mut verifying = request(1, (1..=8).collect(), 1, 8);
    verifying.token_ids_mut_for_test().push(50);
    *verifying.spec_token_ids_mut_for_test() = vec![61, 62, 63];
    verifying.set_draft_tokens_for_test(8);
    let mut batch = one(&mut scheduler, verifying, Phase::Verify, 3);

    let rows = &batch.columns.rows;
    assert_eq!(
        rows.calls[0].rows,
        0..1,
        "one row holds the token and its drafts"
    );
    assert_eq!(batch.columns.input_ids, vec![50, 61, 62]);
    assert_eq!(rows.positions, vec![8, 9, 10]);
    assert_eq!(rows.cache_positions, vec![8, 9, 10]);
    assert_eq!(rows.seq_lens, vec![11]);
    assert_eq!(rows.query_offsets, vec![0, 3]);
    assert_eq!(rows.logits_rows, vec![0]);
    assert_eq!(cell(&batch, commit::column::MODE, 0), commit::mode::VERIFY);
    assert_eq!(
        cell(&batch, commit::column::VISIBLE, 0),
        8,
        "the base its accepted count is added to"
    );
    assert_eq!(cell(&batch, commit::column::LOGICAL, 0), 8);
    assert_eq!(
        cell(&batch, commit::column::SAMPLING, 0),
        1,
        "the draws so far: the prompt's token"
    );
    assert_eq!(cell(&batch, commit::column::CACHE_LENGTH, 0), 0);
    assert_eq!(cell(&batch, commit::column::TASK, 0), 0);
    assert_eq!(
        batch.columns.drafts,
        vec![DraftWork {
            proposals: 2,
            lookahead: None,
            refill: None,
        }]
    );
    assert_eq!(batch.columns.draws[0].position, 11);

    scheduler.seal(&mut batch).unwrap();
    assert_eq!(batch.shape, Shape::prefill(1, 3, Variant::VerifySampled));

    // A verification of more drafts than the request holds is not stated.
    let mut more = self::batch(Phase::Verify);
    assert!(!scheduler.push_token_rows(&mut more, RequestId(1), Phase::Verify, 5));
    assert_eq!(more, self::batch(Phase::Verify));
}

#[test]
fn tasks_are_numbered_over_the_sampling_calls_only() {
    let mut scheduler = scheduler(&[]);
    // A chunk that ends no prompt, then two that end theirs.
    scheduler
        .requests
        .insert(RequestId(1), request(1, (1..=16).collect(), 1, 8));
    scheduler
        .requests
        .insert(RequestId(2), request(2, (1..=10).collect(), 2, 8));
    scheduler
        .requests
        .insert(RequestId(3), request(3, (1..=12).collect(), 3, 10));
    let mut batch = batch(Phase::Prefill);
    for id in 1..=3 {
        assert!(scheduler.push_token_rows(&mut batch, RequestId(id), Phase::Prefill, 2));
    }

    let column = |column| {
        (0..3)
            .map(|call| cell(&batch, column, call))
            .collect::<Vec<_>>()
    };
    assert_eq!(column(commit::column::TASK), vec![-1, 0, 1]);
    assert_eq!(column(commit::column::SLOT), vec![1, 2, 3]);
    assert_eq!(column(commit::column::CACHE_LENGTH), vec![10, 10, 12]);
    assert_eq!(batch.columns.commit.len(), COMMIT_FIELDS * 3);
    scheduler.seal(&mut batch).unwrap();
}

/// A request a group has not served starts its slot there: its penalties count the tokens it
/// generated before (on another group, on another engine before it resumed), a request whose
/// penalties count nothing starts at none, and the two ids before its row are its context.
#[test]
fn a_new_slot_counts_the_tokens_its_request_generated_before() {
    let mut scheduler = scheduler(&[]);
    let mut first = request(1, (1..=8).collect(), 4, 9);
    first.token_ids_mut_for_test().extend([42, 7]);
    first.attachments_mut_for_test()[0].3 = false;
    let mut second = request(2, (11..=18).collect(), 3, 8);
    second.token_ids_mut_for_test().push(43);
    second.attachments_mut_for_test()[0].3 = false;
    input(&mut second).sampling = neutral();
    scheduler.requests.insert(RequestId(1), first);
    scheduler.requests.insert(RequestId(2), second);

    let mut decode = batch(Phase::Decode);
    assert!(scheduler.push_token_rows(&mut decode, RequestId(1), Phase::Decode, 1));
    assert!(scheduler.push_token_rows(&mut decode, RequestId(2), Phase::Decode, 1));
    scheduler.seal(&mut decode).unwrap();
    assert_eq!(
        decode.new_slots,
        vec![
            NewSlot {
                slot: 3,
                history: Vec::new(),
                bias: Vec::new(),
                allowed: None,
                context: vec![17, 18],
            },
            NewSlot {
                slot: 4,
                history: vec![42, 7],
                bias: Vec::new(),
                allowed: None,
                context: vec![8, 42],
            },
        ],
        "slots in increasing order, each counting its own request's history"
    );

    // The group now serves request 1: its next row starts nothing.
    scheduler
        .requests
        .get_mut(&RequestId(1))
        .unwrap()
        .set_computed_tokens_for_test(10);
    let mut next = batch(Phase::Decode);
    assert!(scheduler.push_token_rows(&mut next, RequestId(1), Phase::Decode, 1));
    assert!(next.new_slots.is_empty());

    // A resumed request's generated tokens continue its prompt and count in its penalties;
    // before its first token it has no context, which the runner fills.
    let mut resumed = request(5, vec![1, 2, 3], 5, 0);
    input(&mut resumed).generated_token_ids = vec![5, 6];
    resumed.token_ids_mut_for_test().extend([5, 6]);
    resumed.set_prompt_tokens_for_test(5);
    resumed.attachments_mut_for_test()[0].3 = false;
    let batch = one(&mut scheduler, resumed, Phase::Prefill, 5);
    assert_eq!(batch.columns.input_ids, vec![1, 2, 3, 5, 6]);
    assert_eq!(batch.new_slots[0].history, vec![5, 6]);
    assert!(batch.new_slots[0].context.is_empty());
    assert_eq!(batch.columns.rows.logits_rows, vec![0]);
}

/// A request with a logit bias or an allowed set starts its slot's bias row in canonical
/// order and flags each of its rows; its rows ban the end-of-sequence token under its floor
/// and its bad words; a request with neither, beside it, states nothing, and a batch of such
/// requests alone states no adjustment.
#[test]
fn a_batch_states_the_logit_adjustments_its_requests_ask_for() {
    let mut scheduler = scheduler(&[]);
    let mut restricted = request(1, (1..=12).collect(), 3, 12);
    restricted.token_ids_mut_for_test().push(42);
    restricted.attachments_mut_for_test()[0].3 = false;
    input(&mut restricted).sampling = SamplingParams {
        // Out of order and repeated, as a client may send them.
        logit_bias: vec![(7, 1.5), (5, -2.0)],
        allowed_token_ids: Some(vec![7, 5, 7, 11]),
        min_tokens: 4,
        bad_words_ids: vec![vec![9]],
        ..sampling()
    };
    let mut plain = request(2, (1..=12).collect(), 4, 12);
    plain.token_ids_mut_for_test().push(43);
    plain.attachments_mut_for_test()[0].3 = false;
    scheduler.requests.insert(RequestId(1), restricted);
    scheduler.requests.insert(RequestId(2), plain);

    let mut batch = batch(Phase::Decode);
    assert!(scheduler.push_token_rows(&mut batch, RequestId(1), Phase::Decode, 1));
    assert!(scheduler.push_token_rows(&mut batch, RequestId(2), Phase::Decode, 1));
    scheduler.seal(&mut batch).unwrap();
    assert_eq!(batch.new_slots[0].bias, vec![(5, -2.0), (7, 1.5)]);
    assert_eq!(batch.new_slots[0].allowed, Some(vec![5, 7, 11]));
    assert_eq!(batch.new_slots[1].bias, Vec::new());
    assert_eq!(batch.columns.biased, vec![true, false]);
    assert_eq!(batch.columns.banned, vec![vec![EOS, 9], Vec::new()]);

    // Once the slot holds the row, the request still reads it, and starts nothing.
    let mut running = self::batch(Phase::Decode);
    assert!(scheduler.push_token_rows(&mut running, RequestId(1), Phase::Decode, 1));
    assert!(scheduler.push_token_rows(&mut running, RequestId(2), Phase::Decode, 1));
    assert!(running.new_slots.is_empty());
    assert_eq!(running.columns.biased, vec![true, false]);

    // Requests that ask for none of them state nothing.
    let mut quiet = self::batch(Phase::Decode);
    assert!(scheduler.push_token_rows(&mut quiet, RequestId(2), Phase::Decode, 1));
    assert!(quiet.columns.biased.is_empty() && quiet.columns.banned.is_empty());
}

/// A seeded request's draw is addressed by its seed and the position of the token it samples:
/// the same request under another identity draws the same value, and the next position
/// another.
#[test]
fn a_seeded_row_draws_at_its_seed_and_sampled_position() {
    let draw = |id: u64, position: u32| -> DrawAddress {
        let mut scheduler = scheduler(&[]);
        let mut decoding = request(id, (1..=position).collect(), 3, position);
        decoding.token_ids_mut_for_test().push(42);
        input(&mut decoding).sampling.seed = Some(7);
        one(&mut scheduler, decoding, Phase::Decode, 1)
            .columns
            .draws[0]
    };

    let at_twelve = draw(1, 12);
    // The decode of the token at position 12 samples position 13.
    assert_eq!(at_twelve.position, 13);
    assert_eq!(at_twelve.key, request_sampling_key(Some(7), 0, 0, 0));
    assert_eq!(draw(9, 12).uniform(), at_twelve.uniform());
    assert_ne!(draw(1, 13).uniform(), at_twelve.uniform());
}

/// An image block's rows sit in their chunk between the text around them: they embed no id,
/// take the cache positions after the text before them, rotate from the logical position
/// after it, and the text after them continues the image's span later.
#[test]
fn an_image_block_takes_cache_rows_and_its_span_of_positions() {
    let mut scheduler = scheduler(&[]);
    // Text 0..2, an image of four rows, text 2..5, an image of four rows, text 5..8: sixteen
    // cache positions, twelve logical ones.
    let mut context = request(1, (1..=8).collect(), 1, 6);
    input(&mut context).multimodal_inputs.images = vec![
        image(2, ImageEncoder::Vision, 4),
        image(5, ImageEncoder::Vision, 4),
    ];
    // One entry per cache position, each image row 0 (`Request::new`).
    *context.token_ids_mut_for_test() = vec![1, 2, 0, 0, 0, 0, 3, 4, 5, 0, 0, 0, 0, 6, 7, 8];
    context.set_prompt_tokens_for_test(16);
    *context.encodings_mut_for_test() = vec![(Key([1; 32]), Some(4)), (Key([2; 32]), Some(5))];
    let batch = one(&mut scheduler, context, Phase::Prefill, 10);

    assert_eq!(batch.columns.input_ids, vec![3, 4, 5, 0, 0, 0, 0, 6, 7, 8]);
    assert_eq!(
        batch.columns.rows.positions,
        vec![4, 5, 6, 7, 7, 7, 7, 9, 10, 11]
    );
    assert_eq!(
        batch.columns.rows.cache_positions,
        (6..16).collect::<Vec<i32>>()
    );
    assert_eq!(
        batch.columns.vision,
        vec![VisionRows {
            token: 3,
            rows: 4,
            start: 7,
            feature: 5,
        }]
    );
    assert_eq!(cell(&batch, commit::column::CACHE_LENGTH, 0), 16);
    assert_eq!(
        cell(&batch, commit::column::LOGICAL, 0),
        12,
        "the sampled token follows the image's span"
    );
    assert_eq!(batch.columns.draws[0].position, 12);

    // A chunk that ends inside the block, and a block whose encoder output has no position,
    // are no row.
    let mut cut = self::batch(Phase::Prefill);
    assert!(!scheduler.push_token_rows(&mut cut, RequestId(1), Phase::Prefill, 5));
    scheduler
        .requests
        .get_mut(&RequestId(1))
        .unwrap()
        .encodings_mut_for_test()[1]
        .1 = None;
    assert!(!scheduler.push_token_rows(&mut cut, RequestId(1), Phase::Prefill, 10));
    assert_eq!(cut, self::batch(Phase::Prefill));
}

/// A context that ends with an image block samples nothing from its prompt, and its first
/// decode writes the beginning-of-sequence token after the image's span.
#[test]
fn a_context_that_ends_with_an_image_decodes_from_its_first_token() {
    let mut scheduler = scheduler(&[]);
    let mut context = request(1, vec![1, 2, 3], 1, 0);
    input(&mut context).multimodal_inputs.images = vec![image(3, ImageEncoder::Vision, 2)];
    *context.token_ids_mut_for_test() = vec![1, 2, 3, 0, 0];
    context.set_prompt_tokens_for_test(5);
    *context.encodings_mut_for_test() = vec![(Key([1; 32]), Some(0))];
    let prefill = one(&mut scheduler, context, Phase::Prefill, 5);
    assert_eq!(prefill.columns.rows.logits_rows, vec![-1]);
    assert_eq!(cell(&prefill, commit::column::MODE, 0), commit::mode::CACHE);

    scheduler
        .requests
        .get_mut(&RequestId(1))
        .unwrap()
        .set_computed_tokens_for_test(5);
    let mut decode = batch(Phase::Decode);
    assert!(scheduler.push_token_rows(&mut decode, RequestId(1), Phase::Decode, 1));
    assert_eq!(decode.columns.input_ids, vec![i32::try_from(BOS).unwrap()]);
    assert_eq!(decode.columns.rows.positions, vec![5]);
    assert_eq!(decode.columns.rows.cache_positions, vec![5]);
    assert_eq!(decode.columns.draws[0].position, 6);

    // Its first sampled token follows the beginning-of-sequence token.
    let request = scheduler.requests.get_mut(&RequestId(1)).unwrap();
    request.token_ids_mut_for_test().push(70);
    request.set_computed_tokens_for_test(6);
    let mut next = batch(Phase::Decode);
    assert!(scheduler.push_token_rows(&mut next, RequestId(1), Phase::Decode, 1));
    assert_eq!(next.columns.input_ids, vec![70]);
    assert_eq!(next.columns.rows.positions, vec![6]);
}

/// A prefill that scores its prompt names, for each of its tokens, the prompt token after it:
/// the next input, then the next chunk's first, and nothing after the prompt's last; its
/// batch is served by the scoring variant. A prefill beside it that scores nothing names none,
/// and a batch of such prefills alone states no column.
#[test]
fn a_scored_prefill_names_the_prompt_token_after_each_of_its_tokens() {
    let mut scheduler = scheduler(&[]);
    let scored = |id, computed| {
        let mut scored = request(
            id,
            (11..=15).collect(),
            u32::try_from(id).unwrap(),
            computed,
        );
        input(&mut scored).sampling.return_prompt_logprobs = true;
        scored
    };
    scheduler.requests.insert(RequestId(1), scored(1, 0));
    scheduler.requests.insert(RequestId(2), scored(2, 3));
    scheduler
        .requests
        .insert(RequestId(3), request(3, vec![1, 1], 3, 0));
    let mut batch = batch(Phase::Prefill);
    assert!(scheduler.push_token_rows(&mut batch, RequestId(1), Phase::Prefill, 3));
    assert!(scheduler.push_token_rows(&mut batch, RequestId(2), Phase::Prefill, 2));
    assert!(scheduler.push_token_rows(&mut batch, RequestId(3), Phase::Prefill, 2));
    assert_eq!(batch.columns.targets, vec![12, 13, 14, 15, -1, -1, -1]);
    scheduler.seal(&mut batch).unwrap();
    assert_eq!(batch.shape.variant, Variant::PrefillScored);

    let mut unscored = self::batch(Phase::Prefill);
    assert!(scheduler.push_token_rows(&mut unscored, RequestId(3), Phase::Prefill, 2));
    assert!(unscored.columns.targets.is_empty());
    scheduler.seal(&mut unscored).unwrap();
    assert_eq!(unscored.shape.variant, Variant::PrefillOutput);
}

#[test]
fn a_row_states_its_sampling_parameters_in_the_samplers_order() {
    let mut scheduler = scheduler(&[]);
    let mut batch = one(
        &mut scheduler,
        request(1, (1..=4).collect(), 1, 0),
        Phase::Prefill,
        4,
    );
    assert_eq!(
        batch.columns.parameters,
        vec![0.5, 40.0, 0.9, 0.05, 1.1, 0.2, 0.3, 0.0],
        "temperature, top-k, top-p, min-p, repetition, frequency, presence"
    );
    scheduler.seal(&mut batch).unwrap();
    assert_eq!(
        (batch.shape.rows, batch.shape.tokens),
        (1, 4),
        "the shape's counts are the columns' own"
    );
}

/// One batch is served by one variant: greedily only when every row that samples is greedy,
/// with a draw as soon as one draws.
#[test]
fn a_batch_is_served_greedily_only_when_no_row_draws() {
    let variant = |phase: Phase, temperatures: &[f32]| {
        let mut scheduler = scheduler(&[(CacheGroupKind::Draft, BLOCK)]);
        scheduler.config.draft_tokens = 2;
        let mut batch = batch(phase);
        for (id, temperature) in (1..).zip(temperatures) {
            let mut decoding = request(id, (1..=8).collect(), u32::try_from(id).unwrap(), 8);
            decoding.token_ids_mut_for_test().push(9);
            input(&mut decoding).sampling.temperature = *temperature;
            scheduler.requests.insert(RequestId(id), decoding);
            assert!(scheduler.push_token_rows(&mut batch, RequestId(id), phase, 1));
        }
        scheduler.seal(&mut batch).unwrap();
        batch.shape.variant
    };

    assert_eq!(variant(Phase::Decode, &[0.0]), Variant::DecodeGreedy);
    assert_eq!(variant(Phase::Decode, &[0.5]), Variant::DecodeSampled);
    assert_eq!(variant(Phase::Decode, &[0.0, 0.5]), Variant::DecodeSampled);
    assert_eq!(variant(Phase::Verify, &[0.0, 0.0]), Variant::VerifyGreedy);
    assert_eq!(variant(Phase::Verify, &[0.0, 0.5]), Variant::VerifySampled);

    // A prefill whose prompt ending is greedy takes no draw, whatever its other rows state.
    let mut scheduler = scheduler(&[]);
    let mut ending = request(1, (1..=4).collect(), 1, 0);
    input(&mut ending).sampling.temperature = 0.0;
    scheduler.requests.insert(RequestId(1), ending);
    scheduler
        .requests
        .insert(RequestId(2), request(2, (1..=8).collect(), 2, 0));
    let mut batch = batch(Phase::Prefill);
    assert!(scheduler.push_token_rows(&mut batch, RequestId(1), Phase::Prefill, 4));
    assert!(scheduler.push_token_rows(&mut batch, RequestId(2), Phase::Prefill, 4));
    scheduler.seal(&mut batch).unwrap();
    assert_eq!(batch.shape.variant, Variant::PrefillGreedy);
}

/// A refill evaluates tokens the cache holds from the end of the draft cache: it writes no
/// cache position and samples nothing, and its draft work names where it starts and the token
/// after its last.
#[test]
fn a_refill_writes_no_cache_and_samples_nothing() {
    let mut scheduler = scheduler(&[(CacheGroupKind::Draft, BLOCK)]);
    scheduler.config.draft_tokens = 2;
    let mut refilling = request(1, (1..=8).collect(), 1, 10);
    refilling.token_ids_mut_for_test().extend([50, 51, 52]);
    refilling.set_draft_tokens_for_test(4);
    let mut batch = one(&mut scheduler, refilling, Phase::Refill, 4);

    assert_eq!(batch.columns.rows.calls[0].kind, Phase::Refill);
    assert_eq!(batch.columns.input_ids, vec![5, 6, 7, 8]);
    assert_eq!(batch.columns.rows.positions, vec![4, 5, 6, 7]);
    assert_eq!(batch.columns.rows.cache_positions, vec![-1; 4]);
    assert_eq!(batch.columns.rows.seq_lens, vec![8]);
    assert_eq!(batch.columns.rows.logits_rows, vec![-1]);
    assert_eq!(cell(&batch, commit::column::MODE, 0), commit::mode::CACHE);
    assert_eq!(
        cell(&batch, commit::column::CACHE_LENGTH, 0),
        10,
        "the target's cache is left as it is"
    );
    assert_eq!(cell(&batch, commit::column::TASK, 0), -1);
    assert_eq!(
        batch.columns.drafts,
        vec![DraftWork {
            proposals: 0,
            lookahead: Some(50),
            refill: Some(4),
        }]
    );
    scheduler.seal(&mut batch).unwrap();
    assert_eq!(batch.shape.variant, Variant::PrefillWrite);
}

/// The first row on a slot that continues from a cached prefix restores the checkpoint its
/// prefix ends at, naming it by the position of the block that ends at its boundary, and a
/// row keeps the state at the boundary it reaches: a prompt chunk at its last block
/// boundary, a decode only at a multiple of the state interval.
#[test]
fn a_state_group_restores_a_resumed_prefix_and_keeps_the_boundary_it_reaches() {
    let mut scheduler = scheduler(&[(CacheGroupKind::State, BLOCK)]);
    let mut resumed = request(1, (1..=18).collect(), 1, 8);
    resumed.attachments_mut_for_test()[0].3 = false;
    let mut short = request(2, (1..=18).collect(), 2, 4);
    short.attachments_mut_for_test()[0].3 = false;
    scheduler.requests.insert(RequestId(1), resumed);
    scheduler.requests.insert(RequestId(2), short);
    let mut batch = batch(Phase::Prefill);
    assert!(scheduler.push_token_rows(&mut batch, RequestId(1), Phase::Prefill, 8));
    assert!(scheduler.push_token_rows(&mut batch, RequestId(2), Phase::Prefill, 2));
    let copy = |slot, position| StateCopy { slot, position };
    assert_eq!(batch.columns.checkpoints, vec![16, 0]);
    assert_eq!(batch.columns.state_copies, vec![copy(1, 1), copy(2, 0)]);
    scheduler.seal(&mut batch).unwrap();

    // A slot that holds the state restores nothing.
    let held = one(
        &mut scheduler,
        request(3, (1..=18).collect(), 3, 8),
        Phase::Prefill,
        8,
    );
    assert_eq!(held.columns.checkpoints, vec![16]);
    assert!(held.columns.state_copies.is_empty());

    // A decode keeps the state at 256, the default interval, and not at 260.
    let decode = |scheduler: &mut Scheduler, id, at: u32| {
        let mut decoding = request(id, (1..=at).collect(), 4, at);
        decoding.token_ids_mut_for_test().push(42);
        one(scheduler, decoding, Phase::Decode, 1)
    };
    let kept = decode(&mut scheduler, 4, 255);
    assert_eq!(kept.columns.checkpoints, vec![256]);
    assert!(kept.columns.state_copies.is_empty());
    let passed = decode(&mut scheduler, 5, 259);
    assert!(passed.columns.checkpoints.is_empty() && passed.columns.state_copies.is_empty());

    // A prefix that ends inside a block has no checkpoint to restore.
    let mut inside = request(6, (1..=18).collect(), 6, 6);
    inside.attachments_mut_for_test()[0].3 = false;
    scheduler.requests.insert(RequestId(6), inside);
    let mut refused = self::batch(Phase::Prefill);
    assert!(!scheduler.push_token_rows(&mut refused, RequestId(6), Phase::Prefill, 4));
}

/// A call the request's state does not state appends nothing: a media phase as a token row,
/// a prefill past its prompt, a decode of more than one token, a request with no slot on the
/// group, and a video request.
#[test]
fn a_row_the_request_cannot_state_appends_nothing() {
    let mut scheduler = scheduler(&[]);
    scheduler
        .requests
        .insert(RequestId(1), request(1, (1..=8).collect(), 1, 4));
    scheduler
        .requests
        .insert(RequestId(2), request(2, (1..=8).collect(), 0, 4));
    scheduler.requests.insert(RequestId(3), video(3));

    let fresh = batch(Phase::Prefill);
    let mut batch = fresh.clone();
    for (id, phase, tokens) in [
        (1, Phase::Denoise, 1),
        (1, Phase::Prefill, 5),
        (1, Phase::Decode, 2),
        (2, Phase::Prefill, 2),
        (3, Phase::Prefill, 2),
    ] {
        assert!(!scheduler.push_token_rows(&mut batch, RequestId(id), phase, tokens));
    }
    assert!(!scheduler.push_media_row(&mut batch, RequestId(1), Phase::Denoise));
    assert_eq!(batch, fresh);
}

/// Video request `id` on slot 2 of group A: a video condition of two units with its audio
/// and vision patches, three media units.
fn video(id: u64) -> Request {
    let input = DiffusionRequest {
        trace: 0,
        request_id: RequestId(id),
        prompt_token_ids: vec![5, 6, 7],
        conditioning: proto::video::Conditions {
            prompt_tokens: 3,
            ..proto::video::Conditions::default()
        }
        .encode(),
        media: Vec::new(),
        conditions: vec![ConditionExtent {
            pixel_bytes: 300,
            audio_samples: 10,
            vision_patches: 4,
            vision_tokens: 2,
            latent_units: vec![6, 6],
            audio_rows: 3,
        }],
        priority: 0,
        sampling: DiffusionSamplingParams {
            num_frames: 9,
            video_units: 3,
            seed: 42,
            width: 64,
            height: 32,
            condition_rows: 15,
        },
        trajectory: Default::default(),
        encoder_inputs: None,
    };
    row(
        id,
        proto::request::Request::Diffusion(Box::new(input)),
        Vec::new(),
        0,
        2,
        0,
    )
}

/// A video request's media rows name the results their call reads, then those it writes, by
/// their positions in its product table, in the order its admission declared them (SD §2.3,
/// §3.3): the condition media, the vision pixels, the conditioning, both latents, the video
/// units, one splice tail and one encoded unit per unit, and the audio samples. No row names a
/// rank: a decode round covers a unit for each rank of the decoder group.
#[test]
fn a_video_requests_media_rows_name_what_they_read_then_write() {
    let mut scheduler = scheduler(&[]);
    let served = &scheduler.groups[0];
    let mut config = served.config_for_test().clone();
    let rank = config.ranks[0].clone();
    config.ranks.push(rank);
    let decoder = BlockConfig {
        distribution: Some(BlockDistribution::TemporalUnits),
        ..BlockConfig::parallel(vec![0, 1])
    };
    config.blocks.insert("video_decoder".to_owned(), decoder);
    // The group serves a video pipeline, whose blocks it places.
    let mut capacity = served.capacity_for_test().clone();
    capacity.pipeline = Some(testkit::layouts::pipeline());
    scheduler.groups[0] =
        crate::scheduler::WorkerGroup::new(config, capacity, served.layout_for_test().clone())
            .unwrap();
    scheduler.requests.insert(RequestId(1), video(1));

    // The row of the call `scheduled` counts of `phase`, with the calls `completed` counts.
    let media = |scheduler: &mut Scheduler, phase: Phase, scheduled: u32| -> MediaRow {
        let request = scheduler.requests.get_mut(&RequestId(1)).unwrap();
        request.scheduled_mut_for_test()[phase.index()] = scheduled;
        let mut batch = batch(phase);
        assert!(scheduler.push_media_row(&mut batch, RequestId(1), phase));
        batch.media.remove(0)
    };
    let named = |row: &MediaRow| (row.results.clone(), row.reads);

    assert_eq!(
        named(&media(&mut scheduler, Phase::MediaRead, 0)),
        (vec![0, 1, 2], 0)
    );
    // The text encoding computes the vision features from the patches it reads; the latent
    // preparation encodes the condition latents from the media it reads beside the
    // conditioning, each read named in the order of the products' classes.
    assert_eq!(
        named(&media(&mut scheduler, Phase::TextEncode, 0)),
        (vec![2, 3], 1)
    );
    assert_eq!(
        named(&media(&mut scheduler, Phase::LatentPrepare, 0)),
        (vec![0, 1, 3], 3)
    );

    // The last of the four denoising steps writes the final latents.
    let step = media(&mut scheduler, Phase::Denoise, 0);
    assert_eq!(
        (step.step, step.steps, named(&step)),
        (0, 4, (Vec::new(), 0))
    );
    let last = media(&mut scheduler, Phase::Denoise, 3);
    assert_eq!((last.step, named(&last)), (3, (vec![4, 5], 0)));

    // The decoder's two ranks take one unit each of a round: the first round decodes units 0
    // and 1 and writes both tails; the second decodes unit 2 after reading unit 1's tail.
    let first = media(&mut scheduler, Phase::VideoDecode, 0);
    assert_eq!(
        (named(&first), first.unit, first.rank),
        ((vec![4, 6, 7, 8], 1), 0, None)
    );
    let second = media(&mut scheduler, Phase::VideoDecode, 1);
    assert_eq!(
        (named(&second), second.unit, second.rank),
        ((vec![4, 8, 6, 9], 2), 2, None)
    );
    // An encode round writes the encoded unit of each unit of its round.
    let encode = media(&mut scheduler, Phase::VideoEncode, 0);
    assert_eq!(
        (named(&encode), encode.unit, encode.rank),
        ((vec![6, 10, 11], 1), 0, None)
    );
    let encode = media(&mut scheduler, Phase::VideoEncode, 1);
    assert_eq!(
        (named(&encode), encode.unit, encode.rank),
        ((vec![6, 12], 1), 2, None)
    );
    assert_eq!(
        named(&media(&mut scheduler, Phase::AudioDecode, 0)),
        (vec![5, 13], 1)
    );
    assert_eq!(
        named(&media(&mut scheduler, Phase::AudioEncode, 0)),
        (vec![13], 1)
    );

    // A muxing call hands over the encoded units of the encode round it follows; the last
    // hands none and reads nothing.
    scheduler
        .requests
        .get_mut(&RequestId(1))
        .unwrap()
        .completed_mut_for_test()[Phase::VideoEncode.index()] = 2;
    let handing = media(&mut scheduler, Phase::Mux, 1);
    assert_eq!((handing.rounds, named(&handing)), (1, (vec![12], 1)));
    let last = media(&mut scheduler, Phase::Mux, 2);
    assert_eq!((last.rounds, named(&last)), (0, (Vec::new(), 0)));

    // A text encoding reads its prompt as one row of token columns.
    let mut text = batch(Phase::TextEncode);
    assert!(scheduler.push_media_row(&mut text, RequestId(1), Phase::TextEncode));
    assert_eq!(text.columns.input_ids, vec![5, 6, 7]);
    assert_eq!(text.columns.rows.positions, vec![0, 1, 2]);
    assert_eq!(text.columns.rows.seq_lens, vec![3]);
    assert_eq!(text.columns.rows.logits_rows, vec![2]);

    // A denoising batch states its request's extent, by which its bucket is found.
    let mut denoise = batch(Phase::Denoise);
    assert!(scheduler.push_media_row(&mut denoise, RequestId(1), Phase::Denoise));
    scheduler.seal(&mut denoise).unwrap();
    assert_eq!(
        denoise.shape,
        Shape {
            rows: 1,
            tokens: 0,
            variant: Variant::Denoise,
            extent: Extent::Request {
                frames: 9,
                width: 64,
                height: 32,
                text_rows: 3,
                condition_rows: 15,
            },
        }
    );
}

/// A token request's image encoding carries its image and writes the encoder output of its
/// next encoder block, which the request does not hold yet, by its position in the request's
/// encoder-output table: encoder input `i`'s at position `i` (SD §4.2).
#[test]
fn a_chat_images_encoding_writes_its_encoder_output() {
    let mut scheduler = scheduler(&[]);
    let mut chat = request(1, vec![1, 2, 3], 1, 0);
    input(&mut chat).multimodal_inputs.images = vec![
        image(0, ImageEncoder::Vision, 4),
        image(2, ImageEncoder::Latent, 4),
    ];
    *chat.encodings_mut_for_test() = vec![(Key([1; 32]), None), (Key([2; 32]), None)];
    scheduler.requests.insert(RequestId(1), chat);

    let mut batch = batch(Phase::VisionEncode);
    assert!(!scheduler.push_media_row(&mut batch, RequestId(1), Phase::LatentEncode));
    assert!(scheduler.push_media_row(&mut batch, RequestId(1), Phase::VisionEncode));
    let row = &batch.media[0];
    assert_eq!(row.image.as_deref(), Some(&b"image"[..]));
    assert_eq!((row.slot, row.results.clone(), row.reads), (1, vec![0], 0));
    scheduler.seal(&mut batch).unwrap();
    assert_eq!(batch.shape.variant, Variant::ConditionEncode);
    assert_eq!(batch.shape.extent, Extent::None);

    scheduler
        .requests
        .get_mut(&RequestId(1))
        .unwrap()
        .set_encoded_inputs_for_test(1);
    let mut latent = self::batch(Phase::LatentEncode);
    assert!(scheduler.push_media_row(&mut latent, RequestId(1), Phase::LatentEncode));
    assert_eq!(latent.media[0].results, vec![1]);
}

/// A bad word bans its last token exactly where the history ends with its prefix, the history
/// being the generated tokens and then the drafts; a single-token word bans its token always,
/// and the `min_tokens` floor bans the end-of-sequence tokens until the floor is met.
#[test]
fn a_bad_word_bans_its_last_token_where_its_prefix_ends_the_history() {
    let sampling = SamplingParams {
        bad_words_ids: vec![vec![4], vec![7, 8, 9]],
        min_tokens: 3,
        ..SamplingParams::default()
    };
    let eos = [EOS];
    // Under the floor: the end-of-sequence token and the single-token word.
    assert_eq!(banned_tokens(&sampling, &eos, &[1], 1, &[]), vec![EOS, 4]);
    // At the floor, with the three-token word's prefix ending the generated tokens.
    assert_eq!(
        banned_tokens(&sampling, &eos, &[1, 7, 8], 3, &[]),
        vec![4, 9]
    );
    // The prefix across the generated tokens and the drafts, and in the drafts alone.
    assert_eq!(banned_tokens(&sampling, &eos, &[1, 7], 3, &[8]), vec![4, 9]);
    assert_eq!(banned_tokens(&sampling, &eos, &[1], 3, &[7, 8]), vec![4, 9]);
    // A prefix the history does not end with bans nothing more; the drafts count toward the
    // floor.
    assert_eq!(banned_tokens(&sampling, &eos, &[7, 8], 2, &[5]), vec![4]);
    assert_eq!(banned_tokens(&sampling, &eos, &[1], 1, &[5]), vec![EOS, 4]);
}
