use std::borrow::Cow;
use std::collections::BTreeMap;
use std::time::Instant;

use crate::batch::cache::ContextPolicy;
use crate::batch::philox::{DrawAddress, request_sampling_key};
use crate::batch::{
    Batch, BatchId, Columns, DraftWork, Extent, NewSlot, Row, Shape, StateCopy, StepMode,
    VisionRows,
};
use proto::request::{
    GenerationRequest, ImageEncoder, ImageEncoderInput, ImageInput, RequestId, SamplingParams,
};
use storage::Key;
use storage::runtime::{GroupId, OwnerId};
use uniserve::sampling::commit::{self, COMMIT_FIELDS};

use super::super::tests::bench;
use super::super::{Request, RequestStatus, Scheduler};
use super::banned_tokens;

const A: GroupId = GroupId(0);
const BOS: u32 = 151;
const EOS: u32 = 2;
/// Tokens per block of every cache group.
const BLOCK: u32 = 4;

/// A scheduler whose groups serve a model with a full-attention cache group of blocks of four
/// tokens, then `groups`.
fn scheduler(groups: &[(ContextPolicy, u32)]) -> Scheduler {
    let mut scheduler = bench(1024).scheduler;
    for group in &mut scheduler.groups {
        let capacity = &mut group.capacity;
        // A group that holds a cache states its deployment's cache configuration, the
        // default's here.
        capacity.kv_cache = Some(proto::config::KvCacheConfig::default());
        capacity.cache_groups = [(ContextPolicy::append(), BLOCK)]
            .into_iter()
            .chain(groups.iter().copied())
            .collect();
        capacity.bos_token_id = BOS;
        capacity.eos_token_ids = vec![EOS];
        capacity.token_history = 2;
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
    let now = Instant::now();
    Request {
        id: RequestId(id),
        input,
        arrival: now,
        status: RequestStatus::Running,
        placement: BTreeMap::from([
            ("prefill".to_owned(), A),
            ("decode".to_owned(), A),
            ("verify".to_owned(), A),
            ("refill".to_owned(), A),
            ("encode_image".to_owned(), A),
            ("encode_latent".to_owned(), A),
        ]),
        attachments: vec![(A, OwnerId(id), slot, true)],
        scheduled: BTreeMap::new(),
        completed: BTreeMap::new(),
        plan: None,
        early: Vec::new(),
        blocks: Vec::new(),
        queued: false,
        pending: 0,
        token_ids,
        num_prompt_tokens: prompt_tokens,
        num_computed_tokens: computed,
        num_tokens_in_flight: 0,
        num_cached_tokens: 0,
        num_host_tokens: 0,
        listing: 0,
        keys: Vec::new(),
        spec_token_ids: Vec::new(),
        num_draft_tokens: 0,
        live: 0,
        live_asked: 0,
        num_encoded_inputs: 0,
        encodings: Vec::new(),
        unpinned: Vec::new(),
        crossings: Vec::new(),
        num_acknowledged_tokens: 0,
        terminal: None,
        event_credit: 64,
        event_window: 64,
        draft_limit: 0,
        last_progress: now,
        callable: true,
        path: None,
    }
}

/// The token request a test changes.
fn input(request: &mut Request) -> &mut GenerationRequest {
    match &mut request.input {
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

/// An empty batch of `function` on group A.
fn batch(function: &'static str) -> Batch {
    Batch {
        id: BatchId(1),
        group: A,
        function: Cow::Borrowed(function),
        kernels: 0,
        schedule: 0,
        revision: 0,
        copy_budget: proto::config::DEFAULT_COPY_BUDGET,
        shape: Shape::decode(0, true),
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

/// A batch of one row of `function` and `tokens` tokens for `request`.
fn one(scheduler: &mut Scheduler, request: Request, function: &'static str, tokens: u32) -> Batch {
    let id = request.id;
    scheduler.requests.insert(id, request);
    let mut batch = batch(function);
    assert!(scheduler.push_token_rows(&mut batch, id, function, tokens));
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
    let mut batch = batch("prefill");
    assert!(scheduler.push_token_rows(&mut batch, RequestId(1), "prefill", 4));
    assert!(scheduler.push_token_rows(&mut batch, RequestId(2), "prefill", 2));

    let rows = &batch.columns.rows;
    let row = |slot, rows| Row {
        slot,
        function: Cow::Borrowed("prefill"),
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
    assert_eq!(batch.shape, Shape::prefill(2, 6, StepMode::PREFILL_OUTPUT));
}

#[test]
fn a_prefill_that_samples_installs_its_token_at_the_host_coordinates() {
    let mut scheduler = scheduler(&[]);
    let batch = one(
        &mut scheduler,
        request(1, (1..=12).collect(), 1, 8),
        "prefill",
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
    let mut batch = one(&mut scheduler, chunk, "prefill", 2);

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
    assert_eq!(batch.shape.mode, StepMode::PREFILL_WRITE);
}

#[test]
fn a_decode_advances_its_own_slot_and_states_only_its_task() {
    let mut scheduler = scheduler(&[]);
    let mut decoding = request(1, (1..=12).collect(), 3, 12);
    decoding.token_ids.push(42);
    let mut batch = one(&mut scheduler, decoding, "decode", 1);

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
    assert_eq!(batch.shape, Shape::decode(1, false));
}

/// A decode behind one in flight reads the token its slot sampled last, and its floor of
/// `min_tokens` counts the decode in flight.
#[test]
fn a_pipelined_decode_reads_the_token_its_slot_sampled_last() {
    let mut scheduler = scheduler(&[]);
    let mut decoding = request(1, (1..=12).collect(), 1, 12);
    decoding.token_ids.push(42);
    input(&mut decoding).sampling.min_tokens = 2;
    let first = one(&mut scheduler, decoding, "decode", 1);
    assert_eq!(first.columns.banned, vec![vec![EOS]]);

    let request = scheduler.requests.get_mut(&RequestId(1)).unwrap();
    request.num_computed_tokens = 13;
    request.num_tokens_in_flight = 1;
    request.scheduled.insert("decode".to_owned(), 1);
    let mut second = batch("decode");
    assert!(scheduler.push_token_rows(&mut second, RequestId(1), "decode", 1));
    assert_eq!(second.columns.input_ids, vec![-1]);
    assert_eq!(second.columns.rows.positions, vec![13]);
    assert_eq!(second.columns.rows.cache_positions, vec![13]);
    assert!(second.columns.banned.is_empty());
    scheduler.seal(&mut second).unwrap();
}

#[test]
fn a_verification_is_one_row_of_its_committed_token_and_its_drafts() {
    let mut scheduler = scheduler(&[(ContextPolicy::optional_lookahead(), BLOCK)]);
    scheduler.config.draft_tokens = 2;
    let mut verifying = request(1, (1..=8).collect(), 1, 8);
    verifying.token_ids.push(50);
    verifying.spec_token_ids = vec![61, 62, 63];
    verifying.num_draft_tokens = 8;
    let mut batch = one(&mut scheduler, verifying, "verify", 3);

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
    assert_eq!(batch.shape, Shape::verify(1, 3, false));

    // A verification of more drafts than the host read back computes its slot's proposals on
    // the device: the host stages none past those it holds.
    let mut more = self::batch("verify");
    assert!(scheduler.push_token_rows(&mut more, RequestId(1), "verify", 5));
    assert_eq!(more.columns.input_ids, vec![50, 61, 62, 63, -1]);
    assert_eq!(more.columns.rows.positions, vec![8, 9, 10, 11, 12]);
}

/// A verification behind one in flight continues its slot's progress on the device: its first
/// token is still on the device, and its positions are the bound the step before it may reach.
#[test]
fn a_verification_behind_one_in_flight_is_stated_at_the_bound() {
    let mut scheduler = scheduler(&[(ContextPolicy::optional_lookahead(), BLOCK)]);
    scheduler.config.draft_tokens = 2;
    let mut verifying = request(1, (1..=8).collect(), 1, 8);
    verifying.token_ids.push(50);
    verifying.num_draft_tokens = 9;
    let first = one(&mut scheduler, verifying, "verify", 3);
    assert_eq!(first.columns.input_ids, vec![50, -1, -1]);

    let request = scheduler.requests.get_mut(&RequestId(1)).unwrap();
    request.num_computed_tokens = 11;
    request.num_tokens_in_flight = 3;
    request.scheduled.insert("verify".to_owned(), 1);
    let mut second = batch("verify");
    assert!(scheduler.push_token_rows(&mut second, RequestId(1), "verify", 3));
    assert_eq!(second.columns.input_ids, vec![-1, -1, -1]);
    assert_eq!(second.columns.rows.positions, vec![11, 12, 13]);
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
    let mut batch = batch("prefill");
    for id in 1..=3 {
        assert!(scheduler.push_token_rows(&mut batch, RequestId(id), "prefill", 2));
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
    first.token_ids.extend([42, 7]);
    first.attachments[0].3 = false;
    let mut second = request(2, (11..=18).collect(), 3, 8);
    second.token_ids.push(43);
    second.attachments[0].3 = false;
    input(&mut second).sampling = neutral();
    scheduler.requests.insert(RequestId(1), first);
    scheduler.requests.insert(RequestId(2), second);

    let mut decode = batch("decode");
    assert!(scheduler.push_token_rows(&mut decode, RequestId(1), "decode", 1));
    assert!(scheduler.push_token_rows(&mut decode, RequestId(2), "decode", 1));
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
        .num_computed_tokens = 10;
    let mut next = batch("decode");
    assert!(scheduler.push_token_rows(&mut next, RequestId(1), "decode", 1));
    assert!(next.new_slots.is_empty());

    // A resumed request's generated tokens continue its prompt and count in its penalties;
    // before its first token it has no context, which the runner fills.
    let mut resumed = request(5, vec![1, 2, 3], 5, 0);
    input(&mut resumed).generated_token_ids = vec![5, 6];
    resumed.token_ids.extend([5, 6]);
    resumed.num_prompt_tokens = 5;
    resumed.attachments[0].3 = false;
    let batch = one(&mut scheduler, resumed, "prefill", 5);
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
    restricted.token_ids.push(42);
    restricted.attachments[0].3 = false;
    input(&mut restricted).sampling = SamplingParams {
        // Out of order and repeated, as a client may send them.
        logit_bias: vec![(7, 1.5), (5, -2.0)],
        allowed_token_ids: Some(vec![7, 5, 7, 11]),
        min_tokens: 4,
        bad_words_ids: vec![vec![9]],
        ..sampling()
    };
    let mut plain = request(2, (1..=12).collect(), 4, 12);
    plain.token_ids.push(43);
    plain.attachments[0].3 = false;
    scheduler.requests.insert(RequestId(1), restricted);
    scheduler.requests.insert(RequestId(2), plain);

    let mut batch = batch("decode");
    assert!(scheduler.push_token_rows(&mut batch, RequestId(1), "decode", 1));
    assert!(scheduler.push_token_rows(&mut batch, RequestId(2), "decode", 1));
    scheduler.seal(&mut batch).unwrap();
    assert_eq!(batch.new_slots[0].bias, vec![(5, -2.0), (7, 1.5)]);
    assert_eq!(batch.new_slots[0].allowed, Some(vec![5, 7, 11]));
    assert_eq!(batch.new_slots[1].bias, Vec::new());
    assert_eq!(batch.columns.biased, vec![true, false]);
    assert_eq!(batch.columns.banned, vec![vec![EOS, 9], Vec::new()]);

    // Once the slot holds the row, the request still reads it, and starts nothing.
    let mut running = self::batch("decode");
    assert!(scheduler.push_token_rows(&mut running, RequestId(1), "decode", 1));
    assert!(scheduler.push_token_rows(&mut running, RequestId(2), "decode", 1));
    assert!(running.new_slots.is_empty());
    assert_eq!(running.columns.biased, vec![true, false]);

    // Requests that ask for none of them state nothing.
    let mut quiet = self::batch("decode");
    assert!(scheduler.push_token_rows(&mut quiet, RequestId(2), "decode", 1));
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
        decoding.token_ids.push(42);
        input(&mut decoding).sampling.seed = Some(7);
        one(&mut scheduler, decoding, "decode", 1).columns.draws[0]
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
    context.token_ids = vec![1, 2, 0, 0, 0, 0, 3, 4, 5, 0, 0, 0, 0, 6, 7, 8];
    context.num_prompt_tokens = 16;
    context.encodings = vec![(Key([1; 32]), Some(4)), (Key([2; 32]), Some(5))];
    let batch = one(&mut scheduler, context, "prefill", 10);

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
    let mut cut = self::batch("prefill");
    assert!(!scheduler.push_token_rows(&mut cut, RequestId(1), "prefill", 5));
    scheduler.requests.get_mut(&RequestId(1)).unwrap().encodings[1].1 = None;
    assert!(!scheduler.push_token_rows(&mut cut, RequestId(1), "prefill", 10));
    assert_eq!(cut, self::batch("prefill"));
}

/// A context that ends with an image block samples nothing from its prompt, and its first
/// decode writes the beginning-of-sequence token after the image's span.
#[test]
fn a_context_that_ends_with_an_image_decodes_from_its_first_token() {
    let mut scheduler = scheduler(&[]);
    let mut context = request(1, vec![1, 2, 3], 1, 0);
    input(&mut context).multimodal_inputs.images = vec![image(3, ImageEncoder::Vision, 2)];
    context.token_ids = vec![1, 2, 3, 0, 0];
    context.num_prompt_tokens = 5;
    context.encodings = vec![(Key([1; 32]), Some(0))];
    let prefill = one(&mut scheduler, context, "prefill", 5);
    assert_eq!(prefill.columns.rows.logits_rows, vec![-1]);
    assert_eq!(cell(&prefill, commit::column::MODE, 0), commit::mode::CACHE);

    scheduler
        .requests
        .get_mut(&RequestId(1))
        .unwrap()
        .num_computed_tokens = 5;
    let mut decode = batch("decode");
    assert!(scheduler.push_token_rows(&mut decode, RequestId(1), "decode", 1));
    assert_eq!(decode.columns.input_ids, vec![i32::try_from(BOS).unwrap()]);
    assert_eq!(decode.columns.rows.positions, vec![5]);
    assert_eq!(decode.columns.rows.cache_positions, vec![5]);
    assert_eq!(decode.columns.draws[0].position, 6);

    // Its first sampled token follows the beginning-of-sequence token.
    let request = scheduler.requests.get_mut(&RequestId(1)).unwrap();
    request.token_ids.push(70);
    request.num_computed_tokens = 6;
    let mut next = batch("decode");
    assert!(scheduler.push_token_rows(&mut next, RequestId(1), "decode", 1));
    assert_eq!(next.columns.input_ids, vec![70]);
    assert_eq!(next.columns.rows.positions, vec![6]);
}

/// A prefill that scores its prompt names, for each of its tokens, the prompt token after it:
/// the next input, then the next chunk's first, and nothing after the prompt's last; its
/// batch is served by the scoring mode. A prefill beside it that scores nothing names none,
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
    let mut batch = batch("prefill");
    assert!(scheduler.push_token_rows(&mut batch, RequestId(1), "prefill", 3));
    assert!(scheduler.push_token_rows(&mut batch, RequestId(2), "prefill", 2));
    assert!(scheduler.push_token_rows(&mut batch, RequestId(3), "prefill", 2));
    assert_eq!(batch.columns.targets, vec![12, 13, 14, 15, -1, -1, -1]);
    scheduler.seal(&mut batch).unwrap();
    assert_eq!(batch.shape.mode, StepMode::PREFILL_SCORED);

    let mut unscored = self::batch("prefill");
    assert!(scheduler.push_token_rows(&mut unscored, RequestId(3), "prefill", 2));
    assert!(unscored.columns.targets.is_empty());
    scheduler.seal(&mut unscored).unwrap();
    assert_eq!(unscored.shape.mode, StepMode::PREFILL_OUTPUT);
}

#[test]
fn a_row_states_its_sampling_parameters_in_the_samplers_order() {
    let mut scheduler = scheduler(&[]);
    let mut batch = one(
        &mut scheduler,
        request(1, (1..=4).collect(), 1, 0),
        "prefill",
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

/// One batch is served by one mode: greedily only when every row that samples is greedy,
/// with a draw as soon as one draws.
#[test]
fn a_batch_is_served_greedily_only_when_no_row_draws() {
    let mode = |function: &'static str, temperatures: &[f32]| {
        let mut scheduler = scheduler(&[(ContextPolicy::optional_lookahead(), BLOCK)]);
        scheduler.config.draft_tokens = 2;
        let mut batch = batch(function);
        for (id, temperature) in (1..).zip(temperatures) {
            let mut decoding = request(id, (1..=8).collect(), u32::try_from(id).unwrap(), 8);
            decoding.token_ids.push(9);
            input(&mut decoding).sampling = SamplingParams {
                temperature: *temperature,
                ..neutral()
            };
            scheduler.requests.insert(RequestId(id), decoding);
            assert!(scheduler.push_token_rows(&mut batch, RequestId(id), function, 1));
        }
        scheduler.seal(&mut batch).unwrap();
        batch.shape.mode
    };

    assert_eq!(mode("decode", &[0.0]), StepMode::DECODE_GREEDY);
    assert_eq!(mode("decode", &[0.5]), StepMode::DECODE_SAMPLED);
    assert_eq!(mode("decode", &[0.0, 0.5]), StepMode::DECODE_SAMPLED);
    assert_eq!(mode("verify", &[0.0, 0.0]), StepMode::VERIFY_GREEDY);
    assert_eq!(mode("verify", &[0.0, 0.5]), StepMode::VERIFY_SAMPLED);

    // A temperature-0 row that carries logit-shaping penalties routes to the sampled mode
    // so full-vocab shaping still runs deterministically.
    let mut penalized_sched = scheduler(&[]);
    let mut penalized = request(1, (1..=8).collect(), 1, 8);
    penalized.token_ids.push(9);
    input(&mut penalized).sampling.temperature = 0.0;
    penalized_sched.requests.insert(RequestId(1), penalized);
    let mut penalized_batch = batch("decode");
    assert!(penalized_sched.push_token_rows(&mut penalized_batch, RequestId(1), "decode", 1));
    penalized_sched.seal(&mut penalized_batch).unwrap();
    assert_eq!(penalized_batch.shape.mode, StepMode::DECODE_SAMPLED);

    // A prefill whose prompt ending is greedy takes no draw, whatever its other rows state.
    let mut scheduler = scheduler(&[]);
    let mut ending = request(1, (1..=4).collect(), 1, 0);
    input(&mut ending).sampling = SamplingParams {
        temperature: 0.0,
        ..neutral()
    };
    scheduler.requests.insert(RequestId(1), ending);
    scheduler
        .requests
        .insert(RequestId(2), request(2, (1..=8).collect(), 2, 0));
    let mut batch = batch("prefill");
    assert!(scheduler.push_token_rows(&mut batch, RequestId(1), "prefill", 4));
    assert!(scheduler.push_token_rows(&mut batch, RequestId(2), "prefill", 4));
    scheduler.seal(&mut batch).unwrap();
    assert_eq!(batch.shape.mode, StepMode::PREFILL_GREEDY);
}

/// A refill evaluates tokens the cache holds from the end of the draft cache: it writes no
/// cache position and samples nothing, and its draft work names where it starts and the token
/// after its last.
#[test]
fn a_refill_writes_no_cache_and_samples_nothing() {
    let mut scheduler = scheduler(&[(ContextPolicy::optional_lookahead(), BLOCK)]);
    scheduler.config.draft_tokens = 2;
    let mut refilling = request(1, (1..=8).collect(), 1, 10);
    refilling.token_ids.extend([50, 51, 52]);
    refilling.num_draft_tokens = 4;
    let mut batch = one(&mut scheduler, refilling, "refill", 4);

    assert_eq!(batch.columns.rows.calls[0].function, "refill");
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
    assert_eq!(batch.shape.mode, StepMode::PREFILL_WRITE);
}

/// The first row on a slot that continues from a cached prefix restores the checkpoint its
/// prefix ends at, naming it by the position of the block that ends at its boundary, and a
/// row keeps the state at the boundary it reaches: a prompt chunk at its last block
/// boundary, a decode only at a multiple of the state interval.
#[test]
fn a_state_group_restores_a_resumed_prefix_and_keeps_the_boundary_it_reaches() {
    let mut scheduler = scheduler(&[(ContextPolicy::overwrite(), BLOCK)]);
    let mut resumed = request(1, (1..=18).collect(), 1, 8);
    resumed.attachments[0].3 = false;
    let mut short = request(2, (1..=18).collect(), 2, 4);
    short.attachments[0].3 = false;
    scheduler.requests.insert(RequestId(1), resumed);
    scheduler.requests.insert(RequestId(2), short);
    let mut batch = batch("prefill");
    assert!(scheduler.push_token_rows(&mut batch, RequestId(1), "prefill", 8));
    assert!(scheduler.push_token_rows(&mut batch, RequestId(2), "prefill", 2));
    let copy = |slot, position| StateCopy { slot, position };
    assert_eq!(batch.columns.checkpoints, vec![16, 0]);
    assert_eq!(batch.columns.state_copies, vec![copy(1, 1), copy(2, 0)]);
    scheduler.seal(&mut batch).unwrap();

    // A slot that holds the state restores nothing.
    let held = one(
        &mut scheduler,
        request(3, (1..=18).collect(), 3, 8),
        "prefill",
        8,
    );
    assert_eq!(held.columns.checkpoints, vec![16]);
    assert!(held.columns.state_copies.is_empty());

    // A decode keeps the state at 256, the default interval, and not at 260.
    let decode = |scheduler: &mut Scheduler, id, at: u32| {
        let mut decoding = request(id, (1..=at).collect(), 4, at);
        decoding.token_ids.push(42);
        one(scheduler, decoding, "decode", 1)
    };
    let kept = decode(&mut scheduler, 4, 255);
    assert_eq!(kept.columns.checkpoints, vec![256]);
    assert!(kept.columns.state_copies.is_empty());
    let passed = decode(&mut scheduler, 5, 259);
    assert!(passed.columns.checkpoints.is_empty() && passed.columns.state_copies.is_empty());

    // A prefix that ends inside a block has no checkpoint to restore.
    let mut inside = request(6, (1..=18).collect(), 6, 6);
    inside.attachments[0].3 = false;
    scheduler.requests.insert(RequestId(6), inside);
    let mut refused = self::batch("prefill");
    assert!(!scheduler.push_token_rows(&mut refused, RequestId(6), "prefill", 4));
}

/// A call the request's state does not state appends nothing: a non-token function as a token
/// row, a prefill past its prompt, a decode of more than one token, and a request with no slot
/// on the group.
#[test]
fn a_row_the_request_cannot_state_appends_nothing() {
    let mut scheduler = scheduler(&[]);
    scheduler
        .requests
        .insert(RequestId(1), request(1, (1..=8).collect(), 1, 4));
    scheduler
        .requests
        .insert(RequestId(2), request(2, (1..=8).collect(), 0, 4));

    let fresh = batch("prefill");
    let mut batch = fresh.clone();
    for (id, function, tokens) in [
        (1, "denoise", 1),
        (1, "prefill", 5),
        (1, "decode", 2),
        (2, "prefill", 2),
    ] {
        assert!(!scheduler.push_token_rows(&mut batch, RequestId(id), function, tokens));
    }
    assert!(!scheduler.push_media_row(&mut batch, RequestId(1), "denoise"));
    assert_eq!(batch, fresh);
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
    chat.encodings = vec![(Key([1; 32]), None), (Key([2; 32]), None)];
    scheduler.requests.insert(RequestId(1), chat);

    let mut batch = batch("encode_image");
    assert!(!scheduler.push_media_row(&mut batch, RequestId(1), "encode_latent"));
    assert!(scheduler.push_media_row(&mut batch, RequestId(1), "encode_image"));
    let row = &batch.media[0];
    assert_eq!(row.image.as_deref(), Some(&b"image"[..]));
    assert_eq!((row.slot, row.results.clone(), row.reads), (1, vec![0], 0));
    scheduler.seal(&mut batch).unwrap();
    assert_eq!(batch.shape.function, "encode_image");
    assert_eq!(batch.shape.mode, StepMode::HOST);
    assert_eq!(batch.shape.extent, Extent::None);

    scheduler
        .requests
        .get_mut(&RequestId(1))
        .unwrap()
        .num_encoded_inputs = 1;
    let mut latent = self::batch("encode_latent");
    assert!(scheduler.push_media_row(&mut latent, RequestId(1), "encode_latent"));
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
