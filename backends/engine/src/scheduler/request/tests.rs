use std::collections::BTreeMap;
use std::time::Instant;

use crate::batch::{Shape, StepMode};
use proto::config::{KvCacheConfig, WorkerGroupConfig};
use proto::request::{
    CacheResume, FinishReason, GenerationFeatures, GenerationLimits, GenerationRequest,
    ImageEncoder, ImageEncoderInput, ImageInput, RequestId, SamplingParams, StopReason,
};
use storage::Key;
use storage::runtime::{self, GroupId};

use super::super::tests::bench;
use super::super::{Capacity, WorkerGroup};
use super::{Blocks, Request, RequestStatus};

/// The event window a test's consumer states in its welcome.
const WINDOW: std::num::NonZeroU32 = std::num::NonZeroU32::new(64).unwrap();

/// The most drafts a verification of a running request carries: its deployment's.
const DRAFT_LIMIT: u32 = 16;

const EOS: u32 = 2;

/// A token request of `prompt` that may generate `max` tokens.
fn tokens(prompt: &[u32], max: usize) -> GenerationRequest {
    GenerationRequest {
        trace: 0,
        request_id: RequestId(7),
        prompt_token_ids: prompt.to_vec(),
        multimodal_inputs: Default::default(),
        sampling: SamplingParams::default(),
        max_und_tokens: max,
        stop_strings: Vec::new(),
        stop_token_ids: Vec::new(),
        priority: 0,
        cache: Default::default(),
        include_stop_token: false,
        generated_token_ids: Vec::new(),
        adapter: 0,
        transfer: false,
        lend: None,
    }
}

/// An image at prompt position `position` whose encoder of `kind` writes `rows` rows.
fn image(position: u32, kind: ImageEncoder, rows: u32) -> ImageInput {
    ImageInput {
        digest: [position as u8; 32],
        encoded: b"image".to_vec(),
        position,
        num_positions: 1,
        encoders: vec![ImageEncoderInput {
            encoder: kind,
            num_cache_tokens: Some(rows),
            max_cache_tokens: None,
            height: None,
            width: None,
        }],
    }
}

/// Group `id` serving `functions`, with `window` calls of a request unresolved at once and
/// prefill buckets of up to `chunk` tokens.
fn group(id: u8, functions: &[&str], window: u32, chunk: u32) -> WorkerGroup {
    let configs = WorkerGroupConfig::data_parallel(
        &["localhost".to_owned()],
        proto::config::DeviceKind::Cpu,
        1,
        1,
        2,
        BTreeMap::new(),
    );
    let functions: BTreeMap<String, u32> = functions
        .iter()
        .map(|name| ((*name).to_owned(), 16))
        .collect();
    let capacity = Capacity {
        functions,
        slots: 16,
        kv_cache: Some(KvCacheConfig::default()),
        buckets: vec![Shape::prefill(4, chunk, StepMode::PREFILL_OUTPUT)],
        max_model_len: 4096,
        bos_token_id: 1,
        eos_token_ids: vec![EOS],
        token_history: 0,
        feature_bytes: 0,
        encoder_identity: String::new(),
        call_window: window,
        cache_groups: Vec::new(),
        seeds: Vec::new(),
        ..Capacity::default()
    };
    let layout = runtime::Group {
        id: GroupId(id),
        memory: format!("memory-{id}"),
        slots: 0,
        regions: Vec::new(),
        receives: Vec::new(),
        parts: Vec::new(),
    };
    WorkerGroup::new(configs[0].clone(), capacity, layout).unwrap()
}

/// `request`, admitted with every function on group 0.
fn running(request: GenerationRequest) -> Request {
    let mut request = Request::new(request.into(), 3, Instant::now(), WINDOW, DRAFT_LIMIT);
    request.status = RequestStatus::Running;
    for function in [
        "prefill",
        "decode",
        "verify",
        "refill",
        "encode_image",
        "encode_latent",
    ] {
        request.placement.insert(function.to_owned(), GroupId(0));
    }
    request
}

/// Schedules `calls` calls of `function` without completing them; a prefill or decode computes
/// its tokens when scheduled, and a decode's or a verification's stay in flight.
fn schedule(request: &mut Request, function: &str, calls: u32, tokens: u32) {
    *request.scheduled.entry(function.to_owned()).or_default() += calls;
    request.num_computed_tokens += tokens;
    if matches!(function, "decode" | "verify") {
        request.num_tokens_in_flight += tokens;
    }
}

/// Commits `generated` output tokens.
fn generate(request: &mut Request, generated: &[u32]) {
    request.token_ids.extend_from_slice(generated);
    request.num_computed_tokens = request.token_ids.len() as u32;
}

/// A resumed request's generated tokens continue its prompt and its generated count; a
/// request is named for its continuation by the epoch and its id unless it carries a name.
#[test]
fn a_resumed_request_continues_its_prompt_and_its_generated_count() {
    let mut input = tokens(&[1, 2, 3], 10);
    input.generated_token_ids = vec![7, 8];
    let request = Request::new(input.into(), 3, Instant::now(), WINDOW, 0);

    assert_eq!(request.token_ids, [1, 2, 3, 7, 8]);
    assert_eq!(request.num_prompt_tokens, 5);
    assert_eq!(request.generated(), 2);
    assert!(request.resumes() && request.queued);
    assert_eq!(request.event_credit, 64);
    let resume = request
        .generation()
        .and_then(|request| request.cache.resume);
    assert_eq!(
        resume,
        Some(CacheResume {
            epoch: 3,
            request_id: 7,
            num_computed_tokens: 0,
        })
    );

    let mut named = tokens(&[1], 4);
    let carried = CacheResume {
        epoch: 1,
        request_id: 5,
        num_computed_tokens: 0,
    };
    named.cache.resume = Some(carried);
    let request = Request::new(named.into(), 3, Instant::now(), WINDOW, 0);
    assert!(!request.resumes());
    let resume = request
        .generation()
        .and_then(|request| request.cache.resume);
    assert_eq!(resume, Some(carried));
}

/// An image's block takes its rows in the context before the prompt token at its position.
#[test]
fn image_blocks_take_their_rows_in_the_context() {
    let mut input = tokens(&[1, 2, 3, 4], 4);
    input.multimodal_inputs.images = vec![
        image(2, ImageEncoder::Vision, 3),
        image(2, ImageEncoder::Latent, 2),
    ];
    let request = Request::new(input.into(), 0, Instant::now(), WINDOW, 0);

    assert_eq!(request.token_ids, [1, 2, 0, 0, 0, 0, 0, 3, 4]);
    assert_eq!(request.num_prompt_tokens, 9);
    let spans: Vec<(u32, u32)> = request
        .image_spans()
        .map(|(start, rows, _, _)| (start, rows))
        .collect();
    assert_eq!(spans, [(2, 3), (5, 2)]);
}

/// The stop rules in order: a stop token over the `min_tokens` floor, the token limit
/// whatever the floor, an end-of-sequence token over the floor unless ignored; what of them
/// is published.
#[test]
fn stop_conditions_follow_their_order_and_the_floor() {
    let mut input = tokens(&[1], 4);
    input.stop_token_ids = vec![9];
    input.sampling.min_tokens = 2;
    let mut request = running(input);

    generate(&mut request, &[9]);
    assert_eq!(request.check_stop(9, &[EOS]), None, "under the floor");
    assert_eq!(request.check_stop(EOS, &[EOS]), None, "under the floor");

    generate(&mut request, &[5, 6]);
    let stop = Some((FinishReason::Stop, Some(StopReason::Token(9))));
    assert_eq!(request.check_stop(9, &[EOS]), stop);
    assert_eq!(
        request.check_stop(EOS, &[EOS]),
        Some((FinishReason::Eos, None))
    );
    assert_eq!(request.check_stop(5, &[EOS]), None);

    generate(&mut request, &[5]);
    assert_eq!(
        request.check_stop(9, &[EOS]),
        stop,
        "a stop token comes first"
    );
    let limit = Some((FinishReason::MaxTokens, None));
    assert_eq!(request.check_stop(5, &[EOS]), limit);
    assert_eq!(request.check_stop(EOS, &[EOS]), limit);

    assert!(request.publishes(5, None, &[EOS]));
    assert!(!request.publishes(9, stop.as_ref(), &[EOS]));
    assert!(request.publishes(5, limit.as_ref(), &[EOS]));
    assert!(request.publishes(EOS, limit.as_ref(), &[EOS]));
    assert!(!request.publishes(EOS, Some(&(FinishReason::Eos, None)), &[EOS]));

    let mut input = tokens(&[1], 4);
    input.stop_token_ids = vec![9];
    input.include_stop_token = true;
    input.sampling.ignore_eos = true;
    let mut request = running(input);
    generate(&mut request, &[9]);
    assert!(request.publishes(9, stop.as_ref(), &[EOS]));
    assert_eq!(request.check_stop(EOS, &[EOS]), None, "ignored");
}

/// The credit covers the bound of every call in flight, the terminal's reserve and the next
/// call's bound: 4 for a decode, 4 and one per draft for a verification.
#[test]
fn the_window_reserves_the_bounds_of_calls_in_flight_and_the_terminal() {
    let mut request = running(tokens(&[1], 8));
    request.event_credit = 13;
    assert!(request.has_event_room("decode"));
    assert!(!request.has_event_room("verify"), "2 + 4 + 16 > 13");

    schedule(&mut request, "decode", 1, 1);
    assert!(request.has_event_room("decode"), "4 + 2 + 4 <= 13");
    schedule(&mut request, "decode", 1, 1);
    assert!(!request.has_event_room("decode"), "8 + 2 + 4 > 13");

    request.completed.insert("decode".to_owned(), 2);
    request.event_credit = 22;
    assert!(request.has_event_room("verify"));
}

/// A decode pipelines behind its prompt's last chunk and its decodes within the group's call
/// window, and not with a multi-token bad word, near its token limit, behind another call, or
/// under stop strings with a window of unacknowledged outputs.
#[test]
fn a_decode_pipelines_within_the_call_window() {
    let groups = [group(0, &["prefill", "decode"], 2, 64)];
    let mut input = tokens(&[1, 2, 3], 8);
    input.stop_strings = vec!["end".to_owned()];
    let mut request = running(input);
    assert!(request.ready("prefill", &groups));
    assert!(
        !request.ready("decode", &groups),
        "the prompt is not computed"
    );

    schedule(&mut request, "prefill", 1, 3);
    assert!(request.ready("decode", &groups));
    assert!(!request.ready("prefill", &groups));
    schedule(&mut request, "decode", 1, 1);
    assert!(
        !request.ready("decode", &groups),
        "two calls fill the window"
    );
    request.completed.insert("prefill".to_owned(), 1);
    assert!(request.ready("decode", &groups));

    // Two outputs the daemon's decoder has not passed fill the window of a request with stop
    // strings.
    request.completed.insert("decode".to_owned(), 1);
    generate(&mut request, &[5, 6]);
    assert!(!request.ready("decode", &groups));
    request.num_acknowledged_tokens = 1;
    assert!(request.ready("decode", &groups));
    assert_eq!(request.ready_functions(&groups).next(), Some("decode"));

    // The calls in flight would reach the limit of 8 with the 2 generated tokens.
    schedule(&mut request, "decode", 5, 5);
    request.num_acknowledged_tokens = 2;
    assert!(!request.ready("decode", &groups));

    let mut input = tokens(&[1], 8);
    input.sampling.bad_words_ids = vec![vec![4, 5]];
    let mut request = running(input);
    schedule(&mut request, "prefill", 1, 1);
    assert!(!request.ready("decode", &groups), "a multi-token word");
    request.completed.insert("prefill".to_owned(), 1);
    assert!(request.ready("decode", &groups));
    request.status = RequestStatus::WaitingForRemoteKvs;
    assert!(!request.ready("decode", &groups));
}

/// A request that transfers computes its prompt and is given no decode or verification
/// after it, behind its prompt's last chunk or once that chunk's output arrived, so that it
/// becomes idle and lends its KV; one that does not transfer pipelines its decode.
#[test]
fn a_request_that_transfers_decodes_nothing() {
    for functions in [
        &["prefill", "decode"][..],
        &["prefill", "decode", "verify", "refill"],
    ] {
        let groups = [group(0, functions, 2, 64)];
        let mut input = tokens(&[1, 2, 3], 8);
        input.transfer = true;
        let mut request = running(input);
        assert!(request.ready("prefill", &groups));

        schedule(&mut request, "prefill", 1, 3);
        assert!(!request.ready("decode", &groups));
        request.completed.insert("prefill".to_owned(), 1);
        request.token_ids.push(5);
        assert!(request.idle());
        assert!(!request.ready("decode", &groups));
        assert!(!request.ready("verify", &groups));
    }

    let groups = [group(0, &["prefill", "decode"], 2, 64)];
    let mut request = running(tokens(&[1, 2, 3], 8));
    schedule(&mut request, "prefill", 1, 3);
    assert!(request.ready("decode", &groups));
}

/// A speculating deployment verifies instead of decoding, behind the verifications in flight up
/// to the request's window, and refills a draft cache that does not cover the computed tokens; a
/// refill is never the request's named function.
#[test]
fn a_speculating_request_pipelines_its_verifications_and_refills_its_drafts() {
    let functions = ["prefill", "decode", "verify", "refill"];
    let groups = [group(0, &functions, 2, 64)];
    let mut request = running(tokens(&[1, 2, 3], 8));
    generate(&mut request, &[]);

    assert!(!request.ready("decode", &groups));
    assert!(request.ready("verify", &groups));
    assert!(request.ready("refill", &groups), "no draft entries yet");
    assert_eq!(
        request.ready_functions(&groups).collect::<Vec<_>>(),
        ["verify"]
    );

    request.num_draft_tokens = 3;
    assert!(!request.ready("refill", &groups));
    schedule(&mut request, "verify", 1, 2);
    assert!(request.ready("verify", &groups), "one in flight of a window of 2");
    schedule(&mut request, "verify", 1, 2);
    assert!(!request.ready("verify", &groups), "the window is full");
}

/// A verification computes the deployment's drafts while the draft cache covers the landed
/// tokens, held to one fewer than the tokens left after the steps in flight at their bound and
/// to the positions the `min_tokens` floor bans alike; a request that bans words verifies none.
#[test]
fn drafts_are_bounded_by_the_tokens_left_and_the_floor() {
    let mut input = tokens(&[1], 8);
    input.sampling.min_tokens = 4;
    let mut request = running(input);
    generate(&mut request, &[4]);

    request.num_draft_tokens = 0;
    assert_eq!(request.drafts(), 0, "the draft cache is behind");
    request.num_draft_tokens = request.num_computed_tokens;
    // One generated of a floor of 4: positions 2 and 3 are banned alike, 4 is not.
    assert_eq!(request.drafts(), 2);

    generate(&mut request, &[4, 4, 4]);
    request.num_draft_tokens = request.num_computed_tokens;
    assert_eq!(
        request.drafts(),
        request.draft_limit.min(3),
        "4 generated of 8"
    );

    // A verification in flight at its bound leaves fewer tokens to generate.
    request.num_tokens_in_flight = 2;
    request.num_computed_tokens += 2;
    assert_eq!(request.drafts(), 1, "4 generated and 2 in flight of 8");

    let mut input = tokens(&[1], 8);
    input.sampling.bad_words_ids = vec![vec![6, 9]];
    let mut request = running(input);
    generate(&mut request, &[4]);
    request.num_draft_tokens = request.num_computed_tokens;
    assert_eq!(
        request.drafts(),
        0,
        "the device's drafts may complete a banned word"
    );
}

/// A row waits for a verification in flight only when the bans it states depend on how many
/// tokens that verification commits: across the `min_tokens` floor, or with banned words.
#[test]
fn bans_wait_for_a_verification_that_may_cross_the_floor() {
    let mut input = tokens(&[1], 16);
    input.sampling.min_tokens = 3;
    let mut request = running(input);
    generate(&mut request, &[4]);
    assert!(!request.bans_await_landing(), "nothing in flight");

    schedule(&mut request, "verify", 1, 4);
    assert!(
        request.bans_await_landing(),
        "1 generated, up to 5 in flight, floor 3"
    );

    let mut input = tokens(&[1], 16);
    input.sampling.min_tokens = 1;
    let mut request = running(input);
    generate(&mut request, &[4]);
    schedule(&mut request, "verify", 1, 4);
    assert!(!request.bans_await_landing(), "the floor is reached");
}

/// A refill starts where the draft cache ends when the state checkpoint there is kept, from
/// 0 otherwise, and a chunk that stops short ends on a checkpoint boundary.
#[test]
fn a_refill_continues_from_a_kept_checkpoint_in_whole_blocks() {
    let mut request = running(tokens(&[1; 300], 8));
    request.num_computed_tokens = 300;
    request.num_draft_tokens = 128;
    request.blocks = vec![Blocks {
        first: 1,
        shared: 2,
        end: 2,
        asked: 2,
    }];
    let state = Some((0, 64));

    assert_eq!(request.refill_start(state), 128);
    assert_eq!(request.refill_chunk(100, state), 64);
    assert_eq!(request.refill_chunk(1000, state), 172);
    assert_eq!(request.refill_chunk(50, state), 0);
    assert_eq!(request.refill_chunk(100, None), 100);

    request.blocks[0].first = 2;
    assert_eq!(request.refill_start(state), 0);
    assert_eq!(request.refill_chunk(100, state), 64);
}

/// A chunk takes a vision block whole when the limit holds it or the block starts it, and
/// ends before a block it cannot take or whose output the request lacks; a latent block is a
/// chunk of its own.
#[test]
fn a_chunk_takes_vision_blocks_whole_or_ends_before_them() {
    let mut input = tokens(&[1; 10], 4);
    input.multimodal_inputs.images = vec![
        image(4, ImageEncoder::Vision, 3),
        image(8, ImageEncoder::Vision, 4),
        image(9, ImageEncoder::Latent, 2),
    ];
    let mut request = running(input);
    let held = |index: usize| (Key([index as u8; 32]), Some(index as u32));
    request.encodings = vec![held(0), held(1), held(2)];

    // Text 0..4, block 4..7, text 7..11, block 11..15, text 15..16, block 16..18, text 18..19.
    assert_eq!(request.num_prompt_tokens, 19);
    assert_eq!(request.clip_to_images(5), 4);
    assert_eq!(request.clip_to_images(8), 8);
    assert_eq!(request.clip_to_images(12), 11);
    assert_eq!(request.clip_to_images(19), 16, "before the latent block");

    request.num_computed_tokens = 4;
    assert_eq!(
        request.clip_to_images(2),
        3,
        "a block that starts the chunk"
    );
    request.num_computed_tokens = 16;
    assert_eq!(request.clip_to_images(3), 2, "a latent block alone");

    request.encodings[1].1 = None;
    request.num_computed_tokens = 7;
    assert_eq!(request.clip_to_images(10), 4);
}

/// An image is encoded before the chunk that reaches it, within the widest chunk of the text
/// computed, and the prefill waits only for a block at its start; the encodings counted stay
/// as they complete.
#[test]
fn an_image_is_encoded_ahead_of_the_chunk_that_reaches_it() {
    let groups = [group(0, &["prefill", "decode", "encode_image"], 2, 8)];
    let mut input = tokens(&[1; 20], 4);
    input.multimodal_inputs.images = vec![image(12, ImageEncoder::Vision, 3)];
    let mut request = running(input);

    assert_eq!(request.needed("encode_image"), 1);
    assert!(
        !request.ready("encode_image", &groups),
        "beyond the widest chunk"
    );
    assert!(request.ready("prefill", &groups));
    assert_eq!(request.clip_to_images(20), 12);

    schedule(&mut request, "prefill", 1, 8);
    request.completed.insert("prefill".to_owned(), 1);
    assert!(request.ready("encode_image", &groups));
    assert_eq!(
        request.ready_functions(&groups).next(),
        Some("encode_image")
    );

    schedule(&mut request, "prefill", 1, 4);
    request.completed.insert("prefill".to_owned(), 2);
    assert!(
        !request.ready("prefill", &groups),
        "the block lacks its output"
    );

    schedule(&mut request, "encode_image", 1, 0);
    assert!(!request.ready("encode_image", &groups));
    request.completed.insert("encode_image".to_owned(), 1);
    request.encodings = vec![(Key([0; 32]), Some(0))];
    assert_eq!(request.needed("encode_image"), 1);
    assert!(!request.ready("encode_image", &groups));
    assert!(request.ready("prefill", &groups));
}

/// A token request is refused, with its message, when no group holds a KV cache, when one
/// prefill cannot write its vision blocks within a step, when the groups do not serve what it
/// needs, and beyond the generation limits.
#[test]
fn a_token_request_is_validated_against_the_deployment() {
    let mut bench = bench(1024);
    let scheduler = &mut bench.scheduler;
    let mut input = tokens(&[1; 6], 4);
    input.multimodal_inputs.images = vec![image(2, ImageEncoder::Vision, 4)];
    let request = proto::request::Request::from(input.clone());

    assert_eq!(
        scheduler.validate(&request),
        Err("generation request requires worker KV resources".to_owned())
    );

    scheduler.groups[0].capacity.kv_cache = Some(KvCacheConfig::default());
    scheduler.config.max_num_batched_tokens = 8;
    assert_eq!(
        scheduler.validate(&request),
        Err(
            "a 10-token context, whose 4 tokens of input image vision block are written \
             whole by one context prefill, exceeds the 8-token step budget"
                .to_owned()
        )
    );

    scheduler.config.max_num_batched_tokens = 10;
    assert_eq!(
        scheduler.validate(&request),
        Err(
            "generation request requires worker feature `runtime_und_execution`, but the \
             worker does not support it"
                .to_owned()
        )
    );

    scheduler.limits = GenerationLimits {
        features: GenerationFeatures::all(),
        max_vit_grid_tokens: 64,
        max_vision_feature_bytes: 1 << 20,
        encoder_cache_entries: 4,
        ..GenerationLimits::default()
    };
    assert_eq!(scheduler.validate(&request), Ok(()));

    input.sampling.return_logprobs = true;
    input.sampling.n_logprobs = 5;
    assert_eq!(
        scheduler.validate(&input.into()),
        Err(
            "invalid generation resource requirements: requested logprobs of 5, which is \
             greater than max allowed: 0"
                .to_owned()
        )
    );
}
