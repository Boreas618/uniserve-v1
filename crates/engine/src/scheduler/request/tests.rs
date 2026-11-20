use std::collections::BTreeMap;
use std::time::Instant;

use crate::batch::{Phase, Shape, Variant};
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

/// Group `id` serving `phases`, with `window` calls of a request unresolved at once and
/// prefill buckets of up to `chunk` tokens.
fn group(id: u8, phases: &[Phase], window: u32, chunk: u32) -> WorkerGroup {
    let configs = WorkerGroupConfig::data_parallel(
        &["localhost".to_owned()],
        proto::config::DeviceKind::Cpu,
        1,
        1,
        2,
        BTreeMap::new(),
    );
    let capacity = Capacity {
        phases: phases.iter().map(|phase| 1 << phase.index()).sum(),
        slots: 16,
        kv_cache: Some(KvCacheConfig::default()),
        buckets: vec![Shape::prefill(4, chunk, Variant::PrefillOutput)],
        rows: [16; Phase::COUNT],
        max_model_len: 4096,
        denoise_steps: 0,
        bos_token_id: 1,
        eos_token_ids: vec![EOS],
        token_history: 0,
        feature_bytes: 0,
        encoder_identity: String::new(),
        latent_seed: 0,
        media_bytes: Vec::new(),
        pipeline: None,
        call_window: window,
        cache_groups: Vec::new(),
        seeds: Vec::new(),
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

/// `request`, admitted with every phase on group 0.
fn running(request: GenerationRequest) -> Request {
    let mut request = Request::new(request.into(), 3, Instant::now(), WINDOW, DRAFT_LIMIT, 0);
    request.set_status_for_test(RequestStatus::Running);
    request.set_all_placements_for_test([Some(GroupId(0)); Phase::COUNT]);
    request
}

/// Schedules `calls` calls of `phase` without completing them; a prefill or decode computes
/// its tokens when scheduled.
fn schedule(request: &mut Request, phase: Phase, calls: u32, tokens: u32) {
    let before = request.scheduled_count(phase);
    request.set_scheduled_for_test(phase, before + calls);
    request.set_computed_tokens_for_test(request.num_computed_tokens() + tokens);
}

/// Commits `generated` output tokens.
fn generate(request: &mut Request, generated: &[u32]) {
    request
        .token_ids_mut_for_test()
        .extend_from_slice(generated);
    let len = request.token_count() as u32;
    request.set_computed_tokens_for_test(len);
}

#[test]
fn a_resumed_request_continues_its_prompt_and_its_generated_count() {
    let mut input = tokens(&[1, 2, 3], 10);
    input.generated_token_ids = vec![7, 8];
    let request = Request::new(input.into(), 3, Instant::now(), WINDOW, 0, 0);

    assert_eq!(request.all_tokens(), [1, 2, 3, 7, 8]);
    assert_eq!(request.num_prompt_tokens(), 5);
    assert_eq!(request.generated(), 2);
    assert!(request.resumes() && request.is_queued());
    assert_eq!(request.event_credit(), 64);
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
    let request = Request::new(named.into(), 3, Instant::now(), WINDOW, 0, 0);
    assert!(!request.resumes());
    let resume = request
        .generation()
        .and_then(|request| request.cache.resume);
    assert_eq!(resume, Some(carried));
}

#[test]
fn image_blocks_take_their_rows_in_the_context() {
    let mut input = tokens(&[1, 2, 3, 4], 4);
    input.multimodal_inputs.images = vec![
        image(2, ImageEncoder::Vision, 3),
        image(2, ImageEncoder::Latent, 2),
    ];
    let request = Request::new(input.into(), 0, Instant::now(), WINDOW, 0, 0);

    assert_eq!(request.all_tokens(), [1, 2, 0, 0, 0, 0, 0, 3, 4]);
    assert_eq!(request.num_prompt_tokens(), 9);
    let spans: Vec<(u32, u32)> = request
        .image_spans()
        .map(|(start, rows, _, _)| (start, rows))
        .collect();
    assert_eq!(spans, [(2, 3), (5, 2)]);
}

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

#[test]
fn the_window_reserves_the_bounds_of_calls_in_flight_and_the_terminal() {
    let mut request = running(tokens(&[1], 8));
    request.set_event_credit_for_test(13);
    assert!(request.has_event_room(Phase::Decode));
    assert!(!request.has_event_room(Phase::Verify), "2 + 4 + 16 > 13");

    schedule(&mut request, Phase::Decode, 1, 1);
    assert!(request.has_event_room(Phase::Decode), "4 + 2 + 4 <= 13");
    schedule(&mut request, Phase::Decode, 1, 1);
    assert!(!request.has_event_room(Phase::Decode), "8 + 2 + 4 > 13");

    request.set_completed_for_test(Phase::Decode, 2);
    request.set_event_credit_for_test(22);
    assert!(request.has_event_room(Phase::Verify));
}

#[test]
fn a_decode_pipelines_within_the_call_window() {
    let groups = [group(0, &[Phase::Prefill, Phase::Decode], 2, 64)];
    let mut input = tokens(&[1, 2, 3], 8);
    input.stop_strings = vec!["end".to_owned()];
    let mut request = running(input);
    assert!(request.ready(Phase::Prefill, &groups));
    assert!(
        !request.ready(Phase::Decode, &groups),
        "the prompt is not computed"
    );

    schedule(&mut request, Phase::Prefill, 1, 3);
    assert!(request.ready(Phase::Decode, &groups));
    assert!(!request.ready(Phase::Prefill, &groups));
    schedule(&mut request, Phase::Decode, 1, 1);
    assert!(
        !request.ready(Phase::Decode, &groups),
        "two calls fill the window"
    );
    request.set_completed_for_test(Phase::Prefill, 1);
    assert!(request.ready(Phase::Decode, &groups));

    request.set_completed_for_test(Phase::Decode, 1);
    generate(&mut request, &[5, 6]);
    assert!(!request.ready(Phase::Decode, &groups));
    request.set_acknowledged_tokens_for_test(1);
    assert!(request.ready(Phase::Decode, &groups));
    assert_eq!(request.ready_phases(&groups).next(), Some(Phase::Decode));

    schedule(&mut request, Phase::Decode, 5, 5);
    request.set_acknowledged_tokens_for_test(2);
    assert!(!request.ready(Phase::Decode, &groups));

    let mut input = tokens(&[1], 8);
    input.sampling.bad_words_ids = vec![vec![4, 5]];
    let mut request = running(input);
    schedule(&mut request, Phase::Prefill, 1, 1);
    assert!(!request.ready(Phase::Decode, &groups), "a multi-token word");
    request.set_completed_for_test(Phase::Prefill, 1);
    assert!(request.ready(Phase::Decode, &groups));
    request.set_status_for_test(RequestStatus::WaitingForRemoteKvs);
    assert!(!request.ready(Phase::Decode, &groups));
}

#[test]
fn a_request_that_transfers_decodes_nothing() {
    for phases in [
        &[Phase::Prefill, Phase::Decode][..],
        &[Phase::Prefill, Phase::Decode, Phase::Verify, Phase::Refill],
    ] {
        let groups = [group(0, phases, 2, 64)];
        let mut input = tokens(&[1, 2, 3], 8);
        input.transfer = true;
        let mut request = running(input);
        assert!(request.ready(Phase::Prefill, &groups));

        schedule(&mut request, Phase::Prefill, 1, 3);
        assert!(!request.ready(Phase::Decode, &groups));
        request.set_completed_for_test(Phase::Prefill, 1);
        request.token_ids_mut_for_test().push(5);
        assert!(request.idle());
        assert!(!request.ready(Phase::Decode, &groups));
        assert!(!request.ready(Phase::Verify, &groups));
    }

    let groups = [group(0, &[Phase::Prefill, Phase::Decode], 2, 64)];
    let mut request = running(tokens(&[1, 2, 3], 8));
    schedule(&mut request, Phase::Prefill, 1, 3);
    assert!(request.ready(Phase::Decode, &groups));
}

#[test]
fn a_speculating_request_verifies_alone_and_refills_its_drafts() {
    let phases = [Phase::Prefill, Phase::Decode, Phase::Verify, Phase::Refill];
    let groups = [group(0, &phases, 2, 64)];
    let mut request = running(tokens(&[1, 2, 3], 8));
    generate(&mut request, &[]);

    assert!(!request.ready(Phase::Decode, &groups));
    assert!(request.ready(Phase::Verify, &groups));
    assert!(
        request.ready(Phase::Refill, &groups),
        "no draft entries yet"
    );
    assert_eq!(
        request.ready_phases(&groups).collect::<Vec<_>>(),
        [Phase::Verify]
    );

    request.set_draft_tokens_for_test(3);
    assert!(!request.ready(Phase::Refill, &groups));
    schedule(&mut request, Phase::Verify, 1, 2);
    assert!(!request.ready(Phase::Verify, &groups));
}

#[test]
fn drafts_stop_where_the_banned_tokens_change() {
    let mut input = tokens(&[1], 8);
    input.sampling.min_tokens = 3;
    input.sampling.bad_words_ids = vec![vec![6, 9]];
    let mut request = running(input);
    generate(&mut request, &[4]);
    *request.spec_token_ids_mut_for_test() = vec![5, 6, 7, 8];

    assert_eq!(request.drafts(&[EOS]), 0, "the draft cache is behind");
    let computed = request.num_computed_tokens();
    request.set_draft_tokens_for_test(computed);
    assert_eq!(request.banned(&[EOS], 0, &[5]), [EOS]);
    assert_eq!(request.banned(&[EOS], 0, &[5, 6]), [9]);
    assert_eq!(request.drafts(&[EOS]), 1);

    *request.spec_token_ids_mut_for_test() = vec![5, 5, 5, 5];
    generate(&mut request, &[4, 4]);
    let computed = request.num_computed_tokens();
    request.set_draft_tokens_for_test(computed);
    assert_eq!(request.drafts(&[EOS]), 4);
    generate(&mut request, &[4, 4, 4]);
    let computed = request.num_computed_tokens();
    request.set_draft_tokens_for_test(computed);
    assert_eq!(request.drafts(&[EOS]), 1, "6 generated of 8");
}

#[test]
fn a_refill_continues_from_a_kept_checkpoint_in_whole_blocks() {
    let mut request = running(tokens(&[1; 300], 8));
    request.set_computed_tokens_for_test(300);
    request.set_draft_tokens_for_test(128);
    request.set_blocks_for_test(vec![Blocks {
        first: 1,
        shared: 2,
        end: 2,
        asked: 2,
    }]);
    let state = Some((0, 64));

    assert_eq!(request.refill_start(state), 128);
    assert_eq!(request.refill_chunk(100, state), 64);
    assert_eq!(request.refill_chunk(1000, state), 172);
    assert_eq!(request.refill_chunk(50, state), 0);
    assert_eq!(request.refill_chunk(100, None), 100);

    request.blocks_mut_for_test()[0].first = 2;
    assert_eq!(request.refill_start(state), 0);
    assert_eq!(request.refill_chunk(100, state), 64);
}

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
    *request.encodings_mut_for_test() = vec![held(0), held(1), held(2)];

    assert_eq!(request.num_prompt_tokens(), 19);
    assert_eq!(request.clip_to_images(5), 4);
    assert_eq!(request.clip_to_images(8), 8);
    assert_eq!(request.clip_to_images(12), 11);
    assert_eq!(request.clip_to_images(19), 16, "before the latent block");

    request.set_computed_tokens_for_test(4);
    assert_eq!(
        request.clip_to_images(2),
        3,
        "a block that starts the chunk"
    );
    request.set_computed_tokens_for_test(16);
    assert_eq!(request.clip_to_images(3), 2, "a latent block alone");

    request.encodings_mut_for_test()[1].1 = None;
    request.set_computed_tokens_for_test(7);
    assert_eq!(request.clip_to_images(10), 4);
}

#[test]
fn an_image_is_encoded_ahead_of_the_chunk_that_reaches_it() {
    let groups = [group(
        0,
        &[Phase::Prefill, Phase::Decode, Phase::VisionEncode],
        2,
        8,
    )];
    let mut input = tokens(&[1; 20], 4);
    input.multimodal_inputs.images = vec![image(12, ImageEncoder::Vision, 3)];
    let mut request = running(input);

    assert_eq!(request.needed(Phase::VisionEncode, &groups), 1);
    assert!(
        !request.ready(Phase::VisionEncode, &groups),
        "beyond the widest chunk"
    );
    assert!(request.ready(Phase::Prefill, &groups));
    assert_eq!(request.clip_to_images(20), 12);

    schedule(&mut request, Phase::Prefill, 1, 8);
    request.set_completed_for_test(Phase::Prefill, 1);
    assert!(request.ready(Phase::VisionEncode, &groups));
    assert_eq!(
        request.ready_phases(&groups).next(),
        Some(Phase::VisionEncode)
    );

    schedule(&mut request, Phase::Prefill, 1, 4);
    request.set_completed_for_test(Phase::Prefill, 2);
    assert!(
        !request.ready(Phase::Prefill, &groups),
        "the block lacks its output"
    );

    schedule(&mut request, Phase::VisionEncode, 1, 0);
    assert!(!request.ready(Phase::VisionEncode, &groups));
    request.set_completed_for_test(Phase::VisionEncode, 1);
    *request.encodings_mut_for_test() = vec![(Key([0; 32]), Some(0))];
    assert_eq!(request.needed(Phase::VisionEncode, &groups), 1);
    assert!(!request.ready(Phase::VisionEncode, &groups));
    assert!(request.ready(Phase::Prefill, &groups));
}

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

    scheduler.groups[0].capacity_mut().kv_cache = Some(KvCacheConfig::default());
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

impl super::Request {
    /// A running token request with id `id`, 3 prompt tokens, and default test state.
    pub(crate) fn for_test(id: u64) -> Self {
        let input = proto::request::GenerationRequest {
            trace: 0,
            request_id: proto::request::RequestId(id),
            prompt_token_ids: vec![1, 2, 3],
            multimodal_inputs: Default::default(),
            sampling: Default::default(),
            max_und_tokens: 4,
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
        let mut req = Self::new(
            input.into(),
            0,
            std::time::Instant::now(),
            std::num::NonZeroU32::new(64).unwrap(),
            0,
            0,
        );
        req.status = super::RequestStatus::Running;
        req.queued = false;
        req.blocks = vec![super::Blocks::default()];
        req
    }

    pub(crate) fn set_id_for_test(&mut self, id: proto::request::RequestId) {
        self.id = id;
    }

    pub(crate) fn set_status_for_test(&mut self, status: super::RequestStatus) {
        self.status = status;
    }

    pub(crate) fn set_queued_for_test(&mut self, queued: bool) {
        self.queued = queued;
    }

    pub(crate) fn set_pending_for_test(&mut self, pending: u32) {
        self.pending = pending;
    }

    pub(crate) fn set_all_placements_for_test(
        &mut self,
        placement: [Option<storage::runtime::GroupId>; crate::batch::Phase::COUNT],
    ) {
        self.placement = placement;
    }

    pub(crate) fn set_attachments_for_test(
        &mut self,
        attachments: Vec<(
            storage::runtime::GroupId,
            storage::runtime::OwnerId,
            u32,
            bool,
        )>,
    ) {
        self.attachments = attachments;
    }

    pub(crate) fn set_blocks_for_test(&mut self, blocks: Vec<super::Blocks>) {
        self.blocks = blocks;
    }

    pub(crate) fn blocks_mut_for_test(&mut self) -> &mut Vec<super::Blocks> {
        &mut self.blocks
    }

    pub(crate) fn keys_mut_for_test(&mut self) -> &mut Vec<Vec<storage::Key>> {
        &mut self.keys
    }

    pub(crate) fn encodings_mut_for_test(&mut self) -> &mut Vec<(storage::Key, Option<u32>)> {
        &mut self.encodings
    }

    pub(crate) fn crossings_mut_for_test(
        &mut self,
    ) -> &mut Vec<(u32, storage::runtime::GroupId, u8, Option<bool>)> {
        &mut self.crossings
    }

    pub(crate) fn token_ids_mut_for_test(&mut self) -> &mut Vec<u32> {
        &mut self.token_ids
    }

    pub(crate) fn spec_token_ids_mut_for_test(&mut self) -> &mut Vec<u32> {
        &mut self.spec_token_ids
    }

    pub(crate) fn input_mut_for_test(&mut self) -> &mut proto::request::Request {
        &mut self.input
    }

    pub(crate) fn set_prompt_tokens_for_test(&mut self, count: u32) {
        self.num_prompt_tokens = count;
    }

    pub(crate) fn set_computed_tokens_for_test(&mut self, count: u32) {
        self.num_computed_tokens = count;
    }

    pub(crate) fn set_cached_tokens_for_test(&mut self, count: u32) {
        self.num_cached_tokens = count;
    }

    pub(crate) fn set_host_tokens_for_test(&mut self, count: u32) {
        self.num_host_tokens = count;
    }

    pub(crate) fn set_draft_tokens_for_test(&mut self, count: u32) {
        self.num_draft_tokens = count;
    }

    pub(crate) fn set_live_for_test(&mut self, live: u32, live_asked: u32) {
        self.live = live;
        self.live_asked = live_asked;
    }

    pub(crate) fn set_encoded_inputs_for_test(&mut self, count: u32) {
        self.num_encoded_inputs = count;
    }

    pub(crate) fn set_acknowledged_tokens_for_test(&mut self, count: u32) {
        self.num_acknowledged_tokens = count;
    }

    pub(crate) fn set_event_credit_for_test(&mut self, credit: u32) {
        self.event_credit = credit;
    }

    pub(crate) fn set_last_progress_for_test(&mut self, at: std::time::Instant) {
        self.last_progress = at;
    }

    pub(crate) fn set_scheduled_for_test(&mut self, phase: crate::batch::Phase, count: u32) {
        self.scheduled[phase.index()] = count;
    }

    pub(crate) fn set_completed_for_test(&mut self, phase: crate::batch::Phase, count: u32) {
        self.completed[phase.index()] = count;
    }

    pub(crate) fn set_terminal_for_test(&mut self, terminal: Option<proto::request::Event>) {
        self.terminal = terminal;
    }

    pub(crate) fn set_plan_for_test(&mut self, plan: Option<[u32; crate::batch::Phase::COUNT]>) {
        self.plan = plan;
    }

    pub(crate) fn attachments_mut_for_test(
        &mut self,
    ) -> &mut Vec<(
        storage::runtime::GroupId,
        storage::runtime::OwnerId,
        u32,
        bool,
    )> {
        &mut self.attachments
    }

    pub(crate) fn early_for_test(&self) -> &[(crate::batch::Phase, u32)] {
        &self.early
    }

    pub(crate) fn blocks_for_test(&self) -> &[super::Blocks] {
        &self.blocks
    }

    pub(crate) fn keys_for_test(&self) -> &[Vec<storage::Key>] {
        &self.keys
    }

    pub(crate) fn encodings_for_test(&self) -> &[(storage::Key, Option<u32>)] {
        &self.encodings
    }

    pub(crate) fn crossings_for_test(
        &self,
    ) -> &[(u32, storage::runtime::GroupId, u8, Option<bool>)] {
        &self.crossings
    }

    pub(crate) fn spec_token_ids_for_test(&self) -> &[u32] {
        &self.spec_token_ids
    }

    pub(crate) fn terminal_for_test(&self) -> Option<&proto::request::Event> {
        self.terminal.as_ref()
    }

    pub(crate) fn placement_for_test(
        &self,
    ) -> &[Option<storage::runtime::GroupId>; crate::batch::Phase::COUNT] {
        &self.placement
    }

    pub(crate) fn placement_mut_for_test(
        &mut self,
    ) -> &mut [Option<storage::runtime::GroupId>; crate::batch::Phase::COUNT] {
        &mut self.placement
    }

    pub(crate) fn scheduled_mut_for_test(&mut self) -> &mut [u32; crate::batch::Phase::COUNT] {
        &mut self.scheduled
    }

    pub(crate) fn completed_mut_for_test(&mut self) -> &mut [u32; crate::batch::Phase::COUNT] {
        &mut self.completed
    }
}
