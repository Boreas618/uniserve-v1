//! Every request and event value comes back from its message as it went in,
//! and a message naming a value this build does not know is refused.

use std::collections::BTreeMap;
use std::sync::Arc;

use proto::request::{
    ArtifactEvent, ArtifactMedia, CachePolicy, Elapsed, Event, FinishReason, GenerationFeatures,
    GenerationLimits, GenerationRequest, ImageEncoder, ImageEncoderInput, ImageInput,
    MAX_REQUEST_EXTRAS, MAX_REQUEST_EXTRAS_BYTES, MediaKind, MigrationCause, MultimodalInputs,
    PositionLogprobs, RejectionKind, Request, RequestId, SamplingParams, StopReason, TokenLogprob,
    wire,
};

/// A generation request with every field away from its default.
fn generation() -> GenerationRequest {
    GenerationRequest {
        // The trace id the daemon gave it, which travels beside the request's identity.
        trace: 0x1234_5678_9abc,
        request_id: RequestId(41),
        prompt_token_ids: vec![1, 2, 3, 4],
        multimodal_inputs: MultimodalInputs {
            images: vec![ImageInput {
                digest: [0xfe; 32],
                encoded: b"image".to_vec(),
                position: 2,
                num_positions: 6,
                encoders: vec![
                    ImageEncoderInput {
                        encoder: ImageEncoder::Latent,
                        num_cache_tokens: Some(4),
                        max_cache_tokens: None,
                        height: None,
                        width: None,
                    },
                    ImageEncoderInput {
                        encoder: ImageEncoder::Vision,
                        num_cache_tokens: None,
                        max_cache_tokens: Some(16),
                        height: None,
                        width: None,
                    },
                ],
            }],
        },
        sampling: SamplingParams {
            temperature: 0.7,
            top_k: 20,
            top_p: 0.9,
            ignore_eos: true,
            seed: Some(7),
            min_p: 0.05,
            repetition_penalty: 1.1,
            frequency_penalty: 0.2,
            presence_penalty: 0.3,
            logit_bias: vec![(5, -1.5)],
            min_tokens: 3,
            return_logprobs: true,
            n_logprobs: 2,
            return_prompt_logprobs: true,
            n_prompt_logprobs: 1,
            bad_words_ids: vec![vec![6, 7]],
            allowed_token_ids: Some(vec![1, 2]),
            typical_p: 0.95,
            forced_token_ids: vec![8],
            stop_token_ids: vec![151645, 42],
            include_stop_str_in_output: true,
            grammar: Some(vec![1, 2, 3, 4]),
        },
        max_und_tokens: 128,
        priority: -3,
        cache: CachePolicy {
            read: false,
            write: true,
            isolation_key: Some(99),
            state_seeds: vec![[7; 32]],
            resume: Some(proto::request::CacheResume {
                epoch: 3,
                request_id: 5,
                num_computed_tokens: 9,
            }),
        },
        generated_token_ids: vec![40, 41, 42],
        adapter: 0,
        transfer: true,
        lend: Some(proto::request::Lend {
            endpoint: None,
            session: 1,
            owner: 5,
            tokens: 64,
            root: None,
        }),
        extras: BTreeMap::from([
            ("session".to_owned(), "s-42".to_owned()),
            ("tier".to_owned(), "gold".to_owned()),
        ]),
    }
}

#[test]
fn requests_come_back_from_their_messages_unchanged() {
    let request = Request::from(generation());
    let message = request.to_wire();
    assert_eq!(Request::from_wire(message).unwrap(), request);
    assert_eq!(
        Request::decode_wire(&request.encode_wire()).unwrap(),
        request
    );
}

#[test]
fn wire_decoding_rejects_oversized_request_extras() {
    let mut too_many = Request::from(generation()).to_wire();
    if let Some(wire::request::Kind::Generation(generation)) = too_many.kind.as_mut() {
        generation.extras.clear();
        for i in 0..=MAX_REQUEST_EXTRAS {
            generation.extras.insert(format!("k{i:02}"), "v".to_owned());
        }
    }
    let error = Request::from_wire(too_many).unwrap_err();
    assert!(error.to_string().contains("exceeding maximum"), "{error}");

    let mut too_large = Request::from(generation()).to_wire();
    if let Some(wire::request::Kind::Generation(generation)) = too_large.kind.as_mut() {
        generation.extras.clear();
        generation
            .extras
            .insert("k".to_owned(), "x".repeat(MAX_REQUEST_EXTRAS_BYTES));
    }
    let error = Request::from_wire(too_large).unwrap_err();
    assert!(error.to_string().contains("exceeding maximum"), "{error}");
}

/// A media request comes back from the request interface's message as it went in: its identity,
/// trace and priority from the enclosing message, its record and cache policy from its own.
#[test]
fn a_media_request_comes_back_from_its_message_unchanged() {
    let request = Request::from(proto::request::MediaRequest {
        request_id: RequestId(12),
        trace: 5,
        priority: -1,
        media: hlse::request::Media {
            width: 1344,
            height: 768,
            frames: 22,
            fps: 24,
            seed: 3,
            steps: 8,
            units: 1,
            prompt: vec![9, 8, 7],
            ..hlse::request::Media::default()
        },
        cache: CachePolicy {
            isolation_key: Some(4),
            ..CachePolicy::default()
        },
        containers: Vec::new(),
    });
    assert_eq!(request.conditions(), 0);
    assert_eq!(
        Request::decode_wire(&request.encode_wire()).unwrap(),
        request
    );
}

#[test]
fn a_value_this_build_does_not_know_is_refused() {
    let mut message = Request::from(generation()).to_wire();
    let Some(wire::request::Kind::Generation(generation)) = message.kind.as_mut() else {
        unreachable!("a generation request")
    };
    generation.images[0].encoders[0].encoder = 77;
    let error = Request::from_wire(message).unwrap_err();
    assert!(error.to_string().contains("image encoder 77"), "{error}");
}

/// Artifact bytes held in this process.
#[derive(Debug)]
struct Bytes(Vec<u8>);

impl ArtifactMedia for Bytes {
    fn bytes(&self) -> &[u8] {
        &self.0
    }

    fn descriptor(&self) -> Option<std::os::fd::BorrowedFd<'_>> {
        None
    }
}

#[test]
fn events_come_back_from_their_messages_unchanged() {
    let candidate = TokenLogprob {
        token_id: 4,
        logprob: -0.5,
        rank: 1,
    };
    let events = [
        Event::Scheduled {
            queued_at: 1.5,
            scheduled_at: 2.5,
            cached_tokens: 496,
        },
        Event::TextToken {
            id: 3,
            logprob: Some(-0.25),
        },
        Event::TokenLogprobs {
            id: 3,
            candidates: vec![candidate.clone()],
        },
        Event::PromptLogprobs {
            positions: vec![PositionLogprobs {
                entries: vec![candidate],
            }],
        },
        Event::MediaProgress {
            phase: "denoising".to_owned(),
            completed_steps: 4,
            elapsed: Some(Elapsed {
                queued_s: 0.125,
                phase_s: 0.75,
            }),
        },
        Event::MediaProgress {
            phase: "decoding".to_owned(),
            completed_steps: 4,
            elapsed: None,
        },
        Event::ArtifactUnavailable {
            message: "gone".to_owned(),
        },
        Event::Finished {
            reason: FinishReason::Stop,
            stop_reason: Some(StopReason::String("end".to_owned())),
            prompt_tokens: 4,
            completion_tokens: 9,
        },
        Event::Finished {
            reason: FinishReason::Eos,
            stop_reason: Some(StopReason::Token(2)),
            prompt_tokens: 4,
            completion_tokens: 9,
        },
        Event::Rejected {
            kind: RejectionKind::Overloaded,
            message: "full".to_owned(),
        },
        Event::Rejected {
            kind: RejectionKind::Rejected,
            message: "past its deadline".to_owned(),
        },
        Event::Error {
            message: "lost".to_owned(),
        },
        Event::Migratable {
            cause: MigrationCause::Drain,
            denoised_steps: 3,
            stored_layout: vec![1, 2, 3],
            lend: None,
        },
        Event::Migratable {
            cause: MigrationCause::Transfer,
            denoised_steps: 0,
            stored_layout: Vec::new(),
            lend: None,
        },
        Event::Migratable {
            cause: MigrationCause::Handoff,
            denoised_steps: 0,
            stored_layout: Vec::new(),
            lend: Some(proto::request::Lend {
                endpoint: Some("host-a:29800".to_owned()),
                session: 3,
                owner: 17,
                tokens: 129,
                root: Some([7; 32]),
            }),
        },
    ];
    for event in events {
        let (message, media) = event.to_wire(RequestId(8));
        assert!(media.is_none());
        let (request, decoded) = Event::from_wire(message, None).unwrap();
        assert_eq!(request, RequestId(8));
        // Events compare by their messages: an artifact's media has no
        // equality of its own.
        assert_eq!(decoded.to_wire(request).0, event.to_wire(request).0);
    }

    // An artifact's message names its kind, type and length, and travels
    // with its media.
    let artifact = Event::Artifact(ArtifactEvent {
        media_kind: MediaKind::Video,
        content_type: "video/mp4".to_owned(),
        media: Arc::new(Bytes(b"mp4 bytes".to_vec())),
    });
    let (message, media) = artifact.to_wire(RequestId(9));
    let Some(wire::event::Kind::Artifact(fields)) = &message.kind else {
        unreachable!("an artifact")
    };
    assert_eq!(fields.bytes, 9);
    let media = media.expect("an artifact travels with its media");
    let (_, decoded) = Event::from_wire(message.clone(), Some(media)).unwrap();
    let Event::Artifact(decoded) = decoded else {
        unreachable!("an artifact")
    };
    assert_eq!(decoded.media_kind, MediaKind::Video);
    assert_eq!(decoded.content_type, "video/mp4");
    assert_eq!(decoded.media.bytes(), b"mp4 bytes");
    assert!(Event::from_wire(message, None).is_err());
}

#[test]
fn limits_come_back_from_their_message_unchanged() {
    let limits = GenerationLimits {
        features: GenerationFeatures::UNDERSTANDING | GenerationFeatures::LATENT_ENCODE,
        max_vae_grid_tokens: 3,
        max_vit_grid_tokens: 4,
        max_latent_feature_bytes: 6,
        max_vision_feature_bytes: 7,
        encoder_cache_entries: 10,
        max_logprobs: 20,
    };
    let message = wire::GenerationLimits::from(&limits);
    assert_eq!(GenerationLimits::from(message), limits);
}

/// The step values a `Tune` command carries come back as they went in, stated and unstated
/// values alike, and a command of a step of no call, or of a group of no batch in flight, is
/// refused.
#[test]
fn step_values_come_back_from_their_command() {
    use std::num::{NonZeroU32, NonZeroU64, NonZeroUsize};
    use std::time::Duration;

    use proto::config::Tuning;

    let stated = Tuning {
        revision: 42,
        chunked_prefill_size: NonZeroUsize::new(4096),
        max_batch: NonZeroUsize::new(64).unwrap(),
        max_num_batched_tokens: NonZeroUsize::new(8192),
        max_queued_requests: NonZeroUsize::new(32),
        queue_depths: [("model".to_owned(), NonZeroUsize::new(3).unwrap())].into(),
        prefix_caching: true,
        host_tier: false,
        copy_budget: Some(64 << 20),
        report_period: Some(Duration::from_millis(250)),
        watchdog_timeout: Some(Duration::from_secs(90)),
        sanitizer: proto::config::SanitizerConfig {
            enabled: true,
            timeout: Duration::from_secs(120),
            replay_tokens: NonZeroUsize::new(4096).unwrap(),
            tolerance: 2.5,
            gpu_budget_fraction: 0.25,
        },
        nvtx_ranges: true,
        kernel_records: Some(std::path::PathBuf::from("/var/tmp/kernel-records")),
        kv_events: proto::config::KvEventsConfig {
            endpoint: Some("tcp://*:5557".to_owned()),
            replay_endpoint: Some("tcp://*:5600".to_owned()),
            topic: "kv".to_owned(),
            buffer_steps: NonZeroUsize::new(64).unwrap(),
        },
        starvation_timeout: Some(Duration::from_secs(15)),
        prefetch_min_tokens: Some(512),
        balance_abs_threshold: 16,
        balance_rel_threshold: 1.25,
        schedule_fuel: NonZeroU64::new(25_000_000).unwrap(),
        prefetch_timeout_base: Some(Duration::from_millis(750)),
        prefetch_timeout_per_ki_token: Some(Duration::from_millis(125)),
        lease: Some(Duration::from_secs(20)),
        boundary_interval: NonZeroU32::new(32).unwrap(),
        checkpoint_interval: NonZeroU32::new(128).unwrap(),
    };
    let unstated = Tuning {
        revision: 1,
        chunked_prefill_size: None,
        max_batch: NonZeroUsize::MIN,
        max_num_batched_tokens: None,
        max_queued_requests: None,
        queue_depths: Default::default(),
        prefix_caching: false,
        host_tier: true,
        copy_budget: None,
        report_period: None,
        watchdog_timeout: None,
        sanitizer: proto::config::SanitizerConfig::default(),
        nvtx_ranges: false,
        kernel_records: None,
        kv_events: Default::default(),
        starvation_timeout: None,
        prefetch_min_tokens: None,
        balance_abs_threshold: proto::config::DEFAULT_BALANCE_ABS_THRESHOLD,
        balance_rel_threshold: proto::config::DEFAULT_BALANCE_REL_THRESHOLD,
        schedule_fuel: proto::config::DEFAULT_SCHEDULE_FUEL,
        prefetch_timeout_base: None,
        prefetch_timeout_per_ki_token: None,
        lease: None,
        boundary_interval: proto::config::DEFAULT_BOUNDARY_INTERVAL,
        checkpoint_interval: proto::config::DEFAULT_CHECKPOINT_INTERVAL,
    };
    let mut no_depth = stated.command(3);
    no_depth.queue_depths.insert("model".to_owned(), 0);
    assert_eq!(Tuning::of_command(&no_depth), None);
    for tuning in [stated, unstated] {
        let command = tuning.command(7);
        assert_eq!(command.id, 7);
        assert_eq!(Tuning::of_command(&command), Some(tuning));
    }
    let empty = wire::Tune {
        max_batch: 0,
        ..wire::Tune::default()
    };
    assert_eq!(Tuning::of_command(&empty), None);
}
