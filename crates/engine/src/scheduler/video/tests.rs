use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use crate::batch::{Batch, BatchId, Columns, Extent, Phase, Shape, Variant};
use proto::config::{
    BlockConfig, BlockDistribution, HostBlock, SchedulerConfig, WorkerGroupConfig, WorkerGroupId,
    WorkerGroupRole, WorkerRank,
};
use proto::request::{
    ConditionExtent, DiffusionRequest, DiffusionSamplingParams, EncoderInputs, Event,
    MigrationCause, RequestId, Trajectory,
};
use storage::key::{encoder_output, latent_content};
use storage::runtime::{self, Class, Completion, GroupId, OwnerId, Region, Tier};
use storage::{Key, QueuePair};

use crossbeam_channel::Receiver;
use uniserve::video::{Pipeline, Product};

use crate::scheduler::Output;
use crate::scheduler::kv::DEVICE;
use crate::scheduler::request::{phase_of, plan_fields};
use crate::scheduler::{Capacity, Executor, Request, RequestStatus, Scheduler, WorkerGroup};

const A: GroupId = GroupId(0);
const B: GroupId = GroupId(1);

/// The fixture's denoising steps, raster and timeline.
const STEPS: u32 = 4;
const FRAMES: u32 = 121;
const WIDTH: u32 = 64;
const HEIGHT: u32 = 32;

/// The pipeline the fixture's groups serve.
fn pipeline() -> Pipeline {
    testkit::layouts::pipeline()
}

/// Every phase of a video request, in the order the pipeline offers them.
fn phases() -> Vec<Phase> {
    pipeline().phases
}

/// The session's classes: KV blocks, one class per product kind, then stored trajectories,
/// whose host copies are in region `LATENTS`.
fn trajectory() -> u8 {
    1 + u8::try_from(pipeline().products.len()).unwrap()
}
const LATENTS: u8 = 2;

/// A captured denoising shape of the fixture's raster and timeline.
fn shape(text_rows: u32, condition_rows: u32) -> Shape {
    Shape {
        rows: 1,
        tokens: 0,
        variant: Variant::Denoise,
        extent: Extent::Request {
            frames: FRAMES,
            width: WIDTH,
            height: HEIGHT,
            text_rows,
            condition_rows,
        },
    }
}

/// What a group serving `phases` states: four steps when it denoises, and three captured
/// shapes whose trajectories take 30 000, 10 000 and 20 000 bytes, and whose product of kind
/// `k` takes one byte more than `k` units of the product region (256 bytes).
fn capacity(phases: &[Phase]) -> Capacity {
    let denoises = phases.contains(&Phase::Denoise);
    let products: Vec<u64> = (0..pipeline().products.len() as u64)
        .map(|kind| 256 * kind + 1)
        .collect();
    let media_bytes = if denoises {
        vec![
            (shape(128, 0), 30_000, products.clone()),
            (shape(64, 0), 10_000, products.clone()),
            (shape(64, 4096), 20_000, products),
        ]
    } else {
        Vec::new()
    };
    Capacity {
        phases: phases
            .iter()
            .fold(0, |bits, phase| bits | 1 << phase.index()),
        slots: 4,
        kv_cache: None,
        buckets: Vec::new(),
        rows: [1; Phase::COUNT],
        max_model_len: 0,
        denoise_steps: if denoises { STEPS } else { 0 },
        bos_token_id: 0,
        eos_token_ids: Vec::new(),
        token_history: 0,
        feature_bytes: 0,
        encoder_identity: String::new(),
        latent_seed: 0,
        media_bytes,
        pipeline: Some(pipeline()),
        call_window: 2,
        cache_groups: Vec::new(),
        seeds: Vec::new(),
    }
}

/// A group of two ranks that both encode prompts and denoise, whose video decoder deals units
/// to both, one unit each in a round.
fn config(id: GroupId) -> WorkerGroupConfig {
    let mut blocks = BTreeMap::new();
    blocks.insert(
        "video_decoder".to_owned(),
        BlockConfig {
            distribution: Some(BlockDistribution::TemporalUnits),
            ..BlockConfig::parallel(vec![0, 1])
        },
    );
    for block in ["text_encoder", "transformer"] {
        blocks.insert(block.to_owned(), BlockConfig::parallel(vec![0, 1]));
    }
    let rank = WorkerRank {
        host: "localhost".to_owned(),
        device: "cpu".parse().unwrap(),
    };
    WorkerGroupConfig {
        id: WorkerGroupId(format!("video-{}", id.0)),
        role: WorkerGroupRole::Model,
        copies: 1,
        ranks: vec![rank; 2],
        blocks,
        queue_depth: 2,
        mem_fraction_static: None,
    }
}

/// The session's statement of a group: every product class in the product region.
fn layout(id: GroupId) -> runtime::Group {
    runtime::Group {
        id,
        memory: format!("memory-{}", id.0),
        slots: 1,
        regions: (0..=trajectory())
            .map(|class| {
                if (1..trajectory()).contains(&class) {
                    vec![0]
                } else {
                    Vec::new()
                }
            })
            .collect(),
        receives: Vec::new(),
        parts: Vec::new(),
    }
}

fn groups(served: &[(GroupId, &[Phase])]) -> Vec<WorkerGroup> {
    served
        .iter()
        .map(|&(id, phases)| WorkerGroup::new(config(id), capacity(phases), layout(id)).unwrap())
        .collect()
}

/// A video request of `units` media units and a prompt of `prompt` tokens.
fn video(units: u32, prompt: usize, conditions: Vec<ConditionExtent>) -> DiffusionRequest {
    let condition_rows = conditions
        .iter()
        .map(|condition| condition.video_rows() as u32 + condition.audio_rows)
        .sum();
    DiffusionRequest {
        trace: 0,
        request_id: RequestId(1),
        prompt_token_ids: vec![1; prompt],
        conditioning: proto::video::Conditions {
            prompt_tokens: prompt as u32,
            ..proto::video::Conditions::default()
        }
        .encode(),
        media: Vec::new(),
        conditions,
        priority: 0,
        sampling: DiffusionSamplingParams {
            num_frames: FRAMES,
            video_units: units,
            seed: 7,
            width: WIDTH,
            height: HEIGHT,
            condition_rows,
        },
        trajectory: Trajectory::default(),
        encoder_inputs: None,
    }
}

/// A video reference with a soundtrack: 9 condition units, vision patches and audio rows.
fn reference() -> Vec<ConditionExtent> {
    vec![ConditionExtent {
        pixel_bytes: 9 * u64::from(WIDTH * HEIGHT) * 3,
        audio_samples: 1_000,
        vision_patches: 12,
        vision_tokens: 6,
        latent_units: vec![100; 9],
        audio_rows: 10,
    }]
}

/// A running request of `input`, its phases placed as `placement` states, attached to each of
/// those groups.
fn request(input: DiffusionRequest, placement: &[(Phase, GroupId)]) -> Request {
    let now = Instant::now();
    let mut placed = [None; Phase::COUNT];
    let mut attachments: Vec<(GroupId, OwnerId, u32, bool)> = Vec::new();
    for &(phase, group) in placement {
        placed[phase.index()] = Some(group);
        if !attachments.iter().any(|&(attached, ..)| attached == group) {
            attachments.push((group, OwnerId(10 + u64::from(group.0)), 1, false));
        }
    }
    Request {
        id: input.request_id,
        input: proto::request::Request::Diffusion(Box::new(input)),
        arrival: now,
        status: RequestStatus::Running,
        placement: placed,
        attachments,
        scheduled: [0; Phase::COUNT],
        completed: [0; Phase::COUNT],
        plan: None,
        early: Vec::new(),
        blocks: Vec::new(),
        queued: false,
        pending: 0,
        token_ids: Vec::new(),
        num_prompt_tokens: 0,
        num_computed_tokens: 0,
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

/// Every video phase on `group`.
fn on(group: GroupId) -> Vec<(Phase, GroupId)> {
    phases().into_iter().map(|phase| (phase, group)).collect()
}

/// The phases the request may be given a call of now, in the order it offers them.
fn ready(request: &Request, groups: &[WorkerGroup]) -> Vec<Phase> {
    phases()
        .into_iter()
        .filter(|&phase| request.video_ready(phase, groups))
        .collect()
}

fn schedule(request: &mut Request, phase: Phase, calls: u32) {
    request.scheduled[phase.index()] += calls;
}

fn complete(request: &mut Request, phase: Phase, calls: u32) {
    request.completed[phase.index()] += calls;
}

/// An executor that runs nothing and records what it is passed to stamp, by the group whose
/// workers stamp it.
struct Stamps(Arc<Mutex<Vec<(GroupId, runtime::Request)>>>);

impl Executor for Stamps {
    fn submit(&self, _: Batch) {}

    fn map(&self, _: GroupId, _: u32, _: runtime::RequestId, _: runtime::Request, _: Completion) {}

    fn stamp(&self, group: GroupId, requests: Vec<runtime::Request>) {
        let stamped = requests.into_iter().map(|request| (group, request));
        self.0.lock().unwrap().extend(stamped);
    }
}

/// What a [`Stamps`] executor records.
type Stamped = Arc<Mutex<Vec<(GroupId, runtime::Request)>>>;

/// A scheduler over `served`, in a session whose regions are the product buffer (units of 256
/// bytes), the slot rows and the host latent pool (units of 4 096 bytes).
fn scheduler(served: &[(GroupId, &[Phase])]) -> Scheduler {
    stamping(served).0
}

/// A [`scheduler`] over `served`, with what its executor was passed to stamp.
fn stamping(served: &[(GroupId, &[Phase])]) -> (Scheduler, Stamped) {
    let region = |name: &str, tier, unit_bytes| Region {
        name: name.to_owned(),
        tier,
        space: name.to_owned(),
        unit_bytes,
        part_bytes: unit_bytes,
        reserved: 0,
        units: 1 << 20,
        limit: 1 << 20,
        segments: Vec::new(),
        memory: String::new(),
    };
    let sized = |host| Class {
        units: 0,
        host,
        tensors: [0; 32],
        encoding: [0; 32],
    };
    let mut classes = vec![Class {
        units: 1,
        host: None,
        tensors: [0; 32],
        encoding: [0; 32],
    }];
    classes.extend(pipeline().products.iter().map(|_| sized(None)));
    classes.push(sized(Some((LATENTS, 0))));
    let ids: Vec<GroupId> = served.iter().map(|&(id, _)| id).collect();

    let layout = runtime::Open {
        oldest: runtime::VERSIONS.oldest(),
        newest: Some(runtime::VERSIONS.newest()),
        epoch: 1,
        trial: false,
        regions: vec![
            region("products", Tier::Device, 256),
            region("slots", Tier::Device, 1),
            region("latents", Tier::Host, 4096),
        ],
        classes,
        trajectory: trajectory(),
        groups: ids.iter().map(|&id| layout(id)).collect(),
        schedulers: vec![ids.clone()],
    };
    let opened = runtime::Opened {
        regions: vec![(4, 1 << 20), (5, 1 << 20), (6, 1 << 20)],
        segments: Vec::new(),
        limits: Vec::new(),
        registers: vec![runtime::Registers {
            completed: (0..ids.len() as u32).collect(),
            capacity: vec![(4, 4), (5, 7), (6, 10)],
        }],
        session: 0,
        version: None,
    };
    let configs = served
        .iter()
        .map(|&(id, phases)| (config(id), capacity(phases)))
        .collect();
    let (output, _) = crossbeam_channel::unbounded();
    let stamped = Arc::new(Mutex::new(Vec::new()));
    let scheduler = Scheduler::new(
        SchedulerConfig::default(),
        proto::request::GenerationLimits::default(),
        &layout,
        &opened,
        0,
        QueuePair::create(1 << 12, 16).unwrap(),
        configs,
        None,
        Box::new(Stamps(Arc::clone(&stamped))),
        output,
        Arc::new(crate::batch::Generations::default()),
        crate::scheduler::tests::tuned(),
    )
    .unwrap();
    (scheduler, stamped)
}

/// The calls of each phase follow the request's conditions and the widths of the groups that
/// serve it (SD §3.3).
#[test]
fn a_request_makes_the_calls_of_its_conditions_and_rounds() {
    let groups = groups(&[(A, &phases()[..])]);
    let needed = |request: &Request| {
        phases()
            .into_iter()
            .map(|phase| (phase, request.video_needed(phase, &groups)))
            .collect::<Vec<_>>()
    };

    // Three media units over a decoder of two ranks decode in two rounds, each encoded and
    // muxed, before the final muxing call.
    let text = request(video(3, 40, Vec::new()), &on(A));
    assert_eq!(
        needed(&text),
        [
            (Phase::MediaRead, 0),
            (Phase::TextEncode, 1),
            (Phase::LatentPrepare, 1),
            (Phase::Denoise, STEPS),
            (Phase::VideoEncode, 2),
            (Phase::AudioEncode, 1),
            (Phase::VideoDecode, 2),
            (Phase::AudioDecode, 1),
            (Phase::Mux, 3),
        ]
    );

    // Conditions add their read, and nothing else: the text encoding and the latent
    // preparation encode them inside their calls. One unit is one round.
    let conditioned = request(video(1, 40, reference()), &on(A));
    let counts = needed(&conditioned);
    assert_eq!(counts[0], (Phase::MediaRead, 1));
    assert_eq!(counts[1], (Phase::TextEncode, 1));
    assert_eq!(counts[8], (Phase::Mux, 2));
    for phase in [Phase::VisionEncode, Phase::LatentEncode] {
        assert_eq!(conditioned.video_needed(phase, &groups), 0, "{phase:?}");
    }
}

/// A request whose model planned its functions makes the calls the plan names: the plan's
/// denoising steps in place of the group's, and its video decode's units in rounds of the
/// decoder's width, which its encodes and muxing calls follow.
#[test]
fn a_planned_request_makes_the_calls_its_model_names() {
    let groups = groups(&[(A, &phases()[..])]);
    let mut planned = request(video(3, 40, Vec::new()), &on(A));
    let mut plan = [0; Phase::COUNT];
    for (phase, calls) in [
        (Phase::TextEncode, 1),
        (Phase::LatentPrepare, 1),
        (Phase::Denoise, 6),
        (Phase::AudioDecode, 1),
        (Phase::VideoDecode, 5),
    ] {
        plan[phase.index()] = calls;
    }
    planned.plan = Some(plan);

    let needed = |phase| planned.video_needed(phase, &groups);
    assert_eq!(needed(Phase::Denoise), 6);
    assert_eq!(needed(Phase::VideoDecode), 3);
    assert_eq!(needed(Phase::VideoEncode), 3);
    assert_eq!(needed(Phase::Mux), 4);
    assert_eq!(needed(Phase::AudioEncode), 1);

    // The record the model reads of the plan states each function's calls given so far.
    let (generated, extra) = plan_fields(&plan, 5);
    assert_eq!(generated, 6);
    assert_eq!(
        extra["computed"],
        "encode:1,condition:1,denoise:6,decode_audio:1,decode_video:5"
    );
    assert_eq!(phase_of("decode_video"), Some(Phase::VideoDecode));
    assert_eq!(phase_of("splice"), None);
}

/// On one group, each phase is offered once the phase before it is scheduled; denoising
/// keeps two steps in flight, and a decode round after the first waits until the round
/// before it completed (SD §3.3, gap G11).
#[test]
fn a_text_request_offers_each_phase_once_its_predecessor_is_passed_on() {
    let groups = groups(&[(A, &phases()[..])]);
    let mut request = request(video(3, 40, Vec::new()), &on(A));
    assert_eq!(ready(&request, &groups), [Phase::TextEncode]);

    schedule(&mut request, Phase::TextEncode, 1);
    assert_eq!(ready(&request, &groups), [Phase::LatentPrepare]);
    schedule(&mut request, Phase::LatentPrepare, 1);
    assert_eq!(ready(&request, &groups), [Phase::Denoise]);

    schedule(&mut request, Phase::Denoise, 2);
    assert!(ready(&request, &groups).is_empty());
    complete(&mut request, Phase::Denoise, 1);
    assert_eq!(ready(&request, &groups), [Phase::Denoise]);
    assert!(!request.runs_to_end(&groups));

    schedule(&mut request, Phase::Denoise, 2);
    assert!(request.runs_to_end(&groups));
    assert_eq!(
        ready(&request, &groups),
        [Phase::VideoDecode, Phase::AudioDecode]
    );

    schedule(&mut request, Phase::VideoDecode, 1);
    assert_eq!(ready(&request, &groups), [Phase::AudioDecode]);
    complete(&mut request, Phase::VideoDecode, 1);
    assert_eq!(
        ready(&request, &groups),
        [Phase::VideoEncode, Phase::VideoDecode, Phase::AudioDecode]
    );
}

/// A conditioned request's calls run in order with no encoder call of their own: its media
/// read first, then its text encoding once the read completed, its latent preparation once
/// the text encoding is passed on, and its denoising after that (SD §3.3).
#[test]
fn a_conditioned_request_encodes_its_prompt_once_its_media_read_completed() {
    let groups = groups(&[(A, &phases()[..])]);
    let mut request = request(video(1, 40, reference()), &on(A));
    assert_eq!(ready(&request, &groups), [Phase::MediaRead]);

    schedule(&mut request, Phase::MediaRead, 1);
    assert!(ready(&request, &groups).is_empty());
    complete(&mut request, Phase::MediaRead, 1);
    assert_eq!(ready(&request, &groups), [Phase::TextEncode]);

    schedule(&mut request, Phase::TextEncode, 1);
    assert_eq!(ready(&request, &groups), [Phase::LatentPrepare]);
    schedule(&mut request, Phase::LatentPrepare, 1);
    assert_eq!(ready(&request, &groups), [Phase::Denoise]);
    for phase in [Phase::VisionEncode, Phase::LatentEncode] {
        assert!(!request.video_ready(phase, &groups), "{phase:?}");
    }
}

/// A request whose admission's `Pin` finds its conditioning under its key holds it at the
/// conditioning's position, makes no text encoding, and its latent preparation reads the
/// pinned block; one whose `Pin` finds nothing allocates the block, encodes its prompt into it
/// and commits it under its key (SD §3.3, §4.3).
#[test]
fn a_conditioning_the_admission_finds_is_read_without_a_text_encoding() {
    let (mut scheduler, stamped) = stamping(&[(A, &phases()[..])]);
    let class = scheduler.kv.conditioning_class(&scheduler.groups).unwrap();
    let mut input = video(1, 40, reference());
    input.encoder_inputs = Some(Box::new(EncoderInputs {
        text: [3; 32],
        vision: None,
        video_units: Vec::new(),
        audio: None,
    }));

    // The conditioning is keyed by what the text encoder reads.
    let mut admitted = request(input, &on(A));
    admitted.encodings = scheduler.kv.encodings_of(&admitted);
    let key = Key(encoder_output(Product::Conditioning.name(), "", &[3; 32]));
    assert_eq!(admitted.encodings, [(key, None)]);
    let at = admitted.conditioning_position(&scheduler.groups).unwrap();
    let id = admitted.id;
    scheduler.owners.insert(OwnerId(10), id);
    scheduler.requests.insert(id, admitted.clone());

    // Not cached: allocated at its position, of its kind's size, like every declared result.
    let asks = scheduler.admission_requests(id);
    let allocate = runtime::Request::Allocate {
        owner: OwnerId(10),
        class,
        at,
        count: 1,
        units: u32::from(class),
    };
    assert!(asks.contains(&allocate), "{asks:?}");

    // Cached on the device of the group that encodes it: pinned at the same position.
    let listed = (key, class, 40, DEVICE, 1, 0);
    let listing = Completion::Listing { keys: vec![listed] };
    scheduler.learn(&runtime::Request::List, &listing);
    let asks = scheduler.admission_requests(id);
    let pin = runtime::Request::Pin {
        owner: OwnerId(10),
        class,
        at,
        keys: vec![key],
    };
    assert!(asks.contains(&pin) && !asks.contains(&allocate), "{asks:?}");

    // A `Pin` that finds nothing allocates the block at once.
    let found = |blocks: u32| Completion::Pinned {
        blocks: (0..blocks).map(|unit| vec![(4, unit, 1)]).collect(),
        host: 0,
    };
    assert_eq!(scheduler.filled(id, &pin, &found(0)), [allocate]);

    // A `Pin` that finds it: no text encoding, and the preparation reads the pinned block.
    assert!(scheduler.filled(id, &pin, &found(1)).is_empty());
    let groups = &scheduler.groups;
    let pinned = &scheduler.requests[&id];
    assert_eq!(pinned.video_needed(Phase::TextEncode, groups), 0);
    let mut pinned = pinned.clone();
    schedule(&mut pinned, Phase::MediaRead, 1);
    complete(&mut pinned, Phase::MediaRead, 1);
    assert_eq!(ready(&pinned, groups), [Phase::LatentPrepare]);
    let (results, reads) = pinned.results(Phase::LatentPrepare, 0, groups);
    assert_eq!(reads, 3);
    assert!(
        results[..3].contains(&at),
        "{results:?} reads the pinned block {at}"
    );

    // Encoded instead: the text encoding's output is committed under the key, the prompt's
    // rows as its tokens, and the request still made its one text encoding.
    scheduler.requests.insert(id, admitted);
    let mut encoded = Batch {
        id: BatchId(1),
        group: A,
        phase: Phase::TextEncode,
        kernels: 0,
        schedule: 0,
        revision: 0,
        copy_budget: proto::config::DEFAULT_COPY_BUDGET,
        shape: Shape::decode(1, Variant::Encode),
        requests: vec![id],
        columns: Columns::default(),
        media: Vec::new(),
        new_slots: Vec::new(),
    };
    assert!(scheduler.push_media_row(&mut encoded, id, Phase::TextEncode));
    let row = scheduler.requests.get_mut(&id).unwrap();
    schedule(row, Phase::TextEncode, 1);
    complete(row, Phase::TextEncode, 1);
    scheduler.commit_encoding(id, &encoded, 0);
    let commit = runtime::Request::Commit {
        owner: OwnerId(10),
        class,
        at,
        key,
        tokens: 40,
        after: Vec::new(),
    };
    assert_eq!(*stamped.lock().unwrap(), [(A, commit)]);
    let groups = &scheduler.groups;
    assert_eq!(
        scheduler.requests[&id].video_needed(Phase::TextEncode, groups),
        1
    );
}

/// A phase placed on another group than the one it reads from waits until that one's calls
/// completed, since no worker orders the two.
#[test]
fn a_phase_on_another_group_waits_until_its_predecessor_completed() {
    let groups = groups(&[(A, &phases()[..]), (B, &[Phase::TextEncode])]);
    let mut placement = on(A);
    placement[1] = (Phase::TextEncode, B);
    let mut request = request(video(1, 40, Vec::new()), &placement);

    schedule(&mut request, Phase::TextEncode, 1);
    assert!(ready(&request, &groups).is_empty());
    complete(&mut request, Phase::TextEncode, 1);
    assert_eq!(ready(&request, &groups), [Phase::LatentPrepare]);
}

/// The muxer takes each encode round once it completed, one call at a time, and its final
/// call waits for every round and the audio (SD §3.3).
#[test]
fn the_muxer_takes_each_completed_round_and_ends_after_the_audio() {
    let groups = groups(&[(A, &phases()[..])]);
    let mut request = request(video(3, 40, Vec::new()), &on(A));
    for (phase, calls) in [
        (Phase::TextEncode, 1),
        (Phase::LatentPrepare, 1),
        (Phase::Denoise, STEPS),
        (Phase::VideoDecode, 2),
        (Phase::AudioDecode, 1),
    ] {
        schedule(&mut request, phase, calls);
        complete(&mut request, phase, calls);
    }
    schedule(&mut request, Phase::VideoEncode, 2);
    let mux = |request: &Request| request.video_ready(Phase::Mux, &groups);
    assert!(!mux(&request));

    complete(&mut request, Phase::VideoEncode, 1);
    assert!(mux(&request));
    schedule(&mut request, Phase::Mux, 1);
    assert!(!mux(&request), "one muxing call at a time");
    complete(&mut request, Phase::Mux, 1);
    assert!(!mux(&request), "the second round is still encoding");

    complete(&mut request, Phase::VideoEncode, 1);
    schedule(&mut request, Phase::Mux, 1);
    complete(&mut request, Phase::Mux, 1);
    assert!(!mux(&request), "the final call waits for the audio");

    schedule(&mut request, Phase::AudioEncode, 1);
    complete(&mut request, Phase::AudioEncode, 1);
    assert!(mux(&request));
    schedule(&mut request, Phase::Mux, 1);
    assert!(!mux(&request));
}

/// A decode round after the first reads the splice tail of the unit before its own, which the
/// round before it wrote, and the rounds read the latents the last denoising step wrote
/// (commit `e69a91146`; SD §2.3 `MediaRow::results`).
#[test]
fn a_decode_round_reads_the_tail_the_round_before_it_wrote() {
    let groups = groups(&[(A, &phases()[..])]);
    let request = request(video(3, 40, Vec::new()), &on(A));
    let results = |phase, call| request.results(phase, call, &groups);

    // A round takes a unit for each of the decoder's two ranks; the round a row is is its
    // first unit over that width, whatever order rounds return in.
    assert_eq!(request.round_units(Phase::VideoDecode, 0, &groups), 0..2);
    assert_eq!(request.round_units(Phase::VideoDecode, 1, &groups), 2..3);
    assert_eq!(request.round_of(2, &groups), 1);
    let (first, first_reads) = results(Phase::VideoDecode, 0);
    let (second, second_reads) = results(Phase::VideoDecode, 1);
    assert_eq!(first_reads, 1, "the first round reads the latents alone");
    assert_eq!(
        second_reads, 2,
        "a later round reads the latents and a tail"
    );

    // Each round writes the video units and one tail per unit it decodes; the tail the second
    // round reads is the first round's last.
    assert_eq!(first.len(), 1 + 1 + 2);
    assert_eq!(second.len(), 2 + 1 + 1);
    assert_eq!(second[1], first[3]);
    assert_eq!(second[2], first[1], "both rounds write the video units");
    assert!(!first.contains(&second[3]), "each unit's tail is its own");

    // Only the last step writes the latents, which both rounds read.
    assert_eq!(results(Phase::Denoise, 0), (Vec::new(), 0));
    let (latents, reads) = results(Phase::Denoise, STEPS - 1);
    assert_eq!(reads, 0);
    assert!(latents.contains(&first[0]) && first[0] == second[0]);

    // An encode round reads the video units and writes an encoded unit per unit of its
    // round, a muxing call reads the encoded units of its round, and the final muxing call
    // nothing.
    let (encode, reads) = results(Phase::VideoEncode, 0);
    assert_eq!((encode.len(), reads, encode[0]), (3, 1, first[1]));
    let (last, _) = results(Phase::VideoEncode, 1);
    assert_eq!(results(Phase::Mux, 0), (encode[1..].to_vec(), 2));
    assert_eq!(results(Phase::Mux, 1), (last[1..].to_vec(), 1));
    assert_eq!(results(Phase::Mux, 2), (Vec::new(), 0));
}

/// Every result a call writes is a declared result of the call's phase, and each is written
/// once, but the video units, of which each round writes its slice; each block is sized in
/// its product class, rounded up to units of the product region (SD §4.4 "Products").
#[test]
fn declared_results_are_written_by_their_phase_and_sized_in_their_class() {
    let scheduler = scheduler(&[(A, &phases()[..])]);
    let groups = &scheduler.groups;
    for request in [
        request(video(3, 40, Vec::new()), &on(A)),
        request(video(2, 40, reference()), &on(A)),
    ] {
        let declared = scheduler
            .kv
            .declared_results(&request, &scheduler.groups)
            .unwrap();
        let mut written = vec![0; declared.len()];
        for phase in phases() {
            for call in 0..request.video_needed(phase, groups) {
                let (results, reads) = request.results(phase, call, groups);
                for &position in &results[reads as usize..] {
                    assert_eq!(declared[position as usize].0, phase);
                    written[position as usize] += 1;
                }
            }
        }
        // The video units are written by every decode round.
        let rounds = request.video_needed(Phase::VideoDecode, groups);
        let sliced = request.results(Phase::VideoDecode, 0, groups).0[1];
        for (position, count) in written.into_iter().enumerate() {
            let expected = if position == sliced as usize {
                rounds
            } else {
                1
            };
            assert_eq!(count, expected, "result {position}");
        }

        // The kind of a block is its class's place before the class of trajectories, and it
        // takes one byte more than that place's units.
        for &(_, class, units) in &declared {
            assert!((1..trajectory()).contains(&class));
            assert_eq!(units, u32::from(class));
        }
    }

    // A text request of three units declares the conditioning, both latents, the video
    // units, one tail and one encoded unit per unit, and the audio; a conditioned request of
    // two the condition pixels and samples and the vision pixels besides, and no encoded
    // condition of its own.
    let text = request(video(3, 40, Vec::new()), &on(A));
    assert_eq!(
        scheduler
            .kv
            .declared_results(&text, &scheduler.groups)
            .unwrap()
            .len(),
        11
    );
    let conditioned = request(video(2, 40, reference()), &on(A));
    assert_eq!(
        scheduler
            .kv
            .declared_results(&conditioned, &scheduler.groups)
            .unwrap()
            .len(),
        12
    );
}

/// A trajectory is sized from the smallest captured shape that holds its request, in units of
/// the host latent region (SD §3.8, §4.4).
#[test]
fn a_trajectory_is_sized_in_units_of_the_host_latent_region() {
    let scheduler = scheduler(&[(A, &phases()[..])]);
    let units = |input| {
        scheduler
            .kv
            .trajectory_units(&request(input, &on(A)), &scheduler.groups)
    };

    // 10 000 bytes of the shape of 64 prompt rows, 30 000 of the one of 128, and 20 000 of the
    // one with condition rows, in units of 4 096 bytes.
    assert_eq!(units(video(1, 40, Vec::new())), Some(3));
    assert_eq!(units(video(1, 100, Vec::new())), Some(8));
    assert_eq!(units(video(1, 40, reference())), Some(5));
    assert_eq!(units(video(1, 200, Vec::new())), None);
}

/// A request the deployment cannot serve is refused with the first rule it breaks (SD §7.2).
#[test]
fn a_video_request_the_deployment_cannot_serve_is_refused() {
    let all = scheduler(&[(A, &phases()[..])]);
    assert_eq!(all.validate_video(&video(2, 40, Vec::new())), Ok(()));
    assert_eq!(all.validate_video(&video(2, 40, reference())), Ok(()));

    let empty = video(2, 0, Vec::new());
    assert_eq!(
        all.validate_video(&empty),
        Err("media prompt tokens must not be empty".to_owned())
    );

    let without = |missing: &[Phase]| {
        let served: Vec<Phase> = phases()
            .into_iter()
            .filter(|phase| !missing.contains(phase))
            .collect();
        scheduler(&[(A, &served)])
    };
    assert_eq!(
        without(&[Phase::Mux]).validate_video(&video(2, 40, Vec::new())),
        Err("worker does not provide the video media stages".to_owned())
    );
    assert_eq!(
        without(&[Phase::Denoise]).validate_video(&video(2, 40, Vec::new())),
        Err("worker reports no video denoiser".to_owned())
    );
    let unconditioned = without(&[Phase::MediaRead]);
    assert_eq!(
        unconditioned.validate_video(&video(2, 40, Vec::new())),
        Ok(())
    );
    assert_eq!(
        unconditioned.validate_video(&video(2, 40, reference())),
        Err("the deployment's denoiser takes no conditions".to_owned())
    );

    let mut oversized = reference();
    oversized[0].pixel_bytes = 3 << 32;
    assert_eq!(
        all.validate_video(&video(2, 40, oversized)),
        Err("the request's condition pixels exceed the protocol's extents".to_owned())
    );

    let mut wide = video(2, 40, Vec::new());
    wide.sampling.width = 2 * WIDTH;
    let refused = all.validate_video(&wide).unwrap_err();
    assert!(
        refused.starts_with("loaded media stages cannot hold the request")
            && refused.contains("128x32"),
        "{refused}"
    );
}

/// A request a drain or a failed crossing preempted after a completed step stores its
/// trajectory under the key of that step, and a resumed request restores the steps it names
/// under the seed that stored them (SD §3.8, §4.3, §7.3).
#[test]
fn a_drained_request_stores_its_step_and_resumes_from_it() {
    let groups = groups(&[(A, &phases()[..])]);
    let mut input = video(1, 40, Vec::new());
    input.trajectory.id = std::num::NonZeroU64::new(77);
    let drained = |completed: u32, cause: MigrationCause, placement: &[(Phase, GroupId)]| {
        let mut request = request(input.clone(), placement);
        request.completed[Phase::Denoise.index()] = completed;
        request.terminal = Some(Event::Migratable {
            cause,
            denoised_steps: 0,
            stored_layout: Vec::new(),
            lend: None,
        });
        request
    };

    let stored = drained(2, MigrationCause::Drain, &on(A));
    assert!(stored.stores_trajectory());
    assert_eq!(
        stored.trajectory_key(5),
        Some(Key(latent_content(5, 77, 2)))
    );
    assert!(drained(2, MigrationCause::Transfer, &on(A)).stores_trajectory());
    assert!(!drained(2, MigrationCause::Loss, &on(A)).stores_trajectory());
    assert!(!drained(0, MigrationCause::Drain, &on(A)).stores_trajectory());
    assert!(!drained(2, MigrationCause::Drain, &[]).stores_trajectory());
    let mut anonymous = drained(2, MigrationCause::Drain, &on(A));
    if let proto::request::Request::Diffusion(video) = &mut anonymous.input {
        video.trajectory.id = None;
    }
    assert!(!anonymous.stores_trajectory());

    let resumed = |steps: u32, state_seed: Option<u64>| {
        let mut input = input.clone();
        input.trajectory.denoised_steps = steps;
        input.trajectory.state_seed = state_seed;
        request(input, &on(A)).restore_key(5, &groups)
    };
    assert_eq!(resumed(2, None), Some(Key(latent_content(5, 77, 2))));
    assert_eq!(resumed(2, Some(9)), Some(Key(latent_content(9, 77, 2))));
    assert_eq!(resumed(0, None), None);
    assert_eq!(resumed(STEPS, None), None);
}

/// A drain at its deadline preempts a running video request that has a denoising step left
/// to offer, which leaves as migratable once its calls in flight return, and lets a request
/// whose denoising is scheduled whole run to its end (SD §3.8, §7.3 "Preemption";
/// `docs/architecture.md`, Video preemption). A sleep drains so.
#[test]
fn a_drain_preempts_a_video_request_with_steps_to_offer_and_lets_a_whole_one_end() {
    let mut scheduler = scheduler(&[(A, &phases()[..])]);

    // Both requests prepared and completed their first step; one holds its call window of
    // steps in flight with a step left to offer, the other every step.
    let denoising = |id: u64, scheduled: u32| {
        let mut input = video(1, 40, Vec::new());
        input.request_id = RequestId(id);
        input.trajectory.id = std::num::NonZeroU64::new(id);
        let mut request = request(input, &on(A));
        for phase in [Phase::TextEncode, Phase::LatentPrepare] {
            schedule(&mut request, phase, 1);
            complete(&mut request, phase, 1);
        }
        schedule(&mut request, Phase::Denoise, scheduled);
        complete(&mut request, Phase::Denoise, 1);
        request
    };
    let (offering, whole) = (RequestId(1), RequestId(2));
    for request in [denoising(1, STEPS - 1), denoising(2, STEPS)] {
        scheduler.running.push(request.id);
        scheduler.requests.insert(request.id, request);
    }

    let (reply, _replied) = crossbeam_channel::bounded(1);
    scheduler.drain(MigrationCause::Drain, Some(Instant::now()), false, reply);

    assert_eq!(scheduler.running, [whole]);
    assert_eq!(scheduler.requests[&whole].status, RequestStatus::Running);
    let preempted = &scheduler.requests[&offering];
    assert_eq!(preempted.status, RequestStatus::Finished);
    assert!(
        matches!(
            preempted.terminal,
            Some(Event::Migratable {
                cause: MigrationCause::Drain,
                ..
            })
        ),
        "{:?}",
        preempted.terminal
    );
}

/// A decode is offered once the last denoising step is scheduled on its group only when each
/// rank that decodes denoises too, reading the latents its own last step wrote; where a rank
/// decodes that does not denoise, which receives its latents from another rank's step, once
/// the last step's output is applied (SD §3.3).
#[test]
fn a_decode_waits_for_the_last_step_s_output_where_a_decoder_rank_does_not_denoise() {
    let decoding = |denoisers: Vec<usize>| {
        let mut placed = config(A);
        placed
            .blocks
            .insert("transformer".to_owned(), BlockConfig::parallel(denoisers));
        placed
            .blocks
            .insert("audio_decoder".to_owned(), BlockConfig::parallel(vec![1]));
        let groups = vec![WorkerGroup::new(placed, capacity(&phases()), layout(A)).unwrap()];
        let mut request = request(video(2, 40, Vec::new()), &on(A));
        for phase in [Phase::TextEncode, Phase::LatentPrepare] {
            schedule(&mut request, phase, 1);
            complete(&mut request, phase, 1);
        }
        schedule(&mut request, Phase::Denoise, STEPS);
        complete(&mut request, Phase::Denoise, STEPS - 1);
        let early = ready(&request, &groups);
        complete(&mut request, Phase::Denoise, 1);
        (early, ready(&request, &groups))
    };
    let decodes = [Phase::VideoDecode, Phase::AudioDecode];

    // Both ranks denoise: both decodes follow the scheduled last step.
    assert_eq!(decoding(vec![0, 1]), (decodes.to_vec(), decodes.to_vec()));

    // Rank 1 decodes the video's second unit and the track, and does not denoise: both wait
    // for the last step's output.
    assert_eq!(decoding(vec![0]), (Vec::new(), decodes.to_vec()));
}

/// The two processes of the crossing fixture, by the memory their product buffers lie in.
const FIRST: &str = "process a";
const SECOND: &str = "process b";

/// The session regions of the crossing fixture, by their index, and the numbers completions
/// name them by: each rank's product buffer, then the two groups' slot rows and the host
/// latent pool.
const PRODUCTS_FIRST: u8 = 0;
const PRODUCTS_SECOND: u8 = 1;
const NUMBERS: [u8; 5] = [4, 5, 6, 7, 8];

/// A scheduler over a model group [`A`] of two ranks, rank 0 in the first process and rank 1
/// in the second, which encodes prompts (rank 0 holding the conditioning), denoises and
/// decodes video on both ranks, decodes the track on rank 0 and encodes the video; and a
/// muxer group [`B`] of one rank in the first process. The layout is the engine's for it
/// (`crate::process::ranks::layout`): the model group's blocks lie in both ranks' product
/// buffers, its conditioning in rank 0's alone, which it receives in rank 1's; the muxer reads
/// the encoded units and the track in the first process. With what its executor was passed to
/// stamp, and what the scheduler reports.
fn two_processes() -> (Scheduler, Stamped, Receiver<Output>) {
    let region = |name: &str, tier, unit_bytes, memory: &str| Region {
        name: name.to_owned(),
        tier,
        space: name.to_owned(),
        unit_bytes,
        part_bytes: unit_bytes,
        reserved: 0,
        units: 1 << 20,
        limit: 1 << 20,
        segments: Vec::new(),
        memory: memory.to_owned(),
    };
    let class = |units, host| Class {
        units,
        host,
        tensors: [0; 32],
        encoding: [0; 32],
    };
    let mut classes = vec![class(1, None)];
    classes.extend(pipeline().products.iter().map(|_| class(0, None)));
    classes.push(class(0, Some((4, 0))));

    // Per class, the regions of each group and those it receives in.
    let kind = |product: Product| pipeline().kind(product).unwrap() + 1;
    let mut model = vec![Vec::new(); classes.len()];
    let mut receives = vec![Vec::new(); classes.len()];
    let mut muxer = vec![Vec::new(); classes.len()];
    model[kind(Product::Conditioning)] = vec![PRODUCTS_FIRST];
    receives[kind(Product::Conditioning)] = vec![PRODUCTS_SECOND];
    for name in [
        Product::VideoLatents,
        Product::AudioLatents,
        Product::VideoUnits,
        Product::VideoTail,
        Product::EncodedUnits,
        Product::AudioSamples,
    ] {
        model[kind(name)] = vec![PRODUCTS_FIRST, PRODUCTS_SECOND];
    }
    for name in [Product::EncodedUnits, Product::AudioSamples] {
        muxer[kind(name)] = vec![PRODUCTS_FIRST];
    }
    let group = |id, slots, regions, receives| runtime::Group {
        id,
        memory: FIRST.to_owned(),
        slots,
        regions,
        receives,
        parts: Vec::new(),
    };

    let layout = runtime::Open {
        oldest: runtime::VERSIONS.oldest(),
        newest: Some(runtime::VERSIONS.newest()),
        epoch: 1,
        trial: false,
        regions: vec![
            region("products a", Tier::Device, 256, FIRST),
            region("products b", Tier::Device, 256, SECOND),
            region("slots model", Tier::Device, 1, ""),
            region("slots muxer", Tier::Device, 1, ""),
            region("latents", Tier::Host, 4096, ""),
        ],
        classes,
        trajectory: trajectory(),
        groups: vec![
            group(A, 2, model, receives),
            group(B, 3, muxer, vec![Vec::new(); trajectory() as usize + 1]),
        ],
        schedulers: vec![vec![A, B]],
    };
    let opened = runtime::Opened {
        regions: NUMBERS.iter().map(|&number| (number, 1 << 20)).collect(),
        segments: Vec::new(),
        limits: Vec::new(),
        registers: vec![runtime::Registers {
            completed: vec![0, 1],
            capacity: NUMBERS
                .iter()
                .zip((2..).step_by(3))
                .map(|(&number, word)| (number, word))
                .collect(),
        }],
        session: 0,
        version: None,
    };

    let rank = |host: &str| WorkerRank {
        host: host.to_owned(),
        device: "cpu".parse().unwrap(),
    };
    let mut model = config(A);
    model.ranks = vec![rank("a"), rank("b")];
    model.blocks.insert(
        "audio_decoder".to_owned(),
        BlockConfig::parallel(vec![0, 1]),
    );
    model.blocks.insert(
        HostBlock::VideoCodec.name().to_owned(),
        BlockConfig {
            distribution: Some(BlockDistribution::TemporalUnits),
            ..BlockConfig::parallel(vec![0, 1])
        },
    );
    let mut muxer = config(B);
    muxer.ranks = vec![rank("a")];
    muxer.blocks = BTreeMap::new();
    muxer.blocks.insert(
        HostBlock::Muxer.name().to_owned(),
        BlockConfig::parallel(vec![0]),
    );
    let modelled = [
        Phase::TextEncode,
        Phase::LatentPrepare,
        Phase::Denoise,
        Phase::VideoDecode,
        Phase::AudioDecode,
        Phase::VideoEncode,
    ];
    let configs = vec![
        (model, capacity(&modelled)),
        (muxer, capacity(&[Phase::AudioEncode, Phase::Mux])),
    ];

    let (output, outputs) = crossbeam_channel::unbounded();
    let stamped = Arc::new(Mutex::new(Vec::new()));
    let scheduler = Scheduler::new(
        SchedulerConfig::default(),
        proto::request::GenerationLimits::default(),
        &layout,
        &opened,
        0,
        QueuePair::create(1 << 12, 16).unwrap(),
        configs,
        None,
        Box::new(Stamps(Arc::clone(&stamped))),
        output,
        Arc::new(crate::batch::Generations::default()),
        crate::scheduler::tests::tuned(),
    )
    .unwrap();
    (scheduler, stamped, outputs)
}

/// A text request of two units running on [`two_processes`], whose conditioning is keyed by
/// what its text encoder reads: its media phases on the model group but the audio encode and
/// the muxing calls, on the muxer, with its crossings. Its owners are 10 on the model group and
/// 11 on the muxer.
fn crossing(scheduler: &mut Scheduler) -> RequestId {
    let mut placement = on(A);
    for entry in &mut placement {
        if matches!(entry.0, Phase::AudioEncode | Phase::Mux) {
            entry.1 = B;
        }
    }
    let mut input = video(2, 40, Vec::new());
    input.encoder_inputs = Some(Box::new(EncoderInputs {
        text: [3; 32],
        vision: None,
        video_units: Vec::new(),
        audio: None,
    }));
    let mut row = request(input, &placement);
    row.encodings = scheduler.kv.encodings_of(&row);
    row.crossings = scheduler.crossings_of(&row);
    let id = row.id;
    scheduler.owners.insert(OwnerId(10), id);
    scheduler.owners.insert(OwnerId(11), id);
    scheduler.requests.insert(id, row);
    scheduler.running.push(id);
    id
}

/// The calls of `phase` request `id` was scheduled, and applied.
fn ran(scheduler: &mut Scheduler, id: RequestId, phase: Phase, calls: u32) {
    let request = scheduler.requests.get_mut(&id).unwrap();
    schedule(request, phase, calls);
    complete(request, phase, calls);
}

/// A product a group reads in another process than its writer's crosses once the writing
/// call's output is applied, by a `Replicate` from the run its writer wrote, stamped by the
/// executors of the groups that may hold its entry; the reading call waits for the response
/// (SD §3.3, §4.1). The conditioning, written by the first text encoder rank, crosses into
/// the model group's memory in the second process, where its latent preparation reads it
/// too, after its `Commit`, which the buffer pool takes while the block has its one run; of
/// the encoded units, one block each, the one the second process's rank decoded crosses
/// into the muxer's process, and the muxer is passed only the allocation of the one decoded
/// where it reads (BP §9, obligation 1).
#[test]
fn a_product_read_in_another_process_crosses_once_written_and_its_reader_waits_for_it() {
    let (mut scheduler, stamped, _) = two_processes();
    let id = crossing(&mut scheduler);
    let row = &scheduler.requests[&id];
    let conditioning = row.conditioning_position(&scheduler.groups).unwrap();
    let units: Vec<u32> = (0..2)
        .map(|unit| {
            row.result(Product::EncodedUnits, unit, &scheduler.groups)
                .unwrap()
        })
        .collect();
    let [first, second] = [NUMBERS[0], NUMBERS[1]];
    assert_eq!(
        row.crossings,
        [(conditioning, A, first, None), (units[1], B, second, None)]
    );
    let ready = |scheduler: &Scheduler, phase: Phase| {
        scheduler.requests[&id].video_ready(phase, &scheduler.groups)
    };
    let asked = |stamped: &Stamped| stamped.lock().unwrap().drain(..).collect::<Vec<_>>();

    // Nothing crosses before its writer's output, and the latent preparation that follows the
    // text encoding on its group waits for the conditioning in the second process.
    let mut encoded = Batch {
        id: BatchId(1),
        group: A,
        phase: Phase::TextEncode,
        kernels: 0,
        schedule: 0,
        revision: 0,
        copy_budget: proto::config::DEFAULT_COPY_BUDGET,
        shape: Shape::decode(1, Variant::Encode),
        requests: Vec::new(),
        columns: Columns::default(),
        media: Vec::new(),
        new_slots: Vec::new(),
    };
    assert!(scheduler.push_media_row(&mut encoded, id, Phase::TextEncode));
    let request = scheduler.requests.get_mut(&id).unwrap();
    schedule(request, Phase::TextEncode, 1);
    scheduler.cross();
    assert!(asked(&stamped).is_empty());
    assert!(!ready(&scheduler, Phase::LatentPrepare));

    // Its output applied, the conditioning is committed under its key and crosses from rank
    // 0's run into the model group's memories, once.
    let request = scheduler.requests.get_mut(&id).unwrap();
    complete(request, Phase::TextEncode, 1);
    scheduler.commit_encoding(id, &encoded, 0);
    scheduler.cross();
    scheduler.cross();
    let class = scheduler.kv.conditioning_class(&scheduler.groups).unwrap();
    let commit = runtime::Request::Commit {
        owner: OwnerId(10),
        class,
        at: conditioning,
        key: Key(encoder_output(Product::Conditioning.name(), "", &[3; 32])),
        tokens: 40,
        after: Vec::new(),
    };
    let replicate = runtime::Request::Replicate {
        owner: OwnerId(10),
        class,
        at: conditioning,
        from: first,
        group: A,
        after: Vec::new(),
    };
    assert_eq!(asked(&stamped), [(A, commit), (A, replicate.clone())]);
    assert!(!ready(&scheduler, Phase::LatentPrepare));
    let replicated = Completion::Replicated {
        runs: vec![(first, 0, 1), (second, 0, 1)],
        evicted: Vec::new(),
    };
    scheduler.crossing_responded(id, &replicate, &replicated);
    assert!(ready(&scheduler, Phase::LatentPrepare));

    // The round's encode writes unit 0 in the first process and unit 1 in the second: the
    // second crosses into the muxer's, stamped by the model group and the muxer, which reads
    // it; its muxing call waits for it.
    for (phase, calls) in [
        (Phase::LatentPrepare, 1),
        (Phase::Denoise, STEPS),
        (Phase::VideoDecode, 1),
        (Phase::VideoEncode, 1),
    ] {
        ran(&mut scheduler, id, phase, calls);
    }
    scheduler.cross();
    let class = pipeline()
        .kind(Product::EncodedUnits)
        .and_then(|kind| scheduler.kv.product_class(kind, &scheduler.groups))
        .unwrap();
    let replicate = runtime::Request::Replicate {
        owner: OwnerId(10),
        class,
        at: units[1],
        from: second,
        group: B,
        after: Vec::new(),
    };
    assert_eq!(
        asked(&stamped),
        [(A, replicate.clone()), (B, replicate.clone())]
    );
    assert!(!ready(&scheduler, Phase::Mux));
    let replicated = Completion::Replicated {
        runs: vec![(first, 0, 1)],
        evicted: Vec::new(),
    };
    scheduler.crossing_responded(id, &replicate, &replicated);
    assert!(ready(&scheduler, Phase::Mux));

    // The muxer is passed the allocation of the unit decoded where it reads it, and the other
    // one only by its crossing.
    let reads = |at| scheduler.reads_where_written(OwnerId(10), (class, at), B);
    assert_eq!((reads(units[0]), reads(units[1])), (true, false));
    assert!(scheduler.reads_where_written(OwnerId(10), (class, units[1]), A));
}

/// A crossing that fails ends its request as migratable with the cause `Transfer`, which the
/// daemon resubmits and counts against the request's migrations, with no retry inside the
/// engine (SD §3.6); one the receiving region had no room for is asked again once the request
/// is no longer short there.
#[test]
fn a_failed_crossing_ends_its_request_as_migratable_and_a_full_one_is_asked_again() {
    let (mut scheduler, stamped, outputs) = two_processes();
    let id = crossing(&mut scheduler);
    ran(&mut scheduler, id, Phase::TextEncode, 1);
    scheduler.cross();
    let replicate = stamped.lock().unwrap().remove(0).1;

    let region = NUMBERS[usize::from(PRODUCTS_SECOND)];
    scheduler.crossing_responded(id, &replicate, &Completion::Full { region });
    scheduler.short.remove(&id);
    scheduler.cross();
    let asked: Vec<runtime::Request> = stamped
        .lock()
        .unwrap()
        .drain(..)
        .map(|(_, request)| request)
        .collect();
    assert_eq!(asked, std::slice::from_ref(&replicate));

    scheduler.crossing_responded(id, &replicate, &Completion::Failed);
    assert!(!scheduler.running.contains(&id));
    let ended = outputs
        .try_iter()
        .flat_map(|output| match output {
            Output::Events(events) => events,
            _ => Vec::new(),
        })
        .any(|(of, event)| {
            of == id
                && matches!(
                    event,
                    Event::Migratable {
                        cause: MigrationCause::Transfer,
                        ..
                    }
                )
        });
    assert!(ended);
}

/// Progress names what the request is doing and the steps its trajectory completed
/// (SD §7.3 "Progress and artifact").
#[test]
fn progress_names_the_stage_of_the_request() {
    let groups = groups(&[(A, &phases()[..])]);
    let mut request = request(video(1, 40, Vec::new()), &on(A));
    request.completed[Phase::Denoise.index()] = 1;
    let progress = |request: &Request, phase| match request.progress(phase, &groups) {
        Some(Event::MediaProgress {
            phase,
            completed_steps,
        }) => Some((phase, completed_steps)),
        _ => None,
    };

    assert_eq!(
        progress(&request, Phase::TextEncode),
        Some(("preparing".to_owned(), 1))
    );
    assert_eq!(
        progress(&request, Phase::Denoise),
        Some(("denoising".to_owned(), 1))
    );
    request.completed[Phase::Denoise.index()] = STEPS;
    assert_eq!(
        progress(&request, Phase::Denoise),
        Some(("decoding".to_owned(), STEPS))
    );
    assert_eq!(
        progress(&request, Phase::AudioEncode),
        Some(("decoding".to_owned(), STEPS))
    );
    assert_eq!(
        progress(&request, Phase::Mux),
        Some(("finalizing".to_owned(), STEPS))
    );
    assert_eq!(progress(&request, Phase::Prefill), None);
}

/// A split video layout whose text encoder group precedes its denoiser group exposes only the
/// denoiser group to the schedule (preventing `unserved` faults on auxiliary groups) and
/// attributes running requests placed across both groups to their denoiser group.
#[test]
fn split_video_groups_schedule_on_denoiser_only() {
    let (mut scheduler, _, _) = two_processes();
    // Put TextEncode alone on group 0 (A) and Denoise on group 1 (B), matching
    // `fasth3-ulysses4x2-two-host` where `text-*` precedes `flow-*`.
    scheduler.groups[0].capacity.phases = 1 << Phase::TextEncode.index();
    scheduler.groups[1].capacity.phases = (1 << Phase::Denoise.index())
        | (1 << Phase::VideoDecode.index())
        | (1 << Phase::AudioDecode.index())
        | (1 << Phase::LatentPrepare.index())
        | (1 << Phase::VideoEncode.index())
        | (1 << Phase::AudioEncode.index())
        | (1 << Phase::Mux.index());

    // A running request placed on group 0 for TextEncode and group 1 for Denoise.
    let mut running_req = request(video(1, 40, Vec::new()), &on(B));
    running_req.id = RequestId(1);
    running_req.placement[Phase::TextEncode.index()] = Some(A);
    running_req.status = RequestStatus::Running;
    running_req.queued = false;
    scheduler.requests.insert(RequestId(1), running_req);
    scheduler.running.push(RequestId(1));

    // Multiple waiting video requests that Arrival rotates across every group it sees.
    for id in 2u64..=5 {
        let mut waiting_req = request(video(1, 40, Vec::new()), &[]);
        waiting_req.id = RequestId(id);
        waiting_req.status = RequestStatus::Waiting;
        waiting_req.queued = true;
        scheduler.requests.insert(RequestId(id), waiting_req);
        scheduler.waiting.push_back(RequestId(id));
    }

    let (queue, _, _) = scheduler.queue();
    assert_eq!(queue.groups().len(), 1);
    assert_eq!(queue.groups()[0].running().count(), 1);

    let work = scheduler.pick().unwrap();
    let admitted: Vec<(RequestId, usize)> = work
        .iter()
        .filter(|entry| entry.request != RequestId(1))
        .map(|entry| (entry.request, entry.group))
        .collect();
    assert_eq!(admitted.len(), 4);
    assert!(admitted.iter().all(|&(_, group)| group == 1));
}
