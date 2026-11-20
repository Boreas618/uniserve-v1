//! The worker groups a scheduler places requests on (`specs/scheduler-design.md` §2.1
//! `WorkerGroup` and `Capacity`).

use std::num::NonZeroUsize;

pub(super) use crate::batch::capacity::variants;
use crate::batch::{Capacity, Extent, Phase, Shape};
use proto::config::{HostBlock, SchedulerConfig, WorkerGroupConfig, WorkerGroupRole};
use proto::request::{ConditionExtent, DiffusionRequest};
use storage::runtime::{self, GroupId};
use uniserve::video::{Pipeline, ProductSpec};

use super::types::{Error, ceilings};

/// The decoded tokens between two recurrent-state checkpoints of a group that holds a cache: its
/// deployment's `kv_cache_config.state_interval`.
pub(super) fn state_interval(capacity: &Capacity) -> Option<u32> {
    capacity
        .kv_cache
        .as_ref()
        .map(|config| config.state_interval.get())
}

/// Encapsulated per-group occupancy and batch queue counters.
///
/// Invariants: `in_flight <= config.queue_depth` and `occupied[p] <= capacity.rows[p]` for every
/// phase index `p`.
#[derive(Clone, Debug, Default)]
pub(crate) struct Occupancy {
    /// Per phase, by [`Phase::index`], the requests the stage serving it holds now.
    occupied: [u32; Phase::COUNT],
    /// Batches submitted to the group whose output has not been applied.
    in_flight: u32,
    /// Requests placed on the group.
    num_requests: u32,
}

impl Occupancy {
    /// Whether `stage` can accept another request given its `rows` capacity and whether the
    /// request is already holding that stage.
    pub(crate) fn has_room(&self, stage: Phase, rows: &[u32; Phase::COUNT], holding: bool) -> bool {
        match (self.occupied.get(stage.index()), rows.get(stage.index())) {
            (Some(occupied), Some(limit)) => holding || occupied < limit,
            _ => false,
        }
    }

    /// Counts a request acquiring `stage` when `takes` is true.
    pub(crate) fn occupy(&mut self, stage: Phase, takes: bool) {
        if takes && let Some(occupied) = self.occupied.get_mut(stage.index()) {
            *occupied += 1;
        }
    }

    /// Releases `stage` when `gives_up` is true.
    pub(crate) fn vacate(&mut self, stage: Phase, gives_up: bool) {
        if gives_up {
            self.release(stage);
        }
    }

    /// Releases one hold on `stage`.
    pub(crate) fn release(&mut self, stage: Phase) {
        if let Some(occupied) = self.occupied.get_mut(stage.index()) {
            *occupied = occupied.saturating_sub(1);
        }
    }

    /// Counts a request placed on the group.
    pub(crate) fn join(&mut self) {
        self.num_requests += 1;
    }

    /// Takes a request off the group and releases every stage flagged in `held`.
    pub(crate) fn leave(&mut self, held: &[bool; Phase::COUNT]) {
        self.num_requests = self.num_requests.saturating_sub(1);
        for phase in Phase::ALL {
            if held[phase.index()] {
                self.release(phase);
            }
        }
    }

    /// Records a batch submitted to this group.
    pub(crate) fn submit_batch(&mut self) {
        self.in_flight += 1;
    }

    /// Records a batch whose output has been applied.
    pub(crate) fn finish_batch(&mut self) {
        self.in_flight = self.in_flight.saturating_sub(1);
    }

    /// Batches currently in flight on this group.
    pub(crate) fn in_flight(&self) -> u32 {
        self.in_flight
    }

    /// Requests currently placed on this group.
    pub(crate) fn requests(&self) -> u32 {
        self.num_requests
    }

    #[cfg(test)]
    pub(crate) fn set_in_flight(&mut self, count: u32) {
        self.in_flight = count;
    }

    #[cfg(test)]
    pub(crate) fn set_requests(&mut self, count: u32) {
        self.num_requests = count;
    }
}

/// One worker group of a scheduler.
#[derive(Clone, Debug)]
pub(crate) struct WorkerGroup {
    /// The group as the deployment configures it: its role, ranks and queue depth.
    pub config: WorkerGroupConfig,
    /// What the group's workers serve, as they stated it once they were ready.
    pub capacity: Capacity,
    /// The group as the epoch's session with the buffer pool states it.
    pub layout: runtime::Group,
    /// Per position of the group's ranks, the phases the blocks the deployment places there serve.
    pub positions: Vec<Vec<Phase>>,
    /// Mutable stage occupancy, in-flight batch count, and placed request count.
    pub occupancy: Occupancy,
}

impl WorkerGroup {
    /// A group with nothing placed on it and nothing in flight.
    pub(crate) fn new(
        config: WorkerGroupConfig,
        capacity: Capacity,
        layout: runtime::Group,
    ) -> Result<Self, Error> {
        let positions = match &capacity.pipeline {
            Some(pipeline) => (0..config.ranks.len())
                .map(|position| crate::batch::capacity::served_phases(pipeline, &config, position))
                .collect::<anyhow::Result<Vec<_>>>()
                .map_err(|error| {
                    Error::InvalidRequest(format!("worker group {}: {error:#}", config.id))
                })?,
            None => Vec::new(),
        };
        Ok(Self {
            config,
            capacity,
            layout,
            positions,
            occupancy: Occupancy::default(),
        })
    }

    /// The number the session gives the group.
    pub(crate) fn id(&self) -> GroupId {
        self.layout.id
    }

    /// The device regions the group's owners take blocks of `class` from, as indices into the
    /// session's regions; empty for a class the group lacks.
    pub(crate) fn regions(&self, class: u8) -> &[u8] {
        self.layout
            .regions
            .get(usize::from(class))
            .map_or(&[], Vec::as_slice)
    }

    /// Whether the group runs calls of `phase`: its workers stated the phase, and its role
    /// allows it.
    pub(crate) fn serves(&self, phase: Phase) -> bool {
        self.config.role == WorkerGroupRole::Model && self.capacity.serves(phase)
    }

    /// The stage whose occupancy a call of `phase` counts in: a latent preparation opens the
    /// request's trajectory in the denoiser it runs on, so it counts as the denoiser's.
    pub(crate) fn stage(&self, phase: Phase) -> Phase {
        if phase == Phase::LatentPrepare && self.capacity.serves(Phase::Denoise) {
            Phase::Denoise
        } else {
            phase
        }
    }

    /// Counts a request placed on the group.
    pub(crate) fn join(&mut self) {
        self.occupancy.join();
    }
}

/// The media pipeline the groups serve parts of, as their ranks state it
/// (`Capacity::pipeline`; every group of a media deployment states the same, which the scheduler
/// checks as it starts): the phases a video request offers, its products in the order of their
/// classes and the blocks the deployment places. `None` for a text deployment.
pub(super) fn pipeline(groups: &[WorkerGroup]) -> Option<&Pipeline> {
    groups
        .iter()
        .find_map(|group| group.capacity.pipeline.as_ref())
}

/// The products of the groups' pipeline, in the order of their classes; none for a text
/// deployment.
pub(super) fn products(groups: &[WorkerGroup]) -> &[ProductSpec] {
    pipeline(groups).map_or(&[], |pipeline| pipeline.products.as_slice())
}

/// Whether every rank of `group` that runs calls of `phase` runs calls of `before` too, by the
/// blocks the deployment places on its ranks (`WorkerGroup::positions`), so that each such rank's
/// worker
/// runs a call of `before` ahead of the call of `phase` submitted after it: a decoder rank that
/// denoises reads the latents its own last step wrote into its run. A rank that does not run
/// `before` passes its batch, and nothing orders its call of `phase` after the writes of `before`
/// on other ranks. A group whose configuration places no block runs every phase it serves on
/// every rank.
pub(super) fn ordered(group: &WorkerGroup, before: Phase, phase: Phase) -> bool {
    group
        .positions
        .iter()
        .all(|phases| !phases.contains(&phase) || phases.contains(&before))
}

/// The block of `config` whose ranks serve video decodes, by the pipeline's declaration
/// ([`pipeline`]); `None` for a group that places none.
pub(super) fn decoder_block<'a>(
    groups: &[WorkerGroup],
    config: &'a proto::config::WorkerGroupConfig,
) -> Option<&'a proto::config::BlockConfig> {
    pipeline(groups)?
        .serving(Phase::VideoDecode)
        .find_map(|block| config.blocks.get(&block.name))
}

/// A sum over a video request's conditions.
pub(super) fn total(video: &DiffusionRequest, extent: impl Fn(&ConditionExtent) -> u64) -> u64 {
    video
        .conditions
        .iter()
        .map(extent)
        .fold(0, u64::saturating_add)
}

/// The smallest of `group`'s captured shapes that holds a video request and states the bytes of
/// every product kind, with its trajectory's and products' bytes.
pub(super) fn captured<'a>(
    group: &'a WorkerGroup,
    video: &DiffusionRequest,
) -> Option<&'a (Shape, u64, Vec<u64>)> {
    group
        .capacity
        .media_bytes
        .iter()
        .filter(|(shape, _, bytes)| {
            let declared = group
                .capacity
                .pipeline
                .as_ref()
                .map(|pipeline| pipeline.products.len());
            Some(bytes.len()) == declared && holds(shape, video)
        })
        .min_by_key(|(shape, _, _)| *shape)
}

/// Whether a captured denoising shape holds a video request (`crate::runner::buckets`, the rule a
/// bucket serves a request by): the request's frames and raster when the shape states them, and
/// its prompt and condition rows within the shape's, which has condition rows exactly when the
/// request has conditions.
fn holds(shape: &Shape, video: &DiffusionRequest) -> bool {
    let sampling = &video.sampling;
    let text = u32::try_from(video.prompt_token_ids.len()).unwrap_or(u32::MAX);
    let condition = sampling.condition_rows;
    let rows = |text_rows: u32, condition_rows: u32| {
        text_rows >= text && condition_rows >= condition && (condition_rows > 0) == (condition > 0)
    };
    match shape.extent {
        Extent::Request {
            frames,
            width,
            height,
            text_rows,
            condition_rows,
        } => {
            (frames, width, height) == (sampling.num_frames, sampling.width, sampling.height)
                && rows(text_rows, condition_rows)
        }
        Extent::Latents(layout) => rows(layout.text_rows, layout.condition_rows),
        Extent::None | Extent::Clip { .. } => false,
    }
}

/// Whether the video codec of `encoder` encodes every unit the video decoder of `decoder`
/// decodes on the host that decoded it, where the encoder reads the decoded unit in place
/// (`S/worker/codecs.rs:25`). The decoder is the block of `decoder` that serves video decodes by
/// the pipeline of `groups`, the codec the host block [`HostBlock::VideoCodec`]. A round deals
/// its units to each block's ranks in order, the consecutive positions each rank takes
/// (`BlockConfig::rank_units`, by which the decoder's round width is counted too): position `p`
/// is decoded by the decoder's rank `p / per_decoder` and encoded by the encoder's rank
/// `p / per_encoder`. The pairing holds when the codec covers a whole round and those two ranks
/// share a host at every position. Groups that state neither block run the two in one place, and
/// pair.
pub(super) fn encodes_on_host(
    groups: &[WorkerGroup],
    decoder: &WorkerGroupConfig,
    encoder: &WorkerGroupConfig,
) -> bool {
    let (Some(decoding), Some(encoding)) = (
        decoder_block(groups, decoder),
        encoder.blocks.get(HostBlock::VideoCodec.name()),
    ) else {
        return true;
    };
    let per_decoder = decoding.rank_units();
    let per_encoder = encoding.rank_units();
    let round = decoding.ranks.len() * per_decoder;
    if encoding.ranks.len() * per_encoder < round {
        return false;
    }

    // The host of a block's rank, by its index into the group's ranks.
    fn host<'a>(group: &'a WorkerGroupConfig, rank: Option<&usize>) -> Option<&'a str> {
        let rank = group.ranks.get(*rank?)?;
        Some(rank.host.as_str())
    }
    (0..round).all(|position| {
        host(decoder, decoding.ranks.get(position / per_decoder))
            == host(encoder, encoding.ranks.get(position / per_encoder))
    })
}

/// `config` with its limits lowered to what `groups`' workers hold, once the deployment passes
/// the startup checks (SD §7.1; `S/core.rs:185-236`, `S/submission.rs:93-105`,
/// `S/run.rs:108-162`, `S/worker/codecs.rs`).
///
/// The checks: at least one group; every group that runs calls of a token sequence states its
/// longest sequence; and, when a group encodes video, every group that decodes video has one that
/// encodes its units on the hosts that decoded them ([`encodes_on_host`]). The limits:
/// `max_running_requests` within `1..=` the slots ([`slots`]), which give each running request
/// the slot its state lives in, `max_num_batched_tokens` within `1..=` the widest prefill bucket's tokens, and
/// `max_batch` at most the largest bucket's rows ([`ceilings`]); a bound no group states binds
/// nothing.
///
/// # Errors
///
/// [`Error::InvalidRequest`] naming the first check the deployment fails.
pub(super) fn resolved(
    mut config: SchedulerConfig,
    groups: &[WorkerGroup],
) -> Result<SchedulerConfig, Error> {
    if groups.is_empty() {
        return Err(Error::InvalidRequest(
            "the workers state no worker group to schedule on".into(),
        ));
    }

    let sequences = |group: &&WorkerGroup| {
        super::types::SEQUENCE_PHASES
            .iter()
            .any(|&phase| group.serves(phase))
    };
    if let Some(group) = groups
        .iter()
        .filter(sequences)
        .find(|group| group.capacity.max_model_len == 0)
    {
        return Err(Error::InvalidRequest(format!(
            "worker group {} runs token sequences and states no longest sequence",
            group.config.id.0
        )));
    }

    // A decoded video unit is a host product its encoder reads in place, so a decoder whose units
    // no encoder can read on their hosts could never finish a request.
    let encoders: Vec<&WorkerGroup> = groups
        .iter()
        .filter(|group| group.serves(Phase::VideoEncode))
        .collect();
    let stranded = groups
        .iter()
        .filter(|group| group.serves(Phase::VideoDecode))
        .find(|decoder| {
            !encoders.is_empty()
                && !encoders
                    .iter()
                    .any(|encoder| encodes_on_host(groups, &decoder.config, &encoder.config))
        });
    if let Some(decoder) = stranded {
        return Err(Error::InvalidRequest(format!(
            "worker group {} decodes video units that no video encoding group encodes on the \
             hosts that decoded them",
            decoder.config.id.0
        )));
    }

    // Every running request holds a slot of a group of each phase it runs, whose state (a KV
    // cache's pages, a trajectory) lives in it: the groups' slots bound the running requests, and
    // a rank holds fewer slots than the deployment states when its share of its GPU holds no
    // more (`specs/engine-worker-port.md` §1, `request_slots`).
    if let Some(slots) = slots(groups) {
        let slots = usize::try_from(slots).unwrap_or(usize::MAX);
        config.max_running_requests = config.max_running_requests.min(slots).max(1);
    }

    let ceilings = ceilings(groups.iter().map(|group| &group.capacity));
    let tokens = usize::try_from(ceilings.tokens).unwrap_or(usize::MAX);
    config.max_num_batched_tokens = config.max_num_batched_tokens.clamp(1, tokens.max(1));
    if let Some(rows) = NonZeroUsize::new(ceilings.rows) {
        config.max_batch = config.max_batch.min(rows);
    }
    Ok(config)
}

/// The requests `groups` hold slots for at once: per phase some group serves, the slots of the
/// groups that serve it together (replicas of a stage each hold their own), and the least of
/// those over the phases, since a request holds a slot in a group of every phase it runs. `None`
/// when no group serves a phase.
pub(super) fn slots(groups: &[WorkerGroup]) -> Option<u32> {
    Phase::ALL
        .into_iter()
        .filter_map(|phase| {
            groups
                .iter()
                .filter(|group| group.serves(phase))
                .map(|group| group.capacity.slots)
                .reduce(u32::saturating_add)
        })
        .min()
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::sync::Arc;
    use std::time::Instant;

    use crate::batch::{Batch, BatchId, Columns, Extent, Phase, Shape, Variant};
    use proto::config::{
        BlockConfig, BlockDistribution, HostBlock, SchedulerConfig, WorkerGroupConfig,
        WorkerGroupId, WorkerGroupRole, WorkerRank,
    };
    use proto::request::{GenerationRequest, RequestId};
    use storage::QueuePair;
    use storage::runtime::{self, Completion, GroupId, Region, Tier};

    use super::super::{Blocks, Executor, Request, RequestStatus, Scheduler};
    use super::{Capacity, WorkerGroup};

    struct Idle;

    impl Executor for Idle {
        fn submit(&self, _: Batch) {}

        fn map(
            &self,
            _: GroupId,
            _: u32,
            _: runtime::RequestId,
            _: runtime::Request,
            _: Completion,
        ) {
        }

        fn stamp(&self, _: GroupId, _: Vec<runtime::Request>) {}
    }

    /// A group of `role` named `id` whose ranks lie on `hosts`, one per rank.
    fn config(id: &str, role: WorkerGroupRole, hosts: &[&str]) -> WorkerGroupConfig {
        WorkerGroupConfig {
            id: WorkerGroupId(id.to_owned()),
            role,
            copies: 1,
            ranks: hosts
                .iter()
                .map(|host| WorkerRank {
                    host: (*host).to_owned(),
                    device: "cpu".parse().unwrap(),
                })
                .collect(),
            blocks: BTreeMap::new(),
            queue_depth: 2,
            mem_fraction_static: None,
        }
    }

    /// The media pipeline of the video groups of the cases.
    fn pipeline() -> uniserve::video::Pipeline {
        testkit::layouts::pipeline()
    }

    /// Workers that state `phases`, each served by a stage of `rows` requests, over 8 slots; a
    /// group that serves a phase of the media pipeline states the pipeline.
    fn capacity(phases: &[Phase], rows: u32) -> Capacity {
        let pipeline = pipeline();
        let media = phases.iter().any(|phase| pipeline.phases.contains(phase));
        let mut capacity = Capacity {
            phases: 0,
            slots: 8,
            kv_cache: None,
            cache_groups: Vec::new(),
            seeds: Vec::new(),
            buckets: Vec::new(),
            rows: [0; Phase::COUNT],
            max_model_len: 4096,
            denoise_steps: 2,
            bos_token_id: 0,
            eos_token_ids: Vec::new(),
            token_history: 0,
            feature_bytes: 0,
            encoder_identity: String::new(),
            latent_seed: 0,
            media_bytes: Vec::new(),
            pipeline: media.then_some(pipeline),
            call_window: 2,
        };
        for phase in phases {
            capacity.phases |= 1 << phase.index();
            capacity.rows[phase.index()] = rows;
        }
        capacity
    }

    fn group(config: WorkerGroupConfig, capacity: Capacity) -> WorkerGroup {
        let layout = runtime::Group {
            id: GroupId(0),
            memory: "memory".to_owned(),
            slots: 0,
            regions: Vec::new(),
            receives: Vec::new(),
            parts: Vec::new(),
        };
        WorkerGroup::new(config, capacity, layout).unwrap()
    }

    /// A scheduler over `groups`, numbered from 0 in order, each with a slot region of its own
    /// whose available units are `free`.
    fn scheduler(groups: Vec<(WorkerGroupConfig, Capacity)>, free: &[u32]) -> Scheduler {
        let ids: Vec<GroupId> = (0..groups.len())
            .map(|index| GroupId(u8::try_from(index).unwrap()))
            .collect();
        let layout = runtime::Open {
            oldest: runtime::VERSIONS.oldest(),
            newest: Some(runtime::VERSIONS.newest()),
            epoch: 1,
            trial: false,
            regions: ids
                .iter()
                .map(|id| Region {
                    name: format!("slots-{}", id.0),
                    tier: Tier::Device,
                    space: format!("slots-{}", id.0),
                    unit_bytes: 256,
                    part_bytes: 256,
                    reserved: 1,
                    units: 9,
                    limit: 9,
                    segments: Vec::new(),
                    memory: String::new(),
                })
                .collect(),
            classes: Vec::new(),
            trajectory: 0,
            groups: ids
                .iter()
                .map(|id| runtime::Group {
                    id: *id,
                    memory: format!("memory-{}", id.0),
                    slots: id.0,
                    regions: Vec::new(),
                    receives: Vec::new(),
                    parts: Vec::new(),
                })
                .collect(),
            schedulers: vec![ids.clone()],
        };
        let opened = runtime::Opened {
            regions: ids.iter().map(|id| (id.0 + 1, 9)).collect(),
            segments: Vec::new(),
            limits: Vec::new(),
            registers: vec![runtime::Registers {
                completed: Vec::new(),
                capacity: Vec::new(),
            }],
            session: 0,
            version: None,
        };

        let (output, _) = crossbeam_channel::unbounded();
        let mut scheduler = Scheduler::new(
            SchedulerConfig::default(),
            proto::request::GenerationLimits::default(),
            &layout,
            &opened,
            0,
            QueuePair::create(4096, 1).unwrap(),
            groups,
            None,
            Box::new(Idle),
            output,
            Arc::new(crate::batch::Generations::default()),
            crate::scheduler::tests::tuned(),
        )
        .unwrap();
        *scheduler.kv.available_mut() = free.to_vec();
        scheduler
    }

    fn request(id: u64) -> Request {
        let input = GenerationRequest {
            trace: 0,
            request_id: RequestId(id),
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
        let now = Instant::now();
        Request {
            id: RequestId(id),
            input: input.into(),
            arrival: now,
            status: RequestStatus::Running,
            placement: [None; Phase::COUNT],
            attachments: Vec::new(),
            scheduled: [0; Phase::COUNT],
            completed: [0; Phase::COUNT],
            plan: None,
            early: Vec::new(),
            blocks: vec![Blocks::default()],
            queued: false,
            pending: 0,
            token_ids: vec![1, 2, 3],
            num_prompt_tokens: 3,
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

    /// The scheduler's side of one call of `phase`: counted when scheduled, as the stage counts
    /// it.
    fn schedule(group: &mut WorkerGroup, request: &mut Request, phase: Phase) {
        assert!(request.group_has_room(phase, group));
        request.scheduled[phase.index()] += 1;
        request.occupy_group(phase, group);
    }

    /// The scheduler's side of the output of a call of `phase`, applied in order.
    fn complete(group: &mut WorkerGroup, request: &mut Request, phase: Phase) {
        request.completed[phase.index()] += 1;
        request.vacate_group(phase, group);
    }

    fn batch(phase: Phase, calls: u64) -> Batch {
        Batch {
            id: BatchId(1),
            group: GroupId(0),
            phase,
            kernels: 0,
            schedule: 0,
            revision: 0,
            copy_budget: proto::config::DEFAULT_COPY_BUDGET,
            shape: Shape::decode(0, Variant::DecodeGreedy),
            requests: (0..calls).map(RequestId).collect(),
            columns: Columns::default(),
            media: Vec::new(),
            new_slots: Vec::new(),
        }
    }

    fn bucket(rows: u32, variant: Variant) -> Shape {
        Shape {
            rows,
            tokens: rows,
            variant,
            extent: Extent::None,
        }
    }

    #[test]
    fn a_role_bounds_the_phases_a_group_serves() {
        let stated = [Phase::Prefill, Phase::Decode, Phase::Verify];
        let served = |role| {
            let group = group(config("g", role, &["a"]), capacity(&stated, 1));
            Phase::ALL
                .into_iter()
                .filter(|phase| group.serves(*phase))
                .collect::<Vec<_>>()
        };

        assert_eq!(served(WorkerGroupRole::Model), stated);
        assert!(served(WorkerGroupRole::Experts).is_empty());
    }

    #[test]
    fn an_exclusive_stage_serves_one_request_and_all_of_its_calls() {
        let mut group = group(
            config("g", WorkerGroupRole::Model, &["a"]),
            capacity(&[Phase::Decode], 1),
        );
        let (mut first, second) = (request(1), request(2));

        // The first request's pipelined decodes run beside each other; the second waits for both.
        schedule(&mut group, &mut first, Phase::Decode);
        schedule(&mut group, &mut first, Phase::Decode);
        assert!(!second.group_has_room(Phase::Decode, &group));

        complete(&mut group, &mut first, Phase::Decode);
        assert!(!second.group_has_room(Phase::Decode, &group));
        complete(&mut group, &mut first, Phase::Decode);
        assert!(second.group_has_room(Phase::Decode, &group));
    }

    #[test]
    fn an_output_ahead_of_an_earlier_call_keeps_the_stage_until_that_call_returns() {
        let mut group = group(
            config("g", WorkerGroupRole::Model, &["a"]),
            capacity(&[Phase::VideoEncode], 1),
        );
        let (mut first, second) = (request(1), request(2));
        schedule(&mut group, &mut first, Phase::VideoEncode);
        schedule(&mut group, &mut first, Phase::VideoEncode);

        // The second round returns first: it waits in `early` and counts once the first returns.
        first.early.push((Phase::VideoEncode, 1));
        first.vacate_group(Phase::VideoEncode, &mut group);
        assert!(!second.group_has_room(Phase::VideoEncode, &group));

        first.early.clear();
        first.completed[Phase::VideoEncode.index()] = 2;
        first.vacate_group(Phase::VideoEncode, &mut group);
        assert!(second.group_has_room(Phase::VideoEncode, &group));
    }

    #[test]
    fn the_denoiser_is_held_from_latent_preparation_to_the_last_applied_step() {
        let mut group = group(
            config("g", WorkerGroupRole::Model, &["a"]),
            capacity(&[Phase::LatentPrepare, Phase::Denoise], 1),
        );
        let (mut first, second) = (request(1), request(2));

        schedule(&mut group, &mut first, Phase::LatentPrepare);
        assert!(!second.group_has_room(Phase::LatentPrepare, &group));

        // Between its calls nothing of the first request is in flight, and it keeps the denoiser.
        complete(&mut group, &mut first, Phase::LatentPrepare);
        schedule(&mut group, &mut first, Phase::Denoise);
        complete(&mut group, &mut first, Phase::Denoise);
        assert!(!second.group_has_room(Phase::LatentPrepare, &group));

        schedule(&mut group, &mut first, Phase::Denoise);
        complete(&mut group, &mut first, Phase::Denoise);
        assert!(second.group_has_room(Phase::LatentPrepare, &group));
    }

    #[test]
    fn a_request_that_ends_before_its_last_step_holds_the_denoiser_until_it_leaves() {
        let mut group = group(
            config("g", WorkerGroupRole::Model, &["a"]),
            capacity(&[Phase::LatentPrepare, Phase::Denoise], 1),
        );
        let (mut first, second) = (request(1), request(2));
        first.placement[Phase::LatentPrepare.index()] = Some(group.id());
        first.placement[Phase::Denoise.index()] = Some(group.id());
        group.join();

        schedule(&mut group, &mut first, Phase::LatentPrepare);
        complete(&mut group, &mut first, Phase::LatentPrepare);
        schedule(&mut group, &mut first, Phase::Denoise);
        complete(&mut group, &mut first, Phase::Denoise);
        first.status = RequestStatus::Finished;
        assert!(!second.group_has_room(Phase::LatentPrepare, &group));

        first.leave_group(&mut group);
        assert!(second.group_has_room(Phase::LatentPrepare, &group));
        assert_eq!(group.occupancy.requests(), 0);
    }

    #[test]
    fn a_batch_grows_within_the_largest_bucket_of_its_phase_and_the_slots() {
        let mut capacity = capacity(&[], 1);
        capacity.slots = 3;
        capacity.buckets = vec![
            bucket(4, Variant::DecodeSampled),
            bucket(2, Variant::PrefillOutput),
            bucket(1, Variant::Denoise),
            bucket(1, Variant::Mux),
        ];

        // Decode rows stop at the slots, prefill rows at the prefill buckets.
        assert!(capacity.holds(&batch(Phase::Decode, 2), Phase::Decode));
        assert!(!capacity.holds(&batch(Phase::Decode, 3), Phase::Decode));
        assert!(capacity.holds(&batch(Phase::Prefill, 1), Phase::Prefill));
        assert!(!capacity.holds(&batch(Phase::Prefill, 2), Phase::Prefill));
        assert!(!capacity.holds(&batch(Phase::Denoise, 1), Phase::Denoise));

        // A phase no bucket names runs one call per batch; a host stage takes every call.
        assert!(capacity.holds(&batch(Phase::Verify, 0), Phase::Verify));
        assert!(!capacity.holds(&batch(Phase::Verify, 1), Phase::Verify));
        assert!(capacity.holds(&batch(Phase::Mux, 5), Phase::Mux));
    }

    #[test]
    fn a_request_stays_on_the_group_it_runs_on() {
        let model = || {
            (
                config("model", WorkerGroupRole::Model, &["a"]),
                capacity(&[Phase::Prefill, Phase::Decode], 1),
            )
        };
        let mut scheduler = scheduler(vec![model(), model()], &[4, 4]);
        scheduler.groups[1].occupancy.set_requests(3);
        let mut placed = request(1);
        placed.placement[Phase::Prefill.index()] = Some(GroupId(1));

        // Neither the load nor the policy moves it.
        let candidates = scheduler.candidates(&placed, Phase::Decode);
        assert_eq!(candidates, [GroupId(0), GroupId(1)]);
        assert_eq!(
            scheduler.choose(&placed, &candidates, Some(0)),
            Some(GroupId(1))
        );

        // Placed on both, by an earlier phase on the later configured, it stays on the first
        // configured.
        placed.placement[Phase::TextEncode.index()] = Some(GroupId(1));
        placed.placement[Phase::Prefill.index()] = Some(GroupId(0));
        let candidates = scheduler.candidates(&placed, Phase::Decode);
        assert_eq!(candidates, [GroupId(0), GroupId(1)]);
        assert_eq!(
            scheduler.choose(&placed, &candidates, None),
            Some(GroupId(0))
        );
    }

    #[test]
    fn a_new_request_goes_where_the_policy_names_or_to_the_least_loaded_group() {
        let model = || {
            (
                config("model", WorkerGroupRole::Model, &["a"]),
                capacity(&[Phase::Prefill], 1),
            )
        };
        let mut scheduler = scheduler(vec![model(), model(), model()], &[5, 3, 4]);
        scheduler.groups[0].occupancy.set_requests(2);
        scheduler.groups[1].occupancy.set_requests(1);
        scheduler.groups[2].occupancy.set_requests(1);
        let fresh = request(1);
        let candidates = scheduler.candidates(&fresh, Phase::Prefill);

        assert_eq!(
            scheduler.choose(&fresh, &candidates, Some(0)),
            Some(GroupId(0))
        );
        // An index that names no candidate is passed over: the fewest placed requests, then the
        // most free slots.
        assert_eq!(
            scheduler.choose(&fresh, &candidates, Some(3)),
            Some(GroupId(2))
        );

        // Equal load and free slots go to the first configured.
        *scheduler.kv.available_mut() = vec![4, 4, 4];
        assert_eq!(
            scheduler.choose(&fresh, &candidates, None),
            Some(GroupId(1))
        );
    }

    #[test]
    fn a_group_without_a_free_slot_takes_only_the_requests_it_holds() {
        let model = || {
            (
                config("model", WorkerGroupRole::Model, &["a"]),
                capacity(&[Phase::Prefill, Phase::Decode], 1),
            )
        };
        let scheduler = scheduler(vec![model(), model()], &[0, 2]);
        let mut held = request(1);

        assert_eq!(scheduler.candidates(&held, Phase::Prefill), [GroupId(1)]);
        held.placement[Phase::Prefill.index()] = Some(GroupId(0));
        assert_eq!(
            scheduler.candidates(&held, Phase::Decode),
            [GroupId(0), GroupId(1)]
        );
    }

    #[test]
    fn a_video_unit_is_encoded_on_the_host_that_decoded_it() {
        // Two decoding ranks, one unit each, on hosts `a` and `b`.
        let block = |ranks: Vec<usize>| BlockConfig {
            distribution: Some(BlockDistribution::TemporalUnits),
            ..BlockConfig::parallel(ranks)
        };
        let with = |mut config: WorkerGroupConfig, name: &str, ranks: Vec<usize>| {
            config.blocks.insert(name.to_owned(), block(ranks));
            config
        };
        let decoder = with(
            config("decoder", WorkerGroupRole::Model, &["a", "b"]),
            "video_decoder",
            vec![0, 1],
        );
        // The codec on the decoder's hosts in order; in the other order; on one rank only.
        let beside = with(
            config("beside", WorkerGroupRole::Model, &["a", "b"]),
            HostBlock::VideoCodec.name(),
            vec![0, 1],
        );
        let crossed = with(
            config("crossed", WorkerGroupRole::Model, &["b", "a"]),
            HostBlock::VideoCodec.name(),
            vec![0, 1],
        );
        let narrow = with(
            config("narrow", WorkerGroupRole::Model, &["a"]),
            HostBlock::VideoCodec.name(),
            vec![0],
        );

        let scheduler = scheduler(
            vec![
                (decoder, capacity(&[Phase::VideoDecode], 1)),
                (crossed, capacity(&[Phase::VideoEncode], 1)),
                (beside, capacity(&[Phase::VideoEncode], 1)),
                (narrow, capacity(&[Phase::VideoEncode], 1)),
            ],
            &[4, 4, 4, 4],
        );
        let mut video = request(1);
        video.placement[Phase::VideoDecode.index()] = Some(GroupId(0));

        assert_eq!(
            scheduler.candidates(&video, Phase::VideoEncode),
            [GroupId(2)]
        );
    }

    #[test]
    fn a_phase_is_placed_on_a_group_whose_products_reach_the_groups_the_request_is_on() {
        // Two replicas of a text encoder and of a denoiser, replica `i` on host `i`: the session
        // states the product classes before the class of stored trajectories, and each denoiser
        // reading the conditioning its own host's encoder writes, in region 10 on `a` and 11 on
        // `b`.
        let text = |id: &str, host: &str| {
            (
                config(id, WorkerGroupRole::Model, &[host]),
                capacity(&[Phase::TextEncode], 1),
            )
        };
        let flow = |id: &str, host: &str| {
            (
                config(id, WorkerGroupRole::Model, &[host]),
                capacity(&[Phase::LatentPrepare, Phase::Denoise], 1),
            )
        };
        let mut scheduler = scheduler(
            vec![
                text("text-0", "a"),
                text("text-1", "b"),
                flow("flow-0", "a"),
                flow("flow-1", "b"),
            ],
            &[4, 4, 4, 4],
        );
        let products = pipeline().products.len();
        *scheduler.kv.trajectory_mut() = u8::try_from(products).unwrap();
        let conditioning = pipeline()
            .kind(uniserve::video::Product::Conditioning)
            .unwrap();
        for (index, region) in [(0, 10), (1, 11), (2, 10), (3, 11)] {
            let mut regions = vec![Vec::new(); products + 1];
            regions[conditioning] = vec![region];
            scheduler.groups[index].layout.regions = regions;
        }

        // Placed nowhere, a request may encode on either; placed on a denoiser, only on the
        // encoder whose conditioning that denoiser reads.
        let mut video = request(1);
        assert_eq!(
            scheduler.candidates(&video, Phase::TextEncode),
            [GroupId(0), GroupId(1)]
        );
        video.placement[Phase::Denoise.index()] = Some(GroupId(3));
        assert_eq!(
            scheduler.candidates(&video, Phase::TextEncode),
            [GroupId(1)]
        );
        video.placement[Phase::Denoise.index()] = Some(GroupId(2));
        assert_eq!(
            scheduler.candidates(&video, Phase::TextEncode),
            [GroupId(0)]
        );
    }

    #[test]
    fn a_phase_is_placed_where_its_products_pass_in_place_before_where_a_crossing_brings_them() {
        // A text encoder on host `a` writes the conditioning in region 10; one denoiser reads it
        // there, another on host `b` reads its own host's in region 11 and receives others' in
        // region 12, where a crossing brings them.
        let text = (
            config("text", WorkerGroupRole::Model, &["a"]),
            capacity(&[Phase::TextEncode], 1),
        );
        let flow = |id: &str, host: &str| {
            (
                config(id, WorkerGroupRole::Model, &[host]),
                capacity(&[Phase::LatentPrepare, Phase::Denoise], 1),
            )
        };
        let mut scheduler = scheduler(
            vec![text, flow("flow-a", "a"), flow("flow-b", "b")],
            &[4, 4, 4],
        );
        let products = pipeline().products.len();
        *scheduler.kv.trajectory_mut() = u8::try_from(products).unwrap();
        let conditioning = pipeline()
            .kind(uniserve::video::Product::Conditioning)
            .unwrap();
        for (index, region, received) in [(0, 10, None), (1, 10, None), (2, 11, Some(12))] {
            let mut regions = vec![Vec::new(); products + 1];
            regions[conditioning] = vec![region];
            let mut receives = vec![Vec::new(); products + 1];
            receives[conditioning].extend(received);
            let layout = &mut scheduler.groups[index].layout;
            layout.regions = regions;
            layout.receives = receives;
        }

        // Encoded on `a`, the request denoises where it reads the conditioning in place; with no
        // slot there, where a crossing brings it.
        let mut video = request(1);
        video.placement[Phase::TextEncode.index()] = Some(GroupId(0));
        assert_eq!(scheduler.candidates(&video, Phase::Denoise), [GroupId(1)]);
        scheduler.kv.available_mut()[1] = 0;
        assert_eq!(scheduler.candidates(&video, Phase::Denoise), [GroupId(2)]);
    }
}
