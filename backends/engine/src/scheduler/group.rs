//! The worker groups a scheduler places requests on (the architecture documentation
//! `WorkerGroup` and `Capacity`).

use std::collections::{BTreeMap, BTreeSet};
use std::num::NonZeroUsize;

use crate::batch::capacity::HostBlock;
use crate::batch::{Capacity, Extent, Shape};
use proto::config::{SchedulerConfig, WorkerGroupConfig, WorkerGroupRole};
use proto::request::{ConditionExtent, DiffusionRequest};
use storage::runtime::{self, GroupId};
use uniserve::video::{Phase, Pipeline, ProductSpec};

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
/// Invariants: `in_flight <= config.queue_depth` and
/// `occupied[f] <= capacity.rows(f)` for every served function `f`.
#[derive(Clone, Debug, Default)]
pub(crate) struct Occupancy {
    /// Per function name, the requests the stage serving it holds now.
    occupied: BTreeMap<String, u32>,
    /// Batches submitted to the group whose output has not been applied.
    in_flight: u32,
    /// Requests placed on the group.
    num_requests: u32,
}

impl Occupancy {
    /// Whether `function` can accept another request given its `rows` capacity and whether the
    /// request is already holding that stage.
    pub(crate) fn has_room(
        &self,
        function: &str,
        rows: &BTreeMap<String, u32>,
        holding: bool,
    ) -> bool {
        let Some(&limit) = rows.get(function) else {
            return false;
        };
        let occupied = self.occupied.get(function).copied().unwrap_or(0);
        holding || occupied < limit
    }

    /// Counts a request acquiring `function` when `takes` is true.
    pub(crate) fn occupy(&mut self, function: &str, takes: bool) {
        if takes {
            *self.occupied.entry(function.to_owned()).or_insert(0) += 1;
        }
    }

    /// Releases `function` when `gives_up` is true.
    pub(crate) fn vacate(&mut self, function: &str, gives_up: bool) {
        if gives_up {
            self.release(function);
        }
    }

    /// Releases one hold on `function`.
    pub(crate) fn release(&mut self, function: &str) {
        if let Some(occupied) = self.occupied.get_mut(function) {
            *occupied = occupied.saturating_sub(1);
        }
    }

    /// Counts a request placed on the group.
    pub(crate) fn join(&mut self) {
        self.num_requests += 1;
    }

    /// Takes a request off the group and releases every stage named in `held`.
    pub(crate) fn leave(&mut self, held: &[String]) {
        self.num_requests = self.num_requests.saturating_sub(1);
        for function in held {
            self.release(function);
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

    /// Whether the group runs calls of `function`: its workers stated the function, and its role
    /// allows it.
    pub(crate) fn serves(&self, function: &str) -> bool {
        self.config.role == WorkerGroupRole::Model && self.capacity.serves(function)
    }

    /// The stage whose occupancy a call of `function` counts in: a latent preparation opens the
    /// request's trajectory in the denoiser it runs on, so it counts as the denoiser's.
    pub(crate) fn stage<'a>(&self, function: &'a str) -> &'a str {
        if function == "latent_prepare" && self.capacity.serves("denoise") {
            "denoise"
        } else {
            function
        }
    }

    /// Counts a request placed on the group.
    pub(crate) fn join(&mut self) {
        self.occupancy.join();
    }
}

/// The media pipeline the groups serve parts of, as their ranks state it (`Capacity::pipeline`).
/// `None` for a text deployment.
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
/// blocks the deployment places on its ranks (`WorkerGroup::positions`).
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
        .min_by(|a, b| a.0.cmp(&b.0))
}

/// Whether a captured denoising shape holds a video request.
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
/// decodes on the host that decoded it, where the encoder reads the decoded unit in place.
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
/// the startup checks (SD §7.1).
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
        super::types::SEQUENCE_FUNCTIONS
            .iter()
            .any(|function| group.serves(function))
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
        .filter(|group| group.serves("video_encode"))
        .collect();
    let stranded = groups
        .iter()
        .filter(|group| group.serves("video_decode"))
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

/// The requests `groups` hold slots for at once: per function some group serves, the slots of the
/// groups that serve it together (replicas of a stage each hold their own), and the least of
/// those over the functions, since a request holds a slot in a group of every function it runs.
/// `None` when no group serves any function.
pub(super) fn slots(groups: &[WorkerGroup]) -> Option<u32> {
    let functions: BTreeSet<&str> = groups
        .iter()
        .filter(|group| group.config.role == WorkerGroupRole::Model)
        .flat_map(|group| group.capacity.functions.keys().map(String::as_str))
        .collect();
    functions
        .into_iter()
        .filter_map(|function| {
            groups
                .iter()
                .filter(|group| group.serves(function))
                .map(|group| group.capacity.slots)
                .reduce(u32::saturating_add)
        })
        .min()
}

#[cfg(test)]
mod tests {
    use std::borrow::Cow;
    use std::collections::BTreeMap;
    use std::sync::Arc;
    use std::time::Instant;

    use crate::batch::{Batch, BatchId, Columns, Extent, Shape, StepMode};
    use proto::config::{
        SchedulerConfig, WorkerGroupConfig, WorkerGroupId, WorkerGroupRole, WorkerRank,
    };
    use proto::request::{GenerationRequest, RequestId};
    use storage::QueuePair;
    use storage::runtime::{self, Completion, GroupId, Medium, Region};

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

    fn capacity(functions: &[&str], rows: u32) -> Capacity {
        let mut map = BTreeMap::new();
        for &function in functions {
            map.insert(function.to_owned(), rows);
        }
        Capacity {
            functions: map,
            slots: 8,
            kv_cache: None,
            cache_groups: Vec::new(),
            seeds: Vec::new(),
            buckets: Vec::new(),
            max_model_len: 4096,
            bos_token_id: 0,
            eos_token_ids: Vec::new(),
            token_history: 0,
            feature_bytes: 0,
            encoder_identity: String::new(),
            call_window: 2,
            ..Capacity::default()
        }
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
                    tier: Medium::Device,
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
            crate::scheduler::tests::built_in(),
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
            placement: BTreeMap::new(),
            attachments: Vec::new(),
            scheduled: BTreeMap::new(),
            completed: BTreeMap::new(),
            plan: None,
            early: Vec::new(),
            blocks: vec![Blocks::default()],
            queued: false,
            pending: 0,
            token_ids: vec![1, 2, 3],
            num_prompt_tokens: 3,
            num_computed_tokens: 0,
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

    fn schedule(group: &mut WorkerGroup, request: &mut Request, function: &str) {
        assert!(request.group_has_room(function, group));
        *request.scheduled.entry(function.to_owned()).or_insert(0) += 1;
        request.occupy_group(function, group);
    }

    fn complete(group: &mut WorkerGroup, request: &mut Request, function: &str) {
        *request.completed.entry(function.to_owned()).or_insert(0) += 1;
        request.vacate_group(function, group);
    }

    fn batch(function: &'static str, calls: u64) -> Batch {
        Batch {
            id: BatchId(1),
            group: GroupId(0),
            function: Cow::Borrowed(function),
            kernels: 0,
            schedule: 0,
            revision: 0,
            copy_budget: proto::config::DEFAULT_COPY_BUDGET,
            shape: Shape::decode(0, true),
            requests: (0..calls).map(RequestId).collect(),
            columns: Columns::default(),
            media: Vec::new(),
            new_slots: Vec::new(),
        }
    }

    #[test]
    fn a_role_bounds_the_functions_a_group_serves() {
        let stated = ["prefill", "decode", "verify"];
        let served = |role| {
            let group = group(config("g", role, &["a"]), capacity(&stated, 1));
            stated
                .into_iter()
                .filter(|function| group.serves(function))
                .collect::<Vec<_>>()
        };

        assert_eq!(served(WorkerGroupRole::Model), stated);
        assert!(served(WorkerGroupRole::Experts).is_empty());
    }

    #[test]
    fn an_exclusive_stage_serves_one_request_and_all_of_its_calls() {
        let mut group = group(
            config("g", WorkerGroupRole::Model, &["a"]),
            capacity(&["decode"], 1),
        );
        let (mut first, second) = (request(1), request(2));

        schedule(&mut group, &mut first, "decode");
        schedule(&mut group, &mut first, "decode");
        assert!(!second.group_has_room("decode", &group));

        complete(&mut group, &mut first, "decode");
        assert!(!second.group_has_room("decode", &group));
        complete(&mut group, &mut first, "decode");
        assert!(second.group_has_room("decode", &group));
    }

    #[test]
    fn an_output_ahead_of_an_earlier_call_keeps_the_stage_until_that_call_returns() {
        let mut group = group(
            config("g", WorkerGroupRole::Model, &["a"]),
            capacity(&["encode_image"], 1),
        );
        let (mut first, second) = (request(1), request(2));
        schedule(&mut group, &mut first, "encode_image");
        schedule(&mut group, &mut first, "encode_image");

        first.early.push(("encode_image".to_owned(), 1));
        first.vacate_group("encode_image", &mut group);
        assert!(!second.group_has_room("encode_image", &group));

        first.early.clear();
        first.completed.insert("encode_image".to_owned(), 2);
        first.vacate_group("encode_image", &mut group);
        assert!(second.group_has_room("encode_image", &group));
    }

    #[test]
    fn a_batch_grows_within_the_largest_bucket_of_its_function_and_the_slots() {
        let mut capacity = capacity(&[], 1);
        capacity.slots = 3;
        capacity.buckets = vec![
            Shape::decode(4, false),
            Shape::prefill(2, 2, StepMode::PREFILL_OUTPUT),
            Shape::host("encode_image", 1, false),
            Shape {
                function: Cow::Borrowed("custom_device"),
                mode: StepMode::DEFAULT,
                rows: 1,
                tokens: 1,
                extent: Extent::None,
            },
        ];

        assert!(capacity.holds(&batch("decode", 2), "decode"));
        assert!(!capacity.holds(&batch("decode", 3), "decode"));
        assert!(capacity.holds(&batch("prefill", 1), "prefill"));
        assert!(!capacity.holds(&batch("prefill", 2), "prefill"));
        assert!(!capacity.holds(&batch("custom_device", 1), "custom_device"));

        // A function no bucket names runs one call per batch; a host stage takes every call.
        assert!(capacity.holds(&batch("verify", 0), "verify"));
        assert!(!capacity.holds(&batch("verify", 1), "verify"));
        assert!(capacity.holds(&batch("encode_image", 5), "encode_image"));
    }

    #[test]
    fn a_request_stays_on_the_group_it_runs_on() {
        let model = || {
            (
                config("model", WorkerGroupRole::Model, &["a"]),
                capacity(&["prefill", "decode"], 1),
            )
        };
        let mut scheduler = scheduler(vec![model(), model()], &[4, 4]);
        scheduler.groups[1].occupancy.set_requests(3);
        let mut placed = request(1);
        placed.placement.insert("prefill".to_owned(), GroupId(1));

        let candidates = scheduler.candidates(&placed, "decode");
        assert_eq!(candidates, [GroupId(0), GroupId(1)]);
        assert_eq!(
            scheduler.choose(&placed, &candidates, Some(0)),
            Some(GroupId(1))
        );

        placed
            .placement
            .insert("encode_image".to_owned(), GroupId(1));
        placed.placement.insert("prefill".to_owned(), GroupId(0));
        let candidates = scheduler.candidates(&placed, "decode");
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
                capacity(&["prefill"], 1),
            )
        };
        let mut scheduler = scheduler(vec![model(), model(), model()], &[5, 3, 4]);
        scheduler.groups[0].occupancy.set_requests(2);
        scheduler.groups[1].occupancy.set_requests(1);
        scheduler.groups[2].occupancy.set_requests(1);
        let fresh = request(1);
        let candidates = scheduler.candidates(&fresh, "prefill");

        assert_eq!(
            scheduler.choose(&fresh, &candidates, Some(0)),
            Some(GroupId(0))
        );
        assert_eq!(
            scheduler.choose(&fresh, &candidates, Some(3)),
            Some(GroupId(2))
        );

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
                capacity(&["prefill", "decode"], 1),
            )
        };
        let scheduler = scheduler(vec![model(), model()], &[0, 2]);
        let mut held = request(1);

        assert_eq!(scheduler.candidates(&held, "prefill"), [GroupId(1)]);
        held.placement.insert("prefill".to_owned(), GroupId(0));
        assert_eq!(
            scheduler.candidates(&held, "decode"),
            [GroupId(0), GroupId(1)]
        );
    }
}
